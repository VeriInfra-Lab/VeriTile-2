import VeriTile.TileLang.DSL.Ast

/-! Unsigned (#1593). Static front-end admission check for the TileScale E-TS5
noncoherent-load source restriction.

Source pin: `documents/dist/PrimitiveSources.md:661-667`, pinned to
`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`tilelang/language/distributed/comm.py:78-85`: `T.ld(..., nc=True)`
"must not be used on memory a peer may write during the kernel".

Scope of "may write during the kernel": this check analyzes each procedure /
kernel body of a `.tileScale` `Program` independently (same kernel only, as
E-TS5 states). It does not reason about prior or subsequent kernel launches,
nor does it exempt a peer write behind a branch guard, rank guard, barrier, or
release-acquire wait — E-TS5 excludes `nc=True` whenever a peer may write the
loaded memory during the kernel. For `.tileLang` programs the check is a no-op
(`noncoherentViolations = []`, `noncoherentLoadsAccepted = true`). -/
namespace VeriTile.TileLang
open Lean

/-- Why a `T.ld` call violates the E-TS5 noncoherent-load source restriction. -/
inductive NoncoherentReason where
  /-- The `src` operand of `T.ld` does not name a statically identifiable base buffer. -/
  | unresolvedLoadBuffer
  /-- A peer write in the same kernel has a destination buffer that cannot be
  statically identified. -/
  | unresolvedPeerWrite (writerCallee : Name)
  /-- A peer write in the same kernel targets the same base buffer as `T.ld`. -/
  | peerWrittenBuffer (writerCallee : Name)
  /-- A remote `T.ld` (`src_pe ≠ -1`) reads a buffer written locally in the same
  kernel (so from the remote peer's perspective, a peer writes that buffer
  during the kernel). -/
  | remoteReadOfLocalWrite (writerCallee : Name)
  /-- A remote `T.ld` (`src_pe ≠ -1`) occurs in a kernel containing a local write
  whose destination buffer cannot be statically identified. -/
  | unresolvedLocalWriteForRemoteRead (writerCallee : Name)
  deriving Repr, BEq, DecidableEq

/-- One E-TS5 admission violation found on a `T.ld` call in a `.tileScale` program. -/
structure NoncoherentViolation where
  /-- Enclosing procedure name (`Procedure.name`). -/
  procedure : Name
  /-- Base buffer name of the `T.ld` `src` operand, if statically identifiable. -/
  loadBuffer : Option Name
  /-- `true` when `nc` is the literal `True`; `false` when `nc` is a dynamic or
  non-boolean expression conservatively treated as potentially `True`. -/
  ncLiteralTrue : Bool
  /-- `true` when `T.ld` supplies a remote `src_pe` (present and not literal `-1`). -/
  remoteRead : Bool
  /-- Specific E-TS5 violation kind. -/
  reason : NoncoherentReason
  deriving Repr, BEq, DecidableEq

/-- Extract the base buffer identifier from a buffer or address operand,
stripping subscript indexing (`buf[...]`) and `T.address_of(...)` wrappers. -/
def bufferBase? : Value → Option Name
  | .ident n => some n
  | .index n _ => some n
  | .call `T.address_of (.pos v :: _) => bufferBase? v
  | .call `T.address_of (.keyword _ v :: _) => bufferBase? v
  | _ => none
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

private def positionalArgs (args : List Argument) : List Value :=
  args.filterMap fun
    | .pos v => some v
    | .keyword _ _ => none

private def keywordArgs (args : List Argument) (key : Name) : List Value :=
  args.filterMap fun
    | .keyword k v => if k == key then some v else none
    | .pos _ => none

/-- Look up parameter `key` at 0-based positional index `posIdx`: keyword takes
precedence if present, otherwise the `posIdx`-th positional argument. -/
private def paramArg? (args : List Argument) (key : Name) (posIdx : Nat) : Option Value :=
  (keywordArgs args key).head? <|> (positionalArgs args)[posIdx]?

/-- Collect all values supplied for parameter `key` either by keyword or at
0-based positional index `posIdx` (conservative if a caller duplicates a flag). -/
private def allParamArgs (args : List Argument) (key : Name) (posIdx : Nat) : List Value :=
  let kws := keywordArgs args key
  match (positionalArgs args)[posIdx]? with
  | some v => v :: kws
  | none => kws

/-- `true` iff `v` is the syntactic integer literal `-1` (local PE in TileScale). -/
private def isLocalPeLiteral : Value → Bool
  | .neg (.integer 1) => true
  | _ => false

/-- `true` iff any supplied PE operand is not the syntactic literal `-1`. -/
private def anyRemotePe (vals : List Value) : Bool :=
  vals.any (fun v => !isLocalPeLiteral v)

private inductive NcFlag where
  | coherent
  | literalTrue
  | dynamic
  deriving BEq

private def isBoolFalse : Value → Bool
  | .boolean false => true
  | _ => false

private def isBoolTrue : Value → Bool
  | .boolean true => true
  | _ => false

/-- Classify `nc` on `T.ld(src, value, scope="gpu", sem="weak", na=False, nc=False, src_pe=-1)`.
Omitted or literal `False` is coherent; literal `True` is `literalTrue`; any other
expression is conservatively `dynamic`. -/
private def classifyNc (args : List Argument) : NcFlag :=
  let vals := allParamArgs args `nc 5
  if vals.isEmpty then .coherent
  else if vals.all isBoolFalse then .coherent
  else if vals.any isBoolTrue then .literalTrue
  else .dynamic

private structure ProcedureEvents where
  calls : List (Name × List Argument) := []
  subscriptWrites : List (Name × Name) := []

private def ProcedureEvents.append (a b : ProcedureEvents) : ProcedureEvents :=
  { calls := a.calls ++ b.calls
    subscriptWrites := a.subscriptWrites ++ b.subscriptWrites }

mutual
private def collectValue : Value → ProcedureEvents
  | .ident _ | .integer _ | .decimal _ | .string _ | .boolean _ => {}
  | .tuple xs | .list xs => collectValueList xs
  | .index _ coords => collectIndexList coords
  | .neg x | .not x | .layoutMap _ x => collectValue x
  | .binary _ x y | .layout x _ y => (collectValue x).append (collectValue y)
  | .conditional a b c =>
      ((collectValue a).append (collectValue b)).append (collectValue c)
  | .call callee args =>
      ProcedureEvents.append { calls := [(callee, args)] } (collectArgList args)
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

private def collectValueList : List Value → ProcedureEvents
  | [] => {}
  | x :: xs => (collectValue x).append (collectValueList xs)
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

private def collectArg : Argument → ProcedureEvents
  | .pos v | .keyword _ v => collectValue v
termination_by a => sizeOf a
decreasing_by all_goals decreasing_tactic

private def collectArgList : List Argument → ProcedureEvents
  | [] => {}
  | a :: as => (collectArg a).append (collectArgList as)
termination_by as => sizeOf as
decreasing_by all_goals decreasing_tactic

private def collectIndex : Index → ProcedureEvents
  | .atIndex v => collectValue v
  | .slice (some a) (some b) => (collectValue a).append (collectValue b)
  | .slice (some x) none | .slice none (some x) => collectValue x
  | .slice none none => {}
termination_by ix => sizeOf ix
decreasing_by all_goals decreasing_tactic

private def collectIndexList : List Index → ProcedureEvents
  | [] => {}
  | ix :: ixs => (collectIndex ix).append (collectIndexList ixs)
termination_by ixs => sizeOf ixs
decreasing_by all_goals decreasing_tactic
end

private def collectPlace (writeTag : Name) : Place → ProcedureEvents
  | .variable _ | .unpack _ => {}
  | .index buf coords =>
      ProcedureEvents.append { subscriptWrites := [(buf, writeTag)] } (collectIndexList coords)

mutual
private def collectStmt : Statement → ProcedureEvents
  | .assign dst val =>
      (collectPlace `subscript_assign dst).append (collectValue val)
  | .annotate _ shape dtype =>
      (collectValue shape).append (collectValue dtype)
  | .update dst _ val =>
      (collectPlace `subscript_update dst).append (collectValue val)
  | .invoke callee args =>
      ProcedureEvents.append { calls := [(callee, args)] } (collectArgList args)
  | .ret val | .assertStatic val _ => collectValue val
  | .branch cond yes no =>
      ((collectValue cond).append (collectStmtList yes)).append (collectStmtList no)
  | .loop _ _ args body | .kernel args _ body =>
      (collectArgList args).append (collectStmtList body)
  | .role val body | .whileLoop val body =>
      (collectValue val).append (collectStmtList body)
  | .breakLoop | .continueLoop => {}
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

private def collectStmtList : List Statement → ProcedureEvents
  | [] => {}
  | s :: ss => (collectStmt s).append (collectStmtList ss)
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

private structure WriteSummary where
  peerWrites : List (Name × Name) := []
  unresolvedPeerWrites : List Name := []
  localWrites : List (Name × Name) := []
  unresolvedLocalWrites : List Name := []

private def WriteSummary.recordPeerWrite (w : WriteSummary) (callee : Name) (dstOpt : Option Value) :
    WriteSummary :=
  match dstOpt >>= bufferBase? with
  | some buf => { w with peerWrites := w.peerWrites ++ [(buf, callee)] }
  | none => { w with unresolvedPeerWrites := w.unresolvedPeerWrites ++ [callee] }

private def WriteSummary.recordLocalWrite (w : WriteSummary) (callee : Name) (dstOpt : Option Value) :
    WriteSummary :=
  match dstOpt >>= bufferBase? with
  | some buf => { w with localWrites := w.localWrites ++ [(buf, callee)] }
  | none => { w with unresolvedLocalWrites := w.unresolvedLocalWrites ++ [callee] }

private def summarizeCallWrite (w : WriteSummary) (callee : Name) (args : List Argument) :
    WriteSummary :=
  match callee with
  -- T.st(dst, value, scope="gpu", sem="weak", na=False, dst_pe=-1)
  | `T.st =>
      let dstOpt := paramArg? args `dst 0
      if anyRemotePe (allParamArgs args `dst_pe 5) then
        w.recordPeerWrite callee dstOpt
      else
        w.recordLocalWrite callee dstOpt
  -- T.atom_add(dst, value, scope="gpu", sem="relaxed", dst_pe=-1)
  | `T.atom_add =>
      let dstOpt := paramArg? args `dst 0
      if anyRemotePe (allParamArgs args `dst_pe 4) then
        w.recordPeerWrite callee dstOpt
      else
        w.recordLocalWrite callee dstOpt
  -- T.atomic_add(dst, value, ..., dst_pe=-1)
  | `T.atomic_add =>
      let dstOpt := paramArg? args `dst 0
      if anyRemotePe (keywordArgs args `dst_pe) then
        w.recordPeerWrite callee dstOpt
      else
        w.recordLocalWrite callee dstOpt
  -- T.copy(src, dst, ..., dst_pe=-1) / T.tma_copy(src, dst, ..., dst_pe=-1)
  | `T.copy | `T.tma_copy =>
      let dstOpt := paramArg? args `dst 1
      if anyRemotePe (keywordArgs args `dst_pe) then
        w.recordPeerWrite callee dstOpt
      else
        w.recordLocalWrite callee dstOpt
  -- T.put_block / T.put_warp / T.put_thread / T.put_tile(src, dst, size, dst_pe=-1)
  | `T.put_block | `T.put_warp | `T.put_thread | `T.put_tile =>
      let dstOpt := paramArg? args `dst 1
      let peVals := allParamArgs args `dst_pe 3
      if !peVals.isEmpty && peVals.all isLocalPeLiteral then
        w.recordLocalWrite callee dstOpt
      else
        w.recordPeerWrite callee dstOpt
  -- T.multimem_st(src, dst) / T.multimem_red(src, dst, ...) / T.multimem_tma_store(src, dst, ...)
  | `T.multimem_st | `T.multimem_red | `T.multimem_tma_store =>
      w.recordPeerWrite callee (paramArg? args `dst 1)
  -- T.multimem_signal(addr, value) / T.multimem_signal_add(addr, value)
  | `T.multimem_signal | `T.multimem_signal_add =>
      w.recordPeerWrite callee (paramArg? args `addr 0)
  -- Local buffer writes
  | `T.fill | `T.clear =>
      w.recordLocalWrite callee (paramArg? args `buffer 0)
  | _ => w

private def summarizeWrites (events : ProcedureEvents) : WriteSummary :=
  let init : WriteSummary := { localWrites := events.subscriptWrites }
  events.calls.foldl (fun w (callee, args) => summarizeCallWrite w callee args) init

/-- Inspect one `T.ld` call against the procedure's collected write summary. -/
private def checkLoadCall (procName : Name) (writes : WriteSummary) (args : List Argument) :
    List NoncoherentViolation :=
  match classifyNc args with
  | .coherent => []
  | ncFlag =>
      let ncLit := ncFlag == .literalTrue
      let remoteRead := anyRemotePe (allParamArgs args `src_pe 6)
      let buf? := (paramArg? args `src 0) >>= bufferBase?
      let vUnresolvedLoad : List NoncoherentViolation :=
        if buf?.isNone then
          [⟨procName, none, ncLit, remoteRead, .unresolvedLoadBuffer⟩]
        else []
      let vUnresolvedPeer : List NoncoherentViolation :=
        match writes.unresolvedPeerWrites.head? with
        | some wCallee => [⟨procName, buf?, ncLit, remoteRead, .unresolvedPeerWrite wCallee⟩]
        | none => []
      let vPeerWritten : List NoncoherentViolation :=
        match buf? with
        | some buf =>
            match writes.peerWrites.find? (fun (b, _) => b == buf) with
            | some (_, wCallee) =>
                [⟨procName, some buf, ncLit, remoteRead, .peerWrittenBuffer wCallee⟩]
            | none => []
        | none => []
      let vRemoteLocal : List NoncoherentViolation :=
        if remoteRead then
          let direct :=
            match buf? with
            | some buf =>
                match writes.localWrites.find? (fun (b, _) => b == buf) with
                | some (_, wCallee) =>
                    [⟨procName, some buf, ncLit, true, .remoteReadOfLocalWrite wCallee⟩]
                | none => []
            | none => []
          let unresolved :=
            match writes.unresolvedLocalWrites.head? with
            | some wCallee =>
                [⟨procName, buf?, ncLit, true, .unresolvedLocalWriteForRemoteRead wCallee⟩]
            | none => []
          direct ++ unresolved
        else []
      vUnresolvedLoad ++ vUnresolvedPeer ++ vPeerWritten ++ vRemoteLocal

private def checkProcedure (proc : Procedure) : List NoncoherentViolation :=
  let events := collectStmtList proc.body
  let writes := summarizeWrites events
  events.calls.flatMap fun (callee, args) =>
    if callee == `T.ld then checkLoadCall proc.name writes args else []

/-- Unsigned (#1593). All E-TS5 noncoherent-load violations in a `Program`.
Returns `[]` for `.tileLang` programs. -/
def Program.noncoherentViolations (p : Program) : List NoncoherentViolation :=
  match p.mode with
  | .tileLang => []
  | .tileScale =>
      match p.definition with
      | .direct f => checkProcedure f
      | .factory f macros prim _ =>
          checkProcedure f ++ macros.flatMap checkProcedure ++ checkProcedure prim

/-- Unsigned (#1593). `true` iff the program satisfies the E-TS5 noncoherent-load
source restriction. Always `true` for `.tileLang` programs. -/
def Program.noncoherentLoadsAccepted (p : Program) : Bool :=
  p.noncoherentViolations.isEmpty

/-- Unsigned (#1593). Structured front-end check for E-TS5: returns `.ok ()` when
every `T.ld` satisfies E-TS5, or `.error violations` otherwise. -/
def Program.checkNoncoherentLoads (p : Program) : Except (List NoncoherentViolation) Unit :=
  let vs := p.noncoherentViolations
  if vs.isEmpty then .ok () else .error vs

/-- Unsigned (#1593). Every `.tileLang` program passes the E-TS5 check, so it
never interferes with base TileLang admission. -/
theorem noncoherentLoadsAccepted_tileLang (p : Program) (h : p.mode = .tileLang) :
    p.noncoherentLoadsAccepted = true := by
  simp [Program.noncoherentLoadsAccepted, Program.noncoherentViolations, h]

/-- Unsigned (#1593). `noncoherentLoadsAccepted` holds iff no E-TS5 violation is
reported. -/
theorem noncoherentLoadsAccepted_iff_nil (p : Program) :
    p.noncoherentLoadsAccepted = true ↔ p.noncoherentViolations = [] := by
  simp [Program.noncoherentLoadsAccepted]

/-- Unsigned (#1593). `checkNoncoherentLoads` succeeds iff `noncoherentLoadsAccepted`
is `true`. -/
theorem checkNoncoherentLoads_isOk_iff (p : Program) :
    (p.checkNoncoherentLoads).isOk = p.noncoherentLoadsAccepted := by
  simp only [Program.checkNoncoherentLoads, Program.noncoherentLoadsAccepted]
  cases p.noncoherentViolations <;> rfl

end VeriTile.TileLang
