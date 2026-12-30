import VeriTile.TileLang.DSL.Ast

/-! Unsigned (#1593). Static front-end admission check for the TileScale E-TS5
noncoherent-load source restriction.

Source pin: `documents/dist/PrimitiveSources.md:661-667`, pinned to
`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`,
`tilelang/language/distributed/comm.py:78-85`: `T.ld(..., nc=True)`
"must not be used on memory a peer may write during the kernel".

Scope of "may write during the kernel": this check analyzes each procedure /
kernel body of a `.tileScale` `Program` (inlining calls to the factory's
`@T.macro` helpers with formal-parameter substitution, and failing closed to
unresolved writes on arity/keyword mismatch or exceeded macro nesting depth).
It covers the same kernel only, as E-TS5 states: it does not reason about prior
or subsequent kernel launches, nor does it exempt a peer write behind a branch
guard, rank guard, barrier, or release-acquire wait — E-TS5 excludes `nc=True`
whenever a peer may write the loaded memory during the kernel. For `.tileLang`
programs the check is a no-op (`noncoherentViolations = []`,
`noncoherentLoadsAccepted = true`). -/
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

private def paramName : Parameter → Name
  | .required n | .optional n _ | .tensor n _ _ | .scalar n _ => n

/-- Formal-parameter bindings for an inlined macro body:
`some v` binds the parameter to `v`; `none` marks it as conservatively unresolved. -/
private abbrev MacroEnv := List (Name × Option Value)

private def lookupMacroEnv (env : MacroEnv) (n : Name) : Option (Option Value) :=
  (env.find? (fun (k, _) => k == n)).map Prod.snd

/-- Sentinel expression whose `bufferBase?` is `none`, used when a macro parameter
maps to a non-buffer or unresolved expression. -/
private def unresolvedMacroExpr : Value :=
  .call `unresolved_macro_arg []

mutual
private def substValue (env : MacroEnv) : Value → Value
  | .ident n =>
      match lookupMacroEnv env n with
      | some (some v) => v
      | some none => unresolvedMacroExpr
      | none => .ident n
  | .integer k => .integer k
  | .decimal s => .decimal s
  | .string s => .string s
  | .boolean b => .boolean b
  | .tuple xs => .tuple (substValueList env xs)
  | .list xs => .list (substValueList env xs)
  | .index b cs =>
      let cs' := substIndexList env cs
      match lookupMacroEnv env b with
      | none => .index b cs'
      | some (some v) =>
          match bufferBase? v with
          | some base => .index base cs'
          | none => unresolvedMacroExpr
      | some none => unresolvedMacroExpr
  | .neg x => .neg (substValue env x)
  | .not x => .not (substValue env x)
  | .binary op x y => .binary op (substValue env x) (substValue env y)
  | .conditional a b c =>
      .conditional (substValue env a) (substValue env b) (substValue env c)
  | .call callee args => .call callee (substArgList env args)
  | .layout s cs m => .layout (substValue env s) cs (substValue env m)
  | .layoutMap b l => .layoutMap b (substValue env l)
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

private def substValueList (env : MacroEnv) : List Value → List Value
  | [] => []
  | x :: xs => substValue env x :: substValueList env xs
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

private def substArg (env : MacroEnv) : Argument → Argument
  | .pos v => .pos (substValue env v)
  | .keyword k v => .keyword k (substValue env v)
termination_by a => sizeOf a
decreasing_by all_goals decreasing_tactic

private def substArgList (env : MacroEnv) : List Argument → List Argument
  | [] => []
  | a :: as => substArg env a :: substArgList env as
termination_by as => sizeOf as
decreasing_by all_goals decreasing_tactic

private def substIndex (env : MacroEnv) : Index → Index
  | .atIndex v => .atIndex (substValue env v)
  | .slice (some a) (some b) => .slice (some (substValue env a)) (some (substValue env b))
  | .slice (some x) none => .slice (some (substValue env x)) none
  | .slice none (some x) => .slice none (some (substValue env x))
  | .slice none none => .slice none none
termination_by ix => sizeOf ix
decreasing_by all_goals decreasing_tactic

private def substIndexList (env : MacroEnv) : List Index → List Index
  | [] => []
  | ix :: ixs => substIndex env ix :: substIndexList env ixs
termination_by ixs => sizeOf ixs
decreasing_by all_goals decreasing_tactic
end

private def bindMacroEnv (params : List Parameter) (args : List Argument) : Option MacroEnv := do
  let pos := positionalArgs args
  let mut out : MacroEnv := []
  let mut idx := 0
  for p in params do
    let pn := paramName p
    match keywordArgs args pn with
    | [v] => out := out ++ [(pn, some v)]
    | _ :: _ :: _ => none
    | [] =>
        match pos[idx]? with
        | some v =>
            out := out ++ [(pn, some v)]
            idx := idx + 1
        | none =>
            match p with
            | .optional _ dflt => out := out ++ [(pn, some dflt)]
            | .required _ | .tensor _ _ _ | .scalar _ _ => none
  if idx < pos.length then none
  let validKeys := params.map paramName
  if args.any (fun | .keyword k _ => !validKeys.contains k | .pos _ => false) then none
  some out

private structure ProcedureEvents where
  calls : List (Name × List Argument) := []
  subscriptWrites : List (Name × Name) := []
  unresolvedPeerWrites : List Name := []
  unresolvedLocalWrites : List Name := []

private def ProcedureEvents.append (a b : ProcedureEvents) : ProcedureEvents :=
  { calls := a.calls ++ b.calls
    subscriptWrites := a.subscriptWrites ++ b.subscriptWrites
    unresolvedPeerWrites := a.unresolvedPeerWrites ++ b.unresolvedPeerWrites
    unresolvedLocalWrites := a.unresolvedLocalWrites ++ b.unresolvedLocalWrites }

-- Single-pass AST event collector parameterized by a handler `onMacro` for calls
-- whose callee matches a factory `@T.macro`.
mutual
private def collectValueWith (macros : List Procedure) (env : MacroEnv)
    (onMacro : Procedure → List Argument → ProcedureEvents) : Value → ProcedureEvents
  | .ident _ | .integer _ | .decimal _ | .string _ | .boolean _ => {}
  | .tuple xs | .list xs => collectValueListWith macros env onMacro xs
  | .index _ coords => collectIndexListWith macros env onMacro coords
  | .neg x | .not x | .layoutMap _ x => collectValueWith macros env onMacro x
  | .binary _ x y | .layout x _ y =>
      (collectValueWith macros env onMacro x).append (collectValueWith macros env onMacro y)
  | .conditional a b c =>
      ((collectValueWith macros env onMacro a).append (collectValueWith macros env onMacro b)).append
        (collectValueWith macros env onMacro c)
  | .call callee args =>
      let argEvents := collectArgListWith macros env onMacro args
      let args' := substArgList env args
      match macros.find? (fun m => m.name == callee) with
      | some m => argEvents.append (onMacro m args')
      | none => ProcedureEvents.append { calls := [(callee, args')] } argEvents
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

private def collectValueListWith (macros : List Procedure) (env : MacroEnv)
    (onMacro : Procedure → List Argument → ProcedureEvents) : List Value → ProcedureEvents
  | [] => {}
  | x :: xs =>
      (collectValueWith macros env onMacro x).append (collectValueListWith macros env onMacro xs)
termination_by xs => sizeOf xs
decreasing_by all_goals decreasing_tactic

private def collectArgWith (macros : List Procedure) (env : MacroEnv)
    (onMacro : Procedure → List Argument → ProcedureEvents) : Argument → ProcedureEvents
  | .pos v | .keyword _ v => collectValueWith macros env onMacro v
termination_by a => sizeOf a
decreasing_by all_goals decreasing_tactic

private def collectArgListWith (macros : List Procedure) (env : MacroEnv)
    (onMacro : Procedure → List Argument → ProcedureEvents) : List Argument → ProcedureEvents
  | [] => {}
  | a :: as =>
      (collectArgWith macros env onMacro a).append (collectArgListWith macros env onMacro as)
termination_by as => sizeOf as
decreasing_by all_goals decreasing_tactic

private def collectIndexWith (macros : List Procedure) (env : MacroEnv)
    (onMacro : Procedure → List Argument → ProcedureEvents) : Index → ProcedureEvents
  | .atIndex v => collectValueWith macros env onMacro v
  | .slice (some a) (some b) =>
      (collectValueWith macros env onMacro a).append (collectValueWith macros env onMacro b)
  | .slice (some x) none | .slice none (some x) => collectValueWith macros env onMacro x
  | .slice none none => {}
termination_by ix => sizeOf ix
decreasing_by all_goals decreasing_tactic

private def collectIndexListWith (macros : List Procedure) (env : MacroEnv)
    (onMacro : Procedure → List Argument → ProcedureEvents) : List Index → ProcedureEvents
  | [] => {}
  | ix :: ixs =>
      (collectIndexWith macros env onMacro ix).append (collectIndexListWith macros env onMacro ixs)
termination_by ixs => sizeOf ixs
decreasing_by all_goals decreasing_tactic
end

private def collectPlaceWith (macros : List Procedure) (env : MacroEnv)
    (onMacro : Procedure → List Argument → ProcedureEvents)
    (writeTag : Name) : Place → ProcedureEvents
  | .variable _ | .unpack _ => {}
  | .index buf coords =>
      let coordEvents := collectIndexListWith macros env onMacro coords
      let writeEv : ProcedureEvents :=
        match lookupMacroEnv env buf with
        | none => { subscriptWrites := [(buf, writeTag)] }
        | some (some v) =>
            match bufferBase? v with
            | some base => { subscriptWrites := [(base, writeTag)] }
            | none => { unresolvedLocalWrites := [writeTag] }
        | some none => { unresolvedLocalWrites := [writeTag] }
      writeEv.append coordEvents

mutual
private def collectStmtWith (macros : List Procedure) (env : MacroEnv)
    (onMacro : Procedure → List Argument → ProcedureEvents) : Statement → ProcedureEvents
  | .assign dst val =>
      (collectPlaceWith macros env onMacro `subscript_assign dst).append
        (collectValueWith macros env onMacro val)
  | .annotate _ shape dtype =>
      (collectValueWith macros env onMacro shape).append (collectValueWith macros env onMacro dtype)
  | .update dst _ val =>
      (collectPlaceWith macros env onMacro `subscript_update dst).append
        (collectValueWith macros env onMacro val)
  | .invoke callee args =>
      let argEvents := collectArgListWith macros env onMacro args
      let args' := substArgList env args
      match macros.find? (fun m => m.name == callee) with
      | some m => argEvents.append (onMacro m args')
      | none => ProcedureEvents.append { calls := [(callee, args')] } argEvents
  | .ret val | .assertStatic val _ => collectValueWith macros env onMacro val
  | .branch cond yes no =>
      ((collectValueWith macros env onMacro cond).append
        (collectStmtListWith macros env onMacro yes)).append
        (collectStmtListWith macros env onMacro no)
  | .loop _ _ args body | .kernel args _ body =>
      (collectArgListWith macros env onMacro args).append
        (collectStmtListWith macros env onMacro body)
  | .role val body | .whileLoop val body =>
      (collectValueWith macros env onMacro val).append
        (collectStmtListWith macros env onMacro body)
  | .breakLoop | .continueLoop => {}
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

private def collectStmtListWith (macros : List Procedure) (env : MacroEnv)
    (onMacro : Procedure → List Argument → ProcedureEvents) : List Statement → ProcedureEvents
  | [] => {}
  | s :: ss =>
      (collectStmtWith macros env onMacro s).append (collectStmtListWith macros env onMacro ss)
termination_by ss => sizeOf ss
decreasing_by all_goals decreasing_tactic
end

/-- Collect procedure events, expanding `@T.macro` calls up to `fuel` levels deep.
When `fuel` is exhausted or macro arguments do not match parameters, conservatively
records unresolved peer/local writes for that macro call so E-TS5 never silently
misses a macro write. -/
private def expandAndCollect (macros : List Procedure) :
    Nat → MacroEnv → List Statement → ProcedureEvents
  | 0, env, body =>
      collectStmtListWith macros env
        (fun m _ => { unresolvedPeerWrites := [m.name], unresolvedLocalWrites := [m.name] })
        body
  | fuel + 1, env, body =>
      collectStmtListWith macros env
        (fun m args =>
          match bindMacroEnv m.params args with
          | some mEnv => expandAndCollect macros fuel mEnv m.body
          | none =>
              let fallbackEnv : MacroEnv := m.params.map (fun p => (paramName p, none))
              let bodyEv := expandAndCollect macros 0 fallbackEnv m.body
              bodyEv.append
                { unresolvedPeerWrites := [m.name], unresolvedLocalWrites := [m.name] })
        body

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
  -- T.st(dst, value, scope="gpu", sem="weak", na=False, dst_pe=-1) (comm.py at 71e71457)
  | `T.st =>
      let dstOpt := paramArg? args `dst 0
      if anyRemotePe (allParamArgs args `dst_pe 5) then
        w.recordPeerWrite callee dstOpt
      else
        w.recordLocalWrite callee dstOpt
  -- T.atom_add(target, value, scope="gpu", sem="relaxed") (comm.py:122 at 71e71457, no dst_pe)
  | `T.atom_add =>
      w.recordLocalWrite callee (paramArg? args `target 0)
  -- TS-ATOM at 71e71457, atomic.py:185–195 and :304. The paired form
  -- omits memory_order and both TMA options before dst_pe.
  | `T.atomic_add | `T.atomic_addx2 =>
      let dstOpt := paramArg? args `dst 0
      let peIndex := if callee == `T.atomic_addx2 then 3 else 6
      if anyRemotePe (allParamArgs args `dst_pe peIndex) then
        w.recordPeerWrite callee dstOpt
      else
        w.recordLocalWrite callee dstOpt
  -- T.copy(src, dst, ..., dst_pe=-1) / T.tma_copy(src, dst, ..., dst_pe=-1) (copy_op.py at 71e71457)
  | `T.copy | `T.tma_copy =>
      let dstOpt := paramArg? args `dst 1
      if anyRemotePe (keywordArgs args `dst_pe) then
        w.recordPeerWrite callee dstOpt
      else
        w.recordLocalWrite callee dstOpt
  -- T.put_block / T.put_warp(src, dst, size, dst_pe=-1) (comm.py at 71e71457)
  | `T.put_block | `T.put_warp =>
      let dstOpt := paramArg? args `dst 1
      let peVals := allParamArgs args `dst_pe 3
      if !peVals.isEmpty && peVals.all isLocalPeLiteral then
        w.recordLocalWrite callee dstOpt
      else
        w.recordPeerWrite callee dstOpt
  -- T.get_block / T.get_warp(src, dst, size, src_pe=-1, ...) (comm.py:31-66 at 71e71457):
  -- reads from src (possibly remote src_pe) and writes to local dst.
  | `T.get_block | `T.get_warp =>
      w.recordLocalWrite callee (paramArg? args `dst 1)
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
  let init : WriteSummary :=
    { localWrites := events.subscriptWrites
      unresolvedPeerWrites := events.unresolvedPeerWrites
      unresolvedLocalWrites := events.unresolvedLocalWrites }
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

private def checkProcedure (macros : List Procedure) (proc : Procedure) : List NoncoherentViolation :=
  let events := expandAndCollect macros (macros.length + 1) [] proc.body
  let writes := summarizeWrites events
  events.calls.flatMap fun (callee, args) =>
    if callee == `T.ld then checkLoadCall proc.name writes args else []

/-- Unsigned (#1593). All E-TS5 noncoherent-load violations in a `Program`.
Returns `[]` for `.tileLang` programs. For factories, macro calls in the kernel
body are expanded (failing closed on arity mismatch or exceeded nesting depth)
so peer writes inside `@T.macro` helpers are checked against `T.ld(..., nc=True)`. -/
def Program.noncoherentViolations (p : Program) : List NoncoherentViolation :=
  match p.mode with
  | .tileLang => []
  | .tileScale =>
      match p.definition with
      | .direct f => checkProcedure [] f
      | .factory f macros prim _ =>
          checkProcedure macros f ++ macros.flatMap (checkProcedure macros) ++
            checkProcedure macros prim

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
