import VeriTile.TileLang.Scale.CursorNested

/-! UNSIGNED (#3031 F1, owner list 85; review fixes per 8144846914, 8144877412 & 8147982605):
front-end loop-barrier reading for unconditional CTA-wide `T.sync_threads()` and named group
`T.sync_threads(id, count)` barriers inside loops.

### Motivation
In the DeepEP token loops (`k25Outer` `DD:332`/`DD:410`, `k26Outer` `DD:601`/`DD:652`,
`k28Loop` `DC:171`/`DC:216`, `k25Recv` `DD:451`/`DD:461`/`DD:509`, `k26Recv`
`DD:693`/`DD:703`/`DD:738`), unconditional `T.sync_threads(groupId, count)` barriers stand at the
top level of each loop body (`groupId = responsible_rank` for K25/K26, `send_rank_id` for K28).
The local executor (`Exec.execStmt`) lists neither `T.sync_threads()` nor `T.sync_threads(id, n)`
in `tileSignature?`/`tileSignatureAt` (keeping `TokenLoopReceiverRound.k26Refused_unlisted`
untouched).

### Design (zero-move additive module; differences from `Nested.checkS` noted explicitly)
1. **Group-uniformity specification (`BarrierGroupConfig`) & fixed-point loop checker
   (`checkLoopBarriers`):**
   - Extends `Nested.uniformV` (`DL-120`) with an explicit `BarrierGroupConfig` (all premises
     recorded in `DL-178` of `documents/LimitsRegister.md`):
     - `uniformScalars`: scalar names uniform across the barrier group on entry;
     - `groupId`: optional barrier-group partition identifier (`some `responsible_rank` for K25/K26,
       `some `send_rank_id` for K28; `none` for CTA-wide specs). When `groupId.isSome`, 0-arg
       CTA-wide `T.sync_threads()` is refused with `ctaBarrierInGroupSpecRefusal` because a
       group-uniform spec does not establish CTA-wide uniformity (R1c).
     - `groupUniformRegions`: memory regions whose reads at group-uniform indices are uniform
       across the barrier group (explicitly naming the group-uniformity obligation: read-only
       `is_token_in_rank` for K25/K26 sender loops, and broadcast `shared_channel_tail_idx` after
       `DD:461`/`DD:703` for K25/K26 receiver loops; empty `[]` for K28).
   - **Divergence through `break`/`continue`/`return`/`T.thread_return()` and `.role` bodies
     (F1-b, R1a, R1b, R1d, R1e, #2596):** `checkS`/`checkL` track `mayExit : Bool`, propagate inner
     `uniY`/`uniN` out of uniform branches (`if u' then uniY && uniN else uni && !(exitY || exitN)`
     so nested `if True: [if tx == 0: break]` or `if True: [if tx == 0: T.thread_return()]` flips
     `uni` to `false` for subsequent barriers, R1b), pre-scan every `.loop` and `.whileLoop` body
     for a divergent `break` or `T.thread_return()` (`FlowOut.divBreak`, `FlowOut.divRet`, R1a) so
     a thread-dependent `break` or `T.thread_return()` even AFTER a barrier forces the whole loop
     body to be checked at `uni = false` and refuses any barrier inside it with
     `divergentBarrierRefusal`, propagate thread-exiting `T.thread_return()` across enclosing loops
     (`divRet := rBody.divRet || (rBody.divBreak && rBody.mayRet)`), refuse `.ret` unconditionally
     in a checked body with `returnInCheckedBodyRefusal` (R1d) while admitting uniform
     `T.thread_return()` and refusing divergent `T.thread_return()` before/around a barrier with
     `divergentBarrierRefusal` (#2596), refuse nested `.kernel` statements with
     `nestedKernelInCheckedBodyRefusal` (#3098), and propagate any exit inside a `.role` body
     (checked at `uni = false`) to the enclosing block and loop divergence check (R1e).
   - **Named-barrier operand check (F1-b, R6b):** `T.sync_threads(id, count)` requires both
     positional operands: `count` must be group-uniform (refusing `lane_id`, `tx`, etc.). When
     `spec.groupId = some gid`, `id` MUST be `.ident gid` (refusing constant ids such as
     `T.sync_threads(1, 96)` and undeclared per-thread ids with `invalidBarrierIdRefusal`, R6b);
     when `spec.groupId = none`, `id` must be group-uniform.
   - **Whole `while` loop header check (F1-c, Item 3):** for `.whileLoop c body`, computes the
     greatest fixed point `uFix ⊆ u` of scalar names that stay group-uniform at both normal body
     exit and any `continue` exit, checks `groupUniformV spec uFix c` and `!rBody.divBreak`, and
     checks `body` under `uni && cUni && !rBody.divBreak`. Thus `[.whileLoop outerC k25Outer]`,
     `[.whileLoop outerC k26Outer]`, `[.whileLoop outerC k28Loop]`, `[.whileLoop recvC k25Recv]`,
     and `[.whileLoop recvC k26Recv]` are all checked WITH their `while` headers.
2. **Relational named-barrier & `alloc_var` step (`BarrierExecStep`, Option (a)):**
   - `T.sync_threads()` appends `BarrierEvent.cta`, stepping `f` to `{ f with memory := σ' }` for
     any `σ' : DistState` while keeping lexical bindings (`names`/`fixed`/`floats`).
   - `T.sync_threads(id, count)` (in `.tileScale` mode) evaluates `id` and `count` in `f` with
     `0 < count`, appends `BarrierEvent.named id count`, and steps `f` to `{ f with memory := σ' }`
     for any `σ' : DistState` while keeping lexical bindings. Matching `count` to the actual thread
     count of the `id` group and ensuring every thread in that group arrives remain launch-level /
     `#1557` premises (`DL-178`).
   - Uninitialized `n = T.alloc_var("int32")` (when `n ∉ f.fixed`) binds `(n, .integer z)` for
     **any** `z : Int` (relational leaf — does not pin `0`).
   - Every other statement delegates directly to `Exec.execStmt ctx f st`, preserving the barrier
     event trace `tr`.
3. **Guarded execution (`GuardedStep`):** requires `checkLoopBarriers spec body = .ok ()` together
   with `BarrierExecStep`, and is wired directly into `TokenLoopBarrierExec.execBarrierReading` so
   divergent bodies have no barrier step on the reading itself.

### Boundaries (zero signed-text change; see `DL-178`)
`checkLoopBarriers` is a syntactic guard under the premises stated in `DL-178`; no theorem proves
semantic group-uniformity from a multi-thread run. Under Option (a) (owner list 86 item 1),
`BarrierExecStep` steps `f.memory` arbitrarily across every barrier while preserving lexical
bindings (`TokenLoopBarrierExec.execBarrierReadingWith ... (PreserveReadOnly V)` preserves only a
designated read-only region `V` backed by a kernel write-set lemma). Cross-thread S2 memory
ordering stays gated on signed row D8 for `T.sync_threads()` and `#1557` for named
`T.sync_threads(id, n)`. Touches no frozen definitions or statements. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.TileLang VeriTile.TileLang.Exec

namespace LoopBarrier

/-- Refusal message when `T.sync_threads` occurs under a thread-dependent condition or after a
thread-dependent `break`/`continue`/`T.thread_return()`. -/
def divergentBarrierRefusal : String :=
  "sync_threads under a thread-dependent condition"

/-- Refusal message when a 2-arg named barrier has a non-uniform arrive count. -/
def nonUniformCountRefusal : String :=
  "sync_threads arrive_count is not group-uniform"

/-- Refusal message when a 2-arg named barrier uses an undeclared or non-uniform barrier id. -/
def invalidBarrierIdRefusal : String :=
  "sync_threads barrier_id is neither group-uniform nor the declared groupId"

/-- Refusal message when `T.sync_threads` has an unsupported arity or keyword arguments. -/
def badBarrierArityRefusal : String :=
  "T.sync_threads takes no operand or two positional operands (barrier_id, arrive_count)"

/-- Refusal message when a 0-arg CTA-wide `T.sync_threads()` is checked under a named barrier-group
spec (`spec.groupId.isSome`), whose `uniformScalars` and `groupUniformRegions` establish only
group-uniformity rather than CTA-wide uniformity (review R1c). -/
def ctaBarrierInGroupSpecRefusal : String :=
  "0-arg CTA-wide sync_threads requires a CTA-wide spec (groupId := none)"

/-- Refusal message when a `return` statement appears in a loop-barrier checked body (review R1d). -/
def returnInCheckedBodyRefusal : String :=
  "return statement is not admitted in a loop-barrier checked body"

/-- Refusal message when a nested `T.Kernel` launch appears inside a loop-barrier checked body
(#3034 review non-blocking follow-up: `Syntax.lean` parses `with T.Kernel(...) as ...` as any
`tlStmt`, and `Program.threadBody` passes `.kernel` through, so `checkS` refuses it explicitly
rather than falling into the catch-all arm). -/
def nestedKernelInCheckedBodyRefusal : String :=
  "nested T.Kernel launch is not admitted in a loop-barrier checked body"

/-- Explicit barrier-group uniformity specification passed to `checkLoopBarriers`. -/
structure BarrierGroupConfig where
  /-- Scalar names uniform across all threads in the barrier group on entry. -/
  uniformScalars : List Name := []
  /-- Declared group-partition id name for 2-arg `T.sync_threads(id, count)`
  (e.g. `some `responsible_rank` for K25/K26 `DD:410/461/509/652/703/738`,
  `some `send_rank_id` for K28 `DC:216`). `none` permits only uniform barrier ids / 0-arg barriers. -/
  groupId : Option Name := none
  /-- Memory regions whose reads at group-uniform indices yield the same value for every thread in
  the same `groupId` group (e.g. read-only `is_token_in_rank` for K25/K26 sender loops; broadcast
  `shared_channel_tail_idx` for K25/K26 receiver loops). -/
  groupUniformRegions : List Name := []
  deriving DecidableEq, Repr

/-- Default CTA-wide specification: no extra uniform scalars, no named group id, no group-uniform
memory regions. -/
def defaultGroupConfig : BarrierGroupConfig := {}

/-- Recognises a syntactically valid `T.sync_threads()` (0-arg) or `T.sync_threads(id, n)` (2-arg)
call statement. -/
def isSyncThreads : Statement → Bool
  | .invoke `T.sync_threads [] => Bool.true
  | .invoke `T.sync_threads [.pos _, .pos _] => Bool.true
  | _ => Bool.false

/-- Recognises an uninitialized scalar `int32` declaration `n = T.alloc_var("int32")` (as at
K25 `DD:341` and K26 `DD:610` before `Scale.scopedBody` lowers scalar allocations). -/
def isScalarAllocVar : Statement → Bool
  | .assign (.variable _) (.call `T.alloc_var [.pos (.string "int32")]) => Bool.true
  | .assign (.variable _) (.call `T.alloc_var [.pos (.ident `T.int32)]) => Bool.true
  | _ => Bool.false

private def dropNames (u ns : List Name) : List Name :=
  u.filter fun n => !ns.contains n

private def addName (u : List Name) (n : Name) : List Name :=
  if u.contains n then u else n :: u

private def intersectNames (a b : List Name) : List Name :=
  a.filter fun n => b.contains n

/- Value uniformity extending `Nested.uniformV` (`DL-120`) with `spec.groupId` and reads of
`spec.groupUniformRegions` at group-uniform indices, plus pure scalar arithmetic (`T.min`/`T.max`/
`T.ceildiv`/`T.truncdiv`/`T.cast`) over uniform operands. -/
mutual
def groupUniformV (spec : BarrierGroupConfig) (u : List Name) : Value → Bool
  | .integer _ | .decimal _ | .boolean _ | .string _ => Bool.true
  | .ident n => u.contains n || (spec.groupId == some n)
  | .neg x | .not x => groupUniformV spec u x
  | .binary _ a b => groupUniformV spec u a && groupUniformV spec u b
  | .conditional c t e =>
    groupUniformV spec u c && groupUniformV spec u t && groupUniformV spec u e
  | .tuple xs | .list xs => groupUniformVs spec u xs
  | .index r idxs =>
    spec.groupUniformRegions.contains r && groupUniformIdxs spec u idxs
  | .call fn args =>
    (fn == `T.min || fn == `T.max || fn == `T.ceildiv || fn == `T.truncdiv || fn == `T.cast) &&
    groupUniformAs spec u args
  | _ => Bool.false

def groupUniformVs (spec : BarrierGroupConfig) (u : List Name) : List Value → Bool
  | [] => Bool.true
  | x :: xs => groupUniformV spec u x && groupUniformVs spec u xs

def groupUniformOptV (spec : BarrierGroupConfig) (u : List Name) : Option Value → Bool
  | none => Bool.true
  | some v => groupUniformV spec u v

def groupUniformIdx (spec : BarrierGroupConfig) (u : List Name) : Index → Bool
  | .atIndex v => groupUniformV spec u v
  | .slice a b =>
    groupUniformOptV spec u a && groupUniformOptV spec u b

def groupUniformIdxs (spec : BarrierGroupConfig) (u : List Name) : List Index → Bool
  | [] => Bool.true
  | i :: is => groupUniformIdx spec u i && groupUniformIdxs spec u is

def groupUniformAs (spec : BarrierGroupConfig) (u : List Name) : List Argument → Bool
  | [] => Bool.true
  | .pos v :: xs => groupUniformV spec u v && groupUniformAs spec u xs
  | .keyword _ v :: xs => groupUniformV spec u v && groupUniformAs spec u xs
end

/-- Summary of a statement's effect on `(u, uni, mayExit, divBreak, mayRet, divRet, contU)`:
- `u`: scalar names group-uniform on normal fallthrough;
- `uni`: whether normal fallthrough is still group-uniform (flips to `false` after a non-uniform
  branch that can `break`, `continue`, or `T.thread_return()`, and propagates through enclosing
  uniform branches);
- `mayExit`: whether a `break`, `continue`, or `T.thread_return()` can exit the enclosing loop or
  thread from this statement;
- `divBreak`: whether a `break` or `T.thread_return()` targeting/exiting the immediately enclosing
  loop occurs under `uni = false` (so some threads can leave the loop permanently before the next
  iteration's barrier, review R1a / #2596);
- `mayRet`: whether a thread-terminating `T.thread_return()` (or `.ret`) appears anywhere in this
  statement, including inside nested loops;
- `divRet`: whether a thread-terminating `T.thread_return()` (or `.ret`) can execute under
  divergent control flow (propagates across enclosing loops because a returned thread never
  reconverges after a loop);
- `contU`: optional intersection of uniform scalar sets at every `continue` site exiting the
  immediately enclosing loop (used to compute sound fixed-point loop invariants). -/
private structure FlowOut where
  u : List Name
  uni : Bool
  mayExit : Bool
  divBreak : Bool
  mayRet : Bool
  divRet : Bool
  contU : Option (List Name)

private def mergeOptU : Option (List Name) → Option (List Name) → Option (List Name)
  | none, b => b
  | a, none => a
  | some a, some b => some (intersectNames a b)

/- Dry-run uniform propagation over a loop body (ignoring barrier errors) to compute the greatest
fixed point `uFix ⊆ u` of variables that remain group-uniform at both normal loop-body exit and
every `continue` site exiting the loop. Structural recursion via `fixWhileStep` ensures fast kernel
reduction (`by decide +kernel`). -/
private def fixWhileStep (step : List Name → FlowOut) (u : List Name) : Nat → List Name
  | 0 => []
  | fuel + 1 =>
    let r := step u
    let uEnd := match r.contU with
      | none => r.u
      | some cu => intersectNames r.u cu
    let uNext := intersectNames u uEnd
    if uNext.length == u.length then uNext
    else fixWhileStep step uNext fuel

mutual
private def propS (spec : BarrierGroupConfig) (u : List Name) (uni : Bool) : Statement → FlowOut
  | .breakLoop => ⟨u, uni, Bool.true, !uni, Bool.false, Bool.false, none⟩
  | .continueLoop => ⟨u, uni, Bool.true, Bool.false, Bool.false, Bool.false, some (if uni then u else [])⟩
  | .ret _ => ⟨u, uni, Bool.true, !uni, Bool.true, !uni, none⟩
  | .invoke `T.thread_return _ => ⟨u, uni, Bool.true, !uni, Bool.true, !uni, none⟩
  | .assign (.variable n) v =>
    ⟨if uni && spec.groupId != some n && groupUniformV spec u v then addName u n else dropNames u [n], uni, Bool.false, Bool.false, Bool.false, Bool.false, none⟩
  | .assign (.unpack ns) v =>
    ⟨if uni && (match spec.groupId with | some g => !ns.contains g | none => Bool.true) && groupUniformV spec u v then ns ++ u else dropNames u ns, uni, Bool.false, Bool.false, Bool.false, Bool.false, none⟩
  | .update (.variable n) _ v =>
    ⟨if uni && spec.groupId != some n && u.contains n && groupUniformV spec u v then u else dropNames u [n], uni, Bool.false, Bool.false, Bool.false, Bool.false, none⟩
  | .annotate n _ _ => ⟨dropNames u [n], uni, Bool.false, Bool.false, Bool.false, Bool.false, none⟩
  | .invoke `T.ld (.pos _ :: .pos (.ident n) :: _) => ⟨dropNames u [n], uni, Bool.false, Bool.false, Bool.false, Bool.false, none⟩
  | .branch c yes no =>
    let u' := uni && groupUniformV spec u c
    let ry := propL spec u u' yes
    let rn := propL spec u u' no
    let uAfter := intersectNames ry.u rn.u
    let uniAfter := if u' then ry.uni && rn.uni else uni && !(ry.mayExit || rn.mayExit)
    ⟨uAfter, uniAfter, ry.mayExit || rn.mayExit, ry.divBreak || rn.divBreak,
      ry.mayRet || rn.mayRet, ry.divRet || rn.divRet, mergeOptU ry.contU rn.contU⟩
  | .loop bs _ args body =>
    let w := bs ++ Params.writtenList body
    let uDrop := dropNames u w
    let uArgs := groupUniformAs spec uDrop args
    let bsSafe := bs.filter (fun b => spec.groupId != some b)
    let uBody := (if uArgs then bsSafe else []) ++ uDrop
    let rBody := propL spec uBody (uni && uArgs) body
    let divRet := rBody.divRet || (rBody.divBreak && rBody.mayRet)
    ⟨uDrop, uni && !divRet, rBody.mayRet, divRet, rBody.mayRet, divRet, none⟩
  | .whileLoop c body =>
    let uFix := fixWhileStep (fun u' => propL spec u' Bool.true body) u (u.length + 1)
    let rBody := propL spec uFix (uni && groupUniformV spec uFix c) body
    let cUni := uni && groupUniformV spec uFix c && !rBody.divBreak
    let divRet := rBody.divRet || (rBody.divBreak && rBody.mayRet)
    if cUni then ⟨uFix, uni && !divRet, rBody.mayRet, divRet, rBody.mayRet, divRet, none⟩
    else ⟨dropNames u (Params.writtenList body), uni && !divRet, rBody.mayRet, divRet, rBody.mayRet, divRet, none⟩
  | .role _ body =>
    let w := Params.writtenList body
    let r := propL spec (dropNames u w) Bool.false body
    ⟨dropNames u w, uni && !r.mayExit, r.mayExit, r.divBreak, r.mayRet, r.divRet, r.contU⟩
  | .kernel _ bs body =>
    ⟨dropNames u (bs ++ Params.writtenList body), uni, Bool.false, Bool.false, Bool.false, Bool.false, none⟩
  | _ => ⟨u, uni, Bool.false, Bool.false, Bool.false, Bool.false, none⟩

private def propL (spec : BarrierGroupConfig) (u : List Name) (uni : Bool) : List Statement → FlowOut
  | [] => ⟨u, uni, Bool.false, Bool.false, Bool.false, Bool.false, none⟩
  | s :: ss =>
    let r1 := propS spec u uni s
    let r2 := propL spec r1.u r1.uni ss
    ⟨r2.u, r2.uni, r1.mayExit || r2.mayExit, r1.divBreak || r2.divBreak,
      r1.mayRet || r2.mayRet, r1.divRet || r2.divRet, mergeOptU r1.contU r2.contU⟩
end

private def fixWhileU (spec : BarrierGroupConfig) (u : List Name) (fuel : Nat) (body : List Statement) : List Name :=
  fixWhileStep (fun u' => propL spec u' Bool.true body) u fuel

/- Static barrier uniformity check with `break`/`continue` divergence propagation (R1a, R1b),
group-vs-CTA barrier scope separation (R1c), named-barrier operand checks, and fixed-point `while`
header uniformity. -/
mutual
def checkS (spec : BarrierGroupConfig) (u : List Name) (uni : Bool) :
    Statement → Except String (List Name × Bool × Bool)
  | .invoke `T.sync_threads args =>
    if !uni then
      .error divergentBarrierRefusal
    else match args with
      | [] =>
        if spec.groupId.isSome then .error ctaBarrierInGroupSpecRefusal
        else .ok (u, uni, Bool.false)
      | [.pos idV, .pos cntV] =>
        if !groupUniformV spec u cntV then
          .error nonUniformCountRefusal
        else
          let idOk := match spec.groupId with
            | some gid => match idV with | .ident n => gid == n && u.contains gid | _ => Bool.false
            | none => groupUniformV spec u idV
          if idOk then .ok (u, uni, Bool.false)
          else .error invalidBarrierIdRefusal
      | _ => .error badBarrierArityRefusal
  | .breakLoop | .continueLoop | .invoke `T.thread_return _ =>
    .ok (u, uni, Bool.true)
  | .ret _ =>
    .error returnInCheckedBodyRefusal
  | .assign (.variable n) v =>
    .ok (if uni && spec.groupId != some n && groupUniformV spec u v then addName u n else dropNames u [n], uni, Bool.false)
  | .assign (.unpack ns) v =>
    .ok (if uni && (match spec.groupId with | some g => !ns.contains g | none => Bool.true) && groupUniformV spec u v then ns ++ u else dropNames u ns, uni, Bool.false)
  | .update (.variable n) _ v =>
    .ok (if uni && spec.groupId != some n && u.contains n && groupUniformV spec u v then u else dropNames u [n], uni, Bool.false)
  | .annotate n _ _ => .ok (dropNames u [n], uni, Bool.false)
  | .invoke `T.ld (.pos _ :: .pos (.ident n) :: _) => .ok (dropNames u [n], uni, Bool.false)
  | .branch c yes no => do
    let u' := uni && groupUniformV spec u c
    let (ay, uniY, exitY) ← checkL spec u u' yes
    let (an, uniN, exitN) ← checkL spec u u' no
    let uniAfter := if u' then uniY && uniN else uni && !(exitY || exitN)
    return (intersectNames ay an, uniAfter, exitY || exitN)
  | .loop bs _ args body => do
    let w := bs ++ Params.writtenList body
    let uOuter := dropNames u w
    let uArgs := groupUniformAs spec uOuter args
    let bsSafe := bs.filter (fun b => spec.groupId != some b)
    let uBody := (if uArgs then bsSafe else []) ++ uOuter
    let rBody := propL spec uBody (uni && uArgs) body
    let _ ← checkL spec uBody (uni && uArgs && !rBody.divBreak) body
    let divRet := rBody.divRet || (rBody.divBreak && rBody.mayRet)
    return (uOuter, uni && !divRet, rBody.mayRet)
  | .whileLoop c body => do
    let uFix := fixWhileU spec u (u.length + 1) body
    let cUni := groupUniformV spec uFix c
    let rBody := propL spec uFix (uni && cUni) body
    let _ ← checkL spec uFix (uni && cUni && !rBody.divBreak) body
    let divRet := rBody.divRet || (rBody.divBreak && rBody.mayRet)
    let uAfter := if uni && cUni && !rBody.divBreak then uFix else dropNames u (Params.writtenList body)
    return (uAfter, uni && !divRet, rBody.mayRet)
  | .role _ body => do
    let w := Params.writtenList body
    let (_, _, exitR) ← checkL spec (dropNames u w) Bool.false body
    return (dropNames u w, uni && !exitR, exitR)
  | .kernel .. => .error nestedKernelInCheckedBodyRefusal
  | _ => .ok (u, uni, Bool.false)

def checkL (spec : BarrierGroupConfig) (u : List Name) (uni : Bool) :
    List Statement → Except String (List Name × Bool × Bool)
  | [] => .ok (u, uni, Bool.false)
  | s :: ss => do
    let (u1, uni1, exit1) ← checkS spec u uni s
    let (u2, uni2, exit2) ← checkL spec u1 uni1 ss
    return (u2, uni2, exit1 || exit2)
end

/-- Static gate for a statement list (loop body or whole `while` loop) under `spec`: every
`T.sync_threads(...)` must be group-uniform, with no preceding non-uniform `break`/`continue` and
valid named-barrier operands. -/
def checkLoopBarriers (spec : BarrierGroupConfig) (body : List Statement) : Except String Unit := do
  let _ ← checkL spec spec.uniformScalars Bool.true body

/-- Count of unconditional top-level `T.sync_threads` round boundaries in a statement list. -/
def topLevelBarrierCount : List Statement → Nat
  | [] => 0
  | s :: ss => (if isSyncThreads s then 1 else 0) + topLevelBarrierCount ss

/-- Recorded barrier arrival event in a thread's trace: either CTA-wide `T.sync_threads()` or a
named group barrier `T.sync_threads(id, count)` with evaluated integer operands (`0 < count`). -/
inductive BarrierEvent where
  | cta
  | named (id : Int) (count : Int)
  deriving DecidableEq, Repr

/-- Relational single-thread statement step extended with unconditional CTA / named-group
`T.sync_threads` round boundaries (Option (a): memory may change arbitrarily at the barrier) and
relational uninitialized `T.alloc_var("int32")` declarations:
- `sync0`: `T.sync_threads()` appends `BarrierEvent.cta` and steps `f` to `{ f with memory := σ' }`
  for any `σ' : DistState` (modeling arbitrary writes from peer threads visible after the barrier);
- `sync2`: `T.sync_threads(id, count)` (`.tileScale` mode) evaluates `id` and `count` in `f` with
  `0 < count`, appends `BarrierEvent.named id count`, and steps `f` to `{ f with memory := σ' }`
  for any `σ' : DistState`;
- `allocVar`: `n = T.alloc_var("int32")` (when `n ∉ f.fixed`) binds `(n, .integer z)` for **any**
  `z : Int` (no arbitrary `0`-pinning);
- `exec`: any other statement delegates directly to `Exec.execStmt ctx f st`, preserving `tr`. -/
inductive BarrierExecStep (ctx : Exec.Context) :
    Expr.Frame → List BarrierEvent → Statement → Expr.Frame → List BarrierEvent → Prop where
  | sync0 (f tr) (σ' : Dist.DistState) :
      BarrierExecStep ctx f tr (.invoke `T.sync_threads []) { f with memory := σ' } (tr ++ [.cta])
  | sync2 (f tr idV cntV id cnt) (σ' : Dist.DistState) (hmode : ctx.mode = .tileScale)
      (hid : Expr.eval f idV = .ok (.integer id))
      (hcnt : Expr.eval f cntV = .ok (.integer cnt))
      (hpos : 0 < cnt) :
      BarrierExecStep ctx f tr (.invoke `T.sync_threads [.pos idV, .pos cntV])
        { f with memory := σ' } (tr ++ [.named id cnt])
  | allocVarStr (f tr n z) (hfix : f.fixed.contains n = Bool.false) :
      BarrierExecStep ctx f tr
        (.assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")]))
        { f with names := (n, .integer z) :: f.names } tr
  | allocVarIdent (f tr n z) (hfix : f.fixed.contains n = Bool.false) :
      BarrierExecStep ctx f tr
        (.assign (.variable n) (.call `T.alloc_var [.pos (.ident `T.int32)]))
        { f with names := (n, .integer z) :: f.names } tr
  | exec (f f' tr st) (hns : isSyncThreads st = Bool.false)
      (hna : isScalarAllocVar st = Bool.false)
      (hex : Exec.execStmt ctx f st = .ok f') :
      BarrierExecStep ctx f tr st f' tr

/-- Every `Exec.execStmt` step on a non-sync, non-`alloc_var` statement lifts directly to
`BarrierExecStep` preserving the barrier trace. -/
theorem barrierExecStep_of_execStmt (ctx : Exec.Context) {f f' : Expr.Frame}
    (tr : List BarrierEvent) {st : Statement}
    (hns : isSyncThreads st = Bool.false) (hna : isScalarAllocVar st = Bool.false)
    (h : Exec.execStmt ctx f st = .ok f') :
    BarrierExecStep ctx f tr st f' tr :=
  .exec f f' tr st hns hna h

/-- Every `BarrierExecStep` either records a barrier (preserving lexical bindings `names`/`fixed`/
`floats`, allowing arbitrary post-barrier memory `σ'`, and growing `tr.length` by 1), binds a
relational `alloc_var` scalar (keeping `tr` unchanged), or delegates to `Exec.execStmt` (keeping
`tr` unchanged). -/
theorem barrierExecStep_cases (ctx : Exec.Context) {f f' : Expr.Frame}
    {tr tr' : List BarrierEvent} {st : Statement}
    (h : BarrierExecStep ctx f tr st f' tr') :
    (isSyncThreads st = Bool.true ∧
      ∃ σ' : Dist.DistState, f' = { f with memory := σ' } ∧ tr'.length = tr.length + 1) ∨
    (isScalarAllocVar st = Bool.true ∧
      ∃ n z, (st = .assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")]) ∨
              st = .assign (.variable n) (.call `T.alloc_var [.pos (.ident `T.int32)])) ∧
             f' = { f with names := (n, .integer z) :: f.names } ∧ tr' = tr) ∨
    (isSyncThreads st = Bool.false ∧ isScalarAllocVar st = Bool.false ∧
      Exec.execStmt ctx f st = .ok f' ∧ tr' = tr) := by
  cases h with
  | sync0 _ σ' => exact Or.inl ⟨rfl, σ', rfl, by simp⟩
  | sync2 _ _ _ _ _ σ' _ _ _ _ => exact Or.inl ⟨rfl, σ', rfl, by simp⟩
  | allocVarStr _ n z _ => exact Or.inr (Or.inl ⟨rfl, n, z, Or.inl rfl, rfl, rfl⟩)
  | allocVarIdent _ n z _ => exact Or.inr (Or.inl ⟨rfl, n, z, Or.inr rfl, rfl, rfl⟩)
  | exec _ _ _ hns hna hex => exact Or.inr (Or.inr ⟨hns, hna, hex, rfl⟩)

/-- Plain `T.sync_threads()` has no written scalar names (`Params.writtenNames = []`). -/
theorem sync_threads_0_writtenNames :
    Params.writtenNames (.invoke `T.sync_threads []) = [] := rfl

/-- Guarded leaf predicate for a loop / body `body` under `spec`: `checkLoopBarriers spec body`
MUST succeed, and the statement steps through `BarrierExecStep`. Wired directly into
`TokenLoopBarrierExec.execBarrierReading` so divergent bodies admit no barrier step on the reading
itself. -/
def GuardedStep (ctx : Exec.Context) (spec : BarrierGroupConfig) (body : List Statement)
    (st : Statement) (s s' : Expr.Frame × List BarrierEvent) : Prop :=
  checkLoopBarriers spec body = .ok () ∧
  BarrierExecStep ctx s.1 s.2 st s'.1 s'.2

theorem no_guardedStep_of_divergent (ctx : Exec.Context) (spec : BarrierGroupConfig)
    (body : List Statement) (e : String) (herr : checkLoopBarriers spec body = .error e)
    (st : Statement) (s s' : Expr.Frame × List BarrierEvent) :
    ¬ GuardedStep ctx spec body st s s' := by
  rintro ⟨hok, _⟩
  rw [herr] at hok
  cases hok

/-- A barrier under a non-uniform branch condition is refused by `checkS`. -/
theorem checkS_branch_nonuniform_sync_refused (spec : BarrierGroupConfig) (u : List Name)
    (uni : Bool) (c : Value) (args : List Argument)
    (hnu : groupUniformV spec u c = Bool.false) :
    checkS spec u uni (.branch c [.invoke `T.sync_threads args] []) = .error divergentBarrierRefusal := by
  simp [checkS, checkL, hnu, Bind.bind, Except.bind]

/-- A barrier under a non-uniform branch fails `checkLoopBarriers` with `divergentBarrierRefusal`. -/
theorem checkLoopBarriers_branch_nonuniform_sync_refused (spec : BarrierGroupConfig) (c : Value)
    (args : List Argument) (rest : List Statement)
    (hnu : groupUniformV spec spec.uniformScalars c = Bool.false) :
    checkLoopBarriers spec (.branch c [.invoke `T.sync_threads args] [] :: rest) =
      .error divergentBarrierRefusal := by
  simp [checkLoopBarriers, checkL,
    checkS_branch_nonuniform_sync_refused spec spec.uniformScalars Bool.true c args hnu,
    Bind.bind, Except.bind]

/-- A non-uniform `if c: break` before a barrier fails `checkLoopBarriers` with
`divergentBarrierRefusal` (review F1-b). -/
theorem checkLoopBarriers_break_before_sync_refused (spec : BarrierGroupConfig) (c : Value)
    (args : List Argument) (rest : List Statement)
    (hnu : groupUniformV spec spec.uniformScalars c = Bool.false) :
    checkLoopBarriers spec (.branch c [.breakLoop] [] :: .invoke `T.sync_threads args :: rest) =
      .error divergentBarrierRefusal := by
  simp [checkLoopBarriers, checkL, checkS, hnu, Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- A non-uniform `if c: continue` before a barrier fails `checkLoopBarriers` with
`divergentBarrierRefusal` (review F1-b). -/
theorem checkLoopBarriers_continue_before_sync_refused (spec : BarrierGroupConfig) (c : Value)
    (args : List Argument) (rest : List Statement)
    (hnu : groupUniformV spec spec.uniformScalars c = Bool.false) :
    checkLoopBarriers spec (.branch c [.continueLoop] [] :: .invoke `T.sync_threads args :: rest) =
      .error divergentBarrierRefusal := by
  simp [checkLoopBarriers, checkL, checkS, hnu, Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- A 2-arg named barrier with a non-uniform arrive count (e.g. `T.sync_threads(tx, lane_id)`) is
refused with `nonUniformCountRefusal` (review F1-b). -/
theorem checkLoopBarriers_nonuniform_count_refused (spec : BarrierGroupConfig) (idV cntV : Value)
    (rest : List Statement)
    (hnu : groupUniformV spec spec.uniformScalars cntV = Bool.false) :
    checkLoopBarriers spec (.invoke `T.sync_threads [.pos idV, .pos cntV] :: rest) =
      .error nonUniformCountRefusal := by
  simp [checkLoopBarriers, checkL, checkS, hnu, Bind.bind, Except.bind]

/-- A 2-arg named barrier with an undeclared non-uniform id (e.g. `T.sync_threads(tx, 128)`) is
refused with `invalidBarrierIdRefusal` (review F1-b). -/
theorem checkLoopBarriers_invalid_id_refused (spec : BarrierGroupConfig) (idN : Name) (cntV : Value)
    (rest : List Statement)
    (hcnt : groupUniformV spec spec.uniformScalars cntV = Bool.true)
    (hnu : groupUniformV spec spec.uniformScalars (.ident idN) = Bool.false)
    (hne : spec.groupId ≠ some idN) :
    checkLoopBarriers spec (.invoke `T.sync_threads [.pos (.ident idN), .pos cntV] :: rest) =
      .error invalidBarrierIdRefusal := by
  cases hgid : spec.groupId with
  | none =>
    simp [checkLoopBarriers, checkL, checkS, hcnt, hnu, hgid, Bind.bind, Except.bind]
  | some g =>
    have hb : (g == idN) = Bool.false := beq_false_of_ne (fun h => hne (by rw [hgid, h]))
    simp [checkLoopBarriers, checkL, checkS, hcnt, hgid, hb, Bind.bind, Except.bind]

/-- A 0-arg CTA-wide `T.sync_threads()` under a group-uniform spec (`spec.groupId.isSome`) is
refused with `ctaBarrierInGroupSpecRefusal` (review R1c). -/
theorem checkLoopBarriers_cta_in_group_spec_refused (spec : BarrierGroupConfig) (gid : Name)
    (rest : List Statement) (hgid : spec.groupId = some gid) :
    checkLoopBarriers spec (.invoke `T.sync_threads [] :: rest) =
      .error ctaBarrierInGroupSpecRefusal := by
  simp [checkLoopBarriers, checkL, checkS, hgid, Bind.bind, Except.bind]

/-- A 2-arg named barrier with a constant integer id under a group-uniform spec
(`spec.groupId = some gid`) is refused with `invalidBarrierIdRefusal` (review R6b). -/
theorem checkLoopBarriers_const_id_in_group_spec_refused (spec : BarrierGroupConfig) (gid : Name)
    (idVal : Nat) (cntV : Value) (rest : List Statement)
    (hgid : spec.groupId = some gid)
    (hcnt : groupUniformV spec spec.uniformScalars cntV = Bool.true) :
    checkLoopBarriers spec (.invoke `T.sync_threads [.pos (.integer idVal), .pos cntV] :: rest) =
      .error invalidBarrierIdRefusal := by
  simp [checkLoopBarriers, checkL, checkS, hgid, hcnt, Bind.bind, Except.bind]

/-- A `return` statement inside a branch is refused with `returnInCheckedBodyRefusal` (review R1d). -/
theorem checkLoopBarriers_branch_return_refused (spec : BarrierGroupConfig) (c v : Value)
    (rest : List Statement) :
    checkLoopBarriers spec (.branch c [.ret v] [] :: rest) =
      .error returnInCheckedBodyRefusal := by
  simp [checkLoopBarriers, checkL, checkS, Bind.bind, Except.bind]

/-- A nested `T.Kernel` statement inside a checked body is refused with
`nestedKernelInCheckedBodyRefusal` (#3034 review non-blocking follow-up). -/
theorem checkLoopBarriers_nested_kernel_refused (spec : BarrierGroupConfig) (grid : List Argument)
    (bs : List Name) (body rest : List Statement) :
    checkLoopBarriers spec (.kernel grid bs body :: rest) =
      .error nestedKernelInCheckedBodyRefusal := by
  simp [checkLoopBarriers, checkL, checkS, Bind.bind, Except.bind]

/-- A non-uniform `if c: T.thread_return()` before a barrier fails `checkLoopBarriers` with
`divergentBarrierRefusal` (#2596). -/
theorem checkLoopBarriers_thread_return_before_sync_refused (spec : BarrierGroupConfig) (c : Value)
    (retArgs syncArgs : List Argument) (rest : List Statement)
    (hnu : groupUniformV spec spec.uniformScalars c = Bool.false) :
    checkLoopBarriers spec
        (.branch c [.invoke `T.thread_return retArgs] [] :: .invoke `T.sync_threads syncArgs :: rest) =
      .error divergentBarrierRefusal := by
  simp [checkLoopBarriers, checkL, checkS, hnu, Bind.bind, Except.bind, Pure.pure, Except.pure]

/-- A uniform `if c: T.thread_return()` before a CTA-wide `T.sync_threads()` stays admitted under a
CTA-wide spec (`spec.groupId = none`) (#2596 positive control). -/
theorem checkLoopBarriers_uniform_thread_return_before_cta_sync_ok (spec : BarrierGroupConfig)
    (c : Value) (retArgs : List Argument)
    (hgid : spec.groupId = none)
    (hu : groupUniformV spec spec.uniformScalars c = Bool.true) :
    checkLoopBarriers spec
        [.branch c [.invoke `T.thread_return retArgs] [], .invoke `T.sync_threads []] =
      .ok () := by
  simp [checkLoopBarriers, checkL, checkS, hu, hgid, Bind.bind, Except.bind, Pure.pure, Except.pure]

end LoopBarrier
end VeriTile.TileLang.Scale
