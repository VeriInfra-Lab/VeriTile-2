import VeriTile.TileLang.Scale.LaunchRewrite

/-! UNSIGNED (F20, #2804). CTA uniformity of the scalar cells of `Program.threadBody` (DL-165).

After the Scoped rewrite of `Program.threadBody` (#2657), a `T.alloc_var` scalar `n` is the cell
`n[0]` of the thread's own allocation, and every read of `n` is the memory read `n[0]`. The DL-120
check `Nested.uniformCheck` takes every memory read as thread-divergent, so a CTA-collective site
under a guard that reads such a cell is refused, although the same guard on the unlowered scalar
passes (K22 `DL:95`, `DL:118` with the DL-85 barriers, #2597 round 5).

`Nested.Cells.uniformCheck cells body` is the same walk, except that a read `n[0]` of a cell `n`
in `cells` is uniform when every store to `n` lies in CTA-uniform control flow and stores a
uniform value. The cells are computed as a greatest fixed point: start from the given cells, walk
the body assuming they are uniform, drop each cell with a store that is not uniform under that
assumption, and repeat until no cell is dropped. A store is `n[0] = v` or `n[0] op= v`; any
other mention of `n` that may write it (an argument of an `invoke`, or of a non-pure call that is
an assignment's value, an annotation, a store at another index, an assignment to the name `n`
other than its declaration) drops the cell. A body with `break`, `continue` or `return` gets no
uniform cell, because such a statement under a divergent branch makes the later stores of its
scope divergent although they sit in uniform-looking control flow. Every other memory read stays
divergent, as in `Nested.uniformCheck`.

The cells are only those of the `T.alloc_var` records the Scoped rewrite returns (`scalarCells`):
thread-lifetime scalars that no other thread can write. The DL-141 check of the rewrite refuses a
read of a cell on a path with no store since its declaration, so every read sees a store.

`Nested.threadLaunchAtCells` is `Nested.threadLaunchAt` (F15) with this check in place of
`uniformCheck`, and `Nested.rewrittenLaunchAtCells` is `Nested.rewrittenLaunchAt` (F16) with it,
taking the cells from the rewrite's allocations. Their programs are those of F15 and F16, so the
footprint statements carry over. The check is syntactic: no theorem states that the threads of a
CTA hold equal values in these cells, as none states it for the names of `uniformCheck`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace Nested.Cells

/-- The scalar cells of an allocation list: the `T.alloc_var` records of the Scoped rewrite. -/
def scalarCells (allocs : List Allocation) : List Name :=
  allocs.filterMap fun a => if a.form matches .var .. then some a.name else none

/-- The one index of a scalar cell. -/
def zero : List Index := [.atIndex (.integer 0)]

mutual
/-- `Nested.uniformV`, with a read `n[0]` of a cell `n` in `c` uniform. -/
def uniformV (u c : List Name) : Value → Bool
  | .index n [.atIndex (.integer 0)] => c.contains n
  | .ident n => u.contains n
  | .integer _ | .decimal _ | .string _ | .boolean _ => Bool.true
  | .tuple xs | .list xs => uniformVs u c xs
  | .neg x | .not x => uniformV u c x
  | .binary _ x y => uniformV u c x && uniformV u c y
  | .conditional a b d => uniformV u c a && uniformV u c b && uniformV u c d
  | .call f args => pureCalls.contains f && uniformAs u c args
  | _ => Bool.false
def uniformVs (u c : List Name) : List Value → Bool
  | [] => Bool.true
  | x :: xs => uniformV u c x && uniformVs u c xs
def uniformAs (u c : List Name) : List Argument → Bool
  | [] => Bool.true
  | .pos v :: as | .keyword _ v :: as => uniformV u c v && uniformAs u c as
end

/-- `T.get_rank()` is CTA-uniform in the cell-aware check (#2774 Q6). -/
theorem uniformV_get_rank (u c : List Name) :
    uniformV u c (.call `T.get_rank []) = Bool.true := rfl

/-- `T.get_num_ranks()` is CTA-uniform in the cell-aware check (#2774 Q6). -/
theorem uniformV_get_num_ranks (u c : List Name) :
    uniformV u c (.call `T.get_num_ranks []) = Bool.true := rfl

/-- `T.get_thread_binding` is never CTA-uniform in the cell-aware check (#2774 Q6). -/
theorem uniformV_get_thread_binding (u c : List Name) (args : List Argument) :
    uniformV u c (.call `T.get_thread_binding args) = Bool.false := rfl

private def drop (u ns : List Name) : List Name := u.filter fun n => !ns.contains n

/-- The cells of `c` that a call may write: those its arguments mention. -/
def touched (c : List Name) (args : List Argument) : List Name :=
  (Params.argumentsRefs args).filter c.contains

/-- The cells an assignment's value may write: those named in the arguments of a non-pure call. -/
def valueTouched (c : List Name) : Value → List Name
  | .call f args => if pureCalls.contains f then [] else touched c args
  | _ => []

/-- The cell `n` if a store `n[cs] = v` to it is not uniform: outside uniform control flow, at an
index other than `0`, or of a non-uniform value. -/
def badStore (u c : List Name) (uni : Bool) (n : Name) (cs : List Index) (v : Value) : List Name :=
  if c.contains n && !(uni && cs matches [.atIndex (.integer 0)] && uniformV u c v) then [n] else []

mutual
/-- `Nested.checkS` with the cell reads of `c`. Returns the uniform names after the statement and
the cells of `c` with a store that is not uniform when the cells of `c` are. -/
def checkS (c u : List Name) (uni : Bool) : Statement → Except String (List Name × List Name)
  | s@(.invoke _ args) =>
    if collective s && !uni then .error divergentRefusal else .ok (u, touched c args)
  | .assign (.variable n) v =>
    let bad := if c.contains n && !(v matches .call `T.alloc_var _) then [n] else []
    .ok (if uni && uniformV u c v then n :: u else drop u [n], bad ++ valueTouched c v)
  | .assign (.unpack ns) v =>
    .ok (if uni && uniformV u c v then ns ++ u else drop u ns, ns.filter c.contains ++ valueTouched c v)
  | .assign (.index n cs) v => .ok (u, badStore u c uni n cs v ++ valueTouched c v)
  | .update (.variable n) _ v =>
    .ok (if uni && uniformV u c v then u else drop u [n],
      (if c.contains n then [n] else []) ++ valueTouched c v)
  | .update (.index n cs) _ v => .ok (u, badStore u c uni n cs v ++ valueTouched c v)
  | .annotate n _ _ => .ok (drop u [n], if c.contains n then [n] else [])
  | .branch b yes no => do
    let y ← checkL c u (uni && uniformV u c b) yes
    let n ← checkL c u (uni && uniformV u c b) no
    return (y.1.filter n.1.contains, y.2 ++ n.2)
  | .loop bs _ args body => do
    let w := bs ++ Params.writtenList body
    let r ← checkL c ((if uniformAs (drop u w) c args then bs else []) ++ drop u w)
      (uni && uniformAs (drop u w) c args) body
    return (drop u w, r.2)
  | .whileLoop b body => do
    let w := Params.writtenList body
    let r ← checkL c (drop u w) (uni && uniformV (drop u w) c b) body
    return (drop u w, r.2)
  | .role _ body => do
    let w := Params.writtenList body
    let r ← checkL c (drop u w) Bool.false body
    return (drop u w, r.2)
  | _ => .ok (u, [])
def checkL (c u : List Name) (uni : Bool) : List Statement → Except String (List Name × List Name)
  | [] => .ok (u, [])
  | s :: ss => do
    let a ← checkS c u uni s
    let b ← checkL c a.1 uni ss
    return (b.1, a.2 ++ b.2)
end

/-- A statement that ends a loop iteration or the thread early. -/
def exits : Statement → Bool
  | .breakLoop | .continueLoop | .ret _ => Bool.true
  | _ => Bool.false

mutual
/-- Some statement inside `s`, at any depth, ends a loop iteration or the thread early. -/
def hasExitS : Statement → Bool
  | .branch _ y n => hasExitL y || hasExitL n
  | .loop _ _ _ body | .whileLoop _ body | .role _ body => hasExitL body
  | s => exits s
def hasExitL : List Statement → Bool
  | [] => Bool.false
  | s :: ss => hasExitS s || hasExitL ss
end

/-- The uniform names at the start of a body, as in `Nested.uniformCheck`. -/
def start (body : List Statement) : List Name :=
  drop (Macro.stmtsRefs body) (Params.writtenList body)

/-- The greatest set of cells of `c` whose stores are uniform when they are; `fuel` bounds the
rounds, and each round that does not stop drops a cell. -/
def fix (body : List Statement) : Nat → List Name → Except String (List Name)
  | 0, _ => .ok []
  | k + 1, c => do
    let r ← checkL c (start body) Bool.true body
    if r.2.any c.contains then fix body k (c.filter fun n => !r.2.contains n) else return c

/-- UNSIGNED (F20, #2804). The uniform cells of `body` among `cells`. -/
def uniformCells (cells : List Name) (body : List Statement) : Except String (List Name) :=
  if hasExitL body then .ok [] else fix body (cells.length + 1) cells

/-- UNSIGNED (F20, #2804). The DL-120 check with the uniform cells of `cells`: a CTA-collective
site under a guard that reads only uniform names and uniform cells passes. -/
def uniformCheck (cells : List Name) (body : List Statement) : Except String Unit := do
  let c ← uniformCells cells body
  let _ ← checkL c (start body) Bool.true body

/-- UNSIGNED (#2804 F11/F20). Eliminate `T.thread_return()` before running the cell-aware
DL-120 check; refuses with `ThreadReturn.elim`'s error when a return lies inside a loop or role. -/
def uniformCheckElim (cells : List Name) (body : List Statement) : Except String Unit := do
  uniformCheck cells (← ThreadReturn.elim body [])

/-- UNSIGNED (#2804 F11/F20). Without `T.thread_return()`, `uniformCheckElim` is `uniformCheck`. -/
theorem uniformCheckElim_of_not_hasReturn {cells : List Name} {body : List Statement}
    (h : ThreadReturn.hasReturn body = Bool.false) :
    uniformCheckElim cells body = uniformCheck cells body := by
  simp [uniformCheckElim, ThreadReturn.elim_of_not_hasReturn body [] h, bind, Except.bind]

end Nested.Cells

namespace Nested

/-- UNSIGNED (F20, #2804). `Nested.threadLaunchAt` (F15) with the cell-aware DL-120 check: the
cells are the `T.alloc_var` records of `allocs`, the threads' Scoped allocations. Since #2804 P14
and F11, the check runs on `ThreadReturn.elim body []` (`Cells.uniformCheckElim`) and each
participating thread starts at `WarpShuffle.generatedStart`, as in `Unroll.threadLaunchLib`
(#2804 P12): a body with no `T.thread_return()` and no warp exchange site starts as before
(`threadLaunchAtCells_start`). -/
noncomputable def threadLaunchAtCells (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (allocs : List Allocation)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  { threadLaunchAt plan env σ threads body signals floats with
    start := fun actor => match Cells.uniformCheckElim (Cells.scalarCells allocs) body with
      | .ok _ => (threads actor).map fun a =>
        if actor = a.threadAgent then generatedStartWith allocs a σ body signals floats
        else .error "TileScale thread identity mismatch"
      | .error e => (threads actor).map fun _ => .error e }

/-- UNSIGNED (F20, #2804). Its program is F15's. -/
theorem threadLaunchAtCells_program {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {allocs : List Allocation}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} :
    (threadLaunchAtCells plan env σ threads allocs body signals floats).program =
      (threadLaunchAt plan env σ threads body signals floats).program := rfl

/-- UNSIGNED (F20, #2804). A body unaffected by `preLowerBody` that passes the cell-aware check
and has no `T.thread_return()` or warp exchange site (#2804 P14/F11/P3/P5(3A)) starts as
`Scale.threadLaunchAt` does. -/
theorem threadLaunchAtCells_start {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {allocs : List Allocation}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (h : Cells.uniformCheck (Cells.scalarCells allocs) body = .ok ())
    (hr : ThreadReturn.hasReturn body = Bool.false)
    (hw : (WarpShuffle.rewrite body).2 = 0)
    (he : ShuffleElect.hasElectL body = Bool.false)
    (hpre : ∀ actor a, threads actor = some a → preLowerBodyWith allocs a body = .ok body) :
    (threadLaunchAtCells plan env σ threads allocs body signals floats).start =
      (Scale.threadLaunchAt plan env σ threads body signals floats).start := by
  funext actor
  simp only [threadLaunchAtCells, Scale.threadLaunchAt, Scale.threadLaunch,
    Cells.uniformCheckElim_of_not_hasReturn hr, h]
  cases ht : threads actor with
  | none => rfl
  | some a =>
    simp only [Option.map_some]
    split
    · exact congrArg some (generatedStartWith_none (hpre actor a ht) hr hw he)
    · rfl

/-- UNSIGNED (#2804 P3 / P5(3A) / P14 / F11). A participating thread of a body that passes
`Cells.uniformCheckElim` starts at `Nested.generatedStartWith allocs`. -/
theorem threadLaunchAtCells_start_pre {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {allocs : List Allocation}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (ht : threads a.threadAgent = some a)
    (h : Cells.uniformCheckElim (Cells.scalarCells allocs) body = .ok ()) :
    (threadLaunchAtCells plan env σ threads allocs body signals floats).start a.threadAgent =
      some (generatedStartWith allocs a σ body signals floats) := by
  simp [threadLaunchAtCells, ht, h]

/-- UNSIGNED (#2804 P14/F11). With a warp exchange site or `T.thread_return()` and a body
unaffected by `preLowerBodyWith allocs`, a participating thread of a body that passes
`Cells.uniformCheckElim` starts at `WarpShuffle.generatedStart` (DL-158, DL-159). -/
theorem threadLaunchAtCells_start_warp {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {allocs : List Allocation}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (ht : threads a.threadAgent = some a)
    (h : Cells.uniformCheckElim (Cells.scalarCells allocs) body = .ok ())
    (hpre : preLowerBodyWith allocs a body = .ok body)
    (he : ShuffleElect.hasElectL body = Bool.false) :
    (threadLaunchAtCells plan env σ threads allocs body signals floats).start a.threadAgent =
      some (WarpShuffle.generatedStart a σ body signals floats) := by
  rw [threadLaunchAtCells_start_pre ht h, generatedStartWith_eq_warp hpre he]

/-- UNSIGNED (F20, #2804). A divergent collective site or refused `T.thread_return()` starts no
participant. -/
theorem threadLaunchAtCells_refused {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {allocs : List Allocation}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {e : String}
    (h : Cells.uniformCheckElim (Cells.scalarCells allocs) body = .error e) (actor : Agent) :
    (threadLaunchAtCells plan env σ threads allocs body signals floats).start actor =
      (threads actor).map fun _ => .error e := by
  simp only [threadLaunchAtCells, h]

/-- UNSIGNED (F20, #2804). Footprint soundness at scoped cursors, from F15. -/
theorem threadLaunchAtCells_footprints {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {allocs : List Allocation}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtCells plan env σ threads allocs body signals floats).program actor).segment
      pc).FootprintSound :=
  threadLaunchAt_footprints (plan := plan) (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) actor pc hs

/-- UNSIGNED (F20, #2804). `Nested.rewrittenLaunchAt` (F16) with the cell-aware DL-120 check, the
cells taken from the Scoped rewrite's allocations (none when the body has no `T.alloc_var`). -/
noncomputable def rewrittenLaunchAtCells (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (outer : List Name)
    (body : List Statement) (signals : List Name) (floats : Option Expr.Floats := none) :
    Dist.Launch (Except String Cursor) :=
  match launchBody outer body with
  | .ok (allocs, code) =>
    threadLaunchAtCells plan env σ (withAllocs allocs threads) (allocs.getD []) code signals floats
  | .error e => { threadLaunchAt plan env σ threads [] signals floats with
      start := fun actor => (threads actor).map fun _ => .error e }

/-- UNSIGNED (F20, #2804). Its program is F16's. -/
theorem rewrittenLaunchAtCells_program {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} :
    (rewrittenLaunchAtCells plan env σ threads outer body signals floats).program =
      (rewrittenLaunchAt plan env σ threads outer body signals floats).program := by
  unfold rewrittenLaunchAtCells rewrittenLaunchAt
  cases launchBody outer body with
  | ok r => rfl
  | error e => rfl

/-- UNSIGNED (F20, #2804). A rewritten body that passes the cell-aware check and is unaffected by
`preLowerBody` starts each thread at the rewritten code. -/
theorem rewrittenLaunchAtCells_start {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement} {a : ScaleArgs}
    (hb : launchBody outer body = .ok (allocs, code)) (h : threads a.threadAgent = some a)
    (hu : Cells.uniformCheck (Cells.scalarCells (allocs.getD [])) code = .ok ())
    (hr : ThreadReturn.hasReturn code = Bool.false)
    (hw : (WarpShuffle.rewrite code).2 = 0)
    (he : ShuffleElect.hasElectL code = Bool.false)
    (hpre : preLowerBodyWith (allocs.getD []) (entry allocs a) code = .ok code) :
    (rewrittenLaunchAtCells plan env σ threads outer body signals floats).start a.threadAgent =
      some ((entry allocs a).initialCursor σ code signals floats) := by
  simp only [rewrittenLaunchAtCells, hb]
  rw [← entry_agent allocs a,
    threadLaunchAtCells_start_pre (withAllocs_entry h) (by rw [Cells.uniformCheckElim_of_not_hasReturn hr]; exact hu),
    generatedStartWith_none hpre hr hw he]

/-- UNSIGNED (F20, #2804). Footprint soundness at scoped cursors, from F16. -/
theorem rewrittenLaunchAtCells_footprints {plan : Ops.FillPlan} {env : Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    {allocs : Option (List Allocation)} {code : List Statement}
    (hb : launchBody outer body = .ok (allocs, code)) (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((rewrittenLaunchAtCells plan env σ threads outer body signals floats).program actor).segment
      pc).FootprintSound := by
  rw [rewrittenLaunchAtCells_program]
  exact rewrittenLaunchAt_footprints hb actor pc hs

end Nested
end VeriTile.TileLang.Scale
