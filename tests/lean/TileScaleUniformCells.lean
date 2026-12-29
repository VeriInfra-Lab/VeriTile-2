import VeriTile.TileLang.Scale.UniformCells
import VeriTile.TileLang.Scale.SyncCutMeta
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.DL85Insertion

/-! F20 (#2804) tests: the cell-aware DL-120 check `Nested.Cells.uniformCheck` (DL-165).

- **K22, the real program** (`#guard`, by evaluation: `Program.threadBody` uses well-founded
  recursion). For the quoted K22 program with the DL-85 insertion (F12) in each of the four
  configurations, `Program.threadBody` admits it, and on the per-thread body (the F5 thread count,
  then the lowered code) `Nested.uniformCheck` refuses every configuration with a barrier, while
  the cell-aware check with the cells of the lowering's records passes all four. The uniform cells
  are those stored from `bx` and launch constants: `expert_begin_idx`, `expert_end_idx`
  (`DL:90–93`, read by the `DL:95` guard), `sm_begin`, `rank_begin_idx`, `rank_end_idx`
  (`DL:111–116`, read by the `DL:118` guard), `expert_begin` and `expert_end`. The cells stored
  from memory or from `tx` (`expert_idx`, `rank_idx`, `sum`) stay divergent.
- **F16's launch refuses K22 the same way.** `Nested.launchBody` on the source launch body admits it
  (15 records), and `Nested.uniformCheck` refuses the rewritten code with a barrier;
  `Nested.rewrittenLaunchAtCells` uses the cell-aware check, which passes.
- **Kernel-checked, on a faithful excerpt** (`DL:88–96` with the DL-85 barrier, lowered; checked
  against the real lowered code by `#guard`): `Nested.uniformCheck` refuses it and the cell-aware
  check passes, so `Nested.threadLaunchAtCells` starts it as `Scale.threadLaunchAt` does.
- **Refusals:** a cell stored under a `tx`-dependent branch, a cell stored a `tx`-dependent value,
  and a cell passed to a call that may write it stay divergent, so the barrier is refused.
- **Mutation** (recorded in the PR): `badStore` without its control-flow conjunct `uni` admits
  `storedUnderTx` (the build fails). -/

namespace VeriTile.Tests.TileScaleUniformCells
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1

/-! ## K22, the real program -/

def cfgs : List Layout.K22BarrierCfg :=
  [{}, { expertBarrier := Bool.false }, { rankBarrier := Bool.false },
    { expertBarrier := Bool.false, rankBarrier := Bool.false }]

def lowered (cfg : Layout.K22BarrierCfg) : Except String ThreadBody :=
  (DL85Insertion.dl85Insert cfg VeriTile.Bench.References.GetDispatchLayout.program).threadBody

def isOk (r : Except String Unit) : Bool := match r with | .ok _ => Bool.true | .error _ => Bool.false

def refused (r : Except String Unit) : Bool :=
  match r with | .error e => e == Nested.divergentRefusal | .ok _ => Bool.false

def k22Uniform : List Name :=
  [`expert_begin_idx, `expert_end_idx, `sm_begin, `rank_begin_idx, `rank_end_idx, `expert_begin,
    `expert_end]

-- With a barrier, DL-120 refuses the lowered body; the cell-aware check passes all four.
#guard cfgs.all fun cfg => match lowered cfg with
  | .ok b =>
    let body := SyncCut.declareThreads 256 :: b.code
    b.allocs.length == 15 &&
      (refused (Nested.uniformCheck body) || !(cfg.expertBarrier || cfg.rankBarrier)) &&
      isOk (Nested.Cells.uniformCheck (Nested.Cells.scalarCells b.allocs) body) &&
      Nested.Cells.uniformCells (Nested.Cells.scalarCells b.allocs) body == .ok k22Uniform
  | .error _ => Bool.false

/-- The source launch body of `Nested.rewrittenLaunchAt`: the F5 thread count, then the kernel
statements of the inserted program. -/
def srcBody (cfg : Layout.K22BarrierCfg) : List Statement :=
  SyncCut.declareThreads 256 :: match DL85Insertion.insertedBody cfg with
    | [.kernel _ _ b] => b
    | _ => []

-- F16's route: the rewrite admits K22 and `uniformCheck` refuses it with a barrier, as above.
#guard cfgs.all fun cfg => match Nested.launchBody [] (srcBody cfg) with
  | .ok (allocs, code) =>
    (allocs.getD []).length == 15 &&
      (refused (Nested.uniformCheck code) || !(cfg.expertBarrier || cfg.rankBarrier)) &&
      isOk (Nested.Cells.uniformCheck (Nested.Cells.scalarCells (allocs.getD [])) code)
  | .error _ => Bool.false

/-! ## A faithful excerpt, kernel-checked -/

def cell (n : Name) : Value := .index n Nested.Cells.zero
def decl (n : Name) : Statement := .assign (.variable n) (.call `T.alloc_var [.pos (.string "int32")])
def store (n : Name) (v : Value) : Statement := .assign (.index n Nested.Cells.zero) v

/-- `DL:88–93`, lowered. -/
def head : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .assign (.variable `tokens_per_expert_per_thread) (.call `T.alloc_shared
     [.pos (.list [.ident `threads, .ident `experts_per_sm]), .pos (.string "int32")]),
   .invoke `T.clear [.pos (.ident `tokens_per_expert_per_thread)],
   decl `expert_begin_idx,
   store `expert_begin_idx (.binary .mul (.ident `bx) (.ident `experts_per_sm)),
   decl `expert_end_idx,
   store `expert_end_idx (.call `T.min
     [.pos (.binary .add (cell `expert_begin_idx) (.ident `experts_per_sm)), .pos (.ident `num_experts)])]

/-- The `DL:95` guard. -/
def guard95 : Value := .binary .lt (cell `expert_begin_idx) (cell `expert_end_idx)

/-- `DL:96–101`, lowered: `expert_idx` is stored from memory. -/
def count96 : Statement :=
  .loop [`i] `T.serial [.pos (.ident `tx), .pos (.ident `num_tokens), .pos (.ident `threads)]
    [.loop [`j] `T.serial [.pos (.ident `num_topk)]
      [decl `expert_idx,
       store `expert_idx (.index `topk_idx [.atIndex (.ident `i), .atIndex (.ident `j)]),
       .branch (.binary .and (.binary .le (cell `expert_begin_idx) (cell `expert_idx))
           (.binary .lt (cell `expert_idx) (cell `expert_end_idx)))
         [.update (.index `tokens_per_expert_per_thread [.atIndex (.ident `tx),
             .atIndex (.binary .sub (cell `expert_idx) (cell `expert_begin_idx))]) .add (.integer 1)]
         []]]

/-- The DL-85 barrier after the count loop, inside the `DL:95` arm. -/
def arm95 : List Statement := [count96, .invoke `T.sync_threads []]

def excerpt (pre : List Statement) : List Statement :=
  SyncCut.declareThreads 256 :: head ++ pre ++ [.branch guard95 arm95 []]

def cells : List Name := [`expert_begin_idx, `expert_end_idx, `expert_idx]

-- The excerpt is the real lowered code: its first seven statements, then the `DL:95` branch,
-- whose arm begins with the count loop and the barrier.
#guard match lowered {} with
  | .ok b => b.code.take 7 == head && match b.code[7]? with
    | some (Statement.branch c arm _) => c == guard95 && arm.take 2 == arm95
    | _ => Bool.false
  | .error _ => Bool.false

theorem ok_of_isOk {r : Except String Unit} (h : isOk r = Bool.true) : r = .ok () := by
  cases r with
  | ok u => cases u; rfl
  | error e => cases h

theorem error_of_refused {r : Except String Unit} (h : refused r = Bool.true) :
    r = .error Nested.divergentRefusal := by
  cases r with
  | ok u => cases h
  | error e => simp only [refused, beq_iff_eq] at h; rw [h]

/-- `DL:95` with the barrier: DL-120 refuses the lowered guard (#2597 round 5). -/
theorem excerpt_refused : Nested.uniformCheck (excerpt []) = .error Nested.divergentRefusal :=
  error_of_refused (by decide +kernel)

/-- `DL:95` with the barrier: the guard reads cells stored in uniform control flow from `bx` and
launch constants, so the cell-aware check passes. -/
theorem excerpt_uniform : Nested.Cells.uniformCheck cells (excerpt []) = .ok () :=
  ok_of_isOk (by decide +kernel)

/-- `expert_idx`, stored from memory, is not a uniform cell. -/
theorem excerpt_cells :
    (match Nested.Cells.uniformCells cells (excerpt []) with
      | .ok c => c == [`expert_begin_idx, `expert_end_idx]
      | .error _ => Bool.false) = Bool.true := by
  decide +kernel

/-- So the cell-aware launch starts the excerpt as `Scale.threadLaunchAt` does. -/
theorem excerpt_start (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) :
    (Nested.threadLaunchAtCells plan env σ threads
        (cells.map fun n => ⟨n, .var (.string "int32") none⟩) (excerpt []) []).start =
      (Scale.threadLaunchAt plan env σ threads (excerpt []) []).start :=
  Nested.threadLaunchAtCells_start excerpt_uniform (by decide +kernel) (by decide +kernel)
    (by decide +kernel)
    (fun _ a _ => Nested.preLowerBodyWith_id_of_extra_shadowed
      (cells.map fun n => ⟨n, .var (.string "int32") none⟩) a
      (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel))

/-! ## Refusals -/

/-- A store under a `tx`-dependent branch. -/
def storedUnderTx : List Statement :=
  excerpt [.branch (.binary .lt (.ident `tx) (.integer 1)) [store `expert_end_idx (.integer 0)] []]

theorem storedUnderTx_refused :
    Nested.Cells.uniformCheck cells storedUnderTx = .error Nested.divergentRefusal :=
  error_of_refused (by decide +kernel)

/-- A store of a `tx`-dependent value. -/
def storedTx : List Statement := excerpt [store `expert_begin_idx (.ident `tx)]

theorem storedTx_refused :
    Nested.Cells.uniformCheck cells storedTx = .error Nested.divergentRefusal :=
  error_of_refused (by decide +kernel)

/-- A cell passed to a call that may write it (here `T.fill`). -/
def passedToCall : List Statement :=
  excerpt [.invoke `T.fill [.pos (.ident `expert_end_idx), .pos (.integer 0)]]

theorem passedToCall_refused :
    Nested.Cells.uniformCheck cells passedToCall = .error Nested.divergentRefusal :=
  error_of_refused (by decide +kernel)

/-! ## F11 `T.thread_return()` refusals on the cell-aware launch (#2974 B1) -/

private def refusedWith (msg : String) (r : Except String Unit) : Bool :=
  match r with | .error e => e == msg | .ok _ => Bool.false

private theorem error_of_refusedWith {msg : String} {r : Except String Unit}
    (h : refusedWith msg r = Bool.true) : r = .error msg := by
  cases r with
  | ok _ => simp [refusedWith] at h
  | error e =>
    simp only [refusedWith, beq_iff_eq] at h
    rw [h]

/-- The #2821 / DL-154 probe: `tx = T.get_thread_binding(); if tx < 1: T.thread_return(); T.sync_threads()`. -/
def dl154Probe : List Statement :=
  [.assign (.variable `tx) (.call `T.get_thread_binding []),
   .branch (.binary .lt (.ident `tx) (.integer 1)) [.invoke `T.thread_return []] [],
   .invoke `T.sync_threads []]

/-- Before return elimination, `Cells.uniformCheck` admits the probe (`T.thread_return` is not
counted in `Cells.hasExitL`). -/
theorem dl154Probe_unelim_admitted : Nested.Cells.uniformCheck [] dl154Probe = .ok () :=
  ok_of_isOk (by decide +kernel)

/-- Running the cell-aware check on `ThreadReturn.elim` refuses the probe with `divergentRefusal`. -/
theorem dl154Probe_refused :
    Nested.Cells.uniformCheckElim [] dl154Probe = .error Nested.divergentRefusal :=
  error_of_refused (by decide +kernel)

/-- `Nested.threadLaunchAtCells` therefore starts no participant on the DL-154 probe. -/
theorem dl154Probe_launch_refused (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (actor : Agent) :
    (Nested.threadLaunchAtCells plan env σ threads [] dl154Probe []).start actor =
      (threads actor).map fun _ => .error Nested.divergentRefusal :=
  Nested.threadLaunchAtCells_refused (allocs := []) dl154Probe_refused actor

/-- A `T.thread_return()` inside a loop is refused with `ThreadReturn.loopRefusal` on the
cell-aware launch as well. -/
def loopReturnProbe : List Statement :=
  [.loop [`i] `T.serial [.pos (.integer 2)] [.invoke `T.thread_return []]]

theorem loopReturnProbe_refused :
    Nested.Cells.uniformCheckElim [] loopReturnProbe = .error ThreadReturn.loopRefusal :=
  error_of_refusedWith (by decide +kernel)

theorem loopReturnProbe_launch_refused (plan : Ops.FillPlan) (env : Dist.Launch Unit)
    (σ : DistState) (threads : Agent → Option ScaleArgs) (actor : Agent) :
    (Nested.threadLaunchAtCells plan env σ threads [] loopReturnProbe []).start actor =
      (threads actor).map fun _ => .error ThreadReturn.loopRefusal :=
  Nested.threadLaunchAtCells_refused (allocs := []) loopReturnProbe_refused actor

#axiomsClean excerpt_refused
#axiomsClean excerpt_uniform
#axiomsClean excerpt_cells
#axiomsClean excerpt_start
#axiomsClean storedUnderTx_refused
#axiomsClean storedTx_refused
#axiomsClean passedToCall_refused
#axiomsClean dl154Probe_unelim_admitted
#axiomsClean dl154Probe_refused
#axiomsClean dl154Probe_launch_refused
#axiomsClean loopReturnProbe_refused
#axiomsClean loopReturnProbe_launch_refused
#axiomsClean Nested.Cells.uniformCheckElim_of_not_hasReturn
#axiomsClean Nested.threadLaunchAtCells_start
#axiomsClean Nested.threadLaunchAtCells_start_warp
#axiomsClean Nested.threadLaunchAtCells_refused
#axiomsClean Nested.threadLaunchAtCells_footprints
#axiomsClean Nested.rewrittenLaunchAtCells_program
#axiomsClean Nested.rewrittenLaunchAtCells_start
#axiomsClean Nested.rewrittenLaunchAtCells_footprints

end VeriTile.Tests.TileScaleUniformCells
