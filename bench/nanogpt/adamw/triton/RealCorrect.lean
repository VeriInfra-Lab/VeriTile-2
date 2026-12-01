import VeriTile.Meta.StatementAudit
import bench.nanogpt.adamw.triton.Kernels
import VeriTile.Triton
import VeriTile.Examples.Common
import VeriTile.Triton.Launch.Composition
import Mathlib.Tactic.Ring

namespace VeriTile.NanoGPT.AdamW
open VeriTile.Triton

attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType
set_option maxRecDepth 12000
set_option maxHeartbeats 2500000

def readCell (s : BlockState) (i : Nat) : Cell :=
  ⟨s.readMem "theta" i, s.readMem "first" i, s.readMem "second" i⟩

/-- Real semantics of the actual public Triton kernel, including successful
execution and all three physical output cells at the program's element. -/
theorem launch_correct (options : Options) (step rank : Nat) (s : BlockState) :
    (exec (launchKernel options step rank) s).map (fun final => readCell final (s.pids 0)) =
      some (update options step rank (readCell s (s.pids 0)) (s.readMem "gradient" (s.pids 0))) := by
  simp [launchKernel, adamwKernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.sub, readCell, update,
    NumericDType.div, WithBot.realDiv, WithBot.realSqrt,
    show (1.0 : ℝ) = 1 by norm_num, pow_two, TileShape.allIndices]
  ring

/-- Distinct program IDs write disjoint offsets. This includes the gradient
buffer and all off-index entries of each in-place output. -/
theorem launch_frame (o : Options) (step rank : Nat) (s f : BlockState)
    (ran : exec (launchKernel o step rank) s = some f) (r : RegionName) (i : Nat)
    (outside : i ≠ s.pids 0 ∨ (r ≠ "theta" ∧ r ≠ "first" ∧ r ≠ "second")) :
    f.mem r i = s.mem r i := by
  simp [launchKernel, adamwKernel, exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, WithBot.realDiv, WithBot.realSqrt, TileShape.allIndices] at ran
  subst f
  rcases outside with off | ⟨hp, hm, hv⟩
  · simp [BlockState.writeMem_mem, off]
  · simp [BlockState.writeMem_mem, hp, hm, hv]

/-- No-decay readback through the same public executable kernel as the general
theorem; the chosen parameter group affects no gradient or moment update. -/
theorem vector_launch (o : Options) (step : Nat) (s : BlockState) :
    (exec (launchKernel o step 1) s).map (fun f => readCell f (s.pids 0)) =
      some (update { o with weightDecay := 0 } step 1
        (readCell s (s.pids 0)) (s.readMem "gradient" (s.pids 0))) := by
  rw [launch_correct, no_decay o (rank := 1) (by decide)]

private def firstAxis (n : Nat) : Fin (Grid.mk [n]).rank := ⟨0, Nat.zero_lt_one⟩

/-- The actual one-program-per-element launch. Each program owns its three
output cells. The common grid merger reads the unique owner's three writes. -/
theorem tensor_launch (o : Options) (step rank n : Nat) (s : BlockState) :
    ∃ final, Nonempty (Kernel.GridLaunchedOrdinary (launchKernel o step rank)
        ⟨[n]⟩ s final) ∧
      ∀ j : Fin n, readCell final j.val =
        tensorStep o step rank (readCell s) (s.readMem "gradient") j.val := by
  classical
  let grid : Grid := ⟨[n]⟩
  let k := (launchKernel o step rank).toAlgKernel
  have run (t : BlockState) : ∃ f, exec k t = some f := by
    have h := launch_correct o step rank t
    cases he : exec k t with
    | none => change (exec k t).map _ = _ at h; simp [he] at h
    | some f => exact ⟨f,rfl⟩
  let frames : Kernel.GridFrames k grid s := fun idx => {
    final := (run (s.withGridIndex idx)).choose
    h_exec := (run (s.withGridIndex idx)).choose_spec
    writes := fun (r,i) => i = (idx (firstAxis n)).val ∧ (r = "theta" ∨ r = "first" ∨ r = "second")
    h_writeWithin := by
      intro r i outside
      symm
      apply launch_frame o step rank _ _ (run (s.withGridIndex idx)).choose_spec
      have pid : (s.withGridIndex idx).pids 0 = (idx (firstAxis n)).val :=
        BlockState.withGridIndex_pids_in_rank s idx (firstAxis n)
      rw [pid]
      tauto }
  have disjoint : Kernel.GridWritesDisjoint frames := by
    intro x y ne addr hx hy
    apply ne
    have same : (x (firstAxis n)).val = (y (firstAxis n)).val := hx.1.symm.trans hy.1
    funext ax
    have eq : ax = firstAxis n := by
      apply Fin.ext
      have h : ax.val < 1 := ax.isLt
      change ax.val = 0
      omega
    subst ax
    exact Fin.ext same
  refine ⟨Kernel.mergeFrames grid s frames, ⟨⟨frames, disjoint, rfl⟩⟩, ?_⟩
  intro j
  let idx : GridIndex grid := fun ax => by
    obtain ⟨a,ha⟩ := ax
    have h : a < 1 := ha
    obtain rfl : a = 0 := by omega
    exact j
  let i := j.val
  have read (r : RegionName) (hr : r = "theta" ∨ r = "first" ∨ r = "second") :
      (Kernel.mergeFrames grid s frames).readMem r i = (frames idx).final.readMem r i := by
    unfold BlockState.readMem
    rw [Kernel.mergeFrames_mem_written disjoint idx r i (show (frames idx).writes (r,i) from ⟨rfl,hr⟩)]
  have actual := launch_correct o step rank (s.withGridIndex idx)
  change (exec k (s.withGridIndex idx)).map _ = _ at actual
  rw [(frames idx).h_exec,Option.map_some] at actual
  have pid : (s.withGridIndex idx).pids 0 = i := BlockState.withGridIndex_pids_in_rank s idx (firstAxis n)
  rw [pid] at actual
  change readCell (Kernel.mergeFrames grid s frames) i = _
  unfold readCell
  rw [read "theta" (Or.inl rfl), read "first" (Or.inr (Or.inl rfl)), read "second" (Or.inr (Or.inr rfl))]
  exact Option.some.inj actual

#axiomsClean no_decay
#axiomsClean matrix_vs_vector
#axiomsClean launch_correct
#axiomsClean launch_frame
#axiomsClean vector_launch
#axiomsClean tensor_launch

end VeriTile.NanoGPT.AdamW
