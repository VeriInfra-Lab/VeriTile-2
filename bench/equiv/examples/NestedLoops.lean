import bench.nanogpt.embedding.triton.Forward
import bench.tritonbench_g.nested_loops_processing.Kernels

/-! UNSIGNED (#2686). Repaired nested-loop integer copy (`nested3_repaired`),
on the single-program launch the wrapper issues for a contiguous `rows × cols`
int32 input. The front end lowers the three static loops; the proof unrolls
them symbolically in `cols` and `count` and shows the final memory equals the
24 successive masked stores of `spec`, each with its closed-form destination,
mask and clamped source. Later stores overwrite earlier ones, which the
witness exhibits. No claim about allocation sizes, signed overflow, the
barrier, host checks or execution on a device. -/

namespace VeriTile.Bench.Repairs.NestedLoopsProcessing.Structural
open VeriTile.Triton NanoGPT.Embedding Kernels
set_option maxHeartbeats 4000000
set_option maxRecDepth 8000
attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

private theorem col {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (Op.expandDim (shape := [n]) (1 : Fin (0+2)) a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)

private theorem row {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (Op.expandDim (shape := [n]) (0 : Fin (0+2)) a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.2.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)

abbrev inp : RegionName := "input"
abbrev out : RegionName := "output"
abbrev Lane := TileIndex [2, 2]

private theorem foldl_regs {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (f : α → Nat) (v : α → ℤ) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMemTyped .int r (f i) (v i) else acc) s).regs = s.regs := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih => rw [List.foldl_cons, ih]; split <;> rfl

private theorem foldl_read_ne {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (f : α → Nat) (v : α → ℤ) (s : BlockState) (r' : RegionName) (o : Nat) (h : r' ≠ r) :
    (l.foldl (fun acc i => if P i then acc.writeMemTyped .int r (f i) (v i) else acc) s).readMemValue .int r' o =
      s.readMemValue .int r' o := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih =>
    rw [List.foldl_cons, ih]
    split
    · simp [h]
    · rfl

@[simp] private theorem foldl_read_inp {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (f : α → Nat) (v : α → ℤ) (s : BlockState) (o : Nat) :
    (l.foldl (fun acc i => if P i then acc.writeMemTyped .int out (f i) (v i) else acc) s).readMemValue .int inp o =
      s.readMemValue .int inp o := foldl_read_ne _ _ _ _ _ _ _ _ (by decide)

@[simp] private theorem foldl_regs' {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (f : α → Nat) (v : α → ℤ) (s : BlockState) (d sh n) :
    (l.foldl (fun acc i => if P i then acc.writeMemTyped .int r (f i) (v i) else acc) s).regs d sh n = s.regs d sh n := by
  rw [foldl_regs]

/-- Destination of lane `ℓ` at store `t` (0 ≤ t < 24): `c_offsets` advances by
`2 * stride_n = 2` after every store. -/
def dest (cols : Nat) (t : Nat) (ℓ : Lane) : ℤ := cols * (ℓ.1 : Nat) + (ℓ.2.1 : Nat) + 2 * t

/-- Half the distance `a_offsets` has advanced when store `t` reads its value:
store `t = 12 i + 6 j + 3 k + u` stores `a1` (`u = 0`), `a2` (`u = 1`) or `a3` (`u = 2`). -/
def srcSteps (t : Nat) : Nat :=
  7 * (t / 12) + (if t % 3 = 0 then 0 else if t % 3 = 1 then 3 * (t % 12 / 6) + 1
    else 3 * (t % 12 / 6) + 2 + t % 6 / 3)

def src (cols : Nat) (t : Nat) (ℓ : Lane) : ℤ := (ℓ.1 : Nat) * cols + (ℓ.2.1 : Nat) + 2 * srcSteps t

/-- Store `t` is live on lane `ℓ`: in bounds, and not the duplicate lane of a
one-column input. -/
def Active (count cols t : Nat) (ℓ : Lane) : Prop :=
  dest cols t ℓ < count ∧ ((ℓ.1 = 0 ∨ 1 < cols) ∨ ((ℓ.2.1 : Nat) : ℤ) = 1)

instance (count cols t : Nat) : DecidablePred (Active count cols t) := fun _ => by
  unfold Active; infer_instance

def addr (count cols t : Nat) (ℓ : Lane) : Nat :=
  Int.toNat (if dest cols t ℓ < (count : ℤ) - 1 then dest cols t ℓ else (count : ℤ) - 1)

/-- The int32 word store `t` writes on lane `ℓ`: the clamped, masked input load. -/
def val (s : BlockState) (count cols t : Nat) (ℓ : Lane) : ℤ :=
  if src cols t ℓ < count then
    s.readMemValue .int inp (Int.toNat (if src cols t ℓ < (count : ℤ) - 1 then src cols t ℓ else (count : ℤ) - 1))
  else 0

def upd (M : RegionName → Nat → MemCell) (o : Nat) (v : ℤ) : RegionName → Nat → MemCell :=
  fun r q => if r = out ∧ q = o then MemCell.of .int v else M r q

/-- One store: every live lane writes its word, in lane order. -/
def writeTile (M : RegionName → Nat → MemCell) (P : Lane → Prop) [DecidablePred P]
    (f : Lane → Nat) (v : Lane → ℤ) : RegionName → Nat → MemCell :=
  (TileShape.allIndices [2, 2]).foldl (fun M ℓ => if P ℓ then upd M (f ℓ) (v ℓ) else M) M

/-- Final memory: the 24 successive masked stores applied to the initial memory. -/
def spec (s : BlockState) (count cols : Nat) : RegionName → Nat → MemCell :=
  (List.range 24).foldl (fun M t => writeTile M (Active count cols t) (addr count cols t) (val s count cols t)) s.mem

private theorem foldl_mem {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (f : α → Nat) (v : α → ℤ) (S : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMemTyped .int out (f i) (v i) else acc) S).mem =
      l.foldl (fun M i => if P i then upd M (f i) (v i) else M) S.mem := by
  induction l generalizing S with
  | nil => rfl
  | cons a l ih =>
    rw [List.foldl_cons, ih, List.foldl_cons]
    split <;> rfl

private theorem setReg_mem' (S : BlockState) (n d sh v) : (S.setReg n d sh v).mem = S.mem := rfl

set_option maxHeartbeats 40000000 in
private theorem exec_one (count cols : Nat) (s : BlockState) :
    ∃ F, exec (source count cols).toAlgKernel s = some F ∧ F.mem = spec s count cols := by
  rw [show source count cols = quotedOriginalKernel "input" "output" cols 1 count from rfl]
  simp only [quotedOriginalKernel, ComputeKernel.toAlgKernel,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 200000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.sub, NumericDType.mul, ComparableDType.lt,
    col, row, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
  simp only [foldl_mem, setReg_mem']
  simp only [spec, writeTile, List.range_succ, List.range_zero, List.nil_append, List.foldl_append,
    List.foldl_cons, List.foldl_nil, Active, addr, val, dest, src, srcSteps]
  norm_num [add_assoc]

private theorem spec_wg (s : BlockState) (i : GridIndex (tokenGrid 1)) (count cols : Nat) :
    spec (s.withGridIndex i) count cols = spec s count cols := rfl

/-- UNSIGNED (#2686). The single-program launch of the repaired nested-loop
source, as the wrapper runs it on a contiguous `rows × cols` int32 input
(`stride_m = cols`, `stride_n = 1`, `n_elements = count`), ends with exactly
the memory of the 24 successive masked stores in `spec`: store `t` writes lane
`(m, e)` at `cols * m + e + 2 t` when that is below `count` and the lane is not
the duplicate of a one-column input, with the clamped, masked load at
`m * cols + e + 2 * srcSteps t`. Later stores overwrite earlier ones, so each
cell holds its last live writer's word. No premise. -/
theorem nested_correct (count cols : Nat) (s : BlockState) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary (source count cols).toAlgKernel (tokenGrid 1) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary (source count cols).toAlgKernel (tokenGrid 1) s F →
      F.mem = spec s count cols := by
  have one (i : GridIndex (tokenGrid 1)) :
      ∃ F, exec (source count cols).toAlgKernel (s.withGridIndex i) = some F ∧ F.mem = spec s count cols := by
    obtain ⟨F, run, h⟩ := exec_one count cols (s.withGridIndex i)
    exact ⟨F, run, h.trans (spec_wg s i count cols)⟩
  have sub : ∀ i j : GridIndex (tokenGrid 1), i = j := fun i j =>
    tokenOf_inj (Subsingleton.elim (tokenOf i) (tokenOf j))
  let frames : Kernel.GridFrames (source count cols).toAlgKernel (tokenGrid 1) s := fun i =>
    { final := (one i).choose
      writes := fun _ => True
      h_exec := (one i).choose_spec.1
      h_writeWithin := fun _ _ hn => absurd trivial hn }
  have disj : Kernel.GridWritesDisjoint frames := fun i j h => absurd (sub i j) h
  refine ⟨⟨_, ⟨⟨frames, disj, rfl⟩⟩⟩, fun F launch => ?_⟩
  let i : GridIndex (tokenGrid 1) := (gridEquiv 1).symm 0
  funext b o
  by_cases hw : (launch.frames i).writes (b, o)
  · rw [launch.observeOrdinaryCell i _ _ hw]
    obtain ⟨f, hf, h⟩ := one i
    rw [Option.some.inj ((launch.frames i).h_exec.symm.trans hf), h]
  · have init := Kernel.execFrame_mem_eq_initial_of_not_writes i (launch.frames i) _ _ hw
    obtain ⟨f, hf, h⟩ := one i
    rw [Option.some.inj ((launch.frames i).h_exec.symm.trans hf), h] at init
    by_cases hs : Kernel.GridWriteFootprint launch.frames (b, o)
    · obtain ⟨j, hj⟩ := hs
      exact absurd (sub j i ▸ hj) hw
    · exact (launch.observeUnwrittenCell _ _ hs).trans init.symm

#axiomsClean nested_correct

namespace Witness

/-- A `2 × 4` input holding `0, …, 7`, as the wrapper builds it, and an output
filled with the sentinel 77. -/
private def initial : BlockState :=
  { mem := fun b o => if b = inp then MemCell.of .int (o : ℤ) else MemCell.of .int 77
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

/-- Cell 6 is written twice: by lane `(1, 0)` at store 1 with input word 6, and
later by lane `(0, 0)` at store 3 with input word 0, which survives. Cell 1
holds input word 1, and cell 8, past the end, keeps its sentinel. -/
theorem last_writer :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary (source 8 4).toAlgKernel (tokenGrid 1) initial F) ∧
      F.mem out 6 = MemCell.of .int 0 ∧ F.mem out 1 = MemCell.of .int 1 ∧
      F.mem out 8 = MemCell.of .int 77 := by
  obtain ⟨⟨F, ⟨run⟩⟩, every⟩ := nested_correct 8 4 initial
  have h := every F run
  refine ⟨F, ⟨run⟩, ?_, ?_, ?_⟩ <;> rw [h] <;> rfl

end Witness

end VeriTile.Bench.Repairs.NestedLoopsProcessing.Structural
