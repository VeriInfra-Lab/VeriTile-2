import bench.nanogpt.embedding.triton.Forward
import bench.tritonbench_g.var_len_copy.Kernels

/-! UNSIGNED (#2686). One variable-length copy segment per program.
Metadata is supplied by the host. The source and destination are distinct. -/
namespace VeriTile.Bench.Repairs.VarLenCopy.Source
open VeriTile.Triton NanoGPT.Embedding
set_option maxHeartbeats 6000000
set_option maxRecDepth 10000
attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

private theorem one (s : BlockState) (old new n B : Nat)
    (olen : s.readMemValue .int "length" (s.pids 0) = (n : ℤ))
    (os : s.readMemValue .int "old" (s.pids 0) = (old : ℤ))
    (ns : s.readMemValue .int "new" (s.pids 0) = (new : ℤ))
    (len : n ≤ B) (pos : 0 < B) :
    ∃ F, exec (kernel Bool.false ⟨"old"⟩ ⟨"length"⟩ ⟨"new"⟩ "source" "output" B).toAlgKernel s = some F ∧
      (∀ j, j < n → F.mem "output" (new + j) = MemCell.real (s.readMem "source" (old + j))) ∧
      ∀ (b : RegionName) o, (b ≠ "output" ∨ o < new ∨ new + n ≤ o) → F.mem b o = s.mem b o := by
  simp only [kernel, bodyKernel, Bool.false_eq_true, ↓reduceIte, ComputeKernel.surfaceBody, ComputeKernel.toAlgKernel,
    ComputeKernel.toAlgorithm?, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, Except.bind, bind]
  have stepOnce (idx : String) (body : List Stmt) (st : BlockState) :
      stepForRangeIntAux idx 0 n B body st =
        if n = 0 then some st else stepStmts body (st.setReg idx .int [] (Tile.scalar 0)) := by
    split
    · apply stepForRangeIntAux.step_ge pos.ne' (by omega)
    · rw [stepForRangeIntAux.step_lt pos.ne' (by omega)]
      cases stepStmts body (st.setReg idx .int [] (Tile.scalar 0)) <;>
        simp [stepForRangeIntAux.step_ge pos.ne' (show (n : ℤ) ≤ B by omega)]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp, Region.cast, stepOnce, olen, os, ns,
    Tile.bop, Tile.cop, NumericDType.add, ComparableDType.lt, Tile.vec, Broadcast.leftIndex,
    Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
  by_cases hn : n = 0
  · simp [hn]
  simp [hn, -Tile.scalar_eta]
  let P (i : TileIndex [B]) := i.1.val < n
  let f (i : TileIndex [B]) := new + i.1.val
  constructor
  · intro j hj
    let k : TileIndex [B] := (⟨j,hj.trans_le len⟩,())
    have unique : ∀ t ∈ TileShape.allIndices [B], P t → f t = f k → t = k := by
      intro t _ _ he
      exact Prod.ext (Fin.ext (Nat.add_left_cancel he)) rfl
    erw [foldl_store_hit _ P "output" f _ k (TileShape.mem_allIndices _ _) hj
      (TileShape.allIndices_nodup _) unique]
    simp [k,hj]
  · intro b o out
    erw [foldl_store_preserve _ P "output" f _ b o ?_]
    · rfl
    · intro i _ hi hit
      have := hit.1
      have eq : o = new + i.1.val := hit.2
      unfold P at hi
      rcases out with h|h|h
      · exact h this
      · exact h.not_ge (eq.symm ▸ Nat.le_add_right _ _)
      · exact Nat.not_lt_of_le h (eq.symm ▸ Nat.add_lt_add_left hi _)

def dest {n : Nat} (start len : Fin n → Nat) (i : Fin n) : WriteFootprint := fun a =>
  a.1 = "output" ∧ start i ≤ a.2 ∧ a.2 < start i + len i

/-- The quoted block size is 256. Every segment can be empty or use one
iteration. Inputs can overlap, but output windows must be disjoint. -/
theorem copy_windows (n : Nat) (s : BlockState) (old new len : Fin n → Nat)
    (lengths : ∀ i, s.readMemValue .int "length" i.val = (len i : ℤ))
    (src : ∀ i, s.readMemValue .int "old" i.val = (old i : ℤ))
    (dst : ∀ i, s.readMemValue .int "new" i.val = (new i : ℤ))
    (short : ∀ i, len i ≤ blockSize)
    (apart : ∀ i j, i ≠ j → new i + len i ≤ new j ∨ new j + len j ≤ new i) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary originalKernel.toAlgKernel (tokenGrid n) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary originalKernel.toAlgKernel (tokenGrid n) s F →
      (∀ i j, j < len i → F.mem "output" (new i + j) = MemCell.real (s.readMem "source" (old i + j))) ∧
      ∀ b o, (∀ i, ¬ dest new len i (b,o)) → F.mem b o = s.mem b o := by
  have unique {i j : Fin n} {a} (hi : dest new len i a) (hj : dest new len j a) : i = j := by
    by_contra h
    have bound := apart i j h
    unfold dest at hi hj
    omega
  have tile (i : GridIndex (tokenGrid n)) :
      ∃ f, exec originalKernel.toAlgKernel (s.withGridIndex i) = some f ∧
        (∀ j, j < len (tokenOf i) → f.mem "output" (new (tokenOf i) + j) =
          MemCell.real (s.readMem "source" (old (tokenOf i) + j))) ∧
        ∀ b o, ¬ dest new len (tokenOf i) (b,o) → f.mem b o = s.mem b o := by
    obtain ⟨f, h, hits, off⟩ :=
      one (s.withGridIndex i) (old (tokenOf i)) (new (tokenOf i)) (len (tokenOf i)) blockSize
        (by rw [withGridIndex_pids_zero, withGridIndex_readMemValue]; apply lengths)
        (by rw [withGridIndex_pids_zero, withGridIndex_readMemValue]; apply src)
        (by rw [withGridIndex_pids_zero, withGridIndex_readMemValue]; apply dst)
        (short _) (by decide)
    refine ⟨f,h,hits,fun b o outside => off b o ?_⟩
    by_cases hb : b = "output"
    · right
      by_contra bad
      exact outside ⟨hb,by dsimp; omega,by dsimp; omega⟩
    · exact .inl hb
  let frames : Kernel.GridFrames originalKernel.toAlgKernel (tokenGrid n) s := fun i =>
    { final := (tile i).choose
      writes := dest new len (tokenOf i)
      h_exec := (tile i).choose_spec.1
      h_writeWithin := fun b o hn => ((tile i).choose_spec.2.2 b o hn).symm }
  have disj : Kernel.GridWritesDisjoint frames :=
    fun _ _ h _ hi hj => h (tokenOf_inj (unique hi hj))
  refine ⟨⟨_, ⟨⟨frames, disj, rfl⟩⟩⟩, fun F launch => ?_⟩
  have seen (i : GridIndex (tokenGrid n)) (b : RegionName) (o : Nat)
      (hit : (launch.frames i).writes (b,o)) :
      F.mem b o = (tile i).choose.mem b o :=
    (launch.observeOrdinaryCell i b o hit).trans
      (congrArg (fun t : BlockState => t.mem b o)
        (Option.some.inj ((launch.frames i).h_exec.symm.trans (tile i).choose_spec.1)))
  constructor
  · intro r j hj
    let i := (gridEquiv n).symm r
    have idr : tokenOf i = r := (gridEquiv n).apply_symm_apply r
    have read := (tile i).choose_spec.2.1 j (idr.symm ▸ hj)
    have transport (t : BlockState)
        (eq : t.mem "output" (new (tokenOf i) + j) =
          .real (s.readMem "source" (old (tokenOf i) + j))) :
        t.mem "output" (new r + j) = .real (s.readMem "source" (old r + j)) := by
      rwa [idr] at eq
    have read := transport _ read
    let o := new r + j
    by_cases hw : (launch.frames i).writes ("output",o)
    · exact (seen i _ _ hw).trans read
    have init := Kernel.execFrame_mem_eq_initial_of_not_writes i (launch.frames i) _ _ hw
    rw [Option.some.inj ((launch.frames i).h_exec.symm.trans (tile i).choose_spec.1)] at init
    refine Eq.trans ?_ (init.symm.trans read)
    by_cases hs : Kernel.GridWriteFootprint launch.frames ("output",o)
    · obtain ⟨k,hk⟩ := hs
      refine (seen k _ _ hk).trans ((tile k).choose_spec.2.2 _ _ ?_)
      intro other
      have mine : dest new len (tokenOf i) ("output",o) := by
        rw [idr]
        exact ⟨rfl, Nat.le_add_right _ _, Nat.add_lt_add_left hj _⟩
      exact hw (tokenOf_inj (unique other mine) ▸ hk)
    · exact launch.observeUnwrittenCell _ _ hs
  · intro b o out
    by_cases hs : Kernel.GridWriteFootprint launch.frames (b,o)
    · obtain ⟨i,hi⟩ := hs
      exact (seen i _ _ hi).trans ((tile i).choose_spec.2.2 _ _ (out _))
    · exact launch.observeUnwrittenCell _ _ hs

#axiomsClean copy_windows

private def lengthAt (i : Nat) : Nat := if i = 0 then 0 else if i = 1 then 2 else 256

private noncomputable def fixture : BlockState :=
  { mem := fun b i =>
      if b = "length" then MemCell.of .int (lengthAt i : ℤ)
      else if b = "old" then MemCell.of .int 1
      else if b = "new" then MemCell.of .int (i * 4 : Nat)
      else if b = "source" then MemCell.real (if i = 1 then 17 else 23)
      else MemCell.real 99
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

/-- Empty, masked and full-width windows. Both active programs read offset 1. -/
example : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary originalKernel.toAlgKernel (tokenGrid 3) fixture F) ∧
    F.mem "output" 0 = MemCell.real 99 ∧ F.mem "output" 4 = MemCell.real 17 ∧
    F.mem "output" 5 = MemCell.real 23 ∧ F.mem "output" 6 = MemCell.real 99 ∧
    F.mem "output" 8 = MemCell.real 17 ∧ F.mem "output" 263 = MemCell.real 23 := by
  obtain ⟨⟨F, ⟨run⟩⟩, every⟩ := copy_windows 3 fixture (fun _ => 1)
    (fun i => i.val * 4) (fun i => lengthAt i.val)
    (by intro i; rfl') (by intro i; rfl') (by intro i; rfl') (by decide) (by decide)
  obtain ⟨hit, off⟩ := every F run
  exact ⟨F, ⟨run⟩, off "output" 0 (by unfold dest; decide), hit 1 0 (by decide),
    hit 1 1 (by decide), off "output" 6 (by unfold dest; decide),
    hit 2 0 (by decide), hit 2 255 (by decide)⟩

end VeriTile.Bench.Repairs.VarLenCopy.Source
