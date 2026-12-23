import bench.nanogpt.embedding.triton.Forward
import bench.tritonbench_g.masked_select.Kernels

/-! UNSIGNED (#2686). The selected FP32 path of masked_select_kernel.
Use the supplied inclusive count only at selected positions. A strictly
increasing count on those positions makes the writes disjoint. -/

namespace VeriTile.Bench.Repairs.MaskedSelect
open VeriTile.Triton NanoGPT.Embedding
open VeriTile.Bench.TritonBenchG.MaskedSelect.TypedCopy (Parameters)
set_option maxHeartbeats 4000000
set_option maxRecDepth 8000
attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

def selected (p : Parameters) (s : BlockState) (n : Nat) : Prop :=
  n < p.size ∧ s.readMemValue .bool p.selection.cast n = Bool.true

def countBefore (p : Parameters) (s : BlockState) (n : Nat) : Nat :=
  ((List.range n).filter fun j => s.readMemValue .bool p.selection.cast j).length

def Prefix (p : Parameters) (s : BlockState) : Prop :=
  ∀ n, selected p s n →
    s.readMemValue .int p.prefixSum.cast n = ((countBefore p s n : ℤ) + 1)

private theorem grow {p : Parameters} {s : BlockState} {n m : Nat}
    (sel : selected p s n) (lt : n < m) : countBefore p s n < countBefore p s m := by
  unfold countBefore
  induction m, lt using Nat.le_induction with
  | base => simp [List.range_succ, sel.2]
  | succ m _ ih =>
    rw [List.range_succ, List.filter_append, List.length_append]
    omega

private theorem unique {p : Parameters} {s : BlockState} {n m : Nat}
    (a : selected p s n) (b : selected p s m) (h : countBefore p s n = countBefore p s m) : n = m := by
  rcases lt_trichotomy n m with lt|eq|gt
  · exact absurd h (grow a lt).ne
  · exact eq
  · exact absurd h (grow b gt).ne'

def window (p : Parameters) (s : BlockState) (r : Nat) : WriteFootprint :=
  fun a => a.1 = p.output ∧ ∃ i : Fin p.width, selected p s (r * p.width + i) ∧
    a.2 = countBefore p s (r * p.width + i)

private theorem step (p : Parameters) (s : BlockState) (h : Prefix p s) :
    ∃ F, exec (kernel p).toAlgKernel s = some F ∧
      (∀ i : Fin p.width, selected p s (s.pids 0 * p.width + i) →
        F.mem p.output (countBefore p s (s.pids 0 * p.width + i)) =
          MemCell.real (s.readMem p.input (s.pids 0 * p.width + i))) ∧
      ∀ b o, ¬window p s (s.pids 0) (b,o) → F.mem b o = s.mem b o := by
  let ix (i : TileIndex [p.width]) := s.pids 0 * p.width + i.1.val
  let P (i : TileIndex [p.width]) :=
    (ix i < p.size ∧ s.readMemValue .bool p.selection.cast (ix i) = Bool.true) ∧ ix i < p.size
  let f (i : TileIndex [p.width]) :=
    (if ix i < p.size then s.readMemValue .int p.prefixSum.cast (ix i) else 0).toNat - 1
  have addr (j) (hj : P j) : f j = countBefore p s (ix j) := by
    simp [f, hj.2, h _ hj.1]
  simp only [kernel, sourceForKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.sub, NumericDType.mul, ComparableDType.lt,
    Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
  constructor
  · intro i hi
    let j : TileIndex [p.width] := (i, ())
    have hj : P j := ⟨hi,hi.1⟩
    have inj : ∀ k ∈ TileShape.allIndices [p.width], P k → f k = f j → k = j := by
      intro k _ hk he
      rw [addr k hk, addr j hj] at he
      exact Prod.ext (Fin.ext (Nat.add_left_cancel (unique hk.1 hj.1 he))) rfl
    rw [← show f j = countBefore p s (s.pids 0 * p.width + i) from addr j hj]
    erw [foldl_store_hit _ P p.output f _ j (TileShape.mem_allIndices _ _) hj
      (TileShape.allIndices_nodup _) inj]
    simp [j, hi.1]
  · intro b o hn
    erw [foldl_store_preserve _ P p.output f _ b o ?_]
    · rfl
    · exact fun j _ hj he => hn ⟨he.1, j.1, hj.1, he.2.trans (addr j hj)⟩


private theorem disjoint {p : Parameters} {s : BlockState} {r t : Nat} {a : RegionName × Nat}
    (u : window p s r a) (v : window p s t a) : r = t := by
  obtain ⟨-,i,si,hi⟩ := u
  obtain ⟨-,j,sj,hj⟩ := v
  exact (row_eq i.isLt j.isLt (unique si sj (hi.symm.trans hj))).1

/-- Every ordinary covering launch packs selected FP32 lanes in input order.
The host supplies its broadcast, contiguous input and mask, and the inclusive
prefix table on selected lanes. Width and the number of blocks are arbitrary.
No claim about host allocation or representability of the integer offsets. -/
theorem compact (p : Parameters) (s : BlockState) (blocks : Nat)
    (width : 0 < p.width) (cover : p.size ≤ blocks * p.width) (prefix_ok : Prefix p s) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary (kernel p).toAlgKernel (tokenGrid blocks) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary (kernel p).toAlgKernel (tokenGrid blocks) s F →
      (∀ n, selected p s n →
        F.mem p.output (countBefore p s n) = MemCell.real (s.readMem p.input n)) ∧
      ∀ b o, (b ≠ p.output ∨ ∀ n, selected p s n → o ≠ countBefore p s n) →
        F.mem b o = s.mem b o := by
  have one (i : GridIndex (tokenGrid blocks)) :
      ∃ f, exec (kernel p).toAlgKernel (s.withGridIndex i) = some f ∧
        (∀ j : Fin p.width, selected p s ((tokenOf i).val * p.width + j) →
          f.mem p.output (countBefore p s ((tokenOf i).val * p.width + j)) =
            MemCell.real (s.readMem p.input ((tokenOf i).val * p.width + j))) ∧
        ∀ b o, ¬window p s (tokenOf i) (b,o) → f.mem b o = s.mem b o := by
    have h : Prefix p (s.withGridIndex i) := by
      simpa only [Prefix, countBefore, selected, withGridIndex_readMemValue] using prefix_ok
    simpa only [window, selected, countBefore, withGridIndex_pids_zero, withGridIndex_readMemValue,
      withGridIndex_readMem] using step p (s.withGridIndex i) h
  let frames : Kernel.GridFrames (kernel p).toAlgKernel (tokenGrid blocks) s := fun i =>
    { final := (one i).choose
      writes := window p s (tokenOf i)
      h_exec := (one i).choose_spec.1
      h_writeWithin := fun b o hn => ((one i).choose_spec.2.2 b o hn).symm }
  have disj : Kernel.GridWritesDisjoint frames :=
    fun _ _ h _ hi hj => h (tokenOf_inj (Fin.ext (disjoint hi hj)))
  refine ⟨⟨_, ⟨⟨frames, disj, rfl⟩⟩⟩, fun F launch => ?_⟩
  have seen (i : GridIndex (tokenGrid blocks)) (b : RegionName) (o : Nat)
      (hit : (launch.frames i).writes (b,o)) :
      F.mem b o = (one i).choose.mem b o :=
    (launch.observeOrdinaryCell i b o hit).trans
      (congrArg (fun t : BlockState => t.mem b o)
        (Option.some.inj ((launch.frames i).h_exec.symm.trans (one i).choose_spec.1)))
  constructor
  · intro n keep
    let r : Fin blocks := ⟨n / p.width, (Nat.div_lt_iff_lt_mul width).mpr (keep.1.trans_le cover)⟩
    let i := (gridEquiv blocks).symm r
    let j : Fin p.width := ⟨n % p.width, Nat.mod_lt _ width⟩
    have repr : (tokenOf i).val * p.width + j.val = n := by
      have hi : tokenOf i = r := (gridEquiv blocks).apply_symm_apply r
      rw [hi]; exact Nat.div_add_mod' n p.width
    have sel : selected p s ((tokenOf i).val * p.width + j) := by rwa [repr]
    have read := (one i).choose_spec.2.1 j sel
    rw [repr] at read
    let o := countBefore p s n
    by_cases hw : (launch.frames i).writes (p.output,o)
    · exact (seen i _ _ hw).trans read
    have init := Kernel.execFrame_mem_eq_initial_of_not_writes i (launch.frames i) _ _ hw
    have same := Option.some.inj ((launch.frames i).h_exec.symm.trans (one i).choose_spec.1)
    rw [same] at init
    refine Eq.trans ?_ (init.symm.trans read)
    by_cases hs : Kernel.GridWriteFootprint launch.frames (p.output,o)
    · obtain ⟨k,hk⟩ := hs
      refine (seen k _ _ hk).trans ((one k).choose_spec.2.2 _ _ ?_)
      intro hit
      have mine : window p s (tokenOf i) (p.output,o) :=
        ⟨rfl,j,sel,congrArg (countBefore p s) repr.symm⟩
      exact hw (tokenOf_inj (Fin.ext (disjoint hit mine)) ▸ hk)
    · exact launch.observeUnwrittenCell _ _ hs
  · intro b o outside
    by_cases hs : Kernel.GridWriteFootprint launch.frames (b,o)
    · obtain ⟨i,hi⟩ := hs
      refine (seen i _ _ hi).trans ((one i).choose_spec.2.2 _ _ ?_)
      rintro ⟨hb,j,hj,ho⟩
      exact outside.elim (· hb) (fun h => h _ hj ho)
    · exact launch.observeUnwrittenCell _ _ hs

#axiomsClean compact

private def exampleArgs : Parameters := ⟨"X", "Y", ⟨"mask"⟩, ⟨"prefix"⟩, 3, 2⟩
private noncomputable def initial : BlockState :=
  { mem := fun b o =>
      if b = exampleArgs.selection.cast then MemCell.of .bool (decide (o ≠ 1))
      else if b = exampleArgs.prefixSum.cast then MemCell.of .int (if o < 2 then 1 else 2)
      else if b = exampleArgs.input then MemCell.real (if o = 0 then 17 else 23)
      else MemCell.real 99
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

/-- Skip input 1 and ignore the true mask outside size 3 in the second block. -/
example :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary (kernel exampleArgs).toAlgKernel (tokenGrid 2) initial F) ∧
      F.mem exampleArgs.output 0 = MemCell.real 17 ∧
      F.mem exampleArgs.output 1 = MemCell.real 23 ∧
      F.mem exampleArgs.output 2 = MemCell.real 99 := by
  have ids : Prefix exampleArgs initial := by
    intro n hn
    have h : n < 3 := hn.1
    interval_cases n
    · rfl'
    · have bad : Bool.false = Bool.true := hn.2
      cases bad
    · rfl'
  obtain ⟨⟨F, ⟨run⟩⟩, all_runs⟩ := compact exampleArgs initial 2 (by decide) (by decide) ids
  obtain ⟨hit, off⟩ := all_runs F run
  refine ⟨F, ⟨run⟩, ?_, ?_, ?_⟩
  · exact hit 0 ⟨by decide, by rfl'⟩
  · exact hit 2 ⟨by decide, by rfl'⟩
  · refine (off _ _ (.inr ?_)).trans (by rfl')
    intro n hn
    have h : n < 3 := hn.1
    interval_cases n <;> intro he <;> cases he

end VeriTile.Bench.Repairs.MaskedSelect
