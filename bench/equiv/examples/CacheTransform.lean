import bench.nanogpt.embedding.triton.Forward
import bench.tritonbench_g.cache_transform_triton.Kernels

/-! UNSIGNED (#2686). Gather bytes from an indexed row table. The table entries are converted to uint64 and the
source cell to a byte. This result assumes a byte view and total reads, including the table
read for inactive lanes. It does not justify the host packing or physical address bounds. -/
namespace VeriTile.Bench.Repairs.CacheTransform
open VeriTile.Triton NanoGPT.Embedding
set_option maxHeartbeats 4000000
set_option maxRecDepth 8000
attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

private theorem write {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (out : RegionName) (f v : α → Nat) (b : RegionName) (o : Nat) (w : MemCell)
    (s : BlockState)
    (origin : (∃ k ∈ l, P k ∧ b = out ∧ o = f k) ∨ s.mem b o = w)
    (agree : ∀ k, P k → b = out → o = f k → MemCell.of .nat (v k) = w) :
    (l.foldl (fun t k => if P k then t.writeMemTyped .nat out (f k) (v k) else t) s).mem b o = w := by
  induction l generalizing s with
  | nil => simpa using origin
  | cons i l ih =>
    rw [List.foldl_cons]
    apply ih
    by_cases hit : P i ∧ b = out ∧ o = f i
    · right
      rw [if_pos hit.1]
      simpa only [BlockState.writeMemTyped, if_pos hit.2] using agree i hit.1 hit.2.1 hit.2.2
    have old : (if P i then s.writeMemTyped .nat out (f i) (v i) else s).mem b o = s.mem b o := by
      split
      · next hp => simp only [BlockState.writeMemTyped, if_neg (show ¬(b = out ∧ o = f i) from fun h => hit ⟨hp,h⟩)]
      · rfl
    rcases origin with ⟨j,hj,h⟩|h
    · rcases List.mem_cons.mp hj with rfl|mem
      · exact absurd h hit
      · exact .inl ⟨j,mem,h⟩
    · exact .inr (old.trans h)

/-- The quotation casts each row to uint64 and each stored byte to uint8. -/
def payload (p : Parameters) (s : BlockState) (n : Nat) : MemCell :=
  let row := (s.readMemValue .int p.rows (n / p.rowBytes) % 18446744073709551616).toNat
  MemCell.of .nat (s.readMemValue .nat p.cache (row * p.rowBytes + n % p.rowBytes) % 256)

def lane (p : Parameters) (r : Nat) (i : Fin p.block) := r * p.block + i.val + p.start

def span (p : Parameters) (r : Nat) : WriteFootprint := fun a =>
  a.1 = p.output ∧ ∃ i : Fin p.block, lane p r i < p.count ∧ a.2 = lane p r i

private theorem step (p : Parameters) (s : BlockState) (width : p.rowBytes ≠ 0)
    (bound : (s.pids 0 + 1) * p.block + p.start ≤ 18446744073709551616) :
    ∃ F, exec (source p).toAlgKernel s = some F ∧
      (∀ i : Fin p.block, lane p (s.pids 0) i < p.count →
        F.mem p.output (lane p (s.pids 0) i) = payload p s (lane p (s.pids 0) i)) ∧
      ∀ b o, ¬span p (s.pids 0) (b,o) → F.mem b o = s.mem b o := by
  let idx (i : TileIndex [p.block]) := lane p (s.pids 0) i.1 % 18446744073709551616
  let P (i : TileIndex [p.block]) := idx i < p.count
  let f (i : TileIndex [p.block]) := if P i then idx i else 0
  have repr (i) : idx i = lane p (s.pids 0) i.1 := by
    apply Nat.mod_eq_of_lt
    apply lt_of_lt_of_le _ bound
    rw [Nat.succ_mul]
    exact Nat.add_lt_add_right (Nat.add_lt_add_left i.1.isLt _) _
  have dst (i) (hi : P i) : f i = lane p (s.pids 0) i.1 :=
    (if_pos hi).trans (repr i)
  simp only [source, bodyKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, width, Tile.select, NumericDType.mul, ComparableDType.lt,
    Tile.vec, Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar, -Tile.scalar_eta]
  constructor
  · intro i hi
    erw [write _ P p.output f _ p.output (lane p (s.pids 0) i) (payload p s (lane p (s.pids 0) i)) _ ?_ ?_]
    · left
      have active : P (i,()) := by unfold P; rw [repr]; exact hi
      exact ⟨(i,()), TileShape.mem_allIndices _ _,active,rfl,(dst _ active).symm⟩
    · intro k hk _ e
      rw [e]
      change idx k < p.count at hk
      simp only [payload, f, P, idx, lane] at hk ⊢
      rw [if_pos hk, if_pos hk]
  · intro b o hn
    erw [write _ P p.output f _ b o (s.mem b o) _ ?_ ?_]
    · exact .inr rfl
    intro k hk hb ho
    have active : lane p (s.pids 0) k.1 < p.count := by rw [← repr]; exact hk
    exact absurd ⟨hb,k.1,active,ho.trans (dst k hk)⟩ hn

private theorem disjoint {p : Parameters} {r t : Nat} {a : RegionName × Nat}
    (u : span p r a) (v : span p t a) : r = t := by
  obtain ⟨-,i,-,hi⟩ := u
  obtain ⟨-,j,-,hj⟩ := v
  exact (row_eq i.isLt j.isLt (Nat.add_right_cancel (hi.symm.trans hj))).1

/-- One byte-view launch. The grid may over-cover the requested interval but
even its masked indices must fit uint64. The source fetches the row-table
entry for byte zero on a masked lane. The total memory model supplies that
entry. No allocation, byte packing or hardware address-safety result. -/
theorem gather (p : Parameters) (s : BlockState) (blocks : Nat)
    (width : p.rowBytes ≠ 0) (block : 0 < p.block)
    (cover : p.count ≤ blocks * p.block + p.start)
    (bound : blocks * p.block + p.start ≤ 18446744073709551616) :
    (∃ F, Nonempty (Kernel.GridLaunchedOrdinary (source p).toAlgKernel (tokenGrid blocks) s F)) ∧
    ∀ F, Kernel.GridLaunchedOrdinary (source p).toAlgKernel (tokenGrid blocks) s F →
      (∀ n, p.start ≤ n → n < p.count → F.mem p.output n = payload p s n) ∧
      ∀ b o, (b ≠ p.output ∨ o < p.start ∨ p.count ≤ o) → F.mem b o = s.mem b o := by
  have one (i : GridIndex (tokenGrid blocks)) :
      ∃ f, exec (source p).toAlgKernel (s.withGridIndex i) = some f ∧
        (∀ j : Fin p.block, lane p (tokenOf i) j < p.count →
          f.mem p.output (lane p (tokenOf i) j) = payload p s (lane p (tokenOf i) j)) ∧
        ∀ b o, ¬span p (tokenOf i) (b,o) → f.mem b o = s.mem b o := by
    have h : ((s.withGridIndex i).pids 0 + 1) * p.block + p.start ≤ 18446744073709551616 := by
      rw [withGridIndex_pids_zero]
      exact le_trans (Nat.add_le_add_right (Nat.mul_le_mul_right p.block (tokenOf i).isLt) _) bound
    simpa only [withGridIndex_pids_zero, payload, withGridIndex_readMemValue] using
      step p (s.withGridIndex i) width h
  let frames : Kernel.GridFrames (source p).toAlgKernel (tokenGrid blocks) s := fun i =>
    { final := (one i).choose
      writes := span p (tokenOf i)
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
  · intro n lo hi
    let r : Fin blocks := ⟨(n - p.start) / p.block, (Nat.div_lt_iff_lt_mul block).mpr (by omega)⟩
    let i := (gridEquiv blocks).symm r
    let j : Fin p.block := ⟨(n - p.start) % p.block, Nat.mod_lt _ block⟩
    have repr : lane p (tokenOf i) j = n := by
      have hi' : tokenOf i = r := (gridEquiv blocks).apply_symm_apply r
      unfold lane
      rw [hi']
      exact (congrArg (· + p.start) (Nat.div_add_mod' (n - p.start) p.block)).trans
        (Nat.sub_add_cancel lo)
    have sel : lane p (tokenOf i) j < p.count := by rwa [repr]
    have read := (one i).choose_spec.2.1 j sel
    rw [repr] at read
    let o := n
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
      have mine : span p (tokenOf i) (p.output,o) :=
        ⟨rfl,j,sel,repr.symm⟩
      exact hw (tokenOf_inj (Fin.ext (disjoint hit mine)) ▸ hk)
    · exact launch.observeUnwrittenCell _ _ hs
  · intro b o outside
    by_cases hs : Kernel.GridWriteFootprint launch.frames (b,o)
    · obtain ⟨i,hi⟩ := hs
      refine (seen i _ _ hi).trans ((one i).choose_spec.2.2 _ _ ?_)
      rintro ⟨hb,j,hj,ho⟩
      change b = _ at hb
      change o = _ at ho
      rw [ho] at outside
      rcases outside with ne|lt|ge
      · exact ne hb
      · exact Nat.not_lt_of_le (Nat.le_add_left _ _) lt
      · exact hj.not_ge ge
    · exact launch.observeUnwrittenCell _ _ hs

#axiomsClean gather

private def cfg : Parameters := ⟨"cache","rows","out",6,3,1,4⟩

private noncomputable def fixture : BlockState :=
  { mem := fun b o =>
      if b = cfg.rows then MemCell.of .int (if o = 0 then 1 else 0)
      else if b = cfg.cache then MemCell.of .nat (if o = 4 then 17 else 23)
      else MemCell.of .nat 99
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

/-- The first and last requested bytes come from different rows. Byte zero
and the first inactive byte of the second block retain the output sentinel. -/
example : ∃ F, Nonempty (Kernel.GridLaunchedOrdinary (source cfg).toAlgKernel (tokenGrid 2) fixture F) ∧
    F.mem cfg.output 1 = MemCell.of .nat 17 ∧ F.mem cfg.output 5 = MemCell.of .nat 23 ∧
    F.mem cfg.output 0 = MemCell.of .nat 99 ∧ F.mem cfg.output 6 = MemCell.of .nat 99 := by
  obtain ⟨⟨F, ⟨run⟩⟩, every⟩ := gather cfg fixture 2 (by decide) (by decide) (by decide) (by decide)
  obtain ⟨hit, off⟩ := every F run
  exact ⟨F, ⟨run⟩, hit 1 (by decide) (by decide), hit 5 (by decide) (by decide),
    off _ 0 (.inr (.inl (by decide))), off _ 6 (.inr (.inr (by decide)))⟩

end VeriTile.Bench.Repairs.CacheTransform
