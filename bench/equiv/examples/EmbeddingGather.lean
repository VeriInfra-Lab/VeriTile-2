import bench.nanogpt.embedding.triton.Forward
import bench.tritonbench_g.embedding_triton_kernel.Kernels

/-! UNSIGNED (#2686). Repaired embedding gather (`embedding_kernel_repaired`),
over every ordinary launch of `grid n` programs of 64 positions each. The proof
inducts over the 64-step static loop the front end produces. Weight rows are
copied as opaque reals; out-of-vocabulary IDs store the constant zero. Named
premise: `Layout` (block width covers the embedding width, output rows do not
overlap, the output aliases neither input). No claim about allocation sizes,
signed overflow, host checks or execution on a device. -/

namespace VeriTile.Bench.Repairs.EmbeddingTritonKernel.Structural
open VeriTile.Triton NanoGPT.Embedding
set_option maxHeartbeats 4000000
set_option maxRecDepth 8000
attribute [local simp] ComputeExpr.toAlgorithm? ComputeOp.toAlgorithm? ComputeDType.eraseDType

-- Match the two explicit singleton-axis insertions in the projected quotation.
private theorem col {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (Op.expandDim (shape := [n]) (1 : Fin (0+2)) a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)

private theorem row {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (Op.expandDim (shape := [n]) (0 : Fin (0+2)) a) s = (evalOp a s).map (fun x => ⟨fun i => x.data (i.2.1, ())⟩) :=
  (evalOp_expandDim _ a s).trans (by cases evalOp a s <;> rfl)

private theorem loop_wrap {B : List Stmt} {s1 : BlockState} {Q : BlockState → Prop}
    (P : Nat → BlockState → Prop) (h0 : P 0 s1)
    (hstep : ∀ c t, c < 64 → P c t →
      ∃ t', stepStmts B (t.setReg "start_nn" .nat [] (Tile.scalar c)) = some t' ∧ P (c + 1) t')
    (hQ : ∀ c t, 64 ≤ c → P c t → Q t) :
    ∃ F, (match stepForRangeAux "start_nn" 0 64 1 B s1 with
      | some s' => some s' | none => none) = some F ∧ Q F := by
  obtain ⟨c, t, run, hc, hP⟩ := forRangeAux_inv (by decide) hstep 0 s1 h0
  rw [run]
  exact ⟨t, rfl, hQ c t hc hP⟩

/-- Token ID of sequence position `q`. -/
def tokenId (p : Parameters) (s : BlockState) (q : Nat) : ℤ := s.readMemValue .int p.ids q

/-- The value stored at column `d` of output row `q`: the selected weight row, or
zero for an ID outside `[first, last)`. -/
noncomputable def value (p : Parameters) (s : BlockState) (q d : Nat) : ℝ :=
  if p.first ≤ tokenId p s q ∧ tokenId p s q < p.last then
    s.readMem p.weight ((tokenId p s q - p.first).toNat * p.weightStride + d)
  else 0

structure Inv (p : Parameters) (s : BlockState) (r c : Nat) (t : BlockState) : Prop where
  nn : t.regs .int [1] "offs_nn" = some ⟨fun _ => (r : ℤ) * 64⟩
  dd : t.regs .int [p.width] "offs_d" = some ⟨fun i => ((i.1 : Nat) : ℤ)⟩
  bound : c ≤ 64
  hit : ∀ k < c, r * 64 + k < p.n → ∀ d < p.hidden,
    t.mem p.output ((r * 64 + k) * p.outputStride + d) = .real (value p s (r * 64 + k) d)
  frame : ∀ b o, ¬(b = p.output ∧ ∃ k < c, r * 64 + k < p.n ∧ ∃ d < p.hidden,
    o = (r * 64 + k) * p.outputStride + d) → t.mem b o = s.mem b o

private theorem foldl_regs {α : Type} (l : List α) (P : α → Prop) [DecidablePred P]
    (r : RegionName) (f : α → Nat) (v : α → ℝ) (s : BlockState) :
    (l.foldl (fun acc i => if P i then acc.writeMem r (f i) (v i) else acc) s).regs = s.regs := by
  induction l generalizing s with
  | nil => rfl
  | cons a l ih => rw [List.foldl_cons, ih]; split <;> rfl

private theorem inv_step (p : Parameters) (s t S : BlockState) (r c : Nat) (h : Inv p s r c t) (hc : c < 64)
    (hH : p.hidden ≤ p.width) (hS : p.hidden ≤ p.outputStride)
    (nn : S.regs .int [1] "offs_nn" = some ⟨fun _ => (r : ℤ) * 64⟩)
    (dd : S.regs .int [p.width] "offs_d" = some ⟨fun i => ((i.1 : Nat) : ℤ)⟩)
    (mem : S.mem = t.mem)
    (P : TileIndex [1, p.width] → Prop) [DecidablePred P] (f : TileIndex [1, p.width] → Nat)
    (v : TileIndex [1, p.width] → ℝ)
    (hP : ∀ i, P i ↔ (r * 64 + c < p.n ∧ i.2.1.val < p.hidden))
    (hf : ∀ i, P i → f i = (r * 64 + c) * p.outputStride + i.2.1)
    (hv : ∀ i, P i → v i = value p s (r * 64 + c) i.2.1) :
    Inv p s r (c + 1) ((TileShape.allIndices [1, p.width]).foldl
      (fun acc i => if P i then acc.writeMem p.output (f i) (v i) else acc) S) := by
  have away : ∀ k d, k < c → d < p.hidden → ∀ i, P i → f i ≠ (r * 64 + k) * p.outputStride + d := by
    intro k d hk hd i hi he
    rw [hf i hi] at he
    have := (row_eq (lt_of_lt_of_le ((hP i).1 hi).2 hS) (lt_of_lt_of_le hd hS) he).1
    omega
  refine ⟨?_, ?_, hc, ?_, ?_⟩
  · rw [foldl_regs]; exact nn
  · rw [foldl_regs]; exact dd
  · intro k hk hq d hd
    by_cases old : k < c
    · erw [foldl_store_preserve _ P p.output f _ _ _ (fun i _ hi he => away k d old hd i hi he.2.symm)]
      rw [mem]; exact h.hit k old hq d hd
    · obtain rfl : k = c := by omega
      let i₀ : TileIndex [1, p.width] := (0, ⟨d, lt_of_lt_of_le hd hH⟩, ())
      have hi : P i₀ := (hP i₀).2 ⟨hq, hd⟩
      have e : (r * 64 + k) * p.outputStride + d = f i₀ := (hf i₀ hi).symm
      rw [e]
      erw [foldl_store_hit _ P p.output f _ i₀ (TileShape.mem_allIndices _ _) hi
        (TileShape.allIndices_nodup _) ?_]
      · rw [hv i₀ hi]
      · intro i _ hpi he
        rw [hf i hpi, hf i₀ hi] at he
        have := (row_eq (lt_of_lt_of_le ((hP i).1 hpi).2 hS) (lt_of_lt_of_le hd hS) he).2
        obtain ⟨⟨a, ha⟩, ⟨b, hb⟩, ⟨⟩⟩ := i
        have : a = 0 := by omega
        subst this
        simp only [i₀] at this ⊢
        exact Prod.ext rfl (Prod.ext (Fin.ext (by simpa using this)) rfl)
  · intro b o hn
    erw [foldl_store_preserve _ P p.output f _ b o ?_]
    · rw [mem]
      exact h.frame b o fun ⟨hb, k, hk, hq, d, hd, ho⟩ => hn ⟨hb, k, by omega, hq, d, hd, ho⟩
    · intro i _ hi ⟨hb, he⟩
      exact hn ⟨hb, c, by omega, ((hP i).1 hi).1, i.2.1, ((hP i).1 hi).2, he.trans (hf i hi)⟩

/-- Host layout facts, all checked by `embedding_repaired`: the block covers the
width, rows of the output do not overlap, and the output aliases neither input. -/
def Layout (p : Parameters) : Prop :=
  p.hidden ≤ p.width ∧ p.hidden ≤ p.outputStride ∧ p.weight ≠ p.output ∧ p.ids ≠ p.output

/-- Cells program `r` may write: columns below `hidden` of its 64 live rows. -/
def footprint (p : Parameters) (r : Nat) : WriteFootprint :=
  fun a => a.1 = p.output ∧ ∃ k < 64, r * 64 + k < p.n ∧ ∃ d < p.hidden,
    a.2 = (r * 64 + k) * p.outputStride + d

def Copied (p : Parameters) (s F : BlockState) (r : Nat) : Prop :=
  (∀ k < 64, r * 64 + k < p.n → ∀ d < p.hidden,
    F.mem p.output ((r * 64 + k) * p.outputStride + d) = .real (value p s (r * 64 + k) d)) ∧
  ∀ b o, ¬footprint p r (b, o) → F.mem b o = s.mem b o

private theorem exec_one (p : Parameters) (s : BlockState) (lay : Layout p) :
    ∃ F, exec (sourceKernel .int32 p).toAlgKernel s = some F ∧ Copied p s F (s.pids 0) := by
  obtain ⟨hH, hS, hW, hI⟩ := lay
  simp only [sourceKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    Except.bind, bind]
  simp (config := {maxSteps := 20000000}) [exec, stepStmts, stepStmt, evalOp,
    Tile.bop, Tile.cop, NumericDType.add, NumericDType.mul, ComparableDType.lt,
    Tile.scalar, -Tile.scalar_eta, -stepForRangeAux.step_lt]
  refine loop_wrap (Inv p s (s.pids 0)) ⟨by simp, by simp, by omega, fun k hk => absurd hk (by omega), fun _ _ _ => rfl⟩ ?_ ?_
  · intro c t hc h
    have rid : ∀ o, t.readMemValue .int p.ids o = s.readMemValue .int p.ids o := fun o => by
      simp only [BlockState.readMemValue, BlockState.readMemTyped, h.frame p.ids o (fun h' => hI h'.1)]
    have rw' : ∀ o, t.readMem p.weight o = s.readMem p.weight o := fun o => by
      simp only [BlockState.readMem, h.frame p.weight o (fun h' => hW h'.1)]
    simp (config := {maxSteps := 20000000}) [stepStmts, stepStmt, evalOp,
      Tile.bop, Tile.cop, NumericDType.add, NumericDType.sub, NumericDType.mul, ComparableDType.lt,
      ComparableDType.ge, col, row, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, -Tile.scalar_eta, h.nn, h.dd, rid, rw']
    have e1 : Int.toNat (↑c + ↑(s.pids 0) * 64) = s.pids 0 * 64 + c := by omega
    apply inv_step p s t _ (s.pids 0) c h hc hH hS
    · simp [h.nn]
    · simp [h.dd]
    · rfl
    · intro i
      have e : ((c : ℤ) + (s.pids 0 : ℤ) * 64 < (p.n : ℤ)) ↔ s.pids 0 * 64 + c < p.n := by omega
      exact and_congr_left' e
    · rintro i ⟨hq, -⟩
      rw [if_pos hq]
      have : ((↑c + ↑(s.pids 0) * 64) * ↑p.outputStride + ↑↑i.2.1 : ℤ) =
          (((s.pids 0 * 64 + c) * p.outputStride + i.2.1 : ℕ) : ℤ) := by push_cast; ring
      rw [this, Int.toNat_natCast]
    · rintro i ⟨hq, hd⟩
      simp only [hq, hd, if_true, e1, value, tokenId, and_true, true_and]
      split_ifs with hid
      · rw [toNat_row _ (sub_nonneg.mpr hid.1)]; rfl
      · norm_num
  · intro c t hc h
    have := h.bound
    exact ⟨fun k hk => h.hit k (by omega), fun b o hn => h.frame b o fun ⟨hb, k, hk, hq, d, hd, ho⟩ =>
      hn ⟨hb, k, by omega, hq, d, hd, ho⟩⟩

private theorem unique {p : Parameters} (hS : p.hidden ≤ p.outputStride) {r r' : Nat} {a : MemCellAddr}
    (u : footprint p r a) (v : footprint p r' a) : r = r' := by
  obtain ⟨-, k, hk, -, d, hd, ha⟩ := u
  obtain ⟨-, k', hk', -, d', hd', hb⟩ := v
  have e := (row_eq (lt_of_lt_of_le hd hS) (lt_of_lt_of_le hd' hS) (ha.symm.trans hb)).1
  exact (row_eq hk hk' e).1

/-- Existence of an ordinary launch over `grid n` programs, the exact final
value of every live output row and column, and preservation of every other cell. -/
def Result (p : Parameters) (k : ComputeKernel) (s : BlockState) : Prop :=
  (∃ F, Nonempty (Kernel.GridLaunchedOrdinary k.toAlgKernel (tokenGrid (grid p.n)) s F)) ∧
  ∀ F, Kernel.GridLaunchedOrdinary k.toAlgKernel (tokenGrid (grid p.n)) s F →
    (∀ q < p.n, ∀ d < p.hidden,
      F.mem p.output (q * p.outputStride + d) = .real (value p s q d)) ∧
    ∀ b o, (∀ r, ¬footprint p r (b, o)) → F.mem b o = s.mem b o

/-- UNSIGNED (#2686). Every ordinary launch of the repaired embedding source
writes, for each position `q < n` and column `d < hidden`, the weight entry of
row `id - first` when `first ≤ id < last`, and zero otherwise; padded positions,
padded columns and every other cell keep their initial value. Named premise:
`Layout`, which the host wrapper checks. -/
theorem embedding_correct (p : Parameters) (lay : Layout p) (s : BlockState) :
    Result p (sourceKernel .int32 p) s := by
  have one (i : GridIndex (tokenGrid (grid p.n))) :
      ∃ F, exec (sourceKernel .int32 p).toAlgKernel (s.withGridIndex i) = some F ∧
        Copied p s F (tokenOf i) := by
    obtain ⟨F, run, hit, off⟩ := exec_one p (s.withGridIndex i) lay
    refine ⟨F, run, ?_, ?_⟩
    · simpa only [withGridIndex_pids_zero, value, tokenId, withGridIndex_readMem,
        withGridIndex_readMemValue] using hit
    · simpa only [withGridIndex_pids_zero, BlockState.withGridIndex_mem] using off
  let frames : Kernel.GridFrames (sourceKernel .int32 p).toAlgKernel (tokenGrid (grid p.n)) s := fun i =>
    { final := (one i).choose
      writes := footprint p (tokenOf i)
      h_exec := (one i).choose_spec.1
      h_writeWithin := fun b o hn => ((one i).choose_spec.2.2 b o hn).symm }
  have disj : Kernel.GridWritesDisjoint frames :=
    fun _ _ h _ hi hj => h (tokenOf_inj (Fin.ext (unique lay.2.1 hi hj)))
  refine ⟨⟨_, ⟨⟨frames, disj, rfl⟩⟩⟩, fun F launch => ?_⟩
  have atFrame (i : GridIndex (tokenGrid (grid p.n))) :
      Copied p s (launch.frames i).final (tokenOf i) := by
    obtain ⟨f, hf, h⟩ := one i
    rw [Option.some.inj ((launch.frames i).h_exec.symm.trans hf)]
    exact h
  constructor
  · intro q hq d hd
    let n : Fin (grid p.n) := ⟨q / 64, by unfold grid; omega⟩
    let i := (gridEquiv (grid p.n)).symm n
    have ti : tokenOf i = n := (gridEquiv (grid p.n)).apply_symm_apply n
    have repr : (tokenOf i).val * 64 + q % 64 = q := by rw [ti]; simp only [n]; omega
    have hit := (atFrame i).1 (q % 64) (Nat.mod_lt _ (by decide)) (by rw [repr]; exact hq) d hd
    rw [repr] at hit
    rw [← hit]
    let o := q * p.outputStride + d
    have mine : footprint p (tokenOf i) (p.output, o) :=
      ⟨rfl, q % 64, Nat.mod_lt _ (by decide), by rw [repr]; exact hq, d, hd, by rw [repr]⟩
    by_cases hw : (launch.frames i).writes (p.output, o)
    · exact launch.observeOrdinaryCell i _ _ hw
    have init := Kernel.execFrame_mem_eq_initial_of_not_writes i (launch.frames i) _ _ hw
    by_cases hs : Kernel.GridWriteFootprint launch.frames (p.output, o)
    · obtain ⟨j, hj⟩ := hs
      rw [launch.observeOrdinaryCell j _ _ hj, (atFrame j).2 _ _ ?_, init]
      intro hj'
      exact hw (tokenOf_inj (Fin.ext (unique lay.2.1 hj' mine)) ▸ hj)
    · exact (launch.observeUnwrittenCell _ _ hs).trans init.symm
  · intro b o hn
    by_cases hs : Kernel.GridWriteFootprint launch.frames (b, o)
    · obtain ⟨q, hq⟩ := hs
      exact (launch.observeOrdinaryCell q _ _ hq).trans ((atFrame q).2 b o (hn _))
    · exact launch.observeUnwrittenCell _ _ hs

#axiomsClean embedding_correct

namespace Witness

/-- 65 positions, so the second program has one live row and 63 padded rows.
Width 2, vocabulary `[10, 12)`. Position 0 holds ID 11 and position 64 holds
the out-of-range ID 99. -/
private abbrev cfg : Parameters := ⟨"weight", "ids", "out", 10, 12, 2, 2, 65, 2, 2⟩

private noncomputable def initial : BlockState :=
  { mem := fun b o =>
      if b = cfg.ids then MemCell.of .int (if o = 0 then 11 else 99)
      else if b = cfg.weight then MemCell.real (if o = 3 then 17 else 23)
      else MemCell.real 5
    regs := fun _ _ _ => none
    pids := fun _ => 0 }

private theorem layout : Layout cfg := ⟨le_rfl, le_rfl, by decide, by decide⟩

/-- Column 1 of row 0 reads weight row 1; row 64 is zeroed for its invalid ID;
padded position 65 and the cell past the last row keep their sentinel. -/
theorem rows :
    ∃ F, Nonempty (Kernel.GridLaunchedOrdinary (sourceKernel .int32 cfg).toAlgKernel
        (tokenGrid (grid 65)) initial F) ∧
      F.mem "out" 1 = MemCell.real 17 ∧ F.mem "out" 128 = MemCell.real 0 ∧
      F.mem "out" 130 = MemCell.real 5 := by
  obtain ⟨⟨F, ⟨run⟩⟩, every⟩ := embedding_correct cfg layout initial
  obtain ⟨hit, off⟩ := every F run
  have h0 := hit 0 (by decide) 1 (by decide)
  have h1 := hit 64 (by decide) 0 (by decide)
  have t0 : tokenId cfg initial 0 = 11 := rfl
  have t1 : tokenId cfg initial 64 = 99 := rfl
  have w3 : initial.readMem cfg.weight 3 = 17 := rfl
  have v0 : value cfg initial 0 1 = 17 := by
    rw [value, t0, if_pos (by decide), show (11 - cfg.first).toNat * cfg.weightStride + 1 = 3 from rfl, w3]
  have v1 : value cfg initial 64 0 = 0 := by rw [value, t1, if_neg (by decide)]
  refine ⟨F, ⟨run⟩, (h0.trans (by rw [v0])), (h1.trans (by rw [v1])), (off _ _ ?_).trans rfl⟩
  rintro r ⟨-, k, hk, hq, d, hd, he⟩
  simp only [cfg] at hq hd he
  omega

end Witness

end VeriTile.Bench.Repairs.EmbeddingTritonKernel.Structural
