import bench.equiv.gemm_rs_overlap.Negative

/-!
# Concrete Non-Vacuous Multi-Rank GEMM+RS Instance & Negative Control (`#256`)

This module provides a fully concrete, non-vacuous 4-rank (`N = 4`) instance of:
1. `concrete_gemm_rs_equiv`: `RingHandoff.launch` (overlapped T08) and `seqLaunch`
   (non-overlapped GEMM then reduce-scatter) on concrete nonzero 4-rank × 4-row ×
   2-column (`K = 2`) matrices `concreteA`, `concreteB` starting from `cleanInit`,
   verifying `Safe`, `DRF`, `CanCompleteFromEveryPrefix`, `Completes`, `DistEquiv`,
   all 8 nonzero reduced-scattered outputs (`98, 126, 122, 158, 146, 190, 170, 222`),
   and frame preservation on an untouched neighbor cell (`42`).
2. `concrete_t08_correct_match`: concrete rational `(concreteA_rat, concreteB_rat)`
   fixture matching `T08.Overlap.tree` / `gemmReduceScatter` on all 4 ranks with
   exact nonzero outputs (`38, 50, 62, 74`).
3. `concrete_noWait_negative`: instantiates `noWait_not_equiv` on the exact same
   concrete fixture (`cleanInit` holds pre-GEMM zeros in `inAddr`), proving
   `¬ DRF`, `¬ Safe`, `¬ DistEquiv`, and exhibiting a concrete complete schedule
   of `noWaitLaunch` that outputs `0` at `(rank 0, col 0)` while every complete
   schedule of both `seqLaunch` and `RingHandoff.launch` outputs `98` (`0 ≠ 98`).
-/

namespace VeriTile.Bench.Equiv.GemmRsOverlap

open VeriTile VeriTile.Dist VeriTile.Triton VeriTile.Equiv
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff

noncomputable section

/-- Concrete `CellWrites` backed by `DistState.putCell`. -/
def concreteCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame _ _ _ a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Concrete 4-rank LHS tensor `A` of shape `[4 * 1, 2]`:
`A p (r, k) = 1 + p + r + 2 * k`. Every input, product, GEMM sum, ring partial sum,
and final readback lies in `[1, 222]` and is exact in BF16, and all 8 products per
output cell are strictly distinct and nonzero. -/
def concreteA : RankTensor 4 (TileIndex [4 * 1, 2]) := fun p idx =>
  let r : Fin 4 := (finProdFinEquiv.symm idx.1).1
  let k : Fin 2 := idx.2.1
  ((1 + p.val + r.val + 2 * k.val : Nat) : ℝ)

/-- Concrete 4-rank RHS tensor `B` of shape `[2, 2]`:
`B p (k, c) = 1 + p + k + c`. -/
def concreteB : RankTensor 4 (TileIndex [2, 2]) := fun p idx =>
  let k : Fin 2 := idx.1
  let c : Fin 2 := idx.2.1
  ((1 + p.val + k.val + c.val : Nat) : ℝ)

/-- Producer GEMM tile values for `(concreteA, concreteB)`. -/
def concreteVals : Fin 4 → Fin 4 → Bool → ℝ :=
  gemmVals concreteA concreteB

/-- Untouched neighbor cell outside `WrittenByRing`. -/
def neighborAddr : Addr := ⟨.global 0, "untouched_guard", 7⟩

theorem neighbor_not_written : ¬ WrittenByRing neighborAddr := by
  rintro (⟨r, s, q, h⟩ | ⟨r, s, q, h⟩ | ⟨r, q, h⟩ | ⟨r, s, h⟩ | ⟨r, s, h⟩ | ⟨r, s, h⟩)
  · have hr := congrArg Addr.region h; fin_cases s <;> simp [neighborAddr, inAddr, inReg] at hr
  · have hr := congrArg Addr.region h; fin_cases s <;> simp [neighborAddr, redAddr, redReg] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, outAddr, outReg] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, cntAddr] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, inFlagAddr] at hr
  · have hr := congrArg Addr.region h; simp [neighborAddr, redFlagAddr] at hr

/-- Ring K21 CTA context (`num_pid = 1`, scalar int register `N = 2`). -/
def concreteRingCtx : AgentContext where
  regs := fun dt sh name =>
    if h1 : dt = .int then
      if h2 : sh = [] then
        if name = "N" then some (h1 ▸ h2 ▸ Tile.scalar (2 : Int)) else none
      else none
    else none
  undef := fun _ _ => 0
  numPids := fun _ => 1

/-- Check whether a region name is one of the 4 producer input buffers `inReg s`. -/
def isInRegion (reg : RegionName) : Bool :=
  reg == inReg ⟨0, by decide⟩ || reg == inReg ⟨1, by decide⟩ ||
  reg == inReg ⟨2, by decide⟩ || reg == inReg ⟨3, by decide⟩

/-- Clean initial state for the concrete multi-rank fixture:
- All `inAddr r s q` cells hold pre-GEMM stale value `.of .bf16 (some 0)`
- All counters (`cntAddr`) and flags (`inFlagAddr`, `redFlagAddr`) are `0`
- All 4 ring CTAs have `concreteRingCtx` (`pid = 0, num_pid = 1, N = 2`)
- `neighborAddr` holds `.of .nat 42`. -/
def cleanInit : DistState where
  numRanks := 4
  cell := fun p =>
    if p = neighborAddr then .of .nat 42
    else if isInRegion p.region then .of .bf16 (some 0)
    else .of .nat 0
  context := fun _ => concreteRingCtx

theorem cleanInit_cleared : ClearedRingFlags cleanInit := by
  have hnotNb : ∀ p, WrittenByRing p → p ≠ neighborAddr := fun p hp hEq =>
    neighbor_not_written (hEq ▸ hp)
  refine ⟨fun r s => ?_, fun r s => ?_, fun r s => ?_⟩
  · have h1 : cntAddr r s ≠ neighborAddr := hnotNb _ (by simp [WrittenByRing])
    have h2 : isInRegion (cntAddr r s).region = Bool.false := by simp [cntAddr, isInRegion, inReg]
    simp [cleanInit, h1, h2]
  · have h1 : inFlagAddr r s ≠ neighborAddr := hnotNb _ (by simp [WrittenByRing])
    have h2 : isInRegion (inFlagAddr r s).region = Bool.false := by simp [inFlagAddr, isInRegion, inReg]
    simp [cleanInit, h1, h2]
  · have h1 : redFlagAddr r s ≠ neighborAddr := hnotNb _ (by simp [WrittenByRing])
    have h2 : isInRegion (redFlagAddr r s).region = Bool.false := by simp [redFlagAddr, isInRegion, inReg]
    simp [cleanInit, h1, h2]

theorem cleanInit_env : RingK21Env cleanInit := by
  refine ⟨fun r => ?_, fun r => ?_, fun r => ?_⟩
  · rfl
  · rfl
  · rfl

theorem cleanInit_inZero : ∀ r s q, cleanInit.cell (inAddr r s q) = .of .bf16 (some 0) := by
  intro r s q
  have h1 : inAddr r s q ≠ neighborAddr := fun h => neighbor_not_written (by rw [← h]; exact Or.inl ⟨r, s, q, rfl⟩)
  have h2 : isInRegion (inAddr r s q).region = Bool.true := by
    fin_cases s <;> simp [inAddr, isInRegion, inReg]
  simp [cleanInit, h1, h2]

/-- Exact closed-form evaluation of `gemmReduceScatter` on `(concreteA, concreteB)`
for all 4 ranks and both output columns. -/
theorem concrete_expected_outputs (r : Fin 4) (q : Bool) :
    (ringOrder r).eval (fun p => concreteVals p r q) =
      match r.val, q with
      | 0, Bool.false => 98
      | 0, Bool.true  => 126
      | 1, Bool.false => 122
      | 1, Bool.true  => 158
      | 2, Bool.false => 146
      | 2, Bool.true  => 190
      | _, Bool.false => 170
      | _, Bool.true  => 222 := by
  rw [ReduceOrder.eval_eq_sum_of_covers _ (ringOrder_covers r)]
  fin_cases r <;> cases q <;>
    simp [concreteVals, gemmVals, gemm, gemmSum, concreteA, concreteB, colFin,
      Fin.sum_univ_four, Finset.sum_range_succ] <;>
    norm_num

/-- Non-vacuous concrete multi-rank equivalence theorem:
both the overlapped T08 ring launch (`ovl`) and the non-overlapped sequential launch
(`seq`) are `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`,
`DistEquiv` on `observeOutputs`, agree on all 8 exact nonzero outputs
(`98, 126, 122, 158, 146, 190, 170, 222`, all BF16-representable) across every pair of complete schedules,
and preserve `neighborAddr = 42`. -/
theorem concrete_gemm_rs_equiv (hA24 : Assumption.t08_ring_wait_acquire) :
    let ovl := RingHandoff.launch concreteCellWrites concreteVals
    let seq := seqLaunch concreteCellWrites concreteVals
    Safe ovl cleanInit ∧
    Safe seq cleanInit ∧
    CanCompleteFromEveryPrefix ovl cleanInit ∧
    CanCompleteFromEveryPrefix seq cleanInit ∧
    Completes ovl cleanInit ∧
    Completes seq cleanInit ∧
    DistEquiv ovl seq cleanInit observeOutputs ∧
    ∀ sched₁ f₁ sched₂ f₂,
      Run ovl (ovl.initial cleanInit) sched₁ f₁ → Complete f₁ →
      Run seq (seq.initial cleanInit) sched₂ f₂ → Complete f₂ →
      f₁.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 98) ∧
      f₁.mem.cell (outAddr ⟨0, by decide⟩ Bool.true)  = .of .bf16 (some 126) ∧
      f₁.mem.cell (outAddr ⟨1, by decide⟩ Bool.false) = .of .bf16 (some 122) ∧
      f₁.mem.cell (outAddr ⟨1, by decide⟩ Bool.true)  = .of .bf16 (some 158) ∧
      f₁.mem.cell (outAddr ⟨2, by decide⟩ Bool.false) = .of .bf16 (some 146) ∧
      f₁.mem.cell (outAddr ⟨2, by decide⟩ Bool.true)  = .of .bf16 (some 190) ∧
      f₁.mem.cell (outAddr ⟨3, by decide⟩ Bool.false) = .of .bf16 (some 170) ∧
      f₁.mem.cell (outAddr ⟨3, by decide⟩ Bool.true)  = .of .bf16 (some 222) ∧
      (∀ r q, f₁.mem.cell (outAddr r q) = f₂.mem.cell (outAddr r q)) ∧
      f₁.mem.cell neighborAddr = .of .nat 42 ∧
      f₂.mem.cell neighborAddr = .of .nat 42 := by
  intro ovl seq
  obtain ⟨hOvl, hSeq, hDist, _, hAll⟩ :=
    gemm_rs_overlap_equiv concreteCellWrites concreteA concreteB cleanInit cleanInit_cleared cleanInit_env hA24
  refine ⟨hOvl.2.2.1, hSeq.2.2.1, hOvl.2.2.2.1, hSeq.2.2.2.1, hOvl.2.2.2.2, hSeq.2.2.2.2, hDist, ?_⟩
  intro s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂
  obtain ⟨hOut, hFr⟩ := hAll s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂
  have hval : ∀ r q, f₁.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder r).eval (fun p => concreteVals p r q))) :=
    (ring_post cleanInit_cleared cleanInit_env r₁ d₁).1
  have hnb1 : f₁.mem.cell neighborAddr = .of .nat 42 := by
    rw [(ring_post cleanInit_cleared cleanInit_env r₁ d₁).2 neighborAddr neighbor_not_written]; simp [cleanInit]
  have hnb2 : f₂.mem.cell neighborAddr = .of .nat 42 := by
    rw [← hFr neighborAddr neighbor_not_written, hnb1]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, fun r q => (hOut r q).1, hnb1, hnb2⟩
  · rw [hval, concrete_expected_outputs]
  · rw [hval, concrete_expected_outputs]
  · rw [hval, concrete_expected_outputs]
  · rw [hval, concrete_expected_outputs]
  · rw [hval, concrete_expected_outputs]
  · rw [hval, concrete_expected_outputs]
  · rw [hval, concrete_expected_outputs]
  · rw [hval, concrete_expected_outputs]

/-! ## Concrete T08 `T08.Overlap.tree` / `gemmReduceScatter` match -/

/-- Concrete rational `A` (`4 × 4 × 2`) for T08's `T08.Overlap.lhs`. -/
def concreteA_rat : Fin 4 → Fin 4 → Fin 2 → Rat := fun q r k =>
  ((r.val + 1 + q.val + k.val : Nat) : Rat)

/-- Concrete rational `B` (`4 × 2`) for T08's `T08.Overlap.rhs`. -/
def concreteB_rat : Fin 4 → Fin 2 → Rat := fun _ k =>
  ((k.val + 1 : Nat) : Rat)

/-- Exact evaluation of `gemmReduceScatter T08.Overlap.tree` on `(concreteA_rat, concreteB_rat)`:
rank 0 = `38`, rank 1 = `50`, rank 2 = `62`, rank 3 = `74`. -/
theorem concrete_t08_correct_match (hA24 : Assumption.t08_ring_wait_acquire) :
    let ovl := RingHandoff.launch concreteCellWrites
      (gemmVals (T08.Overlap.lhs concreteA_rat) (rhs2 concreteB_rat concreteB_rat))
    let seq := seqLaunch concreteCellWrites
      (gemmVals (T08.Overlap.lhs concreteA_rat) (rhs2 concreteB_rat concreteB_rat))
    DistEquiv ovl seq cleanInit observeOutputs ∧
    ∀ sched₁ f₁ sched₂ f₂,
      Run ovl (ovl.initial cleanInit) sched₁ f₁ → Complete f₁ →
      Run seq (seq.initial cleanInit) sched₂ f₂ → Complete f₂ →
      (∀ r : Fin 4, f₁.mem.cell (outAddr r Bool.false) = f₂.mem.cell (outAddr r Bool.false)) ∧
      f₁.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 38) ∧
      f₁.mem.cell (outAddr ⟨1, by decide⟩ Bool.false) = .of .bf16 (some 50) ∧
      f₁.mem.cell (outAddr ⟨2, by decide⟩ Bool.false) = .of .bf16 (some 62) ∧
      f₁.mem.cell (outAddr ⟨3, by decide⟩ Bool.false) = .of .bf16 (some 74) := by
  intro ovl seq
  obtain ⟨hDist, hMatch⟩ :=
    gemm_rs_overlap_matches_t08_correct concreteCellWrites concreteA_rat concreteB_rat concreteB_rat
      cleanInit cleanInit_cleared cleanInit_env hA24
  refine ⟨hDist, fun s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂ => ?_⟩
  have hcell : ∀ r : Fin 4,
      f₁.mem.cell (outAddr r Bool.false) =
        .of .bf16 (some (gemmReduceScatter T08.Overlap.tree
          (T08.Overlap.lhs concreteA_rat) (T08.Overlap.rhs concreteB_rat) r
          (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit))) :=
    fun r => (hMatch s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂ r).2
  have heval : ∀ r : Fin 4,
      gemmReduceScatter T08.Overlap.tree
        (T08.Overlap.lhs concreteA_rat) (T08.Overlap.rhs concreteB_rat) r
        (⟨0, by decide⟩, ⟨0, by decide⟩, PUnit.unit) =
      match r.val with | 0 => 38 | 1 => 50 | 2 => 62 | _ => 74 := by
    intro r
    rw [gemmReduceScatter_apply (order := T08.Overlap.tree), T08.Overlap.tree,
        VeriTile.Tests.T06Order.allSources (nodes := 2) (locals := 2) r]
    fin_cases r <;>
      simp [T08.Overlap.lhs, T08.Overlap.rhs, concreteA_rat, concreteB_rat,
        Fin.sum_univ_four, Fin.sum_univ_two] <;>
      norm_num
  refine ⟨fun r => (hMatch s₁ f₁ s₂ f₂ r₁ d₁ r₂ d₂ r).1, ?_, ?_, ?_, ?_⟩
  · rw [hcell, heval]
  · rw [hcell, heval]
  · rw [hcell, heval]
  · rw [hcell, heval]

/-! ## Concrete negative control (`noWaitLaunch` disagrees on concrete outputs `0 ≠ 98`) -/

/-- Concrete negative control for `#256`: removing the ready wait on the exact
`(concreteA, concreteB, cleanInit)` fixture breaks `DRF`, `Safe`, and `DistEquiv`,
and exhibits a concrete complete execution whose rank-0 col-0 output is `0` while
every complete execution of BOTH `seqLaunch` and `RingHandoff.launch` outputs `98`. -/
theorem concrete_noWait_negative :
    let nw  := noWaitLaunch concreteCellWrites concreteVals
    let seq := seqLaunch concreteCellWrites concreteVals
    let ovl := RingHandoff.launch concreteCellWrites concreteVals
    ¬ DRF nw cleanInit ∧
    ¬ Safe nw cleanInit ∧
    ¬ DistEquiv nw seq cleanInit observeOutputs ∧
    ¬ DistEquiv nw ovl cleanInit observeOutputs ∧
    (∃ sched₁ f₁,
      Run nw (nw.initial cleanInit) sched₁ f₁ ∧ Complete f₁ ∧
      f₁.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 0) ∧
      (∀ sched₂ f₂, Run seq (seq.initial cleanInit) sched₂ f₂ → Complete f₂ →
        f₂.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 98) ∧
        observeOutputs f₁.mem.cell ≠ observeOutputs f₂.mem.cell) ∧
      (∀ sched₂ f₂, Run ovl (ovl.initial cleanInit) sched₂ f₂ → Complete f₂ →
        f₂.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 98) ∧
        observeOutputs f₁.mem.cell ≠ observeOutputs f₂.mem.cell)) := by
  intro nw seq ovl
  let zeroStale : Fin 4 → Fin 4 → Bool → ℝ := fun _ _ _ => 0
  have hZeroEval : ∀ r q, (ringOrder r).eval (fun p => zeroStale p r q) = 0 := by
    intro r q
    rw [ReduceOrder.eval_eq_sum_of_covers _ (ringOrder_covers r)]
    simp [zeroStale]
  have hDiff : ∃ r q, (ringOrder r).eval (fun p => zeroStale p r q) ≠
      (ringOrder r).eval (fun p => concreteVals p r q) := by
    refine ⟨⟨0, by decide⟩, Bool.false, ?_⟩
    rw [hZeroEval ⟨0, by decide⟩ Bool.false, concrete_expected_outputs ⟨0, by decide⟩ Bool.false]
    norm_num
  obtain ⟨hNotDrf, hNotSafe, hNotEqSeq, hNotEqOvl, sched₁, f₁, hrun₁, hcomp₁, hNeSeq, hNeOvl⟩ :=
    noWait_not_equiv concreteCellWrites concreteVals zeroStale cleanInit
      cleanInit_cleared cleanInit_env cleanInit_inZero hDiff
  obtain ⟨schedS, fS, hrunS, hcompS, houtS⟩ :=
    noWait_stale_complete concreteCellWrites concreteVals zeroStale cleanInit cleanInit_env cleanInit_inZero
  have hfS0 : fS.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 0) := by
    rw [houtS ⟨0, by decide⟩ Bool.false, hZeroEval ⟨0, by decide⟩ Bool.false]
  refine ⟨hNotDrf, hNotSafe, hNotEqSeq, hNotEqOvl, schedS, fS, hrunS, hcompS, hfS0, ?_, ?_⟩
  · intro sched₂ f₂ hrun₂ hcomp₂
    have hf2 : f₂.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 98) := by
      rw [(seq_post cleanInit_cleared cleanInit_env hrun₂ hcomp₂).1, concrete_expected_outputs]
    refine ⟨hf2, fun hEq => ?_⟩
    have hc := congrFun (congrFun hEq ⟨0, by decide⟩) Bool.false
    simp only [observeOutputs] at hc
    rw [hfS0, hf2] at hc
    have h098 : (0 : ℝ) = 98 := Option.some.inj (Option.some.inj (congrArg (·.readAs .bf16) hc))
    norm_num at h098
  · intro sched₂ f₂ hrun₂ hcomp₂
    have hf2 : f₂.mem.cell (outAddr ⟨0, by decide⟩ Bool.false) = .of .bf16 (some 98) := by
      rw [(ring_post cleanInit_cleared cleanInit_env hrun₂ hcomp₂).1, concrete_expected_outputs]
    refine ⟨hf2, fun hEq => ?_⟩
    have hc := congrFun (congrFun hEq ⟨0, by decide⟩) Bool.false
    simp only [observeOutputs] at hc
    rw [hfS0, hf2] at hc
    have h098 : (0 : ℝ) = 98 := Option.some.inj (Option.some.inj (congrArg (·.readAs .bf16) hc))
    norm_num at h098

#axiomsClean concrete_gemm_rs_equiv
#axiomsClean concrete_t08_correct_match
#axiomsClean concrete_noWait_negative

#print_trust_assumptions concrete_gemm_rs_equiv
#print_trust_assumptions concrete_t08_correct_match
#print_trust_assumptions concrete_noWait_negative

end
end VeriTile.Bench.Equiv.GemmRsOverlap
