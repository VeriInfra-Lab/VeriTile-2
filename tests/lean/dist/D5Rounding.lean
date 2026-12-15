import bench.dist.moe.moe_reduce_ar.Proofs.Rounding
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 `moe_reduce_ar` Two-Stage Rounding Proofs (`#1517`, Part 7)

Exercises only public exports (zero `open private`) of `Proofs/Rounding.lean`,
`UnifiedCompiled.lean`, and `ScaledRawTransfer.lean`:

1. **Concrete positive witnesses on both signed D5 launches** (all inputs, FP32 local partial
   sums, narrowed BF16 local sums, and BF16 cross-rank partial sums exact in software IEEE-754
   nearest-even `VeriTile.Triton.FP`):
   - `d5_rounding_unified_positive` & `d5_rounding_unified_positive_exists`: universal and
     non-vacuous live completed runs on `unifiedLaunch persistent` (both `persistent = false`
     and `persistent = true`, and both sequential `[0, 1]` and reversed `[1, 0]` rank orders),
     bridging both `symm_reduce_buffer` (`4, 7, 5, 12`) and `symm_output_buffer` (`9, 19`).
   - `d5_rounding_scaledSource_positive_mc2x2` & `d5_rounding_scaledSource_positive_exists`:
     universal and non-vacuous live completed runs on raw `agentProgram` launch
     `scaledSourceLaunch 2 (by decide) Bool.true` (`P = 2, N_CHUNKS = 2`, all 4 columns across
     both chunks: outputs `15, 26, 37, 48`).

2. **Concrete instantiations of all three live negative examples on both signed launches**
   (all cell literals strictly BF16-representable):
   - `d5_rounding_neg_narrow_live`: narrowing-on-store rounding (`D5:617`, `128 + 129 = 257`
     exact in FP32, rounded `257 → 256` on store to `symm_reduce_buffer`).
   - `d5_rounding_neg_fp32_live`: local FP32 accumulation rounding (`D5:615`, `16777216 + 1`
     rounds to `16777216` in FP32 while narrowing `16777216` to BF16 is exact).
   - `d5_rounding_neg_crossRank_live`: cross-rank BF16 accumulation rounding (`D5:644`,
     per-rank narrowed sums `128` and `129` are both BF16-exact and agree with the live
     launches' `symm_reduce_buffer`, yet cross-rank BF16 sum `128 + 129 = 257` rounds to `256`).

All public theorems are `#axiomsClean` and pinned to `#print_trust_assumptions: none`. -/

namespace VeriTile.Tests.Dist.D5Rounding

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceAR
open VeriTile.Bench.MoeReduceAR.Rounding
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ### Shared initial-state constructors (strictly BF16-representable sentinels) -/

/-- Valid `UnifiedValidInit` initial state for `unifiedLaunch`. -/
noncomputable def mkUniInit : DistState :=
  { (DistState.single default) with
    numRanks := 2
    context := fun a =>
      match a with
      | .cta ⟨r, _⟩ =>
          ⟨RepairedSourceConsumer.initRegs r,
           fun _ _ => 0, fun ax => if ax = 0 then 2 else 1⟩
      | .thread ⟨_, _⟩ 0 0 => ⟨UnifiedCompiled.prodInitRegs, fun _ _ => 0, fun _ => 1⟩
      | _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
    cell := fun q =>
      if q = UnifiedCompiled.cntCell 0 ∨ q = UnifiedCompiled.cntCell 1 then .of .nat 0
      else if q = RepairedSourceConsumer.gemmDoneCell 0 ∨
              q = RepairedSourceConsumer.gemmDoneCell 1 then .of .nat 0
      else if q = RepairedSourceConsumer.topkDoneCell 0 ∨
              q = RepairedSourceConsumer.topkDoneCell 1 then .of .nat 0
      else if q = RepairedSourceConsumer.reduceCell 0 1 then .of .bf16 (some 99)
      else if q = RepairedSourceConsumer.outCell 1 1 then .of .bf16 (some 77)
      else .of .nat 0 }

theorem mkUniInit_valid : UnifiedCompiled.UnifiedValidInit mkUniInit := by
  refine ⟨rfl,
    fun r p => by fin_cases r <;> fin_cases p <;> rfl,
    fun r k => by fin_cases r <;> fin_cases k <;> rfl,
    fun r => by fin_cases r <;> simp [mkUniInit, UnifiedCompiled.cntCell],
    fun r => by fin_cases r <;> simp [mkUniInit, UnifiedCompiled.cntCell,
      RepairedSourceConsumer.gemmDoneCell],
    fun r => by fin_cases r <;> simp [mkUniInit, UnifiedCompiled.cntCell,
      RepairedSourceConsumer.gemmDoneCell, RepairedSourceConsumer.topkDoneCell]⟩

/-- Generic `ScaledValidInit` constructor for `scaledSourceLaunch` (`P = 2, N_CHUNKS = 2`). -/
noncomputable def mkScaledInit2x2 (inp : ScaledConsumer.Inputs 2 Bool.true) : DistState :=
  { (DistState.single default) with
    numRanks := 2
    context := fun a =>
      match a with
      | .cta ⟨r, _⟩ =>
          ⟨ScaledConsumer.scaledInitRegs 2 Bool.true r,
           fun _ _ => 0, fun ax => if ax = 0 then 2 else 1⟩
      | _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩
    cell := fun q =>
      match q with
      | ⟨.global _, ⟨"gemm_done_flag_ptr"⟩, _⟩ => .of .nat 1
      | ⟨.global _, ⟨"topk_done_ptr"⟩, _⟩ => .of .nat 0
      | ⟨.global r, ⟨"grouped_gemm_out_ptr"⟩, off⟩ =>
        if hr : r < 2 then
          if htc : off < 2 * ScaledConsumer.totalCols 2 Bool.true then
            let k : Fin 2 := ⟨off / 4, by
              have hN : ScaledConsumer.totalCols 2 Bool.true = 4 := rfl
              omega⟩
            let c : Fin 4 := ⟨off % 4, by omega⟩
            .of .bf16 (some (inp ⟨r, hr⟩ k c))
          else .of .nat 0
        else .of .nat 0
      | _ => .of .nat 0 }

theorem mkScaledInit2x2_valid (inp : ScaledConsumer.Inputs 2 Bool.true) :
    ScaledConsumer.ScaledValidInit 2 Bool.true inp (mkScaledInit2x2 inp) := by
  refine ⟨rfl,
    fun r p => rfl,
    fun r ch => rfl,
    fun r ch => rfl,
    fun r k c => ?_⟩
  have hlt : k.val * ScaledConsumer.totalCols 2 Bool.true + c.val <
      2 * ScaledConsumer.totalCols 2 Bool.true := by
    have hk : k.val < 2 := k.isLt
    have hc : c.val < 4 := c.isLt
    change k.val * 4 + c.val < 2 * 4
    omega
  simp only [mkScaledInit2x2, ScaledConsumer.gemmCell, r.isLt, hlt, ↓reduceDIte]
  have hkEq : (⟨(k.val * ScaledConsumer.totalCols 2 Bool.true + c.val) / 4, by
      have hk : k.val < 2 := k.isLt; have hc : c.val < 4 := c.isLt
      change (k.val * 4 + c.val) / 4 < 2; omega⟩ : Fin 2) = k := by
    apply Fin.ext; dsimp only; have hc : c.val < 4 := c.isLt
    change (k.val * 4 + c.val) / 4 = k.val; omega
  have hcEq : (⟨(k.val * ScaledConsumer.totalCols 2 Bool.true + c.val) % 4, by omega⟩ : Fin 4) = c := by
    apply Fin.ext; dsimp only; have hc : c.val < 4 := c.isLt
    change (k.val * 4 + c.val) % 4 = c.val; omega
  rw [hkEq, hcEq]

/-! ### Part 1: Concrete positive witnesses on `unifiedLaunch` and `scaledSourceLaunch` -/

/-- BF16-exact and FP32-exact asymmetric 2×2×2 fixture:
local sums `(4, 7)` on rank 0, `(5, 12)` on rank 1; allreduce outputs `(9, 19)`. -/
def posUniRats : Fin 2 → Fin 2 → Fin 2 → Rat :=
  ![ ![ ![1, 2], ![3, 5] ],
     ![ ![7, 11], ![-2, 1] ] ]

noncomputable def posUniInputs : RepairedSourceConsumer.Inputs :=
  fun r k c => (posUniRats r k c : ℝ)

def posUniWords (c : Fin 2) (r k : Fin 2) : FP.Value .bf16 :=
  FP.round .bf16 .ieeeValue (posUniRats r k c) Bool.false

/-- Universal two-stage FP32 → BF16 → BF16 exactness on every completed run of signed
`unifiedLaunch persistent` (both `persistent = false` and `true`, and both sequential
`[0, 1]` and reversed `[1, 0]` rank orders). -/
theorem d5_rounding_unified_positive (persistent revOrder : Bool)
    {sched : Schedule} {final : Config UnifiedCompiled.UnifiedPC}
    (hrun : Run (UnifiedCompiled.unifiedLaunch persistent posUniInputs putCellWrites)
      ((UnifiedCompiled.unifiedLaunch persistent posUniInputs putCellWrites).initial mkUniInit)
      sched final)
    (hcomp : Complete final)
    (dst c : Fin 2) :
    let ord : ReduceOrder (Fin 2) :=
      ReduceOrder.ofList (if revOrder then [1, 0] else List.finRange 2)
    (∀ r : Fin 2, ∃ y : Rat,
      (localReduceNarrowBF16 (List.finRange 2) (posUniWords c r)).toRat? = some y ∧
      final.mem.cell (RepairedSourceConsumer.reduceCell r.val c.val) =
        .of .bf16 (some (y : ℝ))) ∧
    ∃ z : Rat,
      (d5TwoStageFP ord (List.finRange 2) (posUniWords c)).toRat? = some z ∧
      final.mem.cell (RepairedSourceConsumer.outCell dst.val c.val) =
        .of .bf16 (some (z : ℝ)) := by
  intro ord
  refine d5_unified_twoStageFP_exact persistent posUniRats putCellWrites mkUniInit_valid
    hrun hcomp dst c ord ?_ (posUniWords c) ?_ ?_ ?_ ?_
  · cases revOrder <;> decide
  · intro r k; fin_cases r <;> fin_cases k <;> fin_cases c <;> decide +kernel
  · intro r
    simp only [List.finRange, List.ofFn, Fin.foldr]
    refine ⟨fun b => ?_, fun b => ?_, trivial⟩
    · fin_cases r <;> fin_cases c <;> cases b <;> decide +kernel
    · fin_cases r <;> fin_cases c <;> cases b <;> decide +kernel
  · intro r b
    simp only [Fin.sum_univ_two]
    fin_cases r <;> fin_cases c <;> cases b <;> decide +kernel
  · rw [exactOrderBF16_ofList_iff]
    cases revOrder <;> simp only [↓reduceIte, Bool.false_eq_true, List.finRange, List.ofFn,
      Fin.foldr, Fin.sum_univ_two]
    · refine ⟨fun b => ?_, fun b => ?_, trivial⟩
      · fin_cases c <;> cases b <;> decide +kernel
      · fin_cases c <;> cases b <;> decide +kernel
    · refine ⟨fun b => ?_, fun b => ?_, trivial⟩
      · fin_cases c <;> cases b <;> decide +kernel
      · fin_cases c <;> cases b <;> decide +kernel

/-- Non-vacuity witness for `d5_rounding_unified_positive`: a live completed race-free run of
`unifiedLaunch persistent` exists and achieves exact two-stage FP32 → BF16 → BF16 values
(`9` at col 0, `19` at col 1). -/
theorem d5_rounding_unified_positive_exists (persistent : Bool) :
    ∃ sched final,
      Run (UnifiedCompiled.unifiedLaunch persistent posUniInputs putCellWrites)
        ((UnifiedCompiled.unifiedLaunch persistent posUniInputs putCellWrites).initial mkUniInit)
        sched final ∧
      Complete final ∧
      ¬ DataRace (UnifiedCompiled.unifiedLaunch persistent posUniInputs putCellWrites) final.history ∧
      (∀ dst : Fin 2,
        (d5TwoStageFPSeq (posUniWords 0)).toRat? = some 9 ∧
        final.mem.cell (RepairedSourceConsumer.outCell dst.val 0) =
          .of .bf16 (some (9 : ℝ)) ∧
        (d5TwoStageFPSeq (posUniWords 1)).toRat? = some 19 ∧
        final.mem.cell (RepairedSourceConsumer.outCell dst.val 1) =
          .of .bf16 (some (19 : ℝ))) := by
  obtain ⟨sched, final, hrun, hcomp, hnd⟩ :=
    UnifiedCompiled.unified_completes persistent posUniInputs putCellWrites mkUniInit_valid
  refine ⟨sched, final, hrun, hcomp, hnd, fun dst => ?_⟩
  have h0 := (d5_rounding_unified_positive persistent Bool.false hrun hcomp dst 0).2
  have h1 := (d5_rounding_unified_positive persistent Bool.false hrun hcomp dst 1).2
  obtain ⟨z0, hz0, hcell0⟩ := h0
  obtain ⟨z1, hz1, hcell1⟩ := h1
  have hz0' : (d5TwoStageFPSeq (posUniWords 0)).toRat? = some 9 := by decide +kernel
  have hz1' : (d5TwoStageFPSeq (posUniWords 1)).toRat? = some 19 := by decide +kernel
  simp only [Bool.false_eq_true, ↓reduceIte, ← d5TwoStageFPSeq_eq] at hz0 hz1
  have ez0 : z0 = 9 := Option.some.inj (hz0.symm.trans hz0')
  have ez1 : z1 = 19 := Option.some.inj (hz1.symm.trans hz1')
  subst ez0; subst ez1
  exact ⟨hz0', by simpa using hcell0, hz1', by simpa using hcell1⟩

/-- BF16-exact and FP32-exact 4-column (`P = 2, N_CHUNKS = 2`) asymmetric fixture:
local sums `(6, 8, 10, 12)` on rank 0, `(9, 18, 27, 36)` on rank 1;
allreduce outputs `(15, 26, 37, 48)` across chunks 0 and 1. -/
def posScaledRats (r k : Fin 2) (c : Fin 4) : Rat :=
  match r.val, k.val, c.val with
  | 0, 0, n => (n + 1 : Nat)
  | 0, 1, n => (n + 5 : Nat)
  | 1, 0, n => (10 * (n + 1) : Nat)
  | _, _, n => -((n + 1 : Nat) : Rat)

noncomputable def posScaledInputs : ScaledConsumer.Inputs 2 Bool.true :=
  fun r k c => (posScaledRats r k c : ℝ)

noncomputable def posScaledInit : DistState := mkScaledInit2x2 posScaledInputs

def posScaledWords (c : Fin 4) (r k : Fin 2) : FP.Value .bf16 :=
  FP.round .bf16 .ieeeValue (posScaledRats r k c) Bool.false

/-- Universal two-stage FP32 → BF16 → BF16 exactness across BOTH chunks (`c : Fin 4`) on every
completed run of signed raw `scaledSourceLaunch 2 (by decide) Bool.true`. -/
theorem d5_rounding_scaledSource_positive_mc2x2
    {sched : Schedule} {final : Config VeriTile.Dist.Frontend.TritonDist.Cursor}
    (hrun : Run (ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites)
      ((ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites).initial posScaledInit)
      sched final)
    (hcomp : Complete final)
    (dst : Fin 2) (c : Fin 4) :
    (∀ r : Fin 2, ∃ y : Rat,
      (localReduceNarrowBF16 (List.finRange 2) (posScaledWords c r)).toRat? = some y ∧
      final.mem.cell (ScaledConsumer.reduceCell r.val c.val) = .of .bf16 (some (y : ℝ))) ∧
    ∃ z : Rat,
      (d5TwoStageFPSeq (posScaledWords c)).toRat? = some z ∧
      final.mem.cell (ScaledConsumer.outCell dst.val c.val) = .of .bf16 (some (z : ℝ)) := by
  have h := d5_scaledSource_twoStageFP_exact 2 (by decide) Bool.true posScaledRats putCellWrites
    (fun _ _ _ => rfl) (mkScaledInit2x2_valid posScaledInputs) hrun hcomp dst c
    (ReduceOrder.ofList (List.finRange 2)) (by decide) (posScaledWords c)
    (by intro r k; fin_cases r <;> fin_cases k <;> fin_cases c <;> decide +kernel)
    (by
      intro r
      simp only [List.finRange, List.ofFn, Fin.foldr]
      refine ⟨fun b => ?_, fun b => ?_, trivial⟩
      · fin_cases r <;> fin_cases c <;> cases b <;> decide +kernel
      · fin_cases r <;> fin_cases c <;> cases b <;> decide +kernel)
    (by
      intro r b
      simp only [Fin.sum_univ_two]
      fin_cases r <;> fin_cases c <;> cases b <;> decide +kernel)
    (by
      rw [exactOrderBF16_ofList_iff]
      simp only [List.finRange, List.ofFn, Fin.foldr, Fin.sum_univ_two]
      refine ⟨fun b => ?_, fun b => ?_, trivial⟩
      · fin_cases c <;> cases b <;> decide +kernel
      · fin_cases c <;> cases b <;> decide +kernel)
  simpa [d5TwoStageFPSeq_eq] using h

/-- Non-vacuity witness for `d5_rounding_scaledSource_positive_mc2x2`: a live completed
race-free run of raw `scaledSourceLaunch 2` exists and achieves exact two-stage values
`(15, 26, 37, 48)` across chunks 0 and 1. -/
theorem d5_rounding_scaledSource_positive_exists :
    ∃ sched final,
      Run (ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites)
        ((ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites).initial posScaledInit)
        sched final ∧
      Complete final ∧
      ¬ DataRace (ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites) final.history ∧
      (∀ dst : Fin 2,
        (d5TwoStageFPSeq (posScaledWords ⟨0, by decide⟩)).toRat? = some 15 ∧
        final.mem.cell (ScaledConsumer.outCell dst.val 0) = .of .bf16 (some (15 : ℝ)) ∧
        (d5TwoStageFPSeq (posScaledWords ⟨1, by decide⟩)).toRat? = some 26 ∧
        final.mem.cell (ScaledConsumer.outCell dst.val 1) = .of .bf16 (some (26 : ℝ)) ∧
        (d5TwoStageFPSeq (posScaledWords ⟨2, by decide⟩)).toRat? = some 37 ∧
        final.mem.cell (ScaledConsumer.outCell dst.val 2) = .of .bf16 (some (37 : ℝ)) ∧
        (d5TwoStageFPSeq (posScaledWords ⟨3, by decide⟩)).toRat? = some 48 ∧
        final.mem.cell (ScaledConsumer.outCell dst.val 3) = .of .bf16 (some (48 : ℝ))) := by
  obtain ⟨sched, final, hrun, hcomp, hnd⟩ :=
    ScaledRawTransfer.scaledSource_completes 2 (by decide) Bool.true putCellWrites (fun _ _ _ => rfl)
      (mkScaledInit2x2_valid posScaledInputs)
  refine ⟨sched, final, hrun, hcomp, hnd, fun dst => ?_⟩
  obtain ⟨z0, hz0, hc0⟩ := (d5_rounding_scaledSource_positive_mc2x2 hrun hcomp dst ⟨0, by decide⟩).2
  obtain ⟨z1, hz1, hc1⟩ := (d5_rounding_scaledSource_positive_mc2x2 hrun hcomp dst ⟨1, by decide⟩).2
  obtain ⟨z2, hz2, hc2⟩ := (d5_rounding_scaledSource_positive_mc2x2 hrun hcomp dst ⟨2, by decide⟩).2
  obtain ⟨z3, hz3, hc3⟩ := (d5_rounding_scaledSource_positive_mc2x2 hrun hcomp dst ⟨3, by decide⟩).2
  have e0 : (d5TwoStageFPSeq (posScaledWords ⟨0, by decide⟩)).toRat? = some 15 := by decide +kernel
  have e1 : (d5TwoStageFPSeq (posScaledWords ⟨1, by decide⟩)).toRat? = some 26 := by decide +kernel
  have e2 : (d5TwoStageFPSeq (posScaledWords ⟨2, by decide⟩)).toRat? = some 37 := by decide +kernel
  have e3 : (d5TwoStageFPSeq (posScaledWords ⟨3, by decide⟩)).toRat? = some 48 := by decide +kernel
  have eq0 : z0 = 15 := Option.some.inj (hz0.symm.trans e0)
  have eq1 : z1 = 26 := Option.some.inj (hz1.symm.trans e1)
  have eq2 : z2 = 37 := Option.some.inj (hz2.symm.trans e2)
  have eq3 : z3 = 48 := Option.some.inj (hz3.symm.trans e3)
  subst eq0; subst eq1; subst eq2; subst eq3
  exact ⟨e0, by simpa using hc0, e1, by simpa using hc1, e2, by simpa using hc2, e3, by simpa using hc3⟩

/-! ### Part 2: Concrete live instantiations of all 3 negative rounding controls -/

noncomputable def negNarrowUniInputs : RepairedSourceConsumer.Inputs :=
  fun r k _ => (negNarrowRats r k : ℝ)

noncomputable def negNarrowScaledInputs : ScaledConsumer.Inputs 2 Bool.true :=
  fun r k _ => (negNarrowRats r k : ℝ)

/-- **Live Negative Control 1 (narrowing-on-store `D5:617`, `128 + 129 = 257 → 256`):**
instantiates stage isolation (`neg_narrow_stage_diverges`) and live completed race-free runs
on BOTH signed launches (`unifiedLaunch persistent` and raw `scaledSourceLaunch 2`). -/
theorem d5_rounding_neg_narrow_live (persistent : Bool) :
    ((localReduceF32 (List.finRange 2) (negNarrowWords 0)).toRat? = some 257 ∧
     (localReduceNarrowBF16 (List.finRange 2) (negNarrowWords 0)).toRat? = some 256 ∧
     ¬ BF16Representable 257 ∧
     (d5TwoStageFPSeq negNarrowWords).toRat? = some 256) ∧
    (∃ sched final,
      Run (UnifiedCompiled.unifiedLaunch persistent negNarrowUniInputs putCellWrites)
        ((UnifiedCompiled.unifiedLaunch persistent negNarrowUniInputs putCellWrites).initial mkUniInit)
        sched final ∧
      Complete final ∧
      ¬ DataRace (UnifiedCompiled.unifiedLaunch persistent negNarrowUniInputs putCellWrites) final.history ∧
      final.mem.cell (RepairedSourceConsumer.reduceCell 0 0) ≠ .of .bf16 (some (256 : ℝ)) ∧
      ∀ dst : Fin 2,
        final.mem.cell (RepairedSourceConsumer.outCell dst.val 0) ≠ .of .bf16 (some (256 : ℝ))) ∧
    (∃ sched final,
      Run (ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites)
        ((ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites).initial
          (mkScaledInit2x2 negNarrowScaledInputs)) sched final ∧
      Complete final ∧
      ¬ DataRace (ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites) final.history ∧
      final.mem.cell (ScaledConsumer.reduceCell 0 0) ≠ .of .bf16 (some (256 : ℝ)) ∧
      ∀ dst : Fin 2,
        final.mem.cell (ScaledConsumer.outCell dst.val 0) ≠ .of .bf16 (some (256 : ℝ))) := by
  have hArith := neg_narrow_stage_diverges 0
  obtain ⟨sU, fU, rU, cU, ndU, _, redU, outU⟩ :=
    neg_narrow_live_unified persistent negNarrowUniInputs (fun _ _ => rfl) putCellWrites mkUniInit_valid
  obtain ⟨sS, fS, rS, cS, ndS, _, redS, outS⟩ :=
    neg_narrow_live_scaledSource 2 (by decide) Bool.true negNarrowScaledInputs (by decide)
      (fun _ _ => rfl) putCellWrites (fun _ _ _ => rfl) (mkScaledInit2x2_valid negNarrowScaledInputs)
  exact ⟨⟨hArith.2.1, hArith.2.2.1, hArith.2.2.2.1, hArith.2.2.2.2.1⟩,
    ⟨sU, fU, rU, cU, ndU, redU, outU⟩,
    ⟨sS, fS, rS, cS, ndS, redS, outS⟩⟩

noncomputable def negFP32UniInputs : RepairedSourceConsumer.Inputs :=
  fun r k _ => (negFP32Rats r k : ℝ)

noncomputable def negFP32ScaledInputs : ScaledConsumer.Inputs 2 Bool.true :=
  fun r k _ => (negFP32Rats r k : ℝ)

/-- **Live Negative Control 2 (local FP32 accumulation `D5:615`, `2^24 + 1 → 2^24`):**
instantiates stage isolation (`neg_fp32_stage_diverges`) and live completed race-free runs
on BOTH signed launches (`unifiedLaunch persistent` and raw `scaledSourceLaunch 2`). -/
theorem d5_rounding_neg_fp32_live (persistent : Bool) :
    ((localReduceF32 (List.finRange 2) (negFP32Words 0)).toRat? = some 16777216 ∧
     ¬ FP32Representable (16777216 + 1) ∧
     BF16Representable 16777216 ∧
     (d5TwoStageFPSeq negFP32Words).toRat? = some 16777216) ∧
    (∃ sched final,
      Run (UnifiedCompiled.unifiedLaunch persistent negFP32UniInputs putCellWrites)
        ((UnifiedCompiled.unifiedLaunch persistent negFP32UniInputs putCellWrites).initial mkUniInit)
        sched final ∧
      Complete final ∧
      ¬ DataRace (UnifiedCompiled.unifiedLaunch persistent negFP32UniInputs putCellWrites) final.history ∧
      final.mem.cell (RepairedSourceConsumer.reduceCell 0 0) ≠ .of .bf16 (some (16777216 : ℝ)) ∧
      ∀ dst : Fin 2,
        final.mem.cell (RepairedSourceConsumer.outCell dst.val 0) ≠
          .of .bf16 (some (16777216 : ℝ))) ∧
    (∃ sched final,
      Run (ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites)
        ((ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites).initial
          (mkScaledInit2x2 negFP32ScaledInputs)) sched final ∧
      Complete final ∧
      ¬ DataRace (ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites) final.history ∧
      final.mem.cell (ScaledConsumer.reduceCell 0 0) ≠ .of .bf16 (some (16777216 : ℝ)) ∧
      ∀ dst : Fin 2,
        final.mem.cell (ScaledConsumer.outCell dst.val 0) ≠ .of .bf16 (some (16777216 : ℝ))) := by
  have hArith := neg_fp32_stage_diverges 0
  obtain ⟨sU, fU, rU, cU, ndU, _, redU, outU⟩ :=
    neg_fp32_live_unified persistent negFP32UniInputs (fun _ _ => rfl) putCellWrites mkUniInit_valid
  obtain ⟨sS, fS, rS, cS, ndS, _, redS, outS⟩ :=
    neg_fp32_live_scaledSource 2 (by decide) Bool.true negFP32ScaledInputs (by decide)
      (fun _ _ => rfl) putCellWrites (fun _ _ _ => rfl) (mkScaledInit2x2_valid negFP32ScaledInputs)
  exact ⟨⟨hArith.2.1, hArith.2.2.1, hArith.2.2.2.1, hArith.2.2.2.2.2.1⟩,
    ⟨sU, fU, rU, cU, ndU, redU, outU⟩,
    ⟨sS, fS, rS, cS, ndS, redS, outS⟩⟩

noncomputable def negCrossRankUniInputs : RepairedSourceConsumer.Inputs :=
  fun r k _ => (negCrossRankRats r k : ℝ)

noncomputable def negCrossRankScaledInputs : ScaledConsumer.Inputs 2 Bool.true :=
  fun r k _ => (negCrossRankRats r k : ℝ)

/-- **Live Negative Control 3 (cross-rank BF16 accumulation `D5:644`, `128 + 129 = 257 → 256`):**
instantiates stage isolation (`neg_crossRank_stage_diverges`) and live completed race-free runs
on BOTH signed launches (`unifiedLaunch persistent` and raw `scaledSourceLaunch 2`) where BOTH
per-rank `symm_reduce_buffer` cells (`128` and `129`) agree exactly while `symm_output_buffer`
diverges from `256`. -/
theorem d5_rounding_neg_crossRank_live (persistent : Bool) :
    ((localReduceNarrowBF16 (List.finRange 2) (negCrossRankWords 0)).toRat? = some 128 ∧
     (localReduceNarrowBF16 (List.finRange 2) (negCrossRankWords 1)).toRat? = some 129 ∧
     ¬ BF16Representable (128 + 129) ∧
     (d5TwoStageFPSeq negCrossRankWords).toRat? = some 256) ∧
    (∃ sched final,
      Run (UnifiedCompiled.unifiedLaunch persistent negCrossRankUniInputs putCellWrites)
        ((UnifiedCompiled.unifiedLaunch persistent negCrossRankUniInputs putCellWrites).initial mkUniInit)
        sched final ∧
      Complete final ∧
      ¬ DataRace (UnifiedCompiled.unifiedLaunch persistent negCrossRankUniInputs putCellWrites) final.history ∧
      final.mem.cell (RepairedSourceConsumer.reduceCell 0 0) = .of .bf16 (some (128 : ℝ)) ∧
      final.mem.cell (RepairedSourceConsumer.reduceCell 1 0) = .of .bf16 (some (129 : ℝ)) ∧
      ∀ dst : Fin 2,
        final.mem.cell (RepairedSourceConsumer.outCell dst.val 0) ≠ .of .bf16 (some (256 : ℝ))) ∧
    (∃ sched final,
      Run (ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites)
        ((ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites).initial
          (mkScaledInit2x2 negCrossRankScaledInputs)) sched final ∧
      Complete final ∧
      ¬ DataRace (ScaledRawTransfer.scaledSourceLaunch 2 (by decide) Bool.true putCellWrites) final.history ∧
      final.mem.cell (ScaledConsumer.reduceCell 0 0) = .of .bf16 (some (128 : ℝ)) ∧
      final.mem.cell (ScaledConsumer.reduceCell 1 0) = .of .bf16 (some (129 : ℝ)) ∧
      ∀ dst : Fin 2,
        final.mem.cell (ScaledConsumer.outCell dst.val 0) ≠ .of .bf16 (some (256 : ℝ))) := by
  have hArith := neg_crossRank_stage_diverges 0
  obtain ⟨sU, fU, rU, cU, ndU, red0U, red1U, _, outU⟩ :=
    neg_crossRank_live_unified persistent negCrossRankUniInputs (fun _ _ => rfl)
      putCellWrites mkUniInit_valid
  obtain ⟨sS, fS, rS, cS, ndS, red0S, red1S, _, outS⟩ :=
    neg_crossRank_live_scaledSource 2 (by decide) Bool.true negCrossRankScaledInputs (by decide)
      (fun _ _ => rfl) putCellWrites (fun _ _ _ => rfl) (mkScaledInit2x2_valid negCrossRankScaledInputs)
  exact ⟨⟨hArith.2.1, hArith.2.2.1, hArith.2.2.2.2.2.1, hArith.2.2.2.2.2.2.1⟩,
    ⟨sU, fU, rU, cU, ndU, red0U, red1U, outU⟩,
    ⟨sS, fS, rS, cS, ndS, red0S, red1S, outS⟩⟩

/-! ### Part 3: Axiom and trust-assumption pinning on every public theorem -/

#axiomsClean mkUniInit_valid
#axiomsClean mkScaledInit2x2_valid
#axiomsClean d5_rounding_unified_positive
#axiomsClean d5_rounding_unified_positive_exists
#axiomsClean d5_rounding_scaledSource_positive_mc2x2
#axiomsClean d5_rounding_scaledSource_positive_exists
#axiomsClean d5_rounding_neg_narrow_live
#axiomsClean d5_rounding_neg_fp32_live
#axiomsClean d5_rounding_neg_crossRank_live

/--
info: Trust assumptions used by mkUniInit_valid:
  none
-/
#guard_msgs in
#print_trust_assumptions mkUniInit_valid

/--
info: Trust assumptions used by mkScaledInit2x2_valid:
  none
-/
#guard_msgs in
#print_trust_assumptions mkScaledInit2x2_valid

/--
info: Trust assumptions used by d5_rounding_unified_positive:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_rounding_unified_positive

/--
info: Trust assumptions used by d5_rounding_unified_positive_exists:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_rounding_unified_positive_exists

/--
info: Trust assumptions used by d5_rounding_scaledSource_positive_mc2x2:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_rounding_scaledSource_positive_mc2x2

/--
info: Trust assumptions used by d5_rounding_scaledSource_positive_exists:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_rounding_scaledSource_positive_exists

/--
info: Trust assumptions used by d5_rounding_neg_narrow_live:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_rounding_neg_narrow_live

/--
info: Trust assumptions used by d5_rounding_neg_fp32_live:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_rounding_neg_fp32_live

/--
info: Trust assumptions used by d5_rounding_neg_crossRank_live:
  none
-/
#guard_msgs in
#print_trust_assumptions d5_rounding_neg_crossRank_live

end VeriTile.Tests.Dist.D5Rounding
