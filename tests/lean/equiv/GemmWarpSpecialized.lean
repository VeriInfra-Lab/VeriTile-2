import bench.equiv.gemm_warp_specialized.Concrete
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client: V3.5 TileLang Sequential GEMM ≡ Warp-Specialized GEMM (`#253`)

Zero-`open private` public client instantiating and auditing:
1. Front-end admission of both census root 8 (`example_gemm.py`) and census root 9
   (`example_warp_specialize_gemm_barrierpipe_stage2.py`), plus signed S2 (`A19`)
   event correspondence for all 6 `SyncOp`s of `root9Program.syncSteps`.
2. Headline parametric all-schedules equivalence (`gemm_warp_specialized_equiv`):
   for **all `num_stages ≥ 1`**, **all `numK`**, arbitrary `(numM, numN, BM, BN, BK)`,
   and **every schedule**, with **zero C3 dependence** and **zero `CountingEdge`s**:
   `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `DistEquiv`
   on `observeC` and every frame-respecting observer, and exact cell-for-cell agreement
   with `matmulSpec A B`.
3. Genuine producer-ahead warp-specialization overlap contrast (`ws_allows_producer_ahead`).
4. Candidate upstream parity finding `(ko // num_stages) % num_stages` (latent defect for `num_stages ≠ 2`;
   pinned `num_stages = 2` is correct):
   - Coincides with `% 2` at `num_stages = 2` (masking the latent defect);
   - Exact signed S2 (`A19`) iff characterization: accepted for all `ko` **iff** `num_stages = 2`;
   - `#1298 Q1 (b)` protocol trichotomy (`lowBit` odd rejected, `lowBit` even safe, unsourced `exact` rejected for `num_stages ≠ 2`);
   - Hand-written S4 model (`upstreamOddLaunch`, class 1b) under PTX `lowBit` for **every odd `num_stages`**
     (`stages * stages < numK`, differing from `wsGemmLaunch` only at `ko = stages²`):
     concrete `DataRace`, `¬ DRF`, `¬ Safe`, complete stale-read execution, and `¬ DistEquiv`.
5. Non-vacuous concrete FP16-representable positive witnesses across `stages ∈ {1, 2, 3, 4}`
   (2×2 CTA grid, 4×4×8 GEMM, exact outputs `20, 44, 80, 176`, untouched exterior cell `42`)
   and negative witnesses (`stages = 1` outputting `4 ≠ 8`; `stages = 3` outputting `52 ≠ 55`;
   `stages = 4` S2 refusal at `ko = 8` + protocol trichotomy).

Every public theorem is audited with `#axiomsClean` and `#guard_msgs in #print_trust_assumptions`. -/

namespace VeriTile.Tests.Equiv.GemmWarpSpecialized

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.Dist.MbarrierRingS2
  (root9Program opProducerEmptyWait opProducerTmaA opProducerTmaB
   opProducerFullArrive opConsumerFullWait opConsumerEmptyArrive)
open VeriTile.Equiv
open VeriTile.Triton (MemCell)
open VeriTile.Bench.Equiv.GemmWarpSpecialized
open VeriTile.Bench.Equiv.GemmWarpSpecialized.Sequential
open VeriTile.Bench.Equiv.GemmWarpSpecialized.WarpSpecialized
open VeriTile.Bench.Equiv.GemmWarpSpecialized.Negative
open VeriTile.Bench.Equiv.GemmWarpSpecialized.Concrete

noncomputable section

/-! ## 1. Front-End Acceptance & Signed S2 Correspondence -/

theorem client_both_roots_accepted :
    root8Program.accepted = Bool.true ∧ root9Program.accepted = Bool.true :=
  both_roots_accepted

theorem client_ws_s2_correspondence (cfg : GemmConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    root9Program.syncSteps = .ok [
      (some (.integer 1), opProducerEmptyWait),
      (some (.integer 1), opProducerTmaA),
      (some (.integer 1), opProducerTmaB),
      (some (.integer 1), opProducerFullArrive),
      (some (.integer 0), opConsumerFullWait),
      (some (.integer 0), opConsumerEmptyArrive)
    ] ∧
    TileLangSync.underReading r opProducerEmptyWait (cfg.prodEmptyWaitArgs by_ bx ko) =
      some (.events [(cfg.prodEmptyWaitEmission r by_ bx ko).event]) ∧
    TileLangSync.underReading r opProducerTmaA (cfg.prodTmaAArgs by_ bx ko) =
      some (.transfer ⟨cfg.prodActor by_ bx, cfg.tmaATransfer by_ bx ko, Bool.false⟩) ∧
    (cfg.prodTmaAEmission r by_ bx ko).event = .initiate (cfg.tmaATransfer by_ bx ko) ∧
    TileLangSync.underReading r opProducerTmaB (cfg.prodTmaBArgs by_ bx ko) =
      some (.transfer ⟨cfg.prodActor by_ bx, cfg.tmaBTransfer by_ bx ko, Bool.false⟩) ∧
    (cfg.prodTmaBEmission r by_ bx ko).event = .initiate (cfg.tmaBTransfer by_ bx ko) ∧
    TileLangSync.underReading r opProducerFullArrive (cfg.prodFullArriveArgs by_ bx ko) =
      some (.events [(cfg.prodFullArriveEmission r by_ bx ko).event]) ∧
    TileLangSync.underReading r opConsumerFullWait (cfg.consFullWaitArgs by_ bx ko) =
      some (.events [(cfg.consFullWaitEmission r by_ bx ko).event]) ∧
    TileLangSync.underReading r opConsumerEmptyArrive (cfg.consEmptyArriveArgs by_ bx ko) =
      some (.events [(cfg.consEmptyArriveEmission r by_ bx ko).event]) :=
  cfg.ws_s2_events_from_underReading r by_ bx ko

/-! ## 2. Headline Parametric Equivalence & Overlap Contrast -/

theorem client_gemm_warp_specialized_equiv (cfg : GemmConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (A B : Nat → Nat → ℝ) (init : DistState)
    (hinit : cfg.ValidGemmInit A B init) :
    let ws := wsGemmLaunch cfg r
    let seq := seqGemmLaunch cfg
    (SoundLaunch ws ∧ DRF ws init ∧ Safe ws init ∧
      CanCompleteFromEveryPrefix ws init ∧ Completes ws init) ∧
    (SoundLaunch seq ∧ DRF seq init ∧ Safe seq init ∧
      CanCompleteFromEveryPrefix seq init ∧ Completes seq init) ∧
    DistEquiv ws seq init cfg.observeC ∧
    (∀ {O : Type} (observe : (Addr → MemCell) → O),
      (∀ m₁ m₂,
        (∀ (i : Fin cfg.M) (j : Fin cfg.N), m₁ (cfg.cGlobalAddr i.val j.val) = m₂ (cfg.cGlobalAddr i.val j.val)) →
        (∀ p, ¬ cfg.WrittenByGemm p → m₁ p = m₂ p) →
        observe m₁ = observe m₂) →
      DistEquiv ws seq init observe) ∧
    (∀ sched₁ f₁ sched₂ f₂,
      Run ws (ws.initial init) sched₁ f₁ → Complete f₁ →
      Run seq (seq.initial init) sched₂ f₂ → Complete f₂ →
      (∀ (i : Fin cfg.M) (j : Fin cfg.N),
        f₁.mem.cell (cfg.cGlobalAddr i.val j.val) = f₂.mem.cell (cfg.cGlobalAddr i.val j.val) ∧
        f₁.mem.cell (cfg.cGlobalAddr i.val j.val) =
          .of .fp16 (some (cfg.matmulSpec A B i.val j.val))) ∧
      (∀ p, ¬ cfg.WrittenByGemm p → f₁.mem.cell p = f₂.mem.cell p)) :=
  gemm_warp_specialized_equiv cfg r A B init hinit

theorem client_ws_allows_producer_ahead (cfg : GemmConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (A B : Nat → Nat → ℝ) (init : DistState)
    (hinit : cfg.ValidGemmInit A B init)
    (hstages : 2 ≤ cfg.stages) (hnumK : 2 ≤ cfg.numK) :
    ∃ sched final,
      Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched final ∧
      pIter cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 1 ∧
      pPastWait cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = Bool.true ∧
      cIter cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 0 ∧
      cGemmDone cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 0 :=
  ws_allows_producer_ahead cfg r A B init hinit hstages hnumK

/-! ## 3. Upstream Parity Defect `(ko // num_stages) % num_stages` -/

theorem client_upstream_stage2_masks_defect (cfg : GemmConfig) (h2 : cfg.stages = 2)
    (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (ko : Nat) :
    upstreamProdEmptyWaitArgs cfg by_ bx ko = cfg.prodEmptyWaitArgs by_ bx ko ∧
    upstreamConsFullWaitArgs cfg by_ bx ko = cfg.consFullWaitArgs by_ bx ko ∧
    TileLangSync.underReading r opProducerEmptyWait (upstreamProdEmptyWaitArgs cfg by_ bx ko) =
      some (.events [cfg.prodEmptyWaitEvent by_ bx ko]) ∧
    TileLangSync.underReading r opConsumerFullWait (upstreamConsFullWaitArgs cfg by_ bx ko) =
      some (.events [cfg.consFullWaitEvent by_ bx ko]) :=
  upstream_parity_coincides_stage2 cfg h2 r by_ bx ko

theorem client_upstream_s2_iff_stage2 (cfg : GemmConfig)
    (r : Assumption.tilelang_barrier_phase_reading)
    (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (∀ ko,
      (TileLangSync.underReading r opConsumerFullWait (upstreamConsFullWaitArgs cfg by_ bx ko)).isSome ∧
      (TileLangSync.underReading r opProducerEmptyWait (upstreamProdEmptyWaitArgs cfg by_ bx ko)).isSome) ↔
    cfg.stages = 2 :=
  upstream_s2_accepted_iff_stage2 cfg r by_ bx

theorem client_upstream_protocol_trichotomy (ns : Nat) (hns : 0 < ns) (n : Nat) :
    (ns % 2 = 1 → ns * ns < n →
      ∃ s, (MbarrierRing.upstream ns hns n .lowBit).Reachable s ∧
        ¬ (MbarrierRing.upstream ns hns n .lowBit).NoPrematureRead s) ∧
    (2 ∣ ns → ∀ s, (MbarrierRing.upstream ns hns n .lowBit).Reachable s →
      (MbarrierRing.upstream ns hns n .lowBit).NoPrematureRead s ∧
      (MbarrierRing.upstream ns hns n .lowBit).NoPrematureOverwrite s) ∧
    (ns ≠ 2 → 2 * ns < n →
      ∃ s, (MbarrierRing.upstream ns hns n .exact).Reachable s ∧
        ¬ (MbarrierRing.upstream ns hns n .exact).NoPrematureRead s) :=
  upstream_protocol_trichotomy ns hns n

theorem client_upstream_odd_s4_failure (cfg : GemmConfig) (hodd : cfg.stages % 2 = 1)
    (hK : cfg.stages * cfg.stages < cfg.numK)
    (r : Assumption.tilelang_barrier_phase_reading)
    (A B : Nat → Nat → ℝ) (init : DistState) (hinit : cfg.ValidGemmInit A B init)
    (m n : Nat) (hm : m < cfg.BM) (hn : n < cfg.BN)
    (hdiff : cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * (cfg.stages - 1)) m n ≠
             cfg.tileDot A B ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ (cfg.stages * cfg.stages) m n) :
    ¬ DRF (upstreamOddLaunch cfg) init ∧
    ¬ Safe (upstreamOddLaunch cfg) init ∧
    ¬ DistEquiv (upstreamOddLaunch cfg) (seqGemmLaunch cfg) init cfg.observeC ∧
    ¬ DistEquiv (upstreamOddLaunch cfg) (wsGemmLaunch cfg r) init cfg.observeC :=
  upstreamOddLaunch_not_equiv cfg hodd hK r A B init hinit m n hm hn hdiff

theorem client_upstream_odd_dataRace (cfg : GemmConfig) (hodd : cfg.stages % 2 = 1)
    (hK : cfg.stages * cfg.stages < cfg.numK)
    (A B : Nat → Nat → ℝ) (init : DistState) (hinit : cfg.ValidGemmInit A B init) :
    ∃ sched final,
      Run (upstreamOddLaunch cfg) ((upstreamOddLaunch cfg).initial init) sched final ∧
      DataRace (upstreamOddLaunch cfg) final.history :=
  upstreamOddLaunch_dataRace cfg hodd hK A B init hinit

/-! ## 4. Non-Vacuous Concrete Positive & Negative Witnesses -/

theorem client_concrete_pos_all_stages (r : Assumption.tilelang_barrier_phase_reading) :
    (∀ (stages : Nat) (hstages : 0 < stages),
      let cfg := posCfg stages hstages
      let init := mkGemmInit cfg posA posB
      let ws := wsGemmLaunch cfg r
      let seq := seqGemmLaunch cfg
      (SoundLaunch ws ∧ DRF ws init ∧ Safe ws init ∧
        CanCompleteFromEveryPrefix ws init ∧ Completes ws init) ∧
      (SoundLaunch seq ∧ DRF seq init ∧ Safe seq init ∧
        CanCompleteFromEveryPrefix seq init ∧ Completes seq init) ∧
      DistEquiv ws seq init cfg.observeC ∧
      (∀ sched f, Run ws (ws.initial init) sched f → Complete f →
        f.mem.cell (cfg.cGlobalAddr 0 0) = .of .fp16 (some 20) ∧
        f.mem.cell (cfg.cGlobalAddr 0 3) = .of .fp16 (some 44) ∧
        f.mem.cell (cfg.cGlobalAddr 3 0) = .of .fp16 (some 80) ∧
        f.mem.cell (cfg.cGlobalAddr 3 3) = .of .fp16 (some 176) ∧
        f.mem.cell guardAddr = .of .fp16 (some 42))) ∧
    (let cfg := posCfg 3 (by decide)
     let init := mkGemmInit cfg posA posB
     ∃ sched final,
       Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched final ∧
       pIter cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 1 ∧
       pPastWait cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = Bool.true ∧
       cIter cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 0 ∧
       cGemmDone cfg final ⟨0, cfg.numM_pos⟩ ⟨0, cfg.numN_pos⟩ = 0) :=
  ⟨fun stages hstages => concrete_pos_stage_equiv stages hstages r,
   concrete_pos_stage3_overlap r⟩

theorem client_concrete_neg_stage1 (r : Assumption.tilelang_barrier_phase_reading) :
    let init := mkGemmInit neg1Cfg neg1A neg1B
    TileLangSync.underReading r opConsumerFullWait
      (upstreamConsFullWaitArgs neg1Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 1) = none ∧
    TileLangSync.underReading r opProducerEmptyWait
      (upstreamProdEmptyWaitArgs neg1Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 1) = none ∧
    ¬ DRF (upstreamOddLaunch neg1Cfg) init ∧
    ¬ Safe (upstreamOddLaunch neg1Cfg) init ∧
    ¬ DistEquiv (upstreamOddLaunch neg1Cfg) (seqGemmLaunch neg1Cfg) init neg1Cfg.observeC ∧
    ¬ DistEquiv (upstreamOddLaunch neg1Cfg) (wsGemmLaunch neg1Cfg r) init neg1Cfg.observeC ∧
    (∃ sched final,
      Run (upstreamOddLaunch neg1Cfg) ((upstreamOddLaunch neg1Cfg).initial init) sched final ∧
      Complete final ∧
      final.mem.cell (neg1Cfg.cGlobalAddr 0 0) = .of .fp16 (some 4)) ∧
    (∀ sched final,
      Run (wsGemmLaunch neg1Cfg r) ((wsGemmLaunch neg1Cfg r).initial init) sched final →
      Complete final →
      final.mem.cell (neg1Cfg.cGlobalAddr 0 0) = .of .fp16 (some 8)) :=
  concrete_neg_stage1 r

theorem client_concrete_neg_stage3 (r : Assumption.tilelang_barrier_phase_reading) :
    let init := mkGemmInit neg3Cfg neg3A neg3B
    TileLangSync.underReading r opConsumerFullWait
      (upstreamConsFullWaitArgs neg3Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 6) = none ∧
    TileLangSync.underReading r opProducerEmptyWait
      (upstreamProdEmptyWaitArgs neg3Cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 6) = none ∧
    ¬ DRF (upstreamOddLaunch neg3Cfg) init ∧
    ¬ Safe (upstreamOddLaunch neg3Cfg) init ∧
    ¬ DistEquiv (upstreamOddLaunch neg3Cfg) (seqGemmLaunch neg3Cfg) init neg3Cfg.observeC ∧
    ¬ DistEquiv (upstreamOddLaunch neg3Cfg) (wsGemmLaunch neg3Cfg r) init neg3Cfg.observeC ∧
    (∃ sched final,
      Run (upstreamOddLaunch neg3Cfg) ((upstreamOddLaunch neg3Cfg).initial init) sched final ∧
      Complete final ∧
      final.mem.cell (neg3Cfg.cGlobalAddr 0 0) = .of .fp16 (some 52)) ∧
    (∀ sched final,
      Run (wsGemmLaunch neg3Cfg r) ((wsGemmLaunch neg3Cfg r).initial init) sched final →
      Complete final →
      final.mem.cell (neg3Cfg.cGlobalAddr 0 0) = .of .fp16 (some 55)) :=
  concrete_neg_stage3 r

theorem client_concrete_neg_stage4 (r : Assumption.tilelang_barrier_phase_reading) :
    let cfg := posCfg 4 (by decide)
    TileLangSync.underReading r opConsumerFullWait
      (upstreamConsFullWaitArgs cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 8) = none ∧
    TileLangSync.underReading r opProducerEmptyWait
      (upstreamProdEmptyWaitArgs cfg ⟨0, by decide⟩ ⟨0, by decide⟩ 8) = none ∧
    (∀ s, (MbarrierRing.upstream 4 (by decide) 10 .lowBit).Reachable s →
      (MbarrierRing.upstream 4 (by decide) 10 .lowBit).NoPrematureRead s ∧
      (MbarrierRing.upstream 4 (by decide) 10 .lowBit).NoPrematureOverwrite s) ∧
    (∃ s, (MbarrierRing.upstream 4 (by decide) 10 .exact).Reachable s ∧
      ¬ (MbarrierRing.upstream 4 (by decide) 10 .exact).NoPrematureRead s) :=
  concrete_neg_stage4 r

/-! ## 5. Axiom & Trust-Assumption Audits -/

#axiomsClean client_both_roots_accepted
#axiomsClean client_ws_s2_correspondence
#axiomsClean client_gemm_warp_specialized_equiv
#axiomsClean client_ws_allows_producer_ahead
#axiomsClean client_upstream_stage2_masks_defect
#axiomsClean client_upstream_s2_iff_stage2
#axiomsClean client_upstream_protocol_trichotomy
#axiomsClean client_upstream_odd_s4_failure
#axiomsClean client_upstream_odd_dataRace
#axiomsClean client_concrete_pos_all_stages
#axiomsClean client_concrete_neg_stage1
#axiomsClean client_concrete_neg_stage3
#axiomsClean client_concrete_neg_stage4

/--
info: Trust assumptions used by client_both_roots_accepted:
  none
-/
#guard_msgs in
#print_trust_assumptions client_both_roots_accepted

/--
info: Trust assumptions used by client_ws_s2_correspondence:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions client_ws_s2_correspondence

/--
info: Trust assumptions used by client_gemm_warp_specialized_equiv:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions client_gemm_warp_specialized_equiv

/--
info: Trust assumptions used by client_ws_allows_producer_ahead:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions client_ws_allows_producer_ahead

/--
info: Trust assumptions used by client_upstream_stage2_masks_defect:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions client_upstream_stage2_masks_defect

/--
info: Trust assumptions used by client_upstream_s2_iff_stage2:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions client_upstream_s2_iff_stage2

/--
info: Trust assumptions used by client_upstream_protocol_trichotomy:
  none
-/
#guard_msgs in
#print_trust_assumptions client_upstream_protocol_trichotomy

/--
info: Trust assumptions used by client_upstream_odd_s4_failure:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions client_upstream_odd_s4_failure

/--
info: Trust assumptions used by client_upstream_odd_dataRace:
  none
-/
#guard_msgs in
#print_trust_assumptions client_upstream_odd_dataRace

/--
info: Trust assumptions used by client_concrete_pos_all_stages:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions client_concrete_pos_all_stages

/--
info: Trust assumptions used by client_concrete_neg_stage1:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions client_concrete_neg_stage1

/--
info: Trust assumptions used by client_concrete_neg_stage3:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions client_concrete_neg_stage3

/--
info: Trust assumptions used by client_concrete_neg_stage4:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions client_concrete_neg_stage4

end
end VeriTile.Tests.Equiv.GemmWarpSpecialized
