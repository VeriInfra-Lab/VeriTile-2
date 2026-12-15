import bench.dist.moe.moe_reduce_ar.Proofs.MultiRank
import tests.lean.dist.FetchAddObservation
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Public Client for D5 `moe_reduce_ar` Multi-Rank (`num_ranks > 2`) Model (`#1517` Part 6)

Exercises only public exports (zero `open private`) of `bench.dist.moe.moe_reduce_ar.Proofs.MultiRank`:

1. **Concrete 4-rank × 2-chunk × 2-token × 2-slot × 2-CTA fixture (`geo4`: `R = 4, C = 2, T = 2,
   K = 2, P = 2`, `N = 4` columns, `24` active agents, all inputs and partial sums exact BF16
   integers in `[1, 144] ⊂ [0, 256]`):**
   - `d5_multiRank_r4_sound`: unconditional 7-field `SoundLaunch` from any `DistState`.
   - `d5_multiRank_r4_ownRank` and `d5_multiRank_r4_global`: full `ImplementsAll ∧ Completes ∧
     CanCompleteFromEveryPrefix` under both `reach = .ownRank` and `reach = .global`.
   - `d5_multiRank_r4_numeric_values`: exact readback on every rank `dst : Fin 4` for all 8
     `(t, ch, p)` coordinates (`32, 88, 72, 128, 48, 104, 88, 144`), `gemm_counter = 0`,
     `gemm_done_flag = 1`, `topk_done_ptr = 1`, and exterior frame sentinel `otherAddr = 73`.
   - `d5_multiRank_r4_bf16_exact`: exact software nearest-even BF16 agreement (`T05.BF16.addWords`)
     across all 4 ranks and all 8 `(t, ch, p)` coordinates.

2. **Concrete 8-rank × 1-chunk × 1-token × 2-slot × 2-CTA fixture (`geo8`: `R = 8, C = 1, T = 1,
   K = 2, P = 2`, `N = 2` columns, `32` active agents, all inputs and partial sums exact BF16
   integers in `[1, 136] ⊂ [0, 256]`):**
   - `d5_multiRank_r8_ownRank`: full `ImplementsAll ∧ Completes ∧ CanCompleteFromEveryPrefix`
     under `reach = .ownRank`, plus exact readback on every rank `dst : Fin 8` (`88` at col `0`,
     `136` at col `1`, `gemm_counter = 0`, `otherAddr = 73`).

3. **Concrete must-fail negative controls at `R = 4` (`geo4`) on the exact same `multiRankLaunch`:**
   - `d5_multiRank_r4_missing_peer_wait_not_drf`: polling only 2 ranks (`pollLimit? := some 2`)
     instead of all 4 ranks violates `DRF` (`¬ DRF`).
   - `d5_multiRank_r4_no_post_barrier_not_drf`: omitting the phase-2 cooperative grid barrier
     violates `DRF` (`¬ DRF`).
   - `d5_multiRank_r4_no_pre_barrier_not_drf`: omitting the phase-1 cooperative grid barrier
     violates `DRF` (`¬ DRF`).
   - `d5_multiRank_r4_dropped_prod_publish_not_completes`: dropping producer `gemm_done_flag`
     publication violates both `Completes` and `CanCompleteFromEveryPrefix`. -/

namespace VeriTile.Tests.Dist.D5MultiRank

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceAR.MultiRank
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-- Concrete `CellWrites` instance updating `cell` directly. -/
abbrev directWrites : CellWrites := putCellWrites

/-- Unrelated non-D5 address used to verify exterior memory framing. -/
def otherAddr : Addr := ⟨.global 0, "unrelated_buf", 0⟩

theorem otherAddr_not_written (g : Geo) : ¬ WrittenByMultiRank g otherAddr := by
  intro h
  generalize hq : otherAddr = q at h
  cases h <;> (simp [otherAddr, gemmCell, cntCell, gemmDoneCell, reduceCell,
    topkDoneCell, outCell] at hq)

/-! ### 1. Concrete 4-rank (`R = 4, C = 2, T = 2, K = 2, P = 2`) fixture -/

/-- 4-rank, 2-chunk, 2-token, 2-slot, 2-CTA geometry (`N = 4` columns). -/
abbrev geo4 : Geo where
  R := 4
  C := 2
  T := 2
  K := 2
  P := 2
  hR := by omega
  hC := by omega
  hT := by omega
  hK := by omega
  hP := by omega

/-- Asymmetric BF16-exact integer inputs for `geo4` (entries in `[1, 21]`, local sums in `[5, 39]`,
cross-rank partial sums and allreduce outputs in `[5, 144] ⊂ [0, 256]`). -/
def sampleRats4 : Fin geo4.R → Fin geo4.T → Fin geo4.K → Fin geo4.C → Fin geo4.P → Rat :=
  fun r t k ch p => ((r.val + 1) + 2 * t.val + 3 * k.val + 5 * ch.val + 7 * p.val : Nat)

noncomputable def sampleInputs4 : Inputs geo4 :=
  fun r t k ch p => (sampleRats4 r t k ch p : ℝ)

/-- Concrete initial state for `geo4` with cleared flags (`gemm_counter = gemm_done_flag =
topk_done_ptr = 0`), nonzero sentinels `99` on `reduceCell geo4 3 0 0 0` and `77` on
`outCell geo4 0 0 0 0`, and exterior frame sentinel `73` on `otherAddr`. -/
noncomputable def sampleInit4 : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun q =>
      if q = reduceCell geo4 3 0 0 0 then MemCell.real 99
      else if q = outCell geo4 0 0 0 0 then MemCell.real 77
      else if q = otherAddr then MemCell.real 73
      else .of .nat 0 }

theorem sampleInit4_cleared : ClearedFlags geo4 sampleInit4 := by
  intro r ch
  refine ⟨?_, ?_, ?_⟩
  · simp [sampleInit4, cntCell, reduceCell, outCell, otherAddr]
  · simp [sampleInit4, gemmDoneCell, reduceCell, outCell, otherAddr]
  · simp [sampleInit4, topkDoneCell, reduceCell, outCell, otherAddr]

theorem d5_multiRank_r4_sound (reach : ShmemReach) :
    SoundLaunch (repMultiRankLaunch geo4 sampleInputs4 reach directWrites) :=
  multiRank_sound geo4 sampleInputs4 reach directWrites

theorem d5_multiRank_r4_ownRank :
    ImplementsAll (repMultiRankLaunch geo4 sampleInputs4 .ownRank directWrites) sampleInit4
      (multiRankPost geo4 sampleInputs4 sampleInit4) ∧
    Completes (repMultiRankLaunch geo4 sampleInputs4 .ownRank directWrites) sampleInit4 ∧
    CanCompleteFromEveryPrefix (repMultiRankLaunch geo4 sampleInputs4 .ownRank directWrites) sampleInit4 :=
  multiRank_moe_reduce_ar geo4 sampleInputs4 .ownRank directWrites sampleInit4_cleared

theorem d5_multiRank_r4_global :
    ImplementsAll (repMultiRankLaunch geo4 sampleInputs4 .global directWrites) sampleInit4
      (multiRankPost geo4 sampleInputs4 sampleInit4) ∧
    Completes (repMultiRankLaunch geo4 sampleInputs4 .global directWrites) sampleInit4 ∧
    CanCompleteFromEveryPrefix (repMultiRankLaunch geo4 sampleInputs4 .global directWrites) sampleInit4 :=
  multiRank_moe_reduce_ar geo4 sampleInputs4 .global directWrites sampleInit4_cleared

/-- Expected exact integer allreduce output for `geo4` at `(t, ch, p)`:
`32 + 16 * t + 40 * ch + 56 * p` (`∈ {32, 48, 72, 88, 104, 128, 144}`). -/
def expectedVal4 (t : Fin geo4.T) (ch : Fin geo4.C) (p : Fin geo4.P) : Rat :=
  ((32 + 16 * t.val + 40 * ch.val + 56 * p.val : Nat) : Rat)

/-- Concrete numeric readback on every completed run of `geo4` across all `4` ranks, all `2` tokens,
all `2` chunks, and all `2` CTAs, plus flag resets/publications and exterior frame preservation. -/
theorem d5_multiRank_r4_numeric_values (reach : ShmemReach)
    {sched : Schedule} {final : Config (PC geo4)}
    (hrun : Run (repMultiRankLaunch geo4 sampleInputs4 reach directWrites)
      ((repMultiRankLaunch geo4 sampleInputs4 reach directWrites).initial sampleInit4) sched final)
    (hcomp : Complete final) :
    (∀ (dst : Fin 4) (t : Fin 2) (ch : Fin 2) (p : Fin 2),
      final.mem.cell (outCell geo4 dst.val t.val ch.val p.val) =
        MemCell.real ((expectedVal4 t ch p : Rat) : ℝ)) ∧
    (∀ (dst : Fin 4),
      final.mem.cell (outCell geo4 dst.val 0 0 0) = MemCell.real 32 ∧
      final.mem.cell (outCell geo4 dst.val 0 0 1) = MemCell.real 88 ∧
      final.mem.cell (outCell geo4 dst.val 0 1 0) = MemCell.real 72 ∧
      final.mem.cell (outCell geo4 dst.val 0 1 1) = MemCell.real 128 ∧
      final.mem.cell (outCell geo4 dst.val 1 0 0) = MemCell.real 48 ∧
      final.mem.cell (outCell geo4 dst.val 1 0 1) = MemCell.real 104 ∧
      final.mem.cell (outCell geo4 dst.val 1 1 0) = MemCell.real 88 ∧
      final.mem.cell (outCell geo4 dst.val 1 1 1) = MemCell.real 144) ∧
    (∀ (r : Fin 4) (ch : Fin 2),
      final.mem.cell (cntCell r.val ch.val) = .of .nat 0 ∧
      final.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1 ∧
      final.mem.cell (topkDoneCell r.val ch.val) = .of .nat 1) ∧
    final.mem.cell otherAddr = MemCell.real 73 := by
  have hpost := multiRank_post geo4 sampleInputs4 reach directWrites sampleInit4_cleared hrun hcomp
  have hout : ∀ (dst : Fin 4) (t : Fin 2) (ch : Fin 2) (p : Fin 2),
      final.mem.cell (outCell geo4 dst.val t.val ch.val p.val) =
        MemCell.real ((expectedVal4 t ch p : Rat) : ℝ) := by
    intro dst t ch p
    rw [hpost.1 dst t ch p, expectedOutput_eq]
    congr 1
    fin_cases t <;> fin_cases ch <;> fin_cases p <;>
      (simp only [sampleInputs4, sampleRats4, expectedVal4, Fin.sum_univ_four, Fin.sum_univ_two];
       norm_num)
  refine ⟨hout, fun dst => ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩,
    fun r ch => ⟨hpost.2.2.2.1 r ch, hpost.2.2.2.2.1 r ch, hpost.2.2.2.2.2.1 r ch⟩, ?_⟩
  · simpa [expectedVal4] using hout dst 0 0 0
  · simpa [expectedVal4] using hout dst 0 0 1
  · simpa [expectedVal4] using hout dst 0 1 0
  · simpa [expectedVal4] using hout dst 0 1 1
  · simpa [expectedVal4] using hout dst 1 0 0
  · simpa [expectedVal4] using hout dst 1 0 1
  · simpa [expectedVal4] using hout dst 1 1 0
  · simpa [expectedVal4] using hout dst 1 1 1
  · rw [hpost.2.2.2.2.2.2 otherAddr (otherAddr_not_written geo4)]
    simp [sampleInit4, otherAddr, reduceCell, outCell]

/-- Software nearest-even BF16 exactness across all `4` ranks and all `8` `(t, ch, p)` coordinates
of `geo4` (`sampleRats4`), matching `expectedVal4 t ch p` exactly. -/
theorem d5_multiRank_r4_bf16_exact (reach : ShmemReach)
    {sched : Schedule} {final : Config (PC geo4)}
    (hrun : Run (repMultiRankLaunch geo4 sampleInputs4 reach directWrites)
      ((repMultiRankLaunch geo4 sampleInputs4 reach directWrites).initial sampleInit4) sched final)
    (hcomp : Complete final)
    (dst : Fin geo4.R) (t : Fin geo4.T) (ch : Fin geo4.C) (p : Fin geo4.P) :
    let words : Fin geo4.R → Fin geo4.K → VeriTile.Bench.T05.BF16.Word :=
      fun peer k => FP.round .bf16 .ieeeValue (sampleRats4 peer t k ch p) false
    let localWord := fun peer : Fin geo4.R =>
      VeriTile.Bench.T05.BF16.addWords ((List.finRange geo4.K).map (words peer))
    let totalWord := VeriTile.Bench.T05.BF16.addWords ((List.finRange geo4.R).map localWord)
    ∃ z : Rat, totalWord.toRat? = some z ∧
      final.mem.cell (outCell geo4 dst.val t.val ch.val p.val) = MemCell.real (z : ℝ) := by
  refine multiRank_bf16_exact geo4 sampleRats4 reach directWrites sampleInit4_cleared hrun hcomp
    dst t ch p (fun peer k => FP.round .bf16 .ieeeValue (sampleRats4 peer t k ch p) false)
    ?_ ?_ ?_
  · intro peer k
    fin_cases peer <;> fin_cases k <;> fin_cases t <;> fin_cases ch <;> fin_cases p <;>
      decide +kernel
  · intro peer
    fin_cases peer <;> fin_cases t <;> fin_cases ch <;> fin_cases p <;>
      exact ⟨fun b => by cases b <;> decide +kernel, trivial⟩
  · fin_cases t <;> fin_cases ch <;> fin_cases p <;>
      refine ⟨fun b => by cases b <;> decide +kernel,
        fun b => by cases b <;> decide +kernel,
        fun b => by cases b <;> decide +kernel, trivial⟩

/-! ### 2. Concrete 8-rank (`R = 8, C = 1, T = 1, K = 2, P = 2`) witness -/

/-- 8-rank, 1-chunk, 1-token, 2-slot, 2-CTA geometry (`N = 2` columns, `32` active agents). -/
abbrev geo8 : Geo where
  R := 8
  C := 1
  T := 1
  K := 2
  P := 2
  hR := by omega
  hC := by omega
  hT := by omega
  hK := by omega
  hP := by omega

/-- Asymmetric BF16-exact integer inputs for `geo8` (entries in `[1, 13]`, cross-rank allreduce
outputs `88` at col `0` and `136` at col `1`, all partial sums exact BF16 integers in `[1, 136]`). -/
def sampleRats8 : Fin geo8.R → Fin geo8.T → Fin geo8.K → Fin geo8.C → Fin geo8.P → Rat :=
  fun r _ k _ p => ((r.val + 1) + 2 * k.val + 3 * p.val : Nat)

noncomputable def sampleInputs8 : Inputs geo8 :=
  fun r t k ch p => (sampleRats8 r t k ch p : ℝ)

noncomputable def sampleInit8 : DistState :=
  { (DistState.single default) with
    numRanks := 8
    cell := fun q =>
      if q = reduceCell geo8 7 0 0 0 then MemCell.real 99
      else if q = outCell geo8 0 0 0 0 then MemCell.real 77
      else if q = otherAddr then MemCell.real 73
      else .of .nat 0 }

theorem sampleInit8_cleared : ClearedFlags geo8 sampleInit8 := by
  intro r ch
  refine ⟨?_, ?_, ?_⟩
  · simp [sampleInit8, cntCell, reduceCell, outCell, otherAddr]
  · simp [sampleInit8, gemmDoneCell, reduceCell, outCell, otherAddr]
  · simp [sampleInit8, topkDoneCell, reduceCell, outCell, otherAddr]

theorem d5_multiRank_r8_ownRank :
    ImplementsAll (repMultiRankLaunch geo8 sampleInputs8 .ownRank directWrites) sampleInit8
      (multiRankPost geo8 sampleInputs8 sampleInit8) ∧
    Completes (repMultiRankLaunch geo8 sampleInputs8 .ownRank directWrites) sampleInit8 ∧
    CanCompleteFromEveryPrefix (repMultiRankLaunch geo8 sampleInputs8 .ownRank directWrites) sampleInit8 :=
  multiRank_moe_reduce_ar geo8 sampleInputs8 .ownRank directWrites sampleInit8_cleared

/-- Concrete numeric readback on every completed run of `geo8` across all `8` ranks:
`outCell dst 0 0 0 = 88`, `outCell dst 0 0 1 = 136`, `cntCell r 0 = 0`, and `otherAddr = 73`. -/
theorem d5_multiRank_r8_numeric_values (reach : ShmemReach)
    {sched : Schedule} {final : Config (PC geo8)}
    (hrun : Run (repMultiRankLaunch geo8 sampleInputs8 reach directWrites)
      ((repMultiRankLaunch geo8 sampleInputs8 reach directWrites).initial sampleInit8) sched final)
    (hcomp : Complete final) :
    (∀ dst : Fin 8,
      final.mem.cell (outCell geo8 dst.val 0 0 0) = MemCell.real 88 ∧
      final.mem.cell (outCell geo8 dst.val 0 0 1) = MemCell.real 136) ∧
    (∀ r : Fin 8, final.mem.cell (cntCell r.val 0) = .of .nat 0) ∧
    final.mem.cell otherAddr = MemCell.real 73 := by
  have hpost := multiRank_post geo8 sampleInputs8 reach directWrites sampleInit8_cleared hrun hcomp
  refine ⟨fun dst => ⟨?_, ?_⟩, fun r => hpost.2.2.2.1 r 0, ?_⟩
  · have h0 := hpost.1 dst 0 0 0
    simp only [Fin.val_zero] at h0
    rw [h0, expectedOutput_eq]
    congr 1
    simp only [sampleInputs8, sampleRats8, Fin.sum_univ_eight, Fin.sum_univ_two]
    norm_num
  · have h1 := hpost.1 dst 0 0 1
    simp only [Fin.val_zero, Fin.val_one] at h1
    rw [h1, expectedOutput_eq]
    congr 1
    simp only [sampleInputs8, sampleRats8, Fin.sum_univ_eight, Fin.sum_univ_two]
    norm_num
  · rw [hpost.2.2.2.2.2.2 otherAddr (otherAddr_not_written geo8)]
    simp [sampleInit8, otherAddr, reduceCell, outCell]

/-! ### 3. Concrete must-fail negative controls at `R = 4` (`geo4`) -/

theorem d5_multiRank_r4_missing_peer_wait_not_drf (reach : ShmemReach) :
    ¬ DRF (multiRankLaunch geo4 { pollLimit? := some 2 } sampleInputs4 reach directWrites)
        sampleInit4 :=
  missing_peer_wait_not_drf geo4 (by decide) sampleInputs4 reach directWrites sampleInit4_cleared

theorem d5_multiRank_r4_no_post_barrier_not_drf (reach : ShmemReach) :
    ¬ DRF (multiRankLaunch geo4 { withPostBarrier := false } sampleInputs4 reach directWrites)
        sampleInit4 :=
  no_post_barrier_not_drf geo4 (by decide) sampleInputs4 reach directWrites sampleInit4_cleared

theorem d5_multiRank_r4_no_pre_barrier_not_drf (reach : ShmemReach) :
    ¬ DRF (multiRankLaunch geo4 { withPreBarrier := false } sampleInputs4 reach directWrites)
        sampleInit4 :=
  no_pre_barrier_not_drf geo4 (by decide) sampleInputs4 reach directWrites sampleInit4_cleared

theorem d5_multiRank_r4_dropped_prod_publish_not_completes (reach : ShmemReach) :
    ¬ Completes (multiRankLaunch geo4 { withProdPublish := false } sampleInputs4 reach directWrites)
        sampleInit4 ∧
    ¬ CanCompleteFromEveryPrefix
        (multiRankLaunch geo4 { withProdPublish := false } sampleInputs4 reach directWrites)
        sampleInit4 :=
  dropped_prod_publish_not_completes geo4 sampleInputs4 reach directWrites sampleInit4_cleared

/-! ### 4. Axiom hygiene & trust-assumption pinning -/

#axiomsClean d5_multiRank_r4_sound
#axiomsClean d5_multiRank_r4_ownRank
#axiomsClean d5_multiRank_r4_global
#axiomsClean d5_multiRank_r4_numeric_values
#axiomsClean d5_multiRank_r4_bf16_exact
#axiomsClean d5_multiRank_r8_ownRank
#axiomsClean d5_multiRank_r8_numeric_values
#axiomsClean d5_multiRank_r4_missing_peer_wait_not_drf
#axiomsClean d5_multiRank_r4_no_post_barrier_not_drf
#axiomsClean d5_multiRank_r4_no_pre_barrier_not_drf
#axiomsClean d5_multiRank_r4_dropped_prod_publish_not_completes

/-- info: Trust assumptions used by d5_multiRank_r4_sound:
  none -/
#guard_msgs in #print_trust_assumptions d5_multiRank_r4_sound

/-- info: Trust assumptions used by d5_multiRank_r4_ownRank:
  none -/
#guard_msgs in #print_trust_assumptions d5_multiRank_r4_ownRank

/-- info: Trust assumptions used by d5_multiRank_r4_global:
  none -/
#guard_msgs in #print_trust_assumptions d5_multiRank_r4_global

/-- info: Trust assumptions used by d5_multiRank_r4_numeric_values:
  none -/
#guard_msgs in #print_trust_assumptions d5_multiRank_r4_numeric_values

/-- info: Trust assumptions used by d5_multiRank_r4_bf16_exact:
  none -/
#guard_msgs in #print_trust_assumptions d5_multiRank_r4_bf16_exact

/-- info: Trust assumptions used by d5_multiRank_r8_ownRank:
  none -/
#guard_msgs in #print_trust_assumptions d5_multiRank_r8_ownRank

/-- info: Trust assumptions used by d5_multiRank_r8_numeric_values:
  none -/
#guard_msgs in #print_trust_assumptions d5_multiRank_r8_numeric_values

/-- info: Trust assumptions used by d5_multiRank_r4_missing_peer_wait_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions d5_multiRank_r4_missing_peer_wait_not_drf

/-- info: Trust assumptions used by d5_multiRank_r4_no_post_barrier_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions d5_multiRank_r4_no_post_barrier_not_drf

/-- info: Trust assumptions used by d5_multiRank_r4_no_pre_barrier_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions d5_multiRank_r4_no_pre_barrier_not_drf

/-- info: Trust assumptions used by d5_multiRank_r4_dropped_prod_publish_not_completes:
  none -/
#guard_msgs in #print_trust_assumptions d5_multiRank_r4_dropped_prod_publish_not_completes

end VeriTile.Tests.Dist.D5MultiRank
