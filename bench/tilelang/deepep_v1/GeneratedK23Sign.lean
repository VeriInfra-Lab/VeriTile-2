import bench.tilelang.deepep_v1.GeneratedK23ChanRun
import bench.tilelang.deepep_v1.GeneratedK23NoFault

/-! # #2597 K23, round 93M: the sign candidates

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new, and every name starts with `genK23S_`.
No earlier statement, signed text, frozen definition, ledger value or limits state changes. A new
module on `-90M`; the `bench.tilelang.deepep_v1.+` glob picks it up.

By the tier-A decision on #2597 after round 92H, the final statements use the `K23Q2SumRun` form.
- `genK23S_implementsAll`: round 92H's `genK23R_implementsAll` with `hf` discharged by round 90N's
  `genK23N_noFault`. `genK23N_noFault` takes `hsu : K23Q2Sum`; it comes from `K23Q2SumRun` by
  `genK23R_sum`. Every other premise of `genK23N_noFault` is a premise of `genK23R_implementsAll`.
- The post candidate is `genK23R_post` itself; it is not re-exported.
- `genK23S_witness`: at round 92M's `N = 2` witness every premise of `genK23S_implementsAll` holds,
  its conclusion holds, and one run completes with a non-empty history, no race and no fault.
- `genK23S_witness2`: the same at two channels (`C = T = 2`, one token per channel), on the same
  memory with the routing `genK23S_routing2` (token `0` to both ranks, token `1` to none).
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

section Sign
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE, NO CLAIM (round 93M). **The K23 `implementsAll` sign candidate**: the wrapper of the
generated K23 launch implements the hand post and main's `channel_prefix_matrix` post on every run
from `σI`, and the generated launch `Completes` from `σI`. Premises: those of `genK23R_implementsAll`
without `hf`, which `genK23N_noFault` proves. -/
theorem genK23S_implementsAll {N E C A T B : Nat} (R : MoERouting N T) (hC : 0 < C) {σI : DistState}
    (hg : K23GridRank env N)
    (hS : K23Sizes N E C A T) (hσ : σ₀.numRanks = N) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hTC : T + C + 32 < 2^31) (hsym : K23SymmUsed env) (hcl : K23S5CellsNR env)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (h128 : K23RanksLe128 N)
    (hR : K23Range N E A B σI) (hWI : K23WordInit N σI) (hσI : σI.numRanks = N)
    (hin : K23IInput N (k23ICount R) σI) (hcr : K23SmCountRange N (k23ICount R))
    (hsu : K23Q2SumRun plan env σ₀ N E C A T σI)
    (hb : ∀ s d, s < N → d < N → ∀ j < T, ∃ b, (σI.cell (itrAddr N s j d)).readAs .bool = some b)
    (hx : ∀ r bx tx, r < N → 1 ≤ bx → bx < N + 1 → tx < 128 → ∀ k, ∃ z, (σI.cell (exA r bx tx k)).readAs .int = some z) :
    ImplementsAll (k23WrapLaunch plan env σ₀ N E C A T) σI (fun f =>
      NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) f.mem) ∧
      ∀ (c : Fin C) (s d : Fin N),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val)) ∧
    Completes (genK23Launch plan env σ₀ N E C A T) σI := by
  have hN : N < int32Limit := by have := hS.2.1; unfold int32Limit; omega
  exact genK23R_implementsAll plan env σ₀ R hC hg hS hσ hP hNE hTC hsym hcl hro h128 hR hWI hσI hin hcr hsu hb hx
    (genK23N_noFault plan env σ₀ hS hσ hP hNE hTC hsym hro hR hWI
      (genK23R_sum plan env σ₀ hN hS hσ hTC hb hx hsu) hb hx)

end Sign

/-- CANDIDATE (round 93M). **The `N = 2` witness of `genK23S_implementsAll`**: at round 92M's witness
(`N = E = 2`, `C = A = T = B = 1`, plan `k23N2Plan`, environment `k23FEnv e`, launch state
`k23Mem2`, routing `k23FRouting`, memory `k23FMem`) every premise of `genK23S_implementsAll` holds,
`K23Q2SumRun` included; its conclusion holds; and one run reaches `Complete` with a non-empty
history, no data race and no fault. -/
theorem genK23S_witness (e : Dist.Launch Unit) :
    K23GridRank (k23FEnv e) 2 ∧ K23Sizes 2 2 1 1 1 ∧ k23Mem2.numRanks = 2 ∧ K23Plan k23N2Plan 2 1 ∧ (2 : Nat) ≤ 2 ∧
      1 + 1 + 32 < 2^31 ∧ K23SymmUsed (k23FEnv e) ∧ K23S5CellsNR (k23FEnv e) ∧
      K23Roster 2 (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) ∧ K23RanksLe128 2 ∧
      K23Range 2 2 1 1 k23FMem ∧ K23WordInit 2 k23FMem ∧ k23FMem.numRanks = 2 ∧
      K23IInput 2 (k23ICount k23FRouting) k23FMem ∧ K23SmCountRange 2 (k23ICount k23FRouting) ∧
      K23Q2SumRun k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1 k23FMem ∧
      (∀ s d, s < 2 → d < 2 → ∀ j < 1, ∃ b, (k23FMem.cell (itrAddr 2 s j d)).readAs .bool = some b) ∧
      (∀ r bx tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → tx < 128 →
        ∀ k, ∃ z, (k23FMem.cell (exA r bx tx k)).readAs .int = some z) ∧
      (ImplementsAll (k23WrapLaunch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) k23FMem (fun f =>
        NotifyRepairContract.AfterNotifyDispatchState 2 1 k23FRouting (k23IView (k23IAddr 2 1) f.mem) ∧
        ∀ (c : Fin 1) (s d : Fin 2),
          (k23IView (MemoryRoutedK23K25.deepepChainAddrMap 2 1) f.mem).cell
              (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
            .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
              (k23IView (MemoryRoutedK23K25.deepepChainAddrMap 2 1) k23FMem) 1 1 s.val d.val c.val)) ∧
        Completes (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) k23FMem) ∧
      ∃ sched f, Run (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1)
          ((genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1).initial k23FMem) sched f ∧
        Complete f ∧ f.history ≠ [] ∧
        ¬ DataRace (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) f.history ∧
        ¬ Fault (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 1 1 1) f := by
  obtain ⟨hg, hS, hσ, hP, hNE, hTC, hsym, hcl, hro, h128, hR, hWI, hσI, hin, hcr, hsu, hb, hx,
    sched, f, run, hc, hne, hdr, -⟩ := genK23F_witness e
  have h1 : (2 : Nat) < int32Limit := by norm_num [int32Limit]
  have hsr := genK23R_sumRun_of k23N2Plan (k23FEnv e) k23Mem2 h1 hS hTC hb hx hsu
  exact ⟨hg, hS, hσ, hP, hNE, hTC, hsym, hcl, hro, h128, hR, hWI, hσI, hin, hcr, hsr, hb, hx,
    genK23S_implementsAll k23N2Plan (k23FEnv e) k23Mem2 k23FRouting (by norm_num) hg hS hσ hP hNE hTC hsym hcl
      hro h128 hR hWI hσI hin hcr hsr hb hx,
    sched, f, run, hc, hne, hdr,
    genK23N_noFault k23N2Plan (k23FEnv e) k23Mem2 hS hσ hP hNE hTC hsym hro hR hWI hsu hb hx sched f run⟩

/-! ## A two-channel instance (`C = 2`, `T = 2`) -/

/-- Round 93M. The routing of the two-channel instance: token `0` of each rank goes to both
ranks, token `1` to none, so each count is `1` (`num_tokens_per_rank` of `k23FMem` is int `1`).
Disclosure (review 8192933513): `k23FMem` marks every `is_token_in_rank` cell true, so the memory
routes 2 tokens per `(s, d)` while this routing and `num_tokens_per_rank` say 1. The two-channel
input is therefore not one consistent DeepEP layout; no premise ties the memory's
`is_token_in_rank` cells to the routing, so the witness is logically valid but shows satisfiability
only. -/
noncomputable def genK23S_routing2 : MoERouting 2 2 :=
  ⟨fun _ t => if t.val = 0 then Finset.univ else ∅, fun _ _ _ => 0⟩

/-- Round 93M. `k23N2_roster_sat` at every channel and token count. -/
theorem genK23S_roster (e : Dist.Launch Unit) (σ₀ : DistState) (C T : Nat) :
    K23Roster 2 (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 C 1 T) := by
  have hi : (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 C 1 T).abstractInitial = fun _ => 0 := rfl
  rw [K23Roster, show (genK23Launch k23N2Plan (k23N2Env e) σ₀ 2 2 C 1 T).roster = k23N2Roster from rfl]
  refine ⟨⟨k23N2L0, ?_, ?_, ?_, by simp [Launch.initialCount, BlocksCut.counter, hi], ?_⟩, ?_⟩
  · rfl
  · refine List.Nodup.map_on (fun i hi j hj h => ?_) List.nodup_range
    obtain ⟨h1, -, h3⟩ := genAgent_inj h
    simp at hi hj; rw [← Nat.div_add_mod i 128, ← Nat.div_add_mod j 128, h1, h3]
  · simp [k23N2L0]
  · intro r tx hr htx
    exact List.mem_map.2 ⟨r * 128 + tx, by simp; omega, by
      rw [show (r * 128 + tx) / 128 = r by omega, show (r * 128 + tx) % 128 = tx by omega]⟩
  · intro r bx hr hbx
    refine ⟨k23N2Lb r bx, rfl, ?_, by simp [k23N2Lb], by simp [Launch.initialCount, SyncCut.phaseObject, hi],
      fun tx htx => List.mem_map.2 ⟨tx, by simpa using htx, rfl⟩⟩
    exact List.Nodup.map_on (fun i _ j _ h => (genAgent_inj h).2.2) List.nodup_range

/-- Round 93M. At `C = T = 2` each channel holds one token, and its count at `k23FMem` is `1`. -/
theorem genK23S_count2 {s d c : Nat} (hc : c < 2) : k23IChCount 2 2 2 k23FMem s d c = 1 := by
  have hcell : ∀ t, EndToEndK22Extended.readBoolCell
      (k23FMem.cell (MemoryRoutedK23K25.rowMajorIsTokenInRankAddr 2 s t d)) = Bool.true := fun t => by
    rw [k23FMem_ne (by simp [MemoryRoutedK23K25.rowMajorIsTokenInRankAddr]),
      sigNat_ne _ (by simp [MemoryRoutedK23K25.rowMajorIsTokenInRankAddr])]
    simp [itrBool, MemoryRoutedK23K25.rowMajorIsTokenInRankAddr]
  unfold k23IChCount
  simp only [hcell, if_true, Finset.sum_const, Nat.card_Ico, smul_eq_mul, mul_one]
  interval_cases c <;> rfl

theorem genK23S_sum2 : K23Q2Sum 2 2 2 k23FMem :=
  genK23Q2_sum_of fun s d t k _ _ _ h => by
    rw [genK23S_count2 h, k23FMem_hx]
    rfl

theorem genK23S_routing2_count {s d : Nat} (hs : s < 2) (hd : d < 2) : k23ICount genK23S_routing2 s d = 1 := by
  interval_cases s <;> interval_cases d <;> decide

/-- CANDIDATE (round 93M). **A two-channel witness of `genK23S_implementsAll`**: `N = E = 2`,
`C = T = 2`, `A = B = 1`, plan `k23N2Plan`, environment `k23FEnv e`, launch state `k23Mem2`,
routing `genK23S_routing2`, memory `k23FMem`. Every premise holds, its conclusion holds, and one
run reaches `Complete` with a non-empty history, no data race and no fault.
Its input is not one consistent DeepEP layout (see the `genK23S_routing2` disclosure). -/
theorem genK23S_witness2 (e : Dist.Launch Unit) :
    K23GridRank (k23FEnv e) 2 ∧ K23Sizes 2 2 2 1 2 ∧ k23Mem2.numRanks = 2 ∧ K23Plan k23N2Plan 2 2 ∧ (2 : Nat) ≤ 2 ∧
      2 + 2 + 32 < 2^31 ∧ K23SymmUsed (k23FEnv e) ∧ K23S5CellsNR (k23FEnv e) ∧
      K23Roster 2 (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 2 1 2) ∧ K23RanksLe128 2 ∧
      K23Range 2 2 1 1 k23FMem ∧ K23WordInit 2 k23FMem ∧ k23FMem.numRanks = 2 ∧
      K23IInput 2 (k23ICount genK23S_routing2) k23FMem ∧ K23SmCountRange 2 (k23ICount genK23S_routing2) ∧
      K23Q2SumRun k23N2Plan (k23FEnv e) k23Mem2 2 2 2 1 2 k23FMem ∧
      (∀ s d, s < 2 → d < 2 → ∀ j < 2, ∃ b, (k23FMem.cell (itrAddr 2 s j d)).readAs .bool = some b) ∧
      (∀ r bx tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → tx < 128 →
        ∀ k, ∃ z, (k23FMem.cell (exA r bx tx k)).readAs .int = some z) ∧
      (ImplementsAll (k23WrapLaunch k23N2Plan (k23FEnv e) k23Mem2 2 2 2 1 2) k23FMem (fun f =>
        NotifyRepairContract.AfterNotifyDispatchState 2 2 genK23S_routing2 (k23IView (k23IAddr 2 2) f.mem) ∧
        ∀ (c : Fin 2) (s d : Fin 2),
          (k23IView (MemoryRoutedK23K25.deepepChainAddrMap 2 2) f.mem).cell
              (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
            .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
              (k23IView (MemoryRoutedK23K25.deepepChainAddrMap 2 2) k23FMem) 2 2 s.val d.val c.val)) ∧
        Completes (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 2 1 2) k23FMem) ∧
      ∃ sched f, Run (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 2 1 2)
          ((genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 2 1 2).initial k23FMem) sched f ∧
        Complete f ∧ f.history ≠ [] ∧
        ¬ DataRace (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 2 1 2) f.history ∧
        ¬ Fault (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 2 1 2) f := by
  have h1 : (2 : Nat) < int32Limit := by norm_num [int32Limit]
  have hS : K23Sizes 2 2 2 1 2 := by norm_num [K23Sizes]
  have hTC : 2 + 2 + 32 < 2^31 := by norm_num
  have hsym : K23SymmUsed (k23FEnv e) :=
    k23HostSymm_used {e with cells := VeriTile.Dist.Protocol.Examples.writes, gridRank := fun _ => 1}
  have hcl : K23S5CellsNR (k23FEnv e) := genK23F_cellsNR _ rfl
  have h128 : K23RanksLe128 2 := by norm_num [K23RanksLe128]
  have hro : K23Roster 2 (genK23Launch k23N2Plan (k23FEnv e) k23Mem2 2 2 2 1 2) := by
    unfold k23FEnv; exact genK23S_roster _ _ 2 2
  have hWI : K23WordInit 2 k23FMem := sigNat_wordInit 2 (k23FCpm0 (itrBool oneMem))
  have hb : ∀ s d, s < 2 → d < 2 → ∀ j < 2, ∃ b, (k23FMem.cell (itrAddr 2 s j d)).readAs .bool = some b :=
    fun s d _ _ j hj => by
      rw [k23FMem_ne (by simp [itrAddr]), sigNat_ne _ (by simp [itrAddr])]; exact itrBool_hb oneMem 2 s 2 d j hj
  have hx : ∀ r bx tx, r < 2 → 1 ≤ bx → bx < 2 + 1 → tx < 128 →
      ∀ k, ∃ z, (k23FMem.cell (exA r bx tx k)).readAs .int = some z :=
    fun r bx tx _ _ _ _ k => ⟨1, k23FMem_hx r bx tx k⟩
  have hin : K23IInput 2 (k23ICount genK23S_routing2) k23FMem := by
    intro s d hs hd
    rw [genK23S_routing2_count hs hd, k23FMem_ne (by simp [Layout.numTokensPerRankAddr]),
      sigNat_ne _ (by simp [Layout.numTokensPerRankAddr]), itrBool_ne _ (by simp [Layout.numTokensPerRankAddr])]
    rfl
  have hcr : K23SmCountRange 2 (k23ICount genK23S_routing2) := by
    intro d hd
    rw [Finset.sum_range_succ, Finset.sum_range_one, genK23S_routing2_count (by norm_num) hd,
      genK23S_routing2_count (by norm_num) hd]
    norm_num
  have hsr := genK23R_sumRun_of k23N2Plan (k23FEnv e) k23Mem2 h1 hS hTC hb hx genK23S_sum2
  obtain ⟨sched, f, run, hc, hne, hdr⟩ := genK23CM_completes_ne k23N2Plan (k23FEnv e) k23Mem2 h1 hS
    k23Mem2_ranks (k23Plan_sat 2 2 1) le_rfl hTC hsym hro h128 k23FMem_range hWI
    (fun r bx hr _ hbx => hb r (bx - 1) hr (by omega)) hx (genK23F_exch hS genK23S_sum2)
  exact ⟨fun _ _ => rfl, hS, k23Mem2_ranks, k23Plan_sat 2 2 1, le_rfl, hTC, hsym, hcl, hro, h128, k23FMem_range,
    hWI, rfl, hin, hcr, hsr, hb, hx,
    genK23S_implementsAll k23N2Plan (k23FEnv e) k23Mem2 genK23S_routing2 (by norm_num) (fun _ _ => rfl) hS
      k23Mem2_ranks (k23Plan_sat 2 2 1) le_rfl hTC hsym hcl hro h128 k23FMem_range hWI rfl hin hcr hsr hb hx,
    sched, f, run, hc, hne, hdr,
    genK23N_noFault k23N2Plan (k23FEnv e) k23Mem2 hS k23Mem2_ranks (k23Plan_sat 2 2 1) le_rfl hTC hsym hro
      k23FMem_range hWI genK23S_sum2 hb hx sched f run⟩

/-! ## Axioms -/

#axiomsClean genK23S_implementsAll
#axiomsClean genK23S_witness
#axiomsClean genK23S_roster
#axiomsClean genK23S_count2
#axiomsClean genK23S_sum2
#axiomsClean genK23S_routing2_count
#axiomsClean genK23S_witness2
#print axioms genK23S_implementsAll
#print axioms genK23S_witness
#print axioms genK23S_witness2
#print axioms genK23R_post
#print axioms genK23DR2_drf
#print axioms genK23CM_completes

end VeriTile.Bench.DeepEP.GeneratedK23
