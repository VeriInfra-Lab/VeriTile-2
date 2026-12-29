import bench.tilelang.deepep_v1.GeneratedK23Sim

/-! # #2597 K23 round 92E: `hb74` on the committed run, the DL-158 premise, and the `DD:91` values

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new, and every name
starts with `k23S2`, `K23S2` or `genK23S2`.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## 1. The premises of `genK23I2_hb74` from a patched `74` return -/

/-- CANDIDATE. **The first patched `74` arrival of a thread `s < N`.** In every run from the int32
range, given `K23LinkB`, if thread `tx` of CTA 0 of rank `r` has a patched `74` return at `jr`, then
thread `s < N` of that CTA has an arrival at a position `ia` with no earlier arrival on `c114 r 0`,
and an occurrence `i < ia` (its patched `73` load). These are the premises `hia`, `hk`, `hi` and
`hii` of `genK23I2_hb74`. As in the proof of `genK23I2_fold74`. -/
theorem genK23S2_first74 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r s tx : Nat} (hr : r < N) (hs : s < N) (h128 : N ≤ 128) {jr : Nat}
    (hjr : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 tx, SyncCut.half ⟨r, [0]⟩ 128 1)) :
    ∃ ia i, (f.history[ia]? >>= Occurrence.event?) = some (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ∧
      Trace.arrivals (k23I2T f.history ia) (genAgent r 0 s) (c114 r 0) = 0 ∧
      (f.history[i]? >>= Occurrence.program?) = some (genAgent r 0 s) ∧ i < ia := by
  have hs128 : s < 128 := by omega
  have hown := genK23I2_phase0 plan env σ₀ hN hS hP hNE hR run hlink r
  have hlinkRS := genK23_cta0_link5 plan env σ₀ hS hP hr hs128 hNE
    (genK23_hG_range_closed plan env σ₀ hN hS hP hNE hR r s hr hs128) run
  obtain ⟨ob, hob, heb, -⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t' e; rw [show SyncCut.half ⟨r, [0]⟩ 128 1 = SyncCut.half ⟨r, [0]⟩ 128 (2 * 0 + 1) from rfl,
      k23I2_halfOdd] at e; cases e) hjr
  have trB := trace_split_at hob
  rw [heb] at trB
  simp only [Option.toList_some, List.singleton_append] at trB
  have ord := genK23I2_order0 plan env σ₀ hN hS hP hNE hro hR run hlink hr (k := 0) trB s hs128
  have hex : ∃ a : Nat, (f.history[a]? >>= Occurrence.event?) =
      some (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) := by
    obtain ⟨y, hy, hyc⟩ := List.countP_pos_iff.1 (show 0 < _ from ord)
    simp only [decide_eq_true_eq] at hyc
    obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 hyc.2
    obtain ⟨t', -, rfl⟩ := hown y (k23I2T_sub _ _ y hy) b hb hbc
    obtain ⟨-, -, rfl⟩ := genAgent_inj hyc.1
    obtain ⟨a, -, ha⟩ := k23I2_pos_of_mem hy
    exact ⟨a, ha⟩
  obtain ⟨m, hm, hmin⟩ : ∃ m : Nat, (f.history[m]? >>= Occurrence.event?) =
      some (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ∧ ∀ n < m,
        (f.history[n]? >>= Occurrence.event?) ≠ some (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) :=
    ⟨Nat.find hex, Nat.find_spec hex, fun n hn => Nat.find_min hex hn⟩
  have hnot : (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ∉ k23I2T f.history m := fun h => by
    obtain ⟨a, ha, he⟩ := k23I2_pos_of_mem h; exact hmin a ha he
  have hk0 : Trace.arrivals (k23I2T f.history m) (genAgent r 0 s) (c114 r 0) = 0 := by
    unfold Trace.arrivals
    rw [List.countP_eq_zero]
    intro y hy hyc
    simp only [decide_eq_true_eq] at hyc
    obtain ⟨b, hb, hbc⟩ := Option.map_eq_some_iff.1 hyc.2
    obtain ⟨t', -, rfl⟩ := hown y (k23I2T_sub _ _ y hy) b hb hbc
    obtain ⟨-, -, rfl⟩ := genAgent_inj hyc.1
    exact hnot hy
  have hsplit := k23I2_own5_split74 (E := E) (r := r) hs
  have hA : k23Own N r s (k23Mid N E r s) ++ [(genAgent r 0 s, ld72Ev r s)] <+:
      ownOf (genAgent r 0 s) (k23I2T f.history m) := by
    have hl : ownOf (genAgent r 0 s) (k23I2T f.history (m + 1)) <+: k23Own5 N E r s :=
      ((k23I2T_full _ _).filter _).trans hlinkRS
    rw [hsplit] at hl
    have hxA : (genAgent r 0 s, SyncCut.half ⟨r, [0]⟩ 128 0) ∉
        k23Own N r s (k23Mid N E r s) ++ [(genAgent r 0 s, ld72Ev r s)] := by
      simp [k23Own, k23Mid, hs, st68Tr, SyncCut.half, BlocksCut.half, BlocksCut.wordRelease, ld72Ev,
        BlocksCut.counter, SyncCut.phaseObject, BlocksCut.arrivalMode]
    have h1 := k23I_prefix_ge hl (by rw [k23I2_own_snoc hm]; simp) hxA
    rw [k23I2_own_snoc hm, List.prefix_concat_iff] at h1
    rcases h1 with h1 | h1
    · exact absurd (h1 ▸ List.mem_concat_self ..) hxA
    · exact h1
  have hld : (genAgent r 0 s, ld72Ev r s) ∈ k23I2T f.history m :=
    (List.mem_filter.1 (hA.subset (by simp))).1
  obtain ⟨j', hj'm, hj'⟩ := k23I2_pos_of_mem hld
  obtain ⟨o, ho, -, hp⟩ := genK23_prog_of_event plan env σ₀ run (by intro t' e; cases e) hj'
  exact ⟨m, j', hm, hk0, by rw [ho]; exact hp, hj'm⟩

/-- CANDIDATE. **`genK23I2_hb74` is not vacuous.** For every base environment whose regions are all
symmetric, there is a run of the `N = 2` launch on `k23Mem2`, from `sigNat (itrBool oneMem)`, that
satisfies together every premise of `genK23I2_hb74` at rank `r = 0`, thread `t = 1` (the arriving
thread) and thread `tx = 2` (the returning thread): `K23LinkB` of its trace, the first patched `74`
arrival of thread `(0, 0, 1)` at `ia` (no earlier arrival), an occurrence `i < ia` of it, the
patched `74` return of thread `(0, 0, 2)` at `jr`, and an occurrence `j > jr` of it. -/
theorem genK23S2_hb74_sat (e : Dist.Launch Unit) (hsym : K23Symm e) :
    ∃ sched f, Run (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1).initial (sigNat (itrBool oneMem))) sched f ∧
      K23LinkB 2 f.trace ∧
      ∃ ia jr i j : Nat,
        (f.history[ia]? >>= Occurrence.event?) = some (genAgent 0 0 1, SyncCut.half ⟨0, [0]⟩ 128 0) ∧
        Trace.arrivals (k23I2T f.history ia) (genAgent 0 0 1) (c114 0 0) = 0 ∧
        (f.history[jr]? >>= Occurrence.event?) = some (genAgent 0 0 2, SyncCut.half ⟨0, [0]⟩ 128 1) ∧
        (f.history[i]? >>= Occurrence.program?) = some (genAgent 0 0 1) ∧ i < ia ∧
        (f.history[j]? >>= Occurrence.program?) = some (genAgent 0 0 2) ∧ jr < j := by
  obtain ⟨sched, f, run, hC0, -, jr, j, hjj, hjr, hj⟩ := genK23Sm_run74 e hsym
  have hl := k23Sm_linkB hC0 2
  obtain ⟨ia, i, hia, hk, hi, hii⟩ := genK23S2_first74 k23N2Plan (k23N2Env e) k23Mem2 k23N2_hN k23N2_sizes
    (k23Plan_sat 2 1 1) (le_refl 2) (k23N2_roster_sat e k23Mem2) k23N2_sigOneRange run hl
    (r := 0) (s := 1) (tx := 2) (by norm_num) (by norm_num) (by norm_num) hjr
  exact ⟨sched, f, run, hl, ia, jr, i, j, hia, hk, hjr, hi, hii, hj, hjj⟩

/-- CANDIDATE. **`genK23I2_hb74` applied on that run**: the occurrence `i` of thread `(0, 0, 1)` before
its patched `74` arrival happens before (`HB`, at every cell) the occurrence `j` of thread
`(0, 0, 2)` after its patched `74` return. -/
theorem genK23S2_hb74_fires (e : Dist.Launch Unit) (hsym : K23Symm e) :
    ∃ sched f, Run (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1).initial (sigNat (itrBool oneMem))) sched f ∧
      ∃ i j : Nat, (f.history[i]? >>= Occurrence.program?) = some (genAgent 0 0 1) ∧
        (f.history[j]? >>= Occurrence.program?) = some (genAgent 0 0 2) ∧
        ∀ p, HB (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1) f.history p i j := by
  obtain ⟨sched, f, run, hl, ia, jr, i, j, hia, hk, hjr, hi, hii, hj, hjj⟩ := genK23S2_hb74_sat e hsym
  exact ⟨sched, f, run, i, j, hi, hj, fun p => genK23I2_hb74 k23N2Plan (k23N2Env e) k23Mem2 k23N2_hN
    k23N2_sizes (k23Plan_sat 2 1 1) (le_refl 2) (k23N2_roster_sat e k23Mem2) k23N2_sigOneRange run hl
    (r := 0) (t := 1) (tx := 2) (by norm_num) (by norm_num) (by norm_num) hia hk hjr hi hii hj hjj p⟩

/-! ## Axioms -/

#axiomsClean genK23S2_first74
#axiomsClean genK23S2_hb74_sat
#axiomsClean genK23S2_hb74_fires
#print axioms genK23S2_hb74_fires

end VeriTile.Bench.DeepEP.GeneratedK23
