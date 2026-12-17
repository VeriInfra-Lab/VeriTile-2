import VeriTile.Dist.FiniteRuns
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.dist.moe.moe_reduce_ar.Proofs.MultiRank

/-! #1939. Exact scheduler-choice bound for the signed parametric D5 `MultiRank` launch.

Sits beside the signed parametric D5 `MultiRank` rows (`multiRank_sound`,
`multiRank_can_complete_from_every_prefix`, `multiRank_implements_all`, `multiRank_completes`)
and beside the signed two-rank D5 step bounds (`ScaledStepBound.scaled_steps`,
`ScaledRawTransfer.scaledSource_steps`, `UnifiedStepBound.unified_step_bound`), without
implying or replacing them.

For every geometry `g : Geo` (`R ≥ 2`, `C ≥ 1`, `T ≥ 1`, `K ≥ 1`, `P ≥ 1`), every `Inputs g`,
every `ShmemReach`, every `CellWrites`, and every start state satisfying `ClearedFlags g init`:
- Every finite prefix `Run (repMultiRankLaunch g inp reach w) ... sched final` satisfies
  `sched.length ≤ g.R * g.C * (3 * g.K + 2) + g.R * (g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1))`.
- Every completed run has exact length equal to that bound, and a race-free completed run exists
  attaining it (so the bound is sharp).
- Every terminal prefix is `Complete` (via `CanCompleteFromEveryPrefix.complete_of_no_step`).

Each step is one scheduler choice (segment execution or event-group firing; no deliveries occur).
No fairness or hardware forward-progress premise is used. `g.T` does not appear in the bound
because each producer/consumer data segment processes all `g.T` tokens in one model segment. -/

namespace VeriTile.Bench.MoeReduceAR.MultiRank

open VeriTile.Dist
open private MultiRankInv MultiRankInv.pendingNil MultiRankInv.otherNone MultiRankInv.prodAt
  MultiRankInv.consAt MultiRankInv.histClass MultiRankInv.prodUniqueLast
  MultiRankInv.prodAllArrivedHasLast MultiRankInv.atProdReset
  multiRankInv_init multiRankInv_step consAt_inj rank_le_done
  from bench.dist.moe.moe_reduce_ar.Proofs.MultiRank

/-! ### Exact per-step remaining-work measure -/

/-- Exact remaining scheduler choices for one producer stage, excluding the per-`(r, ch)`
2-step bonus for the unique last producer that publishes and resets. -/
private def prodStepRem : ProdStage → Nat
  | .storeReady => 3
  | .cntWait => 2
  | .doneReady => 1
  | .doneNonLast => 0
  | .pubReady => 3
  | .pubWait => 2
  | .resetReady => 1
  | .doneLast => 0

/-- Exact remaining scheduler choices for all `g.K` producers on `(r, ch)`: the sum of
individual base steps plus `2` before any producer on `(r, ch)` elects itself last. -/
private def prodGroupRem {g : Geo} (pSt : Fin g.R → Fin g.C → Fin g.K → ProdStage)
    (r : Fin g.R) (ch : Fin g.C) : Nat :=
  (∑ k : Fin g.K, prodStepRem (pSt r ch k)) +
    if ∃ k : Fin g.K, (pSt r ch k).isLast = true then 0 else 2

/-- Total exact remaining scheduler choices across all producers. -/
private def exactProdRem {g : Geo} (pSt : Fin g.R → Fin g.C → Fin g.K → ProdStage) : Nat :=
  ∑ r : Fin g.R, ∑ ch : Fin g.C, prodGroupRem pSt r ch

/-- Linear step rank for a nonzero consumer CTA (`p ≠ pZero g`), which skips `consPublish`
and the `g.R` peer polls in every chunk (`10` steps per chunk plus `1` initial segment). -/
private def consNonZeroRank {g : Geo} : ConsStage g → Nat
  | .initReady => 0
  | .gemmWaitWait ch => 1 + 10 * ch.val + 0
  | .localRedReady ch => 1 + 10 * ch.val + 1
  | .preArrWait ch => 1 + 10 * ch.val + 2
  | .preWaitReady ch => 1 + 10 * ch.val + 3
  | .preWaitWait ch => 1 + 10 * ch.val + 4
  | .pubReady ch => 1 + 10 * ch.val + 5
  | .pubWait ch => 1 + 10 * ch.val + 5
  | .pollReady ch _ => 1 + 10 * ch.val + 5
  | .pollWait ch _ => 1 + 10 * ch.val + 5
  | .postArrReady ch => 1 + 10 * ch.val + 5
  | .postArrWait ch => 1 + 10 * ch.val + 6
  | .postWaitReady ch => 1 + 10 * ch.val + 7
  | .postWaitWait ch => 1 + 10 * ch.val + 8
  | .arReady ch => 1 + 10 * ch.val + 9
  | .done => 1 + 10 * g.C

private theorem consNonZeroRank_le_done {g : Geo} (st : ConsStage g) :
    consNonZeroRank st ≤ 1 + 10 * g.C := by
  cases st with
  | initReady | done => simp [consNonZeroRank]
  | gemmWaitWait ch | localRedReady ch | preArrWait ch | preWaitReady ch | preWaitWait ch
  | pubReady ch | pubWait ch | pollReady ch _ | pollWait ch _
  | postArrReady ch | postArrWait ch | postWaitReady ch | postWaitWait ch | arReady ch =>
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    simp only [consNonZeroRank]
    omega

/-- Exact remaining scheduler choices for one consumer CTA, distinguishing `p = pZero g`
from `p ≠ pZero g`. -/
private def consExactRem (g : Geo) (isZero : Bool) (st : ConsStage g) : Nat :=
  if isZero then 1 + g.C * chunkStride g - st.rank
  else 1 + 10 * g.C - consNonZeroRank st

/-- Total exact remaining scheduler choices across all consumers. -/
private def exactConsRem {g : Geo} (cSt : Fin g.R → Fin g.P → ConsStage g) : Nat :=
  ∑ r : Fin g.R, ∑ p : Fin g.P, consExactRem g (decide (p = pZero g)) (cSt r p)

/-- Combined exact remaining scheduler-choice measure for a reachable ghost state. -/
private def exactMeasure {g : Geo} (gh : Ghost g) : Nat :=
  exactProdRem gh.pSt + exactConsRem gh.cSt

/-! ### Initial value of `exactMeasure` -/

private theorem exactProdRem_init (g : Geo) :
    exactProdRem (initGhost g).pSt = g.R * g.C * (3 * g.K + 2) := by
  unfold exactProdRem prodGroupRem
  have hinner : ∀ (r : Fin g.R) (ch : Fin g.C),
      (∑ k : Fin g.K, prodStepRem ((initGhost g).pSt r ch k)) +
        (if ∃ k : Fin g.K, ((initGhost g).pSt r ch k).isLast = true then 0 else 2) =
      3 * g.K + 2 := by
    intro r ch
    simp [initGhost, prodStepRem, ProdStage.isLast, Nat.mul_comm]
  simp only [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  rw [Nat.mul_assoc]

private theorem exactConsRem_init (g : Geo) :
    exactConsRem (initGhost g).cSt = g.R * (g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1)) := by
  unfold exactConsRem
  have hrank : ∀ r : Fin g.R,
      ∑ p : Fin g.P, consExactRem g (decide (p = pZero g)) ((initGhost g).cSt r p) =
      g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1) := by
    intro r
    have hsplit : ∀ p : Fin g.P,
        consExactRem g (decide (p = pZero g)) ((initGhost g).cSt r p) =
        (10 * g.C + 1) + if p = pZero g then 2 * g.C * (g.R + 1) else 0 := by
      intro p
      by_cases hp : p = pZero g
      · simp only [hp, decide_true, ↓reduceIte, consExactRem, initGhost, ConsStage.rank,
          chunkStride, Nat.sub_zero]
        ring
      · simp only [hp, decide_false, Bool.false_eq_true, ↓reduceIte, consExactRem, initGhost,
          consNonZeroRank, Nat.sub_zero, Nat.add_zero]
        ring
    simp only [hsplit, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, smul_eq_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    ring
  simp only [hrank, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]

private theorem exactMeasure_init (g : Geo) :
    exactMeasure (initGhost g) =
      g.R * g.C * (3 * g.K + 2) + g.R * (g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1)) := by
  unfold exactMeasure
  rw [exactProdRem_init, exactConsRem_init]

/-! ### Exact stage determination and single-step decrement -/

private theorem prodReset_in_history_iff {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K) :
    gh.pSt r ch k = .doneLast ↔
      ∃ i : Nat, s.history[i]? = some (Occurrence.segment (prod g r ch k) ∅ {cntCell r.val ch.val}) := by
  constructor
  · intro h
    exact ⟨gh.iProdReset r ch, (MultiRankInv.atProdReset hi r ch k h).2⟩
  · rintro ⟨i, hget⟩
    have hcls := MultiRankInv.histClass hi i _ hget
    generalize hocc : Occurrence.segment (prod g r ch k) ∅ {cntCell r.val ch.val} = occ at hcls
    cases hcls with
    | emptySeg _ _ =>
      simp only [Occurrence.segment.injEq] at hocc
      have hmem : cntCell r.val ch.val ∈ (∅ : Set Addr) := by
        rw [← hocc.2.2]; exact Set.mem_singleton _
      exact hmem.elim
    | prodStore r' ch' k' _ =>
      simp only [Occurrence.segment.injEq] at hocc
      have hmem : cntCell r.val ch.val ∈
          ({ q | ∃ (t : Fin g.T) (p : Fin g.P),
            q = gemmCell g r'.val t.val k'.val ch'.val p.val } : Set Addr) := by
        rw [← hocc.2.2]; exact Set.mem_singleton _
      rcases hmem with ⟨t, p, heq⟩
      simp [cntCell, gemmCell] at heq
    | prodReset r' ch' k' hdl =>
      simp only [Occurrence.segment.injEq] at hocc
      obtain ⟨rfl, rfl, rfl⟩ := prod_inj hocc.1.symm
      exact hdl
    | consLocalRed r' p' ch' _ =>
      simp only [Occurrence.segment.injEq] at hocc
      exact (prod_ne_cons r ch k r' p' hocc.1).elim
    | consAR r' p' ch' _ =>
      simp only [Occurrence.segment.injEq] at hocc
      exact (prod_ne_cons r ch k r' p' hocc.1).elim
    | _ => cases hocc

private theorem fireGroup_history_append {P : Type} {l : Launch P} {a : Agent}
    {m final : Machine} {xs : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (fg : FireGroup l a m xs final vs) :
    ∃ tail, final.history = m.history ++ tail ∧
      ∀ o ∈ tail, ∃ x, o = .issued a x := by
  induction fg with
  | nil s => exact ⟨[], by simp, by simp⟩
  | @cons _ x _ _ _ _ _ _ _ _ _ _ _ ih =>
    obtain ⟨tail, hhist, hall⟩ := ih
    refine ⟨.issued a x :: tail, ?_, ?_⟩
    · simpa [List.append_assoc] using hhist
    · intro o ho
      rcases List.mem_cons.mp ho with rfl | hmem
      · exact ⟨x, rfl⟩
      · exact hall o hmem

private theorem prodAt_eq_of_eq_cur_and_doneLast {g : Geo}
    {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K}
    {cur : Option (Cursor (PC g))} {st₁ st₂ : ProdStage}
    (h1 : ProdAt g r ch k cur st₁) (h2 : ProdAt g r ch k cur st₂)
    (hdl : st₁ = .doneLast ↔ st₂ = .doneLast) :
    st₁ = st₂ := by
  cases st₁ <;> cases st₂ <;> simp only [ProdAt] at h1 h2
  all_goals first
    | rfl
    | (have hcontra := hdl.mp rfl; cases hcontra)
    | (have hcontra := hdl.mpr rfl; cases hcontra)
    | (rw [h1] at h2; cases h2)
    | (rw [h1] at h2
       simp only [Option.some.injEq, Cursor.waiting.injEq] at h2
       have hev := congrArg Emission.event h2.1
       simp [prodCounterEmit, prodPublishEmit, cntCell, gemmDoneCell] at hev)

private theorem history_has_prodReset_step_other {g : Geo} {inp : Inputs g}
    {reach : ShmemReach} {w : CellWrites} {s u : Config (PC g)} {a : Agent}
    (hs : step (repMultiRankLaunch g inp reach w) s (.agent a) u)
    {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K}
    (hne : prod g r ch k ≠ a) :
    (∃ i : Nat, u.history[i]? = some (Occurrence.segment (prod g r ch k) ∅ {cntCell r.val ch.val})) ↔
    (∃ i : Nat, s.history[i]? = some (Occurrence.segment (prod g r ch k) ∅ {cntCell r.val ch.val})) := by
  cases hs with
  | segment _ _ _ _ _ =>
    constructor
    · rintro ⟨i, hi⟩
      by_cases hlt : i < s.history.length
      · rw [List.getElem?_append_left hlt] at hi
        exact ⟨i, hi⟩
      · by_cases heq : i = s.history.length
        · subst heq
          rw [List.getElem?_append_right (le_refl _)] at hi
          simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq,
            Occurrence.segment.injEq] at hi
          exact (hne hi.1.symm).elim
        · have hgt : s.history.length + 1 ≤ i := by omega
          rw [List.getElem?_eq_none (by simp; omega)] at hi
          cases hi
    · rintro ⟨i, hi⟩
      have hlt : i < s.history.length := by
        by_contra hge
        rw [List.getElem?_eq_none (by omega)] at hi
        cases hi
      exact ⟨i, by rw [List.getElem?_append_left hlt]; exact hi⟩
  | fire _ _ fg =>
    obtain ⟨tail, hhist, hall⟩ := fireGroup_history_append fg
    constructor
    · rintro ⟨i, hi⟩
      rw [hhist] at hi
      by_cases hlt : i < s.history.length
      · rw [List.getElem?_append_left hlt] at hi
        exact ⟨i, hi⟩
      · rw [List.getElem?_append_right (by omega)] at hi
        have hmem : Occurrence.segment (prod g r ch k) ∅ {cntCell r.val ch.val} ∈ tail :=
          List.mem_of_getElem? hi
        obtain ⟨x, hx⟩ := hall _ hmem
        cases hx
    · rintro ⟨i, hi⟩
      have hlt : i < s.history.length := by
        by_contra hge
        rw [List.getElem?_eq_none (by omega)] at hi
        cases hi
      exact ⟨i, by rw [hhist, List.getElem?_append_left hlt]; exact hi⟩

private theorem prod_other_eq {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh gh' : Ghost g} {s u : Config (PC g)} {a : Agent}
    (hi : MultiRankInv g inp reach w init gh s)
    (hi' : MultiRankInv g inp reach w init gh' u)
    (hs : step (repMultiRankLaunch g inp reach w) s (.agent a) u)
    {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K}
    (hne : prod g r ch k ≠ a) :
    gh'.pSt r ch k = gh.pSt r ch k := by
  have hpc : u.pc (prod g r ch k) = s.pc (prod g r ch k) := by
    cases hs with
    | segment _ _ _ _ _ => exact Function.update_of_ne hne _ _
    | fire _ _ _ => exact Function.update_of_ne hne _ _
  have hdl : gh'.pSt r ch k = .doneLast ↔ gh.pSt r ch k = .doneLast := by
    rw [prodReset_in_history_iff hi' r ch k, prodReset_in_history_iff hi r ch k]
    exact history_has_prodReset_step_other hs hne
  have hu := MultiRankInv.prodAt hi' r ch k
  rw [hpc] at hu
  exact prodAt_eq_of_eq_cur_and_doneLast hu (MultiRankInv.prodAt hi r ch k) hdl

private theorem cons_other_eq {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh gh' : Ghost g} {s u : Config (PC g)} {a : Agent}
    (hi : MultiRankInv g inp reach w init gh s)
    (hi' : MultiRankInv g inp reach w init gh' u)
    (hs : step (repMultiRankLaunch g inp reach w) s (.agent a) u)
    {r : Fin g.R} {p : Fin g.P}
    (hne : cons g r p ≠ a) :
    gh'.cSt r p = gh.cSt r p := by
  have hpc : u.pc (cons g r p) = s.pc (cons g r p) := by
    cases hs with
    | segment _ _ _ _ _ => exact Function.update_of_ne hne _ _
    | fire _ _ _ => exact Function.update_of_ne hne _ _
  have hu := MultiRankInv.consAt hi' r p
  rw [hpc] at hu
  exact consAt_inj hu (MultiRankInv.consAt hi r p)

/-- Helper: replacing one summand in a `Fin n` sum where the new term is smaller by `1`
decreases the total sum by `1`. -/
private theorem sum_fin_dec_one {n : Nat} {f f' : Fin n → Nat} (i₀ : Fin n)
    (hother : ∀ i, i ≠ i₀ → f' i = f i)
    (hdec : f' i₀ + 1 = f i₀) :
    (∑ i : Fin n, f' i) + 1 = ∑ i : Fin n, f i := by
  have h1 := Finset.add_sum_erase Finset.univ f' (Finset.mem_univ i₀)
  have h2 := Finset.add_sum_erase Finset.univ f (Finset.mem_univ i₀)
  have heq : ∑ i ∈ Finset.univ.erase i₀, f' i = ∑ i ∈ Finset.univ.erase i₀, f i :=
    Finset.sum_congr rfl fun i hi => hother i (Finset.ne_of_mem_erase hi)
  omega

/-- One-step transition relation on `ProdStage` for a single stepping producer. -/
private inductive ProdStepRel : ProdStage → ProdStage → Prop where
  | store : ProdStepRel .storeReady .cntWait
  | cntNonLast : ProdStepRel .cntWait .doneReady
  | cntLast : ProdStepRel .cntWait .pubReady
  | finishNonLast : ProdStepRel .doneReady .doneNonLast
  | pubSeg : ProdStepRel .pubReady .pubWait
  | pubFire : ProdStepRel .pubWait .resetReady
  | finishLast : ProdStepRel .resetReady .doneLast

/-- A single producer step decreases `exactMeasure` by exactly `1`. -/
private theorem prod_step_exact {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s u : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r₀ : Fin g.R} {ch₀ : Fin g.C} {k₀ : Fin g.K}
    (hs : step (repMultiRankLaunch g inp reach w) s (.agent (prod g r₀ ch₀ k₀)) u) :
    ∃ gh', MultiRankInv g inp reach w init gh' u ∧ exactMeasure gh' + 1 = exactMeasure gh := by
  obtain ⟨gh', hi'⟩ := multiRankInv_step hi hs
  have hcons_eq : ∀ r p, gh'.cSt r p = gh.cSt r p :=
    fun r p => cons_other_eq hi hi' hs (prod_ne_cons r₀ ch₀ k₀ r p).symm
  have hprod_other : ∀ r ch k, ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) →
      gh'.pSt r ch k = gh.pSt r ch k := by
    intro r ch k hne
    exact prod_other_eq hi hi' hs (fun heq => hne (prod_inj heq))
  have hgroup_dec : prodGroupRem gh'.pSt r₀ ch₀ + 1 = prodGroupRem gh.pSt r₀ ch₀ := by
    have hk_other : ∀ k : Fin g.K, k ≠ k₀ → gh'.pSt r₀ ch₀ k = gh.pSt r₀ ch₀ k :=
      fun k hne => hprod_other r₀ ch₀ k (fun h => hne h.2.2)
    have hsum_split : ∀ (pSt : Fin g.R → Fin g.C → Fin g.K → ProdStage),
        ∑ k : Fin g.K, prodStepRem (pSt r₀ ch₀ k) =
        prodStepRem (pSt r₀ ch₀ k₀) + ∑ k ∈ Finset.univ.erase k₀, prodStepRem (pSt r₀ ch₀ k) :=
      fun pSt => (Finset.add_sum_erase Finset.univ (fun k => prodStepRem (pSt r₀ ch₀ k))
        (Finset.mem_univ k₀)).symm
    have herase_eq : ∑ k ∈ Finset.univ.erase k₀, prodStepRem (gh'.pSt r₀ ch₀ k) =
        ∑ k ∈ Finset.univ.erase k₀, prodStepRem (gh.pSt r₀ ch₀ k) :=
      Finset.sum_congr rfl fun k hk => by rw [hk_other k (Finset.ne_of_mem_erase hk)]
    have hstep_st : ProdStepRel (gh.pSt r₀ ch₀ k₀) (gh'.pSt r₀ ch₀ k₀) := by
      have hs0 := MultiRankInv.prodAt hi r₀ ch₀ k₀
      have hu0 := MultiRankInv.prodAt hi' r₀ ch₀ k₀
      cases hs with
      | @segment _ pc seg mem atPC hsegDef _ _ _ =>
        dsimp only at hu0
        rw [Function.update_self] at hu0
        rw [atPC] at hs0
        cases h2 : gh.pSt r₀ ch₀ k₀ <;> rw [h2] at hs0 <;> simp [ProdAt] at hs0
        · subst hs0
          simp only [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, ↓reduceIte,
            Next.cursor, repCfg] at hu0
          have hst' : gh'.pSt r₀ ch₀ k₀ = .cntWait :=
            prodAt_eq_of_eq_cur_and_doneLast hu0 rfl (by
              constructor
              · intro h; rw [h] at hu0; simp [ProdAt] at hu0
              · intro h; cases h)
          rw [hst']; exact .store
        · subst hs0
          simp only [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg,
            Next.cursor] at hu0
          have hnotLast : gh'.pSt r₀ ch₀ k₀ ≠ .doneLast := by
            intro hdl
            obtain ⟨i, hget⟩ := (prodReset_in_history_iff hi' r₀ ch₀ k₀).mp hdl
            by_cases hlt : i < s.history.length
            · rw [List.getElem?_append_left hlt] at hget
              have hdl0 := (prodReset_in_history_iff hi r₀ ch₀ k₀).mpr ⟨i, hget⟩
              rw [h2] at hdl0; cases hdl0
            · by_cases heq : i = s.history.length
              · subst heq
                rw [List.getElem?_append_right (le_refl _)] at hget
                simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq,
                  Occurrence.segment.injEq] at hget
                subst hsegDef
                simp only [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg,
                  emptySeg] at hget
                have hmem : cntCell r₀.val ch₀.val ∈ (∅ : Set Addr) := by
                  rw [hget.2.2]; exact Set.mem_singleton _
                exact hmem.elim
              · rw [List.getElem?_eq_none (by simp; omega)] at hget
                cases hget
          have hst' : gh'.pSt r₀ ch₀ k₀ = .doneNonLast := by
            cases h3 : gh'.pSt r₀ ch₀ k₀ <;> rw [h3] at hu0 hnotLast <;> simp [ProdAt] at hu0
            exact (hnotLast rfl).elim
          rw [hst']; exact .finishNonLast
        · subst hs0
          simp only [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg,
            Next.cursor] at hu0
          have hst' : gh'.pSt r₀ ch₀ k₀ = .pubWait :=
            prodAt_eq_of_eq_cur_and_doneLast hu0 rfl (by
              constructor
              · intro h; rw [h] at hu0; simp [ProdAt] at hu0
              · intro h; cases h)
          rw [hst']; exact .pubSeg
        · subst hs0
          simp only [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg,
            Next.cursor] at hu0
          have hdl' : gh'.pSt r₀ ch₀ k₀ = .doneLast := by
            apply (prodReset_in_history_iff hi' r₀ ch₀ k₀).mpr
            refine ⟨s.history.length, ?_⟩
            rw [List.getElem?_append_right (le_refl _)]
            subst hsegDef
            simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_prod, prodProg, prodResetSeg]
          rw [hdl']; exact .finishLast
      | @fire _ _ _ _ _ values atPC _ _ =>
        dsimp only at hu0
        rw [Function.update_self] at hu0
        rw [atPC] at hs0
        cases h2 : gh.pSt r₀ ch₀ k₀ <;> rw [h2] at hs0 <;> simp [ProdAt] at hs0
        · rcases hs0 with ⟨rfl, rfl, rfl⟩
          cases hhd : values.head? with
          | none =>
            simp only [hhd] at hu0
            have hst' : gh'.pSt r₀ ch₀ k₀ = .doneReady :=
              prodAt_eq_of_eq_cur_and_doneLast hu0 rfl (by
                constructor
                · intro h; rw [h] at hu0; simp [ProdAt] at hu0
                · intro h; cases h)
            rw [hst']; exact .cntNonLast
          | some oc =>
            cases oc with
            | none =>
              simp only [hhd] at hu0
              have hst' : gh'.pSt r₀ ch₀ k₀ = .doneReady :=
                prodAt_eq_of_eq_cur_and_doneLast hu0 rfl (by
                  constructor
                  · intro h; rw [h] at hu0; simp [ProdAt] at hu0
                  · intro h; cases h)
              rw [hst']; exact .cntNonLast
            | some c =>
              by_cases hlast : c.readAs .nat = some (g.K - 1)
              · simp only [hhd, hlast, ↓reduceIte] at hu0
                have hst' : gh'.pSt r₀ ch₀ k₀ = .pubReady :=
                  prodAt_eq_of_eq_cur_and_doneLast hu0 rfl (by
                    constructor
                    · intro h; rw [h] at hu0; simp [ProdAt] at hu0
                    · intro h; cases h)
                rw [hst']; exact .cntLast
              · simp only [hhd, hlast, ↓reduceIte] at hu0
                have hst' : gh'.pSt r₀ ch₀ k₀ = .doneReady :=
                  prodAt_eq_of_eq_cur_and_doneLast hu0 rfl (by
                    constructor
                    · intro h; rw [h] at hu0; simp [ProdAt] at hu0
                    · intro h; cases h)
                rw [hst']; exact .cntNonLast
        · rcases hs0 with ⟨rfl, rfl, rfl⟩
          have hst' : gh'.pSt r₀ ch₀ k₀ = .resetReady :=
            prodAt_eq_of_eq_cur_and_doneLast hu0 rfl (by
              constructor
              · intro h; rw [h] at hu0; simp [ProdAt] at hu0
              · intro h; cases h)
          rw [hst']; exact .pubFire
    unfold prodGroupRem
    rw [hsum_split gh'.pSt, hsum_split gh.pSt, herase_eq]
    generalize h1 : gh.pSt r₀ ch₀ k₀ = st1 at hstep_st
    generalize h2 : gh'.pSt r₀ ch₀ k₀ = st2 at hstep_st
    cases hstep_st with
    | store | cntNonLast | finishNonLast =>
      have hequiv : (∃ k, (gh'.pSt r₀ ch₀ k).isLast = true) ↔
          (∃ k, (gh.pSt r₀ ch₀ k).isLast = true) := by
        constructor <;> rintro ⟨k, hk⟩
        · by_cases heq : k = k₀
          · subst heq; simp [h2, ProdStage.isLast] at hk
          · exact ⟨k, by rw [← hk_other k heq]; exact hk⟩
        · by_cases heq : k = k₀
          · subst heq; simp [h1, ProdStage.isLast] at hk
          · exact ⟨k, by rw [hk_other k heq]; exact hk⟩
      simp [h1, h2, prodStepRem, hequiv]; omega
    | cntLast =>
      have hhas' : ∃ k, (gh'.pSt r₀ ch₀ k).isLast = true :=
        ⟨k₀, by simp [h2, ProdStage.isLast]⟩
      have hno : ¬ ∃ k, (gh.pSt r₀ ch₀ k).isLast = true := by
        rintro ⟨k, hk⟩
        by_cases heq : k = k₀
        · subst heq; simp [h1, ProdStage.isLast] at hk
        · have hk' : (gh'.pSt r₀ ch₀ k).isLast = true := by rw [hk_other k heq]; exact hk
          exact heq (MultiRankInv.prodUniqueLast hi' r₀ ch₀ k k₀ hk' (by simp [h2, ProdStage.isLast]))
      simp [h1, h2, prodStepRem, hhas', hno]; omega
    | pubSeg | pubFire | finishLast =>
      have hhas : ∃ k, (gh.pSt r₀ ch₀ k).isLast = true := ⟨k₀, by simp [h1, ProdStage.isLast]⟩
      have hhas' : ∃ k, (gh'.pSt r₀ ch₀ k).isLast = true := ⟨k₀, by simp [h2, ProdStage.isLast]⟩
      simp [h1, h2, prodStepRem, hhas, hhas']; omega
  refine ⟨gh', hi', ?_⟩
  unfold exactMeasure exactProdRem exactConsRem
  have hcEq : (∑ r : Fin g.R, ∑ p : Fin g.P, consExactRem g (decide (p = pZero g)) (gh'.cSt r p)) =
      (∑ r : Fin g.R, ∑ p : Fin g.P, consExactRem g (decide (p = pZero g)) (gh.cSt r p)) :=
    Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p _ => by rw [hcons_eq r p]
  have hpDec : (∑ r : Fin g.R, ∑ ch : Fin g.C, prodGroupRem gh'.pSt r ch) + 1 =
      ∑ r : Fin g.R, ∑ ch : Fin g.C, prodGroupRem gh.pSt r ch := by
    refine sum_fin_dec_one r₀ (fun r hr => ?_) (sum_fin_dec_one ch₀ (fun ch hch => ?_) hgroup_dec)
    · refine Finset.sum_congr rfl fun ch _ => ?_
      unfold prodGroupRem
      have hall : ∀ k, gh'.pSt r ch k = gh.pSt r ch k :=
        fun k => hprod_other r ch k (fun h => hr h.1)
      simp only [hall]
    · unfold prodGroupRem
      have hall : ∀ k, gh'.pSt r₀ ch k = gh.pSt r₀ ch k :=
        fun k => hprod_other r₀ ch k (fun h => hch h.2.1)
      simp only [hall]
  omega

/-- A single consumer step decreases `exactMeasure` by exactly `1`. -/
private theorem cons_step_exact {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s u : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh s)
    {r₀ : Fin g.R} {p₀ : Fin g.P}
    (hs : step (repMultiRankLaunch g inp reach w) s (.agent (cons g r₀ p₀)) u) :
    ∃ gh', MultiRankInv g inp reach w init gh' u ∧ exactMeasure gh' + 1 = exactMeasure gh := by
  obtain ⟨gh', hi'⟩ := multiRankInv_step hi hs
  have hprod_eq : ∀ r ch k, gh'.pSt r ch k = gh.pSt r ch k :=
    fun r ch k => prod_other_eq hi hi' hs (prod_ne_cons r ch k r₀ p₀)
  have hcons_other : ∀ r p, ¬ (r = r₀ ∧ p = p₀) → gh'.cSt r p = gh.cSt r p := by
    intro r p hne
    exact cons_other_eq hi hi' hs (fun heq => hne (cons_inj heq))
  have hcons_dec :
      consExactRem g (decide (p₀ = pZero g)) (gh'.cSt r₀ p₀) + 1 =
      consExactRem g (decide (p₀ = pZero g)) (gh.cSt r₀ p₀) := by
    have hs0 := MultiRankInv.consAt hi r₀ p₀
    have hu0 := MultiRankInv.consAt hi' r₀ p₀
    have hR2 := g.hR
    have hle1 : (gh'.cSt r₀ p₀).rank ≤ 1 + g.C * chunkStride g := rank_le_done _
    have hle2 : consNonZeroRank (gh'.cSt r₀ p₀) ≤ 1 + 10 * g.C := consNonZeroRank_le_done _
    cases hs with
    | segment atPC _ _ _ _ =>
      dsimp only at hu0
      rw [Function.update_self] at hu0
      rw [atPC] at hs0
      cases h2 : gh.cSt r₀ p₀ with
      | initReady =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor] at hu0
        have heq := consAt_inj hu0 (st₂ := .gemmWaitWait (chZero g)) rfl
        rw [heq] at hle1 hle2 ⊢
        by_cases hp : p₀ = pZero g <;>
          simp [consExactRem, hp, ConsStage.rank, consNonZeroRank, chZero] at hle1 hle2 ⊢ <;> omega
      | localRedReady ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor,
          repCfg] at hu0
        have heq := consAt_inj hu0 (st₂ := .preArrWait ch) rfl
        rw [heq] at hle1 hle2 ⊢
        by_cases hp : p₀ = pZero g <;>
          simp [consExactRem, hp, ConsStage.rank, consNonZeroRank] at hle1 hle2 ⊢ <;> omega
      | preWaitReady ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor] at hu0
        have heq := consAt_inj hu0 (st₂ := .preWaitWait ch) rfl
        rw [heq] at hle1 hle2 ⊢
        by_cases hp : p₀ = pZero g <;>
          simp [consExactRem, hp, ConsStage.rank, consNonZeroRank] at hle1 hle2 ⊢ <;> omega
      | pubReady ch =>
        rw [h2] at hs0; rcases hs0 with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor,
          effPollLimit, repCfg, show 0 < g.R by omega] at hu0
        have heq := consAt_inj hu0 (st₂ := .pubWait ch) ⟨rfl, rfl⟩
        rw [heq] at hle1 ⊢
        simp [consExactRem, ConsStage.rank] at hle1 ⊢; omega
      | pollReady ch peer =>
        rw [h2] at hs0; rcases hs0 with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor,
          effPollLimit, repCfg] at hu0
        have heq := consAt_inj hu0 (st₂ := .pollWait ch peer) ⟨rfl, rfl⟩
        rw [heq] at hle1 ⊢
        simp [consExactRem, ConsStage.rank] at hle1 ⊢; omega
      | postArrReady ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor,
          repCfg] at hu0
        have heq := consAt_inj hu0 (st₂ := .postArrWait ch) rfl
        rw [heq] at hle1 hle2 ⊢
        by_cases hp : p₀ = pZero g <;>
          simp [consExactRem, hp, ConsStage.rank, consNonZeroRank] at hle1 hle2 ⊢ <;> omega
      | postWaitReady ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor] at hu0
        have heq := consAt_inj hu0 (st₂ := .postWaitWait ch) rfl
        rw [heq] at hle1 hle2 ⊢
        by_cases hp : p₀ = pZero g <;>
          simp [consExactRem, hp, ConsStage.rank, consNonZeroRank] at hle1 hle2 ⊢ <;> omega
      | arReady ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        simp [repMultiRankLaunch, multiRankLaunch, decodeAgent_cons, consProg, Next.cursor] at hu0
        by_cases hn : ch.val + 1 < g.C
        · simp [hn] at hu0
          have heq := consAt_inj hu0 (st₂ := .gemmWaitWait ⟨ch.val + 1, hn⟩) rfl
          rw [heq] at hle1 hle2 ⊢
          by_cases hp : p₀ = pZero g <;>
            simp [consExactRem, hp, ConsStage.rank, consNonZeroRank, Nat.add_mul,
              chunkStride] at hle1 hle2 ⊢ <;> omega
        · simp [hn] at hu0
          have heq := consAt_inj hu0 (st₂ := .done) rfl
          have hch_eq : ch.val + 1 = g.C := by have := ch.isLt; omega
          rw [heq] at hle1 hle2 ⊢
          by_cases hp : p₀ = pZero g <;>
            simp [consExactRem, hp, ConsStage.rank, consNonZeroRank, ← hch_eq, Nat.add_mul,
              chunkStride] at hle1 hle2 ⊢ <;> omega
      | gemmWaitWait _ | preArrWait _ | preWaitWait _ | pubWait _ | pollWait _ _
      | postArrWait _ | postWaitWait _ | done =>
        rw [h2] at hs0; simp [ConsAt] at hs0
    | fire atPC _ _ =>
      dsimp only at hu0
      rw [Function.update_self] at hu0
      rw [atPC] at hs0
      cases h2 : gh.cSt r₀ p₀ with
      | gemmWaitWait ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        have heq := consAt_inj hu0 (st₂ := .localRedReady ch) rfl
        rw [heq] at hle1 hle2 ⊢
        by_cases hp : p₀ = pZero g <;>
          simp [consExactRem, hp, ConsStage.rank, consNonZeroRank] at hle1 hle2 ⊢ <;> omega
      | preArrWait ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        have heq := consAt_inj hu0 (st₂ := .preWaitReady ch) rfl
        rw [heq] at hle1 hle2 ⊢
        by_cases hp : p₀ = pZero g <;>
          simp [consExactRem, hp, ConsStage.rank, consNonZeroRank] at hle1 hle2 ⊢ <;> omega
      | preWaitWait ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        by_cases hp0 : p₀ = pZero g
        · have heq := consAt_inj hu0 (st₂ := .pubReady ch) (by simp [ConsAt, hp0])
          rw [heq] at hle1 ⊢
          simp [consExactRem, hp0, ConsStage.rank] at hle1 ⊢; omega
        · have heq := consAt_inj hu0 (st₂ := .postArrReady ch) (by simp [ConsAt, hp0])
          rw [heq] at hle2 ⊢
          simp [consExactRem, hp0, consNonZeroRank] at hle2 ⊢; omega
      | pubWait ch =>
        rw [h2] at hs0; rcases hs0 with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
        have heq := consAt_inj hu0 (st₂ := .pollReady ch (rZero g)) ⟨rfl, rfl⟩
        rw [heq] at hle1 ⊢
        simp [consExactRem, ConsStage.rank, rZero] at hle1 ⊢; omega
      | pollWait ch peer =>
        rw [h2] at hs0; rcases hs0 with ⟨rfl, hcur_eq⟩; cases Option.some.inj hcur_eq
        by_cases hn : peer.val + 1 < g.R
        · have heq := consAt_inj hu0 (st₂ := .pollReady ch ⟨peer.val + 1, hn⟩)
            ⟨rfl, by simp [hn]⟩
          rw [heq] at hle1 ⊢
          simp [consExactRem, ConsStage.rank] at hle1 ⊢; omega
        · have heq := consAt_inj hu0 (st₂ := .postArrReady ch) (by simp [ConsAt, hn])
          have hpe : peer.val + 1 = g.R := by have := peer.isLt; omega
          rw [heq] at hle1 ⊢
          simp [consExactRem, ConsStage.rank] at hle1 ⊢; omega
      | postArrWait ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        have heq := consAt_inj hu0 (st₂ := .postWaitReady ch) rfl
        rw [heq] at hle1 hle2 ⊢
        by_cases hp : p₀ = pZero g <;>
          simp [consExactRem, hp, ConsStage.rank, consNonZeroRank] at hle1 hle2 ⊢ <;> omega
      | postWaitWait ch =>
        rw [h2] at hs0; cases Option.some.inj hs0
        have heq := consAt_inj hu0 (st₂ := .arReady ch) rfl
        rw [heq] at hle1 hle2 ⊢
        by_cases hp : p₀ = pZero g <;>
          simp [consExactRem, hp, ConsStage.rank, consNonZeroRank] at hle1 hle2 ⊢ <;> omega
      | initReady | localRedReady _ | preWaitReady _ | pubReady _ | pollReady _ _
      | postArrReady _ | postWaitReady _ | arReady _ | done =>
        rw [h2] at hs0; simp [ConsAt] at hs0
  refine ⟨gh', hi', ?_⟩
  unfold exactMeasure exactProdRem exactConsRem
  have hpEq : (∑ r : Fin g.R, ∑ ch : Fin g.C, prodGroupRem gh'.pSt r ch) =
      ∑ r : Fin g.R, ∑ ch : Fin g.C, prodGroupRem gh.pSt r ch := by
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch _ => ?_
    unfold prodGroupRem
    simp only [hprod_eq]
  have hcDec : (∑ r : Fin g.R, ∑ p : Fin g.P, consExactRem g (decide (p = pZero g)) (gh'.cSt r p)) + 1 =
      ∑ r : Fin g.R, ∑ p : Fin g.P, consExactRem g (decide (p = pZero g)) (gh.cSt r p) := by
    refine sum_fin_dec_one r₀ (fun r hr => ?_) (sum_fin_dec_one p₀ (fun p hp => ?_) hcons_dec)
    · refine Finset.sum_congr rfl fun p _ => ?_
      rw [hcons_other r p (fun h => hr h.1)]
    · rw [hcons_other r₀ p (fun h => hp h.2)]
  omega

/-- Every single step of `repMultiRankLaunch` from a `MultiRankInv` configuration preserves
`MultiRankInv` and decrements `exactMeasure` by exactly `1`. -/
private theorem multiRank_step_exact {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {s u : Config (PC g)} {c : Choice}
    (hi : MultiRankInv g inp reach w init gh s)
    (hs : step (repMultiRankLaunch g inp reach w) s c u) :
    ∃ gh', MultiRankInv g inp reach w init gh' u ∧ exactMeasure gh' + 1 = exactMeasure gh := by
  cases hs with
  | deliver hout => simp [MultiRankInv.pendingNil hi] at hout
  | @segment a pc seg mem atPC hsegDef hown hacc hrun =>
    cases hdec : decodeAgent g a with
    | none => simp [MultiRankInv.otherNone hi a hdec] at atPC
    | some res =>
      rcases res with ⟨r₀, p₀⟩ | ⟨r₀, ch₀, k₀⟩
      · have ha : a = cons g r₀ p₀ := (decodeAgent_eq_inl_iff g a r₀ p₀).mp hdec
        subst ha
        exact cons_step_exact hi (step.segment atPC hsegDef hown hacc hrun)
      · have ha : a = prod g r₀ ch₀ k₀ := (decodeAgent_eq_inr_iff g a r₀ ch₀ k₀).mp hdec
        subst ha
        exact prod_step_exact hi (step.segment atPC hsegDef hown hacc hrun)
  | @fire a h t k final vs atPC hown fg =>
    cases hdec : decodeAgent g a with
    | none => simp [MultiRankInv.otherNone hi a hdec] at atPC
    | some res =>
      rcases res with ⟨r₀, p₀⟩ | ⟨r₀, ch₀, k₀⟩
      · have ha : a = cons g r₀ p₀ := (decodeAgent_eq_inl_iff g a r₀ p₀).mp hdec
        subst ha
        exact cons_step_exact hi (step.fire atPC hown fg)
      · have ha : a = prod g r₀ ch₀ k₀ := (decodeAgent_eq_inr_iff g a r₀ ch₀ k₀).mp hdec
        subst ha
        exact prod_step_exact hi (step.fire atPC hown fg)

private theorem exactMeasure_run {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {s final : Config (PC g)} {sched : Schedule}
    {gh : Ghost g}
    (hi : MultiRankInv g inp reach w init gh s)
    (hrun : Run (repMultiRankLaunch g inp reach w) s sched final) :
    ∃ gh', MultiRankInv g inp reach w init gh' final ∧
      sched.length + exactMeasure gh' = exactMeasure gh := by
  induction hrun generalizing gh with
  | nil => exact ⟨gh, hi, by simp⟩
  | cons hstep _ ih =>
    obtain ⟨gh₁, hi₁, hdec⟩ := multiRank_step_exact hi hstep
    obtain ⟨gh', hi', hsum⟩ := ih hi₁
    exact ⟨gh', hi', by simp only [List.length_cons]; omega⟩

private theorem exactMeasure_complete {g : Geo} {inp : Inputs g} {reach : ShmemReach}
    {w : CellWrites} {init : DistState} {gh : Ghost g} {final : Config (PC g)}
    (hi : MultiRankInv g inp reach w init gh final)
    (hcomp : Complete final) :
    exactMeasure gh = 0 := by
  have hprod_fin : ∀ r ch k, gh.pSt r ch k = .doneNonLast ∨ gh.pSt r ch k = .doneLast := by
    intro r ch k
    have hnone := hcomp.1 (prod g r ch k)
    have hp := MultiRankInv.prodAt hi r ch k; rw [hnone] at hp
    cases h : gh.pSt r ch k <;> simp [h, ProdAt] at hp ⊢
  have hcons_fin : ∀ r p, gh.cSt r p = .done := by
    intro r p
    have hnone := hcomp.1 (cons g r p)
    have hc := MultiRankInv.consAt hi r p; rw [hnone] at hc
    cases h : gh.cSt r p <;> simp [h, ConsAt] at hc ⊢
  have hpZero : exactProdRem gh.pSt = 0 := by
    unfold exactProdRem prodGroupRem
    refine Finset.sum_eq_zero fun r _ => Finset.sum_eq_zero fun ch _ => ?_
    have hallCnt : ∀ k, (gh.pSt r ch k).passedCnt = true := by
      intro k; rcases hprod_fin r ch k with h | h <;> simp [h, ProdStage.passedCnt]
    have hhasLast : ∃ k, (gh.pSt r ch k).isLast = true := MultiRankInv.prodAllArrivedHasLast hi r ch hallCnt
    have hsum0 : ∑ k : Fin g.K, prodStepRem (gh.pSt r ch k) = 0 :=
      Finset.sum_eq_zero fun k _ => by
        rcases hprod_fin r ch k with h | h <;> simp [h, prodStepRem]
    simp [hsum0, hhasLast]
  have hcZero : exactConsRem gh.cSt = 0 := by
    unfold exactConsRem
    refine Finset.sum_eq_zero fun r _ => Finset.sum_eq_zero fun p _ => ?_
    rw [hcons_fin r p]
    by_cases hp : p = pZero g <;> simp [consExactRem, hp, ConsStage.rank, consNonZeroRank]
  unfold exactMeasure
  omega

/-! ### Main theorems -/

/-- Exact run-length upper bound for every finite execution of the signed parametric D5
`MultiRank` launch (`repMultiRankLaunch`) over arbitrary `g : Geo` (`R ≥ 2`, `C ≥ 1`,
`T ≥ 1`, `K ≥ 1`, `P ≥ 1`), every `Inputs g`, every `ShmemReach`, every `CellWrites`,
and every start state satisfying `ClearedFlags g init`.

Each `(r, ch)` producer group takes at most `3 * g.K + 2` choices (`5` for the elected last
producer that publishes and resets, `3` for each of the remaining `g.K - 1`). Each rank's `g.P`
consumers take at most `g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1)` choices (`1 + g.C * (12 + 2 * g.R)`
for elected CTA `0` including publication and `g.R` peer polls per chunk, and `10 * g.C + 1` for each
of the remaining `g.P - 1` CTAs). No fairness or hardware progress premise is used. -/
theorem multiRank_step_bound (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repMultiRankLaunch g inp reach w)
      ((repMultiRankLaunch g inp reach w).initial init) sched final) :
    sched.length ≤
      g.R * g.C * (3 * g.K + 2) + g.R * (g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1)) := by
  let I : Config (PC g) → Nat → Prop :=
    fun s n => ∃ gh, MultiRankInv g inp reach w init gh s ∧ exactMeasure gh = n
  refine Run.length_le_of_decreasing I ?_ hrun ⟨initGhost g, multiRankInv_init inp reach w hclr,
    exactMeasure_init g⟩
  rintro s n c u ⟨gh, hi, rfl⟩ hs
  obtain ⟨gh', hi', hdec⟩ := multiRank_step_exact hi hs
  exact ⟨exactMeasure gh', by omega, gh', hi', rfl⟩

/-- Exact length of every completed run of `repMultiRankLaunch`: every completed schedule
has length identically equal to the upper bound of `multiRank_step_bound`. -/
theorem multiRank_complete_steps (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repMultiRankLaunch g inp reach w)
      ((repMultiRankLaunch g inp reach w).initial init) sched final)
    (hcomp : Complete final) :
    sched.length =
      g.R * g.C * (3 * g.K + 2) + g.R * (g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1)) := by
  obtain ⟨gh', hi', hsum⟩ := exactMeasure_run (multiRankInv_init inp reach w hclr) hrun
  have h0 := exactMeasure_complete hi' hcomp
  rw [h0, Nat.add_zero, exactMeasure_init] at hsum
  exact hsum

/-- Sharpness witness: from any `ClearedFlags g init` state, there exists a completed race-free
run whose schedule length attains the exact bound (so no smaller bound holds). -/
theorem multiRank_step_bound_sharp (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    ∃ sched final,
      Run (repMultiRankLaunch g inp reach w)
        ((repMultiRankLaunch g inp reach w).initial init) sched final ∧
      Complete final ∧
      sched.length =
        g.R * g.C * (3 * g.K + 2) + g.R * (g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1)) := by
  obtain ⟨sched, final, hrun, hcomp, _⟩ := multiRank_completes g inp reach w hclr
  exact ⟨sched, final, hrun, hcomp, multiRank_complete_steps g inp reach w hclr hrun hcomp⟩

/-- Every terminal finite prefix of `repMultiRankLaunch` is already `Complete`
(via `VeriTile.Dist.CanCompleteFromEveryPrefix.complete_of_no_step`). -/
theorem multiRank_complete_of_no_step (g : Geo) (inp : Inputs g) (reach : ShmemReach)
    (w : CellWrites) {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repMultiRankLaunch g inp reach w)
      ((repMultiRankLaunch g inp reach w).initial init) sched final)
    (hterm : ∀ c next, ¬ step (repMultiRankLaunch g inp reach w) final c next) :
    Complete final :=
  CanCompleteFromEveryPrefix.complete_of_no_step
    (multiRank_can_complete_from_every_prefix g inp reach w hclr) hrun hterm

/-! ### Axiom hygiene & pinned trust-assumption checks -/

#axiomsClean multiRank_step_bound
#axiomsClean multiRank_complete_steps
#axiomsClean multiRank_step_bound_sharp
#axiomsClean multiRank_complete_of_no_step

/--
info: Trust assumptions used by multiRank_step_bound:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_step_bound

/--
info: Trust assumptions used by multiRank_complete_steps:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_complete_steps

/--
info: Trust assumptions used by multiRank_step_bound_sharp:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_step_bound_sharp

/--
info: Trust assumptions used by multiRank_complete_of_no_step:
  none
-/
#guard_msgs in
#print_trust_assumptions multiRank_complete_of_no_step

end VeriTile.Bench.MoeReduceAR.MultiRank

#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound ⊆
  [VeriTile.Bench.MoeReduceAR.MultiRank.ClearedFlags, VeriTile.Bench.MoeReduceAR.MultiRank.Geo,
   VeriTile.Bench.MoeReduceAR.MultiRank.Geo.R, VeriTile.Bench.MoeReduceAR.MultiRank.Geo.C,
   VeriTile.Bench.MoeReduceAR.MultiRank.Geo.K, VeriTile.Bench.MoeReduceAR.MultiRank.Geo.P,
   VeriTile.Bench.MoeReduceAR.MultiRank.Inputs, VeriTile.Bench.MoeReduceAR.MultiRank.PC,
   VeriTile.Bench.MoeReduceAR.MultiRank.repMultiRankLaunch, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Choice, VeriTile.Dist.Config, VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Run, VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach]
