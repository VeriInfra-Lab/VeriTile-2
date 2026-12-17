import bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadStep
import VeriTile.Dist.Assumptions
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1968: Per-Thread Parametric Ring `RoundEdge`, `DRF`, `¬ Fault`, `Safe`

Proves the intra-CTA `RoundEdge` bridge (`ctaRoundEdge_hb`, zero `CountingEdge`s, zero trust
assumptions), counter RMW uniqueness (`prodCntRmw_unique`, `rsCntRmw_unique`), full
intra-CTA + cross-rank data-race freedom (`ringPTGeom_drf` under A21 + A22 only),
fault absence (`ringPTGeom_no_fault`, zero trust assumptions), and `Safe` (`ringPTGeom_safe`,
A21 + A22) for `ringPTGeomLaunch` at **arbitrary** `G : D4Geom` and `T ≥ 2`.

Sits **beside** the six unchanged signed D4 rows and signed `OtherGeom*` rows `303–310`.
-/

namespace VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeom.D4Geom
open scoped BigOperators

noncomputable section

/-! ## 1. Trace Hygiene and `RoundEdge` Bridge (`ctaRoundEdge_hb`) -/

theorem ptGeomInv_no_initiate {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals s₀ c ps rs} (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs) :
    ∀ a tr, (a, Event.initiate tr) ∉ c.trace := by
  intro a tr hmem
  obtain ⟨o, ho, hev⟩ := List.mem_filterMap.mp hmem
  obtain ⟨i, hi, hoeq⟩ := List.mem_iff_getElem.mp ho
  have hcls := inv.histClass i c.history[i] (List.getElem?_eq_getElem hi)
  rw [hoeq] at hcls
  rcases hcls with
    ⟨_, _, _, rfl⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ |
    ⟨_, _, _, _, rfl, _⟩ | ⟨_, _, _, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, _, _, rfl⟩ |
    ⟨_, _, _, _, _, rfl, _⟩ | ⟨_, _, _, _, rfl, _⟩ | ⟨_, _, rfl⟩ | ⟨_, _, _, _, rfl, _⟩ |
    ⟨_, rfl⟩ <;>
    simp [Occurrence.event?, cntRmwEm, flagSetEm, waitFlagEm, waitSigEm, barArrEm, barWaitEm,
      rsCntRmwEm, fenceEm, sigSetEm] at hev

theorem ptGeomInv_no_inFlight {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals s₀ c ps rs} (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs) (p : Addr) :
    ¬ InFlight c.trace p := by
  intro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have h0 : c.trace.countP (fun x => x.2 = .initiate t) = 0 :=
    List.countP_eq_zero.mpr (fun x hx => by
      simp; intro he; exact ptGeomInv_no_initiate inv x.1 t (he ▸ hx))
  omega

theorem ptGeomInv_no_pendingFence {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals s₀ c ps rs} (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs) (x : Emission) :
    ¬ PendingFence c.toMachine x := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;>
    (rw [show c.toMachine.pending = [] from inv.noPending] at ho; cases ho)

private theorem ctaBar_bump_classify {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals s₀ c ps rs} (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {o : Occurrence} (ho : o ∈ c.history)
    {ae : Agent × Event} (hev : o.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hc : b.counter = ctaBar G r pid) :
    ∃ thr : Fin T, o = .issued (ringThr G r pid thr) (barArrEm G r pid thr) ∧
      ae = (ringThr G r pid thr, .bump ⟨ctaBar G r pid, .add, 1, .atomic .cta .release⟩) := by
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ho
  have hcls := inv.histClass i c.history[i] (List.getElem?_eq_getElem hi)
  rcases hcls with
    ⟨_, _, _, h1⟩ | ⟨_, _, _, h1, _⟩ | ⟨_, _, _, h1, _⟩ | ⟨_, _, _, h1, _⟩ |
    ⟨_, _, _, _, h1, _⟩ | ⟨_, _, _, _, _, h1, _⟩ | ⟨r', p', t', h1, _⟩ | ⟨_, _, _, _, _, h1⟩ |
    ⟨_, _, _, _, _, h1, _⟩ | ⟨_, _, _, _, h1, _⟩ | ⟨_, _, h1⟩ | ⟨_, _, _, _, h1, _⟩ | ⟨_, h1⟩
  all_goals rw [h1] at hev
  all_goals try (simp [Occurrence.event?] at hev; done)
  all_goals simp only [Occurrence.event?, Option.some.injEq] at hev; subst hev
  all_goals try (simp [cntRmwEm, flagSetEm, waitFlagEm, waitSigEm, barWaitEm, rsCntRmwEm,
    fenceEm, sigSetEm, Event.bump?] at hb; try (subst hb; simp [ctaBar] at hc))
  · simp only [barArrEm, Option.some.injEq] at hb; subst hb
    obtain ⟨rfl, rfl⟩ := ctaBar_inj hc
    exact ⟨t', h1, rfl⟩

private theorem barArrivalsIn_eq_trace_arrivals {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals s₀ c ps rs} (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {r : Fin G.numRanks} {pid : Fin G.numRingCtas} (n : Nat) (who : Agent) :
    barArrivalsIn c.history n G r pid who =
      Trace.arrivals ((c.history.take n).filterMap Occurrence.event?) who (ctaBar G r pid) := by
  unfold barArrivalsIn Trace.arrivals
  have hall : ∀ ae ∈ (c.history.take n).filterMap Occurrence.event?,
      decide (ae.1 = who ∧ ae.2.bump? = some ⟨ctaBar G r pid, .add, 1, .atomic .cta .release⟩) =
      decide (ae.1 = who ∧ ae.2.bump?.map Bump.counter = some (ctaBar G r pid)) := by
    intro ae hae
    obtain ⟨o, ho, hev⟩ := List.mem_filterMap.mp hae
    have ho' : o ∈ c.history := List.mem_of_mem_take ho
    cases hbm : ae.2.bump? with
    | none => simp
    | some b =>
      by_cases hc : b.counter = ctaBar G r pid
      · obtain ⟨thr, _, hae_eq⟩ := ctaBar_bump_classify inv ho' hev hbm hc
        rw [hae_eq] at hbm; simp only [Event.bump?, Option.some.injEq] at hbm; subst hbm
        simp
      · have hne : b ≠ ⟨ctaBar G r pid, .add, 1, .atomic .cta .release⟩ := fun e => hc (by rw [e])
        simp [hc, hne]
  exact List.countP_congr (fun ae hae => by rw [hall ae hae])

private theorem barArrivalsIn_step_at {G : D4Geom} {h : History} {n : Nat}
    {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {who : Agent} (hn : n < h.length) :
    barArrivalsIn h (n + 1) G r pid who = barArrivalsIn h n G r pid who +
      match h[n].event? with
      | some ae => if ae.1 = who ∧ ae.2.bump? = some ⟨ctaBar G r pid, .add, 1, .atomic .cta .release⟩ then 1 else 0
      | none => 0 := by
  unfold barArrivalsIn
  rw [List.take_add_one, List.getElem?_eq_getElem hn, Option.toList_some,
    List.filterMap_append, List.countP_append]
  cases hev : h[n].event? with
  | none => simp [List.filterMap, hev]
  | some ae => simp [List.filterMap, hev]

private theorem exists_kth_barArr {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals s₀ c ps rs} (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {thr : Fin T} {k j : Nat}
    (hk : 0 < k) (hj : j ≤ c.history.length) (hge : k ≤ barArrivalsIn c.history j G r pid (ringThr G r pid thr)) :
    ∃ i < j, c.history[i]? = some (.issued (ringThr G r pid thr) (barArrEm G r pid thr)) ∧
      barArrivalsIn c.history (i + 1) G r pid (ringThr G r pid thr) = k := by
  induction j with
  | zero => simp [barArrivalsIn] at hge; omega
  | succ m ih =>
    have hm : m < c.history.length := by omega
    have hstep := barArrivalsIn_step_at (G := G) (h := c.history) (r := r) (pid := pid) (who := ringThr G r pid thr) hm
    by_cases hprev : k ≤ barArrivalsIn c.history m G r pid (ringThr G r pid thr)
    · obtain ⟨i, hi, ho, hcnt⟩ := ih (by omega) hprev
      exact ⟨i, by omega, ho, hcnt⟩
    · have heq : barArrivalsIn c.history (m + 1) G r pid (ringThr G r pid thr) = k := by
        cases hev : c.history[m].event? with
        | none => rw [hev] at hstep; dsimp only at hstep; omega
        | some ae => rw [hev] at hstep; dsimp only at hstep; split_ifs at hstep <;> omega
      cases hev : c.history[m].event? with
      | none => rw [hev] at hstep; dsimp only at hstep; omega
      | some ae =>
        rw [hev] at hstep; dsimp only at hstep
        split_ifs at hstep with hcond
        · obtain ⟨t', hmem_eq, hae_eq⟩ := ctaBar_bump_classify inv (List.getElem_mem hm) hev hcond.2 rfl
          have ht_eq : t' = thr := by
            have := hcond.1; rw [hae_eq] at this; exact (ringThr_inj this).2.2
          subst ht_eq
          exact ⟨m, Nat.lt_succ_self m, by rw [List.getElem?_eq_getElem hm, hmem_eq], heq⟩
        · omega

/-- Every round-`k` (`0 < k`) CTA barrier wait by thread `t₂` on `ctaBar G r pid` has a `RoundEdge`
(hence `HB`) from every sibling thread `t₁`'s `k`-th barrier arrival on `ctaBar G r pid`
(via `ringPTGeom_sound.no_lag`, zero `CountingEdge`s, zero trust assumptions). -/
theorem ctaRoundEdge_hb {G : D4Geom} {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} (hclr : ClearedPTGeomFlags G s₀) {sched : Schedule} {f : Config (RingPTPC G)}
    (hrun : Run (ringPTGeomLaunch G T hT persist reach w vals)
      ((ringPTGeomLaunch G T hT persist reach w vals).initial s₀) sched f)
    {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {t₁ t₂ : Fin T} {k j : Nat}
    (hk : 0 < k) (p : Addr)
    (hj : f.history[j]? = some (.issued (ringThr G r pid t₂) (barWaitEm G T r pid t₂ k))) :
    ∃ i < j, f.history[i]? = some (.issued (ringThr G r pid t₁) (barArrEm G r pid t₁)) ∧
      barArrivalsIn f.history (i + 1) G r pid (ringThr G r pid t₁) = k ∧
      RoundEdge (ringPTGeomLaunch G T hT persist reach w vals) f.history p i j ∧
      HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p i j := by
  obtain ⟨ps, rs, inv⟩ := ptGeomInv_run hclr hrun
  have hsound := ringPTGeom_sound G T hT persist reach w vals
  have hj_lt : j < f.history.length := (List.getElem?_eq_some_iff.mp hj).1
  have hsplit : f.history = f.history.take j ++
      .issued (ringThr G r pid t₂) (barWaitEm G T r pid t₂ k) :: f.history.drop (j + 1) := by
    have h1 := List.take_append_drop j f.history
    have h2 : f.history.drop j = f.history[j] :: f.history.drop (j + 1) := List.drop_eq_getElem_cons hj_lt
    have h3 : f.history[j] = .issued (ringThr G r pid t₂) (barWaitEm G T r pid t₂ k) := by
      rw [List.getElem?_eq_getElem hj_lt] at hj; exact Option.some.inj hj
    rw [h2, h3] at h1; exact h1.symm
  have htr : f.trace = (f.history.take j).filterMap Occurrence.event? ++
      (ringThr G r pid t₂, Event.wait (ctaBar G r pid) .ge (k * T) (.atomic .cta .acquire)) ::
        (f.history.drop (j + 1)).filterMap Occurrence.event? := by
    change f.history.filterMap Occurrence.event? = _
    conv_lhs => rw [hsplit]
    simp [List.filterMap_append, Occurrence.event?, barWaitEm]
  have hrost : (ringPTGeomLaunch G T hT persist reach w vals).roster (ctaBar G r pid) =
      some (ctaRoster G T r pid) := by
    simp [ringPTGeomLaunch, ptGeomRoster_ctaBar]
  have hbar : (ctaBar G r pid).IsBarrier := by simp [ctaBar, Counter.IsBarrier]
  have hdisc := (hsound.rosters s₀ sched f hrun _ _ _ htr (ctaBar G r pid) hbar).2
    .ge (k * T) (.atomic .cta .acquire) (ctaRoster G T r pid) rfl hrost
  have harr_eq : Trace.arrivals ((f.history.take j).filterMap Occurrence.event?)
      (ringThr G r pid t₂) (ctaBar G r pid) = k := by
    have hlen : (ctaRoster G T r pid).length = T := ctaRoster_length G T r pid
    have hmul := hdisc.2.2.2; rw [hlen] at hmul
    exact (Nat.eq_of_mul_eq_mul_right (by omega) hmul).symm
  have hnolag := hsound.no_lag hrun hbar hrost _ _ _ _ _ _ htr
  have hall_ge : ∀ who ∈ ctaRoster G T r pid, k ≤ barArrivalsIn f.history j G r pid who := by
    intro who hwho
    rw [barArrivalsIn_eq_trace_arrivals inv, ← harr_eq]
    exact hnolag who hwho
  have ht1_mem : ringThr G r pid t₁ ∈ ctaRoster G T r pid := ringThr_mem_ctaRoster G r pid t₁
  have ht2_mem : ringThr G r pid t₂ ∈ ctaRoster G T r pid := ringThr_mem_ctaRoster G r pid t₂
  obtain ⟨i, hi_lt, hi_at, hi_cnt⟩ := exists_kth_barArr inv hk (by omega) (hall_ge _ ht1_mem)
  have hre : RoundEdge (ringPTGeomLaunch G T hT persist reach w vals) f.history p i j := by
    refine ⟨ctaBar G r pid, ringThr G r pid t₁, ringThr G r pid t₂,
      .atomic .cta .release, .atomic .cta .acquire, ctaRoster G T r pid, k,
      trivial, hrost, ctaRoster_nodup G T r pid, ht1_mem, ht2_mem,
      rfl, hk, hi_lt, ?_, ?_, ?_, ⟨hi_cnt, hall_ge⟩, ?_⟩
    · rw [hi_at]; rfl
    · rw [hj, ctaRoster_length]; rfl
    · intro x hx ae hae b hb hbc
      obtain ⟨t', _, hae_eq⟩ := ctaBar_bump_classify inv (List.mem_of_mem_take hx) hae hb hbc
      rw [hae_eq]; exact ⟨ringThr_mem_ctaRoster G r pid t', rfl⟩
    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, ringThr, Agent.cta?]
  exact ⟨i, hi_lt, hi_at, hi_cnt, hre, .single ⟨_, _, hi_at, hj, hi_lt, .inr (.inl hre)⟩⟩

/-! ## 2. Uniqueness of Counter RMW Occurrences Along Any Reachable Run -/

private theorem fire_es_nil {G T hT persist vals s₀ c ps rs a e es cont}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    (atPC : c.pc a = some (.waiting e es cont)) : es = [] := by
  cases hw : ptGeomWho? G T a with
  | none => rw [inv.otherNone a hw] at atPC; cases atPC
  | some who =>
    have ha := eq_of_ptGeomWho? hw; subst ha
    cases who with
    | prod r₀ ch₀ p₀ =>
      dsimp only [PTGeomWho.agent] at atPC
      have hpc := inv.prodPC r₀ ch₀ p₀; rw [atPC] at hpc
      rcases hv : ps r₀ ch₀ p₀ with _ | _ | _ | _ | _ | _ | _ | _ <;>
        (rw [hv] at hpc; simp [prodCursorAt] at hpc)
      · exact hpc.2.1
      · exact hpc.2.1
    | ring r₀ pid₀ thr₀ =>
      dsimp only [PTGeomWho.agent] at atPC
      have hpc := inv.ringPC r₀ pid₀ thr₀; rw [atPC] at hpc
      rcases ringCursorAt_waiting_cases (inv.rsBound r₀ pid₀ thr₀) (inv.ringNoWait0 r₀ pid₀ thr₀)
        (fun hne ch rid => inv.nonZeroSkip r₀ pid₀ thr₀ ch rid hne) hpc.symm with
        ⟨_, _, _, h1, _⟩ | ⟨_, _,
          ⟨_, _, _, _, h1, _⟩ | ⟨_, _, _, h1, _⟩ | ⟨_, _, _, h1, _⟩ | ⟨_, _, h1, _⟩ |
          ⟨_, _, h1, _⟩ | ⟨_, _, _, h1, _⟩ | ⟨_, _, _, h1, _⟩ | ⟨_, _, _, h1, _⟩ |
          ⟨_, _, h1, _⟩ | ⟨_, _, h1, _⟩⟩ <;>
        exact h1

private theorem prodCntRmw_unique_aux {G T hT persist reach w vals s₀ c₀ c sched}
    (hinv0 : PTGeomInv G T hT persist vals s₀ c₀)
    (huniq0 : ∀ r ch p (i j : Nat),
      c₀.history[i]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) →
      c₀.history[j]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) → i = j)
    (hrun : Run (ringPTGeomLaunch G T hT persist reach w vals) c₀ sched c) :
    ∀ r ch p (i j : Nat),
      c.history[i]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) →
      c.history[j]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) → i = j := by
  induction hrun with
  | nil => exact huniq0
  | @cons s u v chStep rest stp _ ih =>
    apply ih (ptGeomInv_step hinv0 stp)
    obtain ⟨ps, rs, inv⟩ := hinv0
    intro r ch' p i j hi hj
    cases stp with
    | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
      have : o ∈ pre ++ o :: post := by simp
      rw [← hout, inv.noPending] at this; cases this
    | @segment a pc seg mem' _ _ _ _ _ =>
      have hne : ∀ k, s.history.length ≠ k → (s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)])[k]? = s.history[k]? := fun k hk => by
        by_cases hlt : k < s.history.length
        · exact List.getElem?_append_left hlt
        · rw [List.getElem?_eq_none (by simp; omega), List.getElem?_eq_none (by omega)]
      by_cases hiL : i = s.history.length
      · subst hiL; simp at hi
      · by_cases hjL : j = s.history.length
        · subst hjL; simp at hj
        · rw [hne i (Ne.symm hiL)] at hi; rw [hne j (Ne.symm hjL)] at hj
          exact huniq0 r ch' p i j hi hj
    | @fire a e es cont final vals' atPC _ events =>
      have hlen := fire_es_nil inv atPC; subst hlen
      cases events with
      | cons _ _ _ fstep rest0 =>
        cases rest0 with
        | nil =>
          change (s.history ++ [Occurrence.issued a e])[i]? = _ at hi
          change (s.history ++ [Occurrence.issued a e])[j]? = _ at hj
          by_cases heq_occ : Occurrence.issued a e = Occurrence.issued (prodAgent G r ch' p) (cntRmwEm G r ch' p)
          · have ha_eq : a = prodAgent G r ch' p := (Occurrence.issued.inj heq_occ).1
            subst ha_eq
            have hpc := inv.prodPC r ch' p; rw [atPC] at hpc
            have hps1 : ps r ch' p = 1 := by
              rcases hval : ps r ch' p with _ | _ | _ | _ | _ | _ | _ | _ <;>
                (rw [hval] at hpc; try simp [prodCursorAt] at hpc)
              have he := (Occurrence.issued.inj heq_occ).2
              rw [hpc.1] at he; simp [flagSetEm, cntRmwEm] at he
            have hno_old := (inv.prodMilestones r ch' p).2.2.2.2.1 (by omega)
            have hi_eq : i = s.history.length := by
              by_cases hlt : i < s.history.length
              · rw [List.getElem?_append_left hlt] at hi; exact (hno_old i hi).elim
              · by_cases he : i = s.history.length
                · exact he
                · rw [List.getElem?_eq_none (by simp; omega)] at hi; cases hi
            have hj_eq : j = s.history.length := by
              by_cases hlt : j < s.history.length
              · rw [List.getElem?_append_left hlt] at hj; exact (hno_old j hj).elim
              · by_cases he : j = s.history.length
                · exact he
                · rw [List.getElem?_eq_none (by simp; omega)] at hj; cases hj
            exact hi_eq.trans hj_eq.symm
          · have hstrip : ∀ k, (s.history ++ [Occurrence.issued a e])[k]? =
                some (Occurrence.issued (prodAgent G r ch' p) (cntRmwEm G r ch' p)) →
                s.history[k]? = some (Occurrence.issued (prodAgent G r ch' p) (cntRmwEm G r ch' p)) := fun k hk => by
              by_cases hlt : k < s.history.length
              · rw [List.getElem?_append_left hlt] at hk; exact hk
              · by_cases he : k = s.history.length
                · subst he; simp at hk; exact (heq_occ (by rw [hk.1, hk.2])).elim
                · rw [List.getElem?_eq_none (by simp; omega)] at hk; cases hk
            exact huniq0 r ch' p i j (hstrip i hi) (hstrip j hj)

theorem prodCntRmw_unique {G T hT persist reach w vals s₀ sched final}
    (hclr : ClearedPTGeomFlags G s₀)
    (hrun : Run (ringPTGeomLaunch G T hT persist reach w vals)
      ((ringPTGeomLaunch G T hT persist reach w vals).initial s₀) sched final) :
    ∀ r ch p (i j : Nat),
      final.history[i]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) →
      final.history[j]? = some (Occurrence.issued (prodAgent G r ch p) (cntRmwEm G r ch p)) → i = j :=
  prodCntRmw_unique_aux (ptGeomInv_init G T hT persist reach w vals s₀ hclr)
    (fun _ _ _ _ _ hi => by simp [Launch.initial] at hi) hrun

private theorem rsCntRmw_unique_aux {G T hT persist reach w vals s₀ c₀ c sched}
    (hinv0 : PTGeomInv G T hT persist vals s₀ c₀)
    (huniq0 : ∀ r pid ch rid (i j : Nat),
      c₀.history[i]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch rid)) →
      c₀.history[j]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch rid)) → i = j)
    (hrun : Run (ringPTGeomLaunch G T hT persist reach w vals) c₀ sched c) :
    ∀ r pid ch rid (i j : Nat),
      c.history[i]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch rid)) →
      c.history[j]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch rid)) → i = j := by
  induction hrun with
  | nil => exact huniq0
  | @cons s u v chStep rest stp _ ih =>
    apply ih (ptGeomInv_step hinv0 stp)
    obtain ⟨ps, rs, inv⟩ := hinv0
    intro r pid ch' rid i j hi hj
    cases stp with
    | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
      have : o ∈ pre ++ o :: post := by simp
      rw [← hout, inv.noPending] at this; cases this
    | @segment a pc seg mem' _ _ _ _ _ =>
      have hne : ∀ k, s.history.length ≠ k → (s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)])[k]? = s.history[k]? := fun k hk => by
        by_cases hlt : k < s.history.length
        · exact List.getElem?_append_left hlt
        · rw [List.getElem?_eq_none (by simp; omega), List.getElem?_eq_none (by omega)]
      by_cases hiL : i = s.history.length
      · subst hiL; simp at hi
      · by_cases hjL : j = s.history.length
        · subst hjL; simp at hj
        · rw [hne i (Ne.symm hiL)] at hi; rw [hne j (Ne.symm hjL)] at hj
          exact huniq0 r pid ch' rid i j hi hj
    | @fire a e es cont final vals' atPC _ events =>
      have hlen := fire_es_nil inv atPC; subst hlen
      cases events with
      | cons _ _ _ fstep rest0 =>
        cases rest0 with
        | nil =>
          change (s.history ++ [Occurrence.issued a e])[i]? = _ at hi
          change (s.history ++ [Occurrence.issued a e])[j]? = _ at hj
          by_cases heq_occ : Occurrence.issued a e =
              Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch' rid)
          · have ha_eq : a = ringThr G r pid (thr0 hT) := (Occurrence.issued.inj heq_occ).1
            subst ha_eq
            have hpc := inv.ringPC r pid (thr0 hT); rw [atPC] at hpc
            have hrs_lt : rs r pid (thr0 hT) < ringRmwThresh G ch' rid := by
              have he := (Occurrence.issued.inj heq_occ).2
              rcases ringCursorAt_waiting_cases (inv.rsBound r pid (thr0 hT)) (inv.ringNoWait0 r pid (thr0 hT))
                (fun hne ch rid => inv.nonZeroSkip r pid (thr0 hT) ch rid hne) hpc.symm with
                ⟨_, _, he1, _, _⟩ | ⟨ch₀, rid₀,
                  ⟨_, _, _, he1, _, _⟩ | ⟨_, _, he1, _, _⟩ | ⟨_, _, he1, _, _⟩ | ⟨_, he1, _, _⟩ |
                  ⟨_, he1, _, _⟩ | ⟨_, hrs, he1, _, _⟩ | ⟨_, _, he1, _, _⟩ | ⟨_, _, he1, _, _⟩ |
                  ⟨_, he1, _, _⟩ | ⟨_, he1, _, _⟩⟩
              all_goals rw [he1] at he
              all_goals try (simp [waitFlagEm, waitSigEm, barArrEm, barWaitEm, fenceEm, sigSetEm, rsCntRmwEm] at he; done)
              · have hev := congrArg Emission.event he
                simp only [rsCntRmwEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
                obtain ⟨_, hch_eq, hseg_eq⟩ := G.rsCntAddr_inj hev.1
                subst hch_eq
                have hrid_eq := G.ringSegment_inj_right hseg_eq; subst hrid_eq
                unfold ringRmwThresh; omega
            have hno_old := (inv.ringMilestones r pid (thr0 hT) ch' rid).2.2.2.2.2.2.2.2 hrs_lt
            have hi_eq : i = s.history.length := by
              by_cases hlt : i < s.history.length
              · rw [List.getElem?_append_left hlt] at hi; exact (hno_old i hi).elim
              · by_cases he : i = s.history.length
                · exact he
                · rw [List.getElem?_eq_none (by simp; omega)] at hi; cases hi
            have hj_eq : j = s.history.length := by
              by_cases hlt : j < s.history.length
              · rw [List.getElem?_append_left hlt] at hj; exact (hno_old j hj).elim
              · by_cases he : j = s.history.length
                · exact he
                · rw [List.getElem?_eq_none (by simp; omega)] at hj; cases hj
            exact hi_eq.trans hj_eq.symm
          · have hstrip : ∀ k, (s.history ++ [Occurrence.issued a e])[k]? =
                some (Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch' rid)) →
                s.history[k]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch' rid)) := fun k hk => by
              by_cases hlt : k < s.history.length
              · rw [List.getElem?_append_left hlt] at hk; exact hk
              · by_cases he : k = s.history.length
                · subst he; simp at hk; exact (heq_occ (by rw [hk.1, hk.2])).elim
                · rw [List.getElem?_eq_none (by simp; omega)] at hk; cases hk
            exact huniq0 r pid ch' rid i j (hstrip i hi) (hstrip j hj)

theorem rsCntRmw_unique {G T hT persist reach w vals s₀ sched final}
    (hclr : ClearedPTGeomFlags G s₀)
    (hrun : Run (ringPTGeomLaunch G T hT persist reach w vals)
      ((ringPTGeomLaunch G T hT persist reach w vals).initial s₀) sched final) :
    ∀ r pid ch rid (i j : Nat),
      final.history[i]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch rid)) →
      final.history[j]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (rsCntRmwEm G r pid (thr0 hT) ch rid)) → i = j :=
  rsCntRmw_unique_aux (ptGeomInv_init G T hT persist reach w vals s₀ hclr)
    (fun _ _ _ _ _ _ hi => by simp [Launch.initial] at hi) hrun

/-! ## 3. Happens-Before Helpers & Factored 9-Hop Cross-Rank Per-Thread Chain -/

private theorem hb_po {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hx, hy, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

private theorem hb_trans_le {P : Type} {l : Launch P} {h : History} {p : Addr} {i j k : Nat}
    (h1 : i = j ∨ HB l h p i j) (h2 : HB l h p j k) : HB l h p i k := by
  rcases h1 with rfl | h1
  · exact h2
  · exact Relation.TransGen.trans h1 h2

private theorem hb_trans_le_right {P : Type} {l : Launch P} {h : History} {p : Addr} {i j k : Nat}
    (h1 : HB l h p i j) (h2 : j = k ∨ HB l h p j k) : HB l h p i k := by
  rcases h2 with rfl | h2
  · exact h1
  · exact Relation.TransGen.trans h1 h2

private theorem cntAddr_not_in_prodWriteSet' (G : D4Geom) (r r' : Fin G.numRanks)
    (ch ch' : Fin G.nChunks) (p : Fin G.numProdPerChunk) :
    G.cntAddr r' ch' ∉ prodWriteSet G r ch p := by
  intro hm; change (decodeGemm G r ch p (G.cntAddr r' ch')).isSome = true at hm
  simp [decodeGemm, cntAddr] at hm

private theorem cntAddr_not_in_ringThrWriteSet' (G : D4Geom) (T : Nat) (hT : 2 ≤ T)
    (r r' : Fin G.numRanks) (pid : Fin G.numRingCtas) (thr : Fin T)
    (ch ch' : Fin G.nChunks) (rid : Fin G.numRanks) :
    G.cntAddr r' ch' ∉ ringThrWriteSet G T hT r pid thr ch rid := by
  intro hm
  change (if (rid.val + 1 == G.numRanks) then (decodeOutThr G T hT r ch pid thr (G.cntAddr r' ch')).isSome
          else (decodeSymmBufThr G T hT (G.ringPeer r) (G.ringSegment r rid) ch pid thr (G.cntAddr r' ch')).isSome) = true at hm
  split at hm <;> simp [decodeOutThr, decodeSymmBufThr, cntAddr] at hm

private theorem hb_prod_cnt_rmw {G T hT persist reach w vals} {h : History} {p : Addr}
    {r : Fin G.numRanks} {ch : Fin G.nChunks} {p1 p2 : Fin G.numProdPerChunk} {i j : Nat}
    (hlt : i < j)
    (hi : h[i]? = some (Occurrence.issued (prodAgent G r ch p1) (cntRmwEm G r ch p1)))
    (hj : h[j]? = some (Occurrence.issued (prodAgent G r ch p2) (cntRmwEm G r ch p2)))
    (hext : ∀ k y, i < k → k < j → h[k]? = some y → y.extendsRelease (.word (G.cntAddr r ch))) :
    HB (ringPTGeomLaunch G T hT persist reach w vals) h p i j := by
  have hrf : ReadsFrom h i j (.word (G.cntAddr r ch)) := ⟨hlt, hext, by simp [Counter.IsBarrier]⟩
  have hsync : SyncEdge (ringPTGeomLaunch G T hT persist reach w vals).reach p
      (prodAgent G r ch p1, (cntRmwEm G r ch p1).event)
      (prodAgent G r ch p2, (cntRmwEm G r ch p2).event) := by
    refine ⟨.word (G.cntAddr r ch), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
      prodAgent, prodCta, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hi, Occurrence.event?, cntRmwEm]) (by simp [hj, Occurrence.event?, cntRmwEm]) rfl hrf

private theorem ptGeomHistEntry_extends_flag {G T hT persist h r ch k x}
    (he : PTGeomHistEntry G T hT persist h k x)
    (hne : ∀ p', x ≠ Occurrence.issued (prodAgent G r ch p') (flagSetEm G persist r ch p')) :
    x.extendsRelease (.word (G.flagAddr r ch)) := by
  intro kind m hacc hw
  rcases he with
    ⟨r', ch', p', rfl⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ |
    ⟨r', ch', p', rfl, _⟩ | ⟨r', pid', t', ch', rfl, _⟩ | ⟨r', pid', ch', rid', _, rfl, _⟩ |
    ⟨r', pid', t', rfl, _⟩ | ⟨r', pid', t', m', _, rfl⟩ |
    ⟨r', pid', t', ch', rid', rfl, _⟩ | ⟨r', pid', ch', rid', rfl, _⟩ |
    ⟨r', pid', rfl⟩ | ⟨r', pid', ch', rid', rfl, _⟩ | ⟨a, rfl⟩
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    change (decodeGemm G r' ch' p' (G.flagAddr r ch)).isSome = true at hacc
    simp [decodeGemm, flagAddr] at hacc
  · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [flagAddr, cntAddr] at this
  · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨rfl, rfl⟩ := G.flagAddr_inj hacc.2.1
    exact (hne p' rfl).elim
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    simp [prodResetSet] at hacc
    have := congrArg Addr.region hacc; simp [flagAddr, cntAddr] at this
  · simp [Occurrence.access, waitFlagEm, Event.accesses] at hacc
    rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, waitSigEm, Event.accesses] at hacc
    rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hacc
  · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hacc
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (if (rid'.val + 1 == G.numRanks) then (decodeOutThr G T hT r' ch' pid' t' (G.flagAddr r ch)).isSome
            else (decodeSymmBufThr G T hT (G.ringPeer r') (G.ringSegment r' rid') ch' pid' t' (G.flagAddr r ch)).isSome) = true at hacc
    split at hacc <;> simp [decodeOutThr, decodeSymmBufThr, flagAddr] at hacc
  · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [flagAddr, rsCntAddr] at this
  · simp [Occurrence.access, fenceEm, Event.accesses] at hacc
  · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [flagAddr, symmSigAddr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc

private theorem hb_flag_to_wait {G T hT persist reach w vals s₀ c ps rs}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {p : Addr} {r : Fin G.numRanks} {ch : Fin G.nChunks}
    {pL : Fin G.numProdPerChunk} {pid : Fin G.numRingCtas} {thr : Fin T} {i j : Nat}
    (hlt : i < j)
    (hi : c.history[i]? = some (Occurrence.issued (prodAgent G r ch pL) (flagSetEm G persist r ch pL)))
    (hj : c.history[j]? = some (Occurrence.issued (ringThr G r pid thr) (waitFlagEm G r pid thr ch))) :
    HB (ringPTGeomLaunch G T hT persist reach w vals) c.history p i j := by
  have huniq : ∀ p' k, c.history[k]? = some (Occurrence.issued (prodAgent G r ch p') (flagSetEm G persist r ch p')) → k = i := by
    intro p' k hk
    rcases inv.prodState r ch with ⟨_, _, _, _, _, hnf⟩ | ⟨_, pLast, _, _, _, _, _, _, hflY, hflN⟩
    · exact (hnf pL i hi).elim
    · by_cases h47 : ps r ch pLast = 4 ∨ ps r ch pLast = 7
      · obtain ⟨iF, _, hfu⟩ := hflY h47
        exact (hfu p' k hk).trans (hfu pL i hi).symm
      · exact (hflN h47 pL i hi).elim
  have hrf : ReadsFrom c.history i j (.word (G.flagAddr r ch)) :=
    ⟨hlt, fun k y hik _ hky => ptGeomHistEntry_extends_flag (inv.histClass k y hky)
      (fun p' heq => by rw [heq] at hky; have := huniq p' k hky; omega),
      by simp [Counter.IsBarrier]⟩
  have hsync : SyncEdge (ringPTGeomLaunch G T hT persist reach w vals).reach p
      (prodAgent G r ch pL, (flagSetEm G persist r ch pL).event)
      (ringThr G r pid thr, (waitFlagEm G r pid thr ch).event) := by
    refine ⟨.word (G.flagAddr r ch), .atomic (if persist then .sys else .gpu) .release,
      .atomic .gpu .acquire, rfl, rfl, ?_⟩
    cases persist <;> simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
      prodAgent, prodCta, ringThr, ringCta, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hi, Occurrence.event?, flagSetEm]) (by simp [hj, Occurrence.event?, waitFlagEm]) rfl hrf

private theorem ptGeomHistEntry_extends_rsCnt {G T hT persist h r ch seg k x}
    (he : PTGeomHistEntry G T hT persist h k x) :
    x.extendsRelease (.word (G.rsCntAddr r ch seg)) := by
  intro kind m hacc hw
  rcases he with
    ⟨r', ch', p', rfl⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ |
    ⟨r', ch', p', rfl, _⟩ | ⟨r', pid', t', ch', rfl, _⟩ | ⟨r', pid', ch', rid', _, rfl, _⟩ |
    ⟨r', pid', t', rfl, _⟩ | ⟨r', pid', t', m', _, rfl⟩ |
    ⟨r', pid', t', ch', rid', rfl, _⟩ | ⟨r', pid', ch', rid', rfl, _⟩ |
    ⟨r', pid', rfl⟩ | ⟨r', pid', ch', rid', rfl, _⟩ | ⟨a, rfl⟩
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    change (decodeGemm G r' ch' p' (G.rsCntAddr r ch seg)).isSome = true at hacc
    simp [decodeGemm, rsCntAddr] at hacc
  · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [rsCntAddr, cntAddr] at this
  · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [rsCntAddr, flagAddr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    simp [prodResetSet] at hacc; have := congrArg Addr.region hacc; simp [rsCntAddr, cntAddr] at this
  · simp [Occurrence.access, waitFlagEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, waitSigEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hacc
  · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hacc
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (if (rid'.val + 1 == G.numRanks) then (decodeOutThr G T hT r' ch' pid' t' (G.rsCntAddr r ch seg)).isSome
            else (decodeSymmBufThr G T hT (G.ringPeer r') (G.ringSegment r' rid') ch' pid' t' (G.rsCntAddr r ch seg)).isSome) = true at hacc
    split at hacc <;> simp [decodeOutThr, decodeSymmBufThr, rsCntAddr] at hacc
  · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hacc
    exact ⟨hacc.1, .sys, .acqRel, hacc.2.2⟩
  · simp [Occurrence.access, fenceEm, Event.accesses] at hacc
  · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [rsCntAddr, symmSigAddr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc

private theorem hb_ring_cnt_rmw {G T hT persist reach w vals s₀ c ps rs}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {p : Addr} {r : Fin G.numRanks} {ch : Fin G.nChunks} {rid : Fin G.numRanks}
    {pid1 pid2 : Fin G.numRingCtas} {i j : Nat} (hlt : i < j)
    (hi : c.history[i]? = some (Occurrence.issued (ringThr G r pid1 (thr0 hT)) (rsCntRmwEm G r pid1 (thr0 hT) ch rid)))
    (hj : c.history[j]? = some (Occurrence.issued (ringThr G r pid2 (thr0 hT)) (rsCntRmwEm G r pid2 (thr0 hT) ch rid))) :
    HB (ringPTGeomLaunch G T hT persist reach w vals) c.history p i j := by
  have hrf : ReadsFrom c.history i j (.word (G.rsCntAddr r ch (G.ringSegment r rid))) :=
    ⟨hlt, fun k y _ _ hky => ptGeomHistEntry_extends_rsCnt (inv.histClass k y hky),
     by simp [Counter.IsBarrier]⟩
  have hsync : SyncEdge (ringPTGeomLaunch G T hT persist reach w vals).reach p
      (ringThr G r pid1 (thr0 hT), (rsCntRmwEm G r pid1 (thr0 hT) ch rid).event)
      (ringThr G r pid2 (thr0 hT), (rsCntRmwEm G r pid2 (thr0 hT) ch rid).event) := by
    refine ⟨.word (G.rsCntAddr r ch (G.ringSegment r rid)), .atomic .sys .acqRel,
      .atomic .sys .acqRel, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hi, Occurrence.event?, rsCntRmwEm]) (by simp [hj, Occurrence.event?, rsCntRmwEm]) rfl hrf

private theorem ptGeomHistEntry_extends_symmSig {G T hT persist h r ch rid k x}
    (he : PTGeomHistEntry G T hT persist h k x)
    (hne : ∀ pid', x ≠ Occurrence.issued (ringThr G r pid' (thr0 hT)) (sigSetEm G r pid' (thr0 hT) ch rid)) :
    x.extendsRelease (.word (G.symmSigAddr (G.ringPeer r) ch (G.ringSegment r rid))) := by
  intro kind m hacc hw
  rcases he with
    ⟨r', ch', p', rfl⟩ | ⟨r', ch', p', rfl, _⟩ | ⟨r', ch', p', rfl, _⟩ |
    ⟨r', ch', p', rfl, _⟩ | ⟨r', pid', t', ch', rfl, _⟩ | ⟨r', pid', ch', rid', _, rfl, _⟩ |
    ⟨r', pid', t', rfl, _⟩ | ⟨r', pid', t', m', _, rfl⟩ |
    ⟨r', pid', t', ch', rid', rfl, _⟩ | ⟨r', pid', ch', rid', rfl, _⟩ |
    ⟨r', pid', rfl⟩ | ⟨r', pid', ch', rid', rfl, _⟩ | ⟨a, rfl⟩
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    change (decodeGemm G r' ch' p' _).isSome = true at hacc; simp [decodeGemm, symmSigAddr] at hacc
  · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [symmSigAddr, cntAddr] at this
  · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [symmSigAddr, flagAddr] at this
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc
    simp [prodResetSet] at hacc; have := congrArg Addr.region hacc; simp [symmSigAddr, cntAddr] at this
  · simp [Occurrence.access, waitFlagEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, waitSigEm, Event.accesses] at hacc; rw [hacc.1] at hw; cases hw
  · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hacc
  · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hacc
  · cases kind <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hw
    change (if (rid'.val + 1 == G.numRanks) then (decodeOutThr G T hT r' ch' pid' t' _).isSome
            else (decodeSymmBufThr G T hT (G.ringPeer r') (G.ringSegment r' rid') ch' pid' t' _).isSome) = true at hacc
    split at hacc <;> simp [decodeOutThr, decodeSymmBufThr, symmSigAddr] at hacc
  · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hacc
    have := congrArg Addr.region hacc.2.1; simp [symmSigAddr, rsCntAddr] at this
  · simp [Occurrence.access, fenceEm, Event.accesses] at hacc
  · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hacc
    obtain ⟨hpeer, hch, hseg⟩ := G.symmSigAddr_inj hacc.2.1
    have hr_eq := G.ringPeer_inj hpeer; subst hr_eq; subst hch
    have hrid_eq := G.ringSegment_inj_right hseg; subst hrid_eq
    exact (hne pid' rfl).elim
  · cases kind <;> cases m <;> simp [Occurrence.access] at hacc

private theorem hb_sig_to_wait {G T hT persist reach w vals s₀ c ps rs}
    (inv : PTGeomInvAt G T hT persist vals s₀ c ps rs)
    {p : Addr} {r : Fin G.numRanks} {ch : Fin G.nChunks} {rid : Fin G.numRanks}
    (hpos : 0 < rid.val)
    {pidL pid : Fin G.numRingCtas} {i j : Nat}
    (hp_rank : p.space = .global r.val) (hlt : i < j)
    (hi : c.history[i]? = some (Occurrence.issued (ringThr G (G.ringPrev r) pidL (thr0 hT))
      (sigSetEm G (G.ringPrev r) pidL (thr0 hT) ch ⟨rid.val - 1, by have := rid.isLt; omega⟩)))
    (hj : c.history[j]? = some (Occurrence.issued (ringThr G r pid (thr0 hT))
      (waitSigEm G r pid (thr0 hT) ch rid))) :
    HB (ringPTGeomLaunch G T hT persist reach w vals) c.history p i j := by
  set rPrev := G.ringPrev r
  set ridPrev : Fin G.numRanks := ⟨rid.val - 1, by have := rid.isLt; omega⟩
  have haddr_eq : G.symmSigAddr (G.ringPeer rPrev) ch (G.ringSegment rPrev ridPrev) =
      G.symmSigAddr r ch (G.ringSegment r rid) := by
    rw [G.ringPeer_ringPrev, G.ringSegment_prev_pred r rid hpos]
  have huniq : ∀ pid' k, c.history[k]? = some (Occurrence.issued (ringThr G rPrev pid' (thr0 hT))
      (sigSetEm G rPrev pid' (thr0 hT) ch ridPrev)) → k = i := by
    intro pid' k hk
    rcases inv.ringState rPrev ch ridPrev with ⟨_, _, _, _, hns⟩ | ⟨_, pidLast, _, _, _, (⟨_, _, hns⟩ | ⟨_, _, iS, _, hsu⟩)⟩
    · exact (hns pidL i hi).elim
    · exact (hns pidL i hi).elim
    · exact (hsu pid' k hk).trans (hsu pidL i hi).symm
  have hrf : ReadsFrom c.history i j (.word (G.symmSigAddr r ch (G.ringSegment r rid))) := by
    rw [← haddr_eq]
    exact ⟨hlt, fun k y hik _ hky => ptGeomHistEntry_extends_symmSig (inv.histClass k y hky)
      (fun pid' heq => by rw [heq] at hky; have := huniq pid' k hky; omega),
      by simp [Counter.IsBarrier]⟩
  have hsync : SyncEdge (ringPTGeomLaunch G T hT persist reach w vals).reach p
      (ringThr G rPrev pidL (thr0 hT), (sigSetEm G rPrev pidL (thr0 hT) ch ridPrev).event)
      (ringThr G r pid (thr0 hT), (waitSigEm G r pid (thr0 hT) ch rid).event) := by
    refine ⟨.word (G.symmSigAddr r ch (G.ringSegment r rid)), .shmem .release, .shmem .acquire,
      by unfold sigSetEm Event.releaseOf?; dsimp only; rw [haddr_eq], rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, ringThr, ringCta, Agent.rankOf, hp_rank]
  exact SyncEdge.hb_of_readsFrom hsync
    (by simp [hi, Occurrence.event?, sigSetEm]) (by simp [hj, Occurrence.event?, waitSigEm])
    (by unfold sigSetEm Event.releaseOf?; dsimp only; rw [haddr_eq]) hrf

/-- Factored producer-to-ring `waitFlagEm` happens-before chain: every producer `p'` on `(r, ch)`
happens-before every `waitFlagEm G r pid thr ch`. -/
private theorem prod_to_waitFlag_hb {G T hT persist reach w vals s₀ f ps rs}
    (inv : PTGeomInvAt G T hT persist vals s₀ f ps rs)
    {p : Addr} {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {thr : Fin T}
    {ch : Fin G.nChunks} {p' : Fin G.numProdPerChunk} {iWF : Nat}
    (hiWF : f.history[iWF]? = some (Occurrence.issued (ringThr G r pid thr) (waitFlagEm G r pid thr ch))) :
    ∃ iSt < iWF,
      f.history[iSt]? = some (Occurrence.segment (prodAgent G r ch p') ∅ (prodWriteSet G r ch p')) ∧
      HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iSt iWF := by
  have hclWF := inv.histClass iWF _ hiWF
  have hflag_ex : ∃ pL iFlag, iFlag < iWF ∧
      f.history[iFlag]? = some (Occurrence.issued (prodAgent G r ch pL) (flagSetEm G persist r ch pL)) := by
    rcases hclWF with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨r1, pid1, thr1, ch1, h, pL, iF, hltF, hiF⟩ | ⟨_, _, _, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, h, _⟩ |
      ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
    all_goals try cases h
    all_goals try (simp [Occurrence.issued.injEq, waitFlagEm, cntRmwEm, flagSetEm, waitSigEm,
      barArrEm, barWaitEm, rsCntRmwEm, fenceEm, sigSetEm] at h; done)
    · obtain ⟨ha, he⟩ := Occurrence.issued.inj h
      obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj ha
      have hev := congrArg Emission.event he
      simp only [waitFlagEm, Event.wait.injEq, Counter.word.injEq] at hev
      obtain ⟨_, rfl⟩ := G.flagAddr_inj hev.1
      exact ⟨pL, iF, hltF, hiF⟩
  obtain ⟨pL, iFlag, hltF, hiF⟩ := hflag_ex
  have hclF := inv.histClass iFlag _ hiF
  have hlast_ex : ∃ iLast < iFlag,
      f.history[iLast]? = some (Occurrence.issued (prodAgent G r ch pL) (cntRmwEm G r ch pL)) ∧
      (∀ k z, k ≤ iLast → f.history[k]? = some z → z.extendsRelease (.word (G.cntAddr r ch))) ∧
      (∀ q, ∃ j ≤ iLast, f.history[j]? = some (Occurrence.issued (prodAgent G r ch q) (cntRmwEm G r ch q))) := by
    rcases hclF with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨r1, ch1, p1, h, iL, hltL, hiL, hRel, hAll⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, h, _⟩ |
      ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
    all_goals try cases h
    all_goals try (simp [Occurrence.issued.injEq, flagSetEm, cntRmwEm, waitFlagEm, waitSigEm,
      barArrEm, barWaitEm, rsCntRmwEm, fenceEm, sigSetEm] at h; done)
    · obtain ⟨ha, _⟩ := Occurrence.issued.inj h
      obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj ha
      exact ⟨iL, hltL, hiL, hRel, hAll⟩
  obtain ⟨iLast, hltL, hiL, hRelL, hAllL⟩ := hlast_ex
  obtain ⟨iR, hleR, hiR⟩ := hAllL p'
  have hclR := inv.histClass iR _ hiR
  have hst_ex : ∃ iSt < iR,
      f.history[iSt]? = some (Occurrence.segment (prodAgent G r ch p') ∅ (prodWriteSet G r ch p')) := by
    rcases hclR with
      ⟨_, _, _, h⟩ | ⟨r1, ch1, p1, h, iSt, hltS, hiS⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, h, _⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, h, _⟩ |
      ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
    all_goals try cases h
    all_goals try (simp [Occurrence.issued.injEq, cntRmwEm, flagSetEm, waitFlagEm, waitSigEm,
      barArrEm, barWaitEm, rsCntRmwEm, fenceEm, sigSetEm] at h; done)
    · obtain ⟨ha, _⟩ := Occurrence.issued.inj h
      obtain ⟨rfl, rfl, rfl⟩ := prodAgent_inj ha
      exact ⟨iSt, hltS, hiS⟩
  obtain ⟨iSt, hltS, hiS⟩ := hst_ex
  have hb_st_rmw : HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iSt iR :=
    hb_po hltS hiS hiR rfl rfl
  have hb_rmw_last : iR = iLast ∨ HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iR iLast := by
    by_cases he : iR = iLast
    · exact Or.inl he
    · exact Or.inr (hb_prod_cnt_rmw (by omega) hiR hiL (fun k z _ hkl hkz => hRelL k z (Nat.le_of_lt hkl) hkz))
  have hb_last_flag : HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iLast iFlag :=
    hb_po hltL hiL hiF rfl rfl
  have hb_flag_wf : HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iFlag iWF :=
    hb_flag_to_wait inv hltF hiF hiWF
  exact ⟨iSt, by omega, hiS,
    Relation.TransGen.trans (hb_trans_le_right hb_st_rmw hb_rmw_last) (Relation.TransGen.trans hb_last_flag hb_flag_wf)⟩

/-- **9-hop per-thread cross-rank happens-before chain** (under A21 + A22):
`rCompute (ringPrev r, pid', thr', ch, rid-1)` → PO → `barArr(B)` → `RoundEdge` → `barWait(B)` (thr 0)
→ PO → `rsCntRmw` → RF → `rsCntRmw_last` → PO → `sigSet` → RF (A21+A22) → `waitSig` (thr 0)
→ PO → `barArr(A)` → `RoundEdge` → `barWait(A)` (thr)! -/
private theorem ringPrev_to_barAWait_hb {G T hT persist reach w vals s₀ sched f ps rs}
    (hclr : ClearedPTGeomFlags G s₀)
    (hrun : Run (ringPTGeomLaunch G T hT persist reach w vals)
      ((ringPTGeomLaunch G T hT persist reach w vals).initial s₀) sched f)
    (inv : PTGeomInvAt G T hT persist vals s₀ f ps rs)
    (_fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (_wsrc : Assumption.d4_ring_signal_wait_acquire)
    {p : Addr} {r : Fin G.numRanks} {pid : Fin G.numRingCtas} {thr : Fin T}
    {ch : Fin G.nChunks} {rid : Fin G.numRanks}
    (hpos : 0 < rid.val) (hp_rank : p.space = .global r.val)
    {pid' : Fin G.numRingCtas} {thr' : Fin T} {iWA : Nat}
    (hiWA : f.history[iWA]? = some (Occurrence.issued (ringThr G r pid thr) (barWaitEm G T r pid thr (barRoundA G ch rid)))) :
    let rPrev := G.ringPrev r
    let ridPrev : Fin G.numRanks := ⟨rid.val - 1, by have := rid.isLt; omega⟩
    ∃ iC < iWA,
      f.history[iC]? = some (Occurrence.segment (ringThr G rPrev pid' thr')
        (ringThrReadSet G T hT rPrev pid' thr' ch ridPrev)
        (ringThrWriteSet G T hT rPrev pid' thr' ch ridPrev)) ∧
      HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iC iWA := by
  set rPrev := G.ringPrev r
  set ridPrev : Fin G.numRanks := ⟨rid.val - 1, by have := rid.isLt; omega⟩
  -- Hop 8-9: RoundEdge from thr 0's barRoundA arrival to thr's barWait(A)
  obtain ⟨iArrA, hltArrA, hiArrA, hcntArrA, _, hb_arrA_waitA⟩ :=
    ctaRoundEdge_hb hclr hrun (t₁ := thr0 hT) (barRoundA_pos G ch rid hpos) p hiWA
  -- Hop 7: PO from thr 0's waitSig to thr 0's barArr(A)
  have hws_ex : ∃ iWS < iArrA,
      f.history[iWS]? = some (Occurrence.issued (ringThr G r pid (thr0 hT)) (waitSigEm G r pid (thr0 hT) ch rid)) := by
    rcases inv.histClass iArrA _ hiArrA with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, h, _⟩ | ⟨r1, pid1, t1, h, hA, _⟩ | ⟨_, _, _, _, _, h⟩ |
      ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
    all_goals try cases h
    all_goals try (simp [Occurrence.issued.injEq, barArrEm, cntRmwEm, flagSetEm, waitFlagEm,
      waitSigEm, barWaitEm, rsCntRmwEm, fenceEm, sigSetEm] at h; done)
    · obtain ⟨ha, _⟩ := Occurrence.issued.inj h
      obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj ha
      exact hA ch rid hpos rfl hcntArrA
  obtain ⟨iWS, hltWS, hiWS⟩ := hws_ex
  have hb_ws_arrA : HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iWS iArrA :=
    hb_po hltWS hiWS hiArrA rfl rfl
  -- Hop 6: SyncEdge (A21+A22) from peer's sigSet to thr 0's waitSig
  have hsig_ex : ∃ pidL iSig, iSig < iWS ∧
      f.history[iSig]? = some (Occurrence.issued (ringThr G rPrev pidL (thr0 hT)) (sigSetEm G rPrev pidL (thr0 hT) ch ridPrev)) := by
    rcases inv.histClass iWS _ hiWS with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, _, h, _⟩ | ⟨r1, pid1, ch1, rid1, _, h, pidL, iS, hltS, hiS⟩ |
      ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, h, _⟩ |
      ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
    all_goals try cases h
    all_goals try (simp [Occurrence.issued.injEq, waitSigEm, cntRmwEm, flagSetEm, waitFlagEm,
      barArrEm, barWaitEm, rsCntRmwEm, fenceEm, sigSetEm] at h; done)
    · obtain ⟨ha, he⟩ := Occurrence.issued.inj h
      obtain ⟨rfl, rfl, _⟩ := ringThr_inj ha
      have hev := congrArg Emission.event he
      simp only [waitSigEm, Event.wait.injEq, Counter.word.injEq] at hev
      obtain ⟨_, rfl, hseg⟩ := G.symmSigAddr_inj hev.1
      have hrid := G.ringSegment_inj_right hseg; subst hrid
      exact ⟨pidL, iS, hltS, hiS⟩
  obtain ⟨pidL, iSig, hltS, hiS⟩ := hsig_ex
  have hb_sig_ws : HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iSig iWS :=
    hb_sig_to_wait inv hpos hp_rank hltS hiS hiWS
  -- Hop 4-5: PO + RF from pid''s rsCntRmw to pidL's rsCntRmw to pidL's sigSet
  have hlast_ex : ∃ iLast < iSig,
      f.history[iLast]? = some (Occurrence.issued (ringThr G rPrev pidL (thr0 hT)) (rsCntRmwEm G rPrev pidL (thr0 hT) ch ridPrev)) ∧
      (∀ q, ∃ j ≤ iLast, f.history[j]? = some (Occurrence.issued (ringThr G rPrev q (thr0 hT)) (rsCntRmwEm G rPrev q (thr0 hT) ch ridPrev))) := by
    rcases inv.histClass iSig _ hiS with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, _, h⟩ |
      ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ |
      ⟨r1, pid1, ch1, rid1, h, iL, hltL, hiL, hAll⟩ | ⟨_, h⟩
    all_goals try cases h
    all_goals try (simp [Occurrence.issued.injEq, sigSetEm, cntRmwEm, flagSetEm, waitFlagEm,
      waitSigEm, barArrEm, barWaitEm, rsCntRmwEm, fenceEm] at h; done)
    · obtain ⟨ha, he⟩ := Occurrence.issued.inj h
      obtain ⟨rfl, rfl, _⟩ := ringThr_inj ha
      have hev := congrArg Emission.event he
      simp only [sigSetEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
      obtain ⟨_, rfl, hseg⟩ := G.symmSigAddr_inj hev.1
      have hrid := G.ringSegment_inj_right hseg; subst hrid
      exact ⟨iL, hltL, hiL, hAll⟩
  obtain ⟨iLast, hltL, hiL, hAllL⟩ := hlast_ex
  obtain ⟨iR, hleR, hiR⟩ := hAllL pid'
  have hb_rmw_last : iR = iLast ∨ HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iR iLast := by
    by_cases he : iR = iLast
    · exact Or.inl he
    · exact Or.inr (hb_ring_cnt_rmw inv (by omega) hiR hiL)
  have hb_last_sig : HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iLast iSig :=
    hb_po hltL hiL hiS rfl rfl
  -- Hop 3: PO from pid''s thr 0 barWait(B) to rsCntRmw
  have hwb_ex : ∃ iWB < iR,
      f.history[iWB]? = some (Occurrence.issued (ringThr G rPrev pid' (thr0 hT))
        (barWaitEm G T rPrev pid' (thr0 hT) (barRoundB G ch ridPrev))) := by
    rcases inv.histClass iR _ hiR with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, _, _, h⟩ |
      ⟨_, _, _, _, _, h, _⟩ | ⟨r1, pid1, ch1, rid1, h, iWB, hltWB, hiWB⟩ |
      ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
    all_goals try cases h
    all_goals try (simp [Occurrence.issued.injEq, rsCntRmwEm, cntRmwEm, flagSetEm, waitFlagEm,
      waitSigEm, barArrEm, barWaitEm, fenceEm, sigSetEm] at h; done)
    · obtain ⟨ha, he⟩ := Occurrence.issued.inj h
      obtain ⟨rfl, rfl, _⟩ := ringThr_inj ha
      have hev := congrArg Emission.event he
      simp only [rsCntRmwEm, Event.bump.injEq, Bump.mk.injEq, Counter.word.injEq] at hev
      obtain ⟨_, rfl, hseg⟩ := G.rsCntAddr_inj hev.1
      have hrid := G.ringSegment_inj_right hseg; subst hrid
      exact ⟨iWB, hltWB, hiWB⟩
  obtain ⟨iWB, hltWB, hiWB⟩ := hwb_ex
  have hb_wb_rmw : HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iWB iR :=
    hb_po hltWB hiWB hiR rfl rfl
  -- Hop 2: RoundEdge from thr''s barArr(B) to thr 0's barWait(B) on (rPrev, pid')
  obtain ⟨iArrB, hltArrB, hiArrB, hcntArrB, _, hb_arrB_wb⟩ :=
    ctaRoundEdge_hb hclr hrun (t₁ := thr') (barRoundB_pos G ch ridPrev) p hiWB
  -- Hop 1: PO from thr''s rCompute to thr''s barArr(B)
  have hc_ex : ∃ iC < iArrB,
      f.history[iC]? = some (Occurrence.segment (ringThr G rPrev pid' thr')
        (ringThrReadSet G T hT rPrev pid' thr' ch ridPrev)
        (ringThrWriteSet G T hT rPrev pid' thr' ch ridPrev)) := by
    rcases inv.histClass iArrB _ hiArrB with
      ⟨_, _, _, h⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ | ⟨_, _, _, h, _⟩ |
      ⟨_, _, _, _, h, _⟩ | ⟨_, _, _, _, _, h, _⟩ | ⟨r1, pid1, t1, h, _, hB⟩ | ⟨_, _, _, _, _, h⟩ |
      ⟨_, _, _, _, _, h, _⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h, _⟩ | ⟨_, h⟩
    all_goals try cases h
    all_goals try (simp [Occurrence.issued.injEq, barArrEm, cntRmwEm, flagSetEm, waitFlagEm,
      waitSigEm, barWaitEm, rsCntRmwEm, fenceEm, sigSetEm] at h; done)
    · obtain ⟨ha, _⟩ := Occurrence.issued.inj h
      obtain ⟨rfl, rfl, rfl⟩ := ringThr_inj ha
      exact hB ch ridPrev hcntArrB
  obtain ⟨iC, hltC, hiC⟩ := hc_ex
  have hb_c_arrB : HB (ringPTGeomLaunch G T hT persist reach w vals) f.history p iC iArrB :=
    hb_po hltC hiC hiArrB rfl rfl
  refine ⟨iC, by omega, hiC, ?_⟩
  exact Relation.TransGen.trans hb_c_arrB
    (Relation.TransGen.trans hb_arrB_wb
      (Relation.TransGen.trans (hb_trans_le_right hb_wb_rmw hb_rmw_last)
        (Relation.TransGen.trans hb_last_sig
          (Relation.TransGen.trans hb_sig_ws
            (Relation.TransGen.trans hb_ws_arrA hb_arrA_waitA)))))

/-! ## 4. Data-Race Freedom (`ringPTGeom_drf`), Fault Absence (`ringPTGeom_no_fault`), `Safe` -/

/-- Helper proving `False` for any unordered conflicting pair `i < j` in a reachable
`ringPTGeomLaunch` history. -/
private theorem ringPTGeom_drf_ordered {G : D4Geom} {T : Nat} {hT : 2 ≤ T}
    {persist : Bool} {reach : ShmemReach} {w : CellWrites}
    {vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ}
    {s₀ : DistState} (hclr : ClearedPTGeomFlags G s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire)
    {sched : Schedule} {final : Config (RingPTPC G)}
    (hrun : Run (ringPTGeomLaunch G T hT persist reach w vals)
      ((ringPTGeomLaunch G T hT persist reach w vals).initial s₀) sched final)
    {p : Addr} {i j : Nat} {x y : Occurrence} {k k' : AccessKind} {m m' : Mode}
    (hxi : final.history[i]? = some x) (hyj : final.history[j]? = some y)
    (hij : i < j) (hax : x.access p k m) (hay : y.access p k' m')
    (hwr : k.writes = true ∨ k'.writes = true) (hna : ¬ Mode.AtomicFor x.owner y.owner m m')
    (hnhb : ¬ HB (ringPTGeomLaunch G T hT persist reach w vals) final.history p i j) : False := by
  obtain ⟨ps, rs, inv⟩ := ptGeomInv_run hclr hrun
  have hcnt_uniq := prodCntRmw_unique hclr hrun
  have hex := inv.histClass i x hxi
  have hey := inv.histClass j y hyj
  rcases hex with
    ⟨rx, chx, px, rfl⟩ | ⟨rx, chx, px, rfl, _⟩ | ⟨rx, chx, px, rfl, _⟩ |
    ⟨rx, chx, px, rfl, iLx, hltLx, hiLx, hRelLx, hAllLx⟩ | ⟨rx, pidx, tx, chx, rfl, _⟩ |
    ⟨rx, pidx, chx, ridx, _, rfl, _⟩ | ⟨rx, pidx, tx, rfl, _⟩ | ⟨rx, pidx, tx, _, _, rfl⟩ |
    ⟨rx, pidx, tx, chx, ridx, rfl, ⟨iWFx, hltWFx, hiWFx⟩, hWAx⟩ |
    ⟨rx, pidx, chx, ridx, rfl, _⟩ | ⟨rx, pidx, rfl⟩ | ⟨rx, pidx, chx, ridx, rfl, _⟩ | ⟨ax, rfl⟩
  -- 1. x = prodStoreSeg (`gemm_out`)
  · cases k <;> cases m <;> simp [Occurrence.access] at hax
    have hpx_ne : (prodWriteSet G rx chx px).Nonempty := ⟨p, hax⟩
    cases hd : decodeGemm G rx chx px p with
    | none => change (decodeGemm G rx chx px p).isSome = true at hax; simp [hd] at hax
    | some u =>
      rcases u with ⟨seg, t, slot, cl⟩
      obtain ⟨rfl, hown⟩ := decodeGemm_eq_some_iff.mp hd
      rcases hey with
        ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
        ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
        ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
        ⟨ry, pidy, ty, chy, ridy, rfl, ⟨iWFy, hltWFy, hiWFy⟩, _⟩ |
        ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
      · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
        cases hd2 : decodeGemm G ry chy py (G.gemmAddr rx seg t slot chx cl) with
        | none => change (decodeGemm G ry chy py _).isSome = true at hay; simp [hd2] at hay
        | some u2 =>
          obtain ⟨haddr, hown2⟩ := decodeGemm_eq_some_iff.mp hd2
          obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩ := G.gemmAddr_inj haddr
          have hp_eq : px = py := hown.symm.trans hown2; subst hp_eq
          exact Nat.ne_of_lt hij ((inv.prodMilestones rx chx px).2.2.1 hpx_ne i j hxi hyj)
      · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, cntAddr] at this
      · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, flagAddr] at this
      · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
        simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [gemmAddr, cntAddr] at this
      · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, flagAddr] at this
      · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, symmSigAddr] at this
      · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
      · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
      · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
        · rcases hay with ⟨t2, cl2, slot2, _, _, haddr⟩ | ⟨_, t2, cl2, _, _, haddr⟩
          · obtain ⟨rfl, _, _, _, rfl, _⟩ := G.gemmAddr_inj haddr
            obtain ⟨iSt, _, hiSt, hb_wf⟩ := prod_to_waitFlag_hb inv (p' := px) hiWFy
            have hi_eq : i = iSt := (inv.prodMilestones rx chx px).2.2.1 hpx_ne i iSt hxi hiSt
            subst hi_eq
            exact hnhb (Relation.TransGen.trans hb_wf (hb_po hltWFy hiWFy hyj rfl rfl))
          · have := congrArg Addr.region haddr; simp [gemmAddr, symmBufAddr] at this
        · change (if (ridy.val + 1 == G.numRanks) then (decodeOutThr G T hT ry chy pidy ty _).isSome
                  else (decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty _).isSome) = true at hay
          split at hay <;> simp [decodeOutThr, decodeSymmBufThr, gemmAddr] at hay
      · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, rsCntAddr] at this
      · simp [Occurrence.access, fenceEm, Event.accesses] at hay
      · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
        have := congrArg Addr.region hay.2.1; simp [gemmAddr, symmSigAddr] at this
      · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- 2. x = cntRmwEm (`cntAddr rx chx`)
  · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, iLy, hltLy, hiLy, hRelLy, hAllLy⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ |
      ⟨ry, pidy, chy, ridy, _, rfl, _⟩ | ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
      ⟨ry, pidy, ty, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
      ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      exact cntAddr_not_in_prodWriteSet' G ry rx chy chx py hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, haddr, rfl⟩ := hay; obtain ⟨rfl, rfl⟩ := G.cntAddr_inj haddr
      exact hna (by simp [Occurrence.owner, cntRmwEm, Mode.AtomicFor, Scope.covers, prodAgent, prodCta, Agent.rankOf])
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, flagAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; obtain ⟨rfl, rfl⟩ := G.cntAddr_inj hay
      obtain ⟨iR, hleR, hiR⟩ := hAllLy px
      have hi_eq : i = iR := hcnt_uniq rx chx px i iR hxi hiR; subst hi_eq
      have hb_to_last : i = iLy ∨ HB (ringPTGeomLaunch G T hT persist reach w vals) final.history (G.cntAddr rx chx) i iLy := by
        by_cases he : i = iLy
        · exact Or.inl he
        · exact Or.inr (hb_prod_cnt_rmw (by omega) hiR hiLy (fun q z _ hql hqz => hRelLy q z (Nat.le_of_lt hql) hqz))
      exact hnhb (hb_trans_le hb_to_last (hb_po hltLy hiLy hyj rfl rfl))
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, flagAddr] at this
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, symmSigAddr] at this
    · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
    · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, _, haddr⟩ | ⟨_, _, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [cntAddr, gemmAddr, symmBufAddr] at this)
      · exact cntAddr_not_in_ringThrWriteSet' G T hT ry rx pidy ty chy chx ridy hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- 3. x = flagSetEm (`flagAddr rx chx`)
  · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
      ⟨ry, pidy, ty, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
      ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      change (decodeGemm G ry chy py (G.flagAddr rx chx)).isSome = true at hay; simp [decodeGemm, flagAddr] at hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, cntAddr] at this
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, haddr, rfl⟩ := hay; obtain ⟨rfl, rfl⟩ := G.flagAddr_inj haddr
      exact hna (by cases persist <;> simp [Occurrence.owner, flagSetEm, Mode.AtomicFor, Scope.covers, prodAgent, prodCta, Agent.rankOf])
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [flagAddr, cntAddr] at this
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      obtain ⟨rfl, haddr, rfl⟩ := hay; obtain ⟨rfl, rfl⟩ := G.flagAddr_inj haddr
      exact hna (by cases persist <;> simp [Occurrence.owner, flagSetEm, waitFlagEm, Mode.AtomicFor, Scope.covers,
        prodAgent, prodCta, ringThr, ringCta, Agent.rankOf])
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, symmSigAddr] at this
    · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
    · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, _, haddr⟩ | ⟨_, _, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [flagAddr, gemmAddr, symmBufAddr] at this)
      · change (if (ridy.val + 1 == G.numRanks) then (decodeOutThr G T hT ry chy pidy ty (G.flagAddr rx chx)).isSome
                else (decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty (G.flagAddr rx chx)).isSome) = true at hay
        split at hay <;> simp [decodeOutThr, decodeSymmBufThr, flagAddr] at hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- 4. x = prodResetSeg (`cntAddr rx chx`)
  · cases k <;> cases m <;> simp [Occurrence.access] at hax
    simp [prodResetSet] at hax; subst hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
      ⟨ry, pidy, ty, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
      ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      exact cntAddr_not_in_prodWriteSet' G ry rx chy chx py hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, haddr, rfl⟩ := hay; obtain ⟨rfl, rfl⟩ := G.cntAddr_inj haddr
      obtain ⟨iR, hleR, hiR⟩ := hAllLx py
      have hj_eq : j = iR := hcnt_uniq rx chx py j iR hyj hiR; omega
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, flagAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; obtain ⟨rfl, rfl⟩ := G.cntAddr_inj hay
      have hpx_py : px = py := by
        rcases inv.prodState rx chx with ⟨_, hvals, _⟩ | ⟨_, pL, _, hoth, _⟩
        · have hx7 : ps rx chx px = 7 := by
            by_contra hne7; exact (inv.prodMilestones rx chx px).2.2.2.2.2.1 hne7 i hxi
          have := hvals px; omega
        · have hx7 : ps rx chx px = 7 := by
            by_contra hne7; exact (inv.prodMilestones rx chx px).2.2.2.2.2.1 hne7 i hxi
          have hy7 : ps rx chx py = 7 := by
            by_contra hne7; exact (inv.prodMilestones rx chx py).2.2.2.2.2.1 hne7 j hyj
          have h1 : px = pL := by by_contra hne; have := hoth px hne; omega
          have h2 : py = pL := by by_contra hne; have := hoth py hne; omega
          exact h1.trans h2.symm
      subst hpx_py
      exact Nat.ne_of_lt hij ((inv.prodMilestones rx chx px).2.2.2.2.2.2 i j hxi hyj)
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, flagAddr] at this
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, symmSigAddr] at this
    · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
    · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, _, haddr⟩ | ⟨_, _, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [cntAddr, gemmAddr, symmBufAddr] at this)
      · exact cntAddr_not_in_ringThrWriteSet' G T hT ry rx pidy ty chy chx ridy hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [cntAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- 5. x = waitFlagEm (`flagAddr rx chx`)
  · simp [Occurrence.access, waitFlagEm, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
      ⟨ry, pidy, ty, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
      ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      change (decodeGemm G ry chy py (G.flagAddr rx chx)).isSome = true at hay; simp [decodeGemm, flagAddr] at hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, cntAddr] at this
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, haddr, rfl⟩ := hay; obtain ⟨rfl, rfl⟩ := G.flagAddr_inj haddr
      exact hna (by cases persist <;> simp [Occurrence.owner, flagSetEm, waitFlagEm, Mode.AtomicFor, Scope.covers,
        prodAgent, prodCta, ringThr, ringCta, Agent.rankOf])
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [flagAddr, cntAddr] at this
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      obtain ⟨rfl, _, _⟩ := hay; simp [AccessKind.writes] at hwr
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, symmSigAddr] at this
    · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
    · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, _, haddr⟩ | ⟨_, _, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [flagAddr, gemmAddr, symmBufAddr] at this)
      · change (if (ridy.val + 1 == G.numRanks) then (decodeOutThr G T hT ry chy pidy ty (G.flagAddr rx chx)).isSome
                else (decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty (G.flagAddr rx chx)).isSome) = true at hay
        split at hay <;> simp [decodeOutThr, decodeSymmBufThr, flagAddr] at hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [flagAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- 6. x = waitSigEm (`symmSigAddr`)
  · simp [Occurrence.access, waitSigEm, Event.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
      ⟨ry, pidy, ty, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
      ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, symmSigAddr] at hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, cntAddr] at this
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, flagAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [symmSigAddr, cntAddr] at this
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, flagAddr] at this
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      obtain ⟨rfl, _, _⟩ := hay; simp [AccessKind.writes] at hwr
    · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
    · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, _, haddr⟩ | ⟨_, _, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [symmSigAddr, gemmAddr, symmBufAddr] at this)
      · change (if (ridy.val + 1 == G.numRanks) then (decodeOutThr G T hT ry chy pidy ty _).isSome
                else (decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty _).isSome) = true at hay
        split at hay <;> simp [decodeOutThr, decodeSymmBufThr, symmSigAddr] at hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, _, rfl⟩ := hay; exact hna (by simp [Mode.AtomicFor])
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- 7. x = barArrEm (no word accesses!)
  · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hax
  -- 8. x = barWaitEm (no word accesses!)
  · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hax
  -- 9. x = ringComputeSeg (reads `gemm_out`/`symm_reduced_topk`, writes `symm_reduced_topk`/`moe_out`)
  · cases k <;> cases m <;> simp [Occurrence.access] at hax
    · -- x reads `p ∈ ringThrReadSet` ⇒ y MUST write `p`!
      have hwy : k'.writes = true := hwr.resolve_left (by simp [AccessKind.writes])
      rcases hax with ⟨tx0, clx0, slotx0, hownP, hownT, rfl⟩ | ⟨hnezx, tx0, clx0, hownP, hownT, rfl⟩
      · -- x reads `gemmAddr` → y must be prodStoreSeg (impossible since prodStore < waitFlag < rCompute!)
        rcases hey with
          ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
          ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
          ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
          ⟨ry, pidy, ty, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
          ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
        · cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at hay hwy
          have hpy_ne : (prodWriteSet G ry chy py).Nonempty := ⟨_, hay⟩
          cases hd : decodeGemm G ry chy py (G.gemmAddr rx (G.ringSegment rx ridx) tx0 slotx0 chx clx0) with
          | none => change (decodeGemm G ry chy py _).isSome = true at hay; simp [hd] at hay
          | some u =>
            obtain ⟨haddr, _⟩ := decodeGemm_eq_some_iff.mp hd
            obtain ⟨rfl, _, _, _, rfl, _⟩ := G.gemmAddr_inj haddr
            obtain ⟨iSt, hltSt, hiSt, _⟩ :=
              prod_to_waitFlag_hb (reach := reach) (w := w) (p := G.gemmAddr rx (G.ringSegment rx ridx) tx0 slotx0 chx clx0)
                inv (p' := py) hiWFx
            have hj_eq : j = iSt := (inv.prodMilestones rx chx py).2.2.1 hpy_ne j iSt hyj hiSt
            omega
        · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [gemmAddr, cntAddr] at this
        · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [gemmAddr, flagAddr] at this
        · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
          simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [gemmAddr, cntAddr] at this
        · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay; rw [hay.1] at hwy; cases hwy
        · simp [Occurrence.access, waitSigEm, Event.accesses] at hay; rw [hay.1] at hwy; cases hwy
        · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
        · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
        · cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at hay hwy
          change (if (ridy.val + 1 == G.numRanks) then (decodeOutThr G T hT ry chy pidy ty _).isSome
                  else (decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty _).isSome) = true at hay
          split at hay <;> simp [decodeOutThr, decodeSymmBufThr, gemmAddr] at hay
        · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [gemmAddr, rsCntAddr] at this
        · simp [Occurrence.access, fenceEm, Event.accesses] at hay
        · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [gemmAddr, symmSigAddr] at this
        · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · -- x reads `symmBufAddr` (ridx > 0) → y must write `symmBufAddr` (impossible by 9-hop chain!)
        have hposx : 0 < ridx.val := by omega
        obtain ⟨iWAx, hltWAx, hiWAx⟩ := hWAx hposx
        rcases hey with
          ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
          ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
          ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
          ⟨ry, pidy, ty, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
          ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
        · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
          change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, symmBufAddr] at hay
        · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [symmBufAddr, cntAddr] at this
        · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [symmBufAddr, flagAddr] at this
        · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
          simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [symmBufAddr, cntAddr] at this
        · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay; rw [hay.1] at hwy; cases hwy
        · simp [Occurrence.access, waitSigEm, Event.accesses] at hay; rw [hay.1] at hwy; cases hwy
        · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
        · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
        · cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at hay hwy
          have hwy_ne : (ringThrWriteSet G T hT ry pidy ty chy ridy).Nonempty := ⟨_, hay⟩
          change (if (ridy.val + 1 == G.numRanks) then (decodeOutThr G T hT ry chy pidy ty _).isSome
                  else (decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty _).isSome) = true at hay
          split at hay
          · simp [decodeOutThr, symmBufAddr] at hay
          · cases hd : decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty
                (G.symmBufAddr rx (G.ringSegment rx ridx) tx0 chx clx0) with
            | none => simp [hd] at hay
            | some u =>
              obtain ⟨haddr, _, _⟩ := decodeSymmBufThr_eq_some_iff.mp hd
              obtain ⟨hpeer, hseg, _, rfl, _⟩ := G.symmBufAddr_inj haddr
              have hry : ry = G.ringPrev rx := by rw [hpeer, G.ringPrev_ringPeer]
              subst hry
              have hridy : ridy = ⟨ridx.val - 1, by have := ridx.isLt; omega⟩ := by
                have hseg' : G.ringSegment (G.ringPrev rx) ridy =
                    G.ringSegment (G.ringPrev rx) ⟨ridx.val - 1, by have := ridx.isLt; omega⟩ := by
                  rw [← hseg, G.ringSegment_prev_pred rx ridx hposx]
                exact G.ringSegment_inj_right hseg'
              rw [hridy] at hwy_ne hyj
              obtain ⟨iC, hltC, hiC, _⟩ :=
                ringPrev_to_barAWait_hb hclr hrun inv fsrc wsrc
                  (p := G.symmBufAddr rx (G.ringSegment rx ridx) tx0 chx clx0)
                  (pid' := pidy) (thr' := ty) hposx rfl hiWAx
              have hj_eq : j = iC := (inv.ringMilestones (G.ringPrev rx) pidy ty chx
                ⟨ridx.val - 1, by have := ridx.isLt; omega⟩).2.2.2.2.2.1 hwy_ne j iC hyj hiC
              omega
        · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [symmBufAddr, rsCntAddr] at this
        · simp [Occurrence.access, fenceEm, Event.accesses] at hay
        · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
          have := congrArg Addr.region hay.2.1; simp [symmBufAddr, symmSigAddr] at this
        · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
    · -- x writes `p ∈ ringThrWriteSet` (either `moe_out` or `symm_reduced_topk`)
      have hwx_ne : (ringThrWriteSet G T hT rx pidx tx chx ridx).Nonempty := ⟨p, hax⟩
      change (if (ridx.val + 1 == G.numRanks) then (decodeOutThr G T hT rx chx pidx tx p).isSome
              else (decodeSymmBufThr G T hT (G.ringPeer rx) (G.ringSegment rx ridx) chx pidx tx p).isSome) = true at hax
      by_cases hlastx : (ridx.val + 1 == G.numRanks) = true
      · -- x writes `moe_out`: unique `(rx, pidx, tx, chx, ridx)` writer, never read!
        simp only [hlastx, ↓reduceIte] at hax
        cases hd : decodeOutThr G T hT rx chx pidx tx p with
        | none => simp [hd] at hax
        | some u =>
          rcases u with ⟨tx0, clx0⟩
          obtain ⟨rfl, hownP, hownT⟩ := decodeOutThr_eq_some_iff.mp hd
          rcases hey with
            ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
            ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
            ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
            ⟨ry, pidy, ty, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
            ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, outAddr] at hay
          · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, cntAddr] at this
          · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, flagAddr] at this
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [outAddr, cntAddr] at this
          · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, flagAddr] at this
          · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, symmSigAddr] at this
          · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
          · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            · rcases hay with ⟨_, _, _, _, _, haddr⟩ | ⟨_, _, _, _, _, haddr⟩ <;>
                (have := congrArg Addr.region haddr; simp [outAddr, gemmAddr, symmBufAddr] at this)
            · change (if (ridy.val + 1 == G.numRanks) then (decodeOutThr G T hT ry chy pidy ty _).isSome
                      else (decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty _).isSome) = true at hay
              by_cases hlasty : (ridy.val + 1 == G.numRanks) = true
              · simp only [hlasty, ↓reduceIte] at hay
                cases hd2 : decodeOutThr G T hT ry chy pidy ty (G.outAddr rx tx0 chx clx0) with
                | none => simp [hd2] at hay
                | some u2 =>
                  obtain ⟨haddr, hownPy, hownTy⟩ := decodeOutThr_eq_some_iff.mp hd2
                  obtain ⟨rfl, rfl, rfl, rfl⟩ := G.outAddr_inj haddr
                  have hpid_eq : pidx = pidy := hownP.symm.trans hownPy
                  have hthr_eq : tx = ty := hownT.symm.trans hownTy
                  have hrid_eq : ridx = ridy := Fin.ext (by simp only [beq_iff_eq] at hlastx hlasty; omega)
                  subst hpid_eq; subst hthr_eq; subst hrid_eq
                  exact Nat.ne_of_lt hij ((inv.ringMilestones rx pidx tx chx ridx).2.2.2.2.2.1 hwx_ne i j hxi hyj)
              · simp only [hlasty, Bool.false_eq_true, ↓reduceIte] at hay
                simp [decodeSymmBufThr, outAddr] at hay
          · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, rsCntAddr] at this
          · simp [Occurrence.access, fenceEm, Event.accesses] at hay
          · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [outAddr, symmSigAddr] at this
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · -- x writes `symmBufAddr (ringPeer rx) (ringSegment rx ridx) tx0 chx clx0`
        simp only [hlastx, Bool.false_eq_true, ↓reduceIte] at hax
        cases hd : decodeSymmBufThr G T hT (G.ringPeer rx) (G.ringSegment rx ridx) chx pidx tx p with
        | none => simp [hd] at hax
        | some u =>
          rcases u with ⟨tx0, clx0⟩
          obtain ⟨rfl, hownP, hownT⟩ := decodeSymmBufThr_eq_some_iff.mp hd
          rcases hey with
            ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
            ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
            ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
            ⟨ry, pidy, ty, chy, ridy, rfl, _, hWAy⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
            ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, symmBufAddr] at hay
          · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, cntAddr] at this
          · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, flagAddr] at this
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [symmBufAddr, cntAddr] at this
          · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, flagAddr] at this
          · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, symmSigAddr] at this
          · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
          · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
            · -- y reads `symmBufAddr` → 9-hop cross-rank per-thread HB chain!
              rcases hay with ⟨_, _, _, _, _, haddr⟩ | ⟨hnezy, ty0, cly0, _, _, haddr⟩
              · have := congrArg Addr.region haddr; simp [symmBufAddr, gemmAddr] at this
              · obtain ⟨rfl, hseg, _, rfl, _⟩ := G.symmBufAddr_inj haddr
                have hposy : 0 < ridy.val := by omega
                have hrx_prev : rx = G.ringPrev (G.ringPeer rx) := (G.ringPrev_ringPeer rx).symm
                have hridx_pred : ridx = ⟨ridy.val - 1, by have := ridy.isLt; omega⟩ := by
                  have h1 := G.ringSegment_prev_pred (G.ringPeer rx) ridy hposy
                  rw [G.ringPrev_ringPeer] at h1
                  exact G.ringSegment_inj_right (hseg.trans h1.symm)
                obtain ⟨iWAy, hltWAy, hiWAy⟩ := hWAy hposy
                obtain ⟨iC, _, hiC, hb_wa⟩ :=
                  ringPrev_to_barAWait_hb hclr hrun inv fsrc wsrc
                    (p := G.symmBufAddr (G.ringPeer rx) (G.ringSegment rx ridx) tx0 chx clx0)
                    (pid' := pidx) (thr' := tx) hposy rfl hiWAy
                rw [G.ringPrev_ringPeer, ← hridx_pred] at hiC
                have hi_eq : i = iC := (inv.ringMilestones rx pidx tx chx ridx).2.2.2.2.2.1 hwx_ne i iC hxi hiC
                subst hi_eq
                exact hnhb (Relation.TransGen.trans hb_wa (hb_po hltWAy hiWAy hyj rfl rfl))
            · -- y writes `symmBufAddr` → same `(rx, pidx, tx, chx, ridx)`, unique!
              change (if (ridy.val + 1 == G.numRanks) then (decodeOutThr G T hT ry chy pidy ty _).isSome
                      else (decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty _).isSome) = true at hay
              by_cases hlasty : (ridy.val + 1 == G.numRanks) = true
              · simp only [hlasty, ↓reduceIte] at hay; simp [decodeOutThr, symmBufAddr] at hay
              · simp only [hlasty, Bool.false_eq_true, ↓reduceIte] at hay
                cases hd2 : decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty
                    (G.symmBufAddr (G.ringPeer rx) (G.ringSegment rx ridx) tx0 chx clx0) with
                | none => simp [hd2] at hay
                | some u2 =>
                  obtain ⟨haddr, hownPy, hownTy⟩ := decodeSymmBufThr_eq_some_iff.mp hd2
                  obtain ⟨hpeer, hseg, rfl, rfl, rfl⟩ := G.symmBufAddr_inj haddr
                  have hry : rx = ry := G.ringPeer_inj hpeer; subst hry
                  have hrid : ridx = ridy := G.ringSegment_inj_right hseg; subst hrid
                  have hpid_eq : pidx = pidy := hownP.symm.trans hownPy; subst hpid_eq
                  have hthr_eq : tx = ty := hownT.symm.trans hownTy; subst hthr_eq
                  exact Nat.ne_of_lt hij ((inv.ringMilestones rx pidx tx chx ridx).2.2.2.2.2.1 hwx_ne i j hxi hyj)
          · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, rsCntAddr] at this
          · simp [Occurrence.access, fenceEm, Event.accesses] at hay
          · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
            have := congrArg Addr.region hay.2.1; simp [symmBufAddr, symmSigAddr] at this
          · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- 10. x = rsCntRmwEm (`rsCntAddr`, `.atomic .sys .acqRel`)
  · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
      ⟨ry, pidy, ty, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
      ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, rsCntAddr] at hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [rsCntAddr, cntAddr] at this
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [rsCntAddr, flagAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [rsCntAddr, cntAddr] at this
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [rsCntAddr, flagAddr] at this
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [rsCntAddr, symmSigAddr] at this
    · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
    · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, _, haddr⟩ | ⟨_, _, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [rsCntAddr, gemmAddr, symmBufAddr] at this)
      · change (if (ridy.val + 1 == G.numRanks) then (decodeOutThr G T hT ry chy pidy ty _).isSome
                else (decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty _).isSome) = true at hay
        split at hay <;> simp [decodeOutThr, decodeSymmBufThr, rsCntAddr] at hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, _, rfl⟩ := hay
      exact hna (by simp [Mode.AtomicFor, Scope.covers])
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [rsCntAddr, symmSigAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- 11. x = fenceEm (no accesses)
  · simp [Occurrence.access, fenceEm, Event.accesses] at hax
  -- 12. x = sigSetEm (`symmSigAddr`, `.shmem .release`)
  · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hax
    obtain ⟨rfl, rfl, rfl⟩ := hax
    rcases hey with
      ⟨ry, chy, py, rfl⟩ | ⟨ry, chy, py, rfl, _⟩ | ⟨ry, chy, py, rfl, _⟩ |
      ⟨ry, chy, py, rfl, _⟩ | ⟨ry, pidy, ty, chy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, _, rfl, _⟩ |
      ⟨ry, pidy, ty, rfl, _⟩ | ⟨ry, pidy, ty, _, _, rfl⟩ |
      ⟨ry, pidy, ty, chy, ridy, rfl, _⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ |
      ⟨ry, pidy, rfl⟩ | ⟨ry, pidy, chy, ridy, rfl, _⟩ | ⟨ay, rfl⟩
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      change (decodeGemm G ry chy py _).isSome = true at hay; simp [decodeGemm, symmSigAddr] at hay
    · simp [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, cntAddr] at this
    · simp [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, flagAddr] at this
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      simp [prodResetSet] at hay; have := congrArg Addr.region hay; simp [symmSigAddr, cntAddr] at this
    · simp [Occurrence.access, waitFlagEm, Event.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, flagAddr] at this
    · simp [Occurrence.access, waitSigEm, Event.accesses] at hay
      obtain ⟨rfl, _, rfl⟩ := hay; exact hna (by simp [Mode.AtomicFor])
    · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hay
    · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hay
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · rcases hay with ⟨_, _, _, _, _, haddr⟩ | ⟨_, _, _, _, _, haddr⟩ <;>
          (have := congrArg Addr.region haddr; simp [symmSigAddr, gemmAddr, symmBufAddr] at this)
      · change (if (ridy.val + 1 == G.numRanks) then (decodeOutThr G T hT ry chy pidy ty _).isSome
                else (decodeSymmBufThr G T hT (G.ringPeer ry) (G.ringSegment ry ridy) chy pidy ty _).isSome) = true at hay
        split at hay <;> simp [decodeOutThr, decodeSymmBufThr, symmSigAddr] at hay
    · simp [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses] at hay
      have := congrArg Addr.region hay.2.1; simp [symmSigAddr, rsCntAddr] at this
    · simp [Occurrence.access, fenceEm, Event.accesses] at hay
    · simp [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses] at hay
      obtain ⟨rfl, _, rfl⟩ := hay; exact hna (by simp [Mode.AtomicFor])
    · cases k' <;> cases m' <;> simp [Occurrence.access] at hay
  -- 13. x = idle segment (no accesses)
  · cases k <;> cases m <;> simp [Occurrence.access] at hax

/-- Data-race freedom for `ringPTGeomLaunch` at **arbitrary** `G : D4Geom` and `T ≥ 2`
under A21 (`d4_ring_signal_fence_cumulative`) and A22 (`d4_ring_signal_wait_acquire`) only,
using zero `CountingEdge`s. -/
theorem ringPTGeom_drf (G : D4Geom) (T : Nat) (hT : 2 ≤ T) (persist : Bool)
    (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedPTGeomFlags G s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    DRF (ringPTGeomLaunch G T hT persist reach w vals) s₀ := by
  intro sched final hrun hrace
  obtain ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, hax, hay, hwr, hna, hnhb⟩ := hrace
  exact ringPTGeom_drf_ordered hclr fsrc wsrc hrun hxi hyj hij hax hay hwr hna hnhb

end

#axiomsClean ctaRoundEdge_hb
#axiomsClean ringPTGeom_drf

end VeriTile.Bench.MoeReduceRS.OtherGeomRingPerThread
