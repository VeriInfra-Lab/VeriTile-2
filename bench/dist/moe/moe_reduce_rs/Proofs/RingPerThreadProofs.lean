import bench.dist.moe.moe_reduce_rs.Proofs.RingPerThreadInv
import bench.dist.moe.moe_reduce_rs.Proofs.Reference
import VeriTile.Dist.Roster
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 2: Per-Thread Ring Proofs

Sits **beside** the 6 unchanged signed D4 rows (`RingConsumerSound`, `RingConsumerDRF`,
`RingConsumerComplete`, `RingConsumerImplements`, `A2AConsumerComplete`,
`A2AConsumerImplements`). Proves the full unsigned judgment suite directly for the
per-thread ring kernel launch `ringPTLaunch T persist reach w vals` (`T ≥ 2` explicit
per-thread agents per ring CTA coordinated by explicit 5-round `T`-thread CTA barriers,
zero `CountingEdge`s, explicit A21 `d4_ring_signal_fence_cumulative` and A22
`d4_ring_signal_wait_acquire` on the cross-rank ring signal edge):

- `ctaRoundEdge_hb`: any round-`k` CTA barrier wait by thread `t₂` has a `RoundEdge` (hence
  `HB`) from every sibling thread `t₁`'s `k`-th barrier arrival on `ctaBar r pid` (via
  `ringPerThread_sound.no_lag`, zero `CountingEdge`s).
- `ringPerThread_hb`: explicit happens-before ordering for both producer-to-ring GEMM
  payload handoffs and the 9-hop cross-rank per-thread `symmBuf` handoff (`r0Compute` on
  sender thread `t` → CTA barrier #1 → thread 0 `rs_counter` RMW → last-arriver `signal_op`
  → peer thread 0 `signal_wait_until` → CTA barrier #3 → receiver thread `t` `r1Compute`).
- `ringPerThread_drf`: intra-CTA and inter-CTA/cross-rank data-race freedom across all
  `T` threads per CTA and both ranks.
- `ringPerThread_no_fault` & `ringPerThread_safe`: absence of faults along every reachable
  run and combined `Safe` judgment.
- `ringPerThread_can_complete`: `CanCompleteFromEveryPrefix` (zero trust assumptions) via
  strictly decreasing global-minimum progress measure over all producers and `4 * T` ring
  threads.
- `ringPerThread_completes`: `Completes` under A21/A22.
- `ringPerThread_implements_all`: `ImplementsAll` against `Reference.output` in both ring
  order `(r + peer r)` and canonical order `(0 + 1)` for every `(r, pid, t)`, plus
  `cntAddr r = 0` and exact untouched-cell frame `¬ IsRingPTCell T p → final.mem.cell p = s₀.cell p`.
-/

namespace VeriTile.Bench.MoeReduceRS.RingPerThread

open VeriTile VeriTile.Triton VeriTile.Dist
open scoped BigOperators

noncomputable section

/-! ## 1. Auxiliary History, `RoundEdge`, and `ReadsFrom` Lemmas -/

private theorem no_initiate_in_trace {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {c : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ c ps rs) :
    ∀ a tr, (a, Event.initiate tr) ∉ c.trace := by
  intro a tr hmem
  obtain ⟨o, ho, hev⟩ := List.mem_filterMap.mp hmem
  obtain ⟨i, hi, hoeq⟩ := List.mem_iff_getElem.mp ho
  have hcls := inv.ms.histClassify i c.history[i] (List.getElem?_eq_getElem hi)
  rw [hoeq] at hcls
  rcases hcls with ⟨r, j, rfl, _⟩ | ⟨r, j, rfl, _⟩ | ⟨r, j, rfl, _⟩ | ⟨r, j, rfl, _⟩ |
    ⟨r, j, rfl⟩ | ⟨r, pid, t, rfl, _⟩ | ⟨r, pid, t, rfl, _⟩ | ⟨r, pid, t, rfl, _⟩ |
    ⟨r, pid, t, k, rfl, _, _⟩ | ⟨r, pid, rfl, _⟩ | ⟨r, pid, rfl⟩ | ⟨r, pid, rfl, _⟩ |
    ⟨r, pid, rfl, _⟩ | ⟨r, pid, t, rfl, _⟩ | ⟨r, pid, rfl, _⟩ | ⟨r, pid, rfl, _⟩ |
    ⟨r, pid, t, rfl⟩ <;>
    simp [Occurrence.event?, prodStoreOcc, prodResetOcc, ringR0Occ, ringR1Occ,
      cntRmwEm, flagSetEm, waitFlagEm, barArrEm, barWaitEm, rsCntRmwEm, fenceEm,
      sigSetEm, waitSigEm] at hev

private theorem no_inFlight_of_inv {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {c : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ c ps rs) (p : Addr) :
    ¬ InFlight c.trace p := by
  intro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have h0 : c.trace.countP (fun x => x.2 = .initiate t) = 0 :=
    List.countP_eq_zero.mpr (fun x hx => by simp; intro he; exact no_initiate_in_trace inv x.1 t (he ▸ hx))
  omega

private theorem no_pendingFence_of_inv {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {c : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ c ps rs) (x : Emission) :
    ¬ PendingFence c.toMachine x := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [show c.toMachine.pending = [] from inv.noPending] at ho; cases ho)

private theorem seg_access_iff {p : Addr} {a : Agent} {R W : Set Addr} {ak : AccessKind} {m : Mode} :
    Occurrence.access p (.segment a R W) ak m ↔ (ak = .load ∧ m = .plain ∧ p ∈ R) ∨ (ak = .store ∧ m = .plain ∧ p ∈ W) := by
  cases ak <;> cases m <;> simp [Occurrence.access]

private theorem hb_po {l : Launch PTPC} {h : History} {p : Addr} {i j : Nat}
    {x y : Occurrence} {a : Agent}
    (hi : h[i]? = some x) (hj : h[j]? = some y) (hlt : i < j)
    (hx : x.program? = some a) (hy : y.program? = some a) :
    HB l h p i j :=
  .single ⟨x, y, hi, hj, hlt, .inl ⟨a, hx, hy⟩⟩

private theorem hb_sync {l : Launch PTPC} {h : History} {p : Addr} {i j : Nat}
    {rel acq : Agent × Event} {c : Counter} {m m' : Mode}
    (atRel : (h[i]? >>= Occurrence.event?) = some rel)
    (atAcq : (h[j]? >>= Occurrence.event?) = some acq)
    (hrel : rel.2.releaseOf? = some (c, m))
    (hacq : acq.2.acquireOf? = some (c, m'))
    (hpairs : Mode.Pairs l.reach p rel.1 acq.1 m m')
    (hrf : ReadsFrom h i j c) :
    HB l h p i j :=
  SyncEdge.hb_of_readsFrom ⟨c, m, m', hrel, hacq, hpairs⟩ atRel atAcq hrel hrf

private theorem ctaBar_bump_classify {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    {h : History} (ms : PTMilestones T hT persist ps rs h)
    {r pid : Fin 2} {o : Occurrence} (ho : o ∈ h)
    {ae : Agent × Event} (hev : o.event? = some ae)
    {b : Bump} (hb : ae.2.bump? = some b) (hc : b.counter = ctaBar r pid) :
    (∃ t : Fin T, o = .issued (ringThr r pid t) (barArrEm r pid t) ∧
      ae = (ringThr r pid t, .bump ⟨ctaBar r pid, .add, 1, .atomic .cta .release⟩)) := by
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ho
  have hcls := ms.histClassify i h[i] (List.getElem?_eq_getElem hi)
  rcases hcls with ⟨r', j', h1, _⟩ | ⟨r', j', h1, _⟩ | ⟨r', j', h1, _⟩ | ⟨r', j', h1, _⟩ |
    ⟨r', j', h1⟩ | ⟨r', p', t', h1, _⟩ | ⟨r', p', t', h1, _⟩ | ⟨r', p', t', h1, _⟩ |
    ⟨r', p', t', k', h1, _, _⟩ | ⟨r', p', h1, _⟩ | ⟨r', p', h1⟩ | ⟨r', p', h1, _⟩ |
    ⟨r', p', h1, _⟩ | ⟨r', p', t', h1, _⟩ | ⟨r', p', h1, _⟩ | ⟨r', p', h1, _⟩ |
    ⟨r', p', t', h1⟩
  all_goals rw [h1] at hev
  all_goals try (simp [Occurrence.event?, prodStoreOcc, prodResetOcc, ringR0Occ, ringR1Occ] at hev; done)
  all_goals simp only [Occurrence.event?, Option.some.injEq] at hev; subst hev
  all_goals try (simp [cntRmwEm, flagSetEm, waitFlagEm, barWaitEm, rsCntRmwEm, fenceEm,
    sigSetEm, waitSigEm, Event.bump?] at hb; try (subst hb; simp [ctaBar] at hc))
  · simp only [barArrEm, Option.some.injEq] at hb; subst hb
    obtain ⟨rfl, rfl⟩ := ctaBar_inj hc
    exact ⟨t', h1, rfl⟩

private theorem barArrivalsIn_eq_trace_arrivals {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    {h : History} (ms : PTMilestones T hT persist ps rs h)
    {r pid : Fin 2} (n : Nat) (who : Agent) :
    barArrivalsIn h n r pid who = Trace.arrivals ((h.take n).filterMap Occurrence.event?) who (ctaBar r pid) := by
  unfold barArrivalsIn Trace.arrivals
  have hall : ∀ ae ∈ (h.take n).filterMap Occurrence.event?,
      decide (ae.1 = who ∧ ae.2.bump? = some ⟨ctaBar r pid, .add, 1, .atomic .cta .release⟩) =
      decide (ae.1 = who ∧ ae.2.bump?.map Bump.counter = some (ctaBar r pid)) := by
    intro ae hae
    obtain ⟨o, ho, hev⟩ := List.mem_filterMap.mp hae
    have ho' : o ∈ h := List.mem_of_mem_take ho
    cases hbm : ae.2.bump? with
    | none => simp
    | some b =>
      by_cases hc : b.counter = ctaBar r pid
      · obtain ⟨t, _, hae_eq⟩ := ctaBar_bump_classify ms ho' hev hbm hc
        rw [hae_eq] at hbm; simp only [Event.bump?, Option.some.injEq] at hbm; subst hbm
        simp
      · have hne : b ≠ ⟨ctaBar r pid, .add, 1, .atomic .cta .release⟩ := fun e => hc (by rw [e])
        simp [hc, hne]
  exact List.countP_congr (fun ae hae => by rw [hall ae hae])

private theorem barArrivalsIn_step_at {h : History} {n : Nat} {r pid : Fin 2} {who : Agent}
    (hn : n < h.length) :
    barArrivalsIn h (n + 1) r pid who = barArrivalsIn h n r pid who +
      match h[n].event? with
      | some ae => if ae.1 = who ∧ ae.2.bump? = some ⟨ctaBar r pid, .add, 1, .atomic .cta .release⟩ then 1 else 0
      | none => 0 := by
  unfold barArrivalsIn
  rw [List.take_add_one, List.getElem?_eq_getElem hn, Option.toList_some,
    List.filterMap_append, List.countP_append]
  cases hev : h[n].event? with
  | none => simp [List.filterMap, hev]
  | some ae => simp [List.filterMap, hev]

private theorem exists_kth_barArr {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    {h : History} (ms : PTMilestones T hT persist ps rs h)
    {r pid : Fin 2} {t : Fin T} {k j : Nat}
    (hk : 0 < k) (hj : j ≤ h.length) (hge : k ≤ barArrivalsIn h j r pid (ringThr r pid t)) :
    ∃ i < j, h[i]? = some (.issued (ringThr r pid t) (barArrEm r pid t)) ∧
      barArrivalsIn h (i + 1) r pid (ringThr r pid t) = k := by
  induction j with
  | zero => simp [barArrivalsIn] at hge; omega
  | succ m ih =>
    have hm : m < h.length := by omega
    have hstep := barArrivalsIn_step_at (h := h) (r := r) (pid := pid) (who := ringThr r pid t) hm
    by_cases hprev : k ≤ barArrivalsIn h m r pid (ringThr r pid t)
    · obtain ⟨i, hi, ho, hcnt⟩ := ih (by omega) hprev
      exact ⟨i, by omega, ho, hcnt⟩
    · have heq : barArrivalsIn h (m + 1) r pid (ringThr r pid t) = k := by
        cases hev : h[m].event? with
        | none => rw [hev] at hstep; dsimp only at hstep; omega
        | some ae => rw [hev] at hstep; dsimp only at hstep; split_ifs at hstep <;> omega
      cases hev : h[m].event? with
      | none => rw [hev] at hstep; dsimp only at hstep; omega
      | some ae =>
        rw [hev] at hstep; dsimp only at hstep
        split_ifs at hstep with hcond
        · obtain ⟨t', hmem_eq, hae_eq⟩ := ctaBar_bump_classify ms (List.getElem_mem hm) hev hcond.2 rfl
          have ht_eq : t' = t := by
            have := hcond.1; rw [hae_eq] at this; exact (ringThr_inj this).2.2
          subst ht_eq
          exact ⟨m, Nat.lt_succ_self m, by rw [List.getElem?_eq_getElem hm, hmem_eq], heq⟩
        · omega

/-- Every round-`k` CTA barrier wait by thread `t₂` has a `RoundEdge` (hence `HB`) from every
sibling thread `t₁`'s `k`-th barrier arrival on `ctaBar r pid` (via `ringPerThread_sound.no_lag`,
zero `CountingEdge`s). -/
theorem ctaRoundEdge_hb {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀) {sched : Schedule} {f : Config PTPC}
    (hrun : Run (ringPTLaunch T persist reach w vals) ((ringPTLaunch T persist reach w vals).initial s₀) sched f)
    {r pid : Fin 2} {t₁ t₂ : Fin T} {k j : Nat} (hk : 0 < k) (p : Addr)
    (hj : f.history[j]? = some (.issued (ringThr r pid t₂) (barWaitEm T r pid t₂ k))) :
    ∃ i < j, f.history[i]? = some (.issued (ringThr r pid t₁) (barArrEm r pid t₁)) ∧
      barArrivalsIn f.history (i + 1) r pid (ringThr r pid t₁) = k ∧
      RoundEdge (ringPTLaunch T persist reach w vals) f.history p i j ∧
      HB (ringPTLaunch T persist reach w vals) f.history p i j := by
  obtain ⟨ps, rs, inv⟩ := ptInv_run (hT := hT) hclr hrun
  have hsound := ringPerThread_sound T persist reach w vals
  have hj_lt : j < f.history.length := by
    by_contra hge; rw [List.getElem?_eq_none (by omega)] at hj; cases hj
  have hsplit : f.history = f.history.take j ++ .issued (ringThr r pid t₂) (barWaitEm T r pid t₂ k) :: f.history.drop (j + 1) := by
    have h1 := List.take_append_drop j f.history
    have h2 : f.history.drop j = f.history[j] :: f.history.drop (j + 1) := List.drop_eq_getElem_cons hj_lt
    have h3 : f.history[j] = .issued (ringThr r pid t₂) (barWaitEm T r pid t₂ k) := by
      rw [List.getElem?_eq_getElem hj_lt] at hj; exact Option.some.inj hj
    rw [h2, h3] at h1; exact h1.symm
  have htr : f.trace = (f.history.take j).filterMap Occurrence.event? ++
      (ringThr r pid t₂, Event.wait (ctaBar r pid) .ge (k * T) (.atomic .cta .acquire)) ::
        (f.history.drop (j + 1)).filterMap Occurrence.event? := by
    change f.history.filterMap Occurrence.event? = _
    conv_lhs => rw [hsplit]
    simp [List.filterMap_append, Occurrence.event?, barWaitEm]
  have hrost : (ringPTLaunch T persist reach w vals).roster (ctaBar r pid) = some (ctaRoster T r pid) := by
    simp [ringPTLaunch, ptRoster_ctaBar]
  have hbar : (ctaBar r pid).IsBarrier := by simp [ctaBar, Counter.IsBarrier]
  have hdisc := (hsound.rosters s₀ sched f hrun _ _ _ htr (ctaBar r pid) hbar).2
    .ge (k * T) (.atomic .cta .acquire) (ctaRoster T r pid) rfl hrost
  have harr_eq : Trace.arrivals ((f.history.take j).filterMap Occurrence.event?) (ringThr r pid t₂) (ctaBar r pid) = k := by
    have hlen : (ctaRoster T r pid).length = T := ctaRoster_length T r pid
    have hmul := hdisc.2.2.2; rw [hlen] at hmul
    exact (Nat.eq_of_mul_eq_mul_right (by omega) hmul).symm
  have hnolag := hsound.no_lag hrun hbar hrost _ _ _ _ _ _ htr
  have hall_ge : ∀ who ∈ ctaRoster T r pid, k ≤ barArrivalsIn f.history j r pid who := by
    intro who hwho
    rw [barArrivalsIn_eq_trace_arrivals inv.ms, ← harr_eq]
    exact hnolag who hwho
  have ht1_mem : ringThr r pid t₁ ∈ ctaRoster T r pid := ringThr_mem_ctaRoster r pid t₁
  have ht2_mem : ringThr r pid t₂ ∈ ctaRoster T r pid := ringThr_mem_ctaRoster r pid t₂
  obtain ⟨i, hi_lt, hi_at, hi_cnt⟩ := exists_kth_barArr inv.ms hk (by omega) (hall_ge _ ht1_mem)
  have hre : RoundEdge (ringPTLaunch T persist reach w vals) f.history p i j := by
    refine ⟨ctaBar r pid, ringThr r pid t₁, ringThr r pid t₂,
      .atomic .cta .release, .atomic .cta .acquire, ctaRoster T r pid, k,
      trivial, hrost, ctaRoster_nodup T r pid, ht1_mem, ht2_mem,
      rfl, hk, hi_lt, ?_, ?_, ?_, ⟨hi_cnt, hall_ge⟩, ?_⟩
    · rw [hi_at]; rfl
    · rw [hj, ctaRoster_length]; rfl
    · intro x hx ae hae b hb hbc
      obtain ⟨t', _, hae_eq⟩ := ctaBar_bump_classify inv.ms (List.mem_of_mem_take hx) hae hb hbc
      rw [hae_eq]; exact ⟨ringThr_mem_ctaRoster r pid t', rfl⟩
    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, ringThr, Agent.cta?]
  exact ⟨i, hi_lt, hi_at, hi_cnt, hre,
    .single ⟨_, _, hi_at, hj, hi_lt, .inr (.inl hre)⟩⟩

/-! ## 2. `ReadsFrom` Helpers and Explicit `HB` Chains (`ringPerThread_hb`) -/

private theorem readsFrom_cntAddr {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    {h : History} (ms : PTMilestones T hT persist ps rs h)
    {r j₂ : Fin 2} {i₁ i₂ : Nat} (hlt : i₁ < i₂)
    (hi₂ : h[i₂]? = some (.issued (prodAgent r j₂) (cntRmwEm r j₂))) :
    ReadsFrom h i₁ i₂ (.word (cntAddr r)) := by
  refine ⟨hlt, fun k x hk1 hk2 hxk => ?_, by simp [Counter.IsBarrier]⟩
  intro ak m hacc hwr
  have hcls := ms.histClassify k x hxk
  rcases hcls with ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ |
    ⟨r', j', rfl⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ |
    ⟨r', p', t', k', rfl, _, _⟩ | ⟨r', p', rfl, _⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl, _⟩ |
    ⟨r', p', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', rfl, _⟩ | ⟨r', p', rfl, _⟩ |
    ⟨r', p', t', rfl⟩
  · -- prodStoreOcc: writes gemmAddr ≠ cntAddr
    rw [prodStoreOcc, seg_access_iff] at hacc; rcases hacc with ⟨_, _, hdec⟩ | ⟨_, _, hdec⟩
    · exact hdec.elim
    · obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hdec
      have heq := decodeProdGemm_eq_some_iff.mp hv
      simp [cntAddr, gemmAddr] at heq
  · -- cntRmwEm
    simp only [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    exact ⟨hacc.1, .gpu, .acqRel, hacc.2.2⟩
  · -- flagSetEm
    simp only [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [cntAddr, flagAddr] at this
  · -- prodResetOcc: impossible before cntRmwEm by noResetBeforeRmw!
    rw [prodResetOcc, seg_access_iff] at hacc; rcases hacc with ⟨_, _, hmem⟩ | ⟨_, _, hmem⟩
    · exact hmem.elim
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem
      obtain rfl := cntAddr_inj hmem
      have := ms.noResetBeforeRmw r j' j₂ k i₂ hxk hi₂; omega
  · simp [seg_access_iff] at hacc
  · simp only [Occurrence.access, waitFlagEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [cntAddr, flagAddr] at this
  · unfold ringR0Occ at hacc; rw [seg_access_iff] at hacc; rcases hacc with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
    · simp [AccessKind.writes] at hwr
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem; simp [cntAddr, symmBufAddr] at hmem
  · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hacc
  · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hacc
  · simp only [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [cntAddr, rsCntAddr] at this
  · simp [Occurrence.access, fenceEm, Event.accesses] at hacc
  · simp only [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [cntAddr, symmSigAddr] at this
  · simp only [Occurrence.access, waitSigEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [cntAddr, symmSigAddr] at this
  · unfold ringR1Occ at hacc; rw [seg_access_iff] at hacc; rcases hacc with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
    · simp [AccessKind.writes] at hwr
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem; simp [cntAddr, outAddr] at hmem
  · simp only [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [cntAddr, rsCntAddr] at this
  · simp only [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [cntAddr, symmSigAddr] at this
  · simp [seg_access_iff] at hacc

private theorem readsFrom_flagAddr {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    {h : History} (ms : PTMilestones T hT persist ps rs h)
    {r jL : Fin 2} {i₁ i₂ : Nat} (hlt : i₁ < i₂)
    (hi₁ : h[i₁]? = some (.issued (prodAgent r jL) (flagSetEm persist r jL))) :
    ReadsFrom h i₁ i₂ (.word (flagAddr r)) := by
  refine ⟨hlt, fun k x hk1 hk2 hxk => ?_, by simp [Counter.IsBarrier]⟩
  intro ak m hacc hwr
  have hcls := ms.histClassify k x hxk
  rcases hcls with ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ |
    ⟨r', j', rfl⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ |
    ⟨r', p', t', k', rfl, _, _⟩ | ⟨r', p', rfl, _⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl, _⟩ |
    ⟨r', p', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', rfl, _⟩ | ⟨r', p', rfl, _⟩ |
    ⟨r', p', t', rfl⟩
  · rw [prodStoreOcc, seg_access_iff] at hacc; rcases hacc with ⟨_, _, hdec⟩ | ⟨_, _, hdec⟩
    · exact hdec.elim
    · obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hdec
      have heq := decodeProdGemm_eq_some_iff.mp hv
      simp [flagAddr, gemmAddr] at heq
  · simp only [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [flagAddr, cntAddr] at this
  · simp only [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain rfl := flagAddr_inj hacc.2.1
    have := (ms.flagSetUniq r jL j' i₁ k hi₁ hxk).2; omega
  · rw [prodResetOcc, seg_access_iff] at hacc; rcases hacc with ⟨_, _, hmem⟩ | ⟨_, _, hmem⟩
    · exact hmem.elim
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem; simp [flagAddr, cntAddr] at hmem
  · simp [seg_access_iff] at hacc
  · simp only [Occurrence.access, waitFlagEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, _⟩ := hacc; simp [AccessKind.writes] at hwr
  · unfold ringR0Occ at hacc; rw [seg_access_iff] at hacc; rcases hacc with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
    · simp [AccessKind.writes] at hwr
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem; simp [flagAddr, symmBufAddr] at hmem
  · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hacc
  · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hacc
  · simp only [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [flagAddr, rsCntAddr] at this
  · simp [Occurrence.access, fenceEm, Event.accesses] at hacc
  · simp only [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [flagAddr, symmSigAddr] at this
  · simp only [Occurrence.access, waitSigEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [flagAddr, symmSigAddr] at this
  · unfold ringR1Occ at hacc; rw [seg_access_iff] at hacc; rcases hacc with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
    · simp [AccessKind.writes] at hwr
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem; simp [flagAddr, outAddr] at hmem
  · simp only [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [flagAddr, rsCntAddr] at this
  · simp only [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [flagAddr, symmSigAddr] at this
  · simp [seg_access_iff] at hacc

private theorem readsFrom_rsCntAddr {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    {h : History} (ms : PTMilestones T hT persist ps rs h)
    {r seg : Fin 2} {i₁ i₂ : Nat} (hlt : i₁ < i₂) :
    ReadsFrom h i₁ i₂ (.word (rsCntAddr r seg)) := by
  refine ⟨hlt, fun k x hk1 hk2 hxk => ?_, by simp [Counter.IsBarrier]⟩
  intro ak m hacc hwr
  have hcls := ms.histClassify k x hxk
  rcases hcls with ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ |
    ⟨r', j', rfl⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ |
    ⟨r', p', t', k', rfl, _, _⟩ | ⟨r', p', rfl, _⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl, _⟩ |
    ⟨r', p', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', rfl, _⟩ | ⟨r', p', rfl, _⟩ |
    ⟨r', p', t', rfl⟩
  · rw [prodStoreOcc, seg_access_iff] at hacc; rcases hacc with ⟨_, _, hdec⟩ | ⟨_, _, hdec⟩
    · exact hdec.elim
    · obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hdec
      have heq := decodeProdGemm_eq_some_iff.mp hv
      simp [rsCntAddr, gemmAddr] at heq
  · simp only [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [rsCntAddr, cntAddr] at this
  · simp only [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [rsCntAddr, flagAddr] at this
  · rw [prodResetOcc, seg_access_iff] at hacc; rcases hacc with ⟨_, _, hmem⟩ | ⟨_, _, hmem⟩
    · exact hmem.elim
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem; simp [rsCntAddr, cntAddr] at hmem
  · simp [seg_access_iff] at hacc
  · simp only [Occurrence.access, waitFlagEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [rsCntAddr, flagAddr] at this
  · unfold ringR0Occ at hacc; rw [seg_access_iff] at hacc; rcases hacc with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
    · simp [AccessKind.writes] at hwr
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem; simp [rsCntAddr, symmBufAddr] at hmem
  · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hacc
  · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hacc
  · simp only [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    exact ⟨hacc.1, .sys, .acqRel, hacc.2.2⟩
  · simp [Occurrence.access, fenceEm, Event.accesses] at hacc
  · simp only [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [rsCntAddr, symmSigAddr] at this
  · simp only [Occurrence.access, waitSigEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [rsCntAddr, symmSigAddr] at this
  · unfold ringR1Occ at hacc; rw [seg_access_iff] at hacc; rcases hacc with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
    · simp [AccessKind.writes] at hwr
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem; simp [rsCntAddr, outAddr] at hmem
  · simp only [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    exact ⟨hacc.1, .sys, .acqRel, hacc.2.2⟩
  · simp only [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [rsCntAddr, symmSigAddr] at this
  · simp [seg_access_iff] at hacc

private theorem readsFrom_symmSigAddr {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    {h : History} (ms : PTMilestones T hT persist ps rs h)
    {dst pidL : Fin 2} {i₁ i₂ : Nat} (hlt : i₁ < i₂)
    (hi₁ : h[i₁]? = some (.issued (ringThr (peer dst) pidL (thr0 hT)) (sigSetEm (peer dst) pidL (thr0 hT) dst))) :
    ReadsFrom h i₁ i₂ (.word (symmSigAddr dst dst)) := by
  refine ⟨hlt, fun k x hk1 hk2 hxk => ?_, by simp [Counter.IsBarrier]⟩
  intro ak m hacc hwr
  have hcls := ms.histClassify k x hxk
  rcases hcls with ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ | ⟨r', j', rfl, _⟩ |
    ⟨r', j', rfl⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ |
    ⟨r', p', t', k', rfl, _, _⟩ | ⟨r', p', rfl, _⟩ | ⟨r', p', rfl⟩ | ⟨r', p', rfl, _⟩ |
    ⟨r', p', rfl, _⟩ | ⟨r', p', t', rfl, _⟩ | ⟨r', p', rfl, _⟩ | ⟨r', p', rfl, _⟩ |
    ⟨r', p', t', rfl⟩
  · rw [prodStoreOcc, seg_access_iff] at hacc; rcases hacc with ⟨_, _, hdec⟩ | ⟨_, _, hdec⟩
    · exact hdec.elim
    · obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hdec
      have heq := decodeProdGemm_eq_some_iff.mp hv
      simp [symmSigAddr, gemmAddr] at heq
  · simp only [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [symmSigAddr, cntAddr] at this
  · simp only [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [symmSigAddr, flagAddr] at this
  · rw [prodResetOcc, seg_access_iff] at hacc; rcases hacc with ⟨_, _, hmem⟩ | ⟨_, _, hmem⟩
    · exact hmem.elim
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem; simp [symmSigAddr, cntAddr] at hmem
  · simp [seg_access_iff] at hacc
  · simp only [Occurrence.access, waitFlagEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [symmSigAddr, flagAddr] at this
  · unfold ringR0Occ at hacc; rw [seg_access_iff] at hacc; rcases hacc with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
    · simp [AccessKind.writes] at hwr
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem; simp [symmSigAddr, symmBufAddr] at hmem
  · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hacc
  · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hacc
  · simp only [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [symmSigAddr, rsCntAddr] at this
  · simp [Occurrence.access, fenceEm, Event.accesses] at hacc
  · -- sigSetEm r' p' 0 (peer r'): writes symmSigAddr (peer r') (peer r')
    simp only [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨hpr, _⟩ := symmSigAddr_inj hacc.2.1
    have hr' : r' = peer dst := by rw [← peer_peer r', ← hpr]
    subst hr'
    have hi₁' : h[i₁]? = some (.issued (ringThr (peer dst) pidL (thr0 hT)) (sigSetEm (peer dst) pidL (thr0 hT) (peer (peer dst)))) := by
      simpa [peer_peer] using hi₁
    have := (ms.sig0Uniq (peer dst) pidL p' i₁ k hi₁' hxk).2; omega
  · simp only [Occurrence.access, waitSigEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, _⟩ := hacc; simp [AccessKind.writes] at hwr
  · unfold ringR1Occ at hacc; rw [seg_access_iff] at hacc; rcases hacc with ⟨rfl, _, _⟩ | ⟨_, _, hmem⟩
    · simp [AccessKind.writes] at hwr
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem; simp [symmSigAddr, outAddr] at hmem
  · simp only [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    have := hacc.2.1; simp [symmSigAddr, rsCntAddr] at this
  · -- sigSetEm r' p' 0 r': writes symmSigAddr (peer r') r' ≠ symmSigAddr dst dst!
    simp only [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨h1, h2⟩ := symmSigAddr_inj hacc.2.1
    exact (peer_ne r' (h1.symm.trans h2)).elim
  · simp [seg_access_iff] at hacc

private theorem prodStore_hb_waitFlag {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {c : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ c ps rs)
    {r j pid : Fin 2} {t : Fin T} {i₁ i₂ : Nat} (p : Addr)
    (hi₁ : c.history[i₁]? = some (prodStoreOcc T r j))
    (hi₂ : c.history[i₂]? = some (.issued (ringThr r pid t) (waitFlagEm r pid t))) :
    HB (ringPTLaunch T persist reach w vals) c.history p i₁ i₂ := by
  obtain ⟨jL, kF, hltF, hkF⟩ := inv.ms.waitFlagAfterFlagSet r pid t i₂ hi₂
  obtain ⟨kR, hltR, hkR, hoth⟩ := inv.ms.flagSetAfterRmw r jL kF hkF
  have hFlag_hb_wait : HB (ringPTLaunch T persist reach w vals) c.history p kF i₂ := by
    cases persist
    · exact hb_sync (c := .word (flagAddr r)) (m := .atomic .gpu .release) (m' := .atomic .gpu .acquire)
        (by rw [hkF]; rfl) (by rw [hi₂]; rfl) rfl rfl
        (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, flagSetEm, waitFlagEm, prodAgent, prodCta, ringThr, ringCta, Agent.rankOf])
        (readsFrom_flagAddr inv.ms hltF hkF)
    · exact hb_sync (c := .word (flagAddr r)) (m := .atomic .sys .release) (m' := .atomic .gpu .acquire)
        (by rw [hkF]; rfl) (by rw [hi₂]; rfl) rfl rfl
        (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, flagSetEm, waitFlagEm, prodAgent, prodCta, ringThr, ringCta, Agent.rankOf])
        (readsFrom_flagAddr inv.ms hltF hkF)
  have hRmwL_hb_flag : HB (ringPTLaunch T persist reach w vals) c.history p kR kF :=
    hb_po hkR hkF hltR rfl rfl
  by_cases hj : j = jL
  · subst hj
    obtain ⟨kS, hltS, hkS⟩ := inv.ms.prodStoreBeforeRmw r j kR hkR
    obtain rfl : kS = i₁ := inv.ms.prodStoreUniq r j kS i₁ hkS hi₁
    exact (hb_po hi₁ hkR hltS rfl rfl).trans (hRmwL_hb_flag.trans hFlag_hb_wait)
  · obtain ⟨kM, hltM, hkM⟩ := hoth j hj
    obtain ⟨kS, hltS, hkS⟩ := inv.ms.prodStoreBeforeRmw r j kM hkM
    obtain rfl : kS = i₁ := inv.ms.prodStoreUniq r j kS i₁ hkS hi₁
    have hRmw_hb : HB (ringPTLaunch T persist reach w vals) c.history p kM kR :=
      hb_sync (c := .word (cntAddr r)) (m := .atomic .gpu .acqRel) (m' := .atomic .gpu .acqRel)
        (by rw [hkM]; rfl) (by rw [hkR]; rfl) rfl rfl
        (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cntRmwEm, prodAgent, prodCta, Agent.rankOf])
        (readsFrom_cntAddr inv.ms hltM hkR)
    exact (hb_po hi₁ hkM hltS rfl rfl).trans (hRmw_hb.trans (hRmwL_hb_flag.trans hFlag_hb_wait))

private theorem cntRmw_hb_prodReset {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {c : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ c ps rs)
    {r j jL : Fin 2} {i₁ i₂ : Nat} (p : Addr)
    (hi₁ : c.history[i₁]? = some (.issued (prodAgent r j) (cntRmwEm r j)))
    (hi₂ : c.history[i₂]? = some (prodResetOcc r jL)) :
    HB (ringPTLaunch T persist reach w vals) c.history p i₁ i₂ := by
  obtain ⟨kR, hltR, hkR, hoth⟩ := inv.ms.resetAfterRmw r jL i₂ hi₂
  have hRmwL_hb_rst : HB (ringPTLaunch T persist reach w vals) c.history p kR i₂ :=
    hb_po hkR hi₂ hltR rfl rfl
  by_cases hj : j = jL
  · subst hj
    obtain rfl : kR = i₁ := inv.ms.cntRmwUniq r j kR i₁ hkR hi₁
    exact hRmwL_hb_rst
  · obtain ⟨kM, hltM, hkM⟩ := hoth j hj
    obtain rfl : i₁ = kM := inv.ms.cntRmwUniq r j i₁ kM hi₁ hkM
    have hRmw_hb : HB (ringPTLaunch T persist reach w vals) c.history p i₁ kR :=
      hb_sync (c := .word (cntAddr r)) (m := .atomic .gpu .acqRel) (m' := .atomic .gpu .acqRel)
        (by rw [hi₁]; rfl) (by rw [hkR]; rfl) rfl rfl
        (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cntRmwEm, prodAgent, prodCta, Agent.rankOf])
        (readsFrom_cntAddr inv.ms hltM hkR)
    exact hRmw_hb.trans hRmwL_hb_rst

/-- The 9-hop cross-rank per-thread happens-before chain on `symmBufAddr T dst dst pid t`:
sender `(peer dst, pid, t)` round-0 compute → CTA barrier #1 (`RoundEdge`) → sender thread 0
`rs_counter` RMW → last-arriver `signal_op` → receiver thread 0 `signal_wait_until` (under
A21/A22) → CTA barrier #3 (`RoundEdge`) → receiver `(dst, pid, t)` round-1 compute. -/
private theorem r0_hb_r1_same_cell {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀) {sched : Schedule} {f : Config PTPC}
    (hrun : Run (ringPTLaunch T persist reach w vals) ((ringPTLaunch T persist reach w vals).initial s₀) sched f)
    {dst pid : Fin 2} {t : Fin T} {i₁ i₂ : Nat}
    (hi₁ : f.history[i₁]? = some (ringR0Occ T (peer dst) pid t))
    (hi₂ : f.history[i₂]? = some (ringR1Occ T dst pid t)) :
    HB (ringPTLaunch T persist reach w vals) f.history (symmBufAddr T dst dst pid t) i₁ i₂ := by
  obtain ⟨ps, rs, inv⟩ := ptInv_run (hT := hT) hclr hrun
  let p := symmBufAddr T dst dst pid t
  -- Hop 9: barWait3(dst, pid, t) →PO→ r1Compute(dst, pid, t)
  obtain ⟨kW3, hltW3, hkW3⟩ := inv.ms.r1AfterBarWait3 dst pid t i₂ hi₂
  have hW3_i2 : HB (ringPTLaunch T persist reach w vals) f.history p kW3 i₂ :=
    hb_po hkW3 hi₂ hltW3 rfl rfl
  -- Hop 8: barArr3(dst, pid, 0) →RoundEdge(k=3)→ barWait3(dst, pid, t)
  obtain ⟨kA3, _, hkA3, hcntA3, _, hA3_W3⟩ :=
    ctaRoundEdge_hb (hT := hT) hclr hrun (t₁ := thr0 hT) (t₂ := t) (k := 3) (by omega) p hkW3
  -- Hop 7: waitSig(dst, pid, 0) →PO→ barArr3(dst, pid, 0)
  obtain ⟨kWS, hltWS, hkWS⟩ := inv.ms.barArr3AfterWaitSig dst pid kA3 hkA3 (by rw [hcntA3])
  have hWS_A3 : HB (ringPTLaunch T persist reach w vals) f.history p kWS kA3 :=
    hb_po hkWS hkA3 hltWS rfl rfl
  -- Hop 6: sigSet(peer dst, pidL, 0, dst) →ReadsFrom+SyncEdge(ownRank)→ waitSig(dst, pid, 0)
  obtain ⟨pidL, kSig, hltSig, hkSig⟩ := inv.ms.waitSigAfterSig0 dst pid kWS hkWS
  have hSig_WS : HB (ringPTLaunch T persist reach w vals) f.history p kSig kWS :=
    hb_sync (c := .word (symmSigAddr dst dst)) (m := .shmem .release) (m' := .shmem .acquire)
      (by rw [hkSig]; rfl) (by rw [hkWS]; rfl)
      (by simp [sigSetEm, Event.releaseOf?, peer_peer]) rfl
      (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, waitSigEm, p, symmBufAddr, ringThr, ringCta, Agent.rankOf])
      (readsFrom_symmSigAddr inv.ms hltSig hkSig)
  -- Hops 4-5: rsRmw0(peer dst, pid, 0) →(ReadsFrom?)→ rsRmw0(peer dst, pidL, 0) →PO→ sigSet
  have hkSig' : f.history[kSig]? = some (.issued (ringThr (peer dst) pidL (thr0 hT))
      (sigSetEm (peer dst) pidL (thr0 hT) (peer (peer dst)))) := by
    simpa [peer_peer] using hkSig
  obtain ⟨kR, hltR, hkR, hoth⟩ := inv.ms.sig0AfterRsRmw0 (peer dst) pidL kSig hkSig'
  have hR_Sig : HB (ringPTLaunch T persist reach w vals) f.history p kR kSig :=
    hb_po hkR hkSig hltR rfl rfl
  have hPid_Sig : ∃ kM, f.history[kM]? = some (.issued (ringThr (peer dst) pid (thr0 hT))
      (rsCntRmwEm (peer dst) pid (thr0 hT) (peer (peer dst)))) ∧
      HB (ringPTLaunch T persist reach w vals) f.history p kM kSig := by
    by_cases hp : pid = pidL
    · subst hp; exact ⟨kR, hkR, hR_Sig⟩
    · obtain ⟨kM, hltM, hkM⟩ := hoth pid hp
      have hM_R : HB (ringPTLaunch T persist reach w vals) f.history p kM kR :=
        hb_sync (c := .word (rsCntAddr (peer dst) (peer (peer dst))))
          (m := .atomic .sys .acqRel) (m' := .atomic .sys .acqRel)
          (by rw [hkM]; rfl) (by rw [hkR]; rfl) rfl rfl
          (by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers])
          (readsFrom_rsCntAddr inv.ms hltM)
      exact ⟨kM, hkM, hM_R.trans hR_Sig⟩
  obtain ⟨kM, hkM, hM_Sig⟩ := hPid_Sig
  -- Hop 3: barWait1(peer dst, pid, 0) →PO→ rsRmw0(peer dst, pid, 0)
  obtain ⟨kW1, hltW1, hkW1⟩ := inv.ms.rsRmw0AfterBar1 (peer dst) pid kM hkM
  have hW1_M : HB (ringPTLaunch T persist reach w vals) f.history p kW1 kM :=
    hb_po hkW1 hkM hltW1 rfl rfl
  -- Hop 2: barArr1(peer dst, pid, t) →RoundEdge(k=1)→ barWait1(peer dst, pid, 0)
  obtain ⟨kA1, _, hkA1, _, _, hA1_W1⟩ :=
    ctaRoundEdge_hb (hT := hT) hclr hrun (t₁ := t) (t₂ := thr0 hT) (k := 1) (by omega) p hkW1
  -- Hop 1: r0Compute(peer dst, pid, t) →PO→ barArr1(peer dst, pid, t)
  obtain ⟨kR0, hltR0, hkR0⟩ := inv.ms.barArrAfterR0 (peer dst) pid t kA1 hkA1
  obtain rfl : i₁ = kR0 := inv.ms.r0Uniq (peer dst) pid t i₁ kR0 hi₁ hkR0
  have hi1_A1 : HB (ringPTLaunch T persist reach w vals) f.history p i₁ kA1 :=
    hb_po hi₁ hkA1 hltR0 rfl rfl
  exact hi1_A1.trans (hA1_W1.trans (hW1_M.trans (hM_Sig.trans (hSig_WS.trans (hWS_A3.trans (hA3_W3.trans hW3_i2))))))

/-- Explicit happens-before headline for `ringPTLaunch`: both intra-rank GEMM producer-to-ring
handoffs and the cross-rank per-thread `symmBuf` handoff are ordered in `HB` across all `T`
threads per CTA (under A21 `d4_ring_signal_fence_cumulative` and A22
`d4_ring_signal_wait_acquire` on the cross-rank ring signal edge, zero `CountingEdge`s). -/
theorem ringPerThread_hb {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀) {sched : Schedule} {f : Config PTPC}
    (hrun : Run (ringPTLaunch T persist reach w vals) ((ringPTLaunch T persist reach w vals).initial s₀) sched f)
    (_fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (_wsrc : Assumption.d4_ring_signal_wait_acquire) :
    (∀ r pid (t : Fin T) slot i₁ i₂,
      f.history[i₁]? = some (prodStoreOcc T r (peer r)) →
      f.history[i₂]? = some (ringR0Occ T r pid t) →
      HB (ringPTLaunch T persist reach w vals) f.history (gemmAddr T r (peer r) slot pid t) i₁ i₂) ∧
    (∀ r pid (t : Fin T) slot i₁ i₂,
      f.history[i₁]? = some (prodStoreOcc T r r) →
      f.history[i₂]? = some (ringR1Occ T r pid t) →
      HB (ringPTLaunch T persist reach w vals) f.history (gemmAddr T r r slot pid t) i₁ i₂) ∧
    (∀ dst pid (t : Fin T) i₁ i₂,
      f.history[i₁]? = some (ringR0Occ T (peer dst) pid t) →
      f.history[i₂]? = some (ringR1Occ T dst pid t) →
      HB (ringPTLaunch T persist reach w vals) f.history (symmBufAddr T dst dst pid t) i₁ i₂) := by
  obtain ⟨ps, rs, inv⟩ := ptInv_run (hT := hT) hclr hrun
  refine ⟨?_, ?_, fun dst pid t i₁ i₂ h1 h2 => r0_hb_r1_same_cell (hT := hT) hclr hrun h1 h2⟩
  · intro r pid t slot i₁ i₂ h1 h2
    obtain ⟨kW, hltW, hkW⟩ := inv.ms.r0AfterWaitFlag r pid t i₂ h2
    exact (prodStore_hb_waitFlag inv _ h1 hkW).trans (hb_po hkW h2 hltW rfl rfl)
  · intro r pid t slot i₁ i₂ h1 h2
    obtain ⟨kW, hltW, hkW⟩ := inv.ms.r1AfterWaitFlag r pid t i₂ h2
    exact (prodStore_hb_waitFlag inv _ h1 hkW).trans (hb_po hkW h2 hltW rfl rfl)

/-! ## 3. Data-Race Freedom (`ringPerThread_drf`) -/

private inductive AccClass (T : Nat) (persist : Bool) (o : Occurrence) (p : Addr) (k : AccessKind) (m : Mode) : Prop
  | gemmWrite (r j slot pid : Fin 2) (t : Fin T) :
      p = gemmAddr T r j slot pid t → o = prodStoreOcc T r j → k = .store → m = .plain → AccClass T persist o p k m
  | gemmReadR0 (r pid : Fin 2) (slot : Fin 2) (t : Fin T) :
      p = gemmAddr T r (peer r) slot pid t → o = ringR0Occ T r pid t → k = .load → m = .plain → AccClass T persist o p k m
  | gemmReadR1 (r pid : Fin 2) (slot : Fin 2) (t : Fin T) :
      p = gemmAddr T r r slot pid t → o = ringR1Occ T r pid t → k = .load → m = .plain → AccClass T persist o p k m
  | cntReset (r j : Fin 2) :
      p = cntAddr r → o = prodResetOcc r j → k = .store → m = .plain → AccClass T persist o p k m
  | cntRmw (r j : Fin 2) :
      p = cntAddr r → o = .issued (prodAgent r j) (cntRmwEm r j) → k = .update → m = .atomic .gpu .acqRel → AccClass T persist o p k m
  | flagAtomic (r : Fin 2) (sc : Scope) (ord : MemOrder) :
      p = flagAddr r → o.owner.rankOf = r.val → (sc = .gpu ∨ sc = .sys) → m = .atomic sc ord → AccClass T persist o p k m
  | rsCntAtomic (r seg : Fin 2) :
      p = rsCntAddr r seg → m = .atomic .sys .acqRel → AccClass T persist o p k m
  | symmSigShmem (dst seg : Fin 2) (ord : MemOrder) :
      p = symmSigAddr dst seg → m = .shmem ord → AccClass T persist o p k m
  | symmBufWrite (dst pid : Fin 2) (t : Fin T) :
      p = symmBufAddr T dst dst pid t → o = ringR0Occ T (peer dst) pid t → k = .store → m = .plain → AccClass T persist o p k m
  | symmBufRead (dst pid : Fin 2) (t : Fin T) :
      p = symmBufAddr T dst dst pid t → o = ringR1Occ T dst pid t → k = .load → m = .plain → AccClass T persist o p k m
  | outWrite (r pid : Fin 2) (t : Fin T) :
      p = outAddr T r pid t → o = ringR1Occ T r pid t → k = .store → m = .plain → AccClass T persist o p k m

private theorem occ_access_classify {T : Nat} {hT : 2 ≤ T} {persist : Bool}
    {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    {o : Occurrence} {p : Addr} {k : AccessKind} {m : Mode}
    (hcls : HistItem T hT persist ps rs o) (hacc : o.access p k m) :
    AccClass T persist o p k m := by
  rcases hcls with ⟨r, j, rfl, _⟩ | ⟨r, j, rfl, _⟩ | ⟨r, j, rfl, _⟩ | ⟨r, j, rfl, _⟩ |
    ⟨r, j, rfl⟩ | ⟨r, pid, t, rfl, _⟩ | ⟨r, pid, t, rfl, _⟩ | ⟨r, pid, t, rfl, _⟩ |
    ⟨r, pid, t, k', rfl, _, _⟩ | ⟨r, pid, rfl, _⟩ | ⟨r, pid, rfl⟩ | ⟨r, pid, rfl, _⟩ |
    ⟨r, pid, rfl, _⟩ | ⟨r, pid, t, rfl, _⟩ | ⟨r, pid, rfl, _⟩ | ⟨r, pid, rfl, _⟩ |
    ⟨r, pid, t, rfl⟩
  · rw [prodStoreOcc, seg_access_iff] at hacc
    rcases hacc with ⟨_, _, h1⟩ | ⟨rfl, rfl, hdec⟩
    · exact h1.elim
    · obtain ⟨⟨slot, pid, t⟩, hv⟩ := Option.isSome_iff_exists.mp hdec
      have hp := decodeProdGemm_eq_some_iff.mp hv
      exact .gemmWrite r j slot pid t hp rfl rfl rfl
  · simp only [Occurrence.access, cntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .cntRmw r j rfl rfl rfl rfl
  · simp only [Occurrence.access, flagSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .flagAtomic r (if persist then .sys else .gpu) .release rfl
      (by simp [Occurrence.owner, flagSetEm, prodAgent, prodCta, Agent.rankOf]) (by cases persist <;> simp) rfl
  · rw [prodResetOcc, seg_access_iff] at hacc
    rcases hacc with ⟨_, _, h1⟩ | ⟨rfl, rfl, hmem⟩
    · exact h1.elim
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem
      exact .cntReset r j hmem rfl rfl rfl
  · simp [seg_access_iff] at hacc
  · simp only [Occurrence.access, waitFlagEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .flagAtomic r .gpu .acquire rfl (by simp [Occurrence.owner, waitFlagEm, ringThr, ringCta, Agent.rankOf]) (.inl rfl) rfl
  · rw [ringR0Occ, seg_access_iff] at hacc
    rcases hacc with ⟨rfl, rfl, hmem⟩ | ⟨rfl, rfl, hmem⟩
    · simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmem
      rcases hmem with rfl | rfl
      · exact .gemmReadR0 r pid 0 t rfl rfl rfl rfl
      · exact .gemmReadR0 r pid 1 t rfl rfl rfl rfl
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem
      exact .symmBufWrite (peer r) pid t hmem (by rw [peer_peer]) rfl rfl
  · simp [Occurrence.access, barArrEm, Event.accesses, Bump.accesses, ctaBar] at hacc
  · simp [Occurrence.access, barWaitEm, Event.accesses, ctaBar] at hacc
  · simp only [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .rsCntAtomic r (peer r) rfl rfl
  · simp [Occurrence.access, fenceEm, Event.accesses] at hacc
  · simp only [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .symmSigShmem (peer r) (peer r) .release rfl rfl
  · simp only [Occurrence.access, waitSigEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .symmSigShmem r r .acquire rfl rfl
  · rw [ringR1Occ, seg_access_iff] at hacc
    rcases hacc with ⟨rfl, rfl, hmem⟩ | ⟨rfl, rfl, hmem⟩
    · simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hmem
      rcases hmem with rfl | rfl | rfl
      · exact .gemmReadR1 r pid 0 t rfl rfl rfl rfl
      · exact .gemmReadR1 r pid 1 t rfl rfl rfl rfl
      · exact .symmBufRead r pid t rfl rfl rfl rfl
    · simp only [Set.mem_setOf_eq, beq_iff_eq] at hmem
      exact .outWrite r pid t hmem rfl rfl rfl
  · simp only [Occurrence.access, rsCntRmwEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .rsCntAtomic r r rfl rfl
  · simp only [Occurrence.access, sigSetEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .symmSigShmem (peer r) r .release rfl rfl
  · simp [seg_access_iff] at hacc

/-- Intra-CTA and inter-CTA/cross-rank data-race freedom of `ringPTLaunch` across all `T ≥ 2`
threads per CTA and both ranks, under A21 `d4_ring_signal_fence_cumulative` and A22
`d4_ring_signal_wait_acquire` (zero `CountingEdge`s). -/
theorem ringPerThread_drf {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀)
    (_fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (_wsrc : Assumption.d4_ring_signal_wait_acquire) :
    DRF (ringPTLaunch T persist reach w vals) s₀ := by
  intro sched f hrun ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, ax, ay, hwr, hnatom, hnhb⟩
  obtain ⟨ps, rs, inv⟩ := ptInv_run (hT := hT) hclr hrun
  have cx := occ_access_classify (inv.ms.histClassify i x hi) ax
  have cy := occ_access_classify (inv.ms.histClassify j y hj) ay
  cases cx <;> cases cy
  all_goals try (subst p; simp [gemmAddr, cntAddr, flagAddr, rsCntAddr, symmSigAddr, symmBufAddr, outAddr] at *; done)
  -- Remaining same-family cases:
  -- 1. gemmWrite vs gemmWrite
  · rename_i r1 j1 s1 p1 t1 hp1 hx _ _ r2 j2 s2 p2 t2 hp2 hy _ _
    rw [hp1] at hp2; obtain ⟨rfl, rfl, _, _, _⟩ := gemmAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj
    have := inv.ms.prodStoreUniq r1 j1 i j hi hj; omega
  -- 2. gemmWrite vs gemmReadR0
  · rename_i r1 j1 s1 p1 t1 hp1 hx _ _ r2 p2 s2 t2 hp2 hy _ _
    rw [hp1] at hp2; obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := gemmAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj
    obtain ⟨kW, hltW, hkW⟩ := inv.ms.r0AfterWaitFlag r1 p1 t1 j hj
    exact hnhb ((prodStore_hb_waitFlag inv p hi hkW).trans (hb_po hkW hj hltW rfl rfl))
  -- 3. gemmWrite vs gemmReadR1
  · rename_i r1 j1 s1 p1 t1 hp1 hx _ _ r2 p2 s2 t2 hp2 hy _ _
    rw [hp1] at hp2; obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := gemmAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj
    obtain ⟨kW, hltW, hkW⟩ := inv.ms.r1AfterWaitFlag j1 p1 t1 j hj
    exact hnhb ((prodStore_hb_waitFlag inv p hi hkW).trans (hb_po hkW hj hltW rfl rfl))
  -- 4. gemmReadR0 vs gemmWrite (impossible: prodStore < r0!)
  · rename_i r1 p1 s1 t1 hp1 hx _ _ r2 j2 s2 p2 t2 hp2 hy _ _
    rw [hp1] at hp2; obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := gemmAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj
    obtain ⟨kW, hltW, hkW⟩ := inv.ms.r0AfterWaitFlag r1 p1 t1 i hi
    have hlt2 := ((prodStore_hb_waitFlag (reach := reach) (w := w) inv p hj hkW).trans (hb_po hkW hi hltW rfl rfl)).lt; omega
  -- 5. gemmReadR0 vs gemmReadR0
  · rename_i _ _ _ _ _ _ hk1 _ _ _ _ _ _ _ hk2 _
    rw [hk1, hk2] at hwr; simp [AccessKind.writes] at hwr
  -- 6. gemmReadR0 vs gemmReadR1
  · rename_i _ _ _ _ _ _ hk1 _ _ _ _ _ _ _ hk2 _
    rw [hk1, hk2] at hwr; simp [AccessKind.writes] at hwr
  -- 7. gemmReadR1 vs gemmWrite (impossible: prodStore < r1!)
  · rename_i r1 p1 s1 t1 hp1 hx _ _ r2 j2 s2 p2 t2 hp2 hy _ _
    rw [hp1] at hp2; obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := gemmAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj
    obtain ⟨kW, hltW, hkW⟩ := inv.ms.r1AfterWaitFlag r1 p1 t1 i hi
    have hlt2 := ((prodStore_hb_waitFlag (reach := reach) (w := w) inv p hj hkW).trans (hb_po hkW hi hltW rfl rfl)).lt; omega
  -- 8. gemmReadR1 vs gemmReadR0
  · rename_i _ _ _ _ _ _ hk1 _ _ _ _ _ _ _ hk2 _
    rw [hk1, hk2] at hwr; simp [AccessKind.writes] at hwr
  -- 9. gemmReadR1 vs gemmReadR1
  · rename_i _ _ _ _ _ _ hk1 _ _ _ _ _ _ _ hk2 _
    rw [hk1, hk2] at hwr; simp [AccessKind.writes] at hwr
  -- 10. cntReset vs cntReset
  · rename_i r1 j1 hp1 hx _ _ r2 j2 hp2 hy _ _
    rw [hp1] at hp2; obtain rfl := cntAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj
    have := (inv.ms.resetUniq r1 j1 j2 i j hi hj).2; omega
  -- 11. cntReset vs cntRmw (impossible by noResetBeforeRmw!)
  · rename_i r1 j1 hp1 hx _ _ r2 j2 hp2 hy _ _
    rw [hp1] at hp2; obtain rfl := cntAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj
    have := inv.ms.noResetBeforeRmw r1 j1 j2 i j hi hj; omega
  -- 12. cntRmw vs cntReset
  · rename_i r1 j1 hp1 hx _ _ r2 j2 hp2 hy _ _
    rw [hp1] at hp2; obtain rfl := cntAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj
    exact hnhb (cntRmw_hb_prodReset inv p hi hj)
  -- 13. cntRmw vs cntRmw (atomic at gpu scope on same rank!)
  · rename_i r1 j1 hp1 hx _ hm1 r2 j2 hp2 hy _ hm2
    rw [hp1] at hp2; obtain rfl := cntAddr_inj hp2
    rw [hx, hm1, hy, hm2] at hnatom
    exact hnatom ⟨rfl, rfl⟩
  -- 14. flagAtomic vs flagAtomic (atomic at gpu/sys scope on same rank!)
  · rename_i r1 sc1 o1 hp1 hr1 hsc1 hm1 r2 sc2 o2 hp2 hr2 hsc2 hm2
    rw [hp1] at hp2; obtain rfl := flagAddr_inj hp2
    rw [hm1, hm2] at hnatom
    rcases hsc1 with rfl | rfl <;> rcases hsc2 with rfl | rfl
    · exact hnatom ⟨hr1.trans hr2.symm, hr1.trans hr2.symm⟩
    · exact hnatom ⟨hr1.trans hr2.symm, trivial⟩
    · exact hnatom ⟨trivial, hr1.trans hr2.symm⟩
    · exact hnatom ⟨trivial, trivial⟩
  -- 15. rsCntAtomic vs rsCntAtomic (atomic at sys scope!)
  · rename_i r1 s1 hp1 hm1 r2 s2 hp2 hm2
    rw [hm1, hm2] at hnatom
    exact hnatom ⟨trivial, trivial⟩
  -- 16. symmSigShmem vs symmSigShmem (shmem modes are atomic for each other!)
  · rename_i d1 s1 o1 hp1 hm1 d2 s2 o2 hp2 hm2
    rw [hm1, hm2] at hnatom
    exact hnatom trivial
  -- 17. symmBufWrite vs symmBufWrite
  · rename_i d1 p1 t1 hp1 hx _ _ d2 p2 t2 hp2 hy _ _
    rw [hp1] at hp2; obtain ⟨rfl, _, rfl, rfl⟩ := symmBufAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj
    have := inv.ms.r0Uniq (peer d1) p1 t1 i j hi hj; omega
  -- 18. symmBufWrite vs symmBufRead (9-hop HB chain!)
  · rename_i d1 p1 t1 hp1 hx _ _ d2 p2 t2 hp2 hy _ _
    rw [hp1] at hp2; obtain ⟨rfl, _, rfl, rfl⟩ := symmBufAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj; subst hp1
    exact hnhb (r0_hb_r1_same_cell (hT := hT) hclr hrun hi hj)
  -- 19. symmBufRead vs symmBufWrite (impossible: r0 < r1!)
  · rename_i d1 p1 t1 hp1 hx _ _ d2 p2 t2 hp2 hy _ _
    rw [hp1] at hp2; obtain ⟨rfl, _, rfl, rfl⟩ := symmBufAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj; subst hp1
    have hlt2 := (r0_hb_r1_same_cell (hT := hT) hclr hrun hj hi).lt; omega
  -- 20. symmBufRead vs symmBufRead
  · rename_i _ _ _ _ _ hk1 _ _ _ _ _ _ hk2 _
    rw [hk1, hk2] at hwr; simp [AccessKind.writes] at hwr
  -- 21. outWrite vs outWrite
  · rename_i r1 p1 t1 hp1 hx _ _ r2 p2 t2 hp2 hy _ _
    rw [hp1] at hp2; obtain ⟨rfl, rfl, rfl⟩ := outAddr_inj hp2
    rw [hx] at hi; rw [hy] at hj
    have := inv.ms.r1Uniq r1 p1 t1 i j hi hj; omega

/-! ## 4. Step-Availability, `NoFault`, and `Safe` -/

private theorem agent_within_self (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem ringPT_access_ok {T : Nat} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ}
    (a : Agent) (ev : Event)
    (hacc : ∀ k p m, (k, p, m) ∈ ev.accesses → p.space = .global a.rankOf ∨
      ∃ r : Fin 2, p.space = .global r.val ∧ isSymm p.region = true) :
    ev.AccessibleBy (ringPTLaunch T persist reach w vals).symm a := by
  intro k p m hmem
  rcases hacc k p m hmem with hloc | ⟨r, hsp, hsymm⟩
  · simp [AccessibleAt, hloc, Accessible]
  · simp [AccessibleAt, hsp, Accessible, ringPTLaunch, hsymm]

private theorem or_r {A B : Prop} (h : B) : A ∨ B := Or.inr h

private theorem ringCursorAt_idle_props {T : Nat} {r₀ pid₀ : Fin 2} {t₀ : Fin T} {n : Nat} {pc : PTPC}
    (hskip0 : t₀.val ≠ 0 → (n < 6 ∨ 12 ≤ n) ∧ (n ≠ 16 ∧ n ≠ 17) ∧ (n < 26 ∨ 32 ≤ n))
    (hpc : some (Cursor.ready pc) = ringCursorAt T r₀ pid₀ t₀ n)
    (h2 : n ≠ 2) (h22 : n ≠ 22) :
    ∃ p : RingPC, pc = .ring p ∧ p ≠ .r0Compute ∧ p ≠ .r1Compute ∧
      n ≤ 36 ∧
      (∀ mem, ((ringThrProg T r₀ pid₀ t₀).next (.ring p) mem).cursor = ringCursorAt T r₀ pid₀ t₀ (n + 1)) := by
  match n with
  | 0 => simp [ringCursorAt] at hpc; exact ⟨.rWaitFlag, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 2 => exact (h2 rfl).elim
  | 4 => simp [ringCursorAt] at hpc; exact ⟨.r0Bar1Wait, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 6 => simp [ringCursorAt] at hpc; exact ⟨.r0RsRmw, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 8 => simp [ringCursorAt] at hpc; exact ⟨.r0Fence, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 10 => simp [ringCursorAt] at hpc; exact ⟨.r0Signal, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 12 => simp [ringCursorAt] at hpc; exact ⟨.r0Bar2Arr, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 14 => simp [ringCursorAt] at hpc; exact ⟨.r0Bar2Wait, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 16 => simp [ringCursorAt] at hpc; exact ⟨.r1WaitSig, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 18 => simp [ringCursorAt] at hpc; exact ⟨.r1Bar3Arr, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 20 => simp [ringCursorAt] at hpc; exact ⟨.r1Bar3Wait, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 22 => exact (h22 rfl).elim
  | 24 => simp [ringCursorAt] at hpc; exact ⟨.r1Bar4Wait, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 26 => simp [ringCursorAt] at hpc; exact ⟨.r1RsRmw, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 28 => simp [ringCursorAt] at hpc; exact ⟨.r1Fence, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 30 => simp [ringCursorAt] at hpc; exact ⟨.r1Signal, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 32 => simp [ringCursorAt] at hpc; exact ⟨.r1Bar5Arr, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 34 => simp [ringCursorAt] at hpc; exact ⟨.r1Bar5Wait, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 36 => simp [ringCursorAt] at hpc; exact ⟨.rDone, hpc, by decide, by decide, by omega, fun _ => rfl⟩
  | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 | 23 | 25 | 27 | 29 | 31 | 33 | 35 | _ + 37 =>
    simp [ringCursorAt] at hpc

private theorem ringCursorAt_waiting_cases {T : Nat} {r pid : Fin 2} {t : Fin T} {n : Nat}
    {h : Emission} {tl : List Emission} {k : List (Option MemCell) → PTPC}
    (heq : some (Cursor.waiting h tl k) = ringCursorAt T r pid t n) :
    n = 1 ∨ n = 3 ∨ n = 5 ∨ n = 7 ∨ n = 9 ∨ n = 11 ∨ n = 13 ∨ n = 15 ∨ n = 17 ∨
    n = 19 ∨ n = 21 ∨ n = 23 ∨ n = 25 ∨ n = 27 ∨ n = 29 ∨ n = 31 ∨ n = 33 ∨ n = 35 := by
  match n with
  | 1 => exact .inl rfl
  | 3 => exact .inr (.inl rfl)
  | 5 => exact .inr (.inr (.inl rfl))
  | 7 => exact .inr (.inr (.inr (.inl rfl)))
  | 9 => exact or_r (.inr (.inr (.inr (.inl rfl))))
  | 11 => exact .inr (.inr (.inr (.inr (.inr (.inl rfl)))))
  | 13 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))
  | 15 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))))
  | 17 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))))
  | 19 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))))))
  | 21 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))))))
  | 23 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))))))))
  | 25 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))))))))
  | 27 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))))))))))
  | 29 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))))))))))
  | 31 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl)))))))))))))))
  | 33 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl rfl))))))))))))))))
  | 35 => exact .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr rfl))))))))))))))))
  | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 | 32 | 34 | 36 | _ + 37 =>
    simp [ringCursorAt] at heq

private theorem prod_ready_can_step {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {c : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ c ps rs)
    {r j : Fin 2} {pc : PTPC} (atPC : c.pc (prodAgent r j) = some (.ready pc)) :
    ∃ next, step (ringPTLaunch T persist reach w vals) c (.agent (prodAgent r j)) next := by
  have hpc := inv.prodPC r j; rw [atPC] at hpc
  rcases hval : ps r j with _ | _ | _ | _ | _ | _ | _ | _ <;>
    rw [hval] at hpc <;> simp [prodCursorAt] at hpc
  · -- 0: prodStore
    subst hpc
    refine ⟨_, .segment atPC rfl (by rw [ringPTLaunch_prog_prod]; rfl) ?_ (by rw [ringPTLaunch_prog_prod]; rfl)⟩
    intro p hp; refine ⟨?_, no_inFlight_of_inv inv p⟩
    rw [ringPTLaunch_prog_prod] at hp
    simp only [prodProg, prodStoreSeg, mkThreadGlobalSeg, Set.mem_union, Set.mem_empty_iff_false, false_or] at hp
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hp
    have hhp := decodeProdGemm_eq_some_iff.mp hv
    rw [hhp]; simp [AccessibleAt, Accessible, gemmAddr, prodAgent, prodCta, Agent.rankOf]
  · -- 2: prodSetFlag (idle)
    subst hpc
    refine ⟨_, .segment atPC rfl (by rw [ringPTLaunch_prog_prod]; rfl) ?_ (by rw [ringPTLaunch_prog_prod]; rfl)⟩
    intro p hp; rw [ringPTLaunch_prog_prod] at hp
    simp [prodProg, thrIdleSeg, mkThreadGlobalSeg] at hp
  · -- 4: prodResetCnt
    subst hpc
    refine ⟨_, .segment atPC rfl (by rw [ringPTLaunch_prog_prod]; rfl) ?_ (by rw [ringPTLaunch_prog_prod]; rfl)⟩
    intro p hp; refine ⟨?_, no_inFlight_of_inv inv p⟩
    rw [ringPTLaunch_prog_prod] at hp
    simp only [prodProg, prodResetSeg, mkThreadGlobalSeg, Set.mem_union, Set.mem_empty_iff_false, false_or,
      Set.mem_setOf_eq, beq_iff_eq] at hp
    subst hp; simp [AccessibleAt, Accessible, cntAddr, prodAgent, prodCta, Agent.rankOf]
  · -- 5: prodDone (idle)
    subst hpc
    refine ⟨_, .segment atPC rfl (by rw [ringPTLaunch_prog_prod]; rfl) ?_ (by rw [ringPTLaunch_prog_prod]; rfl)⟩
    intro p hp; rw [ringPTLaunch_prog_prod] at hp
    simp [prodProg, thrIdleSeg, mkThreadGlobalSeg] at hp

private theorem prod_wait_can_step {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {c : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ c ps rs)
    {r j : Fin 2} {h : Emission} {tl : List Emission} {k : List (Option MemCell) → PTPC}
    (atPC : c.pc (prodAgent r j) = some (.waiting h tl k)) :
    ∃ next, step (ringPTLaunch T persist reach w vals) c (.agent (prodAgent r j)) next := by
  have hpc := inv.prodPC r j; rw [atPC] at hpc
  rcases hval : ps r j with _ | _ | _ | _ | _ | _ | _ | _ <;>
    rw [hval] at hpc <;> simp [prodCursorAt] at hpc
  · obtain ⟨rfl, rfl, rfl⟩ := hpc
    have hnat : ∃ old, c.toMachine.count? (ringPTLaunch T persist reach w vals).initialCount (.word (cntAddr r)) = some old := by
      rcases inv.prodState r with ⟨_, hc, _, _⟩ | ⟨heq, jL, hjL, hoth, hc, _⟩
      · exact ⟨_, by change (c.mem.cell (cntAddr r)).readAs .nat = _; rw [hc]; rfl⟩
      · split_ifs at hc
        · exact ⟨0, by change (c.mem.cell (cntAddr r)).readAs .nat = _; rw [hc]; rfl⟩
        · exact ⟨2, by change (c.mem.cell (cntAddr r)).readAs .nat = _; rw [hc]; rfl⟩
    obtain ⟨old, hold⟩ := hnat
    have hacc : (cntRmwEm r j).event.AccessibleBy (ringPTLaunch T persist reach w vals).symm (cntRmwEm r j).actor :=
      ringPT_access_ok _ _ (fun _ _ _ hm => by simp [cntRmwEm, Event.accesses, Bump.accesses] at hm; left; rw [hm.2.1]; rfl)
    exact ⟨_, .fire atPC (by simp [cntRmwEm, agent_within_self])
      (.cons hacc (fun _ _ _ _ => no_inFlight_of_inv inv _) (no_pendingFence_of_inv inv _)
        (.bump _ _ old (fun _ => hold)) (.nil _))⟩
  · obtain ⟨rfl, rfl, rfl⟩ := hpc
    have hacc : (flagSetEm persist r j).event.AccessibleBy (ringPTLaunch T persist reach w vals).symm (flagSetEm persist r j).actor :=
      ringPT_access_ok _ _ (fun _ _ _ hm => by simp [flagSetEm, Event.accesses, Bump.accesses] at hm; left; rw [hm.2.1]; rfl)
    exact ⟨_, .fire atPC (by simp [flagSetEm, agent_within_self])
      (.cons hacc (fun _ _ _ _ => no_inFlight_of_inv inv _) (no_pendingFence_of_inv inv _)
        (.bump _ _ 0 (fun h' => by cases h')) (.nil _))⟩

private theorem ring_ready_can_step {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {c : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ c ps rs)
    {r pid : Fin 2} {t : Fin T} {pc : PTPC} (atPC : c.pc (ringThr r pid t) = some (.ready pc)) :
    ∃ next, step (ringPTLaunch T persist reach w vals) c (.agent (ringThr r pid t)) next := by
  have hpc := inv.ringPC r pid t; rw [atPC] at hpc
  by_cases h2 : rs r pid t = 2
  · rw [h2] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc; subst hpc
    have hfp0 : c.mem.cell (gemmAddr T r (peer r) 0 pid t) = .of .fp16 (some (vals r (peer r) 0 pid t)) :=
      inv.gemmVal r (peer r) 0 pid t (by have := inv.flagImpliesProd r pid t (by omega) (peer r); omega)
    have hfp1 : c.mem.cell (gemmAddr T r (peer r) 1 pid t) = .of .fp16 (some (vals r (peer r) 1 pid t)) :=
      inv.gemmVal r (peer r) 1 pid t (by have := inv.flagImpliesProd r pid t (by omega) (peer r); omega)
    have hrun : (((ringPTLaunch T persist reach w vals).program (ringThr r pid t)).segment (.ring .r0Compute)).run c.mem =
        some { c.mem with cell := fun p => if (p == symmBufAddr T (peer r) (peer r) pid t) then
          (.of .fp16 (some (vals r (peer r) 0 pid t + vals r (peer r) 1 pid t))) else c.mem.cell p } := by
      rw [ringPTLaunch_prog_ring]; change (ringR0Seg T r pid t).run c.mem = _
      simp [ringR0Seg, mkThreadGlobalSeg, hfp0, hfp1]
    refine ⟨_, .segment atPC rfl (by rw [ringPTLaunch_prog_ring]; rfl) ?_ hrun⟩
    intro p hp; refine ⟨?_, no_inFlight_of_inv inv p⟩
    rw [ringPTLaunch_prog_ring] at hp
    simp only [ringThrProg, ringR0Seg, mkThreadGlobalSeg, Set.mem_union, Set.mem_insert_iff,
      Set.mem_singleton_iff, Set.mem_setOf_eq, beq_iff_eq] at hp
    rcases hp with (rfl | rfl) | rfl
    · simp [AccessibleAt, Accessible, gemmAddr, ringThr, ringCta, Agent.rankOf]
    · simp [AccessibleAt, Accessible, gemmAddr, ringThr, ringCta, Agent.rankOf]
    · simp [AccessibleAt, Accessible, symmBufAddr, ringPTLaunch, isSymm]
  · by_cases h22 : rs r pid t = 22
    · rw [h22] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc; subst hpc
      have hfp0 : c.mem.cell (gemmAddr T r r 0 pid t) = .of .fp16 (some (vals r r 0 pid t)) :=
        inv.gemmVal r r 0 pid t (by have := inv.flagImpliesProd r pid t (by omega) r; omega)
      have hfp1 : c.mem.cell (gemmAddr T r r 1 pid t) = .of .fp16 (some (vals r r 1 pid t)) :=
        inv.gemmVal r r 1 pid t (by have := inv.flagImpliesProd r pid t (by omega) r; omega)
      have hsb : c.mem.cell (symmBufAddr T r r pid t) =
          .of .fp16 (some (vals (peer r) r 0 pid t + vals (peer r) r 1 pid t)) := by
        have h20 : 20 ≤ rs r pid (thr0 hT) := inv.barSync3 r pid t (thr0 hT) (by omega)
        have h8 : 8 ≤ rs (peer r) pid (thr0 hT) := inv.sigImpliesR0 r pid (by omega) pid
        have h4 : 4 ≤ rs (peer r) pid t := inv.barSync1 (peer r) pid (thr0 hT) t (by omega)
        simpa [peer_peer] using inv.symmVal (peer r) pid t (by omega)
      have hrun : (((ringPTLaunch T persist reach w vals).program (ringThr r pid t)).segment (.ring .r1Compute)).run c.mem =
          some { c.mem with cell := fun p => if (p == outAddr T r pid t) then
            (.of .fp16 (some ((vals r r 0 pid t + vals r r 1 pid t) +
              (vals (peer r) r 0 pid t + vals (peer r) r 1 pid t)))) else c.mem.cell p } := by
        rw [ringPTLaunch_prog_ring]; change (ringR1Seg T r pid t).run c.mem = _
        simp [ringR1Seg, mkThreadGlobalSeg, hfp0, hfp1, hsb]
      refine ⟨_, .segment atPC rfl (by rw [ringPTLaunch_prog_ring]; rfl) ?_ hrun⟩
      intro p hp; refine ⟨?_, no_inFlight_of_inv inv p⟩
      rw [ringPTLaunch_prog_ring] at hp
      simp only [ringThrProg, ringR1Seg, mkThreadGlobalSeg, Set.mem_union, Set.mem_insert_iff,
        Set.mem_singleton_iff, Set.mem_setOf_eq, beq_iff_eq] at hp
      rcases hp with (rfl | rfl | rfl) | rfl
      · simp [AccessibleAt, Accessible, gemmAddr, ringThr, ringCta, Agent.rankOf]
      · simp [AccessibleAt, Accessible, gemmAddr, ringThr, ringCta, Agent.rankOf]
      · simp [AccessibleAt, Accessible, symmBufAddr, ringPTLaunch, isSymm]
      · simp [AccessibleAt, Accessible, outAddr, ringThr, ringCta, Agent.rankOf]
    · obtain ⟨p, rfl, hp1, hp2, _, _⟩ := ringCursorAt_idle_props (inv.nonZeroSkip r pid t) hpc h2 h22
      have hseg_eq : (ringThrProg T r pid t).segment (.ring p) = thrIdleSeg (ringCta r pid) t.val := by
        cases p <;> first | exact (hp1 rfl).elim | exact (hp2 rfl).elim | rfl
      refine ⟨_, .segment atPC rfl (by rw [ringPTLaunch_prog_ring, hseg_eq]; rfl) ?_ (by rw [ringPTLaunch_prog_ring, hseg_eq]; rfl)⟩
      intro q hq; rw [ringPTLaunch_prog_ring, hseg_eq] at hq
      simp [thrIdleSeg, mkThreadGlobalSeg] at hq

private theorem ring_wait_step_or_blocked {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {c : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ c ps rs)
    {r pid : Fin 2} {t : Fin T} {h : Emission} {tl : List Emission} {k : List (Option MemCell) → PTPC}
    (atPC : c.pc (ringThr r pid t) = some (.waiting h tl k)) :
    (∃ next, step (ringPTLaunch T persist reach w vals) c (.agent (ringThr r pid t)) next) ∨
    ((∀ x ∈ h :: tl, x.actor.within (ringThr r pid t)) ∧
      BlockedGroup (ringPTLaunch T persist reach w vals) (ringThr r pid t) c.toMachine (h :: tl)) := by
  have hpc := inv.ringPC r pid t; rw [atPC] at hpc
  -- Helper for any wait emission whose counter reads as some natural number:
  have wait_or_block : ∀ (em : Emission) (cnt : Counter) (cmp : Cmp) (thr : Nat) (md : Mode) (actual : Nat)
      (k' : List (Option MemCell) → PTPC),
      h = em → tl = [] → k = k' → em = ⟨ringThr r pid t, .wait cnt cmp thr md, .noValue⟩ →
      em.event.AccessibleBy (ringPTLaunch T persist reach w vals).symm em.actor →
      c.toMachine.count? (ringPTLaunch T persist reach w vals).initialCount cnt = some actual →
      (∃ next, step (ringPTLaunch T persist reach w vals) c (.agent (ringThr r pid t)) next) ∨
      ((∀ x ∈ h :: tl, x.actor.within (ringThr r pid t)) ∧
        BlockedGroup (ringPTLaunch T persist reach w vals) (ringThr r pid t) c.toMachine (h :: tl)) := by
    intro em cnt cmp thr md actual k' rfl rfl rfl hem hacc hcnt
    subst hem
    by_cases hhold : cmp.holds actual thr
    · left; exact ⟨_, .fire atPC (by simp [agent_within_self])
        (.cons hacc (fun _ _ _ _ => no_inFlight_of_inv inv _) (no_pendingFence_of_inv inv _)
          (.wait _ _ _ _ _ actual hcnt hhold) (.nil _))⟩
    · right
      exact ⟨by simp [agent_within_self],
        [], _, [], c.toMachine, [], rfl, .nil _,
        hacc, (fun _ _ _ _ => no_inFlight_of_inv inv _),
        .inr ⟨cnt, cmp, thr, md, actual, rfl, rfl, hcnt, hhold⟩⟩
  -- Helper for any bump emission:
  have bump_step : ∀ (em : Emission) (b : Bump) (old : Nat) (k' : List (Option MemCell) → PTPC),
      h = em → tl = [] → k = k' → em = ⟨ringThr r pid t, .bump b, .noValue⟩ →
      em.event.AccessibleBy (ringPTLaunch T persist reach w vals).symm em.actor →
      (b.op = .add → c.toMachine.count? (ringPTLaunch T persist reach w vals).initialCount b.counter = some old) →
      ∃ next, step (ringPTLaunch T persist reach w vals) c (.agent (ringThr r pid t)) next := by
    intro em b old k' rfl rfl rfl hem hacc hcnt
    subst hem
    exact ⟨_, .fire atPC (by simp [agent_within_self])
      (.cons hacc (fun _ _ _ _ => no_inFlight_of_inv inv _) (no_pendingFence_of_inv inv _)
        (.bump _ _ old hcnt) (.nil _))⟩
  -- Helper for fence emission:
  have fence_step : ∀ (em : Emission) (md : Mode) (k' : List (Option MemCell) → PTPC),
      h = em → tl = [] → k = k' → em = ⟨ringThr r pid t, .fence md, .noValue⟩ →
      ∃ next, step (ringPTLaunch T persist reach w vals) c (.agent (ringThr r pid t)) next := by
    intro em md k' rfl rfl rfl hem
    subst hem
    exact ⟨_, .fire atPC (by simp [agent_within_self])
      (.cons (by simp [Event.AccessibleBy, Event.accesses])
        (fun _ _ _ _ => no_inFlight_of_inv inv _) (no_pendingFence_of_inv inv _)
        (.fence _ _) (.nil _))⟩
  have hflag_nat : ∃ n, c.toMachine.count? (ringPTLaunch T persist reach w vals).initialCount (.word (flagAddr r)) = some n := by
    rcases inv.prodState r with ⟨_, _, hf, _⟩ | ⟨_, _, _, _, _, hf⟩
    · exact ⟨0, by change (c.mem.cell (flagAddr r)).readAs .nat = _; rw [hf]; rfl⟩
    · split_ifs at hf
      · exact ⟨1, by change (c.mem.cell (flagAddr r)).readAs .nat = _; rw [hf]; rfl⟩
      · exact ⟨0, by change (c.mem.cell (flagAddr r)).readAs .nat = _; rw [hf]; rfl⟩
  have hsig_nat : ∃ n, c.toMachine.count? (ringPTLaunch T persist reach w vals).initialCount (.word (symmSigAddr r r)) = some n := by
    have hst := inv.r0State (peer r); simp only [peer_peer] at hst
    rcases hst with ⟨_, _, hs, _⟩ | ⟨_, _, _, _, hs⟩
    · exact ⟨0, by change (c.mem.cell (symmSigAddr r r)).readAs .nat = _; rw [hs]; rfl⟩
    · split_ifs at hs
      · exact ⟨1, by change (c.mem.cell (symmSigAddr r r)).readAs .nat = _; rw [hs]; rfl⟩
      · exact ⟨0, by change (c.mem.cell (symmSigAddr r r)).readAs .nat = _; rw [hs]; rfl⟩
  have hrs0_nat : ∃ n, c.toMachine.count? (ringPTLaunch T persist reach w vals).initialCount (.word (rsCntAddr r (peer r))) = some n := by
    rcases inv.r0State r with ⟨_, hc, _, _⟩ | ⟨_, _, _, hc, _⟩
    · exact ⟨_, by change (c.mem.cell (rsCntAddr r (peer r))).readAs .nat = _; rw [hc]; rfl⟩
    · exact ⟨_, by change (c.mem.cell (rsCntAddr r (peer r))).readAs .nat = _; rw [hc]; rfl⟩
  have hrs1_nat : ∃ n, c.toMachine.count? (ringPTLaunch T persist reach w vals).initialCount (.word (rsCntAddr r r)) = some n := by
    rcases inv.r1State r with ⟨_, hc, _, _⟩ | ⟨_, _, _, hc, _⟩
    · exact ⟨_, by change (c.mem.cell (rsCntAddr r r)).readAs .nat = _; rw [hc]; rfl⟩
    · exact ⟨_, by change (c.mem.cell (rsCntAddr r r)).readAs .nat = _; rw [hc]; rfl⟩
  rcases ringCursorAt_waiting_cases hpc with
    hval | hval | hval | hval | hval | hval | hval | hval | hval |
    hval | hval | hval | hval | hval | hval | hval | hval | hval
  all_goals rw [hval] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
  all_goals obtain ⟨rfl, rfl, rfl⟩ := hpc
  · -- 1: waitFlag
    obtain ⟨n, hn⟩ := hflag_nat
    exact wait_or_block _ _ _ _ _ n _ rfl rfl rfl rfl
      (ringPT_access_ok _ _ fun _ _ _ hm => by simp [waitFlagEm, Event.accesses] at hm; left; rw [hm.2.1]; rfl) hn
  · -- 3: barArr #1
    exact .inl (bump_step _ _ (Counter.value (fun _ => 0) c.trace (ctaBar r pid)) _ rfl rfl rfl rfl
      (by simp [barArrEm, Event.AccessibleBy, Event.accesses, Bump.accesses, ctaBar]) (fun _ => by
        have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by funext cnt; cases cnt <;> rfl
        simp [Machine.count?, ctaBar, hinit0]))
  · -- 5: barWait 1
    exact wait_or_block _ _ _ _ _ (Counter.value (fun _ => 0) c.trace (ctaBar r pid)) _ rfl rfl rfl rfl
      (by simp [barWaitEm, Event.AccessibleBy, Event.accesses, ctaBar]) (by
        have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by funext cnt; cases cnt <;> rfl
        simp [Machine.count?, ctaBar, hinit0])
  · -- 7: rsCntRmw 0
    obtain ⟨n, hn⟩ := hrs0_nat
    exact .inl (bump_step _ _ n _ rfl rfl rfl rfl
      (ringPT_access_ok _ _ fun _ _ _ hm => by simp [rsCntRmwEm, Event.accesses, Bump.accesses] at hm; left; rw [hm.2.1]; rfl) (fun _ => hn))
  · -- 9: fence 0
    exact .inl (fence_step _ _ _ rfl rfl rfl rfl)
  · -- 11: sigSet 0
    exact .inl (bump_step _ _ 0 _ rfl rfl rfl rfl
      (ringPT_access_ok _ _ fun _ _ _ hm => by
        simp [sigSetEm, Event.accesses, Bump.accesses] at hm; right; exact ⟨peer r, by rw [hm.2.1]; rfl, by rw [hm.2.1]; simp [symmSigAddr, isSymm]⟩)
      (fun h' => by cases h'))
  · -- 13: barArr #2
    exact .inl (bump_step _ _ (Counter.value (fun _ => 0) c.trace (ctaBar r pid)) _ rfl rfl rfl rfl
      (by simp [barArrEm, Event.AccessibleBy, Event.accesses, Bump.accesses, ctaBar]) (fun _ => by
        have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by funext cnt; cases cnt <;> rfl
        simp [Machine.count?, ctaBar, hinit0]))
  · -- 15: barWait 2
    exact wait_or_block _ _ _ _ _ (Counter.value (fun _ => 0) c.trace (ctaBar r pid)) _ rfl rfl rfl rfl
      (by simp [barWaitEm, Event.AccessibleBy, Event.accesses, ctaBar]) (by
        have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by funext cnt; cases cnt <;> rfl
        simp [Machine.count?, ctaBar, hinit0])
  · -- 17: waitSig
    obtain ⟨n, hn⟩ := hsig_nat
    exact wait_or_block _ _ _ _ _ n _ rfl rfl rfl rfl
      (ringPT_access_ok _ _ fun _ _ _ hm => by simp [waitSigEm, Event.accesses] at hm; left; rw [hm.2.1]; rfl) hn
  · -- 19: barArr #3
    exact .inl (bump_step _ _ (Counter.value (fun _ => 0) c.trace (ctaBar r pid)) _ rfl rfl rfl rfl
      (by simp [barArrEm, Event.AccessibleBy, Event.accesses, Bump.accesses, ctaBar]) (fun _ => by
        have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by funext cnt; cases cnt <;> rfl
        simp [Machine.count?, ctaBar, hinit0]))
  · -- 21: barWait 3
    exact wait_or_block _ _ _ _ _ (Counter.value (fun _ => 0) c.trace (ctaBar r pid)) _ rfl rfl rfl rfl
      (by simp [barWaitEm, Event.AccessibleBy, Event.accesses, ctaBar]) (by
        have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by funext cnt; cases cnt <;> rfl
        simp [Machine.count?, ctaBar, hinit0])
  · -- 23: barArr #4
    exact .inl (bump_step _ _ (Counter.value (fun _ => 0) c.trace (ctaBar r pid)) _ rfl rfl rfl rfl
      (by simp [barArrEm, Event.AccessibleBy, Event.accesses, Bump.accesses, ctaBar]) (fun _ => by
        have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by funext cnt; cases cnt <;> rfl
        simp [Machine.count?, ctaBar, hinit0]))
  · -- 25: barWait 4
    exact wait_or_block _ _ _ _ _ (Counter.value (fun _ => 0) c.trace (ctaBar r pid)) _ rfl rfl rfl rfl
      (by simp [barWaitEm, Event.AccessibleBy, Event.accesses, ctaBar]) (by
        have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by funext cnt; cases cnt <;> rfl
        simp [Machine.count?, ctaBar, hinit0])
  · -- 27: rsCntRmw 1
    obtain ⟨n, hn⟩ := hrs1_nat
    exact .inl (bump_step _ _ n _ rfl rfl rfl rfl
      (ringPT_access_ok _ _ fun _ _ _ hm => by simp [rsCntRmwEm, Event.accesses, Bump.accesses] at hm; left; rw [hm.2.1]; rfl) (fun _ => hn))
  · -- 29: fence 1
    exact .inl (fence_step _ _ _ rfl rfl rfl rfl)
  · -- 31: sigSet 1
    exact .inl (bump_step _ _ 0 _ rfl rfl rfl rfl
      (ringPT_access_ok _ _ fun _ _ _ hm => by
        simp [sigSetEm, Event.accesses, Bump.accesses] at hm; right; exact ⟨peer r, by rw [hm.2.1]; rfl, by rw [hm.2.1]; simp [symmSigAddr, isSymm]⟩)
      (fun h' => by cases h'))
  · -- 33: barArr #5
    exact .inl (bump_step _ _ (Counter.value (fun _ => 0) c.trace (ctaBar r pid)) _ rfl rfl rfl rfl
      (by simp [barArrEm, Event.AccessibleBy, Event.accesses, Bump.accesses, ctaBar]) (fun _ => by
        have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by funext cnt; cases cnt <;> rfl
        simp [Machine.count?, ctaBar, hinit0]))
  · -- 35: barWait 5
    exact wait_or_block _ _ _ _ _ (Counter.value (fun _ => 0) c.trace (ctaBar r pid)) _ rfl rfl rfl rfl
      (by simp [barWaitEm, Event.AccessibleBy, Event.accesses, ctaBar]) (by
        have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by funext cnt; cases cnt <;> rfl
        simp [Machine.count?, ctaBar, hinit0])

/-- Absence of faults along every reachable run of `ringPTLaunch` from cleared flags (zero
trust assumptions). -/
theorem ringPerThread_no_fault {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀) :
    ∀ sched final,
      Run (ringPTLaunch T persist reach w vals) ((ringPTLaunch T persist reach w vals).initial s₀) sched final →
      ¬ Fault (ringPTLaunch T persist reach w vals) final := by
  intro sched final hrun hflt
  obtain ⟨ps, rs, inv⟩ := ptInv_run (hT := hT) hclr hrun
  rcases hflt with ⟨a, cur, atPC, hno, hbad⟩ | ⟨o, ho, _⟩
  · cases hw : ptWho? T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptWho? hw; subst ha
      cases who with
      | prod r j =>
        cases cur with
        | ready pc => exact hno (prod_ready_can_step inv atPC)
        | waiting h tl k => exact hno (prod_wait_can_step inv atPC)
      | ring r pid t =>
        cases cur with
        | ready pc => exact hno (ring_ready_can_step inv atPC)
        | waiting h tl k =>
          rcases ring_wait_step_or_blocked inv atPC with hstep | hblk
          · exact hno hstep
          · exact hbad hblk
  · rw [inv.noPending] at ho; cases ho

/-- Combined `Safe` judgment (`SoundLaunch ∧ DRF ∧ NoFault`) for `ringPTLaunch` under
A21/A22. -/
theorem ringPerThread_safe {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    Safe (ringPTLaunch T persist reach w vals) s₀ :=
  ⟨ringPerThread_sound T persist reach w vals,
   ringPerThread_drf (hT := hT) hclr fsrc wsrc,
   ringPerThread_no_fault (hT := hT) hclr⟩

/-! ## 5. Termination from Every Prefix (`ringPerThread_can_complete`) and `Completes` -/

private def prodRem (k : Nat) : Nat := if k ≤ 5 then 6 - k else 0

private def ptRem {T : Nat} (ps : Fin 2 → Fin 2 → Nat) (rs : Fin 2 → Fin 2 → Fin T → Nat) : Nat :=
  (∑ r : Fin 2, ∑ j : Fin 2, prodRem (ps r j)) +
  (∑ r : Fin 2, ∑ pid : Fin 2, ∑ t : Fin T, (37 - rs r pid t))

private theorem prodCursorAt_eq_none_iff {persist : Bool} {r j : Fin 2} {k : Nat} (_hbd : k ≤ 7) :
    prodCursorAt persist r j k = none ↔ 6 ≤ k := by
  rcases hk : k with _ | _ | _ | _ | _ | _ | _ | _ <;> simp [prodCursorAt]

private theorem ringCursorAt_eq_none_iff {T : Nat} {r pid : Fin 2} {t : Fin T} {k : Nat} (hbd : k ≤ 37) :
    ringCursorAt T r pid t k = none ↔ k = 37 := by
  match k with
  | 37 => simp [ringCursorAt]
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 |
    19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 32 | 33 | 34 | 35 | 36 =>
    simp [ringCursorAt]
  | n + 38 => omega

private theorem prodCursorAt_inj {persist : Bool} {r j : Fin 2} {k₁ k₂ : Nat}
    (h1 : k₁ ≤ 5) (h2 : k₂ ≤ 5) (heq : prodCursorAt persist r j k₁ = prodCursorAt persist r j k₂) :
    k₁ = k₂ := by
  match k₁, k₂ with
  | 0, 0 | 1, 1 | 2, 2 | 3, 3 | 4, 4 | 5, 5 => rfl
  | 0, 1 | 0, 2 | 0, 3 | 0, 4 | 0, 5 | 1, 0 | 1, 2 | 1, 3 | 1, 4 | 1, 5
  | 2, 0 | 2, 1 | 2, 3 | 2, 4 | 2, 5 | 3, 0 | 3, 1 | 3, 2 | 3, 4 | 3, 5
  | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 5 | 5, 0 | 5, 1 | 5, 2 | 5, 3 | 5, 4 =>
    simp [prodCursorAt, cntRmwEm, flagSetEm] at heq
  | _ + 6, _ | _, _ + 6 => omega

private def ringStepOfCursor (T : Nat) (r : Fin 2) : Option (Cursor PTPC) → Nat
  | some (.ready (.ring .rWaitFlag)) => 0
  | some (.waiting ⟨_, .wait (.word _) .eq 1 (.atomic .gpu .acquire), _⟩ _ _) => 1
  | some (.ready (.ring .r0Compute)) => 2
  | some (.ready (.ring .r0Bar1Wait)) => 4
  | some (.waiting ⟨_, .wait (.phase _ 0) .ge n _, _⟩ _ _) =>
      if n = 1 * T then 5 else if n = 2 * T then 15 else if n = 3 * T then 21
      else if n = 4 * T then 25 else 35
  | some (.ready (.ring .r0RsRmw)) => 6
  | some (.waiting ⟨_, .bump ⟨.word p, .add, 1, .atomic .sys .acqRel⟩, _⟩ _ _) =>
      if p = rsCntAddr r (peer r) then 7 else 27
  | some (.ready (.ring .r0Fence)) => 8
  | some (.ready (.ring .r0Signal)) => 10
  | some (.waiting ⟨_, .bump ⟨.word p, .set, 1, .shmem .release⟩, _⟩ _ _) =>
      if p = symmSigAddr (peer r) (peer r) then 11 else 31
  | some (.ready (.ring .r0Bar2Arr)) => 12
  | some (.ready (.ring .r0Bar2Wait)) => 14
  | some (.ready (.ring .r1WaitSig)) => 16
  | some (.waiting ⟨_, .wait (.word _) .eq 1 (.shmem .acquire), _⟩ _ _) => 17
  | some (.ready (.ring .r1Bar3Arr)) => 18
  | some (.ready (.ring .r1Bar3Wait)) => 20
  | some (.ready (.ring .r1Compute)) => 22
  | some (.ready (.ring .r1Bar4Wait)) => 24
  | some (.ready (.ring .r1RsRmw)) => 26
  | some (.ready (.ring .r1Fence)) => 28
  | some (.ready (.ring .r1Signal)) => 30
  | some (.ready (.ring .r1Bar5Arr)) => 32
  | some (.ready (.ring .r1Bar5Wait)) => 34
  | some (.ready (.ring .rDone)) => 36
  | some (.waiting ⟨_, .bump ⟨.phase _ 0, .add, 1, .atomic .cta .release⟩, _⟩ _ k) =>
      match k [] with
      | .ring .r0Bar1Wait => 3
      | .ring .r0Bar2Wait => 13
      | .ring .r1Bar3Wait => 19
      | .ring .r1Bar4Wait => 23
      | _ => 33
  | some (.waiting ⟨_, .fence _, _⟩ _ k) =>
      match k [] with
      | .ring .r0Signal => 9
      | _ => 29
  | _ => 37

private theorem ringCursorAt_inj {T : Nat} {r pid : Fin 2} {t : Fin T} {k₁ k₂ : Nat}
    (h1 : k₁ ≤ 36) (h2 : k₂ ≤ 36) (heq : ringCursorAt T r pid t k₁ = ringCursorAt T r pid t k₂) :
    k₁ = k₂ := by
  have hTpos : 0 < T := by cases t with | mk _ ht => omega
  have hinv : ∀ k ≤ 36, ringStepOfCursor T r (ringCursorAt T r pid t k) = k := by
    intro k hk
    match k with
    | 0 | 1 | 2 | 3 | 4 | 6 | 8 | 9 | 10 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 20 | 22 | 23 | 24 | 26 | 28 | 29 | 30 | 32 | 33 | 34 | 36 =>
      rfl
    | 5 => change (if 1 * T = 1 * T then 5 else _) = 5; exact if_pos rfl
    | 15 =>
      change (if 2 * T = 1 * T then 5 else if 2 * T = 2 * T then 15 else _) = 15
      rw [if_neg (by omega), if_pos rfl]
    | 21 =>
      change (if 3 * T = 1 * T then 5 else if 3 * T = 2 * T then 15 else if 3 * T = 3 * T then 21 else _) = 21
      rw [if_neg (by omega), if_neg (by omega), if_pos rfl]
    | 25 =>
      change (if 4 * T = 1 * T then 5 else if 4 * T = 2 * T then 15 else if 4 * T = 3 * T then 21 else if 4 * T = 4 * T then 25 else 35) = 25
      rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos rfl]
    | 35 =>
      change (if 5 * T = 1 * T then 5 else if 5 * T = 2 * T then 15 else if 5 * T = 3 * T then 21 else if 5 * T = 4 * T then 25 else 35) = 35
      rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]
    | 7 => change (if rsCntAddr r (peer r) = rsCntAddr r (peer r) then 7 else 27) = 7; exact if_pos rfl
    | 27 =>
      change (if rsCntAddr r r = rsCntAddr r (peer r) then 7 else 27) = 27
      exact if_neg (fun e => peer_ne r (rsCntAddr_inj e).2.symm)
    | 11 => change (if symmSigAddr (peer r) (peer r) = symmSigAddr (peer r) (peer r) then 11 else 31) = 11; exact if_pos rfl
    | 31 =>
      change (if symmSigAddr (peer r) r = symmSigAddr (peer r) (peer r) then 11 else 31) = 31
      exact if_neg (fun e => peer_ne r (symmSigAddr_inj e).2.symm)
    | _ + 37 => omega
  have := congrArg (ringStepOfCursor T r) heq
  rw [hinv k₁ h1, hinv k₂ h2] at this
  exact this

private theorem step_decreases_ptRem {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {s u : Config PTPC} {ch : Choice} {ps ps' : Fin 2 → Fin 2 → Nat} {rs rs' : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ s ps rs)
    (inv' : PTInvAt T hT persist vals s₀ u ps' rs')
    (st : step (ringPTLaunch T persist reach w vals) s ch u) :
    ptRem ps' rs' < ptRem ps rs := by
  -- Every `step` on `ringPTLaunch` is `.segment` or `.fire` by some `who`, changing ONLY `who`'s cursor!
  have hle_p : ∀ r j, prodRem (ps' r j) ≤ prodRem (ps r j) := by
    intro r j
    by_cases heq : u.pc (prodAgent r j) = s.pc (prodAgent r j)
    · rw [inv'.prodPC, inv.prodPC] at heq
      by_cases h6 : 6 ≤ ps r j
      · have hnone : prodCursorAt persist r j (ps r j) = none := (prodCursorAt_eq_none_iff (inv.psBound r j)).mpr h6
        rw [hnone] at heq
        have h6' := (prodCursorAt_eq_none_iff (inv'.psBound r j)).mp heq
        simp [prodRem, show ¬ (ps r j ≤ 5) by omega, show ¬ (ps' r j ≤ 5) by omega]
      · have h5 : ps r j ≤ 5 := by omega
        have h5' : ps' r j ≤ 5 := by
          by_contra hgt; have hnone' : prodCursorAt persist r j (ps' r j) = none := (prodCursorAt_eq_none_iff (inv'.psBound r j)).mpr (by omega)
          rw [hnone'] at heq; exact absurd ((prodCursorAt_eq_none_iff (inv.psBound r j)).mp heq.symm) h6
        rw [prodCursorAt_inj h5' h5 heq]
    · -- Only possible if `ch = .agent (prodAgent r j)` stepped from `ps r j ≤ 5` to a strictly larger stage!
      cases st with
      | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
        have : o ∈ pre ++ o :: post := by simp
        rw [← hout, inv.noPending] at this; cases this
      | @segment a pc seg mem' atPC _ _ _ hrun =>
        have ha : a = prodAgent r j := by
          by_contra hne; exact heq (Function.update_of_ne (Ne.symm hne) _ _)
        subst ha
        have h5 : ps r j ≤ 5 := by
          by_contra hgt
          have hnone : prodCursorAt persist r j (ps r j) = none := (prodCursorAt_eq_none_iff (inv.psBound r j)).mpr (by omega)
          rw [← inv.prodPC, atPC] at hnone; cases hnone
        have hcur : prodCursorAt persist r j (ps' r j) = (((ringPTLaunch T persist reach w vals).program (prodAgent r j)).next pc s.mem).cursor := by
          rw [← inv'.prodPC]; exact Function.update_self _ _ _
        have hpc := inv.prodPC r j; rw [atPC] at hpc
        rw [ringPTLaunch_prog_prod] at hcur
        rcases hv : ps r j with _ | _ | _ | _ | _ | _ | _ | _ <;>
          rw [hv] at hpc <;> simp [prodCursorAt] at hpc
        · rw [hpc] at hcur; simp [prodProg, Next.cursor] at hcur
          have h1 : ps' r j = 1 := by
            have h5' : ps' r j ≤ 5 := by
              by_contra hgt; rw [(prodCursorAt_eq_none_iff (inv'.psBound r j)).mpr (by omega)] at hcur; cases hcur
            exact prodCursorAt_inj h5' (k₂ := 1) (by omega) hcur
          simp [prodRem, h1]
        · rw [hpc] at hcur; simp [prodProg, Next.cursor] at hcur
          have h3 : ps' r j = 3 := by
            have h5' : ps' r j ≤ 5 := by
              by_contra hgt; rw [(prodCursorAt_eq_none_iff (inv'.psBound r j)).mpr (by omega)] at hcur; cases hcur
            exact prodCursorAt_inj h5' (k₂ := 3) (by omega) hcur
          simp [prodRem, h3]
        · rw [hpc] at hcur; simp [prodProg, Next.cursor] at hcur
          have h6' := (prodCursorAt_eq_none_iff (inv'.psBound r j)).mp hcur
          simp [prodRem, show ¬ (ps' r j ≤ 5) by omega]
        · rw [hpc] at hcur; simp [prodProg, Next.cursor] at hcur
          have h6' := (prodCursorAt_eq_none_iff (inv'.psBound r j)).mp hcur
          simp [prodRem, show ¬ (ps' r j ≤ 5) by omega]
      | @fire a h tl k final vs atPC _ events =>
        have ha : a = prodAgent r j := by
          by_contra hne; exact heq (Function.update_of_ne (Ne.symm hne) _ _)
        subst ha
        have hcur : prodCursorAt persist r j (ps' r j) = some (.ready (k vs)) := by
          rw [← inv'.prodPC]; exact Function.update_self _ _ _
        have hpc := inv.prodPC r j; rw [atPC] at hpc
        rcases hv : ps r j with _ | _ | _ | _ | _ | _ | _ | _ <;>
          rw [hv] at hpc <;> simp [prodCursorAt] at hpc
        · obtain ⟨_, _, rfl⟩ := hpc
          have h5' : ps' r j ≤ 5 := by
            by_contra hgt; rw [(prodCursorAt_eq_none_iff (inv'.psBound r j)).mpr (by omega)] at hcur; cases hcur
          unfold prodCntCont at hcur; split at hcur
          · have h2 : ps' r j = 2 := prodCursorAt_inj h5' (k₂ := 2) (by omega) hcur
            simp [prodRem, h2]
          · have h5'' : ps' r j = 5 := prodCursorAt_inj h5' (k₂ := 5) (by omega) hcur
            simp [prodRem, h5'']
        · obtain ⟨_, _, rfl⟩ := hpc
          have h5' : ps' r j ≤ 5 := by
            by_contra hgt; rw [(prodCursorAt_eq_none_iff (inv'.psBound r j)).mpr (by omega)] at hcur; cases hcur
          have h4 : ps' r j = 4 := prodCursorAt_inj h5' (k₂ := 4) (by omega) hcur
          simp [prodRem, h4]
  -- Wait: rather than re-proving monotonicity via `pc`, we can prove the SINGLE-STEP strict decrease
  -- directly on the `step` case analysis (which gives BOTH `hle_p`, `hle_r`, and the strict inequality
  -- at the stepping agent in one pass!). Let's do that cleanly for ring agents too:
  have hle_r : ∀ r pid t, (37 - rs' r pid t) ≤ (37 - rs r pid t) := by
    intro r pid t
    by_cases heq : u.pc (ringThr r pid t) = s.pc (ringThr r pid t)
    · rw [inv'.ringPC, inv.ringPC] at heq
      by_cases h37 : rs r pid t = 37
      · rw [h37] at heq
        have h37' := (ringCursorAt_eq_none_iff (inv'.rsBound r pid t)).mp heq
        omega
      · have h36 : rs r pid t ≤ 36 := by have := inv.rsBound r pid t; omega
        have h36' : rs' r pid t ≤ 36 := by
          by_contra hgt
          have hnone : ringCursorAt T r pid t (rs' r pid t) = none :=
            (ringCursorAt_eq_none_iff (inv'.rsBound r pid t)).mpr (by have := inv'.rsBound r pid t; omega)
          rw [hnone] at heq; exact absurd ((ringCursorAt_eq_none_iff (inv.rsBound r pid t)).mp heq.symm) h37
        rw [ringCursorAt_inj h36' h36 heq]
    · cases st with
      | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
        have : o ∈ pre ++ o :: post := by simp
        rw [← hout, inv.noPending] at this; cases this
      | @segment a pc seg mem' atPC _ _ _ hrun =>
        have ha : a = ringThr r pid t := by
          by_contra hne; exact heq (Function.update_of_ne (Ne.symm hne) _ _)
        subst ha
        have hpc := inv.ringPC r pid t; rw [atPC] at hpc
        have hcur : ringCursorAt T r pid t (rs' r pid t) = (((ringPTLaunch T persist reach w vals).program (ringThr r pid t)).next pc s.mem).cursor := by
          rw [← inv'.ringPC]; exact Function.update_self _ _ _
        rw [ringPTLaunch_prog_ring] at hcur
        by_cases h2 : rs r pid t = 2
        · rw [h2] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc; rw [hpc] at hcur
          have h36' : rs' r pid t ≤ 36 := by by_contra hgt; rw [(ringCursorAt_eq_none_iff (inv'.rsBound r pid t)).mpr (by have := inv'.rsBound r pid t; omega)] at hcur; cases hcur
          have h3 := ringCursorAt_inj h36' (k₂ := 3) (by omega) hcur; omega
        · by_cases h22 : rs r pid t = 22
          · rw [h22] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc; rw [hpc] at hcur
            have h36' : rs' r pid t ≤ 36 := by by_contra hgt; rw [(ringCursorAt_eq_none_iff (inv'.rsBound r pid t)).mpr (by have := inv'.rsBound r pid t; omega)] at hcur; cases hcur
            have h23 := ringCursorAt_inj h36' (k₂ := 23) (by omega) hcur; omega
          · obtain ⟨p, rfl, _, _, hle36, hnxt⟩ := ringCursorAt_idle_props (inv.nonZeroSkip r pid t) hpc h2 h22
            rw [hnxt s.mem] at hcur
            by_cases h36 : rs r pid t = 36
            · rw [h36] at hcur; have := (ringCursorAt_eq_none_iff (inv'.rsBound r pid t)).mp hcur; omega
            · have h36' : rs' r pid t ≤ 36 := by
                by_contra hgt; rw [(ringCursorAt_eq_none_iff (inv'.rsBound r pid t)).mpr (by have := inv'.rsBound r pid t; omega)] at hcur
                have := (ringCursorAt_eq_none_iff (by omega)).mp hcur.symm; omega
              have := ringCursorAt_inj h36' (by omega) hcur; omega
      | @fire a h tl k final vs atPC _ events =>
        have ha : a = ringThr r pid t := by
          by_contra hne; exact heq (Function.update_of_ne (Ne.symm hne) _ _)
        subst ha
        have hpc := inv.ringPC r pid t; rw [atPC] at hpc
        have hcur : ringCursorAt T r pid t (rs' r pid t) = some (.ready (k vs)) := by
          rw [← inv'.ringPC]; exact Function.update_self _ _ _
        have h36' : rs' r pid t ≤ 36 := by
          by_contra hgt; rw [(ringCursorAt_eq_none_iff (inv'.rsBound r pid t)).mpr (by have := inv'.rsBound r pid t; omega)] at hcur; cases hcur
        rcases ringCursorAt_waiting_cases hpc with
          hv | hv | hv | hv | hv | hv | hv | hv | hv |
          hv | hv | hv | hv | hv | hv | hv | hv | hv
        all_goals rw [hv] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
        all_goals obtain ⟨_, _, rfl⟩ := hpc
        · have := ringCursorAt_inj h36' (k₂ := 2) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 4) (by omega) hcur; omega
        · by_cases ht0 : (t.val == 0) = true
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 6) (by omega) hcur; omega
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 12) (by omega) hcur; omega
        · unfold r0RsCont at hcur; split at hcur
          · have := ringCursorAt_inj h36' (k₂ := 8) (by omega) hcur; omega
          · have := ringCursorAt_inj h36' (k₂ := 12) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 10) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 12) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 14) (by omega) hcur; omega
        · by_cases ht0 : (t.val == 0) = true
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 16) (by omega) hcur; omega
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 18) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 18) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 20) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 22) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 24) (by omega) hcur; omega
        · by_cases ht0 : (t.val == 0) = true
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 26) (by omega) hcur; omega
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 32) (by omega) hcur; omega
        · unfold r1RsCont at hcur; split at hcur
          · have := ringCursorAt_inj h36' (k₂ := 28) (by omega) hcur; omega
          · have := ringCursorAt_inj h36' (k₂ := 32) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 30) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 32) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 34) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 36) (by omega) hcur; omega
  -- Now exhibit the strictly decreased coordinate at the stepping agent!
  have hsum_p_le : (∑ r : Fin 2, ∑ j : Fin 2, prodRem (ps' r j)) ≤ ∑ r : Fin 2, ∑ j : Fin 2, prodRem (ps r j) :=
    Finset.sum_le_sum fun r _ => Finset.sum_le_sum fun j _ => hle_p r j
  have hsum_r_le : (∑ r : Fin 2, ∑ pid : Fin 2, ∑ t : Fin T, (37 - rs' r pid t)) ≤
      ∑ r : Fin 2, ∑ pid : Fin 2, ∑ t : Fin T, (37 - rs r pid t) :=
    Finset.sum_le_sum fun r _ => Finset.sum_le_sum fun pid _ => Finset.sum_le_sum fun t _ => hle_r r pid t
  -- Helper: a strict decrease at one coordinate strictly decreases a Finset sum!
  have hlt_of_p : ∀ r₀ j₀, prodRem (ps' r₀ j₀) < prodRem (ps r₀ j₀) → ptRem ps' rs' < ptRem ps rs := by
    intro r₀ j₀ hlt
    have hs1 : (∑ r : Fin 2, ∑ j : Fin 2, prodRem (ps' r j)) < ∑ r : Fin 2, ∑ j : Fin 2, prodRem (ps r j) :=
      Finset.sum_lt_sum (fun r _ => Finset.sum_le_sum fun j _ => hle_p r j)
        ⟨r₀, Finset.mem_univ _, Finset.sum_lt_sum (fun j _ => hle_p r₀ j) ⟨j₀, Finset.mem_univ _, hlt⟩⟩
    unfold ptRem; omega
  have hlt_of_r : ∀ r₀ pid₀ t₀, (37 - rs' r₀ pid₀ t₀) < (37 - rs r₀ pid₀ t₀) → ptRem ps' rs' < ptRem ps rs := by
    intro r₀ pid₀ t₀ hlt
    have hs2 : (∑ r : Fin 2, ∑ pid : Fin 2, ∑ t : Fin T, (37 - rs' r pid t)) <
        ∑ r : Fin 2, ∑ pid : Fin 2, ∑ t : Fin T, (37 - rs r pid t) :=
      Finset.sum_lt_sum (fun r _ => Finset.sum_le_sum fun pid _ => Finset.sum_le_sum fun t _ => hle_r r pid t)
        ⟨r₀, Finset.mem_univ _,
          Finset.sum_lt_sum (fun pid _ => Finset.sum_le_sum fun t _ => hle_r r₀ pid t)
            ⟨pid₀, Finset.mem_univ _,
              Finset.sum_lt_sum (fun t _ => hle_r r₀ pid₀ t) ⟨t₀, Finset.mem_univ _, hlt⟩⟩⟩
    unfold ptRem; omega
  cases st with
  | @deliver pre post o _ _ hout _ _ _ _ _ _ =>
    have : o ∈ pre ++ o :: post := by simp
    rw [← hout, inv.noPending] at this; cases this
  | @segment a pc seg mem' atPC _ _ _ hrun =>
    cases hw : ptWho? T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptWho? hw; subst ha
      cases who with
      | prod r₀ j₀ =>
        dsimp only [PTWho.agent] at atPC
        apply hlt_of_p r₀ j₀
        have hcur : prodCursorAt persist r₀ j₀ (ps' r₀ j₀) = (((ringPTLaunch T persist reach w vals).program (prodAgent r₀ j₀)).next pc s.mem).cursor := by
          rw [← inv'.prodPC]; exact Function.update_self _ _ _
        have hpc := inv.prodPC r₀ j₀; rw [atPC] at hpc; rw [ringPTLaunch_prog_prod] at hcur
        rcases hv : ps r₀ j₀ with _ | _ | _ | _ | _ | _ | _ | _ <;>
          rw [hv] at hpc <;> simp [prodCursorAt] at hpc
        · rw [hpc] at hcur; simp [prodProg, Next.cursor] at hcur
          have h5' : ps' r₀ j₀ ≤ 5 := by by_contra hgt; rw [(prodCursorAt_eq_none_iff (inv'.psBound r₀ j₀)).mpr (by omega)] at hcur; cases hcur
          have h1 := prodCursorAt_inj h5' (k₂ := 1) (by omega) hcur; simp [prodRem, h1]
        · rw [hpc] at hcur; simp [prodProg, Next.cursor] at hcur
          have h5' : ps' r₀ j₀ ≤ 5 := by by_contra hgt; rw [(prodCursorAt_eq_none_iff (inv'.psBound r₀ j₀)).mpr (by omega)] at hcur; cases hcur
          have h3 := prodCursorAt_inj h5' (k₂ := 3) (by omega) hcur; simp [prodRem, h3]
        · rw [hpc] at hcur; simp [prodProg, Next.cursor] at hcur
          have h6' := (prodCursorAt_eq_none_iff (inv'.psBound r₀ j₀)).mp hcur
          simp [prodRem, show ¬ (ps' r₀ j₀ ≤ 5) by omega]
        · rw [hpc] at hcur; simp [prodProg, Next.cursor] at hcur
          have h6' := (prodCursorAt_eq_none_iff (inv'.psBound r₀ j₀)).mp hcur
          simp [prodRem, show ¬ (ps' r₀ j₀ ≤ 5) by omega]
      | ring r₀ pid₀ t₀ =>
        dsimp only [PTWho.agent] at atPC
        apply hlt_of_r r₀ pid₀ t₀
        have hpc := inv.ringPC r₀ pid₀ t₀; rw [atPC] at hpc
        have hcur : ringCursorAt T r₀ pid₀ t₀ (rs' r₀ pid₀ t₀) = (((ringPTLaunch T persist reach w vals).program (ringThr r₀ pid₀ t₀)).next pc s.mem).cursor := by
          rw [← inv'.ringPC]; exact Function.update_self _ _ _
        rw [ringPTLaunch_prog_ring] at hcur
        by_cases h2 : rs r₀ pid₀ t₀ = 2
        · rw [h2] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc; rw [hpc] at hcur
          have h36' : rs' r₀ pid₀ t₀ ≤ 36 := by by_contra hgt; rw [(ringCursorAt_eq_none_iff (inv'.rsBound r₀ pid₀ t₀)).mpr (by have := inv'.rsBound r₀ pid₀ t₀; omega)] at hcur; cases hcur
          have h3 := ringCursorAt_inj h36' (k₂ := 3) (by omega) hcur; omega
        · by_cases h22 : rs r₀ pid₀ t₀ = 22
          · rw [h22] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.ready.injEq] at hpc; rw [hpc] at hcur
            have h36' : rs' r₀ pid₀ t₀ ≤ 36 := by by_contra hgt; rw [(ringCursorAt_eq_none_iff (inv'.rsBound r₀ pid₀ t₀)).mpr (by have := inv'.rsBound r₀ pid₀ t₀; omega)] at hcur; cases hcur
            have h23 := ringCursorAt_inj h36' (k₂ := 23) (by omega) hcur; omega
          · obtain ⟨p, rfl, _, _, hle36, hnxt⟩ := ringCursorAt_idle_props (inv.nonZeroSkip r₀ pid₀ t₀) hpc h2 h22
            rw [hnxt s.mem] at hcur
            by_cases h36 : rs r₀ pid₀ t₀ = 36
            · rw [h36] at hcur; have := (ringCursorAt_eq_none_iff (inv'.rsBound r₀ pid₀ t₀)).mp hcur; omega
            · have h36' : rs' r₀ pid₀ t₀ ≤ 36 := by
                by_contra hgt; rw [(ringCursorAt_eq_none_iff (inv'.rsBound r₀ pid₀ t₀)).mpr (by have := inv'.rsBound r₀ pid₀ t₀; omega)] at hcur
                have := (ringCursorAt_eq_none_iff (by omega)).mp hcur.symm; omega
              have := ringCursorAt_inj h36' (by omega) hcur; omega
  | @fire a h tl k final vs atPC _ events =>
    cases hw : ptWho? T a with
    | none => rw [inv.otherNone a hw] at atPC; cases atPC
    | some who =>
      have ha := eq_of_ptWho? hw; subst ha
      cases who with
      | prod r₀ j₀ =>
        dsimp only [PTWho.agent] at atPC
        apply hlt_of_p r₀ j₀
        have hcur : prodCursorAt persist r₀ j₀ (ps' r₀ j₀) = some (.ready (k vs)) := by
          rw [← inv'.prodPC]; exact Function.update_self _ _ _
        have hpc := inv.prodPC r₀ j₀; rw [atPC] at hpc
        rcases hv : ps r₀ j₀ with _ | _ | _ | _ | _ | _ | _ | _ <;>
          rw [hv] at hpc <;> simp [prodCursorAt] at hpc
        · obtain ⟨_, _, rfl⟩ := hpc
          have h5' : ps' r₀ j₀ ≤ 5 := by by_contra hgt; rw [(prodCursorAt_eq_none_iff (inv'.psBound r₀ j₀)).mpr (by omega)] at hcur; cases hcur
          unfold prodCntCont at hcur; split at hcur
          · have h2 := prodCursorAt_inj h5' (k₂ := 2) (by omega) hcur; simp [prodRem, h2]
          · have h5'' := prodCursorAt_inj h5' (k₂ := 5) (by omega) hcur; simp [prodRem, h5'']
        · obtain ⟨_, _, rfl⟩ := hpc
          have h5' : ps' r₀ j₀ ≤ 5 := by by_contra hgt; rw [(prodCursorAt_eq_none_iff (inv'.psBound r₀ j₀)).mpr (by omega)] at hcur; cases hcur
          have h4 := prodCursorAt_inj h5' (k₂ := 4) (by omega) hcur; simp [prodRem, h4]
      | ring r₀ pid₀ t₀ =>
        dsimp only [PTWho.agent] at atPC
        apply hlt_of_r r₀ pid₀ t₀
        have hpc := inv.ringPC r₀ pid₀ t₀; rw [atPC] at hpc
        have hcur : ringCursorAt T r₀ pid₀ t₀ (rs' r₀ pid₀ t₀) = some (.ready (k vs)) := by
          rw [← inv'.ringPC]; exact Function.update_self _ _ _
        have h36' : rs' r₀ pid₀ t₀ ≤ 36 := by
          by_contra hgt; rw [(ringCursorAt_eq_none_iff (inv'.rsBound r₀ pid₀ t₀)).mpr (by have := inv'.rsBound r₀ pid₀ t₀; omega)] at hcur; cases hcur
        rcases ringCursorAt_waiting_cases hpc with
          hv | hv | hv | hv | hv | hv | hv | hv | hv |
          hv | hv | hv | hv | hv | hv | hv | hv | hv
        all_goals rw [hv] at hpc; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hpc
        all_goals obtain ⟨_, _, rfl⟩ := hpc
        · have := ringCursorAt_inj h36' (k₂ := 2) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 4) (by omega) hcur; omega
        · by_cases ht0 : (t₀.val == 0) = true
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 6) (by omega) hcur; omega
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 12) (by omega) hcur; omega
        · unfold r0RsCont at hcur; split at hcur
          · have := ringCursorAt_inj h36' (k₂ := 8) (by omega) hcur; omega
          · have := ringCursorAt_inj h36' (k₂ := 12) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 10) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 12) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 14) (by omega) hcur; omega
        · by_cases ht0 : (t₀.val == 0) = true
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 16) (by omega) hcur; omega
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 18) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 18) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 20) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 22) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 24) (by omega) hcur; omega
        · by_cases ht0 : (t₀.val == 0) = true
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 26) (by omega) hcur; omega
          · simp [ht0] at hcur; have := ringCursorAt_inj h36' (k₂ := 32) (by omega) hcur; omega
        · unfold r1RsCont at hcur; split at hcur
          · have := ringCursorAt_inj h36' (k₂ := 28) (by omega) hcur; omega
          · have := ringCursorAt_inj h36' (k₂ := 32) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 30) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 32) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 34) (by omega) hcur; omega
        · have := ringCursorAt_inj h36' (k₂ := 36) (by omega) hcur; omega

private theorem min_ring_can_step {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    {c : Config PTPC} {ps : Fin 2 → Fin 2 → Nat} {rs : Fin 2 → Fin 2 → Fin T → Nat}
    (inv : PTInvAt T hT persist vals s₀ c ps rs)
    (hprodDone : ∀ r j, 6 ≤ ps r j)
    {r₀ pid₀ : Fin 2} {t₀ : Fin T}
    (hlt : rs r₀ pid₀ t₀ < 37)
    (hmin : ∀ r pid t, rs r₀ pid₀ t₀ ≤ rs r pid t) :
    ∃ next, step (ringPTLaunch T persist reach w vals) c (.agent (ringThr r₀ pid₀ t₀)) next := by
  have hcur := inv.ringPC r₀ pid₀ t₀
  cases hpc : c.pc (ringThr r₀ pid₀ t₀) with
  | none =>
    rw [hpc] at hcur
    have := (ringCursorAt_eq_none_iff (inv.rsBound r₀ pid₀ t₀)).mp hcur.symm; omega
  | some cur =>
    cases cur with
    | ready pc => exact ring_ready_can_step inv hpc
    | waiting h tl k =>
      rcases ring_wait_step_or_blocked inv hpc with hstep | ⟨_, hblk⟩
      · exact hstep
      · exfalso
        obtain ⟨pre, x, post, mid, vs, heq, hfg, _, _, hreason⟩ := hblk
        -- Since `tl = []`, `pre = []` and `x = h` and `mid = c.toMachine`!
        have htl_nil : tl = [] := by
          rw [hpc] at hcur
          rcases ringCursorAt_waiting_cases hcur with
            hv | hv | hv | hv | hv | hv | hv | hv | hv |
            hv | hv | hv | hv | hv | hv | hv | hv | hv <;>
            (rw [hv] at hcur; simp [ringCursorAt] at hcur; exact hcur.2.1)
        subst htl_nil
        cases pre with
        | cons _ _ => simp at heq
        | nil =>
          simp only [List.nil_append, List.cons.injEq] at heq
          obtain ⟨rfl, rfl⟩ := heq
          cases hfg
          rcases hreason with hpf | ⟨cnt, cmp, thr, md, actual, _, hev, hcnt, hnh⟩
          · exact no_pendingFence_of_inv inv h hpf
          · -- Only wait states (`1, 5, 15, 17, 21, 25, 35`) can have `h.event = .wait ...`!
            have hsum_ge : ∀ m k, (∀ t : Fin T, m ≤ rs r₀ pid₀ t) → (∀ s, m ≤ s → k ≤ barArrOfStep s) →
                k * T ≤ Counter.value (fun _ => 0) c.trace (ctaBar r₀ pid₀) := by
              intro m k hall hba
              rw [inv.barCount r₀ pid₀]
              have := Finset.sum_le_sum (s := Finset.univ) (f := fun _ : Fin T => k)
                (g := fun t => barArrOfStep (rs r₀ pid₀ t)) (fun t _ => hba _ (hall t))
              simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul] at this
              rw [Nat.mul_comm] at this; exact this
            have hinit0 : (ringPTLaunch T persist reach w vals).initialCount = fun _ => 0 := by
              funext cnt; cases cnt <;> rfl
            rw [hpc] at hcur
            rcases ringCursorAt_waiting_cases hcur with
              hv | hv | hv | hv | hv | hv | hv | hv | hv |
              hv | hv | hv | hv | hv | hv | hv | hv | hv
            all_goals rw [hv] at hcur; simp only [ringCursorAt, Option.some.injEq, Cursor.waiting.injEq] at hcur
            all_goals obtain ⟨rfl, _, _⟩ := hcur
            all_goals try (simp [barArrEm, rsCntRmwEm, fenceEm, sigSetEm] at hev)
            · -- 1: waitFlagEm -> prodDone forces flagAddr r₀ = 1!
              simp [waitFlagEm] at hev; obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              rcases inv.prodState r₀ with ⟨hlt2, _, _, _⟩ | ⟨_, jL, hjL, _, _, hflg⟩
              · have := (card_fin2_filter_eq_two (P := fun j => 2 ≤ ps r₀ j)).mpr ⟨by have := hprodDone r₀ 0; omega, by have := hprodDone r₀ 1; omega⟩; omega
              · have h7 : ps r₀ jL = 7 := by have := hprodDone r₀ jL; rcases hjL with h | h | h | h <;> omega
                rw [if_pos (by omega)] at hflg
                change (c.mem.cell (flagAddr r₀)).readAs .nat = some actual at hcnt
                rw [hflg] at hcnt; simp at hcnt; subst hcnt; exact hnh rfl
            · -- 5: barWait 1
              simp [barWaitEm] at hev; obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, ctaBar, hinit0, Option.some.injEq] at hcnt; subst hcnt
              have := hsum_ge 5 1 (fun t => by have := hmin r₀ pid₀ t; omega) (fun s hs => by unfold barArrOfStep; split_ifs <;> omega)
              exact hnh (by simpa [Cmp.holds, ctaBar] using this)
            · -- 15: barWait 2
              simp [barWaitEm] at hev; obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, ctaBar, hinit0, Option.some.injEq] at hcnt; subst hcnt
              have := hsum_ge 15 2 (fun t => by have := hmin r₀ pid₀ t; omega) (fun s hs => by unfold barArrOfStep; split_ifs <;> omega)
              exact hnh (by simpa [Cmp.holds, ctaBar] using this)
            · -- 17: waitSigEm -> peer r₀ has both CTAs ≥ 17 ≥ 12 -> symmSigAddr r₀ r₀ = 1!
              simp [waitSigEm] at hev; obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              have hst := inv.r0State (peer r₀); simp only [peer_peer] at hst
              have h17_0 := hmin (peer r₀) 0 (thr0 hT)
              have h17_1 := hmin (peer r₀) 1 (thr0 hT)
              rcases hst with ⟨hlt2, _, _, _⟩ | ⟨_, pL, _, _, hsig⟩
              · have := (card_fin2_filter_eq_two (P := fun pid => 8 ≤ rs (peer r₀) pid (thr0 hT))).mpr ⟨by omega, by omega⟩; omega
              · have h12 : 12 ≤ rs (peer r₀) pL (thr0 hT) := by have := hmin (peer r₀) pL (thr0 hT); omega
                rw [if_pos h12] at hsig
                change (c.mem.cell (symmSigAddr r₀ r₀)).readAs .nat = some actual at hcnt
                rw [hsig] at hcnt; simp at hcnt; subst hcnt; exact hnh rfl
            · -- 21: barWait 3
              simp [barWaitEm] at hev; obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, ctaBar, hinit0, Option.some.injEq] at hcnt; subst hcnt
              have := hsum_ge 21 3 (fun t => by have := hmin r₀ pid₀ t; omega) (fun s hs => by unfold barArrOfStep; split_ifs <;> omega)
              exact hnh (by simpa [Cmp.holds, ctaBar] using this)
            · -- 25: barWait 4
              simp [barWaitEm] at hev; obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, ctaBar, hinit0, Option.some.injEq] at hcnt; subst hcnt
              have := hsum_ge 25 4 (fun t => by have := hmin r₀ pid₀ t; omega) (fun s hs => by unfold barArrOfStep; split_ifs <;> omega)
              exact hnh (by simpa [Cmp.holds, ctaBar] using this)
            · -- 35: barWait 5
              simp [barWaitEm] at hev; obtain ⟨rfl, rfl, rfl, rfl⟩ := hev
              simp only [Machine.count?, ctaBar, hinit0, Option.some.injEq] at hcnt; subst hcnt
              have := hsum_ge 35 5 (fun t => by have := hmin r₀ pid₀ t; omega) (fun s hs => by unfold barArrOfStep; split_ifs <;> omega)
              exact hnh (by simpa [Cmp.holds, ctaBar] using this)

/-- Every reachable finite prefix of `ringPTLaunch` from cleared flags can be extended to
completion (`CanCompleteFromEveryPrefix`, zero trust assumptions). -/
theorem ringPerThread_can_complete {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀) :
    CanCompleteFromEveryPrefix (ringPTLaunch T persist reach w vals) s₀ := by
  intro sched f hrun
  have hinv := ptInv_run (hT := hT) hclr hrun
  have go : ∀ m (c : Config PTPC), (∃ ps rs, PTInvAt T hT persist vals s₀ c ps rs ∧ ptRem ps rs = m) →
      ∃ rest g, Run (ringPTLaunch T persist reach w vals) c rest g ∧ Complete g := by
    intro m
    induction m using Nat.strong_induction_on with
    | _ m ih =>
      intro c ⟨ps, rs, inv, hm⟩
      by_cases hexP : ∃ r j, ps r j ≤ 5
      · obtain ⟨r₀, j₀, h5⟩ := hexP
        have hstep : ∃ next, step (ringPTLaunch T persist reach w vals) c (.agent (prodAgent r₀ j₀)) next := by
          cases hpc : c.pc (prodAgent r₀ j₀) with
          | none =>
            have := inv.prodPC r₀ j₀; rw [hpc] at this
            have := (prodCursorAt_eq_none_iff (inv.psBound r₀ j₀)).mp this.symm; omega
          | some cur =>
            cases cur with
            | ready _ => exact prod_ready_can_step inv hpc
            | waiting _ _ _ => exact prod_wait_can_step inv hpc
        obtain ⟨u, st⟩ := hstep
        obtain ⟨ps', rs', inv'⟩ := ptInv_step ⟨ps, rs, inv⟩ st
        have hlt := step_decreases_ptRem inv inv' st
        obtain ⟨rest, g, hrest, hcomp⟩ := ih (ptRem ps' rs') (by omega) u ⟨ps', rs', inv', rfl⟩
        exact ⟨_ :: rest, g, .cons st hrest, hcomp⟩
      · push Not at hexP
        by_cases hexR : ∃ r pid t, rs r pid t < 37
        · -- Pick a global minimum `(r₀, pid₀, t₀)` of `rs` over `Fin 2 × Fin 2 × Fin T`!
          have hne : (Finset.univ : Finset (Fin 2 × Fin 2 × Fin T)).Nonempty :=
            ⟨(0, 0, thr0 hT), Finset.mem_univ _⟩
          obtain ⟨⟨r₀, pid₀, t₀⟩, _, hmin_all⟩ :=
            Finset.exists_min_image Finset.univ (fun x : Fin 2 × Fin 2 × Fin T => rs x.1 x.2.1 x.2.2) hne
          obtain ⟨r1, p1, t1, hlt1⟩ := hexR
          have hlt0 : rs r₀ pid₀ t₀ < 37 := lt_of_le_of_lt (hmin_all (r1, p1, t1) (Finset.mem_univ _)) hlt1
          have hmin : ∀ r pid t, rs r₀ pid₀ t₀ ≤ rs r pid t := fun r pid t => hmin_all (r, pid, t) (Finset.mem_univ _)
          obtain ⟨u, st⟩ := min_ring_can_step inv hexP hlt0 hmin
          obtain ⟨ps', rs', inv'⟩ := ptInv_step ⟨ps, rs, inv⟩ st
          have hlt := step_decreases_ptRem inv inv' st
          obtain ⟨rest, g, hrest, hcomp⟩ := ih (ptRem ps' rs') (by omega) u ⟨ps', rs', inv', rfl⟩
          exact ⟨_ :: rest, g, .cons st hrest, hcomp⟩
        · push Not at hexR
          refine ⟨[], c, .nil c, ⟨fun a => ?_, fun o ho => by rw [inv.noPending] at ho; cases ho⟩⟩
          cases hw : ptWho? T a with
          | none => exact inv.otherNone a hw
          | some who =>
            have ha := eq_of_ptWho? hw; subst ha
            cases who with
            | prod r j => dsimp only [PTWho.agent]; rw [inv.prodPC]; exact (prodCursorAt_eq_none_iff (inv.psBound r j)).mpr (hexP r j)
            | ring r pid t =>
              dsimp only [PTWho.agent]; rw [inv.ringPC]
              have h37 : rs r pid t = 37 := le_antisymm (inv.rsBound r pid t) (hexR r pid t)
              exact (ringCursorAt_eq_none_iff (inv.rsBound r pid t)).mpr h37
  obtain ⟨ps, rs, inv⟩ := hinv
  exact go (ptRem ps rs) f ⟨ps, rs, inv, rfl⟩

/-- `Completes` for `ringPTLaunch` from cleared flags under A21/A22. -/
theorem ringPerThread_completes {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    Completes (ringPTLaunch T persist reach w vals) s₀ := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    ringPerThread_can_complete (T := T) (hT := hT) (persist := persist) (reach := reach)
      (w := w) (vals := vals) hclr [] _ (.nil _)
  exact ⟨sched, final, hrun, hcomp, ringPerThread_drf (hT := hT) hclr fsrc wsrc sched final hrun⟩

/-! ## 6. Reference Value Postcondition and `ImplementsAll` -/

/-- Ring reduction order `(r + peer r)` for S7 `Reference.output`. -/
def ptRingOrder (T : Nat) : Fin 2 → Fin 2 × Fin T → ReduceOrder (Fin 2) :=
  fun r _ => .add (.input r) (.input (peer r))

/-- Canonical reduction order `(0 + 1)` for S7 `Reference.output`. -/
def ptCanonicalOrder (T : Nat) : Fin 2 → Fin 2 × Fin T → ReduceOrder (Fin 2) :=
  fun _ _ => .add (.input 0) (.input 1)

/-- View `vals` as the S7 `Reference.output` 4D row tensor `(rank, token = (seg, pid), slot, col = t)`. -/
def ptRefRows (T : Nat) (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ) :
    Fin 2 → Fin (2 * 2) → Fin 2 → Fin T → ℝ :=
  fun q tc slot t => vals q (finProdFinEquiv.symm tc).1 slot (finProdFinEquiv.symm tc).2 t

private theorem ptRef_ringOrder_eq {T : Nat} (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ)
    (r pid : Fin 2) (t : Fin T) :
    Reference.output (ptRingOrder T) (ptRefRows T vals) r (pid, t) =
      (vals r r 0 pid t + vals r r 1 pid t) +
      (vals (peer r) r 0 pid t + vals (peer r) r 1 pid t) := by
  simp [Reference.output, reduceScatter, ReduceOrder.eval, ptRingOrder, ptRefRows, Fin.sum_univ_two]

private theorem ptRef_canonicalOrder_eq {T : Nat} (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ)
    (r pid : Fin 2) (t : Fin T) :
    Reference.output (ptCanonicalOrder T) (ptRefRows T vals) r (pid, t) =
      (vals r r 0 pid t + vals r r 1 pid t) +
      (vals (peer r) r 0 pid t + vals (peer r) r 1 pid t) := by
  fin_cases r <;>
    simp [Reference.output, reduceScatter, ReduceOrder.eval, ptCanonicalOrder, ptRefRows,
      Fin.sum_univ_two, peer, add_comm]

/-- Full postcondition for `ringPTLaunch`:
1. Every `(r, pid, t)` output cell matches `Reference.output` in both ring order `(r + peer r)`
   and canonical order `(0 + 1)`.
2. Every producer barrier counter `cntAddr r` is reset to `0`.
3. Every cell outside `IsRingPTCell T` is preserved verbatim from `s₀`. -/
def RingPTPost (T : Nat) (vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ)
    (s₀ : DistState) (final : Config PTPC) : Prop :=
  (∀ r pid (t : Fin T),
    final.mem.cell (outAddr T r pid t) =
      .of .fp16 (some (Reference.output (ptRingOrder T) (ptRefRows T vals) r (pid, t))) ∧
    final.mem.cell (outAddr T r pid t) =
      .of .fp16 (some (Reference.output (ptCanonicalOrder T) (ptRefRows T vals) r (pid, t)))) ∧
  (∀ r : Fin 2, final.mem.cell (cntAddr r) = .of .nat 0) ∧
  (∀ p : Addr, ¬ IsRingPTCell T p → final.mem.cell p = s₀.cell p)

/-- Full `ImplementsAll` theorem for `ringPTLaunch` under A21/A22 (sitting **beside** the
6 unchanged signed D4 rows). -/
theorem ringPerThread_implements_all {T : Nat} {hT : 2 ≤ T} {persist : Bool} {reach : ShmemReach}
    {w : CellWrites} {vals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → Fin T → ℝ} {s₀ : DistState}
    (hclr : ClearedPTFlags s₀)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (ringPTLaunch T persist reach w vals) s₀ (RingPTPost T vals s₀) := by
  refine ⟨ringPerThread_safe (hT := hT) hclr fsrc wsrc, fun sched final hrun hcomp => ?_⟩
  obtain ⟨ps, rs, inv⟩ := ptInv_run (hT := hT) hclr hrun
  refine ⟨fun r pid t => ?_, fun r => ?_, inv.frame⟩
  · have hpc := inv.ringPC r pid t
    rw [hcomp.1 (ringThr r pid t)] at hpc
    have h37 := (ringCursorAt_eq_none_iff (inv.rsBound r pid t)).mp hpc.symm
    have hout := inv.outVal r pid t (by omega)
    rw [ptRef_ringOrder_eq, ptRef_canonicalOrder_eq]
    exact ⟨hout, hout⟩
  · have hall6 : ∀ j, 6 ≤ ps r j := fun j => by
      have hpc := inv.prodPC r j; rw [hcomp.1 (prodAgent r j)] at hpc
      exact (prodCursorAt_eq_none_iff (inv.psBound r j)).mp hpc.symm
    rcases inv.prodState r with ⟨hlt2, _, _, _⟩ | ⟨_, jL, hjL, _, hcnt, _⟩
    · have := (card_fin2_filter_eq_two (P := fun j => 2 ≤ ps r j)).mpr ⟨by have := hall6 0; omega, by have := hall6 1; omega⟩; omega
    · have h7 : ps r jL = 7 := by have := hall6 jL; rcases hjL with h | h | h | h <;> omega
      rw [if_pos h7] at hcnt; exact hcnt

end

#axiomsClean ctaRoundEdge_hb
#axiomsClean ringPerThread_hb
#axiomsClean ringPerThread_drf
#axiomsClean ringPerThread_no_fault
#axiomsClean ringPerThread_safe
#axiomsClean ringPerThread_can_complete
#axiomsClean ringPerThread_completes
#axiomsClean ringPerThread_implements_all

/--
info: Trust assumptions used by ctaRoundEdge_hb:
  none
-/
#guard_msgs in #print_trust_assumptions ctaRoundEdge_hb

/--
info: Trust assumptions used by ringPerThread_hb:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions ringPerThread_hb

/--
info: Trust assumptions used by ringPerThread_drf:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions ringPerThread_drf

/--
info: Trust assumptions used by ringPerThread_no_fault:
  none
-/
#guard_msgs in #print_trust_assumptions ringPerThread_no_fault

/--
info: Trust assumptions used by ringPerThread_safe:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions ringPerThread_safe

/--
info: Trust assumptions used by ringPerThread_can_complete:
  none
-/
#guard_msgs in #print_trust_assumptions ringPerThread_can_complete

/--
info: Trust assumptions used by ringPerThread_completes:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions ringPerThread_completes

/--
info: Trust assumptions used by ringPerThread_implements_all:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in #print_trust_assumptions ringPerThread_implements_all

end VeriTile.Bench.MoeReduceRS.RingPerThread
