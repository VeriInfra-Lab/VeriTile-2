import bench.dist.moe.moe_reduce_ar.Proofs.RepairedStep
import bench.dist.moe.moe_reduce_ar.Proofs.RepairedSound
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D5 (`moe_reduce_ar`) Repaired 8-Actor Distributed Judgment, BF16 Exactness, and Model-Level Two-Call Composition (`#188`)

Proves the complete all-schedules distributed judgment for the hand-built 8-actor
repaired D5 model `repLaunch inp reach w := d5Launch true true inp reach w` (GPU
`acq_rel` producer counter repair + pre-publish single-counter 2-phase
`barrier_on_this_grid` model, modelled after the frontend's lowering and not derived from it,
taking `ClearedD5Flags init` as a precondition that is not proved; see `Contract.ClearedD5Flags`):

1. `d5_drf`: Data-race freedom on every reachable prefix (including plain counter
   reset `D5:401`, producer-to-consumer `grouped_gemm_out`, and cross-PE
   `symm_reduce_buffer`), using zero `CountingEdge`s (only `PO`, `ReadsFrom` +
   `SyncEdge`, and `RoundEdge` on `gridBar r`).
2. `d5_no_fault`: Absence of `Fault` on every reachable prefix.
3. `d5_can_complete_from_every_prefix`: Progress from every reachable prefix.
4. `d5_post`, `d5_implements_all`, `d5_completes`, `d5_moe_reduce_ar`: Full
   distributed judgment over every schedule, every `reach : ShmemReach`, every
   `w : CellWrites`, and arbitrary real post-GEMM inputs `inp`, matching signed
   S7.3 `Reference.output`, restoring `gemm_counter = 0`, and framing untouched cells.
5. `d5_bf16_exact_coordinate`: Explicit software nearest-even BF16 exactness under
   intermediate-sum representability (`w, B1 (a)`). No hardware floating-point claim.
6. `d5_two_call_reuse`: Model-level two-call composition (`call 1 → resetHostFlags → call 2`
   from `Launch.initial`) at an assumed global quiescent point between calls. The inter-call
   orders it assumes (read-before-peer-write on `symm_reduce_buffer`, the peer's poll before
   the host zero at `D5:672`, and that zero visible to the peer's next poll) are not proved,
   and no registered assumption covers them for D5. It makes **no source-level repeated-call
   or cross-rank reuse claim**.

`#print_trust_assumptions` prints `none` on these model theorems because the hand-built
model takes its primitives as given; representing the pinned source rests on registered
assumptions A1 (a)/(b), A3 (b), A8, A9, and A14 (see `Contract.lean` and `REPORT.md`).
-/

namespace VeriTile.Bench.MoeReduceAR.Repaired
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.MoeReduceAR.Contract

/-! ### Happens-before derivations from `D5InvAt` (zero `CountingEdge`s) -/

private theorem hb_po {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {h : History} {p : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB (repLaunch inp reach w) h p i j :=
  .single ⟨x, y, hx, hy, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

@[local simp] private theorem seg_access_simp (a : Agent) (rs ws : Set Addr) (p : Addr) (k : AccessKind) (m : Mode) :
    (Occurrence.segment a rs ws).access p k m ↔
      m = .plain ∧ ((k = .load ∧ p ∈ rs) ∨ (k = .store ∧ p ∈ ws)) := by
  cases k <;> cases m <;> simp [Occurrence.access]

@[local simp] private theorem barArrive_access_simp (r p : Fin 2) (q : Addr) (k : AccessKind) (m : Mode) :
    (Occurrence.issued (cons r p) (consBarArriveEmit r p)).access q k m ↔ False := by
  simp [Occurrence.access, consBarArriveEmit, Event.accesses, gridBar, Bump.accesses]

@[local simp] private theorem barWait_access_simp (r p : Fin 2) (n : Nat) (q : Addr) (k : AccessKind) (m : Mode) :
    (Occurrence.issued (cons r p) (consBarWaitEmit r p n)).access q k m ↔ False := by
  simp [Occurrence.access, consBarWaitEmit, Event.accesses, gridBar]

private theorem prodCnt_extendsRelease {r : Fin 2} {occ : Occurrence}
    {g : Ghost} {i : Nat} (hc : OccClass g i occ)
    (hnotReset : ∀ k', g.pSt r k' = 7 → i ≠ g.iProdReset r) :
    occ.extendsRelease (.word (cntCell r.val)) := by
  cases hc with
  | emptySeg _ _ =>
    intro k m hacc _; simp at hacc
  | prodStore r' k' _ =>
    intro k m hacc _
    simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
      Set.mem_insert_iff, Set.mem_singleton_iff] at hacc
    rcases hacc.2.2 with h | h <;> simp [cntCell, gemmCell] at h
  | prodCnt r' k' _ =>
    intro k m hacc _
    simp only [Occurrence.access, prodCounterEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    rcases hacc with ⟨rfl, _, rfl⟩
    exact ⟨rfl, .gpu, .acqRel, rfl⟩
  | prodPub r' k' _ =>
    intro k m hacc _
    simp only [Occurrence.access, prodPublishEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    simp [cntCell, gemmDoneCell] at hacc
  | prodReset r' k' h7 =>
    intro k m hacc _
    simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
      Set.mem_singleton_iff] at hacc
    have hr : r = r' := by
      have h' := hacc.2.2
      simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at h'
      exact Fin.ext h'.1
    subst hr
    exact False.elim (hnotReset k' h7 rfl)
  | consGemmWait r' p' _ =>
    intro k m hacc _
    simp only [Occurrence.access, consGemmWaitEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    simp [cntCell, gemmDoneCell] at hacc
  | consLocalRed r' p' _ =>
    intro k m hacc hw
    cases k <;> simp [AccessKind.writes, cntCell, reduceCell] at hacc hw
  | consPreArr r' p' _ =>
    intro k m hacc _; simp at hacc
  | consPreWait r' p' _ =>
    intro k m hacc _; simp at hacc
  | consPub r' _ =>
    intro k m hacc _
    simp only [Occurrence.access, consPublishEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    simp [cntCell, topkDoneCell] at hacc
  | consPoll r' peer' _ _ =>
    intro k m hacc _
    simp only [Occurrence.access, consPollEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    simp [cntCell, topkDoneCell] at hacc
  | consPostArr r' p' _ =>
    intro k m hacc _; simp at hacc
  | consPostWait r' p' _ =>
    intro k m hacc _; simp at hacc
  | consAR r' p' _ =>
    intro k m hacc hw
    cases k <;> simp [AccessKind.writes, cntCell, outCell] at hacc hw

private theorem hb_prodCnt_to_lastCnt {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) {r k₁ k₂ : Fin 2} {p : Addr}
    (h1 : 2 ≤ g.pSt r k₁) (h2 : 4 ≤ g.pSt r k₂) (hne : k₁ ≠ k₂) :
    HB (repLaunch inp reach w) s.history p (g.iProdCnt r k₁) (g.iProdCnt r k₂) := by
  have hlt := hinv.ltCntToLastCnt r k₁ k₂ h1 h2 hne
  have ha1 := (hinv.atProdCnt r k₁ h1).2
  have ha2 := (hinv.atProdCnt r k₂ (by omega)).2
  have hrf : ReadsFrom s.history (g.iProdCnt r k₁) (g.iProdCnt r k₂) (.word (cntCell r.val)) := by
    refine ⟨hlt, fun m occ hm1 hm2 hget => ?_, by simp [Counter.IsBarrier]⟩
    refine prodCnt_extendsRelease (hinv.histClass m occ hget) fun k' h7 heq => ?_
    have hk' : k' = k₂ := by
      by_contra hnk
      have hu := hinv.prodUniqueLast r
      rcases fin2_cases k' with rfl | rfl <;> rcases fin2_cases k₂ with rfl | rfl <;>
        simp_all <;> omega
    subst hk'
    have hlt1 := hinv.ltLastCntToPub r k' (by omega)
    have hlt2 := hinv.ltPubToReset r k' h7
    omega
  have hsync : SyncEdge reach p
      (prod r k₁, (prodCounterEmit true r k₁).event)
      (prod r k₂, (prodCounterEmit true r k₂).event) := by
    refine ⟨.word (cntCell r.val), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, prod, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom (l := repLaunch inp reach w) hsync
    (by simp [ha1, Occurrence.event?, prodCounterEmit])
    (by simp [ha2, Occurrence.event?, prodCounterEmit])
    rfl hrf

private theorem hb_prodPub_to_consGemmWait {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) {r k p : Fin 2} {q : Addr}
    (hk : 6 ≤ g.pSt r k) (hp : 2 ≤ g.cSt r p) :
    HB (repLaunch inp reach w) s.history q (g.iProdPub r) (g.iConsGemmWait r p) := by
  have hlt := hinv.ltPubToGemmWait r p hp
  have ha1 := (hinv.atProdPub r k hk).2
  have ha2 := (hinv.atConsGemmWait r p hp).2
  have hrf : ReadsFrom s.history (g.iProdPub r) (g.iConsGemmWait r p) (.word (gemmDoneCell r.val)) := by
    refine ⟨hlt, fun m occ hm1 _ hget => ?_, by simp [Counter.IsBarrier]⟩
    cases hinv.histClass m occ hget with
    | emptySeg _ _ => intro _ _ ha _; simp at ha
    | prodStore _ _ _ =>
      intro _ _ ha _; simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
        Set.mem_insert_iff, Set.mem_singleton_iff] at ha
      rcases ha.2.2 with h | h <;> simp [gemmDoneCell, gemmCell] at h
    | prodCnt _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, prodCounterEmit, Event.accesses, gemmDoneCell, cntCell] at ha
    | prodPub r' k' _ =>
      intro k' m' ha _
      simp only [Occurrence.access, prodPublishEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
      rcases ha with ⟨rfl, _, rfl⟩; exact ⟨rfl, .sys, .release, rfl⟩
    | prodReset _ _ _ =>
      intro _ _ ha _; simp [gemmDoneCell, cntCell] at ha
    | consGemmWait _ _ _ =>
      intro _ _ ha hw; simp [Occurrence.access, consGemmWaitEmit, Event.accesses] at ha
      rcases ha with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hw
    | consLocalRed _ _ _ =>
      intro k' _ ha hw; cases k' <;> simp [AccessKind.writes, gemmDoneCell, reduceCell] at ha hw
    | consPreArr _ _ _ => intro _ _ ha _; simp at ha
    | consPreWait _ _ _ => intro _ _ ha _; simp at ha
    | consPub _ _ =>
      intro _ _ ha _; simp [Occurrence.access, consPublishEmit, Event.accesses, gemmDoneCell, topkDoneCell] at ha
    | consPoll _ _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, consPollEmit, Event.accesses, gemmDoneCell, topkDoneCell] at ha
    | consPostArr _ _ _ => intro _ _ ha _; simp at ha
    | consPostWait _ _ _ => intro _ _ ha _; simp at ha
    | consAR _ _ _ =>
      intro k' _ ha hw; cases k' <;> simp [AccessKind.writes, gemmDoneCell, outCell] at ha hw
  have hsync : SyncEdge reach q
      (prod r k, (prodPublishEmit r k).event)
      (cons r p, (consGemmWaitEmit r p).event) := by
    refine ⟨.word (gemmDoneCell r.val), .atomic .sys .release, .atomic .gpu .acquire, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, prod, cons, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom (l := repLaunch inp reach w) hsync
    (by simp [ha1, Occurrence.event?, prodPublishEmit])
    (by simp [ha2, Occurrence.event?, consGemmWaitEmit])
    rfl hrf

private theorem bump_in_hist_bar {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) (r : Fin 2) (j : Nat) :
    ∀ x ∈ s.history.take j, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?,
      bump.counter = gridBar r →
      ae.1 ∈ [cons r 0, cons r 1] ∧ ae.2 = .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ := by
  intro x hx ae hae bump hbump hctr
  have hmem : x ∈ s.history := List.mem_of_mem_take hx
  obtain ⟨idx, hlt, rfl⟩ := List.getElem_of_mem hmem
  have hget : s.history[idx]? = some s.history[idx] := List.getElem?_eq_getElem hlt
  generalize ho : s.history[idx] = o at hget hae
  cases hinv.histClass idx o hget with
  | emptySeg _ _ | prodStore _ _ _ | prodReset _ _ _ | consLocalRed _ _ _ | consAR _ _ _ =>
    simp [Occurrence.event?] at hae
  | prodCnt _ _ _ | prodPub _ _ _ | consGemmWait _ _ _ | consPreWait _ _ _
  | consPub _ _ | consPoll _ _ _ _ | consPostWait _ _ _ =>
    simp [Occurrence.event?, prodCounterEmit, prodPublishEmit, consGemmWaitEmit, consBarWaitEmit,
      consPublishEmit, consPollEmit] at hae
    subst hae; simp [Event.bump?] at hbump
  | consPreArr r' p' _ =>
    simp [Occurrence.event?, consBarArriveEmit] at hae; subst hae
    simp [Event.bump?] at hbump; subst hbump
    have hr : r' = r := by simp [gridBar] at hctr; exact Fin.ext hctr
    subst hr
    exact ⟨by fin_cases p' <;> simp, rfl⟩
  | consPostArr r' p' _ =>
    simp [Occurrence.event?, consBarArriveEmit] at hae; subst hae
    simp [Event.bump?] at hbump; subst hbump
    have hr : r' = r := by simp [gridBar] at hctr; exact Fin.ext hctr
    subst hr
    exact ⟨by fin_cases p' <;> simp, rfl⟩

private theorem hb_round_pre {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) {r p₁ p₂ : Fin 2} {q : Addr}
    (h6 : 6 ≤ g.cSt r p₂) :
    HB (repLaunch inp reach w) s.history q (g.iConsPreArr r p₁) (g.iConsPreWait r p₂) := by
  have hboth := hinv.consPreWaitNeedsBoth r p₂ h6
  have h4₁ : 4 ≤ g.cSt r p₁ := by rcases fin2_cases p₁ with rfl | rfl <;> [exact hboth.1; exact hboth.2]
  have ha1 := hinv.atConsPreArr r p₁ h4₁
  have ha2 := hinv.atConsPreWait r p₂ h6
  have hlt := hinv.ltPreArrToPreWait r p₁ p₂ h6
  refine .single ⟨_, _, ha1.2.1, ha2.2, hlt, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, cons r p₁, cons r p₂, .atomic .gpu .release, .atomic .gpu .acquire,
    [cons r 0, cons r 1], 1, trivial, by fin_cases r <;> rfl, by fin_cases r <;> decide,
    by fin_cases p₁ <;> simp, by fin_cases p₂ <;> simp, by fin_cases r <;> rfl, by omega, hlt,
    by simp [ha1.2.1, Occurrence.event?, consBarArriveEmit],
    by simp [ha2.2, Occurrence.event?, consBarWaitEmit],
    bump_in_hist_bar hinv r _,
    ⟨ha1.2.2, fun who hwho => ?_⟩, ?_⟩
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
    rcases hwho with rfl | rfl
    · have h0 := hinv.atConsPreArr r 0 hboth.1
      have hlt0 := hinv.ltPreArrToPreWait r 0 p₂ h6
      have hm := barArrivalsIn_mono (h := s.history) (Nat.succ_le_of_lt hlt0) r (cons r 0)
      rw [h0.2.2] at hm; exact hm
    · have h1 := hinv.atConsPreArr r 1 hboth.2
      have hlt1 := hinv.ltPreArrToPreWait r 1 p₂ h6
      have hm := barArrivalsIn_mono (h := s.history) (Nat.succ_le_of_lt hlt1) r (cons r 1)
      rw [h1.2.2] at hm; exact hm
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cons, Agent.rankOf]

private theorem hb_round_post {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) {r p₁ p₂ : Fin 2} {q : Addr}
    (h16 : 16 ≤ g.cSt r p₂) :
    HB (repLaunch inp reach w) s.history q (g.iConsPostArr r p₁) (g.iConsPostWait r p₂) := by
  have hboth := hinv.consPostWaitNeedsBoth r p₂ h16
  have h14₁ : 14 ≤ g.cSt r p₁ := by rcases fin2_cases p₁ with rfl | rfl <;> [exact hboth.1; exact hboth.2]
  have ha1 := hinv.atConsPostArr r p₁ h14₁
  have ha2 := hinv.atConsPostWait r p₂ h16
  have hlt := hinv.ltPostArrToPostWait r p₁ p₂ h16
  refine .single ⟨_, _, ha1.2.1, ha2.2, hlt, Or.inr (Or.inl ?_)⟩
  refine ⟨gridBar r, cons r p₁, cons r p₂, .atomic .gpu .release, .atomic .gpu .acquire,
    [cons r 0, cons r 1], 2, trivial, by fin_cases r <;> rfl, by fin_cases r <;> decide,
    by fin_cases p₁ <;> simp, by fin_cases p₂ <;> simp, by fin_cases r <;> rfl, by omega, hlt,
    by simp [ha1.2.1, Occurrence.event?, consBarArriveEmit],
    by simp [ha2.2, Occurrence.event?, consBarWaitEmit],
    bump_in_hist_bar hinv r _,
    ⟨ha1.2.2, fun who hwho => ?_⟩, ?_⟩
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at hwho
    rcases hwho with rfl | rfl
    · have h0 := hinv.atConsPostArr r 0 hboth.1
      have hlt0 := hinv.ltPostArrToPostWait r 0 p₂ h16
      have hm := barArrivalsIn_mono (h := s.history) (Nat.succ_le_of_lt hlt0) r (cons r 0)
      rw [h0.2.2] at hm; exact hm
    · have h1 := hinv.atConsPostArr r 1 hboth.2
      have hlt1 := hinv.ltPostArrToPostWait r 1 p₂ h16
      have hm := barArrivalsIn_mono (h := s.history) (Nat.succ_le_of_lt hlt1) r (cons r 1)
      rw [h1.2.2] at hm; exact hm
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cons, Agent.rankOf]

private theorem topk_no_write_between {g : Ghost} {s : Config PC}
    (hclass : ∀ i occ, s.history[i]? = some occ → OccClass g i occ)
    (src : Fin 2) {m : Nat} {occ : Occurrence} (hgt : g.iConsPub src < m)
    (hget : s.history[m]? = some occ) :
    occ.extendsRelease (.word (topkDoneCell src.val)) := by
  cases hclass m occ hget with
  | emptySeg _ _ => intro _ _ ha _; simp at ha
  | prodStore _ _ _ =>
    intro _ _ ha _; simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
      Set.mem_insert_iff, Set.mem_singleton_iff] at ha
    rcases ha.2.2 with h | h <;> simp [topkDoneCell, gemmCell] at h
  | prodCnt _ _ _ =>
    intro _ _ ha _; simp [Occurrence.access, prodCounterEmit, Event.accesses, topkDoneCell, cntCell] at ha
  | prodPub _ _ _ =>
    intro _ _ ha _; simp [Occurrence.access, prodPublishEmit, Event.accesses, topkDoneCell, gemmDoneCell] at ha
  | prodReset _ _ _ =>
    intro _ _ ha _; simp [topkDoneCell, cntCell] at ha
  | consGemmWait _ _ _ =>
    intro _ _ ha _; simp [Occurrence.access, consGemmWaitEmit, Event.accesses, topkDoneCell, gemmDoneCell] at ha
  | consLocalRed _ _ _ =>
    intro k _ ha hw; cases k <;> simp [AccessKind.writes, topkDoneCell, reduceCell] at ha hw
  | consPreArr _ _ _ => intro _ _ ha _; simp at ha
  | consPreWait _ _ _ => intro _ _ ha _; simp at ha
  | consPub r' _ =>
    intro _ _ ha _
    simp only [Occurrence.access, consPublishEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ha
    have hr : src = r' := by
      have h2 := ha.2.1; simp [topkDoneCell, Addr.mk.injEq, Space.global.injEq] at h2; exact Fin.ext h2
    subst hr; omega
  | consPoll _ _ _ _ =>
    intro _ _ ha hw; simp [Occurrence.access, consPollEmit, Event.accesses] at ha
    rcases ha with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hw
  | consPostArr _ _ _ => intro _ _ ha _; simp at ha
  | consPostWait _ _ _ => intro _ _ ha _; simp at ha
  | consAR _ _ _ =>
    intro k _ ha hw; cases k <;> simp [AccessKind.writes, topkDoneCell, outCell] at ha hw

private theorem hb_consPub_to_consPoll0 {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) {r : Fin 2} {q : Addr}
    (h10 : 10 ≤ g.cSt r 0) :
    HB (repLaunch inp reach w) s.history q (g.iConsPub 0) (g.iConsPoll0 r) := by
  have hpub := hinv.consPoll0NeedsPub r h10
  have hlt := hinv.ltPubToPoll0 r h10
  have ha1 := (hinv.atConsPub 0 hpub).2
  have ha2 := (hinv.atConsPoll0 r h10).2
  have hrf : ReadsFrom s.history (g.iConsPub 0) (g.iConsPoll0 r) (.word (topkDoneCell 0)) :=
    ⟨hlt, fun m occ hm1 _ hget => topk_no_write_between hinv.histClass 0 hm1 hget,
     by simp [Counter.IsBarrier]⟩
  have hsync : SyncEdge reach q
      (cons 0 0, (consPublishEmit 0).event)
      (cons r 0, (consPollEmit r 0).event) := by
    refine ⟨.word (topkDoneCell 0), .atomic .sys .release, .atomic .sys .acquire, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]
  exact SyncEdge.hb_of_readsFrom (l := repLaunch inp reach w) hsync
    (by simp [ha1, Occurrence.event?, consPublishEmit])
    (by simp [ha2, Occurrence.event?, consPollEmit])
    rfl hrf

private theorem hb_consPub_to_consPoll1 {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) {r : Fin 2} {q : Addr}
    (h12 : 12 ≤ g.cSt r 0) :
    HB (repLaunch inp reach w) s.history q (g.iConsPub 1) (g.iConsPoll1 r) := by
  have hpub := hinv.consPoll1NeedsPub r h12
  have hlt := hinv.ltPubToPoll1 r h12
  have ha1 := (hinv.atConsPub 1 hpub).2
  have ha2 := (hinv.atConsPoll1 r h12).2
  have hrf : ReadsFrom s.history (g.iConsPub 1) (g.iConsPoll1 r) (.word (topkDoneCell 1)) :=
    ⟨hlt, fun m occ hm1 _ hget => topk_no_write_between hinv.histClass 1 hm1 hget,
     by simp [Counter.IsBarrier]⟩
  have hsync : SyncEdge reach q
      (cons 1 0, (consPublishEmit 1).event)
      (cons r 0, (consPollEmit r 1).event) := by
    refine ⟨.word (topkDoneCell 1), .atomic .sys .release, .atomic .sys .acquire, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]
  exact SyncEdge.hb_of_readsFrom (l := repLaunch inp reach w) hsync
    (by simp [ha1, Occurrence.event?, consPublishEmit])
    (by simp [ha2, Occurrence.event?, consPollEmit])
    rfl hrf

/-! ### Composite HB chains for all four plain-accessed cell families -/

private theorem hb_prodCnt_to_prodReset {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) {r k kLast : Fin 2} {q : Addr}
    (hk : 2 ≤ g.pSt r k) (hlast : g.pSt r kLast = 7) :
    HB (repLaunch inp reach w) s.history q (g.iProdCnt r k) (g.iProdReset r) := by
  have h_cnt_pub : HB (repLaunch inp reach w) s.history q (g.iProdCnt r kLast) (g.iProdPub r) :=
    hb_po (hinv.ltLastCntToPub r kLast (by omega))
      (hinv.atProdCnt r kLast (by omega)).2 (hinv.atProdPub r kLast (by omega)).2 rfl rfl
  have h_pub_rst : HB (repLaunch inp reach w) s.history q (g.iProdPub r) (g.iProdReset r) :=
    hb_po (hinv.ltPubToReset r kLast hlast)
      (hinv.atProdPub r kLast (by omega)).2 (hinv.atProdReset r kLast hlast).2 rfl rfl
  by_cases heq : k = kLast
  · subst heq; exact h_cnt_pub.trans h_pub_rst
  · exact (hb_prodCnt_to_lastCnt hinv hk (by omega) heq).trans (h_cnt_pub.trans h_pub_rst)

private theorem hb_prodStore_to_consLocalRed {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) {r k p : Fin 2} {q : Addr}
    (h3 : 3 ≤ g.cSt r p) :
    HB (repLaunch inp reach w) s.history q (g.iProdStore r k) (g.iConsLocalRed r p) := by
  have hpub := hinv.consNeedsGemmPub r p (by omega)
  simp only [rankGemmPublished, Bool.or_eq_true, decide_eq_true_eq] at hpub
  have hlast : ∃ kLast : Fin 2, 6 ≤ g.pSt r kLast := by
    rcases hpub with h0 | h1
    · exact ⟨0, h0⟩
    · exact ⟨1, h1⟩
  obtain ⟨kLast, hkLast⟩ := hlast
  have hboth := hinv.prodLastNeedsBoth r kLast (by omega)
  have hk2 : 2 ≤ g.pSt r k := by rcases fin2_cases k with rfl | rfl <;> [exact hboth.1; exact hboth.2]
  have h1 : HB (repLaunch inp reach w) s.history q (g.iProdStore r k) (g.iProdCnt r k) :=
    hb_po (hinv.ltStoreToCnt r k hk2)
      (hinv.atProdStore r k (by omega)).2 (hinv.atProdCnt r k hk2).2 rfl rfl
  have h2 : HB (repLaunch inp reach w) s.history q (g.iProdCnt r kLast) (g.iProdPub r) :=
    hb_po (hinv.ltLastCntToPub r kLast hkLast)
      (hinv.atProdCnt r kLast (by omega)).2 (hinv.atProdPub r kLast hkLast).2 rfl rfl
  have h3' : HB (repLaunch inp reach w) s.history q (g.iProdPub r) (g.iConsGemmWait r p) :=
    hb_prodPub_to_consGemmWait hinv hkLast (by omega)
  have h4 : HB (repLaunch inp reach w) s.history q (g.iConsGemmWait r p) (g.iConsLocalRed r p) :=
    hb_po (hinv.ltGemmWaitToLocalRed r p h3)
      (hinv.atConsGemmWait r p (by omega)).2 (hinv.atConsLocalRed r p h3).2 rfl rfl
  by_cases heq : k = kLast
  · subst heq; exact h1.trans (h2.trans (h3'.trans h4))
  · exact h1.trans ((hb_prodCnt_to_lastCnt hinv hk2 (by omega) heq).trans (h2.trans (h3'.trans h4)))

/-- Cross-PE and same-PE happens-before from `consLocalRed r p` to `consAR r' p`
for every `r r' p : Fin 2` and every `reach : ShmemReach`, using zero `CountingEdge`s. -/
theorem hb_consLocalRed_to_consAR {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) {r r' p : Fin 2} {q : Addr}
    (h17 : 17 ≤ g.cSt r' p) :
    HB (repLaunch inp reach w) s.history q (g.iConsLocalRed r p) (g.iConsAR r' p) := by
  have hpost := hinv.consPostWaitNeedsBoth r' p (by omega)
  have hpub0 := hinv.consPoll0NeedsPub r' (by omega)
  have hpub1 := hinv.consPoll1NeedsPub r' (by omega)
  have hpubR : 8 ≤ g.cSt r 0 := by rcases fin2_cases r with rfl | rfl <;> [exact hpub0; exact hpub1]
  have hpreR := hinv.consPreWaitNeedsBoth r 0 (by omega)
  have hp4 : 4 ≤ g.cSt r p := by rcases fin2_cases p with rfl | rfl <;> [exact hpreR.1; exact hpreR.2]
  have e1 : HB (repLaunch inp reach w) s.history q (g.iConsLocalRed r p) (g.iConsPreArr r p) :=
    hb_po (hinv.ltLocalRedToPreArr r p hp4)
      (hinv.atConsLocalRed r p (by omega)).2 (hinv.atConsPreArr r p hp4).2.1 rfl rfl
  have e2 : HB (repLaunch inp reach w) s.history q (g.iConsPreArr r p) (g.iConsPreWait r 0) :=
    hb_round_pre hinv (by omega)
  have e3 : HB (repLaunch inp reach w) s.history q (g.iConsPreWait r 0) (g.iConsPub r) :=
    hb_po (hinv.ltPreWaitToPub r hpubR)
      (hinv.atConsPreWait r 0 (by omega)).2 (hinv.atConsPub r hpubR).2 rfl rfl
  have e45 : HB (repLaunch inp reach w) s.history q (g.iConsPub r) (g.iConsPostArr r' 0) := by
    rcases fin2_cases r with rfl | rfl
    · exact (hb_consPub_to_consPoll0 hinv (by omega)).trans
        (hb_po (hinv.ltPoll0ToPostArr0 r' hpost.1)
          (hinv.atConsPoll0 r' (by omega)).2 (hinv.atConsPostArr r' 0 hpost.1).2.1 rfl rfl)
    · exact (hb_consPub_to_consPoll1 hinv (by omega)).trans
        (hb_po (hinv.ltPoll1ToPostArr0 r' hpost.1)
          (hinv.atConsPoll1 r' (by omega)).2 (hinv.atConsPostArr r' 0 hpost.1).2.1 rfl rfl)
  have e6 : HB (repLaunch inp reach w) s.history q (g.iConsPostArr r' 0) (g.iConsPostWait r' p) :=
    hb_round_post hinv (by omega)
  have e7 : HB (repLaunch inp reach w) s.history q (g.iConsPostWait r' p) (g.iConsAR r' p) :=
    hb_po (hinv.ltPostWaitToAR r' p h17)
      (hinv.atConsPostWait r' p (by omega)).2 (hinv.atConsAR r' p h17).2 rfl rfl
  exact e1.trans (e2.trans (e3.trans (e45.trans (e6.trans e7))))

/-! ### `DRF` (Data-race freedom on every reachable prefix) -/

private theorem no_race_of_inv {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) :
    ¬ DataRace (repLaunch inp reach w) s.history := by
  rintro ⟨i, j, x, y, q, kx, ky, mx, my, hij, hxi, hyj, hax, hay, hwr, hnotAt, hnoHB⟩
  have hcx := hinv.histClass i x hxi
  have hcy := hinv.histClass j y hyj
  -- Case split on the cell access `hax : x.access q kx mx`
  cases hcx with
  | emptySeg _ _ =>
    cases kx <;> simp at hax
  | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
    simp at hax
  | prodStore r₁ k₁ h1 =>
    -- x writes gemmCell r₁ k₁ 0 or 1
    cases kx <;> simp at hax
    rcases hax with ⟨rfl, hq⟩
    -- Which OccClass can access gemmCell r₁ k₁ p? Only prodStore r₁ k₁ or consLocalRed r₁ p!
    cases hcy with
    | emptySeg _ _ => cases ky <;> simp at hay
    | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
      simp at hay
    | prodStore r₂ k₂ _ =>
      cases ky <;> simp at hay
      rcases hay with ⟨rfl, hq2⟩
      have heq : r₁ = r₂ ∧ k₁ = k₂ := by
        rcases hq with rfl | rfl <;> rcases hq2 with h | h <;>
          (simp [gemmCell, Addr.mk.injEq, Space.global.injEq] at h; exact ⟨Fin.ext h.1, Fin.ext (by omega)⟩)
      rcases heq with ⟨rfl, rfl⟩; omega
    | prodCnt _ _ _ | prodPub _ _ _ | prodReset _ _ _ | consGemmWait _ _ _
    | consPub _ _ | consPoll _ _ _ _ | consAR _ _ _ =>
      rcases hq with rfl | rfl <;>
        (cases ky <;> cases my <;> simp [Occurrence.access, prodCounterEmit, prodPublishEmit, consGemmWaitEmit,
          consPublishEmit, consPollEmit, Event.accesses, gemmCell, cntCell, gemmDoneCell,
          reduceCell, topkDoneCell, outCell] at hay)
    | consLocalRed r₂ p₂ h3 =>
      cases ky <;> simp at hay
      · rcases hay with ⟨rfl, hq2⟩
        have hr : r₁ = r₂ := by
          rcases hq with rfl | rfl <;> rcases hq2 with h | h <;>
            (simp [gemmCell, Addr.mk.injEq, Space.global.injEq] at h; exact Fin.ext h.1)
        subst hr
        exact hnoHB (hb_prodStore_to_consLocalRed hinv h3)
      · rcases hq with rfl | rfl <;> simp [gemmCell, reduceCell] at hay
  | prodCnt r₁ k₁ h2 =>
    simp only [Occurrence.access, prodCounterEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hax
    rcases hax with ⟨rfl, rfl, rfl⟩
    cases hcy with
    | emptySeg _ _ => cases ky <;> simp at hay
    | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
      simp at hay
    | prodCnt r₂ k₂ _ =>
      simp only [Occurrence.access, prodCounterEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨rfl, hceq, rfl⟩
      have hr : r₁ = r₂ := by simp [cntCell, Addr.mk.injEq, Space.global.injEq] at hceq; exact Fin.ext hceq
      subst hr
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, prodCounterEmit, prod, Agent.rankOf])
    | prodReset r₂ k₂ h7 =>
      cases ky <;> simp at hay
      rcases hay with ⟨rfl, hceq⟩
      have hr : r₁ = r₂ := by simp [cntCell, Addr.mk.injEq, Space.global.injEq] at hceq; exact Fin.ext hceq
      subst hr
      exact hnoHB (hb_prodCnt_to_prodReset hinv h2 h7)
    | prodStore _ _ _ | prodPub _ _ _ | consGemmWait _ _ _ | consLocalRed _ _ _
    | consPub _ _ | consPoll _ _ _ _ | consAR _ _ _ =>
      cases ky <;> cases my <;> simp [Occurrence.access, prodPublishEmit, consGemmWaitEmit, consPublishEmit,
        consPollEmit, Event.accesses, cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell] at hay
  | prodPub r₁ k₁ _ =>
    simp only [Occurrence.access, prodPublishEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hax
    rcases hax with ⟨rfl, rfl, rfl⟩
    cases hcy with
    | emptySeg _ _ => cases ky <;> simp at hay
    | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
      simp at hay
    | prodPub r₂ k₂ _ =>
      simp only [Occurrence.access, prodPublishEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      have hr : r₁ = r₂ := by simp [gemmDoneCell, Addr.mk.injEq, Space.global.injEq] at hay; exact Fin.ext hay.2.1
      subst hr; omega
    | consGemmWait r₂ p₂ _ =>
      simp only [Occurrence.access, consGemmWaitEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨rfl, hdeq, rfl⟩
      have hr : r₁ = r₂ := by simp [gemmDoneCell, Addr.mk.injEq, Space.global.injEq] at hdeq; exact Fin.ext hdeq
      subst hr
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, prodPublishEmit, consGemmWaitEmit, prod, cons, Agent.rankOf])
    | prodStore _ _ _ | prodCnt _ _ _ | prodReset _ _ _ | consLocalRed _ _ _
    | consPub _ _ | consPoll _ _ _ _ | consAR _ _ _ =>
      cases ky <;> cases my <;> simp [Occurrence.access, prodCounterEmit, consPublishEmit, consPollEmit,
        Event.accesses, gemmDoneCell, gemmCell, cntCell, reduceCell, topkDoneCell, outCell] at hay
  | prodReset r₁ k₁ h7 =>
    cases kx <;> simp at hax
    rcases hax with ⟨rfl, rfl⟩
    cases hcy with
    | emptySeg _ _ => cases ky <;> simp at hay
    | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
      simp at hay
    | prodCnt r₂ k₂ h2 =>
      simp only [Occurrence.access, prodCounterEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨rfl, hceq, rfl⟩
      have hr : r₁ = r₂ := by simp [cntCell, Addr.mk.injEq, Space.global.injEq] at hceq; exact Fin.ext hceq
      subst hr
      have hlt := (hb_prodCnt_to_prodReset hinv (q := cntCell r₁.val) h2 h7).lt
      omega
    | prodReset r₂ _ _ =>
      cases ky <;> simp at hay
      have hr : r₁ = r₂ := by simp [cntCell, Addr.mk.injEq, Space.global.injEq] at hay; exact Fin.ext hay.2
      subst hr; omega
    | prodStore _ _ _ | prodPub _ _ _ | consGemmWait _ _ _ | consLocalRed _ _ _
    | consPub _ _ | consPoll _ _ _ _ | consAR _ _ _ =>
      cases ky <;> cases my <;> simp [Occurrence.access, prodPublishEmit, consGemmWaitEmit, consPublishEmit,
        consPollEmit, Event.accesses, cntCell, gemmCell, gemmDoneCell, reduceCell, topkDoneCell, outCell] at hay
  | consGemmWait r₁ p₁ _ =>
    simp only [Occurrence.access, consGemmWaitEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hax
    rcases hax with ⟨rfl, rfl, rfl⟩
    cases hcy with
    | emptySeg _ _ => cases ky <;> simp at hay
    | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
      simp at hay
    | prodPub r₂ k₂ _ =>
      simp only [Occurrence.access, prodPublishEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨rfl, hdeq, rfl⟩
      have hr : r₁ = r₂ := by simp [gemmDoneCell, Addr.mk.injEq, Space.global.injEq] at hdeq; exact Fin.ext hdeq
      subst hr
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers, Occurrence.owner, prodPublishEmit, consGemmWaitEmit, prod, cons, Agent.rankOf])
    | consGemmWait _ _ _ =>
      simp only [Occurrence.access, consGemmWaitEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨rfl, _, rfl⟩
      simp [AccessKind.writes] at hwr
    | prodStore _ _ _ | prodCnt _ _ _ | prodReset _ _ _ | consLocalRed _ _ _
    | consPub _ _ | consPoll _ _ _ _ | consAR _ _ _ =>
      cases ky <;> cases my <;> simp [Occurrence.access, prodCounterEmit, consPublishEmit, consPollEmit,
        Event.accesses, gemmDoneCell, gemmCell, cntCell, reduceCell, topkDoneCell, outCell] at hay
  | consLocalRed r₁ p₁ h3 =>
    cases kx <;> simp at hax
    · -- Read of gemmCell r₁ 0/1 p₁
      rcases hax with ⟨rfl, hq⟩
      cases hcy with
      | emptySeg _ _ => cases ky <;> simp at hay
      | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
        simp at hay
      | prodStore r₂ k₂ _ =>
        cases ky <;> simp at hay
        rcases hay with ⟨rfl, hq2⟩
        have hr : r₁ = r₂ := by
          rcases hq with rfl | rfl <;> rcases hq2 with h | h <;>
            (simp [gemmCell, Addr.mk.injEq, Space.global.injEq] at h; exact Fin.ext h.1)
        subst hr
        have hlt := (hb_prodStore_to_consLocalRed hinv (k := k₂) (q := q) h3).lt
        omega
      | consLocalRed _ _ _ =>
        cases ky <;> simp [AccessKind.writes] at hay hwr
        rcases hq with rfl | rfl <;> simp [gemmCell, reduceCell] at hay
      | prodCnt _ _ _ | prodPub _ _ _ | prodReset _ _ _ | consGemmWait _ _ _
      | consPub _ _ | consPoll _ _ _ _ | consAR _ _ _ =>
        rcases hq with rfl | rfl <;>
          (cases ky <;> cases my <;> simp [Occurrence.access, prodCounterEmit, prodPublishEmit, consGemmWaitEmit,
            consPublishEmit, consPollEmit, Event.accesses, gemmCell, cntCell, gemmDoneCell,
            reduceCell, topkDoneCell, outCell] at hay)
    · -- Write of reduceCell r₁ p₁
      rcases hax with ⟨rfl, rfl⟩
      cases hcy with
      | emptySeg _ _ => cases ky <;> simp at hay
      | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
        simp at hay
      | consLocalRed r₂ p₂ _ =>
        cases ky <;> simp at hay
        · rcases hay with ⟨_, h | h⟩ <;> simp [reduceCell, gemmCell] at h
        · rcases hay with ⟨_, heq⟩
          rcases reduceCell_inj heq with ⟨rfl, rfl⟩; omega
      | consAR r₂ p₂ h17 =>
        cases ky <;> simp at hay
        · rcases hay with ⟨rfl, hq2⟩
          have hp : p₁ = p₂ := by
            rcases hq2 with h | h <;>
              (simp [reduceCell, Addr.mk.injEq] at h; exact Fin.ext h.2)
          subst hp
          exact hnoHB (hb_consLocalRed_to_consAR hinv h17)
        · simp [reduceCell, outCell] at hay
      | prodStore _ _ _ | prodCnt _ _ _ | prodPub _ _ _ | prodReset _ _ _
      | consGemmWait _ _ _ | consPub _ _ | consPoll _ _ _ _ =>
        cases ky <;> cases my <;> simp [Occurrence.access, prodCounterEmit, prodPublishEmit, consGemmWaitEmit,
          consPublishEmit, consPollEmit, Event.accesses, reduceCell, gemmCell, cntCell,
          gemmDoneCell, topkDoneCell] at hay
  | consPub r₁ _ =>
    simp only [Occurrence.access, consPublishEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hax
    rcases hax with ⟨rfl, rfl, rfl⟩
    cases hcy with
    | emptySeg _ _ => cases ky <;> simp at hay
    | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
      simp at hay
    | consPub r₂ _ =>
      simp only [Occurrence.access, consPublishEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      have hr : r₁ = r₂ := by simp [topkDoneCell, Addr.mk.injEq, Space.global.injEq] at hay; exact Fin.ext hay.2.1
      subst hr; omega
    | consPoll _ _ _ _ =>
      simp only [Occurrence.access, consPollEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨rfl, _, rfl⟩
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers])
    | prodStore _ _ _ | prodCnt _ _ _ | prodPub _ _ _ | prodReset _ _ _
    | consGemmWait _ _ _ | consLocalRed _ _ _ | consAR _ _ _ =>
      cases ky <;> cases my <;> simp [Occurrence.access, prodCounterEmit, prodPublishEmit, consGemmWaitEmit,
        Event.accesses, topkDoneCell, gemmCell, cntCell, gemmDoneCell, reduceCell, outCell] at hay
  | consPoll r₁ peer₁ _ _ =>
    simp only [Occurrence.access, consPollEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hax
    rcases hax with ⟨rfl, rfl, rfl⟩
    cases hcy with
    | emptySeg _ _ => cases ky <;> simp at hay
    | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
      simp at hay
    | consPub _ _ =>
      simp only [Occurrence.access, consPublishEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨rfl, _, rfl⟩
      exact hnotAt (by simp [Mode.AtomicFor, Scope.covers])
    | consPoll _ _ _ _ =>
      simp only [Occurrence.access, consPollEmit, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hay
      rcases hay with ⟨rfl, _, rfl⟩; simp [AccessKind.writes] at hwr
    | prodStore _ _ _ | prodCnt _ _ _ | prodPub _ _ _ | prodReset _ _ _
    | consGemmWait _ _ _ | consLocalRed _ _ _ | consAR _ _ _ =>
      cases ky <;> cases my <;> simp [Occurrence.access, prodCounterEmit, prodPublishEmit, consGemmWaitEmit,
        Event.accesses, topkDoneCell, gemmCell, cntCell, gemmDoneCell, reduceCell, outCell] at hay
  | consAR r₁ p₁ h17 =>
    cases kx <;> simp at hax
    · -- Read of reduceCell 0/1 p₁
      rcases hax with ⟨rfl, hq⟩
      cases hcy with
      | emptySeg _ _ => cases ky <;> simp at hay
      | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
        simp at hay
      | consLocalRed r₂ p₂ _ =>
        cases ky <;> simp at hay
        · simp [AccessKind.writes] at hwr
        · rcases hay with ⟨_, hq2⟩
          have hp : p₁ = p₂ := by
            rcases hq with rfl | rfl <;>
              (simp [reduceCell, Addr.mk.injEq] at hq2; exact Fin.ext hq2.2)
          subst hp
          have hlt := (hb_consLocalRed_to_consAR hinv (r := r₂) (q := q) h17).lt
          omega
      | consAR _ _ _ =>
        cases ky <;> simp [AccessKind.writes] at hay hwr
        rcases hq with rfl | rfl <;> simp [reduceCell, outCell] at hay
      | prodStore _ _ _ | prodCnt _ _ _ | prodPub _ _ _ | prodReset _ _ _
      | consGemmWait _ _ _ | consPub _ _ | consPoll _ _ _ _ =>
        rcases hq with rfl | rfl <;>
          (cases ky <;> cases my <;> simp [Occurrence.access, prodCounterEmit, prodPublishEmit, consGemmWaitEmit,
            consPublishEmit, consPollEmit, Event.accesses, reduceCell, gemmCell, cntCell,
            gemmDoneCell, topkDoneCell] at hay)
    · -- Write of outCell r₁ p₁
      rcases hax with ⟨rfl, rfl⟩
      cases hcy with
      | emptySeg _ _ => cases ky <;> simp at hay
      | consPreArr _ _ _ | consPreWait _ _ _ | consPostArr _ _ _ | consPostWait _ _ _ =>
        simp at hay
      | consAR r₂ p₂ _ =>
        cases ky <;> simp at hay
        · rcases hay with ⟨_, h | h⟩ <;> simp [outCell, reduceCell] at h
        · rcases hay with ⟨_, heq⟩
          rcases outCell_inj heq with ⟨rfl, rfl⟩; omega
      | prodStore _ _ _ | prodCnt _ _ _ | prodPub _ _ _ | prodReset _ _ _
      | consGemmWait _ _ _ | consLocalRed _ _ _ | consPub _ _ | consPoll _ _ _ _ =>
        cases ky <;> cases my <;> simp [Occurrence.access, prodCounterEmit, prodPublishEmit, consGemmWaitEmit,
          consPublishEmit, consPollEmit, Event.accesses, outCell, gemmCell, cntCell,
          gemmDoneCell, reduceCell, topkDoneCell] at hay

theorem d5_drf (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hinit : ClearedD5Flags init) :
    DRF (repLaunch inp reach w) init := by
  intro sched final hrun
  obtain ⟨g, hg⟩ := d5Inv_run (d5Inv_init inp reach w hinit) hrun
  exact no_race_of_inv hg

/-! ### `¬ Fault` and progress (`CanCompleteFromEveryPrefix`) -/

private theorem not_inFlight_of_inv {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) (q : Addr) :
    ¬ InFlight s.trace q := by
  rintro ⟨t, hpos, _⟩
  have hzero : s.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    simp only [Machine.trace, List.mem_filterMap] at hx
    obtain ⟨occ, hmem, hev⟩ := hx
    obtain ⟨i, hlt, rfl⟩ := List.getElem_of_mem hmem
    have hget : s.history[i]? = some s.history[i] := List.getElem?_eq_getElem hlt
    generalize ho : s.history[i] = o at hget hev
    cases hinv.histClass i o hget <;>
      simp [Occurrence.event?, prodCounterEmit, prodPublishEmit, consGemmWaitEmit,
        consBarArriveEmit, consBarWaitEmit, consPublishEmit, consPollEmit] at hev <;>
      (subst hev; simp)
  unfold Transfer.pending at hpos
  simp [hzero] at hpos

private theorem not_pendingFence_of_nil {s : Machine} (hpen : s.pending = []) (x : Emission) :
    ¬ PendingFence s x := by
  rintro (⟨_, hmem, _⟩ | ⟨_, _, hmem, _⟩) <;> simp [hpen] at hmem

private theorem actor_within_self' (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]

private theorem accessible_global_local (r : Fin 2) (pid : List Nat) (reg : RegionName) (off : Nat) :
    AccessibleAt isSymm (.cta ⟨r.val, pid⟩) ⟨.global r.val, reg, off⟩ := by
  simp [AccessibleAt, Accessible, Agent.rankOf]

private theorem accessible_symm (a : Agent) (r : Nat) (reg : RegionName) (off : Nat)
    (hs : isSymm reg = true) :
    AccessibleAt isSymm a ⟨.global r, reg, off⟩ := by
  simp [AccessibleAt, Accessible, hs]

private theorem prod_can_step {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) (r k : Fin 2)
    (hne3 : g.pSt r k ≠ 3) (hne7 : g.pSt r k ≠ 7) :
    ∃ next, step (repLaunch inp reach w) s (.agent (prod r k)) next := by
  have hpat := hinv.prodAt r k
  generalize hst : g.pSt r k = st at hpat hne3 hne7
  match st with
  | 0 =>
    simp only [ProdAt] at hpat
    refine ⟨_, step.segment hpat rfl (by rw [program_prod]; rfl) ?_ (by rw [program_prod]; rfl)⟩
    intro p hp
    rw [program_prod] at hp; simp only [prodProg, prodStoreSeg, Set.empty_union,
      Set.mem_insert_iff, Set.mem_singleton_iff] at hp
    refine ⟨?_, not_inFlight_of_inv hinv p⟩
    rcases hp with rfl | rfl <;> exact accessible_global_local r [k.val] _ _
  | 1 =>
    simp only [ProdAt] at hpat
    refine ⟨_, step.fire hpat (fun x hx => by simp at hx; subst hx; exact actor_within_self' _)
      (FireGroup.cons ?_ ?_ (not_pendingFence_of_nil hinv.pendingNil _) (Fire.update _ _ _ _) (FireGroup.nil _))⟩
    · intro _ p _ hp
      simp [prodCounterEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
      exact accessible_global_local r [k.val] _ _
    · intro _ p _ _; exact not_inFlight_of_inv hinv p
  | 2 =>
    simp only [ProdAt] at hpat
    refine ⟨_, step.segment hpat rfl (by rw [program_prod]; rfl) ?_ (by rw [program_prod]; rfl)⟩
    intro p hp; rw [program_prod] at hp; simp [prodProg, emptySeg] at hp
  | 4 =>
    simp only [ProdAt] at hpat
    refine ⟨_, step.segment hpat rfl (by rw [program_prod]; rfl) ?_ (by rw [program_prod]; rfl)⟩
    intro p hp; rw [program_prod] at hp; simp [prodProg, emptySeg] at hp
  | 5 =>
    simp only [ProdAt] at hpat
    refine ⟨_, step.fire hpat (fun x hx => by simp at hx; subst hx; exact actor_within_self' _)
      (FireGroup.cons ?_ ?_ (not_pendingFence_of_nil hinv.pendingNil _) (Fire.update _ _ _ _) (FireGroup.nil _))⟩
    · intro _ p _ hp
      simp [prodPublishEmit, Event.accesses] at hp; rcases hp with ⟨_, rfl, _⟩
      exact accessible_global_local r [k.val] _ _
    · intro _ p _ _; exact not_inFlight_of_inv hinv p
  | 6 =>
    simp only [ProdAt] at hpat
    refine ⟨_, step.segment hpat rfl (by rw [program_prod]; rfl) ?_ (by rw [program_prod]; rfl)⟩
    intro p hp
    rw [program_prod] at hp; simp only [prodProg, prodResetSeg, Set.empty_union,
      Set.mem_singleton_iff] at hp
    subst hp; exact ⟨accessible_global_local r [k.val] _ _, not_inFlight_of_inv hinv _⟩
  | 3 => exact False.elim (hne3 rfl)
  | 7 => exact False.elim (hne7 rfl)
  | _ + 8 => simp [ProdAt] at hpat

private theorem cons_step_or_blocked {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) (r p : Fin 2)
    {cur : Cursor PC} (hcur : s.pc (cons r p) = some cur) :
    (∃ next, step (repLaunch inp reach w) s (.agent (cons r p)) next) ∨
    (∃ h t k, cur = .waiting h t k ∧ (∀ x ∈ h :: t, x.actor.within (cons r p)) ∧
      BlockedGroup (repLaunch inp reach w) (cons r p) s.toMachine (h :: t)) := by
  have hcat := hinv.consAt r p
  generalize hst : g.cSt r p = st at hcat
  match st with
  | 0 | 4 | 6 | 8 | 10 | 12 | 14 =>
    have hpc : ∃ pc, cur = .ready pc ∧ ((repLaunch inp reach w).program (cons r p)).segment pc = emptySeg (cons r p) := by
      rw [program_cons]
      first
      | (simp [ConsAt] at hcat; rw [hcat] at hcur; cases Option.some.inj hcur; exact ⟨_, rfl, rfl⟩)
      | (simp [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩; rw [hcat] at hcur; cases Option.some.inj hcur; exact ⟨_, rfl, rfl⟩)
    obtain ⟨pc, rfl, hseg⟩ := hpc
    refine Or.inl ⟨_, step.segment hcur rfl (by rw [hseg]; rfl) ?_ (by rw [hseg]; rfl)⟩
    intro q hq; rw [hseg] at hq; simp [emptySeg] at hq
  | 2 =>
    simp only [ConsAt] at hcat; rw [hcat] at hcur; cases Option.some.inj hcur
    refine Or.inl ⟨_, step.segment hcat rfl (by rw [program_cons]; rfl) ?_ (by rw [program_cons]; rfl)⟩
    intro q hq; rw [program_cons] at hq
    simp only [consProg, consLocalReduceSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
    refine ⟨?_, not_inFlight_of_inv hinv q⟩
    rcases hq with (rfl | rfl) | rfl <;> exact accessible_global_local r [2 + p.val] _ _
  | 16 =>
    simp only [ConsAt] at hcat; rw [hcat] at hcur; cases Option.some.inj hcur
    refine Or.inl ⟨_, step.segment hcat rfl (by rw [program_cons]; rfl) ?_ (by rw [program_cons]; rfl)⟩
    intro q hq; rw [program_cons] at hq
    simp only [consProg, consAllReduceSeg, Set.mem_union, Set.mem_insert_iff, Set.mem_singleton_iff] at hq
    refine ⟨?_, not_inFlight_of_inv hinv q⟩
    rcases hq with (rfl | rfl) | rfl
    · exact accessible_symm _ _ _ _ rfl
    · exact accessible_symm _ _ _ _ rfl
    · exact accessible_symm _ _ _ _ rfl
  | 1 =>
    simp only [ConsAt] at hcat; rw [hcat] at hcur; cases Option.some.inj hcur
    have hacc : (consGemmWaitEmit r p).event.AccessibleBy (repLaunch inp reach w).symm (cons r p) := by
      intro _ q _ hq; simp [consGemmWaitEmit, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      exact accessible_global_local r [2 + p.val] _ _
    have hgd := hinv.gemmDoneVal r
    cases hpb : rankGemmPublished g.pSt r with
    | true =>
      rw [hpb] at hgd
      refine Or.inl ⟨_, step.fire hcat (fun x hx => by simp at hx; subst hx; exact actor_within_self' _)
        (FireGroup.cons hacc (fun _ q _ _ => not_inFlight_of_inv hinv q)
          (not_pendingFence_of_nil hinv.pendingNil _)
          (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, hgd]) rfl) (FireGroup.nil _))⟩
    | false =>
      rw [hpb] at hgd
      refine Or.inr ⟨_, _, _, rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self' _,
        [], _, [], s.toMachine, [], rfl, FireGroup.nil _,
        hacc, fun _ q _ _ => not_inFlight_of_inv hinv q,
        Or.inr ⟨_, _, _, _, 0, rfl, rfl, by simp [Machine.count?, hgd], by simp [Cmp.holds]⟩⟩
  | 3 | 13 =>
    have hcat' : s.pc (cons r p) = some (.waiting (consBarArriveEmit r p) [] _) := hcat
    rw [hcat'] at hcur; cases Option.some.inj hcur
    refine Or.inl ⟨_, step.fire hcat' (fun x hx => by simp at hx; subst hx; exact actor_within_self' _)
      (FireGroup.cons (by intro _ _ _ hq; simp [consBarArriveEmit, Event.accesses, gridBar, Bump.accesses] at hq)
        (fun _ q _ _ => not_inFlight_of_inv hinv q)
        (not_pendingFence_of_nil hinv.pendingNil _)
        (Fire.bump _ _ (consBarArrivals g.cSt r 0 + consBarArrivals g.cSt r 1)
          (fun _ => by change some (Counter.value _ s.trace (gridBar r)) = _; rw [hinv.barVal r]))
        (FireGroup.nil _))⟩
  | 5 =>
    simp only [ConsAt] at hcat; rw [hcat] at hcur; cases Option.some.inj hcur
    have hacc : (consBarWaitEmit r p 2).event.AccessibleBy (repLaunch inp reach w).symm (cons r p) := by
      intro _ _ _ hq; simp [consBarWaitEmit, Event.accesses, gridBar] at hq
    have hbv := hinv.barVal r
    by_cases hge : 2 ≤ consBarArrivals g.cSt r 0 + consBarArrivals g.cSt r 1
    · refine Or.inl ⟨_, step.fire hcat (fun x hx => by simp at hx; subst hx; exact actor_within_self' _)
        (FireGroup.cons hacc (fun _ q _ _ => not_inFlight_of_inv hinv q)
          (not_pendingFence_of_nil hinv.pendingNil _)
          (Fire.wait _ _ _ _ _ (consBarArrivals g.cSt r 0 + consBarArrivals g.cSt r 1)
            (by change some (Counter.value _ s.trace (gridBar r)) = _; rw [hbv]) hge)
          (FireGroup.nil _))⟩
    · refine Or.inr ⟨_, _, _, rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self' _,
        [], _, [], s.toMachine, [], rfl, FireGroup.nil _,
        hacc, fun _ q _ _ => not_inFlight_of_inv hinv q,
        Or.inr ⟨_, _, _, _, _, rfl, rfl, by change some (Counter.value _ s.trace (gridBar r)) = _; rw [hbv], hge⟩⟩
  | 7 =>
    simp only [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩
    rw [hcat] at hcur; cases Option.some.inj hcur
    refine Or.inl ⟨_, step.fire hcat (fun x hx => by simp at hx; subst hx; exact actor_within_self' _)
      (FireGroup.cons (by intro _ q _ hq; simp [consPublishEmit, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact accessible_symm _ _ _ _ rfl)
        (fun _ q _ _ => not_inFlight_of_inv hinv q)
        (not_pendingFence_of_nil hinv.pendingNil _)
        (Fire.store _ _ _ _) (FireGroup.nil _))⟩
  | 9 =>
    simp only [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩
    rw [hcat] at hcur; cases Option.some.inj hcur
    have hacc : (consPollEmit r 0).event.AccessibleBy (repLaunch inp reach w).symm (cons r 0) := by
      intro _ q _ hq; simp [consPollEmit, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      exact accessible_symm _ _ _ _ rfl
    have htk := hinv.topkDoneVal 0
    simp only [Fin.val_zero] at htk
    by_cases h8 : 8 ≤ g.cSt 0 0
    · simp only [h8, ↓reduceIte] at htk
      refine Or.inl ⟨_, step.fire hcat (fun x hx => by simp at hx; subst hx; exact actor_within_self' _)
        (FireGroup.cons hacc (fun _ q _ _ => not_inFlight_of_inv hinv q)
          (not_pendingFence_of_nil hinv.pendingNil _)
          (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, htk]) rfl) (FireGroup.nil _))⟩
    · simp only [h8, ↓reduceIte] at htk
      refine Or.inr ⟨_, _, _, rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self' _,
        [], _, [], s.toMachine, [], rfl, FireGroup.nil _,
        hacc, fun _ q _ _ => not_inFlight_of_inv hinv q,
        Or.inr ⟨_, _, _, _, 0, rfl, rfl, by simp [Machine.count?, htk], by simp [Cmp.holds]⟩⟩
  | 11 =>
    simp only [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩
    rw [hcat] at hcur; cases Option.some.inj hcur
    have hacc : (consPollEmit r 1).event.AccessibleBy (repLaunch inp reach w).symm (cons r 0) := by
      intro _ q _ hq; simp [consPollEmit, Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩
      exact accessible_symm _ _ _ _ rfl
    have htk := hinv.topkDoneVal 1
    simp only [Fin.val_one] at htk
    by_cases h8 : 8 ≤ g.cSt 1 0
    · simp only [h8, ↓reduceIte] at htk
      refine Or.inl ⟨_, step.fire hcat (fun x hx => by simp at hx; subst hx; exact actor_within_self' _)
        (FireGroup.cons hacc (fun _ q _ _ => not_inFlight_of_inv hinv q)
          (not_pendingFence_of_nil hinv.pendingNil _)
          (Fire.wait _ _ _ _ _ 1 (by simp [Machine.count?, htk]) rfl) (FireGroup.nil _))⟩
    · simp only [h8, ↓reduceIte] at htk
      refine Or.inr ⟨_, _, _, rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self' _,
        [], _, [], s.toMachine, [], rfl, FireGroup.nil _,
        hacc, fun _ q _ _ => not_inFlight_of_inv hinv q,
        Or.inr ⟨_, _, _, _, 0, rfl, rfl, by simp [Machine.count?, htk], by simp [Cmp.holds]⟩⟩
  | 15 =>
    simp only [ConsAt] at hcat; rw [hcat] at hcur; cases Option.some.inj hcur
    have hacc : (consBarWaitEmit r p 4).event.AccessibleBy (repLaunch inp reach w).symm (cons r p) := by
      intro _ _ _ hq; simp [consBarWaitEmit, Event.accesses, gridBar] at hq
    have hbv := hinv.barVal r
    by_cases hge : 4 ≤ consBarArrivals g.cSt r 0 + consBarArrivals g.cSt r 1
    · refine Or.inl ⟨_, step.fire hcat (fun x hx => by simp at hx; subst hx; exact actor_within_self' _)
        (FireGroup.cons hacc (fun _ q _ _ => not_inFlight_of_inv hinv q)
          (not_pendingFence_of_nil hinv.pendingNil _)
          (Fire.wait _ _ _ _ _ (consBarArrivals g.cSt r 0 + consBarArrivals g.cSt r 1)
            (by change some (Counter.value _ s.trace (gridBar r)) = _; rw [hbv]) hge)
          (FireGroup.nil _))⟩
    · refine Or.inr ⟨_, _, _, rfl, fun x hx => by simp at hx; subst hx; exact actor_within_self' _,
        [], _, [], s.toMachine, [], rfl, FireGroup.nil _,
        hacc, fun _ q _ _ => not_inFlight_of_inv hinv q,
        Or.inr ⟨_, _, _, _, _, rfl, rfl, by change some (Counter.value _ s.trace (gridBar r)) = _; rw [hbv], hge⟩⟩
  | 17 => simp [ConsAt] at hcat; rw [hcat] at hcur; cases hcur
  | _ + 18 => simp [ConsAt] at hcat

theorem d5_no_fault (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hinit : ClearedD5Flags init) :
    ∀ sched final, Run (repLaunch inp reach w) ((repLaunch inp reach w).initial init) sched final →
      ¬ Fault (repLaunch inp reach w) final := by
  intro sched final hrun hfault
  obtain ⟨g, hg⟩ := d5Inv_run (d5Inv_init inp reach w hinit) hrun
  rcases hfault with ⟨a, cur, hpc, hnostep, hnotblk⟩ | ⟨_, hmem, _⟩
  · have hact : (∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cons r p) := by
      by_contra hnot; push Not at hnot
      rw [hg.otherNone a hnot.1 hnot.2] at hpc; cases hpc
    rcases hact with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
    · have hne3 : g.pSt r k ≠ 3 := fun h => by have hp := hg.prodAt r k; rw [h] at hp; simp [ProdAt] at hp; rw [hp] at hpc; cases hpc
      have hne7 : g.pSt r k ≠ 7 := fun h => by have hp := hg.prodAt r k; rw [h] at hp; simp [ProdAt] at hp; rw [hp] at hpc; cases hpc
      exact hnostep (prod_can_step hg r k hne3 hne7)
    · rcases cons_step_or_blocked hg r p hpc with hstep | ⟨h, t, k, rfl, hown, hblk⟩
      · exact hnostep hstep
      · exact hnotblk ⟨hown, hblk⟩
  · simp [hg.pendingNil] at hmem

/-! ### Progress (`CanCompleteFromEveryPrefix`) via a direct `s.pc` measure -/

private def pcVal : PC → Nat
  | .prodStore => 10
  | .prodPublish => 6
  | .prodReset => 2
  | .prodDone => 2
  | .consGemmWait => 34
  | .consLocalReduce => 30
  | .consPreWait => 26
  | .consPublish => 22
  | .consPoll0 => 18
  | .consPoll1 => 14
  | .consPostArrive => 10
  | .consPostWait => 6
  | .consAllReduce => 2

private def curVal : Option (Cursor PC) → Nat
  | none => 0
  | some (.ready pc) => pcVal pc
  | some (.waiting _ _ cont) =>
      max (pcVal (cont [])) (pcVal (cont [some (.of .nat 1)])) + 1

private def configMeasure (s : Config PC) : Nat :=
  curVal (s.pc (prod 0 0)) + curVal (s.pc (prod 0 1)) +
  curVal (s.pc (prod 1 0)) + curVal (s.pc (prod 1 1)) +
  curVal (s.pc (cons 0 0)) + curVal (s.pc (cons 0 1)) +
  curVal (s.pc (cons 1 0)) + curVal (s.pc (cons 1 1))

private theorem configMeasure_update_lt {s : Config PC} {a : Agent} {v : Option (Cursor PC)}
    (hact : (∃ r k : Fin 2, a = prod r k) ∨ (∃ r p : Fin 2, a = cons r p))
    (hlt : curVal v < curVal (s.pc a)) :
    configMeasure { s with pc := Function.update s.pc a v } < configMeasure s := by
  unfold configMeasure
  rcases hact with ⟨r, k, rfl⟩ | ⟨r, p, rfl⟩
  · fin_cases r <;> fin_cases k <;> (simp [Function.update, prod, cons] at hlt ⊢; omega)
  · fin_cases r <;> fin_cases p <;> (simp [Function.update, prod, cons] at hlt ⊢; omega)

private theorem prod_step_dec {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) (r k : Fin 2)
    (hne3 : g.pSt r k ≠ 3) (hne7 : g.pSt r k ≠ 7) :
    ∃ next, step (repLaunch inp reach w) s (.agent (prod r k)) next ∧
      configMeasure next < configMeasure s := by
  obtain ⟨next, hstep⟩ := prod_can_step hinv r k hne3 hne7
  refine ⟨next, hstep, ?_⟩
  have hpat := hinv.prodAt r k
  cases hstep with
  | segment atPC _ _ _ _ =>
    refine configMeasure_update_lt (Or.inl ⟨r, k, rfl⟩) ?_
    rw [atPC, program_prod]
    generalize g.pSt r k = st at hpat
    match st with
    | 0 => simp [ProdAt] at hpat; rw [hpat] at atPC; cases Option.some.inj atPC
           simp [prodProg, Next.cursor, curVal, pcVal]
    | 2 => simp [ProdAt] at hpat; rw [hpat] at atPC; cases Option.some.inj atPC
           simp [prodProg, Next.cursor, curVal, pcVal]
    | 4 => simp [ProdAt] at hpat; rw [hpat] at atPC; cases Option.some.inj atPC
           simp [prodProg, Next.cursor, curVal, pcVal]
    | 6 => simp [ProdAt] at hpat; rw [hpat] at atPC; cases Option.some.inj atPC
           simp [prodProg, Next.cursor, curVal, pcVal]
    | 1 | 3 | 5 | 7 => simp [ProdAt] at hpat; rw [hpat] at atPC; cases atPC
    | _ + 8 => simp [ProdAt] at hpat
  | fire atPC _ events =>
    refine configMeasure_update_lt (Or.inl ⟨r, k, rfl⟩) ?_
    rw [atPC]
    generalize g.pSt r k = st at hpat
    match st with
    | 1 =>
      simp only [ProdAt] at hpat; rw [hpat] at atPC
      rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
      simp only [curVal, pcVal]
      cases hhd : ‹List (Option MemCell)›.head? with
      | none => simp [pcVal]
      | some o =>
        cases o with
        | none => simp [pcVal]
        | some c => dsimp only; split_ifs <;> simp [pcVal]
    | 5 =>
      simp only [ProdAt] at hpat; rw [hpat] at atPC
      rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
      simp [curVal, pcVal]
    | 0 | 2 | 3 | 4 | 6 | 7 => simp [ProdAt] at hpat; rw [hpat] at atPC; cases atPC
    | _ + 8 => simp [ProdAt] at hpat

private theorem cons_step_dec_of_step {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s next : Config PC}
    (hinv : D5InvAt inp reach w init g s) (r p : Fin 2)
    (hstep : step (repLaunch inp reach w) s (.agent (cons r p)) next) :
    configMeasure next < configMeasure s := by
  have hcat := hinv.consAt r p
  cases hstep with
  | segment atPC _ _ _ _ =>
    refine configMeasure_update_lt (Or.inr ⟨r, p, rfl⟩) ?_
    rw [atPC, program_cons]
    generalize g.cSt r p = st at hcat
    match st with
    | 0 => simp [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
           simp [consProg, Next.cursor, curVal, pcVal]
    | 2 => simp [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
           simp [consProg, Next.cursor, curVal, pcVal]
    | 4 => simp [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
           rcases fin2_cases p with rfl | rfl <;> simp [consProg, Next.cursor, curVal, pcVal]
    | 6 => simp [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩; rw [hcat] at atPC; cases Option.some.inj atPC
           simp [consProg, Next.cursor, curVal, pcVal]
    | 8 => simp [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩; rw [hcat] at atPC; cases Option.some.inj atPC
           simp [consProg, Next.cursor, curVal, pcVal]
    | 10 => simp [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩; rw [hcat] at atPC; cases Option.some.inj atPC
            simp [consProg, Next.cursor, curVal, pcVal]
    | 12 => simp [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
            simp [consProg, Next.cursor, curVal, pcVal]
    | 14 => simp [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
            simp [consProg, Next.cursor, curVal, pcVal]
    | 16 => simp [ConsAt] at hcat; rw [hcat] at atPC; cases Option.some.inj atPC
            simp [consProg, Next.cursor, curVal, pcVal]
    | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 =>
      simp [ConsAt] at hcat; (try rcases hcat with ⟨_, hcat⟩); rw [hcat] at atPC; cases atPC
    | _ + 18 => simp [ConsAt] at hcat
  | fire atPC _ _ =>
    refine configMeasure_update_lt (Or.inr ⟨r, p, rfl⟩) ?_
    rw [atPC]
    generalize g.cSt r p = st at hcat
    match st with
    | 1 | 3 | 13 | 15 =>
      simp only [ConsAt] at hcat; rw [hcat] at atPC
      rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
      simp [curVal, pcVal]
    | 5 =>
      simp only [ConsAt] at hcat; rw [hcat] at atPC
      rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
      rcases fin2_cases p with rfl | rfl <;> simp [curVal, pcVal]
    | 7 | 9 | 11 =>
      simp only [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩; rw [hcat] at atPC
      rcases Cursor.waiting.inj (Option.some.inj atPC) with ⟨rfl, rfl, rfl⟩
      simp [curVal, pcVal]
    | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 17 =>
      simp [ConsAt] at hcat; (try rcases hcat with ⟨_, hcat⟩); rw [hcat] at atPC; cases atPC
    | _ + 18 => simp [ConsAt] at hcat

private theorem cons_enabled_step {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) (r p : Fin 2)
    (hlt17 : g.cSt r p < 17)
    (h1 : g.cSt r p = 1 → rankGemmPublished g.pSt r = true)
    (h5 : g.cSt r p = 5 → 2 ≤ consBarArrivals g.cSt r 0 + consBarArrivals g.cSt r 1)
    (h9 : g.cSt r p = 9 → 8 ≤ g.cSt 0 0)
    (h11 : g.cSt r p = 11 → 8 ≤ g.cSt 1 0)
    (h15 : g.cSt r p = 15 → 4 ≤ consBarArrivals g.cSt r 0 + consBarArrivals g.cSt r 1) :
    ∃ next, step (repLaunch inp reach w) s (.agent (cons r p)) next ∧
      configMeasure next < configMeasure s := by
  have hcur : ∃ cur, s.pc (cons r p) = some cur := by
    have hcat := hinv.consAt r p
    generalize g.cSt r p = st at hcat hlt17
    match st with
    | 0 | 1 | 2 | 3 | 4 | 5 | 12 | 13 | 14 | 15 | 16 => exact ⟨_, hcat⟩
    | 6 | 7 | 8 | 9 | 10 | 11 => exact ⟨_, hcat.2⟩
    | _ + 17 => omega
  obtain ⟨cur, hpc⟩ := hcur
  rcases cons_step_or_blocked hinv r p hpc with ⟨next, hstep⟩ | ⟨h, t, k, rfl, _, pre, e, suf, mid, vs, hsplit, hfg, _, _, hblk⟩
  · exact ⟨next, hstep, cons_step_dec_of_step hinv r p hstep⟩
  · -- Blocked wait is impossible under h1/h5/h9/h11/h15!
    have hcat := hinv.consAt r p
    generalize hst : g.cSt r p = st at hcat hlt17 h1 h5 h9 h11 h15
    have hsing : t = [] := by
      match st with
      | 1 | 3 | 5 | 13 | 15 =>
        simp only [ConsAt] at hcat; rw [hcat] at hpc
        exact (Cursor.waiting.inj (Option.some.inj hpc)).2.1.symm
      | 7 | 9 | 11 =>
        simp only [ConsAt] at hcat; rw [hcat.2] at hpc
        exact (Cursor.waiting.inj (Option.some.inj hpc)).2.1.symm
      | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 =>
        simp only [ConsAt] at hcat; (try rcases hcat with ⟨_, hcat⟩); rw [hcat] at hpc; cases hpc
      | _ + 17 => omega
    subst hsing
    have hpre_nil : pre = [] := by
      cases pre with
      | nil => rfl
      | cons _ tl => cases tl <;> simp at hsplit
    subst hpre_nil
    simp only [List.nil_append, List.cons.injEq] at hsplit
    rcases hsplit with ⟨rfl, rfl⟩
    cases hfg
    rcases hblk with hpf | ⟨c, cmp, n, m, actual, _, hev, hread, hnot⟩
    · exact False.elim (not_pendingFence_of_nil hinv.pendingNil _ hpf)
    · -- Wait condition actually holds in every case 1, 5, 9, 11, 15
      match st with
      | 1 =>
        simp only [ConsAt] at hcat; rw [hcat] at hpc
        rcases Cursor.waiting.inj (Option.some.inj hpc) with ⟨rfl, _, rfl⟩
        simp [consGemmWaitEmit] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
        have hgd := hinv.gemmDoneVal r; rw [h1 rfl] at hgd
        simp [Machine.count?, hgd] at hread; subst hread; exact False.elim (hnot rfl)
      | 5 =>
        simp only [ConsAt] at hcat; rw [hcat] at hpc
        rcases Cursor.waiting.inj (Option.some.inj hpc) with ⟨rfl, _, rfl⟩
        simp [consBarWaitEmit] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
        have hread' : some (Counter.value (repLaunch inp reach w).initialCount s.trace (gridBar r)) = some actual := hread
        rw [hinv.barVal r] at hread'; cases Option.some.inj hread'
        exact False.elim (hnot (h5 rfl))
      | 9 =>
        simp only [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩; rw [hcat] at hpc
        rcases Cursor.waiting.inj (Option.some.inj hpc) with ⟨rfl, _, rfl⟩
        simp [consPollEmit] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
        have htk := hinv.topkDoneVal 0; simp only [Fin.val_zero, h9 rfl, ↓reduceIte] at htk
        simp [Machine.count?, htk] at hread; subst hread; exact False.elim (hnot rfl)
      | 11 =>
        simp only [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩; rw [hcat] at hpc
        rcases Cursor.waiting.inj (Option.some.inj hpc) with ⟨rfl, _, rfl⟩
        simp [consPollEmit] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
        have htk := hinv.topkDoneVal 1; simp only [Fin.val_one, h11 rfl, ↓reduceIte] at htk
        simp [Machine.count?, htk] at hread; subst hread; exact False.elim (hnot rfl)
      | 15 =>
        simp only [ConsAt] at hcat; rw [hcat] at hpc
        rcases Cursor.waiting.inj (Option.some.inj hpc) with ⟨rfl, _, rfl⟩
        simp [consBarWaitEmit] at hev; rcases hev with ⟨rfl, rfl, rfl, rfl⟩
        have hread' : some (Counter.value (repLaunch inp reach w).initialCount s.trace (gridBar r)) = some actual := hread
        rw [hinv.barVal r] at hread'; cases Option.some.inj hread'
        exact False.elim (hnot (h15 rfl))
      | 3 | 13 =>
        simp only [ConsAt] at hcat; rw [hcat] at hpc
        rcases Cursor.waiting.inj (Option.some.inj hpc) with ⟨rfl, _, rfl⟩
        simp [consBarArriveEmit] at hev
      | 7 =>
        simp only [ConsAt] at hcat; rcases hcat with ⟨rfl, hcat⟩; rw [hcat] at hpc
        rcases Cursor.waiting.inj (Option.some.inj hpc) with ⟨rfl, _, rfl⟩
        simp [consPublishEmit] at hev
      | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 =>
        simp only [ConsAt] at hcat; (try rcases hcat with ⟨_, hcat⟩); rw [hcat] at hpc; cases hpc
      | _ + 17 => omega

private theorem progress_step {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} {g : Ghost} {s : Config PC}
    (hinv : D5InvAt inp reach w init g s) :
    Complete s ∨
    ∃ c next, step (repLaunch inp reach w) s c next ∧ configMeasure next < configMeasure s := by
  -- Phase 1: any unfinished producer can always step
  by_cases hp : ∃ r k : Fin 2, g.pSt r k ≠ 3 ∧ g.pSt r k ≠ 7
  · obtain ⟨r, k, h3, h7⟩ := hp
    obtain ⟨next, hstep, hdec⟩ := prod_step_dec hinv r k h3 h7
    exact Or.inr ⟨.agent (prod r k), next, hstep, hdec⟩
  push Not at hp
  -- All 4 producers finished -> both ranks have gemmDone published!
  have hpubAll : ∀ r : Fin 2, rankGemmPublished g.pSt r = true := by
    intro r
    have h0 : g.pSt r 0 = 3 ∨ g.pSt r 0 = 7 := by by_cases h : g.pSt r 0 = 3; exact Or.inl h; exact Or.inr (hp r 0 h)
    have h1 : g.pSt r 1 = 3 ∨ g.pSt r 1 = 7 := by by_cases h : g.pSt r 1 = 3; exact Or.inl h; exact Or.inr (hp r 1 h)
    have hhas := hinv.prodTwoHasLast r (by rcases h0 with h | h <;> omega) (by rcases h1 with h | h <;> omega)
    simp only [rankGemmPublished, Bool.or_eq_true, decide_eq_true_eq]
    rcases hhas with hl0 | hl1
    · exact Or.inl (by rcases h0 with h | h <;> omega)
    · exact Or.inr (by rcases h1 with h | h <;> omega)
  -- Phase 2: any consumer with cSt < 5 can step (gemmDone published on all ranks)
  by_cases hc1 : ∃ r p : Fin 2, g.cSt r p < 5
  · obtain ⟨r, p, hlt⟩ := hc1
    obtain ⟨next, hstep, hdec⟩ := cons_enabled_step hinv r p (by omega)
      (fun _ => hpubAll r) (fun h => by omega) (fun h => by omega) (fun h => by omega) (fun h => by omega)
    exact Or.inr ⟨.agent (cons r p), next, hstep, hdec⟩
  push Not at hc1
  have hbar2 : ∀ r : Fin 2, 2 ≤ consBarArrivals g.cSt r 0 + consBarArrivals g.cSt r 1 := by
    intro r; have h0 := hc1 r 0; have h1 := hc1 r 1
    simp only [consBarArrivals]; split_ifs <;> omega
  -- Phase 3: any consumer with cSt < 9 can step (phase-1 barrier ≥ 2 on all ranks)
  by_cases hc2 : ∃ r p : Fin 2, g.cSt r p < 9
  · obtain ⟨r, p, hlt⟩ := hc2
    obtain ⟨next, hstep, hdec⟩ := cons_enabled_step hinv r p (by omega)
      (fun _ => hpubAll r) (fun _ => hbar2 r) (fun h => by omega) (fun h => by omega) (fun h => by omega)
    exact Or.inr ⟨.agent (cons r p), next, hstep, hdec⟩
  push Not at hc2
  -- All consumers have cSt ≥ 9, so both cons 0 0 and cons 1 0 have published topkDone!
  -- Phase 4: any consumer with cSt < 15 can step (both topkDone == 1)
  by_cases hc3 : ∃ r p : Fin 2, g.cSt r p < 15
  · obtain ⟨r, p, hlt⟩ := hc3
    obtain ⟨next, hstep, hdec⟩ := cons_enabled_step hinv r p (by omega)
      (fun _ => hpubAll r) (fun _ => hbar2 r) (fun _ => by have := hc2 0 0; omega)
      (fun _ => by have := hc2 1 0; omega) (fun h => by omega)
    exact Or.inr ⟨.agent (cons r p), next, hstep, hdec⟩
  push Not at hc3
  have hbar4 : ∀ r : Fin 2, 4 ≤ consBarArrivals g.cSt r 0 + consBarArrivals g.cSt r 1 := by
    intro r; have h0 := hc3 r 0; have h1 := hc3 r 1
    simp only [consBarArrivals]; split_ifs <;> omega
  -- Phase 5: any consumer with cSt < 17 can step (phase-2 barrier ≥ 4 on all ranks)
  by_cases hc4 : ∃ r p : Fin 2, g.cSt r p < 17
  · obtain ⟨r, p, hlt⟩ := hc4
    obtain ⟨next, hstep, hdec⟩ := cons_enabled_step hinv r p hlt
      (fun _ => hpubAll r) (fun _ => hbar2 r) (fun _ => by have := hc2 0 0; omega)
      (fun _ => by have := hc2 1 0; omega) (fun _ => hbar4 r)
    exact Or.inr ⟨.agent (cons r p), next, hstep, hdec⟩
  push Not at hc4
  -- All 8 actors finished!
  left
  refine ⟨fun a => ?_, fun _ hmem => by simp [hinv.pendingNil] at hmem⟩
  by_cases hap : ∃ r k : Fin 2, a = prod r k
  · obtain ⟨r, k, rfl⟩ := hap
    have hpat := hinv.prodAt r k
    by_cases h3 : g.pSt r k = 3
    · rw [h3] at hpat; exact hpat
    · rw [hp r k h3] at hpat; exact hpat
  · by_cases hac : ∃ r p : Fin 2, a = cons r p
    · obtain ⟨r, p, rfl⟩ := hac
      have hcat := hinv.consAt r p
      have h17 := hc4 r p
      generalize g.cSt r p = st at hcat h17
      match st with
      | 17 => exact hcat
      | _ + 18 => simp [ConsAt] at hcat
      | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 => omega
    · push Not at hap hac
      exact hinv.otherNone a hap hac

private theorem complete_from_inv {inp : Inputs} {reach : ShmemReach} {w : CellWrites}
    {init : DistState} :
    ∀ n (s : Config PC), configMeasure s ≤ n → D5Inv inp reach w init s →
      ∃ rest final, Run (repLaunch inp reach w) s rest final ∧ Complete final := by
  intro n
  induction n with
  | zero =>
    intro s hle ⟨g, hg⟩
    rcases progress_step hg with hcomp | ⟨_, _, _, hdec⟩
    · exact ⟨[], s, Run.nil s, hcomp⟩
    · omega
  | succ k ih =>
    intro s hle ⟨g, hg⟩
    rcases progress_step hg with hcomp | ⟨c, next, hstep, hdec⟩
    · exact ⟨[], s, Run.nil s, hcomp⟩
    · obtain ⟨rest, final, hrun, hcomp⟩ := ih next (by omega) (d5Inv_step ⟨g, hg⟩ hstep)
      exact ⟨c :: rest, final, Run.cons hstep hrun, hcomp⟩

theorem d5_can_complete_from_every_prefix (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hinit : ClearedD5Flags init) :
    CanCompleteFromEveryPrefix (repLaunch inp reach w) init := by
  intro sched f hrun
  exact complete_from_inv (configMeasure f) f (Nat.le_refl _)
    (d5Inv_run (d5Inv_init inp reach w hinit) hrun)

/-! ### Universal postcondition, `ImplementsAll`, `Completes`, BF16 exactness, and model-level two-call composition -/

theorem d5_post (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hinit : ClearedD5Flags init)
    {sched : Schedule} {final : Config PC}
    (hrun : Run (repLaunch inp reach w) ((repLaunch inp reach w).initial init) sched final)
    (hcomp : Complete final) :
    d5Post inp init final := by
  obtain ⟨g, hg⟩ := d5Inv_run (d5Inv_init inp reach w hinit) hrun
  have hprod_fin : ∀ r k : Fin 2, g.pSt r k = 3 ∨ g.pSt r k = 7 := by
    intro r k
    have hnone := hcomp.1 (prod r k)
    have hp := hg.prodAt r k
    rw [hnone] at hp
    generalize g.pSt r k = st at hp
    match st with
    | 3 => exact Or.inl rfl
    | 7 => exact Or.inr rfl
    | 0 | 1 | 2 | 4 | 5 | 6 | _ + 8 => simp [ProdAt] at hp
  have hcons_fin : ∀ r p : Fin 2, g.cSt r p = 17 := by
    intro r p
    have hnone := hcomp.1 (cons r p)
    have hc := hg.consAt r p
    rw [hnone] at hc
    generalize g.cSt r p = st at hc
    match st with
    | 17 => rfl
    | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | _ + 18 =>
      simp [ConsAt] at hc
  refine ⟨?_, ?_, hg.frame⟩
  · intro r p
    rw [expectedOutput_eq]
    exact hg.outVal r p (by rw [hcons_fin r p])
  · intro r
    have h0 := hprod_fin r 0
    have h1 := hprod_fin r 1
    have hhas := hg.prodTwoHasLast r (by rcases h0 with h | h <;> omega) (by rcases h1 with h | h <;> omega)
    have hrst : rankCounterReset g.pSt r = true := by
      simp only [rankCounterReset, Bool.or_eq_true, decide_eq_true_eq]
      rcases hhas with hl0 | hl1
      · exact Or.inl (by rcases h0 with h | h <;> omega)
      · exact Or.inr (by rcases h1 with h | h <;> omega)
    have hc := hg.cntVal r
    rw [hrst] at hc; simpa using hc

theorem d5_implements_all (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hinit : ClearedD5Flags init) :
    ImplementsAll (repLaunch inp reach w) init (d5Post inp init) :=
  ⟨⟨repLaunch_sound inp reach w, d5_drf inp reach w hinit, d5_no_fault inp reach w hinit⟩,
   fun _ _ hrun hcomp => d5_post inp reach w hinit hrun hcomp⟩

theorem d5_completes (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hinit : ClearedD5Flags init) :
    Completes (repLaunch inp reach w) init := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    d5_can_complete_from_every_prefix inp reach w hinit [] _ (Run.nil _)
  exact ⟨sched, final, hrun, hcomp, d5_drf inp reach w hinit sched final hrun⟩

/-- Combined single-call distributed judgment for the hand-built 8-actor repaired D5 model. -/
theorem d5_moe_reduce_ar (inp : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hinit : ClearedD5Flags init) :
    ImplementsAll (repLaunch inp reach w) init (d5Post inp init) ∧
    Completes (repLaunch inp reach w) init ∧
    CanCompleteFromEveryPrefix (repLaunch inp reach w) init :=
  ⟨d5_implements_all inp reach w hinit,
   d5_completes inp reach w hinit,
   d5_can_complete_from_every_prefix inp reach w hinit⟩

/-- Explicit software-BF16 exactness at every output coordinate `(dst, p)` under
intermediate-sum representability (`w, B1 (a)`). Links completed distributed model
output `outCell dst p` to exact software nearest-even BF16 arithmetic. -/
theorem d5_bf16_exact_coordinate
    (values : Fin 2 → Fin 2 → Fin 2 → Rat) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hinit : ClearedD5Flags init)
    {sched : Schedule} {final : Config PC}
    (hrun : Run (repLaunch (fun r k p => (values r k p : ℝ)) reach w)
      ((repLaunch (fun r k p => (values r k p : ℝ)) reach w).initial init) sched final)
    (hcomp : Complete final)
    (dst p : Fin 2)
    (words : Fin 2 → Fin 2 → T05.BF16.Word)
    (hwords : ∀ q j, (words q j).toRat? = some (values q j p))
    (hlocal : ∀ q, T05.BF16.Representable (values q 0 p + values q 1 p))
    (hrank : T05.BF16.Representable
      ((values 0 0 p + values 0 1 p) + (values 1 0 p + values 1 1 p))) :
    ∃ z : Rat,
      (FP.add .ieeeValue (FP.add .ieeeValue (words 0 0) (words 0 1))
        (FP.add .ieeeValue (words 1 0) (words 1 1))).toRat? = some z ∧
      final.mem.cell (outCell dst.val p.val) = MemCell.real (z : ℝ) := by
  have hpost := d5_post (fun r k p => (values r k p : ℝ)) reach w hinit hrun hcomp
  have hbf := Reference.exact_bf16_coordinate
    (tokens := 1) (cols := 2) (fun q _ k c => values q k c) dst 0 p words hwords hlocal hrank
  obtain ⟨z, hadd, hreal⟩ := hbf
  refine ⟨z, hadd, ?_⟩
  rw [hpost.1 dst p, hreal]
  rfl

/-- Model-level two-call composition (`call 1 → resetHostFlags → call 2`): assumes an
external global quiescent point between calls where `resetHostFlags` clears `gemm_done_flag`
and `topk_done_ptr` while call 1's kernel reset (`gemm_counter = 0`) persists.
The composition assumes, and does not prove, these inter-call orders of the source:
(a) each rank's call-1 allreduce reads of the peer's `symm_reduce_buffer` (`D5:640`) happen
before the peer's call-2 local-reduce writes (`D5:614`), the read-before-peer-write order
that the signed §5.9 non-claim leaves to its own named assumption;
(b) the peer's call-1 polls of this rank's `topk_done_flag` (`D5:619-622`) happen before
this rank's call-2 host zero (`D5:672`);
(c) that host zero is visible to the peer's call-2 poll, so that no stale `1` from call 1
releases the peer early.
No registered assumption covers these orders for D5: an assumption of the A18 kind would be
needed and does not exist. This is a model-level composition only and makes NO source-level
repeated-call or cross-rank reuse claim. -/
theorem d5_two_call_reuse
    (inp₁ inp₂ : Inputs) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hinit : ClearedD5Flags init)
    {sched₁ : Schedule} {final₁ : Config PC}
    (hrun₁ : Run (repLaunch inp₁ reach w) ((repLaunch inp₁ reach w).initial init) sched₁ final₁)
    (hcomp₁ : Complete final₁) :
    let init₂ := resetHostFlags final₁.mem
    ClearedD5Flags init₂ ∧
    ImplementsAll (repLaunch inp₂ reach w) init₂ (d5Post inp₂ init₂) ∧
    Completes (repLaunch inp₂ reach w) init₂ ∧
    CanCompleteFromEveryPrefix (repLaunch inp₂ reach w) init₂ ∧
    (∀ q : Addr, ¬ WrittenByD5 q → init₂.cell q = init.cell q) := by
  have hpost₁ := d5_post inp₁ reach w hinit hrun₁ hcomp₁
  have hclr₂ : ClearedD5Flags (resetHostFlags final₁.mem) := resetHostFlags_cleared hpost₁.2.1
  refine ⟨hclr₂,
    d5_implements_all inp₂ reach w hclr₂,
    d5_completes inp₂ reach w hclr₂,
    d5_can_complete_from_every_prefix inp₂ reach w hclr₂,
    fun q hq => by rw [resetHostFlags_nonflag hq, hpost₁.2.2 q hq]⟩

#axiomsClean d5_drf
#axiomsClean d5_no_fault
#axiomsClean d5_can_complete_from_every_prefix
#axiomsClean d5_post
#axiomsClean d5_implements_all
#axiomsClean d5_completes
#axiomsClean d5_moe_reduce_ar
#axiomsClean d5_bf16_exact_coordinate
#axiomsClean d5_two_call_reuse

#print_trust_assumptions d5_moe_reduce_ar
#print_trust_assumptions d5_bf16_exact_coordinate
#print_trust_assumptions d5_two_call_reuse

end VeriTile.Bench.MoeReduceAR.Repaired


