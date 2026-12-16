import bench.dist.moe.moe_reduce_ar.Proofs.HostConfigInv

/-! # Host Configuration & Multi-Token Distributed Proofs for MoE D5 (`moe_reduce_ar`, `#1517` Part 2)

Sitting **beside** the 11 signed D5 rows (none of the signed rows is presented as a special case
of these theorems), proves the full distributed correctness suite and must-fail negative controls
for the parametric host-configuration multi-token model `hostConfigLaunch` (`D5:670–695`,
`BLOCK_SIZE_N = N_per_chunk` — matching host `triton.next_power_of_2(ctx.N // n_chunks)` at
`D5:683–685` and kernel `N // N_CHUNKS` at `D5:587` only when `n_chunks` divides `N` and
`N // n_chunks` is a power of two; non-power-of-two `BLOCK_SIZE_N > N_per_chunk` is not covered —
`BLOCK_SIZE_M ≥ 1`, `ntokens ≥ 1` with `M_tiles = cdiv ntokens BM` and masked tail rows
`tok < ntokens`, `N_CHUNKS ≥ 1`, `R ≥ 2`, `K ≥ 1`, `P ≥ 1`):

- **Zero-`CountingEdge` HB (`hostConfig_hb`)**: producer GEMM store → consumer local-reduce,
  and consumer local-reduce → cross-rank allreduce.
- **All-schedules `DRF` (`hostConfig_drf`)**: zero data races across arbitrary interleavings,
  using disjoint host CTA ownership of M-tiles (`ownerCTAOfTok`).
- **`¬ Fault` (`hostConfig_no_fault`) & `Safe` (`hostConfig_safe`)**.
- **`CanCompleteFromEveryPrefix` (`hostConfig_can_complete`) & `Completes` (`hostConfig_completes`)**.
- **`ImplementsAll` (`hostConfig_implements_all`, `hostConfig_post`, `hostConfig_tail_rows_preserved`)**:
  exact signed S7.3 `Reference.output` for every `(rank, tok, col)` with `tok < ntokens`, plus
  exterior frame preservation including all masked tail rows `tok ≥ ntokens`.
- **Parametric software BF16 exactness (`hostConfig_bf16_exact`)** (no hardware FP claim).
- **Must-fail negative controls (`#axiomsClean`, `#print_trust_assumptions: none`)**:
  1. `dropped_tail_mask_overwrites_oob` & `dropped_tail_mask_not_implements_all` (`maskTailRows = false`,
     any `g` with `g.ntokens % g.BM ≠ 0`).
  2. `dropped_gemm_flag_not_completes` (`withProdPublish = false`, all `g : HostGeo`).
  3. `dropped_pre_barrier_not_drf` & `dropped_pre_barrier_not_implements_all` (`withPreBarrier = false`,
     any `g` with `g.BM < g.ntokens` and `2 ≤ g.P`).
  4. `undersized_bn_not_implements_all` (`tileCols? = some bn'` with `bn' < g.BN`), alongside
     `mismatched_bn_breaks_partition` (Nat-only arithmetic statement) and
     `oversized_bn_overlaps_next_chunk` in `HostConfigLaunch` — negative controls of the model,
     which omits `mask_n` (`D5:608`, `D5:635`) and fixes one N-tile per chunk (not source behavior:
     in the source, `mask_n` prevents oversized `BLOCK_SIZE_N` from overlapping the next chunk, and
     `blocks_n_per_chunk = tl.cdiv(N_per_chunk, BLOCK_SIZE_N)` at `D5:589` covers undersized
     `BLOCK_SIZE_N` with more N-tiles).
-/

namespace VeriTile.Bench.MoeReduceAR.HostConfigMultiToken

open VeriTile VeriTile.Triton VeriTile.Dist
open scoped BigOperators

/-! ### Section 1: Zero-`CountingEdge` Happens-Before (`hostConfig_hb`) -/

private theorem hb_po {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {h : History} {p : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB (repHostConfigLaunch g inp w) h p i j :=
  .single ⟨x, y, hx, hy, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

@[local simp] private theorem seg_access_simp (a : Agent) (rs ws : Set Addr)
    (p : Addr) (k : AccessKind) (m : Mode) :
    (Occurrence.segment a rs ws).access p k m ↔
      m = .plain ∧ ((k = .load ∧ p ∈ rs) ∨ (k = .store ∧ p ∈ ws)) := by
  cases k <;> cases m <;> simp [Occurrence.access]

@[local simp] private theorem barArrive_access_simp (g : HostGeo) (r : Fin g.R) (p : Fin g.P)
    (q : Addr) (k : AccessKind) (m : Mode) :
    (Occurrence.issued (cons g r p) (consBarArriveEmit g r p)).access q k m ↔ False := by
  simp [Occurrence.access, consBarArriveEmit, Event.accesses, gridBar, Bump.accesses]

@[local simp] private theorem barWait_access_simp (g : HostGeo) (r : Fin g.R) (p : Fin g.P)
    (n : Nat) (q : Addr) (k : AccessKind) (m : Mode) :
    (Occurrence.issued (cons g r p) (consBarWaitEmit g r p n)).access q k m ↔ False := by
  simp [Occurrence.access, consBarWaitEmit, Event.accesses, gridBar]

private theorem prodCnt_extendsRelease {g : HostGeo} {r : Fin g.R} {ch : Fin g.C}
    {occ : Occurrence} {gh : Ghost g} {i : Nat} (hc : OccClass g gh i occ)
    (hnotReset : ∀ k', gh.pSt r ch k' = .doneLast → i ≠ gh.iProdReset r ch) :
    occ.extendsRelease (.word (cntCell r.val ch.val)) := by
  cases hc with
  | emptySeg _ _ => intro _ _ ha _; simp at ha
  | prodStore _ _ _ _ =>
    intro _ _ ha _; simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
      Set.mem_setOf_eq] at ha
    obtain ⟨_, _, _, _, h⟩ := ha; simp [cntCell, gemmCell] at h
  | prodCnt _ _ _ _ =>
    intro k m ha _
    simp only [Occurrence.access, prodCounterEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at ha
    rcases ha with ⟨rfl, _, rfl⟩; exact ⟨rfl, .gpu, .acqRel, rfl⟩
  | prodPub _ _ _ _ =>
    intro _ _ ha _
    simp only [Occurrence.access, prodPublishEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at ha
    simp [cntCell, gemmDoneCell] at ha
  | prodReset r' ch' k' hdone =>
    intro _ _ ha _
    simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
      Set.mem_singleton_iff] at ha
    have hcell := ha.2.2
    simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at hcell
    have hr : r = r' := Fin.ext hcell.1
    have hch : ch = ch' := Fin.ext hcell.2.2
    subst hr; subst hch
    exact False.elim (hnotReset k' hdone rfl)
  | consGemmWait _ _ _ _ =>
    intro _ _ ha _; simp [Occurrence.access, consGemmWaitEmit, Event.accesses, cntCell, gemmDoneCell] at ha
  | consLocalRed _ _ _ _ =>
    intro k _ ha hw
    cases k <;> simp [AccessKind.writes, consLocalReduceWrites, cntCell] at ha hw
  | consPreArr _ _ _ _ => intro _ _ ha _; simp at ha
  | consPreWait _ _ _ _ => intro _ _ ha _; simp at ha
  | consPub _ _ _ =>
    intro _ _ ha _; simp [Occurrence.access, consPublishEmit, Event.accesses, cntCell, topkDoneCell] at ha
  | consPoll _ _ _ _ =>
    intro _ _ ha _; simp [Occurrence.access, consPollEmit, Event.accesses, cntCell, topkDoneCell] at ha
  | consPostArr _ _ _ _ => intro _ _ ha _; simp at ha
  | consPostWait _ _ _ _ => intro _ _ ha _; simp at ha
  | consAR _ _ _ _ =>
    intro k _ ha hw
    cases k <;> simp [AccessKind.writes, consAllReduceWrites, cntCell] at ha hw

private theorem hb_prodCnt_to_lastCnt {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s)
    {r : Fin g.R} {ch : Fin g.C} {k₁ k₂ : Fin g.K} {q : Addr}
    (h1 : (gh.pSt r ch k₁).passedCnt = true) (h2 : (gh.pSt r ch k₂).isLast = true)
    (hne : k₁ ≠ k₂) :
    HB (repHostConfigLaunch g inp w) s.history q (gh.iProdCnt r ch k₁) (gh.iProdCnt r ch k₂) := by
  have hlt := hi.ltCntToLastCnt r ch k₁ k₂ h1 h2 hne
  have ha1 := (hi.atProdCnt r ch k₁ h1).2
  have h2cnt : (gh.pSt r ch k₂).passedCnt = true := by
    cases h : gh.pSt r ch k₂ <;> simp [h, ProdStage.isLast, ProdStage.passedCnt] at h2 ⊢
  have ha2 := (hi.atProdCnt r ch k₂ h2cnt).2
  have hrf : ReadsFrom s.history (gh.iProdCnt r ch k₁) (gh.iProdCnt r ch k₂)
      (.word (cntCell r.val ch.val)) := by
    refine ⟨hlt, fun m occ _ hm2 hget => ?_, by simp [Counter.IsBarrier]⟩
    refine prodCnt_extendsRelease (hi.histClass m occ hget) fun k' hdone heq => ?_
    have hk' : k' = k₂ := hi.prodUniqueLast r ch k' k₂ (by simp [hdone, ProdStage.isLast]) h2
    subst hk'
    have hlt1 := hi.ltLastCntToPub r ch k' (by simp [hdone, ProdStage.passedPub])
    have hlt2 := hi.ltPubToReset r ch k' hdone
    omega
  have hsync : SyncEdge .global q
      (prod g r ch k₁, (prodCounterEmit true g r ch k₁).event)
      (prod g r ch k₂, (prodCounterEmit true g r ch k₂).event) := by
    refine ⟨.word (cntCell r.val ch.val), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, prod, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom (l := repHostConfigLaunch g inp w) hsync
    (by simp [ha1, Occurrence.event?, prodCounterEmit])
    (by simp [ha2, Occurrence.event?, prodCounterEmit])
    rfl hrf

private theorem hb_prodCnt_to_prodReset {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s)
    {r : Fin g.R} {ch : Fin g.C} {k₁ k₂ : Fin g.K} {q : Addr}
    (h1 : (gh.pSt r ch k₁).passedCnt = true) (h2 : gh.pSt r ch k₂ = .doneLast) :
    HB (repHostConfigLaunch g inp w) s.history q (gh.iProdCnt r ch k₁) (gh.iProdReset r ch) := by
  have h2last : (gh.pSt r ch k₂).isLast = true := by simp [h2, ProdStage.isLast]
  have h2cnt : (gh.pSt r ch k₂).passedCnt = true := by simp [h2, ProdStage.passedCnt]
  have h2pub : (gh.pSt r ch k₂).passedPub = true := by simp [h2, ProdStage.passedPub]
  have hpo1 : HB (repHostConfigLaunch g inp w) s.history q (gh.iProdCnt r ch k₂) (gh.iProdPub r ch) :=
    hb_po (hi.ltLastCntToPub r ch k₂ h2pub) (hi.atProdCnt r ch k₂ h2cnt).2
      (hi.atProdPub r ch k₂ h2pub).2 rfl rfl
  have hpo2 : HB (repHostConfigLaunch g inp w) s.history q (gh.iProdPub r ch) (gh.iProdReset r ch) :=
    hb_po (hi.ltPubToReset r ch k₂ h2) (hi.atProdPub r ch k₂ h2pub).2
      (hi.atProdReset r ch k₂ h2).2 rfl rfl
  by_cases heq : k₁ = k₂
  · subst heq; exact hpo1.trans hpo2
  · exact (hb_prodCnt_to_lastCnt hi h1 h2last heq).trans (hpo1.trans hpo2)

private theorem hb_prodPub_to_consGemmWait {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s)
    {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K} {p : Fin g.P} {q : Addr}
    (hk : (gh.pSt r ch k).passedPub = true) (hp : (gh.cSt r p).passedGemmWait ch) :
    HB (repHostConfigLaunch g inp w) s.history q (gh.iProdPub r ch) (gh.iConsGemmWait r p ch) := by
  have hlt := (hi.gemmWaitNeedsPub r p ch hp).2
  have ha1 := (hi.atProdPub r ch k hk).2
  have ha2 := (hi.atConsGemmWait r p ch hp).2
  have hrf : ReadsFrom s.history (gh.iProdPub r ch) (gh.iConsGemmWait r p ch)
      (.word (gemmDoneCell r.val ch.val)) := by
    refine ⟨hlt, fun m occ _ _ hget => ?_, by simp [Counter.IsBarrier]⟩
    cases hi.histClass m occ hget with
    | emptySeg _ _ => intro _ _ ha _; simp at ha
    | prodStore _ _ _ _ =>
      intro _ _ ha _; simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
        Set.mem_setOf_eq] at ha
      obtain ⟨_, _, _, _, h⟩ := ha; simp [gemmDoneCell, gemmCell] at h
    | prodCnt _ _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, prodCounterEmit, Event.accesses, gemmDoneCell, cntCell] at ha
    | prodPub _ _ _ _ =>
      intro k' m' ha _
      simp only [Occurrence.access, prodPublishEmit, Event.accesses, List.mem_singleton,
        Prod.mk.injEq] at ha
      rcases ha with ⟨rfl, _, rfl⟩; exact ⟨rfl, .sys, .release, rfl⟩
    | prodReset _ _ _ _ =>
      intro _ _ ha _; simp [gemmDoneCell, cntCell] at ha
    | consGemmWait _ _ _ _ =>
      intro k' _ ha hw
      simp only [Occurrence.access, consGemmWaitEmit, Event.accesses, List.mem_singleton,
        Prod.mk.injEq] at ha
      rcases ha with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hw
    | consLocalRed _ _ _ _ =>
      intro k' _ ha hw; cases k' <;> simp [AccessKind.writes, consLocalReduceWrites, gemmDoneCell] at ha hw
    | consPreArr _ _ _ _ => intro _ _ ha _; simp at ha
    | consPreWait _ _ _ _ => intro _ _ ha _; simp at ha
    | consPub _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, consPublishEmit, Event.accesses, gemmDoneCell, topkDoneCell] at ha
    | consPoll _ _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, consPollEmit, Event.accesses, gemmDoneCell, topkDoneCell] at ha
    | consPostArr _ _ _ _ => intro _ _ ha _; simp at ha
    | consPostWait _ _ _ _ => intro _ _ ha _; simp at ha
    | consAR _ _ _ _ =>
      intro k' _ ha hw; cases k' <;> simp [AccessKind.writes, consAllReduceWrites, gemmDoneCell] at ha hw
  have hsync : SyncEdge .global q
      (prod g r ch k, (prodPublishEmit g r ch k).event)
      (cons g r p, (consGemmWaitEmit g r p ch).event) := by
    refine ⟨.word (gemmDoneCell r.val ch.val), .atomic .sys .release, .atomic .gpu .acquire,
      rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, prod, cons, Agent.rankOf]
  exact SyncEdge.hb_of_readsFrom (l := repHostConfigLaunch g inp w) hsync
    (by simp [ha1, Occurrence.event?, prodPublishEmit])
    (by simp [ha2, Occurrence.event?, consGemmWaitEmit])
    rfl hrf

private theorem bump_in_hist_bar {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s)
    {r : Fin g.R} {j : Nat} {x : Occurrence} (hx : x ∈ s.history.take j)
    {ae : Agent × Event} (he : x.event? = some ae)
    {bump : Bump} (hb : ae.2.bump? = some bump) (hc : bump.counter = gridBar r) :
    ae.1 ∈ rankRoster g r ∧ ae.2 = .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩ := by
  have hx_mem : x ∈ s.history := List.mem_of_mem_take hx
  obtain ⟨m, hm, hget⟩ := List.getElem_of_mem hx_mem
  have hget' : s.history[m]? = some x := by simp [List.getElem?_eq_getElem hm, hget]
  cases hi.histClass m x hget' with
  | emptySeg _ _ | prodStore _ _ _ _ | prodReset _ _ _ _ | consLocalRed _ _ _ _ | consAR _ _ _ _ =>
    simp [Occurrence.event?] at he
  | prodCnt _ _ _ _ => simp [Occurrence.event?, prodCounterEmit] at he; subst he; simp [Event.bump?] at hb
  | prodPub _ _ _ _ => simp [Occurrence.event?, prodPublishEmit] at he; subst he; simp [Event.bump?] at hb
  | consGemmWait _ _ _ _ => simp [Occurrence.event?, consGemmWaitEmit] at he; subst he; simp [Event.bump?] at hb
  | consPreArr r' p' _ _ | consPostArr r' p' _ _ =>
    simp [Occurrence.event?, consBarArriveEmit] at he; subst he
    simp [Event.bump?] at hb; subst hb
    have hr : r' = r := gridBar_inj hc; subst r'
    exact ⟨cons_mem_rankRoster g r p', rfl⟩
  | consPreWait _ _ _ _ | consPostWait _ _ _ _ =>
    simp [Occurrence.event?, consBarWaitEmit] at he; subst he; simp [Event.bump?] at hb
  | consPub _ _ _ => simp [Occurrence.event?, consPublishEmit] at he; subst he; simp [Event.bump?] at hb
  | consPoll _ _ _ _ => simp [Occurrence.event?, consPollEmit] at he; subst he; simp [Event.bump?] at hb

private theorem hb_round_pre {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s)
    {r : Fin g.R} {p₁ p₂ : Fin g.P} {ch : Fin g.C} {q : Addr}
    (hpw : (gh.cSt r p₂).passedPreWait ch) :
    HB (repHostConfigLaunch g inp w) s.history q (gh.iConsPreArr r p₁ ch) (gh.iConsPreWait r p₂ ch) := by
  have hall := hi.preWaitNeedsAllPreArr r p₂ ch hpw
  have hpa₁ := (hall p₁).1
  have hlt := (hall p₁).2
  have ha1 := hi.atConsPreArr r p₁ ch hpa₁
  have ha2 := hi.atConsPreWait r p₂ ch hpw
  have hround : RoundEdge (repHostConfigLaunch g inp w) s.history q
      (gh.iConsPreArr r p₁ ch) (gh.iConsPreWait r p₂ ch) := by
    refine ⟨gridBar r, cons g r p₁, cons g r p₂, .atomic .gpu .release, .atomic .gpu .acquire,
      rankRoster g r, 2 * ch.val + 1, trivial, ?_, rankRoster_nodup g r,
      cons_mem_rankRoster g r p₁, cons_mem_rankRoster g r p₂, rfl, by omega, hlt, ?_, ?_, ?_, ?_, ?_⟩
    · simp [repHostConfigLaunch, hostConfigLaunch, gridRoster, gridBar]
    · simp [ha1.2.1, Occurrence.event?, consBarArriveEmit]
    · simp [ha2.2, Occurrence.event?, consBarWaitEmit, rankRoster_length]
    · intro x hx ae he bump hb hc; exact bump_in_hist_bar hi hx he hb hc
    · refine ⟨ha1.2.2, fun who hwho => ?_⟩
      simp only [rankRoster, List.mem_map, List.mem_finRange, true_and] at hwho
      obtain ⟨p', rfl⟩ := hwho
      have hp' := hall p'
      have ha' := hi.atConsPreArr r p' ch hp'.1
      have hmono := barArrivalsIn_mono (h := s.history) (Nat.succ_le_of_lt hp'.2) r (cons g r p')
      rw [ha'.2.2] at hmono; exact hmono
    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cons, Agent.rankOf]
  exact .single ⟨_, _, ha1.2.1, ha2.2, hlt, Or.inr (Or.inl hround)⟩

private theorem hb_round_post {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s)
    {r : Fin g.R} {p₁ p₂ : Fin g.P} {ch : Fin g.C} {q : Addr}
    (hpw : (gh.cSt r p₂).passedPostWait ch) :
    HB (repHostConfigLaunch g inp w) s.history q (gh.iConsPostArr r p₁ ch) (gh.iConsPostWait r p₂ ch) := by
  have hall := hi.postWaitNeedsAllPostArr r p₂ ch hpw
  have hpa₁ := (hall p₁).1
  have hlt := (hall p₁).2
  have ha1 := hi.atConsPostArr r p₁ ch hpa₁
  have ha2 := hi.atConsPostWait r p₂ ch hpw
  have hround : RoundEdge (repHostConfigLaunch g inp w) s.history q
      (gh.iConsPostArr r p₁ ch) (gh.iConsPostWait r p₂ ch) := by
    refine ⟨gridBar r, cons g r p₁, cons g r p₂, .atomic .gpu .release, .atomic .gpu .acquire,
      rankRoster g r, 2 * ch.val + 2, trivial, ?_, rankRoster_nodup g r,
      cons_mem_rankRoster g r p₁, cons_mem_rankRoster g r p₂, rfl, by omega, hlt, ?_, ?_, ?_, ?_, ?_⟩
    · simp [repHostConfigLaunch, hostConfigLaunch, gridRoster, gridBar]
    · simp [ha1.2.1, Occurrence.event?, consBarArriveEmit]
    · simp [ha2.2, Occurrence.event?, consBarWaitEmit, rankRoster_length]
    · intro x hx ae he bump hb hc; exact bump_in_hist_bar hi hx he hb hc
    · refine ⟨ha1.2.2, fun who hwho => ?_⟩
      simp only [rankRoster, List.mem_map, List.mem_finRange, true_and] at hwho
      obtain ⟨p', rfl⟩ := hwho
      have hp' := hall p'
      have ha' := hi.atConsPostArr r p' ch hp'.1
      have hmono := barArrivalsIn_mono (h := s.history) (Nat.succ_le_of_lt hp'.2) r (cons g r p')
      rw [ha'.2.2] at hmono; exact hmono
    · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, cons, Agent.rankOf]
  exact .single ⟨_, _, ha1.2.1, ha2.2, hlt, Or.inr (Or.inl hround)⟩

private theorem hb_consPub_to_consPoll {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s)
    {r peer : Fin g.R} {ch : Fin g.C} {q : Addr}
    (hpoll : (gh.cSt r (pZero g)).passedPoll ch peer) :
    HB (repHostConfigLaunch g inp w) s.history q (gh.iConsPub peer ch) (gh.iConsPoll r ch peer) := by
  obtain ⟨hpub, hlt⟩ := hi.pollNeedsPeerPub r ch peer hpoll
  have ha1 := (hi.atConsPub peer ch hpub).2
  have ha2 := (hi.atConsPoll r ch peer hpoll).2
  have hrf : ReadsFrom s.history (gh.iConsPub peer ch) (gh.iConsPoll r ch peer)
      (.word (topkDoneCell peer.val ch.val)) := by
    refine ⟨hlt, fun m occ hm1 _ hget => ?_, by simp [Counter.IsBarrier]⟩
    cases hi.histClass m occ hget with
    | emptySeg _ _ => intro _ _ ha _; simp at ha
    | prodStore _ _ _ _ =>
      intro _ _ ha _; simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
        Set.mem_setOf_eq] at ha
      obtain ⟨_, _, _, _, h⟩ := ha; simp [topkDoneCell, gemmCell] at h
    | prodCnt _ _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, prodCounterEmit, Event.accesses, topkDoneCell, cntCell] at ha
    | prodPub _ _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, prodPublishEmit, Event.accesses, topkDoneCell, gemmDoneCell] at ha
    | prodReset _ _ _ _ => intro _ _ ha _; simp [topkDoneCell, cntCell] at ha
    | consGemmWait _ _ _ _ =>
      intro _ _ ha _; simp [Occurrence.access, consGemmWaitEmit, Event.accesses, topkDoneCell, gemmDoneCell] at ha
    | consLocalRed _ _ _ _ =>
      intro k' _ ha hw; cases k' <;> simp [AccessKind.writes, consLocalReduceWrites, topkDoneCell] at ha hw
    | consPreArr _ _ _ _ => intro _ _ ha _; simp at ha
    | consPreWait _ _ _ _ => intro _ _ ha _; simp at ha
    | consPub r' ch' _ =>
      intro k' m' ha _
      simp only [Occurrence.access, consPublishEmit, Event.accesses, List.mem_singleton,
        Prod.mk.injEq, topkDoneCell, Addr.mk.injEq, Space.global.injEq] at ha
      have hr' : r' = peer := Fin.ext ha.2.1.1.symm
      have hch' : ch' = ch := Fin.ext ha.2.1.2.2.symm
      subst hr'; subst hch'; omega
    | consPoll _ _ _ _ =>
      intro k' _ ha hw
      simp only [Occurrence.access, consPollEmit, Event.accesses, List.mem_singleton,
        Prod.mk.injEq] at ha
      rcases ha with ⟨rfl, _, _⟩; simp [AccessKind.writes] at hw
    | consPostArr _ _ _ _ => intro _ _ ha _; simp at ha
    | consPostWait _ _ _ _ => intro _ _ ha _; simp at ha
    | consAR _ _ _ _ =>
      intro k' _ ha hw; cases k' <;> simp [AccessKind.writes, consAllReduceWrites, topkDoneCell] at ha hw
  have hsync : SyncEdge .global q
      (cons g peer (pZero g), (consPublishEmit g peer ch).event)
      (cons g r (pZero g), (consPollEmit g r ch peer).event) := by
    refine ⟨.word (topkDoneCell peer.val ch.val), .atomic .sys .release, .atomic .sys .acquire,
      rfl, rfl, ?_⟩
    simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]
  exact SyncEdge.hb_of_readsFrom (l := repHostConfigLaunch g inp w) hsync
    (by simp [ha1, Occurrence.event?, consPublishEmit])
    (by simp [ha2, Occurrence.event?, consPollEmit])
    rfl hrf

private theorem hb_prodStore_to_consLocalRed {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s)
    {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K} {p : Fin g.P} {q : Addr}
    (hlr : (gh.cSt r p).passedLocalRed ch) :
    HB (repHostConfigLaunch g inp w) s.history q (gh.iProdStore r ch k) (gh.iConsLocalRed r p ch) := by
  have hgw : (gh.cSt r p).passedGemmWait ch := by
    unfold ConsStage.passedGemmWait ConsStage.passedLocalRed at *; omega
  obtain ⟨⟨k_last, hpub⟩, _⟩ := hi.gemmWaitNeedsPub r p ch hgw
  have hlast : (gh.pSt r ch k_last).isLast = true := by
    cases h : gh.pSt r ch k_last <;> simp [h, ProdStage.passedPub, ProdStage.isLast] at hpub ⊢
  have hk_cnt : (gh.pSt r ch k).passedCnt = true := hi.prodLastAllArrived r ch k_last hlast k
  have hk_store : (gh.pSt r ch k).passedStore = true := by
    cases h : gh.pSt r ch k <;> simp [h, ProdStage.passedCnt, ProdStage.passedStore] at hk_cnt ⊢
  have hkl_cnt : (gh.pSt r ch k_last).passedCnt = true := hi.prodLastAllArrived r ch k_last hlast k_last
  have h1 := hb_po (g := g) (inp := inp) (w := w) (p := q) (hi.ltStoreToCnt r ch k hk_cnt) (hi.atProdStore r ch k hk_store).2
    (hi.atProdCnt r ch k hk_cnt).2 rfl rfl
  have h2 := hb_po (g := g) (inp := inp) (w := w) (p := q) (hi.ltLastCntToPub r ch k_last hpub) (hi.atProdCnt r ch k_last hkl_cnt).2
    (hi.atProdPub r ch k_last hpub).2 rfl rfl
  have h3 := hb_prodPub_to_consGemmWait (q := q) hi hpub hgw
  have h4 := hb_po (g := g) (inp := inp) (w := w) (p := q) (hi.ltGemmWaitToLocalRed r p ch hlr) (hi.atConsGemmWait r p ch hgw).2
    (hi.atConsLocalRed r p ch hlr).2 rfl rfl
  by_cases hkeq : k = k_last
  · subst hkeq; exact h1.trans (h2.trans (h3.trans h4))
  · exact h1.trans ((hb_prodCnt_to_lastCnt hi hk_cnt hlast hkeq).trans (h2.trans (h3.trans h4)))

private theorem hb_consLocalRed_to_consAR {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s)
    {peer r : Fin g.R} {p₁ p₂ : Fin g.P} {ch : Fin g.C} {q : Addr}
    (har : (gh.cSt r p₂).passedAR ch) :
    HB (repHostConfigLaunch g inp w) s.history q (gh.iConsLocalRed peer p₁ ch) (gh.iConsAR r p₂ ch) := by
  have hpow : (gh.cSt r p₂).passedPostWait ch := by
    unfold ConsStage.passedPostWait ConsStage.passedAR at *; omega
  have hpoa0 : (gh.cSt r (pZero g)).passedPostArr ch :=
    (hi.postWaitNeedsAllPostArr r p₂ ch hpow (pZero g)).1
  have hpol : (gh.cSt r (pZero g)).passedPoll ch peer := by
    unfold ConsStage.passedPostArr ConsStage.passedPoll at *; have := peer.isLt; omega
  have hpub : (gh.cSt peer (pZero g)).passedPub ch := (hi.pollNeedsPeerPub r ch peer hpol).1
  have hpw0 : (gh.cSt peer (pZero g)).passedPreWait ch := by
    unfold ConsStage.passedPub ConsStage.passedPreWait at *; omega
  have hpa1 : (gh.cSt peer p₁).passedPreArr ch :=
    (hi.preWaitNeedsAllPreArr peer (pZero g) ch hpw0 p₁).1
  have hlr1 : (gh.cSt peer p₁).passedLocalRed ch := by
    unfold ConsStage.passedPreArr ConsStage.passedLocalRed at *; omega
  have e1 := hb_po (g := g) (inp := inp) (w := w) (p := q) (hi.ltLocalRedToPreArr peer p₁ ch hpa1)
    (hi.atConsLocalRed peer p₁ ch hlr1).2 (hi.atConsPreArr peer p₁ ch hpa1).2.1 rfl rfl
  have e2 := hb_round_pre (p₁ := p₁) (p₂ := pZero g) (q := q) hi hpw0
  have e3 := hb_po (g := g) (inp := inp) (w := w) (p := q) (hi.ltPreWaitToPub peer ch hpub)
    (hi.atConsPreWait peer (pZero g) ch hpw0).2 (hi.atConsPub peer ch hpub).2 rfl rfl
  have e4 := hb_consPub_to_consPoll (q := q) hi hpol
  have e5 := hb_po (g := g) (inp := inp) (w := w) (p := q) (hi.ltPollToPostArr r ch peer hpoa0)
    (hi.atConsPoll r ch peer hpol).2 (hi.atConsPostArr r (pZero g) ch hpoa0).2.1 rfl rfl
  have e6 := hb_round_post (p₁ := pZero g) (p₂ := p₂) (q := q) hi hpow
  have e7 := hb_po (g := g) (inp := inp) (w := w) (p := q) (hi.ltPostWaitToAR r p₂ ch har)
    (hi.atConsPostWait r p₂ ch hpow).2 (hi.atConsAR r p₂ ch har).2 rfl rfl
  exact e1.trans (e2.trans (e3.trans (e4.trans (e5.trans (e6.trans e7)))))

/-! ### Section 2: Access classification, `hostConfig_hb`, and all-schedules `DRF` (`hostConfig_drf`) -/

private inductive AddrTag where
  | gemm | cnt | gemmDone | reduce | topkDone | out | other
  deriving DecidableEq

private def addrTag (q : Addr) : AddrTag :=
  if q.region = "grouped_gemm_out" then .gemm
  else if q.region = "gemm_counter" then .cnt
  else if q.region = "gemm_done_flag" then .gemmDone
  else if q.region = "symm_reduce_buffer" then .reduce
  else if q.region = "topk_done_ptr" then .topkDone
  else if q.region = "symm_output_buffer" then .out
  else .other

private inductive AccKind (g : HostGeo) (gh : Ghost g) (i : Nat) (occ : Occurrence)
    (q : Addr) (k : AccessKind) (m : Mode) : AddrTag → Prop where
  | gemmWrite (r : Fin g.R) (t : Fin g.ntokens) (kk : Fin g.K) (ch : Fin g.C) (lc : Fin g.BN)
      (hq : q = gemmCell g r.val t.val kk.val ch.val lc.val) (hk : k = .store)
      (hi_eq : i = gh.iProdStore r ch kk) (hst : (gh.pSt r ch kk).passedStore = true) :
      AccKind g gh i occ q k m .gemm
  | gemmRead (r : Fin g.R) (t : Fin g.ntokens) (kk : Fin g.K) (ch : Fin g.C) (lc : Fin g.BN)
      (p : Fin g.P) (hown : ownerCTAOfTok g t = p)
      (hq : q = gemmCell g r.val t.val kk.val ch.val lc.val)
      (hk : k = .load) (hi_eq : i = gh.iConsLocalRed r p ch) (hst : (gh.cSt r p).passedLocalRed ch) :
      AccKind g gh i occ q k m .gemm
  | cntAtomic (r : Fin g.R) (ch : Fin g.C) (kk : Fin g.K)
      (hq : q = cntCell r.val ch.val) (ho : occ.owner = prod g r ch kk)
      (hm : m = .atomic .gpu .acqRel) (hi_eq : i = gh.iProdCnt r ch kk)
      (hst : (gh.pSt r ch kk).passedCnt = true) :
      AccKind g gh i occ q k m .cnt
  | cntReset (r : Fin g.R) (ch : Fin g.C) (kk : Fin g.K)
      (hq : q = cntCell r.val ch.val) (hi_eq : i = gh.iProdReset r ch)
      (hst : gh.pSt r ch kk = .doneLast) :
      AccKind g gh i occ q k m .cnt
  | gemmDone (r : Fin g.R) (ch : Fin g.C)
      (hq : q = gemmDoneCell r.val ch.val) (hr : occ.owner.rankOf = some r.val)
      (hm : m = .atomic .sys .release ∨ m = .atomic .gpu .acquire) :
      AccKind g gh i occ q k m .gemmDone
  | reduceWrite (r : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN)
      (p : Fin g.P) (hown : ownerCTAOfTok g t = p)
      (hq : q = reduceCell g r.val t.val ch.val lc.val) (hk : k = .store)
      (hi_eq : i = gh.iConsLocalRed r p ch) (hst : (gh.cSt r p).passedLocalRed ch) :
      AccKind g gh i occ q k m .reduce
  | reduceRead (r peer : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN)
      (p : Fin g.P) (hown : ownerCTAOfTok g t = p)
      (hq : q = reduceCell g peer.val t.val ch.val lc.val)
      (hk : k = .load) (hi_eq : i = gh.iConsAR r p ch) (hst : (gh.cSt r p).passedAR ch) :
      AccKind g gh i occ q k m .reduce
  | topkDone (r : Fin g.R) (ch : Fin g.C)
      (hq : q = topkDoneCell r.val ch.val)
      (hm : m = .atomic .sys .release ∨ m = .atomic .sys .acquire) :
      AccKind g gh i occ q k m .topkDone
  | outWrite (r : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN)
      (p : Fin g.P) (hown : ownerCTAOfTok g t = p)
      (hq : q = outCell g r.val t.val ch.val lc.val)
      (hi_eq : i = gh.iConsAR r p ch) (hst : (gh.cSt r p).passedAR ch) :
      AccKind g gh i occ q k m .out

private theorem classify_access {g : HostGeo} {gh : Ghost g} {i : Nat} {occ : Occurrence}
    {q : Addr} {k : AccessKind} {m : Mode}
    (hc : OccClass g gh i occ) (hacc : occ.access q k m) :
    AccKind g gh i occ q k m (addrTag q) := by
  cases hc with
  | emptySeg _ _ => simp at hacc
  | prodStore r ch kk hst =>
    simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
      Set.mem_setOf_eq] at hacc
    obtain ⟨_, hk, t, lc, rfl⟩ := hacc
    exact .gemmWrite r t kk ch lc rfl hk rfl hst
  | prodCnt r ch kk hst =>
    simp only [Occurrence.access, prodCounterEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact .cntAtomic r ch kk rfl (by simp [Occurrence.owner, prodCounterEmit]) rfl rfl hst
  | prodPub r ch kk _ =>
    simp only [Occurrence.access, prodPublishEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact .gemmDone r ch rfl (by simp [Occurrence.owner, prodPublishEmit, prod, Agent.rankOf])
      (Or.inl rfl)
  | prodReset r ch kk hst =>
    simp only [seg_access_simp, Set.mem_empty_iff_false, and_false, false_or,
      Set.mem_singleton_iff] at hacc
    obtain ⟨_, _, rfl⟩ := hacc
    exact .cntReset r ch kk rfl rfl hst
  | consGemmWait r p ch _ =>
    simp only [Occurrence.access, consGemmWaitEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact .gemmDone r ch rfl (by simp [Occurrence.owner, consGemmWaitEmit, cons, Agent.rankOf])
      (Or.inr rfl)
  | consLocalRed r p ch hst =>
    simp only [seg_access_simp, consLocalReduceReads, consLocalReduceWrites, Set.mem_setOf_eq] at hacc
    rcases hacc.2 with ⟨rfl, row, col, kk, hrow, hcol, rfl⟩ | ⟨hk, row, col, hrow, hcol, rfl⟩
    · obtain ⟨t, rfl, hown⟩ := (rowOwnedByCTA_rep_iff g p row).mp hrow
      obtain ⟨lc, rfl⟩ := (colActiveInChunk_rep_iff g ch col).mp hcol
      exact .gemmRead r t kk ch lc p hown rfl rfl rfl hst
    · obtain ⟨t, rfl, hown⟩ := (rowOwnedByCTA_rep_iff g p row).mp hrow
      obtain ⟨lc, rfl⟩ := (colActiveInChunk_rep_iff g ch col).mp hcol
      exact .reduceWrite r t ch lc p hown rfl hk rfl hst
  | consPreArr _ _ _ _ => simp at hacc
  | consPreWait _ _ _ _ => simp at hacc
  | consPub r ch _ =>
    simp only [Occurrence.access, consPublishEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact .topkDone r ch rfl (Or.inl rfl)
  | consPoll r ch peer _ =>
    simp only [Occurrence.access, consPollEmit, Event.accesses, List.mem_singleton,
      Prod.mk.injEq] at hacc
    rcases hacc with ⟨rfl, rfl, rfl⟩
    exact .topkDone peer ch rfl (Or.inr rfl)
  | consPostArr _ _ _ _ => simp at hacc
  | consPostWait _ _ _ _ => simp at hacc
  | consAR r p ch hst =>
    simp only [seg_access_simp, consAllReduceReads, consAllReduceWrites, Set.mem_setOf_eq] at hacc
    rcases hacc.2 with ⟨rfl, peer, row, col, hrow, hcol, rfl⟩ | ⟨_, row, col, hrow, hcol, rfl⟩
    · obtain ⟨t, rfl, hown⟩ := (rowOwnedByCTA_rep_iff g p row).mp hrow
      obtain ⟨lc, rfl⟩ := (colActiveInChunk_rep_iff g ch col).mp hcol
      exact .reduceRead r peer t ch lc p hown rfl rfl rfl hst
    · obtain ⟨t, rfl, hown⟩ := (rowOwnedByCTA_rep_iff g p row).mp hrow
      obtain ⟨lc, rfl⟩ := (colActiveInChunk_rep_iff g ch col).mp hcol
      exact .outWrite r t ch lc p hown rfl rfl hst

/-- **Zero-`CountingEdge` all-schedules `DRF` (`#1517` Part 2):**
Parametric across all `g : HostGeo` (`R ≥ 2, C ≥ 1, ntokens ≥ 1, BM ≥ 1, BN ≥ 1, K ≥ 1, P ≥ 1`)
with host tile assignment `BLOCK_SIZE_N = N_per_chunk`. -/
theorem hostConfig_drf (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    DRF (repHostConfigLaunch g inp w) init := by
  intro sched final hrun htax
  obtain ⟨gh, hi⟩ := hostInv_run hclr hrun
  obtain ⟨i, j, x, y, q, k₁, k₂, m₁, m₂, hlt, hx, hy, hacc1, hacc2, hwr, hnotAt, hnotHB⟩ := htax
  have ha1 := classify_access (hi.histClass i x hx) hacc1
  have ha2 := classify_access (hi.histClass j y hy) hacc2
  generalize htag : addrTag q = tag at ha1 ha2
  cases ha1 with
  | gemmWrite r₁ t₁ kk₁ ch₁ lc₁ hq₁ _ hi₁ _ =>
    cases ha2 with
    | gemmWrite r₂ t₂ kk₂ ch₂ lc₂ hq₂ _ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [gemmCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨_, hk, hch, _⟩ := gemmOff_inj hq₂.2.2
      subst hr; subst hk; subst hch; omega
    | gemmRead r₂ t₂ kk₂ ch₂ lc₂ p₂ _ hq₂ _ hi₂ hst₂ =>
      rw [hq₁] at hq₂; simp only [gemmCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨_, hk, hch, _⟩ := gemmOff_inj hq₂.2.2
      subst hr; subst hk; subst hch; subst hi₁; subst hi₂
      exact hnotHB (hb_prodStore_to_consLocalRed hi hst₂)
  | gemmRead r₁ t₁ kk₁ ch₁ lc₁ p₁ _ hq₁ hk₁ hi₁ hst₁ =>
    cases ha2 with
    | gemmWrite r₂ t₂ kk₂ ch₂ lc₂ hq₂ _ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [gemmCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨_, hk, hch, _⟩ := gemmOff_inj hq₂.2.2
      subst hr; subst hk; subst hch; subst hi₁; subst hi₂
      have hji := (hb_prodStore_to_consLocalRed (k := kk₁) (q := q) hi hst₁).lt
      omega
    | gemmRead _ _ _ _ _ _ _ _ hk₂ _ _ =>
      subst hk₁; subst hk₂; simp [AccessKind.writes] at hwr
  | cntAtomic r₁ ch₁ kk₁ hq₁ ho₁ hm₁ hi₁ hst₁ =>
    cases ha2 with
    | cntAtomic r₂ ch₂ kk₂ hq₂ ho₂ hm₂ _ _ =>
      rw [hq₁] at hq₂; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1; subst hr
      exact hnotAt (by rw [ho₁, ho₂, hm₁, hm₂]; simp [Mode.AtomicFor, Scope.covers, prod, Agent.rankOf])
    | cntReset r₂ ch₂ kk₂ hq₂ hi₂ hst₂ =>
      rw [hq₁] at hq₂; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1; have hch : ch₁ = ch₂ := Fin.ext hq₂.2.2
      subst hr; subst hch; subst hi₁; subst hi₂
      exact hnotHB (hb_prodCnt_to_prodReset hi hst₁ hst₂)
  | cntReset r₁ ch₁ kk₁ hq₁ hi₁ hst₁ =>
    cases ha2 with
    | cntAtomic r₂ ch₂ kk₂ hq₂ _ _ hi₂ hst₂ =>
      rw [hq₁] at hq₂; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1; have hch : ch₁ = ch₂ := Fin.ext hq₂.2.2
      subst hr; subst hch; subst hi₁; subst hi₂
      have hji := (hb_prodCnt_to_prodReset (q := q) hi hst₂ hst₁).lt
      omega
    | cntReset r₂ ch₂ _ hq₂ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [cntCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1; have hch : ch₁ = ch₂ := Fin.ext hq₂.2.2
      subst hr; subst hch; omega
  | gemmDone r₁ ch₁ hq₁ hr₁ hm₁ =>
    cases ha2 with
    | gemmDone r₂ ch₂ hq₂ hr₂ hm₂ =>
      rw [hq₁] at hq₂; simp only [gemmDoneCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1; subst hr
      exact hnotAt (by
        have hrx := Option.some.inj hr₁; have hry := Option.some.inj hr₂
        rcases hm₁ with rfl | rfl <;> rcases hm₂ with rfl | rfl <;>
          simp [Mode.AtomicFor, Scope.covers, hrx, hry])
  | reduceWrite r₁ t₁ ch₁ lc₁ p₁ hown₁ hq₁ _ hi₁ _ =>
    cases ha2 with
    | reduceWrite r₂ t₂ ch₂ lc₂ p₂ hown₂ hq₂ _ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [reduceCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨ht, hch, _⟩ := tokColOff_inj hq₂.2.2
      have ht' : t₁ = t₂ := Fin.ext ht
      have hp : p₁ = p₂ := hown₁.symm.trans (ht' ▸ hown₂)
      subst hr; subst hch; subst hp; omega
    | reduceRead r₂ peer₂ t₂ ch₂ lc₂ p₂ _ hq₂ _ hi₂ hst₂ =>
      rw [hq₁] at hq₂; simp only [reduceCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = peer₂ := Fin.ext hq₂.1
      obtain ⟨_, hch, _⟩ := tokColOff_inj hq₂.2.2
      subst hr; subst hch; subst hi₁; subst hi₂
      exact hnotHB (hb_consLocalRed_to_consAR hi hst₂)
  | reduceRead r₁ peer₁ t₁ ch₁ lc₁ p₁ _ hq₁ hk₁ hi₁ hst₁ =>
    cases ha2 with
    | reduceWrite r₂ t₂ ch₂ lc₂ p₂ _ hq₂ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [reduceCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : peer₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨_, hch, _⟩ := tokColOff_inj hq₂.2.2
      subst hr; subst hch; subst hi₁; subst hi₂
      have hji := (hb_consLocalRed_to_consAR (peer := peer₁) (p₁ := p₂) (p₂ := p₁) (q := q) hi hst₁).lt
      omega
    | reduceRead _ _ _ _ _ _ _ _ hk₂ _ _ =>
      subst hk₁; subst hk₂; simp [AccessKind.writes] at hwr
  | topkDone r₁ ch₁ hq₁ hm₁ =>
    cases ha2 with
    | topkDone _ _ _ hm₂ =>
      exact hnotAt (by
        rcases hm₁ with rfl | rfl <;> rcases hm₂ with rfl | rfl <;>
          simp [Mode.AtomicFor, Scope.covers])
  | outWrite r₁ t₁ ch₁ lc₁ p₁ hown₁ hq₁ hi₁ _ =>
    cases ha2 with
    | outWrite r₂ t₂ ch₂ lc₂ p₂ hown₂ hq₂ hi₂ _ =>
      rw [hq₁] at hq₂; simp only [outCell, Addr.mk.injEq, Space.global.injEq] at hq₂
      have hr : r₁ = r₂ := Fin.ext hq₂.1
      obtain ⟨ht, hch, _⟩ := tokColOff_inj hq₂.2.2
      have ht' : t₁ = t₂ := Fin.ext ht
      have hp : p₁ = p₂ := hown₁.symm.trans (ht' ▸ hown₂)
      subst hr; subst hch; subst hp; omega

/-- **Headline zero-`CountingEdge` Happens-Before theorem (`#1517` Part 2):**
In every reachable history of `repHostConfigLaunch g inp w` from `ClearedFlags g init`:
1. Every producer store to `gemmCell g r t k ch lc` happens-before every consumer load of that cell;
2. Every consumer local-reduce store to `reduceCell g peer t ch lc` happens-before every cross-rank
   allreduce load of that cell.
Both chains use only `PO`, `SyncEdge`, and `RoundEdge` (zero `CountingEdge`s). -/
theorem hostConfig_hb (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repHostConfigLaunch g inp w) ((repHostConfigLaunch g inp w).initial init) sched final) :
    (∀ (r : Fin g.R) (t : Fin g.ntokens) (k : Fin g.K) (ch : Fin g.C) (lc : Fin g.BN)
      (i j : Nat) (x y : Occurrence) (m₁ m₂ : Mode),
      let q := gemmCell g r.val t.val k.val ch.val lc.val
      final.history[i]? = some x → final.history[j]? = some y →
      x.access q .store m₁ → y.access q .load m₂ →
      HB (repHostConfigLaunch g inp w) final.history q i j) ∧
    (∀ (peer : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN)
      (i j : Nat) (x y : Occurrence) (m₁ m₂ : Mode),
      let q := reduceCell g peer.val t.val ch.val lc.val
      final.history[i]? = some x → final.history[j]? = some y →
      x.access q .store m₁ → y.access q .load m₂ →
      HB (repHostConfigLaunch g inp w) final.history q i j) := by
  obtain ⟨gh, hi⟩ := hostInv_run hclr hrun
  refine ⟨?_, ?_⟩
  · intro r t k ch lc i j x y m₁ m₂ q hx hy hacc1 hacc2
    have htag : addrTag q = .gemm := by simp [q, addrTag, gemmCell]
    have ha1 := classify_access (hi.histClass i x hx) hacc1
    have ha2 := classify_access (hi.histClass j y hy) hacc2
    rw [htag] at ha1 ha2
    cases ha1 with
    | gemmWrite r₁ t₁ kk₁ ch₁ lc₁ hq₁ _ hi₁ _ =>
      cases ha2 with
      | gemmRead r₂ t₂ kk₂ ch₂ lc₂ p₂ _ hq₂ _ hi₂ hst₂ =>
        rw [hq₁] at hq₂; simp only [gemmCell, Addr.mk.injEq, Space.global.injEq] at hq₂
        have hr : r₁ = r₂ := Fin.ext hq₂.1
        obtain ⟨_, hk, hch, _⟩ := gemmOff_inj hq₂.2.2
        subst hr; subst hk; subst hch; subst hi₁; subst hi₂
        exact hb_prodStore_to_consLocalRed hi hst₂
      | gemmWrite _ _ _ _ _ _ hk₂ _ _ => cases hk₂
    | gemmRead _ _ _ _ _ _ _ _ hk₁ _ _ => cases hk₁
  · intro peer t ch lc i j x y m₁ m₂ q hx hy hacc1 hacc2
    have htag : addrTag q = .reduce := by simp [q, addrTag, reduceCell]
    have ha1 := classify_access (hi.histClass i x hx) hacc1
    have ha2 := classify_access (hi.histClass j y hy) hacc2
    rw [htag] at ha1 ha2
    cases ha1 with
    | reduceWrite r₁ t₁ ch₁ lc₁ p₁ _ hq₁ _ hi₁ _ =>
      cases ha2 with
      | reduceRead r₂ peer₂ t₂ ch₂ lc₂ p₂ _ hq₂ _ hi₂ hst₂ =>
        rw [hq₁] at hq₂; simp only [reduceCell, Addr.mk.injEq, Space.global.injEq] at hq₂
        have hr : r₁ = peer₂ := Fin.ext hq₂.1
        obtain ⟨_, hch, _⟩ := tokColOff_inj hq₂.2.2
        subst hr; subst hch; subst hi₁; subst hi₂
        exact hb_consLocalRed_to_consAR hi hst₂
      | reduceWrite _ _ _ _ _ _ _ hk₂ _ _ => cases hk₂
    | reduceRead _ _ _ _ _ _ _ _ hk₁ _ _ => cases hk₁

/-! ### Section 3: `NoFault`, `Safe`, `CanCompleteFromEveryPrefix`, `ImplementsAll`, `Completes`, and BF16 Exactness -/

private theorem no_inFlight_of_inv {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s) (q : Addr) : ¬ InFlight s.trace q := by
  rintro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have hcp : 0 < s.trace.countP (fun x => decide (x.2 = .initiate t)) := by omega
  obtain ⟨⟨a, ev⟩, hmem, hev⟩ := List.countP_pos_iff.mp hcp
  have hev' : ev = .initiate t := of_decide_eq_true hev
  subst hev'
  simp only [Machine.trace, List.mem_filterMap] at hmem
  obtain ⟨occ, hocc, hfev⟩ := hmem
  obtain ⟨m, hm, hgetm⟩ := List.getElem_of_mem hocc
  have hgetm' : s.history[m]? = some occ := by simp [List.getElem?_eq_getElem hm, hgetm]
  cases hi.histClass m occ hgetm' <;>
    simp [Occurrence.event?, prodCounterEmit, prodPublishEmit, consGemmWaitEmit,
      consBarArriveEmit, consBarWaitEmit, consPublishEmit, consPollEmit] at hfev

private theorem accessible_local_global (r : Nat) (pid : List Nat) (reg : RegionName) (o : Nat) :
    AccessibleAt isSymm (.cta ⟨r, pid⟩) ⟨.global r, reg, o⟩ := by
  simp [AccessibleAt, Accessible, Agent.rankOf]

private theorem accessible_symm_global (a : Agent) (r : Nat) (reg : RegionName) (o : Nat)
    (hsym : isSymm reg = true) :
    AccessibleAt isSymm a ⟨.global r, reg, o⟩ := by
  simp [AccessibleAt, Accessible, hsym]

private theorem no_pendingFence_of_nil {s : Machine} (hnil : s.pending = []) (e : Emission) :
    ¬ PendingFence s e := by
  intro hpf
  unfold PendingFence PendingArrival at hpf
  rcases hpf with ⟨_, hmem, _⟩ | ⟨_, _, hmem, _⟩ <;> simp [hnil] at hmem

private theorem mk_seg_step {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)} {a : Agent} {pc : PC g}
    (hi : HostInv g inp w init gh s)
    (hpc : s.pc a = some (.ready pc))
    (hown : (((repHostConfigLaunch g inp w).program a).segment pc).agent = a)
    (hacc : ∀ p, p ∈ (((repHostConfigLaunch g inp w).program a).segment pc).reads s.mem ∪
        (((repHostConfigLaunch g inp w).program a).segment pc).writes s.mem →
      AccessibleAt isSymm a p)
    (hrun : ∃ mem', (((repHostConfigLaunch g inp w).program a).segment pc).run s.mem = some mem') :
    ∃ next, step (repHostConfigLaunch g inp w) s (.agent a) next := by
  obtain ⟨mem', hmem'⟩ := hrun
  exact ⟨_, step.segment hpc rfl hown (fun p hp => ⟨hacc p hp, no_inFlight_of_inv hi p⟩) hmem'⟩

private theorem mk_update_step {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)} {a : Agent}
    {p : Addr} {m : Mode} {f : MemCell → MemCell} {cont : List (Option MemCell) → PC g}
    (hi : HostInv g inp w init gh s)
    (hpc : s.pc a = some (.waiting ⟨a, .access .update p m, .update f⟩ [] cont))
    (hacc : AccessibleAt isSymm a p) :
    ∃ next, step (repHostConfigLaunch g inp w) s (.agent a) next := by
  have hwithin : ∀ x ∈ ([⟨a, .access .update p m, .update f⟩] : List Emission), x.actor.within a := by
    intro x hx; simp only [List.mem_singleton] at hx; subst hx
    cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  have hfire : FireGroup (repHostConfigLaunch g inp w) a s.toMachine
      [⟨a, .access .update p m, .update f⟩] _ [some (s.mem.cell p)] :=
    .cons (by intro k q mo hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact hacc)
      (fun _ q _ _ => no_inFlight_of_inv hi q)
      (no_pendingFence_of_nil hi.pendingNil _)
      (.update a p m f) (.nil _)
  exact ⟨_, step.fire hpc hwithin hfire⟩

private theorem mk_store_step {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)} {a : Agent}
    {p : Addr} {m : Mode} {v : MemCell} {cont : List (Option MemCell) → PC g}
    (hi : HostInv g inp w init gh s)
    (hpc : s.pc a = some (.waiting ⟨a, .access .store p m, .store v⟩ [] cont))
    (hacc : AccessibleAt isSymm a p) :
    ∃ next, step (repHostConfigLaunch g inp w) s (.agent a) next := by
  have hwithin : ∀ x ∈ ([⟨a, .access .store p m, .store v⟩] : List Emission), x.actor.within a := by
    intro x hx; simp only [List.mem_singleton] at hx; subst hx
    cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  have hfire : FireGroup (repHostConfigLaunch g inp w) a s.toMachine
      [⟨a, .access .store p m, .store v⟩] _ [none] :=
    .cons (by intro k q mo hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact hacc)
      (fun _ q _ _ => no_inFlight_of_inv hi q)
      (no_pendingFence_of_nil hi.pendingNil _)
      (.store a p m v) (.nil _)
  exact ⟨_, step.fire hpc hwithin hfire⟩

private theorem mk_bump_step {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)} {a : Agent}
    {b : Bump} {cont : List (Option MemCell) → PC g} {old : Nat}
    (hi : HostInv g inp w init gh s)
    (hpc : s.pc a = some (.waiting ⟨a, .bump b, .noValue⟩ [] cont))
    (hacc : Event.AccessibleBy isSymm a (.bump b))
    (hread : b.op = .add → s.toMachine.count? (repHostConfigLaunch g inp w).initialCount b.counter = some old) :
    ∃ next, step (repHostConfigLaunch g inp w) s (.agent a) next := by
  have hwithin : ∀ x ∈ ([⟨a, .bump b, .noValue⟩] : List Emission), x.actor.within a := by
    intro x hx; simp only [List.mem_singleton] at hx; subst hx
    cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  have hfire : FireGroup (repHostConfigLaunch g inp w) a s.toMachine [⟨a, .bump b, .noValue⟩] _ _ :=
    .cons hacc (fun _ q _ _ => no_inFlight_of_inv hi q) (no_pendingFence_of_nil hi.pendingNil _)
      (.bump a b old hread) (.nil _)
  exact ⟨_, step.fire hpc hwithin hfire⟩

private theorem mk_wait_step_or_blocked {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)} {a : Agent}
    {c : Counter} {cmp : Cmp} {n : Nat} {m : Mode} {cont : List (Option MemCell) → PC g} {old : Nat}
    (hi : HostInv g inp w init gh s)
    (hpc : s.pc a = some (.waiting ⟨a, .wait c cmp n m, .noValue⟩ [] cont))
    (hacc : Event.AccessibleBy isSymm a (.wait c cmp n m))
    (hread : s.toMachine.count? (repHostConfigLaunch g inp w).initialCount c = some old) :
    (∃ next, step (repHostConfigLaunch g inp w) s (.agent a) next) ∨
    ((∀ x ∈ ([⟨a, .wait c cmp n m, .noValue⟩] : List Emission), x.actor.within a) ∧
     BlockedGroup (repHostConfigLaunch g inp w) a s.toMachine [⟨a, .wait c cmp n m, .noValue⟩]) := by
  have hwithin : ∀ x ∈ ([⟨a, .wait c cmp n m, .noValue⟩] : List Emission), x.actor.within a := by
    intro x hx; simp only [List.mem_singleton] at hx; subst hx
    cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  by_cases hh : cmp.holds old n
  · left
    have hfire : FireGroup (repHostConfigLaunch g inp w) a s.toMachine [⟨a, .wait c cmp n m, .noValue⟩] _ _ :=
      .cons hacc (fun _ q _ _ => no_inFlight_of_inv hi q) (no_pendingFence_of_nil hi.pendingNil _)
        (.wait a c cmp n m old hread hh) (.nil _)
    exact ⟨_, step.fire hpc hwithin hfire⟩
  · right
    exact ⟨hwithin, [], ⟨a, .wait c cmp n m, .noValue⟩, [], s.toMachine, [], rfl, .nil _,
      ⟨hacc, fun _ q _ _ => no_inFlight_of_inv hi q, Or.inr ⟨c, cmp, n, m, old, rfl, rfl, hread, hh⟩⟩⟩

private theorem prod_step_exists {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s) (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K)
    (hrem : 0 < (gh.pSt r ch k).rem) :
    ∃ next, step (repHostConfigLaunch g inp w) s (.agent (prod g r ch k)) next := by
  have hAt := hi.prodAt r ch k
  cases hpst : gh.pSt r ch k with
  | storeReady =>
    rw [hpst] at hAt
    cases hpc : s.pc (prod g r ch k) with
    | none => simp [hpc, ProdAt] at hAt
    | some cur =>
      cases cur with
      | waiting _ _ _ => simp [hpc, ProdAt] at hAt
      | ready pc =>
        cases pc <;> simp [hpc, ProdAt] at hAt; rw [hAt] at hpc
        refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_prod, prodProg, prodStoreSeg]) ?_
          (by simp [repHostConfigLaunch, program_prod, prodProg, prodStoreSeg])
        intro q hq
        simp only [repHostConfigLaunch, program_prod, prodProg, ↓reduceIte, prodStoreSeg,
          Set.empty_union, Set.mem_setOf_eq] at hq
        obtain ⟨t, lc, rfl⟩ := hq
        exact accessible_local_global r.val [g.P + ch.val * g.K + k.val] "grouped_gemm_out" _
  | cntWait =>
    rw [hpst] at hAt
    cases hpc : s.pc (prod g r ch k) with
    | none => simp [hpc, ProdAt] at hAt
    | some cur =>
      cases cur with
      | ready _ => simp [hpc, ProdAt] at hAt
      | waiting h t cont =>
        cases t with
        | cons _ _ => simp [hpc, ProdAt] at hAt
        | nil =>
          simp only [hpc, ProdAt] at hAt; rcases hAt with ⟨rfl, rfl⟩
          exact mk_update_step hi hpc (accessible_local_global r.val _ "gemm_counter" ch.val)
  | pubReady =>
    rw [hpst] at hAt
    cases hpc : s.pc (prod g r ch k) with
    | none => simp [hpc, ProdAt] at hAt
    | some cur =>
      cases cur with
      | waiting _ _ _ => simp [hpc, ProdAt] at hAt
      | ready pc =>
        cases pc <;> simp [hpc, ProdAt] at hAt; rw [hAt] at hpc
        refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_prod, prodProg, emptySeg]) ?_
          (by simp [repHostConfigLaunch, program_prod, prodProg, emptySeg])
        intro q hq; simp [repHostConfigLaunch, program_prod, prodProg, emptySeg] at hq
  | pubWait =>
    rw [hpst] at hAt
    cases hpc : s.pc (prod g r ch k) with
    | none => simp [hpc, ProdAt] at hAt
    | some cur =>
      cases cur with
      | ready _ => simp [hpc, ProdAt] at hAt
      | waiting h t cont =>
        cases t with
        | cons _ _ => simp [hpc, ProdAt] at hAt
        | nil =>
          simp only [hpc, ProdAt] at hAt; rcases hAt with ⟨rfl, rfl⟩
          exact mk_update_step hi hpc (accessible_local_global r.val _ "gemm_done_flag" ch.val)
  | resetReady =>
    rw [hpst] at hAt
    cases hpc : s.pc (prod g r ch k) with
    | none => simp [hpc, ProdAt] at hAt
    | some cur =>
      cases cur with
      | waiting _ _ _ => simp [hpc, ProdAt] at hAt
      | ready pc =>
        cases pc <;> simp [hpc, ProdAt] at hAt; rw [hAt] at hpc
        refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_prod, prodProg, prodResetSeg]) ?_
          (by simp [repHostConfigLaunch, program_prod, prodProg, prodResetSeg])
        intro q hq
        simp only [repHostConfigLaunch, program_prod, prodProg, ↓reduceIte, prodResetSeg,
          Set.empty_union, Set.mem_singleton_iff] at hq
        subst hq; exact accessible_local_global r.val _ "gemm_counter" ch.val
  | doneWait =>
    rw [hpst] at hAt
    cases hpc : s.pc (prod g r ch k) with
    | none => simp [hpc, ProdAt] at hAt
    | some cur =>
      cases cur with
      | waiting _ _ _ => simp [hpc, ProdAt] at hAt
      | ready pc =>
        cases pc <;> simp [hpc, ProdAt] at hAt
        refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_prod, prodProg, emptySeg]) ?_
          (by simp [repHostConfigLaunch, program_prod, prodProg, emptySeg])
        intro q hq; simp [repHostConfigLaunch, program_prod, prodProg, emptySeg] at hq
  | doneNonLast | doneLast => simp [hpst, ProdStage.rem] at hrem

private theorem cons_step_or_blocked {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s) (r : Fin g.R) (p : Fin g.P) {cur : Cursor (PC g)}
    (hpc : s.pc (cons g r p) = some cur) :
    (∃ next, step (repHostConfigLaunch g inp w) s (.agent (cons g r p)) next) ∨
    match cur with
    | .ready _ => False
    | .waiting h t _ => (∀ x ∈ h :: t, x.actor.within (cons g r p)) ∧
        BlockedGroup (repHostConfigLaunch g inp w) (cons g r p) s.toMachine (h :: t) := by
  have hAt := hi.consAt r p; rw [hpc] at hAt
  cases hcst : gh.cSt r p with
  | initReady =>
    left; rw [hcst] at hAt; cases cur with
    | waiting _ _ _ => simp [ConsAt] at hAt
    | ready pc =>
      cases pc <;> simp [ConsAt] at hAt; subst hAt
      refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg]) ?_
        (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg])
      intro q hq; simp [repHostConfigLaunch, program_cons, consProg, emptySeg] at hq
  | gemmWait ch =>
    rw [hcst] at hAt; cases cur with
    | ready _ => simp [ConsAt] at hAt
    | waiting h t cont =>
      cases t with
      | cons _ _ => simp [ConsAt] at hAt
      | nil =>
        rcases hAt with ⟨rfl, rfl⟩
        have hgd := hi.gemmDoneVal r ch
        have hcnt : s.toMachine.count? (repHostConfigLaunch g inp w).initialCount
            (.word (gemmDoneCell r.val ch.val)) =
            some (if ∃ k', (gh.pSt r ch k').passedPub = true then 1 else 0) := by
          simp [Machine.count?, hgd]; split_ifs <;> rfl
        exact mk_wait_step_or_blocked hi hpc
          (by intro _ q _ hm; simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
              exact accessible_local_global r.val [p.val] "gemm_done_flag" ch.val) hcnt
  | localRed ch =>
    left; rw [hcst] at hAt; cases cur with
    | waiting _ _ _ => simp [ConsAt] at hAt
    | ready pc =>
      cases pc <;> simp [ConsAt] at hAt; subst hAt
      refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_cons, consProg, consLocalReduceSeg]) ?_
        (by simp [repHostConfigLaunch, program_cons, consProg, consLocalReduceSeg])
      intro q hq
      simp only [repHostConfigLaunch, program_cons, consProg, consLocalReduceSeg,
        consLocalReduceReads, consLocalReduceWrites, Set.mem_union, Set.mem_setOf_eq] at hq
      rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
      · exact accessible_local_global r.val [p.val] "grouped_gemm_out" _
      · exact accessible_local_global r.val [p.val] "symm_reduce_buffer" _
  | preArr ch =>
    left; rw [hcst] at hAt; cases cur with
    | ready _ => simp [ConsAt] at hAt
    | waiting h t cont =>
      cases t with
      | cons _ _ => simp [ConsAt] at hAt
      | nil =>
        rcases hAt with ⟨rfl, rfl⟩
        exact mk_bump_step hi hpc
          (by intro _ q _ hm; simp [Event.accesses, gridBar, Bump.accesses] at hm)
          (fun _ => rfl)
  | preWaitReady ch =>
    left; rw [hcst] at hAt; cases cur with
    | waiting _ _ _ => simp [ConsAt] at hAt
    | ready pc =>
      cases pc <;> simp [ConsAt] at hAt; subst hAt
      refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg]) ?_
        (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg])
      intro q hq; simp [repHostConfigLaunch, program_cons, consProg, emptySeg] at hq
  | preWait ch =>
    rw [hcst] at hAt; cases cur with
    | ready _ => simp [ConsAt] at hAt
    | waiting h t cont =>
      cases t with
      | cons _ _ => simp [ConsAt] at hAt
      | nil =>
        rcases hAt with ⟨rfl, rfl⟩
        exact mk_wait_step_or_blocked hi hpc
          (by intro _ q _ hm; simp [Event.accesses, gridBar] at hm) rfl
  | pubReady ch =>
    left; rw [hcst] at hAt; cases cur with
    | waiting _ _ _ => simp [ConsAt] at hAt
    | ready pc =>
      cases pc <;> simp [ConsAt] at hAt; rcases hAt with ⟨rfl, _⟩
      refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg]) ?_
        (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg])
      intro q hq; simp [repHostConfigLaunch, program_cons, consProg, emptySeg] at hq
  | pub ch =>
    left; rw [hcst] at hAt; cases cur with
    | ready _ => simp [ConsAt] at hAt
    | waiting h t cont =>
      cases t with
      | cons _ _ => simp [ConsAt] at hAt
      | nil =>
        rcases hAt with ⟨hp0, rfl, rfl⟩; subst hp0
        exact mk_store_step hi hpc (accessible_symm_global _ r.val "topk_done_ptr" ch.val rfl)
  | pollReady ch peer =>
    left; rw [hcst] at hAt; cases cur with
    | waiting _ _ _ => simp [ConsAt] at hAt
    | ready pc =>
      cases pc <;> simp [ConsAt] at hAt; rcases hAt with ⟨rfl, rfl, _⟩
      refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg]) ?_
        (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg])
      intro q hq; simp [repHostConfigLaunch, program_cons, consProg, emptySeg] at hq
  | poll ch peer =>
    rw [hcst] at hAt; cases cur with
    | ready _ => simp [ConsAt] at hAt
    | waiting h t cont =>
      cases t with
      | cons _ _ => simp [ConsAt] at hAt
      | nil =>
        rcases hAt with ⟨hp0, rfl, rfl⟩; subst hp0
        have htd := hi.topkDoneVal peer ch
        have hcnt : s.toMachine.count? (repHostConfigLaunch g inp w).initialCount
            (.word (topkDoneCell peer.val ch.val)) =
            some (if (gh.cSt peer (pZero g)).passedPub ch then 1 else 0) := by
          simp [Machine.count?, htd]; split_ifs <;> rfl
        exact mk_wait_step_or_blocked hi hpc
          (by intro _ q _ hm; simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
              exact accessible_symm_global _ peer.val "topk_done_ptr" ch.val rfl) hcnt
  | postArrReady ch =>
    left; rw [hcst] at hAt; cases cur with
    | waiting _ _ _ => simp [ConsAt] at hAt
    | ready pc =>
      cases pc <;> simp [ConsAt] at hAt; subst hAt
      refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg]) ?_
        (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg])
      intro q hq; simp [repHostConfigLaunch, program_cons, consProg, emptySeg] at hq
  | postArr ch =>
    left; rw [hcst] at hAt; cases cur with
    | ready _ => simp [ConsAt] at hAt
    | waiting h t cont =>
      cases t with
      | cons _ _ => simp [ConsAt] at hAt
      | nil =>
        rcases hAt with ⟨rfl, rfl⟩
        exact mk_bump_step hi hpc
          (by intro _ q _ hm; simp [Event.accesses, gridBar, Bump.accesses] at hm)
          (fun _ => rfl)
  | postWaitReady ch =>
    left; rw [hcst] at hAt; cases cur with
    | waiting _ _ _ => simp [ConsAt] at hAt
    | ready pc =>
      cases pc <;> simp [ConsAt] at hAt; subst hAt
      refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg]) ?_
        (by simp [repHostConfigLaunch, program_cons, consProg, emptySeg])
      intro q hq; simp [repHostConfigLaunch, program_cons, consProg, emptySeg] at hq
  | postWait ch =>
    rw [hcst] at hAt; cases cur with
    | ready _ => simp [ConsAt] at hAt
    | waiting h t cont =>
      cases t with
      | cons _ _ => simp [ConsAt] at hAt
      | nil =>
        rcases hAt with ⟨rfl, rfl⟩
        exact mk_wait_step_or_blocked hi hpc
          (by intro _ q _ hm; simp [Event.accesses, gridBar] at hm) rfl
  | arReady ch =>
    left; rw [hcst] at hAt; cases cur with
    | waiting _ _ _ => simp [ConsAt] at hAt
    | ready pc =>
      cases pc <;> simp [ConsAt] at hAt; subst hAt
      refine mk_seg_step hi hpc (by simp [repHostConfigLaunch, program_cons, consProg, consAllReduceSeg]) ?_
        (by simp [repHostConfigLaunch, program_cons, consProg, consAllReduceSeg])
      intro q hq
      simp only [repHostConfigLaunch, program_cons, consProg, consAllReduceSeg,
        consAllReduceReads, consAllReduceWrites, Set.mem_union, Set.mem_setOf_eq] at hq
      rcases hq with ⟨peer, _, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
      · exact accessible_symm_global _ peer.val "symm_reduce_buffer" _ rfl
      · exact accessible_local_global r.val [p.val] "symm_output_buffer" _
  | done => rw [hcst] at hAt; simp [ConsAt] at hAt

/-- **Headline `¬ Fault` theorem (`#1517` Part 2):** No reachable state faults. -/
theorem hostConfig_no_fault (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    ∀ sched final, Run (repHostConfigLaunch g inp w)
      ((repHostConfigLaunch g inp w).initial init) sched final →
      ¬ Fault (repHostConfigLaunch g inp w) final := by
  intro sched final hrun hflt
  obtain ⟨gh, hi⟩ := hostInv_run hclr hrun
  rcases hflt with ⟨a, cur, hpc, hno, hbad⟩ | ⟨o, ho, _⟩
  · cases hdec : decodeAgent g a with
    | none => simp [hi.otherNone a hdec] at hpc
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
      · have ha := (decodeAgent_eq_inl_iff g a r p).mp hdec; subst ha
        rcases cons_step_or_blocked hi r p hpc with hstep | hblk
        · exact hno hstep
        · cases cur with
          | ready _ => exact hblk
          | waiting _ _ _ => exact hbad hblk
      · have ha := (decodeAgent_eq_inr_iff g a r ch k).mp hdec; subst ha
        have hrem : 0 < (gh.pSt r ch k).rem := by
          have hAt := hi.prodAt r ch k; rw [hpc] at hAt
          cases hst : gh.pSt r ch k <;> simp [hst, ProdAt, ProdStage.rem] at hAt ⊢
        exact hno (prod_step_exists hi r ch k hrem)
  · simp [hi.pendingNil] at ho

/-- **Headline `Safe` judgment (`SoundLaunch ∧ DRF ∧ ∀ reachable, ¬ Fault`).** -/
theorem hostConfig_safe (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    Safe (repHostConfigLaunch g inp w) init :=
  ⟨hostConfig_sound g inp w, hostConfig_drf g inp w hclr, hostConfig_no_fault g inp w hclr⟩

/-! #### Progress (`CanCompleteFromEveryPrefix`, `hostConfig_post`, `ImplementsAll`, `Completes`) -/

private def ghostMeasure {g : HostGeo} (gh : Ghost g) : Nat :=
  (∑ r : Fin g.R, ∑ ch : Fin g.C, ∑ k : Fin g.K, (gh.pSt r ch k).rem) +
  (∑ r : Fin g.R, ∑ p : Fin g.P, ((ConsStage.done (g := g)).rank - (gh.cSt r p).rank))

private theorem sum_lt_of_point_lt {α : Type} [Fintype α] (f f' : α → Nat)
    (hle : ∀ a, f' a ≤ f a) {a₀ : α} (hlt : f' a₀ < f a₀) :
    (∑ a, f' a) < ∑ a, f a :=
  Finset.sum_lt_sum (fun a _ => hle a) ⟨a₀, Finset.mem_univ a₀, hlt⟩

private theorem prodAt_rem_eq_of_eq {g : HostGeo} {r : Fin g.R} {ch : Fin g.C} {k : Fin g.K}
    {cur : Option (Cursor (PC g))} {st1 st2 : ProdStage}
    (h1 : ProdAt g r ch k cur st1) (h2 : ProdAt g r ch k cur st2) :
    st1.rem = st2.rem := by
  cases cur with
  | none => cases st1 <;> cases st2 <;> simp [ProdAt, ProdStage.rem] at h1 h2 ⊢
  | some c =>
    cases c with
    | ready pc =>
      cases pc <;> cases st1 <;> cases st2 <;> simp [ProdAt, ProdStage.rem] at h1 h2 ⊢
    | waiting h t cont =>
      cases t with
      | cons _ _ => cases st1 <;> simp [ProdAt] at h1
      | nil =>
        cases st1 <;> simp [ProdAt] at h1
        · rcases h1 with ⟨rfl, _⟩
          cases st2 <;> simp [ProdAt, ProdStage.rem, prodCounterEmit, prodPublishEmit, cntCell, gemmDoneCell] at h2 ⊢
        · rcases h1 with ⟨rfl, _⟩
          cases st2 <;> simp [ProdAt, ProdStage.rem, prodCounterEmit, prodPublishEmit, cntCell, gemmDoneCell] at h2 ⊢

private theorem consAt_rank_eq_of_eq {g : HostGeo} {r : Fin g.R} {p : Fin g.P}
    {cur : Option (Cursor (PC g))} {st1 st2 : ConsStage g}
    (h1 : ConsAt g r p cur st1) (h2 : ConsAt g r p cur st2) :
    st1.rank = st2.rank := by
  cases cur with
  | none => cases st1 <;> cases st2 <;> simp [ConsAt, ConsStage.rank] at h1 h2 ⊢
  | some c =>
    cases c with
    | ready pc =>
      cases pc with
      | consGemmWait ch =>
        cases st1 <;> simp [ConsAt] at h1; cases st2 <;> simp [ConsAt] at h2; rfl
      | consLocalReduce ch =>
        cases st1 <;> simp [ConsAt] at h1; cases st2 <;> simp [ConsAt] at h2
        subst h1; subst h2; rfl
      | consPreWait ch =>
        cases st1 <;> simp [ConsAt] at h1; cases st2 <;> simp [ConsAt] at h2
        subst h1; subst h2; rfl
      | consPublish ch =>
        cases st1 <;> simp [ConsAt] at h1; cases st2 <;> simp [ConsAt] at h2
        rcases h1 with ⟨rfl, _⟩; rcases h2 with ⟨rfl, _⟩; rfl
      | consPoll ch peer =>
        cases st1 <;> simp [ConsAt] at h1; cases st2 <;> simp [ConsAt] at h2
        rcases h1 with ⟨rfl, rfl, _⟩; rcases h2 with ⟨rfl, rfl, _⟩; rfl
      | consPostArrive ch =>
        cases st1 <;> simp [ConsAt] at h1; cases st2 <;> simp [ConsAt] at h2
        subst h1; subst h2; rfl
      | consPostWait ch =>
        cases st1 <;> simp [ConsAt] at h1; cases st2 <;> simp [ConsAt] at h2
        subst h1; subst h2; rfl
      | consAllReduce ch =>
        cases st1 <;> simp [ConsAt] at h1; cases st2 <;> simp [ConsAt] at h2
        subst h1; subst h2; rfl
      | prodStore _ | prodPublish _ | prodReset _ | prodDone =>
        cases st1 <;> simp [ConsAt] at h1
    | waiting h t cont =>
      cases t with
      | cons _ _ => cases st1 <;> simp [ConsAt] at h1
      | nil =>
        cases st1 with
        | gemmWait ch1 =>
          simp only [ConsAt] at h1; rcases h1 with ⟨rfl, rfl⟩
          cases st2 <;> simp [ConsAt, consGemmWaitEmit, consBarArriveEmit, consBarWaitEmit,
            consPublishEmit, consPollEmit, gemmDoneCell, topkDoneCell, gridBar] at h2
          rcases h2 with ⟨h2a, _⟩
          rw [Fin.ext h2a]
        | preArr ch1 =>
          simp only [ConsAt] at h1; rcases h1 with ⟨rfl, rfl⟩
          cases st2 <;> simp [ConsAt, consGemmWaitEmit, consBarArriveEmit, consBarWaitEmit,
            consPublishEmit, consPollEmit, gemmDoneCell, topkDoneCell, gridBar] at h2
          · have hfn := congrArg (fun f => f []) h2
            simp at hfn; rw [hfn]
          · have hfn := congrArg (fun f => f []) h2; simp at hfn
        | preWait ch1 =>
          simp only [ConsAt] at h1; rcases h1 with ⟨rfl, rfl⟩
          cases st2 <;> simp [ConsAt, consGemmWaitEmit, consBarArriveEmit, consBarWaitEmit,
            consPublishEmit, consPollEmit, gemmDoneCell, topkDoneCell, gridBar] at h2
          · rcases h2 with ⟨h2a, _⟩
            rcases h2a with h2a | h0
            · rw [Fin.ext h2a]
            · have := g.hP; omega
          · rcases h2 with ⟨h2a, _⟩
            have := g.hP; omega
        | pub ch1 =>
          simp only [ConsAt] at h1; rcases h1 with ⟨_, rfl, rfl⟩
          cases st2 <;> simp [ConsAt, consGemmWaitEmit, consBarArriveEmit, consBarWaitEmit,
            consPublishEmit, consPollEmit, gemmDoneCell, topkDoneCell, gridBar] at h2
          rcases h2 with ⟨_, h2a, _⟩
          have : ch1 = _ := Fin.ext h2a; rw [this]
        | poll ch1 peer1 =>
          simp only [ConsAt] at h1; rcases h1 with ⟨_, rfl, rfl⟩
          cases st2 <;> simp [ConsAt, consGemmWaitEmit, consBarArriveEmit, consBarWaitEmit,
            consPublishEmit, consPollEmit, gemmDoneCell, topkDoneCell, gridBar] at h2
          rcases h2 with ⟨_, ⟨hpeer, hch⟩, _⟩
          have : ch1 = _ := Fin.ext hch
          have : peer1 = _ := Fin.ext hpeer
          subst_vars; rfl
        | postArr ch1 =>
          simp only [ConsAt] at h1; rcases h1 with ⟨rfl, rfl⟩
          cases st2 <;> simp [ConsAt, consGemmWaitEmit, consBarArriveEmit, consBarWaitEmit,
            consPublishEmit, consPollEmit, gemmDoneCell, topkDoneCell, gridBar] at h2
          · have hfn := congrArg (fun f => f []) h2; simp at hfn
          · have hfn := congrArg (fun f => f []) h2; simp at hfn; rw [hfn]
        | postWait ch1 =>
          simp only [ConsAt] at h1; rcases h1 with ⟨rfl, rfl⟩
          cases st2 <;> simp [ConsAt, consGemmWaitEmit, consBarArriveEmit, consBarWaitEmit,
            consPublishEmit, consPollEmit, gemmDoneCell, topkDoneCell, gridBar] at h2
          · rcases h2 with ⟨h2a, _⟩
            have := g.hP; omega
          · rcases h2 with ⟨h2a, _⟩
            rcases h2a with h2a | h0
            · rw [Fin.ext h2a]
            · have := g.hP; omega
        | initReady | localRed _ | preWaitReady _ | pubReady _ | pollReady _ _
        | postArrReady _ | postWaitReady _ | arReady _ | done =>
          simp [ConsAt] at h1

private theorem prod_step_decreases {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s) (r₀ : Fin g.R) (ch₀ : Fin g.C) (k₀ : Fin g.K)
    (hrem : 0 < (gh.pSt r₀ ch₀ k₀).rem) :
    ∃ next gh', step (repHostConfigLaunch g inp w) s (.agent (prod g r₀ ch₀ k₀)) next ∧
      HostInv g inp w init gh' next ∧ ghostMeasure gh' < ghostMeasure gh := by
  obtain ⟨next, hstep⟩ := prod_step_exists hi r₀ ch₀ k₀ hrem
  obtain ⟨gh', hi'⟩ := hostInv_step hi hstep
  have hcons_eq : ∀ r p, (gh'.cSt r p).rank = (gh.cSt r p).rank := by
    intro r p
    have hpc : next.pc (cons g r p) = s.pc (cons g r p) := by
      cases hstep with
      | segment _ _ _ _ _ => exact Function.update_of_ne (Ne.symm (prod_ne_cons r₀ ch₀ k₀ r p)) _ _
      | fire _ _ _ => exact Function.update_of_ne (Ne.symm (prod_ne_cons r₀ ch₀ k₀ r p)) _ _
    exact consAt_rank_eq_of_eq (hpc ▸ hi'.consAt r p) (hi.consAt r p)
  have hprod_other : ∀ r ch k, ¬ (r = r₀ ∧ ch = ch₀ ∧ k = k₀) → (gh'.pSt r ch k).rem = (gh.pSt r ch k).rem := by
    intro r ch k hne
    have hpc : next.pc (prod g r ch k) = s.pc (prod g r ch k) := by
      cases hstep with
      | segment _ _ _ _ _ => exact Function.update_of_ne (fun h => hne (prod_inj h)) _ _
      | fire _ _ _ => exact Function.update_of_ne (fun h => hne (prod_inj h)) _ _
    exact prodAt_rem_eq_of_eq (hpc ▸ hi'.prodAt r ch k) (hi.prodAt r ch k)
  have hprod_lt : (gh'.pSt r₀ ch₀ k₀).rem < (gh.pSt r₀ ch₀ k₀).rem := by
    have h1 := hi.prodAt r₀ ch₀ k₀; have h2 := hi'.prodAt r₀ ch₀ k₀
    cases hstep with
    | @segment _ pc _ _ hpc _ _ _ _ =>
      rw [hpc] at h1; simp only [Function.update_self, repHostConfigLaunch, program_prod] at h2
      cases hst1 : gh.pSt r₀ ch₀ k₀ with
      | storeReady =>
        rw [hst1] at h1; cases pc <;> simp [ProdAt] at h1
        rw [h1] at h2; simp only [prodProg, ↓reduceIte, repCfg, Next.cursor] at h2
        cases hst2 : gh'.pSt r₀ ch₀ k₀ <;> rw [hst2] at h2 <;>
          simp [ProdAt, ProdStage.rem, prodCounterEmit, prodPublishEmit, cntCell, gemmDoneCell] at h2 ⊢
      | pubReady =>
        rw [hst1] at h1; cases pc <;> simp [ProdAt] at h1
        rw [h1] at h2; simp only [prodProg, ↓reduceIte, repCfg, Next.cursor] at h2
        cases hst2 : gh'.pSt r₀ ch₀ k₀ <;> rw [hst2] at h2 <;>
          simp [ProdAt, ProdStage.rem, prodCounterEmit, prodPublishEmit, cntCell, gemmDoneCell] at h2 ⊢
      | resetReady =>
        rw [hst1] at h1; cases pc <;> simp [ProdAt] at h1
        rw [h1] at h2; simp only [prodProg, ↓reduceIte, repCfg, Next.cursor] at h2
        cases hst2 : gh'.pSt r₀ ch₀ k₀ <;> rw [hst2] at h2 <;> simp [ProdAt, ProdStage.rem] at h2 ⊢
      | doneWait =>
        rw [hst1] at h1; cases pc <;> simp [ProdAt] at h1
        simp only [prodProg, Next.cursor] at h2
        cases hst2 : gh'.pSt r₀ ch₀ k₀ <;> rw [hst2] at h2 <;> simp [ProdAt, ProdStage.rem] at h2 ⊢
      | cntWait | pubWait | doneNonLast | doneLast =>
        rw [hst1] at h1; simp [ProdAt] at h1
    | @fire _ h t cont _ values hpc _ hfire =>
      rw [hpc] at h1; simp only [Function.update_self] at h2
      cases t with
      | cons _ _ => cases hst1 : gh.pSt r₀ ch₀ k₀ <;> rw [hst1] at h1 <;> simp [ProdAt] at h1
      | nil =>
        cases hst1 : gh.pSt r₀ ch₀ k₀ with
        | cntWait =>
          rw [hst1] at h1; rcases h1 with ⟨rfl, rfl⟩
          cases hst2 : gh'.pSt r₀ ch₀ k₀ with
          | storeReady | cntWait | pubWait | resetReady | doneNonLast | doneLast =>
            rw [hst2] at h2
            cases hhead : values.head? with
            | none => simp [ProdAt, hhead] at h2
            | some opt =>
              cases opt with
              | none => simp [ProdAt, hhead] at h2
              | some c =>
                by_cases hc : c.readAs .nat = some (g.K - 1) <;> simp [ProdAt, hhead, hc] at h2
          | pubReady | doneWait => simp [ProdStage.rem]
        | pubWait =>
          rw [hst1] at h1; rcases h1 with ⟨rfl, rfl⟩
          cases hst2 : gh'.pSt r₀ ch₀ k₀ <;> rw [hst2] at h2 <;> simp [ProdAt, ProdStage.rem] at h2 ⊢
        | storeReady | pubReady | resetReady | doneWait | doneNonLast | doneLast =>
          rw [hst1] at h1; simp [ProdAt] at h1
  refine ⟨next, gh', hstep, hi', ?_⟩
  unfold ghostMeasure
  have hsum2 : (∑ r : Fin g.R, ∑ p : Fin g.P, ((ConsStage.done (g := g)).rank - (gh'.cSt r p).rank)) =
      ∑ r : Fin g.R, ∑ p : Fin g.P, ((ConsStage.done (g := g)).rank - (gh.cSt r p).rank) :=
    Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p _ => by rw [hcons_eq r p]
  rw [hsum2]
  have hsum1 : (∑ r : Fin g.R, ∑ ch : Fin g.C, ∑ k : Fin g.K, (gh'.pSt r ch k).rem) <
      ∑ r : Fin g.R, ∑ ch : Fin g.C, ∑ k : Fin g.K, (gh.pSt r ch k).rem := by
    refine sum_lt_of_point_lt _ _ (fun r => Finset.sum_le_sum fun ch _ => Finset.sum_le_sum fun k _ => ?_)
      (a₀ := r₀) (sum_lt_of_point_lt _ _ (fun ch => Finset.sum_le_sum fun k _ => ?_)
        (a₀ := ch₀) (sum_lt_of_point_lt _ _ (fun k => ?_) (a₀ := k₀) hprod_lt))
    · by_cases heq : r = r₀ ∧ ch = ch₀ ∧ k = k₀
      · rcases heq with ⟨rfl, rfl, rfl⟩; omega
      · rw [hprod_other r ch k heq]
    · by_cases heq : r₀ = r₀ ∧ ch = ch₀ ∧ k = k₀
      · rcases heq with ⟨_, rfl, rfl⟩; omega
      · rw [hprod_other r₀ ch k heq]
    · by_cases heq : r₀ = r₀ ∧ ch₀ = ch₀ ∧ k = k₀
      · rcases heq with ⟨_, _, rfl⟩; omega
      · rw [hprod_other r₀ ch₀ k heq]
  omega

private theorem cons_step_decreases {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)} {next : Config (PC g)}
    (hi : HostInv g inp w init gh s) {r₀ : Fin g.R} {p₀ : Fin g.P}
    (hstep : step (repHostConfigLaunch g inp w) s (.agent (cons g r₀ p₀)) next) :
    ∃ gh', HostInv g inp w init gh' next ∧ ghostMeasure gh' < ghostMeasure gh := by
  obtain ⟨gh', hi'⟩ := hostInv_step hi hstep
  have hprod_eq : ∀ r ch k, (gh'.pSt r ch k).rem = (gh.pSt r ch k).rem := by
    intro r ch k
    have hpc : next.pc (prod g r ch k) = s.pc (prod g r ch k) := by
      cases hstep with
      | segment _ _ _ _ _ => exact Function.update_of_ne (prod_ne_cons r ch k r₀ p₀) _ _
      | fire _ _ _ => exact Function.update_of_ne (prod_ne_cons r ch k r₀ p₀) _ _
    exact prodAt_rem_eq_of_eq (hpc ▸ hi'.prodAt r ch k) (hi.prodAt r ch k)
  have hcons_other : ∀ r p, ¬ (r = r₀ ∧ p = p₀) → (gh'.cSt r p).rank = (gh.cSt r p).rank := by
    intro r p hne
    have hpc : next.pc (cons g r p) = s.pc (cons g r p) := by
      cases hstep with
      | segment _ _ _ _ _ => exact Function.update_of_ne (fun h => hne (cons_inj h)) _ _
      | fire _ _ _ => exact Function.update_of_ne (fun h => hne (cons_inj h)) _ _
    exact consAt_rank_eq_of_eq (hpc ▸ hi'.consAt r p) (hi.consAt r p)
  have hcons_gt : (gh.cSt r₀ p₀).rank < (gh'.cSt r₀ p₀).rank := by
    have h1 := hi.consAt r₀ p₀; have h2 := hi'.consAt r₀ p₀
    cases hstep with
    | @segment _ pc _ _ hpc _ _ _ _ =>
      rw [hpc] at h1; simp only [Function.update_self, repHostConfigLaunch, program_cons] at h2
      cases hst1 : gh.cSt r₀ p₀ with
      | initReady =>
        rw [hst1] at h1; cases pc <;> simp [ConsAt] at h1
        rw [h1] at h2; simp only [consProg, Next.cursor] at h2
        have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .gemmWait (chZero g)) (by simp [ConsAt])
        rw [hst2_eq]; simp [ConsStage.rank, chZero]
      | localRed ch =>
        rw [hst1] at h1; cases pc <;> simp [ConsAt] at h1
        rw [h1] at h2; simp only [consProg, repCfg, ↓reduceIte, Next.cursor] at h2
        have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .preArr ch) (by simp [ConsAt])
        rw [hst2_eq]; simp [ConsStage.rank]
      | preWaitReady ch =>
        rw [hst1] at h1; cases pc <;> simp [ConsAt] at h1
        rw [h1] at h2; simp only [consProg, repCfg, Next.cursor] at h2
        have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .preWait ch) (by simp [ConsAt])
        rw [hst2_eq]; simp [ConsStage.rank]
      | pubReady ch =>
        rw [hst1] at h1; cases pc <;> simp [ConsAt] at h1; rcases h1 with ⟨hch, hp0⟩
        rw [hch] at h2; simp only [consProg, hp0, ↓reduceIte, Next.cursor] at h2
        have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .pub ch) (by simp [ConsAt])
        rw [hp0, hst2_eq]; simp [ConsStage.rank]
      | pollReady ch peer =>
        rw [hst1] at h1; cases pc <;> simp [ConsAt] at h1; rcases h1 with ⟨hch, hpeer, hp0⟩
        rw [hch, hpeer] at h2; simp only [consProg, hp0, repCfg, ↓reduceIte, Next.cursor] at h2
        have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .poll ch peer) (by simp [ConsAt])
        rw [hp0, hst2_eq]; simp [ConsStage.rank]
      | postArrReady ch =>
        rw [hst1] at h1; cases pc <;> simp [ConsAt] at h1
        rw [h1] at h2; simp only [consProg, Next.cursor] at h2
        have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .postArr ch) (by simp [ConsAt])
        rw [hst2_eq]; simp [ConsStage.rank]
      | postWaitReady ch =>
        rw [hst1] at h1; cases pc <;> simp [ConsAt] at h1
        rw [h1] at h2; simp only [consProg, repCfg, ↓reduceIte, Next.cursor] at h2
        have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .postWait ch) (by simp [ConsAt])
        rw [hst2_eq]; simp [ConsStage.rank]
      | arReady ch =>
        rw [hst1] at h1; cases pc <;> simp [ConsAt] at h1
        rw [h1] at h2; simp only [consProg, Next.cursor] at h2
        by_cases hlt : ch.val + 1 < g.C
        · simp only [hlt, ↓reduceDIte] at h2
          have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .gemmWait ⟨ch.val + 1, hlt⟩) (by simp [ConsAt])
          rw [hst2_eq]; simp only [ConsStage.rank]; rw [Nat.add_mul, Nat.one_mul]; simp [chunkStride]; omega
        · simp only [hlt, ↓reduceDIte] at h2
          have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .done) (by simp [ConsAt])
          rw [hst2_eq]; simp only [ConsStage.rank]
          have hC : ch.val + 1 = g.C := by have := ch.isLt; omega
          have hm := Nat.mul_le_mul_right (chunkStride g) (show ch.val + 1 ≤ g.C by omega)
          rw [Nat.add_mul, Nat.one_mul] at hm; simp only [chunkStride] at hm ⊢; omega
      | gemmWait _ | preArr _ | preWait _ | pub _ | poll _ _ | postArr _ | postWait _ | done =>
        rw [hst1] at h1; simp [ConsAt] at h1
    | @fire _ h t cont _ _ hpc _ hfire =>
      rw [hpc] at h1; simp only [Function.update_self] at h2
      cases t with
      | cons _ _ => cases hst1 : gh.cSt r₀ p₀ <;> rw [hst1] at h1 <;> simp [ConsAt] at h1
      | nil =>
        cases hst1 : gh.cSt r₀ p₀ with
        | gemmWait ch =>
          rw [hst1] at h1; rcases h1 with ⟨rfl, rfl⟩
          have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .localRed ch) (by simp [ConsAt])
          rw [hst2_eq]; simp [ConsStage.rank]
        | preArr ch =>
          rw [hst1] at h1; rcases h1 with ⟨rfl, rfl⟩
          have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .preWaitReady ch) (by simp [ConsAt])
          rw [hst2_eq]; simp [ConsStage.rank]
        | preWait ch =>
          rw [hst1] at h1; rcases h1 with ⟨rfl, rfl⟩
          by_cases hp0 : p₀ = pZero g
          · simp only [hp0, ↓reduceIte] at h2
            have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .pubReady ch) (by simp [ConsAt])
            rw [hp0, hst2_eq]; simp [ConsStage.rank]
          · simp only [hp0, ↓reduceIte] at h2
            have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .postArrReady ch) (by simp [ConsAt])
            rw [hst2_eq]; simp [ConsStage.rank]; omega
        | pub ch =>
          rw [hst1] at h1; rcases h1 with ⟨hp0, rfl, rfl⟩
          have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .pollReady ch (rZero g)) (by simp [ConsAt, hp0])
          rw [hst2_eq]; simp [ConsStage.rank, rZero]
        | poll ch peer =>
          rw [hst1] at h1; rcases h1 with ⟨hp0, rfl, rfl⟩
          by_cases hlt : peer.val + 1 < g.R
          · simp only [hlt, ↓reduceDIte] at h2
            have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .pollReady ch ⟨peer.val + 1, hlt⟩) (by simp [ConsAt, hp0])
            rw [hst2_eq]; simp [ConsStage.rank]; omega
          · simp only [hlt, ↓reduceDIte] at h2
            have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .postArrReady ch) (by simp [ConsAt])
            rw [hst2_eq]; simp [ConsStage.rank]; have := peer.isLt; omega
        | postArr ch =>
          rw [hst1] at h1; rcases h1 with ⟨rfl, rfl⟩
          have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .postWaitReady ch) (by simp [ConsAt])
          rw [hst2_eq]; simp [ConsStage.rank]
        | postWait ch =>
          rw [hst1] at h1; rcases h1 with ⟨rfl, rfl⟩
          have hst2_eq := consAt_rank_eq_of_eq h2 (st2 := .arReady ch) (by simp [ConsAt])
          rw [hst2_eq]; simp [ConsStage.rank]
        | initReady | localRed _ | preWaitReady _ | pubReady _ | pollReady _ _
        | postArrReady _ | postWaitReady _ | arReady _ | done =>
          rw [hst1] at h1; simp [ConsAt] at h1
  have hcons_le_done : ∀ r p, (gh'.cSt r p).rank ≤ (ConsStage.done (g := g)).rank := by
    intro r p
    cases h : gh'.cSt r p with
    | initReady => simp [ConsStage.rank]
    | done => exact le_refl _
    | gemmWait ch | localRed ch | preArr ch | preWaitReady ch | preWait ch
    | pubReady ch | pub ch | postArrReady ch | postArr ch | postWaitReady ch
    | postWait ch | arReady ch =>
      have hch : ch.val + 1 ≤ g.C := ch.isLt
      have hm := Nat.mul_le_mul_right (chunkStride g) hch
      rw [Nat.add_mul, Nat.one_mul] at hm; simp only [ConsStage.rank, chunkStride] at hm ⊢; omega
    | pollReady ch peer | poll ch peer =>
      have hch : ch.val + 1 ≤ g.C := ch.isLt; have hp := peer.isLt
      have hm := Nat.mul_le_mul_right (chunkStride g) hch
      rw [Nat.add_mul, Nat.one_mul] at hm; simp only [ConsStage.rank, chunkStride] at hm ⊢; omega
  have hcons_sub_lt : (ConsStage.done (g := g)).rank - (gh'.cSt r₀ p₀).rank <
      (ConsStage.done (g := g)).rank - (gh.cSt r₀ p₀).rank := by
    have := hcons_le_done r₀ p₀; omega
  refine ⟨gh', hi', ?_⟩
  unfold ghostMeasure
  have hsum1 : (∑ r : Fin g.R, ∑ ch : Fin g.C, ∑ k : Fin g.K, (gh'.pSt r ch k).rem) =
      ∑ r : Fin g.R, ∑ ch : Fin g.C, ∑ k : Fin g.K, (gh.pSt r ch k).rem :=
    Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun ch _ =>
      Finset.sum_congr rfl fun k _ => hprod_eq r ch k
  rw [hsum1]
  have hsum2 : (∑ r : Fin g.R, ∑ p : Fin g.P, ((ConsStage.done (g := g)).rank - (gh'.cSt r p).rank)) <
      ∑ r : Fin g.R, ∑ p : Fin g.P, ((ConsStage.done (g := g)).rank - (gh.cSt r p).rank) := by
    refine sum_lt_of_point_lt _ _ (fun r => Finset.sum_le_sum fun p _ => ?_)
      (a₀ := r₀) (sum_lt_of_point_lt _ _ (fun p => ?_) (a₀ := p₀) hcons_sub_lt)
    · by_cases heq : r = r₀ ∧ p = p₀
      · rcases heq with ⟨rfl, rfl⟩; omega
      · rw [hcons_other r p heq]
    · by_cases heq : r₀ = r₀ ∧ p = p₀
      · rcases heq with ⟨_, rfl⟩; omega
      · rw [hcons_other r₀ p heq]
  omega

private theorem progress_step {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} {gh : Ghost g} {s : Config (PC g)}
    (hi : HostInv g inp w init gh s) :
    Complete s ∨ ∃ c next gh', step (repHostConfigLaunch g inp w) s c next ∧
      HostInv g inp w init gh' next ∧ ghostMeasure gh' < ghostMeasure gh := by
  -- 1. If any producer still has remaining steps, step it!
  by_cases hprod : ∃ (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K), 0 < (gh.pSt r ch k).rem
  · obtain ⟨r, ch, k, hrem⟩ := hprod
    obtain ⟨next, gh', hstep, hi', hlt⟩ := prod_step_decreases hi r ch k hrem
    exact Or.inr ⟨.agent (prod g r ch k), next, gh', hstep, hi', hlt⟩
  · push Not at hprod
    -- All producers are done (`.doneNonLast` or `.doneLast`), so every `(r, ch)` has `gemmDoneCell = 1`!
    have hallGemmDone : ∀ r ch, ∃ k, (gh.pSt r ch k).passedPub = true := by
      intro r ch
      have hallCnt : ∀ k, (gh.pSt r ch k).passedCnt = true := fun k => by
        have := hprod r ch k
        cases h : gh.pSt r ch k <;> simp [h, ProdStage.rem, ProdStage.passedCnt] at this ⊢
      obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch hallCnt
      have := hprod r ch k
      cases h : gh.pSt r ch k <;> simp [h, ProdStage.rem, ProdStage.isLast, ProdStage.passedPub] at this hk ⊢
      exact ⟨k, by simp [h]⟩
    -- 2. Check if all consumers are `.done`.
    by_cases hcons : ∃ (r : Fin g.R) (p : Fin g.P), gh.cSt r p ≠ .done
    · -- Pick a consumer `(r*, p*)` with MINIMUM `rank` among all `Fin g.R × Fin g.P`!
      have hne : (Finset.univ : Finset (Fin g.R × Fin g.P)).Nonempty :=
        ⟨(rZero g, pZero g), Finset.mem_univ _⟩
      obtain ⟨⟨r₀, p₀⟩, _, hmin⟩ :=
        Finset.exists_min_image (Finset.univ : Finset (Fin g.R × Fin g.P))
          (fun rp => (gh.cSt rp.1 rp.2).rank) hne
      have hnotDone : gh.cSt r₀ p₀ ≠ .done := by
        obtain ⟨r₁, p₁, h1⟩ := hcons
        have hle := hmin (r₁, p₁) (Finset.mem_univ _)
        intro h0; rw [h0] at hle
        have hlt1 : (gh.cSt r₁ p₁).rank < (ConsStage.done (g := g)).rank := by
          cases h : gh.cSt r₁ p₁ with
          | done => exact absurd h h1
          | initReady => simp [ConsStage.rank, chunkStride]
          | gemmWait ch | localRed ch | preArr ch | preWaitReady ch | preWait ch
          | pubReady ch | pub ch | postArrReady ch | postArr ch | postWaitReady ch
          | postWait ch | arReady ch =>
            have hch : ch.val + 1 ≤ g.C := ch.isLt
            have hm := Nat.mul_le_mul_right (chunkStride g) hch
            rw [Nat.add_mul, Nat.one_mul] at hm; simp only [ConsStage.rank, chunkStride] at hm ⊢; omega
          | pollReady ch peer | poll ch peer =>
            have hch : ch.val + 1 ≤ g.C := ch.isLt; have hp := peer.isLt
            have hm := Nat.mul_le_mul_right (chunkStride g) hch
            rw [Nat.add_mul, Nat.one_mul] at hm; simp only [ConsStage.rank, chunkStride] at hm ⊢; omega
        exact absurd hlt1 (Nat.not_lt.mpr hle)
      -- Show `(r₀, p₀)` is UNBLOCKED!
      have hpc : ∃ cur, s.pc (cons g r₀ p₀) = some cur := by
        have hAt := hi.consAt r₀ p₀
        cases hcur : s.pc (cons g r₀ p₀) with
        | some cur => exact ⟨cur, rfl⟩
        | none =>
          rw [hcur] at hAt; cases h : gh.cSt r₀ p₀ <;> rw [h] at hAt <;> simp [ConsAt] at hAt
          exact absurd h hnotDone
      obtain ⟨cur, hpc⟩ := hpc
      rcases cons_step_or_blocked hi r₀ p₀ hpc with ⟨next, hstep⟩ | hblk
      · obtain ⟨gh', hi', hlt⟩ := cons_step_decreases hi hstep
        exact Or.inr ⟨.agent (cons g r₀ p₀), next, gh', hstep, hi', hlt⟩
      · -- Contradict blocked! The minimum-rank consumer can NEVER be blocked once all producers finished!
        exfalso
        have hAt := hi.consAt r₀ p₀; rw [hpc] at hAt
        cases cur with
        | ready _ => exact hblk
        | waiting h t cont =>
          cases t with
          | cons _ _ => cases hst : gh.cSt r₀ p₀ <;> rw [hst] at hAt <;> simp [ConsAt] at hAt
          | nil =>
            obtain ⟨_, pre, x, post, mid, vs, hlist, hfg, hbm⟩ := hblk
            cases pre with
            | cons _ _ => simp at hlist
            | nil =>
              simp only [List.nil_append, List.cons.injEq] at hlist
              rcases hlist with ⟨rfl, rfl⟩
              cases hfg
              rcases hbm.2.2 with hpf | ⟨c, cmp, n, m, old, _, hev, hread, hnot⟩
              · exact no_pendingFence_of_nil hi.pendingNil _ hpf
              · cases hst : gh.cSt r₀ p₀ with
                | gemmWait ch₀ =>
                  rw [hst] at hAt; simp only [ConsAt] at hAt; rcases hAt with ⟨rfl, rfl⟩
                  simp only [consGemmWaitEmit, Event.wait.injEq] at hev
                  rcases hev with ⟨rfl, rfl, rfl, rfl⟩
                  have hgd := hi.gemmDoneVal r₀ ch₀
                  rw [if_pos (hallGemmDone r₀ ch₀)] at hgd
                  simp only [Machine.count?] at hread; rw [hgd] at hread
                  simp [MemCell.readAs, MemCell.of] at hread
                  subst hread; exact hnot rfl
                | preArr ch₀ =>
                  rw [hst] at hAt; simp only [ConsAt] at hAt; rcases hAt with ⟨rfl, rfl⟩; simp [consBarArriveEmit] at hev
                | preWait ch₀ =>
                  rw [hst] at hAt; simp only [ConsAt] at hAt; rcases hAt with ⟨rfl, rfl⟩
                  simp only [consBarWaitEmit, Event.wait.injEq] at hev
                  rcases hev with ⟨rfl, rfl, rfl, rfl⟩
                  simp only [Machine.count?, gridBar, Option.some.injEq] at hread; subst hread
                  dsimp only [Cmp.holds] at hnot
                  have hbc := hi.barCount r₀
                  have hge : (2 * ch₀.val + 1) * g.P ≤ ∑ p' : Fin g.P, (gh.cSt r₀ p').barArrivals := by
                    calc (2 * ch₀.val + 1) * g.P = g.P * (2 * ch₀.val + 1) := Nat.mul_comm _ _
                      _ = ∑ _p' : Fin g.P, (2 * ch₀.val + 1) := by simp
                      _ ≤ ∑ p' : Fin g.P, (gh.cSt r₀ p').barArrivals := Finset.sum_le_sum fun p' _ => by
                        have hle := hmin (r₀, p') (Finset.mem_univ _); rw [hst] at hle
                        exact ((gh.cSt r₀ p').barArrivals_ge_pre_iff ch₀).mpr
                          (by simp only [ConsStage.passedPreArr, ConsStage.rank] at hle ⊢; omega)
                  rw [← hbc] at hge; exact hnot hge
                | pub ch₀ =>
                  rw [hst] at hAt; simp only [ConsAt] at hAt; rcases hAt with ⟨_, rfl, rfl⟩; simp [consPublishEmit] at hev
                | poll ch₀ peer₀ =>
                  rw [hst] at hAt; simp only [ConsAt] at hAt; rcases hAt with ⟨hp0, rfl, rfl⟩
                  simp only [consPollEmit, Event.wait.injEq] at hev
                  rcases hev with ⟨rfl, rfl, rfl, rfl⟩
                  have hle := hmin (peer₀, pZero g) (Finset.mem_univ _); rw [hst] at hle
                  have hpub : (gh.cSt peer₀ (pZero g)).passedPub ch₀ := by
                    simp only [ConsStage.passedPub, ConsStage.rank] at hle ⊢; omega
                  have htd := hi.topkDoneVal peer₀ ch₀; rw [if_pos hpub] at htd
                  simp only [Machine.count?] at hread; rw [htd] at hread
                  simp [MemCell.readAs, MemCell.of] at hread
                  subst hread; exact hnot rfl
                | postArr ch₀ =>
                  rw [hst] at hAt; simp only [ConsAt] at hAt; rcases hAt with ⟨rfl, rfl⟩; simp [consBarArriveEmit] at hev
                | postWait ch₀ =>
                  rw [hst] at hAt; simp only [ConsAt] at hAt; rcases hAt with ⟨rfl, rfl⟩
                  simp only [consBarWaitEmit, Event.wait.injEq] at hev
                  rcases hev with ⟨rfl, rfl, rfl, rfl⟩
                  simp only [Machine.count?, gridBar, Option.some.injEq] at hread; subst hread
                  dsimp only [Cmp.holds] at hnot
                  have hbc := hi.barCount r₀
                  have hge : (2 * ch₀.val + 2) * g.P ≤ ∑ p' : Fin g.P, (gh.cSt r₀ p').barArrivals := by
                    calc (2 * ch₀.val + 2) * g.P = g.P * (2 * ch₀.val + 2) := Nat.mul_comm _ _
                      _ = ∑ _p' : Fin g.P, (2 * ch₀.val + 2) := by simp
                      _ ≤ ∑ p' : Fin g.P, (gh.cSt r₀ p').barArrivals := Finset.sum_le_sum fun p' _ => by
                        have hle := hmin (r₀, p') (Finset.mem_univ _); rw [hst] at hle
                        exact ((gh.cSt r₀ p').barArrivals_ge_post_iff ch₀).mpr
                          (by simp only [ConsStage.passedPostArr, ConsStage.rank] at hle ⊢; omega)
                  rw [← hbc] at hge; exact hnot hge
                | initReady | localRed _ | preWaitReady _ | pubReady _ | pollReady _ _
                | postArrReady _ | postWaitReady _ | arReady _ | done =>
                  rw [hst] at hAt; simp [ConsAt] at hAt
    · -- All producers and consumers are done → `Complete s`!
      push Not at hcons
      left
      refine ⟨fun a => ?_, fun o ho => by rw [hi.pendingNil] at ho; cases ho⟩
      cases hdec : decodeAgent g a with
      | none => exact hi.otherNone a hdec
      | some res =>
        rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
        · have ha := (decodeAgent_eq_inl_iff g a r p).mp hdec; subst ha
          have hAt := hi.consAt r p; rw [hcons r p] at hAt
          cases hpc : s.pc (cons g r p) <;> simp [hpc, ConsAt] at hAt ⊢
        · have ha := (decodeAgent_eq_inr_iff g a r ch k).mp hdec; subst ha
          have hAt := hi.prodAt r ch k; have h0 := hprod r ch k
          cases hst : gh.pSt r ch k <;> rw [hst] at hAt h0 <;> simp [ProdStage.rem] at h0
          all_goals (cases hpc : s.pc (prod g r ch k) <;> simp [hpc, ProdAt] at hAt ⊢)

private theorem complete_from_inv {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {init : DistState} :
    ∀ n (gh : Ghost g) (s : Config (PC g)),
      ghostMeasure gh ≤ n → HostInv g inp w init gh s →
      ∃ rest final, Run (repHostConfigLaunch g inp w) s rest final ∧ Complete final := by
  intro n; induction n with
  | zero =>
    intro gh s hle hi
    rcases progress_step hi with hcomp | ⟨_, _, _, _, _, hlt⟩
    · exact ⟨[], s, .nil s, hcomp⟩
    · omega
  | succ m ih =>
    intro gh s hle hi
    rcases progress_step hi with hcomp | ⟨c, next, gh', hstep, hi', hlt⟩
    · exact ⟨[], s, .nil s, hcomp⟩
    · obtain ⟨rest, final, hrun, hcomp⟩ := ih gh' next (by omega) hi'
      exact ⟨c :: rest, final, .cons hstep hrun, hcomp⟩

/-- **Headline `CanCompleteFromEveryPrefix` theorem (`#1517` Part 2):**
Every finite reachable prefix of `repHostConfigLaunch g inp w` from `ClearedFlags g init`
admits a finite continuation to completion. -/
theorem hostConfig_can_complete (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    CanCompleteFromEveryPrefix (repHostConfigLaunch g inp w) init := by
  intro sched f hrun
  obtain ⟨gh, hi⟩ := hostInv_run hclr hrun
  exact complete_from_inv (ghostMeasure gh) gh f (le_refl _) hi

/-- **Universal postcondition at every completed run (`hostConfig_post`):**
Exact signed S7.3 `Reference.output` at every `(r, t, ch, lc)` (`t < ntokens`), exact
`symm_reduce_buffer`, `grouped_gemm_out`, `gemm_counter = 0`, `gemm_done_flag = 1`,
`topk_done_ptr = 1`, and exterior frame preservation (including all masked tail rows `tok ≥ ntokens`). -/
theorem hostConfig_post (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repHostConfigLaunch g inp w)
      ((repHostConfigLaunch g inp w).initial init) sched final)
    (hcomp : Complete final) :
    hostConfigPost g inp init final := by
  obtain ⟨gh, hi⟩ := hostInv_run hclr hrun
  have hprod_fin : ∀ r ch k, gh.pSt r ch k = .doneNonLast ∨ gh.pSt r ch k = .doneLast := by
    intro r ch k
    have hnone := hcomp.1 (prod g r ch k)
    have hp := hi.prodAt r ch k; rw [hnone] at hp
    cases h : gh.pSt r ch k <;> simp [h, ProdAt] at hp ⊢
  have hcons_fin : ∀ r p, gh.cSt r p = .done := by
    intro r p
    have hnone := hcomp.1 (cons g r p)
    have hc := hi.consAt r p; rw [hnone] at hc
    cases h : gh.cSt r p <;> simp [h, ConsAt] at hc ⊢
  have hhasLast : ∀ r ch, ∃ k, gh.pSt r ch k = .doneLast := by
    intro r ch
    have hallCnt : ∀ k, (gh.pSt r ch k).passedCnt = true := fun k => by
      rcases hprod_fin r ch k with h | h <;> simp [h, ProdStage.passedCnt]
    obtain ⟨k, hk⟩ := hi.prodAllArrivedHasLast r ch hallCnt
    rcases hprod_fin r ch k with h | h
    · simp [h, ProdStage.isLast] at hk
    · exact ⟨k, h⟩
  have hpassedAR : ∀ r p ch, (gh.cSt r p).passedAR ch := by
    intro r p ch; rw [hcons_fin r p]; simp only [ConsStage.passedAR, ConsStage.rank]
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    have hm := Nat.mul_le_mul_right (chunkStride g) hch
    rw [Nat.add_mul, Nat.one_mul] at hm; simp only [chunkStride] at hm ⊢; omega
  have hpassedLR : ∀ r p ch, (gh.cSt r p).passedLocalRed ch := by
    intro r p ch; rw [hcons_fin r p]; simp only [ConsStage.passedLocalRed, ConsStage.rank]
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    have hm := Nat.mul_le_mul_right (chunkStride g) hch
    rw [Nat.add_mul, Nat.one_mul] at hm; simp only [chunkStride] at hm ⊢; omega
  have hpassedPub : ∀ r ch, (gh.cSt r (pZero g)).passedPub ch := by
    intro r ch; rw [hcons_fin r (pZero g)]; simp only [ConsStage.passedPub, ConsStage.rank]
    have hch : ch.val + 1 ≤ g.C := ch.isLt
    have hm := Nat.mul_le_mul_right (chunkStride g) hch
    rw [Nat.add_mul, Nat.one_mul] at hm; simp only [chunkStride] at hm ⊢; omega
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, hi.frame⟩
  · intro r t ch lc
    rw [expectedOutput_eq g inp r t ch lc]
    exact hi.outVal r t ch lc (hpassedAR r (ownerCTAOfTok g t) ch)
  · intro r t ch lc
    exact hi.reduceVal r t ch lc (hpassedLR r (ownerCTAOfTok g t) ch)
  · intro r t k ch lc
    have hs : (gh.pSt r ch k).passedStore = true := by
      rcases hprod_fin r ch k with h | h <;> simp [h, ProdStage.passedStore]
    exact hi.gemmVal r t k ch lc hs
  · intro r ch; have hc := hi.cntVal r ch; rw [if_pos (hhasLast r ch)] at hc; exact hc
  · intro r ch; obtain ⟨k, hk⟩ := hhasLast r ch
    have hg := hi.gemmDoneVal r ch; rw [if_pos ⟨k, by simp [hk, ProdStage.passedPub]⟩] at hg; exact hg
  · intro r ch; have ht := hi.topkDoneVal r ch; rw [if_pos (hpassedPub r ch)] at ht; exact ht

/-- **Explicit out-of-bounds tail-row preservation theorem (`#1517` Part 2):**
Every masked tail row `tok ≥ g.ntokens` (including `g.tailRow = g.M_tiles * g.BM - 1` whenever
`g.ntokens % g.BM ≠ 0`) retains its exact initial value in both `symm_reduce_buffer` and
`symm_output_buffer` at every completed run of `repHostConfigLaunch g inp w`. -/
theorem hostConfig_tail_rows_preserved (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repHostConfigLaunch g inp w)
      ((repHostConfigLaunch g inp w).initial init) sched final)
    (hcomp : Complete final)
    (r tok : Nat) (ch : Fin g.C) (lc : Fin g.BN) (hge : g.ntokens ≤ tok) :
    final.mem.cell (reduceCell g r tok ch.val lc.val) = init.cell (reduceCell g r tok ch.val lc.val) ∧
    final.mem.cell (outCell g r tok ch.val lc.val) = init.cell (outCell g r tok ch.val lc.val) := by
  have hpost := hostConfig_post g inp w hclr hrun hcomp
  have hnw := tailRow_not_written g r tok ch lc hge
  exact ⟨hpost.2.2.2.2.2.2 _ hnw.1, hpost.2.2.2.2.2.2 _ hnw.2⟩

/-- **Headline all-schedules `ImplementsAll` theorem (`#1517` Part 2).** -/
theorem hostConfig_implements_all (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    ImplementsAll (repHostConfigLaunch g inp w) init (hostConfigPost g inp init) :=
  ⟨hostConfig_safe g inp w hclr, fun _ _ hrun hcomp => hostConfig_post g inp w hclr hrun hcomp⟩

/-- **Headline existential race-free `Completes` theorem (`#1517` Part 2).** -/
theorem hostConfig_completes (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    Completes (repHostConfigLaunch g inp w) init := by
  obtain ⟨sched, final, hrun, hcomp⟩ := hostConfig_can_complete g inp w hclr [] _ (.nil _)
  exact ⟨sched, final, hrun, hcomp, hostConfig_drf g inp w hclr sched final hrun⟩

/-! #### Parametric software nearest-even BF16 exactness (no hardware FP claim) -/

private theorem foldValues_finRange_eq_sum {n : Nat} (f : Fin n → Rat) :
    VeriTile.Tests.T05Pilot.foldValues f (List.finRange n) = ∑ i : Fin n, f i := by
  have h1 : ∀ (l : List (Fin n)) (acc : Rat),
      l.foldl (fun a i => a + f i) acc = acc + (l.map f).sum := by
    intro l; induction l with
    | nil => intro acc; simp
    | cons x xs ih => intro acc; simp [ih, add_assoc]
  have h2 : VeriTile.Tests.T05Pilot.foldValues f (List.finRange n) = ((List.finRange n).map f).sum := by
    cases h : List.finRange n with
    | nil => simp [VeriTile.Tests.T05Pilot.foldValues]
    | cons x xs => simp [VeriTile.Tests.T05Pilot.foldValues, h1]
  rw [h2, ← Fin.sum_univ_def]

theorem hostConfig_bf16_exact (g : HostGeo)
    (values : Fin g.R → Fin g.ntokens → Fin g.K → Fin g.C → Fin g.BN → Rat)
    (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repHostConfigLaunch g (fun r t k ch lc => (values r t k ch lc : ℝ)) w)
      ((repHostConfigLaunch g (fun r t k ch lc => (values r t k ch lc : ℝ)) w).initial init)
      sched final)
    (hcomp : Complete final)
    (dst : Fin g.R) (t : Fin g.ntokens) (ch : Fin g.C) (lc : Fin g.BN)
    (words : Fin g.R → Fin g.K → T05.BF16.Word)
    (hwords : ∀ peer k, (words peer k).toRat? = some (values peer t k ch lc))
    (hlocal : ∀ peer, T05.BF16.ExactOrder ((List.finRange g.K).map (fun k => values peer t k ch lc)))
    (hrank : T05.BF16.ExactOrder
      ((List.finRange g.R).map (fun peer => ∑ k : Fin g.K, values peer t k ch lc))) :
    let localWord := fun peer : Fin g.R => T05.BF16.addWords ((List.finRange g.K).map (words peer))
    let totalWord := T05.BF16.addWords ((List.finRange g.R).map localWord)
    ∃ z : Rat, totalWord.toRat? = some z ∧
      final.mem.cell (outCell g dst.val t.val ch.val lc.val) = MemCell.real (z : ℝ) := by
  dsimp only
  have hloc : ∀ peer : Fin g.R,
      (T05.BF16.addWords ((List.finRange g.K).map (words peer))).toRat? =
        some (∑ k : Fin g.K, values peer t k ch lc) := fun peer => by
    rw [T05.BF16.words_exact (words peer) (fun k => values peer t k ch lc) (List.finRange g.K)
      (hwords peer) (hlocal peer), foldValues_finRange_eq_sum]
  have htot : (T05.BF16.addWords ((List.finRange g.R).map (fun peer =>
      T05.BF16.addWords ((List.finRange g.K).map (words peer))))).toRat? =
      some (∑ peer : Fin g.R, ∑ k : Fin g.K, values peer t k ch lc) := by
    rw [T05.BF16.words_exact _ (fun peer => ∑ k : Fin g.K, values peer t k ch lc) (List.finRange g.R)
      hloc hrank, foldValues_finRange_eq_sum]
  refine ⟨∑ peer : Fin g.R, ∑ k : Fin g.K, values peer t k ch lc, htot, ?_⟩
  have hpost := hostConfig_post g (fun r t k ch lc => (values r t k ch lc : ℝ)) w hclr hrun hcomp
  rw [hpost.1 dst t ch lc, expectedOutput_eq]; push_cast; rfl

/-! ### Section 4: Must-Fail Negative Controls (`#axiomsClean`, `#print_trust_assumptions: none`) -/

private theorem run_trans {P : Type} {l : Launch P} {s₁ s₂ s₃ : Config P} {sc₁ sc₂ : Schedule}
    (h1 : Run l s₁ sc₁ s₂) (h2 : Run l s₂ sc₂ s₃) : Run l s₁ (sc₁ ++ sc₂) s₃ := by
  induction h1 with
  | nil _ => exact h2
  | cons hs _ ih => exact .cons hs (ih h2)

/-- Helper: execute a single-step helper for arbitrary `cfg` with `pending = []` and no initiations. -/
private theorem no_inFlight_of_no_init {h : History}
    (hno : ∀ occ ∈ h, ∀ a t, occ.event? ≠ some (a, .initiate t)) (q : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) q := by
  rintro ⟨t, hpos, _⟩
  unfold Transfer.pending at hpos
  have hcp : 0 < (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) := by omega
  obtain ⟨⟨a, ev⟩, hmem, hev⟩ := List.countP_pos_iff.mp hcp
  have hev' : ev = .initiate t := of_decide_eq_true hev
  subst hev'
  simp only [List.mem_filterMap] at hmem
  obtain ⟨occ, hocc, hfev⟩ := hmem
  exact hno occ hocc a t hfev

/-! #### Negative 1: Dropped `gemm_done_flag` release (`withProdPublish = false`, all `g : HostGeo`) -/

private structure NoPubInv (g : HostGeo) (s : Config (PC g)) : Prop where
  pendingNil : s.pending = []
  gemmDoneZero : s.mem.cell (gemmDoneCell 0 0) = .of .nat 0
  cons00Stuck : s.pc (cons g (rZero g) (pZero g)) = some (.ready (.consGemmWait (chZero g))) ∨
    s.pc (cons g (rZero g) (pZero g)) = some (.waiting (consGemmWaitEmit g (rZero g) (pZero g) (chZero g)) []
      fun _ => .consLocalReduce (chZero g))
  noProdPub : ∀ r ch k, s.pc (prod g r ch k) ≠ some (.ready (.prodPublish ch)) ∧
    ∀ cont, s.pc (prod g r ch k) ≠ some (.waiting (prodPublishEmit g r ch k) [] cont)
  waitingOk : ∀ a h t cont, s.pc a = some (.waiting h t cont) →
    t = [] ∧
    (∀ t', h.event ≠ .initiate t') ∧
    (∀ p m, h.event = .access .store p m → p ≠ gemmDoneCell 0 0) ∧
    (∀ p m, h.event = .access .update p m → p ≠ gemmDoneCell 0 0) ∧
    (∀ b, h.event = .bump b → ∀ p, b.counter ≠ .word p) ∧
    (∀ r ch k vs, a = prod g r ch k → cont vs ≠ .prodPublish ch)

private theorem noPubInv_init (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    NoPubInv g ((hostConfigLaunch g { withProdPublish := false } inp w).initial init) where
  pendingNil := rfl
  gemmDoneZero := (hclr (rZero g) (chZero g)).2.1
  cons00Stuck := Or.inl (by simp [Launch.initial, start_cons])
  noProdPub r ch k := by simp [Launch.initial, start_prod]
  waitingOk a h t cont hpc := by
    simp only [Launch.initial, Option.map_eq_some_iff] at hpc
    obtain ⟨_, _, h1⟩ := hpc; cases h1

private theorem noPubInv_step {g : HostGeo} {inp : Inputs g} {w : CellWrites}
    {s s' : Config (PC g)} {c : Choice}
    (hi : NoPubInv g s)
    (hs : step (hostConfigLaunch g { withProdPublish := false } inp w) s c s') :
    NoPubInv g s' := by
  cases hs with
  | deliver hout _ _ _ _ _ _ => rw [hi.pendingNil] at hout; simp at hout
  | @segment a pc seg mem' hpc hcode _ _ hrun =>
    have hgd : mem'.cell (gemmDoneCell 0 0) = .of .nat 0 := by
      cases hdec : decodeAgent g a with
      | none =>
        simp only [hostConfigLaunch, hdec, idleProg, emptySeg] at hcode; subst hcode
        cases Option.some.inj hrun; exact hi.gemmDoneZero
      | some res =>
        rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
        · simp only [hostConfigLaunch, hdec] at hcode; subst hcode
          cases pc with
          | consLocalReduce ch' =>
            simp only [consProg, consLocalReduceSeg] at hrun; cases Option.some.inj hrun
            rw [consLocalReduceSeg_cell, if_neg (by simp [gemmDoneCell])]; exact hi.gemmDoneZero
          | consAllReduce ch' =>
            simp only [consProg, consAllReduceSeg] at hrun; cases Option.some.inj hrun
            rw [consAllReduceSeg_cell, if_neg (by simp [gemmDoneCell])]; exact hi.gemmDoneZero
          | _ => simp only [consProg, emptySeg] at hrun; cases Option.some.inj hrun; exact hi.gemmDoneZero
        · simp only [hostConfigLaunch, hdec] at hcode; subst hcode
          cases pc with
          | prodStore ch' =>
            simp only [prodProg] at hrun; split_ifs at hrun with hch
            · simp only [prodStoreSeg] at hrun; cases Option.some.inj hrun
              rw [prodStoreSeg_cell, if_neg (by simp [gemmDoneCell])]; exact hi.gemmDoneZero
            · simp only [emptySeg] at hrun; cases Option.some.inj hrun; exact hi.gemmDoneZero
          | prodReset ch' =>
            simp only [prodProg] at hrun; split_ifs at hrun with hch
            · simp only [prodResetSeg] at hrun; cases Option.some.inj hrun
              rw [prodResetSeg_cell, if_neg (by simp [gemmDoneCell, cntCell])]; exact hi.gemmDoneZero
            · simp only [emptySeg] at hrun; cases Option.some.inj hrun; exact hi.gemmDoneZero
          | _ => simp only [prodProg, emptySeg] at hrun; cases Option.some.inj hrun; exact hi.gemmDoneZero
    refine ⟨hi.pendingNil, hgd, ?_, ?_, ?_⟩
    · by_cases ha : a = cons g (rZero g) (pZero g)
      · subst ha
        rcases hi.cons00Stuck with h | h <;> rw [hpc] at h <;> simp at h
        subst h; right; simp [program_cons, consProg, Next.cursor]
      · dsimp only; rw [Function.update_of_ne (Ne.symm ha)]; exact hi.cons00Stuck
    · intro r ch k
      by_cases ha : a = prod g r ch k
      · subst ha
        simp only [Function.update_self, program_prod]
        cases pc with
        | prodStore ch' =>
          simp only [prodProg]; split_ifs with hch <;> simp [Next.cursor, prodCounterEmit, prodPublishEmit, cntCell, gemmDoneCell]
        | prodPublish ch' =>
          by_cases hch : ch' = ch
          · rw [hch] at hpc; exact False.elim ((hi.noProdPub r ch k).1 hpc)
          · simp [prodProg, hch, Next.cursor]
        | _ => simp [prodProg, Next.cursor]
      · dsimp only; rw [Function.update_of_ne (Ne.symm ha)]; exact hi.noProdPub r ch k
    · intro b h t cont hpc'
      by_cases hba : b = a
      · subst hba
        simp only [Function.update_self] at hpc'
        cases hdec : decodeAgent g b with
        | none => simp [hostConfigLaunch, hdec, idleProg, Next.cursor] at hpc'
        | some res =>
          rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
          · have hb : b = cons g r p := (decodeAgent_eq_inl_iff g b r p).mp hdec
            subst hb; simp only [program_cons] at hpc'
            cases pc with
            | consGemmWait ch' =>
              simp only [consProg, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
              rcases hpc' with ⟨rfl, rfl, rfl⟩
              exact ⟨rfl, fun _ => by simp [consGemmWaitEmit], fun _ _ h => by simp [consGemmWaitEmit] at h,
                fun _ _ h => by simp [consGemmWaitEmit] at h, fun _ h => by simp [consGemmWaitEmit] at h,
                fun r' ch' k' _ heq => absurd heq.symm (prod_ne_cons r' ch' k' r p)⟩
            | consLocalReduce ch' =>
              simp only [consProg, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
              rcases hpc' with ⟨rfl, rfl, rfl⟩
              exact ⟨rfl, fun _ => by simp [consBarArriveEmit], fun _ _ h => by simp [consBarArriveEmit] at h,
                fun _ _ h => by simp [consBarArriveEmit] at h,
                fun b' hb' p' => by simp [consBarArriveEmit] at hb'; subst hb'; simp [gridBar],
                fun r' ch' k' _ heq => absurd heq.symm (prod_ne_cons r' ch' k' r p)⟩
            | consPreWait ch' =>
              simp only [consProg, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
              rcases hpc' with ⟨rfl, rfl, rfl⟩
              exact ⟨rfl, fun _ => by simp [consBarWaitEmit], fun _ _ h => by simp [consBarWaitEmit] at h,
                fun _ _ h => by simp [consBarWaitEmit] at h, fun _ h => by simp [consBarWaitEmit] at h,
                fun r' ch' k' _ heq => absurd heq.symm (prod_ne_cons r' ch' k' r p)⟩
            | consPublish ch' =>
              simp only [consProg] at hpc'; split_ifs at hpc' with hp0
              · simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
                rcases hpc' with ⟨rfl, rfl, rfl⟩
                exact ⟨rfl, fun _ => by simp [consPublishEmit],
                  fun _ _ h => by simp [consPublishEmit] at h; rcases h with ⟨rfl, _⟩; simp [topkDoneCell, gemmDoneCell],
                  fun _ _ h => by simp [consPublishEmit] at h, fun _ h => by simp [consPublishEmit] at h,
                  fun r' ch' k' _ heq => absurd heq.symm (prod_ne_cons r' ch' k' r p)⟩
              · simp [Next.cursor] at hpc'
            | consPoll ch' peer' =>
              simp only [consProg] at hpc'
              by_cases hp0 : p = pZero g
              · simp only [hp0, ↓reduceIte, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
                rcases hpc' with ⟨rfl, rfl, rfl⟩
                exact ⟨rfl, fun _ => by simp [consPollEmit], fun _ _ h => by simp [consPollEmit] at h,
                  fun _ _ h => by simp [consPollEmit] at h, fun _ h => by simp [consPollEmit] at h,
                  fun r' ch' k' _ heq => absurd heq.symm (prod_ne_cons r' ch' k' r p)⟩
              · simp [hp0, Next.cursor] at hpc'
            | consPostArrive ch' =>
              simp only [consProg, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
              rcases hpc' with ⟨rfl, rfl, rfl⟩
              exact ⟨rfl, fun _ => by simp [consBarArriveEmit], fun _ _ h => by simp [consBarArriveEmit] at h,
                fun _ _ h => by simp [consBarArriveEmit] at h,
                fun b' hb' p' => by simp [consBarArriveEmit] at hb'; subst hb'; simp [gridBar],
                fun r' ch' k' _ heq => absurd heq.symm (prod_ne_cons r' ch' k' r p)⟩
            | consPostWait ch' =>
              simp only [consProg, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
              rcases hpc' with ⟨rfl, rfl, rfl⟩
              exact ⟨rfl, fun _ => by simp [consBarWaitEmit], fun _ _ h => by simp [consBarWaitEmit] at h,
                fun _ _ h => by simp [consBarWaitEmit] at h, fun _ h => by simp [consBarWaitEmit] at h,
                fun r' ch' k' _ heq => absurd heq.symm (prod_ne_cons r' ch' k' r p)⟩
            | consAllReduce ch' =>
              simp only [consProg] at hpc'; split_ifs at hpc' with hlt
              · simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
                rcases hpc' with ⟨rfl, rfl, rfl⟩
                exact ⟨rfl, fun _ => by simp [consGemmWaitEmit], fun _ _ h => by simp [consGemmWaitEmit] at h,
                  fun _ _ h => by simp [consGemmWaitEmit] at h, fun _ h => by simp [consGemmWaitEmit] at h,
                  fun r' ch' k' _ heq => absurd heq.symm (prod_ne_cons r' ch' k' r p)⟩
              · simp [Next.cursor] at hpc'
            | _ => simp [consProg, Next.cursor] at hpc'
          · have hb : b = prod g r ch k := (decodeAgent_eq_inr_iff g b r ch k).mp hdec
            subst hb; simp only [program_prod] at hpc'
            cases pc with
            | prodStore ch' =>
              simp only [prodProg] at hpc'
              by_cases hch : ch' = ch
              · simp only [hch, ↓reduceIte, Bool.false_eq_true, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc'
                rcases hpc' with ⟨rfl, rfl, rfl⟩
                refine ⟨rfl, fun _ => by simp [prodCounterEmit],
                  fun _ _ h => by simp [prodCounterEmit] at h,
                  fun _ _ h => by simp [prodCounterEmit] at h; rcases h with ⟨rfl, _⟩; simp [cntCell, gemmDoneCell],
                  fun _ h => by simp [prodCounterEmit] at h,
                  fun r' ch'' k' vs _ => ?_⟩
                cases vs with
                | nil => simp
                | cons v _ => cases v with
                  | none => simp
                  | some c => by_cases hc : c.readAs .nat = some (g.K - 1) <;> simp [hc]
              · simp [hch, Next.cursor] at hpc'
            | prodPublish ch' =>
              simp only [prodProg] at hpc'; split_ifs at hpc' with hch
              · rw [hch] at hpc; exact False.elim ((hi.noProdPub r ch k).1 hpc)
              · simp [Next.cursor] at hpc'
            | _ => simp [prodProg, Next.cursor] at hpc'
      · dsimp only at hpc'; rw [Function.update_of_ne hba] at hpc'; exact hi.waitingOk b h t cont hpc'
  | @fire a h t cont m' vs hpc _ hfire =>
    obtain ⟨rfl, hnoInit, hnoSt, hnoUpd, hnoBump, hnoCont⟩ := hi.waitingOk a h t cont hpc
    by_cases ha : a = cons g (rZero g) (pZero g)
    · subst ha
      rcases hi.cons00Stuck with hst | hst <;> rw [hpc] at hst <;> simp at hst
      rcases hst with ⟨rfl, rfl⟩
      cases hfire with
      | cons _ _ _ hf hnil =>
        cases hnil; cases hf with
        | wait _ _ _ _ _ old hread hena =>
          simp only [Machine.count?, rZero, chZero] at hread; rw [hi.gemmDoneZero] at hread
          simp [MemCell.readAs, MemCell.of] at hread
          subst hread; simp [Cmp.holds] at hena
    · have hmk : ∀ (mem' : DistState) (hist' : History) (vs' : List (Option MemCell)),
          mem'.cell (gemmDoneCell 0 0) = .of .nat 0 →
          NoPubInv g {
            mem := mem'
            history := hist'
            pending := s.pending
            pc := Function.update s.pc a (some (.ready (cont vs'))) } := by
        intro mem' hist' vs' hgd'
        refine ⟨hi.pendingNil, hgd',
          by dsimp only; rw [Function.update_of_ne (Ne.symm ha)]; exact hi.cons00Stuck,
          fun r ch k => ?_, fun b h' t' cont' hpc' => ?_⟩
        · by_cases heq : a = prod g r ch k
          · subst heq; exact ⟨by simp [hnoCont r ch k _ rfl], fun _ => by simp⟩
          · dsimp only; rw [Function.update_of_ne (Ne.symm heq)]; exact hi.noProdPub r ch k
        · by_cases hba : b = a
          · subst hba; simp at hpc'
          · dsimp only at hpc'; rw [Function.update_of_ne hba] at hpc'; exact hi.waitingOk b h' t' cont' hpc'
      cases hfire with
      | cons _ _ _ hf hnil =>
        cases hnil
        cases hf with
        | load _ _ _ | fence _ _ | wait _ _ _ _ _ _ _ _ => exact hmk _ _ _ hi.gemmDoneZero
        | store _ p m _ =>
          exact hmk _ _ _ (by dsimp [hostConfigLaunch]; rw [w.read_other _ _ _ _ (hnoSt p m rfl).symm]; exact hi.gemmDoneZero)
        | update _ p m _ =>
          exact hmk _ _ _ (by dsimp [hostConfigLaunch]; rw [w.read_other _ _ _ _ (hnoUpd p m rfl).symm]; exact hi.gemmDoneZero)
        | bump _ b _ _ =>
          rcases b with ⟨ctr, op, val, mo⟩
          cases ctr with
          | word p => exact False.elim (hnoBump ⟨.word p, op, val, mo⟩ rfl p rfl)
          | phase _ | rendezvous _ | delivered _ =>
            exact hmk _ _ _ hi.gemmDoneZero
        | discardAdd _ p n m _ _ =>
          exact False.elim (hnoBump ⟨.word p, .add, n, m⟩ rfl p rfl)
        | initiate _ t' _ => exact False.elim (hnoInit t' rfl)

/-- **Negative Control 1 (`withProdPublish = false`, all `g : HostGeo`):**
Dropping the producer `gemm_done_flag` publication leaves every consumer blocked at chunk `0`,
refuting both `Completes` and `CanCompleteFromEveryPrefix`. -/
theorem dropped_gemm_flag_not_completes (g : HostGeo) (inp : Inputs g) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init) :
    ¬ Completes (hostConfigLaunch g { withProdPublish := false } inp w) init ∧
    ¬ CanCompleteFromEveryPrefix (hostConfigLaunch g { withProdPublish := false } inp w) init := by
  have hrun_inv : ∀ {sched final},
      Run (hostConfigLaunch g { withProdPublish := false } inp w)
        ((hostConfigLaunch g { withProdPublish := false } inp w).initial init) sched final →
      NoPubInv g final := by
    intro sched final hr
    have hgen : ∀ {s f sc}, NoPubInv g s →
        Run (hostConfigLaunch g { withProdPublish := false } inp w) s sc f → NoPubInv g f := by
      intro s f sc hi h; induction h with
      | nil _ => exact hi
      | cons hs _ ih => exact ih (noPubInv_step hi hs)
    exact hgen (noPubInv_init g inp w hclr) hr
  have hnoComp : ∀ {sched final},
      Run (hostConfigLaunch g { withProdPublish := false } inp w)
        ((hostConfigLaunch g { withProdPublish := false } inp w).initial init) sched final →
      ¬ Complete final := by
    intro sched final hr hcomp
    have hi := hrun_inv hr
    have hnone := hcomp.1 (cons g (rZero g) (pZero g))
    rcases hi.cons00Stuck with h | h <;> rw [hnone] at h <;> simp at h
  exact ⟨fun ⟨_, _, hr, hc, _⟩ => hnoComp hr hc,
         fun hcc => let ⟨_, _, hr, hc⟩ := hcc [] _ (.nil _); hnoComp hr hc⟩

/-! #### Negative 2 & 4: Canonical completed run for `maskTailRows = false` & `tileCols? = some bn'` -/

private theorem counterValue_append_none (init : Counter → Nat) (tr : Trace)
    (x : Agent × Event) (c : Counter) (hb : x.2.bump? = none) :
    Counter.value init (tr ++ [x]) c = Counter.value init tr c := by
  simp [Counter.value, List.foldl_append, hb]

private theorem counterValue_append_bar {g : HostGeo} (init : Counter → Nat) (tr : Trace)
    (r₀ : Fin g.R) (p₀ : Fin g.P) (r : Fin g.R) :
    Counter.value init (tr ++ [(cons g r₀ p₀, (consBarArriveEmit g r₀ p₀).event)]) (gridBar r) =
      Counter.value init tr (gridBar r) + if r = r₀ then 1 else 0 := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil,
    consBarArriveEmit, Event.bump?, gridBar]
  by_cases hr : r = r₀
  · subst hr; simp [SignalOp.apply]
  · have hne : Counter.rendezvous r₀.val ≠ Counter.rendezvous r.val := fun h =>
      hr (Fin.ext (Counter.rendezvous.inj h).symm)
    simp [hr, hne]

private theorem mixed_radix_inj {B a₁ b₁ a₂ b₂ : Nat} (hb₁ : b₁ < B) (hb₂ : b₂ < B)
    (heq : a₁ * B + b₁ = a₂ * B + b₂) : a₁ = a₂ ∧ b₁ = b₂ := by
  have hpos : 0 < B := by omega
  have hdiv : (a₁ * B + b₁) / B = (a₂ * B + b₂) / B := congrArg (· / B) heq
  rw [Nat.mul_comm a₁ B, Nat.mul_add_div hpos, Nat.div_eq_of_lt hb₁, Nat.add_zero,
      Nat.mul_comm a₂ B, Nat.mul_add_div hpos, Nat.div_eq_of_lt hb₂, Nat.add_zero] at hdiv
  exact ⟨hdiv, by rw [hdiv] at heq; omega⟩

/-- Generic single-step helpers for arbitrary `cfg : LaunchCfg` on `hostConfigLaunch g cfg inp w`. -/
private theorem cfg_step_seg {g : HostGeo} {cfg : LaunchCfg} {inp : Inputs g} {w : CellWrites}
    {s : Config (PC g)} {a : Agent} {pc : PC g} {mem' : DistState}
    (hno : ∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t))
    (hpc : s.pc a = some (.ready pc))
    (hown : (((hostConfigLaunch g cfg inp w).program a).segment pc).agent = a)
    (hacc : ∀ p, p ∈ (((hostConfigLaunch g cfg inp w).program a).segment pc).reads s.mem ∪
        (((hostConfigLaunch g cfg inp w).program a).segment pc).writes s.mem →
      AccessibleAt isSymm a p)
    (hrun : (((hostConfigLaunch g cfg inp w).program a).segment pc).run s.mem = some mem') :
    step (hostConfigLaunch g cfg inp w) s (.agent a) { s with
      mem := mem'
      history := s.history ++ [.segment a ((((hostConfigLaunch g cfg inp w).program a).segment pc).reads s.mem)
        ((((hostConfigLaunch g cfg inp w).program a).segment pc).writes s.mem)]
      pc := Function.update s.pc a (((hostConfigLaunch g cfg inp w).program a).next pc s.mem).cursor } :=
  step.segment hpc rfl hown (fun p hp => ⟨hacc p hp, no_inFlight_of_no_init hno p⟩) hrun

private theorem cfg_step_update {g : HostGeo} {cfg : LaunchCfg} {inp : Inputs g} {w : CellWrites}
    {s : Config (PC g)} {a : Agent} {p : Addr} {m : Mode} {f : MemCell → MemCell}
    {cont : List (Option MemCell) → PC g}
    (hpil : s.pending = [])
    (hno : ∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t))
    (hpc : s.pc a = some (.waiting ⟨a, .access .update p m, .update f⟩ [] cont))
    (hacc : AccessibleAt isSymm a p) :
    step (hostConfigLaunch g cfg inp w) s (.agent a) {
      mem := w.put s.mem p (f (s.mem.cell p))
      history := s.history ++ [.issued a ⟨a, .access .update p m, .update f⟩]
      pending := s.pending
      pc := Function.update s.pc a (some (.ready (cont [some (s.mem.cell p)]))) } := by
  have hwithin : ∀ x ∈ ([⟨a, .access .update p m, .update f⟩] : List Emission), x.actor.within a := by
    intro x hx; simp only [List.mem_singleton] at hx; subst hx
    cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  exact step.fire hpc hwithin
    (.cons (by intro k q mo hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact hacc)
      (fun _ q _ _ => no_inFlight_of_no_init hno q) (no_pendingFence_of_nil hpil _)
      (.update a p m f) (.nil _))

private theorem cfg_step_store {g : HostGeo} {cfg : LaunchCfg} {inp : Inputs g} {w : CellWrites}
    {s : Config (PC g)} {a : Agent} {p : Addr} {m : Mode} {v : MemCell}
    {cont : List (Option MemCell) → PC g}
    (hpil : s.pending = [])
    (hno : ∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t))
    (hpc : s.pc a = some (.waiting ⟨a, .access .store p m, .store v⟩ [] cont))
    (hacc : AccessibleAt isSymm a p) :
    step (hostConfigLaunch g cfg inp w) s (.agent a) {
      mem := w.put s.mem p v
      history := s.history ++ [.issued a ⟨a, .access .store p m, .store v⟩]
      pending := s.pending
      pc := Function.update s.pc a (some (.ready (cont [none]))) } := by
  have hwithin : ∀ x ∈ ([⟨a, .access .store p m, .store v⟩] : List Emission), x.actor.within a := by
    intro x hx; simp only [List.mem_singleton] at hx; subst hx
    cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  exact step.fire hpc hwithin
    (.cons (by intro k q mo hq; simp [Event.accesses] at hq; rcases hq with ⟨_, rfl, _⟩; exact hacc)
      (fun _ q _ _ => no_inFlight_of_no_init hno q) (no_pendingFence_of_nil hpil _)
      (.store a p m v) (.nil _))

private theorem cfg_step_bump {g : HostGeo} {cfg : LaunchCfg} {inp : Inputs g} {w : CellWrites}
    {s : Config (PC g)} {a : Agent} {r : Fin g.R} {cont : List (Option MemCell) → PC g}
    (hpil : s.pending = [])
    (hno : ∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t))
    (hpc : s.pc a = some (.waiting ⟨a, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩ [] cont)) :
    step (hostConfigLaunch g cfg inp w) s (.agent a) {
      mem := s.mem
      history := s.history ++ [.issued a ⟨a, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩]
      pending := s.pending
      pc := Function.update s.pc a (some (.ready (cont [none]))) } := by
  have hwithin : ∀ x ∈ ([⟨a, .bump ⟨gridBar r, .add, 1, .atomic .gpu .release⟩, .noValue⟩] : List Emission),
      x.actor.within a := by
    intro x hx; simp only [List.mem_singleton] at hx; subst hx
    cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  exact step.fire hpc hwithin
    (.cons (by intro _ _ _ hm; simp [Event.accesses, gridBar, Bump.accesses] at hm)
      (fun _ q _ _ => no_inFlight_of_no_init hno q) (no_pendingFence_of_nil hpil _)
      (.bump a ⟨gridBar r, .add, 1, .atomic .gpu .release⟩
        (Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r)) (fun _ => rfl))
      (.nil _))

private def waitVal (c : Counter) (old : Nat) : Option MemCell :=
  match c with | .word _ => some (.of .nat old) | _ => none

private theorem cfg_step_wait {g : HostGeo} {cfg : LaunchCfg} {inp : Inputs g} {w : CellWrites}
    {s : Config (PC g)} {a : Agent} {c : Counter} {cmp : Cmp} {n : Nat} {m : Mode}
    {cont : List (Option MemCell) → PC g} {old : Nat}
    (hpil : s.pending = [])
    (hno : ∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t))
    (hpc : s.pc a = some (.waiting ⟨a, .wait c cmp n m, .noValue⟩ [] cont))
    (hacc : Event.AccessibleBy isSymm a (.wait c cmp n m))
    (hread : s.toMachine.count? (hostConfigLaunch g cfg inp w).initialCount c = some old)
    (hena : cmp.holds old n) :
    step (hostConfigLaunch g cfg inp w) s (.agent a) {
      mem := s.mem
      history := s.history ++ [.issued a ⟨a, .wait c cmp n m, .noValue⟩]
      pending := s.pending
      pc := Function.update s.pc a (some (.ready (cont [waitVal c old]))) } := by
  have hwithin : ∀ x ∈ ([⟨a, .wait c cmp n m, .noValue⟩] : List Emission), x.actor.within a := by
    intro x hx; simp only [List.mem_singleton] at hx; subst hx
    cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  exact step.fire hpc hwithin
    (.cons hacc (fun _ q _ _ => no_inFlight_of_no_init hno q) (no_pendingFence_of_nil hpil _)
      (.wait a c cmp n m old hread hena) (.nil _))

/-- Run producers `k = 0 .. n - 1` for a single `(r, ch)` under any `cfg` with `withProdPublish = true`. -/
private theorem run_prods_prefix (g : HostGeo) (cfg : LaunchCfg) (hpub : cfg.withProdPublish = true)
    (inp : Inputs g) (w : CellWrites) (r : Fin g.R) (ch : Fin g.C) :
    ∀ (n : Nat) (_ : n ≤ g.K) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      s.mem.cell (cntCell r.val ch.val) = .of .nat 0 →
      s.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 0 →
      (∀ k : Fin g.K, k.val < n → s.pc (prod g r ch k) = some (.ready (.prodStore ch))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r')) ∧
        (∀ a, (∀ k : Fin g.K, k.val < n → a ≠ prod g r ch k) → s'.pc a = s.pc a) ∧
        (∀ k : Fin g.K, k.val < n → s'.pc (prod g r ch k) = none) ∧
        s'.mem.cell (cntCell r.val ch.val) = (if n = g.K then .of .nat 0 else .of .nat n) ∧
        s'.mem.cell (gemmDoneCell r.val ch.val) = (if n = g.K then .of .nat 1 else .of .nat 0) ∧
        (∀ q : Addr, q ≠ cntCell r.val ch.val → q ≠ gemmDoneCell r.val ch.val →
          (∀ (t : Fin g.ntokens) (k : Fin g.K) (lc : Fin g.BN), q ≠ gemmCell g r.val t.val k.val ch.val lc.val) →
          s'.mem.cell q = s.mem.cell q) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno hcnt hgd _
    exact ⟨[], s, .nil s, hpil, hno, fun _ => rfl, fun _ _ => rfl, fun k hk => by omega,
      by simp [show (0 : Nat) ≠ g.K by have := g.hK; omega, hcnt],
      by simp [show (0 : Nat) ≠ g.K by have := g.hK; omega, hgd], fun _ _ _ _ => rfl⟩
  | succ m ih =>
    intro hle s hpil hno hcnt hgd hpc
    obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcOther1, hpcDone1, hcnt1, hgd1, hmem1⟩ :=
      ih (by omega) s hpil hno hcnt hgd (fun k hk => hpc k (by omega))
    have hmLt : m < g.K := by omega
    let km : Fin g.K := ⟨m, hmLt⟩
    have hmNe : m ≠ g.K := by omega
    rw [if_neg hmNe] at hcnt1 hgd1
    have hpc_km : s1.pc (prod g r ch km) = some (.ready (.prodStore ch)) := by
      rw [hpcOther1 (prod g r ch km) (fun k hk heq => by have := (prod_inj heq).2.2; simp [km, Fin.ext_iff] at this; omega)]
      exact hpc km (by simp [km])
    -- Step 1: `prodStore` segment
    have hstep1 : step (hostConfigLaunch g cfg inp w) s1 (.agent (prod g r ch km)) _ :=
      cfg_step_seg hno1 hpc_km (by simp [program_prod, prodProg, prodStoreSeg])
        (fun q hq => by
          simp only [program_prod, prodProg, ↓reduceIte, prodStoreSeg, Set.empty_union, Set.mem_setOf_eq] at hq
          obtain ⟨t, lc, rfl⟩ := hq; exact accessible_local_global r.val _ "grouped_gemm_out" _)
        (by simp [program_prod, prodProg, prodStoreSeg]; rfl)
    set s2 : Config (PC g) := { s1 with
      mem := writeLocalMap s1.mem (prod g r ch km) "grouped_gemm_out" (prodStoreVal? g inp r ch km)
      history := s1.history ++ [.segment (prod g r ch km) ∅
        { q | ∃ (t : Fin g.ntokens) (lc : Fin g.BN), q = gemmCell g r.val t.val km.val ch.val lc.val }]
      pc := Function.update s1.pc (prod g r ch km)
        (((hostConfigLaunch g cfg inp w).program (prod g r ch km)).next (.prodStore ch) s1.mem).cursor }
    have hstep1' : step (hostConfigLaunch g cfg inp w) s1 (.agent (prod g r ch km)) s2 := by
      simpa [s2, program_prod, prodProg, prodStoreSeg] using hstep1
    have hno2 : ∀ occ ∈ s2.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno1 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
    have hcnt2 : s2.mem.cell (cntCell r.val ch.val) = .of .nat m := by
      rw [prodStoreSeg_cell, if_neg (by simp [cntCell])]; exact hcnt1
    have hgd2 : s2.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 0 := by
      rw [prodStoreSeg_cell, if_neg (by simp [gemmDoneCell])]; exact hgd1
    -- Step 2: `prodCounter` fire
    have hpc2 : s2.pc (prod g r ch km) = some (.waiting (prodCounterEmit cfg.repairCounter g r ch km) []
        fun vs => match vs.head? with
          | some (some c) => if c.readAs .nat = some (g.K - 1) then
              if cfg.withProdPublish then .prodPublish ch else .prodReset ch else .prodDone
          | _ => .prodDone) := by
      simp only [s2, Function.update_self, program_prod, prodProg, ↓reduceIte, Next.cursor]; rfl
    have hstep2 := cfg_step_update (cfg := cfg) (inp := inp) (w := w) (s := s2) hpil1 hno2 hpc2
      (accessible_local_global r.val _ "gemm_counter" ch.val)
    set s3 : Config (PC g) := {
      mem := w.put s2.mem (cntCell r.val ch.val) (.of .nat (m + 1))
      history := s2.history ++ [.issued (prod g r ch km) (prodCounterEmit cfg.repairCounter g r ch km)]
      pending := s2.pending
      pc := Function.update s2.pc (prod g r ch km) (some (.ready (if m = g.K - 1 then .prodPublish ch else .prodDone))) }
    have hstep2' : step (hostConfigLaunch g cfg inp w) s2 (.agent (prod g r ch km)) s3 := by
      rw [hcnt2] at hstep2
      simpa [s3, prodCounterEmit, MemCell.readAs, MemCell.of, hpub] using hstep2
    have hno3 : ∀ occ ∈ s3.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno2 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, prodCounterEmit]
    have hbar3 : ∀ r' : Fin g.R,
        Counter.value (hostConfigLaunch g cfg inp w).initialCount s3.trace (gridBar r') =
        Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r') := fun r' => by
      have ht2 : s2.trace = s1.trace := by simp [s2, Machine.trace, Occurrence.event?]
      have ht3 : s3.trace = s2.trace ++ [(prod g r ch km, (prodCounterEmit cfg.repairCounter g r ch km).event)] := by
        simp [s3, Machine.trace, Occurrence.event?, prodCounterEmit]
      rw [ht3, counterValue_append_none _ _ _ _ (by simp [prodCounterEmit, Event.bump?]), ht2, hbar1 r']
    have hmem3 : ∀ q : Addr, q ≠ cntCell r.val ch.val → q ≠ gemmDoneCell r.val ch.val →
        (∀ (t : Fin g.ntokens) (k : Fin g.K) (lc : Fin g.BN), q ≠ gemmCell g r.val t.val k.val ch.val lc.val) →
        s3.mem.cell q = s.mem.cell q := by
      intro q hqc hqg hqgemm
      change (w.put s2.mem (cntCell r.val ch.val) _).cell q = _
      rw [w.read_other _ _ _ _ hqc]
      change (writeLocalMap s1.mem (prod g r ch km) "grouped_gemm_out" _).cell q = _
      rw [prodStoreSeg_cell]
      split_ifs with hcond
      · cases hv : prodStoreVal? g inp r ch km q.offset with
        | none => exact hmem1 q hqc hqg hqgemm
        | some _ =>
          obtain ⟨t, lc, ho⟩ := (prodStoreVal?_isSome_iff g inp r ch km q.offset).mp (by simp [hv])
          exact False.elim (hqgemm t km lc (by cases q; cases hcond.1; cases hcond.2; cases ho; rfl))
      · exact hmem1 q hqc hqg hqgemm
    by_cases hlast : m + 1 = g.K
    · -- Last producer: `prodPublish` seg → `prodPublish` fire → `prodReset` seg!
      have hml : m = g.K - 1 := by omega
      have hpc3 : s3.pc (prod g r ch km) = some (.ready (.prodPublish ch)) := by simp [s3, hml]
      have hstep3 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno3 hpc3 (by simp [program_prod, prodProg, emptySeg])
        (fun _ hq => by simp [program_prod, prodProg, emptySeg] at hq)
        (by simp [program_prod, prodProg, emptySeg]; rfl)
      set s4 : Config (PC g) := { s3 with
        history := s3.history ++ [.segment (prod g r ch km) ∅ ∅]
        pc := Function.update s3.pc (prod g r ch km)
          (some (.waiting (prodPublishEmit g r ch km) [] fun _ => .prodReset ch)) }
      have hstep3' : step (hostConfigLaunch g cfg inp w) s3 (.agent (prod g r ch km)) s4 := by
        simpa [s4, program_prod, prodProg, emptySeg, Next.cursor] using hstep3
      have hno4 : ∀ occ ∈ s4.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
        intro occ hocc b t
        rcases List.mem_append.mp hocc with h | h
        · exact hno3 occ h b t
        · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
      have hgd4 : s4.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 0 := by
        change (w.put s2.mem (cntCell r.val ch.val) _).cell (gemmDoneCell r.val ch.val) = _
        rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, cntCell])]; exact hgd2
      have hpc4 : s4.pc (prod g r ch km) = some (.waiting (prodPublishEmit g r ch km) [] fun _ => .prodReset ch) := by
        simp [s4]
      have hstep4 := cfg_step_update (cfg := cfg) (inp := inp) (w := w) (s := s4) hpil1 hno4
        hpc4 (accessible_local_global r.val _ "gemm_done_flag" ch.val)
      set s5 : Config (PC g) := {
        mem := w.put s4.mem (gemmDoneCell r.val ch.val) (.of .nat 1)
        history := s4.history ++ [.issued (prod g r ch km) (prodPublishEmit g r ch km)]
        pending := s4.pending
        pc := Function.update s4.pc (prod g r ch km) (some (.ready (.prodReset ch))) }
      have hstep4' : step (hostConfigLaunch g cfg inp w) s4 (.agent (prod g r ch km)) s5 := by
        rw [hgd4] at hstep4
        simpa [s5, prodPublishEmit, MemCell.readAs, MemCell.of] using hstep4
      have hno5 : ∀ occ ∈ s5.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
        intro occ hocc b t
        rcases List.mem_append.mp hocc with h | h
        · exact hno4 occ h b t
        · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, prodPublishEmit]
      have hpc5 : s5.pc (prod g r ch km) = some (.ready (.prodReset ch)) := by simp [s5]
      have hstep5 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno5 hpc5
        (by simp [program_prod, prodProg, prodResetSeg])
        (fun q hq => by
          simp only [program_prod, prodProg, ↓reduceIte, prodResetSeg, Set.empty_union, Set.mem_singleton_iff] at hq
          subst hq; exact accessible_local_global r.val _ "gemm_counter" ch.val)
        (by simp [program_prod, prodProg, prodResetSeg]; rfl)
      set s6 : Config (PC g) := { s5 with
        mem := writeLocalMap s5.mem (prod g r ch km) "gemm_counter" (fun o => if o = ch.val then some (.of .nat 0) else none)
        history := s5.history ++ [.segment (prod g r ch km) ∅ {cntCell r.val ch.val}]
        pc := Function.update s5.pc (prod g r ch km) none }
      have hstep5' : step (hostConfigLaunch g cfg inp w) s5 (.agent (prod g r ch km)) s6 := by
        simpa [s6, program_prod, prodProg, prodResetSeg, Next.cursor] using hstep5
      refine ⟨sc1 ++ [.agent (prod g r ch km), .agent (prod g r ch km), .agent (prod g r ch km),
          .agent (prod g r ch km), .agent (prod g r ch km)], s6,
        run_trans hrun1 (.cons hstep1' (.cons hstep2' (.cons hstep3' (.cons hstep4' (.cons hstep5' (.nil _)))))),
        hpil1, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro occ hocc b t
        rcases List.mem_append.mp hocc with h | h
        · exact hno5 occ h b t
        · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
      · intro r'
        have ht4 : s4.trace = s3.trace := by simp [s4, Machine.trace, Occurrence.event?]
        have ht5 : s5.trace = s4.trace ++ [(prod g r ch km, (prodPublishEmit g r ch km).event)] := by
          simp [s5, Machine.trace, Occurrence.event?, prodPublishEmit]
        have ht6 : s6.trace = s5.trace := by simp [s6, Machine.trace, Occurrence.event?]
        rw [ht6, ht5, counterValue_append_none _ _ _ _ (by simp [prodPublishEmit, Event.bump?]), ht4, hbar3 r']
      · intro a ha
        have hne : a ≠ prod g r ch km := ha km (by omega)
        simp only [s6, s5, s4, s3, s2, Function.update_of_ne hne]
        exact hpcOther1 a (fun k hk => ha k (by omega))
      · intro k hk
        by_cases heq : k.val = m
        · have hkeq : k = km := Fin.ext heq; subst hkeq; simp [s6]
        · have hne : prod g r ch k ≠ prod g r ch km := fun h => heq (congrArg Fin.val (prod_inj h).2.2)
          simp only [s6, s5, s4, s3, s2, Function.update_of_ne hne]
          exact hpcDone1 k (by omega)
      · rw [if_pos hlast]; dsimp only [s6]; rw [prodResetSeg_cell]; simp
      · rw [if_pos hlast]; dsimp only [s6]
        rw [prodResetSeg_cell, if_neg (by simp [gemmDoneCell, cntCell])]; exact w.read_same _ _ _
      · intro q hqc hqg hqgemm
        dsimp only [s6]
        rw [prodResetSeg_cell, if_neg hqc]
        dsimp only [s5]
        rw [w.read_other _ _ _ _ hqg]
        exact hmem3 q hqc hqg hqgemm
    · -- Non-last producer: `prodDone` empty seg!
      have hml : m ≠ g.K - 1 := by omega
      have hpc3 : s3.pc (prod g r ch km) = some (.ready .prodDone) := by simp [s3, hml]
      have hstep3 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno3 hpc3 (by simp [program_prod, prodProg, emptySeg])
        (fun _ hq => by simp [program_prod, prodProg, emptySeg] at hq)
        (by simp [program_prod, prodProg, emptySeg]; rfl)
      set s4 : Config (PC g) := { s3 with
        history := s3.history ++ [.segment (prod g r ch km) ∅ ∅]
        pc := Function.update s3.pc (prod g r ch km) none }
      have hstep3' : step (hostConfigLaunch g cfg inp w) s3 (.agent (prod g r ch km)) s4 := by
        simpa [s4, program_prod, prodProg, emptySeg, Next.cursor] using hstep3
      refine ⟨sc1 ++ [.agent (prod g r ch km), .agent (prod g r ch km), .agent (prod g r ch km)], s4,
        run_trans hrun1 (.cons hstep1' (.cons hstep2' (.cons hstep3' (.nil _)))),
        hpil1, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · intro occ hocc b t
        rcases List.mem_append.mp hocc with h | h
        · exact hno3 occ h b t
        · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
      · intro r'
        have ht4 : s4.trace = s3.trace := by simp [s4, Machine.trace, Occurrence.event?]
        rw [ht4, hbar3 r']
      · intro a ha
        have hne : a ≠ prod g r ch km := ha km (by simp [km])
        simp only [s4, s3, s2, Function.update_of_ne hne]
        exact hpcOther1 a (fun k hk => ha k (by omega))
      · intro k hk
        by_cases heq : k.val = m
        · have hkeq : k = km := Fin.ext heq; subst hkeq; simp [s4]
        · have hne : prod g r ch k ≠ prod g r ch km := fun h => heq (congrArg Fin.val (prod_inj h).2.2)
          simp only [s4, s3, s2, Function.update_of_ne hne]
          exact hpcDone1 k (by omega)
      · rw [if_neg hlast]; exact w.read_same _ _ _
      · rw [if_neg hlast]
        change (w.put s2.mem (cntCell r.val ch.val) _).cell (gemmDoneCell r.val ch.val) = _
        rw [w.read_other _ _ _ _ (by simp [gemmDoneCell, cntCell])]; exact hgd2
      · intro q hqc hqg hqgemm; exact hmem3 q hqc hqg hqgemm

/-- Run all producers for chunk `ch` across all ranks `r = 0 .. n - 1`. -/
private theorem run_prods_chunk_ranks (g : HostGeo) (cfg : LaunchCfg) (hpub : cfg.withProdPublish = true)
    (inp : Inputs g) (w : CellWrites) (ch : Fin g.C) :
    ∀ (n : Nat) (_ : n ≤ g.R) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      (∀ r : Fin g.R, r.val < n → s.mem.cell (cntCell r.val ch.val) = .of .nat 0 ∧
        s.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 0) →
      (∀ (r : Fin g.R) (k : Fin g.K), r.val < n → s.pc (prod g r ch k) = some (.ready (.prodStore ch))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r')) ∧
        (∀ a, (∀ (r : Fin g.R) (k : Fin g.K), r.val < n → a ≠ prod g r ch k) → s'.pc a = s.pc a) ∧
        (∀ (r : Fin g.R) (k : Fin g.K), r.val < n → s'.pc (prod g r ch k) = none) ∧
        (∀ r : Fin g.R, r.val < n → s'.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
        (∀ q : Addr,
          (∀ r : Fin g.R, r.val < n → q ≠ cntCell r.val ch.val ∧ q ≠ gemmDoneCell r.val ch.val) →
          (∀ (r : Fin g.R) (t : Fin g.ntokens) (k : Fin g.K) (lc : Fin g.BN),
            q ≠ gemmCell g r.val t.val k.val ch.val lc.val) →
          s'.mem.cell q = s.mem.cell q) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _ _
    exact ⟨[], s, .nil s, hpil, hno, fun _ => rfl, fun _ _ => rfl, fun _ _ h => by omega,
      fun _ h => by omega, fun _ _ _ => rfl⟩
  | succ m ih =>
    intro hle s hpil hno hclr hpc
    obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcOther1, hpcDone1, hgd1, hmem1⟩ :=
      ih (by omega) s hpil hno (fun r hr => hclr r (by omega)) (fun r k hr => hpc r k (by omega))
    let rm : Fin g.R := ⟨m, by omega⟩
    have hcnt_m : s1.mem.cell (cntCell m ch.val) = .of .nat 0 := by
      rw [hmem1 (cntCell m ch.val) (fun r hr => by
        constructor
        · intro h; exact Nat.lt_irrefl _ (Space.global.inj (congrArg Addr.space h) ▸ hr)
        · simp [cntCell, gemmDoneCell]) (fun _ _ _ _ => by simp [cntCell, gemmCell])]
      exact (hclr rm (by simp [rm])).1
    have hgd_m : s1.mem.cell (gemmDoneCell m ch.val) = .of .nat 0 := by
      rw [hmem1 (gemmDoneCell m ch.val) (fun r hr => by
        constructor
        · simp [gemmDoneCell, cntCell]
        · intro h; exact Nat.lt_irrefl _ (Space.global.inj (congrArg Addr.space h) ▸ hr))
        (fun _ _ _ _ => by simp [gemmDoneCell, gemmCell])]
      exact (hclr rm (by simp [rm])).2
    have hpc_m : ∀ k : Fin g.K, k.val < g.K → s1.pc (prod g rm ch k) = some (.ready (.prodStore ch)) := by
      intro k _
      rw [hpcOther1 (prod g rm ch k) (fun r' k' hr' heq => by
        have := (prod_inj heq).1; simp [rm, Fin.ext_iff] at this; omega)]
      exact hpc rm k (by simp [rm])
    obtain ⟨sc2, s2, hrun2, hpil2, hno2, hbar2, hpcOther2, hpcDone2, _, hgd2, hmem2⟩ :=
      run_prods_prefix g cfg hpub inp w rm ch g.K (le_refl _) s1 hpil1 hno1 hcnt_m hgd_m hpc_m
    rw [if_pos rfl] at hgd2
    refine ⟨sc1 ++ sc2, s2, run_trans hrun1 hrun2, hpil2, hno2, fun r' => (hbar2 r').trans (hbar1 r'), ?_, ?_, ?_, ?_⟩
    · intro a ha
      rw [hpcOther2 a (fun k _ => ha rm k (by simp [rm]))]
      exact hpcOther1 a (fun r' k' hr' => ha r' k' (by omega))
    · intro r' k' hr'
      by_cases heq : r'.val = m
      · have hreq : r' = rm := Fin.ext heq; subst hreq; exact hpcDone2 k' k'.isLt
      · rw [hpcOther2 (prod g r' ch k') (fun k'' _ h => heq (congrArg Fin.val (prod_inj h).1))]
        exact hpcDone1 r' k' (by omega)
    · intro r' hr'
      by_cases heq : r'.val = m
      · have hreq : r' = rm := Fin.ext heq; subst hreq; exact hgd2
      · rw [hmem2 (gemmDoneCell r'.val ch.val) (by simp [gemmDoneCell, cntCell])
          (by intro h; simp [gemmDoneCell, rm] at h; exact heq h)
          (fun _ _ _ => by simp [gemmDoneCell, gemmCell])]
        exact hgd1 r' (by omega)
    · intro q hq1 hq2
      rw [hmem2 q (hq1 rm (by simp [rm])).1 (hq1 rm (by simp [rm])).2 (fun t k lc => hq2 rm t k lc)]
      exact hmem1 q (fun r hr => hq1 r (by omega)) hq2

/-- Run all producers across ALL chunks `ch = 0 .. n - 1` and all ranks! -/
private theorem run_all_prods (g : HostGeo) (cfg : LaunchCfg) (hpub : cfg.withProdPublish = true)
    (inp : Inputs g) (w : CellWrites) :
    ∀ (n : Nat) (_ : n ≤ g.C) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      (∀ (r : Fin g.R) (ch : Fin g.C), ch.val < n →
        s.mem.cell (cntCell r.val ch.val) = .of .nat 0 ∧
        s.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 0) →
      (∀ (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K), ch.val < n →
        s.pc (prod g r ch k) = some (.ready (.prodStore ch))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r')) ∧
        (∀ a, (∀ (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K), ch.val < n → a ≠ prod g r ch k) → s'.pc a = s.pc a) ∧
        (∀ (r : Fin g.R) (ch : Fin g.C) (k : Fin g.K), ch.val < n → s'.pc (prod g r ch k) = none) ∧
        (∀ (r : Fin g.R) (ch : Fin g.C), ch.val < n → s'.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) ∧
        (∀ q : Addr,
          (∀ (r : Fin g.R) (ch : Fin g.C), ch.val < n → q ≠ cntCell r.val ch.val ∧ q ≠ gemmDoneCell r.val ch.val) →
          (∀ (r : Fin g.R) (t : Fin g.ntokens) (k : Fin g.K) (ch : Fin g.C) (lc : Fin g.BN),
            q ≠ gemmCell g r.val t.val k.val ch.val lc.val) →
          s'.mem.cell q = s.mem.cell q) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _ _
    exact ⟨[], s, .nil s, hpil, hno, fun _ => rfl, fun _ _ => rfl, fun _ _ _ h => by omega,
      fun _ _ h => by omega, fun _ _ _ => rfl⟩
  | succ m ih =>
    intro hle s hpil hno hclr hpc
    obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcOther1, hpcDone1, hgd1, hmem1⟩ :=
      ih (by omega) s hpil hno (fun r ch h => hclr r ch (by omega)) (fun r ch k h => hpc r ch k (by omega))
    let chm : Fin g.C := ⟨m, by omega⟩
    have hclr_m : ∀ r : Fin g.R, r.val < g.R →
        s1.mem.cell (cntCell r.val m) = .of .nat 0 ∧ s1.mem.cell (gemmDoneCell r.val m) = .of .nat 0 := by
      intro r _
      constructor
      · rw [hmem1 (cntCell r.val m) (fun _ ch' hch' => ⟨by intro h; simp [cntCell] at h; omega, by simp [cntCell, gemmDoneCell]⟩)
          (fun _ _ _ _ _ => by simp [cntCell, gemmCell])]
        exact (hclr r chm (by simp [chm])).1
      · rw [hmem1 (gemmDoneCell r.val m) (fun _ ch' hch' => ⟨by simp [gemmDoneCell, cntCell], by intro h; simp [gemmDoneCell] at h; omega⟩)
          (fun _ _ _ _ _ => by simp [gemmDoneCell, gemmCell])]
        exact (hclr r chm (by simp [chm])).2
    have hpc_m : ∀ (r : Fin g.R) (k : Fin g.K), r.val < g.R → s1.pc (prod g r chm k) = some (.ready (.prodStore chm)) := by
      intro r k _
      rw [hpcOther1 (prod g r chm k) (fun r' ch' k' hch' heq => by
        have := (prod_inj heq).2.1; simp [chm, Fin.ext_iff] at this; omega)]
      exact hpc r chm k (by simp [chm])
    obtain ⟨sc2, s2, hrun2, hpil2, hno2, hbar2, hpcOther2, hpcDone2, hgd2, hmem2⟩ :=
      run_prods_chunk_ranks g cfg hpub inp w chm g.R (le_refl _) s1 hpil1 hno1 hclr_m hpc_m
    refine ⟨sc1 ++ sc2, s2, run_trans hrun1 hrun2, hpil2, hno2, fun r' => (hbar2 r').trans (hbar1 r'), ?_, ?_, ?_, ?_⟩
    · intro a ha
      rw [hpcOther2 a (fun r k _ => ha r chm k (by simp [chm]))]
      exact hpcOther1 a (fun r ch k hch => ha r ch k (by omega))
    · intro r ch k hch
      by_cases heq : ch.val = m
      · have hcheq : ch = chm := Fin.ext heq; subst hcheq; exact hpcDone2 r k r.isLt
      · rw [hpcOther2 (prod g r ch k) (fun r' k' _ h => heq (congrArg Fin.val (prod_inj h).2.1))]
        exact hpcDone1 r ch k (by omega)
    · intro r ch hch
      by_cases heq : ch.val = m
      · have hcheq : ch = chm := Fin.ext heq; subst hcheq; exact hgd2 r r.isLt
      · rw [hmem2 (gemmDoneCell r.val ch.val)
          (fun r' _ => ⟨by simp [gemmDoneCell, cntCell], by intro h; simp [gemmDoneCell, chm] at h; exact heq h.2⟩)
          (fun _ _ _ _ => by simp [gemmDoneCell, gemmCell])]
        exact hgd1 r ch (by omega)
    · intro q hq1 hq2
      rw [hmem2 q (fun r _ => hq1 r chm (by simp [chm])) (fun r t k lc => hq2 r t k chm lc)]
      exact hmem1 q (fun r ch hch => hq1 r ch (by omega)) hq2

/-- Generic per-rank/per-CTA runner for consumers during one chunk `ch` under `cfg` with
`withPreBarrier = true`, `withPostBarrier = true` (leaving `maskTailRows` and `tileCols?` arbitrary!). -/
private theorem run_cons_phase1_rank (g : HostGeo) (cfg : LaunchCfg) (hpre : cfg.withPreBarrier = true)
    (inp : Inputs g) (w : CellWrites) (r : Fin g.R) (ch : Fin g.C) :
    ∀ (n : Nat) (_ : n ≤ g.P) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      s.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1 →
      (∀ p : Fin g.P, p.val < n → s.pc (cons g r p) = some (.waiting (consGemmWaitEmit g r p ch) [] fun _ => .consLocalReduce ch)) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r') + if r' = r then n else 0) ∧
        (∀ a, (∀ p : Fin g.P, p.val < n → a ≠ cons g r p) → s'.pc a = s.pc a) ∧
        (∀ p : Fin g.P, p.val < n → s'.pc (cons g r p) = some (.ready (.consPreWait ch))) ∧
        (∀ q : Addr, q.region ≠ "symm_reduce_buffer" → s'.mem.cell q = s.mem.cell q) ∧
        (∀ (r' : Fin g.R) (row col : Nat), col < g.N → (r' ≠ r ∨ ¬ colActiveInChunk g cfg ch col) →
          s'.mem.cell ⟨.global r'.val, "symm_reduce_buffer", row * g.N + col⟩ =
          s.mem.cell ⟨.global r'.val, "symm_reduce_buffer", row * g.N + col⟩) ∧
        (cfg.maskTailRows = false → cfg.tileCols? = none → ch = chZero g →
          (g.tailRow / g.BM) % g.P < n →
          s'.mem.cell (reduceCell g r.val g.tailRow 0 0) =
            MemCell.real (∑ k : Fin g.K, readReal s.mem (gemmCell g r.val g.tailRow k.val 0 0))) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _ _
    exact ⟨[], s, .nil s, hpil, hno, fun _ => by simp, fun _ _ => rfl, fun _ h => by omega,
      fun _ _ => rfl, fun _ _ _ _ _ => rfl, fun _ _ _ h => by omega⟩
  | succ m ih =>
    intro hle s hpil hno hgd hpc
    obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcOther1, hpcDone1, hmemOther1, hmemRed1, htail1⟩ :=
      ih (by omega) s hpil hno hgd (fun p hp => hpc p (by omega))
    let pm : Fin g.P := ⟨m, by omega⟩
    have hpc_pm : s1.pc (cons g r pm) = some (.waiting (consGemmWaitEmit g r pm ch) [] fun _ => .consLocalReduce ch) := by
      rw [hpcOther1 (cons g r pm) (fun p hp heq => by have := (cons_inj heq).2; simp [pm, Fin.ext_iff] at this; omega)]
      exact hpc pm (by simp [pm])
    have hgd1 : s1.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1 := by
      rw [hmemOther1 (gemmDoneCell r.val ch.val) (by simp [gemmDoneCell])]; exact hgd
    -- Step 1: wait on `gemmDoneCell`
    have hstep1 := cfg_step_wait (cfg := cfg) (inp := inp) (w := w) hpil1 hno1 hpc_pm
      (by intro _ q _ hm; simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
          exact accessible_local_global r.val [pm.val] "gemm_done_flag" ch.val)
      (by simp only [Machine.count?]; rw [hgd1]; simp [MemCell.readAs, MemCell.of]) rfl
    set s2 : Config (PC g) := {
      mem := s1.mem
      history := s1.history ++ [.issued (cons g r pm) (consGemmWaitEmit g r pm ch)]
      pending := s1.pending
      pc := Function.update s1.pc (cons g r pm) (some (.ready (.consLocalReduce ch))) }
    have hstep1' : step (hostConfigLaunch g cfg inp w) s1 (.agent (cons g r pm)) s2 := by
      simpa [s2, consGemmWaitEmit] using hstep1
    have hno2 : ∀ occ ∈ s2.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno1 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consGemmWaitEmit]
    -- Step 2: `consLocalReduce` seg
    have hpc2 : s2.pc (cons g r pm) = some (.ready (.consLocalReduce ch)) := by simp [s2]
    have hstep2 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno2 hpc2
      (by simp [program_cons, consProg, consLocalReduceSeg])
      (fun q hq => by
        simp only [program_cons, consProg, consLocalReduceSeg, consLocalReduceReads, consLocalReduceWrites,
          Set.mem_union, Set.mem_setOf_eq] at hq
        rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
        · exact accessible_local_global r.val [pm.val] "grouped_gemm_out" _
        · exact accessible_local_global r.val [pm.val] "symm_reduce_buffer" _)
      (by simp [program_cons, consProg, consLocalReduceSeg]; rfl)
    set s3 : Config (PC g) := { s2 with
      mem := writeLocalMap s2.mem (cons g r pm) "symm_reduce_buffer" (consLocalReduceVal? g cfg r pm ch s2.mem)
      history := s2.history ++ [.segment (cons g r pm) (consLocalReduceReads g cfg r pm ch)
        (consLocalReduceWrites g cfg r pm ch)]
      pc := Function.update s2.pc (cons g r pm) (some (.waiting (consBarArriveEmit g r pm) [] fun _ => .consPreWait ch)) }
    have hstep2' : step (hostConfigLaunch g cfg inp w) s2 (.agent (cons g r pm)) s3 := by
      simpa [s3, program_cons, consProg, hpre, consLocalReduceSeg, Next.cursor] using hstep2
    have hno3 : ∀ occ ∈ s3.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno2 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
    -- Step 3: `consBarArriveEmit`
    have hpc3 : s3.pc (cons g r pm) = some (.waiting (consBarArriveEmit g r pm) [] fun _ => .consPreWait ch) := by
      simp [s3]
    have hstep3 := cfg_step_bump (cfg := cfg) (inp := inp) (w := w) (s := s3) hpil1 hno3 hpc3
    set s4 : Config (PC g) := {
      mem := s3.mem
      history := s3.history ++ [.issued (cons g r pm) (consBarArriveEmit g r pm)]
      pending := s3.pending
      pc := Function.update s3.pc (cons g r pm) (some (.ready (.consPreWait ch))) }
    have hstep3' : step (hostConfigLaunch g cfg inp w) s3 (.agent (cons g r pm)) s4 := by
      simpa [s4, consBarArriveEmit] using hstep3
    refine ⟨sc1 ++ [.agent (cons g r pm), .agent (cons g r pm), .agent (cons g r pm)], s4,
      run_trans hrun1 (.cons hstep1' (.cons hstep2' (.cons hstep3' (.nil _)))),
      hpil1, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno3 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consBarArriveEmit]
    · intro r'
      have ht2 : s2.trace = s1.trace ++ [(cons g r pm, (consGemmWaitEmit g r pm ch).event)] := by
        simp [s2, Machine.trace, Occurrence.event?, consGemmWaitEmit]
      have ht3 : s3.trace = s2.trace := by simp [s3, Machine.trace, Occurrence.event?]
      have ht4 : s4.trace = s3.trace ++ [(cons g r pm, (consBarArriveEmit g r pm).event)] := by
        simp [s4, Machine.trace, Occurrence.event?, consBarArriveEmit]
      rw [ht4, counterValue_append_bar, ht3, ht2,
        counterValue_append_none _ _ _ _ (by simp [consGemmWaitEmit, Event.bump?]), hbar1 r']
      split_ifs <;> omega
    · intro a ha
      have hne : a ≠ cons g r pm := ha pm (by simp [pm])
      simp only [s4, s3, s2, Function.update_of_ne hne]
      exact hpcOther1 a (fun p hp => ha p (by omega))
    · intro p hp
      by_cases heq : p.val = m
      · have hpeq : p = pm := Fin.ext heq; subst hpeq; simp [s4]
      · have hne : cons g r p ≠ cons g r pm := fun h => heq (congrArg Fin.val (cons_inj h).2)
        simp only [s4, s3, s2, Function.update_of_ne hne]
        exact hpcDone1 p (by omega)
    · intro q hreg
      change (writeLocalMap s1.mem (cons g r pm) "symm_reduce_buffer" _).cell q = _
      rw [consLocalReduceSeg_cell, if_neg (by intro h; exact hreg h.2)]
      exact hmemOther1 q hreg
    · intro r' row col hcolLt hcond
      change (writeLocalMap s1.mem (cons g r pm) "symm_reduce_buffer" _).cell _ = _
      rw [consLocalReduceSeg_cell]
      split_ifs with h1
      · cases hv : consLocalReduceVal? g cfg r pm ch s1.mem (row * g.N + col) with
        | none => exact hmemRed1 r' row col hcolLt hcond
        | some _ =>
          obtain ⟨row', col', _, hcol', hoff⟩ :=
            (consLocalReduceVal?_isSome_iff g cfg r pm ch s1.mem _).mp (Option.isSome_iff_exists.mpr ⟨_, hv⟩)
          have hr' : r' = r := Fin.ext (Space.global.inj h1.1)
          rcases hcond with hne | hnotCol
          · exact False.elim (hne hr')
          · have hcolEq : col = col' := (mixed_radix_inj hcolLt hcol'.1 hoff).2
            exact False.elim (hnotCol (hcolEq ▸ hcol'))
      · exact hmemRed1 r' row col hcolLt hcond
    · intro hmask htc hch0 hmodLt
      subst hch0
      change (writeLocalMap s1.mem (cons g r pm) "symm_reduce_buffer" _).cell (reduceCell g r.val g.tailRow 0 0) = _
      rw [consLocalReduceSeg_cell]
      by_cases heq : (g.tailRow / g.BM) % g.P = m
      · simp only [reduceCell, and_self, ↓reduceIte]
        have hdiv : tokColOff g g.tailRow 0 0 / g.N = g.tailRow := by
          simp [tokColOff, Nat.mul_div_left _ g.N_pos]
        have hmod : tokColOff g g.tailRow 0 0 % g.N = 0 := by
          simp [tokColOff]
        have hrow : rowOwnedByCTABool g cfg pm g.tailRow = true := by
          rw [rowOwnedByCTABool_eq_true_iff]
          exact ⟨g.tailRow_lt_padded, heq, fun h => by simp [hmask] at h⟩
        have hcol : colActiveInChunkBool g cfg (chZero g) 0 = true := by
          rw [colActiveInChunkBool_eq_true_iff]
          exact ⟨g.N_pos, by simp [chZero], by simp [chZero, effTileCols, htc]; exact g.hBN⟩
        unfold consLocalReduceVal?
        simp only [hdiv, hmod, hrow, hcol, Bool.and_self, ↓reduceIte]
        congr 1
        refine Finset.sum_congr rfl fun k _ => ?_
        have hgemm : s1.mem.cell (gemmCell g r.val g.tailRow k.val 0 0) = s.mem.cell (gemmCell g r.val g.tailRow k.val 0 0) :=
          hmemOther1 _ (by simp [gemmCell])
        simp only [readReal, gemmCell, gemmOff, Nat.zero_mul, Nat.add_zero] at hgemm ⊢
        rw [hgemm]
      · have hnot : rowOwnedByCTABool g cfg pm g.tailRow = false := by
          cases h : rowOwnedByCTABool g cfg pm g.tailRow with
          | false => rfl
          | true =>
            have h1 := (rowOwnedByCTABool_eq_true_iff g cfg pm g.tailRow).mp h
            exact False.elim (heq h1.2.1)
        have hdiv : tokColOff g g.tailRow 0 0 / g.N = g.tailRow := by
          simp [tokColOff, Nat.mul_div_left _ g.N_pos]
        simp only [reduceCell, and_self, ↓reduceIte, consLocalReduceVal?, hdiv, hnot, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
        exact htail1 hmask htc rfl (by omega)

/-- Generic helper: run a 1-step or multi-step pure-PC / no-memory-change loop over `p = 0..n-1` on rank `r`. -/
private theorem run_cons_init_rank (g : HostGeo) (cfg : LaunchCfg) (inp : Inputs g) (w : CellWrites) (r : Fin g.R) :
    ∀ (n : Nat) (_ : n ≤ g.P) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      (∀ p : Fin g.P, p.val < n → s.pc (cons g r p) = some (.ready (.consGemmWait (chZero g)))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.mem = s.mem ∧ s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        s'.trace = s.trace ∧
        (∀ a, (∀ p : Fin g.P, p.val < n → a ≠ cons g r p) → s'.pc a = s.pc a) ∧
        (∀ p : Fin g.P, p.val < n → s'.pc (cons g r p) =
          some (.waiting (consGemmWaitEmit g r p (chZero g)) [] fun _ => .consLocalReduce (chZero g))) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _
    exact ⟨[], s, .nil s, rfl, hpil, hno, rfl, fun _ _ => rfl, fun _ h => by omega⟩
  | succ m ih =>
    intro hle s hpil hno hpc
    obtain ⟨sc1, s1, hrun1, hmem1, hpil1, hno1, htr1, hpcO1, hpcD1⟩ :=
      ih (by omega) s hpil hno (fun p hp => hpc p (by omega))
    let pm : Fin g.P := ⟨m, by omega⟩
    have hpc_pm : s1.pc (cons g r pm) = some (.ready (.consGemmWait (chZero g))) := by
      rw [hpcO1 (cons g r pm) (fun p hp h => by have := (cons_inj h).2; simp [pm, Fin.ext_iff] at this; omega)]
      exact hpc pm (by simp [pm])
    have hstep := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno1 hpc_pm (by simp [program_cons, consProg, emptySeg])
      (fun _ hq => by simp [program_cons, consProg, emptySeg] at hq)
      (by simp [program_cons, consProg, emptySeg]; rfl)
    set s2 : Config (PC g) := { s1 with
      history := s1.history ++ [.segment (cons g r pm) ∅ ∅]
      pc := Function.update s1.pc (cons g r pm)
        (some (.waiting (consGemmWaitEmit g r pm (chZero g)) [] fun _ => .consLocalReduce (chZero g))) }
    have hstep' : step (hostConfigLaunch g cfg inp w) s1 (.agent (cons g r pm)) s2 := by
      simpa [s2, program_cons, consProg, emptySeg, Next.cursor] using hstep
    refine ⟨sc1 ++ [.agent (cons g r pm)], s2, run_trans hrun1 (.cons hstep' (.nil _)), hmem1, hpil1, ?_,
      (show s2.trace = s1.trace by simp [s2, Machine.trace, Occurrence.event?]).trans htr1, ?_, ?_⟩
    · intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno1 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
    · intro a ha
      rw [show s2.pc a = s1.pc a from Function.update_of_ne (ha pm (by simp [pm])) _ _]
      exact hpcO1 a (fun p hp => ha p (by omega))
    · intro p hp
      by_cases heq : p.val = m
      · have : p = pm := Fin.ext heq; subst this; simp [s2]
      · rw [show s2.pc (cons g r p) = s1.pc (cons g r p) from
          Function.update_of_ne (fun h => heq (congrArg Fin.val (cons_inj h).2)) _ _]
        exact hpcD1 p (by omega)

private theorem run_cons_init_all (g : HostGeo) (cfg : LaunchCfg) (inp : Inputs g) (w : CellWrites) :
    ∀ (n : Nat) (_ : n ≤ g.R) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      (∀ (r : Fin g.R) (p : Fin g.P), r.val < n → s.pc (cons g r p) = some (.ready (.consGemmWait (chZero g)))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.mem = s.mem ∧ s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        s'.trace = s.trace ∧
        (∀ a, (∀ (r : Fin g.R) (p : Fin g.P), r.val < n → a ≠ cons g r p) → s'.pc a = s.pc a) ∧
        (∀ (r : Fin g.R) (p : Fin g.P), r.val < n → s'.pc (cons g r p) =
          some (.waiting (consGemmWaitEmit g r p (chZero g)) [] fun _ => .consLocalReduce (chZero g))) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _
    exact ⟨[], s, .nil s, rfl, hpil, hno, rfl, fun _ _ => rfl, fun _ _ h => by omega⟩
  | succ m ih =>
    intro hle s hpil hno hpc
    obtain ⟨sc1, s1, hrun1, hmem1, hpil1, hno1, htr1, hpcO1, hpcD1⟩ :=
      ih (by omega) s hpil hno (fun r p hr => hpc r p (by omega))
    let rm : Fin g.R := ⟨m, by omega⟩
    have hpc_rm : ∀ p : Fin g.P, p.val < g.P → s1.pc (cons g rm p) = some (.ready (.consGemmWait (chZero g))) := fun p _ => by
      rw [hpcO1 (cons g rm p) (fun r' p' hr' h => by have := (cons_inj h).1; simp [rm, Fin.ext_iff] at this; omega)]
      exact hpc rm p (by simp [rm])
    obtain ⟨sc2, s2, hrun2, hmem2, hpil2, hno2, htr2, hpcO2, hpcD2⟩ :=
      run_cons_init_rank g cfg inp w rm g.P (le_refl _) s1 hpil1 hno1 hpc_rm
    refine ⟨sc1 ++ sc2, s2, run_trans hrun1 hrun2, hmem2.trans hmem1, hpil2, hno2, htr2.trans htr1, ?_, ?_⟩
    · intro a ha
      rw [hpcO2 a (fun p _ => ha rm p (by simp [rm]))]; exact hpcO1 a (fun r' p' hr' => ha r' p' (by omega))
    · intro r p hr
      by_cases heq : r.val = m
      · have : r = rm := Fin.ext heq; subst this; exact hpcD2 p p.isLt
      · rw [hpcO2 (cons g r p) (fun p' _ h => heq (congrArg Fin.val (cons_inj h).1))]
        exact hpcD1 r p (by omega)

/-- Phase 1 across all ranks `r = 0..n-1` for chunk `ch`. -/
private theorem run_cons_phase1_all (g : HostGeo) (cfg : LaunchCfg) (hpre : cfg.withPreBarrier = true)
    (inp : Inputs g) (w : CellWrites) (ch : Fin g.C) :
    ∀ (n : Nat) (_ : n ≤ g.R) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      (∀ r : Fin g.R, r.val < n → s.mem.cell (gemmDoneCell r.val ch.val) = .of .nat 1) →
      (∀ (r : Fin g.R) (p : Fin g.P), r.val < n →
        s.pc (cons g r p) = some (.waiting (consGemmWaitEmit g r p ch) [] fun _ => .consLocalReduce ch)) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r') + if r'.val < n then g.P else 0) ∧
        (∀ a, (∀ (r : Fin g.R) (p : Fin g.P), r.val < n → a ≠ cons g r p) → s'.pc a = s.pc a) ∧
        (∀ (r : Fin g.R) (p : Fin g.P), r.val < n → s'.pc (cons g r p) = some (.ready (.consPreWait ch))) ∧
        (∀ q : Addr, q.region ≠ "symm_reduce_buffer" → s'.mem.cell q = s.mem.cell q) ∧
        (cfg.maskTailRows = false → cfg.tileCols? = none → ch = chZero g →
          ∀ r : Fin g.R, r.val < n →
          s'.mem.cell (reduceCell g r.val g.tailRow 0 0) =
            MemCell.real (∑ k : Fin g.K, readReal s.mem (gemmCell g r.val g.tailRow k.val 0 0))) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _ _
    exact ⟨[], s, .nil s, hpil, hno, fun _ => by simp, fun _ _ => rfl, fun _ _ h => by omega,
      fun _ _ => rfl, fun _ _ _ _ h => by omega⟩
  | succ m ih =>
    intro hle s hpil hno hgd hpc
    obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcO1, hpcD1, hmemO1, htail1⟩ :=
      ih (by omega) s hpil hno (fun r hr => hgd r (by omega)) (fun r p hr => hpc r p (by omega))
    let rm : Fin g.R := ⟨m, by omega⟩
    have hgd_m : s1.mem.cell (gemmDoneCell m ch.val) = .of .nat 1 := by
      rw [hmemO1 _ (by simp [gemmDoneCell])]; exact hgd rm (by simp [rm])
    have hpc_m : ∀ p : Fin g.P, p.val < g.P →
        s1.pc (cons g rm p) = some (.waiting (consGemmWaitEmit g rm p ch) [] fun _ => .consLocalReduce ch) := fun p _ => by
      rw [hpcO1 (cons g rm p) (fun r' p' hr' h => by have := (cons_inj h).1; simp [rm, Fin.ext_iff] at this; omega)]
      exact hpc rm p (by simp [rm])
    obtain ⟨sc2, s2, hrun2, hpil2, hno2, hbar2, hpcO2, hpcD2, hmemO2, hmemRed2, htail2⟩ :=
      run_cons_phase1_rank g cfg hpre inp w rm ch g.P (le_refl _) s1 hpil1 hno1 hgd_m hpc_m
    refine ⟨sc1 ++ sc2, s2, run_trans hrun1 hrun2, hpil2, hno2, ?_, ?_, ?_, ?_, ?_⟩
    · intro r'
      rw [hbar2 r', hbar1 r']
      by_cases hlt : r'.val < m
      · have hne : r' ≠ rm := fun h => by subst h; simp [rm] at hlt
        simp [hlt, hne, show r'.val < m + 1 by omega]
      · by_cases heq : r'.val = m
        · have : r' = rm := Fin.ext heq; subst this; simp [rm]
        · have hne : r' ≠ rm := fun h => heq (congrArg Fin.val h)
          simp [hlt, hne, show ¬ r'.val < m + 1 by omega]
    · intro a ha
      rw [hpcO2 a (fun p _ => ha rm p (by simp [rm]))]; exact hpcO1 a (fun r' p' hr' => ha r' p' (by omega))
    · intro r p hr
      by_cases heq : r.val = m
      · have : r = rm := Fin.ext heq; subst this; exact hpcD2 p p.isLt
      · rw [hpcO2 (cons g r p) (fun p' _ h => heq (congrArg Fin.val (cons_inj h).1))]
        exact hpcD1 r p (by omega)
    · intro q hreg; rw [hmemO2 q hreg, hmemO1 q hreg]
    · intro hmask htc hch0 r hr
      by_cases heq : r.val = m
      · have : r = rm := Fin.ext heq; subst this
        rw [htail2 hmask htc hch0 (Nat.mod_lt _ g.hP)]
        congr 1; refine Finset.sum_congr rfl fun k _ => ?_
        simp only [readReal, hmemO1 (gemmCell g rm.val g.tailRow k.val 0 0) (by simp [gemmCell])]
      · have hne : r ≠ rm := fun h => heq (congrArg Fin.val h)
        have hkeep := hmemRed2 r g.tailRow 0 g.N_pos (Or.inl hne)
        simpa [reduceCell, tokColOff] using hkeep.trans (by simpa [reduceCell, tokColOff] using htail1 hmask htc hch0 r (by omega))

/-- Phase 2a: on rank `r`, every `p = 0..n-1` passes `consPreWait` (`gridBar r = (2*ch+1)*P`), and
for `p = 0` publishes `topkDoneCell r ch := 1` (leaving `p = 0` at `consPoll ch 0` and `p > 0` at `consPostArrive ch`). -/
private theorem run_cons_preWait_pub_rank (g : HostGeo) (cfg : LaunchCfg) (hpost : cfg.withPostBarrier = true)
    (inp : Inputs g) (w : CellWrites) (r : Fin g.R) (ch : Fin g.C) :
    ∀ (n : Nat) (_ : n ≤ g.P) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r) = (2 * ch.val + 1) * g.P →
      (∀ p : Fin g.P, p.val < n → s.pc (cons g r p) = some (.ready (.consPreWait ch))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r')) ∧
        (∀ a, (∀ p : Fin g.P, p.val < n → a ≠ cons g r p) → s'.pc a = s.pc a) ∧
        (∀ p : Fin g.P, p.val < n → s'.pc (cons g r p) =
          if p = pZero g then some (.ready (.consPoll ch (rZero g))) else some (.ready (.consPostArrive ch))) ∧
        (0 < n → s'.mem.cell (topkDoneCell r.val ch.val) = .of .nat 1) ∧
        (∀ q : Addr, q ≠ topkDoneCell r.val ch.val → s'.mem.cell q = s.mem.cell q) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _ _
    exact ⟨[], s, .nil s, hpil, hno, fun _ => rfl, fun _ _ => rfl, fun _ h => by omega,
      fun h => by omega, fun _ _ => rfl⟩
  | succ m ih =>
    intro hle s hpil hno hbar hpc
    obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcO1, hpcD1, htd1, hmem1⟩ :=
      ih (by omega) s hpil hno hbar (fun p hp => hpc p (by omega))
    let pm : Fin g.P := ⟨m, by omega⟩
    have hpc_pm : s1.pc (cons g r pm) = some (.ready (.consPreWait ch)) := by
      rw [hpcO1 (cons g r pm) (fun p hp h => by have := (cons_inj h).2; simp [pm, Fin.ext_iff] at this; omega)]
      exact hpc pm (by simp [pm])
    have hstep1 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno1 hpc_pm (by simp [program_cons, consProg, emptySeg])
      (fun _ hq => by simp [program_cons, consProg, emptySeg] at hq)
      (by simp [program_cons, consProg, emptySeg]; rfl)
    set s2 : Config (PC g) := { s1 with
      history := s1.history ++ [.segment (cons g r pm) ∅ ∅]
      pc := Function.update s1.pc (cons g r pm)
        (some (.waiting (consBarWaitEmit g r pm ((2 * ch.val + 1) * g.P)) [] fun _ =>
          if pm = pZero g then .consPublish ch else if cfg.withPostBarrier then .consPostArrive ch else .consAllReduce ch)) }
    have hstep1' : step (hostConfigLaunch g cfg inp w) s1 (.agent (cons g r pm)) s2 := by
      simpa [s2, program_cons, consProg, emptySeg, Next.cursor] using hstep1
    have hno2 : ∀ occ ∈ s2.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno1 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
    have hbar2 : Counter.value (hostConfigLaunch g cfg inp w).initialCount s2.trace (gridBar r) = (2 * ch.val + 1) * g.P := by
      have ht2 : s2.trace = s1.trace := by simp [s2, Machine.trace, Occurrence.event?]
      rw [ht2, hbar1 r, hbar]
    have hpc2 : s2.pc (cons g r pm) =
        some (.waiting (consBarWaitEmit g r pm ((2 * ch.val + 1) * g.P)) [] fun _ =>
          if pm = pZero g then .consPublish ch else if cfg.withPostBarrier then .consPostArrive ch else .consAllReduce ch) := by
      simp [s2]
    have hstep2 := cfg_step_wait (cfg := cfg) (inp := inp) (w := w) (s := s2) hpil1 hno2 hpc2
      (by intro _ _ _ hm; simp [Event.accesses, gridBar] at hm)
      (show s2.toMachine.count? _ (gridBar r) = some ((2 * ch.val + 1) * g.P) by
        simp only [Machine.count?, gridBar]; rw [← hbar2]; rfl)
      (le_refl _)
    set s3 : Config (PC g) := {
      mem := s2.mem
      history := s2.history ++ [.issued (cons g r pm) (consBarWaitEmit g r pm ((2 * ch.val + 1) * g.P))]
      pending := s2.pending
      pc := Function.update s2.pc (cons g r pm)
        (some (.ready (if pm = pZero g then .consPublish ch else .consPostArrive ch))) }
    have hstep2' : step (hostConfigLaunch g cfg inp w) s2 (.agent (cons g r pm)) s3 := by
      simpa [s3, consBarWaitEmit, hpost] using hstep2
    have hno3 : ∀ occ ∈ s3.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno2 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consBarWaitEmit]
    have hbar3 : ∀ r' : Fin g.R,
        Counter.value (hostConfigLaunch g cfg inp w).initialCount s3.trace (gridBar r') =
        Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r') := fun r' => by
      have ht2 : s2.trace = s1.trace := by simp [s2, Machine.trace, Occurrence.event?]
      have ht3 : s3.trace = s2.trace ++ [(cons g r pm, (consBarWaitEmit g r pm ((2 * ch.val + 1) * g.P)).event)] := by
        simp [s3, Machine.trace, Occurrence.event?, consBarWaitEmit]
      rw [ht3, counterValue_append_none _ _ _ _ (by simp [consBarWaitEmit, Event.bump?]), ht2, hbar1 r']
    by_cases hm0 : m = 0
    · subst hm0
      have hpm0 : pm = pZero g := Fin.ext rfl
      have hpc3 : s3.pc (cons g r (pZero g)) = some (.ready (.consPublish ch)) := by
        dsimp only [s3]; rw [hpm0]; simp
      have hstep3 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno3 hpc3 (by simp [program_cons, consProg, emptySeg])
        (fun _ hq => by simp [program_cons, consProg, emptySeg] at hq)
        (by simp [program_cons, consProg, emptySeg]; rfl)
      set s4 : Config (PC g) := { s3 with
        history := s3.history ++ [.segment (cons g r (pZero g)) ∅ ∅]
        pc := Function.update s3.pc (cons g r (pZero g))
          (some (.waiting (consPublishEmit g r ch) [] fun _ => .consPoll ch (rZero g))) }
      have hstep3' : step (hostConfigLaunch g cfg inp w) s3 (.agent (cons g r (pZero g))) s4 := by
        simpa [s4, program_cons, consProg, emptySeg, Next.cursor] using hstep3
      have hno4 : ∀ occ ∈ s4.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
        intro occ hocc b t
        rcases List.mem_append.mp hocc with h | h
        · exact hno3 occ h b t
        · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
      have hpc4 : s4.pc (cons g r (pZero g)) = some (.waiting (consPublishEmit g r ch) [] fun _ => .consPoll ch (rZero g)) := by
        simp [s4]
      have hstep4 := cfg_step_store (cfg := cfg) (inp := inp) (w := w) (s := s4) hpil1 hno4 hpc4
        (accessible_symm_global _ r.val "topk_done_ptr" ch.val rfl)
      set s5 : Config (PC g) := {
        mem := w.put s4.mem (topkDoneCell r.val ch.val) (.of .nat 1)
        history := s4.history ++ [.issued (cons g r (pZero g)) (consPublishEmit g r ch)]
        pending := s4.pending
        pc := Function.update s4.pc (cons g r (pZero g)) (some (.ready (.consPoll ch (rZero g)))) }
      have hstep4' : step (hostConfigLaunch g cfg inp w) s4 (.agent (cons g r (pZero g))) s5 := by
        simpa [s5, consPublishEmit] using hstep4
      refine ⟨sc1 ++ [.agent (cons g r pm), .agent (cons g r pm), .agent (cons g r (pZero g)), .agent (cons g r (pZero g))],
        s5, run_trans hrun1 (.cons hstep1' (.cons hstep2' (.cons hstep3' (.cons hstep4' (.nil _))))),
        hpil1, ?_, ?_, ?_, ?_, fun _ => w.read_same _ _ _, ?_⟩
      · intro occ hocc b t
        rcases List.mem_append.mp hocc with h | h
        · exact hno4 occ h b t
        · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consPublishEmit]
      · intro r'
        have ht4 : s4.trace = s3.trace := by simp [s4, Machine.trace, Occurrence.event?]
        have ht5 : s5.trace = s4.trace ++ [(cons g r (pZero g), (consPublishEmit g r ch).event)] := by
          simp [s5, Machine.trace, Occurrence.event?, consPublishEmit]
        rw [ht5, counterValue_append_none _ _ _ _ (by simp [consPublishEmit, Event.bump?]), ht4, hbar3 r']
      · intro a ha
        have hne : a ≠ cons g r (pZero g) := hpm0 ▸ ha pm (by simp [pm])
        simp only [s5, s4, s3, s2, hpm0, Function.update_of_ne hne]
        exact hpcO1 a (fun p hp => by omega)
      · intro p hp
        have : p = pZero g := Fin.ext (by simp [pZero]; omega)
        subst this; simp [s5]
      · intro q hq; rw [w.read_other _ _ _ _ hq]; exact hmem1 q hq
    · have hpmNe : pm ≠ pZero g := fun h => hm0 (congrArg Fin.val h)
      refine ⟨sc1 ++ [.agent (cons g r pm), .agent (cons g r pm)], s3,
        run_trans hrun1 (.cons hstep1' (.cons hstep2' (.nil _))),
        hpil1, hno3, hbar3, ?_, ?_, fun _ => htd1 (by omega), hmem1⟩
      · intro a ha
        have hne : a ≠ cons g r pm := ha pm (by simp [pm])
        simp only [s3, s2, Function.update_of_ne hne]
        exact hpcO1 a (fun p hp => ha p (by omega))
      · intro p hp
        by_cases heq : p.val = m
        · have : p = pm := Fin.ext heq; subst this; simp [s3, hpmNe]
        · have hne : cons g r p ≠ cons g r pm := fun h => heq (congrArg Fin.val (cons_inj h).2)
          simp only [s3, s2, Function.update_of_ne hne]
          exact hpcD1 p (by omega)

private theorem run_cons_preWait_pub_all (g : HostGeo) (cfg : LaunchCfg) (hpost : cfg.withPostBarrier = true)
    (inp : Inputs g) (w : CellWrites) (ch : Fin g.C) :
    ∀ (n : Nat) (_ : n ≤ g.R) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      (∀ r : Fin g.R, r.val < n →
        Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r) = (2 * ch.val + 1) * g.P) →
      (∀ (r : Fin g.R) (p : Fin g.P), r.val < n → s.pc (cons g r p) = some (.ready (.consPreWait ch))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r')) ∧
        (∀ a, (∀ (r : Fin g.R) (p : Fin g.P), r.val < n → a ≠ cons g r p) → s'.pc a = s.pc a) ∧
        (∀ (r : Fin g.R) (p : Fin g.P), r.val < n → s'.pc (cons g r p) =
          if p = pZero g then some (.ready (.consPoll ch (rZero g))) else some (.ready (.consPostArrive ch))) ∧
        (∀ r : Fin g.R, r.val < n → s'.mem.cell (topkDoneCell r.val ch.val) = .of .nat 1) ∧
        (∀ q : Addr, q.region ≠ "topk_done_ptr" → s'.mem.cell q = s.mem.cell q) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _ _
    exact ⟨[], s, .nil s, hpil, hno, fun _ => rfl, fun _ _ => rfl, fun _ _ h => by omega,
      fun _ h => by omega, fun _ _ => rfl⟩
  | succ m ih =>
    intro hle s hpil hno hbar hpc
    obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcO1, hpcD1, htd1, hmem1⟩ :=
      ih (by omega) s hpil hno (fun r hr => hbar r (by omega)) (fun r p hr => hpc r p (by omega))
    let rm : Fin g.R := ⟨m, by omega⟩
    have hbar_m : Counter.value (hostConfigLaunch g cfg inp w).initialCount s1.trace (gridBar rm) = (2 * ch.val + 1) * g.P := by
      rw [hbar1 rm]; exact hbar rm (by simp [rm])
    have hpc_m : ∀ p : Fin g.P, p.val < g.P → s1.pc (cons g rm p) = some (.ready (.consPreWait ch)) := fun p _ => by
      rw [hpcO1 (cons g rm p) (fun r' p' hr' h => by have := (cons_inj h).1; simp [rm, Fin.ext_iff] at this; omega)]
      exact hpc rm p (by simp [rm])
    obtain ⟨sc2, s2, hrun2, hpil2, hno2, hbar2, hpcO2, hpcD2, htd2, hmem2⟩ :=
      run_cons_preWait_pub_rank g cfg hpost inp w rm ch g.P (le_refl _) s1 hpil1 hno1 hbar_m hpc_m
    refine ⟨sc1 ++ sc2, s2, run_trans hrun1 hrun2, hpil2, hno2, fun r' => (hbar2 r').trans (hbar1 r'), ?_, ?_, ?_, ?_⟩
    · intro a ha
      rw [hpcO2 a (fun p _ => ha rm p (by simp [rm]))]; exact hpcO1 a (fun r' p' hr' => ha r' p' (by omega))
    · intro r p hr
      by_cases heq : r.val = m
      · have : r = rm := Fin.ext heq; subst this; exact hpcD2 p p.isLt
      · rw [hpcO2 (cons g r p) (fun p' _ h => heq (congrArg Fin.val (cons_inj h).1))]
        exact hpcD1 r p (by omega)
    · intro r hr
      by_cases heq : r.val = m
      · have : r = rm := Fin.ext heq; subst this; exact htd2 g.hP
      · rw [hmem2 (topkDoneCell r.val ch.val) (by intro h; simp [topkDoneCell, rm] at h; exact heq h)]
        exact htd1 r (by omega)
    · intro q hreg; rw [hmem2 q (by intro h; subst h; simp [topkDoneCell] at hreg), hmem1 q hreg]

/-- Phase 2b: CTA `0` on rank `r` polls peers `k, k+1, ..., g.R - 1` (reusable in BOTH `canonical_completed_run`
and `dropped_pre_barrier_not_drf`!). -/
private theorem run_cons_poll_suffix (g : HostGeo) (cfg : LaunchCfg) (hpost : cfg.withPostBarrier = true)
    (inp : Inputs g) (w : CellWrites) (r : Fin g.R) (ch : Fin g.C) :
    ∀ (rem : Nat) (peer : Fin g.R), peer.val + rem = g.R →
      ∀ (s : Config (PC g)),
        s.pending = [] →
        (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
        (∀ peer' : Fin g.R, s.mem.cell (topkDoneCell peer'.val ch.val) = .of .nat 1) →
        s.pc (cons g r (pZero g)) = some (.ready (.consPoll ch peer)) →
        ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
          s'.mem = s.mem ∧ s'.pending = [] ∧
          (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
          (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
            Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r')) ∧
          (∀ a, a ≠ cons g r (pZero g) → s'.pc a = s.pc a) ∧
          s'.pc (cons g r (pZero g)) = some (.ready (.consPostArrive ch)) := by
  intro rem; induction rem with
  | zero => intro peer heq; have := peer.isLt; omega
  | succ m ih =>
    intro peer heq s hpil hno htd hpc
    have hstep1 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno hpc (by simp [program_cons, consProg, emptySeg])
      (fun _ hq => by simp [program_cons, consProg, emptySeg] at hq)
      (by simp [program_cons, consProg, emptySeg]; rfl)
    set s1 : Config (PC g) := { s with
      history := s.history ++ [.segment (cons g r (pZero g)) ∅ ∅]
      pc := Function.update s.pc (cons g r (pZero g))
        (some (.waiting (consPollEmit g r ch peer) [] fun _ =>
          if hlt : peer.val + 1 < g.R then .consPoll ch ⟨peer.val + 1, hlt⟩
          else if cfg.withPostBarrier then .consPostArrive ch else .consAllReduce ch)) }
    have hstep1' : step (hostConfigLaunch g cfg inp w) s (.agent (cons g r (pZero g))) s1 := by
      simpa [s1, program_cons, consProg, emptySeg, Next.cursor] using hstep1
    have hno1 : ∀ occ ∈ s1.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
    have hpc1 : s1.pc (cons g r (pZero g)) =
        some (.waiting (consPollEmit g r ch peer) [] fun _ =>
          if hlt : peer.val + 1 < g.R then .consPoll ch ⟨peer.val + 1, hlt⟩
          else if cfg.withPostBarrier then .consPostArrive ch else .consAllReduce ch) := by
      simp [s1]
    have hstep2 := cfg_step_wait (cfg := cfg) (inp := inp) (w := w) (s := s1) hpil hno1 hpc1
      (by intro _ q _ hm; simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
          exact accessible_symm_global _ peer.val "topk_done_ptr" ch.val rfl)
      (by simp only [s1, Machine.count?]; rw [htd peer]; simp [MemCell.readAs, MemCell.of]) rfl
    set s2 : Config (PC g) := {
      mem := s1.mem
      history := s1.history ++ [.issued (cons g r (pZero g)) (consPollEmit g r ch peer)]
      pending := s1.pending
      pc := Function.update s1.pc (cons g r (pZero g))
        (some (.ready (if hlt : peer.val + 1 < g.R then .consPoll ch ⟨peer.val + 1, hlt⟩ else .consPostArrive ch))) }
    have hstep2' : step (hostConfigLaunch g cfg inp w) s1 (.agent (cons g r (pZero g))) s2 := by
      simpa [s2, consPollEmit, hpost] using hstep2
    have hno2 : ∀ occ ∈ s2.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno1 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consPollEmit]
    have hbar2 : ∀ r' : Fin g.R,
        Counter.value (hostConfigLaunch g cfg inp w).initialCount s2.trace (gridBar r') =
        Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r') := fun r' => by
      have ht1 : s1.trace = s.trace := by simp [s1, Machine.trace, Occurrence.event?]
      have ht2 : s2.trace = s1.trace ++ [(cons g r (pZero g), (consPollEmit g r ch peer).event)] := by
        simp [s2, Machine.trace, Occurrence.event?, consPollEmit]
      rw [ht2, counterValue_append_none _ _ _ _ (by simp [consPollEmit, Event.bump?]), ht1]
    by_cases hlt : peer.val + 1 < g.R
    · have hpc2 : s2.pc (cons g r (pZero g)) = some (.ready (.consPoll ch ⟨peer.val + 1, hlt⟩)) := by
        simp [s2, hlt]
      obtain ⟨sc3, s3, hrun3, hmem3, hpil3, hno3, hbar3, hpcO3, hpcD3⟩ :=
        ih ⟨peer.val + 1, hlt⟩ (by dsimp only; omega) s2 hpil hno2 htd hpc2
      refine ⟨[.agent (cons g r (pZero g)), .agent (cons g r (pZero g))] ++ sc3, s3,
        .cons hstep1' (.cons hstep2' hrun3), hmem3, hpil3, hno3,
        fun r' => (hbar3 r').trans (hbar2 r'),
        fun a ha => by rw [hpcO3 a ha]; simp [s2, s1, Function.update_of_ne ha], hpcD3⟩
    · refine ⟨[.agent (cons g r (pZero g)), .agent (cons g r (pZero g))], s2,
        .cons hstep1' (.cons hstep2' (.nil _)), rfl, hpil, hno2, hbar2,
        fun a ha => by simp [s2, s1, Function.update_of_ne ha], by simp [s2, hlt]⟩

private theorem run_cons_poll_all (g : HostGeo) (cfg : LaunchCfg) (hpost : cfg.withPostBarrier = true)
    (inp : Inputs g) (w : CellWrites) (ch : Fin g.C) :
    ∀ (n : Nat) (_ : n ≤ g.R) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      (∀ peer' : Fin g.R, s.mem.cell (topkDoneCell peer'.val ch.val) = .of .nat 1) →
      (∀ r : Fin g.R, r.val < n → s.pc (cons g r (pZero g)) = some (.ready (.consPoll ch (rZero g)))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.mem = s.mem ∧ s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r')) ∧
        (∀ a, (∀ r : Fin g.R, r.val < n → a ≠ cons g r (pZero g)) → s'.pc a = s.pc a) ∧
        (∀ r : Fin g.R, r.val < n → s'.pc (cons g r (pZero g)) = some (.ready (.consPostArrive ch))) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _ _
    exact ⟨[], s, .nil s, rfl, hpil, hno, fun _ => rfl, fun _ _ => rfl, fun _ h => by omega⟩
  | succ m ih =>
    intro hle s hpil hno htd hpc
    obtain ⟨sc1, s1, hrun1, hmem1, hpil1, hno1, hbar1, hpcO1, hpcD1⟩ :=
      ih (by omega) s hpil hno htd (fun r hr => hpc r (by omega))
    let rm : Fin g.R := ⟨m, by omega⟩
    have hpc_m : s1.pc (cons g rm (pZero g)) = some (.ready (.consPoll ch (rZero g))) := by
      rw [hpcO1 (cons g rm (pZero g)) (fun r' hr' h => by have := (cons_inj h).1; simp [rm, Fin.ext_iff] at this; omega)]
      exact hpc rm (by simp [rm])
    obtain ⟨sc2, s2, hrun2, hmem2, hpil2, hno2, hbar2, hpcO2, hpcD2⟩ :=
      run_cons_poll_suffix g cfg hpost inp w rm ch g.R (rZero g) (by simp [rZero]) s1 hpil1 hno1
        (by rw [hmem1]; exact htd) hpc_m
    refine ⟨sc1 ++ sc2, s2, run_trans hrun1 hrun2, hmem2.trans hmem1, hpil2, hno2,
      fun r' => (hbar2 r').trans (hbar1 r'), ?_, ?_⟩
    · intro a ha
      rw [hpcO2 a (ha rm (by simp [rm]))]; exact hpcO1 a (fun r' hr' => ha r' (by omega))
    · intro r hr
      by_cases heq : r.val = m
      · have : r = rm := Fin.ext heq; subst this; exact hpcD2
      · rw [hpcO2 (cons g r (pZero g)) (fun h => heq (congrArg Fin.val (cons_inj h).1))]
        exact hpcD1 r (by omega)

/-- Phase 2c: on rank `r`, every `p = 0..n-1` runs `consPostArrive` seg + bump (`gridBar r` += `n`). -/
private theorem run_cons_postArr_rank (g : HostGeo) (cfg : LaunchCfg) (inp : Inputs g) (w : CellWrites)
    (r : Fin g.R) (ch : Fin g.C) :
    ∀ (n : Nat) (_ : n ≤ g.P) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      (∀ p : Fin g.P, p.val < n → s.pc (cons g r p) = some (.ready (.consPostArrive ch))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.mem = s.mem ∧ s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r') + if r' = r then n else 0) ∧
        (∀ a, (∀ p : Fin g.P, p.val < n → a ≠ cons g r p) → s'.pc a = s.pc a) ∧
        (∀ p : Fin g.P, p.val < n → s'.pc (cons g r p) = some (.ready (.consPostWait ch))) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _
    exact ⟨[], s, .nil s, rfl, hpil, hno, fun _ => by simp, fun _ _ => rfl, fun _ h => by omega⟩
  | succ m ih =>
    intro hle s hpil hno hpc
    obtain ⟨sc1, s1, hrun1, hmem1, hpil1, hno1, hbar1, hpcO1, hpcD1⟩ :=
      ih (by omega) s hpil hno (fun p hp => hpc p (by omega))
    let pm : Fin g.P := ⟨m, by omega⟩
    have hpc_pm : s1.pc (cons g r pm) = some (.ready (.consPostArrive ch)) := by
      rw [hpcO1 (cons g r pm) (fun p hp h => by have := (cons_inj h).2; simp [pm, Fin.ext_iff] at this; omega)]
      exact hpc pm (by simp [pm])
    have hstep1 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno1 hpc_pm (by simp [program_cons, consProg, emptySeg])
      (fun _ hq => by simp [program_cons, consProg, emptySeg] at hq)
      (by simp [program_cons, consProg, emptySeg]; rfl)
    set s2 : Config (PC g) := { s1 with
      history := s1.history ++ [.segment (cons g r pm) ∅ ∅]
      pc := Function.update s1.pc (cons g r pm) (some (.waiting (consBarArriveEmit g r pm) [] fun _ => .consPostWait ch)) }
    have hstep1' : step (hostConfigLaunch g cfg inp w) s1 (.agent (cons g r pm)) s2 := by
      simpa [s2, program_cons, consProg, emptySeg, Next.cursor] using hstep1
    have hno2 : ∀ occ ∈ s2.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno1 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
    have hpc2 : s2.pc (cons g r pm) = some (.waiting (consBarArriveEmit g r pm) [] fun _ => .consPostWait ch) := by
      simp [s2]
    have hstep2 := cfg_step_bump (cfg := cfg) (inp := inp) (w := w) (s := s2) hpil1 hno2 hpc2
    set s3 : Config (PC g) := {
      mem := s2.mem
      history := s2.history ++ [.issued (cons g r pm) (consBarArriveEmit g r pm)]
      pending := s2.pending
      pc := Function.update s2.pc (cons g r pm) (some (.ready (.consPostWait ch))) }
    have hstep2' : step (hostConfigLaunch g cfg inp w) s2 (.agent (cons g r pm)) s3 := by
      simpa [s3, consBarArriveEmit] using hstep2
    refine ⟨sc1 ++ [.agent (cons g r pm), .agent (cons g r pm)], s3,
      run_trans hrun1 (.cons hstep1' (.cons hstep2' (.nil _))), hmem1, hpil1, ?_, ?_, ?_, ?_⟩
    · intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno2 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consBarArriveEmit]
    · intro r'
      have ht2 : s2.trace = s1.trace := by simp [s2, Machine.trace, Occurrence.event?]
      have ht3 : s3.trace = s2.trace ++ [(cons g r pm, (consBarArriveEmit g r pm).event)] := by
        simp [s3, Machine.trace, Occurrence.event?, consBarArriveEmit]
      rw [ht3, counterValue_append_bar, ht2, hbar1 r']; split_ifs <;> omega
    · intro a ha
      have hne : a ≠ cons g r pm := ha pm (by simp [pm])
      simp only [s3, s2, Function.update_of_ne hne]; exact hpcO1 a (fun p hp => ha p (by omega))
    · intro p hp
      by_cases heq : p.val = m
      · have : p = pm := Fin.ext heq; subst this; simp [s3]
      · have hne : cons g r p ≠ cons g r pm := fun h => heq (congrArg Fin.val (cons_inj h).2)
        simp only [s3, s2, Function.update_of_ne hne]; exact hpcD1 p (by omega)

/-- Phase 3: on rank `r`, every `p = 0..n-1` passes `consPostWait` and executes `consAllReduce ch`! -/
private theorem run_cons_postWait_ar_rank (g : HostGeo) (cfg : LaunchCfg) (hpre : cfg.withPreBarrier = true)
    (inp : Inputs g) (w : CellWrites) (r : Fin g.R) (ch : Fin g.C) :
    ∀ (n : Nat) (_ : n ≤ g.P) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r) = (2 * ch.val + 2) * g.P →
      (∀ p : Fin g.P, p.val < n → s.pc (cons g r p) = some (.ready (.consPostWait ch))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r')) ∧
        (∀ a, (∀ p : Fin g.P, p.val < n → a ≠ cons g r p) → s'.pc a = s.pc a) ∧
        (∀ p : Fin g.P, p.val < n → s'.pc (cons g r p) =
          if hlt : ch.val + 1 < g.C then
            some (.waiting (consGemmWaitEmit g r p ⟨ch.val + 1, hlt⟩) [] fun _ => .consLocalReduce ⟨ch.val + 1, hlt⟩)
          else none) ∧
        (∀ q : Addr, q.region ≠ "symm_output_buffer" → s'.mem.cell q = s.mem.cell q) ∧
        (∀ (r' : Fin g.R) (row col : Nat), col < g.N → (r' ≠ r ∨ ¬ colActiveInChunk g cfg ch col) →
          s'.mem.cell ⟨.global r'.val, "symm_output_buffer", row * g.N + col⟩ =
          s.mem.cell ⟨.global r'.val, "symm_output_buffer", row * g.N + col⟩) ∧
        (cfg.maskTailRows = false → cfg.tileCols? = none → ch = chZero g →
          (g.tailRow / g.BM) % g.P < n →
          s'.mem.cell (outCell g r.val g.tailRow 0 0) =
            MemCell.real (∑ peer : Fin g.R, readReal s.mem (reduceCell g peer.val g.tailRow 0 0))) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _ _
    exact ⟨[], s, .nil s, hpil, hno, fun _ => rfl, fun _ _ => rfl, fun _ h => by omega,
      fun _ _ => rfl, fun _ _ _ _ _ => rfl, fun _ _ _ h => by omega⟩
  | succ m ih =>
    intro hle s hpil hno hbar hpc
    obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcO1, hpcD1, hmemO1, hmemOut1, htail1⟩ :=
      ih (by omega) s hpil hno hbar (fun p hp => hpc p (by omega))
    let pm : Fin g.P := ⟨m, by omega⟩
    have hpc_pm : s1.pc (cons g r pm) = some (.ready (.consPostWait ch)) := by
      rw [hpcO1 (cons g r pm) (fun p hp h => by have := (cons_inj h).2; simp [pm, Fin.ext_iff] at this; omega)]
      exact hpc pm (by simp [pm])
    have hstep1 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno1 hpc_pm (by simp [program_cons, consProg, emptySeg])
      (fun _ hq => by simp [program_cons, consProg, emptySeg] at hq)
      (by simp [program_cons, consProg, emptySeg]; rfl)
    set s2 : Config (PC g) := { s1 with
      history := s1.history ++ [.segment (cons g r pm) ∅ ∅]
      pc := Function.update s1.pc (cons g r pm)
        (some (.waiting (consBarWaitEmit g r pm ((2 * ch.val + 2) * g.P)) [] fun _ => .consAllReduce ch)) }
    have hstep1' : step (hostConfigLaunch g cfg inp w) s1 (.agent (cons g r pm)) s2 := by
      simpa [s2, program_cons, consProg, hpre, emptySeg, Next.cursor] using hstep1
    have hno2 : ∀ occ ∈ s2.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno1 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
    have hbar2 : Counter.value (hostConfigLaunch g cfg inp w).initialCount s2.trace (gridBar r) = (2 * ch.val + 2) * g.P := by
      have ht2 : s2.trace = s1.trace := by simp [s2, Machine.trace, Occurrence.event?]
      rw [ht2, hbar1 r, hbar]
    have hpc2 : s2.pc (cons g r pm) = some (.waiting (consBarWaitEmit g r pm ((2 * ch.val + 2) * g.P)) [] fun _ => .consAllReduce ch) := by
      simp [s2]
    have hstep2 := cfg_step_wait (cfg := cfg) (inp := inp) (w := w) (s := s2) hpil1 hno2 hpc2
      (by intro _ _ _ hm; simp [Event.accesses, gridBar] at hm)
      (show s2.toMachine.count? _ (gridBar r) = some ((2 * ch.val + 2) * g.P) by
        simp only [Machine.count?, gridBar]; rw [← hbar2]; rfl)
      (le_refl _)
    set s3 : Config (PC g) := {
      mem := s2.mem
      history := s2.history ++ [.issued (cons g r pm) (consBarWaitEmit g r pm ((2 * ch.val + 2) * g.P))]
      pending := s2.pending
      pc := Function.update s2.pc (cons g r pm) (some (.ready (.consAllReduce ch))) }
    have hstep2' : step (hostConfigLaunch g cfg inp w) s2 (.agent (cons g r pm)) s3 := by
      simpa [s3, consBarWaitEmit] using hstep2
    have hno3 : ∀ occ ∈ s3.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno2 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consBarWaitEmit]
    have hpc3 : s3.pc (cons g r pm) = some (.ready (.consAllReduce ch)) := by simp [s3]
    have hstep3 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno3 hpc3
      (by simp [program_cons, consProg, consAllReduceSeg])
      (fun q hq => by
        simp only [program_cons, consProg, consAllReduceSeg, consAllReduceReads, consAllReduceWrites,
          Set.mem_union, Set.mem_setOf_eq] at hq
        rcases hq with ⟨peer, _, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
        · exact accessible_symm_global _ peer.val "symm_reduce_buffer" _ rfl
        · exact accessible_local_global r.val [pm.val] "symm_output_buffer" _)
      (by simp [program_cons, consProg, consAllReduceSeg]; rfl)
    set s4 : Config (PC g) := { s3 with
      mem := writeLocalMap s3.mem (cons g r pm) "symm_output_buffer" (consAllReduceVal? g cfg pm ch s3.mem)
      history := s3.history ++ [.segment (cons g r pm) (consAllReduceReads g cfg pm ch)
        (consAllReduceWrites g cfg r pm ch)]
      pc := Function.update s3.pc (cons g r pm)
        (if hlt : ch.val + 1 < g.C then
          some (.waiting (consGemmWaitEmit g r pm ⟨ch.val + 1, hlt⟩) [] fun _ => .consLocalReduce ⟨ch.val + 1, hlt⟩)
         else none) }
    have hstep3' : step (hostConfigLaunch g cfg inp w) s3 (.agent (cons g r pm)) s4 := by
      have hcur : (((hostConfigLaunch g cfg inp w).program (cons g r pm)).next (.consAllReduce ch) s3.mem).cursor =
          if hlt : ch.val + 1 < g.C then
            some (.waiting (consGemmWaitEmit g r pm ⟨ch.val + 1, hlt⟩) [] fun _ => .consLocalReduce ⟨ch.val + 1, hlt⟩)
          else none := by
        simp only [program_cons, consProg]; by_cases hlt : ch.val + 1 < g.C <;> simp [hlt, Next.cursor]
      rw [hcur] at hstep3
      simpa [s4, program_cons, consProg, consAllReduceSeg] using hstep3
    refine ⟨sc1 ++ [.agent (cons g r pm), .agent (cons g r pm), .agent (cons g r pm)], s4,
      run_trans hrun1 (.cons hstep1' (.cons hstep2' (.cons hstep3' (.nil _)))),
      hpil1, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno3 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
    · intro r'
      have ht2 : s2.trace = s1.trace := by simp [s2, Machine.trace, Occurrence.event?]
      have ht3 : s3.trace = s2.trace ++ [(cons g r pm, (consBarWaitEmit g r pm ((2 * ch.val + 2) * g.P)).event)] := by
        simp [s3, Machine.trace, Occurrence.event?, consBarWaitEmit]
      have ht4 : s4.trace = s3.trace := by simp [s4, Machine.trace, Occurrence.event?]
      rw [ht4, ht3, counterValue_append_none _ _ _ _ (by simp [consBarWaitEmit, Event.bump?]), ht2, hbar1 r']
    · intro a ha
      have hne : a ≠ cons g r pm := ha pm (by simp [pm])
      simp only [s4, s3, s2, Function.update_of_ne hne]; exact hpcO1 a (fun p hp => ha p (by omega))
    · intro p hp
      by_cases heq : p.val = m
      · have : p = pm := Fin.ext heq; subst this; simp [s4]
      · have hne : cons g r p ≠ cons g r pm := fun h => heq (congrArg Fin.val (cons_inj h).2)
        simp only [s4, s3, s2, Function.update_of_ne hne]; exact hpcD1 p (by omega)
    · intro q hreg
      change (writeLocalMap s1.mem (cons g r pm) "symm_output_buffer" _).cell q = _
      rw [consAllReduceSeg_cell, if_neg (by intro h; exact hreg h.2)]; exact hmemO1 q hreg
    · intro r' row col hcolLt hcond
      change (writeLocalMap s1.mem (cons g r pm) "symm_output_buffer" _).cell _ = _
      rw [consAllReduceSeg_cell]
      split_ifs with h1
      · cases hv : consAllReduceVal? g cfg pm ch s1.mem (row * g.N + col) with
        | none => exact hmemOut1 r' row col hcolLt hcond
        | some _ =>
          obtain ⟨_, col', _, hcol', hoff⟩ :=
            (consAllReduceVal?_isSome_iff g cfg pm ch s1.mem _).mp (Option.isSome_iff_exists.mpr ⟨_, hv⟩)
          have hr' : r' = r := Fin.ext (Space.global.inj h1.1)
          rcases hcond with hne | hnotCol
          · exact False.elim (hne hr')
          · have hcolEq : col = col' := (mixed_radix_inj hcolLt hcol'.1 hoff).2
            exact False.elim (hnotCol (hcolEq ▸ hcol'))
      · exact hmemOut1 r' row col hcolLt hcond
    · intro hmask htc hch0 hmodLt
      subst hch0
      change (writeLocalMap s1.mem (cons g r pm) "symm_output_buffer" _).cell (outCell g r.val g.tailRow 0 0) = _
      rw [consAllReduceSeg_cell]
      by_cases heq : (g.tailRow / g.BM) % g.P = m
      · simp only [outCell, and_self, ↓reduceIte]
        have hdiv : tokColOff g g.tailRow 0 0 / g.N = g.tailRow := by simp [tokColOff, Nat.mul_div_left _ g.N_pos]
        have hmod : tokColOff g g.tailRow 0 0 % g.N = 0 := by simp [tokColOff]
        have hrow : rowOwnedByCTABool g cfg pm g.tailRow = true := by
          rw [rowOwnedByCTABool_eq_true_iff]
          exact ⟨g.tailRow_lt_padded, heq, fun h => by simp [hmask] at h⟩
        have hcol : colActiveInChunkBool g cfg (chZero g) 0 = true := by
          rw [colActiveInChunkBool_eq_true_iff]
          exact ⟨g.N_pos, by simp [chZero], by simp [chZero, effTileCols, htc]; exact g.hBN⟩
        unfold consAllReduceVal?
        simp only [hdiv, hmod, hrow, hcol, Bool.and_self, ↓reduceIte]
        congr 1; refine Finset.sum_congr rfl fun peer _ => ?_
        have hred : s1.mem.cell (reduceCell g peer.val g.tailRow 0 0) = s.mem.cell (reduceCell g peer.val g.tailRow 0 0) :=
          hmemO1 _ (by simp [reduceCell])
        simp only [readReal, reduceCell, tokColOff, Nat.zero_mul, Nat.add_zero] at hred ⊢
        rw [hred]
      · have hnot : rowOwnedByCTABool g cfg pm g.tailRow = false := by
          cases h : rowOwnedByCTABool g cfg pm g.tailRow with
          | false => rfl
          | true => exact False.elim (heq ((rowOwnedByCTABool_eq_true_iff g cfg pm g.tailRow).mp h).2.1)
        have hdiv : tokColOff g g.tailRow 0 0 / g.N = g.tailRow := by simp [tokColOff, Nat.mul_div_left _ g.N_pos]
        simp only [outCell, and_self, ↓reduceIte, consAllReduceVal?, hdiv, hnot, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
        exact htail1 hmask htc rfl (by omega)

/-- Run Phases 2c + 3 across all ranks `r = 0..n-1` for chunk `ch`. -/
private theorem run_cons_post_all (g : HostGeo) (cfg : LaunchCfg) (hpre : cfg.withPreBarrier = true)
    (inp : Inputs g) (w : CellWrites) (ch : Fin g.C) :
    ∀ (n : Nat) (_ : n ≤ g.R) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      (∀ r : Fin g.R, r.val < n →
        Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r) = (2 * ch.val + 1) * g.P) →
      (∀ (r : Fin g.R) (p : Fin g.P), r.val < n → s.pc (cons g r p) = some (.ready (.consPostArrive ch))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r') + if r'.val < n then g.P else 0) ∧
        (∀ a, (∀ (r : Fin g.R) (p : Fin g.P), r.val < n → a ≠ cons g r p) → s'.pc a = s.pc a) ∧
        (∀ (r : Fin g.R) (p : Fin g.P), r.val < n → s'.pc (cons g r p) =
          if hlt : ch.val + 1 < g.C then
            some (.waiting (consGemmWaitEmit g r p ⟨ch.val + 1, hlt⟩) [] fun _ => .consLocalReduce ⟨ch.val + 1, hlt⟩)
          else none) ∧
        (∀ q : Addr, q.region ≠ "symm_output_buffer" → s'.mem.cell q = s.mem.cell q) ∧
        (∀ (r' : Fin g.R) (row col : Nat), col < g.N → ¬ colActiveInChunk g cfg ch col →
          s'.mem.cell ⟨.global r'.val, "symm_output_buffer", row * g.N + col⟩ =
          s.mem.cell ⟨.global r'.val, "symm_output_buffer", row * g.N + col⟩) ∧
        (cfg.maskTailRows = false → cfg.tileCols? = none → ch = chZero g → 0 < n →
          s'.mem.cell (outCell g 0 g.tailRow 0 0) =
            MemCell.real (∑ peer : Fin g.R, readReal s.mem (reduceCell g peer.val g.tailRow 0 0))) := by
  intro n; induction n with
  | zero =>
    intro _ s hpil hno _ _
    exact ⟨[], s, .nil s, hpil, hno, fun _ => by simp, fun _ _ => rfl, fun _ _ h => by omega,
      fun _ _ => rfl, fun _ _ _ _ _ => rfl, fun _ _ _ h => by omega⟩
  | succ m ih =>
    intro hle s hpil hno hbar hpc
    obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcO1, hpcD1, hmemO1, hmemOut1, htail1⟩ :=
      ih (by omega) s hpil hno (fun r hr => hbar r (by omega)) (fun r p hr => hpc r p (by omega))
    let rm : Fin g.R := ⟨m, by omega⟩
    have hpc_m : ∀ p : Fin g.P, p.val < g.P → s1.pc (cons g rm p) = some (.ready (.consPostArrive ch)) := fun p _ => by
      rw [hpcO1 (cons g rm p) (fun r' p' hr' h => by have := (cons_inj h).1; simp [rm, Fin.ext_iff] at this; omega)]
      exact hpc rm p (by simp [rm])
    obtain ⟨sc2, s2, hrun2, hmem2, hpil2, hno2, hbar2, hpcO2, hpcD2⟩ :=
      run_cons_postArr_rank g cfg inp w rm ch g.P (le_refl _) s1 hpil1 hno1 hpc_m
    have hbar_m2 : Counter.value (hostConfigLaunch g cfg inp w).initialCount s2.trace (gridBar rm) = (2 * ch.val + 2) * g.P := by
      rw [hbar2 rm, if_pos rfl, hbar1 rm, if_neg (by simp [rm]), Nat.add_zero, hbar rm (by simp [rm])]
      rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]; omega
    obtain ⟨sc3, s3, hrun3, hpil3, hno3, hbar3, hpcO3, hpcD3, hmemO3, hmemOut3, htail3⟩ :=
      run_cons_postWait_ar_rank g cfg hpre inp w rm ch g.P (le_refl _) s2 hpil2 hno2 hbar_m2 hpcD2
    refine ⟨sc1 ++ sc2 ++ sc3, s3, run_trans (run_trans hrun1 hrun2) hrun3, hpil3, hno3, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro r'
      rw [hbar3 r', hbar2 r', hbar1 r']
      by_cases hlt : r'.val < m
      · have hne : r' ≠ rm := fun h => by subst h; simp [rm] at hlt
        simp [hlt, hne, show r'.val < m + 1 by omega]
      · by_cases heq : r'.val = m
        · have : r' = rm := Fin.ext heq; subst this; simp [rm]
        · have hne : r' ≠ rm := fun h => heq (congrArg Fin.val h)
          simp [hlt, hne, show ¬ r'.val < m + 1 by omega]
    · intro a ha
      rw [hpcO3 a (fun p _ => ha rm p (by simp [rm])), hpcO2 a (fun p _ => ha rm p (by simp [rm]))]
      exact hpcO1 a (fun r' p' hr' => ha r' p' (by omega))
    · intro r p hr
      by_cases heq : r.val = m
      · have : r = rm := Fin.ext heq; subst this; exact hpcD3 p p.isLt
      · rw [hpcO3 (cons g r p) (fun p' _ h => heq (congrArg Fin.val (cons_inj h).1)),
            hpcO2 (cons g r p) (fun p' _ h => heq (congrArg Fin.val (cons_inj h).1))]
        exact hpcD1 r p (by omega)
    · intro q hreg; rw [hmemO3 q hreg, hmem2, hmemO1 q hreg]
    · intro r' row col hcolLt hnotCol
      rw [hmemOut3 r' row col hcolLt (Or.inr hnotCol), hmem2, hmemOut1 r' row col hcolLt hnotCol]
    · intro hmask htc hch0 _
      by_cases hm0 : m = 0
      · subst hm0
        have := htail3 hmask htc hch0 (Nat.mod_lt _ g.hP)
        simp only [rm] at this; rw [this, hmem2]
        congr 1; refine Finset.sum_congr rfl fun peer _ => ?_
        simp only [readReal, hmemO1 (reduceCell g peer.val g.tailRow 0 0) (by simp [reduceCell])]
      · have hne : rZero g ≠ rm := fun h => hm0 (congrArg Fin.val h).symm
        have hkeep := hmemOut3 (rZero g) g.tailRow 0 g.N_pos (Or.inl hne)
        simpa [outCell, tokColOff, rZero] using
          hkeep.trans (by rw [hmem2]; simpa [outCell, tokColOff] using htail1 hmask htc hch0 (by omega))

/-- Run all remaining chunks `ch, ch+1, ..., g.C - 1` to completion! -/
private theorem run_cons_chunks_suffix (g : HostGeo) (cfg : LaunchCfg)
    (hpre : cfg.withPreBarrier = true) (hpost : cfg.withPostBarrier = true)
    (inp : Inputs g) (w : CellWrites) :
    ∀ (rem : Nat) (ch : Fin g.C), ch.val + rem = g.C →
      ∀ (s : Config (PC g)),
        s.pending = [] →
        (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
        (∀ r : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r) = 2 * ch.val * g.P) →
        (∀ (r : Fin g.R) (ch' : Fin g.C), ch.val ≤ ch'.val → s.mem.cell (gemmDoneCell r.val ch'.val) = .of .nat 1) →
        (∀ a, (∀ (r : Fin g.R) (p : Fin g.P), a ≠ cons g r p) → s.pc a = none) →
        (∀ (r : Fin g.R) (p : Fin g.P),
          s.pc (cons g r p) = some (.waiting (consGemmWaitEmit g r p ch) [] fun _ => .consLocalReduce ch)) →
        ∃ sc final, Run (hostConfigLaunch g cfg inp w) s sc final ∧
          Complete final ∧
          (∀ (r : Fin g.R) (row col : Nat), col < g.N →
            (∀ ch' : Fin g.C, ch.val ≤ ch'.val → ¬ colActiveInChunk g cfg ch' col) →
            final.mem.cell ⟨.global r.val, "symm_output_buffer", row * g.N + col⟩ =
              s.mem.cell ⟨.global r.val, "symm_output_buffer", row * g.N + col⟩) ∧
          (cfg.maskTailRows = false → cfg.tileCols? = none → ch = chZero g →
            final.mem.cell (outCell g 0 g.tailRow 0 0) =
              MemCell.real (∑ peer : Fin g.R, ∑ k : Fin g.K,
                readReal s.mem (gemmCell g peer.val g.tailRow k.val 0 0))) := by
  intro rem; induction rem with
  | zero => intro ch heq; have := ch.isLt; omega
  | succ m ih =>
    intro ch heq s hpil hno hbar hgd hother hpc
    -- Phase 1: gemmWait → localReduce → preArr across all ranks
    obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcO1, hpcD1, hmemO1, htail1⟩ :=
      run_cons_phase1_all g cfg hpre inp w ch g.R (le_refl _) s hpil hno
        (fun r _ => hgd r ch (le_refl _)) (fun r p _ => hpc r p)
    have hbar_s1 : ∀ r : Fin g.R, r.val < g.R →
        Counter.value (hostConfigLaunch g cfg inp w).initialCount s1.trace (gridBar r) = (2 * ch.val + 1) * g.P := fun r _ => by
      rw [hbar1 r, if_pos r.isLt, hbar r, Nat.add_mul, Nat.one_mul]
    -- Phase 2a: preWait → pub across all ranks
    obtain ⟨sc2, s2, hrun2, hpil2, hno2, hbar2, hpcO2, hpcD2, htd2, hmemO2⟩ :=
      run_cons_preWait_pub_all g cfg hpost inp w ch g.R (le_refl _) s1 hpil1 hno1 hbar_s1 (fun r p _ => hpcD1 r p r.isLt)
    -- Phase 2b: poll across all ranks
    obtain ⟨sc3, s3, hrun3, hmem3, hpil3, hno3, hbar3, hpcO3, hpcD3⟩ :=
      run_cons_poll_all g cfg hpost inp w ch g.R (le_refl _) s2 hpil2 hno2 (fun peer => htd2 peer peer.isLt)
        (fun r _ => by have := hpcD2 r (pZero g) r.isLt; simpa using this)
    have hpc_postArr : ∀ (r : Fin g.R) (p : Fin g.P), r.val < g.R →
        s3.pc (cons g r p) = some (.ready (.consPostArrive ch)) := by
      intro r p _
      by_cases hp0 : p = pZero g
      · subst hp0; exact hpcD3 r r.isLt
      · rw [hpcO3 (cons g r p) (fun r' _ h => hp0 (cons_inj h).2)]
        have := hpcD2 r p r.isLt; simpa [hp0] using this
    have hbar_s3 : ∀ r : Fin g.R, r.val < g.R →
        Counter.value (hostConfigLaunch g cfg inp w).initialCount s3.trace (gridBar r) = (2 * ch.val + 1) * g.P := fun r hr => by
      rw [hbar3 r, hbar2 r]; exact hbar_s1 r hr
    -- Phase 2c + 3: postArr → postWait → allReduce across all ranks
    obtain ⟨sc4, s4, hrun4, hpil4, hno4, hbar4, hpcO4, hpcD4, hmemO4, hmemOut4, htail4⟩ :=
      run_cons_post_all g cfg hpre inp w ch g.R (le_refl _) s3 hpil3 hno3 hbar_s3 hpc_postArr
    have hrun_ch : Run (hostConfigLaunch g cfg inp w) s (sc1 ++ sc2 ++ sc3 ++ sc4) s4 :=
      run_trans (run_trans (run_trans hrun1 hrun2) hrun3) hrun4
    have htail_s4 : cfg.maskTailRows = false → cfg.tileCols? = none → ch = chZero g →
        s4.mem.cell (outCell g 0 g.tailRow 0 0) =
          MemCell.real (∑ peer : Fin g.R, ∑ k : Fin g.K,
            readReal s.mem (gemmCell g peer.val g.tailRow k.val 0 0)) := by
      intro hmask htc hch0
      rw [htail4 hmask htc hch0 (by have := g.hR; omega)]
      congr 1; refine Finset.sum_congr rfl fun peer _ => ?_
      rw [hmem3]
      have hred2 : s2.mem.cell (reduceCell g peer.val g.tailRow 0 0) = s1.mem.cell (reduceCell g peer.val g.tailRow 0 0) :=
        hmemO2 _ (by simp [reduceCell])
      rw [readReal_real s2.mem (reduceCell g peer.val g.tailRow 0 0) _ (by rw [hred2]; exact htail1 hmask htc hch0 peer peer.isLt)]
    have hother4 : ∀ a, (∀ (r : Fin g.R) (p : Fin g.P), a ≠ cons g r p) → s4.pc a = none := by
      intro a ha
      rw [hpcO4 a (fun r p _ => ha r p), hpcO3 a (fun r _ => ha r (pZero g)),
          hpcO2 a (fun r p _ => ha r p), hpcO1 a (fun r p _ => ha r p)]
      exact hother a ha
    have hmemOut_s4 : ∀ (r : Fin g.R) (row col : Nat), col < g.N → ¬ colActiveInChunk g cfg ch col →
        s4.mem.cell ⟨.global r.val, "symm_output_buffer", row * g.N + col⟩ =
          s.mem.cell ⟨.global r.val, "symm_output_buffer", row * g.N + col⟩ := by
      intro r row col hcolLt hnotCol
      rw [hmemOut4 r row col hcolLt hnotCol, hmem3, hmemO2 _ (by simp), hmemO1 _ (by simp)]
    by_cases hlt : ch.val + 1 < g.C
    · let ch' : Fin g.C := ⟨ch.val + 1, hlt⟩
      have hbar_next : ∀ r : Fin g.R,
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s4.trace (gridBar r) = 2 * ch'.val * g.P := fun r => by
        rw [hbar4 r, if_pos r.isLt, hbar_s3 r r.isLt]
        simp only [ch']; rw [Nat.mul_add, Nat.mul_one, Nat.add_mul, Nat.add_mul, Nat.one_mul]; omega
      have hgd_next : ∀ (r : Fin g.R) (ch'' : Fin g.C), ch'.val ≤ ch''.val →
          s4.mem.cell (gemmDoneCell r.val ch''.val) = .of .nat 1 := fun r ch'' hle => by
        rw [hmemO4 _ (by simp [gemmDoneCell]), hmem3, hmemO2 _ (by simp [gemmDoneCell]),
            hmemO1 _ (by simp [gemmDoneCell])]
        exact hgd r ch'' (by simp [ch'] at hle; omega)
      have hpc_next : ∀ (r : Fin g.R) (p : Fin g.P),
          s4.pc (cons g r p) = some (.waiting (consGemmWaitEmit g r p ch') [] fun _ => .consLocalReduce ch') := fun r p => by
        have := hpcD4 r p r.isLt; simpa [hlt, ch'] using this
      obtain ⟨sc5, final, hrun5, hcomp, huncov5, _⟩ :=
        ih ch' (by simp [ch']; omega) s4 hpil4 hno4 hbar_next hgd_next hother4 hpc_next
      refine ⟨(sc1 ++ sc2 ++ sc3 ++ sc4) ++ sc5, final, run_trans hrun_ch hrun5, hcomp, ?_, ?_⟩
      · intro r row col hcolLt hnoCol
        rw [huncov5 r row col hcolLt (fun ch'' hle => hnoCol ch'' (by simp [ch'] at hle; omega)),
            hmemOut_s4 r row col hcolLt (hnoCol ch (le_refl _))]
      · intro hmask htc hch0
        have hnoCol0 : ∀ ch'' : Fin g.C, ch'.val ≤ ch''.val → ¬ colActiveInChunk g cfg ch'' 0 := by
          intro ch'' hle ⟨_, hge, _⟩
          have hpos : 0 < ch''.val := by simp [ch'] at hle; omega
          have hmul : g.BN ≤ ch''.val * g.BN := Nat.le_mul_of_pos_left g.BN hpos
          have := g.hBN; omega
        have hkeep := huncov5 (rZero g) g.tailRow 0 g.N_pos hnoCol0
        simpa [outCell, tokColOff, rZero] using
          hkeep.trans (by simpa [outCell, tokColOff] using htail_s4 hmask htc hch0)
    · -- Final chunk: every consumer finished (`pc = none`) → `Complete s4`!
      have hcomp : Complete s4 := by
        refine ⟨fun a => ?_, fun o ho => by rw [hpil4] at ho; cases ho⟩
        by_cases hcons : ∃ (r : Fin g.R) (p : Fin g.P), a = cons g r p
        · obtain ⟨r, p, rfl⟩ := hcons
          have := hpcD4 r p r.isLt; simpa [hlt] using this
        · push Not at hcons; exact hother4 a hcons
      exact ⟨sc1 ++ sc2 ++ sc3 ++ sc4, s4, hrun_ch, hcomp,
        fun r row col hcolLt hnoCol => hmemOut_s4 r row col hcolLt (hnoCol ch (le_refl _)),
        htail_s4⟩

private theorem canonical_completed_run (g : HostGeo) (cfg : LaunchCfg)
    (hpub : cfg.withProdPublish = true) (hpre : cfg.withPreBarrier = true)
    (hpost : cfg.withPostBarrier = true) (_hrep : cfg.repairCounter = true)
    (inp : Inputs g) (w : CellWrites) {init : DistState} (hclr : ClearedFlags g init) :
    ∃ sched final,
      Run (hostConfigLaunch g cfg inp w) ((hostConfigLaunch g cfg inp w).initial init) sched final ∧
      Complete final ∧
      (∀ (r : Fin g.R) (row col : Nat), col < g.N →
        (∀ ch' : Fin g.C, ¬ colActiveInChunk g cfg ch' col) →
        final.mem.cell ⟨.global r.val, "symm_output_buffer", row * g.N + col⟩ =
          init.cell ⟨.global r.val, "symm_output_buffer", row * g.N + col⟩) ∧
      (cfg.maskTailRows = false → cfg.tileCols? = none → g.ntokens % g.BM ≠ 0 →
        final.mem.cell (outCell g 0 g.tailRow 0 0) =
          MemCell.real (∑ peer : Fin g.R, ∑ k : Fin g.K,
            readReal init (gemmCell g peer.val g.tailRow k.val 0 0))) := by
  let s0 := (hostConfigLaunch g cfg inp w).initial init
  -- 1. Run all producers across all chunks & ranks
  obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcO1, hpcProd1, hgd1, hmem1⟩ :=
    run_all_prods g cfg hpub inp w g.C (le_refl _) s0 rfl
      (fun _ h => by simp [s0, Launch.initial] at h)
      (fun r ch _ => ⟨(hclr r ch).1, (hclr r ch).2.1⟩)
      (fun r ch k _ => by simp [s0, Launch.initial, start_prod])
  -- 2. Run all consumers' initial `consGemmWait 0` empty segment
  have hpcCons1 : ∀ (r : Fin g.R) (p : Fin g.P), r.val < g.R →
      s1.pc (cons g r p) = some (.ready (.consGemmWait (chZero g))) := fun r p _ => by
    rw [hpcO1 (cons g r p) (fun r' ch' k' _ => Ne.symm (prod_ne_cons r' ch' k' r p))]
    simp [s0, Launch.initial, start_cons]
  obtain ⟨sc2, s2, hrun2, hmem2, hpil2, hno2, htr2, hpcO2, hpcCons2⟩ :=
    run_cons_init_all g cfg inp w g.R (le_refl _) s1 hpil1 hno1 hpcCons1
  -- 3. Run all chunks `0 .. g.C - 1` to completion
  have hbar2 : ∀ r : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s2.trace (gridBar r) =
      2 * (chZero g).val * g.P := fun r => by
    rw [htr2, hbar1 r]; simp [s0, Launch.initial, Machine.trace, Counter.value, Launch.initialCount, hostConfigLaunch, gridBar, chZero]
  have hother2 : ∀ a, (∀ (r : Fin g.R) (p : Fin g.P), a ≠ cons g r p) → s2.pc a = none := by
    intro a ha
    rw [hpcO2 a (fun r p _ => ha r p)]
    cases hdec : decodeAgent g a with
    | none =>
      rw [hpcO1 a (fun r ch k _ h => by subst h; simp [decodeAgent_prod] at hdec)]
      simp [s0, Launch.initial, hostConfigLaunch, hdec]
    | some res =>
      rcases res with ⟨r, p⟩ | ⟨r, ch, k⟩
      · exact False.elim (ha r p ((decodeAgent_eq_inl_iff g a r p).mp hdec))
      · have := (decodeAgent_eq_inr_iff g a r ch k).mp hdec; subst this
        exact hpcProd1 r ch k ch.isLt
  obtain ⟨sc3, final, hrun3, hcomp, huncov3, htail3⟩ :=
    run_cons_chunks_suffix g cfg hpre hpost inp w g.C (chZero g) (by simp [chZero]) s2 hpil2 hno2
      hbar2 (fun r ch _ => by rw [hmem2]; exact hgd1 r ch ch.isLt) hother2 (fun r p => hpcCons2 r p r.isLt)
  refine ⟨(sc1 ++ sc2) ++ sc3, final, run_trans (run_trans hrun1 hrun2) hrun3, hcomp, ?_, ?_⟩
  · intro r row col hcolLt hnoCol
    rw [huncov3 r row col hcolLt (fun ch' _ => hnoCol ch'), hmem2,
        hmem1 _ (fun _ _ _ => ⟨by simp [cntCell], by simp [gemmDoneCell]⟩)
          (fun _ _ _ _ _ => by simp [gemmCell])]
    rfl
  · intro hmask htc hrem
    rw [htail3 hmask htc rfl, hmem2]
    congr 1; refine Finset.sum_congr rfl fun peer _ => Finset.sum_congr rfl fun k _ => ?_
    have hgemm : s1.mem.cell (gemmCell g peer.val g.tailRow k.val 0 0) =
        init.cell (gemmCell g peer.val g.tailRow k.val 0 0) := by
      refine hmem1 _ (fun _ _ _ => ⟨by simp [gemmCell, cntCell], by simp [gemmCell, gemmDoneCell]⟩) ?_
      intro r' t' k' ch' lc' h
      simp only [gemmCell, Addr.mk.injEq, Space.global.injEq] at h
      have hge := g.tailRow_ge_ntokens hrem
      have hoff := h.2.2
      unfold gemmOff at hoff
      have h1 : (g.tailRow * g.K + k.val) * g.N + 0 = (t'.val * g.K + k'.val) * g.N + (ch'.val * g.BN + lc'.val) := by
        simpa using hoff
      have hcol := col_lt_N g ch' lc'
      have hN := g.N_pos
      have hdiv : g.tailRow * g.K + k.val = t'.val * g.K + k'.val := by
        have hq := congrArg (· / g.N) h1
        simp only [Nat.add_zero, Nat.mul_div_cancel _ hN] at hq
        rw [Nat.mul_comm _ g.N, Nat.mul_add_div hN, Nat.div_eq_of_lt hcol, Nat.add_zero] at hq
        exact hq
      have htEq : g.tailRow = t'.val := by
        have hK := g.hK
        have hq := congrArg (· / g.K) hdiv
        dsimp only at hq
        rw [Nat.mul_comm g.tailRow g.K, Nat.mul_add_div hK, Nat.div_eq_of_lt k.isLt, Nat.add_zero,
            Nat.mul_comm t'.val g.K, Nat.mul_add_div hK, Nat.div_eq_of_lt k'.isLt, Nat.add_zero] at hq
        exact hq
      have := t'.isLt; omega
    simp only [readReal, hgemm]

/-- **Negative Control 2 (`maskTailRows = false`, `g.ntokens % g.BM ≠ 0`):**
Dropping the `tok < ntokens` mask causes the last M-tile to overwrite the out-of-bounds tail row
`g.tailRow = g.M_tiles * g.BM - 1 ≥ g.ntokens` in `symm_output_buffer`, refuting `ImplementsAll`. -/
theorem dropped_tail_mask_overwrites_oob (g : HostGeo) (hrem : g.ntokens % g.BM ≠ 0)
    (inp : Inputs g) (w : CellWrites) {init : DistState} (hclr : ClearedFlags g init)
    (hsentinel : init.cell (outCell g 0 g.tailRow 0 0) ≠
      MemCell.real (∑ peer : Fin g.R, ∑ k : Fin g.K,
        readReal init (gemmCell g peer.val g.tailRow k.val 0 0))) :
    ∃ sched final,
      Run (hostConfigLaunch g { maskTailRows := false } inp w)
        ((hostConfigLaunch g { maskTailRows := false } inp w).initial init) sched final ∧
      Complete final ∧
      final.mem.cell (outCell g 0 g.tailRow 0 0) ≠ init.cell (outCell g 0 g.tailRow 0 0) := by
  obtain ⟨sched, final, hrun, hcomp, _, htail⟩ :=
    canonical_completed_run g { maskTailRows := false } rfl rfl rfl rfl inp w hclr
  refine ⟨sched, final, hrun, hcomp, ?_⟩
  rw [htail rfl rfl hrem]
  exact hsentinel.symm

theorem dropped_tail_mask_not_implements_all (g : HostGeo) (hrem : g.ntokens % g.BM ≠ 0)
    (inp : Inputs g) (w : CellWrites) {init : DistState} (hclr : ClearedFlags g init)
    (hsentinel : init.cell (outCell g 0 g.tailRow 0 0) ≠
      MemCell.real (∑ peer : Fin g.R, ∑ k : Fin g.K,
        readReal init (gemmCell g peer.val g.tailRow k.val 0 0))) :
    ¬ ImplementsAll (hostConfigLaunch g { maskTailRows := false } inp w) init
      (hostConfigPost g inp init) := by
  intro ⟨_, hpost⟩
  obtain ⟨sched, final, hrun, hcomp, hne⟩ :=
    dropped_tail_mask_overwrites_oob g hrem inp w hclr hsentinel
  have hnw := (tailRow_not_written g 0 g.tailRow (chZero g) (lcZero g) (g.tailRow_ge_ntokens hrem)).2
  exact hne ((hpost sched final hrun hcomp).2.2.2.2.2.2 _ hnw)

/-- **Negative Control 4 (`tileCols? = some bn'` with `bn' < g.BN`):**
Negative control of the model, which omits `mask_n` (`D5:608`, `D5:635`) and fixes one N-tile per
chunk: mutating `tileCols? := some bn'` with `bn' < g.BN` leaves column `bn'` unwritten in
`symm_output_buffer`, refuting `ImplementsAll`. This is a mutation of the single-N-tile model, not
source behavior (in the source, `blocks_n_per_chunk = tl.cdiv(N_per_chunk, BLOCK_SIZE_N)` at
`D5:589` covers an undersized `BLOCK_SIZE_N` with more N-tiles and leaves no column unwritten). -/
theorem undersized_bn_not_implements_all (g : HostGeo) (bn' : Nat) (hlt : bn' < g.BN)
    (inp : Inputs g) (w : CellWrites) {init : DistState} (hclr : ClearedFlags g init)
    (hsentinel : init.cell (outCell g 0 0 0 bn') ≠
      MemCell.real (expectedOutput g inp (rZero g) (tZero g) (chZero g) ⟨bn', hlt⟩)) :
    ¬ ImplementsAll (hostConfigLaunch g { tileCols? := some bn' } inp w) init
      (hostConfigPost g inp init) := by
  intro ⟨_, hpost⟩
  obtain ⟨sched, final, hrun, hcomp, huncov, _⟩ :=
    canonical_completed_run g { tileCols? := some bn' } rfl rfl rfl rfl inp w hclr
  have hnoCol : ∀ ch' : Fin g.C, ¬ colActiveInChunk g { tileCols? := some bn' } ch' bn' := by
    intro ch' ⟨_, hge, hlt'⟩
    simp only [effTileCols] at hlt'
    by_cases h0 : ch'.val = 0
    · rw [h0] at hlt'; omega
    · have : g.BN ≤ ch'.val * g.BN := Nat.le_mul_of_pos_left g.BN (by omega)
      omega
  have heq := huncov (rZero g) 0 bn' (by
      change bn' < g.C * g.BN
      have h1 : 1 * g.BN ≤ g.C * g.BN := Nat.mul_le_mul_right g.BN g.hC
      omega) hnoCol
  have hwant := (hpost sched final hrun hcomp).1 (rZero g) (tZero g) (chZero g) ⟨bn', hlt⟩
  simp only [outCell, tokColOff, rZero, tZero, chZero, Nat.zero_mul, Nat.zero_add] at hwant hsentinel
  simp only [rZero, Nat.zero_mul, Nat.zero_add] at heq
  rw [heq] at hwant
  exact hsentinel hwant

/-! #### Negative 3: Dropped pre-publish grid barrier (`withPreBarrier = false`, `g.BM < g.ntokens`, `2 ≤ g.P`) -/

/-- No `DirectHB` edge leaves a `.segment` occurrence of actor `a` to any position whose `program?`
differs from `some a`. -/
private theorem no_directHB_from_segment_other_actor {P : Type} {l : Launch P} {h : History}
    {q : Addr} {i j : Nat} {a : Agent} {rs ws : Set Addr}
    (hx : h[i]? = some (.segment a rs ws))
    (hnotA : ∀ y, h[j]? = some y → y.program? ≠ some a) :
    ¬ DirectHB l h q i j := by
  rintro ⟨x, y, hxi, hyj, _, hdir⟩
  rw [hx] at hxi; cases Option.some.inj hxi
  rcases hdir with ⟨a', hpx, hpy⟩ | hround | hdeliv | hsync | hcnt | hbc | hqc
  · simp only [Occurrence.program?, Option.some.injEq] at hpx; subst hpx
    exact hnotA y hyj hpy
  · rcases hround with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, ha, _⟩
    simp [hx, Occurrence.event?] at ha
  · rcases hdeliv with ⟨_, _, hev, _⟩; simp [Occurrence.event?] at hev
  · rcases hsync with ⟨_, _, _, _, hev, _⟩; simp [Occurrence.event?] at hev
  · rcases hcnt with ⟨_, _, _, _, _, _, _, _, _, _, ha, _⟩; simp [hx, Occurrence.event?] at ha
  · rcases hbc with ⟨_, _, _, _, _, _, ha, _⟩; rw [hx] at ha; simp at ha
  · rcases hqc with ⟨_, _, _, _, _, _, _, _, ha, _⟩; rw [hx] at ha; simp at ha

/-- Under `withPreBarrier = false`, run CTA `0` on ranks `0 .. n-1` through chunk `0` wait,
local-reduce, and immediate `topk_done_ptr` publish (leaving all `p > 0` untouched!). -/
private theorem run_nopre_cta0_publish_all (g : HostGeo) (inp : Inputs g) (w : CellWrites) :
    let cfg : LaunchCfg := { withPreBarrier := false }
    ∀ (n : Nat) (_ : n ≤ g.R) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      (∀ r : Fin g.R, r.val < n → s.mem.cell (gemmDoneCell r.val 0) = .of .nat 1) →
      (∀ r : Fin g.R, r.val < n → s.pc (cons g r (pZero g)) = some (.ready (.consGemmWait (chZero g)))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        (∀ r' : Fin g.R, Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar r') =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar r')) ∧
        (∀ a, (∀ r : Fin g.R, r.val < n → a ≠ cons g r (pZero g)) → s'.pc a = s.pc a) ∧
        (∀ r : Fin g.R, r.val < n → s'.pc (cons g r (pZero g)) = some (.ready (.consPoll (chZero g) (rZero g)))) ∧
        (∀ r : Fin g.R, r.val < n → s'.mem.cell (topkDoneCell r.val 0) = .of .nat 1) ∧
        (∀ q : Addr, q.region ≠ "symm_reduce_buffer" → q.region ≠ "topk_done_ptr" → s'.mem.cell q = s.mem.cell q) := by
  intro cfg n; induction n with
  | zero =>
    intro _ s hpil hno _ _
    exact ⟨[], s, .nil s, hpil, hno, fun _ => rfl, fun _ _ => rfl, fun _ h => by omega,
      fun _ h => by omega, fun _ _ _ => rfl⟩
  | succ m ih =>
    intro hle s hpil hno hgd hpc
    obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcO1, hpcD1, htd1, hmem1⟩ :=
      ih (by omega) s hpil hno (fun r hr => hgd r (by omega)) (fun r hr => hpc r (by omega))
    let rm : Fin g.R := ⟨m, by omega⟩
    have hpc_m : s1.pc (cons g rm (pZero g)) = some (.ready (.consGemmWait (chZero g))) := by
      rw [hpcO1 (cons g rm (pZero g)) (fun r' hr' h => by have := (cons_inj h).1; simp [rm, Fin.ext_iff] at this; omega)]
      exact hpc rm (by simp [rm])
    have hgd_m : s1.mem.cell (gemmDoneCell m 0) = .of .nat 1 := by
      rw [hmem1 _ (by simp [gemmDoneCell]) (by simp [gemmDoneCell])]; exact hgd rm (by simp [rm])
    -- Step 1: init seg → gemmWait
    have hstep1 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno1 hpc_m (by simp [program_cons, consProg, emptySeg])
      (fun _ hq => by simp [program_cons, consProg, emptySeg] at hq)
      (by simp [program_cons, consProg, emptySeg]; rfl)
    set s2 : Config (PC g) := { s1 with
      history := s1.history ++ [.segment (cons g rm (pZero g)) ∅ ∅]
      pc := Function.update s1.pc (cons g rm (pZero g))
        (some (.waiting (consGemmWaitEmit g rm (pZero g) (chZero g)) [] fun _ => .consLocalReduce (chZero g))) }
    have hstep1' : step (hostConfigLaunch g cfg inp w) s1 (.agent (cons g rm (pZero g))) s2 := by
      simpa [s2, program_cons, consProg, emptySeg, Next.cursor] using hstep1
    have hno2 : ∀ occ ∈ s2.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno1 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
    -- Step 2: gemmWait fire
    have hpc2 : s2.pc (cons g rm (pZero g)) = some (.waiting (consGemmWaitEmit g rm (pZero g) (chZero g)) [] fun _ => .consLocalReduce (chZero g)) := by
      simp [s2]
    have hstep2 := cfg_step_wait (cfg := cfg) (inp := inp) (w := w) (s := s2) hpil1 hno2 hpc2
      (by intro _ q _ hm; simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
          exact accessible_local_global rm.val [(pZero g).val] "gemm_done_flag" 0)
      (by simp only [s2, Machine.count?, chZero]; rw [hgd_m]; simp [MemCell.readAs, MemCell.of]) rfl
    set s3 : Config (PC g) := {
      mem := s2.mem
      history := s2.history ++ [.issued (cons g rm (pZero g)) (consGemmWaitEmit g rm (pZero g) (chZero g))]
      pending := s2.pending
      pc := Function.update s2.pc (cons g rm (pZero g)) (some (.ready (.consLocalReduce (chZero g)))) }
    have hstep2' : step (hostConfigLaunch g cfg inp w) s2 (.agent (cons g rm (pZero g))) s3 := by
      simpa [s3, consGemmWaitEmit] using hstep2
    have hno3 : ∀ occ ∈ s3.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno2 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consGemmWaitEmit]
    -- Step 3: localReduce seg (skips pre-barrier straight to `consPublishEmit`!)
    have hpc3 : s3.pc (cons g rm (pZero g)) = some (.ready (.consLocalReduce (chZero g))) := by simp [s3]
    have hstep3 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno3 hpc3 (by simp [program_cons, consProg, consLocalReduceSeg])
      (fun q hq => by
        simp only [program_cons, consProg, consLocalReduceSeg, consLocalReduceReads, consLocalReduceWrites,
          Set.mem_union, Set.mem_setOf_eq] at hq
        rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
        · exact accessible_local_global rm.val [(pZero g).val] "grouped_gemm_out" _
        · exact accessible_local_global rm.val [(pZero g).val] "symm_reduce_buffer" _)
      (by simp [program_cons, consProg, consLocalReduceSeg]; rfl)
    set s4 : Config (PC g) := { s3 with
      mem := writeLocalMap s3.mem (cons g rm (pZero g)) "symm_reduce_buffer"
        (consLocalReduceVal? g cfg rm (pZero g) (chZero g) s3.mem)
      history := s3.history ++ [.segment (cons g rm (pZero g))
        (consLocalReduceReads g cfg rm (pZero g) (chZero g))
        (consLocalReduceWrites g cfg rm (pZero g) (chZero g))]
      pc := Function.update s3.pc (cons g rm (pZero g))
        (some (.waiting (consPublishEmit g rm (chZero g)) [] fun _ => .consPoll (chZero g) (rZero g))) }
    have hstep3' : step (hostConfigLaunch g cfg inp w) s3 (.agent (cons g rm (pZero g))) s4 := by
      simpa [s4, cfg, program_cons, consProg, consLocalReduceSeg, Next.cursor] using hstep3
    have hno4 : ∀ occ ∈ s4.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
      intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno3 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
    -- Step 4: `consPublishEmit` store `topkDoneCell rm 0 := 1`
    have hpc4 : s4.pc (cons g rm (pZero g)) = some (.waiting (consPublishEmit g rm (chZero g)) [] fun _ => .consPoll (chZero g) (rZero g)) := by
      simp [s4]
    have hstep4 := cfg_step_store (cfg := cfg) (inp := inp) (w := w) (s := s4) hpil1 hno4 hpc4
      (accessible_symm_global _ rm.val "topk_done_ptr" 0 rfl)
    set s5 : Config (PC g) := {
      mem := w.put s4.mem (topkDoneCell rm.val 0) (.of .nat 1)
      history := s4.history ++ [.issued (cons g rm (pZero g)) (consPublishEmit g rm (chZero g))]
      pending := s4.pending
      pc := Function.update s4.pc (cons g rm (pZero g)) (some (.ready (.consPoll (chZero g) (rZero g)))) }
    have hstep4' : step (hostConfigLaunch g cfg inp w) s4 (.agent (cons g rm (pZero g))) s5 := by
      simpa [s5, consPublishEmit, chZero] using hstep4
    refine ⟨sc1 ++ [.agent (cons g rm (pZero g)), .agent (cons g rm (pZero g)),
        .agent (cons g rm (pZero g)), .agent (cons g rm (pZero g))], s5,
      run_trans hrun1 (.cons hstep1' (.cons hstep2' (.cons hstep3' (.cons hstep4' (.nil _))))),
      hpil1, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro occ hocc b t
      rcases List.mem_append.mp hocc with h | h
      · exact hno4 occ h b t
      · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consPublishEmit]
    · intro r'
      have ht2 : s2.trace = s1.trace := by simp [s2, Machine.trace, Occurrence.event?]
      have ht3 : s3.trace = s2.trace ++ [(cons g rm (pZero g), (consGemmWaitEmit g rm (pZero g) (chZero g)).event)] := by
        simp [s3, Machine.trace, Occurrence.event?, consGemmWaitEmit]
      have ht4 : s4.trace = s3.trace := by simp [s4, Machine.trace, Occurrence.event?]
      have ht5 : s5.trace = s4.trace ++ [(cons g rm (pZero g), (consPublishEmit g rm (chZero g)).event)] := by
        simp [s5, Machine.trace, Occurrence.event?, consPublishEmit]
      rw [ht5, counterValue_append_none _ _ _ _ (by simp [consPublishEmit, Event.bump?]), ht4, ht3,
          counterValue_append_none _ _ _ _ (by simp [consGemmWaitEmit, Event.bump?]), ht2, hbar1 r']
    · intro a ha
      have hne : a ≠ cons g rm (pZero g) := ha rm (by simp [rm])
      simp only [s5, s4, s3, s2, Function.update_of_ne hne]; exact hpcO1 a (fun r' hr' => ha r' (by omega))
    · intro r hr
      by_cases heq : r.val = m
      · have : r = rm := Fin.ext heq; subst this; simp [s5]
      · have hne : cons g r (pZero g) ≠ cons g rm (pZero g) := fun h => heq (congrArg Fin.val (cons_inj h).1)
        simp only [s5, s4, s3, s2, Function.update_of_ne hne]; exact hpcD1 r (by omega)
    · intro r hr
      by_cases heq : r.val = m
      · have : r = rm := Fin.ext heq; subst this; exact w.read_same _ _ _
      · rw [w.read_other _ _ _ _ (by intro h; simp [topkDoneCell, rm] at h; exact heq h)]
        change (writeLocalMap s1.mem (cons g rm (pZero g)) "symm_reduce_buffer" _).cell _ = _
        rw [consLocalReduceSeg_cell, if_neg (by simp [topkDoneCell])]; exact htd1 r (by omega)
    · intro q hred htd
      rw [w.read_other _ _ _ _ (by intro h; subst h; exact htd rfl)]
      change (writeLocalMap s1.mem (cons g rm (pZero g)) "symm_reduce_buffer" _).cell q = _
      rw [consLocalReduceSeg_cell, if_neg (by intro h; exact hred h.2)]
      exact hmem1 q hred htd

/-- Under `withPreBarrier = false`, run non-zero CTAs `p = 1 .. n - 1` on rank `rOne g` through
chunk `0` wait, local-reduce, and post-barrier arrival (`gridBar 1` increases by `n - 1`). -/
private theorem run_nopre_rank1_nonzeros (g : HostGeo) (inp : Inputs g) (w : CellWrites) :
    let cfg : LaunchCfg := { withPreBarrier := false }
    ∀ (n : Nat) (_ : n ≤ g.P) (s : Config (PC g)),
      s.pending = [] →
      (∀ occ ∈ s.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) →
      s.mem.cell (gemmDoneCell 1 0) = .of .nat 1 →
      (∀ p : Fin g.P, 1 ≤ p.val → p.val < n → s.pc (cons g (rOne g) p) = some (.ready (.consGemmWait (chZero g)))) →
      ∃ sc s', Run (hostConfigLaunch g cfg inp w) s sc s' ∧
        s'.pending = [] ∧
        (∀ occ ∈ s'.history, ∀ b t, occ.event? ≠ some (b, .initiate t)) ∧
        Counter.value (hostConfigLaunch g cfg inp w).initialCount s'.trace (gridBar (rOne g)) =
          Counter.value (hostConfigLaunch g cfg inp w).initialCount s.trace (gridBar (rOne g)) + (n - 1) ∧
        (∀ a, (∀ p : Fin g.P, 1 ≤ p.val → p.val < n → a ≠ cons g (rOne g) p) → s'.pc a = s.pc a) ∧
        (∀ p : Fin g.P, 1 ≤ p.val → p.val < n → s'.pc (cons g (rOne g) p) = some (.ready (.consPostWait (chZero g)))) ∧
        (∀ q : Addr, q.region ≠ "symm_reduce_buffer" → s'.mem.cell q = s.mem.cell q) := by
  intro cfg n; induction n with
  | zero =>
    intro _ s hpil hno _ _
    exact ⟨[], s, .nil s, hpil, hno, by simp, fun _ _ => rfl, fun _ h1 h2 => by omega, fun _ _ => rfl⟩
  | succ m ih =>
    intro hle s hpil hno hgd hpc
    by_cases hm0 : m = 0
    · subst hm0
      exact ⟨[], s, .nil s, hpil, hno, by simp, fun _ _ => rfl, fun _ h1 h2 => by omega, fun _ _ => rfl⟩
    · obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcO1, hpcD1, hmem1⟩ :=
        ih (by omega) s hpil hno hgd (fun p h1 h2 => hpc p h1 (by omega))
      let pm : Fin g.P := ⟨m, by omega⟩
      have hpmNe0 : pm ≠ pZero g := fun h => hm0 (congrArg Fin.val h)
      have hpc_m : s1.pc (cons g (rOne g) pm) = some (.ready (.consGemmWait (chZero g))) := by
        rw [hpcO1 (cons g (rOne g) pm) (fun p h1 h2 h => by have := (cons_inj h).2; simp [pm, Fin.ext_iff] at this; omega)]
        exact hpc pm (by simp [pm]; omega) (by simp [pm])
      have hgd1 : s1.mem.cell (gemmDoneCell 1 0) = .of .nat 1 := by
        rw [hmem1 _ (by simp [gemmDoneCell])]; exact hgd
      -- 1. init seg
      have hstep1 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno1 hpc_m (by simp [program_cons, consProg, emptySeg])
        (fun _ hq => by simp [program_cons, consProg, emptySeg] at hq)
        (by simp [program_cons, consProg, emptySeg]; rfl)
      set s2 : Config (PC g) := { s1 with
        history := s1.history ++ [.segment (cons g (rOne g) pm) ∅ ∅]
        pc := Function.update s1.pc (cons g (rOne g) pm)
          (some (.waiting (consGemmWaitEmit g (rOne g) pm (chZero g)) [] fun _ => .consLocalReduce (chZero g))) }
      have hstep1' : step (hostConfigLaunch g cfg inp w) s1 (.agent (cons g (rOne g) pm)) s2 := by
        simpa [s2, program_cons, consProg, emptySeg, Next.cursor] using hstep1
      have hno2 : ∀ occ ∈ s2.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
        intro occ hocc b t
        rcases List.mem_append.mp hocc with h | h
        · exact hno1 occ h b t
        · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
      -- 2. gemmWait fire
      have hpc2 : s2.pc (cons g (rOne g) pm) = some (.waiting (consGemmWaitEmit g (rOne g) pm (chZero g)) [] fun _ => .consLocalReduce (chZero g)) := by
        simp [s2]
      have hstep2 := cfg_step_wait (cfg := cfg) (inp := inp) (w := w) (s := s2) hpil1 hno2 hpc2
        (by intro _ q _ hm; simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
            exact accessible_local_global 1 [pm.val] "gemm_done_flag" 0)
        (by simp only [s2, Machine.count?, rOne, chZero]; rw [hgd1]; simp [MemCell.readAs, MemCell.of]) rfl
      set s3 : Config (PC g) := {
        mem := s2.mem
        history := s2.history ++ [.issued (cons g (rOne g) pm) (consGemmWaitEmit g (rOne g) pm (chZero g))]
        pending := s2.pending
        pc := Function.update s2.pc (cons g (rOne g) pm) (some (.ready (.consLocalReduce (chZero g)))) }
      have hstep2' : step (hostConfigLaunch g cfg inp w) s2 (.agent (cons g (rOne g) pm)) s3 := by
        simpa [s3, consGemmWaitEmit] using hstep2
      have hno3 : ∀ occ ∈ s3.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
        intro occ hocc b t
        rcases List.mem_append.mp hocc with h | h
        · exact hno2 occ h b t
        · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consGemmWaitEmit]
      -- 3. localReduce seg → directly waits on post-barrier arrival (`consBarArriveEmit`)!
      have hpc3 : s3.pc (cons g (rOne g) pm) = some (.ready (.consLocalReduce (chZero g))) := by simp [s3]
      have hstep3 := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno3 hpc3 (by simp [program_cons, consProg, consLocalReduceSeg])
        (fun q hq => by
          simp only [program_cons, consProg, consLocalReduceSeg, consLocalReduceReads, consLocalReduceWrites,
            Set.mem_union, Set.mem_setOf_eq] at hq
          rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
          · exact accessible_local_global 1 [pm.val] "grouped_gemm_out" _
          · exact accessible_local_global 1 [pm.val] "symm_reduce_buffer" _)
        (by simp [program_cons, consProg, consLocalReduceSeg]; rfl)
      set s4 : Config (PC g) := { s3 with
        mem := writeLocalMap s3.mem (cons g (rOne g) pm) "symm_reduce_buffer"
          (consLocalReduceVal? g cfg (rOne g) pm (chZero g) s3.mem)
        history := s3.history ++ [.segment (cons g (rOne g) pm)
          (consLocalReduceReads g cfg (rOne g) pm (chZero g))
          (consLocalReduceWrites g cfg (rOne g) pm (chZero g))]
        pc := Function.update s3.pc (cons g (rOne g) pm)
          (some (.waiting (consBarArriveEmit g (rOne g) pm) [] fun _ => .consPostWait (chZero g))) }
      have hstep3' : step (hostConfigLaunch g cfg inp w) s3 (.agent (cons g (rOne g) pm)) s4 := by
        simpa [s4, cfg, program_cons, consProg, hpmNe0, consLocalReduceSeg, Next.cursor] using hstep3
      have hno4 : ∀ occ ∈ s4.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
        intro occ hocc b t
        rcases List.mem_append.mp hocc with h | h
        · exact hno3 occ h b t
        · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
      -- 4. post-barrier arrival bump (`gridBar 1` += 1)
      have hpc4 : s4.pc (cons g (rOne g) pm) = some (.waiting (consBarArriveEmit g (rOne g) pm) [] fun _ => .consPostWait (chZero g)) := by
        simp [s4]
      have hstep4 := cfg_step_bump (cfg := cfg) (inp := inp) (w := w) (s := s4) hpil1 hno4 hpc4
      set s5 : Config (PC g) := {
        mem := s4.mem
        history := s4.history ++ [.issued (cons g (rOne g) pm) (consBarArriveEmit g (rOne g) pm)]
        pending := s4.pending
        pc := Function.update s4.pc (cons g (rOne g) pm) (some (.ready (.consPostWait (chZero g)))) }
      have hstep4' : step (hostConfigLaunch g cfg inp w) s4 (.agent (cons g (rOne g) pm)) s5 := by
        simpa [s5, consBarArriveEmit] using hstep4
      refine ⟨sc1 ++ [.agent (cons g (rOne g) pm), .agent (cons g (rOne g) pm),
          .agent (cons g (rOne g) pm), .agent (cons g (rOne g) pm)], s5,
        run_trans hrun1 (.cons hstep1' (.cons hstep2' (.cons hstep3' (.cons hstep4' (.nil _))))),
        hpil1, ?_, ?_, ?_, ?_, ?_⟩
      · intro occ hocc b t
        rcases List.mem_append.mp hocc with h | h
        · exact hno4 occ h b t
        · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consBarArriveEmit]
      · have ht2 : s2.trace = s1.trace := by simp [s2, Machine.trace, Occurrence.event?]
        have ht3 : s3.trace = s2.trace ++ [(cons g (rOne g) pm, (consGemmWaitEmit g (rOne g) pm (chZero g)).event)] := by
          simp [s3, Machine.trace, Occurrence.event?, consGemmWaitEmit]
        have ht4 : s4.trace = s3.trace := by simp [s4, Machine.trace, Occurrence.event?]
        have ht5 : s5.trace = s4.trace ++ [(cons g (rOne g) pm, (consBarArriveEmit g (rOne g) pm).event)] := by
          simp [s5, Machine.trace, Occurrence.event?, consBarArriveEmit]
        rw [ht5, counterValue_append_bar, if_pos rfl, ht4, ht3,
            counterValue_append_none _ _ _ _ (by simp [consGemmWaitEmit, Event.bump?]), ht2, hbar1]
        omega
      · intro a ha
        have hne : a ≠ cons g (rOne g) pm := ha pm (by simp [pm]; omega) (by simp [pm])
        simp only [s5, s4, s3, s2, Function.update_of_ne hne]; exact hpcO1 a (fun p h1 h2 => ha p h1 (by omega))
      · intro p h1 h2
        by_cases heq : p.val = m
        · have : p = pm := Fin.ext heq; subst this; simp [s5]
        · have hne : cons g (rOne g) p ≠ cons g (rOne g) pm := fun h => heq (congrArg Fin.val (cons_inj h).2)
          simp only [s5, s4, s3, s2, Function.update_of_ne hne]; exact hpcD1 p h1 (by omega)
      · intro q hreg
        change (writeLocalMap s1.mem (cons g (rOne g) pm) "symm_reduce_buffer" _).cell q = _
        rw [consLocalReduceSeg_cell, if_neg (by intro h; exact hreg h.2)]; exact hmem1 q hreg

/-- **Negative Control 3 (`withPreBarrier = false`, `g.BM < g.ntokens`, `2 ≤ g.P`):**
Dropping the pre-publish `barrier_on_this_grid` allows rank `0` CTA `0` to publish `topk_done_ptr[0]`
before rank `0` CTA `1` writes M-tile `1` (`tok = g.BM`), creating a signed `DataRace` on
`reduceCell g 0 g.BM 0 0` and refuting both `DRF` and `ImplementsAll`. -/
theorem dropped_pre_barrier_not_drf (g : HostGeo) (hBMlt : g.BM < g.ntokens) (hP2 : 2 ≤ g.P)
    (inp : Inputs g) (w : CellWrites) {init : DistState} (hclr : ClearedFlags g init) :
    ¬ DRF (hostConfigLaunch g { withPreBarrier := false } inp w) init := by
  let cfg : LaunchCfg := { withPreBarrier := false }
  let l := hostConfigLaunch g cfg inp w
  let pOne : Fin g.P := ⟨1, by omega⟩
  let qRace : Addr := reduceCell g 0 g.BM 0 0
  have hRowOwned : rowOwnedByCTA g cfg pOne g.BM := by
    refine ⟨Nat.lt_of_lt_of_le hBMlt g.ntokens_le_padded, ?_, fun _ => hBMlt⟩
    rw [Nat.div_self g.hBM, Nat.mod_eq_of_lt hP2]
  have hColActive : colActiveInChunk g cfg (chZero g) 0 :=
    ⟨g.N_pos, by simp [chZero], by simp [chZero, cfg, effTileCols]; exact g.hBN⟩
  -- 1. Run chunk 0 producers on all ranks
  obtain ⟨sc1, s1, hrun1, hpil1, hno1, hbar1, hpcO1, _, hgd1, _⟩ :=
    run_prods_chunk_ranks g cfg rfl inp w (chZero g) g.R (le_refl _) (l.initial init) rfl
      (fun _ h => by simp [Launch.initial] at h)
      (fun r _ => ⟨(hclr r (chZero g)).1, (hclr r (chZero g)).2.1⟩)
      (fun r k _ => by simp [Launch.initial, l, start_prod])
  -- 2. Run CTA 0 on all ranks through chunk 0 local-reduce and immediate `topk_done_ptr[0] := 1`
  obtain ⟨sc2, s2, hrun2, hpil2, hno2, hbar2, hpcO2, hpcC0, htd2, hmem2⟩ :=
    run_nopre_cta0_publish_all g inp w g.R (le_refl _) s1 hpil1 hno1 (fun r _ => hgd1 r r.isLt)
      (fun r _ => by
        rw [hpcO1 (cons g r (pZero g)) (fun r' k' _ => Ne.symm (prod_ne_cons r' (chZero g) k' r (pZero g)))]
        simp [Launch.initial, l, start_cons])
  -- 3. Rank 1 CTA 0 polls all peers and arrives at `gridBar 1` (`gridBar 1 = 1`)
  obtain ⟨sc3, s3, hrun3, hmem3, hpil3, hno3, hbar3, hpcO3, hpcR1C0⟩ :=
    run_cons_poll_suffix g cfg rfl inp w (rOne g) (chZero g) g.R (rZero g) (by simp [rZero]) s2 hpil2 hno2
      (fun peer => htd2 peer peer.isLt) (hpcC0 (rOne g) (rOne g).isLt)
  -- CTA 0 on rank 1 runs `consPostArrive` seg + bump
  have hstep3a := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno3 hpcR1C0 (by simp [program_cons, consProg, emptySeg])
    (fun _ hq => by simp [program_cons, consProg, emptySeg] at hq)
    (by simp [program_cons, consProg, emptySeg]; rfl)
  set s3a : Config (PC g) := { s3 with
    history := s3.history ++ [.segment (cons g (rOne g) (pZero g)) ∅ ∅]
    pc := Function.update s3.pc (cons g (rOne g) (pZero g))
      (some (.waiting (consBarArriveEmit g (rOne g) (pZero g)) [] fun _ => .consPostWait (chZero g))) }
  have hstep3a' : step l s3 (.agent (cons g (rOne g) (pZero g))) s3a := by
    simpa [s3a, l, program_cons, consProg, emptySeg, Next.cursor] using hstep3a
  have hno3a : ∀ occ ∈ s3a.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
    intro occ hocc b t
    rcases List.mem_append.mp hocc with h | h
    · exact hno3 occ h b t
    · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
  have hpc3a : s3a.pc (cons g (rOne g) (pZero g)) = some (.waiting (consBarArriveEmit g (rOne g) (pZero g)) [] fun _ => .consPostWait (chZero g)) := by
    simp [s3a]
  have hstep3b := cfg_step_bump (cfg := cfg) (inp := inp) (w := w) (s := s3a) hpil3 hno3a hpc3a
  set s4 : Config (PC g) := {
    mem := s3a.mem
    history := s3a.history ++ [.issued (cons g (rOne g) (pZero g)) (consBarArriveEmit g (rOne g) (pZero g))]
    pending := s3a.pending
    pc := Function.update s3a.pc (cons g (rOne g) (pZero g)) (some (.ready (.consPostWait (chZero g)))) }
  have hstep3b' : step l s3a (.agent (cons g (rOne g) (pZero g))) s4 := by
    simpa [s4, l, consBarArriveEmit] using hstep3b
  have hno4 : ∀ occ ∈ s4.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
    intro occ hocc b t
    rcases List.mem_append.mp hocc with h | h
    · exact hno3a occ h b t
    · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consBarArriveEmit]
  -- 4. Run non-zero CTAs `p = 1 .. P - 1` on rank 1 through local-reduce and post-barrier arrival (`gridBar 1 = P`!)
  have hgd4_r1 : s4.mem.cell (gemmDoneCell 1 0) = .of .nat 1 := by
    change s3.mem.cell _ = _; rw [hmem3, hmem2 _ (by simp [gemmDoneCell]) (by simp [gemmDoneCell])]
    exact hgd1 (rOne g) (rOne g).isLt
  have hpc4_r1nz : ∀ p : Fin g.P, 1 ≤ p.val → p.val < g.P →
      s4.pc (cons g (rOne g) p) = some (.ready (.consGemmWait (chZero g))) := by
    intro p h1 _
    have hne0 : p ≠ pZero g := fun h => by have := congrArg Fin.val h; simp [pZero] at this; omega
    have hne : cons g (rOne g) p ≠ cons g (rOne g) (pZero g) := fun h => hne0 (cons_inj h).2
    simp only [s4, s3a, Function.update_of_ne hne]
    rw [hpcO3 _ hne, hpcO2 _ (fun _ _ h => hne0 (cons_inj h).2),
        hpcO1 _ (fun r' k' _ => Ne.symm (prod_ne_cons r' (chZero g) k' (rOne g) p))]
    simp [Launch.initial, l, start_cons]
  obtain ⟨sc5, s5, hrun5, hpil5, hno5, hbar5, hpcO5, hpcD5, hmem5⟩ :=
    run_nopre_rank1_nonzeros g inp w g.P (le_refl _) s4 hpil3 hno4 hgd4_r1 hpc4_r1nz
  -- Now `gridBar 1 = g.P`!
  have hbar5_eq : Counter.value l.initialCount s5.trace (gridBar (rOne g)) = g.P := by
    have ht3a : s3a.trace = s3.trace := by simp [s3a, Machine.trace, Occurrence.event?]
    have ht4 : s4.trace = s3a.trace ++ [(cons g (rOne g) (pZero g), (consBarArriveEmit g (rOne g) (pZero g)).event)] := by
      simp [s4, Machine.trace, Occurrence.event?, consBarArriveEmit]
    have hbar0 : Counter.value l.initialCount (l.initial init).trace (gridBar (rOne g)) = 0 := by
      simp [Launch.initial, Machine.trace, Counter.value, Launch.initialCount, l, hostConfigLaunch, gridBar]
    rw [hbar5, ht4, counterValue_append_bar, if_pos rfl, ht3a, hbar3 (rOne g), hbar2 (rOne g), hbar1 (rOne g), hbar0]
    omega
  -- 5. Rank 1 CTA 1 (`pOne`) passes `consPostWait 0` (`gridBar 1 = P ≥ 1 * P`) and executes `consAllReduce 0` (READS `qRace` at index `i`!)
  have hpc5_r1p1 : s5.pc (cons g (rOne g) pOne) = some (.ready (.consPostWait (chZero g))) :=
    hpcD5 pOne (by simp [pOne]) pOne.isLt
  have hstep5a := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno5 hpc5_r1p1 (by simp [program_cons, consProg, emptySeg])
    (fun _ hq => by simp [program_cons, consProg, emptySeg] at hq)
    (by simp [program_cons, consProg, emptySeg]; rfl)
  set s5a : Config (PC g) := { s5 with
    history := s5.history ++ [.segment (cons g (rOne g) pOne) ∅ ∅]
    pc := Function.update s5.pc (cons g (rOne g) pOne)
      (some (.waiting (consBarWaitEmit g (rOne g) pOne (1 * g.P)) [] fun _ => .consAllReduce (chZero g))) }
  have hstep5a' : step l s5 (.agent (cons g (rOne g) pOne)) s5a := by
    simpa [s5a, l, cfg, program_cons, consProg, chZero, emptySeg, Next.cursor] using hstep5a
  have hno5a : ∀ occ ∈ s5a.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
    intro occ hocc b t
    rcases List.mem_append.mp hocc with h | h
    · exact hno5 occ h b t
    · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?]
  have hbar5a : Counter.value l.initialCount s5a.trace (gridBar (rOne g)) = g.P := by
    have ht : s5a.trace = s5.trace := by simp [s5a, Machine.trace, Occurrence.event?]
    rw [ht, hbar5_eq]
  have hpc5a : s5a.pc (cons g (rOne g) pOne) = some (.waiting (consBarWaitEmit g (rOne g) pOne (1 * g.P)) [] fun _ => .consAllReduce (chZero g)) := by
    simp [s5a]
  have hstep5b := cfg_step_wait (cfg := cfg) (inp := inp) (w := w) (s := s5a) hpil5 hno5a hpc5a
    (by intro _ _ _ hm; simp [Event.accesses, gridBar] at hm)
    (show s5a.toMachine.count? _ (gridBar (rOne g)) = some g.P by
      simp only [Machine.count?, gridBar]; rw [← hbar5a]; rfl)
    (by dsimp only [Cmp.holds]; omega)
  set s5b : Config (PC g) := {
    mem := s5a.mem
    history := s5a.history ++ [.issued (cons g (rOne g) pOne) (consBarWaitEmit g (rOne g) pOne (1 * g.P))]
    pending := s5a.pending
    pc := Function.update s5a.pc (cons g (rOne g) pOne) (some (.ready (.consAllReduce (chZero g)))) }
  have hstep5b' : step l s5a (.agent (cons g (rOne g) pOne)) s5b := by
    simpa [s5b, l, consBarWaitEmit] using hstep5b
  have hno5b : ∀ occ ∈ s5b.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
    intro occ hocc b t
    rcases List.mem_append.mp hocc with h | h
    · exact hno5a occ h b t
    · simp only [List.mem_singleton] at h; subst h; simp [Occurrence.event?, consBarWaitEmit]
  have hpc5b : s5b.pc (cons g (rOne g) pOne) = some (.ready (.consAllReduce (chZero g))) := by simp [s5b]
  have hstep5c := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno5b hpc5b (by simp [program_cons, consProg, consAllReduceSeg])
    (fun q hq => by
      simp only [program_cons, consProg, consAllReduceSeg, consAllReduceReads, consAllReduceWrites,
        Set.mem_union, Set.mem_setOf_eq] at hq
      rcases hq with ⟨peer, _, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
      · exact accessible_symm_global _ peer.val "symm_reduce_buffer" _ rfl
      · exact accessible_local_global 1 [pOne.val] "symm_output_buffer" _)
    (by simp [program_cons, consProg, consAllReduceSeg]; rfl)
  let occI := Occurrence.segment (cons g (rOne g) pOne)
    (consAllReduceReads g cfg pOne (chZero g)) (consAllReduceWrites g cfg (rOne g) pOne (chZero g))
  set s6 : Config (PC g) := { s5b with
    mem := writeLocalMap s5b.mem (cons g (rOne g) pOne) "symm_output_buffer"
      (consAllReduceVal? g cfg pOne (chZero g) s5b.mem)
    history := s5b.history ++ [occI]
    pc := Function.update s5b.pc (cons g (rOne g) pOne)
      (((l.program (cons g (rOne g) pOne)).next (.consAllReduce (chZero g)) s5b.mem).cursor) }
  have hstep5c' : step l s5b (.agent (cons g (rOne g) pOne)) s6 := by
    simpa [s6, occI, l, program_cons, consProg, consAllReduceSeg] using hstep5c
  have hno6 : ∀ occ ∈ s6.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
    intro occ hocc b t
    rcases List.mem_append.mp hocc with h | h
    · exact hno5b occ h b t
    · simp only [List.mem_singleton] at h; subst h; simp [occI, Occurrence.event?]
  -- 6. Now ONLY rank 0 CTA 1 (`cons g (rZero g) pOne`) steps 3 times: init seg → gemmWait fire → localReduce seg (WRITES `qRace` at index `j`!)
  have hne01 : rZero g ≠ rOne g := fun h => by have := congrArg Fin.val h; simp [rZero, rOne] at this
  have hneP01 : pOne ≠ pZero g := fun h => by have := congrArg Fin.val h; simp [pOne, pZero] at this
  have hpc6_r0p1 : s6.pc (cons g (rZero g) pOne) = some (.ready (.consGemmWait (chZero g))) := by
    have hneA : cons g (rZero g) pOne ≠ cons g (rOne g) pOne := fun h => hne01 (cons_inj h).1
    have hneB : cons g (rZero g) pOne ≠ cons g (rOne g) (pZero g) := fun h => hne01 (cons_inj h).1
    simp only [s6, s5b, s5a, Function.update_of_ne hneA]
    rw [hpcO5 _ (fun _ _ _ h => hne01 (cons_inj h).1)]
    simp only [s4, s3a, Function.update_of_ne hneB]
    rw [hpcO3 _ hneB, hpcO2 _ (fun _ _ h => hneP01 (cons_inj h).2),
        hpcO1 _ (fun r' k' _ => Ne.symm (prod_ne_cons r' (chZero g) k' (rZero g) pOne))]
    simp [Launch.initial, l, start_cons]
  have hgd6_r0 : s6.mem.cell (gemmDoneCell 0 0) = .of .nat 1 := by
    change (writeLocalMap s5.mem (cons g (rOne g) pOne) "symm_output_buffer" _).cell _ = _
    rw [consAllReduceSeg_cell, if_neg (by simp [gemmDoneCell])]
    rw [hmem5 _ (by simp [gemmDoneCell])]
    change s3.mem.cell _ = _; rw [hmem3, hmem2 _ (by simp [gemmDoneCell]) (by simp [gemmDoneCell])]
    exact hgd1 (rZero g) (rZero g).isLt
  have hstep6a := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno6 hpc6_r0p1 (by simp [program_cons, consProg, emptySeg])
    (fun _ hq => by simp [program_cons, consProg, emptySeg] at hq)
    (by simp [program_cons, consProg, emptySeg]; rfl)
  let occ6a := Occurrence.segment (cons g (rZero g) pOne) ∅ ∅
  set s6a : Config (PC g) := { s6 with
    history := s6.history ++ [occ6a]
    pc := Function.update s6.pc (cons g (rZero g) pOne)
      (some (.waiting (consGemmWaitEmit g (rZero g) pOne (chZero g)) [] fun _ => .consLocalReduce (chZero g))) }
  have hstep6a' : step l s6 (.agent (cons g (rZero g) pOne)) s6a := by
    simpa [s6a, occ6a, l, program_cons, consProg, emptySeg, Next.cursor] using hstep6a
  have hno6a : ∀ occ ∈ s6a.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
    intro occ hocc b t
    rcases List.mem_append.mp hocc with h | h
    · exact hno6 occ h b t
    · simp only [List.mem_singleton] at h; subst h; simp [occ6a, Occurrence.event?]
  have hpc6a : s6a.pc (cons g (rZero g) pOne) = some (.waiting (consGemmWaitEmit g (rZero g) pOne (chZero g)) [] fun _ => .consLocalReduce (chZero g)) := by
    simp [s6a]
  have hstep6b := cfg_step_wait (cfg := cfg) (inp := inp) (w := w) (s := s6a) hpil5 hno6a hpc6a
    (by intro _ q _ hm; simp [Event.accesses] at hm; rcases hm with ⟨_, rfl, _⟩
        exact accessible_local_global 0 [pOne.val] "gemm_done_flag" 0)
    (by simp only [s6a, Machine.count?, rZero, chZero]; rw [hgd6_r0]; simp [MemCell.readAs, MemCell.of]) rfl
  let occ6b := Occurrence.issued (cons g (rZero g) pOne) (consGemmWaitEmit g (rZero g) pOne (chZero g))
  set s6b : Config (PC g) := {
    mem := s6a.mem
    history := s6a.history ++ [occ6b]
    pending := s6a.pending
    pc := Function.update s6a.pc (cons g (rZero g) pOne) (some (.ready (.consLocalReduce (chZero g)))) }
  have hstep6b' : step l s6a (.agent (cons g (rZero g) pOne)) s6b := by
    simpa [s6b, occ6b, l, consGemmWaitEmit] using hstep6b
  have hno6b : ∀ occ ∈ s6b.history, ∀ b t, occ.event? ≠ some (b, .initiate t) := by
    intro occ hocc b t
    rcases List.mem_append.mp hocc with h | h
    · exact hno6a occ h b t
    · simp only [List.mem_singleton] at h; subst h; simp [occ6b, Occurrence.event?, consGemmWaitEmit]
  have hpc6b : s6b.pc (cons g (rZero g) pOne) = some (.ready (.consLocalReduce (chZero g))) := by simp [s6b]
  have hstep6c := cfg_step_seg (cfg := cfg) (inp := inp) (w := w) hno6b hpc6b (by simp [program_cons, consProg, consLocalReduceSeg])
    (fun q hq => by
      simp only [program_cons, consProg, consLocalReduceSeg, consLocalReduceReads, consLocalReduceWrites,
        Set.mem_union, Set.mem_setOf_eq] at hq
      rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, rfl⟩
      · exact accessible_local_global 0 [pOne.val] "grouped_gemm_out" _
      · exact accessible_local_global 0 [pOne.val] "symm_reduce_buffer" _)
    (by simp [program_cons, consProg, consLocalReduceSeg]; rfl)
  let occJ := Occurrence.segment (cons g (rZero g) pOne)
    (consLocalReduceReads g cfg (rZero g) pOne (chZero g))
    (consLocalReduceWrites g cfg (rZero g) pOne (chZero g))
  set sFinal : Config (PC g) := { s6b with
    mem := writeLocalMap s6b.mem (cons g (rZero g) pOne) "symm_reduce_buffer"
      (consLocalReduceVal? g cfg (rZero g) pOne (chZero g) s6b.mem)
    history := s6b.history ++ [occJ]
    pc := Function.update s6b.pc (cons g (rZero g) pOne)
      (((l.program (cons g (rZero g) pOne)).next (.consLocalReduce (chZero g)) s6b.mem).cursor) }
  have hstep6c' : step l s6b (.agent (cons g (rZero g) pOne)) sFinal := by
    simpa [sFinal, occJ, l, program_cons, consProg, consLocalReduceSeg] using hstep6c
  -- Combine into one reachable `Run l (l.initial init) sched sFinal`
  have hrunTotal : ∃ sched, Run l (l.initial init) sched sFinal :=
    ⟨_, run_trans (run_trans (run_trans (run_trans (run_trans hrun1 hrun2) hrun3)
      (.cons hstep3a' (.cons hstep3b' (.nil _)))) hrun5)
      (.cons hstep5a' (.cons hstep5b' (.cons hstep5c' (.cons hstep6a' (.cons hstep6b' (.cons hstep6c' (.nil _)))))))⟩
  obtain ⟨sched, hrunTotal⟩ := hrunTotal
  -- Exhibit signed `DataRace` at `i := s5b.history.length` vs `j := s5b.history.length + 3`!
  intro hdrf
  apply hdrf sched sFinal hrunTotal
  let i := s5b.history.length
  let j := i + 3
  have hHist : sFinal.history = s5b.history ++ [occI, occ6a, occ6b, occJ] := by
    simp [sFinal, s6b, s6a, s6, List.append_assoc]
  have hxi : sFinal.history[i]? = some occI := by
    rw [hHist, List.getElem?_append_right (le_refl _)]; simp
  have hyj : sFinal.history[j]? = some occJ := by
    rw [hHist, List.getElem?_append_right (by omega : s5b.history.length ≤ j)]
    have : j - s5b.history.length = 3 := by omega
    rw [this]; rfl
  have haccI : occI.access qRace .load .plain := by
    simp only [occI, seg_access_simp, true_and]
    left; refine ⟨rZero g, g.BM, 0, hRowOwned, hColActive, ?_⟩
    simp [qRace, reduceCell, tokColOff, rZero]
  have haccJ : occJ.access qRace .store .plain := by
    simp only [occJ, seg_access_simp, true_and]
    right; refine ⟨g.BM, 0, hRowOwned, hColActive, ?_⟩
    simp [qRace, reduceCell, tokColOff, rZero]
  refine ⟨i, j, occI, occJ, qRace, .load, .store, .plain, .plain, by omega, hxi, hyj, haccI, haccJ,
    by simp [AccessKind.writes], by simp [Mode.AtomicFor], ?_⟩
  -- Prove `¬ HB l sFinal.history qRace i j`: zero `DirectHB` edges leave `i`!
  intro hhb
  have hfirst : ∀ {b}, Relation.TransGen (DirectHB l sFinal.history qRace) i b → ∃ m, DirectHB l sFinal.history qRace i m := by
    intro b h
    induction h with
    | single h => exact ⟨_, h⟩
    | tail _ _ ih => exact ih
  obtain ⟨m, hm⟩ := hfirst hhb
  have hltm : i < m := by rcases hm with ⟨_, _, _, _, hlt, _⟩; exact hlt
  refine no_directHB_from_segment_other_actor hxi ?_ hm
  intro y hym
  rw [hHist, List.getElem?_append_right (by omega : s5b.history.length ≤ m)] at hym
  have hsub : m - s5b.history.length = 1 ∨ m - s5b.history.length = 2 ∨ m - s5b.history.length = 3 := by
    have hlt4 : m - s5b.history.length < 4 := by
      by_contra hge
      have := List.getElem?_eq_none (show ([occI, occ6a, occ6b, occJ] : List Occurrence).length ≤ m - s5b.history.length by simp; omega)
      rw [this] at hym; simp at hym
    omega
  rcases hsub with h | h | h <;> rw [h] at hym <;> simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hym <;>
    subst hym <;> simp only [occ6a, occ6b, occJ, Occurrence.program?, Option.some.injEq, ne_eq] <;>
    exact fun heq => hne01 (cons_inj heq).1

theorem dropped_pre_barrier_not_implements_all (g : HostGeo) (hBMlt : g.BM < g.ntokens) (hP2 : 2 ≤ g.P)
    (inp : Inputs g) (w : CellWrites) {init : DistState} (hclr : ClearedFlags g init) :
    ¬ ImplementsAll (hostConfigLaunch g { withPreBarrier := false } inp w) init
      (hostConfigPost g inp init) :=
  fun h => dropped_pre_barrier_not_drf g hBMlt hP2 inp w hclr h.1.2.1

/-! ### Section 5: Axiom Hygiene & Pinned Trust Assumptions -/

#axiomsClean hostConfig_hb
#axiomsClean hostConfig_drf
#axiomsClean hostConfig_no_fault
#axiomsClean hostConfig_safe
#axiomsClean hostConfig_can_complete
#axiomsClean hostConfig_post
#axiomsClean hostConfig_tail_rows_preserved
#axiomsClean hostConfig_implements_all
#axiomsClean hostConfig_completes
#axiomsClean hostConfig_bf16_exact
#axiomsClean dropped_gemm_flag_not_completes
#axiomsClean dropped_tail_mask_overwrites_oob
#axiomsClean dropped_tail_mask_not_implements_all
#axiomsClean undersized_bn_not_implements_all
#axiomsClean dropped_pre_barrier_not_drf
#axiomsClean dropped_pre_barrier_not_implements_all

/-- info: Trust assumptions used by hostConfig_hb:
  none -/
#guard_msgs in #print_trust_assumptions hostConfig_hb

/-- info: Trust assumptions used by hostConfig_drf:
  none -/
#guard_msgs in #print_trust_assumptions hostConfig_drf

/-- info: Trust assumptions used by hostConfig_no_fault:
  none -/
#guard_msgs in #print_trust_assumptions hostConfig_no_fault

/-- info: Trust assumptions used by hostConfig_safe:
  none -/
#guard_msgs in #print_trust_assumptions hostConfig_safe

/-- info: Trust assumptions used by hostConfig_can_complete:
  none -/
#guard_msgs in #print_trust_assumptions hostConfig_can_complete

/-- info: Trust assumptions used by hostConfig_post:
  none -/
#guard_msgs in #print_trust_assumptions hostConfig_post

/-- info: Trust assumptions used by hostConfig_tail_rows_preserved:
  none -/
#guard_msgs in #print_trust_assumptions hostConfig_tail_rows_preserved

/-- info: Trust assumptions used by hostConfig_implements_all:
  none -/
#guard_msgs in #print_trust_assumptions hostConfig_implements_all

/-- info: Trust assumptions used by hostConfig_completes:
  none -/
#guard_msgs in #print_trust_assumptions hostConfig_completes

/-- info: Trust assumptions used by hostConfig_bf16_exact:
  none -/
#guard_msgs in #print_trust_assumptions hostConfig_bf16_exact

/-- info: Trust assumptions used by dropped_gemm_flag_not_completes:
  none -/
#guard_msgs in #print_trust_assumptions dropped_gemm_flag_not_completes

/-- info: Trust assumptions used by dropped_tail_mask_overwrites_oob:
  none -/
#guard_msgs in #print_trust_assumptions dropped_tail_mask_overwrites_oob

/-- info: Trust assumptions used by dropped_tail_mask_not_implements_all:
  none -/
#guard_msgs in #print_trust_assumptions dropped_tail_mask_not_implements_all

/-- info: Trust assumptions used by undersized_bn_not_implements_all:
  none -/
#guard_msgs in #print_trust_assumptions undersized_bn_not_implements_all

/-- info: Trust assumptions used by dropped_pre_barrier_not_drf:
  none -/
#guard_msgs in #print_trust_assumptions dropped_pre_barrier_not_drf

/-- info: Trust assumptions used by dropped_pre_barrier_not_implements_all:
  none -/
#guard_msgs in #print_trust_assumptions dropped_pre_barrier_not_implements_all

end VeriTile.Bench.MoeReduceAR.HostConfigMultiToken
