import bench.equiv.gemm_warp_specialized.WarpSpecializedStep

/-! # V3.5 (`#253`): Safety (`DRF`, `no_fault`, `Safe`) & Liveness (`CanCompleteFromEveryPrefix`, `Completes`) of `wsGemmLaunch`

Proves without C3 and with zero `CountingEdge` constructions:
- `wsGemmLaunch_drf`: Data-race freedom across all schedules, all `stages ≥ 1`, all `numK`,
  and arbitrary `(numM, numN, BM, BN, BK)`, using only S4.9 `SyncEdge.hb_of_readsFrom`,
  transfer `init → deliver`, and program order (`HB.po`).
- `wsGemmLaunch_no_fault` & `wsGemmLaunch_safe`.
- `wsGemmLaunch_canCompleteFromEveryPrefix` & `wsGemmLaunch_completes`. -/

namespace VeriTile.Bench.Equiv.GemmWarpSpecialized

open VeriTile.Dist
open VeriTile.Dist.Primitive
open VeriTile.Dist.MbarrierRing (uses uses_slot uses_succ uses_mono slot_add_div xor_one_mod_two)
open VeriTile.Dist.MbarrierRingS2 (emptySegment)
open VeriTile.Triton (MemCell TileDType FloatDType RoundingModel)
open VeriTile.TileLang.Expr
open VeriTile.TileLang.Ops

namespace WarpSpecialized

/-! ## 1. Happens-Before Helpers (Zero `CountingEdge`, Zero C3) -/

private theorem exists_index_of_lt_countP_take {α : Type} (l : List α) (p : α → Bool)
    (n k : Nat) (hk : k < (l.take n).countP p) :
    ∃ idx < n, ∃ x, l[idx]? = some x ∧ p x = Bool.true ∧ (l.take idx).countP p = k := by
  induction n generalizing k with
  | zero => simp at hk
  | succ m ih =>
    by_cases hm : m < l.length
    · have htake : l.take (m + 1) = l.take m ++ [l[m]] := List.take_succ_eq_append_getElem hm
      rw [htake, List.countP_append, List.countP_singleton] at hk
      by_cases hlt : k < (l.take m).countP p
      · obtain ⟨idx, hidx, x, hget, hp, hcnt⟩ := ih k hlt
        exact ⟨idx, by omega, x, hget, hp, hcnt⟩
      · have hpm : p l[m] = Bool.true := by
          cases h : p l[m]
          · simp [h] at hk; omega
          · rfl
        have hkeq : (l.take m).countP p = k := by
          rw [hpm] at hk; simp at hk; omega
        exact ⟨m, Nat.lt_succ_self m, l[m], List.getElem?_eq_getElem hm, hpm, hkeq⟩
    · have htake : l.take (m + 1) = l.take m := by
        rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)]
      rw [htake] at hk
      obtain ⟨idx, hidx, x, hget, hp, hcnt⟩ := ih k hk
      exact ⟨idx, by omega, x, hget, hp, hcnt⟩

private theorem hb_po {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {h : History} {p : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hi : h[i]? = some x) (hj : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB (wsGemmLaunch cfg r) h p i j :=
  .single ⟨x, y, hi, hj, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

private theorem hb_init_deliv {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {h : History} {p : Addr} {st d : Nat} {prog a : Agent} {em : Emission} {tr : Transfer}
    (hlt : st < d) (hst : h[st]? = some (.issued prog em))
    (hd : h[d]? = some (.delivered a tr st))
    (ha : em.actor = a) (hev : em.event = .initiate tr) :
    HB (wsGemmLaunch cfg r) h p st d :=
  .single ⟨.issued prog em, .delivered a tr st, hst, hd, hlt,
    Or.inr (Or.inr (Or.inl ⟨a, tr, by simp [Occurrence.event?, ha, hev], rfl⟩))⟩

private theorem safe_or_inr {P Q : Prop} (h : Q) : P ∨ Q := Or.inr h

private theorem mem_tmaA_complete_accesses {cfg : GemmConfig} {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    {ko : Nat} {k : AccessKind} {p : Addr} {m : Mode}
    (h : (k, p, m) ∈ (Event.complete (cfg.tmaATransfer by_ bx ko)).accesses) :
    (k = .store ∧ p ∈ (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs ∧ m = .plain) ∨
    (k = .load ∧ p ∈ (cfg.aTileRegion by_ ko).addrs ∧ m = .plain) ∨
    (k = .update ∧ p = cfg.fullBar by_ bx (cfg.slot ko) ∧ m = .atomic .cta .release) := by
  simp only [Event.accesses, GemmConfig.tmaATransfer, Bump.accesses, SignalOp.kind,
    Option.map_some, Option.getD_some, ite_true, List.mem_append, List.mem_map,
    List.mem_singleton, Prod.mk.injEq] at h
  rcases h with (⟨q, hq, rfl, rfl, rfl⟩ | ⟨q, hq, rfl, rfl, rfl⟩) | ⟨rfl, rfl, rfl⟩
  · exact Or.inl ⟨rfl, hq, rfl⟩
  · exact Or.inr (Or.inl ⟨rfl, hq, rfl⟩)
  · exact Or.inr (Or.inr ⟨rfl, rfl, rfl⟩)

private theorem mem_tmaB_complete_accesses {cfg : GemmConfig} {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    {ko : Nat} {k : AccessKind} {p : Addr} {m : Mode}
    (h : (k, p, m) ∈ (Event.complete (cfg.tmaBTransfer by_ bx ko)).accesses) :
    (k = .store ∧ p ∈ (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs ∧ m = .plain) ∨
    (k = .load ∧ p ∈ (cfg.bTileRegion bx ko).addrs ∧ m = .plain) ∨
    (k = .update ∧ p = cfg.fullBar by_ bx (cfg.slot ko) ∧ m = .atomic .cta .release) := by
  simp only [Event.accesses, GemmConfig.tmaBTransfer, Bump.accesses, SignalOp.kind,
    Option.map_some, Option.getD_some, ite_true, List.mem_append, List.mem_map,
    List.mem_singleton, Prod.mk.injEq] at h
  rcases h with (⟨q, hq, rfl, rfl, rfl⟩ | ⟨q, hq, rfl, rfl, rfl⟩) | ⟨rfl, rfl, rfl⟩
  · exact Or.inl ⟨rfl, hq, rfl⟩
  · exact Or.inr (Or.inl ⟨rfl, hq, rfl⟩)
  · exact Or.inr (Or.inr ⟨rfl, rfl, rfl⟩)

private theorem occShape_extendsRelease_barrier {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {x : Occurrence}
    (hx : WsOccShape cfg r x) {q : Addr} {c : Cta} (hq : q.space = .barrier c) :
    x.extendsRelease (.word q) := by
  intro k m hacc hwr
  rcases hx with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨by', bx', rfl⟩ | ⟨by', bx', rfl⟩ |
      ⟨by', bx', rfl⟩ | ⟨by', bx', sl', rfl⟩ | ⟨by', bx', ko', _, rfl | rfl | rfl | rfl⟩ |
      ⟨by', bx', ko', _, rfl | rfl⟩ | ⟨by', bx', ko', st', _, rfl | rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
    have hsp := space_of_mem_addrs (mem_cells.1 (cfg.clearContract_writes_subset (cfg.consActor by' bx') by' bx' wsDummyState hacc))
    simp [GemmConfig.cLocalRegion, hq] at hsp
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
    rcases hacc with h | h
    · have hsp := space_of_mem_addrs (mem_cells.1 h); simp [GemmConfig.cLocalRegion, hq] at hsp
    · have hsp := space_of_mem_addrs (mem_cells.1 h); simp [GemmConfig.cTileRegion, hq] at hsp
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
    have hsp := space_of_mem_addrs (mem_cells.1 (copyContract_writes_subset .triv (cfg.consActor by' bx')
      (cfg.cLocalRegion by' bx') (cfg.cTileRegion by' bx') wsDummyState hacc))
    simp [GemmConfig.cTileRegion, hq] at hsp
  · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hacc hwr
    dsimp only [GemmConfig.tileGemmContract] at hacc
    have hsp := space_of_mem_addrs (mem_cells.1 (gemmContract_writes_subset supportConservative
      (cfg.consActor by' bx') (cfg.aSharedRegion by' bx' sl') (cfg.bSharedRegion by' bx' sl')
      (cfg.cLocalRegion by' bx') [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN]
      Bool.false Bool.false Bool.false wsDummyState hacc))
    simp [GemmConfig.cLocalRegion, hq] at hsp
  · simp [Occurrence.access, GemmConfig.prodEmptyWaitEmission_event, GemmConfig.prodEmptyWaitEvent,
      Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hwr
  · simp [Occurrence.access, GemmConfig.prodTmaAEmission_event, Event.accesses, GemmConfig.tmaATransfer] at hacc
  · simp [Occurrence.access, GemmConfig.prodTmaBEmission_event, Event.accesses, GemmConfig.tmaBTransfer] at hacc
  · simp [Occurrence.access, GemmConfig.prodFullArriveEmission_event, GemmConfig.prodFullArriveEvent,
      Event.accesses, Bump.accesses, SignalOp.kind] at hacc
    obtain ⟨rfl, _, rfl⟩ := hacc; exact ⟨rfl, .cta, .release, rfl⟩
  · simp [Occurrence.access, GemmConfig.consFullWaitEmission_event, GemmConfig.consFullWaitEvent,
      Event.accesses] at hacc
    obtain ⟨rfl, _, _⟩ := hacc; simp [AccessKind.writes] at hwr
  · simp [Occurrence.access, GemmConfig.consEmptyArriveEmission_event, GemmConfig.consEmptyArriveEvent,
      Event.accesses, Bump.accesses, SignalOp.kind] at hacc
    obtain ⟨rfl, _, rfl⟩ := hacc; exact ⟨rfl, .cta, .release, rfl⟩
  · rcases mem_tmaA_complete_accesses hacc with ⟨rfl, hmem, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, rfl⟩
    · have hsp := space_of_mem_addrs hmem; simp [GemmConfig.aSharedRegion, hq] at hsp
    · simp [AccessKind.writes] at hwr
    · exact ⟨rfl, .cta, .release, rfl⟩
  · rcases mem_tmaB_complete_accesses hacc with ⟨rfl, hmem, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, rfl⟩
    · have hsp := space_of_mem_addrs hmem; simp [GemmConfig.bSharedRegion, hq] at hsp
    · simp [AccessKind.writes] at hwr
    · exact ⟨rfl, .cta, .release, rfl⟩

private theorem occShape_extendsRelease_fullBar {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {x : Occurrence}
    (hx : WsOccShape cfg r x) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) :
    x.extendsRelease (.word (cfg.fullBar by_ bx sl)) :=
  occShape_extendsRelease_barrier hx rfl

private theorem occShape_extendsRelease_emptyBar {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {x : Occurrence}
    (hx : WsOccShape cfg r x) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) (sl : Fin cfg.stages) :
    x.extendsRelease (.word (cfg.emptyBar by_ bx sl)) :=
  occShape_extendsRelease_barrier hx rfl

private theorem hb_delivA_to_consWait {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {A B : Nat → Nat → ℝ} {init : DistState}
    {s : Config WsPC} (inv : WsInv cfg r A B init s) {p : Addr}
    {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {d w ko_p ko_c st : Nat}
    (hlt : d < w) (hsl : cfg.slot ko_p = cfg.slot ko_c)
    (hd : s.history[d]? = some (.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko_p) st))
    (hw : s.history[w]? = some (.issued (cfg.consActor by_ bx) (cfg.consFullWaitEmission r by_ bx ko_c))) :
    HB (wsGemmLaunch cfg r) s.history p d w := by
  have hrel : (Event.complete (cfg.tmaATransfer by_ bx ko_p)).releaseOf? =
      some (.word (cfg.fullBar by_ bx (cfg.slot ko_c)), .atomic .cta .release) := by
    simp [Event.releaseOf?, GemmConfig.tmaATransfer, hsl]
  have hacq : (cfg.consFullWaitEmission r by_ bx ko_c).event.acquireOf? =
      some (.word (cfg.fullBar by_ bx (cfg.slot ko_c)), .atomic .cta .acquire) := by
    simp [GemmConfig.consFullWaitEmission_event, GemmConfig.consFullWaitEvent, Event.acquireOf?]
  have hedge : SyncEdge (wsGemmLaunch cfg r).reach p
      (cfg.prodActor by_ bx, Event.complete (cfg.tmaATransfer by_ bx ko_p))
      (cfg.consWaitThread by_ bx, (cfg.consFullWaitEmission r by_ bx ko_c).event) :=
    ⟨.word (cfg.fullBar by_ bx (cfg.slot ko_c)), .atomic .cta .release, .atomic .cta .acquire,
      hrel, hacq, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
        GemmConfig.prodActor, GemmConfig.consWaitThread, Agent.cta?]⟩
  exact SyncEdge.hb_of_readsFrom hedge
    (by rw [hd]; rfl)
    (by rw [hw]; simp [Occurrence.event?, GemmConfig.consFullWaitEmission])
    hrel
    ⟨hlt, fun k x _ _ hkx => occShape_extendsRelease_fullBar
      (inv.histShape x (List.mem_of_getElem? hkx)) by_ bx (cfg.slot ko_c),
      by simp [Counter.IsBarrier]⟩

private theorem hb_delivB_to_consWait {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {A B : Nat → Nat → ℝ} {init : DistState}
    {s : Config WsPC} (inv : WsInv cfg r A B init s) {p : Addr}
    {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {d w ko_p ko_c st : Nat}
    (hlt : d < w) (hsl : cfg.slot ko_p = cfg.slot ko_c)
    (hd : s.history[d]? = some (.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko_p) st))
    (hw : s.history[w]? = some (.issued (cfg.consActor by_ bx) (cfg.consFullWaitEmission r by_ bx ko_c))) :
    HB (wsGemmLaunch cfg r) s.history p d w := by
  have hrel : (Event.complete (cfg.tmaBTransfer by_ bx ko_p)).releaseOf? =
      some (.word (cfg.fullBar by_ bx (cfg.slot ko_c)), .atomic .cta .release) := by
    simp [Event.releaseOf?, GemmConfig.tmaBTransfer, hsl]
  have hacq : (cfg.consFullWaitEmission r by_ bx ko_c).event.acquireOf? =
      some (.word (cfg.fullBar by_ bx (cfg.slot ko_c)), .atomic .cta .acquire) := by
    simp [GemmConfig.consFullWaitEmission_event, GemmConfig.consFullWaitEvent, Event.acquireOf?]
  have hedge : SyncEdge (wsGemmLaunch cfg r).reach p
      (cfg.prodActor by_ bx, Event.complete (cfg.tmaBTransfer by_ bx ko_p))
      (cfg.consWaitThread by_ bx, (cfg.consFullWaitEmission r by_ bx ko_c).event) :=
    ⟨.word (cfg.fullBar by_ bx (cfg.slot ko_c)), .atomic .cta .release, .atomic .cta .acquire,
      hrel, hacq, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
        GemmConfig.prodActor, GemmConfig.consWaitThread, Agent.cta?]⟩
  exact SyncEdge.hb_of_readsFrom hedge
    (by rw [hd]; rfl)
    (by rw [hw]; simp [Occurrence.event?, GemmConfig.consFullWaitEmission])
    hrel
    ⟨hlt, fun k x _ _ hkx => occShape_extendsRelease_fullBar
      (inv.histShape x (List.mem_of_getElem? hkx)) by_ bx (cfg.slot ko_c),
      by simp [Counter.IsBarrier]⟩

private theorem hb_consArr_to_prodWait {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {A B : Nat → Nat → ℝ} {init : DistState}
    {s : Config WsPC} (inv : WsInv cfg r A B init s) {p : Addr}
    {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {idx pw ko_p : Nat} {x : Occurrence}
    (hlt : idx < pw)
    (hx : s.history[idx]? = some x) (his : isConsArr cfg r by_ bx (cfg.slot ko_p) x = Bool.true)
    (hpw : s.history[pw]? = some (.issued (cfg.prodActor by_ bx) (cfg.prodEmptyWaitEmission r by_ bx ko_p))) :
    HB (wsGemmLaunch cfg r) s.history p idx pw := by
  cases x with
  | segment _ _ _ => simp [isConsArr] at his
  | delivered _ _ _ => simp [isConsArr] at his
  | issued prog em =>
    simp only [isConsArr, decide_eq_true_eq] at his
    obtain ⟨_, hact, hev⟩ := his
    have hrel : em.event.releaseOf? =
        some (.word (cfg.emptyBar by_ bx (cfg.slot ko_p)), .atomic .cta .release) := by
      rw [hev]; rfl
    have hacq : (cfg.prodEmptyWaitEmission r by_ bx ko_p).event.acquireOf? =
        some (.word (cfg.emptyBar by_ bx (cfg.slot ko_p)), .atomic .cta .acquire) := by
      simp [GemmConfig.prodEmptyWaitEmission_event, GemmConfig.prodEmptyWaitEvent, Event.acquireOf?]
    have hedge : SyncEdge (wsGemmLaunch cfg r).reach p
        (cfg.consWaitThread by_ bx, em.event)
        (cfg.prodWaitThread by_ bx, (cfg.prodEmptyWaitEmission r by_ bx ko_p).event) :=
      ⟨.word (cfg.emptyBar by_ bx (cfg.slot ko_p)), .atomic .cta .release, .atomic .cta .acquire,
        hrel, hacq, by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers,
          GemmConfig.prodWaitThread, GemmConfig.consWaitThread, Agent.cta?]⟩
    exact SyncEdge.hb_of_readsFrom hedge
      (by rw [hx]; simp [Occurrence.event?, hact])
      (by rw [hpw]; simp [Occurrence.event?, GemmConfig.prodEmptyWaitEmission])
      hrel
      ⟨hlt, fun k y _ _ hky => occShape_extendsRelease_emptyBar
        (inv.histShape y (List.mem_of_getElem? hky)) by_ bx (cfg.slot ko_p),
        by simp [Counter.IsBarrier]⟩

private theorem isConsArr_program {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {sl : Fin cfg.stages} {x : Occurrence}
    (his : isConsArr cfg r by_ bx sl x = Bool.true) :
    x.program? = some (cfg.consActor by_ bx) := by
  cases x with
  | segment _ _ _ => simp [isConsArr] at his
  | delivered _ _ _ => simp [isConsArr] at his
  | issued prog em =>
    simp only [isConsArr, decide_eq_true_eq] at his
    exact congrArg some his.1

/-- Core HB: two TMA A deliveries on the same `(by_, bx, sl)`. -/
private theorem hb_delivA_delivA {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC} (inv : WsInv cfg r A B init s)
    {p : Addr} {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {i j ko₁ ko₂ st₁ st₂ : Nat}
    {sl : Fin cfg.stages} (hlt : i < j) (hs1 : cfg.slot ko₁ = sl) (hs2 : cfg.slot ko₂ = sl)
    (hi : s.history[i]? = some (.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko₁) st₁))
    (hj : s.history[j]? = some (.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko₂) st₂)) :
    HB (wsGemmLaunch cfg r) s.history p i j := by
  have hne : ko₁ / cfg.stages ≠ ko₂ / cfg.stages := by
    intro heq
    have hko : ko₁ = ko₂ := by
      have h1 := slot_mul_eq (cfg := cfg) ko₁
      have h2 := slot_mul_eq (cfg := cfg) ko₂
      rw [hs1, heq, ← hs2] at h1; omega
    subst hko; have := inv.delivAUnique i j by_ bx ko₁ st₁ st₂ hi hj; omega
  by_cases hlt_e : ko₁ / cfg.stages < ko₂ / cfg.stages
  · obtain ⟨hstj, _, hst2⟩ := inv.delivAValid j by_ bx ko₂ st₂ hj
    obtain ⟨pw2, hpws2, hpw2⟩ := inv.initAfterProdWait st₂ by_ bx ko₂ (Or.inl hst2)
    have hge := inv.prodWaitConsArrCount pw2 by_ bx ko₂ hpw2
    rw [hs2] at hge
    obtain ⟨idx, hidx_lt, x, hidx, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg r by_ bx sl) pw2 (ko₁ / cfg.stages) (by omega)
    obtain ⟨w, hwi, hw⟩ := inv.consArrAfterConsWait idx by_ bx sl x hidx his
    rw [hcnt] at hw
    have hko1_eq : sl.val + ko₁ / cfg.stages * cfg.stages = ko₁ := by rw [← hs1, slot_mul_eq]
    rw [hko1_eq] at hw
    obtain ⟨⟨dA, sA, hdAw, hdA⟩, _⟩ := inv.consWaitAfterDeliv w by_ bx ko₁ hw (ko₁ / cfg.stages) (Nat.le_refl _)
    rw [slot_mul_eq] at hdA
    have hdi : dA = i := inv.delivAUnique dA i by_ bx ko₁ sA st₁ hdA hi
    subst hdi
    have h1 := hb_delivA_to_consWait inv (p := p) hdAw rfl hi hw
    have h2 := hb_po (cfg := cfg) (r := r) (p := p) hwi hw hidx rfl (isConsArr_program his)
    have h3 := hb_consArr_to_prodWait inv (p := p) hidx_lt hidx (by rw [hs2]; exact his) hpw2
    have h4 := hb_po (cfg := cfg) (r := r) (p := p) hpws2 hpw2 hst2 rfl rfl
    have h5 := hb_init_deliv (cfg := cfg) (r := r) (p := p) hstj hst2 hj rfl (cfg.prodTmaAEmission_event r by_ bx ko₂)
    exact (((h1.trans h2).trans h3).trans h4).trans h5
  · exfalso
    obtain ⟨hsti, _, hst1⟩ := inv.delivAValid i by_ bx ko₁ st₁ hi
    obtain ⟨pw1, hpws1, hpw1⟩ := inv.initAfterProdWait st₁ by_ bx ko₁ (Or.inl hst1)
    have hge := inv.prodWaitConsArrCount pw1 by_ bx ko₁ hpw1
    rw [hs1] at hge
    obtain ⟨idx, hidx_lt, x, hidx, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg r by_ bx sl) pw1 (ko₂ / cfg.stages) (by omega)
    obtain ⟨w, hwi, hw⟩ := inv.consArrAfterConsWait idx by_ bx sl x hidx his
    rw [hcnt] at hw
    have hko2_eq : sl.val + ko₂ / cfg.stages * cfg.stages = ko₂ := by rw [← hs2, slot_mul_eq]
    rw [hko2_eq] at hw
    obtain ⟨⟨dA, sA, hdAw, hdA⟩, _⟩ := inv.consWaitAfterDeliv w by_ bx ko₂ hw (ko₂ / cfg.stages) (Nat.le_refl _)
    rw [slot_mul_eq] at hdA
    have hdj : dA = j := inv.delivAUnique dA j by_ bx ko₂ sA st₂ hdA hj
    omega

/-- Core HB: two TMA B deliveries on the same `(by_, bx, sl)`. -/
private theorem hb_delivB_delivB {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC} (inv : WsInv cfg r A B init s)
    {p : Addr} {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {i j ko₁ ko₂ st₁ st₂ : Nat}
    {sl : Fin cfg.stages} (hlt : i < j) (hs1 : cfg.slot ko₁ = sl) (hs2 : cfg.slot ko₂ = sl)
    (hi : s.history[i]? = some (.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko₁) st₁))
    (hj : s.history[j]? = some (.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko₂) st₂)) :
    HB (wsGemmLaunch cfg r) s.history p i j := by
  have hne : ko₁ / cfg.stages ≠ ko₂ / cfg.stages := by
    intro heq
    have hko : ko₁ = ko₂ := by
      have h1 := slot_mul_eq (cfg := cfg) ko₁
      have h2 := slot_mul_eq (cfg := cfg) ko₂
      rw [hs1, heq, ← hs2] at h1; omega
    subst hko; have := inv.delivBUnique i j by_ bx ko₁ st₁ st₂ hi hj; omega
  by_cases hlt_e : ko₁ / cfg.stages < ko₂ / cfg.stages
  · obtain ⟨hstj, _, hst2⟩ := inv.delivBValid j by_ bx ko₂ st₂ hj
    obtain ⟨pw2, hpws2, hpw2⟩ := inv.initAfterProdWait st₂ by_ bx ko₂ (Or.inr hst2)
    have hge := inv.prodWaitConsArrCount pw2 by_ bx ko₂ hpw2
    rw [hs2] at hge
    obtain ⟨idx, hidx_lt, x, hidx, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg r by_ bx sl) pw2 (ko₁ / cfg.stages) (by omega)
    obtain ⟨w, hwi, hw⟩ := inv.consArrAfterConsWait idx by_ bx sl x hidx his
    rw [hcnt] at hw
    have hko1_eq : sl.val + ko₁ / cfg.stages * cfg.stages = ko₁ := by rw [← hs1, slot_mul_eq]
    rw [hko1_eq] at hw
    obtain ⟨_, ⟨dB, sB, hdBw, hdB⟩⟩ := inv.consWaitAfterDeliv w by_ bx ko₁ hw (ko₁ / cfg.stages) (Nat.le_refl _)
    rw [slot_mul_eq] at hdB
    have hdi : dB = i := inv.delivBUnique dB i by_ bx ko₁ sB st₁ hdB hi
    subst hdi
    have h1 := hb_delivB_to_consWait inv (p := p) hdBw rfl hi hw
    have h2 := hb_po (cfg := cfg) (r := r) (p := p) hwi hw hidx rfl (isConsArr_program his)
    have h3 := hb_consArr_to_prodWait inv (p := p) hidx_lt hidx (by rw [hs2]; exact his) hpw2
    have h4 := hb_po (cfg := cfg) (r := r) (p := p) hpws2 hpw2 hst2 rfl rfl
    have h5 := hb_init_deliv (cfg := cfg) (r := r) (p := p) hstj hst2 hj rfl (cfg.prodTmaBEmission_event r by_ bx ko₂)
    exact (((h1.trans h2).trans h3).trans h4).trans h5
  · exfalso
    obtain ⟨hsti, _, hst1⟩ := inv.delivBValid i by_ bx ko₁ st₁ hi
    obtain ⟨pw1, hpws1, hpw1⟩ := inv.initAfterProdWait st₁ by_ bx ko₁ (Or.inr hst1)
    have hge := inv.prodWaitConsArrCount pw1 by_ bx ko₁ hpw1
    rw [hs1] at hge
    obtain ⟨idx, hidx_lt, x, hidx, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg r by_ bx sl) pw1 (ko₂ / cfg.stages) (by omega)
    obtain ⟨w, hwi, hw⟩ := inv.consArrAfterConsWait idx by_ bx sl x hidx his
    rw [hcnt] at hw
    have hko2_eq : sl.val + ko₂ / cfg.stages * cfg.stages = ko₂ := by rw [← hs2, slot_mul_eq]
    rw [hko2_eq] at hw
    obtain ⟨_, ⟨dB, sB, hdBw, hdB⟩⟩ := inv.consWaitAfterDeliv w by_ bx ko₂ hw (ko₂ / cfg.stages) (Nat.le_refl _)
    rw [slot_mul_eq] at hdB
    have hdj : dB = j := inv.delivBUnique dB j by_ bx ko₂ sB st₂ hdB hj
    omega

/-- Core HB: TMA A delivery at `i` before consumer GEMM at `j` on the same `(by_, bx, sl)`. -/
private theorem hb_delivA_gemm {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC} (inv : WsInv cfg r A B init s)
    {p : Addr} {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {i j ko st : Nat} {sl : Fin cfg.stages}
    (hlt : i < j) (hsl : cfg.slot ko = sl)
    (hi : s.history[i]? = some (.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st))
    (hj : s.history[j]? = some (.segment (cfg.consActor by_ bx)
      ((cfg.aSharedRegion by_ bx sl).cells ∪ (cfg.bSharedRegion by_ bx sl).cells ∪ (cfg.cLocalRegion by_ bx).cells)
      ((cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx sl).writes wsDummyState))) :
    HB (wsGemmLaunch cfg r) s.history p i j := by
  let eg := (s.history.take j).countP (isConsArr cfg r by_ bx sl)
  by_cases hle : ko / cfg.stages ≤ eg
  · obtain ⟨w, hwj, hw⟩ := inv.gemmAfterConsWait j by_ bx sl hj
    have hslot_w : cfg.slot (sl.val + eg * cfg.stages) = sl := (slot_add_epoch sl eg).1
    have hdiv_w : (sl.val + eg * cfg.stages) / cfg.stages = eg := (slot_add_epoch sl eg).2
    obtain ⟨⟨dA, sA, hdAw, hdA⟩, _⟩ := inv.consWaitAfterDeliv w by_ bx (sl.val + eg * cfg.stages) hw
      (ko / cfg.stages) (by omega)
    rw [hslot_w, ← hsl, slot_mul_eq] at hdA
    have hdi : dA = i := inv.delivAUnique dA i by_ bx ko sA st hdA hi
    subst hdi
    have h1 := hb_delivA_to_consWait inv (p := p) hdAw (hsl.trans hslot_w.symm) hi hw
    have h2 := hb_po (cfg := cfg) (r := r) (p := p) hwj hw hj rfl rfl
    exact h1.trans h2
  · exfalso
    obtain ⟨hsti, _, hst1⟩ := inv.delivAValid i by_ bx ko st hi
    obtain ⟨pw1, hpws1, hpw1⟩ := inv.initAfterProdWait st by_ bx ko (Or.inl hst1)
    have hge := inv.prodWaitConsArrCount pw1 by_ bx ko hpw1
    rw [hsl] at hge
    obtain ⟨ca, hcapw, x, hca, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg r by_ bx sl) pw1 eg (by omega)
    have hjca := inv.gemmBeforeConsArr j ca by_ bx sl x hj hca his hcnt.symm
    omega

/-- Core HB: TMA B delivery at `i` before consumer GEMM at `j` on the same `(by_, bx, sl)`. -/
private theorem hb_delivB_gemm {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC} (inv : WsInv cfg r A B init s)
    {p : Addr} {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {i j ko st : Nat} {sl : Fin cfg.stages}
    (hlt : i < j) (hsl : cfg.slot ko = sl)
    (hi : s.history[i]? = some (.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st))
    (hj : s.history[j]? = some (.segment (cfg.consActor by_ bx)
      ((cfg.aSharedRegion by_ bx sl).cells ∪ (cfg.bSharedRegion by_ bx sl).cells ∪ (cfg.cLocalRegion by_ bx).cells)
      ((cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx sl).writes wsDummyState))) :
    HB (wsGemmLaunch cfg r) s.history p i j := by
  let eg := (s.history.take j).countP (isConsArr cfg r by_ bx sl)
  by_cases hle : ko / cfg.stages ≤ eg
  · obtain ⟨w, hwj, hw⟩ := inv.gemmAfterConsWait j by_ bx sl hj
    have hslot_w : cfg.slot (sl.val + eg * cfg.stages) = sl := (slot_add_epoch sl eg).1
    have hdiv_w : (sl.val + eg * cfg.stages) / cfg.stages = eg := (slot_add_epoch sl eg).2
    obtain ⟨_, ⟨dB, sB, hdBw, hdB⟩⟩ := inv.consWaitAfterDeliv w by_ bx (sl.val + eg * cfg.stages) hw
      (ko / cfg.stages) (by omega)
    rw [hslot_w, ← hsl, slot_mul_eq] at hdB
    have hdi : dB = i := inv.delivBUnique dB i by_ bx ko sB st hdB hi
    subst hdi
    have h1 := hb_delivB_to_consWait inv (p := p) hdBw (hsl.trans hslot_w.symm) hi hw
    have h2 := hb_po (cfg := cfg) (r := r) (p := p) hwj hw hj rfl rfl
    exact h1.trans h2
  · exfalso
    obtain ⟨hsti, _, hst1⟩ := inv.delivBValid i by_ bx ko st hi
    obtain ⟨pw1, hpws1, hpw1⟩ := inv.initAfterProdWait st by_ bx ko (Or.inr hst1)
    have hge := inv.prodWaitConsArrCount pw1 by_ bx ko hpw1
    rw [hsl] at hge
    obtain ⟨ca, hcapw, x, hca, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg r by_ bx sl) pw1 eg (by omega)
    have hjca := inv.gemmBeforeConsArr j ca by_ bx sl x hj hca his hcnt.symm
    omega

/-- Core HB: consumer GEMM at `i` before TMA A delivery at `j` on the same `(by_, bx, sl)`. -/
private theorem hb_gemm_delivA {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC} (inv : WsInv cfg r A B init s)
    {p : Addr} {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {i j ko st : Nat} {sl : Fin cfg.stages}
    (hlt : i < j) (hsl : cfg.slot ko = sl)
    (hi : s.history[i]? = some (.segment (cfg.consActor by_ bx)
      ((cfg.aSharedRegion by_ bx sl).cells ∪ (cfg.bSharedRegion by_ bx sl).cells ∪ (cfg.cLocalRegion by_ bx).cells)
      ((cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx sl).writes wsDummyState)))
    (hj : s.history[j]? = some (.delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st)) :
    HB (wsGemmLaunch cfg r) s.history p i j := by
  let eg := (s.history.take i).countP (isConsArr cfg r by_ bx sl)
  by_cases hlt_e : eg < ko / cfg.stages
  · obtain ⟨hstj, _, hst2⟩ := inv.delivAValid j by_ bx ko st hj
    obtain ⟨pw2, hpws2, hpw2⟩ := inv.initAfterProdWait st by_ bx ko (Or.inl hst2)
    have hge := inv.prodWaitConsArrCount pw2 by_ bx ko hpw2
    rw [hsl] at hge
    obtain ⟨ca, hcapw, x, hca, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg r by_ bx sl) pw2 eg (by omega)
    have hica := inv.gemmBeforeConsArr i ca by_ bx sl x hi hca his hcnt.symm
    have h1 := hb_po (cfg := cfg) (r := r) (p := p) hica hi hca rfl (isConsArr_program his)
    have h2 := hb_consArr_to_prodWait inv (p := p) hcapw hca (by rw [hsl]; exact his) hpw2
    have h3 := hb_po (cfg := cfg) (r := r) (p := p) hpws2 hpw2 hst2 rfl rfl
    have h4 := hb_init_deliv (cfg := cfg) (r := r) (p := p) hstj hst2 hj rfl (cfg.prodTmaAEmission_event r by_ bx ko)
    exact ((h1.trans h2).trans h3).trans h4
  · exfalso
    obtain ⟨w, hwi, hw⟩ := inv.gemmAfterConsWait i by_ bx sl hi
    have hslot_w : cfg.slot (sl.val + eg * cfg.stages) = sl := (slot_add_epoch sl eg).1
    have hdiv_w : (sl.val + eg * cfg.stages) / cfg.stages = eg := (slot_add_epoch sl eg).2
    obtain ⟨⟨dA, sA, hdAw, hdA⟩, _⟩ := inv.consWaitAfterDeliv w by_ bx (sl.val + eg * cfg.stages) hw
      (ko / cfg.stages) (by omega)
    rw [hslot_w, ← hsl, slot_mul_eq] at hdA
    have hdj : dA = j := inv.delivAUnique dA j by_ bx ko sA st hdA hj
    omega

/-- Core HB: consumer GEMM at `i` before TMA B delivery at `j` on the same `(by_, bx, sl)`. -/
private theorem hb_gemm_delivB {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC} (inv : WsInv cfg r A B init s)
    {p : Addr} {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {i j ko st : Nat} {sl : Fin cfg.stages}
    (hlt : i < j) (hsl : cfg.slot ko = sl)
    (hi : s.history[i]? = some (.segment (cfg.consActor by_ bx)
      ((cfg.aSharedRegion by_ bx sl).cells ∪ (cfg.bSharedRegion by_ bx sl).cells ∪ (cfg.cLocalRegion by_ bx).cells)
      ((cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx sl).writes wsDummyState)))
    (hj : s.history[j]? = some (.delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st)) :
    HB (wsGemmLaunch cfg r) s.history p i j := by
  let eg := (s.history.take i).countP (isConsArr cfg r by_ bx sl)
  by_cases hlt_e : eg < ko / cfg.stages
  · obtain ⟨hstj, _, hst2⟩ := inv.delivBValid j by_ bx ko st hj
    obtain ⟨pw2, hpws2, hpw2⟩ := inv.initAfterProdWait st by_ bx ko (Or.inr hst2)
    have hge := inv.prodWaitConsArrCount pw2 by_ bx ko hpw2
    rw [hsl] at hge
    obtain ⟨ca, hcapw, x, hca, his, hcnt⟩ := exists_index_of_lt_countP_take s.history
      (isConsArr cfg r by_ bx sl) pw2 eg (by omega)
    have hica := inv.gemmBeforeConsArr i ca by_ bx sl x hi hca his hcnt.symm
    have h1 := hb_po (cfg := cfg) (r := r) (p := p) hica hi hca rfl (isConsArr_program his)
    have h2 := hb_consArr_to_prodWait inv (p := p) hcapw hca (by rw [hsl]; exact his) hpw2
    have h3 := hb_po (cfg := cfg) (r := r) (p := p) hpws2 hpw2 hst2 rfl rfl
    have h4 := hb_init_deliv (cfg := cfg) (r := r) (p := p) hstj hst2 hj rfl (cfg.prodTmaBEmission_event r by_ bx ko)
    exact ((h1.trans h2).trans h3).trans h4
  · exfalso
    obtain ⟨w, hwi, hw⟩ := inv.gemmAfterConsWait i by_ bx sl hi
    have hslot_w : cfg.slot (sl.val + eg * cfg.stages) = sl := (slot_add_epoch sl eg).1
    have hdiv_w : (sl.val + eg * cfg.stages) / cfg.stages = eg := (slot_add_epoch sl eg).2
    obtain ⟨_, ⟨dB, sB, hdBw, hdB⟩⟩ := inv.consWaitAfterDeliv w by_ bx (sl.val + eg * cfg.stages) hw
      (ko / cfg.stages) (by omega)
    rw [hslot_w, ← hsl, slot_mul_eq] at hdB
    have hdj : dB = j := inv.delivBUnique dB j by_ bx ko sB st hdB hj
    omega

/-! ## 2. Classification of Memory Accesses & Data-Race Freedom (`DRF`) -/

/-- Classify every memory access of an occurrence satisfying `WsOccShape`. -/
private theorem wsOccShape_access_cases {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {x : Occurrence}
    {p : Addr} {k : AccessKind} {m : Mode}
    (hx : WsOccShape cfg r x) (hacc : x.access p k m) :
    (∃ by_ bx ko st, x = .delivered (cfg.prodActor by_ bx) (cfg.tmaATransfer by_ bx ko) st ∧
      p ∈ (cfg.aSharedRegion by_ bx (cfg.slot ko)).addrs ∧ k = .store ∧ m = .plain) ∨
    (∃ by_ bx ko st, x = .delivered (cfg.prodActor by_ bx) (cfg.tmaBTransfer by_ bx ko) st ∧
      p ∈ (cfg.bSharedRegion by_ bx (cfg.slot ko)).addrs ∧ k = .store ∧ m = .plain) ∨
    (∃ by_ bx sl, x = .segment (cfg.consActor by_ bx)
      ((cfg.aSharedRegion by_ bx sl).cells ∪ (cfg.bSharedRegion by_ bx sl).cells ∪ (cfg.cLocalRegion by_ bx).cells)
      ((cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx sl).writes wsDummyState) ∧
      ((p ∈ (cfg.aSharedRegion by_ bx sl).addrs ∧ k = .load ∧ m = .plain) ∨
       (p ∈ (cfg.bSharedRegion by_ bx sl).addrs ∧ k = .load ∧ m = .plain) ∨
       (p ∈ (cfg.cLocalRegion by_ bx).addrs ∧ m = .plain))) ∨
    (∃ by_ bx, x.program? = some (cfg.consActor by_ bx) ∧
      (p ∈ (cfg.cLocalRegion by_ bx).addrs ∨ p ∈ (cfg.cTileRegion by_ bx).addrs)) ∨
    (k = .load ∧ m = .plain ∧
      ((∃ by_ ko, p ∈ (cfg.aTileRegion by_ ko).addrs) ∨ (∃ bx ko, p ∈ (cfg.bTileRegion bx ko).addrs))) ∨
    (∃ by_ bx sl o, x.owner.cta? = some (cfg.cta by_ bx) ∧ m = .atomic .cta o ∧
      (p = cfg.fullBar by_ bx sl ∨ p = cfg.emptyBar by_ bx sl)) := by
  rcases hx with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩ |
      ⟨by_, bx, rfl⟩ | ⟨by_, bx, sl, rfl⟩ | ⟨by_, bx, ko, _, rfl | rfl | rfl | rfl⟩ |
      ⟨by_, bx, ko, _, rfl | rfl⟩ | ⟨by_, bx, ko, st, _, rfl | rfl⟩
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    exact safe_or_inr (safe_or_inr (safe_or_inr (Or.inl ⟨by_, bx, rfl,
      Or.inl (mem_cells.1 (cfg.clearContract_writes_subset (cfg.consActor by_ bx) by_ bx wsDummyState hacc))⟩)))
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · exact safe_or_inr (safe_or_inr (safe_or_inr (Or.inl ⟨by_, bx, rfl, Or.inl (mem_cells.1 hacc)⟩)))
    · rcases hacc with h | h
      · exact safe_or_inr (safe_or_inr (safe_or_inr (Or.inl ⟨by_, bx, rfl, Or.inl (mem_cells.1 h)⟩)))
      · exact safe_or_inr (safe_or_inr (safe_or_inr (Or.inl ⟨by_, bx, rfl, Or.inr (mem_cells.1 h)⟩)))
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · exact safe_or_inr (safe_or_inr (safe_or_inr (Or.inl ⟨by_, bx, rfl, Or.inl (mem_cells.1 hacc)⟩)))
    · exact safe_or_inr (safe_or_inr (safe_or_inr (Or.inl ⟨by_, bx, rfl,
        Or.inr (mem_cells.1 (copyContract_writes_subset .triv (cfg.consActor by_ bx)
          (cfg.cLocalRegion by_ bx) (cfg.cTileRegion by_ bx) wsDummyState hacc))⟩)))
  · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · rcases hacc with (h | h) | h
      · exact Or.inr (Or.inr (Or.inl ⟨by_, bx, sl, rfl, Or.inl ⟨mem_cells.1 h, rfl, rfl⟩⟩))
      · exact Or.inr (Or.inr (Or.inl ⟨by_, bx, sl, rfl, Or.inr (Or.inl ⟨mem_cells.1 h, rfl, rfl⟩)⟩))
      · exact Or.inr (Or.inr (Or.inl ⟨by_, bx, sl, rfl, Or.inr (Or.inr ⟨mem_cells.1 h, rfl⟩)⟩))
    · dsimp only [GemmConfig.tileGemmContract] at hacc
      exact Or.inr (Or.inr (Or.inl ⟨by_, bx, sl, rfl,
        Or.inr (Or.inr ⟨mem_cells.1 (gemmContract_writes_subset supportConservative
          (cfg.consActor by_ bx) (cfg.aSharedRegion by_ bx sl) (cfg.bSharedRegion by_ bx sl)
          (cfg.cLocalRegion by_ bx) [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN]
          Bool.false Bool.false Bool.false wsDummyState hacc), rfl⟩)⟩))
  · simp [Occurrence.access, GemmConfig.prodEmptyWaitEmission_event, GemmConfig.prodEmptyWaitEvent,
      Event.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr
      ⟨by_, bx, cfg.slot ko, .acquire, rfl, rfl, Or.inr rfl⟩))))
  · simp [Occurrence.access, GemmConfig.prodTmaAEmission_event, Event.accesses, GemmConfig.tmaATransfer] at hacc
  · simp [Occurrence.access, GemmConfig.prodTmaBEmission_event, Event.accesses, GemmConfig.tmaBTransfer] at hacc
  · simp [Occurrence.access, GemmConfig.prodFullArriveEmission_event, GemmConfig.prodFullArriveEvent,
      Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr
      ⟨by_, bx, cfg.slot ko, .release, rfl, rfl, Or.inl rfl⟩))))
  · simp [Occurrence.access, GemmConfig.consFullWaitEmission_event, GemmConfig.consFullWaitEvent,
      Event.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr
      ⟨by_, bx, cfg.slot ko, .acquire, rfl, rfl, Or.inl rfl⟩))))
  · simp [Occurrence.access, GemmConfig.consEmptyArriveEmission_event, GemmConfig.consEmptyArriveEvent,
      Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr
      ⟨by_, bx, cfg.slot ko, .release, rfl, rfl, Or.inr rfl⟩))))
  · rcases mem_tmaA_complete_accesses hacc with ⟨rfl, hp, rfl⟩ | ⟨rfl, hp, rfl⟩ | ⟨_, rfl, rfl⟩
    · exact Or.inl ⟨by_, bx, ko, st, rfl, hp, rfl, rfl⟩
    · exact safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr (Or.inl ⟨rfl, rfl, Or.inl ⟨by_, ko, hp⟩⟩))))
    · exact safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr
        ⟨by_, bx, cfg.slot ko, .release, rfl, rfl, Or.inl rfl⟩))))
  · rcases mem_tmaB_complete_accesses hacc with ⟨rfl, hp, rfl⟩ | ⟨rfl, hp, rfl⟩ | ⟨_, rfl, rfl⟩
    · exact Or.inr (Or.inl ⟨by_, bx, ko, st, rfl, hp, rfl, rfl⟩)
    · exact safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr (Or.inl ⟨rfl, rfl, Or.inr ⟨bx, ko, hp⟩⟩))))
    · exact safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr (safe_or_inr
        ⟨by_, bx, cfg.slot ko, .release, rfl, rfl, Or.inl rfl⟩))))

-- Helper: address space disjointness across categories
private theorem aShared_ne_bShared {cfg : GemmConfig} {by₁ by₂ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN}
    {s₁ s₂ : Fin cfg.stages} {p : Addr}
    (h1 : p ∈ (cfg.aSharedRegion by₁ bx₁ s₁).addrs) (h2 : p ∈ (cfg.bSharedRegion by₂ bx₂ s₂).addrs) : False := by
  obtain ⟨_, _, _, _, e1⟩ := cfg.mem_aSharedRegion_addrs.1 h1
  obtain ⟨_, _, _, _, e2⟩ := cfg.mem_bSharedRegion_addrs.1 h2
  rw [e1, cfg.aSharedRegion_addrAt, cfg.bSharedRegion_addrAt] at e2
  exact aShared_reg_ne_bShared_reg (congrArg Addr.region e2)

private theorem cTile_ne_aTile {cfg : GemmConfig} {by₁ by₂ : Fin cfg.numM} {bx₁ : Fin cfg.numN} {ko : Nat}
    {p : Addr} (h1 : p ∈ (cfg.cTileRegion by₁ bx₁).addrs) (h2 : p ∈ (cfg.aTileRegion by₂ ko).addrs) : False := by
  obtain ⟨_, _, _, _, e1⟩ := cfg.mem_cTileRegion_addrs.1 h1
  obtain ⟨_, _, _, _, e2⟩ := cfg.mem_aTileRegion_addrs.1 h2
  rw [e1, cfg.cTileRegion_addrAt, cfg.aTileRegion_addrAt] at e2
  have := congrArg Addr.region e2; simp [GemmConfig.cGlobalAddr, GemmConfig.aGlobalAddr] at this

private theorem cTile_ne_bTile {cfg : GemmConfig} {by₁ : Fin cfg.numM} {bx₁ bx₂ : Fin cfg.numN} {ko : Nat}
    {p : Addr} (h1 : p ∈ (cfg.cTileRegion by₁ bx₁).addrs) (h2 : p ∈ (cfg.bTileRegion bx₂ ko).addrs) : False := by
  obtain ⟨_, _, _, _, e1⟩ := cfg.mem_cTileRegion_addrs.1 h1
  obtain ⟨_, _, _, _, e2⟩ := cfg.mem_bTileRegion_addrs.1 h2
  rw [e1, cfg.cTileRegion_addrAt, cfg.bTileRegion_addrAt] at e2
  have := congrArg Addr.region e2; simp [GemmConfig.cGlobalAddr, GemmConfig.bGlobalAddr] at this

/-- Every configuration satisfying `WsInv` is free of data races. -/
theorem no_dataRace_of_wsInv {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC}
    (inv : WsInv cfg r A B init s) : ¬ DataRace (wsGemmLaunch cfg r) s.history := by
  intro ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, haccX, haccY, hwr, hnotAt, hnotHB⟩
  have cx := wsOccShape_access_cases (inv.histShape x (List.mem_of_getElem? hi)) haccX
  have cy := wsOccShape_access_cases (inv.histShape y (List.mem_of_getElem? hj)) haccY
  -- Space mismatch eliminators
  have spA : ∀ {by_ bx sl}, p ∈ (cfg.aSharedRegion by_ bx sl).addrs → p.space = .shared (cfg.cta by_ bx) :=
    fun h => by simpa [GemmConfig.aSharedRegion] using space_of_mem_addrs h
  have spB : ∀ {by_ bx sl}, p ∈ (cfg.bSharedRegion by_ bx sl).addrs → p.space = .shared (cfg.cta by_ bx) :=
    fun h => by simpa [GemmConfig.bSharedRegion] using space_of_mem_addrs h
  have spCL : ∀ {by_ bx}, p ∈ (cfg.cLocalRegion by_ bx).addrs → p.space = .fragment (cfg.cta by_ bx) :=
    fun h => by simpa [GemmConfig.cLocalRegion] using space_of_mem_addrs h
  have spCT : ∀ {by_ bx}, p ∈ (cfg.cTileRegion by_ bx).addrs → p.space = .global 0 :=
    fun h => by simpa [GemmConfig.cTileRegion] using space_of_mem_addrs h
  have spAT : ∀ {by_ ko}, p ∈ (cfg.aTileRegion by_ ko).addrs → p.space = .global 0 :=
    fun h => by simpa [GemmConfig.aTileRegion] using space_of_mem_addrs h
  have spBT : ∀ {bx ko}, p ∈ (cfg.bTileRegion bx ko).addrs → p.space = .global 0 :=
    fun h => by simpa [GemmConfig.bTileRegion] using space_of_mem_addrs h
  have spBar : ∀ {by_ bx sl}, (p = cfg.fullBar by_ bx sl ∨ p = cfg.emptyBar by_ bx sl) → p.space = .barrier (cfg.cta by_ bx) :=
    fun h => by rcases h with rfl | rfl <;> rfl
  -- Case split on cx and cy
  rcases cx with ⟨by1, bx1, ko1, st1, rfl, hp1, rfl, rfl⟩ |
      ⟨by1, bx1, ko1, st1, rfl, hp1, rfl, rfl⟩ |
      ⟨by1, bx1, sl1, rfl, hseg1⟩ |
      ⟨by1, bx1, hpx1, hp1⟩ |
      ⟨rfl, rfl, hp1⟩ |
      ⟨by1, bx1, sl1, o1, hcta1, rfl, hp1⟩
  · -- x = delivA(by1, bx1, ko1)
    rcases cy with ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, sl2, rfl, hseg2⟩ |
        ⟨by2, bx2, _, hp2⟩ |
        ⟨_, _, hp2⟩ |
        ⟨by2, bx2, sl2, _, _, _, hp2⟩
    · obtain ⟨rfl, rfl, hsl⟩ := cfg.aSharedRegion_disjoint hp1 hp2
      exact hnotHB (hb_delivA_delivA inv hlt rfl hsl.symm hi hj)
    · exact aShared_ne_bShared hp1 hp2
    · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
      · obtain ⟨rfl, rfl, hsl⟩ := cfg.aSharedRegion_disjoint hp1 hp2
        exact hnotHB (hb_delivA_gemm inv hlt hsl hi hj)
      · exact aShared_ne_bShared hp1 hp2
      · have h1 := spA hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
    · rcases hp2 with hp2 | hp2
      · have h1 := spA hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
      · have h1 := spA hp1; have h2 := spCT hp2; rw [h1] at h2; cases h2
    · rcases hp2 with ⟨_, _, hp2⟩ | ⟨_, _, hp2⟩
      · have h1 := spA hp1; have h2 := spAT hp2; rw [h1] at h2; cases h2
      · have h1 := spA hp1; have h2 := spBT hp2; rw [h1] at h2; cases h2
    · have h1 := spA hp1; have h2 := spBar hp2; rw [h1] at h2; cases h2
  · -- x = delivB(by1, bx1, ko1)
    rcases cy with ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, sl2, rfl, hseg2⟩ |
        ⟨by2, bx2, _, hp2⟩ |
        ⟨_, _, hp2⟩ |
        ⟨by2, bx2, sl2, _, _, _, hp2⟩
    · exact aShared_ne_bShared hp2 hp1
    · obtain ⟨rfl, rfl, hsl⟩ := cfg.bSharedRegion_disjoint hp1 hp2
      exact hnotHB (hb_delivB_delivB inv hlt rfl hsl.symm hi hj)
    · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
      · exact aShared_ne_bShared hp2 hp1
      · obtain ⟨rfl, rfl, hsl⟩ := cfg.bSharedRegion_disjoint hp1 hp2
        exact hnotHB (hb_delivB_gemm inv hlt hsl hi hj)
      · have h1 := spB hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
    · rcases hp2 with hp2 | hp2
      · have h1 := spB hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
      · have h1 := spB hp1; have h2 := spCT hp2; rw [h1] at h2; cases h2
    · rcases hp2 with ⟨_, _, hp2⟩ | ⟨_, _, hp2⟩
      · have h1 := spB hp1; have h2 := spAT hp2; rw [h1] at h2; cases h2
      · have h1 := spB hp1; have h2 := spBT hp2; rw [h1] at h2; cases h2
    · have h1 := spB hp1; have h2 := spBar hp2; rw [h1] at h2; cases h2
  · -- x = gemm(by1, bx1, sl1)
    rcases cy with ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, sl2, rfl, hseg2⟩ |
        ⟨by2, bx2, hpy2, hp2⟩ |
        ⟨rfl, rfl, hp2⟩ |
        ⟨by2, bx2, sl2, _, _, _, hp2⟩
    · rcases hseg1 with ⟨hp1, _, _⟩ | ⟨hp1, _, _⟩ | ⟨hp1, _⟩
      · obtain ⟨rfl, rfl, hsl⟩ := cfg.aSharedRegion_disjoint hp2 hp1
        exact hnotHB (hb_gemm_delivA inv hlt hsl hi hj)
      · exact aShared_ne_bShared hp2 hp1
      · have h1 := spCL hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
    · rcases hseg1 with ⟨hp1, _, _⟩ | ⟨hp1, _, _⟩ | ⟨hp1, _⟩
      · exact aShared_ne_bShared hp1 hp2
      · obtain ⟨rfl, rfl, hsl⟩ := cfg.bSharedRegion_disjoint hp2 hp1
        exact hnotHB (hb_gemm_delivB inv hlt hsl hi hj)
      · have h1 := spCL hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
    · rcases hseg1 with ⟨hp1, rfl, _⟩ | ⟨hp1, rfl, _⟩ | ⟨hp1, _⟩
      · rcases hseg2 with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨hp2, _⟩
        · simp [AccessKind.writes] at hwr
        · simp [AccessKind.writes] at hwr
        · have h1 := spA hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
      · rcases hseg2 with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨hp2, _⟩
        · simp [AccessKind.writes] at hwr
        · simp [AccessKind.writes] at hwr
        · have h1 := spB hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
      · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
        · have h1 := spCL hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
        · have h1 := spCL hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
        · obtain ⟨rfl, rfl⟩ := cfg.cLocalRegion_disjoint hp1 hp2
          exact hnotHB (hb_po hlt hi hj rfl rfl)
    · rcases hp2 with hp2 | hp2
      · rcases hseg1 with ⟨hp1, _, _⟩ | ⟨hp1, _, _⟩ | ⟨hp1, _⟩
        · have h1 := spA hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
        · have h1 := spB hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
        · obtain ⟨rfl, rfl⟩ := cfg.cLocalRegion_disjoint hp1 hp2
          exact hnotHB (hb_po hlt hi hj rfl hpy2)
      · rcases hseg1 with ⟨hp1, _, _⟩ | ⟨hp1, _, _⟩ | ⟨hp1, _⟩
        · have h1 := spA hp1; have h2 := spCT hp2; rw [h1] at h2; cases h2
        · have h1 := spB hp1; have h2 := spCT hp2; rw [h1] at h2; cases h2
        · have h1 := spCL hp1; have h2 := spCT hp2; rw [h1] at h2; cases h2
    · rcases hp2 with ⟨_, _, hp2⟩ | ⟨_, _, hp2⟩
      · rcases hseg1 with ⟨hp1, _, _⟩ | ⟨hp1, _, _⟩ | ⟨hp1, _⟩
        · have h1 := spA hp1; have h2 := spAT hp2; rw [h1] at h2; cases h2
        · have h1 := spB hp1; have h2 := spAT hp2; rw [h1] at h2; cases h2
        · have h1 := spCL hp1; have h2 := spAT hp2; rw [h1] at h2; cases h2
      · rcases hseg1 with ⟨hp1, _, _⟩ | ⟨hp1, _, _⟩ | ⟨hp1, _⟩
        · have h1 := spA hp1; have h2 := spBT hp2; rw [h1] at h2; cases h2
        · have h1 := spB hp1; have h2 := spBT hp2; rw [h1] at h2; cases h2
        · have h1 := spCL hp1; have h2 := spBT hp2; rw [h1] at h2; cases h2
    · rcases hseg1 with ⟨hp1, _, _⟩ | ⟨hp1, _, _⟩ | ⟨hp1, _⟩
      · have h1 := spA hp1; have h2 := spBar hp2; rw [h1] at h2; cases h2
      · have h1 := spB hp1; have h2 := spBar hp2; rw [h1] at h2; cases h2
      · have h1 := spCL hp1; have h2 := spBar hp2; rw [h1] at h2; cases h2
  · -- x = consActor segment on cLocal or cTile
    rcases cy with ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, sl2, rfl, hseg2⟩ |
        ⟨by2, bx2, hpy2, hp2⟩ |
        ⟨rfl, rfl, hp2⟩ |
        ⟨by2, bx2, sl2, _, _, _, hp2⟩
    · rcases hp1 with hp1 | hp1
      · have h1 := spCL hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
      · have h1 := spCT hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
    · rcases hp1 with hp1 | hp1
      · have h1 := spCL hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
      · have h1 := spCT hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
    · rcases hp1 with hp1 | hp1
      · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
        · have h1 := spCL hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
        · have h1 := spCL hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
        · obtain ⟨rfl, rfl⟩ := cfg.cLocalRegion_disjoint hp1 hp2
          exact hnotHB (hb_po hlt hi hj hpx1 rfl)
      · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
        · have h1 := spCT hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
        · have h1 := spCT hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
        · have h1 := spCT hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
    · rcases hp1 with hp1 | hp1 <;> rcases hp2 with hp2 | hp2
      · obtain ⟨rfl, rfl⟩ := cfg.cLocalRegion_disjoint hp1 hp2
        exact hnotHB (hb_po hlt hi hj hpx1 hpy2)
      · have h1 := spCL hp1; have h2 := spCT hp2; rw [h1] at h2; cases h2
      · have h1 := spCT hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
      · obtain ⟨rfl, rfl⟩ := cfg.cTileRegion_disjoint hp1 hp2
        exact hnotHB (hb_po hlt hi hj hpx1 hpy2)
    · rcases hp1 with hp1 | hp1 <;> rcases hp2 with ⟨_, _, hp2⟩ | ⟨_, _, hp2⟩
      · have h1 := spCL hp1; have h2 := spAT hp2; rw [h1] at h2; cases h2
      · have h1 := spCL hp1; have h2 := spBT hp2; rw [h1] at h2; cases h2
      · exact cTile_ne_aTile hp1 hp2
      · exact cTile_ne_bTile hp1 hp2
    · rcases hp1 with hp1 | hp1
      · have h1 := spCL hp1; have h2 := spBar hp2; rw [h1] at h2; cases h2
      · have h1 := spCT hp1; have h2 := spBar hp2; rw [h1] at h2; cases h2
  · -- x = read of global A or B
    rcases cy with ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, sl2, rfl, hseg2⟩ |
        ⟨by2, bx2, _, hp2⟩ |
        ⟨rfl, rfl, _⟩ |
        ⟨by2, bx2, sl2, _, _, _, hp2⟩
    · rcases hp1 with ⟨_, _, hp1⟩ | ⟨_, _, hp1⟩
      · have h1 := spAT hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
      · have h1 := spBT hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
    · rcases hp1 with ⟨_, _, hp1⟩ | ⟨_, _, hp1⟩
      · have h1 := spAT hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
      · have h1 := spBT hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
    · rcases hp1 with ⟨_, _, hp1⟩ | ⟨_, _, hp1⟩ <;> rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
      · have h1 := spAT hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
      · have h1 := spAT hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
      · have h1 := spAT hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
      · have h1 := spBT hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
      · have h1 := spBT hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
      · have h1 := spBT hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
    · rcases hp1 with ⟨_, _, hp1⟩ | ⟨_, _, hp1⟩ <;> rcases hp2 with hp2 | hp2
      · have h1 := spAT hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
      · exact cTile_ne_aTile hp2 hp1
      · have h1 := spBT hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
      · exact cTile_ne_bTile hp2 hp1
    · simp [AccessKind.writes] at hwr
    · rcases hp1 with ⟨_, _, hp1⟩ | ⟨_, _, hp1⟩
      · have h1 := spAT hp1; have h2 := spBar hp2; rw [h1] at h2; cases h2
      · have h1 := spBT hp1; have h2 := spBar hp2; rw [h1] at h2; cases h2
  · -- x = CTA-atomic barrier access
    rcases cy with ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, ko2, st2, rfl, hp2, rfl, rfl⟩ |
        ⟨by2, bx2, sl2, rfl, hseg2⟩ |
        ⟨by2, bx2, _, hp2⟩ |
        ⟨_, _, hp2⟩ |
        ⟨by2, bx2, sl2, o2, hcta2, rfl, hp2⟩
    · have h1 := spBar hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
    · have h1 := spBar hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
    · rcases hseg2 with ⟨hp2, _, _⟩ | ⟨hp2, _, _⟩ | ⟨hp2, _⟩
      · have h1 := spBar hp1; have h2 := spA hp2; rw [h1] at h2; cases h2
      · have h1 := spBar hp1; have h2 := spB hp2; rw [h1] at h2; cases h2
      · have h1 := spBar hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
    · rcases hp2 with hp2 | hp2
      · have h1 := spBar hp1; have h2 := spCL hp2; rw [h1] at h2; cases h2
      · have h1 := spBar hp1; have h2 := spCT hp2; rw [h1] at h2; cases h2
    · rcases hp2 with ⟨_, _, hp2⟩ | ⟨_, _, hp2⟩
      · have h1 := spBar hp1; have h2 := spAT hp2; rw [h1] at h2; cases h2
      · have h1 := spBar hp1; have h2 := spBT hp2; rw [h1] at h2; cases h2
    · have hsp1 := spBar hp1; have hsp2 := spBar hp2
      rw [hsp1] at hsp2; injection hsp2 with hcta_eq
      exact hnotAt ⟨by simp [Scope.covers, hcta1, hcta2, hcta_eq],
                    by simp [Scope.covers, hcta1, hcta2, hcta_eq]⟩

/-- **DRF of `wsGemmLaunch` (S4.9, zero `CountingEdge`, zero C3).** -/
theorem wsGemmLaunch_drf {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} (hinit : cfg.ValidGemmInit A B init) :
    DRF (wsGemmLaunch cfg r) init :=
  fun _ _ hrun => no_dataRace_of_wsInv (wsInv_run hinit hrun)

/-! ## 3. General `Transfer.pending` Accounting, No Faults, and `Safe` -/

private def TracePendingEq (m : Machine) : Prop :=
  ∀ tr, m.trace.countP (fun x => decide (x.2 = .initiate tr)) =
    m.trace.countP (fun x => decide (x.2 = .complete tr)) +
    m.pending.countP (fun o => decide (o.transfer = tr))

private theorem tracePending_fireGroup {P : Type} {l : Launch P} {a : Agent}
    {m final : Machine} {xs : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m xs final vs)
    (h : TracePendingEq m) : TracePendingEq final := by
  induction fg with
  | nil => exact h
  | @cons s x mem pend v xs final vs _ _ _ hfire _ ih =>
    apply ih
    intro tr
    have htr : ({ mem := mem, history := s.history ++ [.issued a x], pending := pend } : Machine).trace =
        s.trace ++ [(x.actor, x.event)] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [htr]
    have h0 := h tr
    cases hfire with
    | load _ _ _ | store _ _ _ _ | update _ _ _ _ | fence _ _
    | wait _ _ _ _ _ _ _ _ | bump _ _ _ _ | discardAdd _ _ _ _ _ _ =>
      rw [List.countP_append, List.countP_singleton, List.countP_append, List.countP_singleton]
      simp [h0]
    | initiate act t0 _ =>
      rw [List.countP_append, List.countP_singleton, List.countP_append, List.countP_singleton, List.countP_cons]
      by_cases heq : t0 = tr
      · subst heq; simp; omega
      · simp [heq]; omega

private theorem step_tracePendingEq {P : Type} {l : Launch P} {s t : Config P} {c : Choice}
    (hs : TracePendingEq s.toMachine) (st : step l s c t) :
    TracePendingEq t.toMachine := by
  cases st with
  | @segment a pc seg mem _ _ _ _ _ =>
    intro tr
    have htr : ({ mem := mem,
                  history := s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)],
                  pending := s.pending } : Machine).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    simpa [htr] using hs tr
  | fire _ _ events =>
    exact tracePending_fireGroup events hs
  | @deliver pre post o b old hout _ _ _ _ _ _ =>
    intro tr
    have htr : ∀ m' : DistState,
        (Machine.mk m' (s.history ++ [.delivered o.owner o.transfer o.start]) (pre ++ post)).trace =
        s.trace ++ [(o.owner, .complete o.transfer)] := fun _ => by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    dsimp only [Config.toMachine]
    rw [htr]
    have h0 := hs tr
    rw [hout, List.countP_append, List.countP_cons] at h0
    rw [List.countP_append, List.countP_singleton, List.countP_append, List.countP_singleton,
      List.countP_append]
    by_cases heq : o.transfer = tr
    · subst heq; simp at h0 ⊢; omega
    · simp [heq] at h0 ⊢; omega

private theorem run_tracePendingEq_from {P : Type} {l : Launch P} {s t : Config P} {cs : Schedule}
    (hs : TracePendingEq s.toMachine) (hr : Run l s cs t) :
    TracePendingEq t.toMachine := by
  induction hr with
  | nil => exact hs
  | cons st _ ih => exact ih (step_tracePendingEq hs st)

theorem run_tracePending {P : Type} {l : Launch P} {init : DistState}
    {sched : Schedule} {f : Config P}
    (hrun : Run l (l.initial init) sched f) :
    ∀ tr, Transfer.pending tr f.trace = f.pending.countP (fun o => decide (o.transfer = tr)) := by
  have heq := run_tracePendingEq_from (fun _ => by simp [Launch.initial, Machine.trace]) hrun
  intro tr; have := heq tr; unfold Transfer.pending; omega

private theorem inFlight_imp_exists_pending {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {init : DistState}
    {sched : Schedule} {s : Config WsPC}
    (hrun : Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched s)
    {p : Addr} (hinf : InFlight s.trace p) :
    ∃ o ∈ s.pending, p ∈ o.transfer.dst := by
  obtain ⟨tr, hpos, hdst⟩ := hinf
  rw [run_tracePending hrun tr, List.countP_pos_iff] at hpos
  obtain ⟨o, ho, heq⟩ := hpos
  simp only [decide_eq_true_eq] at heq
  exact ⟨o, ho, heq ▸ hdst⟩

private theorem not_inFlight_of_nonShared {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {A B : Nat → Nat → ℝ} {init : DistState}
    {sched : Schedule} {s : Config WsPC}
    (hrun : Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched s)
    (inv : WsInv cfg r A B init s) {p : Addr}
    (hns : ∀ c, p.space ≠ .shared c) : ¬ InFlight s.trace p := by
  intro hinf
  obtain ⟨o, ho, hdst⟩ := inFlight_imp_exists_pending hrun hinf
  obtain ⟨by_, bx, ko, _, _, _, _, htr⟩ := inv.pendValid o ho
  rcases htr with ⟨h1, _, _⟩ | ⟨h1, _, _⟩
  · rw [h1] at hdst
    have hsp := space_of_mem_addrs hdst
    simp only [GemmConfig.aSharedRegion] at hsp
    exact hns _ hsp
  · rw [h1] at hdst
    have hsp := space_of_mem_addrs hdst
    simp only [GemmConfig.bSharedRegion] at hsp
    exact hns _ hsp

private theorem not_inFlight_aShared {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {A B : Nat → Nat → ℝ} {init : DistState}
    {sched : Schedule} {s : Config WsPC}
    (hrun : Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched s)
    (inv : WsInv cfg r A B init s) {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {sl : Fin cfg.stages}
    (hp0 : s.pending.countP (isPendA cfg by_ bx sl) = 0)
    {p : Addr} (hp : p ∈ (cfg.aSharedRegion by_ bx sl).addrs) : ¬ InFlight s.trace p := by
  intro hinf
  obtain ⟨o, ho, hdst⟩ := inFlight_imp_exists_pending hrun hinf
  obtain ⟨by', bx', ko', _, hown, _, _, htr⟩ := inv.pendValid o ho
  rcases htr with ⟨h1, _, _⟩ | ⟨h1, _, _⟩
  · rw [h1] at hdst
    obtain ⟨rfl, rfl, hsl⟩ := cfg.aSharedRegion_disjoint hp hdst
    have hpos : 0 < s.pending.countP (isPendA cfg by_ bx sl) := by
      rw [List.countP_pos_iff]
      exact ⟨o, ho, by cases o; dsimp at hown h1; subst hown h1; rw [isPendA_tmaA]; simp [hsl]⟩
    omega
  · rw [h1] at hdst; exact aShared_ne_bShared hp hdst

private theorem not_inFlight_bShared {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {A B : Nat → Nat → ℝ} {init : DistState}
    {sched : Schedule} {s : Config WsPC}
    (hrun : Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched s)
    (inv : WsInv cfg r A B init s) {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {sl : Fin cfg.stages}
    (hp0 : s.pending.countP (isPendB cfg by_ bx sl) = 0)
    {p : Addr} (hp : p ∈ (cfg.bSharedRegion by_ bx sl).addrs) : ¬ InFlight s.trace p := by
  intro hinf
  obtain ⟨o, ho, hdst⟩ := inFlight_imp_exists_pending hrun hinf
  obtain ⟨by', bx', ko', _, hown, _, _, htr⟩ := inv.pendValid o ho
  rcases htr with ⟨h1, _, _⟩ | ⟨h1, _, _⟩
  · rw [h1] at hdst; exact aShared_ne_bShared hdst hp
  · rw [h1] at hdst
    obtain ⟨rfl, rfl, hsl⟩ := cfg.bSharedRegion_disjoint hp hdst
    have hpos : 0 < s.pending.countP (isPendB cfg by_ bx sl) := by
      rw [List.countP_pos_iff]
      exact ⟨o, ho, by cases o; dsimp at hown h1; subst hown h1; rw [isPendB_tmaB]; simp [hsl]⟩
    omega

private theorem accessibleAt_ws {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {a : Agent} {c : Cta} (hcta : a.cta? = some c) (hrk : c.rank = 0)
    {p : Addr} (hsp : p.space = .global 0 ∨ p.space = .shared c ∨ p.space = .fragment c ∨ p.space = .barrier c) :
    AccessibleAt (wsGemmLaunch cfg r).symm a p := by
  rcases hsp with h | h | h | h <;> cases a <;> simp_all [Agent.cta?, Agent.rankOf, Agent.within, AccessibleAt, Accessible]

private theorem ws_not_pendingFence {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC}
    (inv : WsInv cfg r A B init s) {x : Emission}
    (hnb : ∀ n o, x.event ≠ .bump ⟨.rendezvous n, .add, 1, .shmem o⟩) :
    ¬ PendingFence s.toMachine x := by
  rintro (⟨old, hold, _, _, _, _, _, hnbi, _, _, _, _, _, _, _, _, _⟩ | ⟨⟨n, o, heq⟩, _⟩)
  · obtain ⟨_, _, _, _, _, _, _, htr⟩ := inv.pendValid old hold
    rcases htr with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ <;> rw [h1] at hnbi <;> simp [GemmConfig.tmaATransfer, GemmConfig.tmaBTransfer] at hnbi
  · exact hnb n o heq

private theorem ws_step_ready_prod {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {s : Config WsPC} {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {pc : WsPC}
    (hpc : s.pc (cfg.prodActor by_ bx) = some (.ready pc)) :
    ∃ next, step (wsGemmLaunch cfg r) s (.agent (cfg.prodActor by_ bx)) next :=
  ⟨_, step.segment (seg := emptySegment (cfg.prodActor by_ bx)) hpc
    (by simp [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram]) rfl
    (fun _ hp => by simp [emptySegment] at hp) rfl⟩

private theorem ws_step_ready_cons {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {sched : Schedule} {s : Config WsPC}
    (hrun : Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched s)
    (inv : WsInv cfg r A B init s) {by_ : Fin cfg.numM} {bx : Fin cfg.numN} {pc : WsPC}
    (hpc : s.pc (cfg.consActor by_ bx) = some (.ready pc)) :
    ∃ next, step (wsGemmLaunch cfg r) s (.agent (cfg.consActor by_ bx)) next := by
  have hcur := inv.cursor.2.2 by_ bx; rw [hpc] at hcur
  cases pc with
  | consWait ko =>
    by_cases hko0 : ko = 0
    · subst hko0
      by_cases hK0 : cfg.numK = 0
      · obtain ⟨mem, hmem⟩ := Option.isSome_iff_exists.1 (clearThenStoreRun_isSome cfg by_ bx s.mem)
        refine ⟨_, step.segment (seg := clearThenStoreSegment cfg (cfg.consActor by_ bx) by_ bx) hpc
          (by simp [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram, hK0]) rfl ?_ hmem⟩
        intro p hp
        simp only [clearThenStoreSegment, clearThenStoreReads, clearThenStoreWrites, Set.mem_union] at hp
        have hsp : p.space = .fragment (cfg.cta by_ bx) ∨ p.space = .global 0 := by
          rcases hp with h | (h | h)
          · left; simpa [GemmConfig.cLocalRegion] using space_of_mem_addrs (mem_cells.1 h)
          · left; simpa [GemmConfig.cLocalRegion] using space_of_mem_addrs (mem_cells.1 h)
          · right; simpa [GemmConfig.cTileRegion] using space_of_mem_addrs (mem_cells.1 h)
        refine ⟨accessibleAt_ws rfl rfl (hsp.elim (fun h => Or.inr (Or.inr (Or.inl h))) Or.inl),
          not_inFlight_of_nonShared hrun inv (fun c hc => by rcases hsp with h | h <;> rw [h] at hc <;> cases hc)⟩
      · obtain ⟨mem, hmem⟩ := Option.isSome_iff_exists.1
          (cfg.clearContract_run_isSome (agent := cfg.consActor by_ bx) rfl s.mem)
        refine ⟨_, step.segment (seg := (cfg.clearContract (cfg.consActor by_ bx) by_ bx).segment) hpc
          (by simp [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram, hK0]) rfl ?_ hmem⟩
        intro p hp
        rcases hp with h | h
        · exact False.elim h
        · have hsp : p.space = .fragment (cfg.cta by_ bx) := by
            simpa [GemmConfig.cLocalRegion] using space_of_mem_addrs (mem_cells.1
              (cfg.clearContract_writes_subset (cfg.consActor by_ bx) by_ bx s.mem h))
          exact ⟨accessibleAt_ws rfl rfl (Or.inr (Or.inr (Or.inl hsp))),
            not_inFlight_of_nonShared hrun inv (fun c hc => by rw [hsp] at hc; cases hc)⟩
    · by_cases hlt : ko < cfg.numK
      · exact ⟨_, step.segment (seg := emptySegment (cfg.consActor by_ bx)) hpc
          (by simp [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram, hko0, hlt]) rfl
          (fun _ hp => by simp [emptySegment] at hp) rfl⟩
      · have hrun_ok : ((cfg.copyOutContract (cfg.consActor by_ bx) by_ bx).run s.mem).isSome := by
          dsimp only [GemmConfig.copyOutContract]
          rw [copyContract_run_isSome]; exact cfg.copyOutContract_admits rfl
        obtain ⟨mem, hmem⟩ := Option.isSome_iff_exists.1 hrun_ok
        refine ⟨_, step.segment (seg := (cfg.copyOutContract (cfg.consActor by_ bx) by_ bx).segment) hpc
          (by simp [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram, hko0, hlt]) rfl ?_ hmem⟩
        intro p hp
        have hsp : p.space = .fragment (cfg.cta by_ bx) ∨ p.space = .global 0 := by
          rcases hp with h | h
          · left; simpa [GemmConfig.cLocalRegion] using space_of_mem_addrs (mem_cells.1 h)
          · right; simpa [GemmConfig.cTileRegion] using space_of_mem_addrs (mem_cells.1
              (copyContract_writes_subset .triv (cfg.consActor by_ bx) (cfg.cLocalRegion by_ bx)
                (cfg.cTileRegion by_ bx) s.mem h))
        exact ⟨accessibleAt_ws rfl rfl (hsp.elim (fun h => Or.inr (Or.inr (Or.inl h))) Or.inl),
          not_inFlight_of_nonShared hrun inv (fun c hc => by rcases hsp with h | h <;> rw [h] at hc <;> cases hc)⟩
  | consGemm ko =>
    have hrun_ok : ((cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx (cfg.slot ko)).run s.mem).isSome := by
      dsimp only [GemmConfig.tileGemmContract]
      rw [gemmContract_run_isSome]
      exact cfg.tileGemmContract_admits (agent := cfg.consActor by_ bx) (by_ := by_) (bx := bx) (s := cfg.slot ko) rfl
    obtain ⟨mem, hmem⟩ := Option.isSome_iff_exists.1 hrun_ok
    have hcW : cWait cfg s by_ bx (cfg.slot ko) = ko / cfg.stages + 1 := by
      unfold cWait; simp [cIter, cPastWait, hpc, uses_slot ko (cfg.slot ko) rfl]
    have hcArr : cArr cfg s by_ bx (cfg.slot ko) = ko / cfg.stages := by
      unfold cArr; simp [cIter, hpc, uses_slot ko (cfg.slot ko) rfl]
    have hdA_ge := inv.cWait_le_delivA by_ bx (cfg.slot ko)
    have hdB_ge := inv.cWait_le_delivB by_ bx (cfg.slot ko)
    have hpW_le := inv.pWait_le_cArr by_ bx (cfg.slot ko)
    have hAI_le := tmaAIssued_le_pWait inv.cursor by_ bx (cfg.slot ko)
    have hBI_le := tmaBIssued_le_tmaAIssued inv.cursor by_ bx (cfg.slot ko)
    have hpA := inv.pendACount by_ bx (cfg.slot ko)
    have hpB := inv.pendBCount by_ bx (cfg.slot ko)
    have hpendA0 : s.pending.countP (isPendA cfg by_ bx (cfg.slot ko)) = 0 := by omega
    have hpendB0 : s.pending.countP (isPendB cfg by_ bx (cfg.slot ko)) = 0 := by omega
    refine ⟨_, step.segment (seg := (cfg.tileGemmContract (cfg.consActor by_ bx) by_ bx (cfg.slot ko)).segment) hpc
      (by simp [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram]) rfl ?_ hmem⟩
    intro p hp
    rcases hp with ((h | h) | h) | h
    · have ha := mem_cells.1 h
      have hsp : p.space = .shared (cfg.cta by_ bx) := by simpa [GemmConfig.aSharedRegion] using space_of_mem_addrs ha
      exact ⟨accessibleAt_ws rfl rfl (Or.inr (Or.inl hsp)), not_inFlight_aShared hrun inv hpendA0 ha⟩
    · have hb := mem_cells.1 h
      have hsp : p.space = .shared (cfg.cta by_ bx) := by simpa [GemmConfig.bSharedRegion] using space_of_mem_addrs hb
      exact ⟨accessibleAt_ws rfl rfl (Or.inr (Or.inl hsp)), not_inFlight_bShared hrun inv hpendB0 hb⟩
    · have hc := mem_cells.1 h
      have hsp : p.space = .fragment (cfg.cta by_ bx) := by simpa [GemmConfig.cLocalRegion] using space_of_mem_addrs hc
      exact ⟨accessibleAt_ws rfl rfl (Or.inr (Or.inr (Or.inl hsp))),
        not_inFlight_of_nonShared hrun inv (fun c hc' => by rw [hsp] at hc'; cases hc')⟩
    · dsimp only [GemmConfig.tileGemmContract, Contract.segment] at h
      have hc := mem_cells.1 (gemmContract_writes_subset supportConservative (cfg.consActor by_ bx)
        (cfg.aSharedRegion by_ bx (cfg.slot ko)) (cfg.bSharedRegion by_ bx (cfg.slot ko))
        (cfg.cLocalRegion by_ bx) [cfg.BM, cfg.BK] [cfg.BK, cfg.BN] [cfg.BM, cfg.BN]
        Bool.false Bool.false Bool.false s.mem h)
      have hsp : p.space = .fragment (cfg.cta by_ bx) := by simpa [GemmConfig.cLocalRegion] using space_of_mem_addrs hc
      exact ⟨accessibleAt_ws rfl rfl (Or.inr (Or.inr (Or.inl hsp))),
        not_inFlight_of_nonShared hrun inv (fun c hc' => by rw [hsp] at hc'; cases hc')⟩
  | _ => exact False.elim hcur

/-- Delivering any pending transfer `o ∈ s.pending` is always enabled. -/
private theorem ws_step_deliver_any {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s : Config WsPC}
    (inv : WsInv cfg r A B init s) {pre post : List Outstanding} {o : Outstanding}
    (hout : s.pending = pre ++ o :: post) :
    ∃ next, step (wsGemmLaunch cfg r) s (.delivery o.start) next := by
  have ho_mem : o ∈ s.pending := by rw [hout]; exact List.mem_append_right _ List.mem_cons_self
  obtain ⟨by_, bx, ko, _, hown, _, _, htr⟩ := inv.pendValid o ho_mem
  have hnbi : o.transfer.nbi = Bool.true := by
    rcases htr with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ <;> rw [h1] <;> rfl
  have hord : ∀ prior ∈ pre ++ post, ¬ FencedBefore s.toMachine prior o := fun _ _ hf => by
    have := hf.2.1; rw [hnbi] at this; cases this
  rcases htr with ⟨htrA, _, hAI⟩ | ⟨htrB, _, hBI⟩
  · have hpendA_pos : 0 < s.pending.countP (isPendA cfg by_ bx (cfg.slot ko)) := by
      rw [List.countP_pos_iff]
      exact ⟨o, ho_mem, by cases o; dsimp at hown htrA; subst hown htrA; rw [isPendA_tmaA]; simp⟩
    have hpW := inv.pWait_le_cArr by_ bx (cfg.slot ko)
    have hAI_le := tmaAIssued_le_pWait inv.cursor by_ bx (cfg.slot ko)
    have hcA := inv.cArr_le_delivA by_ bx (cfg.slot ko)
    have hpa := inv.pendACount by_ bx (cfg.slot ko)
    have hp1 : s.pending.countP (isPendA cfg by_ bx (cfg.slot ko)) = 1 := by omega
    have hother0 : (pre ++ post).countP (isPendA cfg by_ bx (cfg.slot ko)) = 0 := by
      rw [hout, List.countP_append, List.countP_cons] at hp1
      have hio : isPendA cfg by_ bx (cfg.slot ko) o = Bool.true := by
        cases o; dsimp at hown htrA; subst hown htrA; rw [isPendA_tmaA]; simp
      rw [hio] at hp1; rw [List.countP_append]; simp at hp1; omega
    refine ⟨_, step.deliver (old := valFull cfg s by_ bx (cfg.slot ko))
      (b := ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .add, cfg.bytesA, .atomic .cta .release⟩)
      hout (by rw [htrA]; rfl) (fun _ => by
        rw [Machine.count?, inv.fullBarMem]; simp [MemCell.readAs, MemCell.of]) hord
      (fun p hp hmem => by
        rw [htrA] at hmem; simp only [GemmConfig.tmaATransfer] at hmem
        injection hp with hp; subst hp
        have hsp := space_of_mem_addrs hmem; simp [GemmConfig.fullBar, GemmConfig.aSharedRegion] at hsp)
      (by
        intro k p m hacc
        rw [hown]; rw [htrA] at hacc
        rcases mem_tmaA_complete_accesses hacc with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, rfl, _⟩
        · have hsp : p.space = .shared (cfg.cta by_ bx) := by simpa [GemmConfig.aSharedRegion] using space_of_mem_addrs hp
          exact accessibleAt_ws rfl rfl (Or.inr (Or.inl hsp))
        · have hsp : p.space = .global 0 := by simpa [GemmConfig.aTileRegion] using space_of_mem_addrs hp
          exact accessibleAt_ws rfl rfl (Or.inl hsp)
        · exact accessibleAt_ws rfl rfl (Or.inr (Or.inr (Or.inr rfl))))
      (fun k p m hacc other hoth hdst => by
        have hoS : other ∈ s.pending := by
          rw [hout]
          rcases List.mem_append.1 hoth with h1 | h2
          · exact List.mem_append_left _ h1
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
        obtain ⟨by', bx', ko', _, hown', _, _, htr'⟩ := inv.pendValid other hoS
        have hsp_oth : p.space = .shared (cfg.cta by' bx') := by
          rcases htr' with ⟨h1, _, _⟩ | ⟨h1, _, _⟩
          · rw [h1] at hdst; simpa [GemmConfig.tmaATransfer, GemmConfig.aSharedRegion] using space_of_mem_addrs hdst
          · rw [h1] at hdst; simpa [GemmConfig.tmaBTransfer, GemmConfig.bSharedRegion] using space_of_mem_addrs hdst
        rw [htrA] at hacc
        rcases mem_tmaA_complete_accesses hacc with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, rfl, _⟩
        · rcases htr' with ⟨h1, _, _⟩ | ⟨h1, _, _⟩
          · rw [h1] at hdst
            obtain ⟨rfl, rfl, hsl⟩ := cfg.aSharedRegion_disjoint hp hdst
            have hpos : 0 < (pre ++ post).countP (isPendA cfg by_ bx (cfg.slot ko)) := by
              rw [List.countP_pos_iff]
              exact ⟨other, hoth, by cases other; dsimp at hown' h1; subst hown' h1; rw [isPendA_tmaA]; simp [hsl]⟩
            omega
          · rw [h1] at hdst; exact aShared_ne_bShared hp hdst
        · have hsp := space_of_mem_addrs hp; simp [GemmConfig.aTileRegion] at hsp; rw [hsp] at hsp_oth; cases hsp_oth
        · simp [GemmConfig.fullBar] at hsp_oth)⟩
  · have hpendB_pos : 0 < s.pending.countP (isPendB cfg by_ bx (cfg.slot ko)) := by
      rw [List.countP_pos_iff]
      exact ⟨o, ho_mem, by cases o; dsimp at hown htrB; subst hown htrB; rw [isPendB_tmaB]; simp⟩
    have hpW := inv.pWait_le_cArr by_ bx (cfg.slot ko)
    have hAI_le := tmaAIssued_le_pWait inv.cursor by_ bx (cfg.slot ko)
    have hBI_le := tmaBIssued_le_tmaAIssued inv.cursor by_ bx (cfg.slot ko)
    have hcB := inv.cArr_le_delivB by_ bx (cfg.slot ko)
    have hpb := inv.pendBCount by_ bx (cfg.slot ko)
    have hp1 : s.pending.countP (isPendB cfg by_ bx (cfg.slot ko)) = 1 := by omega
    have hother0 : (pre ++ post).countP (isPendB cfg by_ bx (cfg.slot ko)) = 0 := by
      rw [hout, List.countP_append, List.countP_cons] at hp1
      have hio : isPendB cfg by_ bx (cfg.slot ko) o = Bool.true := by
        cases o; dsimp at hown htrB; subst hown htrB; rw [isPendB_tmaB]; simp
      rw [hio] at hp1; rw [List.countP_append]; simp at hp1; omega
    refine ⟨_, step.deliver (old := valFull cfg s by_ bx (cfg.slot ko))
      (b := ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .add, cfg.bytesB, .atomic .cta .release⟩)
      hout (by rw [htrB]; rfl) (fun _ => by
        rw [Machine.count?, inv.fullBarMem]; simp [MemCell.readAs, MemCell.of]) hord
      (fun p hp hmem => by
        rw [htrB] at hmem; simp only [GemmConfig.tmaBTransfer] at hmem
        injection hp with hp; subst hp
        have hsp := space_of_mem_addrs hmem; simp [GemmConfig.fullBar, GemmConfig.bSharedRegion] at hsp)
      (by
        intro k p m hacc
        rw [hown]; rw [htrB] at hacc
        rcases mem_tmaB_complete_accesses hacc with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, rfl, _⟩
        · have hsp : p.space = .shared (cfg.cta by_ bx) := by simpa [GemmConfig.bSharedRegion] using space_of_mem_addrs hp
          exact accessibleAt_ws rfl rfl (Or.inr (Or.inl hsp))
        · have hsp : p.space = .global 0 := by simpa [GemmConfig.bTileRegion] using space_of_mem_addrs hp
          exact accessibleAt_ws rfl rfl (Or.inl hsp)
        · exact accessibleAt_ws rfl rfl (Or.inr (Or.inr (Or.inr rfl))))
      (fun k p m hacc other hoth hdst => by
        have hoS : other ∈ s.pending := by
          rw [hout]
          rcases List.mem_append.1 hoth with h1 | h2
          · exact List.mem_append_left _ h1
          · exact List.mem_append_right _ (List.mem_cons_of_mem _ h2)
        obtain ⟨by', bx', ko', _, hown', _, _, htr'⟩ := inv.pendValid other hoS
        have hsp_oth : p.space = .shared (cfg.cta by' bx') := by
          rcases htr' with ⟨h1, _, _⟩ | ⟨h1, _, _⟩
          · rw [h1] at hdst; simpa [GemmConfig.tmaATransfer, GemmConfig.aSharedRegion] using space_of_mem_addrs hdst
          · rw [h1] at hdst; simpa [GemmConfig.tmaBTransfer, GemmConfig.bSharedRegion] using space_of_mem_addrs hdst
        rw [htrB] at hacc
        rcases mem_tmaB_complete_accesses hacc with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, rfl, _⟩
        · rcases htr' with ⟨h1, _, _⟩ | ⟨h1, _, _⟩
          · rw [h1] at hdst; exact aShared_ne_bShared hdst hp
          · rw [h1] at hdst
            obtain ⟨rfl, rfl, hsl⟩ := cfg.bSharedRegion_disjoint hp hdst
            have hpos : 0 < (pre ++ post).countP (isPendB cfg by_ bx (cfg.slot ko)) := by
              rw [List.countP_pos_iff]
              exact ⟨other, hoth, by cases other; dsimp at hown' h1; subst hown' h1; rw [isPendB_tmaB]; simp [hsl]⟩
            omega
        · have hsp := space_of_mem_addrs hp; simp [GemmConfig.bTileRegion] at hsp; rw [hsp] at hsp_oth; cases hsp_oth
        · simp [GemmConfig.fullBar] at hsp_oth)⟩

/-- Helper: check whether a waiting producer can fire or is legitimately blocked on `emptyWait`. -/
private theorem ws_step_or_blocked_prod {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {A B : Nat → Nat → ℝ} {init : DistState}
    {sched : Schedule} {s : Config WsPC}
    (hrun : Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched s)
    (inv : WsInv cfg r A B init s) {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    {h : Emission} {tl : List Emission} {cont : List (Option MemCell) → WsPC}
    (hpc : s.pc (cfg.prodActor by_ bx) = some (.waiting h tl cont)) :
    (∃ next, step (wsGemmLaunch cfg r) s (.agent (cfg.prodActor by_ bx)) next) ∨
    ((∀ x ∈ h :: tl, x.actor.within (cfg.prodActor by_ bx)) ∧
      BlockedGroup (wsGemmLaunch cfg r) (cfg.prodActor by_ bx) s.toMachine (h :: tl) ∧
      ∃ ko < cfg.numK, h = cfg.prodEmptyWaitEmission r by_ bx ko ∧
        valEmpty cfg s by_ bx (cfg.slot ko) < ko / cfg.stages) := by
  have hcur := inv.cursor.2.1 by_ bx; rw [hpc] at hcur
  obtain ⟨rfl, hcases⟩ := hcur
  rcases hcases with ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩
  · -- prodEmptyWait
    have hacc : (cfg.prodEmptyWaitEmission r by_ bx ko).event.AccessibleBy (wsGemmLaunch cfg r).symm
        (cfg.prodEmptyWaitEmission r by_ bx ko).actor := by
      intro k p m hm
      rw [cfg.prodEmptyWaitEmission_event] at hm
      simp [GemmConfig.prodEmptyWaitEvent, Event.accesses] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact accessibleAt_ws rfl rfl (Or.inr (Or.inr (Or.inr rfl)))
    have hnoinf : ∀ k p m, (k, p, m) ∈ (cfg.prodEmptyWaitEmission r by_ bx ko).event.accesses →
        ¬ InFlight s.trace p := by
      intro k p m hm
      rw [cfg.prodEmptyWaitEmission_event] at hm
      simp [GemmConfig.prodEmptyWaitEvent, Event.accesses] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact not_inFlight_of_nonShared hrun inv (fun c hc => by cases hc)
    by_cases hen : (ko / cfg.stages) * cfg.emptyWeight ≤ valEmpty cfg s by_ bx (cfg.slot ko)
    · left
      have hev : cfg.prodEmptyWaitEmission r by_ bx ko =
          ⟨cfg.prodWaitThread by_ bx, .wait (.word (cfg.emptyBar by_ bx (cfg.slot ko))) .ge
            ((ko / cfg.stages) * cfg.emptyWeight) (.atomic .cta .acquire), .noValue⟩ := by
        cases h0 : cfg.prodEmptyWaitEmission r by_ bx ko
        have he := cfg.prodEmptyWaitEmission_event r by_ bx ko
        have ha' : (cfg.prodEmptyWaitEmission r by_ bx ko).actor = cfg.prodWaitThread by_ bx := rfl
        have hd' : (cfg.prodEmptyWaitEmission r by_ bx ko).data = .noValue := rfl
        rw [h0] at he ha' hd'; dsimp at he ha' hd'; subst ha' hd' he; rfl
      have hfire : Fire (wsGemmLaunch cfg r) s.toMachine (cfg.prodEmptyWaitEmission r by_ bx ko)
          s.mem s.pending (some (.of .nat (valEmpty cfg s by_ bx (cfg.slot ko)))) := by
        rw [hev]
        exact Fire.wait _ _ _ _ _ _ (by simp [Machine.count?, inv.emptyBarMem]) hen
      have hnpf : ¬ PendingFence s.toMachine (cfg.prodEmptyWaitEmission r by_ bx ko) :=
        ws_not_pendingFence inv (fun _ _ e => by rw [cfg.prodEmptyWaitEmission_event] at e; cases e)
      exact ⟨_, step.fire hpc
        (fun x hx => by rcases List.mem_singleton.1 hx with rfl; exact cfg.prodWaitThread_within by_ bx)
        (FireGroup.cons hacc hnoinf hnpf hfire (FireGroup.nil _))⟩
    · right
      refine ⟨fun x hx => by rcases List.mem_singleton.1 hx with rfl; exact cfg.prodWaitThread_within by_ bx,
        ⟨[], cfg.prodEmptyWaitEmission r by_ bx ko, [], s.toMachine, [], rfl, FireGroup.nil _,
          ⟨hacc, hnoinf, Or.inr ⟨.word (cfg.emptyBar by_ bx (cfg.slot ko)), .ge,
            (ko / cfg.stages) * cfg.emptyWeight, .atomic .cta .acquire, valEmpty cfg s by_ bx (cfg.slot ko),
            rfl, cfg.prodEmptyWaitEmission_event r by_ bx ko,
            by simp [Machine.count?, inv.emptyBarMem], hen⟩⟩⟩,
        ko, hlt, rfl, by simp [GemmConfig.emptyWeight] at hen; omega⟩
  · -- prodTmaA
    left
    have hacc : (cfg.prodTmaAEmission r by_ bx ko).event.AccessibleBy (wsGemmLaunch cfg r).symm
        (cfg.prodTmaAEmission r by_ bx ko).actor := by
      intro k p m hm; rw [cfg.prodTmaAEmission_event] at hm; simp [Event.accesses, GemmConfig.tmaATransfer] at hm
    have hnoinf : ∀ k p m, (k, p, m) ∈ (cfg.prodTmaAEmission r by_ bx ko).event.accesses →
        ¬ InFlight s.trace p := by
      intro k p m hm; rw [cfg.prodTmaAEmission_event] at hm; simp [Event.accesses, GemmConfig.tmaATransfer] at hm
    have hnpf : ¬ PendingFence s.toMachine (cfg.prodTmaAEmission r by_ bx ko) :=
      ws_not_pendingFence inv (fun _ _ e => by rw [cfg.prodTmaAEmission_event] at e; cases e)
    have hev : cfg.prodTmaAEmission r by_ bx ko =
        ⟨cfg.prodActor by_ bx, .initiate (cfg.tmaATransfer by_ bx ko), .noValue⟩ := by
      cases h0 : cfg.prodTmaAEmission r by_ bx ko
      have he := cfg.prodTmaAEmission_event r by_ bx ko
      have ha' : (cfg.prodTmaAEmission r by_ bx ko).actor = cfg.prodActor by_ bx := rfl
      have hd' : (cfg.prodTmaAEmission r by_ bx ko).data = .noValue := rfl
      rw [h0] at he ha' hd'; dsimp at he ha' hd'; subst ha' hd' he; rfl
    have hfire : Fire (wsGemmLaunch cfg r) s.toMachine (cfg.prodTmaAEmission r by_ bx ko)
        s.mem (⟨cfg.prodActor by_ bx, cfg.tmaATransfer by_ bx ko, s.history.length, none⟩ :: s.pending) none := by
      rw [hev]
      exact Fire.initiate _ _ (by simp [GemmConfig.tmaATransfer, Region.addrs,
        GemmConfig.aTileRegion, GemmConfig.aSharedRegion, Region.extents, denseAxes])
    exact ⟨_, step.fire hpc
      (fun x hx => by rcases List.mem_singleton.1 hx with rfl; exact cfg.prodActor_within by_ bx)
      (FireGroup.cons hacc hnoinf hnpf hfire (FireGroup.nil _))⟩
  · -- prodTmaB
    left
    have hacc : (cfg.prodTmaBEmission r by_ bx ko).event.AccessibleBy (wsGemmLaunch cfg r).symm
        (cfg.prodTmaBEmission r by_ bx ko).actor := by
      intro k p m hm; rw [cfg.prodTmaBEmission_event] at hm; simp [Event.accesses, GemmConfig.tmaBTransfer] at hm
    have hnoinf : ∀ k p m, (k, p, m) ∈ (cfg.prodTmaBEmission r by_ bx ko).event.accesses →
        ¬ InFlight s.trace p := by
      intro k p m hm; rw [cfg.prodTmaBEmission_event] at hm; simp [Event.accesses, GemmConfig.tmaBTransfer] at hm
    have hnpf : ¬ PendingFence s.toMachine (cfg.prodTmaBEmission r by_ bx ko) :=
      ws_not_pendingFence inv (fun _ _ e => by rw [cfg.prodTmaBEmission_event] at e; cases e)
    have hev : cfg.prodTmaBEmission r by_ bx ko =
        ⟨cfg.prodActor by_ bx, .initiate (cfg.tmaBTransfer by_ bx ko), .noValue⟩ := by
      cases h0 : cfg.prodTmaBEmission r by_ bx ko
      have he := cfg.prodTmaBEmission_event r by_ bx ko
      have ha' : (cfg.prodTmaBEmission r by_ bx ko).actor = cfg.prodActor by_ bx := rfl
      have hd' : (cfg.prodTmaBEmission r by_ bx ko).data = .noValue := rfl
      rw [h0] at he ha' hd'; dsimp at he ha' hd'; subst ha' hd' he; rfl
    have hfire : Fire (wsGemmLaunch cfg r) s.toMachine (cfg.prodTmaBEmission r by_ bx ko)
        s.mem (⟨cfg.prodActor by_ bx, cfg.tmaBTransfer by_ bx ko, s.history.length, none⟩ :: s.pending) none := by
      rw [hev]
      exact Fire.initiate _ _ (by simp [GemmConfig.tmaBTransfer, Region.addrs,
        GemmConfig.bTileRegion, GemmConfig.bSharedRegion, Region.extents, denseAxes])
    exact ⟨_, step.fire hpc
      (fun x hx => by rcases List.mem_singleton.1 hx with rfl; exact cfg.prodActor_within by_ bx)
      (FireGroup.cons hacc hnoinf hnpf hfire (FireGroup.nil _))⟩
  · -- prodFullArrive
    left
    have hacc : (cfg.prodFullArriveEmission r by_ bx ko).event.AccessibleBy (wsGemmLaunch cfg r).symm
        (cfg.prodFullArriveEmission r by_ bx ko).actor := by
      intro k p m hm
      rw [cfg.prodFullArriveEmission_event] at hm
      simp [GemmConfig.prodFullArriveEvent, Event.accesses, Bump.accesses, SignalOp.kind] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact accessibleAt_ws rfl rfl (Or.inr (Or.inr (Or.inr rfl)))
    have hnoinf : ∀ k p m, (k, p, m) ∈ (cfg.prodFullArriveEmission r by_ bx ko).event.accesses →
        ¬ InFlight s.trace p := by
      intro k p m hm
      rw [cfg.prodFullArriveEmission_event] at hm
      simp [GemmConfig.prodFullArriveEvent, Event.accesses, Bump.accesses, SignalOp.kind] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact not_inFlight_of_nonShared hrun inv (fun c hc => by cases hc)
    have hnpf : ¬ PendingFence s.toMachine (cfg.prodFullArriveEmission r by_ bx ko) :=
      ws_not_pendingFence inv
        (fun _ _ e => by rw [cfg.prodFullArriveEmission_event] at e; simp [GemmConfig.prodFullArriveEvent] at e)
    have hev : cfg.prodFullArriveEmission r by_ bx ko =
        ⟨cfg.prodWaitThread by_ bx, .bump ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .add, 1, .atomic .cta .release⟩, .noValue⟩ := by
      cases h0 : cfg.prodFullArriveEmission r by_ bx ko
      have he := cfg.prodFullArriveEmission_event r by_ bx ko
      have ha' : (cfg.prodFullArriveEmission r by_ bx ko).actor = cfg.prodWaitThread by_ bx := rfl
      have hd' : (cfg.prodFullArriveEmission r by_ bx ko).data = .noValue := rfl
      rw [h0] at he ha' hd'; dsimp at he ha' hd'; subst ha' hd' he; rfl
    have hfire : Fire (wsGemmLaunch cfg r) s.toMachine (cfg.prodFullArriveEmission r by_ bx ko)
        (cfg.cells.put s.mem (cfg.fullBar by_ bx (cfg.slot ko)) (.of .nat (valFull cfg s by_ bx (cfg.slot ko) + 1)))
        s.pending (some (.of .nat (valFull cfg s by_ bx (cfg.slot ko)))) := by
      rw [hev]
      exact Fire.bump _ _ (valFull cfg s by_ bx (cfg.slot ko)) (fun _ => by simp [Machine.count?, inv.fullBarMem])
    exact ⟨_, step.fire hpc
      (fun x hx => by rcases List.mem_singleton.1 hx with rfl; exact cfg.prodWaitThread_within by_ bx)
      (FireGroup.cons hacc hnoinf hnpf hfire (FireGroup.nil _))⟩

private theorem ws_step_or_blocked_cons {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {A B : Nat → Nat → ℝ} {init : DistState}
    {sched : Schedule} {s : Config WsPC}
    (hrun : Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched s)
    (inv : WsInv cfg r A B init s) {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    {h : Emission} {tl : List Emission} {cont : List (Option MemCell) → WsPC}
    (hpc : s.pc (cfg.consActor by_ bx) = some (.waiting h tl cont)) :
    (∃ next, step (wsGemmLaunch cfg r) s (.agent (cfg.consActor by_ bx)) next) ∨
    ((∀ x ∈ h :: tl, x.actor.within (cfg.consActor by_ bx)) ∧
      BlockedGroup (wsGemmLaunch cfg r) (cfg.consActor by_ bx) s.toMachine (h :: tl) ∧
      ∃ ko < cfg.numK, h = cfg.consFullWaitEmission r by_ bx ko ∧
        valFull cfg s by_ bx (cfg.slot ko) < (ko / cfg.stages + 1) * cfg.fullWeight) := by
  have hcur := inv.cursor.2.2 by_ bx; rw [hpc] at hcur
  obtain ⟨rfl, hcases⟩ := hcur
  rcases hcases with ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩
  · -- consFullWait
    have hacc : (cfg.consFullWaitEmission r by_ bx ko).event.AccessibleBy (wsGemmLaunch cfg r).symm
        (cfg.consFullWaitEmission r by_ bx ko).actor := by
      intro k p m hm
      rw [cfg.consFullWaitEmission_event] at hm
      simp [GemmConfig.consFullWaitEvent, Event.accesses] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact accessibleAt_ws rfl rfl (Or.inr (Or.inr (Or.inr rfl)))
    have hnoinf : ∀ k p m, (k, p, m) ∈ (cfg.consFullWaitEmission r by_ bx ko).event.accesses →
        ¬ InFlight s.trace p := by
      intro k p m hm
      rw [cfg.consFullWaitEmission_event] at hm
      simp [GemmConfig.consFullWaitEvent, Event.accesses] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact not_inFlight_of_nonShared hrun inv (fun c hc => by cases hc)
    by_cases hen : (ko / cfg.stages + 1) * cfg.fullWeight ≤ valFull cfg s by_ bx (cfg.slot ko)
    · left
      have hev : cfg.consFullWaitEmission r by_ bx ko =
          ⟨cfg.consWaitThread by_ bx, .wait (.word (cfg.fullBar by_ bx (cfg.slot ko))) .ge
            ((ko / cfg.stages + 1) * cfg.fullWeight) (.atomic .cta .acquire), .noValue⟩ := by
        cases h0 : cfg.consFullWaitEmission r by_ bx ko
        have he := cfg.consFullWaitEmission_event r by_ bx ko
        have ha' : (cfg.consFullWaitEmission r by_ bx ko).actor = cfg.consWaitThread by_ bx := rfl
        have hd' : (cfg.consFullWaitEmission r by_ bx ko).data = .noValue := rfl
        rw [h0] at he ha' hd'; dsimp at he ha' hd'; subst ha' hd' he; rfl
      have hfire : Fire (wsGemmLaunch cfg r) s.toMachine (cfg.consFullWaitEmission r by_ bx ko)
          s.mem s.pending (some (.of .nat (valFull cfg s by_ bx (cfg.slot ko)))) := by
        rw [hev]
        exact Fire.wait _ _ _ _ _ _ (by simp [Machine.count?, inv.fullBarMem]) hen
      have hnpf : ¬ PendingFence s.toMachine (cfg.consFullWaitEmission r by_ bx ko) :=
        ws_not_pendingFence inv (fun _ _ e => by rw [cfg.consFullWaitEmission_event] at e; cases e)
      exact ⟨_, step.fire hpc
        (fun x hx => by rcases List.mem_singleton.1 hx with rfl; exact cfg.consWaitThread_within by_ bx)
        (FireGroup.cons hacc hnoinf hnpf hfire (FireGroup.nil _))⟩
    · right
      refine ⟨fun x hx => by rcases List.mem_singleton.1 hx with rfl; exact cfg.consWaitThread_within by_ bx,
        ⟨[], cfg.consFullWaitEmission r by_ bx ko, [], s.toMachine, [], rfl, FireGroup.nil _,
          ⟨hacc, hnoinf, Or.inr ⟨.word (cfg.fullBar by_ bx (cfg.slot ko)), .ge,
            (ko / cfg.stages + 1) * cfg.fullWeight, .atomic .cta .acquire, valFull cfg s by_ bx (cfg.slot ko),
            rfl, cfg.consFullWaitEmission_event r by_ bx ko,
            by simp [Machine.count?, inv.fullBarMem], hen⟩⟩⟩,
        ko, hlt, rfl, by omega⟩
  · -- consEmptyArrive
    left
    have hacc : (cfg.consEmptyArriveEmission r by_ bx ko).event.AccessibleBy (wsGemmLaunch cfg r).symm
        (cfg.consEmptyArriveEmission r by_ bx ko).actor := by
      intro k p m hm
      rw [cfg.consEmptyArriveEmission_event] at hm
      simp [GemmConfig.consEmptyArriveEvent, Event.accesses, Bump.accesses, SignalOp.kind] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact accessibleAt_ws rfl rfl (Or.inr (Or.inr (Or.inr rfl)))
    have hnoinf : ∀ k p m, (k, p, m) ∈ (cfg.consEmptyArriveEmission r by_ bx ko).event.accesses →
        ¬ InFlight s.trace p := by
      intro k p m hm
      rw [cfg.consEmptyArriveEmission_event] at hm
      simp [GemmConfig.consEmptyArriveEvent, Event.accesses, Bump.accesses, SignalOp.kind] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact not_inFlight_of_nonShared hrun inv (fun c hc => by cases hc)
    have hnpf : ¬ PendingFence s.toMachine (cfg.consEmptyArriveEmission r by_ bx ko) :=
      ws_not_pendingFence inv
        (fun _ _ e => by rw [cfg.consEmptyArriveEmission_event] at e; simp [GemmConfig.consEmptyArriveEvent] at e)
    have hev : cfg.consEmptyArriveEmission r by_ bx ko =
        ⟨cfg.consWaitThread by_ bx, .bump ⟨.word (cfg.emptyBar by_ bx (cfg.slot ko)), .add, 1, .atomic .cta .release⟩, .noValue⟩ := by
      cases h0 : cfg.consEmptyArriveEmission r by_ bx ko
      have he := cfg.consEmptyArriveEmission_event r by_ bx ko
      have ha' : (cfg.consEmptyArriveEmission r by_ bx ko).actor = cfg.consWaitThread by_ bx := rfl
      have hd' : (cfg.consEmptyArriveEmission r by_ bx ko).data = .noValue := rfl
      rw [h0] at he ha' hd'; dsimp at he ha' hd'; subst ha' hd' he; rfl
    have hfire : Fire (wsGemmLaunch cfg r) s.toMachine (cfg.consEmptyArriveEmission r by_ bx ko)
        (cfg.cells.put s.mem (cfg.emptyBar by_ bx (cfg.slot ko)) (.of .nat (valEmpty cfg s by_ bx (cfg.slot ko) + 1)))
        s.pending (some (.of .nat (valEmpty cfg s by_ bx (cfg.slot ko)))) := by
      rw [hev]
      exact Fire.bump _ _ (valEmpty cfg s by_ bx (cfg.slot ko)) (fun _ => by simp [Machine.count?, inv.emptyBarMem])
    exact ⟨_, step.fire hpc
      (fun x hx => by rcases List.mem_singleton.1 hx with rfl; exact cfg.consWaitThread_within by_ bx)
      (FireGroup.cons hacc hnoinf hnpf hfire (FireGroup.nil _))⟩

private theorem uses_succ_eq_s {cfg : GemmConfig} (k : Nat) (sl : Fin cfg.stages) :
    uses cfg.stages (k + 1) sl = uses cfg.stages k sl + if cfg.slot k = sl then 1 else 0 := by
  have h1 := uses_succ cfg.stages_pos k sl
  have hiff : k % cfg.stages = sl.val ↔ cfg.slot k = sl := by
    simp [GemmConfig.slot, Fin.ext_iff]
  by_cases h : cfg.slot k = sl
  · rw [if_pos (hiff.2 h)] at h1; rw [if_pos h]; exact h1
  · rw [if_neg (fun hm => h (hiff.1 hm))] at h1; rw [if_neg h]; exact h1

private theorem uses_mono_le {ns : Nat} (hpos : 0 < ns) {x y : Nat} (hxy : x ≤ y) (b : Fin ns) :
    uses ns x b ≤ uses ns y b := by
  induction hxy with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (uses_mono hpos _ b)

/-- **No Faults for `wsGemmLaunch`.** -/
theorem wsGemmLaunch_no_fault {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} (hinit : cfg.ValidGemmInit A B init)
    {sched : Schedule} {final : Config WsPC}
    (hrun : Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched final) :
    ¬ Fault (wsGemmLaunch cfg r) final := by
  have inv := wsInv_run hinit hrun
  rintro (⟨a, cursor, hpc, hnostep, hbad⟩ | ⟨o, ho, hpf⟩)
  · have ha : (∃ by_ bx, a = cfg.prodActor by_ bx) ∨ (∃ by_ bx, a = cfg.consActor by_ bx) := by
      by_contra h'; push Not at h'
      rw [inv.cursor.1 a (fun by_ bx => ⟨h'.1 by_ bx, h'.2 by_ bx⟩)] at hpc; cases hpc
    rcases ha with ⟨by_, bx, rfl⟩ | ⟨by_, bx, rfl⟩
    · cases cursor with
      | ready pc => exact hnostep (ws_step_ready_prod hpc)
      | waiting h tl cont =>
        rcases ws_step_or_blocked_prod hrun inv hpc with hstep | ⟨hown, hblk, _⟩
        · exact hnostep hstep
        · exact hbad ⟨hown, hblk⟩
    · cases cursor with
      | ready pc => exact hnostep (ws_step_ready_cons hrun inv hpc)
      | waiting h tl cont =>
        rcases ws_step_or_blocked_cons hrun inv hpc with hstep | ⟨hown, hblk, _⟩
        · exact hnostep hstep
        · exact hbad ⟨hown, hblk⟩
  · -- PendingFault impossible
    obtain ⟨by_, bx, ko, hlt, hown, _, _, htr⟩ := inv.pendValid o ho
    -- Consumer of (by_, bx) is still running whenever o ∈ final.pending!
    have hcons_run : final.pc (cfg.consActor by_ bx) ≠ none := by
      intro hnone
      have hcArr_eq : cArr cfg final by_ bx (cfg.slot ko) = uses cfg.stages cfg.numK (cfg.slot ko) := by
        unfold cArr cIter; rw [hnone]
      have hge : ko / cfg.stages + 1 ≤ uses cfg.stages cfg.numK (cfg.slot ko) := by
        have h1 := uses_mono_le cfg.stages_pos (Nat.succ_le_of_lt hlt) (cfg.slot ko)
        rw [uses_succ_eq_s ko (cfg.slot ko), if_pos rfl, uses_slot ko (cfg.slot ko) rfl] at h1
        exact h1
      rcases htr with ⟨htrA, _, hAI⟩ | ⟨htrB, _, hBI⟩
      · have hpos : 0 < final.pending.countP (isPendA cfg by_ bx (cfg.slot ko)) := by
          rw [List.countP_pos_iff]; exact ⟨o, ho, by cases o; dsimp at hown htrA; subst hown htrA; rw [isPendA_tmaA]; simp⟩
        have hpa := inv.pendACount by_ bx (cfg.slot ko)
        have hca := inv.cArr_le_delivA by_ bx (cfg.slot ko)
        omega
      · have hpos : 0 < final.pending.countP (isPendB cfg by_ bx (cfg.slot ko)) := by
          rw [List.countP_pos_iff]; exact ⟨o, ho, by cases o; dsimp at hown htrB; subst hown htrB; rw [isPendB_tmaB]; simp⟩
        have hpb := inv.pendBCount by_ bx (cfg.slot ko)
        have hcb := inv.cArr_le_delivB by_ bx (cfg.slot ko)
        omega
    have hlive : ∀ sp : Space, (sp = .global 0 ∨ sp = .shared (cfg.cta by_ bx) ∨ sp = .barrier (cfg.cta by_ bx)) →
        sp.live final.Running := by
      intro sp hsp
      rcases hsp with rfl | rfl | rfl
      · trivial
      · exact ⟨0, cfg.consActor by_ bx, 0, hcons_run, by simp [GemmConfig.consActor, Agent.within]⟩
      · exact ⟨0, cfg.consActor by_ bx, 0, hcons_run, by simp [GemmConfig.consActor, Agent.within]⟩
    rcases hpf with hnacc | ⟨k, p, m, hm, hnlive⟩ | ⟨b', hb', hop, hnone⟩ | ⟨b', p, hb', hcw, hdst⟩
    · apply hnacc
      intro k p m hacc
      rw [hown]
      rcases htr with ⟨h1, _, _⟩ | ⟨h1, _, _⟩
      · rw [h1] at hacc
        rcases mem_tmaA_complete_accesses hacc with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, rfl, _⟩
        · exact accessibleAt_ws rfl rfl (Or.inr (Or.inl (by simpa [GemmConfig.aSharedRegion] using space_of_mem_addrs hp)))
        · exact accessibleAt_ws rfl rfl (Or.inl (by simpa [GemmConfig.aTileRegion] using space_of_mem_addrs hp))
        · exact accessibleAt_ws rfl rfl (Or.inr (Or.inr (Or.inr rfl)))
      · rw [h1] at hacc
        rcases mem_tmaB_complete_accesses hacc with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, rfl, _⟩
        · exact accessibleAt_ws rfl rfl (Or.inr (Or.inl (by simpa [GemmConfig.bSharedRegion] using space_of_mem_addrs hp)))
        · exact accessibleAt_ws rfl rfl (Or.inl (by simpa [GemmConfig.bTileRegion] using space_of_mem_addrs hp))
        · exact accessibleAt_ws rfl rfl (Or.inr (Or.inr (Or.inr rfl)))
    · apply hnlive
      apply hlive
      rcases htr with ⟨h1, _, _⟩ | ⟨h1, _, _⟩
      · rw [h1] at hm
        rcases mem_tmaA_complete_accesses hm with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, rfl, _⟩
        · right; left; simpa [GemmConfig.aSharedRegion] using space_of_mem_addrs hp
        · left; simpa [GemmConfig.aTileRegion] using space_of_mem_addrs hp
        · right; right; rfl
      · rw [h1] at hm
        rcases mem_tmaB_complete_accesses hm with ⟨_, hp, _⟩ | ⟨_, hp, _⟩ | ⟨_, rfl, _⟩
        · right; left; simpa [GemmConfig.bSharedRegion] using space_of_mem_addrs hp
        · left; simpa [GemmConfig.bTileRegion] using space_of_mem_addrs hp
        · right; right; rfl
    · rcases htr with ⟨h1, _, _⟩ | ⟨h1, _, _⟩ <;>
        (rw [h1] at hb'; simp only [GemmConfig.tmaATransfer, GemmConfig.tmaBTransfer] at hb';
         injection hb' with hb'; subst hb';
         rw [Machine.count?, inv.fullBarMem] at hnone; simp [MemCell.readAs, MemCell.of] at hnone)
    · rcases htr with ⟨h1, _, _⟩ | ⟨h1, _, _⟩
      · rw [h1] at hb' hdst; simp only [GemmConfig.tmaATransfer] at hb' hdst
        injection hb' with hb'; subst hb'; injection hcw with hcw; subst hcw
        have hsp := space_of_mem_addrs hdst; simp [GemmConfig.fullBar, GemmConfig.aSharedRegion] at hsp
      · rw [h1] at hb' hdst; simp only [GemmConfig.tmaBTransfer] at hb' hdst
        injection hb' with hb'; subst hb'; injection hcw with hcw; subst hcw
        have hsp := space_of_mem_addrs hdst; simp [GemmConfig.fullBar, GemmConfig.bSharedRegion] at hsp

/-- **Full Safety of `wsGemmLaunch` (`SoundLaunch ∧ DRF ∧ ¬ Fault`).** -/
theorem wsGemmLaunch_safe {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} (hinit : cfg.ValidGemmInit A B init) :
    Safe (wsGemmLaunch cfg r) init :=
  ⟨wsGemmLaunch_soundLaunch cfg r, wsGemmLaunch_drf hinit,
    fun _ _ hrun => wsGemmLaunch_no_fault hinit hrun⟩

/-! ## 4. Deadlock Freedom (`CanCompleteFromEveryPrefix` & `Completes`) -/

/-- Remaining steps for producer warpgroup `(by_, bx)` (including 1 step per TMA delivery). -/
private def prodRem (cfg : GemmConfig) (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Nat :=
  match s.pc (cfg.prodActor by_ bx) with
  | none => 0
  | some (.ready (.prodWait ko)) => 1 + 10 * (cfg.numK - ko)
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .prodIssueA ko => 10 * (cfg.numK - ko)
    | .prodIssueB ko => 10 * (cfg.numK - ko) - 2
    | .prodArrive ko => 10 * (cfg.numK - ko) - 5
    | .prodWait n => 10 * (cfg.numK - n) + 2
    | _ => 0
  | some (.ready (.prodIssueA ko)) => 10 * (cfg.numK - ko) - 1
  | some (.ready (.prodIssueB ko)) => 10 * (cfg.numK - ko) - 4
  | some (.ready (.prodArrive ko)) => 10 * (cfg.numK - ko) - 7
  | _ => 0

/-- Remaining steps for consumer warpgroup `(by_, bx)`. -/
private def consRem (cfg : GemmConfig) (s : Config WsPC) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) : Nat :=
  match s.pc (cfg.consActor by_ bx) with
  | none => 0
  | some (.ready (.consWait ko)) => 1 + 4 * (cfg.numK - ko)
  | some (.waiting _ _ cont) =>
    match cont [] with
    | .consGemm ko => 4 * (cfg.numK - ko)
    | .consWait n => 4 * (cfg.numK - n) + 2
    | _ => 0
  | some (.ready (.consGemm ko)) => 4 * (cfg.numK - ko) - 1
  | _ => 0

private def allCtas (cfg : GemmConfig) : List (Fin cfg.numM × Fin cfg.numN) :=
  (List.finRange cfg.numM).flatMap fun by_ => (List.finRange cfg.numN).map fun bx => (by_, bx)

private theorem mem_allCtas (cfg : GemmConfig) (by_ : Fin cfg.numM) (bx : Fin cfg.numN) :
    (by_, bx) ∈ allCtas cfg :=
  List.mem_flatMap.2 ⟨by_, List.mem_finRange _, List.mem_map.2 ⟨bx, List.mem_finRange _, rfl⟩⟩

private theorem allCtas_nodup (cfg : GemmConfig) : (allCtas cfg).Nodup := by
  unfold allCtas
  rw [List.nodup_flatMap]
  refine ⟨fun _ _ => (List.nodup_finRange _).map (fun _ _ h => (Prod.mk.inj h).2), ?_⟩
  exact (List.nodup_finRange _).pairwise_of_forall_ne fun i _ j _ hij x hx hy => by
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
    obtain ⟨_, _, heq⟩ := List.mem_map.1 hy
    exact hij (Prod.mk.inj heq).1.symm

/-- Strictly decreasing termination measure for `wsGemmLaunch`. -/
private def wsMeasure (cfg : GemmConfig) (s : Config WsPC) : Nat :=
  ((allCtas cfg).map fun p => prodRem cfg s p.1 p.2 + consRem cfg s p.1 p.2).sum + s.pending.length

private theorem wsMeasure_lt_of_single_cta {cfg : GemmConfig} {s next : Config WsPC}
    {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    (hother : ∀ by' bx', (by', bx') ≠ (by_, bx) →
      prodRem cfg next by' bx' + consRem cfg next by' bx' =
      prodRem cfg s by' bx' + consRem cfg s by' bx')
    (hlt : prodRem cfg next by_ bx + consRem cfg next by_ bx + next.pending.length <
      prodRem cfg s by_ bx + consRem cfg s by_ bx + s.pending.length) :
    wsMeasure cfg next < wsMeasure cfg s := by
  unfold wsMeasure
  obtain ⟨pre, post, heq⟩ := List.append_of_mem (mem_allCtas cfg by_ bx)
  have hnd := allCtas_nodup cfg; rw [heq] at hnd ⊢
  have hne_pre : ∀ p ∈ pre, p ≠ (by_, bx) := fun p hp h => by
    subst h; exact (List.nodup_append.1 hnd).2.2 _ hp _ List.mem_cons_self rfl
  have hne_post : ∀ p ∈ post, p ≠ (by_, bx) := fun p hp h => by
    subst h; exact (List.nodup_cons.1 (List.nodup_append.1 hnd).2.1).1 hp
  simp only [List.map_append, List.map_cons, List.sum_append, List.sum_cons]
  have h1 : (pre.map fun p => prodRem cfg next p.1 p.2 + consRem cfg next p.1 p.2) =
      (pre.map fun p => prodRem cfg s p.1 p.2 + consRem cfg s p.1 p.2) :=
    List.map_congr_left fun p hp => hother p.1 p.2 (hne_pre p hp)
  have h2 : (post.map fun p => prodRem cfg next p.1 p.2 + consRem cfg next p.1 p.2) =
      (post.map fun p => prodRem cfg s p.1 p.2 + consRem cfg s p.1 p.2) :=
    List.map_congr_left fun p hp => hother p.1 p.2 (hne_post p hp)
  rw [h1, h2]; omega

private theorem prodRem_step_lt {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s next : Config WsPC}
    (inv : WsInv cfg r A B init s) {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    (st : step (wsGemmLaunch cfg r) s (.agent (cfg.prodActor by_ bx)) next) :
    wsMeasure cfg next < wsMeasure cfg s := by
  have hcur := inv.cursor.2.1 by_ bx
  have hcons_eq : ∀ by' bx', consRem cfg next by' bx' = consRem cfg s by' bx' := fun by' bx' => by
    cases st with
    | segment _ _ _ _ _ => simp [consRem, Function.update_of_ne (cfg.prodActor_ne_consActor by_ by' bx bx').symm]
    | fire _ _ _ => simp [consRem, Function.update_of_ne (cfg.prodActor_ne_consActor by_ by' bx bx').symm]
  have hprod_other : ∀ by' bx', (by', bx') ≠ (by_, bx) → prodRem cfg next by' bx' = prodRem cfg s by' bx' := fun by' bx' hne => by
    have ha_ne : cfg.prodActor by' bx' ≠ cfg.prodActor by_ bx := fun h => by
      have ⟨h1, h2⟩ := group_cta_inj h; exact hne (by rw [h1, h2])
    cases st with
    | segment _ _ _ _ _ => simp [prodRem, Function.update_of_ne ha_ne]
    | fire _ _ _ => simp [prodRem, Function.update_of_ne ha_ne]
  apply wsMeasure_lt_of_single_cta (by_ := by_) (bx := bx)
  · intro by' bx' hne; rw [hprod_other by' bx' hne, hcons_eq]
  · rw [hcons_eq]
    cases st with
    | @segment _ pc _ _ atPC _ _ _ _ =>
      rw [atPC] at hcur
      unfold prodRem; dsimp only; rw [Function.update_self, atPC]
      cases pc with
      | prodWait ko =>
        simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram]
        split_ifs with hlt <;> simp [Next.cursor]
      | prodIssueA ko =>
        simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram, Next.cursor]; omega
      | prodIssueB ko =>
        simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram, Next.cursor]; omega
      | prodArrive ko =>
        simp only [wsGemmLaunch, GemmConfig.prodActor, GemmConfig.findCta_cta, wsProdProgram, Next.cursor]; omega
      | _ => exact False.elim hcur
    | @fire _ h tl cont final vals atPC _ events =>
      rw [atPC] at hcur
      obtain ⟨rfl, hcases⟩ := hcur
      obtain ⟨_, _, _, hfire, hfin, _⟩ := fireGroup_singleton events
      rcases hcases with ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩
      · have hpend : final.pending.length = s.pending.length := by
          obtain ⟨_, hp, _⟩ := ws_fire_wait_inv hfire (cfg.prodEmptyWaitEmission_event r by_ bx ko)
          rw [hfin]; dsimp; rw [hp]
        dsimp only; rw [hpend]; simp only [prodRem, Function.update_self, atPC]; omega
      · have hpend : final.pending.length = s.pending.length + 1 := by
          obtain ⟨_, hp⟩ := ws_fire_initiate_inv hfire (cfg.prodTmaAEmission_event r by_ bx ko)
          rw [hfin]; dsimp; rw [hp]; rfl
        dsimp only; rw [hpend]; simp only [prodRem, Function.update_self, atPC]; omega
      · have hpend : final.pending.length = s.pending.length + 1 := by
          obtain ⟨_, hp⟩ := ws_fire_initiate_inv hfire (cfg.prodTmaBEmission_event r by_ bx ko)
          rw [hfin]; dsimp; rw [hp]; rfl
        dsimp only; rw [hpend]; simp only [prodRem, Function.update_self, atPC]; omega
      · have hpend : final.pending.length = s.pending.length := by
          obtain ⟨hp, _⟩ := ws_fire_bump_word_add_inv hfire (cfg.prodFullArriveEmission_event r by_ bx ko) rfl
          rw [hfin]; dsimp; rw [hp]
        dsimp only; rw [hpend]; simp only [prodRem, Function.update_self, atPC]; omega

private theorem consRem_step_lt {cfg : GemmConfig} {r : Assumption.tilelang_barrier_phase_reading}
    {A B : Nat → Nat → ℝ} {init : DistState} {s next : Config WsPC}
    (inv : WsInv cfg r A B init s) {by_ : Fin cfg.numM} {bx : Fin cfg.numN}
    (st : step (wsGemmLaunch cfg r) s (.agent (cfg.consActor by_ bx)) next) :
    wsMeasure cfg next < wsMeasure cfg s := by
  have hcur := inv.cursor.2.2 by_ bx
  have hprod_eq : ∀ by' bx', prodRem cfg next by' bx' = prodRem cfg s by' bx' := fun by' bx' => by
    cases st with
    | segment _ _ _ _ _ => simp [prodRem, Function.update_of_ne (cfg.prodActor_ne_consActor by' by_ bx' bx)]
    | fire _ _ _ => simp [prodRem, Function.update_of_ne (cfg.prodActor_ne_consActor by' by_ bx' bx)]
  have hcons_other : ∀ by' bx', (by', bx') ≠ (by_, bx) → consRem cfg next by' bx' = consRem cfg s by' bx' := fun by' bx' hne => by
    have ha_ne : cfg.consActor by' bx' ≠ cfg.consActor by_ bx := fun h => by
      have ⟨h1, h2⟩ := group_cta_inj h; exact hne (by rw [h1, h2])
    cases st with
    | segment _ _ _ _ _ => simp [consRem, Function.update_of_ne ha_ne]
    | fire _ _ _ => simp [consRem, Function.update_of_ne ha_ne]
  apply wsMeasure_lt_of_single_cta (by_ := by_) (bx := bx)
  · intro by' bx' hne; rw [hprod_eq, hcons_other by' bx' hne]
  · rw [hprod_eq]
    cases st with
    | @segment _ pc _ _ atPC _ _ _ _ =>
      rw [atPC] at hcur
      unfold consRem; dsimp only; rw [Function.update_self, atPC]
      cases pc with
      | consWait ko =>
        simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram]
        split_ifs with hlt <;> simp [Next.cursor]
      | consGemm ko =>
        simp only [wsGemmLaunch, GemmConfig.consActor, GemmConfig.findCta_cta, wsConsProgram, Next.cursor]; omega
      | _ => exact False.elim hcur
    | @fire _ h tl cont final vals atPC _ events =>
      rw [atPC] at hcur
      obtain ⟨rfl, hcases⟩ := hcur
      obtain ⟨_, _, _, hfire, hfin, _⟩ := fireGroup_singleton events
      have hpend : final.pending.length = s.pending.length := by
        rw [hfin]; dsimp
        rcases hcases with ⟨ko, _, rfl, rfl⟩ | ⟨ko, _, rfl, rfl⟩
        · obtain ⟨_, hp, _⟩ := ws_fire_wait_inv hfire (cfg.consFullWaitEmission_event r by_ bx ko)
          rw [hp]
        · obtain ⟨hp, _⟩ := ws_fire_bump_word_add_inv hfire (cfg.consEmptyArriveEmission_event r by_ bx ko) rfl
          rw [hp]
      dsimp only; rw [hpend]
      rcases hcases with ⟨ko, hlt, rfl, rfl⟩ | ⟨ko, hlt, rfl, rfl⟩ <;>
        (simp only [consRem, Function.update_self, atPC]; omega)

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {cs₁ cs₂ : Schedule}
    (r1 : Run l s cs₁ t) (r2 : Run l t cs₂ u) : Run l s (cs₁ ++ cs₂) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

private theorem canComplete_of_wsInv {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {A B : Nat → Nat → ℝ} {init : DistState}
    (hinit : cfg.ValidGemmInit A B init) :
    ∀ n {sched : Schedule} {s : Config WsPC},
      Run (wsGemmLaunch cfg r) ((wsGemmLaunch cfg r).initial init) sched s →
      wsMeasure cfg s ≤ n →
      ∃ rest g, Run (wsGemmLaunch cfg r) s rest g ∧ Complete g
  | n, sched, s, hrun, hle => by
    have inv := wsInv_run hinit hrun
    cases hp : s.pending with
    | cons o restP =>
      -- Deliver head pending transfer
      obtain ⟨next, st⟩ := ws_step_deliver_any inv (pre := []) (post := restP) hp
      have hmeas : wsMeasure cfg next < wsMeasure cfg s := by
        generalize hch : Choice.delivery o.start = ch at st
        cases st with
        | @deliver pre' post' _ _ _ hout _ _ _ _ _ _ =>
          unfold wsMeasure
          have hp_len : (pre' ++ post').length < s.pending.length := by rw [hout]; simp
          have hpc_eq : ∀ (m' : DistState) (h' : List Occurrence) (p' : List Outstanding),
              ∀ p : Fin cfg.numM × Fin cfg.numN,
              prodRem cfg { mem := m', history := h', pending := p', pc := s.pc } p.1 p.2 +
              consRem cfg { mem := m', history := h', pending := p', pc := s.pc } p.1 p.2 =
              prodRem cfg s p.1 p.2 + consRem cfg s p.1 p.2 := fun _ _ _ _ => rfl
          dsimp only
          rw [List.map_congr_left (fun p _ => hpc_eq _ _ _ p)]
          omega
        | segment _ _ _ _ _ => cases hch
        | fire _ _ _ => cases hch
      have hrun' := run_append hrun (.cons st (.nil _))
      cases n with
      | zero => omega
      | succ m =>
        obtain ⟨rest, g, hr, hc⟩ := canComplete_of_wsInv hinit m hrun' (by omega)
        exact ⟨.delivery o.start :: rest, g, .cons st hr, hc⟩
    | nil =>
      -- No pending transfers: check if any CTA has an active actor
      by_cases hact : ∃ p ∈ allCtas cfg,
          s.pc (cfg.prodActor p.1 p.2) ≠ none ∨ s.pc (cfg.consActor p.1 p.2) ≠ none
      · obtain ⟨⟨by_, bx⟩, _, hne⟩ := hact
        -- Find a progress step on CTA (by_, bx)!
        have hstep_cta : ∃ ch next, step (wsGemmLaunch cfg r) s ch next ∧ wsMeasure cfg next < wsMeasure cfg s := by
          -- Try consumer first if active
          cases hc : s.pc (cfg.consActor by_ bx) with
          | some cur =>
            cases cur with
            | ready pc =>
              obtain ⟨next, st⟩ := ws_step_ready_cons hrun inv hc
              exact ⟨_, next, st, consRem_step_lt inv st⟩
            | waiting h tl cont =>
              rcases ws_step_or_blocked_cons hrun inv hc with ⟨next, st⟩ | ⟨_, _, ko, hlt, rfl, hblk⟩
              · exact ⟨_, next, st, consRem_step_lt inv st⟩
              · -- Consumer blocked on consFullWait ko with s.pending = []: producer MUST be able to step!
                have hAI_eq : tmaADeliv cfg s by_ bx (cfg.slot ko) = tmaAIssued cfg s by_ bx (cfg.slot ko) := by
                  have := inv.pendACount by_ bx (cfg.slot ko); rw [hp] at this; simp at this; exact this
                have hBI_eq : tmaBDeliv cfg s by_ bx (cfg.slot ko) = tmaBIssued cfg s by_ bx (cfg.slot ko) := by
                  have := inv.pendBCount by_ bx (cfg.slot ko); rw [hp] at this; simp at this; exact this
                have hpArr_lt : pArr cfg s by_ bx (cfg.slot ko) < ko / cfg.stages + 1 := by
                  by_contra hge
                  have h1 : ko / cfg.stages + 1 ≤ pArr cfg s by_ bx (cfg.slot ko) := by omega
                  have h2 := pArr_le_tmaBIssued s by_ bx (cfg.slot ko)
                  have h3 := tmaBIssued_le_tmaAIssued inv.cursor by_ bx (cfg.slot ko)
                  unfold valFull GemmConfig.fullWeight at hblk
                  have hm1 : (ko / cfg.stages + 1) * cfg.bytesA ≤ tmaADeliv cfg s by_ bx (cfg.slot ko) * cfg.bytesA :=
                    Nat.mul_le_mul_right _ (by omega)
                  have hm2 : (ko / cfg.stages + 1) * cfg.bytesB ≤ tmaBDeliv cfg s by_ bx (cfg.slot ko) * cfg.bytesB :=
                    Nat.mul_le_mul_right _ (by omega)
                  have hm3 : (ko / cfg.stages + 1) * (1 + cfg.bytesA + cfg.bytesB) =
                      (ko / cfg.stages + 1) + (ko / cfg.stages + 1) * cfg.bytesA + (ko / cfg.stages + 1) * cfg.bytesB := by ring
                  omega
                have hpIter_le : pIter cfg s by_ bx ≤ ko := by
                  by_contra hgt
                  have h1 := uses_mono_le cfg.stages_pos (by omega : ko + 1 ≤ pIter cfg s by_ bx) (cfg.slot ko)
                  rw [uses_succ_eq_s ko (cfg.slot ko), if_pos rfl, uses_slot ko (cfg.slot ko) rfl] at h1
                  unfold pArr at hpArr_lt; omega
                have hp_ne : s.pc (cfg.prodActor by_ bx) ≠ none := by
                  intro hpn; simp only [pIter, hpn] at hpIter_le; omega
                cases hp' : s.pc (cfg.prodActor by_ bx) with
                | none => exact absurd hp' hp_ne
                | some pcur =>
                  cases pcur with
                  | ready ppc =>
                    obtain ⟨next, st⟩ := ws_step_ready_prod hp'
                    exact ⟨_, next, st, prodRem_step_lt inv st⟩
                  | waiting ph ptl pcont =>
                    rcases ws_step_or_blocked_prod hrun inv hp' with ⟨next, st⟩ | ⟨_, _, pko, _, hph, hpblk⟩
                    · exact ⟨_, next, st, prodRem_step_lt inv st⟩
                    · -- Impossible! pko = pIter ≤ ko = cIter, so valEmpty ≥ pko / stages!
                      exfalso
                      have hpcur := inv.cursor.2.1 by_ bx; rw [hp'] at hpcur
                      obtain ⟨rfl, hpcases⟩ := hpcur
                      have hpko_eq : pIter cfg s by_ bx = pko := by
                        rcases hpcases with ⟨k0, _, he, rfl⟩ | ⟨k0, _, he, rfl⟩ | ⟨k0, _, he, rfl⟩ | ⟨k0, _, he, rfl⟩
                        · have hev := congrArg Emission.event (hph.symm.trans he)
                          rw [cfg.prodEmptyWaitEmission_event, cfg.prodEmptyWaitEmission_event] at hev
                          unfold GemmConfig.prodEmptyWaitEvent at hev
                          injection hev with hcnt _ hthr _
                          injection hcnt with hbar
                          have ⟨_, _, hsl⟩ := cfg.emptyBar_inj hbar
                          have hdiv : pko / cfg.stages = k0 / cfg.stages := by simpa [GemmConfig.emptyWeight] using hthr
                          have hk : pko = k0 := by
                            have e1 := slot_mul_eq (cfg := cfg) pko
                            have e2 := slot_mul_eq (cfg := cfg) k0
                            rw [hsl, hdiv] at e1; omega
                          simp [pIter, hp', hk]
                        · have hev := congrArg Emission.event (hph.symm.trans he)
                          rw [cfg.prodEmptyWaitEmission_event, cfg.prodTmaAEmission_event] at hev; cases hev
                        · have hev := congrArg Emission.event (hph.symm.trans he)
                          rw [cfg.prodEmptyWaitEmission_event, cfg.prodTmaBEmission_event] at hev; cases hev
                        · have hev := congrArg Emission.event (hph.symm.trans he)
                          rw [cfg.prodEmptyWaitEmission_event, cfg.prodFullArriveEmission_event] at hev; cases hev
                      have hci : cIter cfg s by_ bx = ko := by
                        have hccur := inv.cursor.2.2 by_ bx; rw [hc] at hccur
                        obtain ⟨_, hccases⟩ := hccur
                        rcases hccases with ⟨k0, _, he, rfl⟩ | ⟨k0, _, he, rfl⟩
                        · have hev := congrArg Emission.event he
                          rw [cfg.consFullWaitEmission_event, cfg.consFullWaitEmission_event] at hev
                          unfold GemmConfig.consFullWaitEvent at hev
                          injection hev with hcnt _ hthr _
                          injection hcnt with hbar
                          have ⟨_, _, hsl⟩ := cfg.fullBar_inj hbar
                          have hdiv : ko / cfg.stages = k0 / cfg.stages := by
                            have := Nat.eq_of_mul_eq_mul_right cfg.fullWeight_pos hthr; omega
                          have hk : ko = k0 := by
                            have e1 := slot_mul_eq (cfg := cfg) ko
                            have e2 := slot_mul_eq (cfg := cfg) k0
                            rw [hsl, hdiv] at e1; omega
                          simp [cIter, hc, hk]
                        · have hev := congrArg Emission.event he
                          rw [cfg.consFullWaitEmission_event, cfg.consEmptyArriveEmission_event] at hev; cases hev
                      have hge_e : pko / cfg.stages ≤ valEmpty cfg s by_ bx (cfg.slot pko) := by
                        unfold valEmpty cArr
                        rw [hci, ← uses_slot pko (cfg.slot pko) rfl]
                        exact uses_mono_le cfg.stages_pos (by omega) (cfg.slot pko)
                      omega
          | none =>
            -- Consumer is done (cIter = numK); so producer MUST be active and unblocked!
            have hp_ne : s.pc (cfg.prodActor by_ bx) ≠ none := hne.resolve_right (by simp [hc])
            cases hp' : s.pc (cfg.prodActor by_ bx) with
            | none => exact absurd hp' hp_ne
            | some pcur =>
              cases pcur with
              | ready ppc =>
                obtain ⟨next, st⟩ := ws_step_ready_prod hp'
                exact ⟨_, next, st, prodRem_step_lt inv st⟩
              | waiting ph ptl pcont =>
                rcases ws_step_or_blocked_prod hrun inv hp' with ⟨next, st⟩ | ⟨_, _, pko, hplt, _, hpblk⟩
                · exact ⟨_, next, st, prodRem_step_lt inv st⟩
                · exfalso
                  have hge_e : pko / cfg.stages ≤ valEmpty cfg s by_ bx (cfg.slot pko) := by
                    unfold valEmpty cArr
                    have hci : cIter cfg s by_ bx = cfg.numK := by simp [cIter, hc]
                    rw [hci, ← uses_slot pko (cfg.slot pko) rfl]
                    exact uses_mono_le cfg.stages_pos (Nat.le_of_lt hplt) (cfg.slot pko)
                  omega
        obtain ⟨ch, next, st, hmeas⟩ := hstep_cta
        have hrun' := run_append hrun (.cons st (.nil _))
        cases n with
        | zero => omega
        | succ m =>
          obtain ⟨rest, g, hr, hc⟩ := canComplete_of_wsInv hinit m hrun' (by omega)
          exact ⟨ch :: rest, g, .cons st hr, hc⟩
      · -- No pending transfers and no active CTA actors → Complete!
        push Not at hact
        refine ⟨[], s, .nil _, ?_, fun o ho => by rw [hp] at ho; cases ho⟩
        intro a
        by_cases ha : ∃ by_ bx, a = cfg.prodActor by_ bx ∨ a = cfg.consActor by_ bx
        · obtain ⟨by_, bx, rfl | rfl⟩ := ha
          · exact (hact (by_, bx) (mem_allCtas cfg by_ bx)).1
          · exact (hact (by_, bx) (mem_allCtas cfg by_ bx)).2
        · push Not at ha; exact inv.cursor.1 a ha

/-- **Deadlock Freedom (`CanCompleteFromEveryPrefix`) of `wsGemmLaunch` (all `stages ≥ 1`, no C3).** -/
theorem wsGemmLaunch_canCompleteFromEveryPrefix {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {A B : Nat → Nat → ℝ} {init : DistState}
    (hinit : cfg.ValidGemmInit A B init) :
    CanCompleteFromEveryPrefix (wsGemmLaunch cfg r) init :=
  fun _ f hrun => canComplete_of_wsInv hinit (wsMeasure cfg f) hrun (Nat.le_refl _)

/-- **Completion (`Completes`) of `wsGemmLaunch` (all `stages ≥ 1`, no C3).** -/
theorem wsGemmLaunch_completes {cfg : GemmConfig}
    {r : Assumption.tilelang_barrier_phase_reading} {A B : Nat → Nat → ℝ} {init : DistState}
    (hinit : cfg.ValidGemmInit A B init) :
    Completes (wsGemmLaunch cfg r) init := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    wsGemmLaunch_canCompleteFromEveryPrefix hinit [] ((wsGemmLaunch cfg r).initial init) (.nil _)
  exact ⟨sched, final, hrun, hcomp, wsGemmLaunch_drf hinit sched final hrun⟩

end WarpSpecialized
end VeriTile.Bench.Equiv.GemmWarpSpecialized
