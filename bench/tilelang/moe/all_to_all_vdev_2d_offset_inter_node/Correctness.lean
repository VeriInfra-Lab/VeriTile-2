import bench.tilelang.moe.all_to_all_vdev_2d_offset_inter_node.Step

/-!
# K-M.21 (#286): TileScale `all_to_all_vdev_2d_offset_inter_node` — Universal S4 + S7 Correctness

Proves the complete universal S4 + S7 correctness bundle for `tsLaunch hasInputOff p w` across
**both** `hasInputOff = false` (dynamic Phase 1 `in_offsets` scan) and `hasInputOff = true`
(caller-supplied `in_offsets`), arbitrary valid `p : Params` (`p.FitsRelay`, `0 < p.H`), arbitrary
`w : CellWrites`, and every initial state satisfying `TSPre hasInputOff p init`:
1. `ts_drf`: Data-race freedom (`DRF (tsLaunch hasInputOff p w) init`) on every reachable prefix,
   using only same-CTA program order and CUDA `ReadsFrom` + `SyncEdge.hb_of_readsFrom` on
   `ts_grid_flags` (`.gpu` release/acquire), `ts_meta_flags` / `ts_relay_flags` / `ts_fwd_flags` /
   `ts_comp_flags` (`.sys` release/acquire) — zero `CountingEdge`s.
2. `ts_noFault` and `ts_safe`: Absence of `Fault` on every reachable configuration, hence
   `Safe (tsLaunch hasInputOff p w) init`.
3. `ts_canComplete` and `ts_completes`: Every reachable finite prefix extends to a complete,
   race-free run (`CanCompleteFromEveryPrefix` and `Completes`).
4. `ts_post` and `ts_implementsAll`: Every complete run satisfies `TSPost hasInputOff p init final`
   (P8 `ExactCountsAgree 0 p` / `ExactOffsetsAgree 0 p`, exact `per_node_offsets` / `in_offsets`,
   exact Hop-1 `transfer_buffer` / Hop-2 `fwd_buffer` / physical `output` delivery, signed S7
   `AllToAllV p.compactLayout`, terminal flags `= 1`, and exterior frame preservation).
5. `ts_unique_outputs` and `ts_correct`: Uniqueness of every observable cell across all complete
   schedules, bundled with the exact closed-form step bound `ts_step_bound`.
-/

namespace VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode

open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch

attribute [local instance] Classical.propDecidable

local macro "reg_ne_elim" h:ident : tactic =>
  `(tactic| (
    exfalso
    have hreg := congrArg Addr.region $h
    simp only [inSplitsCell, inOffCell, perNodeOffCell, outSplitsCell, outOffCell,
      exactRecvSplitsCell, exactRecvOffsetsCell, tsRelaySplitsCell, tsRelayOffsetsCell,
      Params.relayDataCell, relayCell, Params.recvDataCell, recvCell,
      Params.outputDataCell, outputCell, inputCell,
      tsMetaFlagCell, tsRelayFlagCell, tsFwdFlagCell, tsGridFlagCell, tsCompFlagCell] at hreg
    exact absurd hreg (by decide)))

/-! ## 1. Address injectivity & unified HB helpers -/

private theorem exactRecvSplitsCell_inj0 {d₁ s₁ d₂ s₂ : Fin 4}
    (h : exactRecvSplitsCell 0 d₁ s₁ = exactRecvSplitsCell 0 d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [exactRecvSplitsCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext (by omega)⟩

private theorem exactRecvOffsetsCell_inj0 {d₁ s₁ d₂ s₂ : Fin 4}
    (h : exactRecvOffsetsCell 0 d₁ s₁ = exactRecvOffsetsCell 0 d₂ s₂) : d₁ = d₂ ∧ s₁ = s₂ := by
  simp only [exactRecvOffsetsCell, Addr.mk.injEq, Space.global.injEq] at h
  exact ⟨Fin.ext h.1, Fin.ext (by omega)⟩

private theorem hb_po {hasInputOff : Bool} {p : Params} {w : CellWrites} {h : History}
    {addr : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hlt : i < j) (hx : h[i]? = some x) (hy : h[j]? = some y)
    (hpx : x.program? = some a) (hpy : y.program? = some a) :
    HB (tsLaunch hasInputOff p w) h addr i j :=
  .single ⟨x, y, hx, hy, hlt, Or.inl ⟨a, hpx, hpy⟩⟩

/-- Unified release-acquire `HB` edge across any of the 5 TileScale flag regions, using
`inv.flagWriteUnique` for `ReadsFrom` and `SyncEdge.hb_of_readsFrom` (zero `CountingEdge`s). -/
private theorem hb_flag_rf {hasInputOff : Bool} {p : Params} {w : CellWrites} {init : DistState}
    {g : GhostMap} {c : Config TSPC} (inv : InvAt hasInputOff p w init g c)
    {addr flag : Addr} {sc : Scope} {aRel aAcq : Agent} {iR iW : Nat}
    (hfr : isFlagRegion flag.region = Bool.true)
    (hlt : iR < iW)
    (hR : c.history[iR]? = some (.issued aRel ⟨aRel, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩))
    (hW : c.history[iW]? = some (.issued aAcq ⟨aAcq, .wait (.word flag) .eq 1 (.atomic sc .acquire), .noValue⟩))
    (hcov : sc.covers aRel aAcq ∧ sc.covers aAcq aRel) :
    HB (tsLaunch hasInputOff p w) c.history addr iR iW := by
  have hSync : SyncEdge (tsLaunch hasInputOff p w).reach addr
      (aRel, .access .store flag (.atomic sc .release))
      (aAcq, .wait (.word flag) .eq 1 (.atomic sc .acquire)) :=
    ⟨.word flag, .atomic sc .release, .atomic sc .acquire,
      by simp [Event.releaseOf?, AccessKind.writes],
      by simp [Event.acquireOf?],
      ⟨rfl, rfl, hcov.1, hcov.1⟩⟩
  have hRF : ReadsFrom c.history iR iW (.word flag) := by
    refine ⟨hlt, fun k x hk1 _ hget ak m hacc hwr => ?_, by simp [Counter.IsBarrier]⟩
    have hEq := inv.flagWriteUnique iR k _ x flag .store (.atomic sc .release) ak m
      hR hget (by simp [Occurrence.access, Event.accesses]) hacc rfl hwr hfr
    omega
  exact hSync.hb_of_readsFrom (m := .atomic sc .release)
    (by simp [hR, Occurrence.event?])
    (by simp [hW, Occurrence.event?])
    (by simp [Event.releaseOf?, AccessKind.writes]) hRF

private theorem write_lt_flag_rel {h : History} {i iR : Nat} {x : Occurrence}
    {addr flag : Addr} {sc : Scope} {aRel : Agent}
    (hx : h[i]? = some x) (hacc : x.access addr .store .plain)
    (hnoRel : ∀ k < i, h[k]? ≠ some (.issued aRel ⟨aRel, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩))
    (hR : h[iR]? = some (.issued aRel ⟨aRel, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩)) :
    i < iR := by
  by_contra hge
  rcases Nat.lt_or_eq_of_le (show iR ≤ i by omega) with hlt | rfl
  · exact hnoRel iR hlt hR
  · rw [hR] at hx; cases hx
    simp [Occurrence.access, Event.accesses] at hacc

private theorem hb_plain_via_flag {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC} (inv : InvAt hasInputOff p w init g c)
    {addr flag : Addr} {sc : Scope} {aRel aAcq : Agent} {i j iR iW : Nat} {x y : Occurrence}
    (hfr : isFlagRegion flag.region = Bool.true)
    (hx : c.history[i]? = some x) (hy : c.history[j]? = some y)
    (hax : x.access addr .store .plain)
    (hpx : x.program? = some aRel) (hpy : y.program? = some aAcq)
    (hnoRel : ∀ k < i, c.history[k]? ≠ some (.issued aRel ⟨aRel, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩))
    (hRW : iR < iW) (hWj : iW < j)
    (hR : c.history[iR]? = some (.issued aRel ⟨aRel, .access .store flag (.atomic sc .release), .store (.of .nat 1)⟩))
    (hW : c.history[iW]? = some (.issued aAcq ⟨aAcq, .wait (.word flag) .eq 1 (.atomic sc .acquire), .noValue⟩))
    (hcov : sc.covers aRel aAcq ∧ sc.covers aAcq aRel) :
    HB (tsLaunch hasInputOff p w) c.history addr i j := by
  have hiR : i < iR := write_lt_flag_rel hx hax hnoRel hR
  have h1 : HB (tsLaunch hasInputOff p w) c.history addr i iR :=
    hb_po hiR hx hR hpx rfl
  have h2 : HB (tsLaunch hasInputOff p w) c.history addr iR iW :=
    hb_flag_rf inv hfr hRW hR hW hcov
  have h3 : HB (tsLaunch hasInputOff p w) c.history addr iW j :=
    hb_po hWj hW hy rfl hpy
  exact h1.trans (h2.trans h3)

/-! ## 2. Universal Data-Race Freedom (`ts_drf`) — O(12) bucket dispatch -/

/-- Pure region-bucket classifier on `Addr`: partitions all touched regions into 12 disjoint
buckets so `ts_drf` inspects each bucket independently (12 linear cases instead of 19×19). -/
private def addrBucket (addr : Addr) : Nat :=
  match addr.region.name with
  | "in_splits" | "input" => 0
  | "ts_meta_flags" | "ts_comp_flags" | "ts_relay_flags" | "ts_fwd_flags" => 1
  | "ts_grid_flags" => 2
  | "per_node_offsets" => 3
  | "in_offsets" => 4
  | "recv_splits_offsets" => if addr.offset < 4 then 5 else 6
  | "ts_relay_splits" | "ts_relay_offsets" => 7
  | "transfer_buffer" => 8
  | "out_splits" | "out_offsets" => 9
  | "fwd_buffer" => 10
  | "output" => 11
  | _ => 12

private theorem orSkip3 {A B C D : Prop} (h : D) : A ∨ B ∨ C ∨ D :=
  Or.inr (Or.inr (Or.inr h))

/-- Each `AccessTag` constructor uniquely pins `addrBucket addr` (or `(hasInputOff = true ∧ 4)`
for `readOnly`), pruning every cross-bucket case in 1 line. -/
private theorem tag_bucket_eq {hasInputOff : Bool} {p : Params} {h : History} {i : Nat}
    {occ : Occurrence} {addr : Addr} {ak : AccessKind} {m : Mode}
    (t : AccessTag hasInputOff p h i occ addr ak m) :
    (addrBucket addr = 0 ∧ ak = .load) ∨
    (addrBucket addr = 1 ∧ m = .atomic .sys (if ak.writes then .release else .acquire)) ∨
    (addrBucket addr = 2 ∧ ∃ r ph pid, addr = tsGridFlagCell r ph pid ∧
      occ.owner.rankOf = r.val ∧ m = .atomic .gpu (if ak.writes then .release else .acquire)) ∨
    (addrBucket addr = 3 ∧
      ((∃ r d, addr = perNodeOffCell r d ∧ occ.program? = some (tsCta r 0) ∧ ak = .store ∧ m = .plain ∧
        ∀ j < i, h[j]? ≠ some (.issued (tsCta r 0) (gridRelEmit r 0 0))) ∨
       (∃ r d pid, addr = perNodeOffCell r d ∧ occ.program? = some (tsCta r pid) ∧ ak = .load ∧
        ((pid = 0 ∧ ∃ iR < i, h[iR]? = some (.issued (tsCta r 0) (gridRelEmit r 0 0))) ∨
         (pid = 1 ∧ ∃ iR iW, iR < iW ∧ iW < i ∧
           h[iR]? = some (.issued (tsCta r 0) (gridRelEmit r 0 0)) ∧
           h[iW]? = some (.issued (tsCta r 1) (gridWaitEmit r 0 1))))))) ∨
    (addrBucket addr = 4 ∧
      ((hasInputOff = Bool.true ∧ ak = .load) ∨
       (hasInputOff = Bool.false ∧ ∃ r d, addr = inOffCell r d ∧ occ.program? = some (tsCta r 0) ∧ ak = .store ∧ m = .plain ∧
        ∀ j < i, h[j]? ≠ some (.issued (tsCta r 0) (gridRelEmit r 0 0))) ∨
       (hasInputOff = Bool.false ∧ ∃ r d, addr = inOffCell r d ∧ occ.program? = some (tsCta r 1) ∧ ak = .load ∧
        ∃ iR iW, iR < iW ∧ iW < i ∧
          h[iR]? = some (.issued (tsCta r 0) (gridRelEmit r 0 0)) ∧
          h[iW]? = some (.issued (tsCta r 1) (gridWaitEmit r 0 1))))) ∨
    (addrBucket addr = 5 ∧
      ((∃ d s, addr = exactRecvSplitsCell 0 d s ∧ occ.program? = some (tsCta s 0) ∧ ak = .store ∧ m = .plain ∧
        ∀ j < i, h[j]? ≠ some (.issued (tsCta s 0) (metaRelEmit s d))) ∨
       (∃ d s, addr = exactRecvSplitsCell 0 d s ∧ occ.program? = some (tsCta d 0) ∧ ak = .load ∧
        ∃ iR iW, iR < iW ∧ iW < i ∧
          h[iR]? = some (.issued (tsCta s 0) (metaRelEmit s d)) ∧
          h[iW]? = some (.issued (tsCta d 0) (metaWaitEmit d s))))) ∨
    (addrBucket addr = 6 ∧
      ∃ d s, addr = exactRecvOffsetsCell 0 d s ∧ occ.program? = some (tsCta s 0)) ∨
    (addrBucket addr = 7 ∧
      ((∃ rl sn lr, (addr = tsRelaySplitsCell rl sn lr ∨ addr = tsRelayOffsetsCell rl sn lr) ∧
        occ.program? = some (tsCta (rankOf sn (localRankOf rl)) 1) ∧ ak = .store ∧ m = .plain ∧
        ∀ j < i, h[j]? ≠ some (.issued (tsCta (rankOf sn (localRankOf rl)) 1)
          (relayRelEmit (rankOf sn (localRankOf rl)) (nodeOf rl)))) ∨
       (∃ rl sn lr, (addr = tsRelaySplitsCell rl sn lr ∨ addr = tsRelayOffsetsCell rl sn lr) ∧
        occ.program? = some (tsCta rl 0) ∧ ak = .load ∧
        ∃ iR iW, iR < iW ∧ iW < i ∧
          h[iR]? = some (.issued (tsCta (rankOf sn (localRankOf rl)) 1)
            (relayRelEmit (rankOf sn (localRankOf rl)) (nodeOf rl))) ∧
          h[iW]? = some (.issued (tsCta rl 0) (relayWaitEmit rl sn))))) ∨
    (addrBucket addr = 8 ∧
      ((∃ s d k, k < p.count s d * p.H ∧ addr = p.relayDataCell 0 s d k ∧
        occ.program? = some (tsCta s 1) ∧ ak = .store ∧ m = .plain ∧
        ∀ j < i, h[j]? ≠ some (.issued (tsCta s 1) (relayRelEmit s (nodeOf d)))) ∨
       (∃ s d k, k < p.count s d * p.H ∧ addr = p.relayDataCell 0 s d k ∧
        occ.program? = some (tsCta (relayOf s (nodeOf d)) 0) ∧ ak = .load ∧
        ∃ iR iW, iR < iW ∧ iW < i ∧
          h[iR]? = some (.issued (tsCta s 1) (relayRelEmit s (nodeOf d))) ∧
          h[iW]? = some (.issued (tsCta (relayOf s (nodeOf d)) 0)
            (relayWaitEmit (relayOf s (nodeOf d)) (nodeOf s)))))) ∨
    (addrBucket addr = 9 ∧
      ((∃ d s, (addr = outSplitsCell d s ∨ addr = outOffCell d s) ∧
        occ.program? = some (tsCta d 0) ∧ ak = .store ∧ m = .plain ∧
        ∀ j < i, h[j]? ≠ some (.issued (tsCta d 0) (gridRelEmit d 1 0))) ∨
       (∃ d s pid, (addr = outSplitsCell d s ∨ addr = outOffCell d s) ∧
        occ.program? = some (tsCta d pid) ∧ ak = .load ∧
        ((pid = 0 ∧ ∃ iR < i, h[iR]? = some (.issued (tsCta d 0) (gridRelEmit d 1 0))) ∨
         (pid = 1 ∧ ∃ iR iW, iR < iW ∧ iW < i ∧
           h[iR]? = some (.issued (tsCta d 0) (gridRelEmit d 1 0)) ∧
           h[iW]? = some (.issued (tsCta d 1) (gridWaitEmit d 1 1))))))) ∨
    (addrBucket addr = 10 ∧
      ((∃ s d k, k < p.count s d * p.H ∧ addr = p.recvDataCell 0 s d k ∧
        occ.program? = some (tsCta (relayOf s (nodeOf d)) 0) ∧ ak = .store ∧ m = .plain ∧
        ∀ j < i, h[j]? ≠ some (.issued (tsCta (relayOf s (nodeOf d)) 0)
          (fwdRelEmit (relayOf s (nodeOf d)) (localRankOf d)))) ∨
       (∃ s d k, k < p.count s d * p.H ∧ addr = p.recvDataCell 0 s d k ∧
        occ.program? = some (tsCta d (localRankOf s)) ∧ ak = .load ∧
        ∃ iR iW, iR < iW ∧ iW < i ∧
          h[iR]? = some (.issued (tsCta (relayOf s (nodeOf d)) 0)
            (fwdRelEmit (relayOf s (nodeOf d)) (localRankOf d))) ∧
          h[iW]? = some (.issued (tsCta d (localRankOf s)) (fwdWaitEmit d (localRankOf s)))))) ∨
    (addrBucket addr = 11 ∧
      ∃ s d k, k < p.count s d * p.H ∧ addr = p.outputDataCell s d k ∧
        occ.program? = some (tsCta d (localRankOf s))) := by
  cases t with
  | readOnly ha hak _ =>
    rcases ha with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ | ⟨hio, _, _, rfl⟩
    · exact Or.inl ⟨rfl, hak⟩
    · exact Or.inl ⟨rfl, hak⟩
    · exact orSkip3 (Or.inr (Or.inl ⟨rfl, Or.inl ⟨hio, hak⟩⟩))
  | syncSys ha hm =>
    refine Or.inr (Or.inl ⟨?_, hm⟩)
    rcases ha with ⟨_, _, rfl | rfl⟩ | ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ <;> rfl
  | syncGrid r ph pid ha hown hm =>
    exact Or.inr (Or.inr (Or.inl ⟨by rw [ha]; rfl, r, ph, pid, ha, hown, hm⟩))
  | perNodeW r d ha hprog hak hm hno =>
    exact orSkip3 (Or.inl ⟨by rw [ha]; rfl, Or.inl ⟨r, d, ha, hprog, hak, hm, hno⟩⟩)
  | perNodeR r d pid ha hprog hak _ hord =>
    exact orSkip3 (Or.inl ⟨by rw [ha]; rfl, Or.inr ⟨r, d, pid, ha, hprog, hak, hord⟩⟩)
  | inOffW r d hio ha hprog hak hm hno =>
    exact orSkip3 (Or.inr (Or.inl ⟨by rw [ha]; rfl, Or.inr (Or.inl ⟨hio, r, d, ha, hprog, hak, hm, hno⟩)⟩))
  | inOffR r d hio ha hprog hak _ iR iW hRW hWi hR hW =>
    exact orSkip3 (Or.inr (Or.inl ⟨by rw [ha]; rfl, Or.inr (Or.inr ⟨hio, r, d, ha, hprog, hak, iR, iW, hRW, hWi, hR, hW⟩)⟩))
  | recvSplitW d s ha hprog hak hm hno =>
    exact orSkip3 (Or.inr (Or.inr (Or.inl ⟨by rw [ha]; simp [addrBucket, exactRecvSplitsCell, s.isLt], Or.inl ⟨d, s, ha, hprog, hak, hm, hno⟩⟩)))
  | recvSplitR d s ha hprog hak _ iR iW hRW hWi hR hW =>
    exact orSkip3 (Or.inr (Or.inr (Or.inl ⟨by rw [ha]; simp [addrBucket, exactRecvSplitsCell, s.isLt], Or.inr ⟨d, s, ha, hprog, hak, iR, iW, hRW, hWi, hR, hW⟩⟩)))
  | recvOffW d s ha hprog _ _ =>
    exact orSkip3 (orSkip3 (Or.inl ⟨by rw [ha]; simp [addrBucket, exactRecvOffsetsCell], d, s, ha, hprog⟩))
  | relayDescW rl sn lr ha hprog hak hm hno =>
    exact orSkip3 (orSkip3 (Or.inr (Or.inl ⟨by rcases ha with rfl | rfl <;> rfl, Or.inl ⟨rl, sn, lr, ha, hprog, hak, hm, hno⟩⟩)))
  | relayDescR rl sn lr ha hprog hak _ iR iW hRW hWi hR hW =>
    exact orSkip3 (orSkip3 (Or.inr (Or.inl ⟨by rcases ha with rfl | rfl <;> rfl, Or.inr ⟨rl, sn, lr, ha, hprog, hak, iR, iW, hRW, hWi, hR, hW⟩⟩)))
  | relayDataW s d k hk ha hprog hak hm hno =>
    exact orSkip3 (orSkip3 (Or.inr (Or.inr (Or.inl ⟨by rw [ha]; rfl, Or.inl ⟨s, d, k, hk, ha, hprog, hak, hm, hno⟩⟩))))
  | relayDataR s d k hk ha hprog hak _ iR iW hRW hWi hR hW =>
    exact orSkip3 (orSkip3 (Or.inr (Or.inr (Or.inl ⟨by rw [ha]; rfl, Or.inr ⟨s, d, k, hk, ha, hprog, hak, iR, iW, hRW, hWi, hR, hW⟩⟩))))
  | outMetaW d s ha hprog hak hm hno =>
    exact orSkip3 (orSkip3 (orSkip3 (Or.inl ⟨by rcases ha with rfl | rfl <;> rfl, Or.inl ⟨d, s, ha, hprog, hak, hm, hno⟩⟩)))
  | outMetaR d s pid ha hprog hak _ hord =>
    exact orSkip3 (orSkip3 (orSkip3 (Or.inl ⟨by rcases ha with rfl | rfl <;> rfl, Or.inr ⟨d, s, pid, ha, hprog, hak, hord⟩⟩)))
  | fwdDataW s d k hk ha hprog hak hm hno =>
    exact orSkip3 (orSkip3 (orSkip3 (Or.inr (Or.inl ⟨by rw [ha]; rfl, Or.inl ⟨s, d, k, hk, ha, hprog, hak, hm, hno⟩⟩))))
  | fwdDataR s d k hk ha hprog hak _ iR iW hRW hWi hR hW =>
    exact orSkip3 (orSkip3 (orSkip3 (Or.inr (Or.inl ⟨by rw [ha]; rfl, Or.inr ⟨s, d, k, hk, ha, hprog, hak, iR, iW, hRW, hWi, hR, hW⟩⟩))))
  | outDataW s d k hk ha hprog _ _ =>
    exact orSkip3 (orSkip3 (orSkip3 (Or.inr (Or.inr ⟨by rw [ha]; rfl, s, d, k, hk, ha, hprog⟩))))

/-- Universal Data-Race Freedom (`DRF`) of `tsLaunch hasInputOff p w` for BOTH `hasInputOff = false`
and `hasInputOff = true`, arbitrary `p` (`FitsRelay`, `0 < p.H`), arbitrary `w`, and `TSPre`. -/
theorem ts_drf (hasInputOff : Bool) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState}
    (hpre : TSPre hasInputOff p init) :
    DRF (tsLaunch hasInputOff p w) init := by
  intro sched f run
  obtain ⟨g, inv, _⟩ := InvAt.of_run hfits hH hpre run
  rintro ⟨i, j, x, y, addr, k1, k2, m1, m2, hij, hx, hy, hax, hay, hwr, hnotAt, hnotHB⟩
  have b1 := tag_bucket_eq (inv.tags i x addr k1 m1 hx hax)
  have b2 := tag_bucket_eq (inv.tags j y addr k2 m2 hy hay)
  -- Strip mismatched buckets in O(12) linear steps
  rcases b1 with ⟨hb1, c1⟩ | ⟨hb1, c1⟩ | ⟨hb1, c1⟩ | ⟨hb1, c1⟩ | ⟨hb1, c1⟩ | ⟨hb1, c1⟩ |
                 ⟨hb1, c1⟩ | ⟨hb1, c1⟩ | ⟨hb1, c1⟩ | ⟨hb1, c1⟩ | ⟨hb1, c1⟩ | ⟨hb1, c1⟩
  · -- Bucket 0: read-only (`in_splits`, `input`)
    rcases b2 with ⟨_, c2⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ |
                   ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩
    · subst c1; subst c2; simp [AccessKind.writes] at hwr
    all_goals omega
  · -- Bucket 1: `.sys` flags
    rcases b2 with ⟨hb2, _⟩ | ⟨_, c2⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ |
                   ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩
    · omega
    · subst c1; subst c2; exact hnotAt ⟨trivial, trivial⟩
    all_goals omega
  · -- Bucket 2: `.gpu` grid flags
    rcases b2 with ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨_, c2⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ |
                   ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩
    · omega
    · omega
    · obtain ⟨r1, _, _, ha1, hown1, hm1⟩ := c1
      obtain ⟨r2, _, _, ha2, hown2, hm2⟩ := c2
      subst hm1; subst hm2
      have hrEq : r1 = r2 := (tsGridFlagCell_inj (ha1.symm.trans ha2)).1
      subst hrEq
      exact hnotAt ⟨hown1.trans hown2.symm, hown1.trans hown2.symm⟩
    all_goals omega
  · -- Bucket 3: `per_node_offsets`
    rcases b2 with ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨_, c2⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ |
                   ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩
    · omega
    · omega
    · omega
    · rcases c1 with ⟨r1, d1, ha1, hp1, hk1, hm1, hno1⟩ | ⟨r1, d1, _, ha1, _, hk1, hord1⟩
      · subst hk1; subst hm1
        rcases c2 with ⟨r2, d2, ha2, hp2, _, _, _⟩ | ⟨r2, d2, _, ha2, hp2, _, hord2⟩
        · obtain ⟨rfl, rfl⟩ := perNodeOffCell_inj' (ha1.symm.trans ha2)
          exact hnotHB (hb_po hij hx hy hp1 hp2)
        · obtain ⟨rfl, rfl⟩ := perNodeOffCell_inj' (ha1.symm.trans ha2)
          rcases hord2 with ⟨rfl, _, _, _⟩ | ⟨rfl, iR, iW, hRW, hWj, hR, hW⟩
          · exact hnotHB (hb_po hij hx hy hp1 hp2)
          · exact hnotHB (hb_plain_via_flag inv (flag := tsGridFlagCell r1 0 0) (sc := .gpu) rfl
              hx hy hax hp1 hp2 hno1 hRW hWj hR hW ⟨rfl, rfl⟩)
      · rcases c2 with ⟨r2, d2, ha2, _, _, _, hno2⟩ | ⟨_, _, _, _, _, hk2, _⟩
        · obtain ⟨rfl, rfl⟩ := perNodeOffCell_inj' (ha1.symm.trans ha2)
          rcases hord1 with ⟨_, iR, hRi, hR⟩ | ⟨_, iR, _, hRW, hWi, hR, _⟩
          · exact hno2 iR (by omega) hR
          · exact hno2 iR (by omega) hR
        · subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    all_goals omega
  · -- Bucket 4: `in_offsets`
    rcases b2 with ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨_, c2⟩ | ⟨hb2, _⟩ |
                   ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩
    · omega
    · omega
    · omega
    · omega
    · rcases c1 with ⟨hio1, hk1⟩ | ⟨hio1, r1, d1, ha1, hp1, hk1, hm1, hno1⟩ | ⟨_, r1, d1, ha1, _, hk1, iR, _, hRW, hWi, hR, _⟩
      · rcases c2 with ⟨_, hk2⟩ | ⟨hio2, _, _, _, _, _, _, _⟩ | ⟨_, _, _, _, _, hk2, _, _, _, _, _, _⟩
        · subst hk1; subst hk2; simp [AccessKind.writes] at hwr
        · rw [hio1] at hio2; cases hio2
        · subst hk1; subst hk2; simp [AccessKind.writes] at hwr
      · subst hk1; subst hm1
        rcases c2 with ⟨hio2, _⟩ | ⟨_, r2, d2, ha2, hp2, _, _, _⟩ | ⟨_, r2, d2, ha2, hp2, _, iR, iW, hRW, hWj, hR, hW⟩
        · rw [hio1] at hio2; cases hio2
        · obtain ⟨rfl, rfl⟩ := inOffCell_inj' (ha1.symm.trans ha2)
          exact hnotHB (hb_po hij hx hy hp1 hp2)
        · obtain ⟨rfl, rfl⟩ := inOffCell_inj' (ha1.symm.trans ha2)
          exact hnotHB (hb_plain_via_flag inv (flag := tsGridFlagCell r1 0 0) (sc := .gpu) rfl
            hx hy hax hp1 hp2 hno1 hRW hWj hR hW ⟨rfl, rfl⟩)
      · rcases c2 with ⟨_, hk2⟩ | ⟨_, r2, d2, ha2, _, _, _, hno2⟩ | ⟨_, _, _, _, _, hk2, _, _, _, _, _, _⟩
        · subst hk1; subst hk2; simp [AccessKind.writes] at hwr
        · obtain ⟨rfl, rfl⟩ := inOffCell_inj' (ha1.symm.trans ha2)
          exact hno2 iR (by omega) hR
        · subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    all_goals omega
  · -- Bucket 5: `recv_splits_offsets` splits (`offset < 4`)
    rcases b2 with ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨_, c2⟩ |
                   ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩
    · omega
    · omega
    · omega
    · omega
    · omega
    · rcases c1 with ⟨d1, s1, ha1, hp1, hk1, hm1, hno1⟩ | ⟨d1, s1, ha1, _, hk1, iR, _, hRW, hWi, hR, _⟩
      · subst hk1; subst hm1
        rcases c2 with ⟨d2, s2, ha2, hp2, _, _, _⟩ | ⟨d2, s2, ha2, hp2, _, iR, iW, hRW, hWj, hR, hW⟩
        · obtain ⟨rfl, rfl⟩ := exactRecvSplitsCell_inj0 (ha1.symm.trans ha2)
          exact hnotHB (hb_po hij hx hy hp1 hp2)
        · obtain ⟨rfl, rfl⟩ := exactRecvSplitsCell_inj0 (ha1.symm.trans ha2)
          exact hnotHB (hb_plain_via_flag inv (flag := tsMetaFlagCell d1 s1) (sc := .sys) rfl
            hx hy hax hp1 hp2 hno1 hRW hWj hR hW ⟨trivial, trivial⟩)
      · rcases c2 with ⟨d2, s2, ha2, _, _, _, hno2⟩ | ⟨_, _, _, _, hk2, _, _, _, _, _, _⟩
        · obtain ⟨rfl, rfl⟩ := exactRecvSplitsCell_inj0 (ha1.symm.trans ha2)
          exact hno2 iR (by omega) hR
        · subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    all_goals omega
  · -- Bucket 6: `recv_splits_offsets` offsets (`4 ≤ offset`)
    rcases b2 with ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ |
                   ⟨_, c2⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · obtain ⟨d1, s1, ha1, hp1⟩ := c1
      obtain ⟨d2, s2, ha2, hp2⟩ := c2
      obtain ⟨rfl, rfl⟩ := exactRecvOffsetsCell_inj0 (ha1.symm.trans ha2)
      exact hnotHB (hb_po hij hx hy hp1 hp2)
    all_goals omega
  · -- Bucket 7: C10 relay descriptors (`ts_relay_splits`, `ts_relay_offsets`)
    rcases b2 with ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ |
                   ⟨hb2, _⟩ | ⟨_, c2⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · rcases c1 with ⟨rl1, sn1, lr1, ha1, hp1, hk1, hm1, hno1⟩ | ⟨rl1, sn1, lr1, ha1, _, hk1, iR, _, hRW, hWi, hR, _⟩
      · subst hk1; subst hm1
        rcases c2 with ⟨rl2, sn2, lr2, ha2, hp2, _, _, _⟩ | ⟨rl2, sn2, lr2, ha2, hp2, _, iR, iW, hRW, hWj, hR, hW⟩
        · have hEq : rl1 = rl2 ∧ sn1 = sn2 ∧ lr1 = lr2 := by
            rcases ha1 with rfl | rfl <;> rcases ha2 with h2 | h2
            · exact tsRelaySplitsCell_inj h2
            · reg_ne_elim h2
            · reg_ne_elim h2
            · exact tsRelayOffsetsCell_inj h2
          obtain ⟨rfl, rfl, rfl⟩ := hEq
          exact hnotHB (hb_po hij hx hy hp1 hp2)
        · have hEq : rl1 = rl2 ∧ sn1 = sn2 ∧ lr1 = lr2 := by
            rcases ha1 with rfl | rfl <;> rcases ha2 with h2 | h2
            · exact tsRelaySplitsCell_inj h2
            · reg_ne_elim h2
            · reg_ne_elim h2
            · exact tsRelayOffsetsCell_inj h2
          obtain ⟨rfl, rfl, rfl⟩ := hEq
          have hrl : relayOf (rankOf sn1 (localRankOf rl1)) (nodeOf rl1) = rl1 := by
            simp [relayOf, rankOf_node_local]
          have hsn : nodeOf (rankOf sn1 (localRankOf rl1)) = sn1 := nodeOf_rankOf _ _
          simp only [relayRelEmit, hrl, hsn] at hno1 hR
          exact hnotHB (hb_plain_via_flag inv (flag := tsRelayFlagCell rl1 sn1) (sc := .sys) rfl
            hx hy hax hp1 hp2 hno1 hRW hWj hR hW ⟨trivial, trivial⟩)
      · rcases c2 with ⟨rl2, sn2, lr2, ha2, _, _, _, hno2⟩ | ⟨_, _, _, _, _, hk2, _, _, _, _, _, _⟩
        · have hEq : rl1 = rl2 ∧ sn1 = sn2 ∧ lr1 = lr2 := by
            rcases ha1 with rfl | rfl <;> rcases ha2 with h2 | h2
            · exact tsRelaySplitsCell_inj h2
            · reg_ne_elim h2
            · reg_ne_elim h2
            · exact tsRelayOffsetsCell_inj h2
          obtain ⟨rfl, rfl, rfl⟩ := hEq
          exact hno2 iR (by omega) hR
        · subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    all_goals omega
  · -- Bucket 8: Hop-1 `transfer_buffer`
    rcases b2 with ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ |
                   ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨_, c2⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · rcases c1 with ⟨s1, d1, k1, hk1, ha1, hp1, hk1a, hm1, hno1⟩ | ⟨s1, d1, k1, hk1, ha1, _, hk1a, iR, _, hRW, hWi, hR, _⟩
      · subst hk1a; subst hm1
        rcases c2 with ⟨s2, d2, k2, hk2, ha2, hp2, _, _, _⟩ | ⟨s2, d2, k2, hk2, ha2, hp2, _, iR, iW, hRW, hWj, hR, hW⟩
        · obtain ⟨_, rfl, rfl, rfl⟩ := p.relayDataCell_inj hfits hH hk1 hk2 (ha1.symm.trans ha2)
          exact hnotHB (hb_po hij hx hy hp1 hp2)
        · obtain ⟨_, rfl, rfl, rfl⟩ := p.relayDataCell_inj hfits hH hk1 hk2 (ha1.symm.trans ha2)
          exact hnotHB (hb_plain_via_flag inv (flag := tsRelayFlagCell (relayOf s1 (nodeOf d1)) (nodeOf s1)) (sc := .sys) rfl
            hx hy hax hp1 hp2 hno1 hRW hWj hR hW ⟨trivial, trivial⟩)
      · rcases c2 with ⟨s2, d2, k2, hk2, ha2, _, _, _, hno2⟩ | ⟨_, _, _, _, _, _, hk2, _, _, _, _, _, _⟩
        · obtain ⟨_, rfl, rfl, rfl⟩ := p.relayDataCell_inj hfits hH hk1 hk2 (ha1.symm.trans ha2)
          exact hno2 iR (by omega) hR
        · subst hk1a; subst hk2; simp [AccessKind.writes] at hwr
    all_goals omega
  · -- Bucket 9: `out_splits`, `out_offsets`
    rcases b2 with ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ |
                   ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨_, c2⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · rcases c1 with ⟨d1, s1, ha1, hp1, hk1, hm1, hno1⟩ | ⟨d1, s1, _, ha1, _, hk1, hord1⟩
      · subst hk1; subst hm1
        rcases c2 with ⟨d2, s2, ha2, hp2, _, _, _⟩ | ⟨d2, s2, _, ha2, hp2, _, hord2⟩
        · have hEq : d1 = d2 ∧ s1 = s2 := by
            rcases ha1 with rfl | rfl <;> rcases ha2 with h2 | h2
            · exact outSplitsCell_inj' h2
            · reg_ne_elim h2
            · reg_ne_elim h2
            · exact outOffCell_inj' h2
          obtain ⟨rfl, rfl⟩ := hEq
          exact hnotHB (hb_po hij hx hy hp1 hp2)
        · have hEq : d1 = d2 ∧ s1 = s2 := by
            rcases ha1 with rfl | rfl <;> rcases ha2 with h2 | h2
            · exact outSplitsCell_inj' h2
            · reg_ne_elim h2
            · reg_ne_elim h2
            · exact outOffCell_inj' h2
          obtain ⟨rfl, rfl⟩ := hEq
          rcases hord2 with ⟨rfl, _, _, _⟩ | ⟨rfl, iR, iW, hRW, hWj, hR, hW⟩
          · exact hnotHB (hb_po hij hx hy hp1 hp2)
          · exact hnotHB (hb_plain_via_flag inv (flag := tsGridFlagCell d1 1 0) (sc := .gpu) rfl
              hx hy hax hp1 hp2 hno1 hRW hWj hR hW ⟨rfl, rfl⟩)
      · rcases c2 with ⟨d2, s2, ha2, _, _, _, hno2⟩ | ⟨_, _, _, _, _, hk2, _⟩
        · have hEq : d1 = d2 ∧ s1 = s2 := by
            rcases ha1 with rfl | rfl <;> rcases ha2 with h2 | h2
            · exact outSplitsCell_inj' h2
            · reg_ne_elim h2
            · reg_ne_elim h2
            · exact outOffCell_inj' h2
          obtain ⟨rfl, rfl⟩ := hEq
          rcases hord1 with ⟨_, iR, hRi, hR⟩ | ⟨_, iR, _, hRW, hWi, hR, _⟩
          · exact hno2 iR (by omega) hR
          · exact hno2 iR (by omega) hR
        · subst hk1; subst hk2; simp [AccessKind.writes] at hwr
    all_goals omega
  · -- Bucket 10: Hop-2 `fwd_buffer`
    rcases b2 with ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ |
                   ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨_, c2⟩ | ⟨hb2, _⟩
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · rcases c1 with ⟨s1, d1, k1, hk1, ha1, hp1, hk1a, hm1, hno1⟩ | ⟨s1, d1, k1, hk1, ha1, _, hk1a, iR, _, hRW, hWi, hR, _⟩
      · subst hk1a; subst hm1
        rcases c2 with ⟨s2, d2, k2, hk2, ha2, hp2, _, _, _⟩ | ⟨s2, d2, k2, hk2, ha2, hp2, _, iR, iW, hRW, hWj, hR, hW⟩
        · obtain ⟨_, rfl, rfl, rfl⟩ := p.recvDataCell_inj hfits hH hk1 hk2 (ha1.symm.trans ha2)
          exact hnotHB (hb_po hij hx hy hp1 hp2)
        · obtain ⟨_, rfl, rfl, rfl⟩ := p.recvDataCell_inj hfits hH hk1 hk2 (ha1.symm.trans ha2)
          have hdst : rankOf (nodeOf (relayOf s1 (nodeOf d1))) (localRankOf d1) = d1 := by
            simp [relayOf, rankOf_node_local]
          have hlr : localRankOf (relayOf s1 (nodeOf d1)) = localRankOf s1 := by simp [relayOf]
          simp only [fwdRelEmit, hdst, hlr] at hno1 hR
          exact hnotHB (hb_plain_via_flag inv (flag := tsFwdFlagCell d1 (localRankOf s1)) (sc := .sys) rfl
            hx hy hax hp1 hp2 hno1 hRW hWj hR hW ⟨trivial, trivial⟩)
      · rcases c2 with ⟨s2, d2, k2, hk2, ha2, _, _, _, hno2⟩ | ⟨_, _, _, _, _, _, hk2, _, _, _, _, _, _⟩
        · obtain ⟨_, rfl, rfl, rfl⟩ := p.recvDataCell_inj hfits hH hk1 hk2 (ha1.symm.trans ha2)
          exact hno2 iR (by omega) hR
        · subst hk1a; subst hk2; simp [AccessKind.writes] at hwr
    · omega
  · -- Bucket 11: `output`
    rcases b2 with ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ |
                   ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨hb2, _⟩ | ⟨_, c2⟩
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · omega
    · obtain ⟨s1, d1, k1, hk1, ha1, hp1⟩ := c1
      obtain ⟨s2, d2, k2, hk2, ha2, hp2⟩ := c2
      obtain ⟨rfl, rfl, rfl⟩ := p.outputDataCell_inj hH hk1 hk2 (ha1.symm.trans ha2)
      exact hnotHB (hb_po hij hx hy hp1 hp2)

/-! ## 3. Emission accessibility, `NoInitiates`, `ts_noFault`, and `ts_safe` -/

private def NoInitiates (h : History) : Prop :=
  ∀ occ ∈ h, ∀ a t, occ.event? ≠ some (a, Event.initiate t)

private theorem noInitiates_of_run {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {sched : Schedule} {f : Config TSPC}
    (hfits : p.FitsRelay) (hH : 0 < p.H) (hpre : TSPre hasInputOff p init)
    (run : Run (tsLaunch hasInputOff p w) ((tsLaunch hasInputOff p w).initial init) sched f) :
    NoInitiates f.history := by
  have go : ∀ {c₁ c₂ : Config TSPC} {g : GhostMap} {cs : Schedule},
      InvAt hasInputOff p w init g c₁ → NoInitiates c₁.history →
      Run (tsLaunch hasInputOff p w) c₁ cs c₂ → NoInitiates c₂.history := by
    intro c₁ c₂ g cs inv hni r
    induction r generalizing g with
    | nil => exact hni
    | cons st _ ih =>
      obtain ⟨g', inv', _⟩ := inv.step hfits hH st
      apply ih inv'
      cases st with
      | segment _ _ _ _ _ =>
        intro occ hm a t hev
        rcases List.mem_append.mp hm with hm | hm
        · exact hni occ hm a t hev
        · rw [List.mem_singleton.mp hm] at hev; simp [Occurrence.event?] at hev
      | deliver hmem _ _ _ _ _ _ =>
        rw [inv.noPending] at hmem; simp at hmem
      | @fire a e es k final vs atPC _ fg =>
        have hpcA := inv.pcs a; rw [atPC] at hpcA
        cases hc : tsCtaOf a with
        | none => rw [hc] at hpcA; cases hpcA
        | some rp =>
          rcases rp with ⟨r, pid⟩
          rw [hc] at hpcA; dsimp only at hpcA
          cases hg : g r pid with
          | none => rw [hg] at hpcA; simp [ghostCursor] at hpcA
          | some pb =>
            rcases pb with ⟨pc, b⟩
            cases b
            · rw [hg] at hpcA; simp [ghostCursor] at hpcA
            · rw [hg] at hpcA; simp only [ghostCursor] at hpcA
              cases hne : tsStepNext hasInputOff normalCfg p r pid pc with
              | finish => rw [hne] at hpcA; simp [Next.cursor] at hpcA
              | emitGroup h0 t0 k0 =>
                rw [hne] at hpcA; simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpcA
                obtain ⟨rfl, rfl, rfl⟩ := hpcA
                obtain ⟨rfl, _, _, _, hnoInit⟩ := tsStepNext_emits_self hasInputOff normalCfg p r pid pc hne
                cases fg with
                | cons _ _ _ _ rest =>
                  cases rest with
                  | nil =>
                    intro occ hm a' t' hev
                    rcases List.mem_append.mp hm with hm | hm
                    · exact hni occ hm a' t' hev
                    · rw [List.mem_singleton.mp hm] at hev
                      simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
                      exact hnoInit t' hev.2
  exact go (InvAt.initial hasInputOff p w hpre) (fun _ hm => by simp [Launch.initial] at hm) run

private theorem not_inFlight_of_noInit {h : History} (hni : NoInitiates h) (q : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) q := by
  rintro ⟨t, hpos, _⟩
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    obtain ⟨occ, hocc, hev⟩ := List.mem_filterMap.mp hx
    simp only [decide_eq_true_eq]
    intro heq
    rcases x with ⟨a, ev⟩; simp at heq; subst heq
    exact hni occ hocc a t hev
  simp only [Transfer.pending] at hpos
  omega

private theorem not_pendingFence_of_pending_nil {P : Type} {c : Config P}
    (hpend : c.pending = []) (e : Emission) : ¬ PendingFence c.toMachine e := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hpend] at ho; cases ho)

private theorem tsStepNext_accessible (hasInputOff : Bool) (p : Params) (r : Fin 4) (pid : Fin 2)
    {pc : TSPC} {e : Emission} {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext hasInputOff normalCfg p r pid pc = .emitGroup e [] k) :
    e.event.AccessibleBy tsSymm (tsCta r pid) := by
  cases pc with
  | done => simp [tsStepNext] at hnext
  | _ =>
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, _⟩ := hnext
    intro ak addr m hacc
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨_, rfl, _⟩ := hacc
    first
    | exact accessibleAt_local (tsCta r pid) _ (by rw [tsCta_rankOf]; rfl)
    | exact accessibleAt_symm (tsCta r pid) _ ⟨_, rfl⟩ rfl

private theorem wait_count_some {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c)
    {r : Fin 4} {pid : Fin 2} {pc : TSPC}
    (hval : ValidPC hasInputOff p init r pid pc)
    {e : Emission} {k : List (Option MemCell) → TSPC}
    (hnext : tsStepNext hasInputOff normalCfg p r pid pc = .emitGroup e [] k)
    {cnt : Counter} {cmp : Cmp} {n : Nat} {m : Mode}
    (hw : e.event = .wait cnt cmp n m) :
    ∃ v : Nat, c.toMachine.count? (tsLaunch hasInputOff p w).initialCount cnt = some v := by
  cases pc with
  | gridWait ph =>
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, _⟩ := hnext
    cases hw
    have hmem := inv.memGridFlag r ph hval (peerPid pid)
    exact ⟨if gridRelDone ph (g r (peerPid pid)) then 1 else 0, by simp [Machine.count?, hmem]⟩
  | metaWait s =>
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, _⟩ := hnext
    cases hw
    have hmem := inv.memMetaFlag r (fin4Of s)
    exact ⟨if metaRelDone r (g (fin4Of s) 0) then 1 else 0, by simp [Machine.count?, hmem]⟩
  | relayWait sn =>
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, _⟩ := hnext
    cases hw
    have hmem := inv.memRelayFlag r (fin2Of sn)
    exact ⟨if relayRelDone (nodeOf r) (g (rankOf (fin2Of sn) (localRankOf r)) 1) then 1 else 0,
      by simp [Machine.count?, hmem]⟩
  | fwdWait =>
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, _⟩ := hnext
    cases hw
    have hmem := inv.memFwdFlag r pid
    exact ⟨if fwdRelDone (localRankOf r) (g (rankOf (nodeOf r) pid) 0) then 1 else 0,
      by simp [Machine.count?, hmem]⟩
  | compWait s =>
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext; obtain ⟨rfl, _, _⟩ := hnext
    cases hw
    have hmem := inv.memCompFlag r (fin4Of s)
    exact ⟨if compRelDone r (g (fin4Of s) 0) then 1 else 0, by simp [Machine.count?, hmem]⟩
  | done => simp [tsStepNext] at hnext
  | _ =>
    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hnext
    obtain ⟨rfl, _, _⟩ := hnext; cases hw

/-- Absence of `Fault` on every reachable configuration of `tsLaunch hasInputOff p w`. -/
theorem ts_noFault (hasInputOff : Bool) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState}
    (hpre : TSPre hasInputOff p init) :
    ∀ sched f, Run (tsLaunch hasInputOff p w) ((tsLaunch hasInputOff p w).initial init) sched f →
      ¬ Fault (tsLaunch hasInputOff p w) f := by
  intro sched f run hfault
  obtain ⟨g, inv, _⟩ := InvAt.of_run hfits hH hpre run
  have hni := noInitiates_of_run hfits hH hpre run
  rcases hfault with ⟨a, cursor, hpc, hnostep, hcurFault⟩ | ⟨o, ho, _⟩
  · have hpcA := inv.pcs a
    rw [hpc] at hpcA
    cases hc : tsCtaOf a with
    | none => rw [hc] at hpcA; cases hpcA
    | some rp =>
      rcases rp with ⟨r, pid⟩
      rw [hc] at hpcA; dsimp only at hpcA
      have haEq := tsCtaOf_eq_some hc
      subst haEq
      cases hg : g r pid with
      | none => rw [hg] at hpcA; simp [ghostCursor] at hpcA
      | some pb =>
        rcases pb with ⟨pc, b⟩
        cases b
        · -- Ready pc: idleSegment always steps
          rw [hg] at hpcA; simp only [ghostCursor, Option.some.injEq] at hpcA
          subst hpcA
          have hst : step (tsLaunch hasInputOff p w) f (.agent (tsCta r pid)) _ :=
            .segment (seg := idleSegment (tsCta r pid)) hpc
              (by simp [tsLaunchCfg, tsCtaOf_tsCta]) rfl
              (fun _ hmem => by simp [idleSegment] at hmem) rfl
          exact hnostep ⟨_, hst⟩
        · -- Waiting on single emission `e`
          rw [hg] at hpcA; simp only [ghostCursor] at hpcA
          have hvG := inv.valid r pid; rw [hg] at hvG
          obtain ⟨hval, hneDone⟩ := hvG
          cases hne : tsStepNext hasInputOff normalCfg p r pid pc with
          | finish =>
            cases pc <;> simp [tsStepNext] at hne
            exact hneDone rfl
          | emitGroup e es k =>
            rw [hne] at hpcA; simp only [Next.cursor, Option.some.injEq] at hpcA
            subst hpcA
            obtain ⟨rfl, hactE, _, _, _⟩ := tsStepNext_emits_self hasInputOff normalCfg p r pid pc hne
            have hacc : e.event.AccessibleBy (tsLaunch hasInputOff p w).symm e.actor := by
              rw [hactE]; exact tsStepNext_accessible hasInputOff p r pid hne
            have hnotIF : ∀ ak q m, (ak, q, m) ∈ e.event.accesses → ¬ InFlight f.toMachine.trace q :=
              fun _ q _ _ => not_inFlight_of_noInit hni q
            have hnotPF : ¬ PendingFence f.toMachine e := not_pendingFence_of_pending_nil inv.noPending e
            have hown : ∀ x ∈ [e], x.actor.within (tsCta r pid) := by
              intro x hx; simp at hx; subst hx; rw [hactE]; exact agent_within_self _
            cases hEv : e.event with
            | access ak addr m =>
              cases ak with
              | load =>
                have hdata : e.data = .noValue := by
                  cases pc with
                  | done => simp [tsStepNext] at hne
                  | _ =>
                    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hne
                    obtain ⟨rfl, _, _⟩ := hne
                    first | rfl | cases hEv
                have heEq : e = ⟨tsCta r pid, .access .load addr m, .noValue⟩ := by
                  cases e; simp at hactE hEv hdata; simp [hactE, hEv, hdata]
                have hfire : Fire (tsLaunch hasInputOff p w) f.toMachine e f.mem f.pending (some (f.mem.cell addr)) := by
                  rw [heEq]; exact .load _ _ _
                exact hnostep ⟨_, .fire hpc hown (.cons hacc hnotIF hnotPF hfire (.nil _))⟩
              | store =>
                have hdata : ∃ val, e.data = .store val := by
                  cases pc with
                  | done => simp [tsStepNext] at hne
                  | _ =>
                    simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hne
                    obtain ⟨rfl, _, _⟩ := hne
                    first | exact ⟨_, rfl⟩ | cases hEv
                obtain ⟨val, hdata⟩ := hdata
                have heEq : e = ⟨tsCta r pid, .access .store addr m, .store val⟩ := by
                  cases e; simp at hactE hEv hdata; simp [hactE, hEv, hdata]
                have hfire : Fire (tsLaunch hasInputOff p w) f.toMachine e (w.put f.mem addr val) f.pending none := by
                  rw [heEq]; exact .store _ _ _ _
                exact hnostep ⟨_, .fire hpc hown (.cons hacc hnotIF hnotPF hfire (.nil _))⟩
              | update =>
                cases pc with
                | done => simp [tsStepNext] at hne
                | _ =>
                  simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hne
                  obtain ⟨rfl, _, _⟩ := hne; cases hEv
            | wait cnt cmp n m =>
              have hdata : e.data = .noValue := by
                cases pc with
                | done => simp [tsStepNext] at hne
                | _ =>
                  simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hne
                  obtain ⟨rfl, _, _⟩ := hne
                  first | rfl | cases hEv
              obtain ⟨v, hcnt⟩ := wait_count_some inv hval hne hEv
              by_cases hcmp : cmp.holds v n
              · have heEq : e = ⟨tsCta r pid, .wait cnt cmp n m, .noValue⟩ := by
                  cases e; simp at hactE hEv hdata; simp [hactE, hEv, hdata]
                have hfire := Fire.wait (l := tsLaunch hasInputOff p w) (s := f.toMachine)
                  (tsCta r pid) cnt cmp n m v hcnt hcmp
                rw [← heEq] at hfire
                exact hnostep ⟨_, .fire hpc hown (.cons hacc hnotIF hnotPF hfire (.nil _))⟩
              · exact hcurFault ⟨hown, [], e, [], f.toMachine, [], rfl, .nil _,
                  ⟨hacc, hnotIF, Or.inr ⟨cnt, cmp, n, m, v, hdata, hEv, hcnt, hcmp⟩⟩⟩
            | fence _ | bump _ | initiate _ | complete _ =>
              cases pc with
              | done => simp [tsStepNext] at hne
              | _ =>
                simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hne
                obtain ⟨rfl, _, _⟩ := hne; cases hEv
  · rw [inv.noPending] at ho; cases ho

/-- Full S4 `Safe` judgment (`SoundLaunch`, `DRF`, and `¬ Fault`) for `tsLaunch hasInputOff p w`. -/
theorem ts_safe (hasInputOff : Bool) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState}
    (hpre : TSPre hasInputOff p init) :
    Safe (tsLaunch hasInputOff p w) init :=
  ⟨tsLaunch_sound hasInputOff normalCfg p w,
   ts_drf hasInputOff p w hfits hH hpre,
   ts_noFault hasInputOff p w hfits hH hpre⟩

/-! ## 4. Progress (`ts_canComplete`, `ts_completes`) via minimum `ghostRank` -/

private theorem pcRank_le_18 (pc : TSPC) : pcRank pc ≤ 18 := by
  cases pc with
  | gridRel ph | gridWait ph =>
    rcases ph with _ | _ | _ | ph <;> simp [pcRank]
  | _ => simp [pcRank]

/-- Pick an unfinished CTA `(r, pid)` minimizing `ghostRank (g r pid)` across all 8 CTAs. -/
private theorem exists_min_unfinished {g : GhostMap}
    (hex : ∃ r : Fin 4, ∃ pid : Fin 2, g r pid ≠ none) :
    ∃ r : Fin 4, ∃ pid : Fin 2, g r pid ≠ none ∧
      ∀ r' : Fin 4, ∀ pid' : Fin 2, ghostRank (g r pid) ≤ ghostRank (g r' pid') := by
  let all : List (Fin 4 × Fin 2) :=
    [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)]
  have hall : ∀ (r : Fin 4) (pid : Fin 2), (r, pid) ∈ all := by
    intro r pid; fin_cases r <;> fin_cases pid <;> simp [all]
  have go : ∀ (xs : List (Fin 4 × Fin 2)),
      (∃ x ∈ xs, g x.1 x.2 ≠ none) →
      ∃ x ∈ xs, g x.1 x.2 ≠ none ∧ ∀ y ∈ xs, ghostRank (g x.1 x.2) ≤ ghostRank (g y.1 y.2) := by
    intro xs
    induction xs with
    | nil => rintro ⟨_, hmem, _⟩; cases hmem
    | cons a rest ih =>
      intro h
      by_cases hrest : ∃ x ∈ rest, g x.1 x.2 ≠ none
      · obtain ⟨b, hbMem, hbNe, hbMin⟩ := ih hrest
        by_cases haNe : g a.1 a.2 ≠ none
        · by_cases hle : ghostRank (g a.1 a.2) ≤ ghostRank (g b.1 b.2)
          · refine ⟨a, List.mem_cons_self, haNe, fun y hy => ?_⟩
            rcases List.mem_cons.mp hy with heq | hy'
            · rw [heq]
            · exact Nat.le_trans hle (hbMin y hy')
          · refine ⟨b, List.mem_cons_of_mem _ hbMem, hbNe, fun y hy => ?_⟩
            rcases List.mem_cons.mp hy with heq | hy'
            · rw [heq]; omega
            · exact hbMin y hy'
        · refine ⟨b, List.mem_cons_of_mem _ hbMem, hbNe, fun y hy => ?_⟩
          rcases List.mem_cons.mp hy with heq | hy'
          · rw [heq]
            have haNone : g a.1 a.2 = none := Classical.not_not.mp haNe
            rw [haNone]; simp only [ghostRank]
            cases hgb : g b.1 b.2 with
            | none => exact (hbNe hgb).elim
            | some pb => exact pcRank_le_18 pb.1
          · exact hbMin y hy'
      · obtain ⟨x, hxMem, hxNe⟩ := h
        rcases List.mem_cons.mp hxMem with heq | hx'
        · rw [heq] at hxNe
          refine ⟨a, List.mem_cons_self, hxNe, fun y hy => ?_⟩
          rcases List.mem_cons.mp hy with heq' | hy'
          · rw [heq']
          · have hyNone : g y.1 y.2 = none := by
              by_contra hne; exact hrest ⟨y, hy', hne⟩
            rw [hyNone]; simp only [ghostRank]
            cases hga : g a.1 a.2 with
            | none => exact (hxNe hga).elim
            | some pb => exact pcRank_le_18 pb.1
        · exact (hrest ⟨x, hx', hxNe⟩).elim
  obtain ⟨r0, pid0, hne0⟩ := hex
  obtain ⟨⟨r, pid⟩, _, hne, hmin⟩ := go all ⟨(r0, pid0), hall r0 pid0, hne0⟩
  exact ⟨r, pid, hne, fun r' pid' => hmin (r', pid') (hall r' pid')⟩

/-- Every non-complete configuration satisfying `InvAt` and `NoInitiates` admits an S4 step. -/
private theorem ts_progress_step {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {g : GhostMap} {c : Config TSPC}
    (inv : InvAt hasInputOff p w init g c) (hni : NoInitiates c.history) (hnc : ¬ Complete c) :
    ∃ ch c', step (tsLaunch hasInputOff p w) c ch c' := by
  have hex : ∃ r : Fin 4, ∃ pid : Fin 2, g r pid ≠ none := by
    by_contra hall
    apply hnc
    refine ⟨fun a => ?_, fun o ho => by rw [inv.noPending] at ho; cases ho⟩
    rw [inv.pcs a]
    cases hc : tsCtaOf a with
    | none => rfl
    | some rp =>
      rcases rp with ⟨r, pid⟩
      dsimp only
      have hnone : g r pid = none := by
        by_contra hne; exact hall ⟨r, pid, hne⟩
      rw [hnone]; rfl
  obtain ⟨r, pid, hne, hmin⟩ := exists_min_unfinished hex
  cases hg : g r pid with
  | none => exact (hne hg).elim
  | some pb =>
    rcases pb with ⟨pc, b⟩
    have hpcA := inv.pcs (tsCta r pid)
    simp only [tsCtaOf_tsCta, hg] at hpcA
    cases b
    · -- Ready: idleSegment steps immediately
      simp only [ghostCursor] at hpcA
      exact ⟨.agent (tsCta r pid), _,
        .segment (seg := idleSegment (tsCta r pid)) hpcA
          (by simp [tsLaunchCfg, tsCtaOf_tsCta]) rfl
          (fun _ hmem => by simp [idleSegment] at hmem) rfl⟩
    · -- Waiting: single emission `e`
      simp only [ghostCursor] at hpcA
      have hvG := inv.valid r pid; rw [hg] at hvG
      obtain ⟨hval, hneDone⟩ := hvG
      cases hneNext : tsStepNext hasInputOff normalCfg p r pid pc with
      | finish =>
        cases pc <;> simp [tsStepNext] at hneNext
        exact (hneDone rfl).elim
      | emitGroup e es k =>
        rw [hneNext] at hpcA; simp only [Next.cursor] at hpcA
        obtain ⟨rfl, hactE, _, _, _⟩ := tsStepNext_emits_self hasInputOff normalCfg p r pid pc hneNext
        have hacc : e.event.AccessibleBy (tsLaunch hasInputOff p w).symm e.actor := by
          rw [hactE]; exact tsStepNext_accessible hasInputOff p r pid hneNext
        have hnotIF : ∀ ak q m, (ak, q, m) ∈ e.event.accesses → ¬ InFlight c.toMachine.trace q :=
          fun _ q _ _ => not_inFlight_of_noInit hni q
        have hnotPF : ¬ PendingFence c.toMachine e := not_pendingFence_of_pending_nil inv.noPending e
        have hown : ∀ x ∈ [e], x.actor.within (tsCta r pid) := by
          intro x hx; simp at hx; subst hx; rw [hactE]; exact agent_within_self _
        cases hEv : e.event with
        | access ak addr m =>
          cases ak with
          | load =>
            have hdata : e.data = .noValue := by
              cases pc with
              | done => simp [tsStepNext] at hneNext
              | _ =>
                simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hneNext
                obtain ⟨rfl, _, _⟩ := hneNext
                first | rfl | cases hEv
            have heEq : e = ⟨tsCta r pid, .access .load addr m, .noValue⟩ := by
              cases e; simp at hactE hEv hdata; simp [hactE, hEv, hdata]
            have hfire : Fire (tsLaunch hasInputOff p w) c.toMachine e c.mem c.pending (some (c.mem.cell addr)) := by
              rw [heEq]; exact .load _ _ _
            exact ⟨.agent (tsCta r pid), _, .fire hpcA hown (.cons hacc hnotIF hnotPF hfire (.nil _))⟩
          | store =>
            have hdata : ∃ val, e.data = .store val := by
              cases pc with
              | done => simp [tsStepNext] at hneNext
              | _ =>
                simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hneNext
                obtain ⟨rfl, _, _⟩ := hneNext
                first | exact ⟨_, rfl⟩ | cases hEv
            obtain ⟨val, hdata⟩ := hdata
            have heEq : e = ⟨tsCta r pid, .access .store addr m, .store val⟩ := by
              cases e; simp at hactE hEv hdata; simp [hactE, hEv, hdata]
            have hfire : Fire (tsLaunch hasInputOff p w) c.toMachine e (w.put c.mem addr val) c.pending none := by
              rw [heEq]; exact .store _ _ _ _
            exact ⟨.agent (tsCta r pid), _, .fire hpcA hown (.cons hacc hnotIF hnotPF hfire (.nil _))⟩
          | update =>
            cases pc with
            | done => simp [tsStepNext] at hneNext
            | _ =>
              simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hneNext
              obtain ⟨rfl, _, _⟩ := hneNext; cases hEv
        | wait cnt cmp n m =>
          cases pc with
          | gridWait ph =>
            simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hneNext
            obtain ⟨rfl, _, rfl⟩ := hneNext
            have hph : ph < 3 := hval
            have hle := hmin r (peerPid pid)
            rw [hg] at hle
            have hrel : gridRelDone ph (g r (peerPid pid)) = Bool.true := by
              rcases ph with _ | _ | _ | ph <;> try omega
              all_goals (simp only [gridRelDone, ghostRank, pcRank, decide_eq_true_eq] at hle ⊢; omega)
            have hmem := inv.memGridFlag r ph hph (peerPid pid)
            rw [hrel] at hmem
            have hcnt : c.toMachine.count? (tsLaunch hasInputOff p w).initialCount
                (.word (tsGridFlagCell r ph (peerPid pid))) = some 1 := by simp [Machine.count?, hmem]
            exact ⟨.agent (tsCta r pid), _,
              .fire hpcA hown (.cons hacc hnotIF hnotPF (.wait _ _ _ _ _ 1 hcnt rfl) (.nil _))⟩
          | metaWait s =>
            simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hneNext
            obtain ⟨rfl, _, rfl⟩ := hneNext
            have hle := hmin (fin4Of s) 0
            rw [hg] at hle
            have hrel : metaRelDone r (g (fin4Of s) 0) = Bool.true := by
              cases hgs : g (fin4Of s) 0 with
              | none => rfl
              | some pb' =>
                rcases pb' with ⟨pc', b'⟩; rw [hgs] at hle
                cases pc' <;> simp [metaRelDone, ghostRank, pcRank] at hle ⊢ <;> omega
            have hmem := inv.memMetaFlag r (fin4Of s)
            rw [hrel] at hmem
            have hcnt : c.toMachine.count? (tsLaunch hasInputOff p w).initialCount
                (.word (tsMetaFlagCell r (fin4Of s))) = some 1 := by simp [Machine.count?, hmem]
            exact ⟨.agent (tsCta r pid), _,
              .fire hpcA hown (.cons hacc hnotIF hnotPF (.wait _ _ _ _ _ 1 hcnt rfl) (.nil _))⟩
          | relayWait sn =>
            simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hneNext
            obtain ⟨rfl, _, rfl⟩ := hneNext
            have hle := hmin (rankOf (fin2Of sn) (localRankOf r)) 1
            rw [hg] at hle
            have hrel : relayRelDone (nodeOf r) (g (rankOf (fin2Of sn) (localRankOf r)) 1) = Bool.true := by
              have hv1 := inv.valid (rankOf (fin2Of sn) (localRankOf r)) 1
              cases hgs : g (rankOf (fin2Of sn) (localRankOf r)) 1 with
              | none => rfl
              | some pb' =>
                rcases pb' with ⟨pc', b'⟩; rw [hgs] at hle hv1
                have hvpc : ValidPC hasInputOff p init (rankOf (fin2Of sn) (localRankOf r)) 1 pc' := by
                  cases b'
                  · exact hv1
                  · exact hv1.1
                cases pc' with
                | gridRel ph | gridWait ph =>
                  rcases ph with _ | _ | _ | ph <;>
                    simp [ValidPC, relayRelDone, ghostRank, pcRank] at hvpc hle ⊢
                | _ => simp [ValidPC, relayRelDone, ghostRank, pcRank] at hvpc hle ⊢
            have hmem := inv.memRelayFlag r (fin2Of sn)
            rw [hrel] at hmem
            have hcnt : c.toMachine.count? (tsLaunch hasInputOff p w).initialCount
                (.word (tsRelayFlagCell r (fin2Of sn))) = some 1 := by simp [Machine.count?, hmem]
            exact ⟨.agent (tsCta r pid), _,
              .fire hpcA hown (.cons hacc hnotIF hnotPF (.wait _ _ _ _ _ 1 hcnt rfl) (.nil _))⟩
          | fwdWait =>
            simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hneNext
            obtain ⟨rfl, _, rfl⟩ := hneNext
            have hle := hmin (rankOf (nodeOf r) pid) 0
            rw [hg] at hle
            have hrel : fwdRelDone (localRankOf r) (g (rankOf (nodeOf r) pid) 0) = Bool.true := by
              cases hgs : g (rankOf (nodeOf r) pid) 0 with
              | none => rfl
              | some pb' =>
                rcases pb' with ⟨pc', b'⟩; rw [hgs] at hle
                cases pc' <;> simp [fwdRelDone, ghostRank, pcRank] at hle ⊢ <;> omega
            have hmem := inv.memFwdFlag r pid
            rw [hrel] at hmem
            have hcnt : c.toMachine.count? (tsLaunch hasInputOff p w).initialCount
                (.word (tsFwdFlagCell r pid)) = some 1 := by simp [Machine.count?, hmem]
            exact ⟨.agent (tsCta r pid), _,
              .fire hpcA hown (.cons hacc hnotIF hnotPF (.wait _ _ _ _ _ 1 hcnt rfl) (.nil _))⟩
          | compWait s =>
            simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hneNext
            obtain ⟨rfl, _, rfl⟩ := hneNext
            have hle := hmin (fin4Of s) 0
            rw [hg] at hle
            have hrel : compRelDone r (g (fin4Of s) 0) = Bool.true := by
              cases hgs : g (fin4Of s) 0 with
              | none => rfl
              | some pb' =>
                rcases pb' with ⟨pc', b'⟩; rw [hgs] at hle
                cases pc' <;> simp [compRelDone, ghostRank, pcRank] at hle ⊢ <;> omega
            have hmem := inv.memCompFlag r (fin4Of s)
            rw [hrel] at hmem
            have hcnt : c.toMachine.count? (tsLaunch hasInputOff p w).initialCount
                (.word (tsCompFlagCell r (fin4Of s))) = some 1 := by simp [Machine.count?, hmem]
            exact ⟨.agent (tsCta r pid), _,
              .fire hpcA hown (.cons hacc hnotIF hnotPF (.wait _ _ _ _ _ 1 hcnt rfl) (.nil _))⟩
          | done => simp [tsStepNext] at hneNext
          | _ =>
            simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hneNext
            obtain ⟨rfl, _, _⟩ := hneNext; cases hEv
        | fence _ | bump _ | initiate _ | complete _ =>
          cases pc with
          | done => simp [tsStepNext] at hneNext
          | _ =>
            simp only [tsStepNext, normalCfg, Next.emitGroup.injEq] at hneNext
            obtain ⟨rfl, _, _⟩ := hneNext; cases hEv

private theorem run_append_single {P : Type} {l : Launch P} {c₀ c₁ c₂ : Config P}
    {cs : Schedule} {ch : Choice} (r : Run l c₀ cs c₁) (st : step l c₁ ch c₂) :
    Run l c₀ (cs ++ [ch]) c₂ := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons s0 _ ih => exact .cons s0 (ih st)

private theorem canComplete_of_inv {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} (hfits : p.FitsRelay) (hH : 0 < p.H) (hpre : TSPre hasInputOff p init) :
    ∀ n (sched : Schedule) (c : Config TSPC) (g : GhostMap),
      Run (tsLaunch hasInputOff p w) ((tsLaunch hasInputOff p w).initial init) sched c →
      InvAt hasInputOff p w init g c →
      totalBudget hasInputOff p g ≤ n →
      ∃ rest f, Run (tsLaunch hasInputOff p w) c rest f ∧ Complete f := by
  intro n
  induction n with
  | zero =>
    intro sched c g run inv hle
    by_cases hc : Complete c
    · exact ⟨[], c, .nil c, hc⟩
    · have hni := noInitiates_of_run hfits hH hpre run
      obtain ⟨ch, c', st⟩ := ts_progress_step inv hni hc
      obtain ⟨g', _, hdec⟩ := inv.step hfits hH st
      omega
  | succ n ih =>
    intro sched c g run inv hle
    by_cases hc : Complete c
    · exact ⟨[], c, .nil c, hc⟩
    · have hni := noInitiates_of_run hfits hH hpre run
      obtain ⟨ch, c', st⟩ := ts_progress_step inv hni hc
      obtain ⟨g', inv', hdec⟩ := inv.step hfits hH st
      have run' := run_append_single run st
      obtain ⟨rest, f, runRest, hcomp⟩ := ih (sched ++ [ch]) c' g' run' inv' (by omega)
      exact ⟨ch :: rest, f, .cons st runRest, hcomp⟩

/-- Every reachable finite prefix of `tsLaunch hasInputOff p w` extends to a complete configuration. -/
theorem ts_canComplete (hasInputOff : Bool) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState}
    (hpre : TSPre hasInputOff p init) :
    CanCompleteFromEveryPrefix (tsLaunch hasInputOff p w) init := by
  intro sched f run
  obtain ⟨g, inv, _⟩ := InvAt.of_run hfits hH hpre run
  exact canComplete_of_inv hfits hH hpre (totalBudget hasInputOff p g) sched f g run inv (Nat.le_refl _)

/-- `tsLaunch hasInputOff p w` admits a complete, race-free run from every `TSPre`. -/
theorem ts_completes (hasInputOff : Bool) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState}
    (hpre : TSPre hasInputOff p init) :
    Completes (tsLaunch hasInputOff p w) init := by
  obtain ⟨sched, f, run, hcomp⟩ := ts_canComplete hasInputOff p w hfits hH hpre [] _ (.nil _)
  exact ⟨sched, f, run, hcomp, ts_drf hasInputOff p w hfits hH hpre sched f run⟩

/-! ## 5. Full S4 + S7 postcondition (`TSPost`), `ImplementsAll`, and output uniqueness -/

private theorem ghost_none_of_complete {hasInputOff : Bool} {p : Params} {w : CellWrites}
    {init : DistState} {f : Config TSPC} {g : GhostMap}
    (inv : InvAt hasInputOff p w init g f) (hcomp : Complete f)
    (r : Fin 4) (pid : Fin 2) : g r pid = none := by
  have hpc := hcomp.1 (tsCta r pid)
  have hcur := inv.pcs (tsCta r pid)
  simp only [tsCtaOf_tsCta] at hcur
  rw [hpc] at hcur
  cases hg : g r pid with
  | none => rfl
  | some pb =>
    rcases pb with ⟨pc, b⟩
    rw [hg] at hcur
    cases b
    · simp [ghostCursor] at hcur
    · have hnotDone : pc ≠ .done := by
        have hvg := inv.valid r pid; rw [hg] at hvg; exact hvg.2
      simp only [ghostCursor] at hcur
      cases hne : tsStepNext hasInputOff normalCfg p r pid pc with
      | finish =>
        cases pc <;> simp [tsStepNext] at hne
        exact (hnotDone rfl).elim
      | emitGroup _ _ _ => simp [hne, Next.cursor] at hcur

/-- Every complete run of `tsLaunch hasInputOff p w` satisfies `TSPost hasInputOff p init final`
(P8 metadata agreement, `per_node_offsets`/`in_offsets`, Hop-1/Hop-2 staging, physical `output`,
signed S7 `AllToAllV p.compactLayout`, terminal flags `= 1`, and exterior frame preservation). -/
theorem ts_post (hasInputOff : Bool) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState}
    (hpre : TSPre hasInputOff p init) :
    ∀ sched final,
      Run (tsLaunch hasInputOff p w) ((tsLaunch hasInputOff p w).initial init) sched final →
      Complete final → TSPost hasInputOff p init final := by
  intro sched final run hcomp
  obtain ⟨g, inv, _⟩ := InvAt.of_run hfits hH hpre run
  have hnone : ∀ r pid, g r pid = none := ghost_none_of_complete inv hcomp
  have hOut : ∀ (s d : Fin 4) (k : Nat), k < p.count s d * p.H →
      final.mem.cell (p.outputDataCell s d k) = init.cell (p.sendDataCell s d k) :=
    fun s d k hk => inv.memOutData s d k hk (by rw [hnone]; rfl)
  have hAllToAll : AllToAllV p.compactLayout (inputTensor p init) (outputTensor p final.mem) := by
    intro s d i hi j
    unfold outputTensor inputTensor Params.compactLayout
    dsimp only
    have hk : i * p.H + j.val < p.count s d * p.H := by
      have h1 : (i + 1) * p.H ≤ p.count s d * p.H := Nat.mul_le_mul_right p.H (Nat.succ_le_of_lt hi)
      have hj := j.isLt
      rw [Nat.add_mul, Nat.one_mul] at h1
      omega
    have hcell := hOut s d (i * p.H + j.val) hk
    have h1 : outputCell d ((p.recvOffset d s + i) * p.H + j.val) = p.outputDataCell s d (i * p.H + j.val) := by
      simp only [Params.outputDataCell, Nat.add_mul, Nat.add_assoc]
    have h2 : inputCell s ((p.sendOffset s d + i) * p.H + j.val) = p.sendDataCell s d (i * p.H + j.val) := by
      simp only [Params.sendDataCell, Nat.add_mul, Nat.add_assoc]
    rw [h1, h2, hcell]
  refine ⟨⟨fun d s => ⟨inv.memRecvSplits d s (by rw [hnone]; rfl),
                      inv.memOutSplits d s (by rw [hnone]; rfl)⟩,
           fun d s => ⟨inv.memRecvOff d s (by rw [hnone]; rfl),
                      inv.memOutOff d s (by rw [hnone]; rfl)⟩⟩,
          fun r d => ⟨inv.memPerNode r d (by rw [hnone]; rfl),
                      inv.memInOff r d (Or.inr (by rw [hnone]; rfl))⟩,
          fun s d k hk => ⟨inv.memRelayData s d k hk (by rw [hnone]; rfl),
                           inv.memFwdData s d k hk (by rw [hnone]; rfl)⟩,
          hOut, hAllToAll,
          ⟨fun d s => ⟨by simpa [hnone] using inv.memMetaFlag d s,
                       by simpa [hnone] using inv.memCompFlag d s⟩,
           fun rl sn => by simpa [hnone] using inv.memRelayFlag rl sn,
           fun d lr => by simpa [hnone] using inv.memFwdFlag d lr,
           fun r ph hph pid => by
             have hm := inv.memGridFlag r ph hph pid
             rw [hnone] at hm
             rcases ph with _ | _ | _ | ph <;> try omega
             all_goals simpa [gridRelDone, ghostRank] using hm⟩,
          inv.memFrame⟩

/-- Universal S4 + S7 `ImplementsAll` judgment for `tsLaunch hasInputOff p w`. -/
theorem ts_implementsAll (hasInputOff : Bool) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState}
    (hpre : TSPre hasInputOff p init) :
    ImplementsAll (tsLaunch hasInputOff p w) init (TSPost hasInputOff p init) :=
  ⟨ts_safe hasInputOff p w hfits hH hpre, ts_post hasInputOff p w hfits hH hpre⟩

/-- Every observable cell (delivered `output`, Hop-1/Hop-2 staging, `out_splits`, `out_offsets`,
`recv_splits_offsets`, `per_node_offsets`, `in_offsets`, and untouched frame cells) has a unique
`MemCell` value across all complete schedules of `tsLaunch hasInputOff p w`. -/
theorem ts_unique_outputs (hasInputOff : Bool) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState}
    (hpre : TSPre hasInputOff p init) {s₁ s₂ : Schedule} {f₁ f₂ : Config TSPC}
    (r₁ : Run (tsLaunch hasInputOff p w) ((tsLaunch hasInputOff p w).initial init) s₁ f₁) (c₁ : Complete f₁)
    (r₂ : Run (tsLaunch hasInputOff p w) ((tsLaunch hasInputOff p w).initial init) s₂ f₂) (c₂ : Complete f₂) :
    (∀ (s d : Fin 4) (k : Nat), k < p.count s d * p.H →
      f₁.mem.cell (p.outputDataCell s d k) = f₂.mem.cell (p.outputDataCell s d k)) ∧
    (∀ d s : Fin 4,
      f₁.mem.cell (outSplitsCell d s) = f₂.mem.cell (outSplitsCell d s) ∧
      f₁.mem.cell (outOffCell d s) = f₂.mem.cell (outOffCell d s) ∧
      f₁.mem.cell (exactRecvSplitsCell 0 d s) = f₂.mem.cell (exactRecvSplitsCell 0 d s) ∧
      f₁.mem.cell (exactRecvOffsetsCell 0 d s) = f₂.mem.cell (exactRecvOffsetsCell 0 d s)) ∧
    (∀ r d : Fin 4,
      f₁.mem.cell (perNodeOffCell r d) = f₂.mem.cell (perNodeOffCell r d) ∧
      f₁.mem.cell (inOffCell r d) = f₂.mem.cell (inOffCell r d)) ∧
    (∀ q, ¬ TSTouched hasInputOff p q → f₁.mem.cell q = f₂.mem.cell q) := by
  have p₁ := ts_post hasInputOff p w hfits hH hpre s₁ f₁ r₁ c₁
  have p₂ := ts_post hasInputOff p w hfits hH hpre s₂ f₂ r₂ c₂
  refine ⟨fun s d k hk => (p₁.2.2.2.1 s d k hk).trans (p₂.2.2.2.1 s d k hk).symm,
    fun d s => ⟨(p₁.1.1 d s).2.trans (p₂.1.1 d s).2.symm,
                (p₁.1.2 d s).2.trans (p₂.1.2 d s).2.symm,
                (p₁.1.1 d s).1.trans (p₂.1.1 d s).1.symm,
                (p₁.1.2 d s).1.trans (p₂.1.2 d s).1.symm⟩,
    fun r d => ⟨(p₁.2.1 r d).1.trans (p₂.2.1 r d).1.symm,
                (p₁.2.1 r d).2.trans (p₂.2.1 r d).2.symm⟩,
    fun q hnt => (p₁.2.2.2.2.2.2 q hnt).trans (p₂.2.2.2.2.2.2 q hnt).symm⟩

/-- Bundled headline theorem for K-M.21 (#286): `ImplementsAll`, `Completes`,
`CanCompleteFromEveryPrefix`, and the exact closed-form step bound `tsStepBound hasInputOff p`,
covering **both** `hasInputOff = false` and `hasInputOff = true`. -/
theorem ts_correct (hasInputOff : Bool) (p : Params) (w : CellWrites)
    (hfits : p.FitsRelay) (hH : 0 < p.H) {init : DistState}
    (hpre : TSPre hasInputOff p init) :
    ImplementsAll (tsLaunch hasInputOff p w) init (TSPost hasInputOff p init) ∧
    Completes (tsLaunch hasInputOff p w) init ∧
    CanCompleteFromEveryPrefix (tsLaunch hasInputOff p w) init ∧
    (∀ sched f, Run (tsLaunch hasInputOff p w) ((tsLaunch hasInputOff p w).initial init) sched f →
      sched.length ≤ tsStepBound hasInputOff p) :=
  ⟨ts_implementsAll hasInputOff p w hfits hH hpre,
   ts_completes hasInputOff p w hfits hH hpre,
   ts_canComplete hasInputOff p w hfits hH hpre,
   fun _ _ run => ts_step_bound hfits hH hpre run⟩

/-! ## 6. Axiom and trust-assumption pins -/

#axiomsClean ts_drf
/--
info: Trust assumptions used by ts_drf:
  none
-/
#guard_msgs in #print_trust_assumptions ts_drf

#axiomsClean ts_noFault
/--
info: Trust assumptions used by ts_noFault:
  none
-/
#guard_msgs in #print_trust_assumptions ts_noFault

#axiomsClean ts_safe
/--
info: Trust assumptions used by ts_safe:
  none
-/
#guard_msgs in #print_trust_assumptions ts_safe

#axiomsClean ts_canComplete
/--
info: Trust assumptions used by ts_canComplete:
  none
-/
#guard_msgs in #print_trust_assumptions ts_canComplete

#axiomsClean ts_completes
/--
info: Trust assumptions used by ts_completes:
  none
-/
#guard_msgs in #print_trust_assumptions ts_completes

#axiomsClean ts_post
/--
info: Trust assumptions used by ts_post:
  none
-/
#guard_msgs in #print_trust_assumptions ts_post

#axiomsClean ts_implementsAll
/--
info: Trust assumptions used by ts_implementsAll:
  none
-/
#guard_msgs in #print_trust_assumptions ts_implementsAll

#axiomsClean ts_unique_outputs
/--
info: Trust assumptions used by ts_unique_outputs:
  none
-/
#guard_msgs in #print_trust_assumptions ts_unique_outputs

#axiomsClean ts_correct
/--
info: Trust assumptions used by ts_correct:
  none
-/
#guard_msgs in #print_trust_assumptions ts_correct

end VeriTile.Bench.TileScale.AllToAllVdev2DOffsetInterNode
