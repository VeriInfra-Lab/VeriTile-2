import bench.tilelang.deepep_v1.GeneratedLayoutLaunch

/-! # K22: data-race freedom of the generated launch, the rank segment (#2597, writer 2)

UNSIGNED. Second writer of the K22 split (owner list 81 item 6e): the `DRF` half of
`GenK22Correct`, on **the barrier-inserted version** only (every result is under
`RankClearBarrier`, owner list 80 item 4). It imports the K22 simulation module and changes no
statement there, no signed statement and no hand-model definition. It makes no `SoundLaunch`
claim.

`DRF` of the launch is a statement about every run. It needs the run-level argument (the
simulation `sim_run_fwd`, or a run invariant of the generated launch) that the simulation module
does not have yet. This module proves the two per-occurrence ingredients that argument consumes,
for the rank CTAs up to the DL-85 rank barrier, from the frames already proved there
(`genK22C_rankSeg_framed`, `genK22C_rankSeg_read`, §§17–18):

1. **Footprint disjointness between threads.** `k22HandRankStores_disjoint`: the hand rank-block
   store sets of two different rank-CTA threads are disjoint (different tokens through
   `stridedTokens`, different rank columns through `rankBegin`, different rows of the shared
   buffer). `k22φ_handRankStores_inj`: `k22φ` is one-to-one on the union of those sets.
   `k22φ_handRankStore_not_extra`, `k22φ_handRankStore_not_local`: their images are neither
   `k22Extra` nor thread-local. Hence `genK22C_rankSeg_footprint_disjoint`: a cell written by the
   rank segment of thread `(bx, tx)` and read or written by the rank segment of a different thread
   `(bx', tx')` is a thread-local cell. `genK22C_rankSeg_noConflict` is the same fact in the
   vocabulary of `DataRace` (`Occurrence.access` of two segment occurrences).
2. **The clear class meets each segment in its own row.** `genK22C_rankSeg_cleared_ownRow`: every
   cell of `k22RankCleared` that the rank segment of `(bx, tx)` reads or writes is the `k22φ` image
   of `shRankAddr rank bx tx col` for some `col < rankCount bx`. So, outside thread-local cells, the
   only cross-thread conflict before the DL-85 rank barrier is the `DL:120` clear share of one thread
   against the own row of another, which the clear barrier orders.
3. **Ordering at the barriers.** `syncCut_roundEdge`: the generated halves `SyncCut.half c 256 (2m)`
   and `SyncCut.half c 256 (2m + 1)` of one barrier call form a `RoundEdge` on the block phase
   object with round `m + 1`, once the roster has 256 members and the counting clauses hold (the
   return threshold `(m + 1) * 256` is `RoundEdge`'s `k * members.length`). `hb_across_round`:
   program order to the arrival, the round edge, and program order from the return give `HB`.
   With `m = 0` this is the clear barrier of a rank-CTA thread (`genK22C_rank_barrier_events`,
   the clear barrier is its first barrier); with `m = 1` the DL-85 rank barrier.

**Named premises (unchanged):** `RankClearBarrier`, `LoweredAllocs` (through the workers'
`k22Allocs` records), `k22RankSegFrame` and the frame facts `K22SegInv` and
`RegionsIn k22SegReadNames (k22Extra L rank)` at the segment start, and `K22TopkInput` (under which
§24 shows the segment has no successful run for `topK > 0`; the footprint facts here do not need a
successful run).

**Round 2 (§§6–8).**

4. **Thread-scoped local bound (§6).** `LocalAllocsAt` is the thread-scoped `LocalAllocsIn`: only
   the worker's own `.local c.cta (c.tid.getD 0)` cells of each name's storage region must lie in
   the bound. `ownCells c` (every non-local cell and the worker's own local cells) satisfies it, and
   the read calculus `stmtFx_boundedRAt` carries it, so `genK22C_rankSeg_own`: the rank segment
   reads and writes only inside `ownCells c` from a frame scoped to the worker
   (`regionsIn_ownCells_of_scoped`). Hence `genK22C_rankSeg_disjoint` (full disjointness, a new
   theorem that strengthens `genK22C_rankSeg_footprint_disjoint`): no cell is written by the rank
   segment of one rank-CTA thread and read or written by that of another;
   `genK22C_rankSeg_noConflict_full` is the `DataRace` form.
5. **Rank-CTA run invariant (§7).** `K22RankRound l h c members` packages, for the block phase
   object of CTA `c` on a history, the roster, the zero initial count, the counting clauses and the
   pairing; the round of an arrival is read from its count in the witness `ArriveAt` (every arrival
   half is the same bump). Under it, `K22RankRound.arrive_lt_return`: a round-`m` arrival precedes every round-`m`
   return; `K22RankRound.roundEdge`: the barrier witnesses `ArriveAt` and `ReturnAt` form a
   `RoundEdge`; `K22RankRound.hb`: every occurrence before a thread's round-`m` arrival happens
   before every occurrence after another thread's round-`m` return (`hb_across_round`).
   `k22RankRound_nonvacuous` (§9): on any launch with the roster `k22Members c` and zero initial
   counts, a history with one arrival satisfies the invariant and gives a round-0 witness.
6. **Run-level DRF of the rank segment and the clear barrier (§8).** `genK22C_rankRound_noRace`:
   in one rank CTA, under `K22RankRound`, every conflicting pair of two threads' occurrences in which
   one is a rank-segment occurrence (`K22SegOcc`, after its round-0 return) and the other a
   pre-barrier occurrence or a rank-segment occurrence is ordered by `HB`.

**Not covered:** that `K22RankRound` holds on every run of the generated launch (the roster,
initial count and pairing are environment premises of the launch; `only`, `arrive` and `ret` need
the per-thread program order of `syncThreads_round` and the counting argument on the enabled waits)
and that every rank-CTA occurrence of a run is classified as pre-barrier or `K22SegOcc` (this needs
`sim_run_fwd` or a cursor run invariant); pre-barrier against pre-barrier pairs (the head
`DL:78–120`, including two threads' `DL:120` clear shares); cross-CTA pairs with a pre-barrier
occurrence; the expert segment and its barrier; the reductions after the DL-85 barriers; the
barrier events themselves; the expert CTAs; and so `DRF` itself; `SoundLaunch`. -/
namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (K22BarrierCfg LayoutParams K22PC k22StartPC DL85CompilerBarrier)

/-! ## 1. Hand-side disjointness -/

/-- Two rank-CTA columns `rankBegin bx + col` meet only for the same CTA and column. -/
theorem rankBegin_add_inj (L : LayoutParams) {bx bx' col col' : Nat}
    (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx')
    (hc : col < L.rankCount bx) (hc' : col' < L.rankCount bx')
    (h : L.rankBegin bx + col = L.rankBegin bx' + col') : bx = bx' ∧ col = col' := by
  have hR := L.hRanksPerSM
  have h1 := Nat.lt_of_lt_of_le hc (L.rankCount_le_ranksPerSM bx)
  have h2 := Nat.lt_of_lt_of_le hc' (L.rankCount_le_ranksPerSM bx')
  have e1 : (L.rankBegin bx + col) / L.ranksPerSM = bx - L.smBegin := by
    rw [Layout.LayoutParams.rankBegin, Nat.add_comm, Nat.add_mul_div_right _ _ hR,
      Nat.div_eq_of_lt h1, Nat.zero_add]
  have e2 : (L.rankBegin bx' + col') / L.ranksPerSM = bx' - L.smBegin := by
    rw [Layout.LayoutParams.rankBegin, Nat.add_comm, Nat.add_mul_div_right _ _ hR,
      Nat.div_eq_of_lt h2, Nat.zero_add]
  have hbx : bx = bx' := by
    have := congrArg (· / L.ranksPerSM) h
    simp only at this
    rw [e1, e2] at this
    omega
  subst hbx
  exact ⟨rfl, Nat.add_left_cancel h⟩

/-- UNSIGNED. **The hand rank-block stores of two different rank-CTA threads are disjoint:**
`is_token_in_rank` cells differ in the token (`stridedTokens`, `t % threads = tx`) or in the rank
column (`rankBegin_add_inj`), `tokens_per_rank_per_thread` cells in the CTA or the row. -/
theorem k22HandRankStores_disjoint (L : LayoutParams) (rank : Rank) {bx tx bx' tx' : Nat}
    (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx') (hne : bx ≠ bx' ∨ tx ≠ tx') {q : Addr}
    (hq : q ∈ k22HandRankStores L rank bx tx) (hq' : q ∈ k22HandRankStores L rank bx' tx') :
    False := by
  rcases hq with ⟨t, ht, col, hc, rfl⟩ | ⟨col, hc, rfl⟩ <;>
    rcases hq' with ⟨t', ht', col', hc', h⟩ | ⟨col', hc', h⟩
  · simp only [Layout.isTokenInRankAddr, Addr.mk.injEq, Nat.pair_eq_pair, true_and] at h
    obtain ⟨htt, hr⟩ := h
    obtain ⟨rfl, -⟩ := rankBegin_add_inj L hb hb' hc hc' hr
    rw [Layout.LayoutParams.mem_stridedTokens] at ht ht'
    have : tx = tx' := by rw [← ht, ← ht', htt]
    omega
  · simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at h
  · simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at h
  · simp only [Layout.shRankAddr, Layout.layoutCta, Addr.mk.injEq, Space.shared.injEq,
      Cta.mk.injEq, List.cons.injEq, and_true, true_and, Nat.pair_eq_pair] at h
    omega

/-! ## 2. Through `k22φ` -/

/-- `k22φ` is one-to-one on the union of the hand rank-block store sets of all rank-CTA threads. -/
theorem k22φ_handRankStores_inj (L : LayoutParams) (rank : Rank) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' : Nat} {q q' : Addr} (hq : q ∈ k22HandRankStores L rank bx tx)
    (hq' : q' ∈ k22HandRankStores L rank bx' tx') (h : k22φ L q = k22φ L q') : q = q' := by
  have hregion := congrArg Addr.region h
  rw [(k22φ_space_region L q).2, (k22φ_space_region L q').2] at hregion
  rcases hq with ⟨t, -, col, hc, rfl⟩ | ⟨col, hc, rfl⟩ <;>
    rcases hq' with ⟨t', -, col', hc', rfl⟩ | ⟨col', hc', rfl⟩
  · obtain ⟨h1, h2⟩ := k22φ_tok_inj (L.rankBegin_add_lt_numRanks hc)
      (L.rankBegin_add_lt_numRanks hc') h
    rw [h1, h2]
  · simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at hregion
  · simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at hregion
  · obtain ⟨rfl, rfl, rfl⟩ := k22φ_shRank_inj
      (Nat.lt_of_lt_of_le hc (Nat.le_trans (L.rankCount_le_ranksPerSM bx) h8))
      (Nat.lt_of_lt_of_le hc' (Nat.le_trans (L.rankCount_le_ranksPerSM bx') h8)) h
    rfl

/-- The image of a hand rank-block store is not a thread-local cell. -/
theorem k22φ_handRankStore_not_local (L : LayoutParams) (rank : Rank) {bx tx : Nat} {q : Addr}
    (hq : q ∈ k22HandRankStores L rank bx tx) : ¬ ∃ c t, (k22φ L q).space = .local c t := by
  rw [(k22φ_space_region L q).1]
  rintro ⟨c, t, h⟩
  rcases hq with ⟨_, -, _, -, rfl⟩ | ⟨_, -, rfl⟩ <;>
    simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at h

/-- The image of a hand rank-block store is not in `k22Extra`: it keeps the buffer name
`is_token_in_rank` or `tokens_per_rank_per_thread` and its global or shared space. -/
theorem k22φ_handRankStore_not_extra (L : LayoutParams) (rank : Rank) {bx tx : Nat} {q : Addr}
    (hq : q ∈ k22HandRankStores L rank bx tx) : k22φ L q ∉ k22Extra L rank := by
  obtain ⟨-, hr⟩ := k22φ_space_region L q
  rintro (hl | ⟨b, -, -, h⟩ | ⟨-, h⟩)
  · exact k22φ_handRankStore_not_local L rank hq hl
  all_goals
    rw [hr] at h
    rcases hq with ⟨_, -, _, -, rfl⟩ | ⟨_, -, rfl⟩ <;>
      simp [Layout.isTokenInRankAddr, Layout.shRankAddr] at h

/-- A hand rank-block store image of thread `(bx, tx)` lies in no access bound of the rank segment
of a different thread `(bx', tx')`. -/
theorem k22φ_handRankStore_excl (L : LayoutParams) (rank : Rank) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' : Nat} (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx')
    (hne : bx ≠ bx' ∨ tx ≠ tx') (storage : Name → String) {q : Addr}
    (hq : q ∈ k22HandRankStores L rank bx tx)
    (h : k22φ L q ∈ k22Extra L rank ∪ k22TokLoopW L rank bx' tx' storage) : False := by
  rcases h with he | (hl | ⟨t, ht, col, hc, he⟩) | ⟨col, hc, he⟩
  · exact k22φ_handRankStore_not_extra L rank hq he
  · exact k22φ_handRankStore_not_local L rank hq hl.1
  · have hq' : Layout.isTokenInRankAddr rank t.val (L.rankBegin bx' + col) ∈
        k22HandRankStores L rank bx' tx' := .inl ⟨t, ht, col, hc, rfl⟩
    rw [k22φ_handRankStores_inj L rank h8 hq hq' he] at hq
    exact k22HandRankStores_disjoint L rank hb hb' hne hq hq'
  · have hq' : Layout.shRankAddr rank bx' tx' col ∈ k22HandRankStores L rank bx' tx' :=
      .inr ⟨col, hc, rfl⟩
    rw [k22φ_handRankStores_inj L rank h8 hq hq' he] at hq
    exact k22HandRankStores_disjoint L rank hb hb' hne hq hq'

/-! ## 3. The generated rank segments of two threads -/

/-- UNSIGNED. **Footprint disjointness of the rank segment between threads.** Under
`RankClearBarrier` and the lowering's records, let two different rank-CTA threads `(bx, tx)` and
`(bx', tx')` start the rank segment `DL:122–145` from frames with the segment invariant (and, for
the second, the read premise). A cell that the first writes and the second reads or writes is a
thread-local cell. -/
theorem genK22C_rankSeg_footprint_disjoint (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' : Nat} (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx') (htx : tx < 256)
    (htx' : tx' < 256) (hne : bx ≠ bx' ∨ tx ≠ tx') (c c' : Worker)
    (hctx : c.allocs = k22Allocs) (hctx' : c'.allocs = k22Allocs) (ha : AllocsScoped c)
    (ha' : AllocsScoped c') (f f' : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hf' : K22SegInv L rank bx' tx' (k22TokLoopW L rank bx' tx' c'.storage) f')
    (hs' : RegionsIn k22SegReadNames (k22Extra L rank) f') {p : Addr}
    (hw : p ∈ (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f)
    (hw' : p ∈ (stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).writes f' ∨
      p ∈ (stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).reads f') :
    ∃ cta t, p.space = .local cta t := by
  have hW := (genK22C_rankSeg_framed cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 f hf).1 hw
  have hB : p ∈ k22Extra L rank ∪ k22TokLoopW L rank bx' tx' c'.storage := by
    rcases hw' with hw' | hr'
    · exact .inr ((genK22C_rankSeg_framed cfg clearCfg h hr L rank bx' tx' c' hctx' ha' h256 htx'
        h8 f' hf').1 hw')
    · exact (genK22C_rankSeg_read cfg clearCfg h hr L rank bx' tx' c' hctx' ha' h256 htx' h8 f'
        ⟨hf', hs'⟩).2.1 hr'
  rcases hW with (hl | ⟨t, ht, col, hc, rfl⟩) | ⟨col, hc, rfl⟩
  · exact hl.1
  · exact (k22φ_handRankStore_excl L rank h8 hb hb' hne c'.storage
      (.inl ⟨t, ht, col, hc, rfl⟩) hB).elim
  · exact (k22φ_handRankStore_excl L rank h8 hb hb' hne c'.storage (.inr ⟨col, hc, rfl⟩) hB).elim

/-- UNSIGNED. **`genK22C_rankSeg_footprint_disjoint` in the vocabulary of `DataRace`.** Let `x` and
`y` be the segment occurrences of the rank segments of two different rank-CTA threads, with the
generated footprints (`Fx.segment`: reads and writes of the effect from the frame). If they access
one cell, at least one of them writing it, the cell is thread-local. -/
theorem genK22C_rankSeg_noConflict (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' : Nat} (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx') (htx : tx < 256)
    (htx' : tx' < 256) (hne : bx ≠ bx' ∨ tx ≠ tx') (c c' : Worker)
    (hctx : c.allocs = k22Allocs) (hctx' : c'.allocs = k22Allocs) (ha : AllocsScoped c)
    (ha' : AllocsScoped c') (f f' : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hf' : K22SegInv L rank bx' tx' (k22TokLoopW L rank bx' tx' c'.storage) f')
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) f)
    (hs' : RegionsIn k22SegReadNames (k22Extra L rank) f') (a a' : Agent)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hx : (Occurrence.segment a
      ((stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f)
      ((stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f)).access p k m)
    (hy : (Occurrence.segment a'
      ((stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).reads f')
      ((stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).writes f')).access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) :
    ∃ cta t, p.space = .local cta t := by
  have seg : ∀ {R W : Set Addr} {b : Agent} {k : AccessKind} {m : Dist.Mode},
      (Occurrence.segment b R W).access p k m → (k = .load ∧ p ∈ R) ∨ (k = .store ∧ p ∈ W) := by
    intro R W b k m hacc
    cases k <;> cases m <;> simp only [Occurrence.access] at hacc
    · exact .inl ⟨rfl, hacc⟩
    · exact .inr ⟨rfl, hacc⟩
  rcases hwr with hk | hk
  · rcases seg hx with ⟨rfl, -⟩ | ⟨-, hpx⟩
    · simp [AccessKind.writes] at hk
    · exact genK22C_rankSeg_footprint_disjoint cfg clearCfg h hr L rank h256 h8 hb hb' htx htx'
        hne c c' hctx hctx' ha ha' f f' hf hf' hs' hpx
        ((seg hy).elim (fun h => .inr h.2) (fun h => .inl h.2))
  · rcases seg hy with ⟨rfl, -⟩ | ⟨-, hpy⟩
    · simp [AccessKind.writes] at hk
    · exact genK22C_rankSeg_footprint_disjoint cfg clearCfg h hr L rank h256 h8 hb' hb htx' htx
        (hne.imp Ne.symm Ne.symm) c' c hctx' hctx ha' ha f' f hf' hf hs hpy
        ((seg hx).elim (fun h => .inr h.2) (fun h => .inl h.2))

/-! ## 4. The clear class against the rank segment -/

/-- Every cell of the clear class is a `tokens_per_rank_per_thread` cell in shared space. -/
theorem k22RankCleared_region {L : LayoutParams} {rank : Rank} {p : Addr}
    (hp : p ∈ k22RankCleared L rank) :
    p.region = "tokens_per_rank_per_thread" ∧ ∃ bx, p.space = .shared (Layout.layoutCta rank bx) := by
  obtain ⟨bx, t, col, -, -, -, -, rfl⟩ := hp
  rw [φSh_rank]
  exact ⟨rfl, bx, rfl⟩

/-- UNSIGNED. **The clear class meets the rank segment of `(bx, tx)` only in its own row.** Every
cell of `k22RankCleared` that the rank segment reads or writes (from a frame with the segment
invariant and the read premise) is the `k22φ` image of `shRankAddr rank bx tx col`, `col <
rankCount bx`. With `genK22C_rankSeg_footprint_disjoint`, the `DL:120` clear share of one thread
against the own row of another is the only cross-thread conflict of the rank segments outside
thread-local cells before the DL-85 rank barrier; the clear barrier orders it (§5). -/
theorem genK22C_rankSeg_cleared_ownRow (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (bx tx : Nat) (c : Worker)
    (hctx : c.allocs = k22Allocs) (ha : AllocsScoped c)
    (h256 : L.threads = 256) (htx : tx < 256) (h8 : L.ranksPerSM ≤ 8) (f : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) f) {p : Addr}
    (hp : p ∈ (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f ∨
      p ∈ (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f)
    (hc : p ∈ k22RankCleared L rank) :
    ∃ col, col < L.rankCount bx ∧ p = k22φ L (Layout.shRankAddr rank bx tx col) := by
  have hB : p ∈ k22Extra L rank ∪ k22TokLoopW L rank bx tx c.storage := by
    rcases hp with hw | hr'
    · exact .inr ((genK22C_rankSeg_framed cfg clearCfg h hr L rank bx tx c hctx ha h256 htx
        h8 f hf).1 hw)
    · exact (genK22C_rankSeg_read cfg clearCfg h hr L rank bx tx c hctx ha h256 htx h8 f
        ⟨hf, hs⟩).2.1 hr'
  obtain ⟨hreg, b, hsp⟩ := k22RankCleared_region hc
  rcases hB with (⟨c', t', hl⟩ | ⟨b', -, -, h'⟩ | ⟨-, h'⟩) | (hl | ⟨t, -, col, -, rfl⟩) |
      ⟨col, hcol, rfl⟩
  · rw [hsp] at hl; cases hl
  · rw [hreg] at h'; exact absurd h' (by decide)
  · rw [hreg] at h'; exact absurd h' (by decide)
  · obtain ⟨c', t', hl⟩ := hl.1; rw [hsp] at hl; cases hl
  · rw [k22φ_tok] at hreg; simp at hreg
  · exact ⟨col, hcol, rfl⟩

/-! ## 5. Ordering at the barriers -/

/-- UNSIGNED. **The generated halves of one barrier call form a round edge.** On a launch whose
roster of the block phase object of CTA `c` has 256 distinct members and whose initial count is 0,
the arrival `SyncCut.half c 256 (2m)` of `a` at position `i` and the return
`SyncCut.half c 256 (2m + 1)` of `b` at position `j` form a `RoundEdge` with round `m + 1`, given
`RoundEdge`'s counting clauses: the return threshold `(m + 1) * 256` is `k * members.length`. -/
theorem syncCut_roundEdge {P : Type} {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    {c : Cta} {m : Nat} {a b : Agent} {members : List Agent}
    (hros : l.roster (SyncCut.phaseObject c 256) = some members) (hlen : members.length = 256)
    (hnd : members.Nodup) (ha : a ∈ members) (hb : b ∈ members)
    (hinit : l.initialCount (SyncCut.phaseObject c 256) = 0) (hij : i < j)
    (hi : (h[i]? >>= Occurrence.event?) = some (a, SyncCut.half c 256 (2 * m)))
    (hj : (h[j]? >>= Occurrence.event?) = some (b, SyncCut.half c 256 (2 * m + 1)))
    (honly : ∀ x ∈ h.take j, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?,
      bump.counter = SyncCut.phaseObject c 256 → ae.1 ∈ members ∧
        ae.2 = .bump ⟨SyncCut.phaseObject c 256, .add, 1, .atomic .cta .release⟩)
    (harr : let arrivals := (fun (n : Nat) (who : Agent) =>
        ((h.take n).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = who ∧
            ae.2.bump? = some ⟨SyncCut.phaseObject c 256, .add, 1, .atomic .cta .release⟩)));
      arrivals (i + 1) a = m + 1 ∧ ∀ who ∈ members, m + 1 ≤ arrivals j who)
    (hpairs : Mode.Pairs l.reach p a b (.atomic .cta .release) (.atomic .cta .acquire)) :
    RoundEdge l h p i j := by
  rw [Cursor.half_even] at hi
  rw [Cursor.half_odd] at hj
  exact ⟨SyncCut.phaseObject c 256, a, b, .atomic .cta .release, .atomic .cta .acquire, members,
    m + 1, by simp [SyncCut.phaseObject], hros, hnd, ha, hb, hinit, Nat.succ_pos m, hij, hi,
    by rw [hlen]; exact hj, honly, harr, hpairs⟩

/-- UNSIGNED. **Ordering across a barrier.** If `x` precedes the arrival of its thread in program
order, the arrival and the return of another thread form a round edge, and the return precedes `y`
in that thread's program order, then `x` happens before `y`. -/
theorem hb_across_round {P : Type} {l : Launch P} {h : History} {p : Addr} {i a w j : Nat}
    {x xa xw y : Occurrence} {A B : Agent}
    (hia : i < a) (hx : h[i]? = some x) (hxa : h[a]? = some xa)
    (hpx : x.program? = some A) (hpa : xa.program? = some A)
    (hRE : RoundEdge l h p a w)
    (hwj : w < j) (hxw : h[w]? = some xw) (hy : h[j]? = some y)
    (hpw : xw.program? = some B) (hpy : y.program? = some B) :
    HB l h p i j := by
  have hround : HB l h p a w := by
    have ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, haw, _⟩ := hRE
    exact .single ⟨xa, xw, hxa, hxw, haw, Or.inr (Or.inl hRE)⟩
  exact Relation.TransGen.trans (.single ⟨x, xa, hx, hxa, hia, Or.inl ⟨A, hpx, hpa⟩⟩)
    (Relation.TransGen.trans hround (.single ⟨xw, y, hxw, hy, hwj, Or.inl ⟨B, hpw, hpy⟩⟩))

/-! ## 6. The thread-scoped local bound (round 2, step 1) -/

/-- UNSIGNED. The cells worker `c` may touch: every cell that is not thread-local, and the
thread-local cells of `c`'s own thread. Two threads' sets meet only outside thread-local cells. -/
def ownCells (c : Worker) : Set Addr :=
  {p | ∀ cta t, p.space = .local cta t → cta = c.cta ∧ t = c.tid.getD 0}

/-- UNSIGNED. **The thread-scoped form of `LocalAllocsIn`.** Only the thread-local cells of `c`'s
own thread (`.local c.cta (c.tid.getD 0)`) in each name's storage region must lie in `W`; the
allocation rule `Fx.bounded_allocLocalAt` needs no more. -/
def LocalAllocsAt (c : Worker) (Ns : List Name) (W : Set Addr) : Prop :=
  ∀ n ∈ Ns, ∀ p : Addr, p.space = .local c.cta (c.tid.getD 0) → p.region = ⟨c.storage n⟩ → p ∈ W

theorem localAllocsAt_ownCells (c : Worker) (Ns : List Name) :
    LocalAllocsAt c Ns (ownCells c) := by
  intro n _ p hp _ cta t h
  rw [hp] at h
  injection h with h1 h2
  exact ⟨h1.symm, h2.symm⟩

/-- A thread-local allocation binds a region in its own thread's storage (`Fx.bounded_allocLocalL`
with the thread-scoped premise). -/
theorem Fx.bounded_allocLocalAt {Ns : List Name} {W : Set Addr} (c : Worker)
    (hW : LocalAllocsAt c Ns W) (a : Allocation) (ha : threadLocalForm a.form = Bool.true) :
    Fx.Bounded (RegionsIn Ns W) W Set.univ (allocFx c a) := by
  intro f hf
  refine ⟨fun _ h => h.elim, fun _ _ => trivial, fun g hg => ?_⟩
  obtain ⟨r, rfl, hb⟩ := allocate_eq c f g a hg
  intro m hm r' hmem
  rcases List.mem_cons.1 hmem with he | hmem
  · simp only [Prod.mk.injEq, Expr.Scalar.region.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    intro p ⟨hs, hreg⟩
    rw [hb] at hs hreg
    refine hW _ hm p ?_ hreg
    rw [hs]
    obtain ⟨n, form⟩ := a
    cases form <;> simp_all [threadLocalForm, Allocation.addr, AllocForm.space]
  · exact hf m hm r' hmem

theorem stmtFx_boundedAt_assign {Nr : List Name} {X : Set Addr} (ctx : Worker)
    (hW : LocalAllocsAt ctx Nr X) (lib : Ops.Library) (dst : Place) (x : Value)
    (h : segOk ctx.allocs Nr (.assign dst x) = Bool.true)
    (hr : stmtReadsOk Nr (.assign dst x) = Bool.true) :
    Fx.Bounded (RegionsIn Nr X) X X (stmtFx ctx (.assign dst x) lib) := by
  refine Fx.bounded_reads (R' := Set.univ) ?_ fun f hf p hp => ?_
  · rcases dst with n | ⟨n, cs⟩ | _
    · cases x
      case call callee args =>
        simp only [segOk] at h
        simp only [stmtFx]
        split
        · rename_i a ha
          rw [ha] at h
          exact Fx.bounded_allocLocalAt ctx hW a h
        · exact Fx.bounded_assignVar
      all_goals exact Fx.bounded_assignVar
    · simp only [segOk, List.contains_iff_mem] at h
      exact Fx.bounded_regionStore h
    · simp [segOk] at h
  · rcases dst with n | ⟨n, cs⟩ | _
    · exact valReads_sub hf x (by simpa [stmtReadsOk] using hr)
        (stmtFx_assignVar_reads ctx lib n x f hp)
    · simp only [stmtReadsOk, Bool.and_eq_true] at hr
      have hp' : p ∈ Expr.evalReads f x ∪ Expr.indexReads f cs := hp
      exact Set.union_subset (valReads_sub hf x hr.1) (idxReads_sub hf cs hr.2) hp'
    · simp [segOk] at h

mutual
/-- UNSIGNED helper. **The read calculus with the thread-scoped premise** (`stmtFx_boundedR` with
`LocalAllocsAt` for `localCells ⊆ X`). -/
theorem stmtFx_boundedRAt {Nr : List Name} {X : Set Addr} (ctx : Worker)
    (hW : LocalAllocsAt ctx Nr X) (plan : Ops.FillPlan) : ∀ s : Statement,
      segOk ctx.allocs Nr s = Bool.true → stmtReadsOk Nr s = Bool.true →
      Fx.Bounded (RegionsIn Nr X) X X
        (stmtFx ctx s (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | .assign dst x, h, hr => stmtFx_boundedAt_assign ctx hW _ dst x h hr
  | .update dst op x, h, hr => by
    rcases dst with n | ⟨n, cs⟩ | _
    · simp [segOk] at h
    · simp only [segOk, List.contains_iff_mem] at h
      simp only [stmtReadsOk, Bool.and_eq_true] at hr
      refine Fx.bounded_reads (Fx.bounded_regionUpdate h) fun f hf p hp => ?_
      have hp' : p ∈ Expr.evalReads f x ∪ Expr.evalReads f (.index n cs) := hp
      exact Set.union_subset (valReads_sub hf x hr.1) (valReads_sub hf _ hr.2) hp'
    · simp [segOk] at h
  | .invoke g args, h, _ => by
    simp only [segOk] at h
    split at h
    · rename_i n hc
      rw [clearTarget?_eq hc]
      simp only [List.contains_iff_mem] at h
      refine Fx.bounded_reads (Fx.bounded_clear ctx plan h) fun f _ p hp => ?_
      simp only [stmtFx, invokeFx] at hp
      split at hp
      · rename_i k hk
        rw [clear_contract_reads ctx plan hk] at hp
        exact hp.elim
      · exact hp.elim
    · cases h
  | .loop bs iter args code, h, hr => by
    simp only [stmtReadsOk, Bool.and_eq_true] at hr
    exact Fx.bounded_loopR ctx _ hr.1
      (stmtsFx_boundedRAt ctx hW plan code (by simpa [segOk] using h) hr.2)
  | .branch c y n, h, hr => by
    simp only [segOk, Bool.and_eq_true] at h
    simp only [stmtReadsOk, Bool.and_eq_true] at hr
    exact Fx.bounded_branchR ctx _ hr.1.1 (stmtsFx_boundedRAt ctx hW plan y h.1 hr.1.2)
      (stmtsFx_boundedRAt ctx hW plan n h.2 hr.2)
  | .annotate .., h, _ | .ret .., h, _ | .kernel .., h, _ | .role .., h, _ | .assertStatic .., h, _
  | .breakLoop, h, _ | .continueLoop, h, _ | .whileLoop .., h, _ => by simp [segOk] at h

theorem stmtsFx_boundedRAt {Nr : List Name} {X : Set Addr} (ctx : Worker)
    (hW : LocalAllocsAt ctx Nr X) (plan : Ops.FillPlan) : ∀ ss : List Statement,
      segOkL ctx.allocs Nr ss = Bool.true → stmtsReadsOk Nr ss = Bool.true →
      Fx.Bounded (RegionsIn Nr X) X X
        (stmtsFx ctx ss (Ops.threadLibraryAt ctx.mode ctx.support ctx.rounding plan))
  | [], _, _ => by simp only [stmtsFx]; exact Fx.bounded_ok _ _ _
  | s :: ss, h, hr => by
    simp only [segOkL, Bool.and_eq_true] at h
    simp only [stmtsReadsOk, Bool.and_eq_true] at hr
    simp only [stmtsFx]
    exact Fx.bounded_seq (stmtFx_boundedRAt ctx hW plan s h.1 hr.1)
      (stmtsFx_boundedRAt ctx hW plan ss h.2 hr.2)
end

/-- The names the rank segment writes, allocates or reads through an index. -/
def k22SegAllNames : List Name := rankSegNames ++ k22SegReadNames

/-- `rankSeg` is covered by the write and the read rules on `k22SegAllNames` (kernel `decide`). -/
theorem genK22C_rankSeg_okAll (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) :
    segOkL k22Allocs k22SegAllNames (rankSeg cfg clearCfg) = Bool.true ∧
      stmtsReadsOk k22SegAllNames (rankSeg cfg clearCfg) = Bool.true := by
  have hc := h.inserted
  simp only [rankSeg, dl118C, genBodyC, hc, if_true]
  obtain ⟨e, r⟩ := cfg
  cases r
  · exact absurd hr Bool.false_ne_true
  cases e <;> decide +kernel

/-- UNSIGNED. **The rank segment stays in its own thread.** Under `RankClearBarrier`, with the
lowering's records, from every frame whose regions bound to the segment's names lie in
`ownCells c`, the rank segment reads and writes only inside `ownCells c`. -/
theorem genK22C_rankSeg_own (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true) (c : Worker)
    (hctx : c.allocs = k22Allocs) :
    Fx.Bounded (RegionsIn k22SegAllNames (ownCells c)) (ownCells c) (ownCells c)
      (stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)) := by
  obtain ⟨h1, h2⟩ := genK22C_rankSeg_okAll cfg clearCfg h hr
  exact stmtsFx_boundedRAt c (localAllocsAt_ownCells c _) k22Plan _ (by rw [hctx]; exact h1) h2

/-- A frame scoped to a thread agent binds no region of another thread's local space. -/
theorem regionsIn_ownCells_of_scoped {c : Worker} {g t : Nat} (hth : c.thread = some (g, t))
    {f : Expr.Frame} (hs : Expr.Scoped c.agent f.names) (Ns : List Name) :
    RegionsIn Ns (ownCells c) f := by
  intro n _ r hmem p hp cta u hl
  have hsp := hp.1
  have hv := hs n r hmem
  rw [ViewName.visible_iff_accessible, ← hsp, hl] at hv
  simp only [Worker.agent, hth, Accessible] at hv
  simp only [Worker.tid, hth, Option.map_some, Option.getD_some]
  exact ⟨hv.1.symm, hv.2.symm⟩

/-- UNSIGNED. **Full footprint disjointness of the rank segment between threads** (strengthens
`genK22C_rankSeg_footprint_disjoint`). Let workers `c` and `c'` be threads `tx` and `tx'` of rank
CTAs `bx` and `bx'` (`bx ≠ bx' ∨ tx ≠ tx'`), each starting the rank segment from a frame with the
segment invariant, scoped to its own agent (and, for the second, the read premise). No cell is
written by the first and read or written by the second. -/
theorem genK22C_rankSeg_disjoint (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' g g' : Nat} (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx') (htx : tx < 256)
    (htx' : tx' < 256) (hne : bx ≠ bx' ∨ tx ≠ tx') (c c' : Worker)
    (hth : c.thread = some (g, tx)) (hth' : c'.thread = some (g', tx'))
    (hcta : c.cta = Layout.layoutCta rank bx) (hcta' : c'.cta = Layout.layoutCta rank bx')
    (hctx : c.allocs = k22Allocs) (hctx' : c'.allocs = k22Allocs) (ha : AllocsScoped c)
    (ha' : AllocsScoped c') (f f' : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hf' : K22SegInv L rank bx' tx' (k22TokLoopW L rank bx' tx' c'.storage) f')
    (hs' : RegionsIn k22SegReadNames (k22Extra L rank) f')
    (hsc : Expr.Scoped c.agent f.names) (hsc' : Expr.Scoped c'.agent f'.names) {p : Addr}
    (hw : p ∈ (stmtsFx c (rankSeg cfg clearCfg)
      (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f)
    (hw' : p ∈ (stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).writes f' ∨
      p ∈ (stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).reads f') : False := by
  obtain ⟨cta, t, hl⟩ := genK22C_rankSeg_footprint_disjoint cfg clearCfg h hr L rank h256 h8 hb hb'
    htx htx' hne c c' hctx hctx' ha ha' f f' hf hf' hs' hw hw'
  have ho := (genK22C_rankSeg_own cfg clearCfg h hr c hctx f
    (regionsIn_ownCells_of_scoped hth hsc _)).1 hw cta t hl
  have hB := genK22C_rankSeg_own cfg clearCfg h hr c' hctx' f'
    (regionsIn_ownCells_of_scoped hth' hsc' _)
  have ho' : p ∈ ownCells c' := hw'.elim (fun h => hB.1 h) (fun h => hB.2.1 h)
  obtain ⟨e1, e2⟩ := ho
  obtain ⟨e1', e2'⟩ := ho' cta t hl
  simp only [Worker.tid, hth, hth', Option.map_some, Option.getD_some] at e2 e2'
  rw [hcta] at e1
  rw [hcta'] at e1'
  have hbx : bx = bx' := by
    have := e1.symm.trans e1'
    simp only [Layout.layoutCta, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at this
    exact this
  rcases hne with hne | hne
  · exact hne hbx
  · exact hne (e2.symm.trans e2')

/-- UNSIGNED. **`genK22C_rankSeg_disjoint` in the vocabulary of `DataRace`**: two segment
occurrences of the rank segments of two different rank-CTA threads never conflict. -/
theorem genK22C_rankSeg_noConflict_full (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    {bx tx bx' tx' g g' : Nat} (hb : L.smBegin ≤ bx) (hb' : L.smBegin ≤ bx') (htx : tx < 256)
    (htx' : tx' < 256) (hne : bx ≠ bx' ∨ tx ≠ tx') (c c' : Worker)
    (hth : c.thread = some (g, tx)) (hth' : c'.thread = some (g', tx'))
    (hcta : c.cta = Layout.layoutCta rank bx) (hcta' : c'.cta = Layout.layoutCta rank bx')
    (hctx : c.allocs = k22Allocs) (hctx' : c'.allocs = k22Allocs) (ha : AllocsScoped c)
    (ha' : AllocsScoped c') (f f' : Expr.Frame)
    (hf : K22SegInv L rank bx tx (k22TokLoopW L rank bx tx c.storage) f)
    (hf' : K22SegInv L rank bx' tx' (k22TokLoopW L rank bx' tx' c'.storage) f')
    (hs : RegionsIn k22SegReadNames (k22Extra L rank) f)
    (hs' : RegionsIn k22SegReadNames (k22Extra L rank) f')
    (hsc : Expr.Scoped c.agent f.names) (hsc' : Expr.Scoped c'.agent f'.names) (a a' : Agent)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode}
    (hx : (Occurrence.segment a
      ((stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).reads f)
      ((stmtsFx c (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c.mode c.support c.rounding k22Plan)).writes f)).access p k m)
    (hy : (Occurrence.segment a'
      ((stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).reads f')
      ((stmtsFx c' (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt c'.mode c'.support c'.rounding k22Plan)).writes f')).access p k' m')
    (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true) : False := by
  have seg : ∀ {R W : Set Addr} {b : Agent} {k : AccessKind} {m : Dist.Mode},
      (Occurrence.segment b R W).access p k m → (k = .load ∧ p ∈ R) ∨ (k = .store ∧ p ∈ W) := by
    intro R W b k m hacc
    cases k <;> cases m <;> simp only [Occurrence.access] at hacc
    · exact .inl ⟨rfl, hacc⟩
    · exact .inr ⟨rfl, hacc⟩
  rcases hwr with hk | hk
  · rcases seg hx with ⟨rfl, -⟩ | ⟨-, hpx⟩
    · simp [AccessKind.writes] at hk
    · exact genK22C_rankSeg_disjoint cfg clearCfg h hr L rank h256 h8 hb hb' htx htx' hne c c'
        hth hth' hcta hcta' hctx hctx' ha ha' f f' hf hf' hs' hsc hsc' hpx
        ((seg hy).elim (fun h => .inr h.2) (fun h => .inl h.2))
  · rcases seg hy with ⟨rfl, -⟩ | ⟨-, hpy⟩
    · simp [AccessKind.writes] at hk
    · exact genK22C_rankSeg_disjoint cfg clearCfg h hr L rank h256 h8 hb' hb htx' htx
        (hne.imp Ne.symm Ne.symm) c' c hth' hth hcta' hcta hctx' hctx ha' ha f' f hf' hf hs
        hsc' hsc hpy ((seg hx).elim (fun h => .inr h.2) (fun h => .inl h.2))

/-! ## 7. The rank-CTA run invariant (round 2, step 2) -/

/-- The arrivals of `who` on the block phase object of CTA `c` among the first `n` occurrences of
`h`, as `RoundEdge` counts them. -/
def phaseArrivals (h : History) (c : Cta) (n : Nat) (who : Agent) : Nat :=
  ((h.take n).filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = who ∧
      ae.2.bump? = some ⟨SyncCut.phaseObject c 256, .add, 1, .atomic .cta .release⟩))

/-- UNSIGNED. **The rank-CTA run invariant** of CTA `c` on launch `l` and history `h`, for the
generated `T.sync_threads()` halves (`SyncCut.half c 256`). It supplies what `syncCut_roundEdge`
needs on every pair of positions: the roster (256 distinct members), the zero initial count, the
counting clauses (only members bump the phase object, and only with the release add of one; a
round-`m` return sees `m + 1` arrivals of every member) and the pairing of every member's release
with every member's acquire. The round of an arrival is not part of the event (every arrival half
`SyncCut.half c 256 (2 * m)` is the same bump), so it is read from the count in `ArriveAt`. -/
structure K22RankRound {P : Type} (l : Launch P) (h : History) (c : Cta) (members : List Agent) :
    Prop where
  roster : l.roster (SyncCut.phaseObject c 256) = some members
  length : members.length = 256
  nodup : members.Nodup
  init : l.initialCount (SyncCut.phaseObject c 256) = 0
  only : ∀ x ∈ h, ∀ ae ∈ x.event?, ∀ bump ∈ ae.2.bump?,
    bump.counter = SyncCut.phaseObject c 256 → ae.1 ∈ members ∧
      ae.2 = .bump ⟨SyncCut.phaseObject c 256, .add, 1, .atomic .cta .release⟩
  ret : ∀ j b m, (h[j]? >>= Occurrence.event?) = some (b, SyncCut.half c 256 (2 * m + 1)) →
    ∀ who ∈ members, m + 1 ≤ phaseArrivals h c j who
  pairs : ∀ p a b, a ∈ members → b ∈ members →
    Mode.Pairs l.reach p a b (.atomic .cta .release) (.atomic .cta .acquire)

/-- The barrier witness of an arrival: thread `A` issues an arrival on CTA `c`'s block barrier at
position `a`, and it is its `(m + 1)`-th, so its round-`m` arrival. -/
def ArriveAt (h : History) (c : Cta) (A : Agent) (m a : Nat) : Prop :=
  ∃ x, h[a]? = some x ∧ x.program? = some A ∧ x.event? = some (A, SyncCut.half c 256 (2 * m)) ∧
    phaseArrivals h c (a + 1) A = m + 1

/-- The barrier witness of a return: thread `A` issues its round-`m` return at position `w`. -/
def ReturnAt (h : History) (c : Cta) (A : Agent) (m w : Nat) : Prop :=
  ∃ x, h[w]? = some x ∧ x.program? = some A ∧
    x.event? = some (A, SyncCut.half c 256 (2 * m + 1))

/-- Position `i` comes before thread `A`'s round-`m` arrival. -/
def BeforeRound (h : History) (c : Cta) (A : Agent) (m i : Nat) : Prop :=
  ∃ a, i < a ∧ ArriveAt h c A m a

/-- Position `i` comes after thread `A`'s round-`m` return. -/
def AfterRound (h : History) (c : Cta) (A : Agent) (m i : Nat) : Prop :=
  ∃ w, w < i ∧ ReturnAt h c A m w

theorem phaseArrivals_mono (h : History) (c : Cta) (who : Agent) {n n' : Nat} (hle : n ≤ n') :
    phaseArrivals h c n who ≤ phaseArrivals h c n' who := by
  unfold phaseArrivals
  rw [show h.take n = (h.take n').take n by rw [List.take_take, Nat.min_eq_left hle]]
  exact ((List.take_sublist _ _).filterMap _).countP_le

theorem phaseArrivals_arrive {h : History} {c : Cta} {A : Agent} {m a : Nat}
    (hA : ArriveAt h c A m a) : phaseArrivals h c (a + 1) A = phaseArrivals h c a A + 1 := by
  obtain ⟨x, hx, -, he, -⟩ := hA
  unfold phaseArrivals
  rw [List.take_add_one, hx]
  simp [List.filterMap_append, List.countP_append, he, Cursor.half_even, Event.bump?]

/-- **The counting clauses order the halves.** Under the run invariant, the round-`m` arrival of a
member precedes the round-`m` return of every thread. -/
theorem K22RankRound.arrive_lt_return {P : Type} {l : Launch P} {h : History} {c : Cta}
    {members : List Agent} (R : K22RankRound l h c members) {A B : Agent} {m a w : Nat}
    (hAm : A ∈ members) (hA : ArriveAt h c A m a) (hB : ReturnAt h c B m w) : a < w := by
  have hs := phaseArrivals_arrive hA
  obtain ⟨xa, hxa, -, hea, h1⟩ := hA
  obtain ⟨xw, hxw, -, hew⟩ := hB
  have h2 := R.ret w B m (by rw [hxw]; exact hew) A hAm
  refine Nat.lt_of_not_le fun hle => ?_
  have := phaseArrivals_mono h c A hle
  omega

/-- UNSIGNED. **The rank-CTA run invariant supplies the round edge.** Under `K22RankRound`, the
round-`m` arrival of member `A` at `a` and the round-`m` return of member `B` at `w` form a
`RoundEdge` (`syncCut_roundEdge`, with `a < w` from the counting clauses). -/
theorem K22RankRound.roundEdge {P : Type} {l : Launch P} {h : History} {c : Cta}
    {members : List Agent} (R : K22RankRound l h c members) {A B : Agent} {m a w : Nat} (p : Addr)
    (hAm : A ∈ members) (hBm : B ∈ members) (hA : ArriveAt h c A m a) (hB : ReturnAt h c B m w) :
    RoundEdge l h p a w := by
  have hlt := R.arrive_lt_return hAm hA hB
  obtain ⟨xa, hxa, -, hea, hcount⟩ := hA
  obtain ⟨xw, hxw, -, hew⟩ := hB
  have hi : (h[a]? >>= Occurrence.event?) = some (A, SyncCut.half c 256 (2 * m)) := by
    rw [hxa]; exact hea
  have hj : (h[w]? >>= Occurrence.event?) = some (B, SyncCut.half c 256 (2 * m + 1)) := by
    rw [hxw]; exact hew
  exact syncCut_roundEdge R.roster R.length R.nodup hAm hBm R.init hlt hi hj
    (fun x hx => R.only x (List.mem_of_mem_take hx))
    ⟨hcount, fun who hw => R.ret w B m hj who hw⟩ (R.pairs p A B hAm hBm)

/-- UNSIGNED. **Every pair across one barrier round is ordered.** Under `K22RankRound`, if `x` at
`i` is an occurrence of member `A` before its round-`m` arrival and `y` at `j` an occurrence of
member `B` after its round-`m` return, then `x` happens before `y` (`hb_across_round`). -/
theorem K22RankRound.hb {P : Type} {l : Launch P} {h : History} {c : Cta}
    {members : List Agent} (R : K22RankRound l h c members) {A B : Agent} {m i j : Nat}
    {x y : Occurrence} (p : Addr) (hAm : A ∈ members) (hBm : B ∈ members)
    (hx : h[i]? = some x) (hpx : x.program? = some A) (hbx : BeforeRound h c A m i)
    (hy : h[j]? = some y) (hpy : y.program? = some B) (hay : AfterRound h c B m j) :
    HB l h p i j := by
  obtain ⟨a, hia, hA⟩ := hbx
  obtain ⟨w, hwj, hB⟩ := hay
  have hRE := R.roundEdge p hAm hBm hA hB
  obtain ⟨xa, hxa, hpa, -⟩ := hA
  obtain ⟨xw, hxw, hpw, -⟩ := hB
  exact hb_across_round hia hx hxa hpx hpa hRE hwj hxw hy hpw hpy

/-- **No position is after one member's round-`m` return and before an earlier-or-equal one of
another member's round-`m` arrival.** -/
theorem K22RankRound.not_after_before {P : Type} {l : Launch P} {h : History} {c : Cta}
    {members : List Agent} (R : K22RankRound l h c members) {A B : Agent} {m i j : Nat}
    (hBm : B ∈ members) (hai : AfterRound h c A m i) (hbj : BeforeRound h c B m j) (hij : i ≤ j) :
    False := by
  obtain ⟨w, hwi, hA⟩ := hai
  obtain ⟨a, hja, hB⟩ := hbj
  have := R.arrive_lt_return hBm hB hA
  omega

/-! ## 8. DRF of the rank segment and its clear barrier, at run level (round 2, step 3) -/

/-- UNSIGNED. A rank-segment occurrence of worker `cw` (thread `tx` of rank CTA `bx`): the
generated footprint of `rankSeg` from a frame with the segment invariant, the read premise and the
worker's scope. -/
def K22SegOcc (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg) (L : LayoutParams)
    (rank : Rank) (bx tx : Nat) (cw : Worker) (x : Occurrence) : Prop :=
  ∃ f : Expr.Frame, K22SegInv L rank bx tx (k22TokLoopW L rank bx tx cw.storage) f ∧
    RegionsIn k22SegReadNames (k22Extra L rank) f ∧ Expr.Scoped cw.agent f.names ∧
    x = .segment cw.agent
      ((stmtsFx cw (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt cw.mode cw.support cw.rounding k22Plan)).reads f)
      ((stmtsFx cw (rankSeg cfg clearCfg)
        (Ops.threadLibraryAt cw.mode cw.support cw.rounding k22Plan)).writes f)

/-- UNSIGNED. **Run-level DRF of the rank segment and its clear barrier in one rank CTA.** On a
history with the rank-CTA run invariant of CTA `layoutCta rank bx`, let `x` at `i < j` and `y` at
`j` be occurrences of two different threads `tx ≠ tx'` of that CTA (workers `cw`, `cw'`, members
of the roster) that access one cell `p`, one of them writing it. If the pair is

- a pre-barrier occurrence (before its thread's round-0 arrival, the clear barrier, any footprint)
  against a rank-segment occurrence after the other thread's round-0 return, or
- a rank-segment occurrence after its thread's round-0 return against a pre-barrier occurrence, or
- two rank-segment occurrences,

then it is not a race: `x` happens before `y` (the first class, `K22RankRound.hb` with `m = 0`),
and the other two classes do not occur (`K22RankRound.not_after_before`,
`genK22C_rankSeg_noConflict_full`). -/
theorem genK22C_rankRound_noRace (cfg : K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (h : RankClearBarrier clearCfg) (hr : cfg.rankBarrier = Bool.true)
    (L : LayoutParams) (rank : Rank) (h256 : L.threads = 256) (h8 : L.ranksPerSM ≤ 8)
    {P : Type} {l : Launch P} {hist : History} {members : List Agent} {bx : Nat}
    (R : K22RankRound l hist (Layout.layoutCta rank bx) members)
    {tx tx' g g' : Nat} (hb : L.smBegin ≤ bx) (htx : tx < 256) (htx' : tx' < 256)
    (hne : tx ≠ tx') (cw cw' : Worker)
    (hth : cw.thread = some (g, tx)) (hth' : cw'.thread = some (g', tx'))
    (hcta : cw.cta = Layout.layoutCta rank bx) (hcta' : cw'.cta = Layout.layoutCta rank bx)
    (hctx : cw.allocs = k22Allocs) (hctx' : cw'.allocs = k22Allocs) (ha : AllocsScoped cw)
    (ha' : AllocsScoped cw') (hAm : cw.agent ∈ members) (hBm : cw'.agent ∈ members)
    {i j : Nat} {x y : Occurrence} (hij : i < j) (hx : hist[i]? = some x) (hy : hist[j]? = some y)
    (hpx : x.program? = some cw.agent) (hpy : y.program? = some cw'.agent)
    {p : Addr} {k k' : AccessKind} {m m' : Dist.Mode} (hax : x.access p k m)
    (hay : y.access p k' m') (hwr : k.writes = Bool.true ∨ k'.writes = Bool.true)
    (hcls : (BeforeRound hist (Layout.layoutCta rank bx) cw.agent 0 i ∧
        AfterRound hist (Layout.layoutCta rank bx) cw'.agent 0 j ∧
        K22SegOcc cfg clearCfg L rank bx tx' cw' y) ∨
      (AfterRound hist (Layout.layoutCta rank bx) cw.agent 0 i ∧
        K22SegOcc cfg clearCfg L rank bx tx cw x ∧
        BeforeRound hist (Layout.layoutCta rank bx) cw'.agent 0 j) ∨
      (K22SegOcc cfg clearCfg L rank bx tx cw x ∧ K22SegOcc cfg clearCfg L rank bx tx' cw' y)) :
    HB l hist p i j := by
  rcases hcls with ⟨hbx, hay', -⟩ | ⟨hai, -, hbj⟩ | ⟨⟨f, hf, hs, hsc, rfl⟩, ⟨f', hf', hs', hsc', rfl⟩⟩
  · exact R.hb p hAm hBm hx hpx hbx hy hpy hay'
  · exact (R.not_after_before hBm hai hbj hij.le).elim
  · exact (genK22C_rankSeg_noConflict_full cfg clearCfg h hr L rank h256 h8 hb hb htx htx'
      (.inr hne) cw cw' hth hth' hcta hcta' hctx hctx' ha ha' f f' hf hf' hs hs' hsc hsc'
      cw.agent cw'.agent hax hay hwr).elim

/-! ## 9. The run invariant is satisfiable with an arrival -/

/-- The 256 threads `0 … 255` of group 0 of CTA `c`. -/
def k22Members (c : Cta) : List Agent := (List.range 256).map fun t => .thread c 0 t

/-- UNSIGNED. **Non-vacuity of `K22RankRound`.** On any launch, once its roster is `k22Members c`
and its initial counts are zero, the history of one arrival of thread 0 satisfies the run invariant,
and that arrival is a round-0 witness (`ArriveAt`). -/
theorem k22RankRound_nonvacuous {P : Type} (l : Launch P) (c : Cta) :
    K22RankRound { l with roster := fun _ => some (k22Members c), abstractInitial := fun _ => 0 }
        [.issued (.thread c 0 0) ⟨.thread c 0 0, SyncCut.half c 256 0, .noValue⟩] c
        (k22Members c) ∧
      ArriveAt [.issued (.thread c 0 0) ⟨.thread c 0 0, SyncCut.half c 256 0, .noValue⟩] c
        (.thread c 0 0) 0 0 := by
  have hmem : ∀ a ∈ k22Members c, ∃ t, a = .thread c 0 t := by
    intro a ha
    obtain ⟨t, -, rfl⟩ := List.mem_map.1 ha
    exact ⟨t, rfl⟩
  refine ⟨⟨rfl, by simp [k22Members], List.Nodup.map (fun a b e => by injection e)
      List.nodup_range, by simp [Launch.initialCount, SyncCut.phaseObject], ?_, ?_, ?_⟩, ?_⟩
  · intro x hx ae hae bump hb _
    simp only [List.mem_singleton] at hx
    subst hx
    simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
    subst hae
    exact ⟨by simp [k22Members], by simp [SyncCut.half]⟩
  · intro j b m hj
    rw [Cursor.half_odd] at hj
    cases j with
    | zero => simp [Occurrence.event?, SyncCut.half] at hj
    | succ j => simp at hj
  · intro p a b ha hb
    obtain ⟨t, rfl⟩ := hmem a ha
    obtain ⟨u, rfl⟩ := hmem b hb
    simp [Mode.Pairs, Scope.covers, MemOrder.releases, MemOrder.acquires, Agent.cta?]
  · exact ⟨_, rfl, rfl, by simp [Occurrence.event?, SyncCut.half],
      by simp [phaseArrivals, Occurrence.event?, SyncCut.half, Event.bump?]⟩

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
