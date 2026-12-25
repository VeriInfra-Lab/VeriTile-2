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

**Not covered:** thread-local cells. `k22TokLoopW` bounds a thread's local writes by every
thread-local cell of the storage regions (`k22LocalW`, `LocalAllocsIn` quantifies over every
`.local c t`), so the frames do not separate two threads' local cells; that needs a thread-scoped
form of `LocalAllocsIn` (the allocation rule `Fx.bounded_allocLocalL` uses only the worker's own
`.local` space). Also not covered: the head `DL:78–120` and the expert segment, the reductions after
the DL-85 barriers, the run-level step (that every generated race has the two occurrences and the
barrier witnesses used here), the roster and counting clauses of `syncCut_roundEdge` on the
generated launch's runs, and so `DRF` itself; `SoundLaunch`. -/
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

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
