import bench.tilelang.deepep_v1.GeneratedK22Drf

/-! # K22: data-race freedom of the generated launch through the simulation (#2597, writer 1)

UNSIGNED, candidate. Round 61 of K22 writer 1. This module adds the step the independent premise
review of `k22WFR_localStepR_pinnedBWB` (writer 2's module, round 41) found missing: no theorem
carried the hand launch's data-race freedom through the simulation. It imports writer 2's module
and changes no file of either writer, no signed statement, no frozen definition, no ledger result
and no limits-table state.

**The hand theorem.** `Layout.k22_correct L rank cfg hDL85 clearCfg hClear σ₀` (the full
parametric K22 theorem, `GetDispatchLayoutContract.lean`) concludes, for the hand launch
`k22Launch L rank cfg` from `σ₀`: `SoundLaunch`, `DRF`, no `Fault` on any run,
`CanCompleteFromEveryPrefix`, `Completes` and `ImplementsAll … (K22LayoutPost L rank σ₀)`. Its
`DRF` component is `Layout.k22_drf L rank cfg hDL85 σ₀`: on every run of the hand launch from its
initial configuration, the history has no `DataRace` (two accesses to one cell, at least one a
write, not atomic for their owners, and not ordered by `HB`). The simulation's hand launch is
`k22Launch (k22WL tk) 0 {}`, and `{}` meets `DL85CompilerBarrier` (`dl85CompilerBarrier_satisfiable`).

**What is proved here.**
1. `k22_generated_drf_of_reflect`: `DRF` of the generated launch from `k22WMemTk tk`, under the
   four premises of `k22WFR_localStepR_pinnedBWB` (`hrng`, `hc`, `hesc`, `hDL`) and the one named
   transfer premise `K22RaceReflect`. Every generated run is matched (`genK22C_sim_run_fwdR`, from
   `pinnedBWB` and the initial relation `k22WF_reach_initial`) by a hand run to a reachable pair;
   `K22RaceReflect` turns a generated race at that pair into a hand race, which `k22_drf` excludes.
2. `k22Occ_access`: **the simulation keeps the access footprint.** An access of a generated
   occurrence related by `K22Occ` to a block of hand occurrences is a plain access of a segment,
   and its cell is generated-only (`k22Extra`, or the clear class `k22Cleared` written by a
   segment with no hand block) or the `k22φ` image of a cell the block accesses (a store for a
   generated store; a load or a store for a generated load). Barrier halves and deliveries access
   nothing. `histRel_get` reads the block of one history position off `HistRel`.
3. `k22_race_footprint`: at every related pair, each access of a generated `DataRace` witness has
   a block at its own history position in the hand history's events, in the cases of item 2.
   `k22_race_handPositions`: such a race is on a generated-only cell, or it has two hand
   occurrences at positions `i' < j'` of the hand history (the blocks' order is kept through the
   concatenation and the filter `handEvents`), accessing cells with the race cell as `k22φ` image,
   plainly, at least one by a store.
4. `k22_generated_drf_nonvacuous`: the premises are jointly satisfiable apart from `hDL`, as in
   `k22WFR_pinnedBWB_nonvacuous` (`hrng` for `k22WTkDemo`; `hc` and `hesc` by the `#guard`s of
   writer 2's module), the conclusion quantifies over a run with a non-empty history, and the
   antecedent of `K22RaceReflect` is met at a pair with a non-empty generated history.

**`k22_generated_drf` with only the four premises: proved in round 65** (last section), from
`k22_generated_drf_of_noEarlyFinish` and writer 2's `GeneratedLayout.k22_noEarlyFinish` (premise
`hc`). Until round 64 it was `k22_generated_drf_of_reflect` with `K22RaceReflect` open; the rounds
below show how that premise was reduced.

**The single missing lemma: `K22RaceReflect`.** At every pair reachable from the initial pair, a
generated `DataRace` gives a hand `DataRace`. Item 3 supplies the footprint half, in hand
positions. What it still needs: (a) for a race on a mirrored cell, the two hand occurrences of
`k22_race_handPositions` form a hand race on `q1`, which needs `k22φ` one-to-one on the two cells
(`q1 = q2`) and `HB` of the hand history at `i'`, `j'` to give `HB` of the generated history at
`i`, `j` (the hand barrier events on phase `.phase c j` against the generated halves
`SyncCut.half c 256 k`; plain modes are never atomic); (b) no race on a
generated-only cell (thread-private names, the rank CTA's expert scratch, the read-only
`topk_idx`, and the clear class before the clear barrier), which has no hand counterpart, so the
hand `DRF` says nothing about it. Writer 2's module proves parts of (b) for the rank CTA directly
on the generated launch (§8, §12, §15).

**Round 62: the decomposition of `K22RaceReflect`** (last section). A race is on one cell.
- Part (b), cell level, is the named premise `K22GenOnlyNoRaceW1` (writer 2's `k22_genOnly_noRace`):
  two accesses to a `k22Extra` or `k22Cleared` cell are ordered by the generated `HB`.
- Part (2), the mixed case, splits. Its `k22Extra` half holds (`k22φ_written_not_extra`: the image of
  a cell K22 writes is not in `k22Extra`). Its `k22Cleared` half is false as a disjointness claim
  (`k22Cleared_meets_image`, candidate): the clear class is the image of the hand count buffers, so
  a clear store and a mirrored store meet on one cell, ordered by the clear barrier. Such races go to
  `K22GenOnlyNoRaceW1`.
- Part (1), `K22RaceReflectHand` (a race on any other cell gives a hand race), is proved from the
  named premise `K22HBCarry` (`k22_raceReflectHand_of_carry`). The hand access classes
  (`k22Hand_access`, by the run invariant `K22HandAccInv`) and `k22φ_written_inj` make the two hand
  cells one cell; two occurrences of one generated program are ordered by program order.
- `K22HBCarry` is the cross-thread carry of hand `HB` to generated `HB`, at the two positions. It is
  not derived from `K22SimRel`: `OccSim` lets a segment's block hold any hand events of its thread,
  barrier events and events after the thread's hand barrier included. Only the footprint constrains
  them, and `seen` only the clear clause. So a hand round edge between the two hand occurrences has no
  generated half at a known position.
- `k22_raceReflect_of_hand_genOnly` gives `K22RaceReflect`, and `k22_generated_drf_of_carry_genOnly`
  gives `DRF` from `hrng`, `hc`, `hesc`, `hDL`, `K22HBCarry` and `K22GenOnlyNoRaceW1`. Its conclusion and
  its other premises are those of `k22_generated_drf_of_reflect`, so `k22_generated_drf_nonvacuous`
  applies to it unchanged.

**Round 63: `K22HBCarry` on the generated side (route (ii))** (last section). The cross-thread pairs
on a mirrored cell are a count store (`DL:101` into `tokens_per_expert_per_thread`, `DL:143` into
`tokens_per_rank_per_thread`) against another thread's reduction load of the same buffer (`DL:106`,
`DL:149`) in one CTA (`k22Hand_cls`, `k22W_hand_pair`; the output counts and `is_token_in_rank` have
one writer each). The DL-85 barrier halves `SyncCut.half c 256 (2 · k22J)` and `(2 · k22J + 1)` order
them: the store's thread is before its arrival (`k22W_store_count`, from the hand stage order
`k22Hand_rank_mono` and the return's block `k22Occ_return_block`), the load's thread after its return
(`k22W_load_count`), and `k22W_rounds_hbR` gives `HB`. `k22HBCarry_of_noEarlyFinish` proves
`K22HBCarry` from one generated-side premise, `K22NoEarlyFinish` (no table thread finishes before its
barrier's return); the relation does not give it, since `Nested.program` finishes a thread whose walk
faults. `k22_generated_drf_of_noEarlyFinish_genOnly` gives `DRF` from `hrng`, `hc`, `hesc`, `hDL`,
`K22NoEarlyFinish` and `K22GenOnlyNoRaceW1`.

**Round 64: part (b) from writer 2** (last section). `K22GenOnlyNoRaceW1` is writer 2's
`K22GenOnlyNoRace` by `rfl` (`k22GenOnlyNoRaceW1_eq`), so writer 2's `k22_genOnly_noRace` discharges
it (`k22GenOnlyNoRaceW1_holds`). `k22_generated_drf_of_noEarlyFinish` gives `DRF` from `hrng`, `hc`,
`hesc`, `hDL` and `K22NoEarlyFinish` only; `k22_generated_drf_of_noEarlyFinish_nonvacuous` is its
non-vacuity apart from `hDL` and `K22NoEarlyFinish`.

**Round 65: the final statement** (last section). `k22_generated_drf` gives `DRF` of the generated
launch from `k22WMemTk tk` under `hrng`, `hc`, `hesc` and `hDL` only:
`k22_generated_drf_of_noEarlyFinish` with `K22NoEarlyFinish` discharged by writer 2's
`GeneratedLayout.k22_noEarlyFinish tk env0 initH hc`. `k22_generated_drf_nonvacuous'` is its
non-vacuity: `hrng` holds for `k22WTkDemo`, and the conclusion has a run with a non-empty history
under `hrng` and `hc`. **Round 66:** `k22_generated_drf_nonvacuousJoint` states, from the binders
of `k22_generated_drf` and no other premise, its conclusion together with writer 2's witness
`k22_generated_drf_nonvacuousRun` (#2915, merged): a run of the same launch from the same initial
configuration whose history holds a conflicting pair of two threads (a plain store and a plain load
of one cell) ordered by `HB` through the fired DL-85 wait. `hc`, `hesc` and `hDL` are premises
here; `GeneratedK22DrfClosed` proves them (#3025, #3022).

**Restrictions (from the premise review of `pinnedBWB`, with the corrections of the premise review
of `k22_generated_drf`, item 6).**
- the fixed layout `k22WL tk`: 8 ranks, 64 tokens, 32 experts, top-8, 256 threads, 8 expert CTAs
  and 1 rank CTA;
- rank 0 only, on the one-rank memory `k22WMemTk tk`, where every cell other than `topk_idx` is
  the default;
- `topk_idx` (`tk`) symbolic only within `int32` (`hrng`);
- `num_tokens = 64` (`k22WVals`);
- the roster environment `k22WEnvR env0` (each CTA's roster is its 256 threads, the abstract
  initial counts are 0; every other field of `env0` is arbitrary);
- the barrier-inserted program only (`k22WCfg = {}`: the DL-85 barriers; `k22WClear = {}`: own-row
  clears and the clear barriers, `RankClearBarrier`);
- only rank-0 agents, 1-D thread coordinates: the thread table maps only rank 0's agents (agents
  of other ranks have no entry and run the blocked program), and a thread's coordinates are
  `threadCoord [tx, 0, 0]`, warp `tx / 32`;
- `hc`, `hesc` and `hDL` are premises of the theorems in this module. `GeneratedK22DrfClosed`
  proves them (#3025: `LoweredAllocs k22WCfg` and `K22EscapeLabels`; #3022: `DL135StepScoped`), and
  its `k22_generated_drf_closed` and `k22_generated_drf_nonvacuousJoint_closed` bind only `tk`,
  `hrng`, `env0` and `initH`.

**Names.** After #3022, `ScopedCursorsW`, `DL135StepScoped` and `scopedCursorsW_initial` exist both
in `VeriTile.TileLang.Scale` and in the bench namespace. This module does not open
`VeriTile.TileLang.Scale` and writes those names fully qualified. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer
open VeriTile.Dist
open VeriTile.Bench.TileScaleDeepEPV1.Layout (LayoutParams)
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
  (genLaunchC k22WEnvR k22WMemTk k22WThreadsF k22WVals k22WCfg k22WClear k22WL K22Reach
   K22SimRel K22Occ K22ThreadSim OccSim HistRel handEvents k22φ k22Extra k22Cleared LoweredAllocs
   K22EscapeLabels k22WTkDemo)

/-- UNSIGNED helper (round 61). **The transfer premise, the single missing lemma.** At every pair
`(s, u)` reachable from the initial pair of the K22 simulation at `k22WL tk`, rank 0 and
`k22WEnvR env0`, a data race in the generated history gives a data race in the hand history. -/
def K22RaceReflect (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit) (initH : DistState) :
    Prop :=
  ∀ {s u}, K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk))
      ((Layout.k22Launch (k22WL tk) 0 {}).initial initH) s u →
    DataRace (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      s.history →
    DataRace (Layout.k22Launch (k22WL tk) 0 {}) u.history

/-- UNSIGNED (round 61, candidate). **`DRF` of the generated K22 launch through the simulation**,
from the four premises of `k22WFR_localStepR_pinnedBWB` and the named transfer premise
`K22RaceReflect`. Restrictions: see the module docstring (layout `k22WL`, rank 0 on one-rank
memory, `int32` `tk`, `num_tokens = 64`, roster `k22WEnvR`, barrier-inserted configs, hand-initial
`u0`). -/
theorem k22_generated_drf_of_reflect (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env0 : Dist.Launch Unit) (initH : DistState)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels)
    (hDL : VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.DL135StepScoped)
    (hT : K22RaceReflect tk env0 initH) :
    DRF (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      (k22WMemTk tk) := by
  intro sched final hrun hrace
  have hR0 := VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.simReach_rel
    (VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.k22WF_reach_initial tk (k22WEnvR env0)
      (VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.k22WMemTk_numRanks tk) k22WCfg k22WClear
      hc initH (k22WMemTk tk))
  obtain ⟨cs', u, hru, -, hreach⟩ :=
    VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.genK22C_sim_run_fwdR _ _ _ _ _ _ _ initH
      (VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.k22WFR_localStepR_pinnedBWB tk hrng env0
        initH hc hesc hDL) hR0 hrun
  exact Layout.k22_drf (k22WL tk) 0 {} Layout.dl85CompilerBarrier_satisfiable initH cs' u hru
    (hT hreach hrace)

/-- UNSIGNED helper (round 61). The block of one position of a history related by `HistRel`. -/
theorem histRel_get {Occ : List Occurrence → Occurrence → List Occurrence → Prop} :
    ∀ {pre h : List Occurrence} {bs : List (List Occurrence)}, HistRel Occ pre h bs →
      ∀ {i : Nat} {x : Occurrence}, h[i]? = some x →
        ∃ b, bs[i]? = some b ∧ Occ (pre ++ h.take i) x b
  | _, [], [], _, i, x, hx => by simp at hx
  | _, [], _ :: _, hR, _, _, _ => hR.elim
  | _, _ :: _, [], hR, _, _, _ => hR.elim
  | pre, y :: ys, b :: bs, hR, 0, x, hx => by
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hx
      subst hx
      exact ⟨b, rfl, by simpa using hR.1⟩
  | pre, y :: ys, b :: bs, hR, i + 1, x, hx => by
      obtain ⟨b', hb, hO⟩ := histRel_get hR.2 (i := i) (by simpa using hx)
      exact ⟨b', by simpa using hb, by simpa [List.append_assoc] using hO⟩

/-- UNSIGNED helper (round 61). **The simulation keeps the access footprint.** An access of a
generated occurrence related by `K22Occ` to the hand block `ys` is a plain access of a segment
`.segment a R W`: a store of a cell of `W` that is generated-only (`k22Extra`, or the clear class
written by a segment with no hand block) or the `k22φ` image of a cell some occurrence of `ys`
stores; or a load of a cell of `R` that is in `k22Extra` or the `k22φ` image of a cell some
occurrence of `ys` loads or stores. Barrier halves and deliveries access nothing. -/
theorem k22Occ_access {L : LayoutParams} {rank : Rank} {pre : List Occurrence} {x : Occurrence}
    {ys : List Occurrence} (hO : K22Occ L rank pre x ys) {p : Addr} {k : AccessKind} {m : Mode}
    (hA : x.access p k m) :
    m = .plain ∧ ∃ a R W, x = .segment a R W ∧
      ((k = .store ∧ p ∈ W ∧ (p ∈ k22Extra L rank ∨ (ys = [] ∧ p ∈ k22Cleared L rank) ∨
          ∃ q, p = k22φ L q ∧ ∃ y ∈ ys, y.access q .store .plain)) ∨
       (k = .load ∧ p ∈ R ∧ (p ∈ k22Extra L rank ∨
          ∃ q, p = k22φ L q ∧ ∃ y ∈ ys, y.access q .load .plain ∨ y.access q .store .plain))) := by
  obtain ⟨bx, g, tx, -, hS⟩ := hO
  cases x with
  | segment a R W =>
    obtain ⟨-, -, -, hW, hR⟩ := hS
    cases k <;> cases m <;> simp only [Occurrence.access] at hA
    · exact ⟨rfl, a, R, W, rfl, .inr ⟨rfl, hA, (hR p hA).imp_right
        fun ⟨q, hq, y, hy, hyq⟩ => ⟨q, hq, y, hy, hyq⟩⟩⟩
    · refine ⟨rfl, a, R, W, rfl, .inl ⟨rfl, hA, ?_⟩⟩
      rcases hW p hA with h | ⟨h0, -, h⟩ | h
      · exact .inl h
      · exact .inr (.inl ⟨h0, h⟩)
      · exact .inr (.inr h)
  | issued b e =>
    have hev : ∃ c n kk, e.event = VeriTile.TileLang.Scale.SyncCut.half c n kk := by
      rcases hS with ⟨-, kk, -, he⟩ | ⟨e', -, -, kk, -, he, -⟩
      · exact ⟨_, _, kk, he⟩
      · exact ⟨_, _, kk, he⟩
    obtain ⟨c, n, kk, he⟩ := hev
    exact absurd hA (VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.syncCut_half_noAccess
      (x := .issued b e) (a := e.actor) (c := c) (n := n) (k := kk)
      (by simp [Occurrence.event?, he]) p k m)
  | delivered => exact hS.elim

/-- UNSIGNED helper (round 61). **The footprint of a generated race at a related pair.** Each of
the two accesses of a `DataRace` witness of the generated history, at positions `i < j`, has the
hand block at its own position (the blocks' concatenation is the hand history's events), and the
cases of `k22Occ_access` hold for it against that block. -/
theorem k22_race_footprint {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option VeriTile.TileLang.Scale.ScaleArgs} {vals : List (Lean.Name × Int)}
    {cfg : Layout.K22BarrierCfg} {clearCfg : Layout.K22ClearCfg} {L : LayoutParams} {rank : Rank}
    {initH : DistState} {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC} (hrel : K22SimRel cfg clearCfg L rank initH s u)
    (hrace : DataRace (genLaunchC env σ threads vals cfg clearCfg) s.history) :
    ∃ bs : List (List Occurrence), handEvents u.history = bs.flatten ∧
      ∃ i j x y p k k' m m' bi bj, i < j ∧ s.history[i]? = some x ∧ s.history[j]? = some y ∧
        bs[i]? = some bi ∧ bs[j]? = some bj ∧ x.access p k m ∧ y.access p k' m' ∧
        (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
        ¬ HB (genLaunchC env σ threads vals cfg clearCfg) s.history p i j ∧
        K22Occ L rank (s.history.take i) x bi ∧ K22Occ L rank (s.history.take j) y bj := by
  obtain ⟨bs, hfl, hH⟩ := hrel.histSim
  obtain ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, hAx, hAy, hW, -, hNoHB⟩ := hrace
  obtain ⟨bi, hbi, hOi⟩ := histRel_get hH hx
  obtain ⟨bj, hbj, hOj⟩ := histRel_get hH hy
  exact ⟨bs, hfl, i, j, x, y, p, k, k', m, m', bi, bj, hij, hx, hy, hbi, hbj, hAx, hAy, hW, hNoHB,
    by simpa using hOi, by simpa using hOj⟩

/-- UNSIGNED helper (round 61). An entry of a sublist is an entry of the list. -/
theorem getElem?_of_sublist {α : Type} {l1 l2 : List α} (hs : l1.Sublist l2) {n : Nat} {a : α}
    (ha : l1[n]? = some a) : ∃ m : Nat, l2[m]? = some a :=
  List.mem_iff_getElem?.mp (hs.subset (List.mem_of_getElem? ha))

/-- UNSIGNED helper (round 61). Two entries of a sublist in order are two entries of the list in
the same order. -/
theorem sublist_getElem?_pair {α : Type} {l1 l2 : List α} (hs : l1.Sublist l2) :
    ∀ {P1 P2 : Nat} {a b : α}, P1 < P2 → l1[P1]? = some a → l1[P2]? = some b →
      ∃ i j : Nat, i < j ∧ l2[i]? = some a ∧ l2[j]? = some b := by
  induction hs with
  | slnil => intro P1 P2 a b _ ha _; simp at ha
  | cons c _ ih =>
    intro P1 P2 a b h12 ha hb
    obtain ⟨i, j, hij, hi, hj⟩ := ih h12 ha hb
    exact ⟨i + 1, j + 1, by omega, by simpa using hi, by simpa using hj⟩
  | cons₂ c hs' ih =>
    intro P1 P2 a b h12 ha hb
    cases P2 with
    | zero => omega
    | succ P2 =>
      cases P1 with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at ha
        subst ha
        obtain ⟨m, hm⟩ := getElem?_of_sublist hs' (n := P2) (by simpa using hb)
        exact ⟨0, m + 1, by omega, rfl, by simpa using hm⟩
      | succ P1 =>
        obtain ⟨i, j, hij, hi, hj⟩ := ih (P1 := P1) (P2 := P2) (by omega) (by simpa using ha)
          (by simpa using hb)
        exact ⟨i + 1, j + 1, by omega, by simpa using hi, by simpa using hj⟩

/-- UNSIGNED helper (round 61). An entry of `X` comes before an entry of `Y` in `X ++ Y`. -/
theorem append_getElem?_pair {α : Type} {X Y : List α} {a b : α} (ha : a ∈ X) (hb : b ∈ Y) :
    ∃ P1 P2 : Nat, P1 < P2 ∧ (X ++ Y)[P1]? = some a ∧ (X ++ Y)[P2]? = some b := by
  obtain ⟨P1, hP1, h1⟩ := List.getElem_of_mem ha
  obtain ⟨P2, hP2, h2⟩ := List.getElem_of_mem hb
  refine ⟨P1, X.length + P2, by omega, ?_, ?_⟩
  · rw [List.getElem?_append_left hP1, List.getElem?_eq_getElem hP1, h1]
  · rw [List.getElem?_append_right (by omega), Nat.add_sub_cancel_left,
      List.getElem?_eq_getElem hP2, h2]

/-- UNSIGNED helper (round 61). An entry of block `i` comes before an entry of a later block `j`
in the concatenation of the blocks. -/
theorem flatten_getElem?_pair {α : Type} {bs : List (List α)} {i j : Nat} {bi bj : List α}
    {a b : α} (hij : i < j) (hbi : bs[i]? = some bi) (hbj : bs[j]? = some bj) (ha : a ∈ bi)
    (hb : b ∈ bj) :
    ∃ P1 P2 : Nat, P1 < P2 ∧ bs.flatten[P1]? = some a ∧ bs.flatten[P2]? = some b := by
  have hX : bi ∈ bs.take (i + 1) := by
    have : (bs.take (i + 1))[i]? = some bi := by
      rw [List.getElem?_take, if_pos (by omega)]; exact hbi
    exact List.mem_of_getElem? this
  have hY : bj ∈ bs.drop (i + 1) := by
    have : (bs.drop (i + 1))[j - (i + 1)]? = some bj := by
      rw [List.getElem?_drop, show i + 1 + (j - (i + 1)) = j by omega]; exact hbj
    exact List.mem_of_getElem? this
  rw [← List.take_append_drop (i + 1) bs, List.flatten_append]
  exact append_getElem?_pair (List.mem_flatten.mpr ⟨bi, hX, ha⟩)
    (List.mem_flatten.mpr ⟨bj, hY, hb⟩)


/-- UNSIGNED helper (round 61). `k22Occ_access` on a cell outside `k22Extra` and `k22Cleared`: the
access is a plain load or store, and some occurrence of the hand block accesses a cell `q` with
`k22φ q` the accessed cell, by a store when the generated access is a store. -/
theorem mirror_of_access {L : LayoutParams} {rank : Rank} {pre : List Occurrence} {x : Occurrence}
    {ys : List Occurrence} (hO : K22Occ L rank pre x ys) {p : Addr} {k : AccessKind} {m : Mode}
    (hA : x.access p k m) (hE : p ∉ k22Extra L rank) (hC : p ∉ k22Cleared L rank) :
    m = .plain ∧ (k = .store ∨ k = .load) ∧ ∃ q y k1, p = k22φ L q ∧ y ∈ ys ∧
      y.access q k1 .plain ∧ (k = .store → k1 = .store) := by
  obtain ⟨hm, a, R, W, -, h⟩ := k22Occ_access hO hA
  refine ⟨hm, ?_⟩
  rcases h with ⟨rfl, -, h | ⟨-, h⟩ | ⟨q, hq, y, hy, hyq⟩⟩ | ⟨rfl, -, h | ⟨q, hq, y, hy, hyq⟩⟩
  · exact absurd h hE
  · exact absurd h hC
  · exact ⟨.inl rfl, q, y, .store, hq, hy, hyq, fun _ => rfl⟩
  · exact absurd h hE
  · rcases hyq with hyq | hyq
    · exact ⟨.inr rfl, q, y, .load, hq, hy, hyq, fun h => by cases h⟩
    · exact ⟨.inr rfl, q, y, .store, hq, hy, hyq, fun _ => rfl⟩

/-- UNSIGNED helper (round 61). **The footprint of a generated race in hand positions.** At a related
pair, a `DataRace` of the generated history at positions `i < j` on cell `p`, not ordered by the
generated `HB`, is on a generated-only cell (`k22Extra` or `k22Cleared`), or it has two hand
occurrences `y1`, `y2` at positions `i' < j'` of the hand history, in the hand blocks of positions
`i` and `j`, accessing cells `q1`, `q2` with `k22φ q1 = p = k22φ q2`, plainly, at least one by a
store. A hand `DataRace` on `q1` then needs exactly `q1 = q2` and `¬ HB` of the hand history at
`i'`, `j'` (part (a) of `K22RaceReflect`). -/
theorem k22_race_handPositions {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option VeriTile.TileLang.Scale.ScaleArgs} {vals : List (Lean.Name × Int)}
    {cfg : Layout.K22BarrierCfg} {clearCfg : Layout.K22ClearCfg} {L : LayoutParams} {rank : Rank}
    {initH : DistState} {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC} (hrel : K22SimRel cfg clearCfg L rank initH s u)
    (hrace : DataRace (genLaunchC env σ threads vals cfg clearCfg) s.history) :
    ∃ i j p, i < j ∧ ¬ HB (genLaunchC env σ threads vals cfg clearCfg) s.history p i j ∧
      (p ∈ k22Extra L rank ∨ p ∈ k22Cleared L rank ∨
        ∃ (q1 q2 : Addr) (k1 k2 : AccessKind) (i' j' : Nat) (y1 y2 : Occurrence), p = k22φ L q1 ∧ p = k22φ L q2 ∧ i' < j' ∧
          u.history[i']? = some y1 ∧ u.history[j']? = some y2 ∧ y1.access q1 k1 .plain ∧
          y2.access q2 k2 .plain ∧ (k1 = .store ∨ k2 = .store) ∧
          ∃ (bs : List (List Occurrence)) (bi bj : List Occurrence), handEvents u.history = bs.flatten ∧
            bs[i]? = some bi ∧ bs[j]? = some bj ∧ y1 ∈ bi ∧ y2 ∈ bj) := by
  obtain ⟨bs, hfl, i, j, x, y, p, k, k', m, m', bi, bj, hij, -, -, hbi, hbj, hAx, hAy, hW, hNoHB,
    hOi, hOj⟩ := k22_race_footprint hrel hrace
  refine ⟨i, j, p, hij, hNoHB, ?_⟩
  by_cases hE : p ∈ k22Extra L rank
  · exact .inl hE
  by_cases hC : p ∈ k22Cleared L rank
  · exact .inr (.inl hC)
  refine .inr (.inr ?_)
  obtain ⟨-, hk, q1, y1, k1, hq1, hy1, hA1, hs1⟩ := mirror_of_access hOi hAx hE hC
  obtain ⟨-, hk', q2, y2, k2, hq2, hy2, hA2, hs2⟩ := mirror_of_access hOj hAy hE hC
  obtain ⟨P1, P2, h12, hP1, hP2⟩ := flatten_getElem?_pair hij hbi hbj hy1 hy2
  rw [← hfl] at hP1 hP2
  obtain ⟨i', j', hij', hi', hj'⟩ :=
    sublist_getElem?_pair (List.filter_sublist (l := u.history)) h12 hP1 hP2
  have hst : k1 = .store ∨ k2 = .store := by
    rcases hk with rfl | rfl <;> rcases hk' with rfl | rfl
    · exact .inl (hs1 rfl)
    · exact .inl (hs1 rfl)
    · exact .inr (hs2 rfl)
    · simp [AccessKind.writes] at hW
  exact ⟨q1, q2, k1, k2, i', j', y1, y2, hq1, hq2, hij', hi', hj', hA1, hA2, hst, bs, bi, bj, hfl, hbi,
    hbj, hy1, hy2⟩

/-- UNSIGNED (round 61, candidate). **Non-vacuity of `k22_generated_drf_of_reflect`.** As in
`k22WFR_pinnedBWB_nonvacuous`: `hrng` holds for the concrete `k22WTkDemo`; `hc` and `hesc` are the
`#guard` facts of writer 2's module; `hDL` is not shown here (#3022). For every `tk` meeting `hrng`,
every `env0` and `initH`, given `hc`: the conclusion `DRF` has a run of the generated launch from
`k22WMemTk tk` with a non-empty history to speak about, and the antecedent of `K22RaceReflect` holds
at a pair with a non-empty generated history. -/
theorem k22_generated_drf_nonvacuous :
    (∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ k22WTkDemo t j ∧ k22WTkDemo t j < 2^31) ∧
    ∀ (tk : Fin 64 → Fin 8 → Int), (∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31) →
    ∀ (env0 : Dist.Launch Unit) (initH : DistState), LoweredAllocs k22WCfg →
      (∃ sched final, Run (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
          k22WClear) ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
            k22WClear).initial (k22WMemTk tk)) sched final ∧ final.history ≠ []) ∧
      ∃ s u, K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
          (k22WL tk) 0 initH
          ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
            k22WClear).initial (k22WMemTk tk))
          ((Layout.k22Launch (k22WL tk) 0 {}).initial initH) s u ∧ s.history ≠ [] := by
  refine ⟨(VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.k22WFR_pinnedBWB_nonvacuous).1,
    fun tk hrng env0 initH hc => ?_⟩
  obtain ⟨-, s', u', hst, hne, hreach⟩ :=
    (VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.k22WFR_pinnedBWB_nonvacuous).2 tk hrng env0
      initH hc
  exact ⟨⟨_, s', .cons hst (.nil _), hne⟩, s', u', hreach, hne⟩

/-! ## Round 62: the decomposition of `K22RaceReflect`

A race is on one cell `p`. If `p` is generated-only (`k22Extra` or `k22Cleared`), the named
premise `K22GenOnlyNoRaceW1` (writer 2's part (b)) orders the two accesses. Otherwise both
accesses are mirrored (`mirror_of_access`), and `K22RaceReflectHand` turns the race into a hand
race: `k22φ` is one-to-one on the hand-accessed cells (`k22φ_written_inj`, from the hand access
classes `k22Hand_access`), a race of two occurrences of one generated thread is ordered by program
order, and a race of two threads needs the named carry premise `K22HBCarry`. -/

open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
  (k22φ_shExp_φSh k22φ_shRank_inj k22φ_tok_inj φSh k22ExpPad k22RankCleared k22ExpCleared
   simReach_rel)

/-- UNSIGNED helper (round 62). The PC range of hand thread `(bx, tx)`: expert PCs on expert CTAs
and rank PCs on rank CTAs, each column and reduction index in range. -/
def K22PCOk (L : LayoutParams) (bx tx : Nat) : Layout.K22PC → Prop
  | .expStore col => bx < L.smBegin ∧ col < L.expertCount bx
  | .expBarArrive => bx < L.smBegin
  | .expBarWait => bx < L.smBegin
  | .expRedLoad i _ => bx < L.smBegin ∧ i < L.threads ∧ tx < L.expertCount bx
  | .expGlobalStore _ => bx < L.smBegin ∧ tx < L.expertCount bx
  | .rankTokStore _ col => L.smBegin ≤ bx ∧ col < L.rankCount bx
  | .rankShStore col => L.smBegin ≤ bx ∧ col < L.rankCount bx
  | .rankBarArrive => L.smBegin ≤ bx
  | .rankBarWait => L.smBegin ≤ bx
  | .rankRedLoad i _ => L.smBegin ≤ bx ∧ i < L.threads ∧ tx < L.rankCount bx
  | .rankGlobalStore _ => L.smBegin ≤ bx ∧ tx < L.rankCount bx
  | .done => True

/-- UNSIGNED helper (round 62). The start PC of a hand thread is in range. -/
theorem k22StartPC_ok (L : LayoutParams) {bx tx : Nat} (hb : bx < L.numSMs) :
    K22PCOk L bx tx (Layout.k22StartPC L bx tx) := by
  unfold Layout.k22StartPC
  split_ifs with h1
  · exact ⟨h1, L.expertCount_pos h1⟩
  · exact ⟨Nat.le_of_not_lt h1, L.rankCount_pos (Nat.le_of_not_lt h1) hb⟩
  · exact ⟨Nat.le_of_not_lt h1, L.rankCount_pos (Nat.le_of_not_lt h1) hb⟩

/-- An `is_token_in_rank` cell at an in-range token and rank is a cell K22 writes. -/
theorem isK22Written_tok (L : LayoutParams) (rank : Rank) {t r : Nat} (ht : t < L.numTokens)
    (hr : r < L.numRanks) : Layout.IsK22WrittenAddr L rank (Layout.isTokenInRankAddr rank t r) := by
  simp [Layout.IsK22WrittenAddr, Layout.isTokenInRankAddr, Layout.shExpertAddr, Layout.shRankAddr,
    Layout.numTokensPerExpertAddr, Layout.numTokensPerRankAddr, ht, hr]

/-- A `num_tokens_per_rank` cell at an in-range rank is a cell K22 writes. -/
theorem isK22Written_numRank (L : LayoutParams) (rank : Rank) {r : Nat} (hr : r < L.numRanks) :
    Layout.IsK22WrittenAddr L rank (Layout.numTokensPerRankAddr rank r) := by
  simp [Layout.IsK22WrittenAddr, Layout.isTokenInRankAddr, Layout.shExpertAddr, Layout.shRankAddr,
    Layout.numTokensPerExpertAddr, Layout.numTokensPerRankAddr, hr]

/-- UNSIGNED helper (round 62). **One hand emission.** From a PC in range, `k22Next` emits one
event, no initiation; its accesses are plain, on the cells K22 writes (`IsK22WrittenAddr`, with
their bounds); and every continuation is in range. -/
theorem k22Next_ok (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg) {bx tx : Nat}
    (hb : bx < L.numSMs) (ht : tx < L.threads) {pc : Layout.K22PC} (hpc : K22PCOk L bx tx pc)
    {e : Emission} {es : List Emission}
    {kont : List (Option VeriTile.Triton.MemCell) → Layout.K22PC}
    (hn : Layout.k22Next L rank cfg bx tx pc = .emitGroup e es kont) :
    es = [] ∧ (∀ t, e.event ≠ .initiate t) ∧
      (∀ k q m, (k, q, m) ∈ e.event.accesses → m = .plain ∧ Layout.IsK22WrittenAddr L rank q) ∧
      ∀ vs, K22PCOk L bx tx (kont vs) := by
  cases pc with
  | expStore col =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    obtain ⟨h1, h2⟩ := hpc
    refine ⟨rfl, (fun _ h => by cases h), ?_, fun _ => ?_⟩
    · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq]
      rintro k q m ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, .inl ⟨bx, tx, col, h1, ht, h2, rfl⟩⟩
    · split_ifs <;> simp only [K22PCOk] <;> omega
  | expBarArrive =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    exact ⟨rfl, (fun _ h => by cases h), by simp [Event.accesses, Bump.accesses],
      fun _ => hpc⟩
  | expBarWait =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    refine ⟨rfl, (fun _ h => by cases h), by simp [Event.accesses], fun _ => ?_⟩
    have := L.expertCount_le_threads bx
    simp only [K22PCOk] at hpc
    split_ifs
    · simp only [K22PCOk]; omega
    · trivial
  | expRedLoad i acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    obtain ⟨h1, h2, h3⟩ := hpc
    refine ⟨rfl, (fun _ h => by cases h), ?_, fun _ => ?_⟩
    · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq]
      rintro k q m ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, .inl ⟨bx, i, tx, h1, h2, h3, rfl⟩⟩
    · dsimp only
      split_ifs <;> simp only [K22PCOk] <;> omega
  | expGlobalStore acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    obtain ⟨h1, h2⟩ := hpc
    refine ⟨rfl, (fun _ h => by cases h), ?_, fun _ => trivial⟩
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq]
    rintro k q m ⟨rfl, rfl, rfl⟩
    exact ⟨rfl, .inr (.inr (.inl ⟨_, L.expertBegin_add_lt_numExperts h2, rfl⟩))⟩
  | rankTokStore tokIdx col =>
    simp only [Layout.k22Next] at hn
    split at hn
    · simp only [Next.emitGroup.injEq] at hn
      obtain ⟨rfl, rfl, rfl⟩ := hn
      obtain ⟨h1, h2⟩ := hpc
      refine ⟨rfl, (fun _ h => by cases h), ?_, fun _ => ?_⟩
      · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq]
        rintro k q m ⟨rfl, rfl, rfl⟩
        exact ⟨rfl, isK22Written_tok L rank (Fin.isLt _) (L.rankBegin_add_lt_numRanks h2)⟩
      · split_ifs <;> simp only [K22PCOk] <;> omega
    · cases hn
  | rankShStore col =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    obtain ⟨h1, h2⟩ := hpc
    refine ⟨rfl, (fun _ h => by cases h), ?_, fun _ => ?_⟩
    · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq]
      rintro k q m ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, .inr (.inl ⟨bx, tx, col, h1, hb, ht, h2, rfl⟩)⟩
    · split_ifs <;> simp only [K22PCOk] <;> omega
  | rankBarArrive =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    exact ⟨rfl, (fun _ h => by cases h), by simp [Event.accesses, Bump.accesses],
      fun _ => hpc⟩
  | rankBarWait =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    refine ⟨rfl, (fun _ h => by cases h), by simp [Event.accesses], fun _ => ?_⟩
    have := L.rankCount_le_threads bx
    simp only [K22PCOk] at hpc
    split_ifs
    · simp only [K22PCOk]; omega
    · trivial
  | rankRedLoad i acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    obtain ⟨h1, h2, h3⟩ := hpc
    refine ⟨rfl, (fun _ h => by cases h), ?_, fun _ => ?_⟩
    · simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq]
      rintro k q m ⟨rfl, rfl, rfl⟩
      exact ⟨rfl, .inr (.inl ⟨bx, i, tx, h1, hb, h2, h3, rfl⟩)⟩
    · dsimp only
      split_ifs <;> simp only [K22PCOk] <;> omega
  | rankGlobalStore acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    obtain ⟨h1, h2⟩ := hpc
    refine ⟨rfl, (fun _ h => by cases h), ?_, fun _ => trivial⟩
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq]
    rintro k q m ⟨rfl, rfl, rfl⟩
    exact ⟨rfl, isK22Written_numRank L rank (L.rankBegin_add_lt_numRanks h2)⟩
  | done => simp [Layout.k22Next] at hn

/-- UNSIGNED helper (round 62). The hand-run invariant behind `k22Hand_access`: every history
access is plain on a cell K22 writes, every ready or waiting thread is an in-range hand thread at
a PC in range (a waiting one at the group `k22Next` emitted there), and nothing is pending. -/
def K22HandAccInv (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    (u : Config Layout.K22PC) : Prop :=
  (∀ o ∈ u.history, ∀ q k m, o.access q k m → m = .plain ∧ Layout.IsK22WrittenAddr L rank q) ∧
  (∀ a pc, u.pc a = some (.ready pc) → ∃ bx tx, a = Layout.layoutThread rank bx tx ∧
    bx < L.numSMs ∧ tx < L.threads ∧ K22PCOk L bx tx pc) ∧
  (∀ a e es kont, u.pc a = some (.waiting e es kont) → ∃ bx tx pc,
    a = Layout.layoutThread rank bx tx ∧ bx < L.numSMs ∧ tx < L.threads ∧ K22PCOk L bx tx pc ∧
      Layout.k22Next L rank cfg bx tx pc = .emitGroup e es kont) ∧
  u.pending = []

/-- A firing that is not an initiation keeps the pending list. -/
theorem fire_pending_of_not_initiate {P : Type} {l : Launch P} {s : Machine} {e : Emission}
    {mem : DistState} {pend : List Outstanding} {v : Option VeriTile.Triton.MemCell}
    (hf : Fire l s e mem pend v) (hni : ∀ t, e.event ≠ .initiate t) : pend = s.pending := by
  cases hf
  case initiate t _ => exact absurd rfl (hni t)
  all_goals rfl

/-- UNSIGNED helper (round 62). The initial hand configuration meets `K22HandAccInv`. -/
theorem k22HandAccInv_initial (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    (initH : DistState) : K22HandAccInv L rank cfg ((Layout.k22Launch L rank cfg).initial initH) := by
  refine ⟨fun o ho => by simp [Launch.initial] at ho, fun a pc h => ?_, fun a e es kont h => ?_, rfl⟩
  · simp only [Launch.initial, Option.map_eq_some_iff, VeriTile.Dist.Cursor.ready.injEq] at h
    obtain ⟨pc0, h0, rfl⟩ := h
    simp only [Layout.k22Launch] at h0
    split at h0
    · split at h0
      · rename_i r bx tx hif
        obtain ⟨rfl, hb, ht⟩ := hif
        simp only [Option.some.injEq] at h0
        subst h0
        exact ⟨bx, tx, rfl, hb, ht, k22StartPC_ok L hb⟩
      · cases h0
    · cases h0
  · simp [Launch.initial] at h

/-- UNSIGNED helper (round 62). Every hand step keeps `K22HandAccInv`. -/
theorem k22HandAccInv_step (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    {u u' : Config Layout.K22PC} {c : Choice} (hI : K22HandAccInv L rank cfg u)
    (st : step (Layout.k22Launch L rank cfg) u c u') : K22HandAccInv L rank cfg u' := by
  obtain ⟨hH, hR, hW, hP⟩ := hI
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    obtain ⟨bx, tx, rfl, hb, ht, hpc⟩ := hR a pc atPC
    subst code
    have hn : ((Layout.k22Launch L rank cfg).program (Layout.layoutThread rank bx tx)).next pc
        u.mem = Layout.k22Next L rank cfg bx tx pc := by
      show (if rank = rank ∧ bx < L.numSMs ∧ tx < L.threads then
        Layout.k22Next L rank cfg bx tx pc else .finish) = _
      rw [if_pos ⟨rfl, hb, ht⟩]
    refine ⟨?_, ?_, ?_, hP⟩
    · intro o ho q k m hA
      rcases List.mem_append.1 ho with ho | ho
      · exact hH o ho q k m hA
      · rw [List.mem_singleton] at ho
        subst ho
        cases k <;> cases m <;>
          simp [Occurrence.access, Layout.k22Launch, Layout.k22EmptySeg] at hA
    · intro a' pc' h'
      by_cases ha : a' = Layout.layoutThread rank bx tx
      · subst ha
        dsimp only at h'
        rw [Function.update_self, hn] at h'
        cases hk : Layout.k22Next L rank cfg bx tx pc <;> rw [hk] at h' <;> simp [Next.cursor] at h'
      · dsimp only at h'
        rw [Function.update_of_ne ha] at h'
        exact hR a' pc' h'
    · intro a' e es kont h'
      by_cases ha : a' = Layout.layoutThread rank bx tx
      · subst ha
        dsimp only at h'
        rw [Function.update_self, hn] at h'
        cases hk : Layout.k22Next L rank cfg bx tx pc with
        | finish => rw [hk] at h'; simp [Next.cursor] at h'
        | emitGroup e' es' k' =>
          rw [hk] at h'
          simp only [Next.cursor, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at h'
          obtain ⟨rfl, rfl, rfl⟩ := h'
          exact ⟨bx, tx, pc, rfl, hb, ht, hpc, hk⟩
      · dsimp only at h'
        rw [Function.update_of_ne ha] at h'
        exact hW a' e es kont h'
  | @fire a e es kont final values atPC owned events =>
    obtain ⟨bx, tx, pc, rfl, hb, ht, hpc, hn⟩ := hW a e es kont atPC
    obtain ⟨rfl, hni, hacc, hk⟩ := k22Next_ok L rank cfg hb ht hpc hn
    cases events with
    | cons access available ordered fire rest =>
      cases rest with
      | nil =>
        have hpend := fire_pending_of_not_initiate fire hni
        refine ⟨?_, ?_, ?_, ?_⟩
        · intro o ho q k m hA
          rcases List.mem_append.1 ho with ho | ho
          · exact hH o ho q k m hA
          · rw [List.mem_singleton] at ho
            subst ho
            exact hacc k q m hA
        · intro a' pc' h'
          by_cases ha : a' = Layout.layoutThread rank bx tx
          · subst ha
            dsimp only at h'
            rw [Function.update_self] at h'
            simp only [Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at h'
            subst h'
            exact ⟨bx, tx, rfl, hb, ht, hk _⟩
          · dsimp only at h'
            rw [Function.update_of_ne ha] at h'
            exact hR a' pc' h'
        · intro a' e' es' kont' h'
          by_cases ha : a' = Layout.layoutThread rank bx tx
          · subst ha
            dsimp only at h'
            rw [Function.update_self] at h'
            cases h'
          · dsimp only at h'
            rw [Function.update_of_ne ha] at h'
            exact hW a' e' es' kont' h'
        · exact hpend.trans hP
  | deliver outstanding =>
    rw [hP] at outstanding
    have := congrArg List.length outstanding
    simp only [List.length_nil, List.length_append, List.length_cons] at this
    omega

/-- UNSIGNED helper (round 62). **The hand access classes.** On every run of the hand launch from
its initial configuration, every access of a history occurrence is plain, on a cell K22 writes
(`IsK22WrittenAddr`: the expert and rank count buffers at in-range columns, the output counts and
`is_token_in_rank` at in-range ranks). -/
theorem k22Hand_access (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    (initH : DistState) {cs : Schedule} {u : Config Layout.K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u)
    {o : Occurrence} (ho : o ∈ u.history) {q : Addr} {k : AccessKind} {m : Mode}
    (hA : o.access q k m) : m = .plain ∧ Layout.IsK22WrittenAddr L rank q := by
  have key : ∀ {v w : Config Layout.K22PC} {cs : Schedule}, Run (Layout.k22Launch L rank cfg) v cs w →
      K22HandAccInv L rank cfg v → K22HandAccInv L rank cfg w := by
    intro v w cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun hv => ih (k22HandAccInv_step L rank cfg hv st)
  exact (key hRun (k22HandAccInv_initial L rank cfg initH)).1 o ho q k m hA

/-- UNSIGNED helper (round 62). **`k22φ` is one-to-one on the cells K22 writes**, when an expert
row has at most 4 columns and a rank row at most 8 (the row widths of `k22Width`). Different
buffers keep their names under `k22φ`; within a buffer the row-major offset determines the pair. -/
theorem k22φ_written_inj (L : LayoutParams) (rank : Rank) (h4 : L.expertsPerSM ≤ 4)
    (h8 : L.ranksPerSM ≤ 8) {q q' : Addr} (hq : Layout.IsK22WrittenAddr L rank q)
    (hq' : Layout.IsK22WrittenAddr L rank q') (h : k22φ L q = k22φ L q') : q = q' := by
  have hregion := congrArg Addr.region h
  rw [(GeneratedLayout.k22φ_space_region L q).2, (GeneratedLayout.k22φ_space_region L q').2]
    at hregion
  rcases hq with ⟨bx, t, col, -, -, hc, rfl⟩ | ⟨bx, t, col, -, -, -, hc, rfl⟩ | ⟨e, -, rfl⟩ |
      ⟨r, -, rfl⟩ | ⟨t, r, -, hr, rfl⟩ <;>
    rcases hq' with ⟨bx', t', col', -, -, hc', rfl⟩ | ⟨bx', t', col', -, -, -, hc', rfl⟩ |
      ⟨e', -, rfl⟩ | ⟨r', -, rfl⟩ | ⟨t', r', -, hr', rfl⟩ <;>
    simp only [Layout.shExpertAddr, Layout.shRankAddr, Layout.numTokensPerExpertAddr,
      Layout.numTokensPerRankAddr, Layout.isTokenInRankAddr] at hregion <;>
    first
    | (exact absurd hregion (by decide))
    | skip
  · have e1 := Nat.lt_of_lt_of_le hc (Nat.le_trans (L.expertCount_le_expertsPerSM bx) h4)
    have e2 := Nat.lt_of_lt_of_le hc' (Nat.le_trans (L.expertCount_le_expertsPerSM bx') h4)
    rw [k22φ_shExp_φSh, k22φ_shExp_φSh] at h
    simp only [φSh, Layout.shExpertAddr, Layout.layoutCta, Nat.unpair_pair, Addr.mk.injEq,
      Space.shared.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at h
    obtain ⟨rfl, hoff⟩ := h
    have : t = t' ∧ col = col' := by omega
    obtain ⟨rfl, rfl⟩ := this
    rfl
  · obtain ⟨rfl, rfl, rfl⟩ := k22φ_shRank_inj
      (Nat.lt_of_lt_of_le hc (Nat.le_trans (L.rankCount_le_ranksPerSM bx) h8))
      (Nat.lt_of_lt_of_le hc' (Nat.le_trans (L.rankCount_le_ranksPerSM bx') h8)) h
    rfl
  · simpa [k22φ, GeneratedLayout.k22Width, Layout.numTokensPerExpertAddr] using h
  · simpa [k22φ, GeneratedLayout.k22Width, Layout.numTokensPerRankAddr] using h
  · obtain ⟨rfl, rfl⟩ := k22φ_tok_inj hr hr' h
    rfl


/-- UNSIGNED helper (round 62). **Part (2), the `k22Extra` half: the image of a cell K22 writes is
not in `k22Extra`.** It keeps its shared or global space and its buffer name; on
`tokens_per_expert_per_thread` it lies on an expert CTA at a column below `expertCount`, so it is
neither the rank-CTA scratch nor a `DL:89` pad cell. -/
theorem k22φ_written_not_extra (L : LayoutParams) (rank : Rank) {q : Addr} (hq : Layout.IsK22WrittenAddr L rank q) : k22φ L q ∉ k22Extra L rank := by
  obtain ⟨hsp, hr⟩ := GeneratedLayout.k22φ_space_region L q
  rintro (⟨c, t, hl⟩ | ⟨b, hb, hs, hrg⟩ | ⟨-, hrg⟩)
  · rw [hsp] at hl
    rcases hq with ⟨_, _, _, -, -, -, rfl⟩ | ⟨_, _, _, -, -, -, -, rfl⟩ | ⟨_, -, rfl⟩ |
      ⟨_, -, rfl⟩ | ⟨_, _, -, -, rfl⟩ <;>
      simp [Layout.shExpertAddr, Layout.shRankAddr, Layout.numTokensPerExpertAddr,
        Layout.numTokensPerRankAddr, Layout.isTokenInRankAddr] at hl
  · rw [hr] at hrg
    rw [hsp] at hs
    rcases hq with ⟨bx, t, col, h1, -, hc, rfl⟩ | ⟨_, _, _, -, -, -, -, rfl⟩ | ⟨_, -, rfl⟩ |
      ⟨_, -, rfl⟩ | ⟨_, _, -, -, rfl⟩ <;>
      simp [Layout.shExpertAddr, Layout.shRankAddr, Layout.numTokensPerExpertAddr,
        Layout.numTokensPerRankAddr, Layout.isTokenInRankAddr] at hrg
    simp only [Layout.shExpertAddr, Layout.layoutCta, Space.shared.injEq, Cta.mk.injEq,
      List.cons.injEq, and_true, true_and] at hs
    subst hs
    rcases hb with hb | ⟨bx', t', col', -, -, hle, hc4, he⟩
    · omega
    · rw [k22φ_shExp_φSh] at he
      simp only [φSh, Layout.shExpertAddr, Layout.layoutCta, Nat.unpair_pair, Addr.mk.injEq,
        Space.shared.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and] at he
      obtain ⟨rfl, hoff⟩ := he
      have : col = col' := by omega
      omega
  · rw [hr] at hrg
    rcases hq with ⟨_, _, _, -, -, -, rfl⟩ | ⟨_, _, _, -, -, -, -, rfl⟩ | ⟨_, -, rfl⟩ |
      ⟨_, -, rfl⟩ | ⟨_, _, -, -, rfl⟩ <;>
      simp [Layout.shExpertAddr, Layout.shRankAddr, Layout.numTokensPerExpertAddr,
        Layout.numTokensPerRankAddr, Layout.isTokenInRankAddr] at hrg

/-- UNSIGNED (round 62, candidate). **Part (2), the `k22Cleared` half, is false as a disjointness
claim.** On the pinned layout, the hand rank-buffer cell `[1, 0]` of the rank CTA `8` is a cell K22
writes, and its `k22φ` image is in the clear class: the `DL:120` clear of thread `2` writes it and
thread `1`'s `DL:143` store (the image of the hand store) writes it too. The two accesses are
ordered by the clear barrier, not by disjoint cells, so the decomposition puts every race on a
`k22Cleared` cell into `K22GenOnlyNoRaceW1`. -/
theorem k22Cleared_meets_image (tk : Fin 64 → Fin 8 → Int) :
    Layout.IsK22WrittenAddr (k22WL tk) 0 (Layout.shRankAddr 0 8 1 0) ∧
      k22φ (k22WL tk) (Layout.shRankAddr 0 8 1 0) ∈ k22Cleared (k22WL tk) 0 := by
  have hsm : (k22WL tk).smBegin = 8 := by simp [k22WL, Layout.LayoutParams.smBegin]
  have hns := GeneratedLayout.k22WL_numSMs tk
  have hrc : 0 < (k22WL tk).rankCount 8 := (k22WL tk).rankCount_pos (by omega) (by omega)
  refine ⟨.inr (.inl ⟨8, 1, 0, by omega, by omega, by show 1 < 256; decide, hrc, rfl⟩), .inl ?_⟩
  exact ⟨8, 1, 0, by omega, by omega, by decide, by decide,
    GeneratedLayout.k22φ_shRank _ _ _ _ _⟩

/-- UNSIGNED local copy (round 62) of writer 2's `K22NoRaceOn` (#2915 head `f2fea3033`, §64 of
`GeneratedK22Drf.lean`), text and binders unchanged, under the writer-1 name `K22NoRaceOnW1`. Part (b)
of `K22RaceReflect` on a cell set `S`, at the two positions that hold the occurrences: at every pair
reachable from the initial pair, two accesses at positions `i < j` of the generated history to one
cell `p ∈ S`, one of them a write, are ordered by the generated `HB` at `p`. -/
def K22NoRaceOnW1 (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option VeriTile.TileLang.Scale.ScaleArgs)
    (vals : List (Lean.Name × Int)) (cfg : Layout.K22BarrierCfg) (clearCfg : Layout.K22ClearCfg)
    (L : LayoutParams) (rank : Rank) (initH : DistState) (u0 : Config Layout.K22PC) (S : Set Addr) :
    Prop :=
  ∀ (s : Config (Except String VeriTile.TileLang.Scale.Cursor)) (u : Config Layout.K22PC),
    K22Reach env σ threads vals cfg clearCfg L rank initH
      ((genLaunchC env σ threads vals cfg clearCfg).initial σ) u0 s u →
    ∀ (i j : Nat) (x y : Occurrence) (p : Addr) (k k' : AccessKind) (m m' : Dist.Mode),
      i < j → s.history[i]? = some x → s.history[j]? = some y → x.access p k m →
      y.access p k' m' → (k.writes = Bool.true ∨ k'.writes = Bool.true) → p ∈ S →
      HB (genLaunchC env σ threads vals cfg clearCfg) s.history p i j

/-- UNSIGNED named premise (round 62): local copy of writer 2's `K22GenOnlyNoRace` (#2915 head
`f2fea3033`, §64), text and binders unchanged, under the writer-1 name `K22GenOnlyNoRaceW1`.
**Part (b), cell level**: no race on a generated-only cell (`k22Extra ∪ k22Cleared`) at any pair
reachable from the initial pair. The merge round replaces it by writer 2's theorem. -/
def K22GenOnlyNoRaceW1 (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit) (initH : DistState) :
    Prop :=
  K22NoRaceOnW1 (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear (k22WL tk) 0
    initH ((Layout.k22Launch (k22WL tk) 0 {}).initial initH)
    (k22Extra (k22WL tk) 0 ∪ k22Cleared (k22WL tk) 0)

/-- UNSIGNED named premise (round 62). **The cross-thread carry of hand `HB`.** At every reachable
pair, for the block witness `bs` of the pair: let the generated occurrences `x` at `i < j` and `y` at
`j` be of different programs and access the image `k22φ q` plainly, and let hand occurrences `y1` in
the block of `i` (at hand position `i'`) and `y2` in the block of `j` (at `j' > i'`) access `q`
plainly, one by a store. If the hand history orders `i'` before `j'` on `q`, the generated history
orders `i` before `j` on `k22φ q`. Stated at the two positions holding the occurrences only. -/
def K22HBCarry (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit) (initH : DistState) : Prop :=
  ∀ {s u}, K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk))
      ((Layout.k22Launch (k22WL tk) 0 {}).initial initH) s u →
    ∀ {bs : List (List Occurrence)} {i j i' j' : Nat} {x y y1 y2 : Occurrence}
      {bi bj : List Occurrence} {q : Addr} {kx ky k1 k2 : AccessKind},
      handEvents u.history = bs.flatten → HistRel (K22Occ (k22WL tk) 0) [] s.history bs →
      i < j → s.history[i]? = some x → s.history[j]? = some y → x.program? ≠ y.program? →
      x.access (k22φ (k22WL tk) q) kx .plain → y.access (k22φ (k22WL tk) q) ky .plain →
      bs[i]? = some bi → bs[j]? = some bj → y1 ∈ bi → y2 ∈ bj →
      i' < j' → u.history[i']? = some y1 → u.history[j']? = some y2 →
      y1.access q k1 .plain → y2.access q k2 .plain → (k1 = .store ∨ k2 = .store) →
      HB (Layout.k22Launch (k22WL tk) 0 {}) u.history q i' j' →
      HB (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
        s.history (k22φ (k22WL tk) q) i j

/-- UNSIGNED (round 62). **Part (1), the hand-cell half of `K22RaceReflect`.** At every reachable
pair, a generated race at positions `i < j` on a cell outside `k22Extra` and `k22Cleared` gives a
hand race. Stated at the two positions holding the occurrences. -/
def K22RaceReflectHand (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit) (initH : DistState) :
    Prop :=
  ∀ {s u}, K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk))
      ((Layout.k22Launch (k22WL tk) 0 {}).initial initH) s u →
    ∀ {i j : Nat} {x y : Occurrence} {p : Addr} {k k' : AccessKind} {m m' : Mode}, i < j →
      s.history[i]? = some x → s.history[j]? = some y → x.access p k m → y.access p k' m' →
      (k.writes = Bool.true ∨ k'.writes = Bool.true) →
      ¬ HB (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
        s.history p i j →
      p ∉ k22Extra (k22WL tk) 0 → p ∉ k22Cleared (k22WL tk) 0 →
      DataRace (Layout.k22Launch (k22WL tk) 0 {}) u.history

/-- UNSIGNED (round 62). **Part (1) from the carry.** The two accesses are mirrored
(`mirror_of_access`); their hand cells are one cell (`k22Hand_access`, `k22φ_written_inj`); two
occurrences of one generated program are ordered by program order, so the race is of two programs;
then, if the hand history ordered the two hand occurrences, `K22HBCarry` would order the generated
ones, so the hand occurrences race (plain modes are never atomic). -/
theorem k22_raceReflectHand_of_carry (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit)
    (initH : DistState) (hC : K22HBCarry tk env0 initH) : K22RaceReflectHand tk env0 initH := by
  intro s u hreach i j x y p k k' m m' hij hx hy hAx hAy hW hNoHB hE hCl
  have hrel := simReach_rel hreach
  obtain ⟨bs, hfl, hH⟩ := hrel.histSim
  obtain ⟨bi, hbi, hOi⟩ := histRel_get hH hx
  obtain ⟨bj, hbj, hOj⟩ := histRel_get hH hy
  simp only [List.nil_append] at hOi hOj
  obtain ⟨hm, hk, q1, y1, k1, hq1, hy1, hA1, hs1⟩ := mirror_of_access hOi hAx hE hCl
  obtain ⟨hm', hk', q2, y2, k2, hq2, hy2, hA2, hs2⟩ := mirror_of_access hOj hAy hE hCl
  subst hm hm' hq1
  obtain ⟨P1, P2, h12, hP1, hP2⟩ := flatten_getElem?_pair hij hbi hbj hy1 hy2
  rw [← hfl] at hP1 hP2
  obtain ⟨i', j', hij', hi', hj'⟩ :=
    sublist_getElem?_pair (List.filter_sublist (l := u.history)) h12 hP1 hP2
  obtain ⟨cs, hrun⟩ := hrel.handRun
  have hw1 := (k22Hand_access (k22WL tk) 0 {} initH hrun (List.mem_of_getElem? hi') hA1).2
  have hw2 := (k22Hand_access (k22WL tk) 0 {} initH hrun (List.mem_of_getElem? hj') hA2).2
  have hq := k22φ_written_inj (k22WL tk) 0 (Nat.le_refl _) (Nat.le_refl _) hw1 hw2 hq2
  subst hq
  have hst : k1 = .store ∨ k2 = .store := by
    rcases hk with rfl | rfl <;> rcases hk' with rfl | rfl
    · exact .inl (hs1 rfl)
    · exact .inl (hs1 rfl)
    · exact .inr (hs2 rfl)
    · simp [AccessKind.writes] at hW
  by_cases hprog : x.program? = y.program?
  · exfalso
    apply hNoHB
    obtain ⟨-, a, R, W, rfl, -⟩ := k22Occ_access hOi hAx
    exact .single ⟨_, y, hx, hy, hij, Or.inl ⟨a, rfl, hprog.symm⟩⟩
  · by_contra hnr
    apply hNoHB
    refine hC hreach hfl hH hij hx hy hprog hAx hAy hbi hbj hy1 hy2 hij' hi' hj' hA1 hA2 hst ?_
    by_contra hnhb
    refine hnr ⟨i', j', y1, y2, q1, k1, k2, .plain, .plain, hij', hi', hj', hA1, hA2, ?_,
      by simp [Mode.AtomicFor], hnhb⟩
    rcases hst with rfl | rfl <;> simp [AccessKind.writes]

/-- UNSIGNED (round 62). **`K22RaceReflect` from its two halves.** A race on a generated-only cell
is excluded by `K22GenOnlyNoRaceW1`; a race on any other cell gives a hand race by
`K22RaceReflectHand`. -/
theorem k22_raceReflect_of_hand_genOnly (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit)
    (initH : DistState) (hR : K22RaceReflectHand tk env0 initH)
    (hG : K22GenOnlyNoRaceW1 tk env0 initH) : K22RaceReflect tk env0 initH := by
  intro s u hreach hrace
  obtain ⟨i, j, x, y, p, k, k', m, m', hij, hx, hy, hAx, hAy, hW, -, hNoHB⟩ := hrace
  by_cases hg : p ∈ k22Extra (k22WL tk) 0 ∪ k22Cleared (k22WL tk) 0
  · exact absurd (hG s u hreach i j x y p k k' m m' hij hx hy hAx hAy hW hg) hNoHB
  · rw [Set.mem_union, not_or] at hg
    exact hR hreach hij hx hy hAx hAy hW hNoHB hg.1 hg.2

/-- UNSIGNED (round 62, candidate). **`DRF` of the generated K22 launch from the carry and part
(b).** `k22_generated_drf_of_reflect` with `K22RaceReflect` replaced by the two named premises
`K22HBCarry` (the cross-thread carry of hand `HB`, not derived from `K22SimRel`) and
`K22GenOnlyNoRaceW1` (writer 2's part (b)). Restrictions as in the module docstring. -/
theorem k22_generated_drf_of_carry_genOnly (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env0 : Dist.Launch Unit) (initH : DistState)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels)
    (hDL : VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.DL135StepScoped)
    (hC : K22HBCarry tk env0 initH) (hG : K22GenOnlyNoRaceW1 tk env0 initH) :
    DRF (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      (k22WMemTk tk) :=
  k22_generated_drf_of_reflect tk hrng env0 initH hc hesc hDL
    (k22_raceReflect_of_hand_genOnly tk env0 initH (k22_raceReflectHand_of_carry tk env0 initH hC)
      hG)

/-! ## Round 63: the hand stage order, the generated counts and `K22HBCarry` -/

/-- UNSIGNED helper (round 63). The stage of a hand PC: the count stores `0`, the arrival `1`,
the wait `2`, the first reduction load `3`, the later loads, the output store and the end `4`. -/
def k22PCRank : Layout.K22PC → Nat
  | .expStore _ => 0
  | .expBarArrive => 1
  | .expBarWait => 2
  | .expRedLoad i _ => if i = 0 then 3 else 4
  | .expGlobalStore _ => 4
  | .rankTokStore _ _ => 0
  | .rankShStore _ => 0
  | .rankBarArrive => 1
  | .rankBarWait => 2
  | .rankRedLoad i _ => if i = 0 then 3 else 4
  | .rankGlobalStore _ => 4
  | .done => 4

/-- UNSIGNED helper (round 63). The stage of a hand event: a store before the barrier `0`, the
arrival `2`, the wait `3`, a reduction load or an output-count store `4`. -/
def k22EvRank : Event → Nat
  | .bump _ => 2
  | .wait _ _ _ _ => 3
  | .access .load _ _ => 4
  | .access .store q _ =>
      if q.region = "num_tokens_per_expert" ∨ q.region = "num_tokens_per_rank" then 4 else 0
  | _ => 0

theorem k22EvRank_load (q : Addr) (m : Mode) : k22EvRank (.access .load q m) = 4 := rfl


/-- UNSIGNED helper (round 63). **One hand emission keeps the stage order**: the emitted event's
stage is at least its PC's, and every continuation's stage is at least the event's. -/
theorem k22Next_rank (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg) {bx tx : Nat}
    {pc : Layout.K22PC} {e : Emission} {es : List Emission}
    {kont : List (Option VeriTile.Triton.MemCell) → Layout.K22PC}
    (hn : Layout.k22Next L rank cfg bx tx pc = .emitGroup e es kont) :
    k22PCRank pc ≤ k22EvRank e.event ∧ ∀ vs, k22EvRank e.event ≤ k22PCRank (kont vs) := by
  cases pc with
  | expStore col =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    exact ⟨Nat.zero_le _, fun _ => by
      simp [k22EvRank, Layout.shExpertAddr]⟩
  | expBarArrive =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    exact ⟨by simp [k22PCRank, k22EvRank], fun _ => by simp [k22PCRank, k22EvRank]⟩
  | expBarWait =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    refine ⟨by simp [k22PCRank, k22EvRank], fun _ => ?_⟩
    dsimp only
    split_ifs <;> simp [k22PCRank, k22EvRank]
  | expRedLoad i acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    refine ⟨by simp only [k22PCRank, k22EvRank]; split_ifs <;> omega, fun _ => ?_⟩
    dsimp only
    split_ifs <;> simp [k22PCRank, k22EvRank]
  | expGlobalStore acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    exact ⟨by simp [k22PCRank, k22EvRank, Layout.numTokensPerExpertAddr],
      fun _ => by simp [k22PCRank, k22EvRank, Layout.numTokensPerExpertAddr]⟩
  | rankTokStore tokIdx col =>
    simp only [Layout.k22Next] at hn
    split at hn
    · simp only [Next.emitGroup.injEq] at hn
      obtain ⟨rfl, rfl, rfl⟩ := hn
      exact ⟨Nat.zero_le _, fun _ => by simp [k22EvRank, Layout.isTokenInRankAddr]⟩
    · cases hn
  | rankShStore col =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    exact ⟨Nat.zero_le _, fun _ => by simp [k22EvRank, Layout.shRankAddr]⟩
  | rankBarArrive =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    exact ⟨by simp [k22PCRank, k22EvRank], fun _ => by simp [k22PCRank, k22EvRank]⟩
  | rankBarWait =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    refine ⟨by simp [k22PCRank, k22EvRank], fun _ => ?_⟩
    dsimp only
    split_ifs <;> simp [k22PCRank, k22EvRank]
  | rankRedLoad i acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    refine ⟨by simp only [k22PCRank, k22EvRank]; split_ifs <;> omega, fun _ => ?_⟩
    dsimp only
    split_ifs <;> simp [k22PCRank, k22EvRank]
  | rankGlobalStore acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    exact ⟨by simp [k22PCRank, k22EvRank, Layout.numTokensPerRankAddr],
      fun _ => by simp [k22PCRank, k22EvRank, Layout.numTokensPerRankAddr]⟩
  | done => simp [Layout.k22Next] at hn

/-- An entry of `h ++ [o]` is an entry of `h` or the last one. -/
theorem getElem?_snoc_cases {α : Type} {h : List α} {o x : α} {P : Nat}
    (hP : (h ++ [o])[P]? = some x) : (P < h.length ∧ h[P]? = some x) ∨ (P = h.length ∧ x = o) := by
  by_cases hlt : P < h.length
  · rw [List.getElem?_append_left hlt] at hP; exact .inl ⟨hlt, hP⟩
  · rw [List.getElem?_append_right (by omega)] at hP
    rcases hk : P - h.length with _ | k
    · rw [hk] at hP; simp at hP; exact .inr ⟨by omega, hP.symm⟩
    · rw [hk] at hP; simp at hP

/-- UNSIGNED helper (round 63). The hand-run invariant behind `k22Hand_rank_mono`: the access
invariant `K22HandAccInv`; along the history, the events of one agent have non-decreasing stage;
the stage of a ready or waiting thread's PC bounds the stages of its events so far. -/
def K22HandRankInv (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    (u : Config Layout.K22PC) : Prop :=
  K22HandAccInv L rank cfg u ∧
  (∀ {P P' : Nat} {a : Agent} {e e' : Emission}, P < P' → u.history[P]? = some (.issued a e) →
    u.history[P']? = some (.issued a e') → k22EvRank e.event ≤ k22EvRank e'.event) ∧
  (∀ a pc, u.pc a = some (.ready pc) → ∀ e, Occurrence.issued a e ∈ u.history →
    k22EvRank e.event ≤ k22PCRank pc) ∧
  (∀ a e es kont, u.pc a = some (.waiting e es kont) → ∃ bx tx pc,
    a = Layout.layoutThread rank bx tx ∧ Layout.k22Next L rank cfg bx tx pc = .emitGroup e es kont ∧
      ∀ e0, Occurrence.issued a e0 ∈ u.history → k22EvRank e0.event ≤ k22PCRank pc)

/-- UNSIGNED helper (round 63). The initial hand configuration meets `K22HandRankInv`. -/
theorem k22HandRankInv_initial (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    (initH : DistState) : K22HandRankInv L rank cfg ((Layout.k22Launch L rank cfg).initial initH) :=
  ⟨k22HandAccInv_initial L rank cfg initH, fun _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ h => by simp [Launch.initial] at h⟩

/-- UNSIGNED helper (round 63). Every hand step keeps `K22HandRankInv`. -/
theorem k22HandRankInv_step (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    {u u' : Config Layout.K22PC} {c : Choice} (hI : K22HandRankInv L rank cfg u)
    (st : step (Layout.k22Launch L rank cfg) u c u') : K22HandRankInv L rank cfg u' := by
  obtain ⟨hA, hM, hRd, hWt⟩ := hI
  have hA' := k22HandAccInv_step L rank cfg hA st
  obtain ⟨hH, hR, hW, hP⟩ := hA
  refine ⟨hA', ?_⟩
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    obtain ⟨bx, tx, rfl, hb, ht, hpc⟩ := hR a pc atPC
    have hn : ((Layout.k22Launch L rank cfg).program (Layout.layoutThread rank bx tx)).next pc
        u.mem = Layout.k22Next L rank cfg bx tx pc := by
      show (if rank = rank ∧ bx < L.numSMs ∧ tx < L.threads then
        Layout.k22Next L rank cfg bx tx pc else .finish) = _
      rw [if_pos ⟨rfl, hb, ht⟩]
    have hmem : ∀ a' e (b : Agent) (R W : Set Addr), Occurrence.issued a' e ∈ u.history ++ [.segment b R W] →
        Occurrence.issued a' e ∈ u.history := by
      intro a' e b R W h; simpa using h
    refine ⟨fun hPP h1 h2 => ?_, fun a' pc' h' e he => ?_, fun a' e es kont h' => ?_⟩
    · rcases getElem?_snoc_cases h1 with ⟨hl1, h1⟩ | ⟨-, h1⟩
      · rcases getElem?_snoc_cases h2 with ⟨-, h2⟩ | ⟨-, h2⟩
        · exact hM hPP h1 h2
        · cases h2
      · cases h1
    · by_cases ha : a' = Layout.layoutThread rank bx tx
      · subst ha
        dsimp only at h'
        rw [Function.update_self, hn] at h'
        cases hk : Layout.k22Next L rank cfg bx tx pc <;> rw [hk] at h' <;> simp [Next.cursor] at h'
      · dsimp only at h'
        rw [Function.update_of_ne ha] at h'
        exact hRd a' pc' h' e (hmem _ _ _ _ _ he)
    · by_cases ha : a' = Layout.layoutThread rank bx tx
      · subst ha
        dsimp only at h'
        rw [Function.update_self, hn] at h'
        cases hk : Layout.k22Next L rank cfg bx tx pc with
        | finish => rw [hk] at h'; simp [Next.cursor] at h'
        | emitGroup e' es' k' =>
          rw [hk] at h'
          simp only [Next.cursor, Option.some.injEq, VeriTile.Dist.Cursor.waiting.injEq] at h'
          obtain ⟨rfl, rfl, rfl⟩ := h'
          exact ⟨bx, tx, pc, rfl, hk, fun e0 he0 => hRd _ pc atPC e0 (hmem _ _ _ _ _ he0)⟩
      · dsimp only at h'
        rw [Function.update_of_ne ha] at h'
        obtain ⟨bx', tx', pc', h1, h2, h3⟩ := hWt a' e es kont h'
        exact ⟨bx', tx', pc', h1, h2, fun e0 he0 => h3 e0 (hmem _ _ _ _ _ he0)⟩
  | @fire a e es kont final values atPC owned events =>
    obtain ⟨bx, tx, pc, rfl, hb, ht, hpc, hn⟩ := hW a e es kont atPC
    obtain ⟨rfl, -, -, -⟩ := k22Next_ok L rank cfg hb ht hpc hn
    obtain ⟨bx2, tx2, pc2, hbx, hn2, hle⟩ := hWt _ e [] kont atPC
    obtain ⟨hr1, hr2⟩ := k22Next_rank L rank cfg hn2
    cases events with
    | cons access available ordered fire rest =>
      cases rest with
      | nil =>
        refine ⟨fun hPP h1 h2 => ?_, fun a' pc' h' e0 he0 => ?_, fun a' e' es' kont' h' => ?_⟩
        · rcases getElem?_snoc_cases h2 with ⟨-, h2a⟩ | ⟨hl2, h2b⟩
          · rcases getElem?_snoc_cases h1 with ⟨-, h1a⟩ | ⟨hl1, -⟩
            · exact hM hPP h1a h2a
            · have := (List.getElem?_eq_some_iff.1 h2a).1; omega
          · rcases getElem?_snoc_cases h1 with ⟨-, h1a⟩ | ⟨hl1, -⟩
            · simp only [Occurrence.issued.injEq] at h2b
              obtain ⟨ha2, he2⟩ := h2b
              rw [ha2] at h1a
              rw [he2]
              exact (hle _ (List.mem_of_getElem? h1a)).trans hr1
            · omega
        · by_cases ha : a' = Layout.layoutThread rank bx tx
          · subst ha
            dsimp only at h'
            rw [Function.update_self] at h'
            simp only [Option.some.injEq, VeriTile.Dist.Cursor.ready.injEq] at h'
            subst h'
            rcases List.mem_append.1 he0 with he0 | he0
            · exact ((hle _ he0).trans hr1).trans (hr2 _)
            · simp only [List.mem_singleton, Occurrence.issued.injEq] at he0
              obtain ⟨-, rfl⟩ := he0
              exact hr2 _
          · dsimp only at h'
            rw [Function.update_of_ne ha] at h'
            rcases List.mem_append.1 he0 with he0 | he0
            · exact hRd a' pc' h' e0 he0
            · simp only [List.mem_singleton, Occurrence.issued.injEq] at he0
              exact absurd he0.1 ha
        · by_cases ha : a' = Layout.layoutThread rank bx tx
          · subst ha
            dsimp only at h'
            rw [Function.update_self] at h'
            cases h'
          · dsimp only at h'
            rw [Function.update_of_ne ha] at h'
            obtain ⟨bx', tx', pc', h1, h2, h3⟩ := hWt a' e' es' kont' h'
            refine ⟨bx', tx', pc', h1, h2, fun e0 he0 => ?_⟩
            rcases List.mem_append.1 he0 with he0 | he0
            · exact h3 e0 he0
            · simp only [List.mem_singleton, Occurrence.issued.injEq] at he0
              exact absurd he0.1 ha
  | deliver outstanding =>
    rw [hP] at outstanding
    have := congrArg List.length outstanding
    simp only [List.length_nil, List.length_append, List.length_cons] at this
    omega

/-- UNSIGNED helper (round 63). **The hand stage order.** On every run of the hand launch from its
initial configuration, two events of one agent at hand positions `P < P'` have stages in order.
So a thread's count stores come before its arrival, and its wait before its reduction loads. -/
theorem k22Hand_rank_mono (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    (initH : DistState) {cs : Schedule} {u : Config Layout.K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u)
    {P P' : Nat} {a : Agent} {e e' : Emission} (hPP : P < P')
    (h1 : u.history[P]? = some (.issued a e)) (h2 : u.history[P']? = some (.issued a e')) :
    k22EvRank e.event ≤ k22EvRank e'.event := by
  have key : ∀ {v w : Config Layout.K22PC} {cs : Schedule}, Run (Layout.k22Launch L rank cfg) v cs w →
      K22HandRankInv L rank cfg v → K22HandRankInv L rank cfg w := by
    intro v w cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun hv => ih (k22HandRankInv_step L rank cfg hv st)
  exact (key hRun (k22HandRankInv_initial L rank cfg initH)).2.1 hPP h1 h2

/-- UNSIGNED helper (round 63). `K22HandRankInv` on every run from the initial configuration. -/
theorem k22HandRankInv_run (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    (initH : DistState) {cs : Schedule} {u : Config Layout.K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u) :
    K22HandRankInv L rank cfg u := by
  have key : ∀ {v w : Config Layout.K22PC} {cs : Schedule}, Run (Layout.k22Launch L rank cfg) v cs w →
      K22HandRankInv L rank cfg v → K22HandRankInv L rank cfg w := by
    intro v w cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun hv => ih (k22HandRankInv_step L rank cfg hv st)
  exact key hRun (k22HandRankInv_initial L rank cfg initH)

open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
  (genK22C_rankRound_generated k22PhaseProgram_of_cut genK22C_startPhase genK22C_cutPhase
   k22WalkSync_of_walkFacts k22WalkG_noLoopHide genK22C_thread_countsR k22_afterRound_of_seen
   k22_seen_of_return k22_beforeRound_of_seen simReach_runs simReach_segment_origin seenOf_reach
   seenOf_take_mono seenOf_take_succ k22RosterOf k22Phase K22Matched K22ThrInv k22ThrInv_initial
   k22ThrInv_step simReach_inv genLaunchC_program_nested K22Seen CurSim k22J seenOf issuedBy
   k22WThreadsS_some ReturnAt K22PhaseProgram K22RankRound K22MidHand EventSim simAgent afterWaitPC)

/-- UNSIGNED helper (round 63). The roster facts of every CTA `bx` of the pinned launch on
`k22WEnvR env0`: the roster of its block phase object is its 256 threads, the initial count is 0,
and every table thread of the CTA is a member. -/
theorem k22WF_rosterAll (env0 : Dist.Launch Unit) (bx : Nat) :
    (k22WEnvR env0).roster (k22Phase (Layout.layoutCta 0 bx)) =
      some (k22RosterOf (Layout.layoutCta 0 bx)) ∧
    (k22RosterOf (Layout.layoutCta 0 bx)).length = 256 ∧ (k22RosterOf (Layout.layoutCta 0 bx)).Nodup ∧
    (∀ a ∈ k22RosterOf (Layout.layoutCta 0 bx), ∃ g t, a = .thread (Layout.layoutCta 0 bx) g t) ∧
    (k22WEnvR env0).initialCount (k22Phase (Layout.layoutCta 0 bx)) = 0 ∧
    ∀ x : VeriTile.TileLang.Scale.ScaleArgs, k22WThreadsF x.threadAgent = some x → ∀ g t,
      x.threadAgent = .thread (Layout.layoutCta 0 bx) g t →
        x.threadAgent ∈ k22RosterOf (Layout.layoutCta 0 bx) := by
  refine ⟨rfl, by simp [k22RosterOf], List.nodup_range.map fun t t' h => by injection h, ?_, rfl, ?_⟩
  · intro a ha
    obtain ⟨t, -, rfl⟩ := List.mem_map.mp ha
    exact ⟨_, _, rfl⟩
  · intro x hx g t hagt
    obtain ⟨bx', tx, -, -, htx, hta, -⟩ := k22WThreadsS_some hx
    have he := hagt.symm.trans hta
    simp only [Agent.thread.injEq] at he
    obtain ⟨-, rfl, rfl⟩ := he
    rw [hagt]
    exact List.mem_map.mpr ⟨_, List.mem_range.mpr htx, rfl⟩

/-- UNSIGNED helper (round 63). At a pair reachable from the initial pair of the pinned launch, the
block-barrier phase program and the run invariant of CTA `bx` on the generated history. -/
theorem k22W_phase (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit) (initH : DistState)
    {u0 : Config Layout.K22PC} {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC}
    (hreach : K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) u0 s u) (bx : Nat) :
    K22PhaseProgram (s.history.filterMap Occurrence.event?) (Layout.layoutCta 0 bx)
      (k22RosterOf (Layout.layoutCta 0 bx)) ∧
    K22RankRound (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      s.history (Layout.layoutCta 0 bx) (k22RosterOf (Layout.layoutCta 0 bx)) := by
  obtain ⟨hros, hlen, hnd, hthr, hinit, hm⟩ := k22WF_rosterAll env0 bx
  obtain ⟨sched, run⟩ := (simReach_runs hreach).1
  exact ⟨k22PhaseProgram_of_cut run
      (genK22C_startPhase (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF (vals := k22WVals) k22WCfg
        k22WClear)
      (genK22C_cutPhase (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF (vals := k22WVals) k22WCfg
        k22WClear (k22WalkSync_of_walkFacts k22WThreadsF k22WCfg k22WClear)
        (k22WalkG_noLoopHide k22WCfg k22WClear) hm hthr),
    genK22C_rankRound_generated (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF (vals := k22WVals)
      k22WCfg k22WClear run hros hlen hnd hthr hinit hm⟩

/-- UNSIGNED helper (round 63). **Ordering across a barrier round on a chain** (writer 2's
`genK22C_run_rounds_noRace_seen` at a pair reachable from the initial pair of the pinned launch,
for any CTA): a segment of thread `A` at count at most `2 m` at `i`, and an occurrence of thread
`B` of the same CTA at count at least `2 m + 2` at `j > i`, are ordered by the generated `HB`; the
reverse counts do not occur. -/
theorem k22W_rounds_hbR (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit) (initH : DistState)
    {u0 : Config Layout.K22PC} {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC}
    (hreach : K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) u0 s u)
    {bx g t g' t' : Nat} {A B : Agent} (hA : A = .thread (Layout.layoutCta 0 bx) g t)
    (hB : B = .thread (Layout.layoutCta 0 bx) g' t') (hAm : K22Matched k22WThreadsF A)
    (hBm : K22Matched k22WThreadsF B) (m : Nat) {i j : Nat} {x y : Occurrence} (hij : i < j)
    (hx : s.history[i]? = some x) (hy : s.history[j]? = some y) (hpy : y.program? = some B)
    (p : Addr)
    (hcnt : ((∃ R W, x = .segment A R W) ∧ seenOf (s.history.take i) A ≤ 2 * m ∧
        2 * m + 2 ≤ seenOf (s.history.take j) B) ∨
      (2 * m + 2 ≤ seenOf (s.history.take i) A ∧ seenOf (s.history.take j) B ≤ 2 * m)) :
    HB (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      s.history p i j := by
  obtain ⟨-, -, -, -, -, hm⟩ := k22WF_rosterAll env0 bx
  obtain ⟨hp, Rr⟩ := k22W_phase tk env0 initH hreach bx
  obtain ⟨hissA, hlA⟩ := genK22C_thread_countsR (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WCfg
    k22WClear (k22WL tk) 0 initH hreach hp hA
  obtain ⟨hissB, hlB⟩ := genK22C_thread_countsR (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WCfg
    k22WClear (k22WL tk) 0 initH hreach hp hB
  have hAm' : A ∈ k22RosterOf (Layout.layoutCta 0 bx) := by
    obtain ⟨a, hth, rfl⟩ := hAm; exact hm a hth _ _ hA
  have hBm' : B ∈ k22RosterOf (Layout.layoutCta 0 bx) := by
    obtain ⟨a, hth, rfl⟩ := hBm; exact hm a hth _ _ hB
  rcases hcnt with ⟨⟨R, W, rfl⟩, hi, hj⟩ | ⟨hi, hj⟩
  · obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissB hlB (m := m) (j := j) (by omega)
    have hn := k22_seen_of_return Rr hp hlA hret hAm'
    have hBef := k22_beforeRound_of_seen hp hissA hlA (m := m) hx hi hn
    exact Rr.hb p hAm' hBm' hx rfl hBef hy hpy ⟨w, hw, hret⟩
  · exfalso
    obtain ⟨w, hw, hret⟩ := k22_afterRound_of_seen hp hissA hlA (m := m) (j := i) (by omega)
    have hn := k22_seen_of_return Rr hp hlB hret hBm'
    have := seenOf_take_mono s.history B (show w ≤ j by omega)
    omega

/-- UNSIGNED helper (round 63). The thread-table invariant along a chain of the pinned launch. -/
theorem k22W_thrInv (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit) (initH : DistState)
    {u0 : Config Layout.K22PC} {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC}
    (hreach : K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) u0 s u) : K22ThrInv k22WThreadsF s :=
  simReach_inv (fun x => K22ThrInv k22WThreadsF x)
    (fun _ hx st => k22ThrInv_step (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WCfg k22WClear hx st)
    (k22ThrInv_initial _ _ _ _ _ _ _) hreach

/-- UNSIGNED helper (round 63). **A segment between the halves of a thread's barrier is empty.** At
a pair reachable from the initial pair, a segment of thread `(bx, tx)` issued after `2 · k22J + 1`
of its events (between the arrival and the return of its DL-85 barrier) reads and writes nothing:
its cursor is a `betweenHalves` cursor, whose code is empty (`K22Seen` excludes the other ready
cases at that count). -/
theorem k22W_seg_mid_empty (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit)
    (initH : DistState) {u0 : Config Layout.K22PC}
    {s : Config (Except String VeriTile.TileLang.Scale.Cursor)} {u : Config Layout.K22PC}
    (hreach : K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) u0 s u)
    {bx tx i : Nat} {R W : Set Addr}
    (hx : s.history[i]? = some (.segment (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) R W))
    (hc : seenOf (s.history.take i) (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) =
      2 * k22J (k22WL tk) bx + 1) : R = ∅ ∧ W = ∅ := by
  obtain ⟨t, th, pc, hrt, hth, hpc, hR', hW'⟩ :=
    simReach_segment_origin hreach (by simp [Launch.initial]) hx
  have hRt : K22SimRel k22WCfg k22WClear (k22WL tk) 0 initH t th := simReach_rel hrt
  have hI := k22W_thrInv tk env0 initH hrt
  have hT := hRt.pcSim (Layout.layoutCta 0 bx) tx
  rw [hpc] at hT
  rcases hT with ⟨h0, -⟩ | ⟨bx', body, hcta, hcs, hs⟩
  · cases h0
  · rw [hth, hc] at hs
    have hb : bx' = bx := by simp [Layout.layoutCta] at hcta; omega
    subst hb
    generalize th.pc (.thread (Layout.layoutCta 0 bx') 0 tx) = hcur at hcs hs
    obtain ⟨-, -, -, -, h5, -, -, -, h9, -⟩ := hs
    cases hcs with
    | start p hp => have := h9 p rfl rfl; omega
    | betweenHalves p hu hc0 hpend hterm hrest hn hph hh =>
      obtain ⟨a, hta, hag⟩ : K22Matched k22WThreadsF (.thread (Layout.layoutCta 0 bx') (tx / 32) tx) := by
        by_contra hnm; exact (hI _ hnm).1 p hpc
      rw [← hag] at hR' hW'
      obtain ⟨hseg, -⟩ := genLaunchC_program_nested (env := k22WEnvR env0) (σ := k22WMemTk tk)
        (vals := k22WVals) (cfg := k22WCfg) (clearCfg := k22WClear) hta (p := p)
        (.inr (by simp [hc0, VeriTile.TileLang.Macro.anyNestedList]))
      rw [hseg] at hR' hW'
      obtain ⟨hrd, hwr⟩ := VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.Nested.program_segment_nil
        _ _ _ hc0 hpend t.mem
      exact ⟨hR'.trans hrd, hW'.trans hwr⟩
    | afterExpBarrier p hpend hterm hph => have := h5 p rfl rfl; omega
    | afterBarrier p hp => have := h5 p rfl rfl; omega

/-- UNSIGNED helper (round 63). **The block of a barrier return.** A generated return half
`SyncCut.half c 256 (2 · k22J + 1)` of thread `(bx, g, tx)` related by `K22Occ` to a block holds
exactly one hand event of the hand thread `(bx, 0, tx)`, the wait (stage 3). -/
theorem k22Occ_return_block {L : LayoutParams} {rank : Rank} {pre : List Occurrence}
    {bx g tx : Nat} {e : Emission} {b : List Occurrence}
    (hO : K22Occ L rank pre (.issued (.thread (Layout.layoutCta rank bx) g tx) e) b)
    (he : e.event = VeriTile.TileLang.Scale.SyncCut.half (Layout.layoutCta rank bx) 256
      (2 * k22J L bx + 1)) :
    ∃ e', b = [.issued (.thread (Layout.layoutCta rank bx) 0 tx) e'] ∧ k22EvRank e'.event = 3 := by
  obtain ⟨bx', g', tx', hp, hS⟩ := hO
  simp only [Occurrence.program?, Option.some.injEq, Agent.thread.injEq] at hp
  obtain ⟨hc, rfl, rfl⟩ := hp
  have hb : bx' = bx := by simp [Layout.layoutCta] at hc; omega
  subst hb
  rcases hS with ⟨-, k, hk, hgen⟩ | ⟨e', hys, -, k, hk, hgen, hhand⟩
  · exfalso
    rw [he] at hgen
    rcases Nat.even_or_odd' k with ⟨m, rfl | rfl⟩
    · rw [VeriTile.TileLang.Scale.Cursor.half_odd, VeriTile.TileLang.Scale.Cursor.half_even] at hgen
      cases hgen
    · rw [VeriTile.TileLang.Scale.Cursor.half_odd, VeriTile.TileLang.Scale.Cursor.half_odd] at hgen
      simp only [Event.wait.injEq] at hgen
      omega
  · refine ⟨e', by rw [hys]; rfl, ?_⟩
    rw [he] at hgen
    rcases Nat.even_or_odd' k with ⟨m, rfl | rfl⟩
    · rw [VeriTile.TileLang.Scale.Cursor.half_odd, VeriTile.TileLang.Scale.Cursor.half_even] at hgen
      cases hgen
    · rw [hhand, if_neg (by omega)]; rfl

/-- UNSIGNED helper (round 63). A thread's return half on a chain: if thread `A` of CTA `bx` issued an
event at `w` after exactly `2 · k22J + 1` earlier ones, that event is its return half
`SyncCut.half c 256 (2 · k22J + 1)` (`K22PhaseProgram.returnAt`). -/
theorem k22W_return_event (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit)
    (initH : DistState) {u0 : Config Layout.K22PC}
    {s : Config (Except String VeriTile.TileLang.Scale.Cursor)} {u : Config Layout.K22PC}
    (hreach : K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) u0 s u)
    {bx g tx w : Nat} {e : Emission}
    (hxw : s.history[w]? = some (.issued (.thread (Layout.layoutCta 0 bx) g tx) e))
    (hsw : seenOf (s.history.take w) (.thread (Layout.layoutCta 0 bx) g tx) =
      2 * k22J (k22WL tk) bx + 1) :
    e.event = VeriTile.TileLang.Scale.SyncCut.half (Layout.layoutCta 0 bx) 256
      (2 * k22J (k22WL tk) bx + 1) := by
  obtain ⟨hp, -⟩ := k22W_phase tk env0 initH hreach bx
  obtain ⟨hiss, hl⟩ := genK22C_thread_countsR (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WCfg
    k22WClear (k22WL tk) 0 initH hreach hp rfl
  obtain ⟨hact, hph⟩ := hiss w e hxw
  obtain ⟨xr, hxr, -, hev⟩ := hp.returnAt hxw rfl (by simp [Occurrence.event?, hact]) hph
    (by rw [← hl, hsw])
  rw [hxw] at hxr
  cases hxr
  simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
  exact hev.2

/-- UNSIGNED (round 63). **The store side is before the barrier.** At a pair reachable from the
initial pair, with a block witness `bs`: if a segment of thread `(bx, tx)` at `i` accesses a cell
and its block holds an event of the hand thread `(bx, 0, tx)` of stage below 3 (a count store), the
thread had issued at most `2 · k22J` events before `i` (it is before its arrival). At count
`2 · k22J + 1` the segment is empty (`k22W_seg_mid_empty`); past the return, the return's block holds
the hand wait (`k22Occ_return_block`), which would come before the store in the hand history,
against the stage order `k22Hand_rank_mono`. -/
theorem k22W_store_count (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit)
    (initH : DistState) {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC}
    (hreach : K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) ((Layout.k22Launch (k22WL tk) 0 {}).initial initH) s u)
    {bs : List (List Occurrence)} (hfl : handEvents u.history = bs.flatten)
    (hH : HistRel (K22Occ (k22WL tk) 0) [] s.history bs)
    {bx tx i : Nat} {R W : Set Addr} {p : Addr} {bi : List Occurrence} {e1 : Emission}
    (hx : s.history[i]? = some (.segment (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) R W))
    (hp : p ∈ R ∨ p ∈ W) (hbi : bs[i]? = some bi)
    (hy1 : Occurrence.issued (.thread (Layout.layoutCta 0 bx) 0 tx) e1 ∈ bi)
    (hr1 : k22EvRank e1.event < 3) :
    seenOf (s.history.take i) (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) ≤
      2 * k22J (k22WL tk) bx := by
  by_contra hlt
  rcases Nat.lt_or_ge (seenOf (s.history.take i) (.thread (Layout.layoutCta 0 bx) (tx / 32) tx))
    (2 * k22J (k22WL tk) bx + 2) with h1 | h2
  · obtain ⟨rfl, rfl⟩ := k22W_seg_mid_empty tk env0 initH hreach hx (by omega)
    simp at hp
  · obtain ⟨w, e, hw, hxw, hsw⟩ := seenOf_reach (n := 2 * k22J (k22WL tk) bx + 1)
      (show _ < seenOf (s.history.take i) (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) by omega)
    have hev := k22W_return_event tk env0 initH hreach hxw hsw
    obtain ⟨bw, hbw, hOw⟩ := histRel_get hH hxw
    obtain ⟨e', rfl, hr'⟩ := k22Occ_return_block (by simpa using hOw) hev
    obtain ⟨P1, P2, h12, hP1, hP2⟩ :=
      flatten_getElem?_pair hw hbw hbi (List.mem_singleton_self _) hy1
    rw [← hfl] at hP1 hP2
    obtain ⟨i', j', hij', hi', hj'⟩ :=
      sublist_getElem?_pair (List.filter_sublist (l := u.history)) h12 hP1 hP2
    obtain ⟨cs, hrun⟩ := (simReach_rel hreach).handRun
    have := k22Hand_rank_mono (k22WL tk) 0 {} initH hrun hij' hi' hj'
    omega

/-- UNSIGNED named premise (round 63). **No generated thread of the pinned launch finishes before
its barrier's return.** At every pair reachable from the initial pair, a table thread `(bx, tx)`
with no cursor left has issued at least `2 · k22J + 2` events. The relation does not give it:
`Nested.program` finishes a thread whose walk faults (`toOption.getD .finish`), and `CurSim` relates
a finished generated thread to a finished hand thread at any count. -/
def K22NoEarlyFinish (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit) (initH : DistState) :
    Prop :=
  ∀ {s u}, K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk))
      ((Layout.k22Launch (k22WL tk) 0 {}).initial initH) s u →
    ∀ {bx tx : Nat}, K22Matched k22WThreadsF (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) →
      s.pc (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = none →
      2 * k22J (k22WL tk) bx + 2 ≤ seenOf s.history (.thread (Layout.layoutCta 0 bx) (tx / 32) tx)

theorem k22PCRank_start (L : LayoutParams) (bx tx : Nat) :
    k22PCRank (Layout.k22StartPC L bx tx) = 0 := by
  unfold Layout.k22StartPC; split_ifs <;> rfl

/-- UNSIGNED helper (round 63). At a reachable pair, a hand thread that has issued a stage-4 event
(a reduction load or an output store) is related to a generated thread past its barrier's return,
or to a finished one. -/
theorem k22W_post_hand (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit)
    (initH : DistState) {s : Config (Except String VeriTile.TileLang.Scale.Cursor)}
    {u : Config Layout.K22PC}
    (hreach : K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) ((Layout.k22Launch (k22WL tk) 0 {}).initial initH) s u)
    {bx tx : Nat} {e2 : Emission}
    (hy2 : Occurrence.issued (.thread (Layout.layoutCta 0 bx) 0 tx) e2 ∈ u.history)
    (hr2 : k22EvRank e2.event = 4) :
    s.pc (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) = none ∨
      seenOf s.history (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) =
        2 * k22J (k22WL tk) bx + 2 := by
  have hRs : K22SimRel k22WCfg k22WClear (k22WL tk) 0 initH s u := simReach_rel hreach
  obtain ⟨cs, hrun⟩ := hRs.handRun
  obtain ⟨-, -, hRd, hWt⟩ := k22HandRankInv_run (k22WL tk) 0 {} initH hrun
  have hwait : ∀ e' es hk, u.pc (.thread (Layout.layoutCta 0 bx) 0 tx) = some (.waiting e' es hk) →
      k22EvRank e'.event ≤ 3 → False := by
    intro e' es hk h he'
    obtain ⟨bx2, tx2, pc2, -, hn2, hle⟩ := hWt _ e' es hk h
    have := (k22Next_rank (k22WL tk) 0 {} hn2).1
    have := hle e2 hy2
    omega
  have hT := hRs.pcSim (Layout.layoutCta 0 bx) tx
  rcases hT with ⟨h0, -⟩ | ⟨bx', body, hcta, hcs, hs⟩
  · exact .inl h0
  · have hb : bx' = bx := by simp [Layout.layoutCta] at hcta; omega
    subst hb
    generalize hgc : s.pc (.thread (Layout.layoutCta 0 bx') (tx / 32) tx) = gc at hcs hs
    generalize hhc : u.pc (.thread (Layout.layoutCta 0 bx') 0 tx) = hc at hcs hs
    obtain ⟨-, -, -, -, h5, -⟩ := hs
    cases hcs with
    | start p hp =>
      have := hRd _ _ hhc e2 hy2; rw [k22PCRank_start] at this; omega
    | atClearBarrier e gk k hk he =>
      have := hRd _ _ hhc e2 hy2; rw [k22PCRank_start] at this; omega
    | atBarrier e e' gk hk ha hev =>
      exfalso
      obtain ⟨k, -, -, hh⟩ := hev
      refine hwait e' [] hk hhc ?_
      rw [hh]; split_ifs <;> simp [k22EvRank]
    | betweenHalves p hu hc0 hpend hterm hrest hn hph hh =>
      exfalso
      rcases hh with hh | ⟨e', hk, hh, -, he'⟩
      · subst hh; have := hRd _ _ hhc e2 hy2; simp [k22PCRank] at this; omega
      · subst hh; exact hwait e' [] hk hhc (by rw [he']; simp [k22EvRank])
    | afterExpBarrier p hpend hterm hph => exact .inr (h5 p rfl rfl)
    | afterBarrier p hp => exact .inr (h5 p rfl rfl)
    | finished => exact .inl rfl

/-- UNSIGNED helper (round 63). A thread with a segment on a chain's history has a table entry: the
segment ran from a ready cursor, which `CurSim` puts at a cursor `.ok p`, and the thread-table
invariant leaves an unmatched thread no such cursor. -/
theorem k22W_seg_matched (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit)
    (initH : DistState) {u0 : Config Layout.K22PC}
    {s : Config (Except String VeriTile.TileLang.Scale.Cursor)} {u : Config Layout.K22PC}
    (hreach : K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) u0 s u)
    {bx tx j : Nat} {R W : Set Addr}
    (hy : s.history[j]? = some (.segment (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) R W)) :
    K22Matched k22WThreadsF (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) := by
  obtain ⟨t, th, pc, hrt, -, hpc, -, -⟩ :=
    simReach_segment_origin hreach (by simp [Launch.initial]) hy
  by_contra hnm
  have hI := (k22W_thrInv tk env0 initH hrt _ hnm).1
  have hRt : K22SimRel k22WCfg k22WClear (k22WL tk) 0 initH t th := simReach_rel hrt
  have hT := hRt.pcSim (Layout.layoutCta 0 bx) tx
  rw [hpc] at hT
  rcases hT with ⟨h0, -⟩ | ⟨bx', body, -, hcs, -⟩
  · cases h0
  · generalize th.pc (.thread (Layout.layoutCta 0 bx) 0 tx) = hcur at hcs
    cases hcs with
    | start p _ => exact hI p hpc
    | betweenHalves p hu hc0 hpend hterm hrest hn hph hh => exact hI p hpc
    | afterExpBarrier p hpend hterm hph => exact hI p hpc
    | afterBarrier p _ => exact hI p hpc

/-- UNSIGNED (round 63). **The load side is past the barrier**, under `K22NoEarlyFinish`. At a
pair reachable from the initial pair, with a block witness `bs`: if a segment of thread `(bx, tx)`
at `j` accesses a cell and its block holds a stage-4 event of the hand thread `(bx, 0, tx)` (a
reduction load), the thread had issued at least `2 · k22J + 2` events before `j`. At count
`2 · k22J + 1` the segment is empty; below it, the thread's return is either later on the history
(its block's hand wait would come after the load, against `k22Hand_rank_mono`) or absent, and then
`k22W_post_hand` and `K22NoEarlyFinish` give a count of `2 · k22J + 2` at the pair, so the return is
on the history after all. -/
theorem k22W_load_count (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit)
    (initH : DistState) (hNF : K22NoEarlyFinish tk env0 initH)
    {s : Config (Except String VeriTile.TileLang.Scale.Cursor)} {u : Config Layout.K22PC}
    (hreach : K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) ((Layout.k22Launch (k22WL tk) 0 {}).initial initH) s u)
    {bs : List (List Occurrence)} (hfl : handEvents u.history = bs.flatten)
    (hH : HistRel (K22Occ (k22WL tk) 0) [] s.history bs)
    {bx tx j : Nat} {R W : Set Addr} {p : Addr} {bj : List Occurrence} {e2 : Emission}
    (hy : s.history[j]? = some (.segment (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) R W))
    (hp : p ∈ R ∨ p ∈ W) (hbj : bs[j]? = some bj)
    (hy2 : Occurrence.issued (.thread (Layout.layoutCta 0 bx) 0 tx) e2 ∈ bj)
    (hr2 : k22EvRank e2.event = 4) :
    2 * k22J (k22WL tk) bx + 2 ≤
      seenOf (s.history.take j) (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) := by
  by_contra hlt
  rcases Nat.lt_or_ge (seenOf (s.history.take j) (.thread (Layout.layoutCta 0 bx) (tx / 32) tx))
    (2 * k22J (k22WL tk) bx + 1) with h1 | h2
  swap
  · obtain ⟨rfl, rfl⟩ := k22W_seg_mid_empty tk env0 initH hreach hy (by omega)
    simp at hp
  have hmemU : Occurrence.issued (.thread (Layout.layoutCta 0 bx) 0 tx) e2 ∈ u.history := by
    have : Occurrence.issued (.thread (Layout.layoutCta 0 bx) 0 tx) e2 ∈ handEvents u.history := by
      rw [hfl]; exact List.mem_flatten.mpr ⟨bj, List.mem_of_getElem? hbj, hy2⟩
    exact (List.mem_filter.mp this).1
  have hall : 2 * k22J (k22WL tk) bx + 2 ≤
      seenOf s.history (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) := by
    rcases k22W_post_hand tk env0 initH hreach hmemU hr2 with h0 | h0
    · exact hNF hreach (k22W_seg_matched tk env0 initH hreach hy) h0
    · omega
  obtain ⟨w, e, hw, hxw, hsw⟩ := seenOf_reach (n := 2 * k22J (k22WL tk) bx + 1)
    (j := s.history.length) (show 2 * k22J (k22WL tk) bx + 1 <
      seenOf (s.history.take s.history.length) (.thread (Layout.layoutCta 0 bx) (tx / 32) tx) by
        rw [List.take_length]; omega)
  rcases Nat.lt_trichotomy w j with hwj | rfl | hjw
  · have := seenOf_take_mono s.history (.thread (Layout.layoutCta 0 bx) (tx / 32) tx)
      (show w + 1 ≤ j by omega)
    rw [seenOf_take_succ hxw] at this
    simp [issuedBy] at this
    omega
  · rw [hy] at hxw; cases hxw
  · have hev := k22W_return_event tk env0 initH hreach hxw hsw
    obtain ⟨bw, hbw, hOw⟩ := histRel_get hH hxw
    obtain ⟨e', rfl, hr'⟩ := k22Occ_return_block (by simpa using hOw) hev
    obtain ⟨P1, P2, h12, hP1, hP2⟩ :=
      flatten_getElem?_pair hjw hbj hbw hy2 (List.mem_singleton_self _)
    rw [← hfl] at hP1 hP2
    obtain ⟨i', j', hij', hi', hj'⟩ :=
      sublist_getElem?_pair (List.filter_sublist (l := u.history)) h12 hP1 hP2
    obtain ⟨cs, hrun⟩ := (simReach_rel hreach).handRun
    have := k22Hand_rank_mono (k22WL tk) 0 {} initH hrun hij' hi' hj'
    omega

/-- UNSIGNED helper (round 63). The access classes of one hand emission of thread `(bx, tx)`, with
the emitted event's stage `r`: a reduction load of column `tx` (stage 4); a count store of row
`tx`, or an `is_token_in_rank` store of a token `t ≡ tx` (stage 0); an output-count store at the
thread's own expert or rank (stage 4). -/
def K22AccCls (L : LayoutParams) (rank : Rank) (bx tx : Nat) (k : AccessKind) (q : Addr) (r : Nat) :
    Prop :=
  (k = .load ∧ r = 4 ∧ ∃ i, q = Layout.shExpertAddr rank bx i tx ∨ q = Layout.shRankAddr rank bx i tx) ∨
  (k = .store ∧ r = 0 ∧ ((∃ col, q = Layout.shExpertAddr rank bx tx col ∨
      q = Layout.shRankAddr rank bx tx col) ∨
    ∃ t col, t % L.threads = tx ∧ L.smBegin ≤ bx ∧ col < L.rankCount bx ∧
      q = Layout.isTokenInRankAddr rank t (L.rankBegin bx + col))) ∨
  (k = .store ∧ r = 4 ∧ ((bx < L.smBegin ∧ tx < L.expertCount bx ∧
      q = Layout.numTokensPerExpertAddr rank (L.expertBegin bx + tx)) ∨
    (L.smBegin ≤ bx ∧ tx < L.rankCount bx ∧
      q = Layout.numTokensPerRankAddr rank (L.rankBegin bx + tx))))

/-- UNSIGNED helper (round 63). **The access classes of one hand emission.** -/
theorem k22Next_cls (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg) {bx tx : Nat}
    {pc : Layout.K22PC} (hpc : K22PCOk L bx tx pc) {e : Emission} {es : List Emission}
    {kont : List (Option VeriTile.Triton.MemCell) → Layout.K22PC}
    (hn : Layout.k22Next L rank cfg bx tx pc = .emitGroup e es kont) {k : AccessKind} {q : Addr}
    {m : Mode} (hacc : (k, q, m) ∈ e.event.accesses) :
    K22AccCls L rank bx tx k q (k22EvRank e.event) := by
  cases pc with
  | expStore col =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .inr (.inl ⟨rfl, by simp [k22EvRank, Layout.shExpertAddr], .inl ⟨col, .inl rfl⟩⟩)
  | expBarArrive =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    simp [Event.accesses, Bump.accesses] at hacc
  | expBarWait =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    simp [Event.accesses] at hacc
  | expRedLoad i acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .inl ⟨rfl, rfl, i, .inl rfl⟩
  | expGlobalStore acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .inr (.inr ⟨rfl, by simp [k22EvRank, Layout.numTokensPerExpertAddr],
      .inl ⟨hpc.1, hpc.2, rfl⟩⟩)
  | rankTokStore tokIdx col =>
    simp only [Layout.k22Next] at hn
    split at hn
    · rename_i hTok
      simp only [Next.emitGroup.injEq] at hn
      obtain ⟨rfl, rfl, rfl⟩ := hn
      simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
      obtain ⟨rfl, rfl, rfl⟩ := hacc
      have hmem := List.getElem_mem hTok
      simp only [Layout.LayoutParams.stridedTokens, List.mem_filter, decide_eq_true_eq] at hmem
      exact .inr (.inl ⟨rfl, by simp [k22EvRank, Layout.isTokenInRankAddr],
        .inr ⟨_, col, hmem.2, hpc.1, hpc.2, rfl⟩⟩)
    · cases hn
  | rankShStore col =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .inr (.inl ⟨rfl, by simp [k22EvRank, Layout.shRankAddr], .inl ⟨col, .inr rfl⟩⟩)
  | rankBarArrive =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    simp [Event.accesses, Bump.accesses] at hacc
  | rankBarWait =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    simp [Event.accesses] at hacc
  | rankRedLoad i acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .inl ⟨rfl, rfl, i, .inr rfl⟩
  | rankGlobalStore acc =>
    simp only [Layout.k22Next, Next.emitGroup.injEq] at hn
    obtain ⟨rfl, rfl, rfl⟩ := hn
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hacc
    obtain ⟨rfl, rfl, rfl⟩ := hacc
    exact .inr (.inr ⟨rfl, by simp [k22EvRank, Layout.numTokensPerRankAddr],
      .inr ⟨hpc.1, hpc.2, rfl⟩⟩)
  | done => simp [Layout.k22Next] at hn

/-- UNSIGNED helper (round 63). The hand-run invariant behind `k22Hand_cls`: `K22HandAccInv`, and
every issued event of the history is an emission of `k22Next` of its thread from a PC in range. -/
def K22HandProv (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    (u : Config Layout.K22PC) : Prop :=
  K22HandAccInv L rank cfg u ∧ ∀ a e, Occurrence.issued a e ∈ u.history → ∃ bx tx pc kont,
    a = Layout.layoutThread rank bx tx ∧ K22PCOk L bx tx pc ∧
    Layout.k22Next L rank cfg bx tx pc = .emitGroup e [] kont

theorem k22HandProv_step (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    {u u' : Config Layout.K22PC} {c : Choice} (hI : K22HandProv L rank cfg u)
    (st : step (Layout.k22Launch L rank cfg) u c u') : K22HandProv L rank cfg u' := by
  obtain ⟨hA, hO⟩ := hI
  refine ⟨k22HandAccInv_step L rank cfg hA st, ?_⟩
  obtain ⟨-, -, hW, hP⟩ := hA
  cases st with
  | segment => intro a e h; exact hO a e (by simpa using h)
  | @fire a e es kont final values atPC owned events =>
    obtain ⟨bx, tx, pc, rfl, hb, ht, hpc, hn⟩ := hW a e es kont atPC
    obtain ⟨rfl, -, -, -⟩ := k22Next_ok L rank cfg hb ht hpc hn
    cases events with
    | cons access available ordered fire rest =>
      cases rest with
      | nil =>
        intro a' e' h
        rcases List.mem_append.1 h with h | h
        · exact hO a' e' h
        · simp only [List.mem_singleton, Occurrence.issued.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          exact ⟨bx, tx, pc, kont, rfl, hpc, hn⟩
  | deliver outstanding =>
    rw [hP] at outstanding
    have := congrArg List.length outstanding
    simp only [List.length_nil, List.length_append, List.length_cons] at this
    omega

/-- UNSIGNED helper (round 63). **The hand access classes by thread.** On every run of the hand
launch from its initial configuration, an access of an issued event of the history is by a hand
thread `(bx, tx)` in one of the classes of `K22AccCls`, with the event's stage. -/
theorem k22Hand_cls (L : LayoutParams) (rank : Rank) (cfg : Layout.K22BarrierCfg)
    (initH : DistState) {cs : Schedule} {u : Config Layout.K22PC}
    (hRun : Run (Layout.k22Launch L rank cfg) ((Layout.k22Launch L rank cfg).initial initH) cs u)
    {a : Agent} {e : Emission} (ho : Occurrence.issued a e ∈ u.history) {k : AccessKind} {q : Addr}
    {m : Mode} (hacc : (k, q, m) ∈ e.event.accesses) :
    ∃ bx tx, a = Layout.layoutThread rank bx tx ∧ K22AccCls L rank bx tx k q (k22EvRank e.event) := by
  have key : ∀ {v w : Config Layout.K22PC} {cs : Schedule}, Run (Layout.k22Launch L rank cfg) v cs w →
      K22HandProv L rank cfg v → K22HandProv L rank cfg w := by
    intro v w cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun hv => ih (k22HandProv_step L rank cfg hv st)
  have hI := key hRun ⟨k22HandAccInv_initial L rank cfg initH, fun _ _ h => by
    simp [Launch.initial] at h⟩
  obtain ⟨bx, tx, pc, kont, rfl, hpc, hn⟩ := hI.2 a e ho
  exact ⟨bx, tx, rfl, k22Next_cls L rank cfg hpc hn hacc⟩

/-- UNSIGNED helper (round 63). **The cross-thread pairs on one cell, on the pinned layout.** Two
accesses of one cell by two different hand threads, one a store, are a count store (stage 0) and a
reduction load (stage 4) of one CTA: the count rows, the `is_token_in_rank` tokens (`t ≡ tx`, one
rank CTA) and the output counts each have one writer, and loads are of the shared count buffers
only. -/
theorem k22W_hand_pair (tk : Fin 64 → Fin 8 → Int) {bx1 tx1 bx2 tx2 r1 r2 : Nat}
    {k1 k2 : AccessKind} {q : Addr} (hb1 : bx1 < (k22WL tk).numSMs) (hb2 : bx2 < (k22WL tk).numSMs)
    (ht1 : tx1 < 256) (ht2 : tx2 < 256)
    (h1 : K22AccCls (k22WL tk) 0 bx1 tx1 k1 q r1) (h2 : K22AccCls (k22WL tk) 0 bx2 tx2 k2 q r2)
    (hne : ¬ (bx1 = bx2 ∧ tx1 = tx2)) (hst : k1 = .store ∨ k2 = .store) :
    bx1 = bx2 ∧ ((r1 < 3 ∧ r2 = 4) ∨ (r1 = 4 ∧ r2 < 3)) := by
  have h9 := GeneratedLayout.k22WL_numSMs tk
  rw [h9] at hb1 hb2
  have hsm : (k22WL tk).smBegin = 8 := by
    simp [k22WL, Layout.LayoutParams.smBegin]
  have hE : (k22WL tk).expertsPerSM = 4 := by simp [k22WL]
  have hR : (k22WL tk).ranksPerSM = 8 := by simp [k22WL]
  have hT : (k22WL tk).threads = 256 := by simp [k22WL]
  have he1 := (k22WL tk).expertCount_le_expertsPerSM bx1
  have he2 := (k22WL tk).expertCount_le_expertsPerSM bx2
  have hr1 := (k22WL tk).rankCount_le_ranksPerSM bx1
  have hr2 := (k22WL tk).rankCount_le_ranksPerSM bx2
  rw [hE] at he1 he2
  rw [hR] at hr1 hr2
  simp only [Layout.LayoutParams.expertBegin, Layout.LayoutParams.rankBegin, hE, hR, hsm, hT,
    K22AccCls] at h1 h2
  rcases h1 with ⟨rfl, rfl, i1, hq1 | hq1⟩ | ⟨rfl, rfl, ⟨c1, hq1 | hq1⟩ | ⟨t1, c1, htx1, hs1, hc1, hq1⟩⟩ |
      ⟨rfl, rfl, ⟨hs1, hc1, hq1⟩ | ⟨hs1, hc1, hq1⟩⟩ <;>
    rcases h2 with ⟨rfl, rfl, i2, hq2 | hq2⟩ | ⟨rfl, rfl, ⟨c2, hq2 | hq2⟩ | ⟨t2, c2, htx2, hs2, hc2, hq2⟩⟩ |
      ⟨rfl, rfl, ⟨hs2, hc2, hq2⟩ | ⟨hs2, hc2, hq2⟩⟩ <;>
    rw [hq1] at hq2 <;>
    simp only [Layout.shExpertAddr, Layout.shRankAddr, Layout.isTokenInRankAddr,
      Layout.numTokensPerExpertAddr, Layout.numTokensPerRankAddr, Layout.layoutCta, Addr.mk.injEq,
      Space.shared.injEq, Cta.mk.injEq, List.cons.injEq, and_true, true_and, Nat.pair_eq_pair] at hq2 <;>
    (try simp at hq2) <;>
    (try simp at hst)
  all_goals first
    | (refine ⟨?_, ?_⟩; omega; decide)
    | (exfalso; exact hne ⟨hq2.1, hq2.2.1⟩)
    | (exfalso; obtain ⟨hq2a, hq2b⟩ := hq2; exact hne ⟨by omega, by omega⟩)
    | (exfalso; exact hne ⟨by omega, by omega⟩)

/-- UNSIGNED helper (round 63). A segment of thread `(c, g, tx)` on a chain's history has warp field
`g = tx / 32` (`pcDomG` at the configuration it ran from). -/
theorem k22W_seg_warp (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit)
    (initH : DistState) {u0 : Config Layout.K22PC}
    {s : Config (Except String VeriTile.TileLang.Scale.Cursor)} {u : Config Layout.K22PC}
    (hreach : K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
      (k22WL tk) 0 initH
      ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear).initial
        (k22WMemTk tk)) u0 s u)
    {c : Cta} {g tx j : Nat} {R W : Set Addr}
    (hy : s.history[j]? = some (.segment (.thread c g tx) R W)) : g = tx / 32 := by
  obtain ⟨t, th, pc, hrt, -, hpc, -, -⟩ :=
    simReach_segment_origin hreach (by simp [Launch.initial]) hy
  obtain ⟨c', t', he⟩ := (simReach_rel hrt).pcDomG _ (by rw [hpc]; rfl)
  simp only [Agent.thread.injEq] at he
  obtain ⟨rfl, rfl, rfl⟩ := he
  rfl

/-- UNSIGNED (round 63, candidate). **`K22HBCarry` from `K22NoEarlyFinish`.** Route (ii) of the
coordinator decision on #2597: the carry is proved on the generated side, with the hand history
used only for the access classes and the stage order. Let `x` at `i < j` and `y` at `j` be segments
of two generated threads `A ≠ B` accessing `k22φ q`, with hand events of their hand threads in their
blocks accessing `q`, one a store. By `k22Hand_cls` and `k22W_hand_pair` both threads are of one
CTA `bx`, and one hand event is a count store (stage 0, `DL:101` or `DL:143`) and the other a
reduction load (stage 4, `DL:106` or `DL:149`) of the count buffers `tokens_per_expert_per_thread` or
`tokens_per_rank_per_thread`. The store's thread is before its DL-85 arrival
(`k22W_store_count`), the load's after its return (`k22W_load_count`, from `K22NoEarlyFinish`), so
the DL-85 barrier halves `SyncCut.half c 256 (2 · k22J)` and `(2 · k22J + 1)` order them
(`k22W_rounds_hbR`); the reverse order does not occur. The hand `HB` premise of `K22HBCarry` is not
used. -/
theorem k22HBCarry_of_noEarlyFinish (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit)
    (initH : DistState) (hNF : K22NoEarlyFinish tk env0 initH) : K22HBCarry tk env0 initH := by
  intro s u hreach bs i j i' j' x y y1 y2 bi bj q kx ky k1 k2 hfl hH hij hx hy hprog hAx hAy hbi
    hbj hy1 hy2 hij' hi' hj' hA1 hA2 hst _
  obtain ⟨bi0, hbi0, hOi⟩ := histRel_get hH hx
  obtain ⟨bj0, hbj0, hOj⟩ := histRel_get hH hy
  rw [hbi] at hbi0
  rw [hbj] at hbj0
  cases hbi0
  cases hbj0
  simp only [List.nil_append] at hOi hOj
  obtain ⟨-, aX, RX, WX, rfl, hfX⟩ := k22Occ_access hOi hAx
  obtain ⟨-, aY, RY, WY, rfl, hfY⟩ := k22Occ_access hOj hAy
  have hpX : k22φ (k22WL tk) q ∈ RX ∨ k22φ (k22WL tk) q ∈ WX := by
    rcases hfX with ⟨-, h, -⟩ | ⟨-, h, -⟩
    · exact .inr h
    · exact .inl h
  have hpY : k22φ (k22WL tk) q ∈ RY ∨ k22φ (k22WL tk) q ∈ WY := by
    rcases hfY with ⟨-, h, -⟩ | ⟨-, h, -⟩
    · exact .inr h
    · exact .inl h
  obtain ⟨bxA, gA, txA, hpA, hSA⟩ := hOi
  obtain ⟨bxB, gB, txB, hpB, hSB⟩ := hOj
  simp only [Occurrence.program?, Option.some.injEq] at hpA hpB
  subst hpA hpB
  have hgA := k22W_seg_warp tk env0 initH hreach hx
  have hgB := k22W_seg_warp tk env0 initH hreach hy
  subst hgA hgB
  obtain ⟨e1, rfl, -⟩ := hSA.1 y1 hy1
  obtain ⟨e2, rfl, -⟩ := hSB.1 y2 hy2
  simp only [simAgent] at hy1 hy2 hi' hj' hA1 hA2
  obtain ⟨cs, hrun⟩ := (simReach_rel hreach).handRun
  obtain ⟨bx1, tx1, hag1, hc1⟩ :=
    k22Hand_cls (k22WL tk) 0 {} initH hrun (List.mem_of_getElem? hi') hA1
  obtain ⟨bx2, tx2, hag2, hc2⟩ :=
    k22Hand_cls (k22WL tk) 0 {} initH hrun (List.mem_of_getElem? hj') hA2
  simp only [Layout.layoutThread, Agent.thread.injEq] at hag1 hag2
  obtain ⟨hcA, -, rfl⟩ := hag1
  obtain ⟨hcB, -, rfl⟩ := hag2
  have hbA : bxA = bx1 := by simp [Layout.layoutCta] at hcA; omega
  have hbB : bxB = bx2 := by simp [Layout.layoutCta] at hcB; omega
  subst hbA hbB
  have hmA := k22W_seg_matched tk env0 initH hreach hx
  have hmB := k22W_seg_matched tk env0 initH hreach hy
  obtain ⟨-, hb1, ht1⟩ := GeneratedLayout.k22WThreadsS_matched.1 hmA
  obtain ⟨-, hb2, ht2⟩ := GeneratedLayout.k22WThreadsS_matched.1 hmB
  have h9 := GeneratedLayout.k22WL_numSMs tk
  have hne : ¬ (bxA = bxB ∧ txA = txB) := by
    rintro ⟨rfl, rfl⟩; exact hprog rfl
  obtain ⟨rfl, hr⟩ := k22W_hand_pair tk (by omega) (by omega) ht1 ht2 hc1 hc2 hne hst
  rcases hr with ⟨r1, r2⟩ | ⟨r1, r2⟩
  · have hcA := k22W_store_count tk env0 initH hreach hfl hH hx hpX hbi hy1 r1
    have hcB := k22W_load_count tk env0 initH hNF hreach hfl hH hy hpY hbj hy2 r2
    exact k22W_rounds_hbR tk env0 initH hreach rfl rfl hmA hmB (k22J (k22WL tk) bxA) hij hx hy rfl _
      (.inl ⟨⟨RX, WX, rfl⟩, hcA, hcB⟩)
  · have hcA := k22W_load_count tk env0 initH hNF hreach hfl hH hx hpX hbi hy1 r1
    have hcB := k22W_store_count tk env0 initH hreach hfl hH hy hpY hbj hy2 r2
    exact k22W_rounds_hbR tk env0 initH hreach rfl rfl hmA hmB (k22J (k22WL tk) bxA) hij hx hy rfl _
      (.inr ⟨hcA, hcB⟩)

/-- UNSIGNED (round 63, candidate). **`DRF` of the generated K22 launch from part (b) and
`K22NoEarlyFinish`.** `k22_generated_drf_of_carry_genOnly` with `K22HBCarry` discharged by
`k22HBCarry_of_noEarlyFinish`. Premises: `hrng`, `hc`, `hesc`, `hDL`, `K22GenOnlyNoRaceW1` and the
generated-side premise `K22NoEarlyFinish`. Restrictions as in the module docstring. -/
theorem k22_generated_drf_of_noEarlyFinish_genOnly (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env0 : Dist.Launch Unit) (initH : DistState)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels)
    (hDL : VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.DL135StepScoped)
    (hNF : K22NoEarlyFinish tk env0 initH) (hG : K22GenOnlyNoRaceW1 tk env0 initH) :
    DRF (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      (k22WMemTk tk) :=
  k22_generated_drf_of_carry_genOnly tk hrng env0 initH hc hesc hDL
    (k22HBCarry_of_noEarlyFinish tk env0 initH hNF) hG

/-! ## Round 64: part (b) discharged by writer 2's `k22_genOnly_noRace`

`K22GenOnlyNoRaceW1` was a local copy of writer 2's `K22GenOnlyNoRace` (text and binders unchanged;
`K22NoRaceOnW1` is `K22NoRaceOn` with its body copied). After merging writer 2's head the two are
equal by `rfl`, so `k22_genOnly_noRace` (under `hrng`, `hc`, `hesc`, `hDL`) gives the premise, and the
DRF theorem of round 63 loses it. -/

/-- UNSIGNED helper (round 64). The writer-1 copy of part (b) is writer 2's statement, by `rfl`. -/
theorem k22GenOnlyNoRaceW1_eq (tk : Fin 64 → Fin 8 → Int) (env0 : Dist.Launch Unit)
    (initH : DistState) :
    K22GenOnlyNoRaceW1 tk env0 initH =
      VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.K22GenOnlyNoRace tk env0 initH :=
  rfl

/-- UNSIGNED (round 64, candidate). **Part (b) holds**: writer 2's `k22_genOnly_noRace` under
`hrng`, `hc`, `hesc` and `hDL`, through `k22GenOnlyNoRaceW1_eq`. -/
theorem k22GenOnlyNoRaceW1_holds (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env0 : Dist.Launch Unit) (initH : DistState)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels)
    (hDL : VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.DL135StepScoped) :
    K22GenOnlyNoRaceW1 tk env0 initH :=
  (k22GenOnlyNoRaceW1_eq tk env0 initH) ▸
    VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.k22_genOnly_noRace tk hrng env0 initH hc hesc hDL

/-- UNSIGNED (round 64, candidate). **`DRF` of the generated K22 launch from `K22NoEarlyFinish`.**
`k22_generated_drf_of_noEarlyFinish_genOnly` with `K22GenOnlyNoRaceW1` discharged by
`k22GenOnlyNoRaceW1_holds`. Premises: `hrng`, `hc`, `hesc`, `hDL` and the generated-side premise
`K22NoEarlyFinish` only. Restrictions as in the module docstring. -/
theorem k22_generated_drf_of_noEarlyFinish (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env0 : Dist.Launch Unit) (initH : DistState)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels)
    (hDL : VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.DL135StepScoped)
    (hNF : K22NoEarlyFinish tk env0 initH) :
    DRF (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      (k22WMemTk tk) :=
  k22_generated_drf_of_noEarlyFinish_genOnly tk hrng env0 initH hc hesc hDL hNF
    (k22GenOnlyNoRaceW1_holds tk hrng env0 initH hc hesc hDL)

/-- UNSIGNED (round 64, candidate). **Non-vacuity of `k22_generated_drf_of_noEarlyFinish`, apart
from `hDL` and `K22NoEarlyFinish`.** At the witness of `k22_generated_drf_nonvacuous`: `hrng` holds
for the concrete `k22WTkDemo`; `hc` and `hesc` are the `#guard` facts of writer 2's module (checked
by evaluation, not by the kernel). For every `tk` meeting `hrng`, every `env0` and `initH`, given
`hc`: the conclusion `DRF` has a run of the generated launch from `k22WMemTk tk` with a non-empty
history; a pair reachable from the initial pair, where `K22NoEarlyFinish` and part (b) are stated,
has a non-empty generated history; and the cell set of part (b) contains every thread-local cell.
Not shown: `hDL` (#3022) and `K22NoEarlyFinish` (writer 2's lemmas). -/
theorem k22_generated_drf_of_noEarlyFinish_nonvacuous :
    (∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ k22WTkDemo t j ∧ k22WTkDemo t j < 2^31) ∧
    ∀ (tk : Fin 64 → Fin 8 → Int), (∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31) →
    ∀ (env0 : Dist.Launch Unit) (initH : DistState), LoweredAllocs k22WCfg →
      (∃ sched final, Run (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
          k22WClear) ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
            k22WClear).initial (k22WMemTk tk)) sched final ∧ final.history ≠ []) ∧
      (∃ s u, K22Reach (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear
          (k22WL tk) 0 initH
          ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
            k22WClear).initial (k22WMemTk tk))
          ((Layout.k22Launch (k22WL tk) 0 {}).initial initH) s u ∧ s.history ≠ []) ∧
      VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.k22LocalCells ⊆
        k22Extra (k22WL tk) 0 ∪ k22Cleared (k22WL tk) 0 := by
  refine ⟨k22_generated_drf_nonvacuous.1, fun tk hrng env0 initH hc => ?_⟩
  obtain ⟨hrun, hreach⟩ := k22_generated_drf_nonvacuous.2 tk hrng env0 initH hc
  exact ⟨hrun, hreach,
    (VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.k22_genOnly_noRace_nonvacuous tk hrng env0
      initH hc).2⟩

/-! ## Round 65: the final statement

Writer 2's `GeneratedLayout.k22_noEarlyFinish tk env0 initH hc` (#2915, merged into this branch)
has the binders and the conclusion of `K22NoEarlyFinish tk env0 initH`, so it discharges the last
named premise of `k22_generated_drf_of_noEarlyFinish`. The hand configuration `u0` of
`k22WFR_localStepR_pinnedBWB` is not a binder here: `DRF` does not mention it, and `K22Reach` fixes
the hand side at `(Layout.k22Launch (k22WL tk) 0 {}).initial initH`. -/

/-- UNSIGNED (round 65, candidate). **`DRF` of the generated K22 launch** `genLaunchC (k22WEnvR env0)
(k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear` from `k22WMemTk tk`, under exactly the four
premises of `k22WFR_localStepR_pinnedBWB`: `hrng` (`tk` within `int32`), `hc` (`LoweredAllocs
k22WCfg`, `#guard`), `hesc` (`K22EscapeLabels`, `#guard`) and `hDL` (`DL135StepScoped`, #3022).
Restrictions as in the module docstring. -/
theorem k22_generated_drf (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env0 : Dist.Launch Unit) (initH : DistState)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels)
    (hDL : VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.DL135StepScoped) :
    DRF (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      (k22WMemTk tk) :=
  k22_generated_drf_of_noEarlyFinish tk hrng env0 initH hc hesc hDL
    (GeneratedLayout.k22_noEarlyFinish tk env0 initH hc)

/-- UNSIGNED (round 65, candidate). **Non-vacuity of `k22_generated_drf`.** `hrng` holds for the
concrete `k22WTkDemo`; for every `tk` meeting `hrng`, every `env0` and `initH`, given `hc`, the
conclusion `DRF` has a run of the generated launch from `k22WMemTk tk` with a non-empty history.
`hc` is a premise here. `GeneratedK22DrfClosed` proves `hc`, `hesc` and `hDL` (#3025, #3022);
its `k22_generated_drf_nonvacuousJoint_closed` states the closed form. -/
theorem k22_generated_drf_nonvacuous' :
    (∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ k22WTkDemo t j ∧ k22WTkDemo t j < 2^31) ∧
    ∀ (tk : Fin 64 → Fin 8 → Int), (∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31) →
    ∀ (env0 : Dist.Launch Unit) (_initH : DistState), LoweredAllocs k22WCfg →
      ∃ sched final, Run (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
          k22WClear) ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
            k22WClear).initial (k22WMemTk tk)) sched final ∧ final.history ≠ [] :=
  ⟨k22_generated_drf_nonvacuous.1, fun tk hrng env0 initH hc =>
    (k22_generated_drf_nonvacuous.2 tk hrng env0 initH hc).1⟩

/-- UNSIGNED (round 66, candidate). **`k22_generated_drf` together with its non-vacuity witness**
(premise-review item 4 on #2597). From the binders of `k22_generated_drf` and no other premise: the
generated launch is `DRF` from `k22WMemTk tk`, and a run of that same launch from its initial
configuration (writer 2's `k22_generated_drf_nonvacuousRun`, 515 steps) holds two plain accesses of
one cell by different threads, one a store, in the shape of `DataRace` but ordered by `HB`, so `DRF`
excludes that pair because of the DL-85 wait and not because the run is blocked. -/
theorem k22_generated_drf_nonvacuousJoint (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env0 : Dist.Launch Unit) (initH : DistState)
    (hc : LoweredAllocs k22WCfg) (hesc : K22EscapeLabels)
    (hDL : VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout.DL135StepScoped) :
    DRF (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      (k22WMemTk tk) ∧
    ∃ sched s, Run (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
        k22WClear) ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
          k22WClear).initial (k22WMemTk tk)) sched s ∧
      ∃ i j x y p k k' m m', i < j ∧ s.history[i]? = some x ∧ s.history[j]? = some y ∧
        x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
        ¬ Mode.AtomicFor x.owner y.owner m m' ∧ x.owner ≠ y.owner ∧
        HB (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
          s.history p i j :=
  ⟨k22_generated_drf tk hrng env0 initH hc hesc hDL,
    GeneratedLayout.k22_generated_drf_nonvacuousRun tk hrng env0 hc⟩

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer
