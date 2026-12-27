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

**Not proved: `k22_generated_drf` with only the four premises.** It is
`k22_generated_drf_of_reflect` once `K22RaceReflect` is proved.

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

**Restrictions (from the premise review of `pinnedBWB`; they carry over unchanged).**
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
- the hand side starts at the hand initial configuration `u0 = (k22Launch (k22WL tk) 0 {}).initial
  initH`, for every `initH`;
- `hc` and `hesc` rest on `#guard` (writer 2's module) until #3025 lands, and `hDL` is open until
  #3022 lands.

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

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer
