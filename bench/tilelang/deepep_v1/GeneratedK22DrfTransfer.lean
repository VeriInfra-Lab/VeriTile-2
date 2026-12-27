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

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer
