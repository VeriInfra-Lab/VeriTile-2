/-
Copyright (c) 2026 VeriInfra-Lab. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
-/
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import bench.tilelang.deepep_v1_combine.EndToEndMemoryRouted

/-!
# DeepEP v1 Concurrent Multi-Rank `GenK22Correct` Lifting & L0/L1 → K23 Entry Bridge (`#2600` Gap 6)

UNSIGNED. Additive hand-side composition module closing Interface Table `8059652563` §5 item 4
(L0/L1 per-rank `GenK22Correct` → concurrent multi-rank K22 → K23 entry) without modifying any
existing Lean file, `GeneratedK22*`, `GeneratedLayoutLaunch`, or any signed/frozen table:

1. **Generic Rank-Disjoint Concurrent Multi-Rank Launch Combinator (`multiRankDisjointLaunch`):**
   - Given ANY per-rank family `l : Fin numRanks → Launch PC` (polymorphic in `PC : Type`, covering
     both hand `K22PC` and generated `Except String Cursor`) whose launches are rank-local
     (`RankLocalLaunch r.val (l r)`) and share compatible launch metadata (`MultiRankCompat`),
     `multiRankDisjointLaunch` executes all `numRanks` ranks concurrently in ONE S4 `Launch PC`.
   - Proves exact per-rank projection (`multiRankDisjoint_project`), happens-before lifting across
     rank-filtered histories (`multiRankDisjoint_hb_lift`), and componentwise lifting of:
     - `DRF` (`multiRankDisjoint_drf`),
     - `¬ Fault` (`multiRankDisjoint_noFault`),
     - `CanCompleteFromEveryPrefix` (`multiRankDisjoint_canComplete`),
     - `Completes` (`multiRankDisjoint_completes`),
     - `SoundLaunch` (`multiRankDisjoint_soundLaunch`), and
     - arbitrary rank-conjunctive postconditions.

2. **Per-Rank `GenK22CorrectOf` (Named Premise) → Concurrent Multi-Rank K22 (`multiRankGenK22_correct`):**
   - Defines `GenRankClearBarrier`, `GenK22PostOf`, and `GenK22CorrectOf` matching `#2833`'s
     `RankClearBarrier`, `GenK22Post`, and `GenK22Correct` signatures, taking `GenK22CorrectOf`
     strictly as a **named per-rank hypothesis** (without proving `GenK22Correct` itself).
   - Lifts per-rank `GenK22CorrectOf` to concurrent multi-rank `GenK22MultiRankPost` (both with
     `SoundLaunch` via `multiRankGenK22_correct` and without `SoundLaunch` via
     `multiRankGenK22_correct_noSound`).

3. **L0/L1 Address & Value Maps (`k22RowMajorAddrMap` `k22φ`, `k22Int32ValMap` `ψ`) & K23 Entry Bridge:**
   - `k22RowMajorAddrMap N` matches `#2833`'s `k22φ` (`is_token_in_rank` `Nat.pair t d ↦ t * N + d`,
     `tokens_per_rank_per_thread` `↦ a * 8 + b`, `tokens_per_expert_per_thread` `↦ a * 4 + b`,
     identity elsewhere) and agrees identically with `deepepChainAddrMap N C` on K22's three global
     output regions (`k22RowMajorAddrMap_eq_deepepChainAddrMap_on_k22`).
   - `k22Int32ValMap` / `k22RegionValMap` and their left inverses bridge `nat ↔ int32` on
     `num_tokens_per_rank` and `num_tokens_per_expert` while keeping `is_token_in_rank` boolean and
     leaving all non-K22 regions untouched (`transportStateUnderAddrValMap`).
   - Discharges BOTH the direct G-layout K23 entry (`K22RowMajorInt32EntryForK23`) AND the pulled-back
     H-layer `memRoutedExtK23Launch` entry (`AfterNotifyExtDispatchWithChPrefix` + row-major
     `AfterNotifyExtDispatchWithChPrefixRowMajor`), and composes the full 6-stage end-to-end chain
     `multiRankDisjointLaunch l → transportStateUnderAddrValMap → memRoutedExtK23Launch →
     memRoutedExtDispatchLaunch → applyLocalExpertsExt → repairedExtK27Launch →
     resetK28GeneralSharedMem → generalCombineS4Launch`.

4. **Zero-Binder Concrete Non-Vacuity Witnesses & Non-Vacuous Single-Change Negative Controls:**
   - Instantiates `RankLocalLaunch`, `MultiRankCompat`, and `GenK22CorrectOf` with BOTH:
     - the real per-rank `k22Launch` from `GetDispatchLayoutContract.lean` at `φ = id, ψ = id`
       (`N = 2` and `N = 3`), AND
     - a minimal reference rank-local launch `k22RowMajorInt32Launch` writing `.of .int` counts and
       row-major `t * N + d` `is_token_in_rank` booleans at `φ = k22RowMajorAddrMap, ψ = k22Int32ValMap`,
       exercising the FULL 6-stage chain `deepep_genK22_to_k23_and_chain_completes` from a real
       concurrent `multiRankDisjointLaunch` run at `N = 2` and `N = 3` (proving non-vacuity of the
       G-layout chain premises; proving `RankLocalLaunch`, `MultiRankCompat`, and `GenK22CorrectOf`
       for `#2833`'s generated `genLaunchC` itself remains open).
   - Proves three non-vacuous single-change negative controls:
     1. Concurrent cross-rank write to one shared global cell (`numTokensPerRankAddr 0 0`) breaks `DRF`.
     2. Running `memRoutedExtK23Launch` on `K22RowMajorInt32EntryForK23` **without** the `nat ↔ int32`
        value map completes (`Completes`) and fails `AfterNotifyExtDispatchWithChPrefix`.
     3. Running `memRoutedExtK23Launch` on row-major `is_token_in_rank` **without** the `k22φ` address
        map completes (`Completes`) and fails `AfterNotifyExtDispatchWithChPrefix`. -/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.MultiRankGenK22Bridge

open scoped BigOperators
open VeriTile.Dist
open VeriTile.Triton (MemCell)
open VeriTile.Bench.TileScaleDeepEPV1.Parametric
  (DispatchParams canonicalCellWrites twoRankFixtureParams)
open VeriTile.Bench.TileScaleDeepEPV1.Layout
  (LayoutParams K22PC K22BarrierCfg K22ClearCfg DL85CompilerBarrier DL85ClearOrdering
   k22Launch k22Next k22EmptySeg k22StartPC k22_correct K22LayoutPost IsK22WrittenAddr
   layoutCta layoutThread ctaRoster
   numTokensPerExpertAddr numTokensPerRankAddr isTokenInRankAddr shExpertAddr shRankAddr
   dl85CompilerBarrier_satisfiable dl85ClearOrdering_satisfiable)
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
  (Run.trans Run.induction_snoc mkGarbageSendHeadState)
open VeriTile.Bench.TileScaleDeepEPV1.ParametricLink
  (ExtendedDispatchParams ExtPC ExtK25DispatchPost repairedExtVariant concreteExtWitnessParams)
open VeriTile.Bench.TileScaleDeepEPV1Combine
open VeriTile.Bench.TileScaleDeepEPV1Combine.ParametricS4General
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndK22Extended
  (routingOfK22State numTokensPerRankOfK22State rankExpertContributionExt topkExpertEvalExt
   evalLocalExpertsExt evalLocalExpertsExt_eq_of_extK25 extCombineParamsOfDispatch
   extDispatch_chPos_chRouteToken_eq
   witnessVecExpert2H threeRankExtWitnessParams)
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndMultiChannelChain
  (k22RankLayout applyLocalExpertsExt repairedExtK27Launch repairedExtK27_completes)
open VeriTile.Bench.TileScaleDeepEPV1Combine.EndToEndGeneralK28
  (genCombineParamsOfDispatch resetK28GeneralSharedMem resetK28GeneralSharedMem_numRanks
   resetK28GeneralSharedMem_genStart resetK28GeneralSharedMem_cell_global)
open VeriTile.Bench.TileScaleDeepEPV1Combine.MemoryRoutedK23K25
  (MemK23PC MemExtPC
   chPrefixAddr memRoutedExtK23Launch memRoutedExtK23_safe memRoutedExtK23_completes
   memRoutedExtK23_implementsAll memRoutedExtK23_discharges_extDispatchWithChPrefix
   AfterNotifyExtDispatchWithChPrefix AfterNotifyExtDispatchWithChPrefixRowMajor
   memRoutedExtDispatchLaunch memRoutedExtDispatch_safe memRoutedExtDispatch_completes
   memRoutedExtDispatch_implementsAll MemExtK25DispatchPost
   rowMajorIsTokenInRankAddr deepepChainAddrMap deepepChainAddrMapInv
   deepepChainAddrMap_leftInvOn deepepCombineAddrMapInv deepepCombineAddrMap_leftInvOn
   transportStateUnderMap transportStateUnderMap_memView
   memView_afterNotifyExtDispatchWithChPrefix_iff memView_genAfterNotifyS4_iff)

/-! ## 1. Rank Ownership & Generic Rank-Disjoint Concurrent Multi-Rank Launch Combinator -/

section RankDisjointCombinator

/-- Owning rank of a `Space`. Every S4 memory space belongs to one unique rank. -/
def spaceRank : Space → Rank
  | .global r => r
  | .shared c | .fragment c | .local c _ | .barrier c | .tmem c => c.rank

/-- Owning rank of an `Addr`. -/
def addrRank (p : Addr) : Rank := spaceRank p.space

/-- Owning rank of a `Counter` (`none` only for cross-rank `.rendezvous`). -/
def counterRank : Counter → Option Rank
  | .word p => some (addrRank p)
  | .phase c _ => some c.rank
  | .rendezvous _ => none
  | .delivered a => some a.rankOf

/-- Owning rank of a history `Occurrence`. -/
def occRank (o : Occurrence) : Rank := o.owner.rankOf

/-- Two `DistState`s agree on rank `r`: same `numRanks`, same cells for all rank-`r` addresses,
and same thread/CTA local contexts for all rank-`r` agents. -/
structure AgreeOnRank (r : Rank) (σ₁ σ₂ : DistState) : Prop where
  numRanks : σ₁.numRanks = σ₂.numRanks
  cell : ∀ p, addrRank p = r → σ₁.cell p = σ₂.cell p
  context : ∀ a, a.rankOf = r → σ₁.context a = σ₂.context a

theorem AgreeOnRank.refl (r : Rank) (σ : DistState) : AgreeOnRank r σ σ :=
  ⟨rfl, fun _ _ => rfl, fun _ _ => rfl⟩

theorem AgreeOnRank.symm {r : Rank} {σ₁ σ₂ : DistState} (h : AgreeOnRank r σ₁ σ₂) :
    AgreeOnRank r σ₂ σ₁ :=
  ⟨h.numRanks.symm, fun p hp => (h.cell p hp).symm, fun a ha => (h.context a ha).symm⟩

theorem AgreeOnRank.trans {r : Rank} {σ₁ σ₂ σ₃ : DistState}
    (h12 : AgreeOnRank r σ₁ σ₂) (h23 : AgreeOnRank r σ₂ σ₃) :
    AgreeOnRank r σ₁ σ₃ :=
  ⟨h12.numRanks.trans h23.numRanks,
   fun p hp => (h12.cell p hp).trans (h23.cell p hp),
   fun a ha => (h12.context a ha).trans (h23.context a ha)⟩

/-- Rank-locality structural premise for one rank's S4 launch `lr : Launch PC` on rank `r : Rank`:
only rank-`r` agents start, non-rank-`r` agents finish immediately, segments and emitted event groups
stay inside rank `r` (cells, local contexts, actors, barrier counters `b.counter.IsBarrier`) with
zero asynchronous transfers, and `lr.cells.put` modifies only the targeted cell. Proved in §4 for
hand `k22Launch` and the minimal reference row-major/int32 launch `k22RowMajorInt32Launch`; proving
this premise for `#2833`'s generated `genLaunchC` remains an open obligation. -/
structure RankLocalLaunch {PC : Type} (r : Rank) (lr : Launch PC) : Prop where
  start_rank : ∀ a, (lr.start a).isSome → a.rankOf = r
  next_other : ∀ a pc σ, a.rankOf ≠ r → (lr.program a).next pc σ = .finish
  cells_local : ∀ σ₁ σ₂ p v, σ₁.cell p = σ₂.cell p →
      (lr.cells.put σ₁ p v).numRanks = σ₁.numRanks ∧
      (∀ q, q ≠ p → (lr.cells.put σ₁ p v).cell q = σ₁.cell q) ∧
      (∀ a, (lr.cells.put σ₁ p v).context a = σ₁.context a) ∧
      (lr.cells.put σ₁ p v).cell p = (lr.cells.put σ₂ p v).cell p
  seg_reads_rank : ∀ a pc σ p, a.rankOf = r → p ∈ ((lr.program a).segment pc).reads σ → addrRank p = r
  seg_writes_rank : ∀ a pc σ p, a.rankOf = r → p ∈ ((lr.program a).segment pc).writes σ → addrRank p = r
  seg_reads_agree : ∀ a pc σ₁ σ₂, a.rankOf = r → AgreeOnRank r σ₁ σ₂ →
      ((lr.program a).segment pc).reads σ₁ = ((lr.program a).segment pc).reads σ₂
  seg_writes_agree : ∀ a pc σ₁ σ₂, a.rankOf = r → AgreeOnRank r σ₁ σ₂ →
      ((lr.program a).segment pc).writes σ₁ = ((lr.program a).segment pc).writes σ₂
  seg_run_local : ∀ a pc σ₁ σ₂ m₁, a.rankOf = r → AgreeOnRank r σ₁ σ₂ →
      ((lr.program a).segment pc).run σ₁ = some m₁ →
      (∀ p, addrRank p ≠ r → m₁.cell p = σ₁.cell p) ∧
      (∀ b, b.rankOf ≠ r → m₁.context b = σ₁.context b) ∧
      m₁.numRanks = σ₁.numRanks ∧
      ∃ m₂, ((lr.program a).segment pc).run σ₂ = some m₂ ∧ AgreeOnRank r m₁ m₂
  next_agree : ∀ a pc σ₁ σ₂, a.rankOf = r → AgreeOnRank r σ₁ σ₂ →
      (lr.program a).next pc σ₁ = (lr.program a).next pc σ₂
  emit_rank : ∀ a pc σ h t k, a.rankOf = r → (lr.program a).next pc σ = .emitGroup h t k →
      ∀ x ∈ h :: t,
        x.actor.rankOf = r ∧
        (∀ tr, x.event ≠ .initiate tr) ∧
        (∀ ak p m, (ak, p, m) ∈ x.event.accesses → addrRank p = r) ∧
        (∀ b, x.event.bump? = some b → counterRank b.counter = some r ∧ b.counter.IsBarrier) ∧
        (∀ c cmp n m, x.event = .wait c cmp n m → counterRank c = some r)

/-- Shared launch metadata agreed across all `numRanks` rank-local launches. -/
structure MultiRankCompat {PC : Type} (numRanks : Nat) (l : Fin numRanks → Launch PC) where
  symm : VeriTile.Triton.RegionName → Bool
  reach : ShmemReach
  gridRank : Rank → Nat
  abstractInitial : {c : Counter // ∀ p, c ≠ .word p} → Nat
  roster : Counter → Option (List Agent)
  cells : CellWrites
  symm_eq : ∀ r : Fin numRanks, (l r).symm = symm
  reach_eq : ∀ r : Fin numRanks, (l r).reach = reach
  gridRank_eq : ∀ r : Fin numRanks, (l r).gridRank r.val = gridRank r.val
  abstractInitial_eq : ∀ (r : Fin numRanks) (c : {c : Counter // ∀ p, c ≠ .word p}),
      counterRank c.val = some r.val → (l r).abstractInitial c = abstractInitial c
  roster_eq : ∀ (r : Fin numRanks) (c : Counter),
      counterRank c = some r.val → (l r).roster c = roster c
  cells_eq : ∀ r : Fin numRanks, (l r).cells = cells

/-- Idle program for inactive agents outside `[0, numRanks)`. -/
def idleAgentProgram (PC : Type) (a : Agent) : AgentProgram PC where
  segment _ := ⟨a, some, fun _ => ∅, fun _ => ∅⟩
  next _ _ := .finish

/-- UNSIGNED. **Generic Rank-Disjoint Concurrent Multi-Rank S4 Launch Combinator:**
combines any family `l : Fin numRanks → Launch PC` of rank-local launches into ONE concurrent S4
`Launch PC` running all `numRanks` ranks simultaneously on a shared `DistState`. -/
def multiRankDisjointLaunch {PC : Type} (numRanks : Nat) (l : Fin numRanks → Launch PC)
    (compat : MultiRankCompat numRanks l) : Launch PC where
  program a :=
    if h : a.rankOf < numRanks then (l ⟨a.rankOf, h⟩).program a
    else idleAgentProgram PC a
  start a :=
    if h : a.rankOf < numRanks then (l ⟨a.rankOf, h⟩).start a
    else none
  symm := compat.symm
  reach := compat.reach
  gridRank := compat.gridRank
  abstractInitial := compat.abstractInitial
  roster := compat.roster
  cells := compat.cells

/-! ### 1.1 List-Filter Order Embedding & Trace/Counter Preservation Helpers -/

/-- Index map from a filtered list `xs.filter p` back into `xs`: strictly monotone and value-preserving. -/
private def filterEmbAux {α : Type} (p : α → Bool) :
    (xs : List α) → (k : Nat) → k < (xs.filter p).length → Fin xs.length
  | [], _, hk => absurd hk (by simp)
  | x :: xs, k, hk =>
    if hp : p x = Bool.true then
      match k with
      | 0 => ⟨0, Nat.zero_lt_succ _⟩
      | k' + 1 =>
        let r := filterEmbAux p xs k' (by simpa [List.filter_cons, hp] using hk)
        ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩
    else
      let r := filterEmbAux p xs k (by simpa [List.filter_cons, hp] using hk)
      ⟨r.val + 1, Nat.succ_lt_succ r.isLt⟩

private theorem filterEmbAux_get {α : Type} (p : α → Bool) :
    ∀ (xs : List α) (k : Nat) (hk : k < (xs.filter p).length),
      xs[(filterEmbAux p xs k hk).val]'(filterEmbAux p xs k hk).isLt = (xs.filter p)[k]'hk
  | [], _, hk => absurd hk (by simp)
  | x :: xs, k, hk => by
    unfold filterEmbAux
    by_cases hp : p x = Bool.true
    · simp only [dif_pos hp]
      cases k with
      | zero => simp [hp]
      | succ k' =>
        simp only [List.getElem_cons_succ]
        have hih := filterEmbAux_get p xs k' (by simpa [List.filter_cons, hp] using hk)
        simpa [List.filter_cons, hp] using hih
    · simp only [dif_neg hp]
      simp only [List.getElem_cons_succ]
      have hih := filterEmbAux_get p xs k (by simpa [List.filter_cons, hp] using hk)
      simpa [List.filter_cons, hp] using hih

private theorem filterEmbAux_mono {α : Type} (p : α → Bool) :
    ∀ (xs : List α) (k₁ k₂ : Nat) (h1 : k₁ < (xs.filter p).length) (h2 : k₂ < (xs.filter p).length),
      k₁ < k₂ → (filterEmbAux p xs k₁ h1).val < (filterEmbAux p xs k₂ h2).val
  | [], _, _, h1, _, _ => absurd h1 (by simp)
  | x :: xs, k₁, k₂, h1, h2, hlt => by
    unfold filterEmbAux
    by_cases hp : p x = Bool.true
    · rw [dif_pos hp, dif_pos hp]
      cases k₁ with
      | zero =>
        cases k₂ with
        | zero => omega
        | succ k₂' => exact Nat.zero_lt_succ _
      | succ k₁' =>
        cases k₂ with
        | zero => omega
        | succ k₂' =>
          exact Nat.succ_lt_succ (filterEmbAux_mono p xs k₁' k₂' _ _ (Nat.lt_of_succ_lt_succ hlt))
    · rw [dif_neg hp, dif_neg hp]
      exact Nat.succ_lt_succ (filterEmbAux_mono p xs k₁ k₂ _ _ hlt)

private theorem filterEmbAux_surj {α : Type} (p : α → Bool) :
    ∀ (xs : List α) (i : Nat) (hi : i < xs.length),
      p (xs[i]'hi) = Bool.true →
      ∃ (k : Nat) (hk : k < (xs.filter p).length), (filterEmbAux p xs k hk).val = i
  | [], _, hi, _ => absurd hi (by simp)
  | x :: xs, i, hi, hpi => by
    cases i with
    | zero =>
      simp only [List.getElem_cons_zero] at hpi
      refine ⟨0, by simp [hpi], ?_⟩
      simp [filterEmbAux, hpi]
    | succ i' =>
      simp only [List.getElem_cons_succ] at hpi
      obtain ⟨k', hk', heq⟩ := filterEmbAux_surj p xs i' (Nat.lt_of_succ_lt_succ hi) hpi
      by_cases hp : p x = Bool.true
      · refine ⟨k' + 1, by simpa [List.filter_cons, hp] using Nat.succ_lt_succ hk', ?_⟩
        simp [filterEmbAux, hp, heq]
      · refine ⟨k', by simpa [List.filter_cons, hp] using hk', ?_⟩
        simp [filterEmbAux, hp, heq]

private theorem filterEmbAux_take_filter {α : Type} (p : α → Bool) :
    ∀ (xs : List α) (k : Nat) (hk : k < (xs.filter p).length),
      (xs.take (filterEmbAux p xs k hk).val).filter p = (xs.filter p).take k
  | [], _, hk => absurd hk (by simp)
  | x :: xs, k, hk => by
    unfold filterEmbAux
    by_cases hp : p x = Bool.true
    · rw [dif_pos hp]
      cases k with
      | zero => simp
      | succ k' =>
        simp only [List.take_succ_cons, List.filter_cons, hp, ↓reduceIte]
        exact congrArg (x :: ·) (filterEmbAux_take_filter p xs k' _)
    · rw [dif_neg hp]
      simp only [List.take_succ_cons, List.filter_cons, hp, Bool.false_eq_true, ↓reduceIte]
      exact filterEmbAux_take_filter p xs k _

private theorem filterEmbAux_take_succ_filter {α : Type} (p : α → Bool) :
    ∀ (xs : List α) (k : Nat) (hk : k < (xs.filter p).length),
      (xs.take ((filterEmbAux p xs k hk).val + 1)).filter p = (xs.filter p).take (k + 1)
  | [], _, hk => absurd hk (by simp)
  | x :: xs, k, hk => by
    unfold filterEmbAux
    by_cases hp : p x = Bool.true
    · rw [dif_pos hp]
      cases k with
      | zero => simp [hp]
      | succ k' =>
        simp only [List.take_succ_cons, List.filter_cons, hp, ↓reduceIte]
        exact congrArg (x :: ·) (filterEmbAux_take_succ_filter p xs k' _)
    · rw [dif_neg hp]
      simp only [List.take_succ_cons, List.filter_cons, hp, Bool.false_eq_true, ↓reduceIte]
      exact filterEmbAux_take_succ_filter p xs k _

/-- Well-formedness predicate for a history produced by rank-local launches: no deliveries,
and every occurrence only accesses addresses and bumps/waits counters belonging to its own rank. -/
private def HistRankLocal (h : History) : Prop :=
  ∀ o ∈ h,
    (∀ a t s, o ≠ .delivered a t s) ∧
    (∀ a e, o.event? = some (a, e) → a.rankOf = occRank o) ∧
    (∀ a, o.program? = some a → a.rankOf = occRank o) ∧
    (∀ p k m, o.access p k m → addrRank p = occRank o) ∧
    (∀ a e b, o.event? = some (a, e) → e.bump? = some b →
      counterRank b.counter = some (occRank o) ∧ b.counter.IsBarrier) ∧
    (∀ a c cmp n m, o.event? = some (a, .wait c cmp n m) → counterRank c = some (occRank o))

/-- Helper: `Counter.value` on `h.filter (occRank · = r)` equals `Counter.value` on `h` for any
counter `c` owned by rank `r` when `HistRankLocal h` holds. -/
private theorem counterValue_filter_rank (init : Counter → Nat) (r : Rank) (c : Counter)
    (hc : counterRank c = some r) :
    ∀ (h : History), HistRankLocal h →
      Counter.value init ((h.filter (fun o => decide (occRank o = r))).filterMap Occurrence.event?) c =
      Counter.value init (h.filterMap Occurrence.event?) c := by
  intro h hLoc
  unfold Counter.value
  have hFold : ∀ (acc : Nat) (xs : History), HistRankLocal xs →
      ((xs.filter (fun o => decide (occRank o = r))).filterMap Occurrence.event?).foldl
        (fun v x => match x.2.bump? with | some b => if b.counter = c then b.op.apply v b.amount else v | none => v) acc =
      (xs.filterMap Occurrence.event?).foldl
        (fun v x => match x.2.bump? with | some b => if b.counter = c then b.op.apply v b.amount else v | none => v) acc := by
    intro acc xs
    induction xs generalizing acc with
    | nil => intro _; rfl
    | cons o os ih =>
      intro hL
      have hLo := hL o List.mem_cons_self
      have hLos : HistRankLocal os := fun y hy => hL y (List.mem_cons_of_mem _ hy)
      by_cases hr : occRank o = r
      · simp only [List.filter_cons, decide_eq_true hr, ↓reduceIte, List.filterMap_cons]
        cases hEv : o.event? with
        | none => exact ih acc hLos
        | some ae => exact ih _ hLos
      · simp only [List.filter_cons, decide_eq_false hr, Bool.false_eq_true, ↓reduceIte, List.filterMap_cons]
        cases hEv : o.event? with
        | none => exact ih acc hLos
        | some ae =>
          dsimp only [List.foldl_cons]
          cases hB : ae.2.bump? with
          | none => exact ih acc hLos
          | some b =>
            have hne : b.counter ≠ c := by
              intro heq
              have hbr := (hLo.2.2.2.2.1 ae.1 ae.2 b hEv hB).1
              rw [heq, hc] at hbr
              exact hr (Option.some.inj hbr.symm)
            simp only [if_neg hne]
            exact ih acc hLos
  exact hFold (init c) h hLoc

/-- Helper: `Trace.arrivals` on `h.filter (occRank · = r)` equals `Trace.arrivals` on `h` for
any counter `c` owned by rank `r` when `HistRankLocal h` holds. -/
private theorem arrivals_filter_rank (r : Rank) (c : Counter) (hc : counterRank c = some r)
    (who : Agent) (h : History) (hLoc : HistRankLocal h) :
    Trace.arrivals ((h.filter (fun o => decide (occRank o = r))).filterMap Occurrence.event?) who c =
    Trace.arrivals (h.filterMap Occurrence.event?) who c := by
  unfold Trace.arrivals
  induction h with
  | nil => rfl
  | cons o os ih =>
    have hLo := hLoc o List.mem_cons_self
    have hLos : HistRankLocal os := fun y hy => hLoc y (List.mem_cons_of_mem _ hy)
    by_cases hr : occRank o = r
    · simp only [List.filter_cons, decide_eq_true hr, ↓reduceIte, List.filterMap_cons]
      cases o.event? with
      | none => exact ih hLos
      | some ae => simp only [List.countP_cons]; rw [ih hLos]
    · simp only [List.filter_cons, decide_eq_false hr, Bool.false_eq_true, ↓reduceIte, List.filterMap_cons]
      cases hEv : o.event? with
      | none => exact ih hLos
      | some ae =>
        simp only [List.countP_cons]
        have hFalse : decide (ae.1 = who ∧ Option.map Bump.counter ae.2.bump? = some c) = Bool.false := by
          rw [decide_eq_false_iff_not]
          rintro ⟨-, hmap⟩
          cases hB : ae.2.bump? with
          | none => simp [hB] at hmap
          | some b =>
            simp only [hB, Option.map_some, Option.some.injEq] at hmap
            have hbr := (hLo.2.2.2.2.1 ae.1 ae.2 b hEv hB).1
            rw [hmap, hc] at hbr
            exact hr (Option.some.inj hbr.symm)
        rw [hFalse]; simp only [Bool.false_eq_true, ↓reduceIte]; exact ih hLos

/-- Helper: `PendingFence` is `False` whenever `s.pending = []`. -/
private theorem not_pendingFence_of_nil {s : Machine} (hp : s.pending = []) (x : Emission) :
    ¬ PendingFence s x := by
  intro h
  rcases h with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> (rw [hp] at hold; cases hold)

/-- Helper: `InFlight` is `False` whenever `s.history` has no `.initiate` events. -/
private def NoInitiateHist (h : History) : Prop :=
  ∀ o ∈ h, ∀ a tr, o.event? ≠ some (a, .initiate tr)

private theorem not_inFlight_of_noInitiate {h : History} (hni : NoInitiateHist h) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  intro hInf
  rcases hInf with ⟨t, ht, _⟩
  have hZero : (h.filterMap Occurrence.event?).countP (fun x => x.2 = .initiate t) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    obtain ⟨o, ho, hoEv⟩ := List.mem_filterMap.mp hae
    simp only [decide_eq_true_eq]
    intro heq
    have hPair : (ae.1, Event.initiate t) = ae := Prod.ext rfl heq.symm
    exact hni o ho ae.1 t (hoEv.trans (congrArg some hPair.symm))
  simp [Transfer.pending, hZero] at ht

/-- Exact `count?` agreement between a rank-`r` machine and the combined machine. -/
private theorem count?_agree_of_rank {PC : Type} {numRanks : Nat}
    {l : Fin numRanks → Launch PC} {compat : MultiRankCompat numRanks l}
    {r : Fin numRanks} {sAll sR : Machine}
    (hAgree : AgreeOnRank r.val sAll.mem sR.mem)
    (hHistEq : sR.history = sAll.history.filter (fun o => decide (occRank o = r.val)))
    (hLoc : HistRankLocal sAll.history)
    {c : Counter} (hc : counterRank c = some r.val) :
    sAll.count? (multiRankDisjointLaunch numRanks l compat).initialCount c =
    sR.count? (l r).initialCount c := by
  cases c with
  | word p =>
    simp only [counterRank, Option.some.injEq] at hc
    simp only [Machine.count?, hAgree.cell p hc]
  | phase cta id =>
    have hInit : (multiRankDisjointLaunch numRanks l compat).initialCount (.phase cta id) =
        (l r).initialCount (.phase cta id) := by
      simp only [Launch.initialCount, multiRankDisjointLaunch]
      exact (compat.abstractInitial_eq r ⟨.phase cta id, fun _ h => by cases h⟩ hc).symm
    have hVal := counterValue_filter_rank (l r).initialCount r.val (.phase cta id) hc sAll.history hLoc
    have hInitFn : ∀ tr, Counter.value (multiRankDisjointLaunch numRanks l compat).initialCount tr (.phase cta id) =
        Counter.value (l r).initialCount tr (.phase cta id) := by
      intro tr; unfold Counter.value; rw [hInit]
    simp only [Machine.count?, Machine.trace, hHistEq, hInitFn, hVal]
  | rendezvous id => simp [counterRank] at hc
  | delivered a =>
    have hInit : (multiRankDisjointLaunch numRanks l compat).initialCount (.delivered a) =
        (l r).initialCount (.delivered a) := by
      simp only [Launch.initialCount, multiRankDisjointLaunch]
      exact (compat.abstractInitial_eq r ⟨.delivered a, fun _ h => by cases h⟩ hc).symm
    have hVal := counterValue_filter_rank (l r).initialCount r.val (.delivered a) hc sAll.history hLoc
    have hInitFn : ∀ tr, Counter.value (multiRankDisjointLaunch numRanks l compat).initialCount tr (.delivered a) =
        Counter.value (l r).initialCount tr (.delivered a) := by
      intro tr; unfold Counter.value; rw [hInit]
    simp only [Machine.count?, Machine.trace, hHistEq, hInitFn, hVal]

/-- Helper: rank-locality property for one emission `x` on rank `r`. -/
private def EmissionRankLocal (r : Rank) (x : Emission) : Prop :=
  x.actor.rankOf = r ∧
  (∀ tr, x.event ≠ .initiate tr) ∧
  (∀ ak p m, (ak, p, m) ∈ x.event.accesses → addrRank p = r) ∧
  (∀ b, x.event.bump? = some b → counterRank b.counter = some r ∧ b.counter.IsBarrier) ∧
  (∀ c cmp n m, x.event = .wait c cmp n m → counterRank c = some r)

/-- Exact single-emission `Fire` correspondence between `multiRankDisjointLaunch` and `l r`
(forward direction: combined → rank `r`). -/
private theorem fire_project_rank {PC : Type} {numRanks : Nat}
    {l : Fin numRanks → Launch PC} {compat : MultiRankCompat numRanks l}
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    {r : Fin numRanks} {sAll sR : Machine} {x : Emission} {mem' : DistState}
    {pend' : List Outstanding} {v : Option MemCell}
    (hx : EmissionRankLocal r.val x)
    (hAgree : AgreeOnRank r.val sAll.mem sR.mem)
    (hPendAll : sAll.pending = []) (hPendR : sR.pending = [])
    (hHistEq : sR.history = sAll.history.filter (fun o => decide (occRank o = r.val)))
    (hLoc : HistRankLocal sAll.history)
    (hFire : Fire (multiRankDisjointLaunch numRanks l compat) sAll x mem' pend' v) :
    pend' = [] ∧
    (∀ p, addrRank p ≠ r.val → mem'.cell p = sAll.mem.cell p) ∧
    (∀ b, b.rankOf ≠ r.val → mem'.context b = sAll.mem.context b) ∧
    mem'.numRanks = sAll.mem.numRanks ∧
    ∃ memR', Fire (l r) sR x memR' [] v ∧ AgreeOnRank r.val mem' memR' := by
  have hCL := (hLocal r).cells_local
  have hCellsEq : (multiRankDisjointLaunch numRanks l compat).cells = (l r).cells :=
    (compat.cells_eq r).symm
  cases hFire with
  | load a p m =>
    have hp : addrRank p = r.val := hx.2.2.1 .load p m (by simp [Event.accesses])
    refine ⟨hPendAll, fun _ _ => rfl, fun _ _ => rfl, rfl, sR.mem, ?_, hAgree⟩
    rw [hAgree.cell p hp, ← hPendR]; exact Fire.load a p m
  | store a p m val =>
    have hp : addrRank p = r.val := hx.2.2.1 .store p m (by simp [Event.accesses])
    have hP := hCL sAll.mem sR.mem p val (hAgree.cell p hp)
    have hPR := hCL sR.mem sAll.mem p val (hAgree.cell p hp).symm
    refine ⟨hPendAll, fun q hq => ?_, fun b _ => ?_, ?_, (l r).cells.put sR.mem p val, ?_, ?_⟩
    · rw [hCellsEq]; exact hP.2.1 q (fun heq => hq (heq ▸ hp))
    · rw [hCellsEq]; exact hP.2.2.1 b
    · rw [hCellsEq]; exact hP.1
    · rw [← hPendR]; exact Fire.store a p m val
    · refine ⟨by rw [hCellsEq, hP.1, hPR.1, hAgree.numRanks], fun q hq => ?_, fun b hb => ?_⟩
      · rw [hCellsEq]
        by_cases hqp : q = p
        · subst hqp; exact hP.2.2.2
        · rw [hP.2.1 q hqp, hPR.2.1 q hqp]; exact hAgree.cell q hq
      · rw [hCellsEq, hP.2.2.1 b, hPR.2.2.1 b]; exact hAgree.context b hb
  | update a p m f =>
    have hp : addrRank p = r.val := hx.2.2.1 .update p m (by simp [Event.accesses])
    have hCellEq := hAgree.cell p hp
    have hP := hCL sAll.mem sR.mem p (f (sAll.mem.cell p)) hCellEq
    have hPR := hCL sR.mem sAll.mem p (f (sAll.mem.cell p)) hCellEq.symm
    refine ⟨hPendAll, fun q hq => ?_, fun b _ => ?_, ?_, (l r).cells.put sR.mem p (f (sR.mem.cell p)), ?_, ?_⟩
    · rw [hCellsEq]; exact hP.2.1 q (fun heq => hq (heq ▸ hp))
    · rw [hCellsEq]; exact hP.2.2.1 b
    · rw [hCellsEq]; exact hP.1
    · rw [hCellEq, ← hPendR]; exact Fire.update a p m f
    · refine ⟨by rw [hCellsEq, hP.1, ← hCellEq, hPR.1, hAgree.numRanks], fun q hq => ?_, fun b hb => ?_⟩
      · rw [hCellsEq, ← hCellEq]
        by_cases hqp : q = p
        · subst hqp; exact hP.2.2.2
        · rw [hP.2.1 q hqp, hPR.2.1 q hqp]; exact hAgree.cell q hq
      · rw [hCellsEq, ← hCellEq, hP.2.2.1 b, hPR.2.2.1 b]; exact hAgree.context b hb
  | fence a m =>
    exact ⟨hPendAll, fun _ _ => rfl, fun _ _ => rfl, rfl, sR.mem, by rw [← hPendR]; exact Fire.fence a m, hAgree⟩
  | wait a c cmp n m old hRead hEnab =>
    have hc : counterRank c = some r.val := hx.2.2.2.2 c cmp n m rfl
    have hCount := count?_agree_of_rank (l := l) (compat := compat) hAgree hHistEq hLoc hc
    rw [hCount] at hRead
    exact ⟨hPendAll, fun _ _ => rfl, fun _ _ => rfl, rfl, sR.mem,
      by rw [← hPendR]; exact Fire.wait a c cmp n m old hRead hEnab, hAgree⟩
  | bump a b old hRead =>
    have hc : counterRank b.counter = some r.val := (hx.2.2.2.1 b rfl).1
    have hCount := count?_agree_of_rank (l := l) (compat := compat) hAgree hHistEq hLoc hc
    have hReadR : b.op = .add → sR.count? (l r).initialCount b.counter = some old := fun hop => by
      rw [← hCount]; exact hRead hop
    rcases b with ⟨bc, bop, bamt, bmode⟩
    cases bc with
    | word p =>
      simp only [counterRank, Option.some.injEq] at hc
      have hP := hCL sAll.mem sR.mem p (.of .nat (bop.apply old bamt)) (hAgree.cell p hc)
      have hPR := hCL sR.mem sAll.mem p (.of .nat (bop.apply old bamt)) (hAgree.cell p hc).symm
      refine ⟨hPendAll, fun q hq => ?_, fun ag _ => ?_, ?_,
        (l r).cells.put sR.mem p (.of .nat (bop.apply old bamt)), ?_, ?_⟩
      · change ((multiRankDisjointLaunch numRanks l compat).cells.put sAll.mem p _).cell q = _
        rw [hCellsEq]; exact hP.2.1 q (fun heq => hq (heq ▸ hc))
      · change ((multiRankDisjointLaunch numRanks l compat).cells.put sAll.mem p _).context ag = _
        rw [hCellsEq]; exact hP.2.2.1 ag
      · change ((multiRankDisjointLaunch numRanks l compat).cells.put sAll.mem p _).numRanks = _
        rw [hCellsEq]; exact hP.1
      · rw [← hPendR]; exact Fire.bump (l := l r) (s := sR) a ⟨.word p, bop, bamt, bmode⟩ old hReadR
      · refine ⟨by change ((multiRankDisjointLaunch numRanks l compat).cells.put sAll.mem p _).numRanks = _; rw [hCellsEq, hP.1, hPR.1, hAgree.numRanks], fun q hq => ?_, fun ag hag => ?_⟩
        · change ((multiRankDisjointLaunch numRanks l compat).cells.put sAll.mem p _).cell q = _
          rw [hCellsEq]
          by_cases hqp : q = p
          · subst hqp; exact hP.2.2.2
          · rw [hP.2.1 q hqp, hPR.2.1 q hqp]; exact hAgree.cell q hq
        · change ((multiRankDisjointLaunch numRanks l compat).cells.put sAll.mem p _).context ag = _
          rw [hCellsEq, hP.2.2.1 ag, hPR.2.2.1 ag]; exact hAgree.context ag hag
    | phase cta id =>
      refine ⟨hPendAll, fun _ _ => rfl, fun _ _ => rfl, rfl, sR.mem, ?_, hAgree⟩
      rw [← hPendR]; exact Fire.bump (l := l r) (s := sR) a ⟨.phase cta id, bop, bamt, bmode⟩ old hReadR
    | rendezvous id =>
      refine ⟨hPendAll, fun _ _ => rfl, fun _ _ => rfl, rfl, sR.mem, ?_, hAgree⟩
      rw [← hPendR]; exact Fire.bump (l := l r) (s := sR) a ⟨.rendezvous id, bop, bamt, bmode⟩ old hReadR
    | delivered ag =>
      refine ⟨hPendAll, fun _ _ => rfl, fun _ _ => rfl, rfl, sR.mem, ?_, hAgree⟩
      rw [← hPendR]; exact Fire.bump (l := l r) (s := sR) a ⟨.delivered ag, bop, bamt, bmode⟩ old hReadR
  | discardAdd a p n m old hRead =>
    have hc : counterRank (.word p) = some r.val := (hx.2.2.2.1 ⟨.word p, .add, n, m⟩ rfl).1
    have hp : addrRank p = r.val := Option.some.inj hc
    have hCount := count?_agree_of_rank (l := l) (compat := compat) hAgree hHistEq hLoc hc
    rw [hCount] at hRead
    have hP := hCL sAll.mem sR.mem p (.of .nat (old + n)) (hAgree.cell p hp)
    have hPR := hCL sR.mem sAll.mem p (.of .nat (old + n)) (hAgree.cell p hp).symm
    refine ⟨hPendAll, fun q hq => ?_, fun b _ => ?_, ?_, (l r).cells.put sR.mem p (.of .nat (old + n)), ?_, ?_⟩
    · rw [hCellsEq]; exact hP.2.1 q (fun heq => hq (heq ▸ hp))
    · rw [hCellsEq]; exact hP.2.2.1 b
    · rw [hCellsEq]; exact hP.1
    · rw [← hPendR]; exact Fire.discardAdd a p n m old hRead
    · refine ⟨by rw [hCellsEq, hP.1, hPR.1, hAgree.numRanks], fun q hq => ?_, fun b hb => ?_⟩
      · rw [hCellsEq]
        by_cases hqp : q = p
        · subst hqp; exact hP.2.2.2
        · rw [hP.2.1 q hqp, hPR.2.1 q hqp]; exact hAgree.cell q hq
      · rw [hCellsEq, hP.2.2.1 b, hPR.2.2.1 b]; exact hAgree.context b hb
  | initiate a tr => exact False.elim (hx.2.1 tr rfl)

/-- Reverse single-emission `Fire` correspondence (rank `r` → combined). -/
private theorem fire_lift_rank {PC : Type} {numRanks : Nat}
    {l : Fin numRanks → Launch PC} {compat : MultiRankCompat numRanks l}
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    {r : Fin numRanks} {sAll sR : Machine} {x : Emission} {memR' : DistState}
    {pendR' : List Outstanding} {v : Option MemCell}
    (hx : EmissionRankLocal r.val x)
    (hAgree : AgreeOnRank r.val sAll.mem sR.mem)
    (hPendAll : sAll.pending = []) (hPendR : sR.pending = [])
    (hHistEq : sR.history = sAll.history.filter (fun o => decide (occRank o = r.val)))
    (hLoc : HistRankLocal sAll.history)
    (hFire : Fire (l r) sR x memR' pendR' v) :
    pendR' = [] ∧
    ∃ mem', Fire (multiRankDisjointLaunch numRanks l compat) sAll x mem' [] v ∧
      AgreeOnRank r.val mem' memR' ∧
      (∀ p, addrRank p ≠ r.val → mem'.cell p = sAll.mem.cell p) ∧
      (∀ b, b.rankOf ≠ r.val → mem'.context b = sAll.mem.context b) ∧
      mem'.numRanks = sAll.mem.numRanks := by
  have hCL := (hLocal r).cells_local
  have hCellsEq : (multiRankDisjointLaunch numRanks l compat).cells = (l r).cells :=
    (compat.cells_eq r).symm
  cases hFire with
  | load a p m =>
    have hp : addrRank p = r.val := hx.2.2.1 .load p m (by simp [Event.accesses])
    refine ⟨hPendR, sAll.mem, ?_, hAgree, fun _ _ => rfl, fun _ _ => rfl, rfl⟩
    rw [← hAgree.cell p hp, ← hPendAll]; exact Fire.load a p m
  | store a p m val =>
    have hp : addrRank p = r.val := hx.2.2.1 .store p m (by simp [Event.accesses])
    have hP := hCL sAll.mem sR.mem p val (hAgree.cell p hp)
    have hPR := hCL sR.mem sAll.mem p val (hAgree.cell p hp).symm
    refine ⟨hPendR, (l r).cells.put sAll.mem p val, ?_, ?_, fun q hq => hP.2.1 q (fun heq => hq (heq ▸ hp)),
      fun b _ => hP.2.2.1 b, hP.1⟩
    · rw [← hCellsEq, ← hPendAll]; exact Fire.store a p m val
    · refine ⟨by rw [hP.1, hPR.1, hAgree.numRanks], fun q hq => ?_, fun b hb => ?_⟩
      · by_cases hqp : q = p
        · subst hqp; exact hP.2.2.2
        · rw [hP.2.1 q hqp, hPR.2.1 q hqp]; exact hAgree.cell q hq
      · rw [hP.2.2.1 b, hPR.2.2.1 b]; exact hAgree.context b hb
  | update a p m f =>
    have hp : addrRank p = r.val := hx.2.2.1 .update p m (by simp [Event.accesses])
    have hCellEq := hAgree.cell p hp
    have hP := hCL sAll.mem sR.mem p (f (sAll.mem.cell p)) hCellEq
    have hPR := hCL sR.mem sAll.mem p (f (sAll.mem.cell p)) hCellEq.symm
    refine ⟨hPendR, (l r).cells.put sAll.mem p (f (sAll.mem.cell p)), ?_, ?_,
      fun q hq => hP.2.1 q (fun heq => hq (heq ▸ hp)), fun b _ => hP.2.2.1 b, hP.1⟩
    · rw [← hCellsEq, ← hCellEq, ← hPendAll]; exact Fire.update a p m f
    · refine ⟨by rw [hP.1, ← hCellEq, hPR.1, hAgree.numRanks], fun q hq => ?_, fun b hb => ?_⟩
      · rw [← hCellEq]
        by_cases hqp : q = p
        · subst hqp; exact hP.2.2.2
        · rw [hP.2.1 q hqp, hPR.2.1 q hqp]; exact hAgree.cell q hq
      · rw [← hCellEq, hP.2.2.1 b, hPR.2.2.1 b]; exact hAgree.context b hb
  | fence a m =>
    exact ⟨hPendR, sAll.mem, by rw [← hPendAll]; exact Fire.fence a m, hAgree,
      fun _ _ => rfl, fun _ _ => rfl, rfl⟩
  | wait a c cmp n m old hRead hEnab =>
    have hc : counterRank c = some r.val := hx.2.2.2.2 c cmp n m rfl
    have hCount := count?_agree_of_rank (l := l) (compat := compat) hAgree hHistEq hLoc hc
    rw [← hCount] at hRead
    exact ⟨hPendR, sAll.mem, by rw [← hPendAll]; exact Fire.wait a c cmp n m old hRead hEnab,
      hAgree, fun _ _ => rfl, fun _ _ => rfl, rfl⟩
  | bump a b old hRead =>
    have hc : counterRank b.counter = some r.val := (hx.2.2.2.1 b rfl).1
    have hCount := count?_agree_of_rank (l := l) (compat := compat) hAgree hHistEq hLoc hc
    have hReadAll : b.op = .add → sAll.count? (multiRankDisjointLaunch numRanks l compat).initialCount b.counter = some old :=
      fun hop => by rw [hCount]; exact hRead hop
    rcases b with ⟨bc, bop, bamt, bmode⟩
    cases bc with
    | word p =>
      simp only [counterRank, Option.some.injEq] at hc
      have hP := hCL sAll.mem sR.mem p (.of .nat (bop.apply old bamt)) (hAgree.cell p hc)
      have hPR := hCL sR.mem sAll.mem p (.of .nat (bop.apply old bamt)) (hAgree.cell p hc).symm
      refine ⟨hPendR, (l r).cells.put sAll.mem p (.of .nat (bop.apply old bamt)), ?_, ?_,
        fun q hq => hP.2.1 q (fun heq => hq (heq ▸ hc)), fun ag _ => hP.2.2.1 ag, hP.1⟩
      · rw [← hCellsEq, ← hPendAll]
        exact Fire.bump (l := multiRankDisjointLaunch numRanks l compat) (s := sAll)
          a ⟨.word p, bop, bamt, bmode⟩ old hReadAll
      · refine ⟨by change _ = ((l r).cells.put sR.mem p _).numRanks; rw [hP.1, hPR.1, hAgree.numRanks], fun q hq => ?_, fun ag hag => ?_⟩
        · change _ = ((l r).cells.put sR.mem p _).cell q
          by_cases hqp : q = p
          · subst hqp; exact hP.2.2.2
          · rw [hP.2.1 q hqp, hPR.2.1 q hqp]; exact hAgree.cell q hq
        · change _ = ((l r).cells.put sR.mem p _).context ag
          rw [hP.2.2.1 ag, hPR.2.2.1 ag]; exact hAgree.context ag hag
    | phase cta id =>
      refine ⟨hPendR, sAll.mem, ?_, hAgree, fun _ _ => rfl, fun _ _ => rfl, rfl⟩
      rw [← hPendAll]
      exact Fire.bump (l := multiRankDisjointLaunch numRanks l compat) (s := sAll)
        a ⟨.phase cta id, bop, bamt, bmode⟩ old hReadAll
    | rendezvous id =>
      refine ⟨hPendR, sAll.mem, ?_, hAgree, fun _ _ => rfl, fun _ _ => rfl, rfl⟩
      rw [← hPendAll]
      exact Fire.bump (l := multiRankDisjointLaunch numRanks l compat) (s := sAll)
        a ⟨.rendezvous id, bop, bamt, bmode⟩ old hReadAll
    | delivered ag =>
      refine ⟨hPendR, sAll.mem, ?_, hAgree, fun _ _ => rfl, fun _ _ => rfl, rfl⟩
      rw [← hPendAll]
      exact Fire.bump (l := multiRankDisjointLaunch numRanks l compat) (s := sAll)
        a ⟨.delivered ag, bop, bamt, bmode⟩ old hReadAll
  | discardAdd a p n m old hRead =>
    have hc : counterRank (.word p) = some r.val := (hx.2.2.2.1 ⟨.word p, .add, n, m⟩ rfl).1
    have hp : addrRank p = r.val := Option.some.inj hc
    have hCount := count?_agree_of_rank (l := l) (compat := compat) hAgree hHistEq hLoc hc
    rw [← hCount] at hRead
    have hP := hCL sAll.mem sR.mem p (.of .nat (old + n)) (hAgree.cell p hp)
    have hPR := hCL sR.mem sAll.mem p (.of .nat (old + n)) (hAgree.cell p hp).symm
    refine ⟨hPendR, (l r).cells.put sAll.mem p (.of .nat (old + n)), ?_, ?_,
      fun q hq => hP.2.1 q (fun heq => hq (heq ▸ hp)), fun b _ => hP.2.2.1 b, hP.1⟩
    · rw [← hCellsEq, ← hPendAll]; exact Fire.discardAdd a p n m old hRead
    · refine ⟨by rw [hP.1, hPR.1, hAgree.numRanks], fun q hq => ?_, fun b hb => ?_⟩
      · by_cases hqp : q = p
        · subst hqp; exact hP.2.2.2
        · rw [hP.2.1 q hqp, hPR.2.1 q hqp]; exact hAgree.cell q hq
      · rw [hP.2.2.1 b, hPR.2.2.1 b]; exact hAgree.context b hb
  | initiate a tr => exact False.elim (hx.2.1 tr rfl)

/-- Helper: appending one issued rank-`r` occurrence preserves `HistRankLocal`, `NoInitiateHist`,
and the rank-`r` filtered history equation. -/
private theorem histRankLocal_append_issued {h : History} (hLoc : HistRankLocal h)
    {a : Agent} {x : Emission} {r : Rank} (ha : a.rankOf = r) (hx : EmissionRankLocal r x) :
    HistRankLocal (h ++ [.issued a x]) := by
  intro o ho
  rcases List.mem_append.mp ho with h1 | h2
  · exact hLoc o h1
  · simp only [List.mem_singleton] at h2; subst h2
    have hOcc : occRank (.issued a x) = r := hx.1
    refine ⟨(fun _ _ _ h => by cases h),
      (fun a' e' he => by simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he; rcases he with ⟨rfl, rfl⟩; rfl),
      (fun a' hp => by simp [Occurrence.program?] at hp; subst hp; rw [hOcc, ha]),
      (fun p k m hacc => by
        simp only [Occurrence.access] at hacc
        rw [hOcc]; exact hx.2.2.1 k p m hacc),
      (fun a' e' b he hb => by
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
        rcases he with ⟨rfl, rfl⟩
        rw [hOcc]; exact hx.2.2.2.1 b hb),
      (fun a' c cmp n m he => by
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
        rcases he with ⟨rfl, hEvW⟩
        rw [hOcc]; exact hx.2.2.2.2 c cmp n m hEvW)⟩

/-- `FireGroup` projection from combined launch to rank `r`. -/
private theorem fireGroup_project_rank {PC : Type} {numRanks : Nat}
    {l : Fin numRanks → Launch PC} {compat : MultiRankCompat numRanks l}
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    {r : Fin numRanks} {a : Agent} (ha : a.rankOf = r.val)
    {es : List Emission} (hes : ∀ x ∈ es, EmissionRankLocal r.val x)
    {sAll sR finalAll : Machine} {vals : List (Option MemCell)}
    (hAgree : AgreeOnRank r.val sAll.mem sR.mem)
    (hPendAll : sAll.pending = []) (hPendR : sR.pending = [])
    (hHistEq : sR.history = sAll.history.filter (fun o => decide (occRank o = r.val)))
    (hLoc : HistRankLocal sAll.history) (hNoInit : NoInitiateHist sAll.history)
    (hFG : FireGroup (multiRankDisjointLaunch numRanks l compat) a sAll es finalAll vals) :
    finalAll.pending = [] ∧
    HistRankLocal finalAll.history ∧
    NoInitiateHist finalAll.history ∧
    (∀ r', r' ≠ r.val →
      finalAll.history.filter (fun o => decide (occRank o = r')) =
      sAll.history.filter (fun o => decide (occRank o = r'))) ∧
    (∀ p, addrRank p ≠ r.val → finalAll.mem.cell p = sAll.mem.cell p) ∧
    (∀ b, b.rankOf ≠ r.val → finalAll.mem.context b = sAll.mem.context b) ∧
    finalAll.mem.numRanks = sAll.mem.numRanks ∧
    ∃ finalR, FireGroup (l r) a sR es finalR vals ∧
      AgreeOnRank r.val finalAll.mem finalR.mem ∧
      finalR.pending = [] ∧
      finalR.history = finalAll.history.filter (fun o => decide (occRank o = r.val)) := by
  induction hFG generalizing sR with
  | nil s =>
    exact ⟨hPendAll, hLoc, hNoInit, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, rfl,
      sR, .nil sR, hAgree, hPendR, hHistEq⟩
  | @cons s x mem pend v xs final vs hAcc hAvail hOrd hFire hRest ih =>
    have hx := hes x List.mem_cons_self
    have hxs : ∀ y ∈ xs, EmissionRankLocal r.val y := fun y hy => hes y (List.mem_cons_of_mem _ hy)
    obtain ⟨hPend', hCellOther, hCtxOther, hNR', memR', hFireR, hAgree'⟩ :=
      fire_project_rank hLocal hx hAgree hPendAll hPendR hHistEq hLoc hFire
    have hLoc' : HistRankLocal (s.history ++ [.issued a x]) :=
      histRankLocal_append_issued hLoc ha hx
    have hNoInit' : NoInitiateHist (s.history ++ [.issued a x]) := by
      intro o ho ag tr heq
      rcases List.mem_append.mp ho with h1 | h2
      · exact hNoInit o h1 ag tr heq
      · simp only [List.mem_singleton] at h2; subst h2
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heq
        exact hx.2.1 tr heq.2
    have hNoInitR : NoInitiateHist sR.history := by
      intro o ho ag tr heq
      rw [hHistEq] at ho
      exact hNoInit o (List.mem_filter.mp ho).1 ag tr heq
    have hHistEq' : sR.history ++ [Occurrence.issued a x] =
        (s.history ++ [Occurrence.issued a x]).filter (fun o => decide (occRank o = r.val)) := by
      have hOccR : occRank (Occurrence.issued a x) = r.val := hx.1
      rw [List.filter_append, List.filter_cons, decide_eq_true hOccR, if_pos rfl, List.filter_nil, hHistEq]
    have hOther1 : ∀ r', r' ≠ r.val →
        (s.history ++ [Occurrence.issued a x]).filter (fun o => decide (occRank o = r')) =
        s.history.filter (fun o => decide (occRank o = r')) := by
      intro r' hr'
      have hne : occRank (Occurrence.issued a x) ≠ r' := by
        change x.actor.rankOf ≠ r'; rw [hx.1]; exact hr'.symm
      rw [List.filter_append, List.filter_cons, decide_eq_false hne]; simp
    have hAccR : x.event.AccessibleBy (l r).symm x.actor := by
      rw [compat.symm_eq r]; exact hAcc
    have hAvailR : ∀ k p m, (k, p, m) ∈ x.event.accesses → ¬ InFlight sR.trace p :=
      fun _ p _ _ => not_inFlight_of_noInitiate hNoInitR p
    have hOrdR : ¬ PendingFence sR x := not_pendingFence_of_nil hPendR x
    obtain ⟨hPendF, hLocF, hNoInitF, hOtherF, hCellF, hCtxF, hNRF, finalR, hRestR, hAgreeF, hPendRF, hHistF⟩ :=
      ih (sR := ⟨memR', sR.history ++ [Occurrence.issued a x], []⟩)
        hxs hAgree' hPend' rfl hHistEq' hLoc' hNoInit'
    refine ⟨hPendF, hLocF, hNoInitF,
      fun r' hr' => (hOtherF r' hr').trans (hOther1 r' hr'),
      fun p hp => (hCellF p hp).trans (hCellOther p hp),
      fun b hb => (hCtxF b hb).trans (hCtxOther b hb),
      hNRF.trans hNR',
      finalR, FireGroup.cons hAccR hAvailR hOrdR (by simpa [hPendR] using hFireR) hRestR,
      hAgreeF, hPendRF, hHistF⟩

/-- `FireGroup` lifting from rank `r` to combined launch. -/
private theorem fireGroup_lift_rank {PC : Type} {numRanks : Nat}
    {l : Fin numRanks → Launch PC} {compat : MultiRankCompat numRanks l}
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    {r : Fin numRanks} {a : Agent} (ha : a.rankOf = r.val)
    {es : List Emission} (hes : ∀ x ∈ es, EmissionRankLocal r.val x)
    {sAll sR finalR : Machine} {vals : List (Option MemCell)}
    (hAgree : AgreeOnRank r.val sAll.mem sR.mem)
    (hPendAll : sAll.pending = []) (hPendR : sR.pending = [])
    (hHistEq : sR.history = sAll.history.filter (fun o => decide (occRank o = r.val)))
    (hLoc : HistRankLocal sAll.history) (hNoInit : NoInitiateHist sAll.history)
    (hFG : FireGroup (l r) a sR es finalR vals) :
    ∃ finalAll, FireGroup (multiRankDisjointLaunch numRanks l compat) a sAll es finalAll vals ∧
      AgreeOnRank r.val finalAll.mem finalR.mem ∧
      finalAll.pending = [] ∧ finalR.pending = [] ∧
      HistRankLocal finalAll.history ∧ NoInitiateHist finalAll.history ∧
      finalR.history = finalAll.history.filter (fun o => decide (occRank o = r.val)) ∧
      (∀ r', r' ≠ r.val →
        finalAll.history.filter (fun o => decide (occRank o = r')) =
        sAll.history.filter (fun o => decide (occRank o = r'))) ∧
      (∀ p, addrRank p ≠ r.val → finalAll.mem.cell p = sAll.mem.cell p) ∧
      (∀ b, b.rankOf ≠ r.val → finalAll.mem.context b = sAll.mem.context b) ∧
      finalAll.mem.numRanks = sAll.mem.numRanks := by
  induction hFG generalizing sAll with
  | nil s =>
    exact ⟨sAll, .nil sAll, hAgree, hPendAll, hPendR, hLoc, hNoInit, hHistEq,
      fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, rfl⟩
  | @cons s x memR' pendR' v xs finalR vs hAcc hAvail hOrd hFire hRest ih =>
    have hx := hes x List.mem_cons_self
    have hxs : ∀ y ∈ xs, EmissionRankLocal r.val y := fun y hy => hes y (List.mem_cons_of_mem _ hy)
    obtain ⟨hPendR', mem', hFireAll, hAgree', hCellOther, hCtxOther, hNR'⟩ :=
      fire_lift_rank hLocal hx hAgree hPendAll hPendR hHistEq hLoc hFire
    have hLoc' : HistRankLocal (sAll.history ++ [.issued a x]) :=
      histRankLocal_append_issued hLoc ha hx
    have hNoInit' : NoInitiateHist (sAll.history ++ [.issued a x]) := by
      intro o ho ag tr heq
      rcases List.mem_append.mp ho with h1 | h2
      · exact hNoInit o h1 ag tr heq
      · simp only [List.mem_singleton] at h2; subst h2
        simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at heq
        exact hx.2.1 tr heq.2
    have hHistEq' : s.history ++ [Occurrence.issued a x] =
        (sAll.history ++ [Occurrence.issued a x]).filter (fun o => decide (occRank o = r.val)) := by
      have hOccR : occRank (Occurrence.issued a x) = r.val := hx.1
      rw [List.filter_append, List.filter_cons, decide_eq_true hOccR, if_pos rfl, List.filter_nil, hHistEq]
    have hOther1 : ∀ r', r' ≠ r.val →
        (sAll.history ++ [Occurrence.issued a x]).filter (fun o => decide (occRank o = r')) =
        sAll.history.filter (fun o => decide (occRank o = r')) := by
      intro r' hr'
      have hne : occRank (Occurrence.issued a x) ≠ r' := by
        change x.actor.rankOf ≠ r'; rw [hx.1]; exact hr'.symm
      rw [List.filter_append, List.filter_cons, decide_eq_false hne]; simp
    have hAccAll : x.event.AccessibleBy (multiRankDisjointLaunch numRanks l compat).symm x.actor := by
      change x.event.AccessibleBy compat.symm x.actor
      rw [← compat.symm_eq r]; exact hAcc
    have hAvailAll : ∀ k p m, (k, p, m) ∈ x.event.accesses → ¬ InFlight sAll.trace p :=
      fun _ p _ _ => not_inFlight_of_noInitiate hNoInit p
    have hOrdAll : ¬ PendingFence sAll x := not_pendingFence_of_nil hPendAll x
    obtain ⟨finalAll, hRestAll, hAgreeF, hPendAF, hPendRF, hLocF, hNoInitF, hHistF, hOtherF, hCellF, hCtxF, hNRF⟩ :=
      ih (sAll := ⟨mem', sAll.history ++ [Occurrence.issued a x], []⟩)
        hxs hAgree' rfl hPendR' hHistEq' hLoc' hNoInit'
    refine ⟨finalAll, FireGroup.cons hAccAll hAvailAll hOrdAll hFireAll hRestAll,
      hAgreeF, hPendAF, hPendRF, hLocF, hNoInitF, hHistF,
      fun r' hr' => (hOtherF r' hr').trans (hOther1 r' hr'),
      fun p hp => (hCellF p hp).trans (hCellOther p hp),
      fun b hb => (hCtxF b hb).trans (hCtxOther b hb),
      hNRF.trans hNR'⟩

/-- Configuration invariant maintained on every reachable state of `multiRankDisjointLaunch`:
1. `pending = []`, `HistRankLocal`, `NoInitiateHist`;
2. Every active/waiting cursor belongs to an agent with `a.rankOf < numRanks`, and every waiting
   group consists of rank-local emissions;
3. Every non-rank-`< numRanks` address and context is untouched from `σ₀`, and `numRanks` is preserved;
4. For EVERY rank `r : Fin numRanks`, there is a projected run `Run (l r) ((l r).initial σ₀) sched_r f_r`
   matching `f` on rank `r`! -/
private def MultiRankStateInv {PC : Type} (numRanks : Nat) (l : Fin numRanks → Launch PC)
    (σ₀ : DistState) (f : Config PC) : Prop :=
  f.pending = [] ∧
  HistRankLocal f.history ∧
  NoInitiateHist f.history ∧
  f.mem.numRanks = σ₀.numRanks ∧
  (∀ p, numRanks ≤ addrRank p → f.mem.cell p = σ₀.cell p) ∧
  (∀ a, numRanks ≤ a.rankOf → f.pc a = none ∧ f.mem.context a = σ₀.context a) ∧
  (∀ a h t k, f.pc a = some (.waiting h t k) →
    a.rankOf < numRanks ∧ ∀ x ∈ h :: t, EmissionRankLocal a.rankOf x) ∧
  (∀ r : Fin numRanks, ∃ sched_r f_r,
    Run (l r) ((l r).initial σ₀) sched_r f_r ∧
    AgreeOnRank r.val f.mem f_r.mem ∧
    (∀ a, a.rankOf = r.val → f.pc a = f_r.pc a) ∧
    (∀ a, a.rankOf ≠ r.val → f_r.pc a = none) ∧
    f_r.pending = [] ∧
    f_r.history = f.history.filter (fun o => decide (occRank o = r.val)))

/-- UNSIGNED. **Exact Per-Rank Projection Theorem (`multiRankDisjoint_project`):**
every reachable configuration `f` of `multiRankDisjointLaunch numRanks l compat` projects cleanly
to a valid run of each rank `r`'s launch `l r` from the same initial state `σ₀`, agreeing on all
rank-`r` memory cells, local contexts, agent cursors, and rank-`r` history occurrences. -/
private theorem multiRankDisjoint_inv {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    (σ₀ : DistState) {sched : Schedule} {f : Config PC}
    (hRun : Run (multiRankDisjointLaunch numRanks l compat)
      ((multiRankDisjointLaunch numRanks l compat).initial σ₀) sched f) :
    MultiRankStateInv numRanks l σ₀ f := by
  let Lall := multiRankDisjointLaunch numRanks l compat
  refine Run.induction_snoc (MultiRankStateInv numRanks l σ₀) ?_ ?_ hRun
  · refine ⟨rfl, (fun _ h => by cases h), (fun _ h => by cases h), rfl, (fun _ _ => rfl), ?_, ?_, ?_⟩
    · intro a ha
      have hlt : ¬ a.rankOf < numRanks := Nat.not_lt.mpr ha
      exact ⟨by simp [Launch.initial, multiRankDisjointLaunch, dif_neg hlt], rfl⟩
    · intro a h t k hpc
      simp only [Launch.initial, multiRankDisjointLaunch] at hpc
      split_ifs at hpc with hlt
      · cases hst : (l ⟨a.rankOf, hlt⟩).start a <;> simp [hst] at hpc
      · simp at hpc
    · intro r
      refine ⟨[], (l r).initial σ₀, .nil _, AgreeOnRank.refl r.val σ₀, ?_, ?_, rfl, rfl⟩
      · intro a ha
        have hFin : (⟨a.rankOf, ha.symm ▸ r.isLt⟩ : Fin numRanks) = r := Fin.ext ha
        simp only [Launch.initial, multiRankDisjointLaunch, dif_pos (ha.symm ▸ r.isLt), hFin]
      · intro a hne
        simp only [Launch.initial]
        cases hst : (l r).start a with
        | none => rfl
        | some pc => exact absurd ((hLocal r).start_rank a (by simp [hst])) hne
  · intro _ st0 st1 _ _ ⟨hPend0, hLoc0, hNoInit0, hNR0, hOutCell0, hOutPC0, hWait0, hProj0⟩ mv
    cases mv with
    | @segment a pc seg mem atPC hcode hown hacc hsucc =>
      have haLt : a.rankOf < numRanks := by
        by_contra hge
        have := (hOutPC0 a (Nat.not_lt.mp hge)).1
        rw [this] at atPC; cases atPC
      let r0 : Fin numRanks := ⟨a.rankOf, haLt⟩
      have hProgEq : (Lall.program a) = (l r0).program a := by
        simp [Lall, multiRankDisjointLaunch, dif_pos haLt, r0]
      rw [hProgEq] at hcode
      obtain ⟨sched0, f0, run0, hAgree0, hPC0, hOtherPC0, hPendR0, hHistR0⟩ := hProj0 r0
      have hSegLoc := (hLocal r0).seg_run_local a pc st0.mem f0.mem mem rfl hAgree0 (hcode ▸ hsucc)
      obtain ⟨hCellOther, hCtxOther, hNR1, mR, hRunR, hAgree1⟩ := hSegLoc
      have hNextEq : ((l r0).program a).next pc st0.mem = ((l r0).program a).next pc f0.mem :=
        (hLocal r0).next_agree a pc st0.mem f0.mem rfl hAgree0
      have hReadsEq : seg.reads st0.mem = seg.reads f0.mem := by
        rw [hcode]; exact (hLocal r0).seg_reads_agree a pc st0.mem f0.mem rfl hAgree0
      have hWritesEq : seg.writes st0.mem = seg.writes f0.mem := by
        rw [hcode]; exact (hLocal r0).seg_writes_agree a pc st0.mem f0.mem rfl hAgree0
      have hLoc1 : HistRankLocal (st0.history ++ [.segment a (seg.reads st0.mem) (seg.writes st0.mem)]) := by
        intro o ho
        rcases List.mem_append.mp ho with h1 | h2
        · exact hLoc0 o h1
        · simp only [List.mem_singleton] at h2; subst h2
          refine ⟨(fun _ _ _ h => by cases h),
            (fun _ _ he => by cases he),
            (fun a' hp => by simp [Occurrence.program?] at hp; subst hp; rfl),
            (fun p k m hacc' => by
              cases k <;> cases m <;> simp only [Occurrence.access] at hacc'
              · rw [hcode] at hacc'; exact (hLocal r0).seg_reads_rank a pc st0.mem p rfl hacc'
              · rw [hcode] at hacc'; exact (hLocal r0).seg_writes_rank a pc st0.mem p rfl hacc'),
            (fun _ _ _ he => by cases he),
            (fun _ _ _ _ _ he => by cases he)⟩
      have hNoInit1 : NoInitiateHist (st0.history ++ [.segment a (seg.reads st0.mem) (seg.writes st0.mem)]) := by
        intro o ho ag tr heq
        rcases List.mem_append.mp ho with h1 | h2
        · exact hNoInit0 o h1 ag tr heq
        · simp only [List.mem_singleton] at h2; subst h2; cases heq
      refine ⟨hPend0, hLoc1, hNoInit1, hNR1.trans hNR0, ?_, ?_, ?_, ?_⟩
      · intro p hp
        have hne : addrRank p ≠ r0.val := fun heq => by
          change addrRank p = a.rankOf at heq; rw [← heq] at haLt; exact absurd haLt (Nat.not_lt.mpr hp)
        exact (hCellOther p hne).trans (hOutCell0 p hp)
      · intro b hb
        have hne : b.rankOf ≠ r0.val := fun heq => by
          change b.rankOf = a.rankOf at heq; rw [← heq] at haLt; exact absurd haLt (Nat.not_lt.mpr hb)
        have hba : b ≠ a := fun heq => hne (heq ▸ rfl)
        exact ⟨by dsimp only; rw [Function.update_of_ne hba]; exact (hOutPC0 b hb).1,
          (hCtxOther b hne).trans (hOutPC0 b hb).2⟩
      · intro b h t k hpc
        dsimp only at hpc
        by_cases hba : b = a
        · subst hba
          rw [Function.update_self] at hpc
          change (((Lall.program b).next pc st0.mem).cursor) = some (.waiting h t k) at hpc
          rw [hProgEq] at hpc
          cases hnx : ((l r0).program b).next pc st0.mem with
          | finish => simp [hnx, Next.cursor] at hpc
          | emitGroup h' t' k' =>
            simp only [hnx, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hpc
            rcases hpc with ⟨rfl, rfl, rfl⟩
            exact ⟨haLt, (hLocal r0).emit_rank b pc st0.mem h' t' k' rfl hnx⟩
        · rw [Function.update_of_ne hba] at hpc
          exact hWait0 b h t k hpc
      · intro r
        by_cases hrr : r = r0
        · subst hrr
          have hAtR : f0.pc a = some (.ready pc) := (hPC0 a rfl).symm.trans atPC
          have hNoInitR : NoInitiateHist f0.history := by
            intro o ho ag tr heq
            rw [hHistR0] at ho
            exact hNoInit0 o (List.mem_filter.mp ho).1 ag tr heq
          have hAccR : ∀ p, p ∈ seg.reads f0.mem ∪ seg.writes f0.mem →
              AccessibleAt (l r0).symm a p ∧ ¬ InFlight f0.trace p := by
            intro p hp
            rw [← hReadsEq, ← hWritesEq] at hp
            exact ⟨by rw [compat.symm_eq r0]; exact (hacc p hp).1, not_inFlight_of_noInitiate hNoInitR p⟩
          let f0' : Config PC :=
            { f0 with
              mem := mR
              history := f0.history ++ [.segment a (seg.reads f0.mem) (seg.writes f0.mem)]
              pc := Function.update f0.pc a ((((l r0).program a).next pc f0.mem).cursor) }
          have hStepR : step (l r0) f0 (.agent a) f0' :=
            step.segment hAtR hcode hown hAccR (hcode ▸ hRunR)
          refine ⟨sched0 ++ [.agent a], f0', Run.trans run0 (Run.cons hStepR (.nil _)),
            hAgree1, ?_, ?_, hPendR0, ?_⟩
          · intro b hb
            dsimp only [f0']
            by_cases hba : b = a
            · subst hba
              rw [Function.update_self, Function.update_self]
              change (((Lall.program b).next pc st0.mem).cursor) = _
              rw [hProgEq, hNextEq]
            · rw [Function.update_of_ne hba, Function.update_of_ne hba]; exact hPC0 b hb
          · intro b hb
            dsimp only [f0']
            have hba : b ≠ a := fun heq => hb (heq ▸ rfl)
            rw [Function.update_of_ne hba]; exact hOtherPC0 b hb
          · dsimp only [f0']
            have hOccR : occRank (Occurrence.segment a (seg.reads st0.mem) (seg.writes st0.mem)) = r0.val := rfl
            rw [List.filter_append, List.filter_cons, decide_eq_true hOccR, if_pos rfl, List.filter_nil,
              hHistR0, hReadsEq, hWritesEq]
        · obtain ⟨sched_r, f_r, run_r, hAgree_r, hPC_r, hOtherPC_r, hPend_r, hHist_r⟩ := hProj0 r
          have hneR : r.val ≠ r0.val := fun heq => hrr (Fin.ext heq)
          have hAgree_r' : AgreeOnRank r.val mem f_r.mem :=
            ⟨hNR1.trans hAgree_r.numRanks,
             fun p hp => (hCellOther p (hp.symm ▸ hneR)).trans (hAgree_r.cell p hp),
             fun b hb => (hCtxOther b (hb.symm ▸ hneR)).trans (hAgree_r.context b hb)⟩
          refine ⟨sched_r, f_r, run_r, hAgree_r', ?_, hOtherPC_r, hPend_r, ?_⟩
          · intro b hb
            dsimp only
            have hba : b ≠ a := fun heq => hneR (hb.symm.trans (heq ▸ rfl))
            rw [Function.update_of_ne hba]; exact hPC_r b hb
          · dsimp only
            have hneOcc : occRank (Occurrence.segment a (seg.reads st0.mem) (seg.writes st0.mem)) ≠ r.val :=
              fun heq => hneR heq.symm
            rw [List.filter_append, List.filter_cons, decide_eq_false hneOcc]; simp [hHist_r]
    | @fire a h t k final vals atPC hown hevs =>
      obtain ⟨haLt, hEmits⟩ := hWait0 a h t k atPC
      let r0 : Fin numRanks := ⟨a.rankOf, haLt⟩
      obtain ⟨sched0, f0, run0, hAgree0, hPC0, hOtherPC0, hPendR0, hHistR0⟩ := hProj0 r0
      obtain ⟨hPendF, hLocF, hNoInitF, hOtherHistF, hCellOtherF, hCtxOtherF, hNRF,
        finalR, hFGR, hAgreeF, hPendRF, hHistRF⟩ :=
        fireGroup_project_rank hLocal (r := r0) rfl hEmits hAgree0 hPend0 hPendR0 hHistR0 hLoc0 hNoInit0 hevs
      refine ⟨hPendF, hLocF, hNoInitF, hNRF.trans hNR0, ?_, ?_, ?_, ?_⟩
      · intro p hp
        have hne : addrRank p ≠ r0.val := fun heq => by
          change addrRank p = a.rankOf at heq; rw [← heq] at haLt; exact absurd haLt (Nat.not_lt.mpr hp)
        exact (hCellOtherF p hne).trans (hOutCell0 p hp)
      · intro b hb
        have hne : b.rankOf ≠ r0.val := fun heq => by
          change b.rankOf = a.rankOf at heq; rw [← heq] at haLt; exact absurd haLt (Nat.not_lt.mpr hb)
        have hba : b ≠ a := fun heq => hne (heq ▸ rfl)
        exact ⟨by dsimp only; rw [Function.update_of_ne hba]; exact (hOutPC0 b hb).1,
          (hCtxOtherF b hne).trans (hOutPC0 b hb).2⟩
      · intro b h' t' k' hpc
        dsimp only at hpc
        by_cases hba : b = a
        · subst hba; simp at hpc
        · rw [Function.update_of_ne hba] at hpc
          exact hWait0 b h' t' k' hpc
      · intro r
        by_cases hrr : r = r0
        · subst hrr
          have hAtR : f0.pc a = some (.waiting h t k) := (hPC0 a rfl).symm.trans atPC
          have hStepR : step (l r0) f0 (.agent a)
              { finalR with pc := Function.update f0.pc a (some (.ready (k vals))) } :=
            step.fire hAtR hown hFGR
          refine ⟨sched0 ++ [.agent a], _, Run.trans run0 (Run.cons hStepR (.nil _)),
            hAgreeF, ?_, ?_, hPendRF, hHistRF⟩
          · intro b hb
            dsimp only
            by_cases hba : b = a
            · subst hba; simp
            · rw [Function.update_of_ne hba, Function.update_of_ne hba]; exact hPC0 b hb
          · intro b hb
            dsimp only
            have hba : b ≠ a := fun heq => hb (heq ▸ rfl)
            rw [Function.update_of_ne hba]; exact hOtherPC0 b hb
        · obtain ⟨sched_r, f_r, run_r, hAgree_r, hPC_r, hOtherPC_r, hPend_r, hHist_r⟩ := hProj0 r
          have hneR : r.val ≠ r0.val := fun heq => hrr (Fin.ext heq)
          have hAgree_r' : AgreeOnRank r.val final.mem f_r.mem :=
            ⟨hNRF.trans hAgree_r.numRanks,
             fun p hp => (hCellOtherF p (hp.symm ▸ hneR)).trans (hAgree_r.cell p hp),
             fun b hb => (hCtxOtherF b (hb.symm ▸ hneR)).trans (hAgree_r.context b hb)⟩
          refine ⟨sched_r, f_r, run_r, hAgree_r', ?_, hOtherPC_r, hPend_r, ?_⟩
          · intro b hb
            dsimp only
            have hba : b ≠ a := fun heq => hneR (hb.symm.trans (heq ▸ rfl))
            rw [Function.update_of_ne hba]; exact hPC_r b hb
          · rw [hOtherHistF r.val hneR]; exact hHist_r
    | deliver hout _ _ _ _ _ _ => rw [hPend0] at hout; simp at hout

/-- UNSIGNED. **Per-Rank Projection Theorem (`multiRankDisjoint_project`):**
every run of `multiRankDisjointLaunch numRanks l compat` from `σ₀` projects to a valid run of each
rank `r`'s launch `l r` from `σ₀` with identical rank-`r` memory, local contexts, cursors, and
rank-`r` history slice. -/
theorem multiRankDisjoint_project {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    (σ₀ : DistState) {sched : Schedule} {f : Config PC}
    (hRun : Run (multiRankDisjointLaunch numRanks l compat)
      ((multiRankDisjointLaunch numRanks l compat).initial σ₀) sched f)
    (r : Fin numRanks) :
    ∃ sched_r f_r,
      Run (l r) ((l r).initial σ₀) sched_r f_r ∧
      AgreeOnRank r.val f.mem f_r.mem ∧
      (∀ a, a.rankOf = r.val → f.pc a = f_r.pc a) ∧
      (Complete f → Complete f_r) ∧
      f_r.history = f.history.filter (fun o => decide (occRank o = r.val)) := by
  have hInv := multiRankDisjoint_inv numRanks l compat hLocal σ₀ hRun
  obtain ⟨sched_r, f_r, run_r, hAgree, hPC, hOtherPC, hPend, hHist⟩ := hInv.2.2.2.2.2.2.2 r
  refine ⟨sched_r, f_r, run_r, hAgree, hPC, ?_, hHist⟩
  intro hComp
  refine ⟨fun a => ?_, by rw [hPend]; simp⟩
  by_cases ha : a.rankOf = r.val
  · rw [← hPC a ha]; exact hComp.1 a
  · exact hOtherPC a ha

/-- Helper: every occurrence in a reachable history of `multiRankDisjointLaunch` belongs to some
rank `< numRanks`. -/
private theorem multiRankDisjoint_hist_rank_lt {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    (σ₀ : DistState) {sched : Schedule} {f : Config PC}
    (hRun : Run (multiRankDisjointLaunch numRanks l compat)
      ((multiRankDisjointLaunch numRanks l compat).initial σ₀) sched f) :
    ∀ o ∈ f.history, occRank o < numRanks := by
  refine Run.induction_snoc (fun st => ∀ o ∈ st.history, occRank o < numRanks)
    (fun _ h => by cases h) ?_ hRun
  intro _ st0 st1 _ prev ih mv
  have hI0 := multiRankDisjoint_inv numRanks l compat hLocal σ₀ prev
  cases mv with
  | @segment ag _ _ _ atPC _ _ _ _ =>
    intro o ho
    rcases List.mem_append.mp ho with h1 | h2
    · exact ih o h1
    · simp only [List.mem_singleton] at h2; subst h2
      by_contra hnot
      have := (hI0.2.2.2.2.2.1 ag (Nat.not_lt.mp hnot)).1
      rw [this] at atPC; cases atPC
  | @fire ag h t k _ _ atPC _ hevs =>
    obtain ⟨hagLt, hEmits⟩ := hI0.2.2.2.2.2.2.1 ag h t k atPC
    have hFG_lt : ∀ {es s0 sf vs}, (∀ z ∈ es, EmissionRankLocal ag.rankOf z) →
        FireGroup (multiRankDisjointLaunch numRanks l compat) ag s0 es sf vs →
        (∀ o ∈ s0.history, occRank o < numRanks) →
        ∀ o ∈ sf.history, occRank o < numRanks := by
      intro es s0 sf vs hes hfg h0
      induction hfg with
      | nil _ => exact h0
      | @cons _ x _ _ _ _ _ _ _ _ _ _ _ ihfg =>
        apply ihfg (fun z hz => hes z (List.mem_cons_of_mem _ hz))
        intro o ho
        rcases List.mem_append.mp ho with h1 | h2
        · exact h0 o h1
        · simp only [List.mem_singleton] at h2; subst h2
          change x.actor.rankOf < numRanks
          rw [(hes x List.mem_cons_self).1]; exact hagLt
    exact hFG_lt hEmits hevs ih
  | deliver hout _ _ _ _ _ _ => rw [hI0.1] at hout; simp at hout

/-! ### 1.2 Happens-Before Lifting & Multi-Rank `DRF` -/

/-- Direct happens-before lifting from a rank-`r` filtered history back to the full interleaved history. -/
private theorem directHB_lift_rank {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (r : Fin numRanks) (h : History) (hLoc : HistRankLocal h) (p : Addr)
    (i' j' : Nat)
    (hDHB : DirectHB (l r) (h.filter (fun o => decide (occRank o = r.val))) p i' j') :
    ∃ (hi' : i' < (h.filter (fun o => decide (occRank o = r.val))).length)
      (hj' : j' < (h.filter (fun o => decide (occRank o = r.val))).length),
      DirectHB (multiRankDisjointLaunch numRanks l compat) h p
        (filterEmbAux (fun o => decide (occRank o = r.val)) h i' hi').val
        (filterEmbAux (fun o => decide (occRank o = r.val)) h j' hj').val := by
  let pred : Occurrence → Bool := fun o => decide (occRank o = r.val)
  let hr := h.filter pred
  rcases hDHB with ⟨x, y, hx', hy', hij', hKind⟩
  have hi' : i' < hr.length := (List.getElem?_eq_some_iff.mp hx').1
  have hj' : j' < hr.length := (List.getElem?_eq_some_iff.mp hy').1
  let ei := filterEmbAux pred h i' hi'
  let ej := filterEmbAux pred h j' hj'
  have hxEq : hr[i']'hi' = x := Option.some.inj ((List.getElem?_eq_getElem hi').symm.trans hx')
  have hyEq : hr[j']'hj' = y := Option.some.inj ((List.getElem?_eq_getElem hj').symm.trans hy')
  have hAtI : h[ei.val]? = some x := by
    rw [List.getElem?_eq_getElem ei.isLt, filterEmbAux_get, hxEq]
  have hAtJ : h[ej.val]? = some y := by
    rw [List.getElem?_eq_getElem ej.isLt, filterEmbAux_get, hyEq]
  have hLt : ei.val < ej.val := filterEmbAux_mono pred h i' j' hi' hj' hij'
  have hxMem : x ∈ h := List.mem_of_getElem? hAtI
  have hyMem : y ∈ h := List.mem_of_getElem? hAtJ
  have hxRank : occRank x = r.val := by
    have hmf : x ∈ hr := List.mem_of_getElem? hx'
    exact of_decide_eq_true (List.mem_filter.mp hmf).2
  refine ⟨hi', hj', x, y, hAtI, hAtJ, hLt, ?_⟩
  rcases hKind with hPO | hRound | hInitDel | hRF | hCount | hBarComp | hQuiet
  · exact Or.inl hPO
  · -- RoundEdge
    right; left
    rcases hRound with ⟨c, a, b, m, m', members, k, hcKind, hRost, hNodup, haM, hbM, hInit0,
      hkPos, _, hEvI, hEvJ, hPre, ⟨hArrI, hArrAll⟩, hPairs⟩
    have hEvX : x.event? = some (a, .bump ⟨c, .add, 1, m⟩) := by simpa [hx'] using hEvI
    have hEvY : y.event? = some (b, .wait c .ge (k * members.length) m') := by simpa [hy'] using hEvJ
    have hcRank : counterRank c = some r.val := by
      rw [← hxRank]; exact ((hLoc x hxMem).2.2.2.2.1 a (.bump ⟨c, .add, 1, m⟩) ⟨c, .add, 1, m⟩ hEvX rfl).1
    have hRostAll : (multiRankDisjointLaunch numRanks l compat).roster c = some members := by
      change compat.roster c = some members
      rw [← compat.roster_eq r c hcRank]; exact hRost
    have hInitAll : (multiRankDisjointLaunch numRanks l compat).initialCount c = 0 := by
      cases c with
      | word _ => exact False.elim hcKind
      | rendezvous _ => simp [counterRank] at hcRank
      | delivered _ => exact False.elim hcKind
      | phase cta id =>
        simp only [Launch.initialCount, multiRankDisjointLaunch]
        rw [← compat.abstractInitial_eq r ⟨.phase cta id, fun _ h => by cases h⟩ hcRank]
        exact hInit0
    have hPreAll : ∀ z ∈ h.take ej.val, ∀ ae ∈ z.event?, ∀ bump ∈ ae.2.bump?, bump.counter = c →
        ae.1 ∈ members ∧ ae.2 = .bump ⟨c, .add, 1, m⟩ := by
      intro z hz ae hae bump hbump hbc
      have hzH : z ∈ h := List.mem_of_mem_take hz
      have hzRank : occRank z = r.val := by
        have hcr := ((hLoc z hzH).2.2.2.2.1 ae.1 ae.2 bump hae hbump).1
        rw [hbc, hcRank] at hcr; exact Option.some.inj hcr.symm
      have hzTake : z ∈ hr.take j' := by
        rw [← filterEmbAux_take_filter pred h j' hj']
        exact List.mem_filter.mpr ⟨hz, decide_eq_true hzRank⟩
      exact hPre z hzTake ae hae bump hbump hbc
    have hArrEq : ∀ n (hn : n ≤ h.length) (hLocN : HistRankLocal (h.take n)) (who : Agent),
        (((h.take n).filter pred).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) =
        ((h.take n).filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) := by
      intro n _ hLocN who
      have hGen : ∀ (xs : History), HistRankLocal xs →
          ((xs.filter pred).filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) =
          (xs.filterMap Occurrence.event?).countP
            (fun ae => decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩)) := by
        intro xs
        induction xs with
        | nil => intro _; rfl
        | cons o os ih =>
          intro hL
          have hLo := hL o List.mem_cons_self
          have hLos : HistRankLocal os := fun z hz => hL z (List.mem_cons_of_mem _ hz)
          by_cases hro : occRank o = r.val
          · simp only [List.filter_cons, pred, decide_eq_true hro, ↓reduceIte, List.filterMap_cons]
            cases o.event? with
            | none => exact ih hLos
            | some ae => simp only [List.countP_cons]; rw [ih hLos]
          · simp only [List.filter_cons, pred, decide_eq_false hro, Bool.false_eq_true, ↓reduceIte, List.filterMap_cons]
            cases hEv : o.event? with
            | none => exact ih hLos
            | some ae =>
              simp only [List.countP_cons]
              have hF : decide (ae.1 = who ∧ ae.2.bump? = some ⟨c, .add, 1, m⟩) = Bool.false := by
                rw [decide_eq_false_iff_not]
                rintro ⟨-, hb⟩
                have hcr := (hLo.2.2.2.2.1 ae.1 ae.2 ⟨c, .add, 1, m⟩ hEv hb).1
                rw [hcRank] at hcr
                exact hro (Option.some.inj hcr.symm)
              rw [hF]; simp only [Bool.false_eq_true, ↓reduceIte]; exact ih hLos
      exact hGen (h.take n) hLocN
    have hLocTake : ∀ n, HistRankLocal (h.take n) := fun n z hz => hLoc z (List.mem_of_mem_take hz)
    refine ⟨c, a, b, m, m', members, k, hcKind, hRostAll, hNodup, haM, hbM, hInitAll, hkPos, hLt,
      by change h[ei.val]? >>= Occurrence.event? = _; rw [hAtI]; exact hEvX,
      by change h[ej.val]? >>= Occurrence.event? = _; rw [hAtJ]; exact hEvY, hPreAll, ⟨?_, ?_⟩, ?_⟩
    · change List.countP _ (List.filterMap Occurrence.event? (List.take (ei.val + 1) h)) = k
      rw [← hArrEq (ei.val + 1) (Nat.succ_le_of_lt ei.isLt) (hLocTake _) a,
        filterEmbAux_take_succ_filter pred h i' hi']
      exact hArrI
    · intro who hwho
      change k ≤ List.countP _ (List.filterMap Occurrence.event? (List.take ej.val h))
      rw [← hArrEq ej.val (Nat.le_of_lt ej.isLt) (hLocTake _) who,
        filterEmbAux_take_filter pred h j' hj']
      exact hArrAll who hwho
    · change Mode.Pairs compat.reach p a b m m'
      rw [← compat.reach_eq r]; exact hPairs
  · -- Initiate → Delivered: impossible (no deliveries)
    rcases hInitDel with ⟨a, tr, _, hdel⟩
    exact False.elim ((hLoc y hyMem).1 a tr i' hdel)
  · -- ReadsFrom + SyncEdge
    right; right; right; left
    rcases hRF with ⟨a, b, c, m, hEvX, hEvY, hRel, ⟨_, hMid, hNotBar⟩, hSync⟩
    have hcRank : counterRank c = some r.val := by
      have haRank : a.1.rankOf = r.val := by
        rw [← hxRank]; exact (hLoc x hxMem).2.1 a.1 a.2 hEvX
      cases hEvA : a.2 with
      | access ak q md =>
        rw [hEvA] at hRel
        simp only [Event.releaseOf?] at hRel
        cases hWr : ak.writes <;> simp only [hWr, Bool.false_eq_true, ↓reduceIte] at hRel
        · cases hRel
        · simp only [Option.some.injEq, Prod.mk.injEq] at hRel
          rcases hRel with ⟨rfl, -⟩
          have hq : addrRank q = r.val := by
            rw [← hxRank]
            have hAcc : x.access q ak md := by
              cases x with
              | segment _ _ _ => cases hEvX
              | issued _ e =>
                have hEvE : e.event = a.2 := congrArg Prod.snd (Option.some.inj hEvX)
                rw [Occurrence.access, hEvE, hEvA]; simp [Event.accesses]
              | delivered a0 t0 s0 => exact False.elim ((hLoc _ hxMem).1 a0 t0 s0 rfl)
            exact (hLoc x hxMem).2.2.2.1 q ak md hAcc
          simp [counterRank, hq]
      | bump bp =>
        rw [hEvA] at hRel; simp only [Event.releaseOf?, Option.some.injEq, Prod.mk.injEq] at hRel
        rcases hRel with ⟨rfl, -⟩
        rw [← hxRank]
        exact ((hLoc x hxMem).2.2.2.2.1 a.1 a.2 bp hEvX (by simp [hEvA, Event.bump?])).1
      | complete tr =>
        cases x with
        | segment _ _ _ => cases hEvX
        | issued _ e =>
          rw [hEvA] at hRel; simp only [Event.releaseOf?] at hRel
          cases htc : tr.completion with
          | none => simp [htc] at hRel
          | some bp =>
            simp only [htc, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hRel
            rcases hRel with ⟨rfl, -⟩
            rw [← hxRank]
            exact ((hLoc _ hxMem).2.2.2.2.1 a.1 a.2 bp hEvX (by simp [hEvA, Event.bump?, htc])).1
        | delivered a0 t0 s0 => exact False.elim ((hLoc _ hxMem).1 a0 t0 s0 rfl)
      | fence _ | wait _ _ _ _ | initiate _ => rw [hEvA] at hRel; simp [Event.releaseOf?] at hRel
    refine ⟨a, b, c, m, hEvX, hEvY, hRel, ⟨hLt, ?_, hNotBar⟩, ?_⟩
    · intro k z hki hkj hzk
      have hzMem : z ∈ h := List.mem_of_getElem? hzk
      have hkLt : k < h.length := (List.getElem?_eq_some_iff.mp hzk).1
      have hzEq : h[k]'hkLt = z := Option.some.inj ((List.getElem?_eq_getElem hkLt).symm.trans hzk)
      by_cases hzr : occRank z = r.val
      · obtain ⟨k', hk', hemb⟩ := filterEmbAux_surj pred h k hkLt (by rw [hzEq]; exact decide_eq_true hzr)
        change ei.val < k at hki
        change k < ej.val at hkj
        have hlt1 : i' < k' := by
          by_contra hle; push Not at hle
          rcases Nat.eq_or_lt_of_le hle with rfl | hgt
          · have hSame : (filterEmbAux pred h k' hk').val = ei.val := rfl
            omega
          · have hM := filterEmbAux_mono pred h k' i' hk' hi' hgt
            change (filterEmbAux pred h k' hk').val < ei.val at hM
            omega
        have hlt2 : k' < j' := by
          by_contra hle; push Not at hle
          rcases Nat.eq_or_lt_of_le hle with rfl | hgt
          · have hSame : (filterEmbAux pred h j' hk').val = ej.val := rfl
            omega
          · have hM := filterEmbAux_mono pred h j' k' hj' hk' hgt
            change ej.val < (filterEmbAux pred h k' hk').val at hM
            omega
        have hAtK' : hr[k']? = some z := by
          rw [List.getElem?_eq_getElem hk', ← filterEmbAux_get pred h k' hk']
          simp only [hemb, hzEq]
        exact hMid k' z hlt1 hlt2 hAtK'
      · -- z is from another rank: extendsRelease holds vacuously!
        cases c with
        | word q =>
          intro ak md hacc _
          simp only [counterRank, Option.some.injEq] at hcRank
          have hq := (hLoc z hzMem).2.2.2.1 q ak md hacc
          exact absurd (hq.symm.trans hcRank) hzr
        | phase _ _ | rendezvous _ | delivered _ =>
          intro ae hae bp hbp hbc
          have hbr := ((hLoc z hzMem).2.2.2.2.1 ae.1 ae.2 bp hae hbp).1
          rw [hbc, hcRank] at hbr
          exact absurd (Option.some.inj hbr.symm) hzr
    · change SyncEdge compat.reach p a b
      rw [← compat.reach_eq r]; exact hSync
  · -- CountingEdge: impossible because `RankLocalLaunch` only bumps barrier counters (`b.counter.IsBarrier`)
    rcases hCount with ⟨a, ev, _, c, amt, m, _, _, _, _, hEvI, hBump, _, _, hNotBar, _, _⟩
    have hEvX : x.event? = some (a, ev) := by simpa [hx'] using hEvI
    exact False.elim (hNotBar ((hLoc x hxMem).2.2.2.2.1 a ev ⟨c, .add, amt, m⟩ hEvX hBump).2)
  · -- BarrierCompletionEdge: impossible (no deliveries)
    obtain ⟨a, tr, s, hdel⟩ := BarrierCompletionEdge.delivered hBarComp
    have hxd : x = .delivered a tr s := Option.some.inj (hx'.symm.trans hdel)
    exact False.elim ((hLoc x hxMem).1 a tr s hxd)
  · -- QuietCompletionEdge: impossible (no deliveries)
    obtain ⟨a, tr, s, hdel⟩ := QuietCompletionEdge.delivered hQuiet
    have hxd : x = .delivered a tr s := Option.some.inj (hx'.symm.trans hdel)
    exact False.elim ((hLoc x hxMem).1 a tr s hxd)

/-- Full transitive `HB` lifting from rank `r`'s filtered history to the combined history. -/
private theorem hb_lift_rank {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (r : Fin numRanks) (h : History) (hLoc : HistRankLocal h) (p : Addr)
    {i' j' : Nat}
    (hHB : HB (l r) (h.filter (fun o => decide (occRank o = r.val))) p i' j') :
    ∀ (hi' : i' < (h.filter (fun o => decide (occRank o = r.val))).length)
      (hj' : j' < (h.filter (fun o => decide (occRank o = r.val))).length),
      HB (multiRankDisjointLaunch numRanks l compat) h p
        (filterEmbAux (fun o => decide (occRank o = r.val)) h i' hi').val
        (filterEmbAux (fun o => decide (occRank o = r.val)) h j' hj').val := by
  induction hHB with
  | single hD =>
    intro hi' hj'
    obtain ⟨_, _, hDAll⟩ := directHB_lift_rank numRanks l compat r h hLoc p _ _ hD
    exact .single hDAll
  | tail hRest hLast ih =>
    intro hi' hj'
    obtain ⟨hm', _, hDLast⟩ := directHB_lift_rank numRanks l compat r h hLoc p _ _ hLast
    exact Relation.TransGen.tail (ih hi' hm') hDLast

/-- UNSIGNED. **Multi-Rank `DRF` Lifting (`multiRankDisjoint_drf`):**
if every per-rank launch `l r` is `DRF` from `σ₀`, then the concurrent multi-rank launch
`multiRankDisjointLaunch numRanks l compat` is `DRF` from `σ₀`. -/
theorem multiRankDisjoint_drf {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    (σ₀ : DistState) (hDRF : ∀ r : Fin numRanks, DRF (l r) σ₀) :
    DRF (multiRankDisjointLaunch numRanks l compat) σ₀ := by
  intro sched f hRun hRace
  have hInv := multiRankDisjoint_inv numRanks l compat hLocal σ₀ hRun
  have hLoc := hInv.2.1
  rcases hRace with ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, hxAcc, hyAcc, hWr, hNA, hNoHB⟩
  have hxMem : x ∈ f.history := List.mem_of_getElem? hxi
  have hyMem : y ∈ f.history := List.mem_of_getElem? hyj
  have hpx : addrRank p = occRank x := (hLoc x hxMem).2.2.2.1 p k m hxAcc
  have hpy : addrRank p = occRank y := (hLoc y hyMem).2.2.2.1 p k' m' hyAcc
  have hRankEq : occRank x = occRank y := hpx.symm.trans hpy
  have hrLt : occRank x < numRanks :=
    multiRankDisjoint_hist_rank_lt numRanks l compat hLocal σ₀ hRun x hxMem
  let r : Fin numRanks := ⟨occRank x, hrLt⟩
  obtain ⟨sched_r, f_r, run_r, -, -, -, -, hHistR⟩ := hInv.2.2.2.2.2.2.2 r
  have hiLt : i < f.history.length := (List.getElem?_eq_some_iff.mp hxi).1
  have hjLt : j < f.history.length := (List.getElem?_eq_some_iff.mp hyj).1
  have hxGet : f.history[i]'hiLt = x := Option.some.inj ((List.getElem?_eq_getElem hiLt).symm.trans hxi)
  have hyGet : f.history[j]'hjLt = y := Option.some.inj ((List.getElem?_eq_getElem hjLt).symm.trans hyj)
  let pred : Occurrence → Bool := fun o => decide (occRank o = r.val)
  obtain ⟨i', hi', hembI⟩ := filterEmbAux_surj pred f.history i hiLt (by rw [hxGet]; exact decide_eq_true rfl)
  obtain ⟨j', hj', hembJ⟩ := filterEmbAux_surj pred f.history j hjLt (by rw [hyGet]; exact decide_eq_true hRankEq.symm)
  have hij' : i' < j' := by
    by_contra hle; push Not at hle
    rcases Nat.eq_or_lt_of_le hle with rfl | hgt
    · omega
    · have := filterEmbAux_mono pred f.history j' i' hj' hi' hgt; omega
  have hAtI' : f_r.history[i']? = some x := by
    rw [hHistR, List.getElem?_eq_getElem hi', ← filterEmbAux_get pred f.history i' hi']
    simp only [hembI, hxGet]
  have hAtJ' : f_r.history[j']? = some y := by
    rw [hHistR, List.getElem?_eq_getElem hj', ← filterEmbAux_get pred f.history j' hj']
    simp only [hembJ, hyGet]
  have hNoHBR : ¬ HB (l r) f_r.history p i' j' := by
    intro hHBR
    rw [hHistR] at hHBR
    have hHBAll := hb_lift_rank numRanks l compat r f.history hLoc p hHBR hi' hj'
    rw [hembI, hembJ] at hHBAll
    exact hNoHB hHBAll
  exact hDRF r sched_r f_r run_r ⟨i', j', x, y, p, k, k', m, m', hij', hAtI', hAtJ',
    hxAcc, hyAcc, hWr, hNA, hNoHBR⟩

/-! ### 1.3 Multi-Rank `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`, and `SoundLaunch` -/

/-- Lift one single step of rank `r` from `f_r` to `f` in `multiRankDisjointLaunch`. -/
private theorem multiRankDisjoint_lift_step {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    (σ₀ : DistState) {r : Fin numRanks} {f : Config PC} {f_r f_r' : Config PC} {ch : Choice}
    (hInv : MultiRankStateInv numRanks l σ₀ f)
    (hAgree : AgreeOnRank r.val f.mem f_r.mem)
    (hPC : ∀ a, a.rankOf = r.val → f.pc a = f_r.pc a)
    (hOtherPC : ∀ a, a.rankOf ≠ r.val → f_r.pc a = none)
    (hPendR : f_r.pending = [])
    (hHistR : f_r.history = f.history.filter (fun o => decide (occRank o = r.val)))
    (hWaitR : ∀ a h t k, f_r.pc a = some (.waiting h t k) →
      a.rankOf = r.val ∧ ∀ x ∈ h :: t, EmissionRankLocal r.val x)
    (hStep : step (l r) f_r ch f_r') :
    ∃ f', step (multiRankDisjointLaunch numRanks l compat) f ch f' ∧
      AgreeOnRank r.val f'.mem f_r'.mem ∧
      (∀ a, a.rankOf = r.val → f'.pc a = f_r'.pc a) ∧
      (∀ a, a.rankOf ≠ r.val → f_r'.pc a = none) ∧
      (∀ a, a.rankOf ≠ r.val → f'.pc a = f.pc a) ∧
      f_r'.pending = [] ∧
      f_r'.history = f'.history.filter (fun o => decide (occRank o = r.val)) := by
  let Lall := multiRankDisjointLaunch numRanks l compat
  rcases hInv with ⟨hPendAll, hLocAll, hNoInitAll, -, -, -, hWaitAll, -⟩
  cases hStep with
  | @segment a pc seg memR atPC hcode hown hacc hsucc =>
    have haR : a.rankOf = r.val := by
      by_contra hne; rw [hOtherPC a hne] at atPC; cases atPC
    have haLt : a.rankOf < numRanks := haR.symm ▸ r.isLt
    have hProgEq : Lall.program a = (l r).program a := by
      simp only [Lall, multiRankDisjointLaunch, dif_pos haLt]
      congr 2; exact Fin.ext haR
    have hAtAll : f.pc a = some (.ready pc) := (hPC a haR).trans atPC
    have hReadsEq : seg.reads f.mem = seg.reads f_r.mem := by
      rw [hcode]; exact (hLocal r).seg_reads_agree a pc f.mem f_r.mem haR hAgree
    have hWritesEq : seg.writes f.mem = seg.writes f_r.mem := by
      rw [hcode]; exact (hLocal r).seg_writes_agree a pc f.mem f_r.mem haR hAgree
    have hNextEq : ((l r).program a).next pc f.mem = ((l r).program a).next pc f_r.mem :=
      (hLocal r).next_agree a pc f.mem f_r.mem haR hAgree
    have hSegLoc := (hLocal r).seg_run_local a pc f_r.mem f.mem memR haR hAgree.symm (hcode ▸ hsucc)
    obtain ⟨-, -, -, memAll, hRunAll, hAgreeSym⟩ := hSegLoc
    have hAccAll : ∀ p, p ∈ seg.reads f.mem ∪ seg.writes f.mem →
        AccessibleAt Lall.symm a p ∧ ¬ InFlight f.trace p := by
      intro p hp
      rw [hReadsEq, hWritesEq] at hp
      exact ⟨by change AccessibleAt compat.symm a p; rw [← compat.symm_eq r]; exact (hacc p hp).1,
        not_inFlight_of_noInitiate hNoInitAll p⟩
    have hStepAll : step Lall f (.agent a)
        { f with
          mem := memAll
          history := f.history ++ [.segment a (seg.reads f.mem) (seg.writes f.mem)]
          pc := Function.update f.pc a ((Lall.program a |>.next pc f.mem).cursor) } :=
      step.segment hAtAll (by rw [hProgEq]; exact hcode) hown hAccAll (hcode ▸ hRunAll)
    refine ⟨_, hStepAll, hAgreeSym.symm, ?_, ?_, ?_, hPendR, ?_⟩
    · intro b hb
      dsimp only
      by_cases hba : b = a
      · subst hba; simp only [Function.update_self, hProgEq, hNextEq]
      · rw [Function.update_of_ne hba, Function.update_of_ne hba]; exact hPC b hb
    · intro b hb
      dsimp only
      have hba : b ≠ a := fun heq => hb (heq ▸ haR)
      rw [Function.update_of_ne hba]; exact hOtherPC b hb
    · intro b hb
      dsimp only
      have hba : b ≠ a := fun heq => hb (heq ▸ haR)
      rw [Function.update_of_ne hba]
    · dsimp only
      have hOccR : occRank (Occurrence.segment a (seg.reads f.mem) (seg.writes f.mem)) = r.val := haR
      rw [List.filter_append, List.filter_cons, decide_eq_true hOccR, if_pos rfl, List.filter_nil,
        hHistR, hReadsEq, hWritesEq]
  | @fire a h t k finalR vals atPC hown hevs =>
    obtain ⟨haR, hEmits⟩ := hWaitR a h t k atPC
    have hAtAll : f.pc a = some (.waiting h t k) := (hPC a haR).trans atPC
    obtain ⟨finalAll, hFGAll, hAgreeF, -, hPendRF, -, -, hHistF, -, -, -, -⟩ :=
      fireGroup_lift_rank hLocal haR hEmits hAgree hPendAll hPendR hHistR hLocAll hNoInitAll hevs
    have hStepAll : step Lall f (.agent a)
        { finalAll with pc := Function.update f.pc a (some (.ready (k vals))) } :=
      step.fire hAtAll hown hFGAll
    refine ⟨_, hStepAll, hAgreeF, ?_, ?_, ?_, hPendRF, hHistF⟩
    · intro b hb
      dsimp only
      by_cases hba : b = a
      · subst hba; simp
      · rw [Function.update_of_ne hba, Function.update_of_ne hba]; exact hPC b hb
    · intro b hb
      dsimp only
      have hba : b ≠ a := fun heq => hb (heq ▸ haR)
      rw [Function.update_of_ne hba]; exact hOtherPC b hb
    · intro b hb
      dsimp only
      have hba : b ≠ a := fun heq => hb (heq ▸ haR)
      rw [Function.update_of_ne hba]
  | deliver hout _ _ _ _ _ _ => rw [hPendR] at hout; simp at hout

/-- UNSIGNED. **Multi-Rank `¬ Fault` Lifting (`multiRankDisjoint_noFault`):**
if every per-rank launch `l r` is fault-free from `σ₀`, then `multiRankDisjointLaunch numRanks l compat`
is fault-free from `σ₀`. -/
theorem multiRankDisjoint_noFault {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    (σ₀ : DistState)
    (hNF : ∀ r : Fin numRanks, ∀ sched f, Run (l r) ((l r).initial σ₀) sched f → ¬ Fault (l r) f)
    {sched : Schedule} {f : Config PC}
    (hRun : Run (multiRankDisjointLaunch numRanks l compat)
      ((multiRankDisjointLaunch numRanks l compat).initial σ₀) sched f) :
    ¬ Fault (multiRankDisjointLaunch numRanks l compat) f := by
  have hInv := multiRankDisjoint_inv numRanks l compat hLocal σ₀ hRun
  intro hFault
  rcases hFault with ⟨a, cursor, hPC, hNoStep, hCur⟩ | ⟨o, ho, _⟩
  · have haLt : a.rankOf < numRanks := by
      by_contra hge
      have := (hInv.2.2.2.2.2.1 a (Nat.not_lt.mp hge)).1
      rw [this] at hPC; cases hPC
    let r : Fin numRanks := ⟨a.rankOf, haLt⟩
    obtain ⟨sched_r, f_r, run_r, hAgree, hPCR, hOtherPCR, hPendR, hHistR⟩ := hInv.2.2.2.2.2.2.2 r
    have hWaitR : ∀ b h t k, f_r.pc b = some (.waiting h t k) →
        b.rankOf = r.val ∧ ∀ x ∈ h :: t, EmissionRankLocal r.val x := by
      intro b h t k hpcB
      have hbR : b.rankOf = r.val := by
        by_contra hne; rw [hOtherPCR b hne] at hpcB; cases hpcB
      have hBAll : f.pc b = some (.waiting h t k) := (hPCR b hbR).trans hpcB
      exact ⟨hbR, hbR ▸ (hInv.2.2.2.2.2.2.1 b h t k hBAll).2⟩
    have hAtR : f_r.pc a = some cursor := (hPCR a rfl).symm.trans hPC
    have hNoStepR : ¬ ∃ nxt, step (l r) f_r (.agent a) nxt := by
      rintro ⟨nxtR, hStR⟩
      obtain ⟨nxtAll, hStAll, -⟩ :=
        multiRankDisjoint_lift_step numRanks l compat hLocal σ₀ hInv hAgree hPCR hOtherPCR hPendR hHistR hWaitR hStR
      exact hNoStep ⟨nxtAll, hStAll⟩
    apply hNF r sched_r f_r run_r
    left
    refine ⟨a, cursor, hAtR, hNoStepR, ?_⟩
    cases cursor with
    | ready pc => trivial
    | waiting h t k =>
      intro ⟨hOwn, hBlkR⟩
      apply hCur
      refine ⟨hOwn, ?_⟩
      obtain ⟨-, hEmits⟩ := hInv.2.2.2.2.2.2.1 a h t k hPC
      rcases hBlkR with ⟨pre, x, post, midR, vs, hSplit, hFGPre, hBlkMem⟩
      have hPreE : ∀ z ∈ pre, EmissionRankLocal r.val z := fun z hz =>
        hEmits z (by rw [hSplit]; exact List.mem_append_left _ hz)
      have hxE : EmissionRankLocal r.val x :=
        hEmits x (by rw [hSplit]; exact List.mem_append_right _ List.mem_cons_self)
      obtain ⟨midAll, hFGAll, hAgreeM, hPendAM, hPendRM, hLocM, hNoInitM, hHistM, -⟩ :=
        fireGroup_lift_rank hLocal (r := r) rfl hPreE hAgree hInv.1 hPendR hHistR hInv.2.1 hInv.2.2.1 hFGPre
      refine ⟨pre, x, post, midAll, vs, hSplit, hFGAll, ?_⟩
      rcases hBlkMem with ⟨hAccR, _, hPendF | ⟨c, cmp, n, m, actual, hData, hEv, hCnt, hNotHolds⟩⟩
      · exact False.elim (not_pendingFence_of_nil hPendRM x hPendF)
      · have hc : counterRank c = some r.val := hxE.2.2.2.2 c cmp n m hEv
        have hCntAll := count?_agree_of_rank (l := l) (compat := compat) hAgreeM hHistM hLocM hc
        refine ⟨by change x.event.AccessibleBy compat.symm x.actor; rw [← compat.symm_eq r]; exact hAccR,
          fun _ p _ _ => not_inFlight_of_noInitiate hNoInitM p,
          Or.inr ⟨c, cmp, n, m, actual, hData, hEv, hCntAll.trans hCnt, hNotHolds⟩⟩
  · rw [hInv.1] at ho; simp at ho

/-- Lift an entire finite run `Run (l r) f_r rest g_r` onto `f` in `multiRankDisjointLaunch`. -/
private theorem multiRankDisjoint_lift_run {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    (σ₀ : DistState) {r : Fin numRanks} {sched : Schedule} {f : Config PC}
    {f_r g_r : Config PC} {rest : Schedule}
    (hRun : Run (multiRankDisjointLaunch numRanks l compat)
      ((multiRankDisjointLaunch numRanks l compat).initial σ₀) sched f)
    (hAgree : AgreeOnRank r.val f.mem f_r.mem)
    (hPC : ∀ a, a.rankOf = r.val → f.pc a = f_r.pc a)
    (hOtherPC : ∀ a, a.rankOf ≠ r.val → f_r.pc a = none)
    (hPendR : f_r.pending = [])
    (hHistR : f_r.history = f.history.filter (fun o => decide (occRank o = r.val)))
    (hRest : Run (l r) f_r rest g_r) :
    ∃ g, Run (multiRankDisjointLaunch numRanks l compat) f rest g ∧
      AgreeOnRank r.val g.mem g_r.mem ∧
      (∀ a, a.rankOf = r.val → g.pc a = g_r.pc a) ∧
      (∀ a, a.rankOf ≠ r.val → g.pc a = f.pc a) := by
  induction hRest generalizing sched f with
  | nil s => exact ⟨f, .nil f, hAgree, hPC, fun _ _ => rfl⟩
  | @cons s0 s1 s2 ch cs hSt hTail ih =>
    have hInv := multiRankDisjoint_inv numRanks l compat hLocal σ₀ hRun
    have hWaitR : ∀ b h t k, s0.pc b = some (.waiting h t k) →
        b.rankOf = r.val ∧ ∀ x ∈ h :: t, EmissionRankLocal r.val x := by
      intro b h t k hpcB
      have hbR : b.rankOf = r.val := by
        by_contra hne; rw [hOtherPC b hne] at hpcB; cases hpcB
      have hBAll : f.pc b = some (.waiting h t k) := (hPC b hbR).trans hpcB
      exact ⟨hbR, hbR ▸ (hInv.2.2.2.2.2.2.1 b h t k hBAll).2⟩
    obtain ⟨f1, hStAll, hAgree1, hPC1, hOtherPC1, hOtherUnch, hPend1, hHist1⟩ :=
      multiRankDisjoint_lift_step numRanks l compat hLocal σ₀ hInv hAgree hPC hOtherPC hPendR hHistR hWaitR hSt
    have hRun1 := Run.trans hRun (Run.cons hStAll (.nil _))
    obtain ⟨g, hTailAll, hAgreeG, hPCG, hOtherG⟩ :=
      ih hRun1 hAgree1 hPC1 hOtherPC1 hPend1 hHist1
    exact ⟨g, .cons hStAll hTailAll, hAgreeG, hPCG, fun b hb => (hOtherG b hb).trans (hOtherUnch b hb)⟩

/-- UNSIGNED. **Multi-Rank `CanCompleteFromEveryPrefix` Lifting (`multiRankDisjoint_canComplete`):**
if every per-rank launch `l r` satisfies `CanCompleteFromEveryPrefix (l r) σ₀`, then
`multiRankDisjointLaunch numRanks l compat` satisfies `CanCompleteFromEveryPrefix` from `σ₀`. -/
theorem multiRankDisjoint_canComplete {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    (σ₀ : DistState)
    (hCC : ∀ r : Fin numRanks, CanCompleteFromEveryPrefix (l r) σ₀) :
    CanCompleteFromEveryPrefix (multiRankDisjointLaunch numRanks l compat) σ₀ := by
  let Lall := multiRankDisjointLaunch numRanks l compat
  -- Complete ranks 0 .. k-1 sequentially from any reachable state
  have hDrainPrefix : ∀ k (hk : k ≤ numRanks) sched f,
      Run Lall (Lall.initial σ₀) sched f →
      ∃ rest g, Run Lall f rest g ∧ (∀ a, a.rankOf < k → g.pc a = none) := by
    intro k
    induction k with
    | zero =>
      intro _ _ f _
      exact ⟨[], f, .nil f, fun _ h => absurd h (Nat.not_lt_zero _)⟩
    | succ k' ih =>
      intro hk sched f hRun
      obtain ⟨rest1, g1, hR1, hDone1⟩ := ih (Nat.le_of_succ_le hk) sched f hRun
      have hRun1 := Run.trans hRun hR1
      have hInv1 := multiRankDisjoint_inv numRanks l compat hLocal σ₀ hRun1
      let r : Fin numRanks := ⟨k', hk⟩
      obtain ⟨sched_r, f_r, run_r, hAgree, hPC, hOtherPC, hPendR, hHistR⟩ :=
        hInv1.2.2.2.2.2.2.2 r
      obtain ⟨rest_r, g_r, hRunR, hCompR⟩ := hCC r sched_r f_r run_r
      obtain ⟨g2, hR2, -, hPC2, hOther2⟩ :=
        multiRankDisjoint_lift_run numRanks l compat hLocal σ₀ hRun1 hAgree hPC hOtherPC hPendR hHistR hRunR
      refine ⟨rest1 ++ rest_r, g2, Run.trans hR1 hR2, fun a ha => ?_⟩
      by_cases hak : a.rankOf = k'
      · rw [hPC2 a hak]; exact hCompR.1 a
      · rw [hOther2 a hak]; exact hDone1 a (Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp ha) hak)
  intro sched f hRun
  obtain ⟨rest, g, hRest, hDoneLt⟩ := hDrainPrefix numRanks (le_refl _) sched f hRun
  have hInvG := multiRankDisjoint_inv numRanks l compat hLocal σ₀ (Run.trans hRun hRest)
  refine ⟨rest, g, hRest, fun a => ?_, by rw [hInvG.1]; simp⟩
  by_cases ha : a.rankOf < numRanks
  · exact hDoneLt a ha
  · exact (hInvG.2.2.2.2.2.1 a (Nat.not_lt.mp ha)).1

/-- UNSIGNED. **Multi-Rank `Completes` Lifting (`multiRankDisjoint_completes`):**
if every per-rank launch `l r` satisfies `DRF` and `CanCompleteFromEveryPrefix` from `σ₀`, then
`multiRankDisjointLaunch numRanks l compat` satisfies `Completes` from `σ₀`. -/
theorem multiRankDisjoint_completes {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    (σ₀ : DistState)
    (hDRF : ∀ r : Fin numRanks, DRF (l r) σ₀)
    (hCC : ∀ r : Fin numRanks, CanCompleteFromEveryPrefix (l r) σ₀) :
    Completes (multiRankDisjointLaunch numRanks l compat) σ₀ := by
  obtain ⟨sched, f, hRun, hComp⟩ :=
    multiRankDisjoint_canComplete numRanks l compat hLocal σ₀ hCC [] _ (.nil _)
  exact ⟨sched, f, hRun, hComp, multiRankDisjoint_drf numRanks l compat hLocal σ₀ hDRF sched f hRun⟩

/-- UNSIGNED. **Multi-Rank `SoundLaunch` Lifting (`multiRankDisjoint_soundLaunch`):**
if every per-rank launch `l r` satisfies `SoundLaunch`, then `multiRankDisjointLaunch numRanks l compat`
satisfies `SoundLaunch`. -/
theorem multiRankDisjoint_soundLaunch {PC : Type} (numRanks : Nat)
    (l : Fin numRanks → Launch PC) (compat : MultiRankCompat numRanks l)
    (hLocal : ∀ r : Fin numRanks, RankLocalLaunch r.val (l r))
    (hSound : ∀ r : Fin numRanks, SoundLaunch (l r)) :
    SoundLaunch (multiRankDisjointLaunch numRanks l compat) where
  localNext a := by
    dsimp [multiRankDisjointLaunch]
    split_ifs with hlt
    · exact (hSound ⟨a.rankOf, hlt⟩).localNext a
    · intro _ _ _ _ _; rfl
  footprints a pc := by
    dsimp [multiRankDisjointLaunch]
    split_ifs with hlt
    · exact (hSound ⟨a.rankOf, hlt⟩).footprints a pc
    · exact
        { frame := fun σ σ' h _ _ => by simp only [idleAgentProgram, Option.some.injEq] at h; subst h; rfl
          confined := fun σ σ' h => by
            simp only [idleAgentProgram, Option.some.injEq] at h; subst h
            exact ⟨⟨σ.view a, (σ.setView_view a).symm⟩, fun _ _ _ => rfl⟩
          reads_determine := fun σ₁ σ₂ _ hLoc => by
            refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
            simp only [idleAgentProgram, Option.some.injEq] at h; subst h
            exact ⟨σ₂, rfl, fun _ hp => hp.elim, hLoc⟩ }
  pidLength a c hst hcta := by
    dsimp [multiRankDisjointLaunch] at hst ⊢
    split_ifs at hst with hlt
    · have hrc : c.rank = a.rankOf := by
        cases a <;> simp [Agent.cta?, Agent.rankOf] at hcta ⊢
        all_goals (subst hcta; rfl)
      have hgr : (l ⟨a.rankOf, hlt⟩).gridRank c.rank = compat.gridRank c.rank := by
        rw [hrc]; exact compat.gridRank_eq ⟨a.rankOf, hlt⟩
      rw [← hgr]
      exact (hSound ⟨a.rankOf, hlt⟩).pidLength a c hst hcta
    · simp at hst
  groups a pc s h t k hnx := by
    dsimp [multiRankDisjointLaunch] at hnx
    split_ifs at hnx with hlt
    · exact (hSound ⟨a.rankOf, hlt⟩).groups a pc s h t k hnx
    · simp [idleAgentProgram] at hnx
  nestedPath σ₀ sched f hRun x hx y hy a hpx hpy := by
    have hInv := multiRankDisjoint_inv numRanks l compat hLocal σ₀ hRun
    have hLoc := hInv.2.1
    have hrx : a.rankOf = occRank x := (hLoc x hx).2.2.1 a hpx
    have hry : a.rankOf = occRank y := (hLoc y hy).2.2.1 a hpy
    have haLt : a.rankOf < numRanks :=
      hrx.symm ▸ multiRankDisjoint_hist_rank_lt numRanks l compat hLocal σ₀ hRun x hx
    let r : Fin numRanks := ⟨a.rankOf, haLt⟩
    obtain ⟨sched_r, f_r, run_r, -, -, -, -, hHistR⟩ := hInv.2.2.2.2.2.2.2 r
    have hxR : x ∈ f_r.history := by rw [hHistR]; exact List.mem_filter.mpr ⟨hx, decide_eq_true hrx.symm⟩
    have hyR : y ∈ f_r.history := by rw [hHistR]; exact List.mem_filter.mpr ⟨hy, decide_eq_true hry.symm⟩
    exact (hSound r).nestedPath σ₀ sched_r f_r run_r x hxR y hyR a hpx hpy
  uniqueThreadPath σ₀ sched f hRun x hx y hy c g t hox hoy a b hpx hpy := by
    have hInv := multiRankDisjoint_inv numRanks l compat hLocal σ₀ hRun
    have hrx : occRank x = c.rank := by simp [occRank, hox, Agent.rankOf]
    have hry : occRank y = c.rank := by simp [occRank, hoy, Agent.rankOf]
    have hcLt : c.rank < numRanks :=
      hrx ▸ multiRankDisjoint_hist_rank_lt numRanks l compat hLocal σ₀ hRun x hx
    let r : Fin numRanks := ⟨c.rank, hcLt⟩
    obtain ⟨sched_r, f_r, run_r, -, -, -, -, hHistR⟩ := hInv.2.2.2.2.2.2.2 r
    have hxR : x ∈ f_r.history := by rw [hHistR]; exact List.mem_filter.mpr ⟨hx, decide_eq_true hrx⟩
    have hyR : y ∈ f_r.history := by rw [hHistR]; exact List.mem_filter.mpr ⟨hy, decide_eq_true hry⟩
    exact (hSound r).uniqueThreadPath σ₀ sched_r f_r run_r x hxR y hyR c g t hox hoy a b hpx hpy
  rosters σ₀ sched f hRun := by
    have hInv := multiRankDisjoint_inv numRanks l compat hLocal σ₀ hRun
    have hLoc := hInv.2.1
    intro pre x post hEq c hcBar
    have hTraceEq : f.history.filterMap Occurrence.event? = pre ++ x :: post := hEq
    have hSplitHist : ∀ (hs : History) (pre' post' : Trace),
        hs.filterMap Occurrence.event? = pre' ++ x :: post' →
        ∃ hPre o hPost, hs = hPre ++ o :: hPost ∧ o.event? = some x ∧
          hPre.filterMap Occurrence.event? = pre' := by
      intro hs
      induction hs with
      | nil => intro pre' post' heq; cases pre' <;> simp at heq
      | cons hd tl ih =>
        intro pre' post' heq
        simp only [List.filterMap_cons] at heq
        cases hhd : hd.event? with
        | none =>
          rw [hhd] at heq
          obtain ⟨hPre, o, hPost, hTl, ho, hP⟩ := ih pre' post' heq
          exact ⟨hd :: hPre, o, hPost, by rw [hTl]; rfl, ho, by simp [hhd, hP]⟩
        | some ae =>
          rw [hhd] at heq
          cases pre' with
          | nil =>
            simp only [List.nil_append, List.cons.injEq] at heq
            rcases heq with ⟨rfl, -⟩
            exact ⟨[], hd, tl, rfl, hhd, rfl⟩
          | cons p0 ps =>
            simp only [List.cons_append, List.cons.injEq] at heq
            rcases heq with ⟨rfl, hrest⟩
            obtain ⟨hPre, o, hPost, hTl, ho, hP⟩ := ih ps post' hrest
            exact ⟨hd :: hPre, o, hPost, by rw [hTl]; rfl, ho, by simp [hhd, hP]⟩
    obtain ⟨hPre, o, hPost, hHistSplit, hoEv, hPreTrace⟩ := hSplitHist f.history pre post hTraceEq
    have hoMem : o ∈ f.history := by rw [hHistSplit]; simp
    have hLocPre : HistRankLocal hPre := fun z hz => hLoc z (by rw [hHistSplit]; exact List.mem_append_left _ hz)
    have hoLt : occRank o < numRanks :=
      multiRankDisjoint_hist_rank_lt numRanks l compat hLocal σ₀ hRun o hoMem
    let r : Fin numRanks := ⟨occRank o, hoLt⟩
    obtain ⟨sched_r, f_r, run_r, -, -, -, -, hHistR⟩ := hInv.2.2.2.2.2.2.2 r
    have hPreSplitR : f_r.trace =
        ((hPre.filter (fun z => decide (occRank z = r.val))).filterMap Occurrence.event?) ++
        x :: ((hPost.filter (fun z => decide (occRank z = r.val))).filterMap Occurrence.event?) := by
      have hoR : occRank o = r.val := rfl
      rw [Machine.trace, hHistR, hHistSplit, List.filter_append, List.filter_cons,
        decide_eq_true hoR, if_pos rfl, List.filterMap_append, List.filterMap_cons, hoEv]
    have hRD := (hSound r).rosters σ₀ sched_r f_r run_r _ x _ hPreSplitR c hcBar
    constructor
    · intro b hb hbc
      have hcRank : counterRank c = some r.val := hbc ▸ ((hLoc o hoMem).2.2.2.2.1 x.1 x.2 b hoEv hb).1
      obtain ⟨members, m, hRostR, hNodup, hInit0, hMem, hBeq, hArr⟩ := hRD.1 b hb hbc
      have hArrEq := arrivals_filter_rank r.val c hcRank x.1 hPre hLocPre
      rw [hPreTrace] at hArrEq
      refine ⟨members, m, ?_, hNodup, ?_, hMem, hBeq, ?_⟩
      · change compat.roster c = some members; rw [← compat.roster_eq r c hcRank]; exact hRostR
      · cases c with
        | word _ => exact False.elim hcBar
        | rendezvous _ => simp [counterRank] at hcRank
        | delivered _ => exact False.elim hcBar
        | phase cta id =>
          simp only [Launch.initialCount, multiRankDisjointLaunch]
          rw [← compat.abstractInitial_eq r ⟨.phase cta id, fun _ h => by cases h⟩ hcRank]
          exact hInit0
      · rw [← hArrEq]
        rcases hArr with h0 | ⟨m', hWaitIn⟩
        · exact Or.inl h0
        · right; refine ⟨m', ?_⟩
          rw [← hPreTrace]
          obtain ⟨z, hz, hzEv⟩ := List.mem_filterMap.mp hWaitIn
          exact List.mem_filterMap.mpr ⟨z, (List.mem_filter.mp hz).1, hzEv⟩
    · intro cmp n m members hWait hRostAll
      have hxEq : x = (x.1, Event.wait c cmp n m) := Prod.ext rfl hWait
      have hcRank : counterRank c = some r.val :=
        (hLoc o hoMem).2.2.2.2.2 x.1 c cmp n m (hoEv.trans (congrArg some hxEq))
      have hRostR : (l r).roster c = some members := by
        rw [compat.roster_eq r c hcRank]; exact hRostAll
      have hRes := hRD.2 cmp n m members hWait hRostR
      have hArrEq := arrivals_filter_rank r.val c hcRank x.1 hPre hLocPre
      rw [hPreTrace] at hArrEq
      rw [← hArrEq]; exact hRes

end RankDisjointCombinator

/-! ## 2. `#2833`-Compatible Per-Rank `GenK22CorrectOf` Interface & Concurrent Multi-Rank Lifting -/

section GenK22Lifting

/-- Clear-barrier premise matching `#2833`'s `RankClearBarrier`: the K22 clear barrier is inserted
after `T.clear(tokens_per_rank_per_thread)` (`DL:120`, owner list 80 item 4). -/
structure GenRankClearBarrier (clearCfg : K22ClearCfg) : Prop where
  inserted : clearCfg.rankClearBarrier = Bool.true

theorem genRankClearBarrier_default : GenRankClearBarrier {} := ⟨rfl⟩

/-- Per-rank generated K22 postcondition matching `#2833`'s `GenK22Post` (polymorphic in `PC`, so at
`PC := Except String Cursor` it is definitionally equal to `#2833`'s `GenK22Post`). -/
def GenK22PostOf {PC : Type} (L : LayoutParams) (rank : Rank) (φ : Addr → Addr)
    (ψ : MemCell → MemCell) (σ₀ : DistState) (f : Config PC) : Prop :=
  (∀ e : Fin L.numExperts, f.mem.cell (φ (numTokensPerExpertAddr rank e.val)) =
      ψ (.of .nat (L.specNumTokensPerExpert e))) ∧
    (∀ r : Fin L.numRanks, f.mem.cell (φ (numTokensPerRankAddr rank r.val)) =
      ψ (.of .nat (L.specNumTokensPerRank r))) ∧
    (∀ (t : Fin L.numTokens) (r : Fin L.numRanks),
      f.mem.cell (φ (isTokenInRankAddr rank t.val r.val)) =
        ψ (.of .bool (L.specIsTokenInRank t r))) ∧
    (∀ p, (∀ q, IsK22WrittenAddr L rank q → p ≠ φ q) → f.mem.cell p = σ₀.cell p ∨
      p ∈ {p | ∃ c, p.space = .shared c})

/-- Named per-rank generated K22 correctness hypothesis matching `#2833`'s `GenK22Correct`
(polymorphic in `PC` and per-rank launch `lr`, taken strictly as a named hypothesis here — proving
`GenK22Correct` itself belongs to the K22 writer). -/
def GenK22CorrectOf {PC : Type} (lr : Launch PC) (L : LayoutParams) (rank : Rank)
    (cfg : K22BarrierCfg) (clearCfg : K22ClearCfg)
    (φ : Addr → Addr) (ψ : MemCell → MemCell) (σ₀ : DistState) : Prop :=
  DL85CompilerBarrier cfg → GenRankClearBarrier clearCfg →
    DRF lr σ₀ ∧ (∀ sched f, Run lr (lr.initial σ₀) sched f → ¬ Fault lr f) ∧
      CanCompleteFromEveryPrefix lr σ₀ ∧ Completes lr σ₀ ∧
      ImplementsAll lr σ₀ (GenK22PostOf L rank φ ψ σ₀)

/-- Companion named per-rank hypothesis omitting `SoundLaunch` (matches `#2833`'s DL-135(1) note
when `SoundLaunch` is not yet stated on `genLaunchC`). -/
def GenK22CorrectNoSoundOf {PC : Type} (lr : Launch PC) (L : LayoutParams) (rank : Rank)
    (cfg : K22BarrierCfg) (clearCfg : K22ClearCfg)
    (φ : Addr → Addr) (ψ : MemCell → MemCell) (σ₀ : DistState) : Prop :=
  DL85CompilerBarrier cfg → GenRankClearBarrier clearCfg →
    DRF lr σ₀ ∧ (∀ sched f, Run lr (lr.initial σ₀) sched f → ¬ Fault lr f) ∧
      CanCompleteFromEveryPrefix lr σ₀ ∧ Completes lr σ₀ ∧
      (∀ sched f, Run lr (lr.initial σ₀) sched f → Complete f → GenK22PostOf L rank φ ψ σ₀ f)

/-- Exact per-rank expert token count matching `LayoutParams.ofDispatchParams_specNumTokensPerExpert_eq`. -/
def dispatchExpertRouteLen (P : DispatchParams) (s : Fin P.numRanks) (e : Fin P.numExperts) : Nat :=
  ∑ t : Fin P.numTokens, ∑ j : Fin P.topK, if P.topkIdx s t j = some e then 1 else 0

/-- Concurrent multi-rank K22 postcondition read through per-rank address map `φ` and value map `ψ`:
holds simultaneously for all `s : Fin P.numRanks` in one shared `DistState`, preserves `numRanks`,
and frame-preserves every non-shared cell outside `⋃ s, φ s '' IsK22WrittenAddr`. -/
def GenK22MultiRankPost {PC : Type} (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (φ : Fin P.numRanks → Addr → Addr) (ψ : MemCell → MemCell)
    (σ₀ : DistState) (f : Config PC) : Prop :=
  f.mem.numRanks = σ₀.numRanks ∧
  (∀ (s : Fin P.numRanks) (e : Fin P.numExperts),
    f.mem.cell (φ s (numTokensPerExpertAddr s.val e.val)) = ψ (.of .nat (dispatchExpertRouteLen P s e))) ∧
  (∀ (s d : Fin P.numRanks),
    f.mem.cell (φ s (numTokensPerRankAddr s.val d.val)) = ψ (.of .nat (P.routeLen s d))) ∧
  (∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
    f.mem.cell (φ s (isTokenInRankAddr s.val t.val d.val)) = ψ (.of .bool (P.tokenToRank s t d))) ∧
  (∀ p, (∀ c, p.space ≠ .shared c) →
    (∀ (s : Fin P.numRanks) (q : Addr),
      IsK22WrittenAddr (k22RankLayout P s threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) s.val q →
      p ≠ φ s q) →
    f.mem.cell p = σ₀.cell p)

/-- Helper: extract `GenK22MultiRankPost` from per-rank `GenK22PostOf` across all ranks. -/
private theorem genK22MultiRankPost_of_perRank {PC : Type} (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (l : Fin P.numRanks → Launch PC) (compat : MultiRankCompat P.numRanks l)
    (hLocal : ∀ r : Fin P.numRanks, RankLocalLaunch r.val (l r))
    (φ : Fin P.numRanks → Addr → Addr) (ψ : MemCell → MemCell)
    (hPhiRank : ∀ (r : Fin P.numRanks) (q : Addr), addrRank (φ r q) = addrRank q)
    (σ₀ : DistState) {sched : Schedule} {f : Config PC}
    (hRun : Run (multiRankDisjointLaunch P.numRanks l compat)
      ((multiRankDisjointLaunch P.numRanks l compat).initial σ₀) sched f)
    (hComp : Complete f)
    (hPerRankPost : ∀ (r : Fin P.numRanks) (sched_r : Schedule) (f_r : Config PC),
      Run (l r) ((l r).initial σ₀) sched_r f_r → Complete f_r →
      GenK22PostOf (k22RankLayout P r threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) r.val (φ r) ψ σ₀ f_r) :
    GenK22MultiRankPost P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe φ ψ σ₀ f := by
  have hInv := multiRankDisjoint_inv P.numRanks l compat hLocal σ₀ hRun
  refine ⟨hInv.2.2.2.1, ?_, ?_, ?_, ?_⟩
  · intro s e
    obtain ⟨sched_s, f_s, run_s, hAgree, -, hCompS, -⟩ :=
      multiRankDisjoint_project P.numRanks l compat hLocal σ₀ hRun s
    have hPost := hPerRankPost s sched_s f_s run_s (hCompS hComp)
    have hAddr : addrRank (φ s (numTokensPerExpertAddr s.val e.val)) = s.val := by
      rw [hPhiRank s]; rfl
    rw [hAgree.cell _ hAddr]
    exact (hPost.1 e).trans (congrArg (fun n => ψ (.of .nat n))
      (LayoutParams.ofDispatchParams_specNumTokensPerExpert_eq P s threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe e))
  · intro s d
    obtain ⟨sched_s, f_s, run_s, hAgree, -, hCompS, -⟩ :=
      multiRankDisjoint_project P.numRanks l compat hLocal σ₀ hRun s
    have hPost := hPerRankPost s sched_s f_s run_s (hCompS hComp)
    have hAddr : addrRank (φ s (numTokensPerRankAddr s.val d.val)) = s.val := by
      rw [hPhiRank s]; rfl
    rw [hAgree.cell _ hAddr]
    exact (hPost.2.1 d).trans (congrArg (fun n => ψ (.of .nat n))
      (LayoutParams.ofDispatchParams_specNumTokensPerRank_eq P s threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe d))
  · intro s t d
    obtain ⟨sched_s, f_s, run_s, hAgree, -, hCompS, -⟩ :=
      multiRankDisjoint_project P.numRanks l compat hLocal σ₀ hRun s
    have hPost := hPerRankPost s sched_s f_s run_s (hCompS hComp)
    have hAddr : addrRank (φ s (isTokenInRankAddr s.val t.val d.val)) = s.val := by
      rw [hPhiRank s]; rfl
    rw [hAgree.cell _ hAddr]
    exact (hPost.2.2.1 t d).trans (congrArg (fun b => ψ (.of .bool b))
      (LayoutParams.ofDispatchParams_specIsTokenInRank_eq P s threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe t d))
  · intro p hNotShared hNotWr
    by_cases hpLt : addrRank p < P.numRanks
    · let s : Fin P.numRanks := ⟨addrRank p, hpLt⟩
      obtain ⟨sched_s, f_s, run_s, hAgree, -, hCompS, -⟩ :=
        multiRankDisjoint_project P.numRanks l compat hLocal σ₀ hRun s
      have hPost := hPerRankPost s sched_s f_s run_s (hCompS hComp)
      rw [hAgree.cell p rfl]
      rcases hPost.2.2.2 p (hNotWr s) with hEq | ⟨c, hSh⟩
      · exact hEq
      · exact False.elim (hNotShared c hSh)
    · exact hInv.2.2.2.2.1 p (Nat.not_lt.mp hpLt)

/-- UNSIGNED. **Headline Gap 6 Theorem (`multiRankGenK22_correct`):**
lifts the named per-rank hypothesis `GenK22CorrectOf` (taken as an explicit premise — NOT proved
here) across all `P.numRanks` concurrent ranks on `multiRankDisjointLaunch P.numRanks l compat`,
yielding `SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`, and
`ImplementsAll ... (GenK22MultiRankPost ...)`. -/
theorem multiRankGenK22_correct {PC : Type} (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : GenRankClearBarrier clearCfg)
    (l : Fin P.numRanks → Launch PC) (compat : MultiRankCompat P.numRanks l)
    (hLocal : ∀ r : Fin P.numRanks, RankLocalLaunch r.val (l r))
    (φ : Fin P.numRanks → Addr → Addr) (ψ : MemCell → MemCell)
    (hPhiRank : ∀ (r : Fin P.numRanks) (q : Addr), addrRank (φ r q) = addrRank q)
    (σ₀ : DistState)
    (hPerRankGenK22 : ∀ r : Fin P.numRanks,
      GenK22CorrectOf (l r) (k22RankLayout P r threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe)
        r.val cfg clearCfg (φ r) ψ σ₀) :
    let Lall := multiRankDisjointLaunch P.numRanks l compat
    SoundLaunch Lall ∧
    DRF Lall σ₀ ∧
    (∀ sched f, Run Lall (Lall.initial σ₀) sched f → ¬ Fault Lall f) ∧
    CanCompleteFromEveryPrefix Lall σ₀ ∧
    Completes Lall σ₀ ∧
    ImplementsAll Lall σ₀ (GenK22MultiRankPost P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe φ ψ σ₀) := by
  have hEach := fun r => hPerRankGenK22 r hDL85 hClear
  have hSound : SoundLaunch (multiRankDisjointLaunch P.numRanks l compat) :=
    multiRankDisjoint_soundLaunch P.numRanks l compat hLocal (fun r => (hEach r).2.2.2.2.1.1)
  have hDRF : DRF (multiRankDisjointLaunch P.numRanks l compat) σ₀ :=
    multiRankDisjoint_drf P.numRanks l compat hLocal σ₀ (fun r => (hEach r).1)
  have hNF : ∀ sched f, Run (multiRankDisjointLaunch P.numRanks l compat)
      ((multiRankDisjointLaunch P.numRanks l compat).initial σ₀) sched f →
      ¬ Fault (multiRankDisjointLaunch P.numRanks l compat) f :=
    fun _ _ hRun => multiRankDisjoint_noFault P.numRanks l compat hLocal σ₀ (fun r => (hEach r).2.1) hRun
  have hCC : CanCompleteFromEveryPrefix (multiRankDisjointLaunch P.numRanks l compat) σ₀ :=
    multiRankDisjoint_canComplete P.numRanks l compat hLocal σ₀ (fun r => (hEach r).2.2.1)
  have hComp : Completes (multiRankDisjointLaunch P.numRanks l compat) σ₀ :=
    multiRankDisjoint_completes P.numRanks l compat hLocal σ₀ (fun r => (hEach r).1) (fun r => (hEach r).2.2.1)
  refine ⟨hSound, hDRF, hNF, hCC, hComp, ⟨⟨hSound, hDRF, hNF⟩, fun sched f hRun hC => ?_⟩⟩
  exact genK22MultiRankPost_of_perRank P threads expertsPerSM ranksPerSM hThreads
    hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe l compat hLocal φ ψ hPhiRank σ₀
    hRun hC (fun r _ _ run_r comp_r => (hEach r).2.2.2.2.2 _ _ run_r comp_r)

/-- UNSIGNED. **Companion Gap 6 Lifter Without `SoundLaunch` (`multiRankGenK22_correct_noSound`):**
lifts `GenK22CorrectNoSoundOf` across all concurrent ranks without requiring `SoundLaunch` (matching
`#2833`'s DL-135(1) note if `SoundLaunch` is deferred on `genLaunchC`). -/
theorem multiRankGenK22_correct_noSound {PC : Type} (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : GenRankClearBarrier clearCfg)
    (l : Fin P.numRanks → Launch PC) (compat : MultiRankCompat P.numRanks l)
    (hLocal : ∀ r : Fin P.numRanks, RankLocalLaunch r.val (l r))
    (φ : Fin P.numRanks → Addr → Addr) (ψ : MemCell → MemCell)
    (hPhiRank : ∀ (r : Fin P.numRanks) (q : Addr), addrRank (φ r q) = addrRank q)
    (σ₀ : DistState)
    (hPerRankGenK22 : ∀ r : Fin P.numRanks,
      GenK22CorrectNoSoundOf (l r) (k22RankLayout P r threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe)
        r.val cfg clearCfg (φ r) ψ σ₀) :
    let Lall := multiRankDisjointLaunch P.numRanks l compat
    DRF Lall σ₀ ∧
    (∀ sched f, Run Lall (Lall.initial σ₀) sched f → ¬ Fault Lall f) ∧
    CanCompleteFromEveryPrefix Lall σ₀ ∧
    Completes Lall σ₀ ∧
    (∀ sched f, Run Lall (Lall.initial σ₀) sched f → Complete f →
      GenK22MultiRankPost P threads expertsPerSM ranksPerSM hThreads
        hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe φ ψ σ₀ f) := by
  have hEach := fun r => hPerRankGenK22 r hDL85 hClear
  refine ⟨multiRankDisjoint_drf P.numRanks l compat hLocal σ₀ (fun r => (hEach r).1),
    fun _ _ hRun => multiRankDisjoint_noFault P.numRanks l compat hLocal σ₀ (fun r => (hEach r).2.1) hRun,
    multiRankDisjoint_canComplete P.numRanks l compat hLocal σ₀ (fun r => (hEach r).2.2.1),
    multiRankDisjoint_completes P.numRanks l compat hLocal σ₀ (fun r => (hEach r).1) (fun r => (hEach r).2.2.1),
    fun sched f hRun hC => genK22MultiRankPost_of_perRank P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe l compat hLocal φ ψ hPhiRank σ₀
      hRun hC (fun r _ _ run_r comp_r => (hEach r).2.2.2.2 _ _ run_r comp_r)⟩

end GenK22Lifting

/-! ## 3. L0/L1 Address & Value Maps (`k22RowMajorAddrMap`, `k22Int32ValMap`) & K23 Entry Bridge -/

section L0L1K23Bridge

/-- Row-major address map matching `#2833`'s `k22φ` (Interface Table `8059652563` §1 L1):
maps `Nat.pair a b` to `a * w + b` on K22's three paired buffers (`tokens_per_rank_per_thread`
width 8, `tokens_per_expert_per_thread` width 4, `is_token_in_rank` width `N`) and is the identity
elsewhere (`num_tokens_per_rank`, `num_tokens_per_expert`, and all non-K22 regions). -/
def k22RowMajorAddrMap (N : Nat) (q : Addr) : Addr :=
  if q.region.name = "tokens_per_rank_per_thread" then
    { q with offset := (Nat.unpair q.offset).1 * 8 + (Nat.unpair q.offset).2 }
  else if q.region.name = "tokens_per_expert_per_thread" then
    { q with offset := (Nat.unpair q.offset).1 * 4 + (Nat.unpair q.offset).2 }
  else if q.region.name = "is_token_in_rank" then
    { q with offset := (Nat.unpair q.offset).1 * N + (Nat.unpair q.offset).2 }
  else q

/-- Left inverse of `k22RowMajorAddrMap N` on its in-bounds domain (`col < 8`, `col < 4`, `d < N`). -/
def k22RowMajorAddrMapInv (N : Nat) (q : Addr) : Addr :=
  if q.region.name = "tokens_per_rank_per_thread" then
    { q with offset := Nat.pair (q.offset / 8) (q.offset % 8) }
  else if q.region.name = "tokens_per_expert_per_thread" then
    { q with offset := Nat.pair (q.offset / 4) (q.offset % 4) }
  else if q.region.name = "is_token_in_rank" then
    { q with offset := Nat.pair (q.offset / N) (q.offset % N) }
  else q

theorem k22RowMajorAddrMap_space (N : Nat) (q : Addr) :
    (k22RowMajorAddrMap N q).space = q.space := by
  unfold k22RowMajorAddrMap; split_ifs <;> rfl

theorem k22RowMajorAddrMap_rank (N : Nat) (q : Addr) :
    addrRank (k22RowMajorAddrMap N q) = addrRank q := by
  simp [addrRank, k22RowMajorAddrMap_space]

theorem k22RowMajorAddrMap_isTokenInRank (N s t d : Nat) :
    k22RowMajorAddrMap N (isTokenInRankAddr s t d) = rowMajorIsTokenInRankAddr N s t d := by
  simp [k22RowMajorAddrMap, isTokenInRankAddr, rowMajorIsTokenInRankAddr, Nat.unpair_pair]

theorem k22RowMajorAddrMap_numTokensPerRank (N s d : Nat) :
    k22RowMajorAddrMap N (numTokensPerRankAddr s d) = numTokensPerRankAddr s d := by
  simp [k22RowMajorAddrMap, numTokensPerRankAddr]

theorem k22RowMajorAddrMap_numTokensPerExpert (N s e : Nat) :
    k22RowMajorAddrMap N (numTokensPerExpertAddr s e) = numTokensPerExpertAddr s e := by
  simp [k22RowMajorAddrMap, numTokensPerExpertAddr]

/-- `k22RowMajorAddrMap N` agrees identically with `deepepChainAddrMap N C` on all three K22 global
output regions (`is_token_in_rank`, `num_tokens_per_rank`, `num_tokens_per_expert`). -/
theorem k22RowMajorAddrMap_eq_deepepChainAddrMap_on_k22 (N C : Nat) (q : Addr)
    (hG : ∃ r, q.space = .global r)
    (hReg : q.region.name = "is_token_in_rank" ∨ q.region.name = "num_tokens_per_rank" ∨
      q.region.name = "num_tokens_per_expert") :
    k22RowMajorAddrMap N q = deepepChainAddrMap N C q := by
  rcases hG with ⟨r, hsp⟩
  rcases q with ⟨sp, reg, off⟩; dsimp only at hsp hReg; subst hsp
  rcases hReg with hr | hr | hr <;> simp [k22RowMajorAddrMap, deepepChainAddrMap, hr]

/-- Exact left-inverse round-trip on in-bounds K22 addresses (`d < N`, `col < 8`, `col < 4`). -/
def K22AddrInBounds (N : Nat) (q : Addr) : Prop :=
  (q.region.name = "tokens_per_rank_per_thread" → (Nat.unpair q.offset).2 < 8) ∧
  (q.region.name = "tokens_per_expert_per_thread" → (Nat.unpair q.offset).2 < 4) ∧
  (q.region.name = "is_token_in_rank" → (Nat.unpair q.offset).2 < N)

theorem k22RowMajorAddrMap_leftInvOn (N : Nat) (q : Addr) (hB : K22AddrInBounds N q) :
    k22RowMajorAddrMapInv N (k22RowMajorAddrMap N q) = q := by
  rcases q with ⟨sp, reg, off⟩
  by_cases h1 : reg.name = "tokens_per_rank_per_thread"
  · have hlt : (Nat.unpair off).2 < 8 := hB.1 h1
    have hDiv : ((Nat.unpair off).1 * 8 + (Nat.unpair off).2) / 8 = (Nat.unpair off).1 := by omega
    have hMod : ((Nat.unpair off).1 * 8 + (Nat.unpair off).2) % 8 = (Nat.unpair off).2 := by omega
    simp [k22RowMajorAddrMap, k22RowMajorAddrMapInv, h1, hDiv, hMod, Nat.pair_unpair]
  · by_cases h2 : reg.name = "tokens_per_expert_per_thread"
    · have hlt : (Nat.unpair off).2 < 4 := hB.2.1 h2
      have hDiv : ((Nat.unpair off).1 * 4 + (Nat.unpair off).2) / 4 = (Nat.unpair off).1 := by omega
      have hMod : ((Nat.unpair off).1 * 4 + (Nat.unpair off).2) % 4 = (Nat.unpair off).2 := by omega
      simp [k22RowMajorAddrMap, k22RowMajorAddrMapInv, h2, hDiv, hMod, Nat.pair_unpair]
    · by_cases h3 : reg.name = "is_token_in_rank"
      · have hlt : (Nat.unpair off).2 < N := hB.2.2 h3
        have hN : 0 < N := by omega
        have hDiv : ((Nat.unpair off).1 * N + (Nat.unpair off).2) / N = (Nat.unpair off).1 := by
          rw [Nat.mul_comm, Nat.mul_add_div hN, Nat.div_eq_of_lt hlt, Nat.add_zero]
        have hMod : ((Nat.unpair off).1 * N + (Nat.unpair off).2) % N = (Nat.unpair off).2 := by
          rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hlt]
        simp [k22RowMajorAddrMap, k22RowMajorAddrMapInv, h3, hDiv, hMod, Nat.pair_unpair]
      · simp [k22RowMajorAddrMap, k22RowMajorAddrMapInv, h1, h2, h3]

theorem k22RowMajorAddrMap_injOn (N : Nat) :
    Set.InjOn (k22RowMajorAddrMap N) { q | K22AddrInBounds N q } := by
  intro q₁ h1 q₂ h2 heq
  have := congrArg (k22RowMajorAddrMapInv N) heq
  rwa [k22RowMajorAddrMap_leftInvOn N q₁ h1, k22RowMajorAddrMap_leftInvOn N q₂ h2] at this

/-- Value map `ψ` matching `#2833`'s `GenK22Post` (`Nat` counts → `int32` cells, `bool` preserved). -/
def k22Int32ValMap : MemCell → MemCell
  | .of .nat n => .of .int (Int.ofNat n)
  | c => c

/-- Left inverse of `k22Int32ValMap` on non-negative integer counts (`int32` → `Nat`), preserving
`bool`, `real`, and negative integers. -/
def k22Int32ValMapInv : MemCell → MemCell
  | .of .int (Int.ofNat n) => .of .nat n
  | c => c

theorem k22Int32ValMapInv_of_nat (n : Nat) :
    k22Int32ValMapInv (k22Int32ValMap (.of .nat n)) = .of .nat n := rfl

theorem k22Int32ValMapInv_of_bool (b : Bool) :
    k22Int32ValMapInv (k22Int32ValMap (.of .bool b)) = .of .bool b := rfl

/-- Region-scoped value inverse: converts `.of .int (Int.ofNat n)` back to `.of .nat n` ONLY on
K22's integer-count regions (`num_tokens_per_rank` and `num_tokens_per_expert`), leaving every other
region (`is_token_in_rank`, `send_head`, `x`, `recv_x`, channel control words, etc.) untouched! -/
def k22RegionValMapInv (p : Addr) (c : MemCell) : MemCell :=
  if p.region.name = "num_tokens_per_rank" ∨ p.region.name = "num_tokens_per_expert" then
    k22Int32ValMapInv c
  else c

/-- Explicit address-and-value pullback state transport (`σ_G ↦ σ_H`):
reads every H-address `p` from `σ_G.cell (φ p)` and applies `ψInv p`, with ZERO assumed
correspondence between `σ_G` and `σ_H`. -/
def transportStateUnderAddrValMap (φ : Addr → Addr) (ψInv : Addr → MemCell → MemCell)
    (σ_G : DistState) : DistState where
  numRanks := σ_G.numRanks
  cell p := ψInv p (σ_G.cell (φ p))
  context := σ_G.context

/-- Direct G-layout K23 entry predicate on a post-K22 state `σ_G`:
`num_tokens_per_rank` holds `.of .int (Int.ofNat (P.routeLen s d))`, `is_token_in_rank` holds
`.of .bool (P.tokenToRank s t d)` at row-major offset `t * P.numRanks + d`, and
`num_tokens_per_expert` holds `.of .int (Int.ofNat (P.expertRouteLen s e))`. -/
def K22RowMajorInt32EntryForK23 (P : DispatchParams) (σ_G : DistState) : Prop :=
  σ_G.numRanks = P.numRanks ∧
  (∀ (s : Fin P.numRanks) (e : Fin P.numExperts),
    σ_G.cell (numTokensPerExpertAddr s.val e.val) = .of .int (Int.ofNat (dispatchExpertRouteLen P s e))) ∧
  (∀ s d : Fin P.numRanks,
    σ_G.cell (numTokensPerRankAddr s.val d.val) = .of .int (Int.ofNat (P.routeLen s d))) ∧
  (∀ (s : Fin P.numRanks) (t : Fin P.numTokens) (d : Fin P.numRanks),
    σ_G.cell (rowMajorIsTokenInRankAddr P.numRanks s.val t.val d.val) = .of .bool (P.tokenToRank s t d))

/-- UNSIGNED. **L1 Direct G-Layout K23 Entry Discharge (`genK22MultiRankPost_discharges_rowMajorInt32EntryForK23`):**
concurrent multi-rank `GenK22MultiRankPost` under `k22RowMajorAddrMap P.numRanks` and `k22Int32ValMap`
directly discharges `K22RowMajorInt32EntryForK23 P f22.mem`. -/
theorem genK22MultiRankPost_discharges_rowMajorInt32EntryForK23 {PC : Type} (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (σ₀ : DistState) (hNR : σ₀.numRanks = P.numRanks) {f22 : Config PC}
    (hPost : GenK22MultiRankPost P threads expertsPerSM ranksPerSM hThreads
      hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
      (fun _ => k22RowMajorAddrMap P.numRanks) k22Int32ValMap σ₀ f22) :
    K22RowMajorInt32EntryForK23 P f22.mem := by
  refine ⟨hPost.1.trans hNR, ?_, ?_, ?_⟩
  · intro s e
    simpa [k22RowMajorAddrMap_numTokensPerExpert, k22Int32ValMap] using hPost.2.1 s e
  · intro s d
    simpa [k22RowMajorAddrMap_numTokensPerRank, k22Int32ValMap] using hPost.2.2.1 s d
  · intro s t d
    simpa [k22RowMajorAddrMap_isTokenInRank, k22Int32ValMap] using hPost.2.2.2.1 s t d

/-- UNSIGNED. **L1 Pullback Bridge to H-Layer K23 (`k22RowMajorInt32Entry_transport_discharges_memRoutedExtK23`):**
pulling back ANY state `σ_G` satisfying `K22RowMajorInt32EntryForK23 E.toDispatchParams σ_G` via
`transportStateUnderAddrValMap (k22RowMajorAddrMap E.numRanks) k22RegionValMapInv` yields an H-layer
state `σ_k23` whose `routingOfK22State = E.toDispatchParams.routing` and
`numTokensPerRankOfK22State = E.toDispatchParams.routeLen`, and from which EVERY complete run of
`memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens` discharges BOTH
`AfterNotifyExtDispatchWithChPrefix E f23.mem` AND its row-major transport
`AfterNotifyExtDispatchWithChPrefixRowMajor E ...`! -/
theorem k22RowMajorInt32Entry_transport_discharges_memRoutedExtK23 (E : ExtendedDispatchParams)
    (σ_G : DistState) (hEntry : K22RowMajorInt32EntryForK23 E.toDispatchParams σ_G) :
    let σ_k23 := transportStateUnderAddrValMap (k22RowMajorAddrMap E.numRanks) k22RegionValMapInv σ_G
    σ_k23.numRanks = E.numRanks ∧
    routingOfK22State E.toDispatchParams σ_k23 = E.toDispatchParams.routing ∧
    numTokensPerRankOfK22State E.numRanks σ_k23 = E.toDispatchParams.routeLen ∧
    (∀ (s d : Fin E.numRanks),
      σ_k23.cell (numTokensPerRankAddr s.val d.val) = .of .nat (E.toDispatchParams.routeLen s d)) ∧
    (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
      σ_k23.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d)) ∧
    (∀ sched23 f23,
      Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
        ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial σ_k23) sched23 f23 →
      Complete f23 →
      AfterNotifyExtDispatchWithChPrefix E f23.mem ∧
      AfterNotifyExtDispatchWithChPrefixRowMajor E
        (transportStateUnderMap (deepepChainAddrMapInv E.numRanks E.numChannels) f23.mem)) := by
  intro σ_k23
  have hNum : ∀ (s d : Fin E.numRanks),
      σ_k23.cell (numTokensPerRankAddr s.val d.val) = .of .nat (E.toDispatchParams.routeLen s d) := by
    intro s d
    dsimp only [σ_k23, transportStateUnderAddrValMap]
    have hE := hEntry.2.2.1 s d
    rw [k22RowMajorAddrMap_numTokensPerRank, hE]
    simp only [k22RegionValMapInv, numTokensPerRankAddr, true_or, ↓reduceIte]
    rfl
  have hTok : ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (d : Fin E.numRanks),
      σ_k23.cell (isTokenInRankAddr s.val t.val d.val) = .of .bool (E.toDispatchParams.tokenToRank s t d) := by
    intro s t d
    dsimp only [σ_k23, transportStateUnderAddrValMap]
    have hE := hEntry.2.2.2 s t d
    change σ_G.cell (rowMajorIsTokenInRankAddr E.numRanks s.val t.val d.val) = _ at hE
    rw [k22RowMajorAddrMap_isTokenInRank, hE]
    simp [k22RegionValMapInv, isTokenInRankAddr]
  have hRouting : routingOfK22State E.toDispatchParams σ_k23 = E.toDispatchParams.routing := by
    cases hR : E.toDispatchParams.routing with
    | mk dest weight =>
      unfold routingOfK22State
      simp only [hR, MoERouting.mk.injEq, and_true]
      funext s t; ext d
      have hMem := E.toDispatchParams.mem_routing_dest s t d
      rw [hR] at hMem
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, hTok s t d,
        EndToEndK22Extended.readBoolCell_of_bool]
      exact hMem.symm
  have hLen : numTokensPerRankOfK22State E.numRanks σ_k23 = E.toDispatchParams.routeLen := by
    funext s d
    simp only [numTokensPerRankOfK22State]
    rw [hNum s d]
    simp [ParametricS4.readNatCell, MemCell.readAs_of_same]
  refine ⟨hEntry.1, hRouting, hLen, hNum, hTok, fun sched23 f23 r23 c23 => ?_⟩
  have hAfter := memRoutedExtK23_discharges_extDispatchWithChPrefix E σ_k23 hEntry.1 hNum hTok r23 c23
  have hView := transportStateUnderMap_memView
    (deepepChainAddrMap_leftInvOn E.numRanks E.numChannels E.numTokens) f23.mem
  exact ⟨hAfter, (memView_afterNotifyExtDispatchWithChPrefix_iff E f23.mem _ hView).mp hAfter⟩

private theorem evalLocalExpertsExt_eq_of_memExtK25_g6 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (σ₀ : DistState) {f25 : Config (MemExtPC E.numTokens)}
    (hPost : MemExtK25DispatchPost E σ₀ f25)
    (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
    (hRow : E.toDispatchParams.rows d row = some (s, t)) (h : Fin E.hidden) :
    evalLocalExpertsExt E expertFn f25.mem d row h =
      rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h := by
  let fDummy : Config ExtPC := { mem := f25.mem, history := [], pending := [], pc := fun _ => none }
  have hExt : ExtK25DispatchPost E σ₀ fDummy :=
    ⟨hPost.2.1, hPost.2.2.1, hPost.2.2.2.1, hPost.2.2.2.2.1, hPost.2.2.2.2.2.1,
     hPost.2.2.2.2.2.2.1, hPost.2.2.2.2.2.2.2.1, hPost.2.2.2.2.2.2.2.2.1⟩
  exact evalLocalExpertsExt_eq_of_extK25 E expertFn σ₀ hExt d row s t hRow h

private theorem applyLocalExpertsExt_discharges_genRowLayoutS4_g6 (E : ExtendedDispatchParams)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (σ_disp : DistState)
    (hEval : ∀ (d : Fin E.numRanks) (row : Nat) (s : Fin E.numRanks) (t : Fin E.numTokens)
      (h : Fin E.hidden),
      E.toDispatchParams.rows d row = some (s, t) →
        evalLocalExpertsExt E expertFn σ_disp d row h =
          rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h) :
    let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
    GenRowLayoutS4 G
      (fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2)
      (applyLocalExpertsExt E expertFn σ_disp) := by
  intro G c s d t h hLo hHi hd
  have hChEq : c = E.tokenChannel t := E.token_channel_unique t c hLo hHi
  have hMemSlice : t ∈ E.chSliceTokens c := (E.mem_chSliceTokens_iff c t).mpr hChEq
  have hRouted : E.toDispatchParams.tokenToRank s t d = Bool.true :=
    (E.toDispatchParams.mem_routing_dest s t d).mp hd
  have hMemCh : t ∈ E.chRouteTokens c s d := List.mem_filter.mpr ⟨hMemSlice, hRouted⟩
  obtain ⟨k, hk, hGet⟩ := List.mem_iff_getElem.mp hMemCh
  have hPos : G.chPos c s d t.val = k := by
    have hTok : E.chRouteToken c s d k hk = t := hGet
    rw [← hTok]
    exact extDispatch_chPos_chRouteToken_eq E (k28Chunk + numRedWarps)
      k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel c s d k hk
  obtain ⟨hGlob, hGlobTok⟩ := E.chRouteToken_eq_global c s d k hk
  have hRow : E.toDispatchParams.rows d (E.rankOffset s d + E.chStartOffset c s d + k) = some (s, t) := by
    have hAdd : E.rankOffset s d + E.chStartOffset c s d + k =
        E.toDispatchParams.startOffset s d + (E.chStartOffset c s d + k) := by
      unfold ExtendedDispatchParams.rankOffset; omega
    rw [hAdd, E.toDispatchParams.rows_at s d (E.chStartOffset c s d + k) hGlob, hGlobTok]
    exact congrArg (fun x => some (s, x)) hGet
  change (applyLocalExpertsExt E expertFn σ_disp).cell
    (ParametricS4Extended.extXAddr E.hidden d.val (E.rankOffset s d + E.chStartOffset c s d + G.chPos c s d t.val) h.val) = _
  rw [hPos, EndToEndMultiChannelChain.applyLocalExpertsExt_cell_x, hEval d _ s t h hRow]

/-- Helper: extract `GenAfterNotifyS4` and `GenRowLayoutS4` after `repairedExtK27Launch` +
`resetK28GeneralSharedMem` without requiring `ExtStartS4` before K27. -/
private theorem repairedExtK27_reset_discharges_genCombine_g6 (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden))
    (σ_exp : DistState)
    (hSH : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      σ_exp.cell (VeriTile.Bench.TileScaleDeepEPV1.ParametricLink.chSendHeadAddr s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d))
    (hRL : GenRowLayoutS4 (genCombineParamsOfDispatch E E.toDispatchParams.routing
        k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel) back σ_exp)
    {sched27 : Schedule} {f27 : Config EndToEndMultiChannelChain.ExtK27PC}
    (run27 : Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
      ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial σ_exp) sched27 f27)
    (comp27 : Complete f27) :
    let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
    GenAfterNotifyS4 G (resetK28GeneralSharedMem f27.mem) ∧
    GenRowLayoutS4 G back (resetK28GeneralSharedMem f27.mem) ∧
    GenStartS4 G (resetK28GeneralSharedMem f27.mem) := by
  intro G
  obtain ⟨-, hctrl, hsh_out, hframe⟩ :=
    (EndToEndMultiChannelChain.repairedExtK27_implementsAll E.numRanks E.numChannels E.numTokens σ_exp).2
      sched27 f27 run27 comp27
  let Ec := extCombineParamsOfDispatch E E.toDispatchParams.routing
    (k28Chunk + numRedWarps) k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
  refine ⟨⟨fun c s d => by
        dsimp only [ParametricS4Extended.extChannelHead]; rw [resetK28GeneralSharedMem_cell_global]
        exact (hctrl c s d).1,
      fun c s d => by
        dsimp only [ParametricS4Extended.extChannelTail]; rw [resetK28GeneralSharedMem_cell_global]
        exact (hctrl c s d).2,
      fun c s t d hLo hHi => by
        change (resetK28GeneralSharedMem f27.mem).cell (ParametricS4Extended.extSendHeadAddr E.numRanks s.val t.val d.val) = _
        have hGlob : (resetK28GeneralSharedMem f27.mem).cell (ParametricS4Extended.extSendHeadAddr E.numRanks s.val t.val d.val) =
            f27.mem.cell (ParametricS4Extended.extSendHeadAddr E.numRanks s.val t.val d.val) :=
          resetK28GeneralSharedMem_cell_global f27.mem _ _ _
        rw [hGlob, hsh_out s t d]
        congr 1
        refine EndToEndMultiChannelChain.extK27PureScan_correct Ec s d
          (fun t' d' => ParametricS4.readIntCell (σ_exp.cell (VeriTile.Bench.TileScaleDeepEPV1.ParametricLink.chSendHeadAddr s.val t' d')))
          ?_ c t hLo hHi
        intro t'
        dsimp only
        rw [hSH s d t']
        simpa [ParametricS4.readIntCell, MemCell.readAs_of_same] using
          EndToEndMultiChannelChain.extDispatch_sendHeadVal_matches_chPos E (k28Chunk + numRedWarps)
            k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel s d t'⟩,
    fun c s d t h hLo hHi hd => by
      have hGlob : (resetK28GeneralSharedMem f27.mem).cell
          (ParametricS4Extended.extXAddr G.hidden d.val (G.off c s d + G.chPos c s d t.val) h.val) =
          f27.mem.cell
            (ParametricS4Extended.extXAddr G.hidden d.val (G.off c s d + G.chPos c s d t.val) h.val) :=
        resetK28GeneralSharedMem_cell_global f27.mem _ _ _
      rw [hGlob, hframe _ (by simp [EndToEndMultiChannelChain.IsExtK27WrittenRegion, ParametricS4Extended.extXAddr])]
      exact hRL c s d t h hLo hHi hd,
    resetK28GeneralSharedMem_genStart G f27.mem⟩

/-- UNSIGNED. **Headline Gap 6 End-to-End Composition (`deepep_genK22_to_k23_and_chain_repaired`):**
starting from ANY concurrent multi-rank K22 launch `L_k22 := multiRankDisjointLaunch E.numRanks l compat`
satisfying `RankLocalLaunch` and the named per-rank `GenK22CorrectOf` premise (under
`k22RowMajorAddrMap` `k22φ` and `k22Int32ValMap` `ψ`), composes the L0/L1 interface through
`transportStateUnderAddrValMap` directly into `memRoutedExtK23Launch → memRoutedExtDispatchLaunch →
applyLocalExpertsExt → repairedExtK27Launch → resetK28GeneralSharedMem → generalCombineS4Launch`
under `hChunkLeCap : k28Chunk ≤ k28Cap` ONLY! -/
theorem deepep_genK22_to_k23_and_chain_repaired {PC : Type} (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hChunkLeCap : k28Chunk ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : GenRankClearBarrier clearCfg)
    (l : Fin E.numRanks → Launch PC) (compat : MultiRankCompat E.numRanks l)
    (hLocal : ∀ r : Fin E.numRanks, RankLocalLaunch r.val (l r))
    (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hPerRankGenK22 : ∀ r : Fin E.numRanks,
      GenK22CorrectOf (l r) (k22RankLayout E.toDispatchParams r threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe)
        r.val cfg clearCfg (k22RowMajorAddrMap E.numRanks) k22Int32ValMap σ₀)
    {sched22 : Schedule} {f22 : Config PC}
    (run22 : Run (multiRankDisjointLaunch E.numRanks l compat)
      ((multiRankDisjointLaunch E.numRanks l compat).initial σ₀) sched22 f22)
    (comp22 : Complete f22)
    {sched23 : Schedule} {f23 : Config MemK23PC}
    (run23 : Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
      ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial
        (transportStateUnderAddrValMap (k22RowMajorAddrMap E.numRanks) k22RegionValMapInv f22.mem))
      sched23 f23)
    (comp23 : Complete f23)
    {sched25 : Schedule} {f25 : Config (MemExtPC E.numTokens)}
    (run25 : Run (memRoutedExtDispatchLaunch E repairedExtVariant)
      ((memRoutedExtDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25)
    (comp25 : Complete f25)
    {sched27 : Schedule} {f27 : Config EndToEndMultiChannelChain.ExtK27PC}
    (run27 : Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
      ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
        (applyLocalExpertsExt E expertFn f25.mem)) sched27 f27)
    (comp27 : Complete f27)
    {sched28 : Schedule} {f28 : Config GenCombinePC}
    (run28 : Run (generalCombineS4Launch
        (genCombineParamsOfDispatch E E.toDispatchParams.routing
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel))
      ((generalCombineS4Launch
        (genCombineParamsOfDispatch E E.toDispatchParams.routing
          k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel)).initial
        (resetK28GeneralSharedMem f27.mem)) sched28 f28)
    (comp28 : Complete f28) :
    let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
    Safe (multiRankDisjointLaunch E.numRanks l compat) σ₀ ∧
    K22RowMajorInt32EntryForK23 E.toDispatchParams f22.mem ∧
    AfterNotifyExtDispatchWithChPrefix E f23.mem ∧
    AfterNotifyExtDispatchWithChPrefixRowMajor E
      (transportStateUnderMap (deepepChainAddrMapInv E.numRanks E.numChannels) f23.mem) ∧
    MemExtK25DispatchPost E f23.mem f25 ∧
    GenAfterNotifyS4 G (resetK28GeneralSharedMem f27.mem) ∧
    Safe (generalCombineS4Launch G) (resetK28GeneralSharedMem f27.mem) ∧
    ¬ DataRace (generalCombineS4Launch G) f28.history ∧
    ¬ Fault (generalCombineS4Launch G) f28 ∧
    (∀ order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks),
      (∀ s t, (order s t).CoversOn (E.toDispatchParams.routing.dest s t)) →
      ∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfGenS4State G f28.mem s (t, h) =
          moeCombine order
            (fun s' d i => rankExpertContributionExt E expertFn s' i.1 d
              (fun h' => E.payloadH s' i.1 h') i.2) s (t, h) ∧
        combineOfGenS4State G f28.mem s (t, h) =
          ∑ d ∈ E.toDispatchParams.routing.dest s t,
            rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfGenS4State G f28.mem s (t, h) =
            topkExpertEvalExt E expertFn s t (fun h' => E.payloadH s t h') h)) := by
  have hK22 := multiRankGenK22_correct E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear
    l compat hLocal (fun _ => k22RowMajorAddrMap E.numRanks) k22Int32ValMap
    (fun _ q => k22RowMajorAddrMap_rank E.numRanks q) σ₀ hPerRankGenK22
  have hPost22 := hK22.2.2.2.2.2.2 sched22 f22 run22 comp22
  have hEntry := genK22MultiRankPost_discharges_rowMajorInt32EntryForK23 E.toDispatchParams
    threads expertsPerSM ranksPerSM hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    σ₀ hNR hPost22
  have hBridge := k22RowMajorInt32Entry_transport_discharges_memRoutedExtK23 E f22.mem hEntry
  obtain ⟨hAfter23, hAfter23RM⟩ := hBridge.2.2.2.2.2 sched23 f23 run23 comp23
  have hPost25 := (memRoutedExtDispatch_implementsAll E f23.mem hAfter23).2 sched25 f25 run25 comp25
  let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp := applyLocalExpertsExt_discharges_genRowLayoutS4_g6 E expertFn
    k28Cap k28Chunk numRedWarps hChunk hRedWarps hChunkLeCap hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_memExtK25_g6 E expertFn f23.mem hPost25 d row s t hRow h)
  have hSH_exp : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell
        (VeriTile.Bench.TileScaleDeepEPV1.ParametricLink.chSendHeadAddr s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t =>
      (EndToEndMultiChannelChain.applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _
        (by simp [VeriTile.Bench.TileScaleDeepEPV1.ParametricLink.chSendHeadAddr])).trans
      (hPost25.2.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27, hRL27, hST27⟩ :=
    repairedExtK27_reset_discharges_genCombine_g6 E k28Cap k28Chunk numRedWarps
      hChunk hRedWarps hChunkLeCap hSentinel back (applyLocalExpertsExt E expertFn f25.mem)
      hSH_exp hRL_exp run27 comp27
  have hSafe28 := generalCombineS4_safe G back (resetK28GeneralSharedMem f27.mem) hAN27 hRL27 hST27
  have hPost28 := (generalCombineS4_implementsAll G back (resetK28GeneralSharedMem f27.mem)
    hAN27 hRL27 hST27).2 sched28 f28 run28 comp28
  refine ⟨hK22.2.2.2.2.2.1, hEntry, hAfter23, hAfter23RM, hPost25, hAN27,
    hSafe28, hSafe28.2.1 sched28 f28 run28, hSafe28.2.2 sched28 f28 run28, ?_⟩
  intro order hCov s t h
  have hComb := hPost28.1 order hCov s t h
  have hSumEq : moeCombine order back s (t, h) =
      ∑ d ∈ E.toDispatchParams.routing.dest s t,
        rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h :=
    ReduceOrder.eval_eq_sum_of_coversOn
      (fun d => rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h) (hCov s t)
  refine ⟨hComb, hComb.trans hSumEq, fun hDiv => (hComb.trans hSumEq).trans ?_⟩
  exact EndToEndK22Extended.sum_rankExpertContributionExt_eq_topk_sum E hDiv expertFn s t
    (fun h' => E.payloadH s t h') h

/-- UNSIGNED. **Existential 6-Stage Completion Witness (`deepep_genK22_to_k23_and_chain_completes`):**
under `hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap`, exhibits complete, race-free, fault-free runs
of ALL 6 stages starting from `multiRankDisjointLaunch E.numRanks l compat` (with named per-rank
`GenK22CorrectOf`) through `transportStateUnderAddrValMap` → `memRoutedExtK23Launch` →
`memRoutedExtDispatchLaunch` → `applyLocalExpertsExt` → `repairedExtK27Launch` →
`resetK28GeneralSharedMem` → `generalCombineS4Launch`! -/
theorem deepep_genK22_to_k23_and_chain_completes {PC : Type} (E : ExtendedDispatchParams)
    (k28Cap k28Chunk numRedWarps : Nat)
    (hChunk : 0 < k28Chunk) (hRedWarps : 0 < numRedWarps)
    (hCap : k28Chunk + (numRedWarps - 1) ≤ k28Cap)
    (hSentinel : E.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel)
    (expertFn : Fin E.numExperts → (Fin E.hidden → ℝ) → (Fin E.hidden → ℝ))
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) (hDL85 : DL85CompilerBarrier cfg)
    (clearCfg : K22ClearCfg) (hClear : GenRankClearBarrier clearCfg)
    (l : Fin E.numRanks → Launch PC) (compat : MultiRankCompat E.numRanks l)
    (hLocal : ∀ r : Fin E.numRanks, RankLocalLaunch r.val (l r))
    (σ₀ : DistState) (hNR : σ₀.numRanks = E.numRanks)
    (hPerRankGenK22 : ∀ r : Fin E.numRanks,
      GenK22CorrectOf (l r) (k22RankLayout E.toDispatchParams r threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe)
        r.val cfg clearCfg (k22RowMajorAddrMap E.numRanks) k22Int32ValMap σ₀) :
    let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
      k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
    ∃ (sched22 : Schedule) (f22 : Config PC)
      (sched23 : Schedule) (f23 : Config MemK23PC)
      (sched25 : Schedule) (f25 : Config (MemExtPC E.numTokens))
      (sched27 : Schedule) (f27 : Config EndToEndMultiChannelChain.ExtK27PC)
      (sched28 : Schedule) (f28 : Config GenCombinePC),
      Run (multiRankDisjointLaunch E.numRanks l compat)
        ((multiRankDisjointLaunch E.numRanks l compat).initial σ₀) sched22 f22 ∧ Complete f22 ∧
      ¬ DataRace (multiRankDisjointLaunch E.numRanks l compat) f22.history ∧
      K22RowMajorInt32EntryForK23 E.toDispatchParams f22.mem ∧
      Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
        ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial
          (transportStateUnderAddrValMap (k22RowMajorAddrMap E.numRanks) k22RegionValMapInv f22.mem))
        sched23 f23 ∧ Complete f23 ∧
      ¬ DataRace (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens) f23.history ∧
      Run (memRoutedExtDispatchLaunch E repairedExtVariant)
        ((memRoutedExtDispatchLaunch E repairedExtVariant).initial f23.mem) sched25 f25 ∧ Complete f25 ∧
      ¬ DataRace (memRoutedExtDispatchLaunch E repairedExtVariant) f25.history ∧
      Run (repairedExtK27Launch E.numRanks E.numChannels E.numTokens)
        ((repairedExtK27Launch E.numRanks E.numChannels E.numTokens).initial
          (applyLocalExpertsExt E expertFn f25.mem)) sched27 f27 ∧ Complete f27 ∧
      ¬ DataRace (repairedExtK27Launch E.numRanks E.numChannels E.numTokens) f27.history ∧
      Run (generalCombineS4Launch G)
        ((generalCombineS4Launch G).initial (resetK28GeneralSharedMem f27.mem)) sched28 f28 ∧ Complete f28 ∧
      ¬ DataRace (generalCombineS4Launch G) f28.history ∧
      ¬ Fault (generalCombineS4Launch G) f28 ∧
      (∀ (s : Fin E.numRanks) (t : Fin E.numTokens) (h : Fin E.hidden),
        combineOfGenS4State G f28.mem s (t, h) =
          ∑ d ∈ E.toDispatchParams.routing.dest s t,
            rankExpertContributionExt E expertFn s t d (fun h' => E.payloadH s t h') h ∧
        (E.numRanks ∣ E.numExperts →
          combineOfGenS4State G f28.mem s (t, h) =
            topkExpertEvalExt E expertFn s t (fun h' => E.payloadH s t h') h)) := by
  have hK22 := multiRankGenK22_correct E.toDispatchParams threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear
    l compat hLocal (fun _ => k22RowMajorAddrMap E.numRanks) k22Int32ValMap
    (fun _ q => k22RowMajorAddrMap_rank E.numRanks q) σ₀ hPerRankGenK22
  obtain ⟨s22, f22, r22, c22, d22⟩ := hK22.2.2.2.2.1
  have hPost22 := hK22.2.2.2.2.2.2 s22 f22 r22 c22
  have hEntry := genK22MultiRankPost_discharges_rowMajorInt32EntryForK23 E.toDispatchParams
    threads expertsPerSM ranksPerSM hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
    σ₀ hNR hPost22
  have hBridge := k22RowMajorInt32Entry_transport_discharges_memRoutedExtK23 E f22.mem hEntry
  let σ_k23 := transportStateUnderAddrValMap (k22RowMajorAddrMap E.numRanks) k22RegionValMapInv f22.mem
  obtain ⟨s23, f23, r23, c23, d23⟩ := memRoutedExtK23_completes E.numRanks E.numChannels E.numTokens σ_k23
  obtain ⟨hAfter23, -⟩ := hBridge.2.2.2.2.2 s23 f23 r23 c23
  obtain ⟨s25, f25, r25, c25, d25⟩ := memRoutedExtDispatch_completes E f23.mem hAfter23
  obtain ⟨s27, f27, r27, c27, d27⟩ :=
    repairedExtK27_completes E.numRanks E.numChannels E.numTokens (applyLocalExpertsExt E expertFn f25.mem)
  have hPost25 := (memRoutedExtDispatch_implementsAll E f23.mem hAfter23).2 s25 f25 r25 c25
  let G := genCombineParamsOfDispatch E E.toDispatchParams.routing
    k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel
  let back : Fin E.numRanks → RankTensor E.numRanks (Fin E.numTokens × Fin E.hidden) :=
    fun s' d i => rankExpertContributionExt E expertFn s' i.1 d (fun h' => E.payloadH s' i.1 h') i.2
  have hRL_exp := applyLocalExpertsExt_discharges_genRowLayoutS4_g6 E expertFn
    k28Cap k28Chunk numRedWarps hChunk hRedWarps (by omega) hSentinel f25.mem
    (fun d row s t h hRow => evalLocalExpertsExt_eq_of_memExtK25_g6 E expertFn f23.mem hPost25 d row s t hRow h)
  have hSH_exp : ∀ (s d : Fin E.numRanks) (t : Fin E.numTokens),
      (applyLocalExpertsExt E expertFn f25.mem).cell
        (VeriTile.Bench.TileScaleDeepEPV1.ParametricLink.chSendHeadAddr s.val t.val d.val) =
        .of .int (E.sendHeadVal (E.tokenChannel t) s t d) :=
    fun s d t =>
      (EndToEndMultiChannelChain.applyLocalExpertsExt_cell_ne_x E expertFn f25.mem _
        (by simp [VeriTile.Bench.TileScaleDeepEPV1.ParametricLink.chSendHeadAddr])).trans
      (hPost25.2.2.2.2.2.2.1 s d t)
  obtain ⟨hAN27, hRL27, hST27⟩ :=
    repairedExtK27_reset_discharges_genCombine_g6 E k28Cap k28Chunk numRedWarps
      hChunk hRedWarps (by omega) hSentinel back (applyLocalExpertsExt E expertFn f25.mem)
      hSH_exp hRL_exp r27 c27
  obtain ⟨s28, f28, r28, c28, d28⟩ :=
    generalCombineS4_completes G back (resetK28GeneralSharedMem f27.mem) hCap hAN27 hRL27 hST27
  have hChain := deepep_genK22_to_k23_and_chain_repaired E k28Cap k28Chunk numRedWarps
    hChunk hRedWarps (by omega) hSentinel expertFn threads expertsPerSM ranksPerSM
    hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe cfg hDL85 clearCfg hClear
    l compat hLocal σ₀ hNR hPerRankGenK22 r22 c22 r23 c23 r25 c25 r27 c27 r28 c28
  refine ⟨s22, f22, s23, f23, s25, f25, s27, f27, s28, f28,
    r22, c22, d22, hEntry, r23, c23, d23, r25, c25, d25, r27, c27, d27, r28, c28, d28,
    hChain.2.2.2.2.2.2.2.2.1, fun s t h => ?_⟩
  let order : Fin E.numRanks → Fin E.numTokens → ReduceOrder (Fin E.numRanks) :=
    fun s' t' => ReduceOrder.ofList (E.toDispatchParams.routing.dest s' t').toList
  have hCov : ∀ s' t', (order s' t').CoversOn (E.toDispatchParams.routing.dest s' t') := fun s' t' =>
    ⟨by simp only [order, ReduceOrder.leaves_ofList]; exact Finset.nodup_toList _,
     fun d => by simp only [order, ReduceOrder.leaves_ofList]; exact Finset.mem_toList⟩
  have hOut := hChain.2.2.2.2.2.2.2.2.2 order hCov s t h
  exact ⟨hOut.2.1, hOut.2.2⟩

end L0L1K23Bridge

/-! ## 4. Non-Vacuity Instantiation by Real Per-Rank `k22Launch` & Zero-Binder Concrete Witnesses -/

section ConcreteWitnesses

/-- Real per-rank `k22Launch L r cfg` satisfies `RankLocalLaunch r`. -/
theorem k22Launch_rankLocalLaunch (L : LayoutParams) (r : Rank) (cfg : K22BarrierCfg) :
    RankLocalLaunch r (k22Launch L r cfg) where
  start_rank a hst := by
    cases a with
    | thread c g tx =>
      rcases c with ⟨rk, pid⟩
      cases pid with
      | nil => simp [k22Launch] at hst
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp [k22Launch] at hst
        | nil =>
          cases g with
          | zero =>
            simp only [k22Launch] at hst
            split_ifs at hst with hc
            · exact hc.1
            · simp at hst
          | succ _ => simp [k22Launch] at hst
    | rank _ | cta _ | group _ _ => simp [k22Launch] at hst
  next_other a pc σ hne := by
    cases a with
    | thread c g tx =>
      rcases c with ⟨rk, pid⟩
      cases pid with
      | nil => rfl
      | cons bx xs =>
        cases xs with
        | cons _ _ => rfl
        | nil =>
          cases g with
          | zero =>
            have hne' : ¬ (rk = r ∧ bx < L.numSMs ∧ tx < L.threads) := fun h => hne h.1
            simp [k22Launch, if_neg hne']
          | succ _ => rfl
    | rank _ | cta _ | group _ _ => rfl
  cells_local σ₁ σ₂ p v _ := by
    refine ⟨rfl, fun q hq => by simp [k22Launch, canonicalCellWrites, DistState.putCell, Function.update_of_ne hq],
      fun _ => rfl, by simp [k22Launch, canonicalCellWrites, DistState.putCell]⟩
  seg_reads_rank _ _ _ _ _ hp := by simp [k22Launch, k22EmptySeg] at hp
  seg_writes_rank _ _ _ _ _ hp := by simp [k22Launch, k22EmptySeg] at hp
  seg_reads_agree _ _ _ _ _ _ := rfl
  seg_writes_agree _ _ _ _ _ _ := rfl
  seg_run_local _ _ σ₁ σ₂ m₁ _ hAgree hrun := by
    simp only [k22Launch, k22EmptySeg, Option.some.injEq] at hrun; subst hrun
    exact ⟨fun _ _ => rfl, fun _ _ => rfl, rfl, σ₂, rfl, hAgree⟩
  next_agree _ _ _ _ _ _ := rfl
  emit_rank a pc σ h t k ha hnx x hx := by
    cases a with
    | thread c g tx =>
      rcases c with ⟨rk, pid⟩
      cases pid with
      | nil => simp [k22Launch] at hnx
      | cons bx xs =>
        cases xs with
        | cons _ _ => simp [k22Launch] at hnx
        | nil =>
          cases g with
          | zero =>
            simp only [k22Launch] at hnx
            split_ifs at hnx with hcond
            · rcases hcond with ⟨rfl, -, -⟩
              have hEmit : t = [] ∧ x = h := by
                cases pc with
                | expStore _ | expBarArrive | expBarWait | expRedLoad _ _ | expGlobalStore _
                | rankShStore _ | rankBarArrive | rankBarWait | rankRedLoad _ _ | rankGlobalStore _ =>
                  simp only [k22Next, Next.emitGroup.injEq] at hnx
                  obtain ⟨rfl, rfl, -⟩ := hnx
                  exact ⟨rfl, by simpa using hx⟩
                | rankTokStore tokIdx col =>
                  simp only [k22Next] at hnx
                  split_ifs at hnx <;> simp only [Next.emitGroup.injEq] at hnx
                  all_goals (obtain ⟨rfl, rfl, -⟩ := hnx; exact ⟨rfl, by simpa using hx⟩)
                | done => simp [k22Next] at hnx
              rcases hEmit with ⟨rfl, rfl⟩
              cases pc with
              | expStore _ | rankShStore _ =>
                simp only [k22Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                refine ⟨rfl, (fun _ hc => by cases hc),
                  (fun ak p m hm => by simp [Event.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; rfl),
                  (fun b hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw)⟩
              | expBarArrive | rankBarArrive =>
                simp only [k22Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                refine ⟨rfl, (fun _ hc => by cases hc),
                  (fun ak p m hm => by simp [Event.accesses, Bump.accesses] at hm),
                  (fun b hb => by simp [Event.bump?] at hb; subst hb; exact ⟨rfl, trivial⟩),
                  (fun _ _ _ _ hw => by cases hw)⟩
              | expBarWait | rankBarWait =>
                simp only [k22Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                refine ⟨rfl, (fun _ hc => by cases hc),
                  (fun ak p m hm => by simp [Event.accesses] at hm),
                  (fun b hb => by simp [Event.bump?] at hb),
                  (fun _ _ _ _ hw => by cases hw; rfl)⟩
              | expRedLoad _ _ | rankRedLoad _ _ =>
                simp only [k22Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                refine ⟨rfl, (fun _ hc => by cases hc),
                  (fun ak p m hm => by simp [Event.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; rfl),
                  (fun b hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw)⟩
              | expGlobalStore _ | rankGlobalStore _ =>
                simp only [k22Next, Next.emitGroup.injEq] at hnx; obtain ⟨rfl, -, -⟩ := hnx
                refine ⟨rfl, (fun _ hc => by cases hc),
                  (fun ak p m hm => by simp [Event.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; rfl),
                  (fun b hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw)⟩
              | rankTokStore _ _ =>
                simp only [k22Next] at hnx
                split_ifs at hnx <;> simp only [Next.emitGroup.injEq] at hnx
                all_goals (obtain ⟨rfl, -, -⟩ := hnx; refine ⟨rfl, (fun _ hc => by cases hc),
                  (fun ak p m hm => by simp [Event.accesses] at hm; rcases hm with ⟨-, rfl, -⟩; rfl),
                  (fun b hb => by simp [Event.bump?] at hb), (fun _ _ _ _ hw => by cases hw)⟩)
              | done => simp [k22Next] at hnx
          | succ _ => simp [k22Launch] at hnx
    | rank _ | cta _ | group _ _ => simp [k22Launch] at hnx

/-- Real per-rank `k22Launch` family satisfies `MultiRankCompat`. -/
noncomputable def k22Launch_multiRankCompat (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads)
    (cfg : K22BarrierCfg) :
    MultiRankCompat P.numRanks (fun r : Fin P.numRanks =>
      k22Launch (k22RankLayout P r threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) r.val cfg) where
  symm _ := Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster c :=
    match c with
    | .phase ⟨rk, [bx]⟩ 0 =>
      if hr : rk < P.numRanks then
        let L := k22RankLayout P ⟨rk, hr⟩ threads expertsPerSM ranksPerSM
          hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
        if bx < L.smBegin then some (ctaRoster L rk bx) else none
      else none
    | .phase ⟨rk, [bx]⟩ 1 =>
      if hr : rk < P.numRanks then
        let L := k22RankLayout P ⟨rk, hr⟩ threads expertsPerSM ranksPerSM
          hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe
        if L.smBegin ≤ bx ∧ bx < L.numSMs then some (ctaRoster L rk bx) else none
      else none
    | _ => none
  cells := canonicalCellWrites
  symm_eq _ := rfl
  reach_eq _ := rfl
  gridRank_eq _ := rfl
  abstractInitial_eq _ _ _ := rfl
  roster_eq r c hc := by
    cases c with
    | word _ => rfl
    | rendezvous _ => simp [counterRank] at hc
    | delivered _ => rfl
    | phase cta id =>
      rcases cta with ⟨rk, pid⟩
      simp only [counterRank, Option.some.injEq] at hc
      subst hc
      cases pid with
      | nil => rfl
      | cons bx xs =>
        cases xs with
        | cons _ _ => rfl
        | nil =>
          cases id with
          | zero => simp [k22Launch, r.isLt]
          | succ id' =>
            cases id' with
            | zero => simp [k22Launch, r.isLt]
            | succ _ => rfl
  cells_eq _ := rfl

/-- Real per-rank `k22Launch` inhabits `GenK22CorrectOf` (with `φ = id, ψ = id`), proving that the
named per-rank premise `GenK22CorrectOf` is satisfiable on real K22 launches. -/
theorem k22Launch_satisfies_genK22CorrectOf (L : LayoutParams) (r : Rank)
    (cfg : K22BarrierCfg) (clearCfg : K22ClearCfg) (σ₀ : DistState) :
    GenK22CorrectOf (k22Launch L r cfg) L r cfg clearCfg id id σ₀ := by
  intro hDL85 _
  have hC := k22_correct L r cfg hDL85 {} dl85ClearOrdering_satisfiable σ₀
  refine ⟨hC.2.1, hC.2.2.1, hC.2.2.2.1, hC.2.2.2.2.1, ⟨hC.2.2.2.2.2.1, fun sched f run comp => ?_⟩⟩
  have hP := hC.2.2.2.2.2.2 sched f run comp
  exact ⟨hP.1, hP.2.1, hP.2.2.1, fun p hnot => Or.inl (hP.2.2.2 p (fun hwr => hnot p hwr rfl))⟩

/-- Helper constructing a concrete `K22RowMajorInt32EntryForK23` state directly on `σ₀` (representing
the output of a generated K22 launch writing `.of .int (Int.ofNat ...)` and row-major `t * N + d`). -/
noncomputable def mkGenK22OutputState (P : DispatchParams) (σ₀ : DistState) : DistState where
  numRanks := P.numRanks
  cell p :=
    match p.space with
    | .global s =>
      if hs : s < P.numRanks then
        if p.region.name = "num_tokens_per_rank" then
          if hd : p.offset < P.numRanks then
            .of .int (Int.ofNat (P.routeLen ⟨s, hs⟩ ⟨p.offset, hd⟩))
          else σ₀.cell p
        else if p.region.name = "num_tokens_per_expert" then
          if he : p.offset < P.numExperts then
            .of .int (Int.ofNat (dispatchExpertRouteLen P ⟨s, hs⟩ ⟨p.offset, he⟩))
          else σ₀.cell p
        else if p.region.name = "is_token_in_rank" then
          if ht : p.offset / P.numRanks < P.numTokens then
            .of .bool (P.tokenToRank ⟨s, hs⟩ ⟨p.offset / P.numRanks, ht⟩
              ⟨p.offset % P.numRanks, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) hs)⟩)
          else σ₀.cell p
        else σ₀.cell p
      else σ₀.cell p
    | _ => σ₀.cell p
  context := σ₀.context

theorem mkGenK22OutputState_satisfies_entry (P : DispatchParams) (σ₀ : DistState) :
    K22RowMajorInt32EntryForK23 P (mkGenK22OutputState P σ₀) := by
  refine ⟨rfl, ?_, ?_, ?_⟩
  · intro s e
    simp [mkGenK22OutputState, numTokensPerExpertAddr, s.isLt, e.isLt]
  · intro s d
    simp [mkGenK22OutputState, numTokensPerRankAddr, s.isLt, d.isLt]
  · intro s t d
    have hN : 0 < P.numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt
    have hDiv : (t.val * P.numRanks + d.val) / P.numRanks = t.val := by
      rw [Nat.mul_comm, Nat.mul_add_div hN, Nat.div_eq_of_lt d.isLt, Nat.add_zero]
    have hMod : (t.val * P.numRanks + d.val) % P.numRanks = d.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt d.isLt]
    simp [mkGenK22OutputState, rowMajorIsTokenInRankAddr, s.isLt, hDiv, hMod, t.isLt]

/-! ### 4.1 Minimal Reference Row-Major/Int32 K22 Launch (Non-Vacuity at `(k22RowMajorAddrMap, k22Int32ValMap)`) -/

/-- Ordered list of global output writes performed by the minimal reference row-major/int32 K22
launch on rank `rank`: `.of .int` counts on `num_tokens_per_expert` and `num_tokens_per_rank`, and
`.of .bool` flags at row-major offset `t * L.numRanks + d` on `is_token_in_rank`. -/
private noncomputable def k22RowMajorInt32Stores (L : LayoutParams) (rank : Rank) :
    List (Addr × MemCell) :=
  (List.finRange L.numExperts).map (fun e =>
    (numTokensPerExpertAddr rank e.val, .of .int (Int.ofNat (L.specNumTokensPerExpert e)))) ++
  (List.finRange L.numRanks).map (fun d =>
    (numTokensPerRankAddr rank d.val, .of .int (Int.ofNat (L.specNumTokensPerRank d)))) ++
  ((List.finRange L.numTokens).flatMap (fun t =>
    (List.finRange L.numRanks).map (fun d =>
      (rowMajorIsTokenInRankAddr L.numRanks rank t.val d.val, .of .bool (L.specIsTokenInRank t d)))))

private def applyStores (σ : DistState) (xs : List (Addr × MemCell)) : DistState :=
  xs.foldl (fun s pv => canonicalCellWrites.put s pv.1 pv.2) σ

private theorem applyStores_append (σ : DistState) (xs ys : List (Addr × MemCell)) :
    applyStores σ (xs ++ ys) = applyStores (applyStores σ xs) ys := by
  simp [applyStores, List.foldl_append]

private theorem applyStores_cell_of_not_mem (σ : DistState) (xs : List (Addr × MemCell))
    (p : Addr) (hNot : ∀ v, (p, v) ∉ xs) :
    (applyStores σ xs).cell p = σ.cell p := by
  induction xs generalizing σ with
  | nil => rfl
  | cons pv rest ih =>
    have hne : p ≠ pv.1 := fun heq => hNot pv.2 (by rw [heq]; exact List.mem_cons_self)
    have hNotRest : ∀ v, (p, v) ∉ rest := fun v hv => hNot v (List.mem_cons_of_mem _ hv)
    have h1 := ih (canonicalCellWrites.put σ pv.1 pv.2) hNotRest
    have h2 : (canonicalCellWrites.put σ pv.1 pv.2).cell p = σ.cell p := by
      simp [canonicalCellWrites, DistState.putCell, hne]
    exact h1.trans h2

private theorem applyStores_cell_of_mem (σ : DistState) (xs : List (Addr × MemCell))
    (hUniq : ∀ pv₁ ∈ xs, ∀ pv₂ ∈ xs, pv₁.1 = pv₂.1 → pv₁.2 = pv₂.2)
    {p : Addr} {v : MemCell} (hMem : (p, v) ∈ xs) :
    (applyStores σ xs).cell p = v := by
  induction xs generalizing σ with
  | nil => cases hMem
  | cons pv rest ih =>
    have hUniqRest : ∀ a ∈ rest, ∀ b ∈ rest, a.1 = b.1 → a.2 = b.2 :=
      fun a ha b hb => hUniq a (List.mem_cons_of_mem _ ha) b (List.mem_cons_of_mem _ hb)
    rcases List.mem_cons.mp hMem with hEq | hInRest
    · subst hEq
      by_cases hLater : ∃ v', (p, v') ∈ rest
      · obtain ⟨v', hv'⟩ := hLater
        have hvEq : v = v' :=
          hUniq (p, v) List.mem_cons_self (p, v') (List.mem_cons_of_mem _ hv') rfl
        subst hvEq
        exact ih (canonicalCellWrites.put σ p v) hUniqRest hv'
      · push Not at hLater
        have hKeep := applyStores_cell_of_not_mem (canonicalCellWrites.put σ p v) rest p hLater
        have hPut : (canonicalCellWrites.put σ p v).cell p = v := by
          simp [canonicalCellWrites, DistState.putCell]
        exact hKeep.trans hPut
    · exact ih (canonicalCellWrites.put σ pv.1 pv.2) hUniqRest hInRest

private theorem k22RowMajorInt32Stores_space (L : LayoutParams) (rank : Rank)
    {pv : Addr × MemCell} (hMem : pv ∈ k22RowMajorInt32Stores L rank) :
    pv.1.space = .global rank := by
  unfold k22RowMajorInt32Stores at hMem
  rcases List.mem_append.mp hMem with h12 | h3
  · rcases List.mem_append.mp h12 with h1 | h2
    · obtain ⟨e, -, rfl⟩ := List.mem_map.mp h1; rfl
    · obtain ⟨d, -, rfl⟩ := List.mem_map.mp h2; rfl
  · obtain ⟨t, -, ht⟩ := List.mem_flatMap.mp h3
    obtain ⟨d, -, rfl⟩ := List.mem_map.mp ht; rfl

private theorem k22RowMajorInt32Stores_written (L : LayoutParams) (rank : Rank)
    {pv : Addr × MemCell} (hMem : pv ∈ k22RowMajorInt32Stores L rank) :
    ∃ q, IsK22WrittenAddr L rank q ∧ pv.1 = k22RowMajorAddrMap L.numRanks q := by
  unfold k22RowMajorInt32Stores at hMem
  rcases List.mem_append.mp hMem with h12 | h3
  · rcases List.mem_append.mp h12 with h1 | h2
    · obtain ⟨e, -, rfl⟩ := List.mem_map.mp h1
      exact ⟨numTokensPerExpertAddr rank e.val, Or.inr (Or.inr (Or.inl ⟨e.val, e.isLt, rfl⟩)),
        by simp [k22RowMajorAddrMap, numTokensPerExpertAddr]⟩
    · obtain ⟨d, -, rfl⟩ := List.mem_map.mp h2
      exact ⟨numTokensPerRankAddr rank d.val, Or.inr (Or.inr (Or.inr (Or.inl ⟨d.val, d.isLt, rfl⟩))),
        by simp [k22RowMajorAddrMap, numTokensPerRankAddr]⟩
  · obtain ⟨t, -, ht⟩ := List.mem_flatMap.mp h3
    obtain ⟨d, -, rfl⟩ := List.mem_map.mp ht
    have hTail : (∃ r, r < L.numRanks ∧ isTokenInRankAddr rank t.val d.val = numTokensPerRankAddr rank r) ∨
        (∃ t' r, t' < L.numTokens ∧ r < L.numRanks ∧
          isTokenInRankAddr rank t.val d.val = isTokenInRankAddr rank t' r) :=
      Or.inr ⟨t.val, d.val, t.isLt, d.isLt, rfl⟩
    exact ⟨isTokenInRankAddr rank t.val d.val, Or.inr (Or.inr (Or.inr hTail)),
      (k22RowMajorAddrMap_isTokenInRank L.numRanks rank t.val d.val).symm⟩

private theorem k22RowMajorInt32Stores_unique (L : LayoutParams) (rank : Rank) :
    ∀ pv₁ ∈ k22RowMajorInt32Stores L rank, ∀ pv₂ ∈ k22RowMajorInt32Stores L rank,
      pv₁.1 = pv₂.1 → pv₁.2 = pv₂.2 := by
  intro pv₁ h1 pv₂ h2 hAddr
  unfold k22RowMajorInt32Stores at h1 h2
  rcases List.mem_append.mp h1 with h1ab | h1c
  · rcases List.mem_append.mp h1ab with h1a | h1b
    · obtain ⟨e₁, -, rfl⟩ := List.mem_map.mp h1a
      rcases List.mem_append.mp h2 with h2ab | h2c
      · rcases List.mem_append.mp h2ab with h2a | h2b
        · obtain ⟨e₂, -, rfl⟩ := List.mem_map.mp h2a
          have hOff : e₁.val = e₂.val := by simpa [numTokensPerExpertAddr] using congrArg Addr.offset hAddr
          cases Fin.ext hOff; rfl
        · obtain ⟨d₂, -, rfl⟩ := List.mem_map.mp h2b
          have hReg := congrArg (fun a : Addr => a.region.name) hAddr
          simp [numTokensPerExpertAddr, numTokensPerRankAddr] at hReg
      · obtain ⟨t₂, -, ht₂⟩ := List.mem_flatMap.mp h2c
        obtain ⟨d₂, -, rfl⟩ := List.mem_map.mp ht₂
        have hReg := congrArg (fun a : Addr => a.region.name) hAddr
        simp [numTokensPerExpertAddr, rowMajorIsTokenInRankAddr] at hReg
    · obtain ⟨d₁, -, rfl⟩ := List.mem_map.mp h1b
      rcases List.mem_append.mp h2 with h2ab | h2c
      · rcases List.mem_append.mp h2ab with h2a | h2b
        · obtain ⟨e₂, -, rfl⟩ := List.mem_map.mp h2a
          have hReg := congrArg (fun a : Addr => a.region.name) hAddr
          simp [numTokensPerRankAddr, numTokensPerExpertAddr] at hReg
        · obtain ⟨d₂, -, rfl⟩ := List.mem_map.mp h2b
          have hOff : d₁.val = d₂.val := by simpa [numTokensPerRankAddr] using congrArg Addr.offset hAddr
          cases Fin.ext hOff; rfl
      · obtain ⟨t₂, -, ht₂⟩ := List.mem_flatMap.mp h2c
        obtain ⟨d₂, -, rfl⟩ := List.mem_map.mp ht₂
        have hReg := congrArg (fun a : Addr => a.region.name) hAddr
        simp [numTokensPerRankAddr, rowMajorIsTokenInRankAddr] at hReg
  · obtain ⟨t₁, -, ht₁⟩ := List.mem_flatMap.mp h1c
    obtain ⟨d₁, -, rfl⟩ := List.mem_map.mp ht₁
    rcases List.mem_append.mp h2 with h2ab | h2c
    · rcases List.mem_append.mp h2ab with h2a | h2b
      · obtain ⟨e₂, -, rfl⟩ := List.mem_map.mp h2a
        have hReg := congrArg (fun a : Addr => a.region.name) hAddr
        simp [rowMajorIsTokenInRankAddr, numTokensPerExpertAddr] at hReg
      · obtain ⟨d₂, -, rfl⟩ := List.mem_map.mp h2b
        have hReg := congrArg (fun a : Addr => a.region.name) hAddr
        simp [rowMajorIsTokenInRankAddr, numTokensPerRankAddr] at hReg
    · obtain ⟨t₂, -, ht₂⟩ := List.mem_flatMap.mp h2c
      obtain ⟨d₂, -, rfl⟩ := List.mem_map.mp ht₂
      have hOff : t₁.val * L.numRanks + d₁.val = t₂.val * L.numRanks + d₂.val := by
        simpa [rowMajorIsTokenInRankAddr] using congrArg Addr.offset hAddr
      have hN : 0 < L.numRanks := Nat.lt_of_le_of_lt (Nat.zero_le _) d₁.isLt
      have htEq : t₁.val = t₂.val := by
        have h1d : (t₁.val * L.numRanks + d₁.val) / L.numRanks = t₁.val := by
          rw [Nat.mul_comm, Nat.mul_add_div hN, Nat.div_eq_of_lt d₁.isLt, Nat.add_zero]
        have h2d : (t₂.val * L.numRanks + d₂.val) / L.numRanks = t₂.val := by
          rw [Nat.mul_comm, Nat.mul_add_div hN, Nat.div_eq_of_lt d₂.isLt, Nat.add_zero]
        rw [← h1d, ← h2d, hOff]
      have hdEq : d₁.val = d₂.val := by
        have h1m : (t₁.val * L.numRanks + d₁.val) % L.numRanks = d₁.val := by
          rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt d₁.isLt]
        have h2m : (t₂.val * L.numRanks + d₂.val) % L.numRanks = d₂.val := by
          rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt d₂.isLt]
        rw [← h1m, ← h2m, hOff]
      cases Fin.ext htEq; cases Fin.ext hdEq; rfl

/-- Minimal reference rank-local S4 launch on rank `rank` writing K22's global outputs at the
row-major/int32 layout (`k22RowMajorAddrMap L.numRanks`, `k22Int32ValMap`). Used solely to prove
non-vacuity of `RankLocalLaunch`, `MultiRankCompat`, `GenK22CorrectOf`, and
`deepep_genK22_to_k23_and_chain_completes` at those maps; instantiating the same premises for
`#2833`'s generated `genLaunchC` remains open. -/
noncomputable def k22RowMajorInt32Launch (L : LayoutParams) (rank : Rank) : Launch Nat where
  program a :=
    if a = .rank rank then
      { segment := fun _ => k22EmptySeg (.rank rank)
        next := fun pc _ =>
          match (k22RowMajorInt32Stores L rank)[pc]? with
          | some (p, v) =>
            .emitGroup ⟨.rank rank, .access .store p .plain, .store v⟩ [] (fun _ => pc + 1)
          | none => .finish }
    else idleAgentProgram Nat a
  start a := if a = .rank rank then some 0 else none
  symm _ := Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites

private theorem emptySeg_footprintSound (a : Agent) :
    ({ agent := a, run := some, reads := fun _ => ∅, writes := fun _ => ∅ } : Segment).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ _ h := by cases h; exact ⟨⟨σ.view a, (σ.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  reads_determine _ σ₂ _ hLoc := ⟨rfl, rfl, fun _ h => by cases h; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hLoc⟩⟩

private def k22RefInv (L : LayoutParams) (rank : Rank) (σ₀ : DistState) (f : Config Nat) : Prop :=
  let stores := k22RowMajorInt32Stores L rank
  f.pending = [] ∧
  (∀ o ∈ f.history,
    o.program? = some (.rank rank) ∧
    o.owner = .rank rank ∧
    (∀ a tr, o.event? ≠ some (a, .initiate tr)) ∧
    (∀ a e b, o.event? = some (a, e) → e.bump? ≠ some b) ∧
    (∀ a c cmp n m, o.event? ≠ some (a, .wait c cmp n m))) ∧
  (∀ a, a ≠ .rank rank → f.pc a = none) ∧
  ∃ k ≤ stores.length,
    f.mem = applyStores σ₀ (stores.take k) ∧
    (f.pc (.rank rank) = some (.ready k) ∨
     (∃ hk : k < stores.length,
       f.pc (.rank rank) = some (.waiting
         ⟨.rank rank, .access .store (stores[k]'hk).1 .plain, .store (stores[k]'hk).2⟩
         [] (fun _ => k + 1))) ∨
     (k = stores.length ∧ f.pc (.rank rank) = none))

private theorem k22RowMajorInt32Launch_inv (L : LayoutParams) (rank : Rank) (σ₀ : DistState)
    {sched : Schedule} {f : Config Nat}
    (hRun : Run (k22RowMajorInt32Launch L rank) ((k22RowMajorInt32Launch L rank).initial σ₀) sched f) :
    k22RefInv L rank σ₀ f := by
  refine Run.induction_snoc (k22RefInv L rank σ₀) ?_ ?_ hRun
  · refine ⟨rfl, (fun _ h => by cases h),
      (fun a ha => by simp [Launch.initial, k22RowMajorInt32Launch, ha]),
      0, Nat.zero_le _, rfl, Or.inl (by simp [Launch.initial, k22RowMajorInt32Launch])⟩
  · intro _ st0 st1 _ _ ⟨hPend, hHist, hOther, k, hkLe, hMem, hPC⟩ mv
    cases mv with
    | @segment a pc seg mem atPC hcode _ _ hsucc =>
      have haEq : a = .rank rank := by
        by_contra hne; rw [hOther a hne] at atPC; cases atPC
      subst haEq
      have hpcEq : pc = k := by
        rcases hPC with hR | ⟨_, hW⟩ | ⟨_, hN⟩
        · rw [hR] at atPC; injection atPC with h1; injection h1 with h2; exact h2.symm
        · rw [hW] at atPC; cases atPC
        · rw [hN] at atPC; cases atPC
      rcases hpcEq with rfl
      have hMemEq : mem = st0.mem := by
        simp only [k22RowMajorInt32Launch, ↓reduceIte, k22EmptySeg] at hcode
        rw [hcode] at hsucc; injection hsucc with h1; exact h1.symm
      subst hMemEq
      refine ⟨hPend, ?_, ?_, pc, hkLe, hMem, ?_⟩
      · intro o ho
        rcases List.mem_append.mp ho with h1 | h2
        · exact hHist o h1
        · simp only [List.mem_singleton] at h2; subst h2
          exact ⟨rfl, rfl, (fun _ _ h => by cases h), (fun _ _ _ h => by cases h), (fun _ _ _ _ _ h => by cases h)⟩
      · intro b hb
        simp only [Function.update_of_ne hb]; exact hOther b hb
      · by_cases hkLt : pc < (k22RowMajorInt32Stores L rank).length
        · right; left
          refine ⟨hkLt, ?_⟩
          simp only [Function.update_self, k22RowMajorInt32Launch, ↓reduceIte,
            List.getElem?_eq_getElem hkLt, Next.cursor]
          rfl
        · right; right
          have hkEq : pc = (k22RowMajorInt32Stores L rank).length :=
            Nat.le_antisymm hkLe (Nat.not_lt.mp hkLt)
          refine ⟨hkEq, ?_⟩
          simp only [Function.update_self, k22RowMajorInt32Launch, ↓reduceIte,
            List.getElem?_eq_none (Nat.le_of_eq hkEq.symm), Next.cursor]
    | @fire a h t cont final vals atPC _ hFG =>
      have haEq : a = .rank rank := by
        by_contra hne; rw [hOther a hne] at atPC; cases atPC
      subst haEq
      have hWait : ∃ hk : k < (k22RowMajorInt32Stores L rank).length,
          h = ⟨.rank rank, .access .store ((k22RowMajorInt32Stores L rank)[k]'hk).1 .plain,
            .store ((k22RowMajorInt32Stores L rank)[k]'hk).2⟩ ∧
          t = [] ∧ cont = fun _ => k + 1 := by
        rcases hPC with hR | ⟨hk, hW⟩ | ⟨_, hN⟩
        · rw [hR] at atPC; cases atPC
        · rw [hW] at atPC; injection atPC with h1; injection h1 with h2 h3 h4
          exact ⟨hk, h2.symm, h3.symm, h4.symm⟩
        · rw [hN] at atPC; cases atPC
      obtain ⟨hk, rfl, rfl, rfl⟩ := hWait
      cases hFG with
      | cons _ _ _ hFire hRest =>
        cases hRest with
        | nil _ =>
          cases hFire with
          | store _ _ _ _ =>
            refine ⟨hPend, ?_, ?_, k + 1, Nat.succ_le_of_lt hk, ?_, Or.inl (by simp)⟩
            · intro o ho
              rcases List.mem_append.mp ho with h1 | h2
              · exact hHist o h1
              · simp only [List.mem_singleton] at h2; subst h2
                exact ⟨rfl, rfl,
                  (fun _ _ he => by simp [Occurrence.event?] at he),
                  (fun _ _ _ he hb => by
                    simp only [Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at he
                    rcases he with ⟨-, rfl⟩; simp [Event.bump?] at hb),
                  (fun _ _ _ _ _ he => by simp [Occurrence.event?] at he)⟩
            · intro b hb
              simp only [Function.update_of_ne hb]; exact hOther b hb
            · change canonicalCellWrites.put st0.mem ((k22RowMajorInt32Stores L rank)[k]'hk).1
                ((k22RowMajorInt32Stores L rank)[k]'hk).2 =
                applyStores σ₀ ((k22RowMajorInt32Stores L rank).take (k + 1))
              rw [hMem, List.take_succ_eq_append_getElem hk, applyStores_append]
              rfl
    | deliver hout _ _ _ _ _ _ =>
      rw [hPend] at hout; simp at hout

private theorem k22RowMajorInt32Launch_soundLaunch (L : LayoutParams) (rank : Rank) :
    SoundLaunch (k22RowMajorInt32Launch L rank) where
  localNext a pc _ _ _ _ := by
    simp only [k22RowMajorInt32Launch]
    split_ifs <;> rfl
  footprints a pc := by
    simp only [k22RowMajorInt32Launch]
    split_ifs
    · exact emptySeg_footprintSound (.rank rank)
    · exact emptySeg_footprintSound a
  pidLength a c hStart hCta := by
    simp only [k22RowMajorInt32Launch] at hStart
    split_ifs at hStart with ha
    · subst ha; simp [Agent.cta?] at hCta
    · simp at hStart
  groups a pc s h t k hnx := by
    simp only [k22RowMajorInt32Launch] at hnx
    split_ifs at hnx with ha
    · subst ha
      dsimp only at hnx
      cases hm : (k22RowMajorInt32Stores L rank)[pc]? with
      | none => simp [hm] at hnx
      | some pv =>
        simp only [hm, Next.emitGroup.injEq] at hnx
        obtain ⟨rfl, rfl, -⟩ := hnx
        exact ⟨Or.inl rfl, fun x hx => by
          have hx' : x = _ := List.mem_singleton.mp hx
          subst hx'; exact rfl⟩
    · simp [idleAgentProgram] at hnx
  nestedPath σ₀ sched f hRun x hx y hy a _ _ := by
    have hInv := k22RowMajorInt32Launch_inv L rank σ₀ hRun
    rw [(hInv.2.1 x hx).2.1, (hInv.2.1 y hy).2.1]
    exact Or.inl rfl
  uniqueThreadPath σ₀ sched f hRun x hx _ _ _ _ _ hOwn := by
    have hInv := k22RowMajorInt32Launch_inv L rank σ₀ hRun
    rw [(hInv.2.1 x hx).2.1] at hOwn; cases hOwn
  rosters σ₀ sched f hRun pre x post hSplit c _ := by
    have hInv := k22RowMajorInt32Launch_inv L rank σ₀ hRun
    have hxMem : x ∈ f.trace := by rw [hSplit]; simp
    obtain ⟨o, hoMem, hoEv⟩ := List.mem_filterMap.mp hxMem
    have ho := hInv.2.1 o hoMem
    refine ⟨fun b hb _ => False.elim (ho.2.2.2.1 x.1 x.2 b hoEv hb),
      fun cmp n m _ hw _ => False.elim (ho.2.2.2.2 x.1 c cmp n m (by rw [← hw]; exact hoEv))⟩

private theorem k22RowMajorInt32Launch_step_ready (L : LayoutParams) (rank : Rank)
    (f : Config Nat) {k : Nat} (hR : f.pc (.rank rank) = some (.ready k)) :
    step (k22RowMajorInt32Launch L rank) f (.agent (.rank rank))
      { f with
        history := f.history ++ [Occurrence.segment (.rank rank) ∅ ∅]
        pc := Function.update f.pc (.rank rank)
          (((k22RowMajorInt32Launch L rank).program (.rank rank) |>.next k f.mem).cursor) } := by
  have hcode : k22EmptySeg (.rank rank) = ((k22RowMajorInt32Launch L rank).program (.rank rank)).segment k := by
    simp [k22RowMajorInt32Launch]
  have hRaw := step.segment (l := k22RowMajorInt32Launch L rank) (s := f) (a := .rank rank) (pc := k)
    (seg := k22EmptySeg (.rank rank)) (mem := f.mem) hR hcode rfl
    (fun _ hp => by simp [k22EmptySeg] at hp) rfl
  simpa [k22EmptySeg] using hRaw

private theorem k22RowMajorInt32Launch_step_wait (L : LayoutParams) (rank : Rank) (σ₀ : DistState)
    (f : Config Nat) (hInv : k22RefInv L rank σ₀ f) {k : Nat}
    (hk : k < (k22RowMajorInt32Stores L rank).length)
    (hW : f.pc (.rank rank) = some (.waiting
      ⟨.rank rank, .access .store ((k22RowMajorInt32Stores L rank)[k]'hk).1 .plain,
        .store ((k22RowMajorInt32Stores L rank)[k]'hk).2⟩ [] (fun _ => k + 1))) :
    let em : Emission := ⟨.rank rank, .access .store ((k22RowMajorInt32Stores L rank)[k]'hk).1 .plain,
      .store ((k22RowMajorInt32Stores L rank)[k]'hk).2⟩
    step (k22RowMajorInt32Launch L rank) f (.agent (.rank rank))
      { f with
        mem := canonicalCellWrites.put f.mem ((k22RowMajorInt32Stores L rank)[k]'hk).1
          ((k22RowMajorInt32Stores L rank)[k]'hk).2
        history := f.history ++ [Occurrence.issued (.rank rank) em]
        pc := Function.update f.pc (.rank rank) (some (.ready (k + 1))) } := by
  intro em
  have hPend := hInv.1
  have hHist := hInv.2.1
  have hNoInit : NoInitiateHist f.history := fun o ho ag tr heq => (hHist o ho).2.2.1 ag tr heq
  let f2 : Config Nat := { f with
    mem := canonicalCellWrites.put f.mem ((k22RowMajorInt32Stores L rank)[k]'hk).1
      ((k22RowMajorInt32Stores L rank)[k]'hk).2
    history := f.history ++ [Occurrence.issued (.rank rank) em]
    pc := Function.update f.pc (.rank rank) (some (.ready (k + 1))) }
  have hFG : FireGroup (k22RowMajorInt32Launch L rank) (.rank rank) f.toMachine [em] f2.toMachine [none] := by
    refine FireGroup.cons ?_ ?_ (not_pendingFence_of_nil (s := f.toMachine) hPend _) (Fire.store _ _ _ _) (.nil _)
    · intro kind p mode hm
      simp only [em, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      rcases hm with ⟨rfl, rfl, rfl⟩
      have hSp := k22RowMajorInt32Stores_space L rank (List.getElem_mem hk)
      simp [em, AccessibleAt, Accessible, Agent.rankOf, hSp]
    · intro _ p _ _; exact not_inFlight_of_noInitiate hNoInit p
  exact step.fire hW (fun x hx => by
    have hx' : x = em := List.mem_singleton.mp hx; subst hx'; rfl) hFG

private theorem k22RowMajorInt32Launch_canComplete_from (L : LayoutParams) (rank : Rank)
    (σ₀ : DistState) :
    ∀ n (f : Config Nat), k22RefInv L rank σ₀ f →
      (∀ k, f.pc (.rank rank) = some (.ready k) → (k22RowMajorInt32Stores L rank).length - k ≤ n) →
      (∀ k (_ : k < (k22RowMajorInt32Stores L rank).length) em cont,
        f.pc (.rank rank) = some (.waiting em [] cont) →
        (k22RowMajorInt32Stores L rank).length - k ≤ n) →
      ∃ sched final, Run (k22RowMajorInt32Launch L rank) f sched final ∧ Complete final := by
  intro n
  induction n with
  | zero =>
    intro f hInv hReady hWait
    obtain ⟨hPend, _, hOther, k, hkLe, _, hPC⟩ := hInv
    rcases hPC with hR | ⟨hk, hW⟩ | ⟨_, hN⟩
    · have hkGe : (k22RowMajorInt32Stores L rank).length ≤ k :=
        Nat.sub_eq_zero_iff_le.mp (Nat.le_zero.mp (hReady k hR))
      have hkEq : k = (k22RowMajorInt32Stores L rank).length := Nat.le_antisymm hkLe hkGe
      subst hkEq
      have hStep := k22RowMajorInt32Launch_step_ready L rank f hR
      refine ⟨[.agent (.rank rank)], _, .cons hStep (.nil _), ⟨fun a => ?_, fun o ho => by rw [hPend] at ho; cases ho⟩⟩
      by_cases ha : a = .rank rank
      · subst ha
        simp [k22RowMajorInt32Launch, Next.cursor]
      · simp only [Function.update_of_ne ha]; exact hOther a ha
    · have hB := hWait k hk _ _ hW; omega
    · refine ⟨[], f, .nil _, ⟨fun a => ?_, fun o ho => by rw [hPend] at ho; cases ho⟩⟩
      by_cases ha : a = .rank rank
      · subst ha; exact hN
      · exact hOther a ha
  | succ n' ih =>
    intro f hInv hReady hWait
    obtain ⟨hPend, hHist, hOther, k, hkLe, hMem, hPC⟩ := hInv
    rcases hPC with hR | ⟨hk, hW⟩ | ⟨_, hN⟩
    · by_cases hkLt : k < (k22RowMajorInt32Stores L rank).length
      · have hStep1 := k22RowMajorInt32Launch_step_ready L rank f hR
        let em : Emission := ⟨.rank rank, .access .store ((k22RowMajorInt32Stores L rank)[k]'hkLt).1 .plain,
          .store ((k22RowMajorInt32Stores L rank)[k]'hkLt).2⟩
        let f1 : Config Nat := { f with
          history := f.history ++ [Occurrence.segment (.rank rank) ∅ ∅]
          pc := Function.update f.pc (.rank rank)
            (((k22RowMajorInt32Launch L rank).program (.rank rank) |>.next k f.mem).cursor) }
        have hW1 : f1.pc (.rank rank) = some (.waiting em [] (fun _ => k + 1)) := by
          simp [f1, em, k22RowMajorInt32Launch, List.getElem?_eq_getElem hkLt, Next.cursor]
        have hInv1 : k22RefInv L rank σ₀ f1 := by
          refine ⟨hPend, ?_, (fun a ha => by simp [f1, Function.update_of_ne ha]; exact hOther a ha),
            k, hkLe, hMem, Or.inr (Or.inl ⟨hkLt, hW1⟩)⟩
          intro o ho
          rcases List.mem_append.mp ho with h1 | h2
          · exact hHist o h1
          · simp only [List.mem_singleton] at h2; subst h2
            exact ⟨rfl, rfl, (fun _ _ h => by cases h), (fun _ _ _ h => by cases h), (fun _ _ _ _ _ h => by cases h)⟩
        have hStep2 := k22RowMajorInt32Launch_step_wait L rank σ₀ f1 hInv1 hkLt hW1
        let f2 : Config Nat := { f1 with
          mem := canonicalCellWrites.put f1.mem ((k22RowMajorInt32Stores L rank)[k]'hkLt).1
            ((k22RowMajorInt32Stores L rank)[k]'hkLt).2
          history := f1.history ++ [Occurrence.issued (.rank rank) em]
          pc := Function.update f1.pc (.rank rank) (some (.ready (k + 1))) }
        have hInv2 : k22RefInv L rank σ₀ f2 := by
          refine ⟨hPend, ?_, (fun a ha => by simp [f2, f1, Function.update_of_ne ha]; exact hOther a ha),
            k + 1, Nat.succ_le_of_lt hkLt, ?_, Or.inl (by simp [f2])⟩
          · intro o ho
            rcases List.mem_append.mp ho with h1 | h2
            · exact hInv1.2.1 o h1
            · simp only [List.mem_singleton] at h2; subst h2
              exact ⟨rfl, rfl, (fun _ _ h => by simp [Occurrence.event?, em] at h),
                (fun _ _ _ he hb => by
                  simp only [Occurrence.event?, em, Option.some.injEq, Prod.mk.injEq] at he
                  rcases he with ⟨-, rfl⟩; simp [Event.bump?] at hb),
                (fun _ _ _ _ _ h => by simp [Occurrence.event?, em] at h)⟩
          · change canonicalCellWrites.put f.mem ((k22RowMajorInt32Stores L rank)[k]'hkLt).1
              ((k22RowMajorInt32Stores L rank)[k]'hkLt).2 =
              applyStores σ₀ ((k22RowMajorInt32Stores L rank).take (k + 1))
            rw [hMem, List.take_succ_eq_append_getElem hkLt, applyStores_append]; rfl
        have hBound : (k22RowMajorInt32Stores L rank).length - k ≤ n' + 1 := hReady k hR
        obtain ⟨sched', final, hRun', hComp'⟩ := ih f2 hInv2
          (fun k' hk' => by
            simp only [f2, Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hk'
            subst hk'; omega)
          (fun _ _ _ _ hw => by simp [f2] at hw)
        exact ⟨.agent (.rank rank) :: .agent (.rank rank) :: sched', final,
          .cons hStep1 (.cons hStep2 hRun'), hComp'⟩
      · have hkEq : k = (k22RowMajorInt32Stores L rank).length :=
          Nat.le_antisymm hkLe (Nat.not_lt.mp hkLt)
        subst hkEq
        have hStep := k22RowMajorInt32Launch_step_ready L rank f hR
        refine ⟨[.agent (.rank rank)], _, .cons hStep (.nil _), ⟨fun a => ?_, fun o ho => by rw [hPend] at ho; cases ho⟩⟩
        by_cases ha : a = .rank rank
        · subst ha
          simp [k22RowMajorInt32Launch, Next.cursor]
        · simp only [Function.update_of_ne ha]; exact hOther a ha
    · have hInvOrig : k22RefInv L rank σ₀ f := ⟨hPend, hHist, hOther, k, hkLe, hMem, Or.inr (Or.inl ⟨hk, hW⟩)⟩
      have hStep2 := k22RowMajorInt32Launch_step_wait L rank σ₀ f hInvOrig hk hW
      let em : Emission := ⟨.rank rank, .access .store ((k22RowMajorInt32Stores L rank)[k]'hk).1 .plain,
        .store ((k22RowMajorInt32Stores L rank)[k]'hk).2⟩
      let f2 : Config Nat := { f with
        mem := canonicalCellWrites.put f.mem ((k22RowMajorInt32Stores L rank)[k]'hk).1
          ((k22RowMajorInt32Stores L rank)[k]'hk).2
        history := f.history ++ [Occurrence.issued (.rank rank) em]
        pc := Function.update f.pc (.rank rank) (some (.ready (k + 1))) }
      have hInv2 : k22RefInv L rank σ₀ f2 := by
        refine ⟨hPend, ?_, (fun a ha => by simp [f2, Function.update_of_ne ha]; exact hOther a ha),
          k + 1, Nat.succ_le_of_lt hk, ?_, Or.inl (by simp [f2])⟩
        · intro o ho
          rcases List.mem_append.mp ho with h1 | h2
          · exact hHist o h1
          · simp only [List.mem_singleton] at h2; subst h2
            exact ⟨rfl, rfl, (fun _ _ h => by simp [Occurrence.event?, em] at h),
              (fun _ _ _ he hb => by
                simp only [Occurrence.event?, em, Option.some.injEq, Prod.mk.injEq] at he
                rcases he with ⟨-, rfl⟩; simp [Event.bump?] at hb),
              (fun _ _ _ _ _ h => by simp [Occurrence.event?, em] at h)⟩
        · change canonicalCellWrites.put f.mem ((k22RowMajorInt32Stores L rank)[k]'hk).1
            ((k22RowMajorInt32Stores L rank)[k]'hk).2 =
            applyStores σ₀ ((k22RowMajorInt32Stores L rank).take (k + 1))
          rw [hMem, List.take_succ_eq_append_getElem hk, applyStores_append]; rfl
      have hBound : (k22RowMajorInt32Stores L rank).length - k ≤ n' + 1 := hWait k hk _ _ hW
      obtain ⟨sched', final, hRun', hComp'⟩ := ih f2 hInv2
        (fun k' hk' => by
          simp only [f2, Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hk'
          subst hk'; omega)
        (fun _ _ _ _ hw => by simp [f2] at hw)
      exact ⟨.agent (.rank rank) :: sched', final, .cons hStep2 hRun', hComp'⟩
    · refine ⟨[], f, .nil _, ⟨fun a => ?_, fun o ho => by rw [hPend] at ho; cases ho⟩⟩
      by_cases ha : a = .rank rank
      · subst ha; exact hN
      · exact hOther a ha

/-- Reference row-major/int32 launch satisfies `RankLocalLaunch rank`. -/
theorem k22RowMajorInt32Launch_rankLocalLaunch (L : LayoutParams) (rank : Rank) :
    RankLocalLaunch rank (k22RowMajorInt32Launch L rank) where
  start_rank a hs := by
    simp only [k22RowMajorInt32Launch] at hs
    split_ifs at hs with ha
    · subst ha; rfl
    · simp at hs
  next_other a _ _ ha := by
    have hne : a ≠ .rank rank := fun heq => ha (by rw [heq]; rfl)
    simp only [k22RowMajorInt32Launch, if_neg hne]; rfl
  cells_local σ₁ σ₂ p v _ := by
    refine ⟨rfl, (fun q hq => by simp [k22RowMajorInt32Launch, canonicalCellWrites, DistState.putCell, hq]),
      (fun _ => rfl), by simp [k22RowMajorInt32Launch, canonicalCellWrites, DistState.putCell]⟩
  seg_reads_rank a _ _ _ _ hp := by
    simp only [k22RowMajorInt32Launch] at hp; split_ifs at hp <;> simp [k22EmptySeg, idleAgentProgram] at hp
  seg_writes_rank a _ _ _ _ hp := by
    simp only [k22RowMajorInt32Launch] at hp; split_ifs at hp <;> simp [k22EmptySeg, idleAgentProgram] at hp
  seg_reads_agree a _ _ _ _ _ := by
    simp only [k22RowMajorInt32Launch]; split_ifs <;> rfl
  seg_writes_agree a _ _ _ _ _ := by
    simp only [k22RowMajorInt32Launch]; split_ifs <;> rfl
  seg_run_local a _ σ₁ σ₂ m₁ _ hAgree hrun := by
    simp only [k22RowMajorInt32Launch] at hrun
    split_ifs at hrun with ha
    · simp only [k22EmptySeg, Option.some.injEq] at hrun; subst hrun
      exact ⟨fun _ _ => rfl, fun _ _ => rfl, rfl, σ₂, by simp [k22RowMajorInt32Launch, ha, k22EmptySeg], hAgree⟩
    · simp only [idleAgentProgram, Option.some.injEq] at hrun; subst hrun
      exact ⟨fun _ _ => rfl, fun _ _ => rfl, rfl, σ₂, by simp [k22RowMajorInt32Launch, ha, idleAgentProgram], hAgree⟩
  next_agree a _ _ _ _ _ := by
    simp only [k22RowMajorInt32Launch]; split_ifs <;> rfl
  emit_rank a pc _ h t _ _ hnx x hx := by
    simp only [k22RowMajorInt32Launch] at hnx
    split_ifs at hnx with ha
    · subst ha
      dsimp only at hnx
      cases hm : (k22RowMajorInt32Stores L rank)[pc]? with
      | none => simp [hm] at hnx
      | some pv =>
        simp only [hm, Next.emitGroup.injEq] at hnx
        obtain ⟨rfl, rfl, -⟩ := hnx
        have hx' : x = _ := List.mem_singleton.mp hx
        subst hx'
        have hSp := k22RowMajorInt32Stores_space L rank (List.mem_of_getElem? hm)
        refine ⟨rfl, (fun _ hc => by cases hc),
          (fun ak p m hm' => by
            simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm'
            rcases hm' with ⟨-, rfl, -⟩; simp [addrRank, spaceRank, hSp]),
          (fun _ hb => by simp [Event.bump?] at hb),
          (fun _ _ _ _ hw => by cases hw)⟩
    · simp [idleAgentProgram] at hnx

/-- Family of reference row-major/int32 launches satisfies `MultiRankCompat`. -/
noncomputable def k22RowMajorInt32Launch_multiRankCompat (P : DispatchParams)
    (threads expertsPerSM ranksPerSM : Nat)
    (hThreads : 0 < threads)
    (hExpertsPerSM : 0 < expertsPerSM) (hExpertsPerSMLe : expertsPerSM ≤ threads)
    (hRanksPerSM : 0 < ranksPerSM) (hRanksPerSMLe : ranksPerSM ≤ threads) :
    MultiRankCompat P.numRanks (fun r : Fin P.numRanks =>
      k22RowMajorInt32Launch (k22RankLayout P r threads expertsPerSM ranksPerSM
        hThreads hExpertsPerSM hExpertsPerSMLe hRanksPerSM hRanksPerSMLe) r.val) where
  symm _ := Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites
  symm_eq _ := rfl
  reach_eq _ := rfl
  gridRank_eq _ := rfl
  abstractInitial_eq _ _ _ := rfl
  roster_eq _ _ _ := rfl
  cells_eq _ := rfl

/-- UNSIGNED. **Non-Vacuity of `GenK22CorrectOf` at `(k22RowMajorAddrMap, k22Int32ValMap)`:**
the minimal reference rank-local launch `k22RowMajorInt32Launch L r` inhabits `GenK22CorrectOf`
at the exact row-major address map and int32 value map used by the G-layout K22→K23 bridge and
6-stage chain. -/
theorem k22RowMajorInt32Launch_satisfies_genK22CorrectOf (L : LayoutParams) (r : Rank)
    (cfg : K22BarrierCfg) (clearCfg : K22ClearCfg) (σ₀ : DistState) :
    GenK22CorrectOf (k22RowMajorInt32Launch L r) L r cfg clearCfg
      (k22RowMajorAddrMap L.numRanks) k22Int32ValMap σ₀ := by
  intro _ _
  let l := k22RowMajorInt32Launch L r
  let stores := k22RowMajorInt32Stores L r
  have hDRF : DRF l σ₀ := by
    intro sched f hRun hRace
    have hInv := k22RowMajorInt32Launch_inv L r σ₀ hRun
    rcases hRace with ⟨i, j, x, y, p, k, k', m, m', hij, hxi, hyj, _, _, _, _, hNoHB⟩
    have hxMem : x ∈ f.history := List.mem_of_getElem? hxi
    have hyMem : y ∈ f.history := List.mem_of_getElem? hyj
    exact hNoHB (.single ⟨x, y, hxi, hyj, hij,
      Or.inl ⟨.rank r, (hInv.2.1 x hxMem).1, (hInv.2.1 y hyMem).1⟩⟩)
  have hNoFault : ∀ sched f, Run l (l.initial σ₀) sched f → ¬ Fault l f := by
    intro sched f hRun hF
    have hInv := k22RowMajorInt32Launch_inv L r σ₀ hRun
    have ⟨hPend, _, hOther, k, _, _, hPC⟩ := hInv
    rcases hF with ⟨a, cursor, hAtPC, hNoStep, _⟩ | ⟨o, ho, _⟩
    · have haEq : a = .rank r := by
        by_contra hne; rw [hOther a hne] at hAtPC; cases hAtPC
      subst haEq
      rcases hPC with hR | ⟨hk, hW⟩ | ⟨_, hN⟩
      · exact hNoStep ⟨_, k22RowMajorInt32Launch_step_ready L r f hR⟩
      · exact hNoStep ⟨_, k22RowMajorInt32Launch_step_wait L r σ₀ f hInv hk hW⟩
      · rw [hN] at hAtPC; cases hAtPC
    · rw [hPend] at ho; cases ho
  have hCanComp : CanCompleteFromEveryPrefix l σ₀ := by
    intro sched f hRun
    exact k22RowMajorInt32Launch_canComplete_from L r σ₀ stores.length f
      (k22RowMajorInt32Launch_inv L r σ₀ hRun) (fun _ _ => Nat.sub_le _ _) (fun _ _ _ _ _ => Nat.sub_le _ _)
  have hComp : Completes l σ₀ := by
    obtain ⟨sched, final, hRun, hC⟩ := hCanComp [] (l.initial σ₀) (.nil _)
    exact ⟨sched, final, hRun, hC, hDRF sched final hRun⟩
  refine ⟨hDRF, hNoFault, hCanComp, hComp,
    ⟨⟨k22RowMajorInt32Launch_soundLaunch L r, hDRF, hNoFault⟩, fun sched f hRun hC => ?_⟩⟩
  have hInv := k22RowMajorInt32Launch_inv L r σ₀ hRun
  obtain ⟨_, _, _, k, hkLe, hMem, hPC⟩ := hInv
  have hkEq : k = stores.length := by
    rcases hPC with hR | ⟨_, hW⟩ | ⟨heq, _⟩
    · rw [hC.1 (.rank r)] at hR; cases hR
    · rw [hC.1 (.rank r)] at hW; cases hW
    · exact heq
  subst hkEq
  rw [List.take_length] at hMem
  have hUniq := k22RowMajorInt32Stores_unique L r
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro e
    rw [hMem, show k22RowMajorAddrMap L.numRanks (numTokensPerExpertAddr r e.val) =
      numTokensPerExpertAddr r e.val by simp [k22RowMajorAddrMap, numTokensPerExpertAddr]]
    exact applyStores_cell_of_mem σ₀ stores hUniq
      (List.mem_append_left _ (List.mem_append_left _ (List.mem_map.mpr ⟨e, List.mem_finRange e, rfl⟩)))
  · intro d
    rw [hMem, show k22RowMajorAddrMap L.numRanks (numTokensPerRankAddr r d.val) =
      numTokensPerRankAddr r d.val by simp [k22RowMajorAddrMap, numTokensPerRankAddr]]
    exact applyStores_cell_of_mem σ₀ stores hUniq
      (List.mem_append_left _ (List.mem_append_right _ (List.mem_map.mpr ⟨d, List.mem_finRange d, rfl⟩)))
  · intro t d
    rw [hMem, k22RowMajorAddrMap_isTokenInRank]
    exact applyStores_cell_of_mem σ₀ stores hUniq
      (List.mem_append_right _ (List.mem_flatMap.mpr
        ⟨t, List.mem_finRange t, List.mem_map.mpr ⟨d, List.mem_finRange d, rfl⟩⟩))
  · intro p hNotWr
    left
    rw [hMem]
    refine applyStores_cell_of_not_mem σ₀ stores p (fun v hv => ?_)
    obtain ⟨q, hqWr, hqEq⟩ := k22RowMajorInt32Stores_written L r hv
    exact hNotWr q hqWr hqEq

private theorem witness_h256 : 0 < 256 := by decide
private theorem witness_h4 : 0 < 4 := by decide
private theorem witness_h4le : 4 ≤ 256 := by decide
private theorem witness_h8 : 0 < 8 := by decide
private theorem witness_h8le : 8 ≤ 256 := by decide
private theorem witness_h2 : 0 < 2 := by decide
private theorem witness_h2le3 : 2 ≤ 3 := by decide
private theorem witness_hCap3 : 2 + (2 - 1) ≤ 3 := by decide
private theorem witness_hSent2 :
    concreteExtWitnessParams.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel := by
  norm_num [concreteExtWitnessParams, VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel]
private theorem witness_hSent3 :
    threeRankExtWitnessParams.numTokens ≤ VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel := by
  norm_num [threeRankExtWitnessParams, VeriTile.Bench.TileScaleDeepEPV1Combine.Parametric.k27Sentinel]

/-- UNSIGNED. **Zero-Binder Concrete Non-Vacuity Witness 1 (2-Rank & 3-Rank Generic Combinator +
Full 6-Stage Row-Major/Int32 Concurrent Launch Run):**
1. Instantiates `multiRankGenK22_correct` with the real per-rank `k22Launch` family (`φ = id, ψ = id`)
   on both `concreteExtWitnessParams` (`N = 2`) and `threeRankExtWitnessParams` (`N = 3`), exhibiting
   complete, race-free, fault-free concurrent multi-rank K22 runs discharging `memRoutedExtK23Launch`
   → `AfterNotifyExtDispatchWithChPrefix`.
2. Instantiates `deepep_genK22_to_k23_and_chain_completes` (ALL 6 stages: concurrent
   `multiRankDisjointLaunch` → `transportStateUnderAddrValMap` → `memRoutedExtK23Launch` →
   `memRoutedExtDispatchLaunch` → `applyLocalExpertsExt` → `repairedExtK27Launch` →
   `resetK28GeneralSharedMem` → `generalCombineS4Launch`) on the minimal reference row-major/int32
   launch `k22RowMajorInt32Launch` (`φ = k22RowMajorAddrMap, ψ = k22Int32ValMap`) at BOTH `N = 2`
   and `N = 3`, proving non-vacuity of the full G-layout chain from a real concurrent S4 launch run. -/
theorem deepep_gap6_multirank_genK22_concrete_witness :
    let E2 := concreteExtWitnessParams
    let E3 := threeRankExtWitnessParams
    let l2 := fun r : Fin E2.numRanks =>
      k22Launch (k22RankLayout E2.toDispatchParams r 256 4 8
        witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le) r.val {}
    let c2 := k22Launch_multiRankCompat E2.toDispatchParams 256 4 8
      witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le {}
    let l3 := fun r : Fin E3.numRanks =>
      k22Launch (k22RankLayout E3.toDispatchParams r 256 4 8
        witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le) r.val {}
    let c3 := k22Launch_multiRankCompat E3.toDispatchParams 256 4 8
      witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le {}
    let l2G := fun r : Fin E2.numRanks =>
      k22RowMajorInt32Launch (k22RankLayout E2.toDispatchParams r 256 4 8
        witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le) r.val
    let c2G := k22RowMajorInt32Launch_multiRankCompat E2.toDispatchParams 256 4 8
      witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le
    let l3G := fun r : Fin E3.numRanks =>
      k22RowMajorInt32Launch (k22RankLayout E3.toDispatchParams r 256 4 8
        witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le) r.val
    let c3G := k22RowMajorInt32Launch_multiRankCompat E3.toDispatchParams 256 4 8
      witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le
    let G2 := genCombineParamsOfDispatch E2 E2.toDispatchParams.routing 3 2 2
      witness_h2 witness_h2 witness_h2le3 witness_hSent2
    let G3 := genCombineParamsOfDispatch E3 E3.toDispatchParams.routing 3 2 2
      witness_h2 witness_h2 witness_h2le3 witness_hSent3
    (∃ s22 f22 s23 f23,
      Run (multiRankDisjointLaunch E2.numRanks l2 c2)
        ((multiRankDisjointLaunch E2.numRanks l2 c2).initial (mkGarbageSendHeadState 2)) s22 f22 ∧
      Complete f22 ∧ ¬ DataRace (multiRankDisjointLaunch E2.numRanks l2 c2) f22.history ∧
      Run (memRoutedExtK23Launch E2.numRanks E2.numChannels E2.numTokens)
        ((memRoutedExtK23Launch E2.numRanks E2.numChannels E2.numTokens).initial f22.mem) s23 f23 ∧
      Complete f23 ∧ AfterNotifyExtDispatchWithChPrefix E2 f23.mem) ∧
    (∃ s22 f22 s23 f23,
      Run (multiRankDisjointLaunch E3.numRanks l3 c3)
        ((multiRankDisjointLaunch E3.numRanks l3 c3).initial (mkGarbageSendHeadState 3)) s22 f22 ∧
      Complete f22 ∧ ¬ DataRace (multiRankDisjointLaunch E3.numRanks l3 c3) f22.history ∧
      Run (memRoutedExtK23Launch E3.numRanks E3.numChannels E3.numTokens)
        ((memRoutedExtK23Launch E3.numRanks E3.numChannels E3.numTokens).initial f22.mem) s23 f23 ∧
      Complete f23 ∧ AfterNotifyExtDispatchWithChPrefix E3 f23.mem) ∧
    (∃ s22 f22 s23 f23 s25 f25 s27 f27 s28 f28,
      Run (multiRankDisjointLaunch E2.numRanks l2G c2G)
        ((multiRankDisjointLaunch E2.numRanks l2G c2G).initial (mkGarbageSendHeadState 2)) s22 f22 ∧
      Complete f22 ∧ ¬ DataRace (multiRankDisjointLaunch E2.numRanks l2G c2G) f22.history ∧
      K22RowMajorInt32EntryForK23 E2.toDispatchParams f22.mem ∧
      Run (memRoutedExtK23Launch E2.numRanks E2.numChannels E2.numTokens)
        ((memRoutedExtK23Launch E2.numRanks E2.numChannels E2.numTokens).initial
          (transportStateUnderAddrValMap (k22RowMajorAddrMap E2.numRanks) k22RegionValMapInv f22.mem))
        s23 f23 ∧ Complete f23 ∧
      ¬ DataRace (memRoutedExtK23Launch E2.numRanks E2.numChannels E2.numTokens) f23.history ∧
      Run (memRoutedExtDispatchLaunch E2 repairedExtVariant)
        ((memRoutedExtDispatchLaunch E2 repairedExtVariant).initial f23.mem) s25 f25 ∧
      Complete f25 ∧ ¬ DataRace (memRoutedExtDispatchLaunch E2 repairedExtVariant) f25.history ∧
      Run (repairedExtK27Launch E2.numRanks E2.numChannels E2.numTokens)
        ((repairedExtK27Launch E2.numRanks E2.numChannels E2.numTokens).initial
          (applyLocalExpertsExt E2 (witnessVecExpert2H 4) f25.mem)) s27 f27 ∧
      Complete f27 ∧
      ¬ DataRace (repairedExtK27Launch E2.numRanks E2.numChannels E2.numTokens) f27.history ∧
      Run (generalCombineS4Launch G2)
        ((generalCombineS4Launch G2).initial (resetK28GeneralSharedMem f27.mem)) s28 f28 ∧
      Complete f28 ∧ ¬ DataRace (generalCombineS4Launch G2) f28.history ∧
      ¬ Fault (generalCombineS4Launch G2) f28 ∧
      combineOfGenS4State G2 f28.mem ⟨0, witness_h2⟩ (⟨0, by decide⟩, ⟨0, witness_h2⟩) = 5 ∧
      combineOfGenS4State G2 f28.mem ⟨0, witness_h2⟩ (⟨3, by decide⟩, ⟨0, witness_h2⟩) = 343 / 2) ∧
    (∃ s22 f22 s23 f23 s25 f25 s27 f27 s28 f28,
      Run (multiRankDisjointLaunch E3.numRanks l3G c3G)
        ((multiRankDisjointLaunch E3.numRanks l3G c3G).initial (mkGarbageSendHeadState 3)) s22 f22 ∧
      Complete f22 ∧ ¬ DataRace (multiRankDisjointLaunch E3.numRanks l3G c3G) f22.history ∧
      K22RowMajorInt32EntryForK23 E3.toDispatchParams f22.mem ∧
      Run (memRoutedExtK23Launch E3.numRanks E3.numChannels E3.numTokens)
        ((memRoutedExtK23Launch E3.numRanks E3.numChannels E3.numTokens).initial
          (transportStateUnderAddrValMap (k22RowMajorAddrMap E3.numRanks) k22RegionValMapInv f22.mem))
        s23 f23 ∧ Complete f23 ∧
      ¬ DataRace (memRoutedExtK23Launch E3.numRanks E3.numChannels E3.numTokens) f23.history ∧
      Run (memRoutedExtDispatchLaunch E3 repairedExtVariant)
        ((memRoutedExtDispatchLaunch E3 repairedExtVariant).initial f23.mem) s25 f25 ∧
      Complete f25 ∧ ¬ DataRace (memRoutedExtDispatchLaunch E3 repairedExtVariant) f25.history ∧
      Run (repairedExtK27Launch E3.numRanks E3.numChannels E3.numTokens)
        ((repairedExtK27Launch E3.numRanks E3.numChannels E3.numTokens).initial
          (applyLocalExpertsExt E3 (witnessVecExpert2H 6) f25.mem)) s27 f27 ∧
      Complete f27 ∧
      ¬ DataRace (repairedExtK27Launch E3.numRanks E3.numChannels E3.numTokens) f27.history ∧
      Run (generalCombineS4Launch G3)
        ((generalCombineS4Launch G3).initial (resetK28GeneralSharedMem f27.mem)) s28 f28 ∧
      Complete f28 ∧ ¬ DataRace (generalCombineS4Launch G3) f28.history ∧
      ¬ Fault (generalCombineS4Launch G3) f28 ∧
      combineOfGenS4State G3 f28.mem ⟨0, by decide⟩ (⟨0, by decide⟩, ⟨0, witness_h2⟩) = 6 ∧
      combineOfGenS4State G3 f28.mem ⟨2, by decide⟩ (⟨3, by decide⟩, ⟨1, by decide⟩) = 139) := by
  intro E2 E3 l2 c2 l3 c3 l2G c2G l3G c3G G2 G3
  have h2 := multiRankGenK22_correct E2.toDispatchParams 256 4 8
    witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le
    {} dl85CompilerBarrier_satisfiable {} genRankClearBarrier_default
    l2 c2 (fun r => k22Launch_rankLocalLaunch _ r.val {}) (fun _ => id) id (fun _ _ => rfl)
    (mkGarbageSendHeadState 2) (fun r => k22Launch_satisfies_genK22CorrectOf _ r.val {} {} _)
  obtain ⟨s22_2, f22_2, r22_2, comp22_2, drf22_2⟩ := h2.2.2.2.2.1
  have hP22_2 := h2.2.2.2.2.2.2 s22_2 f22_2 r22_2 comp22_2
  obtain ⟨s23_2, f23_2, r23_2, comp23_2, -⟩ :=
    memRoutedExtK23_completes E2.numRanks E2.numChannels E2.numTokens f22_2.mem
  have hA23_2 := memRoutedExtK23_discharges_extDispatchWithChPrefix E2 f22_2.mem hP22_2.1
    hP22_2.2.2.1 hP22_2.2.2.2.1 r23_2 comp23_2
  have h3 := multiRankGenK22_correct E3.toDispatchParams 256 4 8
    witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le
    {} dl85CompilerBarrier_satisfiable {} genRankClearBarrier_default
    l3 c3 (fun r => k22Launch_rankLocalLaunch _ r.val {}) (fun _ => id) id (fun _ _ => rfl)
    (mkGarbageSendHeadState 3) (fun r => k22Launch_satisfies_genK22CorrectOf _ r.val {} {} _)
  obtain ⟨s22_3, f22_3, r22_3, comp22_3, drf22_3⟩ := h3.2.2.2.2.1
  have hP22_3 := h3.2.2.2.2.2.2 s22_3 f22_3 r22_3 comp22_3
  obtain ⟨s23_3, f23_3, r23_3, comp23_3, -⟩ :=
    memRoutedExtK23_completes E3.numRanks E3.numChannels E3.numTokens f22_3.mem
  have hA23_3 := memRoutedExtK23_discharges_extDispatchWithChPrefix E3 f22_3.mem hP22_3.1
    hP22_3.2.2.1 hP22_3.2.2.2.1 r23_3 comp23_3
  -- Full 6-stage row-major/int32 concurrent launch run at N=2 and N=3
  obtain ⟨s22_2g, f22_2g, s23_2g, f23_2g, s25_2g, f25_2g, s27_2g, f27_2g, s28_2g, f28_2g,
    r22_2g, c22_2g, d22_2g, e22_2g, r23_2g, c23_2g, d23_2g, r25_2g, c25_2g, d25_2g,
    r27_2g, c27_2g, d27_2g, r28_2g, c28_2g, d28_2g, nf28_2g, hOut2⟩ :=
    deepep_genK22_to_k23_and_chain_completes E2 3 2 2 witness_h2 witness_h2 witness_hCap3 witness_hSent2
      (witnessVecExpert2H 4) 256 4 8 witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le
      {} dl85CompilerBarrier_satisfiable {} genRankClearBarrier_default
      l2G c2G (fun r => k22RowMajorInt32Launch_rankLocalLaunch _ r.val)
      (mkGarbageSendHeadState 2) rfl
      (fun r => k22RowMajorInt32Launch_satisfies_genK22CorrectOf _ r.val {} {} _)
  have hOut2_00 : combineOfGenS4State G2 f28_2g.mem ⟨0, witness_h2⟩ (⟨0, by decide⟩, ⟨0, witness_h2⟩) = 5 := by
    refine ((hOut2 ⟨0, witness_h2⟩ ⟨0, by decide⟩ ⟨0, witness_h2⟩).2 (by decide)).trans ?_
    dsimp only [E2]; unfold topkExpertEvalExt
    change ∑ j : Fin 2, _ = _
    rw [Fin.sum_univ_two]; simp only [concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  have hOut2_03 : combineOfGenS4State G2 f28_2g.mem ⟨0, witness_h2⟩ (⟨3, by decide⟩, ⟨0, witness_h2⟩) = 343 / 2 := by
    refine ((hOut2 ⟨0, witness_h2⟩ ⟨3, by decide⟩ ⟨0, witness_h2⟩).2 (by decide)).trans ?_
    dsimp only [E2]; unfold topkExpertEvalExt
    change ∑ j : Fin 2, _ = _
    rw [Fin.sum_univ_two]; simp only [concreteExtWitnessParams, witnessVecExpert2H]; norm_num
  obtain ⟨s22_3g, f22_3g, s23_3g, f23_3g, s25_3g, f25_3g, s27_3g, f27_3g, s28_3g, f28_3g,
    r22_3g, c22_3g, d22_3g, e22_3g, r23_3g, c23_3g, d23_3g, r25_3g, c25_3g, d25_3g,
    r27_3g, c27_3g, d27_3g, r28_3g, c28_3g, d28_3g, nf28_3g, hOut3⟩ :=
    deepep_genK22_to_k23_and_chain_completes E3 3 2 2 witness_h2 witness_h2 witness_hCap3 witness_hSent3
      (witnessVecExpert2H 6) 256 4 8 witness_h256 witness_h4 witness_h4le witness_h8 witness_h8le
      {} dl85CompilerBarrier_satisfiable {} genRankClearBarrier_default
      l3G c3G (fun r => k22RowMajorInt32Launch_rankLocalLaunch _ r.val)
      (mkGarbageSendHeadState 3) rfl
      (fun r => k22RowMajorInt32Launch_satisfies_genK22CorrectOf _ r.val {} {} _)
  have hOut3_00 : combineOfGenS4State G3 f28_3g.mem ⟨0, by decide⟩ (⟨0, by decide⟩, ⟨0, witness_h2⟩) = 6 := by
    refine ((hOut3 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, witness_h2⟩).2 (by decide)).trans ?_
    dsimp only [E3]; unfold topkExpertEvalExt
    change ∑ j : Fin 2, _ = _
    rw [Fin.sum_univ_two]; simp only [threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  have hOut3_23 : combineOfGenS4State G3 f28_3g.mem ⟨2, by decide⟩ (⟨3, by decide⟩, ⟨1, by decide⟩) = 139 := by
    refine ((hOut3 ⟨2, by decide⟩ ⟨3, by decide⟩ ⟨1, by decide⟩).2 (by decide)).trans ?_
    dsimp only [E3]; unfold topkExpertEvalExt
    change ∑ j : Fin 2, _ = _
    rw [Fin.sum_univ_two]; simp only [threeRankExtWitnessParams, witnessVecExpert2H]; norm_num
  exact ⟨⟨s22_2, f22_2, s23_2, f23_2, r22_2, comp22_2, drf22_2, r23_2, comp23_2, hA23_2⟩,
    ⟨s22_3, f22_3, s23_3, f23_3, r22_3, comp22_3, drf22_3, r23_3, comp23_3, hA23_3⟩,
    ⟨s22_2g, f22_2g, s23_2g, f23_2g, s25_2g, f25_2g, s27_2g, f27_2g, s28_2g, f28_2g,
      r22_2g, c22_2g, d22_2g, e22_2g, r23_2g, c23_2g, d23_2g, r25_2g, c25_2g, d25_2g,
      r27_2g, c27_2g, d27_2g, r28_2g, c28_2g, d28_2g, nf28_2g, hOut2_00, hOut2_03⟩,
    ⟨s22_3g, f22_3g, s23_3g, f23_3g, s25_3g, f25_3g, s27_3g, f27_3g, s28_3g, f28_3g,
      r22_3g, c22_3g, d22_3g, e22_3g, r23_3g, c23_3g, d23_3g, r25_3g, c25_3g, d25_3g,
      r27_3g, c27_3g, d27_3g, r28_3g, c28_3g, d28_3g, nf28_3g, hOut3_00, hOut3_23⟩⟩

end ConcreteWitnesses

/-! ## 5. Non-Vacuous Single-Change Negative Controls -/

section NegativeControls

/-- Two-rank launch violating `RankLocalLaunch`: both rank 0 and rank 1 emit a plain store to the
SAME global cell `numTokensPerRankAddr 0 0` (rank 1 accesses rank 0's symmetric region). -/
private def sharedWriteCrossRankLaunch : Launch Bool where
  program a :=
    { segment := fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩
      next := fun pc _ =>
        if pc then
          if a = .rank 0 ∨ a = .rank 1 then
            .emitGroup ⟨a, .access .store (numTokensPerRankAddr 0 0) .plain, .store (.of .nat 1)⟩
              [] (fun _ => Bool.false)
          else .finish
        else .finish }
  start a := if a = .rank 0 ∨ a = .rank 1 then some Bool.true else none
  symm _ := Bool.true
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := canonicalCellWrites

/-- UNSIGNED. **Negative Control 1 (rank-disjointness load-bearing):**
violating `RankLocalLaunch` by letting rank 0 and rank 1 both plain-store `numTokensPerRankAddr 0 0`
concurrently without synchronization breaks `DRF` (`¬ DRF`). -/
theorem neg_multiRank_sharedCell_not_drf (σ₀ : DistState) :
    ¬ DRF sharedWriteCrossRankLaunch σ₀ := by
  intro hDRF
  let l := sharedWriteCrossRankLaunch
  let s0 := l.initial σ₀
  let em0 : Emission := ⟨.rank 0, .access .store (numTokensPerRankAddr 0 0) .plain, .store (.of .nat 1)⟩
  let em1 : Emission := ⟨.rank 1, .access .store (numTokensPerRankAddr 0 0) .plain, .store (.of .nat 1)⟩
  have hAt0 : s0.pc (.rank 0) = some (.ready Bool.true) := by simp [s0, Launch.initial, l, sharedWriteCrossRankLaunch]
  let s1 : Config Bool := { s0 with
    history := s0.history ++ [Occurrence.segment (.rank 0) ∅ ∅]
    pc := Function.update s0.pc (.rank 0) (some (.waiting em0 [] (fun _ => Bool.false))) }
  have hSeg0 : step l s0 (.agent (.rank 0)) s1 := by
    have hRaw := step.segment (l := l) (s := s0) hAt0 rfl rfl (fun _ hp => by simp [l, sharedWriteCrossRankLaunch] at hp) rfl
    have hEq : ({ s0 with
        mem := s0.mem
        history := s0.history ++ [Occurrence.segment (.rank 0) ((l.program (.rank 0)).segment Bool.true |>.reads s0.mem)
          ((l.program (.rank 0)).segment Bool.true |>.writes s0.mem)]
        pc := Function.update s0.pc (.rank 0) (((l.program (.rank 0)).next Bool.true s0.mem).cursor) } : Config Bool) = s1 := by
      simp [s1, em0, l, sharedWriteCrossRankLaunch, Next.cursor]
    rwa [hEq] at hRaw
  let s2 : Config Bool := { s1 with
    mem := l.cells.put s1.mem (numTokensPerRankAddr 0 0) (.of .nat 1)
    history := s1.history ++ [Occurrence.issued (.rank 0) em0]
    pc := Function.update s1.pc (.rank 0) (some (.ready Bool.false)) }
  have hFire0 : step l s1 (.agent (.rank 0)) s2 := by
    have hAtW0 : s1.pc (.rank 0) = some (.waiting em0 [] (fun _ => Bool.false)) := by
      simp only [s1, Function.update_self]
    have hFG0 : FireGroup l (.rank 0) s1.toMachine [em0] s2.toMachine [none] := by
      refine FireGroup.cons ?_ ?_ ?_ (Fire.store _ _ _ _) (.nil _)
      · intro kind p mode hm
        simp only [em0, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
        rcases hm with ⟨rfl, rfl, rfl⟩
        simp [AccessibleAt, Accessible, Agent.rankOf, l, sharedWriteCrossRankLaunch, numTokensPerRankAddr]
      · intro _ _ _ _; simp [s1, s0, Launch.initial, Machine.trace, Occurrence.event?, InFlight, Transfer.pending]
      · exact not_pendingFence_of_nil rfl _
    exact step.fire hAtW0 (fun x hx => by
      have hx' : x = em0 := List.mem_singleton.mp hx
      subst hx'; simp [em0, Agent.within, Agent.rankOf]) hFG0
  have hAt1 : s2.pc (.rank 1) = some (.ready Bool.true) := by
    simp [s2, s1, s0, Launch.initial, l, sharedWriteCrossRankLaunch]
  let s3 : Config Bool := { s2 with
    history := s2.history ++ [Occurrence.segment (.rank 1) ∅ ∅]
    pc := Function.update s2.pc (.rank 1) (some (.waiting em1 [] (fun _ => Bool.false))) }
  have hSeg1 : step l s2 (.agent (.rank 1)) s3 := by
    have hRaw := step.segment (l := l) (s := s2) hAt1 rfl rfl (fun _ hp => by simp [l, sharedWriteCrossRankLaunch] at hp) rfl
    have hEq : ({ s2 with
        mem := s2.mem
        history := s2.history ++ [Occurrence.segment (.rank 1) ((l.program (.rank 1)).segment Bool.true |>.reads s2.mem)
          ((l.program (.rank 1)).segment Bool.true |>.writes s2.mem)]
        pc := Function.update s2.pc (.rank 1) (((l.program (.rank 1)).next Bool.true s2.mem).cursor) } : Config Bool) = s3 := by
      simp [s3, em1, l, sharedWriteCrossRankLaunch, Next.cursor]
    rwa [hEq] at hRaw
  let s4 : Config Bool := { s3 with
    mem := l.cells.put s3.mem (numTokensPerRankAddr 0 0) (.of .nat 1)
    history := s3.history ++ [Occurrence.issued (.rank 1) em1]
    pc := Function.update s3.pc (.rank 1) (some (.ready Bool.false)) }
  have hFire1 : step l s3 (.agent (.rank 1)) s4 := by
    have hAtW1 : s3.pc (.rank 1) = some (.waiting em1 [] (fun _ => Bool.false)) := by
      simp only [s3, Function.update_self]
    have hFG1 : FireGroup l (.rank 1) s3.toMachine [em1] s4.toMachine [none] := by
      refine FireGroup.cons ?_ ?_ ?_ (Fire.store _ _ _ _) (.nil _)
      · intro kind p mode hm
        simp only [em1, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
        rcases hm with ⟨rfl, rfl, rfl⟩
        simp [AccessibleAt, Accessible, Agent.rankOf, l, sharedWriteCrossRankLaunch, numTokensPerRankAddr]
      · intro _ _ _ _; simp [s3, s2, s1, s0, Launch.initial, Machine.trace, Occurrence.event?, InFlight, Transfer.pending]
      · exact not_pendingFence_of_nil rfl _
    exact step.fire hAtW1 (fun x hx => by
      have hx' : x = em1 := List.mem_singleton.mp hx
      subst hx'; simp [em1, Agent.within, Agent.rankOf]) hFG1
  have hRun : Run l s0 [.agent (.rank 0), .agent (.rank 0), .agent (.rank 1), .agent (.rank 1)] s4 :=
    .cons hSeg0 (.cons hFire0 (.cons hSeg1 (.cons hFire1 (.nil _))))
  have hHist : s4.history =
      [Occurrence.segment (.rank 0) ∅ ∅, Occurrence.issued (.rank 0) em0,
       Occurrence.segment (.rank 1) ∅ ∅, Occurrence.issued (.rank 1) em1] := by
    simp [s4, s3, s2, s1, s0, Launch.initial]
  have hNoHB : ¬ HB l s4.history (numTokensPerRankAddr 0 0) 1 3 := by
    -- In s4.history, index 0,1 are rank 0 (plain store) and index 2,3 are rank 1 (plain store):
    -- no DirectHB edge crosses from {0, 1} to {2, 3}!
    have hNoCross : ∀ i j, i ≤ 1 → 2 ≤ j → ¬ DirectHB l s4.history (numTokensPerRankAddr 0 0) i j := by
      intro i j hi hj hD
      rcases hD with ⟨x, y, hxi, hyj, _, hKind⟩
      rw [hHist] at hxi hyj
      have hX0 : x.program? = some (.rank 0) ∧
          (x.event? = none ∨ x.event? = some (.rank 0, .access .store (numTokensPerRankAddr 0 0) .plain)) := by
        interval_cases i <;> simp at hxi <;> subst hxi <;> simp [Occurrence.program?, Occurrence.event?, em0]
      have hY1 : y.program? = some (.rank 1) ∧
          (y.event? = none ∨ y.event? = some (.rank 1, .access .store (numTokensPerRankAddr 0 0) .plain)) := by
        have hjLt : j < 4 := by
          have := (List.getElem?_eq_some_iff.mp hyj).1; simpa using this
        interval_cases j <;> simp at hyj <;> subst hyj <;> simp [Occurrence.program?, Occurrence.event?, em1]
      rcases hKind with ⟨a, hpx, hpy⟩ | hRound | ⟨a, tr, hxev, hdel⟩ | ⟨a, b, c, m, hxev, hyev, hrel, _, hsync⟩ | hCount | hBar | hQuiet
      · rw [hX0.1] at hpx; rw [hY1.1] at hpy; cases hpx; cases hpy
      · rcases hRound with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hEvI, _⟩
        rw [hHist] at hEvI; interval_cases i <;> simp [Occurrence.event?] at hEvI
      · rcases hX0.2 with h | h <;> rw [h] at hxev <;> cases hxev
      · rcases hX0.2 with h | h
        · rw [h] at hxev; cases hxev
        · rw [h] at hxev; cases hxev
          rcases hY1.2 with h2 | h2
          · rw [h2] at hyev; cases hyev
          · rw [h2] at hyev; cases hyev
            simp [SyncEdge, Mode.Pairs, Event.acquireOf?] at hsync
      · rcases hCount with ⟨_, _, _, _, _, _, _, _, _, _, hEvI, hBump, _⟩
        rw [hHist] at hEvI; interval_cases i <;> simp [Occurrence.event?, Event.bump?] at hEvI hBump
        rcases hEvI with ⟨rfl, rfl⟩; simp at hBump
      · obtain ⟨a, tr, s, hdel⟩ := BarrierCompletionEdge.delivered hBar
        rw [hHist] at hdel; interval_cases i <;> simp at hdel
      · obtain ⟨a, tr, s, hdel⟩ := QuietCompletionEdge.delivered hQuiet
        rw [hHist] at hdel; interval_cases i <;> simp at hdel
    have hClose : ∀ i j, HB l s4.history (numTokensPerRankAddr 0 0) i j → i ≤ 1 → j ≤ 1 := by
      intro i j hHB
      induction hHB with
      | single hD =>
        intro hi
        by_contra hgt; exact hNoCross _ _ hi (by omega) hD
      | tail _ hLast ih =>
        intro hi
        have hMid := ih hi
        by_contra hgt; exact hNoCross _ _ hMid (by omega) hLast
    intro hHB
    have := hClose 1 3 hHB (by omega)
    omega
  exact hDRF _ _ hRun ⟨1, 3,
    .issued (.rank 0) em0,
    .issued (.rank 1) em1,
    numTokensPerRankAddr 0 0, .store, .store, .plain, .plain, by decide,
    by simp [hHist], by simp [hHist],
    by simp [em0, Occurrence.access, Event.accesses], by simp [em1, Occurrence.access, Event.accesses],
    Or.inl rfl, by simp [Mode.AtomicFor], hNoHB⟩

/-- UNSIGNED. **Negative Control 2 (`nat ↔ int32` value map load-bearing — Interface Table
`8059652563` §1 L1):**
starting `memRoutedExtK23Launch` directly on a `K22RowMajorInt32EntryForK23` state **without**
`k22RegionValMapInv` (pulling back addresses only via `k22RowMajorAddrMap`, leaving
`num_tokens_per_rank` as `.of .int (Int.ofNat _)`) completes (`Completes`), AND whenever at least
one rank pair has `0 < E.toDispatchParams.routeLen s₀ d₀`, EVERY complete run fails
`AfterNotifyExtDispatchWithChPrefix E f23.mem` (because `(.of .int _).readAs .nat = none`, so H
K23 reads `0` instead of `E.toDispatchParams.routeLen s₀ d₀`)! -/
theorem neg_k23_without_int32ValMap_fails_post (E : ExtendedDispatchParams)
    (σ_G : DistState) (hEntry : K22RowMajorInt32EntryForK23 E.toDispatchParams σ_G)
    (s₀ d₀ : Fin E.numRanks) (hPos : 0 < E.toDispatchParams.routeLen s₀ d₀) :
    let σ_noValMap : DistState :=
      transportStateUnderAddrValMap (k22RowMajorAddrMap E.numRanks) (fun _ c => c) σ_G
    Completes (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens) σ_noValMap ∧
    (∀ sched23 f23,
      Run (memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens)
        ((memRoutedExtK23Launch E.numRanks E.numChannels E.numTokens).initial σ_noValMap) sched23 f23 →
      Complete f23 →
      ¬ AfterNotifyExtDispatchWithChPrefix E f23.mem) := by
  intro σ_noValMap
  refine ⟨memRoutedExtK23_completes E.numRanks E.numChannels E.numTokens σ_noValMap,
    fun sched23 f23 r23 c23 hAfter => ?_⟩
  have hPost23 := (memRoutedExtK23_implementsAll E.numRanks E.numChannels E.numTokens σ_noValMap).2
    sched23 f23 r23 c23
  have hRP_actual := hPost23.2.2.1 s₀ d₀
  have hRP_spec := hAfter.base.ringInit.rankPrefix s₀ d₀
  rw [hRP_actual] at hRP_spec
  have hVal := congrArg (fun c => (c.readAs .nat).getD 0) hRP_spec
  simp only [MemCell.readAs_of_same, Option.getD_some] at hVal
  -- Every term in K23's prefix sum reads `(.of .int _).readAs .nat = none → 0`!
  have hAllZero : ∀ k, k ≤ s₀.val →
      ((σ_noValMap.cell (numTokensPerRankAddr k d₀.val)).readAs .nat).getD 0 = 0 := by
    intro k hk
    have hkLt : k < E.numRanks := Nat.lt_of_le_of_lt hk s₀.isLt
    dsimp only [σ_noValMap, transportStateUnderAddrValMap]
    rw [k22RowMajorAddrMap_numTokensPerRank, hEntry.2.2.1 ⟨k, hkLt⟩ d₀]
    rfl
  have hSumZero : (∑ k ∈ Finset.range (s₀.val + 1),
      ((σ_noValMap.cell (numTokensPerRankAddr k d₀.val)).readAs .nat).getD 0) = 0 :=
    Finset.sum_eq_zero fun k hk => hAllZero k (Nat.lt_succ_iff.mp (Finset.mem_range.mp hk))
  change (∑ k ∈ Finset.range (s₀.val + 1),
      ((σ_noValMap.cell (numTokensPerRankAddr k d₀.val)).readAs .nat).getD 0) =
      E.toDispatchParams.endOffset s₀ d₀ at hVal
  rw [hSumZero] at hVal
  have hEndPos : 0 < E.toDispatchParams.endOffset s₀ d₀ := by
    unfold DispatchParams.endOffset
    omega
  exact absurd hVal.symm (Nat.ne_of_gt hEndPos)

/-- UNSIGNED. **Negative Control 3 (`k22φ` row-major address map load-bearing):**
starting `memRoutedExtK23Launch` directly on `concreteExtWitnessParams` with `is_token_in_rank` at
row-major offsets `t * N + d` **without** `k22RowMajorAddrMap` (fixing `num_tokens_per_rank` to
`.nat` so ONLY the `k22φ` address map is omitted!) completes (`Completes`), AND EVERY complete run
fails `AfterNotifyExtDispatchWithChPrefix concreteExtWitnessParams f23.mem` (because channel 0 on
`(s=0, d=0)` reads `Nat.pair t 0` where `t=1` has `Nat.pair 1 0 = 1 ≠ 1 * 2 + 0 = 2`, while
`Nat.pair 2 0 = 4 = 2 * 2 + 0` and `t=0` has `Nat.pair 0 0 = 0`, miscounting channel 0's prefix)! -/
theorem neg_k23_without_rowMajorAddrMap_fails_post :
    let E := concreteExtWitnessParams
    let σ_G := mkGenK22OutputState E.toDispatchParams (mkGarbageSendHeadState 2)
    let σ_noAddrMap : DistState := transportStateUnderAddrValMap id k22RegionValMapInv σ_G
    Completes (memRoutedExtK23Launch 2 2 6) σ_noAddrMap ∧
    (∀ sched23 f23,
      Run (memRoutedExtK23Launch 2 2 6)
        ((memRoutedExtK23Launch 2 2 6).initial σ_noAddrMap) sched23 f23 →
      Complete f23 →
      ¬ AfterNotifyExtDispatchWithChPrefix E f23.mem) := by
  intro E σ_G σ_noAddrMap
  refine ⟨memRoutedExtK23_completes 2 2 6 σ_noAddrMap, fun sched23 f23 r23 c23 hAfter => ?_⟩
  have hPost23 := (memRoutedExtK23_implementsAll 2 2 6 σ_noAddrMap).2 sched23 f23 r23 c23
  -- At `(s=0, t=2, d=0)`: `isTokenInRankAddr 0 2 0` has offset `Nat.pair 2 0 = 6`, which in
  -- row-major `N=2` is `(t=3, d=0)` (`6 / 2 = 3`, `6 % 2 = 0`). In `concreteExtWitnessParams`,
  -- `tokenToRank 0 2 0 = true` while `tokenToRank 0 3 0 = false`!
  have hTokPres := hPost23.2.2.2.2 (isTokenInRankAddr 0 2 0)
    (by simp [MemoryRoutedK23K25.IsMemK23WrittenRegion, EndToEndMultiChannelChain.IsExtCtrlRegion,
      isTokenInRankAddr])
  have hSpec := hAfter.isTokenInRank ⟨0, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩
  rw [hTokPres] at hSpec
  have hTok30 : E.toDispatchParams.tokenToRank ⟨0, by decide⟩ ⟨3, by decide⟩ ⟨0, by decide⟩ = Bool.false := by
    unfold DispatchParams.tokenToRank DispatchParams.ownsExpert DispatchParams.numLocalExperts
    simp [E, ExtendedDispatchParams.toDispatchParams, concreteExtWitnessParams]
  have hTok20 : E.toDispatchParams.tokenToRank ⟨0, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩ = Bool.true := by
    unfold DispatchParams.tokenToRank DispatchParams.ownsExpert DispatchParams.numLocalExperts
    simp [E, ExtendedDispatchParams.toDispatchParams, concreteExtWitnessParams]
  have hActual : σ_noAddrMap.cell (isTokenInRankAddr 0 2 0) = .of .bool Bool.false := by
    have hPair : Nat.pair 2 0 = 6 := by decide
    dsimp only [σ_noAddrMap, σ_G, transportStateUnderAddrValMap, k22RegionValMapInv,
      mkGenK22OutputState, isTokenInRankAddr]
    simp only [id_eq, hPair, E, ExtendedDispatchParams.toDispatchParams, concreteExtWitnessParams]
    simpa [E, ExtendedDispatchParams.toDispatchParams, concreteExtWitnessParams] using congrArg (MemCell.of .bool) hTok30
  rw [hActual] at hSpec
  change MemCell.of .bool Bool.false =
    MemCell.of .bool (E.toDispatchParams.tokenToRank ⟨0, by decide⟩ ⟨2, by decide⟩ ⟨0, by decide⟩) at hSpec
  rw [hTok20] at hSpec
  have hB := congrArg (fun c => (c.readAs .bool).getD Bool.true) hSpec
  simp [MemCell.readAs_of_same] at hB

/-- UNSIGNED. **Zero-Binder Concrete Negative-Control Witness (`deepep_gap6_negative_controls_concrete_witness`):**
simultaneously instantiates all three Gap 6 single-change negative controls with zero binders:
1. Cross-rank shared-cell write breaks `DRF` (`¬ DRF`).
2. Omitting `k22RegionValMapInv` (`nat ↔ int32`) on `mkGenK22OutputState concreteExtWitnessParams`
   completes and fails `AfterNotifyExtDispatchWithChPrefix`.
3. Omitting `k22RowMajorAddrMap` (`k22φ`) on `mkGenK22OutputState concreteExtWitnessParams`
   completes and fails `AfterNotifyExtDispatchWithChPrefix`. -/
theorem deepep_gap6_negative_controls_concrete_witness :
    let E := concreteExtWitnessParams
    let σ_G := mkGenK22OutputState E.toDispatchParams (mkGarbageSendHeadState 2)
    ¬ DRF sharedWriteCrossRankLaunch (mkGarbageSendHeadState 2) ∧
    (let σ_noVal := transportStateUnderAddrValMap (k22RowMajorAddrMap 2) (fun _ c => c) σ_G;
     Completes (memRoutedExtK23Launch 2 2 6) σ_noVal ∧
     (∀ s f23, Run (memRoutedExtK23Launch 2 2 6) ((memRoutedExtK23Launch 2 2 6).initial σ_noVal) s f23 →
       Complete f23 → ¬ AfterNotifyExtDispatchWithChPrefix E f23.mem)) ∧
    (let σ_noAddr := transportStateUnderAddrValMap id k22RegionValMapInv σ_G;
     Completes (memRoutedExtK23Launch 2 2 6) σ_noAddr ∧
     (∀ s f23, Run (memRoutedExtK23Launch 2 2 6) ((memRoutedExtK23Launch 2 2 6).initial σ_noAddr) s f23 →
       Complete f23 → ¬ AfterNotifyExtDispatchWithChPrefix E f23.mem)) := by
  intro E σ_G
  have hPos : 0 < E.toDispatchParams.routeLen ⟨0, by decide⟩ ⟨0, by decide⟩ := by
    have hEq : E.toDispatchParams.routeLen ⟨0, by decide⟩ ⟨0, by decide⟩ = 3 := by
      unfold DispatchParams.routeLen DispatchParams.routeTokens DispatchParams.tokenToRank
        DispatchParams.ownsExpert DispatchParams.numLocalExperts
      simp [E, ExtendedDispatchParams.toDispatchParams, concreteExtWitnessParams, List.finRange]
    omega
  exact ⟨neg_multiRank_sharedCell_not_drf (mkGarbageSendHeadState 2),
    neg_k23_without_int32ValMap_fails_post E σ_G
      (mkGenK22OutputState_satisfies_entry E.toDispatchParams _) ⟨0, by decide⟩ ⟨0, by decide⟩ hPos,
    neg_k23_without_rowMajorAddrMap_fails_post⟩

end NegativeControls

/-! ## 6. Axiom Footprint & Trust-Assumption Audits -/

#axiomsClean multiRankDisjoint_project
#axiomsClean multiRankDisjoint_drf
#axiomsClean multiRankDisjoint_noFault
#axiomsClean multiRankDisjoint_canComplete
#axiomsClean multiRankDisjoint_completes
#axiomsClean multiRankDisjoint_soundLaunch
#axiomsClean multiRankGenK22_correct
#axiomsClean multiRankGenK22_correct_noSound
#axiomsClean k22RowMajorAddrMap_eq_deepepChainAddrMap_on_k22
#axiomsClean k22RowMajorAddrMap_leftInvOn
#axiomsClean k22RowMajorAddrMap_injOn
#axiomsClean genK22MultiRankPost_discharges_rowMajorInt32EntryForK23
#axiomsClean k22RowMajorInt32Entry_transport_discharges_memRoutedExtK23
#axiomsClean deepep_genK22_to_k23_and_chain_repaired
#axiomsClean deepep_genK22_to_k23_and_chain_completes
#axiomsClean k22Launch_rankLocalLaunch
#axiomsClean k22Launch_satisfies_genK22CorrectOf
#axiomsClean k22RowMajorInt32Launch_rankLocalLaunch
#axiomsClean k22RowMajorInt32Launch_satisfies_genK22CorrectOf
#axiomsClean deepep_gap6_multirank_genK22_concrete_witness
#axiomsClean neg_multiRank_sharedCell_not_drf
#axiomsClean neg_k23_without_int32ValMap_fails_post
#axiomsClean neg_k23_without_rowMajorAddrMap_fails_post
#axiomsClean deepep_gap6_negative_controls_concrete_witness

/-- info: Trust assumptions used by multiRankGenK22_correct:
  none -/
#guard_msgs in #print_trust_assumptions multiRankGenK22_correct

/-- info: Trust assumptions used by multiRankGenK22_correct_noSound:
  none -/
#guard_msgs in #print_trust_assumptions multiRankGenK22_correct_noSound

/-- info: Trust assumptions used by k22RowMajorInt32Entry_transport_discharges_memRoutedExtK23:
  none -/
#guard_msgs in #print_trust_assumptions k22RowMajorInt32Entry_transport_discharges_memRoutedExtK23

/-- info: Trust assumptions used by deepep_genK22_to_k23_and_chain_repaired:
  none -/
#guard_msgs in #print_trust_assumptions deepep_genK22_to_k23_and_chain_repaired

/-- info: Trust assumptions used by deepep_genK22_to_k23_and_chain_completes:
  none -/
#guard_msgs in #print_trust_assumptions deepep_genK22_to_k23_and_chain_completes

/-- info: Trust assumptions used by deepep_gap6_multirank_genK22_concrete_witness:
  none -/
#guard_msgs in #print_trust_assumptions deepep_gap6_multirank_genK22_concrete_witness

/-- info: Trust assumptions used by deepep_gap6_negative_controls_concrete_witness:
  none -/
#guard_msgs in #print_trust_assumptions deepep_gap6_negative_controls_concrete_witness

end VeriTile.Bench.TileScaleDeepEPV1Combine.MultiRankGenK22Bridge
