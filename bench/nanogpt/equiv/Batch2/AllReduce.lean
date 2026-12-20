import bench.nanogpt.equiv.Batch2.Common
import VeriTile.Triton.DSL.BoolTerms
import bench.nanogpt.allreduce.triton_dist.Proofs.Correct
import bench.nanogpt.allreduce.tilescale.Negatives

/-!
# Multi-Rank Cross-Frontend Equivalence for nanoGPT DDP AllReduce (#223 Batch 2)

Proves multi-rank `VeriTile.Equiv.DistEquiv` and `VeriTile.Equiv.DistCrossFrontendEquiv`
between:
- **Triton-distributed** (`bench/nanogpt/allreduce/triton_dist/Proofs/Correct.lean`):
  the signed Q1(a)-repaired one-shot push launches `OneShot` (`nbi = false`, 1D tiling,
  `oneShot_repaired_implementsAll`) and `OneShot_TMA` (`nbi = true`, 2D TMA tiling,
  `oneShotTMA_repaired_implementsAll`), and
- **TileScale** (`bench/nanogpt/allreduce/tilescale/{Kernels,Correct,Negatives}.lean`):
  the verbatim `tilescale { ... }` ASTs `oneShotProgram` (`oneShotLaunch`, `oneShot_correct`)
  and `twoShotProgram` (`twoShotLaunch`, `twoShot_correct`), accepted through the
  **pin-guarded verbatim-AST recognizer** `compileTileScaleAllReduce` (which checks
  `p.noncoherentLoadsAccepted` and exact AST equality to `oneShotProgram` / `twoShotProgram`,
  returning `none` on any quotation mutation, and dispatches to the landed `oneShotLaunch` /
  `twoShotLaunch` models), transported to the shared physical region layout
  (`ar_input` / `ar_output`) via the sound region-renaming isomorphism `renameLaunch` for
  plain-access launches.

Includes:
- `allReduce_oneShot_distEquiv` and `allReduce_oneShot_distCrossFrontendEquiv`:
  Triton-dist `OneShot` (`nbi = false`, 1D) ≡ TileScale `oneShotProgram` on EVERY `init : DistState`.
- `allReduce_oneShotTMA_distEquiv` and `allReduce_oneShotTMA_distCrossFrontendEquiv`:
  Triton-dist `OneShot_TMA` (`nbi = true`, 2D TMA) ≡ TileScale `oneShotProgram` on EVERY `init : DistState`.
- `allReduce_twoShot_distEquiv` and `allReduce_twoShot_distCrossFrontendEquiv`:
  Triton-dist `OneShot` / `OneShot_TMA` ≡ TileScale `twoShotProgram` on every aligned in-place `init`.
- `allReduce_ddpMean_distEquiv`: S7 `ddpMean` corollary agreeing across all three pairs.
- `allReduce_twoShot_droppedTail_not_distEquiv` and `allReduce_twoShot_droppedTail_not_distCrossFrontendEquiv`:
  universal (`∀ P₂`) distributed refutation on `W = 2, N = 5` (`N % W = 1 ≠ 0`) where TileScale
  `twoShotProgram` silently drops tail element `e = 4` (`1 ≠ 4`), while
- `allReduce_negInit_positive`: on the exact same `W = 2, N = 5` `allReduceNegInit` state,
  TileScale `oneShotProgram` (`blockN = 1, numCtas = 5`) PASSES `DistCrossFrontendEquiv`
  against Triton-dist `OneShot`!
- `allReduce_mutOneShotProgram_rejected`: committed mutated-quotation-with-old-pin control
  (`#2328` pattern) showing that mutating `oneShotProgram` causes `compileTileScaleAllReduce` and
  `tileScaleAllReduceLaunch` to return `none` and `tileScaleAllReduceFrontend.complete` to be
  uninhabited (`False`).

Zero `open private`, zero `native_decide`, zero `sorry`, `#print_trust_assumptions: none`.
-/

namespace VeriTile.Bench.NanoGPT.Equiv.Batch2.AllReduce

open VeriTile.Triton VeriTile.Dist VeriTile.Equiv
open VeriTile.Bench.NanoGPT.AllReduceTritonDist
open VeriTile.Bench.NanoGPT.Equiv.Batch2
open scoped BigOperators

open VeriTile.Bench.NanoGPT

noncomputable section

/-! ## Section 1: Region-Renaming Transport for Plain-Access Distributed Launches -/

/-- Rename only the `RegionName` component of an `Addr`, preserving `space` and `offset`. -/
def renameAddr (ρ : RegionName ≃ RegionName) (p : Addr) : Addr :=
  { p with region := ρ p.region }

@[simp] theorem renameAddr_symm_apply (ρ : RegionName ≃ RegionName) (p : Addr) :
    renameAddr ρ.symm (renameAddr ρ p) = p := by
  cases p; simp [renameAddr]

@[simp] theorem renameAddr_apply_symm (ρ : RegionName ≃ RegionName) (p : Addr) :
    renameAddr ρ (renameAddr ρ.symm p) = p := by
  cases p; simp [renameAddr]

theorem renameAddr_inj (ρ : RegionName ≃ RegionName) {p q : Addr}
    (h : renameAddr ρ p = renameAddr ρ q) : p = q := by
  have := congrArg (renameAddr ρ.symm) h
  simpa using this

/-- Transport a `DistState` along a region bijection `ρ`. -/
def renameDistState (ρ : RegionName ≃ RegionName) (s : DistState) : DistState :=
  { s with cell := fun p => s.cell (renameAddr ρ.symm p) }

@[simp] theorem renameDistState_symm_apply (ρ : RegionName ≃ RegionName) (s : DistState) :
    renameDistState ρ.symm (renameDistState ρ s) = s := by
  cases s; simp [renameDistState]

@[simp] theorem renameDistState_apply_symm (ρ : RegionName ≃ RegionName) (s : DistState) :
    renameDistState ρ (renameDistState ρ.symm s) = s := by
  cases s; simp [renameDistState]

theorem renameDistState_putCell (ρ : RegionName ≃ RegionName) (s : DistState)
    (p : Addr) (v : MemCell) :
    renameDistState ρ (DistState.putCell s p v) =
      DistState.putCell (renameDistState ρ s) (renameAddr ρ p) v := by
  cases s
  simp only [renameDistState, DistState.putCell]
  congr 1
  funext q
  by_cases hq : q = renameAddr ρ p
  · subst hq
    simp [Function.update]
  · have hne : renameAddr ρ.symm q ≠ p := fun h => hq (by rw [← h]; simp)
    simp [Function.update, hq, hne]

/-- Rename addresses inside an `Event` (only plain `.access` events are used by plain launches). -/
def renameEvent (ρ : RegionName ≃ RegionName) : Event → Event
  | .access k p m => .access k (renameAddr ρ p) m
  | e => e

def renameEmission (ρ : RegionName ≃ RegionName) (e : Emission) : Emission :=
  { e with event := renameEvent ρ e.event }

def renameNext {P : Type} (ρ : RegionName ≃ RegionName) : Next P → Next P
  | .finish => .finish
  | .emitGroup h t k => .emitGroup (renameEmission ρ h) (t.map (renameEmission ρ)) k

def renameCursor {P : Type} (ρ : RegionName ≃ RegionName) : Cursor P → Cursor P
  | .ready pc => .ready pc
  | .waiting h t k => .waiting (renameEmission ρ h) (t.map (renameEmission ρ)) k

def renameOcc (ρ : RegionName ≃ RegionName) : Occurrence → Occurrence
  | .segment a r w => .segment a (renameAddr ρ '' r) (renameAddr ρ '' w)
  | .issued a e => .issued a (renameEmission ρ e)
  | .delivered a tr st => .delivered a tr st

/-- Plain-access emission predicate: either a plain load or a plain store. -/
def IsPlainEmission (e : Emission) : Prop :=
  (∃ p, e.event = .access .load p .plain ∧ e.data = .noValue) ∨
  (∃ p v, e.event = .access .store p .plain ∧ e.data = .store v)

private theorem isPlainEmission_rename (ρ : RegionName ≃ RegionName) {e : Emission}
    (h : IsPlainEmission e) : IsPlainEmission (renameEmission ρ e) := by
  rcases h with ⟨p, hev, hdata⟩ | ⟨p, v, hev, hdata⟩
  · exact Or.inl ⟨renameAddr ρ p, by simp [renameEmission, renameEvent, hev], hdata⟩
  · exact Or.inr ⟨renameAddr ρ p, v, by simp [renameEmission, renameEvent, hev], hdata⟩

private theorem renameEmission_symm_of_plain (ρ : RegionName ≃ RegionName) {e : Emission}
    (h : IsPlainEmission e) : renameEmission ρ.symm (renameEmission ρ e) = e := by
  cases e with
  | mk actor ev data =>
    rcases h with ⟨p, hev, _⟩ | ⟨p, v, hev, _⟩
    all_goals
      simp only at hev
      subst hev
      simp [renameEmission, renameEvent]

/-- Dummy `DistState` used as a canonical argument for memory-independent `PlainLaunch.next`. -/
def dummyDistState : DistState where
  numRanks := 0
  cell _ := .of .nat 0
  context _ := AllReduceTritonDist.Proofs.plainAgentCtx

/-- Launch invariant characterizing plain-access launches (`oneShotLaunch`, `twoShotLaunch`). -/
structure PlainLaunch {P : Type} (l : Launch P) : Prop where
  cells_eq : l.cells = AllReduceTritonDist.Proofs.plainCellWrites
  reach_global : l.reach = .global
  seg_idle : ∀ a pc, (l.program a).segment pc = VeriTile.Dist.Protocol.idleSegment a
  next_mem_indep : ∀ a pc σ₁ σ₂, (l.program a).next pc σ₁ = (l.program a).next pc σ₂
  next_plain : ∀ a pc h t k, (l.program a).next pc dummyDistState = .emitGroup h t k →
    t = [] ∧ IsPlainEmission h

/-- Region-renamed launch for a plain-access launch `l`. -/
def renameLaunch {P : Type} (ρ : RegionName ≃ RegionName) (l : Launch P) : Launch P where
  program a := ⟨fun _ => VeriTile.Dist.Protocol.idleSegment a, fun pc _ => renameNext ρ ((l.program a).next pc dummyDistState)⟩
  start := l.start
  symm r := l.symm (ρ.symm r)
  reach := .global
  gridRank := l.gridRank
  abstractInitial := l.abstractInitial
  roster := l.roster
  cells := AllReduceTritonDist.Proofs.plainCellWrites

private theorem plainLaunch_rename {P : Type} {l : Launch P} (hl : PlainLaunch l)
    (ρ : RegionName ≃ RegionName) : PlainLaunch (renameLaunch ρ l) where
  cells_eq := rfl
  reach_global := rfl
  seg_idle _ _ := rfl
  next_mem_indep _ _ _ _ := rfl
  next_plain a pc h t k heq := by
    simp only [renameLaunch] at heq
    cases hn : (l.program a).next pc dummyDistState with
    | finish => simp [hn, renameNext] at heq
    | emitGroup h0 t0 k0 =>
      simp only [hn, renameNext, Next.emitGroup.injEq] at heq
      obtain ⟨rfl, rfl, _⟩ := heq
      obtain ⟨rfl, hp⟩ := hl.next_plain a pc h0 t0 k0 hn
      exact ⟨rfl, isPlainEmission_rename ρ hp⟩

private theorem renameLaunch_symm_eq {P : Type} {l : Launch P} (hl : PlainLaunch l)
    (ρ : RegionName ≃ RegionName) :
    renameLaunch ρ.symm (renameLaunch ρ l) = l := by
  cases l with
  | mk program start symm reach gridRank abstractInitial roster cells =>
    have hcells : cells = AllReduceTritonDist.Proofs.plainCellWrites := hl.cells_eq
    have hreach : reach = .global := hl.reach_global
    subst hcells hreach
    unfold renameLaunch
    congr 1
    · funext a
      cases hp : program a with
      | mk seg next =>
        congr 1
        · funext pc
          have hs := hl.seg_idle a pc
          simpa [hp] using hs.symm
        · funext pc σ
          have hmi := hl.next_mem_indep a pc dummyDistState σ
          simp only [hp] at hmi ⊢
          rw [← hmi]
          cases hn : next pc dummyDistState with
          | finish => rfl
          | emitGroup h0 t0 k0 =>
            have hpl := hl.next_plain a pc h0 t0 k0 (by simpa [hp] using hn)
            obtain ⟨rfl, hp0⟩ := hpl
            simp [renameNext, renameEmission_symm_of_plain ρ hp0]
    · funext r
      simp

/-- Reachable-configuration invariant for a `PlainLaunch`: empty pending list, no initiates,
and every waiting cursor holds a singleton plain emission. -/
private structure PlainConfig {P : Type} (c : Config P) : Prop where
  pend_empty : c.pending = []
  no_init : AllReduceTileScale.NoInitiates c.history
  wait_plain : ∀ a h t k, c.pc a = some (.waiting h t k) → t = [] ∧ IsPlainEmission h

private def renameConfig {P : Type} (ρ : RegionName ≃ RegionName) (c : Config P) : Config P where
  mem := renameDistState ρ c.mem
  history := c.history.map (renameOcc ρ)
  pending := []
  pc a := (c.pc a).map (renameCursor ρ)

private theorem accessibleAt_rename (ρ : RegionName ≃ RegionName) (symm : RegionName → Bool)
    (a : Agent) (p : Addr) :
    AccessibleAt (fun r => symm (ρ.symm r)) a (renameAddr ρ p) ↔ AccessibleAt symm a p := by
  cases p
  simp [AccessibleAt, Accessible, renameAddr]

private theorem noInitiates_rename (ρ : RegionName ≃ RegionName) {h : History}
    (hh : AllReduceTileScale.NoInitiates h) : AllReduceTileScale.NoInitiates (h.map (renameOcc ρ)) := by
  intro x hx b tr hev
  obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
  cases y with
  | segment a r w => simp [renameOcc, Occurrence.event?] at hev
  | delivered a t st => simp [renameOcc, Occurrence.event?] at hev
  | issued a e =>
    simp only [renameOcc, Occurrence.event?, Option.some.injEq, Prod.mk.injEq] at hev
    cases he : e.event with
    | initiate tr' =>
      exact hh (.issued a e) hy e.actor tr' (by simp [Occurrence.event?, he])
    | access _ _ _ => simp [renameEmission, renameEvent, he] at hev
    | fence _ => simp [renameEmission, renameEvent, he] at hev
    | wait _ _ _ _ => simp [renameEmission, renameEvent, he] at hev
    | bump _ => simp [renameEmission, renameEvent, he] at hev
    | complete _ => simp [renameEmission, renameEvent, he] at hev

private theorem not_inFlight_of_noInitiates_local {h : History} (hh : AllReduceTileScale.NoInitiates h) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p :=
  AllReduceTileScale.not_inFlight_of_noInitiates hh p

private theorem not_pendingFence_of_pend_nil {m : Machine} (hp : m.pending = []) (x : Emission) :
    ¬ PendingFence m x := by
  rintro (⟨old, hold, _⟩ | ⟨_, old, hold, _⟩) <;>
    (change old ∈ m.pending at hold; rw [hp] at hold; simp at hold)

private theorem plainLaunch_step_transport {P : Type} {l : Launch P} (hl : PlainLaunch l)
    (ρ : RegionName ≃ RegionName) {c c' : Config P} {ch : Choice}
    (hc : PlainConfig c) (hst : step l c ch c') :
    PlainConfig c' ∧ step (renameLaunch ρ l) (renameConfig ρ c) ch (renameConfig ρ c') := by
  cases hst with
  | @segment a pc seg mem atPC code owner access success =>
    have hseg : seg = VeriTile.Dist.Protocol.idleSegment a := code.trans (hl.seg_idle a pc)
    subst hseg
    simp only [VeriTile.Dist.Protocol.idleSegment, Option.some.injEq] at success
    subst success
    have hpc' : (renameConfig ρ c).pc a = some (.ready pc) := by
      simp [renameConfig, atPC, renameCursor]
    have hnext_eq : (l.program a).next pc c.mem = (l.program a).next pc dummyDistState :=
      hl.next_mem_indep a pc c.mem dummyDistState
    have hpc_upd :
        (fun a' => ((Function.update c.pc a (((l.program a).next pc c.mem).cursor)) a').map (renameCursor ρ)) =
        Function.update (renameConfig ρ c).pc a (((renameLaunch ρ l).program a).next pc (renameConfig ρ c).mem).cursor := by
      funext a'
      by_cases ha : a' = a
      · subst ha
        simp only [Function.update_self, renameLaunch, hnext_eq]
        cases (l.program a').next pc dummyDistState <;> rfl
      · simp [Function.update_of_ne ha, renameConfig]
    have hno' : AllReduceTileScale.NoInitiates (c.history ++ [.segment a ∅ ∅]) := by
      intro x hx b t hev
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hc.no_init x hx b t hev
      · simp [Occurrence.event?] at hev
    have hwait' : ∀ a' h t k, Function.update c.pc a (((l.program a).next pc c.mem).cursor) a' =
        some (.waiting h t k) → t = [] ∧ IsPlainEmission h := by
      intro a' h t k hcur
      by_cases ha : a' = a
      · subst ha
        simp only [Function.update_self, hnext_eq] at hcur
        cases hn : (l.program a').next pc dummyDistState with
        | finish => simp [hn, Next.cursor] at hcur
        | emitGroup h0 t0 k0 =>
          simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hcur
          obtain ⟨rfl, rfl, _⟩ := hcur
          exact hl.next_plain a' pc h0 t0 k0 hn
      · simp only [Function.update_of_ne ha] at hcur
        exact hc.wait_plain a' h t k hcur
    have hStep : step (renameLaunch ρ l) (renameConfig ρ c) (.agent a)
        ⟨⟨(renameConfig ρ c).mem, (renameConfig ρ c).history ++ [.segment a ∅ ∅], []⟩,
         Function.update (renameConfig ρ c).pc a
           (((renameLaunch ρ l).program a).next pc (renameConfig ρ c).mem).cursor⟩ :=
      step.segment (seg := VeriTile.Dist.Protocol.idleSegment a) hpc' rfl rfl (by simp [VeriTile.Dist.Protocol.idleSegment]) rfl
    have hCfgEq :
        renameConfig ρ { c with
          mem := c.mem
          history := c.history ++ [.segment a ∅ ∅]
          pc := Function.update c.pc a (((l.program a).next pc c.mem).cursor) } =
        ⟨⟨(renameConfig ρ c).mem, (renameConfig ρ c).history ++ [.segment a ∅ ∅], []⟩,
         Function.update (renameConfig ρ c).pc a
           (((renameLaunch ρ l).program a).next pc (renameConfig ρ c).mem).cursor⟩ := by
      simp only [renameConfig, List.map_append, List.map_singleton, renameOcc, Set.image_empty, hpc_upd]
    refine ⟨⟨hc.pend_empty, hno', hwait'⟩, ?_⟩
    dsimp only [VeriTile.Dist.Protocol.idleSegment]
    rw [hCfgEq]
    exact hStep
  | @fire a h t k final values atPC owned events =>
    obtain ⟨rfl, hpl⟩ := hc.wait_plain a h t k atPC
    cases events with
    | cons hacc _ _ hfire hrest =>
      cases hrest with
      | nil =>
        have hpc' : (renameConfig ρ c).pc a =
            some (.waiting (renameEmission ρ h) [] k) := by
          simp [renameConfig, atPC, renameCursor]
        have howned' : ∀ x ∈ [renameEmission ρ h], x.actor.within a := by
          intro x hx
          simp only [List.mem_singleton] at hx; subst hx
          exact owned h List.mem_cons_self
        have hno_ren : AllReduceTileScale.NoInitiates (renameConfig ρ c).history :=
          noInitiates_rename ρ hc.no_init
        rcases hpl with ⟨p, hev, hdata⟩ | ⟨p, v, hev, hdata⟩
        · -- Plain load
          cases h with
          | mk actor ev data =>
            simp only at hev hdata; subst hev hdata
            cases hfire with
            | load =>
              have hno' : AllReduceTileScale.NoInitiates (c.history ++ [.issued a ⟨actor, .access .load p .plain, .noValue⟩]) := by
                intro x hx b tr hev'
                simp only [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact hc.no_init x hx b tr hev'
                · simp [Occurrence.event?] at hev'
              have hwait' : ∀ a' h' t' k',
                  Function.update c.pc a (some (.ready (k [some (c.mem.cell p)]))) a' =
                    some (.waiting h' t' k') → t' = [] ∧ IsPlainEmission h' := by
                intro a' h' t' k' hcur
                by_cases ha : a' = a
                · subst ha; simp at hcur
                · simp only [Function.update_of_ne ha] at hcur
                  exact hc.wait_plain a' h' t' k' hcur
              have hacc' : (renameEmission ρ ⟨actor, .access .load p .plain, .noValue⟩).event.AccessibleBy
                  (renameLaunch ρ l).symm actor := by
                intro k' q m hmem
                simp only [renameEmission, renameEvent, Event.accesses, List.mem_singleton,
                  Prod.mk.injEq] at hmem
                rcases hmem with ⟨_, rfl, _⟩
                exact (accessibleAt_rename ρ l.symm actor p).mpr (hacc .load p .plain (by simp [Event.accesses]))
              have hfire' : Fire (renameLaunch ρ l) (renameConfig ρ c).toMachine
                  (renameEmission ρ ⟨actor, .access .load p .plain, .noValue⟩)
                  (renameConfig ρ c).mem [] (some (c.mem.cell p)) := by
                have hcell : (renameConfig ρ c).mem.cell (renameAddr ρ p) = c.mem.cell p := by
                  simp [renameConfig, renameDistState]
                rw [← hcell]
                exact Fire.load actor (renameAddr ρ p) .plain
              have hStep := step.fire hpc' howned'
                (FireGroup.cons hacc'
                  (fun _ q _ _ => not_inFlight_of_noInitiates_local hno_ren q)
                  (not_pendingFence_of_pend_nil rfl _)
                  hfire' (FireGroup.nil _))
              have hCfgEq :
                  renameConfig ρ ⟨⟨c.mem, c.history ++ [.issued a ⟨actor, .access .load p .plain, .noValue⟩], c.pending⟩,
                    Function.update c.pc a (some (.ready (k [some (c.mem.cell p)])))⟩ =
                  ⟨⟨(renameConfig ρ c).mem,
                    (renameConfig ρ c).history ++ [.issued a (renameEmission ρ ⟨actor, .access .load p .plain, .noValue⟩)],
                    []⟩,
                    Function.update (renameConfig ρ c).pc a (some (.ready (k [some (c.mem.cell p)])))⟩ := by
                simp only [renameConfig, List.map_append, List.map_singleton, renameOcc]
                congr 1; funext a'
                by_cases ha : a' = a
                · subst ha; simp [renameCursor]
                · simp [Function.update_of_ne ha]
              refine ⟨⟨hc.pend_empty, hno', hwait'⟩, ?_⟩
              rw [hCfgEq]
              exact hStep
        · -- Plain store
          cases h with
          | mk actor ev data =>
            simp only at hev hdata; subst hev hdata
            cases hfire with
            | store =>
              have hno' : AllReduceTileScale.NoInitiates (c.history ++ [.issued a ⟨actor, .access .store p .plain, .store v⟩]) := by
                intro x hx b tr hev'
                simp only [List.mem_append, List.mem_singleton] at hx
                rcases hx with hx | rfl
                · exact hc.no_init x hx b tr hev'
                · simp [Occurrence.event?] at hev'
              have hwait' : ∀ a' h' t' k',
                  Function.update c.pc a (some (.ready (k [none]))) a' =
                    some (.waiting h' t' k') → t' = [] ∧ IsPlainEmission h' := by
                intro a' h' t' k' hcur
                by_cases ha : a' = a
                · subst ha; simp at hcur
                · simp only [Function.update_of_ne ha] at hcur
                  exact hc.wait_plain a' h' t' k' hcur
              have hacc' : (renameEmission ρ ⟨actor, .access .store p .plain, .store v⟩).event.AccessibleBy
                  (renameLaunch ρ l).symm actor := by
                intro k' q m hmem
                simp only [renameEmission, renameEvent, Event.accesses, List.mem_singleton,
                  Prod.mk.injEq] at hmem
                rcases hmem with ⟨_, rfl, _⟩
                exact (accessibleAt_rename ρ l.symm actor p).mpr (hacc .store p .plain (by simp [Event.accesses]))
              have hfire' : Fire (renameLaunch ρ l) (renameConfig ρ c).toMachine
                  (renameEmission ρ ⟨actor, .access .store p .plain, .store v⟩)
                  (DistState.putCell (renameConfig ρ c).mem (renameAddr ρ p) v) [] none :=
                Fire.store actor (renameAddr ρ p) .plain v
              have hStep := step.fire hpc' howned'
                (FireGroup.cons hacc'
                  (fun _ q _ _ => not_inFlight_of_noInitiates_local hno_ren q)
                  (not_pendingFence_of_pend_nil rfl _)
                  hfire' (FireGroup.nil _))
              have hmemEq : renameDistState ρ (l.cells.put c.mem p v) =
                  DistState.putCell (renameConfig ρ c).mem (renameAddr ρ p) v := by
                rw [hl.cells_eq]
                exact renameDistState_putCell ρ c.mem p v
              have hCfgEq :
                  renameConfig ρ ⟨⟨l.cells.put c.mem p v,
                    c.history ++ [.issued a ⟨actor, .access .store p .plain, .store v⟩], c.pending⟩,
                    Function.update c.pc a (some (.ready (k [none])))⟩ =
                  ⟨⟨DistState.putCell (renameConfig ρ c).mem (renameAddr ρ p) v,
                    (renameConfig ρ c).history ++ [.issued a (renameEmission ρ ⟨actor, .access .store p .plain, .store v⟩)],
                    []⟩,
                    Function.update (renameConfig ρ c).pc a (some (.ready (k [none])))⟩ := by
                simp only [renameConfig, List.map_append, List.map_singleton, renameOcc, hmemEq]
                congr 1; funext a'
                by_cases ha : a' = a
                · subst ha; simp [renameCursor]
                · simp [Function.update_of_ne ha]
              refine ⟨⟨hc.pend_empty, hno', hwait'⟩, ?_⟩
              rw [hCfgEq]
              exact hStep
  | @deliver pre post o _ _ outstanding =>
    rw [hc.pend_empty] at outstanding
    cases pre <;> cases outstanding

private theorem plainConfig_initial {P : Type} (l : Launch P) (s : DistState) :
    PlainConfig (l.initial s) where
  pend_empty := rfl
  no_init := by simp [AllReduceTileScale.NoInitiates, Launch.initial]
  wait_plain a h t k hcur := by
    simp only [Launch.initial] at hcur
    cases hs : l.start a <;> simp [hs] at hcur

private theorem renameConfig_initial {P : Type} (ρ : RegionName ≃ RegionName)
    (l : Launch P) (s : DistState) :
    renameConfig ρ (l.initial s) = (renameLaunch ρ l).initial (renameDistState ρ s) := by
  simp only [renameConfig, Launch.initial, renameLaunch]
  congr 1
  funext a
  cases l.start a <;> rfl

private theorem plainLaunch_run_transport {P : Type} {l : Launch P} (hl : PlainLaunch l)
    (ρ : RegionName ≃ RegionName) {s : DistState} {sched : Schedule} {f : Config P}
    (hrun : Run l (l.initial s) sched f) :
    PlainConfig f ∧
      Run (renameLaunch ρ l) ((renameLaunch ρ l).initial (renameDistState ρ s)) sched (renameConfig ρ f) := by
  suffices h : ∀ {c₀ c : Config P} {sc : Schedule},
      PlainConfig c₀ → Run l c₀ sc c →
      PlainConfig c ∧ Run (renameLaunch ρ l) (renameConfig ρ c₀) sc (renameConfig ρ c) by
    have ⟨hp, hr⟩ := h (plainConfig_initial l s) hrun
    rw [renameConfig_initial] at hr
    exact ⟨hp, hr⟩
  intro c₀ c sc hc₀ hrun'
  induction hrun' with
  | nil => exact ⟨hc₀, .nil _⟩
  | @cons s₁ s₂ s₃ ch rest hst _ ih =>
    obtain ⟨hc₂, hst'⟩ := plainLaunch_step_transport hl ρ hc₀ hst
    obtain ⟨hc₃, hrest'⟩ := ih hc₂
    exact ⟨hc₃, .cons hst' hrest'⟩

private theorem complete_renameConfig_iff {P : Type} (ρ : RegionName ≃ RegionName)
    {c : Config P} (hc : PlainConfig c) :
    Complete (renameConfig ρ c) ↔ Complete c := by
  constructor
  · rintro ⟨hpc, _⟩
    refine ⟨fun a => ?_, fun o ho => by rw [hc.pend_empty] at ho; cases ho⟩
    have ha := hpc a
    simp only [renameConfig] at ha
    cases hca : c.pc a <;> simp [hca] at ha ⊢
  · rintro ⟨hpc, _⟩
    refine ⟨fun a => ?_, fun o ho => by cases ho⟩
    simp [renameConfig, hpc a]

/-- **Region-Renaming Completeness Equivalence:**
For any `PlainLaunch l` and region bijection `ρ`, complete runs of `renameLaunch ρ l` from `s`
correspond 1-to-1 with complete runs of `l` from `renameDistState ρ.symm s`. -/
theorem renameLaunch_complete_iff {P : Type} {l : Launch P} (hl : PlainLaunch l)
    (ρ : RegionName ≃ RegionName) (s : DistState) (mem : Addr → MemCell) :
    (∃ sched f, Run (renameLaunch ρ l) ((renameLaunch ρ l).initial s) sched f ∧ Complete f ∧ f.mem.cell = mem) ↔
    (∃ sched f₀, Run l (l.initial (renameDistState ρ.symm s)) sched f₀ ∧ Complete f₀ ∧
      (fun p => f₀.mem.cell (renameAddr ρ.symm p)) = mem) := by
  constructor
  · rintro ⟨sched, f, hrun, hcomp, rfl⟩
    have hl' : PlainLaunch (renameLaunch ρ l) := plainLaunch_rename hl ρ
    obtain ⟨hf, hrun0⟩ := plainLaunch_run_transport hl' ρ.symm hrun
    rw [renameLaunch_symm_eq hl ρ] at hrun0
    refine ⟨sched, renameConfig ρ.symm f, hrun0, (complete_renameConfig_iff ρ.symm hf).mpr hcomp, ?_⟩
    funext p
    simp [renameConfig, renameDistState]
  · rintro ⟨sched, f₀, hrun0, hcomp0, rfl⟩
    obtain ⟨hf₀, hrun⟩ := plainLaunch_run_transport hl ρ hrun0
    rw [renameDistState_apply_symm] at hrun
    refine ⟨sched, renameConfig ρ f₀, hrun, (complete_renameConfig_iff ρ hf₀).mpr hcomp0, rfl⟩

/-! ## Section 2: `PlainLaunch` Proofs for TileScale `oneShotLaunch` and `twoShotLaunch` -/

theorem oneShotLaunch_plain (G : AllReduceTileScale.Geom) : PlainLaunch (AllReduceTileScale.oneShotLaunch G AllReduceTritonDist.Proofs.plainCellWrites) where
  cells_eq := rfl
  reach_global := rfl
  seg_idle _ _ := rfl
  next_mem_indep _ _ _ _ := rfl
  next_plain a pc h t k heq := by
    simp only [AllReduceTileScale.oneShotLaunch] at heq
    cases pc with
    | done => simp [AllReduceTileScale.oneShotStep] at heq
    | ldReduce r bx j q acc =>
      simp only [AllReduceTileScale.oneShotStep] at heq
      split_ifs at heq <;>
        (cases heq; exact ⟨rfl, Or.inl ⟨AllReduceTileScale.mcastAddr q (AllReduceTileScale.oneShotOffset G bx j), rfl, rfl⟩⟩)
    | storeResult r bx j val =>
      simp only [AllReduceTileScale.oneShotStep] at heq
      split_ifs at heq <;>
        (cases heq; exact ⟨rfl, Or.inr ⟨AllReduceTileScale.resultAddr r (AllReduceTileScale.oneShotOffset G bx j), MemCell.real val, rfl, rfl⟩⟩)

theorem twoShotLaunch_plain (G : AllReduceTileScale.Geom) : PlainLaunch (AllReduceTileScale.twoShotLaunch G AllReduceTritonDist.Proofs.plainCellWrites) where
  cells_eq := rfl
  reach_global := rfl
  seg_idle _ _ := rfl
  next_mem_indep _ _ _ _ := rfl
  next_plain a pc h t k heq := by
    simp only [AllReduceTileScale.twoShotLaunch] at heq
    cases pc with
    | done => simp [AllReduceTileScale.twoShotStep] at heq
    | ldReduce r bx j q acc =>
      simp only [AllReduceTileScale.twoShotStep] at heq
      split_ifs at heq <;>
        (cases heq; exact ⟨rfl, Or.inl ⟨AllReduceTileScale.mcastAddr q (AllReduceTileScale.twoShotOffset G r bx j), rfl, rfl⟩⟩)
    | mmStore r bx j q val =>
      simp only [AllReduceTileScale.twoShotStep] at heq
      split_ifs at heq <;>
        (cases heq; exact ⟨rfl, Or.inr ⟨AllReduceTileScale.mcastAddr q (AllReduceTileScale.twoShotOffset G r bx j), MemCell.real val, rfl, rfl⟩⟩)

/-! ## Section 3: Region Bijections & Shared Output Address List -/

/-- Region bijection mapping TileScale's `(mcast_buf, result)` onto Triton-distributed's
`(ar_input, ar_output)` so both launches share the exact same physical input & output cells! -/
def ρOneShot : RegionName ≃ RegionName :=
  (Equiv.swap AllReduceTileScale.mcastReg AllReduceTritonDist.Proofs.inputReg).trans (Equiv.swap AllReduceTileScale.resultReg AllReduceTritonDist.Proofs.outputReg)

private theorem mcastReg_ne_resultReg : AllReduceTileScale.mcastReg ≠ AllReduceTileScale.resultReg := by
  intro h; simp [AllReduceTileScale.mcastReg, AllReduceTileScale.resultReg] at h

private theorem mcastReg_ne_outputReg : AllReduceTileScale.mcastReg ≠ AllReduceTritonDist.Proofs.outputReg := by
  intro h; simp [AllReduceTileScale.mcastReg, AllReduceTritonDist.Proofs.outputReg] at h

private theorem inputReg_ne_resultReg : AllReduceTritonDist.Proofs.inputReg ≠ AllReduceTileScale.resultReg := by
  intro h; simp [AllReduceTritonDist.Proofs.inputReg, AllReduceTileScale.resultReg] at h

private theorem inputReg_ne_outputReg : AllReduceTritonDist.Proofs.inputReg ≠ AllReduceTritonDist.Proofs.outputReg := by
  intro h; simp [AllReduceTritonDist.Proofs.inputReg, AllReduceTritonDist.Proofs.outputReg] at h

@[simp] theorem ρOneShot_mcast : ρOneShot AllReduceTileScale.mcastReg = AllReduceTritonDist.Proofs.inputReg := by
  simp [ρOneShot, Equiv.swap_apply_left, Equiv.swap_apply_of_ne_of_ne inputReg_ne_resultReg inputReg_ne_outputReg]

@[simp] theorem ρOneShot_result : ρOneShot AllReduceTileScale.resultReg = AllReduceTritonDist.Proofs.outputReg := by
  simp [ρOneShot, Equiv.swap_apply_of_ne_of_ne mcastReg_ne_resultReg.symm inputReg_ne_resultReg.symm,
    Equiv.swap_apply_left]

@[simp] theorem ρOneShot_symm_input : ρOneShot.symm AllReduceTritonDist.Proofs.inputReg = AllReduceTileScale.mcastReg := by
  rw [← ρOneShot_mcast]
  exact ρOneShot.symm_apply_apply _

@[simp] theorem ρOneShot_symm_output : ρOneShot.symm AllReduceTritonDist.Proofs.outputReg = AllReduceTileScale.resultReg := by
  rw [← ρOneShot_result]
  exact ρOneShot.symm_apply_apply _

/-- Region bijection mapping TileScale `two_shot`'s in-place `mcast_buf` onto `ar_output`. -/
def ρTwoShot : RegionName ≃ RegionName :=
  Equiv.swap AllReduceTileScale.mcastReg AllReduceTritonDist.Proofs.outputReg

@[simp] theorem ρTwoShot_mcast : ρTwoShot AllReduceTileScale.mcastReg = AllReduceTritonDist.Proofs.outputReg := by
  simp [ρTwoShot]

@[simp] theorem ρTwoShot_symm_output : ρTwoShot.symm AllReduceTritonDist.Proofs.outputReg = AllReduceTileScale.mcastReg := by
  simp [ρTwoShot]

/-- Canonical list of all `W × nElems` physical output addresses `ar_output[r, e]` across every
rank `r : Fin W` and every element `e : Fin nElems`. -/
def allReduceOutputs (W nElems : Nat) : List Addr :=
  (List.finRange W).flatMap fun r =>
    (List.finRange nElems).map fun e => ⟨.global r.val, AllReduceTritonDist.Proofs.outputReg, e.val⟩

theorem mem_allReduceOutputs_iff {W nElems : Nat} {a : Addr} :
    a ∈ allReduceOutputs W nElems ↔
      ∃ (r : Fin W) (e : Fin nElems), a = ⟨.global r.val, AllReduceTritonDist.Proofs.outputReg, e.val⟩ := by
  simp [allReduceOutputs, eq_comm]

/-! ## Section 4: Direct Multi-Rank `DistEquiv` Theorems -/

/-- Witness that `l` has at least one complete run from `s`. -/
def HasCompleteRun {P : Type} (l : Launch P) (s : DistState) : Prop :=
  ∃ sched f, Run l (l.initial s) sched f ∧ Complete f

private theorem hasCompleteRun_of_completes {P : Type} {l : Launch P} {s : DistState}
    (h : Completes l s) : HasCompleteRun l s :=
  let ⟨sc, f, hr, hc, _⟩ := h; ⟨sc, f, hr, hc⟩

/-- Helper proving `DistEquiv l₁ l₂ s obs` whenever both launches complete and every complete run
of either launch produces the exact same observation vector `expected`. -/
private theorem distEquiv_of_unique_obs {P Q ι : Type} {l₁ : Launch P} {l₂ : Launch Q}
    {s : DistState} {obs : (Addr → MemCell) → ι} (expected : ι)
    (h1_comp : HasCompleteRun l₁ s) (h2_comp : HasCompleteRun l₂ s)
    (h1_val : ∀ sched f, Run l₁ (l₁.initial s) sched f → Complete f → obs f.mem.cell = expected)
    (h2_val : ∀ sched f, Run l₂ (l₂.initial s) sched f → Complete f → obs f.mem.cell = expected) :
    DistEquiv l₁ l₂ s obs := by
  intro out
  constructor
  · rintro ⟨sched₁, f₁, run₁, comp₁, rfl⟩
    obtain ⟨sched₂, f₂, run₂, comp₂⟩ := h2_comp
    exact ⟨sched₂, f₂, run₂, comp₂, (h2_val sched₂ f₂ run₂ comp₂).trans (h1_val sched₁ f₁ run₁ comp₁).symm⟩
  · rintro ⟨sched₂, f₂, run₂, comp₂, rfl⟩
    obtain ⟨sched₁, f₁, run₁, comp₁⟩ := h1_comp
    exact ⟨sched₁, f₁, run₁, comp₁, (h1_val sched₁ f₁ run₁ comp₁).trans (h2_val sched₂ f₂ run₂ comp₂).symm⟩

/-- Helper: observed output vector of any complete run of Triton-distributed `launch G nbi`. -/
private theorem td_complete_obs (G : AllReduceTritonDist.Proofs.Geom) (nbi : Bool) (init : DistState)
    {sched : Schedule} {f : Config (AllReduceTritonDist.Proofs.PC G)}
    (hrun : Run (AllReduceTritonDist.Proofs.launch G nbi AllReduceTritonDist.Proofs.plainCellWrites) ((AllReduceTritonDist.Proofs.launch G nbi AllReduceTritonDist.Proofs.plainCellWrites).initial init) sched f)
    (hcomp : Complete f)
    (i : Fin (allReduceOutputs G.W G.nElems).length) :
    f.mem.cell ((allReduceOutputs G.W G.nElems).get i) =
      MemCell.real (∑ q : Fin G.W,
        AllReduceTritonDist.Proofs.cellReal (init.cell ⟨.global q.val, AllReduceTritonDist.Proofs.inputReg, ((allReduceOutputs G.W G.nElems).get i).offset⟩)) := by
  have hmem : (allReduceOutputs G.W G.nElems).get i ∈ allReduceOutputs G.W G.nElems := List.get_mem _ _
  obtain ⟨r, e, heq⟩ := mem_allReduceOutputs_iff.mp hmem
  rw [heq]
  have himp := AllReduceTritonDist.Proofs.implementsAll G nbi AllReduceTritonDist.Proofs.plainCellWrites init
  have hval := (himp.2 sched f hrun hcomp r e).2.1
  simpa [AllReduceTritonDist.Proofs.outputAddr, AllReduceTritonDist.Proofs.inputTensor, AllReduceTritonDist.Proofs.inputAddr] using hval

/-- Helper: observed output vector of any complete run of region-renamed TileScale `oneShotLaunch`. -/
private theorem ts_oneShot_renamed_complete_obs (G_ts : AllReduceTileScale.Geom) (hV : AllReduceTileScale.OneShotValid G_ts)
    (init : DistState)
    {sched : Schedule} {f : Config AllReduceTileScale.OneShotPC}
    (hrun : Run (renameLaunch ρOneShot (AllReduceTileScale.oneShotLaunch G_ts AllReduceTritonDist.Proofs.plainCellWrites))
      ((renameLaunch ρOneShot (AllReduceTileScale.oneShotLaunch G_ts AllReduceTritonDist.Proofs.plainCellWrites)).initial init) sched f)
    (hcomp : Complete f)
    (i : Fin (allReduceOutputs G_ts.W G_ts.nElems).length) :
    f.mem.cell ((allReduceOutputs G_ts.W G_ts.nElems).get i) =
      MemCell.real (∑ q : Fin G_ts.W,
        AllReduceTritonDist.Proofs.cellReal (init.cell ⟨.global q.val, AllReduceTritonDist.Proofs.inputReg, ((allReduceOutputs G_ts.W G_ts.nElems).get i).offset⟩)) := by
  have hmem : (allReduceOutputs G_ts.W G_ts.nElems).get i ∈ allReduceOutputs G_ts.W G_ts.nElems := List.get_mem _ _
  obtain ⟨r, e, heq⟩ := mem_allReduceOutputs_iff.mp hmem
  obtain ⟨sched₀, f₀, hrun₀, hcomp₀, hcellEq⟩ :=
    (renameLaunch_complete_iff (oneShotLaunch_plain G_ts) ρOneShot init f.mem.cell).mp
      ⟨sched, f, hrun, hcomp, rfl⟩
  have hpost := (AllReduceTileScale.oneShot_implementsAll G_ts hV AllReduceTritonDist.Proofs.plainCellWrites (renameDistState ρOneShot.symm init)).2
    sched₀ f₀ hrun₀ hcomp₀
  have hval := (hpost.1 r e).1
  rw [heq, ← hcellEq]
  dsimp only
  have hrenOut : renameAddr ρOneShot.symm ⟨.global r.val, AllReduceTritonDist.Proofs.outputReg, e.val⟩ = AllReduceTileScale.resultAddr r.val e.val := by
    simp [renameAddr, AllReduceTileScale.resultAddr]
  rw [hrenOut, hval]
  congr 1

/-- Helper: completeness of region-renamed TileScale `oneShotLaunch`. -/
private theorem ts_oneShot_renamed_completes (G_ts : AllReduceTileScale.Geom) (hV : AllReduceTileScale.OneShotValid G_ts)
    (init : DistState) :
    HasCompleteRun (renameLaunch ρOneShot (AllReduceTileScale.oneShotLaunch G_ts AllReduceTritonDist.Proofs.plainCellWrites)) init := by
  have _ := hV
  obtain ⟨sched₀, f₀, hrun₀, hcomp₀, _⟩ :=
    AllReduceTileScale.oneShot_completes G_ts AllReduceTritonDist.Proofs.plainCellWrites (renameDistState ρOneShot.symm init)
  obtain ⟨sched, f, hrun, hcomp, _⟩ :=
    (renameLaunch_complete_iff (oneShotLaunch_plain G_ts) ρOneShot init
      (fun p => f₀.mem.cell (renameAddr ρOneShot.symm p))).mpr ⟨sched₀, f₀, hrun₀, hcomp₀, rfl⟩
  exact ⟨sched, f, hrun, hcomp⟩

/-- **Multi-Rank `DistEquiv` (Triton-dist `OneShot` 1D ≡ TileScale `one_shot`):**
For ANY `W, numCtas_triton, numCtas_ts, nElems, blockSize_triton, blockN_ts` with `OneShotValid G_ts`
and ANY initial multi-rank state `init : DistState`, Triton-distributed's signed `OneShot` (`nbi = false`)
and region-aligned TileScale `oneShotLaunch` satisfy frozen `VeriTile.Equiv.DistEquiv` across every
rank `r : Fin W` and every element `e : Fin nElems`. -/
theorem allReduce_oneShot_distEquiv
    (W numCtasT numCtasL nElems blockT blockL : Nat)
    (hW : 0 < W) (hCtasT : 0 < numCtasT) (hCtasL : 0 < numCtasL)
    (hElems : 0 < nElems) (hBT : 0 < blockT) (hBL : 0 < blockL)
    (hValidTS : AllReduceTileScale.OneShotValid ⟨W, numCtasL, blockL, nElems, hW, hCtasL, hBL, hElems⟩)
    (init : DistState) :
    let gT := AllReduceTritonDist.Proofs.Geom.oneShot1D W numCtasT nElems blockT hW hCtasT hElems hBT
    let gL : AllReduceTileScale.Geom := ⟨W, numCtasL, blockL, nElems, hW, hCtasL, hBL, hElems⟩
    DistEquiv (AllReduceTritonDist.Proofs.launch gT false AllReduceTritonDist.Proofs.plainCellWrites)
      (renameLaunch ρOneShot (AllReduceTileScale.oneShotLaunch gL AllReduceTritonDist.Proofs.plainCellWrites)) init
      (fun mem (i : Fin (allReduceOutputs W nElems).length) => mem ((allReduceOutputs W nElems).get i)) := by
  intro gT gL
  have ⟨_, _, hcompT⟩ := AllReduceTritonDist.Proofs.oneShot_repaired_implementsAll W numCtasT nElems blockT
    hW hCtasT hElems hBT AllReduceTritonDist.Proofs.plainCellWrites init
  have hcompL := ts_oneShot_renamed_completes gL hValidTS init
  exact distEquiv_of_unique_obs
    (fun i : Fin (allReduceOutputs W nElems).length =>
      MemCell.real (∑ q : Fin W,
        AllReduceTritonDist.Proofs.cellReal (init.cell ⟨.global q.val, AllReduceTritonDist.Proofs.inputReg, ((allReduceOutputs W nElems).get i).offset⟩)))
    (hasCompleteRun_of_completes hcompT) hcompL
    (fun _ _ hrun hcomp => funext fun i => td_complete_obs gT false init hrun hcomp i)
    (fun _ _ hrun hcomp => funext fun i => ts_oneShot_renamed_complete_obs gL hValidTS init hrun hcomp i)

/-- **Multi-Rank `DistEquiv` (Triton-dist `OneShot_TMA` 2D ≡ TileScale `one_shot`):**
For ANY 2D TMA geometry `(M, N, blockM, blockN)` with `nElems = M * N` and `OneShotValid gL`,
and ANY initial multi-rank state `init : DistState`, Triton-distributed's signed `OneShot_TMA`
(`nbi = true`) and region-aligned TileScale `oneShotLaunch` satisfy frozen `DistEquiv`. -/
theorem allReduce_oneShotTMA_distEquiv
    (W numCtasT numCtasL M N blockM blockNT blockNL : Nat)
    (hW : 0 < W) (hCtasT : 0 < numCtasT) (hCtasL : 0 < numCtasL)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < blockM) (hBNT : 0 < blockNT) (hBNL : 0 < blockNL)
    (hValidTS : AllReduceTileScale.OneShotValid ⟨W, numCtasL, blockNL, M * N, hW, hCtasL, hBNL, Nat.mul_pos hM hN⟩)
    (init : DistState) :
    let gT := AllReduceTritonDist.Proofs.Geom.oneShotTMA2D W numCtasT M N blockM blockNT hW hCtasT hM hN hBM hBNT
    let gL : AllReduceTileScale.Geom := ⟨W, numCtasL, blockNL, M * N, hW, hCtasL, hBNL, Nat.mul_pos hM hN⟩
    DistEquiv (AllReduceTritonDist.Proofs.launch gT true AllReduceTritonDist.Proofs.plainCellWrites)
      (renameLaunch ρOneShot (AllReduceTileScale.oneShotLaunch gL AllReduceTritonDist.Proofs.plainCellWrites)) init
      (fun mem (i : Fin (allReduceOutputs W (M * N)).length) => mem ((allReduceOutputs W (M * N)).get i)) := by
  intro gT gL
  have ⟨_, _, hcompT⟩ := AllReduceTritonDist.Proofs.oneShotTMA_repaired_implementsAll W numCtasT M N blockM blockNT
    hW hCtasT hM hN hBM hBNT AllReduceTritonDist.Proofs.plainCellWrites init
  have hcompL := ts_oneShot_renamed_completes gL hValidTS init
  exact distEquiv_of_unique_obs
    (fun i : Fin (allReduceOutputs W (M * N)).length =>
      MemCell.real (∑ q : Fin W,
        AllReduceTritonDist.Proofs.cellReal (init.cell ⟨.global q.val, AllReduceTritonDist.Proofs.inputReg, ((allReduceOutputs W (M * N)).get i).offset⟩)))
    (hasCompleteRun_of_completes hcompT) hcompL
    (fun _ _ hrun hcomp => funext fun i => td_complete_obs gT true init hrun hcomp i)
    (fun _ _ hrun hcomp => funext fun i => ts_oneShot_renamed_complete_obs gL hValidTS init hrun hcomp i)

/-- In-place buffer alignment precondition comparing out-of-place Triton-dist (`ar_input → ar_output`)
against in-place TileScale `two_shot` (`ar_output → ar_output`). -/
def InPlaceAligned (W nElems : Nat) (init : DistState) : Prop :=
  ∀ (r : Fin W) (e : Fin nElems),
    init.cell ⟨.global r.val, AllReduceTritonDist.Proofs.outputReg, e.val⟩ =
      init.cell ⟨.global r.val, AllReduceTritonDist.Proofs.inputReg, e.val⟩

private theorem ts_twoShot_renamed_complete_obs (G_ts : AllReduceTileScale.Geom) (hV : AllReduceTileScale.TwoShotValid G_ts)
    (init : DistState) (hAlign : InPlaceAligned G_ts.W G_ts.nElems init)
    {sched : Schedule} {f : Config AllReduceTileScale.TwoShotPC}
    (hrun : Run (renameLaunch ρTwoShot (AllReduceTileScale.twoShotLaunch G_ts AllReduceTritonDist.Proofs.plainCellWrites))
      ((renameLaunch ρTwoShot (AllReduceTileScale.twoShotLaunch G_ts AllReduceTritonDist.Proofs.plainCellWrites)).initial init) sched f)
    (hcomp : Complete f)
    (i : Fin (allReduceOutputs G_ts.W G_ts.nElems).length) :
    f.mem.cell ((allReduceOutputs G_ts.W G_ts.nElems).get i) =
      MemCell.real (∑ q : Fin G_ts.W,
        AllReduceTritonDist.Proofs.cellReal (init.cell ⟨.global q.val, AllReduceTritonDist.Proofs.inputReg, ((allReduceOutputs G_ts.W G_ts.nElems).get i).offset⟩)) := by
  have hmem : (allReduceOutputs G_ts.W G_ts.nElems).get i ∈ allReduceOutputs G_ts.W G_ts.nElems := List.get_mem _ _
  obtain ⟨r, e, heq⟩ := mem_allReduceOutputs_iff.mp hmem
  obtain ⟨sched₀, f₀, hrun₀, hcomp₀, hcellEq⟩ :=
    (renameLaunch_complete_iff (twoShotLaunch_plain G_ts) ρTwoShot init f.mem.cell).mp
      ⟨sched, f, hrun, hcomp, rfl⟩
  have hpost := (AllReduceTileScale.twoShot_implementsAll G_ts hV AllReduceTritonDist.Proofs.plainCellWrites (renameDistState ρTwoShot.symm init)).2
    sched₀ f₀ hrun₀ hcomp₀
  have hval := (hpost.1 r e).1
  rw [heq, ← hcellEq]
  dsimp only
  have hrenOut : renameAddr ρTwoShot.symm ⟨.global r.val, AllReduceTritonDist.Proofs.outputReg, e.val⟩ = AllReduceTileScale.mcastAddr r.val e.val := by
    simp [renameAddr, AllReduceTileScale.mcastAddr]
  rw [hrenOut, hval]
  congr 1
  refine Finset.sum_congr rfl fun q _ => ?_
  have hrenIn : renameAddr ρTwoShot (AllReduceTileScale.mcastAddr q.val e.val) = ⟨.global q.val, AllReduceTritonDist.Proofs.outputReg, e.val⟩ := by
    simp [renameAddr, AllReduceTileScale.mcastAddr]
  simp only [AllReduceTileScale.mcastTensor, renameDistState, Equiv.symm_symm, hrenIn, hAlign q e]
  rfl

private theorem ts_twoShot_renamed_completes (G_ts : AllReduceTileScale.Geom) (hV : AllReduceTileScale.TwoShotValid G_ts)
    (init : DistState) :
    HasCompleteRun (renameLaunch ρTwoShot (AllReduceTileScale.twoShotLaunch G_ts AllReduceTritonDist.Proofs.plainCellWrites)) init := by
  obtain ⟨sched₀, f₀, hrun₀, hcomp₀, _⟩ :=
    AllReduceTileScale.twoShot_completes G_ts hV AllReduceTritonDist.Proofs.plainCellWrites (renameDistState ρTwoShot.symm init)
  obtain ⟨sched, f, hrun, hcomp, _⟩ :=
    (renameLaunch_complete_iff (twoShotLaunch_plain G_ts) ρTwoShot init
      (fun p => f₀.mem.cell (renameAddr ρTwoShot.symm p))).mpr ⟨sched₀, f₀, hrun₀, hcomp₀, rfl⟩
  exact ⟨sched, f, hrun, hcomp⟩

/-- **Multi-Rank `DistEquiv` (Triton-dist `OneShot` / `OneShot_TMA` ≡ TileScale `two_shot`):**
For any geometry `gT` (1D or 2D TMA) and `gL` with matching `W, nElems` and `TwoShotValid gL`,
and every in-place aligned `init : DistState`, Triton-distributed and TileScale `twoShotLaunch`
satisfy frozen `DistEquiv`. -/
theorem allReduce_twoShot_distEquiv
    (gT : AllReduceTritonDist.Proofs.Geom) (nbi : Bool) (gL : AllReduceTileScale.Geom)
    (hW : gT.W = gL.W) (hN : gT.nElems = gL.nElems)
    (hValidTS : AllReduceTileScale.TwoShotValid gL)
    (init : DistState) (hAlign : InPlaceAligned gL.W gL.nElems init) :
    DistEquiv (AllReduceTritonDist.Proofs.launch gT nbi AllReduceTritonDist.Proofs.plainCellWrites)
      (renameLaunch ρTwoShot (AllReduceTileScale.twoShotLaunch gL AllReduceTritonDist.Proofs.plainCellWrites)) init
      (fun mem (i : Fin (allReduceOutputs gL.W gL.nElems).length) => mem ((allReduceOutputs gL.W gL.nElems).get i)) := by
  have hcompT := hasCompleteRun_of_completes (AllReduceTritonDist.Proofs.completes gT nbi AllReduceTritonDist.Proofs.plainCellWrites init)
  have hcompL := ts_twoShot_renamed_completes gL hValidTS init
  refine distEquiv_of_unique_obs
    (fun i : Fin (allReduceOutputs gL.W gL.nElems).length =>
      MemCell.real (∑ q : Fin gL.W,
        AllReduceTritonDist.Proofs.cellReal (init.cell ⟨.global q.val, AllReduceTritonDist.Proofs.inputReg, ((allReduceOutputs gL.W gL.nElems).get i).offset⟩)))
    hcompT hcompL ?_
    (fun _ _ hrun hcomp => funext fun i => ts_twoShot_renamed_complete_obs gL hValidTS init hAlign hrun hcomp i)
  intro sched f hrun hcomp
  funext i
  have hmem : (allReduceOutputs gL.W gL.nElems).get i ∈ allReduceOutputs gL.W gL.nElems := List.get_mem _ _
  obtain ⟨r, e, heq⟩ := mem_allReduceOutputs_iff.mp hmem
  have hobs := td_complete_obs gT nbi init hrun hcomp
    ⟨i.val, by rw [hW, hN]; exact i.isLt⟩
  have hget : (allReduceOutputs gT.W gT.nElems).get ⟨i.val, by rw [hW, hN]; exact i.isLt⟩ =
      (allReduceOutputs gL.W gL.nElems).get i := by
    rcases gT with ⟨W1, C1, N1, hW1, hC1, hN1, o1⟩
    rcases gL with ⟨W2, C2, B2, N2, hW2, hC2, hB2, hN2⟩
    dsimp only at hW hN
    subst hW; subst hN; rfl
  rw [hget] at hobs
  rw [hobs, heq]
  congr 1
  rcases gT with ⟨W1, C1, N1, hW1, hC1, hN1, o1⟩
  rcases gL with ⟨W2, C2, B2, N2, hW2, hC2, hB2, hN2⟩
  dsimp only at hW
  subst hW
  rfl

/-! ## Section 5: Pin-Guarded `DistCrossFrontendEquiv` Packaging (Triton-dist vs TileScale) -/

/-- Triton-distributed AllReduce source program descriptor. -/
structure TritonDistAllReduceProg where
  geom : AllReduceTritonDist.Proofs.Geom
  nbi : Bool

/-- Distributed frontend semantics for Triton-distributed AllReduce (`OneShot` and `OneShot_TMA`),
directly backed by the landed S4 `launch`. -/
def tritonDistAllReduceFrontend : DistFrontendSemantics TritonDistAllReduceProg where
  outputs p := allReduceOutputs p.geom.W p.geom.nElems
  complete p s mem :=
    ∃ sched final,
      Run (AllReduceTritonDist.Proofs.launch p.geom p.nbi AllReduceTritonDist.Proofs.plainCellWrites)
        ((AllReduceTritonDist.Proofs.launch p.geom p.nbi AllReduceTritonDist.Proofs.plainCellWrites).initial s) sched final ∧
      Complete final ∧ final.mem.cell = mem

/-- Existentially boxed Triton-distributed PC type so `OneShot` and `OneShot_TMA` share one projection
over a fixed `AllReduceTritonDist.Proofs.Geom`. -/
def tritonDistAllReduceProjection (G : AllReduceTritonDist.Proofs.Geom) :
    DistSegmentProjection (P := AllReduceTritonDist.Proofs.PC G) tritonDistAllReduceFrontend where
  lower p :=
    open Classical in
    if h : p.geom = G then some (AllReduceTritonDist.Proofs.launch G p.nbi AllReduceTritonDist.Proofs.plainCellWrites) else none
  adequate p l hl s mem := by
    split_ifs at hl with h
    cases hl; subst h; rfl

/-- Recognized TileScale AllReduce variant produced by the pin-guarded verbatim-AST recognizer
`compileTileScaleAllReduce`. Mutating any call, slice, or store in `oneShotProgram` or
`twoShotProgram` breaks exact AST equality and yields `none`. -/
inductive TileScaleAllReduceKind where
  | oneShot
  | twoShot
  deriving DecidableEq

/-- Pin-guarded verbatim-AST recognizer for the quoted `tilescale { ... }` programs in
`bench/nanogpt/allreduce/tilescale/Kernels.lean`: checks `p.noncoherentLoadsAccepted` and exact
AST equality to `oneShotProgram` or `twoShotProgram` (returning `none` on any quotation mutation)
and dispatches to the landed `oneShotLaunch` / `twoShotLaunch` models. -/
def compileTileScaleAllReduce (p : TileLang.Program) : Option TileScaleAllReduceKind :=
  open Classical in
  if p.noncoherentLoadsAccepted then
    if p = AllReduceTileScale.oneShotProgram then some .oneShot
    else if p = AllReduceTileScale.twoShotProgram then some .twoShot
    else none
  else none

private theorem oneShotProgram_ne_twoShotProgram : AllReduceTileScale.oneShotProgram ≠ AllReduceTileScale.twoShotProgram := by
  intro h
  have hc := congrArg (fun p => (AllReduceTileScale.programInvokes p).map Prod.fst) h
  dsimp only at hc
  rw [AllReduceTileScale.oneShotProgram_calls.1, AllReduceTileScale.twoShotProgram_calls.1] at hc
  exact absurd hc (by decide)

theorem compileTileScaleAllReduce_oneShot :
    compileTileScaleAllReduce AllReduceTileScale.oneShotProgram = some .oneShot := by
  have hnc : AllReduceTileScale.oneShotProgram.noncoherentLoadsAccepted = true := AllReduceTileScale.programs_noncoherent_ok.1
  simp [compileTileScaleAllReduce, hnc]

theorem compileTileScaleAllReduce_twoShot :
    compileTileScaleAllReduce AllReduceTileScale.twoShotProgram = some .twoShot := by
  have hnc : AllReduceTileScale.twoShotProgram.noncoherentLoadsAccepted = true := AllReduceTileScale.programs_noncoherent_ok.2.2.2.1
  have hne : AllReduceTileScale.twoShotProgram ≠ AllReduceTileScale.oneShotProgram := oneShotProgram_ne_twoShotProgram.symm
  simp [compileTileScaleAllReduce, hnc, hne]

/-- Sum PC type supporting both TileScale `one_shot` (`OneShotPC`) and `two_shot` (`TwoShotPC`)
inside a single unified `DistSegmentProjection` (enabling `∀ P₂` refutations comparing `twoShotProgram`
and `oneShotProgram` on the exact same `DistFrontendSemantics`!). -/
abbrev TileScaleARPC := Sum AllReduceTileScale.OneShotPC AllReduceTileScale.TwoShotPC

/-- Embed a `Launch P` into `Launch (P ⊕ Q)` on the left summand. -/
private def mapPCNext {P Q : Type} (f : P → Q) : Next P → Next Q
  | .finish => .finish
  | .emitGroup h t k => .emitGroup h t (fun vs => f (k vs))

private def mapPCCursor {P Q : Type} (f : P → Q) : Cursor P → Cursor Q
  | .ready pc => .ready (f pc)
  | .waiting h t k => .waiting h t (fun vs => f (k vs))

private def mapPCConfig {P Q : Type} (f : P → Q) (c : Config P) : Config Q where
  mem := c.mem
  history := c.history
  pending := c.pending
  pc a := (c.pc a).map (mapPCCursor f)

def embedLeftLaunch {P Q : Type} (l : Launch P) : Launch (Sum P Q) where
  program a :=
    ⟨fun | .inl pc => (l.program a).segment pc | .inr _ => VeriTile.Dist.Protocol.idleSegment a,
     fun | .inl pc, σ => mapPCNext Sum.inl ((l.program a).next pc σ) | .inr _, _ => .finish⟩
  start a := (l.start a).map Sum.inl
  symm := l.symm
  reach := .global
  gridRank := l.gridRank
  abstractInitial := l.abstractInitial
  roster := l.roster
  cells := l.cells

def embedRightLaunch {P Q : Type} (l : Launch Q) : Launch (Sum P Q) where
  program a :=
    ⟨fun | .inr pc => (l.program a).segment pc | .inl _ => VeriTile.Dist.Protocol.idleSegment a,
     fun | .inr pc, σ => mapPCNext Sum.inr ((l.program a).next pc σ) | .inl _, _ => .finish⟩
  start a := (l.start a).map Sum.inr
  symm := l.symm
  reach := .global
  gridRank := l.gridRank
  abstractInitial := l.abstractInitial
  roster := l.roster
  cells := l.cells

private theorem embedLeftLaunch_step_fwd {P Q : Type} {l : Launch P} {c c' : Config P} {ch : Choice}
    (hst : step l c ch c') :
    step (embedLeftLaunch (Q := Q) l) (mapPCConfig (Sum.inl (β := Q)) c) ch (mapPCConfig (Sum.inl (β := Q)) c') := by
  cases hst with
  | @segment a pc seg mem atPC code owner access success =>
    have hpc : (mapPCConfig (Sum.inl (β := Q)) c).pc a = some (.ready (Sum.inl pc)) := by
      simp [mapPCConfig, atPC, mapPCCursor]
    have hupd :
        (fun a' => ((Function.update c.pc a (((l.program a).next pc c.mem).cursor)) a').map (mapPCCursor (Sum.inl (β := Q)))) =
        Function.update (mapPCConfig (Sum.inl (β := Q)) c).pc a ((mapPCNext (Sum.inl (β := Q)) ((l.program a).next pc c.mem)).cursor) := by
      funext a'
      by_cases ha : a' = a
      · subst ha; simp only [Function.update_self]; cases (l.program a').next pc c.mem <;> rfl
      · simp [Function.update_of_ne ha, mapPCConfig]
    have hstep := step.segment (l := embedLeftLaunch (Q := Q) l) hpc code owner access success
    simpa [mapPCConfig, embedLeftLaunch, hupd] using hstep
  | @fire a h t k final values atPC owned events =>
    have hpc : (mapPCConfig (Sum.inl (β := Q)) c).pc a = some (.waiting h t (fun vs => Sum.inl (k vs))) := by
      simp [mapPCConfig, atPC, mapPCCursor]
    have hupd :
        (fun a' => ((Function.update c.pc a (some (.ready (k values)))) a').map (mapPCCursor (Sum.inl (β := Q)))) =
        Function.update (mapPCConfig (Sum.inl (β := Q)) c).pc a (some (.ready (Sum.inl (k values)))) := by
      funext a'
      by_cases ha : a' = a
      · subst ha; simp [mapPCCursor]
      · simp [Function.update_of_ne ha, mapPCConfig]
    have hfg : ∀ {m₁ m₂ : Machine} {xs : List Emission} {vs : List (Option MemCell)},
        FireGroup l a m₁ xs m₂ vs → FireGroup (embedLeftLaunch (Q := Q) l) a m₁ xs m₂ vs := by
      intro m₁ m₂ xs vs hfg0
      induction hfg0 with
      | nil m => exact .nil m
      | cons hacc hfree hord hfire _ ih =>
        refine .cons hacc hfree hord ?_ ih
        cases hfire with
        | load a p m => exact .load a p m
        | store a p m v => exact .store a p m v
        | update a p m f => exact .update a p m f
        | fence a m => exact .fence a m
        | wait a c cmp n m old hread henab => exact .wait a c cmp n m old hread henab
        | bump a b old hread => exact .bump a b old hread
        | discardAdd a p n m old hread => exact .discardAdd a p n m old hread
        | initiate a tr hs => exact .initiate a tr hs
    have hstep := step.fire (l := embedLeftLaunch (Q := Q) l) hpc owned (hfg events)
    simpa [mapPCConfig, hupd] using hstep
  | @deliver pre post o b old hout hbd hcnt hord hdisj hacc hfree =>
    exact step.deliver (l := embedLeftLaunch (Q := Q) l) hout hbd hcnt hord hdisj hacc hfree

private theorem embedLeftLaunch_step_bwd {P Q : Type} {l : Launch P} {c : Config P}
    {c₂ : Config (Sum P Q)} {ch : Choice}
    (hst : step (embedLeftLaunch (Q := Q) l) (mapPCConfig (Sum.inl (β := Q)) c) ch c₂) :
    ∃ c', step l c ch c' ∧ mapPCConfig (Sum.inl (β := Q)) c' = c₂ := by
  cases hst with
  | @segment a pc seg mem atPC code owner access success =>
    simp only [mapPCConfig] at atPC
    cases hca : c.pc a with
    | none => simp [hca] at atPC
    | some cur =>
      cases cur with
      | waiting _ _ _ => simp [hca, mapPCCursor] at atPC
      | ready pc₀ =>
        simp only [hca, Option.map_some, mapPCCursor, Option.some.injEq, Cursor.ready.injEq] at atPC
        subst atPC
        refine ⟨⟨⟨mem, c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)], c.pending⟩,
            Function.update c.pc a (((l.program a).next pc₀ c.mem).cursor)⟩,
          step.segment hca code owner access success, ?_⟩
        simp only [mapPCConfig, embedLeftLaunch]
        congr 1; funext a'
        by_cases ha : a' = a
        · subst ha; simp only [Function.update_self]; cases (l.program a').next pc₀ c.mem <;> rfl
        · simp [Function.update_of_ne ha]
  | @fire a h t k final values atPC owned events =>
    simp only [mapPCConfig] at atPC
    cases hca : c.pc a with
    | none => simp [hca] at atPC
    | some cur =>
      cases cur with
      | ready _ => simp [hca, mapPCCursor] at atPC
      | waiting h₀ t₀ k₀ =>
        simp only [hca, Option.map_some, mapPCCursor, Option.some.injEq, Cursor.waiting.injEq] at atPC
        obtain ⟨rfl, rfl, rfl⟩ := atPC
        have hfg : ∀ {m₁ m₂ : Machine} {xs : List Emission} {vs : List (Option MemCell)},
            FireGroup (embedLeftLaunch (Q := Q) l) a m₁ xs m₂ vs → FireGroup l a m₁ xs m₂ vs := by
          intro m₁ m₂ xs vs hfg0
          induction hfg0 with
          | nil m => exact .nil m
          | cons hacc hfree hord hfire _ ih =>
            refine .cons hacc hfree hord ?_ ih
            cases hfire with
            | load a p m => exact .load a p m
            | store a p m v => exact .store a p m v
            | update a p m f => exact .update a p m f
            | fence a m => exact .fence a m
            | wait a c cmp n m old hread henab => exact .wait a c cmp n m old hread henab
            | bump a b old hread => exact .bump a b old hread
            | discardAdd a p n m old hread => exact .discardAdd a p n m old hread
            | initiate a tr hs => exact .initiate a tr hs
        refine ⟨⟨final, Function.update c.pc a (some (.ready (k₀ values)))⟩,
          step.fire hca owned (hfg events), ?_⟩
        simp only [mapPCConfig]
        congr 1; funext a'
        by_cases ha : a' = a
        · subst ha; simp [mapPCCursor]
        · simp [Function.update_of_ne ha]
  | @deliver pre post o b old hout hbd hcnt hord hdisj hacc hfree =>
    exact ⟨_, step.deliver hout hbd hcnt hord hdisj hacc hfree, rfl⟩

private theorem embedLeftLaunch_complete_iff {P Q : Type} (l : Launch P) (s : DistState)
    (mem : Addr → MemCell) :
    (∃ sched f, Run (embedLeftLaunch (Q := Q) l) ((embedLeftLaunch (Q := Q) l).initial s) sched f ∧
      Complete f ∧ f.mem.cell = mem) ↔
    (∃ sched f₀, Run l (l.initial s) sched f₀ ∧ Complete f₀ ∧ f₀.mem.cell = mem) := by
  have hinit : (embedLeftLaunch (Q := Q) l).initial s = mapPCConfig Sum.inl (l.initial s) := by
    simp only [embedLeftLaunch, Launch.initial, mapPCConfig]
    congr 1; funext a; cases l.start a <;> rfl
  constructor
  · rintro ⟨sched, f, hrun, hcomp, rfl⟩
    rw [hinit] at hrun
    suffices h : ∀ {c₀ : Config P} {f' : Config (Sum P Q)} {sc : Schedule},
        Run (embedLeftLaunch (Q := Q) l) (mapPCConfig Sum.inl c₀) sc f' →
        ∃ f₀, Run l c₀ sc f₀ ∧ mapPCConfig Sum.inl f₀ = f' by
      obtain ⟨f₀, hrun₀, rfl⟩ := h hrun
      refine ⟨sched, f₀, hrun₀, ⟨fun a => ?_, hcomp.2⟩, rfl⟩
      have ha := hcomp.1 a; simp only [mapPCConfig] at ha
      cases hfa : f₀.pc a <;> simp [hfa] at ha ⊢
    intro c₀ f' sc hrun'
    generalize hst₀ : mapPCConfig Sum.inl c₀ = c' at hrun'
    induction hrun' generalizing c₀ with
    | nil => subst hst₀; exact ⟨c₀, .nil _, rfl⟩
    | cons hst _ ih =>
      subst hst₀
      obtain ⟨c₁, hst₁, rfl⟩ := embedLeftLaunch_step_bwd hst
      obtain ⟨f₀, hrest₀, rfl⟩ := ih rfl
      exact ⟨f₀, .cons hst₁ hrest₀, rfl⟩
  · rintro ⟨sched, f₀, hrun₀, hcomp₀, rfl⟩
    suffices h : ∀ {c₀ c₁ : Config P} {sc : Schedule},
        Run l c₀ sc c₁ →
        Run (embedLeftLaunch (Q := Q) l) (mapPCConfig Sum.inl c₀) sc (mapPCConfig Sum.inl c₁) by
      refine ⟨sched, mapPCConfig Sum.inl f₀, ?_, ⟨fun a => by simp [mapPCConfig, hcomp₀.1 a], hcomp₀.2⟩, rfl⟩
      rw [hinit]; exact h hrun₀
    intro c₀ c₁ sc hrun'
    induction hrun' with
    | nil => exact .nil _
    | cons hst _ ih => exact .cons (embedLeftLaunch_step_fwd hst) ih

private theorem embedRightLaunch_step_fwd {P Q : Type} {l : Launch Q} {c c' : Config Q} {ch : Choice}
    (hst : step l c ch c') :
    step (embedRightLaunch (P := P) l) (mapPCConfig (Sum.inr (α := P)) c) ch (mapPCConfig (Sum.inr (α := P)) c') := by
  cases hst with
  | @segment a pc seg mem atPC code owner access success =>
    have hpc : (mapPCConfig (Sum.inr (α := P)) c).pc a = some (.ready (Sum.inr pc)) := by
      simp [mapPCConfig, atPC, mapPCCursor]
    have hupd :
        (fun a' => ((Function.update c.pc a (((l.program a).next pc c.mem).cursor)) a').map (mapPCCursor (Sum.inr (α := P)))) =
        Function.update (mapPCConfig (Sum.inr (α := P)) c).pc a ((mapPCNext (Sum.inr (α := P)) ((l.program a).next pc c.mem)).cursor) := by
      funext a'
      by_cases ha : a' = a
      · subst ha; simp only [Function.update_self]; cases (l.program a').next pc c.mem <;> rfl
      · simp [Function.update_of_ne ha, mapPCConfig]
    have hstep := step.segment (l := embedRightLaunch (P := P) l) hpc code owner access success
    simpa [mapPCConfig, embedRightLaunch, hupd] using hstep
  | @fire a h t k final values atPC owned events =>
    have hpc : (mapPCConfig (Sum.inr (α := P)) c).pc a = some (.waiting h t (fun vs => Sum.inr (k vs))) := by
      simp [mapPCConfig, atPC, mapPCCursor]
    have hupd :
        (fun a' => ((Function.update c.pc a (some (.ready (k values)))) a').map (mapPCCursor (Sum.inr (α := P)))) =
        Function.update (mapPCConfig (Sum.inr (α := P)) c).pc a (some (.ready (Sum.inr (k values)))) := by
      funext a'
      by_cases ha : a' = a
      · subst ha; simp [mapPCCursor]
      · simp [Function.update_of_ne ha, mapPCConfig]
    have hfg : ∀ {m₁ m₂ : Machine} {xs : List Emission} {vs : List (Option MemCell)},
        FireGroup l a m₁ xs m₂ vs → FireGroup (embedRightLaunch (P := P) l) a m₁ xs m₂ vs := by
      intro m₁ m₂ xs vs hfg0
      induction hfg0 with
      | nil m => exact .nil m
      | cons hacc hfree hord hfire _ ih =>
        refine .cons hacc hfree hord ?_ ih
        cases hfire with
        | load a p m => exact .load a p m
        | store a p m v => exact .store a p m v
        | update a p m f => exact .update a p m f
        | fence a m => exact .fence a m
        | wait a c cmp n m old hread henab => exact .wait a c cmp n m old hread henab
        | bump a b old hread => exact .bump a b old hread
        | discardAdd a p n m old hread => exact .discardAdd a p n m old hread
        | initiate a tr hs => exact .initiate a tr hs
    have hstep := step.fire (l := embedRightLaunch (P := P) l) hpc owned (hfg events)
    simpa [mapPCConfig, hupd] using hstep
  | @deliver pre post o b old hout hbd hcnt hord hdisj hacc hfree =>
    exact step.deliver (l := embedRightLaunch (P := P) l) hout hbd hcnt hord hdisj hacc hfree

private theorem embedRightLaunch_step_bwd {P Q : Type} {l : Launch Q} {c : Config Q}
    {c₂ : Config (Sum P Q)} {ch : Choice}
    (hst : step (embedRightLaunch (P := P) l) (mapPCConfig (Sum.inr (α := P)) c) ch c₂) :
    ∃ c', step l c ch c' ∧ mapPCConfig (Sum.inr (α := P)) c' = c₂ := by
  cases hst with
  | @segment a pc seg mem atPC code owner access success =>
    simp only [mapPCConfig] at atPC
    cases hca : c.pc a with
    | none => simp [hca] at atPC
    | some cur =>
      cases cur with
      | waiting _ _ _ => simp [hca, mapPCCursor] at atPC
      | ready pc₀ =>
        simp only [hca, Option.map_some, mapPCCursor, Option.some.injEq, Cursor.ready.injEq] at atPC
        subst atPC
        refine ⟨⟨⟨mem, c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)], c.pending⟩,
            Function.update c.pc a (((l.program a).next pc₀ c.mem).cursor)⟩,
          step.segment hca code owner access success, ?_⟩
        simp only [mapPCConfig, embedRightLaunch]
        congr 1; funext a'
        by_cases ha : a' = a
        · subst ha; simp only [Function.update_self]; cases (l.program a').next pc₀ c.mem <;> rfl
        · simp [Function.update_of_ne ha]
  | @fire a h t k final values atPC owned events =>
    simp only [mapPCConfig] at atPC
    cases hca : c.pc a with
    | none => simp [hca] at atPC
    | some cur =>
      cases cur with
      | ready _ => simp [hca, mapPCCursor] at atPC
      | waiting h₀ t₀ k₀ =>
        simp only [hca, Option.map_some, mapPCCursor, Option.some.injEq, Cursor.waiting.injEq] at atPC
        obtain ⟨rfl, rfl, rfl⟩ := atPC
        have hfg : ∀ {m₁ m₂ : Machine} {xs : List Emission} {vs : List (Option MemCell)},
            FireGroup (embedRightLaunch (P := P) l) a m₁ xs m₂ vs → FireGroup l a m₁ xs m₂ vs := by
          intro m₁ m₂ xs vs hfg0
          induction hfg0 with
          | nil m => exact .nil m
          | cons hacc hfree hord hfire _ ih =>
            refine .cons hacc hfree hord ?_ ih
            cases hfire with
            | load a p m => exact .load a p m
            | store a p m v => exact .store a p m v
            | update a p m f => exact .update a p m f
            | fence a m => exact .fence a m
            | wait a c cmp n m old hread henab => exact .wait a c cmp n m old hread henab
            | bump a b old hread => exact .bump a b old hread
            | discardAdd a p n m old hread => exact .discardAdd a p n m old hread
            | initiate a tr hs => exact .initiate a tr hs
        refine ⟨⟨final, Function.update c.pc a (some (.ready (k₀ values)))⟩,
          step.fire hca owned (hfg events), ?_⟩
        simp only [mapPCConfig]
        congr 1; funext a'
        by_cases ha : a' = a
        · subst ha; simp [mapPCCursor]
        · simp [Function.update_of_ne ha]
  | @deliver pre post o b old hout hbd hcnt hord hdisj hacc hfree =>
    exact ⟨_, step.deliver hout hbd hcnt hord hdisj hacc hfree, rfl⟩

private theorem embedRightLaunch_complete_iff {P Q : Type} (l : Launch Q) (s : DistState)
    (mem : Addr → MemCell) :
    (∃ sched f, Run (embedRightLaunch (P := P) l) ((embedRightLaunch (P := P) l).initial s) sched f ∧
      Complete f ∧ f.mem.cell = mem) ↔
    (∃ sched f₀, Run l (l.initial s) sched f₀ ∧ Complete f₀ ∧ f₀.mem.cell = mem) := by
  have hinit : (embedRightLaunch (P := P) l).initial s = mapPCConfig Sum.inr (l.initial s) := by
    simp only [embedRightLaunch, Launch.initial, mapPCConfig]
    congr 1; funext a; cases l.start a <;> rfl
  constructor
  · rintro ⟨sched, f, hrun, hcomp, rfl⟩
    rw [hinit] at hrun
    suffices h : ∀ {c₀ : Config Q} {f' : Config (Sum P Q)} {sc : Schedule},
        Run (embedRightLaunch (P := P) l) (mapPCConfig Sum.inr c₀) sc f' →
        ∃ f₀, Run l c₀ sc f₀ ∧ mapPCConfig Sum.inr f₀ = f' by
      obtain ⟨f₀, hrun₀, rfl⟩ := h hrun
      refine ⟨sched, f₀, hrun₀, ⟨fun a => ?_, hcomp.2⟩, rfl⟩
      have ha := hcomp.1 a; simp only [mapPCConfig] at ha
      cases hfa : f₀.pc a <;> simp [hfa] at ha ⊢
    intro c₀ f' sc hrun'
    generalize hst₀ : mapPCConfig Sum.inr c₀ = c' at hrun'
    induction hrun' generalizing c₀ with
    | nil => subst hst₀; exact ⟨c₀, .nil _, rfl⟩
    | cons hst _ ih =>
      subst hst₀
      obtain ⟨c₁, hst₁, rfl⟩ := embedRightLaunch_step_bwd hst
      obtain ⟨f₀, hrest₀, rfl⟩ := ih rfl
      exact ⟨f₀, .cons hst₁ hrest₀, rfl⟩
  · rintro ⟨sched, f₀, hrun₀, hcomp₀, rfl⟩
    suffices h : ∀ {c₀ c₁ : Config Q} {sc : Schedule},
        Run l c₀ sc c₁ →
        Run (embedRightLaunch (P := P) l) (mapPCConfig Sum.inr c₀) sc (mapPCConfig Sum.inr c₁) by
      refine ⟨sched, mapPCConfig Sum.inr f₀, ?_, ⟨fun a => by simp [mapPCConfig, hcomp₀.1 a], hcomp₀.2⟩, rfl⟩
      rw [hinit]; exact h hrun₀
    intro c₀ c₁ sc hrun'
    induction hrun' with
    | nil => exact .nil _
    | cons hst _ ih => exact .cons (embedRightLaunch_step_fwd hst) ih

/-- Pin-guarded verbatim-AST TileScale AllReduce launch selector taking
`(Program, AllReduceTileScale.Geom)`: accepts ONLY the pinned quotations `oneShotProgram` /
`twoShotProgram` (returning `none` on any mutation) and dispatches to the landed
`oneShotLaunch` / `twoShotLaunch` models via `renameLaunch`. -/
def tileScaleAllReduceLaunch (p : TileLang.Program) (G : AllReduceTileScale.Geom) : Option (Launch TileScaleARPC) :=
  match compileTileScaleAllReduce p with
  | some .oneShot => some (embedLeftLaunch (renameLaunch ρOneShot (AllReduceTileScale.oneShotLaunch G AllReduceTritonDist.Proofs.plainCellWrites)))
  | some .twoShot => some (embedRightLaunch (renameLaunch ρTwoShot (AllReduceTileScale.twoShotLaunch G AllReduceTritonDist.Proofs.plainCellWrites)))
  | none => none

/-- Pin-guarded `DistFrontendSemantics` for TileScale AllReduce over
`TileLang.Program × AllReduceTileScale.Geom`, backed by `tileScaleAllReduceLaunch`. -/
def tileScaleAllReduceFrontend : DistFrontendSemantics (TileLang.Program × AllReduceTileScale.Geom) where
  outputs pg := allReduceOutputs pg.2.W pg.2.nElems
  complete pg s mem :=
    match tileScaleAllReduceLaunch pg.1 pg.2 with
    | some l => ∃ sched f, Run l (l.initial s) sched f ∧ Complete f ∧ f.mem.cell = mem
    | none => False

/-- Genuine non-vacuous `DistSegmentProjection` for TileScale AllReduce. -/
def tileScaleAllReduceProjection :
    DistSegmentProjection (P := TileScaleARPC) tileScaleAllReduceFrontend where
  lower pg := tileScaleAllReduceLaunch pg.1 pg.2
  adequate pg l hl s mem := by
    simp [tileScaleAllReduceFrontend, hl]

/-- **Headline `DistCrossFrontendEquiv` (Triton-dist `OneShot` 1D ≡ TileScale `oneShotProgram`):**
Multi-rank `DistCrossFrontendEquiv` on every `init : DistState`. -/
theorem allReduce_oneShot_distCrossFrontendEquiv
    (W numCtasT numCtasL nElems blockT blockL : Nat)
    (hW : 0 < W) (hCtasT : 0 < numCtasT) (hCtasL : 0 < numCtasL)
    (hElems : 0 < nElems) (hBT : 0 < blockT) (hBL : 0 < blockL)
    (hValidTS : AllReduceTileScale.OneShotValid ⟨W, numCtasL, blockL, nElems, hW, hCtasL, hBL, hElems⟩)
    (init : DistState) :
    let gT := AllReduceTritonDist.Proofs.Geom.oneShot1D W numCtasT nElems blockT hW hCtasT hElems hBT
    let gL : AllReduceTileScale.Geom := ⟨W, numCtasL, blockL, nElems, hW, hCtasL, hBL, hElems⟩
    DistCrossFrontendEquiv (tritonDistAllReduceProjection gT) tileScaleAllReduceProjection
      ⟨gT, false⟩ (AllReduceTileScale.oneShotProgram, gL) init := by
  intro gT gL
  have hL_low : tileScaleAllReduceProjection.lower (AllReduceTileScale.oneShotProgram, gL) =
      some (embedLeftLaunch (renameLaunch ρOneShot (AllReduceTileScale.oneShotLaunch gL AllReduceTritonDist.Proofs.plainCellWrites))) := by
    simp [tileScaleAllReduceProjection, tileScaleAllReduceLaunch, compileTileScaleAllReduce_oneShot]
  have hT_low : (tritonDistAllReduceProjection gT).lower ⟨gT, false⟩ =
      some (AllReduceTritonDist.Proofs.launch gT false AllReduceTritonDist.Proofs.plainCellWrites) := by
    simp [tritonDistAllReduceProjection]
  have hde := allReduce_oneShot_distEquiv W numCtasT numCtasL nElems blockT blockL
    hW hCtasT hCtasL hElems hBT hBL hValidTS init
  have ⟨_, _, hcompT⟩ := AllReduceTritonDist.Proofs.oneShot_repaired_implementsAll W numCtasT nElems blockT
    hW hCtasT hElems hBT AllReduceTritonDist.Proofs.plainCellWrites init
  have hcompL := ts_oneShot_renamed_completes gL hValidTS init
  obtain ⟨scT, fT, hrT, hcT, _⟩ := hcompT
  obtain ⟨scL, fL, hrL, hcL⟩ := hcompL
  obtain ⟨scL', fL', hrL', hcL', hmemL'⟩ :=
    (embedLeftLaunch_complete_iff (Q := AllReduceTileScale.TwoShotPC) _ init fL.mem.cell).mpr ⟨scL, fL, hrL, hcL, rfl⟩
  refine ⟨AllReduceTritonDist.Proofs.launch gT false AllReduceTritonDist.Proofs.plainCellWrites,
    embedLeftLaunch (renameLaunch ρOneShot (AllReduceTileScale.oneShotLaunch gL AllReduceTritonDist.Proofs.plainCellWrites)),
    hT_low, hL_low, rfl, ⟨fT.mem.cell, scT, fT, hrT, hcT, rfl⟩,
    ⟨fL.mem.cell, by simp [tileScaleAllReduceFrontend, tileScaleAllReduceLaunch,
      compileTileScaleAllReduce_oneShot]; exact ⟨scL', fL', hrL', hcL', hmemL'⟩⟩, ?_⟩
  intro out
  change CompleteOutput (AllReduceTritonDist.Proofs.launch gT false AllReduceTritonDist.Proofs.plainCellWrites) init
      (fun mem (i : Fin (allReduceOutputs W nElems).length) => mem ((allReduceOutputs W nElems).get i)) out ↔ _
  rw [hde out]
  constructor
  · rintro ⟨sc, f, hr, hc, rfl⟩
    obtain ⟨sc', f', hr', hc', hm'⟩ :=
      (embedLeftLaunch_complete_iff (Q := AllReduceTileScale.TwoShotPC) _ init f.mem.cell).mpr ⟨sc, f, hr, hc, rfl⟩
    exact ⟨sc', f', hr', hc', by rw [hm']; rfl⟩
  · rintro ⟨sc', f', hr', hc', rfl⟩
    obtain ⟨sc, f, hr, hc, hm⟩ :=
      (embedLeftLaunch_complete_iff (Q := AllReduceTileScale.TwoShotPC) _ init f'.mem.cell).mp ⟨sc', f', hr', hc', rfl⟩
    exact ⟨sc, f, hr, hc, by rw [hm]; rfl⟩

/-- **Headline `DistCrossFrontendEquiv` (Triton-dist `OneShot_TMA` 2D ≡ TileScale `oneShotProgram`):**
Multi-rank `DistCrossFrontendEquiv` on every `init : DistState`. -/
theorem allReduce_oneShotTMA_distCrossFrontendEquiv
    (W numCtasT numCtasL M N blockM blockNT blockNL : Nat)
    (hW : 0 < W) (hCtasT : 0 < numCtasT) (hCtasL : 0 < numCtasL)
    (hM : 0 < M) (hN : 0 < N) (hBM : 0 < blockM) (hBNT : 0 < blockNT) (hBNL : 0 < blockNL)
    (hValidTS : AllReduceTileScale.OneShotValid ⟨W, numCtasL, blockNL, M * N, hW, hCtasL, hBNL, Nat.mul_pos hM hN⟩)
    (init : DistState) :
    let gT := AllReduceTritonDist.Proofs.Geom.oneShotTMA2D W numCtasT M N blockM blockNT hW hCtasT hM hN hBM hBNT
    let gL : AllReduceTileScale.Geom := ⟨W, numCtasL, blockNL, M * N, hW, hCtasL, hBNL, Nat.mul_pos hM hN⟩
    DistCrossFrontendEquiv (tritonDistAllReduceProjection gT) tileScaleAllReduceProjection
      ⟨gT, true⟩ (AllReduceTileScale.oneShotProgram, gL) init := by
  intro gT gL
  have hL_low : tileScaleAllReduceProjection.lower (AllReduceTileScale.oneShotProgram, gL) =
      some (embedLeftLaunch (renameLaunch ρOneShot (AllReduceTileScale.oneShotLaunch gL AllReduceTritonDist.Proofs.plainCellWrites))) := by
    simp [tileScaleAllReduceProjection, tileScaleAllReduceLaunch, compileTileScaleAllReduce_oneShot]
  have hT_low : (tritonDistAllReduceProjection gT).lower ⟨gT, true⟩ =
      some (AllReduceTritonDist.Proofs.launch gT true AllReduceTritonDist.Proofs.plainCellWrites) := by
    simp [tritonDistAllReduceProjection]
  have hde := allReduce_oneShotTMA_distEquiv W numCtasT numCtasL M N blockM blockNT blockNL
    hW hCtasT hCtasL hM hN hBM hBNT hBNL hValidTS init
  have ⟨_, _, hcompT⟩ := AllReduceTritonDist.Proofs.oneShotTMA_repaired_implementsAll W numCtasT M N blockM blockNT
    hW hCtasT hM hN hBM hBNT AllReduceTritonDist.Proofs.plainCellWrites init
  have hcompL := ts_oneShot_renamed_completes gL hValidTS init
  obtain ⟨scT, fT, hrT, hcT, _⟩ := hcompT
  obtain ⟨scL, fL, hrL, hcL⟩ := hcompL
  obtain ⟨scL', fL', hrL', hcL', hmemL'⟩ :=
    (embedLeftLaunch_complete_iff (Q := AllReduceTileScale.TwoShotPC) _ init fL.mem.cell).mpr ⟨scL, fL, hrL, hcL, rfl⟩
  refine ⟨AllReduceTritonDist.Proofs.launch gT true AllReduceTritonDist.Proofs.plainCellWrites,
    embedLeftLaunch (renameLaunch ρOneShot (AllReduceTileScale.oneShotLaunch gL AllReduceTritonDist.Proofs.plainCellWrites)),
    hT_low, hL_low, rfl, ⟨fT.mem.cell, scT, fT, hrT, hcT, rfl⟩,
    ⟨fL.mem.cell, by simp [tileScaleAllReduceFrontend, tileScaleAllReduceLaunch,
      compileTileScaleAllReduce_oneShot]; exact ⟨scL', fL', hrL', hcL', hmemL'⟩⟩, ?_⟩
  intro out
  change CompleteOutput (AllReduceTritonDist.Proofs.launch gT true AllReduceTritonDist.Proofs.plainCellWrites) init
      (fun mem (i : Fin (allReduceOutputs W (M * N)).length) => mem ((allReduceOutputs W (M * N)).get i)) out ↔ _
  rw [hde out]
  constructor
  · rintro ⟨sc, f, hr, hc, rfl⟩
    obtain ⟨sc', f', hr', hc', hm'⟩ :=
      (embedLeftLaunch_complete_iff (Q := AllReduceTileScale.TwoShotPC) _ init f.mem.cell).mpr ⟨sc, f, hr, hc, rfl⟩
    exact ⟨sc', f', hr', hc', by rw [hm']; rfl⟩
  · rintro ⟨sc', f', hr', hc', rfl⟩
    obtain ⟨sc, f, hr, hc, hm⟩ :=
      (embedLeftLaunch_complete_iff (Q := AllReduceTileScale.TwoShotPC) _ init f'.mem.cell).mp ⟨sc', f', hr', hc', rfl⟩
    exact ⟨sc, f, hr, hc, by rw [hm]; rfl⟩

/-- **Headline `DistCrossFrontendEquiv` (Triton-dist `OneShot`/`OneShot_TMA` ≡ TileScale `twoShotProgram`):**
Multi-rank `DistCrossFrontendEquiv` on every in-place aligned `init : DistState`. -/
theorem allReduce_twoShot_distCrossFrontendEquiv
    (gT : AllReduceTritonDist.Proofs.Geom) (nbi : Bool) (gL : AllReduceTileScale.Geom)
    (hW : gT.W = gL.W) (hN : gT.nElems = gL.nElems)
    (hValidTS : AllReduceTileScale.TwoShotValid gL)
    (init : DistState) (hAlign : InPlaceAligned gL.W gL.nElems init) :
    DistCrossFrontendEquiv (tritonDistAllReduceProjection gT) tileScaleAllReduceProjection
      ⟨gT, nbi⟩ (AllReduceTileScale.twoShotProgram, gL) init := by
  have hL_low : tileScaleAllReduceProjection.lower (AllReduceTileScale.twoShotProgram, gL) =
      some (embedRightLaunch (renameLaunch ρTwoShot (AllReduceTileScale.twoShotLaunch gL AllReduceTritonDist.Proofs.plainCellWrites))) := by
    simp [tileScaleAllReduceProjection, tileScaleAllReduceLaunch, compileTileScaleAllReduce_twoShot]
  have hT_low : (tritonDistAllReduceProjection gT).lower ⟨gT, nbi⟩ =
      some (AllReduceTritonDist.Proofs.launch gT nbi AllReduceTritonDist.Proofs.plainCellWrites) := by
    simp [tritonDistAllReduceProjection]
  have hde := allReduce_twoShot_distEquiv gT nbi gL hW hN hValidTS init hAlign
  obtain ⟨scT, fT, hrT, hcT, _⟩ := AllReduceTritonDist.Proofs.completes gT nbi AllReduceTritonDist.Proofs.plainCellWrites init
  obtain ⟨scL, fL, hrL, hcL⟩ := ts_twoShot_renamed_completes gL hValidTS init
  obtain ⟨scL', fL', hrL', hcL', hmemL'⟩ :=
    (embedRightLaunch_complete_iff (P := AllReduceTileScale.OneShotPC) _ init fL.mem.cell).mpr ⟨scL, fL, hrL, hcL, rfl⟩
  have hOutEq : tritonDistAllReduceFrontend.outputs ⟨gT, nbi⟩ =
      tileScaleAllReduceFrontend.outputs (AllReduceTileScale.twoShotProgram, gL) := by
    simp [tritonDistAllReduceFrontend, tileScaleAllReduceFrontend, hW, hN]
  refine ⟨AllReduceTritonDist.Proofs.launch gT nbi AllReduceTritonDist.Proofs.plainCellWrites,
    embedRightLaunch (renameLaunch ρTwoShot (AllReduceTileScale.twoShotLaunch gL AllReduceTritonDist.Proofs.plainCellWrites)),
    hT_low, hL_low, hOutEq, ⟨fT.mem.cell, scT, fT, hrT, hcT, rfl⟩,
    ⟨fL.mem.cell, by simp [tileScaleAllReduceFrontend, tileScaleAllReduceLaunch,
      compileTileScaleAllReduce_twoShot]; exact ⟨scL', fL', hrL', hcL', hmemL'⟩⟩, ?_⟩
  intro out
  have hde' : DistEquiv (AllReduceTritonDist.Proofs.launch gT nbi AllReduceTritonDist.Proofs.plainCellWrites)
      (renameLaunch ρTwoShot (AllReduceTileScale.twoShotLaunch gL AllReduceTritonDist.Proofs.plainCellWrites)) init
      (fun mem (i : Fin (allReduceOutputs gT.W gT.nElems).length) => mem ((allReduceOutputs gT.W gT.nElems).get i)) := by
    rcases gT with ⟨W1, C1, N1, hW1, hC1, hN1, o1⟩
    rcases gL with ⟨W2, C2, B2, N2, hW2, hC2, hB2, hN2⟩
    dsimp only at hW hN
    subst hW; subst hN
    exact hde
  change CompleteOutput (AllReduceTritonDist.Proofs.launch gT nbi AllReduceTritonDist.Proofs.plainCellWrites) init
      (fun mem (i : Fin (allReduceOutputs gT.W gT.nElems).length) => mem ((allReduceOutputs gT.W gT.nElems).get i)) out ↔ _
  rw [hde' out]
  constructor
  · rintro ⟨sc, f, hr, hc, rfl⟩
    obtain ⟨sc', f', hr', hc', hm'⟩ :=
      (embedRightLaunch_complete_iff (P := AllReduceTileScale.OneShotPC) _ init f.mem.cell).mpr ⟨sc, f, hr, hc, rfl⟩
    exact ⟨sc', f', hr', hc', by rw [hm']; rfl⟩
  · rintro ⟨sc', f', hr', hc', rfl⟩
    obtain ⟨sc, f, hr, hc, hm⟩ :=
      (embedRightLaunch_complete_iff (P := AllReduceTileScale.OneShotPC) _ init f'.mem.cell).mp ⟨sc', f', hr', hc', rfl⟩
    exact ⟨sc, f, hr, hc, by rw [hm]; rfl⟩

/-- **S7 `ddpMean` Corollary:** On every complete run of either Triton-dist (`OneShot` /
`OneShot_TMA`) or region-aligned TileScale (`oneShotLaunch`), dividing the output tensor by `W`
produces the exact S7 `ddpMean` across every rank and element. -/
theorem allReduce_ddpMean_distEquiv
    (W numCtasT numCtasL nElems blockT blockL : Nat)
    (hW : 0 < W) (hCtasT : 0 < numCtasT) (hCtasL : 0 < numCtasL)
    (hElems : 0 < nElems) (hBT : 0 < blockT) (hBL : 0 < blockL)
    (hValidTS : AllReduceTileScale.OneShotValid ⟨W, numCtasL, blockL, nElems, hW, hCtasL, hBL, hElems⟩)
    (init : DistState) :
    let gT := AllReduceTritonDist.Proofs.Geom.oneShot1D W numCtasT nElems blockT hW hCtasT hElems hBT
    let gL : AllReduceTileScale.Geom := ⟨W, numCtasL, blockL, nElems, hW, hCtasL, hBL, hElems⟩
    DistEquiv (AllReduceTritonDist.Proofs.launch gT false AllReduceTritonDist.Proofs.plainCellWrites)
      (renameLaunch ρOneShot (AllReduceTileScale.oneShotLaunch gL AllReduceTritonDist.Proofs.plainCellWrites)) init
      (fun mem (p : Fin W × Fin nElems) =>
        AllReduceTritonDist.Proofs.cellReal (mem ⟨.global p.1.val, AllReduceTritonDist.Proofs.outputReg, p.2.val⟩) / (W : ℝ)) := by
  intro gT gL
  have ⟨_, _, hcompT⟩ := AllReduceTritonDist.Proofs.oneShot_repaired_implementsAll W numCtasT nElems blockT
    hW hCtasT hElems hBT AllReduceTritonDist.Proofs.plainCellWrites init
  have hcompL := ts_oneShot_renamed_completes gL hValidTS init
  refine distEquiv_of_unique_obs
    (fun p : Fin W × Fin nElems => ddpMean (AllReduceTritonDist.Proofs.inputTensor gT init) p.1 p.2)
    (hasCompleteRun_of_completes hcompT) hcompL ?_ ?_
  · intro sched f hrun hcomp
    funext ⟨r, e⟩
    have himp := AllReduceTritonDist.Proofs.implementsAll gT false AllReduceTritonDist.Proofs.plainCellWrites init
    have hval := (himp.2 sched f hrun hcomp r e).2.1
    rw [ddpMean_eq]
    simpa [AllReduceTritonDist.Proofs.outputAddr, AllReduceTritonDist.Proofs.inputTensor, AllReduceTritonDist.Proofs.inputAddr, AllReduceTritonDist.Proofs.cellReal] using congrArg (fun c => AllReduceTritonDist.Proofs.cellReal c / (W : ℝ)) hval
  · intro sched f hrun hcomp
    funext ⟨r, e⟩
    have hmem : (⟨.global r.val, AllReduceTritonDist.Proofs.outputReg, e.val⟩ : Addr) ∈ allReduceOutputs W nElems :=
      mem_allReduceOutputs_iff.mpr ⟨r, e, rfl⟩
    obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp hmem
    have hobs := ts_oneShot_renamed_complete_obs gL hValidTS init hrun hcomp idx
    rw [hidx] at hobs
    dsimp only at hobs
    rw [hobs, ddpMean_eq]
    simp [AllReduceTritonDist.Proofs.inputTensor, AllReduceTritonDist.Proofs.inputAddr, AllReduceTritonDist.Proofs.cellReal]
    rfl

/-! ## Section 6: Universal (`∀ P₂`) Distributed Negative Control & Same-State Positive -/

/-- Triton-dist geometry for the discriminating `W = 2, N = 5` non-divisible counterexample. -/
def arNegTritonGeom : AllReduceTritonDist.Proofs.Geom :=
  AllReduceTritonDist.Proofs.Geom.oneShot1D 2 5 5 1 (by decide) (by decide) (by decide) (by decide)

/-- TileScale `one_shot` geometry on the exact same `W = 2, N = 5` (`OneShotValid` holds!). -/
def arNegTileScaleOneShotGeom : AllReduceTileScale.Geom where
  W := 2
  numCtas := 5
  blockN := 1
  nElems := 5
  hW := by decide
  hCtas := by decide
  hBlock := by decide
  hN := by decide

theorem arNegTileScaleOneShotGeom_valid : AllReduceTileScale.OneShotValid arNegTileScaleOneShotGeom :=
  ⟨by decide, by decide⟩

/-- Shared discriminating multi-rank initial state (`W = 2, N = 5`, in-place aligned:
both `ar_input` and `ar_output` hold `1` on rank 0 and `3` on rank 1):
- Triton-dist `OneShot` (`arNegTritonGeom`) reduces ALL 5 elements, writing `4` to `ar_output[0, 4]`.
- TileScale `oneShotProgram` (`arNegTileScaleOneShotGeom`) ALSO writes `4` to `ar_output[0, 4]`.
- TileScale `twoShotProgram` (`AllReduceTileScale.droppedTailGeom`, `blockN = 2, numCtas = 1`) drops tail element `4`,
  leaving `ar_output[0, 4] = 1 ≠ 4`! -/
def allReduceNegInit : DistState where
  numRanks := 2
  cell p :=
    if p.region = AllReduceTritonDist.Proofs.inputReg ∨ p.region = AllReduceTritonDist.Proofs.outputReg then
      if p.space = .global 0 then MemCell.real 1 else MemCell.real 3
    else MemCell.of .nat 0
  context _ := AllReduceTritonDist.Proofs.plainAgentCtx

/-- Direct helper: `twoShotLaunch AllReduceTileScale.droppedTailGeom` completes on `renameDistState ρTwoShot.symm allReduceNegInit`
and leaves `mcastAddr 0 4 = MemCell.real 1` unchanged on EVERY run. -/
theorem allReduce_twoShot_droppedTail_complete_tail_eq_one :
    let initTS := renameDistState ρTwoShot.symm allReduceNegInit
    Completes (AllReduceTileScale.twoShotLaunch AllReduceTileScale.droppedTailGeom AllReduceTritonDist.Proofs.plainCellWrites) initTS ∧
    ∀ sched f, Run (AllReduceTileScale.twoShotLaunch AllReduceTileScale.droppedTailGeom AllReduceTritonDist.Proofs.plainCellWrites)
        ((AllReduceTileScale.twoShotLaunch AllReduceTileScale.droppedTailGeom AllReduceTritonDist.Proofs.plainCellWrites).initial initTS) sched f →
      f.mem.cell (AllReduceTileScale.mcastAddr 0 4) = MemCell.real 1 := by
  intro initTS
  let G4 : AllReduceTileScale.Geom := ⟨2, 1, 2, 4, by omega, by omega, by omega, by omega⟩
  have hV4 : AllReduceTileScale.TwoShotValid G4 := ⟨by decide, by decide, by decide⟩
  have hLaunchEq : AllReduceTileScale.twoShotLaunch AllReduceTileScale.droppedTailGeom AllReduceTritonDist.Proofs.plainCellWrites = AllReduceTileScale.twoShotLaunch G4 AllReduceTritonDist.Proofs.plainCellWrites := by
    unfold AllReduceTileScale.twoShotLaunch
    have hStartEq : AllReduceTileScale.twoShotStart AllReduceTileScale.droppedTailGeom = AllReduceTileScale.twoShotStart G4 := by
      funext a
      cases a with
      | cta c =>
        cases c with
        | mk r pid =>
          cases pid with
          | nil => rfl
          | cons x xs => cases xs <;> simp [AllReduceTileScale.twoShotStart, AllReduceTileScale.droppedTailGeom, G4]
      | _ => rfl
    rw [hStartEq]
    congr 1; funext a; congr 1; funext pc _
    cases pc <;> simp [AllReduceTileScale.twoShotStep, AllReduceTileScale.twoShotOffset, AllReduceTileScale.droppedTailGeom, G4]
  rw [hLaunchEq]
  refine ⟨AllReduceTileScale.twoShot_completes G4 hV4 AllReduceTritonDist.Proofs.plainCellWrites initTS, fun sched f hrun => ?_⟩
  have hfr := AllReduceTileScale.twoShot_frame_reachable G4 hV4 AllReduceTritonDist.Proofs.plainCellWrites initTS hrun (AllReduceTileScale.mcastAddr 0 4)
    (fun q e heq => by
      have hoff := (AllReduceTileScale.mcastAddr_inj heq).2
      have hlt := e.isLt
      dsimp only [G4] at hlt
      omega)
  rw [hfr]
  simp [initTS, renameDistState, renameAddr, allReduceNegInit, AllReduceTileScale.mcastAddr]

/-- **Direct Multi-Rank `¬ DistEquiv` Negative Control (Dropped Tail on `W = 2, N = 5`):** -/
theorem allReduce_twoShot_droppedTail_not_distEquiv :
    ¬ DistEquiv (AllReduceTritonDist.Proofs.launch arNegTritonGeom false AllReduceTritonDist.Proofs.plainCellWrites)
        (renameLaunch ρTwoShot (AllReduceTileScale.twoShotLaunch AllReduceTileScale.droppedTailGeom AllReduceTritonDist.Proofs.plainCellWrites))
        allReduceNegInit
        (fun mem (i : Fin (allReduceOutputs 2 5).length) => mem ((allReduceOutputs 2 5).get i)) := by
  intro hde
  obtain ⟨scT, fT, hrT, hcT, _⟩ := AllReduceTritonDist.Proofs.completes arNegTritonGeom false AllReduceTritonDist.Proofs.plainCellWrites allReduceNegInit
  have hcoT : CompleteOutput (AllReduceTritonDist.Proofs.launch arNegTritonGeom false AllReduceTritonDist.Proofs.plainCellWrites) allReduceNegInit
      (fun mem (i : Fin (allReduceOutputs 2 5).length) => mem ((allReduceOutputs 2 5).get i))
      (fun i => fT.mem.cell ((allReduceOutputs 2 5).get i)) :=
    ⟨scT, fT, hrT, hcT, rfl⟩
  obtain ⟨scL, fL, hrL, hcL, hobs⟩ := (hde _).mp hcoT
  have hmem4 : (⟨.global 0, AllReduceTritonDist.Proofs.outputReg, 4⟩ : Addr) ∈ allReduceOutputs 2 5 :=
    mem_allReduceOutputs_iff.mpr ⟨⟨0, by decide⟩, ⟨4, by decide⟩, rfl⟩
  obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp hmem4
  have hcellEq := congrFun hobs idx
  dsimp only at hcellEq
  rw [hidx] at hcellEq
  have hT4 : fT.mem.cell ⟨.global 0, AllReduceTritonDist.Proofs.outputReg, 4⟩ = MemCell.real 4 := by
    have h1 := td_complete_obs arNegTritonGeom false allReduceNegInit hrT hcT idx
    change fT.mem.cell ((allReduceOutputs 2 5).get idx) =
      MemCell.real (∑ q : Fin 2, AllReduceTritonDist.Proofs.cellReal
        (allReduceNegInit.cell ⟨.global q.val, AllReduceTritonDist.Proofs.inputReg, ((allReduceOutputs 2 5).get idx).offset⟩)) at h1
    rw [hidx] at h1
    rw [h1]
    congr 1
    rw [Fin.sum_univ_two]
    simp [allReduceNegInit, AllReduceTritonDist.Proofs.cellReal]
    norm_num
  obtain ⟨sc₀, f₀, hr₀, _, hcell₀⟩ :=
    (renameLaunch_complete_iff (twoShotLaunch_plain AllReduceTileScale.droppedTailGeom) ρTwoShot allReduceNegInit fL.mem.cell).mp
      ⟨scL, fL, hrL, hcL, rfl⟩
  have hL4 : fL.mem.cell ⟨.global 0, AllReduceTritonDist.Proofs.outputReg, 4⟩ = MemCell.real 1 := by
    rw [← hcell₀]
    dsimp only
    have hren : renameAddr ρTwoShot.symm ⟨.global 0, AllReduceTritonDist.Proofs.outputReg, 4⟩ = AllReduceTileScale.mcastAddr 0 4 := by
      simp [renameAddr, AllReduceTileScale.mcastAddr]
    rw [hren]
    exact allReduce_twoShot_droppedTail_complete_tail_eq_one.2 sc₀ f₀ hr₀
  rw [hT4, hL4] at hcellEq
  exact memCell_real_ne (by norm_num) hcellEq

/-- **Universal (`∀ P₂`) Distributed Cross-Frontend Refutation (TileScale `twoShotProgram`
Dropped Tail vs Triton-dist `OneShot` on `W = 2, N = 5`):**
For **every** `DistSegmentProjection P₂` of `tileScaleAllReduceFrontend`, `twoShotProgram` on
`AllReduceTileScale.droppedTailGeom` is NOT `DistCrossFrontendEquiv` to Triton-dist `OneShot` on `allReduceNegInit`
(`ar_output[0, 4] = 4` vs `1`). -/
theorem allReduce_twoShot_droppedTail_not_distCrossFrontendEquiv {Q : Type}
    (P₂ : DistSegmentProjection (P := Q) tileScaleAllReduceFrontend) :
    ¬ DistCrossFrontendEquiv (tritonDistAllReduceProjection arNegTritonGeom) P₂
      ⟨arNegTritonGeom, false⟩ (AllReduceTileScale.twoShotProgram, AllReduceTileScale.droppedTailGeom) allReduceNegInit := by
  intro heq
  obtain ⟨scT, fT, hrT, hcT, _⟩ := AllReduceTritonDist.Proofs.completes arNegTritonGeom false AllReduceTritonDist.Proofs.plainCellWrites allReduceNegInit
  have hcomp1 : tritonDistAllReduceFrontend.complete ⟨arNegTritonGeom, false⟩ allReduceNegInit fT.mem.cell :=
    ⟨scT, fT, hrT, hcT, rfl⟩
  obtain ⟨mem₂, hcomp2, hmatch⟩ := distCrossFrontend_complete_matches heq hcomp1
  have hmem4 : (⟨.global 0, AllReduceTritonDist.Proofs.outputReg, 4⟩ : Addr) ∈ allReduceOutputs 2 5 :=
    mem_allReduceOutputs_iff.mpr ⟨⟨0, by decide⟩, ⟨4, by decide⟩, rfl⟩
  obtain ⟨idx, hidx⟩ := List.mem_iff_get.mp hmem4
  have hcellEq := hmatch idx
  change fT.mem.cell ((allReduceOutputs 2 5).get idx) = mem₂ ((allReduceOutputs 2 5).get idx) at hcellEq
  rw [hidx] at hcellEq
  have hT4 : fT.mem.cell ⟨.global 0, AllReduceTritonDist.Proofs.outputReg, 4⟩ = MemCell.real 4 := by
    have h1 := td_complete_obs arNegTritonGeom false allReduceNegInit hrT hcT idx
    change fT.mem.cell ((allReduceOutputs 2 5).get idx) =
      MemCell.real (∑ q : Fin 2, AllReduceTritonDist.Proofs.cellReal
        (allReduceNegInit.cell ⟨.global q.val, AllReduceTritonDist.Proofs.inputReg, ((allReduceOutputs 2 5).get idx).offset⟩)) at h1
    rw [hidx] at h1
    rw [h1]
    congr 1
    rw [Fin.sum_univ_two]
    simp [allReduceNegInit, AllReduceTritonDist.Proofs.cellReal]
    norm_num
  simp only [tileScaleAllReduceFrontend, tileScaleAllReduceLaunch, compileTileScaleAllReduce_twoShot] at hcomp2
  obtain ⟨scL, fL, hrL, hcL, rfl⟩ :=
    (embedRightLaunch_complete_iff (P := AllReduceTileScale.OneShotPC) _ allReduceNegInit mem₂).mp hcomp2
  obtain ⟨sc₀, f₀, hr₀, _, hcell₀⟩ :=
    (renameLaunch_complete_iff (twoShotLaunch_plain AllReduceTileScale.droppedTailGeom) ρTwoShot allReduceNegInit fL.mem.cell).mp
      ⟨scL, fL, hrL, hcL, rfl⟩
  have hL4 : fL.mem.cell ⟨.global 0, AllReduceTritonDist.Proofs.outputReg, 4⟩ = MemCell.real 1 := by
    rw [← hcell₀]
    dsimp only
    have hren : renameAddr ρTwoShot.symm ⟨.global 0, AllReduceTritonDist.Proofs.outputReg, 4⟩ = AllReduceTileScale.mcastAddr 0 4 := by
      simp [renameAddr, AllReduceTileScale.mcastAddr]
    rw [hren]
    exact allReduce_twoShot_droppedTail_complete_tail_eq_one.2 sc₀ f₀ hr₀
  rw [hT4, hL4] at hcellEq
  exact memCell_real_ne (by norm_num) hcellEq

/-- **Same-State Positive Witness (Multi-Rank AllReduce):**
On the exact same `W = 2, N = 5` `allReduceNegInit` state where `twoShotProgram` fails for every `P₂`,
TileScale `oneShotProgram` (`arNegTileScaleOneShotGeom`) PASSES `DistCrossFrontendEquiv` against
Triton-dist `OneShot`! -/
theorem allReduce_negInit_positive :
    DistCrossFrontendEquiv (tritonDistAllReduceProjection arNegTritonGeom)
      tileScaleAllReduceProjection
      ⟨arNegTritonGeom, false⟩ (AllReduceTileScale.oneShotProgram, arNegTileScaleOneShotGeom) allReduceNegInit :=
  allReduce_oneShot_distCrossFrontendEquiv 2 5 5 5 1 1
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    arNegTileScaleOneShotGeom_valid allReduceNegInit

/-- Mutated quotation of `AllReduceTileScale.oneShotProgram` (body erased while preserving mode,
layouts, jit options, and signature), used for the committed mutated-quotation-with-old-pin control
(`#2328` pattern). -/
def mutOneShotProgram : TileLang.Program :=
  { AllReduceTileScale.oneShotProgram with
    definition := match AllReduceTileScale.oneShotProgram.definition with
      | .direct fn => .direct { fn with body := [] }
      | .factory fn macros prim ret => .factory fn macros { prim with body := [] } ret }

/-- **Committed Mutated-Quotation-with-Old-Pin Control (Multi-Rank AllReduce):**
Mutating `oneShotProgram` breaks the verbatim-AST pin guard: `compileTileScaleAllReduce` and
`tileScaleAllReduceLaunch` both return `none`, and `tileScaleAllReduceFrontend.complete` is
uninhabited (`False`). -/
theorem allReduce_mutOneShotProgram_rejected
    (G : AllReduceTileScale.Geom) (s : DistState) (mem : Addr → MemCell) :
    compileTileScaleAllReduce mutOneShotProgram = none ∧
    tileScaleAllReduceLaunch mutOneShotProgram G = none ∧
    ¬ tileScaleAllReduceFrontend.complete (mutOneShotProgram, G) s mem := by
  have hne1 : mutOneShotProgram ≠ AllReduceTileScale.oneShotProgram := by
    intro h
    have hlen := congrArg (fun p : TileLang.Program =>
      match p.definition with
      | .direct fn => fn.body.length
      | .factory _ _ prim _ => prim.body.length) h
    exact absurd hlen (by decide)
  have hne2 : mutOneShotProgram ≠ AllReduceTileScale.twoShotProgram := by
    intro h
    have hlen := congrArg (fun p : TileLang.Program =>
      match p.definition with
      | .direct fn => fn.body.length
      | .factory _ _ prim _ => prim.body.length) h
    exact absurd hlen (by decide)
  have hcomp : compileTileScaleAllReduce mutOneShotProgram = none := by
    unfold compileTileScaleAllReduce
    simp [hne1, hne2]
  refine ⟨hcomp, ?_, ?_⟩
  · simp [tileScaleAllReduceLaunch, hcomp]
  · simp [tileScaleAllReduceFrontend, tileScaleAllReduceLaunch, hcomp]

/-! ## Section 7: Axiom and Trust-Assumption Audits -/

#axiomsClean renameLaunch_complete_iff
#axiomsClean allReduce_oneShot_distEquiv
#axiomsClean allReduce_oneShotTMA_distEquiv
#axiomsClean allReduce_twoShot_distEquiv
#axiomsClean allReduce_oneShot_distCrossFrontendEquiv
#axiomsClean allReduce_oneShotTMA_distCrossFrontendEquiv
#axiomsClean allReduce_twoShot_distCrossFrontendEquiv
#axiomsClean allReduce_ddpMean_distEquiv
#axiomsClean allReduce_twoShot_droppedTail_not_distEquiv
#axiomsClean allReduce_twoShot_droppedTail_not_distCrossFrontendEquiv
#axiomsClean allReduce_negInit_positive
#axiomsClean allReduce_mutOneShotProgram_rejected

#print_trust_assumptions allReduce_oneShot_distCrossFrontendEquiv
#print_trust_assumptions allReduce_oneShotTMA_distCrossFrontendEquiv
#print_trust_assumptions allReduce_twoShot_distCrossFrontendEquiv
#print_trust_assumptions allReduce_twoShot_droppedTail_not_distCrossFrontendEquiv
#print_trust_assumptions allReduce_negInit_positive
#print_trust_assumptions allReduce_mutOneShotProgram_rejected

end
end VeriTile.Bench.NanoGPT.Equiv.Batch2.AllReduce
