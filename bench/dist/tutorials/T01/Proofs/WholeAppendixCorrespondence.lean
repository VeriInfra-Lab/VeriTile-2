import bench.dist.tutorials.T01.Proofs.WholeJudgment
import bench.dist.tutorials.T01.Proofs.AppendixProjection
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Per-entry (per-CTA and per-slot) whole-run Appendix A correspondence for the fixed two-rank
T01 launch (`hostLaunch rd physicalWriter` and `hostLocalLaunch rd physicalWriter`).

**Scope statement (mandatory per-entry wording):** This module proves a **per-entry (per-CTA and
per-slot) correspondence** between the compiled 40-CTA two-rank S4 runs and the geometry-placed
Appendix A word scripts, NOT a correspondence of the global interleaved sequence across distinct
CTAs or physical slots.

Specifically, for both wait readings (`rd ∈ {.eq, .ge}`) and every admissible host initialization
(`HostInit initial`):
1. Generalized `cg (a)` phase map (`slotSourcePhase`, `slotHandCount`) across all 40 CTAs and all
   64 physical signal slots (`sig d p`), reducing literally to `AppendixProjection.sourcePhase` and
   `AppendixProjection.handCount` at slot `0` and preserving `Fire`-level phase equivalence.
2. Generalized geometry-placed Appendix A word scripts for every CTA (`ctaFullWordScript`,
   `ctaWordScript`) and every physical signal slot (`slotFullWordScript`, `slotWordScript`: 128
   turns / 256 word events on slots 0–8, 126 turns / 252 word events on slots 9–31 on each PE),
   derived directly from `Tutorial01.produce` / `Tutorial01.consume` under
   `ScopeCheckTutorial01.variant .sys .sys` and `AppendixProjection.words`, with exact literal
   compatibility with `AppendixProjection.source_words` and `AppendixProjection.related_replay` on
   destination PE 1, slot 0, generations 0–1.
3. For every finite S4 `Run` (and every `Complete` S4 `Run`) of `hostLaunch rd physicalWriter`:
   - The word-event subsequence of `f.history` (`f.trace`) filtered to each CTA `ctaAgent q` equals
     `ctaWordScript rd q (ph q)` (and `ctaFullWordScript rd q` at `Complete f`).
   - The word-event subsequence of `f.history` (`f.trace`) filtered to each physical signal slot
     `sig d p` equals `slotWordScript rd d p (gridOf ph (d, p.val))` (and `slotFullWordScript rd d p`
     at `Complete f`).
   - Full-trace and word-projected extraction (`ScopeCheckTutorial01.extract`,
     `AppendixProjection.extract_words`, `AppendixProjection.scopes_of_projection`) succeeds across
     the entire run (8,036 cross-rank `sys`-scope release/acquire handoffs at `Complete f`: 127 on
     each of slots 0–8 and 125 on each of slots 9–31 per PE) and every reliance pair passes
     `scopeConsistent .global` and `SyncEdge .global`.
4. All prefix and completion correspondence and scope-reliance theorems lift to
   `hostLocalLaunch rd physicalWriter` via `WholeJudgment.hostLocal_sim_forward`. -/
namespace VeriTile.Bench.T01.Fixed.WholeAppendixCorrespondence
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests ScopeCheckTutorial01 VeriTile.Bench.T01.Fixed
open Execution ConsumerOutput SourceProgress SlotProtocol WholeBridge WholeJudgment

open private prodCTA_isProd consCTA_isProd prodCTA_dest consCTA_dest prodCTA_owns consCTA_owns
  prodCTA_of_cta consCTA_of_cta gridOf_init gridOf_done slotCursor_entry_to_wait0
  slotCursor_setReady_to_next slotCursor_setReady_to_done gridOf_update_same
  gridOf_update_atSlot_prod gridOf_update_atSlot_cons ctaAgent_injective
  stateInv_represented stateInv_init stateInv_step stateInv_run
  trace_append_segment trace_append_issued counter_append_nonBump counter_append_bump_ne
  from bench.dist.tutorials.T01.Proofs.WholeBridge
open private phase_step_unique step_actor_eq sig_inj simConfig_complete
  from bench.dist.tutorials.T01.Proofs.WholeJudgment
open private atSlot head_step observe relied word_count last_writer phase_guard isWord keep_bump
  from bench.dist.tutorials.T01.Proofs.AppendixProjection
open private enabled from tests.lean.dist.ScopeCheckTutorial01

private abbrev DTrace := VeriTile.Dist.Trace

/-! ## Section 1: Generalized `cg (a)` phase map across all 40 CTAs and 64 slots -/

/-- Source CTA phase count at generation `g` of physical slot `p : Fin slots`, generalizing
`AppendixProjection.sourcePhase` (slot 0) to all 32 slots under `AppendixProjection.spacing`. -/
def slotSourcePhase (prod : Bool) (p : Fin slots) (g : Nat) : Nat :=
  g * AppendixProjection.spacing prod + p.val / (if prod then producers else consumers) + 1

/-- Hand-model phase count on slot `p : Fin slots` after `n` physical CTA phase arrivals across
all slots, generalizing `AppendixProjection.handCount` (slot 0) to all 32 slots. -/
def slotHandCount (prod : Bool) (p : Fin slots) (n : Nat) : Nat :=
  (n + AppendixProjection.spacing prod - 1 - p.val / (if prod then producers else consumers)) /
    AppendixProjection.spacing prod

theorem slotSourcePhase_zero (prod : Bool) (g : Nat) :
    slotSourcePhase prod ⟨0, by decide⟩ g = AppendixProjection.sourcePhase prod g := by
  cases prod <;> rfl

theorem slotHandCount_zero (prod : Bool) (n : Nat) :
    slotHandCount prod ⟨0, by decide⟩ n = AppendixProjection.handCount prod n := by
  cases prod <;> rfl

/-- Generalized `cg (a)` slot geometry: for every role, physical slot `p`, and generation `g`,
the source phase matches the strided iteration index of item `g * slots + p`, its owning CTA PID
matches `prodCTA` / `consCTA`, and its slot index is `p`. -/
theorem slot_geometry (prod : Bool) (p : Fin slots) (g : Nat) :
    slotSourcePhase prod p g = (g * slots + p.val) / Iteration.stride prod + 1 ∧
    Iteration.owner prod (g * slots + p.val) =
      (if prod then p.val % producers else producers + p.val % consumers) ∧
    slot (g * slots + p.val) = p.val := by
  have hp : p.val < 32 := p.isLt
  cases prod <;>
    simp [slotSourcePhase, AppendixProjection.spacing, slots, producers, consumers,
      Iteration.stride, Iteration.owner, slot] <;>
    omega

/-- Generalized `cg (a)` phase-wait equivalence across all 32 slots and both roles:
the physical CTA phase wait at `slotSourcePhase prod p g` fires iff the slot-projected hand wait
at `g + 1` fires under `slotHandCount prod p n`. -/
theorem slot_phase_firing {P Q} (src : Launch P) (hand : Launch Q) (m h : Machine)
    (prod : Bool) (p : Fin slots) (c : Cta) (g n : Nat)
    (physical : m.count? src.initialCount (.phase c 0) = some n)
    (projected : h.count? hand.initialCount (.phase c 0) = some (slotHandCount prod p n)) :
    Fire src m (AppendixProjection.phase c (slotSourcePhase prod p g)) m.mem m.pending none ↔
      Fire hand h (AppendixProjection.phase c (g + 1)) h.mem h.pending none := by
  rw [phase_guard _ _ _ _ _ physical, phase_guard _ _ _ _ _ projected]
  have hp : p.val < 32 := p.isLt
  cases prod <;>
    simp [slotSourcePhase, slotHandCount, AppendixProjection.spacing, slots, producers, consumers] <;>
    omega

/-- Complete CTA arrival counts map under `slotHandCount` to the exact slot generation counts
(64 generations on slots 0–8, 63 generations on slots 9–31). -/
theorem slotHandCount_complete (d : Fin 2) (p : Fin slots) :
    slotHandCount Bool.true p (iterCount (prodCTA d p)) = Generations.terminalValue p.val / 2 ∧
    slotHandCount Bool.false p (iterCount (consCTA d p)) = Generations.terminalValue p.val / 2 := by
  fin_cases d <;> fin_cases p <;> decide

/-! ## Section 2: Generalized geometry-placed Appendix A word scripts & `AppendixProjection` compatibility -/

/-- Place one Appendix A hand-model word event (wait or release SET) onto destination rank `d`,
physical slot `p`, and its owning CTA (`prodCTA d p` or `consCTA d p`). -/
def placeAppendixWord (d : Fin 2) (p : Fin slots) (prod : Bool) (obs : Agent × Event) :
    Option (Agent × Event) := do
  let expectedActor := if prod then Tutorial01.producer else Tutorial01.consumer
  let placedActor := ctaAgent (if prod then prodCTA d p else consCTA d p)
  guard (obs.1 = expectedActor)
  match obs.2 with
  | .wait (.word addr) cmp threshold mode =>
    guard (addr = Tutorial01.signal)
    return (placedActor, .wait (.word (sig d p.val)) cmp threshold mode)
  | .bump ⟨.word addr, .set, val, mode⟩ =>
    guard (addr = Tutorial01.signal)
    return (placedActor, .bump ⟨.word (sig d p.val), .set, val, mode⟩)
  | _ => none

/-- Word-event projection of one generation `g` of the Appendix A hand script
(`Tutorial01.produce` / `Tutorial01.consume` patched with `variant .sys .sys`). -/
def appendixHandTurn (rd : DL.WaitReading) (prod : Bool) (g : Nat) : DTrace :=
  let script :=
    if prod then Tutorial01.produce (AppendixProjection.comparison rd) (fun _ => .of .nat 0) g
    else Tutorial01.consume (AppendixProjection.comparison rd) g
  AppendixProjection.words
    (ScopeCheckTutorial01.variant .sys .sys (script.map fun e => (e.actor, e.event)))

/-- Place one generation `g` of the Appendix A hand-model word script onto destination `d`,
physical slot `p`, and role `prod`. -/
def placeAppendixTurn (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots) (prod : Bool) (g : Nat) :
    Option DTrace :=
  (appendixHandTurn rd prod g).mapM (placeAppendixWord d p prod)

/-- Closed-form geometry-placed Appendix A word pair (acquire wait followed by release SET) for
destination `d`, physical slot `p`, role `prod`, and generation `g`. -/
def placedTurnWords (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots) (prod : Bool) (g : Nat) : DTrace :=
  let a := ctaAgent (if prod then prodCTA d p else consCTA d p)
  let threshold := if prod then 2 * g else 2 * g + 1
  [(a, firstWait rd d p.val threshold),
   (a, .bump ⟨.word (sig d p.val), .set, threshold + 1, .atomic .sys .release⟩)]

/-- For every wait reading, destination rank, physical slot, role, and generation, placing the
Appendix A hand script yields `placedTurnWords` verbatim. -/
theorem placeAppendixTurn_eq (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots) (prod : Bool) (g : Nat) :
    placeAppendixTurn rd d p prod g = some (placedTurnWords rd d p prod g) := by
  cases rd <;> cases prod <;> rfl

/-- Placed Appendix A word pair for source iteration `j` of CTA `q`. -/
def ctaIterWords (rd : DL.WaitReading) (q : CTA) (j : Nat) : DTrace :=
  let i := itemOf q j
  placedTurnWords rd (destRank q) ⟨i % slots, Nat.mod_lt _ (by decide)⟩ (isProd q) (i / slots)

theorem ctaIterWords_eq_ev (rd : DL.WaitReading) (q : CTA) (j : Nat) :
    ctaIterWords rd q j = [(ctaAgent q, (waitEv rd q j).event), (ctaAgent q, (setEv q j).event)] := by
  unfold ctaIterWords placedTurnWords waitEv setEv
  cases hp : isProd q
  · simp [consCTA_of_cta hp j]
  · simp [prodCTA_of_cta hp j]

/-- Full placed Appendix A word script for CTA `q` across all `iterCount q` source iterations. -/
def ctaFullWordScript (rd : DL.WaitReading) (q : CTA) : DTrace :=
  (List.range (iterCount q)).flatMap (ctaIterWords rd q)

/-- Number of word events emitted by CTA `q` up to discrete phase `ph`. -/
def ctaWordCount (q : CTA) : Phase → Nat
  | .entry => 0
  | .iter j .waitWait => 2 * j
  | .iter j .setReady => 2 * j + 2
  | .iter j _ => 2 * j + 1
  | .done => 2 * iterCount q

/-- Placed Appendix A word script for CTA `q` at discrete phase `ph`. -/
def ctaWordScript (rd : DL.WaitReading) (q : CTA) (ph : Phase) : DTrace :=
  (ctaFullWordScript rd q).take (ctaWordCount q ph)

/-- Placed Appendix A word pair for turn `t` on physical signal slot `(d, p)`:
even `t = 2g` is producer generation `g`, odd `t = 2g + 1` is consumer generation `g`. -/
def slotTurnWords (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots) (t : Nat) : DTrace :=
  placedTurnWords rd d p (decide (t % 2 = 0)) (t / 2)

/-- Full placed Appendix A word script for physical signal slot `(d, p)` across all
`Generations.terminalValue p.val` alternating turns (128 turns / 256 word events on slots 0–8,
126 turns / 252 word events on slots 9–31). -/
def slotFullWordScript (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots) : DTrace :=
  (List.range (Generations.terminalValue p.val)).flatMap (slotTurnWords rd d p)

/-- Word events emitted on one physical slot by a single role cursor `c` (`0, 1, 1, 2, ...`). -/
def roleWordCount (c : Nat) : Nat :=
  2 * (c / 3) + if c % 3 = 0 then 0 else 1

/-- Total word events emitted on one physical slot at `SlotProtocol.Cursors` `c`. -/
def slotWordCount (c : Cursors) : Nat :=
  roleWordCount c.producer + roleWordCount c.consumer

/-- Placed Appendix A word script for physical signal slot `(d, p)` at cursor state `c`. -/
def slotWordScript (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots) (c : Cursors) : DTrace :=
  (slotFullWordScript rd d p).take (slotWordCount c)

/-- Predicate selecting word events targeting physical signal slot `sig d p.val`. -/
def atPhysSlot (d : Fin 2) (p : Fin slots) (x : Agent × Event) : Bool :=
  match x.2 with
  | .wait (.word a) .. => a == sig d p.val
  | e => e.bump?.any (fun b => b.counter == .word (sig d p.val))

theorem atPhysSlot_slot0 : atPhysSlot 1 ⟨0, by decide⟩ = atSlot := by
  funext ⟨a, e⟩
  cases e <;> rfl

/-- Word-event subsequence of `t` filtered to CTA `q`. -/
def ctaWordEvents (t : DTrace) (q : CTA) : DTrace :=
  (AppendixProjection.words t).filter fun x => decide (x.1 = ctaAgent q)

/-- Word-event subsequence of `t` filtered to physical signal slot `(d, p)`. -/
def slotWordEvents (t : DTrace) (d : Fin 2) (p : Fin slots) : DTrace :=
  (AppendixProjection.words t).filter (atPhysSlot d p)

/-! ### List-prefix helper lemmas for flat-mapped 2-event scripts -/

private theorem flatMap_pair_length {α : Type} (f : Nat → List α) (h2 : ∀ k, (f k).length = 2)
    (n : Nat) : ((List.range n).flatMap f).length = 2 * n := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.flatMap_append, List.length_append, ih]
    simp [h2 k]
    omega

private theorem flatMap_pair_take_even {α : Type} (f : Nat → List α) (h2 : ∀ k, (f k).length = 2)
    {n m : Nat} (hm : m ≤ n) :
    ((List.range n).flatMap f).take (2 * m) = (List.range m).flatMap f := by
  have hsplit : List.range n = List.range m ++ (List.range (n - m)).map (· + m) := by
    induction n generalizing m with
    | zero =>
      obtain rfl : m = 0 := by omega
      simp
    | succ k ih =>
      by_cases hmk : m = k + 1
      · subst hmk; simp
      · have hle : m ≤ k := by omega
        rw [List.range_succ, ih hle]
        have hsub : k + 1 - m = (k - m) + 1 := by omega
        rw [hsub, List.range_succ, List.map_append, List.append_assoc]
        simp [Nat.sub_add_cancel hle]
  rw [hsplit, List.flatMap_append, List.take_append_of_le_length]
  · rw [List.take_of_length_le (by rw [flatMap_pair_length f h2 m])]
  · rw [flatMap_pair_length f h2 m]

private theorem flatMap_pair_take_odd {α : Type} (f : Nat → List α)
    (e0 e1 : Nat → α) (hf : ∀ k, f k = [e0 k, e1 k])
    {n m : Nat} (hm : m < n) :
    ((List.range n).flatMap f).take (2 * m + 1) =
      ((List.range n).flatMap f).take (2 * m) ++ [e0 m] := by
  have h2 : ∀ k, (f k).length = 2 := fun k => by rw [hf k]; rfl
  have hle : m + 1 ≤ n := hm
  have htake : ((List.range n).flatMap f).take (2 * (m + 1)) = (List.range (m + 1)).flatMap f :=
    flatMap_pair_take_even f h2 hle
  have hleft : ((List.range n).flatMap f).take (2 * m) = (List.range m).flatMap f :=
    flatMap_pair_take_even f h2 (Nat.le_of_lt hm)
  have h1 : ((List.range n).flatMap f).take (2 * m + 1) =
      (((List.range n).flatMap f).take (2 * (m + 1))).take (2 * m + 1) := by
    rw [List.take_take, Nat.min_eq_left (by omega)]
  rw [h1, htake, List.range_succ, List.flatMap_append, List.flatMap_singleton, hf m,
    List.take_append, flatMap_pair_length f h2 m]
  have hsub : 2 * m + 1 - 2 * m = 1 := by omega
  rw [hsub, List.take_of_length_le (by rw [flatMap_pair_length f h2 m]; omega), hleft]
  rfl

private theorem flatMap_pair_take_even_succ {α : Type} (f : Nat → List α)
    (e0 e1 : Nat → α) (hf : ∀ k, f k = [e0 k, e1 k])
    {n m : Nat} (hm : m < n) :
    ((List.range n).flatMap f).take (2 * m + 2) =
      ((List.range n).flatMap f).take (2 * m + 1) ++ [e1 m] := by
  have h2 : ∀ k, (f k).length = 2 := fun k => by rw [hf k]; rfl
  rw [flatMap_pair_take_odd f e0 e1 hf hm,
    show 2 * m + 2 = 2 * (m + 1) by omega,
    flatMap_pair_take_even f h2 hm,
    flatMap_pair_take_even f h2 (Nat.le_of_lt hm),
    List.range_succ, List.flatMap_append, List.flatMap_singleton, hf m, List.append_assoc]
  rfl

theorem ctaFullWordScript_length (rd : DL.WaitReading) (q : CTA) :
    (ctaFullWordScript rd q).length = 2 * iterCount q :=
  flatMap_pair_length (ctaIterWords rd q) (fun j => by rw [ctaIterWords_eq_ev]; rfl) (iterCount q)

theorem slotFullWordScript_length (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots) :
    (slotFullWordScript rd d p).length = 2 * Generations.terminalValue p.val :=
  flatMap_pair_length (slotTurnWords rd d p)
    (fun t => by dsimp [slotTurnWords, placedTurnWords]) (Generations.terminalValue p.val)

/-! ### Compatibility with `AppendixProjection` on PE 1, slot 0, generations 0–1 -/

/-- Exact compatibility with `AppendixProjection`: on destination PE 1, slot 0, the first 4 turns
(8 word events, generations 0–1) of `slotFullWordScript` agree literally with the word projection
of `ScopeCheckTutorial01.variant .sys .sys (original (comparison rd))`. -/
theorem slot0_prefix_eq_appendix_words (rd : DL.WaitReading) :
    (slotFullWordScript rd 1 ⟨0, by decide⟩).take 8 =
      AppendixProjection.words
        (ScopeCheckTutorial01.variant .sys .sys
          (ScopeCheckTutorial01.original (AppendixProjection.comparison rd))) := by
  have htake : (slotFullWordScript rd 1 ⟨0, by decide⟩).take 8 =
      (List.range 4).flatMap (slotTurnWords rd 1 ⟨0, by decide⟩) := by
    simpa [slotFullWordScript] using
      flatMap_pair_take_even (slotTurnWords rd 1 ⟨0, by decide⟩)
        (fun t => by dsimp [slotTurnWords, placedTurnWords])
        (show 4 ≤ Generations.terminalValue 0 by decide)
  rw [htake]
  cases rd <;> rfl

/-- Exact compatibility with `AppendixProjection.source_words`: on destination PE 1, slot 0,
generations 0–1, `AppendixProjection.throughReuse` filtered to slot 0 matches the per-actor
filter of `(slotFullWordScript rd 1 ⟨0, _⟩).take 8`. -/
theorem slot0_compat_source_words (rd : DL.WaitReading) (prod : Bool) :
    (AppendixProjection.throughReuse rd prod).map (List.filter (atPhysSlot 1 ⟨0, by decide⟩)) =
      some (((slotFullWordScript rd 1 ⟨0, by decide⟩).take 8).filter fun x =>
        decide (x.1 = if prod then Tutorial01.producer else Tutorial01.consumer)) := by
  rw [atPhysSlot_slot0, AppendixProjection.source_words rd prod, slot0_prefix_eq_appendix_words rd]
  cases rd <;> cases prod <;> rfl'

/-- Exact compatibility with `AppendixProjection.related_replay`: the joined two-generation source
replay of `AppendixProjection.joined rd` projects to `(slotFullWordScript rd 1 ⟨0, _⟩).take 8`. -/
theorem slot0_compat_related_replay (rd : DL.WaitReading) :
    ∃ t, AppendixProjection.joined rd = some t ∧
      (ScopeCheckTutorial01.extract Tutorial01.queue [] t).isSome ∧
      AppendixProjection.words t = (slotFullWordScript rd 1 ⟨0, by decide⟩).take 8 := by
  obtain ⟨t, hjoin, hok, hwords⟩ := AppendixProjection.related_replay rd
  exact ⟨t, hjoin, hok, hwords.trans (slot0_prefix_eq_appendix_words rd).symm⟩

/-- Exact compatibility of the per-CTA script `ctaFullWordScript` on slot 0 (generations 0–1)
with `AppendixProjection.source_words`: filtering CTA `(0, 0)` (producer) or `(1, 16)` (consumer)
to physical slot `(1, 0)` and taking the first 4 word events equals `AppendixProjection.throughReuse`
filtered to slot 0. -/
theorem cta_slot0_compat_source_words (rd : DL.WaitReading) (prod : Bool) :
    let q := if prod then prodCTA 1 ⟨0, by decide⟩ else consCTA 1 ⟨0, by decide⟩
    (AppendixProjection.throughReuse rd prod).map (List.filter (atPhysSlot 1 ⟨0, by decide⟩)) =
      some (((ctaFullWordScript rd q).filter (atPhysSlot 1 ⟨0, by decide⟩)).take 4) := by
  rw [slot0_compat_source_words rd prod, slot0_prefix_eq_appendix_words rd]
  dsimp only
  cases prod
  · simp only [Bool.false_eq_true, ite_false]
    have hsplit : List.range (iterCount (consCTA 1 ⟨0, by decide⟩)) =
        List.range 9 ++ (List.range (iterCount (consCTA 1 ⟨0, by decide⟩) - 9)).map (9 + ·) := by
      have h9 : 9 ≤ iterCount (consCTA 1 ⟨0, by decide⟩) := by decide
      have h := @List.range_add 9 (iterCount (consCTA 1 ⟨0, by decide⟩) - 9)
      rwa [Nat.add_sub_cancel' h9] at h
    unfold ctaFullWordScript
    rw [hsplit, List.flatMap_append, List.filter_append]
    have hpre : (((List.range 9).flatMap (ctaIterWords rd (consCTA 1 ⟨0, by decide⟩))).filter
        (atPhysSlot 1 ⟨0, by decide⟩)) =
        (AppendixProjection.words
          (ScopeCheckTutorial01.variant .sys .sys
            (ScopeCheckTutorial01.original (AppendixProjection.comparison rd)))).filter
          (fun x => decide (x.1 = Tutorial01.consumer)) := by
      cases rd <;> rfl
    have hlen : (((List.range 9).flatMap (ctaIterWords rd (consCTA 1 ⟨0, by decide⟩))).filter
        (atPhysSlot 1 ⟨0, by decide⟩)).length = 4 := by
      rw [hpre]; cases rd <;> rfl
    rw [List.take_append_of_le_length (by omega), List.take_of_length_le (by omega), hpre]
  · simp only [ite_true]
    have hsplit : List.range (iterCount (prodCTA 1 ⟨0, by decide⟩)) =
        List.range 3 ++ (List.range (iterCount (prodCTA 1 ⟨0, by decide⟩) - 3)).map (3 + ·) := by
      have h3 : 3 ≤ iterCount (prodCTA 1 ⟨0, by decide⟩) := by decide
      have h := @List.range_add 3 (iterCount (prodCTA 1 ⟨0, by decide⟩) - 3)
      rwa [Nat.add_sub_cancel' h3] at h
    unfold ctaFullWordScript
    rw [hsplit, List.flatMap_append, List.filter_append]
    have hpre : (((List.range 3).flatMap (ctaIterWords rd (prodCTA 1 ⟨0, by decide⟩))).filter
        (atPhysSlot 1 ⟨0, by decide⟩)) =
        (AppendixProjection.words
          (ScopeCheckTutorial01.variant .sys .sys
            (ScopeCheckTutorial01.original (AppendixProjection.comparison rd)))).filter
          (fun x => decide (x.1 = Tutorial01.producer)) := by
      cases rd <;> rfl
    have hlen : (((List.range 3).flatMap (ctaIterWords rd (prodCTA 1 ⟨0, by decide⟩))).filter
        (atPhysSlot 1 ⟨0, by decide⟩)).length = 4 := by
      rw [hpre]; cases rd <;> rfl
    rw [List.take_append_of_le_length (by omega), List.take_of_length_le (by omega), hpre]

/-! ## Section 3: Trace extraction, slot-script properties, and `sys`-scope reliance -/

private theorem extract_append (q : Addr) (pre t1 t2 : DTrace) :
    ScopeCheckTutorial01.extract q pre (t1 ++ t2) = do
      let a ← ScopeCheckTutorial01.extract q pre t1
      let b ← ScopeCheckTutorial01.extract q (pre ++ t1) t2
      return a ++ b := by
  induction t1 generalizing pre with
  | nil => simp [ScopeCheckTutorial01.extract]
  | cons x rest ih =>
    simp only [List.cons_append, head_step]
    cases h : observe q pre x with
    | none => simp
    | some a =>
      simp only [ih (pre ++ [x]), List.append_assoc, List.singleton_append]
      cases h1 : ScopeCheckTutorial01.extract q (pre ++ [x]) rest with
      | none => simp [Bind.bind, Option.bind]
      | some b =>
        cases h2 : ScopeCheckTutorial01.extract q (pre ++ x :: rest) t2 with
        | none => simp [Bind.bind, Option.bind]
        | some c =>
          simp [Bind.bind, Option.bind, Pure.pure, List.append_assoc]

private theorem wordEvent_and_atPhysSlot_of_bump (d : Fin 2) (p : Fin slots) (x : Agent × Event)
    (b : Bump) (hb : x.2.bump? = some b) (hc : b.counter = .word (sig d p.val)) :
    AppendixProjection.wordEvent x = Bool.true ∧ atPhysSlot d p x = Bool.true := by
  refine ⟨keep_bump x b (sig d p.val) hb hc, ?_⟩
  obtain ⟨a, e⟩ := x
  cases e <;> simp_all [atPhysSlot, Event.bump?]

private theorem slotWord_count (t : DTrace) (d : Fin 2) (p : Fin slots) :
    Counter.value (fun _ => 0) (slotWordEvents t d p) (.word (sig d p.val)) =
      Counter.value (fun _ => 0) t (.word (sig d p.val)) := by
  have hfilt : slotWordEvents t d p = t.filter (fun x => AppendixProjection.wordEvent x && atPhysSlot d p x) := by
    simp [slotWordEvents, AppendixProjection.words, List.filter_filter, Bool.and_comm]
  rw [hfilt]
  unfold Counter.value
  rw [List.foldl_filter]
  congr 1
  funext n x
  split
  · rfl
  · rename_i hn
    cases h : x.2.bump? with
    | none => rfl
    | some b =>
      have hne : b.counter ≠ .word (sig d p.val) := by
        intro hc
        obtain ⟨hw, hs⟩ := wordEvent_and_atPhysSlot_of_bump d p x b h hc
        exact hn (by simp [hw, hs])
      change n = if b.counter = .word (sig d p.val) then b.op.apply n b.amount else n
      rw [if_neg hne]

private theorem slotWord_last_writer (t : DTrace) (d : Fin 2) (p : Fin slots) :
    (slotWordEvents t d p).reverse.find?
      (fun x => x.2.bump?.any (fun b => b.counter == .word (sig d p.val))) =
    t.reverse.find?
      (fun x => x.2.bump?.any (fun b => b.counter == .word (sig d p.val))) := by
  have hfilt : slotWordEvents t d p = t.filter (fun x => AppendixProjection.wordEvent x && atPhysSlot d p x) := by
    simp [slotWordEvents, AppendixProjection.words, List.filter_filter, Bool.and_comm]
  rw [hfilt, ← List.filter_reverse, List.find?_filter]
  congr 1
  funext x
  cases h : x.2.bump? with
  | none => simp
  | some b =>
    by_cases hc : b.counter = .word (sig d p.val)
    · obtain ⟨hw, hs⟩ := wordEvent_and_atPhysSlot_of_bump d p x b h hc
      simp [hc, hw, hs]
    · simp [hc]

private theorem slotTurnWords_eq (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots) (t : Nat) :
    slotTurnWords rd d p t =
      [(ctaAgent (if t % 2 = 0 then prodCTA d p else consCTA d p), firstWait rd d p.val t),
       (ctaAgent (if t % 2 = 0 then prodCTA d p else consCTA d p),
         Event.bump ⟨.word (sig d p.val), .set, t + 1, .atomic .sys .release⟩)] := by
  unfold slotTurnWords placedTurnWords
  by_cases hev : t % 2 = 0
  · have hmul : 2 * (t / 2) = t := by omega
    simp [hev, hmul]
  · have hmul : 2 * (t / 2) + 1 = t := by omega
    simp [hev, hmul]

private theorem slotTurnActor_ne_rank (d : Fin 2) (p : Fin slots) (t : Nat) :
    (ctaAgent (if t % 2 = 0 then prodCTA d p else consCTA d p)).rankOf ≠
      (ctaAgent (if (t + 1) % 2 = 0 then prodCTA d p else consCTA d p)).rankOf := by
  by_cases hev : t % 2 = 0
  · have hodd : ¬ ((t + 1) % 2 = 0) := by omega
    fin_cases d <;> simp [hev, hodd, ctaAgent, prodCTA, consCTA, Agent.rankOf]
  · have hodd : (t + 1) % 2 = 0 := by omega
    fin_cases d <;> simp [hev, hodd, ctaAgent, prodCTA, consCTA, Agent.rankOf]

private theorem counter_slotFull_take_even (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots)
    {m : Nat} (hm : m ≤ Generations.terminalValue p.val) :
    Counter.value (fun _ => 0) ((slotFullWordScript rd d p).take (2 * m)) (.word (sig d p.val)) = m := by
  have htake : (slotFullWordScript rd d p).take (2 * m) =
      (List.range m).flatMap (slotTurnWords rd d p) := by
    simpa [slotFullWordScript] using
      flatMap_pair_take_even (slotTurnWords rd d p) (fun t => by rw [slotTurnWords_eq]; rfl) hm
  rw [htake]
  cases m with
  | zero => rfl
  | succ k =>
    rw [List.range_succ, List.flatMap_append, List.flatMap_singleton, slotTurnWords_eq]
    simp [Counter.value, List.foldl_append, firstWait, Event.bump?]
    rfl

private theorem last_writer_slotFull_take_zero (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots) :
    ((slotFullWordScript rd d p).take 0).reverse.find?
      (fun x => x.2.bump?.any (fun b => b.counter == .word (sig d p.val))) = none := rfl

private theorem last_writer_slotFull_take_succ (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots)
    {k : Nat} (hk : k + 1 ≤ Generations.terminalValue p.val) :
    ((slotFullWordScript rd d p).take (2 * (k + 1))).reverse.find?
      (fun x => x.2.bump?.any (fun b => b.counter == .word (sig d p.val))) =
    some (ctaAgent (if k % 2 = 0 then prodCTA d p else consCTA d p),
      Event.bump ⟨.word (sig d p.val), .set, k + 1, .atomic .sys .release⟩) := by
  have htake : (slotFullWordScript rd d p).take (2 * (k + 1)) =
      (List.range (k + 1)).flatMap (slotTurnWords rd d p) := by
    simpa [slotFullWordScript] using
      flatMap_pair_take_even (slotTurnWords rd d p) (fun t => by rw [slotTurnWords_eq]; rfl) hk
  rw [htake, List.range_succ, List.flatMap_append, List.flatMap_singleton, slotTurnWords_eq]
  simp [Event.bump?]

private theorem scopeConsistent_sys_pair (payload : Addr) (d : Fin 2) (p : Fin slots)
    (rd : DL.WaitReading) (w r : Agent) (n : Nat) :
    scopeConsistent .global
      [⟨payload, (w, Event.bump ⟨.word (sig d p.val), .set, n, .atomic .sys .release⟩),
        (r, firstWait rd d p.val n)⟩] = Bool.true := by
  unfold scopeConsistent
  simp [firstWait, sig, Event.releaseOf?, Event.acquireOf?, Mode.Pairs, Scope.covers,
    MemOrder.releases, MemOrder.acquires]

private theorem scopeConsistent_append (reach : ShmemReach) (xs ys : List ScopeReliance) :
    scopeConsistent reach (xs ++ ys) = (scopeConsistent reach xs && scopeConsistent reach ys) := by
  simp [scopeConsistent, List.all_append]

/-- Every prefix of `slotFullWordScript` is accepted by `ScopeCheckTutorial01.extract`, has exact
handoff count `(n + 1) / 2 - 1`, satisfies `scopeConsistent .global`, and every reliance pair
carries a cross-rank `SyncEdge .global`. -/
theorem extract_slotFullWordScript_take (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots)
    (n : Nat) (hn : n ≤ 2 * Generations.terminalValue p.val) (payload : Addr) :
    ∃ pairs : List ScopeReliance,
      ScopeCheckTutorial01.extract payload [] ((slotFullWordScript rd d p).take n) = some pairs ∧
      scopeConsistent .global pairs = Bool.true ∧
      pairs.length = (n + 1) / 2 - 1 ∧
      ∀ r ∈ pairs, SyncEdge .global r.cell r.writer r.reader ∧ r.writer.1.rankOf ≠ r.reader.1.rankOf := by
  induction n with
  | zero =>
    exact ⟨[], rfl, rfl, rfl, fun _ h => by cases h⟩
  | succ n ih =>
    obtain ⟨pairs, hex, hsc, hlen, hsync⟩ := ih (Nat.le_of_lt hn)
    have h2 : ∀ t, slotTurnWords rd d p t =
        [(ctaAgent (if t % 2 = 0 then prodCTA d p else consCTA d p), firstWait rd d p.val t),
         (ctaAgent (if t % 2 = 0 then prodCTA d p else consCTA d p),
           Event.bump ⟨.word (sig d p.val), .set, t + 1, .atomic .sys .release⟩)] := slotTurnWords_eq rd d p
    by_cases hev : n % 2 = 0
    · set m := n / 2
      have hm_eq : n = 2 * m := by omega
      have hm_lt : m < Generations.terminalValue p.val := by omega
      have hstep : (slotFullWordScript rd d p).take (n + 1) =
          (slotFullWordScript rd d p).take (2 * m) ++
            [(ctaAgent (if m % 2 = 0 then prodCTA d p else consCTA d p), firstWait rd d p.val m)] := by
        rw [hm_eq]
        exact flatMap_pair_take_odd (slotTurnWords rd d p) _ _ h2 hm_lt
      rw [hstep, extract_append, List.nil_append, ← hm_eq, hex]
      simp only [Bind.bind, Option.bind]
      have hcnt : Counter.value (fun _ => 0) ((slotFullWordScript rd d p).take n) (.word (sig d p.val)) = m := by
        rw [hm_eq]; exact counter_slotFull_take_even rd d p (Nat.le_of_lt hm_lt)
      have henab : enabled (waitCmp rd) m m = Bool.true := by
        cases rd <;> simp [enabled, waitCmp, Cmp.holds]
      have hobs : observe payload ((slotFullWordScript rd d p).take n)
          (ctaAgent (if m % 2 = 0 then prodCTA d p else consCTA d p), firstWait rd d p.val m) =
          some (relied payload ((slotFullWordScript rd d p).take n)
            (ctaAgent (if m % 2 = 0 then prodCTA d p else consCTA d p))
            (firstWait rd d p.val m) (sig d p.val)) := by
        dsimp only [observe, firstWait]
        change (if enabled (waitCmp rd)
            (Counter.value (fun _ => 0) ((slotFullWordScript rd d p).take n) (.word (sig d p.val))) m then
            some (relied payload ((slotFullWordScript rd d p).take n)
              (ctaAgent (if m % 2 = 0 then prodCTA d p else consCTA d p))
              (firstWait rd d p.val m) (sig d p.val)) else none) = _
        rw [hcnt, henab]
        rfl
      cases hm0 : m with
      | zero =>
        have hn0 : n = 0 := by omega
        have hfind : ((slotFullWordScript rd d p).take n).reverse.find?
            (fun x => x.2.bump?.any (fun b => b.counter == .word (sig d p.val))) = none := by
          rw [hn0]; exact last_writer_slotFull_take_zero rd d p
        have hrel : relied payload ((slotFullWordScript rd d p).take n)
            (ctaAgent (if 0 % 2 = 0 then prodCTA d p else consCTA d p))
            (firstWait rd d p.val 0) (sig d p.val) = [] := by
          simp [relied, hfind]
        have htail : ScopeCheckTutorial01.extract payload ((slotFullWordScript rd d p).take n)
            [(ctaAgent (if 0 % 2 = 0 then prodCTA d p else consCTA d p), firstWait rd d p.val 0)] =
            some [] := by
          rw [head_step]
          rw [hm0] at hobs
          rw [hobs, hrel]
          rfl
        refine ⟨pairs, ?_, hsc, by omega, hsync⟩
        rw [htail]
        simp [Pure.pure]
      | succ k =>
        have hfind : ((slotFullWordScript rd d p).take n).reverse.find?
            (fun x => x.2.bump?.any (fun b => b.counter == .word (sig d p.val))) =
            some (ctaAgent (if k % 2 = 0 then prodCTA d p else consCTA d p),
              Event.bump ⟨.word (sig d p.val), .set, k + 1, .atomic .sys .release⟩) := by
          rw [hm_eq, hm0]
          exact last_writer_slotFull_take_succ rd d p (by omega)
        let w : Agent × Event :=
          (ctaAgent (if k % 2 = 0 then prodCTA d p else consCTA d p),
            Event.bump ⟨.word (sig d p.val), .set, k + 1, .atomic .sys .release⟩)
        let r : Agent × Event :=
          (ctaAgent (if (k + 1) % 2 = 0 then prodCTA d p else consCTA d p),
            firstWait rd d p.val (k + 1))
        have hrel : relied payload ((slotFullWordScript rd d p).take n) r.1 r.2 (sig d p.val) =
            [⟨payload, w, r⟩] := by
          simp [relied, hfind, w, r]
        have htail : ScopeCheckTutorial01.extract payload ((slotFullWordScript rd d p).take n)
            [(ctaAgent (if (k + 1) % 2 = 0 then prodCTA d p else consCTA d p),
              firstWait rd d p.val (k + 1))] =
            some [⟨payload, w, r⟩] := by
          rw [head_step]
          rw [hm0] at hobs
          rw [hobs, hrel]
          rfl
        have hsc1 : scopeConsistent .global [⟨payload, w, r⟩] = Bool.true := by
          simpa [w, r] using scopeConsistent_sys_pair payload d p rd w.1 r.1 (k + 1)
        refine ⟨pairs ++ [⟨payload, w, r⟩], ?_, ?_, by simp [hlen]; omega, ?_⟩
        · rw [htail]
          simp [Pure.pure]
        · rw [scopeConsistent_append, hsc, hsc1]; rfl
        · intro x hx
          rcases List.mem_append.mp hx with hx | hx
          · exact hsync x hx
          · obtain rfl := List.mem_singleton.mp hx
            exact ⟨scopeConsistent_sound .global [⟨payload, w, r⟩] hsc1 _ (List.mem_singleton_self _),
              by simpa [w, r] using slotTurnActor_ne_rank d p k⟩
    · let m := n / 2
      have hm_eq : n = 2 * m + 1 := by omega
      have hm_lt : m < Generations.terminalValue p.val := by omega
      have hstep : (slotFullWordScript rd d p).take (n + 1) =
          (slotFullWordScript rd d p).take (2 * m + 1) ++
            [(ctaAgent (if m % 2 = 0 then prodCTA d p else consCTA d p),
              Event.bump ⟨.word (sig d p.val), .set, m + 1, .atomic .sys .release⟩)] := by
        rw [hm_eq]
        exact flatMap_pair_take_even_succ (slotTurnWords rd d p) _ _ h2 hm_lt
      rw [hstep, extract_append, List.nil_append, ← hm_eq, hex]
      refine ⟨pairs, ?_, hsc, by omega, hsync⟩
      simp [ScopeCheckTutorial01.extract]

theorem words_slotFullWordScript_take (rd : DL.WaitReading) (d : Fin 2) (p : Fin slots) (n : Nat) :
    AppendixProjection.words ((slotFullWordScript rd d p).take n) =
      (slotFullWordScript rd d p).take n := by
  unfold AppendixProjection.words
  rw [List.filter_eq_self]
  intro x hx
  have hmem := List.mem_of_mem_take hx
  simp only [slotFullWordScript, List.mem_flatMap] at hmem
  obtain ⟨t, _, ht⟩ := hmem
  rw [slotTurnWords_eq] at ht
  simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
  rcases ht with rfl | rfl <;> simp [AppendixProjection.wordEvent, firstWait, Event.bump?, isWord]

/-! ## Section 4: Whole-run per-entry (per-CTA and per-slot) correspondence on `hostLaunch` -/

/-- Exact handoff count sum across all 64 physical signal slots for a given grid state. -/
def totalHandoffs (ph : CTA → Phase) : Nat :=
  ∑ d : Fin 2, ∑ p : Fin slots, ((slotWordCount (gridOf ph (d, p.val)) + 1) / 2 - 1)

private theorem totalHandoffs_init : totalHandoffs (fun _ => .entry) = 0 := by
  simp [totalHandoffs, gridOf_init, slotWordCount, roleWordCount]

private theorem totalHandoffs_done (ph : CTA → Phase) (hall : ∀ q, ph q = .done) :
    totalHandoffs ph = 8036 := by
  have hterm : ∀ (d : Fin 2) (p : Fin slots),
      (slotWordCount (gridOf ph (d, p.val)) + 1) / 2 - 1 = Generations.terminalValue p.val - 1 := by
    intro d p
    rw [gridOf_done ph hall d p]
    unfold slotWordCount roleWordCount Generations.terminalValue inputItems slots
    have hmod : 2025 % 32 = 9 := by decide
    rw [hmod]
    by_cases hp : p.val < 9 <;> simp [hp]
  simp only [totalHandoffs, hterm]
  decide

/-- Whole-run per-entry correspondence invariant maintained at every reachable S4 configuration
of `hostLaunch rd physicalWriter` from any `HostInit initial`. -/
structure CorrInv (rd : DL.WaitReading) (initial : DistState) (s : Config Cursor) (ph : CTA → Phase) : Prop where
  state : StateInv rd initial s ph
  ctaWords : ∀ q : CTA, ctaWordEvents s.trace q = ctaWordScript rd q (ph q)
  slotWords : ∀ (d : Fin 2) (p : Fin slots),
    slotWordEvents s.trace d p = slotWordScript rd d p (gridOf ph (d, p.val))
  extractOk : ∀ payload : Addr, ∃ pairs : List ScopeReliance,
    ScopeCheckTutorial01.extract payload [] s.trace = some pairs ∧
    scopeConsistent .global pairs = Bool.true ∧
    pairs.length = totalHandoffs ph ∧
    ∀ r ∈ pairs, SyncEdge .global r.cell r.writer r.reader ∧ r.writer.1.rankOf ≠ r.reader.1.rankOf

private theorem corrInv_init (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial) :
    CorrInv rd initial ((hostLaunch rd physicalWriter).initial initial) (fun _ => .entry) where
  state := stateInv_init rd hinit
  ctaWords := fun q => by
    simp [ctaWordEvents, AppendixProjection.words, ctaWordScript, ctaWordCount, Launch.initial, Machine.trace]
  slotWords := fun d p => by
    simp [slotWordEvents, AppendixProjection.words, slotWordScript, gridOf_init, slotWordCount, roleWordCount,
      Launch.initial, Machine.trace]
  extractOk := fun payload =>
    ⟨[], rfl, rfl, totalHandoffs_init.symm, fun _ h => by cases h⟩

private theorem ctaWordEvents_append_nonWord {tr : DTrace} {x : Agent × Event}
    (hn : AppendixProjection.wordEvent x = Bool.false) (q : CTA) :
    ctaWordEvents (tr ++ [x]) q = ctaWordEvents tr q := by
  simp [ctaWordEvents, AppendixProjection.words, List.filter_append, hn]

private theorem slotWordEvents_append_nonWord {tr : DTrace} {x : Agent × Event}
    (hn : AppendixProjection.wordEvent x = Bool.false) (d : Fin 2) (p : Fin slots) :
    slotWordEvents (tr ++ [x]) d p = slotWordEvents tr d p := by
  simp [slotWordEvents, AppendixProjection.words, List.filter_append, hn]

private theorem roleWordCount_step_copy (g : Nat) :
    roleWordCount (3 * g + 2) = roleWordCount (3 * g + 1) := by
  unfold roleWordCount; split <;> split <;> omega

private theorem roleWordCount_le {c k : Nat} (h : c ≤ 3 * k) : roleWordCount c ≤ 2 * k := by
  unfold roleWordCount; split <;> omega

private theorem ordered_wait_slotWordCount_prod {c : Cursors} {w g : Nat}
    (hord : Ordered c w) (hprod : c.producer = 3 * g) (hge : 2 * g ≤ w) :
    c.consumer = 3 * g ∧ slotWordCount c = 4 * g := by
  rcases hord with ⟨hcm, hdiv, hw⟩ | ⟨_, hdiv, hw⟩
  · have hcons : c.consumer = 3 * g := by omega
    refine ⟨hcons, ?_⟩
    unfold slotWordCount roleWordCount; rw [hprod, hcons]; split <;> omega
  · omega

private theorem ordered_wait_slotWordCount_cons {c : Cursors} {w g : Nat}
    (hord : Ordered c w) (hcons : c.consumer = 3 * g) (hge : 2 * g + 1 ≤ w) :
    c.producer = 3 * (g + 1) ∧ slotWordCount c = 4 * g + 2 := by
  rcases hord with ⟨_, hdiv, hw⟩ | ⟨hpm, hdiv, hw⟩
  · omega
  · have hprod : c.producer = 3 * (g + 1) := by omega
    refine ⟨hprod, ?_⟩
    unfold slotWordCount roleWordCount; rw [hprod, hcons]; split <;> split <;> omega

private theorem ordered_set_slotWordCount_prod {c : Cursors} {w g : Nat}
    (hord : Ordered c w) (hprod : c.producer = 3 * g + 2) :
    c.consumer = 3 * g ∧ slotWordCount c = 4 * g + 1 := by
  rcases hord with ⟨hcm, hdiv, _⟩ | ⟨hpm, _, _⟩
  · have hcons : c.consumer = 3 * g := by omega
    refine ⟨hcons, ?_⟩
    unfold slotWordCount roleWordCount; rw [hprod, hcons]; split <;> (try split) <;> omega
  · omega

private theorem ordered_set_slotWordCount_cons {c : Cursors} {w g : Nat}
    (hord : Ordered c w) (hcons : c.consumer = 3 * g + 2) :
    c.producer = 3 * (g + 1) ∧ slotWordCount c = 4 * g + 3 := by
  rcases hord with ⟨hcm, _, _⟩ | ⟨hpm, hdiv, _⟩
  · omega
  · have hprod : c.producer = 3 * (g + 1) := by omega
    refine ⟨hprod, ?_⟩
    unfold slotWordCount roleWordCount; rw [hprod, hcons]; split <;> split <;> omega

private theorem slot_gen_bound (q : CTA) {j : Nat} (hj : j < iterCount q) :
    let i := itemOf q j
    let pos : Fin slots := ⟨i % slots, Nat.mod_lt _ (by decide)⟩
    2 * (i / slots) + (if isProd q then 0 else 1) < Generations.terminalValue pos.val := by
  have hi : itemOf q j < inputItems := itemOf_bound hj
  unfold inputItems at hi
  dsimp only
  unfold Generations.terminalValue inputItems slots
  have hmod : 2025 % 32 = 9 := by decide
  rw [hmod]
  cases isProd q <;> (simp only [Bool.false_eq_true, ite_true, ite_false]; split <;> omega)

private theorem totalHandoffs_congr {ph1 ph2 : CTA → Phase}
    (h : ∀ (d : Fin 2) (p : Fin slots), slotWordCount (gridOf ph1 (d, p.val)) = slotWordCount (gridOf ph2 (d, p.val))) :
    totalHandoffs ph1 = totalHandoffs ph2 := by
  unfold totalHandoffs
  apply Finset.sum_congr rfl; intro d _
  apply Finset.sum_congr rfl; intro p _
  rw [h d p]

private theorem totalHandoffs_inc_one {ph ph' : CTA → Phase} (d0 : Fin 2) (p0 : Fin slots)
    (hother : ∀ (d : Fin 2) (p : Fin slots), (d, p) ≠ (d0, p0) →
      slotWordCount (gridOf ph' (d, p.val)) = slotWordCount (gridOf ph (d, p.val)))
    (hat : (slotWordCount (gridOf ph' (d0, p0.val)) + 1) / 2 - 1 =
      ((slotWordCount (gridOf ph (d0, p0.val)) + 1) / 2 - 1) + 1) :
    totalHandoffs ph' = totalHandoffs ph + 1 := by
  unfold totalHandoffs
  let f : Fin 2 → Fin slots → Nat := fun d p => (slotWordCount (gridOf ph (d, p.val)) + 1) / 2 - 1
  let f' : Fin 2 → Fin slots → Nat := fun d p => (slotWordCount (gridOf ph' (d, p.val)) + 1) / 2 - 1
  have hsum : ∀ d : Fin 2, ∑ p : Fin slots, f' d p =
      (∑ p : Fin slots, f d p) + if d = d0 then 1 else 0 := by
    intro d
    by_cases hd : d = d0
    · subst hd
      rw [if_pos rfl, ← Finset.add_sum_erase _ _ (Finset.mem_univ p0),
        ← Finset.add_sum_erase _ _ (Finset.mem_univ p0)]
      have hrest : ∑ p ∈ Finset.univ.erase p0, f' d p = ∑ p ∈ Finset.univ.erase p0, f d p := by
        apply Finset.sum_congr rfl; intro p hp
        have hne : (d, p) ≠ (d, p0) := fun heq => (Finset.mem_erase.mp hp).1 (Prod.mk.inj heq).2
        simp [f, f', hother d p hne]
      rw [hrest]; change f' d p0 + _ = f d p0 + _ + 1
      have h0 : f' d p0 = f d p0 + 1 := hat
      omega
    · rw [if_neg hd, Nat.add_zero]
      apply Finset.sum_congr rfl; intro p _
      have hne : (d, p) ≠ (d0, p0) := fun heq => hd (Prod.mk.inj heq).1
      simp [f, f', hother d p hne]
  change ∑ d : Fin 2, ∑ p : Fin slots, f' d p = (∑ d : Fin 2, ∑ p : Fin slots, f d p) + 1
  simp_rw [hsum, Finset.sum_add_distrib]
  simp

private theorem ph'_eq_update {rd initial t ph ph' q}
    (inv' : StateInv rd initial t ph')
    (hother : ∀ q' ≠ q, ph' q' = ph q') (hdec : remaining q (ph' q) + 1 = remaining q (ph q))
    {phNew : Phase} (hval : phNew.valid q) (hrem : remaining q phNew + 1 = remaining q (ph q)) :
    ph' = Function.update ph q phNew := by
  funext q'
  by_cases eq : q' = q
  · subst eq; rw [Function.update_self]
    exact phase_step_unique (inv'.ctas q').1 hval (by omega)
  · rw [Function.update_of_ne eq]; exact hother q' eq

private theorem corrInv_step_same_words {rd initial s t ph ph' q}
    (cinv : CorrInv rd initial s ph) (inv' : StateInv rd initial t ph')
    (hother : ∀ q' ≠ q, ph' q' = ph q')
    (hctaSame : ctaWordCount q (ph' q) = ctaWordCount q (ph q))
    (hslotSame : ∀ (d : Fin 2) (p : Fin slots),
      slotWordCount (gridOf ph' (d, p.val)) = slotWordCount (gridOf ph (d, p.val)))
    (hctaTrace : ∀ q', ctaWordEvents t.trace q' = ctaWordEvents s.trace q')
    (hslotTrace : ∀ d p, slotWordEvents t.trace d p = slotWordEvents s.trace d p)
    (hextract : ∀ payload : Addr, ScopeCheckTutorial01.extract payload [] t.trace =
      ScopeCheckTutorial01.extract payload [] s.trace) :
    CorrInv rd initial t ph' where
  state := inv'
  ctaWords := fun q' => by
    rw [hctaTrace q', cinv.ctaWords q']
    unfold ctaWordScript
    by_cases eq : q' = q
    · subst eq; rw [hctaSame]
    · rw [hother q' eq]
  slotWords := fun d p => by
    rw [hslotTrace d p, cinv.slotWords d p]
    unfold slotWordScript
    rw [hslotSame d p]
  extractOk := fun payload => by
    rw [hextract payload, totalHandoffs_congr hslotSame]
    exact cinv.extractOk payload

private theorem wait_enabled_le {rd : DL.WaitReading} {old val : Nat}
    (h : (waitCmp rd).holds old val) : val ≤ old := by
  cases rd <;> simp [waitCmp, Cmp.holds] at h <;> omega

set_option maxHeartbeats 1200000 in
private theorem corrInv_step {rd initial s c t ph} (hinit : HostInit initial)
    (cinv : CorrInv rd initial s ph)
    (hst : step (hostLaunch rd physicalWriter) s c t) :
    ∃ ph', CorrInv rd initial t ph' := by
  have inv := cinv.state
  obtain ⟨ph', inv', q0, hother, hdec⟩ := stateInv_step inv hst
  refine ⟨ph', ?_⟩
  cases hst with
  | @deliver pre post o b old hout =>
    rw [inv.pending] at hout; cases pre <;> simp at hout
  | @segment a pc seg mem hatPC hcode howner _ hok =>
    have hex : ∃ q : CTA, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hatPC; cases hatPC
    obtain ⟨q, rfl⟩ := hex
    have hq0 : q0 = q := step_actor_eq inv inv' (fun b hne => Function.update_of_ne hne ..) hdec
    subst q0
    have htr : ({ s with
        mem := mem,
        history := s.history ++ [.segment (ctaAgent q) (seg.reads s.mem) (seg.writes s.mem)],
        pc := Function.update s.pc (ctaAgent q) ((((hostLaunch rd physicalWriter).program (ctaAgent q)).next pc s.mem).cursor) } : Config Cursor).trace = s.trace :=
      trace_append_segment s.history _ _ _
    obtain ⟨hval, hpcq, _⟩ := inv.ctas q
    rw [hpcq] at hatPC
    cases hph : ph q with
    | done => rw [hph] at hatPC; cases hatPC
    | entry =>
      have hph' : ph' = Function.update ph q (.iter 0 .waitWait) :=
        ph'_eq_update inv' hother hdec (iterCount_pos q)
          (by have hpos := iterCount_pos q; rw [hph]; simp [remaining, StepKind.ord]; omega)
      have hgrid : gridOf ph' = gridOf ph := by
        rw [hph']
        exact gridOf_update_same ph q (.iter 0 .waitWait) (fun p hp32 hown => by rw [hph]; exact slotCursor_entry_to_wait0 q hp32 hown)
      exact corrInv_step_same_words cinv inv' hother
        (by rw [hph', Function.update_self, hph]; rfl)
        (fun d p => by rw [hgrid])
        (fun _ => by rw [htr]) (fun _ _ => by rw [htr]) (fun _ => by rw [htr])
    | iter j kind =>
      have hj : j < iterCount q := by simpa [Phase.valid, hph] using hval
      rw [hph] at hatPC
      cases kind with
      | waitWait | arrWait | phaseWait | shmemWait | sysWait | setWait =>
        simp [expectedPC] at hatPC
      | waitReady =>
        have hph' : ph' = Function.update ph q (.iter j .arrWait) :=
          ph'_eq_update inv' hother hdec hj (by rw [hph]; simp [remaining, StepKind.ord])
        have hslotSame : ∀ (d : Fin 2) (p : Fin slots),
            slotWordCount (gridOf ph' (d, p.val)) = slotWordCount (gridOf ph (d, p.val)) := by
          intro d p
          let pos0 : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
          by_cases hp : isProd q = Bool.true
          · have hgridEq := gridOf_update_atSlot_prod ph q hp j .waitReady .arrWait hph (by simp [slotCursor])
            rw [hph', hgridEq]
            by_cases hsame : (d, p.val) = (destRank q, pos0.val)
            · rw [hsame, Function.update_self]
              have hlt' : itemOf q j % slots < slots := pos0.isLt
              have hpc (h : itemOf q j % slots < slots) : prodCTA (destRank q) ⟨itemOf q j % slots, h⟩ = q := prodCTA_of_cta hp j
              have hcur : (gridOf ph (destRank q, itemOf q j % slots)).producer = 3 * (itemOf q j / 32) + 1 := by
                simp only [gridOf, hlt', dite_true, hpc, hph, slotCursor]
                simp [slots]
              simp only [slotWordCount, pos0, hcur]
              rw [roleWordCount_step_copy]
            · rw [Function.update_of_ne hsame]
          · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
            have hgridEq := gridOf_update_atSlot_cons ph q hhp j .waitReady .arrWait hph (by simp [slotCursor])
            rw [hph', hgridEq]
            by_cases hsame : (d, p.val) = (destRank q, pos0.val)
            · rw [hsame, Function.update_self]
              have hlt' : itemOf q j % slots < slots := pos0.isLt
              have hcc (h : itemOf q j % slots < slots) : consCTA (destRank q) ⟨itemOf q j % slots, h⟩ = q := consCTA_of_cta hhp j
              have hcur : (gridOf ph (destRank q, itemOf q j % slots)).consumer = 3 * (itemOf q j / 32) + 1 := by
                simp only [gridOf, hlt', dite_true, hcc, hph, slotCursor]
                simp [slots]
              simp only [slotWordCount, pos0, hcur]
              rw [roleWordCount_step_copy]
            · rw [Function.update_of_ne hsame]
        exact corrInv_step_same_words cinv inv' hother
          (by rw [hph', Function.update_self, hph]; rfl) hslotSame
          (fun _ => by rw [htr]) (fun _ _ => by rw [htr]) (fun _ => by rw [htr])
      | arrReady =>
        have hph' : ph' = Function.update ph q (.iter j .phaseWait) :=
          ph'_eq_update inv' hother hdec hj (by rw [hph]; simp [remaining, StepKind.ord])
        have hgrid : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .phaseWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact corrInv_step_same_words cinv inv' hother
          (by rw [hph', Function.update_self, hph]; rfl) (fun _ _ => by rw [hgrid])
          (fun _ => by rw [htr]) (fun _ _ => by rw [htr]) (fun _ => by rw [htr])
      | phaseReady =>
        have hph' : ph' = Function.update ph q (.iter j .shmemWait) :=
          ph'_eq_update inv' hother hdec hj (by rw [hph]; simp [remaining, StepKind.ord])
        have hgrid : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .shmemWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact corrInv_step_same_words cinv inv' hother
          (by rw [hph', Function.update_self, hph]; rfl) (fun _ _ => by rw [hgrid])
          (fun _ => by rw [htr]) (fun _ _ => by rw [htr]) (fun _ => by rw [htr])
      | shmemReady =>
        have hph' : ph' = Function.update ph q (.iter j .sysWait) :=
          ph'_eq_update inv' hother hdec hj (by rw [hph]; simp [remaining, StepKind.ord])
        have hgrid : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .sysWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact corrInv_step_same_words cinv inv' hother
          (by rw [hph', Function.update_self, hph]; rfl) (fun _ _ => by rw [hgrid])
          (fun _ => by rw [htr]) (fun _ _ => by rw [htr]) (fun _ => by rw [htr])
      | sysReady =>
        have hph' : ph' = Function.update ph q (.iter j .setWait) :=
          ph'_eq_update inv' hother hdec hj (by rw [hph]; simp [remaining, StepKind.ord])
        have hgrid : gridOf ph' = gridOf ph := by
          rw [hph']; exact gridOf_update_same ph q (.iter j .setWait) (fun _ _ _ => by rw [hph]; simp [slotCursor])
        exact corrInv_step_same_words cinv inv' hother
          (by rw [hph', Function.update_self, hph]; rfl) (fun _ _ => by rw [hgrid])
          (fun _ => by rw [htr]) (fun _ _ => by rw [htr]) (fun _ => by rw [htr])
      | setReady =>
        by_cases hnext : j + 1 < iterCount q
        · have hph' : ph' = Function.update ph q (.iter (j + 1) .waitWait) :=
            ph'_eq_update inv' hother hdec hnext (by rw [hph]; simp [remaining, StepKind.ord]; omega)
          have hgrid : gridOf ph' = gridOf ph := by
            rw [hph']
            exact gridOf_update_same ph q (.iter (j + 1) .waitWait)
              (fun p hp32 hown => by rw [hph]; exact slotCursor_setReady_to_next q hnext hp32 hown)
          exact corrInv_step_same_words cinv inv' hother
            (by rw [hph', Function.update_self, hph]; simp [ctaWordCount]; omega)
            (fun _ _ => by rw [hgrid])
            (fun _ => by rw [htr]) (fun _ _ => by rw [htr]) (fun _ => by rw [htr])
        · have hlast : j + 1 = iterCount q := by omega
          have hph' : ph' = Function.update ph q .done :=
            ph'_eq_update inv' hother hdec trivial (by rw [hph]; simp [remaining, StepKind.ord]; omega)
          have hgrid : gridOf ph' = gridOf ph := by
            rw [hph']
            exact gridOf_update_same ph q .done
              (fun p hp32 hown => by rw [hph]; exact slotCursor_setReady_to_done q hlast hp32 hown)
          exact corrInv_step_same_words cinv inv' hother
            (by rw [hph', Function.update_self, hph]; simp [ctaWordCount]; omega)
            (fun _ _ => by rw [hgrid])
            (fun _ => by rw [htr]) (fun _ _ => by rw [htr]) (fun _ => by rw [htr])
  | @fire a e es k final vs hatPC _ hevents =>
    have hex : ∃ q : CTA, ctaAgent q = a := by
      by_contra hno
      have hnone := inv.outsideNone a (fun q hq => hno ⟨q, hq⟩)
      rw [hnone] at hatPC; cases hatPC
    obtain ⟨q, rfl⟩ := hex
    have hq0 : q0 = q := step_actor_eq inv inv' (fun b hne => Function.update_of_ne hne ..) hdec
    subst q0
    obtain ⟨hval, hpcq, _⟩ := inv.ctas q
    rw [hpcq] at hatPC
    cases hph : ph q with
    | done => rw [hph] at hatPC; cases hatPC
    | entry => rw [hph] at hatPC; cases hatPC
    | iter j kind =>
      have hj : j < iterCount q := by simpa [Phase.valid, hph] using hval
      rw [hph] at hatPC
      cases kind with
      | waitReady | arrReady | phaseReady | shmemReady | sysReady | setReady =>
        simp [expectedPC] at hatPC
      | arrWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have htr : (s.history ++ [Occurrence.issued (ctaAgent q) (arrEv q)]).filterMap Occurrence.event? =
                s.trace ++ [(ctaAgent q, (arrEv q).event)] := trace_append_issued s.history (ctaAgent q) (arrEv q)
            have hph' : ph' = Function.update ph q (.iter j .arrReady) :=
              ph'_eq_update inv' hother hdec hj (by rw [hph]; simp [remaining, StepKind.ord])
            have hgrid : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .arrReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            have hnw : AppendixProjection.wordEvent (ctaAgent q, (arrEv q).event) = Bool.false := by
              simp [AppendixProjection.wordEvent, arrEv, Event.bump?, isWord]
            exact corrInv_step_same_words cinv inv' hother
              (by rw [hph', Function.update_self, hph]; rfl) (fun _ _ => by rw [hgrid])
              (fun q' => by simp only [Machine.trace, htr]; exact ctaWordEvents_append_nonWord hnw q')
              (fun d p => by simp only [Machine.trace, htr]; exact slotWordEvents_append_nonWord hnw d p)
              (fun payload => by
                change ScopeCheckTutorial01.extract payload [] ((s.history ++ [Occurrence.issued (ctaAgent q) (arrEv q)]).filterMap Occurrence.event?) = _
                rw [htr, extract_append, List.nil_append]
                cases ScopeCheckTutorial01.extract payload [] s.trace <;>
                  simp [Bind.bind, Option.bind, Pure.pure, arrEv, ScopeCheckTutorial01.extract])
      | phaseWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have htr : (s.history ++ [Occurrence.issued (ctaAgent q) (phaseWaitEv q (j + 1))]).filterMap Occurrence.event? =
                s.trace ++ [(ctaAgent q, (phaseWaitEv q (j + 1)).event)] :=
              trace_append_issued s.history (ctaAgent q) (phaseWaitEv q (j + 1))
            have hph' : ph' = Function.update ph q (.iter j .phaseReady) :=
              ph'_eq_update inv' hother hdec hj (by rw [hph]; simp [remaining, StepKind.ord])
            have hgrid : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .phaseReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            have hnw : AppendixProjection.wordEvent (ctaAgent q, (phaseWaitEv q (j + 1)).event) = Bool.false := by
              simp [AppendixProjection.wordEvent, phaseWaitEv, isWord]
            have hcnt : Counter.value (fun _ => 0) s.trace (.phase (ctaOf q) 0) = j + 1 := by
              have hc := inv.phaseCounts q
              rw [hph] at hc
              simpa [arrivalsOf, StepKind.ord, hostLaunch, Launch.initialCount] using hc
            exact corrInv_step_same_words cinv inv' hother
              (by rw [hph', Function.update_self, hph]; rfl) (fun _ _ => by rw [hgrid])
              (fun q' => by simp only [Machine.trace, htr]; exact ctaWordEvents_append_nonWord hnw q')
              (fun d p => by simp only [Machine.trace, htr]; exact slotWordEvents_append_nonWord hnw d p)
              (fun payload => by
                change ScopeCheckTutorial01.extract payload [] ((s.history ++ [Occurrence.issued (ctaAgent q) (phaseWaitEv q (j + 1))]).filterMap Occurrence.event?) = _
                rw [htr, extract_append, List.nil_append]
                have henab : enabled .ge (j + 1) (j + 1) = Bool.true := by simp [enabled, Cmp.holds]
                have htail : ScopeCheckTutorial01.extract payload s.trace [(ctaAgent q, (phaseWaitEv q (j + 1)).event)] = some [] := by
                  rw [head_step]
                  have hobs : observe payload s.trace (ctaAgent q, (phaseWaitEv q (j + 1)).event) = some [] := by
                    dsimp only [observe, phaseWaitEv]
                    rw [hcnt, henab]; rfl
                  rw [hobs]; rfl
                rw [htail]
                cases ScopeCheckTutorial01.extract payload [] s.trace <;>
                  simp [Bind.bind, Option.bind, Pure.pure])
      | shmemWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have htr : (s.history ++ [Occurrence.issued (ctaAgent q) (shmemEv q)]).filterMap Occurrence.event? =
                s.trace ++ [(ctaAgent q, (shmemEv q).event)] :=
              trace_append_issued s.history (ctaAgent q) (shmemEv q)
            have hph' : ph' = Function.update ph q (.iter j .shmemReady) :=
              ph'_eq_update inv' hother hdec hj (by rw [hph]; simp [remaining, StepKind.ord])
            have hgrid : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .shmemReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            have hnw : AppendixProjection.wordEvent (ctaAgent q, (shmemEv q).event) = Bool.false := by
              simp [AppendixProjection.wordEvent, shmemEv, Event.bump?]
            exact corrInv_step_same_words cinv inv' hother
              (by rw [hph', Function.update_self, hph]; rfl) (fun _ _ => by rw [hgrid])
              (fun q' => by simp only [Machine.trace, htr]; exact ctaWordEvents_append_nonWord hnw q')
              (fun d p => by simp only [Machine.trace, htr]; exact slotWordEvents_append_nonWord hnw d p)
              (fun payload => by
                change ScopeCheckTutorial01.extract payload [] ((s.history ++ [Occurrence.issued (ctaAgent q) (shmemEv q)]).filterMap Occurrence.event?) = _
                rw [htr, extract_append, List.nil_append]
                cases ScopeCheckTutorial01.extract payload [] s.trace <;>
                  simp [Bind.bind, Option.bind, Pure.pure, shmemEv, ScopeCheckTutorial01.extract])
      | sysWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            have htr : (s.history ++ [Occurrence.issued (ctaAgent q) (sysEv q)]).filterMap Occurrence.event? =
                s.trace ++ [(ctaAgent q, (sysEv q).event)] :=
              trace_append_issued s.history (ctaAgent q) (sysEv q)
            have hph' : ph' = Function.update ph q (.iter j .sysReady) :=
              ph'_eq_update inv' hother hdec hj (by rw [hph]; simp [remaining, StepKind.ord])
            have hgrid : gridOf ph' = gridOf ph := by
              rw [hph']; exact gridOf_update_same ph q (.iter j .sysReady) (fun _ _ _ => by rw [hph]; simp [slotCursor])
            have hnw : AppendixProjection.wordEvent (ctaAgent q, (sysEv q).event) = Bool.false := by
              simp [AppendixProjection.wordEvent, sysEv, Event.bump?]
            exact corrInv_step_same_words cinv inv' hother
              (by rw [hph', Function.update_self, hph]; rfl) (fun _ _ => by rw [hgrid])
              (fun q' => by simp only [Machine.trace, htr]; exact ctaWordEvents_append_nonWord hnw q')
              (fun d p => by simp only [Machine.trace, htr]; exact slotWordEvents_append_nonWord hnw d p)
              (fun payload => by
                change ScopeCheckTutorial01.extract payload [] ((s.history ++ [Occurrence.issued (ctaAgent q) (sysEv q)]).filterMap Occurrence.event?) = _
                rw [htr, extract_append, List.nil_append]
                cases ScopeCheckTutorial01.extract payload [] s.trace <;>
                  simp [Bind.bind, Option.bind, Pure.pure, sysEv, ScopeCheckTutorial01.extract])
      | waitWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | wait _ _ _ _ _ old hread hholds =>
              let d0 := destRank q
              let pos0 : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
              let g := itemOf q j / slots
              let val := if isProd q then 2 * g else 2 * g + 1
              have hval_lt : val < Generations.terminalValue pos0.val := by
                have h := slot_gen_bound q hj
                cases hp : isProd q <;> simp [val, g, pos0, hp] at h ⊢ <;> omega
              have hph' : ph' = Function.update ph q (.iter j .waitReady) :=
                ph'_eq_update inv' hother hdec hj (by rw [hph]; simp [remaining, StepKind.ord])
              have htr : (s.history ++ [Occurrence.issued (ctaAgent q) (waitEv rd q j)]).filterMap Occurrence.event? =
                  s.trace ++ [(ctaAgent q, (waitEv rd q j).event)] :=
                trace_append_issued s.history (ctaAgent q) (waitEv rd q j)
              have hwEv : AppendixProjection.wordEvent (ctaAgent q, (waitEv rd q j).event) = Bool.true := by
                simp [AppendixProjection.wordEvent, waitEv, firstWait, isWord]
              obtain ⟨w, hrepRead, hord⟩ := stateInv_represented hinit inv d0 pos0
              have hw_eq : old = w := Option.some.inj (hread.symm.trans hrepRead)
              have hge : val ≤ w := hw_eq ▸ wait_enabled_le hholds
              have hslotInfo :
                  slotWordCount (gridOf ph (d0, pos0.val)) = 2 * val ∧
                  slotWordCount (gridOf ph' (d0, pos0.val)) = 2 * val + 1 ∧
                  (∀ (d : Fin 2) (p : Fin slots), (d, p) ≠ (d0, pos0) →
                    gridOf ph' (d, p.val) = gridOf ph (d, p.val)) ∧
                  (ctaAgent (if val % 2 = 0 then prodCTA d0 pos0 else consCTA d0 pos0)) = ctaAgent q := by
                by_cases hp : isProd q = Bool.true
                · have hgridEq := gridOf_update_atSlot_prod ph q hp j .waitWait .waitReady hph (by simp [slotCursor])
                  have hlt' : itemOf q j % slots < slots := pos0.isLt
                  have hpc (h : itemOf q j % slots < slots) : prodCTA d0 ⟨itemOf q j % slots, h⟩ = q := prodCTA_of_cta hp j
                  have hcur : (gridOf ph (d0, pos0.val)).producer = 3 * g := by
                    simp only [pos0, gridOf, hlt', dite_true, hpc, hph, slotCursor]
                    simp [slots, g]
                  have hval_eq : val = 2 * g := by simp [val, hp]
                  obtain ⟨hcons, hcnt0⟩ := ordered_wait_slotWordCount_prod hord hcur (by omega)
                  refine ⟨by rw [hcnt0, hval_eq]; omega, ?_, ?_, ?_⟩
                  · rw [hph', hgridEq]
                    change slotWordCount (Function.update (gridOf ph) (d0, pos0.val)
                      { gridOf ph (d0, pos0.val) with producer := (gridOf ph (d0, pos0.val)).producer + 1 } (d0, pos0.val)) = _
                    rw [Function.update_self]
                    dsimp only [slotWordCount]
                    rw [hcur, hcons, hval_eq]
                    unfold roleWordCount
                    split <;> (try split) <;> omega
                  · intro d p hne
                    have hne' : (d, p.val) ≠ (d0, itemOf q j % slots) := fun heq =>
                      hne (Prod.ext (Prod.mk.inj heq).1 (Fin.ext (Prod.mk.inj heq).2))
                    rw [hph', hgridEq]
                    exact Function.update_of_ne hne' ..
                  · have hev : val % 2 = 0 := by omega
                    rw [if_pos hev]
                    exact congrArg ctaAgent (prodCTA_of_cta hp j)
                · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
                  have hgridEq := gridOf_update_atSlot_cons ph q hhp j .waitWait .waitReady hph (by simp [slotCursor])
                  have hlt' : itemOf q j % slots < slots := pos0.isLt
                  have hcc (h : itemOf q j % slots < slots) : consCTA d0 ⟨itemOf q j % slots, h⟩ = q := consCTA_of_cta hhp j
                  have hcur : (gridOf ph (d0, pos0.val)).consumer = 3 * g := by
                    simp only [pos0, gridOf, hlt', dite_true, hcc, hph, slotCursor]
                    simp [slots, g]
                  have hval_eq : val = 2 * g + 1 := by simp [val, hhp]
                  obtain ⟨hprod, hcnt0⟩ := ordered_wait_slotWordCount_cons hord hcur (by omega)
                  refine ⟨by rw [hcnt0, hval_eq]; omega, ?_, ?_, ?_⟩
                  · rw [hph', hgridEq]
                    change slotWordCount (Function.update (gridOf ph) (d0, pos0.val)
                      { gridOf ph (d0, pos0.val) with consumer := (gridOf ph (d0, pos0.val)).consumer + 1 } (d0, pos0.val)) = _
                    rw [Function.update_self]
                    dsimp only [slotWordCount]
                    rw [hprod, hcur, hval_eq]
                    unfold roleWordCount
                    split <;> (try split) <;> omega
                  · intro d p hne
                    have hne' : (d, p.val) ≠ (d0, itemOf q j % slots) := fun heq =>
                      hne (Prod.ext (Prod.mk.inj heq).1 (Fin.ext (Prod.mk.inj heq).2))
                    rw [hph', hgridEq]
                    exact Function.update_of_ne hne' ..
                  · have hodd : ¬ (val % 2 = 0) := by omega
                    rw [if_neg hodd]
                    exact congrArg ctaAgent (consCTA_of_cta hhp j)
              obtain ⟨hcnt0, hcnt1, hgridOther, hactEq⟩ := hslotInfo
              refine ⟨inv', ?_, ?_, ?_⟩
              · intro q'
                change ctaWordEvents ((s.history ++ [Occurrence.issued (ctaAgent q) (waitEv rd q j)]).filterMap Occurrence.event?) q' = _
                rw [htr]
                simp only [ctaWordEvents, AppendixProjection.words, List.filter_append, hwEv,
                  List.filter_cons, List.filter_nil, ite_true]
                by_cases eq : q' = q
                · subst eq
                  simp only [decide_true, ite_true]
                  change ctaWordEvents s.trace q' ++ [(ctaAgent q', (waitEv rd q' j).event)] = _
                  rw [cinv.ctaWords q', hph', Function.update_self, hph]
                  simp only [ctaWordScript, ctaWordCount]
                  exact (flatMap_pair_take_odd (ctaIterWords rd q')
                    (fun k => (ctaAgent q', (waitEv rd q' k).event))
                    (fun k => (ctaAgent q', (setEv q' k).event))
                    (ctaIterWords_eq_ev rd q') hj).symm
                · have hneA : ctaAgent q ≠ ctaAgent q' := fun h => eq (ctaAgent_injective h).symm
                  simp only [decide_eq_false hneA, Bool.false_eq_true, ite_false, List.append_nil]
                  change ctaWordEvents s.trace q' = _
                  rw [cinv.ctaWords q', hph', Function.update_of_ne eq]
              · intro d p
                change slotWordEvents ((s.history ++ [Occurrence.issued (ctaAgent q) (waitEv rd q j)]).filterMap Occurrence.event?) d p = _
                rw [htr]
                simp only [slotWordEvents, AppendixProjection.words, List.filter_append, hwEv,
                  List.filter_cons, List.filter_nil, ite_true]
                by_cases hsame : (d, p) = (d0, pos0)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsame
                  have hat : atPhysSlot d0 pos0 (ctaAgent q, (waitEv rd q j).event) = Bool.true := by
                    simp [atPhysSlot, waitEv, firstWait, sig, d0, pos0]
                  simp only [hat, ite_true]
                  change slotWordEvents s.trace d0 pos0 ++ [(ctaAgent q, (waitEv rd q j).event)] = _
                  rw [cinv.slotWords d0 pos0]
                  unfold slotWordScript
                  rw [hcnt0, hcnt1]
                  have hpair := flatMap_pair_take_odd (slotTurnWords rd d0 pos0) _ _ (slotTurnWords_eq rd d0 pos0) hval_lt
                  simpa [hactEq, waitEv, d0, pos0, g, val] using hpair.symm
                · have hneSig : sig d0 pos0.val ≠ sig d p.val := fun heq => by
                    obtain ⟨hd, hp⟩ := sig_inj heq
                    exact hsame (Prod.ext hd.symm (Fin.ext hp.symm))
                  have hat : atPhysSlot d p (ctaAgent q, (waitEv rd q j).event) = Bool.false := by
                    change (sig d0 pos0.val == sig d p.val) = Bool.false
                    exact beq_false_of_ne hneSig
                  simp only [hat, Bool.false_eq_true, ite_false, List.append_nil]
                  change slotWordEvents s.trace d p = _
                  rw [cinv.slotWords d p, hgridOther d p hsame]
              · intro payload
                obtain ⟨pairs, hex, hsc, hlen, hsync⟩ := cinv.extractOk payload
                change ∃ pairs', ScopeCheckTutorial01.extract payload [] ((s.history ++ [Occurrence.issued (ctaAgent q) (waitEv rd q j)]).filterMap Occurrence.event?) = some pairs' ∧ _
                rw [htr, extract_append, List.nil_append, hex]
                simp only [Bind.bind, Option.bind]
                have hslotEq : slotWordEvents s.trace d0 pos0 = (slotFullWordScript rd d0 pos0).take (2 * val) := by
                  rw [cinv.slotWords d0 pos0, slotWordScript, hcnt0]
                have hcntSig : Counter.value (fun _ => 0) s.trace (.word (sig d0 pos0.val)) = val := by
                  rw [← slotWord_count s.trace d0 pos0, hslotEq]
                  exact counter_slotFull_take_even rd d0 pos0 (Nat.le_of_lt hval_lt)
                have henab : enabled (waitCmp rd) val val = Bool.true := by
                  cases rd <;> simp [enabled, waitCmp, Cmp.holds]
                have hobs : observe payload s.trace (ctaAgent q, (waitEv rd q j).event) =
                    some (relied payload s.trace (ctaAgent q) (waitEv rd q j).event (sig d0 pos0.val)) := by
                  dsimp only [observe, waitEv, firstWait]
                  change (if enabled (waitCmp rd) (Counter.value (fun _ => 0) s.trace (.word (sig d0 pos0.val))) val then _ else _) = _
                  rw [hcntSig, henab]; rfl
                cases hval0 : val with
                | zero =>
                  have hfindSig : s.trace.reverse.find?
                      (fun x => x.2.bump?.any (fun b => b.counter == .word (sig d0 pos0.val))) = none := by
                    rw [← slotWord_last_writer s.trace d0 pos0, hslotEq, hval0]
                    exact last_writer_slotFull_take_zero rd d0 pos0
                  have hrel : relied payload s.trace (ctaAgent q) (waitEv rd q j).event (sig d0 pos0.val) = [] := by
                    simp [relied, hfindSig]
                  have htail : ScopeCheckTutorial01.extract payload s.trace [(ctaAgent q, (waitEv rd q j).event)] = some [] := by
                    rw [head_step, hobs, hrel]; rfl
                  have htot' : totalHandoffs ph' = totalHandoffs ph := by
                    unfold totalHandoffs
                    apply Finset.sum_congr rfl; intro d _
                    apply Finset.sum_congr rfl; intro p _
                    by_cases hsame : (d, p) = (d0, pos0)
                    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsame; rw [hcnt0, hcnt1, hval0]
                    · rw [hgridOther d p hsame]
                  refine ⟨pairs, ?_, hsc, by rw [htot', hlen], hsync⟩
                  rw [htail]; simp [Pure.pure]
                | succ k =>
                  have hfindSig : s.trace.reverse.find?
                      (fun x => x.2.bump?.any (fun b => b.counter == .word (sig d0 pos0.val))) =
                      some (ctaAgent (if k % 2 = 0 then prodCTA d0 pos0 else consCTA d0 pos0),
                        Event.bump ⟨.word (sig d0 pos0.val), .set, k + 1, .atomic .sys .release⟩) := by
                    rw [← slotWord_last_writer s.trace d0 pos0, hslotEq, hval0]
                    exact last_writer_slotFull_take_succ rd d0 pos0 (by omega)
                  let wEv : Agent × Event :=
                    (ctaAgent (if k % 2 = 0 then prodCTA d0 pos0 else consCTA d0 pos0),
                      Event.bump ⟨.word (sig d0 pos0.val), .set, k + 1, .atomic .sys .release⟩)
                  let rEv : Agent × Event := (ctaAgent q, (waitEv rd q j).event)
                  have hrel : relied payload s.trace (ctaAgent q) (waitEv rd q j).event (sig d0 pos0.val) =
                      [⟨payload, wEv, rEv⟩] := by
                    simp [relied, hfindSig, wEv, rEv]
                  have htail : ScopeCheckTutorial01.extract payload s.trace [(ctaAgent q, (waitEv rd q j).event)] =
                      some [⟨payload, wEv, rEv⟩] := by
                    rw [head_step, hobs, hrel]; rfl
                  have hsc1 : scopeConsistent .global [⟨payload, wEv, rEv⟩] = Bool.true := by
                    simpa [wEv, rEv, waitEv, d0, pos0, g, val, hval0] using
                      scopeConsistent_sys_pair payload d0 pos0 rd wEv.1 (ctaAgent q) (k + 1)
                  have hneRank : wEv.1.rankOf ≠ rEv.1.rankOf := by
                    have hne := slotTurnActor_ne_rank d0 pos0 k
                    rw [← hval0] at hne
                    simpa [wEv, rEv, hactEq] using hne
                  have htot' : totalHandoffs ph' = totalHandoffs ph + 1 :=
                    totalHandoffs_inc_one d0 pos0
                      (fun d p hne => by rw [hgridOther d p hne])
                      (by rw [hcnt0, hcnt1, hval0]; omega)
                  refine ⟨pairs ++ [⟨payload, wEv, rEv⟩], ?_, ?_, by simp [hlen, htot'], ?_⟩
                  · rw [htail]; simp [Pure.pure]
                  · rw [scopeConsistent_append, hsc, hsc1]; rfl
                  · intro x hx
                    rcases List.mem_append.mp hx with hx | hx
                    · exact hsync x hx
                    · obtain rfl := List.mem_singleton.mp hx
                      exact ⟨scopeConsistent_sound .global [⟨payload, wEv, rEv⟩] hsc1 _ (List.mem_singleton_self _),
                        hneRank⟩
      | setWait =>
        simp only [expectedPC] at hatPC
        obtain ⟨rfl, rfl, rfl⟩ := Dist.Cursor.waiting.inj (Option.some.inj hatPC.symm)
        cases hevents with
        | cons _ _ _ hfire hrest =>
          cases hrest with
          | nil =>
            cases hfire with
            | bump _ _ old hread =>
              let d0 := destRank q
              let pos0 : Fin slots := ⟨itemOf q j % slots, Nat.mod_lt _ (by decide)⟩
              let g := itemOf q j / slots
              let val := if isProd q then 2 * g else 2 * g + 1
              have hval_lt : val < Generations.terminalValue pos0.val := by
                have h := slot_gen_bound q hj
                cases hp : isProd q <;> simp [val, g, pos0, hp] at h ⊢ <;> omega
              have hph' : ph' = Function.update ph q (.iter j .setReady) :=
                ph'_eq_update inv' hother hdec hj (by rw [hph]; simp [remaining, StepKind.ord])
              have htr : (s.history ++ [Occurrence.issued (ctaAgent q) (setEv q j)]).filterMap Occurrence.event? =
                  s.trace ++ [(ctaAgent q, (setEv q j).event)] :=
                trace_append_issued s.history (ctaAgent q) (setEv q j)
              have hwEv : AppendixProjection.wordEvent (ctaAgent q, (setEv q j).event) = Bool.true := by
                simp [AppendixProjection.wordEvent, setEv, Event.bump?, isWord]
              obtain ⟨w, _, hord⟩ := stateInv_represented hinit inv d0 pos0
              have hslotInfo :
                  slotWordCount (gridOf ph (d0, pos0.val)) = 2 * val + 1 ∧
                  slotWordCount (gridOf ph' (d0, pos0.val)) = 2 * val + 2 ∧
                  (∀ (d : Fin 2) (p : Fin slots), (d, p) ≠ (d0, pos0) →
                    gridOf ph' (d, p.val) = gridOf ph (d, p.val)) ∧
                  (ctaAgent (if val % 2 = 0 then prodCTA d0 pos0 else consCTA d0 pos0)) = ctaAgent q := by
                by_cases hp : isProd q = Bool.true
                · have hgridEq := gridOf_update_atSlot_prod ph q hp j .setWait .setReady hph (by simp [slotCursor]; omega)
                  have hlt' : itemOf q j % slots < slots := pos0.isLt
                  have hpc (h : itemOf q j % slots < slots) : prodCTA d0 ⟨itemOf q j % slots, h⟩ = q := prodCTA_of_cta hp j
                  have hcur : (gridOf ph (d0, pos0.val)).producer = 3 * g + 2 := by
                    simp only [pos0, gridOf, hlt', dite_true, hpc, hph, slotCursor]
                    simp [slots, g]
                  have hval_eq : val = 2 * g := by simp [val, hp]
                  obtain ⟨hcons, hcnt0⟩ := ordered_set_slotWordCount_prod hord hcur
                  refine ⟨by rw [hcnt0, hval_eq]; omega, ?_, ?_, ?_⟩
                  · rw [hph', hgridEq]
                    change slotWordCount (Function.update (gridOf ph) (d0, pos0.val)
                      { gridOf ph (d0, pos0.val) with producer := (gridOf ph (d0, pos0.val)).producer + 1 } (d0, pos0.val)) = _
                    rw [Function.update_self]
                    dsimp only [slotWordCount]
                    rw [hcur, hcons, hval_eq]
                    unfold roleWordCount
                    split <;> (try split) <;> omega
                  · intro d p hne
                    have hne' : (d, p.val) ≠ (d0, itemOf q j % slots) := fun heq =>
                      hne (Prod.ext (Prod.mk.inj heq).1 (Fin.ext (Prod.mk.inj heq).2))
                    rw [hph', hgridEq]
                    exact Function.update_of_ne hne' ..
                  · have hev : val % 2 = 0 := by omega
                    rw [if_pos hev]
                    exact congrArg ctaAgent (prodCTA_of_cta hp j)
                · have hhp : isProd q = Bool.false := by cases h : isProd q <;> simp_all
                  have hgridEq := gridOf_update_atSlot_cons ph q hhp j .setWait .setReady hph (by simp [slotCursor]; omega)
                  have hlt' : itemOf q j % slots < slots := pos0.isLt
                  have hcc (h : itemOf q j % slots < slots) : consCTA d0 ⟨itemOf q j % slots, h⟩ = q := consCTA_of_cta hhp j
                  have hcur : (gridOf ph (d0, pos0.val)).consumer = 3 * g + 2 := by
                    simp only [pos0, gridOf, hlt', dite_true, hcc, hph, slotCursor]
                    simp [slots, g]
                  have hval_eq : val = 2 * g + 1 := by simp [val, hhp]
                  obtain ⟨hprod, hcnt0⟩ := ordered_set_slotWordCount_cons hord hcur
                  refine ⟨by rw [hcnt0, hval_eq]; omega, ?_, ?_, ?_⟩
                  · rw [hph', hgridEq]
                    change slotWordCount (Function.update (gridOf ph) (d0, pos0.val)
                      { gridOf ph (d0, pos0.val) with consumer := (gridOf ph (d0, pos0.val)).consumer + 1 } (d0, pos0.val)) = _
                    rw [Function.update_self]
                    dsimp only [slotWordCount]
                    rw [hprod, hcur, hval_eq]
                    unfold roleWordCount
                    split <;> (try split) <;> omega
                  · intro d p hne
                    have hne' : (d, p.val) ≠ (d0, itemOf q j % slots) := fun heq =>
                      hne (Prod.ext (Prod.mk.inj heq).1 (Fin.ext (Prod.mk.inj heq).2))
                    rw [hph', hgridEq]
                    exact Function.update_of_ne hne' ..
                  · have hodd : ¬ (val % 2 = 0) := by omega
                    rw [if_neg hodd]
                    exact congrArg ctaAgent (consCTA_of_cta hhp j)
              obtain ⟨hcnt0, hcnt1, hgridOther, hactEq⟩ := hslotInfo
              refine ⟨inv', ?_, ?_, ?_⟩
              · intro q'
                change ctaWordEvents ((s.history ++ [Occurrence.issued (ctaAgent q) (setEv q j)]).filterMap Occurrence.event?) q' = _
                rw [htr]
                simp only [ctaWordEvents, AppendixProjection.words, List.filter_append, hwEv,
                  List.filter_cons, List.filter_nil, ite_true]
                by_cases eq : q' = q
                · subst eq
                  simp only [decide_true, ite_true]
                  change ctaWordEvents s.trace q' ++ [(ctaAgent q', (setEv q' j).event)] = _
                  rw [cinv.ctaWords q', hph', Function.update_self, hph]
                  simp only [ctaWordScript, ctaWordCount]
                  exact (flatMap_pair_take_even_succ (ctaIterWords rd q')
                    (fun k => (ctaAgent q', (waitEv rd q' k).event))
                    (fun k => (ctaAgent q', (setEv q' k).event))
                    (ctaIterWords_eq_ev rd q') hj).symm
                · have hneA : ctaAgent q ≠ ctaAgent q' := fun h => eq (ctaAgent_injective h).symm
                  simp only [decide_eq_false hneA, Bool.false_eq_true, ite_false, List.append_nil]
                  change ctaWordEvents s.trace q' = _
                  rw [cinv.ctaWords q', hph', Function.update_of_ne eq]
              · intro d p
                change slotWordEvents ((s.history ++ [Occurrence.issued (ctaAgent q) (setEv q j)]).filterMap Occurrence.event?) d p = _
                rw [htr]
                simp only [slotWordEvents, AppendixProjection.words, List.filter_append, hwEv,
                  List.filter_cons, List.filter_nil, ite_true]
                by_cases hsame : (d, p) = (d0, pos0)
                · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsame
                  have hat : atPhysSlot d0 pos0 (ctaAgent q, (setEv q j).event) = Bool.true := by
                    simp [atPhysSlot, setEv, Event.bump?, d0, pos0]
                  simp only [hat, ite_true]
                  change slotWordEvents s.trace d0 pos0 ++ [(ctaAgent q, (setEv q j).event)] = _
                  rw [cinv.slotWords d0 pos0]
                  unfold slotWordScript
                  rw [hcnt0, hcnt1]
                  have hpair := flatMap_pair_take_even_succ (slotTurnWords rd d0 pos0) _ _ (slotTurnWords_eq rd d0 pos0) hval_lt
                  have hvalSucc : (if isProd q then 2 * g + 1 else 2 * g + 2) = val + 1 := by
                    cases hp : isProd q <;> simp [val, hp]
                  simpa [hactEq, setEv, d0, pos0, g, hvalSucc] using hpair.symm
                · have hneSig : sig d0 pos0.val ≠ sig d p.val := fun heq => by
                    obtain ⟨hd, hp⟩ := sig_inj heq
                    exact hsame (Prod.ext hd.symm (Fin.ext hp.symm))
                  have hat : atPhysSlot d p (ctaAgent q, (setEv q j).event) = Bool.false := by
                    simp [atPhysSlot, setEv, Event.bump?, d0, pos0, hneSig]
                  simp only [hat, Bool.false_eq_true, ite_false, List.append_nil]
                  change slotWordEvents s.trace d p = _
                  rw [cinv.slotWords d p, hgridOther d p hsame]
              · intro payload
                obtain ⟨pairs, hex, hsc, hlen, hsync⟩ := cinv.extractOk payload
                have htot' : totalHandoffs ph' = totalHandoffs ph := by
                  unfold totalHandoffs
                  apply Finset.sum_congr rfl; intro d _
                  apply Finset.sum_congr rfl; intro p _
                  by_cases hsame : (d, p) = (d0, pos0)
                  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj hsame; rw [hcnt0, hcnt1]; omega
                  · rw [hgridOther d p hsame]
                refine ⟨pairs, ?_, hsc, by rw [htot', hlen], hsync⟩
                change ScopeCheckTutorial01.extract payload [] ((s.history ++ [Occurrence.issued (ctaAgent q) (setEv q j)]).filterMap Occurrence.event?) = some pairs
                rw [htr, extract_append, List.nil_append, hex]
                simp [Bind.bind, Option.bind, Pure.pure, setEv, ScopeCheckTutorial01.extract]

private theorem corrInv_run (rd : DL.WaitReading) {initial : DistState} (hinit : HostInit initial)
    {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial initial) cs f) :
    ∃ ph, CorrInv rd initial f ph := by
  suffices aux : ∀ {s : Config Cursor} {cs : Schedule} {f : Config Cursor} {ph : CTA → Phase},
      CorrInv rd initial s ph → Run (hostLaunch rd physicalWriter) s cs f → ∃ ph', CorrInv rd initial f ph' from
    aux (corrInv_init rd hinit) run
  intro s cs f ph cinv r
  induction r generalizing ph with
  | nil => exact ⟨ph, cinv⟩
  | cons st _ ih =>
    obtain ⟨ph', cinv'⟩ := corrInv_step hinit cinv st
    exact ih cinv'

private theorem all_done_of_complete {rd initial f ph} (inv : StateInv rd initial f ph)
    (hcomp : Complete f) (q : CTA) : ph q = .done := by
  have hnone := hcomp.1 (ctaAgent q)
  rw [(inv.ctas q).2.1] at hnone
  cases h : ph q with
  | done => rfl
  | entry => rw [h] at hnone; cases hnone
  | iter j k => rw [h] at hnone; cases k <;> simp [expectedPC] at hnone

private theorem slotWordCount_le_bound {rd initial f ph}
    (inv : StateInv rd initial f ph) (d : Fin 2) (p : Fin slots) :
    slotWordCount (gridOf ph (d, p.val)) ≤ 2 * Generations.terminalValue p.val := by
  rcases p with ⟨pv, hpv⟩
  have hprod_le : (gridOf ph (d, pv)).producer ≤ 3 * (if pv < 9 then 64 else 63) := by
    simp only [gridOf, hpv, dite_true]
    have hval := (inv.ctas (prodCTA d ⟨pv, hpv⟩)).1
    cases hph : ph (prodCTA d ⟨pv, hpv⟩) with
    | entry => simp [slotCursor]
    | done => simp [slotCursor]
    | iter j k =>
      have hj : j < iterCount (prodCTA d ⟨pv, hpv⟩) := by simpa [Phase.valid, hph] using hval
      have hi : itemOf (prodCTA d ⟨pv, hpv⟩) j < inputItems := itemOf_bound hj
      unfold inputItems at hi
      have hp : pv < 32 := hpv
      simp only [slotCursor]
      by_cases hp9 : pv < 9 <;> simp only [hp9, ite_true, ite_false]
      · split
        · cases k <;> dsimp <;> omega
        · split <;> dsimp <;> omega
      · split
        · cases k <;> dsimp <;> omega
        · split <;> dsimp <;> omega
  have hcons_le : (gridOf ph (d, pv)).consumer ≤ 3 * (if pv < 9 then 64 else 63) := by
    simp only [gridOf, hpv, dite_true]
    have hval := (inv.ctas (consCTA d ⟨pv, hpv⟩)).1
    cases hph : ph (consCTA d ⟨pv, hpv⟩) with
    | entry => simp [slotCursor]
    | done => simp [slotCursor]
    | iter j k =>
      have hj : j < iterCount (consCTA d ⟨pv, hpv⟩) := by simpa [Phase.valid, hph] using hval
      have hi : itemOf (consCTA d ⟨pv, hpv⟩) j < inputItems := itemOf_bound hj
      unfold inputItems at hi
      have hp : pv < 32 := hpv
      simp only [slotCursor]
      by_cases hp9 : pv < 9 <;> simp only [hp9, ite_true, ite_false]
      · split
        · cases k <;> dsimp <;> omega
        · split <;> dsimp <;> omega
      · split
        · cases k <;> dsimp <;> omega
        · split <;> dsimp <;> omega
  have hp1 := roleWordCount_le hprod_le
  have hc1 := roleWordCount_le hcons_le
  unfold slotWordCount Generations.terminalValue inputItems slots
  have hmod : 2025 % 32 = 9 := by decide
  rw [hmod]
  by_cases hp : pv < 9 <;> simp only [hp, ite_true, ite_false] at hp1 hc1 ⊢ <;> omega

/-- Per-entry (per-CTA and per-slot) Appendix A correspondence for every finite S4 `Run` of
`hostLaunch rd physicalWriter` from any `HostInit initial`:
- per-CTA word events equal `ctaWordScript rd q (ph q)`;
- per-slot word events equal `slotWordScript rd d p (gridOf ph (d, p.val))`;
- per-slot scope projection via `AppendixProjection.scopes_of_projection` matches the placed slot
  script;
- whole-run extraction (`extract` and `AppendixProjection.extract_words`) succeeds and every
  release/acquire pair carries a cross-rank `sys`-scope `SyncEdge .global`.
This is a per-entry (per-CTA and per-slot) correspondence, NOT a correspondence of the global
interleaved sequence across CTAs or slots. -/
theorem hostLaunch_prefix_appendix_correspondence (rd : DL.WaitReading) {initial : DistState}
    (hinit : HostInit initial) {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial initial) cs f) :
    ∃ ph : CTA → Phase,
      (∀ q : CTA, ctaWordEvents f.trace q = ctaWordScript rd q (ph q)) ∧
      (∀ (d : Fin 2) (p : Fin slots),
        slotWordEvents f.trace d p = slotWordScript rd d p (gridOf ph (d, p.val)) ∧
        results (slotWordEvents f.trace d p) = results (slotWordScript rd d p (gridOf ph (d, p.val))) ∧
        (ScopeCheckTutorial01.extract Tutorial01.queue [] (slotWordEvents f.trace d p)).map
          (scopeConsistent .global) = some Bool.true) ∧
      (∀ q : CTA,
        Counter.value (hostLaunch rd physicalWriter).initialCount f.trace (.phase (ctaOf q) 0) =
          arrivalsOf q (ph q)) ∧
      (∀ payload : Addr, ∃ pairs : List ScopeReliance,
        ScopeCheckTutorial01.extract payload [] f.trace = some pairs ∧
        ScopeCheckTutorial01.extract payload [] (AppendixProjection.words f.trace) = some pairs ∧
        scopeConsistent .global pairs = Bool.true ∧
        pairs.length = totalHandoffs ph ∧
        ∀ r ∈ pairs, SyncEdge .global r.cell r.writer r.reader ∧ r.writer.1.rankOf ≠ r.reader.1.rankOf) := by
  obtain ⟨ph, cinv⟩ := corrInv_run rd hinit run
  refine ⟨ph, cinv.ctaWords, ?_, cinv.state.phaseCounts, ?_⟩
  · intro d p
    have hslot := cinv.slotWords d p
    have hle := slotWordCount_le_bound cinv.state d p
    obtain ⟨spairs, hsex, hssc, _, _⟩ :=
      extract_slotFullWordScript_take rd d p (slotWordCount (gridOf ph (d, p.val))) hle Tutorial01.queue
    have hwordsSame : AppendixProjection.words (slotWordEvents f.trace d p) =
        AppendixProjection.words (slotWordScript rd d p (gridOf ph (d, p.val))) := by
      rw [hslot]
    have hsu : (ScopeCheckTutorial01.extract Tutorial01.queue []
        (slotWordScript rd d p (gridOf ph (d, p.val)))).isSome := by
      rw [slotWordScript, hsex]; rfl
    have hst : (ScopeCheckTutorial01.extract Tutorial01.queue [] (slotWordEvents f.trace d p)).isSome := by
      rw [hslot]; exact hsu
    obtain ⟨hres, hmap⟩ := AppendixProjection.scopes_of_projection hst hsu hwordsSame
    exact ⟨hslot, hres, hmap.trans (by rw [slotWordScript, hsex]; simp [hssc])⟩
  · intro payload
    obtain ⟨pairs, hex, hsc, hlen, hsync⟩ := cinv.extractOk payload
    exact ⟨pairs, hex, AppendixProjection.extract_words payload [] f.trace pairs hex, hsc, hlen, hsync⟩

/-- Per-entry (per-CTA and per-slot) Appendix A correspondence for every `Complete` S4 `Run` of
`hostLaunch rd physicalWriter` from any `HostInit initial`:
- every CTA `q` emits its complete placed script `ctaFullWordScript rd q` (length `2 * iterCount q`);
- every physical signal slot `(d, p)` emits its complete alternating script
  `slotFullWordScript rd d p` (128 turns / 256 word events on slots 0–8; 126 turns / 252 word
  events on slots 9–31);
- per-slot extraction yields `Generations.terminalValue p.val - 1` (127 / 125) cross-rank
  `sys`-scope reliances;
- full-trace and word-projected extraction yields all `8,036` cross-rank `sys`-scope
  release/acquire handoffs across the entire run, all passing `scopeConsistent .global` and
  `SyncEdge .global`;
- CTA phase arrival counts map under `slotHandCount` to `Generations.terminalValue p.val / 2`
  (64 / 63 generations).
This is a per-entry (per-CTA and per-slot) correspondence, NOT a correspondence of the global
interleaved sequence across CTAs or slots. -/
theorem hostLaunch_complete_appendix_correspondence (rd : DL.WaitReading) {initial : DistState}
    (hinit : HostInit initial) {cs : Schedule} {f : Config Cursor}
    (run : Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial initial) cs f)
    (hcomp : Complete f) :
    (∀ q : CTA, ctaWordEvents f.trace q = ctaFullWordScript rd q) ∧
    (∀ (d : Fin 2) (p : Fin slots),
      slotWordEvents f.trace d p = slotFullWordScript rd d p ∧
      (slotWordEvents f.trace d p).length = 2 * Generations.terminalValue p.val ∧
      (∀ payload : Addr, ∃ slotPairs : List ScopeReliance,
        ScopeCheckTutorial01.extract payload [] (slotWordEvents f.trace d p) = some slotPairs ∧
        scopeConsistent .global slotPairs = Bool.true ∧
        slotPairs.length = Generations.terminalValue p.val - 1 ∧
        ∀ r ∈ slotPairs, SyncEdge .global r.cell r.writer r.reader ∧ r.writer.1.rankOf ≠ r.reader.1.rankOf)) ∧
    (∀ (d : Fin 2) (p : Fin slots),
      slotHandCount Bool.true p
        (Counter.value (hostLaunch rd physicalWriter).initialCount f.trace (.phase (ctaOf (prodCTA d p)) 0)) =
        Generations.terminalValue p.val / 2 ∧
      slotHandCount Bool.false p
        (Counter.value (hostLaunch rd physicalWriter).initialCount f.trace (.phase (ctaOf (consCTA d p)) 0)) =
        Generations.terminalValue p.val / 2) ∧
    (∀ payload : Addr, ∃ pairs : List ScopeReliance,
      ScopeCheckTutorial01.extract payload [] f.trace = some pairs ∧
      ScopeCheckTutorial01.extract payload [] (AppendixProjection.words f.trace) = some pairs ∧
      scopeConsistent .global pairs = Bool.true ∧
      pairs.length = 8036 ∧
      ∀ r ∈ pairs, SyncEdge .global r.cell r.writer r.reader ∧ r.writer.1.rankOf ≠ r.reader.1.rankOf) := by
  obtain ⟨ph, cinv⟩ := corrInv_run rd hinit run
  have hallDone : ∀ q : CTA, ph q = .done := all_done_of_complete cinv.state hcomp
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro q
    have hc := cinv.ctaWords q
    rw [hallDone q, ctaWordScript, ctaWordCount, ← ctaFullWordScript_length rd q, List.take_length] at hc
    exact hc
  · intro d p
    have hslot := cinv.slotWords d p
    have hcnt : slotWordCount (gridOf ph (d, p.val)) = 2 * Generations.terminalValue p.val := by
      rw [gridOf_done ph hallDone d p]
      unfold slotWordCount roleWordCount Generations.terminalValue inputItems slots
      have hmod : 2025 % 32 = 9 := by decide
      rw [hmod]
      by_cases hp : p.val < 9 <;> simp [hp]
    have hfull : slotWordEvents f.trace d p = slotFullWordScript rd d p := by
      rw [hslot, slotWordScript, hcnt, ← slotFullWordScript_length rd d p, List.take_length]
    refine ⟨hfull, by rw [hfull, slotFullWordScript_length], fun payload => ?_⟩
    obtain ⟨spairs, hsex, hssc, hslen, hssync⟩ :=
      extract_slotFullWordScript_take rd d p (2 * Generations.terminalValue p.val) (le_refl _) payload
    rw [← slotFullWordScript_length rd d p, List.take_length] at hsex
    exact ⟨spairs, by rw [hfull]; exact hsex, hssc, by omega, hssync⟩
  · intro d p
    have hp := cinv.state.phaseCounts (prodCTA d p)
    have hc := cinv.state.phaseCounts (consCTA d p)
    rw [hallDone (prodCTA d p), arrivalsOf] at hp
    rw [hallDone (consCTA d p), arrivalsOf] at hc
    rw [hp, hc]
    exact slotHandCount_complete d p
  · intro payload
    obtain ⟨pairs, hex, hsc, hlen, hsync⟩ := cinv.extractOk payload
    rw [totalHandoffs_done ph hallDone] at hlen
    exact ⟨pairs, hex, AppendixProjection.extract_words payload [] f.trace pairs hex, hsc, hlen, hsync⟩

/-! ## Section 5: Lift per-entry correspondence to `hostLocalLaunch rd physicalWriter` -/

/-- Per-entry (per-CTA and per-slot) Appendix A correspondence lifted to
`hostLocalLaunch rd physicalWriter` for every finite S4 `Run` via `WholeJudgment.hostLocal_sim_forward`.
This is a per-entry (per-CTA and per-slot) correspondence, NOT a correspondence of the global
interleaved sequence across CTAs or slots. -/
theorem hostLocal_prefix_appendix_correspondence (rd : DL.WaitReading) {initial : DistState}
    (hinit : HostInit initial) {cs : Schedule} {fL : Config (T01LocalState rd)}
    (runL : Run (hostLocalLaunch rd physicalWriter) ((hostLocalLaunch rd physicalWriter).initial initial) cs fL) :
    ∃ ph : CTA → Phase,
      (∀ q : CTA, ctaWordEvents fL.trace q = ctaWordScript rd q (ph q)) ∧
      (∀ (d : Fin 2) (p : Fin slots),
        slotWordEvents fL.trace d p = slotWordScript rd d p (gridOf ph (d, p.val)) ∧
        results (slotWordEvents fL.trace d p) = results (slotWordScript rd d p (gridOf ph (d, p.val))) ∧
        (ScopeCheckTutorial01.extract Tutorial01.queue [] (slotWordEvents fL.trace d p)).map
          (scopeConsistent .global) = some Bool.true) ∧
      (∀ q : CTA,
        Counter.value (hostLocalLaunch rd physicalWriter).initialCount fL.trace (.phase (ctaOf q) 0) =
          arrivalsOf q (ph q)) ∧
      (∀ payload : Addr, ∃ pairs : List ScopeReliance,
        ScopeCheckTutorial01.extract payload [] fL.trace = some pairs ∧
        ScopeCheckTutorial01.extract payload [] (AppendixProjection.words fL.trace) = some pairs ∧
        scopeConsistent .global pairs = Bool.true ∧
        pairs.length = totalHandoffs ph ∧
        ∀ r ∈ pairs, SyncEdge .global r.cell r.writer r.reader ∧ r.writer.1.rankOf ≠ r.reader.1.rankOf) := by
  obtain ⟨fR, runR, hsim⟩ := hostLocal_sim_forward rd hinit runL
  have htr : fL.trace = fR.trace := congrArg Machine.trace hsim.machine
  rw [htr]
  exact hostLaunch_prefix_appendix_correspondence rd hinit runR

/-- Per-entry (per-CTA and per-slot) Appendix A correspondence lifted to
`hostLocalLaunch rd physicalWriter` for every `Complete` S4 `Run` via
`WholeJudgment.hostLocal_sim_forward`.
This is a per-entry (per-CTA and per-slot) correspondence, NOT a correspondence of the global
interleaved sequence across CTAs or slots. -/
theorem hostLocal_complete_appendix_correspondence (rd : DL.WaitReading) {initial : DistState}
    (hinit : HostInit initial) {cs : Schedule} {fL : Config (T01LocalState rd)}
    (runL : Run (hostLocalLaunch rd physicalWriter) ((hostLocalLaunch rd physicalWriter).initial initial) cs fL)
    (hcomp : Complete fL) :
    (∀ q : CTA, ctaWordEvents fL.trace q = ctaFullWordScript rd q) ∧
    (∀ (d : Fin 2) (p : Fin slots),
      slotWordEvents fL.trace d p = slotFullWordScript rd d p ∧
      (slotWordEvents fL.trace d p).length = 2 * Generations.terminalValue p.val ∧
      (∀ payload : Addr, ∃ slotPairs : List ScopeReliance,
        ScopeCheckTutorial01.extract payload [] (slotWordEvents fL.trace d p) = some slotPairs ∧
        scopeConsistent .global slotPairs = Bool.true ∧
        slotPairs.length = Generations.terminalValue p.val - 1 ∧
        ∀ r ∈ slotPairs, SyncEdge .global r.cell r.writer r.reader ∧ r.writer.1.rankOf ≠ r.reader.1.rankOf)) ∧
    (∀ (d : Fin 2) (p : Fin slots),
      slotHandCount Bool.true p
        (Counter.value (hostLocalLaunch rd physicalWriter).initialCount fL.trace (.phase (ctaOf (prodCTA d p)) 0)) =
        Generations.terminalValue p.val / 2 ∧
      slotHandCount Bool.false p
        (Counter.value (hostLocalLaunch rd physicalWriter).initialCount fL.trace (.phase (ctaOf (consCTA d p)) 0)) =
        Generations.terminalValue p.val / 2) ∧
    (∀ payload : Addr, ∃ pairs : List ScopeReliance,
      ScopeCheckTutorial01.extract payload [] fL.trace = some pairs ∧
      ScopeCheckTutorial01.extract payload [] (AppendixProjection.words fL.trace) = some pairs ∧
      scopeConsistent .global pairs = Bool.true ∧
      pairs.length = 8036 ∧
      ∀ r ∈ pairs, SyncEdge .global r.cell r.writer r.reader ∧ r.writer.1.rankOf ≠ r.reader.1.rankOf) := by
  obtain ⟨fR, runR, hsim⟩ := hostLocal_sim_forward rd hinit runL
  have htr : fL.trace = fR.trace := congrArg Machine.trace hsim.machine
  have hcompR : Complete fR := (simConfig_complete hsim).mp hcomp
  rw [htr]
  exact hostLaunch_complete_appendix_correspondence rd hinit runR hcompR

#axiomsClean slot_geometry
#axiomsClean slot_phase_firing
#axiomsClean slotHandCount_complete
#axiomsClean placeAppendixTurn_eq
#axiomsClean slot0_prefix_eq_appendix_words
#axiomsClean slot0_compat_source_words
#axiomsClean slot0_compat_related_replay
#axiomsClean cta_slot0_compat_source_words
#axiomsClean extract_slotFullWordScript_take
#axiomsClean hostLaunch_prefix_appendix_correspondence
#axiomsClean hostLaunch_complete_appendix_correspondence
#axiomsClean hostLocal_prefix_appendix_correspondence
#axiomsClean hostLocal_complete_appendix_correspondence

#print_trust_assumptions slot0_compat_source_words
#print_trust_assumptions hostLaunch_prefix_appendix_correspondence
#print_trust_assumptions hostLaunch_complete_appendix_correspondence
#print_trust_assumptions hostLocal_prefix_appendix_correspondence
#print_trust_assumptions hostLocal_complete_appendix_correspondence

end VeriTile.Bench.T01.Fixed.WholeAppendixCorrespondence
