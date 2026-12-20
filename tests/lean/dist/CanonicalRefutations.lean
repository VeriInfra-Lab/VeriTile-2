import VeriTile.Dist.Meta.PrintTrustAssumptions
import tests.lean.dist.AtomicSetRuns
import tests.lean.dist.FetchAddObservation
import tests.lean.dist.JudgmentVariants

/-! #53. Two counter programs separate ordinary race freedom, deterministic
race freedom, and normalization by the staged independent adjacent swaps.
The first program consumes the old values returned by both fetch-adds.
The second has two system-scope relaxed SETs with distinct values. -/

namespace VeriTile.Tests.FetchAddObservation
open VeriTile.Dist

private def vote : Choice → Bool
  | .agent a => decide (a = first)
  | _ => false

/-- In the first three choices, did the first CTA get at least two turns? -/
private def score (cs : Schedule) : Prop :=
  ((cs.take 3).filter vote).length ≥ 2

/-- If the opening two choices differ, each CTA has run its opening segment.
Every possible next reservation then includes the shared counter. -/
private theorem waiting_after {x y : Choice} {f : Config PC}
    (run : Run (launch putCellWrites) ((launch putCellWrites).initial zeroState) [x,y] f)
    (diff : vote x ≠ vote y) :
    ∀ c r, Reserves (launch putCellWrites) f c r → Counter.word counter ∈ r.counters := by
  cases run with
  | cons one rest =>
    cases rest with
    | cons two done' =>
      cases done'
      cases one with
      | fire bad => simp [Launch.initial, launch] at bad
      | deliver bad => simp [Launch.initial] at bad
      | @segment a pc seg mem h code =>
        have live : a = first ∨ a = second := by
          by_contra hn
          simp [Launch.initial,launch,hn] at h
        simp [Launch.initial, launch,live] at h
        subst pc
        cases two with
        | deliver bad => simp [Launch.initial] at bad
        | @fire b _ _ _ _ _ bad =>
          have ne : b ≠ a := by rintro rfl; exact diff rfl
          simp [Function.update_of_ne ne, Launch.initial,launch] at bad
        | @segment b pc' seg' mem' h' code' =>
          have ne : b ≠ a := by rintro rfl; exact diff rfl
          simp only [Function.update_of_ne ne] at h'
          have live' : b = first ∨ b = second := by
            by_contra hn
            simp [Launch.initial,launch,hn] at h'
          simp [Launch.initial,launch,live'] at h'
          subst pc'
          intro c r hres
          cases c with
          | delivery => cases hres
          | agent d =>
            have get : d = a ∨ d = b := by
              by_contra! hnot
              have dead : ¬ (d = first ∨ d = second) := by
                rcases live with rfl|rfl <;> rcases live' with rfl|rfl <;> grind
              simp [Reserves, Function.update_of_ne hnot.1, Function.update_of_ne hnot.2,
                Launch.initial,launch,dead] at hres
            rcases get with rfl|rfl <;>
              simp [Reserves, Function.update_of_ne ne.symm, launch, nextOf, Next.cursor] at hres
            all_goals exact hres.2.2.2.1 _ rfl

/-- Only a swap across the third/fourth boundary could change the majority.
A tied first pair forces a common counter, ruling out that swap. -/
private theorem score_swap {s t : Schedule}
    (swap : Swap (launch putCellWrites) ((launch putCellWrites).initial zeroState) s t) :
    score s ↔ score t := by
  cases swap with
  | @adjacent pre a b post f run ra rb ha hb ind =>
    match pre with
    | [] =>
      cases post <;> simp [score, List.filter_cons] <;> split_ifs <;> simp
    | [x] =>
      simp [score, List.filter_cons]
      split_ifs <;> simp
    | [x,y] =>
      by_cases same : vote x = vote y
      · simp [score, List.filter_cons, same]
        split_ifs <;> simp
      · have both := waiting_after run same
        exact False.elim (Set.disjoint_left.mp ind.2.2.2.1 (both _ _ ha) (both _ _ hb))
    | _ :: _ :: _ :: _ => simp [score]

/-- Both complete orders satisfy the deterministic race condition. Their
different prefix majorities preclude a common target under any chain of swaps. -/
theorem no_normal_form :
    SoundLaunch (launch putCellWrites) ∧ DetRaceFree (launch putCellWrites) zeroState ∧
    ¬ ∃ c, NormalizesTo (launch putCellWrites) zeroState c := by
  refine ⟨launchSound _,launchDetRaceFree _ _, ?_⟩
  rintro ⟨c,normal⟩
  have keep {s t} (steps : Relation.ReflTransGen (Swap (launch putCellWrites)
      ((launch putCellWrites).initial zeroState)) s t) : score s ↔ score t := by
    induction steps with
    | refl => rfl
    | tail _ edge ih => exact ih.trans (score_swap edge)
  have zero : (zeroState.cell counter).readAs .nat = some 0 := by simp [zeroState]
  have fs := keep (normal _ _ (runFS _ _ zero) (completeFS _ _))
  have sf := keep (normal _ _ (runSF _ _ zero) (completeSF _ _))
  have bad := fs.trans sf.symm
  simp [score, turn, vote, first, second] at bad

#axiomsClean no_normal_form
#print_trust_assumptions no_normal_form
end VeriTile.Tests.FetchAddObservation

namespace VeriTile.Tests.AtomicSetRuns
open VeriTile.Dist
open private hb_lt direct_lt setWord from tests.lean.dist.JudgmentVariants
open private emptySegment mode value writeEvent segOccurrence opened stored from tests.lean.dist.AtomicSetRuns

private theorem fire_set (w : CellWrites) (s : Config Bool) (a : Agent)
    (pc : s.pc a = some (.waiting (writeEvent a) [] (fun _ => true)))
    (free : ∀ p, ¬ InFlight s.trace p) (clear : s.pending = []) :
    step (launch w) s (.agent a) (stored w s a) := by
  apply step.fire (h := writeEvent a) (t := []) (k := fun _ => true)
    (values := [none]) (final := (stored w s a).toMachine) pc
  · simpa [writeEvent] using FetchAddObservation.own a
  refine .cons ?_ (fun _ p _ _ => free p) ?_ ?_ (.nil _)
  · intro k p m access
    simp [writeEvent, Event.accesses, Bump.accesses, SignalOp.kind] at access
    rcases access with ⟨_, rfl, _⟩
    exact ⟨trivial, Or.inr rfl⟩
  · simp [PendingFence, clear]
  · exact .bump _ _ 0 (by intro h; cases h)

/-- Ordinary DRF holds on every prefix, but the two issued SETs at indices
2 and 3 in this reachable four-step prefix form an unordered atomic race. -/
theorem sets_drf_not_det (w : CellWrites) (s : DistState) :
    DRF (launch w) s ∧ ¬ DetRaceFree (launch w) s := by
  let p := (launch w).initial s
  let q := opened p first
  let r := opened q second
  let t := stored w r first
  let u := stored w t second
  have apart : first ≠ second := by decide
  have run : Run (launch w) p [.agent first,.agent second,.agent first,.agent second] u := by
    refine .cons (t := q) (.segment (pc := false) (by simp [p,Launch.initial,launch]) rfl rfl
      (by simp [launch,emptySegment]) rfl) ?_
    refine .cons (t := r) (.segment (pc := false) (by simp [q,opened,apart.symm,p,Launch.initial,launch])
      rfl rfl (by simp [launch,emptySegment]) rfl) ?_
    refine .cons (fire_set w r first (by simp [r,q,opened,apart]) ?_ rfl)
      (.cons (fire_set w t second (by simp [t,r,stored,opened,apart.symm]) ?_ rfl) (.nil _))
    all_goals intro a; apply FetchAddObservation.notInFlight
    all_goals simp [t,r,q,p,stored,opened,Launch.initial,Machine.trace,Occurrence.event?,segOccurrence,writeEvent]
  refine ⟨launchDRF _ _,fun det => det.2 _ _ run ?_⟩
  change UnorderedAtomicRace (launch w) [segOccurrence first,segOccurrence second,
    setWord first word 1,setWord second word 2]
  refine ⟨2,3,_,_,word,.store,.store,.atomic .sys .relaxed,.atomic .sys .relaxed,
    by decide,rfl,rfl,by simp [setWord, Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind],
    by simp [setWord, Occurrence.access, Event.accesses, Bump.accesses, SignalOp.kind],
    Or.inl rfl,by simp [Mode.AtomicFor, Scope.covers],?_,?_⟩
  · intro chain
    cases chain with
    | tail earlier last => have := hb_lt earlier; have := direct_lt last; omega
    | single edge =>
      obtain ⟨x,y,hx,hy,_,po | barrier | delivery | sync | count | m6 | quiet⟩ := edge
      all_goals simp [setWord] at hx hy; subst x; subst y
      · obtain ⟨who,h₁,h₂⟩ := po
        simp [Occurrence.program?] at h₁ h₂; subst who; contradiction
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,wait,_⟩ := barrier
        simp [setWord, Occurrence.event?] at wait
      · obtain ⟨_,_,_,bad⟩ := delivery
        cases bad
      · obtain ⟨a',b',c,m,aa,bb,_,_,e⟩ := sync
        simp [Occurrence.event?] at aa bb
        subst a'; subst b'
        simp [SyncEdge, Event.acquireOf?] at e
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,obs,_⟩ := count
        simp [setWord, Occurrence.event?] at obs
      · obtain ⟨_,edge⟩ := m6.round
        obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,obs,_⟩ := edge
        simp [setWord, Occurrence.event?] at obs
      · obtain ⟨_, _, _, del⟩ := quiet.delivered
        simp [setWord] at del
  · simp [setWord, Occurrence.discardedAddAt]

#axiomsClean sets_drf_not_det
#print_trust_assumptions sets_drf_not_det
end VeriTile.Tests.AtomicSetRuns
