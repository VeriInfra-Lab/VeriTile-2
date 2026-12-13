import bench.dist.tutorials.T04.Proofs.GuardedLaunch

/-! # Schedule-by-schedule identity for guarded K6 (#1452)

The PC type and machine are unchanged. At every original prefix, simulation
with the projection yields an accepted entry or a certified suffix. Thus
both launches admit exactly the same next steps, including deliveries. -/
namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeView WholeSim WholeStage

noncomputable section

open private prepareIn from VeriTile.Staging.Dist.TritonDistProgram
open private owner_within_of_plan from bench.dist.tutorials.T04.Proofs.HostReturnGrid

theorem AtState.symm {a b : Segment} {σ : DistState} (h : AtState a b σ) :
    AtState b a σ := ⟨h.run.symm, h.reads.symm, h.writes.symm⟩

private theorem sameFire {l l' : Launch PC} (cells : l.cells = l'.cells)
    (counts : l.initialCount = l'.initialCount) {s x m p v} (h : Fire l s x m p v) :
    Fire l' s x m p v := by
  cases h with
  | load => exact .load ..
  | store => rw [cells]; exact .store ..
  | update => rw [cells]; exact .update ..
  | fence => exact .fence ..
  | wait a c cmp n m old read enabled =>
    rw [counts] at read
    exact .wait a c cmp n m old read enabled
  | bump a b old read =>
    rw [counts] at read
    rw [cells]
    exact .bump a b old read
  | discardAdd a p n m old read =>
    rw [counts] at read
    rw [cells]
    exact .discardAdd a p n m old read
  | initiate a t sizes => exact .initiate a t sizes

theorem sameGroup {l l' : Launch PC} (cells : l.cells = l'.cells)
    (counts : l.initialCount = l'.initialCount) (sym : l.symm = l'.symm)
    {a s xs f vs} (h : FireGroup l a s xs f vs) : FireGroup l' a s xs f vs := by
  induction h with
  | nil => exact .nil _
  | cons access available ordered fire _ ih =>
    rw [sym] at access
    exact .cons access available ordered (sameFire cells counts fire) ih

private def AgreeReady (l l' : Launch PC) (s : Config PC) : Prop :=
  ∀ a pc, s.pc a = some (.ready pc) →
    ((l.program a).segment pc).agent = ((l'.program a).segment pc).agent ∧
    AtState ((l.program a).segment pc) ((l'.program a).segment pc) s.mem ∧
    (l.program a).next pc s.mem = (l'.program a).next pc s.mem

private theorem sameStep {l l' : Launch PC} (cells : l.cells = l'.cells)
    (counts : l.initialCount = l'.initialCount) (sym : l.symm = l'.symm)
    {s : Config PC} (eq : AgreeReady l l' s) {a t} (h : step l s a t) : step l' s a t := by
  cases h with
  | segment ready code owner access run =>
    subst code
    obtain ⟨ag, atS, next⟩ := eq _ _ ready
    rw [ag] at owner
    rw [atS.reads, atS.writes, sym] at access
    rw [atS.run] at run
    rw [atS.reads, atS.writes, next]
    exact .segment ready rfl owner access run
  | fire ready owned fire => exact .fire ready owned (sameGroup cells counts sym fire)
  | deliver pending bound counter ordered apart access free =>
    rw [counts] at counter
    rw [sym] at access
    rw [cells]
    exact .deliver pending bound counter ordered apart access free

variable {c : Bool} {bank roundCount : Nat} {sizes : Nat → Nat → Nat}
  {reach : ShmemReach} {w : CellWrites} {σ : DistState}
local notation "G" => guardedLaunch c bank roundCount sizes reach w
local notation "L" => wholeL Bool.true c bank roundCount sizes reach w

private theorem forall₂_mem {α β : Type} {P : α → β → Prop} {xs : List α} {ys : List β}
    (rel : List.Forall₂ P xs ys) {x : α} (hx : x ∈ xs) : ∃ y ∈ ys, P x y := by
  induction rel with
  | nil => cases hx
  | cons h _ ih =>
    rcases List.mem_cons.mp hx with rfl | ht
    · exact ⟨_, List.mem_cons_self .., h⟩
    obtain ⟨y, hy, p⟩ := ih ht
    exact ⟨y, List.mem_cons_of_mem _ hy, p⟩

private theorem suffix_of_plan {q : Route 2} {τ : DistState} {k : KCursor} {R : List Emission} {i : Nat}
    (rest : Rest q τ k R) (plan : List.Forall₂ (EmMatch Bool.true c bank roundCount sizes q)
      (wholeIssue Bool.true c q R) ((projCode Bool.true c bank roundCount sizes q).drop i)) :
    LocalSuffix q τ k := by
  refine ⟨_, rest, ?_⟩
  intro x hx
  have mem : x ∈ wholeIssue Bool.true c q R := by
    apply List.mem_append_left
    apply List.mem_flatMap.mpr
    exact ⟨x, hx, by split <;> simp⟩
  obtain ⟨y, hy, matchE⟩ := forall₂_mem plan mem
  rcases matchE with rfl | ⟨rfl, _⟩
  · have h := List.mem_of_mem_drop hy
    unfold projCode at h
    rw [← HostReturnGrid.plan_owner] at h
    exact owner_within_of_plan h
  · exact rfl

private theorem ready_match (adm : Admissible c bank roundCount sizes σ w) {cs : Schedule} {s : Config PC}
    (run : Run L ((L).initial σ) cs s) : AgreeReady G L s := by
  obtain ⟨sp, _, sim, _⟩ := whole_matched adm reach run
  intro a pc ready
  rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨ha, hd⟩
  · rw [guarded_owner, w_owner]
    have rel := sim.cta q
    rw [ready] at rel
    generalize sp.pc (Delivered.owner q) = cp at rel
    cases rel with
    | pre fresh =>
      obtain ⟨b, hb⟩ := adm.entry q
      obtain ⟨hm, hr⟩ := inputs_fit c bank roundCount sizes adm.fits q
      have ok : guardAccepts c q s.mem :=
        ⟨bank, roundCount, _, _, _, _, hm, hr, adm.bound, entry_fresh hb fresh⟩
      obtain ⟨run', reads, writes⟩ := guard_success ok sim.ranks
      simp only [guardedCta, ↓reduceIte]
      exact ⟨rfl, ⟨run', reads, writes⟩, guard_next_success ok sim.ranks⟩
    | @src i k R _ rest plan =>
      have ne := (rest_prepared rest c).1
      have good := suffix_of_plan rest plan
      have ranks : s.mem.numRanks = (args q).numRanks := sim.ranks
      simp only [guardedCta, if_neg ne, resumeNext, if_pos good, agentProgramLocal_next_eq_agentProgram ranks]
      refine ⟨rfl, (resume_eq good).trans ?_, ?_⟩
      · constructor <;> simp only [localSeg, agentProgramLocal, ctaProgram, agentProgram, prepareLocal_eq_prepareIn ranks]
      · simp only [ctaProgram]
        cases (agentProgram (args q)).next k s.mem <;> rfl
    | quiet | done => exact ⟨rfl, ⟨rfl, rfl, rfl⟩, rfl⟩
  · rw [guarded_host, w_host]; exact ⟨rfl, ⟨rfl, rfl, rfl⟩, rfl⟩
  · rw [(sim.other a ha hd).1] at ready
    cases ready

theorem step_matched (adm : Admissible c bank roundCount sizes σ w) {cs : Schedule} {s : Config PC}
    (run : Run L ((L).initial σ) cs s) {a t} : step G s a t ↔ step L s a t := by
  have eq := ready_match adm run
  refine ⟨sameStep (l := G) (l' := L) rfl rfl rfl eq, sameStep (l := L) (l' := G) rfl rfl rfl ?_⟩
  intro b pc ready
  obtain ⟨ag, atS, next⟩ := eq b pc ready
  exact ⟨ag.symm, atS.symm, next.symm⟩

theorem suffix_matched (adm : Admissible c bank roundCount sizes σ w) {cs : Schedule} {s : Config PC}
    (run : Run L ((L).initial σ) cs s) {tail t} : Run G s tail t ↔ Run L s tail t := by
  constructor
  · intro h
    induction h generalizing cs with
    | nil => exact .nil _
    | cons step _ ih =>
      have st := (step_matched adm run).mp step
      exact .cons st (ih (run_snoc run st))
  · intro h
    induction h generalizing cs with
    | nil => exact .nil _
    | cons step _ ih =>
      exact .cons ((step_matched adm run).mpr step) (ih (run_snoc run step))

variable (reach) in
/-- For every schedule, including unfinished prefixes, the two launches
reach exactly the same configurations. -/
theorem guarded_matched (adm : Admissible c bank roundCount sizes σ w)
    {cs : Schedule} {t : Config PC} :
    Run G ((G).initial σ) cs t ↔ Run L ((L).initial σ) cs t :=
  suffix_matched adm (.nil _)

theorem guarded_fault (adm : Admissible c bank roundCount sizes σ w) {cs : Schedule} {s : Config PC}
    (run : Run L ((L).initial σ) cs s) : Fault G s → Fault L s := by
  rintro (⟨a, cursor, ready, stuck, bad⟩ | pending)
  · refine Or.inl ⟨a, cursor, ready, ?_, ?_⟩
    · rintro ⟨t, st⟩
      exact stuck ⟨t, (step_matched adm run).mpr st⟩
    · cases cursor with
      | ready => trivial
      | waiting h t k =>
        rintro ⟨owned, pre, x, post, mid, vs, eq, fire, blocked⟩
        exact bad ⟨owned, pre, x, post, mid, vs, eq, sameGroup (l := L) (l' := G) rfl rfl rfl fire, blocked⟩
  · exact Or.inr pending

#axiomsClean guarded_matched
#axiomsClean guarded_fault
#print_trust_assumptions guarded_matched

end
end VeriTile.Bench.T04.WholeLaunch
