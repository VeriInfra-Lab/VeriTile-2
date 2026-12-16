import bench.dist.tutorials.T04.Proofs.HostReturnGrid
import VeriTile.Dist.FiniteRuns

/-! #1786. A uniform step bound for the repaired K6 full-grid launch, including
the host-return actors and all delivery steps. Each emission needs a preparing
segment and one firing. Initiations also reserve a step for delivery, transferred
to the pending queue on issue. Each actor has one final segment. -/

namespace VeriTile.Bench.T04.HostReturnGrid
open VeriTile.Dist
open Delivered (Route)
open GridCompleted (Params)
open private runPosition unstarted_pc_none appendRun
  from bench.dist.tutorials.T04.Proofs.HostReturnGrid

private def transferCost (x : Emission) : Nat :=
  match x.event with
  | .initiate _ => 1
  | _ => 0

private def restCost (xs : List Emission) (k : Nat) : Nat :=
  ((xs.drop k).map (fun e => 2 + transferCost e)).sum

private def actorCost (xs : List Emission) : Option (Cursor Nat) → Nat
  | none => 0
  | some (.ready k) => restCost xs k + 1
  | some (.waiting x _ k) => restCost xs (k []) + 2 + transferCost x

private theorem segment_cost (xs : List Emission) (pc : Nat) :
    actorCost xs (match xs[pc]? with
      | some e => Next.emitGroup e [] (fun _ => pc + 1)
      | none => Next.finish).cursor < actorCost xs (some (.ready pc)) := by
  cases get : xs[pc]? with
  | none => simp [Next.cursor, actorCost]
  | some x =>
    obtain ⟨lt, eq⟩ := List.getElem?_eq_some_iff.mp get
    simp only [Next.cursor, actorCost, restCost, List.drop_eq_getElem_cons lt, eq,
      List.map_cons, List.sum_cons]
    omega

private theorem singleton_pending {l : Launch Nat} {a : Agent} {m f : Machine} {x vs}
    (fire : FireGroup l a m [x] f vs) :
    f.pending.length = m.pending.length + transferCost x := by
  cases fire with
  | cons _ _ _ one tail =>
    cases tail
    cases one <;> rfl

private theorem total_cost_decreases {I : Type} [Fintype I]
    (actors : I → Agent) (code : Agent → List Emission)
    (pc : Agent → Option (Cursor Nat)) {a : Agent} (i : I) (hi : actors i = a)
    (after : Option (Cursor Nat)) (owed : Nat)
    (localDrop : actorCost (code a) after + owed < actorCost (code a) (pc a)) :
    (∑ j, actorCost (code (actors j)) ((Function.update pc a after) (actors j))) + owed <
      ∑ j, actorCost (code (actors j)) (pc (actors j)) := by
  classical
  rw [show owed = ∑ j : I, if j = i then owed else 0 by simp, ← Finset.sum_add_distrib]
  apply Finset.sum_lt_sum
  · intro j _
    by_cases eq : actors j = a
    · simp only [eq, Function.update_apply, ↓reduceIte]
      split <;> omega
    · have ne : j ≠ i := fun e => eq (e ▸ hi)
      simp [ne, Function.update_of_ne eq]
  · exact ⟨i, Finset.mem_univ _, by simpa [hi, Function.update_apply] using localDrop⟩

private def weight {I : Type} [Fintype I] (actors : I → Agent)
    (code : Agent → List Emission) (s : Config Nat) : Nat :=
  (∑ i, actorCost (code (actors i)) (s.pc (actors i))) + s.pending.length

private theorem step_drop {I : Type} [Fintype I] {l : Launch Nat}
    (actors : I → Agent) (code : Agent → List Emission) {s t : Config Nat} {ch}
    (next : ∀ a pc, (l.program a).next pc s.mem = match (code a)[pc]? with
      | some e => Next.emitGroup e [] (fun _ => pc + 1)
      | none => Next.finish)
    (live : ∀ a, (s.pc a).isSome → ∃ i, actors i = a)
    (single : ∀ a x xs k, s.pc a = some (.waiting x xs k) →
      xs = [] ∧ ∀ vs, k vs = k [])
    (mv : step l s ch t) : weight actors code t < weight actors code s := by
  unfold weight
  cases mv with
  | @segment a pc seg mem atPC op owner access success =>
    obtain ⟨i, hi⟩ := live a (by simp [atPC])
    apply Nat.add_lt_add_right
    apply lt_of_eq_of_lt (Nat.add_zero _).symm
    apply total_cost_decreases actors code s.pc i hi
    rw [next, atPC, Nat.add_zero]
    exact segment_cost _ _
  | @fire a x xs k final vs atPC own grp =>
    obtain ⟨i, hi⟩ := live a (by simp [atPC])
    obtain ⟨rfl, cont⟩ := single a x xs k atPC
    have paid := singleton_pending grp
    change (∑ j, actorCost (code (actors j))
      (Function.update s.pc a (some (.ready (k vs))) (actors j))) + final.pending.length < _
    rw [paid, Nat.add_comm s.pending.length, ← Nat.add_assoc]
    apply Nat.add_lt_add_right
    apply total_cost_decreases actors code s.pc i hi
    rw [atPC, cont vs]
    simp only [actorCost]
    omega
  | @deliver pre post o b old pend =>
    apply Nat.add_lt_add_left
    rw [pend]
    simp

private def gridActor {W : Nat} : Route W ⊕ Fin W → Agent
  | .inl q => Delivered.owner q
  | .inr d => hostActor d

private theorem initial_weight (p : Params) (reach : ShmemReach) (w : CellWrites) (init : DistState) :
    weight (gridActor (W := p.W)) (plan p) ((launch p reach w).initial init) ≤
      25 * p.W ^ 2 + 3 * p.W := by
  let s := (launch p reach w).initial init
  have cta (q : Route p.W) :
      actorCost (plan p (Delivered.owner q)) (s.pc (Delivered.owner q)) ≤ 25 := by
    have start : s.pc (Delivered.owner q) = some (.ready 0) := by
      simp [s, Launch.initial, launch, Params.agentRoute_owner]
    rw [plan_owner, start]
    unfold ctaCode Params.ctaCode
    cases p.combine <;> cases p.withQuiet
    · change 23 ≤ 25; decide
    · change 25 ≤ 25; decide
    · change 20 ≤ 25; decide
    · change 22 ≤ 25; decide
  have host (d : Fin p.W) :
      actorCost (plan p (hostActor d)) (s.pc (hostActor d)) = 3 := by
    have start : s.pc (hostActor d) = some (.ready 0) := by
      simp [s, Launch.initial, launch, hostRank_hostActor]
    rw [plan_host, start]
    rfl
  unfold weight
  rw [Fintype.sum_sum_type]
  change (∑ q : Route p.W, actorCost (plan p (Delivered.owner q)) (s.pc (Delivered.owner q))) +
      (∑ d : Fin p.W, actorCost (plan p (hostActor d)) (s.pc (hostActor d))) + 0 ≤ _
  rw [Nat.add_zero]
  apply Nat.add_le_add
  · apply le_trans (Finset.sum_le_sum (s := Finset.univ) (fun q _ => cta q))
    simp [Route, Fintype.card_prod, pow_two, Nat.mul_comm]
  · simp [host, Nat.mul_comm]

/-- For every finite prefix of either K6 host-return launch, each CTA costs
at most 25 choices (11 events, the finish segment and two deliveries in
dispatch with issuer quiet). Each rank costs three more for the host join
and read. This holds even with quiet disabled, regardless of reach, memory
contents or fairness. It gives no progress or correctness claim by itself. -/
theorem step_bound (p : Params) (reach : ShmemReach) (w : CellWrites) (init : DistState)
    {cs f} (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) :
    cs.length ≤ 25 * p.W ^ 2 + 3 * p.W := by
  let actors := gridActor (W := p.W)
  apply le_trans _ (initial_weight p reach w init)
  refine Run.length_le_of_decreasing
    (fun u k => (∃ xs, Run (launch p reach w) ((launch p reach w).initial init) xs u) ∧
      k = weight actors (plan p) u) ?_ run ⟨⟨[], .nil _⟩, rfl⟩
  rintro u k ch v ⟨⟨xs, prefixRun⟩, rfl⟩ mv
  refine ⟨_, ?_, ⟨_, appendRun prefixRun (.cons mv (.nil _))⟩, rfl⟩
  apply step_drop actors (plan p) (fun _ _ => rfl) _ _ mv
  · intro a active
    cases route : Params.agentRoute p.W a with
    | some q => exact ⟨.inl q, (Params.owner_of_agentRoute route).symm⟩
    | none =>
      cases rank : hostRank p.W a with
      | some d => exact ⟨.inr d, (hostActor_of_hostRank rank).symm⟩
      | none => simp [(unstarted_pc_none prefixRun route rank).1] at active
  · intro a x rest k pc
    have pos := runPosition prefixRun a
    rw [pc] at pos
    obtain ⟨_, _, _, _, rfl, rfl, _⟩ := pos
    exact ⟨rfl, fun _ => rfl⟩

#axiomsClean segment_cost
#print_trust_assumptions segment_cost
#axiomsClean singleton_pending
#print_trust_assumptions singleton_pending
#axiomsClean total_cost_decreases
#print_trust_assumptions total_cost_decreases
#axiomsClean step_drop
#print_trust_assumptions step_drop
#axiomsClean initial_weight
#print_trust_assumptions initial_weight
#axiomsClean step_bound
#print_trust_assumptions step_bound
end VeriTile.Bench.T04.HostReturnGrid
