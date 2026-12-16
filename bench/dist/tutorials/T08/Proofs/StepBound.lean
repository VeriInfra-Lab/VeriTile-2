import bench.dist.tutorials.T08.Proofs.RingHandoffLaunch
import VeriTile.Dist.FiniteRuns

/-! #1786. A scheduler-step bound for the single-node four-rank repaired T08 ring. -/

namespace VeriTile.Bench.T08.RingHandoff
open VeriTile.Dist

private abbrev Worker := (Fin 4 × Fin 4 × Bool) ⊕ Fin 4

private def actor : Worker → Agent
  | .inl (r, s, q) => prod r s q
  | .inr r => ring r

/-- Remaining choices at each program point, including one future delivery
per put. Ring stages cost 5, 7, 7, 5 choices respectively. The final K21
segment itself finishes the program. A producer may skip the two SET choices. -/
private def remaining : PC → Nat
  | .prodStore => 5
  | .prodSet => 3
  | .prodStop => 1
  | .ringWaitIn k => [24, 19, 12, 5][k.val]
  | .ringPut0 => 22
  | .ringWaitRed k => [17, 10, 3][k.val]
  | .ringRunK21 k => [15, 8, 1][k.val]

private def delivery (x : Emission) : Nat :=
  match x.event with
  | .initiate _ => 1
  | _ => 0

/-- The only nonconstant continuation is the counter RMW, for which
returning old value one selects the longer path through the ready SET. -/
private def longest (k : List (Option VeriTile.Triton.MemCell) → PC) :=
  remaining (k [some (.of .nat 1)])

private def cost : Option (Cursor PC) → Nat
  | some (.ready pc) => remaining pc
  | some (.waiting x _ k) => 1 + delivery x + longest k
  | none => 0

private def legal : Option (Cursor PC) → Prop
  | some (.waiting _ xs k) => xs = [] ∧ ∀ vs, remaining (k vs) ≤ longest k
  | _ => True

variable {w : CellWrites} {vals : Fin 4 → Fin 4 → Bool → ℝ}

private theorem next_cost (i : Worker) (pc : PC) (mem : DistState) :
    let after := (((launch w vals).program (actor i)).next pc mem).cursor
    legal after ∧ cost after < remaining pc := by
  have rmw : ∀ vs, remaining (prodAfterRmw vs) ≤ longest prodAfterRmw := by
    intro vs
    change remaining (prodAfterRmw vs) ≤ 3
    unfold prodAfterRmw
    split <;> decide
  rcases i with ⟨r, s, q⟩ | r
  · simp only [actor, launch_prog_prod]
    cases pc with
    | prodStore => exact ⟨⟨rfl, rmw⟩, Nat.lt_succ_self _⟩
    | prodSet => exact ⟨⟨rfl, fun _ => le_refl _⟩, Nat.lt_succ_self _⟩
    | ringWaitIn k | ringWaitRed k | ringRunK21 k =>
      fin_cases k <;> exact ⟨trivial, Nat.zero_lt_succ _⟩
    | _ => exact ⟨trivial, Nat.zero_lt_succ _⟩
  · simp only [actor, launch_prog_ring]
    cases pc with
    | ringWaitIn k | ringWaitRed k | ringRunK21 k =>
      fin_cases k <;> first
      | exact ⟨⟨rfl, fun _ => le_refl _⟩, Nat.lt_succ_self _⟩
      | exact ⟨trivial, Nat.zero_lt_succ _⟩
    | ringPut0 => exact ⟨⟨rfl, fun _ => le_refl _⟩, Nat.lt_succ_self _⟩
    | _ => exact ⟨trivial, Nat.zero_lt_succ _⟩

private theorem singleton_pending {l : Launch PC} {a : Agent} {m f : Machine} {x vs}
    (fire : FireGroup l a m [x] f vs) :
    f.pending.length = m.pending.length + delivery x := by
  cases fire with
  | cons _ _ _ one tail =>
    cases tail
    cases one <;> rfl

private def Supported (pc : Agent → Option (Cursor PC)) :=
  ∀ a, legal (pc a) ∧ ((pc a).isSome → ∃ i, actor i = a)

private def weight (s : Config PC) : Nat :=
  (∑ i, cost (s.pc (actor i))) + s.pending.length

private theorem actor_step {s : Config PC} {a : Agent}
    (good : Supported s.pc) (live : (s.pc a).isSome)
    (after : Option (Cursor PC)) (hlegal : legal after) (m : Machine)
    (owed : Nat) (extra : m.pending.length = s.pending.length + owed)
    (drop : cost after + owed < cost (s.pc a)) :
    Supported (Function.update s.pc a after) ∧
      weight ⟨m, Function.update s.pc a after⟩ < weight s := by
  obtain ⟨i, hi⟩ := (good a).2 live
  constructor
  · intro b
    by_cases eq : b = a
    · subst b
      rw [Function.update_self]
      exact ⟨hlegal, fun _ => ⟨i, hi⟩⟩
    · rw [Function.update_of_ne eq]
      exact good b
  · unfold weight
    simp only
    rw [extra, Nat.add_comm s.pending.length, ← Nat.add_assoc]
    apply Nat.add_lt_add_right
    rw [show owed = ∑ j : Worker, if j = i then owed else 0 by simp, ← Finset.sum_add_distrib]
    apply Finset.sum_lt_sum
    · intro j _
      by_cases eq : actor j = a
      · simp only [eq, Function.update_apply, ↓reduceIte]
        split <;> omega
      · have ne : j ≠ i := fun e => eq (e ▸ hi)
        simp [Function.update_of_ne eq, ne]
    · exact ⟨i, Finset.mem_univ _, by simpa [hi, Function.update_apply] using drop⟩

private theorem step_drop {s t : Config PC} {ch}
    (good : Supported s.pc) (mv : step (launch w vals) s ch t) :
    Supported t.pc ∧ weight t < weight s := by
  cases mv with
  | @segment a pc seg mem atPC =>
    have live : (s.pc a).isSome := by simp [atPC]
    obtain ⟨i, rfl⟩ := (good a).2 live
    have next := next_cost (w := w) (vals := vals) i pc s.mem
    refine actor_step good live _ next.1 _ 0 rfl ?_
    rw [atPC, Nat.add_zero]
    exact next.2
  | @fire a x xs k final vs atPC own grp =>
    have wf := (good a).1
    rw [atPC] at wf
    obtain ⟨rfl, longer⟩ := wf
    refine actor_step good (a := a) (by simp [atPC]) (some (.ready (k vs))) trivial
      final (delivery x) (singleton_pending grp) ?_
    rw [atPC]
    simp only [cost]
    have := longer vs
    omega
  | @deliver pre post o b old pend =>
    refine ⟨good, ?_⟩
    unfold weight
    apply Nat.add_lt_add_left
    rw [pend]
    simp

/-- Every finite prefix of one repaired four-rank ring launch takes at most
256 scheduler choices. This upper bound includes the two-column K19 model
from its post-GEMM stores, the K21 segments and delivery choices. It requires
no initialization assumptions. Progress of the signed instance separately
uses cleared flags and the K21 environment. -/
theorem ring_step_bound (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) (init : DistState)
    {cs f} (run : Run (launch w vals) ((launch w vals).initial init) cs f) :
    cs.length ≤ 256 := by
  let start := (launch w vals).initial init
  have good : Supported start.pc := by
    intro a
    by_cases mem : ∃ i, actor i = a
    · refine ⟨?_, fun _ => mem⟩
      obtain ⟨i, rfl⟩ := mem
      rcases i with ⟨r, s, q⟩ | r
      · simp [start, Launch.initial, actor, launch_start_prod, legal]
      · simp [start, Launch.initial, actor, launch_start_ring, legal]
    · have off := launch_start_other w vals a
        (fun r s q eq => mem ⟨.inl (r, s, q), eq.symm⟩)
        (fun r eq => mem ⟨.inr r, eq.symm⟩)
      simp [start, Launch.initial, off, legal]
  have initial : weight start = 256 := by
    have prodCost (i : Fin 4 × Fin 4 × Bool) : cost (start.pc (actor (.inl i))) = 5 := by
      rcases i with ⟨r, s, q⟩
      simp [start, Launch.initial, actor, launch_start_prod, cost, remaining]
    have ringCost (r : Fin 4) : cost (start.pc (actor (.inr r))) = 24 := by
      simp [start, Launch.initial, actor, launch_start_ring, cost, remaining]
    unfold weight Worker
    rw [Fintype.sum_sum_type]
    have empty : start.pending.length = 0 := rfl
    simp [prodCost, ringCost, empty, Fintype.card_prod]
  refine Run.length_le_of_decreasing (fun s k => Supported s.pc ∧ weight s = k)
    ?_ run ⟨good, initial⟩
  rintro s k ch t ⟨ok, rfl⟩ mv
  obtain ⟨next, lt⟩ := step_drop ok mv
  exact ⟨_, lt, next, rfl⟩

#axiomsClean next_cost
#print_trust_assumptions next_cost
#axiomsClean singleton_pending
#print_trust_assumptions singleton_pending
#axiomsClean actor_step
#print_trust_assumptions actor_step
#axiomsClean step_drop
#print_trust_assumptions step_drop
#axiomsClean ring_step_bound
#print_trust_assumptions ring_step_bound
end VeriTile.Bench.T08.RingHandoff
