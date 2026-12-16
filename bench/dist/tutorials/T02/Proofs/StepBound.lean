import VeriTile.Dist.FiniteRuns
import bench.dist.tutorials.T02.Proofs.AllSchedules

/-! #1786. The repaired K2 abstract launch, independently of the
continuation and source-level questions on #1735. -/

namespace VeriTile.Bench.T02.RouteB
open VeriTile.Dist
open private Invariant Invariant.waiting initial_inv step_inv from bench.dist.tutorials.T02.Proofs.AllSchedules

private def agents (n : Nat) : Finset Agent :=
  ((Finset.range n) ×ˢ (Finset.range (n - 1))).image fun q => .cta ⟨q.1, [q.2]⟩

private theorem covered {n width w a v} (started : (launch n width w).start a = some v) :
    a ∈ agents n := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    match pids with
    | [i] =>
      simp only [launch, jobAt] at started
      split at started
      case isFalse => cases started
      split at started
      case isFalse => cases started
      exact Finset.mem_image.mpr ⟨(r,i), by simp [*], rfl⟩
    | [] | _ :: _ :: _ => cases started
  | _ => cases started

private def cost : Option (Cursor (Option (Job n))) → Nat
  | some (.ready (some _)) => 4
  | some (.waiting ..) => 3
  | some (.ready none) => 1
  | none => 0

private def budget (s : Config (Option (Job n))) : Nat :=
  (∑ a ∈ agents n, cost (s.pc a)) + s.pending.length

private def Active (s : Config (Option (Job n))) : Prop :=
  ∀ a v, s.pc a = some v → a ∈ agents n

private theorem smaller {n width w init} {s t : Config (Option (Job n))} {c}
    (inv : Invariant init width s) (active : Active s)
    (st : step (launch n width w) s c t) : Active t ∧ budget t < budget s := by
  have changeOne (a : Agent) (ha : a ∈ agents n) (next : Option (Cursor (Option (Job n))))
      (u : Config (Option (Job n))) (eq : u.pc = Function.update s.pc a next)
      (lt : cost next + u.pending.length < cost (s.pc a) + s.pending.length) :
      Active u ∧ budget u < budget s := by
    constructor
    · intro b v hv
      by_cases he : b = a
      · exact he.symm ▸ ha
      · rw [eq, Function.update_of_ne he] at hv
        exact active b v hv
    · have same : ∑ b ∈ (agents n).erase a, cost (u.pc b) =
          ∑ b ∈ (agents n).erase a, cost (s.pc b) := by
        apply Finset.sum_congr rfl
        intro b hb
        rw [eq, Function.update_of_ne (Finset.ne_of_mem_erase hb)]
      unfold budget
      rw [← Finset.add_sum_erase _ (fun b => cost (u.pc b)) ha,
          ← Finset.add_sum_erase _ (fun b => cost (s.pc b)) ha,
          same, eq, Function.update_self]
      omega
  cases st with
  | @segment a pc seg mem hp =>
    refine changeOne a (active _ _ hp) _ _ rfl ?_
    dsimp only
    rw [hp]
    cases pc with
    | none => simp [launch, Next.cursor, cost]
    | some j =>
      by_cases he : j.owner = a <;> simp [launch, Next.cursor, he, cost]
  | @fire a h t k final vs hp _ group =>
    obtain ⟨j, rfl, rfl, rfl⟩ := Invariant.waiting inv _ _ _ _ hp
    cases group with
    | cons _ _ _ fire tail =>
      cases fire
      cases tail
      refine changeOne a (active _ _ hp) _ _ rfl ?_
      simp [hp, cost]
      omega
  | @deliver pre post o b old queue =>
    refine ⟨active, ?_⟩
    simp [budget, queue]

/-- At most four choices per active route. Enter the segment, issue the
put, retire the CTA and deliver the put. The last two may be interleaved.
This upper bound does not require or establish prefix completion. -/
theorem run_length_le (n width : Nat) (w : CellWrites) (init : DistState)
    {cs f} (run : Run (launch n width w) ((launch n width w).initial init) cs f) :
    cs.length ≤ n * (n - 1) * 4 := by
  let I := fun s m => Invariant (n := n) init width s ∧ Active s ∧ m = budget s
  have act : Active ((launch n width w).initial init) := by
    intro a v hv
    obtain ⟨x, hx, _⟩ := Option.map_eq_some_iff.mp hv
    exact covered hx
  refine le_trans (run.length_le_of_decreasing I ?_ ⟨initial_inv init w, act, rfl⟩) ?_
  · rintro s m c t ⟨inv, active, rfl⟩ st
    obtain ⟨next, lt⟩ := smaller inv active st
    exact ⟨_, lt, step_inv w inv st, next, rfl⟩
  · have size : (agents n).card ≤ n * (n - 1) := by
      unfold agents
      exact Finset.card_image_le.trans (by simp)
    unfold budget
    rw [show ((launch n width w).initial init).pending = [] from rfl, List.length_nil, Nat.add_zero]
    apply le_trans (b := ∑ _a ∈ agents n, 4)
    · apply Finset.sum_le_sum
      intro a _
      simp only [Launch.initial]
      cases (launch n width w).start a with
      | none => simp [cost]
      | some v => cases v <;> simp [cost]
    · simpa using Nat.mul_le_mul_right 4 size

#axiomsClean covered
#print_trust_assumptions covered
#axiomsClean smaller
#print_trust_assumptions smaller
#axiomsClean run_length_le
#print_trust_assumptions run_length_le

end VeriTile.Bench.T02.RouteB
