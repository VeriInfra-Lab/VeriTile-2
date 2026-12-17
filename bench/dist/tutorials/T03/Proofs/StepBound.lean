import VeriTile.Dist.FiniteRuns
import bench.dist.tutorials.T03.Proofs.K3Grid
import bench.dist.tutorials.T03.Proofs.K4Grid

/-! #1786. Scheduler-choice bounds for the four-rank T03 single-round scripts.
Each emission consumes a segment and a firing group. An initiation also
reserves one delivery, whether blocking or NBI. Each actor finishes with
one final segment. These bounds apply even to incomplete prefixes. -/

namespace VeriTile.Bench.T03
open VeriTile.Dist
noncomputable section

namespace StepBound

private def delivery : Event → Nat
  | .initiate _ => 1
  | _ => 0

/-- A local budget pays for every possible continuation. Its delivery credit
moves to the pending list on initiation, and is spent by a delivery step. -/
private inductive Fuel (l : Launch Nat) (a : Agent) : Option (Cursor Nat) → Nat → Prop
  | done : Fuel l a none 0
  | segment {pc n} (next : ∀ m, Fuel l a ((l.program a).next pc m).cursor n) :
      Fuel l a (some (.ready pc)) (n + 1)
  | fire {h : Emission} {k n} (next : ∀ vs, Fuel l a (some (.ready (k vs))) n) :
      Fuel l a (some (.waiting h [] k)) (n + delivery h.event + 1)

private abbrev Credits := List (Agent × Nat)
private def total (b : Credits) := (b.map Prod.snd).sum

private def Covers (l : Launch Nat) (s : Config Nat) (b : Credits) : Prop :=
  ∀ a pc, s.pc a = some pc → ∃ n, (a,n) ∈ b ∧ Fuel l a (some pc) n

private def Budget (l : Launch Nat) (s : Config Nat) (n : Nat) : Prop :=
  ∃ b, Covers l s b ∧ n = total b + s.pending.length

private theorem spend {l : Launch Nat} {s : Config Nat} {b : Credits} {a : Agent}
    (old : Covers l s b) {n} (mem : (a,n) ∈ b)
    {t : Config Nat} {m} (here : Fuel l a (t.pc a) m)
    (other : ∀ x, x ≠ a → t.pc x = s.pc x)
    (lt : m + t.pending.length < n + s.pending.length) :
    ∃ k < total b + s.pending.length, Budget l t k := by
  obtain ⟨pre, post, rfl⟩ := List.append_of_mem mem
  refine ⟨_, ?_, pre ++ (a,m) :: post, ?_, rfl⟩
  · simp only [total, List.map_append, List.map_cons, List.sum_append, List.sum_cons]
    omega
  intro x pc eq
  by_cases same : x = a
  · subst x
    rw [eq] at here
    exact ⟨m, List.mem_append_right _ (.head _), here⟩
  rw [other x same] at eq
  obtain ⟨k,hk,hfuel⟩ := old x pc eq
  exact ⟨k, by simpa [same] using hk, hfuel⟩

private theorem debit {l : Launch Nat} {s : Machine} {x mem pending v}
    (fire : Fire l s x mem pending v) :
    pending.length = s.pending.length + delivery x.event := by
  cases fire <;> rfl

private theorem decreases {l : Launch Nat} {s n c t}
    (budget : Budget l s n) (move : step l s c t) : ∃ k < n, Budget l t k := by
  obtain ⟨b, cov, rfl⟩ := budget
  cases move with
  | @segment a pc seg mem atPC _ _ _ _ =>
    obtain ⟨_, h, fuel⟩ := cov a _ atPC
    cases fuel with
    | segment next =>
      apply spend cov h
      · simp only [Function.update_self]
        exact next s.mem
      · intro x hx
        exact Function.update_of_ne hx _ _
      · exact Nat.add_lt_add_right (Nat.lt_succ_self _) _
  | @fire a x xs k final values atPC _ events =>
    obtain ⟨_, h, fuel⟩ := cov a _ atPC
    cases fuel with
    | @fire _ _ m next =>
      cases events with
      | cons _ _ _ fire rest =>
        cases rest
        apply spend cov h
        · simp only [Function.update_self]
          exact next _
        · intro y hy
          exact Function.update_of_ne hy _ _
        · have hd := debit fire
          dsimp only
          omega
  | @deliver pre post o _ _ eq _ _ _ _ _ _ =>
    refine ⟨_, ?_, b, cov, rfl⟩
    simp only [eq, List.length_append, List.length_cons]
    omega

private def cost : List Emission → Nat
  | [] => 1
  | e :: rest => cost rest + delivery e.event + 1 + 1

private theorem script (l : Launch Nat) (a : Agent) (es : List Emission) (pc : Nat)
    (shape : ∀ i m, (l.program a).next (pc + i) m =
      match es[i]? with
      | some e => .emitGroup e [] (fun _ => pc + i + 1)
      | none => .finish) :
    Fuel l a (some (.ready pc)) (cost es) := by
  induction es generalizing pc with
  | nil =>
    apply Fuel.segment
    intro m
    rw [show (l.program a).next pc m = .finish from shape 0 m]
    exact .done
  | cons e rest ih =>
    apply Fuel.segment
    intro m
    rw [show (l.program a).next pc m = .emitGroup e [] (fun _ => pc + 1) from shape 0 m]
    apply Fuel.fire
    intro vs
    apply ih
    intro i mem
    simpa [Nat.add_assoc, Nat.add_comm 1] using shape (i + 1) mem

private def laneCost (r : Fin 4) (t : Nat) : Nat :=
  if t < 4 ∧ t ≠ r.val then 7 else 5

private def lanes (lane : Fin 4 → Nat → Agent) (T : Nat) : Credits :=
  (List.range T).flatMap fun t =>
    (List.finRange 4).map fun r => (lane r t, laneCost r t)

private theorem lane_mem {T t : Nat} (lane : Fin 4 → Nat → Agent) (r : Fin 4) (ht : t < T) :
    (lane r t, laneCost r t) ∈ lanes lane T :=
  List.mem_flatMap.mpr ⟨t, List.mem_range.mpr ht, List.mem_map.mpr ⟨r, List.mem_finRange _, rfl⟩⟩

private theorem lanes_total (lane : Fin 4 → Nat → Agent) {T : Nat} (hT : 4 ≤ T) :
    total (lanes lane T) = 20 * T + 24 := by
  induction T, hT using Nat.le_induction with
  | base =>
    simp only [lanes, total, List.map_flatMap, List.map_map, Function.comp_def]
    decide
  | succ T hT ih =>
    have not_poll : ∀ r, laneCost r T = 5 := by simp [laneCost, Nat.not_lt.mpr hT]
    have add : total (lanes lane (T + 1)) = total (lanes lane T) + 20 := by
      simp only [lanes, List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil,
        total, List.map_append, List.sum_append, List.map_map, Function.comp_def, not_poll]
      rfl
    omega

/-- Each of the four ranks has a waiting parent and three senders. In K4
the diagonal sender runs the four-emission relay script. -/
private def ctas (diagonal : Nat) : Credits :=
  (List.finRange 4).flatMap fun r =>
    [(K4Grid.waitCta r, 5), (K4Grid.nbiCta r, 4), (K4Grid.directCta r, 4),
     (K4Grid.relayCta r, diagonal)]

private theorem bound {l : Launch Nat} {init : DistState} {T : Nat} (hT : 4 ≤ T)
    (diagonal base : Nat) (fixed : total (ctas diagonal) + 24 = base)
    (start : Covers l (l.initial init) (ctas diagonal ++ lanes K4Grid.waitLane T))
    {cs f} (run : Run l (l.initial init) cs f) : cs.length ≤ base + 20 * T := by
  apply Run.length_le_of_decreasing (Budget l) decreases run
  refine ⟨_, start, ?_⟩
  have hl := lanes_total K4Grid.waitLane hT
  rw [show ∀ x y, total (x ++ y) = total x + total y from
    by intros; simp [total], hl]
  simp only [Launch.initial, List.length_nil]
  omega

#axiomsClean spend
#print_trust_assumptions spend
#axiomsClean debit
#print_trust_assumptions debit
#axiomsClean decreases
#print_trust_assumptions decreases
#axiomsClean script
#print_trust_assumptions script
#axiomsClean lane_mem
#print_trust_assumptions lane_mem
#axiomsClean lanes_total
#print_trust_assumptions lanes_total
#axiomsClean bound
#print_trust_assumptions bound

end StepBound

open StepBound

namespace K3Grid
open private k3Role_of_some from bench.dist.tutorials.T03.Proofs.K3Grid

/-- K3 single round. Each rank has a five-step parent, three four-step
senders and T lanes at five steps each plus two extra steps per peer poll. -/
theorem k3_step_bound (T : Nat) (hT : 4 ≤ T) (reach : ShmemReach)
    (w : CellWrites) (init : DistState) {cs f}
    (run : Run (k3Launch T reach w) ((k3Launch T reach w).initial init) cs f) :
    cs.length ≤ 92 + 20 * T := by
  refine bound hT 4 92 (by decide) ?_ run
  intro a pc active
  simp only [Launch.initial, k3Launch] at active
  cases ha : k3Events T a with
  | none => simp [ha] at active
  | some evs =>
    simp [ha] at active
    subst pc
    let es := evs.map fun e => (⟨a, e, .noValue⟩ : Emission)
    refine ⟨cost es, ?_, script _ _ es 0 ?_⟩
    · dsimp only [es]
      cases k3Role_of_some ha with
      | parent r =>
        exact List.mem_append_left _ (List.mem_flatMap.mpr
          ⟨r, List.mem_finRange _, .head _⟩)
      | sender r d ne =>
        apply List.mem_append_left
        refine List.mem_flatMap.mpr ⟨r, List.mem_finRange _, ?_⟩
        rcases K4Grid.peer_cases r d ne.symm with rfl | rfl | rfl
        · exact .tail _ (.head _)
        · exact .tail _ (.tail _ (.head _))
        · exact .tail _ (.tail _ (.tail _ (.head _)))
      | lane r t ht =>
        apply List.mem_append_right
        have hc : cost ((k3LaneEvents r t).map fun e => (⟨waitLane r t, e, .noValue⟩ : Emission)) =
            laneCost r t := by
          unfold k3LaneEvents laneCost
          split_ifs <;> rfl
        rw [hc]
        exact lane_mem _ r ht
    · intro i m
      simp only [k3Launch, ha, es, Nat.zero_add, Option.bind_some, List.getElem?_map]
      cases evs[i]? <;> rfl

#axiomsClean k3_step_bound
#print_trust_assumptions k3_step_bound
end K3Grid

namespace K4Grid
open private k4Role_of_some from bench.dist.tutorials.T03.Proofs.K4Grid

/-- K4 single round. Four ten-step relay CTAs replace four four-step
senders. The thread-0 wait and both CTA phase events each fire separately. -/
theorem k4_step_bound (T : Nat) (hT : 4 ≤ T) (reach : ShmemReach)
    (w : CellWrites) (init : DistState) {cs f}
    (run : Run (k4Launch T reach w) ((k4Launch T reach w).initial init) cs f) :
    cs.length ≤ 116 + 20 * T := by
  refine bound hT 10 116 (by decide) ?_ run
  intro a pc active
  simp only [Launch.initial, k4Launch] at active
  cases ha : k4Emissions T a with
  | none => simp [ha] at active
  | some es =>
    simp [ha] at active
    subst pc
    refine ⟨cost es, ?_, script _ _ es 0 ?_⟩
    · cases k4Role_of_some ha with
      | parent r =>
        exact List.mem_append_left _ (List.mem_flatMap.mpr
          ⟨r, List.mem_finRange _, .head _⟩)
      | nbi r =>
        exact List.mem_append_left _ (List.mem_flatMap.mpr
          ⟨r, List.mem_finRange _, .tail _ (.head _)⟩)
      | direct r =>
        exact List.mem_append_left _ (List.mem_flatMap.mpr
          ⟨r, List.mem_finRange _, .tail _ (.tail _ (.head _))⟩)
      | relay r =>
        exact List.mem_append_left _ (List.mem_flatMap.mpr
          ⟨r, List.mem_finRange _, .tail _ (.tail _ (.tail _ (.head _)))⟩)
      | lane r t ht =>
        apply List.mem_append_right
        have hc : cost (k4LaneEmissions r t) = laneCost r t := by
          unfold k4LaneEmissions k4LaneEvents laneCost
          split_ifs <;> rfl
        rw [hc]
        exact lane_mem _ r ht
    · intro i m
      simp only [k4Launch, ha, Nat.zero_add, Option.bind_some]
      cases es[i]? <;> rfl

#axiomsClean k4_step_bound
#print_trust_assumptions k4_step_bound
end K4Grid

end
end VeriTile.Bench.T03
