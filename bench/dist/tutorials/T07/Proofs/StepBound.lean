import VeriTile.Dist.FiniteRuns
import bench.dist.tutorials.T07.Proofs.AllSchedules

/-! #1786. Upper bound on choices in the signed K17/K18 whole launch.
The charge follows each actual cursor. Initiating a transfer moves one
unit to the delivery engine. Firing a wait consumes one choice independently
of how long it was disabled or which value its continuation receives. -/

namespace VeriTile.Bench.T07.AllSchedules.GlobalShape
open VeriTile.Dist
open private classifyAgent_eq_k18 classifyAgent_eq_k17 classifyAgent_eq_intra
  classifyAgent_eq_relayWait classifyAgent_eq_relayPut from bench.dist.tutorials.T07.Proofs.AllSchedules

noncomputable section
variable (g : GlobalShape)

/-- All possible actors. The classifier gives unused slots zero cost. -/
def schedulerSlots : List Agent :=
  (List.finRange g.w).flatMap fun r =>
    (List.finRange (g.n - 1)).map (g.k18Agent r) ++
    (List.finRange g.activeCtas).map (g.k17Agent r) ++
    (List.finRange g.w).map (g.intraAgent r) ++
    (List.finRange g.w).map (g.relayWaitAgent r) ++
    (List.finRange g.w).map (g.relayPutAgent r)

/-- A direct sender or K18 CTA pays three agent choices and one delivery.
A relay pair pays five waiter choices and five putter choices plus one
delivery. A consumer waits at most once per rank on each persistent turn. -/
def schedulerAllowance (a : Agent) : Nat :=
  match g.classifyAgent a with
  | .k18 .. | .intra .. => 4
  | .relayWait .. => 5
  | .relayPut .. => 6
  | .k17 dst pid => 2 * ((g.shape dst).ctaTurns pid * g.w) + 1
  | .idle => 0

private def turns (a : Agent) : Nat :=
  match g.classifyAgent a with
  | .k17 dst pid => (g.shape dst).ctaTurns pid
  | _ => 0

private def waitsLeft (width count turn q : Nat) :=
  (count - (turn + 1)) * width + (width - (q + 1))

private def pcCost (width count : Nat) : T07PC → Nat
  | .k18Start | .intraStart | .relayPut => 4
  | .relayWait => 5
  | .relayMark => 3
  | .relayPutWait => 6
  | .k17Start => 2 * (count * width) + 1
  | .k17Wait turn q _ => 2 * waitsLeft width count turn q + 1
  | _ => 1

private def delivery : Event → Nat
  | .initiate _ => 1
  | _ => 0

private def cost (width count : Nat) : Option (Cursor T07PC) → Nat
  | none => 0
  | some (.ready p) => pcCost width count p
  | some (.waiting h _ k) => pcCost width count (k []) + delivery h.event + 1

private def valid (width count : Nat) : Option (Cursor T07PC) → Prop
  | some (.waiting _ t k) => t = [] ∧ ∀ vs, pcCost width count (k vs) = pcCost width count (k [])
  | _ => True

private def tracked (s : Config T07PC) : Prop :=
  ∀ a, s.pc a ≠ none → a ∈ g.schedulerSlots ∧ valid g.w (turns g a) (s.pc a)

private def balance (s : Config T07PC) :=
  (g.schedulerSlots.map (fun a => cost g.w (turns g a) (s.pc a))).sum + s.pending.length

private theorem initial_cost (cw : CellWrites) (mem : DistState) :
    g.tracked ((g.t07Launch cw).initial mem) ∧
    g.balance ((g.t07Launch cw).initial mem) = (g.schedulerSlots.map g.schedulerAllowance).sum := by
  constructor
  · intro a active
    simp only [Launch.initial,t07Launch] at active ⊢
    cases cls : g.classifyAgent a <;> rw [cls] at active
    case idle => exact (active rfl).elim
    case k18 r i =>
      rw [classifyAgent_eq_k18 g cls]
      exact ⟨List.mem_flatMap.mpr ⟨r,by simp,by simp⟩,trivial⟩
    case k17 r pid =>
      rw [classifyAgent_eq_k17 g cls]
      exact ⟨List.mem_flatMap.mpr ⟨r,by simp,by simp⟩,trivial⟩
    case intra r d hn he =>
      rw [classifyAgent_eq_intra g cls]
      exact ⟨List.mem_flatMap.mpr ⟨r,by simp,by simp⟩,trivial⟩
    case relayWait r d hn hl =>
      rw [classifyAgent_eq_relayWait g cls]
      exact ⟨List.mem_flatMap.mpr ⟨r,by simp,by simp⟩,trivial⟩
    case relayPut r d hn hl =>
      rw [classifyAgent_eq_relayPut g cls]
      exact ⟨List.mem_flatMap.mpr ⟨r,by simp,by simp⟩,trivial⟩
  · unfold balance
    rw [show ((g.t07Launch cw).initial mem).pending.length = 0 from rfl,Nat.add_zero]
    apply congrArg List.sum
    apply List.map_congr_left
    intro a _
    simp only [schedulerAllowance,Launch.initial,t07Launch,turns]
    cases g.classifyAgent a <;> rfl

private def decreases (width count : Nat) (pc : T07PC) (next : Next T07PC) : Prop :=
  valid width count next.cursor ∧ cost width count next.cursor < pcCost width count pc

private theorem finish (width count : Nat) (pc : T07PC) :
    decreases width count pc .finish := by
  refine ⟨trivial,?_⟩
  change 0 < pcCost _ _ _
  cases pc <;> simp [pcCost]

private theorem later_turn {count turn : Nat} (later : turn + 1 < count)
    (q next : Nat) : waitsLeft g.w count (turn+1) next < waitsLeft g.w count turn q := by
  have e : count - (turn + 1) = count - (turn + 1 + 1) + 1 := by omega
  unfold waitsLeft
  rw [e,Nat.succ_mul]
  have := g.posW
  omega

private theorem k17_decreases (dst : Fin g.w) (pid : Fin g.activeCtas)
    (pc : T07PC) (mem : DistState) :
    decreases g.w ((g.shape dst).ctaTurns pid) pc ((g.k17Program dst pid).next pc mem) := by
  cases pc <;> try exact finish ..
  case k17Start =>
    simp only [k17Program]
    split
    · refine ⟨⟨rfl,fun _ => rfl⟩,?_⟩
      have pos := (g.shape dst).ctaTurns_pos pid.isLt
      have width := g.posW
      have bound : ((g.shape dst).ctaTurns pid - (0 + 1)) * g.w + g.w =
          (g.shape dst).ctaTurns pid * g.w := by
        rw [← Nat.succ_mul]
        exact congrArg (· * g.w) (by omega)
      simp only [Next.cursor,cost,pcCost,waitsLeft,PersistentTurns.Shape.waitEvent,delivery]
      omega
    · exact finish ..
  case k17Wait turn q ret =>
    simp only [k17Program]
    split
    · rename_i guard
      split
      · rename_i another
        refine ⟨⟨rfl,fun _ => rfl⟩,?_⟩
        have cov := (g.shape dst).tile_coverage
          ((g.shape dst).tile_lt_total pid.isLt guard.1)
        have inRange : q + 1 < g.w := lt_of_le_of_lt another cov.2.2.2.2.2.1
        simp only [Next.cursor,cost,pcCost,waitsLeft,PersistentTurns.Shape.waitEvent,delivery]
        omega
      · split
        · rename_i later
          refine ⟨⟨rfl,fun _ => rfl⟩,?_⟩
          have := g.later_turn later q
            ((g.shape dst).rankBeg ((g.shape dst).tileId pid (turn + 1)))
          simp only [Next.cursor,cost,pcCost,PersistentTurns.Shape.waitEvent,delivery]
          omega
        · exact finish ..
    · exact finish ..

private theorem segment_decreases (cw : CellWrites) (a : Agent) (pc : T07PC) (mem : DistState) :
    decreases g.w (turns g a) pc (((g.t07Launch cw).program a).next pc mem) := by
  simp only [turns,t07Launch]
  cases g.classifyAgent a
  case k17 dst pid => exact g.k17_decreases dst pid pc mem
  all_goals
    cases pc <;> first | exact finish .. | exact ⟨⟨rfl,fun _ => rfl⟩,Nat.lt_succ_self _⟩

private theorem fire_pending {cw : CellWrites} {a h m final vs}
    (fire : FireGroup (g.t07Launch cw) a m [h] final vs) :
    final.pending.length = m.pending.length + delivery h.event := by
  cases fire with
  | cons _ _ _ one tail =>
    cases tail
    cases one <;> rfl

private theorem replace_slot {s f : Config T07PC} (hs : g.tracked s) (a : Agent)
    (active : s.pc a ≠ none)
    (frame : ∀ b, b ≠ a → f.pc b = s.pc b)
    (ok : valid g.w (turns g a) (f.pc a))
    (less : cost g.w (turns g a) (f.pc a) + f.pending.length <
      cost g.w (turns g a) (s.pc a) + s.pending.length)
    (pending : s.pending.length ≤ f.pending.length) :
    g.tracked f ∧ g.balance f < g.balance s := by
  constructor
  · intro b live
    by_cases e : b = a
    · subst b; exact ⟨(hs a active).1,ok⟩
    rw [frame b e] at live ⊢
    exact hs b live
  · let fee (z : Config T07PC) (b : Agent) := cost g.w (turns g b) (z.pc b)
    have sub (xs : List Agent) : (xs.map (fee f)).sum ≤ (xs.map (fee s)).sum := by
      induction xs with
      | nil => exact le_rfl
      | cons b t ih =>
        simp only [List.map_cons,List.sum_cons]
        refine Nat.add_le_add ?_ ih
        unfold fee
        by_cases e : b = a
        · subst b; omega
        rw [frame b e]
    obtain ⟨xs,ys,split⟩ := List.append_of_mem (hs a active).1
    change (g.schedulerSlots.map (fee f)).sum + f.pending.length <
      (g.schedulerSlots.map (fee s)).sum + s.pending.length
    rw [split,List.map_append,List.map_append,List.sum_append,List.sum_append,
      List.map_cons,List.map_cons,List.sum_cons,List.sum_cons]
    change fee f a + f.pending.length < fee s a + s.pending.length at less
    have hx := sub xs
    have hy := sub ys
    omega

private theorem step_decreases {cw : CellWrites} {s f : Config T07PC} {ch}
    (hs : g.tracked s) (st : step (g.t07Launch cw) s ch f) :
    g.tracked f ∧ g.balance f < g.balance s := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    obtain ⟨ok,lt⟩ := g.segment_decreases cw a pc s.mem
    apply g.replace_slot hs a (by simp [atPC])
    · exact fun b e => Function.update_of_ne e _ _
    · simp only [Function.update_self]; exact ok
    · simp only [Function.update_self,atPC]
      exact Nat.add_lt_add_right lt _
    · exact le_rfl
  | @fire a h t k final values atPC owned events =>
    have prev := (hs a (by simp [atPC])).2
    rw [atPC] at prev
    obtain ⟨rfl,same⟩ := prev
    have len := g.fire_pending events
    apply g.replace_slot hs a (by simp [atPC])
    · exact fun b e => Function.update_of_ne e _ _
    · simp only [Function.update_self]; trivial
    · simp only [Function.update_self,atPC,cost,same,len]
      omega
    · simp only [len]; exact Nat.le_add_right _ _
  | @deliver pre post o b old outstanding _ _ _ _ _ _ =>
    refine ⟨hs,?_⟩
    simp [balance,outstanding]

/-- Every prefix of the signed whole launch is bounded by the finite sum
of the K17 and communication budgets. This bound needs neither initial
data nor an assumption about the relative scheduling of stream agents. -/
theorem t07_steps {cw : CellWrites} {init : DistState} {cs f}
    (run : Run (g.t07Launch cw) ((g.t07Launch cw).initial init) cs f) :
    cs.length ≤ (g.schedulerSlots.map g.schedulerAllowance).sum := by
  refine Run.length_le_of_decreasing (fun z b => g.tracked z ∧ g.balance z = b) ?_
    run (g.initial_cost cw init)
  rintro s _ c t ⟨hs,rfl⟩ st
  obtain ⟨ht,lt⟩ := g.step_decreases hs st
  exact ⟨_,lt,ht,rfl⟩

#axiomsClean initial_cost
#print_trust_assumptions initial_cost
#axiomsClean finish
#print_trust_assumptions finish
#axiomsClean later_turn
#print_trust_assumptions later_turn
#axiomsClean k17_decreases
#print_trust_assumptions k17_decreases
#axiomsClean segment_decreases
#print_trust_assumptions segment_decreases
#axiomsClean fire_pending
#print_trust_assumptions fire_pending
#axiomsClean replace_slot
#print_trust_assumptions replace_slot
#axiomsClean step_decreases
#print_trust_assumptions step_decreases
#axiomsClean t07_steps
#print_trust_assumptions t07_steps

end
end VeriTile.Bench.T07.AllSchedules.GlobalShape
