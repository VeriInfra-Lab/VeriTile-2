import bench.dist.moe.all_to_all_single_2d.Proofs.StageOrdered

/-! D1 #1472. A staging prefix changes occurrence numbers, including
the tickets stored in outstanding transfers. It has no initiation or
completion and it only signals memory words. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)

def Markers (h : History) : Prop :=
  ∀ x ∈ h, x.event? = none ∨ ∃ a r,
    x.event? = some (a,(book r).release) ∨ x.event? = some (a,(book r).acquire)

theorem markers {p : Params} (rs : List (Fin p.W)) (sms : Nat) :
    Markers (rs.flatMap (rankHistory p sms)) := by
  intro x hx
  obtain ⟨s, _, hs⟩ := List.mem_flatMap.mp hx
  simp only [rankHistory, List.mem_cons] at hs
  rcases hs with rfl | rfl | acq
  · exact .inl rfl
  · exact .inr ⟨_,s,.inl rfl⟩
  obtain ⟨i, _, hi⟩ := List.mem_flatMap.mp acq
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hi
  rcases hi with rfl | rfl
  · exact .inl rfl
  · exact .inr ⟨_,s,.inr rfl⟩

def shiftEvent (n : Nat) : Occurrence → Occurrence
  | .delivered a t j => .delivered a t (n+j)
  | x => x

def shiftTicket (n : Nat) (o : Outstanding) : Outstanding := {o with start := n+o.start}

def shiftChoice (n : Nat) : Choice → Choice
  | .agent a => .agent a
  | .delivery j => .delivery (n+j)

def extend (h : History) (m : Machine) : Machine :=
  { m with history := h ++ m.history.map (shiftEvent h.length)
           pending := m.pending.map (shiftTicket h.length) }

def resume (h : History) (f : Config PC) : Config PC := ⟨extend h f.toMachine,f.pc⟩

variable {h : History}

theorem project (h : History) (m : Machine) :
    (extend h m).trace = h.filterMap Occurrence.event? ++ m.trace := by
  have same : (fun x => (shiftEvent h.length x).event?) = Occurrence.event? := by
    funext x
    cases x <;> rfl
  simp [extend,Machine.trace,List.filterMap_map,same]

theorem flight (pre : Markers h) (m : Machine) (q : Addr) :
    InFlight (extend h m).trace q ↔ InFlight m.trace q := by
  rw [project]
  induction h with
  | nil => simp
  | cons x xs ih =>
    have rest := ih (fun _ hx => pre _ (List.mem_cons_of_mem _ hx))
    rcases pre x List.mem_cons_self with e | ⟨a,r,e|e⟩ <;>
      simpa [List.filterMap_cons,e,InFlight,Transfer.pending,CurrentStreamOrder.Bookkeeping.release,
        CurrentStreamOrder.Bookkeeping.acquire] using rest

theorem counted (pre : Markers h) (m : Machine) (init : Counter → Nat) (c : Counter) :
    (extend h m).count? init c = m.count? init c := by
  cases c with
  | word => rfl
  | _ =>
    simp only [Machine.count?,project]
    induction h with
    | nil => simp
    | cons x xs ih =>
      have rest := ih (fun _ hx => pre _ (List.mem_cons_of_mem _ hx))
      rcases pre x List.mem_cons_self with e | ⟨a,r,e|e⟩ <;>
        simpa [List.filterMap_cons,e,Counter.value,Event.bump?,CurrentStreamOrder.Bookkeeping.release,
          CurrentStreamOrder.Bookkeeping.acquire] using rest

theorem indexed (h : History) (m : Machine) (j : Nat) :
    ((extend h m).history[h.length + j]? >>= Occurrence.event?) =
      (m.history[j]? >>= Occurrence.event?) := by
  rw [extend,List.getElem?_append_right (Nat.le_add_right _ _),Nat.add_sub_cancel_left,
    List.getElem?_map]
  cases m.history[j]? with
  | none => rfl
  | some x => cases x <;> rfl

#axiomsClean markers
/--
info: Trust assumptions used by markers:
  none
-/
#guard_msgs in
#print_trust_assumptions markers

#axiomsClean project
/--
info: Trust assumptions used by project:
  none
-/
#guard_msgs in
#print_trust_assumptions project

#axiomsClean flight
/--
info: Trust assumptions used by flight:
  none
-/
#guard_msgs in
#print_trust_assumptions flight

#axiomsClean counted
/--
info: Trust assumptions used by counted:
  none
-/
#guard_msgs in
#print_trust_assumptions counted

#axiomsClean indexed
/--
info: Trust assumptions used by indexed:
  none
-/
#guard_msgs in
#print_trust_assumptions indexed

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
