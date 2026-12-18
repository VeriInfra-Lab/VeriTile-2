import bench.dist.tutorials.T06.Proofs.Nodes.Firing

/-! #1860. Account for every K12 packet in the symbolic grid. The
permutation invariant applies even while background deliveries interleave.
In a completed run each sender has exactly N−1 deliveries and no pending
packet. This concerns the transfer descriptors, not their memory effect. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Bench.T06.WholeGrid (numReaders)
open private agentEvents AgentPos from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section

def deliveries (a : Agent) (h : History) : List Transfer :=
  h.filterMap fun
    | .delivered b t _ => if b = a then some t else none
    | _ => none

def pendingFor (a : Agent) (os : List Outstanding) : List Transfer :=
  os.filterMap fun o => if o.owner = a then some o.transfer else none

def started : Event → Option Transfer
  | .initiate t => some t
  | _ => none

variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config Nat}

theorem balance
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (a : Agent) :
    List.Perm (pendingFor a f.pending ++ deliveries a f.history)
      ((agentEvents a f.history).filterMap started) := by
  let P (s : Config Nat) := List.Perm (pendingFor a s.pending ++ deliveries a s.history)
    ((agentEvents a s.history).filterMap started)
  have advance {s u : Config Nat} {c : Choice}
      (pos : ∀ b, AgentPos (script N L tma rows cols b) b (agentEvents b s.history) (s.pc b))
      (eq : P s) (move : step (launch N L tma rows cols w) s c u) : P u := by
    unfold P at *
    cases move with
    | segment => simpa [deliveries, agentEvents] using eq
    | @fire b h t k final values atPC _ events =>
      have hp := pos b
      rw [atPC] at hp
      obtain ⟨_, _, _, rfl, rfl, _, _⟩ := hp
      cases events with
      | cons _ _ _ fire rest =>
        cases rest
        cases fire with
        | initiate z d _ =>
          by_cases e : b = a
          · simpa [agentEvents, started, deliveries, pendingFor, e] using
              (eq.cons d).trans (List.perm_append_singleton d _).symm
          · simpa [agentEvents, started, deliveries, pendingFor, e] using eq
        | _ =>
          by_cases e : b = a <;> simpa [agentEvents, started, deliveries, e] using eq
    | @deliver pre post o _ _ pend _ _ _ _ _ _ =>
      rw [pend] at eq
      by_cases e : o.owner = a
      · simp only [pendingFor, deliveries, agentEvents, List.filterMap_append, List.filterMap_cons,
          if_pos e, List.filterMap_nil, List.append_nil, List.append_assoc, List.cons_append] at eq ⊢
        refine List.Perm.trans (List.Perm.append_left _ ?_) eq
        rw [← List.append_assoc]
        exact List.perm_append_singleton _ _
      · simpa [pendingFor, deliveries, agentEvents, e] using eq
  have go {s z : Config Nat} {ys} (r : Run (launch N L tma rows cols w) s ys z)
      (pos : ∀ b, AgentPos (script N L tma rows cols b) b (agentEvents b s.history) (s.pc b))
      (eq : P s) : P z := by
    induction r with
    | nil => exact eq
    | cons first _ ih =>
      exact ih (fun b => keepAgentPos (pos b) first) (advance pos eq first)
  exact go run (run_agentPos (.nil _)) (List.Perm.refl [])

theorem plan_packets (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) :
    (script N L tma rows cols (Nodes.sender r)).filterMap started =
      packets r (rows * cols) := by
  have eq : ∀ ps : List Transfer, (ps.map Event.initiate).filterMap started = ps := by
    intro ps
    induction ps <;> simp_all [started]
  by_cases h : 0 < numReaders tma rows cols
  · rw [script_sender_pos tma rows cols h r, List.filterMap_append, issues, eq]
    exact List.append_nil _
  · rw [script_sender_zero tma rows cols (by omega) r, issues, eq]

theorem packet_mem (r : Fin (N*L)) (size : Nat) (i : Fin (N-1)) :
    Nodes.packet r i size ∈ packets r size :=
  List.mem_map.mpr ⟨i, by simp, rfl⟩

theorem completed_packets
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (done : Complete f) (r : Fin (N*L)) :
    pendingFor (Nodes.sender r) f.pending = [] ∧
    List.Perm (deliveries (Nodes.sender r) f.history) (packets r (rows * cols)) := by
  have he := run_agentPos run (Nodes.sender r)
  rw [done.1] at he
  change agentEvents _ f.history = script N L tma rows cols (Nodes.sender r) at he
  have eq := balance run (Nodes.sender r)
  rw [he, plan_packets] at eq
  cases hp : pendingFor (Nodes.sender r) f.pending with
  | nil => exact ⟨rfl, by simpa [hp] using eq⟩
  | cons d ds =>
    have mem : d ∈ pendingFor (Nodes.sender r) f.pending := by rw [hp]; exact List.mem_cons_self
    have fromPlan := eq.subset (List.mem_append_left _ mem)
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp fromPlan
    obtain ⟨o, ho, hit⟩ := List.mem_filterMap.mp mem
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hit
    have zero := done.2 o ho
    rw [hit.2, packet_completion] at zero
    contradiction

theorem delivered_packet
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (done : Complete f) (r : Fin (N*L)) (a : Fin (N-1)) :
    ∃ i ticket : Nat, f.history[i]? =
      some (.delivered (Nodes.sender r) (Nodes.packet r a (rows * cols)) ticket) := by
  have mem : Nodes.packet r a (rows * cols) ∈ deliveries (Nodes.sender r) f.history :=
    (completed_packets run done r).2.symm.subset (packet_mem r _ a)
  obtain ⟨o, ho, hit⟩ := List.mem_filterMap.mp mem
  cases o with
  | delivered b d ticket =>
    simp only [Option.ite_none_right_eq_some, Option.some.injEq] at hit
    obtain ⟨rfl, rfl⟩ := hit
    obtain ⟨i, hi, he⟩ := List.mem_iff_getElem.mp ho
    exact ⟨i, ticket, by rw [List.getElem?_eq_getElem hi, he]⟩
  | _ => contradiction

end

#axiomsClean balance
/--
info: Trust assumptions used by balance:
  none
-/
#guard_msgs in
#print_trust_assumptions balance

#axiomsClean plan_packets
/--
info: Trust assumptions used by plan_packets:
  none
-/
#guard_msgs in
#print_trust_assumptions plan_packets

#axiomsClean packet_mem
/--
info: Trust assumptions used by packet_mem:
  none
-/
#guard_msgs in
#print_trust_assumptions packet_mem

#axiomsClean completed_packets
/--
info: Trust assumptions used by completed_packets:
  none
-/
#guard_msgs in
#print_trust_assumptions completed_packets

#axiomsClean delivered_packet
/--
info: Trust assumptions used by delivered_packet:
  none
-/
#guard_msgs in
#print_trust_assumptions delivered_packet

end VeriTile.Bench.T06.Nodes.Grid
