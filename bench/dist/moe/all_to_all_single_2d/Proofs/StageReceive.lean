import bench.dist.moe.all_to_all_single_2d.Proofs.StagePayload

/-! D1 #1472. Each word delivered to a slotted receive buffer has
its original input value from then on. No barrier or completion
hypothesis is needed for a route that has already delivered. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)
open HostBarrier (midBook midMarker)

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule}
  {f : Config PC}

open private staged_values from bench.dist.moe.all_to_all_single_2d.Proofs.StageReleaseOrder
open private append_step from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers
open private delivery_copy agent_deliveries from bench.dist.moe.all_to_all_single_2d.Proofs.GridReceive
open private deliverMemory bumpMem from VeriTile.Dist.Exec

open Grid (transfer deliveries transfer_route_of_dst)

private theorem sent_before_delivery (width : 0 < p.H)
    (pre : Run (prepend p (Grid.launch p sms w))
      ((prepend p (Grid.launch p sms w)).initial init) cs f)
    {ys g} (post : Run (prepend p (Grid.launch p sms w))
      ((prepend p (Grid.launch p sms w)).initial init) ys g)
    (s i d : Fin p.W) (issue : Nat)
    (hist : g.history = f.history ++ [.delivered (sendAgentOf s i) (transfer p s i d) issue])
    (fresh : (init.cell (book s).word).readAs .nat = some 0)
    (k : Nat) (hk : k < p.count s d * p.H) :
    f.mem.cell (p.sendCell s d k) =
      init.cell (regAddr s "input_tensor" (p.sendOffset s d * p.H + k)) := by
  have last : g.history[f.history.length]? =
      some (.delivered (sendAgentOf s i) (transfer p s i d) issue) := by rw [hist]; simp
  obtain ⟨stage,rel,acq,cuts⟩ :=
    staged_delivery_cuts (s := s) (pid := i) post last fresh
  obtain ⟨_,_,_,_⟩ := cuts.sequence
  have early : stage < f.history.length := by omega
  have seen := cuts.staged
  rw [hist,List.getElem?_append_left early] at seen
  have le := Nat.mul_le_mul_right p.H (p.sendOffset_add_le_totalSend s d)
  rw [Nat.add_mul] at le
  exact mixed_send_value width pre s (p.sendOffset s d * p.H + k) (by omega)
    (List.mem_of_getElem? seen)

/-- Any mixed prefix, including one with other input copies outstanding.
Only the source rank's marker is required to be initially clear. -/
theorem mixed_recv_value (cap : p.FitsCapacity) (width : 0 < p.H)
    (run : Run (prepend p (Grid.launch p sms w))
      ((prepend p (Grid.launch p sms w)).initial init) cs f)
    (s d i : Fin p.W) (fresh : (init.cell (book s).word).readAs .nat = some 0)
    (hit : transfer p s i d ∈ deliveries (sendAgentOf s i) f.history)
    (k : Nat) (hk : k < p.count s d * p.H) :
    f.mem.cell (p.recvCell s d k) =
      init.cell (regAddr s "input_tensor" (p.sendOffset s d * p.H + k)) := by
  let l := prepend p (Grid.launch p sms w)
  let correct (u : Config PC) := transfer p s i d ∈ deliveries (sendAgentOf s i) u.history →
    u.mem.cell (p.recvCell s d k) =
      init.cell (regAddr s "input_tensor" (p.sendOffset s d * p.H + k))
  have one {u v c xs} (pre : Run l (l.initial init) xs u) (mv : step l u c v)
      (before : correct u) : correct v := by
    intro member
    have post := append_step pre mv
    cases c with
    | agent a =>
      rw [agent_deliveries mv] at member
      refine Eq.trans ?_ (before member)
      apply mixed_agent_frame width pre mv
      · simp [Params.recvCell,recvAddr,midMarker]
      · simp [Params.recvCell,recvAddr,book]
      · simp [Params.recvCell,recvAddr,Params.stageSendWrites,sendAddr]
      · simp [Params.recvCell,recvAddr,outAddr]
    | delivery tk =>
      cases mv with
      | @deliver front back o b old pending bound =>
        have ho : o ∈ u.pending := by simp [pending]
        obtain ⟨src,pid,dst,owner,route⟩ := staged_pending_route pre o ho
        change (deliverMemory w u.toMachine o b old).cell (p.recvCell s d k) = _
        rw [delivery_copy route (staged_values pre o ho) bound]
        have here : p.recvCell s d k ∈ (transfer p s i d).dst :=
          List.mem_map_of_mem (f := p.recvCell s d) (List.mem_range.mpr hk)
        by_cases touched : p.recvCell s d k ∈ (transfer p src pid dst).dst
        · obtain ⟨rfl,rfl⟩ := transfer_route_of_dst cap here touched
          rw [deliverMemory_sendTransfer_hit p cap width _ _ _ _ _ _ hk]
          exact sent_before_delivery width pre post s pid d o.start
            (by dsimp only; rw [owner,route]) fresh k hk
        · have away : ∀ j < p.count src dst * p.H, p.recvCell s d k ≠ p.recvCell src dst j := by
            intro j hj eq
            apply touched
            rw [eq]
            exact List.mem_map_of_mem (f := p.recvCell src dst) (List.mem_range.mpr hj)
          rw [deliverMemory_sendTransfer_frame p _ _ _ _ _ _ away]
          apply before
          simp only [deliveries, List.filterMap_append, List.mem_append] at member
          rcases member with earlier | last
          · exact earlier
          by_cases own : o.owner = sendAgentOf s i <;> simp [own] at last
          rw [last, route] at here
          exact (touched here).elim
  have go {u v xs ys} (tail : Run l u ys v) (pre : Run l (l.initial init) xs u) :
      correct u → correct v := by
    induction tail generalizing xs with
    | nil => exact id
    | cons st _ ih => exact fun before => ih (append_step pre st) (one pre st before)
  exact go run (.nil _) (by simp [correct, Launch.initial, deliveries]) hit

/-- The source-indexed version uses the compiled sender's route table
and the actual delivery occurrence, irrespective of other ranks' PCs. -/
theorem compiled_recv_value (pos : 0 < sms) (small : p.W ≤ 2^31)
    (fit : ∀ s, p.totalSend s < 2^31) (ok : Sender.Ready p sms)
    (cap : p.FitsCapacity) (width : 0 < p.H)
    (run : Run (prepend p (Sender.launch p sms w ok))
      ((prepend p (Sender.launch p sms w ok)).initial init) cs f)
    (s d i : Fin p.W) (fresh : (init.cell (book s).word).readAs .nat = some 0)
    {issue delivery : Nat}
    (hit : f.history[delivery]? = some (.delivered (sendAgentOf s i) (transfer p s i d) issue)) :
    ∀ k < p.count s d * p.H, f.mem.cell (p.recvCell s d k) =
      init.cell (regAddr s "input_tensor" (p.sendOffset s d * p.H + k)) := by
  rw [Sender.launch_all p sms w pos small fit ok] at run
  apply mixed_recv_value cap width run s d i fresh
  exact List.mem_filterMap.mpr ⟨_, List.mem_of_getElem? hit, by simp⟩

#axiomsClean compiled_recv_value
/--
info: Trust assumptions used by compiled_recv_value:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled_recv_value

#axiomsClean sent_before_delivery
/--
info: Trust assumptions used by sent_before_delivery:
  none
-/
#guard_msgs in
#print_trust_assumptions sent_before_delivery

#axiomsClean mixed_recv_value
/--
info: Trust assumptions used by mixed_recv_value:
  none
-/
#guard_msgs in
#print_trust_assumptions mixed_recv_value

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
