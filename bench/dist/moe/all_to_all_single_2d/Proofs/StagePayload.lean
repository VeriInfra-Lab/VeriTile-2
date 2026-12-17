import bench.dist.moe.all_to_all_single_2d.Proofs.StageAllDeliveries

/-! D1 #1472. Frame facts in mixed prefixes and the value carried
by a staged send cell. No global order on ranks is needed. -/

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

open private ordinary from bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkers

private theorem marker_frame (run : Run (prepend p (Grid.launch p sms w))
    ((prepend p (Grid.launch p sms w)).initial init) cs f)
    {a : Agent} {h t k final vs} (pc : f.pc a = some (.waiting h t k))
    (grp : FireGroup (prepend p (Grid.launch p sms w)) a f.toMachine (h :: t) final vs)
    (q : Addr) (mid : ∀ r, q ≠ midMarker r) (own : ∀ r : Fin p.W, q ≠ (book r).word) :
    final.mem.cell q = f.mem.cell q := by
  obtain ⟨rfl,data,kind⟩ := staged_waiting run pc
  cases grp with
  | cons _ _ _ fire tail =>
    cases tail
    rcases kind with (basic | ⟨j,_,eq⟩) | ⟨d,eq⟩
    · cases fire with
      | bump a b old _ =>
        obtain ⟨_,hn⟩ := basic
        simp [bumpMem,hn]
      | discardAdd => simp [ordinary] at basic
      | _ => first | rfl | contradiction
    · obtain ⟨actor,e,v⟩ := h
      dsimp only at data eq
      subst v e
      cases fire with
      | bump _ _ n _ =>
        exact w.read_other _ _ _ (.of .nat (n+1)) (mid j)
    · unfold releaseAt at eq
      cases eq
      cases fire with
      | bump _ _ n _ =>
        exact w.read_other _ _ _ (.of .nat (n+1)) (own d)

/-- An agent step preserves every address away from the four possible
targets: the two marker families, staged sends and compact output. -/
theorem mixed_agent_frame (width : 0 < p.H)
    (run : Run (prepend p (Grid.launch p sms w))
      ((prepend p (Grid.launch p sms w)).initial init) cs f)
    {a : Agent} {g} (mv : step (prepend p (Grid.launch p sms w)) f (.agent a) g)
    (q : Addr) (mid : ∀ r, q ≠ midMarker r) (own : ∀ r : Fin p.W, q ≠ (book r).word)
    (sent : ∀ r : Fin p.W, q ∉ p.stageSendWrites r)
    (out : ∀ d s : Fin p.W, ∀ i < p.count s d, ∀ j < p.H,
      q ≠ outAddr d ((p.recvOffset d s + i) * p.H + j)) :
    g.mem.cell q = f.mem.cell q := by
  cases mv with
  | segment _ code _ _ success =>
    rw [code] at success
    simp only [prepend] at success
    split at success
    · rename_i d _ _
      cases success
      exact p.stageSendState_cell_frame d _ _ (sent d)
    · exact Grid.segment_frame width success q out
  | fire pc _ grp => exact marker_frame run pc grp q mid own

private theorem packet_frame (run : Run (prepend p (Grid.launch p sms w))
    ((prepend p (Grid.launch p sms w)).initial init) cs f)
    {o : Outstanding} {b : Bump} (ho : o ∈ f.pending)
    (bound : o.transfer.completion = some b) (old : Nat) (q : Addr)
    (ne : ∀ s d : Fin p.W, ∀ k, q ≠ p.recvCell s d k) :
    (deliverMemory w f.toMachine o b old).cell q = f.mem.cell q := by
  obtain ⟨src,_,dst,_,tr⟩ := staged_pending_route run o ho
  rw [delivery_copy tr (staged_values run o ho) bound]
  exact deliverMemory_sendTransfer_frame p w _ src dst _ _ (fun j _ => ne src dst j)

def stagedAt (p : Params) (s : Fin p.W) : Occurrence :=
  .segment (copyAgentOf s) (p.stageSendReads s "input_tensor") (p.stageSendWrites s)

/-- A base-grid segment of the copy role cannot be mistaken for staging
a particular live word, even when the input payload has empty splits. -/
private theorem not_base {a : Agent} {pc : PC} {s : Fin p.W} (m : DistState)
    {k : Nat} (lt : k < p.totalSend s * p.H)
    (seg : Segment) (eq : seg = ((Grid.launch p sms w).program a).segment pc) :
    stagedAt p s ≠ .segment a (seg.reads m) (seg.writes m) := by
  intro same
  unfold stagedAt at same
  obtain ⟨rfl,_,writes⟩ := Occurrence.segment.inj same
  have mem : sendAddr s k ∈ seg.writes m := by rw [← writes]; exact ⟨k,lt,rfl⟩
  rw [eq] at mem
  simp only [Grid.launch,Grid.withRoutes,Grid.program,roleOf_copy,launch_program_copy] at mem
  cases pc <;> try exact mem
  obtain ⟨_,_,_,_,_,bad⟩ := mem
  have := congrArg Addr.region bad
  simp [sendAddr,regAddr] at this

theorem mixed_send_value (width : 0 < p.H) (run : Run (prepend p (Grid.launch p sms w))
    ((prepend p (Grid.launch p sms w)).initial init) cs f)
    (s : Fin p.W) (k : Nat) (lt : k < p.totalSend s * p.H)
    (staged : stagedAt p s ∈ f.history) :
    f.mem.cell (sendAddr s k) = init.cell (regAddr s "input_tensor" k) := by
  let l := prepend p (Grid.launch p sms w)
  let q := regAddr s "input_tensor" k
  let ok (u : Config PC) := u.mem.cell q = init.cell q ∧
    (stagedAt p s ∈ u.history → u.mem.cell (sendAddr s k) = init.cell q)
  have one {u v c xs} (past : Run l (l.initial init) xs u) (mv : step l u c v)
      (old : ok u) : ok v := by
    constructor
    · refine Eq.trans ?_ old.1
      cases c with
      | agent a =>
        apply mixed_agent_frame width past mv q
        · simp [q,regAddr,midMarker]
        · simp [q,regAddr,book]
        · simp [q,regAddr,Params.stageSendWrites,sendAddr]
        · simp [q,regAddr,outAddr]
      | delivery tk =>
        cases mv with
        | @deliver _ _ o _ _ pend bound =>
          exact packet_frame past (o := o) (by simp [pend]) bound _ q (by
            simp [q,regAddr,Params.recvCell,recvAddr])
    · intro hit
      cases mv with
      | @segment a pc seg m _ code _ _ success =>
        change stagedAt p s ∈ u.history ++ [.segment a (seg.reads u.mem) (seg.writes u.mem)] at hit
        simp only [l,prepend] at code
        split at code
        · rename_i d role _
          subst seg
          cases success
          by_cases same : s = d
          · subst d
            exact (p.stageSendState_cell_hit s Staging.input_plain _ lt).trans old.1
          · have ne : sendAddr s k ∉ p.stageSendWrites d := by
              simp [Params.stageSendWrites,sendAddr,show s.val ≠ d.val from mt Fin.ext same]
            refine (p.stageSendState_cell_frame d _ _ ne).trans (old.2 ?_)
            rcases List.mem_append.mp hit with prev|last
            · exact prev
            have eq := (Occurrence.segment.inj (List.mem_singleton.mp last)).1
            have := congrArg (roleOf p.W) eq
            rw [roleOf_copy,role] at this
            exact (same (Role.copy.inj (Option.some.inj this))).elim
        · have prev := (List.mem_append.mp hit).resolve_right
            (fun h => not_base u.mem lt seg code (List.mem_singleton.mp h))
          rw [code] at success
          exact (Grid.segment_frame width success (sendAddr s k) (by simp [sendAddr,outAddr])).trans
            (old.2 prev)
      | @fire a h t k' final vs pc _ grp =>
        have same := marker_frame past pc grp (sendAddr s k) (by simp [sendAddr,midMarker])
          (by simp [sendAddr,book])
        obtain ⟨rfl,_,_⟩ := staged_waiting past pc
        cases grp with
        | cons _ _ _ action tail =>
          cases tail
          exact same.trans (old.2 ((List.mem_append.mp hit).resolve_right
            (by simp [stagedAt])))
      | @deliver _ _ o _ n pend bound =>
        have same := packet_frame past (o := o) (by simp [pend]) bound n (sendAddr s k)
          (by simp [sendAddr,Params.recvCell,recvAddr])
        exact same.trans (old.2 ((List.mem_append.mp hit).resolve_right (by simp [stagedAt])))
  have go {u v xs ys} (tail : Run l u ys v) (past : Run l (l.initial init) xs u) :
      ok u → ok v := by
    induction tail generalizing xs with
    | nil => exact id
    | cons st _ ih => exact fun before => ih (append_step past st) (one past st before)
  exact (go run (.nil _) ⟨rfl,fun h => by cases h⟩).2 staged

#axiomsClean marker_frame
/--
info: Trust assumptions used by marker_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_frame

#axiomsClean mixed_agent_frame
/--
info: Trust assumptions used by mixed_agent_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions mixed_agent_frame

#axiomsClean packet_frame
/--
info: Trust assumptions used by packet_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions packet_frame

#axiomsClean not_base
/--
info: Trust assumptions used by not_base:
  none
-/
#guard_msgs in
#print_trust_assumptions not_base

#axiomsClean mixed_send_value
/--
info: Trust assumptions used by mixed_send_value:
  none
-/
#guard_msgs in
#print_trust_assumptions mixed_send_value

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
