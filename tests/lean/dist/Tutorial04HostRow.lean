import bench.dist.tutorials.T04.Proofs.HostRowQuiet
import VeriTile.Staging.Dist.TritonDistProgram
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.Tutorial04HostRow
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T04
open HostRow
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private submitted ticket from bench.dist.tutorials.T04.Proofs.HostRow
open private atRank from bench.dist.tutorials.T04.Proofs.RepairedSource
noncomputable section

/-- Seed the PE's source region from the compiled K6 copy loop. Give its peer
a distinct BF16 fill so that lost transfers and writes past the end are observable. -/
def input (c r : Bool) : DistState :=
  {(DistState.single default) with
    numRanks := 2
    cell := fun p =>
      if p.space = .global (Repaired.rank (HostGeometry.sample c r)) ∧ p.region = "src" then
        (stagedCell c r p.offset).getD (.of .bf16 (some 31))
      else .of .bf16 (some 7)}

/-- The full source site emits the same CTA-owned initiation and payload
as the first event of the projected issuer, in both source directions. -/
theorem source_emission (c r : Bool) :
    ((HostGeometry.visits c r).bind (·[2]?)).map (·.emission (actor c r)) =
      some ⟨actor c r,.initiate (packet c r),.noValue⟩ := by
  rw [HostGeometry.source_round]
  cases c <;> cases r <;> rfl

/-- The real host-width copy for PE0/PID1 and PE1/PID0 changes both ends
and the second column and leaves the neighboring row's first word at seven. -/
theorem readback (c r : Bool) :
    ∃ f, Run (phase c r putCellWrites) ((phase c r putCellWrites).initial (input c r))
        [.agent (actor c r),.agent (actor c r),.delivery 1] f ∧
      f.mem.cell (dst c r 0) = .of .bf16 (some (if r then (5 : ℝ) else 9)) ∧
      f.mem.cell (dst c r 1) = .of .bf16 (some (if r then (13 : ℝ) else 11)) ∧
      f.mem.cell (dst c r 127) = .of .bf16 (some (17 : ℝ)) ∧
      f.mem.cell (dst c r 128) = .of .bf16 (some (7 : ℝ)) := by
  obtain ⟨f,run,_,cells,frame⟩ := full_row c r putCellWrites (input c r)
  obtain ⟨a,b,z,_⟩ := source_words c r
  have source (i : Nat) : (input c r).cell (src c r i) =
      (stagedCell c r (Repaired.srcBase (HostGeometry.sample c r)+i)).getD (.of .bf16 (some 31)) := by
    simp [input,src]
  refine ⟨f,run,?_,?_,?_,?_⟩
  · rw [cells ⟨0,by decide⟩,source,a]; cases c <;> cases r <;> rfl
  · rw [cells ⟨1,by decide⟩,source,b]; cases c <;> cases r <;> rfl
  · rw [cells ⟨127,by decide⟩,source,z]; cases c <;> cases r <;> rfl
  · rw [frame _ (by
      intro j h
      have eq := congrArg Addr.offset h
      change Repaired.dstBase _ + 128 = Repaired.dstBase _ + j.val at eq
      have bound := j.isLt
      omega)]
    simp [input,dst]

private abbrev direct := Bool.false
private abbrev reverse := Bool.true
/-- The reciprocal PE1/PID0 NBI after the original PE0/PID1 has issued. -/
def peerTicket : Outstanding := ⟨actor direct reverse, packet direct reverse, 2, none⟩
/-- The state reached after the projected PE0 dispatch segment and issue. -/
def dispatchIssued := submitted direct direct putCellWrites (input direct direct)
/-- A two-ticket configuration after the reciprocal initiation. The client checks its
signed initiation and delivery separately, without assuming a full-grid schedule. -/
def bothPending : Config Bool := {dispatchIssued with
  pending := peerTicket :: dispatchIssued.pending
  history := dispatchIssued.history ++ [.issued (actor direct reverse) ⟨actor direct reverse,.initiate (packet direct reverse),.noValue⟩]}

/-- On the reciprocal first-round dispatches, two nonempty 128-word NBI
requests coexist. Delivering ticket 1 leaves ticket 2 pending. Its observed
final word is the physical sender's 17, and the neighboring word remains 7. -/
theorem delivery_with_peer :
    Fire (phase direct direct putCellWrites) dispatchIssued.toMachine
      ⟨actor direct reverse,.initiate (packet direct reverse),.noValue⟩ dispatchIssued.mem bothPending.pending none ∧
    ∃ f, step (phase direct direct putCellWrites) bothPending (.delivery 1) f ∧
      f.pending = [peerTicket] ∧ f.mem.cell (dst direct direct 127) = .of .bf16 (some (17 : ℝ)) ∧
      f.mem.cell (dst direct direct 128) = .of .bf16 (some (7 : ℝ)) := by
  refine ⟨Fire.initiate _ _ (by simp [packet,Repaired.dataPut]),?_⟩
  have run : ∃ f, step (phase direct direct putCellWrites) bothPending (.delivery 1) f ∧ f.pending = [peerTicket] := by
    refine ⟨_,step.deliver (pre := [peerTicket]) (post := []) (o := ticket direct direct)
      (old := 0) (b := ⟨.delivered (actor direct direct),.add,1,.shmem .release⟩) rfl rfl ?_ ?_ ?_ ?_ ?_,rfl⟩
    · intro _; rfl
    · intro prior mem ord
      exact Bool.noConfusion (show Bool.true = Bool.false from ord.2.1)
    · intro p impossible; cases impossible
    · intro k p m acc
      simp [ticket,packet,Repaired.dataPut,Event.accesses,Bump.accesses,List.mem_map] at acc
      rcases acc with ⟨i,_,_,rfl,_⟩ | ⟨i,_,_,rfl,_⟩
      · exact ⟨trivial,Or.inr rfl⟩
      · exact ⟨trivial,Or.inr rfl⟩
    · intro k p m access other mem
      simp at mem
      subst other
      simp [ticket,packet,Repaired.dataPut,Event.accesses,Bump.accesses,List.mem_map] at access
      rcases access with ⟨i,_,_,rfl,_⟩ | ⟨i,_,_,rfl,_⟩ <;>
        simp [peerTicket,packet,Repaired.dataPut,List.mem_map,HostGeometry.sample,Repaired.sample,Repaired.peer,Repaired.rank,atRank]
  obtain ⟨f,step_,left⟩ := run
  have belongs : ∀ o ∈ bothPending.pending, o.start = 1 → o.transfer = packet direct direct ∧ o.values = none := by
    intro o mem start
    change o ∈ [peerTicket,ticket direct direct] at mem
    simp at mem
    rcases mem with rfl | rfl
    · contradiction
    · exact ⟨rfl,rfl⟩
  obtain ⟨cells,frame⟩ := delivery_values _ _ _ 1 belongs step_
  refine ⟨f,step_,left,?_,?_⟩
  · rw [cells ⟨127,by decide⟩]
    change ((stagedCell direct direct (Repaired.srcBase (HostGeometry.sample direct direct)+127)).getD _) = _
    rw [(source_words direct direct).2.2.1]; rfl
  · rw [frame _ (by intro j eq; have off := congrArg Addr.offset eq; change 0 + 128 = 0+j.val at off; have bound := j.isLt; omega)]
    rfl
#axiomsClean delivery_with_peer
#print_trust_assumptions delivery_with_peer

/-- In the first combine, PE0/PID1 parks on its issuer quiets with the row still
in flight. Ticket 1 delivers before the 512 caller-specific waits can fire. The
last BF16 word comes from the staging loop and its neighbor stays untouched. -/
theorem combine_row_quiets :
    let l := HostRowQuiet.launch putCellWrites
    let m := input Bool.true Bool.false
    let a := SignalBeforeDelivery.writer
    ∃ s t f, l.reach = .global ∧
      Run l (l.initial m) [.agent a,.agent a,.agent a] s ∧
      (¬ ∃ early, step l s (.agent a) early) ∧ step l s (.delivery 1) t ∧
      step l t (.agent a) f ∧
      f.history = t.history ++ (QuietHost.quiets Bool.false).map (.issued a) ∧
      f.mem.cell (dst Bool.true Bool.false 127) = .of .bf16 (some (17 : ℝ)) ∧
      f.mem.cell (dst Bool.true Bool.false 128) = .of .bf16 (some (7 : ℝ)) := by
  dsimp only
  obtain ⟨s,t,f,prior,_,wait_,copy,_,fire,history,_,cells,frame⟩ :=
    HostRowQuiet.row_quiets putCellWrites (input Bool.true Bool.false)
  refine ⟨s,t,f,rfl,prior,wait_,copy,fire,history,?_,?_⟩
  · rw [cells ⟨127,by decide⟩]
    change ((stagedCell Bool.true Bool.false (Repaired.srcBase (HostGeometry.sample Bool.true Bool.false)+127)).getD _) = _
    rw [(source_words Bool.true Bool.false).2.2.1]; rfl
  · rw [frame _ (by
      intro j eq
      have h := congrArg Addr.offset eq
      change Repaired.dstBase _ + 128 = Repaired.dstBase _ + j.val at h
      have bound := j.isLt
      omega)]
    rfl

#axiomsClean combine_row_quiets
#print_trust_assumptions combine_row_quiets

#axiomsClean source_emission
#axiomsClean readback
#print_trust_assumptions readback
end
end VeriTile.Tests.Tutorial04HostRow
