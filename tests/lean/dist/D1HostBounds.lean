import bench.dist.moe.all_to_all_single_2d.Proofs.MixedHostBounds
import tests.lean.dist.D1Admission

/-! D1 #1472. Four rows per sender, four peers and two active send CTAs.
The two proxies observe two actual deliveries per active issuer. -/
namespace VeriTile.Tests.D1HostBounds
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout StagedPrefix SingleCall Receive Receive.Distributed Combined.Mixed
open Staging (book)
open VeriTile.Dist.HostBarrier (agentEvents)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private cap from tests.lean.dist.D1SenderRoutes

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

private def four : Params := ⟨4,4,2,fun _ _ => 1⟩
private abbrev a : Fin four.W := ⟨1,by decide⟩
private abbrev b : Fin four.W := ⟨2,by decide⟩
private abbrev first : Fin four.W := ⟨0,by decide⟩
private abbrev target := Event.wait (.delivered (sendAgentOf a first)) .ge 2 (.shmem .acquire)

private noncomputable def seed : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun q =>
      match q.space, q.region, q.offset with
      | .global 1, { name := "input_tensor" }, 4 => .of .bf16 (some 90)
      | .global _, { name := "D1.mid.stream" }, 0 => .of .nat 0
      | .global _, { name := "D1.stage.stream" }, 0 => .of .nat 0
      | _, _, _ => .of .bf16 (some 7) }

private theorem valid : HostBounds four :=
  ⟨by decide,by decide,by decide,by decide,fun _ => le_rfl,by decide,fun eq => by cases eq⟩

theorem packed_call
    (stage : ∀ r i : Fin four.W, i.val < 2 →
      Assumption.same_rank_current_stream_order (Staging.handoff r i))
    (order : ∀ d s : Fin four.W, Assumption.same_rank_current_stream_order (Shadow.midUse d s)) :
    let l := Combined.launch four (hostRows four.H) (hostCols four.H)
      (Sender.launch four 2 putCellWrites (Sender.ready_all four 2 valid.small valid.fit))
    (∀ s d, Operands four s d) ∧ AdmittedCall four 2 l seed seed ∧
    ∃ cs f, Run l (l.initial seed) cs f ∧ Complete f ∧
      target ∈ agentEvents (midProxyOf b) f.history ∧
      target ∈ agentEvents (trailProxyOf b) f.history ∧
      seed.cell (outAddr b 2) = .of .bf16 (some 7) ∧
      f.mem.cell (recvAddr b 8) = .of .bf16 (some 90) ∧
      ((f.mem.cell (outAddr b 2)).readAs .bf16).join.getD 0 = 90 := by
  intro l
  have zero (r : Fin four.W) : (seed.cell (book r).word).readAs .nat = some 0 := by
    change Fin 4 at r
    fin_cases r <;> rfl
  have mid : FreshMidMarkers four.W seed := by
    intro r
    change Fin 4 at r
    fin_cases r <;> rfl
  obtain ⟨bounds,adm⟩ := host_call valid 2 putCellWrites (by decide) seed zero mid stage order
  obtain ⟨cs,f,run,done,_⟩ := adm.2.2.1
  have out := adm.2.2.2.1.2 cs f run done
  have slot := out.slot a b 0 (by decide) ⟨0,by decide⟩
  have val := out.copied a b 0 (by decide) ⟨0,by decide⟩
  change f.mem.cell (recvAddr b 8) = .of .bf16 (some 90) at slot
  change f.mem.cell (outAddr b 2) = .of .bf16 (some 90) at val
  refine ⟨bounds,adm,cs,f,run,done,?_,?_,rfl,slot,?_⟩
  rotate_left 2
  · rw [val]
    rfl
  all_goals
    rw [Sender.launch_all four 2 putCellWrites (by decide) valid.small valid.fit] at run
    obtain ⟨m,t⟩ := plans (Receive.shapes (by decide) valid.width valid.wide valid.small
      valid.cap valid.limit) (fun r => zero r) run done b
    first | rw [m] | rw [t]
    exact List.mem_of_getElem? (i := 2) rfl

/-- The old model client fits every destination slot individually.
Its 16 staged rows exceed the seven rows of the host send allocation. -/
theorem short_send :
    five.FitsCapacity ∧ five.totalSend (0 : Fin 5) = 16 ∧ five.M = 7 ∧ ¬ HostBounds five := by
  refine ⟨cap,rfl,rfl,fun h => ?_⟩
  exact (by decide : ¬ (16 : Nat) ≤ 7) (h.staged (0 : Fin 5))

private def single : Params := ⟨1,2^29,2,fun _ _ => 2^29⟩

/-- With just one rank, padded element addresses may fit while the BF16
byte count reaches 2^31. This checks arithmetic, not a device overflow. -/
theorem byte_boundary :
    (single.W*single.M + hostRows single.H - 1)*single.H < 2^31 ∧
    single.totalSend (0 : Fin 1) = single.M ∧
    single.count (0 : Fin 1) (0 : Fin 1) * single.H * 2 = 2^31 ∧ ¬ HostBounds single := by
  refine ⟨by decide,rfl,rfl,fun h => ?_⟩
  exact (Nat.lt_irrefl (2^31)) (h.single rfl (0 : Fin 1) (0 : Fin 1))

#axiomsClean valid
/--
info: Trust assumptions used by valid:
  none
-/
#guard_msgs in
#print_trust_assumptions valid

#axiomsClean packed_call
/--
info: Trust assumptions used by packed_call:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions packed_call

#axiomsClean short_send
/--
info: Trust assumptions used by short_send:
  none
-/
#guard_msgs in
#print_trust_assumptions short_send

#axiomsClean byte_boundary
/--
info: Trust assumptions used by byte_boundary:
  none
-/
#guard_msgs in
#print_trust_assumptions byte_boundary

end VeriTile.Tests.D1HostBounds
