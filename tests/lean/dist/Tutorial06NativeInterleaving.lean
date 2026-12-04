import bench.dist.tutorials.T06.Proofs.NativeInterleaving
import tests.lean.dist.Tutorial06NativeWorld

namespace VeriTile.Tests.T06NativeInterleaving
open VeriTile.Dist VeriTile.Bench.T06 NativeBank NativeWorld.Interleaving
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private init zero payload from tests.lean.dist.Tutorial06NativeWorld
open private onNode projections project_append from bench.dist.tutorials.T06.Proofs.NativeInterleaving

private def first := onNode 0 Epochs.overlapPrefix ++ onNode 1 Epochs.overlapPrefix
private def second := onNode 1 Epochs.overlapTail ++ onNode 0 Epochs.overlapTail

private theorem cut (n : Fin 2) : project n first = Epochs.overlapPrefix := by
  rw [first,project_append,projections,projections]; fin_cases n <;> simp
private theorem order (n : Fin 2) : project n (first ++ second) = visitCommands := by
  rw [project_append,cut,second,project_append,projections,projections]
  fin_cases n <;> simp [visitCommands]

private theorem splitRun {w s f} (prefix_ suffix_ : List NativeWorld.Interleaving.Event)
    (r : NativeWorld.Interleaving.Run w s (prefix_ ++ suffix_) f) :
    ∃ mid, NativeWorld.Interleaving.Run w s prefix_ mid ∧ NativeWorld.Interleaving.Run w mid suffix_ f := by
  induction prefix_ generalizing s with
  | nil => exact ⟨s,.nil _,r⟩
  | cons c cs ih =>
    cases r with | cons one tail =>
      obtain ⟨target,pre_,rest⟩ := ih tail
      exact ⟨target,.cons one pre_,rest⟩

/-- On the public four-PE fixture both nodes are simultaneously between
their old and new calls. The original four distinct signed payloads remain
untouched; all eight flags return to zero, with the same complete world
as the serial schedule. Each selected second-call GE128 actually issued. -/
theorem four_pe_interleaving :
    ∃ mid f, NativeWorld.Interleaving.Run putCellWrites (initial putCellWrites init) first mid ∧
      NativeWorld.Interleaving.Run putCellWrites mid second f ∧
      NativeWorld.Interleaving.Run putCellWrites (initial putCellWrites init) serial f ∧
      Terminated f ∧
      (∀ n, (mid.nodes n).entered 0 = Bool.true ∧ (mid.nodes n).entered 1 = Bool.false ∧
        ∀ e, (((mid.nodes n).invocation e).mem.cell (NativeWorld.flag n 1 0)).readAs .nat = some 1) ∧
      (∀ n d s, (f.mem.cell (NativeWorld.flag n d s)).readAs .nat = some 0) ∧
      (∀ r : Fin 4, (f.mem.cell (payload r)).readAs .int = some (37+r.val : Nat)) ∧
      ∀ n : Fin 2, letI : NativeSite.Placement := ⟨n⟩
        (actor 1 127,VeriTile.Dist.Event.wait (.phase (NativeSite.cta 1) 0) .ge 128 (.atomic .cta .acquire)) ∈
          ((f.nodes n).invocation 1).trace := by
  obtain ⟨f,done_,reset,serialRun,all⟩ := all_orders_return (w := putCellWrites) zero
  have mixed := all _ order
  obtain ⟨mid,early,late⟩ := splitRun first second mixed
  refine ⟨mid,f,early,late,serialRun,done_,both_open zero early cut,reset,?_,wait_fired mixed order⟩
  intro r
  rw [frame mixed _ (fun _ _ _ eq => (by decide : ("payload" : VeriTile.Triton.RegionName) ≠ "flag") (congrArg Addr.region eq))]
  fin_cases r <;> rfl

/-- Interleaving preserves each physical rank's same-stream prerequisite.
The very first move cannot be a second-call publication on either node. -/
theorem early_second_rejected (w : CellWrites) (m : DistState) (n : Fin 2) :
    ¬ ∃ f, Move w (initial w m) (n,.move 1 (.publish 0 1)) f := by
  rintro ⟨_,st⟩
  cases st with
  | localStep one =>
    have h := @Epochs.next_group_requires_entry ⟨n⟩ w _ _ _ one
    simp [initial,Epochs.initial] at h

#axiomsClean four_pe_interleaving
#axiomsClean early_second_rejected
#print_trust_assumptions four_pe_interleaving
end VeriTile.Tests.T06NativeInterleaving
