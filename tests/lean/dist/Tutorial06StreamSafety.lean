import bench.dist.tutorials.T06.Proofs.StreamSafety
namespace VeriTile.Tests.T06StreamSafety
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16 VeriTile.Bench.T06
open WorldBarrier (complete_world)
open ReturnToReader VeriTile.Tests.FetchAddObservation
open private embed mapped published acquired publish_step await_step still_free from bench.dist.tutorials.T06.Proofs.ReturnToReader
open private appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep
open private at_ready from bench.dist.tutorials.T06.Proofs.StreamCompletion

/-- The readable source condition has an observable failure. Once all four
GE4s and the stream acquire have fired, a missing quoted source result
leaves the ready PE3 reader in a signed Fault. -/
theorem unreadable_fault (tma : Bool) (w : CellWrites) (init : DistState)
    (zero : (init.cell marker).readAs .nat = some 0)
    (invalid : FinalSchedule.sourceAfterDelivery tma init = none) :
    ∃ cs f, Run (launch tma w) ((launch tma w).initial init) cs f ∧
      f.pc reader = some (.ready 2) ∧ Fault (launch tma w) f := by
  obtain ⟨cs,s,phase,done_,_,frame,_⟩ := complete_world w init
  have clear := (FinalSchedule.phase_clear phase done_).2
  have mark := frame marker (by intro r; fin_cases r <;> decide)
  have one := publish_step tma w (embed s)
    (by simp [embed,done_.1,mapped,show barrierProxy ≠ reader by decide])
    ((congrArg (fun x => x.readAs .nat) mark).trans zero) clear
  let p := published w (embed s)
  have safe : ∀ addr, ¬ InFlight p.trace addr := still_free clear (by intros; constructor <;> intro eq <;> cases eq)
  have two := await_step tma w p (by simp [p,published,embed,done_.1,mapped,show reader ≠ barrierProxy by decide])
    (by change ((w.put s.mem marker (.of .nat 1)).cell marker).readAs .nat = _; rw [w.read_same]; rfl) safe
  let t := acquired p
  have ready : t.pc reader = some (.ready 2) := by simp [t,acquired]
  have unavailable : FinalSchedule.payload tma t.mem = none := by
    have h := (FinalSchedule.phase_inputs tma w init phase done_).trans invalid
    unfold FinalSchedule.payload at *
    simpa only [t,acquired,p,published,embed,w.read_other _ _ _ _ (by decide : pe3Remote ≠ marker),
      w.read_other _ _ _ _ (by decide : pe3Local ≠ marker)] using h
  refine ⟨_,t,appendRun (phase_prefix tma phase) (.cons one (.cons two (.nil _))),ready,.inl ⟨reader,.ready 2,ready,?_,trivial⟩⟩
  rintro ⟨f,st⟩
  obtain ⟨m,ok,_⟩ := at_ready ready st
  change (FinalSchedule.payload tma t.mem).map _ = some m at ok
  simp [unavailable] at ok

/-- Run the public nonzero stream client, retain its actual parked and
fired prefixes, and apply the universal safety theorem to both. -/
private def checked (tma : Bool) (remote : Rat) : Option Rat := do
  let init := ((afterLocal fourWords).putCell pe1Source (bf16Payload (FP.round .bf16 .ieeeValue remote))).putCell
    marker (.of .nat 0)
  have zero : (init.cell marker).readAs .nat = some 0 := by simp [init,DistState.cell_putCell]
  match value : FinalSchedule.sourceAfterDelivery tma init with
  | none => none
  | some v =>
    let cert ← firstReader tma putCellWrites init zero
    let proof := (⟨cert.val,by
      have ⟨cs,s,f,pre,blocked,post,_,_,stored,_⟩ := cert.property
      exact ⟨cs,s,f,pre,blocked,stream_no_fault zero value pre,post,stream_no_fault zero value post,stored⟩⟩ :
      {word : Word // ∃ cs s f, Run (launch tma putCellWrites) ((launch tma putCellWrites).initial init) cs s ∧
        (¬ ∃ next, step (launch tma putCellWrites) s (.agent reader) next) ∧ ¬ Fault (launch tma putCellWrites) s ∧
        Run (launch tma putCellWrites) ((launch tma putCellWrites).initial init)
          (cs ++ [.agent barrierProxy,.agent reader,.agent reader]) f ∧ ¬ Fault (launch tma putCellWrites) f ∧
        readBF16 (f.mem.cell FinalSchedule.output) = some word})
    proof.val.toRat?

#guard (checked Bool.true 3) == some 10
#guard (checked Bool.false 5) == some 12

private def malformed : DistState := {(DistState.single default) with numRanks := 4, cell := fun p =>
  if p = pe1Source then (MemCell.of .nat 65536) else (MemCell.of .nat 0)}

example (tma : Bool) (w : CellWrites) :
    ∃ cs f, Run (launch tma w) ((launch tma w).initial malformed) cs f ∧
      f.pc reader = some (.ready 2) ∧ Fault (launch tma w) f :=
  unreadable_fault tma w _ (by rfl) (by rfl)

/-- The malformed release preserves the real operation, scope, address and
continuation. Only its physical emitter is changed. -/
private def foreignRelease : Emission := {release with actor := reader}

private def wrongMarkerOwner (tma : Bool) (w : CellWrites) : Launch Nat :=
  let original := launch tma w
  { original with program := fun a => { original.program a with next := fun pc mem =>
      if a = barrierProxy ∧ pc = 6 then (.emitGroup foreignRelease [] (fun _ => 7))
      else ((original.program a).next pc mem) } }

theorem rejects_foreign_marker (tma : Bool) (w : CellWrites) : ¬ SoundLaunch (wrongMarkerOwner tma w) := by
  intro good
  have bad := (good.groups barrierProxy 6 (DistState.single default) foreignRelease [] (fun _ => 7) (by rfl')).2
  exact (by decide : ¬ reader.within barrierProxy) (bad foreignRelease (by simp))

#axiomsClean rejects_foreign_marker

#axiomsClean unreadable_fault
end VeriTile.Tests.T06StreamSafety
