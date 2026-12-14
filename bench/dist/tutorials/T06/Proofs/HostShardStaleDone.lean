import bench.dist.tutorials.T06.Proofs.HostShardDRF
import bench.dist.tutorials.T06.Proofs.WholeGridNegative
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton
open FullHost (k11Start k11Done k12Start relEm acqEm)
open private WholeGridNegative.not_hb_adjacent_segment from bench.dist.tutorials.T06.Proofs.WholeGridNegative
open Classical

/-- A stale K11 round-zero join marker releases the reduction before either scatter. -/
theorem stale_done_race (g : Shape) (x : WholeGrid.GlobalWords g.rows g.cols) (ambient : DistState)
    (idx : Fin g.size) :
    ¬ DRF (launch g) ((boot g x ambient).putCell (k11Done 0 0) (.of .nat (128:Nat))) := by
  let a := reduce g 0
  let b := main g 0
  have diff : b ≠ a := by simp [a,b,reduce,main]
  let q := k11Done 0 0
  let s := (launch g).initial ((boot g x ambient).putCell q (.of .nat (128:Nat)))
  let acq := acqEm a q 128
  let wait : Config Nat := {s with
    history := [.segment a ∅ ∅]
    pc := Function.update s.pc a (some (.waiting acq [] (fun _ => 1)))}
  have first : step (launch g) s (.agent a) wait := by
    have ready : s.pc a = some (.ready 0) := by simp [s,Launch.initial,a,(hosts g 0).2.2.1]
    have code : ((launch g).program a).segment 0 = WholeGrid.idle a := by rw [(hosts g 0).2.2.2]; rfl
    have next : ((launch g).program a).next 0 s.mem = .emitGroup acq [] (fun _ => 1) := by
      rw [(hosts g 0).2.2.2]; rfl
    have st := step.segment (l:=launch g) ready code.symm rfl (by simp [WholeGrid.idle]) rfl
    rw [next] at st; exact st
  let opened : Config Nat := {wait with
    history := wait.history ++ [.issued a acq]
    pc := Function.update wait.pc a (some (.ready 1))}
  have second : step (launch g) wait (.agent a) opened := by
    have ready : wait.pc a = some (.waiting acq [] (fun _ => 1)) := by simp [wait]
    have high : (wait.mem.cell q).readAs .nat = some 128 := by
      change (((boot g x ambient).putCell q (.of .nat (128:Nat))).cell q).readAs .nat = _
      rw [DistState.cell_putCell]; rfl
    have fire : Fire (launch g) wait.toMachine acq wait.mem wait.pending (some (.of .nat (128:Nat))) :=
      Fire.wait _ _ _ _ _ _ high (le_refl _)
    have grp : FireGroup (launch g) a wait.toMachine [acq] opened.toMachine [some (.of .nat (128:Nat))] := by
      refine .cons ?_ ?_ ?_ fire (.nil _)
      · intro k p md h
        simp [acq,acqEm,Event.accesses] at h
        obtain ⟨_,rfl,_⟩ := h
        exact ⟨trivial,Or.inr rfl⟩
      · intro k p md _
        simp [InFlight,Transfer.pending,wait,Machine.trace,Occurrence.event?]
      · simp [PendingFence,wait,s,Launch.initial]
    exact .fire ready (fun em h => by cases List.mem_singleton.mp h; exact VeriTile.Tests.FetchAddObservation.own _) grp
  let stale : Config Nat := {opened with
    history := opened.history ++ [.segment a (localSet g 0 0) (resultSet g 0 0)]
    mem := {opened.mem with cell := fun p => if p ∈ resultSet g 0 0 then
      (g.early opened.mem).cell p else opened.mem.cell p}
    pc := Function.update opened.pc a (some (.waiting (relEm a (k12Start 0)) [] (fun _ => 2)))}
  have third : step (launch g) opened (.agent a) stale := by
    have ready : opened.pc a = some (.ready 1) := by simp [opened]
    have code : ((launch g).program a).segment 1 = reduceCode g 0 1 := by rw [(hosts g 0).2.2.2]; rfl
    have next : ((launch g).program a).next 1 opened.mem =
        .emitGroup (relEm a (k12Start 0)) [] (fun _ => 2) := by rw [(hosts g 0).2.2.2]; rfl
    have access : ∀ p, p ∈ (reduceCode g 0 1).reads opened.mem ∪ (reduceCode g 0 1).writes opened.mem →
        AccessibleAt (launch g).symm a p ∧ ¬ InFlight opened.trace p := by
      intro p h
      refine ⟨?_,by simp [InFlight,Transfer.pending,opened,wait,Machine.trace,Occurrence.event?,acq,acqEm]⟩
      rcases h with ⟨i,_,rfl⟩ | ⟨i,rfl⟩ <;> exact ⟨trivial,Or.inr rfl⟩
    have st := step.segment (l:=launch g) (mem:=stale.mem) ready code.symm rfl access rfl
    rw [next] at st; exact st
  let cut : Config Nat := {stale with
    mem := {stale.mem with cell := fun p => if p ∈ scatterSet g 0 0 then
      (copied g.size 0 stale.mem).cell p else stale.mem.cell p}
    history := stale.history ++ [.segment b (inputSet g 0 0) (scatterSet g 0 0)]
    pc := Function.update stale.pc b (some (.waiting (relEm b (k11Start 0 0)) [] (fun _ => 1)))}
  have fourth : step (launch g) stale (.agent b) cut := by
    have ready : stale.pc b = some (.ready 0) := by
      simp only [stale,opened,wait,Function.update_of_ne diff]
      simp [s,Launch.initial,b,(hosts g 0).1]
    have code : ((launch g).program b).segment 0 = scatterSeg g 0 0 := by rw [(hosts g 0).2.1]; rfl
    have next : ((launch g).program b).next 0 stale.mem =
        .emitGroup (relEm b (k11Start 0 0)) [] (fun _ => 1) := by rw [(hosts g 0).2.1]; rfl
    have access : ∀ p, p ∈ (scatterSeg g 0 0).reads stale.mem ∪ (scatterSeg g 0 0).writes stale.mem →
        AccessibleAt (launch g).symm b p ∧ ¬ InFlight stale.trace p := by
      intro p h
      refine ⟨?_,by simp [InFlight,Transfer.pending,stale,opened,wait,Machine.trace,Occurrence.event?,acq,acqEm]⟩
      rcases h with ⟨i,_,rfl⟩ | ⟨i,_,rfl⟩ <;> exact ⟨trivial,Or.inr rfl⟩
    have st := step.segment (l:=launch g) (mem:=cut.mem) ready code.symm rfl access rfl
    rw [next] at st; exact st
  have run : Run (launch g) s [.agent a,.agent a,.agent a,.agent b] cut :=
    .cons first (.cons second (.cons third (.cons fourth (.nil _))))
  intro safe
  apply safe _ _ run
  have h1 : cut.history[2]? = some (.segment a (localSet g 0 0) (resultSet g 0 0)) := rfl
  have h2 : cut.history[3]? = some (.segment b (inputSet g 0 0) (scatterSet g 0 0)) := rfl
  let u : Contribution g.size := (0,0,idx)
  exact ⟨2,3,_,_,scatter 0 u,.load,.store,.plain,.plain,by decide,h1,h2,⟨u,rfl,rfl⟩,⟨u,by change LocalReduction.rankAt (LocalReduction.node 0) 0 = 0; decide,rfl⟩,
    .inr rfl,by simp [Mode.AtomicFor],WholeGridNegative.not_hb_adjacent_segment h1 h2 (by
      change some a ≠ some b; exact fun bad => diff (Option.some.inj bad).symm)⟩

#axiomsClean stale_done_race
#print_trust_assumptions stale_done_race
end VeriTile.Bench.T06.HostShard.Stream
