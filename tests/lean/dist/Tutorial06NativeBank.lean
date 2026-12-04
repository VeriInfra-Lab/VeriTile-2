import bench.dist.tutorials.T06.Proofs.NativeEpochs

namespace VeriTile.Tests.T06NativeBank
open VeriTile.Dist VeriTile.Bench.T06.NativeBank VeriTile.Bench.T06.K11Offset
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Tests.E2ReadsFromDetermined (filterA fullLog)

private def payload : Addr := ⟨.global 3,"payload",0⟩
private def raw : DistState :=
  { (DistState.single default) with
    numRanks := 4
    cell := fun p => if p = payload then .of .int 29 else .of .int 0 }

private def flags := [word 0 0,word 0 1,word 1 0,word 1 1]
private def init := flags.foldl (fun s p => s.putCell p (.of .nat 0)) raw

/-- All four original int32 words are admitted through the public view
installer. No caller zeros the abstract flags after the first invocation. -/
theorem install_bank :
    flags.foldlM (fun s p => Frontend.SignalRegion.Reading.int32.install "flag" s p) raw = .ok init := by rfl

private theorem zero (d s : Fin 2) : (init.cell (word d s)).readAs .nat = some 0 := by
  fin_cases d <;> fin_cases s <;> rfl

/-- Both full runs are bound to the same four-PE memory, with the second
taking precisely the first run's output. All 256 per-lane source histories
and all four physical release/acquire edges are observed in each call.
The signed neighbour is checked again after the second invocation. -/
theorem two_full_ctas_twice :
    let l := bankLaunch 1 putCellWrites
    ∃ cs f ds g, Run l (l.initial init) cs f ∧ Complete f ∧
      Run l (l.initial f.mem) ds g ∧ Complete g ∧
      (∀ r t, (issuedGroups r t).map (fullLog (actor r t)) = some (filterA (actor r t) f.history) ∧
              (issuedGroups r t).map (fullLog (actor r t)) = some (filterA (actor r t) g.history)) ∧
      (∀ src dst, DirectHB l f.history payload (publicationIndex src dst) (acquireIndex src dst) ∧
          DirectHB l g.history payload (publicationIndex src dst) (acquireIndex src dst) ∧
          (g.mem.cell (word dst src)).readAs .nat = some 0) ∧
      (g.mem.cell payload).readAs .int = some 29 := by
  intro l
  obtain ⟨cs,f,ds,g,rr,fd,rs,gd,hf,hg,vals,frame⟩ := two_invocations putCellWrites init zero
  refine ⟨cs,f,ds,g,rr,fd,rs,gd,fun r t => ⟨every_control_fired rr fd r t,every_control_fired rs gd r t⟩,
    fun src dst => ⟨by rw [hf]; exact matching_hb l payload src dst,by rw [hg]; exact matching_hb l payload src dst,(vals dst src).2⟩,?_⟩
  rw [frame payload (fun d s eq => by exact (by decide : ("flag" : VeriTile.Triton.RegionName) ≠ "payload") (congrArg Addr.region eq))]
  rfl

/-- In the overlapping witness PE2 has reused its remote word while a live
PE3 lane still prevents PE3 from opening its own next invocation. -/
theorem overlapping_publication :
    ∃ mid f, Epochs.RunCalls putCellWrites (Epochs.initial putCellWrites init) Epochs.overlapPrefix mid ∧
      Epochs.RunCalls putCellWrites mid Epochs.overlapTail f ∧
      (¬ ∃ next, Epochs.Step putCellWrites mid (.enter 1) next) ∧
      ((mid.invocation 0).mem.cell (word 1 0)).readAs .nat = some 1 ∧
      ((mid.invocation 1).mem.cell (word 1 0)).readAs .nat = some 1 ∧
      (∀ e, Complete (f.invocation e) ∧ ((f.invocation e).mem.cell (word 1 0)).readAs .nat = some 0 ∧
          ((f.invocation e).mem.cell payload).readAs .int = some 29) := by
  obtain ⟨mid,f,rr,rs,_,_,live_,_,oldRead,newRead,done_,vals,frame⟩ := Epochs.overlap putCellWrites init zero
  refine ⟨mid,f,rr,rs,Epochs.cannot_enter (t := 2) (by rw [live_]; exact Option.some_ne_none _),
    oldRead,newRead,fun e => ⟨done_ e,vals e 1 0,?_⟩⟩
  rw [frame e payload (fun d s eq => (by decide : ("flag" : VeriTile.Triton.RegionName) ≠ "payload") (congrArg Addr.region eq))]
  rfl

example := Epochs.visible_counts

example {n cs f} (rr : Run (bankLaunch n putCellWrites) ((bankLaunch n putCellWrites).initial init) cs f)
    (done_ : Complete f) (src dst : Fin 2) := all_completed_flags zero rr done_ dst src
example (src dst : Fin 2) := previous_publication_excluded src dst
example := completed_phase_reuse putCellWrites init zero
example := reusing_phase_fires_early putCellWrites init

#axiomsClean overlapping_publication
#print_trust_assumptions overlapping_publication
#axiomsClean install_bank
#axiomsClean two_full_ctas_twice
#print_trust_assumptions two_full_ctas_twice
end VeriTile.Tests.T06NativeBank
