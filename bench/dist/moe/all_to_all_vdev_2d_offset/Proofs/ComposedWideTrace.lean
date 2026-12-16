import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedWideSafe

/-! The intermediate states expose the widened histories as well as the
actual memory and pc at the cut. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open PerThreadModel PerThreadBehaves PerThreadHeadline FinalMemory
noncomputable section

variable {P : Params} {T : Nat} {hT : 2 ≤ T} {reach : ShmemReach} {w : CellWrites}
  {init : DistState} {r pid : Fin 2} {pc k : Nat} {sc : Schedule} {f : Config Nat}
  (port : ScanPort P)

/-- No serial order between siblings is assumed. The emitted groups of
each thread follow K11, exchange, K11, including both K11 barrier waits. -/
theorem wide_thread_trace (hp : D2Pre P init)
    (run : Run (wide (launch port T hT reach w)) ((wide (launch port T hT reach w)).initial init) sc f)
    (done : Complete f) (r : Fin 2) (t : Fin T) :
    progEmits f.history (thr r t.val) = thrEmList T r t.val := by
  obtain ⟨v,path,rfl⟩ := project run
  exact (widen_emits v.history _).trans (thread_trace port hp path done r t)

#axiomsClean wide_thread_trace

theorem wide_get_fired (hp : D2Pre P init)
    (run : Run (wide (launch port T hT reach w)) ((wide (launch port T hT reach w)).initial init) sc f)
    (done : Complete f) (task : k ∈ P.tasks r pid) :
    ∃ left right mid next i, sc = left ++ .agent (cta r pid) :: right ∧
      Run (wide (launch port T hT reach w)) ((wide (launch port T hT reach w)).initial init) left mid ∧
      GetAt P r pid i k ∧ mid.pc (cta r pid) = some (.ready i) ∧
      step (wide (launch port T hT reach w)) mid (.agent (cta r pid)) next ∧
      Run (wide (launch port T hT reach w)) next right f ∧ Cells P r k mid.mem ∧
      emitE (cta r pid) (.initiate (fromCells (P.route.taskPeer k) r pid k mid.mem)) ∈
        progEmits f.history (cta r pid) ∧
      emitE (cta r pid) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ∈
        progEmits f.history (cta r pid) ∧
      (quietStep P r pid).head ∈ progEmits f.history (cta r pid) ∧
      emitE (cta r pid) (.wait (gridBar r) .ge 4 (.atomic .gpu .acquire)) ∈
        progEmits f.history (cta r pid) := by
  obtain ⟨v,path,rfl⟩ := project run
  obtain ⟨xs,ys,mid,next,i,eq,pre,site,atPC,st,rest,cells,events⟩ :=
    get_fired port hp path done task
  have fr := flight port (T := T) (hT := hT) (reach := reach) (w := w)
  refine ⟨xs,ys,liftCfg mid,liftCfg next,i,eq,wide_run fr (.nil _) pre,site,atPC,
    wide_step fr pre st,wide_run fr (run_append pre (.cons st (.nil _))) rest,cells,?_⟩
  simpa only [liftCfg,widen_emits] using events

#axiomsClean wide_get_fired

theorem wide_scan_step (hp : D2Pre P init)
    (run : Run (wide (launch port T hT reach w)) ((wide (launch port T hT reach w)).initial init) sc f)
    (done : Complete f) (r : Fin 2) :
    let l := wide (launch port T hT reach w)
    ∃ left right mid next,
      sc = left ++ .agent (cta r 0) :: right ∧
      Run l (l.initial init) left mid ∧ mid.pc (cta r 0) = some (.ready 6) ∧
      step l mid (.agent (cta r 0)) next ∧ Run l next right f ∧
      (∀ d (t : Fin T), ExDoneThr mid d t) ∧ Produced P r mid.mem ∧
      port.exec r mid.mem = some next.mem := by
  obtain ⟨v,path,rfl⟩ := project run
  obtain ⟨xs,ys,mid,next,eq,pre,atPC,st,rest,doneTh,ready,ok⟩ :=
    scan_step port hp path done r
  have fr := flight port (T := T) (hT := hT) (reach := reach) (w := w)
  refine ⟨xs,ys,liftCfg mid,liftCfg next,eq,wide_run fr (.nil _) pre,atPC,
    wide_step fr pre st,wide_run fr (run_append pre (.cons st (.nil _))) rest,?_,ready,ok⟩
  simpa only [ExDoneThr,thrPos,liftCfg,widen_emits] using doneTh

#axiomsClean wide_scan_step

end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed
