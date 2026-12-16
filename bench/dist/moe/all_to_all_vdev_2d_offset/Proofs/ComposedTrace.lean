import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedVisit

/-! Trace evidence for D2. Besides success of the data postcondition, show
that every task's data-dependent transfer actually occurs, the CTA waits
for the grid, and each lane executes the two K11 regions in program order. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open PerThreadModel PerThreadBehaves PerThreadHeadline FinalMemory
noncomputable section

variable {P : Params} {T : Nat} {hT : 2 ≤ T} {reach : ShmemReach} {w : CellWrites}
  {init : DistState} {r pid : Fin 2} {pc k : Nat} {sc : Schedule} {f : Config Nat}
  (port : ScanPort P)

/-- No serial order between siblings is assumed. The emitted groups of
each thread follow K11, exchange, K11, including both K11 barrier waits. -/
theorem thread_trace (hp : D2Pre P init)
    (run : Run (launch port T hT reach w) ((launch port T hT reach w).initial init) sc f)
    (done : Complete f) (r : Fin 2) (t : Fin T) :
    progEmits f.history (thr r t.val) = thrEmList T r t.val := by
  have old := (runs_iff port hp _ _).mp run
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) old
  have endAt := inv.cursor (thr r t.val)
  rw [done.1, plan_thr r t.isLt] at endAt
  rcases endAt with ⟨bad,-⟩ | ⟨pl,e,history⟩
  · cases bad
  · cases e
    exact history.trans (flat_threadSteps_eq T P r t.val)

/-- A get in the completed trace, tied to the three reads immediately
before issue. The two grid waits and quiet are in the same CTA's trace. -/
theorem get_fired (hp : D2Pre P init)
    (run : Run (launch port T hT reach w) ((launch port T hT reach w).initial init) sc f)
    (done : Complete f) (task : k ∈ P.tasks r pid) :
    ∃ left right mid next i, sc = left ++ .agent (cta r pid) :: right ∧
      Run (launch port T hT reach w) ((launch port T hT reach w).initial init) left mid ∧
      GetAt P r pid i k ∧ mid.pc (cta r pid) = some (.ready i) ∧
      step (launch port T hT reach w) mid (.agent (cta r pid)) next ∧
      Run (launch port T hT reach w) next right f ∧ Cells P r k mid.mem ∧
      emitE (cta r pid) (.initiate (fromCells (P.route.taskPeer k) r pid k mid.mem)) ∈
        progEmits f.history (cta r pid) ∧
      emitE (cta r pid) (.wait (gridBar r) .ge 2 (.atomic .gpu .acquire)) ∈
        progEmits f.history (cta r pid) ∧
      (quietStep P r pid).head ∈ progEmits f.history (cta r pid) ∧
      emitE (cta r pid) (.wait (gridBar r) .ge 4 (.atomic .gpu .acquire)) ∈
        progEmits f.history (cta r pid) := by
  obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp task
  let i := (if pid = 0 then 6 else 0) + 2 + j
  have site : GetAt P r pid i k := ⟨j,rfl,hj⟩
  have bound := (List.getElem?_eq_some_iff.mp (get_site (T := T) (hT := hT) site)).1
  obtain ⟨left,right,mid,next,eq,path,atPC,st,suffix⟩ := visits port hp bound run done
  have cells := before_get hp ((runs_iff port hp _ _).mp path) atPC site
  refine ⟨left,right,mid,next,i,eq,path,site,atPC,st,suffix,cells,?_⟩
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P))
    ((runs_iff port hp _ _).mp run)
  rw [pe_of_none_pt inv (d := r) (pid := pid) (done.1 _), fromCells_eq cells, ctaSteps]
  have app (a b : List PlanLaunch.Step) : flat (a ++ b) = flat a ++ flat b :=
    List.flatMap_append
  rw [app,flat_main]
  refine ⟨List.mem_append_right _ (.tail _ (.tail _ (List.mem_append_left _
    (List.mem_map.mpr ⟨k,task,rfl⟩)))), List.mem_append_right _ (.tail _ (.head _)), ?_, ?_⟩
  · exact List.mem_append_right _ (.tail _ (.tail _ (List.mem_append_right _ (.head _))))
  · exact List.mem_append_right _ (.tail _ (.tail _ (List.mem_append_right _ (.tail _ (.tail _ (.head _))))))

theorem segment_result {l : Launch Nat} {s u : Config Nat} {a : Agent} {i : Nat}
    (atPC : s.pc a = some (.ready i)) (st : step l s (.agent a) u) :
    ((l.program a).segment i).run s.mem = some u.mem := by
  cases st with
  | segment here code _ _ success =>
    rw [atPC] at here
    cases here
    rw [code] at success
    exact success
  | fire here _ _ => rw [atPC] at here; cases here

/-- Split a completed trace at the executed CTA scan. By this step
all exchange threads have finished, including the remote producers. -/
theorem scan_step (hp : D2Pre P init)
    (run : Run (launch port T hT reach w) ((launch port T hT reach w).initial init) sc f)
    (done : Complete f) (r : Fin 2) :
    let l := launch port T hT reach w
    ∃ left right mid next,
      sc = left ++ .agent (cta r 0) :: right ∧
      Run l (l.initial init) left mid ∧ mid.pc (cta r 0) = some (.ready 6) ∧
      step l mid (.agent (cta r 0)) next ∧ Run l next right f ∧
      (∀ d (t : Fin T), ExDoneThr mid d t) ∧ Produced P r mid.mem ∧
      port.exec r mid.mem = some next.mem := by
  have bound : 6 < (ctaSteps P (perThreadComp T hT P) r 0).length := pt_cta0_len7 r
  obtain ⟨left,right,mid,next,eq,path,atPC,st,suffix⟩ :=
    visits port (reach := reach) (w := w) hp bound run done
  obtain ⟨ex,ready⟩ := before_scan hp ((runs_iff port hp _ _).mp path) atPC
  have ok := segment_result atPC st
  rw [at_scan] at ok
  exact ⟨left,right,mid,next,eq,path,atPC,st,suffix,ex,ready,ok⟩

#axiomsClean scan_step
#axiomsClean thread_trace
#axiomsClean get_fired
end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed
