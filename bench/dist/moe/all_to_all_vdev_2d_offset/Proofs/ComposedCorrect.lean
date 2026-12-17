import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedWait
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedCover
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedWideTrace

/-! D2 on two ranks with two CTAs per rank. The outer launch schedules the
per-thread exchange and K11, the CTA scan segment and table-driven gets.
The segment runs a private compiled scan to completion with the exact
shuffle oracle. Its lane events do not interleave with the outer schedule.
This is a model theorem. Interpreting the oracle as a hardware shuffle
still needs the warp shuffle assumption. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open PerThreadModel PerThreadBehaves PerThreadHeadline FinalMemory
noncomputable section

open ScanExec ScanLanes ScanWitnesses
variable (b : Shape) (P : Params) (reach : ShmemReach) (w : CellWrites) (fit : Fits P)

def portOf (fit : Fits P) : ScanPort P where
  exec := scanRun b P reach w
  valid := InRange P
  ready _ _ := inRange_of_produced fit
  reads _ _ _ := inRange_congr
  spec := scanRun_eq b P reach w

def composedLaunch (fit : Fits P) :=
  wide (launch (portOf b P reach w fit) b.threads b.two reach w)

theorem composed_correct (init : DistState) (hp : D2Pre P init) :
    let l := composedLaunch b P reach w fit
    ImplementsAll l init (Postcondition P init) ∧ Completes l init ∧
    CanCompleteFromEveryPrefix l init ∧ DataContract l P init :=
  wide_correct (portOf b P reach w fit) b.threads b.two reach w init hp

/-- The scan occurs at the actual exchange output cursor. Both traces
are witnessed, including the suffix after installing the computed table. -/
def ScanAt (init : DistState) (sc : Schedule) (f : Config Nat) (r : Fin 2) : Prop :=
  let l := composedLaunch b P reach w fit
  ∃ left right mid next inner z,
    sc = left ++ .agent (cta r 0) :: right ∧
    Run l (l.initial init) left mid ∧ mid.pc (cta r 0) = some (.ready 6) ∧
    step l mid (.agent (cta r 0)) next ∧ Run l next right f ∧
    (∀ d (t : Fin b.threads), ExDoneThr mid d t) ∧ Produced P r mid.mem ∧
    Run (lanes b P reach w r mid.mem)
      ((lanes b P reach w r mid.mem).initial (laneInput b P r mid.mem)) inner z ∧
    Complete z ∧
    (∀ t < (config b P r).threadCount, ∀ i, 0 < i → i ≤ 2 * (config b P r).numIters →
      (.thread (config b P r).cta 0 t,
        Event.wait (config b P r).barCounter .ge (i * (config b P r).threadCount) (.atomic .cta .acquire))
        ∈ z.trace) ∧
    (∀ o ∈ z.history, ∀ q k m, o.access q k m →
      let sg := (l.program (cta r 0)).segment 6
      (k = .load ∧ q ∈ sg.reads mid.mem) ∨ (k = .store ∧ q ∈ sg.writes mid.mem)) ∧
    copyResult b P r mid.mem z = some next.mem ∧
    ∀ j < P.nsplits, ReadsNat next.mem (localOffCell r.val j) (memTable (config b P r) z j)

theorem scan_fired {init sc f} (hp : D2Pre P init)
    (run : Run (composedLaunch b P reach w fit)
      ((composedLaunch b P reach w fit).initial init) sc f)
    (done : Complete f) (r : Fin 2) : ScanAt b P reach w fit init sc f r := by
  obtain ⟨left,right,mid,next,eq,path,atPC,st,suffix,ex,ready,ok⟩ :=
    wide_scan_step (portOf b P reach w fit) (T := b.threads) (hT := b.two) (reach := reach)
      (w := w) hp run done r
  have h := inRange_of_produced fit ready
  obtain ⟨inner,rn,co⟩ := result_run b P reach w r mid.mem h
  change scanRun b P reach w r mid.mem = _ at ok
  rw [scanRun,dif_pos h] at ok
  have fits : Route.exclScan (splits r mid.mem) (config b P r).nsplits < 2 ^ 31 := by
    rw [count]; exact h
  have initOK := mkScanInitState_valid (config b P r) (splits r mid.mem)
  have oracleOK := exactScanOracle_satisfies Bool.true P.nsplits b.warps b.positive (splits r mid.mem)
  have waits := scan_waits initOK fits (by rw [count]; exact oracleOK) rn co
  exact ⟨left,right,mid,next,inner,_,eq,path,atPC,st,suffix,ex,ready,rn,co,waits,
    footprint_covers b P r (portOf b P reach w fit) h rn,ok,copyOffsets_cell ok⟩

#axiomsClean composed_correct
#axiomsClean scan_fired
end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed

#stmtSurfaceSubset VeriTile.Bench.AllToAllVdev2DOffset.Composed.composed_correct ⊆
  [VeriTile.Bench.AllToAllVdev2DOffset.Composed.Fits,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.Shape,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.composedLaunch,
   VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.D2Pre,
   VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.DataContract,
   VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.Params,
   VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.Postcondition,
   VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes,
   VeriTile.Dist.DistState,
   VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.Launch,
   VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.AllToAllVdev2DOffset.Composed.scan_fired ⊆
  [VeriTile.Bench.AllToAllVdev2DOffset.Composed.Fits,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.ScanAt,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.Shape,
   VeriTile.Bench.AllToAllVdev2DOffset.Composed.composedLaunch,
   VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.D2Pre,
   VeriTile.Bench.AllToAllVdev2DOffset.LaunchModel.Params,
   VeriTile.Dist.CellWrites,
   VeriTile.Dist.Complete,
   VeriTile.Dist.Config,
   VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Run,
   VeriTile.Dist.Schedule,
   VeriTile.Dist.ShmemReach]
