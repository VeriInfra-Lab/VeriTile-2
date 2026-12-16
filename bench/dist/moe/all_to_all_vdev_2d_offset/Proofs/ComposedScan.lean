import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ComposedTables
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanWitnesses

/-! The rank-local scan cut in D2. Its only input table is the outer state's
out_splits. Allocate private lane registers and scratch, run the compiled
flat scan and copy the resulting local offsets back into the outer CTA view.
The abstraction is at segment granularity. The outer scheduler does not
interleave individual lane steps with unrelated CTAs. -/
namespace VeriTile.Bench.AllToAllVdev2DOffset.Composed
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart Collapsed
open PerThreadModel PerThreadBehaves PerThreadHeadline FinalMemory
noncomputable section

open ScanExec ScanLanes ScanWitnesses ScanI32
attribute [local instance] Classical.propDecidable

structure Shape where
  dtype : SourceDType
  warps : Nat
  positive : 0 < warps
  bound : warps ≤ 32
  align : Nat
  flat : align ≤ 1

def Shape.threads (b : Shape) := b.warps * 32

theorem Shape.two (b : Shape) : 2 ≤ b.threads := by
  unfold threads
  have := b.positive
  omega

def config (b : Shape) (P : Params) (r : Fin 2) : ScanConfig :=
  ScanConfig.ofV1 ⟨r.val, [0]⟩ 2 r.isLt rfl b.dtype
    "prof" "in_splits" "out_splits" "local_split_offset" "partial_sum" "sig" "recv" "send"
    (fun _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ _ => rfl)
    (by decide) (by decide) (by decide) b.align b.warps b.flat b.positive b.bound
    P.route.M (if P.rankInRow then P.E else 2) Bool.true

/-- These are the caller registers (D2:231–234). The extracted prelude
itself swaps them at the call to the scan. -/
theorem source_nodes (b : Shape) (P : Params) (r : Fin 2) (stride : Nat) :
    (config b P r).compiledNodes =
      ScanExtract.v1CompiledScanNodes b.dtype "prof" "in_splits" "out_splits"
        "local_split_offset" "partial_sum" "sig" "recv" "send"
        stride P.E b.align b.warps P.rankInRow Bool.true := by
  rw [ScanExtract.v1CompiledScanNodes_eq]
  rfl

theorem count (b : Shape) (P : Params) (r : Fin 2) : (config b P r).nsplits = P.nsplits := by
  simp only [config, ScanConfig.ofV1, ScanConfig.nsplits, Params.nsplits, Params.route, Route.nsplits, Route.M]
  cases P.rankInRow <;> simp [Nat.mul_comm]

variable (b : Shape) (P : Params) (reach : ShmemReach) (w : CellWrites) (r : Fin 2) (s : DistState)

def lanes : Launch ScanCursor :=
  scanLanesLaunch (config b P r) (exactScanOracle Bool.true P.nsplits b.warps (splits r s)) reach w

/-- The inner run starts from a staged image. Only the cursor's
`out_splits` values are copied as integer cells. All other cells start
at integer zero and the lane registers are initialized separately. -/
def laneInput := mkScanInitState (config b P r) (splits r s)

theorem laneInput_cell (j : Nat) :
    (laneInput b P r s).cell ((config b P r).outsAddr j) =
      .of .int (splits r s j : Int) := by
  simp [laneInput, mkScanInitState, ScanConfig.outsAddr]

theorem run_scan (h : InRange P r s) :
    Completes (lanes b P reach w r s) (laneInput b P r s) ∧
    ImplementsAll (lanes b P reach w r s) (laneInput b P r s)
      (fun f => ∀ j < P.nsplits,
        f.mem.cell ((config b P r).locAddr j) = .of .int (Route.exclScan (splits r s) j : Int) ∧
        FitsI32 (Route.exclScan (splits r s) j : Int)) := by
  have initial := mkScanInitState_valid (config b P r) (splits r s)
  have fit : Route.exclScan (splits r s) (config b P r).nsplits < 2 ^ 31 := by
    rw [count]; exact h
  have oracle : ScanOraclePremiseI32 (config b P r).hasInputOff (config b P r).nsplits
      (config b P r).numWarps (splits r s)
      (exactScanOracle Bool.true P.nsplits b.warps (splits r s)) := by
    rw [count]; exact exactScanOracle_satisfies Bool.true _ _ b.positive _
  refine ⟨scan_completes initial fit oracle, ?_⟩
  have ok := scan_implementsAll (reach := reach) (cells := w) initial fit oracle
  exact ⟨ok.1, fun sc f run complete j hj =>
    ok.2 sc f run complete j (by rw [count]; exact hj)⟩

/-- Select a real completed execution. Its projected table is independent of
the schedule by run_scan. No table or schedule is required from the caller. -/
def result (h : InRange P r s) : Config ScanCursor :=
  (run_scan b P reach w r s h).1.choose_spec.choose

theorem result_run (h : InRange P r s) :
    ∃ sc, Run (lanes b P reach w r s) ((lanes b P reach w r s).initial (laneInput b P r s))
      sc (result b P reach w r s h) ∧ Complete (result b P reach w r s h) := by
  have ok := (run_scan b P reach w r s h).1
  exact ⟨ok.choose, ok.choose_spec.choose_spec.1, ok.choose_spec.choose_spec.2.1⟩

def copyResult (f : Config ScanCursor) : Option DistState :=
  copyOffsets P r s (memTable (config b P r) f)

theorem copyResult_eq (h : InRange P r s) {sc f}
    (run : Run (lanes b P reach w r s)
      ((lanes b P reach w r s).initial (laneInput b P r s)) sc f) (complete : Complete f) :
    copyResult b P r s f = (scanSeg P r).run s := by
  have tab := (run_scan b P reach w r s h).2.2 sc f run complete
  apply copyOffsets_eq
  intro j hj
  rw [memTable, (tab j hj).1]
  rfl

def scanRun : Option DistState :=
  if h : InRange P r s then copyResult b P r s (result b P reach w r s h) else none

theorem scanRun_eq : scanRun b P reach w r s =
    if InRange P r s then (scanSeg P r).run s else none := by
  by_cases h : InRange P r s
  · obtain ⟨_,run,complete⟩ := result_run b P reach w r s h
    rw [scanRun, dif_pos h, if_pos h]
    exact copyResult_eq b P reach w r s h run complete
  · rw [scanRun, dif_neg h, if_neg h]

#axiomsClean source_nodes
#axiomsClean result_run
#axiomsClean copyResult_eq
#axiomsClean scanRun_eq

end
end VeriTile.Bench.AllToAllVdev2DOffset.Composed
