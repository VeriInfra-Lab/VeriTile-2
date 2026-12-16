import bench.dist.tutorials.T07.Proofs.AllSchedules
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Top-level correctness statement for Tutorial 07 (repaired single-family NVSHMEM variant,
Option (a2)), tying `AllSchedules.GlobalShape.expectedC` and `t07_implementsAll` to the signed
S7.1 collective specification `VeriTile.Dist.allGatherGemm` (`allGatherGemm_eq`,
`allGatherGemm_apply`) in S3 real arithmetic (no floating-point rounding).

**Synchronization & modelling notes (Option (a2)):**
- Every intra-node (`intraProgram`) and relay (`relayPutProgram`) hop in the repaired Python
  (`07-overlapping-allgather-gemm-fixed.py`) is a single `put_segment_signal` call
  (`libshmem_device.putmem_signal_block`, covered by signed E-NV8), eliminating the cross-engine
  visibility gap of split copy-then-signal hops (`cudaMemcpyAsync` followed by host `set_signal`
  in the pinned original, or by `nvshmemx_signal_op` in the earlier repaired listing), which
  NVSHMEM 3.6.5 does not document.
- The remaining same-rank stream ordering on the relay path (`await_forward` → `put_segment_signal`
  on `intranode_ag_stream`, `07-overlapping-allgather-gemm-fixed.py:372 → 379–387`, registered as
  `t07AwaitToPut_checked` in `documents/dist/PrimitiveSources.md` B3(b)) is wired directly through
  signed B3(b) (`order : g.RelayStreamOrder`, i.e., `Assumption.same_rank_current_stream_order`)
  and reported by `#print_trust_assumptions`.
- The local-only bootstrap copy + signal (`07-overlapping-allgather-gemm-fixed.py:544–545`,
  same rank `r` to rank `r`) is folded into `InitData`; no theorem instantiates a B3(b) use
  for it (`t07LocalCopyToSignal_checked` registers the pinned original's `T07:507 → 508–509`
  host `set_signal` site, not this one).
- Each rank's sequential intra-node stream is modelled as independent per-pair agents. -/

namespace VeriTile.Bench.T07
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T07.AllSchedules

noncomputable section

/-- Signed S7.1 left operand `A`: rank `q`, local row `i`, contraction index `k`. -/
def specA (g : GlobalShape) (aIn : Nat → Nat → Nat → ℝ) :
    RankTensor g.w (TileIndex [g.rows, g.K]) :=
  fun q idx => aIn q.val idx.1.val idx.2.1.val

/-- Signed S7.1 right operand `B`: destination rank `d`, contraction index `k`, column `c`
(transposed relative to the row-major `[N, K]` storage `bIn d c k`). -/
def specB (g : GlobalShape) (bIn : Nat → Nat → Nat → ℝ) :
    RankTensor g.w (TileIndex [g.K, g.N]) :=
  fun d idx => bIn d.val idx.2.1.val idx.1.val

/-- `GlobalShape.expectedC` equals the signed S7.1 `allGatherGemm` specification applied to
`specA g aIn` and `specB g bIn` (S3 real arithmetic, no rounding, stored in an FP16-tagged
cell). -/
theorem expectedC_eq_allGatherGemm (g : GlobalShape) (aIn bIn : Nat → Nat → Nat → ℝ)
    (dst : Fin g.w) (r c : Nat) (hr : r < g.M) (hc : c < g.N) :
    g.expectedC aIn bIn dst.val r c =
      MemCell.of .fp16 (some (allGatherGemm (specA g aIn) (specB g bIn) dst
        (finProdFinEquiv
          (⟨r / g.rows, (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
           ⟨r % g.rows, Nat.mod_lt r g.posRows⟩),
         ⟨c, hc⟩, PUnit.unit))) := by
  unfold GlobalShape.expectedC
  rw [allGatherGemm_apply]
  congr 1
  congr 1
  unfold gemmSum
  rw [Finset.sum_range]
  rfl

/-- Signed (K-T07.3, #163). **Whole-launch all-schedules `ImplementsAll` against signed S7.1 `allGatherGemm`**:
on every completed schedule of `g.t07Launch w` from any `InitData` state, every in-bounds
output cell `C[dst][r, c]` holds the signed S7.1 `allGatherGemm` value in an FP16-tagged
cell (S3 real arithmetic, no rounding). Every remote intra-node and relay hop is a single
E-NV8 `put_segment_signal` (`putmem_signal_block`); the relay's same-stream
`await_forward` → `put_segment_signal` order is wired via signed B3(b)
`order : g.RelayStreamOrder` (`Assumption.same_rank_current_stream_order`, reported by
`#print_trust_assumptions`). -/
theorem t07_implementsAll (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {init : DistState} (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    ImplementsAll (g.t07Launch w) init (fun final =>
      ∀ (dst : Fin g.w) (r c : Nat) (hr : r < g.M) (hc : c < g.N),
        final.mem.cell (g.cCell dst.val r c) =
          MemCell.of .fp16 (some (allGatherGemm (specA g aIn) (specB g bIn) dst
            (finProdFinEquiv
              (⟨r / g.rows, (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
               ⟨r % g.rows, Nat.mod_lt r g.posRows⟩),
             ⟨c, hc⟩, PUnit.unit)))) := by
  obtain ⟨hsafe, hpost⟩ := g.t07_implementsAll w hinit order
  refine ⟨hsafe, fun sched final hrun hcomp dst r c hr hc => ?_⟩
  rw [← expectedC_eq_allGatherGemm g aIn bIn dst r c hr hc]
  exact hpost sched final hrun hcomp dst r c hr hc

#axiomsClean expectedC_eq_allGatherGemm
#axiomsClean t07_implementsAll
#print_trust_assumptions expectedC_eq_allGatherGemm
#print_trust_assumptions t07_implementsAll

end
end VeriTile.Bench.T07

#stmtSurfaceSubset VeriTile.Bench.T07.t07_implementsAll ⊆
  [VeriTile.Bench.T07.AllSchedules.GlobalShape,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.InitData,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.K, VeriTile.Bench.T07.AllSchedules.GlobalShape.M,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.N,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.RelayStreamOrder,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.T07PC,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.cCell,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.posRows,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.rows,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.t07Launch,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.w, VeriTile.Bench.T07.specA,
   VeriTile.Bench.T07.specB, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Machine.mem, VeriTile.Dist.allGatherGemm,
   VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of, VeriTile.Triton.TileDType.fp16,
   VeriTile.Triton.TileIndex]
