import bench.dist.tutorials.T07.Proofs.AllSchedules
import VeriTile.Dist.Spec.ReduceScatter
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Top-level correctness statement for Tutorial 07 (repaired single-family NVSHMEM variant),
tying `AllSchedules.GlobalShape.expectedC` and `t07_implementsAll` to the signed S7.1
collective specification `VeriTile.Dist.allGatherGemm` (`allGatherGemm_eq`,
`allGatherGemm_apply`) in S3 real arithmetic (no floating-point rounding).

**Modelling premises (fused-hop option (b)):**
Inherits `GlobalShape.t07Launch`'s modelling premises from `Proofs/AllSchedules.lean`:
- Intra-node (`intraProgram`) and relay (`relayProgram`) hops are modelled as fused release
  transfers: the copy→signal order stands for the three registered `same_rank_current_stream_order`
  T07 uses (`t07CopyToSignal_checked`, `t07ForwardToSignal_checked`, and
  `t07LocalCopyToSignal_checked` in `documents/dist/PrimitiveSources.md` B3(b)), plus the open
  remote-visibility question for copy-engine writes released by `signal_op`, while the relay's
  same-stream `await_forward` → copy order is a further modelling premise with no registered
  B3(b) use row.
- The local bootstrap copy + signal (`07:507–509`) is folded into `InitData`.
- Each rank's sequential intra-node stream is modelled as independent per-pair agents.
`#print_trust_assumptions` reports `none` on the Lean model's theorems; these modelling
premises remain outside `#print_trust_assumptions`. -/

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

/-- **Whole-launch all-schedules `ImplementsAll` against signed S7.1 `allGatherGemm`**:
on every completed schedule of `g.t07Launch w` from any `InitData` state, every in-bounds
output cell `C[dst][r, c]` holds the signed S7.1 `allGatherGemm` value in an FP16-tagged
cell (S3 real arithmetic, no rounding). Subject to the fused-hop modelling premises
documented on `GlobalShape.t07Launch` (copy→signal standing for registered
`same_rank_current_stream_order` T07 uses `t07CopyToSignal_checked`,
`t07ForwardToSignal_checked`, `t07LocalCopyToSignal_checked` in `PrimitiveSources.md`
B3(b), the relay's unregistered same-stream `await_forward` → copy order as a further
modelling premise, open remote visibility of copy-engine writes released by `signal_op`,
local bootstrap folded into `InitData`, and independent per-pair intra-node agents). -/
theorem t07_implementsAll (g : GlobalShape) (w : CellWrites) {aIn bIn : Nat → Nat → Nat → ℝ}
    {init : DistState} (hinit : g.InitData aIn bIn init) :
    ImplementsAll (g.t07Launch w) init (fun final =>
      ∀ (dst : Fin g.w) (r c : Nat) (hr : r < g.M) (hc : c < g.N),
        final.mem.cell (g.cCell dst.val r c) =
          MemCell.of .fp16 (some (allGatherGemm (specA g aIn) (specB g bIn) dst
            (finProdFinEquiv
              (⟨r / g.rows, (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
               ⟨r % g.rows, Nat.mod_lt r g.posRows⟩),
             ⟨c, hc⟩, PUnit.unit)))) := by
  obtain ⟨hsafe, hpost⟩ := g.t07_implementsAll w hinit
  refine ⟨hsafe, fun sched final hrun hcomp dst r c hr hc => ?_⟩
  rw [← expectedC_eq_allGatherGemm g aIn bIn dst r c hr hc]
  exact hpost sched final hrun hcomp dst r c hr hc

#axiomsClean expectedC_eq_allGatherGemm
#axiomsClean t07_implementsAll
#print_trust_assumptions expectedC_eq_allGatherGemm
#print_trust_assumptions t07_implementsAll

end
end VeriTile.Bench.T07
