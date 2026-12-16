import bench.nanogpt.attention.triton.Backward.Kernels
import bench.nanogpt.attention.triton.Backward.Events
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.NanoGPT.Attention.Backward
open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward VeriTile.Equiv.AtomicEvents
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (Regions Tensors Inputs rowOff blockOff distinct)

/-- One (batch, head) launch as `backward` in kernels.py binds it: every program reads
the whole query sequence of `M` rows, and the `N` key/value blocks of width `B` cover
`N_CTX = B * N` keys. -/
noncomputable def kernel {M D B N : Nat} (r : Regions) (x : Tensors M D B N) : ComputeKernel :=
  causal_backward r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV x.scale M D B (B * N)

set_option maxRecDepth 100000
set_option maxHeartbeats 4000000

theorem projection_ok {M D B N : Nat} (r : Regions) (x : Tensors M D B N) :
    (kernel r x).toAlgorithm? = .ok (kernel r x).toAlgKernel := by rfl'

/-- The typed FP32 quotation of the Python body projects to the FA-1 causal
backward kernel that `CausalEvents` executes. -/
theorem kernel_eq {M D B N : Nat} (r : Regions) (x : Tensors M D B N) :
    (kernel r x).toAlgKernel = CausalEvents.kernel r x := by
  with_unfolding_all rfl

/-- The source kernel's whole-grid backward: every key/value-block program completes;
in every permutation of all programs' computed atomic events, each dQ cell gains the
causal reference value; each dK/dV cell is read back in its unique owner and preserved
by every other program; and every program preserves the five input tensors. -/
theorem backward_correct {M D B N : Nat} (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r) (hB : 0 < B) (hD : 0 < D)
    (zero : ∀ a : TileIndex [M,D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N),
      Nonempty (Kernel.ProgramRun (kernel r x).toAlgKernel (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) →
        Kernel.ProgramRun (kernel r x).toAlgKernel (tokenGrid N) s i,
      let bw := attentionBackwardRealCausal x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M,D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B,D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) := by
  rw [kernel_eq]
  exact CausalEvents.causal_correct r x s inputs apart hB hD zero

#axiomsClean projection_ok
#axiomsClean kernel_eq
#axiomsClean backward_correct

end VeriTile.Bench.NanoGPT.Attention.Backward
