import VeriTile.Examples.FlashAttention2
import bench.nanogpt.attention.triton.Backward.NonCausalEvents
import bench.nanogpt.attention.triton.Backward.NonCausalNonzero
import bench.nanogpt.attention.triton.Backward.CausalNonzero
import VeriTile.Meta.StatementAudit

/-! Event-level restatements for all FA-2 grid-launched backward surfaces
(#790 Q1(b), F3: manifest rows 91, 92, 93, 95, 97, 98, 99, 100, 101).

Covers both the FA-2 aliases of the FA-1 atomic backward kernels (rows 91–93,
100–101) and the FA-2-specific two-block partition kernels in both 2D and
4D-slice form (rows 95, 97, 98, 99), together with non-vacuous nonzero
two-block partition witnesses.

No `GridLaunchedAtomic`, `hNoOrdinaryWrite`, or `hAtomicContrib` appears. Each
program completes, every permutation of its computed atomic events accumulates
the FA-2 `dQ` specification, ordinary `dK`/`dV` cells are read back by their
unique owner and preserved byte-for-byte by every other program, and every
program preserves all five physical input tensors. -/

namespace VeriTile.Bench.NanoGPT.Attention.FA2Events

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward
open VeriTile.Equiv.AtomicEvents
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (Regions Tensors Inputs rowOff blockOff distinct)
open scoped BigOperators

/-- Non-causal FA-2 atomic backward kernel (rows 91, 92). -/
noncomputable abbrev fa2Kernel (r : Regions) (x : Tensors M D B N) : Kernel :=
  (fa2BackwardAtomicDQKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B N x.scale).toAlgKernel

/-- Causal FA-2 atomic backward kernel (row 100). -/
noncomputable abbrev fa2CausalKernel (r : Regions) (x : Tensors M D B N) : Kernel :=
  (fa2BackwardAtomicDQCausalKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B N x.scale).toAlgKernel

/-- Event-level full FA-2 non-causal backward correctness (rows 91, 92). -/
theorem fa2_noncausal_correct (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r) (hB : 0 < B) (hD : 0 < D)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun (fa2Kernel r x) (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun (fa2Kernel r x) (tokenGrid N) s i,
      let bw := fa2BackwardReal x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) := by
  simpa [fa2Kernel, fa2BackwardAtomicDQKernel, fa2BackwardReal] using
    NonCausalEvents.noncausal_correct r x s inputs apart hB hD zero

/-- Event-level two-block FA-2 non-causal backward correctness (row 93). -/
theorem fa2_twoBlock_noncausal_correct (r : Regions) (x : Tensors M D B 2) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r) (hB : 0 < B) (hD : 0 < D)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid 2), Nonempty (Kernel.ProgramRun (fa2Kernel r x) (tokenGrid 2) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun (fa2Kernel r x) (tokenGrid 2) s i,
      let bw := fa2BackwardReal x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid 2)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B 2 b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid 2), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) :=
  fa2_noncausal_correct r x s inputs apart hB hD zero

/-- Event-level full FA-2 causal backward correctness (row 100). -/
theorem fa2_causal_correct (r : Regions) (x : Tensors M D B N) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r) (hB : 0 < B) (hD : 0 < D)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid N), Nonempty (Kernel.ProgramRun (fa2CausalKernel r x) (tokenGrid N) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid N)) → Kernel.ProgramRun (fa2CausalKernel r x) (tokenGrid N) s i,
      let bw := fa2BackwardCausalReal x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid N)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B N b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid N), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) := by
  simpa [fa2CausalKernel, fa2BackwardAtomicDQCausalKernel, fa2BackwardCausalReal] using
    CausalEvents.causal_correct r x s inputs apart hB hD zero

/-- Event-level two-block FA-2 causal backward correctness (row 101). -/
theorem fa2_twoBlock_causal_correct (r : Regions) (x : Tensors M D B 2) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r) (hB : 0 < B) (hD : 0 < D)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid 2), Nonempty (Kernel.ProgramRun (fa2CausalKernel r x) (tokenGrid 2) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun (fa2CausalKernel r x) (tokenGrid 2) s i,
      let bw := fa2BackwardCausalReal x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid 2)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B 2 b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid 2), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) :=
  fa2_causal_correct r x s inputs apart hB hD zero

/-- Non-causal FA-2-specific two-block partition kernel (rows 95, 98). -/
noncomputable abbrev fa2PartitionKernel (r : Regions) (x : Tensors M D B 2) : Kernel :=
  (fa2BackwardAtomicDQTwoBlockPartitionKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B x.scale).toAlgKernel

/-- Causal FA-2-specific two-block partition kernel (rows 97, 99). -/
noncomputable abbrev fa2CausalPartitionKernel (r : Regions) (x : Tensors M D B 2) : Kernel :=
  (fa2BackwardAtomicDQCausalTwoBlockPartitionKernel r.q r.k r.v r.dO r.lse r.dQ r.dK r.dV
    M D B x.scale).toAlgKernel

/-- Event-level non-causal FA-2 two-block partition kernel correctness (row 95). -/
theorem fa2Partition_twoBlock_noncausal_correct (r : Regions) (x : Tensors M D B 2) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r) (hB : 0 < B) (hD : 0 < D)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid 2), Nonempty (Kernel.ProgramRun (fa2PartitionKernel r x) (tokenGrid 2) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun (fa2PartitionKernel r x) (tokenGrid 2) s i,
      let bw := fa2BackwardReal x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid 2)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B 2 b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid 2), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) := by
  simpa [fa2PartitionKernel, fa2BackwardAtomicDQTwoBlockPartitionKernel,
    fa2BackwardAtomicDQTwoBlockKernel, fa2BackwardAtomicDQKernel, fa2BackwardReal] using
    NonCausalEvents.noncausal_correct r x s inputs apart hB hD zero

/-- Event-level causal FA-2 two-block partition kernel correctness (row 97). -/
theorem fa2Partition_twoBlock_causal_correct (r : Regions) (x : Tensors M D B 2) (s : BlockState)
    (inputs : Inputs r x s) (apart : distinct r) (hB : 0 < B) (hD : 0 < D)
    (zero : ∀ a : TileIndex [M, D], s.readMem r.dQ (rowOff a) = 0) :
    (∀ i : GridIndex (tokenGrid 2), Nonempty (Kernel.ProgramRun (fa2CausalPartitionKernel r x) (tokenGrid 2) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun (fa2CausalPartitionKernel r x) (tokenGrid 2) s i,
      let bw := fa2BackwardCausalReal x.q x.k x.v x.dO x.lse x.scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [M, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) = bw.dQ a) ∧
      (∀ (i : GridIndex (tokenGrid 2)) (a : TileIndex [B, D]),
        let b := tokenOf i
        let addr := blockOff B D b.val a
        let row := StreamingAccumulator.blockIndex B 2 b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid 2), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r x (runs i).final) := by
  simpa [fa2CausalPartitionKernel, fa2BackwardAtomicDQCausalTwoBlockPartitionKernel,
    fa2BackwardCausalReal] using
    CausalEvents.causal_correct r x s inputs apart hB hD zero

/-- Helper: pack one `(bh, hd)` slice of a 4D `(Batch, Heads, S, D)` attention
backward problem into `Tensors`. -/
def sliceTensors {Batch Heads S_q Bk D : Nat}
    (Q : TileIndex [Batch, Heads, S_q, D] → ℝ)
    (K V : TileIndex [Batch, Heads, Bk * 2, D] → ℝ)
    (dO : TileIndex [Batch, Heads, S_q, D] → ℝ)
    (LSE : TileIndex [Batch, Heads, S_q] → ℝ)
    (scale : ℝ) (bh : Fin Batch) (hd : Fin Heads) : Tensors S_q D Bk 2 :=
  ⟨Examples.sliceBH Q bh hd, Examples.sliceBH K bh hd, Examples.sliceBH V bh hd,
   Examples.sliceBH dO bh hd, FA1Backward.sliceBHLSE LSE bh hd, scale⟩

/-- Event-level 4D-slice non-causal FA-2 two-block partition correctness (row 98). -/
theorem fa2Partition_twoBlock_noncausal_4D_slice_correct
    {Batch Heads S_q Bk D : Nat} (r : Regions)
    (Q : TileIndex [Batch, Heads, S_q, D] → ℝ)
    (K V : TileIndex [Batch, Heads, Bk * 2, D] → ℝ)
    (dO : TileIndex [Batch, Heads, S_q, D] → ℝ)
    (LSE : TileIndex [Batch, Heads, S_q] → ℝ)
    (scale : ℝ) (bh : Fin Batch) (hd : Fin Heads) (s : BlockState)
    (inputs : Inputs r (sliceTensors Q K V dO LSE scale bh hd) s)
    (apart : distinct r) (hB : 0 < Bk) (hD : 0 < D)
    (zero : ∀ a : TileIndex [S_q, D], s.readMem r.dQ (rowOff a) = 0) :
    let xSlice := sliceTensors Q K V dO LSE scale bh hd
    (∀ i : GridIndex (tokenGrid 2), Nonempty (Kernel.ProgramRun (fa2PartitionKernel r xSlice) (tokenGrid 2) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun (fa2PartitionKernel r xSlice) (tokenGrid 2) s i,
      let bw := fa2BackwardReal4D Q K V dO LSE scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [S_q, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) =
          bw.dQ (bh, hd, a.1, a.2.1, PUnit.unit)) ∧
      (∀ (i : GridIndex (tokenGrid 2)) (a : TileIndex [Bk, D]),
        let b := tokenOf i
        let addr := blockOff Bk D b.val a
        let row := StreamingAccumulator.blockIndex Bk 2 b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (bh, hd, row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (bh, hd, row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid 2), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r xSlice (runs i).final) := by
  simpa [sliceTensors, fa2BackwardReal4D, FA1Backward.attentionBackwardReal4D,
    fa2BackwardReal, FA1Backward.attentionBackwardReal] using
    fa2Partition_twoBlock_noncausal_correct r (sliceTensors Q K V dO LSE scale bh hd)
      s inputs apart hB hD zero

/-- Event-level 4D-slice causal FA-2 two-block partition correctness (row 99). -/
theorem fa2Partition_twoBlock_causal_4D_slice_correct
    {Batch Heads S_q Bk D : Nat} (r : Regions)
    (Q : TileIndex [Batch, Heads, S_q, D] → ℝ)
    (K V : TileIndex [Batch, Heads, Bk * 2, D] → ℝ)
    (dO : TileIndex [Batch, Heads, S_q, D] → ℝ)
    (LSE : TileIndex [Batch, Heads, S_q] → ℝ)
    (scale : ℝ) (bh : Fin Batch) (hd : Fin Heads) (s : BlockState)
    (inputs : Inputs r (sliceTensors Q K V dO LSE scale bh hd) s)
    (apart : distinct r) (hB : 0 < Bk) (hD : 0 < D)
    (zero : ∀ a : TileIndex [S_q, D], s.readMem r.dQ (rowOff a) = 0) :
    let xSlice := sliceTensors Q K V dO LSE scale bh hd
    (∀ i : GridIndex (tokenGrid 2), Nonempty (Kernel.ProgramRun (fa2CausalPartitionKernel r xSlice) (tokenGrid 2) s i)) ∧
    ∀ runs : (i : GridIndex (tokenGrid 2)) → Kernel.ProgramRun (fa2CausalPartitionKernel r xSlice) (tokenGrid 2) s i,
      let bw := fa2BackwardCausalReal4D Q K V dO LSE scale
      (∀ sched : Trace, sched.Perm (allEvents runs) → ∀ a : TileIndex [S_q, D],
        s.readMem r.dQ (rowOff a) + sched.atomicAddRealSum (r.dQ, rowOff a) =
          bw.dQ (bh, hd, a.1, a.2.1, PUnit.unit)) ∧
      (∀ (i : GridIndex (tokenGrid 2)) (a : TileIndex [Bk, D]),
        let b := tokenOf i
        let addr := blockOff Bk D b.val a
        let row := StreamingAccumulator.blockIndex Bk 2 b.val b.isLt a.1
        (runs i).final.readMem r.dK addr = bw.dK (bh, hd, row, a.2.1, PUnit.unit) ∧
        (runs i).final.readMem r.dV addr = bw.dV (bh, hd, row, a.2.1, PUnit.unit) ∧
        ∀ j : GridIndex (tokenGrid 2), j ≠ i →
          (runs j).final.mem r.dK addr = s.mem r.dK addr ∧
          (runs j).final.mem r.dV addr = s.mem r.dV addr) ∧
      (∀ i, Inputs r xSlice (runs i).final) := by
  simpa [sliceTensors, fa2BackwardCausalReal4D, FA1Backward.attentionBackwardReal4DCausal,
    FA1Backward.attentionBackwardReal4DMasked, fa2BackwardCausalReal,
    FA1Backward.attentionBackwardRealCausal] using
    fa2Partition_twoBlock_causal_correct r (sliceTensors Q K V dO LSE scale bh hd)
      s inputs apart hB hD zero

/-- Non-vacuous nonzero two-block witness for the FA-2 non-causal partition
kernel (row 95). -/
theorem fa2Partition_noncausal_nonzero :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (fa2PartitionKernel NonCausalNonzero.regions NonCausalNonzero.sample)
          (tokenGrid 2) NonCausalNonzero.initial i,
      0 < (allEvents runs).atomicAddRealSum (NonCausalNonzero.regions.dQ, rowOff NonCausalNonzero.last) ∧
      ∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum (NonCausalNonzero.regions.dQ, rowOff NonCausalNonzero.last) =
          Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
  simpa [fa2PartitionKernel, fa2BackwardAtomicDQTwoBlockPartitionKernel,
    NonCausalEvents.kernel] using NonCausalNonzero.nonzero_run

/-- Non-vacuous nonzero two-block witness for the FA-2 causal partition kernel
(row 97). -/
theorem fa2Partition_causal_nonzero :
    ∃ runs : (i : GridIndex (tokenGrid 2)) →
        Kernel.ProgramRun (fa2CausalPartitionKernel CausalNonzero.regions CausalNonzero.sample)
          (tokenGrid 2) CausalNonzero.initial i,
      0 < (allEvents runs).atomicAddRealSum (CausalNonzero.regions.dQ, rowOff CausalNonzero.last) ∧
      ∀ tr : Trace, tr.Perm (allEvents runs) →
        tr.atomicAddRealSum (CausalNonzero.regions.dQ, rowOff CausalNonzero.last) =
          Real.exp 1 / (1 + Real.exp 1) ^ 2 := by
  simpa [fa2CausalPartitionKernel, fa2BackwardAtomicDQCausalTwoBlockPartitionKernel,
    CausalEvents.kernel] using CausalNonzero.nonzero_run

#axiomsClean fa2_noncausal_correct
#axiomsClean fa2_twoBlock_noncausal_correct
#axiomsClean fa2_causal_correct
#axiomsClean fa2_twoBlock_causal_correct
#axiomsClean fa2Partition_twoBlock_noncausal_correct
#axiomsClean fa2Partition_twoBlock_causal_correct
#axiomsClean fa2Partition_twoBlock_noncausal_4D_slice_correct
#axiomsClean fa2Partition_twoBlock_causal_4D_slice_correct
#axiomsClean fa2Partition_noncausal_nonzero
#axiomsClean fa2Partition_causal_nonzero

end VeriTile.Bench.NanoGPT.Attention.FA2Events
