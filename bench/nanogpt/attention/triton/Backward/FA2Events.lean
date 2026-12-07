import VeriTile.Examples.FlashAttention2
import bench.nanogpt.attention.triton.Backward.NonCausalEvents
import VeriTile.Meta.StatementAudit

/-! Event-level restatements for the FA-2 grid-launched backward surfaces that
alias the FA-1 atomic backward kernels (#790 Q1(b), F3: manifest rows 91, 92,
93, 100, 101).

No `GridLaunchedAtomic`, `hNoOrdinaryWrite`, or `hAtomicContrib` appears. Each
program completes, every permutation of its computed atomic events accumulates
the FA-2 `dQ` specification, ordinary `dK`/`dV` cells are read back by their
unique owner and preserved byte-for-byte by every other program, and every
program preserves all five physical input tensors. -/

namespace VeriTile.Bench.NanoGPT.Attention.FA2Events

open VeriTile.Triton VeriTile.Examples VeriTile.Examples.FA1Backward
open VeriTile.Bench.NanoGPT.Embedding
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

#axiomsClean fa2_noncausal_correct
#axiomsClean fa2_twoBlock_noncausal_correct
#axiomsClean fa2_causal_correct
#axiomsClean fa2_twoBlock_causal_correct

end VeriTile.Bench.NanoGPT.Attention.FA2Events
