import bench.dist.moe.ControlKernels
import bench.dist.moe.moe_reduce_rs.Kernels
import bench.dist.moe.moe_reduce_ar.Kernels
import VeriTile.Dist.Frontend.TritonExt.MoeControls
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.MoeReturn
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.MoeControls VeriTile.Dist.Frontend.TritonExt.SourceHelpers

private def sig : CallSignature := {}
private def compute : ComputeKernel :=
  with_moe_controls in with_local_jit_helpers in with_triton_signature sig in triton {
    pid = tl.program_id(axis=0)
    if pid >= 1:
      return
    after = tl.program_id(axis=0)
  }

/-- Both observable assignments following the source return are guarded. -/
theorem guardsEntireSuffix :
    (with_moe_controls in with_local_jit_helpers in with_triton_signature sig in triton {
      pid = tl.program_id(axis=0)
      if pid >= 1:
        return
      first = tl.program_id(axis=0)
      second = first + 1
    } : ComputeKernel) =
    (with_local_jit_helpers in with_triton_signature sig in triton {
      pid = tl.program_id(axis=0)
      if tl.logical_not(pid >= 1):
        first = tl.program_id(axis=0)
        second = first + 1
    } : ComputeKernel) := rfl

#axiomsClean guardsEntireSuffix

private def signalSig : CallSignature where
  pointers := [("p", .i32)]
private def distributed (p : RegionName) : Body :=
  with_moe_controls in with_local_jit_helpers in with_triton_signature signalSig in triton {
    pid = tl.program_id(axis=0)
    if pid >= 1:
      return
    dl.notify(p, 0, signal=1, sig_op="set", comm_scope="intra_node")
  }

private def state (pid : Nat) : BlockState :=
  { (default : BlockState) with pids := fun _ => pid, mem := fun _ _ => .of .nat 0 }
private def args : LaunchArgs :=
  { agent := .cta ⟨0, [0]⟩, numRanks := 1, symmetric := fun _ => Bool.true,
    signalRegion := fun p => if p.region = "counter" then some .int32 else none
    waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true }

private noncomputable def assignmentRan (pid : Nat) : Option Bool := do
  let f ← exec compute.toAlgKernel (state pid)
  return (f.regs .nat [] "after").isSome

private noncomputable def issued (pid : Nat) : Option Bool := do
  let cut ← (distributed "counter").start.prepare args (state pid)
  return cut.next.isSome

set_option maxRecDepth 8192 in
theorem bothPaths : assignmentRan 0 = some Bool.true ∧ assignmentRan 1 = some Bool.false ∧
    issued 0 = some Bool.true ∧ issued 1 = some Bool.false := by
  constructor
  · simp [assignmentRan, compute, ComputeKernel.toAlgKernel, exec, stepStmts, stepStmt, evalOp, state,
      ComparableDType.ge, BlockState.setReg, Tile.scalar, -Tile.scalar_eta]
  constructor
  · simp [assignmentRan, compute, ComputeKernel.toAlgKernel, exec, stepStmts, stepStmt, evalOp, state,
      ComparableDType.ge, BlockState.setReg, Tile.scalar, -Tile.scalar_eta]
    rfl
  exact ⟨by rfl', by rfl'⟩

#axiomsClean bothPaths

section
variable
    (a b out scale gather expert m counter flag : RegionName)
    (n k e am ak be bk bn cm cn : Int) (addressOf : RegionName → UInt64)
    (args : LaunchArgs) (count : Nat) (initial : DistState)
    (source other : Set Addr) (w : Frontend.RegionHandoff.Words)
    (valid : w.Valid initial source other)
    (inputs : ∀ c t, args.agent = .cta c → t < count →
      (initial.context (.thread c 0 t)).regs = (initial.context (.cta c)).regs ∧
      (initial.context (.thread c 0 t)).numPids = (initial.context (.cta c)).numPids)

set_option maxRecDepth 16000 in
/-- The loaded-M D4 producer has no launch-derived A14 roster. -/
theorem d4ProducerNoRegionRoster :
    let producerBody := Bench.MoE.D4.moe_gather_rs_grouped_gemm_kernel.kernel
      a b out scale gather expert m counter flag n k e am ak be bk bn cm cn addressOf
    producerBody.regionPrograms args count initial source other w valid inputs = none := rfl

/-- The terminal counter publication has no launch-derived A14 roster. -/
theorem nonPersistentPublishNoRegionRoster :
    let publish := Bench.MoeReduceRS.nonPersistentPublish counter flag
    publish.regionPrograms args count initial source other w valid inputs = none := rfl

/-- A14 exception E3 (signed 2026-12-06): the terminal D5 counter publication
has no launch-derived A14 roster. -/
theorem d5NonPersistentPublishNoRegionRoster :
    let publish := Bench.MoeReduceAR.nonPersistentPublish counter flag
    publish.regionPrograms args count initial source other w valid inputs = none := rfl

/-- A14 exception E4 (signed 2026-12-06, source correspondence only): the D5
persistent-loop publication excerpt has no launch-derived A14 roster. -/
theorem d5PersistentPublishNoRegionRoster :
    let publish := Bench.MoeReduceAR.persistentPublish counter flag
    publish.regionPrograms args count initial source other w valid inputs = none := rfl

end

#axiomsClean d4ProducerNoRegionRoster
#axiomsClean nonPersistentPublishNoRegionRoster
#axiomsClean d5NonPersistentPublishNoRegionRoster
#axiomsClean d5PersistentPublishNoRegionRoster

set_option maxRecDepth 16000 in
/-- Neither the loaded-M D4 producer nor its final publication slice is a
launch-determined region. Even valid handoff words cannot produce an A14
roster for either ordinary quotation. -/
theorem producerHasNoRegionRoster
    (a b out scale gather expert m counter flag : RegionName)
    (n k e am ak be bk bn cm cn : Int) (addressOf : RegionName → UInt64)
    (args : LaunchArgs) (count : Nat) (initial : DistState)
    (source other : Set Addr) (w : Frontend.RegionHandoff.Words)
    (valid : w.Valid initial source other)
    (inputs : ∀ c t, args.agent = .cta c → t < count →
      (initial.context (.thread c 0 t)).regs = (initial.context (.cta c)).regs ∧
      (initial.context (.thread c 0 t)).numPids = (initial.context (.cta c)).numPids) :
    let producerBody := Bench.MoE.D4.moe_gather_rs_grouped_gemm_kernel.kernel
      a b out scale gather expert m counter flag n k e am ak be bk bn cm cn addressOf
    let publish := Bench.MoeReduceRS.nonPersistentPublish counter flag
    producerBody.regionPrograms args count initial source other w valid inputs = none ∧
    publish.regionPrograms args count initial source other w valid inputs = none := ⟨rfl, rfl⟩

#axiomsClean producerHasNoRegionRoster

/-- error: MoE early return requires a top-level guard whose sole statement is a bare return -/
#guard_msgs in
private def nested : ComputeKernel :=
  with_moe_controls in with_local_jit_helpers in with_triton_signature sig in triton {
    for i in range(3):
      if i >= 1:
        return
    after = tl.program_id(axis=0)
  }

-- #1213 (owner decision list ec, item 5): latent D5 persistent quotation
-- (`bench/dist/moe/moe_reduce_ar/SourceCases.lean.in:254-260`, pinned D5:479-485).
-- Once the GEMM parse gap in `moe_gather_ar_grouped_gemm_persistent_kernel` is
-- closed, its loop-nested `thread_idx = tid(axis=0)` publication must be refused
-- at default A14 rather than silently taking the ordinary CTA-program reading.
private def d5PersistentTailSig : CallSignature where
  pointers := [("counter_ptr", .i32), ("barrier_ptr", .i32)]
  scalars := [("total_blocks", .integer), ("NUM_SMS", .integer), ("group_id", .integer),
              ("num_block_m", .integer), ("tiles_n_this_group", .integer)]

/-- error: TritonDist: unsupported tid() use outside a SIMT region or recognized A14 thread-0 form -/
#guard_msgs in
example (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature d5PersistentTailSig in triton {
    sm_id = tl.program_id(axis=0)
    for pid in range(sm_id, total_blocks, NUM_SMS):
        thread_idx = tid(axis=0)
        __syncthreads()
        if thread_idx == 0:
            count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")
            if count == num_block_m * tiles_n_this_group - 1:
                atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
                tl.store(counter_ptr + group_id, 0)
  }

end VeriTile.Tests.MoeReturn
