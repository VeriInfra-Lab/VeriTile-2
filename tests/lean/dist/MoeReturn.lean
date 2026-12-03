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

/-- error: MoE early return requires a top-level guard whose sole statement is a bare return -/
#guard_msgs in
private def nested : ComputeKernel :=
  with_moe_controls in with_local_jit_helpers in with_triton_signature sig in triton {
    for i in range(3):
      if i >= 1:
        return
    after = tl.program_id(axis=0)
  }

end VeriTile.Tests.MoeReturn
