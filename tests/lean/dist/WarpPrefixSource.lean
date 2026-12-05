-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/gemm_rs_threadblock_swizzle.py:43-51
-- Licence: MIT
-- Changes: transcribed to Lean; test the imported source binding in a short, explicitly scoped per-lane caller.
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.WarpPrefixSource
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open VeriTile.Dist.Frontend.TritonExt.WarpPrefix

private def sig : CallSignature := { pointers := [("p", .i32)] }

/-- Retain the actual helper's scalar result and both runtime lane operands.
The first store exposes unequal contributions before the unspecified shuffle. -/
private def scan (p : RegionName) : Body :=
  with_local_jit_helpers in with_triton_signature sig in triton {
    with dl.simt_exec_region() as (lane, size):
      value = tl.cast(lane + 1, tl.int32)
      st(p + lane, value)
      result = warp_prefix_sum_kernel(value, lane, size)
      st(p + size + lane, result)
  }

mutual
private def shuffleCount : Node → Nat
  | .site s => match s.call with
    | .extra (.shuffle .up _ _ _) => 1
    | _ => 0
  | .loop _ _ b => shuffles b
  | .branch _ a b => shuffles a + shuffles b
  | _ => 0
private def shuffles : List Node → Nat
  | [] => 0
  | node :: rest => shuffleCount node + shuffles rest
end

set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
theorem retainedShuffleSites (p : RegionName) : shuffles (scan p).nodes = unrollFuel := by rfl'

private def cta : Cta := ⟨0, [0]⟩
private def args (lane : Nat) : LaunchArgs where
  agent := .thread cta 0 lane
  numRanks := 1
  symmetric := fun _ => Bool.true
  wholeCta := Bool.false
  threadCount := 3
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  handoffWords := some ⟨Frontend.RegionHandoff.perCta, Frontend.RegionHandoff.perCta_separated⟩

/-- Observe the actual source's input contributions, then check the next cut
still has no numerical projection because M7 does not interpret shuffle. -/
private noncomputable def contribution (lane : Nat) : Option (Event × Option MemCell × Bool) := do
  let a := args lane
  let first ← (scan "p").start.prepare a default
  let (_, rest) ← first.next
  let second ← rest.prepare a first.evaluated.state
  let (store, after) ← second.next
  return (store.head.event, store.head.store, (after.prepare a second.evaluated.state).isNone)

set_option maxRecDepth 20000 in
set_option maxHeartbeats 6000000 in
theorem threeDistinctInputs (lane : Fin 3) : contribution lane = some
    (.access .store ⟨.global 0, "p", lane⟩ (.atomic .gpu .relaxed),
      some ⟨.int, (lane.val : Int) + 1⟩, Bool.true) := by
  fin_cases lane <;> rfl'

-- A block-scoped transfer remains a CTA collective, even when a lane
-- branch is syntactically inside a SIMT source scope.
private def blockPut (dst src : RegionName) : Body := triton {
  libshmem_device.putmem_nbi_block(tl.cast(dst, tl.pointer_type(tl.int8)),
    tl.cast(src, tl.pointer_type(tl.int8)), 4, 1)
}

private def divergentPut (dst src : RegionName) : Body := triton {
  with dl.simt_exec_region() as (lane, size) {
    if lane == 0 {
      libshmem_device.putmem_nbi_block(tl.cast(dst, tl.pointer_type(tl.int8)),
        tl.cast(src, tl.pointer_type(tl.int8)), 4, 1)
    }
  }
}

private def blockArgs (a : Agent) (wholeCta : Bool) : LaunchArgs :=
  { args 0 with
    agent := a
    numRanks := 2
    wholeCta := wholeCta
    collectiveReady := fun _ => Bool.true
    byteRange := fun _ addr offset count =>
      some ((List.range count).map fun i => {addr with offset := addr.offset + offset.getD 0 + i}) }

set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
theorem divergentCollectiveStillRefused :
    ((blockPut "dst" "src").start.prepare (blockArgs (.cta cta) Bool.true) default).isSome = Bool.true ∧
    ((divergentPut "dst" "src").start.prepare (blockArgs (.thread cta 0 0) Bool.false) default).isNone
      = Bool.true := ⟨by rfl', by rfl'⟩

/-- error: local helper: missing argument -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_local_jit_helpers in with_triton_signature sig in triton {
    with dl.simt_exec_region() as (lane, size) {
      result = warp_prefix_sum_kernel(lane, size)
      st(p + lane, result)
    }
  }

/-- error: affine while requires a scalar counter < unchanged bound -/
#guard_msgs in
example (p : RegionName) : Body := with_triton_signature sig in triton {
  rank = dl.rank()
  i = 1
  while i < min(rank * 2, 64):
    i = i * 2
  tl.store(p, i)
}

-- The narrowly admitted source declaration cannot be reused to accept a
-- different unchecked non-affine loop or a different termination cap.
#check_failure (with_triton_params (value, lane_id, len) constexpr_args [] in triton {
  i = 1
  while i < min(len * 2, 64):
    val = __shfl_up_sync_i32(0xFFFFFFFF, value, i)
    if lane_id >= i:
      value += val
    i = i * 2
  return value
} : StatementJitFunction)

#axiomsClean retainedShuffleSites
#axiomsClean threeDistinctInputs
#axiomsClean divergentCollectiveStillRefused
#axiomsClean exactFuel
#axiomsClean sourceLoop
#axiomsClean counterFitsInt32
#axiomsClean guardWidening

end VeriTile.Tests.WarpPrefixSource
