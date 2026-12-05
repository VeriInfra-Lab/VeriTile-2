import VeriTile.Dist.Frontend.TritonDist.LaneSource
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.LaneSource
open VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonDist.LaneSource

private def sig : CallSignature := {pointers := [("p", .i32)]}

/-- A lazy Python conditional containing a distributed load becomes an actual
branch in the already admitted lane scope. No unconditional load is inserted. -/
private def selected (p : RegionName) : Body := with_lane_source in with_triton_signature sig in triton {
  t = tid(0)
  val = ld(p + t) if t < 2 else tl.cast(0, tl.int32)
  st(p + t, val)
  __syncthreads()
}

private def explicit (p : RegionName) : Body := with_triton_signature sig in triton {
  with dl.simt_exec_region() as (vt_lane_scope_index, vt_lane_scope_size) {
    t = tid(0)
    if t < 2 { val = ld(p + t) } else { val = tl.cast(0, tl.int32) }
    st(p + t, val)
    __syncthreads()
  }
}

theorem conditionalMatchesBranch (p : RegionName) : selected p = explicit p := rfl
#axiomsClean conditionalMatchesBranch

private def boolSig : CallSignature := {sig with constexpr := ["exclusive"]}

private def specialized (p : RegionName) (exclusive : Bool) : Body :=
  with_lane_source in with_triton_signature boolSig in triton {
    t = tid(0)
    x = tl.cast(0, tl.int32)
    x = tl.cast(1, tl.int64) if exclusive else tl.cast(2, tl.int32)
    st(p + t, x)
  }

private def yes (p : RegionName) : Body := with_lane_source in with_triton_signature sig in triton {
  t = tid(0)
  x = tl.cast(0, tl.int32)
  x = tl.cast(1, tl.int64)
  st(p + t, x)
}

private def no (p : RegionName) : Body := with_lane_source in with_triton_signature sig in triton {
  t = tid(0)
  x = tl.cast(0, tl.int32)
  x = tl.cast(2, tl.int32)
  st(p + t, x)
}

/-- Both constexpr specializations are retained; neither duplicates the
same distributed marker at the joined source continuation. -/
theorem specializedCases (p : RegionName) (exclusive : Bool) :
    specialized p exclusive = if exclusive then yes p else no p := by
  cases exclusive <;> rfl
#axiomsClean specializedCases

/-- The synthetic entry/exit handoffs cannot order any source CTA work
in the standalone all-lane representation. No code, other site, or nested
branch is permitted in the CTA arm, even after constexpr specialization. -/
private def ctaOnlyHandoffs (body : Body) : Bool :=
  match body.nodes with
  | [.site role, .branch _ _ [.site entry, .site exit]] =>
    match role.call, entry.call, exit.call with
    | .selectRole _, .handoff Bool.true, .handoff Bool.false => Bool.true
    | _, _, _ => Bool.false
  | _ => Bool.false

theorem wholeBodyCTAOnly (p : RegionName) (exclusive : Bool) :
    ctaOnlyHandoffs (selected p) = Bool.true ∧
    ctaOnlyHandoffs (specialized p exclusive) = Bool.true := by
  cases exclusive <;> exact ⟨by rfl', by rfl'⟩
#axiomsClean wholeBodyCTAOnly

/-- error: distributed conditional expression requires a direct assignment -/
#guard_msgs in
example (p : RegionName) : Body := with_lane_source in with_triton_signature sig in triton {
  t = tid(0)
  st(p + t, ld(p + t) if t < 2 else tl.cast(0, tl.int32))
}

/-- error: TritonDist: lane source barrier requires uniform control -/
#guard_msgs in
example (p : RegionName) : Body := with_lane_source in with_triton_signature sig in triton {
  t = tid(0)
  q = t + 1
  if q < 2:
    __syncthreads()
  st(p + t, 1)
}

/-- error: TritonDist: lane source barrier requires uniform control -/
#guard_msgs in
example (p : RegionName) : Body := with_lane_source in with_triton_signature sig in triton {
  t = tid(0)
  x = 0
  for i in range(2):
    if x == 0:
      __syncthreads()
    x = t
  st(p + t, 1)
}

/-- error: TritonDist: lane source cannot issue a CTA-only or unbound collective -/
#guard_msgs in
example (p : RegionName) : Body := with_lane_source in with_triton_signature sig in triton {
  t = tid(0)
  if t == 0:
    libshmem_device.putmem_nbi_block(p, p, 4, 0)
}

/-- error: per-call specialization does not yet support reassigned scalar arguments -/
#guard_msgs in
example (p : RegionName) (exclusive : Bool) : Body :=
  with_lane_source in with_triton_signature boolSig in triton {
    t = tid(0)
    exclusive = False
    st(p + t, 1)
  }

end VeriTile.Tests.LaneSource
