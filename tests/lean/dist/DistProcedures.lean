import VeriTile.Dist.Frontend.TritonDist.DistProcedures
import VeriTile.Dist.Frontend.TritonExt.ProcedureHelpers
import Mathlib.Tactic.FinCases
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.DistProcedures
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonDist.DistProcedures

private def calleeSig : CallSignature where
  pointers := [("out", .i32)]
  scalars := [("n", .integer)]
  constexpr := ["offset", "enabled"]

private def fillSource : SourceProcedure := with_dist_source in
  with_triton_params (out,n,offset,enabled) constexpr_args [offset,enabled] in triton {
    UNIT: tl.constexpr = 2
    with dl.simt_exec_region() as (lane, width):
      t = tid(0)
      value = tl.cast(n, tl.int32)
      if enabled:
        value += tl.cast(offset * UNIT, tl.int32)
      st(out + t, value)
  }

private def fillBinding : Binding := {
  source := fillSource, signature := calleeSig, lane := Bool.false
  defaults := [("offset", .nat 3), ("enabled", .bool Bool.true)] }

private def sig : CallSignature := {pointers := [("p", .i32)]}
private def boolSig : CallSignature := { sig with constexpr := ["enabled"] }

private def twoCalls (p : RegionName) (enabled : Bool) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature boolSig in triton {
    r = dl.rank()
    w = dl.num_ranks()
    M, N = w, r
    fill_lanes(p, M, enabled=enabled)
    fill_lanes(p, N, offset=7, enabled=enabled)
  }

mutual
private def storeCount : Node → Nat
  | .site s => match s.call with
    | .extra (.memory _ _ _ (.store _)) => 1
    | _ => 0
  | .branch _ a b => storeCounts a + storeCounts b
  | .loop _ _ b => storeCounts b
  | _ => 0
private def storeCounts : List Node → Nat
  | [] => 0
  | node :: rest => storeCount node + storeCounts rest
end

set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
theorem bothCalls (p : RegionName) (enabled : Bool) : storeCounts (twoCalls p enabled).nodes = 2 := by
  cases enabled <;> rfl'
#axiomsClean bothCalls

-- #1476 (D3 L170): a Python conditional positional actual whose condition is a
-- caller Boolean constexpr. Each route selects one arm before the stable-actual
-- check, so the call is the same as passing that arm directly.
private def conditionalActual (p : RegionName) (enabled : Bool) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature boolSig in triton {
    r = dl.rank()
    w = dl.num_ranks()
    fill_lanes(p, w if enabled else r, enabled=enabled)
  }

private def rankActual (p : RegionName) (enabled : Bool) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature boolSig in triton {
    r = dl.rank()
    w = dl.num_ranks()
    fill_lanes(p, r, enabled=enabled)
  }

private def worldActual (p : RegionName) (enabled : Bool) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature boolSig in triton {
    r = dl.rank()
    w = dl.num_ranks()
    fill_lanes(p, w, enabled=enabled)
  }

theorem conditionalActual_selects (p : RegionName) :
    conditionalActual p Bool.true = worldActual p Bool.true ∧
      conditionalActual p Bool.false = rankActual p Bool.false :=
  ⟨rfl, rfl⟩
#axiomsClean conditionalActual_selects

-- A condition that is not a caller constexpr stays a conditional expression,
-- which is not a stable actual.
/-- error: distributed source requires stable actuals -/
#guard_msgs in
example (p : RegionName) (enabled : Bool) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature boolSig in triton {
    r = dl.rank()
    w = dl.num_ranks()
    fill_lanes(p, w if r == 0 else r, enabled=enabled)
  }

-- #1534 §5 item 3 (D3 L156, L256, the shared transpose): inlining keeps the
-- keyword names `mask=` and `other=` of `tl.load`/`tl.store`; only the
-- callee's locals are renamed, here also one named `mask`.
private def copySig : CallSignature where
  pointers := [("src", .i32), ("dst", .i32)]
  scalars := [("n", .integer)]

private def maskedCopy : SourceProcedure := with_dist_source in
  with_triton_params (src,dst,n) constexpr_args [] in triton {
    offs = tl.arange(0, 4)
    mask = offs < n
    val = tl.load(src + offs, mask=mask, other=0)
    tl.store(dst + offs, val, mask=mask)
  }

private def copyBinding : Binding := { source := maskedCopy, signature := copySig }
private def tables : CallSignature := {pointers := [("x", .i32), ("y", .i32)]}

private def maskedCopyCall (x y : RegionName) : Body :=
  with_dist_procedures [masked_copy := copyBinding] in
  with_triton_signature tables in triton {
    w = dl.num_ranks()
    masked_copy(x, y, w)
  }

-- A keyword value is still source: an unbound name there is refused.
private def unboundMask : SourceProcedure := with_dist_source in
  with_triton_params (src,dst,n) constexpr_args [] in triton {
    offs = tl.arange(0, 4)
    val = tl.load(src + offs, mask=stray, other=0)
    tl.store(dst + offs, val)
  }

/-- error: distributed source references an unbound name: stray -/
#guard_msgs in
example (x y : RegionName) : Body :=
  with_dist_procedures [masked_copy := { source := unboundMask, signature := copySig }] in
  with_triton_signature tables in triton {
    w = dl.num_ranks()
    masked_copy(x, y, w)
  }

-- #1534 (D3 L155–162 and L254–261): the shared transpose with `world_size = dl.num_ranks()` as
-- either dimension. `tl.cdiv(world_size, 16)` and `tl.cdiv(world_size, 32)` reach the natural
-- numerator `(world_size + k) - 1` with a literal `k ≥ 1`, which `CdivNumerator` shows exact.
private def transposeBinding : Binding where
  source := VeriTile.Dist.Frontend.TritonExt.ProcedureHelpers.transpose
  signature := {
    pointers := [("ptr_x", .i32), ("ptr_y", .i32)]
    scalars := [("M", .integer), ("N", .integer)]
    constexpr := ["BLOCK_M", "BLOCK_N"] }

private def splitTables : CallSignature :=
  {pointers := [("in_splits", .i32), ("trans_in_splits", .i32)], constexpr := ["num_expert_per_rank"]}

private def transposeCalls (in_splits trans_in_splits : RegionName) (num_expert_per_rank : Nat) : Body :=
  with_checked_dist_procedures [transpose_kernel := transposeBinding] in
  with_triton_signature splitTables in triton {
    world_size = dl.num_ranks()
    transpose_kernel(in_splits, trans_in_splits, num_expert_per_rank, world_size, BLOCK_M=16, BLOCK_N=32)
    transpose_kernel(trans_in_splits, in_splits, world_size, num_expert_per_rank, BLOCK_M=16, BLOCK_N=32)
  }

private def cta : Cta := ⟨0, [0]⟩
private def args (lane : Nat) : LaunchArgs where
  agent := .thread cta 0 lane
  numRanks := 2
  symmetric := fun _ => Bool.true
  wholeCta := Bool.false
  threadCount := 3
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  handoffWords := some ⟨Frontend.RegionHandoff.perCta, Frontend.RegionHandoff.perCta_separated⟩

private noncomputable def stores (a : LaunchArgs) : Nat → Cursor → BlockState →
    Option (List (Event × Option MemCell))
  | 0, _, _ => none
  | fuel + 1, cursor, state => do
    let prepared ← cursor.prepare a state
    let some (next, rest) := prepared.next | return []
    let tail ← stores a fuel rest prepared.evaluated.state
    match next.head.event with
    | .access .store _ _ => return (next.head.event, next.head.store) :: tail
    | _ => return tail

/- Both lexical calls retain independent runtime/keyword arguments. The
first uses the source default 3, the second explicit 7; both are
multiplied by the callee's non-identity leading constexpr 2. The distinct values come from the
actual program's two stores, not a reimplemented reference formula. -/
set_option maxRecDepth 20000 in
set_option maxHeartbeats 6000000 in
theorem actualDefaultsAndLane (enabled : Bool) (lane : Fin 3) :
    stores (args lane) 10 (twoCalls "p" enabled).start default =
      some [(.access .store ⟨.global 0, "p", lane⟩ (.atomic .gpu .relaxed),
        some ⟨.int, if enabled then 8 else 2⟩),
        (.access .store ⟨.global 0, "p", lane⟩ (.atomic .gpu .relaxed),
        some ⟨.int, if enabled then 14 else 0⟩)] := by
  cases enabled <;> fin_cases lane <;> rfl'
#axiomsClean actualDefaultsAndLane

-- The caller's live t is also a callee local. The actual parameter values
-- must remain the caller's values, not the overwritten per-lane register.
private def shadowedLocal (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature sig in triton {
    t = dl.num_ranks()
    fill_lanes(p, t, enabled=False)
    t = t + 5
    fill_lanes(p, t, enabled=False)
  }

set_option maxRecDepth 20000 in
set_option maxHeartbeats 6000000 in
theorem calleeLocalsDoNotCapture (lane : Fin 3) :
    stores (args lane) 10 (shadowedLocal "p").start default =
      some [(.access .store ⟨.global 0, "p", lane⟩ (.atomic .gpu .relaxed),
        some ⟨.int, 2⟩),
        (.access .store ⟨.global 0, "p", lane⟩ (.atomic .gpu .relaxed),
        some ⟨.int, 7⟩)] := by
  fin_cases lane <;> rfl'
#axiomsClean calleeLocalsDoNotCapture

-- A swap cannot be lowered to sequential assignments: the second actual
-- would read the new first destination rather than its original value.
/-- error: distributed scalar actual n (c) must have known integer provenance -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature sig in triton {
    a = dl.rank()
    c = dl.num_ranks()
    a, c = c, a
    fill_lanes(p, c)
  }

private def offsetActual (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature sig in triton {
    base = p + 2
    fill_lanes(base, 4)
  }

set_option maxRecDepth 20000 in
set_option maxHeartbeats 6000000 in
theorem pointerOffsetPreserved (lane : Fin 3) :
    stores (args lane) 8 (offsetActual "p").start default =
      some [(.access .store ⟨.global 0, "p", 2 + lane⟩ (.atomic .gpu .relaxed),
        some ⟨.int, 10⟩)] := by
  fin_cases lane <;> rfl'
#axiomsClean pointerOffsetPreserved

-- A source without an explicit region may be bound only as an entire
-- all-lane root. The generated A14 handoffs then surround no CTA work.
private def wholeLaneSource : SourceProcedure := with_dist_source in
  with_triton_params (out,n,offset,enabled) constexpr_args [offset,enabled] in triton {
    t = tid(0)
    value = tl.cast(n, tl.int32)
    if enabled:
      value += tl.cast(offset, tl.int32)
    st(out + t, value)
  }

private def wholeLaneBinding : Binding := {fillBinding with
  source := wholeLaneSource, lane := Bool.true }

private def wholeRoot (p : RegionName) (enabled : Bool) : Body :=
  with_dist_procedures [fill_lanes := wholeLaneBinding] in
  with_triton_signature boolSig in triton {
    fill_lanes(p, 2, enabled=enabled)
  }

private def ctaOnlyHandoffs (body : Body) : Bool :=
  match body.nodes with
  | [.site role, .branch _ _ [.site entry, .site exit]] =>
    match role.call, entry.call, exit.call with
    | .selectRole _, .handoff Bool.true, .handoff Bool.false => Bool.true
    | _, _, _ => Bool.false
  | _ => Bool.false

theorem wholeLaneDoesNotOrderCTAWork (p : RegionName) (enabled : Bool) :
    ctaOnlyHandoffs (wholeRoot p enabled) = Bool.true := by cases enabled <;> rfl'
#axiomsClean wholeLaneDoesNotOrderCTAWork

/-- error: synthetic lane source fragment requires A14 call-site evidence -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := wholeLaneBinding] in
  with_triton_signature sig in triton {
    fill_lanes(p, 2)
    fill_lanes(p, 4)
  }

/-- error: synthetic lane source fragment requires A14 call-site evidence -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := wholeLaneBinding] in
  with_triton_signature sig in triton {
    fill_lanes(p, 2)
    value = tl.load(p)
    tl.store(p + 1, value)
  }

/-- error: synthetic lane source fragment requires A14 call-site evidence -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := wholeLaneBinding] in
  with_triton_signature sig in triton {
    if tl.program_id(0) == 0:
      fill_lanes(p, 2)
  }

-- Even a complete root invocation of a non-lane procedure cannot pass its
-- root privilege down to a synthetic lane call, with or without CTA work.
private def delegatedSource : SourceProcedure := with_dist_source in
  with_triton_params (out) constexpr_args [] in triton {
    fill_lanes(out, 2)
  }

private def delegatedBinding : Binding where
  source := delegatedSource
  signature := {pointers := [("out", .i32)]}

private def delegatedThenCTASource : SourceProcedure := with_dist_source in
  with_triton_params (out) constexpr_args [] in triton {
    fill_lanes(out, 2)
    value = tl.load(out)
    tl.store(out + 1, value)
  }

private def delegatedThenCTABinding : Binding where
  source := delegatedThenCTASource
  signature := {pointers := [("out", .i32)]}

/-- error: synthetic lane source fragment requires A14 call-site evidence -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := wholeLaneBinding, delegated_fn := delegatedBinding] in
  with_triton_signature sig in triton {
    delegated_fn(p)
  }

/-- error: synthetic lane source fragment requires A14 call-site evidence -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := wholeLaneBinding, delegated_fn := delegatedThenCTABinding] in
  with_triton_signature sig in triton {
    delegated_fn(p)
  }

/-- error: distributed pointer argument out has wrong or unknown storage dtype -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature ({pointers := [("p", .i64)]} : CallSignature) in triton {
    fill_lanes(p, 2)
  }

/-- error: distributed source requires stable actuals -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature sig in triton {
    fill_lanes(p, tl.load(p))
  }

/-- error: distributed scalar actual n (p) must have known integer provenance -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature sig in triton {
    fill_lanes(p, p)
  }

/-- error: missing distributed actual n -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature sig in triton {
    fill_lanes(p)
  }

private def badSource : SourceProcedure := with_dist_source in
  with_triton_params (out) constexpr_args [] in triton {
    st(out, missing)
  }

private def badBinding : Binding := {source := badSource, signature := {pointers := [("out", .i32)]}}

/-- error: distributed source references an unbound name: missing -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [bad_fn := badBinding] in
  with_triton_signature sig in triton {
    missing = 5
    bad_fn(p)
  }

/-- error: per-call specialization does not yet support reassigned scalar arguments -/
#guard_msgs in
example : SourceProcedure := with_dist_source in
  with_triton_params (out,n) constexpr_args [] in triton {
    n = 0
    st(out, n)
  }

/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature sig in triton {
    fill_lanes(p, 2)
    __syncthreads()
  }

private def recursiveSource : SourceProcedure := with_dist_source in
  with_triton_params (out) constexpr_args [] in triton {
    recursive_fn(out)
  }

private def recursiveBinding : Binding := {
  source := recursiveSource, signature := {pointers := [("out", .i32)]} }

/-- error: recursive distributed source procedure -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [recursive_fn := recursiveBinding] in
  with_triton_signature sig in triton {
    recursive_fn(p)
  }

/-- error: distributed scalar actual n (value) must have known integer provenance -/
#guard_msgs in
example (p : RegionName) : Body :=
  with_dist_procedures [fill_lanes := fillBinding] in
  with_triton_signature sig in triton {
    value = tl.load(p)
    fill_lanes(p, value)
  }

/-- error: distributed source procedure requires an implicit return -/
#guard_msgs in
example : SourceProcedure := with_dist_source in
  with_triton_params (out) constexpr_args [] in triton {
    st(out, 1)
    return
  }

end VeriTile.Tests.DistProcedures
