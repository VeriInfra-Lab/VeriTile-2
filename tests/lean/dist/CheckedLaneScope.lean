import VeriTile.Dist.Frontend.TritonDist.DistProcedures
import bench.dist.moe.all_to_all_vdev_2d_offset.Sources
import VeriTile.Meta.StatementAudit

/-! Checked ck(b) controls (A14 lane-source call clause). The ordinary
binder's existing refusal tests remain unchanged. These use the separately
opted-in checked adapter. -/
namespace VeriTile.Tests.CheckedLaneScope
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonDist.DistProcedures
open VeriTile.Dist.Frontend.TritonExt.Profiler
open VeriTile.Dist.Frontend.RegionHandoff

private def laneSource : SourceProcedure := with_dist_source in
  with_triton_params (out) constexpr_args [] in triton {
    t = tid(0)
    st(out + t, 1)
  }

private def laneBinding : Binding := {
  source := laneSource, signature := {pointers := [("out", .i32)]}, lane := Bool.true }

private def sig : CallSignature := {
  pointers := [("p", .i32), ("q", .i32), ("r", .i32), ("g", .i64), ("buf", .u64)] }

-- The 12 final controls N1a–N5, plus the stricter-entry and A13/W4 extras.
-- N1a: a closing barrier is required on *every* return path.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    lanes(p)
    if num != 1:
      x = 1
    else:
      __syncthreads()
    tl.store(q, 1)
  }

-- A14 elected signal on a name derived from `tid(0)`, with the lane-source adapter
-- (#1523). The walk passes the branch on; the region front end must not read it as
-- thread 0's signal (with `t == 0` this kernel is accepted), so it is refused.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    u = t + 1
    pid = tl.program_id(0)
    if pid == 0:
      lanes(q)
      __syncthreads()
    else:
      if u == 0:
        libshmem_device.signal_op(g, 7, libshmem_device.NVSHMEM_SIGNAL_SET, 1)
  }

-- N1b: a prior separator is not a closing barrier.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    __syncthreads()
    lanes(p)
    tl.store(q, 1)
  }

-- N1c: two calls cannot share their closing barrier.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    lanes(p)
    lanes(r)
    __syncthreads()
  }

-- N2a: an intervening CTA store.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    lanes(p)
    tl.store(q, 1)
    __syncthreads()
  }

-- N2b: an intervening CTA event.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    lanes(p)
    libshmem_device.fence()
    __syncthreads()
  }

-- N2c: CTA-owned memory work before the call, without separator.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    tl.store(q, 1)
    lanes(p)
    __syncthreads()
  }

-- N2d: the enabled record is not a disabled-profiler identity.
/-- error: profiler recording requires ENABLE_PROFILING=False -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    prof = Profiler.create(profiler_buffer=buf, group_id=0, num_groups=1,
      is_leader=(tid(0) == 0), ENABLE_PROFILING=True)
    lanes(p)
    prof = prof.record(is_start=True, task_type=0)
    __syncthreads()
  }

-- N3a: both branches have barriers, but a load determines their guard.
/-- error: TritonDist: region requires launch-determined control -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    s = tl.load(q)
    __syncthreads()
    lanes(p)
    if s == 1:
      __syncthreads()
    else:
      __syncthreads()
  }

-- N3b: the closing barrier depends on tid.
/-- error: TritonDist: unsupported region control or lane-dependent CTA statement -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    t = tid(0)
    lanes(p)
    if t < 2:
      __syncthreads()
  }

-- N3c: the closing barrier is nested in a data-dependent loop.
/-- error: TritonDist: region requires launch-determined control -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    lanes(p)
    for i in range(tl.load(q)):
      __syncthreads()
  }

-- N4: the explicit exit orders its own lanes, not later CTA work.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    with dl.simt_exec_region() as (t,n):
      st(r + t, 1)
    tl.store(q, 1)
    lanes(p)
    __syncthreads()
  }

-- N5: A9 does not excuse a CTA memory access before the arrival.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    lanes(p)
    tl.store(q, 1)
    barrier_on_this_grid(g, True)
  }

-- Stricter-entry consequence: neither does the explicit exit discharge
-- CTA work before the explicit region.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    tl.store(q, 1)
    with dl.simt_exec_region() as (t,n):
      st(r + t, 1)
    lanes(p)
    __syncthreads()
  }

-- Additional controls: ordinary A13 barriers are not absorbed, and W4 does
-- not supply the A9 exit premise. Since #1476 Q1 (b) a second barrier with
-- nothing since the closing barrier does no work (see the Q1 section), so
-- this control has one memory access between the two barriers.
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(p)
    __syncthreads()
    tl.store(r, 1)
    __syncthreads()
    tl.store(q, 1)
  }

/-- error: TritonDist: checked region grid exit requires cooperative A9 -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(p)
    barrier_on_this_grid(g, use_cooperative=False)
  }

-- A9 retains its own CTA event and does not become an entry separator for
-- a subsequent lane call.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(p)
    barrier_on_this_grid(g, True)
    lanes(r)
    __syncthreads()
  }

-- A rebinding by a loop destroys the prior launch provenance, even if its
-- name originally held a program id.
/-- error: TritonDist: region requires launch-determined control -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    for pid in range(tl.load(q)):
      x = pid
    __syncthreads()
    lanes(p)
    if pid == 0:
      __syncthreads()
    else:
      __syncthreads()
  }

-- An arbitrary vector register is not a scalar binding between the
-- call and its closing barrier, even though the alias itself reads no cell.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    vec = tl.arange(0, 4)
    __syncthreads()
    lanes(p)
    copied_vec = vec
    __syncthreads()
  }

-- Review 1(a): a fragment may not end with an unclosed call, even with
-- no subsequent CTA statement to trigger the intervening-work check.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    lanes(p)
  }

private def runtimeScalarSig : CallSignature :=
  {sig with scalars := [("n", .integer)]}

-- Review 1(b): pure runtime arithmetic does not manufacture launch
-- provenance. Both syntactic arms close, but their guard is inadmissible.
/-- error: TritonDist: region requires launch-determined control -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature runtimeScalarSig in triton {
    m = n + 0
    lanes(p)
    if m == 1:
      __syncthreads()
    else:
      __syncthreads()
  }

-- Review 1(c): an A9 arrival is not adjacent if evaluating the
-- pointer requires a CTA memory access.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(p)
    barrier_on_this_grid(g + tl.load(q), True)
  }

-- A header of literals only, `range(0, 2)`, is unrolled by the control-flow
-- normalizer and stays outside the path planner. #1476 Q2 (i) admits every
-- launch-determined header with a name (see the loop section below).
/-- error: TritonDist: checked region requires a supported launch-determined source path -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    for i in range(0, 2):
      lanes(p)
  }

-- A data-dependent early exit makes its lexical continuation unreliable.
-- The checked adapter itself must refuse, not rely on the later frontend.
/-- error: TritonDist: checked region does not support early return -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    s = tl.load(q)
    if s == 1:
      return
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- List cr (A′), owner decision 2026-12-05: one precise rejection per
-- conservative acceptance limitation, not an expansion of the A14 clause.

-- cr.1: a `range(0, 2)` loop (literals only) with a closer on every
-- iteration is outside the checked CTA path planner. Headers with a name are
-- admitted by #1476 Q2 (i); see the loop section below.
/-- error: TritonDist: checked region requires a supported launch-determined source path -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    for i in range(0, 2):
      lanes(p)
      __syncthreads()
  }

-- cr.2: the cooperative A9 exit must specialize to literal True, even
-- when the actual expression is equivalent to True.
/-- error: TritonDist: checked region grid exit requires cooperative A9 -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(p)
    barrier_on_this_grid(g, 1 == 1)
  }

-- cr.3: lane-derived scalar work between the call and its closer is
-- not classified as an admissible scalar binding.
/-- error: TritonDist: unsupported region control or lane-dependent CTA statement -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(p)
    t = tid(0)
    __syncthreads()
  }

-- cr.4: the pre-existing A13 rule still rejects an unconsumed CTA
-- separator before an ordinary explicit region.
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    tl.store(q, 1)
    __syncthreads()
    with dl.simt_exec_region() as (t,n):
      st(r + t, 1)
    lanes(p)
    __syncthreads()
  }

-- cr.5: a runtime-dependent branch that only binds scalar literals
-- conservatively counts as CTA work before a checked call.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature runtimeScalarSig in triton {
    if n == 1:
      x = 1
    else:
      x = 2
    lanes(p)
    __syncthreads()
  }

-- cr.6: a pure shift is outside the checked pureScalar subset and
-- requires a separating CTA barrier; unlike signed &, the arithmetic
-- frontend itself can elaborate this shift.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    x = 3 << 1
    lanes(p)
    __syncthreads()
  }

-- Supplemental cr.1: a launch-determined loop holding only the closer
-- is refused by the pending-call path check as well.
/-- error: TritonDist: region requires launch-determined control -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(p)
    for i in range(0, 2):
      __syncthreads()
  }

-- Supplemental cr.3: pin the lane-derived scalar assignment site, not
-- only the separate threadIndexBinding check.
/-- error: TritonDist: unsupported region control or lane-dependent CTA statement -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    u = t + 1
    __syncthreads()
  }

-- P2-shaped: after a genuine explicit region and validated disabled record,
-- a lane call is immediately closed by the source CTA barrier.
private def direct (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    prof = Profiler.create(profiler_buffer=buf, group_id=0, num_groups=1,
      is_leader=(tid(0) == 0), ENABLE_PROFILING=False)
    with dl.simt_exec_region() as (t,n):
      st(r + t, 2)
    prof = prof.record(is_start=True, task_type=0)
    lanes(p)
    __syncthreads()
    tl.store(q, tl.cast(1, tl.int32))
  }

-- P1-shaped: the call's closing evidence is on its lexical continuation,
-- in a later branch. A9 is retained rather than replaced. On a path with
-- no lane call a genuine source __syncthreads is ordinary whole-CTA work.
private def branched (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    prof = Profiler.create(profiler_buffer=buf, group_id=0, num_groups=1,
      is_leader=(tid(0) == 0), ENABLE_PROFILING=False)
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    if pid == 0:
      with dl.simt_exec_region() as (t,n):
        st(r + t, 2)
      prof = prof.record(is_start=True, task_type=0)
      lanes(p)
      prof = prof.record(is_start=False, task_type=0)
    prof = prof.record(is_start=True, task_type=1)
    if num != 1:
      barrier_on_this_grid(g, use_cooperative=True)
    else:
      __syncthreads()
    tl.store(q, tl.cast(1, tl.int32))
  }

private def separated (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    tl.store(q, tl.cast(1, tl.int32))
    __syncthreads()
    lanes(p)
    __syncthreads()
    tl.store(q + 1, tl.cast(2, tl.int32))
  }

-- A closing barrier also separates preceding work from a later call:
-- it closes only one call, and no additional physical barrier is invented.
private def consecutive (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(r)
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- Entry evidence can cross a launch guard. On the no-call arm the real
-- separator is retained as an ordinary barrier.
private def separatedBranch (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    tl.store(q, tl.cast(1, tl.int32))
    __syncthreads()
    if pid == 0:
      lanes(p)
      __syncthreads()
    tl.store(q + 1, tl.cast(2, tl.int32))
  }

private def pureCastBetween (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    num = tl.num_programs(0)
    lanes(p)
    scalar = tl.cast(num, tl.int64)
    __syncthreads()
  }

private def localCta (pid : Nat) : Cta := ⟨0,[pid]⟩
private def args (pid count : Nat) (lane : Option Nat) : LaunchArgs where
  agent := lane.elim (.cta (localCta pid)) (.thread (localCta pid) 0)
  numRanks := 2
  symmetric := fun _ => Bool.true
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := lane.isNone
  threadCount := 2
  handoffWords := some ⟨perCta, perCta_separated⟩
  cooperativeGrid := some (7,count)

private noncomputable def traceAux (a : LaunchArgs) : Nat → Cursor → BlockState →
    Option (List (Event × Option MemCell))
  | 0, _, _ => none
  | fuel + 1, cursor, state => do
    let prepared ← cursor.prepare a state
    let some (group,rest) := prepared.next | return []
    guard group.readLane.isNone
    let events := (group.head :: group.tail).map fun e => (e.event, e.store)
    return events ++ (← traceAux a fuel rest prepared.evaluated.state)

private noncomputable def trace (body : Body) (pid count : Nat) (lane : Option Nat) :
    Option (List (Event × Option MemCell)) :=
  traceAux (args pid count lane) 20 body.start {
    (default : BlockState) with
    pids := DistState.programIds [pid], numPids := fun _ => count }

private noncomputable def events (body : Body) (pid count : Nat) (lane : Option Nat) :
    Option (List Event) := (trace body pid count lane).map (List.map Prod.fst)

private def twoCtaHandoffs (c : Cta) : List Event :=
  [ctaEntry perCta c, ctaExit perCta c 1 2, ctaEntry perCta c, ctaExit perCta c 2 2]

private def twoLaneHandoffs (c : Cta) (lane : Nat) : List Event :=
  [threadEntry perCta c 1, .access .store ⟨.global 0,"r",lane⟩ (.atomic .gpu .relaxed),
   threadExit perCta c, threadEntry perCta c 2,
   .access .store ⟨.global 0,"p",lane⟩ (.atomic .gpu .relaxed), threadExit perCta c]

private def grid (count : Nat) : List Event :=
  [.bump ⟨.rendezvous 14, .add, 1, .atomic .gpu .release⟩,
   .wait (.rendezvous 14) .ge count (.atomic .gpu .acquire)]

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
theorem immediateExitIsExactlyOneRoundPerCall :
    events (direct "p" "q" "r" "g" "buf") 0 1 none = some (twoCtaHandoffs (localCta 0)) ∧
    events (direct "p" "q" "r" "g" "buf") 0 1 (some 1) = some (twoLaneHandoffs (localCta 0) 1) := by
  constructor <;> rfl'
#axiomsClean immediateExitIsExactlyOneRoundPerCall

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
theorem exitBeforeA9OrSourceBarrier :
    events (branched "p" "q" "r" "g" "buf") 0 2 none =
      some (twoCtaHandoffs (localCta 0) ++ grid 2) ∧
    events (branched "p" "q" "r" "g" "buf") 0 1 none =
      some (twoCtaHandoffs (localCta 0)) ∧
    events (branched "p" "q" "r" "g" "buf") 0 2 (some 1) =
      some (twoLaneHandoffs (localCta 0) 1) := by
  exact ⟨by rfl', by rfl', by rfl'⟩
#axiomsClean exitBeforeA9OrSourceBarrier

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
/-- No scan/handoff is manufactured for a CTA that did not call the lane
source. The no-call branch still reaches its own A9 or ordinary barrier.
The single-grid, pid=1 shape is not a valid source launch; testing the
unconstrained model shape ensures no barrier was removed by assuming pid
bounds that this frontend does not establish. -/
theorem noCallPathRetainsItsOwnBarrier :
    events (branched "p" "q" "r" "g" "buf") 1 2 none = some (grid 2) ∧
    events (branched "p" "q" "r" "g" "buf") 1 2 (some 1) = some [] ∧
    events (branched "p" "q" "r" "g" "buf") 1 1 none =
      some [.bump ⟨.phase (localCta 1) 0, .add, 1, .atomic .cta .release⟩,
            .wait (.phase (localCta 1) 0) .ge 1 (.atomic .cta .acquire)] := by
  exact ⟨by rfl', by rfl', by rfl'⟩
#axiomsClean noCallPathRetainsItsOwnBarrier

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
theorem entrySeparatorConsumed :
    events (separated "p" "q" "r" "g" "buf") 0 1 none =
      some [ctaEntry perCta (localCta 0), ctaExit perCta (localCta 0) 1 2] := by rfl'
#axiomsClean entrySeparatorConsumed

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
theorem distinctConsecutiveClosers :
    events (consecutive "p" "q" "r" "g" "buf") 0 1 none =
      some (twoCtaHandoffs (localCta 0)) ∧
    events (consecutive "p" "q" "r" "g" "buf") 0 1 (some 1) =
      some (twoLaneHandoffs (localCta 0) 1) := by
  constructor <;> rfl'
#axiomsClean distinctConsecutiveClosers

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
theorem separatorOnOnlyOneArm :
    events (separatedBranch "p" "q" "r" "g" "buf") 0 2 none =
      some [ctaEntry perCta (localCta 0), ctaExit perCta (localCta 0) 1 2] ∧
    events (separatedBranch "p" "q" "r" "g" "buf") 1 2 none =
      some [.bump ⟨.phase (localCta 1) 0, .add, 1, .atomic .cta .release⟩,
            .wait (.phase (localCta 1) 0) .ge 1 (.atomic .cta .acquire)] := by
  constructor <;> rfl'
#axiomsClean separatorOnOnlyOneArm

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
theorem pureCastDoesNotAddWork :
    events (pureCastBetween "p" "q" "r" "g" "buf") 0 2 none =
      some [ctaEntry perCta (localCta 0), ctaExit perCta (localCta 0) 1 2] := by rfl'
#axiomsClean pureCastDoesNotAddWork

/-- The declared ScalarType.integer channel uses exact mathematical Int,
not an implicit fixed-width narrowing or natural-number truncation. -/
theorem natToIntegerIsExact (n : Nat) (state : BlockState) :
    evalOp (.castNatToInt (.constNat n)) state = some (Tile.scalar (Int.ofNat n)) := by
  rw [evalOp, evalOp_constNat]
  rfl
#axiomsClean natToIntegerIsExact

private def signedSource : SourceProcedure := with_dist_source in
  with_triton_params (out,n) constexpr_args [] in triton {
    t = tid(0)
    m = t + 5
    remaining = n - m
    st(out + t, remaining)
  }

private def signedBinding : Binding := {
  source := signedSource, signature := {pointers := [("out", .i32)], scalars := [("n", .integer)]},
  lane := Bool.true }

private def signedActual (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := signedBinding] in
  with_triton_signature sig in triton {
    n = dl.num_ranks()
    lanes(p,n)
    __syncthreads()
  }

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
/-- A Nat-valued caller launch query enters the declared mathematical
integer channel. A separately bound lane-specific offset can exceed that
count, as in the prefix scan, so the signed difference is -4, not zero.
Inlining without the binding also fails the distributed index check. -/
theorem laneIntegerActualPreservesSignedDifference :
    trace (signedActual "p" "q" "r" "g" "buf") 0 1 (some 1) =
      some [(threadEntry perCta (localCta 0) 1, none),
        (.access .store ⟨.global 0,"p",1⟩ (.atomic .gpu .relaxed), some ⟨.int,-4⟩),
        (threadExit perCta (localCta 0), none)] := by rfl'
#axiomsClean laneIntegerActualPreservesSignedDifference

/-! ### CTA loops (#1476 Q2 (i), decided by the coordinator as tier A)

A call and its closing barrier in a `for i in range(n)` loop with a
launch-determined `n` (clause item 4). The body is path-checked from the
loop entry and from its own end state; the continuation after zero and
after one or more trips. -/

private def looped (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    num = tl.num_programs(0)
    for i in range(num):
      lanes(p)
      __syncthreads()
  }

private def loopLane (c : Cta) (lane round : Nat) : List Event :=
  [threadEntry perCta c round, .access .store ⟨.global 0,"p",lane⟩ (.atomic .gpu .relaxed),
   threadExit perCta c]

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
/-- One handoff round per iteration in both roles, and none for zero trips. -/
theorem loopRoundPerIteration :
    events (looped "p" "q" "r" "g" "buf") 0 2 none = some (twoCtaHandoffs (localCta 0)) ∧
    events (looped "p" "q" "r" "g" "buf") 0 2 (some 1) =
      some (loopLane (localCta 0) 1 1 ++ loopLane (localCta 0) 1 2) ∧
    events (looped "p" "q" "r" "g" "buf") 0 0 none = some [] ∧
    events (looped "p" "q" "r" "g" "buf") 0 0 (some 1) = some [] := by
  exact ⟨by rfl', by rfl', by rfl', by rfl'⟩
#axiomsClean loopRoundPerIteration

-- A separator before the loop is consumed by the first iteration's call.
-- After zero trips it remains an ordinary barrier before the later store,
-- so the continuation is guarded by `num > 0`.
private def loopAfterSeparator (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    num = tl.num_programs(0)
    tl.store(q, 1)
    __syncthreads()
    for i in range(num):
      lanes(p)
      __syncthreads()
    tl.store(r, 1)
  }
#axiomsClean loopAfterSeparator

-- Refused: the body does work after its closing barrier, so the second
-- iteration's call follows CTA work without a separator.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    num = tl.num_programs(0)
    for i in range(num):
      lanes(p)
      __syncthreads()
      tl.store(q, 1)
  }

-- Refused: the trip count depends on runtime data.
/-- error: TritonDist: region requires launch-determined control -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    for i in range(tl.load(q)):
      lanes(p)
      __syncthreads()
  }

-- Refused: the call is in the loop but its closing barrier is not.
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    num = tl.num_programs(0)
    for i in range(num):
      lanes(p)
    __syncthreads()
  }

/-! ### Launch premise (`launch_positive`, D3 `nnodes ≥ 1`, owner 2026-12-12)

The D3 shape at L153–L164: CTA work, a barrier, a loop of calls with their
closing barriers, a quiet barrier and more CTA work before a later call. With
zero trips the first barrier is an ordinary barrier on a region path (A13).
The premise `n > 0` guards the rest of the kernel, from the first statement
after the binding that is not an assignment, and removes that path. -/

private def premised (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] launch_positive [n] in
  with_triton_signature sig in triton {
    n = tl.num_programs(0) // 2
    tl.store(q, 1)
    __syncthreads()
    for i in range(n):
      lanes(p)
      __syncthreads()
    __syncthreads()
    tl.store(q, 2)
    __syncthreads()
    lanes(r)
    __syncthreads()
  }

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
/-- A launch that breaks the premise (one program, `n = 1 // 2 = 0`) stops after the binding. -/
theorem premiseFalseStops :
    events (premised "p" "q" "r" "g" "buf") 0 1 none = some [] ∧
    events (premised "p" "q" "r" "g" "buf") 0 1 (some 1) = some [] := by
  exact ⟨by rfl', by rfl'⟩
#axiomsClean premiseFalseStops

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
/-- A launch that keeps the premise (two programs, `n = 1`) runs the guarded
kernel: one loop round, then the later call, in both roles. -/
theorem premiseTrueRuns :
    events (premised "p" "q" "r" "g" "buf") 0 2 none = some (twoCtaHandoffs (localCta 0)) ∧
    events (premised "p" "q" "r" "g" "buf") 0 2 (some 1) =
      some (loopLane (localCta 0) 1 1 ++
        [threadEntry perCta (localCta 0) 2, .access .store ⟨.global 0,"r",1⟩ (.atomic .gpu .relaxed),
         threadExit perCta (localCta 0)]) := by
  exact ⟨by rfl', by rfl'⟩
#axiomsClean premiseTrueRuns

-- D3 L131: a pointer parameter rebound right after the premise binding. The
-- assignments stay before the guard; inside a runtime `if` the store lowering
-- would refuse the rebinding.
private def premiseRebind (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] launch_positive [n] in
  with_triton_signature sig in triton {
    n = tl.num_programs(0) // 2
    q = r + n
    tl.store(q, 1)
    __syncthreads()
    for i in range(n):
      lanes(p)
      __syncthreads()
  }

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
/-- With one program (`n = 0`) the rebinding runs and the kernel stops before the store. -/
theorem premiseRebindStops :
    events (premiseRebind "p" "q" "r" "g" "buf") 0 1 none = some [] := by
  rfl'
#axiomsClean premiseRebindStops

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
/-- With two programs (`n = 1`) the guarded loop runs once in both roles. -/
theorem premiseRebindRuns :
    events (premiseRebind "p" "q" "r" "g" "buf") 0 2 none =
      some [ctaEntry perCta (localCta 0), ctaExit perCta (localCta 0) 1 2] ∧
    events (premiseRebind "p" "q" "r" "g" "buf") 0 2 (some 1) = some (loopLane (localCta 0) 1 1) := by
  exact ⟨by rfl', by rfl'⟩
#axiomsClean premiseRebindRuns

-- Reverse control: without the premise the zero-trip path is checked and refused (A13).
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    n = tl.num_programs(0) // 2
    tl.store(q, 1)
    __syncthreads()
    for i in range(n):
      lanes(p)
      __syncthreads()
    __syncthreads()
    tl.store(q, 2)
    __syncthreads()
    lanes(r)
    __syncthreads()
  }

-- Reverse control: an enclosing launch-determined test `(n) > 0` is not a
-- premise and prunes no zero-trip continuation (#1476, tier A), so the same
-- shape under it is refused (A13).
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    n = tl.num_programs(0) // 2
    if (n) > 0:
      tl.store(q, 1)
      __syncthreads()
      for i in range(n):
        lanes(p)
        __syncthreads()
      __syncthreads()
      tl.store(q, 2)
      __syncthreads()
      lanes(r)
      __syncthreads()
  }

-- Reverse control: a premise on a value read from memory.
/-- error: TritonDist: launch premise requires a launch-determined binding -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] launch_positive [n] in
  with_triton_signature sig in triton {
    n = tl.load(q)
    __syncthreads()
    for i in range(n):
      lanes(p)
      __syncthreads()
  }

-- Reverse control: a premise name with a second write.
/-- error: TritonDist: launch premise n requires a single top-level binding -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] launch_positive [n] in
  with_triton_signature sig in triton {
    n = tl.num_programs(0) // 2
    if tl.program_id(0) == 0:
      n = 0
    for i in range(n):
      lanes(p)
      __syncthreads()
  }

/-! ### Offset-sum actuals (#1476 Q3 (a), decided by the coordinator as tier A)

A pointer actual `ptr + integer-expression` is bound to a fresh alias just
before the call. The alias reads no memory and issues no event. -/

private def offsetActual (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    num = tl.num_programs(0)
    for i in range(num):
      lanes(p + i * 2 + 1)
      __syncthreads()
  }

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
/-- Lane 1 stores at `p + i * 2 + 1 + 1` in iteration `i`; the CTA's handoffs
are those of a stable actual. -/
theorem offsetActualStoresAtOffset :
    events (offsetActual "p" "q" "r" "g" "buf") 0 2 none = some (twoCtaHandoffs (localCta 0)) ∧
    events (offsetActual "p" "q" "r" "g" "buf") 0 2 (some 1) =
      some [threadEntry perCta (localCta 0) 1,
        .access .store ⟨.global 0,"p",2⟩ (.atomic .gpu .relaxed), threadExit perCta (localCta 0),
        threadEntry perCta (localCta 0) 2,
        .access .store ⟨.global 0,"p",4⟩ (.atomic .gpu .relaxed), threadExit perCta (localCta 0)] := by
  exact ⟨by rfl', by rfl'⟩
#axiomsClean offsetActualStoresAtOffset

-- Refused: the offset reads memory.
/-- error: distributed source requires stable actuals -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(p + tl.load(q))
    __syncthreads()
  }

-- Refused: the base has a different storage dtype than the parameter.
/-- error: distributed source requires stable actuals -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(g + 1)
    __syncthreads()
  }

/-! ### A13 readings (#1476 Q1 (b), owner decision 2026-12-11; clause signed 2026-12-12, scope (B))

(i) Narrow exception: a CTA barrier with no event and no memory access since
the previous barrier on its path does no work. (ii) L293 reading: `if t == 0:`
on a `tid(0)` name whose body only waits (`while ld_acquire(…) <cmp> …: pass`
loops reading no lane alias; no binding), immediately followed by
`__syncthreads()`, is thread 0's wait plus its closing barrier. Both are
decided syntactically. The reduce_scatter control in `TritonDistRegions.lean`
(a CTA store, then a thread-0 release store and a barrier) stays refused with
its original message. -/

-- (i) The second barrier follows the closing barrier with nothing between.
private def redundantBarrier (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(p)
    __syncthreads()
    __syncthreads()
    tl.store(q, 1)
  }

private def singleBarrier (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(p)
    __syncthreads()
    tl.store(q, 1)
  }

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
/-- The redundant barrier emits no event: both roles see the program without it. -/
theorem redundantBarrierIsNoWork :
    events (redundantBarrier "p" "q" "r" "g" "buf") 0 1 none =
      events (singleBarrier "p" "q" "r" "g" "buf") 0 1 none ∧
    events (redundantBarrier "p" "q" "r" "g" "buf") 0 1 (some 1) =
      events (singleBarrier "p" "q" "r" "g" "buf") 0 1 (some 1) := by
  exact ⟨by rfl', by rfl'⟩
#axiomsClean redundantBarrierIsNoWork

-- (i) The D3 L153/L164 shape after zero trips: two barriers in a row before
-- a call. The second does no work; the first separates the store.
private def zeroTripSeparators (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    num = tl.num_programs(0)
    tl.store(q, 1)
    __syncthreads()
    for i in range(num):
      lanes(p)
      __syncthreads()
    __syncthreads()
    lanes(r)
    __syncthreads()
  }
#axiomsClean zeroTripSeparators

-- (i) Reverse control: one memory access since the previous barrier.
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    lanes(p)
    __syncthreads()
    s = tl.load(q)
    __syncthreads()
    tl.store(r, 1)
  }

-- (i) Reverse control: a store on one launch-determined arm between the two
-- barriers (the other arm is quiet, but the join is not).
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    num = tl.num_programs(0)
    lanes(p)
    __syncthreads()
    if num > 1:
      tl.store(r, 1)
    __syncthreads()
    tl.store(q, 1)
  }

-- (ii) A thread-0 wait and its closing barrier on a region path.
private def threadZeroWait (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    tl.store(q, 1)
    if t == 0:
      while ld_acquire(g, "sys") < 1:
        pass
    __syncthreads()
    tl.store(r, 1)
  }
#axiomsClean threadZeroWait

-- (ii) Reverse control: a statement between the branch and the barrier.
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    tl.store(q, 1)
    if t == 0:
      while ld_acquire(g, "sys") < 1:
        pass
    tl.store(q, 2)
    __syncthreads()
    tl.store(r, 1)
  }

-- (ii) Reverse control: an `else` arm.
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    tl.store(q, 1)
    if t == 0:
      while ld_acquire(g, "sys") < 1:
        pass
    else:
      while ld_acquire(g, "sys") < 2:
        pass
    __syncthreads()
    tl.store(r, 1)
  }

-- (ii) Reverse control (review B1): a binding in the body. It would set only
-- thread 0's `x`, but the CTA agent's for every thread.
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    x = tl.program_id(0) + 1
    lanes(p)
    __syncthreads()
    st(q, 1)
    if t == 0:
      x = tl.program_id(0) + 5
    __syncthreads()
    st(r + x, 1)
  }

-- (ii) Reverse control: the test is on a name derived from `t`.
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    u = t + 1
    lanes(p)
    __syncthreads()
    tl.store(q, 1)
    if u == 0:
      while ld_acquire(g, "sys") < 1:
        pass
    __syncthreads()
    tl.store(r, 1)
  }

-- (ii) Reverse control: a barrier inside the branch.
/-- error: TritonDist: unsupported region control or lane-dependent CTA statement -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    tl.store(q, 1)
    if t == 0:
      while ld_acquire(g, "sys") < 1:
        pass
      __syncthreads()
    __syncthreads()
    tl.store(r, 1)
  }

-- (ii) Reverse control: the wait reads a lane alias other than `t`.
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    u = tl.program_id(0) + 5
    u = t + 7
    lanes(p)
    __syncthreads()
    tl.store(q, 1)
    if t == 0:
      while ld_acquire(g + u, "sys") < 1:
        pass
    __syncthreads()
    tl.store(r, 1)
  }

-- (ii) Reverse control: a block operation in the thread-0 body.
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    tl.store(q, 1)
    if t == 0:
      tl.store(r + tl.arange(0, 4), 1)
    __syncthreads()
    tl.store(r, 1)
  }

-- (ii) The same reading in a kernel without the checked adapter (scope B, the
-- implemented choice): an explicit region, CTA work, the thread-0 wait and its
-- closing barrier.
private def plainThreadZeroWait (p q g : RegionName) : Body := triton {
  t = tid(0)
  with dl.simt_exec_region() as (lane, size) {
    st(p + lane, 1)
  }
  tl.store(q, 1)
  if t == 0 { while ld_acquire(g, "sys") < 1 { pass } }
  __syncthreads()
}
#axiomsClean plainThreadZeroWait

-- (ii) Reverse control without the adapter: a release store in the body.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q g : RegionName) : Body := triton {
  t = tid(0)
  with dl.simt_exec_region() as (lane, size) {
    st(p + lane, 1)
  }
  tl.store(q, 1)
  if t == 0 { st(g, 1, scope="gpu", semantic="release") }
  __syncthreads()
}

-- (ii) Reverse control without the adapter (review B1): a binding in the body.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r g : RegionName) : Body := triton {
  t = tid(0)
  x = tl.program_id(0) + 1
  with dl.simt_exec_region() as (lane, size) {
    st(p + lane, 1)
  }
  st(q, 1)
  if t == 0 { x = tl.program_id(0) + 5 }
  __syncthreads()
  st(r + x, 1)
}

-- (ii) Reverse control without the adapter (second delta review): the test is
-- on a name derived from `tid(0)`, not on the `tid(0)` name itself. No thread
-- has `u == 0`, so the CTA agent must not perform the wait.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q g : RegionName) : Body := triton {
  t = tid(0)
  u = t + 1
  with dl.simt_exec_region() as (lane, size) {
    st(p + lane, 1)
  }
  tl.store(q, 1)
  if u == 0 { while ld_acquire(g, "sys") < 1 { pass } }
  __syncthreads()
}

-- (ii) Reverse control without the adapter: the wait reads a lane alias.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q g : RegionName) : Body := triton {
  t = tid(0)
  u = t + 7
  with dl.simt_exec_region() as (lane, size) {
    st(p + lane, 1)
  }
  tl.store(q, 1)
  if t == 0 { while ld_acquire(g + u, "sys") < 1 { pass } }
  __syncthreads()
}

/-! ### Repeated launch-determined tests (#1476 review, D3 L183 and L235)

The walk records each launch-determined branch condition it splits on, with
the arm taken, until one of its names is written. A repeated test of the same
condition takes the known arm only, so the infeasible path (CTA 0 ran the
lanes, then takes the `else` arm of the same test) is not checked. -/

private def repeatedTest (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    if pid == 0:
      lanes(p)
      __syncthreads()
    if pid == 0:
      tl.store(q, 1)
    else:
      tl.store(r, 1)
      __syncthreads()
      tl.store(r, 2)
  }
#axiomsClean repeatedTest

-- Reverse control: `pid` is written between the two tests, so the second
-- test is not known and the infeasible path is checked (A13).
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    pid = tl.program_id(0)
    if pid == 0:
      lanes(p)
      __syncthreads()
    pid = tl.program_id(0)
    if pid == 0:
      tl.store(q, 1)
    else:
      tl.store(r, 1)
      __syncthreads()
      tl.store(r, 2)
  }

/-! A13 reading 3 (#1476, D3 repairs C8 and C11; presented, not signed; owner lists
19 item 2 and 21 item 6). The reading applies only where `tritonDist.a13Reading3`
is set (`scripts/check_implicit_region_exceptions.py` allowlists these
declarations). The target shapes are accepted; each reverse control is refused
with the message of the condition it breaks. -/

private def ctaFillSource : SourceProcedure := with_dist_source in
  with_triton_params (w) constexpr_args [] in triton {
    tl.store(w, 0)
  }

private def ctaFillBinding : Binding := {
  source := ctaFillSource, signature := {pointers := [("w", .i64)]}, lane := Bool.false }

private def gridSig : CallSignature := {
  pointers := [("p", .i32), ("q", .i32), ("r", .i32), ("g", .i64), ("buf", .u64)]
  constexpr := ["launch_cooperative_grid"] }

-- Target shape of entry (b) and a consumed `__syncthreads` exit (repaired D3 C8): the
-- zeroing branch, its `quiet` and the barrier in one statement list, then CTA work.
set_option tritonDist.a13Reading3 true in
def r3EntryB (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    n = dl.num_ranks()
    pid = tl.program_id(0)
    if pid == 0:
      if t == 0:
        for i in range(1 + n):
          libshmem_device.signal_op(g + i, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
      libshmem_device.quiet()
      __syncthreads()
      tl.store(q, 1)
      __syncthreads()
      lanes(p)
      __syncthreads()
  }

-- Entry (a): after a lane-source call, an opening `__syncthreads` immediately before the
-- branch in the same statement list; a consumed `__syncthreads` exit, then a call.
set_option tritonDist.a13Reading3 true in
def r3EntryA (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    tl.store(q, 1)
    __syncthreads()
    if t == 0:
      libshmem_device.signal_op(g, 1, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    libshmem_device.quiet()
    __syncthreads()
    lanes(r)
    __syncthreads()
  }

-- Target shape of entry (a) with the grid exit, as D3 C11 (nesting rule): the branch
-- ends the arm of `if pid == 0:`; the `quiet` and the grid barrier, with the source's
-- own flag, are the first statements after that `if`.
-- The source's flag is specialized to its literal value, so its binding is unused.
set_option linter.unusedVariables false in
set_option tritonDist.a13Reading3 true in
def r3GridExit (p q r g buf : RegionName) : Body :=
  let launch_cooperative_grid : Bool := Bool.true
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature gridSig in triton {
    t = tid(0)
    n = dl.num_ranks()
    pid = tl.program_id(0)
    lanes(p)
    __syncthreads()
    if pid == 0:
      tl.store(q, 1)
      libshmem_device.quiet()
      __syncthreads()
      if t == 0:
        for i in range(n):
          libshmem_device.signal_op(g + i, 1, libshmem_device.NVSHMEM_SIGNAL_SET, i)
    libshmem_device.quiet()
    barrier_on_this_grid(buf, launch_cooperative_grid)
  }

-- D3's C11 position: an earlier `if pid == 0:` (D3 L195), left before the next one, whose
-- continuation is as long as the opening barrier's (L303). The opening barrier does not
-- end an arm, so it is consumed.
set_option linter.unusedVariables false in
set_option tritonDist.a13Reading3 true in
def r3GridExitAfterIf (p q r g buf : RegionName) : Body :=
  let launch_cooperative_grid : Bool := Bool.true
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature gridSig in triton {
    t = tid(0)
    n = dl.num_ranks()
    pid = tl.program_id(0)
    lanes(p)
    __syncthreads()
    if pid == 0:
      x = pid + 1
    if pid == 0:
      tl.store(q, 1)
      libshmem_device.quiet()
      __syncthreads()
      if t == 0:
        for i in range(n):
          libshmem_device.signal_op(g + i, 1, libshmem_device.NVSHMEM_SIGNAL_SET, i)
    libshmem_device.quiet()
    barrier_on_this_grid(buf, launch_cooperative_grid)
  }

-- The target shape in a declaration that does not enable the reading.
/-- error: TritonDist: A13 reading 3 is not enabled in this declaration (tritonDist.a13Reading3) -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    if t == 0:
      libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    libshmem_device.quiet()
    __syncthreads()
    tl.store(q, 1)
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- A procedure call (a lane-source call) between the branch and its `quiet`.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 refuses a procedure call between the elected branch and its quiet -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    if t == 0:
      libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    lanes(q)
    libshmem_device.quiet()
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- A launch-determined branch between the branch and its `quiet`.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 refuses a branch between the elected branch and its quiet -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    pid = tl.program_id(0)
    if t == 0:
      libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    if pid == 0:
      tl.store(q, 1)
    libshmem_device.quiet()
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- A CTA store through the signalled pointer's neighbour between the branch and its `quiet`.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 refuses a store between the elected branch and its quiet -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    if t == 0:
      libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    tl.store(g + 1, 0)
    libshmem_device.quiet()
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- Reverse control R20: a CTA procedure passed `g + 1` between the branch and its `quiet`.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 requires a CTA quiet immediately after the elected branch -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding, cta_fill := ctaFillBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    if t == 0:
      libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    cta_fill(g + 1)
    libshmem_device.quiet()
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- A load and a data-dependent branch between the branch and its `quiet`.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 refuses a load between the elected branch and its quiet -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    if t == 0:
      libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    v = ld(r)
    if v > 0:
      tl.store(q, 1)
    libshmem_device.quiet()
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- Nesting rule: a scalar binding after the branch inside the enclosing `if` arm, before
-- the `quiet` that follows that `if`.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 refuses a binding between the elected branch and its quiet -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  let launch_cooperative_grid : Bool := Bool.true
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature gridSig in triton {
    t = tid(0)
    pid = tl.program_id(0)
    lanes(p)
    __syncthreads()
    if pid == 0:
      tl.store(q, 1)
      __syncthreads()
      if t == 0:
        libshmem_device.signal_op(g, 1, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
      x = pid + 1
    libshmem_device.quiet()
    barrier_on_this_grid(buf, launch_cooperative_grid)
  }

-- An ordinary store by thread 0 between the `quiet` and the barrier.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 requires the quiet after the elected branch to be followed immediately by an exit barrier -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    if t == 0:
      libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    libshmem_device.quiet()
    if t == 0:
      st(q, 1)
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- A3a (pre-review F1): the branch ends the arm of `if pid == 0:`; the `quiet` and a CTA
-- `__syncthreads` follow that `if`, which other CTAs reach without the branch.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 does not consume a CTA __syncthreads reached after leaving an enclosing if (not an exit barrier) -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    pid = tl.program_id(0)
    if pid == 0:
      if t == 0:
        libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    libshmem_device.quiet()
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- Pre-review F1: under entry (b), the consumed exit `__syncthreads`, then a CTA store,
-- then a lane-source call with no barrier between the store and the call.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work (the last barrier was an exit barrier consumed by A13 reading 3) -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    if t == 0:
      libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    libshmem_device.quiet()
    __syncthreads()
    tl.store(q, 1)
    lanes(p)
    __syncthreads()
  }

-- A body that is not SET-only: `NVSHMEM_SIGNAL_ADD`.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 requires an elected branch body of NVSHMEM_SIGNAL_SET signal_op calls and range loops only -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    if t == 0:
      libshmem_device.signal_op(g, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, 0)
    libshmem_device.quiet()
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- A pointer argument that reads the thread index.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 requires signal arguments and loop headers that read no memory, thread index or lane alias -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    if t == 0:
      libshmem_device.signal_op(g + t, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    libshmem_device.quiet()
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- No entry: a CTA store before the branch and no opening barrier.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 requires an opening __syncthreads immediately before the elected branch in the same statement list, or no CTA work before it -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    tl.store(q, 1)
    if t == 0:
      libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    libshmem_device.quiet()
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- The opening barrier is the closing barrier of a lane-source call.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 does not take the closing barrier of a lane-source call, of reading 2 or of reading (b′) as the opening barrier -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    if t == 0:
      libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    libshmem_device.quiet()
    __syncthreads()
    lanes(r)
    __syncthreads()
  }

-- An exit through `barrier_on_this_grid` with a false cooperative flag.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 requires a cooperative barrier_on_this_grid exit with a launch-determined pointer -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  let launch_cooperative_grid : Bool := Bool.false
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature gridSig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    tl.store(q, 1)
    __syncthreads()
    if t == 0:
      libshmem_device.signal_op(g, 1, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    libshmem_device.quiet()
    barrier_on_this_grid(buf, launch_cooperative_grid)
  }

-- C2 routing (#1621, coordinator tier A): C2's shape (D3 L242), an elected ADD branch
-- ending a loop body with no CTA `quiet` after it in its statement list, is not a
-- reading-3 candidate. With the reading on it gets the old rules' refusal (the second
-- iteration's call follows the signal), the same as with the reading off, and not the
-- reading's body message.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    num = tl.num_programs(0)
    t = tid(0)
    for i in range(num):
      lanes(p)
      __syncthreads()
      if t == 0:
        libshmem_device.signal_op(g, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, 0)
  }

/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    num = tl.num_programs(0)
    t = tid(0)
    for i in range(num):
      lanes(p)
      __syncthreads()
      if t == 0:
        libshmem_device.signal_op(g, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, 0)
  }

-- The repaired D3 C8 (L144-L151) and C11 (L302-L313), copied verbatim with the bindings
-- they read. Their `range(local_world_size)` headers (L148, L305) have a constexpr bound,
-- which `with_triton_signature` respells as `tl.for`; the region front end must still
-- issue the branch as thread 0's signals.
private def d3Sig : CallSignature := {
  pointers := [("signal_pad", .i64), ("send_recv_num_tokens", .i32), ("grid_barrier_signal", .i64),
    ("out", .i32)]
  constexpr := ["local_world_size", "launch_cooperative_grid"] }

set_option linter.unusedVariables false in
set_option tritonDist.a13Reading3 true in
def r3C8Repaired (signal_pad send_recv_num_tokens grid_barrier_signal out : RegionName)
    (local_world_size : Nat) : Body :=
  let launch_cooperative_grid : Bool := Bool.true
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature d3Sig in triton {
    thread_idx = tid(0)
    pid = tl.program_id(0)
    rank = dl.rank()
    world_size = dl.num_ranks()
    node_id = rank // local_world_size
    local_rank = rank % local_world_size
    nnodes = world_size // local_world_size
    fwd_signal = signal_pad + 1 + nnodes + local_world_size
    if pid == 0:
        if thread_idx == 0:
            for zero_word in range(1 + nnodes):
                libshmem_device.signal_op(signal_pad + zero_word, 0, libshmem_device.NVSHMEM_SIGNAL_SET, rank)
            for zero_word in range(local_world_size):
                libshmem_device.signal_op(fwd_signal + zero_word, 0, libshmem_device.NVSHMEM_SIGNAL_SET, rank)
        libshmem_device.quiet()
        __syncthreads()
        tl.store(send_recv_num_tokens, 1)
        __syncthreads()
        lanes(out)
        __syncthreads()
  }

set_option linter.unusedVariables false in
set_option tritonDist.a13Reading3 true in
def r3C11Repaired (signal_pad send_recv_num_tokens grid_barrier_signal out : RegionName)
    (local_world_size : Nat) : Body :=
  let launch_cooperative_grid : Bool := Bool.true
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature d3Sig in triton {
    thread_idx = tid(0)
    pid = tl.program_id(0)
    rank = dl.rank()
    world_size = dl.num_ranks()
    node_id = rank // local_world_size
    local_rank = rank % local_world_size
    nnodes = world_size // local_world_size
    fwd_signal = signal_pad + 1 + nnodes + local_world_size
    lanes(out)
    __syncthreads()
    if pid == 0:
        tl.store(send_recv_num_tokens, 1)
        libshmem_device.quiet()
        __syncthreads()
        if thread_idx == 0:
            for fwd_local_rank in range(local_world_size):
                libshmem_device.signal_op(
                    fwd_signal + local_rank,
                    1,
                    libshmem_device.NVSHMEM_SIGNAL_SET,
                    fwd_local_rank + node_id * local_world_size,
                )
    libshmem_device.quiet()
    barrier_on_this_grid(grid_barrier_signal, launch_cooperative_grid)
  }

-- Reverse control: C11 without its `if thread_idx == 0:` election. The constexpr loop's
-- signals are every thread's, not thread 0's: reading 3 does not apply, and the old rules
-- refuse the shape (the message is the same with the fix reverted).
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: CTA-level __syncthreads requires a whole-CTA agent -/
#guard_msgs in
example (signal_pad send_recv_num_tokens grid_barrier_signal out : RegionName)
    (local_world_size : Nat) : Body :=
  let launch_cooperative_grid : Bool := Bool.true
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature d3Sig in triton {
    thread_idx = tid(0)
    pid = tl.program_id(0)
    rank = dl.rank()
    world_size = dl.num_ranks()
    node_id = rank // local_world_size
    local_rank = rank % local_world_size
    nnodes = world_size // local_world_size
    fwd_signal = signal_pad + 1 + nnodes + local_world_size
    lanes(out)
    __syncthreads()
    if pid == 0:
        tl.store(send_recv_num_tokens, 1)
        libshmem_device.quiet()
        __syncthreads()
        for fwd_local_rank in range(local_world_size):
            libshmem_device.signal_op(
                fwd_signal + local_rank,
                1,
                libshmem_device.NVSHMEM_SIGNAL_SET,
                fwd_local_rank + node_id * local_world_size,
            )
    libshmem_device.quiet()
    barrier_on_this_grid(grid_barrier_signal, launch_cooperative_grid)
  }

-- The marker binding is reserved: a source that spells it is refused.
/-- error: TritonDist: the name __a13_reading3__ is reserved for A13 reading 3 -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    __a13_reading3__ = 0
    lanes(p)
    __syncthreads()
  }

-- The marker is gated by an internal option that only the checked adapter sets:
-- with the reading enabled, a plain quotation that spells it before thread 0's
-- signal after a CTA store is refused (#1621 review probes v4-v6); without the
-- marker the same kernel is refused by the release check.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: the name __a13_reading3__ is reserved for A13 reading 3 -/
#guard_msgs in
example (q r g : RegionName) : Body := triton {
  t = tid(0)
  with dl.simt_exec_region() as (u, n) { st(r + u, 2) }
  tl.store(q, 1)
  __a13_reading3__ = 0
  if t == 0 { libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0) }
}

set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: thread-0 release requires a CTA __syncthreads() after the last CTA event or memory access -/
#guard_msgs in
example (q r g : RegionName) : Body := triton {
  t = tid(0)
  with dl.simt_exec_region() as (u, n) { st(r + u, 2) }
  tl.store(q, 1)
  if t == 0 { libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0) }
}

-- The same through the adapter with no checked call, so `CheckedLaneScope.prepare` never runs.
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: the name __a13_reading3__ is reserved for A13 reading 3 -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    with dl.simt_exec_region() as (u, n) { st(r + u, 2) }
    tl.store(q, 1)
    __a13_reading3__ = 0
    if t == 0 { libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0) }
  }

/-! ### Checked call exit (#1534, D3 refusal inventory row 4)

The walk consumes a checked call's closing barrier and emits the reserved
marker `__vt_checked_exit__ = 0` in its place. Right after the call's region,
`forkBlock` reads the marker as a clean exit: the exit handoff and a next
implicit region's entry handoff have no CTA work between them, as with one
source `__syncthreads()`. Other readings still see the region's CTA work. -/

/-- Test only: elaborate as the procedure adapter does after the checked walk
(the internal option is not registered, so a source cannot set it). -/
elab "after_checked_scope%" t:term : term <= expected =>
  Lean.withOptions (·.setBool `tritonDist.checkedExitMarker Bool.true) (Lean.Elab.Term.elabTerm t expected)

-- Accepted: the marker as the walk emits it, then a thread-0 implicit region
-- with its closing barrier. It elaborates to the program with one source barrier.
private def exitMarker (q r : RegionName) : Body := after_checked_scope% triton {
  t = tid(0)
  with dl.simt_exec_region() as (u, n) { st(r + u, 2) }
  __vt_checked_exit__ = 0
  if t == 0 { x = ld(q)
    st(r, x) }
  __syncthreads()
}

private def exitBarrier (q r : RegionName) : Body := triton {
  t = tid(0)
  with dl.simt_exec_region() as (u, n) { st(r + u, 2) }
  __syncthreads()
  if t == 0 { x = ld(q)
    st(r, x) }
  __syncthreads()
}

set_option maxRecDepth 24000 in
set_option maxHeartbeats 10000000 in
theorem checkedExitIsOneBarrier : exitMarker "q" "r" = exitBarrier "q" "r" := by rfl'
#axiomsClean checkedExitIsOneBarrier

-- The D3 L279 shape through the adapter: the entry of the thread-0 region is
-- now accepted; what remains refused is its missing closing barrier (row 5).
-- Before #1534 this was "requires a separating __syncthreads after CTA work".
/-- error: TritonDist: implicit region requires a closing __syncthreads before CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    if t == 0:
      x = ld(q)
      st(r, x)
  }

-- Reverse control: CTA work between the consumed barrier and the region.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    tl.store(q, 1)
    if t == 0:
      x = ld(q)
      st(r, x)
  }

-- Reverse control: the marker counts only right after the region.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r : RegionName) : Body := after_checked_scope% triton {
  t = tid(0)
  with dl.simt_exec_region() as (u, n) { st(r + u, 2) }
  tl.store(q, 1)
  __vt_checked_exit__ = 0
  if t == 0 { x = ld(q)
    st(r, x) }
  __syncthreads()
}

-- Reverse controls for the join of `checkedExit`: CTA work reaches the
-- thread-0 region without a barrier on one path, so every one is refused.
-- (5a) The marker on one arm, CTA work on the other.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (q r : RegionName) : Body := after_checked_scope% triton {
  t = tid(0)
  pid = tl.program_id(0)
  if pid == 0 {
    with dl.simt_exec_region() as (u, n) { st(r + u, 2) }
    __vt_checked_exit__ = 0
  } else {
    tl.store(q, 1)
  }
  if t == 0 { x = ld(q)
    st(r, x) }
  __syncthreads()
}

-- (5b) CTA work before a one-armed `if` holding the region and the marker.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (q r : RegionName) : Body := after_checked_scope% triton {
  t = tid(0)
  pid = tl.program_id(0)
  tl.store(q, 1)
  if pid == 0 {
    with dl.simt_exec_region() as (u, n) { st(r + u, 2) }
    __vt_checked_exit__ = 0
  }
  if t == 0 { x = ld(q)
    st(r, x) }
  __syncthreads()
}

-- (6b) CTA work, then a loop of region and marker: the zero-trip path is dirty.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (q r : RegionName) : Body := after_checked_scope% triton {
  t = tid(0)
  num = tl.num_programs(0)
  tl.store(q, 1)
  for i in range(num) {
    with dl.simt_exec_region() as (u, n) { st(r + u, 2) }
    __vt_checked_exit__ = 0
  }
  if t == 0 { x = ld(q)
    st(r, x) }
  __syncthreads()
}

-- Reverse control: an ordinary region with no barrier keeps its refusal.
/-- error: TritonDist: implicit region requires a separating __syncthreads after CTA work -/
#guard_msgs in
example (p q r : RegionName) : Body := triton {
  t = tid(0)
  with dl.simt_exec_region() as (u, n) { st(r + u, 2) }
  if t == 0 { x = ld(q)
    st(r, x) }
  __syncthreads()
}

-- Reverse controls: a source that spells the marker, through the adapter
-- and in a plain quotation.
/-- error: TritonDist: the name __vt_checked_exit__ is reserved for a checked call exit -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __vt_checked_exit__ = 0
    if t == 0:
      x = ld(q)
      st(r, x)
    __syncthreads()
  }

/-- error: TritonDist: the name __vt_checked_exit__ is reserved for a checked call exit -/
#guard_msgs in
example (p q r : RegionName) : Body := triton {
  t = tid(0)
  with dl.simt_exec_region() as (u, n) { st(r + u, 2) }
  __vt_checked_exit__ = 0
  if t == 0 { x = ld(q)
    st(r, x) }
  __syncthreads()
}

/-! ### A13 reading (b′): implicit-region closer on a lane-source path (#1534, D3 row 5, C16)

Owner list 24 (2026-12-14): probe as a deviation; presented, not accepted, not
signed. Option `tritonDist.a13ReadingB5`, allowed by
`scripts/check_implicit_region_exceptions.py` only on the repaired D3 quotation
and on these tests (Coverage). Where it is enabled, on a path that reached a
SIMT region before and with no CTA work since the last barrier, the
`__syncthreads()` immediately after a branch `if t == 0:` in the same statement
list closes the implicit region that A14 reads there. -/

-- The D3 L279 shape with (b′)'s added barrier: acquire loads and release stores
-- by thread 0 after the consumed closing barrier of a call, then CTA work.
set_option tritonDist.a13ReadingB5 true in
def implicitCloser (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    if t == 0:
      x = ld(q, scope='gpu', semantic='acquire') + ld(q + 1, scope='gpu', semantic='acquire')
      st(r, x, scope='gpu', semantic='release')
      st(r + 1, x, scope='gpu', semantic='release')
    __syncthreads()
    tl.store(g, 1)
  }
#axiomsClean implicitCloser

section D3Token
-- The D3 quotation's source grammar (`tl.cast` dtypes and constexprs in colon suites),
-- active only in this section.
open VeriTile.Dist.Frontend.TritonExt.Constexpr VeriTile.Dist.Frontend.TritonExt.Range
open VeriTile.Dist.Frontend.TritonExt.PointerOperands VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
-- As in the D3 quotation.
set_option maxRecDepth 24000
set_option maxHeartbeats 60000000

private def d3TokenSig : CallSignature := {
  pointers := [("in_splits_offsets", .i32), ("out_splits_offsets", .i32), ("partial_sum_ptr", .i32),
    ("send_recv_num_tokens", .i32), ("signal_pad", .i64), ("out", .i32)]
  scalars := [("stage", .integer)]
  constexpr := ["rank_in_row", "num_expert_per_rank", "local_world_size", "num_warps", "MAJOR_ALIGN"] }

-- Positive control: the repaired D3 source L268-L290, verbatim (the D3
-- `check_sources.py` checks it is still the source text), inside `if pid == 0:` with
-- the D2 scan bound as a checked procedure as in the D3 quotation. A lane-source
-- call stands for the L254-L267 transpose or SIMT region before L268.
set_option tritonDist.a13ReadingB5 true in
def d3TokenCloser (in_splits_offsets out_splits_offsets partial_sum_ptr send_recv_num_tokens signal_pad
      out : RegionName) (stage : Int) (rank_in_row : Bool)
      (num_expert_per_rank local_world_size num_warps MAJOR_ALIGN : Nat) : Body :=
  with_checked_dist_procedures [
      single_block_prefix_sum_kernel_scan_scan := VeriTile.Bench.AllToAllVdev2DOffset.prefixBinding,
      lanes := laneBinding] in
  with_triton_signature d3TokenSig in triton {
    thread_idx = tid(0)
    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)
    world_size = dl.num_ranks()
    nnodes = world_size // local_world_size
    nsplits = world_size * num_expert_per_rank
    in_splits = in_splits_offsets
    in_offsets = in_splits_offsets + nsplits
    out_splits = out_splits_offsets
    out_source_offset = out_splits_offsets + nsplits
    per_node_data_signal = signal_pad + 1
    if pid == 0:
        lanes(out)
        __syncthreads()
        single_block_prefix_sum_kernel_scan_scan(
            out_splits,
            partial_sum_ptr,
            out_source_offset,  # as the output
            num_expert_per_rank if rank_in_row else world_size,  # row and col are reversed
            world_size if rank_in_row else num_expert_per_rank,
            num_warps=num_warps,
            MAJOR_ALIGN=MAJOR_ALIGN,
        )
        __syncthreads()
        if thread_idx == 0:
            num_send_tokens = ld(in_offsets + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire') + ld(
                in_splits + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire')
            num_send_tokens = tl.cast(num_send_tokens, tl.int32)
            num_recv_tokens = ld(out_source_offset + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire') + ld(
                out_splits + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire')
            num_recv_tokens = tl.cast(num_recv_tokens, tl.int32)
            st(send_recv_num_tokens + stage * 2, num_send_tokens, scope='gpu', semantic='release')
            st(send_recv_num_tokens + stage * 2 + 1, num_recv_tokens, scope='gpu', semantic='release')
        __syncthreads()
        for relay_src_node in range(nnodes):
            libshmem_device.signal_wait_until(per_node_data_signal + relay_src_node, libshmem_device.NVSHMEM_CMP_GE, num_pid - 1)
  }
#axiomsClean d3TokenCloser

-- Coverage: the verbatim D3 control in a declaration that does not enable the reading.
/-- error: TritonDist: A13 reading (b′) is not enabled in this declaration (tritonDist.a13ReadingB5) -/
#guard_msgs in
example (in_splits_offsets out_splits_offsets partial_sum_ptr send_recv_num_tokens signal_pad
      out : RegionName) (stage : Int) (rank_in_row : Bool)
      (num_expert_per_rank local_world_size num_warps MAJOR_ALIGN : Nat) : Body :=
  with_checked_dist_procedures [
      single_block_prefix_sum_kernel_scan_scan := VeriTile.Bench.AllToAllVdev2DOffset.prefixBinding,
      lanes := laneBinding] in
  with_triton_signature d3TokenSig in triton {
    thread_idx = tid(0)
    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)
    world_size = dl.num_ranks()
    nnodes = world_size // local_world_size
    nsplits = world_size * num_expert_per_rank
    in_splits = in_splits_offsets
    in_offsets = in_splits_offsets + nsplits
    out_splits = out_splits_offsets
    out_source_offset = out_splits_offsets + nsplits
    per_node_data_signal = signal_pad + 1
    if pid == 0:
        lanes(out)
        __syncthreads()
        single_block_prefix_sum_kernel_scan_scan(
            out_splits,
            partial_sum_ptr,
            out_source_offset,  # as the output
            num_expert_per_rank if rank_in_row else world_size,  # row and col are reversed
            world_size if rank_in_row else num_expert_per_rank,
            num_warps=num_warps,
            MAJOR_ALIGN=MAJOR_ALIGN,
        )
        __syncthreads()
        if thread_idx == 0:
            num_send_tokens = ld(in_offsets + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire') + ld(
                in_splits + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire')
            num_send_tokens = tl.cast(num_send_tokens, tl.int32)
            num_recv_tokens = ld(out_source_offset + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire') + ld(
                out_splits + (tl.cast(nsplits, tl.int32) - 1), scope='gpu', semantic='acquire')
            num_recv_tokens = tl.cast(num_recv_tokens, tl.int32)
            st(send_recv_num_tokens + stage * 2, num_send_tokens, scope='gpu', semantic='release')
            st(send_recv_num_tokens + stage * 2 + 1, num_recv_tokens, scope='gpu', semantic='release')
        __syncthreads()
        for relay_src_node in range(nnodes):
            libshmem_device.signal_wait_until(per_node_data_signal + relay_src_node, libshmem_device.NVSHMEM_CMP_GE, num_pid - 1)
  }

end D3Token

-- Coverage: the target shape where the reading is not enabled.
/-- error: TritonDist: A13 reading (b′) is not enabled in this declaration (tritonDist.a13ReadingB5) -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    if t == 0:
      x = ld(q)
      st(r, x)
    __syncthreads()
    tl.store(g, 1)
  }

-- Reverse control: CTA work between the branch and the barrier.
set_option tritonDist.a13ReadingB5 true in
/-- error: TritonDist: A13 reading (b′) requires the __syncthreads immediately after the thread-0 branch in the same statement list -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    if t == 0:
      x = ld(q)
      st(r, x)
    tl.store(g, 2)
    __syncthreads()
    tl.store(g, 1)
  }

-- Reverse control: the branch ends an arm of `if pid == 0:` and the barrier
-- follows the `if` (not the same statement list).
set_option tritonDist.a13ReadingB5 true in
/-- error: TritonDist: A13 reading (b′) does not take a __syncthreads reached after leaving an enclosing if as the closer -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    pid = tl.program_id(0)
    lanes(p)
    __syncthreads()
    if pid == 0:
      if t == 0:
        x = ld(q)
        st(r, x)
    __syncthreads()
    tl.store(g, 1)
  }

-- Reverse control: the closer is no previous barrier of reading 1, so a second
-- barrier right after it is an ordinary one.
set_option tritonDist.a13ReadingB5 true in
/-- error: TritonDist: A13 reading (b′) does not take the closing barrier of a thread-0 implicit region as a previous barrier for reading 1 -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    if t == 0:
      x = ld(q)
      st(r, x)
    __syncthreads()
    __syncthreads()
    tl.store(g, 1)
  }

-- Reverse control: before any call the path has no SIMT region, so the barrier
-- stays ordinary (the reading is for lane-source paths only), and the later call
-- is refused (A13).
set_option tritonDist.a13ReadingB5 true in
/-- error: TritonDist: A13 reading (b′) requires a SIMT region earlier on the path of the thread-0 branch -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    if t == 0:
      x = ld(q)
      st(r, x)
    __syncthreads()
    tl.store(g, 1)
    __syncthreads()
    lanes(p)
    __syncthreads()
  }

-- Reverse control: CTA work between the call's closing barrier and the branch
-- (A14 condition 1), so the barrier after the branch is not a closer.
set_option tritonDist.a13ReadingB5 true in
/-- error: TritonDist: A13 reading (b′) requires no CTA work since the last barrier before the thread-0 branch (A14 condition 1) -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    tl.store(g, 2)
    if t == 0:
      x = ld(q)
      st(r, x)
    __syncthreads()
    tl.store(g, 1)
  }

-- Reverse control: the closer is not the separating barrier of a following
-- lane-source call.
set_option tritonDist.a13ReadingB5 true in
/-- error: TritonDist: A13 reading (b′) does not take the closing barrier of a thread-0 implicit region as the separating barrier of a lane-source call -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    if t == 0:
      x = ld(q)
      st(r, x)
    __syncthreads()
    lanes(r)
    __syncthreads()
  }

-- Reverse control: the closer is no opening barrier of reading 3 (entry (a)).
set_option tritonDist.a13ReadingB5 true in
set_option tritonDist.a13Reading3 true in
/-- error: TritonDist: A13 reading 3 does not take the closing barrier of a lane-source call, of reading 2 or of reading (b′) as the opening barrier -/
#guard_msgs in
example (p q r g buf : RegionName) : Body :=
  with_checked_dist_procedures [lanes := laneBinding] in
  with_triton_signature sig in triton {
    t = tid(0)
    lanes(p)
    __syncthreads()
    if t == 0:
      x = ld(q)
      st(r, x)
    __syncthreads()
    if t == 0:
      libshmem_device.signal_op(g, 0, libshmem_device.NVSHMEM_SIGNAL_SET, 0)
    libshmem_device.quiet()
    __syncthreads()
  }

end VeriTile.Tests.CheckedLaneScope
