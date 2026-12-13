-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:623-727
-- Licence: MIT
-- Changes: guarded stage programs over `agentProgramLocal` for the 2-CTA/rank D4 ring consumer (using `moe_utils.py:396-435` at the same pin)
import bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerCuts
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerProducer

/-! Step 1 of the D4 ring consumer (#187, Option A2): guarded `Stages` over
`agentProgramLocal` for every ring consumer CTA `(r : Fin 2, pid : Fin 2)`, reusing
`A2AConsumerLaunch.Stages` and `A2AConsumerProducer.localStages_good`.

Line numbers refer to the upstream Triton-distributed pin `7908e4e` (3 lower than
the vendored files with their 3-line header).

- **2-CTA scale-down:** each rank launches 2 ring consumer CTAs (`npid = 2`, `pid ∈ {0, 1}`),
  scaled down from the pinned host's 6 cooperative CTAs with `num_warps=32`
  (`moe_reduce_rs.py:764, 782–783`), so `value == npid - 1` (`value == 1`) genuinely
  exercises the repaired `sys` `acq_rel` counter RMW (`CounterRepair.ring`, pin `723–726`).
- **Stage guards (`ringGuard`):** memory-free register predicates (`RingRegsAt`) holding the
  11 ring scalar arguments plus `pids`/`numPids` (`npid = 2`), so every stage prepares,
  enters, and emits its fixed group `ringGroup r pid s` on arbitrary memory (`ring_facts`).
- **`ringStages_good`:** `Stages.Good (ringGroup r pid)` (`NextLocal`, `FootprintSound`,
  and fixed emitted groups) for every `(r, pid : Fin 2)`, proved via `localStages_good`.
- **Ring fence & NVSHMEM visibility caveat:** `moe_reduce_rs_fixed.py` inserts
  `libshmem_device.fence()` inside `if value == npid - 1:` directly before `signal_op`,
  lowering under default A14 as its own `(.fence (.shmem .release), [])` event group
  (`r0Fence` / `r1Fence`). In VeriTile's signed model the fence adds no edge and no write
  (cross-rank payload visibility still uses the signed `.shmem .release` / `.shmem .acquire`
  `Mode.Pairs` reading of `signal_op` / `signal_wait_until` under `.ownRank`, which
  NVSHMEM 3.6.5 does not document — neither for `signal_op` nor as an acquire on
  `signal_wait_until`, E-NV10/E-NV27/E-NV3/E-NV8/E-NV28; no "remove the fence, must fail"
  control exists); write-side coverage across CTAs rests on the owner-signed named assumption A21
  `d4_ring_signal_fence_cumulative`, and reader-side visibility after `signal_wait_until`
  on the owner-signed named assumption A22 `d4_ring_signal_wait_acquire` (signed
  2026-12-13, owner list 13). -/

namespace VeriTile.Bench.MoeReduceRS.RingConsumerLaunch
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer
open VeriTile.Bench.MoeReduceRS.RingConsumerCuts
noncomputable section
set_option maxRecDepth 30000

/-- Memory-free stage guard for ring consumer CTA `(r, pid)`. Round 0 stages keep
`segment = peerOf r`; round 1 stages keep `segment = r`; `__syncthreads()` phase stages
and `done` run on any view; `stuck` has guard `False`. -/
def ringGuard (r pid : Nat) : RPC → BlockState → Prop
  | .ready, b => RingRegsAt r pid (peerOf r) b
  | .r0ComputePub, b => RingRegsAt r pid (peerOf r) b
  | .r0Fence, b => RingRegsAt r pid (peerOf r) b
  | .r0Branch _, b => RingRegsAt r pid (peerOf r) b
  | .r1Wait, b => RingRegsAt r pid (peerOf r) b
  | .r1PhaseArr, _ => True
  | .r1PhaseWait, _ => True
  | .r1ComputePub, b => RingRegsAt r pid r b
  | .r1Fence, b => RingRegsAt r pid r b
  | .r1Branch _, b => RingRegsAt r pid r b
  | .done, _ => True
  | .stuck, _ => False

theorem ringGuard_memFree (r pid : Nat) (s : RPC) : MemFree (ringGuard r pid s) := by
  intro b m g
  cases s with
  | ready => exact ringRegsAt_memFree r pid (peerOf r) b m g
  | r0ComputePub => exact ringRegsAt_memFree r pid (peerOf r) b m g
  | r0Fence => exact ringRegsAt_memFree r pid (peerOf r) b m g
  | r0Branch _ => exact ringRegsAt_memFree r pid (peerOf r) b m g
  | r1Wait => exact ringRegsAt_memFree r pid (peerOf r) b m g
  | r1PhaseArr => trivial
  | r1PhaseWait => trivial
  | r1ComputePub => exact ringRegsAt_memFree r pid r b m g
  | r1Fence => exact ringRegsAt_memFree r pid r b m g
  | r1Branch _ => exact ringRegsAt_memFree r pid r b m g
  | done => trivial
  | stuck => exact g

open Classical in
/-- Stage transition function. On the two `rs_counter` RMW stages (`r0ComputePub` and
`r1ComputePub`), returned old values `0` and `1` select the non-last branch and the
last-arriver fence stage (`r0Fence` / `r1Fence`, followed by `signal_op` at `r0Branch true` /
`r1Branch true`) of `CounterRepair.ring`; any other value transitions to `stuck`. -/
def ringCont : RPC → List (Option MemCell) → RPC
  | .ready, _ => .r0ComputePub
  | .r0ComputePub, vs =>
    if vs = [some (lastVal Bool.false)] then .r0Branch Bool.false
    else if vs = [some (lastVal Bool.true)] then .r0Fence
    else .stuck
  | .r0Fence, _ => .r0Branch Bool.true
  | .r0Branch Bool.true, _ => .r1Wait
  | .r0Branch Bool.false, _ => .r1PhaseArr
  | .r1Wait, _ => .r1PhaseArr
  | .r1PhaseArr, _ => .r1PhaseWait
  | .r1PhaseWait, _ => .r1ComputePub
  | .r1ComputePub, vs =>
    if vs = [some (lastVal Bool.false)] then .r1Branch Bool.false
    else if vs = [some (lastVal Bool.true)] then .r1Fence
    else .stuck
  | .r1Fence, _ => .r1Branch Bool.true
  | .r1Branch Bool.true, _ => .done
  | _, _ => .stuck

/-- Guarded stage program over `agentProgramLocal (ringArgs r pid)` for ring consumer
CTA `(r, pid)`. -/
def ringStages (r pid : Nat) : Stages RPC :=
  localStages (ringArgs r pid) (ringCursor r pid) (ringGuard r pid) ringCont

theorem ringArgs_byteRange (r pid : Nat) (Q : Set BlockCell) : (ringArgs r pid).ByteRangeRespects Q := by
  intro s t _ p off n; rfl

/-- `headsOfCut` is definitionally equal to `A2AConsumerProducer.headsOf`. -/
theorem headsOfCut_eq_headsOf (a : Agent) (o : Option CutResult) :
    headsOfCut a o = headsOf a o := rfl

/-- Under its guard, every stage of ring consumer CTA `(r, pid)` prepares, enters, and
emits its fixed group `ringGroup r pid s`. -/
theorem ring_facts (r pid : Fin 2) (s : RPC) (b : BlockState) (g : ringGuard r pid s b) :
    ((ringCursor r pid s).prepare (ringArgs r pid) b).isSome = Bool.true ∧
    ((ringCursor r pid s).enter b).isSome = Bool.true ∧
    headsOf (ringAgent r pid) ((ringCursor r pid s).prepare (ringArgs r pid) b) = ringGroup r pid s := by
  cases s with
  | ready => rw [g]; exact cut_ready r pid b
  | r0ComputePub => rw [g]; exact cut_r0ComputePub r pid b
  | r0Fence => rw [g]; exact cut_r0Fence r pid b
  | r0Branch last => rw [g]; exact cut_r0Branch r pid last b
  | r1Wait => rw [g]; exact cut_r1Wait r pid b
  | r1PhaseArr => exact (cut_r1Phase r pid b).1
  | r1PhaseWait => exact (cut_r1Phase r pid b).2
  | r1ComputePub => rw [g]; exact cut_r1ComputePub r pid b
  | r1Fence => rw [g]; exact cut_r1Fence r pid b
  | r1Branch last => rw [g]; exact cut_r1Branch r pid last b
  | done => exact cut_done r pid b
  | stuck => exact g.elim

/-- Every ring consumer CTA `(r, pid)` satisfies `Stages.Good`: `NextLocal`,
`FootprintSound`, and fixed emission groups `ringGroup r pid`. -/
theorem ringStages_good (r pid : Fin 2) : (ringStages r pid).Good (ringGroup r pid) :=
  localStages_good (c := ⟨r, [pid]⟩) rfl (ringArgs_byteRange r pid) (ringGuard_memFree r pid)
    (fun s b g => (ring_facts r pid s b g).1)
    (fun s b g => (ring_facts r pid s b g).2.1)
    (fun s b g => (ring_facts r pid s b g).2.2)

/-- Intra-slice cursor continuation check (round 0 + `ringReceive`): within `r0Cursor`,
every emitted group's compiled `rest.resume g vs` agrees with `ringCursor r pid (ringCont s vs)`
on both RMW outcomes (`0` and `1`), across `r0Fence`, and on the post-`signal_op` / `ringReceive` steps. -/
theorem ring_resume_r0 (r pid : Fin 2) (b : BlockState) :
    (resumeNext ((r0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)) [some (lastVal Bool.false)] =
      ringCursor r pid (.r0Branch Bool.false)) ∧
    (resumeNext ((r0Tail r).prepare (ringArgs r pid) (r0PostState r pid b)) [some (lastVal Bool.true)] =
      ringCursor r pid .r0Fence) ∧
    (∀ vs, resumeNext ((ringCursor r pid .r0Fence).prepare (ringArgs r pid)
      (setRingRegs r pid (peerOf r) b)) vs = ringCursor r pid (.r0Branch Bool.true)) ∧
    (∀ vs, resumeNext ((ringCursor r pid (.r0Branch Bool.true)).prepare (ringArgs r pid)
      (setRingRegs r pid (peerOf r) b)) vs = ringCursor r pid .r1Wait) ∧
    (∀ vs, resumeNext ((ringCursor r pid (.r0Branch Bool.false)).prepare (ringArgs r pid)
      (setRingRegs r pid (peerOf r) b)) vs = ringCursor r pid .r1PhaseArr) ∧
    (∀ vs, resumeNext ((ringCursor r pid .r1Wait).prepare (ringArgs r pid)
      (setRingRegs r pid (peerOf r) b)) vs = ringCursor r pid .r1PhaseArr) ∧
    (∀ vs, resumeNext ((ringCursor r pid .r1PhaseArr).prepare (ringArgs r pid) b) vs =
      ringCursor r pid .r1PhaseWait) := by
  fin_cases r <;> fin_cases pid <;>
    exact ⟨by ring_kernel_rfl, by ring_kernel_rfl, fun _ => by ring_kernel_rfl,
      fun _ => by ring_kernel_rfl, fun _ => by ring_kernel_rfl,
      fun _ => by ring_kernel_rfl, fun _ => by ring_kernel_rfl⟩

set_option maxHeartbeats 800000 in
/-- Intra-slice cursor continuation check (round 1): within `r1Cursor`, the `rs_counter`
RMW resumes to `r1Branch false` / `r1Fence` on old values `0` / `1`, `r1Fence` resumes to
`r1Branch true`, and resuming after `r1Branch true`'s `signal_op` finishes (`next = none`,
matching `done`). -/
theorem ring_resume_r1 (r pid : Fin 2) (b : BlockState) :
    (resumeNext (ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b))
      [some (lastVal Bool.false)] = ringCursor r pid (.r1Branch Bool.false)) ∧
    (resumeNext (ringElectedBody.start.prepare (ringArgs r pid) (r1PostState r pid b))
      [some (lastVal Bool.true)] = ringCursor r pid .r1Fence) ∧
    (∀ vs, resumeNext ((ringCursor r pid .r1Fence).prepare (ringArgs r pid)
      (setRingRegs r pid r b)) vs = ringCursor r pid (.r1Branch Bool.true)) ∧
    (∀ vs, ((resumeNext ((ringCursor r pid (.r1Branch Bool.true)).prepare (ringArgs r pid)
      (setRingRegs r pid r b)) vs).prepare (ringArgs r pid) b).map (·.next) = some none) := by
  fin_cases r <;> fin_cases pid <;>
    exact ⟨by ring_kernel_rfl, by ring_kernel_rfl, fun _ => by ring_kernel_rfl,
      fun _ => by ring_kernel_rfl⟩

#axiomsClean ringGuard_memFree
#axiomsClean ring_facts
#axiomsClean ringStages_good
#axiomsClean ring_resume_r0
#axiomsClean ring_resume_r1
#print_trust_assumptions ringStages_good
#print_trust_assumptions ring_resume_r0
#print_trust_assumptions ring_resume_r1

end
end VeriTile.Bench.MoeReduceRS.RingConsumerLaunch
