import bench.dist.moe.moe_reduce_rs.Proofs.RingPerThreadLaunch
import bench.dist.moe.moe_reduce_rs.Proofs.RingPerThreadProofs
import bench.dist.moe.moe_reduce_rs.Proofs.RingPerThreadNegatives
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# D4 (`moe_reduce_rs`) Issue #1590 Part 2: Per-Thread Ring Public Client

Public client (**zero `open private`**) instantiating the per-thread D4 ring kernel proofs
(`RingPerThreadLaunch`, `RingPerThreadProofs`, `RingPerThreadNegatives`) sitting **beside**
the 6 unchanged signed D4 rows at concrete multi-thread geometries `T = 2` and `T = 4` with
exact small-integer FP16/BF16-representable nonzero payloads and `reach := .ownRank`:

1. **`T = 2` (2 threads per ring CTA × 2 CTAs/rank × 2 ranks = 8 ring thread agents + 4 producer agents):**
   - `d4_pt_t2_sound`, `d4_pt_t2_no_fault`, `d4_pt_t2_can_complete` (`none`)
   - `d4_pt_t2_implements_all` (`persist = false` and `true`, A21 + A22): `ImplementsAll` +
     `Completes` + `DRF` with concrete nonzero reduced readbacks across ranks, CTAs, and threads
     (`outAddr 2 0 0 0 = 8`, `outAddr 2 0 0 1 = 24`, `outAddr 2 1 1 1 = 44`), producer counter
     resets (`cntAddr 0 = 0`, `cntAddr 1 = 0`), and exterior sentinel preservation (`42`).
2. **`T = 4` (4 threads per ring CTA × 2 CTAs/rank × 2 ranks = 16 ring thread agents + 4 producer agents):**
   - `d4_pt_t4_sound`, `d4_pt_t4_no_fault`, `d4_pt_t4_can_complete` (`none`)
   - `d4_pt_t4_implements_all` (`persist = false` and `true`, A21 + A22): `ImplementsAll` +
     `Completes` + `DRF` with concrete nonzero reduced readbacks (`outAddr 4 0 0 0 = 8`,
     `outAddr 4 0 0 3 = 56`, `outAddr 4 1 1 3 = 76`), counter resets, and exterior sentinel `42`.
3. **Five load-bearing per-thread and cross-rank negative controls (`none`):**
   - Cross-rank race exposed by a missing intra-CTA `__syncthreads()` #3 (pinned 688 / `moe_reduce_rs_fixed.py:691`) (invisible to the A13 whole-CTA reading; `T = 2` and `T = 4`).
   - Cross-rank race exposed by a missing intra-CTA `__syncthreads()` #1 (pinned 721 / `moe_reduce_rs_fixed.py:724`; arrival replaced by a `.shmem .release` fence emission, which only adds ordering) (invisible to the A13 whole-CTA reading; `T = 2` and `T = 4`).
   - Cross-rank dropped `signal_wait_until` (pinned 686 / `moe_reduce_rs_fixed.py:689`) race (`T = 2`).
   - Unrepaired release-only `rs_counter` RMW (pinned 723 / `moe_reduce_rs.py:726`) race (`T = 2`).
   - Wrong `signal_wait_until` threshold `EQ 2` deadlock (`T = 2`).
4. **`#axiomsClean`** on every theorem and **`#guard_msgs in #print_trust_assumptions`**
   pinning the exact trust footprint of every headline and client theorem.

**Scope honesty:** These unsigned per-thread ring theorems sit **beside** the 6 unchanged signed
D4 rows (`REPORT.md`). They model the 2-rank × 2-CTA/rank × `T`-thread/CTA (`T ≥ 2`) ring body
with explicit intra-CTA `__syncthreads()` barriers (`RoundEdge`, zero `CountingEdge`) and
thread-0 elected cross-rank synchronization under A21 (`d4_ring_signal_fence_cumulative`) and
A22 (`d4_ring_signal_wait_acquire`).
-/

namespace VeriTile.Tests.D4RingPerThread

section

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench
open VeriTile.Bench.MoeReduceRS
open VeriTile.Bench.MoeReduceRS.RingPerThread
open scoped BigOperators

private noncomputable def putCellWrites : CellWrites where
  put s p v := s.putCell p v
  read_same s p v := by simp [DistState.putCell]
  read_other s p q v hne := by simp [DistState.putCell, Function.update_of_ne hne]
  local_frame s p v a := by unfold DistState.SameLocal; cases a <;> rfl
  commute s p q u v hne := by
    cases s
    simp only [DistState.putCell]
    congr 1
    funext x
    by_cases hxp : x = p
    · subst hxp; simp [Function.update_of_ne hne]
    · by_cases hxq : x = q
      · subst hxq; simp [Function.update_of_ne (Ne.symm hne)]
      · simp [Function.update_of_ne hxp, Function.update_of_ne hxq]

/-- Exterior sentinel address outside all D4 per-thread Ring regions. -/
def sentinelAddr : Addr := ⟨.global 0, "sentinel", 0⟩

/-- Cleared 2-rank initial state with exterior `sentinelAddr = 42` and initialized zero
FP16 `symm_buf` cells (supporting both positive runs and unguarded-read negative controls). -/
noncomputable def cleanStatePT : DistState where
  numRanks := 2
  cell p :=
    if p == sentinelAddr then .of .nat 42
    else if p.region == "symm_reduced_topk" then .of .fp16 (some 0)
    else .of .nat 0
  context _ := { regs := fun _ _ _ => none, undef := fun _ _ => 0, numPids := fun _ => 1 }

private theorem cleanStatePT_cleared : ClearedPTFlags cleanStatePT := by
  refine ⟨fun r => ?_, fun r => ?_, fun r seg => ?_, fun r seg => ?_⟩
  · simp [cleanStatePT, cntAddr, sentinelAddr]
  · simp [cleanStatePT, flagAddr, sentinelAddr]
  · simp [cleanStatePT, rsCntAddr, sentinelAddr]
  · simp [cleanStatePT, symmSigAddr, sentinelAddr]

private theorem cleanStatePT_symmBuf {T : Nat} (r seg pid : Fin 2) (t : Fin T) :
    cleanStatePT.cell (symmBufAddr T r seg pid t) = .of .fp16 (some 0) := by
  simp [cleanStatePT, symmBufAddr, sentinelAddr]

private theorem sentinel_not_ringPT (T : Nat) : ¬ IsRingPTCell T sentinelAddr := by
  rintro (⟨_, _, _, _, _, h⟩ | ⟨_, h⟩ | ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, _, _, h⟩ | ⟨_, _, _, h⟩) <;>
    (have := congrArg Addr.region h
     simp [sentinelAddr, gemmAddr, cntAddr, flagAddr, rsCntAddr, symmSigAddr, symmBufAddr, outAddr] at this)

/-- Exact small-integer GEMM inputs varying across all 5 coordinates `(q, seg, slot, pid, t)`:
every input (`≤ 20`), partial sum (`≤ 39`), and final reduced output (`≤ 76`) for `T ≤ 4` is an
exact integer representable in both FP16 and BF16. -/
def ptVals (T : Nat) (q seg slot pid : Fin 2) (t : Fin T) : ℝ :=
  ((q.val + 1) + 2 * seg.val + slot.val + 3 * pid.val + 4 * t.val : Nat)

private theorem ptRef_eval_concrete (T : Nat) (r pid : Fin 2) (t : Fin T) :
    Reference.output (ptRingOrder T) (ptRefRows T (ptVals T)) r (pid, t) =
      (ptVals T r r 0 pid t + ptVals T r r 1 pid t) +
      (ptVals T (peer r) r 0 pid t + ptVals T (peer r) r 1 pid t) := by
  simp [Reference.output, reduceScatter, ReduceOrder.eval, ptRingOrder, ptRefRows, Fin.sum_univ_two]

/-! ## Concrete Multi-Thread Instance 1: `T = 2` Threads per Ring CTA -/

theorem d4_pt_t2_sound (persist : Bool) :
    SoundLaunch (ringPTLaunch 2 persist .ownRank putCellWrites (ptVals 2)) :=
  ringPerThread_sound 2 persist .ownRank putCellWrites (ptVals 2)

theorem d4_pt_t2_no_fault (persist : Bool) :
    ∀ sched final,
      Run (ringPTLaunch 2 persist .ownRank putCellWrites (ptVals 2))
        ((ringPTLaunch 2 persist .ownRank putCellWrites (ptVals 2)).initial cleanStatePT) sched final →
      ¬ Fault (ringPTLaunch 2 persist .ownRank putCellWrites (ptVals 2)) final :=
  ringPerThread_no_fault (T := 2) (hT := by decide) cleanStatePT_cleared

theorem d4_pt_t2_can_complete (persist : Bool) :
    CanCompleteFromEveryPrefix (ringPTLaunch 2 persist .ownRank putCellWrites (ptVals 2)) cleanStatePT :=
  ringPerThread_can_complete (T := 2) (hT := by decide) cleanStatePT_cleared

/-- Full `ImplementsAll` + `Completes` + `DRF` at `T = 2` (`reach = .ownRank`, `persist = false/true`),
reading back exact nonzero reduced outputs across ranks, CTAs, and threads:
`outAddr 2 0 0 0 = 8`, `outAddr 2 0 0 1 = 24`, `outAddr 2 1 1 1 = 44`, `cntAddr = 0`, sentinel `42`. -/
theorem d4_pt_t2_implements_all (persist : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (ringPTLaunch 2 persist .ownRank putCellWrites (ptVals 2)) cleanStatePT
      (fun f =>
        f.mem.cell (outAddr 2 0 0 ⟨0, by decide⟩) = .of .fp16 (some 8) ∧
        f.mem.cell (outAddr 2 0 0 ⟨1, by decide⟩) = .of .fp16 (some 24) ∧
        f.mem.cell (outAddr 2 1 1 ⟨1, by decide⟩) = .of .fp16 (some 44) ∧
        f.mem.cell (cntAddr 0) = .of .nat 0 ∧
        f.mem.cell (cntAddr 1) = .of .nat 0 ∧
        f.mem.cell sentinelAddr = .of .nat 42 ∧
        RingPTPost 2 (ptVals 2) cleanStatePT f) ∧
    Completes (ringPTLaunch 2 persist .ownRank putCellWrites (ptVals 2)) cleanStatePT := by
  obtain ⟨hsafe, hpost⟩ :=
    ringPerThread_implements_all (T := 2) (hT := by decide) (persist := persist)
      (reach := .ownRank) (w := putCellWrites) (vals := ptVals 2) cleanStatePT_cleared fsrc wsrc
  refine ⟨⟨hsafe, fun sched f hrun hcomp => ?_⟩,
    ringPerThread_completes (T := 2) (hT := by decide) (persist := persist)
      (reach := .ownRank) (w := putCellWrites) (vals := ptVals 2) cleanStatePT_cleared fsrc wsrc⟩
  have hp := hpost sched f hrun hcomp
  refine ⟨?_, ?_, ?_, hp.2.1 0, hp.2.1 1, ?_, hp⟩
  · rw [(hp.1 0 0 ⟨0, by decide⟩).1, ptRef_eval_concrete]; norm_num [ptVals, peer]
  · rw [(hp.1 0 0 ⟨1, by decide⟩).1, ptRef_eval_concrete]; norm_num [ptVals, peer]
  · rw [(hp.1 1 1 ⟨1, by decide⟩).1, ptRef_eval_concrete]; norm_num [ptVals, peer]
  · rw [hp.2.2 sentinelAddr (sentinel_not_ringPT 2)]; simp [cleanStatePT]

/-! ## Concrete Multi-Thread Instance 2: `T = 4` Threads per Ring CTA -/

theorem d4_pt_t4_sound (persist : Bool) :
    SoundLaunch (ringPTLaunch 4 persist .ownRank putCellWrites (ptVals 4)) :=
  ringPerThread_sound 4 persist .ownRank putCellWrites (ptVals 4)

theorem d4_pt_t4_no_fault (persist : Bool) :
    ∀ sched final,
      Run (ringPTLaunch 4 persist .ownRank putCellWrites (ptVals 4))
        ((ringPTLaunch 4 persist .ownRank putCellWrites (ptVals 4)).initial cleanStatePT) sched final →
      ¬ Fault (ringPTLaunch 4 persist .ownRank putCellWrites (ptVals 4)) final :=
  ringPerThread_no_fault (T := 4) (hT := by decide) cleanStatePT_cleared

theorem d4_pt_t4_can_complete (persist : Bool) :
    CanCompleteFromEveryPrefix (ringPTLaunch 4 persist .ownRank putCellWrites (ptVals 4)) cleanStatePT :=
  ringPerThread_can_complete (T := 4) (hT := by decide) cleanStatePT_cleared

/-- Full `ImplementsAll` + `Completes` + `DRF` at `T = 4` (`reach = .ownRank`, `persist = false/true`),
reading back exact nonzero reduced outputs across ranks, CTAs, and all 4 threads:
`outAddr 4 0 0 0 = 8`, `outAddr 4 0 0 3 = 56`, `outAddr 4 1 1 3 = 76`, `cntAddr = 0`, sentinel `42`. -/
theorem d4_pt_t4_implements_all (persist : Bool)
    (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    ImplementsAll (ringPTLaunch 4 persist .ownRank putCellWrites (ptVals 4)) cleanStatePT
      (fun f =>
        f.mem.cell (outAddr 4 0 0 ⟨0, by decide⟩) = .of .fp16 (some 8) ∧
        f.mem.cell (outAddr 4 0 0 ⟨3, by decide⟩) = .of .fp16 (some 56) ∧
        f.mem.cell (outAddr 4 1 1 ⟨3, by decide⟩) = .of .fp16 (some 76) ∧
        f.mem.cell (cntAddr 0) = .of .nat 0 ∧
        f.mem.cell (cntAddr 1) = .of .nat 0 ∧
        f.mem.cell sentinelAddr = .of .nat 42 ∧
        RingPTPost 4 (ptVals 4) cleanStatePT f) ∧
    Completes (ringPTLaunch 4 persist .ownRank putCellWrites (ptVals 4)) cleanStatePT := by
  obtain ⟨hsafe, hpost⟩ :=
    ringPerThread_implements_all (T := 4) (hT := by decide) (persist := persist)
      (reach := .ownRank) (w := putCellWrites) (vals := ptVals 4) cleanStatePT_cleared fsrc wsrc
  refine ⟨⟨hsafe, fun sched f hrun hcomp => ?_⟩,
    ringPerThread_completes (T := 4) (hT := by decide) (persist := persist)
      (reach := .ownRank) (w := putCellWrites) (vals := ptVals 4) cleanStatePT_cleared fsrc wsrc⟩
  have hp := hpost sched f hrun hcomp
  refine ⟨?_, ?_, ?_, hp.2.1 0, hp.2.1 1, ?_, hp⟩
  · rw [(hp.1 0 0 ⟨0, by decide⟩).1, ptRef_eval_concrete]; norm_num [ptVals, peer]
  · rw [(hp.1 0 0 ⟨3, by decide⟩).1, ptRef_eval_concrete]; norm_num [ptVals, peer]
  · rw [(hp.1 1 1 ⟨3, by decide⟩).1, ptRef_eval_concrete]; norm_num [ptVals, peer]
  · rw [hp.2.2 sentinelAddr (sentinel_not_ringPT 4)]; simp [cleanStatePT]

/-! ## Concrete Multi-Thread Negative Controls (All Zero Trust Assumptions) -/

/-- Control 1 (`T = 2`): dropping `__syncthreads()` #3 (pinned 688 / `moe_reduce_rs_fixed.py:691`) causes a cross-rank race
exposed by a missing intra-CTA `__syncthreads()` on sibling thread `t = 1` (invisible to the A13 whole-CTA reading). -/
theorem d4_pt_t2_neg_no_wait_barrier (persist : Bool) :
    ¬ DRF (negLaunch .noWaitBar 2 persist .ownRank putCellWrites (ptVals 2)) cleanStatePT :=
  ringPerThread_noBarrier_not_drf (T := 2) (hT := by decide) cleanStatePT_cleared
    (cleanStatePT_symmBuf 1 1 0 ⟨1, by decide⟩)

/-- Control 1 (`T = 4`): dropping `__syncthreads()` #3 (pinned 688 / `moe_reduce_rs_fixed.py:691`) breaks `DRF` at `T = 4`. -/
theorem d4_pt_t4_neg_no_wait_barrier (persist : Bool) :
    ¬ DRF (negLaunch .noWaitBar 4 persist .ownRank putCellWrites (ptVals 4)) cleanStatePT :=
  ringPerThread_noBarrier_not_drf (T := 4) (hT := by decide) cleanStatePT_cleared
    (cleanStatePT_symmBuf 1 1 0 ⟨1, by decide⟩)

/-- Control 2 (`T = 2`): dropping `__syncthreads()` #1 (pinned 721 / `moe_reduce_rs_fixed.py:724`; arrival replaced by a `.shmem .release` fence emission, which only adds ordering) causes a cross-rank race
exposed by a missing intra-CTA `__syncthreads()` on lagging sibling thread `t = 1` (invisible to the A13 whole-CTA reading; recovers dropped negative 2b). -/
theorem d4_pt_t2_neg_no_pub_barrier (persist : Bool) :
    ¬ DRF (negLaunch .noPubBar 2 persist .ownRank putCellWrites (ptVals 2)) cleanStatePT :=
  ringPerThread_noPubBarrier_not_drf (T := 2) (hT := by decide) cleanStatePT_cleared
    (cleanStatePT_symmBuf 1 1 0 ⟨1, by decide⟩)

/-- Control 2 (`T = 4`): dropping `__syncthreads()` #1 (pinned 721 / `moe_reduce_rs_fixed.py:724`) breaks `DRF` at `T = 4`. -/
theorem d4_pt_t4_neg_no_pub_barrier (persist : Bool) :
    ¬ DRF (negLaunch .noPubBar 4 persist .ownRank putCellWrites (ptVals 4)) cleanStatePT :=
  ringPerThread_noPubBarrier_not_drf (T := 4) (hT := by decide) cleanStatePT_cleared
    (cleanStatePT_symmBuf 1 1 0 ⟨1, by decide⟩)

/-- Control 3 (`T = 2`): dropping `signal_wait_until` (pinned 686 / `moe_reduce_rs_fixed.py:689`) causes a cross-rank data race. -/
theorem d4_pt_t2_neg_dropped_signal (persist : Bool) :
    ¬ DRF (negLaunch .droppedSig 2 persist .ownRank putCellWrites (ptVals 2)) cleanStatePT :=
  ringPerThread_droppedSignal_not_drf (T := 2) (hT := by decide) cleanStatePT_cleared
    (cleanStatePT_symmBuf 1 1 0 ⟨0, by decide⟩)

/-- Control 4 (`T = 2`): unrepaired release-only `rs_counter` RMW (pinned 723 / `moe_reduce_rs.py:726`) breaks `DRF`. -/
theorem d4_pt_t2_neg_unrepaired_counter (persist : Bool) :
    ¬ DRF (negLaunch .weakRsCnt 2 persist .ownRank putCellWrites (ptVals 2)) cleanStatePT :=
  ringPerThread_unrepairedCounter_not_drf (T := 2) (hT := by decide) cleanStatePT_cleared

/-- Control 5 (`T = 2`): wrong `signal_wait_until` threshold `EQ 2` deadlocks thread 0 and starves CTA. -/
theorem d4_pt_t2_neg_stuck_wait (persist : Bool) :
    ¬ CanCompleteFromEveryPrefix (negLaunch .stuckWait 2 persist .ownRank putCellWrites (ptVals 2)) cleanStatePT :=
  ringPerThread_stuckWait_not_can_complete (T := 2) (hT := by decide) cleanStatePT_cleared

end

/-! ## Axiom Audits & Trust Assumption Guards -/

#axiomsClean d4_pt_t2_sound
#axiomsClean d4_pt_t2_no_fault
#axiomsClean d4_pt_t2_can_complete
#axiomsClean d4_pt_t2_implements_all
#axiomsClean d4_pt_t4_sound
#axiomsClean d4_pt_t4_no_fault
#axiomsClean d4_pt_t4_can_complete
#axiomsClean d4_pt_t4_implements_all
#axiomsClean d4_pt_t2_neg_no_wait_barrier
#axiomsClean d4_pt_t4_neg_no_wait_barrier
#axiomsClean d4_pt_t2_neg_no_pub_barrier
#axiomsClean d4_pt_t4_neg_no_pub_barrier
#axiomsClean d4_pt_t2_neg_dropped_signal
#axiomsClean d4_pt_t2_neg_unrepaired_counter
#axiomsClean d4_pt_t2_neg_stuck_wait

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_sound

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingPerThread.ctaRoundEdge_hb:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingPerThread.ctaRoundEdge_hb

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_no_fault

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_can_complete

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_hb:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_hb

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_drf:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_drf

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_implements_all:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_implements_all

/--
info: Trust assumptions used by VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_completes:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Bench.MoeReduceRS.RingPerThread.ringPerThread_completes

/--
info: Trust assumptions used by d4_pt_t2_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t2_sound

/--
info: Trust assumptions used by d4_pt_t2_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t2_no_fault

/--
info: Trust assumptions used by d4_pt_t2_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t2_can_complete

/--
info: Trust assumptions used by d4_pt_t2_implements_all:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t2_implements_all

/--
info: Trust assumptions used by d4_pt_t4_sound:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t4_sound

/--
info: Trust assumptions used by d4_pt_t4_no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t4_no_fault

/--
info: Trust assumptions used by d4_pt_t4_can_complete:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t4_can_complete

/--
info: Trust assumptions used by d4_pt_t4_implements_all:
  d4_ring_signal_fence_cumulative (semantic source)
  d4_ring_signal_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t4_implements_all

/--
info: Trust assumptions used by d4_pt_t2_neg_no_wait_barrier:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t2_neg_no_wait_barrier

/--
info: Trust assumptions used by d4_pt_t4_neg_no_wait_barrier:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t4_neg_no_wait_barrier

/--
info: Trust assumptions used by d4_pt_t2_neg_no_pub_barrier:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t2_neg_no_pub_barrier

/--
info: Trust assumptions used by d4_pt_t4_neg_no_pub_barrier:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t4_neg_no_pub_barrier

/--
info: Trust assumptions used by d4_pt_t2_neg_dropped_signal:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t2_neg_dropped_signal

/--
info: Trust assumptions used by d4_pt_t2_neg_unrepaired_counter:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t2_neg_unrepaired_counter

/--
info: Trust assumptions used by d4_pt_t2_neg_stuck_wait:
  none
-/
#guard_msgs in
#print_trust_assumptions d4_pt_t2_neg_stuck_wait

end VeriTile.Tests.D4RingPerThread
