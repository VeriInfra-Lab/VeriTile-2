import tests.lean.dist.Tutorial04HostReturnGrid
import tests.lean.dist.Tutorial08RingHandoff
import tests.lean.dist.D1HostBounds
import bench.dist.moe.all_to_all_single_2d.Contract
import tests.lean.dist.D2Symbolic
import tests.lean.dist.D3LoweredSim
import tests.lean.dist.D4OtherGeometries
import tests.lean.dist.D5MultiRank
import bench.dist.tutorials.T08.K19Repair
import bench.dist.tutorials.T08.Proofs.ProducerMath
import bench.dist.tutorials.T04.Proofs.RoutedLaunch

/-! # DL-76 (#2449). Unsigned arithmetic side conditions for the source sites
outside the seven event results. Each section pairs the bounds with an existing
client. These are checks of the operands in the indicated source slices, not
a lowering theorem for the omitted code. Integer differences such as a signed
scan delta are not natural-number subtractions. No inference from completion
to the absence of a source refusal is used. -/

namespace VeriTile.Tests.RefusalBounds
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.FetchAddObservation (putCellWrites)

namespace K6
open VeriTile.Bench.T04.RoutedLaunch

/-- Both quoted copies use a unit step and divide by BM, even on empty routes.
The other divisors are the world size and the kernel's fixed group size 128.
The arithmetic below supplements the existing put-site extraction. -/
theorem copyBounds (c : Bool) (W e M H BM BN bank : Nat) (s p : Fin W) (f g : Nat → Nat)
    (mono : f (p.val * e) ≤ f ((p.val + 1) * e)) (tile : 0 < BM) :
    0 < W ∧ 0 < (128 : Nat) ∧ 0 < BM ∧
    (∀ rows : Nat, 1 ≤ rows + BM) ∧
    issuedPut c Bool.false W e M H BM BN bank s p f g =
      some (dataTransfer c W M H bank (f (p.val*e)) (f ((p.val+1)*e)-f (p.val*e)) (g p.val) s p) :=
  ⟨Nat.zero_lt_of_lt p.isLt, by decide, tile, fun _ => by omega,
    source_data c W e M H BM BN bank s p f g mono⟩

-- Three-rank grid, PE 2 → 1, three rows at width 128. BM=16 from autotune.
open private counts dispP combP from tests.lean.dist.Tutorial04HostReturnGrid
open VeriTile.Bench.T04.HostLayout
example :
    let f := before (counts 2)
    let back := fun k => if k ≤ 1 then 0 else rows 1 counts 1 2
    let offsets := fun k => before (counts k) 2
    0 < (16 : Nat) ∧
    issuedPut Bool.false Bool.false 3 1 4 128 16 128 1 2 1 f (fun _ => 0) =
      some ((dispP Bool.true).dataTx (2, 1)) ∧
    issuedPut Bool.true Bool.false 3 1 4 128 16 128 1 2 1 back offsets =
      some ((combP Bool.true).dataTx (2, 1)) := by
  have h := copyBounds Bool.false 3 1 4 128 16 128 1 2 1 (before (counts 2)) (fun _ => 0)
    (by decide) (by decide)
  have k := copyBounds Bool.true 3 1 4 128 16 128 1 2 1
    (fun i => if i ≤ 1 then 0 else rows 1 counts 1 2) (fun i => before (counts i) 2)
    (by decide) (by decide)
  exact ⟨h.2.2.1, h.2.2.2.2, k.2.2.2.2⟩
end K6

namespace K19
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff VeriTile.Tests.T08RingHandoff
open VeriTile.Dist.Frontend.TritonDist

-- The signed launch supplies its GEMM values. The omitted unsplit producer
-- here has M/N/K = 4/2/2, unit tiles, group 8 and four persistent programs.
-- Each visits two tiles. The initial cursor (start_pid - NUM_SMS) is signed.
def producerBounds (localSize : Nat) : Prop :=
  0 < localSize ∧ 0 < 4 / localSize ∧
  ∀ (rank pid : Fin 4) (turn : Fin 2),
    let tile := pid.val + 4 * turn.val
    let group := 8 * 2
    let first := tile / group * 8
    let size := min (4 - first) 8
    let m := first + tile % size
    let perRank := 4 / 4
    let r := m / perRank
    let node := (r / localSize + rank.val / localSize + 1) % (4 / localSize)
    let peer := node * localSize + (r % localSize + rank.val + 1) % localSize
    let off := peer * perRank + (m - r * perRank)
    let counter := off / perRank
    let start := perRank * counter
    let last := perRank * (counter + 1) - 1
    tile < 8 ∧ 0 < group ∧ first < 4 ∧ 0 < size ∧ 0 < perRank ∧
      r * perRank ≤ m ∧ off < 4 ∧ 1 ≤ off + 1 ∧ 1 ≤ perRank * (counter + 1) ∧
      start ≤ last ∧ 1 ≤ (last - start + 1) * 2

/-- K19Repair.lean:22–145 at the four-rank single-node binding. The remaining
divisors are literals 1, 2 and 4, and both range steps are the default 1. -/
theorem singleNode (localSize : Nat) (oneNode : localSize = 4) : producerBounds localSize := by
  subst localSize
  unfold producerBounds
  decide

example : producerBounds 4 ∧ ClearedRingFlags cleanInit ∧ RingK21Env cleanInit ∧
    ∃ sched f, Run (launch putCellWrites concreteVals)
      ((launch putCellWrites concreteVals).initial cleanInit) sched f ∧ Complete f := by
  obtain ⟨sched, f, run, done_, _⟩ := concrete_ring_gemm_reduce_scatter
  exact ⟨singleNode 4 rfl, cleanInit_cleared, cleanInit_k21Env, sched, f, run, done_⟩

-- Anchor the unit-tile specialization to the repaired loop's two loads and dot.
example :
    let source := K19Repair.producer "a" "b" "c" "ready" "counter" 4 2 2 1 1 1 8 4 (by decide) Bool.false
    (match source.nodes[4]? with
    | some (Node.loop _ _ body) => match body[0]? with
      | some (Node.code ss) => (ss.drop 3).take 3
      | _ => []
    | _ => []) = ProducerMath.sourceMath 4 2 2 1 1 1 := by rfl

-- The negative initial cursor does not use the natural subtraction rule.
private def signedCursor (b : Body) : Bool :=
  b.nodes.any fun
    | .code ss => ss.any fun
      | .assign .int [] "tile_id" _ => Bool.true
      | _ => Bool.false
    | _ => Bool.false

example : signedCursor (K19Repair.producer "a" "b" "c" "ready" "counter"
    4 2 2 1 1 1 8 4 (by decide) Bool.false) = Bool.true := by rfl
end K19

namespace D1
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout Receive Receive.Distributed Combined.Mixed

/-- Single-call grid num_sm = W. The sender steps by W and the receiver
steps by 1. The guarded pid/target decrements are inside positive branches.
HostBounds also supplies the width bound before the hostCols predecessor. -/
theorem hostArithmetic {p : Params} (h : HostBounds p) :
    0 < p.W ∧ 1 ≤ p.H ∧ 0 < hostCols p.H ∧ 0 < hostRows p.H ∧
    (∀ d s, Shape p d s (hostRows p.H) (hostCols p.H) ∧ Operands p s d) ∧
    ∀ i : Fin p.W, 0 < i.val → i.val - 1 + 1 = i.val := by
  have rows : 1 ≤ hostRows p.H := le_max_right _ _
  exact ⟨h.ranks, h.width, lt_of_lt_of_le h.width h.wide, rows,
    fun d s => ⟨shapes rows h.width h.wide h.small h.cap h.limit d s, h.operands s d⟩,
    fun _ hi => Nat.sub_add_cancel hi⟩

open private four valid seed from tests.lean.dist.D1HostBounds
example : 0 < four.W ∧ hostRows four.H = 1024 ∧
    ∀ d s, Shape four d s (hostRows four.H) (hostCols four.H) ∧ Operands four s d :=
  ⟨(hostArithmetic valid).1, by decide, (hostArithmetic valid).2.2.2.2.1⟩

example (order : ∀ r : Fin four.W, Assumption.same_rank_current_stream_order
    (HostBarrier.midStreamUse r.val)) :
    0 < hostRows four.H ∧ Completes (SingleCallLaunch four putCellWrites) seed := by
  have fresh : SingleCallFreshMidMarkers four.W seed := by
    intro r
    change Fin 4 at r
    fin_cases r <;> rfl
  have h := single_call_correct four valid.cap valid.width putCellWrites seed fresh order
  exact ⟨(hostArithmetic valid).2.2.2.1, h.2.2.2.2.2.2.1⟩
end D1

namespace D2
open VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel
open VeriTile.Tests.D2Symbolic

/-- Flat V1. D2:180–189, 279–294, 700. Two CTAs, positive thread stride,
both route orders, and a real last split. The flat scan's other divisors
are warp size 32 and the positive warp count. The valid_len and
warp_task_id predecessors are guarded by > 0 in the quotation. The
i * warps predecessor additionally requires the product bound below. -/
theorem routeBounds {W T warps : Nat} (p : Params W) (threads : W ≤ T)
    (warpCount : 0 < warps)
    (live : 0 < W ∧ 0 < p.E) :
    0 < T ∧ 0 < p.route.M ∧ 1 ≤ p.nsplits ∧
    (∀ k, k < p.nsplits → p.route.taskPeer k < W ∧ p.route.taskExpert k < p.E) ∧
    (∀ i : Nat, 0 < i → 1 ≤ i * warps) ∧
    (∀ i : Nat, i < ((p.nsplits + 31) / 32 + warps - 1) / warps →
      i * warps < (p.nsplits + 31) / 32) ∧
    (∀ r k, r < W → k < p.nsplits → p.route.exPeer r k < W ∧ p.route.exExpert k < p.E) := by
  obtain ⟨hw, he⟩ := live
  refine ⟨lt_of_lt_of_le hw threads, ?_, Nat.mul_pos hw he,
    fun k hk => ⟨(p.route.task_decode hk).1, (p.route.task_decode hk).2.1⟩,
    fun i hi => Nat.mul_pos hi warpCount, ?_, fun _ _ hr hk => p.route.ex_bounds hr hk⟩
  · change 0 < (if p.rankInRow then W else p.E)
    split <;> assumption
  · intro i active
    have le := (Nat.le_div_iff_mul_le warpCount).mp active
    rw [Nat.succ_mul] at le
    omega

example : 0 < four.route.M ∧ 0 < five.route.M ∧ 1 ≤ four.nsplits ∧
    ∃ f, Witness 1024 (by decide) four f :=
  ⟨(routeBounds (T := 1024) (warps := 32) four (by decide) (by decide) (by decide)).2.1,
   (routeBounds (T := 1024) (warps := 32) five (by decide) (by decide) (by decide)).2.1,
   (routeBounds (T := 1024) (warps := 32) four (by decide) (by decide) (by decide)).2.2.1, completed 1024 (by decide) four⟩
end D2

namespace D3
open VeriTile.Bench.MoeAllToAllInterNode.RepairedSourceLaunch
open VeriTile.Bench.MoeAllToAllInterNode.RepairedLoweredSim
open VeriTile.Bench.MoeAllToAllInterNode.SourceExactLaunch
open VeriTile.Tests.Dist.D3WholeLaunch VeriTile.Tests.Dist.D3LoweredSim

/-- fixed.py:51–56, 111–122, 152, 196–221, 255–284, 290–326.
Both offset routes use the same arithmetic. The caller route fixes the same
geometry literally. Its data premise about offsets does not supply a stride.
The stage count comes from the 8-element host buffer, outside the protocol. -/
theorem relayBounds {nodes localW world experts splits grid warps H cap sm sb dm ma : Nat}
    {coop rir hio prof : Bool}
    (host : D3HostLaunch nodes localW world experts splits grid warps H cap sm sb dm ma
      coop rir hio prof) (stages : Nat) (stageBuffer : stages = 8 / 2) :
    0 < grid ∧ 0 < grid - 1 ∧ 0 < warps ∧ 0 < localW ∧ 0 < nodes ∧
    0 < experts ∧ 1 ≤ splits ∧ 0 < stages ∧ (∀ stage : Nat, 1 ≤ stage + stages) ∧
    (∀ pid : Fin grid, pid.val ≠ 0 → 1 ≤ pid.val) ∧
    0 < (experts + 32 - 1) / 32 ∧
    (∀ d ∈ ([1, 8, 16, 32] : List Nat), 0 < d) := by
  have hg := host.numPid_gridStep_bounds.1
  have he := host.posExperts
  subst stages
  exact ⟨by omega, by omega, host.numWarps_pos_le32.1, host.posLocalWorld, host.nnodes_ge_one,
    he, host.nsplits_bounds.1, by decide, fun _ => by omega,
    fun _ => Nat.pos_of_ne_zero, Nat.div_pos (by omega) (by decide), by decide⟩

/-- Rows 319–322 fix two nodes, two local ranks, one expert, two CTAs and
32 warps. The caller supplies the input offsets, so the second input scan
is skipped. Both remaining scans have MAJOR_ALIGN = 1. The tile residual
and exclusive prefix differences use signed operands, including idle warps.
The default host grid is outside this binding. -/
def callerOperands (grid width : Nat) : Prop :=
  let localRanks := 2
  let experts := 1
  let world := 2 * localRanks
  let warps := 32
  let stages := 8 / 2 -- fixed.py:427, 494
  0 < width ∧
  -- Default range step, byte divisor, transpose blocks, warp, peer and stage divisors.
  (∀ d ∈ [1, 8, 16, 32, warps, localRanks, world / localRanks, experts,
      grid, grid - 1, stages, (experts + 32 - 1) / 32], 0 < d) ∧
  1 ≤ world * experts ∧ 1 ≤ grid ∧
  (∀ pid : Fin grid, pid.val ≠ 0 → 1 ≤ pid.val) ∧
  (∀ stage : Nat, 1 ≤ stage + stages) ∧
  -- Flat scans at fixed.py:166 and 269. Active iterations cannot subtract
  -- more than total_tiles. All three predecessors are inside positive guards.
  (∀ count ∈ [localRanks * experts, experts * world],
    let tiles := (count + 32 - 1) / 32
    0 < tiles ∧ ∀ i : Nat, i < (tiles + warps - 1) / warps →
      i * warps < tiles ∧ (0 < i → 1 ≤ i * warps)) ∧
  (∀ n : Nat, 0 < n → n - 1 + 1 = n)

theorem callerBounds {p : VeriTile.Bench.MoeAllToAllInterNode.ForwardingModel.Params}
    {sm sb dm : Nat} (host : D3HostLaunch2x2Caller p sm sb dm) :
    callerOperands 2 p.H := by
  refine ⟨host.posTokenLen, by decide, by decide, by decide, fun _ => Nat.pos_of_ne_zero,
    fun _ => by omega, ?_, fun _ hn => Nat.sub_add_cancel hn⟩
  intro count hc
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
  rcases hc with rfl | rfl <;> exact ⟨by decide, fun i hi => by omega⟩

-- The canonical model requires an explicit grid of two. The default
-- min(1,4/32) would be zero. No claim of a successful default host call.
example (a23 : Assumption.d3_signal_wait_acquire) :
    callerOperands 2 sampleParams.H ∧ 0 < (2 - 1 : Nat) ∧
    Completes (sourceExactSingleLaunch .global sampleParams putCellWrites) dirtySampleInit ∧
    Completes (sourceExactCallerLaunch 1 .global sampleParams putCellWrites) callerSampleInit :=
  ⟨callerBounds sampleCallerHostLaunch, (relayBounds sampleHostLaunch.host 4 rfl).2.1,
    d3Lowered_R3_completes_onModel .global _ _ sampleHostLaunch dirtySampleInit_valid a23,
    d3LoweredCaller_R3_completes_onCaller .global _ _ sampleCallerHostLaunch
      callerSampleInit_valid callerSampleInit_prefix a23⟩
end D3

namespace Moe
open VeriTile.Bench.MoeReduceRS.OtherGeom
open VeriTile.Bench.MoeReduceRS.OtherGeomA2A
open VeriTile.Bench.MoeReduceRS.OtherGeomRing
open VeriTile.Bench.MoeReduceAR.MultiRank

/-- Parameters the abstract launches do not supply. Rows are the positive
padded producer M, independent of the consumer tile. Both wrappers reserve
32 SMs. A zero-sized grid is not a valid persistent range stride. -/
structure Producer where
  sms : Nat
  rows : Nat
  bm : Nat
  bn : Nat
  bk : Nat
  groupN : Nat

def Producer.live (p : Producer) : Prop :=
  32 < p.sms ∧ 0 < p.rows ∧ 0 < p.bm ∧ 0 < p.bn ∧ 0 < p.bk ∧ 0 < p.groupN

/-- Operand checks for RS:132–135, 200–247, 284–328, 495 and
AR:55–58, 355–402, 438–483, 509. Only active tiles reach the swizzle.
The tail group has at least one column even when it is short. -/
def producerBounds (p : Producer) (N : Nat) : Prop :=
  let m := D4Geom.cdiv p.rows p.bm
  let n := D4Geom.cdiv N p.bn
  let span := p.groupN * m
  0 < p.sms - 32 ∧ 0 < N ∧ 0 < p.bm ∧ 0 < p.bn ∧ 0 < p.bk ∧
  0 < p.groupN ∧ 0 < span ∧
  (∀ K k, k < D4Geom.cdiv K p.bk → k * p.bk < K) ∧
  ∀ pid : Nat, pid < m * n →
    let q := pid / span
    q * span ≤ pid ∧ q * p.groupN < n ∧
    1 ≤ m * min p.groupN (n - q * p.groupN)

private theorem producer {p : Producer} {N : Nat} (h : p.live) (hn : 0 < N) :
    producerBounds p N := by
  obtain ⟨sms, rows, bm, bn, bk, gr⟩ := h
  let m := D4Geom.cdiv p.rows p.bm
  let n := D4Geom.cdiv N p.bn
  have hm : 0 < m := Nat.div_pos (by omega) bm
  refine ⟨Nat.sub_pos_of_lt sms, hn, bm, bn, bk, gr, Nat.mul_pos gr hm, ?_, ?_⟩
  · intro K k hk
    have le := (Nat.le_div_iff_mul_le bk).mp (show k + 1 ≤ (K + p.bk - 1) / p.bk from hk)
    rw [Nat.succ_mul] at le
    omega
  intro pid active
  let q := pid / (p.groupN * m)
  have used : q * (p.groupN * m) ≤ pid := Nat.div_mul_le_self _ _
  have live : q * p.groupN < n := by
    apply Nat.lt_of_mul_lt_mul_right (a := m)
    rw [Nat.mul_assoc, Nat.mul_comm n m]
    exact lt_of_le_of_lt used active
  exact ⟨used, live, Nat.mul_pos hm (lt_min gr (Nat.sub_pos_of_lt live))⟩

/-- D4 RS:578–602 and 658–681. The ring segment expression is signed.
For the natural segment index in the model the rank offset precedes subtraction. -/
theorem scatter (G : D4Geom) (p : Producer) (h : p.live) :
    producerBounds p G.totalN ∧ 0 < G.numRingCtas ∧ 0 < G.numA2ACtas ∧
    0 < G.nChunks ∧ 0 < G.numRanks ∧ 0 < G.blockM ∧ 0 < G.blockN ∧
    0 < G.nBlocksN ∧ 0 < G.blocksPerChunkPerRank ∧ 0 < G.topk ∧ 0 < G.totalN / G.nChunks ∧
    ∀ r i : Fin G.numRanks, i.val + 1 ≤ r.val + G.numRanks :=
  ⟨producer h (Nat.mul_pos G.nChunks_pos G.nPerChunk_pos), G.numRingCtas_pos,
    G.numA2ACtas_pos, G.nChunks_pos, G.numRanks_pos, G.blockM_pos, G.blockN_pos,
    G.nBlocksN_pos, G.blocksPerChunkPerRank_pos, G.topk_pos,
    by rw [D4Geom.totalN, Nat.mul_div_cancel_left _ G.nChunks_pos]; exact G.nPerChunk_pos,
    fun r i => by omega⟩

/-- D5 AR:587–631. P counts both modeled consumer CTAs and columns per
chunk. The wrapper's grid of 32 is a separate binding. Both are positive. -/
theorem reduce (g : Geo) (p : Producer) (h : p.live) (bm bn : Nat)
    (tiles : 0 < bm ∧ 0 < bn) :
    producerBounds p g.N ∧ 0 < g.P ∧ 0 < (32 : Nat) ∧ 0 < g.C ∧ 0 < g.R ∧ 0 < g.K ∧
    0 < bm ∧ 0 < bn ∧ 0 < D4Geom.cdiv (g.N / g.C) bn := by
  refine ⟨producer h g.N_pos, g.hP, by decide, g.hC, by have := g.hR; omega, g.hK,
    tiles.1, tiles.2, ?_⟩
  rw [Geo.N, Nat.mul_div_cancel_left _ g.hC]
  have := g.hP
  exact Nat.div_pos (by omega) tiles.2

-- These are explicit tile choices for the omitted arithmetic, not the
-- default autotuner. Each example checks padded capacity, two producer
-- tiles per chunk and a completed run of the corresponding signed model.
private def rs : Producer := ⟨132, 32, 16, 2, 2, 1⟩
private def ar : Producer := ⟨132, 4, 2, 2, 2, 1⟩

example : producerBounds rs geom4x6.totalN ∧
    geom4x6.ntokens * geom4x6.topk ≤ rs.rows ∧
    D4Geom.cdiv rs.rows rs.bm * rs.groupN = geom4x6.numProdPerChunk ∧
    rs.bn * rs.groupN = geom4x6.nPerChunk ∧
    ∃ w : CellWrites, Completes (a2aLaunch geom4x6 Bool.true .ownRank w vals4x6) cleanState4 :=
  ⟨(scatter geom4x6 rs (by unfold Producer.live; decide)).1,
    by decide, by decide, by decide, _, (d4_geom4x6_a2a_implements_all Bool.true).2⟩

example (fsrc : Assumption.d4_ring_signal_fence_cumulative)
    (wsrc : Assumption.d4_ring_signal_wait_acquire) :
    0 < geom4x6.numRingCtas ∧
    ∃ w : CellWrites, Completes (ringLaunch geom4x6 Bool.true .ownRank w vals4x6) cleanState4 :=
  ⟨(scatter geom4x6 rs (by unfold Producer.live; decide)).2.1, _,
    (d4_geom4x6_ring_implements_all Bool.true fsrc wsrc).2⟩

open VeriTile.Tests.Dist.D5MultiRank
example : producerBounds ar geo4.N ∧ geo4.T * geo4.K ≤ ar.rows ∧
    D4Geom.cdiv ar.rows ar.bm * ar.groupN = geo4.K ∧
    ar.bn * ar.groupN = geo4.P ∧
    Completes (repMultiRankLaunch geo4 sampleInputs4 .ownRank directWrites) sampleInit4 :=
  ⟨(reduce geo4 ar (by unfold Producer.live; decide) 1 1 (by decide)).1,
    by decide, by decide, by decide, d5_multiRank_r4_ownRank.2.1⟩
end Moe

#axiomsClean K6.copyBounds
#axiomsClean K19.singleNode
#axiomsClean D1.hostArithmetic
#axiomsClean D2.routeBounds
#axiomsClean D3.relayBounds
#axiomsClean D3.callerBounds
#axiomsClean Moe.scatter
#axiomsClean Moe.reduce

end VeriTile.Tests.RefusalBounds
