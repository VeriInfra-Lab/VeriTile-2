import Lean
import VeriTile.Dist.CurrentStreamOrder
import VeriTile.Dist.StreamJoinOrder

/-! The B3(b) entry uses the actual distributed stream-use and event types,
so the registry imports the event model rather than encoding them as free
propositions. -/

namespace VeriTile.Dist

/-- Signed (#56). Owner: S5.3. The two classes of named trust assumptions. -/
inductive TrustAssumptionClass where
  | semanticSource
  | translationCorrectness
  deriving DecidableEq, Repr

/-- Signed (#56). Owner: S5.3. Metadata attached to a proposition used as an
explicit trust premise. The statement does not carry a proof. -/
structure TrustAssumption where
  name : Lean.Name
  statement : Prop
  sourceOrRationale : String
  affectedKernels : List String
  assumptionClass : TrustAssumptionClass

open Lean

/-! Guards of A17 and A18 (#1274, signed 2026-12-08), reported as trust
components of their owners. Opaque pending the use record and the
bookkeeping pair of their event interface, fixed with the first citing
theorem. `scripts/check_assumption_citers.py` allows only the owner-signed
declarations to mention them. -/
namespace T08PeerWrite

/-- A17 guard. -/
opaque resetOrdered : Prop

/-- A18 guard. -/
opaque readOrdered : Prop

end T08PeerWrite

namespace Assumption

/- Opaque propositions reserve the names until the source and trace
semantics can state each guarantee in the main target. Proofs that cite
an entry must supply it as a hypothesis. -/

/-- A1. Opaque pending the scoped primitive semantics for undocumented vocabulary. -/
opaque undocumented_scope_order_vocabulary : Prop

/-- A2. Opaque pending the call-to-event interpretation for release updates by notify. -/
opaque notify_atomic_release : Prop

/-- A3. Opaque pending the trace interpretation of empty-body spin loops. -/
opaque spin_wait_one_blocking_event : Prop

/-- A4. Opaque pending the two-argument TileScale group-barrier interpretation. -/
opaque sync_threads_group_barrier : Prop

/-- A5. Opaque pending happens-before for the documented TileScale barrier cases. -/
opaque tilescale_barrier_orders_memory : Prop

/-- A6. Opaque pending translation of the DeepEP v1 wait calls and their modes. -/
opaque deepep_v1_wait_scope_order : Prop

/-- A7. Opaque pending the interpretation of the selected DeepEP v1 volatile loads. -/
opaque deepep_v1_volatile_load_relaxed : Prop

/-- A8. Opaque pending the trace predicate selecting the accessing and resident devices. -/
opaque p2p_native_atomic_supported : Prop

/-- A9. Opaque pending the trace and happens-before interpretation of the grid barrier. -/
opaque grid_barrier_cooperative_sync : Prop

/-- A10. Opaque pending the call-to-event interpretation of the v1 port. -/
opaque deepep_v1_calls_read_by_main_rows : Prop

/-- S3.1 N5′, narrowed by #82 (S3). Opaque: the reading of the pinned sources
that its registry entry states remains trusted. -/
opaque documented_atomic_update_lowering : Prop

/-- A11. The `cta` scope of DeepEP v1's intranode TileScale port denotes one CUDA thread block. -/
opaque deepep_v1_cta_scope_is_block : Prop

/-- A12. T05's ordinary current stream orders the local copy engine, K11 and K10. -/
opaque t05_current_stream_order : Prop

/-- B3(b), #729. Eligibility and the opaque source interpretation; the
latter guards insertion of the private completion/start markers. -/
def same_rank_current_stream_order (u : CurrentStreamOrder.Use) : Prop :=
  u.Admitted ∧ CurrentStreamOrder.ordered u

/-- B3(b), #768. The opaque source interpretation guards the join markers. -/
def same_rank_stream_join_order (u : StreamJoinOrder.Use) : Prop :=
  u.Admitted ∧ StreamJoinOrder.ordered u

/-- Reading 1 of #897, the uint64 ABI of an NVSHMEM signal operand. -/
opaque nvshmem_signal_uint64 : Prop

/-- Reading 2 of #897, the range and writer discipline on typed counting flags. -/
opaque typed_flag_bounded_count : Prop

/-- A13, the Q8(a) reading of M2 for launches with one agent per CTA. -/
opaque triton_cta_single_barrier_participant : Prop

/-- A14, the pinned compiler interpretation of same-CTA entry and exit handoffs. -/
opaque simt_region_handoff : Prop

/-- A15. Each T05 rank's host scatter loop acts as one serial copy agent per sender. -/
opaque t05_host_scatter_copy : Prop

/-- A16. Opt-in 1-D group-zero CUDA warp shuffle and lane-ID premise (PrimitiveSources.md §7 A16). -/
opaque cuda_warp_shuffle_premise : Prop

/-- A17, T08 single-node ring: own reset and K21 writes before the successor's next-call writes (PrimitiveSources.md §7 A17). -/
def t08_reset_before_peer_write : Prop := T08PeerWrite.resetOrdered

/-- A18, T08 one node: own `scatter_bufs` reads before a peer's next-call writes (PrimitiveSources.md §7 A18). -/
def t08_read_before_peer_write : Prop := T08PeerWrite.readOrdered

/-- A19. The mbarrier phase, transaction-count and parity-wait reading of base TileLang
kernel code (PrimitiveSources.md §7 A19; signed 2026-12-12, #1362). -/
opaque tilelang_barrier_phase_reading : Prop

/-- A20. The fixed D6 path's synchronous `all_gather_into_tensor` leaves the S7.2 allgather in
the gathered buffer for the consumer launched next on the same stream (PrimitiveSources.md §7 A20). -/
opaque d6_fixed_allgather_gathered : Prop

/-- A21. In the fixed D4 ring consumer, the last arriver's `fence()` orders the earlier P2P writes
of every CTA of the launch before its `signal_op`: the writer side (PrimitiveSources.md §7 A21). -/
opaque d4_ring_signal_fence_cumulative : Prop

/-- A22. In the fixed D4 ring consumer, the peer's loads after `signal_wait_until` and the block
barrier see the P2P writes delivered before the signal it observed: the reader side
(PrimitiveSources.md §7 A22). -/
opaque d4_ring_signal_wait_acquire : Prop

/-- A23. In the repaired D3 kernel, the reads that a thread makes after its own `signal_wait_until`
see the P2P stores delivered before the signal update it observed: the reader side
(PrimitiveSources.md §7 A23). -/
opaque d3_signal_wait_acquire : Prop

/-- A24. Across all four T08 single-node repaired ring launches (`RingHandoff.launch` in
`RingHandoffLaunch.lean` for fixed `N = 4` `.global`, `RingHandoffOwnRank.launchOwnRank` in
`RingHandoffOwnRank.lean` for fixed `N = 4` `.ownRank` `#1794`, `RingHandoffN.launch` in
`RingHandoffNLaunch.lean` for symbolic `2 ≤ N`, and `K21RepairedRingLaunch.repairedRingLaunch` in
`K21RepairedRingLaunch.lean` for fixed `N = 4` compiled-body execution of our own newly written
single-CTA fused ring, not the upstream form), the K21 / inlined-loop loads and subsequent ring-put
reads that `ring r` makes after its `.shmem .acquire` wait on `redFlagAddr r s` see the peer's
`putmem_signal_nbi_block` payload writes delivered before the signal update it observed: the reader
side (PrimitiveSources.md §7 A24). -/
opaque t08_ring_wait_acquire : Prop

/-- Reading 4 (warp-strided puts, #1608; signed 2026-12-15, owner list 34), second assumption: a warp's earlier
warp-scope calls complete only once every thread of that warp has called `quiet`.
NVSHMEM 3.6.5 does not contain this sentence; D7 is unchanged. -/
opaque warp_quiet_completes_warp_calls : Prop

/-- A26 (signed 2026-12-26, owner list 84 item 2). The poll loops of DeepEP v1's intranode TileScale port
that PrimitiveSources.md §7 A26 names (K25, K26, K28): a theorem that takes this premise states its
conclusion only for runs in which the peer makes progress within `N` steps, `N` a theorem parameter. -/
opaque deepep_v1_poll_loop_bounded : Prop

end Assumption

namespace TrustAssumptions

private def semantic (name : Name) (statement : Prop) (source : String)
    (affected : List String) : TrustAssumption where
  name := name
  statement := statement
  sourceOrRationale := source
  affectedKernels := affected
  assumptionClass := .semanticSource

def undocumented_scope_order_vocabulary : TrustAssumption :=
  semantic `undocumented_scope_order_vocabulary
    Assumption.undocumented_scope_order_vocabulary
    "PrimitiveSources.md §7 A1"
    ["Triton-distributed reduce_scatter.py", "Triton-distributed allgather_gemm.py",
      "Triton-distributed common_ops.py", "Triton-distributed gemm_reduce_scatter.py",
      "Triton-distributed tutorial 08", "TileScale example_allgather_gemm_overlapped.py",
      "TileScale example_allgather_gemm_specialized.py", "TileScale example_gemm_ar_specialized.py",
      "TileScale example_gemm_rs_overlapped.py", "K-M D2", "K-M D3", "K-M D4", "K-M D5", "K-M D6"]

def notify_atomic_release : TrustAssumption :=
  semantic `notify_atomic_release Assumption.notify_atomic_release
    "PrimitiveSources.md §7 A2"
    ["Triton-distributed tutorial 01", "Triton-distributed tutorial 08",
      "Triton-distributed gemm_reduce_scatter.py"]

def spin_wait_one_blocking_event : TrustAssumption :=
  semantic `spin_wait_one_blocking_event Assumption.spin_wait_one_blocking_event
    "PrimitiveSources.md §7 A3"
    ["K11", "K15", "K16"]

def sync_threads_group_barrier : TrustAssumption :=
  semantic `sync_threads_group_barrier Assumption.sync_threads_group_barrier
    "PrimitiveSources.md §7 A4"
    ["K25", "K26", "K28"]

def tilescale_barrier_orders_memory : TrustAssumption :=
  semantic `tilescale_barrier_orders_memory Assumption.tilescale_barrier_orders_memory
    "PrimitiveSources.md §7 A5"
    ["K22", "K23", "K24", "K25", "K26", "K27", "K28"]

def deepep_v1_wait_scope_order : TrustAssumption :=
  semantic `deepep_v1_wait_scope_order Assumption.deepep_v1_wait_scope_order
    "PrimitiveSources.md §7 A6"
    ["K25", "K26", "K28"]

def deepep_v1_volatile_load_relaxed : TrustAssumption :=
  semantic `deepep_v1_volatile_load_relaxed Assumption.deepep_v1_volatile_load_relaxed
    "PrimitiveSources.md §7 A7"
    ["K25", "K26"]

def p2p_native_atomic_supported : TrustAssumption :=
  semantic `p2p_native_atomic_supported Assumption.p2p_native_atomic_supported
    "PrimitiveSources.md §7 A8. cudaDevP2PAttrNativeAtomicSupported is a platform condition, a property of the machine of a run, kept in the semantic-source class."
    ["K1", "K11", "K15", "K16", "K25", "K26", "K28",
      "D2 all_to_all_v_2d_kernel", "D4 reduce_topk_reduce_scatter_a2a_intra_node_kernel",
      "D5 reduce_topk_allreduce_kernel"]

def grid_barrier_cooperative_sync : TrustAssumption :=
  semantic `grid_barrier_cooperative_sync Assumption.grid_barrier_cooperative_sync
    "PrimitiveSources.md §7 A9"
    ["D2 all_to_all_v_2d_kernel", "D2 all_to_all_v_2d_kernel_v2",
      "D3 all_to_all_v_2d_inter_node_kernel", "D4 reduce_topk_reduce_scatter_a2a_intra_node_kernel",
      "D5 reduce_topk_allreduce_kernel", "D6 _copy_and_reset_and_barrier_all_kernel"]

def deepep_v1_calls_read_by_main_rows : TrustAssumption :=
  semantic `deepep_v1_calls_read_by_main_rows Assumption.deepep_v1_calls_read_by_main_rows
    "PrimitiveSources.md §7 A10"
    ["K23", "K24", "K25", "K26", "K27", "K28"]

def deepep_v1_cta_scope_is_block : TrustAssumption :=
  semantic `deepep_v1_cta_scope_is_block Assumption.deepep_v1_cta_scope_is_block
    "PrimitiveSources.md §7 A11; TileScale 9ba8a605, examples/distributed/deepseek_deepep/intranode only."
    ["K28"]

def t05_current_stream_order : TrustAssumption :=
  semantic `t05_current_stream_order Assumption.t05_current_stream_order
    "PrimitiveSources.md §7 A12; Triton-distributed 7908e4ea, ordinary current stream."
    ["K10", "K11"]

def same_rank_current_stream_order (u : CurrentStreamOrder.Use) : TrustAssumption :=
  semantic `same_rank_current_stream_order
    (Assumption.same_rank_current_stream_order u)
    "For any rank r, any actual CUDA stream s of that rank, and any two distinct actions A and B issued by that rank in a source invocation, same-rank current-stream order means that if B starts, A's stream-ordered local work has already completed; the event model may enforce this order in the following cases only: A and B are submitted in that order to the same actual stream s; or A is submitted to s and B is a local host consumer executing after a successful explicit host synchronization independently established to cover the submitted prefix of s containing A. The use must identify the source site, both actions, the issuing rank and the stream, and establish the corresponding ordering condition. Mere host submission or return, equal rank alone, or two calls to a current-stream accessor without establishing the same actual stream do not suffice.\n\nRepresent the admitted local completion-to-start handoff using fresh model-private words belonging to rank r, disjoint from source input, output, payload, synchronization and other live bookkeeping cells, with matching GPU-scope release increments and acquire waits at the specified completion and start boundaries. When completion requires several local participants, the release increments follow the required participants' completion and the wait uses their checked count. These are bookkeeping occurrences only; no source operation or output observation uses the private words. The source operation's own contract determines what its completion means; the premise does not assert eventual completion, progress, a stronger memory-operation contract, or remote transfer completion by itself.\n\nIt orders nothing between ranks. The two endpoints and their private bookkeeping belong to the same issuing rank r, including when an action accesses a peer's address. Any inter-rank edge, collective completion, remote visibility, signal atomicity, release/acquire synchronization or other memory guarantee must be justified independently by the corresponding source operation and model rule. This assumption does not establish race freedom or termination. D4 (concurrent launches on different streams) and Q7 (entry order within a launch) are excluded. No cross-stream edge, including the incoming edge of an explicit wait on another stream, is supplied by this assumption; any such edge requires its own independently justified semantics."
    ["K10", "K11", "K1", "K6", "K12", "Triton-distributed tutorial 01",
      "Triton-distributed tutorial 04",
      "Triton-distributed tutorial 05", "Triton-distributed tutorial 06",
      "Triton-distributed tutorial 07", "Triton-distributed tutorial 08",
      "D1 all_to_all_single_2d_kernel", "D1 cp_from_recv_buf",
      "D6 kernel_consumer_m_parallel_scatter_group_gemm"]

def same_rank_stream_join_order (u : StreamJoinOrder.Use) : TrustAssumption :=
  semantic `same_rank_stream_join_order (Assumption.same_rank_stream_join_order u)
    "For any rank r, any two distinct actual CUDA streams s and t of that rank, and a call `t.wait_stream(s)` issued by rank r in a source invocation, same-rank stream-join order means that every operation submitted to s by rank r before the call completes before any operation submitted to t by rank r after the call starts. Operations submitted to s after the call, and operations on t submitted before the call, are not ordered by it. This is the documented behaviour of PyTorch's `torch.cuda.Stream.wait_stream` (\"All future work submitted to this stream will wait until all kernels submitted to a given stream at the time of call complete\"). A use must identify the source line of the call, the two streams, the issuing rank and the submitted prefix of s that the call covers.\n\nRepresent the admitted handoff using fresh model-private words belonging to rank r, disjoint from source input, output, payload, synchronization and other live bookkeeping cells: GPU-scope release increments after the completion of each covered operation of s, and an acquire wait for their checked count before the start of the first later operation of t. Operations submitted to t after that first operation are ordered after it by `same_rank_current_stream_order`; this assumption does not separately provide that order. These are bookkeeping occurrences only; no source operation or output observation uses the private words. The premise does not assert that any covered operation completes, and it does not order operations that the call does not cover.\n\nIt orders nothing between ranks. Both streams, every ordered operation and the private bookkeeping belong to the same issuing rank r, including when an ordered operation accesses a peer's address. Any inter-rank edge, collective completion, remote visibility, signal atomicity, release/acquire synchronization or other memory guarantee must be justified independently by the corresponding source operation and model rule. This assumption does not establish race freedom or termination. D4 (concurrent launches on different streams) and Q7 (entry order within a launch) remain excluded, and the premise gives no ordering through any operation of another rank."
    ["Triton-distributed tutorial 06", "Triton-distributed tutorial 08"]

def documented_atomic_update_lowering : TrustAssumption where
  name := `documented_atomic_update_lowering
  statement := Assumption.documented_atomic_update_lowering
  sourceOrRationale :=
    "S3.1 N5′, narrowed by #82 (S3: #696, PR #754). The front end proves that every " ++
    "`AccessValue.update` payload is `AtomicOp.toValue op` with `op` in the closed " ++
    "`AtomicOp` table, and that `AtomicOp.apply` agrees with the upstream `stepStmt` " ++
    "atomic add on one lane. What remains trusted is a reading of the pinned sources: " ++
    "(1) the `AtomicOp` table and `AtomicOp.apply` match the pinned documentation of each " ++
    "source atomic they model (TR-CORE `v3.5.1` E-TR1 for `tl.atomic_add`, whose operand " ++
    "is first cast to the pointer's element type as `semantic.py` line 1329 casts it, " ++
    "E-TR2; TD-API/TD-LEC at `7908e4e` for `language_extra` `atomic_add`, with the " ++
    "old-value return under A1(b)); and (2) the front end attaches the `SiteEvent.atomic` " ++
    "tag only to those documented atomic forms, which holds by construction and per-form " ++
    "regression tests, not by a theorem. A plain load, computation and store never " ++
    "becomes one atomic event."
  affectedKernels := []
  assumptionClass := .translationCorrectness

def nvshmem_signal_uint64 : TrustAssumption :=
  semantic `nvshmem_signal_uint64 Assumption.nvshmem_signal_uint64
    ("#897, reading 1: the NVSHMEM signal ABI consumes uint64 bit patterns, including " ++
     "from int64 backing storage. See the signal_op/signal_wait_until bindings in " ++
     "libnvshmem_device.py and utils.py:570-572 at Triton-distributed 7908e4ea.")
    ["Triton-distributed tutorial 07"]

def typed_flag_bounded_count : TrustAssumption :=
  semantic `typed_flag_bounded_count Assumption.typed_flag_bounded_count
    ("#897, reading 2: on a registered w-bit signed flag, typed waits and atomics " ++
     "use counts in [0, 2^(w-1)). Every target and write stays within range and " ++
     "other tagged writers are excluded. Under these conditions the signed value " ++
     "and counting value agree. See T01, T05 and allgather_gemm.py:494 at 7908e4ea.")
    ["Triton-distributed tutorial 01", "K10", "K11"]

def triton_cta_single_barrier_participant : TrustAssumption :=
  semantic `triton_cta_single_barrier_participant Assumption.triton_cta_single_barrier_participant
    ("TritonDistSubset.md M2, reading Q8(a) of #82. When the whole CTA is one agent, " ++
      "the CTA is the single participant of Counter.phase c 0 for __syncthreads. " ++
      "Races between threads inside the CTA are not visible at this granularity. " ++
      "A CTA with thread programs cannot also use this CTA-level barrier.")
    ["K1", "Triton-distributed tutorial 01", "D4 reduce_topk_reduce_scatter_ring_intra_node_kernel", "K21"]

def simt_region_handoff : TrustAssumption :=
  semantic `simt_region_handoff Assumption.simt_region_handoff
    ("PrimitiveSources.md A14, signed on #840; lane-source call clause signed on #183 " ++
     "(2026-12-06); A13 readings 1-2 for lane-source paths signed on #1476 (2026-12-12); " ++
     "A13 reading 3 for lane-source paths signed on #1534 (2026-12-15) (D3 repairs C8 and C11: thread 0's SET " ++
     "signals precede, in the CTA's program order, the quiet that immediately follows them). " ++
     "A13 reading (b′) for lane-source paths signed on #1534 (2026-12-14) (D3 repair C16: a " ++
     "__syncthreads immediately after thread 0's branch closes the implicit region A14 reads there). " ++
     "Same-CTA entry and exit handoffs for explicit regions, " ++
     "source-checked implicit regions and checked lane-source calls at 7908e4ea.")
    ["D1 cp_from_recv_buf", "K3", "K4", "D2 all_to_all_v_2d_kernel",
      "D3 all_to_all_v_2d_inter_node_kernel"]

def t05_host_scatter_copy : TrustAssumption :=
  semantic `t05_host_scatter_copy Assumption.t05_host_scatter_copy
    ("PrimitiveSources.md §7 A15; Triton-distributed 7908e4ea, T05:171-200 host " ++
     "scatter loop represented as one copy segment per sender.")
    ["K10"]

def cuda_warp_shuffle_premise : TrustAssumption :=
  semantic `cuda_warp_shuffle_premise Assumption.cuda_warp_shuffle_premise
    "PrimitiveSources.md §7 A16"
    ["K-M D2"]

def t08_reset_before_peer_write : TrustAssumption :=
  semantic `t08_reset_before_peer_write Assumption.t08_reset_before_peer_write
    "PrimitiveSources.md §7 A17"
    ["Triton-distributed tutorial 08"]

def t08_read_before_peer_write : TrustAssumption :=
  semantic `t08_read_before_peer_write Assumption.t08_read_before_peer_write
    "PrimitiveSources.md §7 A18"
    ["Triton-distributed tutorial 08"]

def tilelang_barrier_phase_reading : TrustAssumption :=
  semantic `tilelang_barrier_phase_reading Assumption.tilelang_barrier_phase_reading
    "PrimitiveSources.md §7 A19; TileLang 35850c06."
    ["TileLang example_warp_specialize_gemm_barrierpipe_stage2.py"]

def d6_fixed_allgather_gathered : TrustAssumption :=
  semantic `d6_fixed_allgather_gathered Assumption.d6_fixed_allgather_gathered
    ("PrimitiveSources.md §7 A20; Triton-distributed 7908e4ea, allgather_group_gemm_fixed.py " ++
     "427-433: all_gather_into_tensor(..., async_op=False) values at the consumer launch's loads " ++
     "(same-stream submission order is A12 clause 4).")
    ["D6 kernel_consumer_m_parallel_scatter_group_gemm"]

def d4_ring_signal_fence_cumulative : TrustAssumption :=
  semantic `d4_ring_signal_fence_cumulative Assumption.d4_ring_signal_fence_cumulative
    ("PrimitiveSources.md §7 A21; Triton-distributed 7908e4ea, moe_reduce_rs_fixed.py 724-730: " ++
     "the acq_rel counter chain carries every CTA's P2P stores to the last arriver's fence() before signal_op.")
    ["D4 reduce_topk_reduce_scatter_ring_intra_node_kernel"]

def d4_ring_signal_wait_acquire : TrustAssumption :=
  semantic `d4_ring_signal_wait_acquire Assumption.d4_ring_signal_wait_acquire
    ("PrimitiveSources.md §7 A22; Triton-distributed 7908e4ea, moe_reduce_rs_fixed.py 689-691 and " ++
     "moe_utils.py 435: loads after signal_wait_until and __syncthreads() see the P2P stores delivered before the signal.")
    ["D4 reduce_topk_reduce_scatter_ring_intra_node_kernel"]

def d3_signal_wait_acquire : TrustAssumption :=
  semantic `d3_signal_wait_acquire Assumption.d3_signal_wait_acquire
    ("PrimitiveSources.md §7 A23; Triton-distributed 7908e4ea with repair C16 (#1658), " ++
     "all_to_all_vdev_2d_offset_inter_node_fixed.py 253, 290, 319 and 320: reads after a thread's own " ++
     "signal_wait_until see the P2P stores delivered before the signal update it observed.")
    ["D3 all_to_all_v_2d_inter_node_kernel"]

def t08_ring_wait_acquire : TrustAssumption :=
  semantic `t08_ring_wait_acquire Assumption.t08_ring_wait_acquire
    ("PrimitiveSources.md §7 A24; T08 single-node repaired ring launches — fixed N = 4 .global " ++
     "RingHandoff.launch, fixed N = 4 .ownRank RingHandoffOwnRank.launchOwnRank (#1794), " ++
     "symbolic 2 ≤ N RingHandoffN.launch (#1813), and fixed N = 4 compiled-body " ++
     "K21RepairedRingLaunch.repairedRingLaunch (#1859, running compiledRingBody via " ++
     "agentProgramLocal (ringArgs r) for our own newly written single-CTA fused ring, " ++
     "not the upstream form; ring_reduce_scatter_repaired.py:77): K21 / inlined-loop loads " ++
     "and subsequent putmem_signal_nbi_block reads after the .shmem .acquire signal wait on " ++
     "redFlagAddr r s see peer payload writes delivered before the signal.")
    ["K21"]

def warp_quiet_completes_warp_calls : TrustAssumption :=
  semantic `warp_quiet_completes_warp_calls Assumption.warp_quiet_completes_warp_calls
    ("PrimitiveSources.md A14, reading 4 for lane-source paths (warp-strided puts), second " ++
     "assumption: a warp's earlier warp-scope calls complete only once every thread of that " ++
     "warp has called quiet. NVSHMEM 3.6.5 does not contain this sentence; D7 is unchanged.")
    ["D3 all_to_all_v_2d_inter_node_kernel"]

def deepep_v1_poll_loop_bounded : TrustAssumption :=
  semantic `deepep_v1_poll_loop_bounded Assumption.deepep_v1_poll_loop_bounded
    "PrimitiveSources.md §7 A26"
    ["K25", "K26", "K28"]

/-- The built-in registry entries, pairing each statement and its metadata. -/
def builtinTrustAssumptionDeclarations : Array (Name × Name) :=
  #[(``Assumption.undocumented_scope_order_vocabulary, ``undocumented_scope_order_vocabulary),
      (``Assumption.notify_atomic_release, ``notify_atomic_release),
      (``Assumption.spin_wait_one_blocking_event, ``spin_wait_one_blocking_event),
      (``Assumption.sync_threads_group_barrier, ``sync_threads_group_barrier),
      (``Assumption.tilescale_barrier_orders_memory, ``tilescale_barrier_orders_memory),
      (``Assumption.deepep_v1_wait_scope_order, ``deepep_v1_wait_scope_order),
      (``Assumption.deepep_v1_volatile_load_relaxed, ``deepep_v1_volatile_load_relaxed),
      (``Assumption.p2p_native_atomic_supported, ``p2p_native_atomic_supported),
      (``Assumption.grid_barrier_cooperative_sync, ``grid_barrier_cooperative_sync),
      (``Assumption.deepep_v1_calls_read_by_main_rows, ``deepep_v1_calls_read_by_main_rows),
      (``Assumption.deepep_v1_cta_scope_is_block, ``deepep_v1_cta_scope_is_block),
      (``Assumption.t05_current_stream_order, ``t05_current_stream_order),
      (``Assumption.same_rank_current_stream_order, ``same_rank_current_stream_order),
      (``Assumption.same_rank_stream_join_order, ``same_rank_stream_join_order),
      (``Assumption.documented_atomic_update_lowering, ``documented_atomic_update_lowering),
      (``Assumption.nvshmem_signal_uint64, ``nvshmem_signal_uint64),
      (``Assumption.typed_flag_bounded_count, ``typed_flag_bounded_count),
      (``Assumption.triton_cta_single_barrier_participant, ``triton_cta_single_barrier_participant),
      (``Assumption.simt_region_handoff, ``simt_region_handoff),
      (``Assumption.t05_host_scatter_copy, ``t05_host_scatter_copy),
      (``Assumption.cuda_warp_shuffle_premise, ``cuda_warp_shuffle_premise),
      (``Assumption.t08_reset_before_peer_write, ``t08_reset_before_peer_write),
      (``Assumption.t08_read_before_peer_write, ``t08_read_before_peer_write),
      (``Assumption.tilelang_barrier_phase_reading, ``tilelang_barrier_phase_reading),
      (``Assumption.d6_fixed_allgather_gathered, ``d6_fixed_allgather_gathered),
      (``Assumption.d4_ring_signal_fence_cumulative, ``d4_ring_signal_fence_cumulative),
      (``Assumption.d4_ring_signal_wait_acquire, ``d4_ring_signal_wait_acquire),
      (``Assumption.d3_signal_wait_acquire, ``d3_signal_wait_acquire),
      (``Assumption.t08_ring_wait_acquire, ``t08_ring_wait_acquire),
      (``Assumption.warp_quiet_completes_warp_calls, ``warp_quiet_completes_warp_calls),
      (``Assumption.deepep_v1_poll_loop_bounded, ``deepep_v1_poll_loop_bounded)]

/-- Opaque components of built-in named premises, not additional assumptions.
A dependency on a component is reported under its owner's registered name
even when the enclosing proposition is not mentioned. -/
def builtinTrustAssumptionComponents : Array (Name × Name) :=
  #[ (``Assumption.same_rank_current_stream_order, ``CurrentStreamOrder.ordered),
     (``Assumption.same_rank_stream_join_order, ``StreamJoinOrder.ordered),
     (``Assumption.t08_reset_before_peer_write, ``T08PeerWrite.resetOrdered),
     (``Assumption.t08_read_before_peer_write, ``T08PeerWrite.readOrdered) ]

end TrustAssumptions
end VeriTile.Dist
