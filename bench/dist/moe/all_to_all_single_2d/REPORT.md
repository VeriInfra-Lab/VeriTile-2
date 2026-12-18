# MoE D1 — `all_to_all_single_2d`

D1 (`python/triton_dist/kernels/nvidia/all_to_all_single_2d.py`) implements a two-kernel all-to-all exchange over symmetric BF16 buffers: `all_to_all_single_2d_kernel` pushes variable-length row slices with non-blocking NVSHMEM puts, and `cp_from_recv_buf` unpacks received slices into a contiguous output tensor. [Pinned source](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py) · [Compiled bodies](Kernels.lean) · [Source check](check_sources.py)

## Synchronization inventory

Line numbers refer to the unmodified pinned file (`a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6`). Primitive references (D2, E-NV16, A3, A8, `host_barrier_on_stream`) refer to the [reviewed primitive sources](../../../../documents/dist/PrimitiveSources.md).

| Source | Kernel / phase | Operation, participants and actual scope | Verdict / notes |
| --- | --- | --- | --- |
| `D1:36-39` | `get_element_at` (`@triton.jit`) | Local scalar element extraction via `tl.sum(tl.where(tl.arange(0, size) == idx, tensor, 0))`. | No synchronization event; covered by `with_local_jit_helpers` (`VeriTile/Dist/Frontend/TritonExt/SourceHelpers.lean`). |
| `D1:43-72` | `all_to_all_single_2d_kernel` | Grid `(num_sm,)`, `num_warps=32` (`D1:176-179`). Loops `tgt_rank` over `range(pid, WORLD_SIZE, npid)` and issues whole-CTA `libshmem_device.putmem_nbi_block(dst_ptr, src_ptr, data_size, tgt_rank)` (`D1:67-72`). No `nvshmem_quiet`, `fence`, or signal update. | **(I), unverified (`#664` risk R4; no claim on direct load/store runs, list bh option (ii)):** non-blocking `putmem_nbi_block` returns without an explicit in-kernel NVSHMEM completion; whether the kernel boundary completes NBI puts on `NVSHMEMI_JOB_GPU_LDST` (NVLink direct load/store) runs is not claimed: the owner decided on 2026-12-04 (list bh, option (ii); `PrimitiveSources.md`, `host_barrier_on_stream`, NVLink direct load/store path) that the rule makes no claim for such runs. Where kernel-boundary completion does not hold, an explicit NVSHMEM completion/barrier is required before any peer reads `recv_buf` or the sender overwrites `send_buf`. Also note `output_split_ptr` (`D1:47`) is passed at `D1:177` and unused in the kernel. |
| `D1:91-94`, `D1:180-204` | `cp_from_recv_buf` (intra-node path, `ctx.world_size <= ctx.local_world_size`) | `if not is_intra_node: nvshmem_barrier_all_on_stream()` (`D1:184-185`) is **skipped**. `cp_from_recv_buf` launches on `(ctx.world_size,)` CTAs (`D1:188-189`), and each CTA `pid` calls `barrier_all_intra_node_atomic_cas_block(ctx.rank, ctx.rank, ctx.world_size, intra_node_sync_buf + pid * world_size)` (`D1:93-94`) before reading `recv_buf[pid * MAX_M * HIDDEN_DIM ..]` (`D1:108`). | **(I), unverified (`#664` risk R4; no claim on direct load/store runs, list bh option (ii)):** (1) On `NVSHMEMI_JOB_GPU_LDST` runs, whether stream-ordered kernel exit completes `putmem_nbi_block` stores before `cp_from_recv_buf`'s `sys`-scope CAS barrier is not claimed (`PrimitiveSources.md`, `host_barrier_on_stream`: no claim on such runs, list bh option (ii)); if kernel exit does not complete those NBI puts, stream order plus the CUDA CAS barrier does not complete them and `cp_from_recv_buf` (`D1:108`) can read stale/partial `recv_buf` data. (2) `cp_from_recv_buf` passes `(ctx.rank, ctx.rank, ctx.world_size)` rather than `(local_rank, ctx.rank, ctx.local_world_size)` (safe only on a single node where `local_rank == rank` and `world_size <= local_world_size`). |
| `D1:184-185`, `D1:189-204` | `cp_from_recv_buf` (inter-node path, `ctx.world_size > ctx.local_world_size`) | Calls `nvshmem_barrier_all_on_stream()` (`D1:185`), then launches `cp_from_recv_buf` with `IS_INTRA_NODE=False` (skipping the K11 CAS barrier and executing the pure masked copy loop `D1:95-112`). | Under D2, `nvshmem_barrier_all_on_stream()` synchronizes PEs and completes prior NVSHMEM operations on the current stream (subject to the D2 / `PrimitiveSources.md` §10 item 4 note). No device-level cross-family gap on a single isolated call. |
| `D1:126-137` | `AllToAllSingle2DContext.__init__` | Allocates `send_buf`, `recv_buf`, and `intra_node_sync_buf` (zeroed at `D1:129`), then calls `nvshmem_barrier_all_on_stream()` (`D1:137`). | Initializes symmetric buffers before first use (same D2 scope as above). `create_all_to_all_single_2d_context` (`D1:145-158`) omits `local_world_size`, hardcoding the default `8`. |
| `D1:174-205` | Host `all_to_all_single_2d` (repeated calls) | Copies `input_tensor` into `ctx.send_buf` (`D1:174`), launches send and copy kernels, and returns `output_tensor` (`D1:205`) with **no** trailing barrier and **no** entry barrier. | **(I) Repeated-call reuse race** (under the caller assumption of two consecutive calls on one `AllToAllSingle2DContext` with no collective barrier between them): a faster rank can start the next `all_to_all_single_2d_kernel` and overwrite a peer's `recv_buf` while the peer's `cp_from_recv_buf` is still reading it; **(I), unverified (no claim on direct load/store runs, list bh option (ii)):** on the intra-node path, if kernel exit does not complete `putmem_nbi_block`, the next call at `D1:174` can also overwrite `send_buf` before a prior unquieted put completes. |
| `D1:139-142` | `AllToAllSingle2DContext.finalize` | Calls `nvshmem_free_tensor_sync` on `send_buf`, `recv_buf`, `intra_node_sync_buf`. | Synchronized teardown (same utility as T02/T03). |

## Verdict

**`findings only`** for the pinned repeated-call host wrapper, plus a conditional intra-node risk (the ledger row is `proved on an abstract model` for the repaired variant; see the proof suite below):
1. **(I), unverified — intra-node uncompleted NBI puts (`D1:67, 93-94, 180-194`, `#664` risk R4):** `all_to_all_single_2d_kernel` issues `putmem_nbi_block` without `nvshmem_quiet` or signal completion, `all_to_all_single_2d` skips `nvshmem_barrier_all_on_stream()` when `world_size <= local_world_size`, and `cp_from_recv_buf` synchronizes with `barrier_all_intra_node_atomic_cas_block`. Whether kernel-boundary exit completes those NBI puts on `NVSHMEMI_JOB_GPU_LDST` (NVLink direct load/store) runs is not claimed: the owner decided on 2026-12-04 (list bh, option (ii); signed §5.9 record in `PrimitiveSources.md`, `host_barrier_on_stream`) that the rule makes no claim for `NVSHMEMI_JOB_GPU_LDST` or `NVSHMEMI_JOB_GPU_LDST_ATOMICS` runs.
2. **(I) Repeated-call `recv_buf` overwrite race (`D1:174-205`):** under two consecutive calls on one `AllToAllSingle2DContext` with no collective barrier between them, no barrier separates a faster rank's next `all_to_all_single_2d_kernel` write to a peer's `recv_buf` from the peer's in-progress `cp_from_recv_buf` read (and **(I), unverified, no claim on direct load/store runs (list bh, option (ii)):** the intra-node `send_buf` reuse at `D1:174`).

## Frontend elaboration

[Kernels.lean](Kernels.lean) compiles both pinned verbatim roots at their original `bf16`/`i32` dtypes—`all_to_all_single_2d_kernel` (`D1:43-72`, elaborated under guarded strided-loop subtraction in [#1094](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1094)) and `cp_from_recv_buf` (`D1:76-112`, elaborated across the K11 barrier in [#1095](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1095))—along with the folded `IS_INTRA_NODE=True` distributed `Body` (`cp_from_recv_buf_intra`), the complete folded inter-node `ComputeKernel` (`cp_from_recv_buf_inter`, `IS_INTRA_NODE=False`, proving `cp_from_recv_buf_inter_projects` and `cp_from_recv_buf_inter_outputs`), and the `IS_INTRA_NODE=True` K11 barrier prefix (`cp_from_recv_buf_barrier`, `D1:91-94`) under `#912`, together with `#axiomsClean` dtype/elaboration checks on both verbatim roots (`sendSignature_original_dtypes`, `copySignature_original_dtypes`, `all_to_all_single_2d_kernel_nonempty`, `cp_from_recv_buf_intra_vs_inter_distinct`). No frontend limit remains; the earlier non-compiled diagnostic fixture (`SourceCases.lean.in`) has been retired.

## Fixed variant (`all_to_all_single_2d_fixed.py`)

[all_to_all_single_2d_fixed.py](all_to_all_single_2d_fixed.py) keeps `get_element_at`, `all_to_all_single_2d_kernel`, and `cp_from_recv_buf` byte-identical in AST and repairs the host wrapper `all_to_all_single_2d`:
1. Always issues `nvshmem_barrier_all_on_stream()` between `all_to_all_single_2d_kernel` and `cp_from_recv_buf` and sets `is_intra_node = False` (**`(I), unverified`**; the owner decided on 2026-12-04 (list bh, option (ii); signed §5.9 record in `PrimitiveSources.md`) that `host_barrier_on_stream` makes no claim for `NVSHMEMI_JOB_GPU_LDST` or `NVSHMEMI_JOB_GPU_LDST_ATOMICS` runs, and the repaired wrapper forces `is_intra_node = False` on single-node NVLink runs as well, so on those runs the representation gives no source-level claim; intended to unify intra- and inter-node completion under D2 where `host_barrier_on_stream` applies; skipping `is_intra_node = True` also avoids K11 `barrier_all_intra_node_atomic_cas_block`, whose verified scope in this repository is strictly single-round from zeroed flags).
2. Adds a trailing `nvshmem_barrier_all_on_stream()` after `cp_from_recv_buf` before returning, intended to order a call's `recv_buf` reads before a peer's put of the next call (unproved for the source; the two-call theorem below is a model-level composition). `send_buf` reuse is ordered by the mid barrier.

## Proof suite (`#182`, `#1331`, abstract model of the repaired variant)

The public contract [Contract.lean](Contract.lean) (zero `open private`), its proof modules under [Proofs/](Proofs/), and the public client [D1AllToAllSingle2D.lean](../../../../tests/lean/dist/D1AllToAllSingle2D.lean) (zero `open private`) verify the repaired host wrapper on hand-built S4 models (zero new `CountingEdge`s, `#axiomsClean`):

- **Signed row (K-M.3, `#182`, 2026-12-10).** `single_call_correct` is signed (owner sign package D1, question S1 (b)). `missing_mid_barrier_defects` and `missing_trailing_barrier_defects` (built on a separate hand-written two-rank model, `W = 2`, `M = H = 1`, not on `SingleCall.launch`) stay gate-checked findings recorded in the ledger; they, `two_call_reuse_correct` and the source-correspondence theorems are not signed rows.
- **Single-call correctness via signed §5.9 `HostBarrier` (`Contract.single_call_correct`, [Proofs/SingleCall.lean](Proofs/SingleCall.lean), [Proofs/HostBarrier.lean](Proofs/HostBarrier.lean), `#1331`):** for arbitrary `p : Params` (`0 < p.H`, `p.FitsCapacity`), arbitrary `w : CellWrites`, and arbitrary `init : DistState` satisfying `SingleCall.FreshMidMarkers p.W init` (the private B3(b) marker word `HostBarrier.midMarker r` starts at `0`), lowers BOTH `nvshmem_barrier_all_on_stream()` calls through signed §5.9 `HostBarrier` at `reach = .ownRank` with **distinct proxies** per rank—`midProxy r = .cta ⟨r, [1]⟩` on `midRound` (key `0` → `.rendezvous 1`) for `D1:184` and `trailProxy r = .cta ⟨r, [2]⟩` on `trailRound` (key `1` → `.rendezvous 3`) for `D1:204`—with `all_to_all_single_2d_kernel` (`D1:180`) modeled at `num_sm = W` (`W` sender CTAs `sendAgent r d = .cta ⟨r, [3 + d]⟩` per rank, 1 NBI put per sender CTA: `grid = (num_sm, )` (fixed `D1:179`, pinned `D1:176`) specialized to the caller argument `num_sm = W`, so the loop `for tgt_rank in range(pid, WORLD_SIZE, npid)` (fixed `D1:62`, pinned `D1:59`) gives each CTA one target) and `copyAgent r = .cta ⟨r, [0]⟩` (`D1:188`), and marks the `midProxy r → copyAgent r` (`D1:184 → D1:188`) same-rank current-stream handoff through B3(b) `CurrentStreamOrder.sourceCompletion` (`same_rank_current_stream_order`). Proves `l.reach = .ownRank`, `SoundLaunch` (M2 `RosterDiscipline` on both `.rendezvous 1` and `.rendezvous 3`), `DRF` (zero new `CountingEdge`s; 4-hop HB chain: delivery readsFrom (`SyncEdge.hb_of_readsFrom`) → PO on `midProxy d` → B3(b) `CurrentStreamOrder.sourceCompletion` on `midMarker d` → PO on `copyAgent d`; the rendezvous edge is not needed under `.ownRank`, since each proxy waits on every delivery), fault freedom, signed §5.9 `Call.RunAdmitted` for BOTH `midCall` (`D1:184`) and `trailCall` (`D1:204`) on every reachable run, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` against signed S7 `AllToAllV p.compactLayout` (on `"output"`) and `AllToAllV p.slottedLayout` (on `"recv_buf"`), plus exact physical cell equality and frame on untouched cells. `#print_trust_assumptions` explicitly reports both B3(b) uses: `same_rank_current_stream_order (semantic source)` (non-vacuous, on `midProxy r → copyAgent r`) and `same_rank_stream_join_order (semantic source)` (from `Call.TeamAdmitted`, vacuous with zero joins).
- **Consecutive two-call context reuse, model-level composition (`Contract.two_call_reuse_correct`, [Proofs/TwoCallReuse.lean](Proofs/TwoCallReuse.lean)):** remains a model-level composition at `num_sm = 1` using the M6 device-barrier stand-in (`PendingArrival` + `BarrierCompletionEdge`) on `rankAgent r`. For arbitrary `tp : TwoParams` (`0 < tp.H`, `tp.p1.FitsCapacity`, `tp.p2.FitsCapacity`) sharing one `AllToAllSingle2DContext` (`send_buf` and `recv_buf`) across two consecutive calls with independent split matrices `count1` and `count2` (`reach = .global`), proves `SoundLaunch`, `DRF` (zero `CountingEdge`s), fault freedom, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` establishing signed S7 `AllToAllV` for both Call 1 (`"output1"`) and Call 2 (`"output2"`), reused `"recv_buf"` and `"send_buf"`, and frame (`#print_trust_assumptions`: `none`). The inter-call order is assumed, through `rankAgent` program order and the `.global` rendezvous edge of the trailing barrier, and is not proved for the source: the signed §5.9 row's non-claims say that ordering earlier stream work's reads before a peer's later write "needs its own named assumption", and a D1 read-before-peer-write assumption of the A18 kind would be needed and does not exist. `send_buf` reuse is ordered by the mid barrier's completion of the caller's own puts (round 1), not by the trailing barrier.
- **Source correspondence ([Proofs/SourceBridge.lean](Proofs/SourceBridge.lean)):** `sender_put_from_source` lowers the compiled `putmem_nbi_block` site of `Kernels.all_to_all_single_2d_kernel` via `Shmem.Call.lower` to `p.putTransfer s d` for every `p : Params` and `(s, d)`, with operand values supplied per route by `routeShmemContext` (the theorem fixes the call kind and the lowering function; it does not derive the operands from `D1:58–66`); `copy_inter_3x2_verified` states that compiled `Kernels.cp_from_recv_buf_inter` (`IS_INTRA_NODE = False`) at `W = 3, M = 4, H = 2` projects and targets `"output"` (the `[1, 3, 2]` execution comparison is a `#guard` check, not part of the theorem); `repaired_copy_skips_k11` confirms verbatim `Kernels.cp_from_recv_buf` skips K11 when `IS_INTRA_NODE = False`.
- **§5.9 `HostBarrier` host-history admission & plans (`Contract.host_barrier_admitted`, [Proofs/HostBarrier.lean](Proofs/HostBarrier.lean)):** proves zero stream joins, `TeamAdmitted` on distinct proxies `midProxy = .cta ⟨r, [1]⟩` (`D1:184`, `midRound` → `.rendezvous 1`) and `trailProxy = .cta ⟨r, [2]⟩` (`D1:204`, `trailRound` → `.rendezvous 3`), exact lowering plans (`midCall_plan`, `trailCall_plan`: `allDeliveryWaits W` + M2 rendezvous), `.ownRank` pairing restriction (`midCall_pairs_only_own_rank`, `trailCall_pairs_only_own_rank`), counter disjointness (`host_counter_disjoint`, `trail_counter_disjoint`, `mid_ne_trail_counter`), the B3(b) marker plan (`midMarker_plan`), and the unjoined-stream drop control (`unjoined_send_dropped`). `SingleCall.launch` executes both plans directly and proves `Call.RunAdmitted` for both barriers on every reachable run.
- **Negative counterexamples (`Contract.missing_mid_barrier_defects`, `Contract.missing_trailing_barrier_defects`, [Proofs/Negatives.lean](Proofs/Negatives.lean)):** for arbitrary `reach : ShmemReach` (including `.global`) and arbitrary `w : CellWrites`, constructs complete S4 runs exhibiting both a concrete `DataRace` (`¬ DRF`) on rank 1's `recv_buf[0]` and violation of signed S7 `AllToAllV` when (1) the mid-call `nvshmem_barrier_all_on_stream()` is omitted (stale `0 ≠ 20`), or (2) both mid-barriers are kept while the trailing barrier between two consecutive calls is omitted (pinned Finding 2: Call 2 overwrites rank 1's `recv_buf[0]` to `40 ≠ 20` before rank 1 runs Call 1's `cp_from_recv_buf`).

### Scope, assumptions, and abstractions
- **§5.9 `HostBarrier` lowering for single call vs M6 stand-in for two-call reuse:** `SingleCall.launch` lowers both `D1:184` and `D1:204` through signed §5.9 `HostBarrier` with distinct proxies and proves `Call.RunAdmitted` at `.ownRank` for both (`#1331`). `TwoCallReuse.launch` remains a model-level composition at `num_sm = 1` using the M6 device-barrier stand-in on `rankAgent r` (source-level two-call reuse would need a D1 read-before-peer-write assumption of the A18 kind, which does not exist).
- **No floating-point claim:** payload cells are observed via dtype-erased S3 real-valued BF16 projections (`Layout.tensor`); D1 performs pure BF16 copy/unpack with no floating-point arithmetic.
- **Abstracted launches and segments (`no, abstract model`):** `SingleCall.launch` models `all_to_all_single_2d_kernel` at `num_sm = W` (1 sender CTA `sendAgent r d` per target peer `d`: the caller argument `num_sm = W` in `grid = (num_sm, )`, fixed `D1:179`, pinned `D1:176`; general `num_sm ≠ W`, which for `num_sm < W` puts several NBI puts per sender CTA on one `.delivered` counter, is not modeled) and abstracts the tiled `cp_from_recv_buf` loop as `copyAllSeg`; `TwoCallReuse.launch` models `num_sm = 1` and abstracts both `cp_from_recv_buf` and `send_buf.copy_` as `copyAllSeg` and `stageSendSeg`.
- **Not modeled in `SingleCall` (`#1331`):** `trailProxy r` is not stream-ordered after `copyAgent r` (no `D1:188 → D1:204` handoff), so in `SingleCall` the trailing barrier only demonstrates `Call.RunAdmitted` and orders no access. `Post`'s frame excludes the model-private `midMarker` words. `send_buf.copy_` (fixed `D1:177`, pinned `D1:174`) is not modeled: `send_buf` is read from `init`.
- **Trust assumptions & source-level premises:** on `single_call_correct` and the public client `single_call_3rank_ownRank_client`, `#print_trust_assumptions` explicitly reports `same_rank_current_stream_order (semantic source)` (non-vacuous B3(b) `CurrentStreamOrder.sourceCompletion` for `midProxy r → copyAgent r`, `D1:184 → D1:188`; registered as the D1 use row `all_to_all_single_2d_fixed.py:184 → 188–203` of `same_rank_current_stream_order` in `PrimitiveSources.md` §7, checked by `d1BarrierToCopy_checked`; `midStreamUse_checked` ties `HostBarrier.midStreamUse` to that client) and `same_rank_stream_join_order (semantic source)` (from §5.9 `Call.TeamAdmitted`, vacuous with zero joins). Representing the source additionally rests on signed §5.9 `host_barrier_on_stream` (no claim on direct load/store runs: owner decision of 2026-12-04, list `bh`, option (ii), in `PrimitiveSources.md`) and NVSHMEM `putmem_nbi_block` (M1). On `two_call_reuse_correct`, `#print_trust_assumptions` prints `none` because that model-level launch still encodes current-stream order as sequential program order of `rankAgent r` with the M6 stand-in.
- **Reach:** `SingleCall.launch` fixes `reach = .ownRank` (as required by signed §5.9 `Call.RunAdmitted`); `TwoCallReuse.launch` uses `reach = .global` for the cross-rank WAR reuse edge on `recv_buf` (while `send_buf` reuse is ordered by the mid barrier, round 1, at `.ownRank`).

## Unsigned extension of the abstract model ([#1472](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1472))

- [Grid](Proofs/Grid.lean) assigns destination `d` to PID `d % num_sm` in increasing loop order.
  Each issued put increments that PID's delivery counter on completion, even for an empty route.
  Both §5.9 plans count the same per-CTA list. When `num_sm ≥ W`, each active sender has
  exactly one transfer and the additional CTAs emit none. The S4 projection omits read-only
  split metadata and no-event CTAs. `Grid.launch_wide` proves equality to the signed launch,
  so `Grid.wide_correct` inherits both barrier admissions, safety, progress and both S7 results.
  [Grid.grid_correct](Proofs/GridJudgment.lean) covers every positive SM count,
  including `num_sm < W`, at `.ownRank` with the aggregate copy. It gives both
  admissions, DRF, no fault, completion from every prefix and both S7 layouts
  under `FitsCapacity`, positive H, fresh middle markers and B3(b) for the
  local handoff. [Sender.compiled_correct](Proofs/SenderJudgment.lean) carries
  this result to the compiled sender table given W ≤ 2³¹ and send totals < 2³¹.
  With the compiled receiver CTAs in
  place of the aggregate copy, [Shadow.correct](Proofs/ReceiveJudgment.lean) (staged input) and
  [Combined.Mixed.correct](Proofs/MixedJudgment.lean) (original input) prove race freedom,
  progress from every prefix, `Completes` and both S7 layouts for any `num_sm > 0`, under B3(b)
  premises; see the D1 ledger row.
- [Grid.barriers_admitted](Proofs/GridAdmission.lean) proves §5.9 `Call.RunAdmitted`
  for the mid and trailing calls on every reachable prefix of `Grid.launch`, for any grid
  width. The proxy cursor tracks its issued events across segment and fire steps. Each
  proxy arrives at most once. No pending transfer belongs to either proxy. The trust
  print includes `same_rank_stream_join_order` through team admission, vacuous here
  because both join lists are empty. Admission alone implies neither a fired wait
  nor payload ordering. The two-rank `D1Narrow.admitted_run` client checks admission and
  actual GE 2 waits on the same completed history. No counting edge is added.
- [Sender](Proofs/Sender.lean) evaluates the compiler's sender prefix and per-iteration code with
  `stepStmts`. The frontend's `iterationBindings` derives the loop from the registers.
  `lowerSite` receives the actual registers including source, destination, peer and byte count.
  Inputs are a fixed int32 split matrix and a contiguous BF16 layout. As in the original
  source check, the CTA-wide put takes E-NV16 uniform participation as given.
  For `W = 2`, `M = H = 2`, splits `[[1,2],[2,1]]` and `num_sm = 1,3`, every physical CTA
  lowers successfully. The resulting sender programs give exactly the model launch in each
  case. This specialization evaluates metadata before the S4 run. The later
  [route derivation](Proofs/SenderRoutes.lean) generalizes the operand calculation.
  The launch uses a derived transfer table. No stepwise simulation of the sender's
  `Cursor.prepare` is claimed.
- [CopyGrid](Proofs/CopyGrid.lean) runs the inter-node receive root through the frontend
  cursor for both CTAs on each of these two ranks, with the full 1024×2 mask.
  For either serial order per rank, `agrees_finite` matches the aggregate copy on finite
  BF16 cells. Given slotted S7, `compact` proves compact S7 and preserves the output
  beyond index 5. The [client](../../../../tests/lean/dist/D1CopyGrid.lean) distinguishes
  the compact offset from the slot and detects a missing CTA. This example uses a serial order.
  The later [distributed receiver](Proofs/ReceiveJudgment.lean) allows interleavings.
- [Staging](Proofs/Staging.lean) executes `stageSendSeg` at fixed D1:177 once per rank
  before starting the S4 launch. The input covers `totalSend × H` cells on each rank.
  Both S7 conclusions refer to the original `input_tensor`, with arbitrary initial send data.
  `marker_plan` separately selects the B3(b) handoff to each sender given the corresponding
  `same_rank_current_stream_order`. No host-copy release or acquire is inserted into the
  S4 suffix of this model. Separately, [StagedPrefix.compiled_entry](Proofs/StageOrdered.lean)
  runs the copies and active sender acquires with zeroed staging markers in
  any rank permutation under the sender bounds. It restores the grid PCs,
  with local ordering conditional on B3(b). This prefix stops before the puts.
  The [two-rank client](../../../../tests/lean/dist/D1StagedPrefix.lean)
  checks one 68-step schedule through both S7 results with the aggregate copy.
  The copy and sender run in one history in [Combined.Mixed.execute](Proofs/MixedAll.lean)
  (every finite prefix extends to completion with both layouts). [Combined.Mixed.extend](Proofs/MixedFault.lean)
  excludes faults on every such prefix, [Combined.Mixed.correct](Proofs/MixedJudgment.lean) adds race
  freedom under B3(b) premises, and [Mixed.receiver_correct and Mixed.combined_correct](Proofs/MixedAdmittedCall.lean) add
  §5.9 `Call.RunAdmitted`. Scope: one own-rank call; no physical termination or buffer-reuse claim.
- With the staged memory as the initial state, [Receive.Distributed.execute](Proofs/ReceiveExecution.lean)
  runs the compiled receive CTAs between the two barriers in any serial
  permutation. [Shadow.compiled](Proofs/ReceiveShadowPost.lean) gives both S7
  values and the output frame for every completed interleaving.
  [Shadow.extend](Proofs/ReceiveFault.lean) excludes faults and extends
  every reachable prefix to completion. These worker results require
  a positive SM count, the sender bounds, capacity, fresh middle markers,
  immutable transposed counts, positive tile height R, 0 < H ≤ cols and
  (W·M + R − 1)·H < 2³¹. The DRF result uses the additional B3(b) premises
  of `Shadow.correct` above.
- The [client](../../../../tests/lean/dist/D1Grid.lean) checks two puts sharing a threshold
  of two. On the three-CTA grid, one CTA per rank is idle, stale send data 7 becomes 17, both
  proxy plans and the copy acquire occur in a completed run, and remote and self rows return
  17 and 43. The [owner decision](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1472#issuecomment-7685170940)
  retains the single-call scope. No signed theorem, reach, or trust text changes.

[Mixed.combined_correct](Proofs/MixedAdmittedCall.lean) covers one staged
call with distributed receivers in a single history. For any positive SM count,
the two proxy plans are admitted on all prefixes. Completion, prefix extension
and the output claim use the two local B3(b) handoffs, from staging to the
issuing CTAs and from the middle proxy to the receiving CTAs. The latter still
requires the stream-order premise for each CTA. The signed model gives no
cross-call ordering through the trailing proxy.

[Mixed.host_call](Proofs/MixedHostBounds.lean) specializes this result to
the wrapper's block sizes and the exact staged row count. It checks the
D1:58–66 BF16 operands against the allocations at fixed D1:129–130 and
nonnegative int32. Every rank stages at most M rows in total. For two or more
ranks the padded receive extent already bounds twice a split in elements.
One rank needs a separate byte bound. The [client](../../../../tests/lean/dist/D1HostBounds.lean)
runs four ranks with M = 4, H = 2 and two issuers per rank. Both proxies
fire at count two and the destination changes from 7 to 90. The older
five-rank client exercises the model only. Its 16 staged rows exceed M = 7.
The new checks concern arithmetic and the model. They do not execute the
Python wrapper, inspect tensor storage or establish an overflow on a device.

The [narrow-grid replay](../../../../tests/lean/dist/D1Narrow.lean) has two ranks
and one sender CTA per rank. It starts with cleared private markers and
the separate input staging pass. In the 60-step run, each sender issues
two puts and the second is delivered first. The proxy cannot pass its
threshold after just one delivery. The completed run uses the aggregate
copy and satisfies both S7 layouts. At the 36-step cut, `compiled_at_cut`
also feeds the slotted result to the actual compiled copy CTAs in either
serial order. The tagged client distinguishes twelve inputs from stale
77 and checks the final offsets. This is one schedule, without a
race-freedom or all-prefix progress proof.

### Two-call obstruction at own-rank reach

In the [reuse client](../../../../tests/lean/dist/D1ReuseCut.lean),
`exit_needs_system` shows that an HB path out of a reader's rank
for its global cell would require a CUDA system-scope acquire in the
history. Its presence alone would not suffice. `reuse_gap` completes
the signed two-rank first launch in 78 steps. An extended launch has
that same history prefix and eight more steps through the first peer
delivery of the next call. Both first-call host barriers remain admitted.
Rank 0 reads receive slot 4 at history position 48. The peer delivery at
85 changes 11 to 77. There is no such acquire, no HB from 48 to 85 and
a checked DataRace despite chronological order. This is a counterexample
to deriving that edge from the existing handoffs. It does not run the
whole second call or establish hardware behavior. The existing §5.9
stream-join dependency remains visible in the trust report. No new
assumption or automatic repair is introduced.

### Finding · a receive buffer reused by consecutive calls (#1472)

The pinned [benchmark](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/test/nvidia/test_all_to_all_single_2d.py#L120-L145)
reuses one context. With the defaults, [perf_func](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/profiler_utils.py#L355-L369)
runs five warmups and 100 timed calls. The four adjacent pairs inside
warmup and 99 inside timing have no additional host synchronization
between calls. A local device synchronization separates the loops.
The witness above concerns an internal pair. It changes the payload so
that the two writes can be distinguished. The benchmark repeats one input.

The [host audit](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1472#issuecomment-7685271275)
distinguishes two wrappers. The barrier at pinned D1:185 (fixed D1:184,
unconditional) precedes the receive copy. The pinned upstream wrapper
has no trailing barrier. The repaired wrapper submits a TEAM_WORLD
barrier on the current stream after the copy at fixed D1:204.

The witness includes both repaired barriers. For the local copy read
and the next peer delivery, fixed D1:204 is a barrier the model gives
no ordering edge to under signed §5.9 at `.ownRank`. The checked race
exposes this gap in the model. It does not establish a race in the
repaired source. Only the single call is signed.

## Receiver ceiling candidate (#1936)

The [pinned caller](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/test/nvidia/test_all_to_all_single_2d.py#L120-L128) allocates CUDA `int32` input splits and an output tensor with the same dtype via `zeros_like`. The exchange fills that tensor. The [benchmark](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/test/nvidia/test_all_to_all_single_2d.py#L132-L140) uses CPU lists for its torch reference and passes the original tensors to [forward](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/test/nvidia/test_all_to_all_single_2d.py#L49-L58). The [wrapper](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py#L161-L172) checks lengths without requiring a dtype. It [passes output_splits directly](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py#L186-L204) to the [receiver loads and ceiling division](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_single_2d.py#L95-L112). This establishes an int32 caller. Its random generator draws positive counts strictly below `M // WORLD_SIZE`, so the extreme pair below is synthetic.

[Receive.host_skipped](Proofs/ReceiveHeight.lean) computes the launch shape from H using the six shifts of [Triton's helper](https://github.com/triton-lang/triton/blob/0add68262ab0a2e33b84524346cb27cbb2787356/python/triton/__init__.py#L72-L82) and D1:186–187. At H = 2 the width is 2 and the height is 1024. For W = 2 and MAX_M = 2³¹ − 1023, the [Lean client](../../../../tests/lean/dist/D1ReceiveHeight.lean) checks CTA zero on splits `[count, 0]`.

The [one-device batch](../../../../experiments/interp_gpu/batches/d1-receiver-wrap-001/batch.json) launches the pinned receiver directly on one H800 with the optional barrier disabled. The two-slot test bypasses the wrapper, its default intra-node selection and transport. The [coordinator’s judgment on #2004](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2004#issuecomment-7797975073) confirms the predicted skip for this synthetic split. The [result bundle](https://github.com/VeriInfra-Lab/VeriTile-2/tree/782590b36f18b4176a9f1149e8bc9a13792364c9/results/d1-receiver-wrap-001) records twelve sampled rows per case after synchronization.

| count | Compiled model | H800 observation |
| --- | --- | --- |
| 2³¹ − 1024 | The loop header gives 2097151 iterations. | Row zero changed from (−127, −127) to (1, 2). The expected destinations at the sign boundary and last valid row stayed unchanged. |
| 2³¹ − 1023 | The signed numerator wraps. The bound is −2097152. The CTA finishes with memory unchanged, including output word zero (−127 with source 1). | All twelve samples remained unchanged, including (−127, −127) at row zero. |

The control also shows a separate placement effect. Row 2³⁰ − 1 copied correctly. Rows 2³⁰ and 2³¹ − 1025 retained the sentinel. At the corresponding negative offsets, rows −2³⁰ and −1025 received the values from the source padding at those offsets. This is consistent with signed 32-bit `row × H` wrapping in both views, outside the `ReceiveWhole` address bounds. The [judge](../../../../experiments/interp_gpu/batches/d1-receiver-wrap-001/judge.py) treats these samples as informational. The observation is uncounted and does not change the skip verdict. The hardware evidence covers only the probes in this direct launch.

## Reproduction and scope

From the repository root run:

```bash
python3 -B bench/dist/moe/all_to_all_single_2d/check_sources.py
lake build bench.dist.moe.all_to_all_single_2d.Kernels \
  bench.dist.moe.all_to_all_single_2d.Proofs.Layout \
  bench.dist.moe.all_to_all_single_2d.Proofs.HostBarrier \
  bench.dist.moe.all_to_all_single_2d.Proofs.SourceBridge \
  bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall \
  bench.dist.moe.all_to_all_single_2d.Proofs.TwoCallReuse \
  bench.dist.moe.all_to_all_single_2d.Proofs.Negatives \
  bench.dist.moe.all_to_all_single_2d.Contract \
  tests.lean.dist.D1AllToAllSingle2D tests.lean.dist.D1HostBounds tests.lean.dist.D1Grid tests.lean.dist.D1CopyGrid tests.lean.dist.D1Narrow tests.lean.dist.D1ReuseCut tests.lean.dist.D1ReceiveHeight
python3 -B scripts/check_docs.py
python3 -B scripts/check_counting_edges.py
python3 -B scripts/check_ledger_summary.py
```

`check_sources.py` verifies the pinned SHA-256, checks all compiled roots directly in `Kernels.lean` (`all_to_all_single_2d_kernel`, verbatim `cp_from_recv_buf`, folded `IS_INTRA_NODE=True` `cp_from_recv_buf_intra`, and folded `IS_INTRA_NODE=False` `cp_from_recv_buf_inter`) and their typed `CallSignature` contracts via `scripts/bench/jit_correspondence.py`, checks the barrier prefix and `get_element_at` helper, checks the exact host delta of `all_to_all_single_2d_fixed.py`, and runs five self-checking rejection controls (mutating the compiled send operand, the send payload dtype `bf16` → `fp16`, the compiled verbatim copy body, the compiled inter-node copy body, and dropping the host fix).
