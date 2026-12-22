# Unified Finding Records (DL-58)

<!-- GENERATED FILE — do not edit by hand. Regenerate with: python3 scripts/gen_finding_records.py --generate -->

**Ticket:** [#1708](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1708) (`[limits DL-58]`) · **Machine-readable source:** [`finding_records.json`](finding_records.json) · **Generator:** [`scripts/gen_finding_records.py`](../../scripts/gen_finding_records.py)

This document is the single unified finding-record catalogue covering **36** counted findings from [#1709](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1709) (`DL-60`): **36** findings in the four signed classes in [`TargetLedger.md`](../TargetLedger.md) (`model counterexample`, `undocumented reliance`, `observed failure`, signed through PR #1737; `source-read defect`, signed by the owner, owner list 38 item 4, 2026-12-15 (#1709 step 4)) and **0** pending owner. Every record carries the same schema (`id`, `kernel`, `class`, `class_status`, `pin`, `conflicting_accesses`, `cell`, `schedule`, `theorem_name`, `launch`, `has_negative_theorem`, and `access_line_source`).

- For all **15** findings with a merged Lean negative theorem (12 `model counterexample`, classes `1a` and `1b`, plus 3 `observed failure` also backed by merged Lean negative theorem(s): F04, F05, F06), pinned source lines are derived mechanically by `scripts/gen_finding_records.py` (zero hardcoded source line numbers): for all `1a` findings, `F04`, and `1b` findings with a compiled typed body, device-side statement-to-pinned-line maps are derived from the selected statement in the Lean typed `triton { ... }` body matched structurally via Python AST against the vendored pinned upstream source file; companion host-level sites outside `@triton.jit` kernels (`N1`, `F05`, `F08`) are mapped from the vendored Python host AST (`python_host_ast`), and `F28` (D3 `.plainZero`, where the front end currently refuses the full D3 entry) plus `F31`, `F32`, `F33` (nanoGPT DDP gradient allreduce Q2(b)-excluded methods) are mapped from the vendored pinned Python AST (`python_ast`).
- All **21** findings without a merged negative theorem (`undocumented reliance`, `observed failure` without a negative theorem, and `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15 (#1709 step 4))) are explicitly marked `has_negative_theorem: false` with `theorem_name: none — no negative theorem`, `launch: n/a`, and `schedule: n/a`. Where the pinned file is vendored in this repository, source lines are still derived from its Python AST (or typed body); where the pinned file is unvendored (`reduce_scatter.py`; TileScale `intranode/dispatch.py`), lines are explicitly marked `manual_source_citation`.
- Every cited Lean theorem, launch, and typed-body `def` is located live by content anchor (exact qualified namespace + declaration kind, or unique typed-body `def_name` + AST-matched statement) in its cited `.lean` file, and signed status is read directly from [`FrozenStatements.tsv`](FrozenStatements.tsv). Volatile `.lean` line numbers are omitted from committed artifacts so unrelated edits in cited `.lean` files do not churn the gate.

## What this catalogue does not establish

- **Hand-written selectors, cells, and schedules:** The `selector` naming which typed-body statement is a conflicting access, the `cell`, and the `schedule` are hand-written per finding in `scripts/gen_finding_records.py`; the script derives only the statement-to-pinned-line map.
- **Unchecked theorem statements:** Cited Lean theorem and launch names are verified to exist uniquely under their declared namespaces, but their theorem statements are not parsed or checked against the selected accesses, cell, or schedule.
- **No mechanical link for `1b` findings:** For `1b` findings (`N1`, `N5`, `F05`, `F06`, `F28`, `F07`, `F08`, `F11`, `F31`, `F32`, `F33`), the theorem holds on a hand-written model rather than a front-end compiled launch: for `N1`, `N5`, `F05`, `F06`, `F07`, `F08`, `F11` (where `F11` uses the transcribed fixed consumer), the typed body is a front-end object with no mechanical link between the hand-written model and the typed body; for `F28` (D3 `.plainZero`, where the front end refuses `SourceCases.lean.in` at `Profiler.create`, `#1476`) and `F31`/`F32`/`F33` (nanoGPT DDP gradient allreduce Q2(b)-excluded methods), no compiled Lean typed body of the pinned entry exists yet, so their pinned source lines come from the vendored Python AST with no mechanical link to the hand-written model.
- **No automatic localisation:** Localisation from a refuting run or failed proof to a source line is not automatic.

## Summary

Totals: **36** findings in signed classes (`model counterexample`, `undocumented reliance`, `observed failure`, `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15 (#1709 step 4))) plus **0** pending owner = **36**.

| DL-60 class | Class status | Count | Negative theorem? | In paper bug table? |
| --- | --- | ---: | --- | --- |
| `model counterexample` (`1a`: 3, `1b`: 9) | signed | 12 | yes (all 12) | yes |
| `undocumented reliance` | signed | 15 | no | no (listed separately) |
| `observed failure` | signed | 5 | 3 of 5 (F04, F05, F06; F26, F27 have none) | yes |
| `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15 (#1709 step 4); N6, N2, N3, N7) | signed | 4 | no (on `main`) | no (unless upgraded) |
| **Total** | **36 signed + 0 pending owner = 36** | **36** | **15 with / 21 without** | **17 in bug table** |

### Access-to-line derivation breakdown

| `access_line_source` | Findings | Meaning |
| --- | ---: | --- |
| `manual_source_read` | 4 | External/unvendored upstream source file cited manually from ledger/report (`reduce_scatter.py`; TileScale `intranode/dispatch.py`) |
| `python_ast` | 12 | Kernel sites extracted mechanically from vendored pinned Python AST (no compiled Lean typed body of the pinned entry) |
| `python_ast+python_host_ast` | 2 | Kernel and host sites extracted mechanically from vendored pinned Python AST (no negative theorem) |
| `python_host_ast` | 4 | Host-level sites extracted mechanically from vendored pinned Python AST (no negative theorem) |
| `typed_body_script` | 11 | All listed accesses extracted mechanically from Lean typed `triton { ... }` body -> pinned Python AST |
| `typed_body_script+python_host_ast` | 3 | Device accesses extracted from Lean typed body -> Python AST; host/auxiliary sites extracted from vendored Python AST |

## Index of all 36 findings

| ID | Kernel | Class | Negative theorem | Access-line source | Primary theorem(s) |
| --- | --- | --- | --- | --- | --- |
| [F01](#f01) | K1 producer_consumer_kernel | `model counterexample` (1a; E-CU2) | yes | `typed_body_script` | `original_signal_race`, `original_queue_race` (+4) |
| [F02](#f02) | K2 nvshmem_device_producer_all_gather_2d_put_block_kernel | `model counterexample` (1a; no reading) | yes | `typed_body_script` | `original_twoRank_race`, `original_not_drf` |
| [N1](#n1) | K3/K4 all_gather_push_1d_kernel / all_gather_push_2d_kernel | `model counterexample` (1b; no reading (#1742, cb18ce073)) | yes | `typed_body_script+python_host_ast` | `t03_grid_host_signal_oob`, `k3_host_signal_oob` (+3) |
| [N5](#n5) | K3/K4 all_gather_push_1d_kernel / all_gather_push_2d_kernel | `model counterexample` (1b; no reading (#1742, cb18ce073)) | yes | `typed_body_script` | `t03_underthreaded_pe0_early_return`, `t03_underthreaded_doublebuf_stuck` (+3) |
| [F04](#f04) | K8 _quant_kernel | `observed failure` (t04-fp8-001 (gpu-results 9486970d3; also model counterexample 1a, no reading — memory safety / frame preservation)) | yes | `typed_body_script` | `quant_host_stores_past_out_scale`, `quant_stores_past_out_scale` (+3) |
| [F05](#f05) | K15/K16 barrier_all_intra_node_non_atomic_block / _barrier_all_intra_node_non_atomic_once_block | `observed failure` (t06-fallback-barrier-002 (gpu-results cc6797f30, #2560; forced fallback, A8 not lifted; also model counterexample 1b, no reading, does not depend on A8)) | yes | `typed_body_script+python_host_ast` | `k15_host_n_word_allocation_oob`, `host_extent_client` (+1) |
| [F06](#f06) | D1 all_to_all_single_2d_kernel, cp_from_recv_buf | `observed failure` (moe-a2a-003 (gpu-results 364deb8d5, #2213; also moe-a2a-002, #2014; single machine, two logical nodes, local_world_size = 1; also model counterexample 1b, no reading, arbitrary ShmemReach)) | yes | `typed_body_script` | `missing_trailing_barrier_defects`, `missing_trailing_barrier_witness` (+1) |
| [F28](#f28) | D3 all_to_all_v_2d_inter_node_kernel | `model counterexample` (1b; reach .ownRank under D2) | yes | `python_ast` | `plainZero_ownRank_race_and_not_drf`, `d3_plainZero_ownRank_race_client` |
| [F07](#f07) | D4 moe_reduce_rs kernels | `model counterexample` (1b; D5 (GPU release-only counter ADD vs plain counter reset)) | yes | `typed_body_script` | `original_release_counter_not_drf` |
| [F08](#f08) | D4 moe_reduce_rs kernels | `model counterexample` (1b; no reading, host stream-wait vs flag-zero order) | yes | `typed_body_script+python_host_ast` | `stale_flag_allows_early_scatter` |
| [F09](#f09) | D5 moe_reduce_ar kernels | `model counterexample` (1a; E-CU2 (scaled-down launch)) | yes | `typed_body_script` | `source_missing_grid_barrier_race`, `source_not_drf` |
| [F11](#f11) | D6 allgather_group_gemm kernels | `model counterexample` (1b; no reading, Triton masked-load undefined-lane semantics) | yes | `typed_body_script` | `tail_undef_changes_output` |
| [F31](#f31) | DDP gradient allreduce (allreduce_one_shot_multimem_intra_node_kernel) | `model counterexample` (1b; W1 (plain replica access, arbitrary reach); not auto-selected on two H800s) | yes | `python_ast` | `oneShotMultimem_missing_preBarrier_dataRace`, `oneShotMultimem_missing_preBarrier_not_drf` |
| [F32](#f32) | DDP gradient allreduce (allreduce_two_shot_push_intra_node_kernel) | `model counterexample` (1b; no registered reading (arbitrary reach); not auto-selected on two H800s) | yes | `python_ast` | `twoShot_overlap_dataRace`, `twoShot_overlap_not_drf` (+2) |
| [F33](#f33) | DDP gradient allreduce (allreduce_double_tree_intra_node_kernel) | `model counterexample` (1b; reach .ownRank (D9, E-NV10); not auto-selected on two H800s) | yes | `python_ast` | `doubleTree_ownRank_no_syncEdge`, `doubleTree_ownRank_dataRace` (+1) |
| [F10](#f10) | D5 moe_reduce_ar kernels | `undocumented reliance` (D5) | no | `typed_body_script` | none — no negative theorem |
| [F14](#f14) | K6 all_to_all_kernel | `undocumented reliance` (LIT-c05; D1, D7) | no | `python_ast` | none — no negative theorem |
| [F15](#f15) | K6 all_to_all_kernel | `undocumented reliance` (D1) | no | `python_ast` | none — no negative theorem |
| [F16](#f16) | K6 all_to_all_kernel | `undocumented reliance` (D8, A13) | no | `python_ast` | none — no negative theorem |
| [F17](#f17) | K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel | `undocumented reliance` (LIT-b07, E-NV12) | no | `typed_body_script` | none — no negative theorem |
| [F18](#f18) | K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel | `undocumented reliance` (W2, I6) | no | `python_host_ast` | none — no negative theorem |
| [F19](#f19) | K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel | `undocumented reliance` (NVSHMEM 3.6.5) | no | `python_host_ast` | none — no negative theorem |
| [F20](#f20) | K19 kernel_gemm_rs_producer_persistent | `undocumented reliance` (CUDA memory model) | no | `typed_body_script` | none — no negative theorem |
| [F21](#f21) | K21 add_continuous_kernel | `undocumented reliance` (PrimitiveSources §5.9) | no | `manual_source_read` | none — no negative theorem |
| [F23](#f23) | D2 all_to_all_v_2d_kernel, _v2 and helpers | `undocumented reliance` (E-NV6, D7) | no | `python_ast` | none — no negative theorem |
| [F24](#f24) | D3 all_to_all_v_2d_inter_node_kernel | `undocumented reliance` (LIT-c05; D1, D7) | no | `python_ast` | none — no negative theorem |
| [F25](#f25) | D3 all_to_all_v_2d_inter_node_kernel | `undocumented reliance` (LIT-b07, E-NV12) | no | `python_ast` | none — no negative theorem |
| [F29](#f29) | D3 all_to_all_v_2d_inter_node_kernel | `undocumented reliance` (LIT-b07, E-NV12) | no | `python_ast` | none — no negative theorem |
| [F30](#f30) | D3 all_to_all_v_2d_inter_node_kernel | `undocumented reliance` (LIT-c08, D2) | no | `python_ast` | none — no negative theorem |
| [F34](#f34) | K23 notify_dispatch_main | `undocumented reliance` (LIT-b11, E-TS7, E-TS8, E-TS19, A10) | no | `manual_source_read` | none — no negative theorem |
| [F26](#f26) | K12 kernel_inter_node_p2p_for_same_local_rank | `observed failure` (internode-logical-rs06-001) | no | `python_host_ast` | none — no negative theorem |
| [F27](#f27) | K21 add_continuous_kernel | `observed failure` (t08-path-001 (forced ring)) | no | `manual_source_read` | none — no negative theorem |
| [N6](#n6) | K6 all_to_all_kernel | `source-read defect` (no reading (ONLINE_QUANT_FP8 HIDDEN % 512 vs host % 128)) | no | `python_ast+python_host_ast` | none — no negative theorem |
| [N2](#n2) | K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel | `source-read defect` (N2 (T07 REPORT:16 — Python host call arity/type mismatch)) | no | `python_host_ast` | none — no negative theorem |
| [N3](#n3) | K19 kernel_gemm_rs_producer_persistent | `source-read defect` (N3 (RS:157 — 6-GPU documented launch assertion)) | no | `manual_source_read` | none — no negative theorem |
| [N7](#n7) | D3 all_to_all_v_2d_inter_node_kernel | `source-read defect` (no reading (one CTA: first-hop data push only in the `pid != 0` arm)) | no | `python_ast+python_host_ast` | none — no negative theorem |

F22 (K25/K26 `volatile` offset loads) was withdrawn on #1798 (owner list 40 item 7) and retained as [ML2](ModelLimitations.md#ml2-volatile-offset-loads-in-k25-and-k26). Identifiers are never reused.

---

## Detailed finding records

### F01

- **Kernel:** K1 producer_consumer_kernel
- **Class:** `model counterexample` (1a; E-CU2)
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `typed_body_script`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/01-distributed-notify-wait.py` (vendored: [`bench/dist/tutorials/T01/01-distributed-notify-wait.py`](../../bench/dist/tutorials/T01/01-distributed-notify-wait.py))
- **Conflicting accesses / defect sites:**
  - **Race B writer (PE0 CTA0 sys-release SET on PE1 signal[0])** — `tutorials/01-distributed-notify-wait.py:109-116` [`typed_body_script` · typed body [`producer_consumer_kernel`](../../bench/dist/tutorials/T01/Kernels.lean) (`bench/dist/tutorials/T01/Kernels.lean`)]: `dl.notify (NVSHMEM_SIGNAL_SET, sys release)`
    - Source: ``dl.notify( signal_ptr + queue_offset, peer_rank,  # Notify the signal object on the peer rank signal=queue_repeat * 2 + 1,  # Write a value to the signal sig_op="set",  # Set the value. Another choice is `add` comm_scope= "intra_node",  # This example is intra-node, another choice is `inter_node` )  # This notifies the consumer that the data is ready``
  - **Race B reader (PE1 CTA16 gpu-acquire wait on PE1 signal[0])** — `tutorials/01-distributed-notify-wait.py:126-133` [`typed_body_script` · typed body [`producer_consumer_kernel`](../../bench/dist/tutorials/T01/Kernels.lean) (`bench/dist/tutorials/T01/Kernels.lean`)]: `dl.wait (scope="gpu", semantic="acquire")`
    - Source: `token = dl.wait( signal_ptr + queue_offset,  # The base *Pointer* of signals at the current rank 1,  # The number of signals to wait "gpu",  # The scope of the barrier "acquire",  # The semantic of the wait waitValue=queue_repeat * 2 + 1,  # The value expected )  # This wait ensures that the corresponding position is full`
  - **Race A writer (PE0 CTA0 plain remote store to PE1 queue[0])** — `tutorials/01-distributed-notify-wait.py:102-104` [`typed_body_script` · typed body [`producer_consumer_kernel`](../../bench/dist/tutorials/T01/Kernels.lean) (`bench/dist/tutorials/T01/Kernels.lean`)]: `tl.store (plain)`
    - Source: `tl.store( dl.symm_at(queue_ptr, peer_rank) + queue_offset * BLOCK_SIZE + offs, data)`
  - **Race A reader (PE1 CTA16 plain load from PE1 queue[0])** — `tutorials/01-distributed-notify-wait.py:135` [`typed_body_script` · typed body [`producer_consumer_kernel`](../../bench/dist/tutorials/T01/Kernels.lean) (`bench/dist/tutorials/T01/Kernels.lean`)]: `tl.load (plain)`
    - Source: `data = tl.load(queue_ptr + queue_offset * BLOCK_SIZE + offs)`
- **Cell:** `Race B: ⟨.global 1, "signal", 0⟩ (PE1 signal[0]); Race A: ⟨.global 1, "queue", 0⟩ (PE1 queue[0])`
- **Schedule:** Race B (`runB`, 12 choices): 10 choices of PE0 CTA0 through `sys`-release SET 1 on PE1 `signal[0]` (history index 9), then 2 choices of PE1 CTA16 firing `gpu`-acquire EQ1 wait (history index 11). Race A (`runA`, 13 choices): `runB` plus 1 choice of PE1 CTA16 running its copy segment loading PE1 `queue[0]` (conflicting with PE0 CTA0's plain store at history index 2 vs index 12).
- **Lean theorem(s):**
  - [`VeriTile.Bench.T01.Original.original_signal_race`](../../bench/dist/tutorials/T01/Proofs/OriginalRace.lean) (`theorem` in `bench/dist/tutorials/T01/Proofs/OriginalRace.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T01.Original.original_queue_race`](../../bench/dist/tutorials/T01/Proofs/OriginalRace.lean) (`theorem` in `bench/dist/tutorials/T01/Proofs/OriginalRace.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T01.Original.originalHostLaunch_not_drf`](../../bench/dist/tutorials/T01/Proofs/OriginalRace.lean) (`theorem` in `bench/dist/tutorials/T01/Proofs/OriginalRace.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T01.Original.originalHostLaunch_not_safe`](../../bench/dist/tutorials/T01/Proofs/OriginalRace.lean) (`theorem` in `bench/dist/tutorials/T01/Proofs/OriginalRace.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T01.Negative.original_negative`](../../bench/dist/tutorials/T01/Negative.lean) (`theorem` in `bench/dist/tutorials/T01/Negative.lean`, gate-checked, unsigned)
  - [`VeriTile.Tests.T01OriginalRace.originalHostLaunch_not_detRaceFree`](../../tests/lean/dist/T01OriginalRace.lean) (`theorem` in `tests/lean/dist/T01OriginalRace.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.T01.Original.originalHostLaunch`](../../bench/dist/tutorials/T01/Proofs/OriginalLaunch.lean) (`def` in `bench/dist/tutorials/T01/Proofs/OriginalLaunch.lean`) — originalHostLaunch .eq physicalWriter from hostState (2 ranks x 20 CTAs/rank: 16 producers + 4 consumers, queue_size=32, BLOCK_SIZE=128, num_inputs=2025, EQ wait reading)
- **Notes:** Both Race B (signal) and Race A (queue) stem from E-CU2 (`gpu` wait scope does not cover cross-rank `sys` release). Signed 1b scope theorem `VeriTile.Tests.ScopeCheckTutorial01.original_scope_inconsistent` also checks the hand-transcribed trace. GPU smoke `tutorial01-original-smoke-001` passed 2 repeats without misbehaviour (`explorer-match`, not a refutation of the model race).

### F02

- **Kernel:** K2 nvshmem_device_producer_all_gather_2d_put_block_kernel
- **Class:** `model counterexample` (1a; no reading)
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `typed_body_script`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/02-intra-node-allgather.py` (vendored: [`bench/dist/tutorials/T02/02-intra-node-allgather.py`](../../bench/dist/tutorials/T02/02-intra-node-allgather.py))
- **Conflicting accesses / defect sites:**
  - **Writer (CTA pid=1 self-put delivery plain store to own rank 0 slice)** — `tutorials/02-intra-node-allgather.py:123-131` [`typed_body_script` · typed body [`nvshmem_device_producer_all_gather_2d_put_block_kernel`](../../bench/dist/tutorials/T02/Kernels.lean) (`bench/dist/tutorials/T02/Kernels.lean`)]: `libshmem_device.putmem_signal_block (self-delivery write, peer == local_rank)`
    - Source: `libshmem_device.putmem_signal_block(  # send the segment to the peer and notify the segment is ready remote_tensor_ptr + segment * elem_per_rank, remote_tensor_ptr + segment * elem_per_rank, elem_per_rank * size_per_elem, signal_buffer_ptr + segment, signal_target, libshmem_device.NVSHMEM_SIGNAL_SET, peer, )`
  - **Reader (CTA pid=0 outgoing-put initiate plain snapshot load from own rank 0 slice)** — `tutorials/02-intra-node-allgather.py:123-131` [`typed_body_script` · typed body [`nvshmem_device_producer_all_gather_2d_put_block_kernel`](../../bench/dist/tutorials/T02/Kernels.lean) (`bench/dist/tutorials/T02/Kernels.lean`)]: `libshmem_device.putmem_signal_block (initiate source read, peer != local_rank)`
    - Source: `libshmem_device.putmem_signal_block(  # send the segment to the peer and notify the segment is ready remote_tensor_ptr + segment * elem_per_rank, remote_tensor_ptr + segment * elem_per_rank, elem_per_rank * size_per_elem, signal_buffer_ptr + segment, signal_target, libshmem_device.NVSHMEM_SIGNAL_SET, peer, )`
- **Cell:** `payload 0 0 (⟨.global 0, "remote_tensor_ptr", 0⟩, rank 0 local payload cell 0)`
- **Schedule:** 5-step S4 run on rank 0 (`original_twoRank_race`): open CTA 1 (`actor 1`), open CTA 0 (`actor 0`), CTA 1 initiates self-put (`submit 1`), deliver CTA 1's self-put writing `payload 0 0` (history index 3), CTA 0 initiates outgoing put snapshotting `payload 0 0` (history index 4). No HB edge orders index 3 before index 4.
- **Lean theorem(s):**
  - [`VeriTile.Bench.T02.RouteB.Dispatch.original_twoRank_race`](../../bench/dist/tutorials/T02/OriginalRace.lean) (`theorem` in `bench/dist/tutorials/T02/OriginalRace.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T02.RouteB.Dispatch.original_not_drf`](../../bench/dist/tutorials/T02/OriginalRace.lean) (`theorem` in `bench/dist/tutorials/T02/OriginalRace.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.T02.RouteB.Dispatch.launch`](../../bench/dist/tutorials/T02/Dispatch.lean) (`def` in `bench/dist/tutorials/T02/Dispatch.lean`) — Dispatch.launch 2 1 2 w (2 ranks, elem_per_rank=1 [width 1], original dispatch bound DISPATCH_BLOCK_NUM=2, arbitrary CellWrites w and DistState mem)
- **Notes:** Host passes `DISPATCH_BLOCK_NUM=world_size` (`T02:196-205`), so CTA `pid = world_size - 1` computes `peer = local_rank` (`original_last_peer`) and overwrites its own rank's slice concurrently with outgoing peer puts. Lean counterexample is proved for 2 ranks at width 1; larger sizes are the report's address-level argument.

### N1

- **Kernel:** K3/K4 all_gather_push_1d_kernel / all_gather_push_2d_kernel
- **Class:** `model counterexample` (1b; no reading (#1742, cb18ce073))
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `typed_body_script+python_host_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/03-inter-node-allgather.py` (vendored: [`bench/dist/tutorials/T03/03-inter-node-allgather.py`](../../bench/dist/tutorials/T03/03-inter-node-allgather.py))
- **Conflicting accesses / defect sites:**
  - **Host `(1,)` signal buffer allocation (out of bounds for `WORLD_SIZE >= 2` words)** — `tutorials/03-inter-node-allgather.py:277` [`python_host_ast`]: `nvshmem_create_tensor((1, ), NVSHMEM_SIGNAL_DTYPE)`
    - Source: `nvshmem_create_tensor((1, ), NVSHMEM_SIGNAL_DTYPE) for _ in range(2)`
  - **K3 device wait indexing `symm_flag + peer` for `peer < WORLD_SIZE`** — `tutorials/03-inter-node-allgather.py:72-76` [`typed_body_script` · typed body [`all_gather_push_1d_kernel`](../../bench/dist/tutorials/T03/SourceCases.lean) (`bench/dist/tutorials/T03/SourceCases.lean`)]: `libshmem_device.signal_wait_until(symm_flag + peer, NVSHMEM_CMP_EQ, signal_value)`
    - Source: `libshmem_device.signal_wait_until( symm_flag + peer, libshmem_device.NVSHMEM_CMP_EQ, signal_value, )`
  - **K4 device wait indexing `symm_flag + thread_idx` for `thread_idx < WORLD_SIZE`** — `tutorials/03-inter-node-allgather.py:150-154` [`typed_body_script` · typed body [`all_gather_push_2d_kernel`](../../bench/dist/tutorials/T03/SourceCases.lean) (`bench/dist/tutorials/T03/SourceCases.lean`)]: `libshmem_device.signal_wait_until(symm_flag + thread_idx, NVSHMEM_CMP_EQ, signal_value)`
    - Source: `libshmem_device.signal_wait_until( symm_flag + thread_idx, libshmem_device.NVSHMEM_CMP_EQ, signal_value, )`
- **Cell:** ``word 0 p (`symm_flag[peer]` for `peer = rank (src p) >= 1` past `hostSignalAllocWords = 1`, 8 bytes for one `int64` word)``
- **Schedule:** Every complete run of `RoundOrder.Grid.launch n l 1 k4 width threads reach w` (`WORLD_SIZE = n * l >= 2`, `n * l <= threads`, both K3 and K4) emits an OOB `.initiate` and peer `pollEv` on `symm_flag[peer]` for every `rank (src p) >= 1` (`t03_grid_host_signal_oob`, failing `checkedSignalEvent 1` and passing `checkedSignalEvent (n * l)`). The same all-completions OOB and positive-contrast result holds on signed 4-rank `K3Grid.k3Launch` (`k3_host_signal_oob`), `K4Grid.k4Launch` (`k4_host_signal_oob`), and on the verbatim `SourceCases` bodies (`t03_source_host_signal_oob`).
- **Lean theorem(s):**
  - [`VeriTile.Bench.T03.HostFindings.t03_grid_host_signal_oob`](../../bench/dist/tutorials/T03/Proofs/HostFindings.lean) (`theorem` in `bench/dist/tutorials/T03/Proofs/HostFindings.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T03.HostFindings.k3_host_signal_oob`](../../bench/dist/tutorials/T03/Proofs/HostFindings.lean) (`theorem` in `bench/dist/tutorials/T03/Proofs/HostFindings.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T03.HostFindings.k4_host_signal_oob`](../../bench/dist/tutorials/T03/Proofs/HostFindings.lean) (`theorem` in `bench/dist/tutorials/T03/Proofs/HostFindings.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T03.HostFindings.t03_source_host_signal_oob`](../../bench/dist/tutorials/T03/Proofs/HostFindings.lean) (`theorem` in `bench/dist/tutorials/T03/Proofs/HostFindings.lean`, gate-checked, unsigned)
  - [`VeriTile.Tests.T03HostFindings.t03_n1_host_1word_allocation_oob`](../../tests/lean/dist/T03HostFindings.lean) (`theorem` in `tests/lean/dist/T03HostFindings.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.T03.RoundOrder.Grid.launch`](../../bench/dist/tutorials/T03/Proofs/HostOverlapLaunch.lean) (`def` in `bench/dist/tutorials/T03/Proofs/HostOverlapLaunch.lean`) — RoundOrder.Grid.launch n l 1 k4 width threads reach w (hand-written 1b grid model, WORLD_SIZE = n * l >= 2, hostSignalAllocWords = 1 vs WORLD_SIZE; plus signed 4-rank K3Grid.k3Launch, K4Grid.k4Launch, and verbatim SourceCases bodies)
- **Notes:** Shared finding on K3/K4 (deduplicated across rows), upgraded to `model counterexample` (1b) by PR #1742 (`cb18ce073`; `#print_trust_assumptions: none`, unsigned). Classed `1b` because `t03_grid_host_signal_oob` runs on the hand-written `RoundOrder.Grid.launch` model and the pinned host `(1,)` allocation (`T03:277`) is hand-bound as `hostSignalAllocWords = 1` rather than extracted from Python by the front end; while `t03_source_host_signal_oob` checks the verbatim `SourceCases` typed bodies directly, there is no mechanical link between the hand-written `RoundOrder.Grid.launch` model and the typed bodies. Model-level result only; not a hardware observation.

### N5

- **Kernel:** K3/K4 all_gather_push_1d_kernel / all_gather_push_2d_kernel
- **Class:** `model counterexample` (1b; no reading (#1742, cb18ce073))
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `typed_body_script`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/03-inter-node-allgather.py` (vendored: [`bench/dist/tutorials/T03/03-inter-node-allgather.py`](../../bench/dist/tutorials/T03/03-inter-node-allgather.py))
- **Conflicting accesses / defect sites:**
  - **K3 waiting CTA guard (`peer = thread_idx`; only threads `< num_threads` wait, skipping peers `>= 128` at `num_warps=4`)** — `tutorials/03-inter-node-allgather.py:69-76` [`typed_body_script` · typed body [`all_gather_push_1d_kernel`](../../bench/dist/tutorials/T03/SourceCases.lean) (`bench/dist/tutorials/T03/SourceCases.lean`)]: `if peer < WORLD_SIZE and peer != rank: libshmem_device.signal_wait_until(...)`
    - Source: ``if peer < WORLD_SIZE and peer != rank: # rank `peer` is responsible for putmem segment `peer`. # wait for rank `peer` putmem done, then quit the kernel libshmem_device.signal_wait_until( symm_flag + peer, libshmem_device.NVSHMEM_CMP_EQ, signal_value, )``
  - **K4 waiting CTA guard (only threads `< num_threads` wait, skipping peers `>= 1024` at `num_warps=32`)** — `tutorials/03-inter-node-allgather.py:149-154` [`typed_body_script` · typed body [`all_gather_push_2d_kernel`](../../bench/dist/tutorials/T03/SourceCases.lean) (`bench/dist/tutorials/T03/SourceCases.lean`)]: `if thread_idx < WORLD_SIZE and thread_idx != rank: libshmem_device.signal_wait_until(...)`
    - Source: `if thread_idx < WORLD_SIZE and thread_idx != rank: libshmem_device.signal_wait_until( symm_flag + thread_idx, libshmem_device.NVSHMEM_CMP_EQ, signal_value, )`
- **Cell:** ``addr width 0 pe0 pe2 i (PE 0 output slice for PE 2, left stale) and word 0 p02 (PE 2 `flag0[0]` overwritten with `SET 14` while PE 2 Call 0 lane 0 is parked at `EQ 12`)``
- **Schedule:** On scaled-down `RoundOrder.Grid.launch` (`WORLD_SIZE = 3`, `threads = 2 < WORLD_SIZE`, both K3 `[n=1, l=3]` and K4 `[n=3, l=1]`): PE 0 returns early with stale output; PE 2 stalls. (1) Single round (`rounds = 1`): PE 0's self CTA skips peer 2 (`>= threads`), so `t03_underthreaded_pe0_early_return` exhibits a complete run where PE 0 returns early with stale pre-kernel data in PE 2's slice, violating `RoundOrder.Grid.Result 1 x f`. (2) Three double-buffered rounds (`rounds = 3`): PE 0 and PE 1 retire Calls 0 and 1 without awaiting PE 2, so PE 0 laps PE 2 by two calls and writes Call 2's `SET 14` onto PE 2's `flag0[0]` slot while PE 2's Call 0 lane 0 is parked at `EQ 12`; `t03_underthreaded_doublebuf_stuck` proves every continuation leaves PE 2 permanently blocked (`¬ Complete`), yielding `t03_underthreaded_not_canCompleteFromEveryPrefix`.
- **Lean theorem(s):**
  - [`VeriTile.Bench.T03.HostFindings.t03_underthreaded_pe0_early_return`](../../bench/dist/tutorials/T03/Proofs/HostFindings.lean) (`theorem` in `bench/dist/tutorials/T03/Proofs/HostFindings.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T03.HostFindings.t03_underthreaded_doublebuf_stuck`](../../bench/dist/tutorials/T03/Proofs/HostFindings.lean) (`theorem` in `bench/dist/tutorials/T03/Proofs/HostFindings.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T03.HostFindings.t03_underthreaded_not_canCompleteFromEveryPrefix`](../../bench/dist/tutorials/T03/Proofs/HostFindings.lean) (`theorem` in `bench/dist/tutorials/T03/Proofs/HostFindings.lean`, gate-checked, unsigned)
  - [`VeriTile.Tests.T03HostFindings.t03_n5a_underthreaded_pe0_early_return_stale`](../../tests/lean/dist/T03HostFindings.lean) (`theorem` in `tests/lean/dist/T03HostFindings.lean`, gate-checked, unsigned)
  - [`VeriTile.Tests.T03HostFindings.t03_n5b_underthreaded_doublebuf_permanent_stuck`](../../tests/lean/dist/T03HostFindings.lean) (`theorem` in `tests/lean/dist/T03HostFindings.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.T03.RoundOrder.Grid.launch`](../../bench/dist/tutorials/T03/Proofs/HostOverlapLaunch.lean) (`def` in `bench/dist/tutorials/T03/Proofs/HostOverlapLaunch.lean`) — RoundOrder.Grid.launch n l rounds k4 width 2 reach w (hand-written 1b scaled-down grid model: WORLD_SIZE = 3 [K3: n=1, l=3; K4: n=3, l=1], threads = 2 < WORLD_SIZE; rounds = 1 for PE 0 early return with stale output, rounds = 3 double-buffered for PE 2 permanent stall)
- **Notes:** Shared finding on K3/K4 (deduplicated across rows), upgraded to `model counterexample` (1b) by PR #1742 (`cb18ce073`; `#print_trust_assumptions: none`, unsigned): PE 0 returns early with stale output; PE 2 stalls. Classed `1b` because the violating runs execute on the scaled-down hand-written `RoundOrder.Grid.launch` model (`WORLD_SIZE = 3, threads = 2`), whereas the access-to-line map is extracted from the verbatim front-end typed bodies `all_gather_push_1d_kernel` and `all_gather_push_2d_kernel` in `bench/dist/tutorials/T03/SourceCases.lean`, with no mechanical link between the hand-written model and the typed bodies. At pinned warp counts (`threads = 128` for K3, `1024` for K4), reaching `WORLD_SIZE > threads` requires `WORLD_SIZE >= 129` (K3) or `>= 1025` (K4), where only the arithmetic coverage bound `T03Overlap.off_roster` is proved, not a run. Model-level result only; not a hardware observation.

### F04

- **Kernel:** K8 _quant_kernel
- **Class:** `observed failure` (t04-fp8-001 (gpu-results 9486970d3; also model counterexample 1a, no reading — memory safety / frame preservation))
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `typed_body_script`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/04-deepseek-infer-all2all.py` (vendored: [`bench/dist/tutorials/T04/04-deepseek-infer-all2all.py`](../../bench/dist/tutorials/T04/04-deepseek-infer-all2all.py))
- **Conflicting accesses / defect sites:**
  - **Defect mask site (scale_mask omits `off_m[:, None] < m` row bound)** — `tutorials/04-deepseek-infer-all2all.py:357` [`typed_body_script` · typed body [`_quant_kernel`](../../bench/dist/tutorials/T04/QuantKernels.lean) (`bench/dist/tutorials/T04/QuantKernels.lean`)]: `scale_mask assignment`
    - Source: `scale_mask = tl.arange(0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i`
  - **Faulting OOB store (writes scale rows `m .. cdiv(m, BM)*BM - 1` past `out_scale`)** — `tutorials/04-deepseek-infer-all2all.py:366-368` [`typed_body_script` · typed body [`_quant_kernel`](../../bench/dist/tutorials/T04/QuantKernels.lean) (`bench/dist/tutorials/T04/QuantKernels.lean`)]: `tl.store (out_scale_ptrs, mask=scale_mask)`
    - Source: `tl.store(out_scale_ptrs, tl.reshape(scale, (BM, UNROLL_FACTOR)), mask=scale_mask)`
- **Cell:** ``⟨.global rank, outScale, m * (N / G)⟩ (host launch BM=16, G=128: `out_scale[m * (N / 128)]`, first cell past m-row allocation)``
- **Schedule:** Any complete run of `quantPinnedLaunch` when `m % BM != 0` and `0 < G <= N` (`m <= gridSize * BM`): launched program `pid = m / BM < cdiv(m, BM)` executes iteration `i = 0` and writes the exterior cell `out_scale[m * (N / G)]`, clobbering any non-`.real` sentinel (`quant_pinned_launch_clobbers_oob`) and refuting `ImplementsAll` (`quant_pinned_launch_not_implementsAll`).
- **Lean theorem(s):**
  - [`VeriTile.Bench.T04.Proofs.QuantSafety.quant_host_stores_past_out_scale`](../../bench/dist/tutorials/T04/Proofs/QuantSafety.lean) (`theorem` in `bench/dist/tutorials/T04/Proofs/QuantSafety.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T04.Proofs.QuantSafety.quant_stores_past_out_scale`](../../bench/dist/tutorials/T04/Proofs/QuantSafety.lean) (`theorem` in `bench/dist/tutorials/T04/Proofs/QuantSafety.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T04.Proofs.QuantSafety.quant_not_memory_safe`](../../bench/dist/tutorials/T04/Proofs/QuantSafety.lean) (`theorem` in `bench/dist/tutorials/T04/Proofs/QuantSafety.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T04.Proofs.QuantFinalMemory.quant_pinned_launch_clobbers_oob`](../../bench/dist/tutorials/T04/Proofs/QuantFinalMemory.lean) (`theorem` in `bench/dist/tutorials/T04/Proofs/QuantFinalMemory.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T04.Proofs.QuantFinalMemory.quant_pinned_launch_not_implementsAll`](../../bench/dist/tutorials/T04/Proofs/QuantFinalMemory.lean) (`theorem` in `bench/dist/tutorials/T04/Proofs/QuantFinalMemory.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.T04.Proofs.QuantFinalMemory.quantPinnedLaunch`](../../bench/dist/tutorials/T04/Proofs/QuantFinalMemory.lean) (`def` in `bench/dist/tutorials/T04/Proofs/QuantFinalMemory.lean`) — quantPinnedLaunch out outScale t N G BM rank gridSize symm reach w (and host launch BM=16, FP8_GSIZE=128, grid=cdiv(m, 16)) for any m % BM != 0, 0 < G <= N
- **Notes:** Observed on GPU in `t04-fp8-001` (#2068, `gpu-results` commit `9486970d3`, 2x H800 PCIe `sm_90`, 3 repeats x 3 rounds): at `m = 18` (`N = 512`), `t04_fp8/original/boundary` returned `mismatch` (`guard_overwritten`, `overwritten_as_modeled`) with guard rows 0-13 (56 of 64 guard cells, starting at `out_scale[72]`) overwritten to `0.0` on both ranks while rows 14-15 stayed `999.0`, and repaired `04-deepseek-infer-all2all-fixed.py` passed bit-exact with all 64 guard cells untouched. Under #1709, the finding takes the strongest class (`observed failure`) while retaining its 1a merged Lean negative theorems alongside the hardware evidence. Non-race out-of-bounds write defect (no pair of racing CTAs; the single program `pid = m / BM` writes outside `out_scale`). The store lands in a harness-allocated guard region (no claim of live-data corruption under the upstream host's own allocation); tutorial default call site (`T04:629-630`) uses `m = 64` (a multiple of 16), masking the defect.

### F05

- **Kernel:** K15/K16 barrier_all_intra_node_non_atomic_block / _barrier_all_intra_node_non_atomic_once_block
- **Class:** `observed failure` (t06-fallback-barrier-002 (gpu-results cc6797f30, #2560; forced fallback, A8 not lifted; also model counterexample 1b, no reading, does not depend on A8))
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `typed_body_script+python_host_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/common_ops.py` (vendored: [`bench/dist/tutorials/T06/common_ops_fallback.py`](../../bench/dist/tutorials/T06/common_ops_fallback.py))
- **Conflicting accesses / defect sites:**
  - **Host allocation (allocates only `n = num_local_ranks` int32 words instead of `2 * n`)** — `python/triton_dist/kernels/nvidia/common_ops.py:241` [`python_host_ast`]: `nvshmem_create_tensor((self.num_local_ranks, ), torch.int32)`
    - Source: `self.symm_barrier = nvshmem_create_tensor((self.num_local_ranks, ), torch.int32)`
  - **Bank-1 dispatch (K15 second call advances flag base by `num_ranks` to `[n, 2n)`)** — `python/triton_dist/kernels/nvidia/common_ops.py:196` [`python_ast`]: `_barrier_all_intra_node_non_atomic_once_block(..., symm_flags + num_ranks, ...)`
    - Source: `_barrier_all_intra_node_non_atomic_once_block(local_rank, rank, num_ranks, symm_flags + num_ranks, target_value)`
  - **Faulting bank-1 store (K16 remote release store at offset `num_ranks + local_rank >= n`)** — `python/triton_dist/kernels/nvidia/common_ops.py:177` [`typed_body_script` · typed body [`k15Body`](../../tests/lean/dist/TritonDistRegions.lean) (`tests/lean/dist/TritonDistRegions.lean`)]: `st(remote_ptr, target_value, scope="sys", semantic="release")`
    - Source: `st(remote_ptr, target_value, scope="sys", semantic="release")`
  - **Faulting bank-1 load (K16 local acquire spin at offset `num_ranks + thread_idx >= n`)** — `python/triton_dist/kernels/nvidia/common_ops.py:178-179` [`typed_body_script` · typed body [`k15Body`](../../tests/lean/dist/TritonDistRegions.lean) (`tests/lean/dist/TritonDistRegions.lean`)]: `while ld(symm_flags + thread_idx, scope="sys", semantic="acquire") != target_value`
    - Source: `while ld(symm_flags + thread_idx, scope="sys", semantic="acquire") != target_value: pass`
- **Cell:** `⟨.global 2, "flag", 3⟩ (bank-1 write, offset 3 >= 2) and ⟨.global 3, "flag", 2⟩ (bank-1 read, offset 2 >= 2) under n=2 host allocation`
- **Schedule:** Every complete S4 run of `k15CursorLaunch putCellWrites` from `k15ZeroInit` reaches round-2 bank-1 events at indices 4 and 5 (failing `checkedWord 2` with `pointer outside allocation` / `access outside allocation`, passing `checkedWord 4`), matching `Fallback.sourceLane 1 0` projection (`host_extent_client`).
- **Lean theorem(s):**
  - [`VeriTile.Tests.Tutorial06FallbackBarrier.k15_host_n_word_allocation_oob`](../../tests/lean/dist/Tutorial06FallbackBarrier.lean) (`theorem` in `tests/lean/dist/Tutorial06FallbackBarrier.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T06.Fallback.host_extent_client`](../../bench/dist/tutorials/T06/Proofs/Fallback.lean) (`theorem` in `bench/dist/tutorials/T06/Proofs/Fallback.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.T06.Proofs.FallbackBarrier.k15Round_bank1_oob_host_n`](../../bench/dist/tutorials/T06/Proofs/FallbackBarrier.lean) (`theorem` in `bench/dist/tutorials/T06/Proofs/FallbackBarrier.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Tests.K15CursorLaunch.k15CursorLaunch`](../../tests/lean/dist/K15CursorLaunch.lean) (`def` in `tests/lean/dist/K15CursorLaunch.lean`) — k15CursorLaunch putCellWrites (2 ranks x 1 CTA/rank x 2 active lanes/CTA, local_world_size=2, host n=2 vs required 2n=4 words; plus 4-PE node-1 projection Fallback.sourceLane 1 0)
- **Notes:** Paired finding shared by K15 and K16 (deduplicated across rows). The negative theorems execute on the 1b hand-written models/launches (`k15CursorLaunch`, `Fallback.sourceLane`, `k15Round_bank1_oob_host_n`), whereas the device access-to-line map is extracted from the front-end typed body `k15Body` (which inlines K16 twice) in `tests/lean/dist/TritonDistRegions.lean`, with no mechanical link between the hand-written model and the typed body. Host `n`-word allocation comes from `BarrierAllContext.__init__` in `common_ops.py` (invoked by T06 at `T06:223,344`). Does not depend on A8. Observed on GPU in `t06-fallback-barrier-002` (#2560 comment 7935454506, `gpu-results` commit `cc6797f30`, 2x H800 `sm_90`, one node, 10 repeats x 2 ranks): the `n`-word repro overwrote guard words 0-1 as modelled on both ranks in every repeat, and the `2n`-word control left all guard words intact. Under #1709 (owner list 74 item 1), the finding takes the strongest class (`observed failure`) while retaining its 1b merged Lean negative theorems. Boundaries: the fallback path is forced by the test harness, since native P2P atomics are available on this machine; the out-of-bounds write lands inside the test's guard buffer, and there is no claim of heap corruption; A8 is not lifted.

### F06

- **Kernel:** D1 all_to_all_single_2d_kernel, cp_from_recv_buf
- **Class:** `observed failure` (moe-a2a-003 (gpu-results 364deb8d5, #2213; also moe-a2a-002, #2014; single machine, two logical nodes, local_world_size = 1; also model counterexample 1b, no reading, arbitrary ShmemReach))
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `typed_body_script`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/all_to_all_single_2d.py` (vendored: [`bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py`](../../bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py))
- **Conflicting accesses / defect sites:**
  - **Call-2 writer (rank 0 NBI put delivery overwrites rank 1 `recv_buf[0]` with Call-2 value 40)** — `python/triton_dist/kernels/nvidia/all_to_all_single_2d.py:67-72` [`typed_body_script` · typed body [`all_to_all_single_2d_kernel`](../../bench/dist/moe/all_to_all_single_2d/Kernels.lean) (`bench/dist/moe/all_to_all_single_2d/Kernels.lean`)]: `libshmem_device.putmem_nbi_block (delivery write)`
    - Source: `libshmem_device.putmem_nbi_block( dst_ptr, src_ptr, data_size, tgt_rank, )`
  - **Call-1 reader (rank 1 `cp_from_recv_buf` plain load from `recv_buf[0]` before Call 2 is fenced)** — `python/triton_dist/kernels/nvidia/all_to_all_single_2d.py:107-109` [`typed_body_script` · typed body [`cp_from_recv_buf`](../../bench/dist/moe/all_to_all_single_2d/Kernels.lean) (`bench/dist/moe/all_to_all_single_2d/Kernels.lean`)]: `tl.load (plain load from recv_buf_ptr)`
    - Source: `data = tl.load( recv_buf_ptr + pid * MAX_M * HIDDEN_DIM + bid * BLOCK_SIZE_M * HIDDEN_DIM + offset_m[:, None] * HIDDEN_DIM + offset[None, :], mask=mask[None, :] & (bid * BLOCK_SIZE_M + offset_m[:, None] < n_row))`
- **Cell:** `recvAddr r1 0 (⟨.global 1, "recv_buf", 0⟩, rank 1 receive buffer slot for rank 0)`
- **Schedule:** Complete S4 two-call run of `Negatives.NoTrail.launch reach w` from `Negatives.negInit` keeping both mid-call barriers and omitting the trailing barrier between Call 1 and Call 2: rank 0 enters Call 2 and delivers value `40` into rank 1's `recv_buf[0]` before rank 1 runs Call-1 `cp_from_recv_buf`, causing both a `DataRace` (`¬ DRF`) and corrupted Call-1 output `output1[r1, 0, 0] = 40 != 20` (`¬ AllToAllV`).
- **Lean theorem(s):**
  - [`VeriTile.Bench.MoeAllToAllSingle2D.missing_trailing_barrier_defects`](../../bench/dist/moe/all_to_all_single_2d/Contract.lean) (`theorem` in `bench/dist/moe/all_to_all_single_2d/Contract.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.MoeAllToAllSingle2D.Negatives.NoTrail.missing_trailing_barrier_witness`](../../bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean) (`theorem` in `bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.MoeAllToAllSingle2D.Negatives.NoTrail.missing_trailing_barrier_not_drf`](../../bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean) (`theorem` in `bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.MoeAllToAllSingle2D.Negatives.NoTrail.launch`](../../bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean) (`def` in `bench/dist/moe/all_to_all_single_2d/Proofs/Negatives.lean`) — Negatives.NoTrail.launch reach w (hand-written 2-rank model W=2, M=1, H=1, two consecutive calls with mid-call barriers kept and trailing barrier omitted, arbitrary reach and CellWrites)
- **Notes:** The theorem executes on the 1b hand-written 2-rank model (`NoTrail.launch`), while the access-to-line map is extracted from the complete verbatim front-end typed bodies `all_to_all_single_2d_kernel` and `cp_from_recv_buf` in `bench/dist/moe/all_to_all_single_2d/Kernels.lean`, with no mechanical link between the hand-written model and the typed bodies. Observed on GPU in `moe-a2a-003` (#2213 comment 7855576256, `gpu-results` commit `364deb8d5`, 2x H800 `sm_90`): on a single machine with two logical nodes (`local_world_size = 1`, `IS_INTRA_NODE=False`, NVSHMEM P2P), the unmodified original returned round-0 output holding the peer's round-1 data in 20/20 repeats (`moe-a2a-002`, #2014: 6/6), and the original plus only the trailing barrier in 0/20; the default one-node path passed. No physical multi-node run. Under #1709 (owner list 74 item 3e), the finding takes the strongest class (`observed failure`) while retaining its 1b merged Lean negative theorems.

### F28

- **Kernel:** D3 all_to_all_v_2d_inter_node_kernel
- **Class:** `model counterexample` (1b; reach .ownRank under D2)
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py` (vendored: [`bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py`](../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py))
- **Conflicting accesses / defect sites:**
  - **Writer (CTA 0 plain `tl.store` zeroing `signal_pad`, including `intra_barrier_signal = signal_pad + 1 + nnodes`)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:139` [`python_ast`]: `tl.store(signal_pad + offs, 0) (plain)`
    - Source: `tl.store(signal_pad + offs, 0)`
  - **Opening PE barrier (at `reach = .ownRank` under D2, cannot cross-order `d`'s local plain store to peer `s`'s remote K11 CAS)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:142` [`python_ast`]: `libshmem_device.barrier_all_block()`
    - Source: `libshmem_device.barrier_all_block()`
  - **Conflicting K11 reader/CAS (same-node peer `s != d` `.atomic .sys .relaxed` CAS on `flagCell d lp`)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:272` [`python_ast`]: `barrier_all_intra_node_atomic_cas_block(local_rank, rank, local_world_size, intra_barrier_signal)`
    - Source: `barrier_all_intra_node_atomic_cas_block(local_rank, rank, local_world_size, intra_barrier_signal)`
- **Cell:** ``g.flagCell d lp (rank `d = 0` intra-node K11 flag slot for same-node peer `s = 1`, `lp = g.localRankOf s`, in `intra_barrier_signal = signal_pad + 1 + nnodes`)``
- **Schedule:** On hand-written CTA-0 `d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank g K w` (`2 <= g.localWorldSize`, `1 <= K`): all ranks execute PC 0 (`plainZeroFlagsSeg`, emitting `.plain` store to `g.flagCell d lp` at history index `i`) and PC 1 (`peBarCounter` opening PE barrier); same-node peer `s = 1` then issues its K11 `.atomic .sys .relaxed` `sendCas` load on `g.flagCell d lp` at history index `j > i`. Because `¬ Mode.AtomicFor x.owner y.owner .plain (.atomic .sys .relaxed)` and at `reach = .ownRank` (D2) the `.shmem` PE barrier cannot cross-order `d`'s cell to `s`, `¬ HB l f.history (g.flagCell d lp) i j`, yielding `DataRace`, `¬ DRF`, `¬ Safe`, and `∀ Post, ¬ ImplementsAll`.
- **Lean theorem(s):**
  - [`VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuseOwnRank.plainZero_ownRank_race_and_not_drf`](../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/K11FlagReuseOwnRank.lean) (`theorem` in `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/K11FlagReuseOwnRank.lean`, gate-checked, unsigned)
  - [`VeriTile.Tests.D3K11FlagReuseOwnRank.d3_plainZero_ownRank_race_client`](../../tests/lean/dist/D3K11FlagReuseOwnRank.lean) (`theorem` in `tests/lean/dist/D3K11FlagReuseOwnRank.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.MoeAllToAllInterNode.K11FlagReuseOwnRank.d3ReuseOwnRankLaunch`](../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/K11FlagReuseOwnRank.lean) (`def` in `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/Proofs/K11FlagReuseOwnRank.lean`) — d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank g K w (hand-written 1b CTA-0 K11 flag-reuse launch, 2 <= localWorldSize, 1 <= K, reach = .ownRank under D2; concrete 4-PE 2x2 client on geom2x2, K = 2, dirtyInit4pe)
- **Notes:** Classed `1b` (`#print_trust_assumptions: none`, unsigned): `plainZero_ownRank_race_and_not_drf` and `d3_plainZero_ownRank_race_client` execute on the hand-written CTA-0 model `d3ReuseOwnRankLaunch .plainZero Bool.true .ownRank`. Because the front end currently refuses the full pinned D3 entry (`SourceCases.lean.in` stops at `Profiler.create`, #1476), no compiled Lean typed body of the pinned D3 entry exists yet; the pinned source lines (`D3:139`, `D3:142`, `D3:272`) are extracted mechanically from the vendored pinned Python AST (`python_ast`) with no mechanical link to the hand-written model. Depends on `reach = .ownRank` under D2; not a hardware observation.

### F07

- **Kernel:** D4 moe_reduce_rs kernels
- **Class:** `model counterexample` (1b; D5 (GPU release-only counter ADD vs plain counter reset))
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `typed_body_script`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/moe_reduce_rs.py` (vendored: [`bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py`](../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py))
- **Conflicting accesses / defect sites:**
  - **Earlier producer CTA (`prod 0 0 0`) release-only atomic counter increment (non-persistent producer; identical pattern in persistent producer at line 324)** — `python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243` [`typed_body_script` · typed body [`nonPersistentPublish`](../../bench/dist/moe/moe_reduce_rs/Kernels.lean) (`bench/dist/moe/moe_reduce_rs/Kernels.lean`)]: `atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")`
    - Source: `count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")`
  - **Last producer CTA (`prod 0 0 1`) plain counter reset store (non-persistent producer; identical pattern in persistent producer at line 327)** — `python/triton_dist/kernels/nvidia/moe_reduce_rs.py:246` [`typed_body_script` · typed body [`nonPersistentPublish`](../../bench/dist/moe/moe_reduce_rs/Kernels.lean) (`bench/dist/moe/moe_reduce_rs/Kernels.lean`)]: `tl.store(counter_ptr + group_id, 0) (plain)`
    - Source: `tl.store(counter_ptr + group_id, 0)  # reset counter`
- **Cell:** `cntAddr 0 0 (⟨.global 0, "counter", 0⟩, rank 0 group 0 tile-completion counter)`
- **Schedule:** 7-step S4 run of `launch Bool.false reach w vals` from any `ClearedD4Flags s0`: `prod 0 0 0` stores GEMM tile (idx 0) and fires `.atomic .gpu .release` `atomic_add` returning `0` (idx 1); `prod 0 0 1` stores GEMM tile (idx 2), fires `.atomic .gpu .release` `atomic_add` returning `1` (idx 3), sets `flagAddr 0 0 = 1` (idx 4-5), and executes plain counter reset `tl.store(counter_ptr + group_id, 0)` (idx 6). Because `.release` does not acquire, no HB edge orders idx 1 before idx 6 (`DataRace` on `cntAddr 0 0`).
- **Lean theorem(s):**
  - [`VeriTile.Bench.MoeReduceRS.Distributed.original_release_counter_not_drf`](../../bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean) (`theorem` in `bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.MoeReduceRS.Distributed.launch`](../../bench/dist/moe/moe_reduce_rs/Contract.lean) (`def` in `bench/dist/moe/moe_reduce_rs/Contract.lean`) — Distributed.launch Bool.false reach w vals (hand-written 14-actor model: 2 ranks x [4 producers + 2 consumers + 1 barrier], arbitrary reach, CellWrites w, vals, from any ClearedD4Flags s0)
- **Notes:** The theorem `original_release_counter_not_drf` executes on the 1b hand-written 14-actor model (`Distributed.launch`), whereas the access-to-line map is extracted from the front-end typed body `nonPersistentPublish` in `bench/dist/moe/moe_reduce_rs/Kernels.lean`, with no mechanical link between the hand-written model and the typed body. The identical release-only `atomic_add` + plain `tl.store(..., 0)` publication pattern appears in both `moe_gather_rs_grouped_gemm_kernel` (mapped here from `nonPersistentPublish`) and `moe_gather_rs_grouped_gemm_persistent_kernel`.

### F08

- **Kernel:** D4 moe_reduce_rs kernels
- **Class:** `model counterexample` (1b; no reading, host stream-wait vs flag-zero order)
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `typed_body_script+python_host_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/moe_reduce_rs.py` (vendored: [`bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py`](../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py))
- **Conflicting accesses / defect sites:**
  - **Consumer early wait (passes immediately when `gemm_done_flag` holds stale 1 from prior call)** — `python/triton_dist/kernels/nvidia/moe_reduce_rs.py:583` [`typed_body_script` · typed body [`a2aConsumerBody`](../../bench/dist/moe/moe_reduce_rs/Kernels.lean) (`bench/dist/moe/moe_reduce_rs/Kernels.lean`)]: `dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope="gpu", semantic="acquire", waitValue=1)`
    - Source: `token = dl.wait(gemm_done_flag_ptr + n_chunk, 1, scope="gpu", semantic="acquire", waitValue=1)`
  - **Consumer reader (`cons 0 0` early plain load of GEMM output tile before producer writes)** — `python/triton_dist/kernels/nvidia/moe_reduce_rs.py:611` [`typed_body_script` · typed body [`a2aConsumerBody`](../../bench/dist/moe/moe_reduce_rs/Kernels.lean) (`bench/dist/moe/moe_reduce_rs/Kernels.lean`)]: `tl.load(input_ptrs, mask=mask) (plain)`
    - Source: `reduced_topk = tl.load(input_ptrs, mask=mask)`
  - **Producer writer (`prod 0 0 0` plain store of GEMM output tile racing with early consumer read)** — `python/triton_dist/kernels/nvidia/moe_reduce_rs.py:238` [`python_ast`]: `tl.store(c_ptrs, accumulator, mask=c_mask) (plain)`
    - Source: `tl.store(c_ptrs, accumulator, mask=c_mask)`
  - **Host ordering trigger (`wait_stream` on `reduce_stream` precedes `gemm_done_flag.zero_()`)** — `python/triton_dist/kernels/nvidia/moe_reduce_rs.py:920` [`python_host_ast`]: `ctx.reduce_stream.wait_stream(current_stream) before ctx.gemm_done_flag.zero_()`
    - Source: `ctx.reduce_stream.wait_stream(current_stream)`
  - **Host late zeroing (`gemm_done_flag.zero_()` runs after `reduce_stream.wait_stream`)** — `python/triton_dist/kernels/nvidia/moe_reduce_rs.py:945` [`python_host_ast`]: `ctx.gemm_done_flag.zero_()`
    - Source: `ctx.gemm_done_flag.zero_()`
- **Cell:** `gemmAddr 0 0 0 0 (⟨.global 0, "gemm", ...⟩, rank 0 group 0 GEMM output; stale values scattered to symmAddr 0 0 0/1)`
- **Schedule:** 3-step run where `cons 0 0` passes `consWaitEmit 0 0` immediately on stale `flagAddr 0 0 = 1` and scatters stale GEMM sentinels `a0 + b0`, `a1 + b1` into `symmAddr 0 0 0/1` before any producer executes; taking a 4th step (`prod 0 0 0` storing `gemmAddr 0 0 0 0/1`) yields a reachable `DataRace` on `gemmAddr 0 0 0 0` (`¬ DRF`).
- **Lean theorem(s):**
  - [`VeriTile.Bench.MoeReduceRS.Distributed.stale_flag_allows_early_scatter`](../../bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean) (`theorem` in `bench/dist/moe/moe_reduce_rs/Proofs/Negatives.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.MoeReduceRS.Distributed.launch`](../../bench/dist/moe/moe_reduce_rs/Contract.lean) (`def` in `bench/dist/moe/moe_reduce_rs/Contract.lean`) — Distributed.launch repair reach w vals (hand-written 14-actor model, for either repair : Bool, from any state s0 with stale flagAddr 0 0 = 1)
- **Notes:** The theorem `stale_flag_allows_early_scatter` executes on the 1b hand-written 14-actor model (`Distributed.launch`), whereas the consumer wait and load access-to-line map is extracted from the front-end typed body `a2aConsumerBody` in `bench/dist/moe/moe_reduce_rs/Kernels.lean`, with no mechanical link between the hand-written model and the typed body. Producer GEMM store and host `wait_stream` / `zero_()` sites (outside `Kernels.lean` typed excerpts) are extracted directly from the vendored Python AST.

### F09

- **Kernel:** D5 moe_reduce_ar kernels
- **Class:** `model counterexample` (1a; E-CU2 (scaled-down launch))
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `typed_body_script`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/moe_reduce_ar.py` (vendored: [`bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py`](../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py))
- **Conflicting accesses / defect sites:**
  - **Writer (rank 0 CTA 1 local top-k reduction plain store to `symm_reduce_buffer`)** — `python/triton_dist/kernels/nvidia/moe_reduce_ar.py:614` [`typed_body_script` · typed body [`reduceTopkAllreduceBody`](../../bench/dist/moe/moe_reduce_ar/Kernels.lean) (`bench/dist/moe/moe_reduce_ar/Kernels.lean`)]: `tl.store(reduced_topk_this_chunk_ptr + local_offset, reduced_vals, mask=...)`
    - Source: `tl.store(reduced_topk_this_chunk_ptr + local_offset, reduced_vals, mask=mask_m[:, None] & mask_n[None, :])`
  - **Reader (rank 1 CTA 1 cross-PE allreduce plain load from rank 0's `symm_reduce_buffer`)** — `python/triton_dist/kernels/nvidia/moe_reduce_ar.py:640` [`typed_body_script` · typed body [`reduceTopkAllreduceBody`](../../bench/dist/moe/moe_reduce_ar/Kernels.lean) (`bench/dist/moe/moe_reduce_ar/Kernels.lean`)]: `tl.load(peer_ptr + offset, mask=mask, other=0.0)`
    - Source: `peer_vals = tl.load(peer_ptr + offset, mask=mask, other=0.0)`
- **Cell:** `⟨.global 0, "symm_reduce_buffer", 1⟩ (rank 0 symm_reduce_buffer offset 1)`
- **Schedule:** Concrete 24-step reachable S4 run of compiled `reduceTopkAllreduceBody` (`sourceLaunch` from `initState`): rank 0 CTA 0 publishes `st(topk_done_ptr + n_chunk, 1, scope="sys", semantic="release")` without a preceding grid barrier while rank 0 CTA 1 has not completed its local top-k store; rank 1 CTA 0 observes `topk_done_ptr[0] == 1` and crosses `barrier_on_this_grid`, releasing rank 1 CTA 1 to load `⟨.global 0, "symm_reduce_buffer", 1⟩` concurrently with rank 0 CTA 1's store.
- **Lean theorem(s):**
  - [`VeriTile.Bench.MoeReduceAR.SourceRace.source_missing_grid_barrier_race`](../../bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean) (`theorem` in `bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.MoeReduceAR.SourceRace.source_not_drf`](../../bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean) (`theorem` in `bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.MoeReduceAR.SourceRace.sourceLaunch`](../../bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean) (`def` in `bench/dist/moe/moe_reduce_ar/Proofs/SourceRace.lean`) — sourceLaunch from initState (scaled-down launch of compiled reduceTopkAllreduceBody: 2 ranks x 2 CTAs pid in {0,1} [host uses NUM_COMM_SM=32], N_CHUNKS=1, ntokens=1, N=2, TOPK=1, BLOCK_SIZE_M=1, BLOCK_SIZE_N=1, dtype=bf16, use_cooperative=True)
- **Notes:** Scaled-down launch that `run_moe_reduce_ar` never makes (`N_per_chunk=2` breaks erased `tl.multiple_of(N_per_chunk, 16)`); transfer to host-launched 32-CTA configurations is an inference. Hand-written 1b protocol model `OriginalRace.lean` (`original_missing_grid_barrier_race`, `original_not_drf`) is also retained.

### F11

- **Kernel:** D6 allgather_group_gemm kernels
- **Class:** `model counterexample` (1b; no reading, Triton masked-load undefined-lane semantics)
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `typed_body_script`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/allgather_group_gemm.py` (vendored: [`bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py`](../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py))
- **Conflicting accesses / defect sites:**
  - **Faulting K-tail load A (masked load without `other`; masked-off K-tail lanes are undefined)** — `python/triton_dist/kernels/nvidia/allgather_group_gemm.py:606` [`typed_body_script` · typed body [`kernel`](../../bench/dist/moe/allgather_group_gemm/FixedConsumer.lean) (`bench/dist/moe/allgather_group_gemm/FixedConsumer.lean`)]: `tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K))`
    - Source: `a = tl.load(a_ptrs, mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K))`
  - **Faulting K-tail load B (masked load without `other`; multiplies undefined A lane in `tl.dot(a, b)`)** — `python/triton_dist/kernels/nvidia/allgather_group_gemm.py:607` [`typed_body_script` · typed body [`kernel`](../../bench/dist/moe/allgather_group_gemm/FixedConsumer.lean) (`bench/dist/moe/allgather_group_gemm/FixedConsumer.lean`)]: `tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K))`
    - Source: `b = tl.load(b_ptrs, mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K))`
- **Cell:** ``Output lane C[t, n] (`laneValue g buf b (expertOf t) t n ua ub` at masked-off K-tail index `k = g.K`)`` (Not a data race; undefined masked-off K-tail lanes corrupt the valid output cell by `+1` whenever `¬ (BLOCK_SIZE_K ∣ K)`.)
- **Schedule:** Single-CTA K-loop evaluation of `laneValue` (`Proofs/Lane.lean`) for any shape `g` with `¬ KTileDivides g` (instantiated in `tests/lean/dist/D6AllgatherGroupGemm.lean` at `w = 2, K = 3, BLOCK_SIZE_K = 2`): choosing undefined-lane values `ua = ub = fun k => if k = g.K then 1 else 0` produces `expected + 1`.
- **Lean theorem(s):**
  - [`VeriTile.Bench.MoeAGGroupGemm.tail_undef_changes_output`](../../bench/dist/moe/allgather_group_gemm/Proofs/Lane.lean) (`theorem` in `bench/dist/moe/allgather_group_gemm/Proofs/Lane.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.MoeAGGroupGemm.laneValue`](../../bench/dist/moe/allgather_group_gemm/Contract.lean) (`def` in `bench/dist/moe/allgather_group_gemm/Contract.lean`) — Hand-written K-loop model `laneValue` for any `g : Shape` with `¬ KTileDivides g` (concrete witness in `tests/lean/dist/D6AllgatherGroupGemm.lean`: 2 PEs, K=3, BLOCK_SIZE_K=2)
- **Notes:** `FixedConsumer.lean` transcribes the consumer K-loop verbatim from the pinned source (where the two loads appear at upstream lines 606-607; `REPORT.md` cited 587-588 from the shortened fixed file). Theorem `tail_undef_changes_output` is proved on the 1b hand-written `laneValue` model, with no mechanical link between the hand-written model and the transcribed `FixedConsumer.lean` typed body.

### F31

- **Kernel:** DDP gradient allreduce (allreduce_one_shot_multimem_intra_node_kernel)
- **Class:** `model counterexample` (1b; W1 (plain replica access, arbitrary reach); not auto-selected on two H800s)
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/allreduce.py` (vendored: [`bench/nanogpt/allreduce/triton_dist/allreduce.py`](../../bench/nanogpt/allreduce/triton_dist/allreduce.py))
- **Conflicting accesses / defect sites:**
  - **Writer (CTA `pid != 0` plain `tl.store` copying input shard into `symm_in_ptr` before any grid barrier)** — `python/triton_dist/kernels/nvidia/allreduce.py:629` [`python_ast`]: `tl.store(symm_in_ptr + offs, val, mask=mask) (plain)`
    - Source: `tl.store(symm_in_ptr + offs, val, mask=mask)`
  - **Inter-rank barrier executed by `pid == 0` BEFORE `barrier_on_this_grid`** — `python/triton_dist/kernels/nvidia/allreduce.py:634` [`python_ast`]: `barrier_all_intra_node_atomic_cas_block(rank, rank, WORLD_SIZE, symm_signal_ptr)`
    - Source: `barrier_all_intra_node_atomic_cas_block(rank, rank, WORLD_SIZE, symm_signal_ptr)`
  - **Grid barrier placed AFTER `barrier_all` (too late to order CTA `pid != 0`'s `symm_in_ptr` store before remote ranks exit `barrier_all`)** — `python/triton_dist/kernels/nvidia/allreduce.py:639` [`python_ast`]: `barrier_on_this_grid(grid_barrier_ptr, use_cooperative)`
    - Source: `barrier_on_this_grid(grid_barrier_ptr, use_cooperative)  # zero_ signal here`
  - **Conflicting remote rank read of `symm_in_ptr` via multimem (modeled under W1 as plain replica load)** — `python/triton_dist/kernels/nvidia/allreduce.py:646` [`python_ast`]: `multimem_ld_reduce_v4(data_mc_ptr + idx * VEC_SIZE)`
    - Source: `val0, val1, val2, val3 = multimem_ld_reduce_v4(data_mc_ptr + idx * VEC_SIZE)`
- **Cell:** ``mmSymmInCell = ⟨.global 0, mmSymmInReg, 1⟩ (rank 0 `symm_in_ptr` shard written by rank 0 CTA 1 and read by rank 1 CTA 0)``
- **Schedule:** On hand-written 2-rank × 2-CTA `oneShotMMLaunch reach` from `mmInit` (arbitrary `reach`): rank 0 CTA 0 and rank 1 CTA 0 execute `mmBarCounter` (`barrier_all`) before rank 0 CTA 1 finishes `mmWriteSeg`, leaving rank 1 CTA 0's plain load (`mmReadSeg`) concurrent with rank 0 CTA 1's plain store (`mmWriteSeg`) on `mmSymmInCell` (`DataRace`, `¬ DRF`).
- **Lean theorem(s):**
  - [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.oneShotMultimem_missing_preBarrier_dataRace`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`theorem` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.oneShotMultimem_missing_preBarrier_not_drf`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`theorem` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.oneShotMMLaunch`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`def` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`) — oneShotMMLaunch reach (hand-written 1b 2-rank × 2-CTA S4 model of AR:623-647, arbitrary `reach`, `mmInit`)
- **Notes:** Counted under owner list 45 item 18 (option (a)); not auto-selected on two H800s (Q2(b)-excluded, blocked on `#65`). Classed `1b` (`#print_trust_assumptions: none`, unsigned): `oneShotMultimem_missing_preBarrier_dataRace` and `oneShotMultimem_missing_preBarrier_not_drf` run on the hand-written S4 model `oneShotMMLaunch`, with pinned source lines extracted mechanically from the vendored pinned Python AST (`python_ast`) and no mechanical link to the hand-written model. Depends on reading W1 (plain replica access, arbitrary `reach`); not a hardware observation (DL-59).

### F32

- **Kernel:** DDP gradient allreduce (allreduce_two_shot_push_intra_node_kernel)
- **Class:** `model counterexample` (1b; no registered reading (arbitrary reach); not auto-selected on two H800s)
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/allreduce.py` (vendored: [`bench/nanogpt/allreduce/triton_dist/allreduce.py`](../../bench/nanogpt/allreduce/triton_dist/allreduce.py))
- **Conflicting accesses / defect sites:**
  - **Ceiling-division chunk size `elem_per_rank = tl.cdiv(n_elements, world_size)` making `world_size * elem_per_rank > n_elements` when `¬ (world_size ∣ n_elements)`** — `python/triton_dist/kernels/nvidia/allreduce.py:464` [`python_ast`]: `elem_per_rank = tl.cdiv(n_elements, world_size)`
    - Source: `elem_per_rank = tl.cdiv(n_elements, world_size)`
  - **Receive buffer base `symm_recv_ptr = symm_out_ptr + n_elements` overlapping rank `world_size - 1`'s `symm_out` slice** — `python/triton_dist/kernels/nvidia/allreduce.py:466` [`python_ast`]: `symm_recv_ptr = symm_out_ptr + n_elements`
    - Source: `symm_recv_ptr = symm_out_ptr + n_elements`
  - **Ring reduction concurrently reading `symm_recv_ptr` and writing `symm_out_ptr + elem_per_rank * rank` on aliased cell `symm_out[n_elements] = symm_recv[0]`** — `python/triton_dist/kernels/nvidia/allreduce.py:494-501` [`python_ast`]: `kernel_ring_reduce_non_tma(symm_recv_ptr, symm_out_ptr + elem_per_rank * rank, ...)`
    - Source: `kernel_ring_reduce_non_tma( symm_recv_ptr, symm_out_ptr + elem_per_rank * rank, elem_per_rank, rank, world_size, BLOCK_SIZE=BLOCK_SIZE, )`
- **Cell:** ``tsAliasCell = ⟨.global 1, tsSymmReg, 3⟩ (aliased cell `symm_out[n] = symm_recv[0]`, represented at `W = 2, n = 3, s = cdiv 3 2 = 2` with kernel `BLOCK_SIZE = 1`, or host-launched sizes with `n - s*(W - 1) ≥ BLOCK_SIZE` such as `W = 2, n = 2*B + 1`)``
- **Schedule:** Backed by `twoShot_cdiv_oob_and_overlap` (all `W ≥ 2`, `¬ (W ∣ n)`: every rank's put of chunk `peer = W - 1` at `AR:477-480`, source `input_ptr + peer * elem_per_rank`, reads `input[(W - 1)*s, W*s)` past `n`, and rank `W - 1`'s `symm_out` slice overlaps `symm_recv = symm_out + n`) and `twoShot_w2_n3_witness` (`W = 2, n = 3`), on hand-written 2-CTA `twoShotOverlapLaunch reach` from `mmInit` (arbitrary `reach`): CTA 0 reads `tsAliasCell` (`symm_recv[0]`) while CTA 1 writes `tsAliasCell` (`symm_out[n]`) without intervening synchronization inside `kernel_ring_reduce_non_tma` (`DataRace`, `¬ DRF`). The 2-CTA model stands for the kernel with `BLOCK_SIZE = 1` at `n = 3`, or for host-launched sizes with `n - s*(W - 1) ≥ BLOCK_SIZE` (e.g., `W = 2, n = 2*B + 1, s = B + 1`, where CTA 1 writes `symm_out[n]` in block 1 while CTA 0 reads `symm_recv[0]` in block 0); at `n = 3` with the host's `BLOCK_SIZE` (`AR:772`, `≥ 64`), both accesses fall in CTA 0 in program order.
- **Lean theorem(s):**
  - [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.twoShot_overlap_dataRace`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`theorem` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.twoShot_overlap_not_drf`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`theorem` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.twoShot_cdiv_oob_and_overlap`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`theorem` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.twoShot_w2_n3_witness`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`theorem` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.twoShotOverlapLaunch`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`def` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`) — twoShotOverlapLaunch reach (hand-written 1b 2-CTA S4 model of aliased `symm_out[n] = symm_recv[0]`, representing the kernel with `BLOCK_SIZE = 1` at `W = 2, n = 3` or host-launched sizes with `n - s*(W - 1) ≥ BLOCK_SIZE`; at `n = 3` with host `BLOCK_SIZE`, both accesses fall in CTA 0; arbitrary `reach`, `mmInit`)
- **Notes:** Counted under owner list 45 item 18 (option (a)); not auto-selected on two H800s (Q2(b)-excluded, never auto-selected). Classed `1b` (`#print_trust_assumptions: none`, unsigned): `twoShot_overlap_dataRace` and `twoShot_overlap_not_drf` run on the hand-written S4 model `twoShotOverlapLaunch` (backed by `twoShot_cdiv_oob_and_overlap` and `twoShot_w2_n3_witness`), which stands for the kernel with `BLOCK_SIZE = 1` at `n = 3` or host-launched sizes with `n - s*(W - 1) ≥ BLOCK_SIZE` (at `n = 3` with host `BLOCK_SIZE`, both accesses fall in CTA 0), with pinned source lines extracted mechanically from the vendored pinned Python AST (`python_ast`) and no mechanical link to the hand-written model. Depends on no registered reading (holds for arbitrary `reach`); not a hardware observation (DL-59).

### F33

- **Kernel:** DDP gradient allreduce (allreduce_double_tree_intra_node_kernel)
- **Class:** `model counterexample` (1b; reach .ownRank (D9, E-NV10); not auto-selected on two H800s)
- **Class status:** `signed`
- **Has negative theorem:** `true`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/allreduce.py` (vendored: [`bench/nanogpt/allreduce/triton_dist/allreduce.py`](../../bench/nanogpt/allreduce/triton_dist/allreduce.py))
- **Conflicting accesses / defect sites:**
  - **Writer (root rank 1 plain `tl.store` of reduced data to its local `symm_input_ptr` on `tree_b` at `W = 2`)** — `python/triton_dist/kernels/nvidia/allreduce.py:291` [`python_ast`]: `tl.store(symm_input_ptr + offsets, x, mask=mask) (plain)`
    - Source: `tl.store(symm_input_ptr + offsets, x, mask=mask)`
  - **Down-pass release signal from root rank 1 to child rank 0 (`tree_child0`) without `fence`/`quiet`** — `python/triton_dist/kernels/nvidia/allreduce.py:324-325` [`python_ast`]: `libshmem_device.signal_op(symm_signal_ptr + chunk_id * world_size + rank, SIGNAL_VALUE, libshmem_device.NVSHMEM_SIGNAL_SET, tree_child0)`
    - Source: `libshmem_device.signal_op(symm_signal_ptr + chunk_id * world_size + rank, SIGNAL_VALUE, libshmem_device.NVSHMEM_SIGNAL_SET, tree_child0)`
  - **Down-pass acquire wait by child rank 0 on parent signal word (`tree_parent`)** — `python/triton_dist/kernels/nvidia/allreduce.py:303-304` [`python_ast`]: `libshmem_device.signal_wait_until(symm_signal_ptr + chunk_id * world_size + tree_parent, libshmem_device.NVSHMEM_CMP_EQ, SIGNAL_VALUE)`
    - Source: `libshmem_device.signal_wait_until(symm_signal_ptr + chunk_id * world_size + tree_parent, libshmem_device.NVSHMEM_CMP_EQ, SIGNAL_VALUE)`
  - **Conflicting down-pass plain remote pull by child rank 0 via `remote_ptr` from root rank 1's `.global 1` buffer (no `SyncEdge` under `reach = .ownRank`)** — `python/triton_dist/kernels/nvidia/allreduce.py:312` [`python_ast`]: `tl.load(tree_parent_input_ptr + offsets, mask=mask) (plain remote pull)`
    - Source: `x = tl.load(tree_parent_input_ptr + offsets, mask=mask)`
- **Cell:** ``dtChildBufCell = ⟨.global 1, dtSymmBufReg, 0⟩ (root rank 1 local `symm_input_ptr` buffer pulled by child rank 0 via `remote_ptr` in the down-pass of `tree_b` at `W = 2`)``
- **Schedule:** On hand-written 2-rank `doubleTreeOwnRankLaunch` (`reach = .ownRank`, `dtInit`), matching the down-pass of `tree_b` at `W = 2` (`AR:291`, `AR:324`, `AR:303`, `AR:312`): root rank 1 writes its local `symm_input_ptr` (`dtChildBufCell`, `AR:291`) and sends `signal_op` (`.shmem .release`, `AR:324`) to child rank 0; child rank 0 completes `signal_wait_until` (`.shmem .acquire`, `AR:303`) and pulls rank 1's buffer via `remote_ptr` (`AR:312`). (The up-pass remote-pull sites `AR:287,289` follow the same pattern once an interior child exists at `W ≥ 4`.) By `doubleTree_ownRank_no_syncEdge` (`SyncEdge.shmem_ownRank`), the signal pair yields no `SyncEdge` for `.global 1` under `reach = .ownRank`, giving a 5-step S4 `DataRace` and `¬ DRF`.
- **Lean theorem(s):**
  - [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.doubleTree_ownRank_no_syncEdge`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`theorem` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.doubleTree_ownRank_dataRace`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`theorem` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`, gate-checked, unsigned)
  - [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.doubleTree_ownRank_not_drf`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`theorem` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`, gate-checked, unsigned)
- **Launch:** [`VeriTile.Bench.NanoGPT.AllReduceTritonDist.Proofs.doubleTreeOwnRankLaunch`](../../bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean) (`def` in `bench/nanogpt/allreduce/triton_dist/Proofs/Findings.lean`) — doubleTreeOwnRankLaunch (hand-written 1b 2-rank S4 model of the `tree_b` down-pass `AR:291,303,312,324` at `W = 2`, `reach = .ownRank`, `dtInit`; up-pass `AR:287,289` requires an interior child at `W ≥ 4`)
- **Notes:** Counted under owner list 45 item 18 (option (a)); not auto-selected on two H800s (Q2(b)-excluded, prototype, never auto-selected). Classed `1b` (`#print_trust_assumptions: none`, unsigned): `doubleTree_ownRank_no_syncEdge`, `doubleTree_ownRank_dataRace`, and `doubleTree_ownRank_not_drf` run on the hand-written S4 model `doubleTreeOwnRankLaunch` (matching the down-pass of `tree_b` at `W = 2`: `AR:291,303,312,324`; up-pass `AR:287,289` requires an interior child at `W ≥ 4`), with pinned source lines extracted mechanically from the vendored pinned Python AST (`python_ast`) and no mechanical link to the hand-written model. Counterexample under the `.ownRank` visibility reading only (D9, E-NV10); not a hardware observation (DL-59).

### F10

- **Kernel:** D5 moe_reduce_ar kernels
- **Class:** `undocumented reliance` (D5)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `typed_body_script`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/moe_reduce_ar.py` (vendored: [`bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py`](../../bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py))
- **Conflicting accesses / defect sites:**
  - **Non-persistent producer release-only counter ADD (lacks acquire of earlier CTAs' stores)** — `python/triton_dist/kernels/nvidia/moe_reduce_ar.py:398` [`typed_body_script` · typed body [`nonPersistentPublish`](../../bench/dist/moe/moe_reduce_ar/Kernels.lean) (`bench/dist/moe/moe_reduce_ar/Kernels.lean`)]: `atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")`
    - Source: `count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")`
  - **Non-persistent producer plain counter reset store** — `python/triton_dist/kernels/nvidia/moe_reduce_ar.py:401` [`typed_body_script` · typed body [`nonPersistentPublish`](../../bench/dist/moe/moe_reduce_ar/Kernels.lean) (`bench/dist/moe/moe_reduce_ar/Kernels.lean`)]: `tl.store(counter_ptr + group_id, 0) (plain)`
    - Source: `tl.store(counter_ptr + group_id, 0)  # reset counter`
  - **Persistent producer release-only counter ADD** — `python/triton_dist/kernels/nvidia/moe_reduce_ar.py:479` [`typed_body_script` · typed body [`persistentPublish`](../../bench/dist/moe/moe_reduce_ar/Kernels.lean) (`bench/dist/moe/moe_reduce_ar/Kernels.lean`)]: `atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")`
    - Source: `count = atomic_add(counter_ptr + group_id, 1, semantic="release", scope="gpu")`
  - **Persistent producer plain counter reset store** — `python/triton_dist/kernels/nvidia/moe_reduce_ar.py:482` [`typed_body_script` · typed body [`persistentPublish`](../../bench/dist/moe/moe_reduce_ar/Kernels.lean) (`bench/dist/moe/moe_reduce_ar/Kernels.lean`)]: `tl.store(counter_ptr + group_id, 0) (plain)`
    - Source: `tl.store(counter_ptr + group_id, 0)`
- **Cell:** `null` — n/a (no negative theorem on D5 producer counter; reliance concerns `counter_ptr + group_id` and earlier CTAs' GEMM output tiles)
- **Schedule:** `null` — n/a (no negative theorem — undocumented reliance under D5)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Same release-only producer counter pattern as D4 F07, classified under #1709 as `undocumented reliance (D5)` for D5 because D5's negative theorem covers the missing grid barrier (F09), not the producer counter.

### F14

- **Kernel:** K6 all_to_all_kernel
- **Class:** `undocumented reliance` (LIT-c05; D1, D7)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/04-deepseek-infer-all2all.py` (vendored: [`bench/dist/tutorials/T04/04-deepseek-infer-all2all.py`](../../bench/dist/tutorials/T04/04-deepseek-infer-all2all.py))
- **Conflicting accesses / defect sites:**
  - **Non-blocking payload put (`putmem_nbi_block`)** — `tutorials/04-deepseek-infer-all2all.py:233-239` [`python_ast`]: `libshmem_device.putmem_nbi_block(data_dst_ptr, ...)`
    - Source: `libshmem_device.putmem_nbi_block( data_dst_ptr, data_src_ptr, num_rows_cur_block * HIDDEN * (1 if (ONLINE_QUANT_FP8 and MODE == 0) else 2), pid, )`
  - **Fence (under D1/E-NV3, `fence` does not order non-blocking puts before signal)** — `tutorials/04-deepseek-infer-all2all.py:261` [`python_ast`]: `libshmem_device.fence()`
    - Source: `libshmem_device.fence()`
  - **Signal publication (`signal_op` after `fence` without `quiet`)** — `tutorials/04-deepseek-infer-all2all.py:265-270` [`python_ast`]: `libshmem_device.signal_op(signal_ptr, call_count, NVSHMEM_SIGNAL_SET, pid)`
    - Source: `libshmem_device.signal_op( signal_ptr, call_count, libshmem_device.NVSHMEM_SIGNAL_SET, pid, )`
- **Cell:** `null` — n/a (no negative theorem on the unrepaired pinned K6 body; documentation-level reliance on NBI put/fence/signal_op ordering under D1, D7, E-NV3)
- **Schedule:** `null` — n/a (no negative theorem on the pinned source; repaired two-barrier variant counterexamples exist separately)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Under #1709, classified as `undocumented reliance (LIT-c05; D1, D7)` on the pinned source (also citing E-NV3). NVSHMEM 3.6.5 gives conflicting guarantees for NBI put/fence ordering (E-NV1 versus E-NV3/L-NV10). Owner list 43 item 17(b) counts this as shared evidence for F14 and F24 (#1799). Cross-reference only (not double-counted): on the two-barrier-repaired variant without `quiet`, signed 1b `hostReturn_unquiet_data_race` / `hostReturn_unquiet_header_race` (`T04/Correct.lean`) and unsigned `whole_unquiet_racy` exhibit the unquiet race under D1.

### F15

- **Kernel:** K6 all_to_all_kernel
- **Class:** `undocumented reliance` (D1)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/04-deepseek-infer-all2all.py` (vendored: [`bench/dist/tutorials/T04/04-deepseek-infer-all2all.py`](../../bench/dist/tutorials/T04/04-deepseek-infer-all2all.py))
- **Conflicting accesses / defect sites:**
  - **Preceding non-blocking data put** — `tutorials/04-deepseek-infer-all2all.py:233-239` [`python_ast`]: `libshmem_device.putmem_nbi_block(data_dst_ptr, ...)`
    - Source: `libshmem_device.putmem_nbi_block( data_dst_ptr, data_src_ptr, num_rows_cur_block * HIDDEN * (1 if (ONLINE_QUANT_FP8 and MODE == 0) else 2), pid, )`
  - **FP8 scale put-with-signal issued BEFORE `libshmem_device.fence()`** — `tutorials/04-deepseek-infer-all2all.py:250-258` [`python_ast`]: `libshmem_device.putmem_signal_nbi_block(scale_dst_ptr, ..., signal_ptr, ...)`
    - Source: ``libshmem_device.putmem_signal_nbi_block( scale_dst_ptr, scale_src_ptr, num_rows_cur_block * NUM_GROUPS * 4,  # assume `float32` for scale signal_ptr, call_count, libshmem_device.NVSHMEM_SIGNAL_SET, pid, )``
  - **Fence appearing after the FP8 signal** — `tutorials/04-deepseek-infer-all2all.py:261` [`python_ast`]: `libshmem_device.fence()`
    - Source: `libshmem_device.fence()`
- **Cell:** `null` — n/a (no negative theorem; `ONLINE_QUANT_FP8` branch emits scale `putmem_signal_nbi_block` before `fence`, leaving `data_dst_ptr` and `split_dst_ptr` unordered under LIT-c02/LIT-c04)
- **Schedule:** `null` — n/a (no negative theorem — undocumented reliance)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Ledger also cites LIT-c02 and LIT-c04: because `putmem_signal_nbi_block` at T04:250 precedes `fence()` at T04:261, the preceding NBI data/split puts are unordered with the signal under both readings of the sources.

### F16

- **Kernel:** K6 all_to_all_kernel
- **Class:** `undocumented reliance` (D8, A13)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/04-deepseek-infer-all2all.py` (vendored: [`bench/dist/tutorials/T04/04-deepseek-infer-all2all.py`](../../bench/dist/tutorials/T04/04-deepseek-infer-all2all.py))
- **Conflicting accesses / defect sites:**
  - **CTA-wide fence (no trailing `__syncthreads()`)** — `tutorials/04-deepseek-infer-all2all.py:261` [`python_ast`]: `libshmem_device.fence()`
    - Source: `libshmem_device.fence()`
  - **Thread-0 release without preceding `__syncthreads()` joining other CTA threads** — `tutorials/04-deepseek-infer-all2all.py:262-276` [`python_ast`]: `if threadidx == 0: ... libshmem_device.signal_op(...)`
    - Source: ``if threadidx == 0: # notify the target rank (here is the `pid`-th rank) that the data is ready by setting the signal if not ONLINE_QUANT_FP8: libshmem_device.signal_op( signal_ptr, call_count, libshmem_device.NVSHMEM_SIGNAL_SET, pid, ) # wait for the signal from the source rank (here is the `pid`-th rank) libshmem_device.signal_wait_until( signal + act_pos * WORLD_SIZE + pid, libshmem_device.NVSHMEM_CMP_EQ, call_count, )``
- **Cell:** `null` — n/a (no negative theorem; thread-0 signal release relies on undocumented implicit CTA barrier after `_block` put + `fence`)
- **Schedule:** `null` — n/a (no negative theorem — rejected by frontend under Q5(d)/D8)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** NVSHMEM 3.6.5 documents no exit CTA barrier on `_block` put/fence (E-NV16, D7 excludes latest-only E-NV22). Frontend refuses the verbatim folded K6 body (`bench/dist/tutorials/T04/SourceCases.lean.in`).

### F17

- **Kernel:** K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel
- **Class:** `undocumented reliance` (LIT-b07, E-NV12)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `typed_body_script`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/07-overlapping-allgather-gemm.py` (vendored: [`bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py`](../../bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py))
- **Conflicting accesses / defect sites:**
  - **Consumer CUDA-family `dl.wait` (gpu acquire) polling NVSHMEM-written signal word** — `tutorials/07-overlapping-allgather-gemm.py:181-185` [`typed_body_script` · typed body [`originalConsumer`](../../bench/dist/tutorials/T07/K17.lean) (`bench/dist/tutorials/T07/K17.lean`)]: `dl.wait(ready_ptr + rank_beg, ..., "gpu", "acquire", waitValue=ready_value)`
    - Source: `token = dl.wait(ready_ptr + rank_beg, rank_end - rank_beg + 1, "gpu", "acquire", waitValue=ready_value)`
  - **Inter-node producer NVSHMEM signal writer (`putmem_signal_block`)** — `tutorials/07-overlapping-allgather-gemm.py:293-301` [`typed_body_script` · typed body [`nvshmem_device_producer_p2p_put_block_kernel`](../../bench/dist/tutorials/T07/Kernels.lean) (`bench/dist/tutorials/T07/Kernels.lean`)]: `libshmem_device.putmem_signal_block(..., signal_buffer_ptr + rank, ...)`
    - Source: `libshmem_device.putmem_signal_block( ag_buffer_ptr + rank * elem_per_rank, ag_buffer_ptr + rank * elem_per_rank, elem_per_rank * size_per_elem, signal_buffer_ptr + rank, signal_target, libshmem_device.NVSHMEM_SIGNAL_SET, peer, )`
- **Cell:** `null` — n/a (no full-kernel negative theorem on pinned source; primitive-level family conflict is LIT-b07 under E-NV12)
- **Schedule:** `null` — n/a (no negative theorem — undocumented reliance)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Shared finding on K17/K18 (deduplicated across rows). Consumer uses CUDA `dl.wait(..., "gpu", "acquire")` on `ready_ptr` written by K18's NVSHMEM `putmem_signal_block` (cross-family conflict under E-NV12 and outside CUDA device scope under D5).

### F18

- **Kernel:** K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel
- **Class:** `undocumented reliance` (W2, I6)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_host_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/07-overlapping-allgather-gemm.py` (vendored: [`bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py`](../../bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py))
- **Conflicting accesses / defect sites:**
  - **Direct intra-node peer host `set_signal` (no documented CUDA release semantics)** — `tutorials/07-overlapping-allgather-gemm.py:333-334` [`python_host_ast`]: `set_signal(signal_buffer[local_dst_rank][rank].data_ptr(), ...)`
    - Source: `set_signal(signal_buffer[local_dst_rank][rank].data_ptr(), signal_target, intranode_ag_stream, True)`
  - **Forwarded intra-node peer host `set_signal` (no documented CUDA release semantics)** — `tutorials/07-overlapping-allgather-gemm.py:359-360` [`python_host_ast`]: `set_signal(signal_buffer[local_dst_rank][recv_rank].data_ptr(), ...)`
    - Source: `set_signal(signal_buffer[local_dst_rank][recv_rank].data_ptr(), signal_target, intranode_ag_stream, True)`
  - **Local bootstrap host `set_signal`** — `tutorials/07-overlapping-allgather-gemm.py:508-509` [`python_host_ast`]: `set_signal(ctx.symm_barrier[rank].data_ptr(), 1, ...)`
    - Source: `set_signal(ctx.symm_barrier[rank].data_ptr(), 1, torch.cuda.current_stream(), True)`
- **Cell:** `null` — n/a (no negative theorem; host driver `set_signal` has no documented CUDA atomic scope or release under W2/I6)
- **Schedule:** `null` — n/a (no negative theorem — undocumented reliance)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Shared finding on K17/K18 (deduplicated across rows). Host `set_signal` wraps driver stream writes with no documented release edge in admitted CUDA sources.

### F19

- **Kernel:** K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel
- **Class:** `undocumented reliance` (NVSHMEM 3.6.5)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_host_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/07-overlapping-allgather-gemm.py` (vendored: [`bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py`](../../bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py))
- **Conflicting accesses / defect sites:**
  - **Host DMA copy (`cudaMemcpyAsync` on intra-node hop, split from signal)** — `tutorials/07-overlapping-allgather-gemm.py:325-331` [`python_host_ast`]: `cudart.cudaMemcpyAsync(...)`
    - Source: `(err, ) = cudart.cudaMemcpyAsync( dst_ptr, src_ptr, M_per_rank * N * local_tensor.element_size(), cudart.cudaMemcpyKind.cudaMemcpyDefault, intranode_ag_stream.cuda_stream, )`
  - **Separate peer signal following `cudaMemcpyAsync` (relies on undocumented cross-engine remote visibility)** — `tutorials/07-overlapping-allgather-gemm.py:333-334` [`python_host_ast`]: `set_signal(...)`
    - Source: `set_signal(signal_buffer[local_dst_rank][rank].data_ptr(), signal_target, intranode_ag_stream, True)`
- **Cell:** `null` — n/a (no negative theorem; split copy-engine `cudaMemcpyAsync` + separate signal relies on cross-engine remote visibility undocumented in NVSHMEM 3.6.5)
- **Schedule:** `null` — n/a (no negative theorem — undocumented reliance)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Shared finding on K17/K18 (deduplicated across rows). Also note the earlier K18 uint64 pointer hypothesis was refuted by `signal-pointer-compile-001` and is NOT a finding.

### F20

- **Kernel:** K19 kernel_gemm_rs_producer_persistent
- **Class:** `undocumented reliance` (CUDA memory model)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `typed_body_script`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/08-overlapping-gemm-reduce-scatter.py` (vendored: [`bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py`](../../bench/dist/tutorials/T08/08-overlapping-gemm-reduce-scatter.py))
- **Conflicting accesses / defect sites:**
  - **Release-only tile-completion counter increment (lacks acquire of earlier CTAs' GEMM stores)** — `tutorials/08-overlapping-gemm-reduce-scatter.py:274-277` [`typed_body_script` · typed body [`producer`](../../bench/dist/tutorials/T08/K19.lean) (`bench/dist/tutorials/T08/K19.lean`)]: `tl.atomic_add(counter_ptr + counter_id, 1, sem="release", scope="gpu")`
    - Source: `val = tl.atomic_add(counter_ptr + counter_id, 1, sem="release", scope="gpu")`
  - **Last-tile barrier notification (publishes only the last CTA's stores without acquiring earlier CTAs)** — `tutorials/08-overlapping-gemm-reduce-scatter.py:281-284` [`typed_body_script` · typed body [`producer`](../../bench/dist/tutorials/T08/K19.lean) (`bench/dist/tutorials/T08/K19.lean`)]: `dl.notify(barrier_ptr + counter_id, rank, signal=1, comm_scope="gpu")`
    - Source: `dl.notify(barrier_ptr + counter_id, rank, signal=1, comm_scope="gpu")`
- **Cell:** `null` — n/a (no source-run negative theorem on the pinned K19 kernel; `T08/Contract.lean` checks a hand-assembled history without source-run derivation)
- **Schedule:** `null` — n/a (no source-run negative theorem — classified as undocumented reliance under #1709)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Under #1709 (and PR #1737), K19's original publication is a documentation-level reliance under the CUDA memory model (hand-assembled history in `T08/Contract.lean` has no source-run derivation). GPU run `t08-path-001` passed 120 calls without observed misbehaviour.

### F21

- **Kernel:** K21 add_continuous_kernel
- **Class:** `undocumented reliance` (PrimitiveSources §5.9)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `manual_source_read`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/reduce_scatter.py` (external, not vendored in this repo)
- **Conflicting accesses / defect sites:**
  - **Ring stage driver wait (`cuStreamWaitValue64` on `symm_reduce_flags`, no documented device acquire)** — `python/triton_dist/kernels/nvidia/reduce_scatter.py:270-273` [`manual_source_citation`]: `wait_eq / cuStreamWaitValue64 before K21 launch`
    - Source: `wait on symm_reduce_flags (RS:270) before add_continuous_kernel reads peer buffer (RS:273)`
  - **Ring stage sender copy + driver signal write (`cudaMemcpyAsync` + `cuStreamWriteValue64`)** — `python/triton_dist/kernels/nvidia/reduce_scatter.py:276-280` [`manual_source_citation`]: `peer copy + set_signal on symm_reduce_flags`
    - Source: `copy payload to predecessor and set symm_reduce_flags word (RS:276-280)`
- **Cell:** `null` — n/a (no negative theorem on the pinned ring host driver wait; unvendored upstream `reduce_scatter.py`)
- **Schedule:** `null` — n/a (no negative theorem — undocumented reliance under §5.9 / W1-W2)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Original `reduce_scatter.py` is not vendored in this repository (only `reduce_scatter_mesh_fixed.py` is vendored), so lines `RS:270, 273, 276-280` are explicitly recorded as `manual_source_citation` from `TargetLedger.md` and `T08/REPORT.md`.

### F23

- **Kernel:** D2 all_to_all_v_2d_kernel, _v2 and helpers
- **Class:** `undocumented reliance` (E-NV6, D7)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py` (vendored: [`bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py`](../../bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py))
- **Conflicting accesses / defect sites:**
  - **Non-blocking get in `all_to_all_v_2d_kernel` without a following `quiet` before kernel return** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py:291` [`python_ast`]: `libshmem_device.getmem_nbi_block(recv_data + write_offset, ...)`
    - Source: `libshmem_device.getmem_nbi_block(recv_data + write_offset, send_data + read_offset, chunk_size_bytes, peer)`
  - **Non-blocking get in `all_to_all_v_2d_kernel_v2` without a following `quiet` before kernel return** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py:454` [`python_ast`]: `libshmem_device.getmem_nbi_block(recv_data + write_ptr, ...)`
    - Source: `libshmem_device.getmem_nbi_block(recv_data + write_ptr, send_data + read_ptr, chunk_size_bytes, peer)`
- **Cell:** `null` — n/a (documentation-level finding: NVSHMEM 3.6.5 does not document automatic completion of `getmem_nbi_block` at kernel exit without `quiet` under E-NV6/D7)
- **Schedule:** `null` — n/a (no negative theorem — checked syntactically by `scripts/check_nbi_quiet.py`)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Confirmed by `scripts/check_nbi_quiet.py`; no Lean theorem refutes the pinned source because completion at kernel exit is undocumented rather than disproved.

### F24

- **Kernel:** D3 all_to_all_v_2d_inter_node_kernel
- **Class:** `undocumented reliance` (LIT-c05; D1, D7)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py` (vendored: [`bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py`](../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py))
- **Conflicting accesses / defect sites:**
  - **Inter-node non-blocking put to relay `transfer_buffer`** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:215-221` [`python_ast`]: `libshmem_device.putmem_nbi_block(transfer_buffer + ..., ...)`
    - Source: `libshmem_device.putmem_nbi_block( transfer_buffer + tl.cast(node_id * max_num_token + per_node_off_val, tl.int64) * token_len_elem_i64, input + tl.cast(offset_val, tl.int64) * token_len_elem_i64, tl.cast(split_val, tl.int64) * token_len_bytes_i64, tgt_relay, )`
  - **Fence (under D1, does not order NBI put before `signal_op`)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:224` [`python_ast`]: `libshmem_device.fence()`
    - Source: `libshmem_device.fence()`
  - **Relay signal publication (`NVSHMEM_SIGNAL_ADD`)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:226-231` [`python_ast`]: `libshmem_device.signal_op(per_node_data_signal + node_id, 1, NVSHMEM_SIGNAL_ADD, tgt_relay)`
    - Source: `libshmem_device.signal_op( per_node_data_signal + node_id, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, tgt_relay, )`
  - **Destination pull from relay `transfer_buffer`** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:299-304` [`python_ast`]: `libshmem_device.getmem_block(output + ..., transfer_buffer + ..., ...)`
    - Source: `libshmem_device.getmem_block( output + tl.cast(store_offset_val, tl.int64) * token_len_elem_i64, transfer_buffer + tl.cast(src_node * max_num_token + per_node_off_val, tl.int64) * token_len_elem_i64, tl.cast(split_val, tl.int64) * token_len_bytes_i64, tgt_transfer_rank, )`
- **Cell:** `null` — n/a (no Lean object of the pinned D3 original; documentation-level reliance matching LIT-c05 under D1, D7)
- **Schedule:** `null` — n/a (no negative theorem — undocumented reliance)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Matches the LIT-c05 pattern (NBI put, fence, signal_op then pull) under D1/D7. NVSHMEM 3.6.5 gives conflicting guarantees for NBI put/fence ordering (E-NV1 versus E-NV3/L-NV10). Owner list 43 item 17(b) counts this as shared evidence for F14 and F24 (#1799).

### F25

- **Kernel:** D3 all_to_all_v_2d_inter_node_kernel
- **Class:** `undocumented reliance` (LIT-b07, E-NV12)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py` (vendored: [`bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py`](../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py))
- **Conflicting accesses / defect sites:**
  - **NVSHMEM signal writer (`per_node_data_signal`)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:226-231` [`python_ast`]: `libshmem_device.signal_op(per_node_data_signal + node_id, 1, NVSHMEM_SIGNAL_ADD, tgt_relay)`
    - Source: `libshmem_device.signal_op( per_node_data_signal + node_id, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, tgt_relay, )`
  - **CUDA `ld_acquire` polling NVSHMEM-written `remote_signal + src_node` (data relay)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:291-292` [`python_ast`]: `while ld_acquire(remote_signal + src_node, "sys") < num_push_pids`
    - Source: `while ld_acquire(remote_signal + src_node, "sys") < num_push_pids: pass`
- **Cell:** `null` — n/a (no Lean negative theorem on the pinned D3 original; cross-family CUDA `ld_acquire` on NVSHMEM-written signal under LIT-b07/E-NV12)
- **Schedule:** `null` — n/a (no negative theorem — undocumented reliance)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Data-relay `per_node_data_signal` wait (`D3:289-292`); distinct from pid-0 metadata `ld_acquire(exchange_meta_signal, "sys")` at `D3:236` (`F29`).

### F29

- **Kernel:** D3 all_to_all_v_2d_inter_node_kernel
- **Class:** `undocumented reliance` (LIT-b07, E-NV12)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py` (vendored: [`bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py`](../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py))
- **Conflicting accesses / defect sites:**
  - **NVSHMEM metadata splits put-with-signal ADD (`exchange_meta_signal`)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:185-193` [`python_ast`]: `libshmem_device.putmem_signal_nbi_warp(recv_splits + ..., exchange_meta_signal, 1, NVSHMEM_SIGNAL_ADD, tgt_rank)`
    - Source: `libshmem_device.putmem_signal_nbi_warp( recv_splits + rank * num_expert_per_rank, rank_major_in_splits + tgt_rank * num_expert_per_rank, num_expert_per_rank * splits_elem_size, exchange_meta_signal, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, tgt_rank, )`
  - **NVSHMEM metadata offsets put-with-signal ADD (`exchange_meta_signal`)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:194-202` [`python_ast`]: `libshmem_device.putmem_signal_nbi_warp(recv_offsets + ..., exchange_meta_signal, 1, NVSHMEM_SIGNAL_ADD, tgt_rank)`
    - Source: `libshmem_device.putmem_signal_nbi_warp( recv_offsets + rank * num_expert_per_rank, per_node_offsets + tgt_rank * num_expert_per_rank, num_expert_per_rank * splits_elem_size, exchange_meta_signal, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, tgt_rank, )`
  - **System-scope CUDA `ld_acquire` polling NVSHMEM-written `exchange_meta_signal` (distinct from `F25` at `D3:289-292`)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:236-237` [`python_ast`]: `while ld_acquire(exchange_meta_signal, "sys") != 2 * world_size:`
    - Source: `while ld_acquire(exchange_meta_signal, "sys") != 2 * world_size: pass`
- **Cell:** `null` — n/a (no Lean negative theorem on the pinned D3 original; second cross-family CUDA `ld_acquire` on NVSHMEM-written `exchange_meta_signal` under LIT-b07/E-NV12)
- **Schedule:** `null` — n/a (no negative theorem — undocumented reliance)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Second LIT-b07-shaped wait in D3 (`D3:183-202`, `D3:236`), added in `TargetLedger.md` (#1743): pid 0 waits with system-scope CUDA `ld_acquire(exchange_meta_signal, "sys")` on an NVSHMEM signal word updated by `putmem_signal_nbi_warp` ADD. Distinct from the data-relay wait on `per_node_data_signal` (`D3:289-292`, `F25`).

### F30

- **Kernel:** D3 all_to_all_v_2d_inter_node_kernel
- **Class:** `undocumented reliance` (LIT-c08, D2)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py` (vendored: [`bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py`](../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py))
- **Conflicting accesses / defect sites:**
  - **Inter-node producer NBI put into relay PE's `transfer_buffer`** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:215-221` [`python_ast`]: `libshmem_device.putmem_nbi_block(transfer_buffer + ..., input + ..., ..., tgt_relay)`
    - Source: `libshmem_device.putmem_nbi_block( transfer_buffer + tl.cast(node_id * max_num_token + per_node_off_val, tl.int64) * token_len_elem_i64, input + tl.cast(offset_val, tl.int64) * token_len_elem_i64, tl.cast(split_val, tl.int64) * token_len_bytes_i64, tgt_relay, )`
  - **Third-rank destination `getmem_block` pull from relay PE's `transfer_buffer` across mixed fabric** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:299-304` [`python_ast`]: `libshmem_device.getmem_block(output + ..., transfer_buffer + ..., ..., tgt_transfer_rank)`
    - Source: `libshmem_device.getmem_block( output + tl.cast(store_offset_val, tl.int64) * token_len_elem_i64, transfer_buffer + tl.cast(src_node * max_num_token + per_node_off_val, tl.int64) * token_len_elem_i64, tl.cast(split_val, tl.int64) * token_len_bytes_i64, tgt_transfer_rank, )`
- **Cell:** `null` — n/a (no Lean negative theorem on the pinned D3 original; third-rank mixed-fabric visibility of inter-node put pulled by intra-node `getmem_block` is undocumented under LIT-c08/D2)
- **Schedule:** `null` — n/a (no negative theorem — undocumented reliance)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Inter-node mixed-fabric third-rank visibility obligation (`LIT-c08`, `D2`, `D3:215-221` -> `D3:299-304`): the destination rank is a third PE distinct from the relay PE targeted by the inter-node put. Counted separately from `F24` (`LIT-c05`, writer-side put/fence/signal ordering) in `TargetLedger.md` (#1743), noting the owner's pending counting choice on whether `LIT-c08` stays separate from `LIT-c05`.

### F34

- **Kernel:** K23 notify_dispatch_main
- **Class:** `undocumented reliance` (LIT-b11, E-TS7, E-TS8, E-TS19, A10)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `manual_source_read`
- **Pin:** `tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084` · `examples/distributed/deepseek_deepep/intranode/dispatch.py` (external, not vendored in this repo)
- **Conflicting accesses / defect sites:**
  - **Pre-barrier remote stores to `per_rank_buffer` and `per_expert_buffer`** — `examples/distributed/deepseek_deepep/intranode/dispatch.py:66-68` [`manual_source_citation`]: `T.st(per_rank_buffer[rank, tx], ..., dst_pe=tx) and T.st(per_expert_buffer[rank, i], ..., dst_pe=tx)`
    - Source: ``Block-0 threads `tx < num_ranks` write rank and expert counts to peer buffers before `DD:70` (`EventControlFlow.md` section 5).``
  - **In-kernel `T.barrier_blocks` with system-scope release on entry and no acquire on exit** — `examples/distributed/deepseek_deepep/intranode/dispatch.py:70` [`manual_source_citation`]: `T.barrier_blocks(barrier_signal)`
    - Source: `T.barrier_blocks(barrier_signal) (DD:70; pinned tl::barrier_blocks<true> has entry memory_fence_sys() and plain exit).`
  - **Post-barrier plain loads of peer-written `per_rank_buffer` and `per_expert_buffer`** — `examples/distributed/deepseek_deepep/intranode/dispatch.py:75-84` [`manual_source_citation`]: `plain reads of per_rank_buffer (DD:75) and per_expert_buffer (DD:84)`
    - Source: ``Block 0 reads peer-written rank and expert counts after DD:70 with no intervening acquire fence (`EventControlFlow.md` section 5).``
- **Cell:** `null` — n/a (no kernel-level Lean negative theorem on pinned DeepEP K23; `LIT-b11` reports a race in 12/12 model schedules under `TileScaleSubset.md` and `E-TS7`/`E-TS8`/`E-TS19`/`A10`)
- **Schedule:** `null` — n/a (no kernel negative theorem — class 甲 `undocumented reliance` per owner list 48 item 2, #2132)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Scoped strictly to K23's in-kernel `DD:70` handoff (owner list 48 item 2, #2132): weak outcome reproduced on GPU by `LIT-b11` in `deepep-barrier-exit-acquire-litmus-001` (#2149, `gpu-results` `52cd430fe`: 40,319/49,152 stale trials under L1 stress; 0/49,152 in direct shape). Not an observed failure of DeepEP because the DeepEP kernels did not run. Fix: an acquire fence after the `barrier_blocks` exit (`acquire_exit_control` showed 0 of 49,152 stale reads). K23 `DD:99` -> K25 and K24 `DD:208` -> K26 stay stated boundaries. Original `dispatch.py` is unvendored, so `DD:66-68`, `DD:70`, `DD:75-84` are marked `manual_source_citation`.

### F26

- **Kernel:** K12 kernel_inter_node_p2p_for_same_local_rank
- **Class:** `observed failure` (internode-logical-rs06-001)
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_host_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/06-inter-node-reduce-scatter.py` (vendored: [`bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py`](../../bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py))
- **Conflicting accesses / defect sites:**
  - **Host context allocation (`signal_bufs` has length `local_world_size`)** — `tutorials/06-inter-node-reduce-scatter.py:199-201` [`python_host_ast`]: `signal_bufs = nvshmem_create_tensors([world_size * num_signal_bufs], ..., local_world_size)`
    - Source: `signal_bufs = nvshmem_create_tensors([world_size * num_signal_bufs], NVSHMEM_SIGNAL_DTYPE, rank, local_world_size)`
  - **Failing host index (`signal_bufs[rank]` raises `IndexError` on rank 1 of two 1-rank logical nodes)** — `tutorials/06-inter-node-reduce-scatter.py:202` [`python_host_ast`]: `signal_buf = signal_bufs[rank]`
    - Source: `signal_buf = signal_bufs[rank]`
- **Cell:** `null` — n/a (Python host list `IndexError`, not a GPU memory-cell race)
- **Schedule:** `null` — n/a (no Lean negative theorem — observed GPU/host runtime failure in bundle `internode-logical-rs06-001`)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Observed on 2x H800 logical nodes (2 nodes x 1 rank/node) in `internode-logical-rs06-001`: rank 1 raised `IndexError: list index out of range` at `T06:202` while rank 0 hung at `T06:205`. The generalization 'fails on every rank outside node 0' is read from source (`T06:357`) and kept separate per #1709.

### F27

- **Kernel:** K21 add_continuous_kernel
- **Class:** `observed failure` (t08-path-001 (forced ring))
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `manual_source_read`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/reduce_scatter.py` (external, not vendored in this repo)
- **Conflicting accesses / defect sites:**
  - **Failing host call (`out_each_node.data_ptr()` when `out_each_node is None` for `nnodes > 1`)** — `python/triton_dist/kernels/nvidia/reduce_scatter.py:540` [`manual_source_citation`]: `AttributeError: 'NoneType' object has no attribute 'data_ptr' at RS:540`
    - Source: `out_each_node.data_ptr() inside reduce_scatter_for_each_node_ring (RS:540, within RS:538-543)`
- **Cell:** `null` — n/a (Python host `AttributeError`, not a GPU memory-cell race)
- **Schedule:** `null` — n/a (no Lean negative theorem — observed GPU/host runtime failure in bundle `t08-path-001`)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Observed on 4x H800 PCIe in `t08-path-001` (`logical_nodes/forced_ring` and `forced_ring_heap_2e9`), with the Q4 qualifier: 'with the ring path forced by the harness, which the tutorial does not select on this topology'. Original `reduce_scatter.py` is unvendored, so `RS:540` is explicitly marked `manual_source_citation`.

### N6

- **Kernel:** K6 all_to_all_kernel
- **Class:** `source-read defect` (no reading (ONLINE_QUANT_FP8 HIDDEN % 512 vs host % 128))
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_ast+python_host_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/04-deepseek-infer-all2all.py` (vendored: [`bench/dist/tutorials/T04/04-deepseek-infer-all2all.py`](../../bench/dist/tutorials/T04/04-deepseek-infer-all2all.py))
- **Conflicting accesses / defect sites:**
  - **Unrolled 512-column pointer offsets (`UNROLL_FACTOR = 4`, `FP8_GSIZE = 128`)** — `tutorials/04-deepseek-infer-all2all.py:189-190` [`python_ast`]: `group_offs = off_m[:, None] * HIDDEN + tl.arange(0, FP8_GSIZE * UNROLL_FACTOR)[None, :]`
    - Source: `group_offs = off_m[:, None] * HIDDEN + tl.arange( 0, FP8_GSIZE * UNROLL_FACTOR)[None, :]`
  - **Row-only mask (`group_mask` omits column bound `< HIDDEN` across the 512-column chunk)** — `tutorials/04-deepseek-infer-all2all.py:199` [`python_ast`]: `group_mask = off_m[:, None] < num_rows_cur_block - i * BM`
    - Source: `group_mask = off_m[:, None] < num_rows_cur_block - i * BM`
  - **Quantized data store (writes 512 columns per step without column mask)** — `tutorials/04-deepseek-infer-all2all.py:208` [`python_ast`]: `tl.store(data_src_ptrs, quant, group_mask)`
    - Source: `tl.store(data_src_ptrs, quant, group_mask)`
  - **Scale store (writes `UNROLL_FACTOR = 4` scale groups per step without column mask)** — `tutorials/04-deepseek-infer-all2all.py:209-210` [`python_ast`]: `tl.store(scale_src_ptrs, tl.reshape(scale, (BM, UNROLL_FACTOR)), group_mask)`
    - Source: `tl.store(scale_src_ptrs, tl.reshape(scale, (BM, UNROLL_FACTOR)), group_mask)`
  - **Host divisibility check (enforces only `HIDDEN % 128 == 0`, admitting `128 | HIDDEN` with `512 ∤ HIDDEN`)** — `tutorials/04-deepseek-infer-all2all.py:464` [`python_host_ast`]: `assert args.N % GROUP_SIZE == 0, f"N:{args.N} should be divisible by 128 for online FP8 quantization"`
    - Source: `assert args.N % GROUP_SIZE == 0, f"N:{args.N} should be divisible by 128 for online FP8 quantization"`
- **Cell:** `null` — n/a (no Lean negative theorem on the pinned `ONLINE_QUANT_FP8` loop; OOB columns occur when `128 | HIDDEN` and `512 ∤ HIDDEN`)
- **Schedule:** `null` — n/a (no negative theorem — `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15))
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** `ONLINE_QUANT_FP8` dispatch loop (`T04:189-216`) steps `UNROLL_FACTOR = 4` groups of `FP8_GSIZE = 128` (512 columns per iteration) under row-only `group_mask` (`T04:199`) without a column mask, assuming `HIDDEN % 512 == 0`, while the host asserts only `args.N % 128 == 0` (`T04:464`; triggers whenever `128 | HIDDEN` and `512 ∤ HIDDEN`). Recorded in `TargetLedger.md` (#1743) as `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15).

### N2

- **Kernel:** K17/K18 kernel_consumer_gemm_persistent / nvshmem_device_producer_p2p_put_block_kernel
- **Class:** `source-read defect` (N2 (T07 REPORT:16 — Python host call arity/type mismatch))
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_host_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `tutorials/07-overlapping-allgather-gemm.py` (vendored: [`bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py`](../../bench/dist/tutorials/T07/07-overlapping-allgather-gemm.py))
- **Conflicting accesses / defect sites:**
  - **Direct intra-node `set_signal` passes bare `.data_ptr()` and 4 args to 3-arg tensor function** — `tutorials/07-overlapping-allgather-gemm.py:333-334` [`python_host_ast`]: `set_signal(signal_buffer[local_dst_rank][rank].data_ptr(), signal_target, ag_stream, is_nvshmem=True)`
    - Source: `set_signal(signal_buffer[local_dst_rank][rank].data_ptr(), signal_target, intranode_ag_stream, True)`
  - **Forwarded intra-node `set_signal` passes bare `.data_ptr()` and 4 args to 3-arg tensor function** — `tutorials/07-overlapping-allgather-gemm.py:359-360` [`python_host_ast`]: `set_signal(signal_buffer[local_dst_rank][recv_rank].data_ptr(), signal_target, ag_stream, is_nvshmem=True)`
    - Source: `set_signal(signal_buffer[local_dst_rank][recv_rank].data_ptr(), signal_target, intranode_ag_stream, True)`
  - **Local bootstrap `set_signal` passes bare `.data_ptr()` and 4 args to 3-arg tensor function** — `tutorials/07-overlapping-allgather-gemm.py:508-509` [`python_host_ast`]: `set_signal(ctx.symm_barrier[rank].data_ptr(), 1, current_stream, is_nvshmem=True)`
    - Source: `set_signal(ctx.symm_barrier[rank].data_ptr(), 1, torch.cuda.current_stream(), True)`
- **Cell:** `null` — n/a (Python host calling-convention / arity mismatch, not a GPU memory-cell race)
- **Schedule:** `null` — n/a (no negative theorem — `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15))
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Shared finding on K17/K18 (deduplicated across rows). Read from pinned T07 host and `common_ops.py` dispatcher (`T07/REPORT.md:16`).

### N3

- **Kernel:** K19 kernel_gemm_rs_producer_persistent
- **Class:** `source-read defect` (N3 (RS:157 — 6-GPU documented launch assertion))
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `manual_source_read`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/reduce_scatter.py` (external, not vendored in this repo)
- **Conflicting accesses / defect sites:**
  - **Context assertion `assert max_M % world_size == 0` fails under default `M = 16384` on 6 GPUs (`16384 % 6 == 4`)** — `python/triton_dist/kernels/nvidia/reduce_scatter.py:157` [`manual_source_citation`]: `assert max_M % world_size == 0 (RS:157)`
    - Source: `assert max_M % world_size == 0 (RS:157; called with M=16384 from T08:474,495)`
- **Cell:** `null` — n/a (Python host assertion failure on 6-GPU documented launch, not a GPU memory-cell race)
- **Schedule:** `null` — n/a (no negative theorem — `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15); not run on 6 GPUs per owner decision cq Q7)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** Original `reduce_scatter.py` is not vendored in this repository, so `RS:157` is explicitly marked `manual_source_citation`.

### N7

- **Kernel:** D3 all_to_all_v_2d_inter_node_kernel
- **Class:** `source-read defect` (no reading (one CTA: first-hop data push only in the `pid != 0` arm))
- **Class status:** `signed`
- **Has negative theorem:** `false`
- **Access-line source:** `python_ast+python_host_ast`
- **Pin:** `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a` · `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py` (vendored: [`bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py`](../../bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py))
- **Conflicting accesses / defect sites:**
  - **Branch on `pid == 0`: CTA 0 only exchanges metadata; the first-hop push and ADD are in its `else` (`pid != 0`) arm, `D3:203-231`** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:183-231` [`python_ast`]: `if pid == 0: (metadata exchange) else: (first-hop push loop over range(pid - 1, splits_per_node, num_pid - 1))`
    - Source: `if pid == 0: for tgt_rank in range(warp_id, world_size, num_warps): libshmem_device.putmem_signal_nbi_warp( recv_splits + rank * num_expert_per_rank, rank_major_in_splits + tgt_rank * num_expert_per_rank, num_expert_per_rank * splits_elem_size, exchange_meta_signal, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, tgt_rank, ) libshmem_device.putmem_signal_nbi_warp( recv_offsets + rank * num_expert_per_rank, per_node_offsets + tgt_rank * num_expert_per_rank, num_expert_per_rank * splits_elem_size, exchange_meta_signal, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, tgt_rank, ) else: for tgt_node_offset in range(nnodes): tgt_node = (node_id + tgt_node_offset) % nnodes tgt_relay = local_rank + tgt_node * local_world_size for idx in range(pid - 1, splits_per_node, num_pid - 1): tgt_local_rank = idx // num_expert_per_rank eid = idx % num_expert_per_rank tgt_rank = tgt_local_rank + tgt_node * local_world_size split_id = tgt_rank * num_expert_per_rank + eid if rank_in_row else eid * world_size + tgt_rank split_val = ld(in_splits + split_id) offset_val = ld(in_offsets + split_id) per_node_off_val = ld(per_node_offsets + tgt_rank * num_expert_per_rank + eid) libshmem_device.putmem_nbi_block( transfer_buffer + tl.cast(node_id * max_num_token + per_node_off_val, tl.int64) * token_len_elem_i64, input + tl.cast(offset_val, tl.int64) * token_len_elem_i64, tl.cast(split_val, tl.int64) * token_len_bytes_i64, tgt_relay, ) membar(scope="gl") __syncthreads() libshmem_device.fence() if thread_idx == 0: libshmem_device.signal_op( per_node_data_signal + node_id, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, tgt_relay, )`
  - **First-hop data push (in the `pid != 0` arm; with one CTA no rank issues it)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:215-221` [`python_ast`]: `libshmem_device.putmem_nbi_block(transfer_buffer + ..., input + ..., ..., tgt_relay)`
    - Source: `libshmem_device.putmem_nbi_block( transfer_buffer + tl.cast(node_id * max_num_token + per_node_off_val, tl.int64) * token_len_elem_i64, input + tl.cast(offset_val, tl.int64) * token_len_elem_i64, tl.cast(split_val, tl.int64) * token_len_bytes_i64, tgt_relay, )`
  - **`per_node_data_signal` ADD (in the `pid != 0` arm; with one CTA no rank issues it)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:226-231` [`python_ast`]: `libshmem_device.signal_op(per_node_data_signal + node_id, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, tgt_relay)`
    - Source: `libshmem_device.signal_op( per_node_data_signal + node_id, 1, libshmem_device.NVSHMEM_SIGNAL_ADD, tgt_relay, )`
  - **Reader's wait threshold (`num_pid - 1 = 0` with one CTA)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:278` [`python_ast`]: `num_push_pids = num_pid - 1`
    - Source: `num_push_pids = num_pid - 1`
  - **Reader's wait (passes at once against 0)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:291-292` [`python_ast`]: `while ld_acquire(remote_signal + src_node, 'sys') < num_push_pids`
    - Source: `while ld_acquire(remote_signal + src_node, "sys") < num_push_pids: pass`
  - **Reader's get (reads `transfer_buffer` slots not written in this call)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:299-304` [`python_ast`]: `libshmem_device.getmem_block(output + ..., transfer_buffer + ..., ..., tgt_transfer_rank)`
    - Source: `libshmem_device.getmem_block( output + tl.cast(store_offset_val, tl.int64) * token_len_elem_i64, transfer_buffer + tl.cast(src_node * max_num_token + per_node_off_val, tl.int64) * token_len_elem_i64, tl.cast(split_val, tl.int64) * token_len_bytes_i64, tgt_transfer_rank, )`
  - **Host default grid (no lower bound)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:528` [`python_host_ast`]: `num_sms = min(ctx.ne, ctx.nsplits // 32)`
    - Source: `num_sms = min(ctx.ne, ctx.nsplits // 32)  # max num_warps=32 per block`
  - **Host grid (an explicit `grid_size` is not checked either; one CTA is admitted)** — `python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py:529` [`python_host_ast`]: `grid = (num_sms, ) if grid_size is None else (grid_size, )`
    - Source: `grid = (num_sms, ) if grid_size is None else (grid_size, )`
- **Cell:** `null` — n/a (no Lean negative theorem; with one CTA the reader gets `transfer_buffer` slots not written in this call)
- **Schedule:** `null` — n/a (no negative theorem — `source-read defect` (signed by the owner, owner list 38 item 4, 2026-12-15); not run)
- **Lean theorem(s):** `none — no negative theorem`
- **Launch:** `n/a (no Lean launch — no negative theorem)`
- **Notes:** With one CTA no rank sends the first-hop data push or its `per_node_data_signal` ADD (`D3:203-231`, only the `pid != 0` arm), so the reader's wait for `num_pid - 1 = 0` (`D3:278`, `D3:291`) passes at once and `getmem_block` (`D3:299-304`) reads `transfer_buffer` slots not written in this call; the host sets no grid lower bound (`D3:528-529`). Scope: the first-hop data push only (the metadata exchange still puts). Recorded in `TargetLedger.md` (#1770) under owner list 36's condition. Read from the source; not run.
