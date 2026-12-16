# Distributed GPU and VeriTile interpreter comparison for Tutorials 04 and 08

[Issue #279](https://github.com/VeriInfra-Lab/VeriTile-2/issues/279) · [Issue #1889](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1889) · [Request](../batches/tutorial-04-08/batch.json) · [Harness](../batches/tutorial-04-08/harness.py) · [Offline judge](../batches/tutorial-04-08/judge.py) · [Unit tests](../batches/tutorial-04-08/test_tutorial_04_08.py) · [VeriTile interpreter comparison](../tutorial_04_08_interp/compare.py) · [Lean harness](../../../tests/lean/dist/Tutorial0408InterpCompare.lean)

**VeriTile interpreter comparison (`#1889` / `#279`) complete; published 2-GPU `tutorial-04-08` bundle (`#1865`) judged `pass` with recorded interpreter limits and non-DRF original caveats.** On all 6 exact `tutorial-04-08` inputs (`tutorial04/{normal,boundary,special}`, `tutorial08/{normal,boundary,special}`), the VeriTile sequential interpreter (`VeriTile.Interp`) and distributed S4 schedule explorer (`VeriTile.Dist.Explore`) agree bitwise with the independent Python model in [judge.py](../batches/tutorial-04-08/judge.py) within the explored scope below, and cross-check against the published 2× H800 bundle [`results/tutorial-04-08`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/24faab982b1c8a7bb82a9988e49945f953e1c00f/results/tutorial-04-08) (`gpu-results` commit `24faab982b1c8a7bb82a9988e49945f953e1c00f`, request commit `88fcd2d4e6712b8e699abc640148193943240d2a`, GPU issue `#1865`). Matching outputs on unmodified Tutorial 04 and Tutorial 08 do not show race freedom; all interpreter and S4 explorer limits hit on exact inputs are recorded explicitly below.

## VeriTile interpreter and S4 explorer comparison (`#1889` / `#279`)

[Tutorial0408InterpCompare.lean](../../../tests/lean/dist/Tutorial0408InterpCompare.lean) and [compare.py](../tutorial_04_08_interp/compare.py) run the actual VeriTile sequential interpreter (`VeriTile.Interp.Run.runGrid` with `Binary64.algebra`) and distributed S4 schedule explorer (`VeriTile.Dist.Explore.explore` and `Sample.samples`) on the exact regenerated inputs of [batch.json](../batches/tutorial-04-08/batch.json) and compare every output tensor against `judge.model_allowed_outputs` (`_explore_t04_schedules`, `_explore_t08_schedules`), classified using [mismatch-classification.md](mismatch-classification.md) and [GpuExchangeProtocol.md §7](../../../documents/GpuExchangeProtocol.md#7-judging-dev-side-only).

### Per-case comparison summary

| Test ID | VeriTile interpreter / S4 explorer execution | Explored schedules (Lean) | Comparison vs `judge.py` Python model | Cross-check vs H800 (`24faab982`) | Classification & limits |
| --- | --- | --- | --- | --- | --- |
| `tutorial04/normal` | K7 (`t04K7.mirror 1024`) via `VeriTile.Interp` (`Binary64.algebra`); K6 via `VeriTile.Dist.Explore` on `T04PhaseParams.launch` (`= GridCompleted.Params.launch`) across all 3 rounds (`withQuiet ∈ {false, true}`) + unpacked `H=4` check | `2,520` exhaustive delivery-only combine (`8! / 2^4`, `finals = 1`, `truncated = false`); `96` seeded S4 schedules per mode (`6` phases × `16`, `0` stuck/cutoff, `1` final/phase); full 4-CTA `fuel = 8` probe `truncated = true` | **Exact bitwise agreement** (`0 ULP`, exact SHA-256 on `gather_index`, `dispatch_splits`, `dispatch_buf`, `combined` on both ranks) | **Exact bitwise agreement** (`0 ULP`, exact SHA-256 on all outputs, 5/5 repeats) | Complete-run agreement; CTA-first probe witnesses unmodified `withQuiet = false` finishing all 4 CTAs with `8` transfers still pending (`quiet`: `0` CTAs done, blocked at `quietWait`); limits T04-L1..L4 below |
| `tutorial04/boundary` | Same (`M=5, N=128, G=4, topk=3, MAX_M=15`, non-multiple of `BM=16`) | Same (`2,520` exhaustive delivery-only; `96` seeded S4 per mode; `H=4` match `true`; full 4-CTA `fuel = 8` `truncated = true`) | **Exact bitwise agreement** (`0 ULP`, exact SHA-256 on all outputs and both ranks) | **Exact bitwise agreement** (`0 ULP`, exact SHA-256 on all outputs, 5/5 repeats) | Same as `tutorial04/normal` (CTA-first unquiet: `done = true, pending = 8`; quiet: `done = false, pending = 8`); limits T04-L1..L4 below |
| `tutorial04/special` | Same (`special` BF16 tokens incl. NaN/Inf/subnormals/`-0.0`) | Same (`2,520` exhaustive delivery-only; `96` seeded S4 per mode; `H=4` match `true`; full 4-CTA `fuel = 8` `truncated = true`) | **Exact bitwise agreement** (`0 ULP`, exact SHA-256 preserving raw BF16 bit patterns including NaN/Inf/`-0.0`) | **Exact bitwise agreement** (`0 ULP`, exact SHA-256 on all outputs, 5/5 repeats) | Same as `tutorial04/normal`; limits T04-L1..L4 below |
| `tutorial08/normal` | K19 `ProducerMath.sourceMath` + epilogue (`t08K19TileKernel.mirror`) and verbatim K21 (`t08K21.mirror`) via `VeriTile.Interp` (`Binary64.algebra`) in both peer orders `(0, 1)`, `(1, 0)` and both K19→K21 boundary modes (`bf16_storage`, `binary64_unrounded`); S4 4-actor handoff (`t08HandoffLaunch`) | `6` exhaustive cleared-flag S4 handoff schedules (`finals = 1`, `truncated = false`); `756` exhaustive stale-`ready = 1` S4 schedules (`finals = 4`, stale sentinel `0x7fcd` observed) | **Exact bitwise agreement**: `bf16_storage` (`f3590b029a51`, `7ee545ac4151`) matches `judge.py` `intermediate_bf16=True` (`0 ULP`, strict subset of Python's 2-element set); `binary64_unrounded` (`74a63bfff0a7`, `bad62e3641f9`) matches `intermediate_bf16=False`; union equals Python's allowed set | `bf16_storage`: **exact bitwise match** (`0 ULP`, exact SHA-256 on both ranks); `binary64_unrounded`: fails `1e-2` gate vs H800 (`2,048` cells/rank, `max_abs` `0.0625`/`0.125`, `max_ulp` `3`/`12`) | **Page I intermediate rounding** ([mismatch-classification.md](mismatch-classification.md), `#1677`/`#1678`) explains the gap between `bf16_storage` and continuous `cast := id` `Binary64.algebra`; zero `TF32` drift; limits T08-L1..L3 below |
| `tutorial08/boundary` | Same (`K_local = 72`, 2 K-tiles with zero-padded tail `[64..71]`) | Same (`6` exhaustive cleared-flag S4 schedules, `finals = 1`; `756` stale-`ready = 1` schedules, stale sentinel observed) | **Exact bitwise agreement**: `bf16_storage` (`bdeb0bb4c134`, `2bc760fbfff1`) matches `intermediate_bf16=True` (strict subset); `binary64_unrounded` (`37d478e487ad`, `5ce3381d0253`) matches `intermediate_bf16=False`; union equals Python's allowed set | `bf16_storage`: **exact bitwise match** (`0 ULP`, exact SHA-256 on both ranks); `binary64_unrounded`: fails `1e-2` gate vs H800 (`4,096` cells/rank, `max_abs` `0.125`/`0.125`, `max_ulp` `16`/`7`) | **Page I intermediate rounding** between `bf16_storage` and continuous `cast := id`; zero `TF32` drift; limits T08-L1..L3 below |
| `tutorial08/special` | Same (`special` BF16 `A, B`, `K_local = 64`) | Same (`6` exhaustive cleared-flag S4 schedules, `finals = 1`; `756` stale-`ready = 1` schedules, stale sentinel observed) | **Exact bitwise agreement**: both `bf16_storage` and `binary64_unrounded` produce `deb720967631` (all canonical quiet NaN `0x7fc0`), equal to Python's 1-element set | **Pass (`interp.compare`)**: `max_abs = 0, max_ulp = 0, nan_inf = 0` on both ranks (all 65,536 cells are NaN; H800 emits `0x7fff` payload vs canonical `0x7fc0`) | No mismatch under protocol comparator (NaN payload bit difference `0x7fff` vs `0x7fc0` only); limits T08-L1..L3 below |

### Classified observations against `mismatch-classification.md`

1. **No interpreter-vs-Python semantic mismatch on complete schedules:** Across all 6 tests and both ranks, every complete-run output computed by `VeriTile.Interp` and `VeriTile.Dist.Explore` matches `judge.py`'s allowed set bit-for-bit (`0 ULP`, exact SHA-256).
2. **T08 Page I intermediate-rounding boundary (`#1677` / `#1678`, not `TF32`):** In `VeriTile/Interp/Carrier/Float.lean:99`, `Binary64.algebra` sets `cast := fun _ _ _ => id`. When K19's `c_ptr : .bf16` store is serialized through `Binary64.bf16Bits` before K21 reads it (`bf16_storage`), the VeriTile interpreter produces a single allowed output per rank matching both `judge.py`'s `intermediate_bf16=True` reference and the H800 GPU result bit-for-bit on `normal` and `boundary`. When K19 and K21 are instead composed in continuous `Binary64.algebra` without BF16 storage rounding (`binary64_unrounded`), cancellation causes `2,048` cells/rank (`max_abs` `0.0625`/`0.125`, `max_ulp` `3`/`12`) on `normal` and `4,096` cells/rank (`max_abs` `0.125`/`0.125`, `max_ulp` `16`/`7`) on `boundary` to exceed the `1e-2` gate against both `bf16_storage` and H800 — matching Page I ("Intermediate range and exceptional values / per-step rounded accumulations") of [mismatch-classification.md](mismatch-classification.md). `judge.py` admits both `intermediate_bf16=True` and `intermediate_bf16=False`, so `bf16_storage` is a strict subset of `judge.py`'s allowed set on `normal` and `boundary`, while `bf16_storage ∪ binary64_unrounded` equals `judge.py`'s set identically. No `TF32` dot-input-precision mismatch (`#1681`) occurs because BF16 operands have 7 significand bits and are exact in both `Binary64` and `FP32`.
3. **T04 unquiet concurrency separation (`semantics` / non-DRF original defect):** `judge.py`'s `_explore_t04_schedules` models completed transfers only and observes 0 races. In `VeriTile.Dist.Explore` on `T04PhaseParams.launch` (`= GridCompleted.Params.launch`), the deterministic CTA-first probe (`ctaFirstProbe`) shows that for `withQuiet = false` (matching unmodified T04), all 4 CTAs finish `waitFor` while all `8` NBI transfers (`4` data + `4` header) remain in `s.pending` (exposing the `InFlight` race/fault proved in `HostReturnGrid.unquiet_data_race_and_fault`), whereas for `withQuiet = true` (repaired T04), `0` CTAs finish until deliveries complete.

### Interpreter and S4 explorer limits recorded on exact `tutorial-04-08` inputs

Every case or mode that cannot be explored directly within existing repository limits is recorded explicitly:

- **T04-L1 (K6 outside sequential `VeriTile.Interp`; unmodified K6 rejected by TritonDist frontend):** K6 (`all_to_all_kernel`) is a distributed `TritonDist.Body` (`putmem_nbi_block`, `fence`, `signal_op`, `signal_wait_until`, `__syncthreads`), not a sequential `ComputeKernel` / `QKernel`, and unmodified upstream K6 omits `__syncthreads()` at T04:233 and T04:261 (`bench/dist/tutorials/T04/Kernels.lean`). K7 (`calc_gather_index._kernel`) runs verbatim in `VeriTile.Interp`; K6 runs in `VeriTile.Dist.Explore` via `T04PhaseParams.launch` (proved equal to `GridCompleted.Params.launch` by `launch_eq_gridCompleted`).
- **T04-L2 (Exhaustive S4 combinatorial explosion on full 4-CTA K6 launch):** Running `VeriTile.Dist.Explore.explore` on the full 4-CTA K6 launch (`4` CTAs × `9–10` events + `8` NBI deliveries = `44–48` steps) hits cutoff immediately (`truncated = true`, `complete_schedules = 0` at `fuel = 8, reduce = true`). Full 3-round exploration therefore uses sound seeded sampling (`VeriTile.Dist.Explore.Sample.samples`, sound by `sampledFinals_sub`), paired with exhaustive exploration of the delivery-only combine S4 launch (`8! / 2^4 = 2,520` complete schedules, `truncated = false`, `distinct_finals = 1`).
- **T04-L3 (`DistState.putCell` closure-chain recursion limit at unpacked `H = 128`):** Running `VeriTile.Dist.Explore` with canonical `DistState.putCell` (`Function.update` in `VeriTile/Dist/State.lean:205`) at full unpacked `H = 128` writes `32 × 128 = 4,096` cells per dispatch phase (`30 × 128 = 3,840` on `boundary`) inside `deliverMemC`, overflowing the Lean interpreter's default stack (`deep recursion was detected at 'interpreter'` after ~2,985 nested `putCell` frames). Full-width `N = 128` multi-round S4 sampling therefore packs each 128-BF16 row losslessly into one 2048-bit `Nat` cell (`H = 1`, bit-for-bit isomorphic because K6 moves rows atomically with zero arithmetic), directly cross-checked on every case against an unpacked multi-cell `H = 4` S4 dispatch (`unpacked_h4_matches_row_packed = true`).
- **T04-L4 (`sourceRoundedAdmits` and `FPValue.admits` reject K7):** `t04K7.mirror 1024` uses integer `floorDiv` and pointer subtraction (`gather_index + scatter_idx - row_start`), so `Binary64.sourceRoundedAdmits`, `FPValue.admits .fp32`, and `FPValue.admits .bf16` all return `false`. `Binary64.algebra` executes K7's exact integer arithmetic cleanly.
- **T08-L1 (`sourceRoundedAdmits` and `FPValue.admits` reject K19 GEMM and K21):** `t08K19TileKernel.mirror` uses `QOp.dotAcc` and `.blockPtr` tensor-descriptor loads, and verbatim `t08K21.mirror` uses untyped `.bf16` addition (`lhs + rhs`); `Binary64.sourceRoundedAdmits`, `FPValue.admits .fp32`, and `FPValue.admits .bf16` all return `false`. Both kernels execute cleanly in `VeriTile.Interp.Binary64.algebra`.
- **T08-L2 (Band-reduced logical tile geometry in `VeriTile.Interp`):** `VeriTile.Interp.EvalOp` evaluates `TileIndex` closures through unmemoized `State.read` lookups (`> 4M` lookups per `128 × 256 × 64` tile). Because `tutorial-04-08` constructs `A[256, K_local]` and `B[512, K_local]` by uniform band replication (`row_repeat = 32, col_repeat = 64`) from `[8, K_local]`, `VeriTile.Interp` runs `t08K19TileKernel.mirror` (`ProducerMath.sourceMath`, proved equal to the K19 source slice by `t08K19_inner_eq_sourceMath`, plus BF16 epilogue) and verbatim `t08K21.mirror` on the exact `[8, K_local]` logical matrices (`BLOCK_M = 4, BLOCK_N = 4, BLOCK_K = 64`) before applying the exact `32 × 64` band expansion.
- **T08-L3 (No S4 `Launch` for unmodified 2-rank full-mesh `gemm_rs_multi_node`):** Unmodified K19 uses `sem="release"` on `tl.atomic_add` (`T08:276`, proved unordered in [T08/Contract.lean](../../../bench/dist/tutorials/T08/Contract.lean)), and unmodified 2-rank full-mesh `reduce_scatter_2d_op` (`RS:566-636`) uses host-side `cuStreamWaitValue64` (W1, no device acquire edge in S4) and `cudaMemcpyAsync` peer DMA (open peer-memory edge in [T08/REPORT.md](../../../bench/dist/tutorials/T08/REPORT.md)). The existing `RingHandoffLaunch` is fixed to `N = 4` ranks (`Fin 4`) and models the repaired single-CTA fused ring ([ring_reduce_scatter_repaired.py](../../../bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py), which is **our own newly written single-CTA fused ring, not the upstream form**), not the 2-rank unmodified full-mesh path of `tutorial-04-08`. S4 schedule exploration for T08 therefore runs exhaustively on the 4-actor single-PE handoff (`t08HandoffLaunch` mirroring `CombinedHandoff`: `6` complete schedules from cleared flags, `756` from stale `ready = 1`).

## Published 2-GPU `tutorial-04-08` result (`#1865`)

- **Result bundle:** [`results/tutorial-04-08`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/24faab982b1c8a7bb82a9988e49945f953e1c00f/results/tutorial-04-08) on `gpu-results` commit `24faab982b1c8a7bb82a9988e49945f953e1c00f` (63 files, `DONE` present, manifest SHA-256 `3e1c000dcc38806234efbc665c5ff8351c296502dfe5f81cbcd4632005d4ad77`).
- **Request:** commit `88fcd2d4e6712b8e699abc640148193943240d2a` (`batch.json`, `harness.py`, `judge.py`, and `test_tutorial_04_08.py` are byte-identical at that commit and on `main`).
- **Run:** `2026-12-16T17:44:16Z`–`17:52:12Z`; 2 × NVIDIA H800 PCIe (`sm_90`, `nodes = 1`, CUDA `12.6`, driver `565.57.01`, Python `3.11.17`, PyTorch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist 3.7.1+git7908e4ea`, `nvshmem_library 3.6.5`, `nvshmem_bindings 0.3.0`); 5 fresh repeats per test, wall time `70.67 s`–`91.65 s` per test, `devices = [0, 1]`, `nvlink = {0->1: 8, 1->0: 8}`.
- **Platform & judge replay:** `gpurun check-platform` exits `0`; [judge.py](../batches/tutorial-04-08/judge.py) exits `0` (`Tutorial 04: pass`, `Tutorial 08: pass`, `distinct = 1` across all 5 repeats on every output and rank).
- **Non-DRF caveat:** `tutorial-04-08` runs the **unmodified** upstream Tutorial 04 and Tutorial 08 kernels; matching outputs across 5 repeats are empirical evidence on this H800 NVLink pair and do **not** show race freedom (repaired variants are covered by `tutorials-repaired-001`).

| Test ID | GPU status | Repeats | Wall (s) | Distinct | Verdict vs `judge.py` | Verdict vs VeriTile interpreter |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `tutorial04/normal` | `ok` | 5 | 89.905 | 1 | `pass` (exact SHA-256, `0 ULP`) | `agree` (exact SHA-256, `0 ULP`; non-DRF original) |
| `tutorial04/boundary` | `ok` | 5 | 91.647 | 1 | `pass` (exact SHA-256, `0 ULP`) | `agree` (exact SHA-256, `0 ULP`; non-DRF original) |
| `tutorial04/special` | `ok` | 5 | 70.670 | 1 | `pass` (exact SHA-256, `0 ULP`) | `agree` (exact SHA-256, `0 ULP`; non-DRF original) |
| `tutorial08/normal` | `ok` | 5 | 71.820 | 1 | `pass` (exact SHA-256 vs `intermediate_bf16=True`) | `agree` (exact SHA-256 vs `bf16_storage`; non-DRF original) |
| `tutorial08/boundary` | `ok` | 5 | 78.687 | 1 | `pass` (exact SHA-256 vs `intermediate_bf16=True`) | `agree` (exact SHA-256 vs `bf16_storage`; non-DRF original) |
| `tutorial08/special` | `ok` | 5 | 72.469 | 1 | `pass` (`max_abs = 0, max_ulp = 0, nan_inf = 0`, all NaN `0x7fff` vs `0x7fc0`) | `agree` (`interp.compare` pass, `max_abs = 0, max_ulp = 0, nan_inf = 0`; non-DRF original) |

## Existing `gpu-results` evidence (`t08-path-001`)

Branch `gpu-results` (commit `a1e06c7ea`, request commit `e9f584b00a8f10640282c0aded32fca52e552651`, executed `2026-12-06T05:54:56Z`–`05:58:07Z`) also holds empirical 4-GPU path evidence for Tutorial 08 from batch [t08-path-001](../batches/t08-path-001/batch.json) on 4× NVIDIA H800 PCIe (`sm_90`, CUDA `12.6`, driver `565.57.01`, Python `3.11.17`, PyTorch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist 3.7.1+git7908e4ea`, `nvshmem_library 3.6.5`, `nvshmem_bindings 0.3.0`). See also [GpuInterNodeRuns.md](../../../documents/GpuInterNodeRuns.md).

| Family | Bit-identical | Within-tolerance | Failed |
| --- | ---: | ---: | ---: |
| Tutorial 08 (`t08-path-001`) | 0 | 4 | 2 |
| Total | 0 | 4 | 2 |

These 4 `ok` runs passed Tutorial 08's own `assert_close(atol=6e-2, rtol=6e-2)` check (six times looser than the protocol's `1e-2` gate) with no raw-byte comparison against a reference tensor (`reference.kind == "none"`); the 2 `Failed` runs are the predicted `runtime_error` failures on `logical_nodes/forced_ring` and `logical_nodes/forced_ring_heap_2e9`.

| Test in `t08-path-001` | Launcher / ranks | GPU status | Observed behaviour |
| --- | --- | --- | --- |
| `one_node/tutorial` | `triton-dist`, 4 ranks | `ok` | All 4 ranks reported `has_fullmesh_nvlink()=False`; all 120 calls entered `reduce_scatter_for_each_node_ring` (`nnodes=1`) and passed T08's built-in `assert_close(atol=6e-2, rtol=6e-2)`. |
| `one_node/tutorial_heap_2e9` | `triton-dist`, 4 ranks, 2e9 heap | `ok` | Identical path and `ok` completion as default heap. |
| `logical_nodes/tutorial` | `triton-dist-logical-nodes`, 2×2 ranks | `ok` | Each logical node saw one NVLink pair (`has_fullmesh_nvlink()=True`); all 120 calls entered `reduce_scatter_for_each_node` (`nnodes=2`) and passed built-in `assert_close`. Logical-node coverage only. |
| `logical_nodes/tutorial_heap_2e9` | `triton-dist-logical-nodes`, 2×2 ranks, 2e9 heap | `ok` | Identical path and `ok` completion as default heap. |
| `logical_nodes/forced_ring` | `triton-dist-logical-nodes`, 2×2 ranks, `force_ring=true` | `runtime_error` | Failed on every rank with `AttributeError: 'NoneType' object has no attribute 'data_ptr'` in `reduce_scatter_for_each_node_ring` (`out_each_node=None` when `nnodes > 1`), matching the predicted host defect. |
| `logical_nodes/forced_ring_heap_2e9` | `triton-dist-logical-nodes`, 2×2 ranks, `force_ring=true`, 2e9 heap | `runtime_error` | Same predicted `AttributeError` on every rank. |

## Pinned sources and `tutorial-04-08` manifest

The harness verifies the exact SHA-256 of each installed file from Triton-distributed `7908e4ea` before executing any kernel:

| Pinned file (`Triton-distributed@7908e4ea`) | SHA-256 |
| --- | --- |
| `tutorials/04-deepseek-infer-all2all.py` | `8b644b8256ff5c669c6b30d56b21f6eed6edab424fd28ea0b7a67d725ccd2b6e` |
| `tutorials/08-overlapping-gemm-reduce-scatter.py` | `a15ec72d117d409cbd7f08c00604eecac8e17e047e80949eb0b48121d53334cb` |
| `python/triton_dist/kernels/nvidia/reduce_scatter.py` | `3704556b50fe5341945b02b1ff28735fdea13e15f08c53f45d647ae9b89ee423` |

Batch `tutorial-04-08` (`protocol: 1`, `mode: "dist"`, `requires: {sm: 90, gpus: 2, nodes: 1, env: "triton-dist"}`, `timeout_s: 600`) defines 6 tests, each running `ranks: 2`, `launcher: "triton-dist"`, `repeats: 5`:

| Test ID | Tutorial & kernels | Geometry & input class | Outputs per rank | Status |
| --- | --- | --- | --- | --- |
| `tutorial04/normal` | T04 K6 (`all_to_all_kernel`) + K7 (`calc_gather_index`), BF16 | `M=8, N=128, G=8, topk=2, rounds=3` (`MAX_M=16 = BM`), `normal` | `topology[6]`, `gather_index[16]`, `dispatch_splits[10]`, `dispatch_buf[32,128]`, `combined[16,128]` | judged (`24faab982`) + interpreter compared (`#1889`) |
| `tutorial04/boundary` | T04 K6 + K7, BF16 | `M=5, N=128, G=4, topk=3, rounds=3` (`MAX_M=15`, non-multiple of `BM=16`), `boundary` | `topology[6]`, `gather_index[15]`, `dispatch_splits[6]`, `dispatch_buf[30,128]`, `combined[15,128]` | judged (`24faab982`) + interpreter compared (`#1889`) |
| `tutorial04/special` | T04 K6 + K7, BF16 | `M=8, N=128, G=8, topk=2, rounds=3`, `special` BF16 tokens + valid `exp_indices` in `0..7` | `topology[6]`, `gather_index[16]`, `dispatch_splits[10]`, `dispatch_buf[32,128]`, `combined[16,128]` | judged (`24faab982`) + interpreter compared (`#1889`) |
| `tutorial08/normal` | T08 K19 (`kernel_gemm_rs_producer_persistent`) + `reduce_scatter_2d_op` | `M=256, N=512, K_local=64` (`BLOCK_M=128, BLOCK_N=256, BLOCK_K=64`, 2 N-tiles/chunk, `row_repeat=32, col_repeat=64`), `normal` | `topology[6]`, `reduced[128,512]` | judged (`24faab982`) + interpreter compared (`#1889`) |
| `tutorial08/boundary` | T08 K19 + `reduce_scatter_2d_op` | `M=256, N=512, K_local=72` (non-multiple of `BLOCK_K=64`, 16-byte TMA aligned), `boundary` | `topology[6]`, `reduced[128,512]` | judged (`24faab982`) + interpreter compared (`#1889`) |
| `tutorial08/special` | T08 K19 + `reduce_scatter_2d_op` | `M=256, N=512, K_local=64`, `special` BF16 `A, B` | `topology[6]`, `reduced[128,512]` | judged (`24faab982`) + interpreter compared (`#1889`) |

### Known static and formal scope boundaries

- **Tutorial 04** ([T04 REPORT](../../../bench/dist/tutorials/T04/REPORT.md)): the batch runs unmodified K6/K7 in default BF16 mode (`ONLINE_QUANT_FP8=False`), zeroing symmetric buffers and barrier-synchronizing before round 1. Unmodified K6 lacks CTA `__syncthreads()` before `putmem_nbi_block` (T04:233) and after `fence()` (T04:261), omits `quiet()` before `signal_op` (LIT-c05), and uses `NVSHMEM_CMP_EQ` (liveness hazard across rounds). K8/K9 FP8 quantization is outside this batch; K8 has a proved scale-mask row-bound overrun when `m % 16 != 0`.
- **Tutorial 08** ([T08 REPORT](../../../bench/dist/tutorials/T08/REPORT.md)): the batch runs unmodified `gemm_rs_multi_node` from cleared initial flags (`reset_barriers()` + barrier, matching single-call cleared-flags scope) with `M=256, N=512` so two CTAs update each chunk's `workspace` counter (`tiled_n = 2`). Unmodified K19 uses `sem="release"` on `tl.atomic_add`, and `reduce_scatter_2d_op` waits via `cuStreamWaitValue64` (W1).

## Independent Python explored-schedule model and judging criteria

[judge.py](../batches/tutorial-04-08/judge.py) validates protocol-v1 bundle integrity (`DONE`, `manifest.json`, `env.json`, `--request-commit`, per-test `meta.json`, input SHA-256 checks, raw `.tensor` digests, and `distinct` repeat counts) and compares every observed rank output across all 5 repeats against an **independent Python re-implementation** of the explored-schedule model (`_explore_t04_schedules` and `_explore_t08_schedules`), now directly cross-checked against the VeriTile interpreter and S4 explorer in [compare.py](../tutorial_04_08_interp/compare.py):

- **Tutorial 04**: explores all `4! = 24` peer-CTA delivery schedules across the 2×2 rank grid for each dispatch and combine phase across 3 double-buffered rounds, together with K7's stable argsort gather index. All 24 schedules are confluent; BF16 outputs (`dispatch_buf`, `combined`) carry zero arithmetic, so finite elements require exact bit equality (`max_ulp == 0`) in addition to the protocol-v1 checks.
- **Tutorial 08**: explores producer N-tile arrival orders, K-accumulation modes (flat and `BLOCK_K=64` chunked IEEE-754 FP32), all `2! = 2` peer reduction permutations, and both K19-faithful BF16-intermediate reduction (`bf16(P_0) + bf16(P_1)`) and single-rounded FP32 reduction (`16` schedule combinations total). Outputs are checked with [compare.py](../../../scripts/interp/compare.py) (exact footprint, exact NaN/Inf positions, finite float gate `|gpu - ref| <= 1e-2 + 1e-2 * |ref|`) plus intra-band replication consistency (`row_repeat=32, col_repeat=64`) to catch torn tile writes.
- **Mismatch classification** (per [GpuExchangeProtocol.md §7](../../../documents/GpuExchangeProtocol.md#7-judging-dev-side-only)):
  - `semantics`: footprint violation, exact integer/split/index mismatch, NaN/Inf mismatch, T04 BF16 bit corruption, T08 torn band replication, or finite error beyond the BF16 tolerance band.
  - `tolerance`: finite float difference exceeding `1e-2 + 1e-2 * |ref|` while remaining within the BF16 rounding band (`0.1 + 0.05 * max(|ref|)`) with intact band replication.
  - `flaky`: more than one distinct output hash observed across the 5 repeats.
  - `environment`: `skipped_env`, `input_mismatch`, or unexpected `topology` vector.
  - `liveness` / `runtime`: `timeout` or `compile_error` / `runtime_error` on the GPU side.

## Replay and judgment commands

```sh
# 1. Build the Lean VeriTile interpreter & S4 explorer comparison module:
lake build tests.lean.dist.Tutorial0408InterpCompare

# 2. Run the VeriTile interpreter vs judge.py Python model comparison (all 6 cases):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/tutorial_04_08_interp/compare.py

# 3. Run the comparison unit tests and RED mutation checks:
PYTHONPATH=scripts python3 -B -m unittest discover -s experiments/interp_gpu/tutorial_04_08_interp -p 'test_*.py' -v

# 4. CPU-only validation of the immutable tutorial-04-08 batch, harness mocks, model, and judge:
PYTHONPATH=scripts python3 -B -m unittest discover -s experiments/interp_gpu/batches/tutorial-04-08 -p 'test_*.py'

# 5. Replay platform check and offline judgement on results/tutorial-04-08 (gpu-results 24faab982):
PYTHONPATH=scripts python3 -B -m gpurun check-platform \
  experiments/interp_gpu/batches/tutorial-04-08 <path-to-results/tutorial-04-08>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tutorial-04-08/judge.py \
  <path-to-results/tutorial-04-08> --request-commit 88fcd2d4e6712b8e699abc640148193943240d2a
```

## Verdict summary

| Tutorial | VeriTile interpreter vs `judge.py` (`#1889`) | Published 2-GPU `tutorial-04-08` (`24faab982`) | Overall verdict |
| --- | --- | --- | --- |
| Tutorial 04 (`04-deepseek-infer-all2all.py`) | **Agree** (exact SHA-256 on K7 + all 3 rounds of K6 S4; unquiet CTA-first pending-delivery witness and limits T04-L1..L4 recorded) | **Pass** (`ok` 5/5 repeats, exact SHA-256; non-DRF original reported only) | Complete (`#1889` / `#279`), non-DRF original |
| Tutorial 08 (`08-overlapping-gemm-reduce-scatter.py`) | **Agree** (`bf16_storage` exact SHA-256 match to `intermediate_bf16=True`; `bf16_storage ∪ binary64_unrounded` equals Python set; Page I intermediate-rounding gap and limits T08-L1..L3 recorded) | **Pass** (`ok` 5/5 repeats, exact SHA-256 on `normal`/`boundary`, `interp.compare` NaN pass on `special`; plus 4-GPU `t08-path-001` `a1e06c7ea`; non-DRF original reported only) | Complete (`#1889` / `#279`), non-DRF original |
