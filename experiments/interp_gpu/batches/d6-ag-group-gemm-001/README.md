# `d6-ag-group-gemm-001` -- D6 End-to-End Original and Repaired GPU Batch

Protocol-1 distributed GPU batch for Issue `#1943` (owner list 40 item 16; owner
list 39 decision 6; DL-52 `#1929`; Refs `#1446`, `#1922`). Measurements are
pending; only a GPU result bundle at the merged request commit supplies
empirical evidence. Existing GPU batches (including `moe-coop-launch-002`, which
exercises only the D6 copy-and-barrier step) are left unmodified.

## Scope and pinned sources

Every test runs on one idle NVLink pair (`sm_90`, `gpus=2`, `nodes=1`,
`env="triton-dist"` at `7908e4ea`, 3 fresh 2-rank repeats) and invokes the full
host forward entry (`create_ag_group_gemm_context` + `ag_group_gemm`: routing
kernels `calc_sorted_gather_index_kernel` and `threadblock_swizzle_ag_moe_kernel`,
gather, and grouped-GEMM consumer `kernel_consumer_m_parallel_scatter_group_gemm`).

Before launching any kernel, [harness.py](harness.py) verifies the exact SHA-256
digest of every vendored D6 file and every imported `triton_dist` support module:

| Source file | Pin | SHA-256 |
| --- | --- | --- |
| [allgather_group_gemm.py](../../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm.py) | Vendored original (with 3-line header) | `1cd2b4c722ae0c91643634c152a7616651052a6f395e236e97cbeccc7362074e` |
| `python/triton_dist/kernels/nvidia/allgather_group_gemm.py` | Upstream `7908e4ea` body (stripped) | `b8e743943486dd1b73f5eeec599d1242510ec29ea95e9ace13233cf9af963b3a` |
| [allgather_group_gemm_fixed.py](../../../../bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py) | Vendored repaired | `221cad86eed14aace295b8e360bee8a232aa524daa1f44875c973a54f120f935` |
| `triton_dist/utils.py` | Installed `7908e4ea` | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| `triton_dist/kernels/nvidia/common_ops.py` | Installed `7908e4ea` | `a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979` |
| `triton_dist/kernels/nvidia/allgather.py` | Installed `7908e4ea` | `cc307dad7c15462897158bf2600632c7795dca820393dd7555aae5ab33ba99c7` |
| `triton_dist/kernels/nvidia/threadblock_swizzle_ag_moe_triton.py` | Installed `7908e4ea` | `3c410b39955401dd862d757281191962eb8f08cb5ef8a23a04acfd101f46a81f` |

### Repaired line ranges (`allgather_group_gemm_fixed.py` vs `allgather_group_gemm.py`)

- `allgather_group_gemm_fixed.py:427-435`: adds `gather_input(a, ctx)` checking
  default process-group rank/size and running synchronous
  `torch.distributed.all_gather_into_tensor(..., async_op=False)` on the current
  compute stream.
- `allgather_group_gemm_fixed.py:440-441` (replacing `allgather_group_gemm.py:431-452`, `464`, `498-501`):
  replaces the asynchronous bootstrap/communication-stream producer and post-launch
  stream joins with `local_ag_buffer = gather_input(a, ctx)` followed by the
  `#190` Q2 (b1) guard `if ctx.K % ctx.BLOCK_K != 0: raise ValueError(...)` before
  routing and consumer launch.
- `allgather_group_gemm_fixed.py:578-585` (removing `allgather_group_gemm.py:597-598` and `602-605`):
  removes the `segment_start`/`segment_end` loads, `dl.wait(..., "gpu", "acquire")`,
  the following `__syncthreads()`, and `dl.consume_token` from
  `kernel_consumer_m_parallel_scatter_group_gemm` while retaining the ABI argument
  list.

## Inputs, exact comparison, `launch_mode` layout, and race-freedom caveat

- Inputs `A` and `B` are generated as `int8` integers in `[-2, 2]` and cast to
  `fp16` on device (`input_cast="fp16"`), so every input, product, partial sum,
  and final dot product (magnitude at most `192 * 4 = 768 < 2048`) is exactly
  representable in FP16 with zero rounding.
- [judge.py](judge.py) compares the grouped-GEMM output `c` **byte-for-byte**
  against a deterministic exact host grouped-GEMM reference. Because the integer
  inputs make the computation exact, any byte difference cannot be rounding and
  is reported as a `value_mismatch` failure (with `max_abs`, exit `1`); tolerance
  classes are not used in this batch (FP rounding claims belong to `#1677-#1691`).
- [judge.py](judge.py) also checks bit-identity across all 3 fresh repeats on
  `c`, `ntiles`, `expert_ids`, `launch_mode`, and `refusal`, and checks the
  captured routing tables (`sorted_token_ids`, `expert_ids`, `tiled_m`, `ntiles`)
  on every repeat against a deterministic host routing reference respecting
  relaxed-atomic intra-bucket permutations.
- **Note on `launch_mode` layout:** in this batch `launch_mode` is an 8-element
  `int32` vector `(rank, world_size, all_gather_method, variant_code, triton_major,
  triton_minor, support_cooperative, options_cooperative)`, distinct from the
  10-element `launch_mode` vector recorded by `moe-coop-launch-002`.
- **A GPU pass shows nothing about race freedom.** Passing tests on H800 never
  establish schedule-universal race freedom for either the original or repaired
  code.

## Predicted verdicts

| Test ID | Variant | Geometry (`ranks=2`, `E=4`, `topk=2`, `BM=128`, `BN=128`, `BK=64`) | Predicted verdict & ledger reference |
| --- | --- | --- | --- |
| `d6/original/normal` | `original` | `ntokens_per_rank=128` (`M=512`), `N=128`, `K=128` (`2*BK`), `elems_per_rank=16384` (`2*8192`) | **Observational pass or stale-payload mismatch.** D6 ledger row finding (I) ([TargetLedger.md](../../../../documents/TargetLedger.md), [REPORT.md](../../../../bench/dist/moe/allgather_group_gemm/REPORT.md)): intra-node full-mesh pull may read before nonzero CTA 1 finishes copying (`allgather_group_gemm.py:65-70, 81-82`; `allgather.py:121-123`); original also relies on undocumented host-driver writes polled by device-scope acquire (`I6/W2`). A pass shows nothing about race freedom. |
| `d6/original/boundary` | `original` | `ntokens_per_rank=65` (`M=260`), `N=144` (N-tail), `K=192` (`3*BK`), `elems_per_rank=12480` (`> 8192`, partial CTA-1 block) | **Observational pass or stale-payload mismatch.** Same D6 finding (I) and `I6/W2` caveats as `d6/original/normal`, plus non-divisible `M`, N-tail masking, and 3 K-tiles (`BK \| K`). A pass shows nothing about race freedom. |
| `d6/repaired/normal` | `repaired` | `ntokens_per_rank=128` (`M=512`), `N=128`, `K=128` (`2*BK`) | **Predicted pass.** Synchronous same-stream `all_gather_into_tensor` before routing and indexed GEMM (`allgather_group_gemm_fixed.py:427-435, 440-441, 578-585`); consumer proved under A20 `d6_fixed_allgather_gathered` and named premises (`RoutingTables`, `HostLaunch`, `LaunchBuffers`), Part 1 routing proved on functional model, Part 2 external swizzle open under `#1446`. Exact byte-for-byte check on integer-exact FP16 inputs; a pass shows nothing about race freedom. |
| `d6/repaired/boundary` | `repaired` | `ntokens_per_rank=65` (`M=260`), `N=144` (N-tail), `K=192` (`3*BK`, `BK \| K`) | **Predicted pass.** Same repaired path on non-divisible `M`, N-tail, and 3-tile `K` where `BK \| K`. Exact byte-for-byte check on integer-exact FP16 inputs; a pass shows nothing about race freedom. |
| `d6/repaired/refusal_k_not_div_bk` | `repaired_refusal` | `ntokens_per_rank=64` (`M=256`), `N=128`, `K=96` (`BK=64` does not divide `K`) | **Predicted expected refusal.** Repaired host raises `ValueError("BLOCK_K must divide K: ...")` at `allgather_group_gemm_fixed.py:441` before routing or consumer launch (`sort_calls=0`, `consumer_calls=0`), recorded deterministically in `refusal`. Exercises `#190` Q2 (b1) guard for D6 `model counterexample` `tail_undef_changes_output`. |

## Offline judging and self-test

```sh
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/d6-ag-group-gemm-001/judge.py \
    <bundle-dir> --request-commit <40-hex>
env -u PYTHONPATH python3 -B -m unittest discover \
    -s experiments/interp_gpu/batches/d6-ag-group-gemm-001 -p 'test_*.py' -v
```

See [GpuExchangeProtocol.md](../../../../documents/GpuExchangeProtocol.md) for
protocol-1 execution, DL-03 platform evidence, and A8 judging rules.
