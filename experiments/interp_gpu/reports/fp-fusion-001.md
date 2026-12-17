# Floating-point fusion sweep on sm_90 (`fp-fusion-001`)

[GPU Issue #2021](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2021) · [Batch Issue #1676](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1676) · [Batch PR #1726](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1726) · [Batch manifest](../batches/fp-fusion-001/batch.json) · [Batch README](../batches/fp-controls/README.md) · [Controls](../batches/fp-controls/controls.py) · [Judge](../batches/fp-controls/judge.py) · [Unit tests](../batches/fp-controls/test_controls.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: MEASURED. Accepted as a GPU result** ([GPU issue #2021](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2021#issuecomment-7806889830), coordinator GPU judgement (delegated), 2026-12-17). The request had no predicted verdicts, so this judgement records the measurement. The bundle [`results/fp-fusion-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/0c468801c025a2a362f7e02ea7cf4522d3842da5/results/fp-fusion-001) is on `gpu-results` commit `0c468801c025a2a362f7e02ea7cf4522d3842da5` (`0c468801c`), request commit `9841961a8bcc535a46089753900f2829e4227537` (`9841961a8`). `gpurun check-platform` passes (`exit 0`), and [judge.py](../batches/fp-controls/judge.py) accepts the bundle and every stage record, exiting `1` to report mismatches and unavailable cases (an invalid bundle would exit `2`). **Disabling fusion changes the compiled output, but it does not bring the GPU closer to the interpreter.** Across the 506 GPU-bound cases in each setting, `default` (fusion on) produces **32** mismatches (40 failed tensors, 2,015 failed cells) and `no-fusion` (`enable_fp_fusion=False`) produces **34** mismatches (43 failed tensors, 2,219 failed cells), with **3** unavailable cases (`B1/rms_rbe_matmul_rotary`) in each setting. Between the two settings, 357 of the 503 compiled cases are bit-identical and 146 differ (213 of 730 tensors); disabling fusion moves 2 cases across the gate (`C2/rotary_emb/special` and `C2/rotary_transform/special` gain NaN/Inf-position mismatches), and no case gets better. Against `seq-full-001` on Triton 3.5.1 ([seq-full-001.md](seq-full-001.md)), 498 of the 503 compiled cases are byte-identical under the default setting and 5 differ, with identical verdicts. Nothing in this bundle is called a bug, and this report states no claim boundary for FP-04 (`#1680`).

## `fp-fusion-001` GPU result

- **Result bundle:** [`results/fp-fusion-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/0c468801c025a2a362f7e02ea7cf4522d3842da5/results/fp-fusion-001) on `gpu-results` commit `0c468801c025a2a362f7e02ea7cf4522d3842da5` (parent `1f7ec3dd6`, the `t08-producer-fixed-001` publication; ancestor of `gpu-results` head `bdace53a1`): 4,499 files, 4,157,434 bytes, `DONE` present, manifest SHA-256 `f6926ae524306c7174a11c03ffc6192eb59444b304138663a0d3b420c6bdd51b`. These counts match the GPU-side publication comment. All 1,460 tensor files were re-hashed on the development side against the SHA-256 recorded in their `meta.json`: 0 mismatches and no unlisted tensor.
- **Request:** commit `9841961a8bcc535a46089753900f2829e4227537` (`9841961a8`), an ancestor of fork `main` `57dd8fa54`. The `fp-controls`, `fp-fusion-001`, and `seq-full-001` batch directories are identical at both commits. The issue body carries the three machine-read lines and has 0 content edits.
- **Tools and references:** Judged from a source export of `9841961a8` (with no checkout). `controls.py --check` regenerates all three requests (`1,012` / `4` / `1` tests) and matches the tracked copies (`exit 0`); the 9 `fp-controls` unit tests pass. Interpreter references come from an existing development-side replay of `seq-full-001`: all 1,003 tensors match the digests pinned in [`seq-full-001/references.json`](../batches/seq-full-001/references.json) (`ee0091d8…`), and the judge re-checks each digest on read.
- **Run and timing:** 2026-12-17, `07:06:06` to `07:49:01` UTC; `batch_id: "fp-fusion-001"`, `protocol: 1`, `mode: "compare"`, `request_commit: "9841961a8bcc535a46089753900f2829e4227537"`, `env_mismatch: []`, `limits_exceeded: []`. Required cases present: `1,012` of `1,012` (`1,006` `ok` and `6` `compile_error`), with test set, input SHA-256 of every test, output inventory, dtype, and shape verified by the judge. Each test took at most `4.9 s` against `timeout_s: 120`, with no timeouts.
- **Compile options and `FP_CONTROL` stage records:** `meta.json.compile_options` is `{}` on all 506 `default` tests and `{"enable_fp_fusion": false}` on all 506 `no-fusion` tests, for every status. All `1,038` `FP_CONTROL` stage records are consistent: every `ok` case has the expected kernel sequence, effective `enable_fp_fusion` is `true` in `default` and `false` in `no-fusion`, default dot precision is `tf32`, and `num_warps` and `num_stages` are equal across the two settings for each case.
- **Environment (`env.json`):** 1 visible GPU, `NVIDIA H800 PCIe` (`sm_90`), `nodes` `1`, Triton `3.7.1`, `triton_dist` `null`, torch `2.12.1+cu126`, CUDA `12.6`, driver `565.57.01`. The GPU side reports `TRITON_F32_DEFAULT` unset.
- **Platform record (DL-03, `meta.json.platform`):** present in all 1,012 tests. `gpurun check-platform` passes (`exit 0`).
- **Physical GPU:** physical GPU 3 (`CUDA_VISIBLE_DEVICES=3`, with no other compute processes at launch). The bundle records only CUDA-visible index `[0]`.
- **Judge:** `experiments/interp_gpu/batches/fp-controls/judge.py fp-fusion-001 <bundle> --refs <replay>` (invoked through `judge.judge(...)` with the request commit passed explicitly on the source export) exits `1`.

## Per-setting summary

| Setting | Cases | Unavailable | Mismatches | Failed tensors | Failed cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| `default` (Triton default, fusion on) | 506 | 3 | **32** | 40 | 2,015 |
| `no-fusion` (`enable_fp_fusion=False`) | 506 | 3 | **34** | 43 | 2,219 |

**Unavailable cases (both settings):** `B1/rms_rbe_matmul_rotary` (`normal`, `boundary`, and `special`). Each is a `CompilationError` at the `get_freq_multi_tokens` call, ending in `KeyError: (int32, float32)` — the same three cases that failed to compile on Triton 3.5.1 in `seq-full-001` ([seq-full-001.md](seq-full-001.md)). They are listed as unavailable, never as agreement.

## Mismatch lists (`default` and `no-fusion`)

- **`default` (32 cases, 40 tensors, 2,015 failed cells):** exactly the 32 mismatching cases and 40 tensors of `seq-full-001` (Triton 3.5.1), with `1,995` NaN/Inf-position cells and `20` finite gate cells:
  - Gate failures without NaN/Inf involvement: `C2/chunk_bwd_dqkg/normal` (`dq` 3, `dk` 4, `dg` 1) and `C2/chunk_bwd_dqkg/boundary` (`dq` 2, `dk` 2). This is the TF32 class; these outputs are byte-identical to the `fp-dot-001` `default` arm ([fp-dot-001.md](fp-dot-001.md), `#2022`).
  - Mixed gate and NaN/Inf failures: `A2/layernorm_fwd_triton/special` (`Y`: 6 gate cells + 2 NaN/Inf cells) and `A2/rmsnorm_fused_llama/special` (`Y`: 2 gate cells + 2 NaN/Inf cells).
  - The other 28 cases are `special`-input NaN/Inf-position mismatches only. They include the 11 FMA-class tensors attached to `#1680`: `chunk_gate_recurrence` `O`, `fused_recurrent_hgrn` `o` and `ht`, the rope and rotary rows, and `diag_ssm_triton` backward ×4.
- **`no-fusion` (34 cases, 43 tensors, 2,219 failed cells):** the same 32 cases plus 2 new cases, with higher cell counts in 5 shared cases and no cell count falling:
  - **New cases (+2 cases, +3 tensors, +4 NaN/Inf-position cells):** `C2/rotary_emb/special` (`K` 1 cell, `Q` 2 cells) and `C2/rotary_transform/special` (`OUT` 1 cell).
  - **Shared cases with rising cell counts (5 cases, 6 tensors, +200 cells):** `A1/fifth_order_sph_harmonics/special` `output_ptr` (`9 → 10`), `C2/chunk_gate_recurrence/special` `O` (`1,829 → 2,021`), `C2/fused_recurrent_hgrn/special` `o` (`4 → 5`), `C2/schedules/diag_ssm_triton_backward_complex/special` `grad_s_ptr` (`3 → 4`) and `grad_x_ptr` (`1 → 2`), and `C2/schedules/diag_ssm_triton_forward_complex/special` `y_ptr` (`7 → 11`).
  - **No cell count falls.**

| Case | Output | `default` NaN/Inf | `default` Gate | `default` Total | `no-fusion` Total | Change (`no-fusion` vs `default`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `A1/fifth_order_sph_harmonics/special` | `output_ptr` | 9 | 0 | 9 | 10 | +1 |
| `A1/geglu_tanh_triton_bwd/special` | `a` | 2 | 0 | 2 | 2 | 0 |
| `A2/layernorm_fwd_triton/special` | `Y` | 2 | 6 | 8 | 8 | 0 |
| `A2/rmsnorm_fused_llama/special` | `Y` | 2 | 2 | 4 | 4 | 0 |
| `B1/bgmv_shrink_kernel/special` | `out_ptr` | 2 | 0 | 2 | 2 | 0 |
| `B1/lora_expand_gemv/special` | `out_ptr` | 4 | 0 | 4 | 4 | 0 |
| `C1/token_attn_llama2/special` | `Att_Out` | 1 | 0 | 1 | 1 | 0 |
| `C1/triton_attention_bwd_preprocess/special` | `Delta` | 10 | 0 | 10 | 10 | 0 |
| `C1/triton_attention_bwd_preprocess_shifted/special` | `Delta` | 7 | 0 | 7 | 7 | 0 |
| `C2/chunk_bwd_dqkg/normal` | `dq` | 0 | 3 | 3 | 3 | 0 |
| `C2/chunk_bwd_dqkg/normal` | `dk` | 0 | 4 | 4 | 4 | 0 |
| `C2/chunk_bwd_dqkg/normal` | `dg` | 0 | 1 | 1 | 1 | 0 |
| `C2/chunk_bwd_dqkg/boundary` | `dq` | 0 | 2 | 2 | 2 | 0 |
| `C2/chunk_bwd_dqkg/boundary` | `dk` | 0 | 2 | 2 | 2 | 0 |
| `C2/chunk_bwd_dqkg/special` | `dk` | 2 | 0 | 2 | 2 | 0 |
| `C2/chunk_delta_fwd/special` | `corrected` | 17 | 0 | 17 | 17 | 0 |
| `C2/chunk_gate_recurrence/special` | `O` | 1,829 | 0 | 1,829 | 2,021 | +192 |
| `C2/chunk_gated_attention/special` | `o` | 1 | 0 | 1 | 1 | 0 |
| `C2/chunk_linear_attn/special` | `history` | 2 | 0 | 2 | 2 | 0 |
| `C2/chunk_retention/special` | `h` | 3 | 0 | 3 | 3 | 0 |
| `C2/chunk_retention/special` | `final_state` | 1 | 0 | 1 | 1 | 0 |
| `C2/chunk_retention_ops/special` | `h` | 1 | 0 | 1 | 1 | 0 |
| `C2/fused_recurrent_hgrn/special` | `o` | 4 | 0 | 4 | 5 | +1 |
| `C2/fused_recurrent_hgrn/special` | `ht` | 3 | 0 | 3 | 3 | 0 |
| `C2/fused_recurrent_retention/special` | `o` | 8 | 0 | 8 | 8 | 0 |
| `C2/fused_rwkv6_kernel/special` | `o` | 42 | 0 | 42 | 42 | 0 |
| `C2/fused_rwkv6_kernel/special` | `ht` | 12 | 0 | 12 | 12 | 0 |
| `C2/rope_embedding/special` | `Q` | 1 | 0 | 1 | 1 | 0 |
| `C2/rope_transform/special` | `q_ptr` | 1 | 0 | 1 | 1 | 0 |
| `C2/rotary_emb/special` | `K` | — | — | 0 (pass) | 1 | +1 (new, NaN/Inf) |
| `C2/rotary_emb/special` | `Q` | — | — | 0 (pass) | 2 | +2 (new, NaN/Inf) |
| `C2/rotary_transform/special` | `OUT` | — | — | 0 (pass) | 1 | +1 (new, NaN/Inf) |
| `C2/rotary_transform_ops/special` | `OUT` | 1 | 0 | 1 | 1 | 0 |
| `C2/schedules/chunk_gla_fwd_split/special` | `A` | 1 | 0 | 1 | 1 | 0 |
| `C2/schedules/diag_ssm_triton_backward/special` | `grad_lambda_ptr` | 3 | 0 | 3 | 3 | 0 |
| `C2/schedules/diag_ssm_triton_backward_complex/special` | `grad_s_ptr` | 3 | 0 | 3 | 4 | +1 |
| `C2/schedules/diag_ssm_triton_backward_complex/special` | `grad_x_ptr` | 1 | 0 | 1 | 2 | +1 |
| `C2/schedules/diag_ssm_triton_backward_complex/special` | `grad_lambda_ptr` | 5 | 0 | 5 | 5 | 0 |
| `C2/schedules/diag_ssm_triton_forward_complex/special` | `y_ptr` | 7 | 0 | 7 | 11 | +4 |
| `C2/schedules/fast_rope_embedding_backward/special` | `Q` | 4 | 0 | 4 | 4 | 0 |
| `C2/schedules/fused_recurrent_delta_backward/special` | `dq` | 2 | 0 | 2 | 2 | 0 |
| `C2/schedules/rope_transform_backward/special` | `k_ptr` | 1 | 0 | 1 | 1 | 0 |
| `C2/streamk_matmul/special` | `C` | 1 | 0 | 1 | 1 | 0 |
| **Total** | **40 / 43 failed tensors** | **1,995** | **20** | **2,015** | **2,219** | **+204** |

## Fusion on vs off byte-identity

Across the 503 cases (730 tensors) that compiled in both settings:

| Comparison | Cases | Tensors | Notes |
| --- | ---: | ---: | --- |
| Bit-identical between `default` and `no-fusion` | **357** | 517 | Exact raw byte equality on every output tensor. |
| Differing between `default` and `no-fusion` | **146** | 213 | Median difference `6 ULP`; largest difference `15,530 ULP` on near-zero values (`C2/chunk_gate_recurrence/normal2` `O`, `max_abs` `4.8e-7`). Moves only 2 cases across the gate (`C2/rotary_emb/special` and `C2/rotary_transform/special` gain NaN/Inf-position mismatches). No case gets better. |
| Total compiled cases | **503** | 730 | Excludes the 3 `B1/rms_rbe_matmul_rotary` compile errors (`3` tensors). |

## Triton 3.5.1 → 3.7.1 (`default` setting)

Comparing `seq-full-001` (Triton 3.5.1, [seq-full-001.md](seq-full-001.md)) with `fp-fusion-001` `default` (Triton 3.7.1) across the 503 cases that compile under both releases:

| Comparison | Cases | Notes |
| --- | ---: | --- |
| Byte-identical between Triton 3.5.1 and 3.7.1 | **498** | Identical raw output bytes. |
| Differing between Triton 3.5.1 and 3.7.1 | **5** | `C2/rotary_transform_ops` (`normal`, `boundary`, `special`) and `examples/HyperConnectionsDepthDispatchScalar` (`normal`, `normal2`). None of the 5 changes a verdict. |
| Verdict change | **0** | Mismatch sets are identical (the same 32 cases, 40 tensors, and 2,015 failed cells). |

## What the bundle does and does not show

| Claim | What the bundle shows |
| --- | --- |
| The fusion setting reaches the compiler | Yes. Every stage record shows the requested effective flag, and outputs differ in 146 of 503 cases. |
| Disabling fusion removes the interpreter mismatches | **No.** 34 mismatches without fusion against 32 with the default. All 11 FMA-class tensors still mismatch, and some have more cells. |
| Which instruction causes a difference | Not shown. The sweep does not attribute a discrepancy to a particular instruction, and no machine code is examined. |
| Agreement with an FP32 one-rounding-per-operation model | Not tested. The reference is the interpreter's binary64 carrier, not a per-operation FP32 model. |
| The 55 unbound inventory entries | Not covered (interpreter-only). |
| Beyond one H800, Triton 3.7.1 and these inputs | Not claimed. |

## Cross-references (`#1676` and `#1677–#1691`)

- **`#1676`, deliverable 1:** met. Every GPU-bound registered case ran in both settings, with mismatch counts for each setting (`32` / `34`) and the Triton release, compile options, and DL-03 facts recorded.
- **`#1680` (FP-04):** acceptance bullet 3 ("runs every task in both settings and reports the mismatch count for each") is measured: `32` (`default`) and `34` (`enable_fp_fusion=False`), with `3` unavailable in each. Any claim-boundary disposition belongs to `#1680` and is not stated here.
- **`#1688` (FP-14):** `30` of the `32` `default` mismatches involve NaN/Inf positions on `special` inputs (`28` of them NaN/Inf-only), and so do `32` of the `34` `no-fusion` mismatches (all except the two `C2/chunk_bwd_dqkg` cases).
- **`#1690` (FP-17):** under the default setting, outputs are byte-identical between Triton 3.5.1 and 3.7.1 in `498` of `503` cases, and verdicts are identical.
- **No other ticket in `#1677–#1691` is informed by `fp-fusion-001`.** (The `C2/chunk_bwd_dqkg` `normal`/`boundary` outputs are byte-identical to `fp-dot-001` `default`; see [fp-dot-001.md](fp-dot-001.md) / `#2022` for the dot-precision control.)

## Validation and replay

```sh
# CPU-only validation of the paired fp-controls requests and unit tests (9 tests):
python3 -B experiments/interp_gpu/batches/fp-controls/controls.py --check
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/fp-controls -p 'test_*.py'

# Replay the judgement of fp-fusion-001 (#2021): check out request commit 9841961a8,
# extract results/fp-fusion-001 from gpu-results commit 0c468801c, and point REFS at
# a seq-full-001 interpreter replay matching seq-full-001/references.json:
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/fp-fusion-001 <path-to-results/fp-fusion-001>
# Expected exit code 1 (reports mismatches and unavailable cases; invalid bundle exits 2):
python3 -B experiments/interp_gpu/batches/fp-controls/judge.py \
  fp-fusion-001 <path-to-results/fp-fusion-001> --refs <path-to-seq-full-001-replay>
```
