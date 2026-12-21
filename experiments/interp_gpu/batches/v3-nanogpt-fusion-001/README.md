# V3.9 nanoGPT Fusion GPU Agreement Batch (`v3-nanogpt-fusion-001`, Refs #257)

> **Status:** The owner selected option (a) for item 14 (owner list 63 item 1, 2026-12-21). The batch is
> requested as `[gpu] v3-nanogpt-fusion-001` after it lands on `main`; no GPU result bundle is attached yet.
>
> **GPU occupancy:** one GPU (`gpus: 1`), mode `agree`, no timing measured. It may run on a partially
> occupied H800 with enough free memory; no exclusive pair is needed (owner list 63 item 5).

## Overview

This Protocol-1 `mode: "agree"` batch compares two-pass non-fused nanoGPT Triton pipelines
(`original`) against single-pass fused matmul-epilogue Triton kernels (`candidate`) on one
visible sm_90 GPU in the `triton` environment (`enable_fp_fusion = False`), matching the
formal equivalence proofs in [bench/equiv/nanogpt_fusion/Equiv.lean](../../../../bench/equiv/nanogpt_fusion/Equiv.lean)
and [bench/equiv/nanogpt_fusion/Kernels.lean](../../../../bench/equiv/nanogpt_fusion/Kernels.lean):

1. **Pair 1 (`linear_gelu`): Linear → exact-erf GELU (`MLP.c_fc` → `nn.GELU()`)**
   - `original`: two-pass `linearToScratch` ([linear.py](../../../../bench/nanogpt/linear/triton/linear.py)`::_dot`)
     writing intermediate FP32 scratch `z`, followed by 1D `geluPass`
     ([kernels.py](../../../../bench/nanogpt/gelu/triton/kernels.py)`::gelu_forward`).
   - `candidate`: single-pass `fused_linear_gelu_kernel` ([kernels_triton.py](kernels_triton.py))
     computing matmul + optional bias + exact-erf GELU directly into `y`.
2. **Pair 2 (`linear_residual`): Linear → Residual Add (`dropout = 0.0`, `c_proj` → `Block.forward`)**
   - `original`: two-pass `linearToScratch` writing scratch `z`, followed by 1D
     `residual_add_kernel` ([kernels_triton.py](kernels_triton.py)) computing `res + z -> y`.
   - `candidate`: single-pass `fused_linear_residual_kernel` ([kernels_triton.py](kernels_triton.py))
     computing `res + (v + b)` (or `res + v`) directly into `y`.
3. **Deterministic Negative Controls (mirroring `Equiv.lean`):**
   - `linear_gelu/negative_dropped_gelu` (1A): drops the GELU epilogue (`_dot` writing directly to `y`).
   - `linear_gelu/negative_tanh_gelu` (1B): substitutes the cubic-tanh GELU approximation
     (`2 * tl.sigmoid(2 * u) - 1`, `fused_linear_tanh_gelu_kernel`) for exact-erf GELU.
   - `linear_residual/negative_dropped_residual` (2A): drops the residual addition epilogue
     (`_dot` writing directly to `y`).

All kernels launch with `compile_options: {"enable_fp_fusion": false}` (`enable_fp_fusion=False`
on every Triton call) so compiler FP contraction does not silently alter epilogue rounding.

## Pinned Sources (SHA-256)

`harness.py` verifies every pinned source file by raw-byte SHA-256 before loading or launching
any kernel:

| Source file | Role | SHA-256 |
| --- | --- | --- |
| [bench/equiv/nanogpt_fusion/kernels.py](../../../../bench/equiv/nanogpt_fusion/kernels.py) | Pure-Python CPU spec reference & witness formulas | `b9087f94df54f7a43fe859c175c15e64606be8beae700d8590b7d5ab55941c17` |
| [bench/equiv/nanogpt_fusion/Kernels.lean](../../../../bench/equiv/nanogpt_fusion/Kernels.lean) | Formal Triton DSL definitions for all 7 kernels | `728269b25b9385249612bba7f028d0f50fcaf9e3548e2e60cbb8836b55064f3c` |
| [bench/nanogpt/linear/triton/linear.py](../../../../bench/nanogpt/linear/triton/linear.py) | Upstream Triton `_dot` kernel (pass 1 & dropped-epilogue controls) | `cdf3a30beed945445d3a1b5d3e3b6bb366bddb4eb7e47057f91ffa8dfdbd5ff0` |
| [bench/nanogpt/gelu/triton/kernels.py](../../../../bench/nanogpt/gelu/triton/kernels.py) | Upstream Triton `gelu_forward` kernel (Pair 1 pass 2) | `d585f2ec4566788e29ddcb32708d1540c6c97312fee34b5cf3a799685f5ce4d6` |

## Test Matrix and Tolerances

Output tensors are FP32 `[rows, outputs]` pre-filled with sentinel `0x7fc0dead`. Every test
requires zero untouched sentinel cells on both `original` and `candidate`, and finite outputs.

| Test ID | Role | `(rows, inputs, outputs, block)` | Bias | Input class / dtype | Judge Gate | Lean Reference |
| --- | --- | --- | --- | --- | --- | --- |
| `linear_gelu/exact_small` | positive | `(2, 2, 2, 2)` | yes | `int32` exact witness → `fp32` | `fp32_strict_4ulp` (`strict == 0`, `max_ulp <= 4`) | `Check.lean:client_pair1_concrete_2x2_bias` |
| `linear_gelu/nobias_padded` | positive | `(2, 2, 2, 4)` | no | `int32` exact witness → `fp32` | `fp32_strict_4ulp` (`strict == 0`, `max_ulp <= 4`) | `Check.lean:client_pair1_concrete_2x2_nobias_padded` |
| `linear_gelu/normal` | positive | `(32, 64, 64, 64)` | yes | `fp32` `normal` | `fp32_strict_4ulp` (`strict == 0`, `max_ulp <= 4`) | `Equiv.lean:pair1_ordinary_launch_equiv` |
| `linear_gelu/boundary` | positive | `(13, 37, 19, 64)` | yes | `fp32` `boundary` | `fp32_strict_4ulp` (`strict == 0`, `max_ulp <= 4`) | `Equiv.lean:pair1_ordinary_launch_equiv` |
| `linear_gelu/negative_dropped_gelu` | negative | `(2, 2, 2, 2)` | yes | `int32` exact witness → `fp32` | Must disagree (`gate > 0`, `max_abs > 1e-2`) | `Equiv.lean:neg_pair1_dropped_gelu_not_equiv` |
| `linear_gelu/negative_tanh_gelu` | negative | `(16, 32, 32, 32)` | yes | `fp32` `normal` | Must disagree (`strict > 0`, `max_abs > 1e-4`, `max_ulp > 100`) | `Equiv.lean:neg_pair1_tanh_gelu_not_equiv` |
| `linear_residual/exact_small` | positive | `(2, 2, 2, 2)` | yes | `int32` exact witness → `fp32` | `exact_0ulp` (`max_abs == 0`, `max_ulp == 0`, bit-identical) | `Check.lean:client_pair2_concrete_2x2_bias` |
| `linear_residual/nobias_padded` | positive | `(2, 2, 2, 4)` | no | `int32` exact witness → `fp32` | `exact_0ulp` (`max_abs == 0`, `max_ulp == 0`, bit-identical) | `Check.lean:client_pair2_concrete_2x2_nobias_padded` |
| `linear_residual/normal` | positive | `(32, 64, 64, 64)` | yes | `fp32` `normal` | `fp32_strict_2ulp` (`strict == 0`, `max_ulp <= 2`) | `Equiv.lean:pair2_ordinary_launch_equiv` |
| `linear_residual/boundary` | positive | `(13, 37, 19, 64)` | yes | `fp32` `boundary` | `fp32_strict_2ulp` (`strict == 0`, `max_ulp <= 2`) | `Equiv.lean:pair2_ordinary_launch_equiv` |
| `linear_residual/negative_dropped_residual` | negative | `(2, 2, 2, 2)` | yes | `int32` exact witness → `fp32` | Must disagree (`gate > 0`, `max_abs > 1e-2`) | `Equiv.lean:neg_pair2_dropped_residual_not_equiv` |

## Reference Status and Witness Ties

- This `mode: "agree"` batch compares `original` and `candidate` directly on GPU with no
  GPU-side reference (`reference_requested: false` unless `--references` is passed to `judge.py`).
- By default, `judge.py` also runs a Python/CPU arithmetic sanity check against
  [bench/equiv/nanogpt_fusion/kernels.py](../../../../bench/equiv/nanogpt_fusion/kernels.py)
  (verified by SHA-256). This check is a **Python/CPU specification reference** and is **not**
  Lean interpreter execution; `judge.py` records this explicitly in `cpu_reference_source`.
- The four `exact_small` / `nobias_padded` cases use exact `int32` input generator seeds
  reproducing `witnessX = [[1, 2], [-1, 1]]`, `witnessW = [[1, -1], [2, 1]]`, `witnessB = [0, 1]`,
  and `witnessRes = [[5, -2], [3, 4]]` from
  [bench/equiv/nanogpt_fusion/Check.lean](../../../../bench/equiv/nanogpt_fusion/Check.lean)
  (`client_pair1_concrete_2x2_bias`, `client_pair1_concrete_2x2_nobias_padded`,
  `client_pair2_concrete_2x2_bias`, `client_pair2_concrete_2x2_nobias_padded`), verified in
  [test_v3_nanogpt_fusion_001.py](test_v3_nanogpt_fusion_001.py).

## Reproduction and Offline Judging

CPU-only checks (from repository root, no GPU or Lean required):

```sh
B=experiments/interp_gpu/batches/v3-nanogpt-fusion-001
PYTHONPATH=scripts python3 -B "$B/harness.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py' -v
python3 -B -m unittest discover -s experiments/interp_gpu/batches -p 'test_harness_sweep.py'
```

Offline bundle judging after a future `gpu-results` bundle is returned (requires the merged
40-hex `--request-commit`):

```sh
B=experiments/interp_gpu/batches/v3-nanogpt-fusion-001
PYTHONPATH=scripts python3 -m gpurun check-platform "$B" "$BUNDLE" &&
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT" --format markdown
```

Note: because this batch includes deterministic negative controls expected to disagree, use
`$B/judge.py` (which enforces both positive agreement gates and negative-control mismatch gates)
rather than `interp.compare_pair` alone.
