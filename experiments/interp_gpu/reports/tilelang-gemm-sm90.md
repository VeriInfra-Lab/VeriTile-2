# TileLang GEMM on sm_90

[Issue #137](https://github.com/VeriInfra-Lab/VeriTile-2/issues/137) · [GPU run #1533](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1533) · [Batch](../batches/tilelang-gemm-smoke-002/batch.json)

All ten base GEMMs, both fragment copies and the M-tail GEMM pass against the
GPU Torch reference. The FP16 GEMMs differ by up to 0.015625. The largest
relative error is about 0.502, so relative error alone would give a different
picture. Every element passes the combined absolute and relative criterion.
All five BF16-input GEMMs also pass the strict FP32 check. Both fragment copies
have zero maximum absolute error.

In the [launch harness](../smoke/tilelang_gemm.py), the first two letters give
A and B placement in order (`s` shared, `r` local fragment). `tn` transposes A
and `nn` uses both operands as stored. The last two fields give the input and
accumulator dtypes. The base GEMMs use M=64, N=128, K=32. Torch multiplies
FP32-converted operands and stores the result in the declared output dtype.
Each base case wrote 8,192 elements. The tail wrote 8,064 (M=63, block M=64).
Each copy wrote 2,048 elements.

This evidence applies to the listed inputs, layouts, shapes and toolchain on
one H800. It does not establish a general rounding rule, cover arbitrary tails
or authorize any change to the conservative `T.gemm` preconditions.

## Development-side verdict

The [exchange protocol](../../../documents/GpuExchangeProtocol.md) requires
equal write masks and matching NaN and signed infinity positions. Finite
values must satisfy `abs(gpu − ref) ≤ 0.01 + 0.01 × abs(ref)`. The FP32
diagnostic uses `0.00001 + 0.0001 × abs(ref)`. A dash marks an inapplicable
check. The comparison used the bundled Torch tensors. Two outputs (both
fragment copies) are bit-identical (`gpu.data == ref.data`) and eleven GEMM
outputs pass within tolerance.

| Family | Bit-identical | Within-tolerance | Failed |
| --- | ---: | ---: | ---: |
| `tilelang-gemm-smoke-002` | 2 | 11 | 0 |
| Total | 2 | 11 | 0 |

| Test | Output | GPU status | Against | Footprint | Exact | NaN / Inf | Gate 1e-2 | Strict fp32 | Max abs | Max rel | Max ULP | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ss-nn-fp16-fp16 | out | ok | torch | 0 | - | 0 | 0 | - | 0.0156 | 0.502 | 667 | pass |
| sr-nn-fp16-fp16 | out | ok | torch | 0 | - | 0 | 0 | - | 0.0156 | 0.502 | 667 | pass |
| rr-nn-fp16-fp16 | out | ok | torch | 0 | - | 0 | 0 | - | 0.0156 | 0.502 | 667 | pass |
| rs-nn-fp16-fp16 | out | ok | torch | 0 | - | 0 | 0 | - | 0.0156 | 0.502 | 667 | pass |
| rs-tn-fp16-fp16 | out | ok | torch | 0 | - | 0 | 0 | - | 0.0156 | 0.336 | 565 | pass |
| fragment-copy-fp16 | out | ok | torch | 0 | - | 0 | 0 | - | 0 | 0 | 0 | pass |
| ss-nn-bf16-fp32 | out | ok | torch | 0 | - | 0 | 0 | 0 | 2.86e-06 | 3.24e-05 | 384 | pass |
| sr-nn-bf16-fp32 | out | ok | torch | 0 | - | 0 | 0 | 0 | 2.86e-06 | 3.24e-05 | 384 | pass |
| rr-nn-bf16-fp32 | out | ok | torch | 0 | - | 0 | 0 | 0 | 2.86e-06 | 3.24e-05 | 384 | pass |
| rs-nn-bf16-fp32 | out | ok | torch | 0 | - | 0 | 0 | 0 | 2.86e-06 | 3.24e-05 | 384 | pass |
| rs-tn-bf16-fp32 | out | ok | torch | 0 | - | 0 | 0 | 0 | 1.91e-06 | 3.76e-05 | 512 | pass |
| fragment-copy-bf16 | out | ok | torch | 0 | - | 0 | 0 | - | 0 | 0 | 0 | pass |
| ss-m-tail-fp16-fp16 | out | ok | torch | 0 | - | 0 | 0 | - | 0.0156 | 0.465 | 591 | pass |

## Provenance and integrity

- The [request revision](https://github.com/VeriInfra-Lab/VeriTile-2/commit/2264c19549d464dbb4383681efa42de34ae97034)
  ran on 2026-12-12 with one NVIDIA H800 PCIe (sm_90), CUDA 12.6,
  driver 565.57.01, Torch 2.9.1+cu126 and TileLang 0.1.15+cuda.git35850c06.
- The [environment check](https://github.com/VeriInfra-Lab/VeriTile-2/tree/e2ccaa391b3941bf9921cee8c3cea3d6834a95b6/results/env-check-tilelang-001)
  passed. Its manifest SHA-256 is `0891098d2484d0615661572ffba66efa839c5701bde2d52b65b351d8c7bf1437`.
  The smoke bundle's own environment also passed the request pins.
- The [result bundle](https://github.com/VeriInfra-Lab/VeriTile-2/tree/c3cd53be92e4f1fedac9012dcaf2cab0e55c639a/results/tilelang-gemm-smoke-002)
  has manifest SHA-256 `e779693f278ca3c315896fc1ca4a7caa807d0eb2bf2fee82382da6b92d6542a4`.
  The protocol, request commit, batch ID, mode, DONE marker, limits and all
  13 statuses were checked. Per-case hashes live in `meta.json`.
  All 24 regenerated inputs matched both request and recorded hashes.
  All 26 output and reference files matched their recorded hashes, shapes and dtypes.
- Three negative controls per bundle were rejected before scoring. They changed
  the GPU to sm_80, broke the environment version pin or supplied a nonempty
  manifest mismatch list. The environment check is a separate step before
  `interp.report.build`, which does not enforce the pins itself.

The [replay procedure](seq-smoke-001.md#replay-both-batches) checks both batches.
