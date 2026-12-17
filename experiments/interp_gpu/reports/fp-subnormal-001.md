# Subnormal handling probe on sm_90 (`fp-subnormal-001`)

[GPU Issue #2023](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2023) · [Batch Issue #1676](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1676) · [Batch PR #1726](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1726) · [Batch manifest](../batches/fp-subnormal-001/batch.json) · [Batch README](../batches/fp-controls/README.md) · [Probe](../batches/fp-controls/subnormal.py) · [Judge](../batches/fp-controls/judge.py) · [Unit tests](../batches/fp-controls/test_subnormal.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: OBSERVED, all classified. Accepted as a GPU result** ([GPU issue #2023](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2023#issuecomment-7806891075), coordinator GPU judgement (delegated), 2026-12-17). The request had no predicted verdicts, so this judgement records the observed words and their judge classifications. The bundle [`results/fp-subnormal-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/bdace53a11eb765c5c97cbd8c5d0b3f043cb8b4d/results/fp-subnormal-001) is on `gpu-results` commit `bdace53a11eb765c5c97cbd8c5d0b3f043cb8b4d` (`bdace53a1`), request commit `9841961a8bcc535a46089753900f2829e4227537` (`9841961a8`). `gpurun check-platform` passes (`exit 0`), and [judge.py](../batches/fp-controls/judge.py) classifies every probe, reports nothing as `unexpected`, and exits `0`. **On this H800 with Triton 3.7.1 defaults (fusion on, 4 warps, 2 stages), no tested FP32 operation flushed a subnormal input or result among `add`, `mul`, `exp`, and `dot_ieee`.** The one exception is `dot_default` (TF32): it preserves the `2⁻¹²⁷` operand, but returns **`0`** (`0x00000000`) for `2⁻¹⁴⁹ × 2²⁴` and rounds `(1 + 2⁻²³) × 1` to `1` (`0x3f800000`) — consistent with TF32 operand truncation rather than a flush-to-zero mode (**inferred**; only two subnormal magnitudes were tested, and no machine code was examined). Nothing in this bundle is called a bug, and this report states no claim boundary for FP-15 (`#1688`) or FP-05 (`#1681`).

## `fp-subnormal-001` GPU result

- **Result bundle:** [`results/fp-subnormal-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/bdace53a11eb765c5c97cbd8c5d0b3f043cb8b4d/results/fp-subnormal-001) on `gpu-results` commit `bdace53a11eb765c5c97cbd8c5d0b3f043cb8b4d` (current `gpu-results` head; parent `9aa186a9d`, the `fp-dot-001` publication): 11 files, 4,003 bytes, `DONE` present, manifest SHA-256 `91668f4ea3dabbd215ce8068dfc796f1852f4047ddfa6584b563a4c3fe4f8362`. These counts match the GPU-side publication comment. All 5 tensor files were re-hashed on the development side against their `meta.json` SHA-256: 0 mismatches.
- **Request:** commit `9841961a8bcc535a46089753900f2829e4227537` (`9841961a8`), an ancestor of fork `main` `57dd8fa54`. The batch directories are identical at both commits. The issue body carries the three machine-read lines and has 0 content edits.
- **Tools:** Judged from a source export of `9841961a8`. `controls.py --check` exits `0`, and the 9 `fp-controls` unit tests pass, including `test_subnormal`.
- **Run and timing:** 2026-12-17, `07:52:01` to `07:52:03` UTC; `batch_id: "fp-subnormal-001"`, `protocol: 1`, `mode: "compare"`, `request_commit: "9841961a8bcc535a46089753900f2829e4227537"`, `env_mismatch: []`, `limits_exceeded: []`, test `subnormal` `ok` in `2.6 s` against `timeout_s: 120`.
- **Outputs:** 5 of 5 present — `add`, `mul`, and `exp` (16 `int32` words each) and `dot_default` and `dot_ieee` (`16 × 16` `int32` words each). Every replicate row and column agrees, and no sentinel (`0x80000000`) remains.
- **`FP_CONTROL` stage record:** consistent — kernel `_probe`, `enable_fp_fusion` `true`, default dot precision `tf32`, `num_warps` `4`, `num_stages` `2`.
- **Environment (`env.json`):** 1 visible GPU, `NVIDIA H800 PCIe` (`sm_90`), `nodes` `1`, Triton `3.7.1`, `triton_dist` `null`, torch `2.12.1+cu126`, CUDA `12.6`, driver `565.57.01`. The GPU side reports `TRITON_F32_DEFAULT` unset.
- **Platform record (DL-03, `meta.json.platform`):** present. `gpurun check-platform` passes (`exit 0`).
- **Physical GPU:** physical GPU 3 (`CUDA_VISIBLE_DEVICES=3`, with no other compute processes at launch). The bundle records only CUDA-visible index `[0]`.
- **Judge:** `experiments/interp_gpu/batches/fp-controls/judge.py fp-subnormal-001 <bundle>` exits `0` (`passed: true`, zero `unexpected` classifications).

## Observed words and judge classification (rows 0–7; rows 8–15 replicate them)

- **`add`, `mul`, and `dot_ieee`:** preserve the subnormal `2⁻¹²⁷` as an input on either side, produce `2⁻¹²⁷` from normal operands, and turn the smallest subnormal `2⁻¹⁴⁹ × 2²⁴` into the normal `2⁻¹²⁵` (`0x01000000`).
- **`exp`:** `exp(−88)` returns a subnormal (`0x0041edcc`).
- **`dot_default` (TF32):** preserves `2⁻¹²⁷`, but returns `0` (`0x00000000`) for `2⁻¹⁴⁹ × 2²⁴` and rounds `(1 + 2⁻²³) × 1` to `1` (`0x3f800000`).

| Op | Row operands | Result | Judge classification |
| --- | --- | --- | --- |
| `add` | `2⁻¹²⁷ + 2⁻¹²⁶` (row 2), `2⁻¹²⁶ + 2⁻¹²⁷` (row 4) | `0x00c00000` normal, both | `input.left`: **preserved**, `input.right`: **preserved** |
| `add` | `(2⁻¹²⁶ + 2⁻¹²⁷) − 2⁻¹²⁶` (row 3) | `0x00400000` = `2⁻¹²⁷` | `result`: **subnormal** |
| `mul` | `2⁻¹²⁷ × 4` (row 2), `4 × 2⁻¹²⁷` (row 4) | `0x01000000`, both | `input.left`: **preserved**, `input.right`: **preserved** |
| `mul` | `2⁻¹²⁶ × ½` (row 3) | `0x00400000` | `result`: **subnormal** |
| `mul` | `2⁻¹⁴⁹ × 2²⁴` (row 5) / `(1 + 2⁻²³) × 1` (row 7) | `0x01000000` / `0x3f800001` | `smallest_input_times_2^24`: **normal** / `one_plus_ulp_times_one`: **preserved** |
| `dot_ieee` | same diagonal products as `mul` | word-for-word equal to `mul` | `input`: **preserved**, `result`: **subnormal**, `smallest_input_times_2^24`: **normal**, `one_plus_ulp_times_one`: **preserved** |
| `dot_default` (TF32) | rows 2, 3, 4 | `0x01000000`, `0x00400000`, `0x01000000` | `input.left` / `input.right`: **preserved**, `result`: **subnormal** |
| `dot_default` (TF32) | `2⁻¹⁴⁹ × 2²⁴` (row 5) / `(1 + 2⁻²³) × 1` (row 7) | **`0x00000000`** / **`0x3f800000`** | `smallest_input_times_2^24`: **zero** / `one_plus_ulp_times_one`: **rounded_to_one** |
| `exp` | `−88` (row 3) / `−87` (row 6) / `−120` (row 5) | `0x0041edcc` (≈ `6.05e-39`) / `0x00b336a0` / `0` | `result`: **subnormal**; `input`: **indistinguishable_after_rounding** (both tiny inputs round to `1`) |

Zero, normal, and underflow-rounding controls (rows 0, 1, 5–7 as defined in [subnormal.py](../batches/fp-controls/subnormal.py)) all passed `classify(...)` without raising, and no probe field was classified as `unexpected`.

## What the bundle does and does not show

| Claim | What the bundle shows |
| --- | --- |
| FP32 add, multiply, `exp`, and IEEE dot keep subnormals on H800 | Yes, for these operands, in one launch with these compile settings. |
| The default dot loses `2⁻¹⁴⁹` while keeping `2⁻¹²⁷` | Yes, and it also drops the last bit of `1 + 2⁻²³`. Both are consistent with TF32 operand truncation to the top 10 fraction bits rather than a flush-to-zero mode (**inferred**; only two subnormal magnitudes were tested, and no machine code was examined). |
| A device-wide FTZ/DAZ policy, or other instructions (`ex2.approx`, fast-math libdevice, fp16/bf16 dots) | Not shown. No conclusion extends beyond the tested device, compiler settings, inputs, and operations. |
| Subnormal inputs to `exp` | Not distinguishable by design. |
| Fusion off | Not covered (default options only). |

## Cross-references (`#1676` and `#1677–#1691`)

- **`#1676`, deliverable 3:** met. Add, multiply, dot (default and IEEE), and `exp` were all run, and the bundle records which of them lose subnormals.
- **`#1688` (FP-15):** acceptance bullet 3 ("records which operations flush on H800") is measured: none among `add`, `mul`, `exp`, and IEEE dot; only default (TF32) `tl.dot` zeroes `2⁻¹⁴⁹` while keeping `2⁻¹²⁷`. Any claim-boundary disposition belongs to `#1688` and is not stated here.
- **`#1681` (FP-05), bullet 4 (subnormal operands):** the same observation on the `tl.dot` side. Any claim-boundary disposition belongs to `#1681` and is not stated here.
- **Consistency with `C2/streamk_matmul/special` `C[16]` (cited in `#1688` and `#1681`):** `streamk_matmul` accumulates with a default-precision `acc += tl.dot(a, b)`. [seq-full-001.md](seq-full-001.md) attributed `C[16]` to "GPU FTZ on subnormal `2⁻¹⁴⁹` (inferred)". This probe reproduces the loss of `2⁻¹⁴⁹` in a default (TF32) dot, but not in an IEEE dot, add, or multiply — consistent with TF32 operand truncation rather than a flush mode (**inferred**; only two subnormal magnitudes were tested, and no machine code was examined).
- **No other ticket in `#1677–#1691` is informed by `fp-subnormal-001`.**

## Validation and replay

```sh
# CPU-only validation of the paired fp-controls requests and unit tests (9 tests, including test_subnormal):
python3 -B experiments/interp_gpu/batches/fp-controls/controls.py --check
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/fp-controls -p 'test_*.py'

# Replay the judgement of fp-subnormal-001 (#2023): check out request commit 9841961a8,
# extract results/fp-subnormal-001 from gpu-results commit bdace53a1, then (both exit 0):
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/fp-subnormal-001 <path-to-results/fp-subnormal-001>
python3 -B experiments/interp_gpu/batches/fp-controls/judge.py \
  fp-subnormal-001 <path-to-results/fp-subnormal-001>
```
