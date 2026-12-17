# Dot-precision control on sm_90 (`fp-dot-001`)

[GPU Issue #2022](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2022) · [Batch Issue #1676](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1676) · [Batch PR #1726](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1726) · [Batch manifest](../batches/fp-dot-001/batch.json) · [Batch README](../batches/fp-controls/README.md) · [Controls](../batches/fp-controls/controls.py) · [Judge](../batches/fp-controls/judge.py) · [Unit tests](../batches/fp-controls/test_controls.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: MEASURED. Accepted as a GPU result** ([GPU issue #2022](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2022#issuecomment-7806890454), coordinator GPU judgement (delegated), 2026-12-17). The request had no predicted verdicts, so this judgement records the measurement. The bundle [`results/fp-dot-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/9aa186a9d7916730439043adfe7476f07d1e8f67/results/fp-dot-001) is on `gpu-results` commit `9aa186a9d7916730439043adfe7476f07d1e8f67` (`9aa186a9d`), request commit `9841961a8bcc535a46089753900f2829e4227537` (`9841961a8`). `gpurun check-platform` passes (`exit 0`), and [judge.py](../batches/fp-controls/judge.py) accepts the bundle and every stage record, exiting `1` to report the default arm's mismatches (an invalid bundle would exit `2`). **The `input_precision="ieee"` keyword alone removes every `C2/chunk_bwd_dqkg` mismatch on the `normal` and `boundary` inputs:** with the default dot precision (TF32), 5 tensors and 12 gate cells fail with `max_rel` up to `0.184`; with `ieee` on the five active dot calls, every tensor passes both the gate and the strict FP32 column (`0` gate cells and `0` strict cells, largest relative error `1.2e-4`). Nothing in this bundle is called a bug, and this report states no claim boundary for FP-05 (`#1681`).

## `fp-dot-001` GPU result

- **Result bundle:** [`results/fp-dot-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/9aa186a9d7916730439043adfe7476f07d1e8f67/results/fp-dot-001) on `gpu-results` commit `9aa186a9d7916730439043adfe7476f07d1e8f67` (parent `0c468801c`, the `fp-fusion-001` publication; ancestor of `gpu-results` head `bdace53a1`): 27 files, 33,936 bytes, `DONE` present, manifest SHA-256 `20f4c91b9d18d12363bd1cc8255434698a5b0a15e94f4a623217b303288b872d`. These counts match the GPU-side publication comment. All 12 tensor files were re-hashed on the development side against their `meta.json` SHA-256: 0 mismatches.
- **Request:** commit `9841961a8bcc535a46089753900f2829e4227537` (`9841961a8`), an ancestor of fork `main` `57dd8fa54`. The batch directories are identical at both commits. The issue body carries the three machine-read lines and has 0 content edits.
- **Tools and references:** Same as `#2021` ([fp-fusion-001.md](fp-fusion-001.md)): source export of `9841961a8`, `controls.py --check` (`exit 0`), 9 `fp-controls` unit tests pass, and the `seq-full-001` interpreter replay matches `1,003` of `1,003` pinned digests in [`seq-full-001/references.json`](../batches/seq-full-001/references.json).
- **Run and timing:** 2026-12-17, `07:50:50` to `07:51:01` UTC; `batch_id: "fp-dot-001"`, `protocol: 1`, `mode: "compare"`, `request_commit: "9841961a8bcc535a46089753900f2829e4227537"`, `env_mismatch: []`, `limits_exceeded: []`, all 4 of 4 required cases `ok` (`dq`, `dk`, and `dg` in each test; input SHA-256 values match the request).
- **`FP_CONTROL` stage records:** consistent, with the expected kernel sequence, effective `enable_fp_fusion` `true`, and `num_warps` and `num_stages` equal across the two arms. The default dot precision field reads `tf32` in both arms because it records the compiler default; the `ieee` override is checked in the source and request, as documented in the [batch README](../batches/fp-controls/README.md).
- **Environment (`env.json`):** 1 visible GPU, `NVIDIA H800 PCIe` (`sm_90`), `nodes` `1`, Triton `3.7.1`, `triton_dist` `null`, torch `2.12.1+cu126`, CUDA `12.6`, driver `565.57.01`. The GPU side reports `TRITON_F32_DEFAULT` unset.
- **Platform record (DL-03, `meta.json.platform`):** present in all 4 tests. `gpurun check-platform` passes (`exit 0`).
- **Physical GPU:** physical GPU 3 (`CUDA_VISIBLE_DEVICES=3`, with no other compute processes at launch). The bundle records only CUDA-visible index `[0]`.
- **Judge:** `experiments/interp_gpu/batches/fp-controls/judge.py fp-dot-001 <bundle> --refs <replay>` (invoked through `judge.judge(...)` with the request commit passed explicitly on the source export) exits `1`. The per-tensor error figures below are from `scripts/interp/compare.py` on the same tensors.

## Per-setting summary

| Setting | Cases | Unavailable | Mismatches | Failed tensors | Failed cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| `default` (TF32) | 2 | 0 | **2** | 5 | 12 |
| `ieee` | 2 | 0 | **0** | 0 | 0 |

## Per-tensor measurements against the interpreter reference

| Input | Tensor | `default`: gate cells / strict cells / `max_rel` / `max_ulp` | `ieee`: gate / strict / `max_rel` / `max_ulp` |
| --- | --- | --- | --- |
| `normal` | `dq` | **3** / 649 / 0.184 / 2,565,611 | 0 / 0 / 1.2e-4 / 1,654 |
| `normal` | `dk` | **4** / 647 / 0.171 / 2,742,153 | 0 / 0 / 1.8e-5 / 231 |
| `normal` | `dg` | **1** / 132 / 0.0183 / 223,864 | 0 / 0 / 1.2e-6 / 17 |
| `boundary` | `dq` | **2** / 652 / 0.0954 / 1,002,819 | 0 / 0 / 1.9e-5 / 217 |
| `boundary` | `dk` | **2** / 647 / 0.132 / 1,830,243 | 0 / 0 / 1.1e-5 / 146 |
| `boundary` | `dg` | 0 / 132 / 0.0282 / 258,684 | 0 / 0 / 5.7e-6 / 71 |

- **Cross-bundle identity with `#2021`:** the `default` arm's outputs are byte-identical to `fp-fusion-001` `default/C2/chunk_bwd_dqkg/{normal,boundary}` ([fp-fusion-001.md](fp-fusion-001.md), `#2021`).
- **Against Triton 3.5.1:** the `default` gate cell counts (`3` / `4` / `1`; `2` / `2`) and largest per-tensor errors equal the TF32 rows of [seq-full-001.md](seq-full-001.md).
- **Between the arms:** every output tensor differs between the `default` and `ieee` arms.

## What the bundle does and does not show

| Claim | What the bundle shows |
| --- | --- |
| The `chunk_bwd_dqkg` mismatches depend on the dot input precision | Yes. With `input_precision="ieee"` they disappear and the strict column passes too, on one H800 with Triton 3.7.1. |
| TF32 truncation (rather than another TF32 mechanism) is the cause | Not shown by this bundle. The `#1674` / `#1681` attribution (truncation to 10 fraction bits) comes from a dev-side reproduction, and this bundle neither confirms nor refutes the mechanism. |
| Accumulation order or tensor-core accumulation precision | Not isolated. The `ieee` arm agrees with the binary64 reference within `1.2e-4` relative. |
| The `special` input of `chunk_bwd_dqkg` (`dk` −∞ class) | Not in this batch. It still mismatches in `#2021` ([fp-fusion-001.md](fp-fusion-001.md)) in both fusion settings. |
| Other dot kernels | Not covered. |

## Cross-references (`#1676` and `#1677–#1691`)

- **`#1676`, deliverable 2:** met.
- **`#1681` (FP-05):** acceptance bullet 3 ("a batch compares default and `input_precision="ieee"` on the two `chunk_bwd_dqkg` inputs") is met: `default` has `12` gate cells on `5` tensors (`max_rel` up to `0.184`), `ieee` has `0` gate cells and `0` strict cells, and the ticket's figure ("relative error up to 0.18") stands on Triton 3.7.1. Any claim-boundary disposition belongs to `#1681` and is not stated here.
- **No other ticket in `#1677–#1691` is informed by `fp-dot-001`.** (The subnormal side of `tl.dot` is measured separately in `fp-subnormal-001`; see [fp-subnormal-001.md](fp-subnormal-001.md) / `#2023`.)

## Validation and replay

```sh
# CPU-only validation of the paired fp-controls requests and unit tests (9 tests):
python3 -B experiments/interp_gpu/batches/fp-controls/controls.py --check
env -u PYTHONPATH python3 -B -m unittest discover -s experiments/interp_gpu/batches/fp-controls -p 'test_*.py'

# Replay the judgement of fp-dot-001 (#2022): check out request commit 9841961a8,
# extract results/fp-dot-001 from gpu-results commit 9aa186a9d, and point REFS at
# a seq-full-001 interpreter replay matching seq-full-001/references.json:
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/fp-dot-001 <path-to-results/fp-dot-001>
# Expected exit code 1 (reports default arm mismatches; invalid bundle exits 2):
python3 -B experiments/interp_gpu/batches/fp-controls/judge.py \
  fp-dot-001 <path-to-results/fp-dot-001> --refs <path-to-seq-full-001-replay>
```
