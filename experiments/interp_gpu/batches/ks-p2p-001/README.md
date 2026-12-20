# Triton-distributed `p2p_copy_kernel` (root 55) GPU batch (`ks-p2p-001`)

Protocol-1 distributed GPU request for [K-S.8 (#297)](https://github.com/VeriInfra-Lab/VeriTile-2/issues/297) covering the landed Triton-distributed point-to-point blocking-get kernel `p2p_copy_kernel` ([K-S.7 #296](https://github.com/VeriInfra-Lab/VeriTile-2/issues/296), [REPORT.md](../../../../bench/dist/p2p/REPORT.md)) at pinned `ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a`.

## Scope and hardware requirements

- **Environment:** `triton-dist` (`triton_dist` containing `git7908e4e`, NVSHMEM 3.6.5).
- **Hardware:** one idle NVLink pair of two H800 GPUs (`sm_90`, `gpus: 2`, `nodes: 1`), `launcher: "triton-dist"`.
- **Pinned sources:** `triton_dist.utils`, `triton_dist.kernels.nvidia.p2p`, `triton_dist.layers.nvidia.p2p`, and `bench/dist/p2p/p2p.py.txt` verified by SHA-256 before launch.

## Tests and predictions

| Test ID | Shape (`tokens x dim`, guard rows) | CTAs (`sm`) | `Partition.Accepted` | Prediction |
| --- | --- | ---: | --- | --- |
| `p2p/root55/normal` | `64 x 128` (+4 guard) | 8 | Yes (2048 B/CTA) | Expected `pass` (exact bit-for-bit BF16 copy on rank 0, guard rows and rank 1 `dst` untouched at `0x7fcd`). |
| `p2p/root55/short_tail` | `13 x 65` (+4 guard) | 8 | Yes (7×212 B + 1×206 B) | Expected `pass` (exact bit-for-bit BF16 copy matching `Partition.short_tail`, guard rows untouched). |
| `p2p/root55/special` | `32 x 64` (+4 guard) | 4 | Yes (1024 B/CTA) | Expected `pass` (NaN payloads, infinities, signed zeros, subnormals preserved bit-for-bit). |
| `p2p/root55/split_cell_sm7` | `16 x 64` (+4 guard) | 7 | No (293 B/CTA odd) | Observational boundary case outside `Partition.Accepted` (`bench/dist/p2p/REPORT.md`); byte-level `getmem_block` is expected to preserve BF16 bits on H800. |

## Judge reference provenance

`expected_dst_tensors` in [judge.py](judge.py) is a **pure-Python re-implementation of the kernel specification** (not derived mechanically from Lean). Its exact BF16 copy and guard-preservation outputs are tied by committed unit test (`test_reference_matches_lean_witnesses` in [test_ks_p2p_001.py](test_ks_p2p_001.py)) to two concrete Lean witnesses:

- [Smoke.lean](../../../../bench/dist/p2p/Smoke.lean#L74-L95) (`initial` at lines 74–76, `seen 0x3f80` at line 79, `#guard` at lines 82–84, `ordered_final` at lines 90–95): single-word blocking get copies `0x3f80` verbatim from rank 1 to rank 0 while leaving guard words untouched at `0xffff`.
- [Partition.lean](../../../../bench/dist/p2p/Partition.lean#L161-L172) and [Partition.lean](../../../../bench/dist/p2p/Partition.lean#L209-L215) (`copy_complete` at lines 161–172, `payload = [0x4000, 0x3f80]` at line 209, `early_copy` at lines 212–215): two-word transfer copies `(0x4000, 0x3f80)` into the rank-0 payload prefix and leaves guard words beyond `words = 2` at `0xffff`.

## Validation and offline judging

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-p2p-001 -p 'test_*.py'
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/ks-p2p-001/judge.py \
  <path-to-results/ks-p2p-001> --request-commit <40-hex-commit>
```
