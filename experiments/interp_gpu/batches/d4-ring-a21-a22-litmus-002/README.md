# `d4-ring-a21-a22-litmus-002` — High-Sensitivity D4 Ring A21/A22 GPU Litmus Batch

Protocol-1 distributed GPU litmus batch for Issue `#2440` (`#974` follow-up,
owner list 45 item 16). Measurements are pending; only a completed GPU result
bundle at the merged request commit supplies empirical hardware observations.

## Why `-001` was insensitive (`#1998` / `#2053`)

In [`d4-ring-a21-a22-litmus-001`](../d4-ring-a21-a22-litmus-001/README.md) (judged
in [the `-001` report](../../reports/d4-ring-a21-a22-litmus-001.md)), all five
tests — including the negative control `a21_cumulative_fence/no_fence_control`
matching pinned original `moe_reduce_rs.py:724-730` — returned
`observed_consistent` with 0 stale reads on two H800 (`sm_90`) GPUs. That batch
did not demonstrate reordering sensitivity because:

1. **Tiny contiguous per-trial payload (`3 KiB`):** 6 writer CTAs each issued a
   single contiguous `128 x int32` (`512 B`, 4 cache lines) `tl.store` per
   trial, which drained through L2/NVLink write queues before the last-arriver
   `signal_op` could overtake earlier writes.
2. **Low repeat and trial budget:** only `3` repeats x `4` rounds x `1,024`
   trials (`12,288` trials; `9.44M` cells checked) with 6 CTAs.
3. **Single negative-control ordering tier:** only `sys release` counter +
   `libshmem_device.signal_op` (without `libshmem_device.fence()`) was tested;
   there was no relaxed-counter / relaxed-signal / relaxed-poll negative control
   to separate NVSHMEM `signal_op` release behavior from NVLink P2P reordering.

## Sensitivity design in `-002`

All four tests execute the **identical** high-stress NVLink P2P payload
workload so only the synchronization protocol varies between the positive
control and the negative controls:

- **Multi-CTA, multi-segment large strided payload:** `32` writer CTAs and `32`
  reader CTAs execute `16` segments per CTA x `128` `int32` cells (`65,536`
  cells = `256 KiB` = `2,048` 128-byte cache lines per trial) inside a `64 MiB`
  symmetric payload buffer `(16, 256, 32, 128)`.
- **Bijective cross-partition striding:** consecutive segment stores per CTA
  permute `(seg, slot_t, cta_slot)` with coprime strides (`SEG_ORDER_STRIDE=5`,
  `WINDOW_STRIDE=17`, `CTA_STRIDE=7`), jumping across distant 4 MiB HBM/L2
  partitions with zero cross-trial reuse and zero races under Sequential
  Consistency (SC).
- **L1-resident pre-warmup + reverse-order verification:** before each trial,
  each reader CTA warms its own `8 KiB` slice (fitting inside one Hopper SM L1
  cache) and completes a fenced `symm_ready_ptr` handshake (`warmup_mismatch`
  must be `0`). Immediately after waking from the writer signal, each reader
  CTA loads the rotated peer CTA's segments in reverse write order (freshest
  remote writes first) and verifies every single cell across all rounds.
- **Higher repeat and cell budget:** `20` fresh 2-rank repeats x `8`
  alternating-direction rounds (`0->1` and `1->0`) x `256` trials/round =
  `40,960` handoff trials and `2,684,354,560` cells checked per test (`~284x`
  more cells checked than `-001`), while emitting only compact per-rank summary
  tensors (`topology`, `config`, `stats`, `first_witness`, keeping the bundle
  well below protocol-1 size limits).

## Test matrix

| Test ID | Role | Assumptions | Writer sync | Reader sync |
| --- | --- | --- | --- | --- |
| `d4_ring_fenced_positive` | `positive_control` | A21, A22 | `sys acq_rel` counter + last-arriver `libshmem_device.fence()` + `signal_op` (`moe_reduce_rs_fixed.py:724-731`) | `signal_wait_until` + `__syncthreads()` (`moe_reduce_rs_fixed.py:688-691`) |
| `d4_ring_unfenced_negative` | `negative_control` | A21 | `sys release` counter, no fence, `signal_op` (`moe_reduce_rs.py:724-730`) | `signal_wait_until` + `__syncthreads()` |
| `d4_ring_relaxed_signal_negative` | `negative_control` | A21 *(writer-only; reader unchanged; announced `#2480` `batch.json` stays frozen with `["A21", "A22"]`, reported as `["A21"]` by `judge.py`)* | `gpu relaxed` counter, no fence, relaxed P2P store `st(..., scope="sys", semantic="relaxed")` | `signal_wait_until` + `__syncthreads()` |
| `d4_ring_relaxed_both_negative` | `negative_control` | A21, A22 | `gpu relaxed` counter, no fence, relaxed P2P store `st(..., scope="sys", semantic="relaxed")` | Relaxed spin-poll `while ld(..., scope="sys", semantic="relaxed") != 1:` + `__syncthreads()` |

## Sensitivity-gated judge verdicts and claim boundary

Empirical GPU litmus observations only; zero stale observations on the positive
control cannot prove hardware ordering and **cannot discharge or narrow A21 or
A22** without an owner decision:

- **`sensitive_confirmed` (exit `0`):** `d4_ring_fenced_positive` has `0` stale
  reads AND at least one negative control observes `>= 1` stale initial-sentinel
  cell (proving the litmus harness is sensitive on the target GPUs). The report
  additionally records `unfenced_negative_triggered` for
  `d4_ring_unfenced_negative` specifically: if only relaxed negative(s) trigger
  while `d4_ring_unfenced_negative` stays at `0` stale reads, the run shows
  harness sensitivity without showing detectability of the source-level A21
  negative.
- **`insensitive_negative_control` (exit `0`):** `d4_ring_fenced_positive` has
  `0` stale reads AND all negative controls still show `0` stale reads
  (`observed_consistent`). Explicitly flagged as **not sensitive / cannot
  discharge or narrow A21/A22** (owner list 45 item 16).
- **`positive_control_violation` (exit `1`):** `d4_ring_fenced_positive`
  observes `>= 1` stale initial-sentinel cell (forbidden outcome -> `#1709`
  candidate).
- **`inconclusive` / `error` (exit `1`):** compile error, runtime error,
  timeout, skipped environment, short repeats (`len(runs) < repeats`),
  untouched protocol-1 fill sentinel (`0x80000000` / `0x7fffffffffffffff`),
  `other_mismatch > 0`, `warmup_mismatch > 0`, or witness/config invariant
  mismatch.
- **`BundleError` (exit `2`):** missing `DONE`, corrupt JSON, wrong `batch_id`
  or `--request-commit`, missing DL-03 platform metadata, or corrupt tensor
  digests.

## Pinned sources

[`harness.py`](harness.py) and [`kernels.py`](kernels.py) verify exact SHA-256
digests before any GPU work runs:

| File | Pinned SHA-256 |
| --- | --- |
| [`moe_reduce_rs_fixed.py`](../../../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py) | `50b26519e1fc042b02df69b9f79e99977c92cc2071c9c13bb9b21a88733efa79` |
| [`moe_reduce_rs.py`](../../../../bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py) | `7b85b48a923a55ca2215c253833969dd139fa019831adc6ffa4705124eae7333` |
| [`moe_utils.py`](../../../../bench/dist/moe/moe_reduce_rs/moe_utils.py) | `d493cce28c3df4d50935f932b3cd799a9d5a867ebf6457a1e2ade4645c4d7d4b` |
| `triton_dist/utils.py` (`7908e4ea`) | `d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba` |
| `triton_dist/__init__.py` (`7908e4ea`) | `96bb780572312b9d03de33d6489a884b5c088f10f4436429135db49d104628f2` |
| `triton_dist/language/__init__.py` (`7908e4ea`) | `ecedee6d11b1d2f0c9732aadcd0181782b17dfe7425a20404e0298eef6a3c6c8` |
| `triton_dist/language/extra/libshmem_device.py` (`7908e4ea`) | `ca86144f5d8f1cbc250b90babafbacfe03def4ee5af3c5171484841ea31cb3e3` |
| `triton_dist/language/extra/language_extra.py` (`7908e4ea`) | `971541edc203810feb1c75f1963024520ab32e69fb35509814937eb829b83bc9` |
| `triton_dist/language/extra/cuda/language_extra.py` (`7908e4ea`) | `b7f4c8303ed6f04523e6f4de4c8367a74c8b79e7ee2342b3402b13716a77359b` |

See [`PrimitiveSources.md`](../../../../documents/dist/PrimitiveSources.md) §7
for A21/A22 and [`GpuExchangeProtocol.md`](../../../../documents/GpuExchangeProtocol.md)
for protocol-1 execution and DL-03 metadata requirements.

## Offline judging and self-test

```sh
PYTHONPATH=scripts python3 experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-002/judge.py \
    <bundle-dir> --request-commit <40-hex>
env -u PYTHONPATH python3 -B -m unittest discover \
    -s experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-002 -p 'test_*.py' -v
```
