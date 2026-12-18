# DeepEP K23-Shaped `T.barrier_blocks` Exit-Acquire GPU Batch on sm_90 (`deepep-k23-barrier-exit-acquire-001`)

[GPU Issue #2204](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2204) · [Batch Issue #2164](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2164) · [Batch PR #2176](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2176) · [Batch manifest](../batches/deepep-k23-barrier-exit-acquire-001/batch.json) · [Batch README](../batches/deepep-k23-barrier-exit-acquire-001/README.md) · [Harness](../batches/deepep-k23-barrier-exit-acquire-001/harness.py) · [Kernels](../batches/deepep-k23-barrier-exit-acquire-001/kernels.py) · [Judge](../batches/deepep-k23-barrier-exit-acquire-001/judge.py) · [Unit tests](../batches/deepep-k23-barrier-exit-acquire-001/test_deepep_k23_barrier_exit_acquire_001.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: `observed_consistent` (0 stale reads on all three tests; accepted as a GPU result)** ([GPU issue #2204](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2204#issuecomment-7853016408), coordinator GPU judgement (delegated), 2026-12-18). The bundle [`results/deepep-k23-barrier-exit-acquire-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/97e86fc6f940ece2dbdf343305276c816f4cfcf8/results/deepep-k23-barrier-exit-acquire-001) is on `gpu-results` commit `97e86fc6f940ece2dbdf343305276c816f4cfcf8`, request commit `1af0b608eb742c4fa22d214f58857cdee4e56aac` (`1af0b608e`). Across all three tests (`3 × 2,000,000` directed handoffs total; `1,000,000` bidirectional K23 steps and `66,000,000` peer payload cells per test over 20 fresh launches), **0 stale reads** and **0 other / self / aux mismatches** were observed. Crucially, the negative control (`k23_dd70/sync_blocks_control`, which drops both the entry release and the exit acquire) **also read 0 stale values**, failing its pre-run sensitivity prediction (`observed_inconsistent` expected). The harness therefore never demonstrated sensitivity to stale reads in K23's 3-CTA geometry on this platform. Because the 50,000 steps of a round share one launch, the 20 fresh launches (5 repeats × 4 rounds) are the only independent units, giving a launch-level 95 % rule-of-three upper bound of **`3 / 20 = 0.15` per launch**. **#1709 classification: none for this run; K23 `DD:70` stays class 甲 (`undocumented reliance`)**, resting on the registered reading and the `LIT-b11` L1-stress reproduction ([deepep-barrier-exit-acquire-litmus-001.md](deepep-barrier-exit-acquire-litmus-001.md), [#2149](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2149)). Nothing here is a finding or failure claim against DeepEP or TileScale.

**Scope.** These results come from one node and one NVLink pair of two NVIDIA H800 PCIe GPUs (`sm_90`), driver `565.57.01`, CUDA runtime `12.6` (CUDA compiler `12.8.61` per the operator), Python `3.11.17`, torch `2.9.1+cu126`, Triton `3.5.1`, and TileLang/TileScale `0.1.7.post1+cuda.git9ba8a605` at pinned commit `9ba8a605d347f600a95d0275e2639cb00122c084`. The four deviations from K23 stated in the [batch README](../batches/deepep-k23-barrier-exit-acquire-001/README.md) remain: (1) three barrier tensors instead of one; (2) `DD:75` read-only with no host-polled counter write; (3) 50,000 steps inside one launch separated by a fenced trial boundary; and (4) kernels transcribed from the `DD:` line references, so the TileScale checkout SHA-256 checks (`sync.h`, `ldst.h`, `dispatch.py`) do not verify transcription fidelity. The cross-kernel handoffs K23 `DD:99 -> K25` and K24 `DD:208 -> K26` were not exercised and remain stated boundaries.

## `deepep-k23-barrier-exit-acquire-001` GPU result

- **Result bundle:** [`results/deepep-k23-barrier-exit-acquire-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/97e86fc6f940ece2dbdf343305276c816f4cfcf8/results/deepep-k23-barrier-exit-acquire-001) on `gpu-results` commit `97e86fc6f940ece2dbdf343305276c816f4cfcf8` (parent `fa3a2be0b`): 36 files, `DONE` present, manifest SHA-256 `e17a916d105ffb321b7c40c80d9c070bf7b9f8b60e728a3810df5aa4c44a7957`, `env.json` SHA-256 `fc524e28…`. Each output is identical across the 5 repeats per rank.
- **Request:** commit `1af0b608eb742c4fa22d214f58857cdee4e56aac` (`1af0b608e`), an ancestor of fork `main`. No later commit modifies the batch directory, and the issue body of [#2204](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2204) has never been edited. The 18 CPU unit tests (`test_deepep_k23_barrier_exit_acquire_001.py`, registered in `scripts/local_gate.sh`) pass.
- **Manifest and run:** `protocol: 1`, `mode: "dist"`, `ranks: 2`, 5 fresh repeats × 4 rounds × 50,000 steps per test; `request_commit` matches, `env_mismatch: []`, `limits_exceeded: []`, `ok=3`; run `2026-12-18 19:13:55` to `19:16:22` UTC.
- **Platform record (DL-03) and A8:** `devices: [0, 1]`, `cudaDevP2PAttrNativeAtomicSupported` is `true` for `0->1` and `1->0`, `nvlink` is `8` for `0->1` and `1->0`. `PYTHONPATH=scripts python3 -B -m gpurun check-platform` passes (**exit 0**).
- **Judge:** unmodified `PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001/judge.py <bundle> --request-commit 1af0b608eb742c4fa22d214f58857cdee4e56aac` passes (**exit 0**, `batch_verdict: "observed_consistent"`, `candidate_reproduced: false`, `sensitivity_demonstrated: false`).

## Per-test verdicts and pre-run predictions

| Test | Role | Pre-run prediction (README on main) | Observed | Agrees |
| --- | --- | --- | --- | --- |
| `k23_dd70/plain_exit` | candidate (K23 `DD:70`, `T.barrier_blocks`, no exit acquire) | `observed_consistent` expected, `observed_inconsistent` possible | 0 stale of 2,000,000 directed handoffs (1,000,000 K23 steps; 66,000,000 peer cells); 0 other / self / aux mismatches | yes (the expected branch) |
| `k23_dd70/acquire_exit_control` | strong control (`T.fence_sys()` + `T.sync_threads()` after the exit) | 0 stale (`observed_consistent`) | 0 stale of 2,000,000 directed handoffs; 0 other / self / aux mismatches | yes |
| `k23_dd70/sync_blocks_control` | negative control (`T.sync_blocks`, no entry release and no exit acquire) | stale reads expected (`observed_inconsistent`, sensitivity check) | 0 stale of 2,000,000 directed handoffs; 0 other / self / aux mismatches | **no** |

## Statistical bounds and interpretation for K23 (DL-48)

- **Consistent with class 甲 (`undocumented reliance`), no class change.** Class 甲 records that K23 `DD:70` relies on an exit acquire that the registered reading of `T.barrier_blocks` (and the pinned `sync.h` template, SHA-256 `2e582f954447acefdedacabeffe035f859c55e4ed2210e093f421e054009edbf`) does not provide, with a Lean model race in 12 of 12 schedules ([LIT-b11](../../../documents/dist/LitmusTable.md#lit-b11-store-before-tbarrier_blocks-load-by-the-peer-after-it)). It does not predict that every hardware run fails, and an empirical clean run cannot supply the missing guarantee.
- **No reproduction in K23's 3-CTA geometry.** The weak outcome was not reproduced in this 3-CTA shape. The only hardware reproduction remains `LIT-b11` under L1 stress ([#2149](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2149), 40,319 of 49,152 stale trials with co-resident helper CTAs).
- **Weak evidence because the negative control failed its prediction.** Because `k23_dd70/sync_blocks_control` (dropping both entry release and exit acquire) also observed 0 stale reads, the harness never showed it can catch a stale read in this geometry on this platform. (Inference: the 3-CTA shape with no co-resident readers likely never brings the peer's cache lines into the reader's L1 before the handoff.)
- **Rate bound (launch-level, not per-trial).** Under an independence assumption across single directed handoffs, rule of three would give `3 / 2,000,000 = 1.5e-6`, but the 50,000 steps of a round share one kernel launch. The **20 fresh launches** (5 repeats × 4 rounds) are the only independent units, so the reported 95 % rule-of-three upper bound is **`3 / 20 = 0.15` per launch**.
- **Ledger update (`DL-48`).** [TargetLedger.md](../../../documents/TargetLedger.md) keeps K23 `DD:70` in class 甲 and replaces the "batch #2164 is queued" sentence in `DL-48` with this result while leaving the exit acquire-fence fix sentence unchanged.

## Validation and replay

```sh
# CPU-only validation of manifest, harness mocks, CUDA checks, and judge (18 unit tests):
python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001 -p 'test_*.py'

# Replay the judgement of deepep-k23-barrier-exit-acquire-001 (#2204): check out request commit 1af0b608e,
# extract results/deepep-k23-barrier-exit-acquire-001 from gpu-results commit 97e86fc6f, then:
PYTHONPATH=scripts python3 -B -m gpurun check-platform \
  experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001 \
  <path-to-results/deepep-k23-barrier-exit-acquire-001>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001/judge.py \
  <path-to-results/deepep-k23-barrier-exit-acquire-001> \
  --request-commit 1af0b608eb742c4fa22d214f58857cdee4e56aac
```
