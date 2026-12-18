# TileScale A07 E.1 Mutants on sm_90 (`tilescale-mutants-001`)

[GPU Issue #2170](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2170) · [Batch Issue #2074](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2074) · [Batch PR #2101](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2101) · [Batch manifest](../batches/tilescale-mutants-001/batch.json) · [Batch README](../batches/tilescale-mutants-001/README.md) · [Harness](../batches/tilescale-mutants-001/harness.py) · [Judge](../batches/tilescale-mutants-001/judge.py) · [Unit tests](../batches/tilescale-mutants-001/test_a07.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: accepted as a GPU result** ([GPU issue #2170](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2170#issuecomment-7842184328), coordinator GPU judgement (delegated), 2026-12-18). The bundle [`results/tilescale-mutants-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/6d7e2f8a9221bb5ac95db5b243ec237e0ed1bae7/results/tilescale-mutants-001) is on `gpu-results` commit `6d7e2f8a9221bb5ac95db5b243ec237e0ed1bae7`, request commit `923c13ba945be16bcc1a0c530fdefc73c4581c27` (`923c13ba9`). The unmutated A07 control is **`observed_consistent`** (`no_trigger`, `0` stale reads in 5 repeats), so the comparison is valid. `remove-wait` is **`observed_inconsistent`** (`numerical_trigger`, stale read in **4 of 5** repeats), `weaken-release` is **`observed_inconsistent`** (`numerical_trigger`, stale read in **3 of 5** repeats), and `noncoherent-load` is **`observed_consistent`** (`no_trigger`, `0` of 5). All 4 tests have status `ok`, every repeat on both ranks exited `0`, `gpurun check-platform` passes (exit `0`), and A8 holds on both used links.

**Scope.** One node, one NVLink pair of two H800 GPUs (`sm_90`, named `NVIDIA H800 PCIe`), driver `565.57.01`, CUDA `12.6`, torch `2.9.1+cu126`, TileScale/TileLang `0.0.2+cuda.git71e71457` (pin `71e71457`). Five fresh 2-rank launches per test, one handoff per launch. A trigger rate over 5 launches is a count, not a probability estimate, and `0` of 5 rules out nothing about other schedules.

**#1709 classification: none.** The two inconsistent rows (`remove-wait` and `weaken-release`) are deliberately broken E.1 mutant litmus programs built to fail; the unmutated A07 control did not fail. Nothing here is a candidate or finding against TileScale or any shipped kernel.

## `tilescale-mutants-001` GPU result

- **Result bundle:** [`results/tilescale-mutants-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/6d7e2f8a9221bb5ac95db5b243ec237e0ed1bae7/results/tilescale-mutants-001) on `gpu-results` commit `6d7e2f8a9221bb5ac95db5b243ec237e0ed1bae7` (parent `a41336dc5`): 25 files, `DONE` present, 10 tensor files (3 distinct contents). All 10 re-hash to their names on the dev side.
- **Manifest:** `batch_id: "tilescale-mutants-001"`, `protocol: 1`, `mode: "dist"`, `request_commit: "923c13ba945be16bcc1a0c530fdefc73c4581c27"`, `env_mismatch: []`, `limits_exceeded: []`, all 4 tests `ok`. Run `2026-12-18`, `13:29:27` to `13:33:10` UTC. Manifest SHA-256 `4003c5f211022954be1b14fdc1945525f30dcbcae43cebc893771da5f9f5b28a`.
- **Request:** commit `923c13ba945be16bcc1a0c530fdefc73c4581c27` (`923c13ba9`), reachable from fork `main` (batch from `#2101`, unchanged since). The issue body has never been edited. `judge.py`'s `batch == harness()` regeneration check passes, and the batch unit tests (`test_a07.py`, registered in `scripts/local_gate.sh`) pass.
- **Environment (`env.json`, SHA-256 `6d4ab6b6…`):** 2 GPUs, `NVIDIA H800 PCIe` (`sm_90`), `nodes: 1`, `tilelang: "0.0.2+cuda.git71e71457"`, `torch: "2.9.1+cu126"`, driver `565.57.01`, CUDA `12.6`, Python, OS, and kernel present. `env.mismatches` is empty.
- **Platform record (DL-03) and A8:** present in all 4 tests; `devices: [0, 1]`, `cudaDevP2PAttrNativeAtomicSupported: true` for `0->1` and `1->0`, `nvlink: 8` both ways, `nvshmem_transport: null` (no NVSHMEM). `gpurun check-platform` passes (exit `0`).
- **Physical GPU pair and timing:** GPU operator stated `CUDA_VISIBLE_DEVICES=2,3`, `GPURUN_NODES=1`, no compute processes at launch; each repeat took `9.8 s` to `14.1 s` against `timeout_s: 1800`. Logs carry no local paths, host names, user names, or IP addresses.
- **Judge fix and re-judgement:** As originally merged, `judge.py` line 76 required `manifest['limits_exceeded'] is False`, whereas `scripts/gpurun/run.py` (L158) writes a list (`[]` when clean). `judge.py` is updated in this PR to check `not manifest['limits_exceeded']` (with `[]`, `False`, `['max_bytes']`, and `True` fixture coverage in `test_a07.py`), and re-running the fixed `judge.py` directly against `gpu-results` `6d7e2f8a9221bb5ac95db5b243ec237e0ed1bae7` reproduces the exact four rows below (exit `0`).

## Per-test verdicts

Each launch: rank 0 writes `42` to the peer and publishes tail `1`; rank 1 records its payload load in a local word. Rank 0 must keep `[0, 0, -1]`; rank 1 must end with data `42` and tail `1`. A recorded load of `0` is a stale read.

| Test | E.1 classification (signed 12-14, `#264`) | Rank 1 words per repeat (`0`–`4`) | Stale reads | Judge status | Verdict |
| --- | --- | --- | ---: | --- | --- |
| `control` (A07 unmutated) | — | `[42, 1, 42]` ×5 | 0 / 5 | `no_trigger` | **`observed_consistent`** |
| `remove-wait` | real defect | `[42, 1, 42]`, then `[42, 1, 0]` ×4 | **4 / 5** | `numerical_trigger` | **`observed_inconsistent`** |
| `weaken-release` | real defect | `[42, 1, 42]` ×2, then `[42, 1, 0]` ×3 | **3 / 5** | `numerical_trigger` | **`observed_inconsistent`** |
| `noncoherent-load` | violates a source restriction, not detected | `[42, 1, 42]` ×5 | 0 / 5 | `no_trigger` | **`observed_consistent`** |

Rank 0 is `[0, 0, -1]` in all 20 launches. Every stale value is `0` (the initial value); no torn or foreign value appears.

| Comparison | Verdict |
| --- | --- |
| Control | valid (`no_trigger`), so the mutant rows are comparable |
| Batch | 2 mutants triggered, 1 mutant not triggered; no protocol error |

## Comparison with the predictions (`#2101` body, committed before the run)

| Test | Predicted | Observed | Agrees |
| --- | --- | --- | --- |
| `control` | `no_trigger`, five reads of `42` | `no_trigger`, five reads of `42` | yes |
| `remove-wait` | stale read possible; five launches may all miss | 4 of 5 stale | yes (allowed outcome) |
| `weaken-release` | `no_trigger` likely on one node; would not establish release ordering | **3 of 5 stale** | **no, outside the "likely" outcome** (not excluded by the prediction) |
| `noncoherent-load` | `no_trigger`; the edit violates E-TS5 even if words agree | `no_trigger` | yes |

*(Inference.)* The `weaken-release` triggers mean the relaxed tail publication became visible at rank 1 before the payload in 3 launches — matching the signed classification ("breaks the release-acquire synchronizes-with edge") and showing this mutant can fail on this platform. For the `#147` E.1 table: `remove-wait` is `4/5`, `weaken-release` is `3/5`, and `noncoherent-load` is `0/5` (and classified "not detected" by the verifier, so it does not belong in the "rejected by the verifier but never triggered" list).

## Validation and replay

```sh
# CPU-only batch self-tests (including limits_exceeded=[] and bool fixtures):
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-mutants-001 -p 'test_*.py'

# Replay judgement on gpu-results commit 6d7e2f8a9221bb5ac95db5b243ec237e0ed1bae7:
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/tilescale-mutants-001 \
  <path-to-results/tilescale-mutants-001>
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilescale-mutants-001/judge.py \
  <path-to-results/tilescale-mutants-001> \
  --request-commit 923c13ba945be16bcc1a0c530fdefc73c4581c27
```
