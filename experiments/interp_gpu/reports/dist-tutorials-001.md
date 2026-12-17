# Distributed tutorials 01 (original and fixed) and 02 on sm_90

[Issue #143](https://github.com/VeriInfra-Lab/VeriTile-2/issues/143) · [Batch manifest](../batches/dist-tutorials-001/batch.json) · [Launch harness](../dist_tutorials/harness.py) · [Judge](../dist_tutorials/judge.py)

**Judged: all 5 tests pass under the batch judge, with no escalation** ([GPU issue #1862](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1862), coordinator GPU judgement (delegated), 2026-12-16). The bundle [`results/dist-tutorials-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/2bc786e02de6f0b7c30f3cf5b8a3346634104daf/results/dist-tutorials-001) is on `gpu-results` commit `2bc786e02de6f0b7c30f3cf5b8a3346634104daf`, request commit `88fcd2d4e6712b8e699abc640148193943240d2a`. The two originals (`tutorial01/original`, `tutorial02/original`) are proved non-DRF and are reported only: their matching outputs do not show race freedom. Nothing in this bundle is called a bug. This report also records the validated protocol-v1 `dist` request, the model-allowed final states derived from the explorer and Lean proofs, and the earlier two-repeat smoke bundle `tutorial01-original-smoke-001`.

## `dist-tutorials-001` GPU result

- **Result bundle:** [`results/dist-tutorials-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/2bc786e02de6f0b7c30f3cf5b8a3346634104daf/results/dist-tutorials-001) on `gpu-results` commit `2bc786e02de6f0b7c30f3cf5b8a3346634104daf` (38 files, `DONE` present, manifest SHA-256 `81cdd75dfab190784053004020d4498bf904f826bd3b1eef6f7c34172a5dcef0`). All 20 tensor file names equal the SHA-256 of their contents.
- **Request:** announcement commit `88fcd2d4e6712b8e699abc640148193943240d2a`. The batch, `dist_tutorials/harness.py`, `dist_tutorials/judge.py` and `scripts/gpurun/` are byte-identical at that commit and at the `main` this report was written on.
- **Run:** 2026-12-16, 17:15:52 to 17:27:49 UTC; 2 ranks on one NVLink pair of one physical node, 10 fresh repeats per test, every repeat on both ranks exited 0 (13.0 s to 19.4 s each against `timeout_s` 900). Manifest `env_mismatch` and `limits_exceeded` are empty.
- **Environment (`env.json`):** 2 × NVIDIA H800 PCIe (`sm_90`), `nodes` 1, CUDA 12.6, driver 565.57.01, Python 3.11.17, torch 2.8.0+cu126, Triton 3.7.1, `triton_dist` 3.7.1+git7908e4ea, NVSHMEM library 3.6.5, NVSHMEM bindings 0.3.0.
- **Platform record (DL-03, `meta.json.platform`):** present in all 5 tests, no `platform_error`. Devices `[0, 1]`; `cudaDevP2PAttrNativeAtomicSupported` is `true` for 0->1 and 1->0; `nvlink` is 8 for 0->1 and 1->0. `gpurun check-platform` on the bundle passes (exit 0). `tutorial01/original` and `tutorial01/fixed` cite A8, which both links satisfy; the tutorial02 tests do not cite A8.
- **Judge:** `judge.py --bundle <bundle> --request-commit 88fcd2d4e6712b8e699abc640148193943240d2a` returns `Overall: PASS (no escalations)` and exits 0. Every output check is exact (bitwise against the allowed SHA-256), and no test is flaky.

| Test | Formal model status | Judge verdict | Outputs (each rank, all 10 repeats) | Escalate |
| --- | --- | --- | --- | --- |
| `tutorial01/original` | non-DRF (reported only) | **explorer-match (non-DRF original; reported only)** | `received` and `signal`: 1 distinct value each, equal to the single explorer final state | no |
| `tutorial01/fixed` | proved DRF, unique output | **pass** | `received` and `signal`: 1 distinct value each, in the model-allowed set | no |
| `tutorial02/original` | non-DRF (self-transfer CTA), reported only | **explorer-match (non-DRF original; reported only)** | `gathered` and `signal`: 1 distinct value each, equal to `concat(x[0], x[1])` and `[1, 1]` | no |
| `tutorial02/fixed` | proved DRF, unique output | **pass** | `gathered` and `signal`: 1 distinct value each, in the model-allowed set | no |
| `tutorial02/cp_engine` | host pull phase outside the device-phase proof | **pass** | `gathered`: 1 distinct value, identical on both ranks; `signal`: 1 distinct value per rank, the ranks differing as expected | no |

**Scope of the evidence.** The run used 2 ranks on one NVLink pair, within the ticket's 2–8 GPUs. Ten matching repeats of the non-DRF originals do not show race freedom: the race did not show in the observed outputs. The repaired variants' results agree with their DRF and unique-output proofs on this hardware. Both tutorials have an original and a repaired case in this batch.

## Earlier recorded GPU evidence (`tutorial01-original-smoke-001`)

Before `dist-tutorials-001`, a two-rank, two-repeat smoke run of the unmodified original tutorial 01 completed on the GPU server ([GPU issue #650](https://github.com/VeriInfra-Lab/VeriTile-2/issues/650), [batch](../batches/tutorial01-original-smoke-001/batch.json)):

- **Request revision:** [`ecabcd164037b5b3911c32eb062bbd0c36f3c1b3`](https://github.com/VeriInfra-Lab/VeriTile-2/commit/ecabcd164037b5b3911c32eb062bbd0c36f3c1b3).
- **Result bundle:** [`results/tutorial01-original-smoke-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/3b2c7d3e1193c43e9269f8b5b055f8924e43ecef/results/tutorial01-original-smoke-001) on `gpu-results` commit `3b2c7d3e1193c43e9269f8b5b055f8924e43ecef` (manifest SHA-256 `7ec079b3fbe57859d116ac6902c78b2191e0f8b2bfa68299046c73710e987a75`).
- **Environment:** 2 × NVIDIA H800 PCIe (`sm_90`), 1 physical node, CUDA `12.6`, driver `565.57.01`, Python `3.11.17`, PyTorch `2.8.0+cu126`, Triton `3.7.1`, `triton_dist` `3.7.1+git7908e4ea`, NVSHMEM library `3.6.5`, NVSHMEM bindings `0.3.0`.
- **Replayed verdict:** `explorer-match (non-DRF original; reported only)` (`escalate: no`), verified independently with both [tutorial01.py](../smoke/tutorial01.py) and [judge.py](../dist_tutorials/judge.py):
  - `rank0/received`: exact `75daf0d35df379c6a38bc8ecbf097903dd59cf96cb7aac60d866f5f4a8d875d6` (2/2 repeats, equals `send1`).
  - `rank1/received`: exact `beb2bbb411abfaa949f2aa284f5b2a8abdcdc985013e5faee762151d288410b5` (2/2 repeats, equals `send0`).
- **Limits of the smoke bundle:** it ran only `tutorial01/original` for 2 repeats, did not capture the terminal `signal` table, and did not run `tutorial01/fixed` or `tutorial02`. Matching on 2 repeats is **not** evidence of correctness or race freedom: tutorial 01 original uses `gpu`-scoped cross-rank waits and is proved non-DRF in [OriginalRace.lean](../../../bench/dist/tutorials/T01/Proofs/OriginalRace.lean) and [Negative.lean](../../../bench/dist/tutorials/T01/Negative.lean).

## `dist-tutorials-001` request coverage

All five tests use protocol-v1 `mode: "dist"`, launcher `triton-dist`, 2 ranks on one idle NVLink pair (`requires: {sm: 90, gpus: 2, nodes: 1, env: "triton-dist"}`, matching [GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md#9-hardware-and-environments)), 10 fresh multi-process repeats per test, and `timeout_s: 900`. The harness and judge are parameterized for 2–8 intra-node ranks; 2 ranks satisfies the single-NVLink-pair server rule, matches the proved two-rank geometry of Tutorial 01, and preserves NVLink-only connectivity for Tutorial 02.

| Test ID | Source pin (SHA-256 verified before load) | Launch geometry | Outputs observed per rank | Model-allowed final state | Formal model status | Current GPU verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `tutorial01/original` | Installed `tutorials/01-distributed-notify-wait.py` (`e14944ca567312c74923e3fd5750301c3a6914a034f8c3c37d7c742dd384c913`), unchanged | Grid `(20,)`, 16 producer + 4 consumer CTAs, 2,025 × 128 FP32 items, 32 queue slots, `num_warps=4` | `received` (`fp32 [259200]`), `signal` (`int64 [32]`) | `received == send[(r-1)%n]`; `signal == [128]*9 + [126]*23` | **Non-DRF** (`originalHostLaunch_not_drf`, `original_negative`); interleaving explorer ([DistExploreTutorial01.lean](../../../tests/lean/DistExploreTutorial01.lean)) has the single final state; reported only | explorer-match (non-DRF original; reported only), 10/10 repeats (#1862); prior 2-repeat smoke also matched |
| `tutorial01/fixed` | [01-distributed-notify-wait-fixed.py](../../../bench/dist/tutorials/T01/01-distributed-notify-wait-fixed.py) (`70bcc8e9831a1334685df455c598722065c9a67539bf5c8b1a69b1fa809875d2`), Appendix A | Same as `tutorial01/original` | `received` (`fp32 [259200]`), `signal` (`int64 [32]`) | `received == send[(r-1)%n]`; `signal == [128]*9 + [126]*23` | **Proved DRF** and unique output + terminal signal table ([WholeBridge.lean](../../../bench/dist/tutorials/T01/Proofs/WholeBridge.lean), [WholeJudgment.lean](../../../bench/dist/tutorials/T01/Proofs/WholeJudgment.lean)) | pass, 10/10 repeats (#1862) |
| `tutorial02/original` | Installed `tutorials/02-intra-node-allgather.py` (`803f0cbbefe90d695b808cc88802fe0f807663e6e64125b87cf25eb761a72757`), unchanged | NVSHMEM push kernel, grid `(2,)`, `DISPATCH_BLOCK_NUM=2`, `512 × 512` FP16 (`256 × 512` per rank) | `gathered` (`fp16 [512, 512]`), `signal` (`int64 [2]`) | `gathered == concat(x[0], x[1])`; `signal == [1, 1]` | **Non-DRF** (`original_not_drf` in [OriginalRace.lean](../../../bench/dist/tutorials/T02/OriginalRace.lean) due to self-transfer CTA `p = ranks - 1`); reported only | explorer-match (non-DRF original; reported only), 10/10 repeats (#1862) |
| `tutorial02/fixed` | [02-intra-node-allgather-fixed.py](../../../bench/dist/tutorials/T02/02-intra-node-allgather-fixed.py) (`b0ea4fb03c9ed90d1fb6bfa277045f0ff0e37f2912af370b2724bb59aad1620d`) | NVSHMEM push kernel, grid `(2,)`, `symm_signal[rank].fill_(1)` before barrier, `DISPATCH_BLOCK_NUM=1`, `512 × 512` FP16 | `gathered` (`fp16 [512, 512]`), `signal` (`int64 [2]`) | `gathered == concat(x[0], x[1])`; `signal == [1, 1]` | **Proved DRF** and unique all-gather output ([Correct.lean](../../../bench/dist/tutorials/T02/Correct.lean)) | pass, 10/10 repeats (#1862) |
| `tutorial02/cp_engine` | Installed `tutorials/02-intra-node-allgather.py` (`803f0cbbefe90d695b808cc88802fe0f807663e6e64125b87cf25eb761a72757`), unchanged | `cp_engine_producer_all_gather_full_mesh_pull` on `512 × 512` FP16 | `gathered` (`fp16 [512, 512]`), `signal` (`int64 [2]`) | `gathered == concat(x[0], x[1])`; `signal[s] == 0 if s == r else 1` | Host pull phase outside the device-phase proof ([T02/REPORT.md](../../../bench/dist/tutorials/T02/REPORT.md)) | pass, 10/10 repeats (#1862) |

## Geometry, bundle size, and model-comparison rules

- **Original 01 unchanged:** `tutorial01/original` runs the unmodified `producer_consumer_kernel` directly from the installed `triton_dist` checkout at `7908e4ea` after checking its exact SHA-256 (`e14944ca...`). No line of the original kernel is edited. Because the file executes `main()` unconditionally at import time, [harness.py](../dist_tutorials/harness.py) loads only top-level imports and definitions (`definitions()`), preserving the source filename and line numbers for Triton JIT inspection.
- **Tutorial 02 tensor scaling:** the upstream `__main__` script allocates `[8192, 12288]` FP16 (192 MB per tensor), which exceeds the protocol's 50 MB per-file and 100 MB per-batch limits ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md#10-limits)). `dist-tutorials-001` uses `[512, 512]` FP16 (0.5 MB per tensor, 256 KB per rank segment, divisible by 2, 4, and 8 ranks). All five tests together produce ~7.3 MB when deterministic across repeats, staying well under 100 MB even under maximal flakiness.
- **Sentinel footprint checks:** `received` is pre-filled with `0x7fc0dead`, `gathered` with `0x7ead` (copied into `symm_ag_buffer` before writing the local rank slice), and `signal` with `0x8000000000000000`, so any unwritten element is detected immediately by the judge.
- **Model-allowed final states and escalation rule:** every kernel in this batch performs pure data transfer (exact FP32/FP16 bit copy) plus integer signal updates, so the model-allowed final-state set is exact (zero tolerance). [judge.py](../dist_tutorials/judge.py) regenerates inputs independently from `gen_inputs`, checks every distinct stored `.tensor` file across all repeats and ranks, and sets `escalate: true` (exit code 1) whenever:
  1. any observed output tensor falls outside the model-allowed final-state set (including on `tutorial01/original` or `tutorial02/original`, while additionally annotating that those originals are proved non-DRF in the formal model);
  2. multiple distinct outputs appear across repeats (`flaky: true`); or
  3. any test fails (`runtime_error`, `compile_error`, `timeout`, `input_mismatch`) or is skipped (`skipped_env`).
  Bundle or environment integrity failures (missing `DONE`, wrong `request_commit`, `sm != 90`, wrong `triton_dist` pin, tampered `.tensor` bytes, or mismatched `distinct` counts) fail immediately with exit code 2 before scoring.

## Validation and replay

Verify the committed manifest, repository source pins, input SHA-256 digests, and offline unit tests (no GPU required):

```sh
PYTHONPATH=scripts python3 experiments/interp_gpu/dist_tutorials/judge.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/dist_tutorials -p 'test_*.py'
```

The earlier `tutorial01-original-smoke-001` bundle predates DL-03 and lacks
platform evidence. For the original check use `smoke/tutorial01.py` at request
commit `ecabcd164037b5b3911c32eb062bbd0c36f3c1b3`. The distributed judge
below came later. To reproduce its explorer verdict from `gpu-results`, run
the block at pre-DL-03 revision `da3b4958d880`.

```sh
PYTHONPATH=scripts python3 - <<'PY'
import subprocess, tempfile
from pathlib import Path

rev = "3b2c7d3e1193c43e9269f8b5b055f8924e43ecef"
name = "tutorial01-original-smoke-001"
tree = f"{rev}:results/{name}"
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for rel in subprocess.check_output(["git", "ls-tree", "-r", "--name-only", tree], text=True).splitlines():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(["git", "show", f"{tree}/{rel}"]))
    subprocess.run([
        "python3", "experiments/interp_gpu/dist_tutorials/judge.py",
        "--batch", f"experiments/interp_gpu/batches/{name}",
        "--bundle", str(root),
        "--request-commit", "ecabcd164037b5b3911c32eb062bbd0c36f3c1b3",
    ], check=True)
PY
```

To replay the judgement of `dist-tutorials-001` (#1862), check out request commit `88fcd2d4e6712b8e699abc640148193943240d2a`, extract `results/dist-tutorials-001` from `gpu-results` commit `2bc786e02de6f0b7c30f3cf5b8a3346634104daf`, and run:

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/dist-tutorials-001 <path-to-results/dist-tutorials-001>
PYTHONPATH=scripts python3 experiments/interp_gpu/dist_tutorials/judge.py \
  --bundle <path-to-results/dist-tutorials-001> \
  --request-commit 88fcd2d4e6712b8e699abc640148193943240d2a
```
