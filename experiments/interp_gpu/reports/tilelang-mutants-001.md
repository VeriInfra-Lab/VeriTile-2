# TileLang E.1 Mutants on sm_90 (`tilelang-mutants-001`)

[GPU Issue #2171](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2171) · [Batch Issue #2075](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2075) · [Batch PR #2098](https://github.com/VeriInfra-Lab/VeriTile-2/pull/2098) · [Batch manifest](../batches/tilelang-mutants-001/batch.json) · [Batch README](../batches/tilelang-mutants-001/README.md) · [Generator](../batches/tilelang-mutants-001/tile_request.py) · [Judge](../batches/tilelang-mutants-001/judge.py) · [Unit tests](../batches/tilelang-mutants-001/test_tile_request.py)

GPU results are empirical evidence only and never define semantics ([GpuExchangeProtocol.md](../../../documents/GpuExchangeProtocol.md)).

**Judged: accepted as a GPU result** ([GPU issue #2171](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2171#issuecomment-7842185659), coordinator GPU judgement (delegated), 2026-12-18). The bundle [`results/tilelang-mutants-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/17c600c5ba847a31350810e09a0548a30a391199/results/tilelang-mutants-001) is on `gpu-results` commit `17c600c5ba847a31350810e09a0548a30a391199`, request commit `923c13ba945be16bcc1a0c530fdefc73c4581c27` (`923c13ba9`). Both `stage-modulus/control` and `stage-modulus/mutant` are **`observed_consistent`** (bit-identical to Torch and to each other; `no_trigger`). `global-operand/control` is **`observed_consistent`** against Torch, while `global-operand/mutant` is rejected by TileLang `35850c06` at compile time (**`compile_rejected`**, so **`not run`** numerically). Both rows match the predictions written before the run. The judge exits `1` (which `main()` returns whenever any row is not `no_trigger`; here that row is the predicted compile rejection, not a numerical trigger or a protocol error; exit `2` would indicate invalid evidence). `gpurun check-platform` passes (exit `0`).

**Scope.** One H800 (`sm_90`), driver `565.57.01`, CUDA `12.6`, torch `2.9.1+cu126`, TileLang `0.1.15+cuda.git35850c06` (pin `35850c0`). One launch per test in a fresh process, with no repeated-trial rate estimate. A compile rejection is a property of this TileLang build's GEMM lowering, not a numerical observation.

**#1709 classification: none.** No inconsistency was observed.

## `tilelang-mutants-001` GPU result

- **Result bundle:** [`results/tilelang-mutants-001`](https://github.com/VeriInfra-Lab/VeriTile-2/tree/17c600c5ba847a31350810e09a0548a30a391199/results/tilelang-mutants-001) on `gpu-results` commit `17c600c5ba847a31350810e09a0548a30a391199` (parent `6d7e2f8a9`): 21 files, `DONE` present, 6 tensors. Matches the publication comment.
- **Manifest:** `batch_id: "tilelang-mutants-001"`, `protocol: 1`, `mode: "compare"`, `request_commit: "923c13ba945be16bcc1a0c530fdefc73c4581c27"`, `env_mismatch: []`, `limits_exceeded: []`; 3 tests `ok`, 1 `compile_error` (`global-operand/mutant`). Run `2026-12-18`, `13:34:42` to `13:34:57` UTC. Manifest SHA-256 `30de426d49c29c42124d8f0f9c0e22783e380be4bf1c554658d87ef56271fee6`.
- **Request:** commit `923c13ba945be16bcc1a0c530fdefc73c4581c27` (`923c13ba9`), reachable from fork `main` (batch from `#2098`, unchanged since). The issue body has never been edited. The batch self-test (`test_tile_request.py`, 8 tests, registered in `scripts/local_gate.sh`) and the judge's request/`entries.diff` regeneration check pass.
- **Environment (`env.json`, SHA-256 `2cbf7d62…`):** 1 GPU, H800 (`sm_90`), `nodes: 1`, `tilelang: "0.1.15+cuda.git35850c06"`, `torch: "2.9.1+cu126"`, `env.mismatches` empty.
- **Input and output hashes:** Every test records `match: true` against its input SHA-256 pin; the judge verifies each `out` and `ref` tensor against its digest in `meta.json`.
- **Compile-rejection evidence (`global-operand/mutant`):** `exit_code: 3` (`COMPILE_ERROR_EXIT`), no outputs, and `stderr.log` carries the tagged `E1CompileRejected: TileLang preparation failed`, caused by:
  ```text
  ValueError: Unsupported gemm combination, A: shared.dyn, B: global
  ```
  in TileLang's `gemm_mma.infer_layout`.
- **Platform record (DL-03) and physical GPU:** Present in all 4 tests (`devices: [0]`, single GPU). `gpurun check-platform` passes (exit `0`). The GPU side stated `CUDA_VISIBLE_DEVICES=4`, `GPURUN_NODES=1`. Logs contain scrubbed paths (`<repo>`, `<user>`) only, with no host name or IP address.

## Per-test verdicts

| Test | E.1 classification (signed 12-14, `#264`) | vs Torch | vs control | Judge status | Verdict |
| --- | --- | --- | --- | --- | --- |
| `stage-modulus/control` | — | bit-identical (`6809e74f…`) | — | `ok` | **`observed_consistent`** |
| `stage-modulus/mutant` | benign change | bit-identical (`6809e74f…`) | bit-identical | `no_trigger` | **`observed_consistent`** |
| `global-operand/control` | — | within tolerance: max abs `0.015625`, max ULP `591`, 0 footprint or NaN/Inf | — | `ok` | **`observed_consistent`** |
| `global-operand/mutant` | real defect | — | — | `compile_rejected` | **`not run`** (rejected by compiler) |

## Comparison with the predictions (batch README and `#2098` body, committed before the run)

| Row | Predicted | Observed | Agrees |
| --- | --- | --- | --- |
| `stage-modulus` | `no_trigger` (with 2 stages both expressions compute the same parity) | `no_trigger`, bit-identical | yes |
| `global-operand` | `compile_rejected`, or `no_trigger` if TileLang accepts global `B` | `compile_rejected` | yes |

For the `#147` E.1 table: `stage-modulus` is a benign edit and does not trigger (`0/1`). `global-operand` is a real defect that this TileLang build rejects at compile time; it is recorded as "compile rejected", separate from trigger rates, and does not go in the "rejected by the verifier but never triggered" list unless the verifier also rejects it (since here the toolchain rejected it).

## Validation and replay

```sh
# CPU-only batch self-tests (8 tests):
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-mutants-001 -p 'test_*.py'

# Replay judgement on gpu-results commit 17c600c5ba847a31350810e09a0548a30a391199:
PYTHONPATH=scripts python3 -m gpurun check-platform \
  experiments/interp_gpu/batches/tilelang-mutants-001 \
  <path-to-results/tilelang-mutants-001>
# Judge exits 1 (predicted compile rejection on global-operand/mutant; exit 2 = invalid evidence):
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/tilelang-mutants-001/judge.py \
  <path-to-results/tilelang-mutants-001> \
  --request-commit 923c13ba945be16bcc1a0c530fdefc73c4581c27
```
