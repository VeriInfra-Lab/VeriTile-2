# E.1 mutants and E.2 verdicts

**Judged GPU report for #147 and #2172.** The [batch](../batches/dist-mutants-001/batch.json) covers five T01 mutants and one unmodified fixed control.

## Provenance and scope

- **Request:** commit `923c13ba945be16bcc1a0c530fdefc73c4581c27` (#2172, `experiments/interp_gpu/batches/dist-mutants-001/`).
- **Result:** `gpu-results` commit `245e577f08542ed1e7bb8a7103e9c0668b18fe39` (parent `17c600c5b`), `results/dist-mutants-001/` (43 files, `DONE` present, 22 tensors; run 2026-12-18 13:36:11 to 13:58:36 UTC).
- **Bundle digests:** `manifest.json` SHA-256 `11b6e7cbb992702df7ed1e3be463edc9c7b0a717e8c5f8cc619cca32053f3ccf`; `env.json` SHA-256 `32933df6fe997a106b07793c06e1adfe56c22e3332d54a3edbfec39c80bbbdfa`.
- **Hardware and environment:** one node, one NVLink pair of two NVIDIA H800 PCIe GPUs (`sm_90`, `CUDA_VISIBLE_DEVICES=2,3` stated by the GPU side; visible devices `[0, 1]`, `nvlink` 8 both ways, `cudaDevP2PAttrNativeAtomicSupported` `true` both ways), `triton-dist` `3.7.1+git7908e4ea` (`7908e4ea9`), NVSHMEM library `3.6.5` (bindings `0.3.0`, `P2P` transport only on both ranks), CUDA `12.6`, PyTorch `2.8.0+cu126`, driver `565.57.01`.
- **Scope and control:** 5 fresh two-rank launches per test. The unmodified fixed control (`tutorial01/fixed`) is `0/5` (`observed_consistent`: both ranks receive the peer's input byte-for-byte and expected terminal signals on all 5 launches), so the comparison is valid. A trigger rate over 5 launches is a count, not a probability estimate, and `0/5` rules out nothing about other schedules.
- **Platform validation fix:** `scripts/gpurun/platform_facts.py` (`require_platform`) previously rejected `245e577f0` with exit 2 because `tutorial01/remove-wait` stopped on launch 0 after timing out and therefore holds 1 NVSHMEM transport row rather than 5. `require_platform` now validates an NVSHMEM `timeout` test against the repeats it actually executed (`len(meta['runs'])`) while still requiring valid per-rank transport evidence on every executed repeat. Rerunning `gpurun check-platform` (exit 0) and `mutant_table.py --bundle ... --request-commit 923c13ba945be16bcc1a0c530fdefc73c4581c27` (exit 1) on `245e577f0` reproduces the exact table below without workaround.

## Side-by-side table

The [signed proposals](../../eval/mutants/proposals.json) contain ten rows from #264, #1625 and #1626. The [E.2 tally](../../../documents/MutationOperators.md) is six rejections, two surviving mutants under the model, one benign control and one undetected source restriction. The two `remove-wait` rows have different source files.

Request `923c13ba945be16bcc1a0c530fdefc73c4581c27`. Fixed control `0/5`.

| Source | E.1 operator | E.2 verdict | Counterexample | GPU triggers / runs |
| --- | --- | --- | --- | --- |
| A07 | `remove-wait` | rejected [`remove_wait_refuted`](../../../tests/lean/DistEvalMutants.lean#L16) | [`removed_wait`](../../../VeriTile/Dist/Eval/Mutants/Queue.lean#L100) (earlySchedule, stale 0) | outside batch |
| T01 | `narrow-scope` | rejected [`narrow_refuted`](../../../tests/lean/DistEvalMutants.lean#L78) | [`rounds`](../../../VeriTile/Dist/Eval/Mutants/Queue.lean#L134) (second empty handoff, S5 only) | 0/5 |
| T01 | `omit-fence` | surviving mutant, equivalent under the model [`omit_fence_limit`](../../../tests/lean/DistEvalMutants.lean#L141) | — | 0/5 |
| A07 | `noncoherent-load` | violates a source restriction, not detected [`noncoherent_load`](../../../tests/lean/DistEvalMutants.lean#L255) | — | outside batch |
| T01 | `early-read` | rejected [`early_read_refuted`](../../../tests/lean/DistEvalMutants.lean#L26) | [`early_read`](../../../VeriTile/Dist/Eval/Mutants/Queue.lean#L107) (earlySchedule, stale 0) | 5/5 |
| TileLang | `stage-modulus` | benign change [`stage_modulus`](../../../tests/lean/DistEvalMutants.lean#L272) | — | outside batch |
| TileLang | `global-operand` | rejected [`refutes`](../../../VeriTile/Dist/Eval/Mutants/GlobalOperand.lean#L118) | [`fault`](../../../VeriTile/Dist/Eval/Mutants/GlobalOperand.lean#L103) (initial fault, empty schedule) | outside batch |
| A07 | `weaken-release` | rejected [`weaken_release_refuted`](../../../tests/lean/DistEvalMutants.lean#L439) | [`a07Actors`](../../../tests/lean/DistEvalMutants.lean#L316) (5 producer then 7 consumer steps, S4) | outside batch |
| T01 | `remove-wait` | rejected [`t01_remove_wait_refuted`](../../../tests/lean/DistEvalMutants.lean#L21) | [`t01_removed_wait`](../../../VeriTile/Dist/Eval/Mutants/Queue.lean#L116) (earlySchedule, stale 0) | timeout |
| T01 | `omit-shmem-fence` | surviving mutant, equivalent under the model [`omit_shmem_fence_limit`](../../../tests/lean/DistEvalMutants.lean#L194) | — | 0/5 |

### Rejected by E.2 with zero observed triggers in all requested runs

- T01 `narrow-scope` (0/5)

## Observations

- **`tutorial01/fixed` (control):** `0/5` (`observed_consistent`, 16.0 s to 18.5 s per launch). Both ranks match the peer's input byte-for-byte and produce the expected terminal signal table.
- **`tutorial01/narrow-scope`:** `0/5` (`observed_consistent`, matches control). Rejected by E.2 via the S5 empty-handoff counterexample, which predicts no particular wrong output; recorded in the zero-trigger list above.
- **`tutorial01/omit-fence` and `tutorial01/omit-shmem-fence`:** `0/5` each (`observed_consistent`, match control). Both survive under the model; the five-launch sample supplies no contrary evidence and cannot certify equivalence.
- **`tutorial01/early-read`:** `5/5` (`observed_inconsistent`). Every launch has exactly one wrong rank (rank 0 in launches 0 and 2; rank 1 in launches 1, 3, and 4). On the wrong rank, the first 4 blocks (512 elements, one block per consumer SM) all hold `-1.0` (`0xbf800000`), the queue's initial fill (`queue.fill_(-1)` in the harness); the remaining 2,021 blocks and both signal tables match. This matches the stale-read shape of `early_read_refuted` (whose Lean fixture initializes the queue with `0`).
- **`tutorial01/remove-wait`:** `timeout` (no rate; `not run` to completion). Launch 0 initialized NVSHMEM on both ranks (verified P2P transport row) and then produced no output before the 900 s bound (`898.8 s` wall time); the test stopped at launch 0 as specified. Cause is not diagnosed, and whether to request a rerun or record the timeout directly remains an open #147 coverage decision.
- **#1709 classification: none.** The inconsistent row (`early-read`) and the timeout (`remove-wait`) are intentionally broken mutants; the unmodified fixed control was `0/5`. Nothing in this bundle is a finding against Triton-distributed, NVSHMEM, or any shipped kernel.

## What constitutes a trigger

Each test requests **five** fresh launches on two H800 ranks in one NVLink pair. The input seeds, 2,025 blocks of 128 FP32 elements per rank, 32 queue slots and terminal signal check match [the T01 fixed control](../dist_tutorials/judge.py). Even with 60 distinct rank payloads, output data amount to about 62.3 MB before logs and metadata.

Count one trigger per completed launch if **either** rank's received payload differs byte-for-byte from its predecessor's input or its terminal signals differ from the expected table. Multiple differing outputs in the same launch count once. A rate requires all five repeats and a clean control. A timeout, skipped launch, compile failure or runtime error has no rate. A failed platform, A8, provenance or control check prevents using the bundle. A zero rate says only that the five launches did not exhibit this symptom.

The [Lean fixtures](../../../tests/lean/DistEvalMutants.lean) reduce each queue rank to a single lane. The scope counterexample concerns the reused slot's empty handoff. It predicts no particular wrong output. Fence survival relies on the model's assumptions. The GPU sample cannot certify equivalence or absence of races.

## Rows outside this request

[The protocol](../../../documents/GpuExchangeProtocol.md) allows one environment per batch. This request uses `triton-dist`. The following five rows have no denominator in this bundle and are reported in separate environment-matched batches:

- The three [A07 mutations](../../../tests/dist_litmus/a07_queue_tail_release_acquire.py) need a TileScale two-rank host and peer-visible allocation of the data and tail words. They are covered in `tilescale-mutants-001` (#2170, #2074).
- The two TileLang rows need a single-GPU TileLang request. The [two-stage example](../../../scripts/fixtures/tilelang_roots/example_warp_specialize_gemm_barrierpipe_stage2.py.txt) and [tail GEMM](../smoke/tilelang_gemm.py) are covered in `tilelang-mutants-001` (#2171, #2075).

## Reproduction

From the request checkout, verify the signed proposals, request, input digests and rank entries and run the CPU-only controls.

```sh
python3 scripts/interp/mutant_table.py --check
python3 scripts/interp/mutant_table.py --self-test
```

After a result arrives, set `BUNDLE` to the received result directory and `REQUEST_COMMIT` to the full SHA announced by the coordinator. Stop on failed platform validation.

```sh
PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/dist-mutants-001 "$BUNDLE" &&
python3 scripts/interp/mutant_table.py --bundle "$BUNDLE" --request-commit "$REQUEST_COMMIT"
```

The export uses the [tutorial judge](../dist_tutorials/judge.py) to check the environment, both peer links, rank exits, generated inputs, output digests, tensor bytes and repeat counts. Exit 1 with a table flags a difference or an incomplete test for review. A rejected bundle produces no table. Attach the result commit and classify differences before making any GPU claim.
