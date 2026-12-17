# E.1 mutants and E.2 verdicts

**Request preparation for #147.** The [batch](../batches/dist-mutants-001/batch.json) covers five T01 mutants and one unmodified fixed control. No GPU measurements are recorded here. Fill in the request and result commits and replace the table with the export below once the coordinator receives the bundle.

## Side-by-side table

The [signed proposals](../../eval/mutants/proposals.json) contain ten rows from #264, #1625 and #1626. The [E.2 tally](../../../documents/MutationOperators.md) is six rejections, two surviving mutants under the model, one benign control and one undetected source restriction. The two `remove-wait` rows have different source files.

| Source | E.1 operator | E.2 verdict | Counterexample | GPU triggers / runs |
| --- | --- | --- | --- | --- |
| A07 | `remove-wait` | rejected [`remove_wait_refuted`](../../../tests/lean/DistEvalMutants.lean#L16) | [`removed_wait`](../../../VeriTile/Dist/Eval/Mutants/Queue.lean#L100) (earlySchedule, stale 0) | outside batch |
| T01 | `narrow-scope` | rejected [`narrow_refuted`](../../../tests/lean/DistEvalMutants.lean#L78) | [`rounds`](../../../VeriTile/Dist/Eval/Mutants/Queue.lean#L134) (second empty handoff, S5 only) | not run |
| T01 | `omit-fence` | surviving mutant, equivalent under the model [`omit_fence_limit`](../../../tests/lean/DistEvalMutants.lean#L141) | — | not run |
| A07 | `noncoherent-load` | violates a source restriction, not detected [`noncoherent_load`](../../../tests/lean/DistEvalMutants.lean#L255) | — | outside batch |
| T01 | `early-read` | rejected [`early_read_refuted`](../../../tests/lean/DistEvalMutants.lean#L26) | [`early_read`](../../../VeriTile/Dist/Eval/Mutants/Queue.lean#L107) (earlySchedule, stale 0) | not run |
| TileLang | `stage-modulus` | benign change [`stage_modulus`](../../../tests/lean/DistEvalMutants.lean#L272) | — | outside batch |
| TileLang | `global-operand` | rejected [`refutes`](../../../VeriTile/Dist/Eval/Mutants/GlobalOperand.lean#L118) | [`fault`](../../../VeriTile/Dist/Eval/Mutants/GlobalOperand.lean#L103) (initial fault, empty schedule) | outside batch |
| A07 | `weaken-release` | rejected [`weaken_release_refuted`](../../../tests/lean/DistEvalMutants.lean#L439) | [`a07Actors`](../../../tests/lean/DistEvalMutants.lean#L316) (5 producer then 7 consumer steps, S4) | outside batch |
| T01 | `remove-wait` | rejected [`t01_remove_wait_refuted`](../../../tests/lean/DistEvalMutants.lean#L21) | [`t01_removed_wait`](../../../VeriTile/Dist/Eval/Mutants/Queue.lean#L116) (earlySchedule, stale 0) | not run |
| T01 | `omit-shmem-fence` | surviving mutant, equivalent under the model [`omit_shmem_fence_limit`](../../../tests/lean/DistEvalMutants.lean#L194) | — | not run |

### Rejected by E.2 with zero observed triggers in all requested runs

Pending GPU evidence.

## What constitutes a trigger

Each test requests **five** fresh launches on two H800 ranks in one NVLink pair. The input seeds, 2,025 blocks of 128 FP32 elements per rank, 32 queue slots and terminal signal check match [the T01 fixed control](../dist_tutorials/judge.py). Even with 60 distinct rank payloads, output data amount to about 62.3 MB before logs and metadata.

Count one trigger per completed launch if **either** rank's received payload differs byte-for-byte from its predecessor's input or its terminal signals differ from the expected table. Multiple differing outputs in the same launch count once. A rate requires all five repeats and a clean control. A timeout, skipped launch, compile failure or runtime error has no rate. A failed platform, A8, provenance or control check prevents using the bundle. A zero rate says only that the five launches did not exhibit this symptom.

The [Lean fixtures](../../../tests/lean/DistEvalMutants.lean) reduce each queue rank to a single lane. The scope counterexample concerns the reused slot's empty handoff. It predicts no particular wrong output. Fence survival relies on the model's assumptions. The GPU sample cannot certify equivalence or absence of races.

## Rows outside this request

[The protocol](../../../documents/GpuExchangeProtocol.md) allows one environment per batch. This request uses `triton-dist`. The following five rows have no denominator.

- The three [A07 mutations](../../../tests/dist_litmus/a07_queue_tail_release_acquire.py) need a TileScale two-rank host and peer-visible allocation of the data and tail words. A07 supplies a kernel only. The existing `tilescale-deepep` launcher targets the DeepEP port. Select the TileScale revision and host in a separate request.
- The two TileLang rows need a single-GPU request. The [two-stage example](../../../scripts/fixtures/tilelang_roots/example_warp_specialize_gemm_barrierpipe_stage2.py.txt) needs a harness. Its baseline specializes the modulus to two. The [tail GEMM](../smoke/tilelang_gemm.py) has a single-GPU entry. Its global operand fails the conservative model's admission test at the initial state. Record GPU compilation failures separately from numerical differences.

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
