# GPU batch `tilescale-t06-k16-barrier-once-001` (Refs #2587, K16)

Protocol-1 distributed GPU batch for the **project-written** TileScale kernel for K16, [k16_non_atomic_barrier_once.py](../../../../bench/tilelang/tutorials/T06/k16_non_atomic_barrier_once.py). It mirrors Triton-distributed `_barrier_all_intra_node_non_atomic_once_block` ([common_ops_fallback.py](../../../../bench/dist/tutorials/T06/common_ops_fallback.py), `CO:172`). Neither pinned TileScale tree (`71e71457`, `9ba8a605`) has this helper (#2683); owner list 79 item 3c asked for a project-written source.

No proof covers the source yet. The proof waits for the #2597 approach, so this batch is evidence for the source only.

## Environment

- `sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` (`71e71457d40ed6e6a2dad297936bfdbff21d104b`), `launcher: tilescale`, `repeats: 5`, `free_memory_per_gpu_gib: 1`.
- Exclusive pair: no (no timing, 16-byte flag buffers).
- Assumption checked: `A8` (`p2p_native_atomic_supported`, `platform_facts.a8_link_failures`).
- Runtime modules: [modules.json](modules.json) (15 TileScale `71e71457` modules, each verified by SHA-256 before use).

## Tests

The flag buffer has `2n = 4` words for `n = 2` ranks, initialized to 0. The launch lists the `(BANK_OFFSET, TARGET_VALUE)` calls the harness makes (`calls`) and the calls a correct host makes (`spec_calls`). The judge predicts from `spec_calls` with `reference_barrier_once` of the source.

| Test | Calls | Predicted flags (both ranks) | Predicted verdict |
| --- | --- | --- | --- |
| `k16_barrier/once_bank0` | `(0, 1)` | `[1, 1, 0, 0]` | `pass` |
| `k16_barrier/inlined_two_rounds` | `(0, 1) (2, 1) (0, 2) (2, 2)` | `[2, 2, 2, 2]` | `pass`; agrees with Triton-distributed |
| `k16_barrier/negative_wrong_bank` | `(2, 1)` instead of `(0, 1)` | `[0, 0, 1, 1]` against the prediction `[1, 1, 0, 0]` | `expected_mismatch` on 5/5 |

The control runs the unmodified kernel; only a launch parameter changes. A control that matches the prediction is `unexpected_match` and fails the batch.

## Rule 10.6 comparison

`inlined_two_rounds` is the K15 call sequence written out with the K16 kernel. Pass `--triton-bundle <results/t06-fallback-barrier-002> --triton-request-commit <40-hex>` to `judge.py`. The judge validates that bundle with its own judge and compares `flags_final` of `two_n_word_control` (`[2, 2, 2, 2]`) bit for bit with the flags of each rank.

## Checks

```bash
python3 -B experiments/interp_gpu/batches/tilescale-t06-k16-barrier-once-001/harness.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k16-barrier-once-001 -p 'test_*.py'
```

The unit tests build synthetic bundles: an agreeing bundle passes, and each disagreeing positive case, a control matching the prediction, flaky or unwritten outputs, an A8 violation and a wrong commit fail. `test_judge_fails_a_disagreeing_positive_case` fails if the judge's positive branch always passes.
