# GPU batch `tilescale-t06-k15-barrier-001` (Refs #2587, K15)

Protocol-1 distributed GPU batch for the **project-written** TileScale kernel for K15, [k15_non_atomic_barrier.py](../../../../bench/tilelang/tutorials/T06/k15_non_atomic_barrier.py). It mirrors Triton-distributed `barrier_all_intra_node_non_atomic_block` ([common_ops_fallback.py](../../../../bench/dist/tutorials/T06/common_ops_fallback.py), `CO:184`), with the K16 helper inlined on bank `[0, n)` and then on bank `[n, 2n)`. Neither pinned TileScale tree (`71e71457`, `9ba8a605`) has this barrier (#2683); owner list 79 item 3c asked for a project-written source.

No proof covers the source yet. The proof waits for the #2597 approach, so this batch is evidence for the source only.

The kernel declares the documented `2n`-word flag buffer. The pinned T06 host allocates `n` words (finding F05, #2560), and this kernel signature cannot express that allocation, so the batch says nothing about that finding.

## Environment

- `sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` (`71e71457d40ed6e6a2dad297936bfdbff21d104b`), `launcher: tilescale`, `repeats: 5`, `free_memory_per_gpu_gib: 1`.
- Exclusive pair: no (no timing, 16-byte flag buffers).
- Assumption checked: `A8` (`p2p_native_atomic_supported`, `platform_facts.a8_link_failures`).
- Runtime modules: [modules.json](modules.json) (15 TileScale `71e71457` modules, each verified by SHA-256 before use).

## Tests

The flag buffer has 4 words for 2 ranks, initialized to 0. The launch lists the target values the harness uses (`targets`, one launch each) and those of a host that advances the target after every launch as `BarrierAllContext.target_value += 1` does (`spec_targets`). The judge predicts from `spec_targets` with `reference_barrier_two_bank` of the source.

| Test | Targets | Predicted flags (both ranks) | Predicted verdict |
| --- | --- | --- | --- |
| `k15_barrier/two_rounds` | `1, 2` | `[2, 2, 2, 2]` | `pass`; agrees with Triton-distributed |
| `k15_barrier/four_rounds` | `1, 2, 3, 4` | `[4, 4, 4, 4]` | `pass` |
| `k15_barrier/negative_stale_target` | `1, 2, 2` instead of `1, 2, 3` | `[2, 2, 2, 2]` against the prediction `[3, 3, 3, 3]` | `expected_mismatch` on 5/5 |

The control runs the unmodified kernel; only the host's target sequence changes. A control that matches the prediction is `unexpected_match` and fails the batch.

## Rule 10.6 comparison

Pass `--triton-bundle <results/t06-fallback-barrier-002> --triton-request-commit <40-hex>` to `judge.py`. The judge validates that bundle with its own judge and compares `flags_final` of `two_n_word_control` (two K15 rounds on a `2n`-word buffer, `[2, 2, 2, 2]`) bit for bit with the flags of `two_rounds` on each rank.

## Checks

```bash
python3 -B experiments/interp_gpu/batches/tilescale-t06-k15-barrier-001/harness.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k15-barrier-001 -p 'test_*.py'
```

The unit tests build synthetic bundles: an agreeing bundle passes, and each disagreeing positive case, a control matching the prediction, flaky or unwritten outputs, an A8 violation and a wrong commit fail. `test_judge_fails_a_disagreeing_positive_case` fails if the judge's positive branch always passes.
