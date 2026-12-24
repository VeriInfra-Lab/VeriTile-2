# GPU batch `tilescale-t06-k12-p2p-001` (Refs #2587, K12)

Protocol-1 distributed GPU batch for the **project-written** TileScale kernel for K12, [k12_inter_node_p2p.py](../../../../bench/tilelang/tutorials/T06/k12_inter_node_p2p.py). It mirrors Triton-distributed `kernel_inter_node_p2p_for_same_local_rank` ([06-inter-node-reduce-scatter-fixed.py](../../../../bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py), `T06:234`). Neither pinned TileScale tree (`71e71457`, `9ba8a605`) has an inter-node NVSHMEM reduce-scatter (#2683); owner list 79 item 3c asked for a project-written source.

No proof covers the source yet. The proof waits for the #2597 approach, so this batch is evidence for the source only.

**Logical nodes only.** TileScale `71e71457` has no inter-node transport. The kernel runs with `LOCAL_WORLD_SIZE = 1`, so the two ranks of one machine are two logical nodes, and `T.put_block` is a plain NVLink peer copy. The batch says nothing about NVSHMEM inter-node puts.

## Environment

- `sm_90`, `gpus: 2`, `nodes: 1`, `env: tilescale` (`71e71457d40ed6e6a2dad297936bfdbff21d104b`), `launcher: tilescale`, `repeats: 5`, `free_memory_per_gpu_gib: 1`.
- Exclusive pair: no (no timing, under 1 MiB per GPU).
- Assumption checked: `A8` (`p2p_native_atomic_supported`, `platform_facts.a8_link_failures`).
- Runtime modules: [modules.json](modules.json) (15 TileScale `71e71457` modules, each verified by SHA-256 before use).

## Tests

Each rank holds an `int8` input `[2 * M_PER_RANK, N]` cast to BF16 and a symmetric output filled with 992.0. After one launch, slice `peer` of each rank's output must hold the peer's input slice for this node, and the own slice stays 992.0. The judge predicts with `reference_inter_node_p2p` of the source at `spec_offset = 0`.

| Test | `M_PER_RANK`, `N`, `OFFSET` | Predicted verdict |
| --- | --- | --- |
| `k12_p2p/logical_nodes` | 128, 64, 0 | `pass` |
| `k12_p2p/logical_nodes_wide` | 32, 1024, 0 | `pass` |
| `k12_p2p/negative_offset_self` | 128, 64, 1 | `expected_mismatch` on 5/5: with two nodes every rank puts into its own output and the peer slice keeps 992.0 |

The control runs the unmodified kernel; only a launch parameter changes. A control that matches the prediction is `unexpected_match` and fails the batch.

## Rule 10.6 note

Triton-distributed K12 is a stage of the T06 pipeline; `tutorials-repaired-001` records only the final reduce-scatter output. There is no standalone Triton-distributed K12 output to compare, so the judge uses the pure-Python reference of the source.

## Checks

```bash
python3 -B experiments/interp_gpu/batches/tilescale-t06-k12-p2p-001/harness.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k12-p2p-001 -p 'test_*.py'
```

The unit tests build synthetic bundles: an agreeing bundle passes, and each disagreeing positive case, a control matching the prediction, flaky or unwritten outputs, an A8 violation and a wrong commit fail. `test_judge_fails_a_disagreeing_positive_case` fails if the judge's positive branch always passes.
