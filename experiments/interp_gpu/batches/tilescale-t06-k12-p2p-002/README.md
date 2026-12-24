# GPU batch `tilescale-t06-k12-p2p-002` (Refs #2587, K12)

## Supersedes `tilescale-t06-k12-p2p-001`

**This batch supersedes [tilescale-t06-k12-p2p-001](../tilescale-t06-k12-p2p-001/README.md) (`"supersedes":
"tilescale-t06-k12-p2p-001"`).** The FAIL verdict on [#2865](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2865)
stands as recorded.

**Reason.** In `-001`, `k12_p2p/logical_nodes_wide` (`M_PER_RANK = 32`, `N = 1024`) was predicted to pass but ended in
`compile_error`: both ranks failed while TileScale `71e71457` lowered `kernel_inter_node_p2p_for_same_local_rank`
(`tilelang.lower`, CUDA pass pipeline, `StorageRewrite`, raised in `tvm::tl::VectorTypeAccessChecker::OnArrayAccess`)
with

```text
tvm.error.InternalError: Can't fetch the lanes of a scalable vector at a compile time.
```

This is a candidate compile refusal of the pinned toolchain at this shape, not a finding about the K12 algorithm.
Whether the cause lies in the source or in TileScale is open.

**Change.**
- `k12_p2p/logical_nodes` and the control `k12_p2p/negative_offset_self` are kept unchanged, with the same inputs and
  predictions.
- `k12_p2p/logical_nodes_wide` keeps its shape and inputs. Its test record gains `expected_refusal`, holding the
  message above, and the judge now predicts that refusal instead of `pass`.
- Four compile-only sweep cases are added (below).
- `batch.json` otherwise differs from `-001` only in `batch_id`, `supersedes`, the `entry` paths and the notes that
  state the new predictions.

**Not reproduced on a CPU; the GPU run sweeps instead.** The repository pins TileScale `71e71457`, but it holds no
TileScale build, and the development host has neither TileScale (TVM) nor torch. So the lowering was not reproduced
here, and the smallest failing shape is not known. The only data points are from the `-001` GPU run: 128 × 64 (8,192
elements per `T.put_block`) compiles, and 32 × 1024 (32,768 elements) is refused. Whether the threshold depends on `N`
alone or on `M_PER_RANK · N` is open. Under the coordinator's decision (option (b) on #2865), the GPU host, which has
TileScale, runs a compile-only sweep in this batch:

| Sweep case | `M_PER_RANK`, `N` | `M_PER_RANK · N` | Separates |
| --- | --- | --- | --- |
| `k12_p2p/sweep_m32_n256` | 32, 256 | 8,192 | `N` at `M = 32` |
| `k12_p2p/sweep_m32_n512` | 32, 512 | 16,384 | `N` at `M = 32`; also the `M·N = 16,384` point at `N = 512` |
| `k12_p2p/sweep_m32_n768` | 32, 768 | 24,576 | `N` at `M = 32` |
| `k12_p2p/sweep_m48_n512` | 48, 512 | 24,576 | `M·N` at `N = 512` |

The requested point `M·N = 16,384` at `N = 512` is the shape (32, 512), so one case covers both. Each sweep case runs
once. Each rank compiles the kernel and writes only its `topology` output, with code 3; the kernel is not launched.
**Prediction: `record` (exploratory).** The judge reports `compiled` or `expected_refusal` (the pinned message at least
once per rank). Neither outcome fails the batch, and neither is a verdict: these cases only locate the threshold. Any
other outcome of a sweep case, such as another compile error or a runtime error, fails the batch, because the record
would be unusable. If every shape above the working case is refused, the K12 cell's admitted range is narrowed in the
limits table (coordinator decision on #2865).

**Predictions:** `logical_nodes` passes bit for bit on 5/5 repeats; `logical_nodes_wide` is refused with the message
above; `negative_offset_self` gives `expected_mismatch` on 5/5 repeats; the four sweep cases are `record`.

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
| `k12_p2p/logical_nodes_wide` | 32, 1024, 0 | `expected_refusal`: `compile_error` on its single attempt, on both ranks, with the exact `expected_refusal` message as a line of `stderr.log` at least once per rank |
| `k12_p2p/negative_offset_self` | 128, 64, 1 | `expected_mismatch` on 5/5: with two nodes every rank puts into its own output and the peer slice keeps 992.0 |
| `k12_p2p/sweep_m<M>_n<N>` (four) | see the sweep table, 0 | `record`: compile only, one attempt; `compiled` or `expected_refusal`, not a verdict |

The control runs the unmodified kernel; only a launch parameter changes. A control that matches the prediction is `unexpected_match` and fails the batch. A wide case that compiles is `unexpected_compile`, and a compile error with fewer than one pinned-message line per rank, or on one rank only, is `other_compile_error`; both fail the batch. `stderr.log` interleaves the ranks, so the per-rank count is the check.

## Rule 10.6 note

Triton-distributed K12 is a stage of the T06 pipeline; `tutorials-repaired-001` records only the final reduce-scatter output. There is no standalone Triton-distributed K12 output to compare, so the judge uses the pure-Python reference of the source.

## Checks

```bash
python3 -B experiments/interp_gpu/batches/tilescale-t06-k12-p2p-002/harness.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k12-p2p-002 -p 'test_*.py'
```

The unit tests build synthetic bundles: an agreeing bundle passes, and each disagreeing positive case, a control matching the prediction, flaky or unwritten outputs, an A8 violation and a wrong commit fail. `test_judge_fails_a_disagreeing_positive_case` fails if the judge's positive branch always passes.
