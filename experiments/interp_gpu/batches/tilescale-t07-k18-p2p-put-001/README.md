# `tilescale-t07-k18-p2p-put-001`

Refs `#2587` (K18, owner list 79 item 3c). Project-written (项目自写) source; not an upstream
TileScale kernel.

## Scope

Protocol-1 distributed GPU batch for the project-written TileScale source
[`bench/tilelang/tutorials/T07/k18_p2p_put_block.py`](../../../../bench/tilelang/tutorials/T07/k18_p2p_put_block.py)
(`p2p_put_block_kernel`). It targets one H800 NVLink pair (`sm_90`, `gpus: 2`, `nodes: 1`,
`env: tilescale` at `71e71457d40ed6e6a2dad297936bfdbff21d104b`, `launcher: tilescale`, `repeats: 5`
fresh launches per test, `assumptions: ["A8"]`). Exclusive pair: no. Suggested `[gpu]` request
`free_memory_per_gpu_gib`: `1`.

## Origin and evidence boundary

- **Why project-written:** neither pinned TileScale tree (`71e71457`, `9ba8a605`) has a separate
  AG+GEMM relay kernel (#2683). The source mirrors Triton-distributed
  `nvshmem_device_producer_p2p_put_block_kernel` in
  [`07-overlapping-allgather-gemm-fixed.py`](../../../../bench/dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py);
  its docstring lists the deviations (fused NVSHMEM put-with-signal split into `T.put_block`,
  `T.sync_threads()` and a system-scope release `T.st`; `int32` signal; element count).
- **No Lean proof.** The cell stays unproved; the proof waits for the #2597 approach. This batch is
  runtime evidence for the source in the pinned TileScale environment only.
- **Logical nodes only.** The two ranks are two logical nodes of one GPU each
  (`LOCAL_WORLD_SIZE = 1`), so the relay crosses NVLink, not an inter-node transport.
- **What the run does not test:** the harness reads the buffers after kernel completion and a host
  barrier, so the run does not test whether the flag store orders after the data put.

## Rule 10.6 cross-front-end comparison

Reference-only scope: the judge compares against the source's pure-Python reference
(`reference_p2p_put_block`). It does not compare against the Triton-distributed T07 GPU evidence
([#1863](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1863)), which runs the whole AG+GEMM
launch at another geometry.

## Tests and pre-run predictions

| Test ID | Geometry | Prediction |
| --- | --- | --- |
| `k18_p2p_put/exact` | `WORLD_SIZE=2, LOCAL_WORLD_SIZE=1, M_PER_RANK=16, N=64, NUM_CTAS=1, SIGNAL_TARGET=1`, exact integer `int8` -> `fp16` | Bit-identical `pass` (each rank holds both segments, `signal_buffer[peer] == 1`, 5/5 repeats) |
| `k18_p2p_put/normal` | as above with `NUM_CTAS=2` (CTA 1 has no loop iteration), `SIGNAL_TARGET=7`, normal `fp16` | Bit-identical `pass` (5/5 repeats) |
| `k18_p2p_put/negative_single_node` | control: unmodified kernel with `LOCAL_WORLD_SIZE=2` (one node, no put) | Deterministic `expected_mismatch` on 5/5 repeats (matches the single-node reference, rejects flaky) |

The control is a launch-parameter change, not a source mutant. The source mutants are in
[`check_sources.py`](../../../../bench/tilelang/tutorials/T07/check_sources.py) `--self-test`.

## Verification commands

- Regenerate or check the request: `python3 -B experiments/interp_gpu/batches/tilescale-t07-k18-p2p-put-001/harness.py --check`
- CPU unit tests: `python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t07-k18-p2p-put-001 -p 'test_*.py'`
- Offline judge: `python3 -B experiments/interp_gpu/batches/tilescale-t07-k18-p2p-put-001/judge.py <bundle> --request-commit <40-hex>`
