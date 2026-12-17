# Two-rank A07 controls for #2074

This protocol-1 request uses the TileScale [scalar store test and allocator pattern](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/testing/python/distributed/primitives/comm/test_remote_st.py#L40-L74). Expose exactly two local SM90 GPUs with peer access in the `tilescale` environment. Before each launch, the runner verifies the SHA-256 pins of the launcher, allocator harness and module manifest against the request. The launcher starts a fresh pair of ranks for each of five repeats per case. The installed TileScale Python source hashes in [modules.json](modules.json) come from that revision. They check the host, allocator, tensor, JIT and distributed language surfaces. They do not attest to a compiled binary.

The control is [A07](../../../../tests/dist_litmus/a07_queue_tail_release_acquire.py). The other three launches use the signed [E.1 edits](../../../eval/mutants/proposals.json), with no extra change to the lane, grid or instructions. The request hashes each source and the harness regenerates the signed inventory before compiling. Rank 0 writes 42 to the peer and publishes tail 1. Rank 1 records its load in a separate local word. The barriers around the kernel bracket initialization and readback without ordering the two lanes inside the kernel.

## Validation

Run the CPU checks from the repository root.

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-mutants-001 -p 'test_*.py'
```

After coordinator review, the GPU worker uses the normal dist runner. On the judging side, check out the request commit and run the following command with the returned bundle.

```sh
python3 experiments/interp_gpu/batches/tilescale-mutants-001/judge.py "$bundle" --request-commit "$commit"
```

The judge checks the platform record, environment, rank exits, output digests and the three int32 words per rank. Rank 0 must retain `[0, 0, -1]`. Rank 1 must end with data 42 and tail 1. A recorded load of 0 counts as a stale observation. A stale control invalidates comparisons. A compile rejection, timeout or runtime failure gives no trigger rate. Five matches provide no guarantee about other schedules. In particular the noncoherent edit tests a source restriction even if no value differs. No GPU measurement is included here.
