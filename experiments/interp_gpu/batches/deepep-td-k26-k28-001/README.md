# DeepEP K26–K28 in Triton-distributed, project-written (`deepep-td-k26-k28-001`)

Owner list 79 item 3c, [#2597](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2597). The batch runs the three
project-written (项目自写) Triton-distributed kernels of
[cached_dispatch_combine.py](../../../../bench/dist/deepep_td/cached_dispatch_combine.py) on two sm_90 GPUs of one NVLink
pair. They are not upstream Triton-distributed kernels: the pinned tree `7908e4e` has no counterpart for K22–K28
([#2674](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2674)). The kernels follow the algorithm of the TileScale
DeepEP port at `9ba8a605` with the repairs of [RepairedPipeline.md](../../deepep_v1/RepairedPipeline.md); the source
header lists how the work is mapped to programs instead of warp groups, and where the K27 barrier and the
acquire loads differ from the repaired variant's synchronization.

| Row | Kernel | TileScale entry |
| --- | --- | --- |
| K26 | `cached_dispatch_kernel` | `cached_dispatch_main` |
| K27 | `cached_notify_combine_kernel` | `cached_notify_combine_main` |
| K28 | `combine_kernel` | `combine_main` |

## Steps

Each rank, in one launch of `runner.py::run`:

1. Verifies the installed Triton-distributed `7908e4ea` modules and the source pin, then starts NVSHMEM.
2. Takes the routing mask of the inputs (as the kernels see it, see the controls) and computes the rank and channel
   prefix matrices with `runner.metadata`. Clears the symmetric queue words on every rank between two barriers. This
   host clear stands in for K24, which is not part of this batch.
3. K26: dispatches its tokens and records `recv_x`, `recv_src_idx`, `recv_channel_offset` and `send_head`.
4. K27: rewrites `send_head` and clears the queue heads and tails between two NVSHMEM barriers.
5. K28: sends the received rows back unchanged (the identity expert) with weights `((7t + 3k) mod 23 − 11) / 4` for
   source token `t` and lane `k`, and records the combined rows and weights.

Inputs: `x` int8 `[2, T, H]` in `[−60, 60]` (converted to BF16 on the device) and `mask` int8 `[2, T, 2]` in `{0, 1}`.
Every value is exact in BF16 and FP32, so the comparison is bit for bit.

| Test | `T`, `H`, top-k | Channels, ring slots, chunk | Expected |
| --- | --- | --- | --- |
| `two_channel` | 48, 64, 4 | 2, 8, 4 | agree |
| `one_channel_ring` | 80, 32, 2 | 1, 6, 3 | agree; many ring wraps |
| `two_channel/mask_flip` | as `two_channel` | as `two_channel` | control: token 0 flipped towards the next rank in the kernels' mask; must equal its own model and differ from the reference model in `send_head_dispatch`, `recv_src_idx` and `combined_x` |
| `two_channel/skip_notify_combine` | as above | as above | control: K27 replaced by a host clear; `send_head_combine` keeps the −1 entries |
| `two_channel/zero_combine_input` | as above | as above | control: K28 gets zero rows; `combined_x` is zero |

Two ranks, three fresh launches per test, launcher `triton-dist`, untimed and shared. **Free memory needed per GPU:
2 GiB** (tensors under 1 MiB; the rest is the CUDA context and the NVSHMEM heap). Per-test limit 600 s, batch 3600 s.
A hang in a queue wait ends the test by its time limit.

Predicted outcome, stated before any run: all five tests pass. A failure of a positive test is a candidate finding about
these project-written kernels only, not about Triton-distributed or TileScale. Passing runs are empirical evidence for
the named shapes on the recorded GPUs; they do not prove race freedom. No proof covers these kernels; the proof waits for
the #2597 approach.

## Reproduction

CPU checks, from the repository root:

```sh
B=experiments/interp_gpu/batches/deepep-td-k26-k28-001
python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

Judging a returned bundle, with the merged request commit:

```sh
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT" --format markdown
```

The judge requires the DL-03 platform records, then every output of every rank and repeat to equal the model of
`runner.py`: the reference model for the two positive tests and the control's own model for the three controls. The CPU
tests check that each control model differs from the reference model on its target outputs, that a judge whose positive
branch always passes fails them, and that agreeing controls fail.
