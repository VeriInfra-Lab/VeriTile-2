# Triton-distributed DeepEP dispatch batch (`td-deepep-dispatch-001`, #2597)

The batch runs the four project-written (项目自写) Triton-distributed kernels of
[bench/dist/deepep_v1/](../../../../bench/dist/deepep_v1/dispatch.py) for the DeepEP v1 intranode cells
K22–K25 on one NVLink pair (`sm_90`, two GPUs, `env: triton-dist` at Triton-distributed `7908e4ea`,
launcher `triton-dist`). They are not upstream Triton-distributed kernels: the pinned tree has no
counterpart for them ([#2674](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2674#issuecomment-7972437955)).
Owner list 79 item 3c asked for a project-written source and a GPU batch for each cell; the proof waits
for the #2597 approach.

| Cell | Source | Algorithm of |
| --- | --- | --- |
| K22 | [get_dispatch_layout.py](../../../../bench/dist/deepep_v1/get_dispatch_layout.py) | `get_dispatch_layout_main` (`DL:78`) |
| K23 | [notify_dispatch.py](../../../../bench/dist/deepep_v1/notify_dispatch.py) | `notify_dispatch_main` (`DD:37`) |
| K24 | [cached_notify_dispatch.py](../../../../bench/dist/deepep_v1/cached_notify_dispatch.py) | `cached_notify_dispatch_main` (`DD:192`) |
| K25 | [dispatch.py](../../../../bench/dist/deepep_v1/dispatch.py) | `dispatch_main` (`DD:270`) |

Each file's docstring lists where it differs from the TileScale reference; no difference changes an output.
The request pins the four files by SHA-256.

## What one test does

Every rank fills the four channel cells with 7, then runs, in DeepEP's order:
K22 on its `topk_idx`; K23; K25 with payload `x`; K24; K25 again with payload `x_round2` on the cached
layout and prefix matrices. Host-side NVSHMEM barriers separate the stages, so reading a rank's cells
never races with a peer's next stage. The outputs of one rank:

| Output | Content | Kernel |
| --- | --- | --- |
| `layout` | `num_tokens_per_rank`, `num_tokens_per_expert`, `is_token_in_rank` (as 0/1) | K22 |
| `notify` | received tokens, aligned per-local-expert counts, `rank_prefix_matrix`, `channel_prefix_matrix` | K23 |
| `notify_cells` | the four channel cells after K23 (all zero) | K23 |
| `recv_x`, `recv_topk_idx`, `recv_topk_weights` | received rows, padded with 0, -1, 0 | K25 |
| `dispatch_meta` | `recv_src_idx` (padded with -1), `recv_channel_offset`, `send_head` | K25 |
| `cached_cells` | the four channel cells after K24 (all zero) | K24 |
| `recv_x_round2`, `dispatch_meta_round2` | the second dispatch | K24 + K25 |

`judge.py` computes every output in pure Python from the generated inputs and compares bytes. Payloads
are copies, so no floating-point arithmetic is claimed.

| Test | `T, H, K, E, C` | send chunk / queue slots / alignment | Expected |
| --- | --- | --- | --- |
| `dispatch/ragged` | 37, 96, 4, 8, 2 | 3 / 5 / 4 (queues wrap) | every output agrees on both ranks, 3 repeats |
| `dispatch/wide` | 128, 256, 8, 16, 4 | 6 / 16 / 8 | agree |
| `dispatch/sparse` | 5, 64, 2, 4, 4 | 1 / 2 / 1 (one empty channel) | agree |
| `control/layout_clamp` | as ragged | K22 gets `topk_idx` with -1 replaced by 0 | `layout` disagrees; `notify_cells`, `cached_cells` agree |
| `control/zero_expert_counts` | as ragged | K23 gets zero per-expert counts | `notify` disagrees; all else agrees |
| `control/zero_x` | as ragged | the first K25 gets a zero payload | `recv_x` disagrees; all else agrees |
| `control/skip_cached_notify` | as ragged | K24 and the second K25 are not launched | `cached_cells` disagrees; outputs before K24 agree |

`topk_idx` is uniform in `[-1, E - 1]`, so tokens select nothing, one rank or several, and a token may
name an expert twice; the reference counts that pair twice, as the kernels do.

## Premises of a run

- All `2 * C * R` dispatch programs of every rank are resident at once (at most 16 here); the senders and
  receivers spin on each other's flags.
- Peer stores and loads go over NVLink P2P (`dl.symm_at`), with `ld`/`st` at system scope; the
  rendezvous is NVSHMEM `barrier_all_block`.

## Free memory per GPU

`requires.free_memory_per_gpu_gib: 2` is an estimate from the tensor sizes, rounded up. The largest test is
`dispatch/wide` (`T = 128`, `H = 256`, `K = 8`, `E = 16`, `C = 4`, `buffer = 16`, two ranks). Each rank's GPU holds:

- inputs, all of them, as gpurun passes every rank the same inputs:
  `topk_idx` 2·128·8·8 + `x` 2·128·256·2 + `topk_weights` 2·128·8·4 + `x_round2` 2·128·256·2 = 286,720 B;
- outputs: 274·4 + 21·4 + 32·4 + 256·256·2 + 256·8·8 + 256·8·4 + 520·4 + 32·4 + 256·256·2 + 520·4 = 292,316 B;
- symmetric tensors: (2·2 + 2·8 + 4·4·2)·4 + 4·2·16·(256·2 + 4 + 8·8 + 8·4) = 208 + 78,336 = 78,544 B.

That is 657,580 B. Allow as much again for the kernels' own receive tensors, and the total stays under 2 MiB. The
remainder is the CUDA context, the Triton-distributed runtime and the NVSHMEM symmetric heap reserved at start-up.
`deepep-td-k26-k28-001` uses the same environment and launcher and states 2 GiB for that remainder, so the figure is
2 GiB. Shared occupancy, untimed: no exclusivity reason applies.

## Reproduction

CPU checks, from the repository root:

```sh
B=experiments/interp_gpu/batches/td-deepep-dispatch-001
python3 -B "$B/runner.py" --check
python3 -B -m unittest discover -s "$B" -p 'test_*.py'
```

The unit tests also run the K25 queue protocol in Python under random interleavings and check that the
reference's receive order and `send_head` follow from it, and that the judge fails a positive test on a
change to any single output.

Judging a returned bundle, with the merged request commit:

```sh
python3 -B "$B/judge.py" "$BUNDLE" --request-commit "$REQUEST_COMMIT"
```

No `[gpu]` request is opened by this change; the coordinator opens it after the batch lands.
