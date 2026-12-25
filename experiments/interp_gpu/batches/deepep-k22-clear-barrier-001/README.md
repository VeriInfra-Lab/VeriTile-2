# DeepEP K22 clear ordering in the generated CUDA (`deepep-k22-clear-barrier-001`)

Owner list 80 item 4a, [#2597](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2597). The batch compiles K22
(`get_dispatch_layout_kernel`, [get_dispatch_layout.py](../../../../bench/tilelang/deepep_v1/intranode/get_dispatch_layout.py),
an unmodified copy of TileScale `9ba8a605` `examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py`)
with the pinned TileScale `9ba8a605` JIT and exports the generated CUDA. It launches no kernel.

The question is whether a CTA barrier lies between the block-wide `T.clear(tokens_per_rank_per_thread)` at
`DL:120` and the increment `tokens_per_rank_per_thread[tx, j - rank_begin_idx] += 1` at `DL:143`. The source has no
`T.sync_threads()` there. `DL85ClearOrdering` (DL-85) records that lowering must either clear only thread `tx`'s own
row or insert a barrier. The same check runs on the expert site (`DL:89` clear, `DL:101` increment).

## Tests

One H800 (`sm_90`), `env: tilescale-deepep`, `mode: compare`, shared occupancy, untimed, 1 GiB free memory per GPU.

| Test | `num_topk` | `num_experts` | `num_ranks` | Rank CTAs | Note |
| --- | --- | --- | --- | --- | --- |
| `k22/e8_r2_k2` | 2 | 8 | 2 | 1 | geometry of `gpu-results` `3c42cd52` |
| `k22/e64_r8_k8` | 8 | 64 | 8 | 1 | `num_ranks == ranks_per_sm` |
| `k22/e256_r16_k8` | 8 | 256 | 16 | 2 | two rank CTAs |
| `k22/e24_r3_k6` | 6 | 24 | 3 | 1 | odd rank count |
| `k22/e32_r4_k1` | 1 | 32 | 4 | 1 | top-1 |

Outputs: `cuda_source` (`uint8[65536]`, the text of `kernel.get_kernel_source()`, zero-padded) and `meta`
(`int32[6]`: source length, the three geometry values, threads, 1). The harness checks the SHA-256 of the K22 copy, of
the same file in the TileScale checkout, and of four TileScale modules (the pins of
`deepep-k23-barrier-exit-acquire-001`, which ran with them).

## Judge

[judge.py](judge.py) finds the kernel body, takes the first shared-memory `+ 1` increment after the
`rank_begin_idx` assignment (`DL:143`) and the last zero store into shared memory before it (`DL:120`), and looks for
a full CTA barrier between them (`__syncthreads()`, or `bar.sync 0` / `barrier.sync 0` in inline PTX) at the
shallowest brace depth between the two, so a barrier inside a branch or inside the clear loop does not count.

| Class | Meaning |
| --- | --- |
| `barrier-present` | an unconditional full CTA barrier lies between the clear and the increment |
| `barrier-absent` | clear and increment found, no such barrier (owner list 80 item 4b: a litmus batch follows; the K22 reading stays a candidate) |
| `compile-failed` | status `compile_error` |
| `unavailable` | any other non-`ok` status |
| `unrecognized` | clear or increment not found; read the source by hand |

The report also carries the excerpt between the two statements, named barriers or other `sync` statements seen
there, and for `k22/e8_r2_k2` whether the kernel body equals the one in `fixtures/`.

## Prediction

`barrier-present` at both sites on all five geometries. Basis:
[fixtures/k22-e8-r2-k2-3c42cd52.cu](fixtures/k22-e8-r2-k2-3c42cd52.cu) is the K22 CUDA that TileScale `9ba8a605`
generated for `e8_r2_k2` and printed in `gpu-results` `3c42cd52`
(`results/deepep-v1-intranode-001/intranode/identity/stderr.log`, lines 69–158); the judge classifies it
`barrier-present` at both sites (`python3 -B judge.py --source fixtures/k22-e8-r2-k2-3c42cd52.cu`). For the other four
geometries the prediction is an inference.

The fixture also shows that for the rank buffer (`ranks_per_sm = 8`) the clear is not an own-row clear: thread `tx`
stores `int4` zeros at words `1024 + 4·tx` and `2048 + 4·tx`, while its row `tx` is words `1024 + 8·tx` to
`1031 + 8·tx`. Ordering therefore rests on the barrier, not on the own-row reading.

## Commands

```sh
PYTHONPATH=scripts python -m gpurun run experiments/interp_gpu/batches/deepep-k22-clear-barrier-001 --out <work>/results/deepep-k22-clear-barrier-001
PYTHONPATH=scripts python3 -m gpurun check-platform experiments/interp_gpu/batches/deepep-k22-clear-barrier-001 <bundle>
python3 -B experiments/interp_gpu/batches/deepep-k22-clear-barrier-001/judge.py <bundle> --request-commit <40-hex>
python3 -B experiments/interp_gpu/batches/deepep-k22-clear-barrier-001/harness.py --check
python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-k22-clear-barrier-001 -p 'test_*.py'
```

Evidence for the named geometries and the pinned compiler only. No ledger or limits row changes until the result is
judged.
