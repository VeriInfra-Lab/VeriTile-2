# DeepEP v1 repaired pipeline with the cached dispatch

The [request `deepep-v1-variant-intranode-005`](../batches/deepep-v1-variant-intranode-005/batch.json) is the first GPU run of the repaired notify kernels K23, K24 and K27 and of the cached dispatch K26. It runs the whole intranode pipeline of [TileScale at 9ba8a605](https://github.com/tile-ai/tilescale/tree/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep) with every repair that has a source patch on main, together with the unpatched port as a control ([#2610](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2610)).

## Source

The entry `dispatch_variant.py::run_repaired` materializes the pinned port from Git, as the [dispatch variant](DispatchVariant.md) does, and applies four patches in this order:

| Patch | Kernels | Sites |
| --- | --- | --- |
| [dispatch-release.patch](dispatch-release.patch) | K25, K26, K28 | DD 432/434, 511, 674/676, 740; DC 265 |
| [combine-cta.patch](combine-cta.patch) | K28 | the three CTA-shared arrays ([CombineVariant.md](CombineVariant.md)) |
| [notify-barrier-acquire.patch](../../../bench/tilelang/deepep_v1/notify-barrier-acquire.patch) | K23, K24 | system-scope acquire after the `barrier_blocks` exits at DD 70, DD 99 and DD 208 |
| [notify-combine-barrier-acquire.patch](../../../bench/tilelang/deepep_v1_combine/notify-combine-barrier-acquire.patch) | K27 | system-scope acquire after the `barrier_blocks` exit at DC 39 |

These are the repaired variants that the K23, K24 and K27 theorems of #2640 and the K25, K26 and K28 theorems describe. The third repair (#2605) has no source patch: its `nc=True` loads run as pinned. K22 runs unchanged. The judge pins the two changed files: `intranode/dispatch.py` `dc17a22b…` and `intranode/combine.py` `3dcbf6f4…`. `git apply` and GNU `patch` both give these bytes from the pinned files. The other six files keep their original hashes from [source-sha256.json](source-sha256.json). The control entry `run_original` materializes the same tree and runs its unpatched `original` directory.

**Model deviations.** These are the source variants. The models the theorems are stated on differ from them in three ways. The K27 model runs the `send_head` scan in CTA 0 before DC 39, whereas the source runs it in CTAs 1..num_channels. It also treats the non-coherent load at DC 56 as a plain load (DL-86). And the theorems assume the A5(a) folding, which is not proved. Only the one-channel `_ring24` cases have the models' shape; the default-ring cases are execution evidence for the source variants only.

## Steps and cases

With `launch.cached`, each rank runs layout (K22), dispatch (K23, K25), a second dispatch with the returned handle (K24, K26), and combine (K27, K28). The second dispatch makes the call of the port's own `--cached` test (`intranode/example_intranode.py:66-69`) with the handle of the first dispatch. Its rows are kept as `cached_recv_x`, and combine takes them in place of the first dispatch's rows. The judge requires `cached_recv_x` to hold the rows of `recv_x`.

All four tests use the inputs, outputs, two ranks and two repeats of the [small-ring request](../batches/deepep-v1-variant-intranode-003/batch.json), plus `cached_recv_x`:

| Test | Source | Ring |
| --- | --- | --- |
| `repaired/rank_weighted` | repaired | default: 20 SMs, 10 channels, 256 receive slots |
| `repaired/rank_weighted_ring24` | repaired | 2 SMs (one channel), 24 receive slots, 8-row combine rounds |
| `original/rank_weighted` | original | default |
| `original/rank_weighted_ring24` | original | as above |

The small ring is the one-channel geometry (`num_sms = 2`) of the K23, K24 and K27 models. The cached dispatch uses the same queue protocol and send and receive blocks as the ordinary dispatch, so the positive waits of the [small-ring table](DispatchVariant.md#compare-with-head-dependent-ring-reuse) apply to K26 too. Senders reuse slots only after the receiver publishes its head at DD 740. Both dispatch calls use the same symmetric buffers. K24 therefore starts from the channel control words that K25 left behind and must clear them before K26 starts.

## Judge

```sh
python3 -B -m unittest discover -s experiments/interp_gpu/deepep_v1 -p test_repaired_pipeline.py -v
python3 experiments/interp_gpu/deepep_v1/judge_repaired.py "$RESULT_BUNDLE"
```

For each test the judge checks every output of every rank and repeat against the CPU reference in `judge.py`, together with the platform and A8 records. It checks the source record of each rank in each repeat against its entry's pins, the executed ring line on the small ring, and the metadata. `equal` needs all of them.

## Limit

`equal` shows only that the source completes with outputs equal to the reference, including the cached dispatch. It does not observe the races that the repairs remove, and the control is expected to be `equal` too: the K23-shaped run (#2204) saw no stale read with or without the acquire. A `different` control would be a candidate, not a confirmed finding, until it is classified under #1709. No source-to-model translation is proved (#2610, #2597).
