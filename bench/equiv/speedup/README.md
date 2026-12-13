# V3 paired runs

**Not run.** [One manifest](manifest.json) fixes the inputs and
proposed launches for [#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258)
and [#260](https://github.com/VeriInfra-Lab/VeriTile-2/issues/260). No measurements
or GPU verdicts exist here. Three protocol-v1 requests share this plan.
Its `base` pins the reviewed sources. Only the coordinator can announce a
runnable batch at a merged revision.

## What to run

Each pair has three agreement cases. Time the normal V3.1 case with the **same input hashes**. Distributed inputs carry the rank as the first dimension.
Each rank takes its slice and writes its own full declared output. Reset the
outputs to their sentinels, all communication state and all scratch buffers
before each side of every iteration. Keep allocation, initialization and
input copies outside measurement.

| Pair | Original and candidate | Input coverage and binding limits |
| --- | --- | --- |
| [V3.1](../softmax_fusion/REPORT.md) | Four launches for row max, shifted exp, sum and divide, then a separate run of the single fused kernel | Both sides must round exp to FP16 and widen it to FP32. Preallocate FP32 max/sum vectors and an FP16 exp matrix. One CTA processes a whole row. A partial row would overrun the unmasked [loads](../softmax_fusion/Kernels.lean). The 129-row case uses another normal seed, following the [full batch convention](../../../experiments/interp_gpu/batches/seq-full-001/matrix.py). It does **not** cover a partial tile or meet a literal third-class requirement. |
| [V3.7](../ag_gemm_overlap/REPORT.md) | Sequential all-peer waits before GEMM versus per-tile waits on the repaired two-rank T07 path | One node. Start with the local A slice in its own slot, local ready 1, remote ready 0. B is stored as N by K. The 129-row case crosses a shard boundary, as in `Examples.straddleShape`. The [host](../../dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py#L394-L475) derives its SM count from hardware and the example requires a multinode context. A single-node harness must bind the requested two-CTA budget explicitly and omit the empty inter-node grid. |
| [V3.8](../gemm_rs_overlap/REPORT.md) | Wait for all four local segments before ring stage 0 versus the overlapped four-rank T08 ring | The theorem uses four logical rows and two columns. The [physical producer](../../dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-fixed.py#L292-L351) requires block-aligned rows per rank. Proposed mapping for review below. No two-rank, mesh or path-only result substitutes for it. |

For V3.8, proposed physical input on rank r is
`A_gpu[i,k] = A[r,i//128,k]`, `B_gpu[j,k] = B[r,k,j//256]` in contiguous
row-major storage. This makes two producer tiles per segment. The K=72
case leaves eight valid elements in the last K tile. Compare **every** element
of the 128 by 512 local output against the corresponding logical column
`j//256` on that rank. The [Lean theorem](../gemm_rs_overlap/Equiv.lean#L1556)
works on logical cells. This expansion, the producer arithmetic, the exact ring
path and the sequential and overlapping launch bindings still need validation.
Do not label the mapping as proved.

## Request and measurement conditions

The coordinator chose separate [protocol-v1](../../../documents/GpuExchangeProtocol.md)
requests for the three modes on [#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258).
Each request uses the existing reader. The GPU operator needs the merged revision.

| Request | Cases | Agreement | Paired timing |
| --- | --- | --- | --- |
| [v3-agree-001](../../../experiments/interp_gpu/batches/v3-agree-001/batch.json) | V3.1, three cases | not run | — |
| [v3-timing-001](../../../experiments/interp_gpu/batches/v3-timing-001/batch.json) | V3.1, normal | — | not run |
| [v3-dist-001](../../../experiments/interp_gpu/batches/v3-dist-001/batch.json) | V3.7 at two ranks and V3.8 at four ranks, three cases each | not run, V3.8 waiting for hardware | not run |

The distributed launcher emits two outputs per rank. The V3.7 sequential
baseline waits for all peers first and retains the per-tile checks in the
shared consumer. This measures a specific binding of the data path.
Protocol-v1 distributed wall time includes process startup and cannot
establish paired kernel speedups. Reserve four GPUs for this request.
Neither the allocation for `t08-path-001` nor the naive/stable softmax
timing smoke run transfers to this experiment.

Use the same operator-selected H800 device or rank mapping for both sides.
For V3.1 follow the timing smoke schedule of 10 warm-ups then 51 measured repetitions,
original first each time. Preserve the raw bundle unchanged, including
`env.json` with GPU models, driver, CUDA, Python, PyTorch, frontend and NVSHMEM
versions where applicable. Reject missing samples and mismatched inputs.
Compute the ratio of original median to candidate median only after all
agreement cases for that pair are judged. Timing alone cannot establish
agreement.

## CPU preflight

From the repository root, check the rendered requests, pinned sources
and generated tensor hashes with the actual protocol readers. These
commands do not launch kernels.

```sh
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/v3_batches.py
PYTHONPATH=scripts python3 -B -m unittest discover -s experiments/interp_gpu/batches -p 'test_v3*.py'
```

The generator writes the three request files only with `--write`.
Run the checks again after regeneration and review the diff before
announcing a batch. The GPU return is always a separate artifact.
