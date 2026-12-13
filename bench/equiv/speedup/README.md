# V3 paired runs

**Blocked before submission.** [One manifest](manifest.json) fixes the inputs and
proposed launches for [#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258)
and [#260](https://github.com/VeriInfra-Lab/VeriTile-2/issues/260). No measurements
or GPU verdicts exist here. The manifest records the plan. A runnable `batch.json` requires the decisions below.
Its `base` pins the reviewed sources. Only the coordinator can announce a
runnable batch at a merged revision.

## What to run

Each pair has three agreement cases. Time the normal case with the **same
input hashes**. Distributed inputs carry the rank as the first dimension.
Each rank takes its slice and writes its own full declared output. Reset the
outputs to their sentinels, all communication state and all scratch buffers
before each side of every iteration. Keep allocation, initialization and
input copies outside measurement.

| Pair | Original and candidate | Input coverage and binding still required |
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

The [exchange protocol](../../../documents/GpuExchangeProtocol.md) (§§2, 5–7, 9)
requires one mode and environment per batch. Its paired modes use one GPU.
`agree` rejects warm-up. `timing` returns no output tensor. The distributed
[rank runner](../../../scripts/gpurun/dist.py#L340) invokes a single `entry`,
and repeat wall time includes process startup. The two distributed pairs
therefore need a paired rank harness, a synchronized timing method and a
development-side judge. A four-GPU allocation needs separate approval.
The exception for `t08-path-001` covers only that batch. The
[timing smoke test](../../../experiments/interp_gpu/batches/timing-smoke-001/batch.json)
uses naive versus stable softmax and cannot serve as V3.1.

Keep one request plan. Before announcement, the coordinator must resolve
whether to extend the runner or authorize separate mode/environment batches,
reserve the batch and harness paths and settle V3.8's mapping and allocation.
All three pairs need executable bindings and interpreter references.
For distributed timing, the proposed sample is the slowest rank's elapsed
time for that iteration, after a shared start and synchronized device
completion on each rank. Retain each raw rank duration. This requires a
protocol decision.

Use the same operator-selected H800 device or rank mapping for both sides.
Follow the timing smoke schedule of 10 warm-ups then 51 measured repetitions,
original first each time. Preserve the raw bundle unchanged, including
`env.json` with GPU models, driver, CUDA, Python, PyTorch, frontend and NVSHMEM
versions where applicable. Reject missing samples and mismatched inputs.
Compute the ratio of original median to candidate median only after all
agreement cases for that pair are judged. Timing alone cannot establish
agreement.

## CPU preflight

From the repository root, replay the input hashes with the actual request
writer and exercise the version-1 loader on the incompatible combinations.
These probes never launch kernels.

```sh
PYTHONPATH=scripts python3 - <<'PY'
import hashlib, json, tempfile
from pathlib import Path
from gpurun import run
from interp import tensorfile

plan = json.loads(Path('bench/equiv/speedup/manifest.json').read_text())
assert [p['id'] for p in plan['pairs']] == ['V3.1', 'V3.7', 'V3.8']
for pair in plan['pairs']:
    for key in ('proof', 'source'):
        assert hashlib.sha256(Path(pair[key]).read_bytes()).hexdigest() == pair[key + '_sha256']
    namespace, name = pair['theorem'].rsplit('.', 1)
    text = Path(pair['proof']).read_text()
    assert 'namespace ' + namespace in text and 'theorem ' + name + ' ' in text
    assert len(pair['cases']) == 3 and sum(c['timed'] for c in pair['cases']) == 1
    for case in pair['cases']:
        with tempfile.TemporaryDirectory() as tmp:
            result = run.write_inputs(case, Path(tmp))
            assert result and all(item['match'] for item in result.values())
            for port in case['inputs']:
                t = tensorfile.read(Path(tmp, 'in', port['name'] + '.tensor'))
                assert t.sha256() == port['sha256']
        print(case['id'], len(result), 'inputs verified')

base = run.load_batch('experiments/interp_gpu/batches/timing-smoke-001')
probe = base['tests'][0]
multi = dict(probe, ranks=2, launcher='triton-dist')
single = {k: v for k, v in dict(multi, repeats=1).items() if k != 'warmup'}
for mode, test, reason in [('agree+timing', probe, 'not supported'),
                           ('agree', probe, 'without warm-up'),
                           ('agree', single, 'one operator-selected GPU'),
                           ('timing', multi, 'one operator-selected GPU')]:
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, 'batch.json').write_text(json.dumps(dict(base, mode=mode, tests=[test])))
        try:
            run.load_batch(tmp)
        except ValueError as error:
            assert reason in str(error), error
            print(mode, error)
        else:
            raise AssertionError('recheck the protocol decision')
PY
```
