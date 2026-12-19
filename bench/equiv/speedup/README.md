# V3 paired runs

**GPU agreement (`pair match only` per #2168/#2199), VeriTile Lean interpreter reference verdicts (`agree` on 9/9 cases via `VeriTile.Interp` / `v3-interp-refs`, #2234), and timing medians recorded (no released speedup ratios).** See the generated [results table](results.md) ([#259](https://github.com/VeriInfra-Lab/VeriTile-2/issues/259)) and the [9-case interpreter reference verdict table](../agreement/README.md#interpreter-reference-verdicts-2234) ([#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)). [One manifest](manifest.json) fixes the inputs and
launch configurations for [#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258)
and [#260](https://github.com/VeriInfra-Lab/VeriTile-2/issues/260). All three pairs
have judged GPU pair agreement (`pair match only` in [#2168](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2168)
and [#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199)), **`agree`**
in the Interpreter reference column across all 9 cases via `VeriTile.Interp`
([`V3InterpReferences.lean`](../../../tests/lean/equiv/V3InterpReferences.lean) /
`v3-interp-refs`, [`scripts/equiv/v3_references.py`](../../../scripts/equiv/v3_references.py),
and unmodified `v3_judge.py --references`; [#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)),
and judged paired timing medians (V3.1 in [#2169](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2169), V3.7 in
[#2173](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2173), V3.8 in
[#2174](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2174)), with all ratios
**withheld** pending review of the `#2234` interpreter references and `#258` owner sign-off.
(V3.8's Lean theorem `gemm_rs_overlap_equiv` is conditional on the explicit premise
A24, `t08_ring_wait_acquire`.)
Three protocol-v1 requests share this plan.
Its `base` pins the reviewed sources. Only the coordinator can announce a
runnable batch at a merged revision, after allocation.

## What to run

Each pair has three agreement cases. Time the normal V3.1 case with the **same input hashes**. Distributed inputs carry the rank as the first dimension.
Each rank uses its slice and writes its full declared output. The runner
prepares fresh inputs and sentinel-filled outputs. The distributed launchers
reinitialize communication state between sides. V3.1 allocates scratch during
the first warm-up and overwrites every scratch element before reading it.

| Pair | Original and candidate | Input coverage and binding limits |
| --- | --- | --- |
| [V3.1](../softmax_fusion/REPORT.md) | Four launches for row max, shifted exp, sum and divide, then a separate run of the single fused kernel | Both sides must round exp to FP16 and widen it to FP32. The original uses FP32 max/sum vectors and an FP16 exp matrix. One CTA processes a whole row. Partial tiles are out of scope for V3.1 because its [loads](../softmax_fusion/Kernels.lean) are unmasked. The approved third case, `rows129`, uses a second normal input with 129 full rows. |
| [V3.7](../ag_gemm_overlap/REPORT.md) | Sequential all-peer waits before GEMM versus per-tile waits on the repaired two-rank T07 path | One node. Start with the local A slice in its own slot, local ready 1, remote ready 0. B is stored as N by K. The 129-row case crosses a shard boundary, as in `Examples.straddleShape`. The [host](../../dist/tutorials/T07/07-overlapping-allgather-gemm-fixed.py#L394-L475) derives its SM count from hardware and the example requires a multinode context. The [single-node harness](../../../experiments/interp_gpu/batches/v3-dist-001/t07.py) selects two CTAs and omits the empty inter-node grid. |
| [V3.8](../gemm_rs_overlap/REPORT.md) | Wait for all four local segments before ring stage 0 versus the overlapped four-rank T08 ring | The theorem uses four logical rows and two columns. The [physical producer](../../dist/tutorials/T08/08-overlapping-gemm-reduce-scatter-fixed.py#L292-L351) requires block-aligned rows per rank. The [harness](../../../experiments/interp_gpu/batches/v3-dist-001/t08.py) uses the single-node, four-rank ring. |

The [fixture decision](https://github.com/VeriInfra-Lab/VeriTile-2/issues/260) specifies the V3.8 physical inputs on rank r as
`A_gpu[i,k] = A[r,i//128,k]`, `B_gpu[j,k] = B[r,k,j//256]` in contiguous
row-major storage. This makes two producer tiles per segment. The K=72
case leaves eight valid elements in the last K tile. The judge checks
replication within each 128 by 256 rectangle of the local 128 by 512 output.
Checking against the interpreter additionally requires reference tensors. The [Lean theorem](../gemm_rs_overlap/Equiv.lean#L1556)
works on logical cells. Its scope excludes physical replication, GPU
arithmetic and launch behavior. If hardware shows a different mapping, report
the discrepancy on #258 and preserve this fixture.

## Request and measurement conditions

The coordinator chose separate [protocol-v1](../../../documents/GpuExchangeProtocol.md)
requests for the three modes on [#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258).
Each request uses the existing reader. The GPU operator needs the merged revision.

| Request | Cases | GPU agreement | Interpreter reference | Paired timing |
| --- | --- | --- | --- | --- |
| [v3-agree-001](../../../experiments/interp_gpu/batches/v3-agree-001/batch.json) | V3.1 `normal`, `rows129`, `special` | pair match only (3/3 cases; [#2168](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2168)) | `agree` (3/3 cases via `VeriTile.Interp` / `v3-interp-refs`; [#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)) | — |
| [v3-timing-001](../../../experiments/interp_gpu/batches/v3-timing-001/batch.json) | V3.1, normal | — | — | `0.06314` / `0.03022 ms` (10 warm-ups / 51 repeats, p25–p75 `0.06239–0.06431` / `0.02986–0.03062 ms`, ratio **withheld**; [#2169](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2169)) |
| [v3-dist-001](../../../experiments/interp_gpu/batches/v3-dist-001/batch.json) | V3.7 at two ranks, `normal`, `boundary`, `special` | pair match only (3/3 cases; [#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199)) | `agree` (3/3 cases × 2 ranks via `VeriTile.Interp` / `v3-interp-refs`; [#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)) | not timed (protocol v1, #1640; medians in #2173, ratio withheld) |
| [v3-dist-001](../../../experiments/interp_gpu/batches/v3-dist-001/batch.json) | V3.8 at four ranks, `normal`, `boundary`, `special` | pair match only (3/3 cases; [#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199)) | `agree` (3/3 cases × 4 ranks via `VeriTile.Interp` / `v3-interp-refs`; [#2234](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2234)) | not timed (protocol v1, #1640; medians in #2174, ratio withheld) |

**Judged V3.1 agreement (`v3-agree-001`, [#2168](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2168#issuecomment-7842181792)) and timing (`v3-timing-001`, [#2169](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2169)) record (2026-12-18):**
both requests pin `923c13ba945be16bcc1a0c530fdefc73c4581c27` on 1× NVIDIA H800
PCIe (`sm_90`), driver `565.57.01`, CUDA `12.6`, torch `2.9.1+cu126`, Triton
`3.5.1`, Python `3.11.17` (`env.json` SHA-256 `4b6b804f…`, identical across both
bundles; `gpurun check-platform` and unmodified `v3_judge.py` exit `0`).
- **Agreement (`v3-agree-001`, [#2168](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2168)):**
  `gpu-results` commit `9cf1c9501f8f43f3bfec1df85ae19857aae70a2f`
  (`results/v3-agree-001/`, 18 files, 6 tensors, `DONE` present), manifest
  SHA-256 `fead21aff6f69ab1cded675c14185266836310eeb62f98780c21eff8baa3f2d2`.
  All 3 tests (`V3.1/normal` 256×256, `V3.1/rows129` 129×256, `V3.1/special`
  256×256; `exp_roundtrip` fp16, `B=256`, `num_warps=4`) are **`pair match only`**
  on GPU (byte-identical between the two GPU sides, 0 sentinel cells) and reach
  **`agree`** in the Interpreter reference column against `VeriTile.Interp`
  (`v3-interp-refs`, `#2234`: `0` gate, `0` strict FP32, `0` NaN/Inf failures;
  see [agreement/README.md](../agreement/README.md#interpreter-reference-verdicts-2234)).
- **Timing (`v3-timing-001`, [#2169](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2169)):**
  `gpu-results` commit `a41336dc54b7ea176761d50adf0f4cc186f7ae83`
  (`results/v3-timing-001/`, 6 files, no tensors, `DONE` present), manifest
  SHA-256 `b21a7151b307b59cc17606df5f88e0e81b1101a10b077725d73bef415523c4a9`.
  `V3.1/normal` (10 warm-ups, 51 measured samples, original then candidate):
  original median **`0.06314 ms`** (p25–p75 `0.06239–0.06431 ms`, range
  `0.06153–0.06855 ms`), candidate median **`0.03022 ms`** (p25–p75
  `0.02986–0.03062 ms`, range `0.02900–0.03687 ms`), ratio **withheld** (`#258`
  owner sign-off pending). At this size
  the host wall clock from dispatch through `torch.cuda.synchronize` is likely
  dominated by launch and synchronization overhead (protocol §4), so no speedup
  is stated or inferred.

**Judged `v3-dist-001` agreement record ([#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199#issuecomment-7853017190), 2026-12-18):**
request commit `44cd149d0aacf2b1053fabd9c46d0a9d755ae8f0`, `gpu-results` commit
`7872ac3f4076f21be3517626432493498cecf61b` (`results/v3-dist-001/`, 57 files,
`DONE` present), manifest SHA-256
`aae23b8ee5a208209e5465967ddbaa67352e3aab51b2ba17312019c2b41f203c`. All 6 cases
(`V3.7/{normal,boundary,special}` at 2 ranks and `V3.8/{normal,boundary,special}`
at 4 ranks, 5 fresh repeats each on 4× NVIDIA H800 PCIe `sm_90`) are
**`pair match only`** on GPU (original equals candidate, byte-identical across
repeats, unmodified `v3_judge.py --dist` and `gpurun check-platform` exit `0`)
and reach **`agree`** in the Interpreter reference column against
`VeriTile.Interp` (`v3-interp-refs` via
[`scripts/equiv/v3_references.py`](../../../scripts/equiv/v3_references.py) +
unmodified `v3_judge.py --references`, see [agreement/README.md](../agreement/README.md#interpreter-reference-verdicts-2234)).
Ratios remain **withheld** pending review of the `#2234` interpreter references and `#258`
owner sign-off; protocol-2 timing medians come from [#2173](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2173)
and [#2174](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2174) ([#1640](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1640)).

The distributed launcher emits two outputs per rank. The V3.7 sequential
baseline waits for all peers first and retains the per-tile checks in the
shared consumer. These redundant checks differ from the pure GEMM phase
in the sequential Lean model.
Protocol-v1 distributed wall time includes process startup. The protocol
does not provide paired timing for V3.7 or V3.8.
[#1640](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1640) tracks the extension.
The distributed request requires a new allocation of four GPUs.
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
and generated tensor hashes with the existing protocol readers. The V3.8
checks cover both input layouts, both output shapes and the physical tile
geometry for each case. Host tests use simulated device calls. The last
command prints the unrun table without reading any GPU results.

```sh
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/v3_batches.py
PYTHONPATH=scripts python3 -B -m unittest discover -s experiments/interp_gpu/batches -p 'test_v3*.py'
python3 -B experiments/interp_gpu/batches/v3_judge.py
```

The generator writes the three version 1 requests and two
[protocol 2 timing requests](../../../documents/GpuTimingProtocol.md#6-distributed-timing-protocol-2)
only with `--write`. The latter time the distributed normal cases independently
at two and four ranks respectively. Both protocol-2 timing runs are now judged
(request commit `923c13ba945be16bcc1a0c530fdefc73c4581c27`, 10 warm-ups and 51
measured pairs per rank and side on NVIDIA H800 PCIe `sm_90`, slowest rank per
iteration, original / candidate, ratios **withheld** pending review and `#258`
owner sign-off):

- **V3.7/normal (`v3-t07-timing-001`, 2 ranks, [#2173](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2173)):**
  `0.15305` / `0.12114 ms` (p25–p75 `0.15165–0.15475` / `0.11978–0.12268 ms`;
  ratio **withheld**; `gpu-results` commit
  `7d3daababd49cd256ef67bc1cf0682db6dada144`, manifest SHA-256
  `658b44de67e1caa71894d8088734090fe107cc13024da18eabfe2069979c2f10`).
- **V3.8/normal (`v3-t08-timing-001`, 4 ranks, [#2174](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2174)):**
  `0.30702` / `0.30809 ms` (p25–p75 `0.30454–0.30896` / `0.30629–0.31015 ms`;
  ratio **withheld**; `gpu-results` commit
  `83199d602e7affd0076ca0ff89db386d44f92e4e`, manifest SHA-256
  `9045b51d3e6ece9bcd831f625e86f818308807062c9042433ee9cd2d4f7d67f2`).

At these sizes, host wall clock through device synchronization is likely
dominated by launch, signaling, and synchronization overhead (and V3.8's
interquartile ranges overlap); no speedup is stated or inferred. Full per-rank
medians and the combined per-bundle pin command are recorded in
[GpuTimingProtocol.md §6](../../../documents/GpuTimingProtocol.md#6-distributed-timing-protocol-2).
Run the checks again after regeneration and review the diff before
announcing a batch. The GPU return is always a separate artifact.
