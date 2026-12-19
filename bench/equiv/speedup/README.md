# V3 paired runs

**Partial GPU agreement only (no released speedup ratios).** [One manifest](manifest.json) fixes the inputs and
launch configurations for [#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258)
and [#260](https://github.com/VeriInfra-Lab/VeriTile-2/issues/260). V3.1 remains
not run; V3.7 and V3.8 GPU agreement (`v3-dist-001`, [#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199))
is judged **`pair match only`** (no interpreter reference, ratios withheld).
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

| Request | Cases | Agreement | Paired timing |
| --- | --- | --- | --- |
| [v3-agree-001](../../../experiments/interp_gpu/batches/v3-agree-001/batch.json) | V3.1 `normal`, `rows129`, `special` | not run | — |
| [v3-timing-001](../../../experiments/interp_gpu/batches/v3-timing-001/batch.json) | V3.1, normal | — | not run |
| [v3-dist-001](../../../experiments/interp_gpu/batches/v3-dist-001/batch.json) | V3.7 at two ranks, `normal`, `boundary`, `special` | pair match only (no interpreter reference; [#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199)) | not timed (protocol v1, #1640; medians in #2173, ratio withheld) |
| [v3-dist-001](../../../experiments/interp_gpu/batches/v3-dist-001/batch.json) | V3.8 at four ranks, `normal`, `boundary`, `special` | pair match only (no interpreter reference; [#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199)) | not timed (protocol v1, #1640; medians in #2174, ratio withheld) |

**Judged `v3-dist-001` agreement record ([#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199#issuecomment-7853017190), 2026-12-18):**
request commit `44cd149d0aacf2b1053fabd9c46d0a9d755ae8f0`, `gpu-results` commit
`7872ac3f4076f21be3517626432493498cecf61b` (`results/v3-dist-001/`, 57 files,
`DONE` present), manifest SHA-256
`aae23b8ee5a208209e5465967ddbaa67352e3aab51b2ba17312019c2b41f203c`. All 6 cases
(`V3.7/{normal,boundary,special}` at 2 ranks and `V3.8/{normal,boundary,special}`
at 4 ranks, 5 fresh repeats each on 4× NVIDIA H800 PCIe `sm_90`) matched GPU
original against candidate (`pair match only`, byte-identical across repeats,
unmodified `v3_judge.py --dist` and `gpurun check-platform` exit `0`). No
interpreter reference exists for V3.7 or V3.8, so no case is `agree` and ratios
remain withheld pending an approved interpreter reference and `#258` owner
sign-off; protocol-2 timing medians come from [#2173](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2173)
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
iteration, original / candidate, ratios **withheld** pending an approved
interpreter reference and `#258` owner sign-off):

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
