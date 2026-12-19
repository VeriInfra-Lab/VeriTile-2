# V3 GPU agreement

[Ticket #260](https://github.com/VeriInfra-Lab/VeriTile-2/issues/260) shares
the [pair manifest](../speedup/manifest.json) and [request plan](../speedup/README.md)
with [#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258). All three pairs
(V3.1 in [#2168](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2168), and V3.7/V3.8
in [#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199)) have judged GPU
agreement (`pair match only`, no interpreter reference) and judged paired timing
medians (V3.1 in [#2169](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2169), V3.7 in
[#2173](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2173), V3.8 in
[#2174](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2174)).
**No pair has an interpreter reference verdict or a released speedup ratio.**

| Pair and Lean equivalence | Request ID | Planned agreement outputs | GPU agreement | Interpreter reference | Paired timing |
| --- | --- | --- | --- | --- | --- |
| V3.1 [four_pass_equiv_fused](../softmax_fusion/Equiv.lean#L352) | `v3-agree-001`, `v3-timing-001` | 3 cases × 1 rank × 1 repeat | pair match only (`observed_consistent`; [#2168](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2168)) | pending (follow-up ticket; no reference) | `0.06314` / `0.03022 ms` (10/51, p25–p75 `0.06239–0.06431` / `0.02986–0.03062 ms`, ratio **withheld**; [#2169](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2169)) |
| V3.7 [ag_gemm_overlap_equiv_seq](../ag_gemm_overlap/Equiv.lean#L91) | `v3-dist-001` | 3 cases × 2 ranks × 5 repeats | pair match only ([#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199)) | pending (follow-up ticket; no reference) | not timed (protocol v1, #1640; protocol-2 medians `0.15305` / `0.12114 ms` in #2173, ratio withheld) |
| V3.8 [gemm_rs_overlap_equiv](../gemm_rs_overlap/Equiv.lean#L1556) | `v3-dist-001` | 3 cases × 4 ranks × 5 repeats | pair match only ([#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199)) | pending (follow-up ticket; no reference) | not timed (protocol v1, #1640; protocol-2 medians `0.30702` / `0.30809 ms` in #2174, ratio withheld) |

**Judged `v3-agree-001` ([#2168](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2168#issuecomment-7842181792)) and `v3-timing-001` ([#2169](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2169)) record (2026-12-18):**
both requests pin `923c13ba945be16bcc1a0c530fdefc73c4581c27` on 1× NVIDIA H800
PCIe (`sm_90`), driver `565.57.01`, CUDA `12.6`, torch `2.9.1+cu126`, Triton
`3.5.1`, Python `3.11.17` (`env.json` SHA-256 `4b6b804f…`, `gpurun check-platform`
and unmodified `v3_judge.py` exit `0`). Agreement (`gpu-results`
`9cf1c9501f8f43f3bfec1df85ae19857aae70a2f`, manifest SHA-256
`fead21aff6f69ab1cded675c14185266836310eeb62f98780c21eff8baa3f2d2`): all 3 tests
(`V3.1/normal`, `V3.1/rows129`, `V3.1/special`) are `observed_consistent` /
`pair match only` (byte-identical `yReg`, 0 sentinel cells, no interpreter
reference). Timing (`gpu-results` `a41336dc54b7ea176761d50adf0f4cc186f7ae83`,
manifest SHA-256 `b21a7151b307b59cc17606df5f88e0e81b1101a10b077725d73bef415523c4a9`):
`V3.1/normal` (10 warm-ups, 51 samples) has medians **`0.06314 ms`** original
(p25–p75 `0.06239–0.06431 ms`) and **`0.03022 ms`** candidate (p25–p75
`0.02986–0.03062 ms`), ratio **withheld** (no approved interpreter reference;
`#258` owner sign-off pending).

**Judged `v3-dist-001` record ([#2199](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2199#issuecomment-7853017190), 2026-12-18):**
request commit `44cd149d0aacf2b1053fabd9c46d0a9d755ae8f0`, `gpu-results` commit
`7872ac3f4076f21be3517626432493498cecf61b` (`results/v3-dist-001/`, 57 files,
`DONE` present), manifest SHA-256
`aae23b8ee5a208209e5465967ddbaa67352e3aab51b2ba17312019c2b41f203c`. All 6 cases
(`V3.7/normal`, `V3.7/boundary`, `V3.7/special` at 2 ranks; `V3.8/normal`,
`V3.8/boundary`, `V3.8/special` at 4 ranks; 5 fresh repeats each on 4× NVIDIA
H800 PCIe `sm_90`, `triton-dist` `7908e4ea9`, NVSHMEM `3.6.5`, Triton `3.7.1`,
torch `2.8.0+cu126`, CUDA `12.6`, driver `565.57.01`) are **`pair match only`**
(GPU original equals candidate on every rank, byte-identical across all 5
repeats; unmodified `v3_judge.py --dist` and `gpurun check-platform` exit `0`).
Because no interpreter reference exists, no case is `agree` and ratios stay
withheld pending an approved interpreter reference and `#258` owner sign-off.
Timing medians come from [#2173](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2173)
and [#2174](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2174) ([#1640](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1640)).

V3.1 uses `rows129` as its second full-row count. Partial tiles are out of
scope for this unmasked kernel. Both V3.7 sides run the repaired T07 GEMM.
The sequential side waits for all peers first. The V3.8 fixture expands
each cell of a 4×2 logical input grid to a 128×256 tile. A mismatch in the
GPU mapping goes back to #258. A separate four-GPU allocation is required.

## Development-side checks

1. Preserve the returned commit unchanged. Verify the merged request commit,
   batch ID, `DONE`, environment, rank mapping, all input and output hashes,
   shapes, dtypes and statuses. A failed or absent side, rank or repeat stays
   incomplete. Check that each expected output element was written. Matching
   sentinel-only tensors can agree with each other without writing anything.
2. First compare the two GPU sides. Record a pair match as **pair agreement,
   no interpreter reference**. A mismatch is a finding and blocks the pair's
   speedup use until explained. An independent producer is pending for all
   three pairs. V3.1 needs the exact FP16 round trip. V3.7 and V3.8 need
   per-rank shapes, including the physical replication for V3.8.

   For three-way agreement, require interpreter outputs for every case and rank.
   Compare candidate
   against original and each against that independent reference, as specified
   by [protocol §7](../../../documents/GpuExchangeProtocol.md#7-judging-dev-side-only).
   For a version-1 `agree` bundle use
   `PYTHONPATH=scripts python3 -m interp.compare_pair REQUEST BUNDLE --references DIRECTORY`.
   The [comparator](../../../scripts/interp/compare_pair.py#L34) rejects
   `dist` bundles. The [combined judge](../../../experiments/interp_gpu/batches/v3_judge.py) joins both sides by
   case, repeat and rank. It reads and hash-checks every output occurrence
   and verifies the distributed hash counts. Within each case it performs
   the numerical comparisons once per distinct triple of original,
   candidate and reference bytes. The full plan has 93 output pairs
   and at most 279 numerical comparisons with references.
3. Check write footprints and NaN/Inf positions exactly, including infinity
   sign. Apply the [numeric gate](../../../scripts/interp/compare.py) of
   absolute error at most `0.01 + 0.01 * abs(reference)`. Record the separate
   FP32 strict column at `0.00001 + 0.0001 * abs(reference)`. Retain the
   max absolute, relative and ULP errors and the first failing rank, repeat
   and cell. Report differences between repeats.
4. Classify mismatches as semantics, tolerance, environment or flaky, with
   the raw evidence and the failing comparison. Distinguish exceptional
   floating-point inputs from a counterexample in the Lean domain. The
   special cases include values outside real arithmetic and still require
   a comparison. Record any in-domain contradiction as a finding on #260.
   Hold the affected pair out of speedup claims until explained and reviewed.
   The coordinator judges the result. The owner reviews classifications.

## Reproduce the table

From the repository root, render the unrun table with
`PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/v3_judge.py`.
After the coordinator returns the three unmodified GPU bundles, use the
merged request revision to judge the pairs.

```sh
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/v3_judge.py \
  --request-commit "$MERGED_SHA" \
  --agree "$AGREEMENT" --timing "$TIMING" --dist "$DISTRIBUTED"
```

The judge prints `pair match only` for a match in this mode. Withhold every
ratio until independent references are available and the owner signs off.
Once the reference producer is approved, rerun with its tensors.

```sh
PYTHONPATH=scripts python3 -B experiments/interp_gpu/batches/v3_judge.py \
  --request-commit "$MERGED_SHA" --references "$REFERENCES" \
  --agree "$AGREEMENT" --timing "$TIMING" --dist "$DISTRIBUTED"
```

Check each reference against the expected physical output layout.
A comparison of only the two GPU sides cannot establish agreement with
the interpreter. Missing references withhold the V3.1 ratio. Protocol v1
does not supply paired timing for V3.7 or V3.8.
[#1640](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1640) tracks the extension.
