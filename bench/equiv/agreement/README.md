# V3 GPU agreement

[Ticket #260](https://github.com/VeriInfra-Lab/VeriTile-2/issues/260) shares
the [pair manifest](../speedup/manifest.json) and [request plan](../speedup/README.md)
with [#258](https://github.com/VeriInfra-Lab/VeriTile-2/issues/258). The plan is
blocked before submission. **No pair has a GPU verdict or a measured speedup.**

| Pair and Lean equivalence | Planned agreement outputs | GPU status and outstanding coverage |
| --- | --- | --- |
| V3.1 [four_pass_equiv_fused](../softmax_fusion/Equiv.lean#L352) | 3 cases × 1 rank × 1 repeat | Unrun. A second normal seed exercises another row count. A genuine partial row is outside these unmasked kernels. The third-class requirement is open. |
| V3.7 [ag_gemm_overlap_equiv_seq](../ag_gemm_overlap/Equiv.lean#L91) | 3 cases × 2 ranks × 5 repeats | Unrun. Requires both launchers using the same two-rank T07 data and ready-word initialization. |
| V3.8 [gemm_rs_overlap_equiv](../gemm_rs_overlap/Equiv.lean#L1556) | 3 cases × 4 ranks × 5 repeats | Unrun. The allocation and logical-to-physical tile mapping are pending review. A ring-path probe alone does not compare the outputs. |

## Development-side checks

1. Preserve the returned commit unchanged. Verify the merged request commit,
   batch ID, `DONE`, environment, rank mapping, all input and output hashes,
   shapes, dtypes and statuses. A failed or absent side, rank or repeat stays
   incomplete. Check that each expected output element was written. Matching
   sentinel-only tensors can agree with each other without writing anything.
2. Require interpreter outputs for every case and rank. Compare candidate
   against original and each against that independent reference, as specified
   by [protocol §7](../../../documents/GpuExchangeProtocol.md#7-judging-dev-side-only).
   For a version-1 `agree` bundle use
   `PYTHONPATH=scripts python3 -m interp.compare_pair REQUEST BUNDLE --references DIRECTORY`.
   The [comparator](../../../scripts/interp/compare_pair.py#L34) rejects
   `dist` bundles. A distributed judge still needs to join the two sides by
   case, repeat and rank, follow the distinct-output hashes, and compare
   every occurrence, even when repeats share bytes. The plan requires 93
   output pairs and 279 comparison rows if all of it runs.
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
