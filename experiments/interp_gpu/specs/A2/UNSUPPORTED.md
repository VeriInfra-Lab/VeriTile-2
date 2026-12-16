# Family A2 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the A2 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv).

Note (2026-12-14): Owner question `#1430` has since been answered as **mixed**
(see [InterpInterface.md §5](../../../../documents/InterpInterface.md#5-agreement-reporting-boundary-fp-06-and-fp16-output-codec-1430));
implementation of the FP16 rounding path is deferred to the next interpreter
batch.

| Task | Reason |
| --- | --- |
| `llama_ff_triton` | The selected Python `ff_llama` has FP16 input, weights and output in the ordinary branch. Its FP8 branch still uses FP16 activations and results, with int8 storage reinterpreted as FP8 for the weights. Since #1391 the shared file codec in `VeriTile/Interp/Run/FileProgram.lean` decodes FP16 and int8 inputs, but it copies FP16 outputs only when they are exact, so the computed FP16 results need FP16 rounding. Whether the shared codec should round FP16 outputs is open owner question #1430. The FP8 branch also needs an F8 decoder, which the codec does not have. The permitted binary64 fallback changes arithmetic, not the input/output ABI; an FP32 buffer would not exercise either source entry. |
| `rmsnorm_triton` | The pinned `rmsnorm_triton` calls `tl.extra.cuda.libdevice.pow(x.to(tl.float32), 2)` during the variance loop. It reflects to `QOp.libdevicePowi`. The binary64 algebra inherits the failing `CAlgebra.libdevicePowi` default, and source-rounded admission also rejects this operation. |
| `triton_argmax` | The primary `argmax_kernel_repaired` needs the value and index from `tl.max(..., return_indices=True)`. `QOp.indexedMaxValue` and the corresponding floating argmax use `CAlgebra.indexedMax`, which the binary64 carrier leaves unimplemented. Its scalar path's first stage also uses floating indexed maximum. |
| `max_reduction_dim` | Secondary entrypoint `max_kernel` (`VeriTile.Bench.Repairs.MaxReduction.dimensionKernel`) of `max_reduction` needs both values and indices from `tl.max(inp_vals, axis=1, return_indices=True)`, which reflects to `QOp.indexedMaxValue` and `QOp.argMax` via `CAlgebra.indexedMax`; the binary64 carrier leaves `CAlgebra.indexedMax` unimplemented and source-rounded admission also rejects it. |
