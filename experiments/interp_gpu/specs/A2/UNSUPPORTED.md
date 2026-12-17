# Family A2 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the A2 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv).

Fixed binary64 A2/C1 launches can now use direct FP16 result rounding
([#1430](../../../../documents/InterpInterface.md#5-agreement-reporting-boundary-fp-06-and-fp16-output-codec-1430)).

| Task | Reason |
| --- | --- |
| `llama_ff_triton` | The [pinned `ff_llama`](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/llama_ff_triton/llama_ff_triton.py) computes `tl.extra.cuda.libdevice.pow(a.to(tl.float32), 2)` before the FP16 store. The ordinary FP16-weight launch (M=2, N=3, K=4, blocks 16×16×64, EPS=1e-6) reflects but fails in `runCli`. The binary64 algebra inherits the absent `CAlgebra.libdevicePowi` operation. In a diagnostic run only, supplying the square for exponent 2 matched all six independently computed FP16 outputs. The byte-weight branch would also need FP8 decoding. |
| `rmsnorm_triton` | The pinned `rmsnorm_triton` calls `tl.extra.cuda.libdevice.pow(x.to(tl.float32), 2)` during the variance loop. It reflects to `QOp.libdevicePowi`. The binary64 algebra inherits the failing `CAlgebra.libdevicePowi` default, and source-rounded admission also rejects this operation. |
| `triton_argmax` | The primary `argmax_kernel_repaired` needs the value and index from `tl.max(..., return_indices=True)`. `QOp.indexedMaxValue` and the corresponding floating argmax use `CAlgebra.indexedMax`, which the binary64 carrier leaves unimplemented. Its scalar path's first stage also uses floating indexed maximum. |
| `max_reduction_dim` | Secondary entrypoint `max_kernel` (`VeriTile.Bench.Repairs.MaxReduction.dimensionKernel`) of `max_reduction` needs both values and indices from `tl.max(inp_vals, axis=1, return_indices=True)`, which reflects to `QOp.indexedMaxValue` and `QOp.argMax` via `CAlgebra.indexedMax`; the binary64 carrier leaves `CAlgebra.indexedMax` unimplemented and source-rounded admission also rejects it. |
