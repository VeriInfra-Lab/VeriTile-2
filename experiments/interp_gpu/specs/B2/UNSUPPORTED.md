# Family B2 unsupported tasks

The primary launch is selected from the Python and Lean sources pinned by
the B2 rows of [ASSIGNMENT.tsv](../ASSIGNMENT.tsv).

| Task | Reason |
| --- | --- |
| `chunk_cumsum_kernel` | The primary `chunk_global_cumsum_scalar_kernel_repaired` computes `tl.cumsum(b_s, axis=0)`, which reflects to `QOp.scan`. The binary64 algebra in `VeriTile/Interp/Carrier/Float.lean` inherits the failing `CAlgebra.scan` default (`none`), so `veritile-run` reports "kernel execution failed"; source-rounded admission also rejects the kernel. [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunk_cumsum_kernel/chunk_cumsum_kernel.py). |
| `chunked_cumsum_fwd` | The primary `_chunk_cumsum_fwd_kernel` computes `tl.cumsum(dA, axis=1)` for `dA_cumsum`; it reflects to `QOp.scan`, which the binary64 algebra leaves unimplemented (`CAlgebra.scan` returns `none`), so execution fails. [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/chunked_cumsum_fwd/chunked_cumsum_fwd.py). |
| `reversed_cumsum_scalar` | The primary `chunk_global_reversed_cumsum_scalar_kernel` computes `b_s - tl.cumsum(b_s, axis=0) + b_z[None]`; `QOp.scan` is unimplemented in the binary64 algebra, so execution fails, and source-rounded admission rejects the kernel. Its `Kernels.lean` is still vendored because `reversed_cumsum` imports its `Config`. [Pinned source](https://github.com/VeriInfra-Lab/VeriTileBench/blob/39f6669cd2d714c31940256a326b8b0373f5bb7f/bench/tritonbench_g/reversed_cumsum_scalar/reversed_cumsum_scalar.py). |
