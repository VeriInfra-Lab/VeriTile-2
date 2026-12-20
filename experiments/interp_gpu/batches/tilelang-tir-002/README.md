# Linear backward frontend TIR export

This [#2276](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2276) request
adds [#205](https://github.com/VeriInfra-Lab/VeriTile-2/issues/205) to the
DL-74 checks. It has a fresh batch ID. The two earlier requests are unchanged.
Use the [protocol §5](../../../../documents/GpuExchangeProtocol.md) TileLang
environment at `35850c0` on one SM90. No device kernel launch is requested.

The [entry](../../../../scripts/tilelang/check_dl74.py) calls `get_tir` on
the three positive Linear backward factories before LowerTileOp. With
`M=128, N=384, K=128` and tile widths `64,128,32`, dX multiplies dY by W and
dW multiplies the transpose of dY by X. dB reduces along axis 0 across two
M tiles. The pinned macro copies shared memory into a fragment before
`reduce_sum` with `clear=False`. The separate wrong-transpose dX control
fails the K-dimension check at these widths, so it has no positive export.

The [expected observations](expected.json) record tensor shapes and dtypes,
launch extents, ordered tile operations, operand names and scopes, transpose
bits, GEMM tile sizes, reduction kind, axis and clear flag. The judge checks
the Python source digest, the quotation comparison and the projected events.
Synthetic results with either GEMM transpose changed or the bias accumulator
reset are rejected even with recomputed tensor digests. This is a structural
check. It does not establish loop trip counts, address arithmetic, post-pass
TIR, generated code or numerical correctness.

At the announced request commit on the dev host, run

```sh
PYTHONPATH=scripts python3 -B -m gpurun check-platform experiments/interp_gpu/batches/tilelang-tir-002 results/tilelang-tir-002 && \
python3 -B scripts/tilelang/check_dl74.py tilelang-bwd results/tilelang-tir-002 "$REQUEST_COMMIT"
```

Only a returned protocol bundle can supply GPU-host evidence for DL-74.
