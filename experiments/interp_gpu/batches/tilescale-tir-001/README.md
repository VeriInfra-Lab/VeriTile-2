# TileScale DDP allreduce frontend export

Part of [#2276](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2276). Announce
this and [tilelang-tir-001](../tilelang-tir-001/README.md) together after merge. Each runs in
its own [protocol §5 environment](../../../../documents/GpuExchangeProtocol.md)
on one SM90. The rank count is a specialization parameter. No distributed
execution, benchmarks or device kernel launches are requested.

TileScale 71e7145 exports all three #221 originals. Use 8192 BF16 elements, 1024 per block and 128 threads. The two sharded forms specialize to two ranks. Check the multimem mode and ADD selector separately, and the TMA path’s shared-memory sync and full store wait.

[The entry and judge](../../../../scripts/tilelang/check_dl74.py) use the
frontend PrimFunc from `get_tir` **before LowerTileOp**. The committed
[expectations](expected.json) record external buffers, shape and dtype,
launch axes, tile operand names and scopes, operation order, scalar store
destinations, guard and exp2 counts, rank use and selected intrinsic flags.
The offline judge checks the pinned Python blobs against the Lean quotations
and derives the expected event sequence independently from those sources.
It does not check scalar formulas, address expressions, loop nesting, the
meaning of guards, post-pass TIR, generated CUDA or numerical results.

Each result is a sorted compact JSON observation with phase, source digest,
parameters and pin, zero-padded to 16384 bytes in a uint8 tensor. The GPU
side returns observations only. At the announced commit on the dev side run

```sh
PYTHONPATH=scripts python3 -B -m gpurun check-platform experiments/interp_gpu/batches/tilescale-tir-001 results/tilescale-tir-001 && \
python3 -B scripts/tilelang/check_dl74.py tilescale results/tilescale-tir-001 "$REQUEST_COMMIT"
```

An incomplete bundle or changed observation fails. CPU controls use synthetic
protocol tensors. They do not count as a returned GPU result for DL-74.
