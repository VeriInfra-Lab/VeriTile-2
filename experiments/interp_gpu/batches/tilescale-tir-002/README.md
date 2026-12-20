# Retry the TileScale allreduce TIR export

Supersedes [tilescale-tir-001](../tilescale-tir-001/README.md) for
[#2276](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2276).
The [first result](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2377#issuecomment-7880708683)
contains only the two-shot tensor. The exporter failed on the region
operands of the one-shot copy and the two-shot shared/TMA path before
writing either tensor. Rejudging that bundle cannot recover them.

This request uses the same three factories, inputs, SM90 environment,
TileScale pin and byte-identical expectations. The [checker](../../../../scripts/tilelang/check_dl74.py)
reads [the pinned region wrapper](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/utils.py#L12-L27)
as an operand of its enclosing operation. It compares the ordered
frontend observations before LowerTileOp. No distributed execution,
device kernel launch, address proof or numerical comparison is requested.

Run on the dev host at the announced commit, with the returned bundle.

```sh
PYTHONPATH=scripts python3 -B -m gpurun check-platform experiments/interp_gpu/batches/tilescale-tir-002 results/tilescale-tir-002 && \
python3 -B scripts/tilelang/check_dl74.py tilescale-retry results/tilescale-tir-002 "$REQUEST_COMMIT"
```
