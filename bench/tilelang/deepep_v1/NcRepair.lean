import bench.tilelang.deepep_v1.Kernels
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Third repair of K25/K26: coherent loads of the peer-written source index (owner list 72 item 2.2)

The original receivers of K25 (`dispatch_main`) and K26 (`cached_dispatch_main`) at TileScale
`9ba8a605` read `channel_src_idx_buffers`, which the peer's sender writes during the kernel
(`DD:374`, `DD:643`, `dst_pe=responsible_rank`), with `T.ld(..., nc=True)`:

- `dispatch.py:485-489` (K25);
- `dispatch.py:726-730` (K26).

The repaired version drops `nc=True` at both calls (default `scope="gpu"`, `sem="weak"`).
The original version is unchanged, and #1606 1A is unchanged: the front end refuses the
original, peer-written `nc=True` reads
(the DeepEP kernels are not yet quoted through it, #2582).

Result. The original and the repaired call lower to the same S2 event,
`.access .load p .plain` (`dd485_726_src_idx_ld_nc_lower`, `dd485_726_src_idx_ld_coherent_lower`).
The two-rank S4 launch of `DispatchContract.lean` has no event for these reads: it does not
carry `channel_src_idx_buffers` or `recv_src_idx`. So the third repair changes no event of
`twoRankDispatchLaunch repairedVariant`, and `twoRankDispatch_correct` applies to the
third-repaired source unchanged. Carrying the source index is part of the parametric K25/K26
work (owner list 72 item 2.3).

The equality of the two lowerings is also the model limitation: the S2/S4 model gives
`nc=True` the coherent plain-load reading (W1), so only the E-TS5 admission refusal separates
the original from the third repair. -/
namespace VeriTile.Bench.TileScaleDeepEPV1.NcRepair

open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.TileLang.Scale

/-- Original `DD:485-489` (K25) and `DD:726-730` (K26): `T.ld(channel_src_idx_buffers[...],
nc=True)` lowers to a W1 plain load. -/
theorem dd485_726_src_idx_ld_nc_lower (args : Args) (p : Addr) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.true) "gpu" "weak" { args with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  rfl

/-- Repaired `DD:485-489` and `DD:726-730`: the coherent `T.ld(channel_src_idx_buffers[...])`
lowers to the same plain load. -/
theorem dd485_726_src_idx_ld_coherent_lower (args : Args) (p : Addr) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "weak" { args with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  rfl

#axiomsClean dd485_726_src_idx_ld_nc_lower
#axiomsClean dd485_726_src_idx_ld_coherent_lower

/-- info: Trust assumptions used by dd485_726_src_idx_ld_nc_lower:
  none -/
#guard_msgs in #print_trust_assumptions dd485_726_src_idx_ld_nc_lower

/-- info: Trust assumptions used by dd485_726_src_idx_ld_coherent_lower:
  none -/
#guard_msgs in #print_trust_assumptions dd485_726_src_idx_ld_coherent_lower

end VeriTile.Bench.TileScaleDeepEPV1.NcRepair
