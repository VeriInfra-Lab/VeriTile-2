import bench.tilelang.deepep_v1_combine.CombineContract
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Third repair of K28: coherent loads of peer-written buffers (owner list 72 item 2.2)

The original K28 (`combine_main`, TileScale `9ba8a605`) reads two buffers that the peer
fills during the kernel with `T.ld(..., nc=True)`:

- `combine.py:312-316`: `channel_x_buffers`, filled by the peer's `T.put_warp` at `DC:189`;
- `combine.py:333-337`: `channel_topk_weights_buffers`, filled by the peer's `T.st` at `DC:208`.

The repaired version drops `nc=True` at those two calls (default `scope="gpu"`,
`sem="weak"`). The original version and its lemmas (`dc312_channel_x_ld_nc_lower`,
`dc333_channel_weights_ld_nc_lower`) are unchanged, and #1606 1A is unchanged: the
front end refuses the original, peer-written `nc=True` reads
(the DeepEP kernels are not yet quoted through it, #2582).

Result. Both calls lower to the same S2 event, `.access .load p .plain`
(`nc_ld_lower_eq_coherent_ld_lower`), which is also the load at `DC:312` in the repaired S4
launch (`repaired_dc312_load_is_coherent_lower`). So the repaired launch's events are those of
the third-repaired source, and every theorem on `twoRankCombineLaunch repairedVariant` in
`Proofs.lean` applies to it unchanged. `DC:333` has no event in that launch: the S4 model does
not carry `topk_weights`.

The same equality states the limitation: the S2/S4 model gives `nc=True` the coherent
plain-load reading (W1), so no model theorem separates the original from the third repair.
Only the E-TS5 admission refusal does. -/
namespace VeriTile.Bench.TileScaleDeepEPV1Combine.NcRepair

open VeriTile.Dist VeriTile.Dist.Primitive VeriTile.TileLang.Scale
open VeriTile.Bench.TileScaleDeepEPV1Combine.Contract

/-- `nc=True` and the coherent default load lower to the same S2 instance, for any operands. -/
theorem nc_ld_lower_eq_coherent_ld_lower (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.true) "gpu" "weak" x =
      Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "weak" x :=
  rfl

/-- Repaired `DC:312-316`: the coherent `T.ld(channel_x_buffers[...])` is a plain load. -/
theorem dc312_channel_x_ld_coherent_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  rfl

/-- Repaired `DC:333-337`: the coherent `T.ld(channel_topk_weights_buffers[...])` is a plain
load. -/
theorem dc333_channel_weights_ld_coherent_lower (p : Addr) (x : Args) :
    Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "weak" { x with cells := [p] } =
      some (.lanes [[.access .load p .plain]]) :=
  rfl

/-- The `DC:312` loads of the repaired S4 launch (reduction warps `recvW1_0`, `recvW2_0`,
`recvW1_1`, step 1) are exactly the lowering of the coherent repaired call at their cell. -/
theorem repaired_dc312_load_is_coherent_lower (x : Args) :
    ((scriptRecvW1_0 repairedVariant)[1]?.map (· none)) =
        some ⟨recvW1_0, .access .load (channelSlot 0) .plain, .noValue⟩ ∧
    ((scriptRecvW2_0 repairedVariant)[1]?.map (· none)) =
        some ⟨recvW2_0, .access .load (channelSlot 0) .plain, .noValue⟩ ∧
    ((scriptRecvW1_1 repairedVariant)[1]?.map (· none)) =
        some ⟨recvW1_1, .access .load (channelSlot 1) .plain, .noValue⟩ ∧
    ∀ r, Mem.lower .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "weak"
        { x with cells := [channelSlot r] } =
      some (.lanes [[.access .load (channelSlot r) .plain]]) :=
  ⟨rfl, rfl, rfl, fun r => dc312_channel_x_ld_coherent_lower (channelSlot r) x⟩

#axiomsClean nc_ld_lower_eq_coherent_ld_lower
#axiomsClean dc312_channel_x_ld_coherent_lower
#axiomsClean dc333_channel_weights_ld_coherent_lower
#axiomsClean repaired_dc312_load_is_coherent_lower

/-- info: Trust assumptions used by nc_ld_lower_eq_coherent_ld_lower:
  none -/
#guard_msgs in #print_trust_assumptions nc_ld_lower_eq_coherent_ld_lower

/-- info: Trust assumptions used by dc312_channel_x_ld_coherent_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc312_channel_x_ld_coherent_lower

/-- info: Trust assumptions used by dc333_channel_weights_ld_coherent_lower:
  none -/
#guard_msgs in #print_trust_assumptions dc333_channel_weights_ld_coherent_lower

/-- info: Trust assumptions used by repaired_dc312_load_is_coherent_lower:
  none -/
#guard_msgs in #print_trust_assumptions repaired_dc312_load_is_coherent_lower

end VeriTile.Bench.TileScaleDeepEPV1Combine.NcRepair
