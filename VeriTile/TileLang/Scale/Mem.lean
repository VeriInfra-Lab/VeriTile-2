import VeriTile.Dist.Event.Instances

/-! Event-level readings for hand-transcribed TileScale communication calls.
The caller supplies resolved physical cells (including peer remapping). The
classification follows PrimitiveSources §5.5 and its pin-specific A7/A11
exceptions. The API guards are in
[comm.py:69–126](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/comm.py#L69-L126)
and [builtin.py:1015–1119](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/tilelang/language/builtin.py#L1015-L1119).
The source tag is a caller obligation: the DeepEP exceptions require a call in
the pinned version-1 intranode port. For a noncoherent read at the later pin,
the caller must independently ensure no peer writes that memory during the
kernel. This interface models ordering, not the cache or expression result. -/
namespace VeriTile.TileLang.Scale.Mem
open VeriTile.Dist Primitive

inductive Source where
  | tileScale71e7145
  | deepEPIntranode9ba8a605
  deriving DecidableEq

inductive Operation where
  | ld (nc : Bool)
  | st
  | atomAdd

private def parseScope (name : String) : Option Scope :=
  match name with
  | "cta" => some .cta
  | "gpu" => some .gpu
  | "sys" => some .sys
  | _ => none

private def access (source : Source) (op : Operation) (scope : Scope) (sem : String) :
    Option (Primitive.Row × CudaMode) := do
  let deepEP := source == .deepEPIntranode9ba8a605
  match op with
  | .ld nc =>
    guard (["weak", "volatile", "relaxed", "acquire"].contains sem)
    if nc then
      -- The later pin rejects ordered/scoped nc. The earlier wrapper forwards
      -- these arguments, but the documented W1 reading grants no order.
      guard (deepEP || (scope == .gpu && sem == "weak"))
      return (Rows.TileScale.ld, .plain)
    if scope == .cta then
      return (Rows.TileScale.ld, if deepEP && sem == "acquire" then .atomic .cta .acquire else .plain)
    let mode := match sem with
      | "acquire" => CudaMode.atomic scope .acquire
      | "relaxed" => .atomic scope .relaxed
      | "volatile" => if deepEP then .atomic scope .relaxed else .plain
      | _ => .plain
    return (Rows.TileScale.ld, mode)
  | .st =>
    guard (["weak", "volatile", "relaxed", "release"].contains sem)
    if scope == .cta then
      return (Rows.TileScale.st, if deepEP && sem == "release" then .atomic .cta .release else .plain)
    let mode := match sem with
      | "release" => CudaMode.atomic scope .release
      | "relaxed" => .atomic scope .relaxed
      | _ => .plain
    return (Rows.TileScale.st, mode)
  | .atomAdd =>
    guard (scope != .cta)
    let order ← match sem with
      | "acquire" => some MemOrder.acquire
      | "release" => some .release
      | "acq_rel" => some .acqRel
      | "relaxed" => some .relaxed
      | _ => none
    return (Rows.TileScale.atom_add, .atomic scope order)

/-- Select the S2 instance after validating the pinned call's scope and
semantic strings. A rejected form produces no event. `na` is a cache hint;
the physical operand and any uint32 payload/old-value obligation stay with the caller. -/
def lower (source : Source) (op : Operation) (scope sem : String) (args : Primitive.Args) :
    Option Primitive.Instance := do
  let (row, cuda) ← access source op (← parseScope scope) sem
  row.instantiate { args with cuda }

end VeriTile.TileLang.Scale.Mem
