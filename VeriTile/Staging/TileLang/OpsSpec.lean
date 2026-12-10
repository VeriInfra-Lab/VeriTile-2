import VeriTile.TileLang.Ops.Contract

/-! A5.1 (#95). Statements of the tile-operator contracts A5.2 to A5.6 prove, as stubs.

UNSIGNED: every declaration of this file awaits the sign-off of the proof ticket named in its
docstring (#99; owner decision of 2026-12-10 on #95, P95-2 (b)). Each sits in its final
namespace under its final name; that ticket moves it to the module named there, with its real
definition or proof, and deletes the stub. A5.2 (#96) and A5.3 (#97) have moved to
`VeriTile.TileLang.Ops.Copy` and `VeriTile.TileLang.Ops.Gemm`.

The contracts are stated on resolved operands (regions and flags). The builder that resolves
the operands of a `TileOpCall` for the library (`Ops.Library`) belongs to the same ticket as
the contract. The worked examples of the acceptance criteria (each reduce operator on one
example) are each ticket's own and are not frozen here.

Not stubbed here:
- A5.4 (#98): its support predicate is defined by the first GPU batch.
- A5.6 (#100): `T.atomic_*` are S3 communication events (atomic updates, #696), not
  sequential segments, so they are not `Contract`s; their statements are stated over the S2
  scoped atomic pattern. The reducer epochs need the reducer allocation, deferred to #1323. -/
namespace VeriTile.TileLang.Ops
open VeriTile.Dist VeriTile.Triton

/-! A5.2 (#96): `T.copy` is proved in `VeriTile.TileLang.Ops.Copy`. -/

/-! A5.3 (#97): `T.gemm` is proved in `VeriTile.TileLang.Ops.Gemm` and
`VeriTile.TileLang.Ops.GemmSupportConservative`. -/

/-! ## A5.5 (#99): reduce, cumsum, clear and fill -/

/-- UNSIGNED. A5.5 (#99), moves to `VeriTile.TileLang.Ops.Reduce`. The admitted reductions.
`absmax` is beyond #99's list because A3.6 (#88) admits `T.reduce_absmax`. -/
inductive ReduceKind where
  | sum | max | min | abssum | absmax
  deriving DecidableEq, Repr

/-- UNSIGNED. A5.5 (#99), moves to `VeriTile.TileLang.Ops.Reduce`. The contract of
`T.reduce_<kind>(buffer, out, dim, clear)` on resolved operands, with an explicit order. -/
def reduceContract (kind : ReduceKind) (agent : Agent) (src dst : Expr.Region) (dim : Nat)
    (clear : Bool) : Contract := sorry

/-- UNSIGNED. A5.5 (#99), moves to `VeriTile.TileLang.Ops.Reduce`. The contract of
`T.cumsum(src, dst, dim, reverse)` on resolved operands. -/
def cumsumContract (agent : Agent) (src dst : Expr.Region) (dim : Nat) (reverse : Bool) :
    Contract := sorry

/-- UNSIGNED. A5.5 (#99), moves to `VeriTile.TileLang.Ops.Reduce`. The contract of
`T.fill(buffer, value)` with the value converted to the buffer's dtype. -/
def fillContract (agent : Agent) (buffer : Expr.Region) (value : MemCell) : Contract := sorry

/-- UNSIGNED. A5.5 (#99), moves to `VeriTile.TileLang.Ops.Reduce`. The contract of
`T.clear(buffer)`. -/
def clearContract (agent : Agent) (buffer : Expr.Region) : Contract := sorry

/-- UNSIGNED. A5.5 (#99). -/
theorem reduceContract_sound (kind : ReduceKind) (agent : Agent) (src dst : Expr.Region)
    (dim : Nat) (clear : Bool) : (reduceContract kind agent src dst dim clear).Sound := sorry

/-- UNSIGNED. A5.5 (#99). -/
theorem cumsumContract_sound (agent : Agent) (src dst : Expr.Region) (dim : Nat)
    (reverse : Bool) : (cumsumContract agent src dst dim reverse).Sound := sorry

/-- UNSIGNED. A5.5 (#99). -/
theorem fillContract_sound (agent : Agent) (buffer : Expr.Region) (value : MemCell) :
    (fillContract agent buffer value).Sound := sorry

/-- UNSIGNED. A5.5 (#99). -/
theorem clearContract_sound (agent : Agent) (buffer : Expr.Region) :
    (clearContract agent buffer).Sound := sorry

/-- UNSIGNED. A5.5 (#99). A reduction whose output shape is neither the input shape without
`dim` nor the input shape with `dim` set to 1 fails (pinned `tilelang/language/reduce_op.py`
L74–75), for `dim` below the rank; the builder normalises a negative `dim` (L13–16). -/
theorem reduceContract_shape_fails (kind : ReduceKind) (agent : Agent) {src dst : Expr.Region}
    {dim : Nat} (clear : Bool)
    (h₁ : dst.axes.map (·.extent) ≠ (src.axes.map (·.extent)).eraseIdx dim)
    (h₂ : dst.axes.map (·.extent) ≠ (src.axes.map (·.extent)).set dim 1) (σ : DistState) :
    (reduceContract kind agent src dst dim clear).run σ = none := sorry

/-- UNSIGNED. A5.5 (#99). After a fill, every cell of the buffer holds the value. -/
theorem fillContract_read (agent : Agent) {buffer : Expr.Region} {value : MemCell}
    {σ σ' : DistState} (h : (fillContract agent buffer value).run σ = some σ')
    {p : Addr} (hp : p ∈ buffer.cells) : σ'.cell p = value := sorry

/-- UNSIGNED. A5.5 (#99). After a clear, every cell of the buffer holds the zero of its dtype
(`BlockState.defaultCarrier`: 0, `false` for `bool`). -/
theorem clearContract_read (agent : Agent) {buffer : Expr.Region} {σ σ' : DistState}
    (h : (clearContract agent buffer).run σ = some σ') {p : Addr} (hp : p ∈ buffer.cells) :
    σ'.cell p = MemCell.of buffer.dtype (BlockState.defaultCarrier buffer.dtype) := sorry

end VeriTile.TileLang.Ops
