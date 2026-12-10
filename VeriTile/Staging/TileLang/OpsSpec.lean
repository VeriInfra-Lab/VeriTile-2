import VeriTile.TileLang.Ops.Contract

/-! A5.1 (#95). Statements of the tile-operator contracts A5.2 to A5.6 prove, as stubs.

No stub remains (owner decision of 2026-12-10 on #95, P95-2 (b)): each proof ticket moved its
statements, under their final names, to its module with their real definitions or proofs, and
deleted the stubs. A5.2 (#96), A5.3 (#97) and A5.5 (#99) have moved to
`VeriTile.TileLang.Ops.Copy`, `VeriTile.TileLang.Ops.Gemm` and `VeriTile.TileLang.Ops.Reduce`.

The contracts are stated on resolved operands (regions and flags). The builder that resolves
the operands of a `TileOpCall` for the library (`Ops.Library`) belongs to the same ticket as
the contract. The worked examples of the acceptance criteria (each reduce operator on one
example) are each ticket's own and are not frozen here.

Not stubbed here:
- A5.4 (#98): its support predicate is defined by the first GPU batch.
- A5.6 (#100): `T.atomic_*` are S3 communication events (atomic updates, #696), not
  sequential segments, so they are not `Contract`s; their statements are stated over the S2
  scoped atomic pattern. They and the reducer epochs are modelled in
  `VeriTile.TileLang.Ops.Atomic` and `VeriTile.TileLang.Ops.Reducer`. -/
namespace VeriTile.TileLang.Ops
open VeriTile.Dist VeriTile.Triton

/-! A5.2 (#96): `T.copy` is proved in `VeriTile.TileLang.Ops.Copy`. -/

/-! A5.3 (#97): `T.gemm` is proved in `VeriTile.TileLang.Ops.Gemm` and
`VeriTile.TileLang.Ops.GemmSupportConservative`. -/

end VeriTile.TileLang.Ops
