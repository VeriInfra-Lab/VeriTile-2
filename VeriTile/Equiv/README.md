# VeriTile/Equiv

Sources of the lake target `VeriTileEquiv`: the kernel-consistency judgments, concurrent and non-concurrent.
`VeriTile/Equiv.lean` is its root module.

No `sorry`, no import from `VeriTile/Staging/`, no new axiom; see
[the staging rules and gates](../Staging/README.md).

The signed optimization contracts live in [Fusion.lean](Fusion.lean) for
fusion and tiling, [Chunked.lean](Chunked.lean) for single-producer chunk
overlap, and [Reorder.lean](Reorder.lean) for reduction reordering.
[Pipeline](../Staging/Equiv/EquivLibSpec.lean) remains in staging for #243.
