import VeriTile.Equiv.SegmentCongruence
import VeriTile.Equiv.AtomicEvents
import VeriTile.Equiv.Grid
import VeriTile.Equiv.RulesSound
import VeriTile.Equiv.CrossFrontendSpec
import VeriTile.Equiv.CrossFrontendSegments

/-
VeriTile.Equiv

Root module of the lake target `VeriTileEquiv`: the kernel-consistency
judgments, concurrent and non-concurrent. Its modules live under
`VeriTile/Equiv/` and are imported here.

This target contains no `sorry` and imports nothing from `VeriTile/Staging/`.

`VeriTile.Equiv.Reorder` and `VeriTile.Equiv.CrossFrontend` belong to the
target through its module glob but are not imported here: they need the Triton
DSL, whose `axis` keyword would break identifiers named `axis` in clients of
this root (`tests/lean/equiv/JudgmentClients.lean`).
-/
