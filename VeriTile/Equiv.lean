import VeriTile.Equiv.SegmentCongruence
import VeriTile.Equiv.AtomicEvents
import VeriTile.Equiv.Grid
import VeriTile.Equiv.RulesSound

/-
VeriTile.Equiv

Root module of the lake target `VeriTileEquiv`: the kernel-consistency
judgments, concurrent and non-concurrent. Its modules live under
`VeriTile/Equiv/` and are imported here.

This target contains no `sorry` and imports nothing from `VeriTile/Staging/`.

`VeriTile.Equiv.Reorder` belongs to the target through its module glob but is
not imported here: it needs the Triton DSL, whose `axis` keyword would break
identifiers named `axis` in clients of this root (`tests/lean/equiv/JudgmentClients.lean`).
-/
