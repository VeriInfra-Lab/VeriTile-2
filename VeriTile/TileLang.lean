/-
VeriTile.TileLang

Root module of the lake target `VeriTileTileLang`: the deep-embedded
`tilelang { }` front end. Its modules live under `VeriTile/TileLang/` and are
imported here.

This target contains no `sorry` and imports nothing from `VeriTile/Staging/`.
-/

import VeriTile.TileLang.DSL.Syntax
import VeriTile.TileLang.DSL.NoncoherentCheck
import VeriTile.TileLang.DSL.Lower
import VeriTile.TileLang.DSL.Params
import VeriTile.TileLang.DSL.Alloc
import VeriTile.TileLang.DSL.Expr
import VeriTile.TileLang.DSL.RegionName
import VeriTile.TileLang.DSL.Loops
import VeriTile.TileLang.DSL.TileOps
import VeriTile.TileLang.DSL.Sync
import VeriTile.TileLang.DSL.Macro
import VeriTile.TileLang.DSL.Elab
import VeriTile.TileLang.Erase
import VeriTile.TileLang.MultiVersionPipeline
import VeriTile.TileLang.UseSwizzle
import VeriTile.TileLang.Ops.Contract
import VeriTile.TileLang.Ops.Cells
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Gemm
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Ops.GemmSupportSm90
import VeriTile.TileLang.Ops.Write
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Ops.CopyPartition
import VeriTile.TileLang.Ops.FillPartition
import VeriTile.TileLang.Ops.Atomic
import VeriTile.TileLang.Ops.Reducer
import VeriTile.TileLang.Parallel
import VeriTile.TileLang.ParallelGrouped
import VeriTile.TileLang.Exec.Bridge
import VeriTile.TileLang.Persistent
import VeriTile.TileLang.EraseGemm
