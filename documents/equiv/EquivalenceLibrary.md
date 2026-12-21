# Equivalence library: lemmas and negative examples

The optimization-equivalence library (epic V1) relates two launches by the judgments
`GridEquiv` (block grids) and `DistEquiv` (distributed launches), both signed in V0.1
(#236). Each row below names a library lemma, the optimization it covers, the
definitions it is stated with, its premises, and the negative examples that show a
premise cannot be dropped or that the conclusion fails without it.

The regression target [`tests/lean/equiv/Regression.lean`](../../tests/lean/equiv/Regression.lean)
checks every name in the Lemma and Negative examples columns with `#axiomsClean`
(at most `propext`, `Classical.choice` and `Quot.sound`), except the definition
`BlocksIndependent`, which it checks with `#check`. It also
restates every negative example verbatim and proves the restatement by the named theorem,
so a negative weakened to `True` or stripped of a conjunct fails the build. Build it with
`lake build tests.lean.equiv.Regression`. `python3 scripts/check_equiv_library_table.py`
fails when the names in this table and in that module differ, or when a negative example
has no restatement.

The frozen tables guard the statement text of signed lemmas only. The negative examples
are not signed as roots of their own (#240 F-S2 (a), #241, #244 V18-S2 (a)), so each is
guarded only by its restatement in the regression target.

"Signed" means the statement has a row in `documents/dist/FrozenStatements.tsv`;
"unsigned" means the owner has not signed it yet. The signed `fusion` and `tiling`
are in `VeriTile.Equiv.Fusion`, and `Chunked.overlap` is in
`VeriTile.Equiv.Chunked`. The move from staging (#1547) preserves all
declaration names, including the regression target's negative examples.

**Floating-point reading** (owner, #242 option (a), owner list 34, 2026-12-15). In V0
floating-point arithmetic is exact: `ComputeDType.eraseDType` maps `.fp32` to `.real`,
typed `.fp32` adds are `WithBot.realAdd`, and `execR` rounds only at `castFloat` and at
narrowing stores. This is the intended reading of `KernelIO₁.Equiv` and of the judgments
built on it. Claim boundary (the sentence of #1677): "Equivalence and refinement in the
V0 judgment are proved for a semantics in which floating-point arithmetic is exact over ℝ
and an arbitrary rounding function is applied only at explicit casts and at stores. We do
not claim that two kernels related by these judgments produce the same fp32, fp16 or
bf16 outputs on a GPU, nor any bound on their difference."

| Ticket | Lemma | Optimization | Dependencies | Assumptions | Negative examples |
| --- | --- | --- | --- | --- | --- |
| V1.2 (#238) | `VeriTile.Equiv.GridEquiv.refl`, `VeriTile.Equiv.GridEquiv.symm`, `VeriTile.Equiv.GridEquiv.trans`, `VeriTile.Equiv.DistEquiv.refl`, `VeriTile.Equiv.DistEquiv.symm`, `VeriTile.Equiv.DistEquiv.trans` | Composition of rewrites (judgment laws) | `GridEquiv`, `DistEquiv` (signed V0.1) | None | `VeriTile.Equiv.distinct_store_not_grid_equiv`, `VeriTile.Equiv.distinct_store_not_dist_equiv`: kernels differing in one output element are related by neither form |
| V1.2 (#238) | `VeriTile.Equiv.GridEquiv.segment_congr`, `VeriTile.Equiv.DistEquiv.segment_congr` | Local rewrite of a statement segment | `splice`, `BlockEntry`; `replaceSegments`, `SegmentAgrees` | Grid: old and new segments agree, including failure, at every reachable block entry after the common prefix. Dist: `agree` at every ready program counter of every reachable configuration. Rounding model, suffix, order and observation are arbitrary | `VeriTile.Tests.SegmentCongruence.missing_grid_store`, `VeriTile.Tests.SegmentCongruence.missing_dist_store` (agreement fails off the reachable input); `VeriTile.Tests.SegmentCongruence.grid_success_only`, `VeriTile.Tests.SegmentCongruence.dist_success_only` (a success-only check passes both) |
| V1.2 (#238) | `VeriTile.Equiv.grid_single_io`, `VeriTile.Equiv.dist_single_io` | One program, one block: reduction to upstream `≡[R]` | `AtSingleIO`, `GridSingle`, `DistSingle`, `KernelIO₁.Equiv` (signed V0.1) | None; the output window observes only `.real` cells | `VeriTile.Tests.JudgmentBlindNat.grid_real_not`, `VeriTile.Tests.JudgmentBlindNat.dist_real_not`: programs storing different reals are related by neither single-program judgment (#835; the same module shows that natural-number stores are not distinguished) |
| V1.2 (#238) | `VeriTile.Equiv.BlocksIndependent` (definition) | Block non-interference with read footprints | `GridAccessFrame` | Writes of each block avoid the reads and writes of every other block | `VeriTile.Tests.ReadWriteAlias.cannot_drop_read`, `VeriTile.Tests.ReadWriteAlias.write_only_check_misses_conflict` (a discarded read still conflicts); `VeriTile.Tests.JudgmentClients.roundedGuardNotIndependent` (a rounded guard rejects the frame) |
| V1.3 (#239) | `VeriTile.Equiv.GridEquiv.of_tiles` | Regridding: different grids writing the same output tiles | `GridAccessFrame`, `GridAccessFrame.Independent`, `AllOrdersSucceed` | `indepA`, `indepB` (independent frames); `totalA`, `totalB` (every legal order succeeds); `observes` (observation reads only `out`); `tile` (each observed cell is written on both sides with equal values). Rounding model arbitrary | `VeriTile.Tests.GridTiles.overlap_not_equiv`: overlapping non-idempotent writes satisfy every premise but independence and the conclusion fails |
| V1.4 (#240) | `VeriTile.Equiv.Optimization.fusion` (signed) | Fusion of two launches per block; read backwards, splitting | `visit`, `LocalEffect`, `BlockIndependent`, `AllOrders`, `TwoPassOutput`, `GridOutput` | `producer`, `consumer` (semantic footprints as `LocalEffect`; no physical access cover); `apart` (block independence of the joint footprints); `combine` (each fused visit is the producer visit then the consumer visit on the whole memory). Rounding model arbitrary. The fused launch still stores the intermediate | `VeriTile.Equiv.Optimization.AliasFusion.aliasBreaksFusion`, `VeriTile.Equiv.Optimization.AliasFusion.aliasNotIndependent` (fusion across an aliasing store: every premise but `apart` holds and the conclusion fails); `VeriTile.Equiv.Optimization.ReadWriteAlias.aliasChangesOutput` (two blocks overwriting one intermediate: two passes give 9, per-block fusion 8); `VeriTile.Equiv.Optimization.ReadWriteAlias.write_only_check_misses_conflict`, `VeriTile.Equiv.Optimization.ReadWriteAlias.cannot_drop_read` (stated over a physical `AccessCover`, which `fusion` does not assume: a write-only check misses a discarded read, and with the read counted no cover is block independent) |
| V1.5 (#241) | `VeriTile.Equiv.Optimization.tiling` (signed), `VeriTile.Equiv.Optimization.Tiling.allOrders`, `VeriTile.Equiv.Optimization.Tiling.output` | Tiling and launch parameters (block size, stages, warps) | `Config`, `Tiling`, `visit`, `LocalEffect`, `BlockIndependent`, `AllOrders` | `tiles : Tiling` with `effect`, `independent` and `covers` (every output index is written by some block whose result equals the reference; which block owns a cell is not fixed). Rounding model arbitrary; stages and warps are carried, not used | `VeriTile.Equiv.Optimization.FiveCellTiling.floor_not_tiling`, `VeriTile.Equiv.Optimization.FiveCellTiling.floor_not_equiv` (a floor-divided grid is correct only when the block size divides the length) |
| V1.6 (#242) | `VeriTile.Equiv.Optimization.Reduction.reorder` (signed), `VeriTile.Equiv.Optimization.Reduction.reassociate`, `VeriTile.Equiv.Optimization.Reduction.chunked_equiv`, `VeriTile.Equiv.Optimization.Reduction.pairwise_equiv` | Reduction reordering: split-K, Stream-K, tree against sequential | `Moves`, `Exposes`, `ReductionPlan`, `Spec.Equiv` | `reorder`: `_outputNonempty`, `signature`, `exposes`, `moves`. The other three replace `moves` by `law` (the association law, derived in the caller's table) and a leaf condition: `reassociate` takes equal leaves directly; `chunked_equiv` (`loop`, `split`) and `pairwise_equiv` (`loop`, `tree`) take equations fixing the two tree shapes, from which equal leaves follow. Numerical rules: exactly the caller's upstream table | `VeriTile.Equiv.Optimization.Reduction.emptyMoves` and the restated empty-table exchange; `VeriTile.Equiv.Optimization.Reduction.SixLanes.splitK_needs_rules`, `VeriTile.Equiv.Optimization.Reduction.SixLanes.streamK_needs_rules`, `VeriTile.Equiv.Optimization.Reduction.SixLanes.tree_needs_rules` (refuted with the empty table); `VeriTile.Equiv.Optimization.Reduction.SixLanes.round_splitK_differs` (refuted when partial sums round) |
| V1.7 (#243) | `VeriTile.Equiv.Optimization.pipeline` (signed, owner list 63 item 3, 2026-12-21; on the hand-written ring model, TileLang lowering not proved) | Software pipelining and warp specialization over a ring | `RingQueue`, `sequentialLoop`, `ringOutputs`, `Realizes`, `SoundLaunch`, `Safe`, `Completes`, `DistEquiv` | `sound`, `code`, `accessible`, `init`, `reuse`, `bits` (epoch parity) | `VeriTile.Dist.Protocol.RingQueue.ParityRace.stageModulus_races`: stage modulus in place of epoch parity races in an actual run; `VeriTile.Equiv.Optimization.stageModulus_not_equiv`: for every positive `num_stages ≠ 2`, the `% num_stages` parity variant violates `UsesEpochBit` and fails `DistEquiv` |
| V1.8 (#244) | `VeriTile.Equiv.Optimization.Chunked.overlap` (signed) | Compute–communication overlap: eager against delayed receiver | `Chunk`, `Cut`, `Layout`, `Layout.launch`, `Layout.Valid`, `eager`, `delayed`, `Safe`, `Completes`, `DistEquiv` | `h : q.Valid env s` with nine fields, among them `canonicalWrites` and `different` (publisher and receiver are distinct CTAs, on the same rank or on different ranks). `Completes` is existential | `VeriTile.Equiv.Optimization.Chunked.OverlapRegression.first_wait_unsafe`: removing the first wait keeps `Layout.Valid` and races |
