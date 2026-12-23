import bench.tilelang.p2p.References.P2PGetBlock

/-! #2683 Step 2B. TileScale P2P source reference entry point.
Imports the verbatim projection of `_kernel_get_block` from
`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`
`testing/python/distributed/primitives/comm/test_put_get.py:35-49`.
The verbatim `tilescale { ... }` quotation stops at `T.fence_sys()` (outside frozen
`syntacticCall`); `P2PGetBlock` records the exact parser refusal, checks the control without
`T.fence_sys()`, and reconstructs the verbatim AST `program` for E-TS5 and §5.5 lowering checks. -/
