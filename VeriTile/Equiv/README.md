# VeriTile/Equiv

Sources of the lake target `VeriTileEquiv`: the kernel-consistency judgments, concurrent and non-concurrent.
`VeriTile/Equiv.lean` is its root module.

No `sorry`, no import from `VeriTile/Staging/`, no new axiom; see
[the staging rules and gates](../Staging/README.md).

The signed optimization contracts live in [Fusion.lean](Fusion.lean) for
fusion and tiling, [Chunked.lean](Chunked.lean) for single-producer chunk
overlap, and [Reorder.lean](Reorder.lean) for reduction reordering.
Pipelining and warp specialization (#243, signed 2026-12-21 on the hand-written ring model) live in
[Pipeline.lean](Pipeline.lean).

The signed V2.1 cross-frontend interface lives in
[CrossFrontendSpec.lean](CrossFrontendSpec.lean), its segment/distributed
extensions in [CrossFrontendSegments.lean](CrossFrontendSegments.lean), and the
Triton/TileLang adapters and reduction-order separation theorems in
[CrossFrontend.lean](CrossFrontend.lean).
