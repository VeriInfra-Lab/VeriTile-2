# TileScale GEMM and reduce-scatter

[K-S.4](https://github.com/VeriInfra-Lab/VeriTile-2/issues/293) covers the three
device factories in [K-S.1 T4–T6](../SOURCES.md). T7 is a host test.
The pin is [tile-ai/tilescale at 71e71457](https://github.com/tile-ai/tilescale/tree/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter)
(MIT, copyright Tile-AI, [notice](../../../../THIRD_PARTY_NOTICES.md)).
The [quotations](Kernels.lean) retain both epilogues, the swizzles, tail
predicates, loop bounds, dtypes, and synchronization arguments. The host
`compile_once` decorator and static Python parameter annotations are outside
the quotation. The two plain coordinate helpers are represented as macros. Tuple returns use a fresh local `coords` to avoid parsing `return` as a call.
The call grammar rejects the qualified names `T.atom_add` and
`driver.get_num_sms`, so the quotations use `atom_add` and `get_num_sms`
for these exact calls. The first retains the release RMW (checked separately
against Scale.Mem), the second denotes the host SM count.
[The checker](check_sources.py) compares factory syntax after these changes.
It checks neither generated CUDA nor the runtime actions of the Python host.

## Overlapped path

[T4 L14–74](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py#L14-L74)
writes local partial products to C and then counts the tiles touching
each row segment. The last increment triggers a GPU-scope release store
to the local segment flag. The counter RMW itself is GPU release only.
There is no acquire by the last CTA here from which to infer that its flag
publishes earlier CTAs' stores. The stream wait at T4 L79 precedes the
GEMM submission at L82. It does not join that submission.

[T6 L201–245](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/reduce_scatter_utils.py#L201-L245)
uses a CUDA stream equality wait on a local flag before a peer copy
when overlap is enabled. The reduction stream waits for the calling
stream at L330. The collective barrier at L329 is commented out.
A local stream join alone gives no ordering proof for inbound writes
issued on the other ranks. The ring kernel at L172–198 starts with
the next rank's slice, visits the remaining slices cyclically, and
accumulates into a local fragment. It has no inter-rank wait.
The host requires a full NVLink mesh (L379) and raises on the multi-node
path (L342–343).

## Specialized path

[T5 L17–162](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/example_gemm_rs_specialized.py#L17-L162)
splits a tile into two row halves and accumulates directly into a peer
output. Each half uses either a TMA atomic add with a completion wait or
a strided loop of paired BF16 adds. The barriers around shared-buffer reuse
are CTA-local. Neither atomic spelling supplies a signed system-scope order
for arbitrary peer consumers. The host restricts the launch to eight local
ranks on one node and checks tile divisibility (L177–186). It zeroes the
output, synchronizes and barriers before the checked launch, then synchronizes
and barriers again before checking (L218–237).

These are limits of a source-level ordering argument. No failing device
execution, end-to-end proof, or source repair is claimed. The original
algorithms are preserved. A repair would require a decision on which
host stream and peer-completion guarantees to model.

## Replay

Run `python3 -B bench/tilelang/overlap/gemm_reducescatter/check_sources.py --self-test`
from the repository root. To check the original Git blobs and regenerate
the normalized fingerprints in memory, append
`--sources "$TILESCALE_SRC/examples/distributed/gemm_reducescatter"`.
Run `lake env lean bench/tilelang/overlap/gemm_reducescatter/Kernels.lean`
for the TileScale syntax check.
