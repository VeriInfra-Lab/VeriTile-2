# P2P non-fused read, root 55

## Claim

For a single two-rank read, every order of **completed** blocking gets yields the sender's BF16 words in the receiver's typed destination. The theorem assumes whole-cell CTA partitions, a stable sender and a same-shape, same-dtype host copy ordered after the grid. It preserves all target cells beyond the requested extent. The checked connection ends at the call operands. The current distributed cursor refuses a blocking get.

## Source and boundary

The [pinned kernel](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/p2p.py#L65-L85) at `7908e4ea9010bb2238f9f05b28c904fd4b71c60a` has Git blob `07a0501b4cee454a63695ce8502524a332276921`. [The caller](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/layers/nvidia/p2p.py#L101-L115) selects root 55 and a typed copy for the non-fused read. The [send](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/test/nvidia/test_pp.py#L82-L94) and [receive](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/test/nvidia/test_pp.py#L120-L144) wrappers signal and wait for sender readiness before this read and release the buffer afterwards. This proof begins with the published, stable source. It assumes the collective executes with uniform arguments, remote PE 1, local PE 0, valid symmetric allocation, a separate destination and no concurrent reuse. It models the same-dtype host transfer as a word-preserving copy. Sender publication, signal reset, host scheduling, repeated rounds and GPU execution are outside the proof.

- [Source check](check_sources.py) pins the exact [function](p2p.py.txt) and compares both Lean projections by AST. [Partition](Partition.lean) sends the original pointer rebinding and get through `with_pointer_views`. [Kernels](Kernels.lean) inlines that byte view at both operands in the signature-typed Body. The verbatim method form fails Body parsing, and rebinding with a cast reaches the [int8 restriction](https://github.com/VeriInfra-Lab/VeriTile-2/blob/1a5cc8c1e5548578dd135e5e877ee2b819c4dc00/VeriTile/Dist/Frontend/TritonDist/Segments.lean#L1421-L1423).
- `checkOperands` executes the compiled prefix and checks the blocking get kind, both bases and byte offsets, byte count and PE. For every PID it consumes the arguments before materializing address lists. `smoke_plan`, `paired_plans` and `blocking_events` exercise full address lists and `Shmem.Call.lower` for one or two CTAs with one word per CTA. [M1](../../../documents/dist/TritonDistSubset.md#L38) binds initiation and its own completion before return. `cursor_refuses` checks the separate [run-level restriction](https://github.com/VeriInfra-Lab/VeriTile-2/blob/1a5cc8c1e5548578dd135e5e877ee2b819c4dc00/VeriTile/Dist/Frontend/TritonDist/Segments.lean#L2414-L2417). No general S4 execution from this Body is claimed.
- `Accepted` requires positive word and CTA counts, scalar arithmetic within range, an even ceiling byte chunk, valid starts and acceptance of every interval by the pointer adapter. `projection` and `partition` establish aligned bounded ranges and unique coverage. `one_get` uses the adapter's two actual ranges. `copy_complete` folds the successful gets in any permutation, then applies the typed copy. `checked_copy` also requires successful Body operand checks. `default_read` discharges these conditions at [8192 × 6144 BF16 words and eight CTAs](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/test/nvidia/test_pp.py#L38-L47), with 6,291,456 words per CTA. `short_tail` checks a final shorter chunk.
- Changing only the grid to seven splits words. CTA 0 reports `pointer view: byte count is not divisible by the buffer unit`, CTA 1 reports `pointer view: transfer start is not cell aligned`. The [existing pointer inventory](../../../documents/dist/PointerCasts.md#L132) records the alignment gap. Split cells and the entire fused root 57 belong to [#596](https://github.com/VeriInfra-Lab/VeriTile-2/issues/596).

## Completion control

`early_copy` omits the second completed CTA. The second target cell remains zero instead of receiving `0x3f80`. [Smoke](Smoke.lean) separately places the one-word transfer checked by `smoke_plan` into S4. A rank-0 proxy reads the local stage and stores the actual load result to the target. The source, stage and target begin with three different word patterns encoded as natural cells. A wait on the issuing CTA's delivered counter models the ordering boundary. Root 55 itself has no extra wait instruction.

`Smoke.ordered_final` checks every complete schedule of this fixture. `Smoke.wait_fires` exhibits a complete run firing the wait. Skipping that wait alone allows the proxy to read **before initiation**. In `Smoke.without_wait` the transfer still completes, the stage has `0x3f80` and the target has zero. This is a timing control for the host copy. It neither reads in-flight memory nor removes the producer-readiness wait from the source.

## Replay

Run the two targeted checks from the repository root. The Lean build includes axiom audits, trust-assumption reports and both completion controls.

```sh
python3 bench/dist/p2p/check_sources.py
lake build bench.dist.p2p.Partition bench.dist.p2p.Smoke bench.dist.p2p.Kernels
```
