# Tutorial 05 — intra-node reduce-scatter

The pinned tutorial scatters contiguous BF16 shards to symmetric buffers, exchanges flags with every rank on the node, then reduces each local tile. The original script sets a global `dtype` in its main block. An imported call to `reduce_scatter_intra_node` raises `NameError` at allocation. The [fixed copy](05-intra-node-reduce-scatter-fixed.py) takes the output dtype from its input. The host test executes the actual function with recorded calls and checks shape, dtype, buffer identity, rank, stream and launch order. The change is confined to line 211. [Pinned tutorial](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/tutorials/05-intra-node-reduce-scatter.py) · [Pinned shared helper](https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L145-L168)

## Synchronization inventory

The default script runs on one node and requires native peer atomics. **Inference:** the call at T05:216–217 omits `num_warps`, so K11 uses the default four 32-lane warps. Each participant needs an initialized, symmetric, distinct flag word for each peer. Rank and local rank coincide. The modeled launch requires positive world size at most 128 so every peer has a participating lane. The script sets M=8192 and N=16384, with M divisible by the rank count. Input and scatter shards must be contiguous and the descriptor layout and allocation valid for the hardware. [Primitive sources](../../../../documents/dist/PrimitiveSources.md) · [Event control flow](../../../../documents/dist/EventControlFlow.md)

| Source lines | Participants, ordering and scope | Verdict |
| --- | --- | --- |
| T05:232, 236–267 | Each rank checks native P2P atomics, initializes the distributed group, synchronizes its device and enforces single-node operation. The script allocates symmetric buffers, zeroes the local i32 flags, obtains a Torch collective reference and enqueues an NVSHMEM all-PE barrier on the current stream. All ranks must participate. | All participating PEs must reach the initialization barrier. |
| T05:171–200, 207–219 | On the supplied current stream each source rank copies one contiguous shard to each destination, including itself, in rotated order. Distinct senders target distinct rows in each destination. The same stream orders local copy completion before its one-CTA K11 launch, and K11 completion before K10. **Inference:** the K11 launch at 216–217 has no intervening stream context. A12 `t05_current_stream_order` models the two same-rank boundaries with private stream words; the general B3(b) reading is `same_rank_current_stream_order`. Cross-rank visibility requires the actual K11 release/acquire pair. | Ordered under A12 with matching K11 flags. |
| CO:145–168 | Lane t below the peer count repeatedly attempts a system-scope release CAS from 0 to 1 on remote flag[t][local rank]. It then attempts a system-scope acquire CAS from 1 to 0 on local flag[local rank][t]. A3 models each successful empty spin as an indivisible wait/set. A8 requires native peer atomics. Every lane, including inactive CAS lanes, reaches the closing CTA barrier under D8. The phase counter is CTA-local. There is no separate device fence. | Ordered for participating peers with A3, A8 and D8. |
| T05:64–117, 120–168 | K10 reads scatter tiles through a descriptor, adds them in rotated order and writes the local output descriptor. Its default launch uses the full tile grid with 256×64 tiles and four warps. The optional SMS-limited grid uses 256×128 tiles and eight warps, with program IDs striding the remaining tiles. K10 issues no cross-CTA barrier. The existing whole-launch pilot covers the default grid. | Independent output tiles under the stated allocation and grid conditions. |
| T05:269–287 | After the custom collective, all PEs reach another stream barrier, then each device synchronizes before the comparison at absolute and relative tolerance 0.06. Another device synchronization precedes freeing and finalizing the symmetric allocations and destroying the process group. The comparison observes sample output. | Comparison and teardown are ordered on the participating devices. |

Under the stated single-node, same-stream and native-atomic preconditions, the inspection found no missing synchronization edge. The imported allocation bug is independently reproducible and repaired in the adjacent variant. The BF16 result below starts after the scatter words have been placed.

## Complete source and public clients

[The source fixture](SourceCases.lean.in) retains both complete pasted Python bodies and their original ABIs. The checker compares ASTs and binding classes for original K10, repaired K10 and K11. At those ABIs the current frontend rejects K10's dynamic block-pointer shape and the pasted compound `with dl.simt_exec_region()` in K11. It must produce precisely those two diagnostics. These source probes run in isolation.

[The compiled definitions](Kernels.lean) specialize launch values explicitly. K10 substitutes the actual M per rank, N and initial rank, precomputing the original total extent and first peer. The checked body retains both loops, both descriptor reads and the output store. K11 binds the launch ranks with signed subtraction and spells the SIMT block in the frontend's brace syntax. After reversing the two K10 substitutions, or stripping K11's three host bindings, the checker compares each entire compiled body with the pinned AST. These results apply when the specialized arguments match the launch.

[The public client](Client.lean) checks every active K11 rank/lane pair for two ranks, including both CAS modes, physical flag ownership and the 128-arrival barrier. Lane 127 skips both CAS operations and joins the same phase. A reflected K10 launch reads three ranks, produces eight exact sums of six and preserves the ninth sentinel. That observation uses the binary64 carrier on exactly representable inputs. The axiom audit covers both compiled definitions and both barrier theorems.

## BF16 obligation for #158

The signed pilot uses real-valued payloads. The reflected K10 source adds BF16 words in rank-rotated order. With inputs (256, 1, −256) the exact real sum is 1 and the three source rotations produce 1, 1 and 0. For finite inputs with every source prefix exactly representable, the decoded source-order fold equals the pilot’s ideal output on every complete pilot schedule. [Source words](Proofs/SourceWords.lean) · [Pilot result](Correct.lean)

For the default 256×64 launch, the quotation supplies the parent descriptors, the CTA ID and grid stride, both checked axes, and the seed and subsequent sender ranks. Each default-grid CTA executes one tile. Replaying the source’s control statements for each sender and evaluating its load operand gives exactly the pilot CTA’s physical reads when 256 divides the shard height. The output store footprint equals the pilot’s writes for all valid default-grid tiles. At 256×72, CTA 1 updates eight columns per row, preserves the other 64 columns, and zero-fills its 56 masked register lanes. At 257 rows and 64 columns the same load operand reaches the next sender’s word 16,448, outside the pilot CTA's reads. The full source-loop to distributed-step refinement and the ordering of such extra reads remain open on #158. The capped-grid 256×128 launch uses different parameters. [Descriptor footprints](Proofs/AlignedFootprint.lean) · [Source clients](../../../../tests/lean/dist/Tutorial05Aligned.lean) · [Open obligation](https://github.com/VeriInfra-Lab/VeriTile-2/issues/158)

For 256-aligned shard heights, the complete quoted default-grid CTA reads the initial scatter words in its rotated sender order and writes their left-associated BF16 fold to each valid physical output word. Every address outside its active stores retains its initial value. Under finite decoding and exact intermediate sums the output word decodes to S7. In the 256×72 two-rank client, rank one reads the two senders at physical offsets 574 and 19006. Changing the second sender from 1/8 to 1/4 changes output word 574 from 5/8 to 3/4. The scatter placement is a kernel-entry precondition. [Source output proof](Proofs/WordOutput.lean) · [Importing client](../../../../tests/lean/dist/Tutorial05Aligned.lean)

Hardware BF16 behavior and the tutorial’s GPU comparison remain unverified.

The [schedule and source result](Correct.lean) connects a constructed BF16 scatter snapshot to the registered model at each reachable tile-ready prefix, and to the physical S7 output of every completed schedule. It assumes finite words, exact intermediate sums and 256-aligned shard heights. For a concrete 256×64 tile on each of two ranks, [the importing client](../../../../tests/lean/dist/Tutorial05PhysicalCompletion.lean) observes both GE128 waits in the same completing schedule and checks all 32,768 source and scheduler output positions. The ordinary invocation still uses the registered spin, peer-atomic and stream-order assumptions.

## Reproduction

Run the following from the repository root with the pinned Lean toolchain.

```sh
python3 bench/dist/tutorials/T05/check_sources.py
lake build bench.dist.tutorials.T05.Client tests.lean.dist.Tutorial05Aligned
python3 scripts/check_docs.py
```
