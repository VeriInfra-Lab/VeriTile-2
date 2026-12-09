# Inter-node offset All-to-All

The original entry exchanges split counts and per-node offsets, pushes token data to symmetric relay buffers, and pulls relay segments into expert-ordered output. The relay is the rank with the sender's local rank on the destination node. Each receiver then reads relay buffers on its own node. [Pinned D3 source][d3] · [MoE inventory][inventory]

## Source and launch

The [source gate](check_sources.py) checks the vendored file digest, compares the complete original device body against the live [Lean quotation](SourceCases.lean.in), and checks the shared transpose against its original body. It checks all 28 parameters and launch bindings, including parameter order, the six defaults, the non-specialized runtime stage, and the grid and copy-block expressions.

The host allocates i32 split/offset storage, i64 signals, and a u64 profiler buffer. The input, output and transfer pointers use the caller-selected token dtype. The runtime stage is the context ring index. The first public wrapper selects rank-major splits and in-kernel offsets at L579–592. The second selects expert-major splits and explicit offsets at L598–611. The pinned utility supplies the cooperative keyword when supported, with the kernel's false default otherwise. **Inference:** the proof needs valid offsets, enough relay and destination storage, initialized symmetric allocations, and data-push CTAs when there is input to send. The default grid formula alone gives no such guarantee. [Context and launch][d3-host] · [Profiler allocation][profiler] · [Launch options][launch-options]

The complete Lean quote lives in the [isolated source fixture](SourceCases.lean.in). The source gate runs it through Lean on stdin. The fork-only colon-SIMT reader (#1097) now normalizes the pasted L248 suite, so the earlier “unsupported compound statement in Triton body” refusal is obsolete. The fixture activates its already imported constexpr scope; the closed raw-source path now reaches the unsupported Python conditional positional argument `world_size if rank_in_row else num_expert_per_rank` at D3 L170 (the second scan call). The gate requires exactly `<input>:49:159: expected ')'` in the normalized quotation, with no other error. This is still a rejection of the complete entry, not a successful lowering, proof, or change to the Python body. The [built module](Kernels.lean) provides the launch signature and shared transpose reference. Smaller colon- and brace-syntax SIMT clients are checked separately. Non-cooperative grid execution has its own W4 obligation: a false flag projects to the body of `unsafe_barrier_on_this_grid` (#800), and a CTA with thread programs has no such projection. The signed M7 shuffle values remain unspecified. The shared transpose declaration is available as a source procedure. [Signed mapping][mapping] · [#800][w4]

## Synchronization inventory

D3 denotes the inter-node file, CO the imported common operations and D2 the prefix-sum helper. Inferences identify edges suggested by the source operands. The signed mapping determines the edges used for verification. [Signed mapping][mapping] · [Primitive evidence][primitives]

| Source | Edge and participants | Verdict |
| --- | --- | --- |
| [D3 L437–440, L466][d3-init] | Symmetric signal words are zeroed and each PE enqueues an all-PE NVSHMEM barrier on its current stream. | Initialization requires participating PEs, same-rank stream order and D2 visibility conditions. |
| [D3 L511–524, L528–562][d3-host] | The host optionally copies splits, offsets and payload into context buffers before the launch. The other path uses caller-provided initialization of those buffers. | The launch needs same-rank stream order or a supplied initialization boundary. The copies do not publish to other PEs on their own. |
| [D3 L137–153][d3-meta] | CTA 0 zeros the signal pad, resets both previous-stage counters to −1, enters the PE barrier at L142 and optionally transposes metadata. L153 joins the CTA lanes after the transpose. | L142 gives the elected CTAs' all-PE rendezvous under M2/D2. L153 gives CTA-local ordering under D8. Stage reuse requires a host argument. |
| [D3 L154–174][d3-meta] | CTA 0 computes per-node offsets and optionally input offsets. L163 and L164 bracket repeated use of the scan scratch and L174 follows the optional input scan. | CTA-local ordering under D8. Numeric scan results depend on the helper. |
| [D2 L61–142][d2-scan] | The scan calls at D3 L155, L166 and L253 inherit D2's four static CTA barrier sites. L75/L87 in the flat branch and L115/L136 in the aligned branch order scratch production, redistribution by warp 0 and lane reads. | CTA-local ordering under D8. W3/M7 leaves shuffle results unspecified. |
| [D3 L177–180][d3-grid] | All CTAs enter the first grid barrier before exchange. **Inference:** CTA 0's metadata is meant to reach the sending CTAs here. | A9 orders the cooperative path. The alternative executes the W4 helper. The adjacent global membar supplies no edge under W2. |
| [D3 L183–202][d3-send] | CTA 0 assigns target ranks to warps. L185 transfers splits, L194 per-node offsets. Each matching signalling-put completion adds 1 to the target's metadata signal. | M1/D4 couples each payload delivery to its own addition. Initiation can leave both deliveries pending. |
| [D3 L203–231][d3-send] | Nonzero CTAs issue unsignalled NBI puts at L215 to the destination node's same-local-rank relay. L222 is a global membar, L223 a CTA barrier and L224 an NVSHMEM fence. The leader at L226 increments the relay's counter for this source node. **Inference:** each addition is intended to announce the issuing CTA's payloads. | **Missing completion edge.** W2/D8 supplies no delivery and D1 excludes NBI put completion from the fence. The signal can arrive first. |
| [D3 L234–252][d3-wait] | CTA 0 polls at L236 for metadata count equal to twice the world size. It transposes or copies the received splits. The SIMT region at L248 binds lanes for the copy and L252 joins them. | **SHMEM/plain-wait conflict.** A3/W1 classifies the system-scope ld_acquire polling as a plain wait. It cannot synchronize with the signalling-put completions. L252 only orders the CTA. |
| [D3 L253–272][d3-counters] | L262 joins the offset scan. Lane 0 reads the tail offsets and counts with GPU-scope acquire loads at L264–268, then GPU-scope release-stores two values into the pinned host words at L270–271. L272 enters the intra-node CAS barrier. | L262 orders lanes under D8. Host observation and reuse of counters need a separate argument. |
| [CO L154–168][co-cas] | The intra-node helper uses a system-scope release CAS on remote flags at L162, a system-scope acquire CAS on local flags at L166, and a CTA phase at L168. | A3/A8/D8 order peer flags with native peer atomics. The D3 flag allocation is i64. The K11 ledger scope covers one round from zeroed flags. D3 calls the helper once per launch (L272) and reuses the same flag words in the persistent signal pad (L133). CTA 0 zeros the pad before the PE barrier (L137–142). The proof of the flag-reuse invariant across D3 launches belongs to [#185](https://github.com/VeriInfra-Lab/VeriTile-2/issues/185#issuecomment-7401677140). |
| [D3 L272–275][d3-counters] | After CTA 0's intra-node helper, all CTAs enter the second grid phase before pulling. A system-scope membar follows. | Cooperative participation is ordered under A9. W4 applies otherwise. W2/M6 gives no other-issuer completion from the membar. |
| [D3 L278–304][d3-pull] | For other source nodes, lane 0 polls the selected local relay signal at L291 until it reaches the number of push CTAs. L293 joins the CTA. The same-node path skips the poll. L299 performs the blocking get into local output. | **SHMEM/plain-wait conflict** on the remote-source path under A3/W1. The CTA phase cannot repair it. M1 delivers the blocking get's own selected bytes before return. Those bytes still need the original producer's completion to be fresh. |
| [D3 L307–311][d3-end] | All CTAs enter the third grid phase. Only CTA 0 enters the closing all-PE barrier. | **Missing other-issuer completion.** A9 orders CTA participation. M6/D7 gives the closing barrier completion coverage for the caller's own transfers. |
| [D3 L564–573][d3-host-waits] | The host polls both pinned i32 words through ctypes until each differs from −1, then returns the output object and counts. | The polls observe counts. An output consumer needs an applicable kernel completion boundary. |

The three grid call sites reach the same CO dispatch. The cooperative path uses its workspace counter, CTA leader release add and phase-bit poll. Its non-cooperative counterpart uses the caller-supplied word, CTA-local barriers and its own high-bit poll. Both paths remain present in the original source quotation. [Pinned grid helper][co-grid]

## Later proof

The signed mapping already records the two conflicting waits, the intervening fence's NBI gap and M6's issuer coverage. The approved repair targets SHMEM-family waits and explicit completion before publication and the final grid rendezvous. The per-issuer quiet operation requires its own signed mapping row. The formal proof also depends on the intra-node statement from #184. [Repair decision][repair] · [Dependency #184][proof]

## Reproduction

    lake build bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Kernels
    python3 bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/check_sources.py
    python3 scripts/check_docs.py

[d3]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py
[d3-host]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L489-L611
[d3-init]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L435-L466
[d3-meta]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L137-L174
[d3-grid]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L177-L180
[d3-send]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L182-L232
[d3-wait]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L234-L252
[d3-counters]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L253-L275
[d3-pull]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L277-L304
[d3-end]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L307-L311
[d3-host-waits]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py#L564-L573
[d2-scan]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py#L43-L142
[co-grid]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L61-L143
[co-cas]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/kernels/nvidia/common_ops.py#L154-L168
[profiler]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/tools/profiler/context.py#L28-L53
[launch-options]: https://github.com/ByteDance-Seed/Triton-distributed/blob/7908e4ea9010bb2238f9f05b28c904fd4b71c60a/python/triton_dist/utils.py#L824-L833
[inventory]: ../../../../documents/dist/MoEInventory.md
[mapping]: ../../../../documents/dist/TritonDistSubset.md
[primitives]: ../../../../documents/dist/PrimitiveSources.md
[w4]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/800
[repair]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/185#issuecomment-7144447521
[proof]: https://github.com/VeriInfra-Lab/VeriTile-2/issues/184
