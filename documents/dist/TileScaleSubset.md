# TileScale communication in the selected kernels

The selected DeepEP version 1 intranode port uses remote copies, loads, stores,
waits and two distinct block rendezvous. The six distributed MoE ports have
no source file at the selected revision. The table records the S2 interpretation
for each call. Front-end elaboration and parsing of these call sites belong to
#94; the multimem call sites of the allreduce example belong to #221.

## Source and evidence

D, C and L denote [dispatch.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/dispatch.py),
[combine.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/combine.py)
and [get_dispatch_layout.py](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py).
Line numbers below are the first lines of call expressions. L has no distributed
call. The API documentation is from a different commit, `71e71457`.
A10 specifies exactly how its rows apply to compatible calls in D and C.
The evidence keys, named assumptions and weakest treatments are defined in
[PrimitiveSources §5.5 and §7](PrimitiveSources.md). The event names below
are in [Rows.TileScale](../../VeriTile/Dist/Event/Instances.lean).
A8 (`p2p_native_atomic_supported`) is the platform condition for system-scope atomics on memory accessed by multiple GPUs, including the A6 waits. It is not inferred from the scope spelling.
The pin and port selection are recorded in the [target manifest](../../scripts/census/targets.tsv).

| TileScale call and source sites | S2 instance, scope and semantics | Triton-distributed comparison | Evidence |
| --- | --- | --- | --- |
| `put_warp` D 363, 471, 632, 712; C 189 | `put_warp`, plain per-cell accesses after address remapping. D 471 and 712 pass local PE −1. No atomic scope or completion edge. | `dl.symm_at` plus ordinary loads/stores can express the access pattern. SHMEM warp puts have a different transfer/completion row. | E-TS1, E-TS3, A10, W1 |
| `ld` D 383, 395, 485, 726; C 56, 201, 207, 281, 312, 333 | `ld`, plain access for these weak or non-caching loads. | Plain load of the addressed cell. | E-TS5, E-TS13, A10, W1 |
| `ld` D 432, 434, 674, 676 | `ld`, volatile at this pin becomes a relaxed GPU-scope atomic load. | Scoped relaxed atomic observation only under the port assumption. | E-TS16, A7 |
| `ld` D 453, 695; C 253 | `ld`, system-scope acquire load. | CUDA-style scoped acquire load. | E-TS5, A1(c), A8, A10 |
| `ld` C 284, 286 | `ld`, CTA-scope acquire on shared memory in this port. | No general GPU- or system-scope equivalent. | E-TS13, A11 |
| `st` D 66, 68, 374, 387, 397, 643; C 202, 208 | `st`, plain store to the remapped destination, default weak mode. | Ordinary store after peer address selection. | E-TS5, E-TS13, W1, A10 |
| `st` D 314, 316, 511, 584, 586, 740; C 265 | `st`, system-scope relaxed store. | CUDA-style scoped relaxed store. | E-TS5, A1(c), A8, A10 |
| `st` D 412, 654; C 218 | `st`, system-scope release store. | CUDA-style scoped release store. | E-TS5, A1(c), A8, A10 |
| `st` C 255 | `st`, CTA-scope release on shared memory in this port. | No general GPU- or system-scope equivalent. | E-TS13, A11 |
| `wait_ge` D 334, 603; C 175 | `wait_ge`, system acquire, wait for the GE comparison; nonnegative PE remaps the word. | `dl.wait` covers a word observation, but its documented comparison choice and returned token differ. | E-TS6, A1(c), A6, A8, A10 |
| `wait_ne` D 431, 433, 673, 675 | `wait_ne`, system acquire, wait for inequality on the local word. | No fixed inequality counterpart in `dl.wait`. | E-TS6, A1(c), A6, A8, A10 |
| `sync_blocks` D 61, 201; C 36 | `sync_blocks`, participating blocks rendezvous with no memory order. | No identical SHMEM barrier. | E-TS7, E-TS8, A10 |
| `barrier_blocks` D 70, 99, 208; C 39 | `barrier_blocks`, participating blocks rendezvous, system release on entry and no acquire on exit. | No identical SHMEM barrier. | E-TS7, E-TS8, E-TS19, A10 |

## Other synchronization and local operations

| TileScale call and source sites | Scope, treatment and evidence |
| --- | --- |
| `sync_threads` D 87, 114; C 237 | Whole-block rendezvous and participant ordering under A5(a), E-TS15. No S2 instance yet. [#89 decision](https://github.com/VeriInfra-Lab/VeriTile-2/issues/89#issuecomment-7318906196) requires a phase object disjoint from every named-barrier ID and from phase 0, which D8 uses for its CTA rendezvous. |
| `sync_threads(id,count)` D 410, 461, 509, 652, 703, 738; C 216 | `tileNamedBarrier` uses `Counter.phase cta id` with CTA release on arrival and acquire on resume, under A4 and A5(b). |
| `sync_warp` D 317, 339, 587, 608; C 180, 289, 348 | `tileWarpBarrier` uses `warpPhaseId named warp` and a CTA release/acquire round among this warp’s participants (A5(c)). |
| `shuffle_elect` D 112, 311, 333, 346, 373, 411, 430, 510, 581, 602, 615, 642, 653, 672, 739; C 174, 200, 217, 349 | Election selects the participating lane. No §5.5 communication instance or implied memory ordering. |
| `tvm_warp_shuffle` D 440, 442, 682, 684; C 62, 297; `warp_reduce_sum` D 111; `warp_any` C 285; `thread_return` C 45 | Warp value/control operations and thread exit. No §5.5 distributed event. See [DeepEP inventory §4](DeepEPInventory.md) for the API differences. |
| `copy` D 91 | Local copy with neither PE argument. The distributed `copy` row requires a PE argument (E-TS3). |
| `address_of` D 364, 365, 472, 473, 633, 634, 713, 714; C 190, 191 | Each pair constructs the first two address operands of its enclosing `put_warp`. It adds no event. |

Reproduce the 103 call sites and the 10 address operands from a TileScale Git checkout containing the port pin:

```sh
python3 scripts/census/check_tilescale_sites.py /path/to/tilescale
```

The checker reads the three committed blobs, compares each call and its source line with the table, and checks the load/store modes and barrier forms. To replay the review mutation, point `--table` to a copy with D 453 changed to D 454 or system-scope acquire changed to GPU-scope acquire. Both edits must fail.

## Additional calls in the A4 interface

| TileScale spelling | S2 instance and mode | Triton-distributed counterpart and coverage |
| --- | --- | --- |
| `put_block`, `get_block`, `get_warp` | Same-named `copyCells` row, plain reads and writes, W1. E-TS1, E-TS3. | Peer address plus ordinary accesses. No SHMEM completion may be inferred. None occurs in D, C or L. |
| `wait_eq`, `wait_gt`, `wait_le`, `wait_lt` | Same-named comparison row. The documented GPU/system acquire interpretation needs the supported mode under A1(c); E-TS6, E-TS13. None occurs in D, C or L. A6 at the port pin covers only NE and GE. | A Triton-distributed word wait can observe equality under its equality reading. GT, LE and LT have no direct counterpart in the documented `dl.wait` row. |
| `get_rank`, `get_num_ranks` | Same-named `pureValue` rows. No event, scope or order. E-TS2. | `dl.rank`, `dl.num_ranks`. Neither appears in D, C or L. The [allreduce example at the API pin](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/allreduce/example_multimem_allreduce.py#L81) uses `get_rank` at lines 81 and 109. |
| `multimem_st` | Same-named W1 row (`Scale/Mem.lean`, `lowerMultimem .st`): one plain store per replica, no ordering on its own (E-TS9). Paired with validated TileScale releasing `T.st` and acquiring `T.wait_eq` on a flag, `lowerMultimemCollective` / `lowerMultimemS6` lowers it to S6.6's `MultimemStore`. | `Rows.LanguageExtra.multimem_st_*` share W1 plain per-replica stores without a standalone ordering guarantee. Does not appear in D, C or L; used in the allreduce example (#221). |
| `multimem_ld_reduce`, `multimem_red` | Same-named W1 rows (`Scale/Mem.lean`, `lowerMultimem`): plain per-replica load or read-modify-write, accepting `MultimemReduceOp.ADD` only on the direct CUDA path (E-TS9, `MultimemSources.md`). No S6 collective (`lowerMultimemCollective` and `lowerMultimemS6` return `none`). | `Rows.LanguageExtra.multimem_ld_reduce_*` share W1 plain per-replica loads. Neither appears in D, C or L; `multimem_ld_reduce` is used in the allreduce example (#221). |

## Instantiation theorems

[Scale/Comm.lean](../../VeriTile/TileLang/Scale/Comm.lean) compares the rows
above with the Triton-distributed rows of the same
[instantiation table](../../VeriTile/Dist/Event/Instances.lean). Its inputs are
evaluated operands. Since #94 (owner decision of 2026-12-10, item 9.17 (a)) the
`tilescale { }` grammar parses these calls: the TileScale branch of the signed
`syntacticCall` lists their names, together with the other names that the K22–K28
bodies (#179) and the allreduce example (#221) use. The parser test in
[ScaleFrontend.lean](../../tests/lean/tilelang/ScaleFrontend.lean) records that
the calls parse and that every `T.` name of those sources passes the TileScale
classifier.

[Admission decision #1606](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1606#issuecomment-7877259952)
and #2595 (sub-step 2.1) extend only the TileScale branch of `Program.accepted`
(with `"atom_add"` added to the TileScale branch of `syntacticCall` under Q2).
The following forms use the
[TileScale API pin](https://github.com/tile-ai/tilescale/tree/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language)
(with `warp_any` at the [DeepEP v1 port pin](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/tilelang/language/builtin.py#L1087-L1097)
and the TVM warp shuffles at [`python/tvm/tirx/op.py`](https://github.com/TileLang/tvm/blob/0215a96cba91eabac903afa4ec1e42c99257e4c3/python/tvm/tirx/op.py#L668-L743)).
The TileLang classifier and TileLang admission are unchanged.

| Context | Form and limits |
| --- | --- |
| Statement | [`ld` and `st`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/comm.py#L69-L119) require the address and value. Both take optional `scope`, `sem` and `na`. Load then takes `nc` and `src_pe`, store takes `dst_pe`. Literal `nc=True` requires omitted or literal `"gpu"` scope and omitted or literal `"weak"` sem. |
| Statement | [`wait_eq`, `wait_ne`, `wait_ge`, `wait_le`, `wait_gt`, `wait_lt`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/sync.py#L62-L131) require value and expected value. Peer is optional. Only keywords can supply scope and semantics. |
| Statement | [`barrier_blocks` and `sync_blocks`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/sync.py#L154-L174) require `barrier`. [`sync_warp`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/builtin.py#L1015-L1019) takes optional `mask`. |
| Statement | [`put_block`, `put_warp`, `get_block` and `get_warp`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/comm.py#L7-L66) require `src`, `dst` and `size`. Puts allow `dst_pe`; gets allow `src_pe`. Only warp forms take `unroll_factor` and `enable_aggressive_vectorize`. [`multimem_st`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/multimem.py#L79-L90) takes `src` and `dst`. |
| Statement | [`copy`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/copy_op.py#L54-L65) takes two positional operands and optionally `src_pe=`, `dst_pe=` or both. No other hints or new TMA forms. |
| Statement or Expression | [`atom_add`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/comm.py#L122-L126) requires `target` and `value`, with optional `scope` and `sem`; returns the previous `uint32` value. |
| Expression | [`get_rank()`, `get_num_ranks()`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/common.py#L6-L14), the [thread queries](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/kernel.py#L445-L480) `get_thread_binding` and `get_thread_extent` with optional `dim` and their zero-argument plurals, and [`address_of`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/tir/op.py#L481) on one indexed cell without slices. |
| Expression | Warp operations: [`warp_any`](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/tilelang/language/builtin.py#L1087-L1097) (`value`, optional `mask`); [`warp_reduce_sum`, `warp_reduce_max`, `warp_reduce_min`, `warp_reduce_bitand`, `warp_reduce_bitor`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/reduce_op.py#L331-L408) (`value`); [`shuffle_elect`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/builtin.py#L699-L720) (`thread_extent`); [`tvm_warp_shuffle`](https://github.com/TileLang/tvm/blob/0215a96cba91eabac903afa4ec1e42c99257e4c3/python/tvm/tirx/op.py#L668-L689) (`mask`, `value`, `warp_id`, `width`, `warp_size`) and [`tvm_warp_shuffle_up`, `tvm_warp_shuffle_down`](https://github.com/TileLang/tvm/blob/0215a96cba91eabac903afa4ec1e42c99257e4c3/python/tvm/tirx/op.py#L692-L743) (`mask`, `value`, `offset`, `width`, `warp_size`); [`shfl_sync`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/builtin.py#L1022-L1033) (`value`, `srcLane`, optional `width`, `mask`) and [`shfl_down`, `shfl_up`, `shfl_xor`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/builtin.py#L940-L974) (`value`, `delta`, optional `width`, `mask`). |

Except for the restrictions shown, these new call signatures bind positional
operands first, then named arguments without duplicates. [Q2 (a′)](../TileLangSubset.md#kernel-context-and-allocations)
still limits `alloc_local` and `alloc_var` to the top level of the launch.
The [E-TS5 tests](../../tests/lean/tilelang/NoncoherentCheck.lean) check that
a peer copy followed by a coherent load passes and switching that load to
`nc=True` fails on the same buffer, and that local writes by `get_block`,
`get_warp` and `atom_add` pass local `nc=True` loads while rejecting remote
`nc=True` loads (`src_pe ≠ -1`). This restriction matters at C 312, C 333
and D 485. Admission checks source forms and E-TS5. It does not certify
operand types, lowering, execution or acceptance of an entire port.

| TileScale spelling | Theorem | Triton-distributed counterpart |
| --- | --- | --- |
| `get_rank`, `get_num_ranks` | `get_rank_eq_dl`, `get_num_ranks_eq_dl` | `dl.rank`, `dl.num_ranks`. Both rows emit no event. |
| `put_block`, `get_block`, `put_warp`, `get_warp` | `copy_lane_eq_ld_st` | Each lane is the plain `ld` of the source cell followed by the plain `st` of the destination cell (`Rows.LanguageExtra`). The peer address comes from `dl.symm_at`, which emits no event. |
| `wait_eq`, `wait_ge` with `ACQUIRE` | `wait_eq_dl` | The single observation of a one-word `dl.wait` under the equality or greater-or-equal reading respectively, at the same scope. The returned token is not compared. |
| `wait_eq`, `wait_ge` with `VOLATILE` | none | None. The wait is a poll by plain loads (W1), and every `dl.wait` observation is atomic. |
| `wait_ne`, `wait_gt`, `wait_le`, `wait_lt` | `wait_other_no_dl` | None. No observation of any `dl.wait` equals theirs. |
| `sync_blocks`, `barrier_blocks` | listed in `noCounterpart` | None, as in the first table. |

`waitMode` reads the wait strings as the API pin does: it upper-cases them
and accepts `SYS` or `GPU` and `ACQUIRE` or `VOLATILE`. `ACQUIRE` is an atomic
acquire at that scope under A1, clause (c). `VOLATILE` is a poll by plain
loads (W1), as for `ld` in [Scale/Mem.lean](../../VeriTile/TileLang/Scale/Mem.lean).
Any other string rejects the call (`lowerWait` returns `none`), as the API pin raises `ValueError` (`sync.py:35`).

## Distributed MoE ports

The [manifest](../../scripts/census/targets.tsv) lists six empty TileScale
paths at `71e71457d40ed6e6a2dad297936bfdbff21d104b`. Each is a source-evidence
gap. The Triton implementations have separate manifest entries.

| Missing TileScale source | Port issue |
| --- | --- |
| `all_to_all_single_2d` | #193 |
| `moe_reduce_rs` | #195 |
| `all_to_all_vdev_2d_offset` | #284 |
| `all_to_all_vdev_2d_offset_inter_node` | #286 |
| `moe_reduce_ar` | #287 |
| `allgather_group_gemm` | #288 |
