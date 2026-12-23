# K-M.19 (#284) — TileScale `all_to_all_vdev_2d_offset`: Implementation and Transcription

## Status and Admission Boundary

- **Hand-written Lean transcription (`#1606` admitted, no lowering):** TileScale front-end admission (`#1606`) landed on 2026-12-20 via #2375, but lowering an admitted program to a `Dist.Launch` is not implemented, so [Kernels.lean](Kernels.lean) and [Contract.lean](Contract.lean) provide a **hand-written Lean transcription** checked against the authored TileScale Python source [all_to_all_vdev_2d_offset.py](all_to_all_vdev_2d_offset.py) by [check_sources.py](check_sources.py) (AST census, semantic call-site checks, pure-Python reference cross-check, and 9 self-test negative mutations).
- **Target API pin (Tier A decision):** `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b` (`71e71457`, `VeriTile.TileLang.Scale.Mem.Source.tileScale71e7145`), following [TileScaleSubset.md](../../../../documents/dist/TileScaleSubset.md). **This authored kernel does not run at the DeepEP v1 pin `9ba8a605`** (where `T.wait_eq(value, expected, peer=-1)` has no `scope`/`semantics` keyword arguments), and **the DeepEP v1 bridge assumption (`deepep_v1_calls_read_by_main_rows`) does not cover these calls**.
- **GPU agreement run:** Deferred to a separate batch if needed; this ticket verifies the pure-Python reference, the Lean `VeriTile.Interp.Run.runGrid` execution over software BF16, and the exhaustive `VeriTile.Dist.Explore` S4 distributed exploration on a concrete asymmetric two-rank fixture.

## Comparison to Triton-Distributed D2

[all_to_all_vdev_2d_offset.py](all_to_all_vdev_2d_offset.py) ports the four-phase data flow of Triton-distributed D2 ([D2 REPORT.md](../../../dist/moe/all_to_all_vdev_2d_offset/REPORT.md), original [all_to_all_vdev_2d_offset.py](../../../dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py), and the owner-approved repaired two-loop `cw` variant [all_to_all_vdev_2d_offset_fixed.py](../../../dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py)) onto TileScale primitives:

| Phase | Triton-distributed D2 (`cw` fixed) | TileScale port (`all_to_all_vdev_2d_offset.py`) | Synchronization repair / difference |
| --- | --- | --- | --- |
| Phase 1 (CTA 0) | `single_block_prefix_sum_kernel_scan_scan` on `in_splits` → `in_offset` + `__syncthreads()` (`D2:165–174`) | CTA 0 exclusive prefix scan of `in_splits` → `in_offsets` + `T.sync_threads()` | Same flat exclusive scan semantics (`has_input_off` guard preserved). |
| Phase 2 (CTA 0) | `dl.simt_exec_region()` + `dl.symm_at` plain `st` (`D2:179–197`) + `barrier_all_intra_node_atomic_cas_block` (`D2:199`) | Thread-strided peer-remapped plain `T.st(..., scope="gpu", sem="weak", dst_pe=peer)` + explicit `T.sync_threads()` + per-peer `T.st(meta_flags[rank], 1, scope="sys", sem="release", dst_pe=peer)` + `T.wait_eq(meta_flags[peer], 1, scope="sys", semantics="acquire")` + `T.sync_threads()` | Adds explicit `T.sync_threads()` before release (closing D2's SIMT-to-CAS A14 handoff gap) and avoids `T.barrier_blocks` (E-TS19: no acquire on exit). |
| Phase 3 (CTA 0 + grid) | `single_block_prefix_sum_kernel_scan_scan` on `out_splits` → `local_split_offset` (flat or `MAJOR_ALIGN > 1`, `D2:260–268`) + `barrier_on_this_grid` (`D2:272–275`) | CTA 0 exclusive scan of `out_splits` → `local_split_offset` (flat `major_align <= 1` and per-row `max(ceil_A(acc), A)` for `major_align > 1`) + local GPU-scope grid barrier (`T.atom_add` release + `T.wait_eq` acquire on `grid_barrier[0]`) | Preserves D2:130 empty-row alignment (`max(aligned, major_align)`) and same-rank GPU-scope CTA handoff. |
| Phase 4, Loop 1 (All CTAs) | Round-robin `task_id = (idx + rr_shift) % nsplits`; `libshmem_device.getmem_nbi_block` (`D2:283–291`) | Round-robin `task_id = (idx + rr_shift) % nsplits`; per-row `T.get_block(T.address_of(send_data[src_row + j, 0]), T.address_of(recv_data[dst_row + j, 0]), token_stride, peer)` inside `for j in T.serial(split_cnt)`, guarded by `if split_cnt > 0:` | Carries D2's repaired `cw` two-loop separation: no `source_offset` writeback inside Loop 1. |
| Phase 4, Loop 2 (`cw`) | Unconditional `barrier_on_this_grid` + second loop storing `local_split_offset[task_id]` to `source_offset[task_id]` (`all_to_all_vdev_2d_offset_fixed.py:292–295`) | Unconditional GPU-scope grid barrier (`grid_barrier[1]`) + second loop `source_offset[task_id] = local_split_offset[task_id]` | Identical two-loop `cw` structure. |
| Phase 4 completion | No explicit `nvshmem_quiet()` after `getmem_nbi_block` (D2 E-NV6 finding) | Explicit `T.sync_threads()` + CTA 0 system-scope release/acquire handshake on `comp_flags` | Ensures peer `send_data` remains live until all remote `T.get_block` pulls finish and post-kernel reads observe all transferred rows. |

## Source-Correspondence Table

All TileScale primitive calls in [all_to_all_vdev_2d_offset.py](all_to_all_vdev_2d_offset.py) (`all_to_all_vdev_2d_offset_kernel.main`) are checked by [check_sources.py](check_sources.py) via `scripts/census/scan.py` and lowered in [Kernels.lean](Kernels.lean) via [Scale/Mem.lean](../../../../VeriTile/TileLang/Scale/Mem.lean) and [Scale/Comm.lean](../../../../VeriTile/TileLang/Scale/Comm.lean):

| Python call site in `all_to_all_vdev_2d_offset.py` | Census count | S2 lowering theorem in `Kernels.lean` | S4 / Interp transcription |
| --- | --- | --- | --- |
| `T.get_rank()` | 1 | `lower_get_rank` (`some (.events [])`, matches `dl.rank`) | `Op.programId 0` (`Kernels.lean`), `rankOfAgent` (`Contract.lean`) |
| `T.get_num_ranks()` | 1 | `lower_get_num_ranks` (`some (.events [])`, matches `dl.num_ranks`) | `fixtureWorldSize = 2` |
| `T.st(out_splits/source_offset, ..., scope="gpu", sem="weak", dst_pe=peer)` | 2 | `lower_meta_plain_store` (W1 `.plain` store) | `phase2MetadataTransposeKernel`, `step0Emissions` |
| `T.st(meta_flags/comp_flags, 1, scope="sys", sem="release", dst_pe=peer)` | 2 | `lower_sys_release_store` (`.atomic .sys .release`), `sys_release_acquire_crossRank_syncEdge` | `rankProgram` Steps 1 and 5 |
| `T.wait_eq(meta_flags/comp_flags, 1, scope="sys", semantics="acquire")` | 2 | `lower_sys_acquire_wait` (`.atomic .sys .acquire`), `sys_release_acquire_crossRank_syncEdge` | `rankProgram` Steps 2 and 6 |
| `T.atom_add(grid_barrier[0/1], 1, scope="gpu", sem="release")` | 2 | `lower_grid_atom_add_release` (`.atomic .gpu .release`), `gpu_grid_barrier_sameRank_syncEdge` | Local CTA/grid handoff |
| `T.wait_eq(grid_barrier[0/1], num_ctas, scope="gpu", semantics="acquire")` | 2 | `lower_grid_acquire_wait` (`.atomic .gpu .acquire`), `gpu_grid_barrier_sameRank_syncEdge` | Local CTA/grid handoff |
| `T.get_block(T.address_of(send_data[src_row + j, 0]), T.address_of(recv_data[dst_row + j, 0]), token_stride, peer)` inside `T.serial(split_cnt)` | 1 | `lower_get_block` (W1 plain load+store lanes), `get_block_plain_no_syncEdge` | `phase4PullAndWritebackKernel` (`Stmt.forRangeDyn`), `rankProgram` Steps 4–5 |
| `T.sync_threads()` | 10 | CTA rendezvous (A5(a) / E-TS15) | `phaseArrive` / `phaseAwait` on `Counter.phase (ctaOf r) 0` |
| `T.barrier_blocks` / `T.sync_blocks` | **0 (forbidden)** | `barrier_blocks_avoided` (E-TS19 negative control) | Rejected by `check_sources.py` |

## Concrete Asymmetric Two-Rank Fixture (`TWO_RANK_FIXTURE`)

Parameters: `world_size = 2`, `num_experts_per_rank = 2` (`nsplits = 4`), `token_stride = 2`, `rank_in_row = True`, `has_input_off = False`, `major_align = 1` (with `major_align = 4`, empty-row `[0, 0, 1, 1] → [0, 0, 4, 5]`, and combine-route `rank_in_row = False` round-trip also checked). Every payload integer lies in `[11, 72]` and is proved exactly representable in software IEEE-754 BF16 (`fixture_send_bf16_exact`, `fixture_recv_bf16_exact`).

| Quantity | Rank 0 | Rank 1 |
| --- | --- | --- |
| `in_splits` (outgoing `[d0e0, d0e1, d1e0, d1e1]`) | `[1, 2, 0, 1]` (4 rows; 0-length to `(d1, e0)`) | `[2, 0, 1, 1]` (4 rows; 0-length to `(d0, e1)`) |
| `in_offsets` (Phase 1 exclusive scan) | `[0, 1, 3, 3]` | `[0, 2, 2, 3]` |
| `send_data` (4 rows × 2 BF16 elems) | `[[11, 12], [21, 22], [23, 24], [31, 32]]` | `[[51, 52], [53, 54], [61, 62], [71, 72]]` |
| `out_splits` (Phase 2 received `[e0s0, e0s1, e1s0, e1s1]`) | `[1, 2, 2, 0]` (**5 rows received**) | `[0, 1, 1, 1]` (**3 rows received**) |
| `source_offset` pre-writeback (Phase 2) | `[0, 0, 1, 2]` | `[3, 2, 3, 3]` |
| `local_split_offset` (`major_align = 1`, Phase 3) | `[0, 1, 3, 5]` | `[0, 0, 1, 2]` |
| `local_split_offset` (`major_align = 4`, Phase 3) | `[0, 1, 4, 6]` | `[0, 0, 4, 5]` |
| `recv_data` (`major_align = 1`, Phase 4 Loop 1) | `[[11, 12], [51, 52], [53, 54], [21, 22], [23, 24]]` | `[[61, 62], [31, 32], [71, 72]]` |
| `source_offset` post-writeback (Phase 4 Loop 2 `cw`) | `[0, 1, 3, 5]` | `[0, 0, 1, 2]` |

## Interpreter & Distributed S4 Verification Results

1. **Reflected local kernels (`VeriTile.Interp.Run.runGrid`, [Kernels.lean](Kernels.lean)):** All four phases (`phase1OutgoingScanKernel`, `phase2MetadataTransposeKernel`, `phase3IncomingScanKernel`, `phase4PullAndWritebackKernel` using `Stmt.forRangeDyn`) are reflected via `reflect_kernel` with proved `.toReal_mirror` equations and executed over `VeriTile.Interp.FPValue.partialAlgebra .bf16 .ieeeValue`. Every `#guard` in [Kernels.lean](Kernels.lean) and [Client.lean](Client.lean) passes with exact agreement on `in_offsets`, `out_splits`, `local_split_offset`, post-writeback `source_offset`, and BF16 `recv_data`.
2. **Two-rank S4 exploration (`VeriTile.Dist.Explore`, [Contract.lean](Contract.lean) & [Client.lean](Client.lean)):** `twoRankLaunch` uses `reach := .global` (zero new `CountingEdge`s, zero new `.atomic .sys` transfer sites), with proved `Explorable` and `ReduceSound`. `twoRank_all_runs_exact` is conditional: every complete S4 run yields `expectedObservation` provided the reduced exploration is untruncated and reports that single final state. Both conditions are checked by `#guard` (compiled evaluation), not by the kernel. The kernel-checked results are the replay witnesses `twoRank_complete_witness` and the negative witnesses (`negative_noMetaWait_corrupt_witness`, `negative_noCompWait_corrupt_witness`, `negative_nonSymmetric_fault`):

| Variant | Complete schedules | Distinct final states | Deadlocks | Truncated | Verdict |
| --- | ---: | ---: | ---: | :---: | --- |
| `defaultVariant` (full protocol) | 2,520 | 1 (`expectedObservation`) | 0 | `false` | Single exact final state (`#guard` compiled evaluation; kernel-checked replay witness) |
| `noMetaWaitVariant` (drop Phase 2 `meta_flags` acquire wait) | 1,512 | 5 (includes `corruptNoMetaExpected`) | 0 | `false` | Corrupts rank 0 offsets & misses rank 1 rows |
| `noCompWaitVariant` (drop Phase 4 `comp_flags` acquire wait) | 1,512 | 3 (includes `corruptNoCompExpected`) | 0 | `false` | Premature `send_data` reuse (`999`) corrupts `r0_recv_2` |
| `deadlockMetaVariant` (unreachable `metaTarget = 99`) | 0 | 0 | 6 | `false` | Deadlocks cleanly detected |
| `nonSymmetricVariant` (`symmetric = false`) | 0 | 0 | 1 | `false` | Remote peer store faults cleanly |

3. **Axiom & trust-assumption audit ([Client.lean](Client.lean)):** Zero `open private`; 100% of public theorems across [Kernels.lean](Kernels.lean) and [Contract.lean](Contract.lean) pass `#axiomsClean` and `#print_trust_assumptions` = `none` (guarded by `#guard_msgs`).

## Idealizations and Open Boundaries

- **Front-end admission (`#1606`, landed via #2375):** Hand-written transcription, because no lowering from an admitted program to a `Dist.Launch` exists; AST correspondence is enforced by [check_sources.py](check_sources.py).
- **Single CTA per rank in the S4 launch:** `twoRankLaunch` models 1 CTA per rank (`ctaOf 0`, `ctaOf 1`) to keep exhaustive interleaving exploration tractable while exercising all cross-rank synchronization boundaries; same-rank GPU-scope grid barrier lowering (`T.atom_add` release + `T.wait_eq` acquire) is proved at the S2 `SyncEdge` level in `gpu_grid_barrier_sameRank_syncEdge`.
- **Platform assumption A8 (`p2p_native_atomic_supported`) and hardware execution:** Cross-rank system-scope atomics require native P2P atomic support on hardware; a physical two-GPU TileScale agreement run is deferred to a separate batch.
- **Unbounded integer arithmetic in Lean `Nat`:** Concrete fixture indices and split counts are non-negative and small; `int32` overflow bounds for arbitrary token counts remain an external host/caller obligation.
- **Self-rank handshake & negative-control instrumentation:** The S4 model sends `meta_flags`/`comp_flags` releases only to `1 - r`, whereas the Python also releases to and waits on its own rank (`peer == rank`). Step 7 of the S4 model (writing sentinel `999` into `send_data` to test reuse) is instrumentation for `noCompWaitVariant` and has no Python counterpart.
- **Host flag initialization:** `grid_barrier`, `meta_flags`, and `comp_flags` are not reset inside the kernel; zeroing them before each launch is a host obligation.

## Quotation-to-Hand-Model Link (`#2684`)

- [QuotationLink.lean](QuotationLink.lean) walks the elaborated [References/D2Exchange.lean](References/D2Exchange.lean) `Program` AST directly (no hand-copied call lists), extracts all 2 rank queries (`T.get_rank`, `T.get_num_ranks`), all 11 distributed calls (`T.st`, projected `atom_add`, `T.wait_eq`, `T.get_block`, including their target/source buffers, barrier indices, `scope`/`sem`/`semantics` strings, `dst_pe` flags, and `T.wait_eq` expected values: literal `1` on `meta_flags`/`comp_flags` and `.ident `num_ctas` on `grid_barrier[0]`/`grid_barrier[1]`), and all 10 `T.sync_threads()` statements (verifying 0 `T.barrier_blocks` / `T.sync_blocks` and E-TS5 `noncoherentLoadsAccepted = true`), lowers them directly through `VeriTile.TileLang.Scale.Mem.lower`, `VeriTile.TileLang.Scale.Comm.lowerWait`, `Rows.TileScale.*`, and signed `TileLangSync.blockBarrier`, and links them to [Kernels.lean](Kernels.lean) and [Contract.lean](Contract.lean) (`twoRankLaunch` / `rankProgram`).
- [../all_to_all_vdev_2d_offset_proof/QuotationLink.lean](../all_to_all_vdev_2d_offset_proof/QuotationLink.lean) extends the link to an exact 11-for-11 ordered event equality with `tsStepNext` in the symbolic multi-rank hand model (`Model.lean`), reading literal `1` wait values directly from the AST for `meta_flags`/`comp_flags`, matching `.ident `num_ctas` in the AST and binding it to CTA count `2` for `grid_barrier[0]`/`grid_barrier[1]`, and covering the `skipMetaWaitCfg` / `skipGridWait0Cfg` negative switches.
- **Residual abstraction:** Loop bounds, thread-strided `tx` guards, CTA collapse (`A14`), runtime address arithmetic, and binding `.ident `num_ctas` to the symbolic model's CTA count (`2`) remain hand-transcribed in `Contract.lean` and `Model.lean` (`DL-31`).
