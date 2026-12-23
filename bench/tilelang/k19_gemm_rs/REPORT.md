# TileScale K19 (`gemm_kernel`) Counterpart

Dedicated TileScale counterpart for **K19** under Issue #2683 (Step 2C-3), isolated from `bench/tilelang/overlap/gemm_reducescatter/` with zero shared source, reference, checker, or proof files.

## Source pin and quotation link

- **Upstream pin:** [`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py#L14-L74), `examples/distributed/gemm_reducescatter/example_gemm_rs_overlapped.py:14-74` (MIT, copyright Tile-AI; see [THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md)).
- **Pinned extract:** [gemm_rs_producer.py](gemm_rs_producer.py) (with adjacent [gemm_rs_producer.py.attribution](gemm_rs_producer.py.attribution)) retains lines `1`, `3–4`, and `14–74` verbatim.
- **Lean reference:** [References.lean](References.lean) elaborates `program : Program := tilescale { ... }` keeping every device statement of `main` verbatim, including `T.atom_add(counter_signal_buf[segment], 1, scope="gpu", sem="release")`, `T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1`, and `T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")`.
- **Checked frozen-parser refusals (#2580):** `run_cmd` in [References.lean](References.lean) pins the exact parser diagnostics for the three outer/helper surface forms outside the frozen `tilescale` syntax grammar:
  1. host decorator option `@tilelang.jit(compile_once=True)` (`expected 'out_idx' or 'pass_configs'`);
  2. undecorated inner helper `def swizzle_2d(...)` (`expected an unqualified TileLang source identifier`, requiring `@T.macro`);
  3. tuple return `return pid_m, pid_n` (`expected '}'`) and `return (pid_m, pid_n)` (`outside the VeriTile.TileLang.Mode.tileScale call grammar: return`, requiring `coords = (pid_m, pid_n); return coords`).
- **Source and AST check:** [check_sources.py](check_sources.py) checks the SHA-256 of `gemm_rs_producer.py`, the SHA-256 of verbatim upstream lines `14–74`, full Python AST parity with `References.program` (allowing only those three outer/helper adaptations), and `--self-test` mutation rejection.

## Proved properties ([Proofs.lean](Proofs.lean))

1. **Direct AST inspection, E-TS5, and lowering:**
   - `program_mode_and_ets5`: `program.mode = .tileScale`, E-TS5 `noncoherentLoadsAccepted = true`, and `noncoherentViolations = []`.
   - `program_extracts_k19_ast`: walks `References.program` directly to extract `swizzle_2d`, `T.get_rank`, the `T.copy(C_shared, C[pid_m * block_M, pid_n * block_N])` GEMM output store, `T.atom_add` (`scope = "gpu"`, `sem = "release"`), the last-arriver condition `T.Cast(T.int32, val[0]) == num_pid_n * tiled_m_size - 1`, `T.st` (`scope = "gpu"`, `sem = "release"`), and `hasSyncThreadsAfterCopyToC program = false`.
   - `extracted_primitives_lower`: lowers the extracted `T.get_rank`, `T.atom_add`, and `T.st` operands directly through `Rows.TileScale.*` and `Scale.Mem.lower .tileScale71e7145`, alongside the repaired `acq_rel` counter update and local GPU `acquire` wait.
2. **2D swizzle + cyclic rank-offset bijection (symbolic):**
   - `k19TileCoords_bijective`: for arbitrary `G ≥ 1`, `numPidM ≥ 1`, `numPidN ≥ 1`, and arbitrary rank offset `offset : Nat`, `swizzle_2d` followed by `(pid_m_ + offset) % num_pid_m` is a total bijection `Fin (numPidM * numPidN) ≃ Fin numPidM × Fin numPidN` with explicit inverse (zero duplicates, zero omissions, without requiring `G ∣ numPidM`).
   - `segment_tile_count`: when `numPidM = numLocalRank * tiledMSize`, every segment `s : Fin numLocalRank` receives exactly `numPidN * tiledMSize` distinct CTAs.
3. **Symbolic last-arriver counting-barrier handoff on a repaired variant on an abstract model (`numPidN ≥ 1`, `tiledMSize ≥ 1`):**
   - `k19Launch` models a **repaired variant on an abstract model** (`reach := .global`, zero `CountingEdge`s) with two explicit synchronization repairs relative to upstream `main` — (i) GPU `acq_rel` `atom_add` (where upstream uses `sem="release"`), and (ii) CTA-agent program order from tile write to counter add standing in for an explicit intra-CTA `T.sync_threads()` — together with unique last-arriver `old = K - 1` GPU `release` `T.st` and local intra-GPU `acquire` wait matching `reduce_scatter_2d_op`:
   - `k19_sound_launch` (`SoundLaunch`), `k19_drf` (`DRF`), `k19_no_fault` (`¬ Fault`), `k19_hb_all_tiles` (per-tile `HB` from every producer tile write `i : Fin K` to the consumer's read via CUDA `ReadsFrom` release sequences + `SyncEdge.hb_of_readsFrom`), `k19_implements_all` (`ImplementsAll` with exact tile values and sum), `k19_can_complete_from_every_prefix` (`CanCompleteFromEveryPrefix`), and `k19_completes` (`Completes`).
4. **Source-level ordering observations and negative controls (`#1709` wording):**
   - **Candidate missing intra-CTA barrier (`missing_cta_barrier_refutes_implementsAll_and_drf`):** as a source reading of upstream `example_gemm_rs_overlapped.py:58–72`, `T.copy(C_shared, C[...])` is followed by thread `tid` running `T.atom_add` with no explicit `T.sync_threads()`. This is a candidate source-level observation whose device effect depends on whether TileLang/TileScale lowering inserts a `__syncthreads()` between `T.copy` and `T.atom_add` (not checked against generated CUDA here; compare DL-85, where lowering does insert one). On a 2-thread CTA + consumer abstract launch without a CTA barrier, a reachable completing run lets the consumer read stale sentinel `99 ≠ 42` and exhibits a `DataRace` on `C[0]` (refuting both `ImplementsAll` and `DRF`).
   - **Release-only `T.atom_add` (`upstream_release_only_atom_add_no_sync`, `release_only_atom_add_refutes_drf`):** upstream `example_gemm_rs_overlapped.py:70` (`gemm_rs_producer.py:63` of the extract) uses `sem="release"`. As already recorded in [bench/tilelang/overlap/gemm_reducescatter/REPORT.md](../overlap/gemm_reducescatter/REPORT.md), this is a limit of a source-level ordering argument (no failing device execution is claimed; parallel to Triton-distributed K19's `undocumented reliance`). Because `MemOrder.release.acquires = false`, earlier CTAs' release-adds do not synchronize with the last arriver (`¬ SyncEdge`), yielding a `DataRace` on CTA 0's tile (`¬ HB`, refuting `DRF`) in the abstract model.
   - **GPU-scope `T.st` vs cross-rank consumer (`gpu_scope_st_cross_rank_no_sync`, `gpu_scope_st_same_rank_sync`):** upstream `T.st(scatter_signal_buf[segment], 1, scope="gpu", sem="release")` pairs with an intra-GPU `acquire` consumer on the same rank, never with a distinct rank's consumer (even at `sys` scope).
   - **Premature threshold & weak release (`premature_threshold_refutes_implementsAll_and_drf`, `weak_release_refutes_drf`):** signaling at `K - 2` instead of `K - 1` refutes both `ImplementsAll` and `DRF`; weakening `T.st` to `sem="weak"` lowers to `.plain`, breaks `SyncEdge`, and refutes `DRF`.
5. **Concrete non-vacuity witness (`concrete_k19_non_vacuity_witness`):**
   - Zero-binder theorem instantiating the swizzle bijection (`M = 1024, N = 512, num_local_rank = 4, block_M = 128, block_N = 128, GROUP_SIZE_M = 8, local_rank = 1`), the `K = 4` (`2 × 2`) S4 handoff (tile sum `100`), and all negative controls on `putCellWrites` and `concreteK19Init`.
   - Every public theorem passes `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` (`none`).

## Scope boundaries

- **Repaired variant on an abstract model:** `k19Launch` is a hand-transcribed S4 `Dist.Launch` model of a **repaired variant on an abstract model** (linked to `References.program` via AST extraction and `Scale.Mem.lower`, not a compiled-body TileScale execution theorem) that differs from upstream `main` in three ways:
  1. the counter add uses `.acqRel` (`prodProg`), whereas upstream `example_gemm_rs_overlapped.py:70` (`gemm_rs_producer.py:63`) uses `sem="release"`;
  2. each producer is one CTA agent whose tile write is program-ordered before its add, standing in for the explicit `T.sync_threads()` absent in the upstream source;
  3. tile values are given abstractly (`tileVal`, with no GEMM computation), and the launch models a single segment `s` whose `K = numPidN * tiledMSize` tiles all touch only `s` (no tile straddles two segments, so the `segment_start + tid` loop over segments is not modelled).
- **Exact arithmetic:** payload cells hold exact mathematical reals (`ℝ`); hardware FP16/FP32 GEMM accumulation and rounding are outside this proof.
- **Single-call cleared-flag scope:** `k19_implements_all`, `k19_completes`, and `k19_can_complete_from_every_prefix` assume one call starting from cleared `counter_signal_buf` and `scatter_signal_buf`.
- **No GPU run yet:** this counterpart is `no-run` and unsigned in [FrontendCoverage.md](../../../documents/FrontendCoverage.md).
