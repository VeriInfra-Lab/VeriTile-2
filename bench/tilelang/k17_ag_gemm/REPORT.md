# K17 TileScale Counterpart (`#2683`): Source Quotations, Swizzle Bijection, and S4 Consumer-Producer Contract

## 1. Scope & Upstream Pin

- **Row:** `K17` (TileScale column of [FrontendCoverage.md](../../../documents/FrontendCoverage.md)).
- **Pinned upstream source:** `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, `examples/distributed/allgather_gemm/example_allgather_gemm_overlapped.py:48-157` (`gemm_kernel.main` and `gemm_kernel.main_persistent`, plus the three minimal imports from lines 5–6 and 12).
- **Dedicated self-contained artifacts** (zero files shared with `AG+GEMM` in `bench/tilelang/overlap/allgather_gemm/`):
  - Source extract: [gemm_kernel.py](gemm_kernel.py) with attribution sidecar [gemm_kernel.py.attribution](gemm_kernel.py.attribution).
  - Quotations: [References.lean](References.lean) (`mainProgram` and `mainPersistentProgram` via `tilescale { ... }`).
  - Checker: [check_sources.py](check_sources.py) (SHA-256 / SHA-1 / Git blob pins on both the file and the verbatim 110-line upstream body, attribution headers, `scripts/census/scan.py` kernel census, full Python AST parity against `References.lean`, upstream `71e71457` AST assertions, and `--self-test` with 6 targeted mutations).
  - Proofs: [Proofs.lean](Proofs.lean) (Lean library `TileScaleK17AGGemm`).
- **Signature & GPU run status:** **unsigned**, **no GPU run** (`no-run`).

## 2. Elaborated AST Audit & Primitive Lowerings ([Proofs.lean](Proofs.lean))

`Proofs.lean` inspects the elaborated `Program` ASTs of `References.mainProgram` and `References.mainPersistentProgram` directly:

- **Mode & E-TS5 check (`k17_mode_and_noncoherent`):** Both quotations elaborate in `.tileScale` mode and pass `noncoherentLoadsAccepted = true` (`noncoherentViolations = []`).
- **AST extraction (`k17_main_ast_audit`, `k17_persistent_ast_audit`):** Extracts `local_rank = T.get_rank()`, `T.wait_eq(signal_buffer[owner_rank], 1)` (with 0 keyword arguments), `T.sync_threads()` nested inside `if owner_rank != local_rank`, the 3-stage `T.Pipelined` GEMM loop (`A`, `B` shared copies + `T.gemm`), and the trailing `T.copy` output stores (`C_local -> C_shared -> C[pid_m * block_M, pid_n * block_N]`). On `mainPersistentProgram`, also verifies that `group_size_m`, `pid_m_`, and `pid_n_` precede the bounds branch `if pid_n_ * block_N < ...` inside `for w in T.serial(waves)`.
- **Primitive lowering from extracted AST statements:**
  - `k17_getRank_lower`: extracted `T.get_rank()` lowers via `Rows.TileScale.«get_rank»` to `some (.events [])`, matching `Rows.DL.«rank»`.
  - `k17_waitEq_lower`: extracted `T.wait_eq(signal_buffer[owner_rank], 1)` has `0` keyword arguments (strict explicit-kwarg extraction returns `none`), while `71e71457` default-aware extraction (`scope="sys"`, `semantics="acquire"` per `sync.py:62-71`) lowers via `Scale.Comm.lowerWait .eq` to `.atomic .sys .acquire`, matching explicit `"sys"`/`"acquire"` and signed `DL.Wait.mk`.
  - `k17_syncThreads_lower`: extracted `T.sync_threads()` parses via `Statement.syncOp` to `.blockBarrier` and lowers via signed `TileLangSync.blockBarrier` to a CTA-scoped release/acquire phase barrier.

## 3. Source Notes & Existing `71e71457` Findings (O3, O4)

- **Note — omitted `scope`/`semantics` kwargs on `T.wait_eq` (`k17_waitEq_lower`):** Both `main` and `main_persistent` call `T.wait_eq(signal_buffer[owner_rank], 1)` with 0 keyword arguments, relying on the `71e71457` defaults `scope="sys", semantics="acquire"` (`sync.py:62-71`), which match what `k17_waitEq_lower` lowers to. This is an API-default note, not a finding.
- **Note — conditional `T.sync_threads()` inside `if owner_rank != local_rank` (`k17_main_ast_audit`, `k17_persistent_ast_audit`):** Verified directly on the AST. As a reading of the AST, `owner_rank = pid_m * block_M // M_per_rank` and `local_rank` mention no thread index, so the predicate is CTA-uniform while omitted on local-owner tiles.
- **Existing finding O3 (`source-read defect`, [allgather_gemm/REPORT.md](../overlap/allgather_gemm/REPORT.md), outside the defect table):** `k17_aligned_single_owner` shows `owner_rank = pid_m * block_M // M_per_rank` covers every row of a tile when `block_M ∣ M_per_rank`. Without alignment, `k17_finding_o3_unaligned_straddle` checks the straddle arithmetic (`M_per_rank = 129, block_M = 128`, tile `pid_m = 1` on rank `0`: row `128` belongs to rank `0` and row `129` belongs to rank `1`, while `owner_rank = 0 == local_rank` omits `T.wait_eq(signal_buffer[1], 1)`). `k17_neg_straddling_tile_o3_race_and_corrupt` pairs that straddle arithmetic with the `W = 2, m = 1, K = 2` dropped-wait launch control (`k17_neg_dropped_wait_races_and_corrupts`, yielding `DataRace` and `198 ≠ 6`, which does not depend on the straddling geometry).
- **Existing finding O4 (`source-read defect`, [allgather_gemm/REPORT.md](../overlap/allgather_gemm/REPORT.md), outside the defect table):** Verified on `mainPersistentProgram` (`k17_persistent_ast_audit`, `k17_finding_o4_persistent_zero_divisor`): `group_size_m = T.min(num_pid_m - first_pid_m, GROUP_SIZE_M)` and the subsequent `% group_size_m` / `// group_size_m` precede the bounds `if` on line 144; at `num_pid_m = 8, num_pid_n = 2, GROUP_SIZE_M = 8`, idle CTA `tile_id = 16` computes `group_size_m = 0`.

## 4. Swizzle + Cyclic Rank-Offset Bijection

- `k17SwizzleEquiv` & `k17Swizzle_bijective`: for arbitrary `num_pid_m ≥ 1`, `num_pid_n ≥ 1`, `group_size_m ≥ 1`, and `pid_m_offset : Nat`, the grouped 2D swizzle composed with `pid_m = (pid_m_ + pid_m_offset) % num_pid_m` is an exact bijection `Fin (num_pid_m * num_pid_n) ≃ Fin num_pid_m × Fin num_pid_n` (zero collisions, zero omissions).
- `k17PersistentTileEquiv` & `k17PersistentTile_bijective`: extends the bijection to `main_persistent`'s active wave-CTA pairs `{(bid, w) // bid + w * sm_num < num_pid_m * num_pid_n}` for any `sm_num ≥ 1`.

## 5. S4 Consumer-Producer Handoff (`reach := .global`) & Negative Controls

Using a standalone `ChunkedMulti` S4 model with `reach := .global`:

- **Positive S5 & S4 contract:**
  - `k17_explicit_sys_scopeConsistent`: explicit `T.st(sys, release)` → `T.wait_eq(sys, acquire)` passes `Mode.Pairs .global`, `SyncEdge .global`, and `scopeConsistent .global = true`.
  - `k17_consumer_handoff_correct`: for arbitrary rank count `W = n + 2 ≥ 2`, aligned shard height `m ≥ 1`, contraction depth `K ≥ 1`, and fixed `N = 1` (`B : RankTensor (n + 2) (TileIndex [K, 1])`), assuming a `sys`-release producer (as in `example_allgather_gemm_overlapped_fixed.py`), the single-consumer-agent K17 launch is `DRF`, `Safe`, `Completes`, and satisfies `ImplementsAll` against signed `VeriTile.Dist.allGatherGemm`.
  - `k17_consumer_waits_fire`: every remote shard `q ≠ r` issues its `.atomic .sys .acquire` wait in every complete run.
- **Negative controls:**
  - `k17_neg_straddling_tile_o3_race_and_corrupt`: combines the O3 straddle arithmetic (`k17_finding_o3_unaligned_straddle`, `M_per_rank = 129, block_M = 128`) with the `W = 2, m = 1, K = 2` dropped-wait launch control (`k17_neg_dropped_wait_races_and_corrupts`, yielding an S4 `DataRace`, `¬ DRF`, `¬ Safe`, and a complete run storing `198 ≠ 6`, independent of the straddling geometry).
  - `k17_neg_weak_plain_and_gpu_scope_fail`: plain (`Rows.Host.set_signal` / `cuStreamWriteValue32` and `sem="weak"`), `sem="relaxed"`, remote `scope="gpu"` producer (against `.sys` or `.gpu` consumer wait), and `semantics="volatile"` wait all fail `SyncEdge` and `scopeConsistent .global = false`.
  - `k17_neg_dropped_wait_races_and_corrupts`: dropping `T.wait_eq` on the first remote rank yields an S4 `DataRace` and a complete run storing corrupted `198 ≠ 6` for every `W = n + 2 ≥ 2`.
- **Zero-binder non-vacuity witness:** `k17_concrete_nonvacuity_witness` instantiates concrete `4 × 3` swizzle bijection (`G = 2, offset = 1`) and concrete 2-rank positive S4 handoff (`C[0] = [19, 43]`, `C[1] = [14, 30]`).
- **Trust audit:** Every public theorem in [Proofs.lean](Proofs.lean) passes `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` (`none`).

## 6. Scope Boundaries

- **Producer assumption (O1):** `k17_consumer_handoff_correct` assumes a `sys`-release producer (`k17Chunk` publishes with `.atomic .sys .release`, as in [example_allgather_gemm_overlapped_fixed.py](../overlap/allgather_gemm/example_allgather_gemm_overlapped_fixed.py)). Upstream `71e71457`'s producer (`cp_engine_producer_all_gather_full_mesh_pull`, `dst.copy_(src)` + `cuStreamWriteValue32`) falls under finding **O1** (W6 plain signal in [allgather_gemm/REPORT.md](../overlap/allgather_gemm/REPORT.md); `k17_neg_weak_plain_and_gpu_scope_fail` shows that pairing has no `SyncEdge`).
- **Fixed `N = 1`:** `B : RankTensor _ (TileIndex [K, 1])` fixes the output column dimension to `N = 1`; general `N > 1` is not modeled in `k17Launch`.
- **Single serial consumer agent (no tile grid):** One consumer agent `⟨r, [2]⟩` computes every shard serially in `k17Sources` order; there is no 2D tile grid in `k17Launch`, and the swizzle bijections (`k17SwizzleEquiv`, `k17PersistentTileEquiv`) are proved standalone rather than composed with the launch.
- **Local shard placement in `k17Launch`:** The local shard `r` is computed in the first remote chunk after that chunk's wait, whereas in the source local-owner tiles (`owner_rank == local_rank`) do not wait.
- **No GPU execution yet:** This counterpart is verified offline (`no-run`, unsigned).
- **Exact real arithmetic vs. BF16/FP32:** S4 postconditions target exact real-valued `VeriTile.Dist.allGatherGemm` rather than rounded `bfloat16`/`float32` GEMM accumulation.
- **Control-flow and S4 launch abstraction boundary:** While `References.lean` quotes `gemm_kernel.{main,main_persistent}` verbatim and `Proofs.lean` extracts and lowers the AST primitives directly, the S4 `Dist.Launch` (`k17Launch`) is a hand-modeled CTA-level `ChunkedMulti` launch (TileScale has no automatic AST-to-`Dist.Launch` compiler lowering), abstracting intra-CTA `T.sync_threads()`, multi-stage `T.Pipelined` shared-memory buffering, and host stream scheduling.
