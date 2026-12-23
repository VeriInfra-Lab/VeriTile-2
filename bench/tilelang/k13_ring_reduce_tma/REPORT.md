# TileScale K13 (`kernel_ring_reduce_tma`) Verification Report

## Upstream Pin and Source Parity

- **Upstream repository & commit:** `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`
- **Upstream file & line span:** `examples/distributed/gemm_reducescatter/reduce_scatter_utils.py:13,18,172-198` (upstream Git blob `df941fff61b43d21477122b03a323bb5e10ff2aa`)
- **Dedicated vendored extract:** [kernel_ring_reduce_tma.py](kernel_ring_reduce_tma.py) (SHA-256 `cd34ee0e50bce0e9fa61988b617b3b865d1844368c5367aa060f8e76e7fce7e3`, Git blob `4e164e607e5db8e74e4bb1ac3cda19114698315b`) with adjacent [kernel_ring_reduce_tma.py.attribution](kernel_ring_reduce_tma.py.attribution)
- **Verbatim Lean quotation:** [References.lean](References.lean) (`VeriTile.Bench.TileScale.K13RingReduceTMA.program`) quotes `kernel_ring_reduce_tma` / `_kernel_ring_reduce_tma` directly inside `tilescale { ... }` (omitting only the host `@tilelang.jit(compile_once=True)` decorator option)
- **Automated AST & pin checker:** [check_sources.py](check_sources.py) checks the attribution pin, Python SHA-256 and Git blob SHA-1, exact `@tilelang.jit(compile_once=True)` decorator, normalized AST digest (`5653dda69c9bec9bd9518aced053e95338767946f347ab3f69a495659e45fb0a`), full `ast.dump` parity with [References.lean](References.lean), and `--self-test` mutation rejection

## Proved Theorems ([Proofs.lean](Proofs.lean))

1. **Direct elaborated AST verification (`References.program`):**
   - `program_mode_and_noncoherent`: `program.mode = .tileScale`, E-TS5 `noncoherentLoadsAccepted = true`, `noncoherentViolations = []`, `checkNoncoherentLoads = .ok ()`.
   - `program_ast_structure`: extracts from the elaborated AST all five `T.copy` invocations, purely local grid/buffer setup calls (`T.ceildiv`, `T.alloc_shared`, `T.alloc_fragment`), the outer `T.Pipelined(num_splits - 1, num_stages=0)` and inner `T.Parallel(block_M, block_N)` loops, the `accum[i, j] += data_local[i, j]` update, and the exact pre-loop `(begin_idx + 1) % num_splits` and in-loop `(i + 1 + begin_idx + 1) % num_splits` assignments to `cur_rank`.
   - `program_zero_dist_comm_or_sync`: verifies zero distributed communication or synchronization calls anywhere in `program` and zero `dst_pe` / `src_pe` / `peer` keywords on any `T.copy`, establishing that `kernel_ring_reduce_tma` is a purely local TMA shard-reduction kernel consuming an already-gathered buffer `C[num_splits * M_per_rank, N]`.

2. **Exact cyclic shard bijection, coverage, and bounds (arbitrary `num_splits ≥ 1`, `begin_idx`, `M_per_rank`, `N`, `block_M`, `block_N`):**
   - `initShard_eq_ringShard_zero`, `loopShard_eq_ringShard_succ`: aligns pre-loop and loop `cur_rank` formulas to `s ↦ (begin_idx + 1 + s) % num_splits`.
   - `ringShardFin_bijective`, `ringShardSeq_nodup`, `ringShardSeq_mem`, `ringShardSeq_count`, `ringShardSeq_perm`: every rank shard in `Fin num_splits` is read exactly once (zero duplicates, zero omissions).
   - `cSliceRow_lt`, `distinct_cta_disjoint_output_tiles`: all shard slice rows stay strictly within `[0, num_splits * M_per_rank)` under tile divisibility (`ValidGeom`), and distinct 2D CTAs `(bx, by)` write strictly disjoint output tiles.

3. **Symbolic exact reduction semantics (`ℝ`, `ℤ`, and signed `ReduceOrder`):**
   - `kernelAccumReal_eq_sum` and `kernelAccumInt_eq_sum`: the initial `T.copy` plus `num_splits - 1` `T.Pipelined` loop accumulations equal the order-independent sum across `Fin num_splits`.
   - `k13ReduceOrder_covers`, `k13ReduceOrder_eval_eq_sum`: links the kernel's left-associated cyclic order to signed `VeriTile.Dist.ReduceOrder`.

4. **Multi-CTA single-rank S4 launch (`reach := .global`):**
   - `ringLaunch_sound`, `ringLaunch_noFault`, `ringLaunch_drf`, `ringLaunch_canComplete`, `ringLaunch_completes`, `k13_correct`: proves `SoundLaunch`, `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Completes`, and `ImplementsAll` against `K13Post` (exact full-shard sum at every `(row, col)` and unmodified frame on `C` and all non-output addresses) for arbitrary valid 2D CTA grid geometry and pre-gathered initial memory.

5. **Negative controls (symbolic & launch-level):**
   - `droppedIter_omits_begin_idx` and `k13_dropped_iter_witness`: dropping one iteration (`num_splits - 2`) omits shard `begin_idx % num_splits`; on `num_splits = 4, begin_idx = 2` with shard values `[1, 2, 4, 8]`, the mutated S4 launch completes with `11 ≠ 15` and fails `ImplementsAll`.
   - `offByOne_duplicates_init_and_omits_begin_idx` and `k13_off_by_one_witness`: off-by-one `(i + begin_idx + 1) % num_splits` double-counts shard `(begin_idx + 1) % num_splits` and omits `begin_idx % num_splits`; on the same fixture it completes with `19 ≠ 15` and fails `ImplementsAll`.

6. **Zero-binder concrete non-vacuity witness:**
   - `k13_concrete_witness`: `num_splits = 4, begin_idx = 2, M_per_rank = 4, N = 4, block_M = 2, block_N = 2` (2×2 = 4 concurrent CTAs on rank 2, cyclic shard order `[3, 0, 1, 2]`, output `15` everywhere, `C` preserved).
   - Every public theorem passes `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` (`none`).

## Explicit Scope Boundaries

- **No GPU run yet:** No paired SM90+ GPU execution bundle exists yet for this dedicated TileScale K13 counterpart (`no-run unsigned` in [FrontendCoverage.md](../../../documents/FrontendCoverage.md)).
- **Arithmetic precision:** Reduction correctness is proved over exact `ℝ` and `ℤ`. FP16 input / FP32 accumulator rounding and casting semantics are outside scope (tracked under `#1677`–`#1691`).
- **Pre-gathered buffer precondition:** `kernel_ring_reduce_tma` contains no cross-rank communication or wait primitives; `k13_correct` assumes the pre-launch state `init` already holds the gathered shards in `C` (corresponding to `reduction_stream.wait_stream(stream)` after `intra_node_scatter` in upstream `reduce_scatter_2d_op`).
- **Tile divisibility:** `ValidGeom` assumes `block_M ∣ M_per_rank` and `block_N ∣ N` matching the unmasked TMA `T.copy` tiles in upstream `ring_reduce_tma`.
- **Front-end lowering boundary:** There is no automatic lowering from an elaborated `TileLang.Program` to `Dist.Launch`; the hand-written S4 launch `k13Launch` is tied to the verbatim quoted AST via `program_ast_structure` and [check_sources.py](check_sources.py).
