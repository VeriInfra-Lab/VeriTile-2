# TileScale P2P block get (`_kernel_get_block`)

## Claim

For arbitrary `numBlocks`, `block_M > 0`, `M = numBlocks * block_M`, arbitrary `w : CellWrites`, and arbitrary initial distributed memory `init : DistState`, the simultaneous two-rank S4 transcription of TileScale `_kernel_get_block` (`pe : Fin 2`, peer `pe ^ 1`, `reach := .global`, zero `CountingEdge`s) satisfies `SoundLaunch`, `DRF`, fault freedom (`¬ Fault`), `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, closed-form step bound `≤ 2 * numBlocks * (4 * block_M + 3)`, schedule-independent determinism, and `ImplementsAll` against the exact postcondition `Post M init`: after completion, every `dst[i]` (`i < M`) on rank `pe` equals `src[i]` from peer `pe ^ 1`, and every untouched cell retains its initial value.

## Source and boundary

- **Pinned upstream source**: [`testing/python/distributed/primitives/comm/test_put_get.py:35-49`](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/testing/python/distributed/primitives/comm/test_put_get.py#L35-L49) at `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, vendored unmodified at [test_put_get.py](test_put_get.py) (SHA-256 `b733e63bde186e150f4fb8db2407a07a640ffcae28b71d8b19ddb2c38bef73a6`, sidecar [test_put_get.py.attribution](test_put_get.py.attribution)).
- **Checked verbatim reference (`#2580` / `#2582`)**: [References/P2PGetBlock.lean](References/P2PGetBlock.lean) (re-exported by [References.lean](References.lean)) quotes `_kernel_get_block` verbatim and checks in `run_cmd` that the frozen `tilescale { ... }` parser refuses it solely at `T.fence_sys()` (`outside the VeriTile.TileLang.Mode.tileScale call grammar: T.fence_sys`). Removing only `T.fence_sys()` yields the parser-and-admission control `controlProgram` (`controlProgram.accepted = true`, `checkNoncoherentLoads = .ok ()`), which does not replace the verbatim source. Appending `.invoke \`T.fence_sys []` back into `controlProgram`'s kernel body yields the exact typed AST `program`, on which `program.checkNoncoherentLoads = .ok ()` (E-TS5), `program.accepted = false` (admission boundary while `syntacticCall` is frozen), and the §5.5 primitive lowerings (`Rows.TileScale.«get_block»` W1, `Rows.TileScale.«fence_sys»` W6, `Rows.TileScale.«get_rank»`) are proved directly.
- **Source check**: [check_sources.py](check_sources.py) verifies the exact SHA-256 pin of [test_put_get.py](test_put_get.py), exact Python AST equality between `_kernel_get_block` and the verbatim `program` quotation in [References/P2PGetBlock.lean](References/P2PGetBlock.lean), exact AST equality for `controlProgram`, TileScale `71e71457` B2/B4 conventions (`size=block_M` in elements, `T.address_of` on `src`/`dst`, `src_pe=rank[0] ^ 1`), §5.5 lowering anchors, and 7 single-edit mutation rejection controls under `--self-test`.
- **Scope differences vs Triton-distributed [`p2p.py`](../../dist/p2p/REPORT.md)** (matching `#2683` Step 1 inventory):
  - Intra-node single-node P2P `T.get_block` + `T.fence_sys` (E-TS1, `reach := .global`) rather than NVSHMEM `libshmem_device.getmem_block`;
  - Hardcoded two-rank partner `rank[0] ^ 1` rather than runtime `src_pe`;
  - Separate symmetric tensors `dst` and `src` rather than in-place `src_ptr`;
  - Fixed `block_M` chunk size without tail clamping (`block_M ∣ M` required; misalignment is analyzed explicitly by the negative controls below);
  - Primitive-test scope without `p2p.py`'s signal/wait/put-signal/remote-to-local layer wrappers or host synchronization barriers (`test_put_get.py` surrounds kernel launches with `dist.barrier`, modeled here as read-only initial `src` buffers).
- **Hand-written S4 transcription & abstraction boundaries**: `launchCfg` in [Correct.lean](Correct.lean) is a hand-written S4 `Launch` linked event-for-event to `References.P2PGetBlock.program` via `stepNext_matches_program_lowering` (there is no automatic lowering from a TileScale `Program` to `Dist.Launch`). Execution is modeled at CTA granularity (A5(a)) with dtype-erased cell copy; intra-CTA thread interleavings, floating-point arithmetic, and GPU hardware runs are outside this proof.

## Theorems and negative controls

All public theorems in [References/P2PGetBlock.lean](References/P2PGetBlock.lean) and [Correct.lean](Correct.lean) pass `#axiomsClean` (standard base axioms only) and `#print_trust_assumptions` (`none`), with zero `CountingEdge`s and zero `sorry`.

| Theorem | File | What it establishes |
| --- | --- | --- |
| `controlProgram_accepted` | [References/P2PGetBlock.lean](References/P2PGetBlock.lean) | Parser/admission control (`_kernel_get_block` minus `T.fence_sys()`) satisfies `Program.accepted = true` and E-TS5 `checkNoncoherentLoads = .ok ()`. |
| `program_noncoherent_and_admission_boundary` | [References/P2PGetBlock.lean](References/P2PGetBlock.lean) | Exact verbatim AST `program` satisfies E-TS5 `checkNoncoherentLoads = .ok ()` and records `program.accepted = false` at `T.fence_sys`. |
| `program_rank_query_exact`, `program_calls_shape`, `program_calls_exact`, `program_lower_calls`, `get_block_no_syncEdge`, `fence_sys_no_syncEdge` | [References/P2PGetBlock.lean](References/P2PGetBlock.lean) | Proves `rank[0] = T.get_rank()` and the exact AST keyword arguments of `T.get_block(src=T.address_of(src[bx * block_M]), dst=T.address_of(dst[bx * block_M]), size=block_M, src_pe=rank[0] ^ 1)` plus `T.fence_sys()`, evaluates and lowers them directly via §5.5 rows (`Rows.TileScale.«get_block»` W1, `Rows.TileScale.«fence_sys»` W6), and proves neither creates a `SyncEdge`. |
| `ceildiv_mul_exact`, `blockIndex_inj`, `blockPartition_unique`, `blockPartitionEquiv` | [Correct.lean](Correct.lean) | Exact grid count `T.ceildiv(numBlocks * block_M, block_M) = numBlocks` and bijective disjoint partition `Fin numBlocks × Fin block_M ≃ Fin (numBlocks * block_M)`. |
| `stepNext_matches_program_lowering` | [Correct.lean](Correct.lean) | Direct AST-to-§5.5-to-S4 link evaluating `T.get_block`'s keyword arguments (`src`, `dst`, `size`, `src_pe`) directly from `programInvokes program` and tying them via `peer_val_eq_xor` and `blockIndex` to every load, store, and fence event emitted by `stepNext`. |
| `tilescale_p2p_get_block_correct`, `launch_complete_cell_eq` | [Correct.lean](Correct.lean) | Universal symbolic bundle (`SoundLaunch`, `DRF`, `¬ Fault`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll (Post M init)`, step bound `≤ 2 * numBlocks * (4 * block_M + 3)`) and schedule-independent physical-cell determinism. |
| `droppedCta_fails_implementsAll` | [Correct.lean](Correct.lean) | Single-change negative control: dropping one CTA (`numBlocks - 1`) preserves `SoundLaunch` and `Completes` yet leaves tail block `[(numBlocks - 1) * block_M, numBlocks * block_M)` stale and violates `ImplementsAll`. |
| `misaligned_ceildiv_overwrites_oob` | [Correct.lean](Correct.lean) | Single-change negative control (`block_M ∤ M`): unclamped `ceildiv M block_M` CTAs overwrite out-of-range `dst[M]`, violating `Post M` frame preservation and `ImplementsAll`. |
| `misaligned_floordiv_misses_tail` | [Correct.lean](Correct.lean) | Single-change negative control (`block_M ∤ M`): truncating the grid to `M / block_M` CTAs leaves tail cell `dst[M - 1]` uncopied and violates `ImplementsAll`. |
| `concrete_nonvacuity_witness` | [Correct.lean](Correct.lean) | Concrete 2-rank, `M = 4, block_M = 2` execution on `Examples.writes` exercising the main theorem and both negative controls. |

## Verification and live RED mutation

- `lake build TileScaleP2P`: exited `0` (`3418` jobs, zero errors, zero warnings in `bench/tilelang/p2p/`).
- `python3 -B bench/tilelang/p2p/check_sources.py --self-test`: exited `0` (exact SHA-256 pin, verbatim + control AST match, §5.5 lowering anchors, 7 mutation rejection controls).
- `python3 -B scripts/check_test_sorry.py --compiled bench.tilelang.p2p.References.P2PGetBlock bench.tilelang.p2p.References bench.tilelang.p2p.Correct`: exited `0` (`3` modules, `0` test axioms, no `sorryAx`).
- Live scratch-copy RED mutation: mutating `launch` in a scratch copy of [Correct.lean](Correct.lean) from `launchCfg numBlocks block_M w` to `launchCfg (numBlocks - 1) block_M w` and running `lake env lean` failed with exit code `1` (`Application type mismatch` / `unsolved goals` in `tilescale_p2p_get_block_correct`, `launch_complete_cell_eq`, and `concrete_nonvacuity_witness`).

## Replay

```sh
python3 -B bench/tilelang/p2p/check_sources.py --self-test
lake build TileScaleP2P
python3 -B scripts/check_test_sorry.py --compiled bench.tilelang.p2p.References.P2PGetBlock bench.tilelang.p2p.References bench.tilelang.p2p.Correct
```
