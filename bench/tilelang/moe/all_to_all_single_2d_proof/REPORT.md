# TileScale MoE D1 — `all_to_all_single_2d` Proof Package (`#194`, K-M.15)

This directory packages the S4 + S7 universal correctness proof, closed-form step bound, deterministic output uniqueness theorem, wait-removed and `gpu`-scope negative controls, and concrete multi-rank zero-binder witnesses for the authored TileScale `all_to_all_single_2d` kernel ([all_to_all_single_2d_tilescale.py](../all_to_all_single_2d/all_to_all_single_2d_tilescale.py), `#193`). The `#193` transcription files under [all_to_all_single_2d/](../all_to_all_single_2d/) are imported unmodified.

- **Correctness, step bound & negative controls:** [Correct.lean](Correct.lean)
- **Concrete zero-binder 2-rank / 3-rank & negative checks:** [Check.lean](Check.lean)
- **Multi-rank Triton-distributed ≡ TileScale equivalence:** [bench/equiv/moe_all_to_all/](../../../equiv/moe_all_to_all/REPORT.md)

## Main theorems

| Module | Declaration | Summary | Trust assumptions |
| --- | --- | --- | --- |
| [Correct.lean](Correct.lean) | `run_length_le_budget`, `run_length_le_closed` | Every finite S4 run of `launchCfg p cfg w` has length `≤ totalBudget p (initial init)` and (under `FitsCapacity`) `≤ W² · (8·M·H + 10)`. | `none` |
| [Correct.lean](Correct.lean) | `tilescale_all_to_all_single_2d_correct` | Universal S4 + S7 judgment for `launch p w` (`W, M, 0 < H`, `FitsCapacity`, `FreshFlags`, arbitrary `w : CellWrites`): `l.reach = .global`, `Safe`, `SoundLaunch`, `DRF` (zero `CountingEdge`s), fault freedom, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll` against signed S7 `AllToAllV` (`slottedLayout` on `"recv_buf"` and `compactLayout` on `"output"`), exact physical cell equality, flag completion `= 1`, frame preservation, and closed-form step bound. | `none` |
| [Correct.lean](Correct.lean) | `launch_complete_cell_eq`, `launch_output_unique` | Every completed run of `launch p w` from `init` (`FreshFlags`) reaches the exact same physical `MemCell` at every address (and identical S7 `"output"` / `"recv_buf"` tensors). | `none` |
| [Correct.lean](Correct.lean) | `wait_removed_fails_all` | **Required negative control:** removing `T.wait_eq(sync_flags[pid], 1, ...)` (`noWaitLaunch negParams w`) preserves `SoundLaunch` yet exhibits a completed two-rank run with a concrete `DataRace` on rank 1's `recv_buf[0]` and stale output `0 ≠ 17`, proving `¬ DRF`, `¬ Safe`, `¬ ImplementsAll` (against both `Post` and standalone S7 `AllToAllV`), and `¬ DistEquiv` vs `launch`. | `none` |
| [Correct.lean](Correct.lean) | `gpu_scope_fails_drf_and_implementsAll` | Weakening `scope="sys"` to `scope="gpu"` (`gpuScopeLaunch negParams w`) preserves `SoundLaunch` yet breaks `DRF`, `Safe`, and `ImplementsAll` on a completed two-rank run where all senders finish before any receiver starts. | `none` |
| [Check.lean](Check.lean) | `twoRank_positive_check`, `threeRank_asymmetric_check` | Zero-binder concrete 2-rank (`W = 2, M = 3, H = 2`, splits `[[1, 2], [3, 0]]`, bound `≤ 232`) and 3-rank (`W = 3, M = 2, H = 2`, splits `[[1, 2, 0], [0, 1, 2], [2, 0, 1]]`, bound `≤ 378`) witnesses verifying exact post-exchange BF16 outputs and exterior sentinel frames. | `none` |
| [Check.lean](Check.lean) | `wait_removed_negative_check`, `gpu_scope_negative_check` | Zero-binder instantiations of both negative controls using `Examples.writes`. | `none` |

All audited theorems pass `#axiomsClean` (standard Lean base `[propext, Quot.sound, Classical.choice]` only) and `#guard_msgs in #print_trust_assumptions` (`none`), with zero `open private`, zero staging imports, zero `sorry`/`axiom`/`native_decide`, and zero `CountingEdge` constructions.

## Honest scope, hypotheses, and non-claims

- **TileScale pin `71e71457` (evidence only):** [all_to_all_single_2d_tilescale.py](../all_to_all_single_2d/all_to_all_single_2d_tilescale.py) is a repository-authored TileScale port targeting API pin `71e71457d40ed6e6a2dad297936bfdbff21d104b` (no upstream TileScale source exists). It does **not** run at DeepEP v1 pin `9ba8a605d347f600a95d0275e2639cb00122c084` (where `T.wait_eq` accepts no `scope`/`semantics` keyword arguments), and the DeepEP v1 bridge assumption `deepep_v1_calls_read_by_main_rows` does **not** cover it.
- **Hand-written S4 transcription (`#1606` admitted via #2375, no lowering to a launch):** `launchCfg` is a hand-written S4 transcription reviewed against `all_to_all_single_2d_tilescale.py`. Verbatim `tilescale { ... }` quotations, Python AST correspondence, `71e71457` call conventions, E-TS5 noncoherent-load checks, and §5.5 primitive lowering theorems (`parsed_sync_calls_lower`, `put_block_lowers_to_plain_ld_st`) are verified in [Kernels.lean](../all_to_all_single_2d/Kernels.lean) and [check_sources.py](../all_to_all_single_2d/check_sources.py); automated lowering from `tilescale { ... }` to `Dist.Launch` is not implemented.
- **Single-node peer-visible memory (E-TS1, A8):** `launchCfg` fixes `reach := .global` (single-node CUDA IPC/VMM mappings, no NVSHMEM events); cross-GPU system-scope atomics require platform support A8 (`p2p_native_atomic_supported`).
- **CTA-level abstraction (A5(a)) & `NUM_SM = W`:** models one CTA per `(s, d)` route with `T.put_block` lowered to sequential per-cell plain loads/stores; intra-CTA thread interleavings around `T.sync_threads()` and `NUM_SM < W` multi-peer loops are not modeled.
- **Single-call scope & dtype-erased BF16 copy:** proves a single call from `FreshFlags` (cleared `sync_flags` and `done_flags`); no floating-point arithmetic is performed (BF16 payload copy is observed through dtype-erased real projections). No GPU execution is performed here.
