# DeepEP v1 Intranode K22 (`get_dispatch_layout_main`, `DL:78–154`) Parametric S4 Contract (`#2665`)

Status: Standalone unsigned parametric S4 contract for DeepEP v1 intranode layout computation
**K22** (`get_dispatch_layout_main`, `DL:78–154`), delivered beside the existing signed statements
in `DispatchContract.lean` and the `#2613` K25/K26 contracts (`ParametricDispatchContract.lean`,
`CachedDispatchContract.lean`). Zero signed statements or frozen tables are modified; the K22 row
in `documents/TargetLedger.md` updates its evidence and notes text while keeping its result value
`not started` until signed (owner list 72 item 0).

## 1. Pinned Source & Quoted AST Anchor (`#2582`)

- **Pinned repository and commit:**
  `tile-ai/tilescale@9ba8a605d347f600a95d0275e2639cb00122c084`
  (branch `wt/deepep-internode`, `examples/distributed/deepseek_deepep/intranode/get_dispatch_layout.py`,
  abbreviated `DL`).
- **Pinned SHA-256 digest (`experiments/interp_gpu/deepep_v1/source-sha256.json`):**
  `dfc27ef2071de71c133afcef25e71893e6c12609bc7231cd7b801ce1265971fd`.
- **Quoted TileScale reference (`#2582`):**
  [GetDispatchLayout.lean](intranode/References/GetDispatchLayout.lean) quotes
  `get_dispatch_layout_kernel.get_dispatch_layout_main` into Lean as
  `VeriTile.Bench.References.GetDispatchLayout.program`.
  - `k22_quoted_reference_shape` verifies against that quoted AST that it is a `.tileScale`
    factory `get_dispatch_layout_kernel` (3 parameters) returning `@T.prim_func
    get_dispatch_layout_main` (4 tensor parameters: `topk_idx`, `num_tokens_per_rank`,
    `num_tokens_per_expert`, `is_token_in_rank`).
  - `k22_quoted_reference_no_explicit_sync_threads` verifies on the quoted AST that the body
    contains no explicit `T.sync_threads` invocation.
- **Embedding strength (matching `#2613`):** As in `ParametricDispatchContract.lean` (`#2613`),
  no automated lowering from an admitted `TileLang.Program` to a `Dist.Launch` is implemented.
  `k22Launch` in [GetDispatchLayoutContract.lean](GetDispatchLayoutContract.lean) is a
  hand-written S4 `Dist.Launch` transcription checked against the cited `DL:64–154` lines.

## 2. Explicit DL-85 Compiler-Inserted Barrier Premise (`#2650`)

Per [DeepEPInventory.md](../../../documents/dist/DeepEPInventory.md) (§4.2) and DL-85 (`#2650`),
`get_dispatch_layout_main` (`DL:88–153`) writes per-thread counts into shared memory and then
reduces across all `threads` threads of the block without an explicit source-level
`T.sync_threads()` call:

1. **Expert reduction site (`DL:101 → DL:103–108`):** each thread `tx` writes its own shared-memory
   row `tokens_per_expert_per_thread[tx, col]` (`DL:89, 101`); threads `tx < expert_end_idx -
   expert_begin_idx` then read column `tx` across all `i ∈ [0, threads)` (`DL:107`) and store
   `num_tokens_per_expert[expert_begin_idx + tx]` (`DL:108`).
2. **Rank reduction site (`DL:143 → DL:147–152`):** each thread `tx` writes its own shared-memory
   row `tokens_per_rank_per_thread[tx, col]` (`DL:120, 143`); threads `tx < rank_end_idx -
   rank_begin_idx` then read column `tx` across all `i ∈ [0, threads)` (`DL:151`) and store
   `num_tokens_per_rank[rank_begin_idx + tx]` (`DL:152`).

**Stated premises (model limitations, `#1709` wording):**
1. **`DL85CompilerBarrier cfg` (`DL:103`, `DL:147`):** Every positive correctness theorem in
   `GetDispatchLayoutContract.lean` (`k22_drf`, `k22_canComplete`, `k22_completes`,
   `k22_implementsAll`, `k22_correct`, `k22_correct_for_dispatchParams`) takes the explicit named
   premise `DL85CompilerBarrier cfg`, asserting that TileLang/TileScale lowering inserts a CTA-scope
   shared-memory barrier (`ThreadSync("shared")` before `DL:103` and `DL:147`, lowered at the S2
   boundary via signed `TileLangSync.blockBarrier` in `k22_dl85_barrier_lower`).
2. **`DL85ClearOrdering clearCfg` (`DL:89`, `DL:120`) — source-to-model record only (no Lean
   content):** `k22_correct` and `k22_correct_for_dispatchParams` carry `DL85ClearOrdering
   clearCfg` next to `DL85CompilerBarrier cfg`, but `k22Launch` does not take `clearCfg` and the
   proofs do not use the premise — the model already fixes own-row stores (idealization (a)), and
   any caller can discharge `DL85ClearOrdering` with `{}` and `dl85ClearOrdering_satisfiable`.
   The structure records the source-to-model step that, for every symbolic `(threads,
   expertsPerSM, ranksPerSM)`, lowering of each dropped block-wide `T.clear` either fills only
   thread `tx`'s own row `tx` or inserts a CTA barrier after the clear before `DL:101` and
   `DL:143`. Generated CUDA for one geometry (`gpu-results` `3c42cd52`,
   `results/deepep-v1-intranode-001/intranode/identity/stderr.log`, lines 70–158; `E=8, R=2,
   top_k=2`) exhibits both: thread `tx` writes row `tx` with one `int4` store, followed by a
   `__syncthreads()` after each clear (separate from the two barriers named by
   `DL85CompilerBarrier`).

The proof does **not** establish that the compiler inserts these barriers or preserves own-row clear
ordering for arbitrary symbolic geometries; `DL85CompilerBarrier` is an active Lean premise on the
model configuration, while `DL85ClearOrdering` records the source-to-model step for idealization (a)
with no Lean content, and no hardware defect is claimed on the pinned source.

> **Limits register note (`DL-85`):** Once `#2650` lands on `main`, the coordinator will update
> `documents/LimitsRegister.md` (`DL-85` table cell and detail section) on the landing branch to
> cite `k22_correct`, `k22_correct_for_dispatchParams`, `DL85CompilerBarrier`, `DL85ClearOrdering`,
> and the `gpu-results` `3c42cd52` (`stderr.log:70–158`) generated-CUDA evidence.

## 3. Symbolic Parameters & Fixed / Idealized Aspects

### Symbolic Parameters (`LayoutParams`)

| Parameter | Type / Constraint | Role in Contract |
| --- | --- | --- |
| `numRanks` | `Nat` (arbitrary) | Rank count (`num_ranks`) |
| `numTokens` | `Nat` (arbitrary) | Token count (`num_tokens`) |
| `numExperts` | `Nat` (arbitrary) | Expert count (`num_experts`; `expertsPerRank = numExperts / numRanks`, `DL:73`) |
| `topK` | `Nat` (arbitrary) | Top-k width (`num_topk`) |
| `threads` | `Nat`, `0 < threads` | Threads per CTA (`256` at `DL:69`) |
| `expertsPerSM` | `Nat`, `0 < expertsPerSM ≤ threads` | Experts per expert CTA (`4` at `DL:70`) |
| `ranksPerSM` | `Nat`, `0 < ranksPerSM ≤ threads` | Ranks per rank CTA (`8` at `DL:71`) |
| `topkIdx` | `Fin numTokens → Fin topK → Int` | Arbitrary `int64` routing table (`-1` or out-of-range = no selection, `DL:23–24`) |
| `rank` | `Rank` (`Nat`) | Local GPU rank executing K22 (`Space.global rank`, `DL:2`) |

### Fixed / Idealized in This Model

- (a) Each thread's per-row `T.clear` (`DL:89, 120`) and serial accumulation (`DL:96–101, 127–145`)
  over its own shared-memory row `tx` are modelled by one plain store per `(tx, col)` cell carrying
  the exact strided-loop count (`threadExpertCount`, `threadRankCount`), where
  `serialRangeAux_eq_stridedTokens` proves exact equality to the literal `T.serial(tx, num_tokens,
  threads)` loop sequence. All cross-thread shared-memory read-after-write dependencies and data
  races after accumulation are preserved. Because `T.clear` in the pinned source is a block-wide
  fill rather than an explicit per-thread loop, `DL85ClearOrdering` records this source-to-model
  step alongside `DL85CompilerBarrier`, but has no Lean content (the model already fixes own-row
  stores and the proof does not use the premise; for every symbolic `threads` / `expertsPerSM` /
  `ranksPerSM`, lowering must either fill row `tx` from thread `tx` or insert a CTA barrier after
  each `T.clear` before `DL:101` / `DL:143`; generated CUDA in `gpu-results` `3c42cd52`,
  `results/deepep-v1-intranode-001/intranode/identity/stderr.log`, lines 70–158 for `E=8, R=2,
  top_k=2` shows both an own-row `int4` store and a `__syncthreads()` after each clear).
- (b) Arithmetic counts use unbounded `Nat` (`MemCell.of .nat`) and `Int` (`topkIdx`); `int32`
  overflow and `int64`-to-`int32` narrowing (`DL:98–99, 132–134`) are not modelled.
- (c) K22 is non-distributed (`DL:2`): every rank runs independently on its own `Space.global rank`
  with zero cross-rank events, zero transfers, and zero `.sys` accesses (`symm _ := false`, `reach := .global`).

## 4. Line-by-Line Source Correspondence (`DL:64–154`)

| Source Site (`DL`) | Source Operation | S2 / S4 Formalization | Module Declaration |
| --- | --- | --- | --- |
| `DL:69–73` | `threads`, `experts_per_sm`, `ranks_per_sm`, `num_sms`, `experts_per_rank` | Symbolic `LayoutParams` + `smBegin`, `rankSMs`, `numSMs`, `expertsPerRank` | `LayoutParams` |
| `DL:84–85` | `with T.Kernel(num_sms, threads=threads) as bx: tx = T.get_thread_binding()` | `numSMs * threads` concurrent `Agent.thread ⟨rank, [bx]⟩ 0 tx` agents (`gridRank := 1`) | `layoutCta`, `layoutThread`, `k22Launch` |
| `DL:88–101` | `tokens_per_expert_per_thread[tx, expert_idx - expert_begin_idx] += 1` | Strided-loop partition (`serialRangeAux_eq_stridedTokens`) + `.access .store (shExpertAddr ...)` | `threadExpertCount`, `K22PC.expStore` |
| `DL:101 → 103` | Compiler-inserted `ThreadSync("shared")` (DL-85) | Named premise `DL85CompilerBarrier.expertSyncInserted` + `Counter.phase c 0` (`RoundEdge`) | `DL85CompilerBarrier`, `K22PC.expBarArrive`, `K22PC.expBarWait` |
| `DL:103–108` | Cross-thread reduction to `num_tokens_per_expert[expert_begin_idx + tx]` | Runtime `Fire.load` accumulation over `i ∈ [0, threads)` + global store | `K22PC.expRedLoad`, `K22PC.expGlobalStore`, `sum_threadExpertCount_eq_spec` |
| `DL:111–118` | `sm_begin`, `rank_begin_idx`, `rank_end_idx` disjoint block split | Blocks `smBegin ≤ bx < numSMs` strictly disjoint from expert blocks `bx < smBegin` | `LayoutParams.rank_bx_bounds`, `LayoutParams.rank_unique` |
| `DL:127–145` | `is_in_rank` local dedup + `is_token_in_rank[i, j]` + `tokens_per_rank_per_thread` | `localIsInRank_pos_iff` (handles `expertsPerRank = 0`, `-1`, duplicate hits) + global/shared stores | `localIsInRank`, `threadRankCount`, `K22PC.rankTokStore`, `K22PC.rankShStore` |
| `DL:145 → 147` | Compiler-inserted `ThreadSync("shared")` (DL-85) | Named premise `DL85CompilerBarrier.rankSyncInserted` + `Counter.phase c 1` (`RoundEdge`) | `DL85CompilerBarrier`, `K22PC.rankBarArrive`, `K22PC.rankBarWait` |
| `DL:147–152` | Cross-thread reduction to `num_tokens_per_rank[rank_begin_idx + tx]` | Runtime `Fire.load` accumulation over `i ∈ [0, threads)` + global store | `K22PC.rankRedLoad`, `K22PC.rankGlobalStore`, `sum_threadRankCount_eq_spec` |

## 5. Positive Theorems, `#2662` Bridge, Negative Controls & Witnesses

- **Positive S4 contract (under `DL85CompilerBarrier cfg`):**
  - `k22_soundLaunch` (all `cfg`, including M2 `RosterDiscipline`),
  - `k22_drf` (zero `CountingEdge`s; cross-thread shared accesses ordered by `PO ; RoundEdge ; PO`),
  - `k22_noFault` (all `cfg`),
  - `k22_canComplete` & `k22_completes`,
  - `k22_implementsAll` against `K22LayoutPost` (exact `num_tokens_per_expert`,
    `num_tokens_per_rank`, `is_token_in_rank`, and frame preservation),
  - `k22_correct` (full 6-part bundle).
- **`#2613` / `#2662` (`#2600`) composition bridge:**
  - `LayoutParams.ofDispatchParams` / `LayoutParams.ofDispatchParamsDefault`,
  - `ofDispatchParams_specIsTokenInRank_eq` (`= P.tokenToRank s t d`),
  - `ofDispatchParams_specNumTokensPerRank_eq` (`= P.routeLen s d`),
  - `ofDispatchParams_specNumTokensPerExpert_eq`,
  - `k22_correct_for_dispatchParams` (ready to plug directly into `#2662` / `#2600` in place of its
    K22 hypothesis).
- **Four single-change DL-85 negative controls:**
  - `neg_k22_droppedExpertBarrier_not_drf` (`expertBarrier := false` → cross-thread `DataRace` on
    `tokens_per_expert_per_thread[1, 0]`),
  - `neg_k22_droppedExpertBarrier_wrong_output` (`expertBarrier := false` → complete execution with
    stale shared read yielding wrong `num_tokens_per_expert[0]`, `¬ ImplementsAll`),
  - `neg_k22_droppedRankBarrier_not_drf` (`rankBarrier := false` → cross-thread `DataRace` on
    `tokens_per_rank_per_thread[1, 0]`),
  - `neg_k22_droppedRankBarrier_wrong_output` (`rankBarrier := false` → complete execution with
    stale shared read yielding wrong `num_tokens_per_rank[0]`, `¬ ImplementsAll`).
- **Non-vacuity concrete witnesses:**
  - `k22Witness_spec_values`, `k22WitnessWithUnselected_spec_values` (exercises `-1` ignored and
    multiple experts on the same rank deduplicated in `is_token_in_rank` / `num_tokens_per_rank`),
  - `dl85CompilerBarrier_satisfiable`, `k22Witness_correct`, `k22Witness_negatives`,
  - `k22_twoRankFixture_default_correct` (instantiates `k22_correct_for_dispatchParams` on
    `#2613`'s `twoRankFixtureParams` with exact source constants `256 / 4 / 8`).

## 6. Trust Accounting & Live Verification

- Every public theorem in [GetDispatchLayoutContract.lean](GetDispatchLayoutContract.lean) is
  audited in-file with `#axiomsClean` (28 theorems checked; all footprints subset of standard
  `[propext, Quot.sound, Classical.choice]` or smaller) and
  `#guard_msgs in #print_trust_assumptions` (18 theorems checked; all print `none`).
- Zero new `CountingEdge` constructions, zero new axioms, zero staging imports, zero `sorry`,
  zero compiler warnings in `GetDispatchLayoutContract.lean`.
- **Build verification:**
  - `lake build bench.tilelang.deepep_v1.GetDispatchLayoutContract`: exit `0` (3423 jobs, 0 errors,
    0 warnings on `GetDispatchLayoutContract.lean`).
  - `lake build TileScaleDeepEPV1`: exit `0` (`Build completed successfully (3435 jobs).`).
- **Repository check scripts (all exit `0`):**
  - `python3 scripts/check_counting_edges.py`: `31 reviewed counting-edge constructions match the allowlist.`
  - `python3 scripts/check_forbidden_references.py`: passed.
  - `python3 scripts/check_docs.py`: `420 tracked Markdown documents: local file links checked. 13 documentation pages checked.`
  - `python3 scripts/check_frozen_base.py --main fork/main`: `[ok]` (`452 FrozenStatements.tsv`, `6411 FrozenDefinitions.tsv`, `0 new`).
  - `python3 scripts/check_test_sorry.py`: passed.
  - `python3 bench/tilelang/deepep_v1/check_sources.py`: `deepep_v1 Part 1 source check ok`.
- **Live scratch-copy RED mutation test:**
  - Mutated a scratch copy outside the repository tree at `k22Next` `.expRedLoad i acc`
    (line 1009, changing `let acc' := acc + readNatOpt vs` to `let acc' := acc`, dropping the
    per-thread shared-memory summand in the `DL:107` cross-thread expert reduction).
  - Running `lake env lean` on the mutated scratch copy exited with `rc = 1`, failing immediately
    in `k22SyncInv_step` at line `3512` (`expAcc` accumulator invariant cannot close) and
    cascading failures into `k22_implementsAll`, `k22_correct`,
    `k22_correct_for_dispatchParams`, `k22Witness_correct`, and
    `k22_twoRankFixture_default_correct`. The scratch copy was deleted after the test.
