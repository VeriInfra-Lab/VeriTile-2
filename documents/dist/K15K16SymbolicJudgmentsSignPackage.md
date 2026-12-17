# K15 / K16 Symbolic-Rank-Count Judgments Draft Sign Package (`#1940`)

> **Status:** Draft sign package checked against `fork/main` [`1a3604f58`](https://github.com/VeriInfra-Lab/VeriTile-2/commit/1a3604f5882ce2961ce3e7f3a030c7d8a9cbf664) (full SHA `1a3604f5882ce2961ce3e7f3a030c7d8a9cbf664`) and **stacked on Draft PR `#1882`** (head `ead7ed87b`, branch `agy/1814-k15-k16-symbolic-ranks`); this PR merges sequentially following `#1882`. Tracked `FrozenStatements.tsv`, `FrozenDefinitions.tsv`, `FrozenWitnesses.tsv`, `SourceTrust.tsv`, `SourceTrustPrints.tsv`, `scripts/check_source_trust.py`, `scripts/census/a8.tsv`, `scripts/check_a8_coverage.py`, and `documents/TargetLedger.md` are **untouched** by this branch (proposed K15/K16 ledger Notes text is carried in the PR body to avoid conflict with `#1882`).

### 要你看的地方

1. **基准与叠放关系**：本方案按 `fork/main` `1a3604f58` 核验并叠放于草案 PR `#1882`（`ead7ed87b`）之上（须在 `#1882` 合入后再合入）；在独立新模块 [FallbackBarrierNJudgments.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierNJudgments.lean) 中为 `#1882` 的符号秩数 `N ≥ 2` 启动项（`k15CursorLaunchN N w` 与 `k15TwoRoundLaunchN N w segs`）补齐四类判定：`DRF`、`¬ Fault`、`CanCompleteFromEveryPrefix` 与精确步数上界（`17 * N * N`、`33 * N * N`），与 [FrozenStatements.tsv](FrozenStatements.tsv) 中保持不变的 `N = 2` 已签行 `214–216` **并列**存放。
2. **决策 1（签署 8 条符号判定候选定理）**：请确认签署下文全部 **8 条**判定定理（单轮 4 条、两轮 4 条；按签署实际顺序紧接 `#1882` 所追加行之后的接下来 **8 个追加行**——在基线 `1a3604f58` 上 `FrozenStatements.tsv` 末尾为第 342 行、下一空行为第 343 行：若 `#1882` 方案 (b) 占 `343–350` 则本包为 **`351–358`**，若 `#1882` 方案 (a) 占 `343–348` 则本包为 **`349–356`**），其余精确长度/锐度见证与 `N = 2` 数值对照定理保持门禁检查、不入已签表。
3. **决策 2（账本状态与发现保持不变）**：确认 K15（`CO:184`）与 K16（`CO:172`）继续保持 `findings only`（`#1701` 选项 B、`#1737`）；T06 宿主机 `N` 字分配 bank-1 越界发现（`k15RoundN_bank1_oob_host_n`）以及 A3、A8（[PrimitiveSources.md](PrimitiveSources.md) I10）、D5、D8 与无浮点/无溢出边界（A13、DL-42 不适用）均保持不变。
4. **决策 3（两轮最小调用段前提）**：两轮步数上界 `k15TwoRoundLaunchN_step_bound` 不附加额外段前提；两轮 `¬ Fault` 与 `CanCompleteFromEveryPrefix` 复用 `#1882` 的 `segs.Total`；两轮 `DRF` 引入最小前提 `K15CallerSegmentsN.PhaseDisjoint`（调用段不读标志字、且同阶段不同通道不冲突；跨阶段 `pre → mid → post` 读写由两轮 K15 屏障的 `HB` 排序，无需额外限制）。
5. **精确步数上界与 `#1802` `N = 2` 对照**：通过精确燃料守恒证明，单轮任意运行步数 `≤ 17 * N * N`（每次完整运行恰达 `17 * N * N`）、两轮任意运行步数 `≤ 33 * N * N`（每次完整运行恰达 `33 * N * N`）；在 `N = 2` 时分别为 `68` 与 `132`，与 `#1802` 的 `k15_single_bound`（`68`）及 `k15_double_bound`（`132`）完全一致，并配有门禁检查的锐度见证与 `bound - 1` 形式反驳（含 `N = 3` 的 `153/152`、`297/296` 与 `N = 4` 的 `272/271`、`528/527`）。
6. **决策 4（A8 普查范围）**：请决定新签 8 行是否同步加入 `scripts/census/a8.tsv`（建议与 `#1882` 保持一致：**纳入**，在 `#1882` 基础上将 `K15,K16` 计数再 `+8`，并同步更新 `PrimitiveSources.md` 第 1653 行 A8 普查句及 `scripts/check_a8_coverage.py` 的 SHA-256；见第 7.6 节）。
7. **签署日表项更新与定义闭包**：本分支未改动任何受控表。8 条候选定理可达 `1,491` 条定义：复用 `fork/main` 既有定义 `1,455` 条且 **0 条既有定义变更**，相对 `fork/main` 新增 `36` 条，其中 `34` 条已在 `#1882` 闭包中，仅新增 **`2` 条**（`K15CallerSegmentsN.PhaseDisjoint` 及其构造子 `PhaseDisjoint.mk`）。
8. **公有客户端与声明表面核验**：全部 8 条候选定理均带 `#axiomsClean`、`#guard_msgs` 锁定的 `#print_trust_assumptions`（输出 `none`）和 `#stmtSurfaceSubset`；零 `open private` 的公有客户端 [Tutorial06FallbackBarrierNJudgments.lean](../../tests/lean/dist/Tutorial06FallbackBarrierNJudgments.lean) 在 `N = 3`、`N = 4`、`N = 2` 构造非空完整运行见证与 `bound - 1` 反驳，并通过 9 组活体 RED 变异审计。

---

## For the owner

This draft sign package is stacked on Draft PR `#1882` (`ead7ed87b`) and proposes eight symbolic-rank-count (`N : Nat`, `hN : 2 ≤ N`) K15/K16 judgment theorems in [FallbackBarrierNJudgments.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierNJudgments.lean), lifting `DRF`, fault freedom (`¬ Fault`), prefix completion (`CanCompleteFromEveryPrefix`), and exact step bounds (`17 * N * N` and `33 * N * N`) onto `#1882`'s symbolic-`N` launches (`k15CursorLaunchN N w` and `k15TwoRoundLaunchN N w segs`) under the documented `2N`-word zero-initialized flag precondition (`FlagsInitZeroN N init`). These rows sit **beside** the unchanged signed fixed-configuration (`N = 2`) rows in [FrozenStatements.tsv](FrozenStatements.tsv) (`214–216`) and beside `#1882`'s symbolic-`N` `SoundLaunch` / `barrier_hb` / `completes` rows in `FallbackBarrierN.lean`. None of `#1882`'s modules, `FallbackBarrier.lean`, `K15CursorLaunch.lean`, or `OtherStepBounds.lean` are modified.

### What stays unchanged

- **Ledger status (`findings only`, `#1701` option B, `#1737`):** K15 (`barrier_all_intra_node_non_atomic_block`, `CO:184`, [TargetLedger.md](../TargetLedger.md) line 131) and K16 (`_barrier_all_intra_node_non_atomic_once_block`, `CO:172`, [TargetLedger.md](../TargetLedger.md) line 132) remain `findings only`.
- **Hardware-atomicity, source-reading, and non-FP boundaries (`registry:A3`, `registry:A8`, `decision:D5`, `decision:D8`, `A13`, `DL-42`):** The model reads K15's system-scope flag accesses as atomic between GPUs (which holds on a platform only under A8, [PrimitiveSources.md](PrimitiveSources.md) I10), wait conditions under A3, release/acquire ordering under D5, and CTA block barrier synchronization under D8. A8 is not a premise of these theorems (`#print_trust_assumptions` prints `none` for all eight candidate theorems, all eight gate-checked companion theorems, and all client theorems, pinned with `#guard_msgs`). On a platform without native P2P atomics (the fallback path that launches K15 in tutorial 06), these theorems do not establish correctness of the tutorial 06 fallback configuration. K15/K16 operate exclusively on integer signal/flag words: there is no floating-point or rounding claim (`A13` / `DL-42` do not apply), and no counter-overflow claim.
- **Unrepaired T06 host `N`-word allocation finding (`T06:223`, `CO:238-243`):** The shipped T06 host allocates `N` int32 flag words per rank while K15's two K16 banks access `2 * N` words (`[0, N)` then `[N, 2 * N)`). `#1882`'s `k15RoundN_bank1_oob_host_n` proves both bank-1 accesses fail `Fallback.checkedWord N` for every `N ≥ 2`; this finding remains intact.

### Relation to signed `N = 2` rows and `#1802` step bounds (`68` / `132`)

- **Separate symbolic-`N` launch terms:** As documented in `#1882`, `k15CursorLaunchN N w : Launch (K15StateN N)` and `k15TwoRoundLaunchN N w segs : Launch (K15TwoRoundStateN N)` are separate Lean terms from the fixed `N = 2` `k15CursorLaunch w` and `k15TwoRoundLaunch w segs` (and `K15StateN 2` / `K15TwoRoundStateN 2` are not definitionally equal to `K15State` / `K15TwoRoundState`). These symbolic-`N` rows sit beside rows `214–216` and beside `#1802`'s fixed-`N = 2` step bounds (`k15_single_bound`, `k15_double_bound` in [OtherStepBounds.lean](../../bench/dist/tutorials/T06/Proofs/OtherStepBounds.lean)).
- **Exact numerical match at `N = 2`:** Every complete run of `k15CursorLaunchN N w` executes `8` waves of `(1 segment + 1 singleton fire)` plus `1` exit segment per lane across `N * N` lanes, giving exact length `17 * N * N`; at `N = 2`, `17 * 2 * 2 = 68` (`k15CursorLaunchN_step_bound_at_2`), matching `#1802`'s `k15_single_bound` (`68`) with identical actor/cut granularity. Every complete run of `k15TwoRoundLaunchN N w segs` executes `16` waves of `(1 segment + 1 singleton fire)` (with `preSeg` and `midSeg` fused into waves `0` and `8`) plus `1` exit `postSeg` segment per lane, giving exact length `33 * N * N`; at `N = 2`, `33 * 2 * 2 = 132` (`k15TwoRoundLaunchN_step_bound_at_2`), matching `#1802`'s `k15_double_bound` (`132`).
- **Exactness and sharpness (gate-checked, unsigned):** Both step bounds are exact on every complete run (`k15CursorLaunchN_complete_length`, `k15TwoRoundLaunchN_complete_length`), attained by an explicit completing run for every `N ≥ 2` (`k15CursorLaunchN_step_bound_attained`, `k15TwoRoundLaunchN_step_bound_attained`), and formally refuted at `bound - 1` for every `N ≥ 2` (`k15CursorLaunchN_step_bound_sharp`, `k15TwoRoundLaunchN_step_bound_sharp`) as well as concretely at `N = 3` (`152`, `296`) and `N = 4` (`271`, `527`) in [Tutorial06FallbackBarrierNJudgments.lean](../../tests/lean/dist/Tutorial06FallbackBarrierNJudgments.lean).

### Scope and side conditions

- **Geometry, quoted kernel, and initial flags:** Same as `#1882` — arbitrary symbolic rank count `N : Nat` with `hN : 2 ≤ N`, single node (`local_rank = rank`, `local_world_size = N`), one CTA per rank (`gridRank = 1`), `N` active thread lanes per CTA (`threadCount := N`), `reach := .ownRank`, arbitrary `w : CellWrites`, direct execution of unrepaired pinned quoted `k15Body "flag" r r N target` via staging `agentProgramLocal`, and `FlagsInitZeroN N init` (all `2 * N` flag words on every rank start at `0`). The model does not bound `N` by the GPU count of one node; GPU runs use fixed sizes. The model does not enforce buffer allocation extents during execution, so K15's documented `2N`-word precondition appears in these execution theorems as the `2 * N` zero-initialized flag cells.
- **Minimal two-round caller-segment preconditions:**
  - `k15TwoRoundLaunchN_step_bound`: arbitrary `segs : K15CallerSegmentsN N` (no extra segment hypothesis, matching `#1802`'s `k15_double_bound`).
  - `k15TwoRoundLaunchN_no_fault` and `k15TwoRoundLaunchN_can_complete_from_every_prefix`: `htot : segs.Total` (reused from `#1882`: every caller segment succeeds and accesses only accessible addresses, preventing stuck `.ready` caller segments). Deadlock-freedom at the minimum-progress lane in `k15TwoRoundLaunchN_can_complete_from_every_prefix` follows from K15's bank-1 non-overtaking ordering across rounds (`ld1r1Order`, `ld0r2Order`).
  - `k15TwoRoundLaunchN_drf`: `hpd : segs.PhaseDisjoint` (caller segments do not read `flagAddrN r' k` — complementing `K15CallerSegmentsN`'s write-exclusion fields — and distinct lanes' caller segments within the same phase `pre`, `mid`, or `post` do not conflict on any cell). Cross-phase accesses (`pre` → `mid` → `post`, as in concrete `payloadSegsN N`) are permitted and ordered by K15's two barriers via `HB`, proved on every reachable prefix (including unfinished prefixes).

### Decisions for the owner

1. **Candidate set to sign:** Confirm signing all **8** judgment theorems in `FallbackBarrierNJudgments.lean` at the **next 8 append lines after `#1882`'s rows at signing** (on `1a3604f58`, where `FrozenStatements.tsv` ends at line 342 and the next free line is 343: lines **`351–358`** if `#1882` option (b) signs first at `343–350`, or **`349–356`** under `#1882` option (a) at `343–348`). Keep the eight sharpness/exactness/`N = 2` comparison companion theorems gate-checked and unsigned.
2. **Ledger status:** Confirm K15 and K16 remain `findings only` (`#1701` option B, `#1737`), with the proposed ledger Notes text in the PR body.
3. **A8 census (`scripts/census/a8.tsv`, `documents/dist/PrimitiveSources.md`, `scripts/check_a8_coverage.py`):** Decide whether the 8 new signed rows join the A8 applicability census alongside `#1882`'s rows (recommended: include them, raising `K15,K16` by `+8` and updating the A8 applicability sentence and its SHA-256; see §7.6).

---

## Candidate declaration statements

Module: `bench.dist.tutorials.T06.Proofs.FallbackBarrierNJudgments` ([FallbackBarrierNJudgments.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierNJudgments.lean)).
Builds directly on `#1882`'s `FallbackBarrierN` modules without modifying them. All eight candidate declarations carry `#axiomsClean`, `#guard_msgs`-pinned `#print_trust_assumptions` (`none`), and `#stmtSurfaceSubset`.

### 1. `k15CursorLaunchN_drf`

```lean
theorem k15CursorLaunchN_drf (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    DRF (k15CursorLaunchN N w) init
```

### 2. `k15CursorLaunchN_no_fault`

```lean
theorem k15CursorLaunchN_no_fault (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15StateN N))
    (hrun : Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final) :
    ¬ Fault (k15CursorLaunchN N w) final
```

### 3. `k15CursorLaunchN_can_complete_from_every_prefix`

```lean
theorem k15CursorLaunchN_can_complete_from_every_prefix (N : Nat) (hN : 2 ≤ N)
    (w : CellWrites) (init : DistState) (hzero : FlagsInitZeroN N init) :
    CanCompleteFromEveryPrefix (k15CursorLaunchN N w) init
```

### 4. `k15CursorLaunchN_step_bound`

```lean
theorem k15CursorLaunchN_step_bound (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15StateN N))
    (hrun : Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final) :
    sched.length ≤ 17 * N * N
```

### 5. `k15TwoRoundLaunchN_drf`

```lean
theorem k15TwoRoundLaunchN_drf (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (hpd : segs.PhaseDisjoint)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    DRF (k15TwoRoundLaunchN N w segs) init
```

### 6. `k15TwoRoundLaunchN_no_fault`

```lean
theorem k15TwoRoundLaunchN_no_fault (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (htot : segs.Total)
    (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15TwoRoundStateN N))
    (hrun : Run (k15TwoRoundLaunchN N w segs)
      ((k15TwoRoundLaunchN N w segs).initial init) sched final) :
    ¬ Fault (k15TwoRoundLaunchN N w segs) final
```

### 7. `k15TwoRoundLaunchN_can_complete_from_every_prefix`

```lean
theorem k15TwoRoundLaunchN_can_complete_from_every_prefix (N : Nat) (hN : 2 ≤ N)
    (w : CellWrites) (segs : K15CallerSegmentsN N) (htot : segs.Total)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    CanCompleteFromEveryPrefix (k15TwoRoundLaunchN N w segs) init
```

### 8. `k15TwoRoundLaunchN_step_bound`

```lean
theorem k15TwoRoundLaunchN_step_bound (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15TwoRoundStateN N))
    (hrun : Run (k15TwoRoundLaunchN N w segs)
      ((k15TwoRoundLaunchN N w segs).initial init) sched final) :
    sched.length ≤ 33 * N * N
```

---

## Candidate SHA-256 fingerprints and definition closure

Computed read-only via [check_frozen_statements.py](../../scripts/check_frozen_statements.py) (`elaborate` + standalone `--tsv` / `--definitions`, `--jobs 1`) against `fork/main` `1a3604f58` on temporary copies outside the repository (all 8 fingerprints unchanged from `2a4b7a91e`). Tracked tables on `1a3604f58` remain untouched (`check_frozen_base.py --main fork/main`: `334` statement rows, `0` new; `5,455` definition rows, `0` new):

- [FrozenStatements.tsv](FrozenStatements.tsv): `342` lines (`334` signed rows, last line `342`, next free line `343`).
- [FrozenDefinitions.tsv](FrozenDefinitions.tsv): `5,458` lines (`5,455` recorded definitions).
- [FrozenWitnesses.tsv](FrozenWitnesses.tsv): `339` lines (`334` witness rows).
- [SourceTrustPrints.tsv](SourceTrustPrints.tsv): `142` lines (`140` signed distributed clients, ending at stable ID `342`).
- [a8.tsv](../../scripts/census/a8.tsv): `34` lines (`33` A8-covered signed statements).

Proposed rows are the **next 8 append lines after `#1882`'s rows at signing** (forecast on `1a3604f58`: `351–358` if `#1882` option (b) signs first at `343–350`, or `349–356` under `#1882` option (a) at `343–348`; exact IDs are assigned by actual append order at sign-day).

| Proposed append slot (after `#1882`; `351–358` / `349–356` forecast on `1a3604f58`) | Declaration (`VeriTile.Bench.T06.Proofs.FallbackBarrierN.*`) | Candidate SHA-256 | `#axiomsClean` | `#print_trust_assumptions` (`#guard_msgs`) | `#stmtSurfaceSubset` |
|---|---|---|---|---|---|
| `+1` (`351` / `349`) | `k15CursorLaunchN_drf` | `9ea5fc9fe41be1c5ee900ca47326e17c4405435251727788651d1cd74c202174` | standard base only | `none` | pass |
| `+2` (`352` / `350`) | `k15CursorLaunchN_no_fault` | `8f03be263d944bff7583e8855aaee15cb988297809c6b26688c7f73db1c005ad` | standard base only | `none` | pass |
| `+3` (`353` / `351`) | `k15CursorLaunchN_can_complete_from_every_prefix` | `2d6a0c69ff34526cdc729dc49c69373fb746eaca995bbfd2a76df0a7033296e5` | standard base only | `none` | pass |
| `+4` (`354` / `352`) | `k15CursorLaunchN_step_bound` | `46703bcc40af7892c83f52165156785211d3bd4cd7902a493298e8e00912cd97` | standard base only | `none` | pass |
| `+5` (`355` / `353`) | `k15TwoRoundLaunchN_drf` | `7c20806214e5804915d11285fed271743354290e533d94e52c9732839aed8444` | standard base only | `none` | pass |
| `+6` (`356` / `354`) | `k15TwoRoundLaunchN_no_fault` | `aa7dc16bbe1773030886a79cdc4bacab96c48d9e3c0d7b5c1141002f4adfe3c9` | standard base only | `none` | pass |
| `+7` (`357` / `355`) | `k15TwoRoundLaunchN_can_complete_from_every_prefix` | `4e9fa510861c4551497a1f8d513677505340f7dfa3276e30b8c3affc30115427` | standard base only | `none` | pass |
| `+8` (`358` / `356`) | `k15TwoRoundLaunchN_step_bound` | `f44727ceb8d9735d133264a2ba6130aeaf766eda142e2842986dc73924684e98` | standard base only | `none` | pass |

- **Standalone check result (candidate-only temp copy):** `[ok] 8 frozen statement(s) and 1491 definition(s) under them match their recorded fingerprints` (`--jobs 1`, exit 0). Against tracked `FrozenDefinitions.tsv` on `1a3604f58` (`5,455` defs): `1,455` existing definitions reused with identical SHA-256 digests; **`0` existing definitions changed**; `36` new definitions relative to `fork/main`, of which `34` are shared with `#1882`'s `FallbackBarrierN` closure and only **`2`** are new beyond `#1882` (`VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN.PhaseDisjoint` and `VeriTile.Bench.T06.Proofs.FallbackBarrierN.K15CallerSegmentsN.PhaseDisjoint.mk`).
- **`#stmtSurfaceSubset` check:** all 8 candidate rows carry `#stmtSurfaceSubset` (`⊆ allowlist ✓`) and pass `scripts/check_bench_dist_stmt_surface_subset.py` (`0` errors).
- **Witness check (candidate-only temporary copy):** `scripts/check_frozen_witnesses.py` verifies all 8 candidate rows against `Tutorial06FallbackBarrierNJudgments.lean` (`0` errors; zero unapproved `Prop` premises, zero `sorryAx`).

---

## Non-vacuous public client evidence

Public client module: [Tutorial06FallbackBarrierNJudgments.lean](../../tests/lean/dist/Tutorial06FallbackBarrierNJudgments.lean) (zero `open private`, verified by `scripts/check_test_sorry.py --compiled` and `--sources`).

- **Concrete `PhaseDisjoint` witness:** `payloadSegsN_phaseDisjoint` proves `#1882`'s concrete non-flag payload caller segments (`payloadSegsN N`: `pre` writes `payload1N`, `mid` reads peer `payload1N` and writes `payload2N`, `post` reads peer `payload2N`) satisfy `K15CallerSegmentsN.PhaseDisjoint` for every `N`, exercising cross-phase synchronization through both barriers with zero data race.
- **Concrete instances with completed run witnesses and formal `bound - 1` refutations:**
  - **`N = 3`** (`k15N_oneRound_judgments_N3`, `k15N_oneRound_sharp_N3`, `k15N_twoRound_judgments_N3`, `k15N_twoRound_sharp_N3`): `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Safe`, exact completed runs at `153` and `297` steps, and formal refutations of `152` and `296`.
  - **`N = 4`** (`k15N_oneRound_judgments_N4`, `k15N_oneRound_sharp_N4`, `k15N_twoRound_judgments_N4`, `k15N_twoRound_sharp_N4`): `DRF`, `¬ Fault`, `CanCompleteFromEveryPrefix`, `Safe`, exact completed runs at `272` and `528` steps, and formal refutations of `271` and `527`.
  - **`N = 2`** (`k15N_oneRound_judgments_N2`, `k15N_twoRound_judgments_N2`, `k15N_step_bounds_N2_match_1802`): standalone `N = 2` concrete instances attaining `68` and `132` (matching `#1802`'s `k15_single_bound` and `k15_double_bound`, refuted at `67` and `131`).
- Every client theorem and all eight candidate theorems pass `#axiomsClean` (`⊆ standard base`) and have `#print_trust_assumptions` (`none`) pinned with `#guard_msgs`.

---

## §7. Proposed sign-day table updates (coordinator on signing)

All entries below are **proposals only**; none of these tracked tables or check scripts are modified on this Draft branch. Replace `<date>` with the sign date and use the next 8 actual append lines of `FrozenStatements.tsv` directly after `#1882`'s rows at sign-day (forecast on `1a3604f58`: `351–358` under `#1882` opt. (b), or `349–356` under `#1882` opt. (a)).

### 7.1 `documents/dist/FrozenStatements.tsv` and `documents/dist/FrozenDefinitions.tsv`

- **`FrozenStatements.tsv`:** Append the 8 candidate rows with module `bench.dist.tutorials.T06.Proofs.FallbackBarrierNJudgments`, the SHA-256 fingerprints in the table above, and the proposed row comments below (carrying `#1882`'s model scope limits, K15/K16 `findings only` status, A3/A8/D5/D8 boundaries, and explicit attribution of sharpness to the gate-checked, unsigned companion theorems):
  - `k15CursorLaunchN_drf`, `k15CursorLaunchN_no_fault`, `k15CursorLaunchN_can_complete_from_every_prefix`:
    `<date>, K15/K16 symbolic-N judgments (#1940, stacked on #1882/#1814), separate symbolic-N (N ≥ 2) single-round cursor launch k15CursorLaunchN N w (1 CTA/rank, N active lanes/CTA, single node, ownRank, staging agentProgramLocal) executing unrepaired pinned quoted k15Body under K15's documented 2N-word flag precondition (FlagsInitZeroN N init; model does not check buffer extent); sits beside unchanged signed N = 2 rows 214–216; K15/K16 remain findings only (#1701 option B, #1737), unrepaired T06 host N-word bank-1 OOB finding intact; A3 wait, A8 peer-atomic boundary (PrimitiveSources I10; not a theorem premise, trust print none), D5 release/acquire, D8 CTA barrier; integer flag words only, no FP or overflow claim.`
  - `k15CursorLaunchN_step_bound`:
    `<date>, K15/K16 symbolic-N step bound (#1940, #1786, stacked on #1882/#1814), separate symbolic-N (N ≥ 2) single-round cursor launch k15CursorLaunchN N w under FlagsInitZeroN N init (same scope limits as k15CursorLaunchN_drf; K15/K16 remain findings only, host N-word OOB finding intact, A3/A8/D5/D8 boundaries, trust print none, integer words only): every run has length ≤ 17 * N * N (68 at N = 2, numerically equal to the unsigned #1802 k15_single_bound on the separate N = 2 launch); sharpness by the gate-checked, unsigned k15CursorLaunchN_complete_length, k15CursorLaunchN_step_bound_attained, and k15CursorLaunchN_step_bound_sharp.`
  - `k15TwoRoundLaunchN_drf`:
    `<date>, K15/K16 symbolic-N two-round DRF (#1940, stacked on #1882/#1814), separate symbolic-N (N ≥ 2) two-round sequential cursor launch k15TwoRoundLaunchN N w segs (same scope limits as #1882; K15/K16 remain findings only, host N-word OOB finding intact, A3/A8/D5/D8 boundaries, trust print none, integer words only) under FlagsInitZeroN N init and segs.PhaseDisjoint (caller segments do not read flag words and distinct lanes within each phase pre/mid/post do not conflict; cross-phase accesses ordered by K15's two barriers on every reachable prefix).`
  - `k15TwoRoundLaunchN_no_fault`, `k15TwoRoundLaunchN_can_complete_from_every_prefix`:
    `<date>, K15/K16 symbolic-N two-round judgments (#1940, stacked on #1882/#1814), separate symbolic-N (N ≥ 2) two-round sequential cursor launch k15TwoRoundLaunchN N w segs (same scope limits as #1882; K15/K16 remain findings only, host N-word OOB finding intact, A3/A8/D5/D8 boundaries, trust print none, integer words only) under FlagsInitZeroN N init and segs.Total.`
  - `k15TwoRoundLaunchN_step_bound`:
    `<date>, K15/K16 symbolic-N two-round step bound (#1940, #1786, stacked on #1882/#1814), separate symbolic-N (N ≥ 2) two-round sequential cursor launch k15TwoRoundLaunchN N w segs under FlagsInitZeroN N init (arbitrary segs : K15CallerSegmentsN N; same scope limits as #1882; K15/K16 remain findings only, host N-word OOB finding intact, A3/A8/D5/D8 boundaries, trust print none, integer words only): every run has length ≤ 33 * N * N (132 at N = 2, numerically equal to the unsigned #1802 k15_double_bound on the separate N = 2 launch); sharpness by the gate-checked, unsigned k15TwoRoundLaunchN_complete_length, k15TwoRoundLaunchN_step_bound_attained, and k15TwoRoundLaunchN_step_bound_sharp.`
- **`FrozenDefinitions.tsv`:** Add the `2` newly covered definitions beyond `#1882` (`K15CallerSegmentsN.PhaseDisjoint` and `K15CallerSegmentsN.PhaseDisjoint.mk`; `36` relative to `1a3604f58` alone) produced by `check_frozen_statements.elaborate`; leave all `1,455` shared entries from `1a3604f58` unchanged (`0` changed).

### 7.2 `documents/dist/FrozenWitnesses.tsv`

Append all 8 rows:

```tsv
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_drf	VeriTile.Tests.Tutorial06FallbackBarrierNJudgments.k15N_oneRound_judgments_N4	tests.lean.dist.Tutorial06FallbackBarrierNJudgments	Symbolic-N single-round K15 cursor launch DRF instantiated concretely at N = 4 (with standalone instances also at N = 3 and N = 2): DRF, Safe, and race-free completed run from k15ZeroInitN 4 attaining 272 steps.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_no_fault	VeriTile.Tests.Tutorial06FallbackBarrierNJudgments.k15N_oneRound_judgments_N4	tests.lean.dist.Tutorial06FallbackBarrierNJudgments	Same concrete N = 4 single-round instance (and N = 3, N = 2): fault freedom on every reachable configuration and on an explicit completed run from k15ZeroInitN 4.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_can_complete_from_every_prefix	VeriTile.Tests.Tutorial06FallbackBarrierNJudgments.k15N_oneRound_judgments_N4	tests.lean.dist.Tutorial06FallbackBarrierNJudgments	Same concrete N = 4 single-round instance (and N = 3, N = 2): CanCompleteFromEveryPrefix from k15ZeroInitN 4 with explicit completing run witness.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_step_bound	VeriTile.Tests.Tutorial06FallbackBarrierNJudgments.k15N_oneRound_judgments_N4	tests.lean.dist.Tutorial06FallbackBarrierNJudgments	Same concrete N = 4 single-round instance (and N = 3 at 153/152, N = 2 at 68/67): universal bound 272 steps, exact attainment at 272, and formal refutation of 271.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_drf	VeriTile.Tests.Tutorial06FallbackBarrierNJudgments.k15N_twoRound_judgments_N4	tests.lean.dist.Tutorial06FallbackBarrierNJudgments	Symbolic-N two-round sequential K15 cursor launch DRF with concrete PhaseDisjoint payload segments payloadSegsN 4 instantiated at N = 4 (and N = 3, N = 2): DRF, Safe, and race-free completed run attaining 528 steps.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_no_fault	VeriTile.Tests.Tutorial06FallbackBarrierNJudgments.k15N_twoRound_judgments_N4	tests.lean.dist.Tutorial06FallbackBarrierNJudgments	Same concrete N = 4 two-round instance (and N = 3, N = 2): fault freedom on every reachable configuration for total payloadSegsN 4 from k15ZeroInitN 4.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_can_complete_from_every_prefix	VeriTile.Tests.Tutorial06FallbackBarrierNJudgments.k15N_twoRound_judgments_N4	tests.lean.dist.Tutorial06FallbackBarrierNJudgments	Same concrete N = 4 two-round instance (and N = 3, N = 2): CanCompleteFromEveryPrefix for total payloadSegsN 4 from k15ZeroInitN 4.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_step_bound	VeriTile.Tests.Tutorial06FallbackBarrierNJudgments.k15N_twoRound_judgments_N4	tests.lean.dist.Tutorial06FallbackBarrierNJudgments	Same concrete N = 4 two-round instance (and N = 3 at 297/296, N = 2 at 132/131): universal bound 528 steps, exact attainment at 528, and formal refutation of 527.
```

### 7.3 `documents/dist/SourceTrust.tsv`

Proposed sign-day update on lines 18–19 ([SourceTrust.tsv](SourceTrust.tsv), where K15/K16 `signed_ids` on `1a3604f58` is `214-216`): append the 8 new signed IDs `<K15J_1>-<K15J_8>` (the next 8 append lines immediately after `#1882`'s last row `<K15_8>` under `#1882` opt. (b) or `<K15_6>` under opt. (a); forecast `351–358` / `349–356` on `1a3604f58`) to `signed_ids` on both K15 and K16. Keep `in_trust_print` (`-`), `in_text_only` (`registry:A3,registry:A8,decision:D5,decision:D8`), and `contrast_only` (`-`) unchanged.

### 7.4 `documents/dist/SourceTrustPrints.tsv`

Append the 8 rows to [SourceTrustPrints.tsv](SourceTrustPrints.tsv) with leading stable IDs `<K15J_1>..<K15J_8>` equal to the next 8 append lines in `FrozenStatements.tsv` immediately after `#1882`'s last row (`<K15_8>` under `#1882` opt. (b) or `<K15_6>` under opt. (a); forecast `351–358` / `349–356` on `1a3604f58`):

```tsv
<K15J_1>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_drf	none
<K15J_2>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_no_fault	none
<K15J_3>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_can_complete_from_every_prefix	none
<K15J_4>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_step_bound	none
<K15J_5>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_drf	none
<K15J_6>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_no_fault	none
<K15J_7>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_can_complete_from_every_prefix	none
<K15J_8>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_step_bound	none
```

### 7.5 `scripts/check_source_trust.py` and `documents/generated/SourceTrust.md`

- On `1a3604f58`, [check_source_trust.py](../../scripts/check_source_trust.py) pins `140` signed distributed clients (`len(prints) != 140`).
- Proposed sign-day update: bump the expected client count to `140 + (#1882's rows) + 8` (`156` under `#1882`(b) or `154` under `#1882`(a), accounting for any intervening signed clients); replay trust prints with `--probe` / `--prints`; and regenerate [SourceTrust.md](../generated/SourceTrust.md) via `python3 scripts/check_source_trust.py --write`.

### 7.6 A8 census (`scripts/census/a8.tsv`, `documents/dist/PrimitiveSources.md`, `scripts/check_a8_coverage.py`)

**Owner decision:** decide whether the 8 new `FallbackBarrierNJudgments` rows join the A8 applicability census alongside `#1882`'s rows.

- **Recommended — include all 8 new rows in the A8 census:**
  1. **`scripts/census/a8.tsv`:** Append all 8 rows with `ledger_rows = K15,K16` and `kernel_labels = K15,K16`:
     ```tsv
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_drf	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_no_fault	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_can_complete_from_every_prefix	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_step_bound	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_drf	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_no_fault	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_can_complete_from_every_prefix	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_step_bound	K15,K16	K15,K16
     ```
  2. **`documents/dist/PrimitiveSources.md` §7 A8 `Affected kernels` (line 1653):** Relative to `1a3604f58` (`33` signed statements, SHA-256 `b56422ab5f21b5469c3bd481ad978e63ed816f78e398c7a8eba6f93ad6839b60`, unchanged since `2a4b7a91e`), update the census sentence to:
     - **Combined with `#1882` opt. (b) (`49` signed statements on `1a3604f58`, `K15,K16 = 19`):** `"The 49 signed statements listed by name..."` with ``the three statements of `T06.Proofs.FallbackBarrier`, the eight statements of `T06.Proofs.FallbackBarrierN`, and the eight statements of `T06.Proofs.FallbackBarrierNJudgments` `` (sentence SHA-256 `f0086aadc9ae187c2d0cbe2e1e04a459c729575ac0da23462b0fc83ce3d8cfd8`); or
     - **Combined with `#1882` opt. (a) (`47` signed statements on `1a3604f58`, `K15,K16 = 17`):** `"The 47 signed statements listed by name..."` with ``the three statements of `T06.Proofs.FallbackBarrier`, the six whole-launch statements of `T06.Proofs.FallbackBarrierN`, and the eight statements of `T06.Proofs.FallbackBarrierNJudgments` `` (sentence SHA-256 `5263e1bdf3d82ff3c2bb04694f21f487567f0b95f67fc2f31c3ec8ce5af9064c`).
  3. **`scripts/check_a8_coverage.py`:** Update `GROUPS["K15,K16"]` from `(3, {"K15", "K16"})` to `(19, {"K15", "K16"})` (with `#1882` opt. (b)) or `(17, {"K15", "K16"})` (with `#1882` opt. (a)), along with `APPLICABILITY_SHA256`, partition prefix, and count messages (recomputing if intervening A8 rows land).
- **Alternative (exclude from `a8.tsv`):** Leave `scripts/census/a8.tsv`, `PrimitiveSources.md`, and `scripts/check_a8_coverage.py` unchanged; `scripts/check_a8_coverage.py` passes either way because K15 and K16 ledger rows name A8.

---

## Live RED mutation audit

Every candidate theorem family (all 8 candidate theorems in `FallbackBarrierNJudgments.lean`, plus the `N = 3` sharpness assertion in `Tutorial06FallbackBarrierNJudgments.lean`) was mutated live, checked with `lake env lean` (all 9 exited `1`), and cleanly reverted:

| Mutation | Target | Exit | Observed Lean error |
|---|---|---|---|
| `M1` | `k15CursorLaunchN_step_bound` (tighten `17 * N * N` to `17 * N * N - 1`) | `1` | `FallbackBarrierNJudgments.lean:363:2: error: omega could not prove the goal:` |
| `M2` | `k15TwoRoundLaunchN_step_bound` (tighten `33 * N * N` to `33 * N * N - 1`) | `1` | `FallbackBarrierNJudgments.lean:442:2: error: omega could not prove the goal:` |
| `M3` | `k15CursorLaunchN_drf` (negate `DRF` to `¬ DRF`) | `1` | `FallbackBarrierNJudgments.lean:1021:14: error: Tactic introN failed: There are no additional binders or let bindings in the goal to introduce` |
| `M4` | `k15TwoRoundLaunchN_drf` (drop `hpd : segs.PhaseDisjoint` premise) | `1` | `FallbackBarrierNJudgments.lean:1845:0: error: ...k15TwoRoundLaunchN_drf: DISALLOWED axioms [sorryAx]` (unknown `hpd`) |
| `M5` | `k15CursorLaunchN_no_fault` (flip `¬ Fault` to `Fault`) | `1` | `FallbackBarrierNJudgments.lean:585:9: error: Tactic introN failed: There are no additional binders or let bindings in the goal to introduce` |
| `M6` | `k15TwoRoundLaunchN_no_fault` (drop `htot : segs.Total` premise) | `1` | `FallbackBarrierNJudgments.lean:1846:0: error: ...k15TwoRoundLaunchN_no_fault: DISALLOWED axioms [sorryAx]` (unknown `htot`) |
| `M7` | `k15CursorLaunchN_can_complete_from_every_prefix` (negate `CanCompleteFromEveryPrefix`) | `1` | `FallbackBarrierNJudgments.lean:751:2: error: Type mismatch` |
| `M8` | `k15TwoRoundLaunchN_can_complete_from_every_prefix` (drop `htot : segs.Total` premise) | `1` | `FallbackBarrierNJudgments.lean:1847:0: error: ...k15TwoRoundLaunchN_can_complete_from_every_prefix: DISALLOWED axioms [sorryAx]` (unknown `htot`) |
| `M9` | `k15N_oneRound_sharp_N3` in client (strengthen refutation `152` to `153`) | `1` | `Tutorial06FallbackBarrierNJudgments.lean:199:2: error: Type mismatch` |
