# K15 / K16 Symbolic-Rank-Count Draft Sign Package (`#1814`)

> **Status:** Draft sign package prepared on `fork/main` [`1a3604f58`](https://github.com/VeriInfra-Lab/VeriTile-2/commit/1a3604f5882ce2961ce3e7f3a030c7d8a9cbf664) (full SHA `1a3604f5882ce2961ce3e7f3a030c7d8a9cbf664`), reflecting pre-review items F1–F5 on PR `#1882`. Tracked `FrozenStatements.tsv`, `FrozenDefinitions.tsv`, `FrozenWitnesses.tsv`, `SourceTrust.tsv`, `SourceTrustPrints.tsv`, `scripts/check_source_trust.py`, `scripts/census/a8.tsv`, and `scripts/check_a8_coverage.py` are **untouched** by this branch; unsigned K15/K16 notes sit beside the signed `N = 2` rows in [TargetLedger.md](../TargetLedger.md).

### 要你看的地方

1. **基准与范围**：本方案基于 `fork/main` `1a3604f58`，在 [FallbackBarrierN.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierN.lean) 中提出针对任意符号秩数 `N ≥ 2` 的 K15/K16 整启动定理，与 [FrozenStatements.tsv](FrozenStatements.tsv) 中保持不变的 `N = 2` 已签行 `214–216` **并列**存放。
2. **决策 1（签署候选集合与行号）**：请确认签署 **方案 (b) 全部 8 条**（含符号 `2N` 越界/合规两条发现定理；签署时按实际追加顺序占用 `FrozenStatements.tsv` 接下来的 8 行 `<K15_1>..<K15_8>`，若在 `1a3604f58` 上紧接着签署则预测为 `343–350`）还是 **方案 (a) 6 条整启动定理**（占用接下来的 6 行 `<K15_1>..<K15_6>`，若紧接着签署则预测为 `343–348`，将 2 条越界/合规发现定理保持门禁检查）。实际行号一律以签署时追加行为准。
3. **决策 2（账本状态保持不变）**：确认 K15（`CO:184`）与 K16（`CO:172`）在 [TargetLedger.md](../TargetLedger.md) 中继续保持 `findings only`（沿用 `#1701` 选项 B 与 `#1737` 决议），硬件原子性边界 A8（[PrimitiveSources.md](PrimitiveSources.md) I10）及未修复的 T06 宿主机 `N` 字分配 bank-1 越界发现均不变。
4. **决策 3（A8 普查范围）**：请决定新签行是否纳入 `scripts/census/a8.tsv`（预审提出并核验的建议：**纳入**，将 `K15,K16` 计数由 `3` 更新为 `11`（方案 b）或 `9`（方案 a），并同步更新 `PrimitiveSources.md` 第 1653 行 A8 普查句及其在 `scripts/check_a8_coverage.py` 中的 SHA-256；若不纳入，因 K15 账本行已具名 A8，脚本仍可通过但普查不再覆盖全部 K15/K16 已签行）。
5. **`N = 2` 独立启动项说明（无形式蕴含）**：`k15CursorLaunchN N w` 与 `k15TwoRoundLaunchN N w segs` 是独立于已签 `k15CursorLaunch w` / `k15TwoRoundLaunch w segs` 的 Lean 项，状态类型不同（`K15StateN 2` 与 `K15State`、`K15TwoRoundStateN 2` 与 `K15TwoRoundState` 非定义相等），故符号 `N = 2` 实例**不**形式蕴含已签行 `214–216`；但 `N = 2` 下通道参数、名册、发射序列、地址、主体与 `FlagsInitZeroN 2` 均按 `rfl`/`Iff.rfl` 一致。建议仅在文档中明示并列关系，不额外增加桥接定理。
6. **签署日表项更新清单**：本分支未修改任何受控表，下文第 7 节给出全部签署日精确拟改项：`FrozenStatements.tsv`、`FrozenDefinitions.tsv`（0 条既有定义变更；方案 (b) 新增 `135` 条，方案 (a) 新增 `37` 条）、`FrozenWitnesses.tsv`、`SourceTrust.tsv`、`SourceTrustPrints.tsv`、`scripts/check_source_trust.py`（已签分布式客户端计数 `140` → `140 + 8`（方案 b）或 `140 + 6`（方案 a））、`documents/generated/SourceTrust.md`，以及（若采纳决策 3）A8 普查三处文件。
7. **声明表面与信任假设核验**：全部 8 条候选定理均带 `#axiomsClean`（仅标准公理）、`#guard_msgs` 锁定的 `#print_trust_assumptions`（输出 `none`）以及 `#stmtSurfaceSubset`（附加 8 行到临时 `FrozenStatements.tsv` 副本后 `check_bench_dist_stmt_surface_subset.py` 全部通过；A3、A8、D5、D8 源码语义边界不变）。
8. **非空公有客户端与见证**：[Tutorial06FallbackBarrierN.lean](../../tests/lean/dist/Tutorial06FallbackBarrierN.lean) 零 `open private`，在 `N = 2, 3, 4, 8` 上构造完整运行见证，通过 `check_test_sorry.py` 与临时副本 `check_frozen_witnesses.py`（8 条全部通过见证检查）。

---

## For the owner

This draft sign package proposes new symbolic-rank-count (`N : Nat`, `hN : 2 ≤ N`) K15/K16 whole-launch theorems in [FallbackBarrierN.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierN.lean), sitting **beside** the three unchanged signed fixed-configuration (`N = 2`) rows in [FrozenStatements.tsv](FrozenStatements.tsv) (`214–216`: `k15CursorLaunch_barrier_hb`, `k15TwoRound_barrier_hb`, `k15TwoRoundLaunch_sound`). The signed `N = 2` rows and their defining modules (`FallbackBarrier.lean`, `K15CursorLaunch.lean`) are untouched.

### What stays unchanged

- **Ledger status (`findings only`, `#1701` option B, `#1737`):** K15 (`barrier_all_intra_node_non_atomic_block`, `CO:184`, [TargetLedger.md](../TargetLedger.md) line 131) and K16 (`_barrier_all_intra_node_non_atomic_once_block`, `CO:172`, [TargetLedger.md](../TargetLedger.md) line 132) remain `findings only`.
- **Hardware-atomicity and source-reading boundaries (`registry:A3`, `registry:A8`, `decision:D5`, `decision:D8`):** The model reads K15's system-scope flag accesses as atomic between GPUs (which holds on a platform only under A8, [PrimitiveSources.md](PrimitiveSources.md) I10), wait conditions under A3, release/acquire ordering under D5, and CTA block barrier synchronization under D8. A8 is not a premise of these theorems (`#print_trust_assumptions` prints `none` for all eight declarations and all ten client theorems, pinned with `#guard_msgs` in both `FallbackBarrierN.lean` and `Tutorial06FallbackBarrierN.lean`). On a platform without native P2P atomics (the fallback path that launches K15 in tutorial 06), these theorems do not establish correctness of the tutorial 06 fallback configuration.
- **Unrepaired T06 host `N`-word allocation finding (`T06:223`, `CO:238-243`):** The shipped T06 host allocates `N` int32 flag words per rank while K15's two K16 banks access `2 * N` words (`[0, N)` then `[N, 2 * N)`). For every `N ≥ 2` and every `r, l : Fin N`, `k15RoundN_bank1_oob_host_n` proves both bank-1 flag accesses fail `Fallback.checkedWord N` while `k15RoundN_flags_within_2n` proves all four flag accesses per round pass `Fallback.checkedWord (2 * N)`.

### Relation to signed `N = 2` rows (separate launch terms)

- **Separate Lean terms:** `k15CursorLaunchN N w : Launch (K15StateN N)` and `k15TwoRoundLaunchN N w segs : Launch (K15TwoRoundStateN N)` are separate Lean terms from the signed `k15CursorLaunch w : Launch K15State` and `k15TwoRoundLaunch w segs : Launch K15TwoRoundState`.
- **No formal implication of rows `214–216`:** Their state types differ (`K15StateN 2 = K15State` and `K15TwoRoundStateN 2 = K15TwoRoundState` are not definitionally equal, so `rfl` fails), so the symbolic `N = 2` instance does **not** formally imply signed rows `214–216`.
- **Component agreement at `N = 2` and `Body` tie for any `0 < N`:** At `N = 2`, the lane args (`k15LaneArgsN 2 r l = k15LaneArgs r l`), CTA phase rosters (`(k15Roster r).map (List.map (·.agent)) = some (k15CtaRosterN 2 r)`), emissions (`k15RoundEmN 2 epoch target r l k = k15RoundEm epoch target r l k`), flag addresses (`flagAddrN r i = flagAddr r i`), thread agents (`laneAgentN r l = laneAgent r l`), and zero-initialization predicate (`FlagsInitZeroN 2 init ↔ FlagsInitZero init`) agree with the signed `N = 2` definitions by `rfl` / `Iff.rfl`. In addition, for any `0 < N`, supporting theorems `k15ThreadArgsN` and `k15CheckedRosterN` in [FallbackBarrierNLaunch.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierNLaunch.lean) tie the hand-built lane args and CTA rosters to `Body.threadArgs` and `Body.checkedThreadArgs` on `k15Body "flag" r r N target` (not part of the candidate theorem statements).
- **Bridge theorem (optional):** A formal bridge theorem between the `N = 2` launches is optional. Recommendation (proposed and verified by the pre-review): text documentation only, matching that the new symbolic rows sit beside rows `214–216` rather than being presented as instances of them.

### Scope and side conditions

All eight declarations are stated for an arbitrary symbolic rank count `N : Nat` with explicit hypothesis `hN : 2 ≤ N`:

- **Geometry & launch shape:** single node (`local_rank = rank`, `local_world_size = N`), one CTA per rank (`gridRank = 1`), `N` active thread lanes per CTA (`threadCount := N`, higher lanes unlaunched), `reach := .ownRank`, arbitrary `w : CellWrites`. The model does not bound `N` by the GPU count of one node; GPU runs use fixed sizes.
- **Quoted kernel execution:** executes the unrepaired pinned quoted `k15Body "flag" r r N target` (which inlines K16 twice, bank 0 on `[0, N)` and bank 1 on `[N, 2 * N)`) directly via staging `agentProgramLocal`.
- **Initial-state precondition:** `FlagsInitZeroN N init` requires all `2 * N` int32 flag words on every rank `r : Fin N` to start at `0` in natural signal-word view. As in the signed `N = 2` rows, the model does not enforce buffer allocation extents during execution, so K15's documented `2N`-word precondition appears in the execution theorems as these `2 * N` zero-initialized flag cells.
- **Two-round sequential launch:** `k15TwoRoundLaunchN N w segs` runs two sequential K15 calls (`target = 1` on CTA phase epoch `0`, `target = 2` on CTA phase epoch `1`) over the same `2 * N` flags, flanked by arbitrary `FootprintSound` non-flag caller segments (`segs : K15CallerSegmentsN N`: `preSeg`, `midSeg`, `postSeg`).
- **What is not claimed:** `DRF`, fault freedom, `ImplementsAll`, and `CanCompleteFromEveryPrefix` are not claimed in general (matching the boundary of the signed `N = 2` K15/K16 barrier theorems); completion is proved via explicit witness theorems (`k15CursorLaunchN_completes` and `k15TwoRoundLaunchN_completes`, the latter requiring `segs.Total`). Integer flag words only; no floating-point claim; no counter-overflow claim.

### Decisions for the owner

1. **Candidate set to sign:**
   - **(b) Sign all 8 rows** including the two symbolic extent / host-OOB finding theorems (`k15RoundN_flags_within_2n`, `k15RoundN_bank1_oob_host_n`) — the next 8 append lines `<K15_1>..<K15_8>` at signing (forecast `343–350` if signed next on `1a3604f58`); or
   - **(a) Sign the 6 whole-launch rows** (`k15CursorLaunchN_sound`, `k15CursorLaunchN_barrier_hb`, `k15CursorLaunchN_completes`, `k15TwoRoundLaunchN_sound`, `k15TwoRoundN_barrier_hb`, `k15TwoRoundLaunchN_completes`) — the next 6 append lines `<K15_1>..<K15_6>` at signing (forecast `343–348` if signed next on `1a3604f58`) — and keep the 2 extent/host-OOB finding theorems gate-checked like their `N = 2` counterparts.
2. **Ledger status:** Confirm K15 and K16 remain `findings only` (keeping the `#1701` option B / `#1737` disposition intact).
3. **A8 census (`scripts/census/a8.tsv`, `documents/dist/PrimitiveSources.md`, `scripts/check_a8_coverage.py`):** Decide whether the new signed rows join the A8 census (recommended, proposed and verified by the pre-review: include them, raising `K15,K16` from `3` to `11` under option (b) or `9` under option (a), and updating the A8 applicability sentence and its SHA-256; see §7 below).
4. **Separate `N = 2` launch term note:** Confirm text-only documentation (no formal bridge theorem to rows `214–216`).

---

## Candidate declaration statements

Module: `bench.dist.tutorials.T06.Proofs.FallbackBarrierN` ([FallbackBarrierN.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierN.lean)).
Supporting modules: [FallbackBarrierNLaunch.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierNLaunch.lean), [FallbackBarrierNOneRound.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierNOneRound.lean), [FallbackBarrierNTwoRound.lean](../../bench/dist/tutorials/T06/Proofs/FallbackBarrierNTwoRound.lean).

All eight declarations carry `#axiomsClean`, `#guard_msgs`-pinned `#print_trust_assumptions` (`none`), and `#stmtSurfaceSubset` in `FallbackBarrierN.lean`.

### 1. `k15CursorLaunchN_sound`

```lean
theorem k15CursorLaunchN_sound (N : Nat) (_hN : 2 ≤ N) (w : CellWrites) :
    SoundLaunch (k15CursorLaunchN N w)
```

### 2. `k15CursorLaunchN_barrier_hb`

```lean
theorem k15CursorLaunchN_barrier_hb (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15StateN N))
    (hrun : Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final)
    (hcomp : Complete final) :
    (∀ r : Fin N, ∀ k : Fin (2 * N), (final.mem.cell (flagAddrN r k.val)).readAs .nat = some 1) ∧
    ∃ pos : Fin N → Fin N → Fin 8 → Nat,
      (∀ r l k, pos r l k < final.history.length ∧
        final.history[pos r l k]? = some (.issued (laneAgentN r l) (k15RoundEmN N 0 1 r l k))) ∧
      (∀ r l (k₁ k₂ : Fin 8), k₁.val < k₂.val → pos r l k₁ < pos r l k₂) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin N, ∀ p : Addr, ∀ iBefore iAfter : Nat,
        iBefore ≤ pos r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁) →
        pos r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂) →
        HB (k15CursorLaunchN N w) final.history p iBefore iAfter)
```

### 3. `k15CursorLaunchN_completes`

```lean
theorem k15CursorLaunchN_completes (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ∃ sched final,
      Run (k15CursorLaunchN N w) ((k15CursorLaunchN N w).initial init) sched final ∧
      Complete final
```

### 4. `k15TwoRoundLaunchN_sound`

```lean
theorem k15TwoRoundLaunchN_sound (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) :
    SoundLaunch (k15TwoRoundLaunchN N w segs)
```

### 5. `k15TwoRoundN_barrier_hb`

```lean
theorem k15TwoRoundN_barrier_hb (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15TwoRoundStateN N))
    (hrun : Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched final)
    (hcomp : Complete final) :
    (∀ r : Fin N, ∀ k : Fin (2 * N), (final.mem.cell (flagAddrN r k.val)).readAs .nat = some 2) ∧
    ∃ (prePos midPos postPos : Fin N → Fin N → Nat)
      (pos1 pos2 : Fin N → Fin N → Fin 8 → Nat),
      (∀ r l (k : Fin 8),
        pos1 r l k < final.history.length ∧
        final.history[pos1 r l k]? = some (.issued (laneAgentN r l) (k15RoundEmN N 0 1 r l k)) ∧
        pos2 r l k < final.history.length ∧
        final.history[pos2 r l k]? = some (.issued (laneAgentN r l) (k15RoundEmN N 1 2 r l k))) ∧
      (∀ r l (k₁ k₂ : Fin 8), k₁.val < k₂.val →
        pos1 r l k₁ < pos1 r l k₂ ∧ pos2 r l k₁ < pos2 r l k₂) ∧
      (∀ r l, pos1 r l ⟨7, by omega⟩ < pos2 r l ⟨0, by omega⟩) ∧
      (∀ r l, pos1 l r ⟨4, by omega⟩ < pos1 r l ⟨5, by omega⟩ ∧
        pos1 r l ⟨5, by omega⟩ < pos2 l r ⟨4, by omega⟩ ∧
        pos2 l r ⟨4, by omega⟩ < pos2 r l ⟨5, by omega⟩) ∧
      (∀ r l,
        prePos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.preSeg r l) (prePos r l) ∧
        prePos r l < pos1 r l ⟨0, by omega⟩ ∧
        midPos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.midSeg r l) (midPos r l) ∧
        pos1 r l ⟨7, by omega⟩ < midPos r l ∧ midPos r l < pos2 r l ⟨0, by omega⟩ ∧
        postPos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.postSeg r l) (postPos r l) ∧
        pos2 r l ⟨7, by omega⟩ < postPos r l) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin N, ∀ (p : Addr) (iBefore iAfter : Nat),
        iBefore ≤ pos1 r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁) →
        pos1 r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂) →
        HB (k15TwoRoundLaunchN N w segs) final.history p iBefore iAfter) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin N, ∀ (p : Addr) (iBefore iAfter : Nat),
        iBefore ≤ pos2 r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁) →
        pos2 r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂) →
        HB (k15TwoRoundLaunchN N w segs) final.history p iBefore iAfter)
```

### 6. `k15TwoRoundLaunchN_completes`

```lean
theorem k15TwoRoundLaunchN_completes (N : Nat) (hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (htot : segs.Total)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ∃ sched final,
      Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched final ∧
      Complete final
```

### 7. `k15RoundN_flags_within_2n` (symbolic `2N`-word extent check)

```lean
theorem k15RoundN_flags_within_2n (N : Nat) (_hN : 2 ≤ N) (epoch target : Nat) (r l : Fin N) :
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨0, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨1, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨4, by omega⟩)).isOk = Bool.true ∧
    (Fallback.checkedWord (2 * N) (k15RoundEmN N epoch target r l ⟨5, by omega⟩)).isOk = Bool.true
```

### 8. `k15RoundN_bank1_oob_host_n` (symbolic T06 host `N`-word OOB finding)

```lean
theorem k15RoundN_bank1_oob_host_n (N : Nat) (_hN : 2 ≤ N) (epoch target : Nat) (r l : Fin N) :
    (Fallback.checkedWord N (k15RoundEmN N epoch target r l ⟨4, by omega⟩)).isOk = Bool.false ∧
    (Fallback.checkedWord N (k15RoundEmN N epoch target r l ⟨5, by omega⟩)).isOk = Bool.false
```

---

## Candidate SHA-256 fingerprints and definition closure

Recomputed read-only via [check_frozen_statements.py](../../scripts/check_frozen_statements.py) (`elaborate` + standalone `--tsv` / `--definitions`, `--jobs 1`) against `fork/main` `1a3604f58` on temporary copies outside the repository. Tracked tables on `1a3604f58` remain completely untouched (`check_frozen_base.py --main fork/main`: `334` statement rows, `0` new; `5,455` definition rows, `0` new):

- [FrozenStatements.tsv](FrozenStatements.tsv): `342` lines (`334` signed rows, last line `342`, next append line `343`).
- [FrozenDefinitions.tsv](FrozenDefinitions.tsv): `5,458` lines (`5,455` recorded definitions).
- [FrozenWitnesses.tsv](FrozenWitnesses.tsv): `339` lines (`334` witness rows).
- [SourceTrustPrints.tsv](SourceTrustPrints.tsv): `142` lines (`140` signed distributed clients, ending at stable ID `342`).
- [a8.tsv](../../scripts/census/a8.tsv): `34` lines (`33` A8-covered signed statements).

Row numbers are assigned in actual signing append order as the next 8 lines `<K15_1>..<K15_8>` (option (b)) or the next 6 lines `<K15_1>..<K15_6>` (option (a)) appended to `FrozenStatements.tsv` at signing (forecast `343–350` under option (b) or `343–348` under option (a) if signed next on `1a3604f58`).

| Placeholder ID (next 8 / 6 append lines) | Declaration (`VeriTile.Bench.T06.Proofs.FallbackBarrierN.*`) | Candidate SHA-256 | `#axiomsClean` | `#print_trust_assumptions` (`#guard_msgs`) | `#stmtSurfaceSubset` |
|---|---|---|---|---|---|
| `<K15_1>` | `k15CursorLaunchN_sound` | `a970732011375a47f42fbc679e3ee362e289b0e5c59fcb2936f107dcf0198933` | standard base only | `none` | pass |
| `<K15_2>` | `k15CursorLaunchN_barrier_hb` | `d21a40957be3e08be5f0c8daeed8774b2fe39c70ef956f0df42dd7a9b5a377fe` | standard base only | `none` | pass |
| `<K15_3>` | `k15CursorLaunchN_completes` | `800a9887897d69cb3912d39ae7cf04cdb36ce0b60d0666535e807bb5e6dfa0cb` | standard base only | `none` | pass |
| `<K15_4>` | `k15TwoRoundLaunchN_sound` | `90a5a31fade37e42f8725ef92bbe115e3f454403df5359d344b081ea83c2b6b9` | standard base only | `none` | pass |
| `<K15_5>` | `k15TwoRoundN_barrier_hb` | `dbbfa0fb6bbc79a652c9e4fb0c8a0a8b2975795b4007aa34112d576896b568b6` | standard base only | `none` | pass |
| `<K15_6>` | `k15TwoRoundLaunchN_completes` | `7ecec4494f7dc679132d0d2df1bf82d72b0c770ae46d16a7eb2fbb43f9db13f5` | standard base only | `none` | pass |
| `<K15_7>` | `k15RoundN_flags_within_2n` | `d0fc311a5eec62c4d8ba61553a6e28200b21d8ec583fec2786c790eedc33d5bc` | standard base only | `none` | pass |
| `<K15_8>` | `k15RoundN_bank1_oob_host_n` | `8f5de2992f2fa095e6b32469911a1c581b79d8ccbc2f611c906052d4c8da2afb` | standard base only | `none` | pass |

- **Standalone check result (option (b), 8 rows):** `[ok] 8 frozen statement(s) and 1604 definition(s) under them match their recorded fingerprints` (`--jobs 1`, exit 0). Against tracked `FrozenDefinitions.tsv` (`5,455` defs on `1a3604f58`; `5,449` at initial closure check): `1,469` existing definitions reused with identical SHA-256 digests; **`0` existing definitions changed**; **`135` new definitions** (`37` in `FallbackBarrierN`, plus `98` in `Fallback.checkedWord` / `PointerCasts` / `VeriTile.Triton.instDecidableEqSourceDType` referenced by `k15RoundN_flags_within_2n` and `k15RoundN_bank1_oob_host_n`).
- **Closure summary (option (a), 6 whole-launch rows):** `1,487` reachable definitions; `1,450` existing definitions reused with identical SHA-256 digests; **`0` existing definitions changed**; **`37` new definitions** (all in `FallbackBarrierN`).
- **`#stmtSurfaceSubset` check (temporary copy with all 8 rows appended):** `scripts/check_bench_dist_stmt_surface_subset.py` reports `125` `bench/dist/` statements across `48` modules, `0` errors (all 8 new rows pass).
- **Witness check (candidate-only temporary copy):** `scripts/check_frozen_witnesses.py` reports `[ok] 8 witnessed signed rows and 0 reasoned legacy exemptions; 0 pending rows owe a witness; 0 closed rows witness themselves`.

---

## Non-vacuous public client evidence

Public client module: [Tutorial06FallbackBarrierN.lean](../../tests/lean/dist/Tutorial06FallbackBarrierN.lean) (zero `open private`, verified by `scripts/check_test_sorry.py --compiled` and `--sources`).

- Reusable concrete witnesses: `k15N_oneRound_witness` and `k15N_twoRound_witness` (instantiating `SoundLaunch`, explicit completing runs from `k15ZeroInitN N`, terminal flag values `1` and `2` on all `2 * N` flag words across all `N` ranks, cross-rank `HB` between rank `0` and rank `N - 1`, bank-1 non-overtaking across rounds, memory-tied `SegmentAt` footprints for concrete payload segments `prePayloadSegN` / `midPayloadSegN` / `postPayloadSegN`, and the `checkedWord N` OOB vs `checkedWord (2 * N)` in-bounds checks).
- Concrete standalone instances at four rank counts:
  - **`N = 2`** (`k15N_oneRound_N2`, `k15N_twoRound_N2`) — standalone concrete instance at the signed rank count, sitting beside the unchanged signed `N = 2` rows;
  - **`N = 3`** (`k15N_oneRound_N3`, `k15N_twoRound_N3`) — odd rank count;
  - **`N = 4`** (`k15N_oneRound_N4`, `k15N_twoRound_N4`) — 4-rank intra-node;
  - **`N = 8`** (`k15N_oneRound_N8`, `k15N_twoRound_N8`) — 8-rank intra-node.
- All 10 client theorems and all 8 candidate theorems pass `#axiomsClean` (`⊆ standard base`) and have their `#print_trust_assumptions` output (`none`) pinned with `#guard_msgs` in both `FallbackBarrierN.lean` and `Tutorial06FallbackBarrierN.lean`.

---

## §7. Proposed sign-day table updates (coordinator on signing)

All entries below are **proposals only**; none of these tracked tables or check scripts are modified on this Draft branch. Replace `<date>` with the sign date and assign `<K15_1>..<K15_8>` (option (b)) or `<K15_1>..<K15_6>` (option (a)) to the next 8 or 6 lines appended to `FrozenStatements.tsv` at signing (forecast `343–350` / `343–348` if signed next on `1a3604f58`).

### 7.1 `documents/dist/FrozenStatements.tsv` and `documents/dist/FrozenDefinitions.tsv`

- **`FrozenStatements.tsv`:** Append the 8 candidate rows (option (b), next 8 append lines `<K15_1>..<K15_8>`) or first 6 candidate rows (option (a), next 6 append lines `<K15_1>..<K15_6>`) with module `bench.dist.tutorials.T06.Proofs.FallbackBarrierN` and the SHA-256 fingerprints in the table above.
- **`FrozenDefinitions.tsv`:** Add the `135` newly covered definitions (option (b)) or `37` newly covered definitions (option (a)) produced by `check_frozen_statements.elaborate`; leave all `1,469` / `1,450` shared entries unchanged (`0` changed).

### 7.2 `documents/dist/FrozenWitnesses.tsv`

Append all 8 rows for option (b) (or the first 6 rows for option (a)):

```tsv
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_sound	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_oneRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Symbolic-N single-round K15 cursor launch instantiated concretely at N = 4 (with standalone instances also at N = 2, 3, 8): SoundLaunch, complete run from k15ZeroInitN 4, all 8 flag words on all 4 ranks end at 1, cross-rank HB between rank 0 and rank 3, and bank-1 checkedWord 4 OOB vs checkedWord 8 acceptance.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_barrier_hb	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_oneRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Same concrete N = 4 single-round instance (and N = 2, 3, 8): terminal flag value 1 across all 2*N flags on every rank and cross-rank HB from rank 0 to rank N-1 and back.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_completes	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_oneRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Same concrete N = 4 single-round instance (and N = 2, 3, 8): explicit completing schedule and configuration from k15ZeroInitN N.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_sound	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_twoRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Symbolic-N two-round sequential K15 cursor launch with concrete payload caller segments payloadSegsN 4 instantiated at N = 4 (and N = 2, 3, 8): SoundLaunch, complete run, all 2*N flags end at 2, bank-1 non-overtaking across both rounds, SegmentAt footprints, and cross-rank payload HB pre(0,0) -> mid(N-1,N-1) -> post(0,0).
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_twoRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Same concrete N = 4 two-round instance (and N = 2, 3, 8): terminal flag value 2, bank-1 alternation across rounds, memory-tied SegmentAt footprints, and two-round cross-rank payload HB.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_completes	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_twoRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Same concrete N = 4 two-round instance (and N = 2, 3, 8): explicit completing schedule and configuration for payloadSegsN N from k15ZeroInitN N.
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_flags_within_2n	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_oneRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Concrete N = 4 single-round instance (and N = 2, 3, 8): all four flag accesses per round pass checkedWord (2 * N).
VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_bank1_oob_host_n	VeriTile.Tests.Tutorial06FallbackBarrierN.k15N_oneRound_N4	tests.lean.dist.Tutorial06FallbackBarrierN	Concrete N = 4 single-round instance (and N = 2, 3, 8): both bank-1 flag accesses fail checkedWord N while passing checkedWord (2 * N).
```

### 7.3 `documents/dist/SourceTrust.tsv`

On `1a3604f58`, lines 18–19 of [SourceTrust.tsv](SourceTrust.tsv) are:

```tsv
K15	214-216	-	registry:A3,registry:A8,decision:D5,decision:D8	-	A3 A8 D5 D8 through two K16 rounds. Fallback launch under the documented flag-storage hypothesis, no platform-selection claim.
K16	214-216	-	registry:A3,registry:A8,decision:D5,decision:D8	-	A3 wait, A8 peer word, D5 release/acquire, D8 CTA. Helper in K15, no second independent signed launch.
```

Proposed sign-day update: append the new signed IDs to `signed_ids` on both K15 and K16 (`214-216,<K15_1>-<K15_8>` for option (b), or `214-216,<K15_1>-<K15_6>` for option (a), using the actual append lines at signing). Keep `in_trust_print` (`-`), `in_text_only` (`registry:A3,registry:A8,decision:D5,decision:D8`), and `contrast_only` (`-`) unchanged, and note the separate symbolic-`N` (`N ≥ 2`) rows sitting beside `214-216` in `scope`.

### 7.4 `documents/dist/SourceTrustPrints.tsv`

Append the 8 rows (option (b)) or first 6 rows (option (a)) to [SourceTrustPrints.tsv](SourceTrustPrints.tsv) (adjusting leading stable IDs to match the exact append lines in `FrozenStatements.tsv`):

```tsv
<K15_1>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_sound	none
<K15_2>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_barrier_hb	none
<K15_3>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_completes	none
<K15_4>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_sound	none
<K15_5>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb	none
<K15_6>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_completes	none
<K15_7>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_flags_within_2n	none
<K15_8>	VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_bank1_oob_host_n	none
```

### 7.5 `scripts/check_source_trust.py` and `documents/generated/SourceTrust.md`

- On `1a3604f58`, [check_source_trust.py](../../scripts/check_source_trust.py) pins `140` signed distributed clients (`len(prints) != 140`).
- Proposed sign-day update: bump the expected client count by `+8` (forecast `148` if signed next on `1a3604f58`, option (b)) or `+6` (forecast `146` if signed next on `1a3604f58`, option (a)), accounting for any intervening signed clients landed before sign-day; update [test_check_source_trust.py](../../scripts/test_check_source_trust.py) if needed; replay trust prints with `--probe` / `--prints`; and regenerate [SourceTrust.md](../generated/SourceTrust.md) via `python3 scripts/check_source_trust.py --write`.

### 7.6 A8 census (`scripts/census/a8.tsv`, `documents/dist/PrimitiveSources.md`, `scripts/check_a8_coverage.py`)

**Owner decision:** decide whether the new K15/K16 rows join the A8 applicability census.

- **Recommended (proposed and verified by the pre-review) — include the new rows in the A8 census:**
  1. **`scripts/census/a8.tsv`:** Append all 8 rows (option (b)) or the first 6 rows (option (a)) with `ledger_rows = K15,K16` and `kernel_labels = K15,K16`:
     ```tsv
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_sound	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_barrier_hb	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15CursorLaunchN_completes	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_sound	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundN_barrier_hb	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15TwoRoundLaunchN_completes	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_flags_within_2n	K15,K16	K15,K16
     VeriTile.Bench.T06.Proofs.FallbackBarrierN.k15RoundN_bank1_oob_host_n	K15,K16	K15,K16
     ```
  2. **`documents/dist/PrimitiveSources.md` §7 A8 `Affected kernels` (line 1653):** Relative to `1a3604f58` (`33` signed statements, SHA-256 `b56422ab5f21b5469c3bd481ad978e63ed816f78e398c7a8eba6f93ad6839b60`), update the census sentence from `"The 33 signed statements listed by name..."` (`the three statements of T06.Proofs.FallbackBarrier`) to:
     - **Option (b) (`41` signed statements on `1a3604f58`):** `"The 41 signed statements listed by name..."` with `the three statements of \`T06.Proofs.FallbackBarrier\` and the eight statements of \`T06.Proofs.FallbackBarrierN\`` (sentence SHA-256 `7596032308bdf4b91b3e7569bf21085267cc2b7e196ceb28d16270c3fe4d3bfc`); or
     - **Option (a) (`39` signed statements on `1a3604f58`):** `"The 39 signed statements listed by name..."` with `the three statements of \`T06.Proofs.FallbackBarrier\` and the six whole-launch statements of \`T06.Proofs.FallbackBarrierN\`` (sentence SHA-256 `bcc3bbaa394a917768e0da3dce7be76ac8bfb05280c0af7c856362447e04ab0d`).
  3. **`scripts/check_a8_coverage.py`:** Update `GROUPS["K15,K16"]` (line 26) from `(3, {"K15", "K16"})` to `(11, {"K15", "K16"})` (option (b)) or `(9, {"K15", "K16"})` (option (a)); update `APPLICABILITY_SHA256` (line 33), the partition prefix at line 45 (`"The 41 signed statements listed by name"` or `"The 39 signed statements listed by name"`), and the count messages at lines 102 and 119 (recomputing total and SHA-256 if intervening A8 rows land before sign-day).
- **Alternative (keep A8 census at `33`):** Leave `scripts/census/a8.tsv`, `PrimitiveSources.md`, and `scripts/check_a8_coverage.py` unchanged. Because the K15 and K16 ledger rows name A8, `scripts/check_a8_coverage.py` passes either way, while the `a8.tsv` sentence does not list the new `FallbackBarrierN` rows.

---

## Live RED mutation audit

Each headline theorem in `FallbackBarrierN.lean` and the launch definition `k15CursorLaunchN` in `FallbackBarrierNLaunch.lean` were mutated on purpose, checked with `lake env lean` (all exited `1`), and reverted cleanly:

| Mutation | Target | Exit | Observed Lean error |
|---|---|---|---|
| `L1` | `k15CursorLaunchN` in `FallbackBarrierNLaunch.lean` (drop CTA phase roster to `none`) | `1` | `FallbackBarrierNLaunch.lean:684:84: error: unsolved goals (⊢ False)` |
| `M1` | `k15CursorLaunchN_sound` (`roster := fun _ => none`) | `1` | `FallbackBarrierN.lean:39:2: error: Type mismatch` (`SoundLaunch (k15CursorLaunchN N w)` vs mutated launch) |
| `M2` | `k15CursorLaunchN_barrier_hb` (reverse `HB` direction `iBefore`/`iAfter`) | `1` | `FallbackBarrierN.lean:60:2: error: Type mismatch` |
| `M3` | `k15CursorLaunchN_completes` (negate `Complete final`) | `1` | `FallbackBarrierN.lean:70:2: error: Type mismatch` |
| `M4` | `k15TwoRoundLaunchN_sound` (`roster := fun _ => none`) | `1` | `FallbackBarrierN.lean:78:2: error: Type mismatch` (`SoundLaunch (k15TwoRoundLaunchN N w segs)` vs mutated launch) |
| `M5` | `k15TwoRoundN_barrier_hb` (reverse bank-1 round-1/round-2 non-overtaking) | `1` | `FallbackBarrierN.lean:124:2: error: Type mismatch` |
| `M6` | `k15TwoRoundLaunchN_completes` (drop `segs.Total` hypothesis) | `1` | `FallbackBarrierN.lean:136:47: error(lean.unknownIdentifier): Unknown identifier htot` |
| `M7` | `k15RoundN_flags_within_2n` (tighten bank-1 extent `2 * N` to `N`) | `1` | `FallbackBarrierN.lean:145:2: error: Type mismatch` |
| `M8` | `k15RoundN_bank1_oob_host_n` (flip bank-1 `checkedWord N` OOB `false` to `true`) | `1` | `FallbackBarrierN.lean:152:2: error: Type mismatch` |
