# T08 symbolic-`N` repaired ring step bound · one proposed signature

### 要你看的地方

1. **决策事项与堆叠顺序：** 对应 `#1941`（list 40 第 14(a) 项，源起 list 39 第 10(a) 项），提请审阅并决定是否在 `VeriTile.Bench.T08.RingHandoffN` 中新签 **1 条**符号秩数 `N ≥ 2` 的调度步数上界定理 `ringN_step_bound`（本草稿不修改任何冻结表）。基线参照 `fork/main` `5b4111531`（`FrozenStatements.tsv` 342 行 / 334 条声明、`FrozenDefinitions.tsv` 5,458 行 / 5,455 条定义、`SourceTrustPrints.tsv` 140 条打印记录）；本 PR 堆叠在未合并的 `#1833`（`0b8ce7011`）之上，而 `#1833` 堆叠在未合并的 `#1824`（`1669004c4`，清单 45 第 12 项 D1 (a) 扩围 A24 覆盖全部四个 T08 单节点修复环启动）之上，按清单 45 第 12 项与 `#2006` 一起预审并签字（合入顺序 `#1824` → `#1833` → `#1898` → 本 PR），行号使用协调者签字顺序占位符 `<ID_STEP>`。
2. **并列位置、精确闭式上界与符号紧性：** 新定理并列于已签固定四秩行（`FrozenStatements.tsv:179–185`）与 `#1802` 的固定四秩上界 `RingHandoff.ring_step_bound`（`≤ 256`）之旁，不改动任何已签行。对任意 `hN : 2 ≤ N`，`RingHandoffN.launch hN w vals` 包含 `2 * N * N` 个修复后的 K19 生产者 CTA、`N` 个单节点环消费者 CTA 与 `N * (N - 1)` 次 NBI 传输；任意有限运行长度不超过 **`15 * N * N - 4 * N`** 个调度选择（无需初始化或清零标志前提，且不依赖 `K`）。在 `ClearedRingFlags` 与 `RingK21Env` 下，由门禁检查但未签名的三条伴随定理证明对所有 `N ≥ 2` 的符号精确可达与不可再降：`ringN_completed_length`（每个完整运行恰好取到 `15 * N * N - 4 * N`）、`ringN_step_bound_attained`（由 `#1833` 的 `ringN_can_complete_from_every_prefix` 构造完整运行并取到等号）与 `ringN_step_bound_sharp`（形式化反驳任意 `≤ 15 * N * N - 4 * N - 1` 统一上界）。
3. **与 `#1802` 在 `N = 4` 的算术对照：** 在 `N = 4` 时，`15 * 4 * 4 - 4 * 4 = 224 ≤ 256`（由未签名伴随定理 `ringN_step_bound_four` 与 `ringN_step_bound_four_le_256` 给出），比 `#1802` 的固定四秩上界 `256` 严格少 `32 = 2 * 4 * 4`。差值源于共享计数器 `cntAddr r s`：每对 `(r, s)` 的两个生产者中至多一个读到旧值 `1` 并执行 2 步 `.prodSet`（合计 `8 * N * N`），而 `#1802` 的势能对每个生产者独立预留 `5` 步（合计 `10 * N * N`）。
4. **信任打印与零新增定义：** 候选定理 `ringN_step_bound` 不依赖 A24（`t08_ring_wait_acquire`）或任何其他信任假设；`#print_trust_assumptions` 输出 `none`（在证明模块与公开客户端均用 `#guard_msgs` 锁定），且全部定理通过 `#axiomsClean` 与 `#stmtSurfaceSubset`。可达定义共 `1092` 项：其中 `1047` 项与 `fork/main` `5b4111531` 的 `FrozenDefinitions.tsv` 逐字节一致（`0` 项变更），其余 `45` 项均属于 `#1833` 的 `RingHandoffNLaunch` 定义集，本 PR 自身新增 `0` 项定义。
5. **符号与具体非空见证及紧性反驳：** 公开客户端 `tests/lean/dist/Tutorial08RingNStepBound.lean`（零 `open private`，全部定理无 A24 依赖且 `#print_trust_assumptions` 经 `#guard_msgs` 锁定为 `none`）公开实例化了符号 `N ≥ 2` 的可达与紧性检查（`symbolic_step_bound_attained`、`symbolic_step_bound_sharp`），并在 `N = 3`（主见证 `n3_step_bound_witness`，长度恰好 `123`）、`N = 4`（长度恰好 `224 ≤ 256`）与 `N = 2`（边界 `N - 2 = 0`，长度恰好 `52`）给出完整运行见证，分别形式化反驳上界减一（`n3_step_bound_sharp` 反驳 `≤ 122`、`n4_step_bound_sharp` 反驳 `≤ 223`、`n2_step_bound_sharp` 反驳 `≤ 51`）。将候选定理上界改为 `15 * N * N - 4 * N - 1` 的实时 RED 变异导致 `lake build` 以退出码 `1` 失败。
6. **边界、注册表决议与排除范围：** 保持整 CTA 粒度（符合 D8 / A13，与 DL-31 边界一致，无线程级内部交错证明）与单次清零标志调用边界；修复环模型对应 our own newly written single-CTA fused ring, not the upstream form，且其中 K21 with its own constexpr `N = 2` (`num_programs = 1, BLOCK_SIZE = 2`)（区别于外层符号秩数 `N ≥ 2`）。本上界仅约束抽象自旋循环事件模型（A3）中的有限调度选择次数，不构成公平性、挂钟时间或硬件前向进度结论（DL-42），且不涉及 `fence`/`quiet`（D7）或释放通知（A2）之外的新原语假设。重复调用（`#1274`）、mesh 路径上界、硬件单节点 GPU 上限以及源码到符号 `N` 启动模型的对应（`#1859`）均在本签名范围之外。
7. **使用者与表项更新：** 仅 `RingNStepBound.lean` 与 `tests/lean/dist/Tutorial08RingNStepBound.lean` 引用本候选定理，无下游依赖。在 `#1824` 与 `#1833` 落库之后，向 `FrozenStatements.tsv`、`FrozenWitnesses.tsv` 与 `SourceTrustPrints.tsv` 各追加 1 行（按签字顺序 `#1824` → `#1833` → `#1898` → `#1963` 分配，记为 `<ID_STEP>`），在 `SourceTrust.tsv` 的 K19 与 K21 行并列追加 `<ID_STEP>`（不新增 A24 标注），同步更新 `scripts/check_source_trust.py` 的分布式客户端计数，并在 `documents/TargetLedger.md` 的 K19/K21 Notes 追加本条说明（本草稿不改动 `documents/TargetLedger.md`）。

---

## Context and stacking

- **Reference base (`fork/main`):** `5b4111531` (`5b411153154cfc1cd0d0674fd276d26d16eb3817`), where `documents/dist/FrozenStatements.tsv` has `342` lines (`334` statement rows), `documents/dist/FrozenDefinitions.tsv` has `5458` lines (`5455` definition rows), and `scripts/check_source_trust.py` checks `140` signed distributed clients.
- **Stacking chain:** This PR (`#1941`) is stacked on open draft PR `#1833` (`0b8ce7011`), which merges revised open draft PR `#1824` (`1669004c4`, owner list 45 item 12 D1 (a) widened A24 across all four T08 single-node repaired ring launches) and `fork/main` `5b4111531`. Pre-reviewed and signed together with `#2006` per owner list 45 item 12; merge order is `#1824` → `#1833` → `#1898` → this PR.
- **Placement:** One new theorem in `bench/dist/tutorials/T08/Proofs/RingNStepBound.lean` sitting **beside** the signed fixed-configuration `N = 4` T08 rows (`FrozenStatements.tsv:179–185`) and beside `#1802`'s four-rank step bound `VeriTile.Bench.T08.RingHandoff.ring_step_bound` (`bench/dist/tutorials/T08/Proofs/StepBound.lean:150`). No tracked frozen table, `documents/TargetLedger.md`, or existing `#1824`/`#1833` file is modified.

## Exact candidate

Module `bench.dist.tutorials.T08.Proofs.RingNStepBound`, namespace `VeriTile.Bench.T08.RingHandoffN`. The declaration header below is verbatim from `bench/dist/tutorials/T08/Proofs/RingNStepBound.lean:989–992`.

```lean
theorem ringN_step_bound {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ) (init : DistState)
    {cs f} (run : Run (launch hN w vals) ((launch hN w vals).initial init) cs f) :
    cs.length ≤ 15 * N * N - 4 * N
```

### Companion gate-checked, unsigned theorems

The following theorems are built and audited by `local_gate.sh` (`#axiomsClean`, `#guard_msgs in #print_trust_assumptions` = `none`), and are **not** proposed for signing:

- `VeriTile.Bench.T08.RingHandoffN.ringN_completed_length` (`RingNStepBound.lean:1000–1005`): under `ClearedRingFlags N init`, every completed run (`Complete f`) has length **exactly** `15 * N * N - 4 * N`.
- `VeriTile.Bench.T08.RingHandoffN.ringN_step_bound_attained` (`RingNStepBound.lean:1042–1047`): for every `N ≥ 2` (`hN : 2 ≤ N`), any `w`, `vals`, and `init` with `ClearedRingFlags N init` and `RingK21Env N init`, constructs a completed run `(cs, f)` of `launch hN w vals` from `(launch hN w vals).initial init` with `Complete f ∧ cs.length = 15 * N * N - 4 * N` (applying `#1833`'s `ringN_can_complete_from_every_prefix` on `Run.nil`, then `ringN_completed_length`).
- `VeriTile.Bench.T08.RingHandoffN.ringN_step_bound_sharp` (`RingNStepBound.lean:1055–1060`): for every `N ≥ 2` (`hN : 2 ≤ N`), any `w`, `vals`, and `init` with `ClearedRingFlags N init` and `RingK21Env N init`, proves `¬ (∀ cs f, Run (launch hN w vals) ((launch hN w vals).initial init) cs f → cs.length ≤ 15 * N * N - 4 * N - 1)`.
- `VeriTile.Bench.T08.RingHandoffN.ringN_step_bound_four` (`RingNStepBound.lean:1068–1073`): concrete specialization at `N = 4` giving `cs.length ≤ 224`.
- `VeriTile.Bench.T08.RingHandoffN.ringN_step_bound_four_le_256` (`RingNStepBound.lean:1077–1082`): concrete `N = 4` comparison giving `cs.length ≤ 256`.
- `VeriTile.Tests.T08RingNStepBound.symbolic_step_bound_attained` (`Tutorial08RingNStepBound.lean:120–125`) and `symbolic_step_bound_sharp` (`131–136`): public symbolic instantiations of `ringN_step_bound_attained` (conjoined with `ringN_step_bound`) and `ringN_step_bound_sharp`.
- `VeriTile.Tests.T08RingNStepBound.n3_step_bound_sharp` (`Tutorial08RingNStepBound.lean:55–59`), `n4_step_bound_sharp` (`83–87`), and `n2_step_bound_sharp` (`108–112`): concrete formal refutations of `cs.length ≤ 122`, `≤ 223`, and `≤ 51` respectively.

### Exact arithmetic and `N = 4` comparison with `#1802`

One step in `Run` is one scheduler choice (`step.segment`, `step.fire`, or `step.deliver`). For any rank count `N ≥ 2`:

- **Producers (`2 * N * N` CTAs):** Each producer CTA `prod r s q` has a base budget of `3` choices (`prodStore` segment, `prodRmwEmit` fire, `prodStop` segment), giving `6 * N * N`. Each of the `N * N` shared counter cells `cntAddr r s` carries a bonus of `2` while holding `0` or `1` (the only values from which `addOne` can return old value `1` and trigger `.prodSet` segment + `prodSetEmit` fire); once `cntAddr r s` transitions from `1` to `2`, its bonus drops to `0`, and no other segment (`prodStoreSeg`, `ringK21Seg`, `idleSeg`), non-RMW fire (`prodSetEmit`, `waitInEmit`, `waitRedEmit`, `putEmit`), or `ringTransfer` delivery writes `cntAddr`. Thus all `2 * N * N` producers take at most `6 * N * N + 2 * N * N = 8 * N * N` choices, unconditionally on `init`.
- **Ring consumers (`N` CTAs) and NBI deliveries (`N * (N - 1)` transfers):** Each ring consumer `ring r` executes:
  - stage `0`: `waitIn` (segment + fire = `2`) + `put0` (segment + fire + NBI delivery = `3`) = `5` choices;
  - `N - 2` intermediate stages `1 .. N - 2`: `waitIn` (`2`) + `waitRed` (`2`) + `runK21`/`put` (segment + fire + NBI delivery = `3`) = `7` choices each (`7 * (N - 2)`);
  - final stage `N - 1`: `waitIn` (`2`) + `waitRed` (`2`) + finishing `runK21` (segment = `1`) = `5` choices.
  Per ring consumer this totals `10 + 7 * (N - 2) = 7 * N - 4` choices (including `N - 1` NBI deliveries), and across `N` ranks `7 * N * N - 4 * N` choices (including all `N * (N - 1)` NBI deliveries).
- **Closed form:** `8 * N * N + (7 * N * N - 4 * N) = 15 * N * N - 4 * N`. The contraction dimension `K` does not enter because `RingHandoffN.launch` takes post-GEMM scalar producer values `vals : Fin N → Fin N → Bool → ℝ`.
- **Comparison at `N = 4`:** `15 * 4 * 4 - 4 * 4 = 224 ≤ 256`, matching `≤ 256` with an exact gap of `32 = 2 * 4 * 4` below `#1802`'s fixed four-rank bound (`RingHandoff.ring_step_bound`, `256 = 32 * 5 + 4 * 24`), because `#1802`'s potential budgets `5` choices for every producer independently without tracking the shared per-`(r, s)` counter.
- **Sharpness (symbolic for all `N ≥ 2` and concrete):** Under `ClearedRingFlags N init`, every step decreases `exactWeight` by exactly `1` and every completed state has `exactWeight f = 0`, so every completed run has length **exactly** `15 * N * N - 4 * N` (`52` at `N = 2`, `123` at `N = 3`, `224` at `N = 4`, `928` at `N = 8`), proved by the gate-checked, unsigned `ringN_completed_length`, with symbolic attainment and sharpness for all `N ≥ 2` proved by `ringN_step_bound_attained` (from `#1833`'s `ringN_can_complete_from_every_prefix`) and `ringN_step_bound_sharp`.

### Domain, registry alignment, and limits

- **Inputs:** Symbolic `N : Nat` with `hN : 2 ≤ N`, arbitrary `w : CellWrites`, arbitrary `vals : Fin N → Fin N → Bool → ℝ`, and arbitrary `init : DistState` (no cleared-flag or `RingK21Env` premise is needed for the upper bound, so it holds both unconditionally and under `ClearedRingFlags N init`).
- **Repaired ring model and K21 geometry:** The repaired single-node ring is our own newly written single-CTA fused ring, not the upstream form (`ring_reduce_scatter_repaired.py`), modeled in `RingHandoffN.launch` with K21 with its own constexpr `N = 2` (`num_programs = 1, BLOCK_SIZE = 2`, distinct from the outer symbolic rank count `N ≥ 2`), 1 row per rank × 2 output columns, and post-GEMM scalar producer cuts.
- **Registry decisions and boundaries:**
  - **D8 / A13 and DL-31:** Each of the `2 * N * N` producers and `N` ring consumers is modeled as a whole CTA agent (`prodCta`, `ringCta`). No intra-CTA per-thread interleaving or `__syncthreads` / block-barrier lowering is claimed.
  - **DL-42 and A3:** The bound counts finite scheduler choices in the event model with abstracted spin loops (A3). It does not claim scheduler fairness, wall-clock execution time, or hardware forward progress.
  - **D7 and A2:** The launch does not add a `fence` or `quiet` beyond the T08 ring design (D7 governs calling-thread scope where used) and keeps K19 local notification (A2) and repaired NVSHMEM acquire wait unchanged; the step bound itself uses no A24 premise and no trust assumptions.
  - **Excluded scope:** No repeated-call bound (`#1274`), no mesh-path bound, no hardware per-node rank-count upper bound, no floating-point rounding claim (S3 exact real `bf16` cells), and no source-to-symbolic-`N` launch correspondence (`#1859`; `#1314` covers fixed `N = 4` per-CTA correspondence only).
- **Tool-checked alternative considered:** Tracking only per-actor PC budgets (as in `#1802`'s `StepBound.lean`) yields a loose upper bound `17 * N * N - 4 * N` (`256` at `N = 4`, `141` at `N = 3`), which over-approximates every completed run by `2 * N * N`. Tracking the per-`(r, s)` counter bonus `cntBonus` proves the exact, attained bound `15 * N * N - 4 * N` while remaining unconditional on `init` and zero-assumption.

## Concrete non-vacuous instances and sharpness controls

The public sibling client `tests/lean/dist/Tutorial08RingNStepBound.lean` (zero `open private`, registered in `lakefile.toml`, `library/lakefile.toml`, and `scripts/local_gate.sh`) instantiates `ringN_step_bound`, `ringN_completed_length`, `ringN_step_bound_attained`, and `ringN_step_bound_sharp` both symbolically for all `N ≥ 2` and on the concrete `K = 2` cleared-flag fixtures from `Tutorial08RingHandoffN` (`concreteVals`, `cleanInit`, `putCellWrites`), obtaining completed runs from the A24-free theorem `ringN_can_complete_from_every_prefix`:

| Client theorem in `VeriTile.Tests.T08RingNStepBound` | `N` | Facts proved | Trust print (`#guard_msgs`) |
| --- | --- | --- | --- |
| `symbolic_step_bound_attained` (unsigned symbolic control) | `N ≥ 2` | Completed run (`Complete f`) attaining `cs.length = 15 * N * N - 4 * N` and `cs.length ≤ 15 * N * N - 4 * N` | `none` |
| `symbolic_step_bound_sharp` (unsigned symbolic control) | `N ≥ 2` | Formal refutation: `¬ ∀ cs f, Run ... → cs.length ≤ 15 * N * N - 4 * N - 1` | `none` |
| `n3_step_bound_witness` (primary witness) | `3` | Completed run (`Complete f`) with `cs.length = 123` and `cs.length ≤ 15 * 3 * 3 - 4 * 3` | `none` |
| `n3_step_bound_sharp` (unsigned control) | `3` | Formal refutation: `¬ ∀ cs f, Run ... → cs.length ≤ 122` | `none` |
| `n4_step_bound_witness` | `4` | Completed run (`Complete f`) with `cs.length = 224` and `cs.length ≤ 256` | `none` |
| `n4_step_bound_sharp` (unsigned control) | `4` | Formal refutation: `¬ ∀ cs f, Run ... → cs.length ≤ 223` | `none` |
| `n2_step_bound_witness` | `2` | Completed run (`Complete f`) at `N - 2 = 0` boundary with `cs.length = 52` and `cs.length ≤ 15 * 2 * 2 - 4 * 2` | `none` |
| `n2_step_bound_sharp` (unsigned control) | `2` | Formal refutation: `¬ ∀ cs f, Run ... → cs.length ≤ 51` | `none` |

## Live RED mutation record

Mutated `ringN_step_bound` in `bench/dist/tutorials/T08/Proofs/RingNStepBound.lean` from `cs.length ≤ 15 * N * N - 4 * N` to `cs.length ≤ 15 * N * N - 4 * N - 1` and ran `LEAN_NUM_THREADS=12 lake build bench.dist.tutorials.T08.Proofs.RingNStepBound`:

- **Observed failure:** exited `1` with `omega could not prove the goal:` and `#axiomsClean` failure on `ringN_step_bound`, `ringN_step_bound_four`, and `ringN_step_bound_four_le_256`.
- **Revert & green rebuild:** reverted the mutation and ran `LEAN_NUM_THREADS=12 lake build bench.dist.tutorials.T08.Proofs.RingNStepBound tests.lean.dist.Tutorial08RingNStepBound`, exiting `0` with `0` errors and `0` warnings in both modules.

## Verification record

- Targeted build: `LEAN_NUM_THREADS=12 lake build bench.dist.tutorials.T08.Proofs.RingNStepBound tests.lean.dist.Tutorial08RingNStepBound` exited `0` with `0` errors and `0` warnings on both new modules.
- Axiom & sorry audit: `python3 -B scripts/check_test_sorry.py --compiled bench.dist.tutorials.T08.Proofs.RingNStepBound tests.lean.dist.Tutorial08RingNStepBound --sources bench/dist/tutorials/T08/Proofs/RingNStepBound.lean tests/lean/dist/Tutorial08RingNStepBound.lean` exited `0` (`0` test axiom declarations, no inherited `sorryAx`, sources passed proof and metaprogramming checks).
- `#axiomsClean` and `#guard_msgs in #print_trust_assumptions`: every theorem in `RingNStepBound.lean` (`20` `#axiomsClean` checks, `6` `#guard_msgs`-pinned `#print_trust_assumptions`) and `Tutorial08RingNStepBound.lean` (`8` `#axiomsClean` checks, `11` `#guard_msgs`-pinned `#print_trust_assumptions` covering all `8` client theorems plus `ringN_step_bound`, `ringN_step_bound_attained`, and `ringN_step_bound_sharp`) passes `#axiomsClean` (`[propext, Quot.sound, Classical.choice]`) and prints `none`.
- `#stmtSurfaceSubset`: verified on a temporary copy of `FrozenStatements.tsv` with the candidate row appended (`check_bench_dist_stmt_surface_subset.py`: `0` errors).
- Candidate-only witness audit: verified via `check_frozen_witnesses.py` on a temporary candidate-only table pair (`[ok] 1 witnessed`).
- Unchanged frozen base: `python3 -B scripts/check_frozen_base.py --main fork/main` exited `0` (`0` new/changed frozen rows).
- Static gate: `bash scripts/local_gate.sh --no-lean` exited `0`.

## Proposed frozen closure

Elaborated with `scripts/check_frozen_statements.py` (`jobs=1`) in read-only mode on the stacked tree (`0b8ce7011` + this PR) and compared against `documents/dist/FrozenDefinitions.tsv` at `fork/main` `5b4111531` (`5458` lines / `5455` defs), leaving all tracked frozen tables unchanged.

### Candidate statement fingerprint

| Declaration | Module | Proposed SHA-256 |
| --- | --- | --- |
| `VeriTile.Bench.T08.RingHandoffN.ringN_step_bound` | `bench.dist.tutorials.T08.Proofs.RingNStepBound` | `d2d6487a96fe5257ca51bb1ad2ae3a9284baf13d808e002f51b549ac8d7bcd54` |

### Reachable definition inventory (`1092` total; `1047` identical; `45` from `#1833`; `0` new in this PR)

- **Shared with `fork/main` `5b4111531`:** `1047` of `1092` reachable definitions match `documents/dist/FrozenDefinitions.tsv` byte-for-byte (`0` changed).
- **From `#1833` (`RingHandoffNLaunch.lean`):** `45` definitions in namespace `VeriTile.Bench.T08.RingHandoffN` (`PC`, `PC.casesOn`, `PC.ctorIdx`, `PC.prodSet`, `PC.prodStop`, `PC.prodStore`, `PC.rec`, `PC.ringPut0`, `PC.ringRunK21`, `PC.ringWaitIn`, `PC.ringWaitRed`, `addOne`, `binTag`, `cntAddr`, `colOff`, `idleSeg`, `inAddr`, `inFlagAddr`, `inReg`, `isSymm`, `launch`, `outReg`, `prod`, `prodAfterRmw`, `prodCta`, `prodLookup`, `prodProg`, `prodRmwEmit`, `prodSetEmit`, `prodStoreSeg`, `putEmit`, `redAddr`, `redFlagAddr`, `redReg`, `ring`, `ringCta`, `ringK21Seg`, `ringLookup`, `ringProg`, `ringTransfer`, `segOf`, `toRank`, `unusedProg`, `waitInEmit`, `waitRedEmit`), a strict subset of the `55` `RingHandoffN` definitions covered by `#1833` with identical hashes.
- **Newly introduced by this PR (`#1941`):** `0` definitions.

### Proposed signing rows and updates (after `#1824` and `#1833` land)

All entries below are proposals only. Replace `<date>` with the signing date and `<ID_STEP>` with the assigned `FrozenStatements.tsv` append line number in signing order (`#1824` → `#1833` → `#1898` → `#1963`; on `fork/main` `5b4111531`, `FrozenStatements.tsv` has `342` lines / `334` statement rows, ending at line `342`).

**`documents/dist/FrozenStatements.tsv`** — append one tab-separated row:

```text
VeriTile.Bench.T08.RingHandoffN.ringN_step_bound	bench.dist.tutorials.T08.Proofs.RingNStepBound	d2d6487a96fe5257ca51bb1ad2ae3a9284baf13d808e002f51b549ac8d7bcd54	<date>, list 40 item 14(a) (#1941), separate parametric model; each actor a whole CTA (D8/A13, DL-31), one launch, single-node symbolic rank count N ≥ 2 repaired ring (K19/K21; our own newly written single-CTA fused ring, not the upstream form) beside the signed N = 4 rows; post-GEMM scalar producer cut, K21 with its own constexpr N = 2 (num_programs = 1, BLOCK_SIZE = 2), 1 row per rank × 2 output columns, S3 exact real bf16 cells, no repeated-call (#1274) or mesh bound; unconditional scheduler-choice upper bound 15*N*N - 4*N (224 ≤ 256 at N = 4, finite event-model choices under A3 / DL-42, no time or fairness claim) with sharpness by the gate-checked, unsigned ringN_completed_length, ringN_step_bound_attained (from #1833's ringN_can_complete_from_every_prefix) and ringN_step_bound_sharp
```

**`documents/dist/FrozenDefinitions.tsv`** — `0` new rows beyond `#1833`; `0` changed rows.

**`documents/dist/FrozenWitnesses.tsv`** — append one witness row:

```text
VeriTile.Bench.T08.RingHandoffN.ringN_step_bound	VeriTile.Tests.T08RingNStepBound.n3_step_bound_witness	tests.lean.dist.Tutorial08RingNStepBound	Closed A24-free witness at N = 3 (obtaining its completed run from ringN_can_complete_from_every_prefix): instantiates ringN_step_bound (cs.length ≤ 15*3*3 - 4*3 = 123) and attains exact length 123 via the gate-checked, unsigned ringN_completed_length; companion unsigned symbolic controls (ringN_step_bound_attained, ringN_step_bound_sharp, exercised publicly via symbolic_step_bound_attained and symbolic_step_bound_sharp) prove attainment and refute ≤ 15*N*N - 4*N - 1 for all N ≥ 2, and concrete controls refute ≤ 122 at N = 3 (n3_step_bound_sharp), attain 224 ≤ 256 and refute ≤ 223 at N = 4 (n4_step_bound_witness, n4_step_bound_sharp), and attain 52 and refute ≤ 51 at N = 2 (n2_step_bound_witness, n2_step_bound_sharp).
```

**`documents/dist/SourceTrustPrints.tsv`** — append one row:

```text
<ID_STEP>	VeriTile.Bench.T08.RingHandoffN.ringN_step_bound	none
```

**`documents/dist/SourceTrust.tsv`** — append `,<ID_STEP>` to `signed_ids` on the `K19` and `K21` rows (so `K19` becomes `179-185,<ID_1>-<ID_7>,<ID_STEP>` and `K21` becomes `179-185,<ID_1>-<ID_7>,<ID>,<ID_STEP>`, plus `,<OWN_1>-<OWN_7>` when `#2006` lands); no change to `in_trust_print` because `ringN_step_bound` prints `none`.

**`scripts/check_source_trust.py`** — increment the signed distributed-client snapshot count by `+1` over the pre-sign total (`140` on `fork/main` `5b4111531`, adjusted for `#1833`, `#1898`, `#2006`, and any earlier landings), and regenerate `documents/generated/SourceTrust.md` on signing.

**Users.** Only `RingNStepBound.lean` and `tests/lean/dist/Tutorial08RingNStepBound.lean` reference `ringN_step_bound`. No downstream theorem depends on it.

**Signed scope.** At signing, the frozen bytes are the single `FrozenStatements.tsv` row (its Lean type hash `d2d6487a96fe5257ca51bb1ad2ae3a9284baf13d808e002f51b549ac8d7bcd54` and scope comment above), the `1092` reachable `FrozenDefinitions.tsv` entries (`1047` unchanged + `45` from `#1833`), and the single `FrozenWitnesses.tsv` row. Every limit stated in this package is reflected in the proposed `FrozenStatements.tsv` comment.
