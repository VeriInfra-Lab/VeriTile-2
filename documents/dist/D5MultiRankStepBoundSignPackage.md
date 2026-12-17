# D5 parametric MultiRank step bound · one proposed signature

### 要你看的地方

1. 对应 #1939（owner list 40 item 14(b)）：请求审议是否签署 **1 条新增定理** `VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound`；基准为 `fork/main` `ef5724611`。
2. 结论针对已签署的参数化多卡 D5 模型 `repMultiRankLaunch`（行 311–314，PR #1805 已合并，#1788 已关闭），置于已签署行**旁侧**，不修改任何已签署语句、冻结定义或两卡 D5 行（228–238）。
3. 对任意几何 `g : Geo`（`R ≥ 2, C ≥ 1, T ≥ 1, K ≥ 1, P ≥ 1`）、任意 `Inputs g` / `ShmemReach` / `CellWrites` 及 `ClearedFlags g init`，每条有限执行的前缀步数满足精确上界 `g.R * g.C * (3 * g.K + 2) + g.R * (g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1))`。
4. 该上界的紧致性由同模块内未签署、门禁检查的 `multiRank_complete_steps` 与 `multiRank_step_bound_sharp` 证明（每条完成执行的长度等于该上界），且公开客户端在 `R = 4`（`geo4`，上界 `312`）与 `R = 8`（`geo8`，上界 `384`）均给出非空完成见证与减一反证（`311` / `383` 不可成立）。
5. 复用 #1802（已合并）在 `VeriTile/Dist/FiniteRuns.lean:23–31` 提供的 `Run.length_le_of_decreasing` 与 `CanCompleteFromEveryPrefix.complete_of_no_step`；不使用任何公平性、时间或硬件前进假设。
6. 信任打印经 `#guard_msgs` 钉死且全部为 `none`，公理足迹仅含 `[propext, Quot.sound, Classical.choice]`；语句涉及的 406 条可达定义全部在 `FrozenDefinitions.tsv` 中存在且指纹一致（**0 条新增定义**）。
7. 保持所有现有模型边界：独立参数化抽象整 CTA 模型、单次启动、每 CTA 单段覆盖全部 `g.T` 个 token（因此 `g.T` 不出现在步数上界中；按 D8 / A13 与 D5 已有源假设 A1、A3、A8、A9、A14、D5、D6、N5′ 解读），不建立到源码或两卡行的精化。
8. 若签署，按既有队列顺位（`#1898` 拟占第 356 行）拟在 `FrozenStatements.tsv`（`ef5724611` 上共 324 行）占第 **357** 行（若 `#1953` 先于本 PR 签署则顺延为第 **359** 行），在 `FrozenWitnesses.tsv` 追加对应见证行，在 `SourceTrustPrints.tsv` 追加 ID **357**（`none`），并将 `SourceTrust.tsv` 第 28 行 D5 的 `signed_ids` 同步为 `228-238,311-314,357`（同时在签署时将 `scripts/check_source_trust.py` 计数 `+1`）。

## Exact candidate

Module `bench.dist.moe.moe_reduce_ar.Proofs.MultiRankStepBound`, namespace `VeriTile.Bench.MoeReduceAR.MultiRank`. The following declaration is verbatim from `bench/dist/moe/moe_reduce_ar/Proofs/MultiRankStepBound.lean` (lines 774–787).

```lean
theorem multiRank_step_bound (g : Geo) (inp : Inputs g) (reach : ShmemReach) (w : CellWrites)
    {init : DistState} (hclr : ClearedFlags g init)
    {sched : Schedule} {final : Config (PC g)}
    (hrun : Run (repMultiRankLaunch g inp reach w)
      ((repMultiRankLaunch g inp reach w).initial init) sched final) :
    sched.length ≤
      g.R * g.C * (3 * g.K + 2) + g.R * (g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1)) := by
  let I : Config (PC g) → Nat → Prop :=
    fun s n => ∃ gh, MultiRankInv g inp reach w init gh s ∧ exactMeasure gh = n
  refine Run.length_le_of_decreasing I ?_ hrun ⟨initGhost g, multiRankInv_init inp reach w hclr,
    exactMeasure_init g⟩
  rintro s n c u ⟨gh, hi, rfl⟩ hs
  obtain ⟨gh', hi', hdec⟩ := multiRank_step_exact hi hs
  exact ⟨exactMeasure gh', by omega, gh', hi', rfl⟩
```

### Domain, exact step accounting, and guarantees

- **Start condition and inputs.** Identical to the signed parametric D5 `MultiRank` rows 312–314 (`documents/dist/FrozenStatements.tsv:312-314`): any `g : Geo` (`R ≥ 2`, `C ≥ 1`, `T ≥ 1`, `K ≥ 1`, `P ≥ 1`), any `inp : Inputs g`, either `reach : ShmemReach`, any `w : CellWrites`, and any `init : DistState` satisfying `ClearedFlags g init` (`bench/dist/moe/moe_reduce_ar/Proofs/MultiRank.lean:209-214`).
- **Exact per-step decrement.** Each step of `repMultiRankLaunch` is one scheduler choice (segment execution or event-group firing; `pending = []` holds throughout so no deliveries occur).
  - Each `(r, ch)` producer group (`g.K` producers) executes `3 * g.K + 2` choices: `5` choices for the unique last producer that observes `old = g.K - 1`, publishes `gemm_done_flag[r, ch]`, and resets `gemm_counter[r, ch]`, plus `3` choices for each of the remaining `g.K - 1` non-last producers. Across `g.R` ranks and `g.C` chunks this totals `g.R * g.C * (3 * g.K + 2)`.
  - On each rank `r`, elected consumer CTA `pZero g` executes `1 + g.C * (12 + 2 * g.R)` choices (initial segment plus per-chunk GEMM wait, local reduce, pre-barrier arrive/wait, `topk_done_ptr` publish, `g.R` peer polls, post-barrier arrive/wait, and allreduce). Each of the remaining `g.P - 1` nonzero consumer CTAs skips publish and the `g.R` peer polls, executing `10 * g.C + 1` choices. Per rank this totals `g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1)`, and across `g.R` ranks `g.R * (g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1))`.
- **Upper bound and sharpness.** `multiRank_step_bound` invokes `VeriTile.Dist.Run.length_le_of_decreasing` (`VeriTile/Dist/FiniteRuns.lean:23-31`) on the exact remaining-choice measure, which drops by identically `1` on every legal step and equals `0` at every `Complete` state. Accompanying unsigned theorems in the same module prove exact equality for every completed run (`multiRank_complete_steps`), existence of a completed race-free run attaining the exact bound (`multiRank_step_bound_sharp`), and completeness of every terminal finite prefix (`multiRank_complete_of_no_step` via `VeriTile.Dist.CanCompleteFromEveryPrefix.complete_of_no_step`, `VeriTile/Dist/FiniteRuns.lean:12-19`).

### Scope and source boundary

This theorem sits **beside** the signed parametric D5 `MultiRank` rows 311–314 (`documents/dist/FrozenStatements.tsv:311-314`), **beside** the signed two-rank D5 rows 228–238 (`documents/dist/FrozenStatements.tsv:228-238`), and **beside** the two-rank D5 step bounds (`bench/dist/moe/moe_reduce_ar/Proofs/ScaledStepBound.lean:153-191`, `bench/dist/moe/moe_reduce_ar/Proofs/UnifiedStepBound.lean:141-155`). It does not imply or replace any of those rows, and no launch, memory, event, or execution correspondence is proved between the parametric model and the two-rank launches.

The following limits are part of the proposed reading:

- **Event-model step count only (DL-42, #275, #276).** The bound counts scheduler choices in the shared `VeriTile/Dist` event model with abstracted spin-wait loops (A3). It proves no execution-time bound, no scheduler fairness, and no hardware forward-progress guarantee.
- **Abstract whole-CTA model (D8 / A13).** `repMultiRankLaunch` is a hand-written parametric `Dist.Launch` with whole-CTA actors (`cons`, `prod`), not compiled from Triton-distributed frontend IR. Because each producer and consumer data segment processes all `g.T` tokens in one atomic segment, `g.T` does not appear in the step bound.
- **Source assumptions unchanged.** Source interpretation retains the existing D5 assumptions in `documents/dist/SourceTrust.tsv:28` (`A1`, `A3`, `A8`, `A9`, `A14`, `D5`, `D6`, `D8`, `N5′`, `H` at `D5:673`, `J` at `D5:674`; no repeated-call `A18` analogue). A trust print of `none` (pinned via `#guard_msgs`) covers registered Lean trust premises only and does not certify external source or hardware assumptions.
- **Unchanged boundaries.** Machine floating-point rounding, compiled multi-rank frontend bodies, non-cooperative fallback, repeated-call reuse, and physical GPU execution remain outside this claim.

## Non-vacuity and sharpness through the public client

The sibling public client `tests/lean/dist/D5MultiRankStepBound.lean` (`namespace VeriTile.Tests.D5MultiRankStepBound`) uses only public exports (zero `open private`) and instantiates `multiRank_step_bound` on the exact `R = 4` (`geo4`) and `R = 8` (`geo8`) fixtures from `tests/lean/dist/D5MultiRank.lean:59-235` at `directWrites` (`putCellWrites`).

| Client theorem in `VeriTile.Tests.D5MultiRankStepBound` | Instance | Facts proved |
| --- | --- | --- |
| `r4_step_bound` | `geo4`: `R = 4, C = 2, T = 2, K = 2, P = 2`, either `ShmemReach`, `sampleInit4` | Every finite run satisfies `sched.length ≤ 312`. |
| `r4_ownRank_witness` / `r4_global_witness` | `geo4`, `.ownRank` and `.global` | Exhibits a completed run from `sampleInit4` with `sched.length = 312` and `sched.length ≤ 312`. |
| `r4_bound_not_311` | `geo4`, either `ShmemReach` | Proves `¬ (∀ sched final, Run ... → sched.length ≤ 311)` (formal sharpness at `R = 4`). |
| `r4_complete_of_no_step` | `geo4`, either `ShmemReach` | Every terminal finite prefix is `Complete`. |
| `r8_step_bound` | `geo8`: `R = 8, C = 1, T = 1, K = 2, P = 2`, either `ShmemReach`, `sampleInit8` | Every finite run satisfies `sched.length ≤ 384`. |
| `r8_ownRank_witness` / `r8_global_witness` | `geo8`, `.ownRank` and `.global` | Exhibits a completed run from `sampleInit8` with `sched.length = 384` and `sched.length ≤ 384`. |
| `r8_bound_not_383` | `geo8`, either `ShmemReach` | Proves `¬ (∀ sched final, Run ... → sched.length ≤ 383)` (formal sharpness at `R = 8`). |
| `r8_complete_of_no_step` | `geo8`, either `ShmemReach` | Every terminal finite prefix is `Complete`. |

The proposed witness for later registration in `FrozenWitnesses.tsv` is `VeriTile.Tests.D5MultiRankStepBound.r4_ownRank_witness` in `tests.lean.dist.D5MultiRankStepBound` (with `r8_ownRank_witness` and `.global` variants co-located in the same registered client).

## Live RED mutation record

To confirm that the proof fails when the bound is tightened by `1`, `multiRank_step_bound` was temporarily mutated by replacing the RHS bound with `... - 1`. Building `bench.dist.moe.moe_reduce_ar.Proofs.MultiRankStepBound` exited `1` with an application type mismatch at `exactMeasure_init g` (expected `exactMeasure (initGhost g) = ... - 1`, actual `exactMeasure (initGhost g) = ...`). Reverting the mutation and rebuilding both `bench.dist.moe.moe_reduce_ar.Proofs.MultiRankStepBound` and `tests.lean.dist.D5MultiRankStepBound` succeeded with exit `0`, zero errors, and zero warnings.

## Verification record

- `tests.lean.dist.D5MultiRankStepBound` is registered in `lakefile.toml`, `library/lakefile.toml`, and `scripts/local_gate.sh` (alongside `bench.dist.moe.moe_reduce_ar.Proofs.MultiRankStepBound`).
- Both `bench/dist/moe/moe_reduce_ar/Proofs/MultiRankStepBound.lean` and `tests/lean/dist/D5MultiRankStepBound.lean` check `#axiomsClean` on every theorem and pin `#print_trust_assumptions` via `#guard_msgs`.
- Observed axiom footprints and pinned trust prints:

```text
VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_complete_steps: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound_sharp: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_complete_of_no_step: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Tests.D5MultiRankStepBound.r4_step_bound: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Tests.D5MultiRankStepBound.r4_ownRank_witness: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Tests.D5MultiRankStepBound.r4_global_witness: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Tests.D5MultiRankStepBound.r4_bound_not_311: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Tests.D5MultiRankStepBound.r4_complete_of_no_step: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Tests.D5MultiRankStepBound.r8_step_bound: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Tests.D5MultiRankStepBound.r8_ownRank_witness: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Tests.D5MultiRankStepBound.r8_global_witness: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Tests.D5MultiRankStepBound.r8_bound_not_383: [propext, Quot.sound, Classical.choice] | trust: none
VeriTile.Tests.D5MultiRankStepBound.r8_complete_of_no_step: [propext, Quot.sound, Classical.choice] | trust: none
```

- `MultiRankStepBound.lean` includes an active `#stmtSurfaceSubset VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound ⊆ [...]` check (`statement's project surface ⊆ allowlist ✓`), ready for `scripts/check_bench_dist_stmt_surface_subset.py` upon signing.
- Targeted checks run: `lake build bench.dist.moe.moe_reduce_ar.Proofs.MultiRankStepBound tests.lean.dist.D5MultiRankStepBound`, `check_test_sorry.py --compiled ... --sources`, `check_frozen_base.py --main fork/main`, `check_sys_transfer_launches.py`, `check_counting_edges.py`, `check_assumption_citers.py`, `check_bench_dist_stmt_surface_subset.py`, `check_bench_staging_imports.py`, `check_docs.py`, and `bash scripts/local_gate.sh --no-lean`.

## Proposed frozen closure

The proposed statement SHA-256 fingerprint is `c622ae4f543b94f2592c3f818791693a67c03b63883b5c33538879bd6bfb4d00`, recomputed with the read-only `elaborate` helper of `scripts/check_frozen_statements.py` (1 worker) against `fork/main` `ef5724611` (`ef57246111c0e4f774746bae43a150be4096f49a`).

```python
import check_frozen_statements as f

name = "VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound"
module = "bench.dist.moe.moe_reduce_ar.Proofs.MultiRankStepBound"
old = dict(f.read(f.DEFINITIONS, f.DEFINITION_HEADER)[1].values())
rows, deps, _ = f.elaborate([(name, module, "", "")], jobs=1)
assert all(old[n] == deps[n] for n in old.keys() & deps.keys())
print(rows[name], len(deps), len(deps.keys() - old.keys()))
```

Of **406** reachable definitions, all **406** appear in `documents/dist/FrozenDefinitions.tsv` with identical SHA-256 fingerprints, and **0** new definitions are added. Relative to `fork/main` `ef5724611`, `python3 -B scripts/check_frozen_base.py --main fork/main` reports 316 statement rows (324 lines in `FrozenStatements.tsv`) and 5,449 definition rows (5,452 lines in `FrozenDefinitions.tsv`).

### Proposed signing rows and users

The following entries are proposals only. On `fork/main` `ef5724611`, `documents/dist/FrozenStatements.tsv` ends at line 324 (316 signed statements) and the in-flight signing order fills lines `325–356` (ending with `#1898` at 356). Proposed position for `#1952`: **`FrozenStatements.tsv` row 357** and **`SourceTrustPrints.tsv` ID 357** (if `#1953` precedes `#1952`, shift to row **359**; adjust line IDs to the actual append line at signing and replace `<date>` with the approval date).

**FrozenStatements.tsv** — append one tab-separated row (proposed row **357**, or **359** if `#1953` lands first):

```text
VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound	bench.dist.moe.moe_reduce_ar.Proofs.MultiRankStepBound	c622ae4f543b94f2592c3f818791693a67c03b63883b5c33538879bd6bfb4d00	<date>, D5 parametric MultiRank step bound (#1939, owner list 40 item 14(b)), separate parametric model; each actor a whole CTA, one launch, one segment per CTA step (so g.T does not appear), beside signed parametric D5 MultiRank rows 311–314 and signed two-rank D5 rows 228–238: every MultiRank.Geo (R ≥ 2, C ≥ 1, T ≥ 1, K ≥ 1, P ≥ 1), Inputs g, ShmemReach, CellWrites, from ClearedFlags g init: every finite run of repMultiRankLaunch has sched.length ≤ g.R * g.C * (3 * g.K + 2) + g.R * (g.P * (10 * g.C + 1) + 2 * g.C * (g.R + 1)) (sharpness proved by the gate-checked, unsigned multiRank_step_bound_sharp and multiRank_complete_steps; event-model scheduler choices only, no fairness, time bound, hardware progress, rounding, or refinement to source or two-rank launches)
```

**FrozenDefinitions.tsv** — **no rows added** (0 new definitions; all 406 reachable definitions match).

**FrozenWitnesses.tsv** — append one row:

```text
VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound	VeriTile.Tests.D5MultiRankStepBound.r4_ownRank_witness	tests.lean.dist.D5MultiRankStepBound	4 ranks, 2 chunks, 2 tokens, top-2, 2 CTAs (geo4) with sampleInputs4 from sampleInit4 (ClearedFlags), own-rank reach, directWrites: exhibits a completed run with sched.length = 312 matching the exact step bound (companion r8_ownRank_witness attains 384 on geo8; r4_bound_not_311 and r8_bound_not_383 refute bound - 1).
```

**SourceTrustPrints.tsv** — append one row (proposed ID **357**, matching the `FrozenStatements.tsv` append line):

```text
357	VeriTile.Bench.MoeReduceAR.MultiRank.multiRank_step_bound	none
```

**SourceTrust.tsv** — update D5 (`documents/dist/SourceTrust.tsv:28`) `signed_ids` to append `,357` (`228-238,311-314` → `228-238,311-314,357`, adjusted to actual append line). Retain all existing D5 source assumptions unchanged. At signing, increment the distributed-client count check in `scripts/check_source_trust.py` by `+1` (`122` on `ef5724611`, adjusted for earlier landings).

**Users.** Only `tests/lean/dist/D5MultiRankStepBound.lean` uses the candidate. No signed theorem depends on it.

This package requests one statement. It records no signature, modifies no frozen table, and makes no ledger change.
