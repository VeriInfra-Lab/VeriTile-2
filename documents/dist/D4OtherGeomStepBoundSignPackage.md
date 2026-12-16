# D4 parametric step bounds (`OtherGeomRing` and `OtherGeomA2A`) · two proposed signatures (Draft)

### 要你看的地方

1. 本草案对应 #1938（list 40 14(b)），拟为已签名的 D4 参数化模型（`FrozenStatements.tsv` 第 303–310 行）补充**两条**无条件调度步数上界定理：`OtherGeomRing.ringGeom_step_bound` 与 `OtherGeomA2A.a2aGeom_step_bound`，两者均坐落于已签名两-rank 编译行（#1802 的 120 / 104 上界）**之旁**（beside），不修改任何已签名声明或冻结表。
2. 两条定理对任意 `G : D4Geom`、任意 `persist`/`reach`/`CellWrites`/`vals` 以及任意初始 `DistState` `s₀`（无需 `ClearedRingFlags` / `ClearedA2AFlags`）均成立，且 `#print_trust_assumptions` 均为 `none`（不依赖 A21/A22）。
3. 闭式上界：`ringGeom_step_bound` 为 `G.numRanks * (5 * G.nChunks * G.numProdPerChunk + G.numRingCtas * (8 * G.nChunks * G.numRanks + 1))`；`a2aGeom_step_bound` 为 `G.numRanks * (5 * G.nChunks * G.numProdPerChunk + G.numA2ACtas * (2 * G.nChunks + 5) + 4 * G.numRanks + 2)`。
4. 在匹配 2-rank 规模时，参数化上界分别为 `88 ≤ 120`（Ring）与 `54 ≤ 104`（A2A）；独立公共客户端 `tests/lean/dist/D4OtherGeomStepBound.lean` 给出 4-rank（`geom4x6`：Ring `≤ 1640`、A2A `≤ 728`）与 2-rank 的非空完成运行见证。
5. 冻结闭包审计：449 个可达定义全部已存在于 `FrozenDefinitions.tsv` 且 SHA-256 完全一致（**0 个新增定义行**）；两组 `- 1` 紧致性变异均使 `lake build` 返回 exit 1。
6. 当前仅提交签名前草案（Draft）；批准签名后再将两行追加至 `FrozenStatements.tsv`（基线 `5a79ca45e` 下拟占第 325–326 行）、`FrozenWitnesses.tsv`、`SourceTrustPrints.tsv` 与 `SourceTrust.tsv`。

## Exact candidates

Module `bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound` (`bench/dist/moe/moe_reduce_rs/Proofs/OtherGeomStepBound.lean`). Both candidate declarations appear verbatim below.

### Candidate 1: `VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound`

Lines 284–292 of [OtherGeomStepBound.lean](../../bench/dist/moe/moe_reduce_rs/Proofs/OtherGeomStepBound.lean):

```lean
theorem ringGeom_step_bound (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) {cs : Schedule} {f : Config (RingPC G)}
    (run : Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤
      G.numRanks * (5 * G.nChunks * G.numProdPerChunk +
        G.numRingCtas * (8 * G.nChunks * G.numRanks + 1))
```

### Candidate 2: `VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound`

Lines 640–648 of [OtherGeomStepBound.lean](../../bench/dist/moe/moe_reduce_rs/Proofs/OtherGeomStepBound.lean):

```lean
theorem a2aGeom_step_bound (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) {cs : Schedule} {f : Config (A2APC G)}
    (run : Run (a2aLaunch G persist reach w vals)
      ((a2aLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤
      G.numRanks * (5 * G.nChunks * G.numProdPerChunk +
        G.numA2ACtas * (2 * G.nChunks + 5) + 4 * G.numRanks + 2)
```

### Domain, guarantees, and geometry dependence

- **Inputs and start condition.** Both theorems quantify universally over every admissible `G : D4Geom` (`numRanks ≥ 2`, positive dimensions), both `persist : Bool` variants, every `reach : ShmemReach`, every `w : CellWrites`, arbitrary real inputs `vals`, and arbitrary initial `DistState` `s₀`. Neither theorem requires `ClearedRingFlags` or `ClearedA2AFlags`, because every `step` strictly decreases a structural per-actor remaining-choice weight and neither launch ever emits `.initiate` (so `pending = []` along every run).
- **Closed-form choice budget.**
  - In `ringLaunch`: each of the `G.numRanks * G.nChunks * G.numProdPerChunk` producer CTAs takes at most `5` scheduler choices (`prodStore`, counter RMW, `prodSetFlag`, flag SET, `prodResetCnt`), and each of the `G.numRanks * G.numRingCtas` ring consumer CTAs takes at most `8 * G.nChunks * G.numRanks + 1` scheduler choices (`2` for `ringWaitFlag` + `6` for round `0` + `8 * (G.numRanks - 1)` for rounds `1 .. G.numRanks - 1` per chunk, plus `1` for `ringDone`).
  - In `a2aLaunch`: each of the `G.numRanks * G.nChunks * G.numProdPerChunk` producer CTAs takes at most `5` choices; CTA `0` on each of the `G.numRanks` ranks takes at most `2 * G.nChunks + 4 * G.numRanks + 7` choices (`a2aInit`, `nChunks` scatters + waits/barrier-add, `a2aBarSetFlag`, `a2aBarWait`, `numRanks` K11 set groups + `numRanks` K11 clear groups, `a2aHostSum`); each of the `G.numRanks * (G.numA2ACtas - 1)` nonzero A2A CTAs takes at most `2 * G.nChunks + 5` choices (skipping `a2aBarWait`, K11, and `a2aHostSum`). Summing with `G.numA2ACtas ≥ 1` gives `G.numRanks * (5 * G.nChunks * G.numProdPerChunk + G.numA2ACtas * (2 * G.nChunks + 5) + 4 * G.numRanks + 2)`.
  - Each tile computation (`prodStoreSeg`, `ringComputeSeg`, `a2aScatterSeg`, `a2aHostSumSeg`) is a single atomic `Segment` per CTA per chunk/round, so both bounds depend only on `(G.numRanks, G.nChunks, G.numProdPerChunk, G.numRingCtas)` / `(G.numRanks, G.nChunks, G.numProdPerChunk, G.numA2ACtas)` and are independent of `G.tokensPerRank`, `G.topk`, `G.nPerChunk`, `G.blockM`, and `G.blockN`.
- **Trust assumptions and proof boundary.** Both proofs use `VeriTile.Dist.Run.length_le_of_decreasing` directly without invoking `RingInv`, `A2AInv`, A21 (`d4_ring_signal_fence_cumulative`), or A22 (`d4_ring_signal_wait_acquire`). `#print_trust_assumptions` prints `none` on every theorem in `OtherGeomStepBound.lean` and `D4OtherGeomStepBound.lean`. Source interpretation retains the existing D4 whole-CTA model boundaries (**D8 / A13**, DL-31, and the D4 source assumptions on `SourceTrust.tsv:27`).
- **Relation to the signed two-rank rows.** These parametric step bounds sit **beside** the signed two-rank compiled bounds (`RingConsumerComplete.run_length_le ≤ 120`, `A2AConsumerMeasure.run_length_le ≤ 104`) and **beside** the signed parametric rows `303–310`. No launch, memory, event, or execution correspondence is claimed between the abstract parametric whole-CTA launches (`ringLaunch`, `a2aLaunch`) and the compiled two-rank slices (`RingConsumerLaunch.launch`, `A2AConsumerSound.launch`), and no hardware execution-time or scheduler-fairness claim is made (DL-42).

### Comparison with `#1802` at the two-rank geometry

Both specialization lemmas are proved in `OtherGeomStepBound.lean` (`ringGeom_step_bound_twoRanks` at line 363, `a2aGeom_step_bound_twoRanks` at line 723) and instantiated in `tests/lean/dist/D4OtherGeomStepBound.lean`:

| Launch | `#1802` fixed 2-rank compiled bound | Parametric bound at matching 2-rank actor counts | Relation & one-line explanation |
| --- | --- | --- | --- |
| Ring | `120` (`RingConsumerComplete.run_length_le`) | `88` (`numRanks = 2`, `nChunks = 1`, `numProdPerChunk = 2`, `numRingCtas = 2`) | `88 ≤ 120`: the compiled 2-rank ring launch models extra compiled segment cuts and per-stage CTA barriers (8 per producer, 22 per ring CTA vs 5 per producer, 17 per ring CTA in the abstract whole-CTA model). |
| A2A | `104` (`A2AConsumerMeasure.run_length_le`) | `54` (`numRanks = 2`, `nChunks = 1`, `numProdPerChunk = 2`, `numA2ACtas = 1`) | `54 ≤ 104`: the compiled 2-rank A2A launch decomposes K11 into two thread-lane agents per rank with A14 entry/exit handoff and `__syncthreads` barriers (12 per CTA, 14 per lane, 6 per producer), whereas `a2aLaunch` runs K11 directly on whole-CTA agent `0` and folds `a2aHostSum` into one segment. |

## Non-vacuity through the public client

Sibling public client [D4OtherGeomStepBound.lean](../../tests/lean/dist/D4OtherGeomStepBound.lean) (`namespace VeriTile.Tests.D4OtherGeomStepBound`, zero `open private`, registered in `lakefile.toml`, `library/lakefile.toml`, and `scripts/local_gate.sh`) instantiates both candidates on concrete `putCellWrites`, `reach := .ownRank`, and both `persist ∈ {false, true}`:

| Client theorem in `VeriTile.Tests.D4OtherGeomStepBound` | Geometry | Facts proved (`#print_trust_assumptions`: `none`) |
| --- | --- | --- |
| `d4_geom4x6_ring_step_bound` | `geom4x6`: 4 ranks × 3 tokens, top-2, 2 chunks, N=4, 2 producers/chunk, 6 ring CTAs/rank, 16 A2A CTAs/rank | Every run from `zeroState 4` satisfies `cs.length ≤ 1640`, and an actual non-empty completed run (`Complete f ∧ 1 ≤ cs.length ∧ cs.length ≤ 1640`) exists via `ringGeom_can_complete`, with zero A21/A22. |
| `d4_geom4x6_a2a_step_bound` | `geom4x6` (same 4-rank geometry) | Every run from `zeroState 4` satisfies `cs.length ≤ 728`, and an actual non-empty completed run (`Complete f ∧ 1 ≤ cs.length ∧ cs.length ≤ 728`) exists via `a2aGeom_can_complete`, with zero A21/A22. |
| `d4_geom2_ring_step_bound` | `geom2Ring`: 2 ranks × 1 token, top-2, 1 chunk, N=1, 2 producers/chunk, 2 ring CTAs/rank, 1 A2A CTA/rank | Every run from `zeroState 2` satisfies `cs.length ≤ 88 ∧ 88 ≤ 120`, and a non-empty completed run (`1 ≤ cs.length ≤ 88`) exists. |
| `d4_geom2_a2a_step_bound` | `geom2Ring` (`numA2ACtas = 1`) | Every run from `zeroState 2` satisfies `cs.length ≤ 54 ∧ 54 ≤ 104`, and a non-empty completed run (`1 ≤ cs.length ≤ 54`) exists. |

## Live RED mutation record

Two single-line mutations were tested directly against `bench/dist/moe/moe_reduce_rs/Proofs/OtherGeomStepBound.lean` with `LEAN_NUM_THREADS=12 lake build bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound`:

1. **Mutation 1 (Ring bound `- 1`):** subtracting `1` from the bound in `ringGeom_step_bound` failed with exit code `1` at `OtherGeomStepBound.lean:354:19` (`Application type mismatch` where initial weight `ringWeight G start` equals the unmutated bound) and `OtherGeomStepBound.lean:374:9`.
2. **Mutation 2 (A2A bound `- 1`):** subtracting `1` from the bound in `a2aGeom_step_bound` failed with exit code `1` at `OtherGeomStepBound.lean:714:19` (`Application type mismatch` where initial weight `a2aWeight G start` equals the unmutated bound) and `OtherGeomStepBound.lean:734:9`.
3. **Revert & GREEN rebuild:** restoring the exact file and rebuilding `bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound tests.lean.dist.D4OtherGeomStepBound` exited `0` (`Build completed successfully`, 0 errors, 0 warnings).

*(Note: when `G.numProdPerChunk = 1` and `G.numRingCtas = 1` or `G.numA2ACtas = 1`, every completed run from a cleared state takes literally `ringWeight G start` or `a2aWeight G start` choices, so the `- 1` bound is also semantically false.)*

## Verification record

- `LEAN_NUM_THREADS=12 lake build bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound tests.lean.dist.D4OtherGeomStepBound` exited `0` with 0 errors and 0 warnings in both modules.
- `#stmtSurfaceSubset` passed (`statement's project surface ⊆ allowlist ✓`) for both `ringGeom_step_bound` and `a2aGeom_step_bound`.
- `#axiomsClean` passed on all 4 theorems in `OtherGeomStepBound.lean` and all 4 client theorems in `D4OtherGeomStepBound.lean` (axiom footprint ⊆ `[propext, Quot.sound, Classical.choice]`).
- `#guard_msgs in #print_trust_assumptions` pinned `none` on all 4 theorems in `OtherGeomStepBound.lean` and all 8 audited theorems in `D4OtherGeomStepBound.lean`.

## Proposed frozen closure

Evaluated on `fork/main` base `5a79ca45e` using the read-only `elaborate` helper of `scripts/check_frozen_statements.py` (`jobs=1`):

| Candidate statement | Declaring module | Proposed statement SHA-256 | Trust print |
| --- | --- | --- | --- |
| `VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound` | `bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound` | `49b7d09ed6b9f5bbea6d5e7423d4719b8444c8fa04db53170cccbceca23f46bf` | `none` |
| `VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound` | `bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound` | `2e73deebbd4bf5232f56a8968d2f5af4d382178c0b48120ba91235cf98825082` | `none` |

Reproduction snippet from repository root:

```python
import check_frozen_statements as f

candidates = [
    ("VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound",
     "bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound", "", ""),
    ("VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound",
     "bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound", "", ""),
]
old = dict(f.read(f.DEFINITIONS, f.DEFINITION_HEADER)[1].values())
rows, deps, _ = f.elaborate(candidates, jobs=1)
assert all(old[n] == deps[n] for n in old.keys() & deps.keys())
for n, _, _, _ in candidates:
    print(n, rows[n])
print("reachable:", len(deps), "new:", len(deps.keys() - old.keys()))
```

Of **449** reachable definitions across both statements, all **449** exist in `documents/dist/FrozenDefinitions.tsv` with identical SHA-256 digests (**0 mismatches, 0 newly covered definitions**).

### Proposed signing rows on `fork/main` (`5a79ca45e`)

Baseline counts on `5a79ca45e` (`5a79ca45e94d2a91213d838261ec40bf62127c61`):
- `documents/dist/FrozenStatements.tsv`: 324 lines (316 signed statement rows); proposed append lines **325–326** (shift down if in-flight sign packages land first).
- `documents/dist/FrozenDefinitions.tsv`: 5,452 lines (5,449 recorded definition rows); **0 new rows**.
- `documents/dist/FrozenWitnesses.tsv`: 321 lines (316 witness rows); proposed append lines **322–323**.
- `documents/dist/SourceTrustPrints.tsv`: 124 lines (122 recorded trust-print rows); proposed append lines **125–126** (IDs `325`, `326`).
- `documents/dist/SourceTrust.tsv`: D4 is on line **27** (`signed_ids = 272-277,303-310`).
- `scripts/check_source_trust.py`: expected signed distributed client count (`122` → `124` on `5a79ca45e`, adjusted for any signatures landing first).

Replace `<date>` with the approval date and adjust line IDs if another signature lands before these rows.

**FrozenStatements.tsv** — append two tab-separated rows (lines 325–326):

```text
VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound	bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound	49b7d09ed6b9f5bbea6d5e7423d4719b8444c8fa04db53170cccbceca23f46bf	<date>, D4 parametric step bound (#1938, list 40 item 14(b)), D4 moe_reduce_rs repaired ring launch, separate parametric model: every admissible D4Geom (at least two ranks, positive dimensions), either persistence choice, either reach, arbitrary CellWrites, vals, and initial DistState (no ClearedRingFlags premise): every run has length at most numRanks * (5 * nChunks * numProdPerChunk + numRingCtas * (8 * nChunks * numRanks + 1)); zero A21/A22 trust assumptions (none); sits beside the signed two-rank compiled bound (120) and signed parametric rows 303–306 with no launch, memory, event or execution correspondence to the compiled rows; no execution-time or scheduler-fairness claim (DL-42)
VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound	bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound	2e73deebbd4bf5232f56a8968d2f5af4d382178c0b48120ba91235cf98825082	<date>, D4 parametric step bound (#1938, list 40 item 14(b)), D4 moe_reduce_rs repaired all-to-all launch, separate parametric model: every admissible D4Geom (at least two ranks, positive dimensions), either persistence choice, either reach, arbitrary CellWrites, vals, and initial DistState (no ClearedA2AFlags premise): every run has length at most numRanks * (5 * nChunks * numProdPerChunk + numA2ACtas * (2 * nChunks + 5) + 4 * numRanks + 2); zero trust assumptions (none); sits beside the signed two-rank compiled bound (104) and signed parametric rows 307–310 with no launch, memory, event or execution correspondence to the compiled rows; no execution-time or scheduler-fairness claim (DL-42)
```

**FrozenDefinitions.tsv** — no changes (**0 new rows**; all 449 reachable definitions are recorded with matching digests).

**FrozenWitnesses.tsv** — append two tab-separated rows (lines 322–323):

```text
VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound	VeriTile.Tests.D4OtherGeomStepBound.d4_geom4x6_ring_step_bound	tests.lean.dist.D4OtherGeomStepBound	4 ranks × 3 tokens, top-2, 2 chunks, 2 producers/chunk, 6 ring CTAs and 16 A2A CTAs per rank (geom4x6), own-rank reach, putCellWrites, either persistence choice: every ring run from zeroState 4 has length at most 1640, and a non-empty completed run exists, with zero A21/A22.
VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound	VeriTile.Tests.D4OtherGeomStepBound.d4_geom4x6_a2a_step_bound	tests.lean.dist.D4OtherGeomStepBound	4 ranks × 3 tokens, top-2, 2 chunks, 2 producers/chunk, 6 ring CTAs and 16 A2A CTAs per rank (geom4x6), own-rank reach, putCellWrites, either persistence choice: every all-to-all run from zeroState 4 has length at most 728, and a non-empty completed run exists, with zero A21/A22.
```

**SourceTrustPrints.tsv** — append two rows (lines 125–126):

```text
325	VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound	none
326	VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound	none
```

**SourceTrust.tsv** — on line 27 (`D4`), append `,325-326` to `signed_ids` (`272-277,303-310` → `272-277,303-310,325-326`), keeping `272-273,305-306=registry:A21,registry:A22` unchanged (both new rows print `none`).

**scripts/check_source_trust.py** — update the expected signed distributed client count (`122` → `124` on `5a79ca45e`, adjusted for any earlier landings).

**Users.** Only `OtherGeomStepBound.lean` (its two-rank specializations) and `tests/lean/dist/D4OtherGeomStepBound.lean` reference these two candidates. No downstream theorem depends on them.

This Draft package requests two statements. It records no signature, modifies no frozen table, and makes no ledger change.
