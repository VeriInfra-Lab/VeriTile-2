# D4 exact parametric step bounds (`OtherGeomRing` and `OtherGeomA2A`) · two proposed signatures (Draft)

### 要你看的地方

1. 本草案对应 #1938（list 40 14(b)），按协调员 Tier-A 选项 A 决议，为已签名的 D4 参数化模型（`FrozenStatements.tsv` 第 303–310 行）补充**两条**精确调度步数上界定理：`OtherGeomRing.ringGeom_step_bound` 与 `OtherGeomA2A.a2aGeom_step_bound`。两者均坐落于已签名两-rank 编译启动（第 272–274 行 Ring、第 275–277 行 A2A）上经门禁检查的未签名 `#1802` 上界（`120`：`RingConsumerComplete.run_length_le`；`104`：`A2AConsumerMeasure.run_length_le`）及已签名参数化行 303–310 **之旁**（beside），不修改任何已签名声明或冻结表。
2. 两条定理采用与已签行 304/308 相同的初始清零前提（`ClearedRingFlags G s₀` / `ClearedA2AFlags G s₀`），对任意 `G : D4Geom`、任意 `persist`/`reach`/`CellWrites`/`vals` 均成立，且 `#print_trust_assumptions` 均为 `none`（不依赖 A21/A22；经 `#guard_msgs` 固定）。
3. 借助反例不可逾越的计数感知幽灵度量（每个计数器组至多一个最后到达者），精确闭式上界为：Ring `G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) + G.numRingCtas * (4 * G.nChunks * G.numRanks + 1) + 4 * G.nChunks * G.numRanks)`；A2A `G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) + G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 4)`。
4. 门禁检查的未签名伴随定理证明每条完成运行（`Complete f`）的步数**严格等于**上述上界（`ringGeom_complete_steps`、`a2aGeom_complete_steps`），并借助已签名第 304 / 308 行（`ringGeom_can_complete` / `a2aGeom_can_complete`）对任意合法几何 `G : D4Geom` 符号化证明达到上界且形式反驳 `上界 - 1`（`ringGeom_step_bound_sharp`、`a2aGeom_step_bound_sharp`）；零 `open private` 的公共客户端 `tests/lean/dist/D4OtherGeomStepBound.lean` 给出 4-rank（`geom4x6`：Ring 达到 `984` 并形式反驳 `≤ 983`，A2A 达到 `592` 并形式反驳 `≤ 591`）与 2-rank（`geom2Ring`：Ring 达到 `68 ≤ 120` 并反驳 `≤ 67`，A2A 达到 `50 ≤ 104` 并反驳 `≤ 49`）的完成运行见证。
5. 冻结闭包审计（基线 `fork/main` `2a4b7a91e`）：452 个可达定义全部存在于 `FrozenDefinitions.tsv` 且 SHA-256 完全一致（**0 个变更、0 个新增定义行**）；两组 `- 1` 实测变异均使 `lake build` 返回 exit 1，且在语义上被上述精确等式定理、符号化紧致性定理与客户端反驳定理共同证伪。
6. 按约定顺序（`#1898` 占第 356 行、`#1952` 占第 357 行），本包拟将两行追加至 `FrozenStatements.tsv` 第 **358（Ring）–359（A2A）** 行（若 `#1882` 选选项 (a) 则第 353 行后顺减 2 为 **356–357** 行；签名人以实际追加行号为准），同步更新 `FrozenWitnesses.tsv`、`SourceTrustPrints.tsv`（ID `358`、`359`，均为 `none`；`#1882` 选项 (a) 下为 `356`、`357`）、`SourceTrust.tsv` 第 27 行 D4 `signed_ids`（追加 `,358-359`，选项 (a) 下为 `,356-357`）与 `scripts/check_source_trust.py` 计数（`+2`）；两行签名说明均载明 `separate parametric model; each actor a whole CTA, one launch` 及未签名伴随定理的紧致性归属。

## Exact candidates

Module `bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound` (`bench/dist/moe/moe_reduce_rs/Proofs/OtherGeomStepBound.lean`). Both candidate declarations appear verbatim below.

### Candidate 1: `VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound`

Lines 1213–1221 of [OtherGeomStepBound.lean](../../bench/dist/moe/moe_reduce_rs/Proofs/OtherGeomStepBound.lean):

```lean
theorem ringGeom_step_bound (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedRingFlags G s₀) {cs : Schedule} {f : Config (RingPC G)}
    (run : Run (ringLaunch G persist reach w vals)
      ((ringLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤
      G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
        G.numRingCtas * (4 * G.nChunks * G.numRanks + 1) + 4 * G.nChunks * G.numRanks)
```

### Candidate 2: `VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound`

Lines 2327–2335 of [OtherGeomStepBound.lean](../../bench/dist/moe/moe_reduce_rs/Proofs/OtherGeomStepBound.lean):

```lean
theorem a2aGeom_step_bound (G : D4Geom) (persist : Bool) (reach : ShmemReach) (w : CellWrites)
    (vals : Fin G.numRanks → Fin G.numRanks → Fin G.tokensPerRank →
      Fin G.topk → Fin G.nChunks → Fin G.nPerChunk → ℝ)
    (s₀ : DistState) (hclr : ClearedA2AFlags G s₀) {cs : Schedule} {f : Config (A2APC G)}
    (run : Run (a2aLaunch G persist reach w vals)
      ((a2aLaunch G persist reach w vals).initial s₀) cs f) :
    cs.length ≤
      G.numRanks * (G.nChunks * (3 * G.numProdPerChunk + 2) +
        G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 4)
```

### Domain, guarantees, exactness, and geometry dependence

- **Inputs and start condition.** Both theorems quantify universally over every admissible `G : D4Geom` (`numRanks ≥ 2`, positive dimensions), both `persist : Bool` variants, every `reach : ShmemReach`, every `w : CellWrites`, arbitrary real inputs `vals`, and every initial `DistState` `s₀` satisfying the signed cleared-flag start condition (`ClearedRingFlags G s₀` as in signed rows 304–306, `ClearedA2AFlags G s₀` as in signed rows 308–310).
- **Exact counter-aware closed-form choice count.** Each `step` decreases a counter-aware ghost remaining-work potential (indexed by the stage maps of `RingInv` / `A2AInv`) by exact `1`, and every `Complete f` state has potential `0`:
  - In `ringLaunch`: across each of the `G.numRanks` ranks, the `G.numProdPerChunk` producers per chunk take `3` base choices each plus `2` extra choices (`prodSetFlag`, `flagSetEm`) for the unique last arriver (`3 * G.numProdPerChunk + 2` per `(r, ch)`); each of the `G.numRingCtas` ring consumer CTAs takes `4 * G.nChunks * G.numRanks + 1` base choices (`2` for `ringWaitFlag` + `2` for round `0` compute/RMW, `4` per round `1 .. G.numRanks - 1`, plus `1` for `ringDone`), and for each `(r, ch, rid)` the unique last arriver on `rs_counter` takes `4` extra choices (`ringFence`, `fenceEm`, `ringSignal`, `sigSetEm`).
  - In `a2aLaunch`: producers take `G.numRanks * G.nChunks * (3 * G.numProdPerChunk + 2)` choices; each of the `G.numA2ACtas` A2A consumer CTAs per rank takes `2 * G.nChunks + 3` base choices (`a2aInit`, `nChunks` scatters + waits/barrier-add, plus `1` terminal segment); CTA `0` per rank takes `4 * G.numRanks + 2` extra choices (`a2aBarWait` plus `numRanks` K11 set groups and `numRanks` K11 clear groups); and the unique last arriver on each rank's grid barrier takes `2` extra choices (`a2aBarSetFlag`, `a2aBarSetEm`), giving `G.numA2ACtas * (2 * G.nChunks + 3) + 4 * G.numRanks + 4` per rank.
  - Each tile computation (`prodStoreSeg`, `ringComputeSeg`, `a2aScatterSeg`, `a2aHostSumSeg`) is one atomic `Segment` per CTA per chunk/round, so both exact counts depend only on `(G.numRanks, G.nChunks, G.numProdPerChunk, G.numRingCtas)` / `(G.numRanks, G.nChunks, G.numProdPerChunk, G.numA2ACtas)` and are independent of `G.tokensPerRank`, `G.topk`, `G.nPerChunk`, `G.blockM`, and `G.blockN`.
- **Gate-checked, unsigned sharpness companions.** `ringGeom_complete_steps` (line 1227 of `OtherGeomStepBound.lean`) and `a2aGeom_complete_steps` (line 2341 of `OtherGeomStepBound.lean`) prove that every completed run (`Complete f`) from `ClearedRingFlags` / `ClearedA2AFlags` has `cs.length` **equal** to the exact formula. `ringGeom_step_bound_sharp` (line 1289, using signed row 304 `ringGeom_can_complete` on the empty prefix + `ringGeom_complete_steps`) and `a2aGeom_step_bound_sharp` (line 2392, using signed row 308 `a2aGeom_can_complete` on the empty prefix + `a2aGeom_complete_steps`) prove symbolically for every admissible `G : D4Geom` both attainment (`∃ cs f, Run ... ∧ Complete f ∧ cs.length = bound`) and refutation (`¬ ∀ cs f, Run ... → cs.length ≤ bound - 1`), with `#axiomsClean` and `#guard_msgs in #print_trust_assumptions` (`none`).
- **Trust assumptions and proof boundary.** Both proofs use `RingInv` (`ringInv_init`, `ringInv_step`) and `A2AInv` (`a2aInv_init`, `a2aInv_step`) without invoking A21 (`d4_ring_signal_fence_cumulative`) or A22 (`d4_ring_signal_wait_acquire`). `#guard_msgs in #print_trust_assumptions` pins `none` on every theorem in `OtherGeomStepBound.lean` and `D4OtherGeomStepBound.lean`. Source interpretation retains the existing D4 separate parametric whole-CTA model boundaries (**D7**, **D8 / A13**, **DL-31**, and the D4 source assumptions on `SourceTrust.tsv:27`; each actor is a whole CTA in one launch).
- **Relation to the signed two-rank rows.** These parametric step bounds sit **beside** the gate-checked, unsigned `#1802` bound (`120`, `RingConsumerComplete.run_length_le`) on the signed two-rank compiled launch (rows `272–274`), **beside** the gate-checked, unsigned `#1802` bound (`104`, `A2AConsumerMeasure.run_length_le`) on the signed two-rank compiled launch (rows `275–277`), and **beside** the signed parametric rows `303–310`. No launch, memory, event, or execution correspondence is claimed between the abstract parametric whole-CTA launches (`ringLaunch`, `a2aLaunch`) and the compiled two-rank slices (`RingConsumerLaunch.launch`, `A2AConsumerSound.launch`), and no hardware execution-time or scheduler-fairness claim is made (**DL-42**).

### Comparison with `#1802` at the two-rank geometry

Both specialization lemmas are proved in `OtherGeomStepBound.lean` (`ringGeom_step_bound_twoRanks` at line 1320, `a2aGeom_step_bound_twoRanks` at line 2422) and instantiated in `tests/lean/dist/D4OtherGeomStepBound.lean`:

| Launch | `#1802` gate-checked, unsigned 2-rank compiled bound | Exact parametric bound at matching 2-rank actor counts | Relation & one-line explanation |
| --- | --- | --- | --- |
| Ring | `120` (`RingConsumerComplete.run_length_le`, unsigned; signed launch rows `272–274`) | `68` (`numRanks = 2`, `nChunks = 1`, `numProdPerChunk = 2`, `numRingCtas = 2`) | `68 ≤ 120`: every completed parametric ring run takes exact `68` choices (`16` producer + `52` ring CTA); the compiled 2-rank launch models extra compiled segment cuts and per-stage CTA barriers. |
| A2A | `104` (`A2AConsumerMeasure.run_length_le`, unsigned; signed launch rows `275–277`) | `50` (`numRanks = 2`, `nChunks = 1`, `numProdPerChunk = 2`, `numA2ACtas = 1`) | `50 ≤ 104`: every completed parametric A2A run takes exact `50` choices (`16` producer + `34` A2A CTA); the compiled 2-rank launch decomposes K11 into two thread-lane agents per rank with A14 handoff and `__syncthreads` barriers. |

## Non-vacuity and sharpness through the public client

Sibling public client [D4OtherGeomStepBound.lean](../../tests/lean/dist/D4OtherGeomStepBound.lean) (`namespace VeriTile.Tests.D4OtherGeomStepBound`, zero `open private`, registered in `lakefile.toml`, `library/lakefile.toml`, and `scripts/local_gate.sh`) instantiates both candidates on concrete `putCellWrites`, `reach := .ownRank`, and both `persist ∈ {false, true}`:

| Client theorem in `VeriTile.Tests.D4OtherGeomStepBound` | Geometry | Facts proved (`#print_trust_assumptions`: `none`) |
| --- | --- | --- |
| `d4_geom4x6_ring_step_bound` | `geom4x6`: 4 ranks × 3 tokens, top-2, 2 chunks, N=4, 2 producers/chunk, 6 ring CTAs/rank, 16 A2A CTAs/rank | Every run from `zeroState 4` satisfies `cs.length ≤ 984`, a completed run attains `cs.length = 984`, and `¬ ∀ cs f, Run ... → cs.length ≤ 983` (zero A21/A22). |
| `d4_geom4x6_a2a_step_bound` | `geom4x6` (same 4-rank geometry) | Every run from `zeroState 4` satisfies `cs.length ≤ 592`, a completed run attains `cs.length = 592`, and `¬ ∀ cs f, Run ... → cs.length ≤ 591` (zero A21/A22). |
| `d4_geom2_ring_step_bound` | `geom2Ring`: 2 ranks × 1 token, top-2, 1 chunk, N=1, 2 producers/chunk, 2 ring CTAs/rank, 1 A2A CTA/rank | Every run from `zeroState 2` satisfies `cs.length ≤ 68 ∧ 68 ≤ 120`, a completed run attains `cs.length = 68`, and `¬ ∀ cs f, Run ... → cs.length ≤ 67`. |
| `d4_geom2_a2a_step_bound` | `geom2Ring` (`numA2ACtas = 1`) | Every run from `zeroState 2` satisfies `cs.length ≤ 50 ∧ 50 ≤ 104`, a completed run attains `cs.length = 50`, and `¬ ∀ cs f, Run ... → cs.length ≤ 49`. |

## Live RED mutation record

Two single-line mutations were tested directly against `bench/dist/moe/moe_reduce_rs/Proofs/OtherGeomStepBound.lean` with `LEAN_NUM_THREADS=12 lake build bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound`:

1. **Mutation 1 (Ring bound `- 1`):** subtracting `1` from the bound in `ringGeom_step_bound` failed with exit code `1` in `ringGeom_step_bound` (`omega could not prove the goal`) and `ringGeom_step_bound_twoRanks` (`Application type mismatch`). Semantically, the `- 1` statement is false for every admissible `G : D4Geom`, refuted symbolically by `ringGeom_step_bound_sharp` (from signed row 304 `ringGeom_can_complete` + `ringGeom_complete_steps`) and concretely by `¬ ∀ cs f, Run ... → cs.length ≤ 983` / `≤ 67` in `D4OtherGeomStepBound.lean`.
2. **Mutation 2 (A2A bound `- 1`):** subtracting `1` from the bound in `a2aGeom_step_bound` failed with exit code `1` in `a2aGeom_step_bound` (`omega could not prove the goal`) and `a2aGeom_step_bound_twoRanks` (`Application type mismatch`). Semantically, the `- 1` statement is false for every admissible `G : D4Geom`, refuted symbolically by `a2aGeom_step_bound_sharp` (from signed row 308 `a2aGeom_can_complete` + `a2aGeom_complete_steps`) and concretely by `¬ ∀ cs f, Run ... → cs.length ≤ 591` / `≤ 49` in `D4OtherGeomStepBound.lean`.
3. **Revert & GREEN rebuild:** restoring the exact file and rebuilding `bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound tests.lean.dist.D4OtherGeomStepBound` exited `0` (`Build completed successfully`, 0 errors, 0 warnings).

## Verification record

- `LEAN_NUM_THREADS=12 lake build bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound tests.lean.dist.D4OtherGeomStepBound` exited `0` with 0 errors and 0 warnings in both modules.
- `python3 -B scripts/check_test_sorry.py --compiled bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound tests.lean.dist.D4OtherGeomStepBound --sources bench/dist/moe/moe_reduce_rs/Proofs/OtherGeomStepBound.lean tests/lean/dist/D4OtherGeomStepBound.lean` exited `0`.
- `#stmtSurfaceSubset` passed (`statement's project surface ⊆ allowlist ✓`) for both `ringGeom_step_bound` and `a2aGeom_step_bound`; `check_bench_dist_stmt_surface_subset.py` on a temporary `FrozenStatements.tsv` copy with both rows appended reported `(117, 47, [])` (0 errors).
- `#axiomsClean` passed on all 8 theorems in `OtherGeomStepBound.lean` (including `ringGeom_step_bound_sharp` and `a2aGeom_step_bound_sharp`) and all 4 client theorems in `D4OtherGeomStepBound.lean` (axiom footprint ⊆ `[propext, Quot.sound, Classical.choice]`).
- `#guard_msgs in #print_trust_assumptions` pinned `none` on all 8 theorems in `OtherGeomStepBound.lean` and all 12 audited theorems in `D4OtherGeomStepBound.lean`.
- Temporary-copy candidate-only `check_frozen_statements.py` reported `[ok] 2 frozen statement(s) and 452 definition(s) under them match their recorded fingerprints`; temporary-copy candidate-only `check_frozen_witnesses.py` reported `[ok] 2 witnessed signed rows`.
- `python3 -B scripts/check_frozen_base.py --main fork/main` exited `0` (`0` new/changed frozen rows); `bash scripts/local_gate.sh --no-lean` exited `0`.

## Proposed frozen closure

Evaluated on `fork/main` base `2a4b7a91e` (`2a4b7a91e3b6102becc856dceef50f6157615c9a`) using the read-only `elaborate` helper of `scripts/check_frozen_statements.py` (`jobs=1`):

| Candidate statement | Declaring module | Proposed statement SHA-256 | Trust print |
| --- | --- | --- | --- |
| `VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound` | `bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound` | `43f7ed302269c527425741b6aa30b8d6e58150a6cff1bbaa0ded73713c1d591e` | `none` |
| `VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound` | `bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound` | `28c0c88f29373f507be0da59f969767a9a077856be2dd43926a6de4c26aee4c5` | `none` |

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

Of **452** reachable definitions across both statements, all **452** exist in `documents/dist/FrozenDefinitions.tsv` with identical SHA-256 digests (**0 mismatches, 0 newly covered definitions**).

### Proposed signing rows on `fork/main` (`2a4b7a91e`)

Baseline counts on `2a4b7a91e` (`2a4b7a91e3b6102becc856dceef50f6157615c9a`):
- `documents/dist/FrozenStatements.tsv`: 324 lines (316 signed statement rows); in the agreed order (`#1898` = 356, `#1952` = 357), proposed rows **358 (ring) and 359 (A2A)** (under `#1882` option (a), agreed numbering after row 353 shifts down by 2 to **356–357**; signer uses the actual append lines at signing).
- `documents/dist/FrozenDefinitions.tsv`: 5,452 lines (5,449 recorded definition rows); **0 new rows**.
- `documents/dist/FrozenWitnesses.tsv`: 321 lines (316 witness rows); two rows appended at signing.
- `documents/dist/SourceTrustPrints.tsv`: 124 lines (122 recorded trust-print rows); proposed IDs **358**, **359** (or **356**, **357** under `#1882` option (a); signer uses actual append lines), both `none`.
- `documents/dist/SourceTrust.tsv`: D4 is on line **27** (`signed_ids = 272-277,303-310`).
- `scripts/check_source_trust.py`: expected signed distributed client count increases by **`+2`** at signing (`122` on `2a4b7a91e`, adjusted for signatures landing before this package).

Replace `<date>` with the signing date and use actual append line IDs at signing.

**FrozenStatements.tsv** — append two tab-separated rows (proposed lines **358–359**; **356–357** under `#1882` option (a); signer uses actual append lines):

```text
VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound	bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound	43f7ed302269c527425741b6aa30b8d6e58150a6cff1bbaa0ded73713c1d591e	<date>, D4 exact parametric step bound (#1938, list 40 item 14(b)), D4 moe_reduce_rs repaired ring launch, separate parametric model; each actor a whole CTA, one launch: every admissible D4Geom (at least two ranks, positive dimensions), either persistence choice, either reach, arbitrary CellWrites and vals, cleared ring flags (ClearedRingFlags): every run has length at most numRanks * (nChunks * (3 * numProdPerChunk + 2) + numRingCtas * (4 * nChunks * numRanks + 1) + 4 * nChunks * numRanks) (attainment and sharpness at every geometry by the gate-checked, unsigned ringGeom_complete_steps and ringGeom_step_bound_sharp (from signed row 304) and client witnesses in D4OtherGeomStepBound.lean: 68 at 2 ranks, 984 at geom4x6); zero A21/A22 trust assumptions (none); sits beside the gate-checked, unsigned #1802 bound (120, RingConsumerComplete.run_length_le) on the signed two-rank compiled launch (rows 272–274) and signed parametric rows 303–306 with no launch, memory, event or execution correspondence to the compiled rows; no execution-time or scheduler-fairness claim (DL-42)
VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound	bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound	28c0c88f29373f507be0da59f969767a9a077856be2dd43926a6de4c26aee4c5	<date>, D4 exact parametric step bound (#1938, list 40 item 14(b)), D4 moe_reduce_rs repaired all-to-all launch, separate parametric model; each actor a whole CTA, one launch: every admissible D4Geom (at least two ranks, positive dimensions), either persistence choice, either reach, arbitrary CellWrites and vals, cleared A2A flags (ClearedA2AFlags): every run has length at most numRanks * (nChunks * (3 * numProdPerChunk + 2) + numA2ACtas * (2 * nChunks + 3) + 4 * numRanks + 4) (attainment and sharpness at every geometry by the gate-checked, unsigned a2aGeom_complete_steps and a2aGeom_step_bound_sharp (from signed row 308) and client witnesses in D4OtherGeomStepBound.lean: 50 at 2 ranks, 592 at geom4x6); zero trust assumptions (none); sits beside the gate-checked, unsigned #1802 bound (104, A2AConsumerMeasure.run_length_le) on the signed two-rank compiled launch (rows 275–277) and signed parametric rows 307–310 with no launch, memory, event or execution correspondence to the compiled rows; no execution-time or scheduler-fairness claim (DL-42)
```

**FrozenDefinitions.tsv** — no changes (**0 new rows**; all 452 reachable definitions are recorded with matching digests).

**FrozenWitnesses.tsv** — append two tab-separated rows:

```text
VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound	VeriTile.Tests.D4OtherGeomStepBound.d4_geom4x6_ring_step_bound	tests.lean.dist.D4OtherGeomStepBound	4 ranks × 3 tokens, top-2, 2 chunks, 2 producers/chunk, 6 ring CTAs and 16 A2A CTAs per rank (geom4x6), own-rank reach, putCellWrites, either persistence choice: every ring run from zeroState 4 has length at most 984, a completed run attains 984, and 983 is formally refuted, with zero A21/A22.
VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound	VeriTile.Tests.D4OtherGeomStepBound.d4_geom4x6_a2a_step_bound	tests.lean.dist.D4OtherGeomStepBound	4 ranks × 3 tokens, top-2, 2 chunks, 2 producers/chunk, 6 ring CTAs and 16 A2A CTAs per rank (geom4x6), own-rank reach, putCellWrites, either persistence choice: every all-to-all run from zeroState 4 has length at most 592, a completed run attains 592, and 591 is formally refuted, with zero A21/A22.
```

**SourceTrustPrints.tsv** — append two rows (proposed IDs **358–359**; **356–357** under `#1882` option (a); signer uses actual append lines):

```text
358	VeriTile.Bench.MoeReduceRS.OtherGeomRing.ringGeom_step_bound	none
359	VeriTile.Bench.MoeReduceRS.OtherGeomA2A.a2aGeom_step_bound	none
```

**SourceTrust.tsv** — on line 27 (`D4`), append `,358-359` to `signed_ids` (or `,356-357` under `#1882` option (a); signer uses actual append lines), keeping `272-273,305-306=registry:A21,registry:A22` unchanged (both new rows print `none`).

**scripts/check_source_trust.py** — increment the expected signed distributed client count by `+2` at signing.

**Users.** Only `OtherGeomStepBound.lean` (its two-rank specializations) and `tests/lean/dist/D4OtherGeomStepBound.lean` reference these two candidates. No downstream theorem depends on them.

This Draft package requests two statements. It records no signature, modifies no frozen table, and makes no ledger change.
