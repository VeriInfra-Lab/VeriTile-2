# T08 launch-level theorem for our own newly written single-CTA fused ring, not the upstream form · one proposed signature

## For the owner <!-- 要你看的地方 -->

1. Issue `#1859` (owner list 41, item 11) asks to lift the per-CTA source correspondence of `#1819` to one launch-level theorem covering every CTA under every schedule. The decision requested here is whether to sign **one additional theorem**, `VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRing_launch_correct` (proposed `FrozenStatements.tsv` row **`<ID>`**, assigned in signing order after `#1833`'s seven rows `<ID_1>..<ID_7>`, ahead of `#1963` in merge order `#1824` → `#1833` → `#1898` → `#1963`, pre-reviewed and signed together with `#2006` per owner list 45 item 12). Checked against merged `fork/main` base commit `5b4111531` (`5b411153154cfc1cd0d0674fd276d26d16eb3817`; baseline tables: `342` statement lines / `334` rows, `5,458` definition lines / `5,455` defs, `140` prints) plus stacked `#1824` (`1669004c4`) and `#1833` (`0b8ce7011`). The theorem is unsigned and sits **beside** the unchanged signed T08 rows (`179–185`); no signed statement, frozen table, or `TargetLedger.md` Result/Connected/Findings cell is modified.
2. **Source identity (mandatory T08 wording):** `bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py` is **our own newly written single-CTA fused ring, not the upstream form** from `Triton-distributed@7908e4ea` (tied to `K21RepairedRing.lean` via `bench/dist/tutorials/T08/check_sources.py`). It is not wired into the tutorial host path, and this `N = 4` launch is not run on a GPU (the separate 2-rank empirical H800 run in `tutorials-repaired-001`, `#1867`/`#1894`, is empirical evidence only and is not assumed by this theorem).
3. **Owner Decision 1 (implemented) — A24 option (a) (`Assumption.t08_ring_wait_acquire`, owner list 43 item 10 and owner list 45 item 12 D1 (a)):** `#1824` (`1669004c4`, `#1800`) widens A24 (`t08_ring_wait_acquire`, candidate Statement SHA-256 `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`) to cover all four T08 single-node repaired ring launches: `RingHandoff.launch` (`N = 4`, `.global`), `RingHandoffOwnRank.launchOwnRank` (`N = 4`, `.ownRank`, `#1794` / PR `#2006`), `RingHandoffN.launch` (`2 ≤ N`, `#1813`), and `K21RepairedRingLaunch.repairedRingLaunch` (`#1859`, our own newly written single-CTA fused ring, not the upstream form). Consistent with rows `180–181`, `ring_implements_all_ownRank`/`ring_completes_ownRank`, and `ringN_implements_all`/`ringN_completes`, `repairedRing_launch_correct` carries `(_hA24 : Assumption.t08_ring_wait_acquire)` immediately after `(hEnv : RepairedRingEnv init)`, lists `VeriTile.Dist.Assumption.t08_ring_wait_acquire` in its `#stmtSurfaceSubset` allowlist, prints `t08_ring_wait_acquire (semantic source)` under `#guard_msgs in #print_trust_assumptions`, and hashes to `6162be9f5271504510515f4bdd317fa4675d9f4b5e7ffb800b6ac6820e1f5751`.
4. **Owner Decision 2 (implemented) — A13 Affected kernels and D8 (whole-CTA barrier collapse, DL-31, owner list 43 item 10):** Following the D4 ring consumer precedent (`1a95e7389`, owner list 13 item 2), `"K21"` is added to `triton_cta_single_barrier_participant` in `VeriTile/Dist/Assumptions.lean` and `repairedRingLaunch` (our own newly written single-CTA fused ring, not the upstream form) is added to the `Affected kernels` cell of `documents/dist/PrimitiveSources.md` §7 A13 for the two `__syncthreads()` single-participant barrier rounds of `compiledRingBody` (`wholeCta := true`, 1-member `ringRoster`). A13's `Statement` cell and SHA-256 remain unchanged.
5. **Launch scope and public client:** The 36-CTA launch (`32` hand-written post-GEMM producer CTAs `flatProdProg` + `4` ring CTAs executing verbatim `compiledRingBody` via `agentProgramLocal (ringArgs r)`, with `reach := .ownRank`, no `.atomic .sys` site, and zero `CountingEdge`s) proves `ImplementsAll` (`SoundLaunch`, `DRF`, `¬ Fault`, exact S7 `gemmReduceScatter` + untouched-cell frame), `Completes`, and `CanCompleteFromEveryPrefix` under standard axioms only, with `#guard_msgs in #print_trust_assumptions` = `t08_ring_wait_acquire (semantic source)` and `#stmtSurfaceSubset` verified. Public client `tests/lean/dist/Tutorial08RepairedRingLaunch.lean` (zero `open private`) instantiates `repairedRing_launch_correct` via `concrete_repaired_ring_launch_judgments (hA24 : Assumption.t08_ring_wait_acquire)` on a nonzero 4-rank × 2-column fixture with BF16-exact readback (`98, 126, 122, 158, 146, 190, 170, 222`, untouched exterior sentinel `42`, via `concrete_repaired_ring_completed_readback hA24`) and exercises three load-bearing must-fail negative controls (`dropWaitIn_not_drf`, `dropWaitRed_not_drf`, `dropProdSet_not_completes`) on the same launch and initial state (`concrete_repaired_ring_negatives hA24`).

### 要你看的地方

1. **启动级新增 1 条定理（清单 41 第 11 项，`#1859`）：** 在不改动、不替换既有已签 `N = 4` 模型行（`FrozenStatements.tsv` 第 `179–185` 行）的前提下，并列新增 `repairedRing_launch_correct`（36 个 CTA：32 个手写生产端 + 4 个直接执行编译体 `compiledRingBody` 的单 CTA 融合环消费端；修复环为 our own newly written single-CTA fused ring, not the upstream form）。基线为 `fork/main` `5b4111531`（342 行 / 334 条声明，5,458 行 / 5,455 条定义，140 条打印记录）叠加 `#1824`（`1669004c4`）与 `#1833`（`0b8ce7011`），`#1824` → `#1833` → `#1898` → `#1963` 与 `#2006` 按清单 45 第 12 项统一预审并签字。
2. **决策 1 已落地 — A24 方案 (a)（清单 43 第 10 项及清单 45 第 12 项 D1 (a)）：** `#1824` 将 A24（`t08_ring_wait_acquire`，Statement SHA-256 `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`）扩围覆盖全部四个 T08 单节点修复环启动（`RingHandoff.launch`、`RingHandoffOwnRank.launchOwnRank`、`RingHandoffN.launch`、`repairedRingLaunch`）。`repairedRing_launch_correct` 在 `hEnv` 后携带 `(_hA24 : Assumption.t08_ring_wait_acquire)`，声明哈希复现为 `6162be9f5271504510515f4bdd317fa4675d9f4b5e7ffb800b6ac6820e1f5751`；公开客户端见证 `concrete_repaired_ring_launch_judgments`、`concrete_repaired_ring_completed_readback` 与 `concrete_repaired_ring_negatives` 均透传 `hA24`，信任打印全部由 `#guard_msgs` 锁定为 `t08_ring_wait_acquire (semantic source)`，且 `#stmtSurfaceSubset` 含 `VeriTile.Dist.Assumption.t08_ring_wait_acquire`。
3. **决策 2 已落地 — A13 受影响内核（清单 43 第 10 项，D4 先例）：** 按 D4 环消费端先例（`1a95e7389`，清单 13 第 2 项），在 `VeriTile/Dist/Assumptions.lean` 的 `triton_cta_single_barrier_participant` 内核列表加入 `"K21"`，并在 `PrimitiveSources.md` §7 A13 的 `Affected kernels` 单元格加入 `repairedRingLaunch`（两轮单 CTA `__syncthreads()` 阶段屏障 `K21RepairedRingLaunch.ringRoster`）；A13 的 `Statement` 文本与哈希不变。
4. **行号与闭合定义：** 按协调者签字顺序（`#1824` → `#1833` → `#1898` → `#1963`）占用紧接 `#1833` 7 条之后的下一个追加行 **`<ID>`**（`main` `5b4111531` 末尾为第 342 行；`SourceTrust.tsv` K21 行追加 `<ID>=registry:A24`，并列 `180-181=registry:A24` 与 `#1833` 的 `<ID_2>-<ID_3>=registry:A24`）。闭合覆盖 `1,554` 条定义：既有 `1,490` 条 0 变更，新增 `63` 条 `K21RepairedRing*` 定义及 `#1824` 新增的 `1` 条 A24 定义。

## Owner decisions (decided and implemented)

Owner decisions from list 43 item 10 and list 45 item 12 D1 (a) (2026-12-17) are implemented on this branch over `#1824` (`1669004c4`) and `#1833` (`0b8ce7011`). Tracked frozen tables remain untouched for the signing commit.

### Decision 1 — A24 option (a) (`Assumption.t08_ring_wait_acquire`)

Owner list 43 item 10 and list 45 item 12 D1 (a) selected **Option (a)**:
- `#1824` (`1669004c4`) widens A24 (`t08_ring_wait_acquire`, Statement SHA-256 `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`) to cover `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank` (`#1794`), `RingHandoffN.launch`, and `K21RepairedRingLaunch.repairedRingLaunch` (for the compiled `.shmem .acquire` `signal_wait_until` on `redFlagAddr r s`, D9).
- `repairedRing_launch_correct` carries `(_hA24 : Assumption.t08_ring_wait_acquire)` immediately after `(hEnv : RepairedRingEnv init)`, includes `VeriTile.Dist.Assumption.t08_ring_wait_acquire` in `#stmtSurfaceSubset`, and pins `#guard_msgs in #print_trust_assumptions` to `t08_ring_wait_acquire (semantic source)`.
- Public client witnesses `concrete_repaired_ring_launch_judgments`, `concrete_repaired_ring_completed_readback`, and `concrete_repaired_ring_negatives` take `(hA24 : Assumption.t08_ring_wait_acquire)` and pass it through to `repairedRing_launch_correct` on the registered-premise path.

### Decision 2 — A13 Affected kernels and D8 (whole-CTA barrier collapse, DL-31)

Owner list 43 item 10 selected the D4 precedent (`1a95e7389`, owner list 13 item 2):
- Under collapsed-thread limit **DL-31**, each ring CTA's `__syncthreads()` is modelled as a whole-CTA single-participant phase barrier (`wholeCta := true`, 1-member `ringRoster`), matching the **A13** / **D8** whole-CTA reading rather than per-thread SIMT scheduling.
- `VeriTile/Dist/Assumptions.lean` adds `"K21"` to `triton_cta_single_barrier_participant`, and `documents/dist/PrimitiveSources.md` §7 A13 `Affected kernels` adds `repairedRingLaunch` (our own newly written single-CTA fused ring, not the upstream form; `#1859`) for the two `__syncthreads()` rounds of `compiledRingBody` (`K21RepairedRingLaunch.ringRoster`), without altering A13's `Statement` cell or Statement SHA-256.

## Exact candidate

Module `bench.dist.tutorials.T08.Proofs.K21RepairedRingProofs`, namespace `VeriTile.Bench.T08.K21RepairedRingLaunch`. The following declaration is verbatim from `bench/dist/tutorials/T08/Proofs/K21RepairedRingProofs.lean:1490–1501`. File stems in the model discussion refer to `bench/dist/tutorials/T08/`.

```lean
theorem repairedRing_launch_correct (w : CellWrites)
    (A : RankTensor 4 (TileIndex [4 * 1, 2])) (B : RankTensor 4 (TileIndex [2, 2]))
    (init : DistState) (hClr : ClearedRingFlags init) (hEnv : RepairedRingEnv init)
    (_hA24 : Assumption.t08_ring_wait_acquire) :
    let vals : Fin 4 → Fin 4 → Bool → ℝ :=
      fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit)
    ImplementsAll (repairedRingLaunch w vals) init (RepairedRingGemmPost A B init) ∧
    Completes (repairedRingLaunch w vals) init ∧
    CanCompleteFromEveryPrefix (repairedRingLaunch w vals) init :=
  ⟨⟨repairedRing_safe hClr hEnv, fun _ _ run hdone => repairedRing_gemm_reduce_scatter w A B init hClr hEnv run hdone⟩,
    repairedRing_completes hClr hEnv,
    repairedRing_can_complete_from_every_prefix hClr hEnv⟩
```

The postcondition `RepairedRingGemmPost` unfolds as follows in `Proofs/K21RepairedRingProofs.lean:1419–1429`.

```lean
def RepairedRingGemmPost
    (A : RankTensor 4 (TileIndex [4 * 1, 2])) (B : RankTensor 4 (TileIndex [2, 2]))
    (init : DistState) (final : Config RPC) : Prop :=
  (∀ (r : Fin 4) (q : Bool),
    final.mem.cell (outAddr r q) =
      .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder r') A B r (⟨0, by decide⟩, colFin q, PUnit.unit))) ∧
    final.mem.cell (outAddr r q) =
      .of .bf16 (some (∑ p : Fin 4, ∑ k : Fin 2,
        A p (finProdFinEquiv (r, ⟨0, by decide⟩), k, PUnit.unit) *
          B p (k, colFin q, PUnit.unit)))) ∧
  (∀ p : Addr, ¬ WrittenByRepairedRing p → final.mem.cell p = init.cell p)
```

The launch and ring environment predicate unfold verbatim in `Proofs/K21RepairedRingLaunch.lean:278–303` (`ringCursor_prepare` in `K21RepairedRing.lean`, line 3461 on this branch, proves that on every stage under `ringStageGuard`, `(ringCursor r st).prepare (ringArgs r) b` produces the exact next cursor `ringCursor r st.next` and preserves `ringStageGuard`, so `repairedRingProg r` re-indexes `agentProgramLocal (ringArgs r)` onto the shared 36-CTA PC type `RPC` without altering any reachable cut or transition).

```lean
def repairedRingLaunch (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Launch RPC where
  program a :=
    match prodLookup a with
    | some (r, s, q) => flatProdProg vals r s q
    | none =>
      match ringLookup a with
      | some r => repairedRingProg r
      | none => unusedRPCProg a
  start a :=
    match prodLookup a with
    | some _ => some .prodStore
    | none =>
      match ringLookup a with
      | some _ => some (.ring .s0WaitIn)
      | none => none
  symm := isFlatSymm
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster := ringRoster
  cells := w

def RepairedRingEnv (s : DistState) : Prop :=
  ∀ r : Fin 4, RingInitEnv r (s.view (ring r))
```

### Domain and guarantees

- **Inputs and preconditions.** The theorem quantifies over any `CellWrites` instance `w`, any 4-rank real-valued matrices `A : RankTensor 4 (TileIndex [4 * 1, 2])` and `B : RankTensor 4 (TileIndex [2, 2])`, any initial `DistState` `init` satisfying `ClearedRingFlags init` (zero input/reduction flags and producer counters) and `RepairedRingEnv init` (each ring CTA's compiled argument registers match `RingInitEnv r`), and the registered A24 semantic-source premise `_hA24 : Assumption.t08_ring_wait_acquire`. No hypothesis is restated in the conclusion.
- **Launch structure.** `repairedRingLaunch` has 36 active CTAs: 32 hand-written post-GEMM producer CTAs (`flatProdProg`, storing each rank's segment scalar into the flat symmetric input buffer `flatInAddr`, performing a `.gpu` `acq_rel` counter RMW, and setting the rank's input-ready flag with `.gpu` `release` when the counter reaches 2) and 4 single-CTA fused ring CTAs (`repairedRingProg r`), each running `compiledRingBody` directly via `agentProgramLocal (ringArgs r)`. The launch sets `reach := .ownRank`, uses `.shmem` / `.gpu` / `.cta` operations only (no `.atomic .sys` site, zero `CountingEdge`s), and assigns each ring CTA a 1-member `ringRoster` for the two CTA-local `__syncthreads()` phase-barrier rounds (A13/D8, DL-31).
- **Safety and final memory.** `ImplementsAll` bundles `SoundLaunch` (disjoint/sound footprints, valid `reach := .ownRank`, and two-round `__syncthreads()` `RosterDiscipline`), `DRF` (including NBI source-lifetime safety across all 12 `putmem_signal_nbi_block` transfers), `¬ Fault`, and the postcondition `RepairedRingGemmPost`: on every completed run under every schedule, all 8 output cells (`outAddr r q`, `r : Fin 4`, `q : Bool`) hold the exact signed S7 `gemmReduceScatter` value (and explicit cross-rank/contraction sum) in real-valued S3 `bf16` cells, and every cell outside `WrittenByRepairedRing` retains its initial value.
- **Progress.** `Completes` exhibits a complete race-free execution from `init`; `CanCompleteFromEveryPrefix` proves that every reachable finite prefix can be completed to a terminal state.

### Proof dependencies and source boundary

`K21RepairedRing.lean` compiles `bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py` (`ring_reduce_scatter_fused_kernel`, `grid = (1,)`, `BLOCK_SIZE = 2`, `N = 2`) verbatim into `compiledRingBody` (tied via `bench/dist/tutorials/T08/check_sources.py`) and proves `ringCursor_prepare`, establishing that from any `DistState` satisfying `RingInitEnv r` and `ringStageGuard`, stepping `agentProgramLocal (ringArgs r)` matches the compiled cursor transitions (waits, `putmem_signal_nbi_block` transfers, `__syncthreads()` barrier rounds, and K21 in-place/output reductions) on all 4 ranks. `Proofs/K21RepairedRingLaunch.lean` builds `repairedRingLaunch` directly over `compiledRingBody` and proves `repairedRing_sound_launch`. `Proofs/K21RepairedRingInv.lean`, `Proofs/K21RepairedRingStep.lean`, and `Proofs/K21RepairedRingProofs.lean` establish the global multi-CTA invariant, step preservation, `DRF`, `¬ Fault`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`, `ImplementsAll`, `repairedRing_gemm_reduce_scatter`, and `repairedRing_launch_correct`.

The following scope boundaries and limits are part of the proposed reading and are carried directly in the proposed `FrozenStatements.tsv` note.

- **Newly written non-upstream kernel.** `bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py` is **our own newly written single-CTA fused ring, not the upstream form** from `Triton-distributed@7908e4ea`, tied to `K21RepairedRing.lean` via `bench/dist/tutorials/T08/check_sources.py`. It is not wired into the tutorial host path, and this `N = 4` launch is not run on a GPU (separate 2-rank empirical H800 run in `tutorials-repaired-001`, `#1894`, is not assumed).
- **Sits beside unchanged signed rows `179–185`.** The existing signed T08 rows (`VeriTile.Bench.T08.RingHandoff.*`, rows `179–185` in `FrozenStatements.tsv`) remain unchanged in their model scope (with rows `180–181` re-signed under widened A24 in `#1824`).
- **Hand-written producer model.** The 32 producers are a hand-written model (`flatProdProg`, starting from the post-GEMM store; K19 GEMM math is checked separately in `K19.lean` and `ProducerMath.lean`).
- **Whole-CTA barrier collapse (A13/D8, DL-31).** Each ring CTA is modelled as one whole-CTA agent (`wholeCta := true`, 1-member `ringRoster`) for its two `__syncthreads()` phase-barrier rounds (listed in A13 Affected kernels per owner list 43 item 10).
- **`ringArgs` environment assumptions.** `ringArgs` fixes `collectiveReady := fun _ => true`, 4-byte `byteRange`, and `wholeCta := true`.
- **Fixed launch geometry, single call, and inlined K21 loop.** The launch covers fixed `N = 4` ranks, `grid = (1,)`, `BLOCK_SIZE = 2` (2 BF16 elements = 4 bytes per segment), and a single call from cleared flags (repeated calls are tracked in `#1274`). The inlined K21 accumulation loop inside `ring_reduce_scatter_repaired.py` is not AST-checked against `K21.addContinuous`.
- **Arithmetic.** S3 `bf16` cells store real values with no IEEE/BF16 hardware rounding claim.
- **Source-boundary assumptions.** `repairedRing_launch_correct` explicitly carries widened A24 (`t08_ring_wait_acquire`, Statement SHA-256 `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`, D9) for the compiled `.shmem .acquire` `signal_wait_until` on `redFlagAddr r s`; hardware/runtime interpretation of `.shmem` NBI puts, `.gpu` acquire/release waits, `__syncthreads()` phase barriers (A13/D8), and `reach := .ownRank` remains subject to the documented T08 source-boundary conditions (`documents/dist/SourceTrust.tsv:23`).

## Non-vacuity and negative controls through the public client

`tests/lean/dist/Tutorial08RepairedRingLaunch.lean` uses public exports only (zero `open private`). It instantiates `repairedRing_launch_correct` on the 4-rank, `K = 2` nonzero fixture (`A p (r, k) = 1 + p + r + 2 * k`, `B p (k, c) = 1 + p + k + c`) with `w := putCellWrites` (`DistState.putCell`), an untouched exterior sentinel `neighborAddr` holding `42`, and the shared registered A24 premise `(hA24 : Assumption.t08_ring_wait_acquire)`.

| Client theorem in `VeriTile.Tests.T08RepairedRingLaunch` | Role | Facts proved |
| --- | --- | --- |
| `neighbor_not_written_repaired` | Frame witness | Exterior sentinel `neighborAddr` is outside `WrittenByRepairedRing`. |
| `cleanRepairedInit_cleared` | Precondition witness | Concrete initial state `cleanRepairedInit` satisfies `ClearedRingFlags`. |
| `cleanRepairedInit_env` | Precondition witness | Concrete initial state `cleanRepairedInit` satisfies `RepairedRingEnv` (no `open private`). |
| `concrete_repaired_ring_launch_judgments` | Headline instantiation (carries `hA24`) | Instantiates `repairedRing_launch_correct ... hA24` for `ImplementsAll`, `Completes`, and `CanCompleteFromEveryPrefix` on the nonzero fixture. |
| `concrete_repaired_ring_completed_readback` | Concrete numeric readback (carries `hA24`) | Extracts a complete race-free run from `concrete_repaired_ring_launch_judgments hA24` and reads back all 8 nonzero BF16-exact outputs (`98, 126, 122, 158, 146, 190, 170, 222`) plus untouched exterior sentinel `42`. |
| `concrete_repaired_ring_negatives` | Must-fail negative controls (carries `hA24`) | Pairs positive `DRF` and `Completes` from `concrete_repaired_ring_launch_judgments hA24` with refutations of `DRF` or `Completes` for all 3 single-sync mutations on the exact same launch and `cleanRepairedInit`. |

Three load-bearing must-fail negative controls in `bench/dist/tutorials/T08/Proofs/K21RepairedRingNegative.lean` mutate `repairedRingLaunch` by a single synchronization operation while keeping the same agents, addresses, values, and admissible initial state (`ClearedRingFlags init` and `RepairedRingEnv init`):

| Negative theorem | Single mutation on `repairedRingLaunch` | Refuted judgment |
| --- | --- | --- |
| `dropWaitIn_not_drf` | Replace rank 0's stage-0 `.gpu` acquire wait on `inFlagAddr 0 (segOf 0 0)` with a plain load. | `¬ DRF (dropWaitInLaunch w vals) init` (rank 0 reads `flatInAddr` concurrently with producer's store). |
| `dropWaitRed_not_drf` | Replace rank 1's stage-1 `.shmem` acquire wait on `redFlagAddr 1 (segOf 1 1)` with a plain load. | `¬ DRF (dropWaitRedLaunch w vals) init` (rank 1's K21 reads `flatRedAddr` concurrently with rank 2's NBI put). |
| `dropProdSet_not_completes` | Drop producer `(0, segOf 0 0)`'s ready-flag SET (`prodSetEmit`). | `¬ Completes (dropProdSetLaunch w vals) init` (`inFlagAddr 0 (segOf 0 0)` stays `0` on every reachable state, permanently blocking `ring 0` at `s0WaitIn`). |

These negative theorems are gate controls and remain unsigned.

## Verification record

All bench and client modules build cleanly with `LEAN_NUM_THREADS=12 lake build` (exit 0, 0 errors, 0 warnings in all new and modified files). `bench/dist/tutorials/T08/Proofs/K21RepairedRingProofs.lean` includes the active `#stmtSurfaceSubset` gate for `VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRing_launch_correct` with `VeriTile.Dist.Assumption.t08_ring_wait_acquire` in its allowlist (`scripts/check_bench_dist_stmt_surface_subset.py` passes with 0 errors on a temporary copy of `FrozenStatements.tsv` with the candidate row appended). Every `#axiomsClean` theorem in all touched/new bench modules and in the public client carries a matching `#guard_msgs in #print_trust_assumptions` pin (standard Lean axioms `[propext, Classical.choice, Quot.sound]` only; zero `sorry`, `admit`, `axiom`, `native_decide`, or `implemented_by`):

| Module | Theorem | `#axiomsClean` | `#guard_msgs in #print_trust_assumptions` |
| --- | --- | --- | --- |
| `K21RepairedRing` | `mapTransferToModel_flatRingTransfer` | pass | `none` |
| `K21RepairedRing` | `filter_map_expectedCompiledEvents` | pass | `none` |
| `K21RepairedRing` | `ringProg_emits_ringProgEvents` | pass | `none` |
| `K21RepairedRing` | `compiled_compute_matches_ringK21Seg` | pass | `none` |
| `K21RepairedRing` | `compiled_run_corresponds_to_ringProg` | pass | `none` |
| `K21RepairedRing` | `ringCursor_prepare` | pass | `none` |
| `K21RepairedRingLaunch` | `repairedRing_sound_launch` | pass | `none` |
| `K21RepairedRingProofs` | `repairedRing_drf` | pass | `none` |
| `K21RepairedRingProofs` | `repairedRing_no_fault` | pass | `none` |
| `K21RepairedRingProofs` | `repairedRing_safe` | pass | `none` |
| `K21RepairedRingProofs` | `repairedRing_can_complete_from_every_prefix` | pass | `none` |
| `K21RepairedRingProofs` | `repairedRing_completes` | pass | `none` |
| `K21RepairedRingProofs` | `repairedRing_implements_all` | pass | `none` |
| `K21RepairedRingProofs` | `repairedRing_gemm_reduce_scatter` | pass | `none` |
| `K21RepairedRingProofs` | `repairedRing_launch_correct` | pass | `t08_ring_wait_acquire (semantic source)` |
| `K21RepairedRingNegative` | `dropWaitIn_not_drf` | pass | `none` |
| `K21RepairedRingNegative` | `dropWaitRed_not_drf` | pass | `none` |
| `K21RepairedRingNegative` | `dropProdSet_not_completes` | pass | `none` |
| `Tutorial08RepairedRingLaunch` | `neighbor_not_written_repaired` | pass | `none` |
| `Tutorial08RepairedRingLaunch` | `cleanRepairedInit_cleared` | pass | `none` |
| `Tutorial08RepairedRingLaunch` | `cleanRepairedInit_env` | pass | `none` |
| `Tutorial08RepairedRingLaunch` | `concrete_repaired_ring_launch_judgments` | pass | `t08_ring_wait_acquire (semantic source)` |
| `Tutorial08RepairedRingLaunch` | `concrete_repaired_ring_completed_readback` | pass | `t08_ring_wait_acquire (semantic source)` |
| `Tutorial08RepairedRingLaunch` | `concrete_repaired_ring_negatives` | pass | `t08_ring_wait_acquire (semantic source)` |

Static gate checks verified clean on the branch (zero new frozen rows via `scripts/check_frozen_base.py --main fork/main`, `scripts/check_registry_affected_kernels.py`, `scripts/check_assumption_citers.py`, `scripts/check_trust_kernel_labels.py`, `scripts/check_source_trust.py`, `scripts/check_docs.py`, `scripts/check_ledger_summary.py`, zero new `.atomic .sys` launches, zero new `CountingEdge`s, zero sorry/axioms via `scripts/check_test_sorry.py`, clean source AST/ABI/mutation checks, clean `scripts/local_gate.sh --no-lean`, and candidate-only temporary-table checks passing `check_frozen_statements.py` (`[ok] 1 frozen statement(s) and 1554 definition(s)`) and `check_frozen_witnesses.py` (`[ok] 1 witnessed`)). No GPU run was part of these checks.

## Proposed frozen closure

The proposed statement fingerprint (unchanged on `fork/main` `5b4111531` + `#1824` (`1669004c4`) + `#1833` (`0b8ce7011`)) is `6162be9f5271504510515f4bdd317fa4675d9f4b5e7ffb800b6ac6820e1f5751`. The read-only `elaborate` helper of `scripts/check_frozen_statements.py` elaborated this candidate in `bench.dist.tutorials.T08.Proofs.K21RepairedRingProofs` with `jobs=1`, verified every overlapping definition against `documents/dist/FrozenDefinitions.tsv`, and verified the candidate row plus all `1,554` reachable definitions via `scripts/check_frozen_statements.py` on temporary copies (`[ok] 1 frozen statement(s) and 1554 definition(s) under them match their recorded fingerprints`, exit 0). Tracked frozen tables remain untouched.

For reproduction from the repository root on the branch over `fork/main` `5b4111531` (`5b411153154cfc1cd0d0674fd276d26d16eb3817`) + `#1824` (`1669004c4`) + `#1833` (`0b8ce7011`), use `PYTHONPATH=scripts python3 -B` with this input:

```python
import check_frozen_statements as f

name = "VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRing_launch_correct"
module = "bench.dist.tutorials.T08.Proofs.K21RepairedRingProofs"
old = dict(f.read(f.DEFINITIONS, f.DEFINITION_HEADER)[1].values())
rows, deps, _ = f.elaborate([(name, module, "", "")], jobs=1)
assert all(old[n] == deps[n] for n in old.keys() & deps.keys())
print(rows[name], len(deps))
for n in sorted(deps.keys() - old.keys()):
    print(n, deps[n])
```

Relative to `fork/main` base `5b4111531` (`FrozenStatements.tsv`: `342` lines / `334` signed statements; `FrozenDefinitions.tsv`: `5,458` lines / `5,455` definitions; `FrozenWitnesses.tsv`: `339` lines; `SourceTrustPrints.tsv`: `142` lines / `140` distributed clients), of `1,554` reachable definitions, `1,490` match recorded fingerprints (`0` changed) and `64` are newly covered relative to `fork/main`: the `63` `K21RepairedRing*` definitions below plus `VeriTile.Dist.Assumption.t08_ring_wait_acquire` (`37361280edf605ea4070418342f337d7989bbfd89a1ce7703b4e2549fe150e16`, signed with `#1824`):

| Definition | Proposed SHA-256 |
| --- | --- |
| `VeriTile.Bench.T08.K21RepairedRing.RingInitEnv` | `1806862cde79a54aa4755d7d07dbf790f9034f7c86a2f04a82621e46fc0170b6` |
| `VeriTile.Bench.T08.K21RepairedRing.RingInitEnv.mk` | `1a5fcafe50ca7672c711771a75db176b6a1836baeb831241ff6272ab54cce019` |
| `VeriTile.Bench.T08.K21RepairedRing.RingLiveRegs` | `22bd262ab0eae39e60ffa238775239d53b3574aa152f9636a964025408c0cdc3` |
| `VeriTile.Bench.T08.K21RepairedRing.RingLiveRegs.mk` | `96921f9b8c2d075b81812b9e886bc05fb15441dfd0eaa4cc3d0dd73c634da3c9` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage` | `2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.casesOn` | `4bf90b63c052e8e78ac8094eb4fd55d87b06b893d578a88bc1e0583edf26a573` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.next` | `0bf8b00d76bfb52ff021d6ebefcaf4069ccf3e7dbd34de2ece6c36f06d96395a` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.rec` | `704d0203c9a7ed091113790eed296e5c339a4750b92e0741f2f4474859b0f962` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s0Put` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s0WaitIn` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s1K21SyncBump` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s1Put` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s1SyncWait` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s1WaitIn` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s1WaitRed` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s2K21SyncBump` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s2Put` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s2SyncWait` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s2WaitIn` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s2WaitRed` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s3K21Out` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s3WaitIn` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.RingStage.s3WaitRed` | `1b110cccfd1235f9828b692c8168225284784c742ad831daa9afa0b8aeebc5a7` |
| `VeriTile.Bench.T08.K21RepairedRing.compiledRingBody` | `cdb08535490a082bd9f7aa7f2af98634593d9bfb84d97ae72576a3e534ab005a` |
| `VeriTile.Bench.T08.K21RepairedRing.flatInAddr` | `db23597fd1cb4aa04b0c53a7025edcfefd01a5aca63a223db67f7b689a33e4c3` |
| `VeriTile.Bench.T08.K21RepairedRing.flatRedAddr` | `0ab43240b6bd0a21c257a6fe5a9f3c1d959a4667e2d03a144a5c88d7b05899ad` |
| `VeriTile.Bench.T08.K21RepairedRing.isFlatSymm` | `fbf0c141e7e8c9ba59e610825649dfae21c81aff9ce70d1f3156f1f98fedb73e` |
| `VeriTile.Bench.T08.K21RepairedRing.ringArgs` | `6a451cedbf9ca925bfbbdcc60b61c236454a53bf1bfc4d1e4f8532b78d6a80fc` |
| `VeriTile.Bench.T08.K21RepairedRing.ringBlockState` | `4c16617d3714d8bd806e2f6bfff87c39d252b7c5fd52bfec5a09ba4863d69621` |
| `VeriTile.Bench.T08.K21RepairedRing.ringCursor` | `a5b20fffb405297b6dcee97adb32fba83e8dc6bd1116292ef5c31eedb27581b8` |
| `VeriTile.Bench.T08.K21RepairedRing.ringReduceScatterFused` | `15e39b0725e02b05f6ccbb44bcc674d49853d434471b2584dc6db0bce10aaeb2` |
| `VeriTile.Bench.T08.K21RepairedRing.ringStageGuard` | `368a18430a0f2d495f3ea433f6f7a25c545f40ae9ee7528979bc74e7085ca903` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.RPC` | `2604baae7fb2ae7e6b860d456988c253216602fc66da7be0cc83985a8e5f8d9e` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.RPC.casesOn` | `36fe6bb99b1ec2dee2d38baf64b031253ff2d77eca83875ad782fb0bc935891b` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.RPC.ctorIdx` | `fefa1bff26f352d58b02f9dac02de33d0e4e78833360b7bf2a065c4db7fcf4c1` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.RPC.prodSet` | `718136e552d29e53ae07846fce8ba7afb4a2d0a36f2b14469e2639e43a66d9fb` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.RPC.prodStop` | `718136e552d29e53ae07846fce8ba7afb4a2d0a36f2b14469e2639e43a66d9fb` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.RPC.prodStore` | `718136e552d29e53ae07846fce8ba7afb4a2d0a36f2b14469e2639e43a66d9fb` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.RPC.rec` | `7710715d87246d7e873bc1596e2b9359b0684981dc3aa56dbb8b045c7e698c81` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.RPC.ring` | `2379fdfc96d342f7a53121680fea46988e897d74fff4d5e1bc537aa0fd6eb5f7` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.RepairedRingEnv` | `e0239780d7b0db9bc24891223efb75319a4860cf3815175e07d9997f23b6dee1` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.RepairedRingGemmPost` | `2f1d7a3b8358c88670728dbbe6153a7dd14d80c07bc73ae61262ba90ee004d79` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.WrittenByRepairedRing` | `b8dd0639f6c3dd046741d3b905949d5af49c62206b31a6399dbf8fc5b6e8d298` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.failSeg` | `fb6c61e7816e9dad90bf5235eb0a123e87392cb217c8e58bff3cf57dbe916691` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.flatProdAfterRmw` | `ee74929e3103d34e61f9a9af77faa4052af1376cb549bb6583205ff9a2a1f9f2` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.flatProdProg` | `3e69b5a3400c0c3a4ae75ea62da865b61ae2c789413cabd6aeb7f27894fa0a47` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.flatProdStoreSeg` | `1af97c929baa32e2fd5626ec70b87b102ab3f31d6fcd219ac9c851a87c9471af` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRingLaunch` | `2260967b1f752f179c75b00438251b48fae20bd9a255adc865b730debc0af3bc` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRingProg` | `4c6041fd9304ad29cc95d08cc48722f93a45867c71dcebb1e9d740506c483259` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.ringRoster` | `f3a7f035755c8e8651aed0c3b59f6322528f29761333d1a3014c2c978168db0f` |
| `VeriTile.Bench.T08.K21RepairedRingLaunch.unusedRPCProg` | `4d376535f8f997c9c9c7418b2a8d97bfba463a50c56e0ad26cf08a7d8aabc0f0` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.afterK21InPlaceNodes` | `2394ccc8df3681a1408398aa5aca96cf49f5392979bf437212dba5c9a9718f95` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.afterSyncNodes` | `581dd26bc2083eb7220b1081c775f8b6eb07c578955eda7d4989ef87fd37c461` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.afterWaitRedNodes` | `0159858f3655b6edf65df2aa5397a7bafd8869835ba44842f6e7dd82225ebd41` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.curAfterPut` | `f90b109879306ebb00f9b0cdff667704530a9f28b3c3eff803524129177c1f51` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.curAfterSyncWait` | `6b6f498fd9d647939a12684cbb079fc5a73b57ecb961337c8e695536f775a8d9` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.curAfterWaitIn` | `905ca30afb224be9c64c2b64a3057b1a09f0fdb2800a907c90ed043823578187` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.cursorAfterSyncBump` | `85d5e1c03c0da420b1e438897bb8c0ef6a708dc67b4b2992fdd73ead330f56a5` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.cursorAtK21` | `ea7f1702da40a90fbba3f00db204f4a6449a59760acff79eb0e1d0ae6b9f9440` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.loopBodyNodes` | `07aec6cb89b554551ac19f469815da3342e5f8ebf342c22ba7f5c18b2d125e7c` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.phase0Pair` | `ff4ce9f51ad5d7aca0280b2396a3085170f5415a2b5dde3ce8de8a990657baee` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.stageBindStmt` | `827bbce12539927913d042434fe4979414f7b5399d450d1bba846807a8aa4623` |
| `_private._.0.VeriTile.Bench.T08.K21RepairedRing.takeCuts` | `d5dee69b972cee821485ddc2305dbabe487943bedfc1a0e0dde4fd1cf0fa35e7` |

### Proposed signing rows and users

The following entries are proposals only. Relative to `fork/main` base `5b4111531` (`FrozenStatements.tsv` at `342` lines / `334` signed statements, ending at line 342), the proposed `FrozenStatements.tsv` row is **`<ID>`** — the next append line after `#1833`'s seven rows in signing order (`#1824` → `#1833` → `#1898` → `#1963`). Replace `<date>` and `<ID>` at signing.

**FrozenStatements.tsv** — append one tab-separated row.

```text
VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRing_launch_correct	bench.dist.tutorials.T08.Proofs.K21RepairedRingProofs	6162be9f5271504510515f4bdd317fa4675d9f4b5e7ffb800b6ac6820e1f5751	<date>, owner list 41 item 11 (#1859) + owner list 43 item 10 option (a) & owner list 45 item 12 D1 (a) (widened A24 t08_ring_wait_acquire and A13 affected kernels), launch-level ImplementsAll + Completes + CanCompleteFromEveryPrefix over compiledRingBody beside unchanged rows 179-185; our own newly written single-CTA fused ring, not the upstream form (ring_reduce_scatter_repaired.py, tied via bench/dist/tutorials/T08/check_sources.py); 32 producers are a hand-written model (flatProdProg, starting from the post-GEMM store); ring CTA modelled as one whole-CTA agent (wholeCta := true, 1-member ringRoster, A13/D8, DL-31); collectiveReady := fun _ => true; fixed N = 4, grid = (1,), BLOCK_SIZE = 2, single call from cleared flags; real-valued BF16 cells (no IEEE/BF16 hardware rounding); not run on GPU at N = 4 (separate 2-rank empirical H800 run in tutorials-repaired-001 / #1894 is not assumed); inlined K21 accumulation loop is not AST-checked against K21.addContinuous
```

**FrozenDefinitions.tsv** — add the `63` `K21RepairedRing*` definition/SHA-256 pairs in the preceding table (with `VeriTile.Dist.Assumption.t08_ring_wait_acquire` signed in `#1824`). Leave all `1,490` shared entries unchanged.

**FrozenWitnesses.tsv** — add one row referencing the `hA24`-carrying public client witness `concrete_repaired_ring_launch_judgments`.

```text
VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRing_launch_correct	VeriTile.Tests.T08RepairedRingLaunch.concrete_repaired_ring_launch_judgments	tests.lean.dist.Tutorial08RepairedRingLaunch	Carries shared registered A24 premise hA24 (Assumption.t08_ring_wait_acquire): on the four-rank K = 2 nonzero fixture (A p (r,k) = 1+p+r+2*k, B p (k,c) = 1+p+k+c) from cleared flags and RingInitEnv registers, instantiates repairedRing_launch_correct for ImplementsAll, Completes, and CanCompleteFromEveryPrefix on the 36-CTA launch over compiledRingBody (and concrete_repaired_ring_completed_readback hA24 reads back all eight nonzero BF16-exact outputs 98, 126, 122, 158, 146, 190, 170, 222 and untouched exterior sentinel 42). Real-valued S3 cells; no IEEE/BF16 hardware rounding claim.
```

**SourceTrustPrints.tsv** — add the observed trust print at row `<ID>`, matching the rows `180–181` and `#1833` format.

```text
<ID>	VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRing_launch_correct	t08_ring_wait_acquire
```

**SourceTrust.tsv** — append `,<ID>` to the K21 `signed_ids` field on line 23 (`179-185,<ID_1>-<ID_7>,<ID>` after `#1833`, plus `,<OWN_1>-<OWN_7>` when `#2006` lands), add `<ID>=registry:A24` beside `180-181=registry:A24` and `#1833`'s `<ID_2>-<ID_3>=registry:A24` (and `#2006`'s `<OWN_2>-<OWN_3>=registry:A24`), record `registry:A13` and `decision:D8` in K21's source-boundary assumptions, and note that the new row covers our own newly written single-CTA fused ring (`ring_reduce_scatter_repaired.py`, not the upstream form). At signing, update the distributed client count in `scripts/check_source_trust.py` (`+1` over the post-`#1833` count; `140` on `5b4111531`) and regenerate the paper table.

**Users.** Only `tests/lean/dist/Tutorial08RepairedRingLaunch.lean` instantiates `repairedRing_launch_correct`. No downstream theorem depends on it.

This package proposes one statement. It records no signature, updates no frozen table, and leaves the `Result`, `Connected`, and `Findings` cells of `TargetLedger.md` unchanged.
