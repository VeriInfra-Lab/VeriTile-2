# T08 K19/K21 symbolic rank count · seven proposed signatures

## For the owner <!-- 要你看的地方 -->

1. Issue `#1813` (owner list 40 item 14 (a), under scope decision 3 of list 39) requests symbolic rank-count versions of the K19 and K21 (T08) whole-launch results **beside** the unchanged signed fixed-configuration (`N = 4`) rows (`FrozenStatements.tsv` lines 179–185). The decision requested here is whether to sign **seven additional theorems** in `VeriTile.Bench.T08.RingHandoffN` (unsigned on this branch). Checked against merged `fork/main` base commit `5b4111531` (`5b411153154cfc1cd0d0674fd276d26d16eb3817`; baseline tables: 342 statement lines / 334 rows, 5,458 definition lines / 5,455 defs, 140 prints) plus stacked `#1824` (`1669004c4`, which registers widened A24 `VeriTile.Dist.Assumption.t08_ring_wait_acquire` under owner list 45 item 12 D1 (a); `#1824` → `#1833` → `#1898` → `#1963` and `#2006` are pre-reviewed and signed together).
2. Every existing signed `N = 4` statement (`VeriTile.Bench.T08.RingHandoff.*`) and every recorded definition in `FrozenDefinitions.tsv` is untouched (`check_frozen_base.py --main fork/main` reports 0 changed and 0 new rows). The seven new symbolic-`N` statements sit **beside** the signed fixed-configuration rows and do not replace them.
3. For any rank count `N : Nat` under the explicit side condition `hN : 2 ≤ N`, the launch places `2 * N * N` repaired K19 producer CTAs and `N` single-node ring consumer CTAs in one `Dist.Launch`, with `putmem_signal_nbi_block` + device-side NVSHMEM acquire wait, verbatim S3 `K21.segment`, symbolic inner GEMM contraction dimension `K : Nat`, 1 row per rank (`M = N * 1`), 2 output columns, and one call starting from cleared flags (repeated calls remain outside scope, tracked in `#1274`). The model does not bound `N` by the GPU count of one node; GPU runs use fixed sizes.
4. The public client (`tests/lean/dist/Tutorial08RingHandoffN.lean`) instantiates the symbolic statements at `N = 4` (the signed rank count), `N = 2` (minimum valid ring size, exercising the `N - 2 = 0` boundary), `N = 3` (odd rank count with both intermediate `redReg` writeback and final `outReg` writeback), and `N = 8` (8-rank intra-node ring), checking exact S3 real-valued outputs, untouched-cell frame (`42`), early-start blocking, and stale-flag witnesses.
5. **A24 (`t08_ring_wait_acquire`, owner list 45 item 12 D1 (a)):** `#1824` (`1669004c4`, `#1800`) widens A24 (`t08_ring_wait_acquire`, candidate Statement SHA-256 `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`) to cover all **four** T08 single-node repaired ring launches: `RingHandoff.launch` (`N = 4`, `.global`), `RingHandoffOwnRank.launchOwnRank` (`N = 4`, `.ownRank`, `#1794` / PR `#2006`), `RingHandoffN.launch` (`2 ≤ N`, `#1813`), and `K21RepairedRingLaunch.repairedRingLaunch` (`#1859`, our own newly written single-CTA fused ring, not the upstream form). Consistent with rows 180 and 181, `ringN_implements_all` and `ringN_completes` carry `(_hA24 : Assumption.t08_ring_wait_acquire)` as an explicit premise and print only `t08_ring_wait_acquire (semantic source)` under `#print_trust_assumptions` (pinned with `#guard_msgs` in both `RingHandoffN.lean` and `Tutorial08RingHandoffN.lean`), while the other five symbolic-`N` candidates (`ringN_gemm_reduce_scatter`, `ringN_can_complete_from_every_prefix`, `no_early_ringN_before_counter`, `no_early_k21N_before_delivery`, `stale_inFlagN_allows_early_ring`) remain A24-free (`#print_trust_assumptions`: `none`, also pinned with `#guard_msgs`) with closed A24-free witnesses (`n4_readback_and_frame`, `n2_readback_and_frame`, `n3_readback_and_frame`, and `n8_completes_and_readback` obtain their completing runs from `ringN_can_complete_from_every_prefix`). All seven candidates carry active `#stmtSurfaceSubset` gates in `RingHandoffN.lean`, with `VeriTile.Dist.Assumption.t08_ring_wait_acquire` in the allowlists of `ringN_implements_all` and `ringN_completes`.
6. **Ledger scope:** Unsigned K19 and K21 notes sit **beside** the unchanged signed `N = 4` rows (`FrozenStatements.tsv` lines 179–185) in `documents/TargetLedger.md`. Retain every other T08 limitation: single call from cleared flags (`#1274`), fused host-loop CTA model (`ring r`, program order standing in for `same_rank_current_stream_order`), `K21` at `num_programs = 1, BLOCK_SIZE = 2, N = 2`, 1 row per rank × 2 output columns, post-GEMM scalar producer cut, S3 exact real `bf16` cells (no floating-point rounding claim), and the fact that the model does not bound `N` by the GPU count of one node (GPU runs use fixed sizes). The repaired kernel is our own newly written single-CTA fused ring, not the upstream form (`ring_reduce_scatter_repaired.py`). Its per-CTA correspondence (`#1314`, `K21RepairedRing.lean`) relates it to the fixed `N = 4` model `RingHandoffLaunch` only. No theorem relates it to the symbolic-`N` launch of `#1813`. The launch-level theorem is `#1859`.

### 要你看的地方

1. **符号进程数新增 7 条定理（清单 40 第 14 项 (a)，`#1813`）：** 在不改动、不替换既有已签 `N = 4` 行（`FrozenStatements.tsv` 第 179–185 行）的前提下，并列新增 7 条 `RingHandoffN` 定理（`2 ≤ N`，不设单节点 GPU 上界，GPU 实测仍用固定规模）。基线为 `fork/main` `5b4111531`（342 行 / 334 条声明，5,458 行 / 5,455 条定义，140 条分布式打印记录）叠加 `#1824` `1669004c4`，`#1824` → `#1833` → `#1898` → `#1963` 与 `#2006` 按清单 45 第 12 项统一预审并签字。
2. **扩围 A24 一致性（清单 45 第 12 项 D1 (a)）：** `#1824` 将 A24（`t08_ring_wait_acquire`，Statement SHA-256 `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`）扩围覆盖全部四个 T08 单节点修复环启动（`RingHandoff.launch`、`RingHandoffOwnRank.launchOwnRank`、`RingHandoffN.launch`、`repairedRingLaunch`；修复环为 our own newly written single-CTA fused ring, not the upstream form）。仅 `ringN_implements_all` 与 `ringN_completes` 携带 `_hA24`，其余 5 条与对应见证均为 `none`，全部由 `#guard_msgs` 与 `#stmtSurfaceSubset` 锁定。
3. **行号与闭合定义：** 7 条候选按协调者签字顺序占用接下来的 7 个追加行 `<ID_1>..<ID_7>`（`main` `5b4111531` 末尾为第 342 行，下一空行为第 343 行；第 2、3 条在 `SourceTrust.tsv` 中标注 `<ID_2>-<ID_3>=registry:A24`）。7 条声明哈希全部复现，既有定义 0 变更，新增 55 条 `RingHandoffN.*` 定义（外加 `#1824` 的 1 条 A24 定义）。
4. **账本范围保留：** 保留全部既有 T08 限制（单次清零标志调用、融合单 CTA 环模型、S3 实数 `bf16` 无浮点舍入声明），且单 CTA 源码对应（`#1314`）仅对应固定 `N = 4` 模型，不对应符号 `N` 模型，启动级定理见 `#1859`。

## Exact candidates

Module `bench.dist.tutorials.T08.Proofs.RingHandoffN`, namespace `VeriTile.Bench.T08.RingHandoffN`. The following seven declaration headers are verbatim from `bench/dist/tutorials/T08/Proofs/RingHandoffN.lean`.

### 1. `ringN_gemm_reduce_scatter` (`RingHandoffN.lean:1097–1114`)

```lean
theorem ringN_gemm_reduce_scatter {N K : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (A : RankTensor N (TileIndex [N * 1, K]))
    (B : RankTensor N (TileIndex [K, 2]))
    (init : DistState)
    (hClr : ClearedRingFlags N init) (hEnv : RingK21Env N init)
    {sched final}
    (run : Run (launch hN w (fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit)))
      ((launch hN w (fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit))).initial init)
      sched final)
    (done_ : Complete final) :
    (∀ (r : Fin N) (q : Bool),
      final.mem.cell (outAddr r q) =
        .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder hN r') A B r (⟨0, by decide⟩, colFin q, PUnit.unit))) ∧
      final.mem.cell (outAddr r q) =
        .of .bf16 (some (∑ p : Fin N, ∑ k : Fin K,
          A p (finProdFinEquiv (r, ⟨0, by decide⟩), k, PUnit.unit) *
            B p (k, colFin q, PUnit.unit)))) ∧
    (∀ p, ¬ WrittenByRing N p → final.mem.cell p = init.cell p)
```

### 2. `ringN_implements_all` (`RingHandoffN.lean:1880–1894`)

```lean
theorem ringN_implements_all {N : Nat} {hN : 2 ≤ N} {w vals init}
    (hClr : ClearedRingFlags N init) (hEnv : RingK21Env N init)
    (_hA24 : Assumption.t08_ring_wait_acquire) :
    ImplementsAll (launch hN w vals) init
      (fun f =>
        (∀ (r : Fin N) (q : Bool),
          f.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder hN r).eval (fun p => vals p r q)))) ∧
        (∀ p, ¬ WrittenByRing N p → f.mem.cell p = init.cell p) ∧
        (∀ (s r' : Fin N) (q : Bool),
          ∃ (iProd iOut : Nat), iProd < iOut ∧
            f.history[iProd]? = some (.segment (prod r' s q) ∅ {inAddr r' s q}) ∧
            f.history[iOut]? = some (.segment (ring s)
              {inAddr s s Bool.false, inAddr s s Bool.true, redAddr s s Bool.false, redAddr s s Bool.true}
              {outAddr s Bool.false, outAddr s Bool.true}) ∧
            ∀ p : Addr, HB (launch hN w vals) f.history p iProd iOut))
```

### 3. `ringN_completes` (`RingHandoffN.lean:1901–1904`)

```lean
theorem ringN_completes {N : Nat} {hN : 2 ≤ N} {w vals init}
    (hClr : ClearedRingFlags N init) (hEnv : RingK21Env N init)
    (_hA24 : Assumption.t08_ring_wait_acquire) :
    Completes (launch hN w vals) init
```

### 4. `ringN_can_complete_from_every_prefix` (`RingHandoffN.lean:1811–1813`)

```lean
theorem ringN_can_complete_from_every_prefix {N : Nat} {hN : 2 ≤ N} {w vals init}
    (hClr : ClearedRingFlags N init) (hEnv : RingK21Env N init) :
    CanCompleteFromEveryPrefix (launch hN w vals) init
```

### 5. `no_early_ringN_before_counter` (`RingHandoffN.lean:192–209`)

```lean
theorem no_early_ringN_before_counter {N : Nat} {hN : 2 ≤ N} {w vals init sched final}
    (hClr : ClearedRingFlags N init) (hEnv : RingK21Env N init)
    (run : Run (launch hN w vals) ((launch hN w vals).initial init) sched final)
    (r s : Fin N) {n : Nat}
    (hcnt : (final.mem.cell (cntAddr r s)).readAs .nat = some n) (hlt : n < 2) :
    final.mem.cell (inFlagAddr r s) = .of .nat 0 ∧
    (¬ ∃ mem' pend' v, Fire (launch hN w vals) final.toMachine (waitInEmit r s) mem' pend' v) ∧
    (∀ (k : Fin (N - 1)), segOf r ⟨k.val + 1, by omega⟩ = s →
      ∀ (j : Nat), final.history[j]? ≠
        some (.segment (ring r)
          {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
          (if k.val + 2 = N then {outAddr r Bool.false, outAddr r Bool.true}
           else {redAddr r s Bool.false, redAddr r s Bool.true}))) ∧
    (∀ (h : Fin (N - 1)), segOf r ⟨h.val, by omega⟩ = s →
      ∀ x ∈ final.history, x.event? ≠ some (ring r, .initiate (ringTransfer r h))) ∧
    (segOf r ⟨0, by omega⟩ = s →
      final.pc (ring r) = some (.ready (.ringWaitIn ⟨0, by omega⟩)) ∨
      final.pc (ring r) = some (.waiting (waitInEmit r s) [] (fun _ => .ringPut0)))
```

### 6. `no_early_k21N_before_delivery` (`RingHandoffN.lean:279–294`)

```lean
theorem no_early_k21N_before_delivery {N : Nat} {hN : 2 ≤ N} {w vals init sched final}
    (hClr : ClearedRingFlags N init) (hEnv : RingK21Env N init)
    (run : Run (launch hN w vals) ((launch hN w vals).initial init) sched final)
    (r : Fin N) (k : Fin (N - 1))
    (hflag0 : final.mem.cell (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) = .of .nat 0) :
    (¬ ∃ mem' pend' v, Fire (launch hN w vals) final.toMachine
      (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) mem' pend' v) ∧
    (∀ (j : Nat), final.history[j]? ≠
      some (.segment (ring r)
        {inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
         inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true,
         redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
         redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true}
        (if k.val + 2 = N then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
               redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true})))
```

### 7. `stale_inFlagN_allows_early_ring` (`RingHandoffN.lean:1914–1925`)

```lean
theorem stale_inFlagN_allows_early_ring {N : Nat} (hN : 2 ≤ N) (w : CellWrites)
    (vals : Fin N → Fin N → Bool → ℝ)
    (init : DistState) (r0 : Fin N) (sentinel0 sentinel1 : ℝ)
    (hStaleFlag : init.cell (inFlagAddr r0 (segOf r0 ⟨0, by omega⟩)) = .of .nat 1)
    (hSent0 : init.cell (inAddr r0 (segOf r0 ⟨0, by omega⟩) Bool.false) = .of .bf16 (some sentinel0))
    (hSent1 : init.cell (inAddr r0 (segOf r0 ⟨0, by omega⟩) Bool.true) = .of .bf16 (some sentinel1)) :
    ∃ sched final,
      Run (launch hN w vals) ((launch hN w vals).initial init) sched final ∧
      (∀ (r s : Fin N) (q : Bool), final.pc (prod r s q) = some (.ready .prodStore)) ∧
      final.mem.cell (redAddr (toRank r0) (segOf r0 ⟨0, by omega⟩) Bool.false) = .of .bf16 (some sentinel0) ∧
      final.mem.cell (redAddr (toRank r0) (segOf r0 ⟨0, by omega⟩) Bool.true) = .of .bf16 (some sentinel1) ∧
      final.mem.cell (redFlagAddr (toRank r0) (segOf r0 ⟨0, by omega⟩)) = .of .nat 1
```

### Domain and guarantees

- **Rank count & side condition.** `N : Nat` is symbolic under the single explicit hypothesis `hN : 2 ≤ N`. No upper hardware bound is needed by the proof; `N = 2` is the minimum ring size where every rank performs one stage-0 NBI send and one final-stage K21 reduction.
- **Inputs & preconditions.** `ClearedRingFlags N init` requires all `N * N` K19 counters (`cntAddr r s`), local ready flags (`inFlagAddr r s`), and symmetric reduction flags (`redFlagAddr r s`) to start at `0`. `RingK21Env N init` sets `pid = 0`, `num_pid = 1`, and scalar `N = 2` on each of the `N` ring CTAs. `w : CellWrites` is arbitrary. `K : Nat` is arbitrary in `ringN_gemm_reduce_scatter`.
- **Safety, final memory, and cross-rank HB.** `ringN_implements_all` establishes `SoundLaunch`, `DRF`, `¬ Fault`, exact ring-ordered S3 `bf16` outputs on all `N` ranks and both columns, frame preservation outside `WrittenByRing N`, and cross-rank `HB` from every producer store `prod r' s q` to `ring s`'s final K21 output write. `ringN_gemm_reduce_scatter` matches both signed S7 `gemmReduceScatter` and the explicit double sum over `Fin N` and `Fin K` via `ringOrder_covers`.
- **Progress.** `ringN_can_complete_from_every_prefix` proves deadlock freedom from every reachable prefix for every `N ≥ 2` by stage-by-stage induction over `0 .. N - 1`; `ringN_completes` exhibits a complete race-free run.
- **Negative and blocking controls.** `no_early_ringN_before_counter` and `no_early_k21N_before_delivery` prove that neither ring waits nor K21 / NBI initiations can fire before both local K19 contributors arrive or before incoming delivery arrives. `stale_inFlagN_allows_early_ring` proves that a stale `in_flag = 1` on any rank `r0 : Fin N` allows `ring r0` to copy pre-store sentinels into `toRank r0` before any producer executes.

## Concrete non-vacuous instances

The public client [`tests/lean/dist/Tutorial08RingHandoffN.lean`](../../tests/lean/dist/Tutorial08RingHandoffN.lean) (registered in `lakefile.toml`, `library/lakefile.toml`, and `scripts/local_gate.sh`, with zero `open private`) instantiates the symbolic statements at four distinct rank counts on `concreteA N p (r, k) = 1 + p + r + 2 * k`, `concreteB N p (k, c) = 1 + p + k + c` (`K = 2`), and untouched neighbor cell `neighborAddr = 42`:

- **`N = 4` (signed configuration rank count):** `n4_implements_all`, `n4_completes`, `n4_can_complete_from_every_prefix`, `n4_readback_and_frame` (all 8 outputs `98, 126, 122, 158, 146, 190, 170, 222` and neighbor `42`), `n4_early_counter_blocked`, `n4_early_k21_blocked`, and `n4_stale_flag_witness` (sentinels `99` and `101` copied to rank `3 = toRank 0`).
- **`N = 2` (minimum ring size `2 ≤ N`, boundary `N - 2 = 0`):** `n2_implements_all`, `n2_completes`, `n2_can_complete_from_every_prefix`, `n2_readback_and_frame` (outputs `23, 33, 31, 45` and neighbor `42`), `n2_early_counter_blocked`, `n2_early_k21_blocked`, and `n2_stale_flag_witness` (sentinels `77` and `88` copied to rank `1 = toRank 0`).
- **`N = 3` (odd rank count with intermediate `redReg` K21 writeback):** `n3_readback_and_frame` (outputs `52, 70, 67, 91, 82, 112` and neighbor `42`) and `n3_stale_flag_witness` (sentinels `55` and `66` copied to rank `2 = toRank 0`).
- **`N = 8` (8-rank intra-node ring):** `n8_completes_and_readback` (rank 0 col 0 = `532`, rank 4 col 1 = `1004`, neighbor `42`).

## Live RED mutation record

Two launch-definition mutations were tested live via targeted `lake build bench.dist.tutorials.T08.Proofs.RingHandoffN` (reverted and rebuilt cleanly afterward, exit 0), and seven per-theorem mutations were tested live via `lake env lean` on mutated copies (all seven exited 1):

1. **Launch mutation M1 (`RingHandoffNLaunch.lean`, `prodAfterRmw`: `[some (.of .nat 1)] => .prodSet` → `[some (.of .nat 0)] => .prodSet`):** publishes `in_flag := 1` on the first producer arrival instead of the second. `lake build` exited 1 in `RingHandoffNStep.lean:813,1024` (`inv_step_prod_fire` `rfl` failure; `inv_step` / `run_inv` fail `#axiomsClean`).
2. **Launch mutation M2 (`RingHandoffNLaunch.lean`, `ringTransfer`: `completion := some ...` → `completion := none`):** drops the `putmem_signal_nbi_block` completion signal. `lake build` exited 1 in `RingHandoffNLaunch.lean:926,937` (`sound_launch` fails).
3. **Per-theorem RED mutations (all exited 1):**
   - `ringN_gemm_reduce_scatter`: adding `1 +` to the expected double sum fails at `RingHandoffN.lean:1110` (`unsolved goals`).
   - `ringN_implements_all`: flipping `iProd < iOut` to `iOut < iProd` fails at `RingHandoffN.lean:1890` (`Application type mismatch`).
   - `ringN_completes`: dropping `hClr : ClearedRingFlags N init` fails `#axiomsClean` at `RingHandoffN.lean:2016` (`exit 1`).
   - `ringN_can_complete_from_every_prefix`: dropping `hClr : ClearedRingFlags N init` fails at `RingHandoffN.lean:1896` (`Application type mismatch`).
   - `no_early_ringN_before_counter`: weakening `n < 2` to `n ≤ 2` fails at `RingHandoffN.lean:216` (`omega could not prove the goal`).
   - `no_early_k21N_before_delivery`: changing `redFlagAddr = .of .nat 0` to `.of .nat 1` fails at `RingHandoffN.lean:295,302` (`unsolved goals` / `'change' tactic failed`).
   - `stale_inFlagN_allows_early_ring`: changing destination `toRank r0` to `r0` fails at `RingHandoffN.lean:1994` (`'change' tactic failed`).

## Verification record

- Targeted build: `LEAN_NUM_THREADS=12 lake build bench.dist.tutorials.T08.Proofs.RingHandoffNLaunch bench.dist.tutorials.T08.Proofs.RingHandoffNInv bench.dist.tutorials.T08.Proofs.RingHandoffNStep bench.dist.tutorials.T08.Proofs.RingHandoffN tests.lean.dist.Tutorial08RingHandoffN` exited 0.
- Axiom & sorry audit: `python3 -B scripts/check_test_sorry.py --compiled tests.lean.dist.Tutorial08RingHandoffN` exited 0 (`[ok] imported 1 test and bench module(s); 0 test axiom declaration(s), all approved; no inherited sorryAx, none in bench`).
- Every candidate theorem (all 7 in `RingHandoffN.lean`) and every client theorem (all 17 in `Tutorial08RingHandoffN.lean`) passes `#axiomsClean` (`[propext, Quot.sound, Classical.choice]`) and has its `#print_trust_assumptions` output pinned with `#guard_msgs` in both `bench/dist/tutorials/T08/Proofs/RingHandoffN.lean` and `tests/lean/dist/Tutorial08RingHandoffN.lean`: `t08_ring_wait_acquire (semantic source)` on `ringN_implements_all`, `ringN_completes`, `n4_implements_all`, `n4_completes`, `n2_implements_all`, and `n2_completes`; `none` on the other 5 candidates and 13 client theorems.
- Statement-surface gate: all 7 candidate theorems carry active `#stmtSurfaceSubset` commands in `bench/dist/tutorials/T08/Proofs/RingHandoffN.lean` (including `VeriTile.Dist.Assumption.t08_ring_wait_acquire` in the allowlists of `ringN_implements_all` and `ringN_completes`), passing Lean elaboration (`✓`) and `scripts/check_bench_dist_stmt_surface_subset.py` with 0 errors on a temporary `FrozenStatements.tsv` copy containing the 7 rows.
- Unchanged frozen base: `python3 -B scripts/check_frozen_base.py --main fork/main` exited 0 (334 `FrozenStatements.tsv` rows / 342 lines, 0 new; 5,455 `FrozenDefinitions.tsv` rows / 5,458 lines, 0 new on `5b4111531`).

## Proposed frozen closure

Elaborated with `scripts/check_frozen_statements.py` (`jobs=1`) in read-only mode against `fork/main` `5b4111531` + `#1824` (`1669004c4`), leaving all tracked frozen tables unchanged.

### Candidate statement fingerprints

| Declaration (`VeriTile.Bench.T08.RingHandoffN.*`) | Proposed SHA-256 |
| --- | --- |
| `ringN_gemm_reduce_scatter` | `4fc58d11acaa659e1e2f2055d7b436fcf391e4088055441cdf11ca8e4fa345ee` |
| `ringN_implements_all` | `af8c2b9c8405fdf0ca7cbe0143b13a88322d85052900a3b122a880d3143afcd7` |
| `ringN_completes` | `db873f5b584e5538e642a4cb672f45e345c01e88cf18b5257bdc773fe958c7f2` |
| `ringN_can_complete_from_every_prefix` | `713308e7162d1354561e4e3d20c80c74a39da1dfa3b152f78bb1e0a7924b76c8` |
| `no_early_ringN_before_counter` | `cb446be0ff163cc576a635aefe1fe56c601c82e3f262bdf3f78135b9b70ea356` |
| `no_early_k21N_before_delivery` | `951163cdd7820d44a37e4c967fa4f134b8a58137b9507c24c232b25fab154dfb` |
| `stale_inFlagN_allows_early_ring` | `869b6da708fd1703d54be6a5744f912eae49b324821508637f6761de41a574bb` |

For reproduction from the repository root, run `PYTHONPATH=scripts python3 -B` with:

```python
import check_frozen_statements as f

mod = "bench.dist.tutorials.T08.Proofs.RingHandoffN"
names = [
    "VeriTile.Bench.T08.RingHandoffN.ringN_gemm_reduce_scatter",
    "VeriTile.Bench.T08.RingHandoffN.ringN_implements_all",
    "VeriTile.Bench.T08.RingHandoffN.ringN_completes",
    "VeriTile.Bench.T08.RingHandoffN.ringN_can_complete_from_every_prefix",
    "VeriTile.Bench.T08.RingHandoffN.no_early_ringN_before_counter",
    "VeriTile.Bench.T08.RingHandoffN.no_early_k21N_before_delivery",
    "VeriTile.Bench.T08.RingHandoffN.stale_inFlagN_allows_early_ring",
]
old = dict(f.read(f.DEFINITIONS, f.DEFINITION_HEADER)[1].values())
rows, deps, _ = f.elaborate([(n, mod, "", "") for n in names], jobs=1)
assert all(old[n] == deps[n] for n in old.keys() & deps.keys())
for n in names:
    print(n, rows[n][1])
print("total:", len(deps), "shared:", len(old.keys() & deps.keys()), "new:", len(deps.keys() - old.keys()))
```

### Newly covered definitions (55 `RingHandoffN` + 1 A24 `t08_ring_wait_acquire` from `#1824` = 56 of 1172 reachable; 1116 identical in `FrozenDefinitions.tsv`)

The 55 newly covered definitions in namespace `VeriTile.Bench.T08.RingHandoffN` are listed below, plus `VeriTile.Dist.Assumption.t08_ring_wait_acquire` (`37361280edf605ea4070418342f337d7989bbfd89a1ce7703b4e2549fe150e16`, signed with `#1824`). The 1116 shared definitions match `documents/dist/FrozenDefinitions.tsv` at `5b4111531` byte-for-byte.

| Definition within `VeriTile.Bench.T08.RingHandoffN` | Proposed SHA-256 |
| --- | --- |
| `ClearedRingFlags` | `19b5d91629f43e41f42fadc16709f0dc7cae8c6affaa28325e045f189af84b68` |
| `ClearedRingFlags.mk` | `7636aebda560f9c0510a0cd8c3c7f4f2f0c59e8f34ac11a6e2c997ecc88a0f2e` |
| `PC` | `36e62caf2a800ed0f8b494a70556e50bb4f1450b67f9d65b0c50e8baf7d42110` |
| `PC.casesOn` | `6caf0563ad340b2f7c35ed4d167ce3c8ac4f687ec42e43beda815308f8d8bdf5` |
| `PC.ctorIdx` | `0e6f3222385d6a7bd4450f172ce1bcaf1aa2c1f37a4cce8714dc7bb740b477d7` |
| `PC.prodSet` | `c45050d0a3f0f6e0108b9a9b74a689dc77fdf6e7a07659085049a5eb0bd2ad1e` |
| `PC.prodStop` | `c45050d0a3f0f6e0108b9a9b74a689dc77fdf6e7a07659085049a5eb0bd2ad1e` |
| `PC.prodStore` | `c45050d0a3f0f6e0108b9a9b74a689dc77fdf6e7a07659085049a5eb0bd2ad1e` |
| `PC.rec` | `a132dfe355612e11178d47a39b74bbb9aacb03114e58d73a7777e94ba71027c6` |
| `PC.ringPut0` | `c45050d0a3f0f6e0108b9a9b74a689dc77fdf6e7a07659085049a5eb0bd2ad1e` |
| `PC.ringRunK21` | `38ae01deea2d6fde9c889a241d066eeaed94b08d43ae9aaa655f56dedf7ea12b` |
| `PC.ringWaitIn` | `e00a4b0e7c2db3c0c7e3f08789982b6a10b27f056f263c3ee5dae6656b1c7d56` |
| `PC.ringWaitRed` | `38ae01deea2d6fde9c889a241d066eeaed94b08d43ae9aaa655f56dedf7ea12b` |
| `RingK21Env` | `19b5d91629f43e41f42fadc16709f0dc7cae8c6affaa28325e045f189af84b68` |
| `RingK21Env.mk` | `7468db808202dba27d7b906eff994424897a94a496c4ced1ce9b6259c9945a10` |
| `WrittenByRing` | `a36fe19f85941563fc36996a5856bb6b35301125d83515722ed376db5023c3b4` |
| `addOne` | `caef6c3a97e1b4dbf63b3c3541230d7d7578082251e6448c6ae26e090dade9fb` |
| `binTag` | `46ac7fe4bd420c35547c287cbcac5e10f7616caee2cf63b2e9be1b97a23f0017` |
| `cntAddr` | `daa5812513295abcf6d13e6b1e356d4ca8f996e05f639436523d86979c795528` |
| `colFin` | `818ce9051fb55feac0315ed3b6c16817ac19a8d31330a7f6e10df186b42f1a1d` |
| `colOff` | `9a6b04433cccfcf3e9bb0084e29299587281843713e5b1beefbb5351ebe96f5c` |
| `idleSeg` | `748441b77f053989b343cb922cc4b7008fb769cf8b8447fc61b40fdd45bee575` |
| `inAddr` | `ded17302def287c12771e9adf1d76172560407bc5bb33bdcdaa205916059b480` |
| `inFlagAddr` | `4a3bed49ce2454899e297452d25b51a545de6d096c069ebcee9d76870831c1a5` |
| `inReg` | `6844015e98bba297c3557cf6f4c87ac648ae1b77cce92a3b8db067e92cb833a8` |
| `isSymm` | `484e198012ed0ca549da8643113bc096282f69a400301b23c6173383a9389a57` |
| `launch` | `5ceee485cb0b5393667dfcfa483a3ed89f2e44d422e56289703455e9b179b90e` |
| `outAddr` | `e0bba39a66988cdd9426f592a7e5fa7547c898fe056902f6f0d695254d886719` |
| `outReg` | `2f4937e2934a745a82cff9da067d2fabf25218e395cc4d81a6380d26a9c72efb` |
| `prod` | `e9e077cedbda68be78cfa1c8911b81c734da5edb4773b6db773304a7317b0c79` |
| `prodAfterRmw` | `a04a8dcd2d3d2971e55e301afd01c210842c43c92907068c40e104727bb5b95c` |
| `prodCta` | `39c864c031e42ae93f2e35d28919c8a4e879dae1291eea5d70c84378c999f59c` |
| `prodLookup` | `d77abee134609aafb9a51ddb5178ee2e9527ec1cc04c83cdd3d63642fb17b716` |
| `prodProg` | `f087f73e80eb47b580d1d47abe6eeb28c4c31383f7caaa7705b24e3c941d5e26` |
| `prodRmwEmit` | `9df4d5097c646aedec938212bec31b4b2ba6230ef310c19924471bdef40e1e9a` |
| `prodSetEmit` | `8e09e900017b23c4de9262c97583dd277d82a1f877530c37f9dcbb23870207f7` |
| `prodStoreSeg` | `c0c788eaea856634362f9040085e8b2732c5db3b94e37923a00c78485a187f26` |
| `putEmit` | `745448568cd468e08299aa351c5718c841b58baca2467110915dbbe1469be3de` |
| `rankOf` | `d96bd1bff6bb0676db27bbf25927a1648a8798b7c836eca8bf68a37017b1f411` |
| `redAddr` | `b3fafa392451da390465cb8daf970a1c2a077b273653575698779f072c99ef2e` |
| `redFlagAddr` | `2eb91fa10cc52326685ab4ea30c738a9a3585551c5bf4f0a80546b25abc1bd03` |
| `redReg` | `3c64ff2f6172957cb413f211d14f34797bf085bce3d16a95e208d728f484c6e8` |
| `ring` | `6261ff963e4549dc3ab693233c598809ea7564d78a7ffdb5b1de746af45da65f` |
| `ringCta` | `50472fdb472df1efa6f9d74ba19059bbee461e0e253b8313bb22d84d2e405a5e` |
| `ringK21Seg` | `3751f06f1a18da5b5d9c1b439d3c8722a5e5e0e27e139ca5525a3cfdca3bc780` |
| `ringLookup` | `427a9d84bcc2ece003554d428385266acf8690b2cfd4b1cb941c91c42039e513` |
| `ringOrder` | `08fc625c8e82bee08f32ef0744c1d2ba23cdac60d2f9b9a2109f1c15bb09e82e` |
| `ringOrderStep` | `33d90504774051b1f101c20560d893ca16625427903fb52a67fe5c05f96be133` |
| `ringProg` | `eaed55365f49eea98c4a1b03769bbd630b15a4b0fd34b7e405e5c8ad9101cc56` |
| `ringTransfer` | `ff693d0e75ab9095b1d29475be07a16d11e85a7da46efb6538af6cb12f293547` |
| `segOf` | `a40d9d94ea508bff3287640ee30860702f0c31797a2b18845f97e4d1c8ecaf45` |
| `toRank` | `f865564e2c16b555c5f5f379c82772e2de1216d9a43cd7b13ad74a3a46e91016` |
| `unusedProg` | `941b0494d0df3c42dd0a45a442c49afb1cc37909e0f8530c73d14a6f0ff2b4f8` |
| `waitInEmit` | `2cb4e677841b654f5dfddcce8f67d26f5c82de9c7b5e975d241cb2420bb23656` |
| `waitRedEmit` | `d6ac4544c224806bccdb7b05b0ad574ef97d9ef0cf2a3ada8744349d39e457f3` |

### Proposed signing rows and users

The following entries are proposals only. On `fork/main` `5b4111531`, `FrozenStatements.tsv` has 342 lines (334 statement rows, ending at row 342); these seven rows append in the coordinator's signing order as **`<ID_1>..<ID_7>`** (next seven append lines at signing, starting at 343 if signed first). Replace `<date>` and `<ID_1>..<ID_7>` at signing.

**FrozenStatements.tsv** — append seven tab-separated rows:

```text
VeriTile.Bench.T08.RingHandoffN.ringN_gemm_reduce_scatter	bench.dist.tutorials.T08.Proofs.RingHandoffN	4fc58d11acaa659e1e2f2055d7b436fcf391e4088055441cdf11ca8e4fa345ee	<date>, list 40 item 14(a) (#1813), tutorial 08 (K19/K21) repaired single-node ring, symbolic rank count N ≥ 2, one call from cleared flags, beside the signed N = 4 rows
VeriTile.Bench.T08.RingHandoffN.ringN_implements_all	bench.dist.tutorials.T08.Proofs.RingHandoffN	af8c2b9c8405fdf0ca7cbe0143b13a88322d85052900a3b122a880d3143afcd7	<date>, list 40 item 14(a) (#1813) + list 45 item 12 D1(a) (A24), tutorial 08 (K19/K21) repaired single-node ring, symbolic rank count N ≥ 2, one call from cleared flags, carrying widened A24 t08_ring_wait_acquire, beside the signed N = 4 rows
VeriTile.Bench.T08.RingHandoffN.ringN_completes	bench.dist.tutorials.T08.Proofs.RingHandoffN	db873f5b584e5538e642a4cb672f45e345c01e88cf18b5257bdc773fe958c7f2	<date>, list 40 item 14(a) (#1813) + list 45 item 12 D1(a) (A24), tutorial 08 (K19/K21) repaired single-node ring, symbolic rank count N ≥ 2, one call from cleared flags, carrying widened A24 t08_ring_wait_acquire, beside the signed N = 4 rows
VeriTile.Bench.T08.RingHandoffN.ringN_can_complete_from_every_prefix	bench.dist.tutorials.T08.Proofs.RingHandoffN	713308e7162d1354561e4e3d20c80c74a39da1dfa3b152f78bb1e0a7924b76c8	<date>, list 40 item 14(a) (#1813), tutorial 08 (K19/K21) repaired single-node ring, symbolic rank count N ≥ 2, one call from cleared flags, beside the signed N = 4 rows
VeriTile.Bench.T08.RingHandoffN.no_early_ringN_before_counter	bench.dist.tutorials.T08.Proofs.RingHandoffN	cb446be0ff163cc576a635aefe1fe56c601c82e3f262bdf3f78135b9b70ea356	<date>, list 40 item 14(a) (#1813), tutorial 08 (K19/K21) repaired single-node ring, symbolic rank count N ≥ 2, one call from cleared flags, beside the signed N = 4 rows
VeriTile.Bench.T08.RingHandoffN.no_early_k21N_before_delivery	bench.dist.tutorials.T08.Proofs.RingHandoffN	951163cdd7820d44a37e4c967fa4f134b8a58137b9507c24c232b25fab154dfb	<date>, list 40 item 14(a) (#1813), tutorial 08 (K19/K21) repaired single-node ring, symbolic rank count N ≥ 2, one call from cleared flags, beside the signed N = 4 rows
VeriTile.Bench.T08.RingHandoffN.stale_inFlagN_allows_early_ring	bench.dist.tutorials.T08.Proofs.RingHandoffN	869b6da708fd1703d54be6a5744f912eae49b324821508637f6761de41a574bb	<date>, list 40 item 14(a) (#1813), tutorial 08 (K19/K21) repaired single-node ring, symbolic rank count N ≥ 2, one call from cleared flags, beside the signed N = 4 rows
```

**FrozenDefinitions.tsv** — add the 55 `VeriTile.Bench.T08.RingHandoffN.*` pairs from the preceding table (with `VeriTile.Dist.Assumption.t08_ring_wait_acquire` signed in `#1824`). Leave all 1116 shared entries unchanged.

**FrozenWitnesses.tsv** — append seven witness rows in `tests.lean.dist.Tutorial08RingHandoffN` (closed A24-free witnesses for the 5 A24-free statements; shared `hA24 : Assumption.t08_ring_wait_acquire` premise for `n4_implements_all` and `n4_completes`):

```text
VeriTile.Bench.T08.RingHandoffN.ringN_gemm_reduce_scatter	VeriTile.Tests.T08RingHandoffN.n4_readback_and_frame	tests.lean.dist.Tutorial08RingHandoffN	Closed A24-free witness (obtaining its completed run via n4_can_complete_from_every_prefix): on concrete K = 2 fixtures at N = 4 (and N = 2, 3, 8 in n2_readback_and_frame, n3_readback_and_frame, n8_completes_and_readback), every completed run writes exact S7 gemmReduceScatter outputs and preserves neighbor cell 42.
VeriTile.Bench.T08.RingHandoffN.ringN_implements_all	VeriTile.Tests.T08RingHandoffN.n4_implements_all	tests.lean.dist.Tutorial08RingHandoffN	Carries shared A24 premise hA24: instantiates ImplementsAll (SoundLaunch, DRF, no Fault, exact ring outputs, frame, and cross-rank HB) at N = 4 and N = 2 (n2_implements_all).
VeriTile.Bench.T08.RingHandoffN.ringN_completes	VeriTile.Tests.T08RingHandoffN.n4_completes	tests.lean.dist.Tutorial08RingHandoffN	Carries shared A24 premise hA24: exhibits a complete race-free run at N = 4 and N = 2 (n2_completes).
VeriTile.Bench.T08.RingHandoffN.ringN_can_complete_from_every_prefix	VeriTile.Tests.T08RingHandoffN.n4_can_complete_from_every_prefix	tests.lean.dist.Tutorial08RingHandoffN	Closed A24-free witness: instantiates CanCompleteFromEveryPrefix at N = 4 and N = 2 (n2_can_complete_from_every_prefix).
VeriTile.Bench.T08.RingHandoffN.no_early_ringN_before_counter	VeriTile.Tests.T08RingHandoffN.n4_early_counter_blocked	tests.lean.dist.Tutorial08RingHandoffN	Closed A24-free witness: instantiates counter-based early-ring blocking at N = 4 and N = 2 (n2_early_counter_blocked).
VeriTile.Bench.T08.RingHandoffN.no_early_k21N_before_delivery	VeriTile.Tests.T08RingHandoffN.n4_early_k21_blocked	tests.lean.dist.Tutorial08RingHandoffN	Closed A24-free witness: instantiates delivery-flag K21 blocking at N = 4 and N = 2 (n2_early_k21_blocked).
VeriTile.Bench.T08.RingHandoffN.stale_inFlagN_allows_early_ring	VeriTile.Tests.T08RingHandoffN.n4_stale_flag_witness	tests.lean.dist.Tutorial08RingHandoffN	Closed A24-free witness: with stale ready flag 1, ring 0 forwards pre-store sentinels to rank toRank 0 before any producer steps at N = 4 (99/101 -> rank 3), N = 2 (77/88 -> rank 1, n2_stale_flag_witness), and N = 3 (55/66 -> rank 2, n3_stale_flag_witness).
```

**SourceTrustPrints.tsv** — append the seven observed trust prints with IDs `<ID_1>..<ID_7>` equal to the actual append lines in signing order (matching the rows 180–181 format):

```text
<ID_1>	VeriTile.Bench.T08.RingHandoffN.ringN_gemm_reduce_scatter	none
<ID_2>	VeriTile.Bench.T08.RingHandoffN.ringN_implements_all	t08_ring_wait_acquire
<ID_3>	VeriTile.Bench.T08.RingHandoffN.ringN_completes	t08_ring_wait_acquire
<ID_4>	VeriTile.Bench.T08.RingHandoffN.ringN_can_complete_from_every_prefix	none
<ID_5>	VeriTile.Bench.T08.RingHandoffN.no_early_ringN_before_counter	none
<ID_6>	VeriTile.Bench.T08.RingHandoffN.no_early_k21N_before_delivery	none
<ID_7>	VeriTile.Bench.T08.RingHandoffN.stale_inFlagN_allows_early_ring	none
```

**SourceTrust.tsv** — append `,<ID_1>-<ID_7>` beside `179-185` on the K19 and K21 rows (`signed_ids` becoming `179-185,<ID_1>-<ID_7>`) and add `<ID_2>-<ID_3>=registry:A24` (the 2nd and 3rd of the seven rows) beside `180-181=registry:A24` at signing (after `#1824` signs A24).

**Users.** Only `RingHandoffN.lean` and the client `tests/lean/dist/Tutorial08RingHandoffN.lean` reference these candidates. No downstream theorem uses them.

This package requests seven new statements beside the seven signed `N = 4` statements. It records no signature and updates no frozen table; unsigned K19 and K21 notes sit beside the signed `N = 4` rows in `documents/TargetLedger.md`.
