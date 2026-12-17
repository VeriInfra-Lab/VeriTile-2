# T08 (`K19` / `K21`) `ownRank` companion · seven proposed signatures

### 要你看的地方

1. 按 `#1794` 决定（选项 (a)），本草案在已签 `.global` 行 `179–185` 旁新增 `7` 条 T08（`K19`/`K21`）`ownRank` 伴随定理，按签名队列顺序（D4 `#1891` `325–327`、T07 `#1896` `328–331`、D5 `#1903` `332–342`）拟定行号/ID **`343–349`**（若前方合入行数变动则顺移）。
2. 基线为 `fork/main` `0aae830d3`（`FrozenStatements.tsv` `324` 行/`316` 条，`FrozenDefinitions.tsv` `5,452` 行/`5,449` 条，`FrozenWitnesses.tsv` `321` 行，`SourceTrustPrints.tsv` `124` 行至 ID `324`）；全部已签行 `179–185` 与冻结表零改动。
3. 行 `180`（`ring_implements_all`）伴随定理 `ring_implements_all_ownRank` **移除了原后置条件的第 3 个合取项**（跨 rank 全地址 happens-before `∀ (s r' : Fin 4) (q : Bool), ..., ∀ p : Addr, HB ... f.history p iProd iOut`），原因是在 `reach := .ownRank` 下，多跳 `.shmem` 同步边每跳受 `Mode.Pairs .ownRank` 约束于接收方本 rank 地址（`p.space = .global b.rankOf`），当 `r' ≠ s` 时不存在单一地址同时满足各跳约束；`DRF`、无故障及 S7 `ringOrder` 输出与 frame 均完整保留，同 rank 及单跳 own-rank `HB` 另由辅助定理 `ring_same_rank_hb_ownRank` 与 `ring_hop_hb_ownRank` 证出。
4. 其余 `6` 条伴随定理（对应行 `179, 181–185`）除将 `launch` 替换为 `launchOwnRank`（仅置 `reach := .ownRank`）外与原声明完全一致；定义闭包 `1,170` 项中 `1,169` 项与 `FrozenDefinitions.tsv` 字节一致（`0` 变更），仅新增 `1` 项定义（`launchOwnRank`）。
5. 全部 `7` 条候选定理与 `6` 条客户端见证定理均通过 `#axiomsClean`，且 `#print_trust_assumptions` 经 `#guard_msgs` 固定为 `none`（与行 `179–185` 一致；签入时 `SourceTrust.tsv:22–23` 拟将 `signed_ids` 更新为 `179-185,343-349`）；`0` 处 ML1 位点，`0` 处 `CountingEdge`。
6. 与开放中的 `#1824`（A24）交互说明：本草案基于 `#1824` 合入前的 `fork/main` `0aae830d3`；若 `#1824` 先于或与本包一同合入，行 `180–181` 伴随定理（`ring_implements_all_ownRank`、`ring_completes_ownRank`）可按 `#1824` 相同方式接收 `(_hA24 : Assumption.t08_ring_wait_acquire)`。
7. 保留全部 T08 单次清零调用模型边界与局限（单节点 `N = 4`、`2` 列、S3 实数算术无浮点舍入声明、手工融合单 CTA 环模型；对照用的 `ring_reduce_scatter_repaired.py` 属于 our own newly written single-CTA fused ring, not the upstream form）；零 `open private` 公共客户端提供全部 `7` 条伴随定理的非空具体见证。

## For the owner

1. [Issue #1794](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1794) (`[list 39 10(i)] Visibility reach: try ownRank on the 8 global rows and the D4 A2A launch`) tests whether the T08 (`K19` / `K21`, signed rows `179–185`) single-node `N = 4` repaired ring proofs work at `reach := .ownRank` rather than `reach := .global`. Following Option (a) on `#1794`, this draft package proposes **seven additional theorems** in `bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank`, sitting **beside** the seven unchanged signed `.global` rows (`documents/dist/FrozenStatements.tsv:179–185`). All seven candidate theorems are unsigned.
2. The evidence base commit is `fork/main` [`0aae830d3`](https://github.com/VeriInfra-Lab/VeriTile-2/commit/0aae830d3837c6f323d2c43e0cca8b07846dc3e2). At that base, `documents/dist/FrozenStatements.tsv` has `324` lines (`316` rows), `documents/dist/SourceTrustPrints.tsv` has `124` lines ending at stable ID `324`, `documents/dist/FrozenWitnesses.tsv` has `321` lines (`316` rows), and `documents/dist/FrozenDefinitions.tsv` has `5,452` lines (`5,449` recorded definitions per `check_frozen_base.py`). Under the `#1794` signing order (D4 `#1891` at `325–327`, T07 `#1896` at `328–331`, D5 `#1903` at `332–342`), the proposed rows/IDs here are **`343–349`** (shift accordingly if earlier packages land with different row counts or in a different order).
3. `launchOwnRank w vals` (`{ launch w vals with reach := .ownRank }`) matches `RingHandoff.launch w vals` on every field except `reach := .ownRank`. All producer-to-consumer publication edges (`prodStore` → `prodRmw` → `prodSet` → `waitIn`) use GPU-scope atomics on the same rank `r` (reach-independent under `Mode.Pairs`), and every cross-rank ring delivery handoff (`ringTransfer (fromRank r) k` → `waitRedEmit r s` → `K21`) synchronizes on `redAddr r s q`, which lies on the acquiring agent's own rank (`p.space = .global (ring r).rankOf`). The proof uses **0 `CountingEdge`s** (`scripts/check_counting_edges.py` exit `0`) and **0 `.atomic .sys` accesses** (**0 ML1 sites**, `scripts/check_sys_transfer_launches.py` exit `0`, `scripts/sys-transfer-launches.tsv` unchanged).
4. **Row 180 companion (`ring_implements_all_ownRank`) — what was removed and why:** signed row `180` (`RingHandoff.ring_implements_all`) carries a 3rd postcondition conjunct `∀ (s r' : Fin 4) (q : Bool), ∃ (iProd iOut : Nat), iProd < iOut ∧ f.history[iProd]? = some (.segment (prod r' s q) ∅ {inAddr r' s q}) ∧ f.history[iOut]? = some (.segment (ring s) ... {outAddr s Bool.false, outAddr s Bool.true}) ∧ ∀ p : Addr, HB ... f.history p iProd iOut`. Under `reach := .ownRank`, `Mode.Pairs .ownRank p a b (.shmem o) (.shmem o')` requires `p.space = .global b.rankOf`. When `r' ≠ s`, the path from `prod r' s q` to `ring s`'s final K21 crosses 1–3 distinct acquiring ranks through `.shmem` edges, so no single cell `p` satisfies `p.space = .global b.rankOf` at every hop simultaneously and `∀ p : Addr, HB ... p iProd iOut` cannot hold at `.ownRank`. `ring_implements_all_ownRank` therefore removes that 3rd conjunct while keeping `Safe` (`SoundLaunch`, `DRF`, fault freedom), S7 `ringOrder` outputs on all 4 ranks and both columns, and untouched-cell frame. That removed conjunct is unused by `DRF`, `noFault`, or output/frame correctness; same-rank producer-to-K21 `HB` (`ring_same_rank_hb_ownRank`) and per-hop own-rank delivery-to-K21 `HB` (`ring_hop_hb_ownRank`, for `p.space = .global r.val`) are proved as auxiliary theorems in the same module.
5. **Interaction with `#1824` (A24):** this draft package is based on `fork/main` (`0aae830d3`) prior to `#1824` (which proposes registering A24 on T08 rows `180–181`). If `#1824` lands before or alongside this package, the companions of rows `180` and `181` (`ring_implements_all_ownRank` and `ring_completes_ownRank`) can take `(_hA24 : Assumption.t08_ring_wait_acquire)` identically to `#1824` without changing any proof step.
6. Keep all seven existing signed `.global` rows (`179–185`) unchanged. The seven new `ownRank` rows sit **beside** them under the same repaired single-node `N = 4` model limits (one call starting from cleared flags per Q6 (a); repeated calls remain outside scope in `#1274`; fixed `4`-rank × `4`-segment × `2`-column geometry; producers start at post-GEMM scalar stores `prodStoreSeg`; K21 runs as 1 CTA with `BLOCK_SIZE = 2`, `N = 2`; fused device-CTA ring model standing in for host stream order so a host-driven deployment requires `same_rank_current_stream_order`; dtype-erased S3 real arithmetic with no floating-point rounding claim; the separate standalone `#1314` kernel `ring_reduce_scatter_repaired.py` is our own newly written single-CTA fused ring, not the upstream form, and carries only a per-CTA solo-execution correspondence check rather than a launch-level compiled-body theorem).

## Exact candidates

Module `bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank`, namespace `VeriTile.Bench.T08.RingHandoffOwnRank`. The companion launch definition and all seven candidate theorem headers below are verbatim from [`bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean`](../../bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean).

```lean
-- lines 52–53
def launchOwnRank (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Launch PC :=
  { launch w vals with reach := .ownRank }
```

### Candidate 1 (beside signed row 179 `RingHandoff.ring_gemm_reduce_scatter`)

Verbatim header from `RingHandoffOwnRank.lean` (lines `1496–1513`):

```lean
theorem ring_gemm_reduce_scatter_ownRank {K : Nat} (w : CellWrites)
    (A : RankTensor 4 (TileIndex [4 * 1, K]))
    (B : RankTensor 4 (TileIndex [K, 2]))
    (init : DistState)
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    {sched final}
    (run : Run (launchOwnRank w (fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit)))
      ((launchOwnRank w (fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit))).initial init)
      sched final)
    (done_ : Complete final) :
    (∀ (r : Fin 4) (q : Bool),
      final.mem.cell (outAddr r q) =
        .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder r') A B r (⟨0, by decide⟩, colFin q, PUnit.unit))) ∧
      final.mem.cell (outAddr r q) =
        .of .bf16 (some (∑ p : Fin 4, ∑ k : Fin K,
          A p (finProdFinEquiv (r, ⟨0, by decide⟩), k, PUnit.unit) *
            B p (k, colFin q, PUnit.unit)))) ∧
    (∀ p, ¬ WrittenByRing p → final.mem.cell p = init.cell p)
```

### Candidate 2 (beside signed row 180 `RingHandoff.ring_implements_all`)

Verbatim header from `RingHandoffOwnRank.lean` (lines `1523–1529`):

```lean
theorem ring_implements_all_ownRank {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    ImplementsAll (launchOwnRank w vals) init
      (fun f =>
        (∀ (r : Fin 4) (q : Bool),
          f.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder r).eval (fun p => vals p r q)))) ∧
        (∀ p, ¬ WrittenByRing p → f.mem.cell p = init.cell p))
```

*Delta from signed row `180`:* replaces `launch` with `launchOwnRank` (`reach := .ownRank`) and removes the 3rd postcondition conjunct (`∀ (s r' : Fin 4) (q : Bool), ∃ (iProd iOut : Nat), iProd < iOut ∧ ... ∧ ∀ p : Addr, HB ... f.history p iProd iOut`) because cross-rank multi-hop `.shmem` chains have no single address `p` satisfying `p.space = .global b.rankOf` at every hop under `Mode.Pairs .ownRank`. Keeps `Safe` (`SoundLaunch`, `DRF`, no fault), S7 `ringOrder` outputs on all 4 ranks and both columns, and untouched-cell frame.

### Candidate 3 (beside signed row 181 `RingHandoff.ring_completes`)

Verbatim header from `RingHandoffOwnRank.lean` (lines `1543–1545`):

```lean
theorem ring_completes_ownRank {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    Completes (launchOwnRank w vals) init
```

### Candidate 4 (beside signed row 182 `RingHandoff.ring_can_complete_from_every_prefix`)

Verbatim header from `RingHandoffOwnRank.lean` (lines `1536–1538`):

```lean
theorem ring_can_complete_from_every_prefix_ownRank {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    CanCompleteFromEveryPrefix (launchOwnRank w vals) init
```

### Candidate 5 (beside signed row 183 `RingHandoff.no_early_ring_before_counter`)

Verbatim header from `RingHandoffOwnRank.lean` (lines `234–251`):

```lean
theorem no_early_ring_before_counter_ownRank {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launchOwnRank w vals) ((launchOwnRank w vals).initial init) sched final)
    (r s : Fin 4) {n : Nat}
    (hcnt : (final.mem.cell (cntAddr r s)).readAs .nat = some n) (hlt : n < 2) :
    final.mem.cell (inFlagAddr r s) = .of .nat 0 ∧
    (¬ ∃ mem' pend' v, Fire (launchOwnRank w vals) final.toMachine (waitInEmit r s) mem' pend' v) ∧
    (∀ (k : Fin 3), segOf r ⟨k.val + 1, by omega⟩ = s →
      ∀ (j : Nat), final.history[j]? ≠
        some (.segment (ring r)
          {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
          (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
           else {redAddr r s Bool.false, redAddr r s Bool.true}))) ∧
    (∀ (h : Fin 3), segOf r ⟨h.val, by omega⟩ = s →
      ∀ x ∈ final.history, x.event? ≠ some (ring r, .initiate (ringTransfer r h))) ∧
    (segOf r ⟨0, by decide⟩ = s →
      final.pc (ring r) = some (.ready (.ringWaitIn ⟨0, by decide⟩)) ∨
      final.pc (ring r) = some (.waiting (waitInEmit r s) [] (fun _ => .ringPut0)))
```

### Candidate 6 (beside signed row 184 `RingHandoff.no_early_k21_before_delivery`)

Verbatim header from `RingHandoffOwnRank.lean` (lines `260–275`):

```lean
theorem no_early_k21_before_delivery_ownRank {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launchOwnRank w vals) ((launchOwnRank w vals).initial init) sched final)
    (r : Fin 4) (k : Fin 3)
    (hflag0 : final.mem.cell (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) = .of .nat 0) :
    (¬ ∃ mem' pend' v, Fire (launchOwnRank w vals) final.toMachine
      (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) mem' pend' v) ∧
    (∀ (j : Nat), final.history[j]? ≠
      some (.segment (ring r)
        {inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
         inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true,
         redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
         redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true}
        (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
               redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true})))
```

### Candidate 7 (beside signed row 185 `RingHandoff.stale_inFlag_allows_early_ring`)

Verbatim header from `RingHandoffOwnRank.lean` (lines `284–294`):

```lean
theorem stale_inFlag_allows_early_ring_ownRank (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState) (sentinel0 sentinel1 : ℝ)
    (hStaleFlag : init.cell (inFlagAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 1)
    (hSent0 : init.cell (inAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.false) = .of .bf16 (some sentinel0))
    (hSent1 : init.cell (inAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.true) = .of .bf16 (some sentinel1)) :
    ∃ sched final,
      Run (launchOwnRank w vals) ((launchOwnRank w vals).initial init) sched final ∧
      (∀ r s q, final.pc (prod r s q) = some (.ready .prodStore)) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.false) = .of .bf16 (some sentinel0) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.true) = .of .bf16 (some sentinel1) ∧
      final.mem.cell (redFlagAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 1
```

### Domain, proof transport, and scope boundary

- **Reach-invariant execution transport.** `Fire`, `FireGroup`, `step`, `Run`, `Fault`, `SoundLaunch`, and `CanCompleteFromEveryPrefix` do not inspect `Launch.reach`. `RingHandoffOwnRank.lean` proves exact equivalences (`fire_withReach` through `canCompleteFromEveryPrefix_withReach`) and transports `RingHandoff.InvAt`, `SoundLaunch`, `¬ Fault`, `ring_gemm_reduce_scatter`, `ring_can_complete_from_every_prefix`, `no_early_ring_before_counter`, `no_early_k21_before_delivery`, and `stale_inFlag_allows_early_ring` directly to `launchOwnRank`.
- **Own-rank `HB` and `DRF`.** `OwnRankHB` maintains `RingHB (launchOwnRank w vals)` witnesses along every reachable prefix using only program order, transfer delivery, GPU-scope atomic `SyncEdge`s on `cntAddr` and `inFlagAddr` (reach-independent), and single-hop `.shmem` `SyncEdge`s on `redFlagAddr` scoped to `p.space = .global r.val` (`Or.inr hp`), with **zero `CountingEdge`s** and **zero `.atomic .sys` accesses**. This suffices for full `ring_drf_ownRank` across all 36 actors and 12 NBI ring transfers (`putmem_signal_nbi_block`), plus auxiliary own-rank `HB` theorems `ring_same_rank_hb_ownRank` and `ring_hop_hb_ownRank`.
- **Scope limits retained.** Identical to signed rows `179–185`: single-node `N = 4` × `2`-column repaired ring model `launchOwnRank` (one call starting from cleared flags per Q6 (a); repeated calls outside scope in `#1274`; post-GEMM scalar producer cut; K21 as 1 CTA with `BLOCK_SIZE = 2`, `N = 2`; fused single-CTA ring model standing in for host stream order; dtype-erased S3 real arithmetic with no floating-point rounding claim; `ring_reduce_scatter_repaired.py` from `#1314` remains our own newly written single-CTA fused ring, not the upstream form, and carries only a per-CTA solo-execution correspondence check).

## Non-vacuity through the public client

[`tests/lean/dist/Tutorial08RingHandoffOwnRank.lean`](../../tests/lean/dist/Tutorial08RingHandoffOwnRank.lean) (namespace `VeriTile.Tests.T08RingHandoffOwnRank`, zero `open private`, registered in `lakefile.toml`, `library/lakefile.toml`, and `scripts/local_gate.sh`) instantiates all seven candidates plus both auxiliary own-rank `HB` theorems on the concrete 4-rank × 4-row × 2-column (`K = 2`) fixture using `VeriTile.Tests.FetchAddObservation.putCellWrites` (every input, product, partial sum, and output lies in `[1, 222]` and is BF16-representable; dtype-erased S3 real semantics, no floating-point rounding claim):

| Client theorem in `VeriTile.Tests.T08RingHandoffOwnRank` | Candidate(s) exercised | Concrete facts proved |
| --- | --- | --- |
| `concrete_ring_judgments_ownRank` | Candidates 1, 2, 3, 4 + auxiliary `ring_same_rank_hb_ownRank` & `ring_hop_hb_ownRank` | `(launchOwnRank putCellWrites concreteVals).reach = .ownRank`; `ImplementsAll`, `Completes`, and `CanCompleteFromEveryPrefix`; all 8 S3 `bf16` output cells hold `98, 126, 122, 158, 146, 190, 170, 222` equal to signed S7 `gemmReduceScatter` and the cross-rank sum; untouched neighbor keeps `42`; same-rank `HB` (`prod 3 3 false` → `ring 3` final K21) and per-hop own-rank `HB` (`ring 0 → ring 3` stage-2 delivery → `ring 3` final K21 for every `p.space = .global 3`). |
| `concrete_completed_readback_ownRank` | Candidate 3 (`ring_completes_ownRank`) | Concrete completed race-free run at `reach := .ownRank` reading back all 8 output cells (`98, 126, 122, 158, 146, 190, 170, 222`) and untouched neighbor `42`. |
| `concrete_initial_blocked_ownRank` | Candidates 5 & 6 (`no_early_ring_before_counter_ownRank`, `no_early_k21_before_delivery_ownRank`) | At the cleared initial state under `launchOwnRank`, neither `waitInEmit 0 (segOf 0 0)` nor `waitRedEmit 1 (segOf 1 1)` can fire. |
| `concrete_stage0_no_early_initiate_ownRank` | Candidate 5 (`no_early_ring_before_counter_ownRank`) | Across every reachable prefix of `launchOwnRank` where `cntAddr 0 (segOf 0 0) < 2`, `ring 0` has neither initiated `ringTransfer 0 0` nor passed stage 0's `waitIn` cursor. |
| `concrete_counter1_blocked_ownRank` | Candidate 5 (`no_early_ring_before_counter_ownRank`) | Concrete two-step run of `launchOwnRank` from `cleanInit` where `prod 0 (segOf 0 0) false` stores and executes its `acq_rel` add (`cnt = 1 < 2`): `inFlag = 0`, `waitInEmit` cannot fire, and `ring 0` remains at stage 0's wait. |
| `concrete_stale_flag_negative_ownRank` | Candidate 7 (`stale_inFlag_allows_early_ring_ownRank`) | With stale `inFlag = 1` and pre-store sentinels `99` and `101`, `ring 0` forwards `99` and `101` into rank `3`'s reduction buffer and sets `redFlag = 1` before any producer CTA steps. |

## Axiom, trust-assumption, surface, and gate checks

- **Axioms (`#axiomsClean`).** All 13 theorems in `RingHandoffOwnRank.lean` and all 6 client theorems in `Tutorial08RingHandoffOwnRank.lean` depend only on `[propext, Quot.sound, Classical.choice]`.
- **Trust assumptions (`#guard_msgs` pinned `#print_trust_assumptions`).** All 7 candidate theorems, both auxiliary own-rank `HB` theorems, and all 6 client witness theorems print `none`, pinned by `#guard_msgs` in both `RingHandoffOwnRank.lean` and `Tutorial08RingHandoffOwnRank.lean` (matching signed rows `179–185` in `documents/dist/SourceTrustPrints.tsv:17–23`).
- **`#stmtSurfaceSubset`.** All 7 candidate theorems carry active `#stmtSurfaceSubset` checks in `RingHandoffOwnRank.lean` (verified both by `lake build` and by `scripts/check_bench_dist_stmt_surface_subset.py` on a temporary copy of `FrozenStatements.tsv` with the 7 candidate rows appended: `124` statements across `48` modules, exit `0`).
- **Build & gate checks (0 errors, 0 warnings on new modules):**
  - `lake build bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank tests.lean.dist.Tutorial08RingHandoffOwnRank`: exit `0`.
  - `python3 -B scripts/check_test_sorry.py --compiled bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank tests.lean.dist.Tutorial08RingHandoffOwnRank --sources bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean tests/lean/dist/Tutorial08RingHandoffOwnRank.lean`: exit `0`.
  - `python3 -B scripts/check_sys_transfer_launches.py`: exit `0` (`84` sites, all listed; `0` new ML1 sites; `scripts/sys-transfer-launches.tsv` unchanged).
  - `python3 -B scripts/check_counting_edges.py`: exit `0` (`27` reviewed constructions match allowlist; `0` new counting edges).
  - `python3 -B scripts/check_frozen_base.py --main fork/main`: exit `0` (`0` new rows in any frozen table).
  - `python3 -B scripts/check_source_trust.py`, `python3 -B scripts/check_ledger_summary.py`, `python3 -B scripts/check_docs.py`, `bash -n scripts/local_gate.sh`, `scripts/local_gate.sh --no-lean`: all exit `0`.

## Live RED mutation record

Five live RED mutations were executed via `lake env lean` on temporary copies of `RingHandoffOwnRank.lean` (each temporary copy deleted immediately after its run; committed files untouched):

| Mutation ID | Target | Semantic mutation | Exit code | Observed Lean failure |
| --- | --- | --- | --- | --- |
| M0 (launch) | `launchOwnRank` | Change `reach := .ownRank` to `reach := .global` in `def launchOwnRank` | 1 | `launchOwnRank_reach` fails (`Not a definitional equality`: `.global` vs `.ownRank`). |
| M1 (row 180 obstruction) | `ring_implements_all_ownRank` | Restore the cross-rank `∀ (s r' : Fin 4) (q : Bool), ..., ∀ p : Addr, HB (launchOwnRank w vals) ...` 3rd conjunct | 1 | Fails elaboration (`Application type mismatch`: `.global` multi-hop `HB` does not hold at `.ownRank`). |
| M2 (candidate 1) | `ring_gemm_reduce_scatter_ownRank` | Add `+ 1` to the `gemmReduceScatter` output value | 1 | Fails (`Type mismatch` against `ring_gemm_reduce_scatter`). |
| M3 (candidate 3) | `ring_completes_ownRank` | Drop `(hClr : ClearedRingFlags init)` from the theorem signature | 1 | Fails elaboration without `hClr` (and `#axiomsClean` rejects resulting `sorryAx`). |
| M4 (candidate 7) | `stale_inFlag_allows_early_ring_ownRank` | Replace `sentinel0` with `sentinel0 + 1` in the rank-3 readback equality | 1 | Fails (`Application type mismatch`). |

## Proposed frozen closure

Read-only `elaborate` from `scripts/check_frozen_statements.py` (never `--fill`, never `--accept-definitions`) was run on all seven candidate theorems with `jobs=1`:

```python
import check_frozen_statements as f

mod = "bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank"
names = [
    "VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank",
    "VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank",
    "VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank",
    "VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank",
    "VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank",
    "VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank",
    "VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank",
]
old = dict(f.read(f.DEFINITIONS, f.DEFINITION_HEADER)[1].values())
rows, deps, _ = f.elaborate([(n, mod, "", "") for n in names], jobs=1)
assert all(old[n] == deps[n] for n in old.keys() & deps.keys())
print(len(deps), len(old.keys() & deps.keys()), len(deps.keys() - old.keys()))
for n in names:
    print(n, rows[n])
for n in sorted(deps.keys() - old.keys()):
    print(n, deps[n])
```

### Candidate statement digests

| Proposed `FrozenStatements.tsv` line (at `0aae830d3`, after D4 `325–327`, T07 `328–331`, D5 `332–342`) | Signed `.global` counterpart | Candidate theorem | Proposed SHA-256 |
| --- | --- | --- | --- |
| 343 | Row 179 | `VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank` | `d028acc60de6221857bbcb941ed5a83758c1d3690263ad1996f5bdbc284e3c47` |
| 344 | Row 180 | `VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank` | `4ff9fc85b30ceb483dc0778de8b715222c52d4d047a7c9de777b750e5301ea89` |
| 345 | Row 181 | `VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank` | `fa5e4b5cfe390ffd3684f93f943c19fdca44051b08e812c0ab01752f2cb31575` |
| 346 | Row 182 | `VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank` | `2909298ad994f1b5133a39ec143698f83dfe5f87fc76042d37ccef0baed39585` |
| 347 | Row 183 | `VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank` | `70912db5102b1745b2e1d34a93d789ca63cdcb551f49482f9213d0e84b639342` |
| 348 | Row 184 | `VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank` | `faf19e0f211a5157cf705864202040095dae7eb34b543daff886558460e673d7` |
| 349 | Row 185 | `VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank` | `5dcc8e193d2f4532f26468b95058cd4742f8f4f8bd4d1cb0af93afba1005b55c` |

### Definition closure diff

Of **1,170** reachable definitions across the seven candidates, **1,169** match `documents/dist/FrozenDefinitions.tsv` byte-for-byte (`5,449` recorded definitions at `0aae830d3`, `0` mismatches), and **1** definition is newly covered:

| New definition | Proposed SHA-256 |
| --- | --- |
| `VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank` | `a5142b6d8048a8e6be284337c4ee9af5476697a3ba406aa631f4192f2bb5d7e8` |

### Proposed signing rows (at `fork/main` `0aae830d3`)

The entries below are proposals only. Under the `#1794` signing order (D4 `#1891` at `325–327`, T07 `#1896` at `328–331`, D5 `#1903` at `332–342`), replace `<date>` with the signing date and shift line numbers / stable trust IDs if prior packages land with different row counts.

**`documents/dist/FrozenStatements.tsv`** — append 7 tab-separated rows at proposed lines **343–349** (at base `0aae830d3`, `324` lines):

```text
VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	d028acc60de6221857bbcb941ed5a83758c1d3690263ad1996f5bdbc284e3c47	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 179 (single-node N = 4 repaired ring on launchOwnRank, reach := .ownRank, one call from cleared flags, S7 gemmReduceScatter and frame, trust none)
VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	4ff9fc85b30ceb483dc0778de8b715222c52d4d047a7c9de777b750e5301ea89	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 180 (ImplementsAll on launchOwnRank, reach := .ownRank, trust none): keeps SoundLaunch, DRF, noFault, S7 ringOrder outputs, and untouched-cell frame; removes row 180's 3rd postcondition conjunct (cross-rank ∀ p : Addr, HB ... iProd iOut) because Mode.Pairs .ownRank restricts each .shmem sync edge to p.space = .global b.rankOf, so no single cell p holds across multi-hop r' ≠ s paths (same-rank and per-hop own-rank HB hold separately in ring_same_rank_hb_ownRank and ring_hop_hb_ownRank)
VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	fa5e4b5cfe390ffd3684f93f943c19fdca44051b08e812c0ab01752f2cb31575	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 181 (Completes on launchOwnRank, reach := .ownRank, trust none)
VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	2909298ad994f1b5133a39ec143698f83dfe5f87fc76042d37ccef0baed39585	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 182 (CanCompleteFromEveryPrefix on launchOwnRank, reach := .ownRank, trust none)
VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	70912db5102b1745b2e1d34a93d789ca63cdcb551f49482f9213d0e84b639342	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 183 (early-start impossibility before counter = 2 on launchOwnRank, reach := .ownRank, trust none)
VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	faf19e0f211a5157cf705864202040095dae7eb34b543daff886558460e673d7	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 184 (early-start impossibility before ring delivery on launchOwnRank, reach := .ownRank, trust none)
VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	5dcc8e193d2f4532f26468b95058cd4742f8f4f8bd4d1cb0af93afba1005b55c	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 185 (stale-flag negative witness on launchOwnRank, reach := .ownRank, trust none)
```

**`documents/dist/FrozenDefinitions.tsv`** — append 1 new tab-separated row (leave the 1,169 shared entries unchanged; base `0aae830d3` holds `5,452` lines / `5,449` recorded definitions):

```text
VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank	a5142b6d8048a8e6be284337c4ee9af5476697a3ba406aa631f4192f2bb5d7e8
```

**`documents/dist/FrozenWitnesses.tsv`** — append 7 tab-separated rows at proposed lines **340–346** (at base `0aae830d3`, `321` lines, after D4/T07/D5):

```text
VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_ring_judgments_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	On a four-rank fixture at reach := .ownRank with K = 2 where every rank and both contraction lanes contribute distinct nonzero products (A p (r,k) = 1+p+r+2*k, B p (k,c) = 1+p+k+c), from cleared flags and the K21 registers, every completed run leaves 98, 126, 122, 158, 146, 190, 170, 222 in the eight output cells (rank 0..3, column 0/1; every input, intermediate, and output is BF16-representable), equal to signed gemmReduceScatter and to the cross-rank sum, and the untouched neighbour cell keeps 42. Real-valued S3 cells; no floating-point rounding claim.
VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_ring_judgments_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	On the same four-rank K = 2 fixture at reach := .ownRank, launchOwnRank satisfies ImplementsAll: SoundLaunch, DRF, no Fault, the eight S7 ringOrder outputs (98 ... 222), and untouched neighbour 42; the client also checks same-rank HB (prod 3 3 false to ring 3 final K21) and per-hop own-rank HB (stage-2 delivery from rank 0 to rank 3 final K21 for every p.space = .global 3).
VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_completed_readback_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	On the same four-rank K = 2 fixture at reach := .ownRank, ring_completes_ownRank gives a complete race-free run (through concrete_ring_judgments_ownRank); the client takes that run and reads back all eight outputs (98 ... 222, all BF16-representable) and untouched neighbour 42.
VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_ring_judgments_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	On the same four-rank K = 2 fixture at reach := .ownRank, every reachable finite prefix of launchOwnRank continues to a completed schedule (CanCompleteFromEveryPrefix).
VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_counter1_blocked_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	On a concrete two-step run of launchOwnRank from the cleared fixture (producer prod 0 (segOf 0 0) false stores and executes its acq_rel add), the counter reads 1 < 2; the root then gives that ring 0's stage-0 ready word is 0, waitInEmit cannot fire, and ring 0 has not left stage 0.
VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_initial_blocked_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	At the cleared initial state under launchOwnRank, ring 1's wait on the stage-1 reduction flag (waitRedEmit) cannot fire.
VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_stale_flag_negative_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	With a stale ready word 1 and pre-store sentinels 99/101 under launchOwnRank, ring 0 forwards 99 and 101 into rank 3's reduction buffer and sets redFlag = 1 before any producer steps.
```

**`documents/dist/SourceTrustPrints.tsv`** — append 7 rows at proposed lines **143–149** (at base `0aae830d3`, `124` lines ending at ID `324`, after D4 `325–327`, T07 `328–331`, D5 `332–342`; proposed stable IDs **343–349**):

```text
343	VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank	none
344	VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank	none
345	VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank	none
346	VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank	none
347	VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank	none
348	VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank	none
349	VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank	none
```

**`documents/dist/SourceTrust.tsv`** — on lines `22` (K19) and `23` (K21), update `signed_ids` from `179-185` to `179-185,343-349` (shifting if prior packages land with different row counts); `in_trust_print` (`-`) remains unchanged unless `#1824` (A24) lands first.

This draft sign package records no signature and modifies no frozen table.
