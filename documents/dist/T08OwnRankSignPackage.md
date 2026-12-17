# T08 (`K19` / `K21`) `ownRank` companion · seven proposed signatures

### 要你看的地方

1. 按 `#1794` 决定（选项 (a)）及清单 45 第 12 项（D1 (a) 与 D2 (a)），本草案在已签 `.global` 行 `179–185` 旁新增 `7` 条 T08（`K19`/`K21`）`ownRank` 伴随定理，行号按协调者签字顺序分配为 **`<OWN_1>..<OWN_7>`**（`#1824` → `#1833` → `#1898` → `#1963` 与 `#2006` 按清单 45 第 12 项统一预审并签字）。
2. 基线为 `fork/main` `5b4111531`（`FrozenStatements.tsv` `342` 行/`334` 条，`FrozenDefinitions.tsv` `5,458` 行/`5,455` 条，`FrozenWitnesses.tsv` `339` 行，`SourceTrustPrints.tsv` `142` 行/`140` 条至 ID `342`）叠加 `#1824`（`1669004c4`，清单 45 第 12 项 D1 (a) 将 A24 扩围覆盖全部四个 T08 单节点修复环启动，含 `RingHandoffOwnRank.launchOwnRank`，Statement SHA-256 `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`）；全部已签行 `179–185` 与冻结表零改动。
3. **决策 D1 (a) 已落地：** 与行 `180–181`（`#1824`）及 `#1833` 一致，`ring_implements_all_ownRank`（`<OWN_2>`）与 `ring_completes_ownRank`（`<OWN_3>`）携带 `(_hA24 : Assumption.t08_ring_wait_acquire)`，在证明模块与公开客户端经 `#guard_msgs` 固定 `#print_trust_assumptions` 为 `t08_ring_wait_acquire (semantic source)`；其余 `5` 条伴随定理及对应封闭见证（含新增的无 A24 封闭见证 `concrete_ring_gemm_reduce_scatter_ownRank` 与 `concrete_ring_can_complete_ownRank`）均为 `none`。签入时 `SourceTrust.tsv:22–23` 的 K19 与 K21 行在 `signed_ids` 追加 `,<OWN_1>-<OWN_7>`，在 `in_trust_print` 并列 `180-181=registry:A24` 追加 `<OWN_2>-<OWN_3>=registry:A24`。
4. **决策 D2 (a) 已落地：** 行 `180` 伴随定理 `ring_implements_all_ownRank` **直接保留同 rank happens-before 半支作为第 3 个后置合取项**（`∀ (s : Fin 4) (q : Bool), ∃ (iProd iOut : Nat), iProd < iOut ∧ ... ∧ ∀ p : Addr, HB (launchOwnRank w vals) f.history p iProd iOut`，由 `ring_same_rank_hb_ownRank` 证出），仅省略 `.ownRank` 下未证明的跨 rank `r' ≠ s` 部分（`Mode.Pairs .ownRank` 将每条 `.shmem` 同步边限制在接收方本 rank 的单元上，故行 `180` 的多跳证明路径无法直接沿用；单跳 own-rank `HB` 另由辅助定理 `ring_hop_hb_ownRank` 证出）。
5. 其余 `5` 条伴随定理（对应行 `179, 182–185`）除将 `launch` 替换为 `launchOwnRank`（仅置 `reach := .ownRank`）外与原声明完全一致；定义闭包 `1,171` 项中 `1,169` 项与 `FrozenDefinitions.tsv` 字节一致（`0` 变更），仅新增 `1` 项本 PR 定义 `launchOwnRank`（外加 `#1824` 的 `1` 项定义 `VeriTile.Dist.Assumption.t08_ring_wait_acquire`）。
6. 全部 `7` 条候选定理与 `8` 条客户端见证定理均通过 `#axiomsClean`、`#guard_msgs` 与 `#stmtSurfaceSubset`；`0` 处 ML1 位点，`0` 处 `CountingEdge`；无剩余未决项。
7. 保留全部 T08 单次清零调用模型边界与局限（单节点 `N = 4`、`2` 列、S3 实数算术无浮点舍入声明、手工融合单 CTA 环模型；对照用的 `ring_reduce_scatter_repaired.py` 属于 our own newly written single-CTA fused ring, not the upstream form）；零 `open private` 公共客户端提供全部 `7` 条伴随定理的非空具体见证。

## For the owner

1. [Issue #1794](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1794) (`[list 39 10(i)] Visibility reach: try ownRank on the 8 global rows and the D4 A2A launch`) tests whether the T08 (`K19` / `K21`, signed rows `179–185`) single-node `N = 4` repaired ring proofs work at `reach := .ownRank` rather than `reach := .global`. Following Option (a) on `#1794` and owner list 45 item 12 (decisions **D1 (a)** and **D2 (a)**, both implemented with no open decisions remaining), this package proposes **seven additional theorems** in `bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank`, sitting **beside** the seven unchanged signed `.global` rows (`documents/dist/FrozenStatements.tsv:179–185`). All seven candidate theorems are unsigned; `#1824` → `#1833` → `#1898` → `#1963` and `#2006` are pre-reviewed and signed together per owner list 45 item 12.
2. The evidence base commit is `fork/main` [`5b4111531`](https://github.com/VeriInfra-Lab/VeriTile-2/commit/5b411153154cfc1cd0d0674fd276d26d16eb3817) plus stacked `#1824` (`1669004c4`). At `fork/main` `5b4111531`, `documents/dist/FrozenStatements.tsv` has `342` lines (`334` rows, ending at line `342` after D4/T07/D5 own-rank rows `325–342`), `documents/dist/SourceTrustPrints.tsv` has `142` lines (`140` prints ending at stable ID `342`), `documents/dist/FrozenWitnesses.tsv` has `339` lines (`334` rows), and `documents/dist/FrozenDefinitions.tsv` has `5,458` lines (`5,455` recorded definitions per `check_frozen_base.py`). The seven proposed rows/IDs are assigned in the coordinator's signing order as **`<OWN_1>..<OWN_7>`**.
3. `launchOwnRank w vals` (`{ launch w vals with reach := .ownRank }`) matches `RingHandoff.launch w vals` on every field except `reach := .ownRank`. All producer-to-consumer publication edges (`prodStore` → `prodRmw` → `prodSet` → `waitIn`) use GPU-scope atomics on the same rank `r` (reach-independent under `Mode.Pairs`), and every cross-rank ring delivery handoff (`ringTransfer (fromRank r) k` → `waitRedEmit r s` → `K21`) synchronizes on `redAddr r s q`, which lies on the acquiring agent's own rank (`p.space = .global (ring r).rankOf`). The proof uses **0 `CountingEdge`s** (`scripts/check_counting_edges.py` exit `0`) and **0 `.atomic .sys` accesses** (**0 ML1 sites**, `scripts/check_sys_transfer_launches.py` exit `0`, `scripts/sys-transfer-launches.tsv` unchanged).
4. **Owner Decision D1 (a) (implemented) — widened A24 (`Assumption.t08_ring_wait_acquire`):** stacked `#1824` (`1669004c4`, `#1800`) widens A24 (`t08_ring_wait_acquire`, candidate Statement SHA-256 `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`) to cover all **four** T08 single-node repaired ring launches: `RingHandoff.launch` (`N = 4`, `.global`), `RingHandoffOwnRank.launchOwnRank` (`N = 4`, `.ownRank`, `#1794`), `RingHandoffN.launch` (`2 ≤ N`, `#1813`), and `K21RepairedRingLaunch.repairedRingLaunch` (`#1859`, our own newly written single-CTA fused ring, not the upstream form). Consistent with rows `180–181` (`#1824`) and `#1833`, `ring_implements_all_ownRank` (`<OWN_2>`) and `ring_completes_ownRank` (`<OWN_3>`) carry `(_hA24 : Assumption.t08_ring_wait_acquire)` as an explicit premise and print only `t08_ring_wait_acquire (semantic source)` under `#print_trust_assumptions` (pinned with `#guard_msgs` in both `RingHandoffOwnRank.lean` and `Tutorial08RingHandoffOwnRank.lean`), while the other five companions (`<OWN_1>`, `<OWN_4>..<OWN_7>`) remain A24-free (`none`) with closed A24-free witnesses (`concrete_ring_gemm_reduce_scatter_ownRank`, `concrete_ring_can_complete_ownRank`, `concrete_counter1_blocked_ownRank`, `concrete_initial_blocked_ownRank`, `concrete_stale_flag_negative_ownRank`).
5. **Owner Decision D2 (a) (implemented) — row 180 companion (`ring_implements_all_ownRank`):** keeps the **same-rank happens-before half** (`∀ (s : Fin 4) (q : Bool), ∃ (iProd iOut : Nat), iProd < iOut ∧ f.history[iProd]? = some (.segment (prod s s q) ∅ {inAddr s s q}) ∧ f.history[iOut]? = some (.segment (ring s) {inAddr s s Bool.false, inAddr s s Bool.true, redAddr s s Bool.false, redAddr s s Bool.true} {outAddr s Bool.false, outAddr s Bool.true}) ∧ ∀ p : Addr, HB (launchOwnRank w vals) f.history p iProd iOut`, proved via `ring_same_rank_hb_ownRank`) directly as the 3rd postcondition conjunct of `ring_implements_all_ownRank`, alongside `Safe` (`SoundLaunch`, `DRF`, fault freedom), S7 `ringOrder` outputs on all 4 ranks and both columns, and untouched-cell frame. Only the cross-rank `r' ≠ s` part of signed row `180`'s 3rd conjunct is omitted (not proved at `.ownRank`: `Mode.Pairs .ownRank` restricts each `.shmem` edge to cells of the acquiring rank, so the row-180 proof route does not carry over; per-hop own-rank delivery-to-K21 `HB` for `p.space = .global r.val` holds separately in `ring_hop_hb_ownRank`).
6. Keep all seven existing signed `.global` rows (`179–185`) unchanged. The seven new `ownRank` rows sit **beside** them under the same repaired single-node `N = 4` model limits (one call starting from cleared flags per Q6 (a); repeated calls remain outside scope in `#1274`; fixed `4`-rank × `4`-segment × `2`-column geometry; producers start at post-GEMM scalar stores `prodStoreSeg`; K21 with its own constexpr `N = 2` (`num_programs = 1, BLOCK_SIZE = 2`); fused device-CTA ring model standing in for host stream order so a host-driven deployment requires `same_rank_current_stream_order`; dtype-erased S3 real arithmetic with no floating-point rounding claim; the separate standalone `#1314` kernel `ring_reduce_scatter_repaired.py` is our own newly written single-CTA fused ring, not the upstream form, and on `main` carries a per-CTA solo-execution correspondence check (a launch-level theorem is proposed in `#1859` / PR `#1898`).)

## Exact candidates

Module `bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank`, namespace `VeriTile.Bench.T08.RingHandoffOwnRank`. The companion launch definition and all seven candidate theorem headers below are verbatim from [`bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean`](../../bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean).

```lean
-- lines 59–60
def launchOwnRank (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Launch PC :=
  { launch w vals with reach := .ownRank }
```

### Candidate 1 (beside signed row 179 `RingHandoff.ring_gemm_reduce_scatter`)

Verbatim header from `RingHandoffOwnRank.lean` (lines `1503–1520`):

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

Verbatim header from `RingHandoffOwnRank.lean` (lines `1533–1548`):

```lean
theorem ring_implements_all_ownRank {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (_hA24 : Assumption.t08_ring_wait_acquire) :
    ImplementsAll (launchOwnRank w vals) init
      (fun f =>
        (∀ (r : Fin 4) (q : Bool),
          f.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder r).eval (fun p => vals p r q)))) ∧
        (∀ p, ¬ WrittenByRing p → f.mem.cell p = init.cell p) ∧
        (∀ (s : Fin 4) (q : Bool),
          ∃ (iProd iOut : Nat),
            iProd < iOut ∧
            f.history[iProd]? = some (.segment (prod s s q) ∅ {inAddr s s q}) ∧
            f.history[iOut]? = some (.segment (ring s)
              {inAddr s s Bool.false, inAddr s s Bool.true, redAddr s s Bool.false, redAddr s s Bool.true}
              {outAddr s Bool.false, outAddr s Bool.true}) ∧
            ∀ p : Addr, HB (launchOwnRank w vals) f.history p iProd iOut))
```

*Delta from signed row `180` (`#1824`):* replaces `launch` with `launchOwnRank` (`reach := .ownRank`), carries the same widened A24 premise `(_hA24 : Assumption.t08_ring_wait_acquire)` per D1 (a), and keeps the same-rank happens-before half (`r' = s`, proved via `ring_same_rank_hb_ownRank`) directly as its 3rd postcondition conjunct per D2 (a), omitting only the cross-rank `r' ≠ s` part (not proved at `.ownRank`: `Mode.Pairs .ownRank` restricts each `.shmem` edge to cells of the acquiring rank, so the row-180 proof route does not carry over; per-hop own-rank `HB` holds separately in `ring_hop_hb_ownRank`). Keeps `Safe` (`SoundLaunch`, `DRF`, no fault), S7 `ringOrder` outputs on all 4 ranks and both columns, and untouched-cell frame.

### Candidate 3 (beside signed row 181 `RingHandoff.ring_completes`)

Verbatim header from `RingHandoffOwnRank.lean` (lines `1566–1569`):

```lean
theorem ring_completes_ownRank {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (_hA24 : Assumption.t08_ring_wait_acquire) :
    Completes (launchOwnRank w vals) init
```

### Candidate 4 (beside signed row 182 `RingHandoff.ring_can_complete_from_every_prefix`)

Verbatim header from `RingHandoffOwnRank.lean` (lines `1557–1559`):

```lean
theorem ring_can_complete_from_every_prefix_ownRank {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    CanCompleteFromEveryPrefix (launchOwnRank w vals) init
```

### Candidate 5 (beside signed row 183 `RingHandoff.no_early_ring_before_counter`)

Verbatim header from `RingHandoffOwnRank.lean` (lines `241–258`):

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

Verbatim header from `RingHandoffOwnRank.lean` (lines `267–282`):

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

Verbatim header from `RingHandoffOwnRank.lean` (lines `291–301`):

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
- **Own-rank `HB` and `DRF`.** `OwnRankHB` maintains `RingHB (launchOwnRank w vals)` witnesses along every reachable prefix using only program order, transfer delivery, GPU-scope atomic `SyncEdge`s on `cntAddr` and `inFlagAddr` (reach-independent), and single-hop `.shmem` `SyncEdge`s on `redFlagAddr` scoped to `p.space = .global r.val` (`Or.inr hp`), with **zero `CountingEdge`s** and **zero `.atomic .sys` accesses**. This suffices for full `ring_drf_ownRank` across all 36 actors and 12 NBI ring transfers (`putmem_signal_nbi_block`), for the same-rank happens-before 3rd conjunct of `ring_implements_all_ownRank` (via `ring_same_rank_hb_ownRank`), and for auxiliary per-hop own-rank `HB` (`ring_hop_hb_ownRank`).
- **Scope limits retained.** Identical to signed rows `179–185`: single-node `N = 4` × `2`-column repaired ring model `launchOwnRank` (one call starting from cleared flags per Q6 (a); repeated calls outside scope in `#1274`; post-GEMM scalar producer cut; K21 with its own constexpr `N = 2` (`num_programs = 1, BLOCK_SIZE = 2`); fused single-CTA ring model standing in for host stream order; widened A24 `t08_ring_wait_acquire` carried on `ring_implements_all_ownRank` and `ring_completes_ownRank`; dtype-erased S3 real arithmetic with no floating-point rounding claim; `ring_reduce_scatter_repaired.py` from `#1314` remains our own newly written single-CTA fused ring, not the upstream form (a launch-level theorem is proposed in `#1859` / PR `#1898`).)

## Non-vacuity through the public client

[`tests/lean/dist/Tutorial08RingHandoffOwnRank.lean`](../../tests/lean/dist/Tutorial08RingHandoffOwnRank.lean) (namespace `VeriTile.Tests.T08RingHandoffOwnRank`, zero `open private`, registered in `lakefile.toml`, `library/lakefile.toml`, and `scripts/local_gate.sh`) instantiates all seven candidates plus auxiliary `ring_hop_hb_ownRank` on the concrete 4-rank × 4-row × 2-column (`K = 2`) fixture using `VeriTile.Tests.FetchAddObservation.putCellWrites` (every input, product, partial sum, and output lies in `[1, 222]` and is BF16-representable; dtype-erased S3 real semantics, no floating-point rounding claim):

| Client theorem in `VeriTile.Tests.T08RingHandoffOwnRank` | Candidate(s) exercised | Trust print (`#guard_msgs`) | Concrete facts proved |
| --- | --- | --- | --- |
| `concrete_ring_judgments_ownRank` | Candidate 2 (`ring_implements_all_ownRank`) + Candidate 3 (`ring_completes_ownRank`) + auxiliary `ring_hop_hb_ownRank` | `t08_ring_wait_acquire (semantic source)` | `(launchOwnRank putCellWrites concreteVals).reach = .ownRank`; `ImplementsAll`, `Completes`, and `CanCompleteFromEveryPrefix`; all 8 S3 `bf16` output cells hold `98, 126, 122, 158, 146, 190, 170, 222`; untouched neighbor keeps `42`; same-rank `HB` (`prod 3 3 false` → `ring 3` final K21) destructured directly from the 3rd conjunct of `ring_implements_all_ownRank`, plus per-hop own-rank `HB` (`ring 0 → ring 3` stage-2 delivery → `ring 3` final K21 for every `p.space = .global 3`). |
| `concrete_ring_gemm_reduce_scatter_ownRank` | Candidate 1 (`ring_gemm_reduce_scatter_ownRank`) | `none` | Closed A24-free witness (obtaining a completed run via `ring_can_complete_from_every_prefix_ownRank`): all 8 S3 `bf16` output cells hold `98, 126, 122, 158, 146, 190, 170, 222` equal to signed S7 `gemmReduceScatter` and the cross-rank sum, and untouched neighbor keeps `42`. |
| `concrete_ring_can_complete_ownRank` | Candidate 4 (`ring_can_complete_from_every_prefix_ownRank`) | `none` | Closed A24-free witness: every reachable finite prefix of `launchOwnRank` continues to a completed schedule (`CanCompleteFromEveryPrefix`). |
| `concrete_completed_readback_ownRank` | Candidate 3 (`ring_completes_ownRank`) | `t08_ring_wait_acquire (semantic source)` | Concrete completed race-free run at `reach := .ownRank` carrying shared `hA24`, reading back all 8 output cells (`98, 126, 122, 158, 146, 190, 170, 222`) and untouched neighbor `42`. |
| `concrete_initial_blocked_ownRank` | Candidates 5 & 6 (`no_early_ring_before_counter_ownRank`, `no_early_k21_before_delivery_ownRank`) | `none` | At the cleared initial state under `launchOwnRank`, neither `waitInEmit 0 (segOf 0 0)` nor `waitRedEmit 1 (segOf 1 1)` can fire. |
| `concrete_stage0_no_early_initiate_ownRank` | Candidate 5 (`no_early_ring_before_counter_ownRank`) | `none` | Across every reachable prefix of `launchOwnRank` where `cntAddr 0 (segOf 0 0) < 2`, `ring 0` has neither initiated `ringTransfer 0 0` nor passed stage 0's `waitIn` cursor. |
| `concrete_counter1_blocked_ownRank` | Candidate 5 (`no_early_ring_before_counter_ownRank`) | `none` | Concrete two-step run of `launchOwnRank` from `cleanInit` where `prod 0 (segOf 0 0) false` stores and executes its `acq_rel` add (`cnt = 1 < 2`): `inFlag = 0`, `waitInEmit` cannot fire, and `ring 0` remains at stage 0's wait. |
| `concrete_stale_flag_negative_ownRank` | Candidate 7 (`stale_inFlag_allows_early_ring_ownRank`) | `none` | With stale `inFlag = 1` and pre-store sentinels `99` and `101`, `ring 0` forwards `99` and `101` into rank `3`'s reduction buffer and sets `redFlag = 1` before any producer CTA steps. |

## Axiom, trust-assumption, surface, and gate checks

- **Axioms (`#axiomsClean`).** All 13 theorems in `RingHandoffOwnRank.lean` and all 8 client theorems in `Tutorial08RingHandoffOwnRank.lean` depend only on `[propext, Quot.sound, Classical.choice]`.
- **Trust assumptions (`#guard_msgs` pinned `#print_trust_assumptions`).** `ring_implements_all_ownRank`, `ring_completes_ownRank`, `concrete_ring_judgments_ownRank`, and `concrete_completed_readback_ownRank` print `t08_ring_wait_acquire (semantic source)`; the other 5 candidates, both auxiliary own-rank `HB` theorems, and the other 6 client theorems print `none`, all pinned by `#guard_msgs` in both `RingHandoffOwnRank.lean` and `Tutorial08RingHandoffOwnRank.lean` (matching `#1824` rows `179–185` and `#1833`).
- **`#stmtSurfaceSubset`.** All 7 candidate theorems carry active `#stmtSurfaceSubset` checks in `RingHandoffOwnRank.lean` (including `VeriTile.Dist.Assumption.t08_ring_wait_acquire` on `ring_implements_all_ownRank` and `ring_completes_ownRank`; verified both by `lake build` and by `scripts/check_bench_dist_stmt_surface_subset.py` on a temporary copy of `FrozenStatements.tsv` with the 7 candidate rows appended: `135` statements across `50` modules, exit `0`).
- **Candidate-only witness check.** Running `scripts/check_frozen_witnesses.py` on temporary candidate-only tables with the 7 rows below exited `0` (`[ok] 7 witnessed signed rows`, with `[trust-premise]` reported for `ring_implements_all_ownRank` and `ring_completes_ownRank` sharing `hA24 : Assumption.t08_ring_wait_acquire` and closed A24-free witnesses for the other 5 rows).
- **Build & gate checks (0 errors, 0 warnings on new modules):**
  - `lake build bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank tests.lean.dist.Tutorial08RingHandoffOwnRank`: exit `0`.
  - `python3 -B scripts/check_test_sorry.py --compiled bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank tests.lean.dist.Tutorial08RingHandoffOwnRank --sources bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean tests/lean/dist/Tutorial08RingHandoffOwnRank.lean`: exit `0`.
  - `python3 -B scripts/check_sys_transfer_launches.py`: exit `0` (`0` new ML1 sites; `scripts/sys-transfer-launches.tsv` unchanged).
  - `python3 -B scripts/check_counting_edges.py`: exit `0` (`0` new counting edges).
  - `python3 -B scripts/check_frozen_base.py --main fork/main`: exit `0` (`0` new rows in any frozen table).
  - `python3 -B scripts/check_source_trust.py`, `python3 -B scripts/check_a8_coverage.py`, `python3 -B scripts/check_ledger_summary.py`, `python3 -B scripts/check_docs.py`, `bash -n scripts/local_gate.sh`, `scripts/local_gate.sh --no-lean`: all exit `0`.

## Live RED mutation record

Live RED mutations were executed via `lake env lean` on temporary copies of `RingHandoffOwnRank.lean` (each temporary copy deleted immediately after its run; committed files untouched):

| Mutation ID | Target | Semantic mutation | Exit code | Observed Lean failure |
| --- | --- | --- | --- | --- |
| M_A24 (D1 (a)) | `ring_implements_all_ownRank` | Remove `(_hA24 : Assumption.t08_ring_wait_acquire)` from the theorem signature | 1 | Fails `#guard_msgs` on `#print_trust_assumptions ring_implements_all_ownRank` (`none` vs expected `t08_ring_wait_acquire (semantic source)`). |
| M_CrossRank (D2 (a)) | `ring_implements_all_ownRank` | Widen the 3rd postcondition conjunct from same-rank `(s : Fin 4)` to cross-rank `(s r' : Fin 4)` (`prod r' s q`) | 1 | Fails elaboration (`Application type mismatch` + `#axiomsClean` rejects `sorryAx`: the row-180 `.global` proof route does not carry over at `.ownRank`). |
| M0 (launch) | `launchOwnRank` | Change `reach := .ownRank` to `reach := .global` in `def launchOwnRank` | 1 | `launchOwnRank_reach` fails (`Not a definitional equality`: `.global` vs `.ownRank`). |
| M2 (candidate 1) | `ring_gemm_reduce_scatter_ownRank` | Add `+ 1` to the `gemmReduceScatter` output value | 1 | Fails (`Type mismatch` against `ring_gemm_reduce_scatter`). |
| M3 (candidate 3) | `ring_completes_ownRank` | Drop `(hClr : ClearedRingFlags init)` from the theorem signature | 1 | Fails elaboration without `hClr` (and `#axiomsClean` rejects resulting `sorryAx`). |
| M4 (candidate 7) | `stale_inFlag_allows_early_ring_ownRank` | Replace `sentinel0` with `sentinel0 + 1` in the rank-3 readback equality | 1 | Fails (`Application type mismatch`). |

## Proposed frozen closure

Read-only `elaborate` from `scripts/check_frozen_statements.py` (never `--fill`, never `--accept-definitions`) was run on all seven candidate theorems with `jobs=1` over `fork/main` `5b4111531` + `#1824` (`1669004c4`):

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

| Proposed `FrozenStatements.tsv` line (assigned in signing order) | Signed `.global` counterpart | Candidate theorem | Proposed SHA-256 |
| --- | --- | --- | --- |
| `<OWN_1>` | Row 179 | `VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank` | `d028acc60de6221857bbcb941ed5a83758c1d3690263ad1996f5bdbc284e3c47` |
| `<OWN_2>` | Row 180 | `VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank` | `b65e50c9b23fd9cf165aa697c7e10e6251e273b993d061c3d4e7b09c8cf37752` |
| `<OWN_3>` | Row 181 | `VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank` | `3bd40720141698386a57dadb06b13696f7667780c73845a877dcaf907de53f26` |
| `<OWN_4>` | Row 182 | `VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank` | `2909298ad994f1b5133a39ec143698f83dfe5f87fc76042d37ccef0baed39585` |
| `<OWN_5>` | Row 183 | `VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank` | `70912db5102b1745b2e1d34a93d789ca63cdcb551f49482f9213d0e84b639342` |
| `<OWN_6>` | Row 184 | `VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank` | `faf19e0f211a5157cf705864202040095dae7eb34b543daff886558460e673d7` |
| `<OWN_7>` | Row 185 | `VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank` | `5dcc8e193d2f4532f26468b95058cd4742f8f4f8bd4d1cb0af93afba1005b55c` |

### Definition closure diff

Of **1,171** reachable definitions across the seven candidates, **1,169** match `documents/dist/FrozenDefinitions.tsv` byte-for-byte (`5,455` recorded definitions at `5b4111531`, `0` mismatches), and **2** definitions are newly covered relative to `fork/main` (`1` from this PR + `1` A24 definition signed with `#1824`):

| New definition | Proposed SHA-256 | Source PR |
| --- | --- | --- |
| `VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank` | `a5142b6d8048a8e6be284337c4ee9af5476697a3ba406aa631f4192f2bb5d7e8` | `#2006` (this PR) |
| `VeriTile.Dist.Assumption.t08_ring_wait_acquire` | `37361280edf605ea4070418342f337d7989bbfd89a1ce7703b4e2549fe150e16` | `#1824` (A24) |

### Proposed signing rows (at `fork/main` `5b4111531` + `#1824` `1669004c4`)

The entries below are proposals only. Replace `<date>` with the signing date and `<OWN_1>..<OWN_7>` with the assigned `FrozenStatements.tsv` append lines in the coordinator's signing order (on `5b4111531`, `FrozenStatements.tsv` has `342` lines / `334` rows, ending at line `342`).

**`documents/dist/FrozenStatements.tsv`** — append 7 tab-separated rows at assigned lines **`<OWN_1>..<OWN_7>`**:

```text
VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	d028acc60de6221857bbcb941ed5a83758c1d3690263ad1996f5bdbc284e3c47	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 179 (single-node N = 4 repaired ring on launchOwnRank, reach := .ownRank, one call from cleared flags, S7 gemmReduceScatter and frame, trust none)
VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	b65e50c9b23fd9cf165aa697c7e10e6251e273b993d061c3d4e7b09c8cf37752	<date>, #1794 Option (a) + owner list 45 item 12 D1(a) & D2(a), T08 (K19/K21) ownRank companion sitting beside signed row 180 (ImplementsAll on launchOwnRank, reach := .ownRank, carrying widened A24 t08_ring_wait_acquire): keeps SoundLaunch, DRF, noFault, S7 ringOrder outputs, untouched-cell frame, and same-rank happens-before 3rd conjunct (∀ s q, ..., ∀ p, HB ... iProd iOut via ring_same_rank_hb_ownRank); omits only the cross-rank r' ≠ s part of row 180 (not proved at .ownRank: Mode.Pairs .ownRank restricts each .shmem sync edge to cells of the acquiring rank, so the row-180 proof route does not carry over; per-hop own-rank HB holds separately in ring_hop_hb_ownRank)
VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	3bd40720141698386a57dadb06b13696f7667780c73845a877dcaf907de53f26	<date>, #1794 Option (a) + owner list 45 item 12 D1(a), T08 (K19/K21) ownRank companion sitting beside signed row 181 (Completes on launchOwnRank, reach := .ownRank, carrying widened A24 t08_ring_wait_acquire)
VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	2909298ad994f1b5133a39ec143698f83dfe5f87fc76042d37ccef0baed39585	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 182 (CanCompleteFromEveryPrefix on launchOwnRank, reach := .ownRank, trust none)
VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	70912db5102b1745b2e1d34a93d789ca63cdcb551f49482f9213d0e84b639342	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 183 (early-start impossibility before counter = 2 on launchOwnRank, reach := .ownRank, trust none)
VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	faf19e0f211a5157cf705864202040095dae7eb34b543daff886558460e673d7	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 184 (early-start impossibility before ring delivery on launchOwnRank, reach := .ownRank, trust none)
VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank	bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank	5dcc8e193d2f4532f26468b95058cd4742f8f4f8bd4d1cb0af93afba1005b55c	<date>, #1794 Option (a), T08 (K19/K21) ownRank companion sitting beside signed row 185 (stale-flag negative witness on launchOwnRank, reach := .ownRank, trust none)
```

**`documents/dist/FrozenDefinitions.tsv`** — append 1 new tab-separated row (`VeriTile.Dist.Assumption.t08_ring_wait_acquire` is signed in `#1824`; leave all 1,169 shared entries unchanged; base `5b4111531` holds `5,458` lines / `5,455` recorded definitions):

```text
VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank	a5142b6d8048a8e6be284337c4ee9af5476697a3ba406aa631f4192f2bb5d7e8
```

**`documents/dist/FrozenWitnesses.tsv`** — append 7 tab-separated rows (closed A24-free witnesses for the 5 A24-free rows; shared `hA24 : Assumption.t08_ring_wait_acquire` premise for `<OWN_2>` and `<OWN_3>`; base `5b4111531` holds `339` lines / `334` rows):

```text
VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_ring_gemm_reduce_scatter_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	Closed A24-free witness (obtaining its completed run via ring_can_complete_from_every_prefix_ownRank): on a four-rank fixture at reach := .ownRank with K = 2 where every rank and both contraction lanes contribute distinct nonzero products (A p (r,k) = 1+p+r+2*k, B p (k,c) = 1+p+k+c), from cleared flags and the K21 registers, every completed run leaves 98, 126, 122, 158, 146, 190, 170, 222 in the eight output cells (rank 0..3, column 0/1; every input, intermediate, and output is BF16-representable), equal to signed gemmReduceScatter and to the cross-rank sum, and the untouched neighbour cell keeps 42. Real-valued S3 cells; no floating-point rounding claim.
VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_ring_judgments_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	Carries shared A24 premise hA24 (Assumption.t08_ring_wait_acquire): on the same four-rank K = 2 fixture at reach := .ownRank, launchOwnRank satisfies ImplementsAll: SoundLaunch, DRF, no Fault, the eight S7 ringOrder outputs (98 ... 222), untouched neighbour 42, and same-rank HB (prod 3 3 false to ring 3 final K21) destructured directly from the 3rd conjunct of ring_implements_all_ownRank (plus per-hop own-rank HB from stage-2 delivery rank 0 to rank 3 final K21 for every p.space = .global 3).
VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_completed_readback_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	Carries shared A24 premise hA24 (Assumption.t08_ring_wait_acquire): on the same four-rank K = 2 fixture at reach := .ownRank, ring_completes_ownRank gives a complete race-free run (through concrete_ring_judgments_ownRank hA24); the client takes that run and reads back all eight outputs (98 ... 222, all BF16-representable) and untouched neighbour 42.
VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_ring_can_complete_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	Closed A24-free witness: on the same four-rank K = 2 fixture at reach := .ownRank, every reachable finite prefix of launchOwnRank continues to a completed schedule (CanCompleteFromEveryPrefix).
VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_counter1_blocked_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	Closed A24-free witness: on a concrete two-step run of launchOwnRank from the cleared fixture (producer prod 0 (segOf 0 0) false stores and executes its acq_rel add), the counter reads 1 < 2; the root then gives that ring 0's stage-0 ready word is 0, waitInEmit cannot fire, and ring 0 has not left stage 0.
VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_initial_blocked_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	Closed A24-free witness: at the cleared initial state under launchOwnRank, ring 1's wait on the stage-1 reduction flag (waitRedEmit) cannot fire.
VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank	VeriTile.Tests.T08RingHandoffOwnRank.concrete_stale_flag_negative_ownRank	tests.lean.dist.Tutorial08RingHandoffOwnRank	Closed A24-free witness: with a stale ready word 1 and pre-store sentinels 99/101 under launchOwnRank, ring 0 forwards 99 and 101 into rank 3's reduction buffer and sets redFlag = 1 before any producer steps.
```

**`documents/dist/SourceTrustPrints.tsv`** — append 7 rows with stable IDs `<OWN_1>..<OWN_7>` matching the assigned `FrozenStatements.tsv` append lines (aligned with `#1824` rows `180–181` and `#1833` `<ID_2>`/`<ID_3>`; base `5b4111531` holds `142` lines / `140` prints ending at ID `342`):

```text
<OWN_1>	VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank	none
<OWN_2>	VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank	t08_ring_wait_acquire
<OWN_3>	VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank	t08_ring_wait_acquire
<OWN_4>	VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank	none
<OWN_5>	VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank	none
<OWN_6>	VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank	none
<OWN_7>	VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank	none
```

**`documents/dist/SourceTrust.tsv`** — on lines `22` (K19) and `23` (K21), append `,<OWN_1>-<OWN_7>` to `signed_ids` (beside `179-185` and the other T08 sign-package rows in coordinator signing order), and add `<OWN_2>-<OWN_3>=registry:A24` to `in_trust_print` beside `180-181=registry:A24` (aligned with `#1824` and `#1833`).

This sign package records no signature and modifies no frozen table.
