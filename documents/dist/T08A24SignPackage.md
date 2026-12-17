# T08 repaired ring · A24 and two re-signed rows

## For the owner <!-- 要你看的地方 -->

1. [List 39, item 20](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1800) selected T08 option (b), owner list 42 item 8 (a) widened A24 **`t08_ring_wait_acquire`** to both model launches, owner list 43 item 10 option (a) added `repairedRingLaunch`, and **owner list 45 item 12 D1 (a)** widened A24 once more to cover all **four** T08 single-node repaired ring launches: the fixed `N = 4` `.global` model launch (`VeriTile.Bench.T08.RingHandoff.launch`, rows 180 and 181 here), the fixed `N = 4` `.ownRank` model launch (`VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank`, `reach := .ownRank`, `ring_implements_all_ownRank` and `ring_completes_ownRank` in [#1794](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1794) / PR `#2006`), the symbolic `2 ≤ N` model launch (`VeriTile.Bench.T08.RingHandoffN.launch`, `ringN_implements_all` and `ringN_completes` in [#1813](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1813)), and the fixed `N = 4` compiled-body launch (`VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRingLaunch`, `repairedRing_launch_correct` in [#1859](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1859), our own newly written single-CTA fused ring, not the upstream form; `#1824` → `#1833` → `#1898` → `#1963` and `#2006` are pre-reviewed and signed together per owner list 45 item 12). Checked against merged `fork/main` base commit `cc2fde5f5` (`cc2fde5f5a5f5a44a68196c1c53cff72f33078c9`; baseline tables: 342 statement lines / 334 rows, 5,458 definition lines / 5,455 defs, 140 signed distributed rows in `SourceTrustPrints.tsv`), the decisions requested here are whether to sign:
   - the widened A24 `Statement` text below (UTF-8, no trailing LF, SHA-256 `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`),
   - the two re-signed `N = 4` statement rows 180 (`1d5cecbca73f09ab740f4752e2cdd8c24c80f0ef11b5ca112f7564e39d123691`) and 181 (`3c09a0e6e6876b040a03fa0c27ed6b65704e2b6345ef4dcd8c1cfdaa5a920754`),
   - the one new definition row `VeriTile.Dist.Assumption.t08_ring_wait_acquire` (`37361280edf605ea4070418342f337d7989bbfd89a1ce7703b4e2549fe150e16`, the shared hash of opaque `Prop` assumptions), and
   - the two `FrozenWitnesses.tsv` updates that point unchanged rows 179 (`ring_gemm_reduce_scatter`) and 182 (`ring_can_complete_from_every_prefix`) to closed A24-free witnesses (`concrete_ring_gemm_reduce_scatter` and `concrete_ring_can_complete`) while rows 180 and 181 keep their existing witnesses (`concrete_ring_judgments` and `concrete_completed_readback`) carrying the shared A24 premise.
2. **Repaired ring source and correspondence:** the repaired ring (`ring_reduce_scatter_fused_kernel` in [`ring_reduce_scatter_repaired.py`](../../bench/dist/tutorials/T08/ring_reduce_scatter_repaired.py), `#1314`) is our own newly written single-CTA fused ring, not the upstream form. Its `signal_wait_until(…, NVSHMEM_CMP_EQ, 1)` (`ring_reduce_scatter_repaired.py:77`) is the wait that [`RingHandoffLaunch.lean`](../../bench/dist/tutorials/T08/Proofs/RingHandoffLaunch.lean) (`N = 4`, `.global`), `bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean` (`N = 4`, `.ownRank`, `#1794`), and `bench/dist/tutorials/T08/Proofs/RingHandoffNLaunch.lean` (`2 ≤ N`, `#1813`) model as `waitRedEmit` (with only the 9-line K21 `add_continuous_kernel` at `RS:182–191` machine-checked from pinned upstream `reduce_scatter.py`), and that `VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRingLaunch` (`bench/dist/tutorials/T08/Proofs/K21RepairedRingLaunch.lean`, `#1859`) executes directly in `compiledRingBody` via `agentProgramLocal (ringArgs r)` as a `.shmem .acquire` wait on `redFlagAddr r s` (pairing with the peer's `flatRingTransfer` `.set 1`, `.shmem .release` completion in `K21RepairedRing.lean`, guarding the inlined K21 loop loads of `flatRedAddr r s q` and the source reads of the following `putmem_signal_nbi_block`; CTA-local barriers of `compiledRingBody` are covered by A13). The per-CTA correspondence (`K21RepairedRing.compiled_run_corresponds_to_ringProg`) relates `compiledRingBody` to the fixed `N = 4` model `RingHandoffLaunch` (shared by `RingHandoff.launch` and `RingHandoffOwnRank.launchOwnRank`) only (no theorem relates it to `RingHandoffNLaunch`), while `repairedRingLaunch` runs `compiledRingBody` directly as its ring agents. A24 is an explicit premise about the `.shmem .acquire` signal wait across those four launches (seven A24-carrying theorems total), holding by decision D9 (`PrimitiveSources.md` §6) and kept in the exact A22/A23 format; no proof step uses its content.
3. **Unchanged rows and definitions:** rows 179 (`ring_gemm_reduce_scatter`) and 182–185 (`ring_can_complete_from_every_prefix`, `no_early_ring_before_counter`, `no_early_k21_before_delivery`, `stale_inFlag_allows_early_ring`) are byte-for-byte unchanged and match their recorded `FrozenStatements.tsv` fingerprints identically. All 1,169 existing reachable definitions in `FrozenDefinitions.tsv` match identically (0 changed); only `VeriTile.Dist.Assumption.t08_ring_wait_acquire` is newly reachable. No frozen table (`FrozenStatements.tsv`, `FrozenDefinitions.tsv`, `FrozenWitnesses.tsv`) has been modified on this branch; all hashes and witness checks were recomputed on temporary copies.
4. **Ledger wording:** [`TargetLedger.md`](../TargetLedger.md) K21 (and the T08 launch-geometries table) replaces `"no trust assumptions in the model"` with the A24 wording recording that rows 180 and 181 carry A24 (`t08_ring_wait_acquire`) while rows 179 and 182–185 remain at `#print_trust_assumptions`: `none`, and records that under owner list 45 item 12 D1 (a), A24 covers all four T08 single-node repaired ring launches including `RingHandoffOwnRank.launchOwnRank` (`#1794`, `reach := .ownRank`) and `K21RepairedRingLaunch.repairedRingLaunch` (`#1859`, our own newly written single-CTA fused ring, not the upstream form).

### 要你看的地方

1. **A24 扩围（清单 45 第 12 项 D1 (a)）：** `t08_ring_wait_acquire` 覆盖全部四个 T08 单节点修复环启动（且仅覆盖这四个启动）——固定 `N = 4` `.global` 模型启动 `RingHandoff.launch`（第 180–181 行）、固定 `N = 4` `.ownRank` 模型启动 `RingHandoffOwnRank.launchOwnRank`（`#1794` / PR `#2006`）、符号 `2 ≤ N` 模型启动 `RingHandoffN.launch`（`#1813`），以及直接运行 `compiledRingBody` 的固定 `N = 4` 启动 `K21RepairedRingLaunch.repairedRingLaunch`（`#1859`，our own newly written single-CTA fused ring, not the upstream form）。携带 A24 前提的定理总数由 5 条变为 7 条（新增 `ring_implements_all_ownRank`、`ring_completes_ownRank`）。
2. **需签字的四项内容（基线 `fork/main` `cc2fde5f5`，342 行 / 334 条声明、5,458 行 / 5,455 条定义、140 条已签分布式记录）：**
   - 扩围后的 A24 `Statement` 文本（SHA-256 `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`）；
   - 第 180 行（`1d5cecbca73f09ab740f4752e2cdd8c24c80f0ef11b5ca112f7564e39d123691`）和第 181 行（`3c09a0e6e6876b040a03fa0c27ed6b65704e2b6345ef4dcd8c1cfdaa5a920754`）的声明哈希（与前版完全一致）；
   - 1 条新定义 `VeriTile.Dist.Assumption.t08_ring_wait_acquire`（`37361280edf605ea4070418342f337d7989bbfd89a1ce7703b4e2549fe150e16`）；
   - `FrozenWitnesses.tsv` 中第 179、182 行改指向无 A24 封闭见证，其余 5 行及 1,169 条既有定义零变更。
3. **合并顺序与账本同步：** `#1824` → `#1833` → `#1898` → `#1963` 与 `#2006` 按清单 45 第 12 项统一预审并签字。`TargetLedger.md` 保留 `main` 在 K20 的 DL-49 声明，并在 K21 与几何表中更新 A24 覆盖全部四个启动（含 `#1794` 与 `#1859`）。

## Candidate A24 text and Statement SHA-256

Drafted in [`PrimitiveSources.md`](PrimitiveSources.md) §7 (`### A24 \`t08_ring_wait_acquire\``) and registered in [`VeriTile/Dist/Assumptions.lean`](../../VeriTile/Dist/Assumptions.lean) as `opaque Assumption.t08_ring_wait_acquire : Prop` with `affectedKernels := ["K21"]`.

- **Candidate Statement SHA-256 (UTF-8, no trailing LF):** `356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249`
- **Affected kernels:** K21 repaired ring — the fixed `N = 4` `.global` model launch (`VeriTile.Bench.T08.RingHandoff.launch`, `bench/dist/tutorials/T08/Proofs/RingHandoffLaunch.lean`, `waitRedEmit` at stages `1–3` before `ringK21Seg`), the fixed `N = 4` `.ownRank` model launch (`VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank`, `bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean`, `reach := .ownRank`, `waitRedEmit` at stages `1–3` before `ringK21Seg`, `#1794`), the symbolic `2 ≤ N` model launch (`VeriTile.Bench.T08.RingHandoffN.launch`, `bench/dist/tutorials/T08/Proofs/RingHandoffNLaunch.lean`, `waitRedEmit` at stages `1..(N - 1)` before `ringK21Seg`, `#1813`), and the fixed `N = 4` compiled-body launch (`VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRingLaunch`, `bench/dist/tutorials/T08/Proofs/K21RepairedRingLaunch.lean`, `#1859`, our own newly written single-CTA fused ring, not the upstream form; compiled `signal_wait_until(…, NVSHMEM_CMP_EQ, 1)` at `ring_reduce_scatter_repaired.py:77` on `redFlagAddr r s` before the inlined K21 loop loads of `flatRedAddr r s q` and the following `putmem_signal_nbi_block`), and only those four launches.
- **Source or rationale (summary):** The repaired ring (`ring_reduce_scatter_fused_kernel` in `ring_reduce_scatter_repaired.py`, `#1314`) is our own newly written single-CTA fused ring, not the upstream form. Its `signal_wait_until(…, NVSHMEM_CMP_EQ, 1)` (`ring_reduce_scatter_repaired.py:77`) is the wait that `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank` (`#1794`), and `RingHandoffN.launch` (`#1813`) model as `waitRedEmit`, and that `K21RepairedRingLaunch.repairedRingLaunch` (`#1859`) executes directly in `compiledRingBody` via `agentProgramLocal (ringArgs r)`. Its per-CTA correspondence (`K21RepairedRing.compiled_run_corresponds_to_ringProg`) relates `compiledRingBody` to the fixed `N = 4` model `RingHandoffLaunch` (shared by `RingHandoff.launch` and `RingHandoffOwnRank.launchOwnRank`) only (no theorem relates it to `RingHandoffNLaunch`), while `repairedRingLaunch` runs `compiledRingBody` directly as its ring agents. For the NVSHMEM device signal-wait primitive (`nvshmem_signal_wait_until`), NVSHMEM 3.6.5 documentation (E-NV11, E-NV32, E-NV21) does not name payload visibility; it holds by decision D9 (§6) and is kept as an explicit premise of seven theorems across those four launches: T08 rows 180 and 181, their fixed `N = 4` `.ownRank` companions `ring_implements_all_ownRank` and `ring_completes_ownRank` (`#1794`), their symbolic-`N` counterparts `ringN_implements_all` and `ringN_completes` (`#1813`), and `repairedRing_launch_correct` (`#1859`). Neither the NVSHMEM 3.6.5 nor the 3.7.2 device wrapper calls a visibility helper after polling through a `volatile` pointer; 3.8.0 lists "Fixed memory visibility after device-side signal waits" (E-NV25, `#1694`, `#1758`, §10 item 3).

### Verbatim A24 Statement cell

```text
This covers all four T08 single-node repaired ring launches: the fixed N = 4 `.global` model launch `VeriTile.Bench.T08.RingHandoff.launch` (`bench/dist/tutorials/T08/Proofs/RingHandoffLaunch.lean`), the fixed N = 4 `.ownRank` model launch `VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank` (`bench/dist/tutorials/T08/Proofs/RingHandoffOwnRank.lean`, #1794, `reach := .ownRank`), the symbolic rank-count (`2 ≤ N`) model launch `VeriTile.Bench.T08.RingHandoffN.launch` (`bench/dist/tutorials/T08/Proofs/RingHandoffNLaunch.lean`, #1813; `RingHandoffN.launch` does not bound N by the GPU count of one node, and GPU runs use fixed sizes), and the fixed N = 4 compiled-body launch `VeriTile.Bench.T08.K21RepairedRingLaunch.repairedRingLaunch` (`bench/dist/tutorials/T08/Proofs/K21RepairedRingLaunch.lean`, #1859, whose ring agents run `compiledRingBody` via `agentProgramLocal (ringArgs r)` for our own newly written single-CTA fused ring, not the upstream form), and only those four launches (K21 repaired ring, one call from cleared flags under owner decision Q6 (a)). The repaired ring (`ring_reduce_scatter_fused_kernel` in `ring_reduce_scatter_repaired.py`, #1314) is our own newly written single-CTA fused ring, not the upstream form. Its `signal_wait_until(…, NVSHMEM_CMP_EQ, 1)` (`ring_reduce_scatter_repaired.py:77`) is the wait that `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank`, and `RingHandoffN.launch` model as `waitRedEmit`, and that `repairedRingLaunch` executes directly in `compiledRingBody` as a `.shmem .acquire` wait on `redFlagAddr r s`. The per-CTA correspondence (`K21RepairedRing.compiled_run_corresponds_to_ringProg`) relates `compiledRingBody` to the fixed N = 4 model `RingHandoffLaunch` (shared by `RingHandoff.launch` and `RingHandoffOwnRank.launchOwnRank`) only, and no theorem relates it to the symbolic-N launch `RingHandoffNLaunch`; `repairedRingLaunch` (#1859) runs `compiledRingBody` directly as its ring agents. The pinned upstream source body machine-checked inside the three model launches is the 9-line K21 `add_continuous_kernel` (`bench/dist/tutorials/T08/K21.lean`, `RS:182–191` at Triton-distributed `7908e4ea9010bb2238f9f05b28c904fd4b71c60a`), while `repairedRingLaunch` runs the inlined K21 add loop inside `compiledRingBody`. Fix `N = 4` (in `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank`, and `repairedRingLaunch`) or any `N ≥ 2` (in `RingHandoffN.launch`), one rank `r : Fin N`, one stage `k + 1 ∈ {1, …, N - 1}` (`k : Fin (N - 1)`), its segment `s = segOf r (k + 1)`, and the predecessor rank `p = fromRank r = (r + 1) % N`. In stage `k`, `ring p` initiates its peer transfer modelling `putmem_signal_nbi_block` under owner decision `cn (a)` — `ringTransfer p k` (`putEmit p k`) in `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank`, and `RingHandoffN.launch`, or `flatRingTransfer p k` (`K21RepairedRing.lean`) in `repairedRingLaunch` — whose delivery writes `r`'s two symmetric reduction cells (`redAddr r s false` and `redAddr r s true` in the three model launches; `flatRedAddr r s false` and `flatRedAddr r s true`, i.e., `flatRedAddr r s q`, in `repairedRingLaunch`) and completes by setting `redFlagAddr r s` to 1 with mode `.shmem .release`. In stage `k + 1`, `ring r` executes its `.shmem .acquire` signal wait on `redFlagAddr r s` for value 1 — `waitRedEmit r s` (`.wait (.word (redFlagAddr r s)) .eq 1 (.shmem .acquire)`) in `RingHandoff.launch`, `RingHandoffOwnRank.launchOwnRank`, and `RingHandoffN.launch`, or the compiled `signal_wait_until(…, NVSHMEM_CMP_EQ, 1)` (`ring_reduce_scatter_repaired.py:77`) in `repairedRingLaunch` — followed in program order by the reduction loads of those two cells (`ringK21Seg r k` reading `redAddr r s false` and `redAddr r s true` through K21 `add_continuous_kernel` in the three model launches, or the inlined K21 loop loads of `flatRedAddr r s q` in `repairedRingLaunch`) and, for `k < N - 2`, by the source reads of the following `putmem_signal_nbi_block` (`putEmit r (k + 1)` / `ringTransfer r (k + 1)` reading `redAddr r s false` and `redAddr r s true` in the three model launches, or `flatRingTransfer r (k + 1)` reading `flatRedAddr r s q` in `repairedRingLaunch`). The row asserts: if that `.shmem .acquire` wait on `redFlagAddr r s` returns after reading the value 1 that the predecessor's transfer completion (`ringTransfer p k` or `flatRingTransfer p k`) set on `redFlagAddr r s`, then both payload stores of that transfer into `r`'s two reduction cells (`redAddr r s false`/`true` or `flatRedAddr r s false`/`true`) that were delivered to `r` before that signal update are visible to the subsequent reduction loads and source reads of the following `putmem_signal_nbi_block` (and any following reads of those cells by `ring r`), so each read returns the value delivered by that transfer. That is, the return of the `.shmem .acquire` signal wait acts as an acquire of the peer writes delivered before the signal update it observed. Nothing is assumed about the writer side (delivery of payload before the completion signal of `putmem_signal_nbi_block`, which section 5.3 records as documented by E-NV9 with E-NV16), about the local producer-to-ring handoff on `inFlagAddr r s` (CUDA GPU-scope `release`/`acquire`, D5), about same-rank stream order in a real host-driven implementation (not modelled by the fused `ring r` CTA), about repeated calls (A17/A18, #1274), about the unmodified T08 host ring driver (`RS:261–280`, which uses `cuStreamWaitValue64` with no peer payload acquire), nor about any other kernel or launch.
```

To verify the Statement SHA-256 directly against `documents/dist/PrimitiveSources.md`:

```python
import hashlib
from pathlib import Path

doc = Path("documents/dist/PrimitiveSources.md").read_text(encoding="utf-8")
sec = doc.split("\n### A24 `t08_ring_wait_acquire`\n", 1)[1].split("\n## ", 1)[0]
cells = [l[len("| Statement | "):-2] for l in sec.splitlines()
         if l.startswith("| Statement | ") and l.endswith(" |")]
assert len(cells) == 1
print(hashlib.sha256(cells[0].encode("utf-8")).hexdigest())
# 356a3d1878436de0295e602c558980ec6d029b0813534ad5bea20b02ab9a1249
```

## Exact statement diff (rows 180 and 181)

Module `bench.dist.tutorials.T08.Proofs.RingHandoff`, namespace `VeriTile.Bench.T08.RingHandoff` ([`RingHandoff.lean`](../../bench/dist/tutorials/T08/Proofs/RingHandoff.lean)). Only `(_hA24 : Assumption.t08_ring_wait_acquire)` is added to rows 180 and 181; both proof bodies and all five other signed declarations (rows 179 and 182–185) are unchanged.

```diff
--- a/bench/dist/tutorials/T08/Proofs/RingHandoff.lean
+++ b/bench/dist/tutorials/T08/Proofs/RingHandoff.lean
@@ -1730,7 +1730,8 @@
 theorem ring_implements_all {w vals init}
-    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
+    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
+    (_hA24 : Assumption.t08_ring_wait_acquire) :
     ImplementsAll (launch w vals) init
       (fun f =>
         (∀ (r : Fin 4) (q : Bool),
@@ -1750,7 +1751,8 @@
 theorem ring_completes {w vals init}
-    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
+    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
+    (_hA24 : Assumption.t08_ring_wait_acquire) :
     Completes (launch w vals) init := by
```

## Axiom and trust-assumption audit

Every declaration below passes `#axiomsClean` (axioms ⊆ `[propext, Classical.choice, Quot.sound]`, or no axioms for `usingA24`). In [`tests/lean/dist/Tutorial08RingHandoff.lean`](../../tests/lean/dist/Tutorial08RingHandoff.lean) and [`tests/lean/dist/TrustAssumptions.lean`](../../tests/lean/dist/TrustAssumptions.lean), `#guard_msgs` pins the `#print_trust_assumptions` output of all 7 T08 sign rows, the 4 client witnesses, and `usingA24`.

Live negative control (RED mutation): temporarily removing `(_hA24 : Assumption.t08_ring_wait_acquire)` from `ring_implements_all` fails `lake build tests.lean.dist.Tutorial08RingHandoff` at both the call site (`concrete_ring_judgments`) and the `#guard_msgs` pin on `#print_trust_assumptions VeriTile.Bench.T08.RingHandoff.ring_implements_all` (exit code 1).

Verbatim output from a `lake env lean` probe importing `bench.dist.tutorials.T08.Proofs.RingHandoff`, `tests.lean.dist.Tutorial08RingHandoff`, and `tests.lean.dist.TrustAssumptions`:

```text
'VeriTile.Bench.T08.RingHandoff.ring_gemm_reduce_scatter' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by VeriTile.Bench.T08.RingHandoff.ring_gemm_reduce_scatter:
  none
'VeriTile.Bench.T08.RingHandoff.ring_implements_all' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by VeriTile.Bench.T08.RingHandoff.ring_implements_all:
  t08_ring_wait_acquire (semantic source)
'VeriTile.Bench.T08.RingHandoff.ring_completes' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by VeriTile.Bench.T08.RingHandoff.ring_completes:
  t08_ring_wait_acquire (semantic source)
'VeriTile.Bench.T08.RingHandoff.ring_can_complete_from_every_prefix' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
Trust assumptions used by VeriTile.Bench.T08.RingHandoff.ring_can_complete_from_every_prefix:
  none
'VeriTile.Bench.T08.RingHandoff.no_early_ring_before_counter' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by VeriTile.Bench.T08.RingHandoff.no_early_ring_before_counter:
  none
'VeriTile.Bench.T08.RingHandoff.no_early_k21_before_delivery' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by VeriTile.Bench.T08.RingHandoff.no_early_k21_before_delivery:
  none
'VeriTile.Bench.T08.RingHandoff.stale_inFlag_allows_early_ring' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
Trust assumptions used by VeriTile.Bench.T08.RingHandoff.stale_inFlag_allows_early_ring:
  none
'VeriTile.Tests.T08RingHandoff.concrete_ring_judgments' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by VeriTile.Tests.T08RingHandoff.concrete_ring_judgments:
  t08_ring_wait_acquire (semantic source)
'VeriTile.Tests.T08RingHandoff.concrete_completed_readback' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by VeriTile.Tests.T08RingHandoff.concrete_completed_readback:
  t08_ring_wait_acquire (semantic source)
'VeriTile.Tests.T08RingHandoff.concrete_ring_gemm_reduce_scatter' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
Trust assumptions used by VeriTile.Tests.T08RingHandoff.concrete_ring_gemm_reduce_scatter:
  none
'VeriTile.Tests.T08RingHandoff.concrete_ring_can_complete' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by VeriTile.Tests.T08RingHandoff.concrete_ring_can_complete:
  none
'VeriTile.Tests.TrustAssumptions.usingA24' does not depend on any axioms
Trust assumptions used by VeriTile.Tests.TrustAssumptions.usingA24:
  t08_ring_wait_acquire (semantic source)
```

## Proposed frozen table updates (recomputed on table copies against `fork/main` `cc2fde5f5`)

All hashes below were computed using the read-only `elaborate` helper of `scripts/check_frozen_statements.py` against the built branch merged with `fork/main` commit `cc2fde5f5` (`cc2fde5f5a5f5a44a68196c1c53cff72f33078c9`; 342 statement lines / 334 rows, 5,458 definition lines / 5,455 defs, 140 signed distributed rows in `SourceTrustPrints.tsv`), without modifying any tracked frozen table.

### `documents/dist/FrozenStatements.tsv` (rows 179–185)

| Row | Declaration | Old SHA-256 (`fork/main` `cc2fde5f5`) | Candidate SHA-256 | Disposition |
| --- | --- | --- | --- | --- |
| 179 | `VeriTile.Bench.T08.RingHandoff.ring_gemm_reduce_scatter` | `93096081fd179593605b115c25aa4890ecadd5005409a88e11ef1b35e020d71a` | `93096081fd179593605b115c25aa4890ecadd5005409a88e11ef1b35e020d71a` | Unchanged |
| 180 | `VeriTile.Bench.T08.RingHandoff.ring_implements_all` | `419a78f455352fb8dd634c3c447f206213276d227d3029d64a6b4420a88b8ceb` | `1d5cecbca73f09ab740f4752e2cdd8c24c80f0ef11b5ca112f7564e39d123691` | **Re-sign (adds A24)** |
| 181 | `VeriTile.Bench.T08.RingHandoff.ring_completes` | `e2bd7e63e3f6d06ccbd9fa155bf2a9990db2a37851504fb2dfec8cf34559be18` | `3c09a0e6e6876b040a03fa0c27ed6b65704e2b6345ef4dcd8c1cfdaa5a920754` | **Re-sign (adds A24)** |
| 182 | `VeriTile.Bench.T08.RingHandoff.ring_can_complete_from_every_prefix` | `db2b4fc271a2bdb5a03f3d4cb583f85d7e14c451aa91e3291d67d3a60407e7b0` | `db2b4fc271a2bdb5a03f3d4cb583f85d7e14c451aa91e3291d67d3a60407e7b0` | Unchanged |
| 183 | `VeriTile.Bench.T08.RingHandoff.no_early_ring_before_counter` | `f911f4784ea4502d908325e7d3a560c7c9643616cd4dbfcf18ae4492f87b0dfc` | `f911f4784ea4502d908325e7d3a560c7c9643616cd4dbfcf18ae4492f87b0dfc` | Unchanged |
| 184 | `VeriTile.Bench.T08.RingHandoff.no_early_k21_before_delivery` | `362892066fc2b967fcfd0006cab513076e958dbe95250aa81ae33720436c0768` | `362892066fc2b967fcfd0006cab513076e958dbe95250aa81ae33720436c0768` | Unchanged |
| 185 | `VeriTile.Bench.T08.RingHandoff.stale_inFlag_allows_early_ring` | `371a00cd86f9d6ff0b204873038d0cfa781f532833d62f819ac937fc5e103813` | `371a00cd86f9d6ff0b204873038d0cfa781f532833d62f819ac937fc5e103813` | Unchanged |

### `documents/dist/FrozenDefinitions.tsv`

Of 1,170 reachable definitions across rows 179–185, **1,169** exist in `FrozenDefinitions.tsv` with identical SHA-256 digests (0 changed) and **1** definition is newly reachable:

| Definition | Proposed SHA-256 | Notes |
| --- | --- | --- |
| `VeriTile.Dist.Assumption.t08_ring_wait_acquire` | `37361280edf605ea4070418342f337d7989bbfd89a1ce7703b4e2549fe150e16` | Shared hash of `opaque … : Prop` assumptions (same as A3, A8, A12, A15, A16, A20, A21, A22) |

Reproduction from repository root with `PYTHONPATH=scripts python3 -B`:

```python
import check_frozen_statements as f

mod = "bench.dist.tutorials.T08.Proofs.RingHandoff"
names = [
    "VeriTile.Bench.T08.RingHandoff.ring_gemm_reduce_scatter",
    "VeriTile.Bench.T08.RingHandoff.ring_implements_all",
    "VeriTile.Bench.T08.RingHandoff.ring_completes",
    "VeriTile.Bench.T08.RingHandoff.ring_can_complete_from_every_prefix",
    "VeriTile.Bench.T08.RingHandoff.no_early_ring_before_counter",
    "VeriTile.Bench.T08.RingHandoff.no_early_k21_before_delivery",
    "VeriTile.Bench.T08.RingHandoff.stale_inFlag_allows_early_ring",
]
old_defs = {r[0]: r[1] for r in f.read(f.DEFINITIONS, f.DEFINITION_HEADER)[1].values()}
rows, deps, _ = f.elaborate([(n, mod, "", "") for n in names], jobs=1)
assert all(old_defs[n] == deps[n] for n in old_defs.keys() & deps.keys())
for n in names:
    print(n, rows[n][1])
for n in sorted(deps.keys() - old_defs.keys()):
    print("NEW DEF", n, deps[n])
```

### `documents/dist/FrozenWitnesses.tsv` (sign-commit update)

Previously, rows 179 (`ring_gemm_reduce_scatter`) and 182 (`ring_can_complete_from_every_prefix`) shared witness `VeriTile.Tests.T08RingHandoff.concrete_ring_judgments` with row 180 (`ring_implements_all`). Because `concrete_ring_judgments` takes `(hA24 : Assumption.t08_ring_wait_acquire)` to call `ring_implements_all` and `ring_completes`, `scripts/check_frozen_witnesses.py` requires A24-free rows 179 and 182 to use closed witnesses without an unshared A24 premise (matching D4's separation of `d4_ring_can_complete_firstCall` from `d4_ring_nonzero_implements_all`). Both new closed witnesses are compiled and `#axiomsClean` in [`tests/lean/dist/Tutorial08RingHandoff.lean`](../../tests/lean/dist/Tutorial08RingHandoff.lean):

| Statement | Old witness | Proposed witness | Shared trust premise |
| --- | --- | --- | --- |
| `ring_gemm_reduce_scatter` (row 179) | `concrete_ring_judgments` | `VeriTile.Tests.T08RingHandoff.concrete_ring_gemm_reduce_scatter` | none (closed existential) |
| `ring_implements_all` (row 180) | `concrete_ring_judgments` | `VeriTile.Tests.T08RingHandoff.concrete_ring_judgments` | `hA24 : Assumption.t08_ring_wait_acquire` |
| `ring_completes` (row 181) | `concrete_completed_readback` | `VeriTile.Tests.T08RingHandoff.concrete_completed_readback` | `hA24 : Assumption.t08_ring_wait_acquire` |
| `ring_can_complete_from_every_prefix` (row 182) | `concrete_ring_judgments` | `VeriTile.Tests.T08RingHandoff.concrete_ring_can_complete` | none (closed) |
| `no_early_ring_before_counter` (row 183) | `concrete_counter1_blocked` | unchanged | none |
| `no_early_k21_before_delivery` (row 184) | `concrete_initial_blocked` | unchanged | none |
| `stale_inFlag_allows_early_ring` (row 185) | `concrete_stale_flag_negative` | unchanged | none |

Running the `check_frozen_witnesses.py` Lean checker against all 7 T08 rows with this mapping exited 0 with `[trust-premise]` reported for rows 180 and 181 and 0 errors.

## Proposed `TargetLedger.md` K21 wording

The branch updates [`documents/TargetLedger.md`](../TargetLedger.md) K21 (and the T08 launch-geometries table) on top of `fork/main` (`cc2fde5f5`, preserving `main`'s DL-49 sentence in K20) to remove `"no trust assumptions in the model"` and record the widened 4-launch A24 scope under owner list 45 item 12 D1 (a):

- **Before (`fork/main` `cc2fde5f5`, K21 Notes):**
  > `ring_implements_all`, and `ring_completes` with zero `CountingEdge`s and no trust assumptions in the model (`#print_trust_assumptions` prints `none` on all 11 headline theorems of the Lean model only) …
- **After (K21 Notes, drafted for signature; remove `"drafted for owner signature"` upon sign-off):**
  > `ring_implements_all`, and `ring_completes` with zero `CountingEdge`s; rows 180 (`ring_implements_all`) and 181 (`ring_completes`) carry A24 (`t08_ring_wait_acquire`, drafted for owner signature under [#1800](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1800)) as an explicit premise for the model's `.shmem .acquire` signal wait (`#print_trust_assumptions` prints `t08_ring_wait_acquire` on rows 180 and 181, and `none` on rows 179 and 182–185) … under owner list 45 item 12 D1 (a), A24 (`t08_ring_wait_acquire`, drafted under [#1800](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1800)) covers all four T08 single-node repaired ring launches: `RingHandoff.launch` (`N = 4`, `.global`), `RingHandoffOwnRank.launchOwnRank` (`N = 4`, `.ownRank`, [#1794](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1794)), `RingHandoffN.launch` (`2 ≤ N`, [#1813](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1813)), and `K21RepairedRingLaunch.repairedRingLaunch` ([#1859](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1859), our own newly written single-CTA fused ring, not the upstream form).

The matching T08 launch-geometries table row and [`SourceTrust.tsv`](SourceTrust.tsv) / [`SourceTrustPrints.tsv`](SourceTrustPrints.tsv) / [`SourceTrust.md`](../generated/SourceTrust.md) have been updated in sync (`180-181=registry:A24` on K19 and K21).
