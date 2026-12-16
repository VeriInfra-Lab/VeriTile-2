# T07 (`K17` / `K18`) `ownRank` companion · four proposed signatures

### 要你看的地方

1. 本草案在已签 `.global` 行 `217–220` 旁新增 `4` 条 T07（`K17`/`K18`）`ownRank` 伴随定理，拟定行号/ID **`333–336`**（排在 `#1811` `325–329` 与 D4 `#1891` `330–332` 之后；若 `#1811` 签入行数少于 `5` 行则整体下移）。
2. 基线为 `fork/main` `5a79ca45e`（`FrozenStatements.tsv` `324` 行/`316` 条，`FrozenDefinitions.tsv` `5,452` 行/`5,449` 条，`FrozenWitnesses.tsv` `321` 行，`SourceTrustPrints.tsv` `124` 行至 ID `324`），已签行 `217–220` 与全部冻结表零改动。
3. 定义闭包 `1,670` 项：`0` 项变更、`2` 项新增（`launchOwnRank`、`skipWaitLaunchOwnRank`，仅将 `reach` 改为 `.ownRank`）；`4` 条候选定理替换 launch 后与行 `217–220` `Expr.equal` 完全一致，声明与定义指纹均复算一致。
4. 信任打印与行 `217–220` 匹配：前两条为 `same_rank_current_stream_order`（B3(b) `RelayStreamOrder`），后两条为 `none`；签入时 `SourceTrust.tsv:20–21` 拟更新为 `signed_ids` `217-220,333-336` 与 `lean_premises` `217-218=B3(b):C,333-334=B3(b):C`。
5. `0` 处 ML1 位点（`check_sys_transfer_launches.py` exit `0`，无 `.atomic .sys`），`0` 处 `CountingEdge`（`check_counting_edges.py` exit `0`）。
6. 保留全部 T07 模型边界与局限（修复版单族 NVSHMEM 模型、S3 实数算术、无浮点舍入或硬件执行声明）；零 `open private` 公共客户端提供 `1×2` 与 `2×2` 具体见证。

## For the owner

1. [Issue #1794](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1794) (`[list 39 10(i)] Visibility reach: try ownRank on the 8 global rows and the D4 A2A launch`) tests whether the T07 (`K17` / `K18`) whole-launch proofs work at `reach := .ownRank` rather than `reach := .global`. The decision requested here is whether to sign **four additional theorems** in `bench.dist.tutorials.T07.Proofs.AllSchedulesOwnRank`, sitting **beside** the four unchanged signed `.global` rows (`documents/dist/FrozenStatements.tsv:217–220`). All four candidate theorems are unsigned.
2. The evidence base commit is `fork/main` [`5a79ca45e`](https://github.com/VeriInfra-Lab/VeriTile-2/commit/5a79ca45ef6b13b3e7024561dde251762d44f4f7). At that base, `documents/dist/FrozenStatements.tsv` has `324` lines (`316` rows), `documents/dist/SourceTrustPrints.tsv` has `124` lines ending at stable ID `324`, `documents/dist/FrozenWitnesses.tsv` has `321` lines (`316` rows), and `documents/dist/FrozenDefinitions.tsv` has `5,452` lines (`5,449` recorded definitions per `check_frozen_base.py`). Under the coordinator signing order (`#1811` at `325–329`, D4 `#1891` at `330–332`, T07 `#1896` at `333–336`, D5 `#1903` at `337–347`), the proposed rows/IDs here are **`333–336`** (shift down if `#1811` signs fewer rows).
3. `launchOwnRank g w` (`{ g.t07Launch w with reach := .ownRank }`) and `skipWaitLaunchOwnRank g w dst0 pid0` (`{ g.t07SkipWaitLaunch w dst0 pid0 with reach := .ownRank }`) match the signed `.global` launches on every field except `reach := .ownRank`. Every `.shmem .release` → `.shmem .acquire` payload handoff in T07 (`K17` reading delivered `A` cells on `dst`, and `relayWaitAgent` waiting on `relay` before `relayPutAgent` reads delivered `A` cells on `relay`) observes cells on the acquiring agent's own rank (`p.space = .global aAcq.rankOf`), and the same-rank relay stream handoff (`await_forward` → `put_segment_signal` on `relay`) uses GPU-scope atomics through signed B3(b) `same_rank_current_stream_order`. The proof uses **0 `CountingEdge`s** and **0 `.atomic .sys` accesses** (**0 ML1 sites**, `scripts/sys-transfer-launches.tsv` unchanged).
4. Keep all four existing signed `.global` rows (`217–220`) unchanged. The four new `ownRank` rows sit beside them under the same repaired single-family NVSHMEM model limits (`07-overlapping-allgather-gemm-fixed.py`, Option (a2), S3 real arithmetic with no rounding claim, `swizzleShapeBound`, `InitData` folding in host prologue lines 437–438 and 541–545, independent per-pair intra-node agents, GPU execution outside proof). If signed, the T07 visibility-table entry can record the signed `ownRank` rows beside rows `217–220` so inter-node K17/K18 no longer depends on global visibility.

## Exact candidates

Module `bench.dist.tutorials.T07.Proofs.AllSchedulesOwnRank`, namespace `VeriTile.Bench.T07.AllSchedulesOwnRank`. The launch definitions and four candidate theorem headers below are verbatim from [`bench/dist/tutorials/T07/Proofs/AllSchedulesOwnRank.lean`](../../bench/dist/tutorials/T07/Proofs/AllSchedulesOwnRank.lean).

```lean
-- lines 57–64
def launchOwnRank (g : GlobalShape) (w : CellWrites) : Launch GlobalShape.T07PC :=
  { g.t07Launch w with reach := .ownRank }

def skipWaitLaunchOwnRank (g : GlobalShape) (w : CellWrites)
    (dst0 : Fin g.w) (pid0 : Fin g.activeCtas) : Launch GlobalShape.T07PC :=
  { g.t07SkipWaitLaunch w dst0 pid0 with reach := .ownRank }
```

### Candidate 1 (beside signed row 217 `VeriTile.Bench.T07.t07_implementsAll`)

Verbatim header from `AllSchedulesOwnRank.lean:842–852`:

```lean
theorem t07_implementsAll_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    ImplementsAll (launchOwnRank g w) init (fun final =>
      ∀ (dst : Fin g.w) (r c : Nat) (hr : r < g.M) (hc : c < g.N),
        final.mem.cell (g.cCell dst.val r c) =
          MemCell.of .fp16 (some (allGatherGemm (specA g aIn) (specB g bIn) dst
            (finProdFinEquiv
              (⟨r / g.rows, (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
               ⟨r % g.rows, Nat.mod_lt r g.posRows⟩),
             ⟨c, hc⟩, PUnit.unit))))
```

### Candidate 2 (beside signed row 218 `GlobalShape.t07_completes`)

Verbatim header from `AllSchedulesOwnRank.lean:881–884`:

```lean
theorem t07_completes_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    Completes (launchOwnRank g w) init
```

### Candidate 3 (beside signed row 219 `GlobalShape.t07_canCompleteFromEveryPrefix`)

Verbatim header from `AllSchedulesOwnRank.lean:873–875`:

```lean
theorem t07_canCompleteFromEveryPrefix_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState} (hinit : g.InitData aIn bIn init) :
    CanCompleteFromEveryPrefix (launchOwnRank g w) init
```

### Candidate 4 (beside signed row 220 `GlobalShape.t07_skipWait_fails`)

Verbatim header from `AllSchedulesOwnRank.lean:893–904`:

```lean
theorem t07_skipWait_fails_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (dst0 : Fin g.w) (pid0 : Fin g.activeCtas)
    (aBad : Nat → Nat → ℝ)
    (hbacked : (g.shape dst0).TileBacked pid0.val (init.view (g.k17Agent dst0 pid0)) aBad (bIn dst0.val)) :
    ∃ sched final,
      Run (skipWaitLaunchOwnRank g w dst0 pid0)
        ((skipWaitLaunchOwnRank g w dst0 pid0).initial init) sched final ∧
      Complete final ∧
      final.mem.cell (g.cCell dst0.val ((g.shape dst0).offM pid0.val) ((g.shape dst0).offN pid0.val)) =
        MemCell.of .fp16 (some (gemmSum (aBad ((g.shape dst0).offM pid0.val))
          (bIn dst0.val ((g.shape dst0).offN pid0.val)) g.K))
```

### Domain, proof transport, and scope boundary

- **Reach-invariant execution transport.** `Fire`, `FireGroup`, `step`, `Run`, `Fault`, `SoundLaunch`, and `CanCompleteFromEveryPrefix` do not inspect `Launch.reach`. `AllSchedulesOwnRank.lean` proves exact equivalences (`fire_withReach` through `canCompleteFromEveryPrefix_withReach`) and transports the T07 invariant `GlobalShape.Inv`, `SoundLaunch`, `¬ Fault`, `CanCompleteFromEveryPrefix`, and `t07_skipWait_fails` directly to `launchOwnRank` and `skipWaitLaunchOwnRank`.
- **Own-rank `HB` and `DRF`.** `hb_shmem_handoff_ownRank` derives `HB` for `.shmem .release` → `.shmem .acquire` via `SyncEdge.hb_of_readsFrom` using `Or.inr hown` (`p.space = .global aAcq.rankOf`), with zero `CountingEdge`s. In `t07_drf_ownRank`, K17 reads delivered `A` cells on its own rank `dst`, and `relayWaitAgent` acquires on `relay` for delivered `A` cells on `relay` before signed B3(b) `CurrentStreamOrder.sourceCompletion` (GPU-scope atomic markers on `relay`) hands off to `relayPutAgent`.
- **Scope limits retained.** Identical to signed rows 217–220: hand-written whole-launch model `launchOwnRank` (quoted repaired K17 consumer via `agentProgramLocal` + `visitNode`, explicit E-NV8 `putmem_signal_block` transfers for K18, direct intra-node, and relay hops), S3 real arithmetic with no floating-point rounding claim, `swizzleShapeBound` host-domain restriction, `InitData` folding in the repaired host prologue at fixed listing lines 437–438 and 541–545, independent per-pair intra-node agents, and GPU execution outside the proof.

## Non-vacuity through the public client

[`tests/lean/dist/T07AllSchedulesOwnRank.lean`](../../tests/lean/dist/T07AllSchedulesOwnRank.lean) (namespace `VeriTile.Tests.T07AllSchedulesOwnRank`, zero `open private`, registered in `lakefile.toml`, `library/lakefile.toml`, and `scripts/local_gate.sh`) instantiates all four candidates plus exterior framing and two-leg own-rank relay HB on concrete inputs using `VeriTile.Bench.T02.RouteB.Example.writer`:

| Client theorem in `VeriTile.Tests.T07AllSchedulesOwnRank` | Instance | Facts proved |
| --- | --- | --- |
| `multiNode_launchOwnRank_reach` | `2 × 2` (`multiNodeShape`) | `(launchOwnRank multiNodeShape writer).reach = .ownRank`. |
| `multiNode_implementsAll_ownRank` | `2 × 2` (`K = 65`, `sms = 2`, `C` sentinel `73`, `A` sentinel `16`, exterior `"sentinel" = 97`, premise `RelayStreamOrder`) | `ImplementsAll` against signed S7.1 `allGatherGemm` across all 4 ranks and all `512 × 256` output cells. |
| `multiNode_completes_ownRank` | `2 × 2` (premise `RelayStreamOrder`) | `reach = .ownRank`, `Completes`, concrete completed race-free run reading `C[3][0, 0] = 260` (2-hop relay `PE 0 → PE 2 → PE 3`), `C[0][128, 0] = 66` (intra-node `PE 1 → PE 0`), and exterior `"sentinel" = 97` on ranks 0 and 3. |
| `multiNode_canComplete_ownRank` | `2 × 2` (zero premise, trust `none`) | `CanCompleteFromEveryPrefix (launchOwnRank multiNodeShape writer) ...` across all 4 writer paths. |
| `multiNode_exterior_frame_ownRank` | `2 × 2` (zero premise, trust `none`) | Across every finite run, `"sentinel"` on rank 0 stays `97` and `B[3][0, 0]` stays `4`. |
| `multiNode_relay_hb_0_to_3_ownRank` | `2 × 2` (premise `RelayStreamOrder`) | Both own-rank relay HB legs on `PE 0 → PE 2 → PE 3` (`p.space = .global 2` on leg 1, `p.space = .global 3` on leg 2). |
| `straddle_implementsAll_ownRank` | `1 × 2` (`rows = 129`, `BM = 128`, `K = 64`, zero premise via `straddle_no_relay`) | `ImplementsAll` against signed S7.1 `allGatherGemm` across all `258 × 128` output cells with straddling tile row 1. |
| `straddle_completes_ownRank` | `1 × 2` (zero premise via `straddle_no_relay`) | `reach = .ownRank`, `Completes`, concrete completed race-free run reading `C[0][129, 0] = 65` and `C[1][0, 0] = 128` (overwriting `73`) and exterior `"sentinel" = 97`. |
| `straddle_canComplete_ownRank` | `1 × 2` (zero premise, trust `none`) | `CanCompleteFromEveryPrefix` on the `1 × 2` straddling launch. |
| `multiNode_skipWait_fails_ownRank` | `2 × 2` `skipWaitLaunchOwnRank` (zero premise, trust `none`) | `reach = .ownRank`, completed run where K17 CTA `(0, 1)` writes `C[0][128, 0] = 1040 ≠ 66`, disagreeing with both `expectedC` and signed S7.1 `allGatherGemm`. |

## `#guard_msgs` trust-pin confirmation & verification record

Both `bench/dist/tutorials/T07/Proofs/AllSchedulesOwnRank.lean` and `tests/lean/dist/T07AllSchedulesOwnRank.lean` pin `#print_trust_assumptions` via `#guard_msgs` and verify `#axiomsClean` on every theorem. All four `#stmtSurfaceSubset` declarations in `AllSchedulesOwnRank.lean` passed during `lake build`.

Observed `#guard_msgs`-pinned trust prints for the four qualified candidates (exact match with `documents/dist/SourceTrustPrints.tsv:55–58` for signed rows 217–220):

```text
Trust assumptions used by VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank:
  same_rank_current_stream_order (semantic source)
Trust assumptions used by VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank:
  same_rank_current_stream_order (semantic source)
Trust assumptions used by VeriTile.Bench.T07.AllSchedulesOwnRank.t07_canCompleteFromEveryPrefix_ownRank:
  none
Trust assumptions used by VeriTile.Bench.T07.AllSchedulesOwnRank.t07_skipWait_fails_ownRank:
  none
```

Verification commands executed on the branch (base `5a79ca45e`):

- `lake build bench.dist.tutorials.T07.Proofs.AllSchedulesOwnRank tests.lean.dist.T07AllSchedulesOwnRank`: exit 0, 0 warnings in both new files.
- `python3 -B scripts/check_test_sorry.py --compiled tests.lean.dist.T07AllSchedulesOwnRank`: exit 0.
- `python3 -B scripts/check_test_sorry.py --sources`: exit 0.
- `python3 -B scripts/check_sys_transfer_launches.py`: exit 0 (0 unlisted sites; `scripts/sys-transfer-launches.tsv` untouched; 0 `.atomic .sys` accesses in the T07 import closure).
- `python3 -B scripts/check_counting_edges.py`: exit 0.
- `python3 -B scripts/check_frozen_base.py --main fork/main`: exit 0.
- `python3 -B scripts/check_bench_dist_stmt_surface_subset.py`: exit 0.
- `python3 -B scripts/check_source_trust.py`, `python3 -B scripts/check_ledger_summary.py`, `python3 -B scripts/check_docs.py`, `bash -n scripts/local_gate.sh`: all exit 0.

## Live RED mutation record

Five live RED mutations were executed via `lake env lean` on temporary copies of `AllSchedulesOwnRank.lean` (each temporary copy deleted immediately after its run; committed files untouched):

| Mutation ID | Target | Semantic mutation | Exit code | Observed Lean failure |
| --- | --- | --- | --- | --- |
| M0 (launch) | `launchOwnRank` | Change `reach := .ownRank` to `reach := .global` in `def launchOwnRank` | 1 | `launchOwnRank_reach` fails (`Not a definitional equality`: `ShmemReach.global` vs `ShmemReach.ownRank`). |
| M1 (candidate 1) | `t07_implementsAll_ownRank` | Add `+ 1` to the `allGatherGemm` output value in the postcondition | 1 | `t07_implementsAll_ownRank` fails at `rw [← expectedC_eq_allGatherGemm ...]` (`Tactic rewrite failed`). |
| M2 (candidate 2) | `t07_completes_ownRank` | Drop `(order : g.RelayStreamOrder)` from the theorem signature | 1 | `t07_completes_ownRank` fails to elaborate `t07_drf_ownRank` without `order` (and `#axiomsClean` flags the resulting error). |
| M3 (candidate 3) | `t07_canCompleteFromEveryPrefix_ownRank` | Drop `(hinit : g.InitData aIn bIn init)` from the theorem signature | 1 | `t07_canCompleteFromEveryPrefix_ownRank` fails (`Application type mismatch` calling `g.t07_canCompleteFromEveryPrefix w hinit`). |
| M4 (candidate 4) | `t07_skipWait_fails_ownRank` | Add `+ 1` to `gemmSum (...)` in the negative output equality | 1 | `t07_skipWait_fails_ownRank` fails (`Application type mismatch` on `hcell`). |

## Proposed frozen closure

Read-only `elaborate` from `scripts/check_frozen_statements.py` (never `--fill`, never `--accept-definitions`) was run on all four candidate theorems with `jobs=1`:

```python
import check_frozen_statements as f

mod = "bench.dist.tutorials.T07.Proofs.AllSchedulesOwnRank"
names = [
    "VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank",
    "VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank",
    "VeriTile.Bench.T07.AllSchedulesOwnRank.t07_canCompleteFromEveryPrefix_ownRank",
    "VeriTile.Bench.T07.AllSchedulesOwnRank.t07_skipWait_fails_ownRank",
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

| Proposed `FrozenStatements.tsv` line (at `5a79ca45e`, after `#1811` `325–329` and D4 `#1891` `330–332`) | Candidate theorem | Proposed SHA-256 |
| --- | --- | --- |
| 333 | `VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank` | `675c238fc125a484ab0473bbca27092b29a70b58420cbed216c2dc4d78f9182d` |
| 334 | `VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank` | `218a1d93c1e04d8906acc5f10e5f72cc4ba6c3facb978d413923131fc3de5596` |
| 335 | `VeriTile.Bench.T07.AllSchedulesOwnRank.t07_canCompleteFromEveryPrefix_ownRank` | `9ef80280057dd64b8fcf962515e6997a1abd10eff7263c8f3e0a57d01278bcd4` |
| 336 | `VeriTile.Bench.T07.AllSchedulesOwnRank.t07_skipWait_fails_ownRank` | `266b1aabaf3ce06cbd03822e8e28c7fc5d987049b1e6b0bd345dcfbd52a01724` |

### Definition closure diff

Of **1,670** reachable definitions across the four candidates, **1,668** already match `documents/dist/FrozenDefinitions.tsv` byte-for-byte (`5,449` recorded definitions at `5a79ca45e`, 0 mismatches), and **2** definitions are newly covered:

| New definition | Proposed SHA-256 |
| --- | --- |
| `VeriTile.Bench.T07.AllSchedulesOwnRank.launchOwnRank` | `bea1d1f93adaa46faa80f08b66ae0c6240db89d2ee87b6d0a6eb653bd84cf2cd` |
| `VeriTile.Bench.T07.AllSchedulesOwnRank.skipWaitLaunchOwnRank` | `5f089dae44e6f3e3fb8ee0225d544c4fc5c0bdf617ffdb335fd6653a05a7944b` |

### Proposed signing rows (at `fork/main` `5a79ca45e`)

The entries below are proposals only. Under the coordinator signing order (`#1811` at `325–329`, D4 `#1891` at `330–332`, T07 `#1896` at `333–336`, D5 `#1903` at `337–347`), replace `<date>` with the approval date and shift line numbers / stable trust IDs down accordingly if `#1811` signs fewer rows.

**`documents/dist/FrozenStatements.tsv`** — append 4 tab-separated rows at proposed lines **333–336** (at base `5a79ca45e`, `324` lines, after `#1811` `325–329` and D4 `#1891` `330–332`):

```text
VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank	bench.dist.tutorials.T07.Proofs.AllSchedulesOwnRank	675c238fc125a484ab0473bbca27092b29a70b58420cbed216c2dc4d78f9182d	<date>, #1794, T07 (K17/K18) ownRank companion sitting beside signed row 217 (launchOwnRank, reach := .ownRank, 0 CountingEdges, 0 ML1 sites, B3(b) RelayStreamOrder, S3 real arithmetic)
VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank	bench.dist.tutorials.T07.Proofs.AllSchedulesOwnRank	218a1d93c1e04d8906acc5f10e5f72cc4ba6c3facb978d413923131fc3de5596	<date>, #1794, T07 (K17/K18) ownRank companion sitting beside signed row 218 (Completes on launchOwnRank, reach := .ownRank, B3(b) RelayStreamOrder)
VeriTile.Bench.T07.AllSchedulesOwnRank.t07_canCompleteFromEveryPrefix_ownRank	bench.dist.tutorials.T07.Proofs.AllSchedulesOwnRank	9ef80280057dd64b8fcf962515e6997a1abd10eff7263c8f3e0a57d01278bcd4	<date>, #1794, T07 (K17/K18) ownRank companion sitting beside signed row 219 (CanCompleteFromEveryPrefix on launchOwnRank, reach := .ownRank, trust none)
VeriTile.Bench.T07.AllSchedulesOwnRank.t07_skipWait_fails_ownRank	bench.dist.tutorials.T07.Proofs.AllSchedulesOwnRank	266b1aabaf3ce06cbd03822e8e28c7fc5d987049b1e6b0bd345dcfbd52a01724	<date>, #1794, T07 (K17/K18) ownRank companion sitting beside signed row 220 (missing-wait negative on skipWaitLaunchOwnRank, reach := .ownRank, trust none)
```

**`documents/dist/FrozenDefinitions.tsv`** — append the 2 new tab-separated rows (leave the 1,668 shared entries unchanged; base `5a79ca45e` holds `5,452` lines / `5,449` recorded definitions):

```text
VeriTile.Bench.T07.AllSchedulesOwnRank.launchOwnRank	bea1d1f93adaa46faa80f08b66ae0c6240db89d2ee87b6d0a6eb653bd84cf2cd
VeriTile.Bench.T07.AllSchedulesOwnRank.skipWaitLaunchOwnRank	5f089dae44e6f3e3fb8ee0225d544c4fc5c0bdf617ffdb335fd6653a05a7944b
```

**`documents/dist/FrozenWitnesses.tsv`** — append 4 tab-separated rows at proposed lines **330–333** (at base `5a79ca45e`, `321` lines, after `#1811` + D4 `#1891`; matching lines 214–217; shift down if `#1811` signs fewer rows):

```text
VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank	VeriTile.Tests.T07AllSchedulesOwnRank.straddle_implementsAll_ownRank	tests.lean.dist.T07AllSchedulesOwnRank	On a single-node 1 x 2 launch at reach := .ownRank (n = 1, l = 2, rows = 129 per rank, BM = 128, N = 128, K = 64, BN = 128, BK = 64, sms = 2, ready token 1; A(r, row, k) = r + 1 at k = 0 and 1 otherwise, B(d, col, k) = d + 1; ready words 1 on self and 0 on peers; C sentinel 73, non-local A sentinel 16, exterior sentinel 97), instantiated with no premise (RelayStreamOrder vacuous on one node). On every completed schedule every in-bounds C cell of both ranks (258 x 128) holds the signed S7.1 allGatherGemm value, overwriting sentinel 73; tile row 1 spans both ranks. The 2 x 2 multi-node instance with K18 and 2-hop relay is multiNode_implementsAll_ownRank, carrying B3(b) RelayStreamOrder.
VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank	VeriTile.Tests.T07AllSchedulesOwnRank.straddle_completes_ownRank	tests.lean.dist.T07AllSchedulesOwnRank	On the same single-node 1 x 2 launch at reach := .ownRank, with no premise (RelayStreamOrder vacuous): launchOwnRank has reach = .ownRank, a completed race-free schedule exists reading C[0][129, 0] = 65 and C[1][0, 0] = 128 (overwriting 73) while preserving exterior sentinel 97. The 2 x 2 multi-node instance multiNode_completes_ownRank carries B3(b) RelayStreamOrder and reads C[3][0, 0] = 260 and C[0][128, 0] = 66 while preserving exterior sentinel 97 on ranks 0 and 3.
VeriTile.Bench.T07.AllSchedulesOwnRank.t07_canCompleteFromEveryPrefix_ownRank	VeriTile.Tests.T07AllSchedulesOwnRank.multiNode_canComplete_ownRank	tests.lean.dist.T07AllSchedulesOwnRank	On the 2 x 2 multi-node launch at reach := .ownRank (n = 2, l = 2, rows = 128 per rank, BM = 128, N = 256, K = 65, BN = 256, BK = 64, sms = 2, ready token 1; same A, B and sentinels), exercising all four writer paths including the 2-hop relay PE 0 -> PE 2 -> PE 3, with no premise and trust none: every reachable finite prefix continues to a completed schedule.
VeriTile.Bench.T07.AllSchedulesOwnRank.t07_skipWait_fails_ownRank	VeriTile.Tests.T07AllSchedulesOwnRank.multiNode_skipWait_fails_ownRank	tests.lean.dist.T07AllSchedulesOwnRank	On the 2 x 2 skipWaitLaunchOwnRank at reach := .ownRank (K17 CTA (dst 0, pid 1) skipping its turn-0 source_pe wait), with no premise and trust none: a completed schedule exists in which C[0][128, 0] equals 65 x 16 x 1 = 1040 (non-local A sentinel read before delivery), differing from expectedC = 66 and from the signed S7.1 allGatherGemm value.
```

**`documents/dist/SourceTrustPrints.tsv`** — append 4 rows at proposed lines **133–136** (at base `5a79ca45e`, `124` lines ending at ID `324`, after `#1811` + D4 `#1891`; proposed stable IDs **333–336**; shift down if `#1811` signs fewer rows):

```text
333	VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank	same_rank_current_stream_order
334	VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank	same_rank_current_stream_order
335	VeriTile.Bench.T07.AllSchedulesOwnRank.t07_canCompleteFromEveryPrefix_ownRank	none
336	VeriTile.Bench.T07.AllSchedulesOwnRank.t07_skipWait_fails_ownRank	none
```

**`documents/dist/SourceTrust.tsv`** — on lines 20 (K17) and 21 (K18), update `signed_ids` from `217-220` to `217-220,333-336` and `lean_premises` (`in_trust_print`) from `217-218=B3(b):C` to `217-218=B3(b):C,333-334=B3(b):C` (shifting down if `#1811` signs fewer rows).

This draft sign package records no signature and modifies no frozen table.
