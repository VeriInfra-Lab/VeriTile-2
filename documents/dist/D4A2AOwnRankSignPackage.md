# D4 A2A consumer `ownRank` companion · three proposed signatures

### 要你看的地方

1. 本草案在已签 `.global` 行 `275–277` 旁新增 `3` 条 D4 A2A `ownRank` 伴随定理，拟定行号/ID **`330–332`**（排在 `#1811` `325–329` 之后；若 `#1811` 签入行数少于 `5` 行则整体下移）。
2. 基线为 `fork/main` `790a08477`（`FrozenStatements.tsv` `324` 行/`316` 条，`FrozenDefinitions.tsv` `5,452` 行/`5,449` 条，`FrozenWitnesses.tsv` `321` 行，`SourceTrustPrints.tsv` `124` 行至 ID `324`），已签 D4 `14` 行（`272-277,303-310`）与全部冻结表零改动。
3. 定义闭包 `1,741` 项：`0` 项变更、`1` 项新增（`launchOwnRank`，仅将 `reach` 改为 `.ownRank`）；`3` 条候选定理替换 launch 后与行 `275–277` `Expr.equal` 完全一致，声明与定义指纹均复算一致。
4. `3` 条候选定理的 `#print_trust_assumptions` 均为 `none`（`#guard_msgs` 固定）；签入时 `SourceTrust.tsv:27` 保留 `272-273,305-306=registry:A21,registry:A22`，`signed_ids` 拟更新为 `272-277,303-310,330-332`。
5. ML1 普查新增 `1` 处 `launchOwnRank`（提案 `no` 行已附于 PR 正文与本文档，按决议 `7772715019` 未改 `scripts/sys-transfer-launches.tsv`）；`check_counting_edges.py` 新增 `0` 处。
6. 保持全部 D4 A2A 模型边界与局限不变（固定 2-rank 几何、无浮点舍入声明、首次调用清零状态、无硬件执行证明）；零 `open private` 公共客户端验证非平凡读回。

## For the owner

1. Under [Issue #1794](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1794) (list 39, item 10(i)), this draft package proposes **three additional theorems** for the D4 (`moe_reduce_rs`) A2A consumer launch at `reach := .ownRank`, sitting **beside** the unchanged signed `.global` rows 275–277 (`A2AConsumerImplements.a2a_implements_all`, `A2AConsumerComplete.a2a_completes`, `A2AConsumerComplete.a2a_can_complete`):
   - `VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_implements_all`
   - `VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_completes`
   - `VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_can_complete`
2. All three candidate theorems are unsigned. Their evidence branch is based on `fork/main` commit [`790a08477`](https://github.com/VeriInfra-Lab/VeriTile-2/commit/790a08477f6b13b3e7024561dde251762d44f4f7) (`316` rows in `FrozenStatements.tsv` ending at line `324`, `5,449` rows in `FrozenDefinitions.tsv`, `321` lines in `FrozenWitnesses.tsv`, `124` lines in `SourceTrustPrints.tsv` ending at ID `324`). No signed file, frozen table, or census table is modified in this draft PR; the coordinator carries the approved ML1 census row on the landing branch per `#1794` coordinator decision `7772715019`.
3. `launchOwnRank` keeps every non-`reach` field of `A2AConsumerSound.launch` definitionally identical and changes only `reach := .ownRank`. All synchronization edges in the D4 A2A race proof are program order or CUDA `.atomic` `ReadsFrom` edges (`counter` `.gpu .acqRel` and `ready` `.gpu`/`.sys .release` to `.gpu .acquire`), with zero `.shmem` edges and zero transfers (`pending = []`, no `initiate` emitted). All three candidate theorems print `none` under `#print_trust_assumptions`, pinned by `#guard_msgs` in both the declaring module and the public client.
4. Keep all `14` existing D4 signed rows (`272-277,303-310`) and the current `SourceTrust.tsv:27` premise field (`272-273,305-306=registry:A21,registry:A22`) unchanged. The three `ownRank` companion rows sit beside signed `.global` rows `275–277` (proposed `SourceTrust.tsv:27` `signed_ids`: `272-277,303-310,330-332`) and inherit every D4 A2A model boundary and limit (fixed 2-rank, 1-token/rank, `TOPK = 2`, `N = 1`, `N_CHUNKS = 1` geometry; model GEMM-store segment ahead of compiled repaired producer branches; real-valued FP16 reads without rounding; first-call state with `CounterZero`, `ReadyZero`/`ReadyClear`, and `WordsZero`; A1(a,b), A3(b), A8, A9, A14, D5, D6, D8, and N5′ source conditions).

## Exact candidates

Module `bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank`, namespace `VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank`. The launch definition (`lines 42–43`) and three candidate theorem headers (`lines 403–430`) are verbatim below.

```lean
def launchOwnRank (keep : Bool) (w : CellWrites) : Launch PC :=
  { launch keep w with reach := .ownRank }
```

```lean
theorem a2a_ownRank_implements_all {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hr : ReadyZero init) (hwz : WordsZero init) :
    ImplementsAll (launchOwnRank keep w) init (Post init)
```

```lean
theorem a2a_ownRank_completes {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hr : ReadyClear init) (hwz : WordsZero init) :
    Completes (launchOwnRank keep w) init
```

```lean
theorem a2a_ownRank_can_complete {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hwz : WordsZero init) :
    CanCompleteFromEveryPrefix (launchOwnRank keep w) init
```

### Relationship to signed `.global` rows 275–277

- Each candidate sits **beside** its unchanged signed `.global` counterpart (`275`: `a2a_implements_all`, `276`: `a2a_completes`, `277`: `a2a_can_complete`) with identical premises (`hstart`, `CounterZero`, `ReadyZero`/`ReadyClear`, `WordsZero`), identical postcondition (`Post init`), and identical compiled consumer CTA, two K11 lanes, and repaired producer branches (`keep = false` ordinary and `keep = true` persistent).
- Because `Fire`, `FireGroup`, `step`, `Run`, `Fault`, `RosterDiscipline`, `SoundLaunch`, and `CanCompleteFromEveryPrefix` do not inspect `Launch.reach`, execution transports bidirectionally between `launchOwnRank` and `A2AConsumerSound.launch` via `SameExec`.
- Data-race freedom (`a2a_ownRank_drf`) uses only program order (`po_hb_ownRank`) and CUDA `.atomic` `ReadsFrom` edges on `counter` (`rf_counter_ownRank`, `.gpu .acqRel`) and `ready` (`rf_ready_ownRank`, `.gpu`/`.sys .release` to `.gpu .acquire`). No `.shmem` synchronization edge or transfer is used.
- Every `#stmtSurfaceSubset` allowlist on the three candidates matches the corresponding allowlist of rows `275–277` with `A2AConsumerSound.launch` replaced by `A2AConsumerOwnRank.launchOwnRank`.

## Non-vacuity through the public client

`tests/lean/dist/D4A2AConsumerOwnRank.lean` (namespace `VeriTile.Tests.D4A2AConsumerOwnRank`) uses zero `open private`, is registered in `lakefile.toml`, `library/lakefile.toml`, and `scripts/local_gate.sh`, and instantiates all three candidate theorems directly on `installed d4A2aOwnRankNonzeroCall` (FP16 GEMM rows `[2, 3, 5, 7]` on rank 0 and `[11, 13, 17, 19]` on rank 1, plus distinct untouched sentinel cells `.of .int 777` at `gemmAddr 0 42` and `.of .int 888` at `gemmAddr 1 42`, for both `keep = false` and `keep = true`).

| Client theorem in `VeriTile.Tests.D4A2AConsumerOwnRank` | Candidate exercised | Concrete facts proved |
| --- | --- | --- |
| `d4_a2a_ownRank_reach` | `launchOwnRank` | `(launchOwnRank keep putCellWrites).reach = .ownRank` (`rfl`). |
| `d4_a2a_ownRank_nonzero_implements_all` | `a2a_ownRank_implements_all` | `ImplementsAll` with exact final `symm` readback (`symm[0][0] = 5`, `symm[0][1] = 24`, `symm[1][0] = 12`, `symm[1][1] = 36`), host sums `29` (rank 0) and `48` (rank 1), `Post`, and untouched-cell frame (`gemm_out[0][0] = 2`, `gemm_out[1][3] = 19`, sentinels `gemm_out[0][42] = 777` and `gemm_out[1][42] = 888`). |
| `d4_a2a_ownRank_nonzero_completes` | `a2a_ownRank_completes` | `Completes` (existence of a race-free completed run on `launchOwnRank`) for both `keep` values. |
| `d4_a2a_ownRank_nonzero_can_complete` | `a2a_ownRank_can_complete` | `CanCompleteFromEveryPrefix` on `launchOwnRank` for both `keep` values. |
| `d4_a2a_ownRank_nonzero_completed_readback` | `a2a_ownRank_completes` + `a2a_ownRank_implements_all` | Exhibits an actual race-free completed run realizing all four `symm` cells (`5, 24, 12, 36`), host sums `29` and `48`, `Post`, and untouched sentinel cells `777` and `888`. |

## Trust-pin confirmation (`#guard_msgs` and `#axiomsClean`)

- In `bench/dist/moe/moe_reduce_rs/Proofs/A2AConsumerOwnRank.lean`:
  - `#axiomsClean` passes (`[propext, Quot.sound, Classical.choice]`) on `a2a_ownRank_drf`, `a2a_ownRank_implements_all`, `a2a_ownRank_completes`, `a2a_ownRank_can_complete`, and `a2a_ownRank_gemm_frame`.
  - `#guard_msgs in #print_trust_assumptions` pins `none` on all three qualified candidate theorems (`a2a_ownRank_implements_all`, `a2a_ownRank_completes`, `a2a_ownRank_can_complete`).
  - `#stmtSurfaceSubset` passes on all three candidate theorems.
- In `tests/lean/dist/D4A2AConsumerOwnRank.lean`:
  - `#axiomsClean` passes (`[propext, Quot.sound, Classical.choice]`) on all five client theorems.
  - `#guard_msgs in #print_trust_assumptions` pins `none` on all five client theorems and again on all three qualified candidate theorems.
- `python3 -B scripts/check_test_sorry.py --compiled tests.lean.dist.D4A2AConsumerOwnRank` exited 0 (`imported 1 test and bench module(s); 0 test axiom declaration(s), all approved; no inherited sorryAx, none in bench`).

## Live RED mutation record

All four live mutations were executed via `lake env lean` on temporary copies of `bench/dist/moe/moe_reduce_rs/Proofs/A2AConsumerOwnRank.lean` (leaving the committed file clean and unchanged) and every mutation exited `1`:

| ID | Target | Mutation | Observed failure (`lake env lean`, exit 1) |
| --- | --- | --- | --- |
| M1 | `launchOwnRank` (launch-level) | Set `roster := fun _ => none` in `launchOwnRank`. | Exit `1`: `sameExec_ownRank` fails at line 180 (`Application type mismatch` on `roster`), cascading to `#axiomsClean` failures on `a2a_ownRank_drf` and all three candidates. |
| M2 | `a2a_ownRank_implements_all` (statement) | Strengthen postcondition to `fun f => Post init f ∧ hostSum f.mem 0 = 0`. | Exit `1`: type mismatch at line 411, `#axiomsClean` failure, and `#stmtSurfaceSubset` rejection. |
| M3 | `a2a_ownRank_completes` (statement) | Replace `Completes (launchOwnRank keep w) init` with `∃ sched f, Run ... ∧ Complete f ∧ DataRace (launchOwnRank keep w) f.history`. | Exit `1`: application type mismatch at line 430, `#axiomsClean` failure, and `#stmtSurfaceSubset` rejection. |
| M4 | `a2a_ownRank_can_complete` (statement) | Strengthen conclusion to `CanCompleteFromEveryPrefix (launchOwnRank keep w) init ∧ Complete ((launchOwnRank keep w).initial init)`. | Exit `1`: tactic `introN` failure at line 419 on the conjunctive goal, cascading to `#axiomsClean` failure. |

Separately, dropping `(hr : ReadyZero init)` from `a2a_ownRank_implements_all`, dropping `(hr : ReadyClear init)` from `a2a_ownRank_completes`, and dropping `(hwz : WordsZero init)` from `a2a_ownRank_can_complete` each also exited `1` under `lake env lean`.

## Proposed ML1 census row (`scripts/sys-transfer-launches.tsv`)

Per `#1794` coordinator decision `7772715019`, `scripts/sys-transfer-launches.tsv` is left untouched in this draft PR so the coordinator carries approved ML1 rows on the landing branch. Running `python3 -B scripts/check_sys_transfer_launches.py` flags exactly one new site:

```text
bench/dist/moe/moe_reduce_rs/Proofs/A2AConsumerOwnRank.lean:43: unlisted launch site in VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.launchOwnRank (reach := .ownRank)
```

Exact proposed row for `scripts/sys-transfer-launches.tsv`:

```text
launch	bench/dist/moe/moe_reduce_rs/Proofs/A2AConsumerOwnRank.lean	VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.launchOwnRank	no: D4 A2A consumer launch at reach := .ownRank (#1794, sitting beside signed .global launch) has no transfer (`pending = []`, no `initiate` emitted), so no NVSHMEM-delivered cell exists; `.atomic .sys` accesses are rank-local persistent ready stores and intra-node K11 CAS edges on `symm_barrier`
```

## Proposed frozen closure

The read-only `elaborate` helper of `scripts/check_frozen_statements.py` elaborated all three candidates in `bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank` with `jobs=1` and exited `0` with zero mismatches against `documents/dist/FrozenDefinitions.tsv` (confirmed identical at base `790a08477`). For reproduction from the repository root at base `790a08477`, run `PYTHONPATH=scripts python3 -B` with:

```python
import check_frozen_statements as f

module = "bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank"
names = [
    "VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_implements_all",
    "VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_completes",
    "VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_can_complete",
]
old = dict(f.read(f.DEFINITIONS, f.DEFINITION_HEADER)[1].values())
rows, deps, _ = f.elaborate([(n, module, "", "") for n in names], jobs=1)
assert all(old[n] == deps[n] for n in old.keys() & deps.keys())
for n in names:
    print(n, rows[n])
print("total:", len(deps), "shared:", len(old.keys() & deps.keys()), "new:", len(deps.keys() - old.keys()))
for n in sorted(deps.keys() - old.keys()):
    print(n, deps[n])
```

### Statement SHA-256 digests

| Candidate theorem | Declaring module | Proposed SHA-256 |
| --- | --- | --- |
| `VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_implements_all` | `bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank` | `0739f5030dc9b6d0a17d9e7e18a9752e48c67433ab590fc840e6eaf8c7ffa2c0` |
| `VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_completes` | `bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank` | `746b0595ce0c57ae555a0cfabf3d20f01295eaf8348a8d34ca15eaf4f972da00` |
| `VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_can_complete` | `bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank` | `2d5e067d811a21036fb2fafb63cda11e88d587d6ee51d9da51db99f38df9ce43` |

### Definition closure diff

Relative to `790a08477` (`316` signed statements in `FrozenStatements.tsv` ending at line `324`, `5,449` recorded definitions in `FrozenDefinitions.tsv` across `5,452` lines, verified via `python3 -B scripts/check_frozen_base.py --main fork/main` exit `0`):

- **Total reachable definitions:** `1,741`
- **Shared unchanged definitions:** `1,740` (all identical to `FrozenDefinitions.tsv`, `0` mismatches)
- **New definitions (`1`):**

| Definition | Proposed SHA-256 |
| --- | --- |
| `VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.launchOwnRank` | `94449397ce67f633dc3dfa2f1833bae8508d7815e675012a81ae7f83cb1f0998` |

## Proposed signing rows

All rows below are proposals only. At base `790a08477`, `documents/dist/FrozenStatements.tsv` has `324` lines (`316` rows), `documents/dist/SourceTrustPrints.tsv` has `124` lines ending at ID `324`, and `documents/dist/FrozenWitnesses.tsv` has `321` lines. Under the coordinator signing order (`#1811` at `325–329`, D4 `#1891` at `330–332`, T07 `#1896` at `333–336`, D5 `#1903` at `337–347`), the proposed rows for this package are **`330–332`** (shift down accordingly if `#1811` signs fewer rows). Replace `<date>` with the approval date.

**`documents/dist/FrozenStatements.tsv`** — append three tab-separated rows (proposed lines `330–332` at base `790a08477`, after `#1811` at `325–329`):

```text
VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_implements_all	bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank	0739f5030dc9b6d0a17d9e7e18a9752e48c67433ab590fc840e6eaf8c7ffa2c0	<date>, #1794 (list 39 item 10(i)), D4 moe_reduce_rs a2a consumer ownRank companion sitting beside unchanged signed .global row 275 (A2AConsumerImplements.a2a_implements_all): launchOwnRank sets reach := .ownRank with all other launch fields definitionally identical to A2AConsumerSound.launch; same repaired producer variants, 2-rank fixed geometry, Post against Reference.output via host torch.sum, and model limits as row 275; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_completes	bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank	746b0595ce0c57ae555a0cfabf3d20f01295eaf8348a8d34ca15eaf4f972da00	<date>, #1794 (list 39 item 10(i)), D4 moe_reduce_rs a2a consumer ownRank companion sitting beside unchanged signed .global row 276 (A2AConsumerComplete.a2a_completes): race-free completed run exists for launchOwnRank (reach := .ownRank) with same premises and limits as row 276; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_can_complete	bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank	2d5e067d811a21036fb2fafb63cda11e88d587d6ee51d9da51db99f38df9ce43	<date>, #1794 (list 39 item 10(i)), D4 moe_reduce_rs a2a consumer ownRank companion sitting beside unchanged signed .global row 277 (A2AConsumerComplete.a2a_can_complete): every reachable prefix can complete for launchOwnRank (reach := .ownRank) with same premises and limits as row 277; #print_trust_assumptions: none
```

**`documents/dist/FrozenDefinitions.tsv`** — add one pair (leaving all `1,740` shared entries unchanged):

```text
VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.launchOwnRank	94449397ce67f633dc3dfa2f1833bae8508d7815e675012a81ae7f83cb1f0998
```

**`documents/dist/FrozenWitnesses.tsv`** — append three rows:

```text
VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_implements_all	VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_nonzero_implements_all	tests.lean.dist.D4A2AConsumerOwnRank	D4 a2a consumer ownRank companion launch (both producer variants) from installed d4A2aOwnRankNonzeroCall, FP16 GEMM rows [2, 3, 5, 7] on rank 0 and [11, 13, 17, 19] on rank 1 plus sentinel cells 777/888: every completed run writes symm cells 5, 24, 12, 36, leaves host sums 29 on rank 0 and 48 on rank 1, meets Post, and preserves input gemm_out and sentinel cells. No premise.
VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_completes	VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_nonzero_completes	tests.lean.dist.D4A2AConsumerOwnRank	D4 a2a consumer ownRank companion launch (both producer variants) from installed d4A2aOwnRankNonzeroCall: a race-free completed run exists (paired with d4_a2a_ownRank_nonzero_completed_readback). No premise.
VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_can_complete	VeriTile.Tests.D4A2AConsumerOwnRank.d4_a2a_ownRank_nonzero_can_complete	tests.lean.dist.D4A2AConsumerOwnRank	D4 a2a consumer ownRank companion launch (both producer variants) from installed d4A2aOwnRankNonzeroCall: every reachable finite prefix admits a completing continuation. No premise.
```

**`documents/dist/SourceTrustPrints.tsv`** — append three rows (proposed IDs `330–332` at base `790a08477`, after `#1811` at `325–329`; shift down if `#1811` signs fewer rows):

```text
330	VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_implements_all	none
331	VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_completes	none
332	VeriTile.Bench.MoeReduceRS.A2AConsumerOwnRank.a2a_ownRank_can_complete	none
```

**`documents/dist/SourceTrust.tsv` & `scripts/check_source_trust.py`** — at signing, update D4's `signed_ids` field (line 27) from `272-277,303-310` to `272-277,303-310,330-332` (shifting down if `#1811` signs fewer rows), keep all existing D4 source conditions and `272-273,305-306=registry:A21,registry:A22` unchanged, synchronize the client count in `scripts/check_source_trust.py`, and regenerate `documents/generated/SourceTrust.md`.

**Users.** Only the public client `tests/lean/dist/D4A2AConsumerOwnRank.lean` uses these three candidates. No downstream theorem uses them.

This draft package requests three companion statements sitting beside signed `.global` rows `275–277`. It records no signature and updates no frozen table or ML1 allowlist.
