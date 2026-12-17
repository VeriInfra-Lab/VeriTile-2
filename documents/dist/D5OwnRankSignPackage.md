# D5 (`moe_reduce_ar`) `ownRank` companion · eleven proposed signatures

### 要你看的地方

1. 本草案在已签 `.global` 行 `228–238` 旁新增 `11` 条 D5（`moe_reduce_ar`）`ownRank` 伴随定理，拟定行号/ID **`337–347`**（排在 `#1811` `325–329`、D4 `#1891` `330–332`、T07 `#1896` `333–336` 之后；若 `#1811` 签入行数少于 `5` 行则整体下移）。
2. 基线为 `fork/main` `5a79ca45e`（`FrozenStatements.tsv` `324` 行/`316` 条，`FrozenDefinitions.tsv` `5,452` 行/`5,449` 条，`FrozenWitnesses.tsv` `321` 行，`SourceTrustPrints.tsv` `124` 行至 ID `324`），已签 D5 `15` 行（`228-238,311-314`）与全部冻结表零改动。
3. 定义闭包 `1,645` 项：`0` 项变更、`3` 项新增（`unifiedLaunchOwnRank`、`scaledLaunchOwnRank`、`scaledSourceLaunchOwnRank`，仅 `reach := .ownRank` 不同）；`11` 条候选定理替换 launch 后与行 `228–238` `Expr.equal` 完全一致，指纹均复算一致。
4. `11` 条候选定理的 `#print_trust_assumptions` 均为 `none`（`#guard_msgs` 固定）；签入时 `SourceTrust.tsv:28` 的 `signed_ids` 拟更新为 `228-238,311-314,337-347`。
5. ML1 普查新增 `3` 处 `OwnRank` launch（`3` 条提案 `no` 行已附于 PR 正文与本文档），`scripts/check_counting_edges.py` 新增 `1` 处 `DirectHB` 传输（`OwnRank.lean:313` `SameExec.directHB_of_noShmem`，无新增计数边，经预审提出并验证的精确白名单行已附于 PR 正文与本文档）；按决议 `7772715019` 两个登记文件在本分支均保留未改，待协调者在合入分支补入。
6. 保留全部 D5 模型边界与局限（`TOPK=2`、`num_ranks=2`、合作式 grid barrier、无浮点舍入与硬件执行证明）；零 `open private` 公共客户端验证输出与哨兵不变。

## For the owner

1. Under [Issue #1794](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1794) (list 39, item 10(i)), this draft package proposes **eleven additional theorems** for the D5 (`moe_reduce_ar`) compiled launches at `reach := .ownRank`, sitting **beside** the unchanged signed `.global` rows `228–238`:
   - Unified compiled producer + consumer (beside signed rows `228–230`):
     - `VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_implements_all`
     - `VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_completes`
     - `VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_can_complete_from_every_prefix`
   - Scaled compiled consumer (beside signed rows `231–233`):
     - `VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_implements_all`
     - `VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_completes`
     - `VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_can_complete_from_every_prefix`
   - Raw `agentProgram` scaled consumer transfer (beside signed rows `234–238`):
     - `VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_drf`
     - `VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_no_fault`
     - `VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_can_complete_from_every_prefix`
     - `VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_completes`
     - `VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_post`
2. All eleven candidate theorems are unsigned. Their evidence branch is based on `fork/main` commit [`5a79ca45e`](https://github.com/VeriInfra-Lab/VeriTile-2/commit/5a79ca45e94d2a91213d838261ec40bf62127c61) (`324` lines / `316` rows in `FrozenStatements.tsv`, `5,452` lines / `5,449` rows in `FrozenDefinitions.tsv`, `321` lines in `FrozenWitnesses.tsv`, `124` lines in `SourceTrustPrints.tsv` ending at ID `324`). No signed file, frozen table, or ML1 census table is modified in this draft PR; the coordinator carries approved ML1 census rows on the landing branch per `#1794` coordinator decision `7772715019`. One `DirectHB` transport allowlist entry (`OwnRank.lean:313`, `SameExec.directHB_of_noShmem`, proposed and verified by the pre-review) is quoted below and in the PR body for the coordinator to carry in `scripts/check_counting_edges.py` on the landing branch per decision `7772715019` (the script is unchanged on this branch).
3. Each companion launch (`unifiedLaunchOwnRank`, `scaledLaunchOwnRank`, `scaledSourceLaunchOwnRank`) keeps every non-`reach` field definitionally identical to its unchanged signed `.global` counterpart (`UnifiedCompiled.unifiedLaunch`, `ScaledConsumer.scaledLaunch`, `ScaledRawTransfer.scaledSourceLaunch`) and sets only `reach := .ownRank`. No reachable history of any of the three D5 launches contains a `.shmem`-mode event or a `.delivered` transfer occurrence (`pending = []`, no `.initiate` emitted); all synchronization edges are program order, intra-rank GPU `.atomic` `RoundEdge`s on `gridBar`, or CUDA `.atomic` `ReadsFrom` / `SyncEdge`s (`gemm_counter`, `gemm_done_flag_ptr`, `topk_done_ptr`). All eleven candidate theorems print `none` under `#print_trust_assumptions`, pinned by `#guard_msgs` in both the declaring module and the public client.
4. Keep all fifteen existing D5 signed rows (`228–238` and parametric `311–314`) unchanged. The eleven `ownRank` companion rows sit **beside** signed `.global` rows `228–238` and carry every D5 model boundary and limit of rows `228–238` (guarded PC wrappers on compiled cursors for `unifiedLaunchOwnRank` and `scaledLaunchOwnRank`; raw `agentProgram` cursor transfer under `hw` for `scaledSourceLaunchOwnRank` without claiming `SoundLaunch`/`Safe`/`ImplementsAll`; `TOPK = 2`, `ntokens = 1`, `num_ranks = 2`, `BLOCK_SIZE_M = BLOCK_SIZE_N = 1`, `N_CHUNKS ∈ {1, 2}`, `16 ∣ P` source promise for `tl.multiple_of`; cooperative grid barrier rendezvous counter starting at `0`; real-number `.real` carrier without fp32/bf16 rounding; first-call zeroed flags without host prologue proof; A1(a,b), A3(b), A8, A9, A14, D5, D6, D8, N5′, H at D5:673, J at D5:674).

## Exact candidates

Module `bench.dist.moe.moe_reduce_ar.Proofs.OwnRank`, namespace `VeriTile.Bench.MoeReduceAR.OwnRank`. The three launch wrappers (`lines 52–67`) and eleven candidate theorem headers (`lines 690–899`) are verbatim below.

```lean
def unifiedLaunchOwnRank (persistent : Bool) (inp : RepairedSourceConsumer.Inputs) (w : CellWrites) :
    Launch UnifiedCompiled.UnifiedPC :=
  { UnifiedCompiled.unifiedLaunch persistent inp w with reach := .ownRank }

def scaledLaunchOwnRank (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    Launch (ScaledConsumer.ScaledPC twoChunks) :=
  { ScaledConsumer.scaledLaunch P hP twoChunks w with reach := .ownRank }

def scaledSourceLaunchOwnRank (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites) :
    Launch VeriTile.Dist.Frontend.TritonDist.Cursor :=
  { ScaledRawTransfer.scaledSourceLaunch P hP twoChunks w with reach := .ownRank }
```

```lean
theorem unified_ownRank_implements_all (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (w : CellWrites) {init : DistState} (hv : UnifiedCompiled.UnifiedValidInit init) :
    ImplementsAll (unifiedLaunchOwnRank persistent inp w) init
      (fun f => UnifiedCompiled.unifiedPost inp init f.mem)
```

```lean
theorem unified_ownRank_completes (persistent : Bool) (inp : RepairedSourceConsumer.Inputs)
    (w : CellWrites) {init : DistState} (hv : UnifiedCompiled.UnifiedValidInit init) :
    Completes (unifiedLaunchOwnRank persistent inp w) init
```

```lean
theorem unified_ownRank_can_complete_from_every_prefix (persistent : Bool)
    (inp : RepairedSourceConsumer.Inputs) (w : CellWrites)
    {init : DistState} (hv : UnifiedCompiled.UnifiedValidInit init) :
    CanCompleteFromEveryPrefix (unifiedLaunchOwnRank persistent inp w) init
```

```lean
theorem scaled_ownRank_implements_all (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    ImplementsAll (scaledLaunchOwnRank P hP twoChunks w) init
      (fun f => ScaledConsumer.scaledPost P twoChunks inp init f.mem)
```

```lean
theorem scaled_ownRank_completes (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    Completes (scaledLaunchOwnRank P hP twoChunks w) init
```

```lean
theorem scaled_ownRank_can_complete_from_every_prefix (P : Nat) (hP : 0 < P) (twoChunks : Bool)
    (w : CellWrites) {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    CanCompleteFromEveryPrefix (scaledLaunchOwnRank P hP twoChunks w) init
```

```lean
theorem scaledSource_ownRank_drf (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    DRF (scaledSourceLaunchOwnRank P hP twoChunks w) init
```

```lean
theorem scaledSource_ownRank_no_fault (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    ∀ sched final,
      Run (scaledSourceLaunchOwnRank P hP twoChunks w)
        ((scaledSourceLaunchOwnRank P hP twoChunks w).initial init) sched final →
      ¬ Fault (scaledSourceLaunchOwnRank P hP twoChunks w) final
```

```lean
theorem scaledSource_ownRank_can_complete_from_every_prefix (P : Nat) (hP : 0 < P)
    (twoChunks : Bool) (w : CellWrites) {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    CanCompleteFromEveryPrefix (scaledSourceLaunchOwnRank P hP twoChunks w) init
```

```lean
theorem scaledSource_ownRank_completes (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    Completes (scaledSourceLaunchOwnRank P hP twoChunks w) init
```

```lean
theorem scaledSource_ownRank_post (P : Nat) (hP : 0 < P) (twoChunks : Bool) (w : CellWrites)
    {inp : ScaledConsumer.Inputs P twoChunks} {init : DistState}
    (hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)
    (hv : ScaledConsumer.ScaledValidInit P twoChunks inp init) :
    ∀ sched final,
      Run (scaledSourceLaunchOwnRank P hP twoChunks w)
        ((scaledSourceLaunchOwnRank P hP twoChunks w).initial init) sched final →
      Complete final → ScaledConsumer.scaledPost P twoChunks inp init final.mem
```

### Relationship to signed `.global` rows 228–238

- Each candidate sits **beside** its unchanged signed `.global` counterpart (`228–230`: `UnifiedCompiled.unified_*`, `231–233`: `ScaledConsumer.scaled_*`, `234–238`: `ScaledRawTransfer.scaledSource_*`) with identical premises, postconditions, and compiled kernel bodies.
- Because `Fire`, `FireGroup`, `step`, `Run`, `Fault`, `RosterDiscipline`, `SoundLaunch`, and `CanCompleteFromEveryPrefix` do not inspect `Launch.reach`, execution transports bidirectionally between each `ownRank` launch and its `.global` counterpart via `SameExec`.
- Because `unifiedLaunch`, `scaledLaunch`, and (via `scaledSource_sim_backward`) `scaledSourceLaunch` emit zero `.shmem`-mode events and zero `.initiate` transfers (`NoShmemCfg`), `Mode.Pairs` is reach-invariant on every event in every reachable history, so `DirectHB` and `HB` transport directly from `.global` to `.ownRank` via `SameExec.not_dataRace_of_noShmem`.
- Every `#stmtSurfaceSubset` allowlist on the eleven candidates matches the corresponding allowlist of rows `228–238` with each `.global` launch replaced by its `OwnRank.*LaunchOwnRank` companion.

## Non-vacuity through the public client

`tests/lean/dist/D5OwnRank.lean` (namespace `VeriTile.Tests.D5OwnRank`, zero `open private`) instantiates all eleven candidate theorems on concrete non-vacuous inputs matching the signed D5 witnesses (`D5RestCompiled` and `D5ScaledRawTransfer`):

| Client theorem | Candidate(s) exercised | Concrete witness |
| --- | --- | --- |
| `d5_unified_ownRank_reach` | `unifiedLaunchOwnRank` | Verifies `(unifiedLaunchOwnRank persistent uniSampleInputs putCellWrites).reach = .ownRank` for both `persistent` flags. |
| `d5_unified_ownRank_all` | `unified_ownRank_implements_all`, `unified_ownRank_completes`, `unified_ownRank_can_complete_from_every_prefix` | Instantiates all three unified candidates (plus `SoundLaunch`, `DRF`) on `uniSampleInit` (`gemm_counter = 0`, `gemm_done_flag = 0`, `topk_done_flag = 0`, stale sentinels `99`, `77`, exterior sentinel `73`, both `persistent` variants). |
| `d5_unified_ownRank_completed_readback` | `unified_ownRank_completes` + `unified_ownRank_implements_all` | Exhibits an actual race-free completed run realizing `out = 9, 19` on both ranks, `symm_reduce_buffer = (4, 7)` and `(5, 12)`, `gemm_counter = 0`, `gemm_done_flag_ptr = 1`, and untouched exterior sentinel `73`. |
| `d5_scaled_ownRank_reach` | `scaledLaunchOwnRank`, `scaledSourceLaunchOwnRank` | Verifies `.reach = .ownRank` on both `P = 32, N_CHUNKS = 2` launches. |
| `d5_commSM32_2chunk_ownRank_all` | `scaled_ownRank_implements_all`, `scaled_ownRank_completes`, `scaled_ownRank_can_complete_from_every_prefix` | Instantiates all three scaled compiled candidates (plus `SoundLaunch`, `DRF`) at `P = 32, N_CHUNKS = 2` (`N = 64, N_per_chunk = 32`) on `sm32C2Init` (`inp r k c = 2 * (r + 1) * (k + 1) + c`, sentinel `89`). |
| `d5_commSM32_2chunk_ownRank_completed_readback` | `scaled_ownRank_completes` + `scaled_ownRank_implements_all` | Exhibits an actual race-free completed run realizing columns `0, 31, 32, 63 = 18, 142, 146, 270` on both ranks and untouched sentinel `89`. |
| `d5_commSM32_2chunk_source_ownRank_all` | `scaledSource_ownRank_drf`, `scaledSource_ownRank_no_fault`, `scaledSource_ownRank_can_complete_from_every_prefix`, `scaledSource_ownRank_completes`, `scaledSource_ownRank_post` | Instantiates all five raw `agentProgram` candidates at `P = 32, N_CHUNKS = 2` on `sm32C2Init` with `hw := fun _ _ _ => rfl`. |
| `d5_commSM32_2chunk_source_ownRank_completed_readback` | `scaledSource_ownRank_completes` + `scaledSource_ownRank_post` | Exhibits an actual race-free completed run of raw `scaledSourceLaunchOwnRank 32 Bool.true` realizing columns `0, 31, 32, 63 = 18, 142, 146, 270` on both ranks and untouched sentinel `89`. |

## Trust-pin confirmation (`#guard_msgs` and `#axiomsClean`)

- In `bench/dist/moe/moe_reduce_ar/Proofs/OwnRank.lean`:
  - `#axiomsClean` passes (`[propext, Quot.sound, Classical.choice]`) on all fifteen audited theorems (`unified_ownRank_{sound,drf,implements_all,completes,can_complete_from_every_prefix}`, `scaled_ownRank_{sound,drf,implements_all,completes,can_complete_from_every_prefix}`, and `scaledSource_ownRank_{drf,no_fault,can_complete_from_every_prefix,completes,post}`).
  - `#guard_msgs in #print_trust_assumptions` pins `none` on all eleven qualified candidate theorems.
  - `#stmtSurfaceSubset` passes on all eleven candidate theorems.
- In `tests/lean/dist/D5OwnRank.lean`:
  - `#axiomsClean` passes (`[propext, Quot.sound, Classical.choice]`) on all eight client theorems.
  - `#guard_msgs in #print_trust_assumptions` pins `none` on all eight client theorems and again on all eleven qualified candidate theorems.
- `python3 -B scripts/check_test_sorry.py --compiled tests.lean.dist.D5OwnRank` exited `0` (`imported 1 test and bench module(s); 0 test axiom declaration(s), all approved; no inherited sorryAx, none in bench`).

## Live RED mutation record

All seven live mutations were executed via `lake env lean` on temporary copies of `bench/dist/moe/moe_reduce_ar/Proofs/OwnRank.lean` (leaving the committed file clean and unchanged) and every mutation exited `1`:

| ID | Target | Mutation | Observed failure (`lake env lean`, exit 1) |
| --- | --- | --- | --- |
| M1 | `unifiedLaunchOwnRank` (launch-level) | Set `roster := fun _ => none` in `unifiedLaunchOwnRank`. | Exit `1`: `sameExec_unified` fails at line 455 (`Application type mismatch`), cascading to `#axiomsClean` failures on all five `unified_ownRank_*` theorems. |
| M2 | `scaledLaunchOwnRank` (launch-level) | Set `roster := fun _ => none` in `scaledLaunchOwnRank`. | Exit `1`: `sameExec_scaled` fails at line 727 (`Application type mismatch`), cascading to `#axiomsClean` failures on all five `scaled_ownRank_*` theorems. |
| M3 | `scaledSourceLaunchOwnRank` (launch-level) | Set `roster := fun _ => none` in `scaledSourceLaunchOwnRank`. | Exit `1`: `sameExec_scaledSource` fails at line 835 (`Application type mismatch`), cascading to `#axiomsClean` failures on all five `scaledSource_ownRank_*` theorems. |
| M4 | `unified_ownRank_implements_all` (statement) | Strengthen postcondition with `∧ f.mem.cell (UnifiedCompiled.cntCell 0) = .of .nat 99`. | Exit `1`: type mismatch at line 719, `#axiomsClean` failure, and `#stmtSurfaceSubset` rejection. |
| M5 | `scaled_ownRank_completes` (statement) | Replace `Completes` with existence of a racing completed run (`DataRace`). | Exit `1`: application type mismatch at line 811, `#axiomsClean` failure, and `#stmtSurfaceSubset` rejection. |
| M6 | `scaledSource_ownRank_post` (statement) | Strengthen conclusion with `∧ final.mem.numRanks = 0`. | Exit `1`: type mismatch at line 900 and `#axiomsClean` failure. |
| M7 | `scaledSource_ownRank_drf` (premise-drop) | Drop `(hw : ∀ σ q v, (w.put σ q v).numRanks = σ.numRanks)`. | Exit `1`: application type mismatch at line 886, cascading to `#axiomsClean` failures on `scaledSource_ownRank_drf` and `scaledSource_ownRank_completes`. |

## Proposed ML1 census rows (`scripts/sys-transfer-launches.tsv`)

Per `#1794` coordinator decision `7772715019`, `scripts/sys-transfer-launches.tsv` is left untouched in this draft PR so the coordinator carries approved ML1 rows on the landing branch. Running `python3 -B scripts/check_sys_transfer_launches.py` flags exactly three new launch sites:

```text
bench/dist/moe/moe_reduce_ar/Proofs/OwnRank.lean:54: unlisted launch site in VeriTile.Bench.MoeReduceAR.OwnRank.unifiedLaunchOwnRank (reach := .ownRank)
bench/dist/moe/moe_reduce_ar/Proofs/OwnRank.lean:60: unlisted launch site in VeriTile.Bench.MoeReduceAR.OwnRank.scaledLaunchOwnRank (reach := .ownRank)
bench/dist/moe/moe_reduce_ar/Proofs/OwnRank.lean:66: unlisted launch site in VeriTile.Bench.MoeReduceAR.OwnRank.scaledSourceLaunchOwnRank (reach := .ownRank)
```

Exact proposed rows for `scripts/sys-transfer-launches.tsv`:

```text
launch	bench/dist/moe/moe_reduce_ar/Proofs/OwnRank.lean	VeriTile.Bench.MoeReduceAR.OwnRank.unifiedLaunchOwnRank	no: D5 unified compiled launch at reach := .ownRank (#1794, sitting beside signed .global launch) has no transfer (`pending = []`, no `initiate` emitted); its `.sys` flags (`gemm_done_flag_ptr`, `topk_done_ptr`) order CUDA stores only
launch	bench/dist/moe/moe_reduce_ar/Proofs/OwnRank.lean	VeriTile.Bench.MoeReduceAR.OwnRank.scaledLaunchOwnRank	no: D5 scaled compiled consumer launch at reach := .ownRank (#1794, sitting beside signed .global launch) has no transfer (`pending = []`, no `initiate` emitted); its `.sys` flags (`topk_done_ptr`) order CUDA stores only
launch	bench/dist/moe/moe_reduce_ar/Proofs/OwnRank.lean	VeriTile.Bench.MoeReduceAR.OwnRank.scaledSourceLaunchOwnRank	no: D5 raw agentProgram scaled consumer launch at reach := .ownRank (#1794, sitting beside signed .global launch) has no transfer (`pending = []`, no `initiate` emitted via lockstep simulation); its `.sys` flags (`topk_done_ptr`) order CUDA stores only
```

## Counting-edge transport registration (`scripts/check_counting_edges.py`)

`bench/dist/moe/moe_reduce_ar/Proofs/OwnRank.lean:313` (`VeriTile.Bench.MoeReduceAR.OwnRank.SameExec.directHB_of_noShmem`, `unclassified`) contains **1 counting-edge transport construction**: a disjunct-wise `DirectHB` transport between launches that differ only in `reach`, on histories without `.shmem` events, preserving the exact same counter, events, and comparison with no new counting edge (matching the `#1536`, `#1751`, `#1703`, and K10 `#1841` transport precedents).

Per `#1794` coordinator decision `7772715019` and Sign pre-review 2 option (a), `scripts/check_counting_edges.py` is left unchanged on this branch so the coordinator carries the entry on the landing branch. On this branch `python3 -B scripts/check_counting_edges.py` exits `1` (flagging only `OwnRank.lean:313`); once the coordinator carries the exact row below (proposed and verified by the pre-review), it exits `0` with `28` reviewed counting-edge constructions at base `5a79ca45e`:

```python
    ("bench/dist/moe/moe_reduce_ar/Proofs/OwnRank.lean", "VeriTile.Bench.MoeReduceAR.OwnRank.SameExec.directHB_of_noShmem",
     "unclassified"):
        "#1794 D5 ownRank companion: DirectHB disjunct-wise transport between launches that differ only in reach, "
        "on histories without .shmem events; same counter, events and comparison; no new edge",
```

## Proposed frozen closure

The read-only `elaborate` helper of `scripts/check_frozen_statements.py` elaborated all eleven candidates in `bench.dist.moe.moe_reduce_ar.Proofs.OwnRank` and exited `0` with zero mismatches against `documents/dist/FrozenDefinitions.tsv` (confirmed identical at base `5a79ca45e`). For reproduction from the repository root at base `5a79ca45e`, run `PYTHONPATH=scripts python3 -B` with:

```python
import check_frozen_statements as f

module = "bench.dist.moe.moe_reduce_ar.Proofs.OwnRank"
names = [
    "VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_implements_all",
    "VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_completes",
    "VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_can_complete_from_every_prefix",
    "VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_implements_all",
    "VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_completes",
    "VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_can_complete_from_every_prefix",
    "VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_drf",
    "VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_no_fault",
    "VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_can_complete_from_every_prefix",
    "VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_completes",
    "VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_post",
]
_, old_rows = f.read(f.DEFINITIONS, f.DEFINITION_HEADER)
old_defs = {row[0]: row[1] for row in old_rows.values()}
got, defs, _ = f.elaborate([(n, module) for n in names], jobs=3)
```

### Statement digests

| Candidate | SHA-256 digest |
| --- | --- |
| `VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_implements_all` | `4d6b3c8c9d35545a78aac7565a3076b63e7f39378258770e8fee9b8f0afd2bdf` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_completes` | `7dfc7231e5b17422708b651ea1311bca652034efc3c04faaa0c4a12e781855e9` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_can_complete_from_every_prefix` | `c5e28605fb1346db74b3acdfa3cee55818d591a2ff1384bb49e571d9f889572f` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_implements_all` | `0350b17018f48d82b14b8e939d3332be06c0b302fe78cf0ea8ad241d023ad374` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_completes` | `501364332b1c34b95904a12c2f32c9a405cff5669340989c6b13024fc6a092a9` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_can_complete_from_every_prefix` | `5c13bffce32dcfb72c293b1cb3b3d21dccb82550be118299af1b7925e8dba84a` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_drf` | `56d35330a79425d1777271121cf8fd8c5d05dcc9247b3bcd15b6d261a19ef850` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_no_fault` | `3674dd2a31887f000c485c927d7e1b88c5cfdcef4f625e057e42306ea6c50b9c` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_can_complete_from_every_prefix` | `8a2717c87f8697869ddb627066d062052a35461fb8947505c4f40249d8b8a2fa` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_completes` | `31be043e6f6549385c0b09ef020b7515397ed5efec0eadc82ef2a2aa53bf7d74` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_post` | `e4749064a70d47714f007bcfb55335be8b72dc7156c6f578c061ff1b2b4b76d9` |

### Definition closure diff

Relative to `5a79ca45e` (`316` signed statements in `FrozenStatements.tsv` ending at line `324`, `5,449` recorded definitions in `FrozenDefinitions.tsv` across `5,452` lines, verified via `python3 -B scripts/check_frozen_base.py --main fork/main` exit `0`):

- Total definitions in closure: `1,645`
- Shared with `documents/dist/FrozenDefinitions.tsv`: `1,642` (`0` changed)
- New definitions to add: `3`

| Definition | SHA-256 digest |
| --- | --- |
| `VeriTile.Bench.MoeReduceAR.OwnRank.scaledLaunchOwnRank` | `fe65848b4c425449aad1e74d10748e7dd6a36da681edcea44a9677afd58d7115` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.scaledSourceLaunchOwnRank` | `6ab2b2a48e88193ac516205769015169c583683ff1bdb09681f32e7cb6b79aa1` |
| `VeriTile.Bench.MoeReduceAR.OwnRank.unifiedLaunchOwnRank` | `5cf7e5eb459101ee5ffe80efb0c71f059e3901f062ad64a92d304dcebc3e7ea5` |

## Proposed signing rows

All rows below are proposals only. At base `5a79ca45e`, `documents/dist/FrozenStatements.tsv` has `324` lines (`316` rows), `documents/dist/SourceTrustPrints.tsv` has `124` lines ending at ID `324`, and `documents/dist/FrozenWitnesses.tsv` has `321` lines. Under the coordinator signing order (`#1811` at `325–329`, D4 `#1891` at `330–332`, T07 `#1896` at `333–336`, D5 `#1903` at `337–347`), the proposed rows for this package are **`337–347`** (shift down accordingly if `#1811` signs fewer rows). Replace `<date>` with the approval date.

**`documents/dist/FrozenStatements.tsv`** — append eleven tab-separated rows (proposed lines `337–347` at base `5a79ca45e`, after `#1811` `325–329`, D4 `#1891` `330–332`, and T07 `#1896` `333–336`):

```text
VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_implements_all	bench.dist.moe.moe_reduce_ar.Proofs.OwnRank	4d6b3c8c9d35545a78aac7565a3076b63e7f39378258770e8fee9b8f0afd2bdf	<date>, #1794 (list 39 item 10(i)), D5 moe_reduce_ar unified compiled ownRank companion sitting beside unchanged signed .global row 228 (UnifiedCompiled.unified_implements_all): unifiedLaunchOwnRank sets reach := .ownRank with all other launch fields definitionally identical to UnifiedCompiled.unifiedLaunch; same compiled repaired producer/consumer bodies, UnifiedValidInit, unifiedPost, and model limits as row 228; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_completes	bench.dist.moe.moe_reduce_ar.Proofs.OwnRank	7dfc7231e5b17422708b651ea1311bca652034efc3c04faaa0c4a12e781855e9	<date>, #1794 (list 39 item 10(i)), D5 moe_reduce_ar unified compiled ownRank companion sitting beside unchanged signed .global row 229 (UnifiedCompiled.unified_completes): race-free completed run exists for unifiedLaunchOwnRank (reach := .ownRank) with same premises and limits as row 229; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_can_complete_from_every_prefix	bench.dist.moe.moe_reduce_ar.Proofs.OwnRank	c5e28605fb1346db74b3acdfa3cee55818d591a2ff1384bb49e571d9f889572f	<date>, #1794 (list 39 item 10(i)), D5 moe_reduce_ar unified compiled ownRank companion sitting beside unchanged signed .global row 230 (UnifiedCompiled.unified_can_complete_from_every_prefix): every reachable prefix can complete for unifiedLaunchOwnRank (reach := .ownRank) with same premises and limits as row 230; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_implements_all	bench.dist.moe.moe_reduce_ar.Proofs.OwnRank	0350b17018f48d82b14b8e939d3332be06c0b302fe78cf0ea8ad241d023ad374	<date>, #1794 (list 39 item 10(i)), D5 moe_reduce_ar scaled compiled consumer ownRank companion sitting beside unchanged signed .global row 231 (ScaledConsumer.scaled_implements_all): scaledLaunchOwnRank sets reach := .ownRank with all other launch fields definitionally identical to ScaledConsumer.scaledLaunch; same P >= 1, N_CHUNKS in {1, 2}, ScaledValidInit, scaledPost, and model limits as row 231; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_completes	bench.dist.moe.moe_reduce_ar.Proofs.OwnRank	501364332b1c34b95904a12c2f32c9a405cff5669340989c6b13024fc6a092a9	<date>, #1794 (list 39 item 10(i)), D5 moe_reduce_ar scaled compiled consumer ownRank companion sitting beside unchanged signed .global row 232 (ScaledConsumer.scaled_completes): race-free completed run exists for scaledLaunchOwnRank (reach := .ownRank) with same premises and limits as row 232; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_can_complete_from_every_prefix	bench.dist.moe.moe_reduce_ar.Proofs.OwnRank	5c13bffce32dcfb72c293b1cb3b3d21dccb82550be118299af1b7925e8dba84a	<date>, #1794 (list 39 item 10(i)), D5 moe_reduce_ar scaled compiled consumer ownRank companion sitting beside unchanged signed .global row 233 (ScaledConsumer.scaled_can_complete_from_every_prefix): every reachable prefix can complete for scaledLaunchOwnRank (reach := .ownRank) with same premises and limits as row 233; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_drf	bench.dist.moe.moe_reduce_ar.Proofs.OwnRank	56d35330a79425d1777271121cf8fd8c5d05dcc9247b3bcd15b6d261a19ef850	<date>, #1794 (list 39 item 10(i)), D5 moe_reduce_ar raw agentProgram scaled consumer ownRank companion sitting beside unchanged signed .global row 234 (ScaledRawTransfer.scaledSource_drf): scaledSourceLaunchOwnRank sets reach := .ownRank with all other launch fields definitionally identical to ScaledRawTransfer.scaledSourceLaunch; same hw, ScaledValidInit, and raw-launch limits as row 234; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_no_fault	bench.dist.moe.moe_reduce_ar.Proofs.OwnRank	3674dd2a31887f000c485c927d7e1b88c5cfdcef4f625e057e42306ea6c50b9c	<date>, #1794 (list 39 item 10(i)), D5 moe_reduce_ar raw agentProgram scaled consumer ownRank companion sitting beside unchanged signed .global row 235 (ScaledRawTransfer.scaledSource_no_fault): no Fault on any reachable prefix of scaledSourceLaunchOwnRank (reach := .ownRank) with same premises and limits as row 235; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_can_complete_from_every_prefix	bench.dist.moe.moe_reduce_ar.Proofs.OwnRank	8a2717c87f8697869ddb627066d062052a35461fb8947505c4f40249d8b8a2fa	<date>, #1794 (list 39 item 10(i)), D5 moe_reduce_ar raw agentProgram scaled consumer ownRank companion sitting beside unchanged signed .global row 236 (ScaledRawTransfer.scaledSource_can_complete_from_every_prefix): every reachable prefix can complete for scaledSourceLaunchOwnRank (reach := .ownRank) with same premises and limits as row 236; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_completes	bench.dist.moe.moe_reduce_ar.Proofs.OwnRank	31be043e6f6549385c0b09ef020b7515397ed5efec0eadc82ef2a2aa53bf7d74	<date>, #1794 (list 39 item 10(i)), D5 moe_reduce_ar raw agentProgram scaled consumer ownRank companion sitting beside unchanged signed .global row 237 (ScaledRawTransfer.scaledSource_completes): race-free completed run exists for scaledSourceLaunchOwnRank (reach := .ownRank) with same premises and limits as row 237; #print_trust_assumptions: none
VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_post	bench.dist.moe.moe_reduce_ar.Proofs.OwnRank	e4749064a70d47714f007bcfb55335be8b72dc7156c6f578c061ff1b2b4b76d9	<date>, #1794 (list 39 item 10(i)), D5 moe_reduce_ar raw agentProgram scaled consumer ownRank companion sitting beside unchanged signed .global row 238 (ScaledRawTransfer.scaledSource_post): scaledPost holds on every completed run of scaledSourceLaunchOwnRank (reach := .ownRank) with same premises and limits as row 238; #print_trust_assumptions: none
```

**`documents/dist/FrozenDefinitions.tsv`** — add three pairs (leaving all `1,642` shared entries unchanged):

```text
VeriTile.Bench.MoeReduceAR.OwnRank.scaledLaunchOwnRank	fe65848b4c425449aad1e74d10748e7dd6a36da681edcea44a9677afd58d7115
VeriTile.Bench.MoeReduceAR.OwnRank.scaledSourceLaunchOwnRank	6ab2b2a48e88193ac516205769015169c583683ff1bdb09681f32e7cb6b79aa1
VeriTile.Bench.MoeReduceAR.OwnRank.unifiedLaunchOwnRank	5cf7e5eb459101ee5ffe80efb0c71f059e3901f062ad64a92d304dcebc3e7ea5
```

**`documents/dist/FrozenWitnesses.tsv`** — append eleven rows:

```text
VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_implements_all	VeriTile.Tests.D5OwnRank.d5_unified_ownRank_all	tests.lean.dist.D5OwnRank	Unified D5 ownRank companion launch (reach = .ownRank, both persistent variants) on putCellWrites and concrete uniSampleInit (gemm_counter, gemm_done_flag, topk_done_flag zero; sentinel 73): SoundLaunch, DRF, ImplementsAll against unifiedPost, Completes, CanCompleteFromEveryPrefix; d5_unified_ownRank_completed_readback exhibits a race-free completed run with outputs 9 and 19 on both ranks, reduce cells 4, 7, 5, 12, counter 0, gemm_done_flag 1, and sentinel 73.
VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_completes	VeriTile.Tests.D5OwnRank.d5_unified_ownRank_all	tests.lean.dist.D5OwnRank	Unified D5 ownRank companion launch (reach = .ownRank, both persistent variants) on putCellWrites and concrete uniSampleInit: race-free completed run exists (paired with d5_unified_ownRank_completed_readback).
VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_can_complete_from_every_prefix	VeriTile.Tests.D5OwnRank.d5_unified_ownRank_all	tests.lean.dist.D5OwnRank	Unified D5 ownRank companion launch (reach = .ownRank, both persistent variants) on putCellWrites and concrete uniSampleInit: every reachable prefix admits a completing continuation.
VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_implements_all	VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_ownRank_all	tests.lean.dist.D5OwnRank	Scaled compiled D5 consumer ownRank companion launch (reach = .ownRank, P = 32, N_CHUNKS = 2, N = 64, N_per_chunk = 32) on putCellWrites and concrete sm32C2Init (inp r k c = 2*(r+1)*(k+1)+c, sentinel 89): SoundLaunch, DRF, ImplementsAll against scaledPost, Completes, CanCompleteFromEveryPrefix; d5_commSM32_2chunk_ownRank_completed_readback exhibits a race-free completed run with columns 0, 31, 32, 63 = 18, 142, 146, 270 and sentinel 89.
VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_completes	VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_ownRank_all	tests.lean.dist.D5OwnRank	Scaled compiled D5 consumer ownRank companion launch (reach = .ownRank, P = 32, N_CHUNKS = 2) on putCellWrites and concrete sm32C2Init: race-free completed run exists (paired with d5_commSM32_2chunk_ownRank_completed_readback).
VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_can_complete_from_every_prefix	VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_ownRank_all	tests.lean.dist.D5OwnRank	Scaled compiled D5 consumer ownRank companion launch (reach = .ownRank, P = 32, N_CHUNKS = 2) on putCellWrites and concrete sm32C2Init: every reachable prefix admits a completing continuation.
VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_drf	VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_source_ownRank_all	tests.lean.dist.D5OwnRank	Raw agentProgram scaled D5 consumer ownRank companion launch (reach = .ownRank, P = 32, N_CHUNKS = 2) on putCellWrites (hw by rfl) and concrete sm32C2Init: DRF, no Fault, CanCompleteFromEveryPrefix, Completes, and scaledPost; d5_commSM32_2chunk_source_ownRank_completed_readback exhibits a race-free completed run with columns 0, 31, 32, 63 = 18, 142, 146, 270 and sentinel 89.
VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_no_fault	VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_source_ownRank_all	tests.lean.dist.D5OwnRank	Raw agentProgram scaled D5 consumer ownRank companion launch (reach = .ownRank, P = 32, N_CHUNKS = 2) on putCellWrites (hw by rfl) and concrete sm32C2Init: no Fault on any reachable prefix.
VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_can_complete_from_every_prefix	VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_source_ownRank_all	tests.lean.dist.D5OwnRank	Raw agentProgram scaled D5 consumer ownRank companion launch (reach = .ownRank, P = 32, N_CHUNKS = 2) on putCellWrites (hw by rfl) and concrete sm32C2Init: every reachable prefix admits a completing continuation.
VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_completes	VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_source_ownRank_all	tests.lean.dist.D5OwnRank	Raw agentProgram scaled D5 consumer ownRank companion launch (reach = .ownRank, P = 32, N_CHUNKS = 2) on putCellWrites (hw by rfl) and concrete sm32C2Init: race-free completed run exists (paired with d5_commSM32_2chunk_source_ownRank_completed_readback).
VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_post	VeriTile.Tests.D5OwnRank.d5_commSM32_2chunk_source_ownRank_all	tests.lean.dist.D5OwnRank	Raw agentProgram scaled D5 consumer ownRank companion launch (reach = .ownRank, P = 32, N_CHUNKS = 2) on putCellWrites (hw by rfl) and concrete sm32C2Init: scaledPost holds on every completed run (paired with d5_commSM32_2chunk_source_ownRank_completed_readback reading back 18, 142, 146, 270 and sentinel 89).
```

**`documents/dist/SourceTrustPrints.tsv`** — append eleven rows (proposed IDs `337–347` at base `5a79ca45e`, after `#1811` `325–329`, D4 `#1891` `330–332`, and T07 `#1896` `333–336`; shift down if `#1811` signs fewer rows):

```text
337	VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_implements_all	none
338	VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_completes	none
339	VeriTile.Bench.MoeReduceAR.OwnRank.unified_ownRank_can_complete_from_every_prefix	none
340	VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_implements_all	none
341	VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_completes	none
342	VeriTile.Bench.MoeReduceAR.OwnRank.scaled_ownRank_can_complete_from_every_prefix	none
343	VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_drf	none
344	VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_no_fault	none
345	VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_can_complete_from_every_prefix	none
346	VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_completes	none
347	VeriTile.Bench.MoeReduceAR.OwnRank.scaledSource_ownRank_post	none
```

**`documents/dist/SourceTrust.tsv` & `scripts/check_source_trust.py`** — at signing, update D5's `signed_ids` field (line 28) from `228-238,311-314` to `228-238,311-314,337-347` (shifting down if `#1811` signs fewer rows), keep all existing D5 source conditions unchanged, synchronize the client count in `scripts/check_source_trust.py`, and regenerate `documents/generated/SourceTrust.md`.

**Users.** Only the public client `tests/lean/dist/D5OwnRank.lean` uses these eleven candidates. No downstream theorem uses them.

This draft package requests eleven companion statements sitting **beside** signed `.global` rows `228–238`. It records no signature and updates no frozen table or ML1 allowlist.
