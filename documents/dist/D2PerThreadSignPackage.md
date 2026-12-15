# D2 per-thread launch · one proposed signature

## For the owner <!-- 要你看的地方 -->

1. [List 38, item 3](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1702#issuecomment-7732552128) selected DL-31 option 1. The decision requested here is whether to sign **one additional theorem**, `VeriTile.Bench.AllToAllVdev2DOffset.PerThreadHeadline.perThread_headline`. The theorem is unsigned. Evidence revision [`c6f9d868c`](https://github.com/VeriInfra-Lab/VeriTile-2/commit/c6f9d868cab2f7952e56b11a1c316b97641546c8) includes [#1762](https://github.com/VeriInfra-Lab/VeriTile-2/pull/1762).
2. Each of two ranks has two CTAs. CTA 0 uses a distinct agent for each of its `T ≥ 2` threads in both K11 calls and the exchange. The scan remains one abstract segment. The result is about the repaired V1 launch model, with flat `MAJOR_ALIGN ≤ 1` and input offsets supplied. There is no refinement proof to source or between the two launch models.
3. The public client exhibits a completed run for each of three instances. One moves a receive cell from 0 to 126. Changing one thread's write set produces a reachable same-CTA race on the same initial state for which the original is race-free. These controls remain unsigned.
4. The two existing D2 signatures remain intact. Only after signature should the D2 ledger row lead with this theorem and retire the collapsed-thread limitation for the exchange and K11 calls. All other limits below remain.

## Exact candidate

Module `bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadHeadline`, namespace `VeriTile.Bench.AllToAllVdev2DOffset.PerThreadHeadline`. The following declaration is verbatim from `bench/dist/moe/all_to_all_vdev_2d_offset/Proofs/PerThreadHeadline.lean:1126–1133`. File stems in the model discussion refer to that directory.

```lean
theorem perThread_headline (T : Nat) (hT : 2 ≤ T) (P : Params) (reach : ShmemReach) (w : CellWrites) :
    Headline P (perThreadComp T hT P) reach w := by
  intro init hpre
  have hb := perThread_behaves T hT P reach w
  exact ⟨⟨⟨d2_sound P (perThreadComp T hT P) (perThread_sound T hT P) reach w,
        d2_drf hb init hpre, d2_noFault hb init hpre⟩,
      fun sched f run hc => perThread_final_post hpre run hc⟩,
    d2_completes hb init hpre, d2_canComplete hb init hpre, perThread_dataContract hpre⟩
```

The conclusion unfolds as follows in `LaunchModel.lean:558–563`.

```lean
def Headline (P : Params) (m : Meta) (reach : ShmemReach) (w : CellWrites) : Prop :=
  ∀ init, D2Pre P init →
    ImplementsAll (d2Launch P m reach w) init (Postcondition P init) ∧
    Completes (d2Launch P m reach w) init ∧
    CanCompleteFromEveryPrefix (d2Launch P m reach w) init ∧
    DataContract (d2Launch P m reach w) P init
```

### Domain and guarantees

- **Inputs.** `Params` gives any natural number of experts per rank, either route and two natural-valued input tables. For both ranks and every index, `D2Pre` requires the supplied split counts and input offsets in memory, a zero signal pad and zero CTA 0 shared handoff words (`LaunchModel.lean:488–492`). The proof covers every `ShmemReach`. Every `CellWrites` must implement read-after-write, preserve other cells and agent-local state, and commute on distinct cells (`VeriTile/Dist/Exec.lean:43–48`).
- **Safety and final memory.** `ImplementsAll` gives launch soundness, race freedom and absence of faults. Every completed run delivers the specified send cells and satisfies S7 `AllToAllV` for every expert and decoding. The final split counts are the exchanged counts. Both offset tables hold the flat exclusive scan after writeback. Cells outside `WrittenCell` retain their initial values (`LaunchModel.lean:494–529`).
- **Progress.** There exists a completing race-free schedule. Every reachable finite prefix has a completing continuation. These statements leave open whether an arbitrary scheduler terminates (`VeriTile/Dist/Judgment.lean:103–110`).
- **Intermediate tables.** In every run, each component write to a rank's global cell happens before CTA 0's first grid arrival on that rank for that cell, whenever that arrival occurs. At the prefix ending at that arrival, the tables satisfy `TablesOk`. The source offsets there are the original routed input offsets. The postcondition describes the later writeback (`LaunchModel.lean:508–515`, `LaunchModel.lean:531–554`).

### Proof dependencies and source boundary

`PerThreadModel.lean` partitions exchange indices by `idx % T = t`. Three A14 entry/exit rounds connect the K11, exchange and second K11 regions to CTA 0. In each K11 call the first two threads publish and consume flags with system-scope CAS, and all T threads participate in the closing barrier. There is no assumed serial order between those threads. `PerThreadBehaves.lean` proves `perThread_behaves`, including internal race freedom and ordering before arrival. The fixed-part lemmas supply launch safety and completion. `perThread_final_post` and `perThread_dataContract` prove the memory and arrival claims directly.

The following limits are part of the proposed reading.

- The flat scan is `Collapsed.scanSeg`. The separately signed compiled scan has its own initial-table and A16 oracle premises. This launch does not connect that execution to the exchange. No claim covers the aligned branch, derived input offsets, V2, a different rank count or a different number of CTAs.
- The fixed part reads intended tables from the parameters, uses single-cell token rows and separate table regions, and omits writeback dtype conversion. It does not establish byte layout, finite-width arithmetic or a compiled source execution.
- In the repaired cw model each issuing CTA agent waits for its own gets before the grid barrier and writeback (`LaunchModel.lean:175–185`, `quiet_pinned`). This quiet appears only in the model. The pinned and cw V1 sources lack it. D7 limits quiet to the issuer. The result does not extend that scope to another thread.
- Source interpretation still depends on the K11 platform conditions A1(b), A3, A8, D5 and D8, the cooperative grid barrier A9, the SIMT handoff A14 and the get interpretation D4 (`documents/dist/SourceTrust.tsv:25`). A trust print of `none` concerns registered Lean premises only. It cannot certify these source assumptions.
- `FinalMemory.headline` and `ScanLanes.v1_executed_scan_allToAllV` (`documents/dist/FrozenStatements.tsv:247–248`) retain their original scope. K6's representative issuer and D4's whole-CTA agent (A13) are unaffected. #1703 remains separate.

## Non-vacuity through the public client

`tests/lean/dist/D2PerThread.lean:41–118` uses public exports. All three witnesses quantify over `w : CellWrites` at `.global`. The instance `VeriTile.Tests.D2ExchangeRace.writes` implements the port with `DistState.putCell`.

| Client theorem in `VeriTile.Tests.D2PerThread` | Instance | Facts proved |
|---|---|---|
| `p1_t2_witness` | P1, T = 2, one expert per rank, `rankInRow = false`, all counts 1 and input offsets 0 | An initial state satisfying `D2Pre`, a run to completion, no race and the full postcondition. |
| `p1_t4_witness` | Same P1, T = 4 | The same existential facts with four participants. Two threads on each rank have no exchange indices but still participate in the K11 barriers. |
| `p2_t4_real` | P2, T = 4, two experts per rank, `rankInRow = true`, counts `s + 2*j + 1`, offsets `10*s + 3*j` | A completed race-free run from `initX P2 σ₀`. Task 3 sends rank 1's row 19 to rank 1's row 18. The receive cell changes from 0 to `100*1 + 19 + 7 = 126`. After writeback `source_offset[1][3] = 18`. |

For P1, `FixedPartWitness.d2Pre_sat` supplies an admissible start and the two P1 helper theorems specialize the candidate. For P2, `initX_pre` proves the precondition. The proof calls `headline_all`, which directly calls the candidate, then uses delivery and the final table equality. The displayed P2 cell is a same-rank transfer. The proposed witness for later registration is `VeriTile.Tests.D2PerThread.p2_t4_real` in `tests.lean.dist.D2PerThread`.

## Same-CTA negative and its mutation

The prior `neg_noExitJoin` and `neg_noK11Wait` controls refute the ordering clause of `Meta.Behaves` by exhibiting late exchange writes. Neither proof exhibits a data race. The public client in #1762 adds a separate check in `tests/lean/dist/D2ExchangeRace.lean`.

1. On P1, T = 2, `partition` proves that rank 1, CTA 0, thread 0 writes `outSplitsCell 0 1` and thread 1 does not. The changed launch adds this cell to thread 1's exchange destinations. K11 and all handoff events are retained.
2. Both ranks finish the first K11 round. Both rank 1 threads pass their exchange entry waits. Their adjacent plain copy segments write the same rank 0 cell under distinct owners without a happens-before edge. From **every** admissible P1 start, `race_prefix` produces a reachable prefix with `DataRace`. A prefix suffices because DRF ranges over all runs.
3. `overlap_not_drf` supplies a single admissible initial state, `¬ DRF` for the modified launch and `DRF` for the original on that state, for every reach and write port. `concrete` fixes `.ownRank` and `writes`.
4. **Mutation of the test.** Reinserting a destination already owned by thread 1 restores the partition. The proof must then fail at the missing second write. The [original receipt](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1702#issuecomment-7728049066) records exit 1 for that mutation and exit 0 for the intact client at `afbdf3bcc`.

The integrated replay built both clients successfully (exit 0). In a temporary copy of `D2ExchangeRace.lean`, replacing only the inserted address in `extra` with `outSplitsCell 1 1` and adding a proof of `extra = exWThread 2 P1 1 1` restored the original destinations. That equality passed. Lean exited 1 at the call to `adjacent_write_race`, where the proof could no longer supply `outSplitsCell 0 1 ∈ extra`. There was no change to the committed test.

## Verification record

The two public clients are registered together in both Lake profiles and in `scripts/local_gate.sh`. The candidate and clients use `#axiomsClean` and `#print_trust_assumptions`. These trust prints are unguarded by `#guard_msgs`, so retain the observed output independently.

On the evidence revision the following checks exited 0.

- `lake build tests.lean.dist.D2PerThread tests.lean.dist.D2ExchangeRace` built both registered clients. A separate Lean client applied `#check` to each of the three witnesses at `writes`.
- `python3 -B scripts/check_test_sorry.py --compiled tests.lean.dist.D2ExchangeRace tests.lean.dist.D2PerThread` found zero test axiom declarations and no inherited proof holes. The source audit and both dependency profile tests passed.
- The following output is from a separate `lake env lean` probe importing `tests.lean.dist.D2ExchangeRace`. It ran `#print axioms` and `#print_trust_assumptions` on each declaration in order, opening the candidate namespace and the two test namespaces.

```text
'VeriTile.Bench.AllToAllVdev2DOffset.PerThreadHeadline.perThread_headline' depends on axioms: [propext,
 Classical.choice,
 Quot.sound]
Trust assumptions used by perThread_headline:
  none
'VeriTile.Tests.D2PerThread.p1_t2_witness' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by p1_t2_witness:
  none
'VeriTile.Tests.D2PerThread.p1_t4_witness' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by p1_t4_witness:
  none
'VeriTile.Tests.D2PerThread.p2_t4_real' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by p2_t4_real:
  none
'VeriTile.Tests.D2ExchangeRace.partition' depends on axioms: [propext, Quot.sound]
Trust assumptions used by partition:
  none
'VeriTile.Tests.D2ExchangeRace.race_prefix' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by race_prefix:
  none
'VeriTile.Tests.D2ExchangeRace.overlap_not_drf' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by overlap_not_drf:
  none
'VeriTile.Tests.D2ExchangeRace.concrete' depends on axioms: [propext, Classical.choice, Quot.sound]
Trust assumptions used by concrete:
  none
```

The author ran targeted checks. The coordinator owns the full gate and the signature review. No device run was part of these checks.

## Proposed frozen closure

The proposed statement fingerprint is `c479cd796cd49eeb59779486be70aff67bd5e6e9a8aa6210a51c5b5cdbeba696`. The read-only `elaborate` helper of `scripts/check_frozen_statements.py` elaborated just this name in its declaring module, with one worker. It checked the module outputs against their recorded traces. The command exited 0. For reproduction from the repository root at the evidence revision, use `PYTHONPATH=scripts python3 -B` with this input.

```python
import check_frozen_statements as f

name = "VeriTile.Bench.AllToAllVdev2DOffset.PerThreadHeadline.perThread_headline"
module = "bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadHeadline"
old = dict(f.read(f.DEFINITIONS, f.DEFINITION_HEADER)[1].values())
rows, deps, _ = f.elaborate([(name, module, "", "")], jobs=1)
assert all(old[n] == deps[n] for n in old.keys() & deps.keys())
print(rows[name], len(deps))
for n in sorted(deps.keys() - old.keys()):
    print(n, deps[n])
```

Of 516 reachable definitions, 496 already have identical fingerprints and 20 would be newly covered. All 20 are in `VeriTile.Bench.AllToAllVdev2DOffset.PerThreadModel`. The independent `python3 -B scripts/check_frozen_base.py --main fork/main` comparison exited 0 with 284 signed statements and 4,869 recorded definitions. This inventory is relative to those tables. It may shrink if another signature lands first.

| Definition within that namespace | Proposed SHA-256 |
| --- | --- |
| `conE_thr` | `4a87f538d678ab0d4167a61b11a458c412d1bf455c340b2cc6c67e3f81f227fd` |
| `conS_thr` | `63deab0671c1e1159568d30b6d95fe0eda90d02b0b122e84370ff7eee3b035d3` |
| `copyMemAgent` | `556562a910a91c8866dbe1367a9f7ac699500f396dad1f569b9a6e45eb92c646` |
| `copySegThread` | `a328a3311df7e3bed30bf709fab6e79ea57f9fce2f89de8225a1739bc380e8a4` |
| `cta0Cta` | `9d131080bd102a579b5ad59265a16248992b72e51d83120a6162a9339b96bef5` |
| `ctaBarBump` | `275928a664169707ad7db06011f042be41bb96aea3e6f8bba2bca65e77f43c5e` |
| `ctaBarWait` | `20d229e1915c42ce4e1a3e6495f4e54e31a2bdcb96df7a4e3cbcf572dc620f6b` |
| `ctaRoster` | `3212bcdaba4ee22a63a723a4da591826a839df0a08a9130ffdc6cd9e0275e683` |
| `exWThread` | `8ea3bdb91477775efc626bbdbff751ca8c1214e93a15ef17674f9065c73c2e51` |
| `exchThreadSeg` | `7998e1c9f0f9e432431903f72150c28d59b209d70fb293f5320b056fba16ac0a` |
| `perThreadComp` | `6f9d8369e92193960b7b6cd7e5c98e2fb70390fa83f03f1f14874e7f9534edb7` |
| `perThreadCta0` | `caa53fde01b00523448b29949e7fd532d858a130cb9c5e84da5638314a10edd0` |
| `pubE_thr` | `3dfd1bd5064425fba7c5851ed94e37f489312d41613e2bab5cd09decece1c38a` |
| `pubS_thr` | `f776f808ef136ba4dd8754f7917453c88ed085c75965ecc5804796829e8b0cac` |
| `thr` | `7faa2a58aeb87334aa4ed8dd0effbf1e9ef054d8f902c29e3449e480fd7a293b` |
| `thrOf` | `7b574483d0e949a5fa8df5f1fe3891d4f2441f7be0359c144f53074c4df1680b` |
| `threadExch` | `342f7416f6b51305937f17d77193f54cd01ccac3e15cf4a18734b0a8f1200d7d` |
| `threadK11` | `c67f2cf120a979044eef40b41f01c1a899fa098381f28f9758564d8ca9eda98c` |
| `threadPlan` | `17754e6366cee9dd0cef763ec8d7bfa77bdf1c75b035d78343d069cf93c5c0e7` |
| `threadSteps` | `672fdb08aaa0c35dd0442d611f0c40b77116f0058a465f16fee009796b1f18fa` |

This package requests one statement. It records no signature, updates no frozen table and makes no ledger change.
