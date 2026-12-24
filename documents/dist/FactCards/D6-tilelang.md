# D6 (TileLang / TileScale) — `allgather_group_gemm`

Ledger row: [`documents/TargetLedger.md#L264`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/documents/TargetLedger.md#L264-L264) (`TileScale ports of D1, D2, D3, D4, D5, D6`, status `not started (D1, D2, D3, D4, D5, D6, gemm_reducescatter: evidence only)`). Port/proof tickets: [#288](https://github.com/VeriInfra-Lab/VeriTile-2/issues/288), [#289](https://github.com/VeriInfra-Lab/VeriTile-2/issues/289).

## 1. Source file(s) and kernel lines (pinned source)

- Upstream status: no `allgather_group_gemm` file exists in pinned `tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`; recorded as a source-evidence gap in [`documents/dist/TileScaleSubset.md#L119-L132`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/documents/dist/TileScaleSubset.md#L119-L132) and [`bench/tilelang/moe/allgather_group_gemm/REPORT.md#L3-L4`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/tilelang/moe/allgather_group_gemm/REPORT.md#L3-L4).
- Authored TileScale port source: [`bench/tilelang/moe/allgather_group_gemm/allgather_group_gemm.py#L1-L24`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/tilelang/moe/allgather_group_gemm/allgather_group_gemm.py#L1-L24) (targeting TileScale API pin `71e71457d40ed6e6a2dad297936bfdbff21d104b`).
- Kernel factory `allgather_group_gemm` (`@T.prim_func def main`): [`bench/tilelang/moe/allgather_group_gemm/allgather_group_gemm.py#L5-L24`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/tilelang/moe/allgather_group_gemm/allgather_group_gemm.py#L5-L24) (`main`: [`#L6-L22`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/tilelang/moe/allgather_group_gemm/allgather_group_gemm.py#L6-L22)).
- Source-correspondence checker: [`bench/tilelang/moe/allgather_group_gemm/check_sources.py#L1-L30`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/tilelang/moe/allgather_group_gemm/check_sources.py#L1-L30).

## 2. Model

- Verbatim `tilescale { ... }` quotation `groupGemm` (`groupGemm.noncoherentLoadsAccepted` checked by `#guard`): [`bench/tilelang/moe/allgather_group_gemm/Kernels.lean#L8-L32`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/tilelang/moe/allgather_group_gemm/Kernels.lean#L8-L32).
- Hand-written CTA-level S4 two-rank fixture transcription (`Phase`, `segment`, `launch`, `executable`, `initial`, `runFixture`, `expected`; `reach := .global`): [`bench/tilelang/moe/allgather_group_gemm/Kernels.lean#L52-L137`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/tilelang/moe/allgather_group_gemm/Kernels.lean#L52-L137).
- Common fixture state `common` pairing the TileScale operands (`X`, `W`) with D6 consumer operands (`a`, `b`, routing tables): [`bench/tilelang/moe/allgather_group_gemm_proof/Correct.lean#L18-L28`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/tilelang/moe/allgather_group_gemm_proof/Correct.lean#L18-L28).

## 3. Theorem(s)

- **Signed `FrozenStatements.tsv` rows for the TileScale counterpart:** `0` rows in [`documents/dist/FrozenStatements.tsv`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/documents/dist/FrozenStatements.tsv#L1-L452).
- **Signed Triton-distributed / equivalence rows imported by the cross-front-end equivalence proof:**
  - Row `239`: `VeriTile.Bench.MoeAGGroupGemm.Consumer.consumer_launch`, module `bench.dist.moe.allgather_group_gemm.Proofs.Launch`, hash prefix `c0e4bc3401dd` ([`documents/dist/FrozenStatements.tsv#L239`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/documents/dist/FrozenStatements.tsv#L239-L239)).
  - Row `98`: `VeriTile.Equiv.DistEquiv`, module `VeriTile.Equiv.Judgment`, hash prefix `544ad76b275f` ([`documents/dist/FrozenStatements.tsv#L98`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/documents/dist/FrozenStatements.tsv#L98-L98)).
- **Unsigned gate-checked TileScale theorems cited by [`documents/TargetLedger.md#L264`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/documents/TargetLedger.md#L264-L264) and [`bench/equiv/moe_allgather_group_gemm/REPORT.md#L18-L25`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/equiv/moe_allgather_group_gemm/REPORT.md#L18-L25):**
  - `table`, `launch_correct`, `early_read`: [`bench/tilelang/moe/allgather_group_gemm_proof/Correct.lean#L43-L67`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/tilelang/moe/allgather_group_gemm_proof/Correct.lean#L43-L67).
  - `tile_meets_spec`, `rank_equiv`, `missing_wait_not_equiv`: [`bench/equiv/moe_allgather_group_gemm/Equiv.lean#L120-L157`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/equiv/moe_allgather_group_gemm/Equiv.lean#L120-L157).

## 4. Premises

The TileScale counterpart has `0` signed statements in [`documents/dist/FrozenStatements.tsv`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/documents/dist/FrozenStatements.tsv#L1-L452). Verbatim premises of the main unsigned TileScale fixture and cross-front-end equivalence theorems:

From [`bench/tilelang/moe/allgather_group_gemm_proof/Correct.lean#L48-L51`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/tilelang/moe/allgather_group_gemm_proof/Correct.lean#L48-L51) (`launch_correct`, zero binders on concrete fixture `common`):

```lean
theorem launch_correct :
    (∃ cs f, Run (launch true false) ((launch true false).initial common) cs f ∧ Complete f) ∧
    ∀ cs f, Run (launch true false) ((launch true false).initial common) cs f →
      Complete f → observe outputs f = expected := by
```

From [`bench/equiv/moe_allgather_group_gemm/Equiv.lean#L120-L122`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/equiv/moe_allgather_group_gemm/Equiv.lean#L120-L122) (`tile_meets_spec`):

```lean
theorem tile_meets_spec {cs f}
    (run : Run (launch Bool.true Bool.false) ((launch Bool.true Bool.false).initial common) cs f)
    (fin : Complete f) (r t : Fin 2) :
```

From [`bench/equiv/moe_allgather_group_gemm/Equiv.lean#L137-L138`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/equiv/moe_allgather_group_gemm/Equiv.lean#L137-L138) (`rank_equiv`):

```lean
theorem rank_equiv (r : Fin 2) (gsrc : Assumption.d6_fixed_allgather_gathered) :
    DistEquiv (d6Launch r) (launch Bool.true Bool.false) common (readRank r) := by
```

## 5. Assumptions it depends on

- **`#print_trust_assumptions` calls in Lean source:** [`bench/tilelang/moe/allgather_group_gemm_proof/Correct.lean#L71-L72`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/tilelang/moe/allgather_group_gemm_proof/Correct.lean#L71-L72) and [`bench/equiv/moe_allgather_group_gemm/Equiv.lean#L160-L164`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/equiv/moe_allgather_group_gemm/Equiv.lean#L160-L164) (not wrapped in `#guard_msgs`).
- **Recorded `#print_trust_assumptions` outputs** (coordinator review on [#2291](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2291) and [`bench/equiv/moe_allgather_group_gemm/REPORT.md#L26-L30`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/bench/equiv/moe_allgather_group_gemm/REPORT.md#L26-L30)):
  - `launch_correct`, `early_read`, `tile_meets_spec`: `none`.
  - `rank_equiv`, `missing_wait_not_equiv`: `d6_fixed_allgather_gathered` — registered as `A20` ([`documents/dist/PrimitiveSources.md#L2362`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/documents/dist/PrimitiveSources.md#L2362-L2362), inherited from signed D6 `consumer_launch` row `239`).

- **`SourceTrust` `in_text_only` (`decision:`/`record:`/`model:`) for row `D6`** ([`documents/dist/SourceTrust.tsv#L29`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/e9b742563e778a60bbfc1fe6cd800d6155a0838d/documents/dist/SourceTrust.tsv#L29-L29)): `decision:D8`.

## 6. Limits rows

From the [#1](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1) limits register:

- **TileScale-named row:** `DL-40` (`Rows`: `L1, TileScale ports` — one TileScale multi-GPU row proved on an abstract model (the D6 port, hand-written model); none in TileLang).
- **D6-named rows in `#1`:** `DL-04` (`D4–D6`), `DL-13` (`D2–D6`), `DL-14`, `DL-18` (`A20`), `DL-30` (`D1–D6`), `DL-32`, `DL-51` (`D1–D6`), `DL-71`.
- **All-rows / payload-rows in `#1`:** `DL-01`, `DL-06`, `DL-25`, `DL-27`, `DL-35`, `DL-36`, `DL-42`, `DL-43`, `DL-45`, `DL-52`, `DL-62`, `DL-65`.
- **Additional covering `DL-` rows in `#1`:** `DL-44` (counter/signal words unbounded), `DL-56` (all signed rows), `DL-57` (ledger; card cites `TargetLedger.md`), `DL-58` (all findings (`D6` carries a model counterexample in `TargetLedger.md`)), `DL-76` (per-row refusal check in [`RefusalCoverage.md#L52`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/e9b742563e778a60bbfc1fe6cd800d6155a0838d/documents/dist/RefusalCoverage.md#L52-L52)).
- **FP rows in `#1`:** none — under the tier-A rule, no `FP-01`–`FP-21` row in [`#1`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1) names `D6` or its model file (floating-point payload boundaries are carried by `DL-36` and `DL-65`).

## 7. GPU status

- Coordinator 26-row table ([#1 comment `7900797294`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/1#issuecomment-7900797294)) covers the Triton-distributed main-result rows; TileScale MoE GPU comparison is tracked under [#197](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197) and [#297](https://github.com/VeriInfra-Lab/VeriTile-2/issues/297).
- **TileScale batch `ks-ag-group-gemm-002`** ([`experiments/interp_gpu/batches/ks-ag-group-gemm-002/README.md#L1-L32`](https://github.com/VeriInfra-Lab/VeriTile-2/blob/004b9608ea6d85d766502beb29d1753d6c237ecd/experiments/interp_gpu/batches/ks-ag-group-gemm-002/README.md#L1-L32)), request ticket [#2394](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2394) (closed; supersedes [#2360](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2360) `ks-ag-group-gemm-001`; source commit `26a5ec9a37f30f1107d521c49575174cadafba08`, `gpu-results` commit `75bc47fbd26c2cb583632fd2c0e03e9c8eff8fa9`):
  - Judged PASS / `agree` on 5/5 entries ([comment `7882427171`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/2394#issuecomment-7882427171)):
    - `ag_group_gemm/fixture`: `pass`, 0 mismatches, stable, `agree` (`Y` = `[7,10]` / `[12,19]`).
    - `ag_group_gemm/normal`: `pass`, 0 mismatches, stable, `agree`.
    - `ag_group_gemm/boundary`: `pass`, 0 mismatches, stable, `agree`.
    - `ag_group_gemm/negative_swap_experts`: `pass`, 0 mismatches, stable, `agree` (`[4,17]` / `[9,26]`).
    - `ag_group_gemm/negative_drop_wait`: `expected_negative_trigger` (1 stale read over 5 repeats, flaky), `agree`.
- **Follow-up tickets:** none for D6 `allgather_group_gemm` (see [#197 comment `7903776612`](https://github.com/VeriInfra-Lab/VeriTile-2/issues/197#issuecomment-7903776612)).
