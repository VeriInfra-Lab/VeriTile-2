# TileLang Fused MoE Proof Report (`#191`, `#192`)

**Status:** UNSIGNED benchmark proof (`TileLangFusedMoE`).
**Source pin:** `tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`,
`examples/fusedmoe/example_fusedmoe_tilelang.py` (Git blob `a8c78c7674b78a6589daf1c90b6c99dca4c61792`).

## 1. Scope and Module Map

The pinned TileLang Fused MoE example defines two two-stage SwiGLU kernels,
`moe_forward_tilelang_shared` and `moe_forward_tilelang_routed`. Rule T1
(`documents/TileLangSubset.md`) excludes multi-launch functions from direct single-launch
admission, so `#191` transcribes both verbatim two-launch functions alongside their exact
1-to-1 decomposition into four admitted single-launch `@T.prim_func` factories in
`bench/tilelang/fusedmoe/Kernels.lean`. Issue `#192` proves end-to-end correctness and
negative controls directly on those four quoted `Program` ASTs:

| Module | Role |
| --- | --- |
| `bench/tilelang/fusedmoe/Kernels.lean` | Verbatim two-launch roots + 4 admitted single-launch stage `Program` ASTs (`moeForwardSharedStage1Program`, `moeForwardSharedStage2Program`, `moeForwardRoutedStage1Program`, `moeForwardRoutedStage2Program`), verified against `example_fusedmoe_tilelang.py` by `check_correspondence.py --self-test --typed` and `test_fusedmoe.py`. |
| `bench/tilelang/fusedmoe/Contract.lean` | Pure mathematical SwiGLU expert specification (`siluScale`, `siluExp2`, `gateLogit`, `upLogit`, `expertStage1Spec`, `expertStage2Spec`, `swigluExpertSpec`, `sharedMoEStage1Spec`, `sharedMoEStage2Spec`, `sharedMoESpec`, `routedMoEStage1Spec`, `routedMoEStage2Spec`, `routedMoESpec`), `RoutingTable`, `ValidRouting`, constructive host routing-table builder `buildRoutingTable` + universal `buildRoutingTable_valid`, and symbolic wrong-expert negative theorems (`routedMoEStage1Spec_wrong_expert_ne`, `routedMoESpec_wrong_expert_ne`). |
| `bench/tilelang/fusedmoe/Proofs/AstExec.lean` | Deterministic AST-driven TileLang executor (`execProgramCta`, `execProgramGrid`, `execProgramGridSwizzled`, `extractProgramSwizzle`) directly interpreting `Program` AST statements through signed A5 contracts (`copyContract .triv`, `gemmContract supportConservative`, `clearContract`), A3.4-f `Expr.eval`/`Expr.step`, and `#1551` `VeriTile.TileLang.UseSwizzle` (`T.use_swizzle(10)`). |
| `bench/tilelang/fusedmoe/Proofs/Shared.lean` | Parametric per-CTA, swizzled whole-grid (`T.use_swizzle(10)`), and two-stage end-to-end correctness of `moeForwardSharedStage1Program` and `moeForwardSharedStage2Program` against `Contract.sharedMoESpec` (`sharedStage1_cta_correct`, `sharedStage2_cta_correct`, `sharedStage1_grid_swizzled_correct`, `sharedStage2_grid_swizzled_correct`, `sharedMoE_end_to_end_correct`). |
| `bench/tilelang/fusedmoe/Proofs/Routed.lean` | Parametric per-CTA, swizzled whole-grid (`T.use_swizzle(10)`), and two-stage end-to-end correctness of `moeForwardRoutedStage1Program` and `moeForwardRoutedStage2Program` against `Contract.routedMoESpec` (`routedStage1_grid_swizzled_correct`, `routedStage2_grid_swizzled_correct`, `routedMoE_end_to_end_correct`, `routedMoE_buildRoutingTable_end_to_end_correct`), plus AST-level negative controls on mutated quoted `Program`s (`moeForwardRoutedStage1WrongExpertProgram`, `moeForwardRoutedStage2WrongExpertProgram`, `moeForwardRoutedStage2UnweightedProgram`). |
| `bench/tilelang/fusedmoe/Correct.lean` | Public facade exporting all headline theorems with `#axiomsClean` and `#print_trust_assumptions: none`. |
| `bench/tilelang/fusedmoe/Check.lean` | Closed zero-binder public client (zero `open private`, zero `native_decide`, zero `sorry`/`axiom`) instantiating multi-tile Shared MoE, 3-expert padded Routed MoE (`groupSizes = [3, 0, 2]`), wrong-expert-index negative witness, and unweighted-store negative witness. |

## 2. Headline Theorems

- **Shared MoE (`Proofs/Shared.lean`):**
  - `sharedStage1_grid_swizzled_correct` / `sharedStage2_grid_swizzled_correct` / `sharedMoE_end_to_end_correct`:
    For all admitted `gridT, gridH, gridE, bt, bdh, bde > 0` within signed int32 bounds, arbitrary
    `th, ns : Nat`, and all three storage dtypes `d ∈ {fp16, bf16, fp32}` (with `fp32` accumulators),
    executing `moeForwardSharedStage1Program` then `moeForwardSharedStage2Program` directly from
    their quoted ASTs through `execProgramGridSwizzled` (`T.use_swizzle(10)`) writes
    `cellOf d (sharedMoESpec input wGate wUp wDown t h)` to every `output[t, h]` and preserves
    every global cell outside `up_logits` and `output`.
- **Routed MoE (`Proofs/Routed.lean`):**
  - `routedStage1_grid_swizzled_correct` / `routedStage2_grid_swizzled_correct` / `routedMoE_end_to_end_correct`:
    For all admitted `nExperts, gridH, gridE, bt, bdh, bde > 0`, arbitrary `groupSum : Nat`,
    arbitrary `th, ns : Nat`, storage dtype `d ∈ {fp16, bf16, fp32}`, and any `ValidRouting rt groupSum bt`
    (covering empty experts, non-multiple group sizes, partial tiles, and padding CTAs with
    `actual_rows = 0`), executing `moeForwardRoutedStage1Program` then `moeForwardRoutedStage2Program`
    directly from their quoted ASTs through `execProgramGridSwizzled` (`T.use_swizzle(10)`) writes
    `cellOf d (routedMoESpec hv input wGate wUp wDown rwgts r h)` to every `output[r, h]` for
    `r < groupSum`, preserves every cell outside `up_logits` and `output`, and preserves every
    trailing slot `output[off]` for `off ≥ groupSum * dhidden`.
  - `routedMoE_buildRoutingTable_end_to_end_correct`:
    Instantiates `routedMoE_end_to_end_correct` universally for arbitrary per-expert token counts
    `groupSizes : Fin nExperts → Nat` using the constructive table builder `Contract.buildRoutingTable`
    and `Contract.buildRoutingTable_valid`.

## 3. Negative Controls ("a wrong expert index fails")

1. **Pure specification (`Contract.lean`):**
   - `routedMoEStage1Spec_wrong_expert_ne` and `routedMoESpec_wrong_expert_ne`: prove symbolically
     that substituting a wrong expert index `gWrong` produces a strictly different output whenever
     expert `gWrong` differs from `hv.expertOfRow r` on token `r` (and `rwgts r ≠ 0` in Stage 2).
2. **Quoted TileLang AST negative controls (`Proofs/Routed.lean`):**
   - `moeForwardRoutedStage1WrongExpertProgram` (replaces `cur_group_idx` with `0` in
     `routed_expert_gate` and `routed_expert_up`), `moeForwardRoutedStage2WrongExpertProgram`
     (replaces `cur_group_idx` with `0` in `routed_expert_down`), and
     `moeForwardRoutedStage2UnweightedProgram` (omits `* routed_expert_weights[m_start + i]`) are
     executed through the exact same `execProgramGridSwizzled`.
   - `routedStage1_wrongExpert_disagrees`, `routedStage2_wrongExpert_disagrees`,
     `routedMoE_wrongExpert_end_to_end_disagrees`, and `routedStage2_unweighted_disagrees` prove
     strict cell inequality against the specification.
3. **Closed concrete witnesses (`Check.lean`, zero `open private`, zero `native_decide`):**
   - `witness_shared_moe_4x4x4` (4×4×4 multi-tile `fp16` with sentinel `Sentinel[7] = 42`).
   - `witness_routed_moe_3experts_padded` (3 experts, `groupSizes = [3, 0, 2]`, `groupSum = 5`,
     `M = 6` CTAs, `bf16`, sentinel `Sentinel[7] = 42` and trailing slot `output[20] = 99` untouched).
   - `witness_negative_wrong_expert_index_fails` (executes `execRoutedMoEWrongExpertSwizzled` on
     the 3-expert state and proves disagreement at row 3, routed to expert 2).
   - `witness_negative_unweighted_routed_fails` (executes `moeForwardRoutedStage2UnweightedProgram`
     on row 3 with `rwgts 3 = 2` and proves disagreement with `routedMoEStage2Spec`).

## 4. Usage of `#1551` (`VeriTile.TileLang.UseSwizzle`)

This proof uses unsigned `#1551` definitions (`swizzledBlocks`, `swizzleBlock`,
`rasterization2DRow`, `rasterization2DColumn`, `SwizzleConfig.ofCall?`, `runGrid`) and
theorems (`swizzledBlocks_perm`, `gridBlocks_nodup`, `mem_gridBlocks`,
`runGrid_swizzled_eq_of_disjointFootprints`); merges after the `#1551` signature.
`Proofs/AstExec.lean`, `Proofs/Shared.lean`, and `Proofs/Routed.lean` import
`VeriTile.TileLang.UseSwizzle` directly (`VeriTile/TileLang/UseSwizzle.lean` is unchanged) and use:
- `SwizzleConfig.ofCall?` (to decode `T.use_swizzle(10)` directly from `Program.tileOps` in `extractProgramSwizzle` and `execInvoke`)
- `swizzleBlock`, `rasterization2DRow`, `rasterization2DColumn`, `swizzledBlocks`, and `swizzledBlocks_perm` (to establish that the `T.use_swizzle(10)` block order is a duplicate-free permutation of `gridBlocks grid`)
- `gridBlocks_nodup` and `mem_gridBlocks`
- `runGrid` and `runGrid_swizzled_eq_of_disjointFootprints` (used in `AstExec.swizzled_cellUpdate_eq_canonical`; outside draft R1–R4, posted on `#1551`)

**Placement premise:** `extractProgramSwizzle` inspects only the leading `TileOpCall` in
`p.tileOps` and does not statically scan the statement body for later `T.use_swizzle` calls
or earlier `bx`/`by` reads. The placement premise (one `T.use_swizzle` call, appearing before
every read of `bx`/`by`) holds on all four quoted stages by inspection
(`example_fusedmoe_tilelang.py` L55, L80, L153, L198).

## 5. Honest Boundaries and Non-Claims

- **Exact real arithmetic (`RoundingModel.triv`):** All `T.copy`, `T.gemm`, `T.exp2`, and
  `T.Parallel` arithmetic uses exact real semantics (`RoundingModel.triv`). No IEEE-754
  FP16/BF16/FP32 rounding, subnormal, overflow, NaN, or fast-math claim is made.
- **Scale literal `1.44269504`:** Preserved verbatim from `example_fusedmoe_tilelang.py`
  (`siluScale_eq_ofScientific`), so `siluExp2 x = x / (1 + 2^(-x * 1.44269504))` rather than
  substituting exact `1 / ln 2`.
- **AST-driven contract executor vs. concurrent operational semantics:** `AstExec.execProgramGridSwizzled`
  parses and executes all statements of the four quoted single-launch stage `Program` ASTs directly
  via signed A5 contracts (`copyContract`, `gemmContract supportConservative`, `clearContract`),
  A3.4-f `Expr.eval`/`Expr.step`, and `#1551` `UseSwizzle`. It serializes `T.Pipelined` (`execLoopRange`)
  and `T.Parallel` (`execParallel2D`) within a CTA rather than giving a whole-language concurrent
  thread-level semantics, and composes Stage 1 → Stage 2 sequentially (`execSharedMoESwizzled`,
  `execRoutedMoESwizzled`).
- **Divisibility and trailing backing cells:** Matching the unmasked `j` store in
  `example_fusedmoe_tilelang.py`, `block_dhidden ∣ dhidden` and `block_dexpert ∣ dexpert` are
  required (`Shared` also requires `block_token ∣ num_tokens`; `Routed` admits arbitrary
  `groupSizes` and `groupSum`). Because `T.copy(input[m_start:m_start+block_token, ...])` and
  `T.copy(up_logits[m_start:m_start+block_token, ...])` are unmasked tiled loads whose trailing
  rows `i ≥ actual_rows` are discarded by `if i < actual_rows:`, `LoadedRoutedRows` and
  `RoutedTailFinite` require trailing backing rows `[groupSum, gridM * bt + groupSum + bt)` of
  `input` and `up_logits` to hold finite `d`-typed floats.
- **Host code, TIR, and GPU execution:** The Python host wrappers (`moe_forward_tilelang_shared`
  / `moe_forward_tilelang_routed` call sites and PyTorch routing-table construction) are not
  executed in Lean (routing-table validity is formalized constructively by `Contract.buildRoutingTable`).
  TIR correspondence is under option (A) (DL-74); `tvm` and `tilelang` are not installed on this
  CPU host, and no GPU run was performed.
- **Audit status:** All public theorems pass `#axiomsClean` (`⊆ [propext, Quot.sound, Classical.choice]`)
  and `#print_trust_assumptions: none`. This benchmark proof is UNSIGNED.
