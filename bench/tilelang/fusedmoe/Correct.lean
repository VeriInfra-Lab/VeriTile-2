import bench.tilelang.fusedmoe.Contract
import bench.tilelang.fusedmoe.Proofs.AstExec
import bench.tilelang.fusedmoe.Proofs.Shared
import bench.tilelang.fusedmoe.Proofs.Routed

/-! # TileLang Fused MoE Correctness Facade (`#192`)

Public entry point exposing the AST-driven correctness and negative-control theorems for both
TileLang Fused MoE kernels transcribed from `example_fusedmoe_tilelang.py`
(`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`, blob
`a8c78c7674b78a6589daf1c90b6c99dca4c61792`) in `bench/tilelang/fusedmoe/Kernels.lean`:

- **Shared MoE (`moe_forward_tilelang_shared`):**
  - `sharedStage1_grid_swizzled_correct` (`moeForwardSharedStage1Program`)
  - `sharedStage2_grid_swizzled_correct` (`moeForwardSharedStage2Program`)
  - `sharedMoE_end_to_end_correct` (two-stage composition against `Contract.sharedMoESpec`)
- **Routed MoE (`moe_forward_tilelang_routed`):**
  - `routedStage1_grid_swizzled_correct` (`moeForwardRoutedStage1Program`)
  - `routedStage2_grid_swizzled_correct` (`moeForwardRoutedStage2Program`)
  - `routedMoE_end_to_end_correct` (arbitrary `ValidRouting` against `Contract.routedMoESpec`)
  - `routedMoE_buildRoutingTable_end_to_end_correct` (universal over arbitrary per-expert
    `groupSizes : Fin nExperts → Nat` via constructive `Contract.buildRoutingTable`)
- **Negative Controls (Wrong Expert Index & Unweighted Store):**
  - Pure specification: `Contract.routedMoEStage1Spec_wrong_expert_ne`,
    `Contract.routedMoESpec_wrong_expert_ne`
  - Quoted AST executed through `AstExec.execProgramGridSwizzled`:
    `routedStage1_wrongExpert_disagrees`, `routedStage2_wrongExpert_disagrees`,
    `routedStage2_unweighted_disagrees`, `routedMoE_wrongExpert_end_to_end_disagrees`

Honest boundaries:
- Exact real-valued arithmetic (`RoundingModel.triv`); no IEEE-754 FP16/BF16/FP32 rounding claim.
- Executes the four quoted single-launch stage `Program` ASTs directly via `AstExec.execProgramGridSwizzled`
  (signed A5 `copyContract .triv`, `gemmContract supportConservative`, `clearContract`, A3.4-f
  `Expr.eval`/`Expr.step`, and `#1551` `VeriTile.TileLang.UseSwizzle` for `T.use_swizzle(10)`),
  rather than a whole-language concurrent `T.Pipelined`+`T.Parallel` operational semantics.
- Host-side `group_sizes`/`group_offsets`/`group_padded_offsets`/`group_idx_for_bx` construction
  is formalized by `Contract.buildRoutingTable` and `Contract.buildRoutingTable_valid`; Python host
  wrappers and GPU execution are outside the Lean model.
- TIR correspondence is under option (A) (DL-74); `tvm`/`tilelang` are absent on this CPU host.
- UNSIGNED benchmark proof. -/
namespace VeriTile.Bench.TileLang.FusedMoE.Correct

export VeriTile.Bench.TileLang.FusedMoE.Contract
  (siluScale siluScale_eq_ofScientific siluExp2 siluExp2_denom_pos siluExp2_eq_rpow
   gateLogit upLogit expertStage1Spec expertStage2Spec swigluExpertSpec
   sharedMoEStage1Spec sharedMoEStage2Spec sharedMoESpec sharedMoESpec_eq_compose
   routedMoEStage1Spec routedMoEStage2Spec routedMoESpec routedMoESpec_eq_compose
   moeCeilDiv routedGridM totalGroupSum RoutingTable ValidRouting buildRoutingTable buildRoutingTable_valid
   routedMoEStage1Spec_wrong_expert_ne routedMoESpec_wrong_expert_ne)

export VeriTile.Bench.TileLang.FusedMoE.AstExec
  (MoEDType addr cellOf intCellOf execProgramCta execProgramGrid execProgramGridSwizzled)

export VeriTile.Bench.TileLang.FusedMoE.Shared
  (sharedBindings sharedDimEnv SharedGeometry
   LoadedSharedInput LoadedSharedWeight2D LoadedSharedUpLogits
   sharedStage1_cta_correct sharedStage2_cta_correct
   sharedStage1_grid_swizzled_correct sharedStage2_grid_swizzled_correct
   execSharedMoESwizzled sharedMoE_end_to_end_correct)

export VeriTile.Bench.TileLang.FusedMoE.Routed
  (routedBindings routedDimEnv RoutedGeometry
   LoadedRoutingTable LoadedRoutedRows RoutedTailFinite LoadedRoutedWeight3D LoadedRoutedExpertWeights
   moeForwardRoutedStage1WrongExpertProgram moeForwardRoutedStage2WrongExpertProgram
   moeForwardRoutedStage2UnweightedProgram
   routedStage1_grid_swizzled_correct routedStage2_grid_swizzled_correct
   execRoutedMoESwizzled routedMoE_end_to_end_correct
   routedMoE_buildRoutingTable_end_to_end_correct
   execRoutedMoEWrongExpertSwizzled
   routedStage1_wrongExpert_disagrees routedStage2_wrongExpert_disagrees
   routedStage2_unweighted_disagrees routedMoE_wrongExpert_end_to_end_disagrees)

#axiomsClean sharedStage1_grid_swizzled_correct
#axiomsClean sharedStage2_grid_swizzled_correct
#axiomsClean sharedMoE_end_to_end_correct
#axiomsClean routedStage1_grid_swizzled_correct
#axiomsClean routedStage2_grid_swizzled_correct
#axiomsClean routedMoE_end_to_end_correct
#axiomsClean routedMoE_buildRoutingTable_end_to_end_correct
#axiomsClean routedStage1_wrongExpert_disagrees
#axiomsClean routedStage2_wrongExpert_disagrees
#axiomsClean routedStage2_unweighted_disagrees
#axiomsClean routedMoE_wrongExpert_end_to_end_disagrees

#print_trust_assumptions sharedMoE_end_to_end_correct
#print_trust_assumptions routedMoE_end_to_end_correct
#print_trust_assumptions routedMoE_buildRoutingTable_end_to_end_correct
#print_trust_assumptions routedMoE_wrongExpert_end_to_end_disagrees

end VeriTile.Bench.TileLang.FusedMoE.Correct
