# Reflection coverage of the example kernels

The reflector produced a computable mirror and a kernel-checked `toReal_mirror` equation for **all 68** kernel definitions in the 18 `bench/examples/*/Kernels.lean` files. Each real parameter in an original definition is instantiated at the cast of the corresponding rational parameter of its mirror. The equations hold for every such instantiation.

The census includes two selected statement prefixes, two concatenated stage lists and two matches over symbolic dimensions. The latter retain their alternatives at runtime. The file runner checks the containing softmax kernels, the intermediate and final tensors of both unfused compositions, and each scalar and matrix dispatcher path. The [family table](../experiments/interp_gpu/specs/examples/README.md) links the specs.

The following table is the output of `lake env lean tests/lean/InterpReflectBench.lean` after `lake build tests.lean.InterpReflectBench`. Its final `#eval` inspects the declarations returning `ComputeKernel` in each imported example module and looks up the corresponding generated theorem. The source links identify the definitions at the tested revision.

| Example source | Kernel | Elaboration result |
| --- | --- | --- |
| [AdamUpdateGridLaunch](../bench/examples/AdamUpdateGridLaunch/Kernels.lean#L19) | `update_fn_kernel` | Reflected |
| [AdamUpdateGridLaunch](../bench/examples/AdamUpdateGridLaunch/Kernels.lean#L63) | `commuted_updateKernel` | Reflected |
| [AdamUpdateGridLaunch](../bench/examples/AdamUpdateGridLaunch/Kernels.lean#L107) | `originalKernel` | Reflected |
| [AdamUpdateGridLaunch](../bench/examples/AdamUpdateGridLaunch/Kernels.lean#L110) | `optimizedKernel` | Reflected |
| [FlatVectorAdd](../bench/examples/FlatVectorAdd/Kernels.lean#L14) | `flat_vector_addKernel` | Reflected |
| [FlatVectorAdd](../bench/examples/FlatVectorAdd/Kernels.lean#L25) | `flat_vector_add_commutedKernel` | Reflected |
| [FlatVectorAdd](../bench/examples/FlatVectorAdd/Kernels.lean#L36) | `originalKernel` | Reflected |
| [FlatVectorAdd](../bench/examples/FlatVectorAdd/Kernels.lean#L39) | `optimizedKernel` | Reflected |
| [FloatDTypeAdd](../bench/examples/FloatDTypeAdd/Kernels.lean#L14) | `float_addKernel` | Reflected |
| [FloatDTypeAdd](../bench/examples/FloatDTypeAdd/Kernels.lean#L28) | `float_add_commutedKernel` | Reflected |
| [FloatDTypeAdd](../bench/examples/FloatDTypeAdd/Kernels.lean#L42) | `originalKernel` | Reflected |
| [FloatDTypeAdd](../bench/examples/FloatDTypeAdd/Kernels.lean#L45) | `optimizedKernel` | Reflected |
| [FloatDTypeSoftmax](../bench/examples/FloatDTypeSoftmax/Kernels.lean#L15) | `stable_softmax_fp64Kernel` | Reflected |
| [FloatDTypeSoftmax](../bench/examples/FloatDTypeSoftmax/Kernels.lean#L28) | `reciprocal_softmax_fp64Kernel` | Reflected |
| [FloatDTypeSoftmax](../bench/examples/FloatDTypeSoftmax/Kernels.lean#L43) | `commonPrefix` | Reflected |
| [FloatDTypeSoftmax](../bench/examples/FloatDTypeSoftmax/Kernels.lean#L47) | `originalKernel` | Reflected |
| [FloatDTypeSoftmax](../bench/examples/FloatDTypeSoftmax/Kernels.lean#L50) | `reciprocalKernel` | Reflected |
| [FusedLayerNorm](../bench/examples/FusedLayerNorm/Kernels.lean#L17) | `twoPassLayerNormKernel` | Reflected |
| [FusedLayerNorm](../bench/examples/FusedLayerNorm/Kernels.lean#L36) | `fusedLayerNormKernel` | Reflected |
| [FusedSiLU](../bench/examples/FusedSiLU/Kernels.lean#L14) | `fused_siluKernel` | Reflected |
| [FusedSiLU](../bench/examples/FusedSiLU/Kernels.lean#L32) | `silu_gateKernel` | Reflected |
| [FusedSiLU](../bench/examples/FusedSiLU/Kernels.lean#L47) | `silu_activationKernel` | Reflected |
| [FusedSiLU](../bench/examples/FusedSiLU/Kernels.lean#L61) | `silu_residualKernel` | Reflected |
| [FusedSiLU](../bench/examples/FusedSiLU/Kernels.lean#L71) | `unfusedSiLUKernel` | Reflected |
| [FusedSwiglu](../bench/examples/FusedSwiglu/Kernels.lean#L15) | `swiglu_fusedKernel` | Reflected |
| [FusedSwiglu](../bench/examples/FusedSwiglu/Kernels.lean#L32) | `silu_stepKernel` | Reflected |
| [FusedSwiglu](../bench/examples/FusedSwiglu/Kernels.lean#L47) | `mul_stepKernel` | Reflected |
| [FusedSwiglu](../bench/examples/FusedSwiglu/Kernels.lean#L58) | `swiglu_unfused` | Reflected |
| [HyperConnectionsDepth](../bench/examples/HyperConnectionsDepth/Kernels.lean#L17) | `matrixKernel` | Reflected |
| [HyperConnectionsDepth](../bench/examples/HyperConnectionsDepth/Kernels.lean#L53) | `scalarKernel` | Reflected |
| [HyperConnectionsDepth](../bench/examples/HyperConnectionsDepth/Kernels.lean#L70) | `optimizedKernel` | Reflected |
| [HyperConnectionsDepth](../bench/examples/HyperConnectionsDepth/Kernels.lean#L91) | `matrixOptimizedKernel` | Reflected |
| [HyperConnectionsDepth](../bench/examples/HyperConnectionsDepth/Kernels.lean#L122) | `mhcDepthConnectionKernel` | Reflected |
| [HyperConnectionsDepth](../bench/examples/HyperConnectionsDepth/Kernels.lean#L127) | `originalKernel` | Reflected |
| [HyperConnectionsDepth](../bench/examples/HyperConnectionsDepth/Kernels.lean#L129) | `matrixOriginal` | Reflected |
| [HyperConnectionsWidth](../bench/examples/HyperConnectionsWidth/Kernels.lean#L17) | `matrixKernel` | Reflected |
| [HyperConnectionsWidth](../bench/examples/HyperConnectionsWidth/Kernels.lean#L64) | `scalarKernel` | Reflected |
| [HyperConnectionsWidth](../bench/examples/HyperConnectionsWidth/Kernels.lean#L82) | `middleKernel` | Reflected |
| [HyperConnectionsWidth](../bench/examples/HyperConnectionsWidth/Kernels.lean#L105) | `optimizedKernel` | Reflected |
| [HyperConnectionsWidth](../bench/examples/HyperConnectionsWidth/Kernels.lean#L128) | `matrixMiddleKernel` | Reflected |
| [HyperConnectionsWidth](../bench/examples/HyperConnectionsWidth/Kernels.lean#L175) | `matrixOptimizedKernel` | Reflected |
| [HyperConnectionsWidth](../bench/examples/HyperConnectionsWidth/Kernels.lean#L217) | `mhcWidthConnectionKernel` | Reflected |
| [HyperConnectionsWidth](../bench/examples/HyperConnectionsWidth/Kernels.lean#L222) | `originalKernel` | Reflected |
| [HyperConnectionsWidth](../bench/examples/HyperConnectionsWidth/Kernels.lean#L224) | `matrixOriginal` | Reflected |
| [LogExp](../bench/examples/LogExp/Kernels.lean#L15) | `log_expKernel` | Reflected |
| [LogExp](../bench/examples/LogExp/Kernels.lean#L24) | `log_exp_guardedKernel` | Reflected |
| [OnlineSoftmax](../bench/examples/OnlineSoftmax/Kernels.lean#L26) | `stableSoftmaxKernel` | Reflected |
| [OnlineSoftmax](../bench/examples/OnlineSoftmax/Kernels.lean#L39) | `onlineSoftmaxKernel` | Reflected |
| [OnlineSoftmax](../bench/examples/OnlineSoftmax/Kernels.lean#L59) | `batchSoftmaxKernel` | Reflected |
| [RowWiseMax](../bench/examples/RowWiseMax/Kernels.lean#L13) | `row_wise_maxKernel` | Reflected |
| [RowWiseMax](../bench/examples/RowWiseMax/Kernels.lean#L22) | `row_wise_max_inlinedKernel` | Reflected |
| [RowWiseSum](../bench/examples/RowWiseSum/Kernels.lean#L13) | `row_wise_sumKernel` | Reflected |
| [RowWiseSum](../bench/examples/RowWiseSum/Kernels.lean#L22) | `row_wise_sum_reversedKernel` | Reflected |
| [SoftmaxReciprocal](../bench/examples/SoftmaxReciprocal/Kernels.lean#L15) | `stable_softmaxKernel` | Reflected |
| [SoftmaxReciprocal](../bench/examples/SoftmaxReciprocal/Kernels.lean#L27) | `reciprocal_softmaxKernel` | Reflected |
| [SoftmaxReciprocal](../bench/examples/SoftmaxReciprocal/Kernels.lean#L41) | `commonPrefix` | Reflected |
| [SoftmaxReciprocal](../bench/examples/SoftmaxReciprocal/Kernels.lean#L45) | `originalKernel` | Reflected |
| [SoftmaxReciprocal](../bench/examples/SoftmaxReciprocal/Kernels.lean#L48) | `reciprocalKernel` | Reflected |
| [SoftmaxStable](../bench/examples/SoftmaxStable/Kernels.lean#L13) | `naive_softmaxKernel` | Reflected |
| [SoftmaxStable](../bench/examples/SoftmaxStable/Kernels.lean#L24) | `stable_softmaxKernel` | Reflected |
| [StableLogSumExp](../bench/examples/StableLogSumExp/Kernels.lean#L13) | `direct_log_sum_expKernel` | Reflected |
| [StableLogSumExp](../bench/examples/StableLogSumExp/Kernels.lean#L24) | `guarded_log_sum_expKernel` | Reflected |
| [VectorAdd](../bench/examples/VectorAdd/Kernels.lean#L14) | `add_kernel` | Reflected |
| [VectorAdd](../bench/examples/VectorAdd/Kernels.lean#L28) | `add_commuted_kernel` | Reflected |
| [VectorAdd](../bench/examples/VectorAdd/Kernels.lean#L42) | `originalKernel` | Reflected |
| [VectorAdd](../bench/examples/VectorAdd/Kernels.lean#L45) | `optimizedKernel` | Reflected |
| [Welford](../bench/examples/Welford/Kernels.lean#L16) | `twopassWelfordKernel` | Reflected |
| [Welford](../bench/examples/Welford/Kernels.lean#L32) | `onlineWelfordKernel` | Reflected |

68 of 68 kernels reflected.
