import VeriTile.TileLang
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Native TileLang quotations for T04 single-GPU local kernels K5, K7, K8, and K9 (#2587),
matching `bench/tilelang/tutorials/T04_local/{k5_ceil_div,k7_gather_index,k8_quant,k9_dequant}.py`
(project-authored ports mirroring `bench/dist/tutorials/T04/04-deepseek-infer-all2all-fixed.py`
lines 78-79, 299-316, 339-376, 379-412; no upstream TileLang counterpart at pinned
`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`).

Kernels:
1. K5 (`k5_ceil_div.py`):
   - `k5CeilDivKernel` (`ceil_div_kernel`): `Out[i] = (A[i] + B[i] - 1) // B[i]` (int32).
   - `k5CeilDivNegOffByOneKernel` (`ceil_div_neg_off_by_one`, negative control):
     `Out[i] = (A[i] + B[i]) // B[i]`.
2. K7 (`k7_gather_index.py`):
   - `k7GatherIndexKernel` (`gather_index_kernel`): `if s >= ROW_START and s < ROW_END: GatherIndex[s - ROW_START] = offset // TOPK`.
   - `k7GatherIndexNegDropRowStartKernel` (`gather_index_neg_drop_row_start`, negative control 1):
     drops `- ROW_START`, writing `GatherIndex[s] = offset // TOPK`.
   - `k7GatherIndexNegNoTopkDivKernel` (`gather_index_neg_no_topk_div`, negative control 2):
     drops `// TOPK`, writing `GatherIndex[s - ROW_START] = offset`.
3. K8 (`k8_quant.py`):
   - `k8QuantKernel` (`quant_kernel`): repaired 2-D groupwise absmax quantization with `row < M`
     guards on both `Out` and `OutScale`, `T.copy` (`BF16 -> FP32` fragment), `T.reduce_absmax`,
     `FP8_MAX_INV = 1.0 / 448.0`, and `T.Parallel(FP8_GSIZE)` pre-FP8 FP32 quantized output.
   - `k8QuantNegDropScaleRowGuardKernel` (`quant_neg_drop_scale_row_guard`, negative control 1):
     drops `if row < M:` around `OutScale[row, g] = scale` (mirroring T04's unrepaired `scale_mask`).
   - `k8QuantNegNoFp8MaxInvKernel` (`quant_neg_no_fp8_max_inv`, negative control 2):
     drops `* (1.0 / 448.0)`, writing `scale = absmax_frag[0]`.
4. K9 (`k9_dequant.py`):
   - `k9DequantKernel` (`dequant_kernel`): 2-D block-scaled dequantization
     `Out[m, n] = Input[m, n] * Scales[m, n // FP8_GSIZE]` (FP32 inputs/scales, BF16 output).
   - `k9DequantNegWrongGroupKernel` (`dequant_neg_wrong_group`, negative control 1):
     reads `Scales[m, 0]` instead of `Scales[m, n // FP8_GSIZE]`.
   - `k9DequantNegNoScaleKernel` (`dequant_neg_no_scale`, negative control 2):
     writes `Out[m, n] = val` without multiplying by `scale`.

Every kernel disables fast math (`TL_ENABLE_FAST_MATH: False`), satisfies `accepted = true`
and `noncoherentLoadsAccepted = true`, and specializes symbolically via `Program.bind`. -/
namespace VeriTile.Bench.TileLang.Tutorials.T04Local
open VeriTile.TileLang

/-! ### Verbatim `tilelang { ... }` quotations -/

def k5CeilDivKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def ceil_div_kernel(A, B, N): {
    A: T.Tensor([N], T.int32);
    B: T.Tensor([N], T.int32);
    Out = T.empty([N], T.int32);
    with T.Kernel(N, threads=1) as i: {
      a = A[i];
      b = B[i];
      Out[i] = (a + b - 1) // b
    };
    return Out
  }
}

def k5CeilDivNegOffByOneKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def ceil_div_neg_off_by_one(A, B, N): {
    A: T.Tensor([N], T.int32);
    B: T.Tensor([N], T.int32);
    Out = T.empty([N], T.int32);
    with T.Kernel(N, threads=1) as i: {
      a = A[i];
      b = B[i];
      Out[i] = (a + b) // b
    };
    return Out
  }
}

def k7GatherIndexKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def gather_index_kernel(ScatterIndex, TOTAL, TOPK, ROW_START, ROW_END, OUT_LEN): {
    ScatterIndex: T.Tensor([TOTAL], T.int32);
    GatherIndex = T.empty([OUT_LEN], T.int32);
    with T.Kernel(TOTAL, threads=1) as offset: {
      s = ScatterIndex[offset];
      if s >= ROW_START: {
        if s < ROW_END: {
          GatherIndex[s - ROW_START] = offset // TOPK
        }
      }
    };
    return GatherIndex
  }
}

def k7GatherIndexNegDropRowStartKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def gather_index_neg_drop_row_start(ScatterIndex, TOTAL, TOPK, ROW_START, ROW_END, OUT_LEN): {
    ScatterIndex: T.Tensor([TOTAL], T.int32);
    GatherIndex = T.empty([OUT_LEN], T.int32);
    with T.Kernel(TOTAL, threads=1) as offset: {
      s = ScatterIndex[offset];
      if s >= ROW_START: {
        if s < ROW_END: {
          GatherIndex[s] = offset // TOPK
        }
      }
    };
    return GatherIndex
  }
}

def k7GatherIndexNegNoTopkDivKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def gather_index_neg_no_topk_div(ScatterIndex, TOTAL, TOPK, ROW_START, ROW_END, OUT_LEN): {
    ScatterIndex: T.Tensor([TOTAL], T.int32);
    GatherIndex = T.empty([OUT_LEN], T.int32);
    with T.Kernel(TOTAL, threads=1) as offset: {
      s = ScatterIndex[offset];
      if s >= ROW_START: {
        if s < ROW_END: {
          GatherIndex[s - ROW_START] = offset
        }
      }
    };
    return GatherIndex
  }
}

def k8QuantKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def quant_kernel(Input, OutScale, M, N, NUM_GROUPS, FP8_GSIZE, GRID_M, SCALE_ROWS): {
    Input: T.Tensor([M, N], T.bfloat16);
    OutScale: T.Tensor([SCALE_ROWS, NUM_GROUPS], T.float32);
    Out = T.empty([M, N], T.float32);
    with T.Kernel(GRID_M, NUM_GROUPS, threads=128) as (row, g): {
      group_frag = T.alloc_fragment([FP8_GSIZE], T.float32);
      absmax_frag = T.alloc_fragment([1], T.float32);
      T.clear(group_frag);
      if row < M: {
        T.copy(Input[row, g * FP8_GSIZE:(g + 1) * FP8_GSIZE], group_frag)
      };
      T.reduce_absmax(group_frag, absmax_frag, dim=0, clear=True);
      scale = absmax_frag[0] * (1.0 / 448.0);
      if row < M: {
        for j in T.Parallel(FP8_GSIZE): {
          Out[row, g * FP8_GSIZE + j] = group_frag[j] / scale
        }
      };
      if row < M: {
        OutScale[row, g] = scale
      }
    };
    return Out
  }
}

def k8QuantNegDropScaleRowGuardKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def quant_neg_drop_scale_row_guard(Input, OutScale, M, N, NUM_GROUPS, FP8_GSIZE, GRID_M, SCALE_ROWS): {
    Input: T.Tensor([M, N], T.bfloat16);
    OutScale: T.Tensor([SCALE_ROWS, NUM_GROUPS], T.float32);
    Out = T.empty([M, N], T.float32);
    with T.Kernel(GRID_M, NUM_GROUPS, threads=128) as (row, g): {
      group_frag = T.alloc_fragment([FP8_GSIZE], T.float32);
      absmax_frag = T.alloc_fragment([1], T.float32);
      T.clear(group_frag);
      if row < M: {
        T.copy(Input[row, g * FP8_GSIZE:(g + 1) * FP8_GSIZE], group_frag)
      };
      T.reduce_absmax(group_frag, absmax_frag, dim=0, clear=True);
      scale = absmax_frag[0] * (1.0 / 448.0);
      if row < M: {
        for j in T.Parallel(FP8_GSIZE): {
          Out[row, g * FP8_GSIZE + j] = group_frag[j] / scale
        }
      };
      OutScale[row, g] = scale
    };
    return Out
  }
}

def k8QuantNegNoFp8MaxInvKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def quant_neg_no_fp8_max_inv(Input, OutScale, M, N, NUM_GROUPS, FP8_GSIZE, GRID_M, SCALE_ROWS): {
    Input: T.Tensor([M, N], T.bfloat16);
    OutScale: T.Tensor([SCALE_ROWS, NUM_GROUPS], T.float32);
    Out = T.empty([M, N], T.float32);
    with T.Kernel(GRID_M, NUM_GROUPS, threads=128) as (row, g): {
      group_frag = T.alloc_fragment([FP8_GSIZE], T.float32);
      absmax_frag = T.alloc_fragment([1], T.float32);
      T.clear(group_frag);
      if row < M: {
        T.copy(Input[row, g * FP8_GSIZE:(g + 1) * FP8_GSIZE], group_frag)
      };
      T.reduce_absmax(group_frag, absmax_frag, dim=0, clear=True);
      scale = absmax_frag[0];
      if row < M: {
        for j in T.Parallel(FP8_GSIZE): {
          Out[row, g * FP8_GSIZE + j] = group_frag[j] / scale
        }
      };
      if row < M: {
        OutScale[row, g] = scale
      }
    };
    return Out
  }
}

def k9DequantKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def dequant_kernel(Input, Scales, M, N, NUM_GROUPS, FP8_GSIZE): {
    Input: T.Tensor([M, N], T.float32);
    Scales: T.Tensor([M, NUM_GROUPS], T.float32);
    Out = T.empty([M, N], T.bfloat16);
    with T.Kernel(M, N, threads=1) as (m, n): {
      val = Input[m, n];
      scale = Scales[m, n // FP8_GSIZE];
      Out[m, n] = val * scale
    };
    return Out
  }
}

def k9DequantNegWrongGroupKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def dequant_neg_wrong_group(Input, Scales, M, N, NUM_GROUPS, FP8_GSIZE): {
    Input: T.Tensor([M, N], T.float32);
    Scales: T.Tensor([M, NUM_GROUPS], T.float32);
    Out = T.empty([M, N], T.bfloat16);
    with T.Kernel(M, N, threads=1) as (m, n): {
      val = Input[m, n];
      scale = Scales[m, 0];
      Out[m, n] = val * scale
    };
    return Out
  }
}

def k9DequantNegNoScaleKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def dequant_neg_no_scale(Input, Scales, M, N, NUM_GROUPS, FP8_GSIZE): {
    Input: T.Tensor([M, N], T.float32);
    Scales: T.Tensor([M, NUM_GROUPS], T.float32);
    Out = T.empty([M, N], T.bfloat16);
    with T.Kernel(M, N, threads=1) as (m, n): {
      val = Input[m, n];
      Out[m, n] = val
    };
    return Out
  }
}

/-! ### Explicit device bodies and symbolically bound programs -/

def k5CeilDivBody : List Statement :=
  [.assign (.variable `a) (.index `A [.atIndex (.ident `i)]),
   .assign (.variable `b) (.index `B [.atIndex (.ident `i)]),
   .assign (.index `Out [.atIndex (.ident `i)])
     (.binary .floorDiv (.binary .sub (.binary .add (.ident `a) (.ident `b)) (.integer 1)) (.ident `b))]

def k5CeilDivNegOffByOneBody : List Statement :=
  [.assign (.variable `a) (.index `A [.atIndex (.ident `i)]),
   .assign (.variable `b) (.index `B [.atIndex (.ident `i)]),
   .assign (.index `Out [.atIndex (.ident `i)])
     (.binary .floorDiv (.binary .add (.ident `a) (.ident `b)) (.ident `b))]

def k5CeilDivBound (n : Nat) : Program :=
  { k5CeilDivKernel with
    definition := .direct {
      name := `ceil_div_kernel
      params := [.required `A, .required `B]
      body := [
        .annotate `A (.list [.integer n]) (.ident `T.int32),
        .annotate `B (.list [.integer n]) (.ident `T.int32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.int32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] k5CeilDivBody,
        .ret (.ident `Out)
      ]
    } }

def k5CeilDivNegOffByOneBound (n : Nat) : Program :=
  { k5CeilDivNegOffByOneKernel with
    definition := .direct {
      name := `ceil_div_neg_off_by_one
      params := [.required `A, .required `B]
      body := [
        .annotate `A (.list [.integer n]) (.ident `T.int32),
        .annotate `B (.list [.integer n]) (.ident `T.int32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.int32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] k5CeilDivNegOffByOneBody,
        .ret (.ident `Out)
      ]
    } }

def k7GatherIndexBody (topk rowStart rowEnd : Nat) : List Statement :=
  [.assign (.variable `s) (.index `ScatterIndex [.atIndex (.ident `offset)]),
   .branch (.binary .ge (.ident `s) (.integer rowStart))
     [.branch (.binary .lt (.ident `s) (.integer rowEnd))
       [.assign (.index `GatherIndex [.atIndex (.binary .sub (.ident `s) (.integer rowStart))])
         (.binary .floorDiv (.ident `offset) (.integer topk))]
       []]
     []]

def k7GatherIndexNegDropRowStartBody (topk rowStart rowEnd : Nat) : List Statement :=
  [.assign (.variable `s) (.index `ScatterIndex [.atIndex (.ident `offset)]),
   .branch (.binary .ge (.ident `s) (.integer rowStart))
     [.branch (.binary .lt (.ident `s) (.integer rowEnd))
       [.assign (.index `GatherIndex [.atIndex (.ident `s)])
         (.binary .floorDiv (.ident `offset) (.integer topk))]
       []]
     []]

def k7GatherIndexNegNoTopkDivBody (rowStart rowEnd : Nat) : List Statement :=
  [.assign (.variable `s) (.index `ScatterIndex [.atIndex (.ident `offset)]),
   .branch (.binary .ge (.ident `s) (.integer rowStart))
     [.branch (.binary .lt (.ident `s) (.integer rowEnd))
       [.assign (.index `GatherIndex [.atIndex (.binary .sub (.ident `s) (.integer rowStart))])
         (.ident `offset)]
       []]
     []]

def k7GatherIndexBound (total topk rowStart rowEnd outLen : Nat) : Program :=
  { k7GatherIndexKernel with
    definition := .direct {
      name := `gather_index_kernel
      params := [.required `ScatterIndex]
      body := [
        .annotate `ScatterIndex (.list [.integer total]) (.ident `T.int32),
        .assign (.variable `GatherIndex) (.call `T.empty [.pos (.list [.integer outLen]), .pos (.ident `T.int32)]),
        .kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
          (k7GatherIndexBody topk rowStart rowEnd),
        .ret (.ident `GatherIndex)
      ]
    } }

def k7GatherIndexNegDropRowStartBound (total topk rowStart rowEnd outLen : Nat) : Program :=
  { k7GatherIndexNegDropRowStartKernel with
    definition := .direct {
      name := `gather_index_neg_drop_row_start
      params := [.required `ScatterIndex]
      body := [
        .annotate `ScatterIndex (.list [.integer total]) (.ident `T.int32),
        .assign (.variable `GatherIndex) (.call `T.empty [.pos (.list [.integer outLen]), .pos (.ident `T.int32)]),
        .kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
          (k7GatherIndexNegDropRowStartBody topk rowStart rowEnd),
        .ret (.ident `GatherIndex)
      ]
    } }

def k7GatherIndexNegNoTopkDivBound (total rowStart rowEnd outLen : Nat) : Program :=
  { k7GatherIndexNegNoTopkDivKernel with
    definition := .direct {
      name := `gather_index_neg_no_topk_div
      params := [.required `ScatterIndex]
      body := [
        .annotate `ScatterIndex (.list [.integer total]) (.ident `T.int32),
        .assign (.variable `GatherIndex) (.call `T.empty [.pos (.list [.integer outLen]), .pos (.ident `T.int32)]),
        .kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
          (k7GatherIndexNegNoTopkDivBody rowStart rowEnd),
        .ret (.ident `GatherIndex)
      ]
    } }

def k8QuantBody (m fp8Gsize : Nat) : List Statement :=
  [.assign (.variable `group_frag)
     (.call `T.alloc_fragment [.pos (.list [.integer fp8Gsize]), .pos (.ident `T.float32)]),
   .assign (.variable `absmax_frag)
     (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .invoke `T.clear [.pos (.ident `group_frag)],
   .branch (.binary .lt (.ident `row) (.integer m))
     [.invoke `T.copy
        [.pos (.index `Input [.atIndex (.ident `row),
          .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                 (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]),
         .pos (.ident `group_frag)]]
     [],
   .invoke `T.reduce_absmax
     [.pos (.ident `group_frag), .pos (.ident `absmax_frag),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
   .assign (.variable `scale)
     (.binary .mul (.index `absmax_frag [.atIndex (.integer 0)])
       (.binary .div (.decimal "1.0") (.decimal "448.0"))),
   .branch (.binary .lt (.ident `row) (.integer m))
     [.loop [`j] `T.Parallel [.pos (.integer fp8Gsize)]
       [.assign (.index `Out [.atIndex (.ident `row),
           .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
         (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))]]
     [],
   .branch (.binary .lt (.ident `row) (.integer m))
     [.assign (.index `OutScale [.atIndex (.ident `row), .atIndex (.ident `g)]) (.ident `scale)]
     []]

def k8QuantNegDropScaleRowGuardBody (m fp8Gsize : Nat) : List Statement :=
  [.assign (.variable `group_frag)
     (.call `T.alloc_fragment [.pos (.list [.integer fp8Gsize]), .pos (.ident `T.float32)]),
   .assign (.variable `absmax_frag)
     (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .invoke `T.clear [.pos (.ident `group_frag)],
   .branch (.binary .lt (.ident `row) (.integer m))
     [.invoke `T.copy
        [.pos (.index `Input [.atIndex (.ident `row),
          .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                 (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]),
         .pos (.ident `group_frag)]]
     [],
   .invoke `T.reduce_absmax
     [.pos (.ident `group_frag), .pos (.ident `absmax_frag),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
   .assign (.variable `scale)
     (.binary .mul (.index `absmax_frag [.atIndex (.integer 0)])
       (.binary .div (.decimal "1.0") (.decimal "448.0"))),
   .branch (.binary .lt (.ident `row) (.integer m))
     [.loop [`j] `T.Parallel [.pos (.integer fp8Gsize)]
       [.assign (.index `Out [.atIndex (.ident `row),
           .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
         (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))]]
     [],
   .assign (.index `OutScale [.atIndex (.ident `row), .atIndex (.ident `g)]) (.ident `scale)]

def k8QuantNegNoFp8MaxInvBody (m fp8Gsize : Nat) : List Statement :=
  [.assign (.variable `group_frag)
     (.call `T.alloc_fragment [.pos (.list [.integer fp8Gsize]), .pos (.ident `T.float32)]),
   .assign (.variable `absmax_frag)
     (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
   .invoke `T.clear [.pos (.ident `group_frag)],
   .branch (.binary .lt (.ident `row) (.integer m))
     [.invoke `T.copy
        [.pos (.index `Input [.atIndex (.ident `row),
          .slice (some (.binary .mul (.ident `g) (.integer fp8Gsize)))
                 (some (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer fp8Gsize)))]),
         .pos (.ident `group_frag)]]
     [],
   .invoke `T.reduce_absmax
     [.pos (.ident `group_frag), .pos (.ident `absmax_frag),
      .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
   .assign (.variable `scale) (.index `absmax_frag [.atIndex (.integer 0)]),
   .branch (.binary .lt (.ident `row) (.integer m))
     [.loop [`j] `T.Parallel [.pos (.integer fp8Gsize)]
       [.assign (.index `Out [.atIndex (.ident `row),
           .atIndex (.binary .add (.binary .mul (.ident `g) (.integer fp8Gsize)) (.ident `j))])
         (.binary .div (.index `group_frag [.atIndex (.ident `j)]) (.ident `scale))]]
     [],
   .branch (.binary .lt (.ident `row) (.integer m))
     [.assign (.index `OutScale [.atIndex (.ident `row), .atIndex (.ident `g)]) (.ident `scale)]
     []]

def k8QuantBound (m n numGroups fp8Gsize gridM scaleRows : Nat) : Program :=
  { k8QuantKernel with
    definition := .direct {
      name := `quant_kernel
      params := [.required `Input, .required `OutScale]
      body := [
        .annotate `Input (.list [.integer m, .integer n]) (.ident `T.bfloat16),
        .annotate `OutScale (.list [.integer scaleRows, .integer numGroups]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)] [`row, `g]
          (k8QuantBody m fp8Gsize),
        .ret (.ident `Out)
      ]
    } }

def k8QuantNegDropScaleRowGuardBound (m n numGroups fp8Gsize gridM scaleRows : Nat) : Program :=
  { k8QuantNegDropScaleRowGuardKernel with
    definition := .direct {
      name := `quant_neg_drop_scale_row_guard
      params := [.required `Input, .required `OutScale]
      body := [
        .annotate `Input (.list [.integer m, .integer n]) (.ident `T.bfloat16),
        .annotate `OutScale (.list [.integer scaleRows, .integer numGroups]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)] [`row, `g]
          (k8QuantNegDropScaleRowGuardBody m fp8Gsize),
        .ret (.ident `Out)
      ]
    } }

def k8QuantNegNoFp8MaxInvBound (m n numGroups fp8Gsize gridM scaleRows : Nat) : Program :=
  { k8QuantNegNoFp8MaxInvKernel with
    definition := .direct {
      name := `quant_neg_no_fp8_max_inv
      params := [.required `Input, .required `OutScale]
      body := [
        .annotate `Input (.list [.integer m, .integer n]) (.ident `T.bfloat16),
        .annotate `OutScale (.list [.integer scaleRows, .integer numGroups]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)] [`row, `g]
          (k8QuantNegNoFp8MaxInvBody m fp8Gsize),
        .ret (.ident `Out)
      ]
    } }

def k9DequantBody (fp8Gsize : Nat) : List Statement :=
  [.assign (.variable `val) (.index `Input [.atIndex (.ident `m), .atIndex (.ident `n)]),
   .assign (.variable `scale)
     (.index `Scales [.atIndex (.ident `m), .atIndex (.binary .floorDiv (.ident `n) (.integer fp8Gsize))]),
   .assign (.index `Out [.atIndex (.ident `m), .atIndex (.ident `n)])
     (.binary .mul (.ident `val) (.ident `scale))]

def k9DequantNegWrongGroupBody : List Statement :=
  [.assign (.variable `val) (.index `Input [.atIndex (.ident `m), .atIndex (.ident `n)]),
   .assign (.variable `scale) (.index `Scales [.atIndex (.ident `m), .atIndex (.integer 0)]),
   .assign (.index `Out [.atIndex (.ident `m), .atIndex (.ident `n)])
     (.binary .mul (.ident `val) (.ident `scale))]

def k9DequantNegNoScaleBody : List Statement :=
  [.assign (.variable `val) (.index `Input [.atIndex (.ident `m), .atIndex (.ident `n)]),
   .assign (.index `Out [.atIndex (.ident `m), .atIndex (.ident `n)]) (.ident `val)]

def k9DequantBound (m n numGroups fp8Gsize : Nat) : Program :=
  { k9DequantKernel with
    definition := .direct {
      name := `dequant_kernel
      params := [.required `Input, .required `Scales]
      body := [
        .annotate `Input (.list [.integer m, .integer n]) (.ident `T.float32),
        .annotate `Scales (.list [.integer m, .integer numGroups]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
          (k9DequantBody fp8Gsize),
        .ret (.ident `Out)
      ]
    } }

def k9DequantNegWrongGroupBound (m n numGroups : Nat) : Program :=
  { k9DequantNegWrongGroupKernel with
    definition := .direct {
      name := `dequant_neg_wrong_group
      params := [.required `Input, .required `Scales]
      body := [
        .annotate `Input (.list [.integer m, .integer n]) (.ident `T.float32),
        .annotate `Scales (.list [.integer m, .integer numGroups]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
          k9DequantNegWrongGroupBody,
        .ret (.ident `Out)
      ]
    } }

def k9DequantNegNoScaleBound (m n numGroups : Nat) : Program :=
  { k9DequantNegNoScaleKernel with
    definition := .direct {
      name := `dequant_neg_no_scale
      params := [.required `Input, .required `Scales]
      body := [
        .annotate `Input (.list [.integer m, .integer n]) (.ident `T.float32),
        .annotate `Scales (.list [.integer m, .integer numGroups]) (.ident `T.float32),
        .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.bfloat16)]),
        .kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
          k9DequantNegNoScaleBody,
        .ret (.ident `Out)
      ]
    } }

/-! ### Structural `Program.bind`, admission, noncoherent-load, and fast-math theorems -/

theorem k5CeilDivKernel_bind (n : Nat) :
    k5CeilDivKernel.bind [(`N, .integer n)] = .ok (k5CeilDivBound n) := rfl

theorem k5CeilDivNegOffByOneKernel_bind (n : Nat) :
    k5CeilDivNegOffByOneKernel.bind [(`N, .integer n)] = .ok (k5CeilDivNegOffByOneBound n) := rfl

theorem k7GatherIndexKernel_bind (total topk rowStart rowEnd outLen : Nat) :
    k7GatherIndexKernel.bind
      [(`TOTAL, .integer total), (`TOPK, .integer topk), (`ROW_START, .integer rowStart),
       (`ROW_END, .integer rowEnd), (`OUT_LEN, .integer outLen)] =
      .ok (k7GatherIndexBound total topk rowStart rowEnd outLen) := rfl

theorem k7GatherIndexNegDropRowStartKernel_bind (total topk rowStart rowEnd outLen : Nat) :
    k7GatherIndexNegDropRowStartKernel.bind
      [(`TOTAL, .integer total), (`TOPK, .integer topk), (`ROW_START, .integer rowStart),
       (`ROW_END, .integer rowEnd), (`OUT_LEN, .integer outLen)] =
      .ok (k7GatherIndexNegDropRowStartBound total topk rowStart rowEnd outLen) := rfl

theorem k7GatherIndexNegNoTopkDivKernel_bind (total topk rowStart rowEnd outLen : Nat) :
    k7GatherIndexNegNoTopkDivKernel.bind
      [(`TOTAL, .integer total), (`TOPK, .integer topk), (`ROW_START, .integer rowStart),
       (`ROW_END, .integer rowEnd), (`OUT_LEN, .integer outLen)] =
      .ok (k7GatherIndexNegNoTopkDivBound total rowStart rowEnd outLen) := rfl

theorem k8QuantKernel_bind (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    k8QuantKernel.bind
      [(`M, .integer m), (`N, .integer n), (`NUM_GROUPS, .integer numGroups),
       (`FP8_GSIZE, .integer fp8Gsize), (`GRID_M, .integer gridM), (`SCALE_ROWS, .integer scaleRows)] =
      .ok (k8QuantBound m n numGroups fp8Gsize gridM scaleRows) := rfl

theorem k8QuantNegDropScaleRowGuardKernel_bind (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    k8QuantNegDropScaleRowGuardKernel.bind
      [(`M, .integer m), (`N, .integer n), (`NUM_GROUPS, .integer numGroups),
       (`FP8_GSIZE, .integer fp8Gsize), (`GRID_M, .integer gridM), (`SCALE_ROWS, .integer scaleRows)] =
      .ok (k8QuantNegDropScaleRowGuardBound m n numGroups fp8Gsize gridM scaleRows) := rfl

theorem k8QuantNegNoFp8MaxInvKernel_bind (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    k8QuantNegNoFp8MaxInvKernel.bind
      [(`M, .integer m), (`N, .integer n), (`NUM_GROUPS, .integer numGroups),
       (`FP8_GSIZE, .integer fp8Gsize), (`GRID_M, .integer gridM), (`SCALE_ROWS, .integer scaleRows)] =
      .ok (k8QuantNegNoFp8MaxInvBound m n numGroups fp8Gsize gridM scaleRows) := rfl

theorem k9DequantKernel_bind (m n numGroups fp8Gsize : Nat) :
    k9DequantKernel.bind
      [(`M, .integer m), (`N, .integer n), (`NUM_GROUPS, .integer numGroups),
       (`FP8_GSIZE, .integer fp8Gsize)] =
      .ok (k9DequantBound m n numGroups fp8Gsize) := rfl

theorem k9DequantNegWrongGroupKernel_bind (m n numGroups fp8Gsize : Nat) :
    k9DequantNegWrongGroupKernel.bind
      [(`M, .integer m), (`N, .integer n), (`NUM_GROUPS, .integer numGroups),
       (`FP8_GSIZE, .integer fp8Gsize)] =
      .ok (k9DequantNegWrongGroupBound m n numGroups) := rfl

theorem k9DequantNegNoScaleKernel_bind (m n numGroups fp8Gsize : Nat) :
    k9DequantNegNoScaleKernel.bind
      [(`M, .integer m), (`N, .integer n), (`NUM_GROUPS, .integer numGroups),
       (`FP8_GSIZE, .integer fp8Gsize)] =
      .ok (k9DequantNegNoScaleBound m n numGroups) := rfl

#guard k5CeilDivKernel.accepted
#guard k5CeilDivNegOffByOneKernel.accepted
#guard k7GatherIndexKernel.accepted
#guard k7GatherIndexNegDropRowStartKernel.accepted
#guard k7GatherIndexNegNoTopkDivKernel.accepted
#guard k8QuantKernel.accepted
#guard k8QuantNegDropScaleRowGuardKernel.accepted
#guard k8QuantNegNoFp8MaxInvKernel.accepted
#guard k9DequantKernel.accepted
#guard k9DequantNegWrongGroupKernel.accepted
#guard k9DequantNegNoScaleKernel.accepted

theorem k5CeilDivKernel_accepted : k5CeilDivKernel.accepted = true := by with_unfolding_all rfl
theorem k5CeilDivNegOffByOneKernel_accepted : k5CeilDivNegOffByOneKernel.accepted = true := by with_unfolding_all rfl
theorem k7GatherIndexKernel_accepted : k7GatherIndexKernel.accepted = true := by with_unfolding_all rfl
theorem k7GatherIndexNegDropRowStartKernel_accepted : k7GatherIndexNegDropRowStartKernel.accepted = true := by with_unfolding_all rfl
theorem k7GatherIndexNegNoTopkDivKernel_accepted : k7GatherIndexNegNoTopkDivKernel.accepted = true := by with_unfolding_all rfl
theorem k8QuantKernel_accepted : k8QuantKernel.accepted = true := by with_unfolding_all rfl
theorem k8QuantNegDropScaleRowGuardKernel_accepted : k8QuantNegDropScaleRowGuardKernel.accepted = true := by with_unfolding_all rfl
theorem k8QuantNegNoFp8MaxInvKernel_accepted : k8QuantNegNoFp8MaxInvKernel.accepted = true := by with_unfolding_all rfl
theorem k9DequantKernel_accepted : k9DequantKernel.accepted = true := by with_unfolding_all rfl
theorem k9DequantNegWrongGroupKernel_accepted : k9DequantNegWrongGroupKernel.accepted = true := by with_unfolding_all rfl
theorem k9DequantNegNoScaleKernel_accepted : k9DequantNegNoScaleKernel.accepted = true := by with_unfolding_all rfl

theorem k5CeilDivKernel_noncoherentLoadsAccepted :
    k5CeilDivKernel.noncoherentLoadsAccepted = true :=
  noncoherentLoadsAccepted_tileLang _ rfl

theorem k7GatherIndexKernel_noncoherentLoadsAccepted :
    k7GatherIndexKernel.noncoherentLoadsAccepted = true :=
  noncoherentLoadsAccepted_tileLang _ rfl

theorem k8QuantKernel_noncoherentLoadsAccepted :
    k8QuantKernel.noncoherentLoadsAccepted = true :=
  noncoherentLoadsAccepted_tileLang _ rfl

theorem k9DequantKernel_noncoherentLoadsAccepted :
    k9DequantKernel.noncoherentLoadsAccepted = true :=
  noncoherentLoadsAccepted_tileLang _ rfl

#guard k5CeilDivKernel.fastMath == some false
#guard k5CeilDivNegOffByOneKernel.fastMath == some false
#guard k7GatherIndexKernel.fastMath == some false
#guard k7GatherIndexNegDropRowStartKernel.fastMath == some false
#guard k7GatherIndexNegNoTopkDivKernel.fastMath == some false
#guard k8QuantKernel.fastMath == some false
#guard k8QuantNegDropScaleRowGuardKernel.fastMath == some false
#guard k8QuantNegNoFp8MaxInvKernel.fastMath == some false
#guard k9DequantKernel.fastMath == some false
#guard k9DequantNegWrongGroupKernel.fastMath == some false
#guard k9DequantNegNoScaleKernel.fastMath == some false

set_option maxRecDepth 32768

section AcceptedProofs
open private Context Context.prelude Context.expression Context.statement Context.iterator
    callAllowed fits directOK launchOK staticOK statementOK topAllocationOK placeOK valueOK
    argOK indexOK stmtCallsEmpty callsEmpty argCallsEmpty indexCallsEmpty optionsOK parametersOK
    from VeriTile.TileLang.DSL.Accepted
open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer

private theorem callAllowed_empty_1d_i32 (n : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer n]), .pos (.ident `T.int32)] = true := rfl

private theorem callAllowed_empty_2d_bf16 (m n : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer m, .integer n]), .pos (.ident `T.bfloat16)] = true := rfl

private theorem callAllowed_empty_2d_f32 (m n : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)] = true := rfl

private theorem callAllowed_alloc_frag_1d_f32 (k : Nat) :
    callAllowed .tileLang Context.expression [] `T.alloc_fragment
      [.pos (.list [.integer k]), .pos (.ident `T.float32)] = true := rfl

private theorem callAllowed_parallel_1d (k : Nat) :
    callAllowed .tileLang Context.iterator [] `T.Parallel [.pos (.integer k)] = true := rfl

private theorem valueOK_lt_row (m : Nat) :
    valueOK .tileLang Context.expression [] (.binary .lt (.ident `row) (.integer m)) = true := by
  simp [valueOK]; decide

private theorem valueOK_mul_g (k : Nat) :
    valueOK .tileLang Context.expression [] (.binary .mul (.ident `g) (.integer k)) = true := by
  simp [valueOK]; decide

private theorem valueOK_mul_g1 (k : Nat) :
    valueOK .tileLang Context.expression []
      (.binary .mul (.binary .add (.ident `g) (.integer 1)) (.integer k)) = true := by
  simp [valueOK]; decide

private theorem valueOK_add_mul_g_j (k : Nat) :
    valueOK .tileLang Context.expression []
      (.binary .add (.binary .mul (.ident `g) (.integer k)) (.ident `j)) = true := by
  simp [valueOK]; decide

private theorem valueOK_k8_scale_rhs :
    valueOK .tileLang Context.expression []
      (.binary .mul (.index `absmax_frag [.atIndex (.integer 0)])
        (.binary .div (.decimal "1.0") (.decimal "448.0"))) = true := by
  with_unfolding_all rfl

private theorem tma_direct_of_no_copy (p : Program) (f : Procedure)
    (hm : p.mode = .tileLang) (hd : p.definition = .direct f)
    (hno : f.body.any hasCopy = false) :
    p.tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted
  rw [hm, hd]
  simp [checkProcedure, hno]

private theorem valueOK_ge_s (k : Nat) :
    valueOK .tileLang Context.expression [] (.binary .ge (.ident `s) (.integer k)) = true := by
  simp [valueOK]; decide

private theorem valueOK_lt_s (k : Nat) :
    valueOK .tileLang Context.expression [] (.binary .lt (.ident `s) (.integer k)) = true := by
  simp [valueOK]; decide

private theorem valueOK_sub_s (k : Nat) :
    valueOK .tileLang Context.expression [] (.binary .sub (.ident `s) (.integer k)) = true := by
  simp [valueOK]; decide

private theorem valueOK_fdiv_offset (k : Nat) :
    valueOK .tileLang Context.expression [] (.binary .floorDiv (.ident `offset) (.integer k)) = true := by
  simp [valueOK]; decide

private theorem valueOK_fdiv_n (k : Nat) :
    valueOK .tileLang Context.expression [] (.binary .floorDiv (.ident `n) (.integer k)) = true := by
  simp [valueOK]; decide

theorem k5CeilDivBound_accepted (n : Nat) :
    (k5CeilDivBound n).accepted = Bool.true := by
  have htma : (k5CeilDivBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [k5CeilDivBody, hasCopy]
  have hnc : (k5CeilDivBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] k5CeilDivBody) = true := by
    simp only [k5CeilDivBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      List.length, List.all, List.attach, List.attachWith, List.pmap, Bool.and_true]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] k5CeilDivBody) = false := by
    simp [k5CeilDivBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] k5CeilDivBody) =
      [`i, `a, `b] := by
    simp [k5CeilDivBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [k5CeilDivBound, k5CeilDivKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_1d_i32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `A = true from rfl,
    show sourceIdentifier `B = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.int32 = true from rfl]
  with_unfolding_all rfl

theorem k5CeilDivNegOffByOneBound_accepted (n : Nat) :
    (k5CeilDivNegOffByOneBound n).accepted = Bool.true := by
  have htma : (k5CeilDivNegOffByOneBound n).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [k5CeilDivNegOffByOneBody, hasCopy]
  have hnc : (k5CeilDivNegOffByOneBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] k5CeilDivNegOffByOneBody) = true := by
    simp only [k5CeilDivNegOffByOneBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK,
      argOK, List.length, List.all, List.attach, List.attachWith, List.pmap, Bool.and_true]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] k5CeilDivNegOffByOneBody) = false := by
    simp [k5CeilDivNegOffByOneBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] k5CeilDivNegOffByOneBody) =
      [`i, `a, `b] := by
    simp [k5CeilDivNegOffByOneBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [k5CeilDivNegOffByOneBound, k5CeilDivNegOffByOneKernel, optionsOK, parametersOK,
    directOK, staticOK, valueOK, argOK, callAllowed_empty_1d_i32, h1, hno, hasg, stmtCallsEmpty,
    callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any,
    List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten,
    List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `A = true from rfl,
    show sourceIdentifier `B = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.int32 = true from rfl]
  with_unfolding_all rfl

theorem k7GatherIndexBound_accepted (total topk rowStart rowEnd outLen : Nat) :
    (k7GatherIndexBound total topk rowStart rowEnd outLen).accepted = Bool.true := by
  have htma : (k7GatherIndexBound total topk rowStart rowEnd outLen).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [k7GatherIndexBody, hasCopy]
  have hnc : (k7GatherIndexBound total topk rowStart rowEnd outLen).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
        (k7GatherIndexBody topk rowStart rowEnd)) = true := by
    simp only [k7GatherIndexBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      indexOK, valueOK_ge_s, valueOK_lt_s, valueOK_sub_s, valueOK_fdiv_offset,
      List.length, List.all, List.attach, List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
        (k7GatherIndexBody topk rowStart rowEnd)) = false := by
    simp [k7GatherIndexBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
        (k7GatherIndexBody topk rowStart rowEnd)) =
      [`offset, `s] := by
    simp [k7GatherIndexBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [k7GatherIndexBound, k7GatherIndexKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_1d_i32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `ScatterIndex = true from rfl,
    show sourceIdentifier `GatherIndex = true from rfl,
    show sourceValueName `T.int32 = true from rfl]
  with_unfolding_all rfl

theorem k7GatherIndexNegDropRowStartBound_accepted (total topk rowStart rowEnd outLen : Nat) :
    (k7GatherIndexNegDropRowStartBound total topk rowStart rowEnd outLen).accepted = Bool.true := by
  have htma : (k7GatherIndexNegDropRowStartBound total topk rowStart rowEnd outLen).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [k7GatherIndexNegDropRowStartBody, hasCopy]
  have hnc : (k7GatherIndexNegDropRowStartBound total topk rowStart rowEnd outLen).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
        (k7GatherIndexNegDropRowStartBody topk rowStart rowEnd)) = true := by
    simp only [k7GatherIndexNegDropRowStartBody, launchOK, statementOK, topAllocationOK, placeOK,
      valueOK, argOK, indexOK, valueOK_ge_s, valueOK_lt_s, valueOK_fdiv_offset,
      List.length, List.all, List.attach, List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
        (k7GatherIndexNegDropRowStartBody topk rowStart rowEnd)) = false := by
    simp [k7GatherIndexNegDropRowStartBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
        (k7GatherIndexNegDropRowStartBody topk rowStart rowEnd)) =
      [`offset, `s] := by
    simp [k7GatherIndexNegDropRowStartBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [k7GatherIndexNegDropRowStartBound, k7GatherIndexNegDropRowStartKernel, optionsOK,
    parametersOK, directOK, staticOK, valueOK, argOK, callAllowed_empty_1d_i32, h1, hno, hasg,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all,
    List.any, List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map,
    List.flatten, List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false,
    Bool.not_false, Id.run, Pure.pure, show sourceIdentifier `ScatterIndex = true from rfl,
    show sourceIdentifier `GatherIndex = true from rfl,
    show sourceValueName `T.int32 = true from rfl]
  with_unfolding_all rfl

theorem k7GatherIndexNegNoTopkDivBound_accepted (total rowStart rowEnd outLen : Nat) :
    (k7GatherIndexNegNoTopkDivBound total rowStart rowEnd outLen).accepted = Bool.true := by
  have htma : (k7GatherIndexNegNoTopkDivBound total rowStart rowEnd outLen).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [k7GatherIndexNegNoTopkDivBody, hasCopy]
  have hnc : (k7GatherIndexNegNoTopkDivBound total rowStart rowEnd outLen).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
        (k7GatherIndexNegNoTopkDivBody rowStart rowEnd)) = true := by
    simp only [k7GatherIndexNegNoTopkDivBody, launchOK, statementOK, topAllocationOK, placeOK,
      valueOK, argOK, indexOK, valueOK_ge_s, valueOK_lt_s, valueOK_sub_s,
      List.length, List.all, List.attach, List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
        (k7GatherIndexNegNoTopkDivBody rowStart rowEnd)) = false := by
    simp [k7GatherIndexNegNoTopkDivBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer total), .keyword `threads (.integer 1)] [`offset]
        (k7GatherIndexNegNoTopkDivBody rowStart rowEnd)) =
      [`offset, `s] := by
    simp [k7GatherIndexNegNoTopkDivBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [k7GatherIndexNegNoTopkDivBound, k7GatherIndexNegNoTopkDivKernel, optionsOK,
    parametersOK, directOK, staticOK, valueOK, argOK, callAllowed_empty_1d_i32, h1, hno, hasg,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all,
    List.any, List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map,
    List.flatten, List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false,
    Bool.not_false, Id.run, Pure.pure, show sourceIdentifier `ScatterIndex = true from rfl,
    show sourceIdentifier `GatherIndex = true from rfl,
    show sourceValueName `T.int32 = true from rfl]
  with_unfolding_all rfl

theorem k8QuantBound_accepted (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    (k8QuantBound m n numGroups fp8Gsize gridM scaleRows).accepted = Bool.true := by
  have htma : (k8QuantBound m n numGroups fp8Gsize gridM scaleRows).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [k8QuantBody, hasCopy]
  have hnc : (k8QuantBound m n numGroups fp8Gsize gridM scaleRows).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)]
        [`row, `g] (k8QuantBody m fp8Gsize)) = true := by
    simp only [k8QuantBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      indexOK, callAllowed_alloc_frag_1d_f32, callAllowed_parallel_1d, valueOK_lt_row,
      valueOK_mul_g, valueOK_mul_g1, valueOK_add_mul_g_j, valueOK_k8_scale_rhs,
      List.length, List.all, List.attach, List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)]
        [`row, `g] (k8QuantBody m fp8Gsize)) = false := by
    simp [k8QuantBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)]
        [`row, `g] (k8QuantBody m fp8Gsize)) =
      [`row, `g, `group_frag, `absmax_frag, `scale, `j] := by
    simp [k8QuantBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [k8QuantBound, k8QuantKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_2d_f32, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `Input = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceIdentifier `OutScale = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

theorem k8QuantNegDropScaleRowGuardBound_accepted (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    (k8QuantNegDropScaleRowGuardBound m n numGroups fp8Gsize gridM scaleRows).accepted = Bool.true := by
  have htma : (k8QuantNegDropScaleRowGuardBound m n numGroups fp8Gsize gridM scaleRows).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [k8QuantNegDropScaleRowGuardBody, hasCopy]
  have hnc : (k8QuantNegDropScaleRowGuardBound m n numGroups fp8Gsize gridM scaleRows).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)]
        [`row, `g] (k8QuantNegDropScaleRowGuardBody m fp8Gsize)) = true := by
    simp only [k8QuantNegDropScaleRowGuardBody, launchOK, statementOK, topAllocationOK, placeOK,
      valueOK, argOK, indexOK, callAllowed_alloc_frag_1d_f32, callAllowed_parallel_1d,
      valueOK_lt_row, valueOK_mul_g, valueOK_mul_g1, valueOK_add_mul_g_j, valueOK_k8_scale_rhs,
      List.length, List.all, List.attach, List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)]
        [`row, `g] (k8QuantNegDropScaleRowGuardBody m fp8Gsize)) = false := by
    simp [k8QuantNegDropScaleRowGuardBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)]
        [`row, `g] (k8QuantNegDropScaleRowGuardBody m fp8Gsize)) =
      [`row, `g, `group_frag, `absmax_frag, `scale, `j] := by
    simp [k8QuantNegDropScaleRowGuardBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [k8QuantNegDropScaleRowGuardBound, k8QuantNegDropScaleRowGuardKernel, optionsOK,
    parametersOK, directOK, staticOK, valueOK, argOK, callAllowed_empty_2d_f32, h1, hno, hasg,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all,
    List.any, List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map,
    List.flatten, List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false,
    Bool.not_false, Id.run, Pure.pure, show sourceIdentifier `Input = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceIdentifier `OutScale = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

theorem k8QuantNegNoFp8MaxInvBound_accepted (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    (k8QuantNegNoFp8MaxInvBound m n numGroups fp8Gsize gridM scaleRows).accepted = Bool.true := by
  have htma : (k8QuantNegNoFp8MaxInvBound m n numGroups fp8Gsize gridM scaleRows).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [k8QuantNegNoFp8MaxInvBody, hasCopy]
  have hnc : (k8QuantNegNoFp8MaxInvBound m n numGroups fp8Gsize gridM scaleRows).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)]
        [`row, `g] (k8QuantNegNoFp8MaxInvBody m fp8Gsize)) = true := by
    simp only [k8QuantNegNoFp8MaxInvBody, launchOK, statementOK, topAllocationOK, placeOK,
      valueOK, argOK, indexOK, callAllowed_alloc_frag_1d_f32, callAllowed_parallel_1d,
      valueOK_lt_row, valueOK_mul_g, valueOK_mul_g1, valueOK_add_mul_g_j,
      List.length, List.all, List.attach, List.attachWith, List.pmap, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)]
        [`row, `g] (k8QuantNegNoFp8MaxInvBody m fp8Gsize)) = false := by
    simp [k8QuantNegNoFp8MaxInvBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer gridM), .pos (.integer numGroups), .keyword `threads (.integer 128)]
        [`row, `g] (k8QuantNegNoFp8MaxInvBody m fp8Gsize)) =
      [`row, `g, `group_frag, `absmax_frag, `scale, `j] := by
    simp [k8QuantNegNoFp8MaxInvBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [k8QuantNegNoFp8MaxInvBound, k8QuantNegNoFp8MaxInvKernel, optionsOK, parametersOK,
    directOK, staticOK, valueOK, argOK, callAllowed_empty_2d_f32, h1, hno, hasg, stmtCallsEmpty,
    callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any,
    List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten,
    List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `Input = true from rfl,
    show sourceIdentifier `Out = true from rfl, show sourceIdentifier `OutScale = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl,
    show sourceValueName `T.float32 = true from rfl]
  with_unfolding_all rfl

theorem k9DequantBound_accepted (m n numGroups fp8Gsize : Nat) :
    (k9DequantBound m n numGroups fp8Gsize).accepted = Bool.true := by
  have htma : (k9DequantBound m n numGroups fp8Gsize).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [k9DequantBody, hasCopy]
  have hnc : (k9DequantBound m n numGroups fp8Gsize).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
        (k9DequantBody fp8Gsize)) = true := by
    simp only [k9DequantBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK, argOK,
      indexOK, valueOK_fdiv_n,
      List.length, List.all, List.attach, List.attachWith, List.pmap, Bool.and_true]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
        (k9DequantBody fp8Gsize)) = false := by
    simp [k9DequantBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
        (k9DequantBody fp8Gsize)) =
      [`m, `n, `val, `scale] := by
    simp [k9DequantBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [k9DequantBound, k9DequantKernel, optionsOK, parametersOK, directOK, staticOK,
    valueOK, argOK, callAllowed_empty_2d_bf16, h1, hno, hasg, stmtCallsEmpty, callsEmpty,
    argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any, List.attach,
    List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten, List.mapM,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `Input = true from rfl,
    show sourceIdentifier `Scales = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl]
  with_unfolding_all rfl

theorem k9DequantNegWrongGroupBound_accepted (m n numGroups : Nat) :
    (k9DequantNegWrongGroupBound m n numGroups).accepted = Bool.true := by
  have htma : (k9DequantNegWrongGroupBound m n numGroups).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [k9DequantNegWrongGroupBody, hasCopy]
  have hnc : (k9DequantNegWrongGroupBound m n numGroups).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
        k9DequantNegWrongGroupBody) = true := by
    simp only [k9DequantNegWrongGroupBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK,
      argOK, indexOK,
      List.length, List.all, List.attach, List.attachWith, List.pmap, Bool.and_true]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
        k9DequantNegWrongGroupBody) = false := by
    simp [k9DequantNegWrongGroupBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
        k9DequantNegWrongGroupBody) =
      [`m, `n, `val, `scale] := by
    simp [k9DequantNegWrongGroupBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [k9DequantNegWrongGroupBound, k9DequantNegWrongGroupKernel, optionsOK, parametersOK,
    directOK, staticOK, valueOK, argOK, callAllowed_empty_2d_bf16, h1, hno, hasg, stmtCallsEmpty,
    callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any,
    List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten,
    List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `Input = true from rfl,
    show sourceIdentifier `Scales = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl]
  with_unfolding_all rfl

theorem k9DequantNegNoScaleBound_accepted (m n numGroups : Nat) :
    (k9DequantNegNoScaleBound m n numGroups).accepted = Bool.true := by
  have htma : (k9DequantNegNoScaleBound m n numGroups).tmaSourcesAccepted = true := by
    apply tma_direct_of_no_copy _ _ rfl rfl; simp [k9DequantNegNoScaleBody, hasCopy]
  have hnc : (k9DequantNegNoScaleBound m n numGroups).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
        k9DequantNegNoScaleBody) = true := by
    simp only [k9DequantNegNoScaleBody, launchOK, statementOK, topAllocationOK, placeOK, valueOK,
      argOK, indexOK,
      List.length, List.all, List.attach, List.attachWith, List.pmap, Bool.and_true]
    with_unfolding_all rfl
  have hno : stmtCallsEmpty
      (.kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
        k9DequantNegNoScaleBody) = false := by
    simp [k9DequantNegNoScaleBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty]
  have hasg : assignedNames
      (.kernel [.pos (.integer m), .pos (.integer n), .keyword `threads (.integer 1)] [`m, `n]
        k9DequantNegNoScaleBody) =
      [`m, `n, `val] := by
    simp [k9DequantNegNoScaleBody, assignedNames]
  unfold Program.accepted
  rw [htma, hnc]
  simp only [k9DequantNegNoScaleBound, k9DequantNegNoScaleKernel, optionsOK, parametersOK,
    directOK, staticOK, valueOK, argOK, callAllowed_empty_2d_bf16, h1, hno, hasg, stmtCallsEmpty,
    callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all, List.any,
    List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map, List.flatten,
    List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false,
    Id.run, Pure.pure, show sourceIdentifier `Input = true from rfl,
    show sourceIdentifier `Scales = true from rfl, show sourceIdentifier `Out = true from rfl,
    show sourceValueName `T.float32 = true from rfl,
    show sourceValueName `T.bfloat16 = true from rfl]
  with_unfolding_all rfl

end AcceptedProofs

theorem k5CeilDivBound_fastMath (n : Nat) :
    (k5CeilDivBound n).fastMath = some Bool.false := rfl

theorem k5CeilDivNegOffByOneBound_fastMath (n : Nat) :
    (k5CeilDivNegOffByOneBound n).fastMath = some Bool.false := rfl

theorem k7GatherIndexBound_fastMath (total topk rowStart rowEnd outLen : Nat) :
    (k7GatherIndexBound total topk rowStart rowEnd outLen).fastMath = some Bool.false := rfl

theorem k7GatherIndexNegDropRowStartBound_fastMath (total topk rowStart rowEnd outLen : Nat) :
    (k7GatherIndexNegDropRowStartBound total topk rowStart rowEnd outLen).fastMath = some Bool.false := rfl

theorem k7GatherIndexNegNoTopkDivBound_fastMath (total rowStart rowEnd outLen : Nat) :
    (k7GatherIndexNegNoTopkDivBound total rowStart rowEnd outLen).fastMath = some Bool.false := rfl

theorem k8QuantBound_fastMath (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    (k8QuantBound m n numGroups fp8Gsize gridM scaleRows).fastMath = some Bool.false := rfl

theorem k8QuantNegDropScaleRowGuardBound_fastMath (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    (k8QuantNegDropScaleRowGuardBound m n numGroups fp8Gsize gridM scaleRows).fastMath = some Bool.false := rfl

theorem k8QuantNegNoFp8MaxInvBound_fastMath (m n numGroups fp8Gsize gridM scaleRows : Nat) :
    (k8QuantNegNoFp8MaxInvBound m n numGroups fp8Gsize gridM scaleRows).fastMath = some Bool.false := rfl

theorem k9DequantBound_fastMath (m n numGroups fp8Gsize : Nat) :
    (k9DequantBound m n numGroups fp8Gsize).fastMath = some Bool.false := rfl

theorem k9DequantNegWrongGroupBound_fastMath (m n numGroups : Nat) :
    (k9DequantNegWrongGroupBound m n numGroups).fastMath = some Bool.false := rfl

theorem k9DequantNegNoScaleBound_fastMath (m n numGroups : Nat) :
    (k9DequantNegNoScaleBound m n numGroups).fastMath = some Bool.false := rfl

#axiomsClean k5CeilDivKernel_bind
#axiomsClean k5CeilDivNegOffByOneKernel_bind
#axiomsClean k7GatherIndexKernel_bind
#axiomsClean k7GatherIndexNegDropRowStartKernel_bind
#axiomsClean k7GatherIndexNegNoTopkDivKernel_bind
#axiomsClean k8QuantKernel_bind
#axiomsClean k8QuantNegDropScaleRowGuardKernel_bind
#axiomsClean k8QuantNegNoFp8MaxInvKernel_bind
#axiomsClean k9DequantKernel_bind
#axiomsClean k9DequantNegWrongGroupKernel_bind
#axiomsClean k9DequantNegNoScaleKernel_bind
#axiomsClean k5CeilDivKernel_accepted
#axiomsClean k7GatherIndexKernel_accepted
#axiomsClean k8QuantKernel_accepted
#axiomsClean k8QuantNegDropScaleRowGuardKernel_accepted
#axiomsClean k8QuantNegNoFp8MaxInvKernel_accepted
#axiomsClean k9DequantKernel_accepted
#axiomsClean k5CeilDivKernel_noncoherentLoadsAccepted
#axiomsClean k7GatherIndexKernel_noncoherentLoadsAccepted
#axiomsClean k8QuantKernel_noncoherentLoadsAccepted
#axiomsClean k9DequantKernel_noncoherentLoadsAccepted
#axiomsClean k5CeilDivBound_accepted
#axiomsClean k5CeilDivNegOffByOneBound_accepted
#axiomsClean k7GatherIndexBound_accepted
#axiomsClean k7GatherIndexNegDropRowStartBound_accepted
#axiomsClean k7GatherIndexNegNoTopkDivBound_accepted
#axiomsClean k8QuantBound_accepted
#axiomsClean k8QuantNegDropScaleRowGuardBound_accepted
#axiomsClean k8QuantNegNoFp8MaxInvBound_accepted
#axiomsClean k9DequantBound_accepted
#axiomsClean k9DequantNegWrongGroupBound_accepted
#axiomsClean k9DequantNegNoScaleBound_accepted

/--
info: Trust assumptions used by k5CeilDivBound_accepted:
  none
-/
#guard_msgs in #print_trust_assumptions k5CeilDivBound_accepted

/--
info: Trust assumptions used by k7GatherIndexBound_accepted:
  none
-/
#guard_msgs in #print_trust_assumptions k7GatherIndexBound_accepted

/--
info: Trust assumptions used by k8QuantBound_accepted:
  none
-/
#guard_msgs in #print_trust_assumptions k8QuantBound_accepted

/--
info: Trust assumptions used by k9DequantBound_accepted:
  none
-/
#guard_msgs in #print_trust_assumptions k9DequantBound_accepted

end VeriTile.Bench.TileLang.Tutorials.T04Local
