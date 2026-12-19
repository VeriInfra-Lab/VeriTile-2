import VeriTile.TileLang
import VeriTile.TileLang.DSL.Params
import VeriTile.TileLang.DSL.Loops
import VeriTile.TileLang.DSL.TileOps
import VeriTile.TileLang.DSL.Alloc
import VeriTile.Meta.StatementAudit

/-! Native `tilelang { }` quotations of the nanoGPT Linear backward kernels in
`kernels.py` (K-N.8, #205):
1. `dxTemplate` (`linear_bwd_dx`): `ss` pipelined tiled GEMM computing `dX = dY @ W`
   with `transpose_A = False`, `transpose_B = False`, parametric in
   `(M, N, K, block_M, block_N, block_K, num_stages, dtype)`.
2. `dwTemplate` (`linear_bwd_dw`): `ss` pipelined tiled GEMM computing `dW = dY^T @ X`
   with `transpose_A = True`, `transpose_B = False`, parametric in
   `(M, N, K, block_M, block_N, block_K, num_stages, dtype)`.
3. `dbTemplate` (`linear_bwd_db`): tiled column reduction computing `dB[o] = sum_r dY[r, o]`
   via `T.clear`, `T.Serial`, `T.copy`, `T.reduce_sum(..., dim=0, clear=False)`, and epilogue
   `T.copy`, parametric in `(M, N, block_M, block_N, dtype)`.
4. `dxWrongTransTemplate` (`linear_bwd_dx_wrong_trans`): negative control kernel identical
   to `dxTemplate` except flipping `transpose_B = True` on `T.gemm`.

Every template disables fast math (`TL_ENABLE_FAST_MATH: False`), binds all shape,
tile-size, pipeline-stage, and dtype parameters structurally via `Program.bind` (reducing
definitionally to the explicit bound `Program`), passes `Program.accepted = true`
parametrically, elaborates its loops via A3.5 `Program.loops` and unsigned `#102` `LoopForm.erasePipelining` (as in the merged forward),
elaborates its tile operators via A3.6 `Program.tileOps`, and elaborates its shared/fragment
allocations via A3.3 `Program.allocations`. -/
namespace VeriTile.Bench.NanoGPT.Linear.TileLang.Backward

open Lean VeriTile.TileLang VeriTile.Triton

/-! ## Supported input/output storage dtypes (with FP32 accumulation) -/

/-- Supported floating storage dtypes for TileLang Linear backward (`float16`, `bfloat16`,
`float32`), each admitted with a `float32` accumulator in `Ops.gemmDTypes` and `Ops.reduceContract`. -/
inductive LinearDType where
  | fp16
  | bf16
  | fp32
  deriving DecidableEq, Repr

def LinearDType.toTileDType : LinearDType → TileDType
  | .fp16 => .fp16
  | .bf16 => .bf16
  | .fp32 => .fp32

def LinearDType.toFloatDType : LinearDType → FloatDType
  | .fp16 => .fp16
  | .bf16 => .bf16
  | .fp32 => .fp32

def LinearDType.toValue : LinearDType → Value
  | .fp16 => .ident `T.float16
  | .bf16 => .ident `T.bfloat16
  | .fp32 => .ident `T.float32

def LinearDType.toDType : LinearDType → DType
  | .fp16 => .float16
  | .bf16 => .bfloat16
  | .fp32 => .float32

/-! ## Verbatim `tilelang { }` quotations matching `kernels.py` -/

def dxTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def linear_bwd_dx(dY, W, M, N, K, block_M, block_N, block_K, num_stages, dtype=T.float16, accum_dtype=T.float32): {
    dY: T.Tensor([M, N], dtype);
    W: T.Tensor([N, K], dtype);
    dX = T.empty([M, K], dtype);
    with T.Kernel(T.ceildiv(K, block_K), T.ceildiv(M, block_M), threads=128) as (bx, by): {
      A_shared = T.alloc_shared([block_M, block_N], dtype);
      B_shared = T.alloc_shared([block_N, block_K], dtype);
      C_local = T.alloc_fragment([block_M, block_K], accum_dtype);
      T.clear(C_local);
      for ko in T.Pipelined(T.ceildiv(N, block_N), num_stages=num_stages): {
        T.copy(dY[by * block_M : (by + 1) * block_M, ko * block_N : (ko + 1) * block_N], A_shared);
        T.copy(W[ko * block_N : (ko + 1) * block_N, bx * block_K : (bx + 1) * block_K], B_shared);
        T.gemm(A_shared, B_shared, C_local)
      };
      T.copy(C_local, dX[by * block_M : (by + 1) * block_M, bx * block_K : (bx + 1) * block_K])
    };
    return dX
  }
}

def dwTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def linear_bwd_dw(dY, X, M, N, K, block_M, block_N, block_K, num_stages, dtype=T.float16, accum_dtype=T.float32): {
    dY: T.Tensor([M, N], dtype);
    X: T.Tensor([M, K], dtype);
    dW = T.empty([N, K], dtype);
    with T.Kernel(T.ceildiv(K, block_K), T.ceildiv(N, block_N), threads=128) as (bx, by): {
      A_shared = T.alloc_shared([block_M, block_N], dtype);
      B_shared = T.alloc_shared([block_M, block_K], dtype);
      C_local = T.alloc_fragment([block_N, block_K], accum_dtype);
      T.clear(C_local);
      for km in T.Pipelined(T.ceildiv(M, block_M), num_stages=num_stages): {
        T.copy(dY[km * block_M : (km + 1) * block_M, by * block_N : (by + 1) * block_N], A_shared);
        T.copy(X[km * block_M : (km + 1) * block_M, bx * block_K : (bx + 1) * block_K], B_shared);
        T.gemm(A_shared, B_shared, C_local, transpose_A=True)
      };
      T.copy(C_local, dW[by * block_N : (by + 1) * block_N, bx * block_K : (bx + 1) * block_K])
    };
    return dW
  }
}

def dbTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def linear_bwd_db(dY, M, N, block_M, block_N, dtype=T.float16, accum_dtype=T.float32): {
    dY: T.Tensor([M, N], dtype);
    dB = T.empty([N], dtype);
    with T.Kernel(T.ceildiv(N, block_N), threads=128) as bx: {
      dY_shared = T.alloc_shared([block_M, block_N], dtype);
      db_local = T.alloc_fragment([block_N], accum_dtype);
      T.clear(db_local);
      for km in T.Serial(T.ceildiv(M, block_M)): {
        T.copy(dY[km * block_M : (km + 1) * block_M, bx * block_N : (bx + 1) * block_N], dY_shared);
        T.reduce_sum(dY_shared, db_local, dim=0, clear=False)
      };
      T.copy(db_local, dB[bx * block_N : (bx + 1) * block_N])
    };
    return dB
  }
}

def dxWrongTransTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def linear_bwd_dx_wrong_trans(dY, W, M, N, K, block_M, block_N, block_K, num_stages, dtype=T.float16, accum_dtype=T.float32): {
    dY: T.Tensor([M, N], dtype);
    W: T.Tensor([N, K], dtype);
    dX = T.empty([M, K], dtype);
    with T.Kernel(T.ceildiv(K, block_K), T.ceildiv(M, block_M), threads=128) as (bx, by): {
      A_shared = T.alloc_shared([block_M, block_N], dtype);
      B_shared = T.alloc_shared([block_N, block_K], dtype);
      C_local = T.alloc_fragment([block_M, block_K], accum_dtype);
      T.clear(C_local);
      for ko in T.Pipelined(T.ceildiv(N, block_N), num_stages=num_stages): {
        T.copy(dY[by * block_M : (by + 1) * block_M, ko * block_N : (ko + 1) * block_N], A_shared);
        T.copy(W[ko * block_N : (ko + 1) * block_N, bx * block_K : (bx + 1) * block_K], B_shared);
        T.gemm(A_shared, B_shared, C_local, transpose_B=True)
      };
      T.copy(C_local, dX[by * block_M : (by + 1) * block_M, bx * block_K : (bx + 1) * block_K])
    };
    return dX
  }
}

/-! ## Structural specialization at symbolic `(M, N, K, block_M, block_N, block_K, num_stages, dtype)` -/

def dxAt (m n k blockM blockN blockK numStages : Nat) (d : LinearDType := .fp16) :
    Except String Program :=
  dxTemplate.bind
    [(`M, .integer m), (`N, .integer n), (`K, .integer k),
     (`block_M, .integer blockM), (`block_N, .integer blockN), (`block_K, .integer blockK),
     (`num_stages, .integer numStages), (`dtype, d.toValue), (`accum_dtype, .ident `T.float32)]

def dwAt (m n k blockM blockN blockK numStages : Nat) (d : LinearDType := .fp16) :
    Except String Program :=
  dwTemplate.bind
    [(`M, .integer m), (`N, .integer n), (`K, .integer k),
     (`block_M, .integer blockM), (`block_N, .integer blockN), (`block_K, .integer blockK),
     (`num_stages, .integer numStages), (`dtype, d.toValue), (`accum_dtype, .ident `T.float32)]

def dbAt (m n blockM blockN : Nat) (d : LinearDType := .fp16) :
    Except String Program :=
  dbTemplate.bind
    [(`M, .integer m), (`N, .integer n),
     (`block_M, .integer blockM), (`block_N, .integer blockN),
     (`dtype, d.toValue), (`accum_dtype, .ident `T.float32)]

def dxWrongTransAt (m n k blockM blockN blockK numStages : Nat) (d : LinearDType := .fp16) :
    Except String Program :=
  dxWrongTransTemplate.bind
    [(`M, .integer m), (`N, .integer n), (`K, .integer k),
     (`block_M, .integer blockM), (`block_N, .integer blockN), (`block_K, .integer blockK),
     (`num_stages, .integer numStages), (`dtype, d.toValue), (`accum_dtype, .ident `T.float32)]

/-- Half-open 2D tile slice `buf[idx1 * blk1 : (idx1 + 1) * blk1, idx2 * blk2 : (idx2 + 1) * blk2]`. -/
def tileSlice2D (buf idx1 : Name) (blk1 : Nat) (idx2 : Name) (blk2 : Nat) : Value :=
  .index buf
    [ .slice (some (.binary .mul (.ident idx1) (.integer blk1)))
             (some (.binary .mul (.binary .add (.ident idx1) (.integer 1)) (.integer blk1))),
      .slice (some (.binary .mul (.ident idx2) (.integer blk2)))
             (some (.binary .mul (.binary .add (.ident idx2) (.integer 1)) (.integer blk2))) ]

/-- Half-open 1D tile slice `buf[idx * blk : (idx + 1) * blk]`. -/
def tileSlice1D (buf idx : Name) (blk : Nat) : Value :=
  .index buf
    [ .slice (some (.binary .mul (.ident idx) (.integer blk)))
             (some (.binary .mul (.binary .add (.ident idx) (.integer 1)) (.integer blk))) ]

/-- K-loop body of `linear_bwd_dx` (`transB = false`) and `linear_bwd_dx_wrong_trans` (`transB = true`). -/
def dxLoopBody (blockM blockN blockK : Nat) (transB : Bool := false) : List Statement :=
  let gemmArgs : List Argument :=
    if transB then
      [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local),
       .keyword `transpose_B (.boolean true)]
    else
      [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]
  [ .invoke `T.copy [.pos (tileSlice2D `dY `by blockM `ko blockN), .pos (.ident `A_shared)],
    .invoke `T.copy [.pos (tileSlice2D `W `ko blockN `bx blockK), .pos (.ident `B_shared)],
    .invoke `T.gemm gemmArgs ]

/-- Device launch body of `linear_bwd_dx` (`transB = false`) or `linear_bwd_dx_wrong_trans` (`transB = true`). -/
def dxBody (n blockM blockN blockK numStages : Nat) (d : LinearDType) (transB : Bool := false) :
    List Statement :=
  [ .assign (.variable `A_shared) (.call `T.alloc_shared [.pos (.list [.integer blockM, .integer blockN]), .pos d.toValue]),
    .assign (.variable `B_shared) (.call `T.alloc_shared [.pos (.list [.integer blockN, .integer blockK]), .pos d.toValue]),
    .assign (.variable `C_local) (.call `T.alloc_fragment [.pos (.list [.integer blockM, .integer blockK]), .pos (.ident `T.float32)]),
    .invoke `T.clear [.pos (.ident `C_local)],
    .loop [`ko] `T.Pipelined
      [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
       .keyword `num_stages (.integer numStages)]
      (dxLoopBody blockM blockN blockK transB),
    .invoke `T.copy [.pos (.ident `C_local), .pos (tileSlice2D `dX `by blockM `bx blockK)] ]

/-- Explicit bound `Program` for `linear_bwd_dx`. -/
def dxKernel (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) : Program :=
  { dxTemplate with
    definition := .direct ⟨`linear_bwd_dx, [.required `dY, .required `W], [
      .annotate `dY (.list [.integer m, .integer n]) d.toValue,
      .annotate `W (.list [.integer n, .integer k]) d.toValue,
      .assign (.variable `dX) (.call `T.empty [.pos (.list [.integer m, .integer k]), .pos d.toValue]),
      .kernel
        [ .pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
          .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
          .keyword `threads (.integer 128) ]
        [`bx, `by]
        (dxBody n blockM blockN blockK numStages d false),
      .ret (.ident `dX)
    ]⟩ }

/-- Explicit bound `Program` for `linear_bwd_dx_wrong_trans` (negative control: `transpose_B=True`). -/
def dxWrongTransKernel (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) : Program :=
  { dxWrongTransTemplate with
    definition := .direct ⟨`linear_bwd_dx_wrong_trans, [.required `dY, .required `W], [
      .annotate `dY (.list [.integer m, .integer n]) d.toValue,
      .annotate `W (.list [.integer n, .integer k]) d.toValue,
      .assign (.variable `dX) (.call `T.empty [.pos (.list [.integer m, .integer k]), .pos d.toValue]),
      .kernel
        [ .pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
          .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
          .keyword `threads (.integer 128) ]
        [`bx, `by]
        (dxBody n blockM blockN blockK numStages d true),
      .ret (.ident `dX)
    ]⟩ }

/-- K-loop body of `linear_bwd_dw` (`transA = true` in the valid kernel; `false` for mutation control). -/
def dwLoopBody (blockM blockN blockK : Nat) (transA : Bool := true) : List Statement :=
  let gemmArgs : List Argument :=
    if transA then
      [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local),
       .keyword `transpose_A (.boolean true)]
    else
      [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]
  [ .invoke `T.copy [.pos (tileSlice2D `dY `km blockM `by blockN), .pos (.ident `A_shared)],
    .invoke `T.copy [.pos (tileSlice2D `X `km blockM `bx blockK), .pos (.ident `B_shared)],
    .invoke `T.gemm gemmArgs ]

/-- Device launch body of `linear_bwd_dw`. -/
def dwBody (m blockM blockN blockK numStages : Nat) (d : LinearDType) (transA : Bool := true) :
    List Statement :=
  [ .assign (.variable `A_shared) (.call `T.alloc_shared [.pos (.list [.integer blockM, .integer blockN]), .pos d.toValue]),
    .assign (.variable `B_shared) (.call `T.alloc_shared [.pos (.list [.integer blockM, .integer blockK]), .pos d.toValue]),
    .assign (.variable `C_local) (.call `T.alloc_fragment [.pos (.list [.integer blockN, .integer blockK]), .pos (.ident `T.float32)]),
    .invoke `T.clear [.pos (.ident `C_local)],
    .loop [`km] `T.Pipelined
      [.pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
       .keyword `num_stages (.integer numStages)]
      (dwLoopBody blockM blockN blockK transA),
    .invoke `T.copy [.pos (.ident `C_local), .pos (tileSlice2D `dW `by blockN `bx blockK)] ]

/-- Explicit bound `Program` for `linear_bwd_dw`. -/
def dwKernel (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) : Program :=
  { dwTemplate with
    definition := .direct ⟨`linear_bwd_dw, [.required `dY, .required `X], [
      .annotate `dY (.list [.integer m, .integer n]) d.toValue,
      .annotate `X (.list [.integer m, .integer k]) d.toValue,
      .assign (.variable `dW) (.call `T.empty [.pos (.list [.integer n, .integer k]), .pos d.toValue]),
      .kernel
        [ .pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
          .pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
          .keyword `threads (.integer 128) ]
        [`bx, `by]
        (dwBody m blockM blockN blockK numStages d true),
      .ret (.ident `dW)
    ]⟩ }

/-- Serial reduction loop body of `linear_bwd_db` (`clearFlag = false` in valid kernel; `true` for mutation control). -/
def dbLoopBody (blockM blockN : Nat) (clearFlag : Bool := false) : List Statement :=
  [ .invoke `T.copy [.pos (tileSlice2D `dY `km blockM `bx blockN), .pos (.ident `dY_shared)],
    .invoke `T.reduce_sum
      [.pos (.ident `dY_shared), .pos (.ident `db_local),
       .keyword `dim (.integer 0), .keyword `clear (.boolean clearFlag)] ]

/-- Device launch body of `linear_bwd_db`. -/
def dbBody (m blockM blockN : Nat) (d : LinearDType) (clearFlag : Bool := false) :
    List Statement :=
  [ .assign (.variable `dY_shared) (.call `T.alloc_shared [.pos (.list [.integer blockM, .integer blockN]), .pos d.toValue]),
    .assign (.variable `db_local) (.call `T.alloc_fragment [.pos (.list [.integer blockN]), .pos (.ident `T.float32)]),
    .invoke `T.clear [.pos (.ident `db_local)],
    .loop [`km] `T.Serial [.pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)])]
      (dbLoopBody blockM blockN clearFlag),
    .invoke `T.copy [.pos (.ident `db_local), .pos (tileSlice1D `dB `bx blockN)] ]

/-- Explicit bound `Program` for `linear_bwd_db`. -/
def dbKernel (m n blockM blockN : Nat) (d : LinearDType) : Program :=
  { dbTemplate with
    definition := .direct ⟨`linear_bwd_db, [.required `dY], [
      .annotate `dY (.list [.integer m, .integer n]) d.toValue,
      .assign (.variable `dB) (.call `T.empty [.pos (.list [.integer n]), .pos d.toValue]),
      .kernel
        [ .pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
          .keyword `threads (.integer 128) ]
        [`bx]
        (dbBody m blockM blockN d false),
      .ret (.ident `dB)
    ]⟩ }

/-! ## Definitional structural-binding theorems -/

theorem dxAt_eq (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    dxAt m n k blockM blockN blockK numStages d =
      .ok (dxKernel m n k blockM blockN blockK numStages d) := by
  cases d <;> rfl

theorem dwAt_eq (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    dwAt m n k blockM blockN blockK numStages d =
      .ok (dwKernel m n k blockM blockN blockK numStages d) := by
  cases d <;> rfl

theorem dbAt_eq (m n blockM blockN : Nat) (d : LinearDType) :
    dbAt m n blockM blockN d = .ok (dbKernel m n blockM blockN d) := by
  cases d <;> rfl

theorem dxWrongTransAt_eq (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    dxWrongTransAt m n k blockM blockN blockK numStages d =
      .ok (dxWrongTransKernel m n k blockM blockN blockK numStages d) := by
  cases d <;> rfl

/-! ## Parametric `fastMath = some false` and `accepted = true` proofs -/

theorem dxKernel_fastMath (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dxKernel m n k blockM blockN blockK numStages d).fastMath = some false := by
  cases d <;> with_unfolding_all rfl

theorem dwKernel_fastMath (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dwKernel m n k blockM blockN blockK numStages d).fastMath = some false := by
  cases d <;> with_unfolding_all rfl

theorem dbKernel_fastMath (m n blockM blockN : Nat) (d : LinearDType) :
    (dbKernel m n blockM blockN d).fastMath = some false := by
  cases d <;> with_unfolding_all rfl

theorem dxWrongTransKernel_fastMath (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dxWrongTransKernel m n k blockM blockN blockK numStages d).fastMath = some false := by
  cases d <;> with_unfolding_all rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem dxKernel_tma (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dxKernel m n k blockM blockN blockK numStages d).tmaSourcesAccepted = true := by
  simp [Program.tmaSourcesAccepted, dxKernel, dxTemplate, dxBody, dxLoopBody, checkProcedure, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem dxWrongTransKernel_tma (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dxWrongTransKernel m n k blockM blockN blockK numStages d).tmaSourcesAccepted = true := by
  simp [Program.tmaSourcesAccepted, dxWrongTransKernel, dxWrongTransTemplate, dxBody, dxLoopBody,
    checkProcedure, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem dwKernel_tma (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dwKernel m n k blockM blockN blockK numStages d).tmaSourcesAccepted = true := by
  simp [Program.tmaSourcesAccepted, dwKernel, dwTemplate, dwBody, dwLoopBody, checkProcedure, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem dbKernel_tma (m n blockM blockN : Nat) (d : LinearDType) :
    (dbKernel m n blockM blockN d).tmaSourcesAccepted = true := by
  simp [Program.tmaSourcesAccepted, dbKernel, dbTemplate, dbBody, dbLoopBody, checkProcedure, hasCopy]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem valueOK_int (c) (x : Nat) : valueOK .tileLang c [] (.integer x) = true := by
  simp [valueOK]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem callsEmpty_int (x : Nat) : callsEmpty (.integer x) = false := by
  simp [callsEmpty]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem callsEmpty_dtype (d : LinearDType) : callsEmpty d.toValue = false := by
  cases d <;> with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem valueOK_dtype (c) (d : LinearDType) : valueOK .tileLang c [] d.toValue = true := by
  cases d <;> cases c <;> with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_ann2 (nm : Name) (a b : Nat) (d : LinearDType)
    (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang (.annotate nm (.list [.integer a, .integer b]) d.toValue) = true := by
  simp [staticOK, valueOK, valueOK_int, valueOK_dtype, hnm]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_empty2 (nm : Name) (a b : Nat) (d : LinearDType)
    (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang
      (.assign (.variable nm) (.call `T.empty [.pos (.list [.integer a, .integer b]), .pos d.toValue])) = true := by
  cases d <;> (
    simp only [LinearDType.toValue, staticOK, hnm, Bool.true_and, valueOK, argOK, valueOK_int,
      List.attach, List.attachWith, List.pmap, List.all, Bool.and_true]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_empty1 (nm : Name) (a : Nat) (d : LinearDType)
    (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang
      (.assign (.variable nm) (.call `T.empty [.pos (.list [.integer a]), .pos d.toValue])) = true := by
  cases d <;> (
    simp only [LinearDType.toValue, staticOK, hnm, Bool.true_and, valueOK, argOK, valueOK_int,
      List.attach, List.attachWith, List.pmap, List.all, Bool.and_true]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_kernel (args : List Argument) (bs : List Name) (body : List Statement) :
    staticOK .tileLang (.kernel args bs body) = false := by
  simp [staticOK]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem stmtCallsEmpty_dx (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (transB : Bool) :
    stmtCallsEmpty
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
         .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (dxBody n blockM blockN blockK numStages d transB)) = false := by
  cases transB <;> cases d <;> (
    simp only [dxBody, dxLoopBody, tileSlice2D, LinearDType.toValue,
      ↓reduceIte, Bool.false_eq_true, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty,
      callsEmpty_int, List.attach, List.attachWith, List.pmap, List.any,
      Bool.or_false, Bool.false_or]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem stmtCallsEmpty_dw (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (transA : Bool) :
    stmtCallsEmpty
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
         .pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (dwBody m blockM blockN blockK numStages d transA)) = false := by
  cases transA <;> cases d <;> (
    simp only [dwBody, dwLoopBody, tileSlice2D, LinearDType.toValue,
      ↓reduceIte, Bool.false_eq_true, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty,
      callsEmpty_int, List.attach, List.attachWith, List.pmap, List.any,
      Bool.or_false, Bool.false_or]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem stmtCallsEmpty_db (m n blockM blockN : Nat)
    (d : LinearDType) (clearFlag : Bool) :
    stmtCallsEmpty
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .keyword `threads (.integer 128)]
        [`bx]
        (dbBody m blockM blockN d clearFlag)) = false := by
  cases clearFlag <;> cases d <;> (
    simp only [dbBody, dbLoopBody, tileSlice2D, tileSlice1D, LinearDType.toValue,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty,
      callsEmpty_int, List.attach, List.attachWith, List.pmap, List.any,
      Bool.or_false, Bool.false_or]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem launchOK_dx (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (transB : Bool) :
    launchOK .tileLang []
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
         .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (dxBody n blockM blockN blockK numStages d transB)) = true := by
  cases transB <;> cases d <;> (
    simp only [launchOK, dxBody, dxLoopBody, tileSlice2D, LinearDType.toValue,
      ↓reduceIte, Bool.false_eq_true, statementOK, topAllocationOK,
      valueOK, argOK, indexOK, valueOK_int, List.attach, List.attachWith, List.pmap, List.all,
      Bool.and_true, Bool.true_and]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem launchOK_dw (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (transA : Bool) :
    launchOK .tileLang []
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
         .pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (dwBody m blockM blockN blockK numStages d transA)) = true := by
  cases transA <;> cases d <;> (
    simp only [launchOK, dwBody, dwLoopBody, tileSlice2D, LinearDType.toValue,
      ↓reduceIte, Bool.false_eq_true, statementOK, topAllocationOK,
      valueOK, argOK, indexOK, valueOK_int, List.attach, List.attachWith, List.pmap, List.all,
      Bool.and_true, Bool.true_and]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem launchOK_db (m n blockM blockN : Nat) (d : LinearDType) (clearFlag : Bool) :
    launchOK .tileLang []
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .keyword `threads (.integer 128)]
        [`bx]
        (dbBody m blockM blockN d clearFlag)) = true := by
  cases clearFlag <;> cases d <;> (
    simp only [launchOK, dbBody, dbLoopBody, tileSlice2D, tileSlice1D, LinearDType.toValue,
      statementOK, topAllocationOK, valueOK, argOK, indexOK, valueOK_int,
      List.attach, List.attachWith, List.pmap, List.all,
      Bool.and_true, Bool.true_and]
    with_unfolding_all rfl)

private theorem assignedNames_dx (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (transB : Bool) :
    assignedNames
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
         .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (dxBody n blockM blockN blockK numStages d transB)) =
      [`bx, `by, `A_shared, `B_shared, `C_local, `ko] := by
  cases transB <;> simp [dxBody, dxLoopBody, assignedNames]

private theorem assignedNames_dw (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (transA : Bool) :
    assignedNames
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
         .pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (dwBody m blockM blockN blockK numStages d transA)) =
      [`bx, `by, `A_shared, `B_shared, `C_local, `km] := by
  cases transA <;> simp [dwBody, dwLoopBody, assignedNames]

private theorem assignedNames_db (m n blockM blockN : Nat) (d : LinearDType) (clearFlag : Bool) :
    assignedNames
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .keyword `threads (.integer 128)]
        [`bx]
        (dbBody m blockM blockN d clearFlag)) =
      [`bx, `dY_shared, `db_local, `km] := by
  simp [dbBody, dbLoopBody, assignedNames]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK
  from VeriTile.TileLang.DSL.Accepted in
private theorem accepted_of_direct (p : Program) (name : Name) (params : List Parameter)
    (body : List Statement)
    (hmode : p.mode = .tileLang)
    (htma : p.tmaSourcesAccepted = true)
    (hnc : p.noncoherentLoadsAccepted = true)
    (hlay : p.layouts = [])
    (hjit : p.jit = some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) false])
    (hdef : p.definition = .direct ⟨name, params, body⟩)
    (hname : sourceIdentifier name = true)
    (hparams : parametersOK .tileLang params = true)
    (hdir : directOK .tileLang [] ⟨name, params, body⟩ = true) :
    p.accepted = true := by
  unfold Program.accepted
  rw [htma, hnc, hlay, hjit, hdef, hmode]
  simp only [Id.run, pure, List.map, List.all, List.any, Option.getD_some,
    Bool.and_true, Bool.true_and, Bool.not_false, hname, hparams, hdir]
  have hopt : optionsOK [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) false] = true := by
    decide
  have hnd : ([] : List Name).Nodup := List.nodup_nil
  simp only [hopt, hnd, decide_true, Bool.and_self, ↓reduceIte]
  rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty parametersOK
  from VeriTile.TileLang.DSL.Accepted in
theorem dxKernel_accepted (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dxKernel m n k blockM blockN blockK numStages d).accepted = true := by
  have htma := dxKernel_tma m n k blockM blockN blockK numStages d
  have hnc : (dxKernel m n k blockM blockN blockK numStages d).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdY := staticOK_ann2 `dY m n d (by decide)
  have hW := staticOK_ann2 `W n k d (by decide)
  have hdX := staticOK_empty2 `dX m k d (by decide)
  have hlaunch := launchOK_dx m n k blockM blockN blockK numStages d false
  have hempty := stmtCallsEmpty_dx m n k blockM blockN blockK numStages d false
  have hassign := assignedNames_dx m n k blockM blockN blockK numStages d false
  refine accepted_of_direct _ `linear_bwd_dx [.required `dY, .required `W] _
    rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
  simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, hdY, hW, hdX, staticOK_kernel, hlaunch, hempty,
    List.takeWhile, List.drop, List.length, List.filterMap, List.all,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int, callsEmpty_dtype,
    List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
  with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty parametersOK
  from VeriTile.TileLang.DSL.Accepted in
theorem dxWrongTransKernel_accepted (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dxWrongTransKernel m n k blockM blockN blockK numStages d).accepted = true := by
  have htma := dxWrongTransKernel_tma m n k blockM blockN blockK numStages d
  have hnc : (dxWrongTransKernel m n k blockM blockN blockK numStages d).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdY := staticOK_ann2 `dY m n d (by decide)
  have hW := staticOK_ann2 `W n k d (by decide)
  have hdX := staticOK_empty2 `dX m k d (by decide)
  have hlaunch := launchOK_dx m n k blockM blockN blockK numStages d true
  have hempty := stmtCallsEmpty_dx m n k blockM blockN blockK numStages d true
  have hassign := assignedNames_dx m n k blockM blockN blockK numStages d true
  refine accepted_of_direct _ `linear_bwd_dx_wrong_trans [.required `dY, .required `W] _
    rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
  simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, hdY, hW, hdX, staticOK_kernel, hlaunch, hempty,
    List.takeWhile, List.drop, List.length, List.filterMap, List.all,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int, callsEmpty_dtype,
    List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
  with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty parametersOK
  from VeriTile.TileLang.DSL.Accepted in
theorem dwKernel_accepted (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dwKernel m n k blockM blockN blockK numStages d).accepted = true := by
  have htma := dwKernel_tma m n k blockM blockN blockK numStages d
  have hnc : (dwKernel m n k blockM blockN blockK numStages d).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdY := staticOK_ann2 `dY m n d (by decide)
  have hX := staticOK_ann2 `X m k d (by decide)
  have hdW := staticOK_empty2 `dW n k d (by decide)
  have hlaunch := launchOK_dw m n k blockM blockN blockK numStages d true
  have hempty := stmtCallsEmpty_dw m n k blockM blockN blockK numStages d true
  have hassign := assignedNames_dw m n k blockM blockN blockK numStages d true
  refine accepted_of_direct _ `linear_bwd_dw [.required `dY, .required `X] _
    rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
  simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, hdY, hX, hdW, staticOK_kernel, hlaunch, hempty,
    List.takeWhile, List.drop, List.length, List.filterMap, List.all,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int, callsEmpty_dtype,
    List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
  with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty parametersOK
  from VeriTile.TileLang.DSL.Accepted in
theorem dbKernel_accepted (m n blockM blockN : Nat) (d : LinearDType) :
    (dbKernel m n blockM blockN d).accepted = true := by
  have htma := dbKernel_tma m n blockM blockN d
  have hnc : (dbKernel m n blockM blockN d).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdY := staticOK_ann2 `dY m n d (by decide)
  have hdB := staticOK_empty1 `dB n d (by decide)
  have hlaunch := launchOK_db m n blockM blockN d false
  have hempty := stmtCallsEmpty_db m n blockM blockN d false
  have hassign := assignedNames_db m n blockM blockN d false
  refine accepted_of_direct _ `linear_bwd_db [.required `dY] _
    rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
  simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, hdY, hdB, staticOK_kernel, hlaunch, hempty,
    List.takeWhile, List.drop, List.length, List.filterMap, List.all,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int, callsEmpty_dtype,
    List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
  with_unfolding_all rfl

/-! ## Mutated AST variants for live AST-mutation negative controls -/

/-- Mutated `dwKernel` with `transpose_A=True` dropped (used to prove live AST mutation detection). -/
def dwNoTransKernel (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) : Program :=
  { dwTemplate with
    definition := .direct ⟨`linear_bwd_dw, [.required `dY, .required `X], [
      .annotate `dY (.list [.integer m, .integer n]) d.toValue,
      .annotate `X (.list [.integer m, .integer k]) d.toValue,
      .assign (.variable `dW) (.call `T.empty [.pos (.list [.integer n, .integer k]), .pos d.toValue]),
      .kernel
        [ .pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
          .pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
          .keyword `threads (.integer 128) ]
        [`bx, `by]
        (dwBody m blockM blockN blockK numStages d false),
      .ret (.ident `dW)
    ]⟩ }

/-- Mutated `dbKernel` with `clear=True` instead of `clear=False` on `T.reduce_sum`. -/
def dbClearTrueKernel (m n blockM blockN : Nat) (d : LinearDType) : Program :=
  { dbTemplate with
    definition := .direct ⟨`linear_bwd_db, [.required `dY], [
      .annotate `dY (.list [.integer m, .integer n]) d.toValue,
      .assign (.variable `dB) (.call `T.empty [.pos (.list [.integer n]), .pos d.toValue]),
      .kernel
        [ .pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
          .keyword `threads (.integer 128) ]
        [`bx]
        (dbBody m blockM blockN d true),
      .ret (.ident `dB)
    ]⟩ }

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty parametersOK
  from VeriTile.TileLang.DSL.Accepted in
theorem dwNoTransKernel_accepted (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dwNoTransKernel m n k blockM blockN blockK numStages d).accepted = true := by
  have htma : (dwNoTransKernel m n k blockM blockN blockK numStages d).tmaSourcesAccepted = true := by
    simp [Program.tmaSourcesAccepted, dwNoTransKernel, dwTemplate, dwBody, dwLoopBody, checkProcedure, hasCopy]
  have hnc : (dwNoTransKernel m n k blockM blockN blockK numStages d).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdY := staticOK_ann2 `dY m n d (by decide)
  have hX := staticOK_ann2 `X m k d (by decide)
  have hdW := staticOK_empty2 `dW n k d (by decide)
  have hlaunch := launchOK_dw m n k blockM blockN blockK numStages d false
  have hempty := stmtCallsEmpty_dw m n k blockM blockN blockK numStages d false
  have hassign := assignedNames_dw m n k blockM blockN blockK numStages d false
  refine accepted_of_direct _ `linear_bwd_dw [.required `dY, .required `X] _
    rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
  simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, hdY, hX, hdW, staticOK_kernel, hlaunch, hempty,
    List.takeWhile, List.drop, List.length, List.filterMap, List.all,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int, callsEmpty_dtype,
    List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
  with_unfolding_all rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty parametersOK
  from VeriTile.TileLang.DSL.Accepted in
theorem dbClearTrueKernel_accepted (m n blockM blockN : Nat) (d : LinearDType) :
    (dbClearTrueKernel m n blockM blockN d).accepted = true := by
  have htma : (dbClearTrueKernel m n blockM blockN d).tmaSourcesAccepted = true := by
    simp [Program.tmaSourcesAccepted, dbClearTrueKernel, dbTemplate, dbBody, dbLoopBody, checkProcedure, hasCopy]
  have hnc : (dbClearTrueKernel m n blockM blockN d).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdY := staticOK_ann2 `dY m n d (by decide)
  have hdB := staticOK_empty1 `dB n d (by decide)
  have hlaunch := launchOK_db m n blockM blockN d true
  have hempty := stmtCallsEmpty_db m n blockM blockN d true
  have hassign := assignedNames_db m n blockM blockN d true
  refine accepted_of_direct _ `linear_bwd_db [.required `dY] _
    rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
  simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, hdY, hdB, staticOK_kernel, hlaunch, hempty,
    List.takeWhile, List.drop, List.length, List.filterMap, List.all,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int, callsEmpty_dtype,
    List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
  with_unfolding_all rfl

/-! ## A3.5 `Program.loops` / `erasePipelining`, A3.6 `Program.tileOps`, A3.3 `Program.allocations` -/

def dxLoopForm (n blockM blockN blockK numStages : Nat) (transB : Bool := false) : LoopForm :=
  { schedule := .pipelined (.integer numStages)
    ranges := [⟨`ko, .integer 0, .call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)], .integer 1⟩]
    body := dxLoopBody blockM blockN blockK transB }

def dxLoopSerialForm (n blockM blockN blockK : Nat) (transB : Bool := false) : LoopForm :=
  { schedule := .serial
    ranges := [⟨`ko, .integer 0, .call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)], .integer 1⟩]
    body := dxLoopBody blockM blockN blockK transB }

def dwLoopForm (m blockM blockN blockK numStages : Nat) : LoopForm :=
  { schedule := .pipelined (.integer numStages)
    ranges := [⟨`km, .integer 0, .call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)], .integer 1⟩]
    body := dwLoopBody blockM blockN blockK true }

def dwLoopSerialForm (m blockM blockN blockK : Nat) : LoopForm :=
  { schedule := .serial
    ranges := [⟨`km, .integer 0, .call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)], .integer 1⟩]
    body := dwLoopBody blockM blockN blockK true }

def dbLoopForm (m blockM blockN : Nat) : LoopForm :=
  { schedule := .serial
    ranges := [⟨`km, .integer 0, .call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)], .integer 1⟩]
    body := dbLoopBody blockM blockN false }

theorem dxKernel_loops (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dxKernel m n k blockM blockN blockK numStages d).loops =
      .ok [dxLoopForm n blockM blockN blockK numStages false] := by
  have hacc := dxKernel_accepted m n k blockM blockN blockK numStages d
  unfold Program.loops
  rw [hacc]
  simp only [dxKernel, dxBody, dxLoopBody, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.nil_append, Statement.loops, List.attach, List.attachWith, List.pmap,
    bind, Except.bind, pure, Except.pure]
  with_unfolding_all rfl

theorem dxKernel_erasePipelining_eq_serial (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) :
    ((dxKernel m n k blockM blockN blockK numStages d).loops).map
      (List.map LoopForm.erasePipelining) =
      .ok [dxLoopSerialForm n blockM blockN blockK false] := by
  rw [dxKernel_loops]; rfl

theorem dwKernel_loops (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dwKernel m n k blockM blockN blockK numStages d).loops =
      .ok [dwLoopForm m blockM blockN blockK numStages] := by
  have hacc := dwKernel_accepted m n k blockM blockN blockK numStages d
  unfold Program.loops
  rw [hacc]
  simp only [dwKernel, dwBody, dwLoopBody, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.nil_append, Statement.loops, List.attach, List.attachWith, List.pmap,
    bind, Except.bind, pure, Except.pure]
  with_unfolding_all rfl

theorem dwKernel_erasePipelining_eq_serial (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) :
    ((dwKernel m n k blockM blockN blockK numStages d).loops).map
      (List.map LoopForm.erasePipelining) =
      .ok [dwLoopSerialForm m blockM blockN blockK] := by
  rw [dwKernel_loops]; rfl

theorem dbKernel_loops (m n blockM blockN : Nat) (d : LinearDType) :
    (dbKernel m n blockM blockN d).loops = .ok [dbLoopForm m blockM blockN] := by
  have hacc := dbKernel_accepted m n blockM blockN d
  unfold Program.loops
  rw [hacc]
  simp only [dbKernel, dbBody, dbLoopBody, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.nil_append, Statement.loops, List.attach, List.attachWith, List.pmap,
    bind, Except.bind, pure, Except.pure]
  with_unfolding_all rfl

def expectedDxGemmCall (transB : Bool := false) : TileOpCall :=
  ⟨`T.gemm,
    [(`A, some (.ident `A_shared)),
     (`B, some (.ident `B_shared)),
     (`C, some (.ident `C_local)),
     (`transpose_A, none),
     (`transpose_B, if transB then some (.boolean true) else none),
     (`policy, none),
     (`clear_accum, none)]⟩

def expectedDwGemmCall : TileOpCall :=
  ⟨`T.gemm,
    [(`A, some (.ident `A_shared)),
     (`B, some (.ident `B_shared)),
     (`C, some (.ident `C_local)),
     (`transpose_A, some (.boolean true)),
     (`transpose_B, none),
     (`policy, none),
     (`clear_accum, none)]⟩

def expectedDbReduceCall : TileOpCall :=
  ⟨`T.reduce_sum,
    [(`buffer, some (.ident `dY_shared)),
     (`out, some (.ident `db_local)),
     (`dim, some (.integer 0)),
     (`clear, some (.boolean false))]⟩

theorem dxKernel_tileOps (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dxKernel m n k blockM blockN blockK numStages d).tileOps =
      .ok
        [ ⟨`T.clear, [(`buffer, some (.ident `C_local))]⟩,
          ⟨`T.copy, [(`src, some (tileSlice2D `dY `by blockM `ko blockN)), (`dst, some (.ident `A_shared))]⟩,
          ⟨`T.copy, [(`src, some (tileSlice2D `W `ko blockN `bx blockK)), (`dst, some (.ident `B_shared))]⟩,
          expectedDxGemmCall false,
          ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (tileSlice2D `dX `by blockM `bx blockK))]⟩ ] := by
  have hacc := dxKernel_accepted m n k blockM blockN blockK numStages d
  unfold Program.tileOps
  rw [show (dxKernel m n k blockM blockN blockK numStages d).mode = .tileLang from rfl, hacc]
  have hm : (Mode.tileLang == Mode.tileLang) = true := rfl
  rw [hm]
  simp only [dxKernel, dxBody, dxLoopBody, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.nil_append, Statement.tileOps, List.attach, List.attachWith, List.pmap,
    bind, Except.bind, pure, Except.pure]
  with_unfolding_all rfl

theorem dxWrongTransKernel_tileOps (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dxWrongTransKernel m n k blockM blockN blockK numStages d).tileOps =
      .ok
        [ ⟨`T.clear, [(`buffer, some (.ident `C_local))]⟩,
          ⟨`T.copy, [(`src, some (tileSlice2D `dY `by blockM `ko blockN)), (`dst, some (.ident `A_shared))]⟩,
          ⟨`T.copy, [(`src, some (tileSlice2D `W `ko blockN `bx blockK)), (`dst, some (.ident `B_shared))]⟩,
          expectedDxGemmCall true,
          ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (tileSlice2D `dX `by blockM `bx blockK))]⟩ ] := by
  have hacc := dxWrongTransKernel_accepted m n k blockM blockN blockK numStages d
  unfold Program.tileOps
  rw [show (dxWrongTransKernel m n k blockM blockN blockK numStages d).mode = .tileLang from rfl, hacc]
  have hm : (Mode.tileLang == Mode.tileLang) = true := rfl
  rw [hm]
  simp only [dxWrongTransKernel, dxBody, dxLoopBody, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.nil_append, Statement.tileOps, List.attach, List.attachWith, List.pmap,
    bind, Except.bind, pure, Except.pure]
  with_unfolding_all rfl

theorem dwKernel_tileOps (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dwKernel m n k blockM blockN blockK numStages d).tileOps =
      .ok
        [ ⟨`T.clear, [(`buffer, some (.ident `C_local))]⟩,
          ⟨`T.copy, [(`src, some (tileSlice2D `dY `km blockM `by blockN)), (`dst, some (.ident `A_shared))]⟩,
          ⟨`T.copy, [(`src, some (tileSlice2D `X `km blockM `bx blockK)), (`dst, some (.ident `B_shared))]⟩,
          expectedDwGemmCall,
          ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (tileSlice2D `dW `by blockN `bx blockK))]⟩ ] := by
  have hacc := dwKernel_accepted m n k blockM blockN blockK numStages d
  unfold Program.tileOps
  rw [show (dwKernel m n k blockM blockN blockK numStages d).mode = .tileLang from rfl, hacc]
  have hm : (Mode.tileLang == Mode.tileLang) = true := rfl
  rw [hm]
  simp only [dwKernel, dwBody, dwLoopBody, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.nil_append, Statement.tileOps, List.attach, List.attachWith, List.pmap,
    bind, Except.bind, pure, Except.pure]
  with_unfolding_all rfl

theorem dbKernel_tileOps (m n blockM blockN : Nat) (d : LinearDType) :
    (dbKernel m n blockM blockN d).tileOps =
      .ok
        [ ⟨`T.clear, [(`buffer, some (.ident `db_local))]⟩,
          ⟨`T.copy, [(`src, some (tileSlice2D `dY `km blockM `bx blockN)), (`dst, some (.ident `dY_shared))]⟩,
          expectedDbReduceCall,
          ⟨`T.copy, [(`src, some (.ident `db_local)), (`dst, some (tileSlice1D `dB `bx blockN))]⟩ ] := by
  have hacc := dbKernel_accepted m n blockM blockN d
  unfold Program.tileOps
  rw [show (dbKernel m n blockM blockN d).mode = .tileLang from rfl, hacc]
  have hm : (Mode.tileLang == Mode.tileLang) = true := rfl
  rw [hm]
  simp only [dbKernel, dbBody, dbLoopBody, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.nil_append, Statement.tileOps, List.attach, List.attachWith, List.pmap,
    bind, Except.bind, pure, Except.pure]
  with_unfolding_all rfl

theorem dxKernel_allocations (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dxKernel m n k blockM blockN blockK numStages d).allocations =
      .ok
        [ ⟨`A_shared, .shared (.list [.integer blockM, .integer blockN]) d.toValue⟩,
          ⟨`B_shared, .shared (.list [.integer blockN, .integer blockK]) d.toValue⟩,
          ⟨`C_local, .fragment (.list [.integer blockM, .integer blockK]) (.ident `T.float32)⟩ ] := by
  cases d <;> rfl

theorem dwKernel_allocations (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    (dwKernel m n k blockM blockN blockK numStages d).allocations =
      .ok
        [ ⟨`A_shared, .shared (.list [.integer blockM, .integer blockN]) d.toValue⟩,
          ⟨`B_shared, .shared (.list [.integer blockM, .integer blockK]) d.toValue⟩,
          ⟨`C_local, .fragment (.list [.integer blockN, .integer blockK]) (.ident `T.float32)⟩ ] := by
  cases d <;> rfl

theorem dbKernel_allocations (m n blockM blockN : Nat) (d : LinearDType) :
    (dbKernel m n blockM blockN d).allocations =
      .ok
        [ ⟨`dY_shared, .shared (.list [.integer blockM, .integer blockN]) d.toValue⟩,
          ⟨`db_local, .fragment (.list [.integer blockN]) (.ident `T.float32)⟩ ] := by
  cases d <;> rfl

/-! ## Concrete front-end guards and axiom checks -/

#guard dxTemplate.accepted
#guard dwTemplate.accepted
#guard dbTemplate.accepted
#guard dxWrongTransTemplate.accepted

#guard dxTemplate.fastMath == some false
#guard dwTemplate.fastMath == some false
#guard dbTemplate.fastMath == some false
#guard dxWrongTransTemplate.fastMath == some false

#guard (dxAt 4 6 8 2 2 4 3 .fp16).bind Program.signature == .ok
  ⟨`linear_bwd_dx, [],
    [⟨`dY, [.static 4, .static 6], .float16⟩, ⟨`W, [.static 6, .static 8], .float16⟩],
    [⟨`dX, [.static 4, .static 8], .float16⟩]⟩

#guard (dwAt 4 6 8 2 2 4 3 .bf16).bind Program.signature == .ok
  ⟨`linear_bwd_dw, [],
    [⟨`dY, [.static 4, .static 6], .bfloat16⟩, ⟨`X, [.static 4, .static 8], .bfloat16⟩],
    [⟨`dW, [.static 6, .static 8], .bfloat16⟩]⟩

#guard (dbAt 4 6 2 2 .fp32).bind Program.signature == .ok
  ⟨`linear_bwd_db, [],
    [⟨`dY, [.static 4, .static 6], .float32⟩],
    [⟨`dB, [.static 6], .float32⟩]⟩

#guard (dxWrongTransAt 4 4 4 2 2 2 3 .fp16).bind Program.signature == .ok
  ⟨`linear_bwd_dx_wrong_trans, [],
    [⟨`dY, [.static 4, .static 4], .float16⟩, ⟨`W, [.static 4, .static 4], .float16⟩],
    [⟨`dX, [.static 4, .static 4], .float16⟩]⟩

#axiomsClean dxAt_eq
#axiomsClean dwAt_eq
#axiomsClean dbAt_eq
#axiomsClean dxWrongTransAt_eq
#axiomsClean dxKernel_fastMath
#axiomsClean dwKernel_fastMath
#axiomsClean dbKernel_fastMath
#axiomsClean dxWrongTransKernel_fastMath
#axiomsClean dxKernel_accepted
#axiomsClean dwKernel_accepted
#axiomsClean dbKernel_accepted
#axiomsClean dxWrongTransKernel_accepted
#axiomsClean dwNoTransKernel_accepted
#axiomsClean dbClearTrueKernel_accepted
#axiomsClean dxKernel_loops
#axiomsClean dxKernel_erasePipelining_eq_serial
#axiomsClean dwKernel_loops
#axiomsClean dwKernel_erasePipelining_eq_serial
#axiomsClean dbKernel_loops
#axiomsClean dxKernel_tileOps
#axiomsClean dxWrongTransKernel_tileOps
#axiomsClean dwKernel_tileOps
#axiomsClean dbKernel_tileOps
#axiomsClean dxKernel_allocations
#axiomsClean dwKernel_allocations
#axiomsClean dbKernel_allocations

end VeriTile.Bench.NanoGPT.Linear.TileLang.Backward
