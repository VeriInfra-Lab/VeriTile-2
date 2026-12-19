import VeriTile.TileLang
import VeriTile.TileLang.DSL.Params
import VeriTile.TileLang.DSL.Loops
import VeriTile.TileLang.DSL.TileOps
import VeriTile.TileLang.DSL.Alloc
import VeriTile.Meta.StatementAudit

/-! Native `tilelang { }` quotations of the three nanoGPT Linear forward kernels in
`kernels.py` (K-N.7, #204):
1. `forwardNoBiasTemplate` (`linear_forward_nobias`): `ss` pipelined tiled GEMM
   computing `Y = X @ W^T` with `transpose_B = True` (`transpose_A = False`),
   parametric in `(M, N, K, block_M, block_N, block_K, num_stages, dtype)`.
2. `forwardBiasTemplate` (`linear_forward_bias`): same `ss` pipelined tiled GEMM
   followed by `for i, j in T.Parallel(block_M, block_N): C_local[i, j] = C_local[i, j] + B[bx * block_N + j]`
   and epilogue `T.copy(C_local, Y[...])`.
3. `forwardRsNoBiasTemplate` (`linear_forward_rs_nobias`): `rs` (`A_local` fragment,
   `B_shared` shared, `transpose_A = False`, `transpose_B = True`) tiled GEMM variant.

Every template disables fast math (`TL_ENABLE_FAST_MATH: False`), binds all shape,
tile-size, pipeline-stage, and dtype parameters structurally via `Program.bind` (reducing
definitionally to the explicit bound `Program`), passes `Program.accepted = true`
parametrically, elaborates its `T.Pipelined` K-loop to `T.Serial` via
`LoopForm.erasePipelining`, and elaborates its tile operators to
`[T.clear, T.copy, T.copy, T.gemm, T.copy]`. -/
namespace VeriTile.Bench.NanoGPT.Linear.TileLang.Forward

open Lean VeriTile.TileLang VeriTile.Triton

/-! ## Supported input/output storage dtypes (with FP32 accumulation) -/

/-- Supported floating storage dtypes for TileLang Linear forward (`float16`, `bfloat16`,
`float32`), each admitted with a `float32` accumulator in `Ops.gemmDTypes`. -/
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

def forwardNoBiasTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def linear_forward_nobias(X, W, M, N, K, block_M, block_N, block_K, num_stages, dtype=T.float16, accum_dtype=T.float32): {
    X: T.Tensor([M, K], dtype);
    W: T.Tensor([N, K], dtype);
    Y = T.empty([M, N], dtype);
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
      A_shared = T.alloc_shared([block_M, block_K], dtype);
      B_shared = T.alloc_shared([block_N, block_K], dtype);
      C_local = T.alloc_fragment([block_M, block_N], accum_dtype);
      T.clear(C_local);
      for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
        T.copy(X[by * block_M : (by + 1) * block_M, k * block_K : (k + 1) * block_K], A_shared);
        T.copy(W[bx * block_N : (bx + 1) * block_N, k * block_K : (k + 1) * block_K], B_shared);
        T.gemm(A_shared, B_shared, C_local, transpose_B=True)
      };
      T.copy(C_local, Y[by * block_M : (by + 1) * block_M, bx * block_N : (bx + 1) * block_N])
    };
    return Y
  }
}

def forwardBiasTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def linear_forward_bias(X, W, B, M, N, K, block_M, block_N, block_K, num_stages, dtype=T.float16, accum_dtype=T.float32): {
    X: T.Tensor([M, K], dtype);
    W: T.Tensor([N, K], dtype);
    B: T.Tensor([N], dtype);
    Y = T.empty([M, N], dtype);
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
      A_shared = T.alloc_shared([block_M, block_K], dtype);
      B_shared = T.alloc_shared([block_N, block_K], dtype);
      C_local = T.alloc_fragment([block_M, block_N], accum_dtype);
      T.clear(C_local);
      for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages): {
        T.copy(X[by * block_M : (by + 1) * block_M, k * block_K : (k + 1) * block_K], A_shared);
        T.copy(W[bx * block_N : (bx + 1) * block_N, k * block_K : (k + 1) * block_K], B_shared);
        T.gemm(A_shared, B_shared, C_local, transpose_B=True)
      };
      for i, j in T.Parallel(block_M, block_N): {
        C_local[i, j] = C_local[i, j] + B[bx * block_N + j]
      };
      T.copy(C_local, Y[by * block_M : (by + 1) * block_M, bx * block_N : (bx + 1) * block_N])
    };
    return Y
  }
}

def forwardRsNoBiasTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def linear_forward_rs_nobias(X, W, M, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32): {
    X: T.Tensor([M, K], dtype);
    W: T.Tensor([N, K], dtype);
    Y = T.empty([M, N], dtype);
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by): {
      A_local = T.alloc_fragment([block_M, block_K], dtype);
      B_shared = T.alloc_shared([block_N, block_K], dtype);
      C_local = T.alloc_fragment([block_M, block_N], accum_dtype);
      T.clear(C_local);
      for k in T.Serial(T.ceildiv(K, block_K)): {
        T.copy(X[by * block_M : (by + 1) * block_M, k * block_K : (k + 1) * block_K], A_local);
        T.copy(W[bx * block_N : (bx + 1) * block_N, k * block_K : (k + 1) * block_K], B_shared);
        T.gemm(A_local, B_shared, C_local, transpose_B=True)
      };
      T.copy(C_local, Y[by * block_M : (by + 1) * block_M, bx * block_N : (bx + 1) * block_N])
    };
    return Y
  }
}

/-! ## Structural specialization at symbolic `(M, N, K, block_M, block_N, block_K, num_stages, dtype)` -/

def forwardNoBiasAt (m n k blockM blockN blockK numStages : Nat) (d : LinearDType := .fp16) :
    Except String Program :=
  forwardNoBiasTemplate.bind
    [(`M, .integer m), (`N, .integer n), (`K, .integer k),
     (`block_M, .integer blockM), (`block_N, .integer blockN), (`block_K, .integer blockK),
     (`num_stages, .integer numStages), (`dtype, d.toValue), (`accum_dtype, .ident `T.float32)]

def forwardBiasAt (m n k blockM blockN blockK numStages : Nat) (d : LinearDType := .fp16) :
    Except String Program :=
  forwardBiasTemplate.bind
    [(`M, .integer m), (`N, .integer n), (`K, .integer k),
     (`block_M, .integer blockM), (`block_N, .integer blockN), (`block_K, .integer blockK),
     (`num_stages, .integer numStages), (`dtype, d.toValue), (`accum_dtype, .ident `T.float32)]

def forwardRsNoBiasAt (m n k blockM blockN blockK : Nat) (d : LinearDType := .fp16) :
    Except String Program :=
  forwardRsNoBiasTemplate.bind
    [(`M, .integer m), (`N, .integer n), (`K, .integer k),
     (`block_M, .integer blockM), (`block_N, .integer blockN), (`block_K, .integer blockK),
     (`dtype, d.toValue), (`accum_dtype, .ident `T.float32)]

/-- Half-open tile slice `buf[idx * blk : (idx + 1) * blk, idx2 * blk2 : (idx2 + 1) * blk2]`. -/
def tileSlice2D (buf idx1 : Name) (blk1 : Nat) (idx2 : Name) (blk2 : Nat) : Value :=
  .index buf
    [ .slice (some (.binary .mul (.ident idx1) (.integer blk1)))
             (some (.binary .mul (.binary .add (.ident idx1) (.integer 1)) (.integer blk1))),
      .slice (some (.binary .mul (.ident idx2) (.integer blk2)))
             (some (.binary .mul (.binary .add (.ident idx2) (.integer 1)) (.integer blk2))) ]

/-- Statement body of the K-loop for `ss` (`isRs = false`) or `rs` (`isRs = true`). -/
def gemmKLoopBody (blockM blockN blockK : Nat) (isRs : Bool) : List Statement :=
  let aBuf : Name := if isRs then `A_local else `A_shared
  [ .invoke `T.copy [.pos (tileSlice2D `X `by blockM `k blockK), .pos (.ident aBuf)],
    .invoke `T.copy [.pos (tileSlice2D `W `bx blockN `k blockK), .pos (.ident `B_shared)],
    .invoke `T.gemm [.pos (.ident aBuf), .pos (.ident `B_shared), .pos (.ident `C_local),
                     .keyword `transpose_B (.boolean true)] ]

/-- Bias-addition `T.Parallel(block_M, block_N)` loop statement. -/
def biasParallelStmt (blockM blockN : Nat) : Statement :=
  .loop [`i, `j] `T.Parallel [.pos (.integer blockM), .pos (.integer blockN)]
    [ .assign (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)])
        (.binary .add
          (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)])
          (.index `B [.atIndex (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j))])) ]

/-- Device launch body of `linear_forward_nobias` (`hasBias = false`) or
`linear_forward_bias` (`hasBias = true`). -/
def forwardBody (k blockM blockN blockK numStages : Nat) (d : LinearDType) (hasBias : Bool) :
    List Statement :=
  if hasBias then
    [ .assign (.variable `A_shared) (.call `T.alloc_shared [.pos (.list [.integer blockM, .integer blockK]), .pos d.toValue]),
      .assign (.variable `B_shared) (.call `T.alloc_shared [.pos (.list [.integer blockN, .integer blockK]), .pos d.toValue]),
      .assign (.variable `C_local) (.call `T.alloc_fragment [.pos (.list [.integer blockM, .integer blockN]), .pos (.ident `T.float32)]),
      .invoke `T.clear [.pos (.ident `C_local)],
      .loop [`k] `T.Pipelined
        [.pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
         .keyword `num_stages (.integer numStages)]
        (gemmKLoopBody blockM blockN blockK false),
      biasParallelStmt blockM blockN,
      .invoke `T.copy [.pos (.ident `C_local), .pos (tileSlice2D `Y `by blockM `bx blockN)] ]
  else
    [ .assign (.variable `A_shared) (.call `T.alloc_shared [.pos (.list [.integer blockM, .integer blockK]), .pos d.toValue]),
      .assign (.variable `B_shared) (.call `T.alloc_shared [.pos (.list [.integer blockN, .integer blockK]), .pos d.toValue]),
      .assign (.variable `C_local) (.call `T.alloc_fragment [.pos (.list [.integer blockM, .integer blockN]), .pos (.ident `T.float32)]),
      .invoke `T.clear [.pos (.ident `C_local)],
      .loop [`k] `T.Pipelined
        [.pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
         .keyword `num_stages (.integer numStages)]
        (gemmKLoopBody blockM blockN blockK false),
      .invoke `T.copy [.pos (.ident `C_local), .pos (tileSlice2D `Y `by blockM `bx blockN)] ]

/-- Explicit bound `Program` for `linear_forward_nobias` (`hasBias = false`) and
`linear_forward_bias` (`hasBias = true`). -/
def forwardKernel (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) (hasBias : Bool) :
    Program :=
  let gridArgs : List Argument :=
    [ .pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
      .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
      .keyword `threads (.integer 128) ]
  if hasBias then
    { forwardBiasTemplate with
      definition := .direct ⟨`linear_forward_bias, [.required `X, .required `W, .required `B], [
        .annotate `X (.list [.integer m, .integer k]) d.toValue,
        .annotate `W (.list [.integer n, .integer k]) d.toValue,
        .annotate `B (.list [.integer n]) d.toValue,
        .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos d.toValue]),
        .kernel gridArgs [`bx, `by] (forwardBody k blockM blockN blockK numStages d true),
        .ret (.ident `Y)
      ]⟩ }
  else
    { forwardNoBiasTemplate with
      definition := .direct ⟨`linear_forward_nobias, [.required `X, .required `W], [
        .annotate `X (.list [.integer m, .integer k]) d.toValue,
        .annotate `W (.list [.integer n, .integer k]) d.toValue,
        .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos d.toValue]),
        .kernel gridArgs [`bx, `by] (forwardBody k blockM blockN blockK numStages d false),
        .ret (.ident `Y)
      ]⟩ }

/-- Device launch body of `linear_forward_rs_nobias`. -/
def forwardRsBody (k blockM blockN blockK : Nat) (d : LinearDType) : List Statement :=
  [ .assign (.variable `A_local) (.call `T.alloc_fragment [.pos (.list [.integer blockM, .integer blockK]), .pos d.toValue]),
    .assign (.variable `B_shared) (.call `T.alloc_shared [.pos (.list [.integer blockN, .integer blockK]), .pos d.toValue]),
    .assign (.variable `C_local) (.call `T.alloc_fragment [.pos (.list [.integer blockM, .integer blockN]), .pos (.ident `T.float32)]),
    .invoke `T.clear [.pos (.ident `C_local)],
    .loop [`k] `T.Serial [.pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)])]
      (gemmKLoopBody blockM blockN blockK true),
    .invoke `T.copy [.pos (.ident `C_local), .pos (tileSlice2D `Y `by blockM `bx blockN)] ]

/-- Explicit bound `Program` for `linear_forward_rs_nobias`. -/
def forwardRsKernel (m n k blockM blockN blockK : Nat) (d : LinearDType) : Program :=
  let gridArgs : List Argument :=
    [ .pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
      .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
      .keyword `threads (.integer 128) ]
  { forwardRsNoBiasTemplate with
    definition := .direct ⟨`linear_forward_rs_nobias, [.required `X, .required `W], [
      .annotate `X (.list [.integer m, .integer k]) d.toValue,
      .annotate `W (.list [.integer n, .integer k]) d.toValue,
      .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos d.toValue]),
      .kernel gridArgs [`bx, `by] (forwardRsBody k blockM blockN blockK d),
      .ret (.ident `Y)
    ]⟩ }

/-! ## Definitional structural-binding theorems -/

theorem forwardNoBiasAt_eq (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    forwardNoBiasAt m n k blockM blockN blockK numStages d =
      .ok (forwardKernel m n k blockM blockN blockK numStages d false) := by
  cases d <;> rfl

theorem forwardBiasAt_eq (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    forwardBiasAt m n k blockM blockN blockK numStages d =
      .ok (forwardKernel m n k blockM blockN blockK numStages d true) := by
  cases d <;> rfl

theorem forwardRsNoBiasAt_eq (m n k blockM blockN blockK : Nat) (d : LinearDType) :
    forwardRsNoBiasAt m n k blockM blockN blockK d =
      .ok (forwardRsKernel m n k blockM blockN blockK d) := by
  cases d <;> rfl

/-! ## Parametric `fastMath = some false` and `accepted = true` proofs -/

theorem forwardKernel_fastMath (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (hasBias : Bool) :
    (forwardKernel m n k blockM blockN blockK numStages d hasBias).fastMath = some false := by
  cases hasBias <;> cases d <;> with_unfolding_all rfl

theorem forwardRsKernel_fastMath (m n k blockM blockN blockK : Nat) (d : LinearDType) :
    (forwardRsKernel m n k blockM blockN blockK d).fastMath = some false := by
  cases d <;> with_unfolding_all rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem forwardKernel_tma (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (hasBias : Bool) :
    (forwardKernel m n k blockM blockN blockK numStages d hasBias).tmaSourcesAccepted = true := by
  cases hasBias <;>
    simp [Program.tmaSourcesAccepted, forwardKernel, forwardBiasTemplate, forwardNoBiasTemplate,
      forwardBody, gemmKLoopBody, biasParallelStmt, checkProcedure, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem forwardRsKernel_tma (m n k blockM blockN blockK : Nat) (d : LinearDType) :
    (forwardRsKernel m n k blockM blockN blockK d).tmaSourcesAccepted = true := by
  simp [Program.tmaSourcesAccepted, forwardRsKernel, forwardRsNoBiasTemplate,
    forwardRsBody, gemmKLoopBody, checkProcedure, hasCopy]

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
private theorem staticOK_ann1 (nm : Name) (x : Nat) (d : LinearDType)
    (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang (.annotate nm (.list [.integer x]) d.toValue) = true := by
  simp [staticOK, valueOK, valueOK_int, valueOK_dtype, hnm]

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
private theorem staticOK_kernel (args : List Argument) (bs : List Name) (body : List Statement) :
    staticOK .tileLang (.kernel args bs body) = false := by
  simp [staticOK]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem stmtCallsEmpty_forwardKernel (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (hasBias : Bool) :
    stmtCallsEmpty
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (forwardBody k blockM blockN blockK numStages d hasBias)) = false := by
  cases hasBias <;> cases d <;> (
    simp only [forwardBody, gemmKLoopBody, biasParallelStmt, tileSlice2D, LinearDType.toValue,
      ↓reduceIte, Bool.false_eq_true, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty,
      callsEmpty_int, List.attach, List.attachWith, List.pmap, List.any,
      Bool.or_false, Bool.false_or]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem stmtCallsEmpty_forwardRsKernel (m n k blockM blockN blockK : Nat)
    (d : LinearDType) :
    stmtCallsEmpty
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (forwardRsBody k blockM blockN blockK d)) = false := by
  cases d <;> (
    simp only [forwardRsBody, gemmKLoopBody, tileSlice2D, LinearDType.toValue,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty,
      callsEmpty_int, List.attach, List.attachWith, List.pmap, List.any,
      Bool.or_false, Bool.false_or]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem launchOK_forward (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (hasBias : Bool) :
    launchOK .tileLang []
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (forwardBody k blockM blockN blockK numStages d hasBias)) = true := by
  cases hasBias <;> cases d <;> (
    simp only [launchOK, forwardBody, gemmKLoopBody, biasParallelStmt, tileSlice2D,
      LinearDType.toValue, ↓reduceIte, Bool.false_eq_true, statementOK, topAllocationOK,
      valueOK, argOK, indexOK, valueOK_int, List.attach, List.attachWith, List.pmap, List.all,
      Bool.and_true, Bool.true_and]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem launchOK_forwardRs (m n k blockM blockN blockK : Nat) (d : LinearDType) :
    launchOK .tileLang []
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (forwardRsBody k blockM blockN blockK d)) = true := by
  cases d <;> (
    simp only [launchOK, forwardRsBody, gemmKLoopBody, tileSlice2D, LinearDType.toValue,
      statementOK, topAllocationOK, valueOK, argOK, indexOK,
      valueOK_int, List.attach, List.attachWith, List.pmap, List.all,
      Bool.and_true, Bool.true_and]
    with_unfolding_all rfl)

private theorem assignedNames_forward (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (hasBias : Bool) :
    assignedNames
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (forwardBody k blockM blockN blockK numStages d hasBias)) =
      if hasBias then [`bx, `by, `A_shared, `B_shared, `C_local, `k, `i, `j]
      else [`bx, `by, `A_shared, `B_shared, `C_local, `k] := by
  cases hasBias <;>
    simp [forwardBody, gemmKLoopBody, biasParallelStmt, assignedNames]

private theorem assignedNames_forwardRs (m n k blockM blockN blockK : Nat) (d : LinearDType) :
    assignedNames
      (.kernel
        [.pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
         .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
         .keyword `threads (.integer 128)]
        [`bx, `by]
        (forwardRsBody k blockM blockN blockK d)) =
      [`bx, `by, `A_local, `B_shared, `C_local, `k] := by
  simp [forwardRsBody, gemmKLoopBody, assignedNames]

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
theorem forwardKernel_accepted (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (hasBias : Bool) :
    (forwardKernel m n k blockM blockN blockK numStages d hasBias).accepted = true := by
  have htma := forwardKernel_tma m n k blockM blockN blockK numStages d hasBias
  have hnc : (forwardKernel m n k blockM blockN blockK numStages d hasBias).noncoherentLoadsAccepted = true := by
    cases hasBias <;> exact noncoherentLoadsAccepted_tileLang _ rfl
  have hX := staticOK_ann2 `X m k d (by decide)
  have hW := staticOK_ann2 `W n k d (by decide)
  have hB := staticOK_ann1 `B n d (by decide)
  have hY := staticOK_empty2 `Y m n d (by decide)
  have hlaunch := launchOK_forward m n k blockM blockN blockK numStages d hasBias
  have hempty := stmtCallsEmpty_forwardKernel m n k blockM blockN blockK numStages d hasBias
  have hassign := assignedNames_forward m n k blockM blockN blockK numStages d hasBias
  cases hasBias with
  | true =>
    refine accepted_of_direct _ `linear_forward_bias
      [.required `X, .required `W, .required `B] _
      rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
    simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, hX, hW, hB, hY, staticOK_kernel, hlaunch, hempty,
      List.takeWhile, List.drop, List.length, List.filterMap, List.all,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int, callsEmpty_dtype,
      List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
      ↓reduceIte, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
    with_unfolding_all rfl
  | false =>
    refine accepted_of_direct _ `linear_forward_nobias
      [.required `X, .required `W] _
      rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
    simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, hX, hW, hY, staticOK_kernel, hlaunch, hempty,
      List.takeWhile, List.drop, List.length, List.filterMap, List.all,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int, callsEmpty_dtype,
      List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
      Bool.false_eq_true, ↓reduceIte, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false,
      Bool.not_false]
    with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty parametersOK
  from VeriTile.TileLang.DSL.Accepted in
theorem forwardRsKernel_accepted (m n k blockM blockN blockK : Nat) (d : LinearDType) :
    (forwardRsKernel m n k blockM blockN blockK d).accepted = true := by
  have htma := forwardRsKernel_tma m n k blockM blockN blockK d
  have hnc : (forwardRsKernel m n k blockM blockN blockK d).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hX := staticOK_ann2 `X m k d (by decide)
  have hW := staticOK_ann2 `W n k d (by decide)
  have hY := staticOK_empty2 `Y m n d (by decide)
  have hlaunch := launchOK_forwardRs m n k blockM blockN blockK d
  have hempty := stmtCallsEmpty_forwardRsKernel m n k blockM blockN blockK d
  have hassign := assignedNames_forwardRs m n k blockM blockN blockK d
  refine accepted_of_direct _ `linear_forward_rs_nobias
    [.required `X, .required `W] _
    rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
  simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, hX, hW, hY, staticOK_kernel, hlaunch, hempty,
    List.takeWhile, List.drop, List.length, List.filterMap, List.all,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int, callsEmpty_dtype,
    List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
  with_unfolding_all rfl

/-! ## A3.5 LoopForm / A5.8 `erasePipelining` and A3.6 `tileOps` structural theorems -/

/-- Structural extraction of the `T.Pipelined` K-loop form from `forwardKernel`. -/
def kLoopForm (k blockM blockN blockK numStages : Nat) : LoopForm :=
  { schedule := .pipelined (.integer numStages)
    ranges := [⟨`k, .integer 0, .call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)], .integer 1⟩]
    body := gemmKLoopBody blockM blockN blockK false }

/-- Serial K-loop form obtained by erasing `T.Pipelined(..., num_stages=numStages)`. -/
def kLoopSerialForm (k blockM blockN blockK : Nat) : LoopForm :=
  { schedule := .serial
    ranges := [⟨`k, .integer 0, .call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)], .integer 1⟩]
    body := gemmKLoopBody blockM blockN blockK false }

/-- Bias `T.Parallel(block_M, block_N)` loop form. -/
def biasLoopForm (blockM blockN : Nat) : LoopForm :=
  { schedule := .parallel
    ranges := [⟨`i, .integer 0, .integer blockM, .integer 1⟩,
               ⟨`j, .integer 0, .integer blockN, .integer 1⟩]
    body :=
      [ .assign (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)])
          (.binary .add
            (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)])
            (.index `B [.atIndex (.binary .add (.binary .mul (.ident `bx) (.integer blockN)) (.ident `j))])) ] }

/-- Parametric A3.5 `Program.loops` theorem for `forwardKernel` (all `numStages`, all block sizes). -/
theorem forwardKernel_loops (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (hasBias : Bool) :
    (forwardKernel m n k blockM blockN blockK numStages d hasBias).loops =
      .ok (if hasBias then [kLoopForm k blockM blockN blockK numStages, biasLoopForm blockM blockN]
           else [kLoopForm k blockM blockN blockK numStages]) := by
  have hacc := forwardKernel_accepted m n k blockM blockN blockK numStages d hasBias
  unfold Program.loops
  rw [hacc]
  cases hasBias <;> (
    simp only [forwardKernel, forwardBody, gemmKLoopBody, biasParallelStmt,
      Bool.false_eq_true, ↓reduceIte, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, List.nil_append, List.cons_append,
      Statement.loops, List.attach, List.attachWith, List.pmap,
      bind, Except.bind, pure, Except.pure]
    with_unfolding_all rfl)

/-- Parametric A5.8 Q1 pipelining erasure: `LoopForm.erasePipelining` on `forwardKernel`'s
elaborated loops turns the `T.Pipelined` K-loop into `kLoopSerialForm` (independent of
`numStages`) and preserves the bias `T.Parallel` loop when present. -/
theorem forwardKernel_erasePipelining_eq_serial (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (hasBias : Bool) :
    ((forwardKernel m n k blockM blockN blockK numStages d hasBias).loops).map
      (List.map LoopForm.erasePipelining) =
      .ok (if hasBias then [kLoopSerialForm k blockM blockN blockK, biasLoopForm blockM blockN]
           else [kLoopSerialForm k blockM blockN blockK]) := by
  rw [forwardKernel_loops]
  cases hasBias <;> rfl

/-- The exact `T.gemm` `TileOpCall` elaborated from `forwardKernel` (`ss`, `transpose_A = none`,
`transpose_B = some true`, `clear_accum = none`) or `forwardRsKernel` (`rs`, `transpose_A = none`,
`transpose_B = some true`, `clear_accum = none`). -/
def expectedGemmCall (isRs : Bool) : TileOpCall :=
  ⟨`T.gemm,
    [(`A, some (.ident (if isRs then `A_local else `A_shared))),
     (`B, some (.ident `B_shared)),
     (`C, some (.ident `C_local)),
     (`transpose_A, none),
     (`transpose_B, some (.boolean true)),
     (`policy, none),
     (`clear_accum, none)]⟩

/-- Parametric A3.6 `Program.tileOps` theorem for `forwardKernel`: for EVERY `(m, n, k, blockM,
blockN, blockK, numStages, d, hasBias)`, the kernel's tile operators are
`[T.clear, T.copy, T.copy, T.gemm (ss, transB=True), T.copy]`. -/
theorem forwardKernel_tileOps (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (hasBias : Bool) :
    (forwardKernel m n k blockM blockN blockK numStages d hasBias).tileOps =
      .ok
        [ ⟨`T.clear, [(`buffer, some (.ident `C_local))]⟩,
          ⟨`T.copy, [(`src, some (tileSlice2D `X `by blockM `k blockK)), (`dst, some (.ident `A_shared))]⟩,
          ⟨`T.copy, [(`src, some (tileSlice2D `W `bx blockN `k blockK)), (`dst, some (.ident `B_shared))]⟩,
          expectedGemmCall false,
          ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (tileSlice2D `Y `by blockM `bx blockN))]⟩ ] := by
  have hacc := forwardKernel_accepted m n k blockM blockN blockK numStages d hasBias
  unfold Program.tileOps
  have hmode : (forwardKernel m n k blockM blockN blockK numStages d hasBias).mode = .tileLang := by
    cases hasBias <;> rfl
  rw [hmode, hacc]
  have hm : (Mode.tileLang == Mode.tileLang) = true := rfl
  rw [hm]
  cases hasBias <;> (
    simp only [forwardKernel, forwardBody, gemmKLoopBody, biasParallelStmt,
      Bool.false_eq_true, ↓reduceIte, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, List.nil_append,
      Statement.tileOps, List.attach, List.attachWith, List.pmap,
      bind, Except.bind, pure, Except.pure]
    with_unfolding_all rfl)

/-- Parametric A3.6 `Program.tileOps` theorem for `forwardRsKernel`: the kernel's tile operators
are `[T.clear, T.copy, T.copy, T.gemm (rs, transB=True), T.copy]`. -/
theorem forwardRsKernel_tileOps (m n k blockM blockN blockK : Nat) (d : LinearDType) :
    (forwardRsKernel m n k blockM blockN blockK d).tileOps =
      .ok
        [ ⟨`T.clear, [(`buffer, some (.ident `C_local))]⟩,
          ⟨`T.copy, [(`src, some (tileSlice2D `X `by blockM `k blockK)), (`dst, some (.ident `A_local))]⟩,
          ⟨`T.copy, [(`src, some (tileSlice2D `W `bx blockN `k blockK)), (`dst, some (.ident `B_shared))]⟩,
          expectedGemmCall true,
          ⟨`T.copy, [(`src, some (.ident `C_local)), (`dst, some (tileSlice2D `Y `by blockM `bx blockN))]⟩ ] := by
  have hacc := forwardRsKernel_accepted m n k blockM blockN blockK d
  unfold Program.tileOps
  rw [show (forwardRsKernel m n k blockM blockN blockK d).mode = .tileLang from rfl, hacc]
  have hm : (Mode.tileLang == Mode.tileLang) = true := rfl
  rw [hm]
  simp only [forwardRsKernel, forwardRsBody, gemmKLoopBody,
    List.flatMap_cons, List.flatMap_nil, List.append_nil, List.nil_append,
    Statement.tileOps, List.attach, List.attachWith, List.pmap,
    bind, Except.bind, pure, Except.pure]
  with_unfolding_all rfl

/-- Parametric A3.3 `Program.allocations` theorem for `forwardKernel` (`A_shared`, `B_shared`,
`C_local`). -/
theorem forwardKernel_allocations (m n k blockM blockN blockK numStages : Nat)
    (d : LinearDType) (hasBias : Bool) :
    (forwardKernel m n k blockM blockN blockK numStages d hasBias).allocations =
      .ok
        [ ⟨`A_shared, .shared (.list [.integer blockM, .integer blockK]) d.toValue⟩,
          ⟨`B_shared, .shared (.list [.integer blockN, .integer blockK]) d.toValue⟩,
          ⟨`C_local, .fragment (.list [.integer blockM, .integer blockN]) (.ident `T.float32)⟩ ] := by
  cases hasBias <;> cases d <;> rfl

/-- Parametric A3.3 `Program.allocations` theorem for `forwardRsKernel` (`A_local`, `B_shared`,
`C_local`). -/
theorem forwardRsKernel_allocations (m n k blockM blockN blockK : Nat) (d : LinearDType) :
    (forwardRsKernel m n k blockM blockN blockK d).allocations =
      .ok
        [ ⟨`A_local, .fragment (.list [.integer blockM, .integer blockK]) d.toValue⟩,
          ⟨`B_shared, .shared (.list [.integer blockN, .integer blockK]) d.toValue⟩,
          ⟨`C_local, .fragment (.list [.integer blockM, .integer blockN]) (.ident `T.float32)⟩ ] := by
  cases d <;> rfl

/-! ## Concrete front-end guards and axiom checks -/

#guard forwardNoBiasTemplate.accepted
#guard forwardBiasTemplate.accepted
#guard forwardRsNoBiasTemplate.accepted

#guard forwardNoBiasTemplate.fastMath == some false
#guard forwardBiasTemplate.fastMath == some false
#guard forwardRsNoBiasTemplate.fastMath == some false

#guard (forwardNoBiasAt 4 6 4 2 2 2 3 .fp16).bind Program.signature == .ok
  ⟨`linear_forward_nobias, [],
    [⟨`X, [.static 4, .static 4], .float16⟩, ⟨`W, [.static 6, .static 4], .float16⟩],
    [⟨`Y, [.static 4, .static 6], .float16⟩]⟩

#guard (forwardBiasAt 4 6 4 2 2 2 3 .bf16).bind Program.signature == .ok
  ⟨`linear_forward_bias, [],
    [⟨`X, [.static 4, .static 4], .bfloat16⟩, ⟨`W, [.static 6, .static 4], .bfloat16⟩,
     ⟨`B, [.static 6], .bfloat16⟩],
    [⟨`Y, [.static 4, .static 6], .bfloat16⟩]⟩

#guard (forwardRsNoBiasAt 4 6 4 2 2 2 .fp32).bind Program.signature == .ok
  ⟨`linear_forward_rs_nobias, [],
    [⟨`X, [.static 4, .static 4], .float32⟩, ⟨`W, [.static 6, .static 4], .float32⟩],
    [⟨`Y, [.static 4, .static 6], .float32⟩]⟩

#axiomsClean forwardNoBiasAt_eq
#axiomsClean forwardBiasAt_eq
#axiomsClean forwardRsNoBiasAt_eq
#axiomsClean forwardKernel_fastMath
#axiomsClean forwardRsKernel_fastMath
#axiomsClean forwardKernel_accepted
#axiomsClean forwardRsKernel_accepted
#axiomsClean forwardKernel_loops
#axiomsClean forwardKernel_erasePipelining_eq_serial
#axiomsClean forwardKernel_tileOps
#axiomsClean forwardRsKernel_tileOps
#axiomsClean forwardKernel_allocations
#axiomsClean forwardRsKernel_allocations

end VeriTile.Bench.NanoGPT.Linear.TileLang.Forward
