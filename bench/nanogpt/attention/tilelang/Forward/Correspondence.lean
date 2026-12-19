import bench.nanogpt.attention.tilelang.Forward.Check

/-! Machine-checked AST-to-contract correspondence between the elaborated TileLang `Program`
`flashattnProgram` (verbatim-checked against pinned upstream `example_mha_fwd_bhsd.py`,
Git blob `4007365418b58f7c435244939025cc91a33d1c9f`) and the contract-level model
`runTileLangForward` / `runTileLangGrid` proved correct in `Correct.lean` (#208, #2259).

## What This Module Establishes
1. **Exhaustive AST compiler (`compileFlashAttn`)**: walks every header attribute
   (`mode`, `layouts`, `@tilelang.jit(out_idx=[3], pass_configs={TL_ENABLE_FAST_MATH: True})`),
   all 10 factory parameters (with defaults `block_M=64, block_N=64, num_stages=1, threads=128`),
   all 7 factory setup statements (including `scale = (1.0 / dim) ** 0.5 * 1.44269504`,
   `q_shape`, `kv_shape`, `dtype`, `accum_dtype`, `past_len = seq_kv - seq_q`, and
   `assert past_len >= 0`), the `@T.prim_func def main` tensor signature, the `T.Kernel` grid and
   `threads`, all 12 CTA buffer allocations (`4` shared + `8` fragment), the 4 pre-loop ops,
   the causal/non-causal `loop_range` ternary, the `T.Pipelined` loop and all 15 loop-body ops,
   and the 3 post-loop ops, producing an explicit typed `CompiledFlashAttn` step sequence.
2. **Independent contract lowering & semantic equivalence**: `stepContract` lowers each
   `FlashAttnStep` directly to the signed A5 contracts (`copyContract .triv`,
   `gemmContract supportConservative`, `fillContract`, `reduceContract .sum`,
   `reduceMaxWithBotContract`, and the `T.Parallel` `writeContract` steps) without calling
   `preLoopContracts`, `kvBlockContracts`, or `postLoopContracts`. The universal theorem
   `flashattnProgram_eval_eq_runTileLangForward` proves that compiling and executing
   `flashattnProgram` yields the exact same `Option DistState` as `runTileLangForward` for
   every `Config`, `isCausal`, CTA `(bz, by_, bx)`, and initial state `σ`. Its corollaries
   `flashattnProgram_evalGrid_eq_runTileLangGrid` and `flashattnProgram_causal_forward_grid_correct`
   lift `Correct.lean`'s whole-grid SDPA theorem directly onto `flashattnProgram`.
3. **Two-sided negative mutation controls**:
   - **AST-side (9 one-line mutations of `flashattnProgram`)**: strict causal `>` instead of `>=`,
     `transpose_B=False` on QK GEMM, dropping `acc_o[i, j] /= logsum[i]`, dropping the final
     `T.copy(O_shared, Output[...])`, `clear=True` on `T.reduce_max`, `dim=0` on `T.reduce_sum`,
     corrupting `1.44269504` to `1.0`, flipping `TL_ENABLE_FAST_MATH` to `False`, and dropping
     `scores_scale[i]` from the `logsum` update. Each mutation is proved to be rejected by
     `compileFlashAttn` or to compile to a strictly distinct program whose execution disagrees
     with `runTileLangForward`.
   - **Contract-side (4 one-line mutations of `runTileLangForward`)**: flipping `isCausal`,
     setting `transpose_B=false` on the QK GEMM, dropping the final `Output` copy, and dropping
     `normalizeOContract` from `postLoopContracts`. Each mutation is proved to strictly disagree
     with `evalFlashAttnProgram flashattnProgram`.

## Scope Boundary
`compileFlashAttn` is a specialized, exhaustive compiler for the `example_mha_fwd_bhsd.py`
flash-attention contract pattern, not a general whole-language `T.Pipelined`+`T.Parallel`
operational semantics. Exact-real `log2Scale D` vs `1.44269504`, `RoundingModel.triv`,
`reduceMaxWithBotContract`, and `past_len = 0` / padded physical stride boundaries documented
in `Correct.lean` remain unchanged. Zero `open private`, zero `sorry`, `#print_trust_assumptions: none`. -/
namespace VeriTile.Bench.NanoGPT.Attention.TileLang.Forward
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell FloatDType TileDType RoundingModel)
open VeriTile.Bench.NanoGPT.Attention
open VeriTile.Bench.NanoGPT.Attention.TileLang.Forward.Check

set_option maxRecDepth 16384
set_option maxHeartbeats 8000000

/-! ### 1. Typed Compiled FlashAttention IR (Computable) -/

/-- Symbolic buffer identifier for the 4 global tensor slices and 12 CTA buffers. -/
inductive BufId where
  | qGlobal | kGlobal | vGlobal | oGlobal
  | qShared | kShared | vShared | oShared
  | accS | accSCast | accO
  | scoresMax | scoresMaxPrev | scoresScale | scoresSum | logsum
  deriving Repr, BEq, DecidableEq

/-- CTA buffer memory space tag. -/
inductive AllocSpace where
  | shared | fragment
  deriving Repr, BEq, DecidableEq

/-- Scalar floating-point element dtype tag. -/
inductive ScalarDType where
  | fp16 | fp32
  deriving Repr, BEq, DecidableEq

/-- Symbolic buffer shape tag. -/
inductive ShapeSpec where
  | blockM_dim
  | blockN_dim
  | blockM_blockN
  | blockM
  deriving Repr, BEq, DecidableEq

/-- One compiled CTA buffer allocation. -/
structure CompiledAlloc where
  buf : BufId
  space : AllocSpace
  shape : ShapeSpec
  dtype : ScalarDType
  deriving Repr, BEq, DecidableEq

/-- Fill constant appearing in `T.fill`. -/
inductive FillConst where
  | zero
  | negInf
  deriving Repr, BEq, DecidableEq

/-- Typed contract-level operation compiled directly from a TileLang AST statement. -/
inductive FlashAttnStep where
  | copy (src dst : BufId)
  | fill (dst : BufId) (val : FillConst)
  | maskScores
  | gemm (a b c : BufId) (transA transB clearAccum : Bool)
  | reduceMax (src dst : BufId) (dim : Nat) (clear : Bool)
  | mergeMax (dst prev : BufId)
  | scoresScale (prev cur dst : BufId)
  | expScores (scores cur : BufId)
  | reduceSum (src dst : BufId) (dim : Nat) (clear : Bool)
  | logsumUpdate (ls sc ss : BufId)
  | rescaleO (outAcc sc : BufId)
  | normalizeO (outAcc ls : BufId)
  deriving Repr, BEq, DecidableEq

/-- Complete compiled representation of the `example_mha_fwd_bhsd.py` kernel. -/
structure CompiledFlashAttn where
  fastMath : Bool
  scaleLiteral : String
  allocs : List CompiledAlloc
  preLoop : List FlashAttnStep
  causalBlockSkip : Bool
  loopBody : List FlashAttnStep
  postLoop : List FlashAttnStep
  deriving Repr, BEq, DecidableEq

/-! ### 2. Exhaustive TileLang AST Compiler (`compileFlashAttn`) -/

private def parseLocalBuf : Value → Option BufId
  | .ident `Q_shared => some .qShared
  | .ident `K_shared => some .kShared
  | .ident `V_shared => some .vShared
  | .ident `O_shared => some .oShared
  | .ident `acc_s => some .accS
  | .ident `acc_s_cast => some .accSCast
  | .ident `acc_o => some .accO
  | .ident `scores_max => some .scoresMax
  | .ident `scores_max_prev => some .scoresMaxPrev
  | .ident `scores_scale => some .scoresScale
  | .ident `scores_sum => some .scoresSum
  | .ident `logsum => some .logsum
  | _ => none

private def parseLocalBufName : Name → Option BufId
  | `Q_shared => some .qShared
  | `K_shared => some .kShared
  | `V_shared => some .vShared
  | `O_shared => some .oShared
  | `acc_s => some .accS
  | `acc_s_cast => some .accSCast
  | `acc_o => some .accO
  | `scores_max => some .scoresMax
  | `scores_max_prev => some .scoresMaxPrev
  | `scores_scale => some .scoresScale
  | `scores_sum => some .scoresSum
  | `logsum => some .logsum
  | _ => none

private def isBlockRangeSlice (idxVar blockVar : Name) : Index → Bool
  | .slice
      (some (.binary .mul (.ident v1) (.ident b1)))
      (some (.binary .mul (.binary .add (.ident v2) (.integer 1)) (.ident b2))) =>
    v1 == idxVar && b1 == blockVar && v2 == idxVar && b2 == blockVar
  | _ => false

private def parseCopyOperand : Value → Option BufId
  | .index `Q [.atIndex (.ident `bz), .atIndex (.ident `by), s, .slice none none] =>
    if isBlockRangeSlice `bx `block_M s then some .qGlobal else none
  | .index `K [.atIndex (.ident `bz), .atIndex (.ident `by), s, .slice none none] =>
    if isBlockRangeSlice `k `block_N s then some .kGlobal else none
  | .index `V [.atIndex (.ident `bz), .atIndex (.ident `by), s, .slice none none] =>
    if isBlockRangeSlice `k `block_N s then some .vGlobal else none
  | .index `Output [.atIndex (.ident `bz), .atIndex (.ident `by), s, .slice none none] =>
    if isBlockRangeSlice `bx `block_M s then some .oGlobal else none
  | v => parseLocalBuf v

private def parseShapeSpec : Value → Option ShapeSpec
  | .list [.ident `block_M, .ident `dim] => some .blockM_dim
  | .list [.ident `block_N, .ident `dim] => some .blockN_dim
  | .list [.ident `block_M, .ident `block_N] => some .blockM_blockN
  | .list [.ident `block_M] => some .blockM
  | _ => none

private def parseDTypeVar : Value → Option ScalarDType
  | .ident `dtype => some .fp16
  | .ident `accum_dtype => some .fp32
  | _ => none

private def compileAlloc : Statement → Option CompiledAlloc
  | .assign (.variable nm) (.call callee [.pos shapeVal, .pos dtVal]) =>
    let sp? :=
      if callee == `T.alloc_shared then some AllocSpace.shared
      else if callee == `T.alloc_fragment then some AllocSpace.fragment
      else none
    match sp?, parseLocalBufName nm, parseShapeSpec shapeVal, parseDTypeVar dtVal with
    | some sp, some buf, some sh, some dt => some ⟨buf, sp, sh, dt⟩
    | _, _, _, _ => none
  | _ => none

private def parseFillConst : Value → Option FillConst
  | .integer 0 => some .zero
  | .neg (.call `T.infinity [.pos (.ident `accum_dtype)]) => some .negInf
  | _ => none

private def parseGemmKwargs : List Argument → Bool → Bool → Bool → Bool → Except String (Bool × Bool × Bool)
  | [], tA, tB, cl, hasPolicy =>
    if hasPolicy then .ok (tA, tB, cl)
    else .error "T.gemm missing policy=T.GemmWarpPolicy.FullRow"
  | .keyword `transpose_A (.boolean b) :: rest, _, tB, cl, hp =>
    parseGemmKwargs rest b tB cl hp
  | .keyword `transpose_B (.boolean b) :: rest, tA, _, cl, hp =>
    parseGemmKwargs rest tA b cl hp
  | .keyword `clear_accum (.boolean b) :: rest, tA, tB, _, hp =>
    parseGemmKwargs rest tA tB b hp
  | .keyword `policy (.ident `T.GemmWarpPolicy.FullRow) :: rest, tA, tB, cl, _ =>
    parseGemmKwargs rest tA tB cl true
  | _ :: _, _, _, _, _ =>
    .error "unexpected T.gemm argument"

private def isCausalMaskBranch : Statement → Bool
  | .branch (.ident `is_causal)
      [.loop [`i, `j] `T.Parallel [.pos (.ident `block_M), .pos (.ident `block_N)]
        [.assign (.variable `q_idx)
           (.binary .add (.binary .add (.binary .mul (.ident `bx) (.ident `block_M)) (.ident `i))
             (.ident `past_len)),
         .assign (.variable `k_idx)
           (.binary .add (.binary .mul (.ident `k) (.ident `block_N)) (.ident `j)),
         .assign (.index `acc_s [.atIndex (.ident `i), .atIndex (.ident `j)])
           (.call `T.if_then_else
             [.pos (.binary .ge (.ident `q_idx) (.ident `k_idx)),
              .pos (.integer 0),
              .pos (.neg (.call `T.infinity [.pos (.ident `acc_s.dtype)]))])]]
      [.loop [`i, `j] `T.Parallel [.pos (.ident `block_M), .pos (.ident `block_N)]
        [.assign (.index `acc_s [.atIndex (.ident `i), .atIndex (.ident `j)])
           (.call `T.if_then_else
             [.pos (.binary .ge
                (.binary .add (.binary .mul (.ident `k) (.ident `block_N)) (.ident `j))
                (.ident `seq_kv)),
              .pos (.neg (.call `T.infinity [.pos (.ident `acc_s.dtype)])),
              .pos (.integer 0)])]] => true
  | _ => false

private def compileStep (stmt : Statement) : Except String FlashAttnStep :=
  match stmt with
  | .invoke `T.copy [.pos srcVal, .pos dstVal] =>
    match parseCopyOperand srcVal, parseCopyOperand dstVal with
    | some s, some d => .ok (.copy s d)
    | _, _ => .error "unsupported T.copy operand"
  | .invoke `T.fill [.pos dstVal, .pos val] =>
    match parseLocalBuf dstVal, parseFillConst val with
    | some d, some c => .ok (.fill d c)
    | _, _ => .error "unsupported T.fill operand"
  | .branch .. =>
    if isCausalMaskBranch stmt then .ok .maskScores
    else .error "unexpected branch statement in flashattn loop body"
  | .invoke `T.gemm (.pos aVal :: .pos bVal :: .pos cVal :: kwArgs) =>
    match parseLocalBuf aVal, parseLocalBuf bVal, parseLocalBuf cVal with
    | some a, some b, some c => do
      let (tA, tB, cl) ← parseGemmKwargs kwArgs false false false false
      .ok (.gemm a b c tA tB cl)
    | _, _, _ => .error "unsupported T.gemm buffer operand"
  | .invoke `T.reduce_max
      [.pos srcVal, .pos dstVal, .keyword `dim (.integer 1), .keyword `clear (.boolean false)] =>
    match parseLocalBuf srcVal, parseLocalBuf dstVal with
    | some s, some d => .ok (.reduceMax s d 1 false)
    | _, _ => .error "unsupported T.reduce_max operand"
  | .invoke `T.reduce_sum [.pos srcVal, .pos dstVal, .keyword `dim (.integer 1)] =>
    match parseLocalBuf srcVal, parseLocalBuf dstVal with
    | some s, some d => .ok (.reduceSum s d 1 true)
    | _, _ => .error "unsupported T.reduce_sum operand"
  | .invoke `T.reduce_sum
      [.pos srcVal, .pos dstVal, .keyword `dim (.integer 1), .keyword `clear (.boolean true)] =>
    match parseLocalBuf srcVal, parseLocalBuf dstVal with
    | some s, some d => .ok (.reduceSum s d 1 true)
    | _, _ => .error "unsupported T.reduce_sum operand"
  | .loop [`i] `T.Parallel [.pos (.ident `block_M)]
      [.assign (.index `scores_max [.atIndex (.ident `i)])
        (.call `T.max
          [.pos (.index `scores_max [.atIndex (.ident `i)]),
           .pos (.index `scores_max_prev [.atIndex (.ident `i)])])] =>
    .ok (.mergeMax .scoresMax .scoresMaxPrev)
  | .loop [`i] `T.Parallel [.pos (.ident `block_M)]
      [.assign (.index `scores_scale [.atIndex (.ident `i)])
        (.call `T.exp2
          [.pos (.binary .sub
            (.binary .mul (.index `scores_max_prev [.atIndex (.ident `i)]) (.ident `scale))
            (.binary .mul (.index `scores_max [.atIndex (.ident `i)]) (.ident `scale)))])] =>
    .ok (.scoresScale .scoresMaxPrev .scoresMax .scoresScale)
  | .loop [`i, `j] `T.Parallel [.pos (.ident `block_M), .pos (.ident `block_N)]
      [.assign (.index `acc_s [.atIndex (.ident `i), .atIndex (.ident `j)])
        (.call `T.exp2
          [.pos (.binary .sub
            (.binary .mul (.index `acc_s [.atIndex (.ident `i), .atIndex (.ident `j)]) (.ident `scale))
            (.binary .mul (.index `scores_max [.atIndex (.ident `i)]) (.ident `scale)))])] =>
    .ok (.expScores .accS .scoresMax)
  | .loop [`i] `T.Parallel [.pos (.ident `block_M)]
      [.assign (.index `logsum [.atIndex (.ident `i)])
        (.binary .add
          (.binary .mul (.index `logsum [.atIndex (.ident `i)])
            (.index `scores_scale [.atIndex (.ident `i)]))
          (.index `scores_sum [.atIndex (.ident `i)]))] =>
    .ok (.logsumUpdate .logsum .scoresScale .scoresSum)
  | .loop [`i, `j] `T.Parallel [.pos (.ident `block_M), .pos (.ident `dim)]
      [.update (.index `acc_o [.atIndex (.ident `i), .atIndex (.ident `j)]) .mul
        (.index `scores_scale [.atIndex (.ident `i)])] =>
    .ok (.rescaleO .accO .scoresScale)
  | .loop [`i, `j] `T.Parallel [.pos (.ident `block_M), .pos (.ident `dim)]
      [.update (.index `acc_o [.atIndex (.ident `i), .atIndex (.ident `j)]) .div
        (.index `logsum [.atIndex (.ident `i)])] =>
    .ok (.normalizeO .accO .logsum)
  | _ => .error "unsupported statement in flashattn kernel body"

private def isExpectedLoopRange : Statement → Bool
  | .assign (.variable `loop_range)
      (.conditional
        (.call `T.min
          [.pos (.call `T.ceildiv [.pos (.ident `seq_kv), .pos (.ident `block_N)]),
           .pos (.call `T.ceildiv
             [.pos (.binary .add
                (.binary .mul (.binary .add (.ident `bx) (.integer 1)) (.ident `block_M))
                (.ident `past_len)),
              .pos (.ident `block_N)])])
        (.ident `is_causal)
        (.call `T.ceildiv [.pos (.ident `seq_kv), .pos (.ident `block_N)])) => true
  | _ => false

/-- Expected 12 CTA buffer allocations of `example_mha_fwd_bhsd.py` in source order. -/
def expectedAllocs : List CompiledAlloc :=
  [ ⟨.qShared, .shared, .blockM_dim, .fp16⟩,
    ⟨.kShared, .shared, .blockN_dim, .fp16⟩,
    ⟨.vShared, .shared, .blockN_dim, .fp16⟩,
    ⟨.oShared, .shared, .blockM_dim, .fp16⟩,
    ⟨.accS, .fragment, .blockM_blockN, .fp32⟩,
    ⟨.accSCast, .fragment, .blockM_blockN, .fp16⟩,
    ⟨.accO, .fragment, .blockM_dim, .fp32⟩,
    ⟨.scoresMax, .fragment, .blockM, .fp32⟩,
    ⟨.scoresMaxPrev, .fragment, .blockM, .fp32⟩,
    ⟨.scoresScale, .fragment, .blockM, .fp32⟩,
    ⟨.scoresSum, .fragment, .blockM, .fp32⟩,
    ⟨.logsum, .fragment, .blockM, .fp32⟩ ]

private def splitAllocs : List Statement → List CompiledAlloc × List Statement
  | [] => ([], [])
  | s :: rest =>
    match compileAlloc s with
    | some a =>
      let (as, tail) := splitAllocs rest
      (a :: as, tail)
    | none => ([], s :: rest)

private def splitUntilLoopRange : List Statement → Option (List Statement × Statement × List Statement)
  | [] => none
  | s :: rest =>
    match s with
    | .assign (.variable `loop_range) _ => some ([], s, rest)
    | _ =>
      match splitUntilLoopRange rest with
      | none => none
      | some (pre, lr, post) => some (s :: pre, lr, post)

private def isExpectedOuterParams : List Parameter → Bool
  | [ .required `batch, .required `heads, .required `seq_q, .required `seq_kv,
      .required `dim, .required `is_causal,
      .optional `block_M (.integer 64), .optional `block_N (.integer 64),
      .optional `num_stages (.integer 1), .optional `threads (.integer 128) ] => true
  | _ => false

private def isExpectedPrimParams : List Parameter → Bool
  | [ .tensor `Q (.ident `q_shape) (.ident `dtype),
      .tensor `K (.ident `kv_shape) (.ident `dtype),
      .tensor `V (.ident `kv_shape) (.ident `dtype),
      .tensor `Output (.ident `q_shape) (.ident `dtype) ] => true
  | _ => false

private def isExpectedKernelGrid : List Argument → Bool
  | [ .pos (.call `T.ceildiv [.pos (.ident `seq_q), .pos (.ident `block_M)]),
      .pos (.ident `heads),
      .pos (.ident `batch),
      .keyword `threads (.ident `threads) ] => true
  | _ => false

private def checkOuterSetup : List Statement → Except String String
  | [ .assign (.variable `scale)
        (.binary .mul
          (.binary .pow (.binary .div (.decimal "1.0") (.ident `dim)) (.decimal "0.5"))
          (.decimal "1.44269504")),
      .assign (.variable `q_shape) (.list [.ident `batch, .ident `heads, .ident `seq_q, .ident `dim]),
      .assign (.variable `kv_shape) (.list [.ident `batch, .ident `heads, .ident `seq_kv, .ident `dim]),
      .assign (.variable `dtype) (.ident `T.float16),
      .assign (.variable `accum_dtype) (.ident `T.float32),
      .assign (.variable `past_len) (.binary .sub (.ident `seq_kv) (.ident `seq_q)),
      .assertStatic (.binary .ge (.ident `past_len) (.integer 0))
        (some "seq_kv must be greater than or equal to seq_q") ] =>
    .ok "1.44269504"
  | _ => .error "unexpected factory setup statements"

private def compileSteps : List Statement → Except String (List FlashAttnStep)
  | [] => .ok []
  | s :: ss =>
    match compileStep s, compileSteps ss with
    | .ok step, .ok rest => .ok (step :: rest)
    | .error e, _ => .error e
    | _, .error e => .error e

/-- Exhaustive AST compiler from a TileLang `Program` to a typed `CompiledFlashAttn` contract
plan. Rejects any unexpected decorator, parameter, setup statement, scale literal, assertion,
grid launch, allocation, `loop_range`, pipelined loop header, or body statement. -/
def compileFlashAttn (p : Program) : Except String CompiledFlashAttn := do
  if p.mode != .tileLang then
    throw "expected tileLang mode"
  if !p.layouts.isEmpty then
    throw "unexpected layout helpers"
  let fastMath ← match p.jit with
    | some [.outputs [3], .flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) true] =>
      pure true
    | _ => throw "expected @tilelang.jit(out_idx=[3], pass_configs={TL_ENABLE_FAST_MATH: True})"
  let (outer, prim) ← match p.definition with
    | .factory outer [] prim `main => pure (outer, prim)
    | _ => throw "expected factory returning main with no macros"
  if outer.name != `flashattn then
    throw "expected factory name flashattn"
  if !isExpectedOuterParams outer.params then
    throw "unexpected factory parameters"
  let scaleLit ← checkOuterSetup outer.body
  if prim.name != `main then
    throw "expected prim_func name main"
  if !isExpectedPrimParams prim.params then
    throw "unexpected prim_func tensor signature"
  let kernelBody ← match prim.body with
    | [.kernel grid [`bx, `by, `bz] body] =>
      if isExpectedKernelGrid grid then pure body
      else throw "unexpected T.Kernel launch grid or threads"
    | _ => throw "expected single T.Kernel launch with binders (bx, by, bz)"
  let (allocs, afterAllocs) := splitAllocs kernelBody
  if allocs != expectedAllocs then
    throw "CTA buffer allocations do not match example_mha_fwd_bhsd.py"
  let (preStmts, lrStmt, afterLR) ← match splitUntilLoopRange afterAllocs with
    | some t => pure t
    | none => throw "missing loop_range assignment"
  if !isExpectedLoopRange lrStmt then
    throw "unexpected loop_range expression"
  let preLoop ← compileSteps preStmts
  let (loopStmts, postStmts) ← match afterLR with
    | .loop [`k] `T.Pipelined
        [.pos (.ident `loop_range), .keyword `num_stages (.ident `num_stages)] body :: post =>
      pure (body, post)
    | _ => throw "expected T.Pipelined(loop_range, num_stages=num_stages) loop"
  let loopBody ← compileSteps loopStmts
  let postLoop ← compileSteps postStmts
  pure {
    fastMath := fastMath
    scaleLiteral := scaleLit
    allocs := allocs
    preLoop := preLoop
    causalBlockSkip := true
    loopBody := loopBody
    postLoop := postLoop
  }

/-- Expected compiled contract plan for `example_mha_fwd_bhsd.py` (`4` pre-loop steps,
`15` KV-block loop steps, `3` post-loop steps). -/
def expectedCompiledFlashAttn : CompiledFlashAttn :=
  { fastMath := true
    scaleLiteral := "1.44269504"
    allocs := expectedAllocs
    preLoop :=
      [ .copy .qGlobal .qShared,
        .fill .accO .zero,
        .fill .logsum .zero,
        .fill .scoresMax .negInf ]
    causalBlockSkip := true
    loopBody :=
      [ .copy .kGlobal .kShared,
        .maskScores,
        .gemm .qShared .kShared .accS false true false,
        .copy .scoresMax .scoresMaxPrev,
        .fill .scoresMax .negInf,
        .reduceMax .accS .scoresMax 1 false,
        .mergeMax .scoresMax .scoresMaxPrev,
        .scoresScale .scoresMaxPrev .scoresMax .scoresScale,
        .expScores .accS .scoresMax,
        .reduceSum .accS .scoresSum 1 true,
        .logsumUpdate .logsum .scoresScale .scoresSum,
        .copy .accS .accSCast,
        .rescaleO .accO .scoresScale,
        .copy .vGlobal .vShared,
        .gemm .accSCast .vShared .accO false false false ]
    postLoop :=
      [ .normalizeO .accO .logsum,
        .copy .accO .oShared,
        .copy .oShared .oGlobal ] }

/-- **In-kernel compilation certificate:** compiling the elaborated `Program` AST
`flashattnProgram` succeeds and yields `expectedCompiledFlashAttn` identically. -/
theorem compileFlashAttn_flashattnProgram :
    compileFlashAttn flashattnProgram = .ok expectedCompiledFlashAttn := rfl

/-! ### 3. Independent Contract Lowering & Semantic Equivalence to `runTileLangForward` -/

noncomputable section

/-- Resolve a symbolic `BufId` to its concrete `Expr.Region` for CTA `(bz, by_, bx)`
(and KV-block index `k?` when accessing `K` or `V` global tiles). -/
def bufRegion (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (k? : Option (Fin cfg.kvBlocks)) : BufId → Option Expr.Region
  | .qGlobal => some (cfg.qTile bz by_ bx)
  | .kGlobal => k?.map (cfg.kTile bz by_)
  | .vGlobal => k?.map (cfg.vTile bz by_)
  | .oGlobal => some (cfg.oTile bz by_ bx)
  | .qShared => some (cfg.qShared bz by_ bx)
  | .kShared => some (cfg.kShared bz by_ bx)
  | .vShared => some (cfg.vShared bz by_ bx)
  | .oShared => some (cfg.oShared bz by_ bx)
  | .accS => some (cfg.accS bz by_ bx)
  | .accSCast => some (cfg.accSCast bz by_ bx)
  | .accO => some (cfg.accO bz by_ bx)
  | .scoresMax => some (cfg.scoresMax bz by_ bx)
  | .scoresMaxPrev => some (cfg.scoresMaxPrev bz by_ bx)
  | .scoresScale => some (cfg.scoresScale bz by_ bx)
  | .scoresSum => some (cfg.scoresSum bz by_ bx)
  | .logsum => some (cfg.logsum bz by_ bx)

/-- Concrete extents of a `BufId` under geometry `cfg`. -/
def bufShape (cfg : Config) : BufId → List Nat
  | .qGlobal | .oGlobal | .qShared | .oShared | .accO => [cfg.blockM, cfg.D]
  | .kGlobal | .vGlobal | .kShared | .vShared => [cfg.blockN, cfg.D]
  | .accS | .accSCast => [cfg.blockM, cfg.blockN]
  | .scoresMax | .scoresMaxPrev | .scoresScale | .scoresSum | .logsum => [cfg.blockM]

/-- Lower one compiled `FlashAttnStep` directly to its signed A5 `Ops.Contract`
(independently of `preLoopContracts`, `kvBlockContracts`, and `postLoopContracts`). -/
def stepContract (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (k? : Option (Fin cfg.kvBlocks)) : FlashAttnStep → Option Contract
  | .copy src dst => do
    let rS ← bufRegion cfg bz by_ bx k? src
    let rD ← bufRegion cfg bz by_ bx k? dst
    pure (copyContract .triv (cfg.agent bz by_ bx) rS rD)
  | .fill dst val => do
    let rD ← bufRegion cfg bz by_ bx k? dst
    let cell := match val with
      | .zero => floatCell .fp32 (some 0)
      | .negInf => floatCell .fp32 ⊥
    pure (fillContract (cfg.agent bz by_ bx) rD cell)
  | .maskScores => do
    let k ← k?
    pure (maskScoresContract cfg isCausal bz by_ bx k)
  | .gemm a b c transA transB clearAccum => do
    let rA ← bufRegion cfg bz by_ bx k? a
    let rB ← bufRegion cfg bz by_ bx k? b
    let rC ← bufRegion cfg bz by_ bx k? c
    pure (gemmContract supportConservative (cfg.agent bz by_ bx) rA rB rC
      (bufShape cfg a) (bufShape cfg b) (bufShape cfg c) transA transB clearAccum)
  | .reduceMax src dst dim cl =>
    if src == .accS && dst == .scoresMax && dim == 1 && cl == false then
      some (reduceMaxWithBotContract (cfg.agent bz by_ bx)
        (cfg.accS bz by_ bx) (cfg.scoresMax bz by_ bx))
    else none
  | .mergeMax dst prev =>
    if dst == .scoresMax && prev == .scoresMaxPrev then
      some (mergeMaxContract cfg bz by_ bx)
    else none
  | .scoresScale prev cur dst =>
    if prev == .scoresMaxPrev && cur == .scoresMax && dst == .scoresScale then
      some (scoresScaleContract cfg bz by_ bx)
    else none
  | .expScores scores cur =>
    if scores == .accS && cur == .scoresMax then
      some (expScoresContract cfg bz by_ bx)
    else none
  | .reduceSum src dst dim clear => do
    let rS ← bufRegion cfg bz by_ bx k? src
    let rD ← bufRegion cfg bz by_ bx k? dst
    pure (reduceContract .sum (cfg.agent bz by_ bx) rS rD dim clear)
  | .logsumUpdate ls sc ss =>
    if ls == .logsum && sc == .scoresScale && ss == .scoresSum then
      some (logsumUpdateContract cfg bz by_ bx)
    else none
  | .rescaleO outAcc sc =>
    if outAcc == .accO && sc == .scoresScale then
      some (rescaleOContract cfg bz by_ bx)
    else none
  | .normalizeO outAcc ls =>
    if outAcc == .accO && ls == .logsum then
      some (normalizeOContract cfg bz by_ bx)
    else none

/-- Execute an ordered list of compiled `FlashAttnStep`s left-to-right. -/
def runSteps (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (k? : Option (Fin cfg.kvBlocks)) : List FlashAttnStep → DistState → Option DistState
  | [], σ => some σ
  | s :: ss, σ =>
    match stepContract cfg isCausal bz by_ bx k? s with
    | none => none
    | some c => (c.run σ).bind (runSteps cfg isCausal bz by_ bx k? ss)

/-- Execute the first `n` KV-block iterations of a compiled loop body (`n ≤ cfg.kvBlocks`). -/
def evalCompiledKVBlocks (body : List FlashAttnStep) (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    (n : Nat) → n ≤ cfg.kvBlocks → DistState → Option DistState
  | 0, _, σ => some σ
  | n + 1, hn, σ =>
    (evalCompiledKVBlocks body cfg isCausal bz by_ bx n (Nat.le_of_succ_le hn) σ).bind
      (runSteps cfg isCausal bz by_ bx (some ⟨n, hn⟩) body)

/-- Execute a `CompiledFlashAttn` plan on CTA `(bz, by_, bx)`. -/
def evalCompiledFlashAttn (compiled : CompiledFlashAttn) (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (σ : DistState) :
    Option DistState :=
  let loopRange :=
    if compiled.causalBlockSkip && isCausal then cfg.causalLoopRange bx else cfg.kvBlocks
  let hle : loopRange ≤ cfg.kvBlocks := by
    dsimp only [loopRange]; split_ifs
    · exact cfg.causalLoopRange_le_kvBlocks bx
    · exact le_refl _
  (runSteps cfg isCausal bz by_ bx none compiled.preLoop σ).bind fun σ1 =>
  (evalCompiledKVBlocks compiled.loopBody cfg isCausal bz by_ bx loopRange hle σ1).bind fun σ2 =>
  runSteps cfg isCausal bz by_ bx none compiled.postLoop σ2

/-- Compile and execute an arbitrary TileLang `Program` AST on CTA `(bz, by_, bx)`. -/
def evalFlashAttnProgram (p : Program) (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (σ : DistState) :
    Option DistState :=
  match compileFlashAttn p with
  | .error _ => none
  | .ok compiled => evalCompiledFlashAttn compiled cfg isCausal bz by_ bx σ

/-- Compile and execute a TileLang `Program` AST across an arbitrary CTA schedule `sched`. -/
def evalFlashAttnProgramGrid (p : Program) (cfg : Config) (isCausal : Bool)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.qBlocks)) (σ : DistState) :
    Option DistState :=
  sched.foldlM (fun st q => evalFlashAttnProgram p cfg isCausal q.1 q.2.1 q.2.2 st) σ

private theorem runSteps_expected_preLoop (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (σ : DistState) :
    runSteps cfg isCausal bz by_ bx none expectedCompiledFlashAttn.preLoop σ =
      runContracts (preLoopContracts cfg bz by_ bx) σ := rfl

private theorem runSteps_expected_loopBody (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (k : Fin cfg.kvBlocks)
    (σ : DistState) :
    runSteps cfg isCausal bz by_ bx (some k) expectedCompiledFlashAttn.loopBody σ =
      runContracts (kvBlockContracts cfg isCausal bz by_ bx k) σ := rfl

private theorem runSteps_expected_postLoop (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (σ : DistState) :
    runSteps cfg isCausal bz by_ bx none expectedCompiledFlashAttn.postLoop σ =
      runContracts (postLoopContracts cfg bz by_ bx) σ := rfl

private theorem evalCompiledKVBlocks_expected_eq_runKVBlocks (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (n : Nat) (hn : n ≤ cfg.kvBlocks) (σ : DistState) :
    evalCompiledKVBlocks expectedCompiledFlashAttn.loopBody cfg isCausal bz by_ bx n hn σ =
      runKVBlocks cfg isCausal bz by_ bx n hn σ := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [evalCompiledKVBlocks, runKVBlocks, ih]
    cases runKVBlocks cfg isCausal bz by_ bx n (Nat.le_of_succ_le hn) σ with
    | none => rfl
    | some σ' => exact runSteps_expected_loopBody cfg isCausal bz by_ bx ⟨n, hn⟩ σ'

/-- **Main AST-to-contract correspondence theorem (#2259):**
Compiling and executing the elaborated `flashattnProgram` AST produces the exact same
`Option DistState` as `runTileLangForward` for every geometry `cfg`, causal flag `isCausal`,
CTA `(bz, by_, bx)`, and initial state `σ`. -/
theorem flashattnProgram_eval_eq_runTileLangForward
    (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (σ : DistState) :
    evalFlashAttnProgram flashattnProgram cfg isCausal bz by_ bx σ =
      runTileLangForward cfg isCausal bz by_ bx σ := by
  unfold evalFlashAttnProgram
  rw [compileFlashAttn_flashattnProgram]
  unfold evalCompiledFlashAttn runTileLangForward
  have hskip : expectedCompiledFlashAttn.causalBlockSkip = true := rfl
  simp only [hskip, Bool.true_and]
  rw [runSteps_expected_preLoop]
  cases runContracts (preLoopContracts cfg bz by_ bx) σ with
  | none => rfl
  | some σ1 =>
    simp only [Option.bind_some]
    rw [evalCompiledKVBlocks_expected_eq_runKVBlocks]
    cases runKVBlocks cfg isCausal bz by_ bx
        (if isCausal then cfg.causalLoopRange bx else cfg.kvBlocks) _ σ1 with
    | none => rfl
    | some σ2 => exact runSteps_expected_postLoop cfg isCausal bz by_ bx σ2

/-- **Whole-grid AST-to-contract correspondence theorem:** across every CTA schedule `sched`,
`evalFlashAttnProgramGrid flashattnProgram` agrees identically with `runTileLangGrid`. -/
theorem flashattnProgram_evalGrid_eq_runTileLangGrid
    (cfg : Config) (isCausal : Bool)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.qBlocks)) (σ : DistState) :
    evalFlashAttnProgramGrid flashattnProgram cfg isCausal sched σ =
      runTileLangGrid cfg isCausal sched σ := by
  induction sched generalizing σ with
  | nil => rfl
  | cons q qs ih =>
    simp only [evalFlashAttnProgramGrid, runTileLangGrid, List.foldlM_cons, bind, Option.bind]
    rw [flashattnProgram_eval_eq_runTileLangForward]
    cases runTileLangForward cfg isCausal q.1 q.2.1 q.2.2 σ with
    | none => rfl
    | some σ1 => exact ih σ1

/-- **End-to-end per-CTA correctness directly on `flashattnProgram`.** -/
theorem flashattnProgram_causal_forward_cta_correct (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D) (σ₀ : DistState)
    (hin : InputsLoaded cfg σ₀ q k v) :
    ∃ σFinal, evalFlashAttnProgram flashattnProgram cfg true bz by_ bx σ₀ = some σFinal ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D) (hrow : bx.val * cfg.blockM + i.val < cfg.T),
        σFinal.cell (cfg.qGlobalAddr "Output" bz by_ (bx.val * cfg.blockM + i.val) d.val) =
          floatCell .fp16 (some (sdpa q k v (bz, by_, ⟨bx.val * cfg.blockM + i.val, hrow⟩, d, ⟨⟩)))) ∧
      (∀ (p : Addr) (r : Rank), p.space = .global r → p ∉ (cfg.oTile bz by_ bx).cells →
        σFinal.cell p = σ₀.cell p) := by
  simpa only [flashattnProgram_eval_eq_runTileLangForward] using
    tilelang_causal_forward_cta_correct cfg bz by_ bx q k v σ₀ hin

/-- **End-to-end whole-grid correctness directly on `flashattnProgram` against `Spec.sdpa`.** -/
theorem flashattnProgram_causal_forward_grid_correct (cfg : Config)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.qBlocks))
    (hnd : sched.Nodup)
    (hcov : ∀ p : Fin cfg.B × Fin cfg.H × Fin cfg.qBlocks, p ∈ sched)
    (σ₀ : DistState) (hin : InputsLoaded cfg σ₀ q k v) :
    ∃ σFinal, evalFlashAttnProgramGrid flashattnProgram cfg true sched σ₀ = some σFinal ∧
      (∀ (bz : Fin cfg.B) (by_ : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
        σFinal.cell (cfg.qGlobalAddr "Output" bz by_ s.val d.val) =
          floatCell .fp16 (some (sdpa q k v (bz, by_, s, d, ⟨⟩)))) ∧
      (∀ (p : Addr) (r : Rank), p.space = .global r → p.region ≠ ⟨"Output"⟩ →
        σFinal.cell p = σ₀.cell p) := by
  simpa only [flashattnProgram_evalGrid_eq_runTileLangGrid] using
    tilelang_causal_forward_grid_correct cfg q k v sched hnd hcov σ₀ hin

end

/-! ### 4. One-Line AST Mutation Helpers (Computable) -/

/-- Apply a transformation `f` to every statement in the `T.Kernel` body of a factory `Program`. -/
def mapKernelBody (f : List Statement → List Statement) (p : Program) : Program :=
  match p.definition with
  | .factory outer macros prim ret =>
    let primBody' := prim.body.map fun
      | .kernel grid binders body => .kernel grid binders (f body)
      | s => s
    { p with definition := .factory outer macros { prim with body := primBody' } ret }
  | _ => p

/-- Apply a transformation `f` to every statement in the `T.Pipelined` loop body. -/
def mapPipelinedBody (f : List Statement → List Statement) (p : Program) : Program :=
  mapKernelBody (fun body => body.map fun
    | .loop bs `T.Pipelined args lbody => .loop bs `T.Pipelined args (f lbody)
    | s => s) p

/-- AST Mutation 1: flip `q_idx >= k_idx` to strict `q_idx > k_idx` (drops causal diagonal). -/
def mutFlashAttn_causalStrictGt : Program :=
  mapPipelinedBody (fun stmts => stmts.map fun
    | .branch cond yes no =>
      let yes' := yes.map fun
        | .loop bs it args body =>
          let body' := body.map fun
            | .assign dst (.call `T.if_then_else [.pos (.binary .ge a b), t, e]) =>
              .assign dst (.call `T.if_then_else [.pos (.binary .gt a b), t, e])
            | s => s
          .loop bs it args body'
        | s => s
      .branch cond yes' no
    | s => s) flashattnProgram

/-- AST Mutation 2: change `transpose_B=True` to `transpose_B=False` on QK `T.gemm`. -/
def mutFlashAttn_dropTransposeB : Program :=
  mapPipelinedBody (fun stmts => stmts.map fun
    | .invoke `T.gemm args =>
      .invoke `T.gemm (args.map fun
        | .keyword `transpose_B (.boolean true) => .keyword `transpose_B (.boolean false)
        | a => a)
    | s => s) flashattnProgram

/-- AST Mutation 3: drop the post-loop `acc_o[i, j] /= logsum[i]` normalization loop. -/
def mutFlashAttn_dropNormalize : Program :=
  mapKernelBody (fun stmts => stmts.filter fun
    | .loop [`i, `j] `T.Parallel _ [.update (.index `acc_o _) .div _] => false
    | _ => true) flashattnProgram

/-- AST Mutation 4: drop the final `T.copy(O_shared, Output[...])` global store. -/
def mutFlashAttn_dropOutputCopy : Program :=
  mapKernelBody (fun stmts => stmts.filter fun
    | .invoke `T.copy [.pos (.ident `O_shared), .pos (.index `Output _)] => false
    | _ => true) flashattnProgram

/-- AST Mutation 5: flip `clear=False` to `clear=True` on `T.reduce_max`. -/
def mutFlashAttn_reduceMaxClearTrue : Program :=
  mapPipelinedBody (fun stmts => stmts.map fun
    | .invoke `T.reduce_max args =>
      .invoke `T.reduce_max (args.map fun
        | .keyword `clear (.boolean false) => .keyword `clear (.boolean true)
        | a => a)
    | s => s) flashattnProgram

/-- AST Mutation 6: corrupt `dim=1` to `dim=0` on `T.reduce_sum`. -/
def mutFlashAttn_reduceSumDim0 : Program :=
  mapPipelinedBody (fun stmts => stmts.map fun
    | .invoke `T.reduce_sum args =>
      .invoke `T.reduce_sum (args.map fun
        | .keyword `dim (.integer 1) => .keyword `dim (.integer 0)
        | a => a)
    | s => s) flashattnProgram

/-- AST Mutation 7: corrupt `1.44269504` to `1.0` in `scale = (1.0 / dim) ** 0.5 * 1.44269504`. -/
def mutFlashAttn_scaleLiteral : Program :=
  match flashattnProgram.definition with
  | .factory outer macros prim ret =>
    let body' := outer.body.map fun
      | .assign (.variable `scale) (.binary .mul lhs (.decimal "1.44269504")) =>
        .assign (.variable `scale) (.binary .mul lhs (.decimal "1.0"))
      | s => s
    { flashattnProgram with definition := .factory { outer with body := body' } macros prim ret }
  | _ => flashattnProgram

/-- AST Mutation 8: flip `TL_ENABLE_FAST_MATH: True` to `False` in `@tilelang.jit`. -/
def mutFlashAttn_fastMathFalse : Program :=
  { flashattnProgram with
    jit := flashattnProgram.jit.map fun opts => opts.map fun
      | .flag k true => .flag k false
      | o => o }

/-- AST Mutation 9: drop `* scores_scale[i]` from `logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]`. -/
def mutFlashAttn_dropLogsumScale : Program :=
  mapPipelinedBody (fun stmts => stmts.map fun
    | .loop [`i] `T.Parallel args
        [.assign (.index `logsum [.atIndex (.ident `i)])
          (.binary .add (.binary .mul ls _) ss)] =>
      .loop [`i] `T.Parallel args
        [.assign (.index `logsum [.atIndex (.ident `i)]) (.binary .add ls ss)]
    | s => s) flashattnProgram

/-! ### 5. Two-Sided Negative Mutation Control Proofs -/

/-- Helper: every compiled AST mutation below differs from `flashattnProgram`. -/
theorem ast_mutations_rejected_in_kernel :
    (compileFlashAttn mutFlashAttn_causalStrictGt).isOk = false ∧
    (compileFlashAttn mutFlashAttn_reduceMaxClearTrue).isOk = false ∧
    (compileFlashAttn mutFlashAttn_reduceSumDim0).isOk = false ∧
    (compileFlashAttn mutFlashAttn_scaleLiteral).isOk = false ∧
    (compileFlashAttn mutFlashAttn_fastMathFalse).isOk = false ∧
    (compileFlashAttn mutFlashAttn_dropLogsumScale).isOk = false ∧
    compileFlashAttn mutFlashAttn_dropTransposeB ≠ compileFlashAttn flashattnProgram ∧
    compileFlashAttn mutFlashAttn_dropNormalize ≠ compileFlashAttn flashattnProgram ∧
    compileFlashAttn mutFlashAttn_dropOutputCopy ≠ compileFlashAttn flashattnProgram := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl,
    (by intro h; have := congrArg (· == .ok expectedCompiledFlashAttn) h; cases this),
    (by intro h; have := congrArg (· == .ok expectedCompiledFlashAttn) h; cases this),
    (by intro h; have := congrArg (· == .ok expectedCompiledFlashAttn) h; cases this)⟩

noncomputable section

private theorem runTileLangForward_cfg4_bx1_isSome :
    ∃ σC, runTileLangForward cfg4 true 0 0 1 σ4 = some σC := by
  obtain ⟨_, σC, _, hrunC, _, _, _, _⟩ := witness_noncausal_negative_control
  exact ⟨σC, hrunC⟩

/-- Generic lemma: if `compileFlashAttn` rejects a mutated `Program`, then `evalFlashAttnProgram`
returns `none` and strictly disagrees with `runTileLangForward` on `cfg4, σ4`. -/
theorem eval_rejected_program_ne_runTileLangForward (p : Program)
    (hrej : (compileFlashAttn p).isOk = false) :
    evalFlashAttnProgram p cfg4 true 0 0 1 σ4 ≠ runTileLangForward cfg4 true 0 0 1 σ4 := by
  obtain ⟨σC, hrunC⟩ := runTileLangForward_cfg4_bx1_isSome
  rw [hrunC]
  unfold evalFlashAttnProgram
  cases hc : compileFlashAttn p with
  | error _ => simp
  | ok _ => rw [hc] at hrej; cases hrej

/-- **AST-side negative control 1 (6 compiler-rejected one-line mutations):**
flipping `q_idx >= k_idx` to `>`, `clear=False` to `True` on `T.reduce_max`, `dim=1` to `0` on
`T.reduce_sum`, `1.44269504` to `1.0`, `TL_ENABLE_FAST_MATH: True` to `False`, or dropping
`* scores_scale[i]` in `logsum` each causes `evalFlashAttnProgram` to fail and strictly disagree
with `runTileLangForward` on `cfg4, σ4`. -/
theorem ast_rejected_mutations_diverge_from_runTileLangForward :
    evalFlashAttnProgram mutFlashAttn_causalStrictGt cfg4 true 0 0 1 σ4 ≠
      runTileLangForward cfg4 true 0 0 1 σ4 ∧
    evalFlashAttnProgram mutFlashAttn_reduceMaxClearTrue cfg4 true 0 0 1 σ4 ≠
      runTileLangForward cfg4 true 0 0 1 σ4 ∧
    evalFlashAttnProgram mutFlashAttn_reduceSumDim0 cfg4 true 0 0 1 σ4 ≠
      runTileLangForward cfg4 true 0 0 1 σ4 ∧
    evalFlashAttnProgram mutFlashAttn_scaleLiteral cfg4 true 0 0 1 σ4 ≠
      runTileLangForward cfg4 true 0 0 1 σ4 ∧
    evalFlashAttnProgram mutFlashAttn_fastMathFalse cfg4 true 0 0 1 σ4 ≠
      runTileLangForward cfg4 true 0 0 1 σ4 ∧
    evalFlashAttnProgram mutFlashAttn_dropLogsumScale cfg4 true 0 0 1 σ4 ≠
      runTileLangForward cfg4 true 0 0 1 σ4 := by
  obtain ⟨h1, h2, h3, h4, h5, h6, _, _, _⟩ := ast_mutations_rejected_in_kernel
  exact ⟨
    eval_rejected_program_ne_runTileLangForward _ h1,
    eval_rejected_program_ne_runTileLangForward _ h2,
    eval_rejected_program_ne_runTileLangForward _ h3,
    eval_rejected_program_ne_runTileLangForward _ h4,
    eval_rejected_program_ne_runTileLangForward _ h5,
    eval_rejected_program_ne_runTileLangForward _ h6⟩

private theorem gemm_qk_noTransposeB_none (σ : DistState) :
    (gemmContract supportConservative (cfg4.agent 0 0 1)
      (cfg4.qShared 0 0 1) (cfg4.kShared 0 0 1) (cfg4.accS 0 0 1)
      [cfg4.blockM, cfg4.D] [cfg4.blockN, cfg4.D] [cfg4.blockM, cfg4.blockN]
      false false false).run σ = none := by
  have hpre : ¬ gemmAdmits supportConservative (cfg4.agent 0 0 1)
      (cfg4.qShared 0 0 1) (cfg4.kShared 0 0 1) (cfg4.accS 0 0 1)
      [cfg4.blockM, cfg4.D] [cfg4.blockN, cfg4.D] [cfg4.blockM, cfg4.blockN]
      false false = true := by
    have hdim : gemmDims? (cfg4.qShared 0 0 1) (cfg4.kShared 0 0 1) (cfg4.accS 0 0 1)
        false false = none := rfl
    simp [gemmAdmits, hdim]
  exact Contract.run_eq_none_of_not_pre _ hpre

private def expectedDropTransposeB : CompiledFlashAttn :=
  { expectedCompiledFlashAttn with
    loopBody :=
      [ .copy .kGlobal .kShared,
        .maskScores,
        .gemm .qShared .kShared .accS false false false,
        .copy .scoresMax .scoresMaxPrev,
        .fill .scoresMax .negInf,
        .reduceMax .accS .scoresMax 1 false,
        .mergeMax .scoresMax .scoresMaxPrev,
        .scoresScale .scoresMaxPrev .scoresMax .scoresScale,
        .expScores .accS .scoresMax,
        .reduceSum .accS .scoresSum 1 true,
        .logsumUpdate .logsum .scoresScale .scoresSum,
        .copy .accS .accSCast,
        .rescaleO .accO .scoresScale,
        .copy .vGlobal .vShared,
        .gemm .accSCast .vShared .accO false false false ] }

private theorem compile_mut_dropTransposeB :
    compileFlashAttn mutFlashAttn_dropTransposeB = .ok expectedDropTransposeB := rfl

private theorem runSteps_none_of_step_none (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (k? : Option (Fin cfg.kvBlocks)) (pre : List FlashAttnStep) (bad : FlashAttnStep)
    (post : List FlashAttnStep)
    (hbad : ∀ σ, match stepContract cfg isCausal bz by_ bx k? bad with
      | none => True
      | some c => c.run σ = none)
    (σ : DistState) :
    runSteps cfg isCausal bz by_ bx k? (pre ++ bad :: post) σ = none := by
  induction pre generalizing σ with
  | nil =>
    simp only [List.nil_append, runSteps]
    have hb := hbad σ
    cases hstep : stepContract cfg isCausal bz by_ bx k? bad with
    | none => rfl
    | some c =>
      rw [hstep] at hb
      simp only [hb, Option.bind_none]
  | cons s ss ih =>
    simp only [List.cons_append, runSteps]
    cases stepContract cfg isCausal bz by_ bx k? s with
    | none => rfl
    | some c =>
      dsimp only
      cases c.run σ with
      | none => rfl
      | some σ1 => exact ih σ1

private theorem runSteps_dropTransposeB_none (k : Fin cfg4.kvBlocks) (σ : DistState) :
    runSteps cfg4 true 0 0 1 (some k) expectedDropTransposeB.loopBody σ = none := by
  have hlist : expectedDropTransposeB.loopBody =
      [.copy .kGlobal .kShared, .maskScores] ++
        .gemm .qShared .kShared .accS false false false :: expectedDropTransposeB.loopBody.drop 3 := rfl
  rw [hlist]
  exact runSteps_none_of_step_none cfg4 true 0 0 1 (some k)
    [.copy .kGlobal .kShared, .maskScores]
    (.gemm .qShared .kShared .accS false false false)
    (expectedDropTransposeB.loopBody.drop 3)
    (fun s => gemm_qk_noTransposeB_none s) σ

private theorem evalCompiledKVBlocks_none_of_body_none (body : List FlashAttnStep)
    (cfg : Config) (isCausal : Bool) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (hbody : ∀ (k : Fin cfg.kvBlocks) (σ : DistState),
      runSteps cfg isCausal bz by_ bx (some k) body σ = none)
    (n : Nat) (hpos : 0 < n) (hn : n ≤ cfg.kvBlocks) (σ : DistState) :
    evalCompiledKVBlocks body cfg isCausal bz by_ bx n hn σ = none := by
  cases n with
  | zero => omega
  | succ m =>
    simp only [evalCompiledKVBlocks]
    cases evalCompiledKVBlocks body cfg isCausal bz by_ bx m (Nat.le_of_succ_le hn) σ with
    | none => rfl
    | some σ' => exact hbody ⟨m, hn⟩ σ'

/-- **AST-side negative control 2 (semantic divergence on `transpose_B=False`):**
mutating `transpose_B=True` to `False` on the QK `T.gemm` in `flashattnProgram` compiles to a
distinct `CompiledFlashAttn` whose execution fails GEMM dimension admissibility (`[2,4] @ [2,4]`)
on `cfg4`, returning `none` while `runTileLangForward` succeeds. -/
theorem ast_mutation_dropTransposeB_diverges :
    compileFlashAttn mutFlashAttn_dropTransposeB ≠ compileFlashAttn flashattnProgram ∧
    evalFlashAttnProgram mutFlashAttn_dropTransposeB cfg4 true 0 0 1 σ4 = none ∧
    evalFlashAttnProgram mutFlashAttn_dropTransposeB cfg4 true 0 0 1 σ4 ≠
      runTileLangForward cfg4 true 0 0 1 σ4 := by
  have hneCompile : compileFlashAttn mutFlashAttn_dropTransposeB ≠ compileFlashAttn flashattnProgram := by
    rw [compile_mut_dropTransposeB, compileFlashAttn_flashattnProgram]
    intro h; cases h
  have hnone : evalFlashAttnProgram mutFlashAttn_dropTransposeB cfg4 true 0 0 1 σ4 = none := by
    unfold evalFlashAttnProgram
    rw [compile_mut_dropTransposeB]
    dsimp only [evalCompiledFlashAttn]
    cases runSteps cfg4 true 0 0 1 none expectedDropTransposeB.preLoop σ4 with
    | none => rfl
    | some σ1 =>
      simp only [Option.bind_some]
      have hpos : 0 < (if expectedDropTransposeB.causalBlockSkip && true then cfg4.causalLoopRange 1
          else cfg4.kvBlocks) := by decide
      rw [evalCompiledKVBlocks_none_of_body_none expectedDropTransposeB.loopBody cfg4 true 0 0 1
        runSteps_dropTransposeB_none _ hpos _ σ1]
      rfl
  obtain ⟨σC, hrunC⟩ := runTileLangForward_cfg4_bx1_isSome
  refine ⟨hneCompile, hnone, ?_⟩
  rw [hnone, hrunC]
  intro h; cases h

/-- True iff `b` is one of the 12 CTA-private shared/fragment buffers (never global memory). -/
private def BufId.isLocal : BufId → Bool
  | .qGlobal | .kGlobal | .vGlobal | .oGlobal => false
  | _ => true

/-- True iff `s` writes exclusively to CTA-private shared or fragment buffers. -/
private def FlashAttnStep.writesLocalOnly : FlashAttnStep → Bool
  | .copy _ dst => dst.isLocal
  | .fill dst _ => dst.isLocal
  | .gemm _ _ c _ _ _ => c.isLocal
  | .reduceSum _ dst _ _ => dst.isLocal
  | _ => true

private theorem bufRegion_isLocal_ne_global (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (k? : Option (Fin cfg.kvBlocks)) (b : BufId) (hb : b.isLocal = true)
    (r : Expr.Region) (hr : bufRegion cfg bz by_ bx k? b = some r) :
    r.base.space ≠ .global 0 := by
  cases b <;> simp [BufId.isLocal] at hb
  all_goals
    simp only [bufRegion, Option.some.injEq] at hr
    subst hr
    intro h; cases h

private theorem step_preserves_global_of_writesLocalOnly (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (k? : Option (Fin cfg.kvBlocks)) (s : FlashAttnStep)
    (hloc : s.writesLocalOnly = true)
    (c : Contract) (hc : stepContract cfg isCausal bz by_ bx k? s = some c)
    {σ σ' : DistState} (hrun : c.run σ = some σ')
    {p : Addr} (hp : p.space = .global 0) :
    σ'.cell p = σ.cell p := by
  have hne_sp : ∀ (r : Expr.Region), r.base.space ≠ .global 0 → p ∉ r.cells := by
    intro r hne hmem
    rcases List.mem_map.1 (Expr.mem_cells.1 hmem) with ⟨idx, _, haddr⟩
    have : p.space = (r.addrAt idx).space := congrArg Addr.space haddr.symm
    change p.space = r.base.space at this
    rw [hp] at this
    exact hne this.symm
  have hne_reg : ∀ (r : Expr.Region), r.base.space ≠ .global 0 → p ∉ regionCells r := by
    intro r hne ⟨o, _, haddr⟩
    have : p.space = (r.pointAddr o).space := congrArg Addr.space haddr.symm
    change p.space = r.base.space at this
    rw [hp] at this
    exact hne this.symm
  cases s with
  | copy src dst =>
    simp only [FlashAttnStep.writesLocalOnly] at hloc
    simp only [stepContract, bind, Option.bind, pure] at hc
    cases hrS : bufRegion cfg bz by_ bx k? src with
    | none => rw [hrS] at hc; cases hc
    | some rS =>
      rw [hrS] at hc
      cases hrD : bufRegion cfg bz by_ bx k? dst with
      | none => rw [hrD] at hc; cases hc
      | some rD =>
        rw [hrD] at hc
        cases Option.some.inj hc
        apply (copyContract_sound .triv (cfg.agent bz by_ bx) rS rD).frame hrun
        intro hw
        exact hne_sp rD (bufRegion_isLocal_ne_global cfg bz by_ bx k? dst hloc rD hrD)
          (copyContract_writes_subset .triv (cfg.agent bz by_ bx) rS rD σ hw)
  | fill dst val =>
    simp only [FlashAttnStep.writesLocalOnly] at hloc
    simp only [stepContract, bind, Option.bind, pure] at hc
    cases hrD : bufRegion cfg bz by_ bx k? dst with
    | none => rw [hrD] at hc; cases hc
    | some rD =>
      rw [hrD] at hc
      cases Option.some.inj hc
      apply (fillContract_sound (cfg.agent bz by_ bx) rD _).frame hrun
      exact hne_sp rD (bufRegion_isLocal_ne_global cfg bz by_ bx k? dst hloc rD hrD)
  | maskScores =>
    simp only [stepContract, bind, Option.bind, pure] at hc
    cases k? with
    | none => cases hc
    | some k =>
      cases Option.some.inj hc
      unfold maskScoresContract frag2DWriteContract at hrun
      obtain ⟨_, rfl⟩ := writeContract_run hrun
      exact overlay_cell_of_not_mem _ _ (hne_reg _ (by intro h; cases h))
  | gemm a b cBuf tA tB cl =>
    simp only [FlashAttnStep.writesLocalOnly] at hloc
    simp only [stepContract, bind, Option.bind, pure] at hc
    cases hrA : bufRegion cfg bz by_ bx k? a with
    | none => rw [hrA] at hc; cases hc
    | some rA =>
      rw [hrA] at hc
      cases hrB : bufRegion cfg bz by_ bx k? b with
      | none => rw [hrB] at hc; cases hc
      | some rB =>
        rw [hrB] at hc
        cases hrC : bufRegion cfg bz by_ bx k? cBuf with
        | none => rw [hrC] at hc; cases hc
        | some rC =>
          rw [hrC] at hc
          cases Option.some.inj hc
          apply (gemmContract_sound supportConservative (cfg.agent bz by_ bx) rA rB rC _ _ _ tA tB cl).frame hrun
          intro hw
          exact hne_sp rC (bufRegion_isLocal_ne_global cfg bz by_ bx k? cBuf hloc rC hrC)
            (gemmContract_writes_subset supportConservative (cfg.agent bz by_ bx) rA rB rC _ _ _ tA tB cl σ hw)
  | reduceMax src dst dim cl =>
    dsimp only [stepContract] at hc
    split at hc
    · cases Option.some.inj hc
      unfold reduceMaxWithBotContract at hrun
      obtain ⟨_, rfl⟩ := writeContract_run hrun
      exact overlay_cell_of_not_mem _ _ (hne_reg _ (by intro h; cases h))
    · cases hc
  | mergeMax dst prev =>
    dsimp only [stepContract] at hc
    split at hc
    · cases Option.some.inj hc
      unfold mergeMaxContract frag1DWriteContract at hrun
      obtain ⟨_, rfl⟩ := writeContract_run hrun
      exact overlay_cell_of_not_mem _ _ (hne_reg _ (by intro h; cases h))
    · cases hc
  | scoresScale prev cur dst =>
    dsimp only [stepContract] at hc
    split at hc
    · cases Option.some.inj hc
      unfold scoresScaleContract frag1DWriteContract at hrun
      obtain ⟨_, rfl⟩ := writeContract_run hrun
      exact overlay_cell_of_not_mem _ _ (hne_reg _ (by intro h; cases h))
    · cases hc
  | expScores scores cur =>
    dsimp only [stepContract] at hc
    split at hc
    · cases Option.some.inj hc
      unfold expScoresContract frag2DWriteContract at hrun
      obtain ⟨_, rfl⟩ := writeContract_run hrun
      exact overlay_cell_of_not_mem _ _ (hne_reg _ (by intro h; cases h))
    · cases hc
  | reduceSum src dst dim cl =>
    simp only [FlashAttnStep.writesLocalOnly] at hloc
    simp only [stepContract, bind, Option.bind, pure] at hc
    cases hrS : bufRegion cfg bz by_ bx k? src with
    | none => rw [hrS] at hc; cases hc
    | some rS =>
      rw [hrS] at hc
      cases hrD : bufRegion cfg bz by_ bx k? dst with
      | none => rw [hrD] at hc; cases hc
      | some rD =>
        rw [hrD] at hc
        cases Option.some.inj hc
        apply (reduceContract_sound .sum (cfg.agent bz by_ bx) rS rD dim cl).frame hrun
        exact hne_reg rD (bufRegion_isLocal_ne_global cfg bz by_ bx k? dst hloc rD hrD)
  | logsumUpdate ls sc ss =>
    dsimp only [stepContract] at hc
    split at hc
    · cases Option.some.inj hc
      unfold logsumUpdateContract frag1DWriteContract at hrun
      obtain ⟨_, rfl⟩ := writeContract_run hrun
      exact overlay_cell_of_not_mem _ _ (hne_reg _ (by intro h; cases h))
    · cases hc
  | rescaleO outAcc sc =>
    dsimp only [stepContract] at hc
    split at hc
    · cases Option.some.inj hc
      unfold rescaleOContract frag2DWriteContract at hrun
      obtain ⟨_, rfl⟩ := writeContract_run hrun
      exact overlay_cell_of_not_mem _ _ (hne_reg _ (by intro h; cases h))
    · cases hc
  | normalizeO outAcc ls =>
    dsimp only [stepContract] at hc
    split at hc
    · cases Option.some.inj hc
      unfold normalizeOContract frag2DWriteContract at hrun
      obtain ⟨_, rfl⟩ := writeContract_run hrun
      exact overlay_cell_of_not_mem _ _ (hne_reg _ (by intro h; cases h))
    · cases hc

private theorem runSteps_preserves_global_of_writesLocalOnly (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (k? : Option (Fin cfg.kvBlocks)) (ss : List FlashAttnStep)
    (hloc : ∀ s ∈ ss, s.writesLocalOnly = true)
    {σ σ' : DistState} (hrun : runSteps cfg isCausal bz by_ bx k? ss σ = some σ')
    {p : Addr} (hp : p.space = .global 0) :
    σ'.cell p = σ.cell p := by
  induction ss generalizing σ with
  | nil =>
    cases Option.some.inj hrun
    rfl
  | cons s ss ih =>
    simp only [runSteps] at hrun
    cases hc : stepContract cfg isCausal bz by_ bx k? s with
    | none => rw [hc] at hrun; cases hrun
    | some c =>
      rw [hc] at hrun
      dsimp only at hrun
      cases h1 : c.run σ with
      | none => rw [h1] at hrun; cases hrun
      | some σ1 =>
        rw [h1] at hrun
        simp only [Option.bind_some] at hrun
        have hstep := step_preserves_global_of_writesLocalOnly cfg isCausal bz by_ bx k? s
          (hloc s List.mem_cons_self) c hc h1 hp
        have hrest := ih (fun x hx => hloc x (List.mem_cons_of_mem _ hx)) hrun
        exact hrest.trans hstep

private theorem evalCompiledKVBlocks_preserves_global_of_writesLocalOnly
    (body : List FlashAttnStep) (hloc : ∀ s ∈ body, s.writesLocalOnly = true)
    (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (n : Nat) (hn : n ≤ cfg.kvBlocks)
    {σ σ' : DistState} (hrun : evalCompiledKVBlocks body cfg isCausal bz by_ bx n hn σ = some σ')
    {p : Addr} (hp : p.space = .global 0) :
    σ'.cell p = σ.cell p := by
  induction n generalizing σ' with
  | zero =>
    cases Option.some.inj hrun
    rfl
  | succ n ih =>
    simp only [evalCompiledKVBlocks] at hrun
    cases hprev : evalCompiledKVBlocks body cfg isCausal bz by_ bx n (Nat.le_of_succ_le hn) σ with
    | none => rw [hprev] at hrun; cases hrun
    | some σ1 =>
      rw [hprev] at hrun
      simp only [Option.bind_some] at hrun
      have h2 := runSteps_preserves_global_of_writesLocalOnly cfg isCausal bz by_ bx
        (some ⟨n, hn⟩) body hloc hrun hp
      have h1 := ih (Nat.le_of_succ_le hn) hprev
      exact h2.trans h1

private def expectedDropOutputCopy : CompiledFlashAttn :=
  { expectedCompiledFlashAttn with
    postLoop := [.normalizeO .accO .logsum, .copy .accO .oShared] }

private theorem compile_mut_dropOutputCopy :
    compileFlashAttn mutFlashAttn_dropOutputCopy = .ok expectedDropOutputCopy := rfl

private theorem evalCompiled_dropOutputCopy_preserves_global
    (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    {σ σ' : DistState}
    (hrun : evalCompiledFlashAttn expectedDropOutputCopy cfg isCausal bz by_ bx σ = some σ')
    {p : Addr} (hp : p.space = .global 0) :
    σ'.cell p = σ.cell p := by
  unfold evalCompiledFlashAttn at hrun
  cases h1 : runSteps cfg isCausal bz by_ bx none expectedDropOutputCopy.preLoop σ with
  | none => rw [h1] at hrun; cases hrun
  | some σ1 =>
    rw [h1] at hrun; simp only [Option.bind_some] at hrun
    cases h2 : evalCompiledKVBlocks expectedDropOutputCopy.loopBody cfg isCausal bz by_ bx _ _ σ1 with
    | none => rw [h2] at hrun; cases hrun
    | some σ2 =>
      rw [h2] at hrun; simp only [Option.bind_some] at hrun
      have hp1 : σ1.cell p = σ.cell p :=
        runSteps_preserves_global_of_writesLocalOnly cfg isCausal bz by_ bx none _
          (by intro s hs; simp [expectedDropOutputCopy, expectedCompiledFlashAttn] at hs; rcases hs with rfl | rfl | rfl | rfl <;> rfl)
          h1 hp
      have hp2 : σ2.cell p = σ1.cell p :=
        evalCompiledKVBlocks_preserves_global_of_writesLocalOnly _
          (by intro s hs; simp [expectedDropOutputCopy, expectedCompiledFlashAttn] at hs
              rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl)
          cfg isCausal bz by_ bx _ _ h2 hp
      have hp3 : σ'.cell p = σ2.cell p :=
        runSteps_preserves_global_of_writesLocalOnly cfg isCausal bz by_ bx none _
          (by intro s hs; simp [expectedDropOutputCopy] at hs; rcases hs with rfl | rfl <;> rfl)
          hrun hp
      exact hp3.trans (hp2.trans hp1)

/-- **AST-side negative control 3 (semantic divergence on dropping `T.copy(O_shared, Output[...])`):**
dropping the final output store in `flashattnProgram` leaves `Output[0, 0, 2, 0]` at its initial
value `0` while `runTileLangForward` writes `sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩) > 3`. -/
theorem ast_mutation_dropOutputCopy_diverges :
    compileFlashAttn mutFlashAttn_dropOutputCopy ≠ compileFlashAttn flashattnProgram ∧
    evalFlashAttnProgram mutFlashAttn_dropOutputCopy cfg4 true 0 0 1 σ4 ≠
      runTileLangForward cfg4 true 0 0 1 σ4 := by
  have hneCompile : compileFlashAttn mutFlashAttn_dropOutputCopy ≠ compileFlashAttn flashattnProgram := by
    rw [compile_mut_dropOutputCopy, compileFlashAttn_flashattnProgram]
    intro h; cases h
  refine ⟨hneCompile, ?_⟩
  intro heq
  obtain ⟨_, _, _, _, _, _, _, _, hrow2_gt3, _, _⟩ := witness_multi_tile_causal_forward
  obtain ⟨_, σC, _, hrunC, _, hC2, _, _⟩ := witness_noncausal_negative_control
  rw [hrunC] at heq
  unfold evalFlashAttnProgram at heq
  rw [compile_mut_dropOutputCopy] at heq
  have hpres := evalCompiled_dropOutputCopy_preserves_global cfg4 true 0 0 1 heq
    (p := cfg4.qGlobalAddr "Output" 0 0 2 0) rfl
  rw [hC2] at hpres
  have hinit : σ4.cell (cfg4.qGlobalAddr "Output" 0 0 2 0) = floatCell .fp16 (some 0) := by
    simp [σ4, cfg4, Config.qGlobalAddr, Config.qStrideB, Config.qStrideH, Config.qPhys]
    rfl
  rw [hinit] at hpres
  have hval : sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩) = 0 :=
    Option.some.inj (congrArg (readFloat .fp16) hpres)
  linarith

private def expectedDropNormalize : CompiledFlashAttn :=
  { expectedCompiledFlashAttn with
    postLoop := [.copy .accO .oShared, .copy .oShared .oGlobal] }

private theorem compile_mut_dropNormalize :
    compileFlashAttn mutFlashAttn_dropNormalize = .ok expectedDropNormalize := rfl

/-- Concrete pre-normalization fragment state for testing `normalizeO`: `acc_o[0, 0] = 6` and
`logsum[0] = 2`, so normalized output is `3` whereas unnormalized output is `6`. -/
def σPostLoopMid : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.region = ⟨"acc_o"⟩ then floatCell .fp32 (some 6)
      else if p.region = ⟨"logsum"⟩ then floatCell .fp32 (some 2)
      else floatCell .fp16 (some 0) }

private theorem copyAdmits_accO_to_oShared_cfg4 :
    copyAdmits (cfg4.agent 0 0 0) (cfg4.accO 0 0 0) (cfg4.oShared 0 0 0) = true := by
  decide +kernel

private theorem copyAdmits_oShared_to_oTile_cfg4 :
    copyAdmits (cfg4.agent 0 0 0) (cfg4.oShared 0 0 0) (cfg4.oTile 0 0 0) = true := by
  decide +kernel

private theorem normalizeO_pre_cfg4 :
    (normalizeOContract cfg4 0 0 0).pre σPostLoopMid := by
  refine ⟨rfl, rfl, ?_⟩
  decide +kernel

private theorem eval_postLoop_expected_on_mid :
    ∃ σOut, runSteps cfg4 true 0 0 0 none expectedCompiledFlashAttn.postLoop σPostLoopMid = some σOut ∧
      σOut.cell (cfg4.qGlobalAddr "Output" 0 0 0 0) = floatCell .fp16 (some 3) := by
  let ag := cfg4.agent 0 0 0
  let c1 := normalizeOContract cfg4 0 0 0
  let c2 := copyContract .triv ag (cfg4.accO 0 0 0) (cfg4.oShared 0 0 0)
  let c3 := copyContract .triv ag (cfg4.oShared 0 0 0) (cfg4.oTile 0 0 0)
  have h1 : c1.run σPostLoopMid = some (c1.effect σPostLoopMid) :=
    Contract.run_eq_some_of_pre c1 normalizeO_pre_cfg4
  set σ1 := c1.effect σPostLoopMid
  have h2 : c2.run σ1 = some (c2.effect σ1) :=
    Contract.run_eq_some_of_pre c2 copyAdmits_accO_to_oShared_cfg4
  set σ2 := c2.effect σ1
  have h3 : c3.run σ2 = some (c3.effect σ2) :=
    Contract.run_eq_some_of_pre c3 copyAdmits_oShared_to_oTile_cfg4
  set σ3 := c3.effect σ2
  refine ⟨σ3, ?_, ?_⟩
  · simp only [runSteps, expectedCompiledFlashAttn, stepContract, bufRegion, bind, Option.bind,
      pure]
    change (c1.run σPostLoopMid).bind (fun s1 => (c2.run s1).bind (fun s2 => (c3.run s2).bind some)) = some σ3
    simp only [h1, h2, h3, Option.bind_some]
  · have haddr : cfg4.qGlobalAddr "Output" 0 0 0 0 = (cfg4.oTile 0 0 0).addrAt [0, 0] := rfl
    rw [haddr]
    have hselO : (cfg4.oTile 0 0 0).select ([0, 0].map fun x => .point (Int.ofNat x)) =
        .ok { cfg4.oTile 0 0 0 with base := (cfg4.oTile 0 0 0).addrAt [0, 0], axes := [] } :=
      Expr.select_points.2 ⟨by decide, rfl⟩
    have hselOS : (cfg4.oShared 0 0 0).select ([0, 0].map fun x => .point (Int.ofNat x)) =
        .ok { cfg4.oShared 0 0 0 with base := (cfg4.oShared 0 0 0).addrAt [0, 0], axes := [] } :=
      Expr.select_points.2 ⟨by decide, rfl⟩
    have hselAO : (cfg4.accO 0 0 0).select ([0, 0].map fun x => .point (Int.ofNat x)) =
        .ok { cfg4.accO 0 0 0 with base := (cfg4.accO 0 0 0).addrAt [0, 0], axes := [] } :=
      Expr.select_points.2 ⟨by decide, rfl⟩
    have hrd3 := copyContract_read_store .triv ag (sf := .fp16) (df := .fp16) rfl rfl rfl h3 hselOS hselO
    have hrd2 := copyContract_read_store .triv ag (sf := .fp32) (df := .fp16) rfl rfl rfl h2 hselAO hselOS
    change σ3.cell ((cfg4.oTile 0 0 0).addrAt [0, 0]) = _ at hrd3
    change σ2.cell ((cfg4.oShared 0 0 0).addrAt [0, 0]) = _ at hrd2
    have h1' := h1
    dsimp only [c1, normalizeOContract, frag2DWriteContract] at h1'
    obtain ⟨⟨_, _, hnd⟩, hσ1⟩ := writeContract_run h1'
    have hmem : (cfg4.accO 0 0 0).pointAddr [0, 0] ∈ regionCells (cfg4.accO 0 0 0) :=
      ⟨[0, 0], Expr.mem_indices.2 (by decide), rfl⟩
    have hpi : pointIndex? (cfg4.accO 0 0 0) ((cfg4.accO 0 0 0).pointAddr [0, 0]) = some [0, 0] :=
      pointIndex?_pointAddr hnd (Expr.mem_indices.2 (by decide))
    have hacc1 : σ1.cell ((cfg4.accO 0 0 0).addrAt [0, 0]) = floatCell .fp32 (some (6 / 2)) := by
      have hpa : (cfg4.accO 0 0 0).addrAt [0, 0] = (cfg4.accO 0 0 0).pointAddr [0, 0] := rfl
      rw [hpa, hσ1, overlay_cell_of_mem _ _ hmem, hpi]
      have h6 : readFloat .fp32 (σPostLoopMid.cell ((cfg4.accO 0 0 0).pointAddr [0, 0])) = some 6 := rfl
      have h2 : readFloat .fp32 (σPostLoopMid.cell ((cfg4.logsum 0 0 0).pointAddr [0])) = some 2 := rfl
      dsimp only
      rw [h6, h2]
      rfl
    rw [hrd3, hrd2]
    change floatCell .fp16 (some (RoundingModel.triv.round .fp16 (WithBot.unbotD 0 (readFloat .fp16
      (floatCell .fp16 (some (RoundingModel.triv.round .fp16 (WithBot.unbotD 0 (readFloat .fp32
        (σ1.cell ((cfg4.accO 0 0 0).addrAt [0, 0]))))))))))) = floatCell .fp16 (some 3)
    rw [hacc1]
    change floatCell .fp16 (some (6 / 2)) = floatCell .fp16 (some 3)
    norm_num

private theorem eval_postLoop_dropNormalize_on_mid :
    ∃ σOut, runSteps cfg4 true 0 0 0 none expectedDropNormalize.postLoop σPostLoopMid = some σOut ∧
      σOut.cell (cfg4.qGlobalAddr "Output" 0 0 0 0) = floatCell .fp16 (some 6) := by
  let ag := cfg4.agent 0 0 0
  let c2 := copyContract .triv ag (cfg4.accO 0 0 0) (cfg4.oShared 0 0 0)
  let c3 := copyContract .triv ag (cfg4.oShared 0 0 0) (cfg4.oTile 0 0 0)
  have h2 : c2.run σPostLoopMid = some (c2.effect σPostLoopMid) :=
    Contract.run_eq_some_of_pre c2 copyAdmits_accO_to_oShared_cfg4
  set σ2 := c2.effect σPostLoopMid
  have h3 : c3.run σ2 = some (c3.effect σ2) :=
    Contract.run_eq_some_of_pre c3 copyAdmits_oShared_to_oTile_cfg4
  set σ3 := c3.effect σ2
  refine ⟨σ3, ?_, ?_⟩
  · simp only [runSteps, expectedDropNormalize, stepContract, bufRegion, bind, Option.bind,
      pure]
    change (c2.run σPostLoopMid).bind (fun s2 => (c3.run s2).bind some) = some σ3
    simp only [h2, h3, Option.bind_some]
  · have haddr : cfg4.qGlobalAddr "Output" 0 0 0 0 = (cfg4.oTile 0 0 0).addrAt [0, 0] := rfl
    rw [haddr]
    have hselO : (cfg4.oTile 0 0 0).select ([0, 0].map fun x => .point (Int.ofNat x)) =
        .ok { cfg4.oTile 0 0 0 with base := (cfg4.oTile 0 0 0).addrAt [0, 0], axes := [] } :=
      Expr.select_points.2 ⟨by decide, rfl⟩
    have hselOS : (cfg4.oShared 0 0 0).select ([0, 0].map fun x => .point (Int.ofNat x)) =
        .ok { cfg4.oShared 0 0 0 with base := (cfg4.oShared 0 0 0).addrAt [0, 0], axes := [] } :=
      Expr.select_points.2 ⟨by decide, rfl⟩
    have hselAO : (cfg4.accO 0 0 0).select ([0, 0].map fun x => .point (Int.ofNat x)) =
        .ok { cfg4.accO 0 0 0 with base := (cfg4.accO 0 0 0).addrAt [0, 0], axes := [] } :=
      Expr.select_points.2 ⟨by decide, rfl⟩
    have hrd3 := copyContract_read_store .triv ag (sf := .fp16) (df := .fp16) rfl rfl rfl h3 hselOS hselO
    have hrd2 := copyContract_read_store .triv ag (sf := .fp32) (df := .fp16) rfl rfl rfl h2 hselAO hselOS
    change σ3.cell ((cfg4.oTile 0 0 0).addrAt [0, 0]) = _ at hrd3
    change σ2.cell ((cfg4.oShared 0 0 0).addrAt [0, 0]) = _ at hrd2
    rw [hrd3, hrd2]
    change floatCell .fp16 (some (RoundingModel.triv.round .fp16 (WithBot.unbotD 0 (readFloat .fp16
      (floatCell .fp16 (some (RoundingModel.triv.round .fp16 (WithBot.unbotD 0 (readFloat .fp32
        (σPostLoopMid.cell ((cfg4.accO 0 0 0).addrAt [0, 0]))))))))))) = floatCell .fp16 (some 6)
    rfl

/-- **AST-side negative control 4 (semantic divergence on dropping `acc_o[i, j] /= logsum[i]`):**
dropping the normalization loop in `flashattnProgram` yields a strictly distinct compiled plan
whose post-loop writes unnormalized `6` instead of `3` (`6 / 2`) on `σPostLoopMid`. -/
theorem ast_mutation_dropNormalize_postLoop_diverges :
    compileFlashAttn mutFlashAttn_dropNormalize ≠ compileFlashAttn flashattnProgram ∧
    runSteps cfg4 true 0 0 0 none expectedDropNormalize.postLoop σPostLoopMid ≠
      runContracts (postLoopContracts cfg4 0 0 0) σPostLoopMid := by
  have hneCompile : compileFlashAttn mutFlashAttn_dropNormalize ≠ compileFlashAttn flashattnProgram := by
    rw [compile_mut_dropNormalize, compileFlashAttn_flashattnProgram]
    intro h; cases h
  refine ⟨hneCompile, ?_⟩
  rw [← runSteps_expected_postLoop cfg4 true 0 0 0 σPostLoopMid]
  obtain ⟨σExp, hExp, hExpVal⟩ := eval_postLoop_expected_on_mid
  obtain ⟨σMut, hMut, hMutVal⟩ := eval_postLoop_dropNormalize_on_mid
  rw [hMut, hExp]
  intro heq
  have hstate : σMut = σExp := Option.some.inj heq
  rw [hstate, hExpVal] at hMutVal
  have hnum : (3 : ℝ) = 6 := Option.some.inj (congrArg (readFloat .fp16) hMutVal)
  norm_num at hnum

/-! #### Contract-Side (`runTileLangForward`) One-Line Mutation Negative Controls -/

/-- **Contract-side negative control 1 (flipping `isCausal` in `runTileLangForward`):**
running `runTileLangForward` with `isCausal = false` strictly disagrees with
`evalFlashAttnProgram flashattnProgram` at `isCausal = true` on `cfg4, σ4`. -/
theorem contract_mutation_flipCausal_disagrees :
    runTileLangForward cfg4 false 0 0 1 σ4 ≠
      evalFlashAttnProgram flashattnProgram cfg4 true 0 0 1 σ4 := by
  rw [flashattnProgram_eval_eq_runTileLangForward]
  obtain ⟨_, σC, σNC, hrunC, hrunNC, _, _, hneCell⟩ := witness_noncausal_negative_control
  rw [hrunNC, hrunC]
  intro heq
  have hst : σNC = σC := Option.some.inj heq
  exact hneCell (by rw [hst])

/-- Mutated `runTileLangForward` where the QK GEMM sets `transpose_B = false`. -/
def mutRunTileLangForward_dropTransposeB (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (σ : DistState) :
    Option DistState :=
  evalCompiledFlashAttn expectedDropTransposeB cfg isCausal bz by_ bx σ

/-- **Contract-side negative control 2 (dropping `transpose_B = true` on QK GEMM in `Correct.lean`):**
mutating the QK GEMM contract to `transpose_B = false` fails admissibility (`none`) on `cfg4`,
strictly disagreeing with `evalFlashAttnProgram flashattnProgram`. -/
theorem contract_mutation_dropTransposeB_disagrees :
    mutRunTileLangForward_dropTransposeB cfg4 true 0 0 1 σ4 ≠
      evalFlashAttnProgram flashattnProgram cfg4 true 0 0 1 σ4 := by
  rw [flashattnProgram_eval_eq_runTileLangForward]
  have hmut : mutRunTileLangForward_dropTransposeB cfg4 true 0 0 1 σ4 =
      evalFlashAttnProgram mutFlashAttn_dropTransposeB cfg4 true 0 0 1 σ4 := by
    unfold mutRunTileLangForward_dropTransposeB evalFlashAttnProgram
    rw [compile_mut_dropTransposeB]
  rw [hmut]
  exact ast_mutation_dropTransposeB_diverges.2.2

/-- Mutated `runTileLangForward` where `postLoopContracts` drops `T.copy(O_shared, Output[...])`. -/
def mutRunTileLangForward_dropOutputCopy (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (σ : DistState) :
    Option DistState :=
  evalCompiledFlashAttn expectedDropOutputCopy cfg isCausal bz by_ bx σ

/-- **Contract-side negative control 3 (dropping final `Output` copy in `postLoopContracts`):**
omitting the global `Output` store from `runTileLangForward` strictly disagrees with
`evalFlashAttnProgram flashattnProgram` on `cfg4, σ4`. -/
theorem contract_mutation_dropOutputCopy_disagrees :
    mutRunTileLangForward_dropOutputCopy cfg4 true 0 0 1 σ4 ≠
      evalFlashAttnProgram flashattnProgram cfg4 true 0 0 1 σ4 := by
  rw [flashattnProgram_eval_eq_runTileLangForward]
  have hmut : mutRunTileLangForward_dropOutputCopy cfg4 true 0 0 1 σ4 =
      evalFlashAttnProgram mutFlashAttn_dropOutputCopy cfg4 true 0 0 1 σ4 := by
    unfold mutRunTileLangForward_dropOutputCopy evalFlashAttnProgram
    rw [compile_mut_dropOutputCopy]
  rw [hmut]
  exact ast_mutation_dropOutputCopy_diverges.2

/-- Mutated `postLoopContracts` dropping `normalizeOContract` (`acc_o /= logsum`). -/
def mutPostLoopContracts_dropNormalize (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : List Contract :=
  let ag := cfg.agent bz by_ bx
  [ copyContract .triv ag (cfg.accO bz by_ bx) (cfg.oShared bz by_ bx),
    copyContract .triv ag (cfg.oShared bz by_ bx) (cfg.oTile bz by_ bx) ]

/-- **Contract-side negative control 4 (dropping `normalizeOContract` in `postLoopContracts`):**
omitting normalization from `postLoopContracts` strictly disagrees with the compiled post-loop of
`flashattnProgram` on `σPostLoopMid` (`6` vs `3`). -/
theorem contract_mutation_dropNormalize_postLoop_disagrees :
    runContracts (mutPostLoopContracts_dropNormalize cfg4 0 0 0) σPostLoopMid ≠
      runSteps cfg4 true 0 0 0 none expectedCompiledFlashAttn.postLoop σPostLoopMid := by
  have heq : runContracts (mutPostLoopContracts_dropNormalize cfg4 0 0 0) σPostLoopMid =
      runSteps cfg4 true 0 0 0 none expectedDropNormalize.postLoop σPostLoopMid := rfl
  rw [heq, runSteps_expected_postLoop]
  exact ast_mutation_dropNormalize_postLoop_diverges.2

end

#axiomsClean compileFlashAttn_flashattnProgram
#axiomsClean flashattnProgram_eval_eq_runTileLangForward
#axiomsClean flashattnProgram_evalGrid_eq_runTileLangGrid
#axiomsClean flashattnProgram_causal_forward_cta_correct
#axiomsClean flashattnProgram_causal_forward_grid_correct
#axiomsClean ast_mutations_rejected_in_kernel
#axiomsClean eval_rejected_program_ne_runTileLangForward
#axiomsClean ast_rejected_mutations_diverge_from_runTileLangForward
#axiomsClean ast_mutation_dropTransposeB_diverges
#axiomsClean ast_mutation_dropOutputCopy_diverges
#axiomsClean ast_mutation_dropNormalize_postLoop_diverges
#axiomsClean contract_mutation_flipCausal_disagrees
#axiomsClean contract_mutation_dropTransposeB_disagrees
#axiomsClean contract_mutation_dropOutputCopy_disagrees
#axiomsClean contract_mutation_dropNormalize_postLoop_disagrees

#print_trust_assumptions compileFlashAttn_flashattnProgram
#print_trust_assumptions flashattnProgram_eval_eq_runTileLangForward
#print_trust_assumptions flashattnProgram_evalGrid_eq_runTileLangGrid
#print_trust_assumptions flashattnProgram_causal_forward_cta_correct
#print_trust_assumptions flashattnProgram_causal_forward_grid_correct
#print_trust_assumptions ast_mutations_rejected_in_kernel
#print_trust_assumptions eval_rejected_program_ne_runTileLangForward
#print_trust_assumptions ast_rejected_mutations_diverge_from_runTileLangForward
#print_trust_assumptions ast_mutation_dropTransposeB_diverges
#print_trust_assumptions ast_mutation_dropOutputCopy_diverges
#print_trust_assumptions ast_mutation_dropNormalize_postLoop_diverges
#print_trust_assumptions contract_mutation_flipCausal_disagrees
#print_trust_assumptions contract_mutation_dropTransposeB_disagrees
#print_trust_assumptions contract_mutation_dropOutputCopy_disagrees
#print_trust_assumptions contract_mutation_dropNormalize_postLoop_disagrees

end VeriTile.Bench.NanoGPT.Attention.TileLang.Forward
