-- Source: machine-checked AST-to-contract correspondence for K-N.12 (#209)
-- Links verbatim Lean `tilelang { ... }` quotations in `Kernels.lean` directly to the
-- signed A5 contract runners and exact-real theorems in `Correct.lean`, with two-sided
-- one-line mutation negative controls (AST-side and contract-side).
import VeriTile.Triton.DSL.BoolTerms
import bench.nanogpt.attention.tilelang.Backward.Kernels
import bench.nanogpt.attention.tilelang.Backward.Correct
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Machine-Checked AST-to-Contract Correspondence for TileLang Causal Attention Backward (#209)

This module closes the correspondence gap between the verbatim Lean `tilelang { ... }` quotations
in `Kernels.lean` (`flashattnBwdPreprocessProgram`, `flashattnBwdPostprocessProgram`,
`flashattnBwdProgram`, pinned from `example_mha_bwd_bhsd.py`, Git blob
`34e8fefc51bbcf64dc05d9d6e47f6e3ee3381102`) and the signed A5 contract runners in `Correct.lean`
(`runPrepGrid`, `runBwdCTA`, `runBwdGrid`, `runPostGrid`, `runBwdPipeline`):

1. **Lean AST-to-Contract Compilers:**
   - `compileFlashAttnBwdPrep : Program → Except String CompiledPrep`
   - `compileFlashAttnBwdPost : Program → Except String CompiledPost`
   - `compileFlashAttnBwd : Program → Except String CompiledBwd`
   Each compiler inspects the full quoted `Program` AST in source order: `mode`, `layouts`
   (`make_dq_layout`), factory parameters and constants (`sm_scale`, `scale = ... * 1.44269504`,
   `shape`, `dtype`, `accum_dtype`, `blk`), `prim_func` tensor parameters and dtypes, `T.Kernel`
   grid and coordinate binders, every `T.alloc_shared`/`T.alloc_fragment` allocation, erasable
   `T.annotate_layout`, `loop_st`/`loop_ed`, `T.Pipelined` / `range` loop bounds, and every
   statement in prologue, loop body, and epilogue.
2. **In-Kernel Compilation Proofs (`decide +kernel`):**
   `compileFlashAttnBwdPrep_ok`, `compileFlashAttnBwdPost_ok`, `compileFlashAttnBwd_ok`.
3. **Interpreters & Universal Semantic Equivalence:**
   `execCompiledPrepGrid`, `execCompiledPostGrid`, `execCompiledBwd`, `execCompiledBwdGrid`,
   `execCompiledPipeline` execute the compiled IRs through the signed A5 contracts, respecting
   AST-extracted flags (`transA`, `transB`, `causalCmp`, `hasDeltaSub`, `hasSmScale`,
   `causalLoopSkip`, `reduceAxis`). Universal equality theorems prove exact semantic equivalence
   with `Correct.lean` for ALL configs, tensors, schedules, and states, yielding end-to-end
   AST-sourced correctness theorems (`compiled_causal_backward_correct`,
   `compiled_pipeline_causal_backward_correct`).
4. **Two-Sided One-Line Mutation Negative Controls:**
   - **AST-side:** 8 one-line mutations of the quoted `Program`s (strict `<` causal comparison,
     dropped `transpose_A=True`, dropped `- delta[j]`, dropped `* sm_scale`, dropped
     `T.atomic_add`, dropped `if is_causal:` block, wrong `reduce_sum` axis, wrong postprocess
     destination) are all rejected (`.error`) in-kernel by `compileFlashAttnBwd*`.
   - **Contract-side:** mutating the compiled plan (`mutContractNoCausal` removing causal mask
     and skip; `mutContractDropDelta` flipping `hasDeltaSub := false`) is proved BOTH unequal to
     `compileFlashAttnBwd flashattnBwdProgram` AND semantically distinct from
     `execCompiledBwdGrid compiledFlashAttnBwd` on concrete causal instances. -/

namespace VeriTile.Bench.NanoGPT.Attention.TileLang.Backward
open Lean VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Dist
open VeriTile.Triton (MemCell TileIndex FloatDType RoundingModel)
open VeriTile.Bench.NanoGPT.Attention
open VeriTile.Examples (sliceBH)
open VeriTile.Examples.FA1Backward

private instance : DecidableEq Binary := fun a b => by
  cases a <;> cases b <;> first | exact isTrue rfl | exact isFalse (by intro h; cases h)

set_option maxRecDepth 16384
set_option maxHeartbeats 16000000

/-! ### 1. Compiled IRs Extracted from `Program` ASTs -/

/-- Compiled IR for Stage 1 (`flashattn_bwd_preprocess`). -/
structure CompiledPrep where
  blk : Nat
  reduceAxis : Nat
  deriving Repr, BEq, DecidableEq

/-- Compiled IR for Stage 3 (`flashattn_bwd_postprocess`). -/
structure CompiledPost where
  blk : Nat
  hasLayoutAnnotation : Bool
  srcName : String
  dstName : String
  deriving Repr, BEq, DecidableEq

/-- Ordered prologue operations extracted from `flashattn_bwd`. -/
inductive BwdPrologueOp where
  | copyK
  | copyV
  | clearDV
  | clearDK
  deriving Repr, BEq, DecidableEq

/-- Ordered loop-body operations extracted from `flashattn_bwd`, preserving AST-extracted
transpose flags, causal comparison operator, and `dsT_cast` formula flags. -/
inductive BwdLoopOp where
  | copyQ
  | clearQkT
  | gemmKQ (transA transB : Bool)
  | copyLse
  | exp2QkT
  | causalMask (cmpOp : Binary)
  | copyDO
  | clearDsT
  | gemmVDO (transA transB : Bool)
  | copyQkTCast
  | gemmQkTDO (transA transB : Bool)
  | copyDelta
  | computeDsTCast (hasDeltaSub hasSmScale : Bool)
  | gemmDsTQ (transA transB : Bool)
  | copyDsTShared
  | clearDQ
  | gemmDsTK (transA transB : Bool)
  | atomicAddDQ
  deriving Repr, BEq, DecidableEq

/-- Ordered epilogue operations extracted from `flashattn_bwd`. -/
inductive BwdEpilogueOp where
  | copyDVShared
  | copyDKShared
  | copyDVGlobal
  | copyDKGlobal
  deriving Repr, BEq, DecidableEq

/-- Compiled IR for Stage 2 (`flashattn_bwd`). -/
structure CompiledBwd where
  scaleDecimal : String
  hasLayoutAnnotation : Bool
  causalLoopSkip : Bool
  numStages : Nat
  prologue : List BwdPrologueOp
  loopBody : List BwdLoopOp
  epilogue : List BwdEpilogueOp
  deriving Repr, BEq, DecidableEq

/-! ### 2. Kernel-Reducible AST Structural Equality & Pattern-Matching Helpers -/

private def binEq (a b : Binary) : Bool := decide (a = b)

mutual
private def valEq : Value → Value → Bool
  | .ident a, .ident b => a == b
  | .integer a, .integer b => a == b
  | .decimal a, .decimal b => a == b
  | .string a, .string b => a == b
  | .boolean a, .boolean b => a == b
  | .tuple xs, .tuple ys => valsEq xs ys
  | .list xs, .list ys => valsEq xs ys
  | .index b1 cs1, .index b2 cs2 => b1 == b2 && idxsEq cs1 cs2
  | .neg x, .neg y => valEq x y
  | .not x, .not y => valEq x y
  | .binary o1 x1 y1, .binary o2 x2 y2 => binEq o1 o2 && valEq x1 x2 && valEq y1 y2
  | .conditional a1 c1 b1, .conditional a2 c2 b2 => valEq a1 a2 && valEq c1 c2 && valEq b1 b2
  | .call f1 a1, .call f2 a2 => f1 == f2 && argsEq a1 a2
  | .layout s1 cs1 m1, .layout s2 cs2 m2 => valEq s1 s2 && cs1 == cs2 && valEq m1 m2
  | .layoutMap b1 l1, .layoutMap b2 l2 => b1 == b2 && valEq l1 l2
  | _, _ => false

private def valsEq : List Value → List Value → Bool
  | [], [] => true
  | x :: xs, y :: ys => valEq x y && valsEq xs ys
  | _, _ => false

private def argEq : Argument → Argument → Bool
  | .pos v1, .pos v2 => valEq v1 v2
  | .keyword k1 v1, .keyword k2 v2 => k1 == k2 && valEq v1 v2
  | _, _ => false

private def argsEq : List Argument → List Argument → Bool
  | [], [] => true
  | x :: xs, y :: ys => argEq x y && argsEq xs ys
  | _, _ => false

private def idxEq : Index → Index → Bool
  | .atIndex v1, .atIndex v2 => valEq v1 v2
  | .slice s1 e1, .slice s2 e2 =>
    (match s1, s2 with | none, none => true | some a, some b => valEq a b | _, _ => false) &&
    (match e1, e2 with | none, none => true | some a, some b => valEq a b | _, _ => false)
  | _, _ => false

private def idxsEq : List Index → List Index → Bool
  | [], [] => true
  | x :: xs, y :: ys => idxEq x y && idxsEq xs ys
  | _, _ => false
end

private def placeEq : Place → Place → Bool
  | .variable a, .variable b => a == b
  | .index b1 cs1, .index b2 cs2 => b1 == b2 && idxsEq cs1 cs2
  | .unpack a, .unpack b => a == b
  | _, _ => false

private def paramEq : Parameter → Parameter → Bool
  | .required a, .required b => a == b
  | .optional a v1, .optional b v2 => a == b && valEq v1 v2
  | .tensor a s1 d1, .tensor b s2 d2 => a == b && valEq s1 s2 && valEq d1 d2
  | _, _ => false

private def paramsEq : List Parameter → List Parameter → Bool
  | [], [] => true
  | x :: xs, y :: ys => paramEq x y && paramsEq xs ys
  | _, _ => false

mutual
private def stmtEq : Statement → Statement → Bool
  | .assign d1 v1, .assign d2 v2 => placeEq d1 d2 && valEq v1 v2
  | .annotate n1 s1 d1, .annotate n2 s2 d2 => n1 == n2 && valEq s1 s2 && valEq d1 d2
  | .update d1 o1 v1, .update d2 o2 v2 => placeEq d1 d2 && binEq o1 o2 && valEq v1 v2
  | .invoke f1 a1, .invoke f2 a2 => f1 == f2 && argsEq a1 a2
  | .ret v1, .ret v2 => valEq v1 v2
  | .branch c1 y1 n1, .branch c2 y2 n2 => valEq c1 c2 && stmtsEq y1 y2 && stmtsEq n1 n2
  | .loop b1 i1 a1 s1, .loop b2 i2 a2 s2 => b1 == b2 && i1 == i2 && argsEq a1 a2 && stmtsEq s1 s2
  | .kernel g1 b1 s1, .kernel g2 b2 s2 => argsEq g1 g2 && b1 == b2 && stmtsEq s1 s2
  | .role r1 s1, .role r2 s2 => valEq r1 r2 && stmtsEq s1 s2
  | .assertStatic c1 m1, .assertStatic c2 m2 => valEq c1 c2 && m1 == m2
  | .whileLoop c1 s1, .whileLoop c2 s2 => valEq c1 c2 && stmtsEq s1 s2
  | .breakLoop, .breakLoop => true
  | .continueLoop, .continueLoop => true
  | _, _ => false

private def stmtsEq : List Statement → List Statement → Bool
  | [], [] => true
  | x :: xs, y :: ys => stmtEq x y && stmtsEq xs ys
  | _, _ => false
end

private def expectBool (label : String) (ok : Bool) : Except String Unit :=
  if ok then .ok () else .error label

private def expectEq {α : Type} [BEq α] (label : String) (actual expected : α) : Except String Unit :=
  if actual == expected then .ok () else .error label

private def isMakeDqLayoutHelper (h : LayoutHelper) : Bool :=
  h.name == `make_dq_layout &&
  h.param == `dQ &&
  valEq h.shape (.ident `dQ.shape) &&
  h.coordinates == [`b, `h, `l, `d]

private def isAnnotateDqLayout : Statement → Bool
  | .invoke `T.annotate_layout [.pos (.layoutMap `dQ (.call `make_dq_layout [.pos (.ident `dQ)]))] => true
  | _ => false

private def kwBool (args : List Argument) (key : Name) (default : Bool) : Except String Bool :=
  let found : Option Value := args.findSome? fun
    | .keyword k v => if k == key then some v else none
    | .pos _ => none
  match found with
  | none => .ok default
  | some (.boolean b) => .ok b
  | some _ => .error "expected boolean keyword"

private def kwNat (args : List Argument) (key : Name) : Except String Nat :=
  let found : Option Value := args.findSome? fun
    | .keyword k v => if k == key then some v else none
    | .pos _ => none
  match found with
  | some (.integer n) => .ok n
  | _ => .error "expected integer keyword"

private def isFullSlice : Index → Bool
  | .slice none none => true
  | _ => false

private def isTileSlice (idxVar blkVar : Name) : Index → Bool
  | .slice (some (.binary .mul (.ident i1) (.ident b1)))
      (some (.binary .mul (.binary .add (.ident i2) (.integer 1)) (.ident b2))) =>
    i1 == idxVar && i2 == idxVar && b1 == blkVar && b2 == blkVar
  | _ => false

private def is4DTile (buf idxVar blkVar : Name) (b0 b1 : Name) : Value → Bool
  | .index nm [.atIndex (.ident i0), .atIndex (.ident i1), sl, sFull] =>
    nm == buf && i0 == b0 && i1 == b1 && isTileSlice idxVar blkVar sl && isFullSlice sFull
  | _ => false

private def is3DTile (buf idxVar blkVar : Name) (b0 b1 : Name) : Value → Bool
  | .index nm [.atIndex (.ident i0), .atIndex (.ident i1), sl] =>
    nm == buf && i0 == b0 && i1 == b1 && isTileSlice idxVar blkVar sl
  | _ => false

private def is4DSubTile (buf rVar cVar blkVar : Name) (b0 b1 : Name) : Value → Bool
  | .index nm [.atIndex (.ident i0), .atIndex (.ident i1), slR, slC] =>
    nm == buf && i0 == b0 && i1 == b1 && isTileSlice rVar blkVar slR && isTileSlice cVar blkVar slC
  | _ => false

private def checkAlloc (st : Statement) (varName callee : Name) (shape : List Name) (dt : Name) :
    Except String Unit :=
  match st with
  | .assign (.variable nm) (.call cal [.pos (.list shp), .pos (.ident dtypeNm)]) =>
    if nm == varName && cal == callee && valsEq shp (shape.map .ident) && dtypeNm == dt then
      .ok ()
    else
      .error "allocation mismatch"
  | _ => .error "expected allocation"

/-! ### 3. Stage 1 Compiler (`compileFlashAttnBwdPrep`) -/

/-- Compile a quoted `Program` AST into `CompiledPrep`, rejecting any structural,
parameter, allocation, loop, reduction-axis, or copy deviation from `flashattn_bwd_preprocess`. -/
def compileFlashAttnBwdPrep (p : Program) : Except String CompiledPrep := do
  expectEq "prep.mode" p.mode .tileLang
  expectBool "prep.layouts" p.layouts.isEmpty
  let .factory fn macros prim retName := p.definition
    | throw "prep: expected factory definition"
  expectBool "prep.macros" macros.isEmpty
  expectEq "prep.name" fn.name `flashattn_bwd_preprocess
  expectEq "prep.retName" retName prim.name
  expectEq "prep.primName" prim.name `flash_bwd_prep
  expectBool "prep.params" (paramsEq fn.params
    [.required `batch, .required `heads, .required `seq_len, .required `dim])
  -- Check factory body constants and extract `blk`
  let blk ← match fn.body with
    | [.assign (.variable `dtype) (.ident `T.float16),
       .assign (.variable `accum_dtype) (.ident `T.float32),
       .assign (.variable `shape) (.list [.ident `batch, .ident `heads, .ident `seq_len, .ident `dim]),
       .assign (.variable `blk) (.integer blkVal)] =>
      if blkVal == 32 then .ok blkVal else .error "prep: expected blk = 32"
    | _ => .error "prep: unexpected factory body"
  -- Check prim_func tensor parameters
  expectBool "prep.primParams" (paramsEq prim.params
    [.tensor `O (.ident `shape) (.ident `dtype),
     .tensor `dO (.ident `shape) (.ident `dtype),
     .tensor `Delta (.list [.ident `batch, .ident `heads, .ident `seq_len]) (.ident `accum_dtype)])
  -- Extract T.Kernel body
  let [.kernel grid binders kbody] := prim.body
    | throw "prep: expected single T.Kernel"
  expectEq "prep.binders" binders [`bx, `by, `bz]
  expectBool "prep.grid" (argsEq grid
    [.pos (.ident `heads),
     .pos (.call `T.ceildiv [.pos (.ident `seq_len), .pos (.ident `blk)]),
     .pos (.ident `batch)])
  let [s0, s1, s2, s3, sClear, sLoop, sRed, sCopy] := kbody
    | throw "prep: unexpected kernel body length"
  checkAlloc s0 `o `T.alloc_fragment [`blk, `blk] `dtype
  checkAlloc s1 `do `T.alloc_fragment [`blk, `blk] `dtype
  checkAlloc s2 `acc `T.alloc_fragment [`blk, `blk] `accum_dtype
  checkAlloc s3 `delta `T.alloc_fragment [`blk] `accum_dtype
  expectBool "prep.clear" (stmtEq sClear (.invoke `T.clear [.pos (.ident `acc)]))
  -- Check k-loop
  let .loop [`k] `range [.pos (.call `T.ceildiv [.pos (.ident `dim), .pos (.ident `blk)])]
      [lCopyO, lCopyDO, lPar] := sLoop
    | throw "prep: unexpected k-loop"
  match lCopyO with
  | .invoke `T.copy [.pos srcO, .pos (.ident `o)] =>
    if !is4DSubTile `O `by `k `blk `bz `bx srcO then throw "prep: bad O tile copy"
  | _ => throw "prep: expected T.copy(O[...], o)"
  match lCopyDO with
  | .invoke `T.copy [.pos srcDO, .pos (.ident `do)] =>
    if !is4DSubTile `dO `by `k `blk `bz `bx srcDO then throw "prep: bad dO tile copy"
  | _ => throw "prep: expected T.copy(dO[...], do)"
  expectBool "prep.mulAdd" (stmtEq lPar
    (.loop [`i, `j] `T.Parallel [.pos (.ident `blk), .pos (.ident `blk)]
      [.update (.index `acc [.atIndex (.ident `i), .atIndex (.ident `j)]) .add
        (.binary .mul
          (.index `o [.atIndex (.ident `i), .atIndex (.ident `j)])
          (.index `do [.atIndex (.ident `i), .atIndex (.ident `j)]))]))
  -- Check T.reduce_sum(acc, delta, 1)
  let reduceAxis ← match sRed with
    | .invoke `T.reduce_sum [.pos (.ident `acc), .pos (.ident `delta), .pos (.integer ax)] =>
      if ax == 1 then .ok ax else .error "prep: expected reduce_sum axis = 1"
    | _ => .error "prep: expected T.reduce_sum(acc, delta, 1)"
  -- Check T.copy(delta, Delta[...])
  match sCopy with
  | .invoke `T.copy [.pos (.ident `delta), .pos dstDelta] =>
    if !is3DTile `Delta `by `blk `bz `bx dstDelta then throw "prep: bad Delta copy"
  | _ => throw "prep: expected T.copy(delta, Delta[...])"
  .ok { blk, reduceAxis }

/-! ### 4. Stage 3 Compiler (`compileFlashAttnBwdPost`) -/

/-- Compile a quoted `Program` AST into `CompiledPost`, rejecting any structural,
layout-helper, block-size, or copy-endpoint deviation from `flashattn_bwd_postprocess`. -/
def compileFlashAttnBwdPost (p : Program) : Except String CompiledPost := do
  expectEq "post.mode" p.mode .tileLang
  let [lh] := p.layouts | throw "post: expected single make_dq_layout helper"
  if !isMakeDqLayoutHelper lh then throw "post: unexpected layout helper"
  let .factory fn macros prim retName := p.definition
    | throw "post: expected factory definition"
  expectBool "post.macros" macros.isEmpty
  expectEq "post.name" fn.name `flashattn_bwd_postprocess
  expectEq "post.retName" retName prim.name
  expectEq "post.primName" prim.name `flash_bwd_post
  expectBool "post.params" (paramsEq fn.params
    [.required `batch, .required `heads, .required `seq_len, .required `dim])
  let blk ← match fn.body with
    | [.assign (.variable `dtype) (.ident `T.float16),
       .assign (.variable `accum_dtype) (.ident `T.float32),
       .assign (.variable `shape) (.list [.ident `batch, .ident `heads, .ident `seq_len, .ident `dim]),
       .assign (.variable `blk) (.integer blkVal)] =>
      if blkVal == 64 then .ok blkVal else .error "post: expected blk = 64"
    | _ => .error "post: unexpected factory body"
  expectBool "post.primParams" (paramsEq prim.params
    [.tensor `dQ (.ident `shape) (.ident `accum_dtype),
     .tensor `dQ_out (.ident `shape) (.ident `dtype)])
  let [.kernel grid binders kbody] := prim.body
    | throw "post: expected single T.Kernel"
  expectEq "post.binders" binders [`bx, `by, `bz]
  expectBool "post.grid" (argsEq grid
    [.pos (.call `T.ceildiv [.pos (.ident `seq_len), .pos (.ident `blk)]),
     .pos (.ident `heads),
     .pos (.ident `batch),
     .keyword `threads (.integer 128)])
  let [sAnnot, sCopy] := kbody | throw "post: unexpected kernel body length"
  if !isAnnotateDqLayout sAnnot then throw "post: expected T.annotate_layout({dQ: make_dq_layout(dQ)})"
  let (srcName, dstName) ← match sCopy with
    | .invoke `T.copy [.pos srcV, .pos dstV] =>
      if is4DTile `dQ `bx `blk `bz `by srcV && is4DTile `dQ_out `bx `blk `bz `by dstV then
        .ok ("dQ", "dQ_out")
      else
        .error "post: expected T.copy(dQ[bz, by, bx*blk:(bx+1)*blk, :], dQ_out[bz, by, bx*blk:(bx+1)*blk, :])"
    | _ => .error "post: expected T.copy"
  .ok { blk, hasLayoutAnnotation := true, srcName, dstName }

/-! ### 5. Stage 2 Compiler (`compileFlashAttnBwd`) -/

private def compileBwdPrologueOp : Statement → Except String BwdPrologueOp
  | .invoke `T.copy [.pos srcV, .pos (.ident `K_shared)] =>
    if is4DTile `K `by `block_M `bz `bx srcV then .ok .copyK else .error "bwd: bad K copy"
  | .invoke `T.copy [.pos srcV, .pos (.ident `V_shared)] =>
    if is4DTile `V `by `block_M `bz `bx srcV then .ok .copyV else .error "bwd: bad V copy"
  | .invoke `T.clear [.pos (.ident `dv)] => .ok .clearDV
  | .invoke `T.clear [.pos (.ident `dk)] => .ok .clearDK
  | _ => .error "bwd: unexpected prologue statement"

private def compileBwdEpilogueOp : Statement → Except String BwdEpilogueOp
  | .invoke `T.copy [.pos (.ident `dv), .pos (.ident `dv_shared)] => .ok .copyDVShared
  | .invoke `T.copy [.pos (.ident `dk), .pos (.ident `dk_shared)] => .ok .copyDKShared
  | .invoke `T.copy [.pos (.ident `dv_shared), .pos dstV] =>
    if is4DTile `dV `by `block_M `bz `bx dstV then .ok .copyDVGlobal else .error "bwd: bad dV copy"
  | .invoke `T.copy [.pos (.ident `dk_shared), .pos dstV] =>
    if is4DTile `dK `by `block_M `bz `bx dstV then .ok .copyDKGlobal else .error "bwd: bad dK copy"
  | _ => .error "bwd: unexpected epilogue statement"

private def isExpectedDsTCastExpr (e : Value) : Except String (Bool × Bool) :=
  -- Exact upstream form: `qkT[i, j] * (dsT[i, j] - delta[j]) * sm_scale`
  let qkIJ := Value.index `qkT [.atIndex (.ident `i), .atIndex (.ident `j)]
  let dsIJ := Value.index `dsT [.atIndex (.ident `i), .atIndex (.ident `j)]
  let delJ := Value.index `delta [.atIndex (.ident `j)]
  let diff := Value.binary .sub dsIJ delJ
  if valEq e (.binary .mul (.binary .mul qkIJ diff) (.ident `sm_scale)) then
    .ok (true, true)
  else
    .error "bwd: dsT_cast expression must be qkT[i, j] * (dsT[i, j] - delta[j]) * sm_scale"

private def compileBwdLoopOp : Statement → Except String BwdLoopOp
  | .invoke `T.copy [.pos srcV, .pos (.ident `q)] =>
    if is4DTile `Q `k `block_N `bz `bx srcV then .ok .copyQ else .error "bwd: bad Q copy"
  | .invoke `T.clear [.pos (.ident `qkT)] => .ok .clearQkT
  | .invoke `T.gemm (.pos (.ident `K_shared) :: .pos (.ident `q) :: .pos (.ident `qkT) :: rest) => do
    let tA ← kwBool rest `transpose_A false
    let tB ← kwBool rest `transpose_B false
    if !tA && tB then .ok (.gemmKQ tA tB) else .error "bwd: K@q^T gemm requires transpose_A=false, transpose_B=true"
  | .invoke `T.copy [.pos srcV, .pos (.ident `lse_shared)] =>
    if is3DTile `lse `k `block_N `bz `bx srcV then .ok .copyLse else .error "bwd: bad lse copy"
  | .loop [`i, `j] `T.Parallel [.pos (.ident `block_M), .pos (.ident `block_N)]
      [.assign (.index `qkT [.atIndex (.ident `i), .atIndex (.ident `j)])
        (.call `T.exp2 [.pos (.binary .sub
          (.binary .mul (.index `qkT [.atIndex (.ident `i), .atIndex (.ident `j)]) (.ident `scale))
          (.index `lse_shared [.atIndex (.ident `j)]))])] =>
    .ok .exp2QkT
  | .branch (.ident `is_causal)
      [.loop [`i, `j] `T.Parallel [.pos (.ident `block_M), .pos (.ident `block_N)]
        [.assign (.index `qkT [.atIndex (.ident `i), .atIndex (.ident `j)])
          (.call `T.if_then_else
            [.pos (.binary cmpOp
              (.binary .add (.binary .mul (.ident `by) (.ident `block_M)) (.ident `i))
              (.binary .add (.binary .mul (.ident `k) (.ident `block_N)) (.ident `j))),
             .pos (.index `qkT [.atIndex (.ident `i), .atIndex (.ident `j)]),
             .pos (.integer 0)])]]
      [] =>
    if binEq cmpOp .le then .ok (.causalMask cmpOp)
    else .error "bwd: causal mask requires <= comparison (by * block_M + i <= k * block_N + j)"
  | .invoke `T.copy [.pos srcV, .pos (.ident `do)] =>
    if is4DTile `dO `k `block_N `bz `bx srcV then .ok .copyDO else .error "bwd: bad dO copy"
  | .invoke `T.clear [.pos (.ident `dsT)] => .ok .clearDsT
  | .invoke `T.gemm (.pos (.ident `V_shared) :: .pos (.ident `do) :: .pos (.ident `dsT) :: rest) => do
    let tA ← kwBool rest `transpose_A false
    let tB ← kwBool rest `transpose_B false
    if !tA && tB then .ok (.gemmVDO tA tB) else .error "bwd: V@dO^T gemm requires transpose_A=false, transpose_B=true"
  | .invoke `T.copy [.pos (.ident `qkT), .pos (.ident `qkT_cast)] => .ok .copyQkTCast
  | .invoke `T.gemm (.pos (.ident `qkT_cast) :: .pos (.ident `do) :: .pos (.ident `dv) :: rest) => do
    let tA ← kwBool rest `transpose_A false
    let tB ← kwBool rest `transpose_B false
    if !tA && !tB then .ok (.gemmQkTDO tA tB) else .error "bwd: qkT_cast@do gemm requires no transpose"
  | .invoke `T.copy [.pos srcV, .pos (.ident `delta)] =>
    if is3DTile `Delta `k `block_N `bz `bx srcV then .ok .copyDelta else .error "bwd: bad Delta copy"
  | .loop [`i, `j] `T.Parallel [.pos (.ident `block_M), .pos (.ident `block_N)]
      [.assign (.index `dsT_cast [.atIndex (.ident `i), .atIndex (.ident `j)]) rhs] => do
    let (hasDelta, hasScale) ← isExpectedDsTCastExpr rhs
    .ok (.computeDsTCast hasDelta hasScale)
  | .invoke `T.gemm (.pos (.ident `dsT_cast) :: .pos (.ident `q) :: .pos (.ident `dk) :: rest) => do
    let tA ← kwBool rest `transpose_A false
    let tB ← kwBool rest `transpose_B false
    if !tA && !tB then .ok (.gemmDsTQ tA tB) else .error "bwd: dsT_cast@q gemm requires no transpose"
  | .invoke `T.copy [.pos (.ident `dsT_cast), .pos (.ident `dsT_shared)] => .ok .copyDsTShared
  | .invoke `T.clear [.pos (.ident `dq)] => .ok .clearDQ
  | .invoke `T.gemm (.pos (.ident `dsT_shared) :: .pos (.ident `K_shared) :: .pos (.ident `dq) :: rest) => do
    let tA ← kwBool rest `transpose_A false
    let tB ← kwBool rest `transpose_B false
    if tA && !tB then .ok (.gemmDsTK tA tB) else .error "bwd: dsT_shared^T@K_shared gemm requires transpose_A=true, transpose_B=false"
  | .loop [`i, `j] `T.Parallel [.pos (.ident `block_N), .pos (.ident `dim)]
      [.invoke `T.atomic_add
        [.pos (.index `dQ [.atIndex (.ident `bz), .atIndex (.ident `bx),
          .atIndex (.binary .add (.binary .mul (.ident `k) (.ident `block_N)) (.ident `i)),
          .atIndex (.ident `j)]),
         .pos (.index `dq [.atIndex (.ident `i), .atIndex (.ident `j)])]] =>
    .ok .atomicAddDQ
  | _ => .error "bwd: unexpected loop-body statement"

private def expectedPrologueOrder : List BwdPrologueOp :=
  [.copyK, .copyV, .clearDV, .clearDK]

private def expectedLoopOrder : List BwdLoopOp :=
  [.copyQ, .clearQkT, .gemmKQ false true, .copyLse, .exp2QkT, .causalMask .le,
   .copyDO, .clearDsT, .gemmVDO false true, .copyQkTCast, .gemmQkTDO false false,
   .copyDelta, .computeDsTCast true true, .gemmDsTQ false false, .copyDsTShared,
   .clearDQ, .gemmDsTK true false, .atomicAddDQ]

private def expectedEpilogueOrder : List BwdEpilogueOp :=
  [.copyDVShared, .copyDKShared, .copyDVGlobal, .copyDKGlobal]

/-- Compile a quoted `Program` AST into `CompiledBwd`, checking every factory parameter,
constant, tensor parameter, grid binder, allocation, layout annotation, causal loop bound,
pipelined loop body statement in exact source order, and epilogue copy. -/
def compileFlashAttnBwd (p : Program) : Except String CompiledBwd := do
  expectEq "bwd.mode" p.mode .tileLang
  let [lh] := p.layouts | throw "bwd: expected single make_dq_layout helper"
  if !isMakeDqLayoutHelper lh then throw "bwd: unexpected layout helper"
  let .factory fn macros prim retName := p.definition
    | throw "bwd: expected factory definition"
  expectBool "bwd.macros" macros.isEmpty
  expectEq "bwd.name" fn.name `flashattn_bwd
  expectEq "bwd.retName" retName prim.name
  expectEq "bwd.primName" prim.name `flash_bwd
  expectBool "bwd.params" (paramsEq fn.params
    [.required `batch, .required `heads, .required `seq_len, .required `dim,
     .required `is_causal, .required `block_M, .required `block_N])
  -- Check factory body constants and extract `scaleDecimal`
  let scaleDecimal ← match fn.body with
    | [.assign (.variable `sm_scale)
          (.binary .pow (.binary .div (.decimal "1.0") (.ident `dim)) (.decimal "0.5")),
       .assign (.variable `scale)
          (.binary .mul (.binary .pow (.binary .div (.decimal "1.0") (.ident `dim)) (.decimal "0.5"))
            (.decimal decStr)),
       .assign (.variable `shape) (.list [.ident `batch, .ident `heads, .ident `seq_len, .ident `dim]),
       .assign (.variable `dtype) (.ident `T.float16),
       .assign (.variable `accum_dtype) (.ident `T.float32)] =>
      if decStr == "1.44269504" then .ok decStr else .error "bwd: unexpected scale log2(e) literal"
    | _ => .error "bwd: unexpected factory body"
  -- Check all 9 prim_func tensor parameters
  expectBool "bwd.primParams" (paramsEq prim.params
    [.tensor `Q (.ident `shape) (.ident `dtype),
     .tensor `K (.ident `shape) (.ident `dtype),
     .tensor `V (.ident `shape) (.ident `dtype),
     .tensor `dO (.ident `shape) (.ident `dtype),
     .tensor `lse (.list [.ident `batch, .ident `heads, .ident `seq_len]) (.ident `accum_dtype),
     .tensor `Delta (.list [.ident `batch, .ident `heads, .ident `seq_len]) (.ident `accum_dtype),
     .tensor `dQ (.ident `shape) (.ident `accum_dtype),
     .tensor `dK (.ident `shape) (.ident `dtype),
     .tensor `dV (.ident `shape) (.ident `dtype)])
  let [.kernel grid binders kbody] := prim.body
    | throw "bwd: expected single T.Kernel"
  expectEq "bwd.binders" binders [`bx, `by, `bz]
  expectBool "bwd.grid" (argsEq grid
    [.pos (.ident `heads),
     .pos (.call `T.ceildiv [.pos (.ident `seq_len), .pos (.ident `block_M)]),
     .pos (.ident `batch),
     .keyword `threads (.integer 128)])
  -- Split kernel body: 16 allocs + annotate_layout + 4 prologue + loop_st + loop_ed + loop + 4 epilogue = 28
  if kbody.length != 28 then throw "bwd: expected 28 kernel statements"
  let allocStmts := kbody.take 16
  let rest1 := kbody.drop 16
  let [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15] := allocStmts
    | throw "bwd: internal alloc slice error"
  checkAlloc a0 `K_shared `T.alloc_shared [`block_M, `dim] `dtype
  checkAlloc a1 `dsT_shared `T.alloc_shared [`block_M, `block_N] `dtype
  checkAlloc a2 `q `T.alloc_shared [`block_N, `dim] `dtype
  checkAlloc a3 `V_shared `T.alloc_shared [`block_M, `dim] `dtype
  checkAlloc a4 `qkT `T.alloc_fragment [`block_M, `block_N] `accum_dtype
  checkAlloc a5 `dsT `T.alloc_fragment [`block_M, `block_N] `accum_dtype
  checkAlloc a6 `qkT_cast `T.alloc_fragment [`block_M, `block_N] `dtype
  checkAlloc a7 `dsT_cast `T.alloc_fragment [`block_M, `block_N] `dtype
  checkAlloc a8 `lse_shared `T.alloc_shared [`block_N] `accum_dtype
  checkAlloc a9 `delta `T.alloc_shared [`block_N] `accum_dtype
  checkAlloc a10 `do `T.alloc_shared [`block_N, `dim] `dtype
  checkAlloc a11 `dv `T.alloc_fragment [`block_M, `dim] `accum_dtype
  checkAlloc a12 `dk `T.alloc_fragment [`block_M, `dim] `accum_dtype
  checkAlloc a13 `dq `T.alloc_fragment [`block_N, `dim] `accum_dtype
  checkAlloc a14 `dv_shared `T.alloc_shared [`block_M, `dim] `dtype
  checkAlloc a15 `dk_shared `T.alloc_shared [`block_M, `dim] `dtype
  let [sAnnot, p0, p1, p2, p3, sLoopSt, sLoopEd, sLoop, e0, e1, e2, e3] := rest1
    | throw "bwd: internal body slice error"
  if !isAnnotateDqLayout sAnnot then throw "bwd: expected T.annotate_layout({dQ: make_dq_layout(dQ)})"
  let prologue ← [p0, p1, p2, p3].mapM compileBwdPrologueOp
  expectEq "bwd.prologueOrder" prologue expectedPrologueOrder
  -- Check loop_st and loop_ed
  let expectedLoopSt := Statement.assign (.variable `loop_st)
    (.conditional
      (.call `T.floordiv [.pos (.binary .mul (.ident `by) (.ident `block_M)), .pos (.ident `block_N)])
      (.ident `is_causal)
      (.integer 0))
  expectBool "bwd.loop_st" (stmtEq sLoopSt expectedLoopSt)
  let expectedLoopEd := Statement.assign (.variable `loop_ed)
    (.call `T.ceildiv [.pos (.ident `seq_len), .pos (.ident `block_N)])
  expectBool "bwd.loop_ed" (stmtEq sLoopEd expectedLoopEd)
  -- Check T.Pipelined loop header and body
  let .loop [`k] `T.Pipelined (.pos (.ident `loop_st) :: .pos (.ident `loop_ed) :: loopKw) loopStmts := sLoop
    | throw "bwd: expected for k in T.Pipelined(loop_st, loop_ed, ...)"
  let numStages ← kwNat loopKw `num_stages
  if numStages != 2 then throw "bwd: expected num_stages=2"
  let loopBody ← loopStmts.mapM compileBwdLoopOp
  expectEq "bwd.loopOrder" loopBody expectedLoopOrder
  let epilogue ← [e0, e1, e2, e3].mapM compileBwdEpilogueOp
  expectEq "bwd.epilogueOrder" epilogue expectedEpilogueOrder
  .ok {
    scaleDecimal
    hasLayoutAnnotation := true
    causalLoopSkip := true
    numStages
    prologue
    loopBody
    epilogue
  }

/-! ### 6. Canonical Compiled Plans & In-Kernel Compilation Theorems -/

def compiledFlashAttnBwdPrep : CompiledPrep :=
  { blk := 32, reduceAxis := 1 }

def compiledFlashAttnBwdPost : CompiledPost :=
  { blk := 64, hasLayoutAnnotation := true, srcName := "dQ", dstName := "dQ_out" }

def compiledFlashAttnBwd : CompiledBwd :=
  { scaleDecimal := "1.44269504"
    hasLayoutAnnotation := true
    causalLoopSkip := true
    numStages := 2
    prologue := expectedPrologueOrder
    loopBody := expectedLoopOrder
    epilogue := expectedEpilogueOrder }

theorem compileFlashAttnBwdPrep_ok :
    compileFlashAttnBwdPrep flashattnBwdPreprocessProgram = .ok compiledFlashAttnBwdPrep := by
  decide +kernel

theorem compileFlashAttnBwdPost_ok :
    compileFlashAttnBwdPost flashattnBwdPostprocessProgram = .ok compiledFlashAttnBwdPost := by
  decide +kernel

theorem compileFlashAttnBwd_ok :
    compileFlashAttnBwd flashattnBwdProgram = .ok compiledFlashAttnBwd := by
  decide +kernel

/-! ### 7. Interpreters of Compiled IRs & Universal Semantic Equivalence -/

/-- Execute a compiled `CompiledPrep` CTA through signed A5 contracts (respecting `reduceAxis`). -/
noncomputable def execCompiledPrep (plan : CompiledPrep) (cfg : PrepConfig)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks)
    (σ : DistState) : Option DistState := do
  let ag := cfg.agent bz bx by_
  let σ0 ← (clearContract ag (cfg.accReg bz bx by_)).run σ
  let σL ← (List.range cfg.dimBlocks).foldlM
    (fun s k => do
      let s1 ← (copyContract .triv ag (cfg.global4DTile "O" bz bx by_ k) (cfg.oReg bz bx by_)).run s
      let s2 ← (copyContract .triv ag (cfg.global4DTile "dO" bz bx by_ k) (cfg.doReg bz bx by_)).run s1
      (prepMulAddContract cfg bz bx by_).run s2)
    σ0
  let σR ← (reduceContract .sum ag (cfg.accReg bz bx by_) (cfg.deltaReg bz bx by_) plan.reduceAxis true).run σL
  (copyContract .triv ag (cfg.deltaReg bz bx by_) (cfg.deltaGlobalTile bz bx by_)).run σR

noncomputable def execCompiledPrepGrid (plan : CompiledPrep) (cfg : PrepConfig)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks))
    (σ : DistState) : Option DistState :=
  sched.foldlM (fun s p => execCompiledPrep plan cfg p.1 p.2.1 p.2.2 s) σ

/-- Execute a compiled `CompiledPost` CTA through signed A5 `copyContract .triv`
(respecting `srcName` and `dstName`). -/
noncomputable def execCompiledPost (plan : CompiledPost) (cfg : PostConfig)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.seqBlocks)
    (σ : DistState) : Option DistState :=
  let src := dense2D (.global 0) plan.srcName
    (((bz.val * cfg.H + by_.val) * cfg.T + bx.val * cfg.blk) * cfg.D) cfg.blk cfg.D .fp32
  let dst := dense2D (.global 0) plan.dstName
    (((bz.val * cfg.H + by_.val) * cfg.T + bx.val * cfg.blk) * cfg.D) cfg.blk cfg.D .fp16
  (copyContract .triv (cfg.agent bz by_ bx) src dst).run σ

noncomputable def execCompiledPostGrid (plan : CompiledPost) (cfg : PostConfig)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks))
    (σ : DistState) : Option DistState :=
  sched.foldlM (fun s p => execCompiledPost plan cfg p.1 p.2.1 p.2.2 s) σ

/-- Parameterized causal-mask write contract respecting the compiled comparison operator `cmpOp`. -/
noncomputable def bwdMaskContractWithOp (cmpOp : Binary) (cfg : BwdConfig)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) (kBlk : Nat) : Contract :=
  let ag := cfg.agent bz bx by_
  let qkR := cfg.qkT bz bx by_
  writeContract ag True qkR.cells qkR.cells fun f p =>
    match pointIndex? qkR p with
    | some [i, j] =>
      let lhs := by_.val * cfg.blockM + i
      let rhs := kBlk * cfg.blockN + j
      let keep : Bool := match cmpOp with
        | .le => decide (lhs ≤ rhs)
        | .lt => decide (lhs < rhs)
        | .ge => decide (lhs ≥ rhs)
        | .gt => decide (lhs > rhs)
        | .eq => decide (lhs = rhs)
        | _ => true
      if keep then f (qkR.addrAt [i, j]) else floatCell .fp32 (some 0)
    | _ => f p

/-- Parameterized `dsT_cast` write contract respecting `hasDeltaSub` and `hasSmScale`. -/
noncomputable def bwdDsTCastContractWithFlags (hasDeltaSub hasSmScale : Bool) (cfg : BwdConfig)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) : Contract :=
  let ag := cfg.agent bz bx by_
  let qkR := cfg.qkT bz bx by_
  let dsR := cfg.dsT bz bx by_
  let delR := cfg.deltaShared bz bx by_
  let dstR := cfg.dsTCast bz bx by_
  writeContract ag True (qkR.cells ∪ dsR.cells ∪ delR.cells) dstR.cells fun f p =>
    match pointIndex? dstR p with
    | some [i, j] =>
      let pv := readFloat .fp32 (f (qkR.addrAt [i, j]))
      let dpv := readFloat .fp32 (f (dsR.addrAt [i, j]))
      let dv := if hasDeltaSub then readFloat .fp32 (f (delR.addrAt [j])) else some 0
      let sc : ℝ := if hasSmScale then defaultScale cfg.D else 1
      floatCell .fp16 (lift₂ (fun pval diff => pval * diff * sc) pv (lift₂ (· - ·) dpv dv))
    | _ => f p

/-- Execute a single compiled prologue op. -/
noncomputable def execBwdPrologueOp (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks)
    (σ : DistState) : BwdPrologueOp → Option DistState
  | .copyK => (copyContract .triv (cfg.agent bz bx by_) (cfg.kvGlobalTile "K" bz bx by_) (cfg.kShared bz bx by_)).run σ
  | .copyV => (copyContract .triv (cfg.agent bz bx by_) (cfg.kvGlobalTile "V" bz bx by_) (cfg.vShared bz bx by_)).run σ
  | .clearDV => (clearContract (cfg.agent bz bx by_) (cfg.dvFrag bz bx by_)).run σ
  | .clearDK => (clearContract (cfg.agent bz bx by_) (cfg.dkFrag bz bx by_)).run σ

/-- Execute a single compiled loop-body op, faithfully honoring every AST-extracted flag. -/
noncomputable def execBwdLoopOp (cfg : BwdConfig) (isCausal : Bool)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) (kBlk : Nat)
    (acc : DistState × List Emission) : BwdLoopOp → Option (DistState × List Emission)
  | .copyQ => do
    let s' ← (copyContract .triv (cfg.agent bz bx by_) (cfg.qGlobalTile "Q" bz bx kBlk) (cfg.qShared bz bx by_)).run acc.1
    pure (s', acc.2)
  | .clearQkT => do
    let s' ← (clearContract (cfg.agent bz bx by_) (cfg.qkT bz bx by_)).run acc.1
    pure (s', acc.2)
  | .gemmKQ tA tB => do
    let s' ← (gemmContract supportConservative (cfg.agent bz bx by_)
      (cfg.kShared bz bx by_) (cfg.qShared bz bx by_) (cfg.qkT bz bx by_)
      [cfg.blockM, cfg.D] [cfg.blockN, cfg.D] [cfg.blockM, cfg.blockN] tA tB false).run acc.1
    pure (s', acc.2)
  | .copyLse => do
    let s' ← (copyContract .triv (cfg.agent bz bx by_) (cfg.vecGlobalTile "lse" bz bx kBlk) (cfg.lseShared bz bx by_)).run acc.1
    pure (s', acc.2)
  | .exp2QkT => do
    let s' ← (bwdExp2Contract cfg bz bx by_).run acc.1
    pure (s', acc.2)
  | .causalMask cmpOp => do
    let s' ← if isCausal then (bwdMaskContractWithOp cmpOp cfg bz bx by_ kBlk).run acc.1 else pure acc.1
    pure (s', acc.2)
  | .copyDO => do
    let s' ← (copyContract .triv (cfg.agent bz bx by_) (cfg.qGlobalTile "dO" bz bx kBlk) (cfg.doShared bz bx by_)).run acc.1
    pure (s', acc.2)
  | .clearDsT => do
    let s' ← (clearContract (cfg.agent bz bx by_) (cfg.dsT bz bx by_)).run acc.1
    pure (s', acc.2)
  | .gemmVDO tA tB => do
    let s' ← (gemmContract supportConservative (cfg.agent bz bx by_)
      (cfg.vShared bz bx by_) (cfg.doShared bz bx by_) (cfg.dsT bz bx by_)
      [cfg.blockM, cfg.D] [cfg.blockN, cfg.D] [cfg.blockM, cfg.blockN] tA tB false).run acc.1
    pure (s', acc.2)
  | .copyQkTCast => do
    let s' ← (copyContract .triv (cfg.agent bz bx by_) (cfg.qkT bz bx by_) (cfg.qkTCast bz bx by_)).run acc.1
    pure (s', acc.2)
  | .gemmQkTDO tA tB => do
    let s' ← (gemmContract supportConservative (cfg.agent bz bx by_)
      (cfg.qkTCast bz bx by_) (cfg.doShared bz bx by_) (cfg.dvFrag bz bx by_)
      [cfg.blockM, cfg.blockN] [cfg.blockN, cfg.D] [cfg.blockM, cfg.D] tA tB false).run acc.1
    pure (s', acc.2)
  | .copyDelta => do
    let s' ← (copyContract .triv (cfg.agent bz bx by_) (cfg.vecGlobalTile "Delta" bz bx kBlk) (cfg.deltaShared bz bx by_)).run acc.1
    pure (s', acc.2)
  | .computeDsTCast hasDelta hasScale => do
    let s' ← (bwdDsTCastContractWithFlags hasDelta hasScale cfg bz bx by_).run acc.1
    pure (s', acc.2)
  | .gemmDsTQ tA tB => do
    let s' ← (gemmContract supportConservative (cfg.agent bz bx by_)
      (cfg.dsTCast bz bx by_) (cfg.qShared bz bx by_) (cfg.dkFrag bz bx by_)
      [cfg.blockM, cfg.blockN] [cfg.blockN, cfg.D] [cfg.blockM, cfg.D] tA tB false).run acc.1
    pure (s', acc.2)
  | .copyDsTShared => do
    let s' ← (copyContract .triv (cfg.agent bz bx by_) (cfg.dsTCast bz bx by_) (cfg.dsTShared bz bx by_)).run acc.1
    pure (s', acc.2)
  | .clearDQ => do
    let s' ← (clearContract (cfg.agent bz bx by_) (cfg.dqFrag bz bx by_)).run acc.1
    pure (s', acc.2)
  | .gemmDsTK tA tB => do
    let s' ← (gemmContract supportConservative (cfg.agent bz bx by_)
      (cfg.dsTShared bz bx by_) (cfg.kShared bz bx by_) (cfg.dqFrag bz bx by_)
      [cfg.blockM, cfg.blockN] [cfg.blockM, cfg.D] [cfg.blockN, cfg.D] tA tB false).run acc.1
    pure (s', acc.2)
  | .atomicAddDQ => do
    let es ← emitBwdAtomicAddDQ cfg bz bx by_ kBlk acc.1
    pure (acc.1, acc.2 ++ es)

/-- Execute a single compiled epilogue op. -/
def execBwdEpilogueOp (cfg : BwdConfig) (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks)
    (σ : DistState) : BwdEpilogueOp → Option DistState
  | .copyDVShared => (copyContract .triv (cfg.agent bz bx by_) (cfg.dvFrag bz bx by_) (cfg.dvShared bz bx by_)).run σ
  | .copyDKShared => (copyContract .triv (cfg.agent bz bx by_) (cfg.dkFrag bz bx by_) (cfg.dkShared bz bx by_)).run σ
  | .copyDVGlobal => (copyContract .triv (cfg.agent bz bx by_) (cfg.dvShared bz bx by_) (cfg.kvGlobalTile "dV" bz bx by_)).run σ
  | .copyDKGlobal => (copyContract .triv (cfg.agent bz bx by_) (cfg.dkShared bz bx by_) (cfg.kvGlobalTile "dK" bz bx by_)).run σ

/-- Execute a compiled `CompiledBwd` CTA through signed A5 contracts. -/
noncomputable def execCompiledBwd (plan : CompiledBwd) (cfg : BwdConfig) (isCausal : Bool)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks)
    (σ : DistState) : Option (DistState × List Emission) := do
  let σp ← plan.prologue.foldlM (execBwdPrologueOp cfg bz bx by_) σ
  let range := cfg.loopRange (plan.causalLoopSkip && isCausal) by_
  let (σL, es) ← range.foldlM
    (fun acc k => do
      let (s', es') ← plan.loopBody.foldlM (execBwdLoopOp cfg isCausal bz bx by_ k) (acc.1, [])
      pure (s', acc.2 ++ es'))
    (σp, [])
  let σe ← plan.epilogue.foldlM (execBwdEpilogueOp cfg bz bx by_) σL
  pure (σe, es)

/-- Execute a compiled `CompiledBwd` across an arbitrary KV-CTA grid schedule. -/
noncomputable def execCompiledBwdGrid (plan : CompiledBwd) (cfg : BwdConfig) (isCausal : Bool)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks))
    (σ : DistState) : Option (DistState × List Emission) :=
  sched.foldlM
    (fun (acc : DistState × List Emission) c => do
      let (s1, es1) ← execCompiledBwd plan cfg isCausal c.1 c.2.1 c.2.2 acc.1
      pure (applyEmissions es1 s1, acc.2 ++ es1))
    (σ, [])

/-- Execute the full 3-stage compiled pipeline (`Prep` → `Bwd` → `Post`). -/
noncomputable def execCompiledPipeline (pPrep : CompiledPrep) (pBwd : CompiledBwd) (pPost : CompiledPost)
    (cfg : PipelineConfig) (isCausal : Bool)
    (prepSched : List (Fin cfg.prep.B × Fin cfg.prep.H × Fin cfg.prep.seqBlocks))
    (bwdSched : List (Fin cfg.bwd.B × Fin cfg.bwd.H × Fin cfg.bwd.kvBlocks))
    (postSched : List (Fin cfg.post.B × Fin cfg.post.H × Fin cfg.post.seqBlocks))
    (σ : DistState) : Option (DistState × List Emission) := do
  let σ1 ← execCompiledPrepGrid pPrep cfg.prep prepSched σ
  let (σ2, es) ← execCompiledBwdGrid pBwd cfg.bwd isCausal bwdSched σ1
  let σ3 ← execCompiledPostGrid pPost cfg.post postSched σ2
  pure (σ3, es)

/-! ### 8. Universal Semantic Equivalence Theorems -/

theorem execCompiledPrep_eq_runPrepCTA (cfg : PrepConfig)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.seqBlocks) (σ : DistState) :
    execCompiledPrep compiledFlashAttnBwdPrep cfg bz bx by_ σ = runPrepCTA cfg bz bx by_ σ := rfl

theorem execCompiledPrepGrid_eq_runPrepGrid (cfg : PrepConfig)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks)) (σ : DistState) :
    execCompiledPrepGrid compiledFlashAttnBwdPrep cfg sched σ = runPrepGrid cfg sched σ := rfl

theorem execCompiledPost_eq_runPostCTA (cfg : PostConfig)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.seqBlocks) (σ : DistState) :
    execCompiledPost compiledFlashAttnBwdPost cfg bz by_ bx σ = runPostCTA cfg bz by_ bx σ := rfl

theorem execCompiledPostGrid_eq_runPostGrid (cfg : PostConfig)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.seqBlocks)) (σ : DistState) :
    execCompiledPostGrid compiledFlashAttnBwdPost cfg sched σ = runPostGrid cfg sched σ := rfl

private theorem bwdMaskContractWithOp_le_eq (cfg : BwdConfig)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) (kBlk : Nat) :
    bwdMaskContractWithOp .le cfg bz bx by_ kBlk = bwdCausalMaskContract cfg bz bx by_ kBlk := by
  unfold bwdMaskContractWithOp bwdCausalMaskContract
  apply congrArg (writeContract (cfg.agent bz bx by_) True (cfg.qkT bz bx by_).cells (cfg.qkT bz bx by_).cells)
  funext f p
  cases pointIndex? (cfg.qkT bz bx by_) p with
  | none => rfl
  | some idx =>
    rcases idx with _ | ⟨i, _ | ⟨j, _ | _⟩⟩ <;> simp

private theorem bwdDsTCastContractWithFlags_tt_eq (cfg : BwdConfig)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) :
    bwdDsTCastContractWithFlags true true cfg bz bx by_ = bwdDsTCastContract cfg bz bx by_ := by
  unfold bwdDsTCastContractWithFlags bwdDsTCastContract
  rfl

private theorem execCompiledBwdLoopStep_eq (cfg : BwdConfig) (isCausal : Bool)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) (kBlk : Nat) (σ : DistState) :
    compiledFlashAttnBwd.loopBody.foldlM (execBwdLoopOp cfg isCausal bz bx by_ kBlk) (σ, []) =
      runBwdLoopStep cfg isCausal bz bx by_ kBlk σ := by
  unfold compiledFlashAttnBwd expectedLoopOrder runBwdLoopStep
  simp only [List.foldlM_cons, List.foldlM_nil, execBwdLoopOp,
    bwdMaskContractWithOp_le_eq, bwdDsTCastContractWithFlags_tt_eq,
    Option.bind_eq_bind, Option.bind_assoc, Option.bind_some, pure]
  cases isCausal <;> simp only [↓reduceIte, Bool.false_eq_true, Option.bind_assoc, Option.bind_some, List.nil_append]

/-- **Universal CTA Semantic Equivalence (`flashattn_bwd`):**
Executing `compiledFlashAttnBwd` equals `runBwdCTA` on every config, causal flag, CTA, and state. -/
theorem execCompiledBwd_eq_runBwdCTA (cfg : BwdConfig) (isCausal : Bool)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) (σ : DistState) :
    execCompiledBwd compiledFlashAttnBwd cfg isCausal bz bx by_ σ =
      runBwdCTA cfg isCausal bz bx by_ σ := by
  unfold execCompiledBwd runBwdCTA
  have hloopFn :
      (fun (acc : DistState × List Emission) (k : Nat) => do
        let (s', es') ← compiledFlashAttnBwd.loopBody.foldlM
          (execBwdLoopOp cfg isCausal bz bx by_ k) (acc.1, [])
        pure (s', acc.2 ++ es')) =
      (fun (acc : DistState × List Emission) (k : Nat) => do
        let (s', es') ← runBwdLoopStep cfg isCausal bz bx by_ k acc.1
        pure (s', acc.2 ++ es')) := by
    funext acc k
    rw [execCompiledBwdLoopStep_eq]
  simp only [compiledFlashAttnBwd, expectedPrologueOrder, expectedEpilogueOrder,
    List.foldlM_cons, List.foldlM_nil, execBwdPrologueOp, execBwdEpilogueOp,
    Bool.true_and, Option.bind_eq_bind, Option.bind_assoc, Option.bind_some, pure]
  rw [show (fun (acc : DistState × List Emission) (k : Nat) =>
        (expectedLoopOrder.foldlM (execBwdLoopOp cfg isCausal bz bx by_ k) (acc.1, [])).bind fun x =>
          some (x.1, acc.2 ++ x.2)) =
      (fun (acc : DistState × List Emission) (k : Nat) =>
        (runBwdLoopStep cfg isCausal bz bx by_ k acc.1).bind fun x =>
          some (x.1, acc.2 ++ x.2)) from hloopFn]

/-- **Universal Grid Semantic Equivalence (`flashattn_bwd`):** -/
theorem execCompiledBwdGrid_eq_runBwdGrid (cfg : BwdConfig) (isCausal : Bool)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks)) (σ : DistState) :
    execCompiledBwdGrid compiledFlashAttnBwd cfg isCausal sched σ =
      runBwdGrid cfg isCausal sched σ := by
  unfold execCompiledBwdGrid runBwdGrid
  congr 1
  funext acc c
  rw [execCompiledBwd_eq_runBwdCTA]

/-- **Universal 3-Stage Pipeline Semantic Equivalence:** -/
theorem execCompiledPipeline_eq_runBwdPipeline (cfg : PipelineConfig) (isCausal : Bool)
    (prepSched : List (Fin cfg.prep.B × Fin cfg.prep.H × Fin cfg.prep.seqBlocks))
    (bwdSched : List (Fin cfg.bwd.B × Fin cfg.bwd.H × Fin cfg.bwd.kvBlocks))
    (postSched : List (Fin cfg.post.B × Fin cfg.post.H × Fin cfg.post.seqBlocks))
    (σ : DistState) :
    execCompiledPipeline compiledFlashAttnBwdPrep compiledFlashAttnBwd compiledFlashAttnBwdPost
        cfg isCausal prepSched bwdSched postSched σ =
      runBwdPipeline cfg isCausal prepSched bwdSched postSched σ := by
  unfold execCompiledPipeline runBwdPipeline
  rw [execCompiledPrepGrid_eq_runPrepGrid]
  cases runPrepGrid cfg.prep prepSched σ with
  | none => rfl
  | some σ1 =>
    simp only [Option.bind_eq_bind, Option.bind_some]
    rw [execCompiledBwdGrid_eq_runBwdGrid]
    cases runBwdGrid cfg.bwd isCausal bwdSched σ1 with
    | none => rfl
    | some r =>
      rcases r with ⟨σ2, es⟩
      simp only [Option.bind_some, execCompiledPostGrid_eq_runPostGrid]

/-! ### 9. End-to-End AST-Sourced Correctness Theorems -/

/-- **AST-Sourced Causal Backward Correctness (Stage 2):**
Compiling `flashattnBwdProgram` directly via `compileFlashAttnBwd` yields a `CompiledBwd` whose
contract execution `execCompiledBwdGrid` produces exact `attentionBackwardReal4DCausal` gradients,
is invariant under EVERY permutation of the signed A5.6 `atomicRMW .add` emissions, and preserves
every global cell outside `{dQ, dK, dV}`. -/
theorem compiled_causal_backward_correct (cfg : BwdConfig)
    (q k v dO : Tensor cfg.B cfg.H cfg.T cfg.D)
    (lseNat : TileIndex [cfg.B, cfg.H, cfg.T] → ℝ)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks))
    (hnd : sched.Nodup) (hcov : ∀ p, p ∈ sched)
    (σ : DistState)
    (hIn : BwdInputsLoaded cfg σ q k v dO lseNat (fun (b, h, i, _) =>
      rowCorrectionMasked (fun i j => decide (j.val ≤ i.val))
        (sliceBH q b h) (sliceBH k b h) (sliceBH v b h) (sliceBH dO b h)
        (sliceBHLSE lseNat b h) (defaultScale cfg.D) i))
    (hDQZero : ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
      σ.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) = floatCell .fp32 (some 0)) :
    let bw := attentionBackwardReal4DCausal q k v dO lseNat (defaultScale cfg.D)
    ∃ plan σFinal es,
      compileFlashAttnBwd flashattnBwdProgram = .ok plan ∧
      execCompiledBwdGrid plan cfg true sched σ = some (σFinal, es) ∧
      (∀ e ∈ es, IsFp32AtomicAdd e) ∧
      (∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
          floatCell .fp32 (some (bw.dQ (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dK" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dK (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.H cfg.T cfg.D "dV" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dV (b, h, s, d, ⟨⟩)))) ∧
      (∀ es', es'.Perm es → ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
        (applyEmissions es' σ).cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) =
          floatCell .fp32 (some (bw.dQ (b, h, s, d, ⟨⟩)))) ∧
      (∀ p : Addr, p.space = .global 0 →
        p.region ≠ ⟨"dQ"⟩ → p.region ≠ ⟨"dK"⟩ → p.region ≠ ⟨"dV"⟩ →
        σFinal.cell p = σ.cell p) := by
  obtain ⟨σFinal, es, hrun, hfp32, hvals, hperm, hfr⟩ :=
    tilelang_causal_backward_grid_correct cfg q k v dO lseNat sched hnd hcov σ hIn hDQZero
  exact ⟨compiledFlashAttnBwd, σFinal, es, compileFlashAttnBwd_ok,
    (execCompiledBwdGrid_eq_runBwdGrid cfg true sched σ).trans hrun, hfp32, hvals, hperm, hfr⟩

/-- **AST-Sourced Full 3-Stage Causal Backward Pipeline Correctness:**
Compiles all three pinned `Kernels.lean` quotations (`flashattnBwdPreprocessProgram`,
`flashattnBwdProgram`, `flashattnBwdPostprocessProgram`) and executes the compiled pipeline. -/
theorem compiled_pipeline_causal_backward_correct (cfg : PipelineConfig)
    (q k v dO : Tensor cfg.bwd.B cfg.bwd.H cfg.bwd.T cfg.bwd.D)
    (prepSched : List (Fin cfg.prep.B × Fin cfg.prep.H × Fin cfg.prep.seqBlocks))
    (bwdSched : List (Fin cfg.bwd.B × Fin cfg.bwd.H × Fin cfg.bwd.kvBlocks))
    (postSched : List (Fin cfg.post.B × Fin cfg.post.H × Fin cfg.post.seqBlocks))
    (hPrepNd : prepSched.Nodup) (hPrepCov : ∀ p, p ∈ prepSched)
    (hBwdNd : bwdSched.Nodup) (hBwdCov : ∀ p, p ∈ bwdSched)
    (hPostNd : postSched.Nodup) (hPostCov : ∀ p, p ∈ postSched)
    (σ : DistState)
    (hQ : Tensor4DLoaded "Q" .fp16 σ q)
    (hK : Tensor4DLoaded "K" .fp16 σ k)
    (hV : Tensor4DLoaded "V" .fp16 σ v)
    (hO : Tensor4DLoaded "O" .fp16 σ (sdpa q k v))
    (hDO : Tensor4DLoaded "dO" .fp16 σ dO)
    (hLSE : Tensor3DLoaded "lse" .fp32 σ (lseBase2 (causalLseNat q k)))
    (hDQZero : ∀ (b : Fin cfg.bwd.B) (h : Fin cfg.bwd.H) (s : Fin cfg.bwd.T) (d : Fin cfg.bwd.D),
      σ.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dQ" b.val h.val s.val d.val) =
        floatCell .fp32 (some 0)) :
    let bw := attentionBackwardReal4DCausal q k v dO (causalLseNat q k) (defaultScale cfg.bwd.D)
    ∃ pPrep pBwd pPost σFinal es,
      compileFlashAttnBwdPrep flashattnBwdPreprocessProgram = .ok pPrep ∧
      compileFlashAttnBwd flashattnBwdProgram = .ok pBwd ∧
      compileFlashAttnBwdPost flashattnBwdPostprocessProgram = .ok pPost ∧
      execCompiledPipeline pPrep pBwd pPost cfg true prepSched bwdSched postSched σ = some (σFinal, es) ∧
      (∀ e ∈ es, IsFp32AtomicAdd e) ∧
      (∀ (b : Fin cfg.bwd.B) (h : Fin cfg.bwd.H) (s : Fin cfg.bwd.T) (d : Fin cfg.bwd.D),
        σFinal.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dQ_out" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dQ (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dK" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dK (b, h, s, d, ⟨⟩))) ∧
        σFinal.cell (global4DAddr cfg.bwd.H cfg.bwd.T cfg.bwd.D "dV" b.val h.val s.val d.val) =
          floatCell .fp16 (some (bw.dV (b, h, s, d, ⟨⟩)))) ∧
      (∀ p : Addr, p.space = .global 0 →
        p.region ≠ ⟨"Delta"⟩ → p.region ≠ ⟨"dQ"⟩ → p.region ≠ ⟨"dK"⟩ →
        p.region ≠ ⟨"dV"⟩ → p.region ≠ ⟨"dQ_out"⟩ →
        σFinal.cell p = σ.cell p) := by
  obtain ⟨σFinal, es, hrun, hfp32, hvals, hfr⟩ :=
    pipeline_causal_backward_correct cfg cfg.hB1 cfg.hH1 cfg.hT1 cfg.hD1
      cfg.hB2 cfg.hH2 cfg.hT2 cfg.hD2
      q k v dO prepSched bwdSched postSched hPrepNd hPrepCov hBwdNd hBwdCov hPostNd hPostCov
      σ hQ hK hV hO hDO hLSE hDQZero
  exact ⟨compiledFlashAttnBwdPrep, compiledFlashAttnBwd, compiledFlashAttnBwdPost, σFinal, es,
    compileFlashAttnBwdPrep_ok, compileFlashAttnBwd_ok, compileFlashAttnBwdPost_ok,
    (execCompiledPipeline_eq_runBwdPipeline cfg true prepSched bwdSched postSched σ).trans hrun,
    hfp32, hvals, hfr⟩

/-! ### 10. Two-Sided One-Line Mutation Negative Controls -/

/-! #### Side 1: AST-Side One-Line Mutations (Must Be Rejected by `compileFlashAttnBwd*`) -/

private def mapBwdLoopBody (p : Program) (f : List Statement → List Statement) : Program :=
  match p.definition with
  | .factory fn macros prim ret =>
    let prim' := { prim with
      body := prim.body.map fun
        | .kernel grid binders kbody =>
          .kernel grid binders (kbody.map fun
            | .loop bs it args lbody => .loop bs it args (f lbody)
            | st => st)
        | st => st }
    { p with definition := .factory fn macros prim' ret }
  | _ => p

private def mapPrepKernelBody (p : Program) (f : List Statement → List Statement) : Program :=
  match p.definition with
  | .factory fn macros prim ret =>
    let prim' := { prim with
      body := prim.body.map fun
        | .kernel grid binders kbody => .kernel grid binders (f kbody)
        | st => st }
    { p with definition := .factory fn macros prim' ret }
  | _ => p

/-- AST Mutation 1: change causal mask `<=` to strict `<` (drops diagonal attention). -/
def mutBwdStrictCausal : Program :=
  mapBwdLoopBody flashattnBwdProgram (·.map fun
    | .branch (.ident `is_causal)
        [.loop [`i, `j] `T.Parallel args
          [.assign dst (.call `T.if_then_else [.pos (.binary .le l r), a, b])]] [] =>
      .branch (.ident `is_causal)
        [.loop [`i, `j] `T.Parallel args
          [.assign dst (.call `T.if_then_else [.pos (.binary .lt l r), a, b])]] []
    | st => st)

/-- AST Mutation 2: drop `transpose_A=True` on `T.gemm(dsT_shared, K_shared, dq, ...)`. -/
def mutBwdDropTransA : Program :=
  mapBwdLoopBody flashattnBwdProgram (·.map fun
    | .invoke `T.gemm [.pos (.ident `dsT_shared), .pos (.ident `K_shared), .pos (.ident `dq),
        .keyword `transpose_A (.boolean true)] =>
      .invoke `T.gemm [.pos (.ident `dsT_shared), .pos (.ident `K_shared), .pos (.ident `dq),
        .keyword `transpose_A (.boolean false)]
    | st => st)

/-- AST Mutation 3: drop `- delta[j]` from `dsT_cast[i, j] = qkT[i, j] * (dsT[i, j] - delta[j]) * sm_scale`. -/
def mutBwdDropDelta : Program :=
  mapBwdLoopBody flashattnBwdProgram (·.map fun
    | .loop [`i, `j] `T.Parallel args
        [.assign (.index `dsT_cast coords)
          (.binary .mul (.binary .mul qkIJ (.binary .sub dsIJ _)) sc)] =>
      .loop [`i, `j] `T.Parallel args
        [.assign (.index `dsT_cast coords)
          (.binary .mul (.binary .mul qkIJ dsIJ) sc)]
    | st => st)

/-- AST Mutation 4: drop `* sm_scale` from `dsT_cast[i, j]`. -/
def mutBwdDropSmScale : Program :=
  mapBwdLoopBody flashattnBwdProgram (·.map fun
    | .loop [`i, `j] `T.Parallel args
        [.assign (.index `dsT_cast coords) (.binary .mul inner (.ident `sm_scale))] =>
      .loop [`i, `j] `T.Parallel args
        [.assign (.index `dsT_cast coords) inner]
    | st => st)

/-- AST Mutation 5: drop `T.atomic_add(dQ[...], dq[i, j])` loop from `flashattn_bwd`. -/
def mutBwdDropAtomicAdd : Program :=
  mapBwdLoopBody flashattnBwdProgram (·.filter fun
    | .loop [`i, `j] `T.Parallel [.pos (.ident `block_N), .pos (.ident `dim)]
        [.invoke `T.atomic_add _] => false
    | _ => true)

/-- AST Mutation 6: drop `if is_causal:` mask block from `flashattn_bwd`. -/
def mutBwdDropCausalMask : Program :=
  mapBwdLoopBody flashattnBwdProgram (·.filter fun
    | .branch (.ident `is_causal) _ _ => false
    | _ => true)

/-- AST Mutation 7: change `T.reduce_sum(acc, delta, 1)` axis `1` to `0` in `flashattn_bwd_preprocess`. -/
def mutPrepWrongReduceAxis : Program :=
  mapPrepKernelBody flashattnBwdPreprocessProgram (·.map fun
    | .invoke `T.reduce_sum [a, b, .pos (.integer 1)] =>
      .invoke `T.reduce_sum [a, b, .pos (.integer 0)]
    | st => st)

/-- AST Mutation 8: write to `dQ` instead of `dQ_out` in `flashattn_bwd_postprocess`. -/
def mutPostWrongDst : Program :=
  mapPrepKernelBody flashattnBwdPostprocessProgram (·.map fun
    | .invoke `T.copy [src, .pos (.index `dQ_out coords)] =>
      .invoke `T.copy [src, .pos (.index `dQ coords)]
    | st => st)

theorem mutBwdStrictCausal_rejected : (compileFlashAttnBwd mutBwdStrictCausal).isOk = false := by
  decide +kernel

theorem mutBwdDropTransA_rejected : (compileFlashAttnBwd mutBwdDropTransA).isOk = false := by
  decide +kernel

theorem mutBwdDropDelta_rejected : (compileFlashAttnBwd mutBwdDropDelta).isOk = false := by
  decide +kernel

theorem mutBwdDropSmScale_rejected : (compileFlashAttnBwd mutBwdDropSmScale).isOk = false := by
  decide +kernel

theorem mutBwdDropAtomicAdd_rejected : (compileFlashAttnBwd mutBwdDropAtomicAdd).isOk = false := by
  decide +kernel

theorem mutBwdDropCausalMask_rejected : (compileFlashAttnBwd mutBwdDropCausalMask).isOk = false := by
  decide +kernel

theorem mutPrepWrongReduceAxis_rejected : (compileFlashAttnBwdPrep mutPrepWrongReduceAxis).isOk = false := by
  decide +kernel

theorem mutPostWrongDst_rejected : (compileFlashAttnBwdPost mutPostWrongDst).isOk = false := by
  decide +kernel

/-! #### Side 2: Contract/IR-Side One-Line Mutations (Rejected by Compiler AND Semantically Distinct) -/

/-- Contract-side Mutation 1: disable causal skip and remove `.causalMask .le` from `compiledFlashAttnBwd`. -/
def mutContractNoCausal : CompiledBwd :=
  { compiledFlashAttnBwd with
    causalLoopSkip := false
    loopBody := compiledFlashAttnBwd.loopBody.filter (· != .causalMask .le) }

/-- Contract-side Mutation 2: flip `hasDeltaSub` from `true` to `false` in `.computeDsTCast`. -/
def mutContractDropDelta : CompiledBwd :=
  { compiledFlashAttnBwd with
    loopBody := compiledFlashAttnBwd.loopBody.map fun
      | .computeDsTCast _ sc => .computeDsTCast false sc
      | op => op }

theorem mutContractNoCausal_ne_compiled :
    compileFlashAttnBwd flashattnBwdProgram ≠ .ok mutContractNoCausal := by
  rw [compileFlashAttnBwd_ok]
  intro h
  have h1 : compiledFlashAttnBwd = mutContractNoCausal := Except.ok.inj h
  have h2 := congrArg CompiledBwd.causalLoopSkip h1
  exact Bool.noConfusion h2

theorem mutContractDropDelta_ne_compiled :
    compileFlashAttnBwd flashattnBwdProgram ≠ .ok mutContractDropDelta := by
  rw [compileFlashAttnBwd_ok]
  intro h
  have h1 : compiledFlashAttnBwd = mutContractDropDelta := Except.ok.inj h
  have h2 := congrArg (fun p => p.loopBody == mutContractDropDelta.loopBody) h1
  dsimp only at h2
  have hL : (compiledFlashAttnBwd.loopBody == mutContractDropDelta.loopBody) = false := rfl
  have hR : (mutContractDropDelta.loopBody == mutContractDropDelta.loopBody) = true := rfl
  rw [hL, hR] at h2
  exact Bool.noConfusion h2

/-- Executing `mutContractNoCausal` with `isCausal = true` universally equals non-causal `runBwdCTA cfg false`. -/
theorem execMutContractNoCausal_eq_noncausal (cfg : BwdConfig)
    (bz : Fin cfg.B) (bx : Fin cfg.H) (by_ : Fin cfg.kvBlocks) (σ : DistState) :
    execCompiledBwd mutContractNoCausal cfg true bz bx by_ σ =
      runBwdCTA cfg false bz bx by_ σ := by
  have hloopList : mutContractNoCausal.loopBody =
      [.copyQ, .clearQkT, .gemmKQ false true, .copyLse, .exp2QkT,
       .copyDO, .clearDsT, .gemmVDO false true, .copyQkTCast, .gemmQkTDO false false,
       .copyDelta, .computeDsTCast true true, .gemmDsTQ false false, .copyDsTShared,
       .clearDQ, .gemmDsTK true false, .atomicAddDQ] := rfl
  have hstep : ∀ k s,
      mutContractNoCausal.loopBody.foldlM (execBwdLoopOp cfg true bz bx by_ k) (s, []) =
        runBwdLoopStep cfg false bz bx by_ k s := by
    intro k s
    rw [hloopList]
    unfold runBwdLoopStep
    simp only [List.foldlM_cons, List.foldlM_nil, execBwdLoopOp,
      bwdDsTCastContractWithFlags_tt_eq, List.nil_append, Bool.false_eq_true, ↓reduceIte,
      Option.bind_eq_bind, Option.bind_assoc, Option.bind_some, pure]
  unfold execCompiledBwd runBwdCTA
  have hloopFn :
      (fun (acc : DistState × List Emission) (k : Nat) => do
        let (s', es') ← mutContractNoCausal.loopBody.foldlM
          (execBwdLoopOp cfg true bz bx by_ k) (acc.1, [])
        pure (s', acc.2 ++ es')) =
      (fun (acc : DistState × List Emission) (k : Nat) => do
        let (s', es') ← runBwdLoopStep cfg false bz bx by_ k acc.1
        pure (s', acc.2 ++ es')) := by
    funext acc k; rw [hstep]
  have hpro : mutContractNoCausal.prologue = expectedPrologueOrder := rfl
  have hepi : mutContractNoCausal.epilogue = expectedEpilogueOrder := rfl
  have hsk : mutContractNoCausal.causalLoopSkip = false := rfl
  rw [hpro, hepi, hsk]
  simp only [Bool.false_and, expectedPrologueOrder, expectedEpilogueOrder,
    List.foldlM_cons, List.foldlM_nil, execBwdPrologueOp, execBwdEpilogueOp,
    Option.bind_eq_bind, Option.bind_assoc, Option.bind_some, pure]
  rw [show (fun (acc : DistState × List Emission) (k : Nat) =>
        (mutContractNoCausal.loopBody.foldlM (execBwdLoopOp cfg true bz bx by_ k) (acc.1, [])).bind fun x =>
          some (x.1, acc.2 ++ x.2)) =
      (fun (acc : DistState × List Emission) (k : Nat) =>
        (runBwdLoopStep cfg false bz bx by_ k acc.1).bind fun x =>
          some (x.1, acc.2 ++ x.2)) from hloopFn]

/-- **Contract-Side Semantic Disagreement Theorem:**
For any instance where causal and non-causal backward `dQ` differ at `(b, h, s, d)`, executing
the mutated contract `mutContractNoCausal` with `isCausal = true` produces a strictly different
`dQ` cell from executing the genuine compiled AST `compiledFlashAttnBwd` (proving the compiled
causal-mask and loop-skip fields are semantically load-bearing, not decorative tags). -/
theorem mutContractNoCausal_semantically_disagrees (cfg : BwdConfig)
    (q k v dO : Tensor cfg.B cfg.H cfg.T cfg.D)
    (lseNat deltaFn : TileIndex [cfg.B, cfg.H, cfg.T] → ℝ)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks))
    (hnd : sched.Nodup) (hcov : ∀ p, p ∈ sched)
    (σ : DistState)
    (hIn : BwdInputsLoaded cfg σ q k v dO lseNat deltaFn)
    (hDQZero : ∀ (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D),
      σ.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) = floatCell .fp32 (some 0))
    (b : Fin cfg.B) (h : Fin cfg.H) (s : Fin cfg.T) (d : Fin cfg.D)
    (hne : (defaultScale cfg.D * Finset.univ.sum fun keyIdx : Fin cfg.T =>
        bwdDSVal true q k v dO lseNat deltaFn b h s keyIdx * k (b, h, keyIdx, d, ⟨⟩)) ≠
      (defaultScale cfg.D * Finset.univ.sum fun keyIdx : Fin cfg.T =>
        bwdDSVal false q k v dO lseNat deltaFn b h s keyIdx * k (b, h, keyIdx, d, ⟨⟩))) :
    ∃ σGood σBad esGood esBad,
      execCompiledBwdGrid compiledFlashAttnBwd cfg true sched σ = some (σGood, esGood) ∧
      execCompiledBwdGrid mutContractNoCausal cfg true sched σ = some (σBad, esBad) ∧
      σGood.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) ≠
        σBad.cell (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val s.val d.val) := by
  obtain ⟨σGood, esGood, hrunGood, _, hvalsGood, _, _⟩ :=
    bwd_grid_correct_gen cfg true q k v dO lseNat deltaFn sched hnd hcov σ hIn hDQZero
  obtain ⟨σBad, esBad, hrunBad, _, hvalsBad, _, _⟩ :=
    bwd_grid_correct_gen cfg false q k v dO lseNat deltaFn sched hnd hcov σ hIn hDQZero
  have hmutGrid : execCompiledBwdGrid mutContractNoCausal cfg true sched σ =
      runBwdGrid cfg false sched σ := by
    unfold execCompiledBwdGrid runBwdGrid
    congr 1; funext acc c
    rw [execMutContractNoCausal_eq_noncausal]
  refine ⟨σGood, σBad, esGood, esBad,
    (execCompiledBwdGrid_eq_runBwdGrid cfg true sched σ).trans hrunGood,
    hmutGrid.trans hrunBad, ?_⟩
  rw [(hvalsGood b h s d).1, (hvalsBad b h s d).1]
  intro heq
  have hval := congrArg (readFloat .fp32) heq
  simp [floatCell, MemCell.of, readFloat] at hval
  exact hne (Option.some.inj hval)

#axiomsClean compileFlashAttnBwdPrep_ok
#axiomsClean compileFlashAttnBwdPost_ok
#axiomsClean compileFlashAttnBwd_ok
#axiomsClean execCompiledPrepGrid_eq_runPrepGrid
#axiomsClean execCompiledPostGrid_eq_runPostGrid
#axiomsClean execCompiledBwd_eq_runBwdCTA
#axiomsClean execCompiledBwdGrid_eq_runBwdGrid
#axiomsClean execCompiledPipeline_eq_runBwdPipeline
#axiomsClean compiled_causal_backward_correct
#axiomsClean compiled_pipeline_causal_backward_correct
#axiomsClean mutBwdStrictCausal_rejected
#axiomsClean mutBwdDropTransA_rejected
#axiomsClean mutBwdDropDelta_rejected
#axiomsClean mutBwdDropSmScale_rejected
#axiomsClean mutBwdDropAtomicAdd_rejected
#axiomsClean mutBwdDropCausalMask_rejected
#axiomsClean mutPrepWrongReduceAxis_rejected
#axiomsClean mutPostWrongDst_rejected
#axiomsClean mutContractNoCausal_ne_compiled
#axiomsClean mutContractDropDelta_ne_compiled
#axiomsClean mutContractNoCausal_semantically_disagrees

#print_trust_assumptions compileFlashAttnBwd_ok
#print_trust_assumptions execCompiledBwdGrid_eq_runBwdGrid
#print_trust_assumptions compiled_causal_backward_correct
#print_trust_assumptions compiled_pipeline_causal_backward_correct
#print_trust_assumptions mutContractNoCausal_semantically_disagrees

end VeriTile.Bench.NanoGPT.Attention.TileLang.Backward
