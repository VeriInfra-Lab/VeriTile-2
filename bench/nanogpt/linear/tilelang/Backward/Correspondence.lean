import bench.nanogpt.linear.tilelang.Backward.Kernels
import VeriTile.TileLang.DSL.RegionName
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Gemm
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.EraseGemm
import VeriTile.Meta.StatementAudit

/-! Deterministic AST-driven correspondence compiler and contract executor for
TileLang nanoGPT Linear backward (`Kernels.lean`, K-N.8, #205).

Every kernel in `Kernels.lean` (`dxKernel`, `dwKernel`, `dbKernel`,
`dxWrongTransKernel`, and the live mutation controls `dwNoTransKernel`,
`dbClearTrueKernel`) is compiled **directly from its quoted `Program` AST**
without hand-written parallel copies:
- `compileGemmProgram : Program → Except String CompiledGemmKernel` inspects the
  actual `Program` (verifying `mode = .tileLang`, `fastMath = some false`, and
  `accepted = true`), parses the global tensor declarations, `T.Kernel` grid and
  binders, `T.alloc_shared` / `T.alloc_fragment` shapes and dtypes, `T.clear`,
  `T.Pipelined(..., num_stages=...)`, `T.copy` slice indices and buffers, and
  `T.gemm` operands and `transpose_A`/`transpose_B`/`clear_accum` flags via A3.6
  `Statement.tileOp`.
- `compileReduceProgram : Program → Except String CompiledReduceKernel` similarly
  compiles tiled `T.Serial` + `T.copy` + `T.reduce_sum(..., dim=..., clear=...)`
  reduction kernels directly from the quoted `Program` AST.
- `runGemmProgramCta` / `runGemmProgramGrid` and `runReduceProgramCta` /
  `runReduceProgramGrid` execute the compiled AST plan directly through signed A5
  contracts (`clearContract`, `copyContract`, `gemmContract supportConservative`,
  `reduceContract .sum`, and `EraseGemm.GemmTileConfig` pipelining).

Mutating any transpose flag, slice offset, buffer name, `num_stages`, `clear` flag,
or `TL_ENABLE_FAST_MATH` setting in `Kernels.lean` changes the compiled plan or
rejects compilation immediately. -/
namespace VeriTile.Bench.NanoGPT.Linear.TileLang.Backward

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.TileLang.EraseGemm VeriTile.TileLang.EraseGemm.GemmTileConfig VeriTile.Triton

/-! ## 1. Low-level AST parsers (total, structural, deterministic) -/

def parseTileDType : Value → Except String TileDType
  | .ident `T.float16 => .ok .fp16
  | .ident `T.bfloat16 => .ok .bf16
  | .ident `T.float32 => .ok .fp32
  | _ => .error "unsupported TileLang dtype"

def parseNatVal : Value → Except String Nat
  | .integer n => .ok n
  | _ => .error "expected integer literal"

def parseIdentVal : Value → Except String Name
  | .ident n => .ok n
  | _ => .error "expected identifier"

def parseNatList : Value → Except String (List Nat)
  | .list xs => xs.mapM parseNatVal
  | _ => .error "expected shape list"

def parseCeilDivVal : Value → Except String (Nat × Nat)
  | .call `T.ceildiv [.pos (.integer total), .pos (.integer blk)] => .ok (total, blk)
  | _ => .error "expected T.ceildiv(total, blk)"

/-- Parse a half-open tile slice axis `var * blk : (var + 1) * blk`. -/
def parseTileSliceAxis : Index → Except String (Name × Nat)
  | .slice
      (some (.binary .mul (.ident v1) (.integer b1)))
      (some (.binary .mul (.binary .add (.ident v2) (.integer 1)) (.integer b2))) =>
    if v1 == v2 && b1 == b2 then .ok (v1, b1)
    else .error "mismatched tile slice bounds"
  | _ => .error "expected half-open tile slice v * b : (v + 1) * b"

/-- Parse `buf[v1 * b1 : (v1 + 1) * b1, v2 * b2 : (v2 + 1) * b2]`. -/
def parseTileSlice2DVal : Value → Except String (Name × Name × Nat × Name × Nat)
  | .index buf [ax1, ax2] => do
    let (v1, b1) ← parseTileSliceAxis ax1
    let (v2, b2) ← parseTileSliceAxis ax2
    return (buf, v1, b1, v2, b2)
  | _ => .error "expected 2D tile slice"

/-- Parse `buf[v * b : (v + 1) * b]`. -/
def parseTileSlice1DVal : Value → Except String (Name × Name × Nat)
  | .index buf [ax] => do
    let (v, b) ← parseTileSliceAxis ax
    return (buf, v, b)
  | _ => .error "expected 1D tile slice"

def parseBoolOpt (default : Bool) : Option Value → Except String Bool
  | none => .ok default
  | some (.boolean b) => .ok b
  | some _ => .error "expected boolean literal"

def parseNatOpt (default : Nat) : Option Value → Except String Nat
  | none => .ok default
  | some (.integer n) => .ok n
  | some _ => .error "expected natural literal"

def parseAnnotate2D : Statement → Except String (Name × Nat × Nat × TileDType)
  | .annotate nm shapeVal dtVal => do
    let shape ← parseNatList shapeVal
    let dt ← parseTileDType dtVal
    match shape with
    | [r, c] => .ok (nm, r, c, dt)
    | _ => .error "expected rank-2 tensor annotation"
  | _ => .error "expected tensor annotation"

def parseEmpty2D : Statement → Except String (Name × Nat × Nat × TileDType)
  | .assign (.variable nm) (.call `T.empty [.pos shapeVal, .pos dtVal]) => do
    let shape ← parseNatList shapeVal
    let dt ← parseTileDType dtVal
    match shape with
    | [r, c] => .ok (nm, r, c, dt)
    | _ => .error "expected rank-2 T.empty"
  | _ => .error "expected T.empty allocation"

def parseEmpty1D : Statement → Except String (Name × Nat × TileDType)
  | .assign (.variable nm) (.call `T.empty [.pos shapeVal, .pos dtVal]) => do
    let shape ← parseNatList shapeVal
    let dt ← parseTileDType dtVal
    match shape with
    | [len] => .ok (nm, len, dt)
    | _ => .error "expected rank-1 T.empty"
  | _ => .error "expected rank-1 T.empty allocation"

def parseSharedAlloc : Statement → Except String (Name × List Nat × TileDType)
  | .assign (.variable nm) (.call `T.alloc_shared [.pos shapeVal, .pos dtVal]) => do
    return (nm, ← parseNatList shapeVal, ← parseTileDType dtVal)
  | _ => .error "expected T.alloc_shared"

def parseFragAlloc : Statement → Except String (Name × List Nat × TileDType)
  | .assign (.variable nm) (.call `T.alloc_fragment [.pos shapeVal, .pos dtVal]) => do
    return (nm, ← parseNatList shapeVal, ← parseTileDType dtVal)
  | _ => .error "expected T.alloc_fragment"

def parseClearStmt (s : Statement) : Except String Name := do
  let c ← s.tileOp
  unless c.contract == `T.clear do throw "expected T.clear"
  match c.operand? `buffer with
  | some v => parseIdentVal v
  | none => throw "T.clear missing buffer"

def parseCopyStmt (s : Statement) : Except String (Value × Value) := do
  let c ← s.tileOp
  unless c.contract == `T.copy do throw "expected T.copy"
  match c.operand? `src, c.operand? `dst with
  | some src, some dst => .ok (src, dst)
  | _, _ => throw "T.copy missing src/dst"

def parseGemmStmt (s : Statement) : Except String (Name × Name × Name × Bool × Bool × Bool) := do
  let c ← s.tileOp
  unless c.contract == `T.gemm do throw "expected T.gemm"
  let a ← match c.operand? `A with | some v => parseIdentVal v | none => throw "T.gemm missing A"
  let b ← match c.operand? `B with | some v => parseIdentVal v | none => throw "T.gemm missing B"
  let d ← match c.operand? `C with | some v => parseIdentVal v | none => throw "T.gemm missing C"
  let transA ← parseBoolOpt false (c.operand? `transpose_A)
  let transB ← parseBoolOpt false (c.operand? `transpose_B)
  let clearAccum ← parseBoolOpt false (c.operand? `clear_accum)
  return (a, b, d, transA, transB, clearAccum)

def parseReduceSumStmt (s : Statement) : Except String (Name × Name × Nat × Bool) := do
  let c ← s.tileOp
  unless c.contract == `T.reduce_sum do throw "expected T.reduce_sum"
  let src ← match c.operand? `buffer with | some v => parseIdentVal v | none => throw "T.reduce_sum missing buffer"
  let dst ← match c.operand? `out with | some v => parseIdentVal v | none => throw "T.reduce_sum missing out"
  let dim ← parseNatOpt 0 (c.operand? `dim)
  let clear ← parseBoolOpt true (c.operand? `clear)
  return (src, dst, dim, clear)

/-! ## 2. Global memory helpers and slice descriptors -/

/-- Global memory address for buffer `name` at offset `off` on rank 0. -/
def addr (name : Name) (off : Nat := 0) : Addr :=
  ⟨.global 0, ⟨name.toString⟩, off⟩

/-- CTA-private fragment address for buffer `name` at offset `off`. -/
def fragAddr (cta : Cta) (name : Name) (off : Nat := 0) : Addr :=
  ⟨.fragment cta, ⟨name.toString⟩, off⟩

/-- CTA-private shared address for buffer `name` at offset `off`. -/
def sharedAddr (cta : Cta) (name : Name) (off : Nat := 0) : Addr :=
  ⟨.shared cta, ⟨name.toString⟩, off⟩

/-- Typed floating-point `MemCell` for storage dtype `d : LinearDType` holding real `v`. -/
def cellOf : LinearDType → ℝ → MemCell
  | .fp16, v => ⟨.fp16, some v⟩
  | .bf16, v => ⟨.bf16, some v⟩
  | .fp32, v => ⟨.fp32, some v⟩

/-- 2D global tile slice specification extracted from the quoted AST. -/
structure SliceSpec2D where
  buf : Name
  rows : Nat
  cols : Nat
  dtype : TileDType
  rowVar : Name
  rowBlk : Nat
  colVar : Name
  colBlk : Nat
  deriving DecidableEq, Repr

/-- 1D global tile slice specification extracted from the quoted AST. -/
structure SliceSpec1D where
  buf : Name
  len : Nat
  dtype : TileDType
  idxVar : Name
  idxBlk : Nat
  deriving DecidableEq, Repr

/-- Full global rank-2 tensor region corresponding to `s`. -/
def SliceSpec2D.globalRegion (s : SliceSpec2D) : Expr.Region :=
  { base := addr s.buf 0
    axes := denseAxes [s.rows, s.cols]
    dtype := s.dtype }

/-- Concrete 2D tile region at tile coordinates `(rowIdx, colIdx)`. -/
def SliceSpec2D.tileAt (s : SliceSpec2D) (rowIdx colIdx : Nat) : Expr.Region :=
  { base := addr s.buf (rowIdx * s.rowBlk * s.cols + colIdx * s.colBlk)
    axes := [⟨s.rowBlk, s.cols⟩, ⟨s.colBlk, 1⟩]
    dtype := s.dtype }

/-- Full global rank-1 tensor region corresponding to `s`. -/
def SliceSpec1D.globalRegion (s : SliceSpec1D) : Expr.Region :=
  { base := addr s.buf 0
    axes := denseAxes [s.len]
    dtype := s.dtype }

/-- Concrete 1D tile region at tile coordinate `idx`. -/
def SliceSpec1D.tileAt (s : SliceSpec1D) (idx : Nat) : Expr.Region :=
  { base := addr s.buf (idx * s.idxBlk)
    axes := [⟨s.idxBlk, 1⟩]
    dtype := s.dtype }

/-- Bridge theorem: `SliceSpec2D.tileAt` equals `Region.select` on the full global tensor
for the exact half-open slice parsed from the AST. -/
theorem SliceSpec2D.select_eq_tileAt (s : SliceSpec2D) {rowIdx colIdx : Nat}
    (hr : (rowIdx + 1) * s.rowBlk ≤ s.rows) (hc : (colIdx + 1) * s.colBlk ≤ s.cols) :
    s.globalRegion.select
      [.range (some (Int.ofNat (rowIdx * s.rowBlk))) (some (Int.ofNat ((rowIdx + 1) * s.rowBlk))),
       .range (some (Int.ofNat (colIdx * s.colBlk))) (some (Int.ofNat ((colIdx + 1) * s.colBlk)))] =
      .ok (s.tileAt rowIdx colIdx) := by
  have h1le : rowIdx * s.rowBlk ≤ (rowIdx + 1) * s.rowBlk :=
    Nat.mul_le_mul_right s.rowBlk (Nat.le_succ _)
  have h2le : colIdx * s.colBlk ≤ (colIdx + 1) * s.colBlk :=
    Nat.mul_le_mul_right s.colBlk (Nat.le_succ _)
  have h1i : ((rowIdx * s.rowBlk : Nat) : Int) ≤ (((rowIdx + 1) * s.rowBlk : Nat) : Int) := by
    exact_mod_cast h1le
  have h1u : (((rowIdx + 1) * s.rowBlk : Nat) : Int) ≤ (s.rows : Nat) := by exact_mod_cast hr
  have h2i : ((colIdx * s.colBlk : Nat) : Int) ≤ (((colIdx + 1) * s.colBlk : Nat) : Int) := by
    exact_mod_cast h2le
  have h2u : (((colIdx + 1) * s.colBlk : Nat) : Int) ≤ (s.cols : Nat) := by exact_mod_cast hc
  have h1' : ((((rowIdx + 1) * s.rowBlk : Nat) : Int) - ((rowIdx * s.rowBlk : Nat) : Int)).toNat =
      s.rowBlk := by
    have hmul : (rowIdx + 1) * s.rowBlk = rowIdx * s.rowBlk + s.rowBlk := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [hmul, Nat.cast_add]
    have hsub : ((rowIdx * s.rowBlk : Nat) : Int) + (s.rowBlk : Int) -
        ((rowIdx * s.rowBlk : Nat) : Int) = (s.rowBlk : Int) := by omega
    rw [hsub]; exact Int.toNat_natCast s.rowBlk
  have h2' : ((((colIdx + 1) * s.colBlk : Nat) : Int) - ((colIdx * s.colBlk : Nat) : Int)).toNat =
      s.colBlk := by
    have hmul : (colIdx + 1) * s.colBlk = colIdx * s.colBlk + s.colBlk := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [hmul, Nat.cast_add]
    have hsub : ((colIdx * s.colBlk : Nat) : Int) + (s.colBlk : Int) -
        ((colIdx * s.colBlk : Nat) : Int) = (s.colBlk : Int) := by omega
    rw [hsub]; exact Int.toNat_natCast s.colBlk
  simp only [SliceSpec2D.globalRegion, SliceSpec2D.tileAt, Region.select, denseAxes,
    List.prod_cons, List.prod_nil, Nat.mul_one, List.length_cons, List.length_nil,
    beq_self_eq_true, ↓reduceIte, List.zip_cons_cons, List.zip_nil_right,
    List.forIn_cons, List.forIn_nil, Option.getD_some, Int.ofNat_eq_natCast,
    Nat.cast_nonneg, h1i, h1u, h2i, h2u, h1', h2', decide_true, Bool.and_self,
    Int.toNat_natCast, Nat.zero_add, List.nil_append, List.cons_append,
    pure, Except.pure, bind, Except.bind, addr]

/-- Bridge theorem: `SliceSpec1D.tileAt` equals `Region.select` on the full global 1D tensor. -/
theorem SliceSpec1D.select_eq_tileAt (s : SliceSpec1D) {idx : Nat}
    (hi : (idx + 1) * s.idxBlk ≤ s.len) :
    s.globalRegion.select
      [.range (some (Int.ofNat (idx * s.idxBlk))) (some (Int.ofNat ((idx + 1) * s.idxBlk)))] =
      .ok (s.tileAt idx) := by
  have hle : idx * s.idxBlk ≤ (idx + 1) * s.idxBlk :=
    Nat.mul_le_mul_right s.idxBlk (Nat.le_succ _)
  have hi1 : ((idx * s.idxBlk : Nat) : Int) ≤ (((idx + 1) * s.idxBlk : Nat) : Int) := by
    exact_mod_cast hle
  have hu : (((idx + 1) * s.idxBlk : Nat) : Int) ≤ (s.len : Nat) := by exact_mod_cast hi
  have hdiff : ((((idx + 1) * s.idxBlk : Nat) : Int) - ((idx * s.idxBlk : Nat) : Int)).toNat =
      s.idxBlk := by
    have hmul : (idx + 1) * s.idxBlk = idx * s.idxBlk + s.idxBlk := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [hmul, Nat.cast_add]
    have hsub : ((idx * s.idxBlk : Nat) : Int) + (s.idxBlk : Int) -
        ((idx * s.idxBlk : Nat) : Int) = (s.idxBlk : Int) := by omega
    rw [hsub]; exact Int.toNat_natCast s.idxBlk
  simp only [SliceSpec1D.globalRegion, SliceSpec1D.tileAt, Region.select, denseAxes,
    List.prod_nil, Nat.mul_one, List.length_cons, List.length_nil,
    beq_self_eq_true, ↓reduceIte, List.zip_cons_cons, List.zip_nil_right,
    List.forIn_cons, List.forIn_nil, Option.getD_some, Int.ofNat_eq_natCast,
    Nat.cast_nonneg, hi1, hu, hdiff, decide_true, Bool.and_self,
    Int.toNat_natCast, Nat.zero_add, List.nil_append,
    pure, Except.pure, bind, Except.bind, addr]

/-! ## 3. Compiled AST plans (`CompiledGemmKernel`, `CompiledReduceKernel`) -/

/-- Complete compiled description of a pipelined `ss` GEMM kernel parsed directly from a
quoted `Program`. Every operand, slice, shape, dtype, `num_stages`, and transpose flag comes
directly from the AST. -/
structure CompiledGemmKernel where
  name : Name
  gridXVar : Name
  gridYVar : Name
  gridXTotal : Nat
  gridXBlk : Nat
  gridYTotal : Nat
  gridYBlk : Nat
  kVar : Name
  kTotal : Nat
  kBlk : Nat
  numStages : Nat
  aBuf : Name
  aShape : List Nat
  aDType : TileDType
  bBuf : Name
  bShape : List Nat
  bDType : TileDType
  cBuf : Name
  cShape : List Nat
  cDType : TileDType
  sliceA : SliceSpec2D
  sliceB : SliceSpec2D
  sliceC : SliceSpec2D
  transA : Bool
  transB : Bool
  clearAccum : Bool
  deriving DecidableEq, Repr

/-- Complete compiled description of a tiled `T.Serial` + `T.reduce_sum` reduction kernel
parsed directly from a quoted `Program`. -/
structure CompiledReduceKernel where
  name : Name
  gridXVar : Name
  gridXTotal : Nat
  gridXBlk : Nat
  kVar : Name
  kTotal : Nat
  kBlk : Nat
  srcSharedBuf : Name
  srcSharedShape : List Nat
  srcSharedDType : TileDType
  accFragBuf : Name
  accFragShape : List Nat
  accFragDType : TileDType
  sliceIn : SliceSpec2D
  sliceOut : SliceSpec1D
  reduceDim : Nat
  reduceClear : Bool
  deriving DecidableEq, Repr

private def lookupTensor2D (env : List (Name × Nat × Nat × TileDType)) (nm : Name) :
    Except String (Nat × Nat × TileDType) :=
  match env.lookup nm with
  | some info => .ok info
  | none => .error s!"undeclared global 2D tensor {nm}"

/-- Compile the direct procedure body of a pipelined `ss` GEMM kernel directly from its AST. -/
def compileGemmBody (proc : Procedure) : Except String CompiledGemmKernel :=
  match proc.body with
  | [sAnn1, sAnn2, sEmpty,
     .kernel [.pos gxArg, .pos gyArg, .keyword `threads (.integer 128)] [gxVar, gyVar]
       [sA, sB, sC, sClear,
        .loop [kVar] `T.Pipelined [.pos kArg, .keyword `num_stages (.integer numStages)]
          [sCopyA, sCopyB, sGemm],
        sEpi],
     .ret (.ident retNm)] => do
    let (in1, r1, c1, dt1) ← parseAnnotate2D sAnn1
    let (in2, r2, c2, dt2) ← parseAnnotate2D sAnn2
    let (outNm, rOut, cOut, dtOut) ← parseEmpty2D sEmpty
    if retNm != outNm then throw "return buffer mismatch"
    let tensors : List (Name × Nat × Nat × TileDType) :=
      [(in1, r1, c1, dt1), (in2, r2, c2, dt2), (outNm, rOut, cOut, dtOut)]
    let (gxTotal, gxBlk) ← parseCeilDivVal gxArg
    let (gyTotal, gyBlk) ← parseCeilDivVal gyArg
    let (kTotal, kBlk) ← parseCeilDivVal kArg
    let (aBuf, aShape, aDType) ← parseSharedAlloc sA
    let (bBuf, bShape, bDType) ← parseSharedAlloc sB
    let (cBuf, cShape, cDType) ← parseFragAlloc sC
    let clBuf ← parseClearStmt sClear
    if clBuf != cBuf then throw "T.clear buffer does not match accumulator fragment"
    let (srcA, dstA) ← parseCopyStmt sCopyA
    let dstANm ← parseIdentVal dstA
    if dstANm != aBuf then throw "first T.copy dst must be A_shared"
    let (aGlobal, aRV, aRB, aCV, aCB) ← parseTileSlice2DVal srcA
    let (aGR, aGC, aGDt) ← lookupTensor2D tensors aGlobal
    let (srcB, dstB) ← parseCopyStmt sCopyB
    let dstBNm ← parseIdentVal dstB
    if dstBNm != bBuf then throw "second T.copy dst must be B_shared"
    let (bGlobal, bRV, bRB, bCV, bCB) ← parseTileSlice2DVal srcB
    let (bGR, bGC, bGDt) ← lookupTensor2D tensors bGlobal
    let (gA, gB, gC, transA, transB, clearAccum) ← parseGemmStmt sGemm
    if !(gA == aBuf && gB == bBuf && gC == cBuf) then throw "T.gemm operands do not match buffers"
    let (epiSrc, epiDst) ← parseCopyStmt sEpi
    let epiSrcNm ← parseIdentVal epiSrc
    if epiSrcNm != cBuf then throw "epilogue T.copy src must be C_local"
    let (cGlobal, cRV, cRB, cCV, cCB) ← parseTileSlice2DVal epiDst
    if cGlobal != outNm then throw "epilogue T.copy dst must target output tensor"
    let (cGR, cGC, cGDt) ← lookupTensor2D tensors cGlobal
    pure {
      name := proc.name
      gridXVar := gxVar, gridYVar := gyVar
      gridXTotal := gxTotal, gridXBlk := gxBlk
      gridYTotal := gyTotal, gridYBlk := gyBlk
      kVar := kVar, kTotal := kTotal, kBlk := kBlk, numStages := numStages
      aBuf := aBuf, aShape := aShape, aDType := aDType
      bBuf := bBuf, bShape := bShape, bDType := bDType
      cBuf := cBuf, cShape := cShape, cDType := cDType
      sliceA := ⟨aGlobal, aGR, aGC, aGDt, aRV, aRB, aCV, aCB⟩
      sliceB := ⟨bGlobal, bGR, bGC, bGDt, bRV, bRB, bCV, bCB⟩
      sliceC := ⟨cGlobal, cGR, cGC, cGDt, cRV, cRB, cCV, cCB⟩
      transA := transA, transB := transB, clearAccum := clearAccum
    }
  | _ => .error "unexpected GEMM kernel AST structure"

/-- Deterministically compile a quoted TileLang pipelined `ss` GEMM `Program` into a
`CompiledGemmKernel`. Rejects programs with fast math enabled or failing admission. -/
def compileGemmProgram (p : Program) : Except String CompiledGemmKernel :=
  if p.mode != .tileLang then .error "expected TileLang mode"
  else if p.fastMath != some false then .error "TL_ENABLE_FAST_MATH must be False"
  else if !p.accepted then .error "program rejected by TileLang frontend admission"
  else match p.definition with
    | .direct f => compileGemmBody f
    | .factory _ _ _ _ => .error "expected direct @tilelang.jit kernel"

/-- Compile the direct procedure body of a tiled `T.Serial` + `T.reduce_sum` reduction kernel. -/
def compileReduceBody (proc : Procedure) : Except String CompiledReduceKernel :=
  match proc.body with
  | [sAnn, sEmpty,
     .kernel [.pos gxArg, .keyword `threads (.integer 128)] [gxVar]
       [sSh, sFr, sClear,
        .loop [kVar] `T.Serial [.pos kArg] [sCopyIn, sRed],
        sEpi],
     .ret (.ident retNm)] => do
    let (inNm, inR, inC, inDt) ← parseAnnotate2D sAnn
    let (outNm, outLen, outDt) ← parseEmpty1D sEmpty
    if retNm != outNm then throw "return buffer mismatch"
    let (gxTotal, gxBlk) ← parseCeilDivVal gxArg
    let (kTotal, kBlk) ← parseCeilDivVal kArg
    let (shBuf, shShape, shDType) ← parseSharedAlloc sSh
    let (frBuf, frShape, frDType) ← parseFragAlloc sFr
    let clBuf ← parseClearStmt sClear
    if clBuf != frBuf then throw "T.clear buffer does not match accumulator fragment"
    let (srcIn, dstIn) ← parseCopyStmt sCopyIn
    let dstInNm ← parseIdentVal dstIn
    if dstInNm != shBuf then throw "loop T.copy dst must be shared tile"
    let (inGlobal, inRV, inRB, inCV, inCB) ← parseTileSlice2DVal srcIn
    if inGlobal != inNm then throw "loop T.copy src must reference input tensor"
    let (rSrc, rDst, rDim, rClear) ← parseReduceSumStmt sRed
    if !(rSrc == shBuf && rDst == frBuf) then throw "T.reduce_sum operands do not match buffers"
    let (epiSrc, epiDst) ← parseCopyStmt sEpi
    let epiSrcNm ← parseIdentVal epiSrc
    if epiSrcNm != frBuf then throw "epilogue T.copy src must be accumulator fragment"
    let (outGlobal, outV, outB) ← parseTileSlice1DVal epiDst
    if outGlobal != outNm then throw "epilogue T.copy dst must target output tensor"
    pure {
      name := proc.name
      gridXVar := gxVar, gridXTotal := gxTotal, gridXBlk := gxBlk
      kVar := kVar, kTotal := kTotal, kBlk := kBlk
      srcSharedBuf := shBuf, srcSharedShape := shShape, srcSharedDType := shDType
      accFragBuf := frBuf, accFragShape := frShape, accFragDType := frDType
      sliceIn := ⟨inGlobal, inR, inC, inDt, inRV, inRB, inCV, inCB⟩
      sliceOut := ⟨outGlobal, outLen, outDt, outV, outB⟩
      reduceDim := rDim, reduceClear := rClear
    }
  | _ => .error "unexpected reduction kernel AST structure"

/-- Deterministically compile a quoted TileLang tiled reduction `Program` into a
`CompiledReduceKernel`. Rejects programs with fast math enabled or failing admission. -/
def compileReduceProgram (p : Program) : Except String CompiledReduceKernel :=
  if p.mode != .tileLang then .error "expected TileLang mode"
  else if p.fastMath != some false then .error "TL_ENABLE_FAST_MATH must be False"
  else if !p.accepted then .error "program rejected by TileLang frontend admission"
  else match p.definition with
    | .direct f => compileReduceBody f
    | .factory _ _ _ _ => .error "expected direct @tilelang.jit kernel"

/-! ## 4. AST-driven execution through signed A5 contracts -/

noncomputable section

/-- Evaluate a tile-coordinate variable name (`bx`, `by`, or loop variable) in `plan`. -/
def CompiledGemmKernel.evalCoord (plan : CompiledGemmKernel) (bx by_ kt : Nat) (v : Name) : Nat :=
  if v == plan.gridXVar then bx
  else if v == plan.gridYVar then by_
  else kt

/-- Convert a shape-compatible `CompiledGemmKernel` directly into an `EraseGemm.GemmTileConfig`
for CTA `(bx, by_)`. Returns `none` when the AST's allocated `A_shared`/`B_shared` shapes are
incompatible with its `transA`/`transB` flags (e.g., `linear_bwd_dx_wrong_trans` on non-square
tiles `block_N ≠ block_K`). -/
def CompiledGemmKernel.toGemmTileConfig? (plan : CompiledGemmKernel) (bx by_ : Nat) :
    Option GemmTileConfig :=
  match plan.cShape with
  | [cM, cN] =>
    let expA := if plan.transA then [plan.kBlk, cM] else [cM, plan.kBlk]
    let expB := if plan.transB then [cN, plan.kBlk] else [plan.kBlk, cN]
    if plan.aShape == expA && plan.bShape == expB && plan.aDType == plan.bDType &&
        plan.clearAccum == false then
      some {
        cta := ⟨0, [bx, by_]⟩
        blockM := cM
        blockN := cN
        blockK := plan.kBlk
        inputDType := plan.aDType
        accumDType := plan.cDType
        transA := plan.transA
        transB := plan.transB
        tileA := fun kt =>
          plan.sliceA.tileAt
            (plan.evalCoord bx by_ kt plan.sliceA.rowVar)
            (plan.evalCoord bx by_ kt plan.sliceA.colVar)
        tileB := fun kt =>
          plan.sliceB.tileAt
            (plan.evalCoord bx by_ kt plan.sliceB.rowVar)
            (plan.evalCoord bx by_ kt plan.sliceB.colVar)
        accumName := ⟨plan.cBuf.toString⟩
        tileC :=
          plan.sliceC.tileAt
            (plan.evalCoord bx by_ 0 plan.sliceC.rowVar)
            (plan.evalCoord bx by_ 0 plan.sliceC.colVar)
        tileA_global := fun _ => rfl
        tileB_global := fun _ => rfl
        tileC_global := rfl
      }
    else none
  | _ => none

/-- Execute one CTA `(bx, by_)` of a compiled GEMM kernel through signed A5 contracts:
- When the AST's allocated shared shapes match its transpose flags, runs `cfg.runPipelinedKernel`
  (signed A5.5 `clearContract`, unsigned `#102` `EraseGemm` pipelining over signed A5.2
  `copyContract` and signed A5.3 `gemmContract supportConservative`, and epilogue `copyContract`).
- When the AST's shared shapes disagree with its transpose flags (e.g. non-square
  `linear_bwd_dx_wrong_trans`), runs the exact AST buffer shapes through `clearContract`,
  `copyContract`, and `gemmContract supportConservative`, where `gemmContract` itself rejects
  with `none` (`gemmDims? = none`). -/
def runCompiledGemmCta (R : RoundingModel) (plan : CompiledGemmKernel) (bx by_ : Nat)
    (σ : DistState) : Option DistState :=
  match plan.toGemmTileConfig? bx by_ with
  | some cfg =>
    cfg.runPipelinedKernel R supportConservative
      (Params.ceilDiv plan.kTotal plan.kBlk) plan.numStages σ
  | none =>
    let cta : Cta := ⟨0, [bx, by_]⟩
    let sA : Expr.Region :=
      { base := sharedAddr cta plan.aBuf 0, axes := denseAxes plan.aShape, dtype := plan.aDType }
    let sB : Expr.Region :=
      { base := sharedAddr cta plan.bBuf 0, axes := denseAxes plan.bShape, dtype := plan.bDType }
    let rC : Expr.Region :=
      { base := fragAddr cta plan.cBuf 0, axes := denseAxes plan.cShape, dtype := plan.cDType }
    let s₁ := (clearContract (.cta cta) rC).run σ
    let s₂ := (List.range (Params.ceilDiv plan.kTotal plan.kBlk)).foldl
      (fun acc kt =>
        let tA := plan.sliceA.tileAt
          (plan.evalCoord bx by_ kt plan.sliceA.rowVar)
          (plan.evalCoord bx by_ kt plan.sliceA.colVar)
        let tB := plan.sliceB.tileAt
          (plan.evalCoord bx by_ kt plan.sliceB.rowVar)
          (plan.evalCoord bx by_ kt plan.sliceB.colVar)
        let a₁ := runContractOpt (copyContract R (.cta cta) tA sA) acc
        let a₂ := runContractOpt (copyContract R (.cta cta) tB sB) a₁
        runContractOpt (gemmContract supportConservative (.cta cta) sA sB rC
          sA.extents sB.extents rC.extents plan.transA plan.transB plan.clearAccum) a₂)
      s₁
    let tC := plan.sliceC.tileAt
      (plan.evalCoord bx by_ 0 plan.sliceC.rowVar)
      (plan.evalCoord bx by_ 0 plan.sliceC.colVar)
    runContractOpt (copyContract R (.cta cta) rC tC) s₂

/-- Execute one CTA `(bx, by_)` directly from a quoted TileLang GEMM `Program`. -/
def runGemmProgramCta (R : RoundingModel) (p : Program) (bx by_ : Nat) (σ : DistState) :
    Option DistState :=
  match compileGemmProgram p with
  | .ok plan => runCompiledGemmCta R plan bx by_ σ
  | .error _ => none

/-- Execute an arbitrary CTA schedule `sched` directly from a quoted TileLang GEMM `Program`. -/
def runGemmProgramGrid (R : RoundingModel) (p : Program) (sched : List (Nat × Nat))
    (σ : DistState) : Option DistState :=
  sched.foldl (fun acc (bx, by_) => acc.bind (runGemmProgramCta R p bx by_)) (some σ)

/-- Execute one CTA `bx` of a compiled reduction kernel directly through signed A5 contracts
(`clearContract`, `T.Serial` loop of `copyContract` + `reduceContract .sum`, and epilogue
`copyContract`). -/
def runCompiledReduceCta (R : RoundingModel) (plan : CompiledReduceKernel) (bx : Nat)
    (σ : DistState) : Option DistState :=
  let cta : Cta := ⟨0, [bx]⟩
  let sh : Expr.Region :=
    { base := sharedAddr cta plan.srcSharedBuf 0
      axes := denseAxes plan.srcSharedShape
      dtype := plan.srcSharedDType }
  let fr : Expr.Region :=
    { base := fragAddr cta plan.accFragBuf 0
      axes := denseAxes plan.accFragShape
      dtype := plan.accFragDType }
  let s₁ := (clearContract (.cta cta) fr).run σ
  let s₂ := (List.range (Params.ceilDiv plan.kTotal plan.kBlk)).foldl
    (fun acc kt =>
      let rIdx := if plan.sliceIn.rowVar == plan.gridXVar then bx else kt
      let cIdx := if plan.sliceIn.colVar == plan.gridXVar then bx else kt
      let tIn := plan.sliceIn.tileAt rIdx cIdx
      let a₁ := runContractOpt (copyContract R (.cta cta) tIn sh) acc
      runContractOpt (reduceContract .sum (.cta cta) sh fr plan.reduceDim plan.reduceClear) a₁)
    s₁
  let tOut := plan.sliceOut.tileAt bx
  runContractOpt (copyContract R (.cta cta) fr tOut) s₂

/-- Execute one CTA `bx` directly from a quoted TileLang reduction `Program`. -/
def runReduceProgramCta (R : RoundingModel) (p : Program) (bx : Nat) (σ : DistState) :
    Option DistState :=
  match compileReduceProgram p with
  | .ok plan => runCompiledReduceCta R plan bx σ
  | .error _ => none

/-- Execute an arbitrary 1D CTA schedule `sched` directly from a quoted TileLang reduction `Program`. -/
def runReduceProgramGrid (R : RoundingModel) (p : Program) (sched : List Nat) (σ : DistState) :
    Option DistState :=
  sched.foldl (fun acc bx => acc.bind (runReduceProgramCta R p bx)) (some σ)

end

/-! ## 5. Exact parametric compilation theorems for all quoted kernels -/

def expectedDxPlan (m n k blockM blockN blockK numStages : Nat) (d : LinearDType)
    (transB : Bool := false) : CompiledGemmKernel :=
  { name := if transB then `linear_bwd_dx_wrong_trans else `linear_bwd_dx
    gridXVar := `bx, gridYVar := `by
    gridXTotal := k, gridXBlk := blockK
    gridYTotal := m, gridYBlk := blockM
    kVar := `ko, kTotal := n, kBlk := blockN, numStages := numStages
    aBuf := `A_shared, aShape := [blockM, blockN], aDType := d.toTileDType
    bBuf := `B_shared, bShape := [blockN, blockK], bDType := d.toTileDType
    cBuf := `C_local, cShape := [blockM, blockK], cDType := .fp32
    sliceA := ⟨`dY, m, n, d.toTileDType, `by, blockM, `ko, blockN⟩
    sliceB := ⟨`W, n, k, d.toTileDType, `ko, blockN, `bx, blockK⟩
    sliceC := ⟨`dX, m, k, d.toTileDType, `by, blockM, `bx, blockK⟩
    transA := false, transB := transB, clearAccum := false }

def expectedDwPlan (m n k blockM blockN blockK numStages : Nat) (d : LinearDType)
    (transA : Bool := true) : CompiledGemmKernel :=
  { name := `linear_bwd_dw
    gridXVar := `bx, gridYVar := `by
    gridXTotal := k, gridXBlk := blockK
    gridYTotal := n, gridYBlk := blockN
    kVar := `km, kTotal := m, kBlk := blockM, numStages := numStages
    aBuf := `A_shared, aShape := [blockM, blockN], aDType := d.toTileDType
    bBuf := `B_shared, bShape := [blockM, blockK], bDType := d.toTileDType
    cBuf := `C_local, cShape := [blockN, blockK], cDType := .fp32
    sliceA := ⟨`dY, m, n, d.toTileDType, `km, blockM, `by, blockN⟩
    sliceB := ⟨`X, m, k, d.toTileDType, `km, blockM, `bx, blockK⟩
    sliceC := ⟨`dW, n, k, d.toTileDType, `by, blockN, `bx, blockK⟩
    transA := transA, transB := false, clearAccum := false }

def expectedDbPlan (m n blockM blockN : Nat) (d : LinearDType)
    (clearFlag : Bool := false) : CompiledReduceKernel :=
  { name := `linear_bwd_db
    gridXVar := `bx, gridXTotal := n, gridXBlk := blockN
    kVar := `km, kTotal := m, kBlk := blockM
    srcSharedBuf := `dY_shared, srcSharedShape := [blockM, blockN], srcSharedDType := d.toTileDType
    accFragBuf := `db_local, accFragShape := [blockN], accFragDType := .fp32
    sliceIn := ⟨`dY, m, n, d.toTileDType, `km, blockM, `bx, blockN⟩
    sliceOut := ⟨`dB, n, d.toTileDType, `bx, blockN⟩
    reduceDim := 0, reduceClear := clearFlag }

private theorem parseAnnotate2D_eq (nm : Name) (a b : Nat) (d : LinearDType) :
    parseAnnotate2D (.annotate nm (.list [.integer a, .integer b]) d.toValue) =
      .ok (nm, a, b, d.toTileDType) := by
  cases d <;> rfl

private theorem parseEmpty2D_eq (nm : Name) (a b : Nat) (d : LinearDType) :
    parseEmpty2D (.assign (.variable nm)
      (.call `T.empty [.pos (.list [.integer a, .integer b]), .pos d.toValue])) =
      .ok (nm, a, b, d.toTileDType) := by
  cases d <;> rfl

private theorem parseEmpty1D_eq (nm : Name) (a : Nat) (d : LinearDType) :
    parseEmpty1D (.assign (.variable nm)
      (.call `T.empty [.pos (.list [.integer a]), .pos d.toValue])) =
      .ok (nm, a, d.toTileDType) := by
  cases d <;> rfl

private theorem parseSharedAlloc2_eq (nm : Name) (a b : Nat) (d : LinearDType) :
    parseSharedAlloc (.assign (.variable nm)
      (.call `T.alloc_shared [.pos (.list [.integer a, .integer b]), .pos d.toValue])) =
      .ok (nm, [a, b], d.toTileDType) := by
  cases d <;> rfl

private theorem parseFragAlloc2_fp32_eq (nm : Name) (a b : Nat) :
    parseFragAlloc (.assign (.variable nm)
      (.call `T.alloc_fragment [.pos (.list [.integer a, .integer b]), .pos (.ident `T.float32)])) =
      .ok (nm, [a, b], .fp32) := rfl

private theorem parseFragAlloc1_fp32_eq (nm : Name) (a : Nat) :
    parseFragAlloc (.assign (.variable nm)
      (.call `T.alloc_fragment [.pos (.list [.integer a]), .pos (.ident `T.float32)])) =
      .ok (nm, [a], .fp32) := rfl

private theorem parseCeilDivVal_eq (a b : Nat) :
    parseCeilDivVal (.call `T.ceildiv [.pos (.integer a), .pos (.integer b)]) = .ok (a, b) := rfl

private theorem parseIdentVal_eq (nm : Name) :
    parseIdentVal (.ident nm) = .ok nm := rfl

private theorem parseTileSlice2DVal_eq (buf v1 : Name) (b1 : Nat) (v2 : Name) (b2 : Nat) :
    parseTileSlice2DVal (tileSlice2D buf v1 b1 v2 b2) = .ok (buf, v1, b1, v2, b2) := by
  simp [parseTileSlice2DVal, tileSlice2D, parseTileSliceAxis, bind, Except.bind, pure, Except.pure]

private theorem parseTileSlice1DVal_eq (buf v : Name) (b : Nat) :
    parseTileSlice1DVal (tileSlice1D buf v b) = .ok (buf, v, b) := by
  simp [parseTileSlice1DVal, tileSlice1D, parseTileSliceAxis, bind, Except.bind, pure, Except.pure]

private theorem tileOp_copy (src dst : Value) :
    Statement.tileOp (.invoke `T.copy [.pos src, .pos dst]) =
      .ok ⟨`T.copy, [(`src, some src), (`dst, some dst)]⟩ := by
  with_unfolding_all rfl

private theorem tileOp_clear (nm : Name) :
    Statement.tileOp (.invoke `T.clear [.pos (.ident nm)]) =
      .ok ⟨`T.clear, [(`buffer, some (.ident nm))]⟩ := by
  with_unfolding_all rfl

private theorem parseCopyStmt_eq (src dst : Value) :
    parseCopyStmt (.invoke `T.copy [.pos src, .pos dst]) = .ok (src, dst) := by
  simp only [parseCopyStmt, tileOp_copy, TileOpCall.operand?, List.lookup,
    show (`dst == `src) = false by decide, beq_self_eq_true, Option.join,
    bind, Except.bind, pure, Except.pure, ↓reduceIte]
  rfl

private theorem parseClearStmt_eq (nm : Name) :
    parseClearStmt (.invoke `T.clear [.pos (.ident nm)]) = .ok nm := by
  simp only [parseClearStmt, tileOp_clear, TileOpCall.operand?, List.lookup,
    beq_self_eq_true, Option.join, parseIdentVal,
    bind, Except.bind, pure, Except.pure, ↓reduceIte]
  rfl

private theorem parseGemmStmt_none :
    parseGemmStmt (.invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)]) =
      .ok (`A_shared, `B_shared, `C_local, false, false, false) := by
  with_unfolding_all rfl

private theorem parseGemmStmt_transB :
    parseGemmStmt (.invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local),
        .keyword `transpose_B (.boolean true)]) =
      .ok (`A_shared, `B_shared, `C_local, false, true, false) := by
  with_unfolding_all rfl

private theorem parseGemmStmt_transA :
    parseGemmStmt (.invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local),
        .keyword `transpose_A (.boolean true)]) =
      .ok (`A_shared, `B_shared, `C_local, true, false, false) := by
  with_unfolding_all rfl

private theorem parseReduceSumStmt_db (clearFlag : Bool) :
    parseReduceSumStmt (.invoke `T.reduce_sum
        [.pos (.ident `dY_shared), .pos (.ident `db_local),
         .keyword `dim (.integer 0), .keyword `clear (.boolean clearFlag)]) =
      .ok (`dY_shared, `db_local, 0, clearFlag) := by
  cases clearFlag <;> with_unfolding_all rfl

private theorem compileGemmProgram_of_direct (p : Program) (f : Procedure)
    (hm : p.mode = .tileLang) (hf : p.fastMath = some false)
    (ha : p.accepted = true) (hd : p.definition = .direct f) :
    compileGemmProgram p = compileGemmBody f := by
  unfold compileGemmProgram
  rw [hm, hf, ha, hd]
  rfl

private theorem compileReduceProgram_of_direct (p : Program) (f : Procedure)
    (hm : p.mode = .tileLang) (hf : p.fastMath = some false)
    (ha : p.accepted = true) (hd : p.definition = .direct f) :
    compileReduceProgram p = compileReduceBody f := by
  unfold compileReduceProgram
  rw [hm, hf, ha, hd]
  rfl

theorem compile_dxKernel_eq (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    compileGemmProgram (dxKernel m n k blockM blockN blockK numStages d) =
      .ok (expectedDxPlan m n k blockM blockN blockK numStages d false) := by
  rw [compileGemmProgram_of_direct _ _ rfl (dxKernel_fastMath _ _ _ _ _ _ _ _)
    (dxKernel_accepted _ _ _ _ _ _ _ _) rfl]
  simp only [compileGemmBody, dxBody, dxLoopBody, expectedDxPlan,
    parseAnnotate2D_eq, parseEmpty2D_eq, parseCeilDivVal_eq,
    parseSharedAlloc2_eq, parseFragAlloc2_fp32_eq, parseClearStmt_eq, parseCopyStmt_eq,
    parseGemmStmt_none, parseIdentVal_eq, parseTileSlice2DVal_eq,
    lookupTensor2D, List.lookup, bne,
    show (`W == `dY) = false by decide, show (`dX == `dY) = false by decide,
    show (`dX == `W) = false by decide,
    bind, Except.bind, pure, Except.pure,
    beq_self_eq_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.and_self]

theorem compile_dxWrongTransKernel_eq (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    compileGemmProgram (dxWrongTransKernel m n k blockM blockN blockK numStages d) =
      .ok (expectedDxPlan m n k blockM blockN blockK numStages d true) := by
  rw [compileGemmProgram_of_direct _ _ rfl (dxWrongTransKernel_fastMath _ _ _ _ _ _ _ _)
    (dxWrongTransKernel_accepted _ _ _ _ _ _ _ _) rfl]
  simp only [compileGemmBody, dxBody, dxLoopBody, expectedDxPlan,
    parseAnnotate2D_eq, parseEmpty2D_eq, parseCeilDivVal_eq,
    parseSharedAlloc2_eq, parseFragAlloc2_fp32_eq, parseClearStmt_eq, parseCopyStmt_eq,
    parseGemmStmt_transB, parseIdentVal_eq, parseTileSlice2DVal_eq,
    lookupTensor2D, List.lookup, bne,
    show (`W == `dY) = false by decide, show (`dX == `dY) = false by decide,
    show (`dX == `W) = false by decide,
    bind, Except.bind, pure, Except.pure,
    beq_self_eq_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.and_self]

theorem compile_dwKernel_eq (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    compileGemmProgram (dwKernel m n k blockM blockN blockK numStages d) =
      .ok (expectedDwPlan m n k blockM blockN blockK numStages d true) := by
  rw [compileGemmProgram_of_direct _ _ rfl (dwKernel_fastMath _ _ _ _ _ _ _ _)
    (dwKernel_accepted _ _ _ _ _ _ _ _) rfl]
  simp only [compileGemmBody, dwBody, dwLoopBody, expectedDwPlan,
    parseAnnotate2D_eq, parseEmpty2D_eq, parseCeilDivVal_eq,
    parseSharedAlloc2_eq, parseFragAlloc2_fp32_eq, parseClearStmt_eq, parseCopyStmt_eq,
    parseGemmStmt_transA, parseIdentVal_eq, parseTileSlice2DVal_eq,
    lookupTensor2D, List.lookup, bne,
    show (`X == `dY) = false by decide, show (`dW == `dY) = false by decide,
    show (`dW == `X) = false by decide,
    bind, Except.bind, pure, Except.pure,
    beq_self_eq_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.and_self]

theorem compile_dwNoTransKernel_eq (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    compileGemmProgram (dwNoTransKernel m n k blockM blockN blockK numStages d) =
      .ok (expectedDwPlan m n k blockM blockN blockK numStages d false) := by
  have hfm : (dwNoTransKernel m n k blockM blockN blockK numStages d).fastMath = some false := by
    cases d <;> with_unfolding_all rfl
  rw [compileGemmProgram_of_direct _ _ rfl hfm (dwNoTransKernel_accepted _ _ _ _ _ _ _ _) rfl]
  simp only [compileGemmBody, dwBody, dwLoopBody, expectedDwPlan,
    parseAnnotate2D_eq, parseEmpty2D_eq, parseCeilDivVal_eq,
    parseSharedAlloc2_eq, parseFragAlloc2_fp32_eq, parseClearStmt_eq, parseCopyStmt_eq,
    parseGemmStmt_none, parseIdentVal_eq, parseTileSlice2DVal_eq,
    lookupTensor2D, List.lookup, bne,
    show (`X == `dY) = false by decide, show (`dW == `dY) = false by decide,
    show (`dW == `X) = false by decide,
    bind, Except.bind, pure, Except.pure,
    beq_self_eq_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.and_self]

theorem compile_dbKernel_eq (m n blockM blockN : Nat) (d : LinearDType) :
    compileReduceProgram (dbKernel m n blockM blockN d) =
      .ok (expectedDbPlan m n blockM blockN d false) := by
  rw [compileReduceProgram_of_direct _ _ rfl (dbKernel_fastMath _ _ _ _ _)
    (dbKernel_accepted _ _ _ _ _) rfl]
  simp only [compileReduceBody, dbBody, dbLoopBody, expectedDbPlan,
    parseAnnotate2D_eq, parseEmpty1D_eq, parseCeilDivVal_eq,
    parseSharedAlloc2_eq, parseFragAlloc1_fp32_eq, parseClearStmt_eq, parseCopyStmt_eq,
    parseReduceSumStmt_db, parseIdentVal_eq, parseTileSlice2DVal_eq, parseTileSlice1DVal_eq,
    bne, bind, Except.bind, pure, Except.pure,
    beq_self_eq_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.and_self]

theorem compile_dbClearTrueKernel_eq (m n blockM blockN : Nat) (d : LinearDType) :
    compileReduceProgram (dbClearTrueKernel m n blockM blockN d) =
      .ok (expectedDbPlan m n blockM blockN d true) := by
  have hfm : (dbClearTrueKernel m n blockM blockN d).fastMath = some false := by
    cases d <;> with_unfolding_all rfl
  rw [compileReduceProgram_of_direct _ _ rfl hfm (dbClearTrueKernel_accepted _ _ _ _ _) rfl]
  simp only [compileReduceBody, dbBody, dbLoopBody, expectedDbPlan,
    parseAnnotate2D_eq, parseEmpty1D_eq, parseCeilDivVal_eq,
    parseSharedAlloc2_eq, parseFragAlloc1_fp32_eq, parseClearStmt_eq, parseCopyStmt_eq,
    parseReduceSumStmt_db, parseIdentVal_eq, parseTileSlice2DVal_eq, parseTileSlice1DVal_eq,
    bne, bind, Except.bind, pure, Except.pure,
    beq_self_eq_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.and_self]

/-! ## 6. Live AST-mutation controls and A5.3/A5.5 builder bridges -/

/-- Negative control: enabling `TL_ENABLE_FAST_MATH: True` is rejected by `compileGemmProgram`
and `compileReduceProgram`. -/
theorem compileGemmProgram_rejects_fastMath (p : Program) (h : p.fastMath ≠ some false) :
    (compileGemmProgram p).isOk = false := by
  unfold compileGemmProgram
  by_cases hm : (p.mode != .tileLang) = true
  · rw [if_pos hm]; rfl
  · have hne : (p.fastMath != some false) = true := by
      simp only [bne, Bool.not_eq_true']
      cases hf : (p.fastMath == some false) with
      | false => rfl
      | true => exact absurd (beq_iff_eq.1 hf) h
    rw [if_neg hm, if_pos hne]; rfl

theorem compileReduceProgram_rejects_fastMath (p : Program) (h : p.fastMath ≠ some false) :
    (compileReduceProgram p).isOk = false := by
  unfold compileReduceProgram
  by_cases hm : (p.mode != .tileLang) = true
  · rw [if_pos hm]; rfl
  · have hne : (p.fastMath != some false) = true := by
      simp only [bne, Bool.not_eq_true']
      cases hf : (p.fastMath == some false) with
      | false => rfl
      | true => exact absurd (beq_iff_eq.1 hf) h
    rw [if_neg hm, if_pos hne]; rfl

/-- Live AST-mutation control: `dxWrongTransKernel` compiles to a strictly different plan than
`dxKernel` (`transB = true ≠ false`). -/
theorem compile_dxWrongTrans_ne_dx (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    compileGemmProgram (dxWrongTransKernel m n k blockM blockN blockK numStages d) ≠
      compileGemmProgram (dxKernel m n k blockM blockN blockK numStages d) := by
  rw [compile_dxWrongTransKernel_eq, compile_dxKernel_eq]
  intro h
  injection h with h'
  exact Bool.noConfusion (congrArg CompiledGemmKernel.transB h')

/-- Live AST-mutation control: dropping `transpose_A=True` from `dwKernel` (`dwNoTransKernel`)
compiles to a strictly different plan (`transA = false ≠ true`). -/
theorem compile_dwNoTrans_ne_dw (m n k blockM blockN blockK numStages : Nat) (d : LinearDType) :
    compileGemmProgram (dwNoTransKernel m n k blockM blockN blockK numStages d) ≠
      compileGemmProgram (dwKernel m n k blockM blockN blockK numStages d) := by
  rw [compile_dwNoTransKernel_eq, compile_dwKernel_eq]
  intro h
  injection h with h'
  exact Bool.noConfusion (congrArg CompiledGemmKernel.transA h')

/-- Live AST-mutation control: flipping `clear=False` to `clear=True` in `dbKernel`
(`dbClearTrueKernel`) compiles to a strictly different plan (`reduceClear = true ≠ false`). -/
theorem compile_dbClearTrue_ne_db (m n blockM blockN : Nat) (d : LinearDType) :
    compileReduceProgram (dbClearTrueKernel m n blockM blockN d) ≠
      compileReduceProgram (dbKernel m n blockM blockN d) := by
  rw [compile_dbClearTrueKernel_eq, compile_dbKernel_eq]
  intro h
  injection h with h'
  exact Bool.noConfusion (congrArg CompiledReduceKernel.reduceClear h')

/-- A5.3 `gemmBuilder` bridge: building the elaborated `expectedDxGemmCall transB` produces
the exact `gemmContract supportConservative` with `transA = false` and `transB`. -/
theorem ast_gemmBuilder_dx_eq (cta : Cta) (sA sB rC : Expr.Region) (transB : Bool) :
    let names : List (Name × Scalar) :=
      [(`A_shared, .region sA), (`B_shared, .region sB), (`C_local, .region rC)]
    gemmBuilder supportConservative (.cta cta) names (expectedDxGemmCall transB) =
      .ok (gemmContract supportConservative (.cta cta) sA sB rC
        sA.extents sB.extents rC.extents false transB false) := by
  intro names
  cases transB <;>
    refine gemmBuilder_ok (gemmOperand_ident rfl) (gemmOperand_ident rfl) (gemmOperand_ident rfl)
      rfl rfl rfl rfl

/-- A5.3 `gemmBuilder` bridge: building the elaborated `expectedDwGemmCall` produces the exact
`gemmContract supportConservative` with `transA = true` and `transB = false`. -/
theorem ast_gemmBuilder_dw_eq (cta : Cta) (sA sB rC : Expr.Region) :
    let names : List (Name × Scalar) :=
      [(`A_shared, .region sA), (`B_shared, .region sB), (`C_local, .region rC)]
    gemmBuilder supportConservative (.cta cta) names expectedDwGemmCall =
      .ok (gemmContract supportConservative (.cta cta) sA sB rC
        sA.extents sB.extents rC.extents true false false) := by
  intro names
  refine gemmBuilder_ok (gemmOperand_ident rfl) (gemmOperand_ident rfl) (gemmOperand_ident rfl)
    rfl rfl rfl rfl

/-- A5.5 `reduceBuilder` bridge: building the elaborated `expectedDbReduceCall` produces the exact
`reduceContract .sum` with `dim = 0` and `clear = false`. -/
theorem ast_reduceBuilder_db_eq (cta : Cta) (sh fr : Expr.Region) :
    let names : List (Name × Scalar) :=
      [(`dY_shared, .region sh), (`db_local, .region fr)]
    reduceBuilder .sum (.cta cta) names expectedDbReduceCall =
      .ok (reduceContract .sum (.cta cta) sh fr 0 false) := by
  intro names
  simp [reduceBuilder, expectedDbReduceCall, TileOpCall.operand?, bind, Except.bind, pure, Except.pure]
  with_unfolding_all rfl

#axiomsClean SliceSpec2D.select_eq_tileAt
#axiomsClean SliceSpec1D.select_eq_tileAt
#axiomsClean compile_dxKernel_eq
#axiomsClean compile_dxWrongTransKernel_eq
#axiomsClean compile_dwKernel_eq
#axiomsClean compile_dwNoTransKernel_eq
#axiomsClean compile_dbKernel_eq
#axiomsClean compile_dbClearTrueKernel_eq
#axiomsClean compileGemmProgram_rejects_fastMath
#axiomsClean compileReduceProgram_rejects_fastMath
#axiomsClean compile_dxWrongTrans_ne_dx
#axiomsClean compile_dwNoTrans_ne_dw
#axiomsClean compile_dbClearTrue_ne_db
#axiomsClean ast_gemmBuilder_dx_eq
#axiomsClean ast_gemmBuilder_dw_eq
#axiomsClean ast_reduceBuilder_db_eq

end VeriTile.Bench.NanoGPT.Linear.TileLang.Backward
