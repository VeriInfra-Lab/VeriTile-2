/- VeriTile Lean interpreter reference producer for V3.1, V3.7, and V3.8 (#2234).

Executes the actual VeriTile sequential interpreter (`VeriTile.Interp`) on reflected
kernels with `#axiomsClean` `.toReal_mirror` adequacy proofs and `VeriTile.Interp.TensorIO`
binary `.tensor` I/O:

- **V3.1 (`bench/equiv/softmax_fusion/Kernels.lean`):** reflects verbatim `maxKernel`,
  `expKernel`, `sumKernel`, `divKernel`, and `fusedKernel` via `reflect_kernel` and runs the
  four-pass pipeline through `VeriTile.Interp.Run.runBinary64Files` (`Binary64.algebra`),
  with the intermediate `eReg` tensor serialized at its declared `.fp16` storage boundary
  (`fp16 := .rne`).
- **V3.7 (`bench/dist/tutorials/T07/Proofs/GemmSegment.lean`):** reflects `t07K17TileKernel`,
  whose inner K-tile body is definitionally equal to K17's verbatim source slice
  `[GemmSegment.readA, GemmSegment.readB, GemmSegment.contractStmt]` (proved via
  `GemmSegment.source_loads`, `GemmSegment.source_contract`, and `GemmSegment.source_store`),
  and runs it per rank on the AllGather-assembled `A` and per-rank `B[r]` through
  `VeriTile.Interp.Run.runBinary64Files` (`Binary64.algebra`, `fp16 := .rne`).
- **V3.8 (`tests/lean/dist/Tutorial0408InterpCompare.lean`):** reuses the reflected
  `t08K19TileKernel.mirror` (`VeriTile.Bench.T08.ProducerMath.sourceMath`) and verbatim
  reflected `t08K21.mirror` (`VeriTile.Bench.T08.K21.addContinuous`) through
  `VeriTile.Interp.Run.runBinary64Files` and `VeriTile.Interp.Run.runGrid Binary64.algebra`,
  serializing K19 and each 4-rank ring hop at the `bf16` storage boundary and replicating
  each logical `(1, 2)` output across its physical `128 × 256` tile into `bf16[128, 512]`. -/
import Lean.Data.Json
import VeriTile.Interp.Reflect
import VeriTile.Interp.Carrier.Float
import VeriTile.Interp.Carrier.FPValue
import VeriTile.Interp.Run.Grid
import VeriTile.Interp.Run.TensorIO
import VeriTile.Interp.Run.FileProgram
import VeriTile.Meta.StatementAudit
import bench.equiv.softmax_fusion.Kernels
import bench.dist.tutorials.T07.Proofs.GemmSegment
import tests.lean.dist.Tutorial0408InterpCompare

namespace VeriTile.Tests.Equiv.V3InterpReferences
open VeriTile VeriTile.Triton VeriTile.Triton.FP
open VeriTile.Interp VeriTile.Interp.Run VeriTile.Interp.Binary64
open VeriTile.Tests.Tutorial0408InterpCompare

/-! ## 1. V3.1 (`softmax_fusion`) verbatim reflected Triton kernels -/

/-- Wrapper of verbatim `VeriTile.Bench.Equiv.SoftmaxFusion.maxKernel` for reflection. -/
def v31Max (B : Nat) : ComputeKernel :=
  VeriTile.Bench.Equiv.SoftmaxFusion.maxKernel "xReg" "mReg" B

/-- Wrapper of verbatim `VeriTile.Bench.Equiv.SoftmaxFusion.expKernel` for reflection. -/
def v31Exp (B : Nat) : ComputeKernel :=
  VeriTile.Bench.Equiv.SoftmaxFusion.expKernel "xReg" "mReg" "eReg" B

/-- Wrapper of verbatim `VeriTile.Bench.Equiv.SoftmaxFusion.sumKernel` for reflection. -/
def v31Sum (B : Nat) : ComputeKernel :=
  VeriTile.Bench.Equiv.SoftmaxFusion.sumKernel "eReg" "sReg" B

/-- Wrapper of verbatim `VeriTile.Bench.Equiv.SoftmaxFusion.divKernel` for reflection. -/
def v31Div (B : Nat) : ComputeKernel :=
  VeriTile.Bench.Equiv.SoftmaxFusion.divKernel "eReg" "sReg" "yReg" B

/-- Wrapper of verbatim `VeriTile.Bench.Equiv.SoftmaxFusion.fusedKernel` for reflection. -/
def v31Fused (B : Nat) : ComputeKernel :=
  VeriTile.Bench.Equiv.SoftmaxFusion.fusedKernel "xReg" "yReg" B

reflect_kernel v31Max
reflect_kernel v31Exp
reflect_kernel v31Sum
reflect_kernel v31Div
reflect_kernel v31Fused

#axiomsClean v31Max.toReal_mirror
#axiomsClean v31Exp.toReal_mirror
#axiomsClean v31Sum.toReal_mirror
#axiomsClean v31Div.toReal_mirror
#axiomsClean v31Fused.toReal_mirror

-- Admission checks: V3.1 uses `.fp16` storage/casts and `libdevice.exp`, outside the
-- `sourceRoundedAdmits` and `FPValue.admits` fragments; execution uses `Binary64.algebra`.
#guard !Binary64.sourceRoundedAdmits (v31Exp.mirror 256)
#guard !Binary64.sourceRoundedAdmits (v31Sum.mirror 256)
#guard !Binary64.sourceRoundedAdmits (v31Div.mirror 256)
#guard !Binary64.sourceRoundedAdmits (v31Fused.mirror 256)
#guard !FPValue.admits .fp32 (v31Exp.mirror 256)
#guard !FPValue.admits .fp32 (v31Fused.mirror 256)

/-- Execute the 4-pass reflected V3.1 Triton kernels (`maxKernel` -> `expKernel` -> `sumKernel` ->
`divKernel`) through `VeriTile.Interp.Run.runBinary64Files` (`Binary64.algebra`), serializing
the intermediate `eReg` tensor at its declared `.fp16` storage boundary (`fp16 := .rne`). -/
def runV31FourPass (xTensor : Tensor) : Except String Tensor := do
  unless xTensor.dtype == .fp32 do
    throw s!"V3.1 expects fp32 xReg, got {repr xTensor.dtype}"
  let [rows, cols] := xTensor.shape
    | throw s!"V3.1 expects 2D xReg, got {xTensor.shape}"
  let [mTensor] ← runBinary64Files [rows] (v31Max.mirror cols)
    [("xReg", xTensor)] [⟨"mReg", .fp32, [rows], none⟩]
    | throw "V3.1 maxKernel returned unexpected output count"
  let [eTensor] ← runBinary64Files [rows] (v31Exp.mirror cols)
    [("xReg", xTensor), ("mReg", mTensor)] [⟨"eReg", .fp16, [rows, cols], none⟩] (fp16 := .rne)
    | throw "V3.1 expKernel returned unexpected output count"
  let [sTensor] ← runBinary64Files [rows] (v31Sum.mirror cols)
    [("eReg", eTensor)] [⟨"sReg", .fp32, [rows], none⟩]
    | throw "V3.1 sumKernel returned unexpected output count"
  let [yTensor] ← runBinary64Files [rows] (v31Div.mirror cols)
    [("eReg", eTensor), ("sReg", sTensor)] [⟨"yReg", .fp32, [rows, cols], none⟩]
    | throw "V3.1 divKernel returned unexpected output count"
  return yTensor

/-- Execute the single-pass reflected V3.1 `fusedKernel` through `runBinary64Files`.
Because `Binary64.algebra.cast` is identity, register-resident `.to(tl.float16)` in
`fusedKernel` does not quantize `e` to FP16, unlike the four-pass `eReg` FP16 buffer. -/
def runV31Fused (xTensor : Tensor) : Except String Tensor := do
  unless xTensor.dtype == .fp32 do
    throw s!"V3.1 expects fp32 xReg, got {repr xTensor.dtype}"
  let [rows, cols] := xTensor.shape
    | throw s!"V3.1 expects 2D xReg, got {xTensor.shape}"
  let [yTensor] ← runBinary64Files [rows] (v31Fused.mirror cols)
    [("xReg", xTensor)] [⟨"yReg", .fp32, [rows, cols], none⟩]
    | throw "V3.1 fusedKernel returned unexpected output count"
  return yTensor

/-! ## 2. V3.7 (`T07 K17` GEMM) reflected kernel linked to `GemmSegment` -/

/-- Lifted `ComputeStmt` twin of `VeriTile.Bench.T07.GemmSegment.readA` (lifting the
`ifThenElse` to `ComputeStmt` so `VeriTile.Interp.Step.step` executes the branch directly
while lowering identically to `GemmSegment.readA`). -/
def t07ReadA (bm bk : Nat) : ComputeStmt :=
  .ifThenElse (.ref .bool [] "tile_ready")
    [.alg (.assign .fp16 [bm, bk] "a" (VeriTile.Bench.T07.GemmSegment.loadAt [bm, bk] "a_desc" "offs_am"))]
    [.alg (.assign .fp16 [bm, bk] "a" (.full [bm, bk] (.castFloat .real .fp16 (.const 0))))]

theorem t07ReadA_toAlgorithm (bm bk : Nat) :
    (t07ReadA bm bk).toAlgorithm? = .ok (VeriTile.Bench.T07.GemmSegment.readA bm bk) := rfl

#axiomsClean t07ReadA_toAlgorithm

/-- T07 K17 GEMM tile kernel executing the exact 3 statements of
`VeriTile.Bench.T07.GemmSegment.{readA, readB, contractStmt}` across `cdiv(K, BLOCK_K)` tiles,
followed by K17's FP16 epilogue cast and descriptor store (`GemmSegment.source_store`). -/
def t07K17TileKernel (m n k bm bn bk : Nat) : ComputeKernel :=
  let kTiles := (k + bk - 1) / bk
  let descA : ComputeStmt := .alg (.assign .blockPtr [bm, bk] "a_desc"
    (@Op.makeBlockPtr .fp16 (.cast ("a_ptr" : RegionName)) 0 [m, k] [bm, bk] [k, 1] [0, 0]))
  let descB : ComputeStmt := .alg (.assign .blockPtr [bn, bk] "b_desc"
    (@Op.makeBlockPtr .fp16 (.cast ("b_ptr" : RegionName)) 0 [n, k] [bn, bk] [k, 1] [0, 0]))
  let descC : ComputeStmt := .alg (.assign .blockPtr [bm, bn] "c_desc"
    (@Op.makeBlockPtr .fp16 (.cast ("c_ptr" : RegionName)) 0 [m, n] [bm, bn] [n, 1] [0, 0]))
  let initAcc : ComputeStmt := .alg (.assign .real [bm, bn] "accumulator" (.full [bm, bn] (.const 0)))
  let setReady : ComputeStmt := .alg (.assign .bool [] "tile_ready" (.constBool Bool.true))
  let setOffsAm : ComputeStmt := .alg (.assign .int [] "offs_am"
    (.mul .int .nil (.castNatToInt (.programId 0)) (.castNatToInt (.constNat bm))))
  let setOffsBn : ComputeStmt := .alg (.assign .int [] "offs_bn"
    (.mul .int .nil (.castNatToInt (.programId 1)) (.castNatToInt (.constNat bn))))
  let setOffsK : ComputeStmt := .alg (.assign .int [] "offs_k"
    (.mul .int .nil (.castNatToInt (.ref .nat [] "ki")) (.castNatToInt (.constNat bk))))
  let kLoop : ComputeStmt := .forLoop "ki" kTiles
    [setOffsK,
     t07ReadA bm bk,
     .alg (VeriTile.Bench.T07.GemmSegment.readB bn bk),
     .alg (VeriTile.Bench.T07.GemmSegment.contractStmt bm bn bk)]
  let castC : ComputeStmt := .alg (.assign .fp16 [bm, bn] "c"
    (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [bm, bn] "accumulator"))))
  let storeC : ComputeStmt := .alg (.store .fp16 [bm, bn]
    (.blockPtr (VeriTile.Bench.T07.GemmSegment.descAt [bm, bn] "c_desc" "offs_am" "offs_bn") [0, 1])
    (.ref .fp16 [bm, bn] "c") .none)
  .mk ["a_ptr", "b_ptr"] ["c_ptr"]
    [descA, descB, descC, initAcc, setReady, setOffsAm, setOffsBn, kLoop, castC, storeC]

theorem t07K17_inner_eq_sourceLoads (a b c ready comm : RegionName)
    (m n k rank world bm bn bk group sms value localSize : Nat) (fits : sms < 2^31) :
    [VeriTile.Bench.T07.GemmSegment.readA bm bk,
     VeriTile.Bench.T07.GemmSegment.readB bn bk,
     VeriTile.Bench.T07.GemmSegment.contractStmt bm bn bk] =
    ((VeriTile.Bench.T07.GemmSegment.iteration
      (VeriTile.Bench.T07.repairedConsumer a b c ready comm m n k rank world bm bn bk
        group sms value localSize fits)).drop 1).take 3 :=
  (VeriTile.Bench.T07.GemmSegment.source_loads a b c ready comm m n k rank world bm bn bk
    group sms value localSize fits).symm

theorem t07K17_contract_eq_sourceContract (a b c ready comm : RegionName)
    (m n k rank world bm bn bk group sms value localSize : Nat) (fits : sms < 2^31) :
    some (VeriTile.Bench.T07.GemmSegment.contractStmt bm bn bk) =
    (VeriTile.Bench.T07.GemmSegment.iteration
      (VeriTile.Bench.T07.repairedConsumer a b c ready comm m n k rank world bm bn bk
        group sms value localSize fits))[3]? :=
  (VeriTile.Bench.T07.GemmSegment.source_contract a b c ready comm m n k rank world bm bn bk
    group sms value localSize fits).symm

theorem t07K17_store_eq_sourceStore (a b c ready comm : RegionName)
    (m n k rank world bm bn bk group sms value localSize : Nat) (fits : sms < 2^31) :
    some (Stmt.store .fp16 [bm, bn]
      (.blockPtr (VeriTile.Bench.T07.GemmSegment.descAt [bm, bn] "c_desc" "offs_am" "offs_bn") [0, 1])
      (.ref .fp16 [bm, bn] "c") .none) =
    (match (VeriTile.Bench.T07.GemmSegment.iteration
      (VeriTile.Bench.T07.repairedConsumer a b c ready comm m n k rank world bm bn bk
        group sms value localSize fits))[4]? with
     | some (Stmt.ifThen _ body) => body[1]?
     | _ => none) :=
  (VeriTile.Bench.T07.GemmSegment.source_store a b c ready comm m n k rank world bm bn bk
    group sms value localSize fits).symm

#axiomsClean t07K17_inner_eq_sourceLoads
#axiomsClean t07K17_contract_eq_sourceContract
#axiomsClean t07K17_store_eq_sourceStore

reflect_kernel t07K17TileKernel

#axiomsClean t07K17TileKernel.toReal_mirror

#guard !Binary64.sourceRoundedAdmits (t07K17TileKernel.mirror 256 128 64 128 128 64)
#guard !FPValue.admits .fp32 (t07K17TileKernel.mirror 256 128 64 128 128 64)

/-- Execute V3.7 (`ag_gemm_overlap`) through `VeriTile.Interp.Run.runBinary64Files` on
reflected `t07K17TileKernel.mirror`: concatenates per-rank `A` shards into the AllGather
matrix `[ranks * rows, K]` and computes `C[r] : fp16[ranks * rows, N_per_rank]` per rank. -/
def runV37 (aTensor bTensor : Tensor) (bm bn bk : Nat) : Except String (Array Tensor) := do
  unless aTensor.dtype == .fp16 && bTensor.dtype == .fp16 do
    throw s!"V3.7 expects fp16 inputs, got A={repr aTensor.dtype}, B={repr bTensor.dtype}"
  let [ranks, rows, k] := aTensor.shape
    | throw s!"V3.7 expects 3D A, got {aTensor.shape}"
  let [bRanks, nPerRank, bkIn] := bTensor.shape
    | throw s!"V3.7 expects 3D B, got {bTensor.shape}"
  unless ranks == bRanks && k == bkIn do
    throw s!"V3.7 input shape mismatch: A={aTensor.shape}, B={bTensor.shape}"
  let m := ranks * rows
  let agTensor : Tensor := ⟨.fp16, [m, k], aTensor.data⟩
  let grid := [(m + bm - 1) / bm, (nPerRank + bn - 1) / bn]
  let bRankBytes := nPerRank * k * DType.fp16.width
  let mut out : Array Tensor := Array.mkEmpty ranks
  for r in [:ranks] do
    let bSlice : Tensor :=
      ⟨.fp16, [nPerRank, k], bTensor.data.extract (r * bRankBytes) ((r + 1) * bRankBytes)⟩
    let [cTensor] ← runBinary64Files grid (t07K17TileKernel.mirror m nPerRank k bm bn bk)
      [("a_ptr", agTensor), ("b_ptr", bSlice)]
      [⟨"c_ptr", .fp16, [m, nPerRank], none⟩] (fp16 := .rne)
      | throw "V3.7 T07 K17 returned unexpected output count"
    out := out.push cTensor
  return out

/-! ## 3. V3.8 (`gemm_rs_overlap`) reusing reflected `t08K19TileKernel` and `t08K21` -/

private def readU16LE (bytes : ByteArray) (idx : Nat) : Nat :=
  let lo := bytes.get! (2 * idx)
  let hi := bytes.get! (2 * idx + 1)
  lo.toNat ||| (hi.toNat <<< 8)

private def pushU16LE (bytes : ByteArray) (word : Nat) : ByteArray :=
  (bytes.push (word &&& 0xFF).toUInt8).push ((word >>> 8) &&& 0xFF).toUInt8

/-- Transpose a 2-byte-element row-major `[rows, cols]` slice starting at byte offset `base`
into `[cols, rows]` without interpreting element bits. -/
private def transposeU16Slice (bytes : ByteArray) (base rows cols : Nat) : ByteArray := Id.run do
  let mut out := ByteArray.emptyWithCapacity (rows * cols * 2)
  for c in [:cols] do
    for r in [:rows] do
      let off := base + (r * cols + c) * 2
      out := (out.push (bytes.get! off)).push (bytes.get! (off + 1))
  return out

/-- Replicate a 2-element BF16 logical row `[w0, w1]` into a physical `[blockM, 2 * blockN]`
BF16 tensor where column `0` spans `blockN` columns and column `1` spans `blockN` columns. -/
private def replicateV38Tile (w0 w1 blockM blockN : Nat) : Tensor := Id.run do
  let mut row := ByteArray.emptyWithCapacity (2 * blockN * 2)
  for _ in [:blockN] do
    row := pushU16LE row w0
  for _ in [:blockN] do
    row := pushU16LE row w1
  let mut fullBytes := ByteArray.emptyWithCapacity (blockM * row.size)
  for _ in [:blockM] do
    fullBytes := fullBytes ++ row
  return ⟨.bf16, [blockM, 2 * blockN], fullBytes⟩

/-- Execute V3.8 (`gemm_rs_overlap`) through `VeriTile.Interp`:
1. Runs reflected `t08K19TileKernel.mirror` (`ProducerMath.sourceMath`) per rank via
   `runBinary64Files` (`Binary64.algebra`) on logical `[4, K]` × `[2, K]` BF16 slices,
   serializing each rank's `[4, 2]` K19 output at its `.bf16` storage boundary.
2. Runs verbatim reflected `t08K21.mirror 2` (`VeriTile.Bench.T08.K21.addContinuous`) via
   `Tutorial0408InterpCompare.runT08K21` (`runGrid Binary64.algebra`) across the 4-rank
   ring in exact arrival order `(s+3)%4 -> (s+2)%4 -> (s+1)%4 -> s`, serializing to BF16
   at each ring hop.
3. Replicates each rank's logical `(1, 2)` output across its physical `blockM × blockN`
   (`128 × 256`) tiles into `bf16[blockM, 2 * blockN]`. -/
def runV38 (aTensor bTensor : Tensor) (blockM blockN blockK : Nat) : Except String (Array Tensor) := do
  unless aTensor.dtype == .bf16 && bTensor.dtype == .bf16 do
    throw s!"V3.8 expects bf16 inputs, got A={repr aTensor.dtype}, B={repr bTensor.dtype}"
  let [ranks, segs, k] := aTensor.shape
    | throw s!"V3.8 expects 3D A, got {aTensor.shape}"
  let [bRanks, bkIn, logicalCols] := bTensor.shape
    | throw s!"V3.8 expects 3D B, got {bTensor.shape}"
  unless ranks == 4 && segs == 4 && bRanks == 4 && bkIn == k && logicalCols == 2 do
    throw s!"V3.8 expects A=[4,4,K], B=[4,K,2], got A={aTensor.shape}, B={bTensor.shape}"
  -- Stage 1: K19 per rank through `runBinary64Files` on reflected `t08K19TileKernel.mirror`.
  let aRankBytes := segs * k * DType.bf16.width
  let bRankBytes := k * logicalCols * DType.bf16.width
  let mut gemmByRank : Array Tensor := Array.mkEmpty ranks
  for r in [:ranks] do
    let aSlice : Tensor :=
      ⟨.bf16, [segs, k], aTensor.data.extract (r * aRankBytes) ((r + 1) * aRankBytes)⟩
    let bTransposed : Tensor :=
      ⟨.bf16, [logicalCols, k], transposeU16Slice bTensor.data (r * bRankBytes) k logicalCols⟩
    let [cTensor] ← runBinary64Files [segs, logicalCols]
      (t08K19TileKernel.mirror segs logicalCols k 1 1 blockK)
      [("a_ptr", aSlice), ("b_ptr", bTransposed)]
      [⟨"c_ptr", .bf16, [segs, logicalCols], none⟩]
      | throw "V3.8 T08 K19 returned unexpected output count"
    gemmByRank := gemmByRank.push cTensor
  -- Stage 2: 4-rank ring reduction via reflected `t08K21.mirror 2` (`addContinuous`).
  let emptyTensor : Tensor := ⟨.bf16, [0], ByteArray.empty⟩
  let readSeg (r s : Nat) : Array Nat :=
    let t := gemmByRank.getD r emptyTensor
    #[readU16LE t.data (s * 2), readU16LE t.data (s * 2 + 1)]
  let mut out : Array Tensor := Array.mkEmpty ranks
  for owner in [:ranks] do
    let order := [(owner + 3) % ranks, (owner + 2) % ranks, (owner + 1) % ranks, owner]
    let mut acc := readSeg order[0]! owner
    for src in order.tail do
      let localSeg := readSeg src owner
      acc ← runT08K21 (localSeg.map decodeBF16) (acc.map decodeBF16) 2
    -- Stage 3: replicate logical (1, 2) output into physical [blockM, 2 * blockN].
    out := out.push (replicateV38Tile acc[0]! acc[1]! blockM blockN)
  return out

/-! ## 4. Compile-time self-checks (`#guard`) -/

private def packU32List (ws : List Nat) : ByteArray := Id.run do
  let mut b := ByteArray.emptyWithCapacity (ws.length * 4)
  for w in ws do
    for j in [:4] do
      b := b.push ((w >>> (8 * j)) &&& 0xFF).toUInt8
  return b

private def packU16List (ws : List Nat) : ByteArray := Id.run do
  let mut b := ByteArray.emptyWithCapacity (ws.length * 2)
  for w in ws do
    b := pushU16LE b w
  return b

-- V3.1 self-check: uniform row `[0, 0, 0, 0]` has exact FP16 `exp(0) = 1.0`, so four-pass
-- and fused agree bit-for-bit (`0.25 = 0x3e800000`); non-uniform row `[1, 0, -1, -2]`
-- exercises the FP16 round-trip on `eReg` in four-pass vs unrounded `cast` in fused.
#guard
  let uniform : Tensor := ⟨.fp32, [1, 4], packU32List [0, 0, 0, 0]⟩
  let expected : Tensor := ⟨.fp32, [1, 4], packU32List [0x3e800000, 0x3e800000, 0x3e800000, 0x3e800000]⟩
  runV31FourPass uniform == .ok expected && runV31Fused uniform == .ok expected

#guard
  let x : Tensor := ⟨.fp32, [1, 4], packU32List [0x3f800000, 0x00000000, 0xbf800000, 0xc0000000]⟩
  match runV31FourPass x, runV31Fused x with
  | .ok y4, .ok yf => y4.shape == [1, 4] && yf.shape == [1, 4] && y4.data != yf.data
  | _, _ => Bool.false

-- V3.7 self-check: 2 ranks, rows=1, N_per_rank=2, K=2.
-- A = [[[1, 2]], [[3, -1]]], B = [[[1, 0.5], [2, 1]], [[0.5, 1], [-1, 2]]]
-- C[0] = [[2, 4], [2.5, 5]], C[1] = [[2.5, 3], [0.5, -5]].
#guard
  let a : Tensor := ⟨.fp16, [2, 1, 2], packU16List [0x3c00, 0x4000, 0x4200, 0xbc00]⟩
  let b : Tensor := ⟨.fp16, [2, 2, 2], packU16List [0x3c00, 0x3800, 0x4000, 0x3c00, 0x3800, 0x3c00, 0xbc00, 0x4000]⟩
  let exp0 : Tensor := ⟨.fp16, [2, 2], packU16List [0x4000, 0x4400, 0x4100, 0x4500]⟩
  let exp1 : Tensor := ⟨.fp16, [2, 2], packU16List [0x4100, 0x4200, 0x3800, 0xc500]⟩
  runV37 a b 2 2 2 == .ok #[exp0, exp1]

-- V3.8 self-check: verifies non-associative 4-rank ring order `(s+3)%4 -> (s+2)%4 -> (s+1)%4 -> s`
-- with K19 (`t08K19TileKernel.mirror`) + K21 (`t08K21.mirror 2`) and tile replication (`2 × 2`).
-- Per-rank col 0 values: [0.5, 0.5, -256.0, 256.0] (K = 1, A = all 1.0):
--   owner 0 order 3->2->1->0: 256 + (-256) = 0; 0 + 0.5 = 0.5; 0.5 + 0.5 = 1.0 (0x3f80).
--   owner 2 order 1->0->3->2: 0.5 + 0.5 = 1.0; bf16(256 + 1) = 256; 256 + (-256) = 0.0 (0x0000).
#guard
  let a : Tensor := ⟨.bf16, [4, 4, 1], packU16List (List.replicate 16 0x3f80)⟩
  let b : Tensor := ⟨.bf16, [4, 1, 2], packU16List [0x3f00, 0, 0x3f00, 0, 0xc380, 0, 0x4380, 0]⟩
  match runV38 a b 2 2 64 with
  | .ok outs =>
    if h : outs.size = 4 then
      readU16LE (outs[0]'(by omega)).data 0 == 0x3f80 &&
      readU16LE (outs[0]'(by omega)).data 1 == 0x3f80 &&
      readU16LE (outs[2]'(by omega)).data 0 == 0x0000 &&
      readU16LE (outs[2]'(by omega)).data 2 == 0x0000
    else Bool.false
  | .error _ => Bool.false

/-! ## 5. JSON-driven CLI entrypoint using `TensorIO` -/

private def parseDType (s : String) : Except String DType :=
  match s with
  | "fp32" => .ok .fp32
  | "fp16" => .ok .fp16
  | "bf16" => .ok .bf16
  | "fp64" => .ok .fp64
  | "int32" => .ok .int32
  | "int64" => .ok .int64
  | _ => .error s!"unsupported dtype {s}"

private def jsonGetStr (j : Lean.Json) (k : String) : Except String String :=
  j.getObjVal? k >>= (·.getStr?)

private def jsonGetNat (j : Lean.Json) (k : String) : Except String Nat :=
  j.getObjVal? k >>= (·.getNat?)

private def jsonGetNatList (j : Lean.Json) (k : String) : Except String (List Nat) := do
  let arr ← (← j.getObjVal? k).getArr?
  let vals ← arr.mapM (·.getNat?)
  return vals.toList

private def checkNoSentinel (t : Tensor) (sentinel? : Option String) : Except String Unit := do
  let mark ← sentinelBytes t.dtype sentinel?
  let w := t.dtype.width
  let n := elementCount t.shape
  for i in [:n] do
    let mut eq := Bool.true
    for j in [:w] do
      if t.data.get! (i * w + j) != mark.get! j then
        eq := Bool.false
    if eq then
      throw s!"output contains sentinel pattern at element {i}"

private def readVerifiedInput (spec : Lean.Json) : IO Tensor := do
  let path ← IO.ofExcept (jsonGetStr spec "path")
  let dtypeStr ← IO.ofExcept (jsonGetStr spec "dtype")
  let dtype ← IO.ofExcept (parseDType dtypeStr)
  let shape ← IO.ofExcept (jsonGetNatList spec "shape")
  let digest ← IO.ofExcept (jsonGetStr spec "sha256")
  Tensor.read path (some digest) (some (dtype, shape))

private def writeVerifiedOutput (outSpec : Lean.Json) (t : Tensor) : IO (String × String) := do
  let rel ← IO.ofExcept (jsonGetStr outSpec "relpath")
  let pathStr ← IO.ofExcept (jsonGetStr outSpec "path")
  let dtypeStr ← IO.ofExcept (jsonGetStr outSpec "dtype")
  let dtype ← IO.ofExcept (parseDType dtypeStr)
  let shape ← IO.ofExcept (jsonGetNatList outSpec "shape")
  let sentinel? : Option String := match outSpec.getObjVal? "sentinel" with
    | .ok (.str s) => some s
    | _ => none
  unless t.dtype == dtype && t.shape == shape do
    throw <| IO.userError s!"{rel}: produced {repr t.dtype} {t.shape}, expected {repr dtype} {shape}"
  IO.ofExcept ((checkNoSentinel t sentinel?).mapError fun e => s!"{rel}: {e}")
  let fp : System.FilePath := pathStr
  if let some parent := fp.parent then
    IO.FS.createDirAll parent
  let digest ← Tensor.write fp t
  return (rel, digest)

/-- CLI entrypoint: `v3-interp-refs <spec.json> [digests_out.json]`.
Reads every pinned input `.tensor` via `VeriTile.Interp.Tensor.read` (re-verifying SHA-256,
dtype, and shape), runs the reflected VeriTile kernels through `VeriTile.Interp`, checks
output shapes/dtypes/sentinels, writes every `.tensor` via `VeriTile.Interp.Tensor.write`,
and prints a JSON object with `{producer, count, digests}` to stdout. -/
def runCli (args : List String) : IO UInt32 := do
  let (specPath, digestsOut?) ← match args with
    | [s] => pure (s, none)
    | [s, d] => pure (s, some d)
    | _ => do
      IO.eprintln "usage: v3-interp-refs <spec.json> [digests_out.json]"
      return 2
  let text ← IO.FS.readFile specPath
  let root ← IO.ofExcept (Lean.Json.parse text)
  let cases ← IO.ofExcept ((← IO.ofExcept (root.getObjVal? "cases")).getArr?)
  let mut digests : Array (String × Lean.Json) := #[]
  for c in cases do
    let cid ← IO.ofExcept (jsonGetStr c "id")
    let pair ← IO.ofExcept (jsonGetStr c "pair")
    let inputs ← IO.ofExcept (c.getObjVal? "inputs")
    let launch ← IO.ofExcept (c.getObjVal? "launch")
    let outSpecs ← IO.ofExcept ((← IO.ofExcept (c.getObjVal? "outputs")).getArr?)
    let produced : Array Tensor ← match pair with
      | "V3.1" => do
        let xSpec ← IO.ofExcept (inputs.getObjVal? "xReg")
        let xTen ← readVerifiedInput xSpec
        let yTen ← IO.ofExcept ((runV31FourPass xTen).mapError fun e => s!"{cid}: {e}")
        pure #[yTen]
      | "V3.7" => do
        let aSpec ← IO.ofExcept (inputs.getObjVal? "A")
        let bSpec ← IO.ofExcept (inputs.getObjVal? "B")
        let aTen ← readVerifiedInput aSpec
        let bTen ← readVerifiedInput bSpec
        let bm ← IO.ofExcept (jsonGetNat launch "BLOCK_M")
        let bn ← IO.ofExcept (jsonGetNat launch "BLOCK_N")
        let bk ← IO.ofExcept (jsonGetNat launch "BLOCK_K")
        IO.ofExcept ((runV37 aTen bTen bm bn bk).mapError fun e => s!"{cid}: {e}")
      | "V3.8" => do
        let aSpec ← IO.ofExcept (inputs.getObjVal? "A")
        let bSpec ← IO.ofExcept (inputs.getObjVal? "B")
        let aTen ← readVerifiedInput aSpec
        let bTen ← readVerifiedInput bSpec
        let bm ← IO.ofExcept (jsonGetNat launch "BLOCK_M")
        let bn ← IO.ofExcept (jsonGetNat launch "BLOCK_N")
        let bk ← IO.ofExcept (jsonGetNat launch "BLOCK_K")
        IO.ofExcept ((runV38 aTen bTen bm bn bk).mapError fun e => s!"{cid}: {e}")
      | _ => throw <| IO.userError s!"{cid}: unsupported V3 pair {pair}"
    unless produced.size == outSpecs.size do
      throw <| IO.userError s!"{cid}: produced {produced.size} tensors, spec expects {outSpecs.size}"
    for h : i in [:produced.size] do
      let (rel, digest) ← writeVerifiedOutput outSpecs[i]! produced[i]
      digests := digests.push (rel, Lean.Json.str digest)
  let digestsObj := Lean.Json.mkObj digests.toList
  if let some dPath := digestsOut? then
    let fp : System.FilePath := dPath
    if let some parent := fp.parent then
      IO.FS.createDirAll parent
    IO.FS.writeFile fp (digestsObj.pretty ++ "\n")
  let payload := Lean.Json.mkObj [
    ("producer", Lean.Json.str "VeriTile.Interp (v3-interp-refs, reflected kernels, Binary64.algebra)"),
    ("count", Lean.toJson digests.size),
    ("digests", digestsObj)
  ]
  IO.println payload.pretty
  return 0

end VeriTile.Tests.Equiv.V3InterpReferences
