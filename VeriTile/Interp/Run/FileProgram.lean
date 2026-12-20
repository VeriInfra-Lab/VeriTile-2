import VeriTile.Interp.Run.Main
import VeriTile.Interp.Carrier.Float
import VeriTile.Triton.Float.BitValue

/-! Typed file storage for host Float execution. FP32, FP64, FP16 and BF16 inputs decode exactly into binary64.
Integer file input ports (int8, int32, int64, uint8) preserve their values; a signed port the kernel loads as
`nat` must hold only non-negative values. Bool inputs decode as `bool`. Input cell tags are derived from the
mirror's load dtypes (or verified against an explicit FP32 tag choice) so a dtype-tag mismatch fails loudly
instead of silently reading `Cell.read`'s default.
Encoding checks the output dtype and shape independently of the arithmetic algebra. Integer outputs
and the default FP16 path require representable values. A registration can select direct binary64-to-FP16
rounding at file output (#1430). An output
port that is also an input tensor is in place: each cell the kernel leaves unwritten keeps the input bytes. -/
namespace VeriTile.Interp.Run
open VeriTile.Triton

structure Port where
  name : RegionName
  dtype : DType
  shape : List Nat
  /-- A dense logical matrix may live in a padded physical row. -/
  rowStride : Option Nat := none

private def Port.offset (port : Port) (logical : Nat) : Nat :=
  match port.rowStride, port.shape with
  | some stride, [_,cols] => logical / cols * stride + logical % cols
  | _, _ => logical

private def Port.contains (port : Port) (physical : Nat) : Bool :=
  match port.rowStride, port.shape with
  | some stride, [rows,cols] => physical / stride < rows && physical % stride < cols
  | _, _ => physical < elementCount port.shape

def checkInput (t : Tensor) (dtype : DType) (shape : List Nat) : Except String Unit := do
  unless t.dtype == dtype && t.shape == shape do
    throw s!"expected {repr dtype} {shape}, received {repr t.dtype} {t.shape}"

/-- Runtime source FP32 scalars enter the reflected rational parameter at
their represented value, including when the decimal is not exactly binary32. -/
def fp32Setting (settings : Settings) (key : String) : Except String ℚ := do
  let rounded := FP.round .fp32 .ieeeValue (← setting settings.scalars key)
  let some q := rounded.toRat? | throw s!"{key} is outside the finite FP32 range"
  return q

#guard fp32Setting { scalars := [("v", 1/10)] } "v" == .ok (13421773 / 134217728)

private def readBits (t : Tensor) (i : Nat) : Nat :=
  let w := t.dtype.width
  (t.data.extract (i*w) ((i+1)*w)).data.foldr (fun b n => 256*n + b.toNat) 0

private def signedBits (bits width : Nat) : Int :=
  if bits < 2 ^ (width - 1) then Int.ofNat bits else Int.ofNat bits - 2 ^ width

private def intValue (t : Tensor) (i : Nat) : Int :=
  if t.dtype == .uint8 then readBits t i else signedBits (readBits t i) (8 * t.dtype.width)

/-- Value of FP16 storage bits; every FP16 value is exact in binary64. -/
private def fp16Value (bits : Nat) : Float :=
  let sign := if bits ≥ 0x8000 then -1.0 else 1.0
  let e := bits / 1024 % 32
  let m := bits % 1024
  if e == 31 then (if m == 0 then sign / 0.0 else 0.0 / 0.0)
  else if e == 0 then sign * Float.scaleB (Float.ofNat m) (-24)
  else sign * Float.scaleB (Float.ofNat (1024 + m)) ((e : Int) - 25)

/-- Matmul fixtures must be exact. Individual non-matmul entries may opt in to rounding. -/
inductive FP16Output where
  | exact | rne

/-- Direct binary64 to binary16, nearest with ties to even. Rounding through FP32
can lose the low bits that distinguish a value from an exact halfway case. -/
private def fp16RNE (x : Float) : Nat :=
  let b := x.toBits.toNat
  let sign := (b >>> 63) * 0x8000
  let e := (b >>> 52) % 2048
  let m := b % 2^52
  if x.isNaN then 0x7e00
  else if e ≥ 1023 + 16 then sign + 0x7c00
  else if e < 1023 - 25 then sign
  else
    -- At exponent -14 and above, keep the hidden bit and ten fraction bits.
    -- Smaller exponents use a fixed subnormal quantum of 2^-24.
    let minNormal : Nat := 1023 - 14
    let shift := 42 + (minNormal - e)
    let significand := 2^52 + m
    let kept := significand >>> shift
    let dropped := significand % 2^shift
    let half := 2^(shift - 1)
    let inc := if dropped > half || (dropped == half && kept % 2 == 1) then 1 else 0
    -- Addition propagates carries at the normal boundary and into infinity.
    sign + (e - minNormal) * 1024 + kept + inc

/-- FP16 encoding only when the value is exactly representable. -/
private def fp16Bits? (x : Float) : Option Nat :=
  let f := x.toFloat32
  if !x.isNaN && f.toFloat != x then none else
  let b : Nat := f.toBits.toNat
  let sign : Nat := b / 2^31 * 0x8000
  let e8 : Nat := b / 2^23 % 256
  let m : Nat := b % 2^23
  if e8 == 255 then some (sign + 0x7c00 + if m == 0 then 0 else 0x200)
  else if e8 == 0 then (if m == 0 then some sign else none)
  else
    let e : Int := (e8 : Int) - 127
    if -14 ≤ e && e ≤ 15 then
      if m % 2^13 == 0 then some (sign + (e + 15).toNat * 1024 + m / 2^13) else none
    else if -24 ≤ e && e < -14 then
      let shift := 13 + (-14 - e).toNat
      let mant := 2^23 + m
      if mant % 2^shift == 0 then some (sign + mant / 2^shift) else none
    else none

#guard [0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0xc000, 0x7bff, 0x7c00, 0xfc00].all
  fun b => fp16Bits? (fp16Value b) == some b
#guard fp16Bits? 0.1 == none
#guard fp16Bits? 65520 == none

#guard fp16RNE (1 + Float.scaleB 1 (-11)) == 0x3c00
#guard fp16RNE (1 + Float.scaleB 3 (-11)) == 0x3c02
#guard fp16RNE (1 + Float.scaleB 1 (-11) + Float.scaleB 1 (-40)) == 0x3c01
#guard fp16RNE (Float.scaleB 1 (-25)) == 0 && fp16RNE (Float.scaleB (-1) (-25)) == 0x8000
#guard fp16RNE (Float.scaleB 3 (-25)) == 2 && fp16RNE (Float.scaleB 2047 (-25)) == 0x400
#guard fp16RNE (-65519) == 0xfbff && fp16RNE 65520 == 0x7c00
#guard fp16RNE (Float.ofBits 0x8000000000000000) == 0x8000
#guard fp16RNE Float.nan == 0x7e00 && fp16RNE (-1 / 0) == 0xfc00

private def decode (tag : TileDType) (t : Tensor) (i : Nat) : FP.Structural.Cell Float :=
  let bits := readBits t i
  match t.dtype with
  | .fp32 =>
    let value := (Float32.ofBits bits.toUInt32).toFloat
    match tag with
    | .fp32 => .mk .fp32 value
    | _ => .mk .real value
  | .fp16 =>
    let value := fp16Value bits
    match tag with
    | .fp16 => .mk .fp16 value
    | _ => .mk .real value
  | .bf16 =>
    let value := (Float32.ofBits (bits <<< 16).toUInt32).toFloat
    match tag with
    | .bf16 => .mk .bf16 value
    | _ => .mk .real value
  | .fp64 => .mk .real (Float.ofBits bits.toUInt64)
  | .int8 | .int32 | .int64 | .uint8 =>
    -- `resolveInputTags` admits a `nat` tag only after checking every value is non-negative.
    let z := intValue t i
    if tag == .nat then .mk .nat z.toNat else .mk .int z
  | .bool => .mk .bool (bits != 0)
  | _ => .mk .real Float.nan

private def inputSupported : DType → Bool
  | .fp32 | .fp64 | .fp16 | .bf16 | .int8 | .int32 | .int64 | .uint8 | .bool => true
  | _ => false

private def inputStorageError : String :=
  "file input storage must be FP32, FP64, FP16, BF16, int8, int32, int64, uint8 or bool"

private abbrev PtrEnv := List (RegName × List RegionName)

private def mergeRegionLists (a b : List RegionName) : List RegionName :=
  a ++ b.filter (fun r => !a.contains r)

private def setPtrEnv (env : PtrEnv) (name : RegName) (regions : Option (List RegionName)) : PtrEnv :=
  let filtered := env.filter (fun (k, _) => k != name)
  match regions with
  | some rs => (name, rs) :: filtered
  | none => filtered

private def mergePtrEnv (a b : PtrEnv) : PtrEnv :=
  let fromA := a.filterMap fun (k, rs) =>
    match b.lookup k with
    | some rs' => some (k, mergeRegionLists rs rs')
    | none => some (k, rs)
  let onlyB := b.filter (fun (k, _) => (a.lookup k).isNone)
  fromA ++ onlyB

private def ptrRegions (env : PtrEnv) : {d : TileDType} → {sh : TileShape} →
    QOp d sh → Option (List RegionName)
  | _, _, .ptrBase r => some [Region.cast r]
  | _, _, .makeBlockPtr r _ _ _ _ _ => some [Region.cast r]
  | _, _, .makeBlockPtrDyn r _ _ _ _ _ => some [r]
  | _, _, .makeBlockPtrDynOffsets r _ _ _ _ _ => some [r]
  | _, _, .makeBlockPtrDynMetadata r _ _ _ _ _ => some [r]
  | .ptr, _, .ref _ _ name | .blockPtr, _, .ref _ _ name => env.lookup name
  | _, _, .ptrAdd _ a _ | _, _, .ptrSub _ a _ => ptrRegions env a
  | _, _, .advanceBlockPtr a _ | _, _, .advanceBlockPtrDyn a _ => ptrRegions env a
  | _, _, .broadcast a _ | _, _, .full _ a | _, _, .transpose a
  | _, _, .reshape _ a | _, _, .remap _ _ a | _, _, .split _ a | _, _, .expandDim _ a =>
      ptrRegions env a
  | _, _, .join a b | _, _, .where _ a b | _, _, .ite _ a b => do
      let ra ← ptrRegions env a
      let rb ← ptrRegions env b
      return mergeRegionLists ra rb
  | _, _, _ => none

private def addLoad (acc : List (RegionName × TileDType)) (r : RegionName) (d : TileDType) :
    List (RegionName × TileDType) :=
  if acc.contains (r, d) then acc else (r, d) :: acc

mutual
private def collectOpLoads (env : PtrEnv) {d : TileDType} {sh : TileShape} (op : QOp d sh)
    (acc : List (RegionName × TileDType)) : Except String (List (RegionName × TileDType)) :=
  match op with
  | .const _ | .constFloat _ _ | .constNat _ | .constInt _ | .constBool _ | .negInf
  | .programId _ | .numPrograms _ | .ref _ _ _ | .arange _ | .ptrBase _
  | .makeBlockPtr _ _ _ _ _ _ =>
      pure acc
  | .rand _ a b | .randTensor _ a b | .add _ _ a b | .sub _ _ a b | .mul _ _ a b | .div _ _ a b
  | .divRN _ a b | .floorDiv _ _ a b | .mod _ _ a b | .bitAnd _ a b | .bitOr _ a b
  | .bitXor _ a b | .shiftLeft _ a b | .shiftRight _ a b | .lt _ _ a b | .le _ _ a b
  | .eq _ _ a b | .gt _ _ a b | .ge _ _ a b | .ne _ _ a b | .boolAnd _ a b | .boolOr _ a b
  | .max2 _ a b | .maximumFloat _ _ a b | .minimumFloat _ _ a b | .pow _ a b
  | .libdevicePowi _ a b | .dot a b _ | .dotTyped _ _ _ a b _ | .dotInt a b _
  | .natRequire a b | .intRequire a b
  | .join a b | .ptrAdd _ a b | .ptrSub _ a b => do
      let acc ← collectOpLoads env a acc
      collectOpLoads env b acc
  | .philox4x32 _ _ _ a b c d e => do
      let acc ← collectOpLoads env a acc
      let acc ← collectOpLoads env b acc
      let acc ← collectOpLoads env c acc
      let acc ← collectOpLoads env d acc
      collectOpLoads env e acc
  | .uniform32 a | .broadcast a _ | .full _ a | .withPrecision _ _ a | .castFloat _ _ a
  | .negFloat _ a | .absFloat _ a | .floatToInt _ _ _ a | .floatToNat _ _ _ a
  | .castNatToInt a | .castIntToNat a | .castRealToInt8 a | .decodeFloat8E5 _ a
  | .exp a | .libdeviceExp a | .libdeviceLog a | .libdeviceExpm1 a | .libdeviceLog1p a
  | .libdeviceTanh a | .exp2 a | .log a | .log2 a | .sigmoid a | .sqrt a | .rsqrt a
  | .sqrtRN a | .reduceSumInt _ _ a
  | .libdeviceRsqrt a | .tanh a | .sin a | .cos a | .tan a | .atan a | .cosh a | .sinh a
  | .erf a | .minPosInf a | .boolNot a | .reduceMin _ _ a | .reduceMax _ _ a
  | .reduceMaxNat _ _ a | .reduceMaxInt _ _ a | .reduceSum _ _ a | .reduceSumBool _ _ a
  | .reduceSumTyped _ _ _ a | .reduceMaxTyped _ _ _ a | .scan _ _ _ a | .argMax _ a
  | .argMaxInt _ a | .indexedMaxValue _ _ a | .argMaxTyped _ _ a _ | .argMin _ a | .sort _ a
  | .transpose a | .reshape _ a | .remap _ _ a | .split _ a | .expandDim _ a
  | .makeBlockPtrDyn _ a _ _ _ _ | .advanceBlockPtr a _ | .natToReal a | .intToReal a =>
      collectOpLoads env a acc
  | .where c a b | .ite c a b | .dotAcc _ _ _ c a b _ => do
      let acc ← collectOpLoads env c acc
      let acc ← collectOpLoads env a acc
      collectOpLoads env b acc
  | .makeBlockPtrDynOffsets _ base _ _ _ offs => do
      let acc ← collectOpLoads env base acc
      collectOpListLoads env offs acc
  | .makeBlockPtrDynMetadata _ base _ _ strides offs => do
      let acc ← collectOpLoads env base acc
      let acc ← collectOpListLoads env strides acc
      collectOpListLoads env offs acc
  | .advanceBlockPtrDyn bp deltas => do
      let acc ← collectOpLoads env bp acc
      collectOpListLoads env deltas acc
  | .load d mem mask _ => do
      let acc ← collectMemLoads env d true mem acc
      collectMaskLoads env mask acc
termination_by sizeOf op

private def collectOpListLoads (env : PtrEnv) {d : TileDType} {sh : TileShape}
    (ops : List (QOp d sh)) (acc : List (RegionName × TileDType)) :
    Except String (List (RegionName × TileDType)) :=
  match ops with
  | [] => pure acc
  | a :: rest => do
      let acc ← collectOpLoads env a acc
      collectOpListLoads env rest acc
termination_by sizeOf ops

private def collectMemLoads (env : PtrEnv) (d : TileDType) (isRead : Bool) {sh : TileShape}
    (mem : QMemAccess d sh) (acc : List (RegionName × TileDType)) :
    Except String (List (RegionName × TileDType)) :=
  match mem with
  | .region r off => do
      let acc := if isRead then addLoad acc (Region.cast r) d else acc
      collectOpLoads env off acc
  | .ptr p => do
      let acc ←
        if isRead then
          let some rs := ptrRegions env p | throw "cannot resolve input region for pointer load"
          pure (rs.foldl (fun a r => addLoad a r d) acc)
        else pure acc
      collectOpLoads env p acc
  | .blockPtr bp _ => do
      let acc ←
        if isRead then
          let some rs := ptrRegions env bp | throw "cannot resolve input region for block-pointer load"
          pure (rs.foldl (fun a r => addLoad a r d) acc)
        else pure acc
      collectOpLoads env bp acc
termination_by sizeOf mem

private def collectMaskLoads (env : PtrEnv) {d : TileDType} {sh : TileShape}
    (mask : QMaskOpt d sh) (acc : List (RegionName × TileDType)) :
    Except String (List (RegionName × TileDType)) :=
  match mask with
  | .none => pure acc
  | .mask m => collectOpLoads env m acc
  | .maskOther m o => do
      let acc ← collectOpLoads env m acc
      collectOpLoads env o acc
termination_by sizeOf mask
end

private def collectComputeLoads (env : PtrEnv) : {cd : ComputeDType} → {sh : TileShape} →
    QComputeOp cd sh → List (RegionName × TileDType) → Except String (List (RegionName × TileDType))
  | _, _, .alg _ a, acc => collectOpLoads env a acc
  | _, _, .const _, acc => pure acc
  | _, _, .full _ a, acc => collectComputeLoads env a acc
  | _, _, .load cd mem mask _, acc => do
      let acc ← collectMemLoads env cd.eraseDType true mem acc
      collectMaskLoads env mask acc
  | _, _, .bitcast _ _ _ a, acc => collectComputeLoads env a acc

private def collectExprLoads (env : PtrEnv) : {d : TileDType} → {sh : TileShape} →
    QExpr d sh → List (RegionName × TileDType) → Except String (List (RegionName × TileDType))
  | _, _, .alg a, acc => collectOpLoads env a acc
  | _, _, .compute a, acc => collectComputeLoads env a acc
  | _, _, .opaque _, acc => pure acc
  | _, _, .llrint a, acc | _, _, .isFinite _ a, acc => collectExprLoads env a acc
  | _, _, .fma _ _ _ a b c, acc | _, _, .fmaTyped _ _ _ a b c, acc => do
      let acc ← collectExprLoads env a acc
      let acc ← collectExprLoads env b acc
      collectExprLoads env c acc

private def exprPtrRegions (env : PtrEnv) : {d : TileDType} → {sh : TileShape} →
    QExpr d sh → Option (List RegionName)
  | _, _, .alg a => ptrRegions env a
  | _, _, _ => none

mutual
private def collectAlgStmtLoads (env : PtrEnv) (acc : List (RegionName × TileDType)) :
    QAlgStmt → Except String (PtrEnv × List (RegionName × TileDType))
  | .assign d _ name a => do
      let acc ← collectOpLoads env a acc
      let env := if d == .ptr || d == .blockPtr then setPtrEnv env name (ptrRegions env a) else env
      pure (env, acc)
  | .store d _ mem val mask => do
      let acc ← collectMemLoads env d false mem acc
      let acc ← collectOpLoads env val acc
      let acc ← collectMaskLoads env mask acc
      pure (env, acc)
  | @QAlgStmt.atomicAdd d _ _ mem val mask => do
      let acc ← collectMemLoads env d true mem acc
      let acc ← collectOpLoads env val acc
      let acc ← collectMaskLoads env mask acc
      pure (env, acc)
  | .atomicRMW _ d _ mem inp extra mask _ => do
      let acc ← collectMemLoads env d true mem acc
      let acc ← collectOpLoads env inp acc
      let acc ← match extra with | some e => collectOpLoads env e acc | none => pure acc
      let acc ← collectMaskLoads env mask acc
      pure (env, acc)
  | .forLoop _ _ body | .forRange _ _ _ _ body => do
      let (env', acc) ← collectAlgBodyLoads env acc body
      pure (mergePtrEnv env env', acc)
  | .forRangeDyn _ lo hi step body => do
      let acc ← collectOpLoads env lo acc
      let acc ← collectOpLoads env hi acc
      let acc ← collectOpLoads env step acc
      let (env', acc) ← collectAlgBodyLoads env acc body
      pure (mergePtrEnv env env', acc)
  | .forRangeInt _ lo hi step body => do
      let acc ← collectOpLoads env lo acc
      let acc ← collectOpLoads env hi acc
      let acc ← collectOpLoads env step acc
      let (env', acc) ← collectAlgBodyLoads env acc body
      pure (mergePtrEnv env env', acc)
  | .ifThen cond body => do
      let acc ← collectOpLoads env cond acc
      let (env', acc) ← collectAlgBodyLoads env acc body
      pure (mergePtrEnv env env', acc)
  | .ifThenElse cond tBody eBody => do
      let acc ← collectOpLoads env cond acc
      let (envT, acc) ← collectAlgBodyLoads env acc tBody
      let (envE, acc) ← collectAlgBodyLoads env acc eBody
      pure (mergePtrEnv envT envE, acc)

private def collectAlgBodyLoads (env : PtrEnv) (acc : List (RegionName × TileDType)) :
    List QAlgStmt → Except String (PtrEnv × List (RegionName × TileDType))
  | [] => pure (env, acc)
  | s :: rest => do
      let (env, acc) ← collectAlgStmtLoads env acc s
      collectAlgBodyLoads env acc rest
end

mutual
private def collectStmtLoads (env : PtrEnv) (acc : List (RegionName × TileDType)) :
    QStmt → Except String (PtrEnv × List (RegionName × TileDType))
  | .alg s => collectAlgStmtLoads env acc s
  | .assign d _ name e => do
      let acc ← collectExprLoads env e acc
      let env := if d == .ptr || d == .blockPtr then setPtrEnv env name (exprPtrRegions env e) else env
      pure (env, acc)
  | .store d _ mem val mask => do
      let acc ← collectMemLoads env d false mem acc
      let acc ← collectExprLoads env val acc
      let acc ← collectMaskLoads env mask acc
      pure (env, acc)
  | @QStmt.atomicAdd d _ _ mem val mask => do
      let acc ← collectMemLoads env d true mem acc
      let acc ← collectExprLoads env val acc
      let acc ← collectMaskLoads env mask acc
      pure (env, acc)
  | .atomicRMW _ d _ mem inp extra mask _ => do
      let acc ← collectMemLoads env d true mem acc
      let acc ← collectExprLoads env inp acc
      let acc ← match extra with | some e => collectExprLoads env e acc | none => pure acc
      let acc ← collectMaskLoads env mask acc
      pure (env, acc)
  | .effectMarker _ => pure (env, acc)
  | .forLoop _ _ body | .forRange _ _ _ _ body => do
      let (env', acc) ← collectBodyLoads env acc body
      pure (mergePtrEnv env env', acc)
  | .forRangeDyn _ lo hi step body => do
      let acc ← collectOpLoads env lo acc
      let acc ← collectOpLoads env hi acc
      let acc ← collectOpLoads env step acc
      let (env', acc) ← collectBodyLoads env acc body
      pure (mergePtrEnv env env', acc)
  | .forRangeInt _ lo hi step body => do
      let acc ← collectOpLoads env lo acc
      let acc ← collectOpLoads env hi acc
      let acc ← collectOpLoads env step acc
      let (env', acc) ← collectBodyLoads env acc body
      pure (mergePtrEnv env env', acc)
  | .ifThen cond body => do
      let acc ← collectOpLoads env cond acc
      let (env', acc) ← collectBodyLoads env acc body
      pure (mergePtrEnv env env', acc)
  | .ifThenElse cond tBody eBody => do
      let acc ← collectOpLoads env cond acc
      let (envT, acc) ← collectBodyLoads env acc tBody
      let (envE, acc) ← collectBodyLoads env acc eBody
      pure (mergePtrEnv envT envE, acc)

private def collectBodyLoads (env : PtrEnv) (acc : List (RegionName × TileDType)) :
    List QStmt → Except String (PtrEnv × List (RegionName × TileDType))
  | [] => pure (env, acc)
  | s :: rest => do
      let (env, acc) ← collectStmtLoads env acc s
      collectBodyLoads env acc rest
end

private def resolveInputTags (k : QKernel) (inputs : List (RegionName × Tensor))
    (typedFP32 : Option Bool) : Except String (List (RegionName × TileDType)) := do
  let .mk _ _ body := k
  let (_, loads) ← collectBodyLoads [] [] body
  inputs.mapM fun (region, t) => do
    let dtypes := (loads.filter (·.1 == region)).map Prod.snd
    match t.dtype with
    | .fp32 =>
      let tag ← match typedFP32 with
        | some flag =>
          let expected : TileDType := if flag then .fp32 else .real
          for d in dtypes do
            unless d == expected do
              throw s!"input {region.name} is tagged {repr expected}, but kernel loads {repr d}"
          pure expected
        | none =>
          for d in dtypes do
            unless d == .fp32 || d == .real do
              throw s!"input {region.name} has fp32 storage, but kernel loads {repr d}"
          if dtypes.contains .fp32 && dtypes.contains .real then
            throw s!"input {region.name} has fp32 storage, but kernel loads both fp32 and real"
          pure (if dtypes.contains .fp32 then .fp32 else .real)
      pure (region, tag)
    | .fp64 =>
      for d in dtypes do
        unless d == .real do
          throw s!"input {region.name} has fp64 storage, but kernel loads {repr d}"
      pure (region, .real)
    | .fp16 | .bf16 =>
      let typed : TileDType := if t.dtype == .fp16 then .fp16 else .bf16
      for d in dtypes do
        unless d == typed || d == .real do
          throw s!"input {region.name} has {repr t.dtype} storage, but kernel loads {repr d}"
      if dtypes.contains typed && dtypes.contains .real then
        throw s!"input {region.name} has {repr t.dtype} storage, but kernel loads both {repr typed} and real"
      pure (region, if dtypes.contains typed then typed else .real)
    | .int8 | .int32 | .int64 | .uint8 =>
      if dtypes.contains .int && dtypes.contains .nat then
        throw s!"input {region.name} has {repr t.dtype} storage, but kernel loads both int and nat"
      let tag : TileDType := if dtypes.contains .nat then .nat else .int
      for d in dtypes do
        unless d == tag do
          throw s!"input {region.name} has {repr t.dtype} storage, but kernel loads {repr d}"
      if tag == .nat then
        for i in [:elementCount t.shape] do
          if intValue t i < 0 then
            throw s!"input {region.name}[{i}] is negative, but kernel loads nat"
      pure (region, tag)
    | .bool =>
      for d in dtypes do
        unless d == .bool do
          throw s!"input {region.name} has bool storage, but kernel loads {repr d}"
      pure (region, .bool)
    | _ => throw inputStorageError

-- Direct conversion lands above the BF16 midpoint. A detour through FP32
-- would hit the midpoint itself and round down to 0x3f80.
#guard Binary64.bf16Bits (1.00390625 + 1 / 1073741824) == 0x3f81
#guard Binary64.bf16Bits (Float.ofBits 0x8000000000000000) == 0x8000

/-- Two's-complement bits of an integer that the integer storage type holds exactly. -/
private def intBits (port : Port) (i : Nat) (z : Int) : Except String Nat := do
  let w := 8 * port.dtype.width
  let (lo, hi) : Int × Int := if port.dtype == .uint8 then (0, 2 ^ w) else (-2 ^ (w - 1), 2 ^ (w - 1))
  unless [DType.int8, .int32, .int64, .uint8].contains port.dtype do
    throw s!"unexpected integer store at {port.name.name}[{i}]"
  unless lo ≤ z && z < hi do throw s!"{port.name.name}[{i}] = {z} is outside {repr port.dtype}"
  return (BitVec.ofInt w z).toNat

private def resultTensor (fp16 : FP16Output) (inputs : List (RegionName × Tensor)) (s : State Float) (port : Port) :
    Except String Tensor := do
  let mut bytes := ByteArray.empty
  for i in [:elementCount port.shape] do
    let phys := port.offset i
    let bits ← match s.cells[(port.name,phys)]? with
      | none =>
        let some t := inputs.lookup port.name | throw s!"missing write to {port.name.name}[{i}]"
        unless t.dtype == port.dtype && phys < elementCount t.shape do
          throw s!"in-place {port.name.name} must be {repr port.dtype} storage holding element {phys}"
        pure (readBits t phys)
      | some cell =>
        match cell, port.dtype with
        | .mk .real x, .fp32 | .mk .fp32 x, .fp32 => pure x.toFloat32.toBits.toNat
        | .mk .real x, .fp64 => pure x.toBits.toNat
        | .mk .bf16 x, .bf16 => pure (Binary64.bf16Bits x)
        | .mk .fp16 x, .fp16 =>
          match fp16 with
          | .rne => pure (fp16RNE x)
          | .exact =>
            match fp16Bits? x with
            | some b => pure b
            | none => throw s!"{port.name.name}[{i}] is not an FP16 value; FP16 outputs are exact copies"
        | .mk .bool b, .bool => pure (if b then 1 else 0)
        | .mk .int z, _ => intBits port i z
        | .mk .nat n, _ => intBits port i n
        | _, _ => throw s!"unexpected store dtype at {port.name.name}[{i}]"
    for j in [:port.dtype.width] do bytes := bytes.push (bits >>> (8*j)).toUInt8
  return ⟨port.dtype, port.shape, bytes⟩

private def runFiles (execute : QKernel → List Nat → State Float → Except String (State Float))
    (dims : List Nat) (k : QKernel) (inputs : List (RegionName × Tensor))
    (outputs : List Port) (typedFP32 : Option Bool) (fp16 : FP16Output := .exact) :
    Except String (List Tensor) := do
  unless inputs.all (fun (_,t) => inputSupported t.dtype) do throw inputStorageError
  let inputTags ← resolveInputTags k inputs typedFP32
  let initial : State Float := {
    init := fun region i => Id.run do
      let some t := inputs.lookup region | return .mk .real Float.nan
      if i ≥ elementCount t.shape then return .mk .real Float.nan
      let tag := (inputTags.lookup region).getD .real
      return decode tag t i
    pids := fun _ => 0, numPids := fun _ => 1
    undef := fun d _ _ => FP.Structural.defaultValue d }
  let s ← execute k dims initial
  for ((region,i),_) in s.cells.toList do
    let some port := outputs.find? (·.name == region) | throw s!"write to undeclared output {region.name}"
    unless port.contains i do throw s!"write outside {region.name} at {i}"
  outputs.mapM (resultTensor fp16 inputs s)

def runFloatFiles (algebra : CAlgebra Float) (dims : List Nat) (k : QKernel)
    (inputs : List (RegionName × Tensor)) (outputs : List Port)
    (typedFP32 : Option Bool := none) (fp16 : FP16Output := .exact) : Except String (List Tensor) :=
  runFiles (fun kernel grid initial =>
    do
      let some s := runGrid algebra kernel grid initial | throw "kernel execution failed"
      return s) dims k inputs outputs typedFP32 fp16

def runSourceRoundedFiles (dims : List Nat) (k : QKernel) (inputs : List (RegionName × Tensor))
    (outputs : List Port) (typedFP32 : Option Bool := none) : Except String (List Tensor) :=
  runFiles Binary64.runSourceRoundedGrid dims k inputs outputs typedFP32

def runBinary64Files (dims : List Nat) (k : QKernel) (inputs : List (RegionName × Tensor))
    (outputs : List Port) (typedFP32 : Option Bool := none) (fp16 : FP16Output := .exact) :
    Except String (List Tensor) :=
  runFloatFiles Binary64.algebra dims k inputs outputs typedFP32 fp16

-- The checked file entry rejects even an unsupported operation that a false
-- branch would otherwise hide; without admission this launch would succeed.
private def unsupportedDeadBranch : QKernel := .mk [] ["out"] [
  .ifThen (.constBool false) [.assign .real [] "unused" (.alg (.add .real .nil (.const 1) (.const 2)))],
  .store .real [] (.region "out" (.constNat 0)) (.compute (.alg .fp32 (.const 1))) .none]

#guard (runSourceRoundedFiles [1] unsupportedDeadBranch [] [⟨"out", .fp32, [1], none⟩]) ==
  .error "kernel outside source-rounded precision/operation fragment"

-- Input dtype-tag derivation and loud mismatch rejection regressions.
private def packLE (width val : Nat) : ByteArray := Id.run do
  let mut bytes := ByteArray.empty
  for j in [:width] do bytes := bytes.push (val >>> (8 * j)).toUInt8
  return bytes

private def fp32ScalarTensor (x : Float) : Tensor :=
  ⟨.fp32, [1], packLE 4 x.toFloat32.toBits.toNat⟩

private def fp64ScalarTensor (x : Float) : Tensor :=
  ⟨.fp64, [1], packLE 8 x.toBits.toNat⟩

private def int32ScalarTensor (z : Int) : Tensor :=
  ⟨.int32, [1], packLE 4 (BitVec.ofInt 32 z).toNat⟩

private def int64ScalarTensor (z : Int) : Tensor :=
  ⟨.int64, [1], packLE 8 (BitVec.ofInt 64 z).toNat⟩

private def typedFP32CopyKernel : QKernel := .mk ["x"] ["out"] [
  .store .fp32 [] (.region "out" (.constNat 0))
    (.alg (.load .fp32 (.region "x" (.constNat 0)) .none)) .none]

private def realCopyKernel : QKernel := .mk ["x"] ["out"] [
  .store .real [] (.region "out" (.constNat 0))
    (.alg (.load .real (.region "x" (.constNat 0)) .none)) .none]

private def mixedSamePortKernel : QKernel := .mk ["x"] ["out"] [
  .assign .fp32 [] "a" (.alg (.load .fp32 (.region "x" (.constNat 0)) .none)),
  .store .real [] (.region "out" (.constNat 0))
    (.alg (.load .real (.region "x" (.constNat 0)) .none)) .none]

private def mixedDistinctPortsKernel : QKernel := .mk ["x", "y"] ["out"] [
  .assign .fp32 [] "a" (.alg (.load .fp32 (.region "x" (.constNat 0)) .none)),
  .assign .real [] "b" (.alg (.load .real (.region "y" (.constNat 0)) .none)),
  .store .real [] (.region "out" (.constNat 0))
    (.alg (.add .real .nil (.castFloat .fp32 .real (.ref .fp32 [] "a")) (.ref .real [] "b"))) .none]

private def signedIntToFloatKernel : QKernel := .mk ["idx"] ["out"] [
  .store .real [] (.region "out" (.constNat 0))
    (.alg (.intToReal (.load .int (.region "idx" (.constNat 0)) .none))) .none]

private def natToFloatKernel : QKernel := .mk ["idx"] ["out"] [
  .store .real [] (.region "out" (.constNat 0))
    (.alg (.natToReal (.load .nat (.region "idx" (.constNat 0)) .none))) .none]

private def natAndIntKernel : QKernel := .mk ["idx"] ["out"] [
  .assign .int [] "z" (.alg (.load .int (.region "idx" (.constNat 0)) .none)),
  .store .real [] (.region "out" (.constNat 0))
    (.alg (.natToReal (.load .nat (.region "idx" (.constNat 0)) .none))) .none]

-- Automatic derivation tags typed FP32 inputs as `.fp32` and rejects explicit mismatches.
#guard runBinary64Files [1] typedFP32CopyKernel [("x", fp32ScalarTensor 3.5)]
    [⟨"out", .fp32, [1], none⟩] == .ok [fp32ScalarTensor 3.5]
#guard !(runBinary64Files [1] typedFP32CopyKernel [("x", fp32ScalarTensor 3.5)]
    [⟨"out", .fp32, [1], none⟩] (some false)).isOk
#guard !(runBinary64Files [1] realCopyKernel [("x", fp32ScalarTensor 3.5)]
    [⟨"out", .fp32, [1], none⟩] (some true)).isOk
-- Distinct FP32 ports may carry different cell tags; a single port with both tags fails loudly.
#guard runBinary64Files [1] mixedDistinctPortsKernel
    [("x", fp32ScalarTensor 3.5), ("y", fp32ScalarTensor 1.25)]
    [⟨"out", .fp32, [1], none⟩] == .ok [fp32ScalarTensor 4.75]
#guard !(runBinary64Files [1] mixedSamePortKernel [("x", fp32ScalarTensor 3.5)]
    [⟨"out", .fp32, [1], none⟩]).isOk
-- Cross-family input mismatches (FP64→fp32, int32/int64→real, fp32→int) fail loudly.
#guard !(runBinary64Files [1] typedFP32CopyKernel [("x", fp64ScalarTensor 3.5)]
    [⟨"out", .fp32, [1], none⟩]).isOk
#guard !(runBinary64Files [1] realCopyKernel [("x", int32ScalarTensor (-7))]
    [⟨"out", .fp32, [1], none⟩]).isOk
#guard !(runBinary64Files [1] realCopyKernel [("x", int64ScalarTensor (-7))]
    [⟨"out", .fp32, [1], none⟩]).isOk
#guard !(runBinary64Files [1] signedIntToFloatKernel [("idx", fp32ScalarTensor 1.0)]
    [⟨"out", .fp32, [1], none⟩]).isOk
-- Signed int32 and int64 decoding preserve negative values (including INT32_MIN).
#guard runBinary64Files [1] signedIntToFloatKernel [("idx", int32ScalarTensor (-100))]
    [⟨"out", .fp32, [1], none⟩] == .ok [fp32ScalarTensor (-100.0)]
#guard runBinary64Files [1] signedIntToFloatKernel [("idx", int32ScalarTensor (-2147483648))]
    [⟨"out", .fp32, [1], none⟩] == .ok [fp32ScalarTensor (-2147483648.0)]
#guard runBinary64Files [1] signedIntToFloatKernel [("idx", int64ScalarTensor (-100))]
    [⟨"out", .fp32, [1], none⟩] == .ok [fp32ScalarTensor (-100.0)]
-- int32 and int64 storage load as `nat` when every value is non-negative; a negative
-- value, or `int` and `nat` loads of one port, fail loudly.
#guard runBinary64Files [1] natToFloatKernel [("idx", int32ScalarTensor 2147483647)]
    [⟨"out", .fp64, [1], none⟩] == .ok [fp64ScalarTensor 2147483647.0]
#guard runBinary64Files [1] natToFloatKernel [("idx", int64ScalarTensor 7)]
    [⟨"out", .fp32, [1], none⟩] == .ok [fp32ScalarTensor 7.0]
#guard runBinary64Files [1] natToFloatKernel [("idx", int32ScalarTensor (-1))]
    [⟨"out", .fp32, [1], none⟩] == .error "input idx[0] is negative, but kernel loads nat"
#guard runBinary64Files [1] natToFloatKernel [("idx", int64ScalarTensor (-1))]
    [⟨"out", .fp32, [1], none⟩] == .error "input idx[0] is negative, but kernel loads nat"
#guard !(runBinary64Files [1] natAndIntKernel [("idx", int32ScalarTensor 7)]
    [⟨"out", .fp32, [1], none⟩]).isOk
#guard !(runBinary64Files [1] natToFloatKernel [("idx", fp32ScalarTensor 1.0)]
    [⟨"out", .fp32, [1], none⟩]).isOk

-- FP16, BF16, int8, uint8 and bool inputs; exact FP16 and integer outputs; in-place ports.
private def bytesTensor (dtype : DType) (width : Nat) (values : List Nat) : Tensor :=
  ⟨dtype, [values.length], values.foldl (fun b v => b ++ packLE width v) ByteArray.empty⟩

private def copyKernel (d : TileDType) : QKernel := .mk ["x"] ["out"] [
  .store d [] (.region "out" (.constNat 0)) (.alg (.load d (.region "x" (.constNat 0)) .none)) .none]

private def toRealKernel (d : FloatDType) : QKernel := .mk ["x"] ["out"] [
  .store .real [] (.region "out" (.constNat 0))
    (.alg (.castFloat d .real (.load d.toTileDType (.region "x" (.constNat 0)) .none))) .none]

private def intCopyKernel : QKernel := .mk ["x"] ["out"] [
  .store .int [] (.region "out" (.constNat 0)) (.alg (.load .int (.region "x" (.constNat 0)) .none)) .none]

private def natCopyKernel : QKernel := .mk ["x"] ["out"] [
  .store .nat [] (.region "out" (.constNat 0)) (.alg (.load .nat (.region "x" (.constNat 0)) .none)) .none]

private def fp16StoreKernel : QKernel := .mk ["x"] ["out"] [
  .store .fp16 [] (.region "out" (.constNat 0))
    (.alg (.castFloat .fp32 .fp16 (.load .fp32 (.region "x" (.constNat 0)) .none))) .none]

/-- Writes `out[1]` only; `out[0]` keeps its input value when `out` is also an input. -/
private def secondCellKernel : QKernel := .mk ["out"] ["out"] [
  .store .real [] (.region "out" (.constNat 1)) (.compute (.alg .fp32 (.const 5))) .none]

-- FP16 and BF16 copies are bit-exact (including -0, subnormals and infinity).
#guard [0x8000, 0x0001, 0x3555, 0x7c00].all fun b =>
  runBinary64Files [1] (copyKernel .fp16) [("x", bytesTensor .fp16 2 [b])]
    [⟨"out", .fp16, [1], none⟩] == .ok [bytesTensor .fp16 2 [b]]
#guard runBinary64Files [1] (copyKernel .bf16) [("x", bytesTensor .bf16 2 [0xbfc1])]
    [⟨"out", .bf16, [1], none⟩] == .ok [bytesTensor .bf16 2 [0xbfc1]]
#guard runBinary64Files [1] (toRealKernel .fp16) [("x", bytesTensor .fp16 2 [0x3555])]
    [⟨"out", .fp64, [1], none⟩] == .ok [fp64ScalarTensor 0.333251953125]
#guard runBinary64Files [1] (toRealKernel .bf16) [("x", bytesTensor .bf16 2 [0xbfc1])]
    [⟨"out", .fp64, [1], none⟩] == .ok [fp64ScalarTensor (-1.5078125)]
-- The same inexact result is rejected by default and rounded only by opt-in.
#guard runBinary64Files [1] fp16StoreKernel [("x", fp32ScalarTensor 0.1)] [⟨"out", .fp16, [1], none⟩]
  (fp16 := .rne) == .ok [bytesTensor .fp16 2 [0x2e66]]
#guard runBinary64Files [1] fp16StoreKernel [("x", fp32ScalarTensor 0.1)] [⟨"out", .fp16, [1], none⟩] ==
  .error "out[0] is not an FP16 value; FP16 outputs are exact copies"
-- int8 and uint8 inputs keep their values; integer outputs are exact and range-checked.
#guard runBinary64Files [1] intCopyKernel [("x", bytesTensor .int8 1 [0x80])]
    [⟨"out", .int8, [1], none⟩] == .ok [bytesTensor .int8 1 [0x80]]
#guard runBinary64Files [1] intCopyKernel [("x", bytesTensor .int8 1 [0x80])]
    [⟨"out", .int32, [1], none⟩] == .ok [int32ScalarTensor (-128)]
#guard runBinary64Files [1] natCopyKernel [("x", bytesTensor .uint8 1 [200])]
    [⟨"out", .uint8, [1], none⟩] == .ok [bytesTensor .uint8 1 [200]]
#guard runBinary64Files [1] intCopyKernel [("x", int32ScalarTensor 200)]
    [⟨"out", .int8, [1], none⟩] == .error "out[0] = 200 is outside VeriTile.Interp.DType.int8"
#guard runBinary64Files [1] intCopyKernel [("x", int32ScalarTensor (-1))]
    [⟨"out", .uint8, [1], none⟩] == .error "out[0] = -1 is outside VeriTile.Interp.DType.uint8"
#guard runBinary64Files [1] natCopyKernel [("x", bytesTensor .int8 1 [0xff])]
    [⟨"out", .uint8, [1], none⟩] == .error "input x[0] is negative, but kernel loads nat"
#guard runBinary64Files [1] (copyKernel .bool) [("x", bytesTensor .bool 1 [1])]
    [⟨"out", .bool, [1], none⟩] == .ok [bytesTensor .bool 1 [1]]
-- A mismatched input tag fails loudly for every new storage type.
#guard runBinary64Files [1] (copyKernel .fp32) [("x", bytesTensor .fp16 2 [0x3c00])]
    [⟨"out", .fp32, [1], none⟩] ==
  .error "input x has VeriTile.Interp.DType.fp16 storage, but kernel loads VeriTile.Triton.TileDType.fp32"
#guard !(runBinary64Files [1] (copyKernel .bf16) [("x", bytesTensor .fp16 2 [0x3c00])]
    [⟨"out", .bf16, [1], none⟩]).isOk
#guard !(runBinary64Files [1] (copyKernel .real) [("x", bytesTensor .int8 1 [1])]
    [⟨"out", .fp32, [1], none⟩]).isOk
#guard !(runBinary64Files [1] (copyKernel .bool) [("x", bytesTensor .uint8 1 [1])]
    [⟨"out", .bool, [1], none⟩]).isOk
#guard !(runBinary64Files [1] intCopyKernel [("x", bytesTensor .bool 1 [1])]
    [⟨"out", .int32, [1], none⟩]).isOk
-- An output that is also an input keeps the input bytes in every unwritten cell
-- (here a NaN payload that no FP32 re-encoding would keep); a pure output must be written.
#guard runBinary64Files [1] secondCellKernel [("out", bytesTensor .fp32 4 [0x7fc0dead, 0])]
    [⟨"out", .fp32, [2], none⟩] == .ok [bytesTensor .fp32 4 [0x7fc0dead, 0x40a00000]]
#guard runBinary64Files [1] secondCellKernel [] [⟨"out", .fp32, [2], none⟩] ==
  .error "missing write to out[0]"
#guard runBinary64Files [1] secondCellKernel [("out", bytesTensor .fp64 8 [0, 0])]
    [⟨"out", .fp32, [2], none⟩] ==
  .error "in-place out must be VeriTile.Interp.DType.fp32 storage holding element 0"

end VeriTile.Interp.Run
