import tests.interp.FamilyA1
import bench.tritonbench_g.adam_update_triton.Kernels
import bench.tritonbench_g.cache_transform_triton.Kernels
import bench.tritonbench_g.chunk_cumsum_vector.Kernels
import bench.tritonbench_g.decay_cumsum.Kernels
import bench.tritonbench_g.destindex_copy.Kernels
import bench.tritonbench_g.destindex_copy_kv1.Kernels
import bench.tritonbench_g.destindex_copy_kv2.Kernels
import bench.tritonbench_g.embedding_triton_kernel.Kernels
import bench.tritonbench_g.index_select_bwd.Kernels
import bench.tritonbench_g.index_select_cat.Kernels
import bench.tritonbench_g.kcache_copy_triton.Kernels
import bench.tritonbench_g.kv_cache_copy.Kernels
import bench.tritonbench_g.kv_cache_filling.Kernels
import bench.tritonbench_g.masked_select.Kernels
import bench.tritonbench_g.matrix_transpose.Kernels
import bench.tritonbench_g.nested_loops_processing.Kernels
import bench.tritonbench_g.reversed_cumsum.Kernels
import bench.tritonbench_g.var_len_copy.Kernels

namespace VeriTile.Interp.Run.Examples.FamilyB2
open VeriTile VeriTile.Triton VeriTile.Interp VeriTile.Interp.Run VeriTile.Bench.Repairs

def w_adam_update_triton (n chunk b : Nat) :=
  AdamUpdateTriton.sourceKernel "p_ptr" "grad_ptr" "exp_avg_ptr" n chunk b

def w_cache_transform_triton (count rowBytes start b : Nat) :=
  CacheTransform.bodyKernel "Cache" "Rows" "Output" count rowBytes start b

def w_chunk_cumsum_vector (H T S sb sh st sd zb zh zt zd BT : Nat) :=
  ChunkCumsumVector.Kernels.sourceKernel
    { B := 1, H, T, S, input := "s", output := "z", inputStrides := ⟨sb, sh, st, sd⟩,
      outputStrides := ⟨zb, zh, zt, zd⟩ } ⟨BT, 4⟩

def w_decay_cumsum (sh st sd B H T BT BK DK : Nat) (scale : ℝ) :=
  DecayCumsum.forwardKernel .fp32 "g" "g_o" sh st sd B H T BT BK DK scale

def w_destindex_copy (kb kh kd ob oh od heads dims BD BH : Nat) :=
  DestindexCopy.sourceKernel "K" ⟨"Dest_loc"⟩ "Out" kb kh kd ob oh od heads dims BD BH

def w_destindex_copy_kv1 (kb kh kd ob oh od heads dims BD BH : Nat) :=
  DestindexCopyKv1.sourceKernel "K" ⟨"Dest_loc"⟩ "Out" kb kh kd ob oh od heads dims BD BH

def w_destindex_copy_kv2 (kb kh kd ob oh od heads BD BH : Nat) :=
  DestindexCopyKv2.sourceKernel "K" ⟨"Dest_loc"⟩ "Out" kb kh kd ob oh od heads BD BH

def w_embedding_triton_kernel (first last : Int) (ws os n hidden width : Nat) :=
  EmbeddingTritonKernel.sourceKernel .int32
    { weight := "weight", ids := "input_ids", output := "out", first, last,
      weightStride := ws, outputStride := os, n, hidden, width }

def w_index_select_bwd (count stride b : Nat) :=
  IndexSelectBwd.sourceKernel
    { destination := "grad_source_ptr", incoming := "grad_output_ptr", count, stride, block := b }

def w_index_select_cat (rows cols rs cs BI BC : Nat) :=
  IndexSelectCat.sourceKernel
    { output := "output_ptr", source := "source_ptr", index := "index_ptr", rows, cols,
      rowStride := rs, colStride := cs, BI, BC }

def w_kcache_copy_triton (n kt kh kd kcb kch kcsplit kcs kcx bts btb bs hd width : Nat) :=
  KcacheCopyTriton.Source.quotedOriginalKernel
    { K := "K", KCache := "KCache", blockTables := ⟨"BLOCK_TABLES"⟩, lengths := ⟨"seq_lengths"⟩,
      n, strideKt := kt, strideKh := kh, strideKd := kd, strideKcb := kcb, strideKch := kch,
      strideKcsplit := kcsplit, strideKcs := kcs, strideBts := bts, strideBtb := btb,
      blockSize := bs, width } kcx hd

def w_kv_cache_copy (kt kh kd vt vh vd kcb kch kcsplit kcs kcd vcb vch vcs vcd bts btb bs dims x : Nat) :=
  KvCacheCopy.Source.sourceKernel "K" "V" "KCache" "VCache" "BLOCK_TABLES" "context_lengths"
    kt kh kd vt vh vd kcb kch kcsplit kcs kcd vcb vch vcs vcd bts btb bs dims x

def w_kv_cache_filling (DK DV CK CV BK BV : Nat) :=
  KvCacheFilling.original0Kernel "K" "V" "KC" "VC" "KSZ" "VSZ" "SRC" "DST" DK DV CK CV BK BV

def w_masked_select (n b : Nat) :=
  MaskedSelect.sourceForKernel .fp32
    { input := "inp_ptr", output := "out_ptr", selection := ⟨"select_mask_ptr"⟩,
      prefixSum := ⟨"prefix_sum_ptr"⟩, size := n, width := b }

def w_matrix_transpose (m d sx sy ox oy : Nat) :=
  MatrixTranspose.sourceKernel "M" "Out" m d sx sy ox oy

def w_nested_loops_processing (sm sn n : Nat) :=
  NestedLoopsProcessing.Kernels.quotedOriginalKernel "in_ptr" "out_ptr" sm sn n

def w_reversed_cumsum (T S BT : Nat) :=
  ReversedCumsum.Kernels.sourceKernel { B := 1, H := 1, T, S, input := "s", output := "z" } ⟨BT, 4⟩

def w_var_len_copy (b : Nat) :=
  VarLenCopy.Source.bodyKernel "old_a_start" "old_a_len" "old_a_location" "new_a_start"
    "new_a_location" b

reflect_kernel w_adam_update_triton
reflect_kernel w_cache_transform_triton
reflect_kernel w_chunk_cumsum_vector
reflect_kernel w_decay_cumsum
reflect_kernel w_destindex_copy
reflect_kernel w_destindex_copy_kv1
reflect_kernel w_destindex_copy_kv2
reflect_kernel w_embedding_triton_kernel
reflect_kernel w_index_select_bwd
reflect_kernel w_index_select_cat
reflect_kernel w_kcache_copy_triton
reflect_kernel w_kv_cache_copy
reflect_kernel w_kv_cache_filling
reflect_kernel w_masked_select
reflect_kernel w_matrix_transpose
reflect_kernel w_nested_loops_processing
reflect_kernel w_reversed_cumsum
reflect_kernel w_var_len_copy

/-! ### Typed-file execution with in-place ports and integer, byte and FP16 storage -/

private structure OutPort where
  name : RegionName
  dtype : DType
  shape : List Nat
  /-- Unwritten cells keep the input file's value (a cache or an in-place update). -/
  inPlace : Bool := Bool.false

private def readRawBits (t : Tensor) (i : Nat) : Nat :=
  let w := t.dtype.width
  (t.data.extract (i * w) ((i + 1) * w)).data.foldr (fun b n => 256 * n + b.toNat) 0

private def fp16Value (bits : Nat) : Float :=
  let sign := if bits ≥ 0x8000 then -1.0 else 1.0
  let e := bits / 1024 % 32
  let m := bits % 1024
  if e == 31 then (if m == 0 then sign / 0.0 else 0.0 / 0.0)
  else if e == 0 then sign * Float.scaleB (Float.ofNat m) (-24)
  else sign * Float.scaleB (Float.ofNat (1024 + m)) ((e : Int) - 25)

/-- FP16 storage bits of a value that FP16 represents exactly. Copies never
round, so an inexact value is an error rather than a silent conversion. -/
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

private def decodeCell (typedFloat : Bool) (t : Tensor) (i : Nat) : FP.Structural.Cell Float :=
  let bits := readRawBits t i
  let signed (w : Nat) : Int := if bits < 2^(w - 1) then Int.ofNat bits else Int.ofNat bits - 2^w
  match t.dtype with
  | .fp32 =>
    let v := (Float32.ofBits bits.toUInt32).toFloat
    if typedFloat then .mk .fp32 v else .mk .real v
  | .fp16 => .mk .fp16 (fp16Value bits)
  | .fp64 => .mk .real (Float.ofBits bits.toUInt64)
  | .int32 => .mk .int (signed 32)
  | .int64 => .mk .int (signed 64)
  | .uint8 => .mk .nat bits
  | .bool => .mk .bool (bits != 0)
  | _ => .mk .real Float.nan

private def inputSupported : DType → Bool
  | .fp32 | .fp16 | .fp64 | .int32 | .int64 | .uint8 | .bool => Bool.true
  | _ => Bool.false

private def encodePort (initial s : State Float) (port : OutPort) : Except String Tensor := do
  let mut bytes := ByteArray.empty
  for i in [:elementCount port.shape] do
    let cell ← match s.cells[(port.name, i)]? with
      | some c => pure c
      | none =>
        if port.inPlace then pure (initial.init port.name i)
        else throw s!"missing write to {port.name.name}[{i}]"
    let bits ← match cell, port.dtype with
      | .mk .real x, .fp32 | .mk .fp32 x, .fp32 => pure x.toFloat32.toBits.toNat
      | .mk .fp16 x, .fp16 =>
        match fp16Bits? x with
        | some b => pure b
        | none => throw s!"{port.name.name}[{i}] is not an FP16 value"
      | .mk .int z, .int32 =>
        if -2^31 ≤ z && z < 2^31 then pure (BitVec.ofInt 32 z).toNat
        else throw s!"{port.name.name}[{i}] is outside int32"
      | .mk .nat n, .uint8 =>
        if n < 256 then pure n else throw s!"{port.name.name}[{i}] is outside uint8"
      | .mk d _, _ => throw s!"unexpected {repr d} store at {port.name.name}[{i}]"
    for j in [:port.dtype.width] do bytes := bytes.push (bits >>> (8 * j)).toUInt8
  return ⟨port.dtype, port.shape, bytes⟩

private def runB2 (sourceRounded typedFloat : Bool) (dims : List Nat) (k : QKernel)
    (inputs : List (RegionName × Tensor)) (outputs : List OutPort) : Except String (List Tensor) := do
  unless inputs.all (fun (_, t) => inputSupported t.dtype) do
    throw "unsupported input tensor dtype"
  let initial : State Float := {
    init := fun region i => Id.run do
      let some t := inputs.lookup region | return .mk .real Float.nan
      if i ≥ elementCount t.shape then return .mk .real Float.nan
      return decodeCell typedFloat t i
    pids := fun _ => 0, numPids := fun _ => 1
    undef := fun d _ _ => FP.Structural.defaultValue d }
  let s ← if sourceRounded then Binary64.runSourceRoundedGrid k dims initial
    else do
      let some st := runGrid Binary64.algebra k dims initial | throw "kernel execution failed"
      pure st
  for ((region, i), _) in s.cells.toList do
    let some port := outputs.find? (·.name == region) |
      throw s!"write to undeclared output {region.name}"
    unless i < elementCount port.shape do throw s!"write outside {region.name} at {i}"
  outputs.mapM (encodePort initial s)

/-- Bind runtime FP32 scalar registers that the source reads but the wrapper
does not take as parameters (as in Family A2). -/
private def bindFP32 : QKernel → List (RegName × ℚ) → QKernel
  | .mk ins outs body, values =>
    .mk ins outs (values.map (fun (name, q) =>
      QStmt.assign .real [] name (.compute (.alg .fp32 (.const q)))) ++ body)

/-- One registration: exact launch keys, ordered input ports, and a launch
function that validates the grid and tensors and returns the mirror and result ports. -/
private def entry (ins outs : List RegionName) (consts scalars : List String)
    (probe : Option QKernel)
    (launch : Settings → List Nat → List Tensor → Except String (QKernel × List OutPort))
    (typedFloat : Bool := Bool.false) : FileEntry where
  inputs := ins
  outputs := outs
  carrier := if probe.isSome then "source-rounded" else "binary64"
  sourceRoundedProbe := probe
  run cfg dims ts := do
    cfg.check consts scalars
    unless ts.length == ins.length do throw s!"expected inputs {ins.map (·.name)}"
    let (k, ports) ← launch cfg dims ts
    runB2 probe.isSome typedFloat dims k (ins.zip ts) ports

private def nat (s : Settings) (key : String) : Except String Nat :=
  naturalSetting (s.constants ++ s.scalars) key

private def int (s : Settings) (key : String) : Except String Int := do
  let q ← setting (s.constants ++ s.scalars) key
  unless q.den == 1 do throw s!"{key} must be an integer"
  return q.num

private def flag (s : Settings) (key : String) : Except String Bool := do
  match ← nat s key with
  | 0 => pure Bool.false
  | 1 => pure Bool.true
  | _ => throw s!"{key} must be 0 or 1"

private def cdiv (a b : Nat) : Nat := (a + b - 1) / b

private def need (t : Tensor) (dtype : DType) (count : Nat) (what : String) : Except String Unit := do
  unless t.dtype == dtype && elementCount t.shape == count do
    throw s!"{what}: expected {repr dtype} with {count} elements, received {repr t.dtype} {t.shape}"

private def expectGrid (dims expected : List Nat) : Except String Unit := do
  unless dims == expected && expected.all (· > 0) do
    throw s!"expected grid {expected}, received {dims}"

/-! ### Registrations of the Family B2 primary entrypoints -/

private def adamEntry (kernel : Nat → Nat → Nat → QKernel) : FileEntry :=
  entry ["p_ptr", "grad_ptr", "exp_avg_ptr"] ["p_ptr", "exp_avg_ptr"] ["BLOCK_SIZE"]
    ["lr", "wd", "beta1", "beta2", "n_elements", "chunk_elements"] none fun s dims ts => do
    let n ← nat s "n_elements"
    let chunk ← nat s "chunk_elements"
    let b ← nat s "BLOCK_SIZE"
    unless b > 0 && chunk > 0 && chunk ≤ n do throw "adam_update_triton expects 0 < chunk_elements ≤ n_elements"
    expectGrid dims [cdiv chunk b]
    let [p, g, m] := ts | throw "expected three inputs"
    need p .fp32 chunk "p_ptr"; need g .fp32 chunk "grad_ptr"; need m .fp32 chunk "exp_avg_ptr"
    let scalars ← ["lr", "wd", "beta1", "beta2"].mapM fun key => do
      return ((key : RegName), ← fp32Setting s key)
    return (bindFP32 (kernel n chunk b) scalars,
      [⟨"p_ptr", .fp32, [chunk], Bool.true⟩, ⟨"exp_avg_ptr", .fp32, [chunk], Bool.true⟩])

private def cacheTransformEntry (kernel : Nat → Nat → Nat → Nat → QKernel) : FileEntry :=
  entry ["Cache", "Rows"] ["Output"] ["COUNT", "ROW_BYTES", "START", "BLOCK"] [] none
    fun s dims ts => do
    let count ← nat s "COUNT"
    let rowBytes ← nat s "ROW_BYTES"
    let start ← nat s "START"
    let b ← nat s "BLOCK"
    unless b > 0 && rowBytes > 0 && start == 0 && count % rowBytes == 0 do
      throw "cache_transform_triton expects START = 0 and whole rows of bytes"
    expectGrid dims [cdiv count b]
    let [cache, rows] := ts | throw "expected Cache and Rows"
    unless cache.dtype == .uint8 do throw "Cache must be uint8 bytes"
    need rows .int64 (count / rowBytes) "Rows"
    return (kernel count rowBytes start b, [⟨"Output", .uint8, [count], Bool.false⟩])

private def chunkCumsumVectorEntry
    (kernel : Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → QKernel) :
    FileEntry :=
  entry (typedFloat := Bool.true) ["s"] ["z"] ["H", "s_s_b", "s_s_h", "s_s_t", "s_s_d", "s_z_b", "s_z_h", "s_z_t", "s_z_d",
    "T", "S", "BT", "BS"] [] none fun s dims ts => do
    let [h, sb, sh, st, sd, zb, zh, zt, zd, t, f, bt, bs] ←
      ["H", "s_s_b", "s_s_h", "s_s_t", "s_s_d", "s_z_b", "s_z_h", "s_z_t", "s_z_d", "T", "S", "BT",
        "BS"].mapM (nat s) | throw "unreachable"
    let dense := [h * t * f, t * f, f, 1]
    unless h > 0 && t > 0 && f > 0 && bt > 0 && bs == ChunkCumsumVector.BS &&
        [sb, sh, st, sd] == dense && [zb, zh, zt, zd] == dense do
      throw "chunk_cumsum_vector expects BS = 32 and contiguous [B, H, T, S] tensors"
    let bh := dims.getD 1 0
    unless bh % h == 0 do throw "grid Y must be B * H"
    expectGrid dims [cdiv f bs, bh]
    let [x] := ts | throw "expected s"
    need x .fp32 (bh * t * f) "s"
    return (kernel h t f sb sh st sd zb zh zt zd bt, [⟨"z", .fp32, [bh / h, h, t, f], Bool.false⟩])

private def decayCumsumEntry
    (kernel : Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → ℚ → QKernel) : FileEntry :=
  entry ["g"] ["g_o"] ["BT", "BK", "DK"] ["s_qk_h", "s_qk_t", "s_qk_d", "B", "H", "T", "scale"] none
    fun s dims ts => do
    let [sh, st, sd, b, h, t, bt, bk, dk] ←
      ["s_qk_h", "s_qk_t", "s_qk_d", "B", "H", "T", "BT", "BK", "DK"].mapM (nat s) | throw "unreachable"
    let scale ← fp32Setting s "scale"
    unless b > 0 && h > 0 && t > 0 && bt > 0 && bk > 0 && t % bt == 0 && dk % bk == 0 &&
        [sh, st, sd] == [t * dk, dk, 1] do
      throw "decay_cumsum expects whole BT chunks, whole BK blocks and a packed [B, H, T, DK] gate"
    expectGrid dims [dk / bk, t / bt, b * h]
    let [g] := ts | throw "expected g"
    need g .fp32 (b * h * t * dk) "g"
    return (kernel sh st sd b h t bt bk dk scale, [⟨"g_o", .fp32, [b, h, t, dk], Bool.false⟩])

/-- The three destindex copies share one launch contract; `destindex_copy_kv2`
has no `head_dim` argument and copies whole `BLOCK_DMODEL` rows. -/
private def destindexEntry (headDim : Bool)
    (kernel : Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → QKernel) : FileEntry :=
  let scalars := ["stride_k_bs", "stride_k_h", "stride_k_d", "stride_o_bs", "stride_o_h",
    "stride_o_d", "head_num"] ++ (if headDim then ["head_dim"] else [])
  entry ["K", "Dest_loc", "Out"] ["Out"] ["BLOCK_DMODEL", "BLOCK_HEAD"] scalars none fun s dims ts => do
    let [kb, kh, kd, ob, oh, od, heads] ← (scalars.take 7).mapM (nat s) | throw "unreachable"
    let bd ← nat s "BLOCK_DMODEL"
    let bh ← nat s "BLOCK_HEAD"
    let dim ← if headDim then nat s "head_dim" else pure bd
    unless heads > 0 && dim > 0 && heads ≤ bh && dim ≤ bd &&
        [kb, kh, kd] == [heads * dim, dim, 1] && [ob, oh, od] == [heads * dim, dim, 1] do
      throw "destindex copy expects contiguous [tokens, heads, dim] tensors inside one tile"
    let n := dims.headD 0
    expectGrid dims [n]
    let [k, dest, out] := ts | throw "expected K, Dest_loc and Out"
    need k .fp32 (n * heads * dim) "K"
    need dest .int32 n "Dest_loc"
    unless out.dtype == .fp32 && elementCount out.shape % (heads * dim) == 0 do
      throw "Out must be an FP32 [rows, heads, dim] cache"
    return (kernel kb kh kd ob oh od heads dim bd bh, [⟨"Out", .fp32, out.shape, Bool.true⟩])

private def embeddingEntry (kernel : Int → Int → Nat → Nat → Nat → Nat → Nat → QKernel) : FileEntry :=
  entry ["weight", "input_ids"] ["out"] ["hiden_size", "BLOCK_DMODEL", "BLOCK_N", "BLOCK_NN"]
    ["vob_start_id", "vob_end_id", "stride_weight_seq", "stride_out_seq", "n_ctx"] none
    fun s dims ts => do
    let first ← int s "vob_start_id"
    let last ← int s "vob_end_id"
    let [ws, os, n, hidden, width, bn, bnn] ← ["stride_weight_seq", "stride_out_seq", "n_ctx",
      "hiden_size", "BLOCK_DMODEL", "BLOCK_N", "BLOCK_NN"].mapM (nat s) | throw "unreachable"
    -- The pinned Lean body fixes BLOCK_N = 64 and BLOCK_NN = 1.
    unless 0 ≤ first && first < last && n > 0 && hidden > 0 && hidden ≤ width && ws ≥ hidden &&
        os == hidden && bn == 64 && bnn == 1 do
      throw "embedding_triton_kernel expects BLOCK_N = 64, BLOCK_NN = 1 and a dense output"
    expectGrid dims [cdiv n 64]
    let [weight, ids] := ts | throw "expected weight and input_ids"
    need weight .fp32 ((last - first).toNat * ws) "weight"
    need ids .int32 n "input_ids"
    return (kernel first last ws os n hidden width, [⟨"out", .fp32, [n, hidden], Bool.false⟩])

private def indexSelectBwdEntry (kernel : Nat → Nat → Nat → QKernel) : FileEntry :=
  entry ["grad_source_ptr", "grad_output_ptr"] ["grad_source_ptr"] ["BLOCK"] ["count", "stride"]
    (some (kernel 3 2 4))
    fun s dims ts => do
    let count ← nat s "count"
    let stride ← nat s "stride"
    let b ← nat s "BLOCK"
    unless count > 0 && stride > 0 && count ≤ b do throw "index_select_bwd expects 0 < count ≤ BLOCK"
    expectGrid dims [1]
    let [src, grad] := ts | throw "expected grad_source_ptr and grad_output_ptr"
    need src .fp32 ((count - 1) * stride + 1) "grad_source_ptr"
    need grad .fp32 count "grad_output_ptr"
    return (kernel count stride b, [⟨"grad_source_ptr", .fp32, src.shape, Bool.true⟩])

private def indexSelectCatEntry (kernel : Nat → Nat → Nat → Nat → Nat → Nat → QKernel) : FileEntry :=
  entry ["source_ptr", "index_ptr"] ["output_ptr"] ["BLOCK_SIZE_INDEX", "BLOCK_SIZE_COL"]
    ["num_indices", "num_cols", "stride0", "stride1"] none fun s dims ts => do
    let [rows, cols, rs, cs, bi, bc] ← ["num_indices", "num_cols", "stride0", "stride1",
      "BLOCK_SIZE_INDEX", "BLOCK_SIZE_COL"].mapM (nat s) | throw "unreachable"
    unless rows > 0 && cols > 0 && bi > 0 && bc > 0 && rs == cols && cs == 1 do
      throw "index_select_cat expects contiguous rows (stride0 = num_cols, stride1 = 1)"
    expectGrid dims [cdiv rows bi, cdiv cols bc]
    let [src, idx] := ts | throw "expected source_ptr and index_ptr"
    unless src.dtype == .fp32 && elementCount src.shape % cols == 0 do
      throw "source_ptr must be an FP32 [rows, num_cols] matrix"
    need idx .int64 rows "index_ptr"
    return (kernel rows cols rs cs bi bc, [⟨"output_ptr", .fp32, [rows, cols], Bool.false⟩])

private def kcacheCopyEntry (kernel : Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat →
    Nat → Nat → Nat → Nat → QKernel) : FileEntry :=
  let scalars := ["stride_kt", "stride_kh", "stride_kd", "stride_kcb", "stride_kch",
    "stride_kcsplit_x", "stride_kcs", "stride_kcx", "stride_bts", "stride_btb", "block_size", "n_tokens"]
  entry ["K", "KCache", "BLOCK_TABLES", "seq_lengths"] ["KCache"] ["HEAD_DIM", "KCACHE_X"] scalars none
    fun s dims ts => do
    let [kt, kh, kd, kcb, kch, kcsplit, kcs, kcx, bts, btb, bs, n] ← scalars.mapM (nat s)
      | throw "unreachable"
    let hd ← nat s "HEAD_DIM"
    let x ← nat s "KCACHE_X"
    unless n > 0 && bs > 0 && x > 0 && hd % x == 0 && kd == 1 && kh == hd && kcx == 1 &&
        kcs == x && kcsplit == bs * x && kch == hd * bs && btb == 1 do
      throw "kcache_copy_triton expects contiguous K [tokens, heads, HEAD_DIM] and KCache [blocks, heads, HEAD_DIM/x, block_size, x]"
    let tokens := dims.headD 0
    let heads := dims.getD 1 0
    unless tokens % n == 0 && kt == heads * hd && kcb == heads * kch do
      throw "kcache_copy_triton expects grid X = sequences * n_tokens and dense head strides"
    expectGrid dims [tokens, heads, hd / x]
    let [k, cache, tables, lengths] := ts | throw "expected K, KCache, BLOCK_TABLES and seq_lengths"
    need k .fp32 (tokens * heads * hd) "K"
    unless cache.dtype == .fp32 && elementCount cache.shape % kcb == 0 do
      throw "KCache must be FP32 whole blocks"
    need tables .int32 (tokens / n * bts) "BLOCK_TABLES"
    need lengths .int32 (tokens / n) "seq_lengths"
    return (kernel n kt kh kd kcb kch kcsplit kcs kcx bts btb bs hd x,
      [⟨"KCache", .fp32, cache.shape, Bool.true⟩])

private def kvCacheCopyEntry (kernel : Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat →
    Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → Nat → QKernel) : FileEntry :=
  let scalars := ["stride_kt", "stride_kh", "stride_kd", "stride_vt", "stride_vh", "stride_vd",
    "stride_kcb", "stride_kch", "stride_kcsplit_x", "stride_kcs", "stride_kcd", "stride_vcb",
    "stride_vch", "stride_vcs", "stride_vcd", "stride_bts", "stride_btb", "block_size"]
  entry ["K", "V", "KCache", "VCache", "BLOCK_TABLES", "context_lengths"] ["KCache", "VCache"]
    ["HEAD_DIM", "KCACHE_X"] scalars none fun s dims ts => do
    let [kt, kh, kd, vt, vh, vd, kcb, kch, kcsplit, kcs, kcd, vcb, vch, vcs, vcd, bts, btb, bs] ←
      scalars.mapM (nat s) | throw "unreachable"
    let hd ← nat s "HEAD_DIM"
    let x ← nat s "KCACHE_X"
    let seqs := dims.headD 0
    let heads := dims.getD 1 0
    unless bs > 0 && x > 0 && hd % x == 0 && [kt, kh, kd] == [heads * hd, hd, 1] &&
        [vt, vh, vd] == [heads * hd, hd, 1] && kcd == 1 &&
        [kch, kcsplit, kcs] == [hd * bs, bs * x, x] && kcb == heads * kch &&
        [vch, vcs, vcd] == [bs * hd, hd, 1] && vcb == heads * vch && btb == 1 do
      throw "kv_cache_copy expects contiguous K/V [seqs, heads, HEAD_DIM], KCache [blocks, heads, HEAD_DIM/x, block_size, x] and VCache [blocks, heads, block_size, HEAD_DIM]"
    expectGrid dims [seqs, heads]
    let [k, v, kc, vc, tables, lengths] := ts | throw "expected six inputs"
    need k .fp32 (seqs * heads * hd) "K"
    need v .fp32 (seqs * heads * hd) "V"
    unless kc.dtype == .fp32 && vc.dtype == .fp32 && elementCount kc.shape % kcb == 0 &&
        elementCount vc.shape == elementCount kc.shape do
      throw "KCache and VCache must be FP32 caches with the same number of blocks"
    need tables .int32 (seqs * bts) "BLOCK_TABLES"
    need lengths .int32 seqs "context_lengths"
    return (kernel kt kh kd vt vh vd kcb kch kcsplit kcs kcd vcb vch vcs vcd bts btb bs hd x,
      [⟨"KCache", .fp32, kc.shape, Bool.true⟩, ⟨"VCache", .fp32, vc.shape, Bool.true⟩])

private def kvCacheFillingEntry (kernel : Nat → Nat → Nat → Nat → Nat → Nat → QKernel) : FileEntry :=
  entry ["K", "V", "KC", "VC", "KSZ", "VSZ", "SRC", "DST"] ["KC", "VC"]
    ["DK", "DV", "CK", "CV", "BK", "BV", "POLICY"] [] (some (kernel 3 2 3 2 4 2)) fun s dims ts => do
    let [dk, dv, ck, cv, bk, bv, policy] ← ["DK", "DV", "CK", "CV", "BK", "BV", "POLICY"].mapM (nat s)
      | throw "unreachable"
    -- The registered wrapper is the FP32 policy-0 copy; the quantized policies store uint8 codes.
    unless policy == 0 && dk > 0 && dv > 0 && ck == dk && cv == dv && dk ≤ bk && dv ≤ bv do
      throw "kv_cache_filling registers POLICY = 0 with CK = DK, CV = DV inside one tile"
    let jobs := dims.headD 0
    expectGrid dims [jobs]
    let [k, v, kc, vc, ksz, vsz, src, dst] := ts | throw "expected eight inputs"
    unless [k, v, kc, vc, ksz, vsz].all (·.dtype == .fp32) && elementCount k.shape % dk == 0 &&
        elementCount v.shape * dk == elementCount k.shape * dv &&
        elementCount kc.shape % dk == 0 && elementCount vc.shape * dk == elementCount kc.shape * dv do
      throw "kv_cache_filling expects FP32 [rows, DK] and [rows, DV] states and caches"
    need src .int64 jobs "SRC"
    need dst .int64 jobs "DST"
    return (kernel dk dv ck cv bk bv,
      [⟨"KC", .fp32, kc.shape, Bool.true⟩, ⟨"VC", .fp32, vc.shape, Bool.true⟩])

private def maskedSelectEntry (kernel : Nat → Nat → QKernel) : FileEntry :=
  entry ["inp_ptr", "select_mask_ptr", "prefix_sum_ptr"] ["out_ptr"] ["BLOCK_SIZE"] ["n_elements"]
    none fun s dims ts => do
    let n ← nat s "n_elements"
    let b ← nat s "BLOCK_SIZE"
    unless n > 0 && b > 0 do throw "masked_select expects positive n_elements and BLOCK_SIZE"
    expectGrid dims [cdiv n b]
    let [inp, mask, psum] := ts | throw "expected inp_ptr, select_mask_ptr and prefix_sum_ptr"
    need inp .fp32 n "inp_ptr"
    need mask .bool n "select_mask_ptr"
    need psum .int64 n "prefix_sum_ptr"
    let selected := (mask.data.toList.filter (· != 0)).length
    return (kernel n b, [⟨"out_ptr", .fp32, [selected], Bool.false⟩])

private def matrixTransposeEntry (kernel : Nat → Nat → Nat → Nat → Nat → Nat → QKernel) : FileEntry :=
  entry ["M"] ["Out"] ["SIZE_M", "D_HEAD"]
    ["matrix_stridex", "matrix_stridey", "out_stridex", "out_stridey"] none fun s dims ts => do
    let [m, d, sx, sy, ox, oy] ← ["SIZE_M", "D_HEAD", "matrix_stridex", "matrix_stridey",
      "out_stridex", "out_stridey"].mapM (nat s) | throw "unreachable"
    unless m > 0 && d > 0 && [sx, sy, ox, oy] == [d, 1, m, 1] do
      throw "matrix_transpose expects contiguous [SIZE_M, D_HEAD] input and [D_HEAD, SIZE_M] output"
    expectGrid dims [1]
    let [x] := ts | throw "expected M"
    checkInput x .fp16 [m, d]
    return (kernel m d sx sy ox oy, [⟨"Out", .fp16, [d, m], Bool.false⟩])

private def nestedLoopsEntry (kernel : Nat → Nat → Nat → QKernel) : FileEntry :=
  entry ["in_ptr", "out_ptr"] ["out_ptr"] [] ["stride_m", "stride_n", "n_elements"] none
    fun s dims ts => do
    let [sm, sn, n] ← ["stride_m", "stride_n", "n_elements"].mapM (nat s) | throw "unreachable"
    unless n > 0 && sn == 1 && sm > 0 && n % sm == 0 do
      throw "nested_loops_processing expects a contiguous [rows, stride_m] matrix"
    expectGrid dims [1]
    let [x, out] := ts | throw "expected in_ptr and out_ptr"
    checkInput x .int32 [n / sm, sm]
    checkInput out .int32 [n / sm, sm]
    return (kernel sm sn n, [⟨"out_ptr", .int32, [n / sm, sm], Bool.true⟩])

private def reversedCumsumEntry (kernel : Nat → Nat → Nat → QKernel) : FileEntry :=
  entry (typedFloat := Bool.true) ["s"] ["z"] ["s_s_h", "s_s_t", "s_s_d", "T", "S", "BT", "BS"] [] none fun s dims ts => do
    let [sh, st, sd, t, f, bt, bs] ← ["s_s_h", "s_s_t", "s_s_d", "T", "S", "BT", "BS"].mapM (nat s)
      | throw "unreachable"
    unless t > 0 && f > 0 && bt > 0 && bs == ReversedCumsum.BS && [sh, st, sd] == [t * f, f, 1] do
      throw "reversed_cumsum expects BS = 32 and contiguous [B*H, T, S] tensors"
    let bh := dims.getD 1 0
    expectGrid dims [cdiv f bs, bh]
    let [x] := ts | throw "expected s"
    need x .fp32 (bh * t * f) "s"
    return (kernel t f bt, [⟨"z", .fp32, [bh, t, f], Bool.false⟩])

private def varLenCopyEntry (kernel : Nat → QKernel) : FileEntry :=
  entry ["old_a_start", "old_a_len", "old_a_location", "new_a_start", "new_a_location"]
    ["new_a_location"] ["BLOCK_SIZE"] [] (some (kernel 4)) fun s dims ts => do
    let b ← nat s "BLOCK_SIZE"
    unless b > 0 do throw "var_len_copy expects a positive BLOCK_SIZE"
    let segments := dims.headD 0
    expectGrid dims [segments]
    let [os, ol, src, ns, dst] := ts | throw "expected five inputs"
    need os .int32 segments "old_a_start"
    need ol .int32 segments "old_a_len"
    need ns .int32 segments "new_a_start"
    unless src.dtype == DType.fp32 && dst.dtype == DType.fp32 do throw "locations must be FP32"
    return (kernel b, [⟨"new_a_location", .fp32, dst.shape, Bool.true⟩])

/-! ### Complete Family B2 registry (one primary entrypoint per runnable task) -/

def familyB2 : List (String × ExampleBinding FileEntry) := [
  ("adam_update_triton", bind_bench% w_adam_update_triton => adamEntry),
  ("cache_transform_triton", bind_bench% w_cache_transform_triton => cacheTransformEntry),
  ("chunk_cumsum_vector", bind_bench% w_chunk_cumsum_vector => chunkCumsumVectorEntry),
  ("decay_cumsum", bind_bench% w_decay_cumsum => decayCumsumEntry),
  ("destindex_copy", bind_bench% w_destindex_copy => destindexEntry Bool.true),
  ("destindex_copy_kv1", bind_bench% w_destindex_copy_kv1 => destindexEntry Bool.true),
  ("destindex_copy_kv2", bind_bench% w_destindex_copy_kv2 => fun k =>
    destindexEntry Bool.false fun kb kh kd ob oh od heads _ bd bh => k kb kh kd ob oh od heads bd bh),
  ("embedding_triton_kernel", bind_bench% w_embedding_triton_kernel => embeddingEntry),
  ("index_select_bwd", bind_bench% w_index_select_bwd => indexSelectBwdEntry),
  ("index_select_cat", bind_bench% w_index_select_cat => indexSelectCatEntry),
  ("kcache_copy_triton", bind_bench% w_kcache_copy_triton => kcacheCopyEntry),
  ("kv_cache_copy", bind_bench% w_kv_cache_copy => kvCacheCopyEntry),
  ("kv_cache_filling", bind_bench% w_kv_cache_filling => kvCacheFillingEntry),
  ("masked_select", bind_bench% w_masked_select => maskedSelectEntry),
  ("matrix_transpose", bind_bench% w_matrix_transpose => matrixTransposeEntry),
  ("nested_loops_processing", bind_bench% w_nested_loops_processing => nestedLoopsEntry),
  ("reversed_cumsum", bind_bench% w_reversed_cumsum => reversedCumsumEntry),
  ("var_len_copy", bind_bench% w_var_len_copy => varLenCopyEntry)]

#guard validateFileRegistry (familyB2.map fun (name, binding) => (name, binding.entry)) == .ok ()

end VeriTile.Interp.Run.Examples.FamilyB2
