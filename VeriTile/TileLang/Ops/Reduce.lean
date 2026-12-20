import VeriTile.TileLang.Ops.Write

/-! A5.5 (#99). Contracts of `T.reduce_sum`, `T.reduce_max`, `T.reduce_min`, `T.reduce_abssum`,
`T.reduce_absmax`, `T.cumsum`, `T.fill` and `T.clear`.

Signed by the owner on 2026-12-19 (A5.5, #99, owner list 52 item 8; P95-2 (b)): the theorems
whose docstrings begin "Signed", and the definitions in their definition closure (docstrings
beginning "Frozen"). Not signed: the builder section (`reduceBuilder`, `cumsumBuilder`,
`fillBuilder`, `clearBuilder`, `reduceLibrary`) and the private `fillValue`, so the `T.fill`
literal ranges are checked outside the signed rows, and the lemmas without a "Signed"
docstring.

Each contract is a `writeContract`: its precondition reads only the operands, and it writes
values computed from the memory it starts in. A reduction or a scan reads every input before
it writes, so an in-place `T.cumsum` (`dst` = `src`) scans the old contents.

Values. The reductions and the scan admit floating dtypes only and compute on the real model of
the floating carriers (`WithBot ℝ`): no rounding, as everywhere in the current model, so the
statements claim no IEEE or GPU behaviour. A cell that does not hold the region's dtype reads as
`⊥`, and `⊥` propagates through every operation (`lift₂`). Integer and boolean reductions fail
(a deliberate narrowing: the pinned `T.reduce_*` also accept integers, whose int32 wrapping the
model does not state).

Order. A reduction folds its inputs from the lowest index of `dim` to the highest, starting from
the first input (`ReduceKind.fold`); with `clear = false` it then combines the old output with
that result, as the pinned `reduce_sum` docstring describes (reduce into a temporary, then add).
`T.cumsum` folds `src[…, 0..i, …]` upwards, or `src[…, n-1 down to i, …]` with `reverse`.
A reduction over an empty `dim` fails: max and min have no value for it in the model.

Spaces. As in the pinned `reduce` (`tilelang/language/reduce_op.py` L112–180 for shared and
fragment buffers, L88–100 for local ones), a reduction admits shared or fragment input and
output, or local input and output. `T.cumsum` admits shared and fragment buffers. A contract
also needs an agent in a CTA that sees the buffers it reads and writes, and an output region whose index
tuples reach distinct cells.

Pinned sources: TileLang `35850c06`, `tilelang/language/reduce_op.py` (shape check L74–75,
`dim` normalisation L13–16), `tilelang/cuda/language/reduce_op.py` (defaults of max, min,
absmax), `tilelang/language/scan_op.py` (`_prepare_scan_args`), `tilelang/language/fill_op.py`
(`clear` is `fill(buffer, 0)`). -/
namespace VeriTile.TileLang.Ops
open Lean VeriTile.Dist
open VeriTile.Triton (MemCell FloatDType TileDType BlockState)

/-! ## Floating values -/

/-- Frozen (A5.2, #96). The floating dtypes. -/
def floatDType? : TileDType → Option FloatDType
  | .real => some .real
  | .fp32 => some .fp32
  | .fp16 => some .fp16
  | .bf16 => some .bf16
  | .f8e4 => some .f8e4
  | .f8e5 => some .f8e5
  | _ => none

/-- Frozen (A5.2, #96). A cell read at a floating dtype; `⊥` when the cell holds another dtype. -/
def readFloat (f : FloatDType) (c : MemCell) : WithBot ℝ :=
  ((c.readAs f.toTileDType).map f.toWithBot).getD ⊥

/-- Frozen (A5.2, #96). A floating value stored at a floating dtype. -/
def floatCell (f : FloatDType) (x : WithBot ℝ) : MemCell :=
  .of f.toTileDType (f.ofWithBot x)

/-- Frozen (A5.5, #99). A binary operation on reals, lifted so that `⊥` propagates. -/
def lift₂ (op : ℝ → ℝ → ℝ) (x y : WithBot ℝ) : WithBot ℝ :=
  Option.map₂ op x y

/-! ## Reductions -/

/-- Frozen (A5.5, #99). The admitted reductions. `absmax` is beyond #99's list because A3.6 (#88)
admits `T.reduce_absmax`. -/
inductive ReduceKind where
  | sum | max | min | abssum | absmax
  deriving DecidableEq, Repr

/-- Frozen (A5.5, #99). The map applied to each input: the absolute value for `abssum` and `absmax`. -/
noncomputable def ReduceKind.pre : ReduceKind → ℝ → ℝ
  | .abssum | .absmax => fun x => |x|
  | _ => id

/-- Frozen (A5.5, #99). The combining operation. -/
noncomputable def ReduceKind.op : ReduceKind → ℝ → ℝ → ℝ
  | .sum | .abssum => (· + ·)
  | .max | .absmax => Max.max
  | .min => Min.min

/-- Frozen (A5.5, #99). The reduction of a list, left to right from its first element. -/
noncomputable def ReduceKind.fold (kind : ReduceKind) : List (WithBot ℝ) → WithBot ℝ
  | [] => ⊥
  | x :: xs => xs.foldl (fun acc y => lift₂ kind.op acc (y.map kind.pre)) (x.map kind.pre)

/-- Frozen (A5.5, #99). The cells of a region at its point indices. -/
def regionCells (r : Expr.Region) : Set Addr :=
  {p | ∃ o ∈ Expr.indices r.extents, r.pointAddr o = p}

/-- Frozen (A5.5, #99). The first point index of a region that reaches cell `p`. -/
def pointIndex? (r : Expr.Region) (p : Addr) : Option (List Nat) :=
  (Expr.indices r.extents).find? fun o => r.pointAddr o = p

/-- Frozen (A5.5, #99). The spaces a reduction admits (input, output). -/
def reduceSpaces : Space → Space → Bool
  | .shared _, .shared _ | .shared _, .fragment _ | .fragment _, .shared _
  | .fragment _, .fragment _ | .local _ _, .local _ _ => true
  | _, _ => false

/-- Frozen (A5.5, #99). The index of the input element `j` along `dim` for the output index `o`: `j`
inserted at `dim` when the output drops `dim`, otherwise `j` in place of the 0 at `dim`. -/
def reduceSrcIdx (src dst : Expr.Region) (dim : Nat) (o : List Nat) (j : Nat) : List Nat :=
  if dst.axes.length < src.axes.length then o.insertIdx dim j else o.set dim j

/-- Frozen (A5.5, #99). The inputs of output index `o`, in increasing order along `dim`. -/
def reduceInputs (src dst : Expr.Region) (dim : Nat) (f : Addr → MemCell) (o : List Nat) :
    List (WithBot ℝ) :=
  (List.range (src.extents.getD dim 0)).map fun j =>
    readFloat ((floatDType? src.dtype).getD .real) (f (src.pointAddr (reduceSrcIdx src dst dim o j)))

/-- Frozen (A5.5, #99). The value a reduction writes at output index `o` from memory `f`: the fold of
its inputs, combined with the old output last when `clear` is false. -/
noncomputable def reduceValue (kind : ReduceKind) (src dst : Expr.Region) (dim : Nat)
    (clear : Bool) (f : Addr → MemCell) (o : List Nat) : MemCell :=
  let fd := (floatDType? dst.dtype).getD .real
  let r := kind.fold (reduceInputs src dst dim f o)
  floatCell fd (if clear then r else lift₂ kind.op (readFloat fd (f (dst.pointAddr o))) r)

/-- Frozen (A5.5, #99). The cells a reduction reads: its inputs, and its outputs when `clear` is false. -/
def reduceReads (src dst : Expr.Region) (dim : Nat) (clear : Bool) : Set Addr :=
  {q | ∃ o ∈ Expr.indices dst.extents,
    (∃ j ∈ List.range (src.extents.getD dim 0), src.pointAddr (reduceSrcIdx src dst dim o j) = q) ∨
      (clear = false ∧ dst.pointAddr o = q)}

/-- Frozen (A5.5, #99). The precondition of a reduction, on its operands only. -/
def ReduceOk (agent : Agent) (src dst : Expr.Region) (dim : Nat) : Prop :=
  dim < src.axes.length ∧
    (dst.axes.map (·.extent) = (src.axes.map (·.extent)).eraseIdx dim ∨
      dst.axes.map (·.extent) = (src.axes.map (·.extent)).set dim 1) ∧
    0 < src.extents.getD dim 0 ∧
    (floatDType? src.dtype).isSome ∧ (floatDType? dst.dtype).isSome ∧
    reduceSpaces src.base.space dst.base.space ∧
    agent.cta?.isSome ∧ ViewName.Visible agent src.base ∧ ViewName.Visible agent dst.base ∧
    ((Expr.indices dst.extents).map dst.pointAddr).Nodup

instance (agent : Agent) (src dst : Expr.Region) (dim : Nat) :
    Decidable (ReduceOk agent src dst dim) := by
  unfold ReduceOk; infer_instance

/-- Frozen (A5.5, #99). The contract of `T.reduce_<kind>(buffer, out, dim, clear)` on resolved
operands, with the order of `ReduceKind.fold`. -/
noncomputable def reduceContract (kind : ReduceKind) (agent : Agent) (src dst : Expr.Region)
    (dim : Nat) (clear : Bool) : Contract :=
  writeContract agent (ReduceOk agent src dst dim) (reduceReads src dst dim clear) (regionCells dst)
    fun f p => match pointIndex? dst p with
      | some o => reduceValue kind src dst dim clear f o
      | none => f p

/-! ## Scan -/

/-- Frozen (A5.5, #99). The positions along `dim` that the scan adds for position `i` of `n`, in order:
`0, …, i`, or with `reverse` `n - 1, …, i`. -/
def cumsumOrder (n i : Nat) (reverse : Bool) : List Nat :=
  if reverse then (List.range (n - i)).map (n - 1 - ·) else List.range (i + 1)

/-- Frozen (A5.5, #99). The value the scan writes at index `o` from memory `f`. -/
noncomputable def cumsumValue (src dst : Expr.Region) (dim : Nat) (reverse : Bool)
    (f : Addr → MemCell) (o : List Nat) : MemCell :=
  floatCell ((floatDType? dst.dtype).getD .real) <| ReduceKind.sum.fold <|
    (cumsumOrder (src.extents.getD dim 0) (o.getD dim 0) reverse).map fun j =>
      readFloat ((floatDType? src.dtype).getD .real) (f (src.pointAddr (o.set dim j)))

/-- Frozen (A5.5, #99). The cells the scan reads. -/
def cumsumReads (src dst : Expr.Region) (dim : Nat) (reverse : Bool) : Set Addr :=
  {q | ∃ o ∈ Expr.indices dst.extents,
    ∃ j ∈ cumsumOrder (src.extents.getD dim 0) (o.getD dim 0) reverse, src.pointAddr (o.set dim j) = q}

/-- Frozen (A5.5, #99). The spaces the scan admits. -/
def scanSpace : Space → Bool
  | .shared _ | .fragment _ => true
  | _ => false

/-- Frozen (A5.5, #99). The precondition of the scan, on its operands only (`_prepare_scan_args`: `dim`
in range, equal shapes). -/
def CumsumOk (agent : Agent) (src dst : Expr.Region) (dim : Nat) : Prop :=
  dim < src.axes.length ∧ dst.axes.map (·.extent) = src.axes.map (·.extent) ∧
    (floatDType? src.dtype).isSome ∧ (floatDType? dst.dtype).isSome ∧
    scanSpace src.base.space ∧ scanSpace dst.base.space ∧
    agent.cta?.isSome ∧ ViewName.Visible agent src.base ∧ ViewName.Visible agent dst.base ∧
    ((Expr.indices dst.extents).map dst.pointAddr).Nodup

instance (agent : Agent) (src dst : Expr.Region) (dim : Nat) :
    Decidable (CumsumOk agent src dst dim) := by
  unfold CumsumOk; infer_instance

/-- Frozen (A5.5, #99). The contract of `T.cumsum(src, dst, dim, reverse)` on resolved operands: an
inclusive scan along `dim` in the order of `cumsumOrder`. -/
noncomputable def cumsumContract (agent : Agent) (src dst : Expr.Region) (dim : Nat)
    (reverse : Bool) : Contract :=
  writeContract agent (CumsumOk agent src dst dim) (cumsumReads src dst dim reverse) (regionCells dst)
    fun f p => match pointIndex? dst p with
      | some o => cumsumValue src dst dim reverse f o
      | none => f p

/-! ## Fill and clear -/

/-- Frozen (A5.5, #99). The precondition of a fill: the value has the buffer's dtype (the builder
converts it), and the agent lies in a CTA and sees the buffer. -/
def FillOk (agent : Agent) (buffer : Expr.Region) (value : MemCell) : Prop :=
  value.1 = buffer.dtype ∧ agent.cta?.isSome ∧ ViewName.Visible agent buffer.base

instance (agent : Agent) (buffer : Expr.Region) (value : MemCell) :
    Decidable (FillOk agent buffer value) := by
  unfold FillOk; infer_instance

/-- Frozen (A5.5, #99). The contract of `T.fill(buffer, value)` with the value converted to the
buffer's dtype: every cell of the buffer receives it. -/
noncomputable def fillContract (agent : Agent) (buffer : Expr.Region) (value : MemCell) :
    Contract :=
  writeContract agent (FillOk agent buffer value) ∅ buffer.cells fun _ _ => value

/-- Frozen (A5.5, #99). The contract of `T.clear(buffer)`: the fill with the zero of the buffer's
dtype (`BlockState.defaultCarrier`), as the pinned `clear` is `fill(buffer, 0)`. -/
noncomputable def clearContract (agent : Agent) (buffer : Expr.Region) : Contract :=
  fillContract agent buffer (MemCell.of buffer.dtype (BlockState.defaultCarrier buffer.dtype))

/-! ## Soundness -/

private theorem visible_pointAddr {agent : Agent} {r : Expr.Region}
    (h : ViewName.Visible agent r.base) (o : List Nat) : ViewName.Visible agent (r.pointAddr o) :=
  h

private theorem cta_of_isSome {agent : Agent} (h : agent.cta?.isSome) : ∃ c, agent.cta? = some c :=
  Option.isSome_iff_exists.1 h

private theorem pointIndex?_of_mem {r : Expr.Region} {p : Addr} (hp : p ∈ regionCells r) :
    ∃ o, pointIndex? r p = some o ∧ o ∈ Expr.indices r.extents ∧ r.pointAddr o = p := by
  obtain ⟨o₀, ho₀, rfl⟩ := hp
  cases h : pointIndex? r (r.pointAddr o₀) with
  | none =>
    exact absurd (List.find?_eq_none.1 h o₀ ho₀) (by simp)
  | some o =>
    exact ⟨o, rfl, List.mem_of_find?_eq_some h, by simpa using List.find?_some h⟩

/-- With distinct cells, the cell of index `o` is reached first by `o`. -/
theorem pointIndex?_pointAddr {r : Expr.Region} (hnd : ((Expr.indices r.extents).map r.pointAddr).Nodup)
    {o : List Nat} (ho : o ∈ Expr.indices r.extents) : pointIndex? r (r.pointAddr o) = some o := by
  obtain ⟨o', h, ho', he⟩ := pointIndex?_of_mem ⟨o, ho, rfl⟩
  rw [h, List.inj_on_of_nodup_map hnd ho' ho he]

/-- Signed (A5.5, #99). -/
theorem reduceContract_sound (kind : ReduceKind) (agent : Agent) (src dst : Expr.Region)
    (dim : Nat) (clear : Bool) : (reduceContract kind agent src dst dim clear).Sound := by
  refine writeContract_sound (fun h => ⟨cta_of_isSome h.2.2.2.2.2.2.1, ?_⟩) ?_
  · rintro p ⟨o, -, rfl⟩
    exact visible_pointAddr h.2.2.2.2.2.2.2.2.1 o
  · intro f f' hf p hp
    obtain ⟨o, h, ho, -⟩ := pointIndex?_of_mem hp
    simp only [h, reduceValue, reduceInputs]
    have hin : ∀ j ∈ List.range (src.extents.getD dim 0),
        f (src.pointAddr (reduceSrcIdx src dst dim o j)) =
          f' (src.pointAddr (reduceSrcIdx src dst dim o j)) :=
      fun j hj => hf _ ⟨o, ho, Or.inl ⟨j, hj, rfl⟩⟩
    rw [List.map_congr_left fun j hj => congrArg _ (hin j hj)]
    cases clear
    · simp only [hf _ ⟨o, ho, Or.inr ⟨rfl, rfl⟩⟩]
    · rfl

/-- Signed (A5.5, #99). -/
theorem cumsumContract_sound (agent : Agent) (src dst : Expr.Region) (dim : Nat)
    (reverse : Bool) : (cumsumContract agent src dst dim reverse).Sound := by
  refine writeContract_sound (fun h => ⟨cta_of_isSome h.2.2.2.2.2.2.1, ?_⟩) ?_
  · rintro p ⟨o, -, rfl⟩
    exact visible_pointAddr h.2.2.2.2.2.2.2.2.1 o
  · intro f f' hf p hp
    obtain ⟨o, h, ho, -⟩ := pointIndex?_of_mem hp
    simp only [h, cumsumValue]
    rw [List.map_congr_left fun j hj => congrArg _ (hf _ ⟨o, ho, j, hj, rfl⟩)]

/-- Signed (A5.5, #99). -/
theorem fillContract_sound (agent : Agent) (buffer : Expr.Region) (value : MemCell) :
    (fillContract agent buffer value).Sound :=
  writeContract_sound
    (fun h => ⟨cta_of_isSome h.2.1, fun p hp =>
      (ViewName.visible_iff_accessible agent p).2
        ((Expr.Region.space_of_mem_cells hp) ▸ (ViewName.visible_iff_accessible agent _).1 h.2.2)⟩)
    (fun _ _ _ _ _ => rfl)

/-- Signed (A5.5, #99). -/
theorem clearContract_sound (agent : Agent) (buffer : Expr.Region) :
    (clearContract agent buffer).Sound :=
  fillContract_sound agent buffer _

/-! ## Failures -/

/-- Signed (A5.5, #99). A reduction whose output shape is neither the input shape without
`dim` nor the input shape with `dim` set to 1 fails (pinned `tilelang/language/reduce_op.py`
L74–75), for `dim` below the rank; the builder normalises a negative `dim` (L13–16). -/
theorem reduceContract_shape_fails (kind : ReduceKind) (agent : Agent) {src dst : Expr.Region}
    {dim : Nat} (clear : Bool)
    (h₁ : dst.axes.map (·.extent) ≠ (src.axes.map (·.extent)).eraseIdx dim)
    (h₂ : dst.axes.map (·.extent) ≠ (src.axes.map (·.extent)).set dim 1) (σ : DistState) :
    (reduceContract kind agent src dst dim clear).run σ = none :=
  Contract.run_eq_none_of_not_pre _ fun h => h.2.1.elim h₁ h₂

/-- Signed (A5.5, #99). A reduction succeeds exactly when its precondition on the operands holds. -/
theorem reduceContract_run_isSome (kind : ReduceKind) (agent : Agent) (src dst : Expr.Region)
    (dim : Nat) (clear : Bool) (σ : DistState) :
    ((reduceContract kind agent src dst dim clear).run σ).isSome ↔ ReduceOk agent src dst dim := by
  simp [Contract.run, reduceContract, writeContract]

/-- Signed (A5.5, #99). The scan succeeds exactly when its precondition on the operands holds. -/
theorem cumsumContract_run_isSome (agent : Agent) (src dst : Expr.Region) (dim : Nat)
    (reverse : Bool) (σ : DistState) :
    ((cumsumContract agent src dst dim reverse).run σ).isSome ↔ CumsumOk agent src dst dim := by
  simp [Contract.run, cumsumContract, writeContract]

/-! ## Reads -/

/-- Signed (A5.5, #99). After a reduction, each output cell holds the value of `reduceValue`: the fold of its
inputs from the lowest index of `dim` upwards, combined last with the old output when `clear`
is false. -/
theorem reduceContract_read (kind : ReduceKind) (agent : Agent) {src dst : Expr.Region}
    {dim : Nat} {clear : Bool} {σ σ' : DistState}
    (h : (reduceContract kind agent src dst dim clear).run σ = some σ')
    {o : List Nat} (ho : o ∈ Expr.indices dst.extents) :
    σ'.cell (dst.pointAddr o) = reduceValue kind src dst dim clear σ.cell o := by
  obtain ⟨hok, rfl⟩ := writeContract_run h
  rw [overlay_cell_of_mem σ _ (show dst.pointAddr o ∈ regionCells dst from ⟨o, ho, rfl⟩)]
  simp only [pointIndex?_pointAddr hok.2.2.2.2.2.2.2.2.2 ho]

/-- Signed (A5.5, #99). After a scan, each output cell holds the value of `cumsumValue`. -/
theorem cumsumContract_read (agent : Agent) {src dst : Expr.Region} {dim : Nat}
    {reverse : Bool} {σ σ' : DistState}
    (h : (cumsumContract agent src dst dim reverse).run σ = some σ')
    {o : List Nat} (ho : o ∈ Expr.indices dst.extents) :
    σ'.cell (dst.pointAddr o) = cumsumValue src dst dim reverse σ.cell o := by
  obtain ⟨hok, rfl⟩ := writeContract_run h
  rw [overlay_cell_of_mem σ _ (show dst.pointAddr o ∈ regionCells dst from ⟨o, ho, rfl⟩)]
  simp only [pointIndex?_pointAddr hok.2.2.2.2.2.2.2.2.2 ho]

/-- Signed (A5.5, #99). After a fill, every cell of the buffer holds the value. -/
theorem fillContract_read (agent : Agent) {buffer : Expr.Region} {value : MemCell}
    {σ σ' : DistState} (h : (fillContract agent buffer value).run σ = some σ')
    {p : Addr} (hp : p ∈ buffer.cells) : σ'.cell p = value := by
  obtain ⟨-, rfl⟩ := writeContract_run h
  exact overlay_cell_of_mem σ _ hp

/-- Signed (A5.5, #99). After a clear, every cell of the buffer holds the zero of its dtype
(`BlockState.defaultCarrier`: 0, `false` for `bool`). -/
theorem clearContract_read (agent : Agent) {buffer : Expr.Region} {σ σ' : DistState}
    (h : (clearContract agent buffer).run σ = some σ') {p : Addr} (hp : p ∈ buffer.cells) :
    σ'.cell p = MemCell.of buffer.dtype (BlockState.defaultCarrier buffer.dtype) :=
  fillContract_read agent h hp

/-! ## Builders -/

private def regionOperand (names : List (Name × Expr.Scalar)) : Option Value → Except String Expr.Region
  | some (.ident n) => match names.lookup n with
    | some (.region r) => .ok r
    | _ => .error s!"{n} is not a buffer in scope"
  -- shortcut: slices and other buffer expressions do not resolve yet; add them with a client that needs them
  | _ => .error "a buffer operand must be a buffer name"

/-- A `dim` operand: a literal, or a negated literal counted from the rank as in Python. -/
private def dimOperand (rank : Nat) (default : Int) (v : Option Value) : Except String Nat := do
  let d : Int ← match v with
    | none => pure default
    | some (.integer n) => pure n
    | some (.neg (.integer n)) => pure (-(n : Int))
    | some _ => throw "dim must be an integer literal"
  let d := if d < 0 then rank + d else d
  unless 0 ≤ d do throw "dim below the rank"
  return d.toNat

private def boolOperand (default : Bool) : Option Value → Except String Bool
  | none => .ok default
  | some (.boolean b) => .ok b
  | some _ => .error "expected a boolean literal"

/-- Maximum finite integer magnitude accepted by TVM `0215a96c` `FloatImm` (`src/ir/expr.cc:100-145`,
`src/support/limits.h:28-46`) for each floating dtype.
Note: TVM `0215a96c` `src/support/limits.h:32` writes `kMaxBFloat16 = 3.895313892515354759047080037148786688e38`
(missing a `3` relative to IEEE bfloat16 max finite `(2^8 - 1) * 2^120 ≈ 3.38953e38`); on integer
literals `tvm_ffi` already bounds inputs to `[-2^63, 2^63)`, where both agree identically. -/
private def floatFillMax : FloatDType → Int
  | .fp16 => 65504
  | .bf16 => 338953138925153547590470800371487866880
  | .fp32 | .real => 340282346638528859811704183484516925440
  | .f8e4 => 448
  | .f8e5 => 57344

/-- A fill value: an integer literal, possibly negated, in the buffer's dtype and range.
At pinned TileLang `35850c06` + TVM `0215a96c`, `tvm_ffi` rejects any Python `int` outside
`[-2^63, 2^63)` (`OverflowError` before `Fill` runs), `IntImm` rejects int32 literals outside
`[-2^31, 2^31)`, and `FloatImm` rejects float literals whose magnitude exceeds the dtype's
finite maximum (`src/ir/expr.cc:70-145`, `src/support/limits.h:28-46`). -/
private def fillValue (dst : Expr.Region) (v : Option Value) : Except String MemCell := do
  let i : Int ← match v with
    | some (.integer n) => pure (n : Int)
    | some (.neg (.integer n)) => pure (-(n : Int))
    -- shortcut: decimal and computed fill values do not resolve yet; add them with a client that needs them
    | _ => throw "fill value must be an integer literal"
  unless -9223372036854775808 ≤ i && i < 9223372036854775808 do
    throw "fill value outside the int64 range"
  match floatDType? dst.dtype, dst.dtype with
  | some f, _ =>
    let bound := floatFillMax f
    unless -bound ≤ i && i ≤ bound do
      throw "fill value outside the float dtype range"
    return floatCell f (some (i : ℝ))
  | none, .int =>
    -- the pinned `Fill` casts the literal to int32 and the constant fold raises out of range (#99)
    unless dst.int64 || (-2147483648 ≤ i && i < 2147483648) do
      throw "fill value outside the int32 range"
    return MemCell.of .int i
  | _, _ => throw "fill value does not convert to the buffer dtype"

/-- UNSIGNED. The builder of `T.reduce_<kind>`: `dim` defaults to -1 and `clear` to true
(`T.reduce_abssum` has no `clear`). -/
noncomputable def reduceBuilder (kind : ReduceKind) : Builder := fun agent names c => do
  let src ← regionOperand names (c.operand? `buffer)
  let dst ← regionOperand names (c.operand? `out)
  let dim ← dimOperand src.axes.length (-1) (c.operand? `dim)
  let clear ← boolOperand true (c.operand? `clear)
  return reduceContract kind agent src dst dim clear

/-- UNSIGNED. The builder of `T.cumsum`: `dst` defaults to `src`, `dim` to 0, `reverse` to
false. -/
noncomputable def cumsumBuilder : Builder := fun agent names c => do
  let src ← regionOperand names (c.operand? `src)
  let dst ← match c.operand? `dst with
    | none => pure src
    | v => regionOperand names v
  let dim ← dimOperand src.axes.length 0 (c.operand? `dim)
  let reverse ← boolOperand false (c.operand? `reverse)
  return cumsumContract agent src dst dim reverse

/-- UNSIGNED. The builder of `T.fill`. -/
noncomputable def fillBuilder : Builder := fun agent names c => do
  let buffer ← regionOperand names (c.operand? `buffer)
  return fillContract agent buffer (← fillValue buffer (c.operand? `value))

/-- UNSIGNED. The builder of `T.clear`. -/
noncomputable def clearBuilder : Builder := fun agent names c => do
  return clearContract agent (← regionOperand names (c.operand? `buffer))

/-- UNSIGNED. The A5.5 library entries. -/
noncomputable def reduceLibrary : Library
  | `T.reduce_sum => some (reduceBuilder .sum)
  | `T.reduce_max => some (reduceBuilder .max)
  | `T.reduce_min => some (reduceBuilder .min)
  | `T.reduce_abssum => some (reduceBuilder .abssum)
  | `T.reduce_absmax => some (reduceBuilder .absmax)
  | `T.cumsum => some cumsumBuilder
  | `T.fill => some fillBuilder
  | `T.clear => some clearBuilder
  | _ => none

end VeriTile.TileLang.Ops
