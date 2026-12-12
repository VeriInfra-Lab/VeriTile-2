import bench.equiv.softmax_fusion.Exec

/-! # `GridAccessFrame` and `Independent` witnesses for softmax fusion (V3.1 / #249)

Constructs `GridAccessFrame` and `GridAccessFrame.Independent` witnesses over
arbitrary multi-row grids `rowGrid M` (`0 < B`, arbitrary `RoundingModel R`) for:

* the four separate passes (`maxAlg`, `expAlg`, `sumAlg`, `divAlg`),
* their 4-pass staged composition (`fourPassStagedAlg`),
* the on-chip fused kernel (`fusedAlg`) and negative control (`fusedNoMaxAlg`),
* the reused `OnlineSoftmax` batch and online kernels (`reusedBatchStableAlg`,
  `reusedOnlineSoftmaxAlg`) and `SoftmaxStable` erased kernel at `R = .triv`.
-/

namespace VeriTile.Bench.Equiv.SoftmaxFusion
open VeriTile VeriTile.Triton VeriTile.Equiv VeriTile.Dist
open VeriTile.Triton.TiledSoftmax
noncomputable section

attribute [local simp] ComputeOp.toAlgorithm? ComputeDType.eraseDType

@[simp] theorem withGridIndex_pids_zero {M : Nat} (s : BlockState) (i : GridIndex (rowGrid M)) :
    (s.withGridIndex i).pids 0 = rowPid i := rfl

@[simp] theorem withGridIndex_mem {M : Nat} (s : BlockState) (i : GridIndex (rowGrid M)) :
    (s.withGridIndex i).mem = s.mem := rfl

/-! ## Generic `evalAgrees` and `stmtsFoot` helpers -/

/-- Whether an expression is a plain register reference (whose `evalOpR` is exact for all `R`). -/
private def IsRefOp : {d : TileDType} → {sh : TileShape} → Op d sh → Prop
  | _, _, .ref _ _ _ => True
  | _, _, _ => False

/-- An expression whose recursive sub-sites have no `FootprintInput` except `.ref`
addresses (no casts inside any address, mask, or control input). -/
private def OpRefFootprint : {d : TileDType} → {sh : TileShape} → Op d sh → Prop
  | _, _, .load _ (.region _ off) .none _ => IsRefOp off
  | _, _, .const _ | _, _, .constFloat _ _ | _, _, .constNat _ | _, _, .constInt _
  | _, _, .constBool _ | _, _, .negInf | _, _, .programId _ | _, _, .numPrograms _
  | _, _, .ref _ _ _ | _, _, .arange _ => True
  | _, _, .add _ _ a b | _, _, .sub _ _ a b | _, _, .mul _ _ a b | _, _, .div _ _ a b =>
      OpRefFootprint a ∧ OpRefFootprint b
  | _, _, .libdeviceExp a | _, _, .withPrecision _ _ a | _, _, .castFloat _ _ a
  | _, _, .reduceMax _ _ a | _, _, .reduceSum _ _ a => OpRefFootprint a
  | _, _, _ => False

private def StmtRefFootprint : Stmt → Prop
  | .assign _ _ _ e => OpRefFootprint e
  | .store _ _ (.region _ off) val .none => IsRefOp off ∧ OpRefFootprint val
  | _ => False

private def SiteRefFootprint : KernelSite → Prop
  | .stmt st => StmtRefFootprint st
  | .expr e => OpRefFootprint e

private theorem isRefOp_opRef : ∀ {d : TileDType} {sh : TileShape} (e : Op d sh),
    IsRefOp e → OpRefFootprint e
  | _, _, .ref _ _ _, _ => trivial
  | _, _, .const _, h | _, _, .constFloat _ _, h | _, _, .constNat _, h
  | _, _, .constInt _, h | _, _, .constBool _, h | _, _, .negInf, h
  | _, _, .programId _, h | _, _, .numPrograms _, h | _, _, .arange _, h
  | _, _, .load .., h | _, _, .add .., h | _, _, .sub .., h | _, _, .mul .., h
  | _, _, .div .., h | _, _, .libdeviceExp .., h | _, _, .withPrecision .., h
  | _, _, .castFloat .., h | _, _, .reduceMax .., h | _, _, .reduceSum .., h
  | _, _, .philox4x32 .., h | _, _, .uniform32 .., h | _, _, .rand .., h
  | _, _, .randTensor .., h | _, _, .broadcast .., h | _, _, .full .., h
  | _, _, .negFloat .., h | _, _, .absFloat .., h | _, _, .floatToInt .., h
  | _, _, .floatToNat .., h | _, _, .castNatToInt .., h | _, _, .castIntToNat .., h
  | _, _, .castRealToInt8 .., h | _, _, .decodeFloat8E5 .., h
  | _, _, .divRN .., h | _, _, .floorDiv .., h | _, _, .mod .., h
  | _, _, .bitAnd .., h | _, _, .bitOr .., h | _, _, .bitXor .., h
  | _, _, .shiftLeft .., h | _, _, .shiftRight .., h
  | _, _, .exp .., h | _, _, .libdeviceLog .., h | _, _, .libdeviceExpm1 .., h
  | _, _, .libdeviceTanh .., h | _, _, .libdeviceLog1p .., h | _, _, .exp2 .., h
  | _, _, .log .., h | _, _, .log2 .., h | _, _, .sigmoid .., h
  | _, _, .sqrt .., h | _, _, .rsqrt .., h | _, _, .libdeviceRsqrt .., h
  | _, _, .tanh .., h | _, _, .sin .., h | _, _, .cos .., h
  | _, _, .tan .., h | _, _, .atan .., h | _, _, .cosh .., h
  | _, _, .sinh .., h | _, _, .erf .., h | _, _, .minPosInf .., h
  | _, _, .lt .., h | _, _, .le .., h | _, _, .eq .., h
  | _, _, .gt .., h | _, _, .ge .., h | _, _, .ne .., h
  | _, _, .boolAnd .., h | _, _, .boolOr .., h | _, _, .boolNot .., h
  | _, _, .max2 .., h | _, _, .maximumFloat .., h | _, _, .minimumFloat .., h
  | _, _, .pow .., h | _, _, .libdevicePowi .., h
  | _, _, .where .., h | _, _, .ite .., h
  | _, _, .reduceMin .., h | _, _, .reduceMaxNat .., h | _, _, .reduceMaxInt .., h
  | _, _, .reduceSumBool .., h | _, _, .reduceSumTyped .., h | _, _, .reduceMaxTyped .., h
  | _, _, .scan .., h | _, _, .argMax .., h | _, _, .argMaxInt .., h
  | _, _, .argMaxTyped .., h | _, _, .indexedMaxValue .., h
  | _, _, .argMin .., h | _, _, .sort .., h
  | _, _, .dot .., h | _, _, .dotTyped .., h | _, _, .dotAcc .., h
  | _, _, .dotInt .., h | _, _, .transpose .., h | _, _, .reshape .., h
  | _, _, .remap .., h | _, _, .join .., h | _, _, .split .., h
  | _, _, .expandDim .., h | _, _, .ptrBase .., h | _, _, .ptrAdd .., h
  | _, _, .ptrSub .., h | _, _, .makeBlockPtr .., h | _, _, .makeBlockPtrDyn .., h
  | _, _, .makeBlockPtrDynOffsets .., h | _, _, .makeBlockPtrDynMetadata .., h
  | _, _, .advanceBlockPtr .., h | _, _, .advanceBlockPtrDyn .., h
  | _, _, .natToReal .., h | _, _, .intToReal .., h => False.elim h

private theorem isRefOp_eval (R : RoundingModel) : ∀ {d : TileDType} {sh : TileShape} (e : Op d sh),
    IsRefOp e → ∀ t, evalOpR R e t = evalOp e t
  | _, _, .ref _ _ _, _, _ => by rw [evalOpR.eq_def, evalOp.eq_def]
  | _, _, .const _, h, _ | _, _, .constFloat _ _, h, _ | _, _, .constNat _, h, _
  | _, _, .constInt _, h, _ | _, _, .constBool _, h, _ | _, _, .negInf, h, _
  | _, _, .programId _, h, _ | _, _, .numPrograms _, h, _ | _, _, .arange _, h, _
  | _, _, .load .., h, _ | _, _, .add .., h, _ | _, _, .sub .., h, _ | _, _, .mul .., h, _
  | _, _, .div .., h, _ | _, _, .libdeviceExp .., h, _ | _, _, .withPrecision .., h, _
  | _, _, .castFloat .., h, _ | _, _, .reduceMax .., h, _ | _, _, .reduceSum .., h, _
  | _, _, .philox4x32 .., h, _ | _, _, .uniform32 .., h, _ | _, _, .rand .., h, _
  | _, _, .randTensor .., h, _ | _, _, .broadcast .., h, _ | _, _, .full .., h, _
  | _, _, .negFloat .., h, _ | _, _, .absFloat .., h, _ | _, _, .floatToInt .., h, _
  | _, _, .floatToNat .., h, _ | _, _, .castNatToInt .., h, _ | _, _, .castIntToNat .., h, _
  | _, _, .castRealToInt8 .., h, _ | _, _, .decodeFloat8E5 .., h, _
  | _, _, .divRN .., h, _ | _, _, .floorDiv .., h, _ | _, _, .mod .., h, _
  | _, _, .bitAnd .., h, _ | _, _, .bitOr .., h, _ | _, _, .bitXor .., h, _
  | _, _, .shiftLeft .., h, _ | _, _, .shiftRight .., h, _
  | _, _, .exp .., h, _ | _, _, .libdeviceLog .., h, _ | _, _, .libdeviceExpm1 .., h, _
  | _, _, .libdeviceTanh .., h, _ | _, _, .libdeviceLog1p .., h, _ | _, _, .exp2 .., h, _
  | _, _, .log .., h, _ | _, _, .log2 .., h, _ | _, _, .sigmoid .., h, _
  | _, _, .sqrt .., h, _ | _, _, .rsqrt .., h, _ | _, _, .libdeviceRsqrt .., h, _
  | _, _, .tanh .., h, _ | _, _, .sin .., h, _ | _, _, .cos .., h, _
  | _, _, .tan .., h, _ | _, _, .atan .., h, _ | _, _, .cosh .., h, _
  | _, _, .sinh .., h, _ | _, _, .erf .., h, _ | _, _, .minPosInf .., h, _
  | _, _, .lt .., h, _ | _, _, .le .., h, _ | _, _, .eq .., h, _
  | _, _, .gt .., h, _ | _, _, .ge .., h, _ | _, _, .ne .., h, _
  | _, _, .boolAnd .., h, _ | _, _, .boolOr .., h, _ | _, _, .boolNot .., h, _
  | _, _, .max2 .., h, _ | _, _, .maximumFloat .., h, _ | _, _, .minimumFloat .., h, _
  | _, _, .pow .., h, _ | _, _, .libdevicePowi .., h, _
  | _, _, .where .., h, _ | _, _, .ite .., h, _
  | _, _, .reduceMin .., h, _ | _, _, .reduceMaxNat .., h, _ | _, _, .reduceMaxInt .., h, _
  | _, _, .reduceSumBool .., h, _ | _, _, .reduceSumTyped .., h, _ | _, _, .reduceMaxTyped .., h, _
  | _, _, .scan .., h, _ | _, _, .argMax .., h, _ | _, _, .argMaxInt .., h, _
  | _, _, .argMaxTyped .., h, _ | _, _, .indexedMaxValue .., h, _
  | _, _, .argMin .., h, _ | _, _, .sort .., h, _
  | _, _, .dot .., h, _ | _, _, .dotTyped .., h, _ | _, _, .dotAcc .., h, _
  | _, _, .dotInt .., h, _ | _, _, .transpose .., h, _ | _, _, .reshape .., h, _
  | _, _, .remap .., h, _ | _, _, .join .., h, _ | _, _, .split .., h, _
  | _, _, .expandDim .., h, _ | _, _, .ptrBase .., h, _ | _, _, .ptrAdd .., h, _
  | _, _, .ptrSub .., h, _ | _, _, .makeBlockPtr .., h, _ | _, _, .makeBlockPtrDyn .., h, _
  | _, _, .makeBlockPtrDynOffsets .., h, _ | _, _, .makeBlockPtrDynMetadata .., h, _
  | _, _, .advanceBlockPtr .., h, _ | _, _, .advanceBlockPtrDyn .., h, _
  | _, _, .natToReal .., h, _ | _, _, .intToReal .., h, _ => False.elim h

private theorem children_refFootprint_expr : ∀ {d : TileDType} {sh : TileShape} (e : Op d sh)
    {w : KernelSite}, OpRefFootprint e → w ∈ (KernelSite.expr e).children → SiteRefFootprint w
  | _, _, .const _, _, _, hw | _, _, .constFloat _ _, _, _, hw
  | _, _, .constNat _, _, _, hw | _, _, .constInt _, _, _, hw
  | _, _, .constBool _, _, _, hw | _, _, .negInf, _, _, hw
  | _, _, .programId _, _, _, hw | _, _, .numPrograms _, _, _, hw
  | _, _, .ref _ _ _, _, _, hw | _, _, .arange _, _, _, hw => by
    change _ ∈ [] at hw; cases hw
  | _, _, .add _ _ a b, w, hz, hw | _, _, .sub _ _ a b, w, hz, hw
  | _, _, .mul _ _ a b, w, hz, hw | _, _, .div _ _ a b, w, hz, hw => by
    change w ∈ [.expr a, .expr b] at hw
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hw
    rcases hw with rfl | rfl
    · exact hz.1
    · exact hz.2
  | _, _, .libdeviceExp a, w, hz, hw | _, _, .withPrecision _ _ a, w, hz, hw
  | _, _, .castFloat _ _ a, w, hz, hw | _, _, .reduceMax _ _ a, w, hz, hw
  | _, _, .reduceSum _ _ a, w, hz, hw => by
    change w ∈ [.expr a] at hw
    obtain rfl := List.mem_singleton.mp hw
    exact hz
  | _, _, .load _ mem mask _, w, hz, hw => by
    cases mem with
    | region reg off =>
      cases mask with
      | none =>
        change w ∈ [.expr off] at hw
        obtain rfl := List.mem_singleton.mp hw
        exact isRefOp_opRef off hz
      | mask _ | maskOther _ _ => exact False.elim hz
    | ptr _ | blockPtr _ _ => exact False.elim hz
  | _, _, .philox4x32 .., _, hz, _ | _, _, .uniform32 .., _, hz, _
  | _, _, .rand .., _, hz, _ | _, _, .randTensor .., _, hz, _
  | _, _, .broadcast .., _, hz, _ | _, _, .full .., _, hz, _
  | _, _, .negFloat .., _, hz, _ | _, _, .absFloat .., _, hz, _
  | _, _, .floatToInt .., _, hz, _ | _, _, .floatToNat .., _, hz, _
  | _, _, .castNatToInt .., _, hz, _ | _, _, .castIntToNat .., _, hz, _
  | _, _, .castRealToInt8 .., _, hz, _ | _, _, .decodeFloat8E5 .., _, hz, _
  | _, _, .divRN .., _, hz, _ | _, _, .floorDiv .., _, hz, _ | _, _, .mod .., _, hz, _
  | _, _, .bitAnd .., _, hz, _ | _, _, .bitOr .., _, hz, _ | _, _, .bitXor .., _, hz, _
  | _, _, .shiftLeft .., _, hz, _ | _, _, .shiftRight .., _, hz, _
  | _, _, .exp .., _, hz, _ | _, _, .libdeviceLog .., _, hz, _
  | _, _, .libdeviceExpm1 .., _, hz, _ | _, _, .libdeviceTanh .., _, hz, _
  | _, _, .libdeviceLog1p .., _, hz, _ | _, _, .exp2 .., _, hz, _
  | _, _, .log .., _, hz, _ | _, _, .log2 .., _, hz, _ | _, _, .sigmoid .., _, hz, _
  | _, _, .sqrt .., _, hz, _ | _, _, .rsqrt .., _, hz, _ | _, _, .libdeviceRsqrt .., _, hz, _
  | _, _, .tanh .., _, hz, _ | _, _, .sin .., _, hz, _ | _, _, .cos .., _, hz, _
  | _, _, .tan .., _, hz, _ | _, _, .atan .., _, hz, _ | _, _, .cosh .., _, hz, _
  | _, _, .sinh .., _, hz, _ | _, _, .erf .., _, hz, _ | _, _, .minPosInf .., _, hz, _
  | _, _, .lt .., _, hz, _ | _, _, .le .., _, hz, _ | _, _, .eq .., _, hz, _
  | _, _, .gt .., _, hz, _ | _, _, .ge .., _, hz, _ | _, _, .ne .., _, hz, _
  | _, _, .boolAnd .., _, hz, _ | _, _, .boolOr .., _, hz, _ | _, _, .boolNot .., _, hz, _
  | _, _, .max2 .., _, hz, _ | _, _, .maximumFloat .., _, hz, _ | _, _, .minimumFloat .., _, hz, _
  | _, _, .pow .., _, hz, _ | _, _, .libdevicePowi .., _, hz, _
  | _, _, .where .., _, hz, _ | _, _, .ite .., _, hz, _
  | _, _, .reduceMin .., _, hz, _ | _, _, .reduceMaxNat .., _, hz, _
  | _, _, .reduceMaxInt .., _, hz, _ | _, _, .reduceSumBool .., _, hz, _
  | _, _, .reduceSumTyped .., _, hz, _ | _, _, .reduceMaxTyped .., _, hz, _
  | _, _, .scan .., _, hz, _ | _, _, .argMax .., _, hz, _ | _, _, .argMaxInt .., _, hz, _
  | _, _, .argMaxTyped .., _, hz, _ | _, _, .indexedMaxValue .., _, hz, _
  | _, _, .argMin .., _, hz, _ | _, _, .sort .., _, hz, _
  | _, _, .dot .., _, hz, _ | _, _, .dotTyped .., _, hz, _ | _, _, .dotAcc .., _, hz, _
  | _, _, .dotInt .., _, hz, _ | _, _, .transpose .., _, hz, _ | _, _, .reshape .., _, hz, _
  | _, _, .remap .., _, hz, _ | _, _, .join .., _, hz, _ | _, _, .split .., _, hz, _
  | _, _, .expandDim .., _, hz, _ | _, _, .ptrBase .., _, hz, _ | _, _, .ptrAdd .., _, hz, _
  | _, _, .ptrSub .., _, hz, _ | _, _, .makeBlockPtr .., _, hz, _
  | _, _, .makeBlockPtrDyn .., _, hz, _ | _, _, .makeBlockPtrDynOffsets .., _, hz, _
  | _, _, .makeBlockPtrDynMetadata .., _, hz, _ | _, _, .advanceBlockPtr .., _, hz, _
  | _, _, .advanceBlockPtrDyn .., _, hz, _ | _, _, .natToReal .., _, hz, _
  | _, _, .intToReal .., _, hz, _ => False.elim hz

private theorem children_refFootprint_stmt : ∀ (st : Stmt) {w : KernelSite},
    StmtRefFootprint st → w ∈ (KernelSite.stmt st).children → SiteRefFootprint w
  | .assign _ _ _ e, w, hz, hw => by
    change w ∈ [.expr e] at hw
    obtain rfl := List.mem_singleton.mp hw
    exact hz
  | .store _ _ mem val mask, w, hz, hw => by
    cases mem with
    | region reg off =>
      cases mask with
      | none =>
        change w ∈ [.expr off, .expr val] at hw
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hw
        rcases hw with rfl | rfl
        · exact isRefOp_opRef off hz.1
        · exact hz.2
      | mask _ | maskOther _ _ => exact False.elim hz
    | ptr _ | blockPtr _ _ => exact False.elim hz
  | .atomicAdd .., _, hz, _ | .atomicRMW .., _, hz, _
  | .forLoop .., _, hz, _ | .forRange .., _, hz, _
  | .forRangeDyn .., _, hz, _ | .forRangeInt .., _, hz, _
  | .ifThen .., _, hz, _ | .ifThenElse .., _, hz, _ => False.elim hz

private theorem children_refFootprint {z w : KernelSite}
    (hz : SiteRefFootprint z) (hw : w ∈ z.children) : SiteRefFootprint w := by
  cases z with
  | stmt st => exact children_refFootprint_stmt st hz hw
  | expr e => exact children_refFootprint_expr e hz hw

private theorem inBody_refFootprint {body : List Stmt}
    (hbody : ∀ st ∈ body, StmtRefFootprint st) {z : KernelSite}
    (hz : KernelSite.InBody body z) : SiteRefFootprint z := by
  induction hz with
  | root hm => exact hbody _ hm
  | child _ hdir ih => exact children_refFootprint ih hdir

private theorem footprintInput_ref_eval_stmt (R : RoundingModel) :
    ∀ (st : Stmt) {ty sh} (e : Op ty sh),
      StmtRefFootprint st → KernelSite.expr e ∈ (KernelSite.stmt st).footprintInputs →
      ∀ t, evalOpR R e t = evalOp e t
  | .store _ _ mem _ mask, _, _, e, hz, hin, t => by
    cases mem with
    | region reg off =>
      cases mask with
      | none =>
        change KernelSite.expr e ∈ [KernelSite.expr off] at hin
        cases List.mem_singleton.mp hin
        exact isRefOp_eval R off hz.1 t
      | mask _ | maskOther _ _ => exact False.elim hz
    | ptr _ | blockPtr _ _ => exact False.elim hz
  | .assign .., _, _, _, _, hin, _ => by change _ ∈ [] at hin; cases hin
  | .atomicAdd .., _, _, _, hz, _, _ | .atomicRMW .., _, _, _, hz, _, _
  | .forLoop .., _, _, _, hz, _, _ | .forRange .., _, _, _, hz, _, _
  | .forRangeDyn .., _, _, _, hz, _, _ | .forRangeInt .., _, _, _, hz, _, _
  | .ifThen .., _, _, _, hz, _, _ | .ifThenElse .., _, _, _, hz, _, _ => False.elim hz

private theorem footprintInput_ref_eval_expr (R : RoundingModel) :
    ∀ {d : TileDType} {sh0 : TileShape} (pe : Op d sh0) {ty sh} (e : Op ty sh),
      OpRefFootprint pe → KernelSite.expr e ∈ (KernelSite.expr pe).footprintInputs →
      ∀ t, evalOpR R e t = evalOp e t
  | _, _, .load _ mem mask _, _, _, e, hz, hin, t => by
    cases mem with
    | region reg off =>
      cases mask with
      | none =>
        change KernelSite.expr e ∈ [KernelSite.expr off] at hin
        cases List.mem_singleton.mp hin
        exact isRefOp_eval R off hz t
      | mask _ | maskOther _ _ => exact False.elim hz
    | ptr _ | blockPtr _ _ => exact False.elim hz
  | _, _, .const _, _, _, _, _, hin, _ | _, _, .constFloat _ _, _, _, _, _, hin, _
  | _, _, .constNat _, _, _, _, _, hin, _ | _, _, .constInt _, _, _, _, _, hin, _
  | _, _, .constBool _, _, _, _, _, hin, _ | _, _, .negInf, _, _, _, _, hin, _
  | _, _, .programId _, _, _, _, _, hin, _ | _, _, .numPrograms _, _, _, _, _, hin, _
  | _, _, .ref _ _ _, _, _, _, _, hin, _ | _, _, .arange _, _, _, _, _, hin, _
  | _, _, .add .., _, _, _, _, hin, _ | _, _, .sub .., _, _, _, _, hin, _
  | _, _, .mul .., _, _, _, _, hin, _ | _, _, .div .., _, _, _, _, hin, _
  | _, _, .libdeviceExp .., _, _, _, _, hin, _ | _, _, .withPrecision .., _, _, _, _, hin, _
  | _, _, .castFloat .., _, _, _, _, hin, _ | _, _, .reduceMax .., _, _, _, _, hin, _
  | _, _, .reduceSum .., _, _, _, _, hin, _ => by change _ ∈ [] at hin; cases hin
  | _, _, .philox4x32 .., _, _, _, hz, _, _ | _, _, .uniform32 .., _, _, _, hz, _, _
  | _, _, .rand .., _, _, _, hz, _, _ | _, _, .randTensor .., _, _, _, hz, _, _
  | _, _, .broadcast .., _, _, _, hz, _, _ | _, _, .full .., _, _, _, hz, _, _
  | _, _, .negFloat .., _, _, _, hz, _, _ | _, _, .absFloat .., _, _, _, hz, _, _
  | _, _, .floatToInt .., _, _, _, hz, _, _ | _, _, .floatToNat .., _, _, _, hz, _, _
  | _, _, .castNatToInt .., _, _, _, hz, _, _ | _, _, .castIntToNat .., _, _, _, hz, _, _
  | _, _, .castRealToInt8 .., _, _, _, hz, _, _ | _, _, .decodeFloat8E5 .., _, _, _, hz, _, _
  | _, _, .divRN .., _, _, _, hz, _, _ | _, _, .floorDiv .., _, _, _, hz, _, _
  | _, _, .mod .., _, _, _, hz, _, _ | _, _, .bitAnd .., _, _, _, hz, _, _
  | _, _, .bitOr .., _, _, _, hz, _, _ | _, _, .bitXor .., _, _, _, hz, _, _
  | _, _, .shiftLeft .., _, _, _, hz, _, _ | _, _, .shiftRight .., _, _, _, hz, _, _
  | _, _, .exp .., _, _, _, hz, _, _ | _, _, .libdeviceLog .., _, _, _, hz, _, _
  | _, _, .libdeviceExpm1 .., _, _, _, hz, _, _ | _, _, .libdeviceTanh .., _, _, _, hz, _, _
  | _, _, .libdeviceLog1p .., _, _, _, hz, _, _ | _, _, .exp2 .., _, _, _, hz, _, _
  | _, _, .log .., _, _, _, hz, _, _ | _, _, .log2 .., _, _, _, hz, _, _
  | _, _, .sigmoid .., _, _, _, hz, _, _ | _, _, .sqrt .., _, _, _, hz, _, _
  | _, _, .rsqrt .., _, _, _, hz, _, _ | _, _, .libdeviceRsqrt .., _, _, _, hz, _, _
  | _, _, .tanh .., _, _, _, hz, _, _ | _, _, .sin .., _, _, _, hz, _, _
  | _, _, .cos .., _, _, _, hz, _, _ | _, _, .tan .., _, _, _, hz, _, _
  | _, _, .atan .., _, _, _, hz, _, _ | _, _, .cosh .., _, _, _, hz, _, _
  | _, _, .sinh .., _, _, _, hz, _, _ | _, _, .erf .., _, _, _, hz, _, _
  | _, _, .minPosInf .., _, _, _, hz, _, _ | _, _, .lt .., _, _, _, hz, _, _
  | _, _, .le .., _, _, _, hz, _, _ | _, _, .eq .., _, _, _, hz, _, _
  | _, _, .gt .., _, _, _, hz, _, _ | _, _, .ge .., _, _, _, hz, _, _
  | _, _, .ne .., _, _, _, hz, _, _ | _, _, .boolAnd .., _, _, _, hz, _, _
  | _, _, .boolOr .., _, _, _, hz, _, _ | _, _, .boolNot .., _, _, _, hz, _, _
  | _, _, .max2 .., _, _, _, hz, _, _ | _, _, .maximumFloat .., _, _, _, hz, _, _
  | _, _, .minimumFloat .., _, _, _, hz, _, _ | _, _, .pow .., _, _, _, hz, _, _
  | _, _, .libdevicePowi .., _, _, _, hz, _, _ | _, _, .where .., _, _, _, hz, _, _
  | _, _, .ite .., _, _, _, hz, _, _ | _, _, .reduceMin .., _, _, _, hz, _, _
  | _, _, .reduceMaxNat .., _, _, _, hz, _, _ | _, _, .reduceMaxInt .., _, _, _, hz, _, _
  | _, _, .reduceSumBool .., _, _, _, hz, _, _ | _, _, .reduceSumTyped .., _, _, _, hz, _, _
  | _, _, .reduceMaxTyped .., _, _, _, hz, _, _ | _, _, .scan .., _, _, _, hz, _, _
  | _, _, .argMax .., _, _, _, hz, _, _ | _, _, .argMaxInt .., _, _, _, hz, _, _
  | _, _, .argMaxTyped .., _, _, _, hz, _, _ | _, _, .indexedMaxValue .., _, _, _, hz, _, _
  | _, _, .argMin .., _, _, _, hz, _, _ | _, _, .sort .., _, _, _, hz, _, _
  | _, _, .dot .., _, _, _, hz, _, _ | _, _, .dotTyped .., _, _, _, hz, _, _
  | _, _, .dotAcc .., _, _, _, hz, _, _ | _, _, .dotInt .., _, _, _, hz, _, _
  | _, _, .transpose .., _, _, _, hz, _, _ | _, _, .reshape .., _, _, _, hz, _, _
  | _, _, .remap .., _, _, _, hz, _, _ | _, _, .join .., _, _, _, hz, _, _
  | _, _, .split .., _, _, _, hz, _, _ | _, _, .expandDim .., _, _, _, hz, _, _
  | _, _, .ptrBase .., _, _, _, hz, _, _ | _, _, .ptrAdd .., _, _, _, hz, _, _
  | _, _, .ptrSub .., _, _, _, hz, _, _ | _, _, .makeBlockPtr .., _, _, _, hz, _, _
  | _, _, .makeBlockPtrDyn .., _, _, _, hz, _, _ | _, _, .makeBlockPtrDynOffsets .., _, _, _, hz, _, _
  | _, _, .makeBlockPtrDynMetadata .., _, _, _, hz, _, _ | _, _, .advanceBlockPtr .., _, _, _, hz, _, _
  | _, _, .advanceBlockPtrDyn .., _, _, _, hz, _, _ | _, _, .natToReal .., _, _, _, hz, _, _
  | _, _, .intToReal .., _, _, _, hz, _, _ => False.elim hz

private theorem evalAgrees_of_refFootprint (R : RoundingModel) {body : List Stmt}
    (hbody : ∀ st ∈ body, StmtRefFootprint st) :
    ∀ {ty sh} (e : Op ty sh), KernelSite.FootprintInput body (.expr e) →
      ∀ t, evalOpR R e t = evalOp e t := by
  rintro ty sh e ⟨parent, hp, hin⟩ t
  have hsite := inBody_refFootprint hbody hp
  cases parent with
  | stmt st => exact footprintInput_ref_eval_stmt R st e hsite hin t
  | expr pe => exact footprintInput_ref_eval_expr R pe e hsite hin t

private theorem stmtsFoot_append (R : RoundingModel) (l1 l2 : List Stmt) (s : BlockState) :
    RoundedFootprint.stmtsFoot R (l1 ++ l2) s =
      Foot.seq (RoundedFootprint.stmtsFoot R l1 s)
        (match stepStmtsR R l1 s with
          | some s' => RoundedFootprint.stmtsFoot R l2 s'
          | none => (∅, ∅)) := by
  induction l1 generalizing s with
  | nil => simp [RoundedFootprint.stmtsFoot, stepStmtsR, Foot.seq]
  | cons st rest ih =>
    simp only [List.cons_append]
    rw [RoundedFootprint.stmtsFoot, stepStmtsR]
    conv_rhs => rw [RoundedFootprint.stmtsFoot]
    cases hst : stepStmtR R st s with
    | none => simp [Foot.seq]
    | some s' =>
      dsimp only
      rw [ih s']
      simp [Foot.seq, Set.union_assoc]

/-! ## Small footprint membership helpers -/

private theorem accessCells_row {d : TileDType} {reg : RegionName} {B : Nat} {t : BlockState}
    (hoff : t.regs .nat [B] "offs" = some ⟨fun k => t.pids 0 * B + k.1.val⟩)
    {M : Nat} {i : GridIndex (rowGrid M)} (hpid : t.pids 0 = rowPid i) :
    accessCells (@MemAccess.region d [B] reg (Op.ref .nat [B] "offs")) t
      (MaskOpt.Active t (@MaskOpt.none d [B])) ⊆ rowCells reg B i := by
  intro c hc
  simp [accessCells, hoff, MaskOpt.Active] at hc
  rcases hc with ⟨k, rfl⟩
  exact ⟨rfl, k, by simp [hpid]⟩

private theorem accessCells_scalar {d : TileDType} {reg : RegionName} {t : BlockState}
    (hpidReg : t.regs .nat [] "pid" = some (Tile.scalar (t.pids 0)))
    {M : Nat} {i : GridIndex (rowGrid M)} (hpid : t.pids 0 = rowPid i) :
    accessCells (@MemAccess.region d [] reg (Op.ref .nat [] "pid")) t
      (MaskOpt.Active t (@MaskOpt.none d [])) ⊆ scalarCell reg i := by
  intro c hc
  simp [accessCells, hpidReg, MaskOpt.Active] at hc
  subst hc
  simp [scalarCell, hpid]

/-! ## Per-pass footprint covers parameterized by `t.pids 0 = rowPid i` -/

private theorem maxBody_ref (xReg mReg : RegionName) (B : Nat) :
    ∀ st ∈ (maxAlg xReg mReg B).body, StmtRefFootprint st := by
  intro st hst
  simp only [maxAlg, maxKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind,
    List.mem_cons, List.not_mem_nil, or_false] at hst
  rcases hst with rfl | rfl | rfl | rfl | rfl <;> trivial

private theorem expBody_ref (xReg mReg eReg : RegionName) (B : Nat) :
    ∀ st ∈ (expAlg xReg mReg eReg B).body, StmtRefFootprint st := by
  intro st hst
  simp only [expAlg, expKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind,
    List.mem_cons, List.not_mem_nil, or_false] at hst
  rcases hst with rfl | rfl | rfl | rfl | rfl | rfl <;> trivial

private theorem sumBody_ref (eReg sReg : RegionName) (B : Nat) :
    ∀ st ∈ (sumAlg eReg sReg B).body, StmtRefFootprint st := by
  intro st hst
  simp only [sumAlg, sumKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind,
    List.mem_cons, List.not_mem_nil, or_false] at hst
  rcases hst with rfl | rfl | rfl | rfl | rfl | rfl <;> trivial

private theorem divBody_ref (eReg sReg yReg : RegionName) (B : Nat) :
    ∀ st ∈ (divAlg eReg sReg yReg B).body, StmtRefFootprint st := by
  intro st hst
  simp only [divAlg, divKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind,
    List.mem_cons, List.not_mem_nil, or_false] at hst
  rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> trivial

private theorem fusedBody_ref (xReg yReg : RegionName) (B : Nat) :
    ∀ st ∈ (fusedAlg xReg yReg B).body, StmtRefFootprint st := by
  intro st hst
  simp only [fusedAlg, fusedKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind,
    List.mem_cons, List.not_mem_nil, or_false] at hst
  rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> trivial

private theorem fusedNoMaxBody_ref (xReg yReg : RegionName) (B : Nat) :
    ∀ st ∈ (fusedNoMaxAlg xReg yReg B).body, StmtRefFootprint st := by
  intro st hst
  simp only [fusedNoMaxAlg, fusedNoMaxKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind,
    List.mem_cons, List.not_mem_nil, or_false] at hst
  rcases hst with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> trivial

private theorem maxFoot_covers (R : RoundingModel) (xReg mReg : RegionName) {B : Nat} (hB : 0 < B)
    {M : Nat} (i : GridIndex (rowGrid M)) (t : BlockState) (hp : t.pids 0 = rowPid i) :
    let foot := RoundedFootprint.stmtsFoot R (maxAlg xReg mReg B).body t
    foot.1 ⊆ rowCells xReg B i ∧ foot.2 ⊆ scalarCell mReg i := by
  obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  simp [maxAlg, maxKernel, ComputeExpr.toAlgorithm?, RoundedFootprint.stmtsFoot,
    RoundedFootprint.stmtFoot, stmtFoot, Foot.seq, memReads, opReads.eq_def, maskReads,
    stepStmtR, evalOpR.eq_def, Tile.bop, NumericDType.add, NumericDType.mul,
    Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  exact ⟨accessCells_row (by simp [BlockState.setReg]) hp,
         accessCells_scalar (by simp [BlockState.setReg]) hp⟩

private theorem expFoot_covers (R : RoundingModel) (xReg mReg eReg : RegionName) (B : Nat)
    {M : Nat} (i : GridIndex (rowGrid M)) (t : BlockState) (hp : t.pids 0 = rowPid i) :
    let foot := RoundedFootprint.stmtsFoot R (expAlg xReg mReg eReg B).body t
    foot.1 ⊆ rowCells xReg B i ∪ scalarCell mReg i ∧ foot.2 ⊆ rowCells eReg B i := by
  simp [expAlg, expKernel, ComputeExpr.toAlgorithm?, RoundedFootprint.stmtsFoot,
    RoundedFootprint.stmtFoot, stmtFoot, Foot.seq, memReads, opReads.eq_def, maskReads,
    stepStmtR, evalOpR.eq_def, Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
    NumericDType.sub]
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · refine Set.Subset.trans ?_ Set.subset_union_left
    exact accessCells_row (by simp [BlockState.setReg]) hp
  · refine Set.Subset.trans ?_ Set.subset_union_right
    exact accessCells_scalar (by simp [BlockState.setReg]) hp
  · exact accessCells_row (by simp [BlockState.setReg]) hp

private theorem sumFoot_covers (R : RoundingModel) (eReg sReg : RegionName) (B : Nat)
    {M : Nat} (i : GridIndex (rowGrid M)) (t : BlockState) (hp : t.pids 0 = rowPid i) :
    let foot := RoundedFootprint.stmtsFoot R (sumAlg eReg sReg B).body t
    foot.1 ⊆ rowCells eReg B i ∧ foot.2 ⊆ scalarCell sReg i := by
  simp [sumAlg, sumKernel, ComputeExpr.toAlgorithm?, RoundedFootprint.stmtsFoot,
    RoundedFootprint.stmtFoot, stmtFoot, Foot.seq, memReads, opReads.eq_def, maskReads,
    stepStmtR, evalOpR.eq_def, Tile.bop, NumericDType.add, NumericDType.mul,
    Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  exact ⟨accessCells_row (by simp [BlockState.setReg]) hp,
         accessCells_scalar (by simp [BlockState.setReg]) hp⟩

private theorem divFoot_covers (R : RoundingModel) (eReg sReg yReg : RegionName) (B : Nat)
    {M : Nat} (i : GridIndex (rowGrid M)) (t : BlockState) (hp : t.pids 0 = rowPid i) :
    let foot := RoundedFootprint.stmtsFoot R (divAlg eReg sReg yReg B).body t
    foot.1 ⊆ rowCells eReg B i ∪ scalarCell sReg i ∧ foot.2 ⊆ rowCells yReg B i := by
  simp [divAlg, divKernel, ComputeExpr.toAlgorithm?, RoundedFootprint.stmtsFoot,
    RoundedFootprint.stmtFoot, stmtFoot, Foot.seq, memReads, opReads.eq_def, maskReads,
    stepStmtR, evalOpR.eq_def, Tile.bop, NumericDType.add, NumericDType.mul, NumericDType.div]
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · refine Set.Subset.trans ?_ Set.subset_union_left
    exact accessCells_row (by simp [BlockState.setReg]) hp
  · refine Set.Subset.trans ?_ Set.subset_union_right
    exact accessCells_scalar (by simp [BlockState.setReg]) hp
  · exact accessCells_row (by simp [BlockState.setReg]) hp

/-! ## `GridAccessFrame` for the 4 separate passes -/

/-- `GridAccessFrame` for pass 1 (`maxKernel`) on `rowGrid M` under arbitrary `R`. -/
def maxFrame (R : RoundingModel) (xReg mReg : RegionName) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) : GridAccessFrame R (maxAlg xReg mReg B) (rowGrid M) s where
  reads i := rowCells xReg B i
  writes i := scalarCell mReg i
  evalAgrees := evalAgrees_of_refFootprint R (maxBody_ref xReg mReg B)
  covers i m := maxFoot_covers R xReg mReg hB i _ rfl
  frame i m f ran r n away := by
    obtain ⟨f', h', hm', _⟩ := maxAlg_execR R xReg mReg hB ({ s with mem := m }.withGridIndex i)
    rw [h'] at ran; cases ran
    have hne : ¬ (r = mReg ∧ n = rowPid i) := by simpa [scalarCell] using away
    simp [hm', maxStep, wrReal, hne]
  determined i m t agree f ran := by
    obtain ⟨f1, h1, hm1, _⟩ := maxAlg_execR R xReg mReg hB ({ s with mem := m }.withGridIndex i)
    obtain ⟨f2, h2, hm2, _⟩ := maxAlg_execR R xReg mReg hB ({ s with mem := t }.withGridIndex i)
    rw [h1] at ran; cases ran
    refine ⟨f2, h2, fun r n hw => ?_⟩
    obtain ⟨rfl, rfl⟩ : r = mReg ∧ n = rowPid i := by simpa [scalarCell] using hw
    have hrow : readRowReal m xReg (rowPid i) B = readRowReal t xReg (rowPid i) B := by
      funext j
      simp only [readRowReal, rdReal]
      rw [agree xReg (rowPid i * B + j.val) ⟨rfl, j, rfl⟩]
    simp [hm1, hm2, maxStep, wrReal, hrow]

theorem maxFrame_independent (R : RoundingModel) {xReg mReg : RegionName} (hxm : mReg ≠ xReg)
    (M : Nat) {B : Nat} (hB : 0 < B) (s : BlockState) :
    (maxFrame R xReg mReg M hB s).Independent := by
  intro i j hne
  exact Set.disjoint_union_right.mpr
    ⟨(rowCells_disjoint_scalar hxm.symm j i).symm, scalarCell_disjoint hne⟩

/-- `GridAccessFrame` for pass 2 (`expKernel`) on `rowGrid M` under arbitrary `R`. -/
def expFrame (R : RoundingModel) (xReg mReg eReg : RegionName) (M B : Nat) (s : BlockState) :
    GridAccessFrame R (expAlg xReg mReg eReg B) (rowGrid M) s where
  reads i := rowCells xReg B i ∪ scalarCell mReg i
  writes i := rowCells eReg B i
  evalAgrees := evalAgrees_of_refFootprint R (expBody_ref xReg mReg eReg B)
  covers i m := expFoot_covers R xReg mReg eReg B i _ rfl
  frame i m f ran r n away := by
    obtain ⟨f', h', hm', _⟩ := expAlg_execR R xReg mReg eReg B ({ s with mem := m }.withGridIndex i)
    rw [h'] at ran; cases ran
    rw [hm', withGridIndex_pids_zero, withGridIndex_mem]
    dsimp only [expStep]
    exact wrRowFp16_other m eReg (rowPid i) B _ r n (by simpa [rowCells] using away)
  determined i m t agree f ran := by
    obtain ⟨f1, h1, hm1, _⟩ := expAlg_execR R xReg mReg eReg B ({ s with mem := m }.withGridIndex i)
    obtain ⟨f2, h2, hm2, _⟩ := expAlg_execR R xReg mReg eReg B ({ s with mem := t }.withGridIndex i)
    rw [h1] at ran; cases ran
    refine ⟨f2, h2, fun r n hw => ?_⟩
    obtain ⟨rfl, j, rfl⟩ := hw
    have hrow : readRowReal m xReg (rowPid i) B = readRowReal t xReg (rowPid i) B := by
      funext k
      simp only [readRowReal, rdReal]
      rw [agree xReg (rowPid i * B + k.val) (Or.inl ⟨rfl, k, rfl⟩)]
    have hmEq : rdReal m mReg (rowPid i) = rdReal t mReg (rowPid i) := by
      simp only [rdReal]
      rw [agree mReg (rowPid i) (Or.inr rfl)]
    simp [hm1, hm2, expStep, hrow, hmEq]

theorem expFrame_independent (R : RoundingModel) {xReg mReg eReg : RegionName}
    (hex : eReg ≠ xReg) (hem : eReg ≠ mReg) (M B : Nat) (s : BlockState) :
    (expFrame R xReg mReg eReg M B s).Independent := by
  intro i j hne
  exact Set.disjoint_union_right.mpr
    ⟨Set.disjoint_union_right.mpr
      ⟨rowCells_disjoint_region hex i j, rowCells_disjoint_scalar hem i j⟩,
     rowCells_disjoint hne⟩

/-- `GridAccessFrame` for pass 3 (`sumKernel`) on `rowGrid M` under arbitrary `R`. -/
def sumFrame (R : RoundingModel) (eReg sReg : RegionName) (M B : Nat) (s : BlockState) :
    GridAccessFrame R (sumAlg eReg sReg B) (rowGrid M) s where
  reads i := rowCells eReg B i
  writes i := scalarCell sReg i
  evalAgrees := evalAgrees_of_refFootprint R (sumBody_ref eReg sReg B)
  covers i m := sumFoot_covers R eReg sReg B i _ rfl
  frame i m f ran r n away := by
    obtain ⟨f', h', hm', _⟩ := sumAlg_execR R eReg sReg B ({ s with mem := m }.withGridIndex i)
    rw [h'] at ran; cases ran
    have hne : ¬ (r = sReg ∧ n = rowPid i) := by simpa [scalarCell] using away
    simp [hm', sumStep, wrReal, hne]
  determined i m t agree f ran := by
    obtain ⟨f1, h1, hm1, _⟩ := sumAlg_execR R eReg sReg B ({ s with mem := m }.withGridIndex i)
    obtain ⟨f2, h2, hm2, _⟩ := sumAlg_execR R eReg sReg B ({ s with mem := t }.withGridIndex i)
    rw [h1] at ran; cases ran
    refine ⟨f2, h2, fun r n hw => ?_⟩
    obtain ⟨rfl, rfl⟩ : r = sReg ∧ n = rowPid i := by simpa [scalarCell] using hw
    have hrow : readRowFp16 m eReg (rowPid i) B = readRowFp16 t eReg (rowPid i) B := by
      funext k
      simp only [readRowFp16, rdFp16]
      rw [agree eReg (rowPid i * B + k.val) ⟨rfl, k, rfl⟩]
    simp [hm1, hm2, sumStep, wrReal, hrow]

theorem sumFrame_independent (R : RoundingModel) {eReg sReg : RegionName} (hse : sReg ≠ eReg)
    (M B : Nat) (s : BlockState) :
    (sumFrame R eReg sReg M B s).Independent := by
  intro i j hne
  exact Set.disjoint_union_right.mpr
    ⟨(rowCells_disjoint_scalar hse.symm j i).symm, scalarCell_disjoint hne⟩

/-- `GridAccessFrame` for pass 4 (`divKernel`) on `rowGrid M` under arbitrary `R`. -/
def divFrame (R : RoundingModel) (eReg sReg yReg : RegionName) (M B : Nat) (s : BlockState) :
    GridAccessFrame R (divAlg eReg sReg yReg B) (rowGrid M) s where
  reads i := rowCells eReg B i ∪ scalarCell sReg i
  writes i := rowCells yReg B i
  evalAgrees := evalAgrees_of_refFootprint R (divBody_ref eReg sReg yReg B)
  covers i m := divFoot_covers R eReg sReg yReg B i _ rfl
  frame i m f ran r n away := by
    obtain ⟨f', h', hm', _⟩ := divAlg_execR R eReg sReg yReg B ({ s with mem := m }.withGridIndex i)
    rw [h'] at ran; cases ran
    rw [hm', withGridIndex_pids_zero, withGridIndex_mem]
    dsimp only [divStep]
    exact wrRowReal_other m yReg (rowPid i) B _ r n (by simpa [rowCells] using away)
  determined i m t agree f ran := by
    obtain ⟨f1, h1, hm1, _⟩ := divAlg_execR R eReg sReg yReg B ({ s with mem := m }.withGridIndex i)
    obtain ⟨f2, h2, hm2, _⟩ := divAlg_execR R eReg sReg yReg B ({ s with mem := t }.withGridIndex i)
    rw [h1] at ran; cases ran
    refine ⟨f2, h2, fun r n hw => ?_⟩
    obtain ⟨rfl, j, rfl⟩ := hw
    have hrow : readRowFp16 m eReg (rowPid i) B = readRowFp16 t eReg (rowPid i) B := by
      funext k
      simp only [readRowFp16, rdFp16]
      rw [agree eReg (rowPid i * B + k.val) (Or.inl ⟨rfl, k, rfl⟩)]
    have hsEq : rdReal m sReg (rowPid i) = rdReal t sReg (rowPid i) := by
      simp only [rdReal]
      rw [agree sReg (rowPid i) (Or.inr rfl)]
    simp [hm1, hm2, divStep, hrow, hsEq]

theorem divFrame_independent (R : RoundingModel) {eReg sReg yReg : RegionName}
    (hye : yReg ≠ eReg) (hys : yReg ≠ sReg) (M B : Nat) (s : BlockState) :
    (divFrame R eReg sReg yReg M B s).Independent := by
  intro i j hne
  exact Set.disjoint_union_right.mpr
    ⟨Set.disjoint_union_right.mpr
      ⟨rowCells_disjoint_region hye i j, rowCells_disjoint_scalar hys i j⟩,
     rowCells_disjoint hne⟩

/-! ## `GridAccessFrame` for `fusedAlg`, `fusedNoMaxAlg`, and `fourPassStagedAlg` -/

/-- `GridAccessFrame` for `fusedKernel` on `rowGrid M` under arbitrary `R`. -/
def fusedFrame (R : RoundingModel) (xReg yReg : RegionName) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) : GridAccessFrame R (fusedAlg xReg yReg B) (rowGrid M) s where
  reads i := rowCells xReg B i
  writes i := rowCells yReg B i
  evalAgrees := evalAgrees_of_refFootprint R (fusedBody_ref xReg yReg B)
  covers i m := by
    obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
    simp [fusedAlg, fusedKernel, ComputeExpr.toAlgorithm?, RoundedFootprint.stmtsFoot,
      RoundedFootprint.stmtFoot, stmtFoot, Foot.seq, memReads, opReads.eq_def, maskReads,
      stepStmtR, evalOpR.eq_def, Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
      NumericDType.sub, NumericDType.div, Tile.reduceMaxDrop, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
    exact ⟨accessCells_row (by simp [BlockState.setReg]) rfl,
           accessCells_row (by simp [BlockState.setReg]) rfl⟩
  frame i m f ran r n away := by
    obtain ⟨f', h', hm', _⟩ := fusedAlg_execR R xReg yReg hB ({ s with mem := m }.withGridIndex i)
    rw [h'] at ran; cases ran
    rw [hm', withGridIndex_pids_zero, withGridIndex_mem]
    dsimp only [fusedStep]
    exact wrRowReal_other m yReg (rowPid i) B _ r n (by simpa [rowCells] using away)
  determined i m t agree f ran := by
    obtain ⟨f1, h1, hm1, _⟩ := fusedAlg_execR R xReg yReg hB ({ s with mem := m }.withGridIndex i)
    obtain ⟨f2, h2, hm2, _⟩ := fusedAlg_execR R xReg yReg hB ({ s with mem := t }.withGridIndex i)
    rw [h1] at ran; cases ran
    refine ⟨f2, h2, fun r n hw => ?_⟩
    obtain ⟨rfl, j, rfl⟩ := hw
    have hrow : readRowReal m xReg (rowPid i) B = readRowReal t xReg (rowPid i) B := by
      funext k
      simp only [readRowReal, rdReal]
      rw [agree xReg (rowPid i * B + k.val) ⟨rfl, k, rfl⟩]
    simp [hm1, hm2, fusedStep, hrow]

theorem fusedFrame_independent (R : RoundingModel) {xReg yReg : RegionName} (hyx : yReg ≠ xReg)
    (M : Nat) {B : Nat} (hB : 0 < B) (s : BlockState) :
    (fusedFrame R xReg yReg M hB s).Independent := by
  intro i j hne
  exact Set.disjoint_union_right.mpr
    ⟨rowCells_disjoint_region hyx i j, rowCells_disjoint hne⟩

/-- `GridAccessFrame` for `fusedNoMaxKernel` on `rowGrid M` under arbitrary `R`. -/
def fusedNoMaxFrame (R : RoundingModel) (xReg yReg : RegionName) (M B : Nat) (s : BlockState) :
    GridAccessFrame R (fusedNoMaxAlg xReg yReg B) (rowGrid M) s where
  reads i := rowCells xReg B i
  writes i := rowCells yReg B i
  evalAgrees := evalAgrees_of_refFootprint R (fusedNoMaxBody_ref xReg yReg B)
  covers i m := by
    simp [fusedNoMaxAlg, fusedNoMaxKernel, ComputeExpr.toAlgorithm?, RoundedFootprint.stmtsFoot,
      RoundedFootprint.stmtFoot, stmtFoot, Foot.seq, memReads, opReads.eq_def, maskReads,
      stepStmtR, evalOpR.eq_def, Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
      NumericDType.div, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
      TileShape.insertAxisIndex]
    exact ⟨accessCells_row (by simp [BlockState.setReg]) rfl,
           accessCells_row (by simp [BlockState.setReg]) rfl⟩
  frame i m f ran r n away := by
    obtain ⟨f', h', hm', _⟩ := fusedNoMaxAlg_execR R xReg yReg B ({ s with mem := m }.withGridIndex i)
    rw [h'] at ran; cases ran
    rw [hm', withGridIndex_pids_zero, withGridIndex_mem]
    dsimp only [fusedNoMaxStep]
    exact wrRowReal_other m yReg (rowPid i) B _ r n (by simpa [rowCells] using away)
  determined i m t agree f ran := by
    obtain ⟨f1, h1, hm1, _⟩ := fusedNoMaxAlg_execR R xReg yReg B ({ s with mem := m }.withGridIndex i)
    obtain ⟨f2, h2, hm2, _⟩ := fusedNoMaxAlg_execR R xReg yReg B ({ s with mem := t }.withGridIndex i)
    rw [h1] at ran; cases ran
    refine ⟨f2, h2, fun r n hw => ?_⟩
    obtain ⟨rfl, j, rfl⟩ := hw
    have hrow : readRowReal m xReg (rowPid i) B = readRowReal t xReg (rowPid i) B := by
      funext k
      simp only [readRowReal, rdReal]
      rw [agree xReg (rowPid i * B + k.val) ⟨rfl, k, rfl⟩]
    simp [hm1, hm2, fusedNoMaxStep, hrow]

theorem fusedNoMaxFrame_independent (R : RoundingModel) {xReg yReg : RegionName}
    (hyx : yReg ≠ xReg) (M B : Nat) (s : BlockState) :
    (fusedNoMaxFrame R xReg yReg M B s).Independent := by
  intro i j hne
  exact Set.disjoint_union_right.mpr
    ⟨rowCells_disjoint_region hyx i j, rowCells_disjoint hne⟩

/-- `GridAccessFrame` for `fourPassStagedAlg "x" "m" "e" "s" "y" B` under arbitrary `R`. -/
def fourPassStagedFrame (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B) (s : BlockState) :
    GridAccessFrame R (fourPassStagedAlg "x" "m" "e" "s" "y" B) (rowGrid M) s where
  reads i := rowCells "x" B i ∪ scalarCell "m" i ∪ rowCells "e" B i ∪ scalarCell "s" i
  writes i := scalarCell "m" i ∪ rowCells "e" B i ∪ scalarCell "s" i ∪ rowCells "y" B i
  evalAgrees := evalAgrees_of_refFootprint R (by
    intro st hst
    simp only [fourPassStagedAlg, maxExpSumStagedAlg, maxExpStagedAlg, List.mem_append] at hst
    rcases hst with ((h | h) | h) | h
    · exact maxBody_ref "x" "m" B st h
    · exact expBody_ref "x" "m" "e" B st h
    · exact sumBody_ref "e" "s" B st h
    · exact divBody_ref "e" "s" "y" B st h)
  covers i m := by
    let s0 := ({ s with mem := m }).withGridIndex i
    have hp0 : s0.pids 0 = rowPid i := rfl
    obtain ⟨s1, h1, _, hp1⟩ := maxAlg_execR R "x" "m" hB s0
    obtain ⟨s2, h2, _, hp2⟩ := expAlg_execR R "x" "m" "e" B s1
    obtain ⟨s3, h3, _, hp3⟩ := sumAlg_execR R "e" "s" B s2
    have h1' : stepStmtsR R (maxAlg "x" "m" B).body s0 = some s1 := h1
    have h12 : stepStmtsR R (maxExpStagedAlg "x" "m" "e" B).body s0 = some s2 := by
      change stepStmtsR R ((maxAlg "x" "m" B).body ++ (expAlg "x" "m" "e" B).body) s0 = some s2
      rw [stepStmtsR_append, h1', Option.bind_some]
      exact h2
    have h123 : stepStmtsR R (maxExpSumStagedAlg "x" "m" "e" "s" B).body s0 = some s3 := by
      change stepStmtsR R ((maxExpStagedAlg "x" "m" "e" B).body ++ (sumAlg "e" "s" B).body) s0 = some s3
      rw [stepStmtsR_append, h12, Option.bind_some]
      exact h3
    have hc1 := maxFoot_covers R "x" "m" hB i s0 hp0
    have hc2 := expFoot_covers R "x" "m" "e" B i s1 (by rw [hp1, hp0])
    have hc3 := sumFoot_covers R "e" "s" B i s2 (by rw [hp2, hp1, hp0])
    have hc4 := divFoot_covers R "e" "s" "y" B i s3 (by rw [hp3, hp2, hp1, hp0])
    have hfoot : RoundedFootprint.stmtsFoot R (fourPassStagedAlg "x" "m" "e" "s" "y" B).body s0 =
        Foot.seq (Foot.seq (Foot.seq
          (RoundedFootprint.stmtsFoot R (maxAlg "x" "m" B).body s0)
          (RoundedFootprint.stmtsFoot R (expAlg "x" "m" "e" B).body s1))
          (RoundedFootprint.stmtsFoot R (sumAlg "e" "s" B).body s2))
          (RoundedFootprint.stmtsFoot R (divAlg "e" "s" "y" B).body s3) := by
      change RoundedFootprint.stmtsFoot R
        ((maxExpSumStagedAlg "x" "m" "e" "s" B).body ++ (divAlg "e" "s" "y" B).body) s0 = _
      rw [stmtsFoot_append, h123]
      change Foot.seq (RoundedFootprint.stmtsFoot R
        ((maxExpStagedAlg "x" "m" "e" B).body ++ (sumAlg "e" "s" B).body) s0) _ = _
      rw [stmtsFoot_append, h12]
      change Foot.seq (Foot.seq (RoundedFootprint.stmtsFoot R
        ((maxAlg "x" "m" B).body ++ (expAlg "x" "m" "e" B).body) s0) _) _ = _
      rw [stmtsFoot_append, h1']
    change (RoundedFootprint.stmtsFoot R (fourPassStagedAlg "x" "m" "e" "s" "y" B).body s0).1 ⊆ _ ∧
      (RoundedFootprint.stmtsFoot R (fourPassStagedAlg "x" "m" "e" "s" "y" B).body s0).2 ⊆ _
    rw [hfoot]
    simp only [Foot.seq]
    constructor
    · intro c hc
      rcases hc with ((h | h) | h) | h
      · exact Or.inl (Or.inl (Or.inl (hc1.1 h)))
      · rcases hc2.1 h with hx | hm
        · exact Or.inl (Or.inl (Or.inl hx))
        · exact Or.inl (Or.inl (Or.inr hm))
      · exact Or.inl (Or.inr (hc3.1 h))
      · rcases hc4.1 h with he | hs
        · exact Or.inl (Or.inr he)
        · exact Or.inr hs
    · intro c hc
      rcases hc with ((h | h) | h) | h
      · exact Or.inl (Or.inl (Or.inl (hc1.2 h)))
      · exact Or.inl (Or.inl (Or.inr (hc2.2 h)))
      · exact Or.inl (Or.inr (hc3.2 h))
      · exact Or.inr (hc4.2 h)
  frame i m f ran r n away := by
    obtain ⟨f', h', hm', _⟩ := fourPassStagedAlg_execR R "x" "m" "e" "s" "y" hB
      ({ s with mem := m }.withGridIndex i)
    rw [h'] at ran; cases ran
    simp only [hm', withGridIndex_pids_zero, withGridIndex_mem]
    have hmAway : (r, n) ∉ scalarCell "m" i := fun h => away (Or.inl (Or.inl (Or.inl h)))
    have heAway : (r, n) ∉ rowCells "e" B i := fun h => away (Or.inl (Or.inl (Or.inr h)))
    have hsAway : (r, n) ∉ scalarCell "s" i := fun h => away (Or.inl (Or.inr h))
    have hyAway : (r, n) ∉ rowCells "y" B i := fun h => away (Or.inr h)
    rw [divStep, wrRowReal_other _ _ _ _ _ _ _ (by simpa [rowCells] using hyAway)]
    have hsNe : ¬ (r = "s" ∧ n = rowPid i) := by simpa [scalarCell] using hsAway
    simp only [sumStep, wrReal, if_neg hsNe]
    rw [expStep, wrRowFp16_other _ _ _ _ _ _ _ (by simpa [rowCells] using heAway)]
    have hmNe : ¬ (r = "m" ∧ n = rowPid i) := by simpa [scalarCell] using hmAway
    simp only [maxStep, wrReal, if_neg hmNe]
  determined i m t agree f ran := by
    obtain ⟨f1, h1, hm1, _⟩ := fourPassStagedAlg_execR R "x" "m" "e" "s" "y" hB
      ({ s with mem := m }.withGridIndex i)
    obtain ⟨f2, h2, hm2, _⟩ := fourPassStagedAlg_execR R "x" "m" "e" "s" "y" hB
      ({ s with mem := t }.withGridIndex i)
    rw [h1] at ran; cases ran
    have hrowX : readRowReal m "x" (rowPid i) B = readRowReal t "x" (rowPid i) B := by
      funext k
      simp only [readRowReal, rdReal]
      rw [agree "x" (rowPid i * B + k.val) (Or.inl (Or.inl (Or.inl ⟨rfl, k, rfl⟩)))]
    have hxm : ("x" : RegionName) ≠ "m" := by decide
    have hes : ("e" : RegionName) ≠ "s" := by decide
    have hme : ("m" : RegionName) ≠ "e" := by decide
    have hms : ("m" : RegionName) ≠ "s" := by decide
    have hmy : ("m" : RegionName) ≠ "y" := by decide
    have hey : ("e" : RegionName) ≠ "y" := by decide
    have hsy : ("s" : RegionName) ≠ "y" := by decide
    have hxStep : ∀ u, readRowReal (maxStep "x" "m" hB (rowPid i) u) "x" (rowPid i) B =
        readRowReal u "x" (rowPid i) B := fun u => by
      funext k; simp [readRowReal, maxStep, rdReal_wrReal_other _ _ _ _ _ _ (Or.inl hxm)]
    have hmStep : ∀ u, rdReal (maxStep "x" "m" hB (rowPid i) u) "m" (rowPid i) =
        tileMax hB (readRowReal u "x" (rowPid i) B) := fun u => by simp [maxStep]
    have heStep : ∀ u, readRowFp16
        (expStep R "x" "m" "e" B (rowPid i) (maxStep "x" "m" hB (rowPid i) u)) "e" (rowPid i) B =
        fun k => R.round .fp16 (Real.exp (readRowReal u "x" (rowPid i) B k - tileMax hB (readRowReal u "x" (rowPid i) B))) :=
      fun u => by funext k; simp [readRowFp16, expStep, hxStep, hmStep]
    refine ⟨f2, h2, fun r n hw => ?_⟩
    rw [hm1, hm2]
    simp only [withGridIndex_pids_zero, withGridIndex_mem]
    rcases hw with ((hwm | hwe) | hws) | hwy
    · obtain ⟨rfl, rfl⟩ : r = "m" ∧ n = rowPid i := by simpa [scalarCell] using hwm
      have hmy' : ¬ (("m" : RegionName) = "y" ∧ ∃ j : Fin B, rowPid i = rowPid i * B + j.val) :=
        fun h => hmy h.1
      have hme' : ¬ (("m" : RegionName) = "e" ∧ ∃ j : Fin B, rowPid i = rowPid i * B + j.val) :=
        fun h => hme h.1
      simp only [divStep, wrRowReal_other _ _ _ _ _ _ _ hmy', sumStep, wrReal, hms, false_and,
        ↓reduceIte, expStep, wrRowFp16_other _ _ _ _ _ _ _ hme', maxStep, and_self, hrowX]
    · obtain ⟨rfl, j, rfl⟩ := hwe
      have hey' : ¬ (("e" : RegionName) = "y" ∧ ∃ k : Fin B, rowPid i * B + j.val = rowPid i * B + k.val) :=
        fun h => hey h.1
      have hes' : ¬ (("e" : RegionName) = "s" ∧ rowPid i * B + j.val = rowPid i) := fun h => hes h.1
      simp only [divStep, wrRowReal_other _ _ _ _ _ _ _ hey', sumStep, wrReal, if_neg hes',
        expStep, wrRowFp16_at, hxStep, hmStep, hrowX]
    · obtain ⟨rfl, rfl⟩ : r = "s" ∧ n = rowPid i := by simpa [scalarCell] using hws
      have hsy' : ¬ (("s" : RegionName) = "y" ∧ ∃ j : Fin B, rowPid i = rowPid i * B + j.val) :=
        fun h => hsy h.1
      simp only [divStep, wrRowReal_other _ _ _ _ _ _ _ hsy', sumStep, wrReal, and_self, ↓reduceIte,
        heStep, hrowX]
    · obtain ⟨rfl, j, rfl⟩ := hwy
      rw [fourPassStaged_output_eq_fused, fourPassStaged_output_eq_fused]
      simp [fusedStep, hrowX]

theorem fourPassStagedFrame_independent (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (s : BlockState) :
    (fourPassStagedFrame R M hB s).Independent := by
  intro i j hne
  have hxm : ("x" : RegionName) ≠ "m" := by decide
  have hxs : ("x" : RegionName) ≠ "s" := by decide
  have hem : ("e" : RegionName) ≠ "m" := by decide
  have hes : ("e" : RegionName) ≠ "s" := by decide
  have hym : ("y" : RegionName) ≠ "m" := by decide
  have hys : ("y" : RegionName) ≠ "s" := by decide
  have hdisj : ∀ (c : RegionName × Nat),
      c ∈ (fourPassStagedFrame R M hB s).writes i →
      c ∈ (fourPassStagedFrame R M hB s).reads j ∪ (fourPassStagedFrame R M hB s).writes j →
      False := by
    intro c hc1 hc2
    have hidx : ∀ (k : GridIndex (rowGrid M)),
        ((c ∈ rowCells "x" B k ∨ c ∈ rowCells "e" B k ∨ c ∈ rowCells "y" B k) ∨
          (c ∈ scalarCell "m" k ∨ c ∈ scalarCell "s" k)) →
        (c.1 = "m" ∨ c.1 = "s" → c.2 = rowPid k) ∧
        (c.1 = "x" ∨ c.1 = "e" ∨ c.1 = "y" → c.2 / B = rowPid k) := by
      intro k hk
      constructor
      · intro hms
        rcases hk with (⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩) | (h | h)
        · exfalso; rcases hms with h2 | h2
          · exact hxm (h1.symm.trans h2)
          · exact hxs (h1.symm.trans h2)
        · exfalso; rcases hms with h2 | h2
          · exact hem (h1.symm.trans h2)
          · exact hes (h1.symm.trans h2)
        · exfalso; rcases hms with h2 | h2
          · exact hym (h1.symm.trans h2)
          · exact hys (h1.symm.trans h2)
        · simp only [scalarCell, Set.mem_singleton_iff] at h; rw [h]
        · simp only [scalarCell, Set.mem_singleton_iff] at h; rw [h]
      · intro hxey
        rcases hk with (⟨_, col, hcol⟩ | ⟨_, col, hcol⟩ | ⟨_, col, hcol⟩) | (h | h)
        · rw [hcol, Nat.mul_comm, Nat.mul_add_div hB, Nat.div_eq_of_lt col.isLt, Nat.add_zero]
        · rw [hcol, Nat.mul_comm, Nat.mul_add_div hB, Nat.div_eq_of_lt col.isLt, Nat.add_zero]
        · rw [hcol, Nat.mul_comm, Nat.mul_add_div hB, Nat.div_eq_of_lt col.isLt, Nat.add_zero]
        · exfalso; simp only [scalarCell, Set.mem_singleton_iff] at h
          rcases hxey with h2 | h2 | h2
          · exact hxm (h2.symm.trans (congrArg Prod.fst h))
          · exact hem (h2.symm.trans (congrArg Prod.fst h))
          · exact hym (h2.symm.trans (congrArg Prod.fst h))
        · exfalso; simp only [scalarCell, Set.mem_singleton_iff] at h
          rcases hxey with h2 | h2 | h2
          · exact hxs (h2.symm.trans (congrArg Prod.fst h))
          · exact hes (h2.symm.trans (congrArg Prod.fst h))
          · exact hys (h2.symm.trans (congrArg Prod.fst h))
    have h1 : (c ∈ rowCells "x" B i ∨ c ∈ rowCells "e" B i ∨ c ∈ rowCells "y" B i) ∨
        (c ∈ scalarCell "m" i ∨ c ∈ scalarCell "s" i) := by
      rcases hc1 with ((h | h) | h) | h
      · exact Or.inr (Or.inl h)
      · exact Or.inl (Or.inr (Or.inl h))
      · exact Or.inr (Or.inr h)
      · exact Or.inl (Or.inr (Or.inr h))
    have h2 : (c ∈ rowCells "x" B j ∨ c ∈ rowCells "e" B j ∨ c ∈ rowCells "y" B j) ∨
        (c ∈ scalarCell "m" j ∨ c ∈ scalarCell "s" j) := by
      rcases hc2 with (((h | h) | h) | h) | (((h | h) | h) | h)
      · exact Or.inl (Or.inl h)
      · exact Or.inr (Or.inl h)
      · exact Or.inl (Or.inr (Or.inl h))
      · exact Or.inr (Or.inr h)
      · exact Or.inr (Or.inl h)
      · exact Or.inl (Or.inr (Or.inl h))
      · exact Or.inr (Or.inr h)
      · exact Or.inl (Or.inr (Or.inr h))
    have hp : rowPid i = rowPid j := by
      rcases hc1 with ((h | h) | h) | h
      · have hreg : c.1 = "m" := by simp only [scalarCell, Set.mem_singleton_iff] at h; rw [h]
        exact ((hidx i h1).1 (Or.inl hreg)).symm.trans ((hidx j h2).1 (Or.inl hreg))
      · have hreg : c.1 = "e" := h.1
        exact ((hidx i h1).2 (Or.inr (Or.inl hreg))).symm.trans ((hidx j h2).2 (Or.inr (Or.inl hreg)))
      · have hreg : c.1 = "s" := by simp only [scalarCell, Set.mem_singleton_iff] at h; rw [h]
        exact ((hidx i h1).1 (Or.inr hreg)).symm.trans ((hidx j h2).1 (Or.inr hreg))
      · have hreg : c.1 = "y" := h.1
        exact ((hidx i h1).2 (Or.inr (Or.inr hreg))).symm.trans ((hidx j h2).2 (Or.inr (Or.inr hreg)))
    exact hne (rowPid_injective hp)
  exact Set.disjoint_left.mpr hdisj

/-! ## Reused `OnlineSoftmax` and `SoftmaxStable` single-block & frame lemmas at `R = .triv` -/

private theorem batchStable_eq_realSource (B : Nat) :
    reusedBatchStableAlg "x" "y" B =
      (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.batchSoftmaxKernel "x" "y" B).toAlgKernel := by
  simp [reusedBatchStableAlg, VeriTile.Bench.Examples.OnlineSoftmax.RealSource.batchSoftmaxKernel,
    VeriTile.Bench.Examples.OnlineSoftmax.RealSource.stableSoftmaxKernel,
    VeriTile.Bench.Examples.OnlineSoftmax.Kernels.stableSoftmaxKernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
    Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def,
    MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    ComputeDType.eraseDType, Except.bind, bind]

private theorem onlineSoftmax_eq_realSource (B : Nat) :
    reusedOnlineSoftmaxAlg "x" "y" B =
      (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel :=
  rfl

/-- Reusing `OnlineSoftmax.batchSoftmax_region_run`: `reusedBatchStableAlg` produces the
exact same final memory as `fusedAlg` at `RoundingModel.triv`. -/
theorem reusedBatchStable_execR_triv {B : Nat} (hB : 0 < B) (s : BlockState) :
    ∃ f, execR .triv (reusedBatchStableAlg "x" "y" B) s = some f ∧
      f.mem = fusedStep .triv "x" "y" hB (s.pids 0) s.mem := by
  let xs : Fin B → ℝ := readRowReal s.mem "x" (s.pids 0) B
  have hx : ∀ j : Fin B, s.readMem "x" (s.pid * B + j.val) = xs j := fun _ => rfl
  obtain ⟨f, hrun, _, hframe⟩ :=
    VeriTile.Bench.Examples.OnlineSoftmax.batchSoftmax_region_run B hB s xs hx
  refine ⟨f, by rw [execR_triv, batchStable_eq_realSource]; exact hrun, ?_⟩
  have hcell : ∀ j : Fin B, f.mem "y" (s.pids 0 * B + j.val) =
      MemCell.real (roundedStableSoftmaxRow .triv hB xs j) := by
    intro j
    obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
    have hrun' : exec (reusedBatchStableAlg "x" "y" (n + 1)) s = some f := by
      rw [batchStable_eq_realSource]; exact hrun
    simp [exec, reusedBatchStableAlg,
      VeriTile.Bench.Examples.OnlineSoftmax.Kernels.stableSoftmaxKernel,
      stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.uop,
      NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
      ComputeExpr.toAlgorithm?, Tile.reduceMaxDrop, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex] at hrun'
    subst f
    have hm := foldl_writeMem_eq_wrRowReal
      (((((((s.setReg "pid" TileDType.nat [] (Tile.scalar (s.pids 0))).setReg "offs" TileDType.nat [n + 1]
                  { data := fun i => s.pids 0 * (n + 1) + ↑i.1 }).setReg
              "x" TileDType.real [n + 1]
              { data := fun i => some (s.readMem "x" (s.pids 0 * (n + 1) + ↑i.1)) }).setReg
          "m" TileDType.real []
          (Tile.scalar (some (tileMax (Nat.succ_pos n) (readRowReal s.mem "x" (s.pids 0) (n + 1)))))).setReg
        "e" TileDType.real [n + 1]
        { data := fun i => some (Real.exp (s.readMem "x" (s.pids 0 * (n + 1) + ↑i.1) -
            tileMax (Nat.succ_pos n) (readRowReal s.mem "x" (s.pids 0) (n + 1)))) }).setReg
      "s" TileDType.real []
      (Tile.scalar (some (∑ i : Fin (n + 1), Real.exp (s.readMem "x" (s.pids 0 * (n + 1) + ↑i.1) -
        tileMax (Nat.succ_pos n) (readRowReal s.mem "x" (s.pids 0) (n + 1))))) )).setReg
      "y" TileDType.real [n + 1]
      { data := fun i => some (roundedStableSoftmaxRow .triv (Nat.succ_pos n)
          (readRowReal s.mem "x" (s.pids 0) (n + 1)) i.1) })
      "y" (s.pids 0) (n + 1)
      (roundedStableSoftmaxRow .triv (Nat.succ_pos n) (readRowReal s.mem "x" (s.pids 0) (n + 1)))
    exact (congrFun (congrFun hm "y") (s.pids 0 * (n + 1) + j.val)).trans (wrRowReal_at ..)
  funext r o
  by_cases h : r = "y" ∧ ∃ j : Fin B, o = s.pids 0 * B + j.val
  · obtain ⟨rfl, j, rfl⟩ := h
    rw [hcell j, fusedStep, wrRowReal_at]
  · rw [fusedStep, wrRowReal_other s.mem "y" (s.pids 0) B _ r o h]
    exact hframe r o (by
      by_cases hr : r = "y"
      · right; intro j hj; exact h ⟨hr, j, hj⟩
      · left; exact hr)

/-- `GridAccessFrame` for `reusedBatchStableAlg "x" "y" B` at `R = .triv`. -/
def reusedBatchStableFrame (M : Nat) {B : Nat} (hB : 0 < B) (s : BlockState) :
    GridAccessFrame .triv (reusedBatchStableAlg "x" "y" B) (rowGrid M) s where
  reads i := rowCells "x" B i
  writes i := rowCells "y" B i
  evalAgrees e _ t := evalOpR_triv e t
  covers i m := by
    obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
    simp [reusedBatchStableAlg,
      VeriTile.Bench.Examples.OnlineSoftmax.Kernels.stableSoftmaxKernel,
      ComputeExpr.toAlgorithm?, RoundedFootprint.stmtsFoot, RoundedFootprint.stmtFoot,
      stmtFoot, Foot.seq, memReads, opReads.eq_def, maskReads, stepStmtR_triv,
      stepStmt, evalOp.eq_def, Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
      NumericDType.sub, NumericDType.div, Tile.reduceMaxDrop, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
    exact ⟨accessCells_row (by simp [BlockState.setReg]) rfl,
           accessCells_row (by simp [BlockState.setReg]) rfl⟩
  frame i m f ran r n away := by
    obtain ⟨f', h', hm'⟩ := reusedBatchStable_execR_triv hB ({ s with mem := m }.withGridIndex i)
    rw [h'] at ran; cases ran
    rw [hm', withGridIndex_pids_zero, withGridIndex_mem]
    dsimp only [fusedStep]
    exact wrRowReal_other m "y" (rowPid i) B _ r n (by simpa [rowCells] using away)
  determined i m t agree f ran := by
    obtain ⟨f1, h1, hm1⟩ := reusedBatchStable_execR_triv hB ({ s with mem := m }.withGridIndex i)
    obtain ⟨f2, h2, hm2⟩ := reusedBatchStable_execR_triv hB ({ s with mem := t }.withGridIndex i)
    rw [h1] at ran; cases ran
    refine ⟨f2, h2, fun r n hw => ?_⟩
    obtain ⟨rfl, j, rfl⟩ := hw
    have hrow : readRowReal m "x" (rowPid i) B = readRowReal t "x" (rowPid i) B := by
      funext k
      simp only [readRowReal, rdReal]
      rw [agree "x" (rowPid i * B + k.val) ⟨rfl, k, rfl⟩]
    simp [hm1, hm2, fusedStep, hrow]

theorem reusedBatchStableFrame_independent (M : Nat) {B : Nat} (hB : 0 < B) (s : BlockState) :
    (reusedBatchStableFrame M hB s).Independent := by
  intro i j hne
  exact Set.disjoint_union_right.mpr
    ⟨rowCells_disjoint_region (by decide) i j, rowCells_disjoint hne⟩

/-- Reusing `OnlineSoftmax.online_output_run`: `reusedOnlineSoftmaxAlg` produces the
exact same final memory as `fusedAlg` at `RoundingModel.triv`. -/
theorem reusedOnlineSoftmax_execR_triv {B : Nat} (hB : 0 < B) (s : BlockState) :
    ∃ f, execR .triv (reusedOnlineSoftmaxAlg "x" "y" B) s = some f ∧
      f.mem = fusedStep .triv "x" "y" hB (s.pids 0) s.mem := by
  let xs : Fin B → ℝ := readRowReal s.mem "x" (s.pids 0) B
  have hx : VeriTile.Examples.InputLoadedAt s "x" B xs := fun _ => rfl
  obtain ⟨a, ha, hm, hl, hpid, hmem⟩ :=
    VeriTile.Bench.Examples.OnlineSoftmax.online_normalizer_run "x" "y" B hB s xs hx
  rw [(VeriTile.Bench.Examples.OnlineSoftmax.online_softmax_recurrence_eq_batch hB xs).1] at hm
  rw [(VeriTile.Bench.Examples.OnlineSoftmax.online_softmax_recurrence_eq_batch hB xs).2] at hl
  have hx' : VeriTile.Examples.InputLoadedAt a "x" B xs := by
    simpa [VeriTile.Examples.InputLoadedAt, BlockState.readMem, hpid, hmem] using hx
  obtain ⟨f, hrun, _, _⟩ :=
    VeriTile.Bench.Examples.OnlineSoftmax.online_output_run B hB s xs hx
  have hbody : (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body =
      (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineNormalizerKernel "x" "y" B).toAlgKernel.body ++
        (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body.drop 4 := by
    simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineNormalizerKernel,
      VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel,
      VeriTile.Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel,
      ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel,
      ComputeKernel.fromKernelBody, ComputeKernel.surfaceBody, ComputeStmt.listToAlgorithm?,
      ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
      Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
      MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
      NumericDType.eraseDType, ComputeDType.eraseDType, Except.bind, bind]
  have htail : stepStmts
      ((VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body.drop 4) a =
      some f := by
    have ha' : stepStmts
        (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineNormalizerKernel "x" "y" B).toAlgKernel.body s =
        some a := ha
    have hrun' : stepStmtsR .triv
        ((VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body) s =
        some f := by rw [stepStmtsR_triv]; exact hrun
    rw [hbody, stepStmtsR_append, stepStmtsR_triv, ha', Option.bind_some, stepStmtsR_triv] at hrun'
    exact hrun'
  refine ⟨f, by rw [execR_triv, onlineSoftmax_eq_realSource]; exact hrun, ?_⟩
  simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel,
    VeriTile.Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
    Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def,
    MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
    ComputeDType.eraseDType, Except.bind, bind,
    stepStmts, stepStmt, evalOp.eq_def, hm, hl, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div] at htail
  subst f
  have hpidA : a.pids 0 = s.pids 0 := by simpa [BlockState.pid_eq] using hpid
  have hrowA : ∀ j : Fin B, a.readMem "x" (s.pids 0 * B + j.val) = xs j := fun j => by
    have := hx' j
    simpa [VeriTile.Examples.InputLoadedAt, BlockState.pid_eq, hpidA] using this
  simp only [hpidA, hrowA]
  refine (foldl_writeMem_eq_wrRowReal _ "y" (s.pids 0) B
    (roundedStableSoftmaxRow .triv hB xs)).trans ?_
  change wrRowReal a.mem "y" (s.pids 0) B (roundedStableSoftmaxRow .triv hB xs) =
    fusedStep .triv "x" "y" hB (s.pids 0) s.mem
  rw [hmem]
  rfl

/-- Helper bounding `rangeFoot` of the `onlineSoftmaxKernel` normalizer loop. -/
private theorem onlineLoop_foot (B : Nat) {M : Nat} (i : GridIndex (rowGrid M)) :
    ∀ (cur : Nat) (t : BlockState), t.pids 0 = rowPid i →
      t.regs .nat [] "pid" = some (Tile.scalar (rowPid i)) →
      let loopBody : List Stmt := [
        .assign .real [] "xi" (.load .real (.region "x"
          (.add .nat .nil (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)) (.ref .nat [] "i"))) .none),
        .assign .real [] "m_new" (.max2 .nil (.ref .real [] "m") (.ref .real [] "xi")),
        .assign .real [] "l" (.add .real .nil
          (.mul .real .nil (.libdeviceExp (.sub .real .nil (.ref .real [] "m") (.ref .real [] "m_new")))
            (.ref .real [] "l"))
          (.libdeviceExp (.sub .real .nil (.ref .real [] "xi") (.ref .real [] "m_new")))),
        .assign .real [] "m" (.ref .real [] "m_new")]
      let foot := RoundedFootprint.rangeFoot .triv "i" cur B 1 loopBody t
      foot.1 ⊆ rowCells "x" B i ∧ foot.2 = ∅ := by
  intro cur
  induction hrem : B - cur generalizing cur with
  | zero =>
    intro t _ _
    have hge : ¬ cur < B := by omega
    simp [RoundedFootprint.rangeFoot, hge]
  | succ k ih =>
    intro t hp hreg
    have hlt : cur < B := by omega
    dsimp only
    rw [RoundedFootprint.rangeFoot]
    simp only [Nat.one_ne_zero, ↓reduceIte, hlt]
    have hbodyFoot :
        let t0 := t.setReg "i" .nat [] (Tile.scalar cur)
        let loopBody : List Stmt := [
          .assign .real [] "xi" (.load .real (.region "x"
            (.add .nat .nil (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)) (.ref .nat [] "i"))) .none),
          .assign .real [] "m_new" (.max2 .nil (.ref .real [] "m") (.ref .real [] "xi")),
          .assign .real [] "l" (.add .real .nil
            (.mul .real .nil (.libdeviceExp (.sub .real .nil (.ref .real [] "m") (.ref .real [] "m_new")))
              (.ref .real [] "l"))
            (.libdeviceExp (.sub .real .nil (.ref .real [] "xi") (.ref .real [] "m_new")))),
          .assign .real [] "m" (.ref .real [] "m_new")]
        (RoundedFootprint.stmtsFoot .triv loopBody t0).1 ⊆ rowCells "x" B i ∧
        (RoundedFootprint.stmtsFoot .triv loopBody t0).2 = ∅ := by
      simp only [RoundedFootprint.stmtsFoot, RoundedFootprint.stmtFoot, stmtFoot, Foot.seq,
        opReads.eq_def, stepStmtR_triv, stepStmt, evalOp.eq_def,
        BlockState.setReg, hreg, Tile.bop, NumericDType.add, NumericDType.mul]
      cases hm : t.regs .real [] "m" <;> cases hl : t.regs .real [] "l" <;>
        simp [hm, hl] <;>
        · intro c hc
          simp [accessCells, hreg, Tile.bop,
            NumericDType.add, NumericDType.mul, MaskOpt.Active] at hc
          subst hc
          exact ⟨rfl, ⟨cur, hlt⟩, rfl⟩
    have hstep : ∀ s',
        stepStmtsR .triv [
          .assign .real [] "xi" (.load .real (.region "x"
            (.add .nat .nil (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)) (.ref .nat [] "i"))) .none),
          .assign .real [] "m_new" (.max2 .nil (.ref .real [] "m") (.ref .real [] "xi")),
          .assign .real [] "l" (.add .real .nil
            (.mul .real .nil (.libdeviceExp (.sub .real .nil (.ref .real [] "m") (.ref .real [] "m_new")))
              (.ref .real [] "l"))
            (.libdeviceExp (.sub .real .nil (.ref .real [] "xi") (.ref .real [] "m_new")))),
          .assign .real [] "m" (.ref .real [] "m_new")]
          (t.setReg "i" .nat [] (Tile.scalar cur)) = some s' →
        s'.pids 0 = rowPid i ∧ s'.regs .nat [] "pid" = some (Tile.scalar (rowPid i)) := by
      intro s' hs'
      simp [stepStmtsR_triv, stepStmts, stepStmt, evalOp.eq_def, hreg,
        Tile.bop, NumericDType.add, NumericDType.mul] at hs'
      cases hm : t.regs .real [] "m" with
      | none => simp [hm] at hs'
      | some vm =>
        cases hl : t.regs .real [] "l" with
        | none => simp [hm, hl] at hs'
        | some vl =>
          simp [hm, hl] at hs'
          rw [← hs']
          exact ⟨hp, by simp [BlockState.setReg, hreg]⟩
    cases hst : stepStmtsR .triv _ (t.setReg "i" .nat [] (Tile.scalar cur)) with
    | none =>
      simp only [Foot.seq, Set.union_empty]
      exact hbodyFoot
    | some s' =>
      obtain ⟨hp', hreg'⟩ := hstep s' hst
      have hrec := ih (cur + 1) (by omega) s' hp' hreg'
      simp only [Foot.seq]
      exact ⟨Set.union_subset hbodyFoot.1 hrec.1, by rw [hbodyFoot.2, hrec.2, Set.empty_union]⟩

/-- `GridAccessFrame` for `reusedOnlineSoftmaxAlg "x" "y" B` at `R = .triv`. -/
def reusedOnlineSoftmaxFrame (M : Nat) {B : Nat} (hB : 0 < B) (s : BlockState) :
    GridAccessFrame .triv (reusedOnlineSoftmaxAlg "x" "y" B) (rowGrid M) s where
  reads i := rowCells "x" B i
  writes i := rowCells "y" B i
  evalAgrees e _ t := evalOpR_triv e t
  covers i m := by
    let s0 := ({ s with mem := m }).withGridIndex i
    rw [onlineSoftmax_eq_realSource]
    have hbody : (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body =
        (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineNormalizerKernel "x" "y" B).toAlgKernel.body ++
          (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body.drop 4 := by
      simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineNormalizerKernel,
        VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel,
        VeriTile.Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel,
        ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel,
        ComputeKernel.fromKernelBody, ComputeKernel.surfaceBody, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
        MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
        NumericDType.eraseDType, ComputeDType.eraseDType, Except.bind, bind]
    change (RoundedFootprint.stmtsFoot .triv
        (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body s0).1 ⊆ _ ∧
      (RoundedFootprint.stmtsFoot .triv
        (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body s0).2 ⊆ _
    rw [hbody, stmtsFoot_append]
    let xs : Fin B → ℝ := readRowReal m "x" (rowPid i) B
    have hx : VeriTile.Examples.InputLoadedAt s0 "x" B xs := by
      intro j; simp [s0, xs, readRowReal, rdReal, BlockState.pid_eq, BlockState.readMem]; rfl
    obtain ⟨a, ha, hm, hl, hpid, _⟩ :=
      VeriTile.Bench.Examples.OnlineSoftmax.online_normalizer_run "x" "y" B hB s0 xs hx
    have haR : stepStmtsR .triv
        (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineNormalizerKernel "x" "y" B).toAlgKernel.body s0 =
        some a := by rw [stepStmtsR_triv]; exact ha
    rw [haR]
    have hnorm :
        let foot := RoundedFootprint.stmtsFoot .triv
          (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineNormalizerKernel "x" "y" B).toAlgKernel.body s0
        foot.1 ⊆ rowCells "x" B i ∧ foot.2 = ∅ := by
      simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineNormalizerKernel,
        VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel,
        VeriTile.Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel,
        ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel,
        ComputeKernel.fromKernelBody, ComputeKernel.surfaceBody, ComputeStmt.listToAlgorithm?,
        ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?,
        Kernel.eraseDType, Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
        MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType,
        NumericDType.eraseDType, ComputeDType.eraseDType, Except.bind, bind,
        RoundedFootprint.stmtsFoot, RoundedFootprint.stmtFoot, stmtFoot, Foot.seq,
        opReads.eq_def, stepStmtR_triv, stepStmt, evalOp.eq_def]
      exact onlineLoop_foot B i 0
        (((s0.setReg "pid" .nat [] (Tile.scalar (s0.pids 0))).setReg "m" .real []
          (Tile.scalar (none : WithBot ℝ))).setReg "l" .real [] (Tile.scalar (some 0)))
        rfl (by simp [s0, BlockState.setReg])
    have htail :
        let foot := RoundedFootprint.stmtsFoot .triv
          ((VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel "x" "y" B).toAlgKernel.body.drop 4) a
        foot.1 ⊆ rowCells "x" B i ∧ foot.2 ⊆ rowCells "y" B i := by
      simp [VeriTile.Bench.Examples.OnlineSoftmax.RealSource.onlineSoftmaxKernel,
        VeriTile.Bench.Examples.OnlineSoftmax.Kernels.onlineSoftmaxKernel,
        ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel,
        ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
        ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
        Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def,
        MaskOpt.eraseDType.eq_def, VeriTile.Triton.eraseDType, NumericDType.eraseDType,
        ComputeDType.eraseDType, Except.bind, bind,
        RoundedFootprint.stmtsFoot, RoundedFootprint.stmtFoot, stmtFoot, Foot.seq,
        memReads, opReads.eq_def, maskReads, stepStmtR_triv, stepStmt, evalOp.eq_def,
        hm, hl, Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.sub,
        NumericDType.div]
      have hpidA : a.pids 0 = rowPid i := by
        have : a.pid = s0.pid := hpid
        simpa [s0, BlockState.pid_eq] using this
      exact ⟨accessCells_row (by simp [BlockState.setReg]) hpidA,
             accessCells_row (by simp [BlockState.setReg]) hpidA⟩
    simp only [Foot.seq]
    exact ⟨Set.union_subset hnorm.1 htail.1, by rw [hnorm.2, Set.empty_union]; exact htail.2⟩
  frame i m f ran r n away := by
    obtain ⟨f', h', hm'⟩ := reusedOnlineSoftmax_execR_triv hB ({ s with mem := m }.withGridIndex i)
    rw [h'] at ran; cases ran
    rw [hm', withGridIndex_pids_zero, withGridIndex_mem]
    dsimp only [fusedStep]
    exact wrRowReal_other m "y" (rowPid i) B _ r n (by simpa [rowCells] using away)
  determined i m t agree f ran := by
    obtain ⟨f1, h1, hm1⟩ := reusedOnlineSoftmax_execR_triv hB ({ s with mem := m }.withGridIndex i)
    obtain ⟨f2, h2, hm2⟩ := reusedOnlineSoftmax_execR_triv hB ({ s with mem := t }.withGridIndex i)
    rw [h1] at ran; cases ran
    refine ⟨f2, h2, fun r n hw => ?_⟩
    obtain ⟨rfl, j, rfl⟩ := hw
    have hrow : readRowReal m "x" (rowPid i) B = readRowReal t "x" (rowPid i) B := by
      funext k
      simp only [readRowReal, rdReal]
      rw [agree "x" (rowPid i * B + k.val) ⟨rfl, k, rfl⟩]
    simp [hm1, hm2, fusedStep, hrow]

theorem reusedOnlineSoftmaxFrame_independent (M : Nat) {B : Nat} (hB : 0 < B) (s : BlockState) :
    (reusedOnlineSoftmaxFrame M hB s).Independent := by
  intro i j hne
  exact Set.disjoint_union_right.mpr
    ⟨rowCells_disjoint_region (by decide) i j, rowCells_disjoint hne⟩

/-- Reusing `SoftmaxStableCorrect.stable_projection`: the dtype-erased `SoftmaxStable`
kernel has the exact same `AlgKernel` as `reusedBatchStableAlg`. -/
theorem reusedSoftmaxStableErased_eq_batchStable (B : Nat) :
    reusedSoftmaxStableErasedAlg "x" "y" B = reusedBatchStableAlg "x" "y" B := by
  have hproj := VeriTile.Bench.Examples.SoftmaxStableCorrect.stable_projection "x" "y" B
  have h1 : reusedSoftmaxStableErasedAlg "x" "y" B =
      (VeriTile.Bench.Examples.OnlineSoftmax.RealSource.batchSoftmaxKernel "x" "y" B).toAlgKernel := by
    simp [reusedSoftmaxStableErasedAlg, ComputeKernel.toAlgKernel, hproj]
  exact h1.trans (batchStable_eq_realSource B).symm

end
end VeriTile.Bench.Equiv.SoftmaxFusion
