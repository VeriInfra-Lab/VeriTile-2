import VeriTile.Triton.Core

/-! Typed occurrences in an algorithm kernel. The frame certificate checks
rounding at the address, mask and control inputs used by its kernel. -/
namespace VeriTile.Equiv
open Triton

inductive KernelSite where
  | stmt (s : Stmt)
  | expr {dtype shape} (e : Op dtype shape)

namespace KernelSite

private def address {d sh} : MemAccess d sh → KernelSite
  | .region _ off => .expr off
  | .ptr p => .expr p
  | .blockPtr p _ => .expr p

private def maskOperands {d sh} : MaskOpt d sh → List KernelSite
  | .none => []
  | .mask m => [.expr m]
  | .maskOther m other => [.expr m, .expr other]

private def activeMask {d sh} : MaskOpt d sh → List KernelSite
  | .none => []
  | .mask m | .maskOther m _ => [.expr m]

/-- Immediate expression operands, including nested load addresses, masks,
padding values, block-pointer offsets, strides and deltas. -/
private def operands {d sh} : Op d sh → List KernelSite
  | .const _ => []
  | .constFloat _ _ => []
  | .constNat _ => []
  | .constInt _ => []
  | .constBool _ => []
  | .negInf => []
  | .programId _ => []
  | .numPrograms _ => []
  | .ref _ _ _ => []
  | .arange _ => []
  | .philox4x32 _ _ _ seed c0 c1 c2 c3 => [.expr seed, .expr c0, .expr c1, .expr c2, .expr c3]
  | .uniform32 word => [.expr word]
  | .rand _ seed offsets => [.expr seed, .expr offsets]
  | .randTensor _ seed offsets => [.expr seed, .expr offsets]
  | .broadcast e _ => [.expr e]
  | .full _ e => [.expr e]
  | .withPrecision _ _ e => [.expr e]
  | .castFloat _ _ e => [.expr e]
  | .castNatToInt e => [.expr e]
  | .negFloat _ e => [.expr e]
  | .absFloat _ e => [.expr e]
  | .floatToInt _ _ _ e => [.expr e]
  | .floatToNat _ _ _ e => [.expr e]
  | .castIntToNat e => [.expr e]
  | .castRealToInt8 e => [.expr e]
  | .decodeFloat8E5 _ e => [.expr e]
  | .add _ _ a b => [.expr a, .expr b]
  | .sub _ _ a b => [.expr a, .expr b]
  | .mul _ _ a b => [.expr a, .expr b]
  | .div _ _ a b => [.expr a, .expr b]
  | .divRN _ a b => [.expr a, .expr b]
  | .natRequire a b => [.expr a, .expr b]
  | .intRequire a b => [.expr a, .expr b]
  | .floorDiv _ _ a b => [.expr a, .expr b]
  | .mod _ _ a b => [.expr a, .expr b]
  | .bitAnd _ a b => [.expr a, .expr b]
  | .bitOr _ a b => [.expr a, .expr b]
  | .bitXor _ a b => [.expr a, .expr b]
  | .shiftLeft _ a b => [.expr a, .expr b]
  | .shiftRight _ a b => [.expr a, .expr b]
  | .exp a => [.expr a]
  | .libdeviceExp a => [.expr a]
  | .libdeviceLog a => [.expr a]
  | .libdeviceExpm1 a => [.expr a]
  | .libdeviceTanh a => [.expr a]
  | .libdeviceLog1p a => [.expr a]
  | .exp2 a => [.expr a]
  | .log a => [.expr a]
  | .log2 a => [.expr a]
  | .sigmoid a => [.expr a]
  | .sqrt a => [.expr a]
  | .sqrtRN a => [.expr a]
  | .rsqrt a => [.expr a]
  | .libdeviceRsqrt a => [.expr a]
  | .tanh a => [.expr a]
  | .sin a => [.expr a]
  | .cos a => [.expr a]
  | .tan a => [.expr a]
  | .atan a => [.expr a]
  | .cosh a => [.expr a]
  | .sinh a => [.expr a]
  | .erf a => [.expr a]
  | .minPosInf a => [.expr a]
  | .lt _ _ a b => [.expr a, .expr b]
  | .le _ _ a b => [.expr a, .expr b]
  | .eq _ _ a b => [.expr a, .expr b]
  | .gt _ _ a b => [.expr a, .expr b]
  | .ge _ _ a b => [.expr a, .expr b]
  | .ne _ _ a b => [.expr a, .expr b]
  | .boolAnd _ a b => [.expr a, .expr b]
  | .boolOr _ a b => [.expr a, .expr b]
  | .boolNot a => [.expr a]
  | .max2 _ a b => [.expr a, .expr b]
  | .maximumFloat _ _ a b => [.expr a, .expr b]
  | .minimumFloat _ _ a b => [.expr a, .expr b]
  | .pow _ a b => [.expr a, .expr b]
  | .libdevicePowi _ a b => [.expr a, .expr b]
  | .where c a b => [.expr c, .expr a, .expr b]
  | .ite c a b => [.expr c, .expr a, .expr b]
  | .reduceMin _ _ a => [.expr a]
  | .reduceMax _ _ a => [.expr a]
  | .reduceMaxNat _ _ a => [.expr a]
  | .reduceMaxInt _ _ a => [.expr a]
  | .reduceSum _ _ a => [.expr a]
  | .reduceSumInt _ _ a => [.expr a]
  | .reduceSumBool _ _ a => [.expr a]
  | .reduceSumTyped _ _ _ a => [.expr a]
  | .reduceMaxTyped _ _ _ a => [.expr a]
  | .scan _ _ _ a => [.expr a]
  | .argMax _ a => [.expr a]
  | .argMaxInt _ a => [.expr a]
  | .argMaxTyped _ _ a _ => [.expr a]
  | .indexedMaxValue _ _ a => [.expr a]
  | .argMin _ a => [.expr a]
  | .sort _ a => [.expr a]
  | .dot a b _ => [.expr a, .expr b]
  | .dotAcc _ _ _ a b acc _ => [.expr a, .expr b, .expr acc]
  | .dotTyped _ _ _ a b _ => [.expr a, .expr b]
  | .dotInt a b _ => [.expr a, .expr b]
  | .transpose a => [.expr a]
  | .reshape _ a => [.expr a]
  | .remap _ _ a => [.expr a]
  | .join a b => [.expr a, .expr b]
  | .split _ a => [.expr a]
  | .expandDim _ a => [.expr a]
  | .ptrBase _ => []
  | .ptrAdd _ ptr off => [.expr ptr, .expr off]
  | .ptrSub _ ptr off => [.expr ptr, .expr off]
  | .makeBlockPtr _ _ _ _ _ _ => []
  | .makeBlockPtrDyn _ base _ _ _ _ => [.expr base]
  | .makeBlockPtrDynOffsets _ base _ _ _ offsets => [.expr base] ++ offsets.map expr
  | .makeBlockPtrDynMetadata _ base _ _ strides offsets => [.expr base] ++ strides.map expr ++ offsets.map expr
  | .advanceBlockPtr ptr _ => [.expr ptr]
  | .advanceBlockPtrDyn ptr deltas => [.expr ptr] ++ deltas.map expr
  | .load _ mem mask _ => address mem :: maskOperands mask
  | .natToReal a => [.expr a]
  | .intToReal a => [.expr a]

/-- Immediate children for collecting accesses. All branches are visited. A
load's fallback operand can read memory. Stores and atomics use only the
active-lane mask and never evaluate its fallback. -/
def children : KernelSite → List KernelSite
  | .expr e => operands e
  | .stmt (.assign _ _ _ e) => [.expr e]
  | .stmt (.store _ _ mem val mask) | .stmt (.atomicAdd _ _ mem val mask) =>
      address mem :: .expr val :: activeMask mask
  | .stmt (.atomicRMW _ _ _ mem val extra mask _) =>
      [address mem, .expr val] ++ extra.toList.map expr ++ activeMask mask
  | .stmt (.forLoop _ _ body) | .stmt (.forRange _ _ _ _ body) => body.map stmt
  | .stmt (.forRangeDyn _ a b step body) | .stmt (.forRangeInt _ a b step body) =>
      [.expr a, .expr b, .expr step] ++ body.map stmt
  | .stmt (.ifThen c body) => .expr c :: body.map stmt
  | .stmt (.ifThenElse c yes no) => .expr c :: (yes.map stmt ++ no.map stmt)

inductive InBody (body : List Stmt) : KernelSite → Prop where
  | root {st} (member : st ∈ body) : InBody body (.stmt st)
  | child {parent child} (above : InBody body parent) (direct : child ∈ parent.children) :
      InBody body child

/-- The operand values used to choose accessed cells, lanes, or control flow.
A load nested in a value contributes its own address and mask by `InBody`.
Expression-level `ite` reads its condition and both arms in `opReads`, so its
condition value does not choose a footprint. -/
def footprintInputs : KernelSite → List KernelSite
  | .expr (.load _ mem mask _) => address mem :: activeMask mask
  | .stmt (.store _ _ mem _ mask) | .stmt (.atomicAdd _ _ mem _ mask) =>
      address mem :: activeMask mask
  | .stmt (.atomicRMW _ _ _ mem _ _ mask _) => address mem :: activeMask mask
  | .stmt (.forRangeDyn _ a b step _) | .stmt (.forRangeInt _ a b step _) =>
      [.expr a, .expr b, .expr step]
  | .stmt (.ifThen c _) | .stmt (.ifThenElse c _ _) => [.expr c]
  | _ => []

def FootprintInput (body : List Stmt) (input : KernelSite) : Prop :=
  ∃ parent, InBody body parent ∧ input ∈ parent.footprintInputs

end KernelSite
end VeriTile.Equiv
