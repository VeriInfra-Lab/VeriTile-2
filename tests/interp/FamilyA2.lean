import bench.tritonbench_g.triton_softmax.Kernels
import bench.tritonbench_g.softmax_triton3.Kernels
import bench.tritonbench_g.log_softmax.Kernels
import bench.tritonbench_g.logsumexp_fwd.Kernels
import bench.tritonbench_g.mean_reduction.Kernels
import bench.tritonbench_g.ksoftmax_triton.Kernels
import bench.tritonbench_g.token_softmax_llama.Kernels
import bench.tritonbench_g.token_softmax_bloom.Kernels
import bench.tritonbench_g.l2_norm_triton1.Kernels
import bench.tritonbench_g.l2_norm_triton2.Kernels
import bench.tritonbench_g.l2_norm_bwd.Kernels
import bench.tritonbench_g.rms_norm_triton.Kernels
import bench.tritonbench_g.rmsnorm_fused.Kernels
import bench.tritonbench_g.rmsnorm_fused_llama.Kernels
import bench.tritonbench_g.rmsnorm_implementation.Kernels
import bench.tritonbench_g.fast_rms_layernorm.Kernels
import bench.tritonbench_g.fast_layernorm.Kernels
import bench.tritonbench_g.layer_norm_triton.Kernels
import bench.tritonbench_g.layer_norm_liger.Kernels
import bench.tritonbench_g.layer_norm_ops.Kernels
import bench.tritonbench_g.layer_norm_fwd.Kernels
import bench.tritonbench_g.layernorm_fwd_triton.Kernels
import bench.tritonbench_g.fused_layernorm_triton.Kernels
import bench.tritonbench_g.layer_norm_welfold.Kernels
import bench.tritonbench_g.cross_entropy1.Kernels
import bench.tritonbench_g.cross_entropy2.Kernels
import bench.tritonbench_g.cross_entropy_ops.Kernels
import bench.tritonbench_g.fast_ce_loss.Kernels
import bench.tritonbench_g.kldiv_compute.Kernels
import bench.tritonbench_g.kldiv_ops.Kernels
import bench.tritonbench_g.kldiv_triton.Kernels
import bench.tritonbench_g.max_reduction.Kernels
import bench.tritonbench_g.softmax_flaggems.Kernels
import bench.tritonbench_g.softmax_optimize.Kernels
import VeriTile.Interp.Reflect
import VeriTile.Interp.Run.FileProgram
import bench.tritonbench_g.matrix_reduction.Kernels
import bench.tritonbench_g.softmax_triton1.Kernels
import bench.tritonbench_g.softmax_triton2.Kernels

namespace VeriTile.Interp.Run.FamilyA2

open VeriTile.Triton
open VeriTile.Bench.TritonBenchG.MatrixReduction

def matrixReduction (rowStride rows columns : Nat) : ComputeKernel :=
  TypedSource.originalForKernel .fp32 "x_ptr" "y_ptr" rowStride 1 1 rows columns

reflect_kernel matrixReduction

private def matrixReductionEntry : FileEntry where
  inputs := ["x_ptr"]
  outputs := ["y_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["BLOCK_M", "BLOCK_N"] ["stride_xm", "stride_xn", "stride_y"]
    let rows ← naturalSetting cfg.constants "BLOCK_M"
    let columns ← naturalSetting cfg.constants "BLOCK_N"
    let rowStride ← naturalSetting cfg.scalars "stride_xm"
    let colStride ← naturalSetting cfg.scalars "stride_xn"
    let outStride ← naturalSetting cfg.scalars "stride_y"
    unless dims == [1] && rows > 0 && columns > 0 &&
      rowStride ≥ columns && colStride == 1 && outStride == 1 do
      throw "matrix_reduction expects one program, positive extents and unit inner and output strides"
    let [input] := ts | throw "matrix_reduction expects one input matrix"
    checkInput input .fp32 [rows, rowStride]
    runBinary64Files dims (matrixReduction.mirror rowStride rows columns)
      [("x_ptr", input)] [⟨"y_ptr", .fp32, [rows], none⟩]

def softmaxTriton1 (columns block : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.SoftmaxTriton1.softmax_kernel
    "output_ptr" "input_ptr" 0 0 columns 1 columns 1 columns block

reflect_kernel softmaxTriton1

def softmaxTriton2 (columns block : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.SoftmaxTriton2.softmax_kernel
    "output_ptr" "input_ptr" 0 0 columns 1 columns 1 columns block

reflect_kernel softmaxTriton2

private def softmaxEntry (kernel : Nat → Nat → QKernel) : FileEntry where
  inputs := ["input_ptr"]
  outputs := ["output_ptr"]
  carrier := "binary64"
  run cfg dims ts := do
    cfg.check ["BLOCK_SIZE"]
      ["input_row_stride", "input_col_stride", "output_row_stride", "output_col_stride", "n_cols"]
    let [rows] := dims | throw "row softmax expects a one-dimensional grid"
    let columns ← naturalSetting cfg.scalars "n_cols"
    let block ← naturalSetting cfg.constants "BLOCK_SIZE"
    let inputRow ← naturalSetting cfg.scalars "input_row_stride"
    let inputColumn ← naturalSetting cfg.scalars "input_col_stride"
    let outputRow ← naturalSetting cfg.scalars "output_row_stride"
    let outputColumn ← naturalSetting cfg.scalars "output_col_stride"
    unless rows > 0 && columns > 0 && columns ≤ block &&
        inputRow == columns && outputRow == columns && inputColumn == 1 && outputColumn == 1 do
      throw "row softmax expects contiguous nonempty rows contained in one block"
    let [input] := ts | throw "row softmax expects one input matrix"
    checkInput input .fp32 [rows, columns]
    runBinary64Files dims (kernel columns block)
      [("input_ptr", input)] [⟨"output_ptr", .fp32, [rows, columns], none⟩]

/-- Bind the call's runtime scalar registers before the reflected source body. -/
private def bindScalars : QKernel → List (RegName × Int) → List (RegName × ℚ) → QKernel
  | .mk inputs outputs body, integers, fp32 =>
    let intArgs := integers.map fun (name, value) => QStmt.assign .int [] name (.alg (.constInt value))
    let floatArgs := fp32.map fun (name, value) =>
      QStmt.assign .real [] name (.compute (.alg .fp32 (.const value)))
    .mk inputs outputs (intArgs ++ floatArgs ++ body)

/-- Register one concrete launch of a pinned benchmark. Shape and parameter
checks keep a manifest from silently replaying a different specialization. -/
private def fixedEntry (k : QKernel) (dims : List Nat) (settings : Settings)
    (inputs outputs : List Port) : FileEntry :=
  let rounded := Binary64.sourceRoundedAdmits k
  { inputs := inputs.map (·.name)
    outputs := outputs.map (·.name)
    carrier := if rounded then "source-rounded" else "binary64"
    sourceRoundedProbe := if rounded then some k else none
    run := fun actual grid ts => do
      actual.check (settings.constants.map Prod.fst) (settings.scalars.map Prod.fst)
      unless grid == dims &&
          settings.constants.all (fun (key, value) => actual.constants.lookup key == some value) &&
          settings.scalars.all (fun (key, value) => actual.scalars.lookup key == some value) do
        throw "grid or launch parameters do not match the registered specialization"
      unless ts.length == inputs.length do throw "unexpected input count"
      for (port, t) in inputs.zip ts do checkInput t port.dtype port.shape
      let tensors := inputs.map (·.name) |>.zip ts
      if rounded then runSourceRoundedFiles dims k tensors outputs
      else runBinary64Files dims k tensors outputs }

private def constRat (s : Settings) (key : String) : ℚ :=
  (s.constants.lookup key).getD 0

private def scalarRat (s : Settings) (key : String) : ℚ :=
  (s.scalars.lookup key).getD 0

private def constNat (s : Settings) (key : String) : Nat :=
  let q := constRat s key
  if q.den == 1 && q.num ≥ 0 then q.num.toNat else 0

private def scalarNat (s : Settings) (key : String) : Nat :=
  let q := scalarRat s key
  if q.den == 1 && q.num ≥ 0 then q.num.toNat else 0

private def scalarInt (s : Settings) (key : String) : Int :=
  let q := scalarRat s key
  if q.den == 1 then q.num else 0

private def constBool (s : Settings) (key : String) : Bool :=
  constRat s key != 0

private noncomputable def constReal (s : Settings) (key : String) : ℝ :=
  (constRat s key : ℝ)

private noncomputable def scalarReal (s : Settings) (key : String) : ℝ :=
  (scalarRat s key : ℝ)

section ScalarGuards
open Lean Meta Elab Term

private inductive LookupDomain where
  | nat | int | bool | rat

private partial def metaNat (e : Expr) : MetaM (Option Nat) := do
  let e ← whnf e
  match e with
  | .lit (.natVal n) => return some n
  | _ =>
    if e.isConstOf ``Nat.zero then return some 0
    else if e.isAppOfArity ``Nat.succ 1 then
      return (← metaNat e.appArg!).map (· + 1)
    else return none

private def metaInt (e : Expr) : MetaM (Option Int) := do
  let e ← whnf e
  if e.isAppOfArity ``Int.ofNat 1 then
    return (← metaNat e.appArg!).map Int.ofNat
  else if e.isAppOfArity ``Int.negSucc 1 then
    return (← metaNat e.appArg!).map Int.negSucc
  else return none

private def metaBool (e : Expr) : MetaM (Option Bool) := do
  let e ← whnf e
  if e.isConstOf ``Bool.true then return some Bool.true
  else if e.isConstOf ``Bool.false then return some Bool.false
  else return none

private def metaString (e : Expr) : MetaM (Option String) := do
  let e ← whnf e
  match e with
  | .lit (.strVal s) => return some s
  | _ => return none

private partial def metaRat (e : Expr) : MetaM (Option ℚ) := do
  let e' := e.consumeMData
  match e'.getAppFn.constName?, e'.getAppArgs with
  | some ``OfScientific.ofScientific, #[_, _, m, s, ex]
  | some ``Rat.ofScientific, #[m, s, ex] =>
    match ← metaNat m, ← metaBool s, ← metaNat ex with
    | some mant, some sign, some exp =>
      return some (Rat.ofScientific mant sign exp)
    | _, _, _ => return none
  | some ``Neg.neg, #[_, _, a] =>
    return (← metaRat a).map (- ·)
  | some ``HDiv.hDiv, #[_, _, _, _, a, b] =>
    return (· / ·) <$> (← metaRat a) <*> (← metaRat b)
  | _, _ =>
    let e ← whnf e'
    if e.isAppOfArity ``Rat.mk' 4 then
      let args := e.getAppArgs
      match ← metaInt args[0]!, ← metaNat args[1]! with
      | some num, some den =>
        if den == 0 then return none
        else return some (mkRat num den)
      | _, _ => return none
    else if e.isAppOfArity ``Rat.ofScientific 3 then
      let args := e.getAppArgs
      match ← metaNat args[0]!, ← metaBool args[1]!, ← metaNat args[2]! with
      | some mant, some sign, some exp =>
        return some (Rat.ofScientific mant sign exp)
      | _, _, _ => return none
    else return none

private partial def metaRealAsRat (e : Expr) : MetaM (Option ℚ) := do
  let e := e.consumeMData
  if e.isAppOfArity ``constReal 2 || e.isAppOfArity ``scalarReal 2 then
    if let some unfolded ← delta? e then
      return ← metaRealAsRat unfolded
  match e.getAppFn.constName?, e.getAppArgs with
  | some ``Rat.cast, #[_, _, q] => metaRat q
  | some ``OfNat.ofNat, #[_, n, _] =>
    return (← metaNat n).map (fun k => (k : ℚ))
  | some ``OfScientific.ofScientific, #[_, _, m, s, ex] =>
    metaRat (← mkAppOptM ``OfScientific.ofScientific #[mkConst ``Rat, none, m, s, ex])
  | some ``Neg.neg, #[_, _, a] =>
    return (← metaRealAsRat a).map (- ·)
  | some ``HAdd.hAdd, #[_, _, _, _, a, b] =>
    return (· + ·) <$> (← metaRealAsRat a) <*> (← metaRealAsRat b)
  | some ``HSub.hSub, #[_, _, _, _, a, b] =>
    return (· - ·) <$> (← metaRealAsRat a) <*> (← metaRealAsRat b)
  | some ``HMul.hMul, #[_, _, _, _, a, b] =>
    return (· * ·) <$> (← metaRealAsRat a) <*> (← metaRealAsRat b)
  | some ``HDiv.hDiv, #[_, _, _, _, a, b] =>
    return (· / ·) <$> (← metaRealAsRat a) <*> (← metaRealAsRat b)
  | _, _ => return none

private partial def metaList (e : Expr) : MetaM (Option (List Expr)) := do
  let e ← whnf e
  if e.isAppOfArity ``List.nil 1 then return some []
  else if e.isAppOfArity ``List.cons 3 then
    let args := e.getAppArgs
    let some rest ← metaList args[2]! | return none
    return some (args[1]! :: rest)
  else return none

private def metaPair (e : Expr) : MetaM (Option (Expr × Expr)) := do
  let e ← whnf e
  if e.isAppOfArity ``Prod.mk 4 then
    let args := e.getAppArgs
    return some (args[2]!, args[3]!)
  else return none

private def metaRatBindings (e : Expr) : MetaM (Option (List (String × ℚ))) := do
  let some elems ← metaList e | return none
  let mut out := []
  for elem in elems do
    let some (k, v) ← metaPair elem | return none
    let some key ← metaString k | return none
    let some val ← metaRat v | return none
    out := out ++ [(key, val)]
  return some out

private def metaIntBindings (e : Expr) : MetaM (Option (List (String × Int))) := do
  let some elems ← metaList e | return none
  let mut out := []
  for elem in elems do
    let some (k, v) ← metaPair elem | return none
    let some key ← metaString k | return none
    let some val ← metaInt v | return none
    out := out ++ [(key, val)]
  return some out

private def metaSettings (e : Expr) : MetaM (Option (List (String × ℚ) × List (String × ℚ))) := do
  let e ← whnf e
  if e.isAppOfArity ``Settings.mk 2 then
    let args := e.getAppArgs
    let some cs ← metaRatBindings args[0]! | return none
    let some ss ← metaRatBindings args[1]! | return none
    return some (cs, ss)
  else return none

private def lookupKind? (fn : Name) : Option (Bool × LookupDomain) :=
  if fn == ``constNat then some (Bool.true, .nat)
  else if fn == ``constBool then some (Bool.true, .bool)
  else if fn == ``constRat || fn == ``constReal then some (Bool.true, .rat)
  else if fn == ``scalarNat then some (Bool.false, .nat)
  else if fn == ``scalarInt then some (Bool.false, .int)
  else if fn == ``scalarRat || fn == ``scalarReal then some (Bool.false, .rat)
  else none

private partial def collectLookups (e : Expr)
    (init : Array (Bool × LookupDomain × String)) : MetaM (Array (Bool × LookupDomain × String)) := do
  let mut acc := init
  if let some fn := e.getAppFn.constName? then
    if let some (isConst, dom) := lookupKind? fn then
      let args := e.getAppArgs
      if args.size == 2 then
        if let some key ← metaString args[1]! then
          acc := acc.push (isConst, dom, key)
  match e with
  | .app f a =>
    acc ← collectLookups f acc
    collectLookups a acc
  | .lam _ t b _ =>
    acc ← collectLookups t acc
    collectLookups b acc
  | .letE _ t v b _ =>
    acc ← collectLookups t acc
    acc ← collectLookups v acc
    collectLookups b acc
  | .mdata _ inner => collectLookups inner acc
  | .proj _ _ inner => collectLookups inner acc
  | _ => return acc

private def domainOk (dom : LookupDomain) (q : ℚ) : Bool :=
  match dom with
  | .nat => q.den == 1 && q.num ≥ 0
  | .int => q.den == 1
  | .bool => q == 0 || q == 1
  | .rat => Bool.true

private partial def argMatches (a b : Expr) : MetaM (Except String Unit) := do
  if ← isProof a then return .ok ()
  let ty ← whnf (← inferType a)
  if ty.isConstOf ``Nat then
    match ← metaNat a, ← metaNat b with
    | some x, some y =>
      if x == y then return .ok () else return .error s!"Nat mismatch ({x} != {y})"
    | _, _ => return .error "non-concrete Nat argument"
  if ty.isConstOf ``Int then
    match ← metaInt a, ← metaInt b with
    | some x, some y =>
      if x == y then return .ok () else return .error s!"Int mismatch ({x} != {y})"
    | _, _ => return .error "non-concrete Int argument"
  if ty.isConstOf ``Bool then
    match ← metaBool a, ← metaBool b with
    | some x, some y =>
      if x == y then return .ok () else return .error s!"Bool mismatch ({x} != {y})"
    | _, _ => return .error "non-concrete Bool argument"
  if ty.isConstOf ``Real then
    match ← metaRealAsRat a, ← metaRealAsRat b with
    | some x, some y =>
      if x == y then return .ok () else return .error s!"Real mismatch ({x} != {y})"
    | _, _ => return .error "non-concrete Real argument"
  if ty.isConstOf ``Rat then
    match ← metaRat a, ← metaRat b with
    | some x, some y =>
      if x == y then return .ok () else return .error s!"Rat mismatch ({x} != {y})"
    | _, _ => return .error "non-concrete Rat argument"
  if ty.isConstOf ``String then
    match ← metaString a, ← metaString b with
    | some x, some y =>
      if x == y then return .ok () else return .error s!"String mismatch ({repr x} != {repr y})"
    | _, _ => return .error "non-concrete String argument"
  let env ← getEnv
  if let some structName := ty.getAppFn.constName? then
    if isStructure env structName then
      let a' ← whnf a
      let b' ← whnf b
      if a'.getAppFn == b'.getAppFn && a'.getAppArgs.size == b'.getAppArgs.size then
        let aArgs := a'.getAppArgs
        let bArgs := b'.getAppArgs
        for i in [:aArgs.size] do
          if let .error msg := ← argMatches aArgs[i]! bArgs[i]! then
            return .error s!"{structName} field {i}: {msg}"
        return .ok ()
      else
        return .error s!"{structName} constructor mismatch"
  if ← isDefEq a b then return .ok ()
  return .error s!"argument mismatch ({← ppExpr a} != {← ppExpr b})"

private def elabEntryMatches (k entry s : Ident) (body : Term) (cond? : Option Term) : TermElabM Expr := do
  let fail (msg : String) : TermElabM Expr := do
    logInfo m!"entry_matches% {k}: {msg}"
    return mkConst ``Bool.false
  let kName ← realizeGlobalConstNoOverloadWithInfo k
  let entryName ← realizeGlobalConstNoOverloadWithInfo entry
  let some kVal := (← getConstInfo kName).value? | return ← fail "kernel has no definition"
  let some entryVal := (← getConstInfo entryName).value? | return ← fail "entry has no definition"
  unless entryVal.getAppFn.isConstOf ``fixedEntry && entryVal.getAppArgs.size == 5 do
    return ← fail "entry is not a direct fixedEntry application"
  let entryArgs := entryVal.getAppArgs
  let kExpr := entryArgs[0]!
  let settingsExpr := entryArgs[2]!
  let some (consts, scalars) ← metaSettings settingsExpr
    | return ← fail "could not read concrete Settings from entry"
  let constKeys := consts.map Prod.fst
  let scalarKeys := scalars.map Prod.fst
  if constKeys.eraseDups.length != constKeys.length then
    return ← fail "duplicate constant key in Settings"
  if scalarKeys.eraseDups.length != scalarKeys.length then
    return ← fail "duplicate scalar key in Settings"
  let expectedMirror := kName ++ `mirror
  let mut boundScalars : List String := []
  if kExpr.isConstOf expectedMirror then
    pure ()
  else if kExpr.getAppFn.isConstOf ``bindScalars && kExpr.getAppArgs.size == 3 then
    let bArgs := kExpr.getAppArgs
    unless bArgs[0]!.isConstOf expectedMirror do
      return ← fail s!"bindScalars wraps {bArgs[0]!}, expected {expectedMirror}"
    let some ints ← metaIntBindings bArgs[1]! | return ← fail "non-concrete bindScalars ints"
    let some floats ← metaRatBindings bArgs[2]! | return ← fail "non-concrete bindScalars floats"
    for (name, z) in ints do
      unless scalars.lookup name == some (z : ℚ) do
        return ← fail s!"bindScalars int {name}={z} disagrees with Settings ({scalars.lookup name})"
      boundScalars := name :: boundScalars
    for (name, q) in floats do
      unless scalars.lookup name == some q do
        return ← fail s!"bindScalars float {name}={q} disagrees with Settings ({scalars.lookup name})"
      boundScalars := name :: boundScalars
  else
    return ← fail s!"fixedEntry kernel {kExpr} does not match {expectedMirror}"
  let sName := s.getId
  withLetDecl sName (mkConst ``Settings) settingsExpr fun sFVar => do
    let rhs ← Term.elabTermEnsuringType body (some (mkConst ``ComputeKernel))
    Term.synthesizeSyntheticMVarsNoPostponing
    let rhs ← instantiateMVars rhs
    let mut lookups ← collectLookups rhs #[]
    let mut condExpr? : Option Expr := none
    if let some condStx := cond? then
      let condExpr ← Term.elabTermEnsuringType condStx (some (mkConst ``Bool))
      Term.synthesizeSyntheticMVarsNoPostponing
      let condExpr ← instantiateMVars condExpr
      lookups ← collectLookups condExpr lookups
      condExpr? := some condExpr
    let mut usedConsts : List String := []
    let mut usedScalars : List String := []
    for (isConst, dom, key) in lookups do
      let table := if isConst then consts else scalars
      match table.lookup key with
      | none =>
        let kind := if isConst then "constant" else "scalar"
        return ← fail s!"lookup of missing {kind} '{key}'"
      | some q =>
        unless domainOk dom q do
          return ← fail s!"setting '{key}' value {q} fails domain check"
        if isConst then usedConsts := key :: usedConsts
        else usedScalars := key :: usedScalars
    for key in constKeys do
      unless usedConsts.contains key do
        return ← fail s!"registered constant '{key}' is not checked against kernel"
    for key in scalarKeys do
      unless usedScalars.contains key || boundScalars.contains key do
        return ← fail s!"registered scalar '{key}' is not checked against kernel"
    unless kVal.getAppFn == rhs.getAppFn && kVal.getAppArgs.size == rhs.getAppArgs.size do
      return ← fail "kernel head or arity mismatch"
    let lhsArgs := kVal.getAppArgs
    let rhsArgs := rhs.getAppArgs
    for i in [:lhsArgs.size] do
      if let .error msg := ← argMatches lhsArgs[i]! rhsArgs[i]! then
        return ← fail s!"argument {i}: {msg}"
    match condExpr? with
    | some condExpr => mkLetFVars #[sFVar] condExpr
    | none => return mkConst ``Bool.true

end ScalarGuards

open Lean Elab Term in
/-- Check that a reflected Family A2 kernel definition, any `bindScalars` prefix,
and its registered `fixedEntry` settings carry the exact same scalar and
constexpr values without modifying the reflection definitions. -/
local elab "entry_matches% " k:ident entry:ident " with " s:ident " => " body:term : term =>
  elabEntryMatches k entry s body none

open Lean Elab Term in
local elab "entry_matches% " k:ident entry:ident " with " s:ident " => " body:term
    " checking " cond:term : term =>
  elabEntryMatches k entry s body (some cond)

def tritonSoftmax (columns block : Nat) : ComputeKernel :=
  VeriTile.Bench.Repairs.TritonSoftmax.softmax_kernel
    "output_ptr" "input_ptr" 0 0 columns 1 columns 1 columns block

reflect_kernel tritonSoftmax

def maskedSoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.SoftmaxTriton3.softmax_kernel
    "output_ptr" "input_ptr" "mask_ptr" 3 3 4 Bool.true

reflect_kernel maskedSoftmax

def logSoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.LogSoftmax.Source.forwardKernel "output_ptr" "input_ptr" 3 3 2 2 4

reflect_kernel logSoftmax

def logsumexp : ComputeKernel :=
  VeriTile.Bench.Repairs.LogsumexpFwd.rowBlockKernel "x" "z" 3 4 Bool.false

reflect_kernel logsumexp

def meanReduction : ComputeKernel :=
  VeriTile.Bench.Repairs.MeanReduction.sourceKernel "X" "Mean" 3 5 2 4

reflect_kernel meanReduction

def ksoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.Ksoftmax.forwardKernel "Y" "X" "M" 6 3 6 3 3 3 4
    Bool.false (some "qk") Bool.false Bool.false

reflect_kernel ksoftmax

def tokenSoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided.sourceKernel .fp32
    "Logics" "B_Start_Loc" "B_Seqlen" "Prob_Out" 1 1 5 1 5 1 4

reflect_kernel tokenSoftmax

private def maskedSoftmaxEntry := fixedEntry maskedSoftmax.mirror [2]
  { constants := [("BLOCK_SIZE", 4)], scalars := [("row_stride", 3), ("n_cols", 3)] }
  [⟨"input_ptr", .fp32, [2, 3], none⟩, ⟨"mask_ptr", .fp32, [2, 3], none⟩]
  [⟨"output_ptr", .fp32, [2, 3], none⟩]

#guard entry_matches% maskedSoftmax maskedSoftmaxEntry with s =>
  VeriTile.Bench.Repairs.SoftmaxTriton3.softmax_kernel
    "output_ptr" "input_ptr" "mask_ptr"
    (scalarNat s "row_stride") (scalarNat s "n_cols") (constNat s "BLOCK_SIZE") Bool.true

private def logSoftmaxEntry := fixedEntry logSoftmax.mirror [2, 2]
  { constants := [("BLOCK_M", 2), ("BLOCK_N", 4)], scalars := [("M", 3), ("N", 3), ("K", 2)] }
  [⟨"input_ptr", .fp32, [3, 3, 2], none⟩] [⟨"output_ptr", .fp32, [3, 3, 2], none⟩]

#guard entry_matches% logSoftmax logSoftmaxEntry with s =>
  VeriTile.Bench.Repairs.LogSoftmax.Source.forwardKernel "output_ptr" "input_ptr"
    (scalarNat s "M") (scalarNat s "N") (scalarNat s "K")
    (constNat s "BLOCK_M") (constNat s "BLOCK_N")

private def logsumexpEntry := fixedEntry logsumexp.mirror [2, 1]
  { constants := [("D", 3), ("B", 4), ("HAS_SCALE", 0)], scalars := [("scale", 0)] }
  [⟨"x", .fp32, [2, 3], none⟩] [⟨"z", .fp32, [2, 1], none⟩]

#guard entry_matches% logsumexp logsumexpEntry with s =>
  VeriTile.Bench.Repairs.LogsumexpFwd.rowBlockKernel "x" "z"
    (constNat s "D") (constNat s "B") (constBool s "HAS_SCALE")
  checking scalarRat s "scale" == 0

private def meanReductionEntry := fixedEntry meanReduction.mirror [2]
  { constants := [("BLOCK_M", 2), ("BLOCK_N", 4)], scalars := [("M", 3), ("N", 5)] }
  [⟨"X", .fp32, [3, 5], none⟩] [⟨"Mean", .fp32, [3], none⟩]

#guard entry_matches% meanReduction meanReductionEntry with s =>
  VeriTile.Bench.Repairs.MeanReduction.sourceKernel "X" "Mean"
    (scalarNat s "M") (scalarNat s "N") (constNat s "BLOCK_M") (constNat s "BLOCK_N")

private def ksoftmaxEntry := fixedEntry ksoftmax.mirror [2, 2]
  { constants := [("LOG", 0), ("MASK_TYPE", 1), ("CAUSAL", 0), ("DEPTH", 4), ("IS_FP16", 0)]
    scalars := [("stride_ym", 6), ("stride_yn", 3), ("stride_xm", 6), ("stride_xn", 3),
      ("stride_m", 3), ("K", 3)] }
  [⟨"X", .fp32, [2, 2, 3], none⟩, ⟨"M", .fp32, [2, 3], none⟩]
  [⟨"Y", .fp32, [2, 2, 3], none⟩]

#guard entry_matches% ksoftmax ksoftmaxEntry with s =>
  VeriTile.Bench.Repairs.Ksoftmax.forwardKernel "Y" "X" "M"
    (scalarNat s "stride_ym") (scalarNat s "stride_yn")
    (scalarNat s "stride_xm") (scalarNat s "stride_xn")
    (scalarNat s "stride_m") (scalarNat s "K") (constNat s "DEPTH")
    (constBool s "LOG") (if constNat s "MASK_TYPE" == 1 then some "qk" else none)
    (constBool s "CAUSAL") (constBool s "IS_FP16")

private def tokenSoftmaxEntry := fixedEntry tokenSoftmax.mirror [2, 2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("stride_start", 1), ("stride_length", 1), ("stride_logic_h", 5),
      ("stride_logic_bs", 1), ("stride_prob_h", 5), ("stride_prob_bs", 1)] }
  [⟨"Logics", .fp32, [2, 5], none⟩, ⟨"B_Start_Loc", .int32, [2], none⟩,
    ⟨"B_Seqlen", .int32, [2], none⟩] [⟨"Prob_Out", .fp32, [2, 5], none⟩]

#guard entry_matches% tokenSoftmax tokenSoftmaxEntry with s =>
  VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided.sourceKernel .fp32
    "Logics" "B_Start_Loc" "B_Seqlen" "Prob_Out"
    (scalarNat s "stride_start") (scalarNat s "stride_length")
    (scalarNat s "stride_logic_h") (scalarNat s "stride_logic_bs")
    (scalarNat s "stride_prob_h") (scalarNat s "stride_prob_bs")
    (constNat s "BLOCK_SIZE")

noncomputable def l2Forward : ComputeKernel :=
  VeriTile.Bench.Repairs.L2NormTriton1.templateKernel "X" "Y" 3 4

reflect_kernel l2Forward

private def l2ForwardEntry := fixedEntry (bindScalars l2Forward.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_N", 4)]
    scalars := [("N", 3), ("eps", 1)] }
  [⟨"X", .fp32, [2, 3], none⟩]
  [⟨"Y", .fp32, [2, 3], none⟩]

#guard entry_matches% l2Forward l2ForwardEntry with s =>
  VeriTile.Bench.Repairs.L2NormTriton1.templateKernel "X" "Y"
    (scalarNat s "N") (constNat s "BLOCK_N")

noncomputable def l2Backward : ComputeKernel :=
  VeriTile.Bench.Repairs.L2NormBwd.sourceKernel "X" "DY" "DX" ⟨3, 1, 3, 1, 3, 1⟩ 3 4

reflect_kernel l2Backward

private def l2BackwardEntry := fixedEntry (bindScalars l2Backward.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_N", 4)]
    scalars := [("stride_x_row", 3), ("stride_x_col", 1), ("stride_dy_row", 3), ("stride_dy_col", 1), ("stride_dx_row", 3), ("stride_dx_col", 1), ("N", 3), ("eps", 1)] }
  [⟨"X", .fp32, [2, 3], none⟩, ⟨"DY", .fp32, [2, 3], none⟩]
  [⟨"DX", .fp32, [2, 3], none⟩]

#guard entry_matches% l2Backward l2BackwardEntry with s =>
  VeriTile.Bench.Repairs.L2NormBwd.sourceKernel "X" "DY" "DX"
    ⟨scalarNat s "stride_x_row", scalarNat s "stride_x_col",
     scalarNat s "stride_dy_row", scalarNat s "stride_dy_col",
     scalarNat s "stride_dx_row", scalarNat s "stride_dx_col"⟩
    (scalarNat s "N") (constNat s "BLOCK_N")

noncomputable def rmsNorm : ComputeKernel :=
  VeriTile.Bench.TritonBenchG.RmsNormTriton.rawKernel "Y" "X" "W" 3 1 3 1 3 4

reflect_kernel rmsNorm

private def rmsNormEntry := fixedEntry (bindScalars rmsNorm.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("y_stride_r", 3), ("y_stride_c", 1), ("x_stride_r", 3), ("x_stride_c", 1), ("N", 3), ("eps", 1)] }
  [⟨"X", .fp32, [2, 3], none⟩, ⟨"W", .fp32, [3], none⟩]
  [⟨"Y", .fp32, [2, 3], none⟩]

#guard entry_matches% rmsNorm rmsNormEntry with s =>
  VeriTile.Bench.TritonBenchG.RmsNormTriton.rawKernel "Y" "X" "W"
    (scalarNat s "y_stride_r") (scalarNat s "y_stride_c")
    (scalarNat s "x_stride_r") (scalarNat s "x_stride_c")
    (scalarNat s "N") (constNat s "BLOCK_SIZE")

noncomputable def rmsFused : ComputeKernel :=
  VeriTile.Bench.Repairs.RmsnormFused.sourceKernel "X" "Y" "W" 5 4

reflect_kernel rmsFused

private def rmsFusedEntry := fixedEntry (bindScalars rmsFused.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("stride", 5), ("N", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩]

#guard entry_matches% rmsFused rmsFusedEntry with s =>
  VeriTile.Bench.Repairs.RmsnormFused.sourceKernel "X" "Y" "W"
    (scalarNat s "N") (constNat s "BLOCK_SIZE")
  checking scalarNat s "stride" == scalarNat s "N"

noncomputable def rmsFusedLlama : ComputeKernel :=
  VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel "X" "Y" "W" 5 4

reflect_kernel rmsFusedLlama

private def rmsFusedLlamaEntry := fixedEntry (bindScalars rmsFusedLlama.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("stride", 5), ("N", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩]

#guard entry_matches% rmsFusedLlama rmsFusedLlamaEntry with s =>
  VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel "X" "Y" "W"
    (scalarNat s "N") (constNat s "BLOCK_SIZE") (scalarNat s "stride")

noncomputable def rmsImplementation : ComputeKernel :=
  VeriTile.Bench.Repairs.RmsnormImplementation.originalForKernel .fp32 .fp32 .fp32
    "x_ptr" "rms_w_ptr" "out_ptr" 10 5 1 1 10 5 1 5 4 1

reflect_kernel rmsImplementation

private def rmsImplementationEntry := fixedEntry rmsImplementation.mirror [2, 2]
  { constants := [("N_SIZE", 5), ("eps", 1), ("BLOCK_N_SIZE", 4)]
    scalars := [("stride_x_batch", 10), ("stride_x_m", 5), ("stride_x_k", 1), ("stride_rms_w", 1), ("stride_out_batch", 10), ("stride_out_m", 5), ("stride_out_k", 1)] }
  [⟨"x_ptr", .fp32, [2, 2, 5], none⟩, ⟨"rms_w_ptr", .fp32, [5], none⟩]
  [⟨"out_ptr", .fp32, [2, 2, 5], none⟩]

#guard entry_matches% rmsImplementation rmsImplementationEntry with s =>
  VeriTile.Bench.Repairs.RmsnormImplementation.originalForKernel .fp32 .fp32 .fp32
    "x_ptr" "rms_w_ptr" "out_ptr"
    (scalarNat s "stride_x_batch") (scalarNat s "stride_x_m") (scalarNat s "stride_x_k")
    (scalarNat s "stride_rms_w")
    (scalarNat s "stride_out_batch") (scalarNat s "stride_out_m") (scalarNat s "stride_out_k")
    (constNat s "N_SIZE") (constNat s "BLOCK_N_SIZE") (constReal s "eps")

noncomputable def fastRms : ComputeKernel :=
  VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularRuntimeKernel "Y" "X" "W" "r" 3 3 1 1 3 4

reflect_kernel fastRms

private def fastRmsEntry := fixedEntry (bindScalars fastRms.mirror [] [("eps", 1)]) [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("Y_row_stride", 3), ("X_row_stride", 3), ("W_row_stride", 1), ("r_row_stride", 1), ("n_cols", 3), ("eps", 1)] }
  [⟨"X", .fp32, [2, 3], none⟩, ⟨"W", .fp32, [3], none⟩]
  [⟨"Y", .fp32, [2, 3], none⟩, ⟨"r", .fp32, [2], none⟩]

#guard entry_matches% fastRms fastRmsEntry with s =>
  VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularRuntimeKernel "Y" "X" "W" "r"
    (scalarNat s "Y_row_stride") (scalarNat s "X_row_stride")
    (scalarNat s "W_row_stride") (scalarNat s "r_row_stride")
    (scalarNat s "n_cols") (constNat s "BLOCK_SIZE")

private def pairTree : DSL.WelfordSource.Tree 4 :=
  .node (.node (.leaf 0) (.leaf 1)) (.node (.leaf 2) (.leaf 3))

noncomputable def fastLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.FastLayernorm.forwardBodyPastedKernel "Y" "X" "W" "b" "r" "mu" 8 Bool.true

reflect_kernel fastLayerNorm

private def fastLayerNormEntry := fixedEntry
  (bindScalars fastLayerNorm.mirror [("Y_row_stride", 5), ("X_row_stride", 5), ("n_cols", 5)] [("eps", 1)]) [2]
  { constants := [("BLOCK_SIZE", 8), ("HAS_BIAS", 1)]
    scalars := [("Y_row_stride", 5), ("X_row_stride", 5), ("n_cols", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩, ⟨"b", .fp32, [5], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩, ⟨"r", .fp32, [2], none⟩, ⟨"mu", .fp32, [2], none⟩]

#guard entry_matches% fastLayerNorm fastLayerNormEntry with s =>
  VeriTile.Bench.Repairs.FastLayernorm.forwardBodyPastedKernel "Y" "X" "W" "b" "r" "mu"
    (constNat s "BLOCK_SIZE") (constBool s "HAS_BIAS")

noncomputable def tritonLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel "X" "Y" "W" "B" "Mean" "Rstd" 5 5 4 1

reflect_kernel tritonLayerNorm

private def tritonLayerNormEntry := fixedEntry tritonLayerNorm.mirror [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("stride", 5), ("N", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩, ⟨"B", .fp32, [5], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩, ⟨"Mean", .fp32, [2], none⟩, ⟨"Rstd", .fp32, [2], none⟩]

#guard entry_matches% tritonLayerNorm tritonLayerNormEntry with s =>
  VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel "X" "Y" "W" "B" "Mean" "Rstd"
    (scalarNat s "stride") (scalarNat s "N") (constNat s "BLOCK_SIZE") (scalarReal s "eps")

noncomputable def ligerLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.LayerNormLiger.Forward.sourceKernel
    "Y_ptr" 5 "X_ptr" 5 "W_ptr" 1 "B_ptr" 1 "Mean_ptr" 1 "RSTD_ptr" 1 5 1 8

reflect_kernel ligerLayerNorm

private def ligerLayerNormEntry := fixedEntry ligerLayerNorm.mirror [2]
  { constants := [("BLOCK_SIZE", 8)]
    scalars := [("Y_row_stride", 5), ("X_row_stride", 5), ("W_row_stride", 1), ("B_row_stride", 1), ("Mean_row_stride", 1), ("RSTD_row_stride", 1), ("n_cols", 5), ("eps", 1)] }
  [⟨"X_ptr", .fp32, [2, 5], none⟩, ⟨"W_ptr", .fp32, [5], none⟩, ⟨"B_ptr", .fp32, [5], none⟩]
  [⟨"Y_ptr", .fp32, [2, 5], none⟩, ⟨"Mean_ptr", .fp32, [2], none⟩, ⟨"RSTD_ptr", .fp32, [2], none⟩]

#guard entry_matches% ligerLayerNorm ligerLayerNormEntry with s =>
  VeriTile.Bench.Repairs.LayerNormLiger.Forward.sourceKernel
    "Y_ptr" (scalarNat s "Y_row_stride") "X_ptr" (scalarNat s "X_row_stride")
    "W_ptr" (scalarNat s "W_row_stride") "B_ptr" (scalarNat s "B_row_stride")
    "Mean_ptr" (scalarNat s "Mean_row_stride") "RSTD_ptr" (scalarNat s "RSTD_row_stride")
    (scalarNat s "n_cols") (scalarReal s "eps") (constNat s "BLOCK_SIZE")

noncomputable def layerNormOps : ComputeKernel :=
  VeriTile.Bench.Repairs.LayerNormOps.forwardSourcePastedKernel .fp32
    "X" "Y" "W" "B" "RESIDUAL" "RESIDUAL_OUT" "Mean" "Rstd" 5 5 5 5 5 8 1 Bool.false Bool.true Bool.true Bool.true

reflect_kernel layerNormOps

private def layerNormOpsEntry := fixedEntry layerNormOps.mirror [2]
  { constants := [("IS_RMS_NORM", 0), ("BLOCK_N", 8), ("HAS_RESIDUAL", 1), ("STORE_RESIDUAL_OUT", 1), ("HAS_BIAS", 1)]
    scalars := [("stride_x_row", 5), ("stride_y_row", 5), ("stride_res_row", 5), ("stride_res_out_row", 5), ("N", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩, ⟨"B", .fp32, [5], none⟩, ⟨"RESIDUAL", .fp32, [2, 5], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩, ⟨"RESIDUAL_OUT", .fp32, [2, 5], none⟩, ⟨"Mean", .fp32, [2], none⟩, ⟨"Rstd", .fp32, [2], none⟩]

#guard entry_matches% layerNormOps layerNormOpsEntry with s =>
  VeriTile.Bench.Repairs.LayerNormOps.forwardSourcePastedKernel .fp32
    "X" "Y" "W" "B" "RESIDUAL" "RESIDUAL_OUT" "Mean" "Rstd"
    (scalarNat s "stride_x_row") (scalarNat s "stride_y_row")
    (scalarNat s "stride_res_row") (scalarNat s "stride_res_out_row")
    (scalarNat s "N") (constNat s "BLOCK_N") (scalarReal s "eps")
    (constBool s "IS_RMS_NORM") (constBool s "HAS_RESIDUAL")
    (constBool s "STORE_RESIDUAL_OUT") (constBool s "HAS_BIAS")

noncomputable def layerNormFwd : ComputeKernel :=
  VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.originalKernel
    "X" "Y" "W" "B" "RESIDUAL" "X1" "W1" "B1" "Y1" "RESIDUAL_OUT" "ROWSCALE"
    "SEEDS" "DROPOUT_MASK" "Mean" "Rstd" 5 5 5 5 5 5 2 5 1 0 Bool.false 8
    ⟨by decide, by decide, 3, by decide⟩ Bool.true Bool.true Bool.true Bool.false Bool.false Bool.true Bool.true Bool.true Bool.true

reflect_kernel layerNormFwd

private def layerNormFwdEntry := fixedEntry layerNormFwd.mirror [2]
  { constants := [("IS_RMS_NORM", 0), ("BLOCK_N", 8), ("HAS_RESIDUAL", 1), ("STORE_RESIDUAL_OUT", 1), ("HAS_BIAS", 1), ("HAS_DROPOUT", 0), ("STORE_DROPOUT_MASK", 0), ("HAS_ROWSCALE", 1), ("HAS_X1", 1), ("HAS_W1", 1), ("HAS_B1", 1)]
    scalars := [("SEEDS", 0), ("DROPOUT_MASK", 0), ("stride_x_row", 5), ("stride_y_row", 5), ("stride_res_row", 5), ("stride_res_out_row", 5), ("stride_x1_row", 5), ("stride_y1_row", 5), ("M", 2), ("N", 5), ("eps", 1), ("dropout_p", 0)] }
  [⟨"X", .fp32, [2, 5], none⟩, ⟨"W", .fp32, [5], none⟩, ⟨"B", .fp32, [5], none⟩, ⟨"RESIDUAL", .fp32, [2, 5], none⟩, ⟨"X1", .fp32, [2, 5], none⟩, ⟨"W1", .fp32, [5], none⟩, ⟨"B1", .fp32, [5], none⟩, ⟨"ROWSCALE", .fp32, [4], none⟩]
  [⟨"Y", .fp32, [2, 5], none⟩, ⟨"Y1", .fp32, [2, 5], none⟩, ⟨"RESIDUAL_OUT", .fp32, [2, 5], none⟩, ⟨"Mean", .fp32, [2], none⟩, ⟨"Rstd", .fp32, [2], none⟩]

#guard entry_matches% layerNormFwd layerNormFwdEntry with s =>
  VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.originalKernel
    "X" "Y" "W" "B" "RESIDUAL" "X1" "W1" "B1" "Y1" "RESIDUAL_OUT" "ROWSCALE"
    "SEEDS" "DROPOUT_MASK" "Mean" "Rstd"
    (scalarNat s "stride_x_row") (scalarNat s "stride_y_row")
    (scalarNat s "stride_res_row") (scalarNat s "stride_res_out_row")
    (scalarNat s "stride_x1_row") (scalarNat s "stride_y1_row")
    (scalarNat s "M") (scalarNat s "N") (scalarReal s "eps") (scalarReal s "dropout_p")
    (constBool s "IS_RMS_NORM") (constNat s "BLOCK_N")
    ⟨by decide, by decide, 3, by decide⟩
    (constBool s "HAS_RESIDUAL") (constBool s "STORE_RESIDUAL_OUT") (constBool s "HAS_BIAS")
    (constBool s "HAS_DROPOUT") (constBool s "STORE_DROPOUT_MASK") (constBool s "HAS_ROWSCALE")
    (constBool s "HAS_X1") (constBool s "HAS_W1") (constBool s "HAS_B1")
  checking scalarNat s "SEEDS" == 0 && scalarNat s "DROPOUT_MASK" == 0

noncomputable def headLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.LayernormFwdTriton.runtimeKernel .fp32 "X" "W" "Y"
    10 5 1 10 5 1 5 1 5 4

reflect_kernel headLayerNorm

private def headLayerNormEntry := fixedEntry (bindScalars headLayerNorm.mirror [] [("eps", 1)]) [2, 2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("stride_x_N", 10), ("stride_x_hn", 5), ("stride_x_hd", 1), ("stride_y_N", 10), ("stride_y_hn", 5), ("stride_y_hd", 1), ("stride_w_hn", 5), ("stride_w_hd", 1), ("N", 5), ("eps", 1)] }
  [⟨"X", .fp32, [2, 2, 5], none⟩, ⟨"W", .fp32, [2, 5], none⟩]
  [⟨"Y", .fp32, [2, 2, 5], none⟩]

#guard entry_matches% headLayerNorm headLayerNormEntry with s =>
  VeriTile.Bench.Repairs.LayernormFwdTriton.runtimeKernel .fp32 "X" "W" "Y"
    (scalarNat s "stride_x_N") (scalarNat s "stride_x_hn") (scalarNat s "stride_x_hd")
    (scalarNat s "stride_y_N") (scalarNat s "stride_y_hn") (scalarNat s "stride_y_hd")
    (scalarNat s "stride_w_hn") (scalarNat s "stride_w_hd")
    (scalarNat s "N") (constNat s "BLOCK_SIZE")

noncomputable def welfordLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.FusedLayernormTriton.Pasted.originalKernel
    "in_out_ptr0" "in_ptr0" "in_ptr1" "in_ptr2" "out_ptr0" "out_ptr1" 2 4 4 pairTree

reflect_kernel welfordLayerNorm

private def welfordLayerNormEntry := fixedEntry welfordLayerNorm.mirror [2]
  { constants := [("XBLOCK", 1), ("RBLOCK", 4)]
    scalars := [("xnumel", 2), ("rnumel", 4)] }
  [⟨"in_ptr0", .fp32, [2, 4], none⟩, ⟨"in_ptr1", .fp32, [4], none⟩, ⟨"in_ptr2", .fp32, [4], none⟩]
  [⟨"out_ptr0", .fp32, [2], none⟩, ⟨"in_out_ptr0", .fp32, [2], none⟩, ⟨"out_ptr1", .bf16, [2, 4], none⟩]

#guard entry_matches% welfordLayerNorm welfordLayerNormEntry with s =>
  VeriTile.Bench.Repairs.FusedLayernormTriton.Pasted.originalKernel
    "in_out_ptr0" "in_ptr0" "in_ptr1" "in_ptr2" "out_ptr0" "out_ptr1"
    (scalarNat s "xnumel") (scalarNat s "rnumel") (constNat s "RBLOCK") pairTree
  checking constNat s "XBLOCK" == 1

noncomputable def orderedLayerNorm : ComputeKernel :=
  VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.sourceKernel
    "in_out_ptr0" "in_out_ptr1" "in_ptr0" "in_ptr1" "in_ptr2" "out_ptr0" 2 4 4 pairTree

reflect_kernel orderedLayerNorm

private def orderedLayerNormEntry := fixedEntry orderedLayerNorm.mirror [2]
  { constants := [("XBLOCK", 1), ("RBLOCK", 4)]
    scalars := [("xnumel", 2), ("rnumel", 4)] }
  [⟨"in_ptr0", .fp32, [2, 4], none⟩, ⟨"in_ptr1", .fp32, [4], none⟩, ⟨"in_ptr2", .fp32, [4], none⟩]
  [⟨"in_out_ptr0", .fp32, [2], none⟩, ⟨"in_out_ptr1", .fp32, [2], none⟩, ⟨"out_ptr0", .bf16, [2, 4], none⟩]

#guard entry_matches% orderedLayerNorm orderedLayerNormEntry with s =>
  VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.sourceKernel
    "in_out_ptr0" "in_out_ptr1" "in_ptr0" "in_ptr1" "in_ptr2" "out_ptr0"
    (scalarNat s "xnumel") (scalarNat s "rnumel") (constNat s "RBLOCK") pairTree
  checking constNat s "XBLOCK" == 1

private noncomputable def ceParams : VeriTile.Bench.Repairs.CrossEntropy1.Parameters where
  loss := "loss_ptr"
  lse := "lse_ptr"
  logits := "logits_ptr"
  gradient := "unused_gradient"
  upstream := "unused_upstream"
  labels := "labels_ptr"
  rows := 2
  cols := 3
  totalClasses := 3
  classStart := 2
  ignored := -100
  logitsStride := 3
  gradientStride := 3
  upstreamStride := 1
  block := 4
  smoothing := 1 / 4
  squareScale := 1 / 8
  hasSmoothing := Bool.true
  split := Bool.false

private def ceIntegers : List (RegName × Int) :=
  [("ignored_index", -100), ("total_classes", 3), ("class_start_idx", 2),
   ("n_cols", 3), ("n_rows", 2), ("logits_row_stride", 3)]

private def ceFloats : List (RegName × ℚ) :=
  [("smoothing", 1 / 4), ("lse_square_scale", 1 / 8)]

noncomputable def crossEntropy1 : ComputeKernel :=
  VeriTile.Bench.Repairs.CrossEntropy1.forwardKernel ceParams

reflect_kernel crossEntropy1

private def crossEntropy1Entry := fixedEntry (bindScalars crossEntropy1.mirror ceIntegers ceFloats) [2, 1]
  { constants := [("BLOCK_SIZE", 4), ("HAS_SMOOTHING", 1), ("SPLIT", 0)]
    scalars := [("smoothing", 0.25), ("lse_square_scale", 0.125), ("ignored_index", -100), ("total_classes", 3), ("class_start_idx", 2), ("n_cols", 3), ("n_rows", 2), ("logits_row_stride", 3)] }
  [⟨"logits_ptr", .fp32, [2, 3], none⟩, ⟨"labels_ptr", .int64, [2], none⟩]
  [⟨"loss_ptr", .fp32, [2], none⟩, ⟨"lse_ptr", .fp32, [2], none⟩]

local macro "ceParamsOf% " s:term : term =>
  `({ loss := "loss_ptr"
      lse := "lse_ptr"
      logits := "logits_ptr"
      gradient := "unused_gradient"
      upstream := "unused_upstream"
      labels := "labels_ptr"
      rows := scalarNat $s "n_rows"
      cols := scalarNat $s "n_cols"
      totalClasses := scalarNat $s "total_classes"
      classStart := scalarNat $s "class_start_idx"
      ignored := scalarInt $s "ignored_index"
      logitsStride := scalarNat $s "logits_row_stride"
      gradientStride := 3
      upstreamStride := 1
      block := constNat $s "BLOCK_SIZE"
      smoothing := scalarReal $s "smoothing"
      squareScale := scalarReal $s "lse_square_scale"
      hasSmoothing := constBool $s "HAS_SMOOTHING"
      split := constBool $s "SPLIT" : VeriTile.Bench.Repairs.CrossEntropy1.Parameters })

#guard entry_matches% crossEntropy1 crossEntropy1Entry with s =>
  VeriTile.Bench.Repairs.CrossEntropy1.forwardKernel (ceParamsOf% s)

noncomputable def crossEntropy2 : ComputeKernel :=
  VeriTile.Bench.Repairs.CrossEntropy2.forwardKernel
    { toParameters := ceParams, zLoss := "z_loss_ptr", logitScale := 2 }

reflect_kernel crossEntropy2

private def crossEntropy2Entry := fixedEntry (bindScalars crossEntropy2.mirror ceIntegers (ceFloats ++ [("logit_scale", 2)])) [2, 1]
  { constants := [("BLOCK_SIZE", 4), ("HAS_SMOOTHING", 1), ("SPLIT", 0)]
    scalars := [("smoothing", 0.25), ("logit_scale", 2), ("lse_square_scale", 0.125), ("ignored_index", -100), ("total_classes", 3), ("class_start_idx", 2), ("n_cols", 3), ("n_rows", 2), ("logits_row_stride", 3)] }
  [⟨"logits_ptr", .fp32, [2, 3], none⟩, ⟨"labels_ptr", .int32, [2], none⟩]
  [⟨"loss_ptr", .fp32, [2], none⟩, ⟨"lse_ptr", .fp32, [2], none⟩, ⟨"z_loss_ptr", .fp32, [2], none⟩]

#guard entry_matches% crossEntropy2 crossEntropy2Entry with s =>
  VeriTile.Bench.Repairs.CrossEntropy2.forwardKernel
    { toParameters := ceParamsOf% s, zLoss := "z_loss_ptr", logitScale := scalarReal s "logit_scale" }

noncomputable def crossEntropyOps : ComputeKernel :=
  VeriTile.Bench.Repairs.CrossEntropyOps.forwardKernel
    { toParameters := ceParams, zloss := "z_loss_ptr", logitScale := 2 }

reflect_kernel crossEntropyOps

private def crossEntropyOpsEntry := fixedEntry (bindScalars crossEntropyOps.mirror ceIntegers (ceFloats ++ [("logit_scale", 2)])) [2, 1]
  { constants := [("BLOCK_SIZE", 4), ("HAS_SMOOTHING", 1), ("SPLIT", 0)]
    scalars := [("smoothing", 0.25), ("logit_scale", 2), ("lse_square_scale", 0.125), ("ignored_index", -100), ("total_classes", 3), ("class_start_idx", 2), ("n_cols", 3), ("n_rows", 2), ("logits_row_stride", 3)] }
  [⟨"logits_ptr", .fp32, [2, 3], none⟩, ⟨"labels_ptr", .int64, [2], none⟩]
  [⟨"loss_ptr", .fp32, [2], none⟩, ⟨"lse_ptr", .fp32, [2], none⟩, ⟨"z_loss_ptr", .fp32, [2], none⟩]

#guard entry_matches% crossEntropyOps crossEntropyOpsEntry with s =>
  VeriTile.Bench.Repairs.CrossEntropyOps.forwardKernel
    { toParameters := ceParamsOf% s, zloss := "z_loss_ptr", logitScale := scalarReal s "logit_scale" }

noncomputable def fastCrossEntropy : ComputeKernel :=
  VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel Bool.false Bool.true
    "logits_ptr" "loss_ptr" "logsumexp_ptr" "labels_ptr" 3 3 4 1 2

reflect_kernel fastCrossEntropy

private def fastCrossEntropyEntry := fixedEntry fastCrossEntropy.mirror [2]
  { constants := [("VOCAB_SIZE", 3), ("BLOCK_SIZE", 4), ("DO_SOFTCAPPING", 0), ("SOFTCAP", 1), ("DO_LOGIT_SCALING", 1), ("LOGIT_SCALE", 2)]
    scalars := [("logits_row_stride", 3)] }
  [⟨"logits_ptr", .fp32, [2, 3], none⟩, ⟨"labels_ptr", .int64, [2], none⟩]
  [⟨"loss_ptr", .fp32, [2], none⟩, ⟨"logsumexp_ptr", .fp32, [2], none⟩]

#guard entry_matches% fastCrossEntropy fastCrossEntropyEntry with s =>
  VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel
    (constBool s "DO_SOFTCAPPING") (constBool s "DO_LOGIT_SCALING")
    "logits_ptr" "loss_ptr" "logsumexp_ptr" "labels_ptr"
    (constNat s "VOCAB_SIZE") (scalarNat s "logits_row_stride") (constNat s "BLOCK_SIZE")
    (constReal s "SOFTCAP") (constReal s "LOGIT_SCALE")

noncomputable def klCompute : ComputeKernel :=
  VeriTile.Bench.Repairs.KldivCompute.KernelDSL.originalForKernel .fp32 .fp32 .fp32
    "x_ptr" "y_ptr" "output_ptr" 5 4

reflect_kernel klCompute

private def klComputeEntry := fixedEntry klCompute.mirror [2]
  { constants := [("BLOCK_SIZE", 4)]
    scalars := [("n_elements", 5)] }
  [⟨"x_ptr", .fp32, [5], none⟩, ⟨"y_ptr", .fp32, [5], none⟩]
  [⟨"output_ptr", .fp32, [5], none⟩]

#guard entry_matches% klCompute klComputeEntry with s =>
  VeriTile.Bench.Repairs.KldivCompute.KernelDSL.originalForKernel .fp32 .fp32 .fp32
    "x_ptr" "y_ptr" "output_ptr" (scalarNat s "n_elements") (constNat s "BLOCK_SIZE")

noncomputable def klOps : ComputeKernel :=
  VeriTile.Bench.Repairs.KldivOps.forwardKernel "y_ptr" "gt_ptr" "loss_ptr" 5 5 1 5 4
    Bool.false 1

reflect_kernel klOps

private def klOpsEntry := fixedEntry (bindScalars klOps.mirror [] [("eps", 1 / 4)]) [2]
  { constants := [("BLOCK_SIZE", 4), ("log_target", 0), ("reduction", 1)]
    scalars := [("y_stride", 5), ("gt_stride", 5), ("loss_stride", 1), ("n_cols", 5), ("eps", 0.25)] }
  [⟨"y_ptr", .fp32, [2, 5], none⟩, ⟨"gt_ptr", .fp32, [2, 5], none⟩]
  [⟨"loss_ptr", .fp32, [2], none⟩]

#guard entry_matches% klOps klOpsEntry with s =>
  VeriTile.Bench.Repairs.KldivOps.forwardKernel "y_ptr" "gt_ptr" "loss_ptr"
    (scalarNat s "y_stride") (scalarNat s "gt_stride") (scalarNat s "loss_stride")
    (scalarNat s "n_cols") (constNat s "BLOCK_SIZE")
    (constBool s "log_target") (constNat s "reduction")

noncomputable def klTriton : ComputeKernel :=
  VeriTile.Bench.Repairs.KldivTriton.forwardTemplateKernel "y_ptr" "gt_ptr" "loss_ptr" 5 5 5 5 4
    Bool.false 0

reflect_kernel klTriton

private def klTritonEntry := fixedEntry klTriton.mirror [2]
  { constants := [("BLOCK_SIZE", 4), ("log_target", 0), ("reduction", 0)]
    scalars := [("y_stride", 5), ("gt_stride", 5), ("loss_stride", 5), ("n_cols", 5)] }
  [⟨"y_ptr", .fp32, [2, 5], none⟩, ⟨"gt_ptr", .fp32, [2, 5], none⟩]
  [⟨"loss_ptr", .fp32, [2, 5], none⟩]

#guard entry_matches% klTriton klTritonEntry with s =>
  VeriTile.Bench.Repairs.KldivTriton.forwardTemplateKernel "y_ptr" "gt_ptr" "loss_ptr"
    (scalarNat s "y_stride") (scalarNat s "gt_stride") (scalarNat s "loss_stride")
    (scalarNat s "n_cols") (constNat s "BLOCK_SIZE")
    (constBool s "log_target") (constNat s "reduction")

noncomputable def maxReduction : ComputeKernel :=
  VeriTile.Bench.Repairs.MaxReduction.stage1Kernel "inp" "mid" 5 4

reflect_kernel maxReduction

-- The primary spec covers the original scalar path's first-stage block maxima.
private def maxReductionEntry := fixedEntry maxReduction.mirror [2]
  { constants := [("BLOCK_SIZE", 4)], scalars := [("M", 5)] }
  [⟨"inp", .fp32, [5], none⟩] [⟨"mid", .fp32, [2], none⟩]

#guard entry_matches% maxReduction maxReductionEntry with s =>
  VeriTile.Bench.Repairs.MaxReduction.stage1Kernel "inp" "mid"
    (scalarNat s "M") (constNat s "BLOCK_SIZE")

noncomputable def maxReductionStage2 : ComputeKernel :=
  VeriTile.Bench.Repairs.MaxReduction.stage2Kernel "mid" "out" 3 4

reflect_kernel maxReductionStage2

-- Secondary entrypoint: scalar path's second-stage reduction across block maxima.
private def maxReductionStage2Entry := fixedEntry maxReductionStage2.mirror [1]
  { constants := [("BLOCK_MID", 4)], scalars := [("mid_size", 3)] }
  [⟨"mid", .fp32, [3], none⟩] [⟨"out", .fp32, [], none⟩]

#guard entry_matches% maxReductionStage2 maxReductionStage2Entry with s =>
  VeriTile.Bench.Repairs.MaxReduction.stage2Kernel "mid" "out"
    (scalarNat s "mid_size") (constNat s "BLOCK_MID")

noncomputable def flagGemsSoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2.forward_inner_kernel "output_ptr" "input_ptr"
    2 3 4 Bool.true

reflect_kernel flagGemsSoftmax

private def flagGemsSoftmaxEntry := fixedEntry flagGemsSoftmax.mirror [2]
  { constants := [("TILE_N", 4), ("ONE_TILE_PER_CTA", 1)]
    scalars := [("M", 2), ("N", 3)] }
  [⟨"input_ptr", .fp32, [2, 3], none⟩]
  [⟨"output_ptr", .fp32, [2, 3], none⟩]

#guard entry_matches% flagGemsSoftmax flagGemsSoftmaxEntry with s =>
  VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2.forward_inner_kernel "output_ptr" "input_ptr"
    (scalarInt s "M") (scalarInt s "N") (constNat s "TILE_N") (constBool s "ONE_TILE_PER_CTA")

noncomputable def onlineSoftmax : ComputeKernel :=
  VeriTile.Bench.Repairs.SoftmaxOptimize.sourceKernel "output_ptr" "input_ptr" 2 5 4

reflect_kernel onlineSoftmax

private def onlineSoftmaxEntry := fixedEntry onlineSoftmax.mirror [2]
  { constants := [("TILE_N", 4)]
    scalars := [("M", 2), ("N", 5)] }
  [⟨"input_ptr", .fp32, [2, 5], none⟩]
  [⟨"output_ptr", .fp32, [2, 5], none⟩]

#guard entry_matches% onlineSoftmax onlineSoftmaxEntry with s =>
  VeriTile.Bench.Repairs.SoftmaxOptimize.sourceKernel "output_ptr" "input_ptr"
    (scalarNat s "M") (scalarNat s "N") (constNat s "TILE_N")

def entries : List (String × String × FileEntry) :=
  [("matrix_reduction", "VeriTile.Bench.TritonBenchG.MatrixReduction.TypedSource.originalForKernel",
    matrixReductionEntry),
   ("softmax_triton1", "VeriTile.Bench.Repairs.SoftmaxTriton1.softmax_kernel",
    softmaxEntry softmaxTriton1.mirror),
   ("softmax_triton2", "VeriTile.Bench.Repairs.SoftmaxTriton2.softmax_kernel",
    softmaxEntry softmaxTriton2.mirror),
   ("triton_softmax", "VeriTile.Bench.Repairs.TritonSoftmax.softmax_kernel",
    softmaxEntry tritonSoftmax.mirror),
   ("softmax_triton3", "VeriTile.Bench.Repairs.SoftmaxTriton3.softmax_kernel", maskedSoftmaxEntry),
   ("log_softmax", "VeriTile.Bench.Repairs.LogSoftmax.Source.forwardKernel", logSoftmaxEntry),
   ("logsumexp_fwd", "VeriTile.Bench.Repairs.LogsumexpFwd.rowBlockKernel", logsumexpEntry),
   ("mean_reduction", "VeriTile.Bench.Repairs.MeanReduction.sourceKernel", meanReductionEntry),
   ("ksoftmax_triton", "VeriTile.Bench.Repairs.Ksoftmax.forwardKernel", ksoftmaxEntry),
   ("token_softmax_llama", "VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided.sourceKernel",
    tokenSoftmaxEntry),
   ("token_softmax_bloom", "VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided.sourceKernel",
    tokenSoftmaxEntry),
   ("l2_norm_triton1", "VeriTile.Bench.Repairs.L2NormTriton1.templateKernel", l2ForwardEntry),
   ("l2_norm_triton2", "VeriTile.Bench.Repairs.L2NormTriton1.templateKernel", l2ForwardEntry),
   ("l2_norm_bwd", "VeriTile.Bench.Repairs.L2NormBwd.sourceKernel", l2BackwardEntry),
   ("rms_norm_triton", "VeriTile.Bench.TritonBenchG.RmsNormTriton.rawKernel", rmsNormEntry),
   ("rmsnorm_fused", "VeriTile.Bench.Repairs.RmsnormFused.sourceKernel", rmsFusedEntry),
   ("rmsnorm_fused_llama", "VeriTile.Bench.Repairs.RmsnormFusedLlama.runtimeKernel", rmsFusedLlamaEntry),
   ("rmsnorm_implementation", "VeriTile.Bench.Repairs.RmsnormImplementation.originalForKernel", rmsImplementationEntry),
   ("fast_rms_layernorm", "VeriTile.Bench.Repairs.FastRmsLayernorm.Kernels.regularRuntimeKernel", fastRmsEntry),
   ("fast_layernorm", "VeriTile.Bench.Repairs.FastLayernorm.forwardBodyPastedKernel", fastLayerNormEntry),
   ("layer_norm_triton", "VeriTile.Bench.Repairs.LayerNormTriton.forwardKernel", tritonLayerNormEntry),
   ("layer_norm_liger", "VeriTile.Bench.Repairs.LayerNormLiger.Forward.sourceKernel", ligerLayerNormEntry),
   ("layer_norm_ops", "VeriTile.Bench.Repairs.LayerNormOps.forwardSourcePastedKernel", layerNormOpsEntry),
   ("layer_norm_fwd", "VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.originalKernel", layerNormFwdEntry),
   ("layernorm_fwd_triton", "VeriTile.Bench.Repairs.LayernormFwdTriton.runtimeKernel", headLayerNormEntry),
   ("fused_layernorm_triton", "VeriTile.Bench.Repairs.FusedLayernormTriton.Pasted.originalKernel", welfordLayerNormEntry),
   ("layer_norm_welfold", "VeriTile.Bench.Repairs.LayerNormWelfold.SourceCode.sourceKernel", orderedLayerNormEntry),
   ("cross_entropy1", "VeriTile.Bench.Repairs.CrossEntropy1.forwardKernel", crossEntropy1Entry),
   ("cross_entropy2", "VeriTile.Bench.Repairs.CrossEntropy2.forwardKernel", crossEntropy2Entry),
   ("cross_entropy_ops", "VeriTile.Bench.Repairs.CrossEntropyOps.forwardKernel", crossEntropyOpsEntry),
   ("fast_ce_loss", "VeriTile.Bench.Repairs.FastCeLoss.TypedSource.forwardKernel", fastCrossEntropyEntry),
   ("kldiv_compute", "VeriTile.Bench.Repairs.KldivCompute.KernelDSL.originalForKernel", klComputeEntry),
   ("kldiv_ops", "VeriTile.Bench.Repairs.KldivOps.forwardKernel", klOpsEntry),
   ("kldiv_triton", "VeriTile.Bench.Repairs.KldivTriton.forwardTemplateKernel", klTritonEntry),
   ("max_reduction", "VeriTile.Bench.Repairs.MaxReduction.stage1Kernel", maxReductionEntry),
   ("max_reduction_stage2", "VeriTile.Bench.Repairs.MaxReduction.stage2Kernel", maxReductionStage2Entry),
   ("softmax_flaggems", "VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2.forward_inner_kernel", flagGemsSoftmaxEntry),
   ("softmax_optimize", "VeriTile.Bench.Repairs.SoftmaxOptimize.sourceKernel", onlineSoftmaxEntry)]

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (matrixReduction.mirror 6 2 4)

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (softmaxTriton1.mirror 3 4)

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (softmaxTriton2.mirror 3 4)

#guard !VeriTile.Interp.Binary64.sourceRoundedAdmits (tritonSoftmax.mirror 3 4)

end VeriTile.Interp.Run.FamilyA2
