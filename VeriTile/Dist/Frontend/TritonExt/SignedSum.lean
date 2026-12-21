-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/all_to_all_single_2d.py:35-39,98-112
-- Licence: MIT
-- Changes: transcribed to Lean; lower the signed split operations and receive-copy arithmetic with typed core operations
import VeriTile.Dist.Frontend.TritonExt.SourceHelpers
import VeriTile.Triton.DSL.StatementJitFunctions
import VeriTile.Dist.Frontend.TritonExt.Constexpr

/-! Signed int32 sums for rank-one split tensors and rank-two count tables.
The matrix path tracks the extents of broadcasted row and column indices,
requires an int32 pointer in the call signature and swaps extents on transpose.
It supports row scans, sums along either axis and padding by a checked tile size.

A masked signed matrix load without `other` needs an all-active mask.
For the D6 swizzle, compare each range extent with its strict upper
bound and match both axes of the mask to the address shape. Padded or
unknown lanes require an explicit zero fallback.

Triton v3.5.1, `python/triton/language/standard.py` lines 260–261, 268–291 and
332–341 retain the signed input width and use the same addition for sum and scan.
Each addition below keeps the low 32 bits, interpreted as a signed result. -/
namespace VeriTile.Dist.Frontend.TritonExt.SignedSum
open Lean Elab Term Meta
open VeriTile.Triton VeriTile.Triton.DSL
open scoped VeriTile.Dist.Frontend.TritonExt.Constexpr

abbrev Operand := TSyntax `tritonExpr
abbrev Statement := TSyntax `tritonStmt

private inductive Kind where
  | pointer
  | otherPointer
  | scalar
  | constant (value : Option Nat)
  | padded (extent : Nat)
  | fullAxis (length : Nat)
  | fullMask (rows cols : Nat)
  | signedScalar
  | programIndex
  | lanes (extent : Operand) (length : Option Nat)
  | mask (extent : Operand)
  | signed (extent : Operand)
  | offsets2 (rows cols : Operand) (shape : Option (Nat × Nat))
  | signed2 (rows cols : Operand)
  | totals (extent : Operand)

private abbrev Facts := List (Name × Kind)

private partial def names (s : Syntax) : List Name :=
  if s.isIdent then [s.getId.eraseMacroScopes] else s.getArgs.toList.flatMap names

private partial def entries (e : Expr) : TermElabM (List Expr) := do
  let e ← whnf e
  if e.isAppOfArity ``List.nil 1 then return []
  if e.isAppOfArity ``List.cons 3 then return e.getAppArgs[1]! :: (← entries e.getAppArgs[2]!)
  throwError "signed reduction requires a static call signature"

private def initial (signature : Syntax) : TermElabM (Facts × List Name) := do
  let profile ← elabTermEnsuringType signature (mkConst ``CallSignature)
  let mut facts := []
  let mut reserved := []
  for field in [``CallSignature.pointers, ``CallSignature.floatingPointers, ``CallSignature.scalars] do
    for pair in ← entries (← mkAppM field #[profile]) do
      let .lit (.strVal name) ← whnf (← mkAppM ``Prod.fst #[pair]) | throwError "expected ABI name"
      reserved := name.toName :: reserved
      if field == ``CallSignature.scalars then
        let dtype ← whnf (← mkAppM ``Prod.snd #[pair])
        facts := (name.toName, if dtype.isAppOf ``ScalarType.i32 then .signedScalar else .scalar) :: facts
      if field != ``CallSignature.scalars then
        let signed ← if field == ``CallSignature.pointers then
          pure ((← whnf (← mkAppM ``Prod.snd #[pair])).isAppOf ``SourceDType.i32)
          else pure Bool.false
        facts := (name.toName, if signed then .pointer else .otherPointer) :: facts
  for e in ← entries (← mkAppM ``CallSignature.constexpr #[profile]) do
    let .lit (.strVal name) ← whnf e | throwError "expected constexpr name"
    reserved := name.toName :: reserved
    let localDecl := (← getLCtx).findFromUserName? name.toName
    let k ← match localDecl with
      | some d => do
        if ← isDefEq d.type (mkConst ``Nat) then
          let value := (d.value? (allowNondep := Bool.true)).getD d.toExpr
          pure (Kind.constant (← getNatValue? (← whnf value)))
        else pure Kind.scalar
      | none => pure Kind.scalar
    facts := (name.toName, k) :: facts
  return (facts, reserved)

private def scalar? : Option Kind → Bool
  | some .scalar | some .signedScalar | some .programIndex | some (.constant _) => Bool.true
  | _ => Bool.false

-- Capture the concrete size when the range is formed. A later assignment
-- to a bound must not retroactively change an existing mask.
private partial def extent? (facts : Facts) (e : Operand) : Option Nat := do
  if e.raw.getKind == choiceKind then return ← e.raw.getArgs.findSome? (fun v => extent? facts ⟨v⟩)
  match e with
  | `(tritonExpr| ($v:tritonExpr)) => extent? facts v
  | `(tritonExpr| $v:num) => some v.getNat
  | `(tritonExpr| $v:ident) =>
    match ← facts.lookup v.getId.eraseMacroScopes with
    | .constant value => value
    | .padded n => some n
    | _ => none
  | _ => none

private partial def kind (facts : Facts) (e : Operand) : Option Kind := do
  if e.raw.getKind == choiceKind then return ← e.raw.getArgs.findSome? (fun v => kind facts ⟨v⟩)
  match e with
  | `(tritonExpr| ($v:tritonExpr)) => kind facts v
  | `(tritonExpr| $v:ident) =>
    let name := v.getId.eraseMacroScopes
    if let .str base "T" := name then
      let .signed2 rows cols ← facts.lookup base | none
      some (.signed2 cols rows)
    else facts.lookup name
  | `(tritonExpr| tl.trans($v:tritonExpr)) =>
    let .signed2 rows cols ← kind facts v | none
    some (.signed2 cols rows)
  | `(tritonExpr| $r:ident[:, None] * $stride:tritonExpr + $c:ident[None, :]) =>
    let .lanes rows m ← facts.lookup r.getId.eraseMacroScopes | none
    let .lanes cols n ← facts.lookup c.getId.eraseMacroScopes | none
    guard (scalar? (kind facts stride))
    some (.offsets2 rows cols (Prod.mk <$> m <*> n))
  | `(tritonExpr| tl.load($p:ident + $offset:ident, mask=$_:tritonExpr, other=0))
  | `(tritonExpr| tl.load($p:ident + $offset:ident, mask=$_:tritonExpr)) =>
    let .pointer ← facts.lookup p.getId.eraseMacroScopes | none
    let .offsets2 rows cols _ ← facts.lookup offset.getId.eraseMacroScopes | none
    some (.signed2 rows cols)
  | `(tritonExpr| $_:num) | `(tritonExpr| tl.num_programs($_:tritonExpr)) => some .scalar
  | `(tritonExpr| tl.program_id($_:tritonExpr)) => some .programIndex
  | `(tritonExpr| tl.full([$n:tritonExpr], $_:tritonExpr, dtype=tl.int32))
  | `(tritonExpr| tl.zeros([$n:tritonExpr], dtype=tl.int32)) => some (.signed n)
  | `(tritonExpr| tl.full([], $_:tritonExpr, dtype=tl.int32)) => some .signedScalar
  | `(tritonExpr| tl.arange(0, $n:tritonExpr)) => some (.lanes n (extent? facts n))
  | `(tritonExpr| $a:tritonExpr < $b:tritonExpr) =>
    let .lanes _ (some n) ← kind facts a | none
    let b ← extent? facts b
    guard (0 < n && n ≤ b && b < 2^31)
    some (.fullAxis n)
  | `(tritonExpr| $r:ident[:, None] & $c:ident[None, :]) =>
    let .fullAxis m ← facts.lookup r.getId.eraseMacroScopes | none
    let .fullAxis n ← facts.lookup c.getId.eraseMacroScopes | none
    some (.fullMask m n)
  | `(tritonExpr| $a:tritonExpr == $b:tritonExpr) =>
    let .lanes n _ ← kind facts a | none
    guard (scalar? (kind facts b))
    some (.mask n)
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr) =>
    guard (scalar? (kind facts a) && scalar? (kind facts b))
    some .scalar
  | `(tritonExpr| tl.load($p:ident + $offset:tritonExpr)) =>
    let .pointer ← facts.lookup p.getId.eraseMacroScopes | none
    match ← kind facts offset with
    | .lanes n _ => some (.signed n)
    | .scalar | .constant _ | .signedScalar | .programIndex => some .signedScalar
    | _ => none
  | `(tritonExpr| tl.load($p:ident)) =>
    let .pointer ← facts.lookup p.getId.eraseMacroScopes | none
    some .signedScalar
  | `(tritonExpr| tl.where($mask:tritonExpr, $v:tritonExpr, 0)) =>
    let .signed n ← kind facts v | none
    match ← kind facts mask with
    | .scalar | .constant _ | .signedScalar | .programIndex => some (.signed n)
    | .mask m | .lanes m _ =>
      guard (PythonFullConstructors.render m.raw == PythonFullConstructors.render n.raw)
      some (.signed n)
    | _ => none
  | _ => none

private abbrev Rewrite := StateT (List Name) TermElabM

private def fresh (base : String) : Rewrite Ident := do
  let used ← get
  let mut n := 0
  while used.contains (Name.mkSimple (base ++ toString n)) do n := n + 1
  let name := Name.mkSimple (base ++ toString n)
  set (name :: used)
  return mkIdent name

/-- Take each lane once, using the smallest signed int32 as the neutral element
for lane selection. The exclusive scalar loop bound makes the scan inclusive
at each output coordinate through the `>=` mask. -/
private def fold (dst : Ident) (source extent : Operand) (scan : Bool) : Rewrite (Array Statement) := do
  let input ← fresh "vt_sum_input"
  let lane ← fresh "vt_sum_lane"
  let scalar ← fresh "vt_sum_value"
  let offs ← fresh "vt_sum_offsets"
  -- The fill has the mathematical Int carrier. Keep the explicit int32 wrap on
  -- every addition, then forget its storage tag at the loop join (no extra Op).
  let init ← if scan then `(tritonStmt| $dst:ident = tl.full([$extent:tritonExpr], 0, dtype=tl.int32))
    else `(tritonStmt| $dst:ident = tl.full([], 0, dtype=tl.int32))
  let term ← if scan then `(tritonExpr| tl.where($offs:ident >= $lane:ident, $scalar:ident, 0))
    else `(tritonExpr| $scalar:ident)
  return #[← `(tritonStmt| $input:ident = $source:tritonExpr),
    ← `(tritonStmt| $offs:ident = tl.arange(0, $extent:tritonExpr)), init,
    ← `(tritonStmt| for $lane:ident in range(0, $extent:tritonExpr) {
      $scalar:ident = tl.max(tl.where($offs:ident == $lane:ident, $input:ident, -2147483648), axis=0)
      $dst:ident = tl.cast(tl.cast($dst:ident + $term:tritonExpr, tl.int32), tl.int64) })]

private inductive MatrixOp where
  | scanRows | sumRows | sumColumns
  deriving BEq

private def matrixOp? (e : Operand) : Option (Operand × MatrixOp) :=
  match e with
  | `(tritonExpr| tl.cumsum($v:tritonExpr, axis=1)) => some (v, .scanRows)
  | `(tritonExpr| tl.sum($v:tritonExpr, axis=1)) => some (v, .sumRows)
  | `(tritonExpr| tl.sum($v:tritonExpr, axis=0)) => some (v, .sumColumns)
  | _ => none

/-- Select one signed column per row (or row per column), then add with
int32 wraparound. For an inclusive scan, broadcast the selected column
back to all lanes at or to its right. -/
private def matrixFold (dst : Ident) (source rows cols : Operand) (op : MatrixOp) :
    Rewrite (Array Statement × Kind) := do
  let input ← fresh "vt_sum_input"
  let lane ← fresh "vt_sum_lane"
  let selected ← fresh "vt_sum_selected"
  let offs ← fresh "vt_sum_offsets"
  let across := op != .sumColumns
  let scan := op == .scanRows
  let n := if across then cols else rows
  let kept := if across then rows else cols
  let init ← if scan then `(tritonStmt| $dst:ident = tl.full([$rows:tritonExpr, $cols:tritonExpr], 0, dtype=tl.int32))
    else `(tritonStmt| $dst:ident = tl.full([$kept:tritonExpr], 0, dtype=tl.int32))
  let take ← if across then
      `(tritonStmt| $selected:ident = tl.max(tl.where($offs:ident[None, :] == $lane:ident, $input:ident, -2147483648), axis=1))
    else
      `(tritonStmt| $selected:ident = tl.max(tl.where($offs:ident[:, None] == $lane:ident, $input:ident, -2147483648), axis=0))
  let addend ← if scan then
      `(tritonExpr| tl.where($offs:ident[None, :] >= $lane:ident, $selected:ident[:, None], 0))
    else `(tritonExpr| $selected:ident)
  let loop ← `(tritonStmt| for $lane:ident in range(0, $n:tritonExpr) {
    $take:tritonStmt
    $dst:ident = tl.cast(tl.cast($dst:ident + $addend:tritonExpr, tl.int32), tl.int64) })
  return (#[← `(tritonStmt| $input:ident = $source:tritonExpr),
    ← `(tritonStmt| $offs:ident = tl.arange(0, $n:tritonExpr)), init, loop],
    if scan then .signed2 rows cols else .totals kept)

/-- The operand must be a positive signed int32 tile size. Check the concrete host specialization. -/
def checkDivisor (w : TSyntax `tritonExpr) (constants : List Name) : TermElabM Unit := do
  let width ← match w with
    | `(tritonExpr| $n:num) => pure (mkNatLit n.getNat)
    | `(tritonExpr| $id:ident) => do
        unless constants.contains id.getId.eraseMacroScopes do
          throwErrorAt w "signed int32 cdiv requires a literal or immutable constexpr divisor"
        elabTermEnsuringType id (mkConst ``Nat)
    | _ => throwErrorAt w "signed int32 cdiv requires a literal or immutable constexpr divisor"
  let value ← if width.isFVar then
    pure (((← width.fvarId!.getDecl).value? (allowNondep := Bool.true)).getD width)
    else pure width
  if let some n ← getNatValue? (← whnf value) then
    if 0 < n && n < 2^31 then return
  throwErrorAt w "signed int32 cdiv requires a concrete divisor in 1..2147483647"

/-- Wrap the numerator before division, including when a subsequent
multiplication rounds the count up to a multiple of the same tile size. -/
private def paddedCount? (facts : Facts) (dst : Ident) (rhs : Operand) :
    TermElabM (Option (Statement × Kind)) := do
  let division := match rhs with
    | `(tritonExpr| tl.cdiv($x:ident, $w:tritonExpr) * $z:tritonExpr) => some (x, w, some z)
    | `(tritonExpr| tl.cdiv($x:ident, $w:tritonExpr)) => some (x, w, none)
    | _ => none
  if let some (x, w, scale) := division then
    if let some (.totals n) := facts.lookup x.getId.eraseMacroScopes then
      let constants := facts.filterMap fun (name, k) => match k with
        | .constant _ => some name
        | _ => none
      checkDivisor w constants
      let count ← `(tritonExpr| tl.cast($x:ident + $w:tritonExpr - 1, tl.int32) // tl.cast($w:tritonExpr, tl.int32))
      let value ← match scale with
        | none => pure count
        | some z => do
          unless PythonFullConstructors.render w.raw == PythonFullConstructors.render z.raw do
            throwErrorAt z "signed padded count requires the same divisor and multiplier"
          `(tritonExpr| ($count:tritonExpr) * $z:tritonExpr)
      let stmt ← `(tritonStmt| $dst:ident = tl.cast($value:tritonExpr, tl.int32))
      return some (stmt, .signed n)
  return none

private def reduction? (e : Operand) : Option (Bool × Operand) :=
  match e with
  | `(tritonExpr| tl.cumsum($v:tritonExpr, axis=0)) | `(tritonExpr| tl.cumsum($v:tritonExpr)) => some (Bool.true, v)
  | `(tritonExpr| tl.sum($v:tritonExpr, axis=0)) | `(tritonExpr| tl.sum($v:tritonExpr)) => some (Bool.false, v)
  | _ => none

abbrev Helper := Syntax → TermElabM (Option (Operand × Operand))

/-- K11 intra-node CAS barrier call: synchronizes memory and writes no Triton register (#1095). -/
private def isK11BarrierCall (s : Syntax) : Bool :=
  match s.getArgs.toList with
  | first :: second :: _ =>
    first.getAtomVal == "barrier_all_intra_node_atomic_cas_block" && second.getAtomVal == "("
  | _ => Bool.false

/-- Names a statement may overwrite. All tuple and annotated targets precede
the assignment token. Unknown forms conservatively invalidate every name they mention. -/
private partial def writes (s : Syntax) : List Name := Id.run do
  let args := s.getArgs.toList
  if s.getKind == choiceKind || s.getKind == nullKind then
    return args.flatMap writes
  if isK11BarrierCall s then return []
  if let [inner] := args then
    if isK11BarrierCall inner then return []
  if let first :: rest := args then
    if first.getAtomVal == "tl.store(" then return [] -- writes memory, not a register
    if first.isIdent then
      let assignment := fun (s : Syntax) => ["=", ":=", "+=", "-=", "*=", "/="].contains s.getAtomVal
      if let some i := args.findIdx? assignment then return (args.take i).flatMap names
    if ["if", "while", "for"].contains first.getAtomVal then
      if let some i := rest.findIdx? (·.getAtomVal == "{") then
        let binder := if first.getAtomVal == "for" then (rest.take 1).flatMap names else []
        return binder ++ (rest.drop (i + 1)).flatMap writes
  return names s

/-- A zero followed by a conditional helper write has an int32 join type.
Preserve the zero path when later operations read the joined register as signed. -/
private def joinZero (facts : Facts) (call : Helper) (stmt next : Syntax) : TermElabM Syntax := do
  let `(tritonStmt| $dst:ident = 0) := stmt | return stmt
  let `(tritonStmt| if $_:tritonExpr { $later:ident = $value:tritonExpr }) := next | return stmt
  unless dst.getId.eraseMacroScopes == later.getId.eraseMacroScopes do return stmt
  let alts := if value.raw.getKind == choiceKind then value.raw.getArgs else #[value.raw]
  for alt in alts do
    if let some (tensor, _) ← call alt then
      if let some (.signed _) := kind facts tensor then
        return (← `(tritonStmt| $dst:ident = tl.full([], 0, dtype=tl.int32))).raw
  return stmt

private def isSignedScalar (facts : Facts) (e : Operand) : Bool :=
  if let some .signedScalar := kind facts e then Bool.true else Bool.false

private def signedName (facts : Facts) (id : Ident) : Bool :=
  if let some .signedScalar := facts.lookup id.getId.eraseMacroScopes then Bool.true else Bool.false

private def isConst (facts : Facts) (e : Operand) : Bool :=
  if let some (.constant _) := kind facts e then Bool.true else Bool.false

/-- The core uses mathematical integers for ordinary arithmetic. Retain the
source width at each operation, before its result can enter a comparison,
division, pointer displacement or another register. -/
private inductive RangeType where
  | word | constant | address | flag | other
  deriving BEq, Inhabited

private abbrev RangeLocals := List (Name × RangeType)

private def rangeType : Kind → RangeType
  | .pointer | .otherPointer => .address
  | .constant _ => .constant
  | .mask _ => .flag
  | .signedScalar | .programIndex | .lanes _ _ | .signed _ => .word
  | _ => .other

private def rangeBinary? (e : Operand) : Option (Operand × Operand) :=
  match e with
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) | `(tritonExpr| $a:tritonExpr // $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => some (a, b)
  | _ => none

private partial def rangeExpr (locals : RangeLocals) (derived : List Name) (s : Syntax) :
    MacroM (Syntax × RangeType) := do
  let e : Operand := ⟨s⟩
  if s.getKind == choiceKind then
    for alt in s.getArgs do
      let (out, ty) ← rangeExpr locals derived alt
      if out != alt || ty != .other then return (out, ty)
  match e with
  | `(tritonExpr| $v:ident) =>
    return (s, (locals.lookup v.getId.eraseMacroScopes).getD .other)
  | `(tritonExpr| $v:num) =>
    return (s, if v.getNat < 2^31 then .constant else .other)
  | `(tritonExpr| ($v:tritonExpr)) =>
    let (value, ty) ← rangeExpr locals derived v
    let arg : Operand := ⟨value⟩
    return ((← `(tritonExpr| ($arg:tritonExpr))).raw, ty)
  | `(tritonExpr| $v:ident[:, None]) | `(tritonExpr| $v:ident[None, :]) =>
    return (s, (locals.lookup v.getId.eraseMacroScopes).getD .other)
  | _ => pure ()
  let dependent := (names s).any derived.contains
  if let some (a, b) := rangeBinary? e then
    let (lhs, l) ← rangeExpr locals derived a
    let (rhs, r) ← rangeExpr locals derived b
    let expr : Operand := ⟨s.setArgs #[lhs, s[1]!, rhs]⟩
    if l == .address then
      match e with
      | `(tritonExpr| $_ + $_) | `(tritonExpr| $_ - $_) => return (expr.raw, .address)
      | _ => pure ()
    let op := s[1]!.getAtomVal.trimAscii.toString
    if l == .constant && r == .constant then
      -- Nat constexprs can subtract to a negative Python integer.
      return (expr.raw, if op == "-" then .other else .constant)
    if (l == .word || l == .constant) && (r == .word || r == .constant) then
      -- Program IDs and aranges use a natural carrier in the core. Establish
      -- a signed operand before an operation that distinguishes Nat from Int.
      let expr ← if op == "-" || op == "//" || op == "%" then do
        let arg : Operand := ⟨if l == .word then lhs else rhs⟩
        let signed ← `(tritonExpr| tl.cast($arg, tl.int32))
        pure (⟨expr.raw.setArg (if l == .word then 0 else 2) signed.raw⟩ : Operand)
        else pure expr
      return ((← `(tritonExpr| tl.cast($expr, tl.int32))).raw, .word)
    if dependent then Macro.throwErrorAt s "signed cdiv range: unestablished integer promotion in index arithmetic"
    return (expr.raw, .other)
  match e with
  | `(tritonExpr| tl.cast($v:tritonExpr, $dtype:tritonDType)) =>
    let (v, _) ← rangeExpr locals derived v
    let ty := match dtype with | `(tritonDType| tl.int32) => RangeType.word | _ => .other
    let arg : Operand := ⟨v⟩
    return ((← `(tritonExpr| tl.cast($arg:tritonExpr, $dtype:tritonDType))).raw, ty)
  | _ => pure ()
  if let `(tritonExpr| $a:tritonExpr & $b:tritonExpr) := e then
    let (lhs, l) ← rangeExpr locals derived a
    let (rhs, r) ← rangeExpr locals derived b
    if dependent && l != .flag && r != .flag then
      Macro.throwErrorAt s "signed cdiv range: unsupported integer bitwise use of the int32 index"
    return (s.setArgs #[lhs, s[1]!, rhs], if l == .flag || r == .flag then .flag else .other)
  let out := s.setArgs (← s.getArgs.mapM fun c => return (← rangeExpr locals derived c).1)
  match e with
  | `(tritonExpr| $_ < $_) | `(tritonExpr| $_ <= $_) | `(tritonExpr| $_ == $_)
  | `(tritonExpr| $_ != $_) | `(tritonExpr| $_ > $_) | `(tritonExpr| $_ >= $_) =>
    return (out, .flag)
  | _ => pure ()
  if dependent then
    match e with
    | `(tritonExpr| tl.load($_:tritonExpr $[, $_:tritonMemKwarg]*)) => pure ()
    | _ =>
      -- Keyword/optional argument nodes carry already checked child expressions.
      let keyword := match s with | `(tritonMemKwarg| $_:ident = $_:tritonExpr) => Bool.true | _ => Bool.false
      unless s.getKind == nullKind || keyword || (s.getNumArgs == 2 && s[0]!.getAtomVal == ",") do
        Macro.throwErrorAt s ("signed cdiv range: unsupported use of the int32 index in " ++ PythonFullConstructors.render s)
  return (out, .other)

private def rangeBody (facts : Facts) (idx : Ident) (body : Array Statement) :
    MacroM (Array Statement) := do
  let written := body.toList.flatMap fun stmt => writes stmt.raw
  let mut locals := facts.filterMap fun (n,k) =>
    if written.contains n then none else some (n, rangeType k)
  let binder := idx.getId.eraseMacroScopes
  locals := (binder, .word) :: locals
  let mut derived := [binder]
  let mut out := #[]
  for stmt in body do
    if let `(tritonStmt| $dst:ident = $rhs:tritonExpr) := stmt then
      let (value, ty) ← rangeExpr locals derived rhs
      let name := dst.getId.eraseMacroScopes
      let fromIndex := (names rhs.raw).any derived.contains
      locals := (name, ty) :: locals
      derived := derived.erase name
      if fromIndex && ty == .word then derived := name :: derived
      let arg : Operand := ⟨value⟩
      out := out.push (← `(tritonStmt| $dst:ident = $arg:tritonExpr))
    else if stmt.raw[0]?.any (fun a => a.getAtomVal == "tl.store(") then
      out := out.push ⟨stmt.raw.setArgs (← stmt.raw.getArgs.mapM fun c => return (← rangeExpr locals derived c).1)⟩
    else
      if (names stmt.raw).any derived.contains then
        Macro.throwErrorAt stmt "signed cdiv range: unsupported statement using the int32 index"
      let overwritten := writes stmt.raw
      locals := locals.filter fun (n, _) => !overwritten.contains n
      out := out.push stmt
  return out

/-- Triton v3.5.1 standard.py:32–41 and semantic.py:311–322. For a positive
int32 tile extent, reduce the numerator modulo 2^32 before signed division.
Widen that word for the core range. Each trip binds the source index as int32. -/
private def signedRange? (facts : Facts) (s : Syntax) : Rewrite (Option Syntax) := do
  let `(tritonStmt| for $idx:ident in range(0, tl.cdiv($n:tritonExpr, $w:tritonExpr)) { $body:tritonStmt* }) := s
    | return none
  unless isSignedScalar facts n do return none
  let supported := match w with
    | `(tritonExpr| $v:num) => 0 < v.getNat && v.getNat < 2^31
    | _ => isConst facts w
  unless supported do return none
  let rawIndex ← fresh "vt_range_index"
  let adjusted ← (liftMacroM (rangeBody facts idx body) : TermElabM _)
  let next ← `(tritonStmt| for $rawIndex:ident in range(0,
    (tl.cast(tl.cast($n:tritonExpr + $w:tritonExpr - 1, tl.int32), tl.int64) // $w:tritonExpr)) {
    $idx:ident = tl.cast($rawIndex:ident, tl.int32)
    $adjusted* })
  return some next.raw

-- Check nested loads too, before a transpose or reduction can erase the source.
private partial def checkMatrixLoads (facts : Facts) (s : Syntax) : TermElabM Unit := do
  if let `(tritonExpr| tl.load($p:ident + $offset:ident, mask=$mask:tritonExpr)) := s then
    if let some .pointer := facts.lookup p.getId.eraseMacroScopes then
      if let some (.offsets2 _ _ shape) := facts.lookup offset.getId.eraseMacroScopes then
        if let some (.fullMask m n) := kind facts mask then
          if shape == some (m, n) then return
        throwErrorAt mask "signed matrix load requires other=0 or a provably all-active mask"
  for child in s.getArgs do checkMatrixLoads facts child

private partial def lower (facts : Facts) (call : Helper) (s : Syntax) :
    Rewrite (Array Syntax × Facts × Bool) := do
  if let `(tritonStmt| $dst:ident : tl.constexpr = next_power_of_2($arg:tritonExpr)) := s then
    if let some n := extent? facts arg then
      let name := dst.getId.eraseMacroScopes
      let remaining := facts.filter (·.1 != name)
      if n == 0 || n > 2^64 then return (#[s], remaining, Bool.false)
      return (#[s], (name, Kind.padded n.nextPowerOfTwo) :: remaining, Bool.false)
  if let some next ← signedRange? facts s then
    let (out, after, _) ← lower facts call next
    return (out, after, Bool.true)
  if let `(tritonStmt| $dst:ident = $rhs:tritonExpr) := s then
    checkMatrixLoads facts rhs.raw
    let remaining := facts.filter (·.1 != dst.getId.eraseMacroScopes)
    let alts := if rhs.raw.getKind == choiceKind then rhs.raw.getArgs else #[rhs.raw]
    for alt in alts do
      if let some (source, op) := matrixOp? ⟨alt⟩ then
        if let some (.signed2 rows cols) := kind facts source then
          let (out, k) ← matrixFold dst source rows cols op
          return (out.map (·.raw), (dst.getId.eraseMacroScopes, k) :: remaining, Bool.true)
      if let some (stmt, k) ← paddedCount? facts dst ⟨alt⟩ then
        return (#[stmt.raw], (dst.getId.eraseMacroScopes, k) :: remaining, Bool.true)
      if let some (scan, source) := reduction? ⟨alt⟩ then
        if let some (.signed n) := kind facts source then
          let out ← fold dst source n scan
          let after := (dst.getId.eraseMacroScopes, if scan then .signed n else .signedScalar) :: remaining
          return (out.map (·.raw), after, Bool.true)
      if let some (tensor, idx) ← call alt then
        let some (.signed n) := kind facts tensor | throwErrorAt rhs "get_element_at requires a rank-one int32 tensor"
        unless scalar? (kind facts idx) do throwErrorAt idx "get_element_at index must be scalar"
        let mask ← `(tritonExpr| tl.where(tl.arange(0, $n:tritonExpr) == $idx:tritonExpr, $tensor:tritonExpr, 0))
        return ((← fold dst mask n Bool.false).map (·.raw), (dst.getId.eraseMacroScopes, .signedScalar) :: remaining, Bool.true)
    let after := (kind facts rhs).map (fun k => (dst.getId.eraseMacroScopes, k) :: remaining)
    return (#[s], after.getD remaining, Bool.false)
  if s.getNumArgs == 0 then return (#[s], facts, Bool.false)
  if s.getKind == choiceKind then
    for alt in s.getArgs do
      let (out, after, changed) ← lower facts call alt
      if changed then return (out, after, changed)
    return (#[s], facts.filter (fun f => !(writes s).contains f.1), Bool.false)
  let mut localFacts := facts
  let sequence := s.getKind == nullKind
  let repeats := s[0]!.getAtomVal == "for" || s[0]!.getAtomVal == "while"
  if repeats then
    localFacts := facts.filter (fun f => !(writes s).contains f.1)
    if s[0]!.getAtomVal == "for" && s.getNumArgs > 1 && s[1]!.isIdent then
      localFacts := (s[1]!.getId.eraseMacroScopes, .scalar) :: localFacts
  let mut out := #[]
  let mut changed := Bool.false
  let children := s.getArgs
  for i in [:children.size] do
    let original := children[i]!
    let child ← if sequence && i + 1 < children.size then joinZero localFacts call original children[i+1]!
      else pure original
    let (expanded, after, used) ← lower localFacts call child
    out := out ++ expanded
    if sequence then localFacts := after
    changed := changed || used || child != original
  -- Changes inside a conditional or loop cannot establish facts in its parent.
  let after := if sequence then localFacts else facts.filter (fun f => !(writes s).contains f.1)
  -- Both the initialized zero and the guarded helper assign signed int32.
  if let `(tritonStmt| if $_:tritonExpr { $id:ident = $rhs:tritonExpr }) := s then
    if signedName facts id then
      let alts := if rhs.raw.getKind == choiceKind then rhs.raw.getArgs else #[rhs.raw]
      for alt in alts do
        if let some (src, _) ← call alt then
          if let some (.signed _) := kind facts src then
            return (#[s.setArgs out], (id.getId.eraseMacroScopes, .signedScalar) :: after, changed)
  return (#[s.setArgs out], after, changed)

def prepare (signature body : Syntax) (call : Helper := fun _ => pure none) : TermElabM (Syntax × Bool) := do
  let some (facts, reserved) ← observing? (withoutErrToSorry (initial signature))
    | return (body, Bool.false)
  let ((out, _, changed), _) ← (lower facts call body).run (reserved ++ names body)
  return (out[0]!, changed)

def elaborate : TermElab := fun stx expected => do
  let raw := stx.getArgs.back!
  unless raw.getAtomVal.contains "tl.cumsum" || raw.getAtomVal.contains "tl.sum" || raw.getAtomVal.contains "tl.cdiv" do throwUnsupportedSyntax
  let .ok source := RawSourceText.normalize raw.getAtomVal | throwErrorAt raw "invalid signed reduction source"
  let .ok body := Parser.runParserCategory (← getEnv) `term ("triton {\n" ++ source ++ "\n}")
    | throwUnsupportedSyntax
  let (next, changed) ← prepare stx[1] body
  unless changed do throwUnsupportedSyntax
  let `(triton { $stmts:tritonStmt* }) := next | throwError "expected a complete source body"
  let text := String.intercalate "\n" (stmts.toList.map (PythonFullConstructors.render ·.raw))
  let repl := Syntax.atom raw.getHeadInfo ("{\n" ++ text ++ "\n}")
  elabTerm (stx.setArgs (stx.getArgs.set! (stx.getArgs.size - 1) repl)) expected

end VeriTile.Dist.Frontend.TritonExt.SignedSum

namespace VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open Lean Elab Term
open private call? bindActuals from VeriTile.Dist.Frontend.TritonExt.SourceHelpers in
@[term_elab sourceHelpers] def elaborateSignedHelpers : TermElab :=
  elaborateWith fun signature parsed => do
    let (next, _) ← SignedSum.prepare signature parsed fun arg => do
      let some (name, args) := call? arg | return none
      unless name == `get_element_at do return none
      let bindings ← bindActuals ["tensor", "idx"] args
      return (Prod.mk <$> bindings.lookup "tensor" <*> bindings.lookup "idx")
    pure next

@[term_elab VeriTile.Triton.DSL.CallSignature.withCall] def elaborateSigned : TermElab := SignedSum.elaborate

end VeriTile.Dist.Frontend.TritonExt.SourceHelpers
