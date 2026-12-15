import VeriTile.Dist.Frontend.TritonDist.Syntax

/-! The pinned Triton language semantics at 0add6826 materializes a Python negative integer in int32 or int64 and
returns int32 from program_id/num_programs (semantic.py:38–47,117–131,184–205).
The distributed body builder normally uses natural numbers for launch indices.
A subtraction needs the signed source value before the operation.
Model assumption: `tl.cast(pid, tl.int32)` reduces a raw `Nat` launch program id modulo `2^32`,
so both constant-offset and guarded symbolic-offset program-index lowerings are exact only for
program ids below `2^31` (matching every real Triton launch). -/
namespace VeriTile.Dist.Frontend.TritonDist.SignedIntegers
open Lean Elab Term Meta
open VeriTile.Triton.DSL

private abbrev Operand := TSyntax `tritonExpr

open scoped VeriTile.Dist.Frontend.TritonDist in
private partial def programIndex (e : Syntax) : Bool :=
  match (⟨e⟩ : Operand) with
  | `(tritonExpr| ($inner:tritonExpr)) => programIndex inner.raw
  | `(tritonExpr| tl.program_id($_:tritonExpr))
  | `(tritonExpr| tl.program_id(axis=$_:tritonExpr))
  | `(tritonExpr| tl.num_programs($_:tritonExpr))
  | `(tritonExpr| tl.num_programs(axis=$_:tritonExpr)) => Bool.true
  | _ =>
    -- TD distributed_ops.py:133–135 returns an int32 tensor for the rank count.
    e.isOfKind ``dlExpr && (match (⟨e[0]⟩ : TSyntax `distributedCallExpr) with
      | `(distributedCallExpr| dl.num_ranks()) => Bool.true
      | _ => Bool.false)

private partial def nameOf? (s : Operand) : Option Name :=
  match s with
  | `(tritonExpr| $id:ident) => some id.getId.eraseMacroScopes
  | `(tritonExpr| ($inner:tritonExpr)) => nameOf? inner
  | _ => none

private structure Facts where
  indices : List Name := []
  uncertain : List Name := []
  written : List Name := []
  /-- An unreassigned Python literal zero on this path. -/
  zero : List Name := []
  /-- Names written anywhere in an enclosing loop, including `+=` targets skipped by `clobbers`. -/
  loopWritten : List Name := []
  /-- `(x, c)` records that `x ≥ c` held at an enclosing `if x < c` guard while `c` is unchanged and `x` is not rebound (`x += k` keeps `x` signed int32). -/
  atLeast : List (Name × Name) := []
  /-- Pointer parameters of the call signature and names bound to pointer arithmetic on them.
  Their offsets are address arithmetic, not program-index values (#993). -/
  pointers : List Name := []
  /-- Known signed int32 pointer roots on this path, including unrebound aliases. -/
  int32Pointers : List Name := []
  /-- Known signed int64 pointer roots on this path, including unrebound aliases. -/
  int64Pointers : List Name := []
  /-- Active `for ... in range(...)` induction variables not yet reassigned on this path (#1094). -/
  loopVars : List Name := []
  /-- `(x, b)` records that an active loop variable `x` satisfies `x ≥ b` on this guarded branch
  while `x` has not been reassigned (#1094). -/
  loopLower : List (Name × Nat) := []
  /-- Names bound to `tl.program_id(k)` for a literal axis `k` and not written since (#1534, D3 L220). -/
  programIds : List (Name × Nat) := []
  /-- Names bound to `tl.num_programs(k)` for a literal axis `k` and not written since. -/
  gridSizes : List (Name × Nat) := []
  /-- Program ids known to be nonzero on this path: every arm after the first of `if p == 0`,
  and the first arm of `if p != 0`. -/
  nonzeroIds : List Name := []
  deriving Inhabited

/-- The axis of `tl.program_id(k)` (`true`) or `tl.num_programs(k)` (`false`) for a literal `k`. -/
private partial def gridQuery? (e : Operand) : Option (Bool × Nat) :=
  match e with
  | `(tritonExpr| ($inner:tritonExpr)) => gridQuery? inner
  | `(tritonExpr| tl.program_id($a:tritonExpr))
  | `(tritonExpr| tl.program_id(axis=$a:tritonExpr)) => literalAxis a Bool.true
  | `(tritonExpr| tl.num_programs($a:tritonExpr))
  | `(tritonExpr| tl.num_programs(axis=$a:tritonExpr)) => literalAxis a Bool.false
  | _ => none
where literalAxis (a : Operand) (pid : Bool) : Option (Bool × Nat) :=
  match a with
  | `(tritonExpr| $n:num) => some (pid, n.getNat)
  | _ => none

/-- A range step `n - 1` with `n` bound to `tl.num_programs(k)`, on a path where a name
bound to `tl.program_id(k)` is nonzero (#1534, D3 L220). Since every program id is below
`tl.num_programs(k)`, the guard `n > 1` holds there and the step is at least 1. -/
private def gridStep? (facts : Facts) (step : Operand) : Option Name := do
  let `(tritonExpr| $n:ident - $one:num) := step | none
  guard (one.getNat == 1)
  let n := n.getId.eraseMacroScopes
  let (_, k) ← facts.gridSizes.find? (·.1 == n)
  guard (facts.programIds.any fun (p, a) => a == k && facts.nonzeroIds.contains p)
  return n

/-- Only a representable integer scalar is implicitly converted to the dtype
of the int32 tensor. A symbolic constexpr needs a checked source guard or a
caller proof that this exact unchanged operand fits nonnegative int32. -/
private def checkedOffset (rhs : Operand) (facts : Facts) (guarded : Bool := Bool.false) : TermElabM Operand := do
  let constant ← match rhs with
    | `(tritonExpr| $n:num) => pure (some n.getNat)
    | `(tritonExpr| $id:ident) => do
      let name := id.getId.eraseMacroScopes
      if facts.written.contains name || facts.loopWritten.contains name then pure none
      else
        let value? ← observing? (withoutErrToSorry <| elabTermEnsuringType id (mkConst ``Nat))
        match value? with
        | none => pure none
        | some value =>
          let value ← if value.isFVar then pure (((← value.fvarId!.getDecl).value? Bool.true).getD value)
            else pure value
          getNatValue? (← whnf value)
    | `(tritonExpr| $($value:term)) => do
      let term? ← observing? (withoutErrToSorry <| elabTermEnsuringType value (mkConst ``Nat))
      match term? with
      | none => pure none
      | some t => getNatValue? (← whnf t)
    | _ => pure none
  let some value := constant.filter (· < 2^31) | do
    if let `(tritonExpr| $id:ident) := rhs then
      let name := id.getId.eraseMacroScopes
      unless facts.written.contains name || facts.loopWritten.contains name do
        if let some value ← observing? (withoutErrToSorry <| elabTermEnsuringType id (mkConst ``Nat)) then
          let bound := mkApp2 (mkConst ``Nat.lt) value (mkNatLit (2^31))
          if (← findLocalDeclWithType? bound).isSome then
            let signed ← `(($id : Int))
            return ← `(tritonExpr| $($signed:term))
    -- Under `x ≥ c` at the guard with an int32 program index `x` (`< 2^31`) and unchanged `c`,
    -- `c` fits in signed int32; later `x += k` may wrap `x - c` negative as Triton's int32 does.
    if guarded then
      if let `(tritonExpr| $id:ident) := rhs then
        if (← observing? (withoutErrToSorry <| elabTermEnsuringType id (mkConst ``Nat))).isSome then
          let signed ← `(($id : Int))
          return ← `(tritonExpr| $($signed:term))
    throwErrorAt rhs "TritonDist: program-index arithmetic requires a known nonnegative int32 offset"

  let n : TSyntax `num := ⟨Syntax.mkNumLit (toString value)⟩
  let literal ← `(($n:num : Int))
  `(tritonExpr| $($literal:term))

private def knownIndex (facts : Facts) (operand : Operand) : Bool :=
  programIndex operand.raw || (nameOf? operand).any facts.indices.contains

/-- Arithmetic on a program index can still carry its dtype. Compound
expressions without a supported width rule must not revert to Nat subtraction. -/
private partial def hasIndexOperand (facts : Facts) (e : Operand) : Bool :=
  match e with
  | `(tritonExpr| ($x:tritonExpr)) => hasIndexOperand facts x
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr - $b:tritonExpr)
  | `(tritonExpr| $a:tritonExpr * $b:tritonExpr) =>
    hasIndexOperand facts a || hasIndexOperand facts b
  | _ => knownIndex facts e || (nameOf? e).any facts.uncertain.contains

/-- A pointer, or a sum or difference whose pointer operand is one (Triton's `addptr`). -/
private partial def pointerRooted (roots : List Name) (e : Operand) : Bool :=
  match e with
  | `(tritonExpr| ($x:tritonExpr)) => pointerRooted roots x
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => pointerRooted roots a || pointerRooted roots b
  | `(tritonExpr| $a:tritonExpr - $_:tritonExpr) => pointerRooted roots a
  | _ => (nameOf? e).any roots.contains

private def weakOffset (rhs : Operand) : Bool :=
  match rhs with
  | `(tritonExpr| $_:num) | `(tritonExpr| $_:ident) | `(tritonExpr| $($_:term)) => Bool.true
  | _ => Bool.false

open scoped VeriTile.Dist.Frontend.TritonDist in
/-- A bare Python integer below `2^31` (for `int32` pointers) or `2^63` (for
`int64` pointers) is a signed integer in a `language_extra` store to a signed
flag pointer. Leave explicit payloads and oversized literals for the
signed-storage check. -/
private def signedStoreLiteral (int32Roots int64Roots : List Name) (s : Syntax) : TermElabM Syntax := do
  let operands := match (⟨s⟩ : TSyntax `extraCallStmt) with
    | `(extraCallStmt| st($p:tritonExpr, $v:tritonExpr))
    | `(extraCallStmt| st($p:tritonExpr, $v:tritonExpr, scope=$_:tritonExpr, semantic=$_:tritonExpr))
    | `(extraCallStmt| st($p:tritonExpr, $v:tritonExpr, semantic=$_:tritonExpr, scope=$_:tritonExpr)) =>
      some (p, v)
    | _ => none
  let some (p, v) := operands | return s
  let `(tritonExpr| $n:num) := v | return s
  let inRange :=
    (pointerRooted int32Roots p && n.getNat < 2^31) ||
    (pointerRooted int64Roots p && n.getNat < 2^63)
  unless inRange do return s
  let signed ← `(($n:num : Int))
  let typed ← `(tritonExpr| $($signed:term))
  return s.setArgs (s.getArgs.map fun arg => if arg == v.raw then typed.raw else arg)

/-- A Python int literal in `[-2^63, 2^64)`, possibly negated or parenthesized.
Triton rejects literals outside that range ("Nonrepresentable integer"); they are
left to the base expander. -/
private partial def intLiteral? (v : Operand) : Option Int :=
  match v with
  | `(tritonExpr| ($x:tritonExpr)) => intLiteral? x
  | `(tritonExpr| $n:num) => if n.getNat < 2^64 then some n.getNat else none
  | `(tritonExpr| -$x:tritonExpr) =>
    match x with
    | `(tritonExpr| $n:num) => if n.getNat ≤ 2^63 then some (-(n.getNat : Int)) else none
    | _ => none
  | _ => none

/-- The value Triton stores for literal `k` into an integer element of dtype `dt`.
Triton types `k` as the first of int32/uint32/int64/uint64 that holds it (`to_tensor`),
and the store casts it to the element type (`int_cast`): sign- or zero-extend, or
truncate, so the stored value is `k mod 2^w` read in the element's signedness.
- int8/int16/int32 (`intToSigned w`) and uint8/16/32/64 (`intToUnsigned w`) already
  wrap any `Int` to `w` bits: e.g. `0xffffffff` (uint32) into int32 is `-1`, `255`
  into int8 is `-1`, and `-1` into uint32 is `2^32 - 1`.
- int64: `tl.cast(_, tl.int64)` of an `Int` is the identity, so wrap here. Only
  `k ∈ [2^63, 2^64)` (typed uint64, same-width cast) is out of int64 range. -/
private def storedLiteral (dt : TSyntax `tritonDType) (k : Int) : Int :=
  match dt with
  | `(tritonDType| tl.int64) => if 2^63 ≤ k then k - 2^64 else k
  | _ => k

/-- The integer element dtypes of the typed tl.store adapter. -/
private def integerStorage (dt : TSyntax `tritonDType) : Bool :=
  match dt with
  | `(tritonDType| tl.int8) | `(tritonDType| tl.int16) | `(tritonDType| tl.int32)
  | `(tritonDType| tl.int64) | `(tritonDType| tl.uint8) | `(tritonDType| tl.uint16)
  | `(tritonDType| tl.uint32) | `(tritonDType| tl.uint64) => Bool.true
  | _ => Bool.false

/-- Rebuild only subtraction nodes that would otherwise saturate as Nat. -/
private partial def expression (facts : Facts) (s : Syntax) : TermElabM Syntax := do
  if s.getKind == choiceKind then return s.setArgs (← s.getArgs.mapM (expression facts))
  -- The typed tl.store adapter has already inferred the destination dtype.
  -- Preserve a Python int source instead of introducing an opaque real-to-int cast:
  -- `Op.floatToInt` never steps in `evalOp`, so the store would block (#1534).
  if let `(tritonExpr| tl.implicit_store_cast($v:tritonExpr, $dt:tritonDType)) := s then
    if integerStorage dt then
      if let some k := intLiteral? v then
        let k := storedLiteral dt k
        let lit := Syntax.mkNumLit (toString k.natAbs)
        let signed ← if k < 0 then `((-$lit:num : Int)) else `(($lit:num : Int))
        -- A bare Lean antiquotation in a payload position defaults to a real
        -- store. The storage cast wraps to the element width; for int64,
        -- `storedLiteral` has already applied Triton's wrap.
        return (← `(tritonExpr| tl.cast($($signed:term), $dt:tritonDType))).raw
  if let `(tritonExpr| $lhs:tritonExpr - $rhs:tritonExpr) := s then
    let name := nameOf? lhs
    if name.any facts.uncertain.contains then
      throwErrorAt lhs "TritonDist: signed program-index type is undetermined after arithmetic or rebinding"
    if knownIndex facts lhs && weakOffset rhs then
      let guarded := match nameOf? lhs, nameOf? rhs with
        | some x, some c => facts.atLeast.contains (x, c)
        | _, _ => Bool.false
      let offset ← checkedOffset rhs facts guarded
      return (← `(tritonExpr| tl.cast(tl.cast($lhs:tritonExpr, tl.int32) - $offset:tritonExpr, tl.int32))).raw
    if let some x := name then
      if let `(tritonExpr| $n:num) := rhs then
        let k := n.getNat
        if k < 2^31 && facts.loopLower.any (fun (v, b) => v == x && k ≤ b) then
          let literal ← `(($n:num : Int))
          let offset ← `(tritonExpr| $($literal:term))
          return (← `(tritonExpr| tl.cast(tl.cast($lhs:tritonExpr, tl.int32) - $offset:tritonExpr, tl.int32))).raw
    -- A compound RHS may already be a signed runtime expression (the pinned
    -- swizzle helper has pid - group_id * nblocks_per_group). Preserve base
    -- promotion here and inspect the resulting Op before the body is emitted.
    if !knownIndex facts lhs && hasIndexOperand facts lhs then
      throwErrorAt lhs "TritonDist: compound program-index subtraction requires an explicit signed cast"
  let rebuilt := s.setArgs (← s.getArgs.mapM (expression facts))
  -- K17's scalar swizzle is (rank ^ alpha) + beta with two local zeros.
  -- These identities preserve a host Nat. Never fold a same-named runtime
  -- register, a floating operand, or a constant assigned only in another arm.
  let operands := match (⟨rebuilt⟩ : Operand) with
    | `(tritonExpr| $a:tritonExpr ^ $b:tritonExpr)
    | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) => some (a,b)
    | _ => none
  if let some (lhs,rhs) := operands then
    if let some name := nameOf? lhs then
      if !facts.written.contains name && (nameOf? rhs).any facts.zero.contains then
        let id := mkIdentFrom lhs name
        if (← observing? (withoutErrToSorry <| elabTermEnsuringType id (mkConst ``Nat))).isSome then
          return lhs.raw
  return ← signedStoreLiteral facts.int32Pointers facts.int64Pointers rebuilt

/-- Visit only containers that carry algorithm syntax. In particular, a Nat
literal or a shape in the same statement need not be reduced or inspected. -/
private partial def syntaxType (ty : Expr) : MetaM Bool := do
  let ty ← whnf ty
  if [``VeriTile.Triton.Stmt, ``VeriTile.Triton.Op, ``VeriTile.Triton.MemAccess,
      ``VeriTile.Triton.MaskOpt].any ty.isAppOf then return Bool.true
  if ty.isAppOf ``List || ty.isAppOf ``Option then return ← syntaxType ty.getAppArgs[0]!
  return Bool.false

/-- The scalar `(a + k) - 1` with a literal `k ≥ 1`: the natural numerator of the core
`tl.cdiv(a, k)` expansion (`expandCdiv`), as in the pinned transpose helper (#1534, D3).
It never truncates (`CdivNumerator.eval_numerator`). Every other shape keeps the refusal. -/
private def cdivNumerator (term : Expr) : MetaM Bool := do
  let args := term.getAppArgs
  unless args.size == 8 do return Bool.false
  unless (← whnf args[5]!).isConstOf ``VeriTile.Triton.Broadcast.nil do return Bool.false
  let sum ← whnf args[6]!
  let one ← whnf args[7]!
  unless sum.isAppOfArity ``VeriTile.Triton.Op.add 8 && one.isAppOfArity ``VeriTile.Triton.Op.constNat 1 do
    return Bool.false
  let sumArgs := sum.getAppArgs
  unless (← whnf sumArgs[5]!).isConstOf ``VeriTile.Triton.Broadcast.nil do return Bool.false
  let k ← whnf sumArgs[7]!
  unless k.isAppOfArity ``VeriTile.Triton.Op.constNat 1 do return Bool.false
  let some k ← getNatValue? (← whnf k.appArg!) | return Bool.false
  let some one ← getNatValue? (← whnf one.appArg!) | return Bool.false
  return 1 ≤ k && one == 1

/-- Inspect the projected algorithm statements, including masks, offsets and
control bodies, after inference has chosen the actual subtraction dtype. -/
partial def rejectNaturalSub (e : Expr) : TermElabM Unit := do
  unless ← syntaxType (← inferType e) do return
  let term ← whnf e
  if term.isAppOf ``VeriTile.Triton.Op.sub &&
      (← whnf term.getAppArgs[0]!).isConstOf ``VeriTile.Triton.TileDType.nat then
    -- Inspected only for a natural subtraction (`←` in a condition runs unconditionally).
    unless ← cdivNumerator term do
      throwError "TritonDist: natural-number subtraction in distributed code can truncate negative results; use explicit signed operands"
  for arg in term.getAppArgs do rejectNaturalSub arg

private def negative (dst : Ident) (magnitude : Nat) : TermElabM Syntax := do
  let n : TSyntax `num := ⟨Syntax.mkNumLit (toString magnitude)⟩
  -- Algorithm integers share the signed Int carrier; this constant fits its source width.
  if magnitude ≤ 2^63 then
    let value ← `((Int.negOfNat $n:num : Int))
    return (← `(tritonStmt| $dst:ident = $($value:term))).raw
  throwErrorAt dst "TritonDist: negative Python integer is outside signed int64"

private partial def destinationNames (s : Syntax) : List Name := Id.run do
  if s.isIdent then return [s.getId.eraseMacroScopes]
  return s.getArgs.toList.flatMap destinationNames

private def writesHere (s : Syntax) : List Name := Id.run do
  let args := s.getArgs.toList
  let dest := args.takeWhile fun a => !["=", ":=", "+=", "-=", "*=", "/=", "%="].contains a.getAtomVal
  if dest.length < args.length then return dest.flatMap destinationNames
  -- A runtime scalar declaration binds the name to a register, not to a Lean constant.
  if ["for", "tl.for", "tl.static_range", "tl.param"].contains s[0].getAtomVal.trimAscii.toString && s[1].isIdent then
    return [s[1].getId.eraseMacroScopes]
  return []

private def invalidate (facts : Facts) (names : List Name) : Facts :=
  { facts with
    indices := facts.indices.filter (!names.contains ·)
    uncertain := (facts.indices.filter names.contains) ++ facts.uncertain
    written := names ++ facts.written
    zero := facts.zero.filter (!names.contains ·)
    atLeast := facts.atLeast.filter fun (x, c) => !names.contains x && !names.contains c
    pointers := facts.pointers.filter (!names.contains ·)
    int32Pointers := facts.int32Pointers.filter (!names.contains ·)
    int64Pointers := facts.int64Pointers.filter (!names.contains ·)
    loopVars := facts.loopVars.filter (!names.contains ·)
    loopLower := facts.loopLower.filter fun (x, _) => !names.contains x
    programIds := facts.programIds.filter (!names.contains ·.1)
    gridSizes := facts.gridSizes.filter (!names.contains ·.1)
    nonzeroIds := facts.nonzeroIds.filter (!names.contains ·) }

/-- Drop the grid facts of every written name, including `+=` targets. -/
private def forgetGrid (facts : Facts) (names : List Name) : Facts :=
  { facts with
    programIds := facts.programIds.filter (!names.contains ·.1)
    gridSizes := facts.gridSizes.filter (!names.contains ·.1)
    nonzeroIds := facts.nonzeroIds.filter (!names.contains ·) }

private def rangeLoopVar? (s : Syntax) : Option Name :=
  if ["for", "tl.for"].contains s[0].getAtomVal.trimAscii.toString && s[1].isIdent &&
      s.getArgs.any (fun a => a.getAtomVal.startsWith "range(" || a.getAtomVal.startsWith "tl.range(" || a.getAtomVal.startsWith "tl.static_range(") then
    some s[1].getId.eraseMacroScopes
  else none

/-- A checked += keeps the register signed in every iteration. Other writes,
including loop induction variables and tuple destinations, require a fresh type. -/
private partial def clobbers (s : Syntax) : List Name := Id.run do
  -- A keyword argument such as `scope="sys"` inside st or atomic_add is not
  -- an assignment to the pointer arguments that precede it.
  if s.isOfKind ``pendingExtraStmt || s.isOfKind ``pendingExtraExpr then return []
  if let `(tritonStmt| $_:ident += $_:tritonExpr) := s then return []
  return writesHere s ++ s.getArgs.toList.flatMap clobbers

/-- Every write, including the `+=` targets that `clobbers` keeps signed. -/
private partial def allWrites (s : Syntax) : List Name :=
  writesHere s ++ s.getArgs.toList.flatMap allWrites

private partial def lower (facts : Facts) (s : Syntax) : TermElabM (Syntax × Facts) := do
  if s.getKind == choiceKind then
    let alts ← s.getArgs.mapM (lower facts)
    return (s.setArgs (alts.map Prod.fst), alts[0]!.2)
  if let `(tritonStmt| tl.region $i:ident = $d:tritonDType $[, $is:ident = $ds:tritonDType]*) := s then
    let declared := (#[i] ++ is).zip (#[d] ++ ds)
    let signed32 := declared.toList.filterMap fun (id, dtype) =>
      match dtype with
      | `(tritonDType| tl.int32) => some id.getId.eraseMacroScopes
      | _ => none
    let signed64 := declared.toList.filterMap fun (id, dtype) =>
      match dtype with
      | `(tritonDType| tl.int64) => some id.getId.eraseMacroScopes
      | _ => none
    return (s, { facts with
      pointers := ((#[i] ++ is).toList.map (·.getId.eraseMacroScopes) ++ facts.pointers).eraseDups
      int32Pointers := (signed32 ++ facts.int32Pointers).eraseDups
      int64Pointers := (signed64 ++ facts.int64Pointers).eraseDups })
  if let `(tritonStmt| $dst:ident = $rhs:tritonExpr) := s then
    let name := dst.getId.eraseMacroScopes
    let pointer := pointerRooted facts.pointers rhs
    let index := knownIndex facts rhs || (match rhs with
      | `(tritonExpr| $lhs:tritonExpr - $offset:tritonExpr) => knownIndex facts lhs && weakOffset offset
      | _ => Bool.false)
    let uncertain := !index && !pointer && hasIndexOperand facts rhs
    let isZero := match rhs with
      | `(tritonExpr| $n:num) => n.getNat == 0
      | _ => Bool.false
    let next : Facts := { facts with
      pointers := (if pointer then [name] else []) ++ facts.pointers.filter (· != name)
      int32Pointers := (if pointerRooted facts.int32Pointers rhs then [name] else []) ++ facts.int32Pointers.erase name
      int64Pointers := (if pointerRooted facts.int64Pointers rhs then [name] else []) ++ facts.int64Pointers.erase name
      indices := (if index then [name] else []) ++ facts.indices.erase name
      -- Drop every stale entry: `uncertain` can hold duplicates (#1584 re-review), and
      -- `erase` removed only the first, so a later rebinding stayed refused.
      uncertain := (if uncertain then [name] else []) ++ facts.uncertain.filter (· != name)
      written := name :: facts.written
      zero := (if isZero then [name] else []) ++ facts.zero.erase name
      atLeast := facts.atLeast.filter fun (x, c) => x != name && c != name
      loopVars := facts.loopVars.erase name
      loopLower := facts.loopLower.filter fun (x, _) => x != name
      programIds := (match gridQuery? rhs with | some (Bool.true, k) => [(name, k)] | _ => []) ++
        facts.programIds.filter (·.1 != name)
      gridSizes := (match gridQuery? rhs with | some (Bool.false, k) => [(name, k)] | _ => []) ++
        facts.gridSizes.filter (·.1 != name)
      nonzeroIds := facts.nonzeroIds.filter (· != name) }
    if let `(tritonExpr| -$n:num) := rhs then return (← negative dst n.getNat, next)
    let rewritten ← expression facts rhs.raw
    return (s.setArg 2 rewritten, next)
  if let `(tritonStmt| $dst:ident -= $_:tritonExpr) := s then
    if (facts.indices ++ facts.uncertain).contains dst.getId.eraseMacroScopes then
      throwErrorAt dst "TritonDist: program-index -= requires an explicit signed subtraction"
  if let `(tritonStmt| $dst:ident += $rhs:tritonExpr) := s then
    let name := dst.getId.eraseMacroScopes
    if facts.uncertain.contains name then
      throwErrorAt dst "TritonDist: signed program-index type is undetermined after arithmetic or rebinding"
    if facts.indices.contains name then
      let offset ← checkedOffset rhs facts
      let changed ← `(tritonStmt| $dst:ident = tl.cast(tl.cast($dst:ident, tl.int32) + $offset:tritonExpr, tl.int32))
      return (changed.raw, forgetGrid { facts with
        loopVars := facts.loopVars.erase name
        loopLower := facts.loopLower.filter fun (x, _) => x != name } [name])
  let mut args := s.getArgs
  let loop := ["for", "while", "tl.for", "tl.static_range", "tl.while"].contains s[0].getAtomVal.trimAscii.toString
  let inner := if !loop then facts else
    let w := allWrites s
    let i := forgetGrid (invalidate facts (clobbers s)) (allWrites s)
    { i with
      zero := facts.zero.filter (!w.contains ·)
      loopWritten := w ++ i.loopWritten
      atLeast := i.atLeast.filter fun (x, c) => !w.contains x && !w.contains c
      loopVars := i.loopVars.filter (!w.contains ·)
      loopLower := i.loopLower.filter fun (x, _) => !w.contains x }
  let boundLoopVar := rangeLoopVar? s
  -- Every suite after the first of `if x < c` (else and elif) runs only when x ≥ c at the guard.
  let guard := if !["if", "tl.if"].contains s[0].getAtomVal.trimAscii.toString then none else
    match (⟨s[1]⟩ : Operand) with
    | `(tritonExpr| $x:tritonExpr < $c:tritonExpr) => match nameOf? x, nameOf? c with
      | some x, some c =>
        if facts.indices.contains x && !facts.written.contains c && !facts.loopWritten.contains c then
          some (x, c)
        else none
      | _, _ => none
    | _ => none
  -- The first (`then`) suite of `if x > n`, `if n < x`, `if x >= n`, `if n <= x` for an active
  -- range induction variable `x` guarantees `x ≥ b` until `x` is reassigned or the branch exits (#1094).
  let thenLower : Option (Name × Nat) :=
    if !["if", "tl.if"].contains s[0].getAtomVal.trimAscii.toString then none else
    match (⟨s[1]⟩ : Operand) with
    | `(tritonExpr| $x:tritonExpr > $n:num) =>
      (nameOf? x).bind fun v =>
        if facts.loopVars.contains v && n.getNat < 2^31 - 1 then some (v, n.getNat + 1) else none
    | `(tritonExpr| $n:num < $x:tritonExpr) =>
      (nameOf? x).bind fun v =>
        if facts.loopVars.contains v && n.getNat < 2^31 - 1 then some (v, n.getNat + 1) else none
    | `(tritonExpr| $x:tritonExpr >= $n:num) =>
      (nameOf? x).bind fun v =>
        if facts.loopVars.contains v && 0 < n.getNat && n.getNat < 2^31 then some (v, n.getNat) else none
    | `(tritonExpr| $n:num <= $x:tritonExpr) =>
      (nameOf? x).bind fun v =>
        if facts.loopVars.contains v && 0 < n.getNat && n.getNat < 2^31 then some (v, n.getNat) else none
    | _ => none
  -- `if p == 0` (arms after the first) and `if p != 0` (first arm) for a program id `p`.
  let nonzero : Option (Name × Bool) :=
    if !["if", "tl.if"].contains s[0].getAtomVal.trimAscii.toString then none else
    match (⟨s[1]⟩ : Operand) with
    | `(tritonExpr| $p:ident == $n:num) =>
      let p := p.getId.eraseMacroScopes
      if n.getNat == 0 && facts.programIds.any (·.1 == p) then some (p, Bool.false) else none
    | `(tritonExpr| $p:ident != $n:num) =>
      let p := p.getId.eraseMacroScopes
      if n.getNat == 0 && facts.programIds.any (·.1 == p) then some (p, Bool.true) else none
    | _ => none
  let mut next := invalidate facts (writesHere s)
  for i in [:args.size] do
    let arg := args[i]!
    if i > 0 && args[i-1]!.getAtomVal == "{" && arg.isOfKind nullKind then
      let mut current := inner
      if let some v := boundLoopVar then
        current := { current with loopVars := v :: current.loopVars.erase v }
      if let some g := guard then
        if i > 3 then current := { current with atLeast := g :: current.atLeast }
      if let some b := thenLower then
        if i == 3 then current := { current with loopLower := b :: current.loopLower }
      if let some (p, first) := nonzero then
        if first == (i == 3) then current := { current with nonzeroIds := p :: current.nonzeroIds.erase p }
      let mut out := #[]
      for stmt in arg.getArgs do
        let (changed, after) ← lower current stmt
        current := after
        out := out.push changed
      let touched := clobbers arg
      let writtenAll := allWrites arg
      next := invalidate next touched
      next := { next with
        zero := next.zero.filter (!writtenAll.contains ·)
        loopVars := next.loopVars.filter (!writtenAll.contains ·)
        loopLower := next.loopLower.filter fun (x, _) => !writtenAll.contains x }
      next := { next with uncertain := ((current.indices ++ current.uncertain).filter touched.contains) ++ next.uncertain }
      args := args.set! i (arg.setArgs out)
    else
      args := args.set! i (← expression inner arg)
  next := forgetGrid next (allWrites s)
  -- #1534 (D3 L220): `for i in range(a, b, n - 1)` with `n = tl.num_programs(k)` where a program
  -- id of axis `k` is nonzero. The signed step is read as uint32 under a generated `n > 1`, which
  -- `GridStep.guard_of_branch` derives from the branch condition and `pid < num_programs`. A signed step
  -- elsewhere keeps the base refusal (`nat expression: dtype mismatch`).
  if let `(tritonStmt| for $_:ident in range($_:tritonExpr, $_:tritonExpr, $step:tritonExpr) { $_:tritonStmt* }) := s then
    if let some n := gridStep? inner step then
      if let `(tritonStmt| for $i:ident in range($a:tritonExpr, $b:tritonExpr, $c:tritonExpr) { $body:tritonStmt* }) := s.setArgs args then
        let loop ← `(tritonStmt| for $i:ident in range($a, $b, tl.cast($c, tl.uint32)) { $body* })
        let n := mkIdent n
        return ((← `(tritonStmt| if $n:ident > 1 { $loop:tritonStmt })).raw, next)
  return (s.setArgs args, next)

def prepare (stmts : Array (TSyntax `tritonStmt)) : TermElabM (Array (TSyntax `tritonStmt)) := do
  let mut facts := {}
  let mut out := #[]
  for stmt in stmts do
    let (changed, after) ← lower facts stmt.raw
    facts := after
    out := out.push ⟨changed⟩
  return out

/-- Recognize the signed scalar quotient in K17/K19 by asking the normal
typed expander about its source prefix. A floating or unknown value keeps
the ordinary quotation rules. -/
private def signedQuotient (before : Array (TSyntax `tritonStmt)) (name : Name) : MacroM Bool := do
  try
    let mut reversed := []
    for stmt in before do
      if let `(tritonStmt| tl.ports inputs=[$_:term,*], outputs=[$_:term,*]) := stmt then continue
      reversed := (⟨← Inference.normalizeControlFlow stmt.raw⟩ : TSyntax `tritonStmt) :: reversed
    let statements := reversed.reverse
    unless statements.any (·.raw.isOfKind ``tritonCallSignature) do return Bool.false
    let regions := Inference.collectRegionDTypes statements
    let pointers := Inference.collectPtrElems regions statements
    let ctx : FPSourceContext := { regions, callSignature := Bool.true, legacyPointerCasts := Bool.false }
    let (_, _, env, _) ← expandStmts [] (Inference.collectNatPinned statements)
      (Inference.collectIntPinned statements) regions pointers ctx [] [] statements
    let (.int, .dims []) ← lookupEnv env name.toString | return Bool.false
    return Bool.true
  catch _ => return Bool.false

/-- Preserve the integer carrier of a freshly assigned quotient when the
source conditionally adds one. The source register and the quotient must
be the same and no intervening statement can rebind it. -/
def prepareQuotientUpdates (stmts : Array (TSyntax `tritonStmt)) :
    MacroM (Array (TSyntax `tritonStmt)) := do
  let mut out : Array (TSyntax `tritonStmt) := #[]
  for stmt in stmts do
    let mut current := stmt
    if let some previous := out.back? then
      if let `(tritonStmt| $q:ident = $_:tritonExpr // $_:tritonExpr) := previous then
        if let `(tritonStmt| if $condition:tritonExpr { $dst:ident += 1 }) := stmt then
          if dst.getId.eraseMacroScopes == q.getId.eraseMacroScopes &&
              (← signedQuotient out q.getId.eraseMacroScopes) then
            current ← `(tritonStmt| if $condition { $dst:ident = $dst:ident + $((1 : Int)) })
    out := out.push current
  return out

end VeriTile.Dist.Frontend.TritonDist.SignedIntegers
