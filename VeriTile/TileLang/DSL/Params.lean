import VeriTile.TileLang.DSL.Accepted

/-! A3.2 (#84): outer parameters and the kernel signature.

`Program.bind` gives the outer parameters of a quoted source Lean values. Its
argument list may contain Lean variables, so `fun num_stages => p.bind
[(`num_stages, .integer num_stages)]` is a term in which `num_stages` stays free.
Binding also substitutes the straight-line static assignments of the prelude and
takes the arm of each prelude branch that its condition selects (#90, A3.8): the
condition must evaluate after binding (`evalStatic`), else binding fails. Macro
expansion and the static branches of the launch body are `Program.expand` (#90).

Binding fails closed rather than change meaning (coordinator decisions on #787):
a bound name that the body rebinds, writes, or uses as a buffer, callee or
attribute base is an error; a consumed value (an argument, a default or a
substituted prelude value) that contains `T.const`, `T.dynamic` or `T.empty`
is an error, because each use would create a fresh dimension or tensor; and a
consumed value that refers to a name that the launch, a macro or the
`prim_func` binds or writes, layout-lambda coordinates included, is an error.
Within a prelude only the name's own earlier declaration is exempt: an
assignment to a name that an earlier binding refers to is an error, which
covers a re-declaration and a reference before the declaration. For example
`M = T.const("M"); width = M` binds, but a later `M = T.const("K")`, or a
launch `for M in T.Parallel(4)`, is rejected. A prelude assignment whose
right-hand side reads an undefined local name (such as `n = n + 1` with `n`
undefined) is also an error (#823); device-body identifier scoping stays
outside `Program.bind` and `Program.accepted`, and belongs to lowering.

`Program.signature` reads the tensor parameters of the bound `prim_func` or
direct JIT kernel, the symbolic dimensions declared by `T.const` or `T.dynamic`,
and the tensors created by `T.empty`.

Both functions are structural, so they reduce by `rfl` when the bound values
contain free variables. A dimension expression with static operands is the
exception: its overflow guard needs the values (#1297). Neither checks admission; `Program.accepted` is a
separate decision. -/
namespace VeriTile.TileLang
open Lean

/-- Values for outer parameters and prelude names, newest first. -/
abbrev Bindings := List (Name × Value)

namespace Params

mutual
/-- Replace every bound source name read as a value. A layout lambda binds its coordinates. -/
def value (σ : Bindings) : Value → Value
  | .ident n => (σ.lookup n).getD (.ident n)
  | .tuple xs => .tuple (values σ xs)
  | .list xs => .list (values σ xs)
  | .index b cs => .index b (indices σ cs)
  | .neg x => .neg (value σ x)
  | .not x => .not (value σ x)
  | .binary op x y => .binary op (value σ x) (value σ y)
  | .conditional a b c => .conditional (value σ a) (value σ b) (value σ c)
  | .call c args => .call c (arguments σ args)
  | .layout s cs m => .layout (value σ s) cs (value (σ.filter (!cs.contains ·.1)) m)
  | .layoutMap b l => .layoutMap b (value σ l)
  | v@(.integer _) | v@(.decimal _) | v@(.string _) | v@(.boolean _) => v
def values (σ : Bindings) : List Value → List Value
  | [] => []
  | x :: xs => value σ x :: values σ xs
def argument (σ : Bindings) : Argument → Argument
  | .pos v => .pos (value σ v)
  | .keyword k v => .keyword k (value σ v)
def arguments (σ : Bindings) : List Argument → List Argument
  | [] => []
  | a :: as => argument σ a :: arguments σ as
def index (σ : Bindings) : Index → Index
  | .atIndex v => .atIndex (value σ v)
  | .slice a b => .slice (optional σ a) (optional σ b)
def indices (σ : Bindings) : List Index → List Index
  | [] => []
  | i :: is => index σ i :: indices σ is
def optional (σ : Bindings) : Option Value → Option Value
  | none => none
  | some v => some (value σ v)
end

def place (σ : Bindings) : Place → Place
  | .index b cs => .index b (indices σ cs)
  | p => p

mutual
def statement (σ : Bindings) : Statement → Statement
  | .assign p v => .assign (place σ p) (value σ v)
  | .annotate n s d => .annotate n (value σ s) (value σ d)
  | .update p op v => .update (place σ p) op (value σ v)
  | .invoke c args => .invoke c (arguments σ args)
  | .ret v => .ret (value σ v)
  | .branch c a b => .branch (value σ c) (statements σ a) (statements σ b)
  | .loop bs it args body => .loop bs it (arguments σ args) (statements σ body)
  | .kernel grid bs body => .kernel (arguments σ grid) bs (statements σ body)
  | .role n body => .role (value σ n) (statements σ body)
  | .assertStatic c m => .assertStatic (value σ c) m
  | .whileLoop c body => .whileLoop (value σ c) (statements σ body)
  | .breakLoop => .breakLoop
  | .continueLoop => .continueLoop
def statements (σ : Bindings) : List Statement → List Statement
  | [] => []
  | s :: ss => statement σ s :: statements σ ss
end

def parameter (σ : Bindings) : Parameter → Parameter
  | .tensor n s d => .tensor n (value σ s) (value σ d)
  | .scalar n d => .scalar n (value σ d)
  | p => p

/-- The attribute base of a dotted value name such as `X.shape`. -/
def attributeBase : Name → List Name
  | .str (.str .anonymous b) _ => [.mkSimple b]
  | _ => []

mutual
/-- Names a substitution cannot replace: buffers, callees and attribute bases. -/
def valueNames : Value → List Name
  | .ident n => attributeBase n
  | .tuple xs | .list xs => valuesNames xs
  | .index b cs => b :: indicesNames cs
  | .neg x | .not x => valueNames x
  | .binary _ x y => valueNames x ++ valueNames y
  | .conditional a b c => valueNames a ++ valueNames b ++ valueNames c
  | .call c args => c :: argumentsNames args
  | .layout s _ m => valueNames s ++ valueNames m
  | .layoutMap b l => b :: valueNames l
  | .integer _ | .decimal _ | .string _ | .boolean _ => []
def valuesNames : List Value → List Name
  | [] => []
  | x :: xs => valueNames x ++ valuesNames xs
def argumentsNames : List Argument → List Name
  | [] => []
  | .pos v :: as | .keyword _ v :: as => valueNames v ++ argumentsNames as
def indicesNames : List Index → List Name
  | [] => []
  | .atIndex v :: is => valueNames v ++ indicesNames is
  | .slice a b :: is => optionalNames a ++ optionalNames b ++ indicesNames is
def optionalNames : Option Value → List Name
  | none => []
  | some v => valueNames v
end

def placeNames : Place → List Name
  | .variable n => [n]
  | .index b cs => b :: indicesNames cs
  | .unpack ns => ns

mutual
/-- Names a statement binds, writes or uses as a buffer or callee. -/
def statementNames : Statement → List Name
  | .assign p v | .update p _ v => placeNames p ++ valueNames v
  | .annotate n s d => n :: valueNames s ++ valueNames d
  | .invoke c args => c :: argumentsNames args
  | .ret v | .assertStatic v _ => valueNames v
  | .branch c a b => valueNames c ++ statementsNames a ++ statementsNames b
  | .loop bs it args body => bs ++ it :: argumentsNames args ++ statementsNames body
  | .kernel grid bs body => bs ++ argumentsNames grid ++ statementsNames body
  | .role n body | .whileLoop n body => valueNames n ++ statementsNames body
  | .breakLoop | .continueLoop => []
def statementsNames : List Statement → List Name
  | [] => []
  | s :: ss => statementNames s ++ statementsNames ss
end

private def parameterName : Parameter → Name
  | .required n | .optional n _ | .tensor n .. | .scalar n _ => n

mutual
/-- Every name a value refers to: plain names, attribute bases, buffers and callees. -/
def valueRefs : Value → List Name
  | .ident n => n :: attributeBase n
  | .tuple xs | .list xs => valuesRefs xs
  | .index b cs => b :: indicesRefs cs
  | .neg x | .not x => valueRefs x
  | .binary _ x y => valueRefs x ++ valueRefs y
  | .conditional a b c => valueRefs a ++ valueRefs b ++ valueRefs c
  | .call c args => c :: argumentsRefs args
  | .layout s cs m => valueRefs s ++ (valueRefs m).filter (!cs.contains ·)
  | .layoutMap b l => b :: valueRefs l
  | .integer _ | .decimal _ | .string _ | .boolean _ => []
def valuesRefs : List Value → List Name
  | [] => []
  | x :: xs => valueRefs x ++ valuesRefs xs
def argumentsRefs : List Argument → List Name
  | [] => []
  | .pos v :: as | .keyword _ v :: as => valueRefs v ++ argumentsRefs as
def indicesRefs : List Index → List Name
  | [] => []
  | .atIndex v :: is => valueRefs v ++ indicesRefs is
  | .slice a b :: is => optionalRefs a ++ optionalRefs b ++ indicesRefs is
def optionalRefs : Option Value → List Name
  | none => []
  | some v => valueRefs v
end

def placeTargets : Place → List Name
  | .variable n | .index n _ => [n]
  | .unpack ns => ns

mutual
/-- The coordinates bound by layout lambdas anywhere in a value. -/
def valueCoords : Value → List Name
  | .layout s cs m => cs ++ valueCoords s ++ valueCoords m
  | .tuple xs | .list xs => valuesCoords xs
  | .index _ is => indicesCoords is
  | .neg x | .not x => valueCoords x
  | .binary _ x y => valueCoords x ++ valueCoords y
  | .conditional a b c => valueCoords a ++ valueCoords b ++ valueCoords c
  | .call _ args => argumentsCoords args
  | .layoutMap _ l => valueCoords l
  | .ident _ | .integer _ | .decimal _ | .string _ | .boolean _ => []
def valuesCoords : List Value → List Name
  | [] => []
  | x :: xs => valueCoords x ++ valuesCoords xs
def argumentsCoords : List Argument → List Name
  | [] => []
  | .pos v :: as | .keyword _ v :: as => valueCoords v ++ argumentsCoords as
def indicesCoords : List Index → List Name
  | [] => []
  | .atIndex v :: is => valueCoords v ++ indicesCoords is
  | .slice a b :: is => optionalCoords a ++ optionalCoords b ++ indicesCoords is
def optionalCoords : Option Value → List Name
  | none => []
  | some v => valueCoords v
end

def placeCoords : Place → List Name
  | .index _ is => indicesCoords is
  | _ => []

mutual
/-- Names a statement binds or writes: assignment and update targets (including
written buffers), annotations, loop and launch binders, and layout-lambda coordinates. -/
def writtenNames : Statement → List Name
  | .assign p v | .update p _ v => placeTargets p ++ placeCoords p ++ valueCoords v
  | .annotate n s d => n :: valueCoords s ++ valueCoords d
  | .branch c a b => valueCoords c ++ writtenList a ++ writtenList b
  | .loop bs _ args body | .kernel args bs body => bs ++ argumentsCoords args ++ writtenList body
  | .role n body | .whileLoop n body => valueCoords n ++ writtenList body
  | .invoke _ args => argumentsCoords args
  | .ret v | .assertStatic v _ => valueCoords v
  | .breakLoop | .continueLoop => []
def writtenList : List Statement → List Name
  | [] => []
  | s :: ss => writtenNames s ++ writtenList ss
end

def parameterNames : Parameter → List Name
  | .required n | .optional n _ => [n]
  | .tensor n s d => n :: valueNames s ++ valueNames d
  | .scalar n d => n :: valueNames d

def procedureNames (f : Procedure) : List Name :=
  f.name :: (f.params.flatMap parameterNames ++ statementsNames f.body)

/-- `T.empty`, `T.const` and `T.dynamic` create a tensor or symbolic dimensions; their names stay. -/
def creates : Value → Bool
  | .call `T.empty _ | .call `T.const _ | .call `T.dynamic _ => true
  | _ => false

/-- A binding whose value refers to one of these names. -/
def referringTo (σ : Bindings) (names : List Name) : Option (Name × Name) :=
  σ.findSome? fun (k, v) => ((valueRefs v).find? names.contains).map (k, ·)

private def reassigned (k r : Name) : Except String α :=
  .error s!"consumed value {k} refers to {r}, which the prelude assigns again or later"

/-- A Python value of a static condition: an integer or a Boolean. -/
inductive PyValue where
  | int (n : Int)
  | bool (b : Bool)
  deriving Repr, DecidableEq

/-- Python truthiness, which the pinned `unwrap_cond` applies to a condition that is not a
TIR expression (`tilelang/language/eager/builder.py` L115–133). -/
def PyValue.truthy : PyValue → Bool
  | .int n => n != 0
  | .bool b => b

/-- Evaluate a closed integer or Boolean expression as CPython does (A3.8, #90): exact
integers, floor division and modulo, `^` on non-negative operands, comparisons, and 2-argument
integer `max`/`min` (#2804 K27.1 `DC:20` host-prelude `threads = max(128, 32 * num_ranks)`).
Because `Scale.Scoped.staticInit` (`T.alloc_var(..., init=...)`) and `ScalarRewrite.tryFoldPow`
also invoke `evalStatic`, unshadowed constant `max`/`min` calls in device code fold identically
(matching TVMScript's Python-builtin evaluation); `Program.bind` refuses shadowing `max`/`min`
anywhere in the program (`checkNoBuiltinShadow`).
A name, a float, a string, any other call, a load or an operation that would give a float, mix
`bool` with `int` or raise is an error, never a guess. -/
def evalStatic : Value → Except String PyValue
  | .integer n => pure (.int n)
  | .boolean b => pure (.bool b)
  | .neg x => do
    let .int n ← evalStatic x | throw "unary minus of a Boolean is not evaluated statically"
    pure (.int (-n))
  | .conditional yes c no => do
    -- CPython evaluates only the chosen operand.
    if (← evalStatic c).truthy then evalStatic yes else evalStatic no
  | .call `max [.pos x, .pos y] => do
    let .int a ← evalStatic x | throw "max of a Boolean is not evaluated statically"
    let .int b ← evalStatic y | throw "max of a Boolean is not evaluated statically"
    pure (.int (max a b))
  | .call `min [.pos x, .pos y] => do
    let .int a ← evalStatic x | throw "min of a Boolean is not evaluated statically"
    let .int b ← evalStatic y | throw "min of a Boolean is not evaluated statically"
    pure (.int (min a b))
  | .binary op x y => do
    match op, ← evalStatic x, ← evalStatic y with
    | .eq, .bool a, .bool b => pure (.bool (a == b))
    | .ne, .bool a, .bool b => pure (.bool (a != b))
    | op, .int a, .int b => match op with
      | .add => pure (.int (a + b))
      | .sub => pure (.int (a - b))
      | .mul => pure (.int (a * b))
      | .floorDiv => if b == 0 then throw "integer division by zero" else pure (.int (a.fdiv b))
      | .mod => if b == 0 then throw "integer modulo by zero" else pure (.int (a.fmod b))
      | .pow => if b < 0 then throw "a negative exponent gives a float" else pure (.int (a ^ b.toNat))
      | .xor =>
        if a < 0 || b < 0 then throw "^ of a negative integer is not evaluated statically"
        else pure (.int (Int.ofNat (a.toNat ^^^ b.toNat)))
      | .lt => pure (.bool (decide (a < b)))
      | .gt => pure (.bool (decide (a > b)))
      | .le => pure (.bool (decide (a ≤ b)))
      | .ge => pure (.bool (decide (a ≥ b)))
      | .eq => pure (.bool (a == b))
      | .ne => pure (.bool (a != b))
      | .div => throw "/ gives a float"
      | .and | .or => throw "and/or are outside the TileLang admission"
    | _, _, _ => throw "operator on a Boolean is not evaluated statically"
  | _ => throw "not a closed integer or Boolean expression"

/-- The branch a static condition selects, or an error naming the condition. -/
def staticBranch (c : Value) : Except String Bool :=
  match evalStatic c with
  | .ok v => .ok v.truthy
  | .error e => .error s!"static branch condition {repr c} is not evaluated: {e}"

mutual
/-- Consume straight-line prelude assignments into the bindings and keep the
statements that declare tensors, dimensions or assertions, substituted. An
assignment to a name that an earlier binding refers to is an error: the binding
would be redirected to the new value, or refers to the name before Python defines it. -/
def prelude (σ : Bindings) : List Statement → Except String (Bindings × List Statement)
  | [] => .ok (σ, [])
  | s :: rest => do
    let (σ₁, kept₁) ← preludeStatement σ s
    let (σ₂, kept₂) ← prelude σ₁ rest
    return (σ₂, kept₁ ++ kept₂)
termination_by structural l => l
/-- One prelude statement: the bindings after it and the statements it keeps. -/
def preludeStatement (σ : Bindings) : Statement → Except String (Bindings × List Statement)
  | .assign (.variable n) v =>
    if let some (k, r) := referringTo σ [n] then reassigned k r
    else if creates v then .ok (σ, [.assign (.variable n) (value σ v)])
    else .ok ((n, value σ v) :: σ, [])
  -- A3.8 (#90): a prelude branch runs in Python, so its condition is static after
  -- binding; the arm it selects is bound like straight-line code.
  | .branch c a b => do if ← staticBranch (value σ c) then prelude σ a else prelude σ b
  | s@(.assign p _) =>
    if let some (k, r) := referringTo σ (placeTargets p) then reassigned k r
    else .ok (σ, [statement σ s])
  | s => .ok (σ, [statement σ s])
termination_by structural s => s
end

/-- Bind each outer parameter exactly once: an argument, or else its default. -/
def outer (args : Bindings) : List Parameter → Except String Bindings
  | [] => .ok []
  | p :: ps => do
    let rest ← outer args ps
    match p, args.lookup (parameterName p) with
    | _, some v => return (parameterName p, v) :: rest
    | .optional n d, none => return (n, d) :: rest
    | p, none => .error s!"outer parameter {parameterName p} is not bound"

private def checkArguments (declared : List Name) (args : Bindings) : Except String Unit := do
  unless (args.map (·.1)).Nodup do throw "an outer parameter is bound twice"
  if let some (n, _) := args.find? (!declared.contains ·.1) then
    throw s!"unknown outer parameter {n}"

/-- Names a procedure binds: its name, its parameters and what its body binds or writes. -/
def procedureBinds (f : Procedure) : List Name :=
  f.name :: (f.params.map parameterName ++ writtenList f.body)

/-- A consumed value is substituted at every use, so it must not create a
fresh dimension or tensor at each one. -/
private def checkCreating (σ : Bindings) : Except String Unit := do
  if let some (n, _) := σ.find? fun (_, v) => (valueNames v).any [`T.const, `T.dynamic, `T.empty].contains then
    throw s!"consumed value {n} contains T.const, T.dynamic or T.empty"

/-- A consumed value must mean the same at every use: no name it refers to may be
bound or written where it is substituted. -/
private def checkReferences (σ : Bindings) (binds : List Name) : Except String Unit := do
  if let some (n, v) := σ.find? fun (_, v) => (valueRefs v).any binds.contains then
    let r := ((valueRefs v).find? binds.contains).getD n
    throw s!"consumed value {n} refers to {r}, which the launch, a macro or the prim_func binds or writes"

private def checkCapture (σ : Bindings) (used : List Name) : Except String Unit := do
  if let some (n, _) := σ.find? (used.contains ·.1) then
    throw s!"bound name {n} is rebound, written or used as a buffer, callee or attribute base"

mutual
/-- Every prelude assignment must read only names already in scope: parameters,
layout helpers, enclosing macros (in a `prim_func` prelude), and earlier prelude
declarations or assignments (#823). Run after `prelude` so `reassigned` keeps
its diagnostic for forward references to later prelude declarations. -/
def checkPreludeDefined (defined : List Name) : List Statement → Except String (List Name)
  | [] => .ok defined
  | s :: rest => do checkPreludeDefined (← checkStatementDefined defined s) rest
termination_by structural l => l
/-- The names defined after one prelude statement. Without the branch taken, only
names both arms define are defined after a branch. -/
def checkStatementDefined (defined : List Name) : Statement → Except String (List Name)
  | .assign p v =>
    if let some r := (valueRefs v).find? fun n => sourceIdentifier n && !defined.contains n then
      let target := (placeTargets p).headD .anonymous
      .error s!"prelude assignment to {target} reads undefined name {r}"
    else .ok (placeTargets p ++ defined)
  | .branch c a b => do
    if let some r := (valueRefs c).find? fun n => sourceIdentifier n && !defined.contains n then
      throw s!"prelude branch condition reads undefined name {r}"
    let inA ← checkPreludeDefined defined a
    let inB ← checkPreludeDefined defined b
    return inA.filter inB.contains
  | _ => .ok defined
termination_by structural s => s
end

/-- Python integer builtins admitted in static host preludes (`#2804` K27.1 `DC:20`). -/
def preludeBuiltins : List Name := [`max, `min]

/-- Refuse shadowing a prelude builtin (`max`/`min`) by a parameter, layout name, macro, or any
written target across preludes, macros, and launch bodies so `evalStatic` can never apply a
builtin to a shadowed name (`#3026` B1, B3). -/
private def checkNoBuiltinShadow (names : List Name) : Except String Unit := do
  if let some n := names.find? preludeBuiltins.contains then
    throw s!"prelude builtin {n} may not be shadowed by a parameter, layout, macro or written target"

/-- The statements before the first launch. -/
def preludeOf : List Statement → List Statement
  | [] => []
  | .kernel .. :: _ => []
  | s :: ss => s :: preludeOf ss

end Params

open Params in
/-- Bind the outer parameters of a factory, or the non-tensor parameters of a
direct JIT kernel, to the given values, and substitute the straight-line static
prelude. Tensor parameters, `T.const`/`T.dynamic` dimensions and `T.empty`
outputs remain names of the bound program. -/
def Program.bind (p : Program) (args : Bindings) : Except String Program := do
  match p.definition with
  | .factory f macros prim ret =>
    checkArguments (f.params.map parameterName) args
    let start := preludeOf prim.body
    checkNoBuiltinShadow (f.params.map parameterName ++ p.layouts.map (·.name) ++
      macros.map (·.name) ++ writtenList f.body ++
      macros.flatMap (fun m => m.params.map parameterName ++ writtenList m.body) ++
      prim.params.map parameterName ++ writtenList prim.body)
    let (σ, kept) ← prelude (← outer args f.params) f.body
    -- The prim_func's own static prelude extends the bindings for its launch only.
    let (σ', primKept) ← prelude σ start
    let launch := prim.body.drop start.length
    checkCapture σ (statementsNames kept ++ macros.flatMap procedureNames ++
      procedureNames { prim with body := [] })
    checkCapture σ' (statementsNames primKept ++ statementsNames launch)
    checkCreating σ'
    -- Kept declarations of the same prelude are the names' own declarations, not captures.
    checkReferences σ (macros.flatMap procedureBinds ++ procedureBinds { prim with body := primKept })
    checkReferences σ' (writtenList launch)
    let factoryDefined ← checkPreludeDefined (preludeBuiltins ++ f.params.map parameterName ++ p.layouts.map (·.name)) f.body
    let _ ← checkPreludeDefined (factoryDefined ++ prim.params.map parameterName) start
    let substMacro (m : Procedure) : Procedure := { m with body := statements σ m.body }
    let prim' := { prim with params := prim.params.map (parameter σ), body := primKept ++ statements σ' launch }
    return { p with definition := .factory { f with params := [], body := kept } (macros.map substMacro) prim' ret }
  | .direct f =>
    let annotated := (preludeOf f.body).filterMap fun | .annotate n .. => some n | _ => none
    let isTensor : Parameter → Bool
      | .tensor .. | .scalar .. => true
      | q => annotated.contains (parameterName q)
    let scalars := f.params.filter (!isTensor ·)
    checkArguments (scalars.map parameterName) args
    let start := preludeOf f.body
    checkNoBuiltinShadow (f.params.map parameterName ++ p.layouts.map (·.name) ++ writtenList f.body)
    let σ₀ ← outer args scalars
    let (σ, kept) ← prelude σ₀ start
    let rest := f.body.drop start.length
    let tensors := f.params.filter isTensor
    checkCapture σ (statementsNames kept ++ procedureNames { f with params := tensors, body := rest })
    checkCreating σ
    -- Arguments and defaults may not name the kernel or a tensor parameter (#806); a prelude
    -- alias such as `k = X` keeps its meaning, as in a factory's prim_func prelude.
    checkReferences σ₀ (f.name :: tensors.map parameterName)
    checkReferences σ (writtenList rest)
    let _ ← checkPreludeDefined (preludeBuiltins ++ f.params.map parameterName ++ p.layouts.map (·.name)) start
    let f' := { f with params := tensors.map (parameter σ), body := kept ++ statements σ rest }
    return { p with definition := .direct f' }

/-- The six admitted dtype values. -/
inductive DType where
  | float16 | float32 | bfloat16 | int32 | int64 | bool
  deriving Repr, DecidableEq, BEq

/-- One tensor dimension: a literal or bound value, a symbolic dimension, or
`+`, `*`, `//` or ceiling division with a symbolic operand (#1297). -/
inductive Dim where
  | static (n : Nat)
  | dynamic (name : Name)
  | add (a b : Dim)
  | mul (a b : Dim)
  | floorDiv (a b : Dim)
  | ceilDiv (a b : Dim)
  deriving Repr, DecidableEq, BEq

structure TensorSig where
  name : Name
  shape : List Dim
  dtype : DType
  deriving Repr, DecidableEq, BEq

structure Signature where
  /-- The `prim_func` of a factory, or the direct JIT function. -/
  entry : Name
  /-- Source names of `T.const`/`T.dynamic` dimensions with their dtype, in order. -/
  dims : List (Name × DType)
  /-- Tensor parameters in parameter order. -/
  params : List TensorSig
  /-- Tensors created by `T.empty` in the prelude, in order. -/
  created : List TensorSig
  deriving Repr, DecidableEq, BEq

namespace Params

def dtypeNamed : String → Except String DType
  | "float16" => .ok .float16 | "float32" => .ok .float32 | "bfloat16" => .ok .bfloat16
  | "int32" => .ok .int32 | "int64" => .ok .int64 | "bool" => .ok .bool
  | s => .error s!"unsupported dtype {s}"

def dtypeOf : Value → Except String DType
  | .ident (.str `T s) | .string s => dtypeNamed s
  | _ => .error "dtype must be a bound dtype value"

/-- One operator of a dimension expression. Static operands are evaluated with
the int32 scalar evaluator's guard (`signed int32 overflow`, `integer division
by zero`); a symbolic operand keeps the expression symbolic. -/
def arith (op : Nat → Nat → Nat) (symbolic : Dim → Dim → Dim) (division : Bool) (a b : Dim) :
    Except String Dim := do
  if division && b == .static 0 then throw "integer division by zero"
  for d in [a, b] do
    if let .static n := d then unless n < 2^31 do throw "signed int32 overflow"
  match a, b with
  | .static x, .static y =>
    unless op x y < 2^31 do throw "signed int32 overflow"
    return .static (op x y)
  | _, _ => return symbolic a b

def ceilDiv (x y : Nat) : Nat := (x + y - 1) / y

/-- A shape entry: a literal, a declared dimension, or `+`, `*`, `//`,
`T.ceildiv` over them. `math.ceil(a / b)` is ceiling division of static
operands, equal to Python's `math.ceil` of the float quotient for int32
operands (#1297). -/
def dim (dims : List (Name × DType)) : Value → Except String Dim
  | .integer n => .ok (.static n)
  | .ident n => if (dims.lookup n).isSome then .ok (.dynamic n) else .error s!"dimension {n} is not bound"
  | .binary .add x y => do arith (· + ·) .add false (← dim dims x) (← dim dims y)
  | .binary .mul x y => do arith (· * ·) .mul false (← dim dims x) (← dim dims y)
  | .binary .floorDiv x y => do arith (· / ·) .floorDiv true (← dim dims x) (← dim dims y)
  | .call `T.ceildiv [.pos x, .pos y] => do
    let a ← dim dims x
    let b ← dim dims y
    -- The pinned TVM `ceildiv` folds `floordiv(a + b - 1, b)` in int32 and wraps.
    if let (.static m, .static n) := (a, b) then
      unless m + n - 1 < 2^31 do throw "signed int32 overflow"
    arith ceilDiv .ceilDiv true a b
  | .call `math.ceil [.pos (.binary .div x y)] => do
    match ← dim dims x, ← dim dims y with
    | a@(.static _), b@(.static _) => arith ceilDiv .ceilDiv true a b
    | _, _ => throw "math.ceil needs static operands"
  | _ => .error "a dimension expression admits only +, *, //, T.ceildiv and math.ceil(a / b)"

def shapeDims (dims : List (Name × DType)) : List Value → Except String (List Dim)
  | [] => .ok []
  | v :: vs => return (← dim dims v) :: (← shapeDims dims vs)

def shape (dims : List (Name × DType)) : Value → Except String (List Dim)
  | .list vs | .tuple vs => shapeDims dims vs
  | _ => .error "a tensor shape must be a list or tuple"

/-- As the pinned Python: split at commas if there is one, else at whitespace
runs if there is a space, else one name. -/
def declaredCount (spec : List Char) : Nat :=
  if spec.contains ',' then spec.count ',' + 1
  else if spec.contains ' ' then runs spec false + 1 else 1
where
  runs : List Char → Bool → Nat
    | [], _ => 0
    | c :: cs, inRun => if c.isWhitespace then (if inRun then 0 else 1) + runs cs true else runs cs false

/-- The dimensions declared by `T.const("M, N")` or `T.dynamic("m", dtype=…)`. -/
def declaration (binders : List Name) : List Argument → Except String (List (Name × DType))
  | [.pos (.string spec)] => declared spec .int32
  | [.pos (.string spec), .keyword `dtype d] => do declared spec (← dtypeOf d)
  | _ => .error "a symbolic dimension needs a literal name string and an optional dtype"
where
  declared (spec : String) (d : DType) : Except String (List (Name × DType)) :=
    if declaredCount spec.toList == binders.length then .ok (binders.map (·, d))
    else .error "the number of declared dimensions differs from the number of binders"

structure Prelude where
  dims : List (Name × DType) := []
  annotations : List (Name × Value × Value) := []
  created : List (Name × Value × Value) := []

def readPrelude (acc : Prelude) : List Statement → Except String Prelude
  | [] => .ok acc
  | .assign (.unpack ns) (.call c args) :: rest =>
    if c == `T.const || c == `T.dynamic then do
      readPrelude { acc with dims := acc.dims ++ (← declaration ns args) } rest
    else .error "the prelude has an unbound static assignment; bind the program first"
  | .assign (.variable n) (.call c args) :: rest =>
    if c == `T.const || c == `T.dynamic then do
      readPrelude { acc with dims := acc.dims ++ (← declaration [n] args) } rest
    else if c == `T.empty then match args with
      | [.pos s, .pos d] => readPrelude { acc with created := acc.created ++ [(n, s, d)] } rest
      | _ => .error "T.empty needs a shape and a dtype"
    else .error "the prelude has an unbound static assignment; bind the program first"
  | .annotate n s d :: rest => readPrelude { acc with annotations := acc.annotations ++ [(n, s, d)] } rest
  | .assertStatic .. :: rest => readPrelude acc rest
  | _ :: _ => .error "the prelude has an unbound static assignment; bind the program first"

def tensor (dims : List (Name × DType)) (n : Name) (s d : Value) : Except String TensorSig :=
  return ⟨n, ← shape dims s, ← dtypeOf d⟩

def tensors (dims : List (Name × DType)) : List (Name × Value × Value) → Except String (List TensorSig)
  | [] => .ok []
  | (n, s, d) :: ts => return (← tensor dims n s d) :: (← tensors dims ts)

/-- `T.Tensor(n, dtype)` with a scalar shape means `(n,)`, as in the pinned
`TensorProxy.__call__` (the `fusedmoe` roots use it). `T.empty` differs and keeps its form. -/
def annotatedShape : Value → Value
  | s@(.list _) | s@(.tuple _) => s
  | s => .tuple [s]

def parameterTensors (dims : List (Name × DType)) (annotations : List (Name × Value × Value)) :
    List Parameter → Except String (List TensorSig)
  | [] => .ok []
  | .tensor n s d :: ps => return (← tensor dims n (annotatedShape s) d) :: (← parameterTensors dims annotations ps)
  | .required n :: ps => match annotations.lookup n with
    | some (s, d) => return (← tensor dims n (annotatedShape s) d) :: (← parameterTensors dims annotations ps)
    | none => .error s!"outer parameter {n} is not bound"
  | .optional n _ :: _ => .error s!"outer parameter {n} is not bound"
  | .scalar n d :: ps => do
    unless n == `rank do throw s!"unsupported scalar parameter {n}"
    match ← dtypeOf d with
    | .int32 => parameterTensors dims annotations ps
    | _ => throw s!"unsupported scalar parameter dtype for {n}"

end Params

open Params in
/-- The kernel signature of a bound program: its entry, symbolic dimensions,
tensor parameters and `T.empty` outputs. An unbound outer parameter or
prelude name is an error. -/
def Program.signature (p : Program) : Except String Signature := do
  let (entry, params, start) ← match p.definition with
    | .factory f _ prim _ =>
      unless f.params.isEmpty do throw "outer parameters must be bound first"
      pure (prim.name, prim.params, f.body ++ preludeOf prim.body)
    | .direct f => pure (f.name, f.params, preludeOf f.body)
  let pre ← readPrelude {} start
  unless (pre.dims.map (·.1)).Nodup do throw "a symbolic dimension is declared twice"
  return ⟨entry, pre.dims, ← parameterTensors pre.dims pre.annotations params,
    ← tensors pre.dims pre.created⟩

end VeriTile.TileLang
