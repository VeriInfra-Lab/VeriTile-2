import VeriTile.TileLang.DSL.Accepted

/-! A3.2 (#84): outer parameters and the kernel signature.

`Program.bind` gives the outer parameters of a quoted source Lean values. Its
argument list may contain Lean variables, so `fun num_stages => p.bind
[(`num_stages, .integer num_stages)]` is a term in which `num_stages` stays free.
Binding also substitutes the straight-line static assignments of the prelude.
Static branches and macro expansion belong to #90 (coordinator decision Q3).

`Program.signature` reads the tensor parameters of the bound `prim_func` or
direct JIT kernel, the symbolic dimensions declared by `T.const` or `T.dynamic`,
and the tensors created by `T.empty`.

Both functions are structural, so they reduce by `rfl` when the bound values
contain free variables. Neither checks admission; `Program.accepted` is a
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

def parameterNames : Parameter → List Name
  | .required n | .optional n _ => [n]
  | .tensor n s d => n :: valueNames s ++ valueNames d

def procedureNames (f : Procedure) : List Name :=
  f.name :: (f.params.flatMap parameterNames ++ statementsNames f.body)

private def parameterName : Parameter → Name
  | .required n | .optional n _ | .tensor n .. => n

/-- `T.empty`, `T.const` and `T.dynamic` create a tensor or symbolic dimensions; their names stay. -/
def creates : Value → Bool
  | .call `T.empty _ | .call `T.const _ | .call `T.dynamic _ => true
  | _ => false

/-- Consume straight-line prelude assignments into the bindings and keep the
statements that declare tensors, dimensions or assertions, substituted. -/
def prelude (σ : Bindings) : List Statement → Except String (Bindings × List Statement)
  | [] => .ok (σ, [])
  | .assign (.variable n) v :: rest =>
    if creates v then do
      let (σ', kept) ← prelude σ rest
      return (σ', .assign (.variable n) (value σ v) :: kept)
    else prelude ((n, value σ v) :: σ) rest
  | .branch .. :: _ => .error "static branches are specialized by #90"
  | s :: rest => do
    let (σ', kept) ← prelude σ rest
    return (σ', statement σ s :: kept)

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

private def checkCapture (σ : Bindings) (used : List Name) : Except String Unit := do
  if let some (n, _) := σ.find? (used.contains ·.1) then
    throw s!"bound name {n} is rebound, written or used as a buffer, callee or attribute base"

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
    let (σ, kept) ← prelude (← outer args f.params) f.body
    -- The prim_func's own static prelude extends the bindings for its launch only.
    let start := preludeOf prim.body
    let (σ', primKept) ← prelude σ start
    let launch := prim.body.drop start.length
    checkCapture σ (statementsNames kept ++ macros.flatMap procedureNames ++
      procedureNames { prim with body := [] })
    checkCapture σ' (statementsNames primKept ++ statementsNames launch)
    let substMacro (m : Procedure) : Procedure := { m with body := statements σ m.body }
    let prim' := { prim with params := prim.params.map (parameter σ), body := primKept ++ statements σ' launch }
    return { p with definition := .factory { f with params := [], body := kept } (macros.map substMacro) prim' ret }
  | .direct f =>
    let annotated := (preludeOf f.body).filterMap fun | .annotate n .. => some n | _ => none
    let isTensor : Parameter → Bool
      | .tensor .. => true
      | q => annotated.contains (parameterName q)
    let scalars := f.params.filter (!isTensor ·)
    checkArguments (scalars.map parameterName) args
    let start := preludeOf f.body
    let (σ, kept) ← prelude (← outer args scalars) start
    let rest := f.body.drop start.length
    let tensors := f.params.filter isTensor
    checkCapture σ (statementsNames kept ++ procedureNames { f with params := tensors, body := rest })
    let f' := { f with params := tensors.map (parameter σ), body := kept ++ statements σ rest }
    return { p with definition := .direct f' }

/-- The six admitted dtype values. -/
inductive DType where
  | float16 | float32 | bfloat16 | int32 | int64 | bool
  deriving Repr, DecidableEq, BEq

/-- One tensor dimension: a literal or bound value, or a symbolic dimension. -/
inductive Dim where
  | static (n : Nat)
  | dynamic (name : Name)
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

def dim (dims : List (Name × DType)) : Value → Except String Dim
  | .integer n => .ok (.static n)
  | .ident n => if (dims.lookup n).isSome then .ok (.dynamic n) else .error s!"dimension {n} is not bound"
  | _ => .error "a dimension expression requires #86"

def shapeDims (dims : List (Name × DType)) : List Value → Except String (List Dim)
  | [] => .ok []
  | v :: vs => return (← dim dims v) :: (← shapeDims dims vs)

def shape (dims : List (Name × DType)) : Value → Except String (List Dim)
  | .list vs | .tuple vs => shapeDims dims vs
  | _ => .error "a tensor shape must be a list or tuple"

/-- Python splits the declaration string at commas, or else at whitespace runs. -/
def declaredCount (spec : List Char) : Nat :=
  if spec.contains ',' then spec.count ',' + 1 else runs spec false + 1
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

def parameterTensors (dims : List (Name × DType)) (annotations : List (Name × Value × Value)) :
    List Parameter → Except String (List TensorSig)
  | [] => .ok []
  | .tensor n s d :: ps => return (← tensor dims n s d) :: (← parameterTensors dims annotations ps)
  | .required n :: ps => match annotations.lookup n with
    | some (s, d) => return (← tensor dims n s d) :: (← parameterTensors dims annotations ps)
    | none => .error s!"outer parameter {n} is not bound"
  | .optional n _ :: _ => .error s!"outer parameter {n} is not bound"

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
