import VeriTile.TileLang.DSL.Params

/-! A3.8 (#90): `T.macro` inlining and the static branches of the launch body.

`Program.expand` takes a bound program (`Program.bind`) and returns the same program with
every `@T.macro` call inlined and every launch-body branch whose condition is a closed
Python value replaced by the arm it selects. It fails closed: a call or branch whose
inlined or specialized form might mean something else than the pinned frontend's
reading is an error, never a guess.

**Macros.** At tile-ai/tilelang@35850c06 a macro call runs the macro's Python body in a
fresh name scope (`tilelang/language/eager/builder.py` L288–315). An argument that is a
TIR expression or a Python number is bound once at the call (`macro_arg`, L917–945, via
`bind`); a buffer or a buffer region is passed as it is. Inlining substitutes the
arguments for the parameters, which agrees with that reading under these checks:

- every argument is *stable*: a name, a literal, or a tuple, list, arithmetic or
  conditional over stable values, or a buffer region (at least one slice) with stable
  bounds. A load `A[i, j]` or a call is an error: the pin evaluates it once at the call;
- no argument mentions a `T.alloc_var` of the caller, whose reads are loads;
- the body does not rebind a parameter, and a parameter whose argument is not a name is
  not used as a buffer, callee or attribute base;
- the names a macro rebinds (its locals) occur in no other macro and not in the
  `prim_func`, so inlined locals capture nothing and nothing captures them;
- the names a macro reads but does not bind are not bound or written by its caller;
- `return` is at most the last statement of a macro body. This is a conservative
  refusal: the pin rejects a return inside device control flow (L859–875) but accepts one
  inside a static `if` (`ret` L861–863, `ctx_if` L450–457, `eager/ast.py` L354–366). A
  returned value is assigned where the call stood, and dropped for a call statement. A macro call nested inside an expression is an error.

**Static branches.** A launch-body `if` whose condition is a TIR expression is a device
branch; a condition that is a Python value selects an arm when the body is traced
(`ctx_if`/`ctx_then`/`ctx_else`, L450–473). After binding, a condition that mentions no
name is a Python value and selects its arm (`Params.evalStatic`). A condition that
mentions a name is kept as a device branch, unless that name may hold a Python value:
the pin keeps `x = 3` in the launch body as a Python `int` (`bind`, L686–689; an int32
`IntImm` too, L690–691), so a
condition reading a name that a launch-body assignment may bind to a closed value, or
an attribute such as `X.shape`, is an error.

Not covered: TileScale mode, macro calls in a `prim_func` prelude (admission rejects
them) and Python truthiness of a TIR constant. Statements unsigned (`sign-off`
ticket). -/
namespace VeriTile.TileLang
open Lean

namespace Macro

open Params

/-- Unsigned. Rename names as Python locals: every identifier, attribute base, buffer
and binder that `ρ` maps. Callees stay. -/
def renameName (ρ : Name → Option Name) : Name → Name
  | n@(.str .anonymous _) => (ρ n).getD n
  | n@(.str (.str .anonymous b) f) => ((ρ (.mkSimple b)).map (.str · f)).getD n
  | n => n

mutual
def renameValue (ρ : Name → Option Name) : Value → Value
  | .ident n => .ident (renameName ρ n)
  | .tuple xs => .tuple (renameValues ρ xs)
  | .list xs => .list (renameValues ρ xs)
  | .index b cs => .index (renameName ρ b) (renameIndices ρ cs)
  | .neg x => .neg (renameValue ρ x)
  | .not x => .not (renameValue ρ x)
  | .binary op x y => .binary op (renameValue ρ x) (renameValue ρ y)
  | .conditional a b c => .conditional (renameValue ρ a) (renameValue ρ b) (renameValue ρ c)
  | .call c args => .call c (renameArguments ρ args)
  | .layout s cs m => .layout (renameValue ρ s) (cs.map (renameName ρ)) (renameValue ρ m)
  | .layoutMap b l => .layoutMap (renameName ρ b) (renameValue ρ l)
  | v@(.integer _) | v@(.decimal _) | v@(.string _) | v@(.boolean _) => v
def renameValues (ρ : Name → Option Name) : List Value → List Value
  | [] => []
  | x :: xs => renameValue ρ x :: renameValues ρ xs
def renameArguments (ρ : Name → Option Name) : List Argument → List Argument
  | [] => []
  | .pos v :: as => .pos (renameValue ρ v) :: renameArguments ρ as
  | .keyword k v :: as => .keyword k (renameValue ρ v) :: renameArguments ρ as
def renameIndices (ρ : Name → Option Name) : List Index → List Index
  | [] => []
  | .atIndex v :: is => .atIndex (renameValue ρ v) :: renameIndices ρ is
  | .slice a b :: is => .slice (renameOptional ρ a) (renameOptional ρ b) :: renameIndices ρ is
def renameOptional (ρ : Name → Option Name) : Option Value → Option Value
  | none => none
  | some v => some (renameValue ρ v)
end

def renamePlace (ρ : Name → Option Name) : Place → Place
  | .variable n => .variable (renameName ρ n)
  | .index b cs => .index (renameName ρ b) (renameIndices ρ cs)
  | .unpack ns => .unpack (ns.map (renameName ρ))

mutual
def renameStatement (ρ : Name → Option Name) : Statement → Statement
  | .assign p v => .assign (renamePlace ρ p) (renameValue ρ v)
  | .annotate n s d => .annotate (renameName ρ n) (renameValue ρ s) (renameValue ρ d)
  | .update p op v => .update (renamePlace ρ p) op (renameValue ρ v)
  | .invoke c args => .invoke c (renameArguments ρ args)
  | .ret v => .ret (renameValue ρ v)
  | .branch c a b => .branch (renameValue ρ c) (renameStatements ρ a) (renameStatements ρ b)
  | .loop bs it args body =>
    .loop (bs.map (renameName ρ)) it (renameArguments ρ args) (renameStatements ρ body)
  | .kernel grid bs body =>
    .kernel (renameArguments ρ grid) (bs.map (renameName ρ)) (renameStatements ρ body)
  | .role n body => .role (renameValue ρ n) (renameStatements ρ body)
  | .assertStatic c m => .assertStatic (renameValue ρ c) m
  | .whileLoop c body => .whileLoop (renameValue ρ c) (renameStatements ρ body)
  | .breakLoop => .breakLoop
  | .continueLoop => .continueLoop
def renameStatements (ρ : Name → Option Name) : List Statement → List Statement
  | [] => []
  | s :: ss => renameStatement ρ s :: renameStatements ρ ss
end

def placeRefs : Place → List Name
  | .index _ cs => indicesRefs cs
  | _ => []

mutual
/-- Unsigned. Every name a statement mentions: targets, binders, callees, buffers and
the names its values refer to. -/
def stmtRefs : Statement → List Name
  | .assign p v | .update p _ v => placeNames p ++ placeRefs p ++ valueRefs v
  | .annotate n s d => n :: valueRefs s ++ valueRefs d
  | .invoke c args => c :: argumentsRefs args
  | .ret v | .assertStatic v _ => valueRefs v
  | .branch c a b => valueRefs c ++ stmtsRefs a ++ stmtsRefs b
  | .loop bs it args body => bs ++ it :: argumentsRefs args ++ stmtsRefs body
  | .kernel grid bs body => bs ++ argumentsRefs grid ++ stmtsRefs body
  | .role n body | .whileLoop n body => valueRefs n ++ stmtsRefs body
  | .breakLoop | .continueLoop => []
def stmtsRefs : List Statement → List Name
  | [] => []
  | s :: ss => stmtRefs s ++ stmtsRefs ss
end

mutual
/-- Unsigned. The names a statement binds as Python locals: assignment and unpacking
targets, annotations, loop and launch binders and layout-lambda coordinates. An
element write `x[i] = …` binds nothing. -/
def rebinds : Statement → List Name
  | .assign p v | .update p _ v =>
    (match p with | .variable n => [n] | .unpack ns => ns | .index .. => []) ++
      placeCoords p ++ valueCoords v
  | .annotate n s d => n :: valueCoords s ++ valueCoords d
  | .branch c a b => valueCoords c ++ rebindsList a ++ rebindsList b
  | .loop bs _ args body | .kernel args bs body => bs ++ argumentsCoords args ++ rebindsList body
  | .role n body | .whileLoop n body => valueCoords n ++ rebindsList body
  | .invoke _ args => argumentsCoords args
  | .ret v | .assertStatic v _ => valueCoords v
  | .breakLoop | .continueLoop => []
def rebindsList : List Statement → List Name
  | [] => []
  | s :: ss => rebinds s ++ rebindsList ss
end

mutual
/-- Unsigned. Whether `p` holds for a statement or a statement nested in it. -/
def anyNested (p : Statement → Bool) : Statement → Bool
  | s@(.branch _ a b) => p s || anyNestedList p a || anyNestedList p b
  | s@(.loop _ _ _ body) | s@(.kernel _ _ body) | s@(.role _ body) | s@(.whileLoop _ body) =>
    p s || anyNestedList p body
  | s => p s
def anyNestedList (p : Statement → Bool) : List Statement → Bool
  | [] => false
  | s :: ss => anyNested p s || anyNestedList p ss
end

mutual
/-- Unsigned. A macro argument that the pinned frontend binds to the value the
substituted expression has at every use: see the module docstring. -/
def stable : Value → Bool
  | .ident _ | .integer _ | .decimal _ | .boolean _ | .string _ => true
  | .tuple xs | .list xs => stableAll xs
  | .neg x | .not x => stable x
  | .binary _ x y => stable x && stable y
  | .conditional a b c => stable a && stable b && stable c
  | .index _ cs => cs.any (fun | .slice .. => true | _ => false) && stableIndices cs
  | _ => false
def stableAll : List Value → Bool
  | [] => true
  | x :: xs => stable x && stableAll xs
def stableIndices : List Index → Bool
  | [] => true
  | .atIndex x :: is => stable x && stableIndices is
  | .slice a b :: is => stableOptional a && stableOptional b && stableIndices is
def stableOptional : Option Value → Bool
  | none => true
  | some x => stable x
end

/-- The caller a macro call is inlined into: its parameters, its whole body and its
`T.alloc_var` names. -/
structure Caller where
  params : List Name
  body : List Statement
  allocVars : List Name

private def Caller.binds (c : Caller) : List Name := c.params ++ writtenList c.body

private def paramName : Parameter → Name
  | .required n | .optional n _ | .tensor n .. | .scalar n _ => n

/-- Instantiate macro `m` at a call with positional `args` in `caller`: the
statements, and the returned value if the body ends in `return`. -/
def instantiate (caller : Caller) (m : Procedure) (args : List Argument) :
    Except String (List Statement × Option Value) := do
  let ps := m.params.map paramName
  let some vs := args.mapM (fun | .pos v => some v | .keyword .. => none)
    | throw s!"macro {m.name} takes positional arguments only"
  unless vs.length == ps.length do throw s!"macro {m.name} takes {ps.length} arguments"
  let pairs := ps.zip vs
  if let some v := vs.find? (!stable ·) then
    throw s!"macro {m.name}: argument {repr v} is not a name, literal, region or arithmetic over them; the pin binds it once at the call"
  if let some r := (valuesRefs vs).find? caller.allocVars.contains then
    throw s!"macro {m.name}: argument mentions T.alloc_var {r}, whose reads are loads"
  let locals := rebindsList m.body
  if let some p := ps.find? locals.contains then throw s!"macro {m.name} rebinds its parameter {p}"
  let used := statementsNames m.body
  if let some (p, _) := pairs.find? fun (p, v) => (match v with | .ident _ => false | _ => true) && used.contains p then
    throw s!"macro {m.name}: parameter {p} is a buffer, callee or attribute base, so its argument must be a name"
  let binds := caller.binds
  if let some r := (stmtsRefs m.body).find? fun n => !ps.contains n && !locals.contains n && binds.contains n then
    throw s!"macro {m.name} reads {r}, which its caller binds or writes"
  let ρ : Name → Option Name := fun n => pairs.findSome? fun
    | (p, .ident a) => if p == n then some a else none
    | _ => none
  let σ : Bindings := pairs.filter fun | (_, .ident _) => false | _ => true
  let body := statements σ (renameStatements ρ m.body)
  let (stmts, ret) := match body.getLast? with
    | some (.ret v) => (body.dropLast, some v)
    | _ => (body, none)
  if stmts.any (anyNested fun | .ret _ => true | _ => false) then
    throw s!"macro {m.name} returns before its last statement; a return there is refused here (the pin rejects one inside device control flow)"
  return (stmts, ret)

mutual
/-- Inline every macro call statement and every `x = m(…)` of a statement list. -/
def inlineStatement (ms : List Procedure) (caller : Caller) : Statement → Except String (List Statement)
  | .invoke c args => match ms.find? (·.name == c) with
    | some m => return (← instantiate caller m args).1
    | none => return [.invoke c args]
  | .assign p (.call c args) => match ms.find? (·.name == c) with
    | some m => do
      let (stmts, some v) ← instantiate caller m args | throw s!"macro {c} returns no value"
      return stmts ++ [.assign p v]
    | none => return [.assign p (.call c args)]
  | .branch c a b => return [.branch c (← inlineStatements ms caller a) (← inlineStatements ms caller b)]
  | .loop bs it args body => return [.loop bs it args (← inlineStatements ms caller body)]
  | .kernel grid bs body => return [.kernel grid bs (← inlineStatements ms caller body)]
  | .role n body => return [.role n (← inlineStatements ms caller body)]
  | .whileLoop c body => return [.whileLoop c (← inlineStatements ms caller body)]
  | s => return [s]
def inlineStatements (ms : List Procedure) (caller : Caller) : List Statement → Except String (List Statement)
  | [] => return []
  | s :: ss => return (← inlineStatement ms caller s) ++ (← inlineStatements ms caller ss)
end

/-- Inline the earlier macros `ms` into `body`; a macro name left over is a call
nested inside an expression. -/
def inlineBody (ms : List Procedure) (caller : Caller) (body : List Statement) :
    Except String (List Statement) := do
  let out ← inlineStatements ms caller body
  if let some m := ms.find? fun m => (stmtsRefs out).contains m.name then
    throw s!"macro {m.name} is called inside an expression; only `m(…)` and `x = m(…)` are inlined"
  return out

mutual
/-- The assignments of a statement and of the statements nested in it. -/
def assignments : Statement → List (List Name × Value)
  | .assign (.variable n) v | .update (.variable n) _ v => [([n], v)]
  | .assign (.unpack ns) v => [(ns, v)]
  | .branch _ a b => assignmentsList a ++ assignmentsList b
  | .loop _ _ _ body | .kernel _ _ body | .role _ body | .whileLoop _ body => assignmentsList body
  | _ => []
def assignmentsList : List Statement → List (List Name × Value)
  | [] => []
  | s :: ss => assignments s ++ assignmentsList ss
end

/-- Unsigned. Names a launch-body assignment may bind to a Python value: those
assigned a value whose source names are all such names (closed values included). -/
def pythonNames (body : List Statement) : List Name :=
  let assigns := assignmentsList body
  (List.range (assigns.length + 1)).foldl (fun acc _ => assigns.foldl (fun acc (ns, v) =>
    -- An allocation binds a buffer, never a Python value.
    let alloc := match v with | .call c _ => c.toString.startsWith "T.alloc_" | _ => false
    if !alloc && (valueRefs v).all fun r => acc.contains r || !sourceIdentifier r then
      acc ++ ns.filter (!acc.contains ·) else acc) acc) []

mutual
/-- Unsigned. Replace each branch with a closed condition by the arm it selects. -/
def specialize (py : List Name) : Statement → Except String (List Statement)
  | .branch c a b => do
    let refs := valueRefs c
    if refs.isEmpty then
      if ← staticBranch c then specializeAll py a else specializeAll py b
    else
      if let some r := refs.find? fun r => py.contains r || attributeBase r != [] then
        throw s!"branch condition reads {r}, which may be a Python value; it is not decided statically"
      return [.branch c (← specializeAll py a) (← specializeAll py b)]
  | .loop bs it args body => return [.loop bs it args (← specializeAll py body)]
  | .kernel grid bs body => return [.kernel grid bs (← specializeAll py body)]
  | .role n body => return [.role n (← specializeAll py body)]
  | .whileLoop c body => return [.whileLoop c (← specializeAll py body)]
  | s => return [s]
def specializeAll (py : List Name) : List Statement → Except String (List Statement)
  | [] => return []
  | s :: ss => return (← specialize py s) ++ (← specializeAll py ss)
end

end Macro

open Macro in
/-- Unsigned. A3.8 (#90): inline the `@T.macro` calls of a bound TileLang program and
replace each launch-body branch with a closed Python condition by the arm it selects.
The result has no macro. The program must be admitted and bound (`Program.bind`;
`Program.signature` must succeed). -/
def Program.expand (p : Program) : Except String Program := do
  unless p.mode == .tileLang && p.accepted do throw "program outside the admitted TileLang syntax"
  let _ ← p.signature
  -- Top level only: admission puts `T.alloc_var` nowhere else (`topAllocationOK`, #85 Q2 (a′)).
  let allocVars (body : List Statement) := body.flatMap fun
    | .kernel _ _ b => b.filterMap fun | .assign (.variable n) (.call `T.alloc_var _) => some n | _ => none
    | _ => []
  let procNames (f : Procedure) := f.params.map paramName ++ stmtsRefs f.body
  let launch (f : Procedure) (ms : List Procedure) : Except String Procedure := do
    let caller : Caller := ⟨f.params.map paramName, f.body, allocVars f.body⟩
    let body ← inlineBody ms caller f.body
    let py := pythonNames (body.flatMap fun | .kernel _ _ b => b | _ => [])
    return { f with body := ← specializeAll py body }
  match p.definition with
  | .direct f => return { p with definition := .direct (← launch f []) }
  | .factory f macros prim ret =>
    let mut done : List Procedure := []
    for m in macros do
      let others := (prim :: macros.filter (·.name != m.name)).flatMap procNames
      if let some n := (rebindsList m.body).find? others.contains then
        throw s!"macro {m.name} binds {n}, a name of the prim_func or of another macro"
      let caller : Caller := ⟨m.params.map paramName, m.body, []⟩
      done := done ++ [{ m with body := ← inlineBody done caller m.body }]
    return { p with definition := .factory f [] (← launch prim done) ret }

end VeriTile.TileLang
