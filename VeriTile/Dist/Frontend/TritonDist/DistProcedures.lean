import VeriTile.Dist.Frontend.TritonDist.LaneSource
import VeriTile.Dist.Frontend.TritonDist.CheckedLaneScope
import VeriTile.Dist.Frontend.TritonExt.Profiler
import VeriTile.Dist.Frontend.TritonDist.TypedPointers
import VeriTile.Dist.Frontend.TritonExt.PointerElementAlias

/-! Lexical bindings of pasted, effectful distributed procedures. A binding
specifies the callee's ABI, constexpr defaults and whether each lane invokes
its source. The default adapter permits a synthetic lane scope only for a single complete
root invocation (apart from pure leading constexpr declarations). The separate
explicit checked adapter is the signed ck(b) call-site reading (A14); a fragment
must establish the entry and exit conditions on its source paths before it can
obtain A14 handoffs. Actual explicit SIMT
regions in a source procedure still pass through the existing region checks.
Supported actuals are stable scalar/ordinary pointer names or
literals; a pointer parameter also takes a pointer plus a pure integer
offset, which is bound to a fresh alias just before the call (#1476 Q3 (a)).
The alias is a scalar binding: it reads no memory and issues no event.
The procedure has no explicit return or mutable formal.
Typed integer provenance and immutable leading constexprs are checked before
expansion. This is only a syntax adapter; the expanded caller still goes
through the ordinary typed frontend and all region/refusal checks. -/
namespace VeriTile.Dist.Frontend.TritonDist.DistProcedures
open Lean Elab Term Meta Parser VeriTile.Triton VeriTile.Triton.DSL
open scoped VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.SourceHelpers
open private lower validateLane constexprStmt from VeriTile.Dist.Frontend.TritonDist.LaneSource
open private branchCondition? arms replaceArms sourceNames assignedNames regionSyntax?
  checkedExitOption checkedExitReserved spellsCheckedExit
  reading3MarkerOption reading3Reserved spellsReading3
  from VeriTile.Dist.Frontend.TritonDist.Segments
open private bindings dtypeValue scalarTypeValue listValues stringValue rejectArgumentMutation
  rejectBodyMetadata from VeriTile.Triton.DSL.CallSignature
open private resolveDirectTypes from VeriTile.Dist.Frontend.TritonExt.PointerElementAlias
open private prepare containsProfiler from VeriTile.Dist.Frontend.TritonExt.Profiler

inductive DefaultValue where
  | nat (n : Nat)
  | bool (b : Bool)

structure Binding where
  source : SourceProcedure
  signature : CallSignature
  defaults : List (String × DefaultValue) := []
  /-- Each lane executes this source. The default adapter admits only a
  complete root; the explicit checked adapter also requires the signed
  ck(b) source-path evidence for a fragment. -/
  lane : Bool := Bool.false

private abbrev Statement := TSyntax `tritonStmt
private abbrev Operand := TSyntax `tritonExpr
private abbrev Argument := TSyntax `statementJitArgument
private abbrev Aliases := List (Name × SourceDType)
private structure Env where
  pointers : Aliases := []
  integers : List Name := []
  /-- Enclosing `range` loop indices; used only for offset-sum actuals. -/
  indices : List Name := []

private def integerType : ScalarType → Bool
  | .integer | .i32 | .i64 => Bool.true
  | _ => Bool.false

private def parseSource (raw : String) : TermElabM (Array Statement) := do
  let source ← match RawPython.normalize? (← getEnv) raw with
    | .ok (some source) => pure source
    | .ok none => match RawSourceText.normalize raw with
      | .ok text => pure text
      | .error msg => throwError "{msg}"
    | .error msg => throwError "{msg}"
  let env := Parser.parserExtension.activateScoped (← getEnv)
    `VeriTile.Dist.Frontend.TritonDist.LaneSource.PythonConditional
  let parsed ← match Parser.runParserCategory env `term ("triton {\n" ++ source ++ "\n}") with
    | .ok parsed => pure parsed
    | .error msg => throwError "{msg}"
  let `(triton { $body:tritonStmt* }) := parsed | throwError "complete distributed procedure body required"
  return body

private def simple (name : Name) : Bool :=
  name.isStr && name.getPrefix.isAnonymous && !(["tl","triton","True","False","None"].contains name.toString)

/-- A keyword argument's name (`mask=` of `tl.load`, `axis=`) is neither a
binding nor a use: only its value is source text. -/
private def keywordValue? (raw : Syntax) : Option Syntax :=
  match raw with
  | `(statementJitArgument| $_:ident = $v:tritonExpr) | `(tritonKwarg| $_:ident = $v:tritonExpr)
  | `(tritonMemKwarg| $_:ident = $v:tritonExpr) | `(tritonReduceKwarg| $_:ident = $v:tritonExpr) => some v.raw
  | _ => none

private partial def writes (raw : Syntax) : List Name :=
  if let some v := keywordValue? raw then writes v else
  if raw.isOfKind choiceKind then writes raw[0]! else
  let loop := if raw.getNumArgs > 1 && raw[0].isAtom && raw[1].isIdent &&
    ["for","tl.for"].contains raw[0].getAtomVal.trimAscii.toString then [raw[1].getId] else []
  let region := match regionSyntax? raw with
    | some (i,n,_) => [i.getId,n.getId]
    | none => []
  (assignedNames raw ++ loop ++ region ++ raw.getArgs.toList.flatMap writes).eraseDups

private def validateStored (proc : SourceProcedure) : TermElabM (Array Statement) := do
  let params := proc.parameters.map String.toName
  unless !params.isEmpty && params.all simple && params.eraseDups == params &&
    proc.constexpr.eraseDups == proc.constexpr && proc.constexpr.all proc.parameters.contains &&
    proc.materialized.isEmpty do throwError "distinct source parameters and constexpr subsets required"
  let body ← parseSource proc.source
  let tree := mkNullNode (body.map (·.raw))
  unless !(tree.find? fun n => n.isAtom && n.getAtomVal.contains '$').isSome do
    throwError "Lean expressions cannot occur in a distributed source procedure"
  rejectBodyMetadata tree
  if (tree.find? fun raw => match (⟨raw⟩ : Statement) with
      | `(tritonStmt| return $_:tritonExpr,*) => Bool.true
      | _ => Bool.false).isSome then
    throwError "distributed source procedure requires an implicit return"
  rejectArgumentMutation params tree
  if (writes tree).any params.contains then throwError "distributed procedure cannot rebind a parameter"
  return body

/-- Source storage only; every actual call still undergoes ABI, scope,
closure and final typed-body checks. The pasted spelling is retained. -/
scoped syntax (name := distSource) "with_dist_source " "in " term:lead : term

@[term_elab distSource] def elaborateStored : TermElab := fun wrapper expected => do
  let raw := wrapper[2]
  unless raw.isOfKind ``SourceProcedures.sourceParams do
    throwErrorAt raw "distributed source requires with_triton_params"
  let params := raw[2].getSepArgs.toList.map (·.getId.eraseMacroScopes.toString)
  let constants := raw[6].getSepArgs.toList.map (·.getId.eraseMacroScopes.toString)
  unless raw[8][2].getSepArgs.isEmpty do throwError "materialized constexprs are not supported in distributed source"
  let proc : SourceProcedure := ⟨params,constants,[],raw.getArgs.back!.getAtomVal,[]⟩
  discard <| validateStored proc
  let strings (xs : List String) := mkListLit (mkConst ``String) (xs.map mkStrLit)
  -- upstream 2aa5cfa27 added SourceProcedure.jitFunctions; distributed source has no JIT helpers
  let helperType := mkApp2 (mkConst ``Prod [levelZero,levelZero]) (mkConst ``String) (mkConst ``StatementJitFunction)
  ensureHasType expected (mkApp5 (mkConst ``SourceProcedure.mk)
    (← strings params) (← strings constants) (← strings []) (mkStrLit proc.source) (← mkListLit helperType []))

private structure Loaded where
  proc : SourceProcedure
  pointers : List (String × SourceDType)
  scalars : List (String × ScalarType)
  defaults : List (String × Operand)
  lane : Bool

private def readStrings (e : Expr) : TermElabM (List String) := do
  (← listValues e).mapM stringValue
private def readBool (e : Expr) : TermElabM Bool := do
  let e ← whnf e
  if e.isConstOf ``Bool.true then return Bool.true
  if e.isConstOf ``Bool.false then return Bool.false
  throwError "static Boolean binding metadata required"

private def readDefault (e : Expr) : TermElabM Operand := do
  let e ← whnf e
  if e.isAppOfArity ``DefaultValue.nat 1 then
    let some n ← getNatValue? e.getAppArgs[0]! | throwError "static natural default required"
    let lit : TSyntax `num := ⟨Syntax.mkNumLit (toString n)⟩
    return ← `(tritonExpr| $lit:num)
  if e.isAppOfArity ``DefaultValue.bool 1 then
    if ← readBool e.getAppArgs[0]! then return ← `(tritonExpr| true)
    else return ← `(tritonExpr| false)
  throwError "unsupported constexpr default"

private def readBinding (term : Syntax) : TermElabM Loaded := do
  let value ← instantiateMVars (← elabTermEnsuringType term (mkConst ``Binding))
  let f ← mkAppM ``Binding.source #[value]
  let proc : SourceProcedure := ⟨← readStrings (← mkAppM ``SourceProcedure.parameters #[f]),
    ← readStrings (← mkAppM ``SourceProcedure.constexpr #[f]),
    ← readStrings (← mkAppM ``SourceProcedure.materialized #[f]),
    ← stringValue (← mkAppM ``SourceProcedure.source #[f]), []⟩
  let profile ← mkAppM ``Binding.signature #[value]
  let pointers ← bindings dtypeValue (← mkAppM ``CallSignature.pointers #[profile])
  let scalars ← bindings scalarTypeValue (← mkAppM ``CallSignature.scalars #[profile])
  let fp ← listValues (← mkAppM ``CallSignature.floatingPointers #[profile])
  for field in [``CallSignature.sourceConstants, ``CallSignature.unaryImports,
      ``CallSignature.readPorts, ``CallSignature.writePorts] do
    unless (← listValues (← mkAppM field #[profile])).isEmpty do
      throwError "distributed procedure requires a pure parameter ABI"
  let constants ← readStrings (← mkAppM ``CallSignature.constexpr #[profile])
  let names := pointers.map Prod.fst ++ scalars.map Prod.fst ++ constants
  unless fp.isEmpty && scalars.all (fun p => match p.2 with | .integer => Bool.true | _ => Bool.false) && constants == proc.constexpr && names.eraseDups == names &&
      names.length == proc.parameters.length && names.all proc.parameters.contains do
    throwError "distributed procedure ABI must cover exactly its source parameters"
  let defaults ← bindings readDefault (← mkAppM ``Binding.defaults #[value])
  unless (defaults.map Prod.fst).eraseDups == defaults.map Prod.fst &&
      (defaults.map Prod.fst).all constants.contains do
    throwError "distributed procedure defaults must name distinct constexpr parameters"
  discard <| validateStored proc
  return ⟨proc,pointers,scalars,defaults,← readBool (← mkAppM ``Binding.lane #[value])⟩

private def actuals (proc : Loaded) (args : Array Argument) :
    TermElabM (List (String × Operand)) := do
  let mut out := []
  let mut keywords := Bool.false
  for a in args do
    let (name,v) ← match a with
      | `(statementJitArgument| $key:ident = $v:tritonExpr) => do
        keywords := Bool.true
        pure (key.getId.eraseMacroScopes.toString,v)
      | `(statementJitArgument| $v:tritonExpr) => do
        if keywords then throwErrorAt a "positional distributed actual after keyword"
        let some name := proc.proc.parameters[out.length]? | throwErrorAt a "too many distributed actuals"
        pure (name,v)
      | _ => throwErrorAt a "unsupported distributed actual"
    unless proc.proc.parameters.contains name && !(out.any (·.1 == name)) do
      throwErrorAt a "unknown or repeated distributed actual {name}"
    out := out ++ [(name,v)]
  for name in proc.proc.parameters do
    unless out.any (·.1 == name) do
      let some v := proc.defaults.lookup name | throwError "missing distributed actual {name}"
      out := out ++ [(name,v)]
  return out

private partial def substitute (mapping : List (Name × Operand)) (raw : Syntax) : Syntax :=
  if let some v := keywordValue? raw then
    raw.setArg 2 (substitute mapping v)
  else if let `(tritonExpr| $id:ident) := raw then
    (mapping.lookup id.getId.eraseMacroScopes).map (·.raw) |>.getD raw
  else if raw.isIdent then
    let name := raw.getId.eraseMacroScopes
    match mapping.lookup name with
    | some value => if let `(tritonExpr| $id:ident) := value then id.raw else raw
    | none =>
      let components := name.toString.splitOn "."
      if components.length > 1 then
        if let some value := mapping.lookup components.head!.toName then
          if let `(tritonExpr| $id:ident) := value then
            (mkIdentFrom raw ((id.getId.toString ++ "." ++ String.intercalate "." components.tail!).toName)).raw
          else raw
        else raw
      else raw
  else if raw.isOfKind choiceKind then substitute mapping raw[0]!
  else
    raw.setArgs (raw.getArgs.map (substitute mapping))

private abbrev Registry := List (Name × Loaded)
private structure ExpandState where
  used : List Name
  constexprs : Array Statement := #[]
  checkedRegions : List Name := []
private abbrev ExpandM := StateT ExpandState TermElabM

private def fresh (stem : Name) : ExpandM Ident := do
  let state ← get
  let used := state.used
  let mut i := 0
  while used.contains (Name.mkSimple s!"vt_dist_proc_{i}_{stem}") do i := i+1
  let name := Name.mkSimple s!"vt_dist_proc_{i}_{stem}"
  set {state with used := name::used}
  return mkIdent name

/-- A source integer constexpr remains a named, compile-time declaration.
Its literal initializer is pure; moving the fresh declaration to the outer
quotation changes no runtime order and retains the ordinary constexpr
carrier and specialization instead of treating it as a runtime literal. -/
private def materializeNat (stem : Name) (n : TSyntax `num) : ExpandM Ident := do
  let id ← fresh stem
  let decl ← `(tritonStmt| $id:ident : tl.constexpr = $n:num)
  modify fun state => {state with constexprs := state.constexprs.push decl}
  return id

private def asOperand (id : Ident) : TermElabM Operand :=
  `(tritonExpr| $id:ident)

private def stable (value : Operand) : Bool :=
  match value with
  | `(tritonExpr| $_:ident) | `(tritonExpr| $_:num)
  | `(tritonExpr| true) | `(tritonExpr| false) => Bool.true
  | _ => Bool.false

private def name? (value : Operand) : Option Name :=
  match value with
  | `(tritonExpr| $id:ident) => some id.getId.eraseMacroScopes
  | _ => none

private partial def checkClosure (bound calls : List Name) (raw : Syntax) : TermElabM Unit := do
  if let some v := keywordValue? raw then
    return ← checkClosure bound calls v
  if raw.isOfKind choiceKind then return ← checkClosure bound calls raw[0]!
  -- Only a syntactic call head can name a bound procedure or the imported
  -- warp helper; its name is never a free scalar in the caller's namespace.
  if raw.isOfKind ``ProcedureJitFunctions.effectCall || raw.isOfKind ``StatementJitFunctions.helperCall then
    let fn := raw[0].getId.eraseMacroScopes
    if (raw.isOfKind ``ProcedureJitFunctions.effectCall && calls.contains fn) ||
        (raw.isOfKind ``StatementJitFunctions.helperCall && fn == `warp_prefix_sum_kernel) then
      for child in raw.getArgs.extract 1 raw.getNumArgs do checkClosure bound calls child
      return
  if raw.isIdent then
    let root := (raw.getId.eraseMacroScopes.toString.splitOn ".").head!.toName
    unless bound.contains root || root == `tl || root == `True || root == `False || root == `None do
      throwErrorAt raw "distributed source references an unbound name: {root}"
  for a in raw.getArgs do checkClosure bound calls a

/-- The scalar ABI supported by this adapter is integer. The actual's
integer provenance must be known before inlining; no conversion is invented. -/
private partial def integerExpr (env : Env) (v : Operand) : Bool :=
  if let `(tritonExpr| $id:ident) := v then env.integers.contains id.getId.eraseMacroScopes
  else if v.raw.isOfKind ``dlExpr then
    match (⟨v.raw[0]⟩ : TSyntax `distributedCallExpr) with
    | `(distributedCallExpr| dl.rank()) | `(distributedCallExpr| dl.num_ranks()) => Bool.true
    | _ => Bool.false
  else match v with
  | `(tritonExpr| $_:num) | `(tritonExpr| tl.program_id($_:num)) |
    `(tritonExpr| tl.program_id(axis=$_:num)) |
    `(tritonExpr| tl.num_programs($_:num)) | `(tritonExpr| tl.num_programs(axis=$_:num)) => Bool.true
  | `(tritonExpr| ($a:tritonExpr)) | `(tritonExpr| -$a:tritonExpr) => integerExpr env a
  | `(tritonExpr| $a:tritonExpr + $b:tritonExpr) |
    `(tritonExpr| $a:tritonExpr - $b:tritonExpr) |
    `(tritonExpr| $a:tritonExpr * $b:tritonExpr) |
    `(tritonExpr| $a:tritonExpr // $b:tritonExpr) |
    `(tritonExpr| $a:tritonExpr % $b:tritonExpr) => integerExpr env a && integerExpr env b
  | _ => Bool.false

/-- Ordinary element pointers and integer element offsets, not block
descriptors or arbitrary pointer-valued effects. The typed caller still
checks the actual use; this accepts only known storage provenance. -/
private partial def pointerExpr (env : Env) (v : Operand) : Option SourceDType :=
  match v with
  | `(tritonExpr| $id:ident) => env.pointers.lookup id.getId.eraseMacroScopes
  | `(tritonExpr| ($base:tritonExpr)) => pointerExpr env base
  | `(tritonExpr| $base:tritonExpr + $offset:tritonExpr) =>
    if integerExpr {env with integers := env.indices ++ env.integers} offset then pointerExpr env base else none
  | _ => none

private def Env.eraseWrites (env : Env) (raw : Syntax) : Env :=
  let names := writes raw
  ⟨env.pointers.filter (fun p => !names.contains p.1), env.integers.filter (!names.contains ·),
    env.indices.filter (!names.contains ·)⟩

/-- Only a disjoint, effect-free integer tuple may become separate bindings.
None of the old destinations is used as an operand, so the assignments
preserve Python's simultaneous-assignment meaning. Other tuple forms stay
with the existing frontend (and its refusal checks). -/
private def integerTuple (env : Env) (s : Statement) : TermElabM (Option (Array Statement)) := do
  let pair : Option (Array Ident × Array Operand) :=
    if s.raw.isOfKind ``GuardedJitFunctions.tupleValues && s.raw.getNumArgs == 7 then
      some (#[⟨s.raw[0]⟩,⟨s.raw[2]⟩],#[⟨s.raw[4]⟩,⟨s.raw[6]⟩])
    else match s with
      | `(tritonStmt| $a:ident, $b:ident $[, $more:ident]* = $x:tritonExpr, $y:tritonExpr $[, $rest:tritonExpr]*) =>
        some (#[a,b] ++ more, #[x,y] ++ rest)
      | _ => none
  let some (ids,values) := pair | return none
  let dest := ids.toList.map (·.getId.eraseMacroScopes)
  unless values.size == ids.size && dest.eraseDups == dest &&
    values.all (fun v => stable v && integerExpr env v && !(sourceNames v.raw).any dest.contains) do return none
  return some (← (ids.zip values).mapM fun (d,v) => `(tritonStmt| $d:ident = $v:tritonExpr))

private partial def expandBlock (registry : Registry) (constants : List Name)
    (env : Env) (stack : List Name) (wholeLaneRoot checked : Bool)
    (body : Array Statement) : ExpandM (Array Statement × Env) := do
  let mut result := #[]
  let mut env := env
  for stmt in body do
    let raw := stmt.raw
    if let some separate ← integerTuple env stmt then
      let (expanded,after) ← expandBlock registry constants env stack Bool.false checked separate
      result := result ++ expanded
      env := after
      continue
    if let `(tritonStmt| $name:ident($args:statementJitArgument,*)) := stmt then
      if let some proc := registry.lookup name.getId.eraseMacroScopes then
        if stack.contains name.getId.eraseMacroScopes then throwErrorAt stmt "recursive distributed source procedure"
        let fragment := proc.lane && (!wholeLaneRoot || !stack.isEmpty)
        if fragment && !checked then
          throwErrorAt stmt "synthetic lane source fragment requires A14 call-site evidence"
        let args ← actuals proc args.getElems
        let mut mapping : List (Name × Operand) := []
        let mut localConstants : List Name := []
        let mut integerBindings : Array Statement := #[]
        let mut integerNames : List Name := []
        let mut offsetAliases : Array Statement := #[]
        let mut aliasPointers : Aliases := []
        for (formal,v) in args do
          if let some dt := proc.pointers.lookup formal then
            if !stable v then
              -- #1476 Q3 (a): `ptr + integer-expression` with known storage
              -- dtype and an offset that reads no memory.
              unless pointerExpr env v == some dt do
                throwErrorAt v "distributed source requires stable actuals"
              let id ← fresh formal.toName
              offsetAliases := offsetAliases.push (← `(tritonStmt| $id:ident = $v:tritonExpr))
              aliasPointers := (id.getId, dt) :: aliasPointers
              mapping := mapping ++ [(formal.toName,← asOperand id)]
              continue
          unless stable v do throwErrorAt v "distributed source requires stable actuals"
          if let some dt := proc.pointers.lookup formal then
            unless (name? v).bind (fun n => env.pointers.lookup n) == some dt do
              throwErrorAt v "distributed pointer argument {formal} has wrong or unknown storage dtype"
          else if proc.proc.constexpr.contains formal then
            unless (name? v).all constants.contains do throwErrorAt v "distributed constexpr requires a literal or caller constexpr"
            if let `(tritonExpr| $n:num) := v then
              let id ← materializeNat formal.toName n
              localConstants := localConstants ++ [id.getId]
              mapping := mapping ++ [(formal.toName,← asOperand id)]
              continue
          else
            unless integerExpr env v do
              throwErrorAt v "distributed scalar actual {formal} ({PythonFullConstructors.render v.raw}) must have known integer provenance"
            if fragment && checked then
              -- A checked lane fragment must use the mathematical integer
              -- channel of its declared ABI (ScalarType.integer), just as
              -- its separately elaborated signature does. A launch query
              -- has a Nat carrier in the caller; substitution without this
              -- binding would turn a callee's signed subtraction into a
              -- truncating Nat subtraction. The existing int64 spelling is
              -- the exact algorithm Int carrier, not an invented native
              -- width or a source arithmetic cast. Stable actuals are read
              -- once inside the admitted lane scope; no memory/event is added.
              let id ← fresh formal.toName
              integerBindings := integerBindings.push
                (← `(tritonStmt| $id:ident = tl.cast($v:tritonExpr, tl.int64)))
              integerNames := integerNames ++ [id.getId]
              mapping := mapping ++ [(formal.toName,← asOperand id)]
              continue
          mapping := mapping ++ [(formal.toName,v)]
        let source ← validateStored proc.proc
        let tree := mkNullNode (source.map (·.raw))
        let locals := (writes tree).eraseDups
        unless locals.all simple && !(locals.any (proc.proc.parameters.map String.toName).contains) do
          throwErrorAt stmt "distributed procedure locals cannot rebind parameters"
        unless !((locals ++ proc.proc.parameters.map String.toName).any fun n =>
            (registry.map Prod.fst).contains n || n == `warp_prefix_sum_kernel) do
          throwErrorAt stmt "distributed procedure bindings cannot be shadowed by locals"
        checkClosure (locals ++ proc.proc.parameters.map String.toName) (registry.map Prod.fst) tree
        let source ← source.mapM fun s => return (⟨← resolveDirectTypes proc.pointers tree s.raw⟩ : Statement)
        let declarations := source.toList.takeWhile constexprStmt
        for s in declarations do
          let `(tritonStmt| $id:ident : tl.constexpr = $n:num) := s
            | throwErrorAt s "distributed procedure requires a literal leading constexpr"
          if mapping.any (·.1 == id.getId.eraseMacroScopes) then
            throwErrorAt s "distributed procedure cannot rebind a local constexpr"
          rejectArgumentMutation [id.getId] (mkNullNode ((source.toList.drop declarations.length).toArray.map (·.raw)))
          let freshId ← materializeNat id.getId n
          localConstants := localConstants ++ [freshId.getId]
          mapping := mapping ++ [(id.getId,← asOperand freshId)]
        let body := source.toList.drop declarations.length
        if body.any (fun s => (s.raw.find? (fun raw => constexprStmt ⟨raw⟩)).isSome) then
          throwErrorAt stmt "distributed procedure constexprs must precede runtime work"
        for loc in locals do
          if !(mapping.any (·.1 == loc)) then
            let id ← fresh loc
            mapping := mapping ++ [(loc,← asOperand id)]
        for s in body do
          if (s.raw.find? fun raw => raw.isIdent &&
            (let names := raw.getId.eraseMacroScopes.toString.splitOn "."
             names.length > 1 && (mapping.lookup names.head!.toName).any (fun v => (name? v).isNone))).isSome then
            throwErrorAt s "distributed procedure cannot apply an attribute to a literal actual"
        let body := body.toArray.map (fun s => (⟨substitute mapping s.raw⟩ : Statement))
        let body ← (liftM : TermElabM _ → ExpandM _) <| liftMacroM <| body.toList.flatMapM (fun s => return (← lower [] s.raw).toList.map (fun raw => (⟨raw⟩ : Statement)))
        let localEnv := {env with
          integers := integerNames ++ localConstants ++ env.integers
          pointers := aliasPointers ++ env.pointers}
        let (expanded,_) ← expandBlock registry (localConstants ++ constants) localEnv
          (name.getId.eraseMacroScopes::stack) Bool.false checked body.toArray
        result := result ++ offsetAliases
        if proc.lane then
          let expanded := integerBindings ++ expanded
          validateLane expanded
          let i ← fresh `lane
          let n ← fresh `width
          if fragment then
            modify fun state => {state with checkedRegions := i.getId.eraseMacroScopes :: state.checkedRegions}
          result := result.push (← `(tritonStmt| with dl.simt_exec_region() as ($i:ident, $n:ident) { $expanded* }))
        else result := result ++ expanded
        continue
    let alternatives := arms raw
    if !alternatives.isEmpty then
      -- A `range` loop index is an integer offset inside its body (#1476 Q3 (a)).
      let inner := if raw.getNumArgs > 1 && raw[0].isAtom && raw[1].isIdent &&
          raw[0].getAtomVal.trimAscii.toString == "for" then
        {env with indices := raw[1].getId.eraseMacroScopes :: env.indices} else env
      let lowered ← alternatives.mapM fun a => do
        let (nested,_) ← expandBlock registry constants inner stack Bool.false checked (a.map (fun s => (⟨s⟩ : Statement)))
        return nested.map (·.raw)
      result := result.push ⟨replaceArms raw lowered⟩
      env := env.eraseWrites raw
      continue
    if let `(tritonStmt| $id:ident = $rhs:tritonExpr) := stmt then
      let dtype := pointerExpr env rhs
      let isInt := integerExpr env rhs
      env := env.eraseWrites raw
      if let some dt := dtype then env := {env with pointers := (id.getId.eraseMacroScopes,dt)::env.pointers}
      else if isInt then env := {env with integers := id.getId.eraseMacroScopes::env.integers}
    else env := env.eraseWrites raw
    result := result.push stmt
  return (result,env)

scoped syntax (name := distProcedures) "with_dist_procedures " "[" tritonCallBinding,* "]" " in " term:lead : term

/-- Explicit opt-in to the ck(b) checked scope (A14 lane-source call clause,
signed 2026-12-06); every fragment must pass the source path check.
`launch_positive [x]` is a launch premise: `x` has a single top-level binding,
and the kernel from the first statement after it that is not an assignment is
checked and emitted under `x > 0`; a launch with `x ≤ 0` runs that prefix of
the source and stops. Theorems about the kernel are about the guarded program;
they describe the source only on launches where `x > 0`. The front end does not
derive the premise. D3's `nnodes ≥ 1` is supported by,
not derived from, the host asserts (no `world_size ≥ 1` assert, and the
kernel's `dl.num_ranks()` is not tied to the host's `world_size`). -/
scoped syntax (name := checkedDistProcedures) "with_checked_dist_procedures " "[" tritonCallBinding,* "]"
  (" launch_positive " "[" ident,* "]")? " in " term:lead : term

@[term_elab distProcedures, term_elab checkedDistProcedures] def elaborate : TermElab := fun wrapper expected => do
  let checked := wrapper.isOfKind ``checkedDistProcedures
  let caller := wrapper[wrapper.getNumArgs - 1]
  let premises : List Name := if checked && wrapper[4].getNumArgs > 0 then
    (wrapper[4][2].getSepArgs.map (·.getId.eraseMacroScopes)).toList else []
  unless caller.isOfKind ``CallSignature.withSignature do throwErrorAt caller "distributed procedures require a pasted signature"
  let raw := caller.getArgs.back!
  let mut registry : Registry := []
  for binding in wrapper[2].getSepArgs do
    let `(tritonCallBinding| $id:ident := $term:term) := binding | throwErrorAt binding "invalid source binding"
    unless simple id.getId && !(registry.any (·.1 == id.getId)) do throwErrorAt id "distinct distributed procedure names required"
    registry := registry ++ [(id.getId,← readBinding term)]
  let profile ← instantiateMVars (← elabTermEnsuringType caller[1] (mkConst ``CallSignature))
  let (constants,abi) ← signatureNames caller[1]
  let types ← listValues (← mkAppM ``CallSignature.pointers #[profile])
  let mut known : Env := {}
  let mut pointerNames : List Name := []
  for entry in types do
    let name ← stringValue (← mkAppM ``Prod.fst #[entry])
    pointerNames := pointerNames ++ [name.toName]
    let value ← mkAppM ``Prod.snd #[entry]
    if let some dt ← observing? (dtypeValue value) then
      known := {known with pointers := (name.toName,dt)::known.pointers}
  let scalars ← bindings scalarTypeValue (← mkAppM ``CallSignature.scalars #[profile])
  known := {known with integers := (scalars.filter (integerType ∘ Prod.snd)).map (String.toName ∘ Prod.fst)}
  let body ← parseSource raw.getAtomVal
  let tree := mkNullNode (body.map (·.raw))
  unless !(registry.any fun p => abi.contains p.1 || (writes tree).contains p.1) do
    throwError "distributed procedure names cannot be shadowed by caller variables"
  let mut bools : List (Name × Expr) := []
  for name in constants do
    let value ← elabTerm (mkIdent name) none
    let ty ← inferType value
    if ← isDefEq ty (mkConst ``Bool) then bools := bools ++ [(name,value)]
    else if (← isDefEq ty (mkConst ``Nat)) || (← isDefEq ty (mkConst ``Int)) then
      known := {known with integers := name::known.integers}
  rejectArgumentMutation (bools.map Prod.fst) tree
  let names ← mkListLit (mkConst ``String) (bools.map fun p => mkStrLit p.1.toString)
  let selected ← exprToSyntax (← mkAppM ``ClosedBooleanCalls.withoutBooleans #[profile,names])
  let remainingConstants := constants.filter known.integers.contains
  let used := (sourceNames tree ++ abi ++ registry.map Prod.fst).eraseDups
  let rec emit (remaining : List (Name × Expr)) (values : List (Name × Bool)) : TermElabM (TSyntax `term) := do
    match remaining with
    | (name,value)::rest =>
      let closed ← whnf value
      if closed.isConstOf ``Bool.true then return ← emit rest ((name,Bool.true)::values)
      if closed.isConstOf ``Bool.false then return ← emit rest ((name,Bool.false)::values)
      let yes ← emit rest ((name,Bool.true)::values)
      let no ← emit rest ((name,Bool.false)::values)
      let flag ← exprToSyntax value
      `(if $flag then $yes else $no)
    | [] =>
      let selectedBody ← liftMacroM <| body.toList.flatMapM (fun s => return (← lower values s.raw).toList.map (fun raw => (⟨raw⟩ : Statement)))
      -- Only one actual runtime statement can be the entire lane source.
      -- A runtime branch, loop, second call or CTA continuation is a fragment,
      -- even if its own lane-only statements would validate in isolation.
      let wholeLaneRoot := (selectedBody.dropWhile constexprStmt).length == 1
      let ((expanded,_),state) ← (expandBlock registry remainingConstants known [] wholeLaneRoot
        checked selectedBody.toArray).run {used := used}
      let mut expanded := state.constexprs ++ expanded
      -- #1534: only `CheckedLaneScope` may spell the checked-exit marker.
      if let some name := expanded.findSome? (spellsCheckedExit ·.raw) then
        throwErrorAt name checkedExitReserved
      -- #1621: nor the A13 reading 3 marker, which `CheckedLaneScope.prepare` emits.
      if let some name := expanded.findSome? (spellsReading3 ·.raw) then
        throwErrorAt name reading3Reserved
      if !state.checkedRegions.isEmpty then
        -- Reuse the pinned disabled-profiler check in full, including
        -- constructor, receiver, literal args and no escaped uses. Only
        -- validated identity operations are removed before the path check.
        if expanded.any (containsProfiler ·.raw) then
          expanded ← prepare (some selected.raw) expanded
        expanded ← CheckedLaneScope.prepare state.checkedRegions remainingConstants abi expanded premises pointerNames
      let text := String.intercalate "\n" (expanded.toList.map (PythonFullConstructors.render ·.raw))
      let newRaw := Syntax.atom raw.getHeadInfo ("{\n" ++ text ++ "\n}")
      let caller := caller.setArg 1 selected.raw
      let term : TSyntax `term := ⟨caller.setArg (caller.getNumArgs-1) newRaw⟩
      `(with_local_jit_helpers in $term)
  let term ← emit bools []
  withOptions (·.setBool checkedExitOption Bool.true |>.setBool reading3MarkerOption Bool.true)
    (elabTerm term expected)

end VeriTile.Dist.Frontend.TritonDist.DistProcedures
