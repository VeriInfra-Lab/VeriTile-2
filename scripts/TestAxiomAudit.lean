import Lean

open Lean

/-- The `.lean` file of a module of this repository. -/
def moduleFile (module : Name) : String :=
  String.intercalate "/" (module.components.map Name.toString) ++ ".lean"

/-- The constants a declaration refers to, as `#print axioms` collects them. -/
def usedConstants (info : ConstantInfo) : Array Name :=
  let used := info.type.getUsedConstants ++
    ((info.value? (allowOpaque := true)).map (·.getUsedConstants)).getD #[]
  match info with
  | .inductInfo v => used ++ v.ctors.toArray
  | _ => used

structure Audit where
  env : Environment
  /-- `env.header.moduleNames`, read once: a read per constant took 48 s on the gate's modules (#1032). -/
  modules : Array Name
  /-- Files whose own `sorry` is exempt (scripts/sorry-module-allowlist.txt). -/
  exempt : Array String
  /-- The first declaration with a direct, non-exempt `sorryAx` that a constant reaches, or none. -/
  memo : IO.Ref (Std.HashMap Name (Option Name))

def Audit.origin (a : Audit) (name : Name) : Option Name :=
  (a.env.getModuleIdxFor? name).map fun idx => a.modules[idx.toNat]!

def Audit.direct (a : Audit) (name : Name) (used : Array Name) : Bool :=
  used.contains ``sorryAx && !((a.origin name).any fun m => a.exempt.contains (moduleFile m))

mutual
/-- The source that `name` itself has or reaches through another declaration. -/
partial def Audit.reach (a : Audit) (name : Name) : IO (Option Name) := do
  if let some known := (← a.memo.get)[name]? then return known
  a.memo.modify (·.insert name none)  -- a cycle adds nothing
  let some info := a.env.find? name | return none
  let used := usedConstants info
  let found ← if a.direct name used then pure (some name) else a.inherited used
  a.memo.modify (·.insert name found)
  return found

/-- The source reached through one of `used`, other than `sorryAx` itself. -/
partial def Audit.inherited (a : Audit) (used : Array Name) : IO (Option Name) := do
  for dependency in used do
    if dependency == ``sorryAx then continue
    if let some found ← a.reach dependency then return some found
  return none
end

def userName (name : Name) : String := ((privateToUserName? name).getD name).toString

/-- Inspect the compiled test and bench modules and their transitive imports. Namespaces
do not determine ownership: each declaration has a module index in the environment.
Arguments: root modules, then `--exempt` and the exempt staging files.
Prints `{"axioms": [[file, decl]], "sorry": [[file, decl, kind, source file, source decl]]}`
for the declarations of tests.lean (axioms) and of tests.lean and bench (sorry). The kind is
`direct` (its own `sorryAx`) or `inherited` (through another declaration). -/
def main (args : List String) : IO Unit := do
  let (roots, exempt) := args.span (· != "--exempt")
  let imports := roots.toArray.map fun r => ({ module := r.toName } : Import)
  let owned (module : Name) := (`tests.lean).isPrefixOf module || (`bench).isPrefixOf module
  if imports.isEmpty || imports.any (fun i => !owned i.module) then
    throw <| IO.userError "expected one or more tests.lean or bench module names"
  initSearchPath (← findSysroot)
  let env ← importModules imports {}
  let audit : Audit :=
    { env, modules := env.header.moduleNames, exempt := (exempt.drop 1).toArray, memo := ← IO.mkRef {} }
  let mut axioms : Array (String × String) := #[]
  let mut sorries : Array Json := #[]
  for (name, info) in env.constants.toList do
    let some origin := audit.origin name | continue
    unless owned origin do continue
    let file := moduleFile origin
    if let .axiomInfo _ := info then
      if (`tests.lean).isPrefixOf origin then axioms := axioms.push (file, userName name)
    let used := usedConstants info
    let mut found : Array (String × Name) := #[]
    if audit.direct name used then found := found.push ("direct", name)
    if let some source ← audit.inherited used then found := found.push ("inherited", source)
    for (kind, source) in found do
      let sourceFile := ((audit.origin source).map moduleFile).getD "?"
      sorries := sorries.push (toJson [file, userName name, kind, sourceFile, userName source])
  IO.println (Json.mkObj [("axioms", toJson axioms), ("sorry", Json.arr sorries)]).compress
