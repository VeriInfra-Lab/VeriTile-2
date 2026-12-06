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
  /-- Up to two distinct declarations with a direct, non-exempt `sorryAx` that a constant reaches.
  Keeping two lets `inherited` skip a declaration's own `sorryAx` without missing another source in the same cycle (#1040). -/
  memo : IO.Ref (Std.HashMap Name (Array Name))
  /-- The declarations whose search is still open, in visit order, and the position of each. -/
  stack : IO.Ref (Array Name)
  active : IO.Ref (Std.HashMap Name Nat)

def addSource (sources : Array Name) (source : Name) : Array Name :=
  if sources.size < 2 && !sources.contains source then sources.push source else sources

def mergeSources (sources extra : Array Name) : Array Name :=
  extra.foldl addSource sources

def Audit.origin (a : Audit) (name : Name) : Option Name :=
  (a.env.getModuleIdxFor? name).map fun idx => a.modules[idx.toNat]!

def Audit.direct (a : Audit) (name : Name) (used : Array Name) : Bool :=
  used.contains ``sorryAx && !((a.origin name).any fun m => a.exempt.contains (moduleFile m))

/-- Up to two distinct direct `sorryAx` sources that `name` has or reaches so far, and the lowest stack position
of an open declaration it reached. Tarjan's algorithm: the members of a dependency cycle reach each other, so
they get their common result only once the first of them closes. Caching a member earlier would keep an empty
result found while another member was open (#1033, #1040). -/
partial def Audit.visit (a : Audit) (name : Name) : IO (Array Name × Option Nat) := do
  if let some known := (← a.memo.get)[name]? then return (known, none)
  if let some position := (← a.active.get)[name]? then return (#[], some position)
  let position := (← a.stack.get).size
  a.stack.modify (·.push name)
  a.active.modify (·.insert name position)
  let used := ((a.env.find? name).map usedConstants).getD #[]
  let mut found : Array Name := if a.direct name used then #[name] else #[]
  let mut low := position
  for dependency in used do
    if dependency == ``sorryAx then continue
    let (sources, reached) ← a.visit dependency
    found := mergeSources found sources
    if let some open_ := reached then low := min low open_
  if low < position then return (found, some low)
  let members := (← a.stack.get).extract position
  a.stack.modify (·.take position)
  for member in members do
    a.active.modify (·.erase member)
    a.memo.modify (·.insert member found)
  return (found, none)

/-- Up to two distinct direct `sorryAx` sources that `name` itself has or reaches through another declaration. -/
def Audit.reach (a : Audit) (name : Name) : IO (Array Name) := return (← a.visit name).1

/-- A direct `sorryAx` source other than `self` reached through one of `used`, excluding `sorryAx` itself. -/
def Audit.inherited (a : Audit) (self : Name) (used : Array Name) : IO (Option Name) := do
  for dependency in used do
    if dependency == ``sorryAx then continue
    for found in (← a.reach dependency) do
      if found != self then return some found
  return none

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
    { env, modules := env.header.moduleNames, exempt := (exempt.drop 1).toArray, memo := ← IO.mkRef {},
      stack := ← IO.mkRef #[], active := ← IO.mkRef {} }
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
    if let some source ← audit.inherited name used then found := found.push ("inherited", source)
    for (kind, source) in found do
      let sourceFile := ((audit.origin source).map moduleFile).getD "?"
      sorries := sorries.push (toJson [file, userName name, kind, sourceFile, userName source])
  IO.println (Json.mkObj [("axioms", toJson axioms), ("sorry", Json.arr sorries)]).compress
