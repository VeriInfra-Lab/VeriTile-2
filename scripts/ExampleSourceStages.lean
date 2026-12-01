import Lean

open Lean

/-- The example registry points at a source definition. Read its elaborated
    stage constants before reducing seq or unfolding individual kernels. -/
private partial def stageNames (e : Expr) : Except String (List Name) := do
  let e := e.consumeMData
  if e.isAppOfArity ``List.nil 1 then return []
  unless e.isAppOfArity ``List.cons 3 do throw "expected a literal ComputeKernel.seq stage list"
  let some stage := e.appFn!.appArg!.consumeMData.getAppFn.constName?
    | throw "expected a named kernel stage"
  return stage :: (← stageNames e.appArg!)

private partial def body (e : Expr) : Expr :=
  match e.consumeMData with
  | .lam _ _ b _ => body b
  | b => b

def main (args : List String) : IO Unit := do
  let [mod, name] := args | throw <| IO.userError "expected module and kernel declaration"
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := mod.toName }] {}
  let some (.defnInfo decl) := env.find? name.toName | throw <| IO.userError s!"unknown kernel definition {name}"
  let value := body decl.value
  unless value.isAppOfArity `VeriTile.Triton.ComputeKernel.seq 3 do
    IO.println "null"
    return
  let stages ← IO.ofExcept (stageNames value.appArg!)
  IO.println <| (toJson (stages.map Name.toString)).compress
