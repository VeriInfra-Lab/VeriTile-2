import Lean

/-! Inspect Lean's serialized declaration types and bodies. Project both explicit .nat
dtype and its NumericDType witness, which survives when the result type is not a
literal. Including opaque theorem bodies also finds elaborator-generated proofs. -/

open Lean

private def sub := `VeriTile.Triton.Op.sub
private def natTy := `VeriTile.Triton.TileDType.nat
private def numericNat := `VeriTile.Triton.NumericDType.nat

private def scan (mod : String) (object : System.FilePath) : IO Unit := do
  let mut parts := #[object]
  for ext in [".server", ".private"] do
    let part : System.FilePath := object.toString ++ ext
    if ← part.pathExists then parts := parts.push part
  let files ← readModuleDataParts parts
  let mut seen : NameSet := {}
  for (data, _) in files.reverse do
    for c in data.constants do
      let n := c.name
      if seen.contains n then continue
      seen := seen.insert n
      let terms := #[c.type] ++ (c.value? true).toArray
      let all := terms.flatMap Expr.getUsedConstants
      let isThm := if let .thmInfo _ := c then true else false
      IO.println (Json.arr #[toJson "deps", toJson mod, toJson n, toJson isThm, toJson (all.map Name.toString)]).compress
      unless all.contains sub do continue
      for term in terms do
        term.forEach fun e => do
          if e.isAppOf sub && e.getAppNumArgs == 8 then
            let xs := e.getAppArgs
            if xs[0]!.isConstOf natTy || xs[4]!.isConstOf numericNat then
              IO.println (Json.arr #[toJson "sub", toJson mod, toJson n, toJson isThm, toJson (toString xs[6]!), toJson (toString xs[7]!)]).compress

def main (args : List String) : IO Unit := do
  for mod in args do
    scan mod (".lake/build/lib/lean/" ++ mod.replace "." "/" ++ ".olean")
