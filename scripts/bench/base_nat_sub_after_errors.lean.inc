
open Lean Elab Command in
run_cmd do
  let env ← getEnv
  let mut localCount := 0
  let mut recovered := #[]
  let mut direct := #[]
  for (n, c) in env.constants.toList do
    if (env.getModuleIdxFor? n).isSome then continue
    localCount := localCount + 1
    let terms := #[c.type] ++ (c.value? Bool.true).toArray
    if terms.any (fun t => t.getUsedConstants.contains `sorryAx) then recovered := recovered.push n
    if terms.any (fun t => (t.find? fun e => e.isAppOfArity `VeriTile.Triton.Op.sub 8 &&
            (e.getAppArgs[0]!.isConstOf `VeriTile.Triton.TileDType.nat ||
             e.getAppArgs[4]!.isConstOf `VeriTile.Triton.NumericDType.nat)).isSome) then direct := direct.push n
  let result := Json.mkObj [("local", toJson localCount), ("direct", toJson direct), ("incomplete", toJson recovered)]
  logInfo ("BASE-NAT-SUB-PARTIAL " ++ result.compress)
