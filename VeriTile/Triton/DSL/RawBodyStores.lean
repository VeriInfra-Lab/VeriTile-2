import VeriTile.Triton.DSL.SourceDType
namespace VeriTile.Triton.DSL.RawBodyStores
open Lean

private partial def pointer (aliases : List Name) (value : TSyntax `tritonExpr) : Bool :=
  match value with
  | `(tritonExpr| $name:ident) => aliases.contains name.getId.eraseMacroScopes
  | `(tritonExpr| ($value:tritonExpr)) => pointer aliases value
  | `(tritonExpr| $base:tritonExpr + $_:tritonExpr) => pointer aliases base
  | `(tritonExpr| tl.advance($base:tritonExpr, ($_:tritonExpr,*))) => pointer aliases base
  | `(tritonExpr| tl.make_block_ptr($_:ident=$base:tritonExpr,
      $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
      $_:ident=($_:tritonExpr,*), $_:ident=($_:num,*))) => pointer aliases base
  | `(tritonExpr| tl.make_block_ptr($_:ident=$base:tritonExpr,
      $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*), $_:ident=($_:tritonExpr,*),
      $_:ident=($_:tritonExpr,*))) => pointer aliases base
  | _ => Bool.false

private partial def hasStore (raw : Syntax) : Bool :=
  (raw.isAtom && raw.getAtomVal.startsWith "tl.store(") || raw.getArgs.any hasStore

/-- An incoming pointer alias may not acquire a different source type along
one dynamic arm. `peers` are the aliases rooted at any pointer parameter with
the same storage dtype (a superset of `aliases`); rebinding to one of them keeps
the store conversion identical on both arms. Fresh aliases are local to that
arm/iteration. -/
private partial def rejectRebind (aliases peers : List Name) (raw : Syntax) : MacroM Unit := do
  if let `(tritonStmt| $name:ident = $value:tritonExpr) := raw then
    if aliases.contains name.getId.eraseMacroScopes && !pointer peers value then
      Macro.throwErrorAt name "pointer alias is rebound under runtime control flow"
  for arg in raw.getArgs do rejectRebind aliases peers arg

/-- Follow pointer bases, including local block pointers, and lower only the
implicit destination conversion. Unsupported escaping aliases remain untyped
and are rejected by the caller's complete store-coverage check. -/
partial def lower (convert : TSyntax `tritonExpr → MacroM (TSyntax `tritonExpr))
    (aliases peers : List Name) (body : List (TSyntax `tritonStmt)) :
    MacroM (List (TSyntax `tritonStmt)) := do
  match body with
  | [] => return []
  | stmt :: tail =>
    let mut stmt := stmt
    let mut next := aliases
    let mut nextPeers := peers
    match stmt with
    | `(tritonStmt| $name:ident = $value:tritonExpr) =>
      let key := name.getId.eraseMacroScopes
      next := aliases.filter (· != key)
      if pointer aliases value then next := key::next
      nextPeers := peers.filter (· != key)
      if pointer peers value then nextPeers := key::nextPeers
    | `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr)) =>
      if pointer aliases destination then
        let value ← convert value
        stmt ← `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr))
    | `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr,
        $kwarg:tritonMemKwarg $[, $kwargs:tritonMemKwarg]*)) =>
      if pointer aliases destination then
        let value ← convert value
        stmt ← `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr,
          $kwarg:tritonMemKwarg $[, $kwargs:tritonMemKwarg]*))
    | `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr,
        $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*)) =>
      if pointer aliases destination then
        let value ← convert value
        stmt ← `(tritonStmt| tl.store($destination:tritonExpr, $value:tritonExpr,
          $mask:tritonExpr $[, $kwargs:tritonMemKwarg]*))
    | `(tritonStmt| if $condition:tritonExpr { $yes:tritonStmt* } else { $no:tritonStmt* }) =>
      for st in yes do rejectRebind aliases peers st.raw
      for st in no do rejectRebind aliases peers st.raw
      let yes := (← lower convert aliases peers yes.toList).toArray
      let no := (← lower convert aliases peers no.toList).toArray
      stmt ← `(tritonStmt| if $condition:tritonExpr { $yes* } else { $no* })
    | `(tritonStmt| if $condition:tritonExpr { $yes:tritonStmt* }) =>
      for st in yes do rejectRebind aliases peers st.raw
      let yes := (← lower convert aliases peers yes.toList).toArray
      stmt ← `(tritonStmt| if $condition:tritonExpr { $yes* })
    | `(tritonStmt| for $index:ident in range($stop:tritonExpr) { $inner:tritonStmt* }) =>
      for st in inner do rejectRebind aliases peers st.raw
      let inner := (← lower convert aliases peers inner.toList).toArray
      stmt ← `(tritonStmt| for $index:ident in range($stop:tritonExpr) { $inner* })
    | `(tritonStmt| for $index:ident in range($start:tritonExpr, $stop:tritonExpr, $stride:tritonExpr) { $inner:tritonStmt* }) =>
      for st in inner do rejectRebind aliases peers st.raw
      let inner := (← lower convert aliases peers inner.toList).toArray
      stmt ← `(tritonStmt| for $index:ident in range($start:tritonExpr, $stop:tritonExpr, $stride:tritonExpr) { $inner* })
    | _ =>
      rejectRebind aliases peers stmt.raw
      if hasStore stmt.raw then Macro.throwErrorAt stmt "unsupported store control flow"
    return stmt::(← lower convert next nextPeers tail)
end VeriTile.Triton.DSL.RawBodyStores
