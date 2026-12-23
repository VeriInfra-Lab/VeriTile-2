import VeriTile.TileLang.Scale.Cursor

/-! UNSIGNED (#2657). Lexically scoped scalar allocations for thread execution.
The ordinary allocation pass remains the entry for programs without scalar cells. -/

namespace VeriTile.TileLang
open Lean VeriTile.Dist
open private Alloc.isAllocation Alloc.mentionsAllocation from VeriTile.TileLang.DSL.Alloc

namespace Scale

structure ThreadBody where
  allocs : List Allocation
  code : List Statement
  deriving Repr, BEq

private def zero : List Index := [.atIndex (.integer 0)]

/-- The same cell backs a read, assignment and augmented assignment. A bare
scalar cannot also be a tensor, callee, binder or unpacking destination. -/
private def rewriteLeaf (σ : Bindings) (s : Statement) : Except String Statement := do
  let uses := match s with
    | .assign (.variable _) v | .update (.variable _) _ v => Params.valueNames v
    | _ => Params.statementNames s
  if uses.any (fun n => (σ.lookup n).isSome) then throw "scalar used as a tensor or callee"
  let s := match s with
    | .assign (.variable n) v =>
      if (σ.lookup n).isSome then .assign (.index n zero) v else s
    | .update (.variable n) op v =>
      if (σ.lookup n).isSome then .update (.index n zero) op v else s
    | _ => s
  if (Macro.rebinds s).any (fun n => (σ.lookup n).isSome) then throw "scalar used as a binder"
  return Params.statement σ s

/-- Re-entering the loop creates a new binding. The physical slot can be
reused: admission requires a full store before any read of the new cell.
The suffix of the enclosing scope is outside the lifetime of inner names. -/
private def lower (mode : Mode) (outer : List Name) (σ : Bindings) (nested : Bool) :
    List Statement → Except String ThreadBody
  | [] => .ok ⟨[], []⟩
  | s :: ss => do
    let next := Macro.stmtRefs s ++ outer
    match s with
    | .assign (.variable n) (.call c args) =>
      if Alloc.isAllocation c then
        if outer.contains n || (σ.lookup n).isSome then throw "allocation shadows or escapes its scope"
        if Alloc.mentionsAllocation [.invoke `call args] then throw "allocation inside allocation operands"
        let form ← Alloc.form mode c args
        let σ' ← match form with
          | .var (.string "int32") none | .var (.ident `T.int32) none => do
            let .assign (.variable dst) v :: _ := ss
              | throw "scalar requires immediate initialization"
            unless dst == n && !(Params.valueRefs v).contains n do
              throw "scalar requires immediate initialization"
            pure ((n, Value.index n zero) :: σ)
          | .var .. => throw "expected an uninitialized int32 scalar declaration"
          | _ => do
            if nested then throw "only scalar allocations inside serial loops"
            if (Macro.rebindsList ss).contains n then throw "non-scalar allocation rebound"
            pure σ
        let tail ← lower mode next σ' nested ss
        return ⟨⟨n, form⟩ :: tail.allocs, s :: tail.code⟩
    | .loop bs `T.serial args body =>
      let binders := bs ++ Params.argumentsNames args ++ Params.argumentsCoords args
      if binders.any (fun n => (σ.lookup n).isSome) then throw "scalar used as a loop binder"
      if Alloc.mentionsAllocation [.invoke `call args] then throw "allocation inside loop bounds"
      let boundary := bs ++ Params.argumentsRefs args ++ outer ++ Macro.stmtsRefs ss
      let inner ← lower mode boundary σ Bool.true body
      let tail ← lower mode next σ nested ss
      return ⟨inner.allocs ++ tail.allocs,
        .loop bs `T.serial (Params.arguments σ args) inner.code :: tail.code⟩
    | _ => pure ()
    if Alloc.mentionsAllocation [s] then throw "allocation outside a serial or launch scope"
    let head ← rewriteLeaf σ s
    let tail ← lower mode next σ nested ss
    return ⟨tail.allocs, head :: tail.code⟩

end Scale

/-- Thread-specific allocation admission returns the rewritten code together
with its bindings. Do not run the original scalar syntax with the new bindings. -/
def Program.threadBody (p : Program) : Except String Scale.ThreadBody := do
  let parts ← Alloc.parts p
  if !(Params.statementsNames parts.body).contains `T.alloc_var then
    return ⟨← p.allocations, parts.body⟩
  if Alloc.mentionsAllocation parts.outside then throw "an allocation outside the launch body"
  Scale.lower p.mode (parts.host ++ parts.binders ++ Macro.stmtsRefs parts.outside) [] Bool.false parts.body

namespace Scale.ThreadBody
open Exec

def worker (b : ThreadBody) (ctx : Context) (g t : Nat) : Worker :=
  ⟨{ctx with allocs := b.allocs}, some (g, t)⟩

theorem footprint (b : ThreadBody) (ctx : Context) (g t : Nat) (f : Expr.Frame)
    (hs : Expr.Scoped (.thread ctx.cta g t) f.names) :
    (Segment.ofTileStmts (b.worker ctx g t) f b.code).FootprintSound :=
  thread_footprintSound _ _ _ _ _ hs

theorem cursor (b : ThreadBody) (ctx : Context) (g t : Nat) (f : Expr.Frame) (signals : List Name)
    (hs : Expr.Scoped (.thread ctx.cta g t) f.names) :
    ((Cursor.start f b.code signals).segment (b.worker ctx g t)).FootprintSound :=
  Cursor.segment_sound (thread_allocsScoped _ _ _) hs

end Scale.ThreadBody
end VeriTile.TileLang
