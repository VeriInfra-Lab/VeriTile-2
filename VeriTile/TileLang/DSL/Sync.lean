import VeriTile.TileLang.DSL.Accepted

/-! A3.7 (#89), first part: synchronization syntax and its typed elaboration only.

`Statement.syncOp` reads an admitted synchronization call into a `SyncOp` whose operands
stay source values, so the pinned parity `((ko // num_stages) % num_stages) ^ 1` is kept
symbolic. `Program.syncSteps` lists the calls of an admitted program with the
`T.ws(…)` role that encloses each one.

Nothing here maps a call to S2 events or gives it a meaning. The mapping, the phase
object of `T.sync_threads()` and the rows they need wait for the owner's decision on
#89 (Q1, Q2). Each constructor names a source form and its operands only. Signatures come
from `syncSignature?`. -/
namespace VeriTile.TileLang
open Lean

inductive SyncOp where
  /-- `T.sync_threads()`, with no operand. -/
  | blockBarrier
  /-- `T.sync_threads(barrier_id, arrive_count)`, with both operands. -/
  | namedBarrier (id count : Value)
  /-- `T.named_barrier_arrive(barrier_id, thread_count)`. -/
  | namedArrive (id count : Value)
  /-- `T.mbarrier_arrive(mbarrier)`. -/
  | mbarrierArrive (barrier : Value)
  /-- `T.mbarrier_expect_tx(mbarrier, tx)`. -/
  | mbarrierExpectTx (barrier tx : Value)
  /-- `T.mbarrier_wait_parity(mbarrier, parity)`. -/
  | mbarrierWaitParity (barrier parity : Value)
  /-- `T.tma_copy(src, dst, barrier=…)`: the source, destination and barrier operands. -/
  | tmaCopy (src dst barrier : Value)
  deriving Repr, BEq, Inhabited

/-- The operand bound to `param`, by position or by keyword. -/
private def operand (sig : TileSignature) (args : List Argument) (param : Name) : Option Value :=
  let pos := args.filterMap fun | .pos v => some v | _ => none
  (sig.params.idxOf? param).bind (pos[·]?) <|>
    args.findSome? fun | .keyword k v => if k == param then some v else none | _ => none

/-- Read one synchronization statement. Its operands must bind, as in Python, to the
parameters this reading covers (`cta_id`, `cluster_mask` and the other pinned extras are
not covered). Whether the form is admitted is `Program.accepted`'s question. -/
def Statement.syncOp : Statement → Except String SyncOp
  | .invoke n args => do
    let some sig := syncSignature? n | throw s!"{n} is not a synchronization call"
    -- `tma_copy`'s `barrier` is keyword-only at the pin; only admission enforces that.
    let covered := sig.params.take sig.admitted
    unless (TileSignature.mk covered sig.required covered.length).binds args do
      throw s!"{n}: operands do not bind {covered}"
    let get (p : Name) : Except String Value := match operand sig args p with
      | some v => pure v
      | none => throw s!"{n} needs {p}"
    match n with
    | `T.sync_threads =>
      match args.length with
      | 0 => return .blockBarrier
      | 2 => return .namedBarrier (← get `barrier_id) (← get `arrive_count)
      | _ => throw "T.sync_threads takes no operand or both barrier_id and arrive_count"
    | `T.named_barrier_arrive => return .namedArrive (← get `barrier_id) (← get `thread_count)
    | `T.mbarrier_arrive => return .mbarrierArrive (← get `mbarrier)
    | `T.mbarrier_expect_tx => return .mbarrierExpectTx (← get `mbarrier) (← get `tx)
    | `T.mbarrier_wait_parity => return .mbarrierWaitParity (← get `mbarrier) (← get `parity)
    | `T.tma_copy => return .tmaCopy (← get `src) (← get `dst) (← get `barrier)
    | _ => throw s!"{n} is not a synchronization call"
  | _ => throw "not a call statement"

/-- Every synchronization statement, with the `T.ws` role operand that encloses it
(the innermost one), in source order. -/
def Statement.syncSteps (role : Option Value) : Statement → List (Option Value × Statement)
  | s@(.invoke n _) => if (syncSignature? n).isSome then [(role, s)] else []
  | .role r body => body.attach.flatMap fun ⟨x, _⟩ => x.syncSteps (some r)
  | .loop _ _ _ body | .kernel _ _ body | .whileLoop _ body =>
    body.attach.flatMap fun ⟨x, _⟩ => x.syncSteps role
  | .branch _ a b => a.attach.flatMap (fun ⟨x, _⟩ => x.syncSteps role) ++
      b.attach.flatMap fun ⟨x, _⟩ => x.syncSteps role
  | _ => []
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

/-- The synchronization calls of an admitted TileLang program with their roles: the outer
function, then each macro, then the `prim_func`. -/
def Program.syncSteps (p : Program) : Except String (List (Option Value × SyncOp)) := do
  unless p.mode == .tileLang && p.accepted do throw "program outside the admitted TileLang syntax"
  let procs := match p.definition with
    | .direct f => [f]
    | .factory f macros primFunc _ => f :: macros ++ [primFunc]
  (procs.flatMap fun f => f.body.flatMap (Statement.syncSteps none)).mapM fun (r, s) =>
    return (r, ← s.syncOp)

end VeriTile.TileLang
