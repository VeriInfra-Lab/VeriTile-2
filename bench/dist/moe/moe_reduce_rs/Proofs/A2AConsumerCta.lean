-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:573-619
-- Licence: MIT
-- Changes: run the compiled a2a consumer CTA past the chunk-ready wait (peer stores, grid barrier, K11 handoff)
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerRun
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Third part of the source-level D4 consumer obligations (#187), partial:
the tools for running the CTA side of the compiled complete consumer
(`A2AConsumer.consumer`) past the chunk-ready wait by the D5 route (R1 (a)),
with no frontend change.

- `simpleStmts`: a structural evaluator for the statement forms of the CTA's
  code blocks (assignments, the masked pointer `tl.store`, and the one-iteration
  `range(1, TOPK)` loop), with `simpleStmts_sound`: wherever it succeeds it
  agrees with the upstream `stepStmts`.
- `step_chunks h₁, …`: rewrites each code block a cursor runs by a named
  premise `stepStmts code s = some s'`, through the frontend's public
  `stepPrefixCode_eq`.
- The CTA branch, its two loop bodies (pin 582-614), and the expected groups
  of the CTA of rank `r` (`ctaGroups`).

Not yet proved here: `cta_trace` and `peer_store`. Walking the whole CTA trace
with `step_chunks` exceeds 32 GB right after the chunk-ready wait's cut, so the
trace must be stated cut by cut. -/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun
noncomputable section
set_option maxRecDepth 30000

/-! ### A structural evaluator for the consumer's statement forms -/

def simpleAssign (d : TileDType) (sh : TileShape) (n : RegName) (e : Op d sh) (s : BlockState) :
    Option BlockState :=
  (evalOp e s).bind fun v => some (s.setReg n d sh v)

/-- Assignments, masked pointer stores, and a one-iteration `range` over one
assignment; anything else is `none`. -/
def simpleStmt (st : Stmt) (s : BlockState) : Option BlockState :=
  match st with
  | .assign d sh n e => simpleAssign d sh n e s
  | .store d sh (.ptr p) v (.mask m) =>
    (evalOp v s).bind fun values =>
      ((evalOp m s).map fun masks => fun i : TileIndex sh => masks.data i).bind fun active =>
        (evalOp p s).bind fun ptrs =>
          some ((TileShape.allIndices sh).foldl
            (fun acc i => let q := ptrs.data i
              if active i then acc.writeMemTyped d q.1 q.2 (values.data i) else acc) s)
  | .forRange idx a b c [.assign d sh n e] =>
    if c ≠ 0 ∧ a < b ∧ b ≤ a + c then simpleAssign d sh n e (s.setReg idx .nat [] (Tile.scalar a))
    else none
  | _ => none

def simpleStmts : List Stmt → BlockState → Option BlockState
  | [], s => some s
  | st :: rest, s => (simpleStmt st s).bind (simpleStmts rest)

theorem simpleAssign_sound {d sh n e s s'} (h : simpleAssign d sh n e s = some s') :
    stepStmt (.assign d sh n e) s = some s' := by
  rw [stepStmt]; exact h

theorem simpleStmt_sound {st : Stmt} {s s' : BlockState} (h : simpleStmt st s = some s') :
    stepStmt st s = some s' := by
  unfold simpleStmt at h
  split at h
  · exact simpleAssign_sound h
  · rw [stepStmt]; exact h
  · rename_i idx a b c d sh n e
    split at h
    · rename_i hc
      rw [stepForRangeAux.forRange_unfold, stepForRangeAux.step_one_iter hc.1 hc.2.1 hc.2.2,
        stepStmts.cons_some (simpleAssign_sound h), stepStmts.nil]
    · cases h
  · cases h

/-- `simpleStmts` agrees with the upstream `stepStmts` wherever it succeeds. -/
theorem simpleStmts_sound {code : List Stmt} {s s' : BlockState} (h : simpleStmts code s = some s') :
    stepStmts code s = some s' := by
  induction code generalizing s with
  | nil => cases h; exact stepStmts.nil
  | cons st rest ih =>
    simp only [simpleStmts] at h
    cases hs : simpleStmt st s with
    | none => rw [hs] at h; cases h
    | some t =>
      rw [hs, Option.bind_some] at h
      rw [stepStmts.cons_some (simpleStmt_sound hs)]
      exact ih h

/-- The state after `code`. -/
def run (code : List Stmt) (s : BlockState) : BlockState := (simpleStmts code s).getD s


/-! ### Walking a cursor with named code-block premises -/

section
open Lean Meta Elab Tactic

private def isChunkApp (e : Expr) : Bool :=
  match e.getAppFn with
  | .const n _ => (privateToUserName? n) == some `VeriTile.Dist.Frontend.TritonDist.stepPrefixCode &&
      e.getAppNumArgs == 2
  | _ => Bool.false

/-- Head-normalize `e` along the discriminant path and return the first
`stepPrefixCode` application with the rebuilt term around it. -/
private partial def findChunk (e : Expr) (log : Bool := Bool.false) :
    MetaM (Option (Expr × (Expr → Expr))) := do
  if isChunkApp e then return some (e, id)
  let w ← whnf e
  if isChunkApp w then return some (w, id)
  match w with
  | .proj s i b =>
    let some (c, k) ← findChunk b log | return none
    return some (c, fun x => .proj s i (k x))
  | _ =>
    let .const name _ := w.getAppFn | return none
    let args := w.getAppArgs
    let major? ← do
      if let some mi ← getMatcherInfo? name then pure (some mi.getFirstDiscrPos)
      else if let .recInfo ri ← getConstInfo name then pure (some ri.getMajorIdx)
      else pure none
    let some i := major? | do
      if log then logInfo m!"step_chunks: stuck at {name}"
      return none
    if h : i < args.size then
      let some (c, k) ← findChunk args[i] log | return none
      return some (c, fun x => mkAppN w.getAppFn (args.set! i (k x)))
    else return none

/-- `step_chunks h₁, …, hₙ`: rewrite each code block the left-hand side runs by
the premise `hᵢ : stepStmts code s = some s'` whose block and state match it,
through `stepPrefixCode_eq`. -/
elab "step_chunks " hs:term,* : tactic => withMainContext do
  let hyps ← hs.getElems.mapM fun h => elabTerm h none
  let mut used := 0
  repeat
    let goal ← getMainGoal
    let some (_, lhs, rhs) := (← goal.getType').eq? | break
    let some (c, k) ← findChunk lhs | do
      discard <| findChunk lhs Bool.true
      break
    let code := c.getArg! 0
    let s := c.getArg! 1
    -- Match by input state only (each premise starts from a distinct state);
    -- the kernel checks the code blocks when the proof is checked.
    let s' ← whnfR s
    let mut found : Option Expr := none
    for h in hyps do
      let some (_, l, _) := (← inferType h).eq? | continue
      if ← withReducible (isDefEq (l.getArg! 1) s') then
        found := some h
        break
    let some h := found | throwError m!"step_chunks: no premise for block {used + 1}:{indentExpr code}"
    used := used + 1
    let heq ← mkEqTrans (← mkAppM ``stepPrefixCode_eq #[code, s]) h
    let g1 ← goal.replaceTargetDefEq (← mkEq (k c) rhs)
    let r ← g1.rewrite (← g1.getType) heq
    let g2 ← g1.replaceTargetEq r.eNew r.eqProof
    replaceMainGoal (g2 :: r.mvarIds)
  logInfo m!"step_chunks: {used} blocks"

end

/-! ### The compiled CTA path and its code blocks -/

/-- Every group's head event, tail events, and the state at its cut, resuming
each group without a read result. -/
def traceStates (args : LaunchArgs) (pc : Cursor) (s : BlockState) :
    Nat → Option (List (Event × List Event × BlockState))
  | 0 => none
  | fuel+1 => do
    let cut ← pc.prepare args s
    let some (g, k) := cut.next | return []
    return (g.head.event, g.tail.map (·.event), cut.evaluated.state) ::
      (← traceStates args (k.resume g [none]) cut.evaluated.state fuel)

/-- The CTA branch of the compiled body (`__triton_dist_role = False`). -/
def ctaNodes : List Node :=
  match consumer.nodes with
  | [_, .branch _ _ no] => no
  | _ => []

def nodeCode (ns : List Node) (i : Nat) : List Stmt :=
  match ns[i]? with
  | some (.code c) => c
  | _ => []

def loopBody (ns : List Node) (i : Nat) : List Node :=
  match ns[i]? with
  | some (.loop _ _ b) => b
  | _ => []

/-- The `n_chunk` loop body and the `i` loop body (pin 582-614). -/
def chunkNodes : List Node := loopBody ctaNodes 1
def peerNodes : List Node := loopBody chunkNodes 7

def cRole : List Stmt := [.assign .bool [] "__triton_dist_role" (.constBool Bool.false)]
def cBindChunk : List Stmt := [.assign .int [] "n_chunk" (.constInt 0)]
def cSite0Res : List Stmt := [.assign .nat [] "__triton_dist_site0_result" (.constNat 0)]
def cSite1Res : List Stmt :=
  [.assign .ptr [] "__triton_dist_site1_result" (.ref .ptr [] "__triton_dist_site1_arg0")]
def cSite2Res : List Stmt :=
  [.assign .ptr [] "__triton_dist_site2_result" (.ref .ptr [] "__triton_dist_site2_arg0")]
def cBindPeer (i : Int) : List Stmt := [.assign .int [] "i" (.constInt i)]
/-- `dl.symm_at(reduced_topk_this_chunk_ptr, peer)` on rank `r` (pin 593). -/
def cSite3Res (r p : Nat) : List Stmt :=
  [.assign .ptr [] "__triton_dist_site3_result"
    (.ptrAdd .nil (.ptrBase (ViewName.ofSpace (.cta ⟨r, [0]⟩) (.global p) "symm")) (.constNat 0))]

/-- The groups of the CTA of rank `r`. -/
def ctaGroups (r : Nat) : List (Event × List Event) :=
  let c : Cta := ⟨r, [0]⟩
  [(readyWait r, []),
   (.bump ⟨.rendezvous (2 * r), .add, 1, .atomic .gpu .release⟩, []),
   (.wait (.rendezvous (2 * r)) .ge 1 (.atomic .gpu .acquire), []),
   (ctaEntry perCta c, []),
   (ctaExit perCta c 1 2, [])]

def ptr (n : String) : TileCarrier .ptr := (⟨n⟩, 0)

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerCta
