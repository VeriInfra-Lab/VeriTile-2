-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:573-619
-- Licence: MIT
-- Changes: run the compiled a2a consumer CTA past the chunk-ready wait (peer stores, grid barrier, K11 handoff)
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerRun
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Third part of the source-level D4 consumer obligations (#187): the CTA
side of the compiled complete consumer (`A2AConsumer.consumer`) past the
chunk-ready wait, by the D5 route (R1 (a)), with no frontend change.

- `cta_trace`: on the launch of `A2AConsumerRun.runArgs` (2 ranks, one CTA of
  two threads per rank) and any memory `m`, the CTA of rank `r` emits exactly
  five groups and then finishes: the chunk-ready wait (pin 583); the cooperative
  grid barrier's arrival and its `≥ 1` wait (pin 617); and the region-handoff
  entry and exit around K11 (pin 619), whose lane side is
  `A2AConsumerRun.k11_lane_trace`.
- `peer_store`: at the grid-barrier arrival, rank `r` has stored into peer
  `p`'s `symm[r]` the FP16 cell of the sum of its input rows `2p` and `2p + 1`
  (pin 595-614), for both ranks and both peers.

The trace is stated cut by cut, as D5 does. The cut from the start to the
wait and the cuts after the arrival reduce by `rfl'`, except the `pid == 0`
condition before K11 (pin 618), which `cutD` rewrites by one more premise
(`p20`). The cut from the resumed
cursor to the arrival (`cutB_aux`) rewrites each of its 15 code blocks by a
premise through the frontend's public `stepPrefixCode_eq` (`step_chunks`).
Each premise is discharged by `simpleStmts`, a structural evaluator for the
blocks' statement forms (assignments, the masked pointer `tl.store`, and the
one-iteration `range(1, TOPK)` loop) whose agreement with upstream `stepStmts`
is `simpleStmts_sound`, and whose result is the total `runT`.

Scope: one CTA at a time, as in `k11_lane_trace`; this is not a launch run.
The memory is arbitrary; the scalar registers are the fixed launch of
`A2AConsumer.consumerRegs`. -/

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


/-! ### Cuts of the CTA trace -/

def ctaInit (r : Nat) (m : RegionName → Nat → MemCell) : BlockState := { consumerRegs r with mem := m }
def gReady (r : Nat) : SiteGroup := { head := .mk (readyWait r) none }
def kA : Cursor :=
  { work := [.finishWait 0, .code [.code cSite0Res], .code (chunkNodes.drop 2),
             .iterations [] chunkNodes, .code (ctaNodes.drop 2), .code []] }
def codeA : List Stmt := cRole ++ nodeCode ctaNodes 0 ++ cBindChunk ++ nodeCode chunkNodes 0
def gArrive (r : Nat) : SiteGroup :=
  { head := .mk (.bump ⟨.rendezvous (2 * r), .add, 1, .atomic .gpu .release⟩) none }
def gGridWait (r : Nat) : SiteGroup :=
  { head := .mk (.wait (.rendezvous (2 * r)) .ge 1 (.atomic .gpu .acquire)) none }
def kB (r : Nat) : Cursor :=
  { work := [.emit (gGridWait r), .code (ctaNodes.drop 4), .code []], waits := [0], gridPhase := 1 }
def withCtl (Z : BlockState) (c : String) (a b : Int) : BlockState :=
  ((Z.setReg s!"__triton_dist_control_{c}_start" .int [] (Tile.scalar a)).setReg
    s!"__triton_dist_control_{c}_stop" .int [] (Tile.scalar b)).setReg
    s!"__triton_dist_control_{c}_step" .nat [] (Tile.scalar 1)
def withSite3 (Z : BlockState) (p : Int) : BlockState :=
  (Z.setReg "__triton_dist_site3_arg0" .ptr [] (Tile.scalar (ptr "symm"))).setReg
    "__triton_dist_site3_arg1" .int [] (Tile.scalar p)
def withSite4 (Z : BlockState) : BlockState :=
  (Z.setReg "__triton_dist_site4_arg0" .ptr [] (Tile.scalar (ptr "grid"))).setReg
    "__triton_dist_site4_arg1" .bool [] (Tile.scalar Bool.true)
def handoffNodes : List Node :=
  match (ctaNodes[5]? : Option Node) with
  | some (.branch _ yes _) => yes
  | _ => []
def kC : Cursor := { work := [.code (ctaNodes.drop 4), .code []], waits := [0], gridPhase := 1 }
def kD : Cursor :=
  { work := [.code (handoffNodes.drop 1), .code [], .code []], waits := [0], gridPhase := 1, regionRound := 1 }
def kE : Cursor := { work := [.code [], .code [], .code []], waits := [0], gridPhase := 1, regionRound := 1 }
def gEntry (r : Nat) : SiteGroup := { head := .mk (ctaEntry perCta ⟨r, [0]⟩) none }
def gExit (r : Nat) : SiteGroup := { head := .mk (ctaExit perCta ⟨r, [0]⟩ 1 2) none }
def withCond (Z : BlockState) : BlockState :=
  Z.setReg "__triton_dist_control_12_condition" .bool [] (Tile.scalar Bool.true)

def assignT (d : TileDType) (sh : TileShape) (n : RegName) (e : Op d sh) (s : BlockState) : BlockState :=
  s.setReg n d sh ((evalOp e s).getD ⟨fun _ => BlockState.defaultCarrier d⟩)

/-- The masked pointer store of `simpleStmt`. -/
def storeT (d : TileDType) (sh : TileShape) (p : Op .ptr sh) (v : Op d sh) (m : Op .bool sh)
    (s : BlockState) : BlockState :=
  match evalOp v s, evalOp m s, evalOp p s with
  | some values, some masks, some ptrs =>
    (TileShape.allIndices sh).foldl
      (fun acc i => let q := ptrs.data i
        if masks.data i then acc.writeMemTyped d q.1 q.2 (values.data i) else acc) s
  | _, _, _ => s

/-- `simpleStmt` as a total function. Each register write is visible without
evaluating its operand, and a store changes only `mem`, so reading a register
walks the writes by name only. -/
def stepT (st : Stmt) (s : BlockState) : BlockState :=
  match st with
  | .assign d sh n e => assignT d sh n e s
  | .store d sh (.ptr p) v (.mask m) => { s with mem := (storeT d sh p v m s).mem }
  | .forRange idx a _ _ [.assign d sh n e] => assignT d sh n e (s.setReg idx .nat [] (Tile.scalar a))
  | _ => s

theorem eta_of_fields {t s : BlockState} (h1 : t.regs = s.regs) (h2 : t.pids = s.pids)
    (h3 : t.undef = s.undef) (h4 : t.numPids = s.numPids) : t = { s with mem := t.mem } := by
  cases t; cases s; simp_all

theorem fold_eta (d : TileDType) (sh : TileShape) (l : List (TileIndex sh)) (c : TileIndex sh → Bool)
    (f : TileIndex sh → RegionName × Nat) (g : TileIndex sh → TileCarrier d) (s : BlockState) :
    let t := l.foldl (fun acc i => if c i then acc.writeMemTyped d (f i).1 (f i).2 (g i) else acc) s
    t = { s with mem := t.mem } := by
  intro t
  have key : t.regs = s.regs ∧ t.pids = s.pids ∧ t.undef = s.undef ∧ t.numPids = s.numPids := by
    induction l generalizing s with
    | nil => exact ⟨rfl, rfl, rfl, rfl⟩
    | cons i l ih =>
      obtain ⟨h1, h2, h3, h4⟩ := ih (if c i then s.writeMemTyped d (f i).1 (f i).2 (g i) else s)
      refine ⟨h1.trans ?_, h2.trans ?_, h3.trans ?_, h4.trans ?_⟩ <;> split <;>
        first | rfl | (funext x y z; simp) | (funext x y; simp) | simp
  exact eta_of_fields key.1 key.2.1 key.2.2.1 key.2.2.2

theorem storeT_eta (d sh p v m s) : storeT d sh p v m s = { s with mem := (storeT d sh p v m s).mem } := by
  unfold storeT
  split
  · rename_i values masks ptrs _ _ _
    exact fold_eta d sh _ (fun i => masks.data i) (fun i => ptrs.data i) (fun i => values.data i) s
  · rfl

/-- The state after `code`. -/
def runT : List Stmt → BlockState → BlockState
  | [], s => s
  | st :: rest, s => runT rest (stepT st s)

theorem simpleAssign_total {d sh n e s t} (h : simpleAssign d sh n e s = some t) : t = assignT d sh n e s := by
  unfold simpleAssign at h
  cases he : evalOp e s with
  | none => rw [he] at h; cases h
  | some v => rw [he] at h; cases h; simp [assignT, he]

theorem simpleStmt_total {st : Stmt} {s t : BlockState} (h : simpleStmt st s = some t) : t = stepT st s := by
  unfold simpleStmt at h
  split at h
  · exact simpleAssign_total h
  · rename_i d sh p v m
    simp only [stepT]
    rw [← storeT_eta]
    unfold storeT
    cases hv : evalOp v s <;> cases hm : evalOp m s <;> cases hp : evalOp p s <;>
      simp [hv, hm, hp] at h ⊢ <;> exact h.symm
  · split at h
    · exact simpleAssign_total h
    · cases h
  · cases h

theorem simpleStmts_total {code : List Stmt} {s t : BlockState} (h : simpleStmts code s = some t) :
    t = runT code s := by
  induction code generalizing s with
  | nil => cases h; rfl
  | cons st rest ih =>
    simp only [simpleStmts] at h
    cases hs : simpleStmt st s with
    | none => rw [hs] at h; cases h
    | some u =>
      rw [hs, Option.bind_some] at h
      rw [runT, ← simpleStmt_total hs]; exact ih h

theorem run_sound {code : List Stmt} {s : BlockState} (h : (simpleStmts code s).isSome = Bool.true) :
    stepStmts code s = some (runT code s) := by
  cases hs : simpleStmts code s with
  | none => rw [hs] at h; cases h
  | some t => rw [simpleStmts_sound hs, simpleStmts_total hs]

section states
variable (r : Nat) (m : RegionName → Nat → MemCell)
def sA := runT codeA (ctaInit r m)
def y5 := runT cSite0Res (sA r m)
def y6 := runT (nodeCode chunkNodes 2) (y5 r m)
def y7 := runT cSite1Res (y6 r m)
def y8 := runT (nodeCode chunkNodes 4) (y7 r m)
def y9 := runT cSite2Res (y8 r m)
def z10 := runT ((nodeCode chunkNodes 6).take 1) (y9 r m)
def y11 := runT (cBindPeer 0) (withCtl (z10 r m) "8_0_12" 0 2)
def z12 := runT ((nodeCode peerNodes 0).take 4) (y11 r m)
def y13 := runT (cSite3Res r 0) (withSite3 (z12 r m) 0)
def y14 := runT (nodeCode peerNodes 2) (y13 r m)
def y15 := runT (cBindPeer 1) (y14 r m)
def z16 := runT ((nodeCode peerNodes 0).take 4) (y15 r m)
def y17 := runT (cSite3Res r 1) (withSite3 (z16 r m) 1)
def y18 := runT (nodeCode peerNodes 2) (y17 r m)
/-- The state at the grid-barrier arrival. -/
def sArrive := withSite4 (y18 r m)
end states

set_option maxHeartbeats 8000000 in
/-- Cut B: from the resumed cursor after the chunk-ready wait to the grid-barrier
arrival, for any states its code blocks reach (one premise per block). -/
theorem cutB_aux (r : Fin 2)
    (S Y5 Y6 Y7 Y8 Y9 Z10 Y11 Z12 Y13 Y14 Y15 Z16 Y17 Y18 Z19 : BlockState)
    (h5 : stepStmts cSite0Res S = some Y5)
    (h6 : stepStmts (nodeCode chunkNodes 2) Y5 = some Y6)
    (h7 : stepStmts cSite1Res Y6 = some Y7)
    (h8 : stepStmts (nodeCode chunkNodes 4) Y7 = some Y8)
    (h9 : stepStmts cSite2Res Y8 = some Y9)
    (h10 : stepStmts (nodeCode chunkNodes 6) Y9 = some (withCtl Z10 "8_0_12" 0 2))
    (h11 : stepStmts (cBindPeer 0) (withCtl Z10 "8_0_12" 0 2) = some Y11)
    (h12 : stepStmts (nodeCode peerNodes 0) Y11 = some (withSite3 Z12 0))
    (h13 : stepStmts (cSite3Res r 0) (withSite3 Z12 0) = some Y13)
    (h14 : stepStmts (nodeCode peerNodes 2) Y13 = some Y14)
    (h15 : stepStmts (cBindPeer 1) Y14 = some Y15)
    (h16 : stepStmts (nodeCode peerNodes 0) Y15 = some (withSite3 Z16 1))
    (h17 : stepStmts (cSite3Res r 1) (withSite3 Z16 1) = some Y17)
    (h18 : stepStmts (nodeCode peerNodes 2) Y17 = some Y18)
    (h19 : stepStmts (nodeCode ctaNodes 2) Y18 = some (withSite4 Z19)) :
    (kA.prepare (runArgs r) S).map (fun c => (c.evaluated.state, c.next)) =
      some (withSite4 Z19, some (gArrive r, kB r)) := by
  fin_cases r
  all_goals
    step_chunks h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, h16, h17, h18, h19
    rfl'
theorem cutC (r : Fin 2) (b : BlockState) :
    (kB r).prepare (runArgs r) b = some ⟨⟨b, []⟩, some (gGridWait r, kC)⟩ := by
  fin_cases r <;> rfl'
theorem cutD (r : Fin 2) (b Z : BlockState)
    (h : stepStmts (nodeCode ctaNodes 4) b = some (withCond Z)) :
    (kC.prepare (runArgs r) b).map (fun c => (c.evaluated.state, c.next)) =
      some (withCond Z, some (gEntry r, kD)) := by
  fin_cases r
  all_goals
    step_chunks h
    rfl'
theorem cutE (r : Fin 2) (b : BlockState) :
    kD.prepare (runArgs r) b = some ⟨⟨b, []⟩, some (gExit r, kE)⟩ := by
  fin_cases r <;> rfl'
theorem cutF (r : Fin 2) (b : BlockState) :
    kE.prepare (runArgs r) b = some ⟨⟨b, []⟩, none⟩ := by
  fin_cases r <;> rfl'
set_option maxHeartbeats 2000000 in
theorem cutA (r : Fin 2) (m : RegionName → Nat → MemCell) :
    consumer.start.prepare (runArgs r) (ctaInit r m) =
      some ⟨⟨runT codeA (ctaInit r m), codeA⟩, some (gReady r, kA)⟩ := by
  fin_cases r <;> rfl'

/-! ### The code blocks on the launch registers -/

theorem p5 (r : Fin 2) m : stepStmts cSite0Res (sA r m) = some (y5 r m) := by fin_cases r <;> exact run_sound (by rfl')
theorem p6 (r : Fin 2) m : stepStmts (nodeCode chunkNodes 2) (y5 r m) = some (y6 r m) := by fin_cases r <;> exact run_sound (by rfl')
theorem p7 (r : Fin 2) m : stepStmts cSite1Res (y6 r m) = some (y7 r m) := by fin_cases r <;> exact run_sound (by rfl')
theorem p8 (r : Fin 2) m : stepStmts (nodeCode chunkNodes 4) (y7 r m) = some (y8 r m) := by fin_cases r <;> exact run_sound (by rfl')
theorem p9 (r : Fin 2) m : stepStmts cSite2Res (y8 r m) = some (y9 r m) := by fin_cases r <;> exact run_sound (by rfl')
theorem p10 (r : Fin 2) m : stepStmts (nodeCode chunkNodes 6) (y9 r m) = some (withCtl (z10 r m) "8_0_12" 0 2) := by
  fin_cases r <;> exact simpleStmts_sound (by rfl')
theorem p11 (r : Fin 2) m : stepStmts (cBindPeer 0) (withCtl (z10 r m) "8_0_12" 0 2) = some (y11 r m) := by fin_cases r <;> exact run_sound (by rfl')
theorem p12 (r : Fin 2) m : stepStmts (nodeCode peerNodes 0) (y11 r m) = some (withSite3 (z12 r m) 0) := by
  fin_cases r <;> exact simpleStmts_sound (by rfl')
theorem p13 (r : Fin 2) m : stepStmts (cSite3Res r 0) (withSite3 (z12 r m) 0) = some (y13 r m) := by fin_cases r <;> exact run_sound (by rfl')
theorem p14 (r : Fin 2) m : stepStmts (nodeCode peerNodes 2) (y13 r m) = some (y14 r m) := by fin_cases r <;> exact run_sound (by rfl')
theorem p15 (r : Fin 2) m : stepStmts (cBindPeer 1) (y14 r m) = some (y15 r m) := by fin_cases r <;> exact run_sound (by rfl')
theorem p16 (r : Fin 2) m : stepStmts (nodeCode peerNodes 0) (y15 r m) = some (withSite3 (z16 r m) 1) := by
  fin_cases r <;> exact simpleStmts_sound (by rfl')
theorem p17 (r : Fin 2) m : stepStmts (cSite3Res r 1) (withSite3 (z16 r m) 1) = some (y17 r m) := by fin_cases r <;> exact run_sound (by rfl')
theorem p18 (r : Fin 2) m : stepStmts (nodeCode peerNodes 2) (y17 r m) = some (y18 r m) := by fin_cases r <;> exact run_sound (by rfl')
theorem p19 (r : Fin 2) m : stepStmts (nodeCode ctaNodes 2) (y18 r m) = some (sArrive r m) := by
  fin_cases r <;> exact simpleStmts_sound (by rfl')
theorem p20 (r : Fin 2) m : stepStmts (nodeCode ctaNodes 4) (sArrive r m) = some (withCond (sArrive r m)) := by
  fin_cases r <;> exact simpleStmts_sound (by rfl')

/-! ### The CTA trace -/

theorem cutB (r : Fin 2) (m : RegionName → Nat → MemCell) :
    (kA.prepare (runArgs r) (sA r m)).map (fun c => (c.evaluated.state, c.next)) =
      some (sArrive r m, some (gArrive r, kB r)) :=
  cutB_aux r (sA r m) (y5 r m) (y6 r m) (y7 r m) (y8 r m) (y9 r m) (z10 r m) (y11 r m) (z12 r m)
    (y13 r m) (y14 r m) (y15 r m) (z16 r m) (y17 r m) (y18 r m) (y18 r m)
    (p5 r m) (p6 r m) (p7 r m) (p8 r m) (p9 r m) (p10 r m) (p11 r m) (p12 r m) (p13 r m)
    (p14 r m) (p15 r m) (p16 r m) (p17 r m) (p18 r m) (p19 r m)

theorem traceStates_cut {args : LaunchArgs} {pc k : Cursor} {s s' : BlockState} {g : SiteGroup}
    {n : Nat} (h : (pc.prepare args s).map (fun c => (c.evaluated.state, c.next)) = some (s', some (g, k))) :
    traceStates args pc s (n + 1) =
      (traceStates args (k.resume g [none]) s' n).map
        (fun t => (g.head.event, g.tail.map (·.event), s') :: t) := by
  cases hp : pc.prepare args s with
  | none => rw [hp] at h; cases h
  | some cut =>
    rw [hp] at h
    simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, hn⟩ := h
    rw [traceStates, hp]
    simp only [bind, Option.bind_some, hn]
    cases traceStates args (k.resume g [none]) cut.evaluated.state n <;> rfl

theorem traceStates_end {args : LaunchArgs} {pc : Cursor} {s : BlockState} {n : Nat}
    (h : (pc.prepare args s).map (·.next) = some none) : traceStates args pc s (n + 1) = some [] := by
  cases hp : pc.prepare args s with
  | none => rw [hp] at h; cases h
  | some cut =>
    rw [hp] at h
    simp only [Option.map_some, Option.some.injEq] at h
    rw [traceStates, hp]
    simp only [bind, Option.bind_some, h]
    rfl

theorem resume_plain (pc : Cursor) (g : SiteGroup) (h : g.readLane = none) : pc.resume g [none] = pc := by
  simp [Cursor.resume, h]

/-- The groups and cut states of the CTA of rank `r`, from the launch registers
with any memory `m`. -/
theorem cta_states (r : Fin 2) (m : RegionName → Nat → MemCell) :
    traceStates (runArgs r) consumer.start (ctaInit r m) 6 =
      some [((gReady r).head.event, [], sA r m), ((gArrive r).head.event, [], sArrive r m),
        ((gGridWait r).head.event, [], sArrive r m), ((gEntry r).head.event, [], withCond (sArrive r m)),
        ((gExit r).head.event, [], withCond (sArrive r m))] := by
  rw [traceStates_cut (s' := sA r m) (by rw [cutA]; rfl), resume_plain _ (gReady r) rfl, traceStates_cut (cutB r m),
    resume_plain _ (gArrive r) rfl, traceStates_cut (s' := sArrive r m) (by rw [cutC]; rfl), resume_plain _ (gGridWait r) rfl,
    traceStates_cut (cutD r _ _ (p20 r m)), resume_plain _ (gEntry r) rfl,
    traceStates_cut (s' := withCond (sArrive r m)) (by rw [cutE]; rfl), resume_plain _ (gExit r) rfl, traceStates_end (by rw [cutF]; rfl)]
  rfl

/-- The events of each group the CTA of rank `r` emits. -/
def ctaTrace (r : Nat) (m : RegionName → Nat → MemCell) : Option (List (Event × List Event)) :=
  (traceStates (runArgs r) consumer.start (ctaInit r m) 6).map (·.map fun x => (x.1, x.2.1))

theorem cta_trace (r : Fin 2) (m : RegionName → Nat → MemCell) : ctaTrace r m = some (ctaGroups r) := by
  rw [ctaTrace, cta_states]; rfl

/-- Peer `p`'s copy of the symmetric buffer, as seen from rank `r`. -/
def symmView (r p : Nat) : RegionName := ViewName.ofSpace (.cta ⟨r, [0]⟩) (.global p) "symm"

/-- Input row `i` of the FP16 input (`TOPK = 2` rows per token). -/
def inputAt (m : RegionName → Nat → MemCell) (i : Nat) : TileCarrier .fp16 :=
  ({ (default : BlockState) with mem := m }).readMemAs .fp16 "input" i

/-- The FP16 cell holding the top-k sum of rows `2p` and `2p + 1`. -/
def topkCell (m : RegionName → Nat → MemCell) (p : Nat) : MemCell :=
  MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue
    (NumericDType.fp16.add (inputAt m (2 * p)) (inputAt m (2 * p + 1)))))

/-! ### The peer stores -/

def idx11 : TileIndex [1, 1] := (⟨0, by omega⟩, ⟨0, by omega⟩, PUnit.unit)

theorem allIndices11 : TileShape.allIndices [1, 1] = [idx11] := by rfl'

theorem tile11_eq {d : TileDType} {t : Tile d [1, 1]} {v : TileCarrier d} (h : t.data idx11 = v) :
    t = ⟨fun _ => v⟩ := by
  cases t with | mk f =>
  congr 1; funext ⟨⟨i, hi⟩, ⟨j, hj⟩, u⟩; cases u
  have hi0 : i = 0 := by omega
  have hj0 : j = 0 := by omega
  subst hi0; subst hj0; exact h

theorem reg_tile11 {s : BlockState} {d : TileDType} {n : RegName} {x : TileCarrier d}
    (h : (s.regs d [1, 1] n).map (·.data idx11) = some x) : evalOp (.ref d [1, 1] n) s = some ⟨fun _ => x⟩ := by
  have he : evalOp (.ref d [1, 1] n) s = s.regs d [1, 1] n := by rw [evalOp]
  rw [he]
  cases hs : s.regs d [1, 1] n with
  | none => rw [hs] at h; cases h
  | some t => rw [hs] at h; exact congrArg some (tile11_eq (Option.some.inj h))

/-- The output store of the peer block (pin 614). -/
def peerStore (s : BlockState) : BlockState :=
  storeT .fp16 [1, 1] (.ref .ptr [1, 1] "output_ptrs") (.ref .fp16 [1, 1] "reduced_topk")
    (.ref .bool [1, 1] "mask") s

theorem storeT_hit {s : BlockState} {x : TileCarrier .fp16} {reg : RegionName} {off : Nat}
    (hv : (s.regs .fp16 [1, 1] "reduced_topk").map (·.data idx11) = some x)
    (hm : (s.regs .bool [1, 1] "mask").map (·.data idx11) = some Bool.true)
    (hp : (s.regs .ptr [1, 1] "output_ptrs").map (·.data idx11) = some (reg, off)) :
    (peerStore s).mem reg off = MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue x)) := by
  unfold peerStore storeT
  rw [reg_tile11 hv, reg_tile11 hm, reg_tile11 hp, allIndices11]
  simp [BlockState.writeMemTyped, BlockState.writeMemAs]

theorem storeT_miss {s : BlockState} {x : TileCarrier .fp16} {reg reg' : RegionName} {off off' : Nat}
    (hv : (s.regs .fp16 [1, 1] "reduced_topk").map (·.data idx11) = some x)
    (hm : (s.regs .bool [1, 1] "mask").map (·.data idx11) = some Bool.true)
    (hp : (s.regs .ptr [1, 1] "output_ptrs").map (·.data idx11) = some (reg', off'))
    (hne : reg ≠ reg') : (peerStore s).mem reg off = s.mem reg off := by
  unfold peerStore storeT
  rw [reg_tile11 hv, reg_tile11 hm, reg_tile11 hp, allIndices11]
  simp [BlockState.writeMemTyped, BlockState.writeMemAs, hne]

/-- Reduces the FP16 sum to its two summands, so that neither side unfolds `NumericDType.add`. -/
theorem add_congr {X : Option (TileCarrier .fp16)} {a b A B : TileCarrier .fp16}
    (h : X = some (NumericDType.fp16.add A B)) (ha : A = a) (hb : B = b) :
    X = some (NumericDType.fp16.add a b) := by
  subst ha hb; exact h

theorem runT_append (l₁ l₂ : List Stmt) (s : BlockState) : runT (l₁ ++ l₂) s = runT l₂ (runT l₁ s) := by
  induction l₁ generalizing s with
  | nil => rfl
  | cons st rest ih => exact ih _

/-- Statements that write registers only. -/
def regsOnly : Stmt → Bool
  | .assign .. => Bool.true
  | .forRange _ _ _ _ [.assign ..] => Bool.true
  | _ => Bool.false

theorem runT_mem {l : List Stmt} (h : l.all regsOnly = Bool.true) (s : BlockState) : (runT l s).mem = s.mem := by
  induction l generalizing s with
  | nil => rfl
  | cons st rest ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [runT, ih h.2]
    unfold regsOnly at h
    split at h
    · rfl
    · rfl
    · exact absurd h.1 (by simp)

def storeStmt : Stmt :=
  .store .fp16 [1, 1] (.ptr (.ref .ptr [1, 1] "output_ptrs")) (.ref .fp16 [1, 1] "reduced_topk")
    (.mask (.ref .bool [1, 1] "mask"))

theorem peer2_split : nodeCode peerNodes 2 = (nodeCode peerNodes 2).take 14 ++ [storeStmt] := by rfl'

/-- The state before the output store of a peer block entered in `s`. -/
def preStore (s : BlockState) : BlockState := runT ((nodeCode peerNodes 2).take 14) s

theorem peer2_mem (s : BlockState) : (runT (nodeCode peerNodes 2) s).mem = (peerStore (preStore s)).mem := by
  rw [peer2_split, runT_append]; rfl

theorem pre_regsOnly : ((nodeCode peerNodes 2).take 14).all regsOnly = Bool.true := by rfl'
theorem peer0_regsOnly : ((nodeCode peerNodes 0).take 4).all regsOnly = Bool.true := by rfl'

theorem setReg_mem (s : BlockState) (n : RegName) (d : TileDType) (sh : TileShape) (v : Tile d sh) :
    (s.setReg n d sh v).mem = s.mem := rfl

theorem pre1_mem (r : Nat) (m : RegionName → Nat → MemCell) : (preStore (y17 r m)).mem = (y14 r m).mem := by
  rw [preStore, runT_mem pre_regsOnly, y17, runT_mem rfl, withSite3, setReg_mem, setReg_mem, z16,
    runT_mem peer0_regsOnly, y15, runT_mem rfl]

set_option maxHeartbeats 4000000 in
theorem pre_sum0 (r : Fin 2) (m : RegionName → Nat → MemCell) :
    ((preStore (y13 r m)).regs .fp16 [1, 1] "reduced_topk").map (·.data idx11) =
      some (NumericDType.fp16.add (inputAt m 0) (inputAt m 1)) := by
  fin_cases r <;> exact add_congr (by rfl') (by rfl') (by rfl')

-- The loads of the second block read through the first block's store.
set_option maxHeartbeats 40000000 in
theorem pre_sum1 (r : Fin 2) (m : RegionName → Nat → MemCell) :
    ((preStore (y17 r m)).regs .fp16 [1, 1] "reduced_topk").map (·.data idx11) =
      some (NumericDType.fp16.add (inputAt m 2) (inputAt m 3)) := by
  fin_cases r <;> exact add_congr (by rfl') (by rfl') (by rfl')

set_option maxHeartbeats 2000000 in
theorem pre_mask (r : Fin 2) (m : RegionName → Nat → MemCell) :
    ((preStore (y13 r m)).regs .bool [1, 1] "mask").map (·.data idx11) = some Bool.true ∧
    ((preStore (y17 r m)).regs .bool [1, 1] "mask").map (·.data idx11) = some Bool.true := by
  fin_cases r <;> exact ⟨by rfl', by rfl'⟩

set_option maxHeartbeats 2000000 in
theorem pre_ptr (r : Fin 2) (m : RegionName → Nat → MemCell) :
    ((preStore (y13 r m)).regs .ptr [1, 1] "output_ptrs").map (·.data idx11) =
      some ((symmView r 0, (r : Nat)) : TileCarrier .ptr) ∧
    ((preStore (y17 r m)).regs .ptr [1, 1] "output_ptrs").map (·.data idx11) =
      some ((symmView r 1, (r : Nat)) : TileCarrier .ptr) := by
  fin_cases r <;> exact ⟨by rfl', by rfl'⟩

theorem symmView_ne (r : Fin 2) : symmView r 0 ≠ symmView r 1 := by
  fin_cases r <;> decide

/-- The arrival state `sArrive` holds the FP16 sum of rows `2p` and `2p + 1` in peer `p`'s `symm[r]`. -/
theorem sArrive_store (r p : Fin 2) (m : RegionName → Nat → MemCell) :
    (sArrive r m).mem (symmView r p) r = topkCell m p := by
  rw [sArrive, withSite4, setReg_mem, setReg_mem, y18, peer2_mem]
  rcases (show p = 0 ∨ p = 1 by omega) with rfl | rfl
  · change (peerStore (preStore (y17 r m))).mem (symmView r 0) r = topkCell m 0
    rw [storeT_miss (pre_sum1 r m) (pre_mask r m).2 (pre_ptr r m).2 (symmView_ne r), pre1_mem,
      y14, peer2_mem, storeT_hit (pre_sum0 r m) (pre_mask r m).1 (pre_ptr r m).1]
    rfl
  · change (peerStore (preStore (y17 r m))).mem (symmView r 1) r = topkCell m 1
    rw [storeT_hit (pre_sum1 r m) (pre_mask r m).2 (pre_ptr r m).2]
    rfl

/-- At the grid-barrier arrival (the second cut of `cta_states`), rank `r` has
stored into peer `p`'s `symm[r]` the FP16 sum of its input rows `2p` and
`2p + 1` (pin 595-614). -/
theorem peer_store (r p : Fin 2) (m : RegionName → Nat → MemCell) :
    ((traceStates (runArgs r) consumer.start (ctaInit r m) 6).bind (·[1]?)).map
      (fun x => x.2.2.mem (symmView r p) r) = some (topkCell m p) := by
  rw [cta_states]; exact congrArg some (sArrive_store r p m)

/-! ### Non-vacuous instances and audits -/

/-- Rank 1's CTA emits exactly the five groups on a launch whose memory cells are all `nat 0`. -/
example : (ctaTrace 1 (fun _ _ => MemCell.of .nat 0)).map (·.length) = some 5 := by
  rw [show ctaTrace 1 _ = _ from cta_trace 1 _]; rfl

/-- Rank 0 stores the sum of rows 2 and 3 into peer 1's `symm[0]`. -/
example (m : RegionName → Nat → MemCell) :
    ((traceStates (runArgs 0) consumer.start (ctaInit 0 m) 6).bind (·[1]?)).map
      (fun x => x.2.2.mem (symmView 0 1) 0) = some (topkCell m 1) :=
  peer_store 0 1 m

#axiomsClean cta_trace
#axiomsClean peer_store
#print_trust_assumptions cta_trace
#print_trust_assumptions peer_store

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerCta
