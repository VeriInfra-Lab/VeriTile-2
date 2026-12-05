import bench.dist.tutorials.T01.Proofs.ItemCursors
import bench.dist.tutorials.T01.Proofs.FirstHandoff

/-! T01 pointer registers at the selected iteration. The signed int64 wait
accepts each source threshold before producing its continuation. -/

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Bench.T01.Fixed.Iteration
open private actualPointerWork pointerWork waitCut codeOf from bench.dist.tutorials.T01.Proofs.ItemCursors
set_option maxRecDepth 60000
set_option maxHeartbeats 400000
noncomputable section
private def cutAtIndex (prod : Bool) (r pid idx : Nat) :=
  let l := src prod 2 r
  let bind := Stmt.assign .int [] "i" (.constInt idx)
  let pc : Cursor := {(body 2 r).start with work := [.code [.code l.prologue],.iterations [bind] l.nodes]}
  pc.prepare (launchArgs .eq 2 r pid) (entryState pid)

private def afterResult (prod : Bool) (results : List (Option MemCell)) (opt : Option CutResult) : Option (List Work) := do
  let (group,cont) ← (← opt).next
  let fst :: bind :: .code more :: _ := (cont.resume group results).work | none
  let d := if prod then 6 else 2
  let last ← more[d]?
  return [fst,bind,.code (more.take d ++ [.code ((codeOf last).take 1)])]

/-- Work returned by the selected source wait through its last pointer binding
before the payload load. The scheduler supplies the observed result list. -/
def resumedPointerWork (prod : Bool) (r : Fin 2) (i : Fin inputItems) (results : List (Option MemCell)) :=
  afterResult prod results (waitCut prod r i)
private theorem fromIndex (prod : Bool) (r : Fin 2) (i : Fin inputItems) (results : List (Option MemCell)) :
    resumedPointerWork prod r i results = afterResult prod results (cutAtIndex prod r (owner prod i) i) := by
  unfold resumedPointerWork waitCut; rw [source_item]; rfl

open private visitNodes visitNode visitIterations visitWork visitSite Advance Advance.more Advance.cut
  Prefix.run stepPrefixCode lowerSite scalarResult writeCode from VeriTile.Dist.Frontend.TritonDist.Segments

private def cutIndex (prod : Bool) := if prod then 3 else 1

open private noAtomicStmt stepPrefixStmt from VeriTile.Dist.Frontend.TritonDist.Segments
private def putIndex (p : Prefix) (i : Nat) : Prefix :=
  ⟨p.state.setReg "i" .int [] (Tile.scalar i),p.code ++ [.assign .int [] "i" (.constInt i)]⟩
private theorem runIndex (p : Prefix) (i : Nat) :
    Prefix.run p [.assign .int [] "i" (.constInt i)] = some (putIndex p i) := by
  simp only [Prefix.run,noAtomicStmts,noAtomicStmt,stepPrefixCode,stepPrefixStmt,evalOp,putIndex]
  rfl

private def initialPrefix (prod : Bool) (r pid : Nat) :=
  (Prefix.run ⟨entryState pid,[]⟩ (src prod 2 r).prologue).getD ⟨entryState pid,[]⟩
private def restPrefix (prod : Bool) (r pid idx : Nat) : Option Advance :=
  visitNodes (launchArgs .eq 2 r pid) ((src prod 2 r).nodes.take (cutIndex prod))
    (putIndex (initialPrefix prod r pid) idx) ({(body 2 r).start with work := [], returned := none} : Cursor)
private def waitSite (prod : Bool) (r : Nat) :=
  match (src prod 2 r).nodes[cutIndex prod]? with
  | some (.site site) => some site
  | _ => none

private def site (prod : Bool) (r : Nat) := (waitSite prod r).get (by cases prod <;> rfl')

private def restPair (prod : Bool) (r pid i : Nat) : Prefix × Cursor :=
  match restPrefix prod r pid i with
  | some (Advance.more p k) => (p,k)
  | _ => (⟨entryState pid,[]⟩,(body 2 r).start)
-- Scalar form of the signed truncating division emitted for queue_repeat.
private def rawGen (i : Nat) : Int :=
  if ((i:Int)+0) < 0 then 0 - ((0-((i:Int)+0))/(0+32)) else ((i:Int)+0)/(0+32)
private def rawThr (prod : Bool) (i : Nat) : Int :=
  if prod then rawGen i * 2 else rawGen i * 2 + 1
private def word (prod : Bool) (i : Nat) := if prod then i / 32 * 2 else i / 32 * 2 + 1
private theorem rawGood (prod : Bool) (i : Nat) : rawThr prod i = ↑(word prod i) := by
  cases prod <;> simp [rawThr,rawGen,word,Int.natCast_ediv]

open private lowerDL scalarAddress operandNat scalarNat CallSite.checkedReading reordered singleton from VeriTile.Dist.Frontend.TritonDist.Segments
private def args (r pid : Nat) := launchArgs .eq 2 r pid
private def ctx (prod : Bool) (r pid i : Nat) : DL.CallContext :=
  let s := site prod r
  let p := (restPair prod r pid i).1.state
  {agent := (args r pid).agent, numRanks := 2, blockSize := 0, symmetric := (args r pid).symmetric,
   evalAddr := scalarAddress p s (args r pid), evalNat := operandNat p s,
   signalRegion := fun addr => (CallSite.checkedReading s (args r pid).signalRegion addr).join}
private def inputs (prod : Bool) (r : Nat) : Lean.Syntax × Lean.Syntax × Lean.Syntax :=
  match (site prod r).call with
  | .dl (.wait ptr count threshold _ _) => (ptr,count,threshold)
  | _ => (.missing,.missing,.missing)

private def ptrReg (p : Bool) := if p then "__triton_dist_site0_arg0" else "__triton_dist_site9_arg0"
-- Reuse the actual offset when showing that the source wait names signed signal storage.
private def off (p : Bool) (r pid i : Nat) : Nat :=
   (((restPair p r pid i).1.state.regs .ptr [] (ptrReg p)).getD (Tile.scalar ("",0))).data PUnit.unit |>.2
private def addr (prod : Bool) (r pid i : Nat) : Addr :=
  ⟨.global (if prod then (r+1)%2 else r),"signal", off prod r pid i⟩
private def recv (prod : Bool) (i : Nat) : Option Nat :=
  if rawThr prod i < 0 then none else some (rawThr prod i).toNat
private def tag (p : Bool) (r pid : Nat) :=
  if p then ViewName.ofSpace (.cta ⟨r,[pid]⟩) (.global ((r+1)%2)) "signal" else "signal"
open private CallSite.operandType operandAddress operandValue pointerAddr readOperand from VeriTile.Dist.Frontend.TritonDist.Segments
private theorem ptr_from (p : Bool) (r : Nat) :
    CallSite.operandType (site p r) (inputs p r).1 = some ⟨ptrReg p,.ptr,[]⟩ := by cases p <;> rfl'
private theorem addr_of_reg (p : Bool) (r pid : Nat) (s : BlockState) (off : Nat)
    (h : s.regs .ptr [] (ptrReg p) = some (Tile.scalar (tag p r pid,off)))
    (resolution : ViewName.address (args r pid).agent (tag p r pid) off =
      ⟨.global (if p then (r+1)%2 else r),"signal",off⟩) :
    scalarAddress s (site p r) (args r pid) (inputs p r).1 =
      some ⟨.global (if p then (r+1)%2 else r),"signal",off⟩ := by
  have access : AccessibleAt (args r pid).symmetric (args r pid).agent
      ⟨.global (if p then (r+1)%2 else r),"signal",off⟩ := ⟨trivial,Or.inr rfl⟩
  simp only [scalarAddress,operandAddress,operandValue,ptr_from,readOperand,h,bind,Option.bind_some]
  change ((do
    guard (AccessibleAt (args r pid).symmetric (args r pid).agent (ViewName.address (args r pid).agent (tag p r pid) off))
    return ViewName.address (args r pid).agent (tag p r pid) off) : Option Addr) = _
  rw [resolution]
  simp [access]
open private ViewName.unpack from VeriTile.Dist.State
private theorem resolved (p : Bool) (r pid o : Nat) :
    ViewName.address (args r pid).agent (tag p r pid) o =
      ⟨.global (if p then (r+1)%2 else r),"signal",o⟩ := by
  cases p
  · change ViewName.address (.cta ⟨r,[pid]⟩) "signal" o = ⟨.global r,"signal",o⟩
    have h : ViewName.unpack "signal" = (0,("signal":RegionName)) := by decide
    simp only [ViewName.address,h]
    rfl
  · exact ViewName.address_name (.cta ⟨r,[pid]⟩) _
      (ViewName.visible_global (.cta ⟨r,[pid]⟩) ((r+1)%2) "signal" o)
private theorem layout (p : Bool) (r pid i o : Nat) :
    (ctx p r pid i).signalRegion {addr p r pid i with offset := o} = some .int64 := by
  change (CallSite.checkedReading (site p r) (args r pid).signalRegion ⟨.global (if p then (r+1)%2 else r),"signal",o⟩).join = _
  cases p <;> rfl'
private def Facts (prod : Bool) (r pid i : Nat) : Prop :=
  let c := ctx prod r pid i
  let xs := inputs prod r
  c.evalAddr xs.1 = some (addr prod r pid i) ∧ c.evalNat xs.2.1 = some 1 ∧ c.evalNat xs.2.2 = recv prod i ∧
    (∀ o, c.signalRegion {addr prod r pid i with offset := o} = some .int64)

set_option maxHeartbeats 16000000 in
private theorem inputs_at (prod : Bool) (r : Fin 2) (pid : Fin 20) (i : Nat) : Facts prod r pid i := by
  change (scalarAddress (restPair prod r pid i).1.state (site prod r) (args r pid) (inputs prod r).1 = some (addr prod r pid i)) ∧ _
  apply And.intro
  · refine addr_of_reg prod r pid (restPair prod r pid i).1.state (off prod r pid i) ?_ ?_
    · cases prod <;> fin_cases r <;> fin_cases pid <;> rfl'
    · exact resolved prod r pid _
  · refine ⟨?_,?_,layout prod r pid i⟩ <;> cases prod <;> fin_cases r <;> fin_cases pid <;> rfl'
private def call (prod : Bool) (r : Nat) : DL.Call :=
  let xs := inputs prod r
  .wait xs.1 xs.2.1 xs.2.2 .sys .acquire
private def req (prod : Bool) (r pid i : Nat) : DL.Wait :=
  ⟨addr prod r pid i,1,word prod i,.sys,.acquire⟩
private theorem loweredWait (prod : Bool) (r : Fin 2) (pid : Fin 20) (i : Fin inputItems) :
    (call prod r).lower (ctx prod r pid i) = some (.wait (req prod r pid i)) := by
  have facts := inputs_at prod r pid i
  unfold Facts at facts
  dsimp only at facts
  obtain ⟨ha,hn,ht,hr⟩ := facts
  have th : recv prod i = some (word prod i) := by simp [recv,rawGood]
  rw [th] at ht
  have hi : i.val < 2025 := i.isLt
  have fits : word prod i < 9223372036854775808 := by cases prod <;> simp only [word,↓reduceIte,Bool.false_eq_true] <;> omega
  have region (o : Nat) : VeriTile.Dist.Frontend.SignalRegion.typedOperand (ctx prod r pid i).signalRegion
      {addr prod r pid i with offset := o} (word prod i) = some (word prod i) := by
    simp [VeriTile.Dist.Frontend.SignalRegion.typedOperand, hr,
      VeriTile.Dist.Frontend.SignalRegion.Reading.limit, fits]
  have here := region (addr prod r pid i).offset
  change VeriTile.Dist.Frontend.SignalRegion.typedOperand _ (addr prod r pid i) _ = _ at here
  simp [call,DL.Call.lower,ha,hn,ht,here,req]
  rfl
private def binding (prod : Bool) (r : Nat) : Stmt :=
  (scalarResult (site prod r) (site prod r).id).getD (.assign .int [] "i" (.constInt 0))
private def group (prod : Bool) (r pid i : Nat) : SiteGroup :=
  {head := .mk ((req prod r pid i).event .eq ⟨0,by exact Nat.zero_lt_succ 0⟩) none}
private theorem loweredSite (prod : Bool) (r : Fin 2) (pid : Fin 20) (i : Fin inputItems) :
    let p := restPair prod r pid i
    lowerSite (args r pid) p.2 p.1.state (site prod r) = some (p.2,
      [.emit (group prod r pid i),.finishWait (site prod r).id,writeCode (binding prod r)]) := by
  have sc : (site prod r).call = .dl (call prod r) := by cases prod <;> rfl'
  have bd : scalarResult (site prod r) (site prod r).id = some (binding prod r) := by cases prod <;> rfl'
  dsimp only
  unfold lowerSite; rw [sc]; dsimp only; unfold lowerDL; dsimp only
  have h := loweredWait prod r pid i
  dsimp only [ctx,args,launchArgs] at h
  dsimp only [args,launchArgs]
  rw [h]
  simp only [bind,Option.bind_some,bd,pure]
  rfl'
open private append_more from bench.dist.tutorials.T01.Proofs.FirstHandoff
private def tailWork (prod : Bool) (r : Nat) :=
  [Work.finishWait (site prod r).id, writeCode (binding prod r),
   .code ((src prod 2 r).nodes.drop (cutIndex prod + 1))]
private def origin (r : Nat) : Cursor := {(body 2 r).start with work := [], returned := none}
set_option maxHeartbeats 12000000 in
private theorem nodesCut (prod : Bool) (r : Fin 2) (pid : Fin 20) (i : Fin inputItems) :
    let pair := restPair prod r pid i
    visitNodes (args r pid) (src prod 2 r).nodes (putIndex (initialPrefix prod r pid) i) (origin r) =
       some (Advance.cut pair.1 (group prod r pid i) {pair.2 with work := tailWork prod r}) := by
  have h : restPrefix prod r pid i = some (Advance.more (restPair prod r pid i).1 (restPair prod r pid i).2) := by
    cases prod <;> fin_cases r <;> fin_cases pid <;> rfl'
  change visitNodes (args r pid) _ (putIndex (initialPrefix prod r pid) i) (origin r) = _ at h
  have shape : (src prod 2 r).nodes.drop (cutIndex prod) =
      .site (site prod r) :: (src prod 2 r).nodes.drop (cutIndex prod + 1) := by cases prod <;> rfl'
  dsimp only
  conv => lhs; rw [← List.take_append_drop (cutIndex prod) (src prod 2 r).nodes,
      append_more _ _ _ _ _ _ _ h,shape]
  simp only [visitNodes,visitNode,loweredSite,bind,pure,Option.bind_some,visitSite]
  rfl'
private def resumed (prod : Bool) (r pid i : Nat) : Cursor :=
  {(restPair prod r pid i).2 with work := tailWork prod r ++ [.iterations [] (src prod 2 r).nodes]}
private def result (prod : Bool) (r pid i : Nat) : CutResult :=
  ⟨(restPair prod r pid i).1,some (group prod r pid i,resumed prod r pid i)⟩
set_option maxHeartbeats 12000000 in
private theorem cutResult (prod : Bool) (r : Fin 2) (pid : Fin 20) (i : Fin inputItems) :
    cutAtIndex prod r pid i = some (result prod r pid i) := by
  have init : visitNodes (args r pid) [.code (src prod 2 r).prologue] ⟨entryState pid,[]⟩ (origin r) =
      some (Advance.more (initialPrefix prod r pid) (origin r)) := by cases prod <;> fin_cases r <;> fin_cases pid <;> rfl'
  unfold cutAtIndex Cursor.prepare
  have simt : (body 2 r).wholeSimt = Bool.false := by rfl'
  simp only [simt,launchArgs,Agent.cta?,Agent.rankOf,Option.isSome_some,Bool.true_and,
    Body.start,Bool.not_false,Bool.true_or,Bool.and_true,guard,ite_true,bind,Option.bind_some,pure,Cursor.enter]
  simp only [show (r.val < 2) = True from propext ⟨fun _ => trivial, fun _ => r.isLt⟩,decide_true]
  change visitWork (args r pid) [.code [.code (src prod 2 r).prologue],
    .iterations [.assign .int [] "i" (.constInt i.val)] (src prod 2 r).nodes] ⟨entryState pid,[]⟩ (origin r) = _
  rw [visitWork]
  simp only [init,bind,Option.bind_some,pure]
  simp only [visitWork,visitIterations,runIndex,bind,Option.bind_some,nodesCut,pure]
  rfl'
/-- For every selected item, resuming its original source wait supplies exactly
the register and pointer work used by the quoted load replay. -/
theorem resumed_work (prod : Bool) (r : Fin 2) (i : Fin inputItems) (results : List (Option MemCell)) :
    resumedPointerWork prod r i results = pointerWork prod (src prod 2 r) := by
  have hp : owner prod i < 20 := by cases prod <;> simp only [owner,↓reduceIte,Bool.false_eq_true] <;> omega
  rw [fromIndex,cutResult prod r ⟨owner prod i,hp⟩ i]
  cases prod <;> rfl'
/-- The original local replay used a singleton placeholder. The actual returned
work is the same for all source items. -/
theorem actual_work (prod : Bool) (r : Fin 2) (i : Fin inputItems) :
    actualPointerWork prod r i = pointerWork prod (src prod 2 r) := resumed_work prod r i [none]

open private atEntry from bench.dist.tutorials.T01.Proofs.ItemCursors

/-- Prepare the pointer-binding prefix returned by the actual selected wait,
using this actor's physical memory view and its source iteration binding. -/
def beforeSourceLoad (prod : Bool) (r : Fin 2) (i : Fin inputItems) (s : DistState)
    (results : List (Option MemCell)) : Option BlockState := do
  let pid := owner prod i
  let b ← atEntry prod r pid s
  let item ← bindItem prod r i b
  let work ← resumedPointerWork prod r i results
  let pc : Cursor := {(body 2 r).start with work}
  return (← pc.prepare (launchArgs .eq 2 r pid) item).evaluated.state

/-- For every actual CTA's selected item and either rank, the resumed wait
supplies the observed source, physical queue, lane vector and memory view
at the load. This is a local replay from the selected iteration. -/
theorem actual_source_cut (prod : Bool) (r : Fin 2) (i : Fin inputItems) (s : DistState)
    (results : List (Option MemCell)) :
    (beforeSourceLoad prod r i s results).map (observe prod) = some (expected prod r (owner prod i) i s) := by
  unfold beforeSourceLoad
  rw [resumed_work]
  exact source_cut prod r i s

#axiomsClean resumed_work
#axiomsClean actual_work
#axiomsClean actual_source_cut
#print_trust_assumptions actual_source_cut

end
end VeriTile.Bench.T01.Fixed.Iteration
