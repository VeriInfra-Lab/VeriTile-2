import bench.dist.tutorials.T01.Proofs.Output

/-! For the two-rank fixed T01 launch, select any of the 2,025 actual loop
bindings and replay its token-dependent pointers and quoted 128-lane payload
at a supplied physical memory cut. These local computations omit intervening
scheduler steps. They do not show that every prefix reaches the selected item. -/

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
namespace VeriTile.Bench.T01.Fixed.Iteration
set_option maxRecDepth 30000
set_option maxHeartbeats 1500000
noncomputable section
structure Loop where
  prologue : List Stmt
  index : RegName
  bounds : LoopBounds
  nodes : List Node

/-- Recover the two actual loops and all prior source statements in their branches. -/
def loops (n r : Nat) : Option (Loop × Loop) :=
  match (body n r).nodes with
  | [.code common, .branch _ [.code prod, .loop i pb pn]
       [.code cond, .branch _ [.code cons, .loop j cb cn] []]] =>
    some (⟨common ++ prod,i,pb,pn⟩,⟨common ++ cond ++ cons,j,cb,cn⟩)
  | _ => none

def src (prod : Bool) (n r : Nat) : Loop :=
  let pair := (loops n r).get (by rfl')
  if prod then pair.1 else pair.2

def stride (prod : Bool) : Nat := if prod then 16 else 4
def owner (prod : Bool) (i : Nat) : Nat := if prod then i % 16 else 16 + i % 4

open private intBindings iterationBindings stepPrefixCode from VeriTile.Dist.Frontend.TritonDist.Segments

def startup (prod : Bool) (n r pid : Nat) : Option BlockState :=
  stepPrefixCode (src prod n r).prologue (entryState pid)

def bindings (prod : Bool) (n r pid : Nat) : Option (List Stmt) := do
  let l := src prod n r
  iterationBindings (← startup prod n r pid) l.index l.bounds

theorem producer_bindings (r : Fin 2) (pid : Fin 16) :
    bindings Bool.true 2 r.val pid = some (intBindings "i" pid.val 2025 16) := by
  fin_cases r <;> fin_cases pid <;> rfl'

theorem consumer_bindings (n r : Nat) (pid : Fin 4) :
    bindings Bool.false n r (16+pid.val) = some (intBindings "i" pid.val 2025 4) := by
  fin_cases pid <;> rfl'

/-- Read the compiled source guards after the selected CTA's register-only
prologue. Both the outer guard and the second role test use their source names. -/
private def selected (prod : Bool) (r : Fin 2) (pid : Nat) : Option Bool := do
  let [.code _,.branch first _ [.code _,.branch second _ []]] := (body 2 r).nodes | none
  let b ← startup prod 2 r pid
  let p := (← b.regs .bool [] first).data PUnit.unit
  if p then return prod
  if prod then return Bool.false
  return (← b.regs .bool [] second).data PUnit.unit

theorem selects_owner (prod : Bool) (r : Fin 2) (i : Fin inputItems) :
    selected prod r (owner prod i) = some Bool.true := by
  cases prod
  · have h (pid : Fin 4) : selected Bool.false r (16+pid.val) = some Bool.true := by
      fin_cases r <;> fin_cases pid <;> rfl'
    exact h ⟨i.val%4,Nat.mod_lt _ (by decide)⟩
  · have h (pid : Fin 16) : selected Bool.true r pid = some Bool.true := by
      fin_cases r <;> fin_cases pid <;> rfl'
    exact h ⟨i.val%16,Nat.mod_lt _ (by decide)⟩

private def codeOf : Node → List Stmt
  | .code statements => statements
  | _ => []

private def firstCode (l : Loop) := (l.nodes[0]?).toList.flatMap codeOf

/-- The public iteration binding at ordinal i / stride of the owning source CTA. -/
def bindingAt (prod : Bool) (r : Fin 2) (i : Fin inputItems) : Option Stmt := do
  let xs ← bindings prod 2 r (owner prod i)
  xs[i.val / stride prod]?

private theorem castList (xs : List Nat) :
    (List.flatMap (fun (k : Nat) => [(k:Int)]) xs) = xs.map (fun (k : Nat) => (k:Int)) := by induction xs <;> simp_all

theorem source_item (prod : Bool) (r : Fin 2) (i : Fin inputItems) :
    bindingAt prod r i = some (.assign .int [] "i" (.constInt i.val)) := by
  have hi : i.val < 2025 := i.isLt
  cases prod
  · let p : Fin 4 := ⟨i.val%4, Nat.mod_lt _ (by decide)⟩
    change (bindings Bool.false 2 r (16+p.val) >>= fun xs => xs[i.val/4]?) = _
    rw [consumer_bindings 2 r p]
    change (intBindings "i" p.val 2025 4)[i.val/4]? = _
    have bound : i.val/4 < ((2025 - (p.val:Int)).toNat + 4 - 1)/4 := by dsimp [p]; omega
    let count := ((2025-(p.val:Int)).toNat+4-1)/4
    change ((List.flatMap (fun k : Nat => [(k:Int)]) (List.range count)).map (fun k : Int => Stmt.assign .int [] "i" (.constInt ((p.val:Int)+k*4))))[i.val/4]? = _
    rw [castList, List.getElem?_map, List.getElem?_map, List.getElem?_range bound]
    apply congrArg (fun z => some (Stmt.assign .int [] "i" (.constInt z)))
    simp [p, Int.natCast_ediv]
    omega
  · let p : Fin 16 := ⟨i.val%16, Nat.mod_lt _ (by decide)⟩
    change (bindings Bool.true 2 r p.val >>= fun xs => xs[i.val/16]?) = _
    rw [producer_bindings r p]
    change (intBindings "i" p.val 2025 16)[i.val/16]? = _
    have bound : i.val/16 < ((2025 - (p.val:Int)).toNat + 16 - 1)/16 := by dsimp [p]; omega
    let count := ((2025-(p.val:Int)).toNat+16-1)/16
    change ((List.flatMap (fun k : Nat => [(k:Int)]) (List.range count)).map (fun k : Int => Stmt.assign .int [] "i" (.constInt ((p.val:Int)+k*16))))[i.val/16]? = _
    rw [castList, List.getElem?_map, List.getElem?_map, List.getElem?_range bound]
    apply congrArg (fun z => some (Stmt.assign .int [] "i" (.constInt z)))
    simp [p, Int.natCast_ediv]
    omega

private def queueDivisor : Op .int [] :=
  let d := Op.castNatToInt (.constNat 32)
  .intRequire (.ne .int .nil d (.constInt 0)) d

private def slotOp := Op.truncMod .nil (.ref .int [] "i") queueDivisor
private def genOp := Op.truncDiv .nil (.ref .int [] "i") queueDivisor
theorem source_slot_code (prod : Bool) (n r : Nat) :
    (firstCode (src prod n r)).take 2 =
      [.assign .int [] "queue_offset" slotOp, .assign .int [] "queue_repeat" genOp] := by
  cases prod <;> rfl'

def bindItem (prod : Bool) (r : Fin 2) (i : Fin inputItems) (s : BlockState) : Option BlockState := do
  let bind ← bindingAt prod r i
  stepPrefixCode (bind :: (firstCode (src prod 2 r)).take 2) s

theorem source_registers (prod : Bool) (r : Fin 2) (i : Fin inputItems) (s : BlockState) :
    bindItem prod r i s = some (((s.setReg "i" .int [] (Tile.scalar i.val)).setReg
      "queue_offset" .int [] (Tile.scalar (i.val%32 : Nat))).setReg
      "queue_repeat" .int [] (Tile.scalar (i.val/32 : Nat))) := by
  unfold bindItem
  rw [source_item,source_slot_code]
  simp [-Tile.scalar_eta,stepPrefixCode_eq,stepStmts,stepStmt,evalOp,slotOp,genOp,
    queueDivisor, ComparableDType.ne, TileShape.allIndices,
    Op.truncMod,Op.truncDiv,Tile.scalar,Tile.bop,BlockState.setReg,IntegerExpr.sameShape,
    NumericDType.add, NumericDType.sub, NumericDType.mul,ComparableDType.lt,
    Tile.cop, Tile.select, Broadcast.leftIndex, Broadcast.rightIndex,
    Int.not_lt.mpr (Int.natCast_nonneg i.val), ← Int.emod_def]

open private writeCode scalarResult from VeriTile.Dist.Frontend.TritonDist.Segments

/-- Replay the work returned by the source wait through its token uses, ending
immediately before the source load. Select both the wait and the final code
from the quoted iteration. The binding is the same one used by lowerDL. -/
private def pointerWork (prod : Bool) (l : Loop) : Option (List Work) := do
  let w := if prod then 3 else 1
  let d := if prod then 10 else 4
  let .site site ← l.nodes[w]? | none
  let binding ← scalarResult site site.id
  let last ← l.nodes[d]?
  return [.finishWait site.id,writeCode binding,
    .code ((l.nodes.drop (w+1)).take (d-w-1) ++ [.code ((codeOf last).take 1)])]

def actor (prod : Bool) (r : Fin 2) (i : Fin inputItems) : Cta := ⟨r,[owner prod i]⟩

/-- The block's register context comes from its source prologue. Its memory
is the physical state supplied at the local cut. -/
private def atEntry (prod : Bool) (r : Fin 2) (pid : Nat) (s : DistState) : Option BlockState := do
  let b ← startup prod 2 r pid
  return {b with mem := (s.view (.cta ⟨r,[pid]⟩)).mem}

private def applyWork (prod : Bool) (r : Fin 2) (pid : Nat) (item : BlockState) : Option BlockState := do
  let work ← pointerWork prod (src prod 2 r)
  let pc : Cursor := {(body 2 r).start with work}
  return (← pc.prepare (launchArgs .eq 2 r pid) item).evaluated.state

def beforeLoad (prod : Bool) (r : Fin 2) (i : Fin inputItems) (s : DistState) : Option BlockState := do
  let pid := owner prod i
  let b ← atEntry prod r pid s
  applyWork prod r pid (← bindItem prod r i b)

private def remote (r : Fin 2) (i : Fin inputItems) :=
  ViewName.ofSpace (.cta (actor Bool.true r i)) (.global ((r.val+1)%2)) "queue"

private def frame (s : BlockState) (i : Fin inputItems) :=
  ((s.setReg "i" .int [] (Tile.scalar i.val)).setReg "queue_offset" .int [] (Tile.scalar (i.val%32:Nat))).setReg
      "queue_repeat" .int [] (Tile.scalar (i.val/32:Nat))

private def cutAt (prod : Bool) (r : Fin 2) (pid : Nat) (i : Fin inputItems) (s : DistState) : Option BlockState := do
  applyWork prod r pid (frame (← atEntry prod r pid s) i)

private theorem before_cut (prod : Bool) (r : Fin 2) (i : Fin inputItems) (s : DistState) :
    beforeLoad prod r i s = cutAt prod r (owner prod i) i s := by
  simp only [beforeLoad,cutAt,source_registers,frame,bind,Option.bind_some]

open private lanes copied copied_lane copy ptr baseWord output natBlock natSlot natLane readback
  from bench.dist.tutorials.T01.Proofs.Output

/-- Live registers and block memory at the source load. -/
structure Observation where
  index : Option (Tile .int [])
  slot : Option (Tile .int [])
  offsets : Option (Tile .nat [128])
  source : Option (Tile .ptr [])
  queue : Option (Tile .ptr [])
  memory : RegionName → Nat → MemCell

def observe (prod : Bool) (b : BlockState) : Observation :=
  ⟨b.regs .int [] "i", b.regs .int [] "queue_offset", b.regs .nat [128] "offs",
   b.regs .ptr [] (if prod then "input_ptr" else "queue_ptr"),
   b.regs .ptr [] (if prod then "remote_queue_ptr" else "queue_ptr"), b.mem⟩

def expected (prod : Bool) (r : Fin 2) (pid : Nat) (i : Fin inputItems) (s : DistState) : Observation :=
  let a := Agent.cta ⟨r,[pid]⟩
  let queue := if prod then ViewName.ofSpace a (.global ((r.val+1)%2)) "queue" else "queue"
  ⟨some (Tile.scalar (i.val : Int)),some (Tile.scalar (i.val%32 : Nat)),some lanes,
   some (Tile.scalar ((if prod then "input" else "queue"),0)),some (Tile.scalar (queue,0)),(s.view a).mem⟩

set_option maxHeartbeats 5000000 in
private theorem sender_observation (r : Fin 2) (pid : Fin 16) (i : Fin inputItems) (s : DistState) :
    (cutAt Bool.true r pid i s).map (observe Bool.true) = some (expected Bool.true r pid i s) := by
  fin_cases r <;> fin_cases pid <;> rfl'

set_option maxHeartbeats 1500000 in
private theorem receiver_observation (r : Fin 2) (pid : Fin 4) (i : Fin inputItems) (s : DistState) :
    (cutAt Bool.false r (16+pid.val) i s).map (observe Bool.false) =
     some (expected Bool.false r (16+pid.val) i s) := by
  fin_cases r <;> fin_cases pid <;> rfl'

/-- At the local source cut, the real loop prologue and post-wait cursor establish every input to the quoted copy. -/
theorem source_cut (prod : Bool) (r : Fin 2) (i : Fin inputItems) (s : DistState) :
    (beforeLoad prod r i s).map (observe prod) = some (expected prod r (owner prod i) i s) := by
  rw [before_cut]; cases prod
  · exact receiver_observation r ⟨i.val % 4, Nat.mod_lt _ (by decide)⟩ i s
  · exact sender_observation r ⟨i.val % 16, Nat.mod_lt _ (by decide)⟩ i s

/-- Retain exactly the source load and store in this branch's code block.
The first assignment binds the token-dependent queue pointer. -/
private def payloadCode (prod : Bool) (r : Fin 2) : List Stmt :=
  let l := src prod 2 r
  let d := if prod then 10 else 4
  (l.nodes[d]?).toList.flatMap fun n => (codeOf n).drop 1

private theorem payload_code (prod : Bool) (r : Fin 2) :
    payloadCode prod r = (if prod then Output.send else Output.receive) := by cases prod <;> rfl'

/-- Execute the quoted source payload after its token and pointer bindings,
writing back the issuing CTA's view. The caller supplies only an item,
a rank, and the memory at the local cut. -/
def runPayload (prod : Bool) (r : Fin 2) (i : Fin inputItems) (s : DistState) : Option DistState := do
  let b ← beforeLoad prod r i s
  let out ← stepStmts (payloadCode prod r) b
  return s.setView (.cta (actor prod r i)) out

theorem producer_lane (r : Fin 2) (i : Fin inputItems) (s : DistState) (k : Fin 128) :
    (runPayload Bool.true r i s).map (fun f =>
      f.cell ⟨.global ((r.val+1)%2),"queue",i.val%32*128+k.val⟩) =
    some (.real ((s.view (.cta (actor Bool.true r i))).readMem "input" (i.val*128+k.val))) := by
  have obs := source_cut Bool.true r i s
  cases pre : beforeLoad Bool.true r i s with
  | none => simp [pre] at obs
  | some b =>
    simp only [pre,Option.map_some,Option.some.injEq] at obs
    have idx := congrArg Observation.index obs
    have slot := congrArg Observation.slot obs
    have offs := congrArg Observation.offsets obs
    have src := congrArg Observation.source obs
    have dst := congrArg Observation.queue obs
    have mem := congrArg Observation.memory obs
    simp only [observe,expected,↓reduceIte] at idx slot offs src dst mem
    change b.regs .ptr [] "remote_queue_ptr" = some (Tile.scalar (remote r i,0)) at dst
    change b.mem = (s.view (.cta (actor Bool.true r i))).mem at mem
    have copyRun : stepStmts Output.send b = some (copied b "input" (remote r i) (i.val*128) (i.val%32*128)) := by
      simp [-Tile.scalar_eta, Output.send,copy,ptr,baseWord,stepStmts,stepStmt,evalOp,idx,slot,offs,src,dst,
        BlockState.setReg,Tile.scalar,copied,Tile.ptrAdd,Tile.bop,lanes,NumericDType.mul,
        Broadcast.leftIndex,Broadcast.rightIndex,natBlock,natSlot]
    have addr : ViewName.address (.cta (actor Bool.true r i)) (remote r i) (i.val%32*128+k.val) =
        ⟨.global ((r.val+1)%2),"queue",i.val%32*128+k.val⟩ := ViewName.address_name (.cta (actor Bool.true r i)) _
      (ViewName.visible_global (.cta (actor Bool.true r i)) ((r.val+1)%2) "queue" (i.val%32*128+k.val))
    rw [runPayload,pre,payload_code]
    simp only [bind,pure,Option.bind_some,↓reduceIte,copyRun,Option.map_some]
    rw [←addr,readback,copied_lane _ _ _ _ _ (k,PUnit.unit)]
    simp [BlockState.readMem,mem]

theorem consumer_lane (r : Fin 2) (i : Fin inputItems) (s : DistState) (k : Fin 128) :
    (runPayload Bool.false r i s).map (fun f =>
      f.cell ⟨.global r.val,"output",i.val*128+k.val⟩) =
    some (.real ((s.view (.cta (actor Bool.false r i))).readMem "queue" (i.val%32*128+k.val))) := by
  have obs := source_cut Bool.false r i s
  cases pre : beforeLoad Bool.false r i s with
  | none => simp [pre] at obs
  | some b =>
    simp only [pre,Option.map_some,Option.some.injEq] at obs
    have idx := congrArg Observation.index obs
    have slot := congrArg Observation.slot obs
    have offs := congrArg Observation.offsets obs
    have src := congrArg Observation.source obs
    have mem := congrArg Observation.memory obs
    simp only [observe,expected,Bool.false_eq_true,↓reduceIte] at idx slot offs src mem
    change b.mem = (s.view (.cta (actor Bool.false r i))).mem at mem
    have copyRun : stepStmts Output.receive b = some (copied b "queue" "output" (i.val%32*128) (i.val*128)) := by
      simp [-Tile.scalar_eta,Output.receive,output,copy,ptr,baseWord,stepStmts,stepStmt,evalOp,idx,slot,offs,src,
        BlockState.setReg,Tile.scalar,copied,Tile.ptrAdd,Tile.bop,lanes,NumericDType.mul,
        NumericDType.add,Broadcast.leftIndex,Broadcast.rightIndex,natSlot,natLane]
    rw [runPayload,pre,payload_code]
    simp only [bind,pure,Option.bind_some,Bool.false_eq_true,↓reduceIte,copyRun,Option.map_some]
    have loc : ViewName.address (.cta (actor Bool.false r i)) "output" (i.val*128+k.val) =
        ⟨.global r.val,"output",i.val*128+k.val⟩ := by rfl'
    rw [←loc,readback,copied_lane _ _ _ _ _ (k,PUnit.unit)]
    simp [BlockState.readMem,mem]

/-- Enter the selected iteration using the original loop work and select the
first event at the cursor. Earlier iterations are outside this local replay. -/
private def waitCut (prod : Bool) (r : Fin 2) (i : Fin inputItems) : Option CutResult := do
  let bind ← bindingAt prod r i
  let l := src prod 2 r
  let pc : Cursor := {(body 2 r).start with work := [.code [.code l.prologue], .iterations [bind] l.nodes]}
  pc.prepare (launchArgs .eq 2 r (owner prod i)) (entryState (owner prod i))

def emitted (prod : Bool) (r : Fin 2) (i : Fin inputItems) : Option Event := do
  return (← (← waitCut prod r i).next).1.head.event

/-- Recover the actual wait continuation's work through the pointer-binding
statement, cutting the final code block just before the source load. -/
private def actualPointerWork (prod : Bool) (r : Fin 2) (i : Fin inputItems) : Option (List Work) := do
  let (group,cont) ← (← waitCut prod r i).next
  let fst :: bind :: .code more :: _ := (cont.resume group [none]).work | none
  let d := if prod then 6 else 2
  let last ← more[d]?
  return [fst,bind,.code (more.take d ++ [.code ((codeOf last).take 1)])]

theorem wrapped_pointer_work :
    actualPointerWork Bool.true 1 ⟨33,by decide⟩ = pointerWork Bool.true (src Bool.true 2 1) ∧
    actualPointerWork Bool.false 0 ⟨33,by decide⟩ = pointerWork Bool.false (src Bool.false 2 0) := by
  constructor <;> unfold actualPointerWork waitCut <;> rw [source_item] <;> rfl'


def nextRank (r : Fin 2) : Fin 2 := ⟨(r.val + 1) % 2, Nat.mod_lt _ (by decide)⟩

/-- Consecutive producer and consumer cut replays share exactly the same
physical queue memory. The caller does not choose the peer, slot or pointers.
This compares local iterations, without an S4 reachability assumption. -/
theorem delivery (r : Fin 2) (i : Fin inputItems) (s : DistState) (k : Fin 128) :
    ((runPayload Bool.true r i s).bind (runPayload Bool.false (nextRank r) i)).map (fun f =>
      f.cell ⟨.global (nextRank r).val,"output",i.val*128+k.val⟩) =
    some (.real ((s.view (.cta (actor Bool.true r i))).readMem "input" (i.val*128+k.val))) := by
  have write := producer_lane r i s k
  cases h : runPayload Bool.true r i s with
  | none => simp [h] at write
  | some q =>
    simp only [h,Option.map_some,Option.some.injEq] at write
    simp only [Option.bind_some,consumer_lane]
    change some (MemCell.real (match (q.cell ⟨.global (nextRank r).val,"queue",i.val%32*128+k.val⟩).readAs .real with
      | some (some z) => z | _ => 0)) = _
    rw [show q.cell ⟨.global (nextRank r).val,"queue",i.val%32*128+k.val⟩ = _ from write]
    rfl

#axiomsClean source_item
#axiomsClean source_registers
#axiomsClean selects_owner
#axiomsClean source_cut
#axiomsClean wrapped_pointer_work
#axiomsClean producer_lane
#axiomsClean consumer_lane
#axiomsClean delivery

end
end VeriTile.Bench.T01.Fixed.Iteration
