import bench.dist.tutorials.T01.Proofs.Signal
import VeriTile.Dist.Slice
import VeriTile.Dist.Meta.PrintTrustAssumptions
/-! The fixed T01 algorithm executes on dtype-erased data cells. This module follows
the actual source payload instructions, preserving physical rank, region and offset. -/
namespace VeriTile.Bench.T01.Fixed.Output
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

private def isPayload : Stmt → Bool | .assign _ _ "data" _ => Bool.true | _ => Bool.false

/-- Collect the actual load/store suffix beginning at the source's data
register. A deeper-than-expected tree fails closed. -/
private def payloads : Nat → List Node → Option (List (List Stmt))
  | 0, nodes => if nodes.isEmpty then some [] else none
  | fuel+1, nodes => do
    let parts ← nodes.mapM fun node => match node with
      | .code stmts => match stmts.dropWhile (fun s => !isPayload s) with
        | [] => some []
        | suffix => some [suffix]
      | .branch _ yes no => do return (← payloads fuel yes) ++ (← payloads fuel no)
      | .loop _ _ body => payloads fuel body
      | _ => some []
    return parts.flatten

private def baseWord (off : RegName) : Op .int [] :=
  .mul .int .nil (.ref .int [] off) (.castNatToInt (.constNat 128))

private def ptr (base off : RegName) : MemAccess .real [128] :=
  .ptr (.ptrAdd .scalarL (.ptrAdd .nil (.ref .ptr [] base) (.castIntToNat (baseWord off))) (.ref .nat [128] "offs"))
private def output : MemAccess .real [128] :=
  .region "output" (.castIntToNat (.add .int .scalarL (baseWord "i") (.castNatToInt (.ref .nat [128] "offs"))))
private def copy (src dst : MemAccess .real [128]) : List Stmt :=
  [.assign .real [128] "data" (.load .real src .none),.store .real [128] dst (.ref .real [128] "data") .none]
/-- Already-bound producer payload from the complete fixed quotation. -/
def send : List Stmt := copy (ptr "input_ptr" "i") (ptr "remote_queue_ptr" "queue_offset")
/-- Already-bound consumer payload from the complete fixed quotation. -/
def receive : List Stmt := copy (ptr "queue_ptr" "queue_offset") output

/-- Enumerating the whole fixed source finds exactly these two payload suffixes. -/
theorem source_copies (n rank : Nat) : payloads 8 (body n rank).nodes = some [send,receive] := by rfl'

def payload (p : Addr) : Bool := match p.space with
  | .global _ => p.region == "input" || p.region == "queue" || p.region == "output"
  | _ => Bool.false

/-- T01's algorithm IR erases FP32 to real. Project only the three physical
data buffers; signal cells and all rank, region and offset identities stay
intact. The host supplies finite FP32 payloads. -/
def algorithmState (host : DistState) : DistState :=
  {host with cell := fun p => if payload p then (host.cell p).eraseDType else host.cell p}

/-- Accept just a finite algorithm-real value at the requested physical
address and reconstruct a typed FP32 cell. Check the dtype before retagging. -/
def fp32At? (algorithm : DistState) (p : Addr) : Option MemCell := do
  let some v ← (algorithm.cell p).readAs .real | none
  return .of .fp32 (some v)

theorem checked_round_trip (host : DistState) (p : Addr) (here : payload p = Bool.true)
    (v : ℝ) (typed : host.cell p = .of .fp32 (some v)) :
    (algorithmState host).cell p = .real v ∧
    fp32At? (algorithmState host) p = some (host.cell p) := by
  have converted : (algorithmState host).cell p = .real v := by simp [algorithmState, here, typed]; rfl
  exact ⟨converted, by rw [typed]; unfold fp32At?; rw [converted]; rfl⟩

/-- The public hardware-typed output relation is exactly its algorithm
version on well-typed inputs and outputs. This statement quantifies the
original physical rank and scalar, and requires FP32 tags on both sides. -/
theorem output_projection_iff (n : Nat) (before after : DistState)
    (typedInput : ∀ (r : Fin n) (i : Fin inputItems) (k : Fin tileWidth), ∃ v : ℝ,
      before.cell ⟨.global ((r.val + n - 1) % n), "input", i.val * tileWidth + k.val⟩ = .of .fp32 (some v))
    (typedOutput : ∀ (r : Fin n) (i : Fin inputItems) (k : Fin tileWidth), ∃ v : ℝ,
      after.cell ⟨.global r.val, "output", i.val * tileWidth + k.val⟩ = .of .fp32 (some v)) :
    OutputMatches n (algorithmState before) (algorithmState after) ↔ OutputMatches n before after := by
  constructor
  · intro agrees r i k
    obtain ⟨v,hv⟩ := typedInput r i k
    obtain ⟨u,hu⟩ := typedOutput r i k
    have e := agrees r i k
    change (after.cell _).eraseDType = (before.cell _).eraseDType at e
    rw [hu,hv] at e
    change MemCell.real u = MemCell.real v at e
    have values := congrArg (fun cell => cell.readAs .real) e
    simp at values
    rw [hu,hv,Option.some.inj (Option.some.inj values)]
  · intro agrees r i k
    change (after.cell _).eraseDType = (before.cell _).eraseDType
    rw [agrees r i k]

/-- Read a result produced by the algorithm back into the public physical
cell type. The caller proves the real OutputMatches on the actual Run
separately. No typed-output premise is needed to read a successful result. -/
theorem recover_output {n : Nat} {typed result : DistState}
    (agrees : OutputMatches n (algorithmState typed) result) (r : Fin n)
    (i : Fin inputItems) (k : Fin tileWidth) (v : ℝ)
    (input : typed.cell ⟨.global ((r.val+n-1)%n),"input",i.val*tileWidth+k.val⟩ = .of .fp32 (some v)) :
    fp32At? result ⟨.global r.val,"output",i.val*tileWidth+k.val⟩ =
      some (typed.cell ⟨.global ((r.val+n-1)%n),"input",i.val*tileWidth+k.val⟩) := by
  have output := agrees r i k
  rw [(checked_round_trip typed _ rfl v input).1] at output
  rw [input]; unfold fp32At?; rw [output]; rfl

/-- If the typed storage is handed directly to the algorithm-level load,
the nonzero FP32 payload reads as zero. Applying the public erasure to
that exact physical cell retains its value. -/
theorem raw_fp32_and_projected (v : ℝ) (s : BlockState) (p : RegionName) (off : Nat)
    (typed : s.mem p off = .of .fp32 (some v)) :
    s.readMemValue .real p off = some 0 ∧
      ({s with mem := fun r k => (s.mem r k).eraseDType} : BlockState).readMemValue .real p off = some v := by
  constructor
  · rw [BlockState.readMemValue_real]; unfold BlockState.readMem; rw [typed]; rfl
  · rw [BlockState.readMemValue_real]; unfold BlockState.readMem; change (some (match
        ((s.mem p off).eraseDType).readAs .real with | some (some z) => z | _ => 0) : WithBot ℝ) = _
    rw [typed]; rfl

private def lanes : Tile .nat [128] := ⟨fun k => k.1.val⟩

/-- Hand-bound slice state: the item and slot, all 128 offsets and the three
pointers are supplied by the caller. For rank 0/item 0 the source binding
under equality waits is checked independently in FirstHandoff. -/
def registers (s : BlockState) (i : Nat) (input queue : RegionName) : BlockState :=
  let s := s.setReg "i" .int [] (Tile.scalar i)
  let s := s.setReg "queue_offset" .int [] (Tile.scalar (i%32))
  let s := s.setReg "offs" .nat [128] lanes
  let s := s.setReg "input_ptr" .ptr [] (Tile.scalar (input,0))
  let s := s.setReg "queue_ptr" .ptr [] (Tile.scalar (queue,0))
  s.setReg "remote_queue_ptr" .ptr [] (Tile.scalar (queue,0))

private noncomputable def copied (s : BlockState) (source dest : RegionName) (srcOff dstOff : Nat) :=
  let values : Tile .real [128] := ⟨fun k => s.readMemValue .real source (srcOff+k.1.val)⟩
  (TileShape.allIndices [128]).foldl (fun acc (k : TileIndex [128]) =>
    acc.writeMemTyped .real dest (dstOff+k.1.val) (values.data k)) (s.setReg "data" .real [128] values)

set_option maxRecDepth 20000
set_option maxHeartbeats 900000
private theorem natBlock (i : Nat) : ((i : Int)*128).toNat = i*128 := by omega
private theorem natSlot (i : Nat) : ((i : Int)%32*128).toNat = i%32*128 := by omega
private theorem natLane (i k : Nat) : ((i : Int)*128 + k).toNat = i*128+k := by omega
private theorem sent (s : BlockState) (i : Nat) (input queue : RegionName) :
    let before := registers s i input queue
    stepStmts send before = some (copied before input queue (i*128) ((i%32)*128)) := by
  dsimp only
  simp [-Tile.scalar_eta, send,copy,ptr,baseWord,stepStmts,stepStmt,evalOp,registers,
    BlockState.setReg, Tile.scalar, copied, Tile.ptrAdd, Tile.bop, lanes,
    NumericDType.mul, Broadcast.leftIndex, Broadcast.rightIndex, natBlock, natSlot]
private theorem received (s : BlockState) (i : Nat) (input queue : RegionName) :
    let before := registers s i input queue
    stepStmts receive before = some (copied before queue "output" ((i%32)*128) (i*128)) := by
  dsimp only
  simp [-Tile.scalar_eta, receive,output,copy,ptr,baseWord,stepStmts,stepStmt,evalOp,registers,
    BlockState.setReg, Tile.scalar, copied, Tile.ptrAdd, Tile.bop, lanes,
    NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex, natSlot, natLane]
private theorem lane_eq {k j : TileIndex [128]} (same : k.1.val = j.1.val) : k = j := by
  apply Prod.ext (Fin.ext same) (Subsingleton.elim _ _)

private theorem fold_cells (xs : List (TileIndex [128])) (r : RegionName) (off : Nat)
    (values : TileIndex [128] → ℝ) (k : TileIndex [128]) (s : BlockState) :
    (xs.foldl (fun a j => a.writeMem r (off+j.1.val) (values j)) s).mem r (off+k.1.val) =
      if k ∈ xs then MemCell.real (values k) else s.mem r (off+k.1.val) := by
  induction xs generalizing s with
  | nil => simp
  | cons j xs ih =>
    rw [List.foldl_cons, ih]
    by_cases tail : k ∈ xs
    · simp [tail]
    · by_cases head : k = j
      · subst j; simp [tail,BlockState.writeMem]
      · have apart : k.1.val ≠ j.1.val := fun eq => head (lane_eq eq)
        simp [tail,head,BlockState.writeMem,apart]

private theorem copied_lane (s : BlockState) (source dest : RegionName) (srcOff dstOff : Nat)
    (k : TileIndex [128]) :
    (copied s source dest srcOff dstOff).mem dest (dstOff+k.1.val) = .real (s.readMem source (srcOff+k.1.val)) := by
  have h :=
    fold_cells (TileShape.allIndices [128]) dest dstOff (fun k => s.readMem source (srcOff+k.1.val)) k
      (s.setReg "data" .real [128] ⟨fun k => s.readMemValue .real source (srcOff+k.1.val)⟩)
  rw [if_pos (TileShape.mem_allIndices [128] k)] at h
  simpa [copied] using h

theorem source_payload_lanes (s : BlockState) (i : Nat) (input queue : RegionName) (k : Fin 128) :
    let before := registers s i input queue
    (stepStmts send before).map (fun out => out.mem queue ((i%32)*128+k.val)) =
        some (.real (s.readMem input (i*128+k.val))) ∧
    (stepStmts receive before).map (fun out => out.mem "output" (i*128+k.val)) =
        some (.real (s.readMem queue ((i%32)*128+k.val))) := by
  dsimp only
  rw [sent,received]
  simp only [Option.map_some]
  rw [copied_lane _ _ _ _ _ (k,PUnit.unit),copied_lane _ _ _ _ _ (k,PUnit.unit)]
  simp [registers]

#axiomsClean source_payload_lanes

private def sender (rank i : Nat) : Cta := ⟨rank,[i%16]⟩
private def receiver (peer i : Nat) : Cta := ⟨peer,[16+i%4]⟩
private def remoteQueue (rank peer i : Nat) := ViewName.ofSpace (.cta (sender rank i)) (.global peer) "queue"

private def copyState (s : DistState) (c : Cta) (i : Nat) (queue : RegionName) :=
  registers (s.block c.rank c.pid) i "input" queue

/-- Run the quoted producer payload with hand-bound item/slot/lane registers
and a caller-supplied physical destination. The source wait and its
pointer-binding instructions precede this slice. -/
noncomputable def sendPhysical (rank peer : Nat) (s : DistState) (i : Nat) : Option DistState :=
  (stepStmts send (copyState s (sender rank i) i (remoteQueue rank peer i))).map (s.setView (.cta (sender rank i)))
noncomputable def receivePhysical (peer : Nat) (s : DistState) (i : Nat) : Option DistState :=
  (stepStmts receive (copyState s (receiver peer i) i "queue")).map (s.setView (.cta (receiver peer i)))

private theorem readback (s : DistState) (c : Cta) (b : BlockState) (r : RegionName) (k : Nat) :
    (s.setView (.cta c) b).cell (ViewName.address (.cta c) r k) = b.mem r k := by
  rw [DistState.setView_eq_setSubView, DistState.cell_setSubView_of_visible _ (show (Agent.cta c).cta? = some c by rfl)
    _ _ (ViewName.visible_address _ _ _), ViewName.name_address]; rfl

theorem sendCell (rank peer : Nat) (s : DistState) (i : Nat) (k : Fin 128) :
    ∃ f, sendPhysical rank peer s i = some f ∧ f.cell ⟨.global peer,"queue",(i%32)*128+k.val⟩ =
      .real ((s.block rank (sender rank i).pid).readMem "input" (i*128+k.val)) := by
  let before := copyState s (sender rank i) i (remoteQueue rank peer i)
  let b := copied before "input" (remoteQueue rank peer i) (i*128) ((i%32)*128)
  refine ⟨s.setView (.cta (sender rank i)) b,?_,?_⟩
  · unfold sendPhysical copyState; rw [sent]; rfl
  · have target : ViewName.address (.cta (sender rank i)) (remoteQueue rank peer i) ((i%32)*128+k.val) =
        ⟨.global peer,"queue",(i%32)*128+k.val⟩ :=
          ViewName.address_name (.cta (sender rank i)) ⟨.global peer,"queue",(i%32)*128+k.val⟩ (ViewName.visible_global _ _ _ _)
    rw [←target,readback]
    exact (copied_lane _ _ _ _ _ (k,PUnit.unit)).trans (by simp [before,copyState,registers,sender])

theorem receiveCell (peer : Nat) (s : DistState) (i : Nat) (k : Fin 128) :
    ∃ f, receivePhysical peer s i = some f ∧ f.cell ⟨.global peer,"output",i*128+k.val⟩ =
      .real ((s.block peer (receiver peer i).pid).readMem "queue" ((i%32)*128+k.val)) := by
  let before := copyState s (receiver peer i) i "queue"
  let b := copied before "queue" "output" ((i%32)*128) (i*128)
  refine ⟨s.setView (.cta (receiver peer i)) b,?_,?_⟩
  · unfold receivePhysical copyState; rw [received]; rfl
  · have address : ViewName.address (.cta (receiver peer i)) "output" (i*128+k.val) =
        ⟨.global peer,"output",i*128+k.val⟩ := rfl
    rw [←address,readback]
    exact (copied_lane _ _ _ _ _ (k,PUnit.unit)).trans (by simp [before,copyState,registers,receiver])

/-- Run the two quoted payload slices using the supplied ring convention.
The peer is chosen by this helper. The general evaluator does not derive
it from the fixed kernel. -/
noncomputable def ringCopy (ranks rank : Nat) (s : DistState) (i : Nat) : Option DistState :=
  let peer := (rank + 1) % ranks
  (sendPhysical rank peer s i).bind (fun sent => receivePhysical peer sent i)

/-- For any valid source rank, item and lane, the two payload slices on
the hand-bound ring deliver the typed input at the host's successor rank.
The readback names that physical rank independently of the routing helper.
The actual source establishes the bindings at rank 0/item 0 under EQ;
arbitrary-item cursor reachability and all-schedule output remain open. -/
theorem physical_payload (ranks : Nat) (rank : Fin ranks) (typed : DistState) (i : Fin inputItems) (k : Fin 128) (v : ℝ)
    (cell : typed.cell ⟨.global rank,"input",i.val*128+k.val⟩ = .of .fp32 (some v)) :
    let peer := (rank.val + 1) % ranks
    let out : Addr := ⟨.global peer,"output",i.val*128+k.val⟩
    (ringCopy ranks rank typed i.val).map (fun f => f.cell out) = some (.real 0) ∧
      ((ringCopy ranks rank (algorithmState typed) i.val).bind (fun f => fp32At? f out)) = some (.of .fp32 (some v)) := by
  dsimp only
  let peer := (rank.val + 1) % ranks
  have go (s : DistState) (z : ℝ)
      (input : (s.block rank (sender rank i.val).pid).readMem "input" (i.val*128+k.val) = z) :
      ∃ f, ((sendPhysical rank peer s i.val).bind (fun t => receivePhysical peer t i.val)) = some f ∧
        f.cell ⟨.global peer,"output",i.val*128+k.val⟩ = .real z := by
    obtain ⟨q,push,word⟩ := sendCell rank peer s i.val k
    obtain ⟨f,pull,result⟩ := receiveCell peer q i.val k
    refine ⟨f,by rw [push]; exact pull,?_⟩
    rw [result]
    change MemCell.real (match (q.cell ⟨.global peer,"queue",(i.val%32)*128+k.val⟩).readAs .real with
      | some (some n) => n | _ => 0) = _
    rw [word,input]; rfl
  obtain ⟨raw,rr,zero⟩ := go typed 0 (by
    change (match (typed.cell ⟨.global rank,"input",i.val*128+k.val⟩).readAs .real with
      | some (some n) => n | _ => 0) = _
    rw [cell]; rfl)
  obtain ⟨good,gr,value⟩ := go (algorithmState typed) v (by
    change (match ((algorithmState typed).cell ⟨.global rank,"input",i.val*128+k.val⟩).readAs .real with
      | some (some n) => n | _ => 0) = _
    rw [(checked_round_trip typed _ rfl v cell).1]; rfl)
  unfold ringCopy
  rw [rr,gr]
  constructor
  · exact congrArg some zero
  · change fp32At? good ⟨.global peer,"output",i.val*128+k.val⟩ = _
    unfold fp32At?; rw [value]; rfl

/-- Only rank zero's last input scalar contains eleven. Neighbouring input
words, the peer's input, the ring and the initial output all differ. -/
private def marker : DistState :=
  {DistState.single (entryState 0) with numRanks := 2, cell := fun p =>
    match p.space,p.region.name with
    | .global 0,"input" => .of .fp32 (some (if p.offset = 259199 then 11 else 17 : ℝ))
    | .global 1,"input" => .of .fp32 (some (29 : ℝ))
    | _,"queue" => .of .fp32 (some (-1 : ℝ))
    | _,"signal" => .of .nat 0
    | _,_ => .of .fp32 (some (37 : ℝ))}

theorem final_scalar_readback :
    let move := fun s => (sendPhysical 0 1 s 2024).bind (fun t => receivePhysical 1 t 2024)
    let queue : Addr := ⟨.global 1,"queue",1151⟩
    let out : Addr := ⟨.global 1,"output",259199⟩
    ((sendPhysical 0 1 (algorithmState marker) 2024).bind (fun f => fp32At? f queue)) = some (.of .fp32 (some (11 : ℝ))) ∧
    ((move marker).map (fun f => f.cell out) = some (.real 0)) ∧
      ((move (algorithmState marker)).bind (fun f => fp32At? f out)) = some (.of .fp32 (some (11 : ℝ))) := by
  dsimp only
  have payload := physical_payload 2 (0 : Fin 2) marker (⟨2024,by decide⟩ : Fin inputItems) (127 : Fin 128) 11 rfl
  refine ⟨?_,by simpa [ringCopy] using payload⟩
  obtain ⟨f,push,word⟩ := sendCell 0 1 (algorithmState marker) 2024 (127 : Fin 128)
  rw [push]; change fp32At? f ⟨.global 1,"queue",1151⟩ = _
  have value : f.cell ⟨.global 1,"queue",1151⟩ = .real 11 := word
  unfold fp32At?; rw [value]; rfl

/-- Read the final scalar from two independent public slice executions.
The physically named destinations stay fixed when the ring helper is mutated.
PE0 supplies eleven, while PE1 supplies twenty-nine at the same item/lane. -/
theorem distinct_peer_readbacks :
    let read := fun rank dst => (ringCopy 2 rank (algorithmState marker) 2024).bind
      (fun s => fp32At? s ⟨.global dst,"output",259199⟩)
    read 0 1 = some (.of .fp32 (some (11 : ℝ))) ∧
    read 1 0 = some (.of .fp32 (some (29 : ℝ))) := by
  exact ⟨(physical_payload 2 (0 : Fin 2) marker ⟨2024,by decide⟩ 127 11 rfl).2,
    (physical_payload 2 (1 : Fin 2) marker ⟨2024,by decide⟩ 127 29 rfl).2⟩

/-- On the same PE1 output cell the intended PE0 sender delivers eleven.
A self-copy from the wrong sender instead delivers PE1's distinct value 29.
Both observations execute the quoted payload instructions and use FP32 readback. -/
theorem wrong_sender_readback :
    let p : Addr := ⟨.global 1,"output",259199⟩
    let read := fun rank => ((sendPhysical rank 1 (algorithmState marker) 2024).bind
      (fun buffered => receivePhysical 1 buffered 2024)).bind (fun final => fp32At? final p)
    read 0 = some (.of .fp32 (some (11 : ℝ))) ∧
      read 1 = some (.of .fp32 (some (29 : ℝ))) := by
  dsimp only
  refine ⟨final_scalar_readback.2.2,?_⟩
  obtain ⟨q,push,word⟩ := sendCell 1 1 (algorithmState marker) 2024 (127 : Fin 128)
  obtain ⟨f,pull,outputCell⟩ := receiveCell 1 q 2024 (127 : Fin 128)
  have queued : q.cell ⟨.global 1,"queue",1151⟩ = .real 29 := word
  have finalCell : f.cell ⟨.global 1,"output",259199⟩ = .real 29 := by
    calc f.cell ⟨.global 1,"output",259199⟩ = _ := outputCell
         _ = _ := by
           change MemCell.real (match (q.cell ⟨.global 1,"queue",1151⟩).readAs .real with
             | some (some n) => n | _ => 0) = _
           rw [queued]; rfl
  rw [push]; simp only [Option.bind_some,pull]; unfold fp32At?; rw [finalCell]; rfl

private def rotatedMarker : DistState :=
  {marker with cell := fun p => match p.space with
    | .global r => if p.region = "output" then marker.cell ⟨.global ((r+2-1)%2),"input",p.offset⟩ else marker.cell p
    | _ => marker.cell p}

private def selfMarker : DistState :=
  {marker with cell := fun p => match p.space with
    | .global r => if p.region = "output" then marker.cell ⟨.global r,"input",p.offset⟩ else marker.cell p
    | _ => marker.cell p}

private theorem typedMarker (r offset : Nat) : ∃ v : ℝ,
    marker.cell ⟨.global r,"input",offset⟩ = .of .fp32 (some v) := by
  rcases r with _ | _ | n <;> exact ⟨_,rfl⟩

/-- An independent model result rotates the two differing typed inputs.
Projection in both directions, checked readback of the last scalar and
its neighbour, and a mismatched self-copy all exercise the public contracts.
The constructed result is an instance of the relation, not a scheduler
reachability claim. -/
theorem projection_and_recovery_example :
    OutputMatches 2 (algorithmState marker) (algorithmState rotatedMarker) ∧
    OutputMatches 2 marker rotatedMarker ∧
    ¬ OutputMatches 2 (algorithmState marker) (algorithmState selfMarker) ∧
    fp32At? (algorithmState rotatedMarker) ⟨.global 1,"output",259199⟩ = some (.of .fp32 (some (11 : ℝ))) ∧
    fp32At? (algorithmState rotatedMarker) ⟨.global 1,"output",259198⟩ = some (.of .fp32 (some (17 : ℝ))) ∧
    fp32At? (algorithmState rotatedMarker) ⟨.global 0,"output",259199⟩ = some (.of .fp32 (some (29 : ℝ))) := by
  have inputs (r : Fin 2) (i : Fin inputItems) (k : Fin tileWidth) :=
    typedMarker ((r.val+2-1)%2) (i.val*tileWidth+k.val)
  have outputs (r : Fin 2) (i : Fin inputItems) (k : Fin tileWidth) : ∃ v : ℝ,
      rotatedMarker.cell ⟨.global r.val,"output",i.val*tileWidth+k.val⟩ = .of .fp32 (some v) :=
    inputs r i k
  have spec : OutputMatches 2 marker rotatedMarker := by intro r i k; rfl
  have project := output_projection_iff 2 marker rotatedMarker inputs outputs
  have erased := project.mpr spec
  refine ⟨erased,project.mp erased,?_,?_,?_,?_⟩
  · intro same
    have wrong := same (1 : Fin 2) ⟨2024,by decide⟩ ⟨127,by decide⟩
    have vals := congrArg (fun v : MemCell => v.readAs .real) wrong
    change (some (some (29 : ℝ)) : Option (WithBot ℝ)) = some (some 11) at vals
    have impossible := Option.some.inj (Option.some.inj vals)
    norm_num at impossible
  · exact recover_output erased (1 : Fin 2) ⟨2024,by decide⟩ ⟨127,by decide⟩ 11 rfl
  · exact recover_output erased (1 : Fin 2) ⟨2024,by decide⟩ ⟨126,by decide⟩ 17 rfl
  · exact recover_output erased (0 : Fin 2) ⟨2024,by decide⟩ ⟨127,by decide⟩ 29 rfl

#axiomsClean wrong_sender_readback
#axiomsClean distinct_peer_readbacks
#axiomsClean projection_and_recovery_example
#print_trust_assumptions projection_and_recovery_example

#axiomsClean final_scalar_readback
#print_trust_assumptions final_scalar_readback

#axiomsClean physical_payload
#print_trust_assumptions physical_payload

#axiomsClean source_copies
#axiomsClean raw_fp32_and_projected
#axiomsClean checked_round_trip
#axiomsClean output_projection_iff
#axiomsClean recover_output
end VeriTile.Bench.T01.Fixed.Output
