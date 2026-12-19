import bench.dist.tutorials.T05.Proofs.CappedGrid
import bench.dist.tutorials.T05.Proofs.SourceSegment

/-! K10 capped grid. The sender proof follows SourceSegment at the
distinct reflected tile type [256,128]. Unlike a single-iteration CTA, a
round must also preserve both descriptors and the column count, preserve
the input, and frame outputs of all earlier rounds. -/
namespace VeriTile.Bench.T05.Capped.Run
open private grid_set run_append frame same_reg other_reg scalar regNat senderStmt fold_cast from bench.dist.tutorials.T05.Proofs.SourceSegment
open VeriTile.Triton VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open FP.Structural
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 3500000
private abbrev model := VeriTile.Interp.realAlgebra
private abbrev RealState := FP.Structural.State (WithBot ℝ)
private def statements (n rows cols rank : Nat) : List ComputeStmt :=
  let .mk _ _ code := ringAt "scatter" "output" rows cols rank n 256 128
  code

/-- Body of the capped grid-stride loop in the quoted K10 quotation. -/
private def tileBody (n rows cols rank : Nat) : List ComputeStmt :=
  match (statements n rows cols rank)[7]? with
  | some (ComputeStmt.forRangeDyn _ _ _ _ body) => body
  | _ => []

/-- Execute both descriptor creations and all five launch-register assignments
of the quoted K10 before entering its outer range. -/
private def prologue (n rows cols rank : Nat) (s : RealState) : Option RealState :=
  run model ((statements n rows cols rank).take 7) s

/-- The same prologue state fixes the two BF16 descriptor layouts and the
column tile count. It leaves every physical word in the input state intact. -/
private theorem prologue_layout (n rows cols rank : Nat) (s t : RealState)
    (pre : prologue n rows cols rank s = some t) :
    t.regs .nat [] "num_tiles_n" = some (fun _ => (cols + 127) / 128) ∧
    t.regs .blockPtr [256,128] "c_desc" =
      some (fun _ => ⟨"scatter",0,[rows * n,cols],[256,128],[cols,1],[0,0]⟩) ∧
    t.regs .blockPtr [256,128] "output_desc" =
      some (fun _ => ⟨"output",0,[rows,cols],[256,128],[cols,1],[0,0]⟩) ∧
    t.mem = s.mem := by
  simp [prologue,statements,ringAt,run,step,FP.Structural.evalExpr,
    FP.Structural.evalOp,FP.Structural.numeric,grid_set] at pre
  subst t
  simp
  funext u
  change (cols + 128 - 1) / 128 = (cols + 127) / 128
  omega

private abbrev SourceTile := TileIndex [256,128] → WithBot ℝ
private def loopBody : ComputeStmt → List ComputeStmt
  | .forRangeDyn _ _ _ _ b | .forRange _ _ _ _ b => b
  | _ => []
private abbrev sourceTileBody := tileBody
private def sourceSenderBody (n rows cols rank : Nat) : List ComputeStmt :=
  (sourceTileBody n rows cols rank)[4]?.toList.flatMap loopBody

private abbrev plus := WithBot.realAdd

/-- The actual sender loop's last assignment reads both BF16 register tiles.
Each lane adds its two values in the real algebra and updates the accumulator register. -/
private theorem source_accumulate_lane (n rows cols rank : Nat) (s : RealState)
    (a b : SourceTile) (ha : s.regs .bf16 [256,128] "accum" = some a)
    (hb : s.regs .bf16 [256,128] "data" = some b) :
    (sourceSenderBody n rows cols rank)[2]?.bind (fun st => step model st s) =
      some (s.setReg "accum" .bf16 [256,128] (fun i => plus (a i) (b i))) := by
  change step model (.assign .bf16 [256,128] "accum" (.alg
    (.add .bf16 (.consSame (.consSame .nil)) (.ref .bf16 [256,128] "accum")
          (.ref .bf16 [256,128] "data")))) s = _
  rw [step,FP.Structural.evalExpr,FP.Structural.evalOp,FP.Structural.evalOp,FP.Structural.evalOp,ha,hb]
  apply congrArg (fun v => some (s.setReg "accum" .bf16 [256,128] v))
  funext i
  change model.binary none .bf16 .add (a i) (b i) = plus (a i) (b i)
  rfl

private abbrev sh : TileShape := [256,128]
private def scaled (name : RegName) (stride : Nat) : Op .int [] :=
  .mul .int .nil (.castNatToInt (.ref .nat [] name)) (.constInt stride)
private def readPointer (rows : Nat) : Op .blockPtr sh :=
  .advanceBlockPtrDyn (.ref .blockPtr sh "c_desc")
    [.add .int .nil (scaled "tile_id_m" 256) (scaled "cur_rank" rows), scaled "tile_id_n" 128]
private def writePointer : Op .blockPtr sh :=
  .advanceBlockPtrDyn (.ref .blockPtr sh "output_desc") [scaled "tile_id_m" 256,scaled "tile_id_n" 128]

private def inputTile (n rows cols tr tc sender : Nat) : BlockPtr :=
  ⟨"scatter",0,[rows*n,cols],sh,[cols,1],[tr*256 + sender*rows,tc*128]⟩
private def outputTile (rows cols tr tc : Nat) : BlockPtr :=
  ⟨"output",0,[rows,cols],sh,[cols,1],[tr*256,tc*128]⟩

private theorem readPointer_value (n rows cols tr tc sender : Nat) (s : RealState)
    (row : scalar s "tile_id_m" tr) (col : scalar s "tile_id_n" tc)
    (src : scalar s "cur_rank" sender)
    (desc : s.regs .blockPtr sh "c_desc" =
      some (fun _ => (⟨"scatter",0,[rows*n,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))) :
    FP.Structural.evalOp model none (readPointer rows) s = some (fun _ => inputTile n rows cols tr tc sender) := by
  unfold scalar at *
  have hr : (tr : Int)*256+(sender : Int)*rows = ((tr*256+sender*rows : Nat) : Int) := by norm_cast
  have hc : (tc : Int)*128 = ((tc*128 : Nat) : Int) := by norm_cast
  simp [readPointer,scaled,FP.Structural.evalOp,FP.Structural.evalDeltas,desc,row,col,src,FP.Structural.bop,
    FP.Structural.numeric,inputTile,sh]
  rw [hr,hc]
  rfl

private theorem writePointer_value (rows cols tr tc : Nat) (s : RealState)
    (row : scalar s "tile_id_m" tr) (col : scalar s "tile_id_n" tc)
    (desc : s.regs .blockPtr sh "output_desc" =
      some (fun _ => (⟨"output",0,[rows,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))) :
    FP.Structural.evalOp model none writePointer s = some (fun _ => outputTile rows cols tr tc) := by
  unfold scalar at *
  have hr : (tr : Int)*256 = ((tr*256 : Nat) : Int) := by norm_cast
  have hc : (tc : Int)*128 = ((tc*128 : Nat) : Int) := by norm_cast
  simp [writePointer,scaled,FP.Structural.evalOp,FP.Structural.evalDeltas,desc,row,col,FP.Structural.bop,
    FP.Structural.numeric,outputTile,sh]
  rw [hr,hc]
  rfl

private def loadValues (s : RealState) (p : BlockPtr) : SourceTile := fun i =>
  let ix := TileShape.indexToList sh i
  if p.inBounds ix [0,1] then (s.mem p.region (p.address ix)).read .bf16
  else boundaryZero model none .bf16

/-- The physical BF16 load used for both the seed and the later sender.
The current tile location and rotated sender select the parent allocation;
out-of-bounds columns use the source's zero padding. -/
private theorem source_load_lane (n rows cols rank tr tc sender : Nat) (s : RealState) (first : Bool)
    (row : scalar s "tile_id_m" tr) (col : scalar s "tile_id_n" tc)
    (src : scalar s "cur_rank" sender)
    (desc : s.regs .blockPtr sh "c_desc" =
      some (fun _ => (⟨"scatter",0,[rows*n,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))) :
    (if first then (sourceTileBody n rows cols rank)[3]? else (sourceSenderBody n rows cols rank)[1]?).bind
       (fun st => step model st s) =
      some (s.setReg (if first then "accum" else "data") .bf16 sh
        (loadValues s (inputTile n rows cols tr tc sender))) := by
  have ptr := readPointer_value n rows cols tr tc sender s row col src desc
  cases first
  all_goals
    change step model (.assign .bf16 sh _ (.alg (.load .bf16 (.blockPtr (readPointer rows) [0,1]) .none .zero))) s = _
    rw [step,FP.Structural.evalExpr,FP.Structural.evalOp,ptr]
    rfl

private theorem sender_position (n rows cols rank k : Nat) (s : RealState) (nz : n ≠ 0) (idx : scalar s "i" k) :
    (sourceSenderBody n rows cols rank)[0]?.bind (fun st => step model st s) =
       some (s.setReg "cur_rank" .nat [] (fun _ => (k + rank + 1) % n)) := by
  change step model (senderStmt n rank) s = _
  unfold scalar at idx
  simp [senderStmt,SourceSegment.checkedDivisor,regNat,step,FP.Structural.evalExpr,FP.Structural.evalOp,
    FP.Structural.numericEq,FP.Structural.bop,idx,nz]; rfl


private structure Layout (s : RealState) (n rows cols : Nat) : Prop where
  columns : scalar s "num_tiles_n" ((cols+127)/128)
  input : s.regs .blockPtr sh "c_desc" =
    some (fun _ => (⟨"scatter",0,[rows*n,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))
  output : s.regs .blockPtr sh "output_desc" =
    some (fun _ => (⟨"output",0,[rows,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))


private structure TileRegs (s : RealState) (n rows cols tr tc : Nat) : Prop extends Layout s n rows cols where
  row : scalar s "tile_id_m" tr
  col : scalar s "tile_id_n" tc
private theorem TileRegs.keep {s : RealState} {n rows cols tr tc : Nat} (ctl : TileRegs s n rows cols tr tc)
    (name : RegName) (d sh') (v) (noncontrol : name ∈ (["i","cur_rank","accum","data"] : List RegName)) :
    TileRegs (s.setReg name d sh' v) n rows cols tr tc := by
  simp only [List.mem_cons,List.not_mem_nil,or_false] at noncontrol
  obtain ⟨⟨nc,src,out⟩,r,c⟩ := ctl
  rcases noncontrol with h|h|h|h <;> subst name
  all_goals constructor <;> try constructor
  all_goals first
    | (unfold scalar; rw [other_reg _ _ _ _ _ _ _ _ (by decide)]; assumption)
    | (rw [other_reg _ _ _ _ _ _ _ _ (by decide)]; assumption)

private def plusTile (a b : SourceTile) : SourceTile := fun i => plus (a i) (b i)
private def physicalSender (s : RealState) (n rows cols tr tc rank k : Nat) : SourceTile :=
  loadValues s (inputTile n rows cols tr tc ((k+rank+1)%n))

/-- A full iteration of K10's quoted sender loop reads the rotated physical
scatter shard and accumulates every BF16 lane; all memory is preserved. -/
private theorem sender_iteration (n rows cols tr tc rank k : Nat) (s : RealState)
    (nz : n ≠ 0) (ctl : TileRegs s n rows cols tr tc) (a : SourceTile)
    (acc : s.regs .bf16 sh "accum" = some a) :
    ∃ t, run model (sourceSenderBody n rows cols rank) (s.setReg "i" .nat [] (fun _ => k)) = some t ∧
      t.regs .bf16 sh "accum" = some (plusTile a (physicalSender s n rows cols tr tc rank k)) ∧
      t.mem = s.mem ∧ TileRegs t n rows cols tr tc := by
  let si := s.setReg "i" .nat [] (fun _ => k)
  let sc := si.setReg "cur_rank" .nat [] (fun _ => (k+rank+1)%n)
  let b := physicalSender s n rows cols tr tc rank k
  let sd := sc.setReg "data" .bf16 sh b
  have ci : TileRegs si n rows cols tr tc := ctl.keep "i" _ _ _ (by decide)
  have cc : TileRegs sc n rows cols tr tc := ci.keep "cur_rank" _ _ _ (by decide)
  have cd : TileRegs sd n rows cols tr tc := cc.keep "data" _ _ _ (by decide)
  have h0 := sender_position n rows cols rank k si nz (same_reg ..)
  have h1 := source_load_lane n rows cols rank tr tc ((k+rank+1)%n) sc Bool.false cc.row cc.col
    (same_reg ..) cc.input
  have a' : sd.regs .bf16 sh "accum" = some a := by
    dsimp [sd,sc,si]
    rw [other_reg _ _ _ _ _ _ _ _ (by decide),other_reg _ _ _ _ _ _ _ _ (by decide),
      other_reg _ _ _ _ _ _ _ _ (by decide)]
    exact acc
  have h2 := source_accumulate_lane n rows cols rank sd a b a' (same_reg ..)
  refine ⟨sd.setReg "accum" .bf16 sh (plusTile a b),?_,same_reg ..,rfl,cd.keep "accum" _ _ _ (by decide)⟩
  let prog := sourceSenderBody n rows cols rank
  change run model [(prog.get ⟨0,by change 0 < 3; decide⟩),(prog.get ⟨1,by change 1 < 3; decide⟩),(prog.get ⟨2,by change 2 < 3; decide⟩)] si = _
  change step model (prog.get ⟨0,by change 0 < 3; decide⟩) si = some sc at h0
  change step model (prog.get ⟨1,by change 1 < 3; decide⟩) sc = some sd at h1
  change step model (prog.get ⟨2,by change 2 < 3; decide⟩) sd = some (sd.setReg "accum" .bf16 sh (plusTile a b)) at h2
  rw [run,h0]; change run model _ sc = _
  rw [run,h1]; change run model _ sd = _
  rw [run,h2]; change run model [] _ = _; rw [run]

/-- For each lane, fold the real values loaded in the K10 source's
order. The initial accumulator is the seed load at rotated sender zero. -/
private def sourceFold (s : RealState) (n rows cols tr tc rank : Nat) (k count : Nat) (a : SourceTile) : SourceTile :=
  ((List.range' k count).map (physicalSender s n rows cols tr tc rank)).foldl plusTile a

private theorem same_senders {s t : RealState} (mem : t.mem = s.mem)
    (n rows cols tr tc rank k : Nat) :
    physicalSender t n rows cols tr tc rank k = physicalSender s n rows cols tr tc rank k := by
  unfold physicalSender loadValues
  rw [mem]

/-- Execute every remaining iteration of the quoted sender loop for any
rank count. Each physical input is read before its addition in the real algebra. -/
private theorem source_sender_fold (n rows cols tr tc rank : Nat) (k count : Nat) (stop : k+count=n)
    (s : RealState) (ctl : TileRegs s n rows cols tr tc) (a : SourceTile)
    (acc : s.regs .bf16 sh "accum" = some a) :
    ∃ t, FP.Structural.range model "i" k n 1 (sourceSenderBody n rows cols rank) s = some t ∧
      t.regs .bf16 sh "accum" = some (sourceFold s n rows cols tr tc rank k count a) ∧
      t.mem = s.mem ∧ TileRegs t n rows cols tr tc := by
  induction count generalizing k s a with
  | zero =>
    have h : ¬ k < n := by omega
    refine ⟨s,?_,acc,rfl,ctl⟩
    rw [FP.Structural.range]; simp [h]
  | succ count ih =>
    have h : k < n := by omega
    obtain ⟨t,step',acc',mem,ctl'⟩ := sender_iteration n rows cols tr tc rank k s (by omega) ctl a acc
    obtain ⟨u,ran,out,fr,regs⟩ := ih (k+1) (by omega) t ctl' _ acc'
    refine ⟨u,?_,?_,fr.trans mem,regs⟩
    · rw [FP.Structural.range]; simpa [h,step'] using ran
    · have eqInputs : physicalSender t n rows cols tr tc rank = physicalSender s n rows cols tr tc rank :=
        funext (same_senders mem n rows cols tr tc rank)
      simpa [sourceFold,List.range'_succ,eqInputs] using out

private def ix (i : TileIndex sh) := TileShape.indexToList sh i
private def posted (s : RealState) (d : BlockPtr) (values : SourceTile) : RealState :=
  (TileShape.allIndices sh).foldl (fun t i => if d.inBounds (ix i) [0,1] then
    t.write d.region (d.address (ix i)) (.mk .bf16 (values i)) else t) s

/-- The final physical K10 source instruction writes the accumulator through
the capped 256×128 output descriptor and its two boundary checks. -/
private theorem source_store (n rows cols rank tr tc : Nat) (s : RealState) (values : SourceTile)
    (row : scalar s "tile_id_m" tr) (col : scalar s "tile_id_n" tc)
    (desc : s.regs .blockPtr sh "output_desc" =
      some (fun _ => (⟨"output",0,[rows,cols],sh,[cols,1],[0,0]⟩ : BlockPtr)))
    (acc : s.regs .bf16 sh "accum" = some values) :
    (sourceTileBody n rows cols rank)[5]?.bind (fun st => step model st s) =
      some (posted s (outputTile rows cols tr tc) values) := by
  change step model (.store .bf16 sh (.blockPtr writePointer [0,1]) (.alg (.ref .bf16 sh "accum")) .none) s = _
  rw [step,FP.Structural.evalExpr,FP.Structural.evalOp,acc]
  change store model (.blockPtr (d := .bf16) writePointer [0,1]) .none values s = _
  rw [store,writePointer_value rows cols tr tc s row col desc]
  rfl

private theorem active_address {rows cols tr tc : Nat} (i j : TileIndex sh)
    (ia : (outputTile rows cols tr tc).inBounds (ix i) [0,1])
    (ja : (outputTile rows cols tr tc).inBounds (ix j) [0,1])
    (eqn : (outputTile rows cols tr tc).address (ix i) = (outputTile rows cols tr tc).address (ix j)) :
    i = j := by
  rcases i with ⟨a,b,⟨⟩⟩
  rcases j with ⟨c,d,⟨⟩⟩
  simp [outputTile,ix,TileShape.indexToList] at ia ja eqn
  have hcol : 0 < cols := by omega
  have unique (r k : Nat) (bound : k < cols) :
     (r*cols+k)/cols = r ∧ (r*cols+k)%cols = k := by
    constructor
    · rw [Nat.mul_comm r cols,Nat.mul_add_div hcol,Nat.div_eq_of_lt bound,Nat.add_zero]
    · rw [Nat.mul_comm r cols,Nat.mul_add_mod,Nat.mod_eq_of_lt bound]
  have ha := unique (tr*256+a.val) (tc*128+b.val) ia.2
  have hc := unique (tr*256+c.val) (tc*128+d.val) ja.2
  rw [eqn] at ha
  have ac : a = c := by apply Fin.ext; omega
  have bd : b = d := by apply Fin.ext; omega
  simp [ac,bd]

private theorem posted_read (s : RealState) (p : BlockPtr) (values : SourceTile) (ls : List (TileIndex sh))
    (i : TileIndex sh) (memi : i ∈ ls) (active : p.inBounds (ix i) [0,1])
    (unique : ∀ j, p.inBounds (ix j) [0,1] → p.address (ix j) = p.address (ix i) → j = i) :
    (ls.foldl (fun t j => if p.inBounds (ix j) [0,1] then t.write p.region (p.address (ix j))
       (.mk .bf16 (values j)) else t) s).mem p.region (p.address (ix i)) = .mk .bf16 (values i) := by
  let off (j : TileIndex sh) := p.address (ix j)
  let en (j : TileIndex sh) := p.inBounds (ix j) [0,1]
  let val (j : TileIndex sh) : FP.Structural.Cell (WithBot ℝ) := .mk .bf16 (values j)
  change (ls.foldl (fun t j => if en j then t.write p.region (off j) (val j) else t) s).mem p.region (off i) = val i
  have go (ls : List (TileIndex sh)) (t : RealState)
      (hit : i ∈ ls ∨ t.mem p.region (off i) = val i) :
      (ls.foldl (fun t j => if en j then t.write p.region (off j) (val j) else t) t).mem p.region (off i) = val i := by
    induction ls generalizing t with
    | nil => simpa using hit
    | cons j js ih =>
      rw [List.foldl_cons]
      apply ih
      by_cases same : j = i
      · subst j; right; simp [en,active]
      · by_cases inJs : i ∈ js
        · exact Or.inl inJs
        · have was := hit.resolve_left (by simp [Ne.symm same,inJs])
          right
          by_cases on : en j
          · have diff : off i ≠ off j := fun h => same (unique j on h.symm)
            simp [on,FP.Structural.State.write,diff,was]
          · simpa [on] using was
  exact go _ _ (.inl memi)


private theorem posted_layout (t : RealState) (p : BlockPtr) (v : SourceTile)
    (h : Layout t n rows cols) : Layout (posted t p v) n rows cols := by
  unfold posted
  generalize TileShape.allIndices sh = ls
  induction ls generalizing t with
  | nil => exact h
  | cons i ls ih =>
    rw [List.foldl_cons]
    split
    · exact ih _ ⟨h.columns,h.input,h.output⟩
    · exact ih _ h

private def tileCols (cols : Nat) := (cols+127)/128
private def tileRow (cols pid : Nat) := pid / tileCols cols
private def tileCol (cols pid : Nat) := pid % tileCols cols

private theorem tile_index_row (n rows cols rank pid : Nat) (s : RealState)
    (nz : tileCols cols ≠ 0) (tile : scalar s "tile_id" pid) (num : scalar s "num_tiles_n" (tileCols cols)) :
    (sourceTileBody n rows cols rank)[0]?.bind (fun st => step model st s) =
      some (s.setReg "tile_id_m" .nat [] (fun _ => tileRow cols pid)) := by
  change step model (.assign .nat [] "tile_id_m" (.alg (.floorDiv .nat .nil (regNat "tile_id") (SourceSegment.checkedDivisor (regNat "num_tiles_n"))))) s = _
  unfold scalar at *
  simp [step,FP.Structural.evalExpr,FP.Structural.evalOp,regNat,SourceSegment.checkedDivisor,
    FP.Structural.numericEq,FP.Structural.bop,tile,num,nz]; rfl

private theorem tile_index_col (n rows cols rank pid : Nat) (s : RealState)
    (nz : tileCols cols ≠ 0) (tile : scalar s "tile_id" pid) (num : scalar s "num_tiles_n" (tileCols cols)) :
    (sourceTileBody n rows cols rank)[1]?.bind (fun st => step model st s) =
      some (s.setReg "tile_id_n" .nat [] (fun _ => tileCol cols pid)) := by
  change step model (.assign .nat [] "tile_id_n" (.alg (.mod .nat .nil (regNat "tile_id") (SourceSegment.checkedDivisor (regNat "num_tiles_n"))))) s = _
  unfold scalar at *
  simp [step,FP.Structural.evalExpr,FP.Structural.evalOp,regNat,SourceSegment.checkedDivisor,
    FP.Structural.numericEq,FP.Structural.bop,tile,num,nz]; rfl

set_option maxHeartbeats 5000000 in
/-- A single structural round, with no reset of the CTA state. -/
private theorem round_output {n rows cols : Nat} (r : Fin n) (pid : Nat) (nz : tileCols cols ≠ 0)
    (s : RealState) (layout : Layout s n rows cols) :
    let tr := tileRow cols pid
    let tc := tileCol cols pid
    let seed := physicalSender s n rows cols tr tc r 0
    let result := sourceFold s n rows cols tr tc r 1 (n-1) seed
    ∃ f, run model (tileBody n rows cols r) (s.setReg "tile_id" .nat [] (fun _ => pid)) = some f ∧
      Layout f n rows cols ∧
      (∀ i : TileIndex sh, (outputTile rows cols tr tc).inBounds (ix i) [0,1] →
       (f.mem "output" ((outputTile rows cols tr tc).address (ix i))).read .bf16 = result i) ∧
      ∀ region offset, (∀ i : TileIndex sh, (outputTile rows cols tr tc).inBounds (ix i) [0,1] →
        ((outputTile rows cols tr tc).region,(outputTile rows cols tr tc).address (ix i)) ≠ (region,offset)) →
        f.mem region offset = s.mem region offset := by
  let p := s
  have mem : p.mem = s.mem := rfl
  obtain ⟨nc,input,output⟩ := layout
  let tr := tileRow cols pid; let tc := tileCol cols pid
  let q := p.setReg "tile_id" .nat [] (fun _ => pid)
  let m := q.setReg "tile_id_m" .nat [] (fun _ => tr)
  let v := m.setReg "tile_id_n" .nat [] (fun _ => tc)
  let c := v.setReg "cur_rank" .nat [] (fun _ => (r.val+1)%n)
  let seed := physicalSender c n rows cols tr tc r 0
  let a := c.setReg "accum" .bf16 sh seed
  have recover (name : RegName) (d shape) (h : name ∉ (["tile_id_n","tile_id_m","tile_id"] : List RegName)) :
      v.regs d shape name = p.regs d shape name := by
    simp only [List.mem_cons,List.not_mem_nil,or_false,not_or] at h
    dsimp [v,m,q]
    rw [other_reg _ _ _ _ _ _ _ _ h.1, other_reg _ _ _ _ _ _ _ _ h.2.1,
      other_reg _ _ _ _ _ _ _ _ h.2.2]
  have cv : TileRegs v n rows cols tr tc := by
    constructor
    · exact ⟨(recover "num_tiles_n" _ _ (by decide)).trans nc,
        (recover "c_desc" _ _ (by decide)).trans input, (recover "output_desc" _ _ (by decide)).trans output⟩
    · exact (other_reg m "tile_id_n" "tile_id_m" .nat .nat [] [] _ (by decide)).trans (same_reg ..)
    · exact same_reg ..
  have cc : TileRegs c n rows cols tr tc := cv.keep "cur_rank" _ _ _ (by decide)
  have ca : TileRegs a n rows cols tr tc := cc.keep "accum" _ _ _ (by decide)
  have h0 := tile_index_row n rows cols r pid q nz (same_reg ..)
    ((other_reg p "tile_id" "num_tiles_n" .nat .nat [] [] _ (by decide)).trans nc)
  have h1 := tile_index_col n rows cols r pid m nz
    ((other_reg q "tile_id_m" "tile_id" .nat .nat [] [] _ (by decide)).trans (same_reg ..))
    ((other_reg q "tile_id_m" "num_tiles_n" .nat .nat [] [] _ (by decide)).trans
      ((other_reg p "tile_id" "num_tiles_n" .nat .nat [] [] _ (by decide)).trans nc))
  have h2 : (sourceTileBody n rows cols r)[2]?.bind (fun st => step model st v) = some c := by
    change step model (.assign .nat [] "cur_rank" (.alg (.constNat ((r.val+1)%n)))) v = _
    rw [step,FP.Structural.evalExpr,FP.Structural.evalOp]; rfl
  have h3 := source_load_lane n rows cols r tr tc ((r.val+1)%n) c Bool.true cc.row cc.col (same_reg ..) cc.input
  have seedVal : seed = loadValues c (inputTile n rows cols tr tc ((r.val+1)%n)) := by
    unfold seed physicalSender; rw [Nat.zero_add]
  change (sourceTileBody n rows cols r)[3]?.bind (fun st => step model st c) =
    some (c.setReg "accum" .bf16 sh (loadValues c (inputTile n rows cols tr tc ((r.val+1)%n)))) at h3
  rw [←seedVal] at h3
  have npos := r.isLt
  obtain ⟨t,folded,acc,fr,regs⟩ :=
    source_sender_fold n rows cols tr tc r 1 (n-1) (by omega) a ca seed (same_reg ..)
  let result := sourceFold a n rows cols tr tc r 1 (n-1) seed
  let dst := outputTile rows cols tr tc
  have written := source_store n rows cols r tr tc t result regs.row regs.col regs.output acc
  refine ⟨posted t dst result,?_,posted_layout t dst result regs.toLayout,?_,?_⟩
  · let body := sourceTileBody n rows cols r
    let at' (k : Fin 6) := body.get ⟨k.val,by change k.val < 6; exact k.isLt⟩
    change run model [at' 0,at' 1,at' 2,at' 3,at' 4,at' 5] q = _
    change step model (at' 0) q = some m at h0
    change step model (at' 1) m = some v at h1
    change step model (at' 2) v = some c at h2
    change step model (at' 3) c = some a at h3
    have h4 : step model (at' 4) a = some t := by
      change step model (.forRange "i" 1 n 1 (sourceSenderBody n rows cols r)) a = _
      rw [step]; exact folded
    change step model (at' 5) t = some (posted t dst result) at written
    rw [run,h0]; change run model _ m = _
    rw [run,h1]; change run model _ v = _
    rw [run,h2]; change run model _ c = _
    rw [run,h3]; change run model _ a = _
    rw [run,h4]; change run model _ t = _
    rw [run,written]; change run model [] _ = _; rw [run]
  · intro i active
    have member := TileShape.mem_allIndices sh i
    unfold posted
    generalize TileShape.allIndices sh = indices at member ⊢
    have cell := posted_read t dst result indices i member active
      (fun j h e => active_address j i h active e)
    have hmem : a.mem = s.mem := mem
    have cMem : c.mem = s.mem := mem
    have sameIn := funext (same_senders hmem n rows cols tr tc r)
    have sameSeed := same_senders cMem n rows cols tr tc r 0
    have out : result = sourceFold s n rows cols tr tc r 1 (n-1) (physicalSender s n rows cols tr tc r 0) := by
      unfold result sourceFold seed; rw [sameIn,sameSeed]
    exact (congrArg (fun z => z.read .bf16) cell).trans (congrFun out i)

  · intro region offset outside
    unfold posted
    generalize TileShape.allIndices sh = indices
    have hold := frame indices t (fun i => dst.inBounds (ix i) [0,1])
      (fun i => dst.address (ix i)) dst.region region offset (fun i => .mk .bf16 (result i)) outside
    have before : a.mem = s.mem := mem
    have addrEq := congrFun (congrFun fr region) offset
    have initialEq := congrFun (congrFun before region) offset
    exact Eq.trans hold (Eq.trans addrEq initialEq)


end
end VeriTile.Bench.T05.Capped.Run
