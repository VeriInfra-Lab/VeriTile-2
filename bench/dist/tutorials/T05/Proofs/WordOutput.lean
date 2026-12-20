import bench.dist.tutorials.T05.Proofs.WordLoop
/-! The default T05 K10 CTA, from its quoted BF16 instruction stream to its physical output. The source reads the rank-rotated scatter words and rounds after each addition. The caller supplies a placed scatter buffer. -/

namespace VeriTile.Bench.T05.BF16
open VeriTile.Interp VeriTile.Triton VeriTile.Tests.T05Pilot
set_option maxRecDepth 20000
set_option maxHeartbeats 3000000

abbrev SourceTile := TileIndex [256,64] → Option Word
private abbrev model := FPValue.partialAlgebra .bf16
private def loopBody : QStmt → List QStmt
  | .forRangeDyn _ _ _ _ b | .forRange _ _ _ _ b => b
  | _ => []
private abbrev sourceTileBody := Aligned.wordTileBody
def sourceSenderBody (n rows cols rank : Nat) : List QStmt :=
  (sourceTileBody n rows cols rank)[4]?.toList.flatMap loopBody

private def plus (a b : Option Word) : Option Word := do
  return FP.add .ieeeValue (← a) (← b)

/-- The actual sender loop's last assignment reads both BF16 register tiles.
It rounds each lane separately and changes only the accumulator register. -/
theorem source_accumulate_lane (n rows cols rank : Nat) (s : State (Option Word))
    (a b : SourceTile) (ha : s.getReg .bf16 [256,64] "accum" = some a)
    (hb : s.getReg .bf16 [256,64] "data" = some b) :
    (sourceSenderBody n rows cols rank)[2]?.bind (fun st => step model st s) =
      some (s.setReg "accum" .bf16 [256,64] (fun i => plus (a i) (b i))) := by
  change step model (.assign .bf16 [256,64] "accum" (.alg
    (.add .bf16 (.consSame (.consSame .nil)) (.ref .bf16 [256,64] "accum")
          (.ref .bf16 [256,64] "data")))) s = _
  rw [step,Interp.evalExpr,Interp.evalOp,Interp.evalOp,Interp.evalOp,ha,hb]
  apply congrArg (fun v => some (s.setReg "accum" .bf16 [256,64] v))
  funext i
  change model.binary none .bf16 .add (a i) (b i) = plus (a i) (b i)
  cases a i <;> cases b i <;> rfl

#axiomsClean source_accumulate_lane
private abbrev sh : TileShape := [256,64]
private abbrev WState := State (Option Word)
private def scaled (name : RegName) (stride : Nat) : QOp .int [] :=
  .mul .int .nil (.castNatToInt (.ref .nat [] name)) (.constInt stride)
private def readPointer (rows : Nat) : QOp .blockPtr sh :=
  .advanceBlockPtrDyn (.ref .blockPtr sh "c_desc")
    [.add .int .nil (scaled "tile_id_m" 256) (scaled "cur_rank" rows), scaled "tile_id_n" 64]
private def writePointer : QOp .blockPtr sh :=
  .advanceBlockPtrDyn (.ref .blockPtr sh "output_desc") [scaled "tile_id_m" 256,scaled "tile_id_n" 64]

private def inputTile {inputRegion : RegionName} (n rows cols tr tc sender : Nat) : BlockPtr :=
  ⟨inputRegion,0,[rows*n,cols],sh,[cols,1],[tr*256 + sender*rows,tc*64]⟩
private def outputTile (rows cols tr tc : Nat) : BlockPtr :=
  ⟨"output",0,[rows,cols],sh,[cols,1],[tr*256,tc*64]⟩

private def scalar (s : WState) (name : RegName) (v : Nat) : Prop :=
  s.getReg .nat [] name = some (fun _ => v)

private theorem readPointer_value {inputRegion : RegionName} (n rows cols tr tc sender : Nat) (s : WState)
    (row : scalar s "tile_id_m" tr) (col : scalar s "tile_id_n" tc)
    (src : scalar s "cur_rank" sender)
    (desc : s.getReg .blockPtr sh "c_desc" =
      some (fun _ => (⟨inputRegion,0,[rows*n,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))) :
    Interp.evalOp model none (readPointer rows) s = some (fun _ => inputTile (inputRegion := inputRegion) n rows cols tr tc sender) := by
  unfold scalar at *
  have hr : (tr : Int)*256+(sender : Int)*rows = ((tr*256+sender*rows : Nat) : Int) := by norm_cast
  have hc : (tc : Int)*64 = ((tc*64 : Nat) : Int) := by norm_cast
  simp [readPointer,scaled,Interp.evalOp,Interp.evalDeltas,desc,row,col,src,FP.Structural.bop,
    Interp.numeric,inputTile,sh]
  rw [hr,hc]
  rfl

private theorem writePointer_value (rows cols tr tc : Nat) (s : WState)
    (row : scalar s "tile_id_m" tr) (col : scalar s "tile_id_n" tc)
    (desc : s.getReg .blockPtr sh "output_desc" =
      some (fun _ => (⟨"output",0,[rows,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))) :
    Interp.evalOp model none writePointer s = some (fun _ => outputTile rows cols tr tc) := by
  unfold scalar at *
  have hr : (tr : Int)*256 = ((tr*256 : Nat) : Int) := by norm_cast
  have hc : (tc : Int)*64 = ((tc*64 : Nat) : Int) := by norm_cast
  simp [writePointer,scaled,Interp.evalOp,Interp.evalDeltas,desc,row,col,FP.Structural.bop,
    Interp.numeric,outputTile,sh]
  rw [hr,hc]
  rfl

private def loadValues (s : WState) (p : BlockPtr) : SourceTile := fun i =>
  let ix := TileShape.indexToList sh i
  if p.inBounds ix [0,1] then (s.read p.region (p.address ix)).read .bf16
  else some (FP.Value.zero .bf16)

/-- The physical BF16 load used for both the seed and the later sender.
The current tile location and rotated sender select the parent allocation;
out-of-bounds columns use the source's zero padding. -/
theorem source_load_lane_from {inputRegion : RegionName} (n rows cols rank tr tc sender : Nat) (s : WState) (first : Bool)
    (row : scalar s "tile_id_m" tr) (col : scalar s "tile_id_n" tc)
    (src : scalar s "cur_rank" sender)
    (desc : s.getReg .blockPtr sh "c_desc" =
      some (fun _ => (⟨inputRegion,0,[rows*n,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))) :
    (if first then (sourceTileBody n rows cols rank)[3]? else (sourceSenderBody n rows cols rank)[1]?).bind
       (fun st => step model st s) =
      some (s.setReg (if first then "accum" else "data") .bf16 sh
        (loadValues s (inputTile (inputRegion := inputRegion) n rows cols tr tc sender))) := by
  have ptr := readPointer_value (inputRegion := inputRegion) n rows cols tr tc sender s row col src desc
  cases first
  all_goals
    change step model (.assign .bf16 sh _ (.alg (.load .bf16 (.blockPtr (readPointer rows) [0,1]) .none .zero))) s = _
    rw [step,Interp.evalExpr,Interp.evalOp,ptr]
    rfl

#axiomsClean source_load_lane_from



private theorem same_reg (s : WState) (name : RegName) (d sh) (v) :
    (s.setReg name d sh v).getReg d sh name = some v := by
  change (s.setReg name d sh v).lift.regs d sh name = _
  rw [State.lift_setReg,FP.Structural.State.setReg_same]

private theorem other_reg (s : WState) (n n' : RegName) (d d' sh sh') (v) (ne : n' ≠ n) :
    (s.setReg n d sh v).getReg d' sh' n' = s.getReg d' sh' n' := by
  change (s.setReg n d sh v).lift.regs d' sh' n' = _
  rw [State.lift_setReg,FP.Structural.State.setReg_ne_name _ _ _ _ _ _ _ _ ne]
  rfl

private def regNat (n : RegName) := QOp.ref .nat [] n
private def checkedDivisor (x : QOp .nat []) : QOp .nat [] :=
  .natRequire (.ne .nat .nil x (.constNat 0)) x
private def senderStmt (n rank : Nat) : QStmt :=
  .assign .nat [] "cur_rank" (.alg (.mod .nat .nil
    (.add .nat .nil (.add .nat .nil (regNat "i") (.constNat rank)) (.constNat 1)) (checkedDivisor (.constNat n))))

private theorem sender_position (n rows cols rank k : Nat) (s : WState) (nz : n ≠ 0) (idx : scalar s "i" k) :
    (sourceSenderBody n rows cols rank)[0]?.bind (fun st => step model st s) =
       some (s.setReg "cur_rank" .nat [] (fun _ => (k + rank + 1) % n)) := by
  change step model (senderStmt n rank) s = _
  unfold scalar at idx
  simp [senderStmt,checkedDivisor,regNat,step,Interp.evalExpr,Interp.evalOp,
    Interp.numericEq,FP.Structural.bop,idx,nz]; rfl

private structure TileRegs {inputRegion : RegionName} (s : WState) (n rows cols tr tc : Nat) : Prop where
  row : scalar s "tile_id_m" tr
  col : scalar s "tile_id_n" tc
  input : s.getReg .blockPtr sh "c_desc" =
    some (fun _ => (⟨inputRegion,0,[rows*n,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))
  output : s.getReg .blockPtr sh "output_desc" =
    some (fun _ => (⟨"output",0,[rows,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))

private theorem TileRegs.keep {inputRegion : RegionName} {s : WState} {n rows cols tr tc : Nat} (ctl : TileRegs (inputRegion := inputRegion) s n rows cols tr tc)
    (name : RegName) (d sh') (v) (noncontrol : name ∈ (["i","cur_rank","accum","data"] : List RegName)) :
    TileRegs (inputRegion := inputRegion) (s.setReg name d sh' v) n rows cols tr tc := by
  simp only [List.mem_cons,List.not_mem_nil,or_false] at noncontrol
  obtain ⟨r,c,src,out⟩ := ctl
  rcases noncontrol with h|h|h|h <;> subst name
  all_goals constructor <;> first
    | (unfold scalar; rw [other_reg _ _ _ _ _ _ _ _ (by decide)]; assumption)
    | (rw [other_reg _ _ _ _ _ _ _ _ (by decide)]; assumption)

private def plusTile (a b : SourceTile) : SourceTile := fun i => plus (a i) (b i)
private def physicalSender {inputRegion : RegionName} (s : WState) (n rows cols tr tc rank k : Nat) : SourceTile :=
  loadValues s (inputTile (inputRegion := inputRegion) n rows cols tr tc ((k+rank+1)%n))

/-- A full iteration of K10's quoted sender loop reads the rotated physical
scatter shard and accumulates every BF16 lane; all memory is preserved. -/
private theorem sender_iteration {inputRegion : RegionName} (n rows cols tr tc rank k : Nat) (s : WState)
    (nz : n ≠ 0) (ctl : TileRegs (inputRegion := inputRegion) s n rows cols tr tc) (a : SourceTile)
    (acc : s.getReg .bf16 sh "accum" = some a) :
    ∃ t, run model (sourceSenderBody n rows cols rank) (s.setReg "i" .nat [] (fun _ => k)) = some t ∧
      t.getReg .bf16 sh "accum" = some (plusTile a (physicalSender (inputRegion := inputRegion) s n rows cols tr tc rank k)) ∧
      t.read = s.read ∧ TileRegs (inputRegion := inputRegion) t n rows cols tr tc := by
  let si := s.setReg "i" .nat [] (fun _ => k)
  let sc := si.setReg "cur_rank" .nat [] (fun _ => (k+rank+1)%n)
  let b := physicalSender (inputRegion := inputRegion) s n rows cols tr tc rank k
  let sd := sc.setReg "data" .bf16 sh b
  have ci : TileRegs (inputRegion := inputRegion) si n rows cols tr tc := ctl.keep "i" _ _ _ (by decide)
  have cc : TileRegs (inputRegion := inputRegion) sc n rows cols tr tc := ci.keep "cur_rank" _ _ _ (by decide)
  have cd : TileRegs (inputRegion := inputRegion) sd n rows cols tr tc := cc.keep "data" _ _ _ (by decide)
  have h0 := sender_position n rows cols rank k si nz (same_reg ..)
  have h1 := source_load_lane_from (inputRegion := inputRegion) n rows cols rank tr tc ((k+rank+1)%n) sc Bool.false cc.row cc.col
    (same_reg ..) cc.input
  have a' : sd.getReg .bf16 sh "accum" = some a := by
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

/-- For each lane, fold the actual rounded sender words in the K10 source's
order. The initial accumulator is the seed load at rotated sender zero. -/
def sourceFoldFrom {inputRegion : RegionName} (s : WState) (n rows cols tr tc rank : Nat) (k count : Nat) (a : SourceTile) : SourceTile :=
  ((List.range' k count).map (physicalSender (inputRegion := inputRegion) s n rows cols tr tc rank)).foldl plusTile a

private theorem same_senders {inputRegion : RegionName} {s t : WState} (mem : t.read = s.read)
    (n rows cols tr tc rank k : Nat) :
    physicalSender (inputRegion := inputRegion) t n rows cols tr tc rank k = physicalSender (inputRegion := inputRegion) s n rows cols tr tc rank k := by
  unfold physicalSender loadValues
  rw [mem]

/-- Execute every remaining iteration of the reflected sender loop for any
rank count. Each physical input word is read before its BF16 addition. -/
theorem source_sender_fold_from {inputRegion : RegionName} (n rows cols tr tc rank : Nat) (k count : Nat) (stop : k+count=n)
    (s : WState) (ctl : TileRegs (inputRegion := inputRegion) s n rows cols tr tc) (a : SourceTile)
    (acc : s.getReg .bf16 sh "accum" = some a) :
    ∃ t, Interp.range model "i" k n 1 (sourceSenderBody n rows cols rank) s = some t ∧
      t.getReg .bf16 sh "accum" = some (sourceFoldFrom (inputRegion := inputRegion) s n rows cols tr tc rank k count a) ∧
      t.read = s.read ∧ TileRegs (inputRegion := inputRegion) t n rows cols tr tc := by
  induction count generalizing k s a with
  | zero =>
    have h : ¬ k < n := by omega
    refine ⟨s,?_,acc,rfl,ctl⟩
    rw [Interp.range]; simp [h]
  | succ count ih =>
    have h : k < n := by omega
    obtain ⟨t,step',acc',mem,ctl'⟩ := sender_iteration (inputRegion := inputRegion) n rows cols tr tc rank k s (by omega) ctl a acc
    obtain ⟨u,ran,out,fr,regs⟩ := ih (k+1) (by omega) t ctl' _ acc'
    refine ⟨u,?_,?_,fr.trans mem,regs⟩
    · rw [Interp.range]; simpa [h,step'] using ran
    · have eqInputs : physicalSender (inputRegion := inputRegion) t n rows cols tr tc rank = physicalSender (inputRegion := inputRegion) s n rows cols tr tc rank :=
        funext (same_senders (inputRegion := inputRegion) mem n rows cols tr tc rank)
      simpa [sourceFoldFrom,List.range'_succ,eqInputs] using out

#axiomsClean source_sender_fold_from

private def ix (i : TileIndex sh) := TileShape.indexToList sh i
private def posted (s : WState) (d : BlockPtr) (values : SourceTile) : WState :=
  s.scatter (TileShape.allIndices sh) (fun i => d.inBounds (ix i) [0,1])
    (fun i => (d.region,d.address (ix i))) (fun i _ => .mk .bf16 (values i))

/-- The final physical K10 source instruction writes the accumulator through
the default 256×64 output descriptor and its two boundary checks. -/
theorem source_store (n rows cols rank tr tc : Nat) (s : WState) (values : SourceTile)
    (row : scalar s "tile_id_m" tr) (col : scalar s "tile_id_n" tc)
    (desc : s.getReg .blockPtr sh "output_desc" =
      some (fun _ => (⟨"output",0,[rows,cols],sh,[cols,1],[0,0]⟩ : BlockPtr)))
    (acc : s.getReg .bf16 sh "accum" = some values) :
    (sourceTileBody n rows cols rank)[5]?.bind (fun st => step model st s) =
      some (posted s (outputTile rows cols tr tc) values) := by
  change step model (.store .bf16 sh (.blockPtr writePointer [0,1]) (.alg (.ref .bf16 sh "accum")) .none) s = _
  rw [step,Interp.evalExpr,Interp.evalOp,acc]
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
  have ha := unique (tr*256+a.val) (tc*64+b.val) ia.2
  have hc := unique (tr*256+c.val) (tc*64+d.val) ja.2
  rw [eqn] at ha
  have ac : a = c := by apply Fin.ext; omega
  have bd : b = d := by apply Fin.ext; omega
  simp [ac,bd]

private theorem posted_read (s : WState) (p : BlockPtr) (values : SourceTile) (ls : List (TileIndex sh))
    (i : TileIndex sh) (memi : i ∈ ls) (active : p.inBounds (ix i) [0,1])
    (unique : ∀ j, p.inBounds (ix j) [0,1] → p.address (ix j) = p.address (ix i) → j = i) :
    (s.scatter ls (fun j => p.inBounds (ix j) [0,1]) (fun j => (p.region,p.address (ix j)))
      (fun j _ => .mk .bf16 (values j))).read p.region (p.address (ix i)) = .mk .bf16 (values i) := by
  change (s.scatter ls _ _ _).lift.mem p.region (p.address (ix i)) = .mk .bf16 (values i)
  rw [State.lift_scatter]
  let off (j : TileIndex sh) := p.address (ix j)
  let en (j : TileIndex sh) := p.inBounds (ix j) [0,1]
  let val (j : TileIndex sh) : FP.Structural.Cell (Option Word) := .mk .bf16 (values j)
  change (ls.foldl (fun t j => if en j then t.write p.region (off j) (val j) else t) s.lift).mem p.region (off i) = val i
  have go (ls : List (TileIndex sh)) (t : FP.Structural.State (Option Word))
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

/-- Every valid lane reads back its own physical BF16 word after the quoted
store, including the active columns of a short last column block. -/
theorem source_store_readback (n rows cols rank tr tc : Nat) (s : WState) (values : SourceTile)
    (row : scalar s "tile_id_m" tr) (col : scalar s "tile_id_n" tc)
    (desc : s.getReg .blockPtr sh "output_desc" =
      some (fun _ => (⟨"output",0,[rows,cols],sh,[cols,1],[0,0]⟩ : BlockPtr)))
    (acc : s.getReg .bf16 sh "accum" = some values) (i : TileIndex sh)
    (active : (outputTile rows cols tr tc).inBounds (ix i) [0,1]) :
    ∃ t, (sourceTileBody n rows cols rank)[5]?.bind (fun st => step model st s) = some t ∧
      (t.read "output" ((outputTile rows cols tr tc).address (ix i))).read .bf16 = values i := by
  refine ⟨_,source_store n rows cols rank tr tc s values row col desc acc,?_⟩
  have cell := posted_read s (outputTile rows cols tr tc) values (TileShape.allIndices sh) i (TileShape.mem_allIndices sh i) active
    (fun j h e => active_address j i h active e)
  exact congrArg (fun c => c.read .bf16) cell

#axiomsClean source_store_readback


/-- Masked descriptor stores leave every address outside the active lanes unchanged. -/
theorem scatter_read_outside {ι : Type} (lanes : List ι) (active : ι → Bool)
    (address : ι → RegionName × Nat)
    (value : ι → FP.Structural.Cell (Option Word) → FP.Structural.Cell (Option Word))
    (s : State (Option Word)) (region : RegionName) (offset : Nat)
    (outside : ∀ i ∈ lanes, active i = Bool.true → address i ≠ (region,offset)) :
    (s.scatter lanes active address value).read region offset = s.read region offset := by
  induction lanes generalizing s with
  | nil => rfl
  | cons i rest ih =>
    have tail : ∀ j ∈ rest, active j = Bool.true → address j ≠ (region,offset) :=
      fun j hj => outside j (List.mem_cons_of_mem i hj)
    change ((if active i then s.write (address i).1 (address i).2
        (value i (s.read (address i).1 (address i).2)) else s).scatter rest active address value).read
        region offset = s.read region offset
    rw [ih _ tail]
    by_cases on : active i = Bool.true
    · have different := outside i (List.mem_cons_self) on
      simp [on,State.write,State.read,Std.HashMap.getD_insert,different]
    · simp [on]

private def tileCols (cols : Nat) := (cols+63)/64
private def tileRow (cols pid : Nat) := pid / tileCols cols
private def tileCol (cols pid : Nat) := pid % tileCols cols

private theorem tile_index_row (n rows cols rank pid : Nat) (s : WState)
    (nz : tileCols cols ≠ 0) (tile : scalar s "tile_id" pid) (num : scalar s "num_tiles_n" (tileCols cols)) :
    (sourceTileBody n rows cols rank)[0]?.bind (fun st => step model st s) =
      some (s.setReg "tile_id_m" .nat [] (fun _ => tileRow cols pid)) := by
  change step model (.assign .nat [] "tile_id_m" (.alg (.floorDiv .nat .nil (regNat "tile_id") (checkedDivisor (regNat "num_tiles_n"))))) s = _
  unfold scalar at *
  simp [step,Interp.evalExpr,Interp.evalOp,regNat,checkedDivisor,
    Interp.numericEq,FP.Structural.bop,tile,num,nz]; rfl

private theorem tile_index_col (n rows cols rank pid : Nat) (s : WState)
    (nz : tileCols cols ≠ 0) (tile : scalar s "tile_id" pid) (num : scalar s "num_tiles_n" (tileCols cols)) :
    (sourceTileBody n rows cols rank)[1]?.bind (fun st => step model st s) =
      some (s.setReg "tile_id_n" .nat [] (fun _ => tileCol cols pid)) := by
  change step model (.assign .nat [] "tile_id_n" (.alg (.mod .nat .nil (regNat "tile_id") (checkedDivisor (regNat "num_tiles_n"))))) s = _
  unfold scalar at *
  simp [step,Interp.evalExpr,Interp.evalOp,regNat,checkedDivisor,
    Interp.numericEq,FP.Structural.bop,tile,num,nz]; rfl

set_option maxHeartbeats 5000000 in
/-- A full source CTA writes its BF16 sender fold to every valid lane's
physical output word. The input is the initial scatter allocation. -/
theorem source_kernel_output_from {inputRegion : RegionName} {n rows cols : Nat} (r : Fin n) (pid : Fin (Whole.tiles rows cols))
    (s : WState) (id : s.pids 0 = pid.val) (grid : s.numPids 0 = Whole.tiles rows cols) :
    let tr := tileRow cols pid
    let tc := tileCol cols pid
    let seed := physicalSender (inputRegion := inputRegion) s n rows cols tr tc r 0
    let result := sourceFoldFrom (inputRegion := inputRegion) s n rows cols tr tc r 1 (n-1) seed
    ∃ f, interp model (ringAt.mirror inputRegion "output" rows cols r n 256 64) s = some f ∧
      (∀ i : TileIndex sh, (outputTile rows cols tr tc).inBounds (ix i) [0,1] →
       (f.read "output" ((outputTile rows cols tr tc).address (ix i))).read .bf16 = result i) ∧
      ∀ region offset, (∀ i : TileIndex sh, (outputTile rows cols tr tc).inBounds (ix i) [0,1] →
        ((outputTile rows cols tr tc).region,(outputTile rows cols tr tc).address (ix i)) ≠ (region,offset)) →
        f.read region offset = s.read region offset := by
  obtain ⟨p,pre,kernel⟩ := Aligned.word_kernel_tile_from (inputRegion := inputRegion) n rows cols r pid s id grid
  obtain ⟨nc,input,output,mem⟩ := Aligned.word_prologue_layout_from (inputRegion := inputRegion) n rows cols r s p pre
  let tr := tileRow cols pid; let tc := tileCol cols pid
  let q := p.setReg "tile_id" .nat [] (fun _ => pid.val)
  let m := q.setReg "tile_id_m" .nat [] (fun _ => tr)
  let v := m.setReg "tile_id_n" .nat [] (fun _ => tc)
  let c := v.setReg "cur_rank" .nat [] (fun _ => (r.val+1)%n)
  let seed := physicalSender (inputRegion := inputRegion) c n rows cols tr tc r 0
  let a := c.setReg "accum" .bf16 sh seed
  have recover (name : RegName) (d shape) (h : name ∉ (["tile_id_n","tile_id_m","tile_id"] : List RegName)) :
      v.getReg d shape name = p.getReg d shape name := by
    simp only [List.mem_cons,List.not_mem_nil,or_false,not_or] at h
    dsimp [v,m,q]
    rw [other_reg _ _ _ _ _ _ _ _ h.1, other_reg _ _ _ _ _ _ _ _ h.2.1,
      other_reg _ _ _ _ _ _ _ _ h.2.2]
  have cv : TileRegs (inputRegion := inputRegion) v n rows cols tr tc := by
    constructor
    · exact (other_reg m "tile_id_n" "tile_id_m" .nat .nat [] [] _ (by decide)).trans (same_reg ..)
    · exact same_reg ..
    · exact (recover "c_desc" _ _ (by decide)).trans input
    · exact (recover "output_desc" _ _ (by decide)).trans output
  have cc : TileRegs (inputRegion := inputRegion) c n rows cols tr tc := cv.keep "cur_rank" _ _ _ (by decide)
  have ca : TileRegs (inputRegion := inputRegion) a n rows cols tr tc := cc.keep "accum" _ _ _ (by decide)
  have nz : tileCols cols ≠ 0 := by
    intro h
    have bound : pid.val < ((rows + 255) / 256) * tileCols cols := pid.isLt
    simp [h] at bound
  have h0 := tile_index_row n rows cols r pid q nz (same_reg ..)
    ((other_reg p "tile_id" "num_tiles_n" .nat .nat [] [] _ (by decide)).trans nc)
  have h1 := tile_index_col n rows cols r pid m nz
    ((other_reg q "tile_id_m" "tile_id" .nat .nat [] [] _ (by decide)).trans (same_reg ..))
    ((other_reg q "tile_id_m" "num_tiles_n" .nat .nat [] [] _ (by decide)).trans
      ((other_reg p "tile_id" "num_tiles_n" .nat .nat [] [] _ (by decide)).trans nc))
  have h2 : (sourceTileBody n rows cols r)[2]?.bind (fun st => step model st v) = some c := by
    change step model (.assign .nat [] "cur_rank" (.alg (.constNat ((r.val+1)%n)))) v = _
    rw [step,Interp.evalExpr,Interp.evalOp]; rfl
  have h3 := source_load_lane_from (inputRegion := inputRegion) n rows cols r tr tc ((r.val+1)%n) c Bool.true cc.row cc.col (same_reg ..) cc.input
  have seedVal : seed = loadValues c (inputTile (inputRegion := inputRegion) n rows cols tr tc ((r.val+1)%n)) := by
    unfold seed physicalSender; rw [Nat.zero_add]
  change (sourceTileBody n rows cols r)[3]?.bind (fun st => step model st c) =
    some (c.setReg "accum" .bf16 sh (loadValues c (inputTile (inputRegion := inputRegion) n rows cols tr tc ((r.val+1)%n)))) at h3
  rw [←seedVal] at h3
  have npos := r.isLt
  obtain ⟨t,folded,acc,fr,regs⟩ :=
    source_sender_fold_from (inputRegion := inputRegion) n rows cols tr tc r 1 (n-1) (by omega) a ca seed (same_reg ..)
  let result := sourceFoldFrom (inputRegion := inputRegion) a n rows cols tr tc r 1 (n-1) seed
  let dst := outputTile rows cols tr tc
  have written := source_store n rows cols r tr tc t result regs.row regs.col regs.output acc
  refine ⟨posted t dst result,?_,?_,?_⟩
  · rw [kernel]
    let body := sourceTileBody n rows cols r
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
    have cell := posted_read t dst result (TileShape.allIndices sh) i (TileShape.mem_allIndices sh i) active
      (fun j h e => active_address j i h active e)
    have hmem : a.read = s.read := mem
    have cMem : c.read = s.read := mem
    have sameIn := funext (same_senders (inputRegion := inputRegion) hmem n rows cols tr tc r)
    have sameSeed := same_senders (inputRegion := inputRegion) cMem n rows cols tr tc r 0
    have out : result = sourceFoldFrom (inputRegion := inputRegion) s n rows cols tr tc r 1 (n-1) (physicalSender (inputRegion := inputRegion) s n rows cols tr tc r 0) := by
      unfold result sourceFoldFrom seed; rw [sameIn,sameSeed]
    exact (congrArg (fun z => z.read .bf16) cell).trans (congrFun out i)

  · intro region offset outside
    have hold := scatter_read_outside (TileShape.allIndices sh) (fun i => dst.inBounds (ix i) [0,1])
      (fun i => (dst.region,dst.address (ix i))) (fun i _ => .mk .bf16 (result i)) t region offset
      (fun i _ => outside i)
    have before : a.read = s.read := mem
    have addrEq := congrFun (congrFun fr region) offset
    have initialEq := congrFun (congrFun before region) offset
    exact Eq.trans hold (Eq.trans addrEq initialEq)

#axiomsClean source_kernel_output_from

private def senderAt {n : Nat} (r : Fin n) (k : Nat) : Fin n :=
  ⟨(k+r.val+1)%n,Nat.mod_lt _ (Nat.zero_lt_of_lt r.isLt)⟩

private theorem ranked_senders {n : Nat} (r : Fin n) :
    senderAt r 0 :: (List.range' 1 (n-1)).map (senderAt r) = senders r := by
  have hlen : (senders r).length = n := by simp [senders]
  have hn := r.isLt
  apply List.ext_getElem
  · simp only [List.length_cons,List.length_map,List.length_range',hlen]; omega
  · intro k hk hk'
    apply Fin.ext
    rw [source_index r k hk']
    cases k with
    | zero => rfl
    | succ k => simp [senderAt, Nat.add_comm 1 k]

private theorem fold_lane (ls : List SourceTile) (a : SourceTile) (i : TileIndex sh) :
    (ls.foldl plusTile a) i = (ls.map (fun x => x i)).foldl plus (a i) := by
  induction ls generalizing a with
  | nil => rfl
  | cons x xs ih => exact ih (plusTile a x)

private theorem fold_words (ls : List Word) (a : Word) :
    (ls.map some).foldl plus (some a) = some (ls.foldl (FP.add .ieeeValue) a) := by
  induction ls generalizing a with
  | nil => rfl
  | cons x xs ih => exact ih (FP.add .ieeeValue a x)

private theorem source_fold_words {inputRegion : RegionName} {n rows cols tr tc : Nat} (r : Fin n) (s : WState)
    (i : TileIndex sh) (w : Fin n → Word)
    (placed : ∀ k, physicalSender (inputRegion := inputRegion) s n rows cols tr tc r k i = some (w (senderAt r k))) :
    sourceFoldFrom (inputRegion := inputRegion) s n rows cols tr tc r 1 (n-1) (physicalSender (inputRegion := inputRegion) s n rows cols tr tc r 0) i =
      some (addWords ((senders r).map w)) := by
  rw [←ranked_senders r]
  unfold sourceFoldFrom
  rw [fold_lane,placed]
  simp only [List.map_map,Function.comp_def,placed,List.map_cons,addWords]
  have eq : ((List.range' 1 (n-1)).map (fun k => some (w (senderAt r k)))) =
      (((List.range' 1 (n-1)).map (fun k => w (senderAt r k))).map some) := by simp [Function.comp_def]
  rw [eq,fold_words]

private def laneOf {rows cols : Nat} (u : Coordinate rows cols) : TileIndex sh :=
  (⟨u.1.val%256,Nat.mod_lt _ (by decide)⟩,⟨u.2.val%64,Nat.mod_lt _ (by decide)⟩,PUnit.unit)

open private tile_coords from bench.dist.tutorials.T05.Proofs.AlignedFootprint in
private theorem coordinate_lane {rows cols : Nat} (u : Coordinate rows cols) :
    tileRow cols (tileIndex u) * 256 + (u.1.val%256) = u.1.val ∧
    tileCol cols (tileIndex u) * 64 + (u.2.val%64) = u.2.val := tile_coords u

/-- At a valid output coordinate, each sender descriptor addresses the named
row of that sender. This holds on a short last row tile because the selected
lane lies inside the shard. Other lanes may read across the shard boundary. -/
theorem valid_output_of_placement_from {inputRegion : RegionName} {n rows cols : Nat} (r : Fin n) (u : Coordinate rows cols)
    (s : State (Option Word))
    (id : s.pids 0 = tileIndex u) (grid : s.numPids 0 = Whole.tiles rows cols)
    (word : Fin n → Fin (n*rows) × Fin cols → Word)
    (placed : ∀ q : Fin n, (s.read inputRegion ((q.val*rows+u.1.val)*cols+u.2.val)).read .bf16 =
       some (word q (finProdFinEquiv (r,u.1),u.2))) :
    ∃ f, interp (FPValue.partialAlgebra .bf16) (ringAt.mirror inputRegion "output" rows cols r n 256 64) s = some f ∧
      (f.read "output" (u.1.val*cols+u.2.val)).read .bf16 =
        some (addWords ((senders r).map (fun q => word q (finProdFinEquiv (r,u.1),u.2)))) := by
  let pid := (⟨tileIndex u, tileIndex_lt_grid u⟩ : Fin (Whole.tiles rows cols))
  let tr := tileRow cols pid
  let tc := tileCol cols pid
  let i := laneOf u
  have ⟨row,col⟩ := coordinate_lane u
  change tr*256 + u.1.val%256 = _ at row
  change tc*64 + u.2.val%64 = _ at col
  obtain ⟨f,ran,out,_⟩ := source_kernel_output_from (inputRegion := inputRegion) r pid s id grid
  have active : (outputTile rows cols tr tc).inBounds (ix i) [0,1] := by
    simpa [outputTile,i,laneOf,ix,TileShape.indexToList,row,col] using And.intro u.1.isLt u.2.isLt
  have addr : (outputTile rows cols tr tc).address (ix i) = u.1.val*cols+u.2.val := by
    simp [outputTile,i,laneOf,ix,TileShape.indexToList,row,col]
  have actual := out i active
  change (f.read "output" ((outputTile rows cols tr tc).address (ix i))).read .bf16 = _ at actual
  rw [addr] at actual
  refine ⟨f,ran,actual.trans (source_fold_words (inputRegion := inputRegion) r s i _ ?_)⟩
  intro k
  let q := senderAt r k
  have reordered : tr*256+q.val*rows+u.1.val%256 = q.val*rows+u.1.val := by omega
  have valid : q.val*rows+u.1.val < rows*n := calc
    _ < (q.val+1)*rows := by rw [Nat.succ_mul]; exact Nat.add_lt_add_left u.1.isLt _
    _ ≤ n*rows := Nat.mul_le_mul_right rows q.isLt
    _ = rows*n := Nat.mul_comm _ _
  change loadValues s (inputTile (inputRegion := inputRegion) n rows cols tr tc q) i = _
  simpa [loadValues,inputTile,i,laneOf,TileShape.indexToList,valid,row,col,reordered,u.2.isLt] using placed q

#axiomsClean valid_output_of_placement_from
#print_trust_assumptions valid_output_of_placement_from

/-- The physical BF16 output at any valid coordinate decodes to signed S7
when its sender words are finite and its intermediate sums are exact in BF16.
This statement concerns the selected output word of the default CTA. -/
theorem valid_output_s7 {n rows cols : Nat} (r : Fin n) (u : Coordinate rows cols)
    (s : State (Option Word))
    (id : s.pids 0 = tileIndex u) (grid : s.numPids 0 = Whole.tiles rows cols)
    (word : Fin n → Fin (n*rows) × Fin cols → Word)
    (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (placed : ∀ q : Fin n, (s.read "scatter" ((q.val*rows+u.1.val)*cols+u.2.val)).read .bf16 =
       some (word q (finProdFinEquiv (r,u.1),u.2)))
    (finite : ∀ q, (word q (finProdFinEquiv (r,u.1),u.2)).toRat? =
       some (value q (finProdFinEquiv (r,u.1),u.2)))
    (exactSums : ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,u.1),u.2)))) :
    ∃ f, interp (FPValue.partialAlgebra .bf16) (ringAt.mirror "scatter" "output" rows cols r n 256 64) s = some f ∧
      (((f.read "output" (u.1.val*cols+u.2.val)).read .bf16).bind FP.Value.toRat?).map
         (fun v : Rat => (v : ℝ)) =
        some (VeriTile.Dist.reduceScatter (fun dst _ => shapeOrder (senders dst))
          (fun src c => (value src c : ℝ)) r u) := by
  obtain ⟨f,ran,physical⟩ := valid_output_of_placement_from (inputRegion := "scatter") r u s id grid word placed
  refine ⟨f,ran,?_⟩
  rw [physical]
  exact reduceScatter_exact word value r u.1 u.2 finite exactSums

#axiomsClean valid_output_s7
#print_trust_assumptions valid_output_s7

set_option linter.unusedVariables false in
/-- The aligned-shard interface retained for existing callers. -/
theorem source_output_of_placement {n rows cols : Nat} (r : Fin n) (u : Coordinate rows cols)
    (aligned : 256 ∣ rows) (s : State (Option Word))
    (id : s.pids 0 = tileIndex u) (grid : s.numPids 0 = Whole.tiles rows cols)
    (word : Fin n → Fin (n*rows) × Fin cols → Word)
    (placed : ∀ q : Fin n, (s.read "scatter" ((q.val*rows+u.1.val)*cols+u.2.val)).read .bf16 =
       some (word q (finProdFinEquiv (r,u.1),u.2))) :
    ∃ f, interp (FPValue.partialAlgebra .bf16) (ringAt.mirror "scatter" "output" rows cols r n 256 64) s = some f ∧
      (f.read "output" (u.1.val*cols+u.2.val)).read .bf16 =
        some (addWords ((senders r).map (fun q => word q (finProdFinEquiv (r,u.1),u.2)))) :=
  valid_output_of_placement_from (inputRegion := "scatter") r u s id grid word placed

set_option linter.unusedVariables false in
/-- The aligned-shard interface retained for existing callers. -/
theorem source_output_s7 {n rows cols : Nat} (r : Fin n) (u : Coordinate rows cols)
    (aligned : 256 ∣ rows) (s : State (Option Word))
    (id : s.pids 0 = tileIndex u) (grid : s.numPids 0 = Whole.tiles rows cols)
    (word : Fin n → Fin (n*rows) × Fin cols → Word)
    (value : Fin n → Fin (n*rows) × Fin cols → Rat)
    (placed : ∀ q : Fin n, (s.read "scatter" ((q.val*rows+u.1.val)*cols+u.2.val)).read .bf16 =
       some (word q (finProdFinEquiv (r,u.1),u.2)))
    (finite : ∀ q, (word q (finProdFinEquiv (r,u.1),u.2)).toRat? =
       some (value q (finProdFinEquiv (r,u.1),u.2)))
    (exactSums : ExactOrder ((senders r).map (fun q => value q (finProdFinEquiv (r,u.1),u.2)))) :
    ∃ f, interp (FPValue.partialAlgebra .bf16) (ringAt.mirror "scatter" "output" rows cols r n 256 64) s = some f ∧
      (((f.read "output" (u.1.val*cols+u.2.val)).read .bf16).bind FP.Value.toRat?).map
         (fun v : Rat => (v : ℝ)) =
        some (VeriTile.Dist.reduceScatter (fun dst _ => shapeOrder (senders dst))
          (fun src c => (value src c : ℝ)) r u) :=
  valid_output_s7 r u s id grid word value placed finite exactSums

#axiomsClean source_output_of_placement
#axiomsClean source_output_s7

theorem source_load_lane : type_of% (@source_load_lane_from ("scatter" : RegionName)) := (@source_load_lane_from ("scatter" : RegionName))

abbrev sourceFold := @sourceFoldFrom ("scatter" : RegionName)

theorem source_sender_fold : type_of% (@source_sender_fold_from ("scatter" : RegionName)) := (@source_sender_fold_from ("scatter" : RegionName))

theorem source_kernel_output : type_of% (@source_kernel_output_from ("scatter" : RegionName)) := (@source_kernel_output_from ("scatter" : RegionName))

theorem valid_output_of_placement : type_of% (@valid_output_of_placement_from ("scatter" : RegionName)) := (@valid_output_of_placement_from ("scatter" : RegionName))

end VeriTile.Bench.T05.BF16
