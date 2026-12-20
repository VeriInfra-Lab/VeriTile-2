import bench.dist.tutorials.T05.Proofs.PhysicalHB
import VeriTile.Interp.Bridge.RealAlgebra
import bench.dist.tutorials.T05.Proofs.WordOutput

/-! The default K10 CTA executed by the S4 launch. The kernel sees a BF16-typed
view of rank-local distributed memory in the real instruction algebra. Its
masked writes are projected back to the same global addresses. The structural
proof follows the seven launch instructions, rotated sender loads, accumulation
and final descriptor store. -/
namespace VeriTile.Bench.T05.SourceSegment
open VeriTile.Triton VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open FP.Structural
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 3500000
private abbrev model := VeriTile.Interp.realAlgebra
private abbrev RealState := FP.Structural.State (WithBot ℝ)
private def statements (n rows cols rank : Nat) : List ComputeStmt :=
  let .mk _ _ code := ringAt "scatter" "output" rows cols rank n 256 64
  code

/-- Body of the default grid-stride loop in the quoted K10 quotation. -/
private def tileBody (n rows cols rank : Nat) : List ComputeStmt :=
  match (statements n rows cols rank)[7]? with
  | some (ComputeStmt.forRangeDyn _ _ _ _ body) => body
  | _ => []

/-- Execute both descriptor creations and all five launch-register assignments
of the quoted K10 before entering its outer range. -/
private def prologue (n rows cols rank : Nat) (s : RealState) : Option RealState :=
  run model ((statements n rows cols rank).take 7) s

private theorem default_grid_range (rows cols : Nat) (pid : Fin (Whole.tiles rows cols))
    (body : List ComputeStmt) (s : RealState) :
    range model "tile_id" pid
      (Whole.tiles rows cols) (Whole.tiles rows cols) body s =
    run model body
      (s.setReg "tile_id" .nat [] (fun _ => pid.val)) := by
  have pos : Whole.tiles rows cols ≠ 0 := by have := pid.isLt; omega
  have last : ¬ (pid.val + Whole.tiles rows cols < Whole.tiles rows cols) := by omega
  rw [FP.Structural.range]
  simp only [if_neg pos,if_pos pid.isLt]
  cases actual : run model body
    (s.setReg "tile_id" .nat [] (fun _ => pid.val)) with
  | none => rfl
  | some t =>
    change FP.Structural.range _ _ (pid.val + Whole.tiles rows cols) _ _ _ t = some t
    rw [FP.Structural.range]
    simp [pos,last]

private theorem step_loop (rows cols : Nat) (pid : Fin (Whole.tiles rows cols))
    (body : List ComputeStmt) (s : RealState)
    (h₁ : s.regs .nat [] "pid" = some (fun _ => pid.val))
    (h₂ : s.regs .nat [] "total_tiles" = some (fun _ => Whole.tiles rows cols))
    (h₃ : s.regs .nat [] "num_pid" = some (fun _ => Whole.tiles rows cols)) :
    step model (.forRangeDyn "tile_id" (.ref .nat [] "pid") (.ref .nat [] "total_tiles")
      (.ref .nat [] "num_pid") body) s =
      run model body (s.setReg "tile_id" .nat [] (fun _ => pid.val)) := by
  simpa only [step,FP.Structural.evalOp,h₁,h₂,h₃,Option.bind_some,bind,Option.bind]
    using default_grid_range rows cols pid body s

private theorem get_same (s : RealState) (d : TileDType) (sh : TileShape) (name : RegName)
    (v : FP.Structural.Values (WithBot ℝ) d sh) :
    (s.setReg name d sh v).regs d sh name = some v := by exact State.setReg_same ..
private theorem get_other (s : RealState) (d e : TileDType) (sh sh' : TileShape) (name other : RegName)
    (v : FP.Structural.Values (WithBot ℝ) d sh) (diff : name ≠ other) :
    (s.setReg name d sh v).regs e sh' other = s.regs e sh' other := by
  exact State.setReg_ne_name _ _ _ _ _ _ _ _ diff.symm
private theorem grid_set (s : RealState) (n d sh v) :
    (s.setReg n d sh v).numPids = s.numPids := rfl

/-- The quoted prologue overwrites the loop registers from the launch grid,
regardless of the initial register contents. -/
private theorem prologue_registers (n rows cols rank : Nat) (pid : Fin (Whole.tiles rows cols))
    (s : RealState) (id : s.pids 0 = pid.val) (grid : s.numPids 0 = Whole.tiles rows cols) :
    ∃ t, prologue n rows cols rank s = some t ∧
      t.regs .nat [] "pid" = some (fun _ => pid.val) ∧
      t.regs .nat [] "total_tiles" = some (fun _ => Whole.tiles rows cols) ∧
      t.regs .nat [] "num_pid" = some (fun _ => Whole.tiles rows cols) := by
  have rowEq : rows + 256 - 1 = rows + 255 := by omega
  have colEq : cols + 64 - 1 = cols + 63 := by omega
  simp [prologue,statements,ringAt,run,step,FP.Structural.evalExpr,FP.Structural.evalOp,
    FP.Structural.numeric,grid_set,Whole.tiles,id,grid]
  funext u
  change (rows + 256 - 1) / 256 * ((cols + 64 - 1) / 64) = _
  rw [rowEq,colEq]

/-- The same prologue state fixes the two BF16 descriptor layouts and the
column tile count. It leaves every physical word in the input state intact. -/
private theorem prologue_layout (n rows cols rank : Nat) (s t : RealState)
    (pre : prologue n rows cols rank s = some t) :
    t.regs .nat [] "num_tiles_n" = some (fun _ => (cols + 63) / 64) ∧
    t.regs .blockPtr [256,64] "c_desc" =
      some (fun _ => ⟨"scatter",0,[rows * n,cols],[256,64],[cols,1],[0,0]⟩) ∧
    t.regs .blockPtr [256,64] "output_desc" =
      some (fun _ => ⟨"output",0,[rows,cols],[256,64],[cols,1],[0,0]⟩) ∧
    t.mem = s.mem := by
  simp [prologue,statements,ringAt,run,step,FP.Structural.evalExpr,
    FP.Structural.evalOp,FP.Structural.numeric,grid_set] at pre
  subst t
  simp
  funext u
  change (cols + 64 - 1) / 64 = (cols + 63) / 64
  omega

private theorem run_append (xs ys : List ComputeStmt) (s : RealState) :
    run model (xs ++ ys) s = (run model xs s).bind (fun t => run model ys t) := by
  induction xs generalizing s with
  | nil => simp [run]
  | cons x xs ih =>
    simp only [List.cons_append,run]
    cases step model x s <;> simp [ih]

/-- From a structural state with a valid default-grid PID,
the whole quoted K10 executes its seven prologue statements and then its
own tile body once. Both sides return the same failure or final state. -/
private theorem kernel_tile (n rows cols rank : Nat) (pid : Fin (Whole.tiles rows cols))
    (s : RealState) (id : s.pids 0 = pid.val) (grid : s.numPids 0 = Whole.tiles rows cols) :
    ∃ t, prologue n rows cols rank s = some t ∧
      exec model (ringAt "scatter" "output" rows cols rank n 256 64) s =
      run (model) (tileBody n rows cols rank) (t.setReg "tile_id" .nat [] (fun _ => pid.val)) := by
  obtain ⟨t, pre, hp, ht, hg⟩ := prologue_registers n rows cols rank pid s id grid
  refine ⟨t, pre, ?_⟩
  let body := tileBody n rows cols rank
  let loop := ComputeStmt.forRangeDyn "tile_id" (.ref .nat [] "pid")
    (.ref .nat [] "total_tiles") (.ref .nat [] "num_pid") body
  change run model (((statements n rows cols rank).take 7) ++ [loop]) s = _
  rw [run_append]
  change (prologue n rows cols rank s).bind _ = _
  rw [pre]
  simp only [Option.bind_some,run]
  change (step model loop t).bind some = _
  calc
    _ = step model loop t := by cases step model loop t <;> rfl
    _ = _ := step_loop rows cols pid body t hp ht hg

private abbrev SourceTile := TileIndex [256,64] → WithBot ℝ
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
    (a b : SourceTile) (ha : s.regs .bf16 [256,64] "accum" = some a)
    (hb : s.regs .bf16 [256,64] "data" = some b) :
    (sourceSenderBody n rows cols rank)[2]?.bind (fun st => step model st s) =
      some (s.setReg "accum" .bf16 [256,64] (fun i => plus (a i) (b i))) := by
  change step model (.assign .bf16 [256,64] "accum" (.alg
    (.add .bf16 (.consSame (.consSame .nil)) (.ref .bf16 [256,64] "accum")
          (.ref .bf16 [256,64] "data")))) s = _
  rw [step,FP.Structural.evalExpr,FP.Structural.evalOp,FP.Structural.evalOp,FP.Structural.evalOp,ha,hb]
  apply congrArg (fun v => some (s.setReg "accum" .bf16 [256,64] v))
  funext i
  change model.binary none .bf16 .add (a i) (b i) = plus (a i) (b i)
  rfl

private abbrev sh : TileShape := [256,64]
private def scaled (name : RegName) (stride : Nat) : Op .int [] :=
  .mul .int .nil (.castNatToInt (.ref .nat [] name)) (.constInt stride)
private def readPointer (rows : Nat) : Op .blockPtr sh :=
  .advanceBlockPtrDyn (.ref .blockPtr sh "c_desc")
    [.add .int .nil (scaled "tile_id_m" 256) (scaled "cur_rank" rows), scaled "tile_id_n" 64]
private def writePointer : Op .blockPtr sh :=
  .advanceBlockPtrDyn (.ref .blockPtr sh "output_desc") [scaled "tile_id_m" 256,scaled "tile_id_n" 64]

private def inputTile (n rows cols tr tc sender : Nat) : BlockPtr :=
  ⟨"scatter",0,[rows*n,cols],sh,[cols,1],[tr*256 + sender*rows,tc*64]⟩
private def outputTile (rows cols tr tc : Nat) : BlockPtr :=
  ⟨"output",0,[rows,cols],sh,[cols,1],[tr*256,tc*64]⟩

private def scalar (s : RealState) (name : RegName) (v : Nat) : Prop :=
  s.regs .nat [] name = some (fun _ => v)

private theorem readPointer_value (n rows cols tr tc sender : Nat) (s : RealState)
    (row : scalar s "tile_id_m" tr) (col : scalar s "tile_id_n" tc)
    (src : scalar s "cur_rank" sender)
    (desc : s.regs .blockPtr sh "c_desc" =
      some (fun _ => (⟨"scatter",0,[rows*n,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))) :
    FP.Structural.evalOp model none (readPointer rows) s = some (fun _ => inputTile n rows cols tr tc sender) := by
  unfold scalar at *
  have hr : (tr : Int)*256+(sender : Int)*rows = ((tr*256+sender*rows : Nat) : Int) := by norm_cast
  have hc : (tc : Int)*64 = ((tc*64 : Nat) : Int) := by norm_cast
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
  have hc : (tc : Int)*64 = ((tc*64 : Nat) : Int) := by norm_cast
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

private theorem same_reg (s : RealState) (name : RegName) (d sh) (v) :
    (s.setReg name d sh v).regs d sh name = some v := by
  exact State.setReg_same ..

private theorem other_reg (s : RealState) (n n' : RegName) (d d' sh sh') (v) (ne : n' ≠ n) :
    (s.setReg n d sh v).regs d' sh' n' = s.regs d' sh' n' := by
  exact State.setReg_ne_name _ _ _ _ _ _ _ _ ne

private def regNat (n : RegName) := Op.ref .nat [] n
/-- Scalar nonzero check emitted on both K10 launch paths. -/
def checkedDivisor (x : Op .nat []) : Op .nat [] :=
  .natRequire (.ne .nat .nil x (.constNat 0)) x
private def senderStmt (n rank : Nat) : ComputeStmt :=
  .assign .nat [] "cur_rank" (.alg (.mod .nat .nil
    (.add .nat .nil (.add .nat .nil (regNat "i") (.constNat rank)) (.constNat 1)) (checkedDivisor (.constNat n))))

private theorem sender_position (n rows cols rank k : Nat) (s : RealState) (nz : n ≠ 0) (idx : scalar s "i" k) :
    (sourceSenderBody n rows cols rank)[0]?.bind (fun st => step model st s) =
       some (s.setReg "cur_rank" .nat [] (fun _ => (k + rank + 1) % n)) := by
  change step model (senderStmt n rank) s = _
  unfold scalar at idx
  simp [senderStmt,checkedDivisor,regNat,step,FP.Structural.evalExpr,FP.Structural.evalOp,
    FP.Structural.numericEq,FP.Structural.bop,idx,nz]; rfl

private structure TileRegs (s : RealState) (n rows cols tr tc : Nat) : Prop where
  row : scalar s "tile_id_m" tr
  col : scalar s "tile_id_n" tc
  input : s.regs .blockPtr sh "c_desc" =
    some (fun _ => (⟨"scatter",0,[rows*n,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))
  output : s.regs .blockPtr sh "output_desc" =
    some (fun _ => (⟨"output",0,[rows,cols],sh,[cols,1],[0,0]⟩ : BlockPtr))

private theorem TileRegs.keep {s : RealState} {n rows cols tr tc : Nat} (ctl : TileRegs s n rows cols tr tc)
    (name : RegName) (d sh') (v) (noncontrol : name ∈ (["i","cur_rank","accum","data"] : List RegName)) :
    TileRegs (s.setReg name d sh' v) n rows cols tr tc := by
  simp only [List.mem_cons,List.not_mem_nil,or_false] at noncontrol
  obtain ⟨r,c,src,out⟩ := ctl
  rcases noncontrol with h|h|h|h <;> subst name
  all_goals constructor <;> first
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
the default 256×64 output descriptor and its two boundary checks. -/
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

open private active_address from bench.dist.tutorials.T05.Proofs.WordOutput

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

private theorem frame {ι : Type} (ls : List ι) (t : RealState)
    (active : ι → Bool) (addr : ι → Nat) (reg dest : RegionName) (offset : Nat)
    (v : ι → FP.Structural.Cell (WithBot ℝ))
    (outside : ∀ i, active i → (reg,addr i) ≠ (dest,offset)) :
    (ls.foldl (fun st i => if active i then st.write reg (addr i) (v i) else st) t).mem dest offset =
      t.mem dest offset := by
  induction ls generalizing t with
  | nil => rfl
  | cons i ls ih =>
    rw [List.foldl_cons,ih]
    split
    next h => simp [State.write]; intro eq; subst dest; exact fun e => False.elim (outside i h (Prod.ext rfl e.symm))
    next => rfl

private def tileCols (cols : Nat) := (cols+63)/64
private def tileRow (cols pid : Nat) := pid / tileCols cols
private def tileCol (cols pid : Nat) := pid % tileCols cols

private theorem tile_index_row (n rows cols rank pid : Nat) (s : RealState)
    (nz : tileCols cols ≠ 0) (tile : scalar s "tile_id" pid) (num : scalar s "num_tiles_n" (tileCols cols)) :
    (sourceTileBody n rows cols rank)[0]?.bind (fun st => step model st s) =
      some (s.setReg "tile_id_m" .nat [] (fun _ => tileRow cols pid)) := by
  change step model (.assign .nat [] "tile_id_m" (.alg (.floorDiv .nat .nil (regNat "tile_id") (checkedDivisor (regNat "num_tiles_n"))))) s = _
  unfold scalar at *
  simp [step,FP.Structural.evalExpr,FP.Structural.evalOp,regNat,checkedDivisor,
    FP.Structural.numericEq,FP.Structural.bop,tile,num,nz]; rfl

private theorem tile_index_col (n rows cols rank pid : Nat) (s : RealState)
    (nz : tileCols cols ≠ 0) (tile : scalar s "tile_id" pid) (num : scalar s "num_tiles_n" (tileCols cols)) :
    (sourceTileBody n rows cols rank)[1]?.bind (fun st => step model st s) =
      some (s.setReg "tile_id_n" .nat [] (fun _ => tileCol cols pid)) := by
  change step model (.assign .nat [] "tile_id_n" (.alg (.mod .nat .nil (regNat "tile_id") (checkedDivisor (regNat "num_tiles_n"))))) s = _
  unfold scalar at *
  simp [step,FP.Structural.evalExpr,FP.Structural.evalOp,regNat,checkedDivisor,
    FP.Structural.numericEq,FP.Structural.bop,tile,num,nz]; rfl

set_option maxHeartbeats 5000000 in
/-- A full source CTA writes its source-ordered real fold to every valid lane's
physical output word. The input is the initial scatter allocation. -/
private theorem source_kernel_output {n rows cols : Nat} (r : Fin n) (pid : Fin (Whole.tiles rows cols))
    (s : RealState) (id : s.pids 0 = pid.val) (grid : s.numPids 0 = Whole.tiles rows cols) :
    let tr := tileRow cols pid
    let tc := tileCol cols pid
    let seed := physicalSender s n rows cols tr tc r 0
    let result := sourceFold s n rows cols tr tc r 1 (n-1) seed
    ∃ f, exec model (ringAt "scatter" "output" rows cols r n 256 64) s = some f ∧
      (∀ i : TileIndex sh, (outputTile rows cols tr tc).inBounds (ix i) [0,1] →
       (f.mem "output" ((outputTile rows cols tr tc).address (ix i))).read .bf16 = result i) ∧
      ∀ region offset, (∀ i : TileIndex sh, (outputTile rows cols tr tc).inBounds (ix i) [0,1] →
        ((outputTile rows cols tr tc).region,(outputTile rows cols tr tc).address (ix i)) ≠ (region,offset)) →
        f.mem region offset = s.mem region offset := by
  obtain ⟨p,pre,kernel⟩ := kernel_tile n rows cols r pid s id grid
  obtain ⟨nc,input,output,mem⟩ := prologue_layout n rows cols r s p pre
  let tr := tileRow cols pid; let tc := tileCol cols pid
  let q := p.setReg "tile_id" .nat [] (fun _ => pid.val)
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
    · exact (other_reg m "tile_id_n" "tile_id_m" .nat .nat [] [] _ (by decide)).trans (same_reg ..)
    · exact same_reg ..
    · exact (recover "c_desc" _ _ (by decide)).trans input
    · exact (recover "output_desc" _ _ (by decide)).trans output
  have cc : TileRegs c n rows cols tr tc := cv.keep "cur_rank" _ _ _ (by decide)
  have ca : TileRegs a n rows cols tr tc := cc.keep "accum" _ _ _ (by decide)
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
    have hmem : a.mem = s.mem := mem
    have cMem : c.mem = s.mem := mem
    have sameIn := funext (same_senders hmem n rows cols tr tc r)
    have sameSeed := same_senders cMem n rows cols tr tc r 0
    have out : result = sourceFold s n rows cols tr tc r 1 (n-1) (physicalSender s n rows cols tr tc r 0) := by
      unfold result sourceFold seed; rw [sameIn,sameSeed]
    exact (congrArg (fun z => z.read .bf16) cell).trans (congrFun out i)

  · intro region offset outside
    have hold := frame (TileShape.allIndices sh) t (fun i => dst.inBounds (ix i) [0,1])
      (fun i => dst.address (ix i)) dst.region region offset (fun i => .mk .bf16 (result i)) outside
    have before : a.mem = s.mem := mem
    have addrEq := congrFun (congrFun fr region) offset
    have initialEq := congrFun (congrFun before region) offset
    exact Eq.trans hold (Eq.trans addrEq initialEq)

private def subtractAtAssignment : ComputeStmt → ComputeStmt
  | .assign d sh name (.alg (.add ty bc l r)) => .assign d sh name (.alg (.sub ty bc l r))
  | other => other

/-- Mutating just the addition of the actual quoted sender iteration changes
the accumulated real value, even when both inputs are finite and nonzero. -/
theorem quoted_addition_matters (base : RealState) :
    let a : SourceTile := fun _ => ((3 : ℝ) : WithBot ℝ)
    let b : SourceTile := fun _ => ((2 : ℝ) : WithBot ℝ)
    let s := (base.setReg "accum" .bf16 [256,64] a).setReg "data" .bf16 [256,64] b
    let operand := (sourceSenderBody 2 257 64 0)[2]?
    let read := fun st : RealState => do
      let v ← st.regs .bf16 [256,64] "accum"
      return v (0,0,PUnit.unit)
    (operand.bind (fun stmt => (step model stmt s).bind read)) = some ((5 : ℝ) : WithBot ℝ) ∧
    (operand.bind (fun stmt => (step model (subtractAtAssignment stmt) s).bind read)) =
      some ((1 : ℝ) : WithBot ℝ) := by
  dsimp only
  let a : SourceTile := fun _ => ((3 : ℝ) : WithBot ℝ)
  let b : SourceTile := fun _ => ((2 : ℝ) : WithBot ℝ)
  let s := (base.setReg "accum" .bf16 [256,64] a).setReg "data" .bf16 [256,64] b
  have ha : s.regs .bf16 [256,64] "accum" = some a := by simp [s]
  have hb : s.regs .bf16 [256,64] "data" = some b := by simp [s]
  let lane : TileIndex [256,64] := (0,0,PUnit.unit)
  constructor
  · change (do
      let f ← step model (.assign .bf16 [256,64] "accum" (.alg (.add .bf16 (.consSame (.consSame .nil))
        (.ref .bf16 [256,64] "accum") (.ref .bf16 [256,64] "data")))) s
      let v ← f.regs .bf16 [256,64] "accum"
      return v lane) = _
    simp [step,FP.Structural.evalExpr,FP.Structural.evalOp,ha,hb,FP.Structural.bop,numeric,model,VeriTile.Interp.realAlgebra,a,b]
    change some ((3 : ℝ) + 2) = some (5 : ℝ)
    norm_num
  · change (do
      let f ← step model (.assign .bf16 [256,64] "accum" (.alg (.sub .bf16 (.consSame (.consSame .nil))
        (.ref .bf16 [256,64] "accum") (.ref .bf16 [256,64] "data")))) s
      let v ← f.regs .bf16 [256,64] "accum"
      return v lane) = _
    simp [step,FP.Structural.evalExpr,FP.Structural.evalOp,ha,hb,FP.Structural.bop,numeric,model,VeriTile.Interp.realAlgebra,a,b]
    change some ((3 : ℝ) - 2) = some (1 : ℝ)
    norm_num

#axiomsClean quoted_addition_matters

open VeriTile.Dist VeriTile.Tests.E2ReadsFromDetermined
open private senderAt ranked_senders laneOf coordinate_lane from bench.dist.tutorials.T05.Proofs.WordOutput

/-- The segment reads the current global memory of its own PE. The signed
launch stores finite real cells; the quote sees those payloads as BF16-typed
cells in the real instruction algebra. The guard below rejects an invalid
logical source operand. Invalid discarded lanes use the view's zero default. -/
def memoryView (pe pid grid : Nat) (mem : DistState) : FP.Structural.State (WithBot ℝ) where
  mem region offset := .mk .bf16 ((cellValue mem ⟨.global pe,region,offset⟩).getD 0 : ℝ)
  regs := fun _ _ _ => none
  pids := fun _ => pid
  numPids := fun _ => grid
  undef := fun d _ _ => FP.Structural.defaultValue d

private theorem fold_lane (ls : List SourceTile) (a : SourceTile) (i : TileIndex sh) :
    (ls.foldl plusTile a) i = (ls.map (fun x => x i)).foldl plus (a i) := by
  induction ls generalizing a with
  | nil => rfl
  | cons x xs ih => exact ih (plusTile a x)

private theorem fold_cast {α : Type} (xs : List α) (value : α → ℝ) (a : ℝ) :
    xs.foldl (fun z i => plus z (value i : WithBot ℝ)) (a : WithBot ℝ) =
      ((xs.foldl (fun z i => z + value i) a : ℝ) : WithBot ℝ) := by
  induction xs generalizing a with
  | nil => rfl
  | cons x xs ih => simpa only [List.foldl_cons,plus,WithBot.realAdd_coe_coe] using ih (a + value x)

private theorem fold_value {n rows cols tr tc : Nat} (r : Fin n) (s : RealState)
    (i : TileIndex sh) (w : Fin n → ℝ)
    (placed : ∀ k, physicalSender s n rows cols tr tc r k i = (w (senderAt r k) : WithBot ℝ)) :
    sourceFold s n rows cols tr tc r 1 (n-1) (physicalSender s n rows cols tr tc r 0) i =
      ((foldValues w (senders r) : ℝ) : WithBot ℝ) := by
  rw [←ranked_senders r]
  unfold sourceFold
  rw [fold_lane, placed]
  simp only [List.map_map,Function.comp_def,placed,foldValues,List.foldl_map]
  exact fold_cast _ (fun k => w (senderAt r k)) _

/-- The return from the real upstream interpreter at a valid output is the
cyclic fold over the addresses it loaded in the current PE's scatter array. -/
private theorem live_output {n rows cols : Nat} (r : Fin n) (pid : Fin (tiles rows cols)) (mem : DistState) :
    let s := memoryView r pid (tiles rows cols) mem
    ∃ f, exec model (ringAt "scatter" "output" rows cols r n 256 64) s = some f ∧
      ∀ u : Coordinate rows cols, tileIndex u = pid →
        (f.mem "output" (u.1.val*cols+u.2.val)).read .bf16 =
          ((foldValues (fun q => (cellValue mem (scatterSlot r q u.1 u.2)).getD 0) (senders r) : ℝ) : WithBot ℝ) := by
  let s := memoryView r pid (tiles rows cols) mem
  obtain ⟨f,ran,out,_⟩ := source_kernel_output r pid s rfl rfl
  refine ⟨f, ran, ?_⟩
  intro u eqp
  let tr := tileRow cols pid
  let tc := tileCol cols pid
  let i := laneOf u
  obtain ⟨row,col⟩ := coordinate_lane u
  change tileRow cols (tileIndex u) * 256 + u.1.val%256 = u.1.val at row
  change tileCol cols (tileIndex u) * 64 + u.2.val%64 = u.2.val at col
  rw [eqp] at row col
  change tr*256+u.1.val%256=_ at row
  change tc*64+u.2.val%64=_ at col
  have active : (outputTile rows cols tr tc).inBounds (ix i) [0,1] := by
    simp [outputTile,i,laneOf,ix,TileShape.indexToList,row,col,u.1.isLt,u.2.isLt]
  have addr : (outputTile rows cols tr tc).address (ix i) = u.1.val*cols+u.2.val := by
    simp [outputTile,i,laneOf,ix,TileShape.indexToList,row,col]
  have a := out i active
  change (f.mem "output" ((outputTile rows cols tr tc).address (ix i))).read .bf16 = _ at a
  rw [addr] at a
  refine a.trans (fold_value r s i _ ?_)
  intro k
  let q := senderAt r k
  have reordered : tr*256+q.val*rows+u.1.val%256 = q.val*rows+u.1.val := by omega
  have valid : q.val*rows+u.1.val < rows*n := calc
    _ < (q.val+1)*rows := by rw [Nat.succ_mul]; exact Nat.add_lt_add_left u.1.isLt _
    _ ≤ n*rows := Nat.mul_le_mul_right rows q.isLt
    _ = rows*n := Nat.mul_comm _ _
  change loadValues s (inputTile n rows cols tr tc q) i =
    (((cellValue mem (scatterSlot r q u.1 u.2)).getD 0 : ℝ) : WithBot ℝ)
  simp [loadValues,inputTile,i,laneOf,TileShape.indexToList,valid,col,reordered,u.2.isLt,
    s,memoryView,scatterSlot]

private def gathered {n rows cols : Nat} (r : Fin n) (u : Coordinate rows cols) (m : DistState) :=
  (senders r).mapM (fun q => cellValue m (scatterSlot r q u.1 u.2))

private theorem gathered_eq {α : Type} (f : α → Option ℝ) (xs : List α) (ys : List ℝ)
    (got : xs.mapM f = some ys) : ys = xs.map (fun i => (f i).getD 0) := by
  induction xs generalizing ys with
  | nil => simpa using got.symm
  | cons i xs ih =>
    cases a : f i with
    | none => simp [List.mapM_cons,a] at got
    | some x =>
      cases b : xs.mapM f with
      | none => simp [List.mapM_cons,a,b] at got
      | some rest => simpa [List.mapM_cons,a,b,ih rest b] using got.symm

private theorem fold_values_map {α : Type} (f : α → ℝ) (l : List α) :
    foldValues id (l.map f) = foldValues f l := by
  cases l <;> simp [foldValues,List.foldl_map]

/-- Run the pinned structural CTA on live memory, then expose only its
masked output words to the scheduler. The guard checks the finite-real ABI
of logical inputs. It never evaluates a reduction to construct the output. -/
private def sourceValues {n rows cols : Nat} (r : Fin n) (pid : Fin (tiles rows cols)) (m : DistState) :
    Option (Addr → MemCell) := open Classical in
  if ∀ u : Coordinate rows cols, tileIndex u = pid → (gathered r u m).isSome then do
    let f ← FP.Structural.exec VeriTile.Interp.realAlgebra (ringAt "scatter" "output" rows cols r n 256 64)
      (memoryView r pid (tiles rows cols) m)
    return fun addr => if addr ∈ @writesOf n rows cols r pid then
      .of .real ((f.mem addr.region addr.offset).read .bf16) else finiteCell 0
  else none

private theorem sourceValues_eq {n rows cols : Nat} (r : Fin n) (pid : Fin (tiles rows cols)) (m : DistState) :
    sourceValues r pid m = @valuesOf n rows cols r pid m := by
  classical
  have abi (u : Coordinate rows cols) : (gathered r u m).isSome = (readSum m r u.1 u.2).isSome := by
    unfold gathered readSum
    cases (senders r).mapM (fun q => cellValue m (scatterSlot r q u.1 u.2)) <;> rfl
  obtain ⟨f,ran,outputs⟩ := live_output r pid m
  unfold sourceValues valuesOf
  simp only [abi]
  split
  next h =>
    rw [ran]
    apply congrArg some
    funext p
    by_cases hp : p ∈ @writesOf n rows cols r pid
    · let u : Coordinate rows cols := hp.choose
      obtain ⟨cell,paddr⟩ := hp.choose_spec
      have present := h u cell
      cases got : gathered r u m with
      | none => rw [←abi,got] at present; contradiction
      | some xs =>
        have sumEq : readSum m r u.1 u.2 = some (foldValues id xs) := by
          change (gathered r u m).bind _ = _
          rw [got]; rfl
        have vals := gathered_eq _ _ xs got
        have out := outputs u cell
        rw [←fold_values_map,←vals] at out
        simp only [hp,ite_true,dite_true]
        change MemCell.of .real ((f.mem p.region p.offset).read .bf16) = finiteCell ((readSum m r u.1 u.2).getD 0)
        rw [paddr,sumEq]
        exact congrArg (MemCell.of .real) out
    · simp [hp]
  next => rfl

/-- K10's S4 segment executes the quoted CTA against the current rank's memory. -/
def sourceTileSeg {n rows cols : Nat} (r : Fin n) (pid : Fin (tiles rows cols)) : Segment :=
  tileAction ⟨r,[pid.val+2]⟩ (Aligned.descriptorReads r rows cols pid) (@writesOf n rows cols r pid)
    (sourceValues r pid)

theorem sourceTileSeg_eq {n rows cols : Nat} (r : Fin n) (pid : Fin (tiles rows cols)) :
    sourceTileSeg r pid = Aligned.physicalTileSeg r rows cols pid := by
  have e : sourceValues r pid = @valuesOf n rows cols r pid := funext (sourceValues_eq r pid)
  unfold sourceTileSeg Aligned.physicalTileSeg encodedTileSeg tileAction
  rw [e]

def sourceLaunch (n lanes rows cols : Nat) (w : CellWrites) : Launch Nat :=
  let l := launch Bool.true n lanes rows cols w
  {l with program := fun a => {(l.program a) with segment := fun pc =>
    match (decode n lanes rows cols a), pc with
    | some (.tile r pid),1 => sourceTileSeg r pid
    | _,_ => (l.program a).segment pc}}

theorem sourceLaunch_eq (n lanes rows cols : Nat) (w : CellWrites) :
    sourceLaunch n lanes rows cols w = Aligned.physicalLaunch n lanes rows cols w := by
  let build (seg : Fin n → Fin (tiles rows cols) → Segment) : Launch Nat :=
    let l := launch Bool.true n lanes rows cols w
    {l with program := fun a => {(l.program a) with segment := fun pc =>
      match (decode n lanes rows cols a), pc with
      | some (.tile r pid),1 => seg r pid
      | _,_ => (l.program a).segment pc}}
  exact congrArg build (funext (fun r => funext (fun pid => sourceTileSeg_eq r pid)))


#axiomsClean sourceTileSeg_eq
#axiomsClean sourceLaunch_eq

end
end VeriTile.Bench.T05.SourceSegment
