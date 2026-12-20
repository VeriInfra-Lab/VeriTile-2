import bench.dist.tutorials.T05.Proofs.EdgeTile
import tests.lean.dist.Tutorial05Whole
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Per-tile physical K10 descriptor addresses for the default 256×64 source
launch. Row alignment rules out loads from a neighbouring sender's shard.
Both descriptor axes are checked, including a partially filled last column
tile. This covers the default launch at T05:136–150. The capped launch at
T05:152–165 uses 128-column blocks. The footprint theorem replays the
payload-independent control statements. Full BF16 scheduler refinement
and ordering of extras on partial row tiles remain open. -/
namespace VeriTile.Bench.T05.Aligned
open VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot
set_option maxRecDepth 16000
set_option maxHeartbeats 1200000

private abbrev columns (cols : Nat) := (cols + 63) / 64
private abbrev rowStart (cols pid : Nat) := pid / columns cols * 256
private abbrev colStart (cols pid : Nat) := pid % columns cols * 64

private def descriptor (region : RegionName) (parentRows cols row col : Nat) : BlockPtr :=
  ⟨region,0,[parentRows,cols],[256,64],[cols,1],[row,col]⟩
private def inputDesc (n rows cols src pid : Nat) :=
  descriptor "scatter" (rows*n) cols (rowStart cols pid + src*rows) (colStart cols pid)
private def outputDesc (rows cols pid : Nat) :=
  descriptor "output" rows cols (rowStart cols pid) (colStart cols pid)

private def word (r : Nat) (d : BlockPtr) (i : Fin 256) (j : Fin 64) : Addr :=
  ⟨.global r,d.region,d.address [i.val,j.val]⟩
private def enabled (d : BlockPtr) (i : Fin 256) (j : Fin 64) : Prop :=
  d.inBounds [i.val,j.val] [0,1] = Bool.true

/-- Cells visited by source descriptor loads in the rank-rotated sender order. -/
def descriptorReads {n : Nat} (r : Fin n) (rows cols pid : Nat) : Set Addr :=
  {p | ∃ (src : Fin n), src ∈ senders r ∧ ∃ (i : Fin 256) (j : Fin 64),
    enabled (inputDesc n rows cols src pid) i j ∧ p = word r (inputDesc n rows cols src pid) i j}

/-- Cells visited by the boundary-checked output descriptor of the tile. -/
def descriptorWrites {n : Nat} (r : Fin n) (rows cols pid : Nat) : Set Addr :=
  {p | ∃ (i : Fin 256) (j : Fin 64), enabled (outputDesc rows cols pid) i j ∧
    p = word r (outputDesc rows cols pid) i j}

private theorem grid_pos {rows cols pid : Nat} (hp : pid < Whole.tiles rows cols) :
    0 < columns cols := by
  by_contra! h
  have z : columns cols = 0 := by omega
  change pid < (rows+255)/256 * columns cols at hp
  rw [z,Nat.mul_zero] at hp
  omega

private theorem row_start_lt {rows cols pid : Nat} (hp : pid < Whole.tiles rows cols) :
    rowStart cols pid < rows := by
  have h := (Nat.div_lt_iff_lt_mul (grid_pos hp)).2 hp
  change pid / columns cols < (rows+255) / 256 at h
  change pid / columns cols * 256 < rows
  omega

private theorem owns_lane {rows cols pid : Nat}
    (i : Fin 256) (j : Fin 64) (hi : rowStart cols pid + i.val < rows)
    (hj : colStart cols pid + j.val < cols) :
    tileIndex ((⟨_,hi⟩ : Fin rows),(⟨_,hj⟩ : Fin cols)) = pid := by
  change (pid / columns cols * 256 + i.val) / 256 * columns cols +
    (pid % columns cols * 64 + j.val) / 64 = pid
  have a : (pid / columns cols * 256 + i.val) / 256 = pid / columns cols := by omega
  have b : (pid % columns cols * 64 + j.val) / 64 = pid % columns cols := by omega
  rw [a,b,Nat.mul_comm]
  exact Nat.div_add_mod _ _

private theorem tile_coords {rows cols : Nat} (u : Coordinate rows cols) :
    rowStart cols (tileIndex u) + u.1.val % 256 = u.1.val ∧
    colStart cols (tileIndex u) + u.2.val % 64 = u.2.val := by
  have j := u.2.isLt
  have rem : u.2.val / 64 < columns cols := by dsimp [columns]; omega
  have pos : 0 < columns cols := by omega
  have eqn : tileIndex u = columns cols * (u.1.val/256) + u.2.val/64 := by
    simp [tileIndex,Nat.mul_comm]
  simp only [rowStart,colStart,eqn,Nat.mul_add_div pos,Nat.div_eq_of_lt rem,Nat.add_zero,
    Nat.mul_add_mod,Nat.mod_eq_of_lt rem]
  omega

private theorem read_mask {n rows cols : Nat} (src : Fin n) (pid : Nat) (i : Fin 256) (j : Fin 64) :
    enabled (inputDesc n rows cols src pid) i j ↔
      rowStart cols pid + src.val*rows + i.val < rows*n ∧ colStart cols pid + j.val < cols := by
  simp [enabled,inputDesc,descriptor]
private theorem write_mask (rows cols pid : Nat) (i : Fin 256) (j : Fin 64) :
    enabled (outputDesc rows cols pid) i j ↔
      rowStart cols pid + i.val < rows ∧ colStart cols pid + j.val < cols := by
  simp [enabled,outputDesc,descriptor]
private theorem input_address {n rows cols : Nat} (r src : Fin n) (pid : Nat) (i : Fin 256) (j : Fin 64)
    (hi : rowStart cols pid + i.val < rows) (hj : colStart cols pid + j.val < cols) :
    word r (inputDesc n rows cols src pid) i j = scatterSlot r src ⟨_,hi⟩ ⟨_,hj⟩ := by
  simp [word,inputDesc,descriptor,scatterSlot,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]
private theorem output_address {n rows cols : Nat} (r : Fin n) (pid : Nat) (i : Fin 256) (j : Fin 64)
    (hi : rowStart cols pid + i.val < rows) (hj : colStart cols pid + j.val < cols) :
    word r (outputDesc rows cols pid) i j = outputSlot r ⟨_,hi⟩ ⟨_,hj⟩ := by
  simp [word,outputDesc,descriptor,outputSlot]

/-- Every logical input to a stored output is among the physical descriptor reads,
including when a partial last tile reads across a shard boundary. -/
theorem logical_reads_subset {n rows cols pid : Nat} (r : Fin n) :
    @readsOf n rows cols r pid ⊆ descriptorReads r rows cols pid := by
  rintro p ⟨u,src,owns,rfl⟩
  subst pid
  let i : Fin 256 := ⟨u.1.val % 256,Nat.mod_lt _ (by decide)⟩
  let j : Fin 64 := ⟨u.2.val % 64,Nat.mod_lt _ (by decide)⟩
  have ⟨hi,hj⟩ := tile_coords u
  have a : rowStart cols (tileIndex u) + i.val = u.1.val := hi
  have b : colStart cols (tileIndex u) + j.val = u.2.val := hj
  refine ⟨src,by simp [senders],i,j,(read_mask src _ i j).2 ⟨?_,by simpa only [b] using u.2.isLt⟩,?_⟩
  · have lim := Nat.mul_le_mul_right rows src.isLt
    rw [Nat.succ_mul, Nat.mul_comm n rows] at lim
    have q := u.1.isLt
    omega
  · symm
    simpa only [a,b] using input_address (rows := rows) (cols := cols) r src (tileIndex u) i j (by simpa only [a] using u.1.isLt)
      (by simpa only [b] using u.2.isLt)

/-- Each checked source load corresponds to a pilot scatter word and every
pilot word is loaded by a valid lane, including a short last column tile. -/
theorem reads_eq {n rows cols pid : Nat} (r : Fin n) (aligned : 256 ∣ rows)
    (hp : pid < Whole.tiles rows cols) :
    descriptorReads r rows cols pid = @readsOf n rows cols r pid := by
  ext p
  constructor
  · rintro ⟨src,_,i,j,mask,rfl⟩
    have inside := BF16.alignedRowsStayInShard rows 256 0 (pid / columns cols) i aligned (row_start_lt hp) i.isLt
    have hi : rowStart cols pid + i.val < rows := by simpa using inside
    have hj := (read_mask src pid i j).mp mask |>.2
    exact ⟨(⟨_,hi⟩,⟨_,hj⟩),src,owns_lane i j hi hj,input_address r src pid i j hi hj⟩
  · exact fun h => logical_reads_subset r h

/-- The output descriptor checks its own shard; this equality does not need
row alignment. Both inclusions use the real two-axis block-pointer mask. -/
theorem writes_eq {n rows cols pid : Nat} (r : Fin n) (hp : pid < Whole.tiles rows cols) :
    descriptorWrites r rows cols pid = @writesOf n rows cols r pid := by
  ext p
  constructor
  · rintro ⟨i,j,mask,rfl⟩
    have ⟨hi,hj⟩ := (write_mask rows cols pid i j).mp mask
    exact ⟨(⟨_,hi⟩,⟨_,hj⟩),owns_lane i j hi hj,output_address r pid i j hi hj⟩
  · rintro ⟨u,owns,rfl⟩
    subst pid
    let i : Fin 256 := ⟨u.1.val % 256,Nat.mod_lt _ (by decide)⟩
    let j : Fin 64 := ⟨u.2.val % 64,Nat.mod_lt _ (by decide)⟩
    have ⟨hi,hj⟩ := tile_coords u
    have a : rowStart cols (tileIndex u) + i.val = u.1.val := hi
    have b : colStart cols (tileIndex u) + j.val = u.2.val := hj
    refine ⟨i,j,(write_mask _ _ _ i j).2 ⟨by simpa only [a] using u.1.isLt,by simpa only [b] using u.2.isLt⟩,?_⟩
    symm
    simpa only [a,b] using output_address (rows := rows) (cols := cols) r (tileIndex u) i j (by simpa only [a] using u.1.isLt)
      (by simpa only [b] using u.2.isLt)

private abbrev sh : TileShape := [256,64]
private def scaled (name : RegName) (amount : Nat) : Op .int [] :=
  .mul .int .nil (.castNatToInt (.ref .nat [] name)) (.constInt amount)
private def readPtr (rows : Nat) : Op .blockPtr sh :=
  .advanceBlockPtrDyn (.ref .blockPtr sh "c_desc")
    [.add .int .nil (scaled "tile_id_m" 256) (scaled "cur_rank" rows),scaled "tile_id_n" 64]
private def writePtr : Op .blockPtr sh :=
  .advanceBlockPtrDyn (.ref .blockPtr sh "output_desc") [scaled "tile_id_m" 256,scaled "tile_id_n" 64]
private def load (rows : Nat) : Op .bf16 sh := .load .bf16 (.blockPtr (readPtr rows) [0,1]) .none
private def inner (st : ComputeStmt) := match st with
  | .forRangeDyn _ _ _ _ b => b | .forRange _ _ _ _ b => b | _ => []
private def outerCode (n rows cols rank : Nat) :=
  (((ringAt "scatter" "output" rows cols rank n 256 64).surfaceBody)[7]?).toList.flatMap inner
private def innerCode (n rows cols rank : Nat) := ((outerCode n rows cols rank)[4]?).toList.flatMap inner
private def natReg (name : RegName) : Op .nat [] := .ref .nat [] name
private def checkedDivisor (x : Op .nat []) : Op .nat [] :=
  .natRequire (.ne .nat .nil x (.constNat 0)) x
private def bound (name : RegName) (x : Op .nat []) : ComputeStmt := .assign .nat [] name (.alg x)
private def cdiv (x base : Nat) : Op .nat [] :=
  .div .nat .nil (.sub .nat .nil (.add .nat .nil (.constNat x) (.constNat base)) (.constNat 1)) (.constNat base)
private def descReg (name : RegName) (region : RegionName) (m n : Nat) : ComputeStmt :=
  .assign .blockPtr sh name (.alg (.makeBlockPtrDyn region (.constNat 0) [m,n] sh [n,1] [0,0]))

/-- Extract the actual descriptor construction, grid-stride loop, rank recurrence,
loads and store from the generic quoted body. Both memory operations check both axes. -/
theorem source_sites (n rows cols rank : Nat) :
    let body := (ringAt "scatter" "output" rows cols rank n 256 64).surfaceBody
    let tile := outerCode n rows cols rank
    let fold := innerCode n rows cols rank
    body = [descReg "c_desc" "scatter" (rows*n) cols,descReg "output_desc" "output" rows cols,
      bound "pid" (.programId 0),bound "num_pid" (.numPrograms 0),
      bound "num_tiles_m" (cdiv rows 256),bound "num_tiles_n" (cdiv cols 64),
      bound "total_tiles" (.mul .nat .nil (natReg "num_tiles_m") (natReg "num_tiles_n")),
      .forRangeDyn "tile_id" (natReg "pid") (natReg "total_tiles") (natReg "num_pid") tile] ∧
    tile = [bound "tile_id_m" (.tritonDiv .nat .nil (natReg "tile_id") (checkedDivisor (natReg "num_tiles_n"))),
      bound "tile_id_n" (.tritonMod .nat .nil (natReg "tile_id") (checkedDivisor (natReg "num_tiles_n"))),
      bound "cur_rank" (.constNat ((rank+1)%n)),.assign .bf16 sh "accum" (.alg (load rows)),
      .forRange "i" 1 n 1 fold,.store .bf16 sh (.blockPtr writePtr [0,1]) (.alg (.ref .bf16 sh "accum")) .none] ∧
    fold = [bound "cur_rank" (.tritonMod .nat .nil
      (.add .nat .nil (.add .nat .nil (natReg "i") (.constNat rank)) (.constNat 1)) (checkedDivisor (.constNat n))),
      .assign .bf16 sh "data" (.alg (load rows)),
      .assign .bf16 sh "accum" (.alg (.add .bf16 (.consSame (.consSame .nil)) (.ref .bf16 sh "accum") (.ref .bf16 sh "data")))] := by
  exact ⟨rfl,rfl,rfl⟩

private def algLoop : Stmt → List Stmt
  | .forRangeDyn _ _ _ _ b | .forRange _ _ _ _ b => b
  | _ => []
private def code (n rows cols rank : Nat) := (ringAt "scatter" "output" rows cols rank n 256 64).body
private def tileCode (n rows cols rank : Nat) := ((code n rows cols rank)[7]?).toList.flatMap algLoop
private def senderCode (n rows cols rank : Nat) := ((tileCode n rows cols rank)[4]?).toList.flatMap algLoop
private def prelude (n rows cols rank : Nat) := (code n rows cols rank).take 7
/-- Execute the seven real prologue statements, the loop tile-index bindings,
and the seed or later sender assignment. The two index register writes model
the enclosing range entry at the indicated tile and inner iteration. BF16
loads, accumulation and the final store are outside this control replay. -/
noncomputable def runControls (n rows cols rank k pid : Nat) (s : BlockState) : Option BlockState := do
  let top ← stepStmts (prelude n rows cols rank) s
  let index := top.setReg "tile_id" .nat [] (Tile.scalar pid)
  let tile ← stepStmts ((tileCode n rows cols rank).take 3) index
  if k = 0 then return tile else
    let next := tile.setReg "i" .nat [] (Tile.scalar k)
    stepStmts ((senderCode n rows cols rank).take 1) next
private def registers (s : BlockState) (n rows cols pid rank k : Nat) : Prop :=
    s.regs .nat [] "pid" = some (Tile.scalar pid) ∧
    s.regs .nat [] "num_pid" = some (Tile.scalar (Whole.tiles rows cols)) ∧
    s.regs .nat [] "total_tiles" = some (Tile.scalar (Whole.tiles rows cols)) ∧
    s.regs .nat [] "tile_id_m" = some (Tile.scalar (pid/columns cols)) ∧
    s.regs .nat [] "tile_id_n" = some (Tile.scalar (pid%columns cols)) ∧
    s.regs .nat [] "cur_rank" = some (Tile.scalar ((k+rank+1)%n)) ∧
    s.regs .blockPtr [256,64] "c_desc" = some ⟨fun _ => ⟨"scatter",0,[rows*n,cols],[256,64],[cols,1],[0,0]⟩⟩ ∧
    s.regs .blockPtr [256,64] "output_desc" = some ⟨fun _ => ⟨"output",0,[rows,cols],[256,64],[cols,1],[0,0]⟩⟩
private theorem run_controls {n rows cols : Nat} (rank : Fin n) (pid : Fin (Whole.tiles rows cols))
    (k : Fin n) (s : BlockState) (id : s.pids 0 = pid.val) (grid : s.numPids 0 = Whole.tiles rows cols) :
    ∃ t, runControls n rows cols rank k pid s = some t ∧ registers t n rows cols pid rank k := by
  have rowEq : rows+256-1 = rows+255 := by omega
  have colEq : cols+64-1 = cols+63 := by omega
  have colsPos : 1 ≤ cols := by
    have := grid_pos pid.isLt
    unfold columns at this
    omega
  have ranksPos : n ≠ 0 := Nat.ne_of_gt (Nat.zero_lt_of_lt rank.isLt)
  unfold runControls
  -- The extracted prefixes here contain only assignments.
  by_cases first : k.val = 0
  all_goals
    simp [-Tile.scalar_eta,prelude,tileCode,senderCode,code,ringAt,algLoop,stepStmts,stepStmt,evalOp,first,
      BlockState.setReg,Tile.scalar,Tile.bop,NumericDType.mul,NumericDType.add,NumericDType.div,NumericDType.sub,
      id,grid,registers,Whole.tiles,columns,rowEq,colEq,colsPos,ranksPos]

private theorem read_ptr {n rows cols rank pid k : Nat} {s : BlockState}
    (h : registers s n rows cols pid rank k) :
    evalOp (readPtr rows) s = some ⟨fun _ => inputDesc n rows cols ((k+rank+1)%n) pid⟩ := by
  rcases h with ⟨_,_,_,row,col,sender,src,_⟩
  simp [-Tile.scalar_eta,readPtr,scaled,evalOp,src,sender,row,col,Tile.scalar,Tile.bop,
    NumericDType.add,NumericDType.mul,inputDesc,descriptor,rowStart,colStart]
  rfl
private theorem write_ptr {n rows cols rank pid k : Nat} {s : BlockState}
    (h : registers s n rows cols pid rank k) :
    evalOp writePtr s = some ⟨fun _ => outputDesc rows cols pid⟩ := by
  rcases h with ⟨_,_,_,row,col,_,_,out⟩
  simp [-Tile.scalar_eta,writePtr,scaled,evalOp,out,row,col,Tile.scalar,Tile.bop,NumericDType.mul,
    outputDesc,descriptor,rowStart,colStart]
  rfl

private theorem ptr_cells (ptr : Op .blockPtr sh) (s : BlockState) (d : BlockPtr)
    (evaluated : evalOp ptr s = some ⟨fun _ => d⟩) (c : BlockCell) :
    c ∈ accessCells (.blockPtr (d := .bf16) ptr [0,1]) s (fun _ => True) ↔
      ∃ (i : Fin 256) (j : Fin 64), enabled d i j ∧ c = (d.region,d.address [i.val,j.val]) := by
  change (∃ t, evalOp ptr s = some t ∧ ∃ k, True ∧
    (t.data k).inBounds (TileShape.indexToList sh k) [0,1] = Bool.true ∧
      c = ((t.data k).region,(t.data k).address (TileShape.indexToList sh k))) ↔ _
  rw [evaluated]
  constructor
  · rintro ⟨t,h,k,_,mask,addr⟩
    cases Option.some.inj h
    rcases k with ⟨i,j,_⟩
    exact ⟨i,j,mask,addr⟩
  · rintro ⟨i,j,mask,addr⟩
    exact ⟨_,rfl,⟨i,j,PUnit.unit⟩,trivial,mask,addr⟩


/-- Use the memory operand and mask at each actual quoted load or store
site. An absent or differently shaped statement contributes no cells. -/
private def readAt (st : Option ComputeStmt) (s : BlockState) : Set BlockCell :=
  match st with
  | some (.assign _ _ _ (.alg (.load _ mem mask _))) => accessCells mem s (mask.Active s)
  | _ => ∅

private def writeAt (st : Option ComputeStmt) (s : BlockState) : Set BlockCell :=
  match st with
  | some (.store _ _ mem _ mask) => accessCells mem s (mask.Active s)
  | _ => ∅

private def sourceReadAt (n rows cols rank k : Nat) (s : BlockState) :=
  readAt (if k = 0 then (outerCode n rows cols rank)[3]? else (innerCode n rows cols rank)[1]?) s

private theorem read_at (n rows cols rank k : Nat) (s : BlockState) :
    sourceReadAt n rows cols rank k s = accessCells (.blockPtr (d := .bf16) (readPtr rows) [0,1]) s (fun _ => True) := by
  by_cases h : k = 0 <;> simp only [sourceReadAt,h,↓reduceIte] <;> rfl

private theorem write_at (n rows cols rank : Nat) (s : BlockState) :
    writeAt ((outerCode n rows cols rank)[5]?) s = accessCells (.blockPtr (d := .bf16) writePtr [0,1]) s (fun _ => True) := rfl

/-- Physical words obtained by replaying the actual source control at each
sender, then asking the kernel footprint evaluator for its actual load cells. -/
def sourceReads {n : Nat} (r : Fin n) (rows cols pid : Nat) (s : BlockState) : Set Addr :=
  {p | ∃ (k : Fin n) (t : BlockState) (c : BlockCell),
    runControls n rows cols r k pid s = some t ∧
    c ∈ sourceReadAt n rows cols r k t ∧
    p = ⟨.global r,c.1,c.2⟩}

/-- The final source store after the last sender uses the shard-sized descriptor. -/
def sourceWrites {n : Nat} (r : Fin n) (rows cols pid : Nat) (s : BlockState) : Set Addr :=
  {p | ∃ (t : BlockState) (c : BlockCell), runControls n rows cols r (n-1) pid s = some t ∧
    c ∈ writeAt ((outerCode n rows cols r)[5]?) t ∧ p = ⟨.global r,c.1,c.2⟩}

private theorem sender_at {n : Nat} (r k : Fin n) :
    ∃ src ∈ senders r, (src : Fin n).val = (k.val+r.val+1)%n := by
  have len : k.val < (senders r).length := by simpa only [senders,List.length_rotate,List.length_finRange] using k.isLt
  exact ⟨(senders r)[k.val],List.getElem_mem len,source_index r _ len⟩
private theorem iteration_of_sender {n : Nat} (r src : Fin n) (h : src ∈ senders r) :
    ∃ k : Fin n, (k.val+r.val+1)%n = src.val := by
  obtain ⟨k,lt,eqn⟩ := List.getElem_of_mem h
  exact ⟨⟨k,by simpa [senders] using lt⟩,(source_index r _ lt).symm.trans (congrArg Fin.val eqn)⟩

private theorem source_reads_descriptor {n rows cols : Nat} (r : Fin n)
    (pid : Fin (Whole.tiles rows cols)) (s : BlockState) (id : s.pids 0 = pid.val)
    (grid : s.numPids 0 = Whole.tiles rows cols) :
    sourceReads r rows cols pid s = descriptorReads r rows cols pid := by
  ext p
  simp only [sourceReads,Set.mem_setOf_eq,read_at]
  constructor
  · rintro ⟨k,t,c,run,cell,rfl⟩
    obtain ⟨t',ran,regs⟩ := run_controls r pid k s id grid
    rw [run] at ran; cases ran
    obtain ⟨src,sender,atSrc⟩ := sender_at r k
    have ptr := read_ptr regs
    rw [←atSrc] at ptr
    obtain ⟨i,j,mask,rfl⟩ := (ptr_cells _ _ _ ptr c).mp cell
    exact ⟨src,sender,i,j,mask,rfl⟩
  · rintro ⟨src,sender,i,j,mask,rfl⟩
    obtain ⟨k,atSrc⟩ := iteration_of_sender r src sender
    obtain ⟨t,run,regs⟩ := run_controls r pid k s id grid
    have ptr := read_ptr regs
    rw [atSrc] at ptr
    exact ⟨k,t,_,run,(ptr_cells _ _ _ ptr _).mpr ⟨i,j,mask,rfl⟩,rfl⟩

/-- On the default launch and whole shard row tiles, the union of the
source sender iterations' physical read cells equals the pilot read set
in both directions. No assumption on the initial register contents is needed. -/
theorem source_reads_exact {n rows cols : Nat} (r : Fin n) (aligned : 256 ∣ rows)
    (pid : Fin (Whole.tiles rows cols)) (s : BlockState) (id : s.pids 0 = pid.val)
    (grid : s.numPids 0 = Whole.tiles rows cols) :
    sourceReads r rows cols pid s = @readsOf n rows cols r pid := by
  exact (source_reads_descriptor r pid s id grid).trans (reads_eq r aligned pid.isLt)

/-- With the actual launch PID and grid size, physical writes equal the pilot
footprint even when either descriptor dimension ends in a partial tile. -/
theorem source_writes_exact {n rows cols : Nat} (r : Fin n) (pid : Fin (Whole.tiles rows cols))
    (s : BlockState) (id : s.pids 0 = pid.val) (grid : s.numPids 0 = Whole.tiles rows cols) :
    sourceWrites r rows cols pid s = @writesOf n rows cols r pid := by
  rw [←writes_eq r pid.isLt]
  let last : Fin n := ⟨n-1,by have := r.isLt; omega⟩
  obtain ⟨t,run,regs⟩ := run_controls r pid last s id grid
  ext p
  simp only [sourceWrites,Set.mem_setOf_eq,write_at]
  constructor
  · rintro ⟨t',c,ran,cell,rfl⟩
    rw [run] at ran; cases ran
    obtain ⟨i,j,mask,rfl⟩ := (ptr_cells _ _ _ (write_ptr regs) c).mp cell
    exact ⟨i,j,mask,rfl⟩
  · rintro ⟨i,j,mask,rfl⟩
    exact ⟨t,_,run,(ptr_cells _ _ _ (write_ptr regs) _).mpr ⟨i,j,mask,rfl⟩,rfl⟩
/-- Removing the row-alignment condition is false for the physical footprint
of this same source. CTA 1 at 257 rows reads the next shard’s first word
in sender-zero lane (1,0), which the pilot excludes. -/
theorem partial_rows_extra (s : BlockState) (id : s.pids 0 = 1) (grid : s.numPids 0 = 2) :
    BF16.edgeWord ∈ sourceReads (0 : Fin 2) 257 64 1 s ∧
      BF16.edgeWord ∉ @readsOf 2 257 64 (0 : Fin 2) 1 := by
  let pid : Fin (Whole.tiles 257 64) := ⟨1,by decide⟩
  change BF16.edgeWord ∈ sourceReads (0 : Fin 2) 257 64 pid s ∧ _
  rw [source_reads_descriptor _ pid s id grid]
  refine ⟨⟨(0 : Fin 2),by simp [senders],(1 : Fin 256),(0 : Fin 64),?_,?_⟩, BF16.outsidePilotReads⟩
  · apply (read_mask (0 : Fin 2) 1 (1 : Fin 256) (0 : Fin 64)).mpr
    decide
  · simp [BF16.edgeWord,word,inputDesc,descriptor,rowStart,colStart,columns,pid]

/-- With one CTA per default tile the first loop index is the CTA's own
identifier. The next index is already outside the tile grid; a capped
128-column variant has a different host launch. -/
theorem grid_stride (rows cols pid : Nat) (hp : pid < Whole.tiles rows cols) :
    ∀ k, pid + k * Whole.tiles rows cols < Whole.tiles rows cols ↔ k = 0 := by
  intro k
  cases k with
  | zero => simpa using hp
  | succ k => simp [Nat.succ_mul]; omega

/-- The executable word interpreter's grid-stride loop runs precisely one
tile body for each default-grid PID, including any failure of that body. -/
theorem default_word_loop (rows cols : Nat) (pid : Fin (Whole.tiles rows cols))
    (body : List VeriTile.Interp.QStmt) (s : VeriTile.Interp.State (Option BF16.Word)) :
    VeriTile.Interp.range (VeriTile.Interp.FPValue.partialAlgebra .bf16) "tile_id" pid
      (Whole.tiles rows cols) (Whole.tiles rows cols) body s =
    VeriTile.Interp.run (VeriTile.Interp.FPValue.partialAlgebra .bf16) body
      (s.setReg "tile_id" .nat [] (fun _ => pid.val)) := by
  have pos : Whole.tiles rows cols ≠ 0 := by have := pid.isLt; omega
  have last : ¬ (pid.val + Whole.tiles rows cols < Whole.tiles rows cols) := by omega
  rw [VeriTile.Interp.range]
  simp only [if_neg pos,if_pos pid.isLt]
  cases actual : VeriTile.Interp.run (VeriTile.Interp.FPValue.partialAlgebra .bf16) body
    (s.setReg "tile_id" .nat [] (fun _ => pid.val)) with
  | none => rfl
  | some t =>
    change VeriTile.Interp.range _ _ (pid.val + Whole.tiles rows cols) _ _ _ t = some t
    rw [VeriTile.Interp.range]
    simp [pos,last]

private def reflectedRange (n rows cols rank : Nat) : Option VeriTile.Interp.QStmt :=
  let .mk _ _ body := ringAt.mirror "scatter" "output" rows cols rank n 256 64
  body[7]?

/-- Extract the actual default K10 range and run its reflected tile body once
on the CTA's own PID. The branch preserves failure of that body. -/
theorem quoted_word_loop (n rows cols rank : Nat) (pid : Fin (Whole.tiles rows cols))
    (s : VeriTile.Interp.State (Option BF16.Word)) :
    ∃ body : List VeriTile.Interp.QStmt,
      reflectedRange n rows cols rank = some (.forRangeDyn "tile_id" (.ref .nat [] "pid")
        (.ref .nat [] "total_tiles") (.ref .nat [] "num_pid") body) ∧
      VeriTile.Interp.range (VeriTile.Interp.FPValue.partialAlgebra .bf16) "tile_id" pid
        (Whole.tiles rows cols) (Whole.tiles rows cols) body s =
      VeriTile.Interp.run (VeriTile.Interp.FPValue.partialAlgebra .bf16) body
        (s.setReg "tile_id" .nat [] (fun _ => pid.val)) :=
  ⟨_, rfl, default_word_loop rows cols pid _ s⟩

#axiomsClean quoted_word_loop
#print_trust_assumptions source_reads_exact
#print_trust_assumptions source_writes_exact
#axiomsClean partial_rows_extra
#axiomsClean default_word_loop
#axiomsClean source_sites
#axiomsClean source_reads_exact
#axiomsClean source_writes_exact
#axiomsClean grid_stride
end VeriTile.Bench.T05.Aligned
