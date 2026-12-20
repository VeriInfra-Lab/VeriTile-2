import VeriTile.Triton.Semantics.Integer
import bench.dist.tutorials.T07.K17
import VeriTile.Dist.SegmentBridge
import VeriTile.Triton.KernelLemmas.Matmul
import VeriTile.Triton.KernelLemmas.OffsetInjective
import VeriTile.Triton.Semantics.BlockPtrEval
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.T07.GemmSegment
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

/-- The sequential suffix of a repaired consumer K iteration, after its optional waits. -/
def iteration (body : Body) : List Stmt :=
  match body.nodes[1]? with
  | some (Node.loop _ _ inner) => match inner[2]? with
    | some (Node.code statements) => statements
    | _ => []
  | _ => []

def contractOp (bm bn bk : Nat) : Op .real [bm,bn] :=
  .dotAcc .fp16 .fp16 .real (batch := []) (M := bm) (K := bk) (N := bn)
    (.ref .fp16 [bm,bk] "a")
    (.remap [bk,bn] (fun i => (i.2.1, i.1, PUnit.unit)) (.ref .fp16 [bn,bk] "b"))
    (.ref .real [bm,bn] "accumulator")

def contractStmt (bm bn bk : Nat) : Stmt :=
  .assign .real [bm,bn] "accumulator" (contractOp bm bn bk)

theorem source_contract (a b c ready comm : RegionName)
    (m n k rank world bm bn bk group sms value localSize : Nat) (fits : sms < 2^31) :
    (iteration (repairedConsumer a b c ready comm m n k rank world bm bn bk group sms value localSize fits))[3]? =
      some (contractStmt bm bn bk) := by rfl

private noncomputable def accumulated {bm bn bk}
    (x : Tile .fp16 [bm,bk]) (y : Tile .fp16 [bn,bk]) (acc : Tile .real [bm,bn]) : Tile .real [bm,bn] :=
  ⟨fun ix => WithBot.realAdd
    ((Tile.dot [] (M := bm) (K := bk) (N := bn)
      ⟨fun i => x.data i⟩ ⟨fun i => y.data (i.2.1, i.1, PUnit.unit)⟩).data ix) (acc.data ix)⟩

private theorem eval_contract {bm bn bk} (s : BlockState)
    (x : Tile .fp16 [bm,bk]) (y : Tile .fp16 [bn,bk]) (acc : Tile .real [bm,bn])
    (hx : s.regs .fp16 [bm,bk] "a" = some x) (hy : s.regs .fp16 [bn,bk] "b" = some y)
    (hc : s.regs .real [bm,bn] "accumulator" = some acc) :
    evalOp (contractOp bm bn bk) s = some (accumulated x y acc) := by
  refine (evalOp.eq_94 s .fp16 .fp16 .real [] bm bk bn
    (.ref .fp16 [bm,bk] "a")
    (.remap [bk,bn] (fun i => (i.2.1,i.1,PUnit.unit)) (.ref .fp16 [bn,bk] "b"))
    (.ref .real [bm,bn] "accumulator") {}).trans ?_
  erw [evalOp.eq_103, evalOp.eq_9, evalOp.eq_9, evalOp.eq_9, hx,hy,hc]
  rfl

/-- One actual S3 accumulator update on an arbitrary output lane. The inputs
are the registers produced by the source descriptor loads. B's second axis
is the contracted dimension, as required by the source transpose. -/
theorem segment_block {bm bn bk : Nat} (cta : Cta) (s : DistState)
    (x : Tile .fp16 [bm,bk]) (y : Tile .fp16 [bn,bk]) (acc : Tile .real [bm,bn])
    (hx : (s.view (.cta cta)).regs .fp16 [bm,bk] "a" = some x)
    (hy : (s.view (.cta cta)).regs .fp16 [bn,bk] "b" = some y)
    (hc : (s.view (.cta cta)).regs .real [bm,bn] "accumulator" = some acc)
    (i : Fin bm) (j : Fin bn) (ax by_ : Nat → ℝ) (block : Nat)
    (aRow : ∀ e : Fin bk, x.data (i,e,PUnit.unit) = some (ax (block*bk + e)))
    (bRow : ∀ e : Fin bk, y.data (j,e,PUnit.unit) = some (by_ (block*bk + e)))
    (hacc : acc.data (i,j,PUnit.unit) = some (gemmSum ax by_ (block*bk))) :
    ∃ t v, (Segment.ofStmts (.cta cta) [contractStmt bm bn bk]).run s = some t ∧
      (t.view (.cta cta)).regs .real [bm,bn] "accumulator" = some v ∧
      v.data (i,j,PUnit.unit) = some (gemmSum ax by_ ((block+1)*bk)) := by
  let v := accumulated x y acc
  let out := (s.view (.cta cta)).setReg "accumulator" .real [bm,bn] v
  have one : stepStmt (contractStmt bm bn bk) (s.view (.cta cta)) = some out := by
    rw [contractStmt, stepStmt]
    erw [eval_contract _ _ _ _ hx hy hc]
    rfl
  have ran : stepStmts [contractStmt bm bn bk] (s.view (.cta cta)) = some out :=
    (stepStmts.cons_some (rest := []) one).trans stepStmts.nil
  refine ⟨s.setView (.cta cta) out,v,?_,?_,?_⟩
  · rw [Segment.ofStmts_run_view,ran]; rfl
  · rw [DistState.view_setView_after_stepStmts (c := cta) rfl s _ ran]
    exact BlockState.setReg_same _ _ _ _ _
  · have dot_ := tile_dot_data bm bk bn ⟨x.data⟩ ⟨fun z => y.data (z.2.1,z.1,PUnit.unit)⟩
          i j _ _ aRow bRow
    change WithBot.realAdd _ _ = _
    erw [dot_,hacc,gemmSum_blockSucc]
    simp [WithBot.realAdd,add_comm]

#axiomsClean source_contract
#axiomsClean segment_block

def descAt (dims : TileShape) (desc major minor : RegName) : Op .blockPtr dims :=
  .advanceBlockPtrDyn (.ref .blockPtr dims desc) [.ref .int [] major, .ref .int [] minor]

def loadAt (dims : TileShape) (desc major : RegName) : Op .fp16 dims :=
  .load .fp16 (.blockPtr (descAt dims desc major "offs_k") [0,1]) .none .zero

def readA (bm bk : Nat) : Stmt :=
  .ifThenElse (.ref .bool [] "tile_ready")
    [.assign .fp16 [bm,bk] "a" (loadAt [bm,bk] "a_desc" "offs_am")]
    [.assign .fp16 [bm,bk] "a" (.full [bm,bk] (.castFloat .real .fp16 (.const 0)))]
def readB (bn bk : Nat) : Stmt := .assign .fp16 [bn,bk] "b" (loadAt [bn,bk] "b_desc" "offs_bn")

/-- Both source descriptor loads lower to independently offset, two-axis-checked,
zero-padded FP16 reads, before this same accumulator statement. -/
theorem source_loads (a b c ready comm : RegionName)
    (m n k rank world bm bn bk group sms value localSize : Nat) (fits : sms < 2^31) :
    ((iteration (repairedConsumer a b c ready comm m n k rank world bm bn bk group sms value localSize fits)).drop 1).take 3 =
      [readA bm bk,readB bn bk,contractStmt bm bn bk] := by rfl

/-- The unsplit epilogue uses both bounds of the C descriptor.
This shape equation does not assert the final distributed store has executed. -/
theorem source_store (a b c ready comm : RegionName)
    (m n k rank world bm bn bk group sms value localSize : Nat) (fits : sms < 2^31) :
    (match (iteration (repairedConsumer a b c ready comm m n k rank world bm bn bk group sms value localSize fits))[4]? with
     | some (Stmt.ifThen _ body) => body[1]?
     | _ => none) = some (Stmt.store .fp16 [bm,bn]
        (.blockPtr (descAt [bm,bn] "c_desc" "offs_am" "offs_bn") [0,1]) (.ref .fp16 [bm,bn] "c") .none) := by
  rfl

#axiomsClean source_store

def descriptor (region : RegionName) (base rows cols br bc : Nat) : Tile .blockPtr [br,bc] :=
  ⟨fun _ => ⟨region,base,[rows,cols],[br,bc],[cols,1],[0,0]⟩⟩

noncomputable def readTile (s : BlockState) (region : RegionName) (base rows cols br bc row col : Nat) :
    Tile .fp16 [br,bc] :=
  ⟨fun i => if row + i.1.val < rows ∧ col + i.2.1.val < cols
    then s.readMemValue .fp16 region (base + (row + i.1.val)*cols + (col + i.2.1.val))
    else some 0⟩

/-- The erased source operation reads the indicated row-major backing cell only
within both descriptor axes. In particular the final K block may be partial. -/
theorem descriptor_read (s : BlockState) (region : RegionName) (desc major : RegName)
    (base rows cols br bc row col : Nat)
    (hd : s.regs .blockPtr [br,bc] desc = some (descriptor region base rows cols br bc))
    (hr : s.regs .int [] major = some (Tile.scalar (row : Int)))
    (hk : s.regs .int [] "offs_k" = some (Tile.scalar (col : Int))) :
    evalOp (loadAt [br,bc] desc major) s = some (readTile s region base rows cols br bc row col) := by
  have ptr : evalOp (descAt [br,bc] desc major "offs_k") s = some
      (⟨fun _ => ⟨region,base,[rows,cols],[br,bc],[cols,1],[row,col]⟩⟩ : Tile .blockPtr [br,bc]) := by
    simp only [descAt,advanceBlockPtrDyn_eval,evalOp_ref,hd,hr,hk,List.mapM_cons,List.mapM_nil,
      Option.bind_eq_bind,Option.bind,Option.pure_def,Tile.scalar,descriptor,BlockPtr.advance_2d_offsets,Nat.zero_add]
  unfold loadAt
  simp only [evalOp, ptr]
  apply congrArg some
  ext i
  simp [readTile, TileShape.blockPtr_address_2d_offsets_index,TileShape.blockPtr_inBounds_2d_offsets_index,BlockState.paddingValue,BlockState.defaultCarrier]
#axiomsClean descriptor_read
#axiomsClean source_loads

/-- The actual two descriptor loads and contraction run in one S3 segment. The
caller supplies the live descriptors, scalar offsets and the ready outcome,
not the values of the loaded registers. -/
theorem read_and_contract (cta : Cta) (σ : DistState)
    (a b : RegionName) (ab bb m n k bm bn bk row col key : Nat) (acc : Tile .real [bm,bn])
    (ready : (σ.view (.cta cta)).regs .bool [] "tile_ready" = some (Tile.scalar Bool.true))
    (ha : (σ.view (.cta cta)).regs .blockPtr [bm,bk] "a_desc" = some (descriptor a ab m k bm bk))
    (hb : (σ.view (.cta cta)).regs .blockPtr [bn,bk] "b_desc" = some (descriptor b bb n k bn bk))
    (hr : (σ.view (.cta cta)).regs .int [] "offs_am" = some (Tile.scalar (row:Int)))
    (hn : (σ.view (.cta cta)).regs .int [] "offs_bn" = some (Tile.scalar (col:Int)))
    (hk : (σ.view (.cta cta)).regs .int [] "offs_k" = some (Tile.scalar (key:Int)))
    (hc : (σ.view (.cta cta)).regs .real [bm,bn] "accumulator" = some acc) :
    ∃ t v, (Segment.ofStmts (.cta cta) [readA bm bk,readB bn bk,contractStmt bm bn bk]).run σ = some t ∧
      (t.view (.cta cta)).regs .real [bm,bn] "accumulator" = some v ∧
      ∀ (i : Fin bm) (j : Fin bn) (ar br : Fin bk → ℝ) (old : ℝ),
        (∀ e, (readTile (σ.view (.cta cta)) a ab m k bm bk row key).data (i,e,PUnit.unit) = some (ar e)) →
        (∀ e, (readTile (σ.view (.cta cta)) b bb n k bn bk col key).data (j,e,PUnit.unit) = some (br e)) →
        acc.data (i,j,PUnit.unit) = some old →
        v.data (i,j,PUnit.unit) = some (old + ∑ e, ar e * br e) := by
  let s := σ.view (.cta cta)
  let x := readTile s a ab m k bm bk row key
  let y := readTile s b bb n k bn bk col key
  let sA := s.setReg "a" .fp16 [bm,bk] x
  let sB := sA.setReg "b" .fp16 [bn,bk] y
  let v := accumulated x y acc
  let out := sB.setReg "accumulator" .real [bm,bn] v
  have load_a := stepStmt_assign_eq_some (name := "a")
    (descriptor_read s a "a_desc" "offs_am" ab m k bm bk row key ha hr hk)
  have first : stepStmt (readA bm bk) s = some sA := by
    rw [readA,stepStmt]
    erw [evalOp_ref,ready]
    exact (stepStmts.cons_some load_a).trans stepStmts.nil
  have second : stepStmt (readB bn bk) sA = some sB := by
    apply stepStmt_assign_eq_some
    apply descriptor_read sA b "b_desc" "offs_bn" bb n k bn bk col key
    · simpa [sA,s] using hb
    · simpa [sA,s] using hn
    · simpa [sA,s] using hk
  have last : stepStmt (contractStmt bm bn bk) sB = some out := by
    apply stepStmt_assign_eq_some
    apply eval_contract sB x y acc
    · simp [sB,sA]
    · simp [sB]
    · simpa [sB,sA,s] using hc
  have ran : stepStmts [readA bm bk,readB bn bk,contractStmt bm bn bk] s = some out :=
    (stepStmts.cons_some first).trans ((stepStmts.cons_some second).trans
      ((stepStmts.cons_some last).trans stepStmts.nil))
  refine ⟨σ.setView (.cta cta) out,v,?_,?_,?_⟩
  · rw [Segment.ofStmts_run_view,ran]; rfl
  · rw [DistState.view_setView_after_stepStmts (c := cta) rfl σ _ ran]
    exact BlockState.setReg_same _ _ _ _ _
  · intro i j ar br old av bv ov
    have dot_ := tile_dot_data bm bk bn ⟨x.data⟩ ⟨fun z => y.data (z.2.1,z.1,PUnit.unit)⟩
          i j ar br av bv
    change WithBot.realAdd _ _ = _
    erw [dot_,ov]
    simp [WithBot.realAdd,add_comm]

#axiomsClean read_and_contract

/-- A caller handoff at the repaired host's actual BM=128, BN=256, BK=64:
the K tail has eight valid lanes, and both output axes have partial tiles.
Only the two selected backed cells contribute to the tested dot. -/
private def tailValue (r : RegionName) (off : Nat) : ℝ :=
  match r.name with
  | "left" => if off = 129*72+65 then 2 else 0
  | "weight" => if off = 258*72+65 then 3 else 0
  | _ => 0

private noncomputable def tailBlock : BlockState :=
  let s : BlockState := { (default : BlockState) with mem := fun r off => MemCell.of .fp16 (some (tailValue r off)) }
  let s := s.setReg "a_desc" .blockPtr [128,64] (descriptor "left" 0 130 72 128 64)
  let s := s.setReg "b_desc" .blockPtr [256,64] (descriptor "weight" 0 264 72 256 64)
  let s := s.setReg "offs_am" .int [] (Tile.scalar 128)
  let s := s.setReg "offs_bn" .int [] (Tile.scalar 256)
  let s := s.setReg "offs_k" .int [] (Tile.scalar 64)
  let s := s.setReg "tile_ready" .bool [] (Tile.scalar Bool.true)
  s.setReg "accumulator" .real [128,256] ⟨fun _ => some 4⟩

noncomputable def tailState : DistState := DistState.single tailBlock

private theorem tailRead (region : RegionName) (off : Nat) :
    (tailState.view (.cta ⟨0,[]⟩)).readMemValue .fp16 region off = some (tailValue region off) := by
  change ((DistState.single tailBlock).block 0 []).readMemValue .fp16 region off = _
  rw [DistState.block_single _ _ (by rfl)]
  change (match (MemCell.of .fp16 (some (tailValue region off))).readAs .fp16 with
    | some x => FloatDType.fp16.ofReal (FloatDType.fp16.storeValue x)
    | none => FloatDType.fp16.ofReal 0) = _
  rw [MemCell.readAs_of_same]
  rfl

theorem host_tail_run :
    ∃ t v, (Segment.ofStmts (.cta ⟨0,[]⟩)
      [readA 128 64,readB 256 64,contractStmt 128 256 64]).run tailState = some t ∧
      (t.view (.cta ⟨0,[]⟩)).regs .real [128,256] "accumulator" = some v ∧
      v.data (1,2,PUnit.unit) = some 10 := by
  let a : Fin 64 → ℝ := fun e => if e = 1 then 2 else 0
  let b : Fin 64 → ℝ := fun e => if e = 1 then 3 else 0
  obtain ⟨t,v,ran,reg,h⟩ := read_and_contract ⟨0,[]⟩ tailState "left" "weight" 0 0
    130 264 72 128 256 64 128 256 64 ⟨fun _ => some 4⟩ rfl rfl rfl rfl rfl rfl rfl
  refine ⟨t,v,ran,reg,?_⟩
  have av : ∀ e, (readTile (tailState.view (.cta ⟨0,[]⟩)) "left" 0 130 72 128 64 128 64).data
      (1,e,PUnit.unit) = some (a e) := by
    intro e
    change (if 128 + 1 < 130 ∧ 64 + e.val < 72 then
      (tailState.view (.cta ⟨0,[]⟩)).readMemValue .fp16 "left" (0+(128+1)*72+(64+e.val))
      else some 0) = some (a e)
    by_cases eq : e = 1
    · subst e; rfl
    · have ne : (0 + (128+1)*72 + (64+e.val)) ≠ 129*72+65 := by
        intro h; apply eq; apply Fin.ext; change e.val = 1; omega
      simp only [a,if_neg eq]
      split
      · rw [tailRead]
        change some (if 0+(128+1)*72+(64+e.val) = 129*72+65 then (2:ℝ) else 0) = some 0
        rw [if_neg ne]
      · rfl
  have bv : ∀ e, (readTile (tailState.view (.cta ⟨0,[]⟩)) "weight" 0 264 72 256 64 256 64).data
      (2,e,PUnit.unit) = some (b e) := by
    intro e
    by_cases eq : e = 1
    · subst e; rfl
    · have ne : (0 + (256+2)*72 + (64+e.val)) ≠ 258*72+65 := by
        intro h; apply eq; apply Fin.ext; change e.val = 1; omega
      simp only [b,if_neg eq,readTile]
      split
      · rw [tailRead]
        change some (if 0+(256+2)*72+(64+e.val) = 258*72+65 then (3:ℝ) else 0) = some 0
        rw [if_neg ne]
      · rfl
  rw [h 1 2 a b 4 av bv rfl]
  simp [a,b,ite_mul,mul_ite]
  norm_num

#axiomsClean host_tail_run

#print_trust_assumptions read_and_contract
#print_trust_assumptions host_tail_run

/-- A single scheduled tile; offsets are in elements. All three K17 descriptor
constructors use zero base offsets, row-major strides and unit inner stride. -/
structure TilePlan where
  a : RegionName
  b : RegionName
  c : RegionName
  m : Nat
  n : Nat
  k : Nat
  bm : Nat
  bn : Nat
  bk : Nat
  row : Nat
  col : Nat
  tiles : Nat
  ready : Bool

namespace TilePlan
variable (p : TilePlan)
def descriptors (s : BlockState) : Prop :=
  s.regs .blockPtr [p.bm,p.bk] "a_desc" = some (descriptor p.a 0 p.m p.k p.bm p.bk) ∧
  s.regs .blockPtr [p.bn,p.bk] "b_desc" = some (descriptor p.b 0 p.n p.k p.bn p.bk) ∧
  s.regs .blockPtr [p.bm,p.bn] "c_desc" = some (descriptor p.c 0 p.m p.n p.bm p.bn)

structure Live (s : BlockState) : Prop where
  desc : p.descriptors s
  rowReg : s.regs .int [] "offs_am" = some (Tile.scalar (p.row:Int))
  colReg : s.regs .int [] "offs_bn" = some (Tile.scalar (p.col:Int))
  readyReg : s.regs .bool [] "tile_ready" = some (Tile.scalar p.ready)
  tilesReg : s.regs .int [] "k_tiles" = some (Tile.scalar (p.tiles:Int))

private theorem Live.update {p : TilePlan} {s : BlockState} (live : p.Live s)
    {name : String} (free : name ∉ ["a_desc","b_desc","c_desc","offs_am","offs_bn","tile_ready","k_tiles"])
    {d sh} (v : Tile d sh) : p.Live (s.setReg name d sh v) := by
  obtain ⟨⟨da,db,dc⟩,hr,hn,hready,ht⟩ := live
  simp only [List.mem_cons,List.not_mem_nil,or_false,not_or] at free
  obtain ⟨a,b,c,r,n,re,t⟩ := free
  constructor <;> simp [descriptors,BlockState.setReg_ne_name,Ne.symm a,Ne.symm b,Ne.symm c,
      Ne.symm r,Ne.symm n,Ne.symm re,Ne.symm t,da,db,dc,hr,hn,hready,ht]

private def intReg (name : RegName) : Op .int [] := .ref .int [] name
private def lastK : Op .bool [] :=
  .eq .int .nil (intReg "ki") (.sub .int .nil (intReg "k_tiles") (.constInt 1))
private def nextK : Stmt :=
  .assign .int [] "ki" (.where lastK (.constInt 0) (.add .int .nil (intReg "ki") (.constInt 1)))
private def offK : Stmt :=
  .assign .int [] "offs_k" (.mul .int .nil (intReg "ki") (.castNatToInt (.constNat p.bk)))

private def core := [readA p.bm p.bk,readB p.bn p.bk,contractStmt p.bm p.bn p.bk]

private noncomputable def operandA (s : BlockState) (j : Nat) : Tile .fp16 [p.bm,p.bk] :=
  if p.ready then readTile s p.a 0 p.m p.k p.bm p.bk p.row (j*p.bk) else ⟨fun _ => some 0⟩
private noncomputable def operandB (s : BlockState) (j : Nat) :=
  readTile s p.b 0 p.n p.k p.bn p.bk p.col (j*p.bk)

private theorem core_run (s : BlockState) (j : Nat) (acc : Tile .real [p.bm,p.bn])
    (live : p.Live s) (hk : s.regs .int [] "offs_k" = some (Tile.scalar (j*p.bk : Nat)))
    (hc : s.regs .real [p.bm,p.bn] "accumulator" = some acc) :
    ∃ out, stepStmts p.core s = some out ∧ p.Live out ∧ out.mem = s.mem ∧
      out.regs .int [] "ki" = s.regs .int [] "ki" ∧
      out.regs .real [p.bm,p.bn] "accumulator" = some (accumulated (p.operandA s j) (p.operandB s j) acc) := by
  let x := p.operandA s j
  let y := p.operandB s j
  let sA := s.setReg "a" .fp16 [p.bm,p.bk] x
  let sB := sA.setReg "b" .fp16 [p.bn,p.bk] y
  let out := sB.setReg "accumulator" .real [p.bm,p.bn] (accumulated x y acc)
  have first : stepStmt (readA p.bm p.bk) s = some sA := by
    rw [readA,stepStmt]
    erw [evalOp_ref,live.readyReg]
    cases hr : p.ready with
    | «true» =>
      have assign := stepStmt_assign_eq_some (name := "a") (descriptor_read s p.a "a_desc" "offs_am" 0 p.m p.k p.bm p.bk p.row (j*p.bk) live.desc.1 live.rowReg hk)
      change stepStmts _ s = some sA
      dsimp only [sA,x,operandA]; rw [hr]; exact (stepStmts.cons_some (rest := []) assign).trans stepStmts.nil
    | «false» =>
      have zero : evalOp (.full [p.bm,p.bk] (.castFloat .real .fp16 (.const 0))) s =
          some (⟨fun _ => some 0⟩ : Tile .fp16 [p.bm,p.bk]) := by erw [evalOp_full,evalOp_castFloat,evalOp_const]; rfl
      change stepStmts _ s = some sA
      dsimp only [sA,x,operandA]; rw [hr]; exact (stepStmts.cons_some (rest := [])
        (stepStmt_assign_eq_some (name := "a") zero)).trans stepStmts.nil
  have second : stepStmt (readB p.bn p.bk) sA = some sB := by
    apply stepStmt_assign_eq_some
    apply descriptor_read sA p.b "b_desc" "offs_bn" 0 p.n p.k p.bn p.bk p.col (j*p.bk)
    · simpa [sA] using live.desc.2.1
    · simpa [sA] using live.colReg
    · simpa [sA] using hk
  have last : stepStmt (contractStmt p.bm p.bn p.bk) sB = some out := by
    apply stepStmt_assign_eq_some; apply eval_contract sB x y acc
    · simp [sB,sA]
    · simp [sB]
    · simpa [sB,sA] using hc
  refine ⟨out,(stepStmts.cons_some first).trans ((stepStmts.cons_some second).trans ((stepStmts.cons_some last).trans stepStmts.nil)),
    ((live.update (by decide) x).update (by decide) y).update (by decide) _,rfl,?_,BlockState.setReg_same ..⟩
  simp [out,sB,sA]


private theorem offset_run (s : BlockState) (block : Nat)
    (atK : s.regs .int [] "ki" = some (Tile.scalar (block:Int))) :
    stepStmt p.offK s = some (s.setReg "offs_k" .int [] (Tile.scalar ((block*p.bk : Nat):Int))) := by
  apply stepStmt_assign_eq_some
  simp only [intReg,evalOp_mul]
  erw [evalOp_ref,atK]
  erw [evalOp, evalOp_constNat]
  change some (Tile.scalar (dtype := .int) ((block:Int)*(p.bk:Int))) = _
  rw [Int.natCast_mul]

private theorem lastK_eval (s : BlockState) (ki : Int)
    (atK : s.regs .int [] "ki" = some (Tile.scalar ki))
    (tiles : s.regs .int [] "k_tiles" = some (Tile.scalar (p.tiles:Int))) :
    evalOp lastK s = some (Tile.scalar (decide (ki = (p.tiles:Int) - 1))) := by
  unfold lastK intReg
  rw [evalOp]
  erw [evalOp_ref,atK,evalOp_sub,evalOp_ref,tiles,evalOp]
  rfl

private theorem next_run (s : BlockState) (ki : Int)
    (atK : s.regs .int [] "ki" = some (Tile.scalar ki))
    (tiles : s.regs .int [] "k_tiles" = some (Tile.scalar (p.tiles:Int))) :
    stepStmt nextK s = some (s.setReg "ki" .int [] (Tile.scalar
      (if ki = (p.tiles:Int) - 1 then 0 else ki + 1))) := by
  apply stepStmt_assign_eq_some
  rw [evalOp_where, p.lastK_eval s ki atK tiles]
  unfold intReg
  erw [evalOp,evalOp_add,evalOp_ref,atK,evalOp]
  apply congrArg some
  ext u
  change (if decide _ then _ else _) = _
  simp [NumericDType.add]

/-- Both backing matrices supply finite, correctly typed FP16 values in the admitted domain. -/
def Backed (s : BlockState) (a b : Nat → Nat → ℝ) : Prop :=
  (∀ r < p.m, ∀ k < p.k, (s.mem p.a (r*p.k+k)).readAs .fp16 = some (some (a r k))) ∧
  (∀ r < p.n, ∀ k < p.k, (s.mem p.b (r*p.k+k)).readAs .fp16 = some (some (b r k)))

private theorem read_fp16 (s : BlockState) (r : RegionName) (o : Nat) (v : ℝ)
    (h : (s.mem r o).readAs .fp16 = some (some v)) : s.readMemValue .fp16 r o = some v := by
  change s.readMemAs .fp16 r o = some v
  unfold BlockState.readMemAs
  erw [h]; rfl

/-- Mathematical rows seen by K17, including actual guard and zero padding. -/
def leftRow (a : Nat → Nat → ℝ) (i : Fin p.bm) (key : Nat) : ℝ :=
  if p.ready ∧ p.row + i.val < p.m ∧ key < p.k then a (p.row+i.val) key else 0
def rightRow (b : Nat → Nat → ℝ) (j : Fin p.bn) (key : Nat) : ℝ :=
  if p.col + j.val < p.n ∧ key < p.k then b (p.col+j.val) key else 0

private theorem left_data {s a b} (mem : p.Backed s a b) (j : Nat) (i : Fin p.bm) (e : Fin p.bk) :
    (p.operandA s j).data (i,e,PUnit.unit) = some (p.leftRow a i (j*p.bk+e)) := by
  unfold operandA leftRow
  cases ready : p.ready
  · simp
  · simp only [if_true,true_and,readTile,Nat.zero_add]
    split
    · rename_i bounds
      exact read_fp16 _ _ _ _ (mem.1 _ bounds.1 _ bounds.2)
    · rfl

private theorem right_data {s a b} (mem : p.Backed s a b) (j : Nat) (i : Fin p.bn) (e : Fin p.bk) :
    (p.operandB s j).data (i,e,PUnit.unit) = some (p.rightRow b i (j*p.bk+e)) := by
  simp only [operandB,readTile,rightRow,Nat.zero_add]
  split
  · rename_i bounds
    exact read_fp16 _ _ _ _ (mem.2 _ bounds.1 _ bounds.2)
  · rfl

private theorem accumulated_data {s a b} (mem : p.Backed s a b) (block : Nat)
    (acc : Tile .real [p.bm,p.bn]) (i : Fin p.bm) (j : Fin p.bn)
    (before : acc.data (i,j,PUnit.unit) = some (gemmSum (p.leftRow a i) (p.rightRow b j) (block*p.bk))) :
    (accumulated (p.operandA s block) (p.operandB s block) acc).data (i,j,PUnit.unit) =
      some (gemmSum (p.leftRow a i) (p.rightRow b j) ((block+1)*p.bk)) := by
  have dot_ := tile_dot_data p.bm p.bk p.bn ⟨(p.operandA s block).data⟩
    ⟨fun z => (p.operandB s block).data (z.2.1,z.1,PUnit.unit)⟩ i j _ _
    (p.left_data mem block i) (p.right_data mem block j)
  change WithBot.realAdd _ _ = _
  erw [dot_,before,gemmSum_blockSucc]
  simp [WithBot.realAdd,add_comm]

private def checkFirst : Stmt := .assign .bool [] "__triton_dist_control_23_0_1_condition"
  (.eq .int .nil (intReg "ki") (.constInt 0))
private def storeC : Stmt := .store .fp16 [p.bm,p.bn]
  (.blockPtr (descAt [p.bm,p.bn] "c_desc" "offs_am" "offs_bn") [0,1]) (.ref .fp16 [p.bm,p.bn] "c") .none
private def ebody : List Stmt :=
  [.assign .fp16 [p.bm,p.bn] "c" (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [p.bm,p.bn] "accumulator"))),
   p.storeC, .assign .real [p.bm,p.bn] "accumulator" (.full [p.bm,p.bn] (.const 0))]
private def epilogue : Stmt := .ifThen lastK p.ebody

/-- S3 statements of a selected tile after its first-block control branch.
The argument counts additional passes beyond the first. Each later header evaluates
the actual zero test, which skips the branch for positive ki. -/
def passes (p : TilePlan) : Nat → List Stmt
  | 0 => p.offK :: p.core
  | n+1 => p.passes n ++ (p.epilogue :: nextK :: checkFirst :: p.offK :: p.core)

theorem source_pass (ready comm : RegionName) (rank world group sms value localSize : Nat) (fits : sms < 2^31) :
    let body := repairedConsumer p.a p.b p.c ready comm p.m p.n p.k rank world p.bm p.bn p.bk group sms value localSize fits
    (match body.nodes[1]? with
      | some (Node.loop _ _ inner) => match inner[0]? with | some (Node.code ss) => ss | _ => []
      | _ => []) = [nextK,checkFirst] ∧
    (match body.nodes[1]? with
      | some (Node.loop _ _ inner) => match inner[1]? with
        | some (Node.branch cond _ no) => some (cond,no.length,inner.length)
        | _ => none
      | _ => none) = some ("__triton_dist_control_23_0_1_condition",0,3) ∧
    iteration body = p.offK :: p.core ++ [p.epilogue] := by
  exact ⟨rfl,rfl,rfl⟩

private theorem run_body (s : BlockState) (q : Nat) (a b : Nat → Nat → ℝ) (acc : Tile .real [p.bm,p.bn])
    (live : p.Live s) (backed : p.Backed s a b)
    (ki : s.regs .int [] "ki" = some (Tile.scalar (q:Int)))
    (hc : s.regs .real [p.bm,p.bn] "accumulator" = some acc)
    (value : ∀ i j, acc.data (i,j,PUnit.unit) = some (gemmSum (p.leftRow a i) (p.rightRow b j) (q*p.bk))) :
    ∃ out v, stepStmts (p.offK :: p.core) s = some out ∧ p.Live out ∧ out.mem = s.mem ∧
      out.regs .int [] "ki" = some (Tile.scalar (q:Int)) ∧
      out.regs .real [p.bm,p.bn] "accumulator" = some v ∧
      ∀ i j, v.data (i,j,PUnit.unit) = some (gemmSum (p.leftRow a i) (p.rightRow b j) ((q+1)*p.bk)) := by
  let x := s.setReg "offs_k" .int [] (Tile.scalar ((q*p.bk:Nat):Int))
  obtain ⟨out,ran,alive,mem,idx,reg⟩ := p.core_run x q acc (live.update (by decide) _)
    (BlockState.setReg_same ..) (by simpa [x] using hc)
  exact ⟨out,_,(stepStmts.cons_some (p.offset_run s q ki)).trans ran,alive,mem,
    idx.trans (by simpa [x] using ki),reg,fun i j => p.accumulated_data (s := x) backed q acc i j (value i j)⟩

private theorem run_passes (s : BlockState) (q : Nat) (a b : Nat → Nat → ℝ) (acc : Tile .real [p.bm,p.bn])
    (live : p.Live s) (backed : p.Backed s a b) (bound : q < p.tiles)
    (ki : s.regs .int [] "ki" = some (Tile.scalar 0))
    (hc : s.regs .real [p.bm,p.bn] "accumulator" = some acc) (zero : ∀ i j, acc.data (i,j,PUnit.unit) = some 0) :
    ∃ out v, stepStmts (p.passes q) s = some out ∧ p.Live out ∧ out.mem = s.mem ∧
      out.regs .int [] "ki" = some (Tile.scalar (q:Int)) ∧
      out.regs .real [p.bm,p.bn] "accumulator" = some v ∧
      ∀ i j, v.data (i,j,PUnit.unit) = some (gemmSum (p.leftRow a i) (p.rightRow b j) ((q+1)*p.bk)) := by
  induction q with
  | zero => exact p.run_body s 0 a b acc live backed ki hc (fun i j => by simpa using zero i j)
  | succ q ih =>
    obtain ⟨mid,old,prior,alive,mem,idx,reg,values⟩ := ih (by omega)
    have nonlast : (q:Int) ≠ (p.tiles:Int)-1 := by omega
    have noStore : stepStmt p.epilogue mid = some mid := by
      unfold epilogue
      rw [stepStmt,p.lastK_eval mid q idx alive.tilesReg]
      rw [decide_eq_false nonlast]; rfl
    let u := mid.setReg "ki" .int [] (Tile.scalar ((q+1:Nat):Int))
    have hnext : stepStmt nextK mid = some u := by
      simpa [u,nonlast] using (p.next_run mid q idx alive.tilesReg)
    let h := u.setReg "__triton_dist_control_23_0_1_condition" .bool [] (Tile.scalar Bool.false)
    have guardFalse : stepStmt checkFirst u = some h := by
      apply stepStmt_assign_eq_some
      unfold intReg
      rw [evalOp]; erw [evalOp_ref,BlockState.setReg_same,evalOp]
      apply congrArg some; ext _
      change decide ((↑(q+1:Nat):Int) = 0) = Bool.false
      exact decide_eq_false (by omega)
    have backed' : p.Backed h a b := by
      have e : h.mem = s.mem := mem
      unfold Backed; rw [e]; exact backed
    obtain ⟨out,v,ran,post,fm,fi,fr,fv⟩ := p.run_body h (q+1) a b old
      ((alive.update (name := "ki") (by decide) _).update (by decide) _) backed'
      (by simp [h,u]) (by simpa [h,u] using reg) values
    exact ⟨out,v,stepStmts.append_some_iff.mpr ⟨mid,prior,(stepStmts.cons_some noStore).trans
      ((stepStmts.cons_some hnext).trans ((stepStmts.cons_some guardFalse).trans ran))⟩,
      post,fm.trans mem,fi,fr,fv⟩

def outputOffset (i : TileIndex [p.bm,p.bn]) := (p.row+i.1.val)*p.n+(p.col+i.2.1.val)
def inOutput (i : TileIndex [p.bm,p.bn]) : Prop := p.row+i.1.val < p.m ∧ p.col+i.2.1.val < p.n
instance (i : TileIndex [p.bm,p.bn]) : Decidable (p.inOutput i) := inferInstanceAs (Decidable (_ ∧ _))

private def writeLane (v : Tile .fp16 [p.bm,p.bn]) (s : BlockState) (i : TileIndex [p.bm,p.bn]) :=
  if p.inOutput i then s.writeMemTyped .fp16 p.c (p.outputOffset i) (v.data i) else s

private theorem store_run (s : BlockState) (live : p.Live s) (v : Tile .fp16 [p.bm,p.bn])
    (reg : s.regs .fp16 [p.bm,p.bn] "c" = some v) :
    stepStmt p.storeC s = some ((TileShape.allIndices [p.bm,p.bn]).foldl (p.writeLane v) s) := by
  have ptr : evalOp (descAt [p.bm,p.bn] "c_desc" "offs_am" "offs_bn") s = some
      (⟨fun _ => ⟨p.c,0,[p.m,p.n],[p.bm,p.bn],[p.n,1],[p.row,p.col]⟩⟩ : Tile .blockPtr [p.bm,p.bn]) := by
    simp only [descAt,advanceBlockPtrDyn_eval,evalOp_ref,live.desc.2.2,live.rowReg,live.colReg,List.mapM_cons,List.mapM_nil,
      Option.bind_eq_bind,Option.bind,Option.pure_def,Tile.scalar,descriptor,BlockPtr.advance_2d_offsets,Nat.zero_add]
  unfold storeC
  rw [stepStmt]
  erw [evalOp_ref,reg]
  simp only [Option.bind_eq_bind,Option.bind,ptr]
  apply congrArg some
  apply congrArg (fun f => (TileShape.allIndices [p.bm,p.bn]).foldl f s)
  funext st i
  simp [writeLane,inOutput,outputOffset]

private theorem inOutput_inj {i j : TileIndex [p.bm,p.bn]} (hi : p.inOutput i) (hj : p.inOutput j)
    (eq : p.outputOffset i = p.outputOffset j) : i = j := by
  obtain ⟨ir,ic,u⟩ := i; obtain ⟨jr,jc,v⟩ := j
  have ci : ic.val < p.n := by have := hi.2; change p.col+ic.val < p.n at this; omega
  have cj : jc.val < p.n := by have := hj.2; change p.col+jc.val < p.n at this; omega
  let x : TileIndex [p.bm,p.n] := (ir,⟨ic.val,ci⟩,PUnit.unit)
  let y : TileIndex [p.bm,p.n] := (jr,⟨jc.val,cj⟩,PUnit.unit)
  have xy : x = y := rowMajor2D_inj (p.row*p.n + p.col) p.n le_rfl (by
    change p.row*p.n+p.col+ir.val*p.n+ic.val = p.row*p.n+p.col+jr.val*p.n+jc.val
    unfold outputOffset at eq; simp only [Nat.add_mul] at eq; omega)
  have rows : ir = jr := congrArg Prod.fst xy
  have cols : ic.val = jc.val := congrArg (fun z : TileIndex [p.bm,p.n] => z.2.1.val) xy
  cases u; cases v; rw [rows,Fin.ext cols]

private theorem write_cell (v : Tile .fp16 [p.bm,p.bn]) (s : BlockState) (i : TileIndex [p.bm,p.bn])
    (r : RegionName) (off : Nat) :
    (p.writeLane v s i).mem r off = if p.inOutput i ∧ r = p.c ∧ off = p.outputOffset i
      then MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue (v.data i))) else s.mem r off := by
  by_cases inside : p.inOutput i
  · simp only [writeLane,inside,true_and]
    change (if _ then MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue (v.data i))) else _) = _
    split <;> rfl
  · simp [writeLane,inside]

private theorem unchanged_fold (v : Tile .fp16 [p.bm,p.bn]) (r : RegionName) (off : Nat)
    (l : List (TileIndex [p.bm,p.bn])) (s : BlockState)
    (miss : ∀ i ∈ l, p.inOutput i → ¬(r = p.c ∧ off = p.outputOffset i)) :
    (l.foldl (p.writeLane v) s).mem r off = s.mem r off := by
  induction l generalizing s with
  | nil => rfl
  | cons i tl ih =>
    rw [List.foldl_cons,ih _ (fun j hj => miss j (List.mem_cons_of_mem _ hj)),p.write_cell,if_neg]
    exact fun hit => miss i List.mem_cons_self hit.1 hit.2

private theorem store_value (v : Tile .fp16 [p.bm,p.bn]) (s : BlockState) (i : TileIndex [p.bm,p.bn])
    (hi : p.inOutput i) :
    ((TileShape.allIndices [p.bm,p.bn]).foldl (p.writeLane v) s).mem p.c (p.outputOffset i) =
      MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue (v.data i))) := by
  obtain ⟨l,t,eq⟩ := List.append_of_mem (TileShape.mem_allIndices [p.bm,p.bn] i)
  have nd := TileShape.allIndices_nodup [p.bm,p.bn]
  rw [eq,List.nodup_append,List.nodup_cons] at nd
  rw [eq,List.foldl_append,List.foldl_cons,p.unchanged_fold,p.write_cell,if_pos ⟨hi,rfl,rfl⟩]
  intro j member inside hit
  exact nd.2.1.1 ((p.inOutput_inj hi inside hit.2) ▸ member)

private theorem epilogue_run (s : BlockState) (q : Nat) (live : p.Live s) (last : q+1 = p.tiles)
    (ki : s.regs .int [] "ki" = some (Tile.scalar (q:Int))) (v : Tile .real [p.bm,p.bn])
    (reg : s.regs .real [p.bm,p.bn] "accumulator" = some v) :
    ∃ out, stepStmt p.epilogue s = some out ∧
      out.regs .real [p.bm,p.bn] "accumulator" = some ⟨fun _ => some 0⟩ ∧
      (∀ i, p.inOutput i → out.mem p.c (p.outputOffset i) = MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue (v.data i)))) ∧
      (∀ r off, (∀ i, p.inOutput i → ¬(r=p.c ∧ off=p.outputOffset i)) → out.mem r off = s.mem r off) := by
  let cv : Tile .fp16 [p.bm,p.bn] := ⟨v.data⟩
  let sc := s.setReg "c" .fp16 [p.bm,p.bn] cv
  let sw := (TileShape.allIndices [p.bm,p.bn]).foldl (p.writeLane cv) sc
  let out := sw.setReg "accumulator" .real [p.bm,p.bn] ⟨fun _ => some 0⟩
  refine ⟨out,?_,BlockState.setReg_same ..,fun i hi => p.store_value cv sc i hi,
    fun r o miss => p.unchanged_fold cv r o _ sc (fun i _ => miss i)⟩
  rw [epilogue,stepStmt,p.lastK_eval s q ki live.tilesReg,decide_eq_true (by omega)]
  change stepStmts p.ebody s = some out
  have cast : stepStmt (.assign .fp16 [p.bm,p.bn] "c" (.castFloat .real .fp16
      (.withPrecision .real .fp32 (.ref .real [p.bm,p.bn] "accumulator")))) s = some sc := by
    apply stepStmt_assign_eq_some
    erw [evalOp_castFloat,evalOp,evalOp_ref,reg]
    rfl
  have zero : stepStmt (.assign .real [p.bm,p.bn] "accumulator" (.full [p.bm,p.bn] (.const 0))) sw = some out := by
    apply stepStmt_assign_eq_some; erw [evalOp_full,evalOp_const]; rfl
  exact (stepStmts.cons_some cast).trans ((stepStmts.cons_some
    (p.store_run sc (live.update (by decide) _) cv (BlockState.setReg_same ..))).trans ((stepStmts.cons_some zero).trans stepStmts.nil))


noncomputable def result (a b : Nat → Nat → ℝ) (i : TileIndex [p.bm,p.bn]) : ℝ :=
  if p.ready then gemmSum (a (p.row+i.1.val)) (b (p.col+i.2.1.val)) p.k else 0

private theorem trim {keys : Nat} (cover : p.k ≤ keys) (a b : Nat → Nat → ℝ)
    (i : TileIndex [p.bm,p.bn]) (inside : p.inOutput i) :
    gemmSum (p.leftRow a i.1) (p.rightRow b i.2.1) keys = p.result a b i := by
  have trunc : gemmSum (p.leftRow a i.1) (p.rightRow b i.2.1) keys =
      gemmSum (p.leftRow a i.1) (p.rightRow b i.2.1) p.k := by
    symm; apply Finset.sum_subset (Finset.range_mono cover)
    intro key _ outside
    have e : ¬ key < p.k := by simpa using outside
    simp [leftRow,e]
  rw [trunc]; unfold result gemmSum
  cases h : p.ready with
  | «false» => simp [leftRow,h]
  | «true» =>
    simp only [if_true]
    apply Finset.sum_congr rfl
    intro key member; have less := Finset.mem_range.mp member
    simp [leftRow,rightRow,h,inside.1,inside.2,less]

/-- Sequential, unsplit K17 tile starting immediately after the first-block wait/control
handoff. Successive signed headers, offset assignment, both descriptor axes, the guard,
the transposed dot, the guarded store and reset all execute on the same S3 state. -/
def tileCode : List Stmt := p.passes (p.tiles-1) ++ [p.epilogue]


private def repeatBlocks (header body : List Stmt) : Nat → List Stmt
  | 0 => body
  | n+1 => repeatBlocks header body n ++ (header ++ body)

/-- Project the actual source loop onto S3 after the first tile-selection/wait branch.
The branch must have an empty else arm for later nonzero ki. Zero K blocks run no code. -/
def sourceTile (body : Body) (tiles : Nat) : List Stmt :=
  match tiles with
  | 0 => []
  | n+1 => match body.nodes[1]? with
    | some (Node.loop _ _ [Node.code header,Node.branch _ _ [],Node.code work]) => repeatBlocks header work n
    | _ => []

theorem source_tile_code (ready comm : RegionName) (rank world group sms value localSize : Nat)
    (fits : sms < 2^31) (positive : 0 < p.tiles) :
    sourceTile (repairedConsumer p.a p.b p.c ready comm p.m p.n p.k rank world p.bm p.bn p.bk group sms value localSize fits) p.tiles =
    p.tileCode := by
  let body := repairedConsumer p.a p.b p.c ready comm p.m p.n p.k rank world p.bm p.bn p.bk group sms value localSize fits
  have shape (n : Nat) : sourceTile body (n+1) =
      repeatBlocks [nextK,checkFirst] (p.offK :: p.core ++ [p.epilogue]) n := rfl
  have concat (n : Nat) : repeatBlocks [nextK,checkFirst] (p.offK :: p.core ++ [p.epilogue]) n =
      p.passes n ++ [p.epilogue] := by
    induction n with
    | zero => rfl
    | succ n ih => simp only [repeatBlocks,ih,passes,List.append_assoc]; rfl
  have h : p.tiles = (p.tiles-1)+1 := by omega
  exact (congrArg (sourceTile body) h).trans ((shape _).trans (concat _))

/-- With K=0 the actual persistent K-loop has no tile blocks. The incoming C cell
is retained; a zero matrix result needs an independently initialized output. -/
theorem zero_blocks (body : Body) (cta : Cta) (s : DistState) :
    ∃ out, (Segment.ofStmts (.cta cta) (sourceTile body 0)).run s = some out ∧
      (out.view (.cta cta)).mem = (s.view (.cta cta)).mem := by
  have ran : stepStmts (sourceTile body 0) (s.view (.cta cta)) = some (s.view (.cta cta)) := stepStmts.nil
  refine ⟨s.setView (.cta cta) (s.view (.cta cta)),?_,?_⟩
  · rw [Segment.ofStmts_run_view,ran]; rfl
  rw [DistState.view_setView_after_stepStmts (c := cta) rfl s _ ran]

/-- In S3's real-valued FP16 model, a complete tile writes its guarded GEMM sum to
each valid FP16 cell, preserves every address outside the valid stores, and clears the
accumulator. The handoff fixes the chosen output tile, first-block ki and readiness,
the initial zero accumulator, live descriptors and readable input matrices. This proof
covers one tile's sequential slices; distributed waits, persistent tile assignment and
hardware rounding are outside this contract. -/
theorem tile_run (ready comm : RegionName) (rank world group sms value localSize : Nat) (fits : sms < 2^31)
    (cta : Cta) (σ : DistState) (a b : Nat → Nat → ℝ) (acc : Tile .real [p.bm,p.bn])
    (live : p.Live (σ.view (.cta cta))) (backed : p.Backed (σ.view (.cta cta)) a b)
    (blocks : p.tiles = (p.k+p.bk-1)/p.bk) (kpos : 0 < p.k) (bpos : 0 < p.bk)
    (ki : (σ.view (.cta cta)).regs .int [] "ki" = some (Tile.scalar 0))
    (initial : (σ.view (.cta cta)).regs .real [p.bm,p.bn] "accumulator" = some acc)
    (zero : ∀ i j, acc.data (i,j,PUnit.unit) = some 0) :
    ∃ out, (Segment.ofStmts (.cta cta) (sourceTile (repairedConsumer p.a p.b p.c ready comm p.m p.n p.k rank world
      p.bm p.bn p.bk group sms value localSize fits) p.tiles)).run σ = some out ∧
      (out.view (.cta cta)).regs .real [p.bm,p.bn] "accumulator" = some ⟨fun _ => some 0⟩ ∧
      (∀ i, p.inOutput i → (out.view (.cta cta)).mem p.c (p.outputOffset i) = MemCell.of .fp16 (some (p.result a b i))) ∧
      (∀ r off, (∀ i, p.inOutput i → ¬(r=p.c ∧ off=p.outputOffset i)) →
        (out.view (.cta cta)).mem r off = (σ.view (.cta cta)).mem r off) := by
  have cover : p.k ≤ p.tiles*p.bk := by
    rw [blocks,Nat.mul_comm]
    have h := Nat.mod_add_div (p.k+p.bk-1) p.bk
    have m := Nat.mod_lt (p.k+p.bk-1) bpos
    omega
  have npos : p.tiles ≠ 0 := by intro e; rw [e,Nat.zero_mul] at cover; omega
  have last : p.tiles-1+1 = p.tiles := by omega
  obtain ⟨mid,v,pr,alive,memp,idx,reg,values⟩ := p.run_passes _ (p.tiles-1) a b acc live backed (by omega) ki initial zero
  obtain ⟨output,er,reset,stored,frame⟩ := p.epilogue_run _ _ alive last idx v reg
  have ran : stepStmts p.tileCode (σ.view (.cta cta)) = some output :=
    stepStmts.append_some_iff.mpr ⟨mid,pr,(stepStmts.cons_some er).trans stepStmts.nil⟩
  refine ⟨σ.setView (.cta cta) output,?_,?_⟩
  · rw [p.source_tile_code ready comm rank world group sms value localSize fits (by omega),Segment.ofStmts_run_view,ran]; rfl
  rw [DistState.view_setView_after_stepStmts (c := cta) rfl σ _ ran]
  refine ⟨reset,?_,fun r o h => (frame r o h).trans (congrArg (fun m => m r o) memp)⟩
  rintro ⟨i,j,⟨⟩⟩ hi
  rw [stored _ hi,values,last,p.trim cover a b (i,j,PUnit.unit) hi]
  rfl

private def initOp (region : RegionName) (stride : RegName) (r c br bc : Nat) : Op .blockPtr [br,bc] :=
  .makeBlockPtrDynMetadata region (.constNat 0) [r,c] [br,bc]
    [.castIntToNat (intReg stride),.constNat 1] [.constNat 0,.constNat 0]
def setup : List Stmt :=
  [.assign .blockPtr [p.bm,p.bk] "a_desc" (initOp p.a "K" p.m p.k p.bm p.bk),
   .assign .blockPtr [p.bn,p.bk] "b_desc" (initOp p.b "K" p.n p.k p.bn p.bk),
   .assign .blockPtr [p.bm,p.bn] "c_desc" (initOp p.c "N" p.m p.n p.bm p.bn)]

theorem source_setup (ready comm : RegionName) (rank world group sms value localSize : Nat) (fits : sms < 2^31) :
    let b := repairedConsumer p.a p.b p.c ready comm p.m p.n p.k rank world p.bm p.bn p.bk group sms value localSize fits
    (match b.nodes.head? with | some (Node.code ss) => (ss.drop 7).take 3 | _ => []) = p.setup := by rfl

private theorem mk_desc (s : BlockState) (region : RegionName) (stride : RegName) (r c br bc : Nat)
    (reg : s.regs .int [] stride = some (Tile.scalar (c:Int))) :
    evalOp (initOp region stride r c br bc) s = some (descriptor region 0 r c br bc) := by
  unfold initOp intReg
  rw [evalOp]; simp only [List.mapM_cons,List.mapM_nil,evalOp_constNat,Option.bind_eq_bind,Option.bind]
  erw [evalOp,evalOp_ref,reg]; rfl

/-- The three descriptor registers used at the handoff are produced by K17's actual
prologue statements when the runtime K and N registers equal their shape parameters. -/
theorem descriptor_setup (cta : Cta) (σ : DistState)
    (hk : (σ.view (.cta cta)).regs .int [] "K" = some (Tile.scalar (p.k:Int)))
    (hn : (σ.view (.cta cta)).regs .int [] "N" = some (Tile.scalar (p.n:Int))) :
    ∃ out, (Segment.ofStmts (.cta cta) p.setup).run σ = some out ∧ p.descriptors (out.view (.cta cta)) := by
  let s := σ.view (.cta cta)
  let sa := s.setReg "a_desc" .blockPtr [p.bm,p.bk] (descriptor p.a 0 p.m p.k p.bm p.bk)
  let sb := sa.setReg "b_desc" .blockPtr [p.bn,p.bk] (descriptor p.b 0 p.n p.k p.bn p.bk)
  let sc := sb.setReg "c_desc" .blockPtr [p.bm,p.bn] (descriptor p.c 0 p.m p.n p.bm p.bn)
  have ran : stepStmts p.setup s = some sc := (stepStmts.cons_some (stepStmt_assign_eq_some (mk_desc s p.a "K" p.m p.k p.bm p.bk hk))).trans
    ((stepStmts.cons_some (stepStmt_assign_eq_some (mk_desc sa p.b "K" p.n p.k p.bn p.bk (by simpa [sa,s] using hk)))).trans
    ((stepStmts.cons_some (stepStmt_assign_eq_some (mk_desc sb p.c "N" p.m p.n p.bm p.bn (by simpa [sb,sa,s] using hn)))).trans stepStmts.nil))
  refine ⟨σ.setView (.cta cta) sc,?_,?_⟩
  · rw [Segment.ofStmts_run_view,ran]; rfl
  rw [DistState.view_setView_after_stepStmts (c := cta) rfl σ _ ran]
  simp [descriptors,sc,sb,sa]

#axiomsClean source_tile_code
#axiomsClean zero_blocks
#axiomsClean tile_run
#axiomsClean source_pass
#axiomsClean source_setup
#axiomsClean descriptor_setup
#print_trust_assumptions tile_run


def countStmt : Stmt :=
  let bk := Op.castNatToInt (.constNat p.bk)
  .assign .int [] "k_tiles" (.truncDiv .nil (.add .int .nil (intReg "K") (.sub .int .nil bk (.constInt 1)))
    (.intRequire (.ne .int .nil bk (.constInt 0)) bk))

theorem source_count (ready comm : RegionName) (rank world group sms value localSize : Nat)
    (fits : sms < 2^31) :
    let body := repairedConsumer p.a p.b p.c ready comm p.m p.n p.k rank world p.bm p.bn p.bk group sms value localSize fits
    (match body.nodes.head? with | some (.code ss) => ss[3]? | _ => none) = some p.countStmt := by rfl

/-- K17 computes its K-block count with the lowered signed truncating division.
For positive BK it agrees with ceiling division of the backing matrix dimension. -/
theorem count_run (s : BlockState) (kreg : s.regs .int [] "K" = some (Tile.scalar (p.k:Int)))
    (bpos : 0 < p.bk) :
    stepStmt p.countStmt s = some (s.setReg "k_tiles" .int []
      (Tile.scalar (((p.k+p.bk-1)/p.bk:Nat):Int))) := by
  apply stepStmt_assign_eq_some
  let bk : Op .int [] := .castNatToInt (.constNat p.bk)
  have ev : evalOp bk s = some (Tile.scalar (p.bk:Int)) := by
    unfold bk; erw [evalOp,evalOp_constNat]; rfl
  have num : evalOp (.add .int .nil (intReg "K") (.sub .int .nil bk (.constInt 1))) s =
      some (Tile.scalar (dtype := .int) ((p.k:Int)+((p.bk:Int)-1))) := by
    rw [evalOp_add,evalOp_sub]; unfold intReg
    erw [evalOp_ref,kreg,ev,evalOp]; rfl
  -- The ported divisor check on BK passes because BK is positive.
  have evq : evalOp (.intRequire (.ne .int .nil bk (.constInt 0)) bk) s = some (Tile.scalar (p.bk:Int)) := by
    have hne : p.bk ≠ 0 := by omega
    simp [-Tile.scalar_eta, evalOp, ev, ComparableDType.ne, TileShape.allIndices, Tile.scalar, Tile.cop,
      Broadcast.leftIndex, Broadcast.rightIndex, hne]
  rw [eval_truncDiv_of_eq _ _ _ s _ _ num evq]
  apply congrArg some; ext i
  change ((p.k:Int)+((p.bk:Int)-1)).tdiv p.bk = _
  rw [Int.ofNat_tdiv,Int.ofNat_sub (by omega : 1 ≤ p.k+p.bk),Int.natCast_add]; congr 1; omega

/-- The actual header of the first pass turns the source's initial -1 into zero
and selects the first-block branch; on tile rollover its previous terminal ki
has the same result. The branch itself includes distributed waits. -/
theorem first_header (s : BlockState) (ki : Int)
    (tiles : s.regs .int [] "k_tiles" = some (Tile.scalar (p.tiles:Int)))
    (reg : s.regs .int [] "ki" = some (Tile.scalar ki))
    (entry : ki = -1 ∨ ki = (p.tiles:Int)-1) :
    ∃ out, stepStmts [nextK,checkFirst] s = some out ∧ out.regs .int [] "ki" = some (Tile.scalar 0)
      ∧ out.regs .bool [] "__triton_dist_control_23_0_1_condition" = some (Tile.scalar Bool.true) := by
  have z : (if ki = (p.tiles:Int)-1 then (0:Int) else ki+1) = 0 := by rcases entry with e|e <;> split <;> omega
  let u := s.setReg "ki" .int [] (Tile.scalar 0)
  have next : stepStmt nextK s = some u := by simpa only [z] using p.next_run s ki reg tiles
  let v := u.setReg "__triton_dist_control_23_0_1_condition" .bool [] (Tile.scalar Bool.true)
  have first : stepStmt checkFirst u = some v := by
    apply stepStmt_assign_eq_some
    unfold intReg; rw [evalOp]; erw [evalOp_ref,BlockState.setReg_same,evalOp]; rfl
  exact ⟨v,(stepStmts.cons_some next).trans ((stepStmts.cons_some first).trans stepStmts.nil),
    by simp [v,u], BlockState.setReg_same ..⟩

#axiomsClean first_header
#axiomsClean source_count
#axiomsClean count_run


/-- On a ready iteration the public three-statement `read_and_contract` run itself
returns the `segment_block` GEMM prefix. Its row hypotheses follow from the physical
input matrices, including tail zero padding. No separate accumulator-only run or
pre-populated A/B registers are required. -/
theorem read_and_contract_prefix (cta : Cta) (σ : DistState) (a b : Nat → Nat → ℝ)
    (q : Nat) (acc : Tile .real [p.bm,p.bn]) (live : p.Live (σ.view (.cta cta)))
    (backed : p.Backed (σ.view (.cta cta)) a b) (ready : p.ready = Bool.true)
    (offset : (σ.view (.cta cta)).regs .int [] "offs_k" = some (Tile.scalar ((q*p.bk:Nat):Int)))
    (reg : (σ.view (.cta cta)).regs .real [p.bm,p.bn] "accumulator" = some acc)
    (prior : ∀ i j, acc.data (i,j,PUnit.unit) = some (gemmSum (p.leftRow a i) (p.rightRow b j) (q*p.bk))) :
    ∃ out v, (Segment.ofStmts (.cta cta) [readA p.bm p.bk,readB p.bn p.bk,contractStmt p.bm p.bn p.bk]).run σ = some out ∧
      (out.view (.cta cta)).regs .real [p.bm,p.bn] "accumulator" = some v ∧
      ∀ i j, v.data (i,j,PUnit.unit) = some (gemmSum (p.leftRow a i) (p.rightRow b j) ((q+1)*p.bk)) := by
  obtain ⟨out,v,ran,hv,update⟩ := read_and_contract cta σ p.a p.b 0 0 p.m p.n p.k p.bm p.bn p.bk
    p.row p.col (q*p.bk) acc (live.readyReg.trans (by rw [ready])) live.desc.1 live.desc.2.1
    live.rowReg live.colReg offset reg
  refine ⟨out,v,ran,hv,?_⟩
  intro i j
  rw [gemmSum_blockSucc]
  apply update i j _ _ _ _ _ (prior i j)
  · intro e
    simpa only [operandA,ready,if_true] using p.left_data backed q i e
  · exact p.right_data backed q j

#axiomsClean read_and_contract_prefix

end TilePlan
end VeriTile.Bench.T07.GemmSegment
