import bench.dist.tutorials.T07.K17
import VeriTile.Dist.SegmentBridge
import VeriTile.Triton.KernelLemmas.Matmul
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
  refine (evalOp.eq_92 s .fp16 .fp16 .real [] bm bk bn
    (.ref .fp16 [bm,bk] "a")
    (.remap [bk,bn] (fun i => (i.2.1,i.1,PUnit.unit)) (.ref .fp16 [bn,bk] "b"))
    (.ref .real [bm,bn] "accumulator") {}).trans ?_
  erw [evalOp.eq_99, evalOp.eq_9, evalOp.eq_9, evalOp.eq_9, hx,hy,hc]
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

end VeriTile.Bench.T07.GemmSegment
