import bench.dist.tutorials.T08.K19
import VeriTile.Dist.SegmentBridge
import VeriTile.Triton.Semantics.BlockPtrEval
import VeriTile.Triton.KernelLemmas.Matmul
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T08.ProducerMath
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

def contractOp (bm bn bk : Nat) : Op .real [bm,bn] :=
  .dotAcc .bf16 .bf16 .real (batch := []) (M := bm) (K := bk) (N := bn)
    (.ref .bf16 [bm,bk] "a")
    (.remap [bk,bn] (fun i => (i.2.1, i.1, PUnit.unit)) (.ref .bf16 [bn,bk] "b"))
    (.ref .real [bm,bn] "accumulator")

def contractStmt (bm bn bk : Nat) : Stmt :=
  .assign .real [bm,bn] "accumulator" (contractOp bm bn bk)

private noncomputable def accumulated {bm bn bk}
    (x : Tile .bf16 [bm,bk]) (y : Tile .bf16 [bn,bk]) (acc : Tile .real [bm,bn]) : Tile .real [bm,bn] :=
  ⟨fun ix => WithBot.realAdd
    ((Tile.dot [] (M := bm) (K := bk) (N := bn)
      ⟨fun i => x.data i⟩ ⟨fun i => y.data (i.2.1, i.1, PUnit.unit)⟩).data ix) (acc.data ix)⟩

private theorem eval_contract {bm bn bk} (s : BlockState)
    (x : Tile .bf16 [bm,bk]) (y : Tile .bf16 [bn,bk]) (acc : Tile .real [bm,bn])
    (hx : s.regs .bf16 [bm,bk] "a" = some x) (hy : s.regs .bf16 [bn,bk] "b" = some y)
    (hc : s.regs .real [bm,bn] "accumulator" = some acc) :
    evalOp (contractOp bm bn bk) s = some (accumulated x y acc) := by
  refine (evalOp.eq_92 s .bf16 .bf16 .real [] bm bk bn
    (.ref .bf16 [bm,bk] "a")
    (.remap [bk,bn] (fun i => (i.2.1,i.1,PUnit.unit)) (.ref .bf16 [bn,bk] "b"))
    (.ref .real [bm,bn] "accumulator") {}).trans ?_
  erw [evalOp.eq_99, evalOp.eq_9, evalOp.eq_9, evalOp.eq_9, hx,hy,hc]
  rfl

def descAt (dims : TileShape) (desc major minor : RegName) : Op .blockPtr dims :=
  .advanceBlockPtrDyn (.ref .blockPtr dims desc) [.ref .int [] major, .ref .int [] minor]

def loadAt (dims : TileShape) (desc major : RegName) : Op .bf16 dims :=
  .load .bf16 (.blockPtr (descAt dims desc major "offs_k") [0,1]) .none .zero

def readA (bm bk : Nat) : Stmt := .assign .bf16 [bm,bk] "a" (loadAt [bm,bk] "a_desc" "offs_am")
def readB (bn bk : Nat) : Stmt := .assign .bf16 [bn,bk] "b" (loadAt [bn,bk] "b_desc" "offs_bn")

/-- The three source statements at T08:241–243 inside the persistent K iteration. -/
def sourceMath (m n k bm bn bk : Nat) : List Stmt :=
  let source := K19.producer "a" "b" "c" "ready" "counter" m n k bm bn bk 8 4 (by decide) Bool.false
  match source.nodes[4]? with
  | some (Node.loop _ _ body) => match body[0]? with
    | some (Node.code ss) => (ss.drop 3).take 3
    | _ => []
  | _ => []

theorem source_math (m n k bm bn bk : Nat) : sourceMath m n k bm bn bk =
    [readA bm bk,readB bn bk,contractStmt bm bn bk] := by rfl

def descriptor (region : RegionName) (base rows cols br bc : Nat) : Tile .blockPtr [br,bc] :=
  ⟨fun _ => ⟨region,base,[rows,cols],[br,bc],[cols,1],[0,0]⟩⟩

noncomputable def readTile (s : BlockState) (region : RegionName) (base rows cols br bc row col : Nat) :
    Tile .bf16 [br,bc] :=
  ⟨fun i => if row + i.1.val < rows ∧ col + i.2.1.val < cols
    then s.readMemValue .bf16 region (base + (row + i.1.val)*cols + (col + i.2.1.val))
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
/-- The actual two descriptor loads and contraction run in one S3 segment. The
caller supplies the live descriptors, scalar offsets and accumulator. The loads read both operands from backing memory. -/
theorem read_and_contract (cta : Cta) (σ : DistState)
    (a b : RegionName) (ab bb m n k bm bn bk row col key : Nat) (acc : Tile .real [bm,bn])
    (ha : (σ.view (.cta cta)).regs .blockPtr [bm,bk] "a_desc" = some (descriptor a ab m k bm bk))
    (hb : (σ.view (.cta cta)).regs .blockPtr [bn,bk] "b_desc" = some (descriptor b bb n k bn bk))
    (hr : (σ.view (.cta cta)).regs .int [] "offs_am" = some (Tile.scalar (row:Int)))
    (hn : (σ.view (.cta cta)).regs .int [] "offs_bn" = some (Tile.scalar (col:Int)))
    (hk : (σ.view (.cta cta)).regs .int [] "offs_k" = some (Tile.scalar (key:Int)))
    (hc : (σ.view (.cta cta)).regs .real [bm,bn] "accumulator" = some acc) :
    ∃ t v, (Segment.ofStmts (.cta cta) (sourceMath m n k bm bn bk)).run σ = some t ∧
      (t.view (.cta cta)).regs .real [bm,bn] "accumulator" = some v ∧
      ∀ (i : Fin bm) (j : Fin bn) (ar br : Fin bk → ℝ) (old : ℝ),
        (∀ e, (readTile (σ.view (.cta cta)) a ab m k bm bk row key).data (i,e,PUnit.unit) = some (ar e)) →
        (∀ e, (readTile (σ.view (.cta cta)) b bb n k bn bk col key).data (j,e,PUnit.unit) = some (br e)) →
        acc.data (i,j,PUnit.unit) = some old →
        v.data (i,j,PUnit.unit) = some (old + ∑ e, ar e * br e) := by
  let s := σ.view (.cta cta)
  let x := readTile s a ab m k bm bk row key
  let y := readTile s b bb n k bn bk col key
  let sA := s.setReg "a" .bf16 [bm,bk] x
  let sB := sA.setReg "b" .bf16 [bn,bk] y
  let v := accumulated x y acc
  let out := sB.setReg "accumulator" .real [bm,bn] v
  have first : stepStmt (readA bm bk) s = some sA := stepStmt_assign_eq_some (name := "a")
    (descriptor_read s a "a_desc" "offs_am" ab m k bm bk row key ha hr hk)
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
  · rw [source_math,Segment.ofStmts_run_view,ran]; rfl
  · rw [DistState.view_setView_after_stepStmts (c := cta) rfl σ _ ran]
    exact BlockState.setReg_same _ _ _ _ _
  · intro i j ar br old av bv ov
    have dot_ := tile_dot_data bm bk bn ⟨x.data⟩ ⟨fun z => y.data (z.2.1,z.1,PUnit.unit)⟩
          i j ar br av bv
    change WithBot.realAdd _ _ = _
    erw [dot_,ov]
    simp [WithBot.realAdd,add_comm]

#axiomsClean read_and_contract

end VeriTile.Bench.T08.ProducerMath
