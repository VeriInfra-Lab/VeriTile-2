import bench.dist.tutorials.T07.Proofs.GroupedIndex
import VeriTile.Triton.Float.SignedCast
import bench.dist.tutorials.T07.Proofs.Concurrent
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Logic.Equiv.Fin.Rotate
import VeriTile.Triton.Semantics.Integer

/-! The pinned original and repaired K17 row-swizzle and contributor interval.
The signed evaluator executes the source statements on the scalar register
view immediately after grouped tile selection. -/
namespace VeriTile.Bench.T07.Geometry

/-- Shared multi-node geometry for K17 and the K19 proof in #165. K19's host
asserts `M_per_rank % BLOCK_SIZE_M == 0`. The rank grid consists of whole nodes. -/
def Aligned (world localSize rows block : Nat) : Prop :=
  block ∣ rows ∧ localSize ∣ world

/-- The domain selected by the owner in ch (a). Single-node shapes allow
partial rank tiles. On multiple nodes both decomposition dimensions divide. -/
def Supported (world localSize rows block : Nat) : Prop :=
  world = localSize ∨ Aligned world localSize rows block

def cdiv (a b : Nat) := (a+b-1)/b

/-- Integer geometry accepted by the two preflight checks in the repaired
host, restricted to the natural-number inputs of the K17 source model. -/
def hostAccepts (world localSize rows block rank : Nat) : Bool := decide
  (rank < world ∧ 0 < localSize ∧ 0 < rows ∧ 0 < block ∧
    ¬ (world ≠ localSize ∧ (world % localSize ≠ 0 ∨ rows % block ≠ 0)))

theorem hostAccepts_iff (world localSize rows block rank : Nat) :
    hostAccepts world localSize rows block rank = Bool.true ↔
      rank < world ∧ 0 < localSize ∧ 0 < rows ∧ 0 < block ∧ Supported world localSize rows block := by
  by_cases h : world = localSize <;>
    simp [hostAccepts, Supported, Aligned, Nat.dvd_iff_mod_eq_zero, h, and_comm]

/-- Row ID computed by the swizzle, before multiplying by BLOCK_SIZE_M. -/
def swizzle (world localSize rows block rank tile : Nat) : Nat :=
  let perRank := cdiv rows block
  let nodes := world/localSize
  if nodes = 1 then
    (tile + (rank % world)*perRank) % cdiv (world*rows) block
  else
    let owner := tile/perRank
    let node := (owner/localSize + rank/localSize) % nodes
    let lane := (owner%localSize + rank) % localSize
    (node*localSize + lane)*perRank + tile%perRank

private theorem positive_cdiv {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < cdiv a b := by
  change 1 ≤ (a+b-1)/b
  rw [Nat.le_div_iff_mul_le hb,one_mul]
  omega
private theorem cdiv_dvd {a b : Nat} (hb : 0 < b) (h : b ∣ a) : cdiv a b = a / b := by
  obtain ⟨q,rfl⟩ := h
  have eq : b*q+b-1 = (b-1)+b*q := by omega
  rw [cdiv,eq,Nat.add_mul_div_left _ _ hb,Nat.mul_div_cancel_left _ hb,
    Nat.div_eq_of_lt (by omega : b-1<b),Nat.zero_add]

private def rotate (n k : Nat) (hn : 0<n) := finCycle (⟨k%n,Nat.mod_lt k hn⟩ : Fin n)
private theorem rotate_val (x : Fin n) (shift : Nat) (hn : 0<n) :
    (rotate n shift hn x).val = (x.val + shift)%n := Nat.add_mod_mod _ _ _

private def tiled (nodes localSize perRank rank : Nat) (hn : 0<nodes) (hl : 0<localSize) :
    Equiv.Perm (Fin ((nodes*localSize)*perRank)) :=
  let ownerPerm : Equiv.Perm (Fin (nodes*localSize)) :=
    (finProdFinEquiv.symm.trans ((rotate nodes (rank/localSize) hn).prodCongr
      (rotate localSize rank hl))).trans finProdFinEquiv
  (finProdFinEquiv.symm.trans (ownerPerm.prodCongr (Equiv.refl (Fin perRank)))).trans finProdFinEquiv

private theorem tiled_val (nodes localSize perRank rank : Nat) (hn hl) (tile) :
    (tiled nodes localSize perRank rank hn hl tile).val =
    (((tile.val/perRank/localSize + rank/localSize) % nodes)*localSize
      + (tile.val/perRank%localSize + rank) % localSize)*perRank + tile.val%perRank := by
  change tile.val%perRank+perRank*(((tile.val/perRank%localSize+rank%localSize)%localSize) +
    localSize*((tile.val/perRank/localSize+(rank/localSize)%nodes)%nodes)) = _
  simp only [Nat.add_mod_mod]
  ac_rfl

/-- Every preselected physical row tile has one output tile and every output
tile has one preimage. This quantifies over actual tile counts, including a
short last tile on a single node. -/
theorem swizzle_permutation {world localSize rows block : Nat} (domain : Supported world localSize rows block)
    (hw : 0<world) (hl : 0<localSize) (hr : 0<rows) (hb : 0<block) (rank : Fin world) :
    ∃ perm : Equiv.Perm (Fin (cdiv (world*rows) block)),
      ∀ tile, (perm tile).val = swizzle world localSize rows block rank.val tile.val := by
  by_cases single : world/localSize = 1
  · exact ⟨rotate _ ((rank.val % world)*cdiv rows block) (positive_cdiv (Nat.mul_pos hw hr) hb),
      fun tile => by simpa [swizzle,single] using rotate_val tile ((rank.val%world)*cdiv rows block) _⟩
  · obtain ⟨aligned,complete⟩ : block ∣ rows ∧ localSize ∣ world := by
      rcases domain with h | h
      · subst world; exact False.elim (single (Nat.div_self hl))
      · exact h
    have nn : 0 < world / localSize := Nat.div_pos (Nat.le_of_dvd hw complete) hl
    have count : cdiv (world*rows) block = (world/localSize*localSize)*cdiv rows block := by
      rw [Nat.div_mul_cancel complete,cdiv_dvd hb (dvd_mul_of_dvd_right aligned _),
        Nat.mul_div_assoc _ aligned,cdiv_dvd hb aligned]
    let across := tiled _ _ (cdiv rows block) rank.val nn hl
    refine ⟨((finCongr count).trans across).trans (finCongr count).symm,fun tile => ?_⟩
    simpa only [swizzle,single,ite_false] using tiled_val _ _ _ _ nn hl (finCongr count tile)

private theorem starts_inside {height block t : Nat} (hb : 0<block) (ht : t < cdiv height block) :
    t*block < height := by
  have h := (Nat.le_div_iff_mul_le hb).mp (show t+1 ≤ (height+block-1)/block from ht)
  rw [Nat.add_mul,one_mul] at h
  omega

/-- Every populated lane waits for its producing rank. The clipped interval
is nonempty and its last flag lies inside the allocation. -/
theorem wait_coverage {world localSize rows block : Nat}
    (domain : Supported world localSize rows block)
    (hw : 0<world) (hl : 0<localSize) (hr : 0<rows) (hb : 0<block) (rank : Fin world)
    (tile : Fin (cdiv (world*rows) block)) :
    let off := swizzle world localSize rows block rank tile * block
    let last := min (off+block) (world*rows) - 1
    off < world*rows ∧ off/rows ≤ last/rows ∧ last/rows < world ∧
      ∀ x, off ≤ x → x < off+block → x < world*rows → off/rows ≤ x/rows ∧ x/rows ≤ last/rows := by
  obtain ⟨p,hp⟩ := swizzle_permutation domain hw hl hr hb rank
  rw [← hp tile]
  dsimp only
  let off := (p tile).val*block
  have inside : off < world*rows := starts_inside hb (p tile).isLt
  have nonempty : off < min (off+block) (world*rows) := lt_min (by omega) inside
  have hlast := Nat.min_le_right (off+block) (world*rows)
  refine ⟨inside,Nat.div_le_div_right (by omega), (Nat.div_lt_iff_lt_mul hr).mpr (by omega),?_⟩
  intro x left right bound
  exact ⟨Nat.div_le_div_right left,Nat.div_le_div_right (by have := lt_min right bound; omega)⟩
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section
set_option maxRecDepth 32000
set_option maxHeartbeats 2000000
def selectedCode (body : Body) : List Stmt := match body.nodes with
  | [.code _,.loop _ _ [.code _,.branch _ (.code code :: _) [],.code _]] => code
  | _ => []
def sourceBody (fixed : Bool) (M N K r w bm bn bk group sms v l : Nat) (fit : sms < 2^31) :=
  (if fixed then repairedConsumer else originalConsumer) "A" "B" "C" "ready" "comm"
     M N K r w bm bn bk group sms v l fit
def rowEntry (w l rank t : Nat) (ntiles perRank : Nat) : BlockState :=
  let put (s : BlockState) (name : RegName) (v : Nat) := s.setReg name .int [] (Tile.scalar (v:Int))
  (default : BlockState).setReg "nnodes" .nat [] (Tile.scalar (w/l)) |> (fun s => s.setReg "node_id" .nat [] (Tile.scalar (rank/l)))
    |> (fun s => put s "pid_ms_per_rank" perRank) |> (fun s => put s "num_pid_m" ntiles)
    |> (fun s => put s "pid_m" t)
private abbrev vr (s : RegName) := Op.ref .int [] s
private abbrev ni (x : Nat) := Op.castNatToInt (Op.constNat x)
private abbrev addi (x y : Op .int []) := Op.add .int .nil x y
private abbrev subi (x y : Op .int []) := Op.sub .int .nil x y
private abbrev muli (x y : Op .int []) := Op.mul .int .nil x y
-- The ported frontend checks every non-literal divisor for zero.
private abbrev nz (y : Op .int []) := Op.intRequire (.ne .int .nil y (.constInt 0)) y
private abbrev divi (x y : Op .int []) := Op.truncDiv .nil x (nz y)
private abbrev modi (x y : Op .int []) := Op.truncMod .nil x (nz y)
private abbrev seti (s : RegName) (x : Op .int []) := Stmt.assign .int [] s x
private def oneOps (r w : Nat) : List Stmt :=
  [.assign .int [] "alpha" (.constInt 0),.assign .int [] "beta" (.constInt 0),
   seti "pid_m" (modi (addi (vr "pid_m") (muli (.castNatToInt (.mod .nat .nil (.constNat r) (.constNat w))) (vr "pid_ms_per_rank"))) (vr "num_pid_m"))]
private def manyOps (r l : Nat) : List Stmt :=
  [seti "m_rank" (divi (vr "pid_m") (vr "pid_ms_per_rank")),
   seti "pid_m_intra_rank" (subi (vr "pid_m") (muli (vr "m_rank") (vr "pid_ms_per_rank"))),
   seti "m_node_id" (divi (vr "m_rank") (ni l)), seti "m_local_rank" (modi (vr "m_rank") (ni l)),
   seti "swizzle_m_node_id" (modi (addi (vr "m_node_id") (.castNatToInt (.ref .nat [] "node_id"))) (.castNatToInt (.ref .nat [] "nnodes"))),
   seti "swizzle_m_local_rank" (modi (addi (vr "m_local_rank") (ni r)) (ni l)),
   seti "swizzle_m_rank" (addi (muli (vr "swizzle_m_node_id") (ni l)) (vr "swizzle_m_local_rank")),
   seti "pid_m" (addi (muli (vr "swizzle_m_rank") (vr "pid_ms_per_rank")) (vr "pid_m_intra_rank"))]
private abbrev slot (s : BlockState) (key : RegName) (x : Int) := s.setReg key .int [] (Tile.scalar x)
private theorem eval_nz (y : Op .int []) (s) (b : Nat)
    (hy : evalOp y s = some (Tile.scalar (b:Int))) (hb : 0 < b) :
    evalOp (nz y) s = some (Tile.scalar (b:Int)) := by
  have hne : b ≠ 0 := by omega
  simp [-Tile.scalar_eta, nz, evalOp, hy, ComparableDType.ne, TileShape.allIndices, Tile.scalar, Tile.cop,
    Broadcast.leftIndex, Broadcast.rightIndex, hne]
private theorem eval_divi (x y : Op .int []) (s) (a b : Nat)
    (hx : evalOp x s = some (Tile.scalar (a:Int))) (hy : evalOp y s = some (Tile.scalar (b:Int)))
    (hb : 0 < b) :
    evalOp (divi x y) s = some (Tile.scalar ((a/b:Nat):Int)) := by
  rw [eval_truncDiv_of_eq _ _ _ _ _ _ hx (eval_nz _ _ _ hy hb)]
  congr 1
private theorem eval_modi (x y : Op .int []) (s) (a b : Nat)
    (hx : evalOp x s = some (Tile.scalar (a:Int))) (hy : evalOp y s = some (Tile.scalar (b:Int)))
    (hb : 0 < b) :
    evalOp (modi x y) s = some (Tile.scalar ((a%b:Nat):Int)) := by
  rw [eval_truncMod_of_eq _ _ _ _ _ _ hx (eval_nz _ _ _ hy hb)]
  congr 1
private theorem eval_addi (x y : Op .int []) (s) (a b : Nat)
    (hx : evalOp x s = some (Tile.scalar (a:Int))) (hy : evalOp y s = some (Tile.scalar (b:Int))) :
    evalOp (addi x y) s = some (Tile.scalar ((a+b:Nat):Int)) := by simp only [addi,evalOp,hx,hy,bind,Option.bind_some,Tile.bop,Tile.scalar,NumericDType.add,Int.natCast_add]
private theorem eval_muli (x y : Op .int []) (s) (a b : Nat)
    (hx : evalOp x s = some (Tile.scalar (a:Int))) (hy : evalOp y s = some (Tile.scalar (b:Int))) :
    evalOp (muli x y) s = some (Tile.scalar ((a*b:Nat):Int)) := by simp only [muli,evalOp,hx,hy,bind,Option.bind_some,Tile.bop,Tile.scalar,NumericDType.mul,Int.natCast_mul]
private theorem eval_remi (x y z : Op .int []) (s) (a b : Nat)
    (hx : evalOp x s = some (Tile.scalar (a:Int))) (hy : evalOp y s = some (Tile.scalar ((a/b:Nat):Int))) (hz : evalOp z s = some (Tile.scalar (b:Int))) :
    evalOp (subi x (muli y z)) s = some (Tile.scalar ((a%b:Nat):Int)) := by
  simp only [subi,muli,evalOp,hx,hy,hz,bind,Option.bind_some,Tile.bop,Tile.scalar,NumericDType.sub,NumericDType.mul,Int.natCast_ediv,Int.natCast_emod,Int.emod_def,Int.mul_comm]
private theorem nat_step (s : BlockState) (name : RegName) (x : Op .int []) (k : Nat)
    (h : evalOp x s = some (Tile.scalar (k:Int))) :
    stepStmt (seti name x) s = some (slot s name k) := by simp [seti,stepStmt,h]

private def result (xs : List Stmt) (s : BlockState) : Option Int := do
  let final ← stepStmts xs s
  let pid ← final.regs .int [] "pid_m"
  pure (pid.data PUnit.unit)
private theorem next (st : Stmt) (rest : List Stmt) (s t : BlockState) (out : Option Int)
    (h : stepStmt st s = some t) (tail : result rest t = out) : result (st::rest) s = out := by
  simpa only [result,stepStmts,h] using tail
-- The ported frontend types the Python integer literals alpha = beta = 0 as int.
private theorem int_step (s : BlockState) (name : RegName) :
    stepStmt (.assign .int [] name (.constInt 0)) s = some (s.setReg name .int [] (Tile.scalar 0)) := by simp only [stepStmt,evalOp,bind,Option.bind_some]
private theorem literal (s : BlockState) (n : Nat) : evalOp (ni n) s = some (Tile.scalar (n:Int)) := by
  simp only [ni,evalOp,bind,Option.bind_some,Tile.scalar,Int.ofNat_eq_natCast]
private theorem rank_mod (s : BlockState) (r w : Nat) : evalOp (Op.castNatToInt (Op.mod .nat .nil (.constNat r) (.constNat w))) s = some (Tile.scalar (↑(r%w):Int)) := by
  simp only [evalOp,bind,Option.bind_some,Tile.bop,Tile.scalar,IntegralDType.mod,Int.ofNat_eq_natCast]
private theorem one_result (r w l tile per total : Nat) (htot : 0 < total) :
    result (oneOps r w) (rowEntry w l r tile total per) = some (↑((tile+(r%w)*per)%total) : Int) := by
  apply next _ _ _ _ _ (int_step _ _)
  apply next _ _ _ _ _ (int_step _ _)
  apply next _ _ _ _ _ (nat_step _ _ _ _ (eval_modi _ _ _ (tile+r%w*per) total (eval_addi _ _ _ tile (r%w*per) (by rfl')
    (eval_muli _ _ _ (r%w) per (rank_mod _ _ _) (by rfl'))) (by rfl') htot))
  simp only [result,stepStmts,BlockState.setReg_same,slot,bind,Option.bind_some,Tile.scalar,pure]
private theorem many_result (r w l tile per total : Nat) (hper : 0 < per) (hl : 0 < l) (hn : 0 < w/l) :
    result (manyOps r l) (rowEntry w l r tile total per) =
      some (↑((((tile/per/l + r/l)%(w/l)*l + (tile/per%l+r)%l)*per + tile%per) : Nat) : Int) := by
  let own := tile/per
  let node := (own/l + r/l)%(w/l)
  let lane := (own%l + r)%l
  apply next _ _ _ _ _ (nat_step _ _ _ _ (eval_divi _ _ _ tile per (by rfl') (by rfl') hper))
  apply next _ _ _ _ _ (nat_step _ _ _ _ (eval_remi _ _ _ _ tile per (by rfl') (by rfl') (by rfl')))
  apply next _ _ _ _ _ (nat_step _ _ _ _ (eval_divi _ _ _ own l (by rfl') (literal _ _) hl))
  apply next _ _ _ _ _ (nat_step _ _ _ _ (eval_modi _ _ _ own l (by rfl') (literal _ _) hl))
  apply next _ _ _ _ _ (nat_step _ _ _ _ (eval_modi _ _ _ (own/l+r/l) (w/l) (eval_addi _ _ _ (own/l) (r/l) (by rfl') (by rfl')) (by rfl') hn))
  apply next _ _ _ _ _ (nat_step _ _ _ _ (eval_modi _ _ _ (own%l+r) l (eval_addi _ _ _ (own%l) r (by rfl') (literal _ _)) (literal _ _) hl))
  apply next _ _ _ _ _ (nat_step _ _ _ _ (eval_addi _ _ _ (node*l) lane (eval_muli _ _ _ node l (by rfl') (literal _ _)) (by rfl')))
  apply next _ _ _ _ _ (nat_step _ _ _ _ (eval_addi _ _ _ ((node*l+lane)*per) (tile%per) (eval_muli _ _ _ (node*l+lane) per (by rfl') (by rfl')) (by rfl')))
  simp only [result,stepStmts,BlockState.setReg_same,slot,bind,Option.bind_some,Tile.scalar,pure,own,node,lane]
/-- Execute the row-swizzle statement at its source index in K17's `ki == 0`
branch. The input registers represent the row tile chosen by grouped indexing. -/
def sourceSwizzle (body : Body) (s : BlockState) : Option Int := do
  let stmt ← (selectedCode body)[6]?
  let t ← stepStmt stmt s
  let row ← t.regs .int [] "pid_m"
  return row.data PUnit.unit
private theorem source_branch (fixed : Bool) (M N K r w bm bn bk group sms v l tile per total : Nat) (fit) :
  let body := sourceBody fixed M N K r w bm bn bk group sms v l fit
  let entry := rowEntry w l r tile total per
  sourceSwizzle body entry = result (if w/l=1 then oneOps r w else manyOps r l) entry := by
  let body := sourceBody fixed M N K r w bm bn bk group sms v l fit
  let entry := rowEntry w l r tile total per
  let cond : Op .bool [] := .eq .nat .nil (.ref .nat [] "nnodes") (.constNat 1)
  have guard : (selectedCode body)[6]? = some (.ifThenElse cond (oneOps r w) (manyOps r l)) := by
    cases fixed <;> rfl
  have ready : evalOp cond entry = some (Tile.scalar (decide (w/l=1)))  := by rfl'
  change sourceSwizzle body entry = _
  simp only [sourceSwizzle,guard,stepStmt,ready,bind,Option.bind_some,Tile.scalar,decide_eq_true_eq]
  split <;> rfl
/-- Source scalar result before restricting to geometries where it permutes
all physical rows. This also evaluates out-of-domain selections. -/
theorem source_row (fixed : Bool) (w l rows bm r N K bn bk group sms value tile : Nat)
    (fit : sms < 2^31) (hl : 0 < l := by omega) (hlw : l ≤ w := by omega) (hr : 0 < rows := by omega)
    (hb : 0 < bm := by omega) :
    sourceSwizzle (sourceBody fixed (w*rows) N K r w bm bn bk group sms value l fit)
        (rowEntry w l r tile (cdiv (w*rows) bm) (cdiv rows bm)) = some (swizzle w l rows bm r tile : Int) := by
  -- The divisor checks pass: tile counts, the node size and the node count are positive.
  have hpos : ∀ a, 0 < a → 0 < cdiv a bm := fun a ha => by
    unfold cdiv; exact Nat.div_pos (by omega) hb
  have htot := hpos (w*rows) (Nat.mul_pos (by omega) hr)
  have hn : 0 < w/l := Nat.div_pos hlw hl
  rw [source_branch]
  split <;> rename_i h
  · simpa [swizzle,h] using one_result r w l tile (cdiv rows bm) (cdiv (w*rows) bm) htot
  · simpa [swizzle,h] using many_result r w l tile (cdiv rows bm) (cdiv (w*rows) bm) (hpos rows hr) hl hn

/-- The unmodified and repaired K17 both execute this bijective row-tile
selection. The entry is the signed scalar register view at the swizzle, after
grouped indexing. It leaves arbitrary GEMM arithmetic and K18 publication
outside this geometry theorem. -/
theorem source_permutation (fixed : Bool) {w l rows bm : Nat} (domain : Supported w l rows bm)
    (hw : 0<w) (hl : 0<l) (hr : 0<rows) (hb : 0<bm) (r : Fin w)
    (N K bn bk group sms value : Nat) (fit : sms < 2^31) :
    let body := sourceBody fixed (w*rows) N K r w bm bn bk group sms value l fit
    ∃ perm : Equiv.Perm (Fin (cdiv (w*rows) bm)), ∀ tile : Fin (cdiv (w*rows) bm),
      sourceSwizzle body (rowEntry w l r tile (cdiv (w*rows) bm) (cdiv rows bm)) = some (↑(perm tile).val : Int) ∧
      (perm tile).val = swizzle w l rows bm r tile := by
  obtain ⟨p,hp⟩ := swizzle_permutation domain hw hl hr hb r
  refine ⟨p,fun tile => ⟨?_,hp tile⟩⟩
  rw [hp]
  have hlw : l ≤ w := by
    rcases domain with e | ⟨_, d⟩
    · omega
    · exact Nat.le_of_dvd hw d
  exact source_row fixed w l rows bm r N K bn bk group sms value tile fit hl hlw hr hb

private abbrev smallest (x y : Op .int []) := Op.where (.lt .int .nil x y) x y
private def intervalOps (bm bn : Nat) :=
  [seti "offs_am" (muli (vr "pid_m") (ni bm)),seti "offs_bn" (muli (vr "pid_n") (ni bn)),
   seti "rank_beg" (divi (vr "offs_am") (vr "M_per_rank")),
   seti "rank_end" (divi (subi (smallest (addi (vr "offs_am") (ni bm)) (vr "M")) (.constInt 1)) (vr "M_per_rank"))]
private theorem eval_last (x y : Op .int []) (s) (a b : Nat) (positive : 0<min a b)
    (hx : evalOp x s = some (Tile.scalar (a:Int))) (hy : evalOp y s = some (Tile.scalar (b:Int))) :
    evalOp (subi (smallest x y) (.constInt 1)) s = some (Tile.scalar (↑(min a b-1):Int)) := by
  simp only [subi,smallest,evalOp,hx,hy,bind,Option.bind_some,Tile.scalar,Tile.select,Tile.cop,Tile.bop,
    ComparableDType.lt,NumericDType.sub]
  by_cases h : a<b
  · have hm := min_eq_left (Nat.le_of_lt h)
    have : 1≤a := by omega
    simp [hm,Int.natCast_sub this,h]
  · have hm := min_eq_right (Nat.le_of_not_gt h)
    have : 1≤b := by omega
    simp [hm,Int.natCast_sub this,h]
/-- Registers needed by the four interval statements once the swizzle has
selected its row. `row` and `col` are tile ordinals; `rows` is M_per_rank. -/
def intervalEntry (w rows row col : Nat) : BlockState :=
  slot (slot (slot (slot default "M" (↑(w*rows : Nat):Int)) "M_per_rank" rows) "pid_m" row) "pid_n" col
private def limits (ss : List Stmt) (s : BlockState) : Option (Int × Int × Int) := do
  let t ← stepStmts ss s
  let reg (key : RegName) := (t.regs .int [] key).map (·.data PUnit.unit)
  return (← reg "offs_am", ← reg "rank_beg", ← reg "rank_end")
/-- Execute the four following signed source assignments, including `rank_end`
from the minimum of the physical tile end and M. -/
def sourceInterval (body : Body) (s : BlockState) := limits (((selectedCode body).drop 7).take 4) s
private theorem interval_next (st : Stmt) (ss : List Stmt) (s t : BlockState) (out)
    (h : stepStmt st s = some t) (tail : limits ss t = out) : limits (st::ss) s = out := by
  simpa only [limits,stepStmts,h] using tail
theorem interval_from_source (fixed : Bool) (w l rows bm r N K bn bk group sms value row col : Nat)
    (fit : sms<2^31) (live : 0 < min (row*bm+bm) (w*rows)) (hr : 0 < rows := by omega) :
    sourceInterval (sourceBody fixed (w*rows) N K r w bm bn bk group sms value l fit) (intervalEntry w rows row col) =
      some (↑(row*bm),↑(row*bm/rows),↑((min (row*bm+bm) (w*rows)-1)/rows)) := by
  let body := sourceBody fixed (w*rows) N K r w bm bn bk group sms value l fit
  have actual : (((selectedCode body).drop 7).take 4) = intervalOps bm bn := by cases fixed <;> rfl
  change limits _ _ = _
  rw [actual]
  apply interval_next _ _ _ _ _ (nat_step _ _ _ _ (eval_muli _ _ _ row bm (by rfl') (literal _ _)))
  apply interval_next _ _ _ _ _ (nat_step _ _ _ _ (eval_muli _ _ _ col bn (by rfl') (literal _ _)))
  apply interval_next _ _ _ _ _ (nat_step _ _ _ _ (eval_divi _ _ _ (row*bm) rows (by rfl') (by rfl') hr))
  apply interval_next _ _ _ _ _ (nat_step _ _ _ _ (eval_divi _ _ _ _ rows (eval_last _ _ _ (row*bm+bm) (w*rows) live
    (eval_addi _ _ _ (row*bm) bm (by rfl') (literal _ _)) (by rfl')) (by rfl') hr))
  simp only [limits,stepStmts,slot,BlockState.setReg_same,bind,Option.bind_some,Option.map_some,Tile.scalar,pure]
  rfl'

/-- At every supported geometry, the selected row is a permutation of all
physical row tiles. Executing the next source assignments gives a nonempty,
in-bounds ready-word interval containing the owner of every active row.
The column ordinal is unchanged by the swizzle. -/
theorem source_wait_coverage (fixed : Bool) {w l rows bm : Nat} (domain : Supported w l rows bm)
    (hw : 0<w) (hl : 0<l) (hr : 0<rows) (hb : 0<bm) (r : Fin w)
    (N K bn bk group sms value col : Nat) (fit : sms < 2^31) :
    let body := sourceBody fixed (w*rows) N K r w bm bn bk group sms value l fit
    ∃ perm : Equiv.Perm (Fin (cdiv (w*rows) bm)), ∀ tile : Fin (cdiv (w*rows) bm),
      let row := (perm tile).val
      let off := row*bm
      let last := min (off+bm) (w*rows)-1
      sourceSwizzle body (rowEntry w l r tile (cdiv (w*rows) bm) (cdiv rows bm)) = some (row:Int) ∧
      sourceInterval body (intervalEntry w rows row col) = some (↑off,↑(off/rows),↑(last/rows)) ∧
      off < w*rows ∧ off/rows ≤ last/rows ∧ last/rows < w ∧
      ∀ x, off ≤ x → x < off+bm → x < w*rows → off/rows ≤ x/rows ∧ x/rows ≤ last/rows := by
  obtain ⟨p,hp⟩ := source_permutation fixed domain hw hl hr hb r N K bn bk group sms value fit
  refine ⟨p,fun tile => ?_⟩
  obtain ⟨cut,ord⟩ := hp tile
  have geo := wait_coverage domain hw hl hr hb r tile
  rw [← ord] at geo
  dsimp only at geo ⊢
  exact ⟨cut,interval_from_source fixed w l rows bm r N K bn bk group sms value (p tile) col fit
    (lt_min (by omega) (Nat.mul_pos hw hr)) hr,geo⟩

/-- Every geometry admitted by the repaired host inherits K17's signed
row permutation and complete contributor interval from the selected tile
registers. The kernel's int32 SM-budget bound is a separate launch premise. -/
theorem accepted_wait_coverage {w l rows bm rank : Nat} (accepts : hostAccepts w l rows bm rank = Bool.true)
    (N K bn bk group sms value col : Nat) (fit : sms < 2^31) :
    let body := sourceBody Bool.true (w*rows) N K rank w bm bn bk group sms value l fit
    ∃ perm : Equiv.Perm (Fin (cdiv (w*rows) bm)), ∀ tile : Fin (cdiv (w*rows) bm),
      let row := (perm tile).val
      let off := row*bm
      let last := min (off+bm) (w*rows)-1
      sourceSwizzle body (rowEntry w l rank tile (cdiv (w*rows) bm) (cdiv rows bm)) = some (row:Int) ∧
      sourceInterval body (intervalEntry w rows row col) = some (↑off,↑(off/rows),↑(last/rows)) ∧
      off < w*rows ∧ off/rows ≤ last/rows ∧ last/rows < w ∧
      ∀ x, off ≤ x → x < off+bm → x < w*rows → off/rows ≤ x/rows ∧ x/rows ≤ last/rows := by
  obtain ⟨rank_ok, local_pos, rows_pos, block_pos, domain⟩ := (hostAccepts_iff ..).mp accepts
  exact source_wait_coverage Bool.true domain (by omega) local_pos rows_pos block_pos
    ⟨rank, rank_ok⟩ N K bn bk group sms value col fit


/-- The register view before advancing the K17 persistent tile ID. On the
first turn the previous ID can be negative. -/
def groupedEntry (rows cols group sms tile : Nat) : BlockState :=
  slot (slot (slot default "num_pid_m" rows) "num_pid_in_group" (↑(group * cols : Nat)))
    "tile_id" ((tile : Int) - sms)

private theorem increment_word (rows cols group sms tile : Nat) :
    evalOp (Op.intToSigned 32 (addi (vr "tile_id") (.constInt sms))) (groupedEntry rows cols group sms tile) =
      some (Tile.scalar ((BitVec.ofInt 32 (tile:Int)).toInt)) := by
  let s := groupedEntry rows cols group sms tile
  have prev : evalOp (vr "tile_id") s = some (Tile.scalar ((tile:Int) - (sms:Int))) := by rfl'
  have inc : evalOp (addi (vr "tile_id") (.constInt sms)) s = some (Tile.scalar (tile:Int)) := by
    simp only [addi,evalOp,prev,bind,Option.bind_some,Tile.bop,Tile.scalar,NumericDType.add,Int.sub_add_cancel]
  rw [eval_intToSigned,inc]
  rfl

/-- Execute the signed tile-ID increment at the first instruction in the
source branch. Its input register contains the previous round's signed ID. -/
def nextTileId (body : Body) (s : BlockState) : Option Int := do
  let op ← (selectedCode body).head?
  let out ← stepStmt op s
  let x ← out.regs .int [] "tile_id"
  return x.data PUnit.unit

theorem signed_turn (fixed : Bool) (w l m bm r N K bn bk group sms value rows cols tile : Nat)
    (fit : sms < 2^31) :
    nextTileId (sourceBody fixed m N K r w bm bn bk group sms value l fit)
      (groupedEntry rows cols group sms tile) = some ((BitVec.ofInt 32 (tile:Int)).toInt) := by
  let s := groupedEntry rows cols group sms tile
  let op := Op.intToSigned 32 (addi (vr "tile_id") (.constInt sms))
  have quoted : (selectedCode (sourceBody fixed m N K r w bm bn bk group sms value l fit)).head? =
      some (seti "tile_id" op) := by cases fixed <;> rfl
  have val : evalOp op s = some (Tile.scalar ((BitVec.ofInt 32 (tile:Int)).toInt)) :=
    increment_word rows cols group sms tile
  change nextTileId _ s = _
  unfold nextTileId
  rw [quoted]
  simp only [seti,stepStmt,val,bind,Option.bind_some,BlockState.setReg_same,pure,Tile.scalar]

private def groupedOps (group sms : Nat) : List Stmt :=
  [seti "tile_id" (Op.intToSigned 32 (addi (vr "tile_id") (.constInt sms))),
   seti "group_id" (divi (vr "tile_id") (vr "num_pid_in_group")),
   seti "first_pid_m" (muli (vr "group_id") (ni group)),
   seti "group_size_m" (smallest (subi (vr "num_pid_m") (vr "first_pid_m")) (ni group)),
   seti "pid_m" (addi (vr "first_pid_m") (modi (vr "tile_id") (vr "group_size_m"))),
   seti "pid_n" (divi (modi (vr "tile_id") (vr "num_pid_in_group")) (vr "group_size_m"))]

private def groupedPair (ss : List Stmt) (s : BlockState) : Option (Int × Int) := do
  let out ← stepStmts ss s
  let row ← out.regs .int [] "pid_m"
  let col ← out.regs .int [] "pid_n"
  return (row.data PUnit.unit,col.data PUnit.unit)

/-- Run all six assignments from the tile-ID increment up to the row swizzle. -/
def sourceGrouped (body : Body) := groupedPair ((selectedCode body).take 6)

private theorem grouped_next (stmt : Stmt) (ss : List Stmt) (s t : BlockState) (out)
    (h : stepStmt stmt s = some t) (tail : groupedPair ss t = out) :
    groupedPair (stmt::ss) s = out := by simpa only [groupedPair,stepStmts,h] using tail

theorem grouped_from_source (fixed : Bool) (w l m bm r N K bn bk group sms value rows cols tile : Nat)
    (fit : sms < 2^31) (indexFits : tile < 2^31) (hc : 0 < cols) (hg : 0 < group)
    (valid : tile < rows * cols) :
    let pair := Grouped.coords rows cols group tile
    sourceGrouped (sourceBody fixed m N K r w bm bn bk group sms value l fit)
      (groupedEntry rows cols group sms tile) = some ((pair.1:Int),(pair.2:Int)) := by
  let body := sourceBody fixed m N K r w bm bn bk group sms value l fit
  have quoted : (selectedCode body).take 6 = groupedOps group sms := by cases fixed <;> rfl
  let span := group*cols
  let first := Grouped.firstRow cols group tile
  let size := Grouped.height rows cols group tile
  have inside := (Grouped.bounds hc hg valid).1
  have sizePos : 0 < size := (Grouped.bounds hc hg valid).2.1
  have spanPos : 0 < span := Nat.mul_pos hg hc
  let s := groupedEntry rows cols group sms tile
  let t := slot s "tile_id" tile
  let u := slot t "group_id" (↑(tile / span : Nat))
  let v := slot u "first_pid_m" first
  have narrow : evalOp (Op.intToSigned 32 (addi (vr "tile_id") (.constInt sms))) s =
      some (Tile.scalar (tile:Int)) := by
    rw [show s = groupedEntry rows cols group sms tile from rfl,increment_word]
    congr 2
    apply BitVec.toInt_ofInt_eq_self (by decide) <;> norm_num
    omega
  have rem' : evalOp (subi (vr "num_pid_m") (vr "first_pid_m")) v = some (Tile.scalar ((rows-first:Nat):Int)) := by
    have h := Nat.le_of_lt inside
    rw [Int.natCast_sub h]
    rfl'
  have smallest' : evalOp (smallest (subi (vr "num_pid_m") (vr "first_pid_m")) (ni group)) v =
      some (Tile.scalar (size:Int)) := by
    simp only [smallest,evalOp,rem',literal,bind,Option.bind_some,Tile.scalar,Tile.select,Tile.cop,
      ComparableDType.lt]
    apply congrArg some
    apply Tile.ext
    intro i
    change (if decide (((rows-first:Nat):Int) < (group:Int)) = Bool.true then ((rows-first:Nat):Int) else (group:Int)) =
      ((min (rows-first) group : Nat):Int)
    simp only [decide_eq_true_eq]
    split <;> rename_i h
    · rw [min_eq_left (by omega : rows-first ≤ group)]
    · rw [min_eq_right (by omega : group ≤ rows-first)]
  change groupedPair _ _ = _
  rw [quoted,groupedOps]
  apply grouped_next _ _ _ _ _ (nat_step s _ _ tile narrow)
  apply grouped_next _ _ _ _ _ (nat_step t _ _ _ (eval_divi _ _ _ tile span (by rfl') (by rfl') spanPos))
  apply grouped_next _ _ _ _ _ (nat_step u _ _ first (eval_muli _ _ _ (tile/span) group (by rfl') (literal _ _)))
  apply grouped_next _ _ _ _ _ (nat_step v _ _ size smallest')
  apply grouped_next _ _ _ _ _ (nat_step _ _ _ _ (eval_addi _ _ _ first (tile%size) (by rfl')
    (eval_modi _ _ _ tile size (by rfl') (by rfl') sizePos)))
  apply grouped_next _ _ _ _ _ (nat_step _ _ _ _ (eval_divi _ _ _ (tile%span) size
    (eval_modi _ _ _ tile span (by rfl') (by rfl') spanPos) (by rfl') sizePos))
  simp only [groupedPair,stepStmts,slot,BlockState.setReg_same,bind,Option.bind_some,pure]
  rfl'

/-- Over the repaired host's domain, the grouped source cut and the row-swizzle
cut compose to a bijection onto all output tile coordinates. The launch metadata
supplies a positive column grid/group. The tile count and hence every valid
zero-based tile ID must fit signed int32. -/
theorem accepted_grouped_tiles {w l rows bm rank : Nat} (accepts : hostAccepts w l rows bm rank = Bool.true)
    (N K bn bk group sms value : Nat) (fit : sms < 2^31)
    (hc : 0 < cdiv N bn) (hg : 0 < group) (countFits : cdiv (w*rows) bm * cdiv N bn < 2^31) :
    let nr := cdiv (w*rows) bm
    let nc := cdiv N bn
    let body := sourceBody Bool.true (w*rows) N K rank w bm bn bk group sms value l fit
    ∃ grid : Fin (nr*nc) ≃ Fin nr × Fin nc, ∀ t : Fin (nr*nc),
      ∃ pre : Fin nr,
        sourceGrouped body (groupedEntry nr nc group sms t) = some ((pre.val:Int),((grid t).2.val:Int)) ∧
        sourceSwizzle body (rowEntry w l rank pre nr (cdiv rows bm)) = some ((grid t).1.val:Int) := by
  obtain ⟨rankOk,hl,hr,hb,domain⟩ := (hostAccepts_iff ..).mp accepts
  obtain ⟨sw,hSw⟩ := source_permutation Bool.true domain (by omega) hl hr hb
    ⟨rank,rankOk⟩ N K bn bk group sms value fit
  obtain ⟨grid,arith⟩ := Grouped.permutation (rows := cdiv (w*rows) bm) hc hg
  refine ⟨grid.trans (sw.prodCongr (Equiv.refl _)),fun t => ⟨(grid t).1,?_,(hSw (grid t).1).1⟩⟩
  have src := grouped_from_source Bool.true w l (w*rows) bm rank N K bn bk group sms value
    (cdiv (w*rows) bm) (cdiv N bn) t.val fit (by have := t.isLt; omega) hc hg t.isLt
  rw [←arith t] at src
  exact src

/-- Natural-number geometry accepted by the repaired host, including cx after
it obtains the GEMM SM budget. The source launch fixes GROUP_SIZE_M to 8. -/
def launchAccepts (w l rows bm rank N K bn bk sms : Nat) : Bool :=
  let M := w * rows
  let tm := cdiv M bm
  let tn := cdiv N bn
  let tk := cdiv K bk
  hostAccepts w l rows bm rank && decide (0 < bn ∧ 0 < bk ∧ 0 < sms ∧
    max (max (M + bm) (N + bn)) (K + bk) ≤ 2^31 ∧
    max (max (tm * tn) (8 * tn)) (tk * cdiv (tm * tn) sms) < 2^31)

/-- Every guarded host geometry has the grouped-source permutation, including
an empty column grid. The SM budget has the source quotation’s signed width. -/
theorem accepted_launch_tiles {w l rows bm rank N K bn bk : Nat} {sms : Fin (2^31)}
    (accepts : launchAccepts w l rows bm rank N K bn bk sms = Bool.true)
    (value : Nat) :
    let nr := cdiv (w*rows) bm
    let nc := cdiv N bn
    let body := sourceBody Bool.true (w*rows) N K rank w bm bn bk 8 sms value l sms.isLt
    ∃ grid : Fin (nr*nc) ≃ Fin nr × Fin nc, ∀ t : Fin (nr*nc), ∃ pre : Fin nr,
      sourceGrouped body (groupedEntry nr nc 8 sms t) = some ((pre.val:Int),((grid t).2.val:Int)) ∧
      sourceSwizzle body (rowEntry w l rank pre nr (cdiv rows bm)) = some ((grid t).1.val:Int) := by
  simp only [launchAccepts, Bool.and_eq_true, decide_eq_true_eq, max_lt_iff] at accepts
  obtain ⟨shape, _, _, _, _, ⟨⟨count, _⟩, _⟩⟩ := accepts
  by_cases hc : 0 < cdiv N bn
  · exact accepted_grouped_tiles shape N K bn bk 8 sms value sms.isLt hc (by decide) count
  · have noCol (x : Fin (cdiv N bn)) : False := by have := x.isLt; omega
    have noTile (x : Fin (cdiv (w*rows) bm * cdiv N bn)) : False := by
      have h : cdiv N bn = 0 := by omega
      simpa [h] using x.isLt
    exact ⟨⟨fun x => (noTile x).elim, fun p => (noCol p.2).elim,
      fun x => (noTile x).elim, fun p => (noCol p.2).elim⟩, fun x => (noTile x).elim⟩

/-- Named host-domain shape restriction for single-node K17 swizzle int32 arithmetic.
It depends only on the launch shape `(w, rows, bm)` and is the weakest shape bound
ensuring every `rank < w` and `pid_m < cdiv (w * rows) bm` keeps the single-node
swizzle sum `pid_m + (rank % w) * cdiv rows bm` strictly below `2^31`. -/
def singleNodeSwizzleBound (w rows bm : Nat) : Prop :=
  cdiv (w * rows) bm + (w - 1) * cdiv rows bm ≤ 2^31

instance (w rows bm : Nat) : Decidable (singleNodeSwizzleBound w rows bm) :=
  inferInstanceAs (Decidable (_ ≤ _))

/-- Named host-domain shape restriction covering int32 arithmetic in both branches
of K17's row swizzle. Single-node launches require `singleNodeSwizzleBound`;
multi-node launches require `max (2 * (w / l)) (w + l) ≤ 2^31 + 1` (automatic
whenever `2 ≤ rows` under `launchAccepts`). -/
def swizzleShapeBound (w l rows bm : Nat) : Prop :=
  if w = l then singleNodeSwizzleBound w rows bm
  else max (2 * (w / l)) (w + l) ≤ 2^31 + 1

instance (w l rows bm : Nat) : Decidable (swizzleShapeBound w l rows bm) :=
  inferInstanceAs (Decidable (if w = l then singleNodeSwizzleBound w rows bm else max (2 * (w / l)) (w + l) ≤ 2^31 + 1))

/-- `singleNodeSwizzleBound` is equivalent to every single-node swizzle sum fitting
strictly below `2^31`, across all valid ranks and pre-swizzle row tiles. -/
theorem singleNodeSwizzleBound_iff {w rows bm : Nat} (hw : 0 < w) (hr : 0 < rows) (hb : 0 < bm) :
    singleNodeSwizzleBound w rows bm ↔
      ∀ rank < w, ∀ tile < cdiv (w * rows) bm, tile + (rank % w) * cdiv rows bm < 2^31 := by
  have hpos : 0 < cdiv (w * rows) bm := positive_cdiv (Nat.mul_pos hw hr) hb
  constructor
  · intro bound rank hrank tile htile
    have hmod : rank % w = rank := Nat.mod_eq_of_lt hrank
    have hmul : (rank % w) * cdiv rows bm ≤ (w - 1) * cdiv rows bm := by
      rw [hmod]
      exact Nat.mul_le_mul_right _ (by omega)
    unfold singleNodeSwizzleBound at bound
    omega
  · intro h
    have hmax := h (w - 1) (by omega) (cdiv (w * rows) bm - 1) (by omega)
    have hmod : (w - 1) % w = w - 1 := Nat.mod_eq_of_lt (by omega)
    rw [hmod] at hmax
    unfold singleNodeSwizzleBound
    omega

/-- Any accepted multi-node geometry with at least two rows per rank automatically
satisfies `swizzleShapeBound`. -/
theorem multiNode_swizzleShapeBound_of_two_rows {w l rows bm rank N K bn bk : Nat} {sms : Fin (2^31)}
    (accepts : launchAccepts w l rows bm rank N K bn bk sms = Bool.true)
    (multi : w ≠ l) (twoRows : 2 ≤ rows) :
    swizzleShapeBound w l rows bm := by
  simp only [launchAccepts, Bool.and_eq_true, decide_eq_true_eq, max_le_iff] at accepts
  obtain ⟨host, _, _, _, ⟨⟨mbound, _⟩, _⟩, _⟩ := accepts
  obtain ⟨_, hl, _, hb, domain⟩ := (hostAccepts_iff ..).mp host
  have hdiv : l ∣ w := by
    rcases domain with h | h
    · exact False.elim (multi h)
    · exact h.2
  have hnn : 2 ≤ w / l := by
    obtain ⟨q, rfl⟩ := hdiv
    have hq : q ≠ 0 := by intro h; subst h; simp at *
    have hq1 : q ≠ 1 := by intro h; subst h; simp at multi
    rw [Nat.mul_div_cancel_left _ hl]
    omega
  have hl_le : 2 * l ≤ w := by
    have := Nat.mul_le_mul_right l hnn
    rwa [Nat.div_mul_cancel hdiv] at this
  have hw2 : 2 * w ≤ w * rows := by
    have := Nat.mul_le_mul_left w twoRows
    omega
  have hnn_le : w / l ≤ w := Nat.div_le_self w l
  simp only [swizzleShapeBound, if_neg multi, max_le_iff]
  omega

#axiomsClean singleNodeSwizzleBound_iff
#axiomsClean multiNode_swizzleShapeBound_of_two_rows
#axiomsClean accepted_launch_tiles
#print_trust_assumptions accepted_launch_tiles

#axiomsClean accepted_grouped_tiles
#print_trust_assumptions accepted_grouped_tiles

#axiomsClean hostAccepts_iff
#axiomsClean accepted_wait_coverage
#axiomsClean source_wait_coverage
#axiomsClean source_permutation
#axiomsClean wait_coverage
#print_trust_assumptions source_wait_coverage
end
end VeriTile.Bench.T07.Geometry
