import bench.dist.moe.allgather_group_gemm.FixedConsumer
import bench.dist.moe.allgather_group_gemm.Proofs.Lane
import VeriTile.Dist.SegmentBridge
import VeriTile.Triton.KernelLemmas.Matmul
import VeriTile.Triton.KernelLemmas.EvalHelpers
import VeriTile.Triton.KernelLemmas.ScatterStore
import VeriTile.Triton.Semantics.Integer
import VeriTile.Triton.Float.SignedCast
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! The quoted fixed `allgather_group_gemm` consumer after its barrier computes `laneValue`
(K-M.11, #190, step 1b): the K loop with both masked loads without `other`, the cast and
the masked store with `c_mask`, run as one CTA segment for all block sizes. -/

namespace VeriTile.Bench.MoeAGGroupGemm.Consumer
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

/-- Code node `n` of the guarded branch of a lowered body `[code, branch c nodes []]`. -/
def guarded (body : Body) (n : Nat) : List Stmt :=
  match body.nodes with
  | [_, .branch _ nodes []] => match nodes[n]? with
    | some (.code s) => s
    | _ => []
  | _ => []

/-- `K - k * BLOCK_SIZE_K` in signed 32-bit arithmetic (fixed listing 587–588). -/
def kRest (BK : Nat) (K : Int) : Op .int [] :=
  Op.intToSigned 32 (.sub .int .nil (Op.intToSigned 32 (.constInt K))
    (Op.intToSigned 32 (.mul .int .nil (.ref .int [] "k") (Op.constNat BK).castNatToInt)))

/-- The A load (fixed listing 587). -/
def opA (BM BK : Nat) (K : Int) : Op .fp16 [BM, BK] :=
    (.load .fp16 (.ptr (.ref .ptr [BM, BK] "a_ptrs"))
      (.mask (.boolAnd Broadcast.nil.consL.consR
        (Op.expandDim ⟨1, by simp⟩ (.ref .bool [BM] "token_mask"))
        (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt
          (kRest BK K)))))

def loadA (BM BK : Nat) (K : Int) : Stmt := .assign .fp16 [BM, BK] "a" (opA BM BK K)

/-- The B load (fixed listing 588). -/
def opB (BN BK : Nat) (K : Int) : Op .fp16 [BK, BN] :=
    (.load .fp16 (.ptr (.ref .ptr [BK, BN] "b_ptrs"))
      (.mask (.remap [BK, BN] Broadcast.nil.consL.consSame.leftIndex
        (.lt .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt
          (kRest BK K)))))

def loadB (BN BK : Nat) (K : Int) : Stmt := .assign .fp16 [BK, BN] "b" (opB BN BK K)

def accumulate (BM BN BK : Nat) : Stmt :=
  .assign .real [BM, BN] "accumulator"
    (.add .real Broadcast.nil.consSame.consSame (.ref .real [BM, BN] "accumulator")
      (.castFloat .fp32 .real
        (.dotTyped .fp16 .fp16 .fp32 (batch := []) (.ref .fp16 [BM, BK] "a") (.ref .fp16 [BK, BN] "b"))))

/-- The K loop body (fixed listing 586–592). -/
def loopBody (BM BN BK : Nat) (K sak sbk : Int) : List Stmt :=
  [.assign .int [] "k" (Op.intToSigned 32 (.ref .int [] "vt_range_index0")),
   loadA BM BK K, loadB BN BK K, accumulate BM BN BK,
   .assign .ptr [BM, BK] "a_ptrs"
     (.ptrAdd .scalarR (.ref .ptr [BM, BK] "a_ptrs")
       (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt sak)).castIntToNat),
   .assign .ptr [BK, BN] "b_ptrs"
     (.ptrAdd .scalarR (.ref .ptr [BK, BN] "b_ptrs")
       (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt sbk)).castIntToNat)]

/-- The loop bound `tl.cdiv(K, BLOCK_SIZE_K)` (fixed listing 586). -/
def kStop (BK : Nat) (K : Int) : Op .int [] :=
  Op.truncDiv .nil
    (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (.constInt K) (Op.constNat BK).castNatToInt)
      (.constInt 1)))
    (.constInt (Int.ofNat BK))

/-- The code after the CTA barrier (fixed listing 583–599; the barrier is 581). -/
def postStmts (b c : RegionName) (BM BN BK : Nat) (N K sak sbe sbk sbn scm scn : Int) : List Stmt :=
  [.assign .ptr [BK, BN] "b_ptrs"
    (.ptrAdd .scalarL (.ptrBase b)
      (Op.add .int Broadcast.nil.consL.consR
        (.add .int .scalarL (.mul .int .nil (.ref .int [] "offs_be") (.constInt sbe))
          (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .nat [BK] "offs_k")).castNatToInt
            (.constInt sbk)))
        (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_bn"))
          (.constInt sbn))).castIntToNat),
   .assign .real [BM, BN] "accumulator" (.full [BM, BN] (.const 0)),
   .forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt (kStop BK K) (.constNat 1)
     (loopBody BM BN BK K sak sbk),
   .assign .fp16 [BM, BN] "accumulator"
     (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [BM, BN] "accumulator"))),
   .assign .int [BN] "offs_cn"
     (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat BN).castNatToInt)
       (Op.arange BN).castNatToInt),
   .assign .ptr [BM, BN] "c_ptrs"
     (.ptrAdd .scalarL (.ptrBase c)
       (Op.add .int Broadcast.nil.consL.consR
         (.mul .int .scalarR (Op.expandDim ⟨1, by simp⟩ (.ref .int [BM] "offs_token")) (.constInt scm))
         (.mul .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn"))
           (.constInt scn))).castIntToNat),
   .assign .bool [BM, BN] "c_mask"
     (.boolAnd Broadcast.nil.consL.consR (Op.expandDim ⟨1, by simp⟩ (.ref .bool [BM] "token_mask"))
       (.lt .int .scalarR (Op.expandDim ⟨0, by simp⟩ (.ref .int [BN] "offs_cn")) (.constInt N))),
   .store .fp16 [BM, BN] (.ptr (.ref .ptr [BM, BN] "c_ptrs")) (.ref .fp16 [BM, BN] "accumulator")
     (.mask (.ref .bool [BM, BN] "c_mask"))]

/-- The quoted consumer's code after the barrier is `postStmts`. -/
theorem source_post (a b c bar sorted experts tiled segS segE ntiles : RegionName)
    (BM BN BK GSM TOPK : Nat) (M N K sam sak sbe sbk sbn scm scn : Int) :
    guarded (Fixed.kernel a b c bar sorted experts tiled segS segE ntiles BM BN BK GSM TOPK
      M N K sam sak sbe sbk sbn scm scn) 2 = postStmts b c BM BN BK N K sak sbe sbk sbn scm scn := by
  rfl


/-! ## Evaluation lemmas -/

theorem ev_castNatToInt {sh : TileShape} (x : Op .nat sh) (s : BlockState) :
    evalOp (.castNatToInt x) s = (evalOp x s).bind fun v => some ⟨fun i => Int.ofNat (v.data i)⟩ := by
  rw [evalOp] <;> rfl

theorem ev_castIntToNat {sh : TileShape} (x : Op .int sh) (s : BlockState) :
    evalOp (.castIntToNat x) s = (evalOp x s).bind fun v => some ⟨fun i => (v.data i).toNat⟩ := by
  rw [evalOp] <;> rfl

theorem ev_constInt (v : Int) (s : BlockState) : evalOp (.constInt v) s = some (Tile.scalar v) := by
  rw [evalOp]

theorem ev_ge {d : TileDType} {a b sh : TileShape} (h : ComparableDType d) (bc : Broadcast a b sh)
    (x : Op d a) (y : Op d b) (s : BlockState) :
    evalOp (.ge h bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy => some (Tile.cop h.ge bc vx vy) := by
  rw [evalOp] <;> rfl

theorem ev_lt {d : TileDType} {a b sh : TileShape} (h : ComparableDType d) (bc : Broadcast a b sh)
    (x : Op d a) (y : Op d b) (s : BlockState) :
    evalOp (.lt h bc x y) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy => some (Tile.cop h.lt bc vx vy) := by
  rw [evalOp] <;> rfl

theorem ev_boolAnd {a b sh : TileShape} (bc : Broadcast a b sh) (x : Op .bool a) (y : Op .bool b)
    (s : BlockState) :
    evalOp (.boolAnd bc x y) s = (evalOp x s).bind fun vx => (evalOp y s).bind fun vy =>
      some (Tile.bop (fun p q : Bool => p && q) bc vx vy) := by
  rw [evalOp] <;> rfl

theorem ev_remap {d : TileDType} {sh out : TileShape} (map : TileIndex out → TileIndex sh) (x : Op d sh)
    (s : BlockState) :
    evalOp (.remap out map x) s = (evalOp x s).bind fun v => some (Tile.remap map v) := by
  rw [evalOp] <;> rfl

theorem ev_withPrecision {sh : TileShape} (p : IndexComputePrecision) (x : Op FloatDType.real.toTileDType sh)
    (s : BlockState) : evalOp (.withPrecision .real p x) s = evalOp x s := by
  rw [evalOp]

theorem ev_expand_col {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (Op.expandDim ⟨1, by simp⟩ x) s =
      (evalOp x s).bind fun v => some (Tile.expandDim ⟨1, by simp⟩ v) :=
  evalOp_expandDim _ _ _

theorem ev_expand_row {d : TileDType} {n : Nat} (x : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (Op.expandDim ⟨0, by simp⟩ x) s =
      (evalOp x s).bind fun v => some (Tile.expandDim ⟨0, by simp⟩ v) :=
  evalOp_expandDim _ _ _

theorem ev_cni_row {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @evalOp .int [1, n] (@Op.castNatToInt (TileShape.insertAxis [n] ⟨0, by simp⟩ 1)
      (Op.expandDim ⟨0, by simp⟩ x)) s =
      (@evalOp .nat (TileShape.insertAxis [n] ⟨0, by simp⟩ 1) (Op.expandDim ⟨0, by simp⟩ x) s).bind
        fun v => some ⟨fun i => Int.ofNat (v.data i)⟩ :=
  ev_castNatToInt _ s

theorem ev_cni_col {n : Nat} (x : Op .nat [n]) (s : BlockState) :
    @evalOp .int [n, 1] (@Op.castNatToInt (TileShape.insertAxis [n] ⟨1, by simp⟩ 1)
      (Op.expandDim ⟨1, by simp⟩ x)) s =
      (@evalOp .nat (TileShape.insertAxis [n] ⟨1, by simp⟩ 1) (Op.expandDim ⟨1, by simp⟩ x) s).bind
        fun v => some ⟨fun i => Int.ofNat (v.data i)⟩ :=
  ev_castNatToInt _ s

theorem ev_castFloat_real {sh : TileShape} (x : Op FloatDType.fp32.toTileDType sh) (s : BlockState) :
    @evalOp .real sh (Op.castFloat .fp32 .real x) s =
      (evalOp x s).bind fun v => some ⟨fun i => FloatDType.cast .fp32 .real (v.data i)⟩ :=
  evalOp_castFloat _ _ _ _

theorem ev_dot {M K N : Nat} (x : Op .fp16 [M, K]) (y : Op .fp16 [K, N]) (o : DotOptions)
    (s : BlockState) :
    @evalOp FloatDType.fp32.toTileDType [M, N] (.dotTyped .fp16 .fp16 .fp32 (batch := []) x y o) s =
      (evalOp x s).bind fun vx => (evalOp y s).bind fun vy => some ⟨fun i =>
        FloatDType.cast .real .fp32 ((Tile.dot [] (M := M) (K := K) (N := N)
          ⟨fun j => FloatDType.cast .fp16 .real (vx.data j)⟩
          ⟨fun j => FloatDType.cast .fp16 .real (vy.data j)⟩).data i)⟩ :=
  evalOp_dotTyped .fp16 .fp16 .fp32 [] x y s o

theorem ev_load_fp16 {sh : TileShape} (p : Op .ptr sh) (m : Op .bool sh) (s : BlockState) :
    evalOp (.load .fp16 (.ptr p) (.mask m)) s = (evalOp p s).bind fun ptrs => (evalOp m s).bind
      fun masks => some ⟨fun i => if masks.data i then s.readMemValue .fp16 (ptrs.data i).1 (ptrs.data i).2
        else FloatDType.fp16.ofReal (s.undef (ptrs.data i).1 (ptrs.data i).2)⟩ := by
  rw [evalOp]
  cases hp : evalOp p s <;> cases hm : evalOp m s <;> simp [hm]

/-- The real value an FP16 load reads from a cell. -/
noncomputable def memVal (s : BlockState) (r : RegionName) (o : Nat) : ℝ :=
  FloatDType.fp16.storeValue (s.readMemValue .fp16 r o)

theorem readMemValue_fp16 (s : BlockState) (r : RegionName) (o : Nat) :
    s.readMemValue .fp16 r o = some (memVal s r o) := by
  unfold memVal
  simp only [BlockState.readMemValue, BlockState.readMemAs]
  split <;> rfl

theorem memVal_congr {s t : BlockState} (h : s.mem = t.mem) : memVal s = memVal t := by
  funext r o
  simp only [memVal, BlockState.readMemValue, BlockState.readMemAs, h]

theorem int32 {x : Int} (h0 : -2147483648 ≤ x) (h1 : x < 2147483648) :
    (BitVec.ofInt 32 x).toInt = x := by
  rw [BitVec.toInt_ofInt]
  exact Int.bmod_eq_of_le (by norm_num; omega) (by norm_num; omega)

theorem toNat_eq {x : Int} {y : Nat} (h : x = y) : x.toNat = y := by
  rw [h, Int.toNat_natCast]

/-- `K - k * BLOCK_SIZE_K` evaluates without wrap-around inside the loop. -/
theorem ev_kRest (s : BlockState) (BK K n : Nat)
    (hk : s.regs .int [] "k" = some (Tile.scalar (n : Int))) (hn : n * BK ≤ K) (hK : K < 2147483648) :
    evalOp (kRest BK K) s = some (Tile.scalar ((K : Int) - ((n * BK : Nat) : Int))) := by
  have e1 : evalOp (Op.intToSigned 32 (.constInt (K : Int))) s = some (Tile.scalar (K : Int)) := by
    rw [eval_intToSigned, ev_constInt]
    apply congrArg some; ext _
    show (BitVec.ofInt 32 (K : Int)).toInt = (K : Int)
    exact int32 (by omega) (by omega)
  have e2 : evalOp (Op.intToSigned 32 (.mul .int .nil (.ref .int [] "k") (Op.constNat BK).castNatToInt)) s =
      some (Tile.scalar ((n * BK : Nat) : Int)) := by
    rw [eval_intToSigned, evalOp_mul, evalOp_ref, hk, ev_castNatToInt, evalOp_constNat]
    apply congrArg some; ext _
    show (BitVec.ofInt 32 ((n * BK : Nat) : Int)).toInt = _
    exact int32 (by omega) (by omega)
  rw [kRest, eval_intToSigned, evalOp_sub, e1, e2]
  apply congrArg some; ext _
  show (BitVec.ofInt 32 ((K : Int) - ((n * BK : Nat) : Int))).toInt = _
  exact int32 (by omega) (by omega)

/-- A pointer tile advanced by `d` elements. -/
def shift {sh : TileShape} (p : Tile .ptr sh) (d : Nat) : Tile .ptr sh :=
  ⟨fun x => ((p.data x).1, (p.data x).2 + d)⟩

/-- The pointer advance `p += BLOCK_SIZE_K * stride` (fixed listing 591–592). -/
theorem step_advance (s : BlockState) (nm : RegName) (X Y BK st d : Nat) (P : Tile .ptr [X, Y])
    (hP : s.regs .ptr [X, Y] nm = some (shift P d)) :
    stepStmt (.assign .ptr [X, Y] nm (.ptrAdd .scalarR (.ref .ptr [X, Y] nm)
      (Op.mul .int .nil (Op.constNat BK).castNatToInt (.constInt (st : Int))).castIntToNat)) s =
      some (s.setReg nm .ptr [X, Y] (shift P (d + BK * st))) := by
  apply stepStmt_assign_eq_some
  rw [evalOp_ptrAdd, evalOp_ref, hP, ev_castIntToNat, evalOp_mul, ev_castNatToInt, evalOp_constNat,
    ev_constInt]
  apply congrArg some
  apply Tile.ext
  intro x
  show ((P.data x).1, (P.data x).2 + d + ((BK : Int) * (st : Int)).toNat) =
    ((P.data x).1, (P.data x).2 + (d + BK * st))
  rw [toNat_eq (y := BK * st) (by push_cast; ring), Nat.add_assoc]

/-! ## The K loop -/

/-- Key `k` of A row `row` as the masked load without `other` reads it. -/
noncomputable def laneA (s : BlockState) (a : RegionName) (K sam sak row k : Nat) : ℝ :=
  if k < K then memVal s a (row * sam + k * sak) else s.undef a (row * sam + k * sak)

/-- Key `k` of B column `col` of expert `e` as the masked load without `other` reads it. -/
noncomputable def laneB (s : BlockState) (b : RegionName) (K sbe sbk sbn e col k : Nat) : ℝ :=
  if k < K then memVal s b (e * sbe + k * sbk + col * sbn) else s.undef b (e * sbe + k * sbk + col * sbn)

/-- The registers the K loop writes. -/
def loopRegs : List RegName := ["vt_range_index0", "k", "a", "b", "accumulator", "a_ptrs", "b_ptrs"]

/-- The K loop invariant after `n` iterations, against the state `s0` the loop starts in. -/
def LoopInv (s0 : BlockState) (a b : RegionName) (BM BN BK K sam sak sbe sbk sbn e : Nat)
    (row : Fin BM → Nat) (col : Fin BN → Nat) (tm : Tile .bool [BM]) (aP : Tile .ptr [BM, BK])
    (bP : Tile .ptr [BK, BN]) (n : Nat) (s : BlockState) : Prop :=
  s.mem = s0.mem ∧ s.undef = s0.undef ∧
  (∀ d sh nm, nm ∉ loopRegs → s.regs d sh nm = s0.regs d sh nm) ∧
  s.regs .ptr [BM, BK] "a_ptrs" = some (shift aP (n * (BK * sak))) ∧
  s.regs .ptr [BK, BN] "b_ptrs" = some (shift bP (n * (BK * sbk))) ∧
  ∃ acc : Tile .real [BM, BN], s.regs .real [BM, BN] "accumulator" = some acc ∧
    ∀ (i : Fin BM) (j : Fin BN), tm.data (i, PUnit.unit) = Bool.true →
      acc.data (i, j, PUnit.unit) = some (∑ k ∈ Finset.range (n * BK),
        laneA s0 a K sam sak (row i) k * laneB s0 b K sbe sbk sbn e (col j) k)

theorem notMem_loopRegs {nm : RegName} (h : nm ∉ loopRegs) (x : RegName) (hx : x ∈ loopRegs) :
    nm ≠ x := by
  rintro rfl; exact h hx

/-- One run of the loop body carries the invariant from `n` to `n + 1`, for valid rows,
every column and every undefined value of the masked-off keys. -/
theorem iter_step (s0 : BlockState) (a b : RegionName) (BM BN BK K sam sak sbe sbk sbn e : Nat)
    (row : Fin BM → Nat) (col : Fin BN → Nat) (tm : Tile .bool [BM]) (aP : Tile .ptr [BM, BK])
    (bP : Tile .ptr [BK, BN])
    (htm : s0.regs .bool [BM] "token_mask" = some tm)
    (hok : s0.regs .nat [BK] "offs_k" = some (Tile.vec fun i => i.val))
    (haP : ∀ i (k : Fin BK), tm.data (i, PUnit.unit) = Bool.true →
      aP.data (i, k, PUnit.unit) = (a, row i * sam + k.val * sak))
    (hbP : ∀ (k : Fin BK) j, bP.data (k, j, PUnit.unit) = (b, e * sbe + k.val * sbk + col j * sbn))
    (hK : K + BK ≤ 2147483648) (hBK : 0 < BK)
    (n : Nat) (hn : n < cdiv K BK) (s : BlockState)
    (hI : LoopInv s0 a b BM BN BK K sam sak sbe sbk sbn e row col tm aP bP n s) :
    ∃ s', stepStmts (loopBody BM BN BK K sak sbk)
        (s.setReg "vt_range_index0" .int [] (Tile.scalar (n : Int))) = some s' ∧
      LoopInv s0 a b BM BN BK K sam sak sbe sbk sbn e row col tm aP bP (n + 1) s' := by
  obtain ⟨hmem, hund, hfr, haR, hbR, acc, haccR, hacc⟩ := hI
  have hnK : n * BK < K := by
    unfold cdiv at hn
    have h1 := (Nat.le_div_iff_mul_le hBK).mp (Nat.succ_le_of_lt hn)
    rw [Nat.succ_mul] at h1; omega
  have hn32 : n < 2147483648 := by
    have := Nat.le_mul_of_pos_right n hBK; omega
  have htmS : s.regs .bool [BM] "token_mask" = some tm :=
    (hfr _ _ _ (by simp [loopRegs])).trans htm
  have hokS : s.regs .nat [BK] "offs_k" = some (Tile.vec fun i => i.val) :=
    (hfr _ _ _ (by simp [loopRegs])).trans hok
  -- `k = vt_range_index0`
  let s1 := s.setReg "vt_range_index0" .int [] (Tile.scalar (n : Int))
  let s2 := s1.setReg "k" .int [] (Tile.scalar (n : Int))
  have h1 : stepStmt (.assign .int [] "k" (Op.intToSigned 32 (.ref .int [] "vt_range_index0"))) s1 =
      some s2 := by
    apply stepStmt_assign_eq_some
    rw [eval_intToSigned, evalOp_ref_setReg_same]
    apply congrArg some; ext _
    show (BitVec.ofInt 32 (n : Int)).toInt = (n : Int)
    exact int32 (by omega) (by omega)
  have hk2 : s2.regs .int [] "k" = some (Tile.scalar (n : Int)) := BlockState.setReg_same _ _ _ _ _
  have htm2 : s2.regs .bool [BM] "token_mask" = some tm := by
    simp only [s2, s1, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("token_mask" : RegName) ≠ "k"),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("token_mask" : RegName) ≠ "vt_range_index0"), htmS]
  have hok2 : s2.regs .nat [BK] "offs_k" = some (Tile.vec fun i => i.val) := by
    simp only [s2, s1, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("offs_k" : RegName) ≠ "k"),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("offs_k" : RegName) ≠ "vt_range_index0"), hokS]
  have haR2 : s2.regs .ptr [BM, BK] "a_ptrs" = some (shift aP (n * (BK * sak))) := by
    simp only [s2, s1, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("a_ptrs" : RegName) ≠ "k"),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("a_ptrs" : RegName) ≠ "vt_range_index0"), haR]
  have hbR2 : s2.regs .ptr [BK, BN] "b_ptrs" = some (shift bP (n * (BK * sbk))) := by
    simp only [s2, s1, BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("b_ptrs" : RegName) ≠ "k"),
      BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide : ("b_ptrs" : RegName) ≠ "vt_range_index0"), hbR]
  have hrest := ev_kRest s2 BK K n hk2 hnK.le (by omega)
  have hmv : memVal s2 = memVal s0 := memVal_congr hmem
  have hun2 : s2.undef = s0.undef := hund
  -- the A load
  obtain ⟨A, hA, hAd⟩ : ∃ A : Tile .fp16 [BM, BK], evalOp (opA BM BK K) s2 = some A ∧
      ∀ i (k : Fin BK), tm.data (i, PUnit.unit) = Bool.true →
        A.data (i, k, PUnit.unit) = some (laneA s0 a K sam sak (row i) (n * BK + k.val)) := by
    refine ⟨_, by simp only [opA, ev_load_fp16, evalOp_ref, haR2, ev_boolAnd, ev_expand_col, ev_expand_row,
      htm2, ev_lt, ev_cni_row, evalOp_expandDim, hok2, hrest, Option.bind_some] <;> rfl, ?_⟩
    intro i k hi
    have hp := haP i k hi
    show (if (tm.data (i, PUnit.unit) && decide (((k : Nat) : Int) < (K : Int) - ((n * BK : Nat) : Int)))
          = Bool.true
        then s2.readMemValue .fp16 ((shift aP (n * (BK * sak))).data (i, k, PUnit.unit)).1
          ((shift aP (n * (BK * sak))).data (i, k, PUnit.unit)).2
        else FloatDType.fp16.ofReal (s2.undef ((shift aP (n * (BK * sak))).data (i, k, PUnit.unit)).1
          ((shift aP (n * (BK * sak))).data (i, k, PUnit.unit)).2)) = _
    simp only [shift, hp, hi, Bool.true_and, decide_eq_true_eq, readMemValue_fp16, hmv, hun2, laneA]
    have haddr : row i * sam + k.val * sak + n * (BK * sak) = row i * sam + (n * BK + k.val) * sak := by
      ring
    rw [haddr]
    by_cases hc : n * BK + k.val < K
    · rw [if_pos (by omega), if_pos hc]
    · rw [if_neg (by omega), if_neg hc]; rfl
  let s3 := s2.setReg "a" .fp16 [BM, BK] A
  have h3 : stepStmt (loadA BM BK K) s2 = some s3 := stepStmt_assign_eq_some hA
  have hk3 : s3.regs .int [] "k" = some (Tile.scalar (n : Int)) := by
    simp (disch := decide) only [s3, BlockState.setReg_ne_name, hk2]
  have hok3 : s3.regs .nat [BK] "offs_k" = some (Tile.vec fun i => i.val) := by
    simp (disch := decide) only [s3, BlockState.setReg_ne_name, hok2]
  have hbR3 : s3.regs .ptr [BK, BN] "b_ptrs" = some (shift bP (n * (BK * sbk))) := by
    simp (disch := decide) only [s3, BlockState.setReg_ne_name, hbR2]
  have hrest3 := ev_kRest s3 BK K n hk3 hnK.le (by omega)
  have hmv3 : memVal s3 = memVal s0 := memVal_congr hmem
  have hun3 : s3.undef = s0.undef := hund
  -- the B load
  obtain ⟨B, hB, hBd⟩ : ∃ B : Tile .fp16 [BK, BN], evalOp (opB BN BK K) s3 = some B ∧
      ∀ (k : Fin BK) j,
        B.data (k, j, PUnit.unit) = some (laneB s0 b K sbe sbk sbn e (col j) (n * BK + k.val)) := by
    refine ⟨_, by simp only [opB, ev_load_fp16, evalOp_ref, hbR3, ev_remap, ev_expand_col,
      ev_lt, ev_cni_col, evalOp_expandDim, hok3, hrest3, Option.bind_some] <;> rfl, ?_⟩
    intro k j
    have hp := hbP k j
    show (if decide (((k : Nat) : Int) < (K : Int) - ((n * BK : Nat) : Int)) = Bool.true
        then s3.readMemValue .fp16 ((shift bP (n * (BK * sbk))).data (k, j, PUnit.unit)).1
          ((shift bP (n * (BK * sbk))).data (k, j, PUnit.unit)).2
        else FloatDType.fp16.ofReal (s3.undef ((shift bP (n * (BK * sbk))).data (k, j, PUnit.unit)).1
          ((shift bP (n * (BK * sbk))).data (k, j, PUnit.unit)).2)) = _
    simp only [shift, hp, decide_eq_true_eq, readMemValue_fp16, hmv3, hun3, laneB]
    have haddr : e * sbe + k.val * sbk + col j * sbn + n * (BK * sbk) =
        e * sbe + (n * BK + k.val) * sbk + col j * sbn := by
      ring
    rw [haddr]
    by_cases hc : n * BK + k.val < K
    · rw [if_pos (by omega), if_pos hc]
    · rw [if_neg (by omega), if_neg hc]; rfl
  let s4 := s3.setReg "b" .fp16 [BK, BN] B
  have h4 : stepStmt (loadB BN BK K) s3 = some s4 := stepStmt_assign_eq_some hB
  have hA4 : s4.regs .fp16 [BM, BK] "a" = some A := by
    simp (disch := decide) only [s4, s3, BlockState.setReg_ne_name, BlockState.setReg_same]
  have hB4 : s4.regs .fp16 [BK, BN] "b" = some B := BlockState.setReg_same _ _ _ _ _
  have hc4 : s4.regs .real [BM, BN] "accumulator" = some acc := by
    simp (disch := decide) only [s4, s3, s2, s1, BlockState.setReg_ne_name, haccR]
  -- the accumulation
  obtain ⟨acc', hacc', hacc'd⟩ : ∃ v : Tile .real [BM, BN],
      stepStmt (accumulate BM BN BK) s4 = some (s4.setReg "accumulator" .real [BM, BN] v) ∧
      ∀ i j, tm.data (i, PUnit.unit) = Bool.true →
        v.data (i, j, PUnit.unit) = some (∑ k ∈ Finset.range ((n + 1) * BK),
          laneA s0 a K sam sak (row i) k * laneB s0 b K sbe sbk sbn e (col j) k) := by
    refine ⟨_, stepStmt_assign_eq_some (by
      simp only [accumulate, evalOp_add, ev_castFloat_real, ev_dot, evalOp_ref, hA4, hB4, hc4,
        Option.bind_eq_bind, Option.bind_some] <;> rfl), ?_⟩
    intro i j hi
    have hd := tile_dot_data BM BK BN ⟨fun x => FloatDType.cast .fp16 .real (A.data x)⟩
      ⟨fun x => FloatDType.cast .fp16 .real (B.data x)⟩ i j
      (fun k => laneA s0 a K sam sak (row i) (n * BK + k.val))
      (fun k => laneB s0 b K sbe sbk sbn e (col j) (n * BK + k.val))
      (fun k => hAd i k hi) (fun k => hBd k j)
    show WithBot.realAdd _ _ = _
    erw [hd, hacc i j hi]
    rw [Nat.add_one_mul, Finset.sum_range_add]
    simp [WithBot.realAdd, Finset.sum_range]
  let s5 := s4.setReg "accumulator" .real [BM, BN] acc'
  have haR5 : s5.regs .ptr [BM, BK] "a_ptrs" = some (shift aP (n * (BK * sak))) := by
    simp (disch := decide) only [s5, s4, s3, s2, s1, BlockState.setReg_ne_name, haR]
  have h6 := step_advance s5 "a_ptrs" BM BK BK sak _ aP haR5
  let s6 := s5.setReg "a_ptrs" .ptr [BM, BK] (shift aP (n * (BK * sak) + BK * sak))
  have hbR6 : s6.regs .ptr [BK, BN] "b_ptrs" = some (shift bP (n * (BK * sbk))) := by
    simp (disch := decide) only [s6, s5, s4, s3, s2, s1, BlockState.setReg_ne_name, hbR]
  have h7 := step_advance s6 "b_ptrs" BK BN BK sbk _ bP hbR6
  let s7 := s6.setReg "b_ptrs" .ptr [BK, BN] (shift bP (n * (BK * sbk) + BK * sbk))
  refine ⟨s7, ?_, ?_⟩
  · exact (stepStmts.cons_some h1).trans ((stepStmts.cons_some h3).trans ((stepStmts.cons_some h4).trans
      ((stepStmts.cons_some hacc').trans ((stepStmts.cons_some h6).trans
      ((stepStmts.cons_some h7).trans stepStmts.nil)))))
  · refine ⟨hmem, hund, ?_, ?_, ?_, acc', ?_, hacc'd⟩
    · intro d sh nm hnm
      have ne := notMem_loopRegs hnm
      simp (disch := exact ne _ (by simp [loopRegs])) only [s7, s6, s5, s4, s3, s2, s1,
        BlockState.setReg_ne_name]
      exact hfr d sh nm hnm
    · simp (disch := decide) only [s7, s6, BlockState.setReg_ne_name, BlockState.setReg_same,
        Nat.add_one_mul]
    · simp only [s7, BlockState.setReg_same, Nat.add_one_mul]
    · simp (disch := decide) only [s7, s6, s5, BlockState.setReg_ne_name, BlockState.setReg_same]

/-- Driver of the K loop: an invariant that one body run carries from `n` to `n + 1`
holds after the whole `forRangeInt` from `0` to `stop`. -/
theorem forRangeInt_run (body : List Stmt) (stop : Nat) (P : Nat → BlockState → Prop)
    (hstep : ∀ n s, n < stop → P n s → ∃ s',
      stepStmts body (s.setReg "vt_range_index0" .int [] (Tile.scalar (n : Int))) = some s' ∧
        P (n + 1) s') :
    ∀ m n s, n + m = stop → P n s → ∃ s',
      stepForRangeIntAux "vt_range_index0" (n : Int) (stop : Int) 1 body s = some s' ∧ P stop s' := by
  intro m
  induction m with
  | zero =>
    intro n s h hP
    refine ⟨s, stepForRangeIntAux.step_ge (by decide) (by omega), ?_⟩
    rwa [← show n = stop by omega]
  | succ m ih =>
    intro n s h hP
    obtain ⟨s', hs', hP'⟩ := hstep n s (by omega) hP
    rw [stepForRangeIntAux.step_lt (by decide) (by omega), hs', Option.bind_some]
    have := ih (n + 1) s' (by omega) hP'
    simpa using this

/-- Frame of a masked FP16 scatter store: a cell no active lane names is unchanged. -/
theorem foldl_fp16_frame {α : Type} (f : BlockState → α → BlockState) (region : RegionName)
    (ofn : α → Nat) (vfn : α → TileCarrier .fp16) (mask : α → Bool)
    (hf : ∀ acc k, f acc k = if mask k then acc.writeMemTyped .fp16 region (ofn k) (vfn k) else acc)
    (r : RegionName) (o : Nat) :
    ∀ (l : List α) (s : BlockState), (∀ k ∈ l, mask k = Bool.true → ¬ (r = region ∧ o = ofn k)) →
      (l.foldl f s).mem r o = s.mem r o := by
  intro l
  induction l with
  | nil => intro s _; rfl
  | cons hd tl ih =>
    intro s h
    rw [List.foldl_cons, ih _ (fun k hk => h k (List.mem_cons_of_mem _ hk)), hf]
    by_cases hm : mask hd = Bool.true
    · rw [if_pos hm]
      show (if r = region ∧ o = ofn hd then _ else s.mem r o) = s.mem r o
      rw [if_neg (h hd List.mem_cons_self hm)]
    · rw [if_neg hm]

/-- Readback of a masked FP16 scatter store at the cell of an active lane that no other
active lane names. -/
theorem foldl_fp16_at {α : Type} (f : BlockState → α → BlockState) (region : RegionName)
    (ofn : α → Nat) (vfn : α → TileCarrier .fp16) (mask : α → Bool)
    (hf : ∀ acc k, f acc k = if mask k then acc.writeMemTyped .fp16 region (ofn k) (vfn k) else acc)
    (l : List α) (hnd : l.Nodup) (x : α) (hx : x ∈ l) (hm : mask x = Bool.true)
    (huniq : ∀ k ∈ l, mask k = Bool.true → ofn k = ofn x → k = x) (s : BlockState) :
    (l.foldl f s).mem region (ofn x) =
      MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue (vfn x))) := by
  obtain ⟨l₁, l₂, rfl⟩ := List.append_of_mem hx
  rw [List.nodup_append, List.nodup_cons] at hnd
  obtain ⟨_, ⟨hx₂, _⟩, _⟩ := hnd
  rw [List.foldl_append, List.foldl_cons,
    foldl_fp16_frame f region ofn vfn mask hf region (ofn x) l₂ _ ?_, hf, if_pos hm]
  · show (if region = region ∧ ofn x = ofn x then _ else _) = _
    rw [if_pos ⟨rfl, rfl⟩]
    rfl
  · intro k hk hmk ⟨_, ho⟩
    exact hx₂ (huniq k (by simp [hk]) hmk ho.symm ▸ hk)


/-! ## The code after the barrier -/

/-- The C offset that lane `(i, j)` stores to (fixed listing 596–597). -/
def cOff {BM BN : Nat} (tok : Tile .int [BM]) (scm scn pn : Nat) (i : Fin BM) (j : Fin BN) : Nat :=
  (tok.data (i, PUnit.unit) * (scm : Int) + ((pn : Int) * (BN : Int) + ((j : Nat) : Int)) * (scn : Int)).toNat

/-- The value a valid lane stores: its K loop over `cdiv K BK` blocks of `BK` keys. -/
noncomputable def laneSum (s : BlockState) (a b : RegionName) (BK K sam sak sbe sbk sbn e row col : Nat) : ℝ :=
  ∑ k ∈ Finset.range (cdiv K BK * BK), laneA s a K sam sak row k * laneB s b K sbe sbk sbn e col k

theorem shift_zero {sh : TileShape} (p : Tile .ptr sh) : shift p 0 = p := by
  apply Tile.ext; intro x; rfl

/-- Running the code after the barrier from a CTA view whose registers hold what the
code before the barrier assigns: every valid lane `(i, j)` (`token_mask` true, column
`< N`) that no other valid lane of the CTA shares its C cell with stores its K loop, and
no cell outside the valid lanes' cells changes. This holds for all block sizes and for
every undefined value of the masked-off keys (`laneA`, `laneB` read `undef`). -/
theorem post_run (sp : BlockState) (a b c : RegionName)
    (BM BN BK K N sam sak sbe sbk sbn scm scn e pn : Nat)
    (row : Fin BM → Nat) (col : Fin BN → Nat) (tm : Tile .bool [BM]) (tok : Tile .int [BM])
    (aP : Tile .ptr [BM, BK])
    (hbe : sp.regs .int [] "offs_be" = some (Tile.scalar (e : Int)))
    (hok : sp.regs .nat [BK] "offs_k" = some (Tile.vec fun i => i.val))
    (hbn : sp.regs .int [BN] "offs_bn" = some ⟨fun x => ((col x.1 : Nat) : Int)⟩)
    (haPr : sp.regs .ptr [BM, BK] "a_ptrs" = some aP)
    (haP : ∀ i (k : Fin BK), tm.data (i, PUnit.unit) = Bool.true →
      aP.data (i, k, PUnit.unit) = (a, row i * sam + k.val * sak))
    (htm : sp.regs .bool [BM] "token_mask" = some tm)
    (htok : sp.regs .int [BM] "offs_token" = some tok)
    (hpn : sp.regs .int [] "pid_n" = some (Tile.scalar (pn : Int)))
    (hK : K + BK ≤ 2147483648) (hBK : 0 < BK) :
    ∃ s', stepStmts (postStmts b c BM BN BK N K sak sbe sbk sbn scm scn) sp = some s' ∧
      (∀ r o, (∀ (i : Fin BM) (j : Fin BN), tm.data (i, PUnit.unit) = Bool.true → pn * BN + j.val < N →
          ¬ (r = c ∧ o = cOff tok scm scn pn i j)) → s'.mem r o = sp.mem r o) ∧
      (∀ (i : Fin BM) (j : Fin BN), tm.data (i, PUnit.unit) = Bool.true → pn * BN + j.val < N →
        (∀ (i' : Fin BM) (j' : Fin BN), tm.data (i', PUnit.unit) = Bool.true → pn * BN + j'.val < N →
          cOff tok scm scn pn i' j' = cOff tok scm scn pn i j → i' = i ∧ j' = j) →
        s'.mem c (cOff tok scm scn pn i j) =
          MemCell.of .fp16 (some (laneSum sp a b BK K sam sak sbe sbk sbn e (row i) (col j)))) := by
  -- b_ptrs (fixed listing 583)
  let bP : Tile .ptr [BK, BN] := ⟨fun x => (b, e * sbe + x.1.val * sbk + col x.2.1 * sbn)⟩
  let s1 := sp.setReg "b_ptrs" .ptr [BK, BN] bP
  have h1 : stepStmt ((postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)[0]'(by simp [postStmts])) sp =
      some s1 := by
    apply stepStmt_assign_eq_some
    simp only [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, evalOp_ref, hbe,
      hok, hbn, ev_cni_col, evalOp_expandDim, ev_expand_row, ev_constInt, Option.bind_eq_bind,
      Option.bind_some]
    apply congrArg some
    apply Tile.ext
    intro x
    show (Region.cast b, 0 + ((e : Int) * (sbe : Int) + ((x.1.val : Nat) : Int) * (sbk : Int) +
        ((col x.2.1 : Nat) : Int) * (sbn : Int)).toNat) = (b, e * sbe + x.1.val * sbk + col x.2.1 * sbn)
    rw [toNat_eq (y := e * sbe + x.1.val * sbk + col x.2.1 * sbn) (by push_cast; ring), Nat.zero_add]
    rfl
  -- accumulator = 0 (fixed listing 585)
  let acc0 : Tile .real [BM, BN] := ⟨fun _ => some 0⟩
  let s2 := s1.setReg "accumulator" .real [BM, BN] acc0
  have h2 : stepStmt (.assign .real [BM, BN] "accumulator" (.full [BM, BN] (.const 0))) s1 = some s2 :=
    stepStmt_assign_eq_some (by simp only [evalOp_full, evalOp_const, Option.bind_eq_bind,
      Option.bind_some] <;> rfl)
  have htm2 : s2.regs .bool [BM] "token_mask" = some tm := by
    simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, htm]
  have hok2 : s2.regs .nat [BK] "offs_k" = some (Tile.vec fun i => i.val) := by
    simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, hok]
  -- the K loop (fixed listing 586–592)
  have hinv0 : LoopInv s2 a b BM BN BK K sam sak sbe sbk sbn e row col tm aP bP 0 s2 := by
    refine ⟨rfl, rfl, fun _ _ _ _ => rfl, ?_, ?_, acc0, BlockState.setReg_same _ _ _ _ _, ?_⟩
    · rw [Nat.zero_mul, shift_zero]
      simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, haPr]
    · rw [Nat.zero_mul, shift_zero]
      simp (disch := decide) only [s2, s1, BlockState.setReg_ne_name, BlockState.setReg_same]
    · intro i j _
      simp [acc0]
  have hstop : evalOp (kStop BK K) s2 = some (Tile.scalar ((cdiv K BK : Nat) : Int)) := by
    have hx : evalOp (Op.intToSigned 32 (.sub .int .nil (.add .int .nil (.constInt (K : Int))
        (Op.constNat BK).castNatToInt) (.constInt 1))) s2 = some (Tile.scalar ((K + BK - 1 : Nat) : Int)) := by
      rw [eval_intToSigned, evalOp_sub, evalOp_add, ev_constInt, ev_castNatToInt, evalOp_constNat,
        ev_constInt]
      apply congrArg some; ext _
      show (BitVec.ofInt 32 ((K : Int) + (BK : Int) - 1)).toInt = ((K + BK - 1 : Nat) : Int)
      rw [int32 (by omega) (by omega)]; omega
    rw [kStop, eval_truncDiv_of_eq _ _ _ _ _ _ hx (ev_constInt _ _)]
    rfl
  obtain ⟨sL, hL, hIL⟩ : ∃ sL, stepStmt (.forRangeInt "vt_range_index0" (Op.constNat 0).castNatToInt
      (kStop BK K) (.constNat 1) (loopBody BM BN BK K sak sbk)) s2 = some sL ∧
      LoopInv s2 a b BM BN BK K sam sak sbe sbk sbn e row col tm aP bP (cdiv K BK) sL := by
    rw [stepForRangeIntAux.forRangeInt_unfold, ev_castNatToInt, evalOp_constNat, hstop, evalOp_constNat]
    exact forRangeInt_run (loopBody BM BN BK K sak sbk) (cdiv K BK)
      (LoopInv s2 a b BM BN BK K sam sak sbe sbk sbn e row col tm aP bP)
      (fun n s hn hI => iter_step s2 a b BM BN BK K sam sak sbe sbk sbn e row col tm aP bP htm2 hok2
        haP (fun _ _ => rfl) hK hBK n hn s hI) (cdiv K BK) 0 s2 (by omega) hinv0
  obtain ⟨hmemL, _, hfrL, _, _, accL, haccL, hlane⟩ := hIL
  have hkeep : ∀ nm d sh, nm ∉ loopRegs → nm ≠ "b_ptrs" → nm ≠ "accumulator" →
      sL.regs d sh nm = sp.regs d sh nm := by
    intro nm d sh h h1 h2
    rw [hfrL d sh nm h]
    simp (disch := assumption) only [s2, s1, BlockState.setReg_ne_name]
  -- cast to the output type (fixed listing 594)
  let accF : Tile .fp16 [BM, BN] := ⟨fun x => FloatDType.cast .real .fp16 (accL.data x)⟩
  let s4 := sL.setReg "accumulator" .fp16 [BM, BN] accF
  have h4 : stepStmt (.assign .fp16 [BM, BN] "accumulator"
      (.castFloat .real .fp16 (.withPrecision .real .fp32 (.ref .real [BM, BN] "accumulator")))) sL =
      some s4 := by
    apply stepStmt_assign_eq_some
    erw [evalOp_castFloat, ev_withPrecision, evalOp_ref, haccL]
    rfl
  -- offs_cn (fixed listing 596)
  let cn : Tile .int [BN] := ⟨fun x => (pn : Int) * (BN : Int) + ((x.1 : Nat) : Int)⟩
  let s5 := s4.setReg "offs_cn" .int [BN] cn
  have hpn4 : s4.regs .int [] "pid_n" = some (Tile.scalar (pn : Int)) := by
    simp (disch := decide) only [s4, BlockState.setReg_ne_name]
    rw [hkeep _ _ _ (by simp [loopRegs]) (by decide) (by decide), hpn]
  have h5 : stepStmt (.assign .int [BN] "offs_cn"
      (.add .int .scalarL (.mul .int .nil (.ref .int [] "pid_n") (Op.constNat BN).castNatToInt)
        (Op.arange BN).castNatToInt)) s4 = some s5 := by
    apply stepStmt_assign_eq_some
    simp only [evalOp_add, evalOp_mul, evalOp_ref, hpn4, ev_castNatToInt, evalOp_constNat, evalOp_arange,
      Option.bind_eq_bind, Option.bind_some]
    rfl
  -- c_ptrs (fixed listing 597)
  let cp : Tile .ptr [BM, BN] := ⟨fun x => (c, cOff tok scm scn pn x.1 x.2.1)⟩
  let s6 := s5.setReg "c_ptrs" .ptr [BM, BN] cp
  have htok5 : s5.regs .int [BM] "offs_token" = some tok := by
    simp (disch := decide) only [s5, s4, BlockState.setReg_ne_name]
    rw [hkeep _ _ _ (by simp [loopRegs]) (by decide) (by decide), htok]
  have h6 : stepStmt ((postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)[5]'(by simp [postStmts])) s5 =
      some s6 := by
    apply stepStmt_assign_eq_some
    have hcn5 : s5.regs .int [BN] "offs_cn" = some cn := BlockState.setReg_same _ _ _ _ _
    simp only [evalOp_ptrAdd, evalOp_ptrBase, ev_castIntToNat, evalOp_add, evalOp_mul, evalOp_ref,
      htok5, hcn5, ev_expand_col, ev_expand_row, ev_constInt, Option.bind_eq_bind,
      Option.bind_some]
    apply congrArg some
    apply Tile.ext
    intro x
    show (Region.cast c, 0 + _) = _
    rw [Nat.zero_add]
    rfl
  -- c_mask (fixed listing 598)
  let cm : Tile .bool [BM, BN] := ⟨fun x =>
    tm.data (x.1, PUnit.unit) && decide ((pn : Int) * (BN : Int) + ((x.2.1 : Nat) : Int) < (N : Int))⟩
  let s7 := s6.setReg "c_mask" .bool [BM, BN] cm
  have htm6 : s6.regs .bool [BM] "token_mask" = some tm := by
    simp (disch := decide) only [s6, s5, s4, BlockState.setReg_ne_name]
    rw [hkeep _ _ _ (by simp [loopRegs]) (by decide) (by decide), htm]
  have hcn6 : s6.regs .int [BN] "offs_cn" = some cn := by
    simp (disch := decide) only [s6, s5, BlockState.setReg_ne_name, BlockState.setReg_same]
  have h7 : stepStmt ((postStmts b c BM BN BK N K sak sbe sbk sbn scm scn)[6]'(by simp [postStmts])) s6 =
      some s7 := by
    apply stepStmt_assign_eq_some
    simp only [ev_boolAnd, ev_lt, evalOp_ref, htm6, hcn6, ev_expand_col, ev_expand_row, ev_constInt,
      Option.bind_eq_bind, Option.bind_some]
    rfl
  -- the masked store (fixed listing 599)
  have hcp7 : s7.regs .ptr [BM, BN] "c_ptrs" = some cp := by
    simp (disch := decide) only [s7, s6, BlockState.setReg_ne_name, BlockState.setReg_same]
  have hcm7 : s7.regs .bool [BM, BN] "c_mask" = some cm := BlockState.setReg_same _ _ _ _ _
  have hacc7 : s7.regs .fp16 [BM, BN] "accumulator" = some accF := by
    simp (disch := decide) only [s7, s6, s5, s4, BlockState.setReg_ne_name, BlockState.setReg_same]
  let f : BlockState → TileIndex [BM, BN] → BlockState := fun acc x =>
    if cm.data x = Bool.true then acc.writeMemTyped .fp16 c (cp.data x).2 (accF.data x) else acc
  have h8 : stepStmt (.store .fp16 [BM, BN] (.ptr (.ref .ptr [BM, BN] "c_ptrs"))
      (.ref .fp16 [BM, BN] "accumulator") (.mask (.ref .bool [BM, BN] "c_mask"))) s7 =
      some ((TileShape.allIndices [BM, BN]).foldl f s7) := by
    rw [stepStmt]
    simp only [evalOp_ref, hcp7, hcm7, hacc7, Option.bind_eq_bind, Option.bind_some, Option.map_some]
    rfl
  refine ⟨(TileShape.allIndices [BM, BN]).foldl f s7, ?_, ?_, ?_⟩
  · exact (stepStmts.cons_some h1).trans ((stepStmts.cons_some h2).trans ((stepStmts.cons_some hL).trans
      ((stepStmts.cons_some h4).trans ((stepStmts.cons_some h5).trans ((stepStmts.cons_some h6).trans
      ((stepStmts.cons_some h7).trans ((stepStmts.cons_some h8).trans stepStmts.nil)))))))
  · intro r o hno
    rw [foldl_fp16_frame f c (fun x => (cp.data x).2) (fun x => accF.data x) (fun x => cm.data x)
      (fun _ _ => rfl) r o _ s7]
    · exact congrFun (congrFun hmemL r) o
    · rintro ⟨i, j, ⟨⟩⟩ _ hm
      simp only [cm, Bool.and_eq_true, decide_eq_true_eq] at hm
      exact hno i j hm.1 (by omega)
  · intro i j hi hj huniq
    have := foldl_fp16_at f c (fun x => (cp.data x).2) (fun x => accF.data x) (fun x => cm.data x)
      (fun _ _ => rfl) _ (TileShape.allIndices_nodup _) (i, j, PUnit.unit)
      (TileShape.mem_allIndices _ _) (by simp only [cm, hi, Bool.true_and, decide_eq_true_eq]; omega)
      (by
        rintro ⟨i', j', ⟨⟩⟩ _ hm ho
        simp only [cm, Bool.and_eq_true, decide_eq_true_eq] at hm
        obtain ⟨rfl, rfl⟩ := huniq i' j' hm.1 (by omega) ho
        rfl) s7
    refine this.trans ?_
    show MemCell.of .fp16 (FloatDType.fp16.ofReal (FloatDType.fp16.storeValue
      (FloatDType.cast .real .fp16 (accL.data (i, j, PUnit.unit))))) = _
    rw [hlane i j hi]
    rfl

/-! ## The stored value is `laneValue` -/

/-- Rows of A as the CTA's memory holds them (`a_ptr` with strides `stride_am`, `stride_ak`). -/
noncomputable def bufOf (s : BlockState) (a : RegionName) (sam sak : Nat) : Nat → Nat → ℝ :=
  fun r k => memVal s a (r * sam + k * sak)

/-- The expert weights as the CTA's memory holds them (`b_ptr`, strides `stride_be`, `stride_bk`, `stride_bn`). -/
noncomputable def wOf (s : BlockState) (b : RegionName) (sbe sbk sbn : Nat) : Nat → Nat → Nat → ℝ :=
  fun e k n => memVal s b (e * sbe + k * sbk + n * sbn)

/-- The undefined values the masked A load reads past `K` for row `row`. -/
noncomputable def uaOf (s : BlockState) (a : RegionName) (sam sak row : Nat) : Nat → ℝ :=
  fun k => s.undef a (row * sam + k * sak)

/-- The undefined values the masked B load reads past `K` for expert `e`, column `n`. -/
noncomputable def ubOf (s : BlockState) (b : RegionName) (sbe sbk sbn e n : Nat) : Nat → ℝ :=
  fun k => s.undef b (e * sbe + k * sbk + n * sbn)

theorem laneSum_eq_laneValue (s : BlockState) (g : Shape) (a b : RegionName)
    (sam sak sbe sbk sbn e t n : Nat) :
    laneSum s a b g.bk g.K sam sak sbe sbk sbn e (t / g.topk) n =
      laneValue g (bufOf s a sam sak) (wOf s b sbe sbk sbn) e t n (uaOf s a sam sak (t / g.topk))
        (ubOf s b sbe sbk sbn e n) := by
  rw [laneValue_eq_sum]
  rfl

/-- Step 1b. For every CTA and all block sizes: running the fixed consumer's code after
the barrier (fixed listing 583–599) on the CTA's view, from registers that hold what the
code before the barrier assigns, stores `laneValue` into the C cell of every valid lane
(`token_mask` true and column `< N`, the store's `c_mask`) that no other valid lane of the
CTA shares, and changes no other cell. Lane `(i, j)` reads slot `slot i` and column `col j`;
its K tail past `K` uses the masked loads' undefined values `uaOf`, `ubOf`. -/
theorem consumer_post (σ : DistState) (cta : Cta) (g : Shape) (a b c : RegionName)
    (BM BN N sam sak sbe sbk sbn scm scn e pn : Nat)
    (slot : Fin BM → Nat) (col : Fin BN → Nat) (tm : Tile .bool [BM]) (tok : Tile .int [BM])
    (aP : Tile .ptr [BM, g.bk])
    (hbe : (σ.view (.cta cta)).regs .int [] "offs_be" = some (Tile.scalar (e : Int)))
    (hok : (σ.view (.cta cta)).regs .nat [g.bk] "offs_k" = some (Tile.vec fun i => i.val))
    (hbn : (σ.view (.cta cta)).regs .int [BN] "offs_bn" = some ⟨fun x => ((col x.1 : Nat) : Int)⟩)
    (haPr : (σ.view (.cta cta)).regs .ptr [BM, g.bk] "a_ptrs" = some aP)
    (haP : ∀ i (k : Fin g.bk), tm.data (i, PUnit.unit) = Bool.true →
      aP.data (i, k, PUnit.unit) = (a, slot i / g.topk * sam + k.val * sak))
    (htm : (σ.view (.cta cta)).regs .bool [BM] "token_mask" = some tm)
    (htok : (σ.view (.cta cta)).regs .int [BM] "offs_token" = some tok)
    (hpn : (σ.view (.cta cta)).regs .int [] "pid_n" = some (Tile.scalar (pn : Int)))
    (hK : g.K + g.bk ≤ 2147483648) :
    ∃ σ', (Segment.ofStmts (.cta cta) (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).run σ =
        some σ' ∧
      (∀ r o, (∀ (i : Fin BM) (j : Fin BN), tm.data (i, PUnit.unit) = Bool.true → pn * BN + j.val < N →
          ¬ (r = c ∧ o = cOff tok scm scn pn i j)) →
        (σ'.view (.cta cta)).mem r o = (σ.view (.cta cta)).mem r o) ∧
      (∀ (i : Fin BM) (j : Fin BN), tm.data (i, PUnit.unit) = Bool.true → pn * BN + j.val < N →
        (∀ (i' : Fin BM) (j' : Fin BN), tm.data (i', PUnit.unit) = Bool.true → pn * BN + j'.val < N →
          cOff tok scm scn pn i' j' = cOff tok scm scn pn i j → i' = i ∧ j' = j) →
        (σ'.view (.cta cta)).mem c (cOff tok scm scn pn i j) =
          MemCell.of .fp16 (some (laneValue g (bufOf (σ.view (.cta cta)) a sam sak)
            (wOf (σ.view (.cta cta)) b sbe sbk sbn) e (slot i) (col j)
            (uaOf (σ.view (.cta cta)) a sam sak (slot i / g.topk))
            (ubOf (σ.view (.cta cta)) b sbe sbk sbn e (col j))))) := by
  obtain ⟨s', hrun, hframe, hlane⟩ := post_run (σ.view (.cta cta)) a b c BM BN g.bk g.K N sam sak sbe sbk
    sbn scm scn e pn (fun i => slot i / g.topk) col tm tok aP hbe hok hbn haPr haP htm htok hpn hK g.posBk
  have hv := DistState.view_setView_after_stepStmts (c := cta) rfl σ _ hrun
  refine ⟨σ.setView (.cta cta) s', by rw [Segment.ofStmts_run_view, hrun]; rfl, ?_, ?_⟩
  · intro r o h
    rw [hv]
    exact hframe r o h
  · intro i j hi hj hu
    rw [hv, hlane i j hi hj hu, laneSum_eq_laneValue]

/-- Step 1b against the contract: under the named premises `Gathered` (the collective
filled the buffer the A loads read) and `KTileDivides` (`BLOCK_SIZE_K ∣ K`), a valid lane whose slot is
`t` and whose expert is `expertOf t` stores `expected`. The cell is addressed by
`offs_token` and `pid_n * BLOCK_SIZE_N + j`, while the value is stated for `slot i` and
`col j`; `Proofs/Tile.lean` (`consumer_tile`) equates them from the code before the barrier. -/
theorem consumer_post_expected (σ : DistState) (cta : Cta) (g : Shape) (a b c : RegionName)
    (BM BN N sam sak sbe sbk sbn scm scn pn : Nat)
    (x : RankTensor g.w (Fin g.rows × Fin g.K)) (r : Fin g.w) (expertOf : Nat → Nat)
    (slot : Fin BM → Fin g.M) (col : Fin BN → Nat) (tm : Tile .bool [BM]) (tok : Tile .int [BM])
    (aP : Tile .ptr [BM, g.bk]) (i0 : Fin BM)
    (hbe : (σ.view (.cta cta)).regs .int [] "offs_be" = some (Tile.scalar ((expertOf (slot i0).val : Nat) : Int)))
    (hok : (σ.view (.cta cta)).regs .nat [g.bk] "offs_k" = some (Tile.vec fun i => i.val))
    (hbn : (σ.view (.cta cta)).regs .int [BN] "offs_bn" = some ⟨fun x => ((col x.1 : Nat) : Int)⟩)
    (haPr : (σ.view (.cta cta)).regs .ptr [BM, g.bk] "a_ptrs" = some aP)
    (haP : ∀ i (k : Fin g.bk), tm.data (i, PUnit.unit) = Bool.true →
      aP.data (i, k, PUnit.unit) = (a, (slot i).val / g.topk * sam + k.val * sak))
    (htm : (σ.view (.cta cta)).regs .bool [BM] "token_mask" = some tm)
    (htok : (σ.view (.cta cta)).regs .int [BM] "offs_token" = some tok)
    (hpn : (σ.view (.cta cta)).regs .int [] "pid_n" = some (Tile.scalar (pn : Int)))
    (hK : g.K + g.bk ≤ 2147483648)
    (hgather : Gathered g x r (bufOf (σ.view (.cta cta)) a sam sak)) (hdiv : KTileDivides g) :
    ∃ σ', (Segment.ofStmts (.cta cta)
        (postStmts b c BM BN g.bk N g.K sak sbe sbk sbn scm scn)).run σ = some σ' ∧
      ∀ (j : Fin BN), tm.data (i0, PUnit.unit) = Bool.true → pn * BN + j.val < N →
        (∀ (i' : Fin BM) (j' : Fin BN), tm.data (i', PUnit.unit) = Bool.true → pn * BN + j'.val < N →
          cOff tok scm scn pn i' j' = cOff tok scm scn pn i0 j → i' = i0 ∧ j' = j) →
        (σ'.view (.cta cta)).mem c (cOff tok scm scn pn i0 j) =
          MemCell.of .fp16 (some (expected g x r (wOf (σ.view (.cta cta)) b sbe sbk sbn) expertOf
            (slot i0) (col j))) := by
  obtain ⟨σ', hrun, -, hlane⟩ := consumer_post σ cta g a b c BM BN N sam sak sbe sbk sbn scm scn
    (expertOf (slot i0).val) pn (fun i => (slot i).val) col tm tok aP hbe hok hbn haPr haP htm htok hpn hK
  refine ⟨σ', hrun, fun j hi hj hu => ?_⟩
  rw [hlane i0 j hi hj hu, laneValue_eq_expected g x r _ expertOf _ _ hgather hdiv (slot i0) (col j)]

#axiomsClean post_run
#axiomsClean consumer_post
#axiomsClean consumer_post_expected
#print_trust_assumptions consumer_post
#print_trust_assumptions consumer_post_expected

end VeriTile.Bench.MoeAGGroupGemm.Consumer
