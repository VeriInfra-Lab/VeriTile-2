import bench.equiv.examples.StructuralAttnChunk
import bench.tritonbench_g.lightning_attention.Kernels

/-! # Structural Triton proofs for row `lightning_attention` (#2693, coordinator batch 7)

Structural parts only; no floating-point value is claimed. Floating-point
payloads stay opaque: no theorem here says anything about the value that a
program stores. The final floating-point value waits for upstream.

The three kernels `_fwd_kernel`, `_bwd_intra_kernel` and `_bwd_inter_kernel`
are taken as quoted (`forwardKernel`, `intraKernel`, `interKernel` lowered by
`ComputeKernel.toAlgKernel`). Every store is a masked pointer store. Each mask
is a conjunct of the footprint: a lane writes only when its row index is below
`n`. For every kernel:
1. a per-program write frame: every successful run of program `idx` changes
   memory only inside its footprint;
2. write-disjointness across the programs of one launch;
3. in-bounds writes: the footprint lies below the slab size implied by the
   launch grid;
4. the whole-grid lift: every ordinary launch leaves cells outside all
   footprints unchanged, and successful programs give an ordinary launch whose
   frames declare exactly these footprints.
Between kernels, the forward output is disjoint from all three gradient
buffers. The two backward kernels are not write-disjoint: the inter kernel adds
into cells that the intra kernel writes, and every such cell is owned by an
intra program.

The stores of `_fwd_kernel` and `_bwd_inter_kernel` sit inside loops with
loop-carried offsets (`off_block += BLOCK`, pointer and `off_block1` advances by
`CBLOCK`). The proofs carry a register invariant that ties each output pointer
row to the offset register, through the frame triples `HT` below. In the
descending loop, `off_block1 -= CBLOCK` is a lane-checked subtraction, so a
successful run never underflows. Reuses the store, loop and grid helpers of
`StructuralAttnChunk` (#2756).
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralAttnLightning

open VeriTile.Triton
open VeriTile.Bench.Equiv.Examples.StructuralAttnChunk

/-! ### Frame triples over statement lists -/

/-- `I` depends only on the registers named in `X`. -/
def RegDep (X : List RegName) (I : BlockState → Prop) : Prop :=
  ∀ s t, (∀ n ∈ X, ∀ d sh, t.regs d sh n = s.regs d sh n) → I s → I t

/-- Every successful run of `l` from a state with `I` ends in a state with `J`
and changes memory only inside `P`. -/
def HT (I J : BlockState → Prop) (P : WriteFootprint) (l : List Stmt) : Prop :=
  ∀ s t, I s → stepStmts l s = some t → J t ∧ BlockState.WriteWithin P s t

/-- Statement version of `HT`. -/
def HS (I J : BlockState → Prop) (P : WriteFootprint) (st : Stmt) : Prop :=
  ∀ s t, I s → stepStmt st s = some t → J t ∧ BlockState.WriteWithin P s t

theorem ht_nil {I : BlockState → Prop} {P : WriteFootprint} : HT I I P [] := by
  intro s t hs h
  simp at h
  subst h
  exact ⟨hs, BlockState.writeWithin_refl P s⟩

theorem ht_cons {I J K : BlockState → Prop} {P : WriteFootprint} {st : Stmt} {l : List Stmt}
    (h1 : HS I J P st) (h2 : HT J K P l) : HT I K P (st :: l) := by
  intro s t hs h
  obtain ⟨u, hu, ht⟩ := cons_inv h
  obtain ⟨ju, wu⟩ := h1 s u hs hu
  obtain ⟨jt, wt⟩ := h2 u t ju ht
  exact ⟨jt, BlockState.writeWithin_trans wu wt⟩

theorem ht_single {I J : BlockState → Prop} {P : WriteFootprint} {st : Stmt}
    (h1 : HS I J P st) : HT I J P [st] := ht_cons h1 ht_nil

theorem regDep_of_keeps {X : List RegName} {I : BlockState → Prop} (hI : RegDep X I)
    {s t : BlockState} (hk : Keeps X s t) (hs : I s) : I t :=
  hI s t (fun n hn d sh => hk.2.2.2.2 n hn d sh) hs

theorem ht_keeps {X : List RegName} {I : BlockState → Prop} {P : WriteFootprint} {l : List Stmt}
    (hI : RegDep X I) (hk : keepsStmts X l = Bool.true) : HT I I P l := by
  intro s t hs h
  have k := keeps_stmts X l s t hk h
  refine ⟨regDep_of_keeps hI k hs, ?_⟩
  intro r o _
  rw [k.1]

theorem hs_keeps {X : List RegName} {I : BlockState → Prop} {P : WriteFootprint} {st : Stmt}
    (hI : RegDep X I) (hk : keepsStmt X st = Bool.true) : HS I I P st := by
  intro s t hs h
  have k := keeps_stmt X st s t hk h
  refine ⟨regDep_of_keeps hI k hs, ?_⟩
  intro r o _
  rw [k.1]

theorem ht_keeps_cons {X : List RegName} {I J : BlockState → Prop} {P : WriteFootprint}
    {st : Stmt} {l : List Stmt} (hI : RegDep X I) (hk : keepsStmt X st = Bool.true)
    (h : HT I J P l) : HT I J P (st :: l) :=
  ht_cons (hs_keeps hI hk) h

theorem hs_assign {I J : BlockState → Prop} {P : WriteFootprint} {d : TileDType} {sh : TileShape}
    {n : RegName} {e : Op d sh}
    (h : ∀ s v, I s → evalOp e s = some v → J (s.setReg n d sh v)) :
    HS I J P (.assign d sh n e) := by
  intro s t hs hr
  obtain ⟨v, hv, rfl⟩ := assign_inv hr
  refine ⟨h s v hs hv, ?_⟩
  intro r o _
  simp

theorem regDep_setReg {X : List RegName} {I : BlockState → Prop} (hI : RegDep X I)
    {n : RegName} (hn : X.contains n = Bool.false) (s : BlockState) (d : TileDType) (sh : TileShape)
    (v : Tile d sh) (hs : I s) : I (s.setReg n d sh v) :=
  regDep_of_keeps hI (Keeps.setReg hn s d sh v) hs

theorem writeWithin_setReg {P : WriteFootprint} {s t : BlockState} {n : RegName} {d : TileDType}
    {sh : TileShape} {v : Tile d sh} (h : BlockState.WriteWithin P (s.setReg n d sh v) t) :
    BlockState.WriteWithin P s t := by
  intro r o hno
  simpa using h r o hno

theorem hs_forRange {X : List RegName} {I : BlockState → Prop} {P : WriteFootprint}
    {i : RegName} {a z c : Nat} {body : List Stmt} (hI : RegDep X I)
    (hi : X.contains i = Bool.false) (hb : HT I I P body) : HS I I P (.forRange i a z c body) := by
  intro s t hs h
  rw [stepForRangeAux.forRange_unfold] at h
  exact framed_forRangeAux (Inv := I) (P := P)
    (fun cur _ s t hs hr =>
      let ⟨h1, h2⟩ := hb _ _ (regDep_setReg hI hi s _ _ _ hs) hr
      ⟨h1, writeWithin_setReg h2⟩) a s t hs h

theorem hs_forRangeInt {X : List RegName} {I : BlockState → Prop} {P : WriteFootprint}
    {i : RegName} {a z : Op .int []} {c : Op .nat []} {body : List Stmt} (hI : RegDep X I)
    (hi : X.contains i = Bool.false) (hb : HT I I P body) :
    HS I I P (.forRangeInt i a z c body) := by
  intro s t hs h
  rw [stepForRangeIntAux.forRangeInt_unfold] at h
  cases ha : evalOp a s <;> cases hz : evalOp z s <;> cases hc : evalOp c s <;>
    simp [ha, hz, hc] at h
  rename_i va vz vc
  exact framed_forRangeIntAux (Inv := I) (P := P) (va.data PUnit.unit)
    (fun cur _ _ s t hs hr =>
      let ⟨h1, h2⟩ := hb _ _ (regDep_setReg hI hi s _ _ _ hs) hr
      ⟨h1, writeWithin_setReg h2⟩) _ le_rfl s t hs h

theorem hs_ifThen {I : BlockState → Prop} {P : WriteFootprint} {c : Op .bool []}
    {b : List Stmt} (hb : HT I I P b) : HS I I P (.ifThen c b) := by
  intro s t hs h
  obtain ⟨cv, -, ⟨-, hr⟩ | ⟨-, rfl⟩⟩ := ifThen_inv h
  · exact hb s t hs hr
  · exact ⟨hs, BlockState.writeWithin_refl P _⟩

/-- A pointer store changes no register. -/
theorem store_ptr_regs {d : TileDType} {sh : TileShape} (p : Op .ptr sh) (v : Op d sh)
    (mk : MaskOpt d sh) {s t : BlockState}
    (h : stepStmt (.store d sh (.ptr p) v mk) s = some t) : t.regs = s.regs := by
  cases hv : evalOp v s with
  | none => unfold stepStmt at h; simp [hv] at h
  | some vals =>
    cases ha : storeActive mk s with
    | none =>
      unfold stepStmt at h
      cases mk <;> simp_all [storeActive]
    | some act =>
      cases hp : evalOp p s with
      | none =>
        unfold stepStmt at h
        cases mk <;> simp_all [storeActive]
      | some ptrs =>
        have ht : t = (TileShape.allIndices sh).foldl (fun acc i =>
            if act i then acc.writeMemTyped d (ptrs.data i).1 (ptrs.data i).2 (vals.data i)
            else acc) s := by
          unfold stepStmt at h
          cases mk <;> simp_all [storeActive] <;>
            (obtain ⟨_, h1, h2⟩ := ha; subst h2; simp_all)
        subst ht
        exact foldl_regs _ (fun acc i => by split <;> simp [writeMemTyped_regs]) _ _

/-- A masked pointer store whose active lanes all point into `P`. -/
theorem hs_store_ptr {I : BlockState → Prop} {P : WriteFootprint} {d : TileDType}
    {sh : TileShape} {p : Op .ptr sh} {v : Op d sh} {mk : MaskOpt d sh}
    (hI : ∀ s t, t.regs = s.regs → I s → I t)
    (hP : ∀ s, I s → ∀ ptrs act, evalOp p s = some ptrs → storeActive mk s = some act →
      ∀ i, act i = Bool.true → P (ptrs.data i)) :
    HS I I P (.store d sh (.ptr p) v mk) := by
  intro s t hs h
  refine ⟨hI s t (store_ptr_regs p v mk h) hs, ?_⟩
  obtain ⟨ptrs, act, hp, ha, hw⟩ := store_ptr_writeWithin p v mk h
  intro r o hno
  exact hw r o (fun ⟨i, hi, he⟩ => hno (he ▸ hP s hs ptrs act hp ha i hi))

theorem regDep_regs {X : List RegName} {I : BlockState → Prop} (hI : RegDep X I) :
    ∀ s t : BlockState, t.regs = s.regs → I s → I t :=
  fun s t he hs => hI s t (fun n _ d sh => by rw [he]) hs

attribute [local simp] ComputeKernel.toAlgKernel ComputeKernel.toAlgorithm?
  ComputeStmt.listToAlgorithm? ComputeStmt.toAlgorithm? ComputeExpr.toAlgorithm?
  ComputeOp.toAlgorithm? ComputeDType.eraseDType Except.bind bind

open VeriTile.Bench.Repairs.LightningAttention
open VeriTile.Bench.Repairs.LightningAttention.KernelOnly

/-! ## Kernel `_fwd_kernel` -/

/-- Output footprint of forward program `(x, y)`: row `r < n` (the store mask
`off_block < n`) and channel `c < BLOCK_MODEL` of the `y`-th channel block of
slab `x`. -/
def fwdFoot (p : Parameters) (x y : Nat) : WriteFootprint :=
  fun a => a.1 = "output" ∧ ∃ r c, r < p.N ∧ c < p.BM ∧
    a.2 = x * p.N * p.E + y * p.BM + c + r * p.E

/-- The output pointer row of forward program `(x, y)`. -/
def fwdInv (p : Parameters) (x y : Nat) (s : BlockState) : Prop :=
  ∃ op : Tile .ptr [1, p.BM], s.regs .ptr [1, p.BM] "O_block_ptr" = some op ∧
    ∀ i, op.data i = (("output" : RegionName), x * p.N * p.E + y * p.BM + i.2.1.val)

theorem fwdInv_dep (p : Parameters) (x y : Nat) : RegDep ["O_block_ptr"] (fwdInv p x y) := by
  rintro s t he ⟨op, h1, h2⟩
  exact ⟨op, by rw [he "O_block_ptr" (by simp)]; exact h1, h2⟩

/-! ### Evaluation of axis insertions -/

theorem eval_ed0 {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [1, n] (@Op.expandDim d [n] (0 : Fin (1 + 1)) a) s =
      (evalOp a s).map (fun v => (Tile.expandDim 0 v : Tile d [1, n])) := by
  change evalOp (.expandDim 0 a) s = _
  simp only [evalOp, bind, pure, Option.bind, Option.map]
  cases evalOp a s <;> rfl

theorem eval_ed1 {d : TileDType} {n : Nat} (a : Op d [n]) (s : BlockState) :
    @evalOp d [n, 1] (@Op.expandDim d [n] (1 : Fin (1 + 1)) a) s =
      (evalOp a s).map (fun v => (Tile.expandDim 1 v : Tile d [n, 1])) := by
  change evalOp (.expandDim 1 a) s = _
  simp only [evalOp, bind, pure, Option.bind, Option.map]
  cases evalOp a s <;> rfl

theorem ifThen_nil_inv {c : Op .bool []} {s t : BlockState}
    (h : stepStmt (.ifThen c []) s = some t) : t = s := by
  obtain ⟨cv, -, ⟨-, hr⟩ | ⟨-, rfl⟩⟩ := ifThen_inv h
  · simpa [stepStmts] using hr.symm
  · rfl

/-- Row `lightning_attention`, kernel `_fwd_kernel`: a successful run of
program `(x, y)` changes memory only inside `fwdFoot p x y`. Structural only;
no floating-point value is claimed. -/
theorem fwd_frame (p : Parameters) {G0 G1 : Nat} (idx : GridIndex (grid2D G0 G1))
    (st t : BlockState)
    (h : exec (forwardKernel p).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ fwdFoot p (idx.toPids 0) (idx.toPids 1) (r, o) → t.mem r o = st.mem r o := by
  unfold exec at h
  simp only [forwardKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind] at h
  have hpid : ∀ ax, (st.withGridIndex idx).pids ax = idx.toPids ax := by
    intro ax; simp [BlockState.withGridIndex]
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v0, hv0, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain rfl := ifThen_nil_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v2, hv2, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v3, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v4, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v5, hv5, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v6, hv6, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v7, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v8, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v9, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v10, hv10, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v11, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v12, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v13, -, rfl⟩ := assign_inv hu
  have hl := single_run h
  clear h hu
  simp [hpid] at hv0 hv2
  subst hv0 hv2
  simp at hv5 hv6
  subst hv5 hv6
  simp [evalOp, eval_ed0] at hv10
  subst hv10
  clear * - hl
  refine (fun hw => ?_) (hs_forRange (P := fwdFoot p (idx.toPids 0) (idx.toPids 1))
    (fwdInv_dep p (idx.toPids 0) (idx.toPids 1)) rfl ?_ _ _ ?_ hl)
  · intro r o hno
    rw [← hw.2 r o hno]
    simp [BlockState.withGridIndex]
  · clear hl
    iterate 11 refine ht_keeps_cons (fwdInv_dep p _ _) rfl ?_
    refine ht_cons (hs_store_ptr (regDep_regs (fwdInv_dep p _ _)) ?_) (ht_keeps (fwdInv_dep p _ _) rfl)
    rintro s ⟨op, hop, hdata⟩ ptrs act hp ha i hi
    cases hob : s.regs .nat [p.BT] "off_block" with
    | none => simp [evalOp, eval_ed1, hop, hob] at hp
    | some ob =>
      simp [evalOp, eval_ed1, hop, hob] at hp
      simp [storeActive, evalOp, eval_ed1, hob] at ha
      subst hp ha
      simp [hdata, Tile.remap, ComparableDType.lt, NumericDType.mul] at hi ⊢
      exact ⟨rfl, _, _, hi, i.2.1.isLt, rfl⟩
  · clear hl
    refine ⟨?op, ?h1, ?h2⟩
    case h1 => simp; exact rfl
    case h2 =>
      intro i
      simp [NumericDType.add, NumericDType.mul]
      rfl

/-- A masked store through a pointer register. -/
theorem hs_store_ref {I : BlockState → Prop} {P : WriteFootprint} {d : TileDType}
    {sh : TileShape} {n : RegName} {v : Op d sh} {mk : MaskOpt d sh}
    (hI : ∀ s t, t.regs = s.regs → I s → I t)
    (hP : ∀ s, I s → ∀ q, s.regs .ptr sh n = some q → ∀ act, storeActive mk s = some act →
      ∀ i, act i = Bool.true → P (q.data i)) :
    HS I I P (.store d sh (.ptr (Op.ref .ptr sh n)) v mk) :=
  hs_store_ptr hI (fun s hs ptrs act hp ha i hi =>
    hP s hs ptrs (by simpa [evalOp] using hp) act ha i hi)

theorem HT_run {I J : BlockState → Prop} {P : WriteFootprint} {l : List Stmt}
    (h : HT I J P l) : ∀ s t, I s → stepStmts l s = some t → J t ∧ BlockState.WriteWithin P s t := h

/-! ## Kernel `_bwd_intra_kernel` -/

/-- Gradient footprint of intra program `(x, y)`: rows `y * BLOCK + i` with
`i < BLOCK` and `y * BLOCK + i < n` (the store masks `block_offset < n`) of
slab `x` in `DQ` and `DK` (row width `d`) and in `DV` (row width `e`). -/
def intraFoot (p : Parameters) (x y : Nat) : WriteFootprint :=
  fun a =>
    ((a.1 = "queryGradient" ∨ a.1 = "keyGradient") ∧ ∃ i c, i < p.BT ∧ c < p.D ∧
      y * p.BT + i < p.N ∧ a.2 = x * p.N * p.D + (y * p.BT + i) * p.D + c) ∨
    (a.1 = "valueGradient" ∧ ∃ i c, i < p.BT ∧ c < p.E ∧
      y * p.BT + i < p.N ∧ a.2 = x * p.N * p.E + (y * p.BT + i) * p.E + c)

/-- Address registers of intra program `(x, y)`. -/
def intraInv (p : Parameters) (x y : Nat) (s : BlockState) : Prop :=
  (∀ q, s.regs .ptr [p.BT, p.D] "DQ_block_ptr" = some q → ∀ i,
    q.data i = (("queryGradient" : RegionName), x * p.N * p.D + (y * p.BT + i.1.val) * p.D + i.2.1.val)) ∧
  (∀ q, s.regs .ptr [p.D, p.BT] "DK_trans_block_ptr" = some q → ∀ i,
    q.data i = (("keyGradient" : RegionName), x * p.N * p.D + (y * p.BT + i.2.1.val) * p.D + i.1.val)) ∧
  (∀ q, s.regs .ptr [p.BT, p.E] "DV_block_ptr" = some q → ∀ i,
    q.data i = (("valueGradient" : RegionName), x * p.N * p.E + (y * p.BT + i.1.val) * p.E + i.2.1.val)) ∧
  (∀ b, s.regs .nat [p.BT] "block_offset" = some b → ∀ i, b.data i = y * p.BT + i.1.val)

/-- Registers read by the intra stores. -/
def intraX : List RegName := ["DQ_block_ptr", "DK_trans_block_ptr", "DV_block_ptr", "block_offset"]

theorem intraInv_dep (p : Parameters) (x y : Nat) : RegDep intraX (intraInv p x y) := by
  rintro s t he ⟨h1, h2, h3, h4⟩
  refine ⟨fun q hq => h1 q ?_, fun q hq => h2 q ?_, fun q hq => h3 q ?_, fun q hq => h4 q ?_⟩ <;>
    (rw [← he _ (by simp [intraX])]; exact hq)

/-- Row `lightning_attention`, kernel `_bwd_intra_kernel`: a successful run of
program `(x, y)` changes memory only inside `intraFoot p x y`. Structural
only; no floating-point value is claimed. -/
theorem intra_frame (p : Parameters) {G0 G1 : Nat} (idx : GridIndex (grid2D G0 G1))
    (st t : BlockState)
    (h : exec (intraKernel p).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ intraFoot p (idx.toPids 0) (idx.toPids 1) (r, o) → t.mem r o = st.mem r o := by
  unfold exec at h
  simp only [intraKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind] at h
  have hpid : ∀ ax, (st.withGridIndex idx).pids ax = idx.toPids ax := by
    intro ax; simp [BlockState.withGridIndex]
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v0, hv0, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v1, hv1, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain rfl := ifThen_nil_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v3, hv3, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v4, hv4, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v5, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v6, hv6, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v7, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v8, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v9, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v10, hv10, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v11, hv11, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v12, hv12, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v13, -, rfl⟩ := assign_inv hu
  clear hu
  simp [hpid] at hv0 hv1
  subst hv0 hv1
  simp at hv3 hv4
  subst hv3 hv4
  simp at hv6
  subst hv6
  simp [evalOp, eval_ed0, eval_ed1] at hv10 hv11 hv12
  subst hv10 hv11 hv12
  clear * - h
  refine (fun hw => ?_) (HT_run (P := intraFoot p (idx.toPids 0) (idx.toPids 1))
    (I := intraInv p (idx.toPids 0) (idx.toPids 1)) (J := intraInv p (idx.toPids 0) (idx.toPids 1)) ?_ _ _ ?_ h)
  · intro r o hno
    rw [← hw.2 r o hno]
    simp [BlockState.withGridIndex]
  · clear h
    repeat refine ht_keeps_cons (intraInv_dep p _ _) rfl ?_
    have hI := regDep_regs (intraInv_dep p (idx.toPids 0) (idx.toPids 1))
    refine ht_cons (hs_store_ref hI ?_) (ht_cons (hs_store_ref hI ?_) (ht_single (hs_store_ref hI ?_)))
    all_goals
      rintro s ⟨h1, h2, h3, h4⟩ q hq act ha i hi
      rcases hob : s.regs .nat [p.BT] "block_offset" with _ | ob
      · simp [storeActive, evalOp, eval_ed0, eval_ed1, hob] at ha
      simp [storeActive, evalOp, eval_ed0, eval_ed1, hob] at ha
      subst ha
      simp [Tile.remap, ComparableDType.lt, h4 _ hob] at hi
    · rw [h1 q hq i]
      exact Or.inl ⟨Or.inl rfl, i.1, i.2.1, i.1.isLt, i.2.1.isLt, hi, rfl⟩
    · rw [h2 q hq i]
      exact Or.inl ⟨Or.inr rfl, i.2.1, i.1, i.2.1.isLt, i.1.isLt, hi, rfl⟩
    · rw [h3 q hq i]
      exact Or.inr ⟨rfl, i.1, i.2.1, i.1.isLt, i.2.1.isLt, hi, rfl⟩
  · clear h
    refine ⟨?_, ?_, ?_, ?_⟩ <;> intro q hq <;> simp at hq <;> subst hq <;> intro i <;>
      simp [NumericDType.add, NumericDType.mul]
    all_goals rfl

/-! ## Kernel `_bwd_inter_kernel` -/

/-- Three store-free assignments that keep `I`, followed by `rest`. -/
theorem ht_block3 {I : BlockState → Prop} {P : WriteFootprint} {a b c : Stmt} {rest : List Stmt}
    (hblk : ∀ s t, I s → stepStmts [a, b, c] s = some t → I t ∧ t.mem = s.mem)
    (hr : HT I I P rest) : HT I I P (a :: b :: c :: rest) := by
  intro s t hs h
  obtain ⟨u1, h1, g1⟩ := cons_inv h
  obtain ⟨u2, h2, g2⟩ := cons_inv g1
  obtain ⟨u3, h3, g3⟩ := cons_inv g2
  obtain ⟨hi, hm⟩ := hblk s u3 hs (by simp [stepStmts, h1, h2, h3])
  obtain ⟨ht, hw⟩ := hr u3 t hi g3
  refine ⟨ht, fun r o hno => ?_⟩
  rw [← hw r o hno, hm]

/-- Gradient footprint of inter program `x`: every row `r < n` (the store masks
`off_block1 < n`) of slab `x` in `DQ` and `DK` (row width `d`) and in `DV` (row
width `e`). -/
def interFoot (p : Parameters) (x : Nat) : WriteFootprint :=
  fun a =>
    ((a.1 = "queryGradient" ∨ a.1 = "keyGradient") ∧ ∃ r c, r < p.N ∧ c < p.D ∧
      a.2 = x * p.N * p.D + r * p.D + c) ∨
    (a.1 = "valueGradient" ∧ ∃ r c, r < p.N ∧ c < p.E ∧ a.2 = x * p.N * p.E + r * p.E + c)

/-- First phase: the `DQ` pointer rows follow `off_block1`. -/
def inter1Inv (p : Parameters) (x : Nat) (s : BlockState) : Prop :=
  (∀ q b, s.regs .ptr [p.CB, p.D] "DQ_block_ptr" = some q → s.regs .nat [p.CB] "off_block1" = some b →
    ∀ i, q.data i = (("queryGradient" : RegionName), x * p.N * p.D + b.data (i.1, ()) * p.D + i.2.1.val)) ∧
  (∀ v, s.regs .nat [] "qk_offset" = some v → v.data () = x * p.N * p.D) ∧
  (∀ v, s.regs .nat [] "v_offset" = some v → v.data () = x * p.N * p.E)

/-- Registers read by the first-phase inter store. -/
def inter1X : List RegName := ["DQ_block_ptr", "off_block1", "qk_offset", "v_offset"]

theorem inter1Inv_dep (p : Parameters) (x : Nat) : RegDep inter1X (inter1Inv p x) := by
  rintro s t he ⟨h1, h2, h3⟩
  refine ⟨fun q b hq hb => h1 q b ?_ ?_, fun v hv => h2 v ?_, fun v hv => h3 v ?_⟩
  · rw [← he _ (by simp [inter1X])]; exact hq
  · rw [← he _ (by simp [inter1X])]; exact hb
  · rw [← he _ (by simp [inter1X])]; exact hv
  · rw [← he _ (by simp [inter1X])]; exact hv

/-- Second phase: the `DK` and `DV` pointer rows follow `off_block1`. -/
def inter2Inv (p : Parameters) (x : Nat) (s : BlockState) : Prop :=
  (∀ k b, s.regs .ptr [p.D, p.CB] "DK_trans_block_ptr" = some k → s.regs .nat [p.CB] "off_block1" = some b →
    ∀ i, k.data i = (("keyGradient" : RegionName), x * p.N * p.D + b.data (i.2.1, ()) * p.D + i.1.val)) ∧
  (∀ v b, s.regs .ptr [p.CB, p.E] "DV_block_ptr" = some v → s.regs .nat [p.CB] "off_block1" = some b →
    ∀ i, v.data i = (("valueGradient" : RegionName), x * p.N * p.E + b.data (i.1, ()) * p.E + i.2.1.val))

/-- Registers read by the second-phase inter stores. -/
def inter2X : List RegName := ["DK_trans_block_ptr", "DV_block_ptr", "off_block1"]

theorem inter2Inv_dep (p : Parameters) (x : Nat) : RegDep inter2X (inter2Inv p x) := by
  rintro s t he ⟨h1, h2⟩
  refine ⟨fun q b hq hb => h1 q b ?_ ?_, fun q b hq hb => h2 q b ?_ ?_⟩ <;>
    (rw [← he _ (by simp [inter2X])]; assumption)

/-- Row `lightning_attention`, kernel `_bwd_inter_kernel`: a successful run of
program `x` changes memory only inside `interFoot p x`, across both loop
phases. Structural only; no floating-point value is claimed. -/
theorem inter_frame (p : Parameters) {G : Nat} (idx : GridIndex (grid1D G))
    (st t : BlockState)
    (h : exec (interKernel p).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ interFoot p (idx.toPids 0) (r, o) → t.mem r o = st.mem r o := by
  unfold exec at h
  simp only [interKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind] at h
  have hpid : ∀ ax, (st.withGridIndex idx).pids ax = idx.toPids ax := by
    intro ax; simp [BlockState.withGridIndex]
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v0, hv0, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain rfl := ifThen_nil_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v2, hv2, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v3, hv3, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v4, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v5, hv5, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v6, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v7, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v8, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v9, hv9, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v10, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v11, -, rfl⟩ := assign_inv hu
  obtain ⟨u, hl1, hrest⟩ := cons_inv h
  clear hu
  simp [hpid] at hv0
  subst hv0
  simp at hv2 hv3
  subst hv2 hv3
  simp [evalOp, eval_ed0, eval_ed1] at hv5 hv9
  subst hv5 hv9
  clear * - hrest hl1
  refine (fun hw1 => ?_) (hs_forRange (P := interFoot p (idx.toPids 0))
    (inter1Inv_dep p (idx.toPids 0)) rfl ?phase1 _ _ ?inv1 hl1)
  case inv1 =>
    clear hrest
    refine ⟨?_, ?_, ?_⟩
    · intro q b hq hb
      simp at hq hb
      subst hq hb
      intro i
      simp [NumericDType.add, NumericDType.mul]
      rfl
    · intro v hv; simp at hv; subst hv; simp [NumericDType.mul]
    · intro v hv; simp at hv; subst hv; simp [NumericDType.mul]
  case phase1 =>
    clear * -
    have dep := inter1Inv_dep p (idx.toPids 0)
    refine ht_cons (hs_forRange dep rfl ?inner) (ht_keeps dep rfl)
    refine ht_cons (hs_ifThen ?ifb) (ht_block3 ?blk ht_nil)
    case ifb =>
      repeat refine ht_keeps_cons dep rfl ?_
      refine ht_single (hs_store_ref (regDep_regs dep) ?_)
      rintro s ⟨h1, -, -⟩ q hq act ha i hi
      rcases hob : s.regs .nat [p.CB] "off_block1" with _ | ob
      · simp [storeActive, evalOp, eval_ed1, hob] at ha
      simp [storeActive, evalOp, eval_ed1, hob] at ha
      subst ha
      simp [Tile.remap, ComparableDType.lt] at hi
      rw [h1 q ob hq hob i]
      exact Or.inl ⟨Or.inl rfl, _, i.2.1, hi, i.2.1.isLt, rfl⟩
    case blk =>
      rintro s t ⟨h1, h2, h3⟩ hr
      obtain ⟨_, hu, hr⟩ := cons_inv hr
      obtain ⟨w1, hw1, rfl⟩ := assign_inv hu
      obtain ⟨_, hu, hr⟩ := cons_inv hr
      obtain ⟨w2, -, rfl⟩ := assign_inv hu
      have hu := single_run hr
      obtain ⟨w3, hw3, rfl⟩ := assign_inv hu
      rcases hq0 : s.regs .ptr [p.CB, p.D] "DQ_block_ptr" with _ | q0
      · simp [evalOp, hq0] at hw1
      rcases hb0 : s.regs .nat [p.CB] "off_block1" with _ | b0
      · simp [hb0] at hw3
      simp [evalOp, hq0] at hw1
      simp [hb0] at hw3
      subst hw1 hw3
      refine ⟨⟨?_, fun v hv => h2 v (by simpa using hv), fun v hv => h3 v (by simpa using hv)⟩, rfl⟩
      intro q b hq hb i
      simp at hq hb
      subst hq hb
      simp [h1 q0 b0 hq0 hb0, NumericDType.add, NumericDType.mul]
      ring
  clear hl1
  obtain ⟨⟨-, hqk, hvo⟩, hw1⟩ := hw1
  obtain ⟨_, hu, h⟩ := cons_inv hrest
  obtain ⟨w13, hw13, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w14, hw14, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w15, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w16, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w17, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w18, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w19, hw19, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w20, hw20, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w21, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w22, -, rfl⟩ := assign_inv hu
  have hl2 := single_run h
  clear hu h
  rcases hq : u.regs .nat [] "qk_offset" with _ | vq
  · simp [evalOp, hq] at hw19
  rcases hv : u.regs .nat [] "v_offset" with _ | vv
  · simp [evalOp, hv] at hw20
  have hq' := hqk vq hq
  have hv' := hvo vv hv
  simp at hw13
  subst hw13
  simp at hw14
  subst hw14
  simp [evalOp, eval_ed0, eval_ed1, hq] at hw19
  simp [evalOp, eval_ed0, eval_ed1, hv] at hw20
  subst hw19 hw20
  refine (fun hw2 => ?_) (hs_forRangeInt (P := interFoot p (idx.toPids 0))
    (inter2Inv_dep p (idx.toPids 0)) rfl ?phase2 _ _ ?inv2 hl2)
  case inv2 =>
    clear hl2
    refine ⟨?_, ?_⟩
    · intro q b hq hb
      simp at hq hb
      subst hq hb
      intro i
      simp [NumericDType.add, NumericDType.mul, hq']
      calc _ = idx.toPids 0 * p.N * p.D + p.NT * p.BT * p.D + i.2.1.val * p.D + i.1.val := rfl
        _ = _ := by ring
    · intro q b hq hb
      simp at hq hb
      subst hq hb
      intro i
      simp [NumericDType.add, NumericDType.mul, hv']
      calc _ = idx.toPids 0 * p.N * p.E + p.NT * p.BT * p.E + i.1.val * p.E + i.2.1.val := rfl
        _ = _ := by ring
  case phase2 =>
    clear * -
    have dep := inter2Inv_dep p (idx.toPids 0)
    refine ht_keeps_cons dep rfl (ht_cons (hs_forRangeInt dep rfl ?inner2) (ht_keeps dep rfl))
    refine ht_keeps_cons dep rfl (ht_keeps_cons dep rfl (ht_keeps_cons dep rfl
      (ht_block3 ?blk2 (ht_single (hs_ifThen ?ifb2)))))
    case ifb2 =>
      repeat refine ht_keeps_cons dep rfl ?_
      refine ht_cons (hs_store_ref (regDep_regs dep) ?_) (ht_single (hs_store_ref (regDep_regs dep) ?_))
      all_goals
        rintro s ⟨h1, h2⟩ q hq act ha i hi
        rcases hob : s.regs .nat [p.CB] "off_block1" with _ | ob
        · simp [storeActive, evalOp, eval_ed0, eval_ed1, hob] at ha
        simp [storeActive, evalOp, eval_ed0, eval_ed1, hob] at ha
        subst ha
        simp [Tile.remap, ComparableDType.lt] at hi
      · rw [h1 q ob hq hob i]
        exact Or.inl ⟨Or.inr rfl, _, i.1, hi, i.1.isLt, rfl⟩
      · rw [h2 q ob hq hob i]
        exact Or.inr ⟨rfl, _, i.2.1, hi, i.2.1.isLt, rfl⟩
    case blk2 =>
      rintro s t ⟨h1, h2⟩ hr
      obtain ⟨_, hu, hr⟩ := cons_inv hr
      obtain ⟨w1, hw1, rfl⟩ := assign_inv hu
      obtain ⟨_, hu, hr⟩ := cons_inv hr
      obtain ⟨w2, hw2, rfl⟩ := assign_inv hu
      have hu := single_run hr
      obtain ⟨w3, hw3, rfl⟩ := assign_inv hu
      rcases hk0 : s.regs .ptr [p.D, p.CB] "DK_trans_block_ptr" with _ | k0
      · simp [evalOp, hk0] at hw1
      rcases hv0 : s.regs .ptr [p.CB, p.E] "DV_block_ptr" with _ | v0
      · simp [evalOp, hv0] at hw2
      rcases hb0 : s.regs .nat [p.CB] "off_block1" with _ | b0
      · simp [evalOp, hb0] at hw3
      simp [evalOp, hk0] at hw1
      simp [evalOp, hv0] at hw2
      simp [evalOp, hb0] at hw3
      obtain ⟨hge, rfl⟩ := hw3
      subst hw1 hw2
      have hge' : ∀ a, p.CB ≤ b0.data (a, ()) := fun a => hge a () (TileShape.mem_allIndices _ _)
      refine ⟨⟨?_, ?_⟩, rfl⟩
      · intro q b hq hb i
        simp at hq hb
        subst hq hb
        simp [h1 k0 b0 hk0 hb0, NumericDType.sub, NumericDType.mul]
        have := hge' i.2.1
        generalize b0.data (i.2.1, ()) = r at this ⊢
        obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le this
        rw [Nat.add_sub_cancel_left]
        exact Nat.sub_eq_of_eq_add (by ring)
      · intro q b hq hb i
        simp at hq hb
        subst hq hb
        simp [h2 v0 b0 hv0 hb0, NumericDType.sub, NumericDType.mul]
        have := hge' i.1
        generalize b0.data (i.1, ()) = r at this ⊢
        obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le this
        rw [Nat.add_sub_cancel_left]
        exact Nat.sub_eq_of_eq_add (by ring)
  intro r o hno
  rw [← hw2.2 r o hno]
  simp only [BlockState.setReg_mem]
  rw [← hw1 r o hno]
  simp [BlockState.withGridIndex]

/-! ## Footprint facts -/

theorem row_lt {y B c G E : Nat} (hy : y < G) (hc : c < B) (hG : G * B ≤ E) : y * B + c < E := by
  have : (y + 1) * B ≤ G * B := Nat.mul_le_mul_right B hy
  rw [Nat.succ_mul] at this
  omega

theorem fwd_foot_disjoint (p : Parameters) {G0 G1 : Nat} (hG1 : G1 * p.BM ≤ p.E)
    (i j : GridIndex (grid2D G0 G1)) (hij : i ≠ j) (a : MemCellAddr) :
    fwdFoot p (i.toPids 0) (i.toPids 1) a → fwdFoot p (j.toPids 0) (j.toPids 1) a → False := by
  rintro ⟨-, r, c, hr, hc, he⟩ ⟨-, r', c', hr', hc', he'⟩
  have h1 := row_lt (grid2D_pid1_lt i) hc hG1
  have h2 := row_lt (grid2D_pid1_lt j) hc' hG1
  have e : i.toPids 0 * (p.N * p.E) + r * p.E + (i.toPids 1 * p.BM + c) =
      j.toPids 0 * (p.N * p.E) + r' * p.E + (j.toPids 1 * p.BM + c') :=
    calc _ = i.toPids 0 * p.N * p.E + i.toPids 1 * p.BM + c + r * p.E := by ring
      _ = a.2 := he.symm
      _ = _ := he'
      _ = _ := by ring
  obtain ⟨e0, -, e2⟩ := bhd_inj hr h1 hr' h2 e
  exact hij (grid2D_ext e0 (mr_inj hc hc' e2).1)

theorem fwd_foot_inBounds (p : Parameters) {G0 G1 : Nat} (hG1 : G1 * p.BM ≤ p.E)
    (idx : GridIndex (grid2D G0 G1)) (a : MemCellAddr)
    (ha : fwdFoot p (idx.toPids 0) (idx.toPids 1) a) :
    a.1 = "output" ∧ a.2 < G0 * (p.N * p.E) := by
  obtain ⟨h1, r, c, hr, hc, he⟩ := ha
  refine ⟨h1, ?_⟩
  have e : a.2 = idx.toPids 0 * (p.N * p.E) + r * p.E + (idx.toPids 1 * p.BM + c) := by
    rw [he]; ring
  rw [e]
  exact bhd_lt (grid2D_pid0_lt idx) hr (row_lt (grid2D_pid1_lt idx) hc hG1)

theorem region_ne {a : MemCellAddr} {R R' : RegionName} (hRR : R ≠ R') (h : a.1 = R) (h' : a.1 = R') :
    False := hRR (h.symm.trans h')

theorem intra_addr_inj {N D BT x y i c x' y' i' c' : Nat} (hi : i < BT) (hc : c < D) (hr : y * BT + i < N)
    (hi' : i' < BT) (hc' : c' < D) (hr' : y' * BT + i' < N)
    (e : x * N * D + (y * BT + i) * D + c = x' * N * D + (y' * BT + i') * D + c') : x = x' ∧ y = y' := by
  have e' : x * (N * D) + (y * BT + i) * D + c = x' * (N * D) + (y' * BT + i') * D + c' := by
    rw [← Nat.mul_assoc, ← Nat.mul_assoc]; exact e
  obtain ⟨e0, e1, -⟩ := bhd_inj hr hc hr' hc' e'
  exact ⟨e0, (mr_inj hi hi' e1).1⟩

theorem intra_foot_disjoint (p : Parameters) {G0 G1 : Nat}
    (i j : GridIndex (grid2D G0 G1)) (hij : i ≠ j) (a : MemCellAddr) :
    intraFoot p (i.toPids 0) (i.toPids 1) a → intraFoot p (j.toPids 0) (j.toPids 1) a → False := by
  rintro (⟨hR, x, c, hx, hc, hr, he⟩ | ⟨hR, x, c, hx, hc, hr, he⟩) (⟨hR', x', c', hx', hc', hr', he'⟩ | ⟨hR', x', c', hx', hc', hr', he'⟩)
  · obtain ⟨e0, e1⟩ := intra_addr_inj hx hc hr hx' hc' hr' (he.symm.trans he')
    exact hij (grid2D_ext e0 e1)
  · rcases hR with hR | hR <;> exact region_ne (by decide) hR hR'
  · rcases hR' with hR' | hR' <;> exact region_ne (by decide) hR hR'
  · obtain ⟨e0, e1⟩ := intra_addr_inj hx hc hr hx' hc' hr' (he.symm.trans he')
    exact hij (grid2D_ext e0 e1)

theorem intra_foot_inBounds (p : Parameters) {G0 G1 : Nat} (idx : GridIndex (grid2D G0 G1))
    (a : MemCellAddr) (ha : intraFoot p (idx.toPids 0) (idx.toPids 1) a) :
    ((a.1 = "queryGradient" ∨ a.1 = "keyGradient") ∧ a.2 < G0 * (p.N * p.D)) ∨
      (a.1 = "valueGradient" ∧ a.2 < G0 * (p.N * p.E)) := by
  rcases ha with ⟨hR, i, c, hi, hc, hr, he⟩ | ⟨hR, i, c, hi, hc, hr, he⟩
  · refine Or.inl ⟨hR, ?_⟩
    rw [he, Nat.mul_assoc]
    exact bhd_lt (grid2D_pid0_lt idx) hr hc
  · refine Or.inr ⟨hR, ?_⟩
    rw [he, Nat.mul_assoc]
    exact bhd_lt (grid2D_pid0_lt idx) hr hc

theorem inter_foot_disjoint (p : Parameters) {G : Nat}
    (i j : GridIndex (grid1D G)) (hij : i ≠ j) (a : MemCellAddr) :
    interFoot p (i.toPids 0) a → interFoot p (j.toPids 0) a → False := by
  rintro (⟨hR, r, c, hr, hc, he⟩ | ⟨hR, r, c, hr, hc, he⟩) (⟨hR', r', c', hr', hc', he'⟩ | ⟨hR', r', c', hr', hc', he'⟩)
  · have e := he.symm.trans he'
    rw [Nat.mul_assoc, Nat.mul_assoc] at e
    exact hij (grid1D_ext (bhd_inj hr hc hr' hc' e).1)
  · rcases hR with hR | hR <;> exact region_ne (by decide) hR hR'
  · rcases hR' with hR' | hR' <;> exact region_ne (by decide) hR hR'
  · have e := he.symm.trans he'
    rw [Nat.mul_assoc, Nat.mul_assoc] at e
    exact hij (grid1D_ext (bhd_inj hr hc hr' hc' e).1)

theorem inter_foot_inBounds (p : Parameters) {G : Nat} (idx : GridIndex (grid1D G))
    (a : MemCellAddr) (ha : interFoot p (idx.toPids 0) a) :
    ((a.1 = "queryGradient" ∨ a.1 = "keyGradient") ∧ a.2 < G * (p.N * p.D)) ∨
      (a.1 = "valueGradient" ∧ a.2 < G * (p.N * p.E)) := by
  rcases ha with ⟨hR, r, c, hr, hc, he⟩ | ⟨hR, r, c, hr, hc, he⟩
  · refine Or.inl ⟨hR, ?_⟩
    rw [he, Nat.mul_assoc]
    exact bhd_lt (grid1D_pid_lt idx) hr hc
  · refine Or.inr ⟨hR, ?_⟩
    rw [he, Nat.mul_assoc]
    exact bhd_lt (grid1D_pid_lt idx) hr hc

/-! ## Row `lightning_attention`: structural theorems -/

/-- Row `lightning_attention`, kernel `_fwd_kernel` on grid `(G0, G1)` with
`G1 * BLOCK_MODEL ≤ e` (the host launches `cdiv(e, BLOCK_MODEL)` channel blocks
with `BLOCK_MODEL` dividing the power-of-two `e`): write-disjointness across
programs, the whole-grid lift, and in-bounds writes below `G0 * n * e`. The
store mask `off_block < n` is the row conjunct of `fwdFoot`. Structural only;
FP value waits for upstream. -/
theorem lightning_attention_fwd_structural (p : Parameters) (G0 G1 : Nat) (hG1 : G1 * p.BM ≤ p.E)
    (st : BlockState) :
    GridStructural (forwardKernel p).toAlgKernel (grid2D G0 G1)
        (fun idx => fwdFoot p (idx.toPids 0) (idx.toPids 1)) st ∧
      (∀ (idx : GridIndex (grid2D G0 G1)) a, fwdFoot p (idx.toPids 0) (idx.toPids 1) a →
        a.1 = "output" ∧ a.2 < G0 * (p.N * p.E)) :=
  ⟨gridStructural_of (fun idx t h => fwd_frame p idx st t h) (fwd_foot_disjoint p hG1),
    fwd_foot_inBounds p hG1⟩

/-- Row `lightning_attention`, kernel `_bwd_intra_kernel` on grid `(G0, G1)`:
write-disjointness across programs, the whole-grid lift, and in-bounds writes
below `G0 * n * d` (`DQ`, `DK`) and `G0 * n * e` (`DV`). The store masks
`block_offset < n` are the row conjuncts of `intraFoot`. Structural only; FP
value waits for upstream. -/
theorem lightning_attention_bwd_intra_structural (p : Parameters) (G0 G1 : Nat) (st : BlockState) :
    GridStructural (intraKernel p).toAlgKernel (grid2D G0 G1)
        (fun idx => intraFoot p (idx.toPids 0) (idx.toPids 1)) st ∧
      (∀ (idx : GridIndex (grid2D G0 G1)) a, intraFoot p (idx.toPids 0) (idx.toPids 1) a →
        ((a.1 = "queryGradient" ∨ a.1 = "keyGradient") ∧ a.2 < G0 * (p.N * p.D)) ∨
          (a.1 = "valueGradient" ∧ a.2 < G0 * (p.N * p.E))) :=
  ⟨gridStructural_of (fun idx t h => intra_frame p idx st t h) (intra_foot_disjoint p),
    intra_foot_inBounds p⟩

/-- Row `lightning_attention`, kernel `_bwd_inter_kernel` on grid `G`: the
stores inside the ascending and the descending loops write only rows `r < n`
of the program's own slab (the store masks `off_block1 < n`; the descending
`off_block1 -= CBLOCK` is checked lane-wise, so a successful run never
underflows). Write-disjointness across programs, the whole-grid lift, and
in-bounds writes below `G * n * d` and `G * n * e`. Structural only; FP value
waits for upstream. -/
theorem lightning_attention_bwd_inter_structural (p : Parameters) (G : Nat) (st : BlockState) :
    GridStructural (interKernel p).toAlgKernel (grid1D G) (fun idx => interFoot p (idx.toPids 0)) st ∧
      (∀ (idx : GridIndex (grid1D G)) a, interFoot p (idx.toPids 0) a →
        ((a.1 = "queryGradient" ∨ a.1 = "keyGradient") ∧ a.2 < G * (p.N * p.D)) ∨
          (a.1 = "valueGradient" ∧ a.2 < G * (p.N * p.E))) :=
  ⟨gridStructural_of (fun idx t h => inter_frame p idx st t h) (inter_foot_disjoint p),
    inter_foot_inBounds p⟩

/-- Row `lightning_attention`, between kernels: the forward output and the
three gradient buffers are distinct, so the forward kernel and either backward
kernel write disjoint cells for every pair of programs. -/
theorem lightning_attention_fwd_bwd_disjoint (p : Parameters) (x y x' y' : Nat) (a : MemCellAddr) :
    (fwdFoot p x y a → intraFoot p x' y' a → False) ∧ (fwdFoot p x y a → interFoot p x' a → False) := by
  refine ⟨?_, ?_⟩ <;> rintro ⟨h1, -⟩ (⟨h2 | h2, -⟩ | ⟨h2, -⟩) <;> exact region_ne (by decide) h1 h2

/-- Row `lightning_attention`, between the two backward kernels: they are not
write-disjoint. The inter kernel adds into `DQ`, `DK` and `DV` after the host
launches the intra kernel, and every cell it writes is a cell of some intra
program `(x, y)` with `y < NUM_BLOCK` when `n ≤ NUM_BLOCK * BLOCK` (the host's
`NUM_BLOCK = cdiv(n, BLOCK)`). -/
theorem lightning_attention_inter_within_intra (p : Parameters) (hN : p.N ≤ p.NT * p.BT) (hBT : 0 < p.BT)
    (x : Nat) (a : MemCellAddr) (ha : interFoot p x a) : ∃ y, y < p.NT ∧ intraFoot p x y a := by
  have hdiv : ∀ r, r < p.N → r / p.BT < p.NT ∧ r / p.BT * p.BT + r % p.BT = r := fun r hr =>
    ⟨(Nat.div_lt_iff_lt_mul hBT).mpr (by omega), by rw [Nat.mul_comm]; exact Nat.div_add_mod r p.BT⟩
  rcases ha with ⟨hR, r, c, hr, hc, he⟩ | ⟨hR, r, c, hr, hc, he⟩
  · obtain ⟨h1, h2⟩ := hdiv r hr
    exact ⟨r / p.BT, h1, Or.inl ⟨hR, r % p.BT, c, Nat.mod_lt _ hBT, hc, by rw [h2]; exact hr,
      by rw [h2]; exact he⟩⟩
  · obtain ⟨h1, h2⟩ := hdiv r hr
    exact ⟨r / p.BT, h1, Or.inr ⟨hR, r % p.BT, c, Nat.mod_lt _ hBT, hc, by rw [h2]; exact hr,
      by rw [h2]; exact he⟩⟩

/-! ## Premise and footprint witnesses

Concrete parameters satisfy every premise above, each footprint is not empty
(a named program owns a named cell that its neighbour does not), and a row at
`n` is excluded by the mask conjunct. These witnesses do not show that a
program runs; the frame theorems hold for every successful run. -/

/-- `b = h = 1`, `n = 3`, `d = e = 2`, `BLOCK = 2`, `BLOCK_MODEL = 1`,
`NUM_BLOCK = cdiv(3, 2) = 2`, `CBLOCK = 1`, `NUM_CBLOCK = 2`. -/
def p0 : Parameters := ⟨1, 1, 3, 2, 2, 2, 1, 2, 1, 2⟩

theorem witness_footprints :
    (2 * p0.BM ≤ p0.E ∧ p0.N ≤ p0.NT * p0.BT ∧ 0 < p0.BT) ∧
    fwdFoot p0 0 1 ("output", 1) ∧ ¬ fwdFoot p0 0 0 ("output", 1) ∧ ¬ fwdFoot p0 0 0 ("output", 6) ∧
    intraFoot p0 0 1 ("queryGradient", 4) ∧ ¬ intraFoot p0 0 0 ("queryGradient", 4) ∧
      ¬ intraFoot p0 0 1 ("queryGradient", 6) ∧
    interFoot p0 1 ("valueGradient", 6) ∧ ¬ interFoot p0 0 ("valueGradient", 6) := by
  refine ⟨by decide, ⟨rfl, 0, 0, by decide, by decide, by decide⟩, ?_, ?_,
    Or.inl ⟨Or.inl rfl, 0, 0, by decide, by decide, by decide, by decide⟩, ?_, ?_,
    Or.inr ⟨rfl, 0, 0, by decide, by decide, by decide⟩, ?_⟩
  · rintro ⟨-, r, c, hr, hc, he⟩
    simp [p0] at hr hc he
    omega
  · rintro ⟨-, r, c, hr, hc, he⟩
    simp [p0] at hr hc he
    omega
  · rintro (⟨-, i, c, hi, hc, hr, he⟩ | ⟨h, -⟩)
    · simp [p0] at hi hc hr he
      omega
    · exact region_ne (by decide) rfl h
  · rintro (⟨-, i, c, hi, hc, hr, he⟩ | ⟨h, -⟩)
    · simp [p0] at hi hc hr he
      omega
    · exact region_ne (by decide) rfl h
  · rintro (⟨h | h, -⟩ | ⟨-, r, c, hr, hc, he⟩)
    · exact region_ne (by decide) rfl h
    · exact region_ne (by decide) rfl h
    · simp [p0] at hr hc he
      omega

/-! ## Audits -/

#axiomsClean fwd_frame

#axiomsClean lightning_attention_fwd_structural

#axiomsClean intra_frame

#axiomsClean lightning_attention_bwd_intra_structural

#axiomsClean inter_frame

#axiomsClean lightning_attention_bwd_inter_structural

#axiomsClean lightning_attention_fwd_bwd_disjoint

#axiomsClean lightning_attention_inter_within_intra

#axiomsClean witness_footprints

/--
info: Trust assumptions used by fwd_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions fwd_frame

/--
info: Trust assumptions used by lightning_attention_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions lightning_attention_fwd_structural

/--
info: Trust assumptions used by intra_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions intra_frame

/--
info: Trust assumptions used by lightning_attention_bwd_intra_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions lightning_attention_bwd_intra_structural

/--
info: Trust assumptions used by inter_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions inter_frame

/--
info: Trust assumptions used by lightning_attention_bwd_inter_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions lightning_attention_bwd_inter_structural

/--
info: Trust assumptions used by lightning_attention_fwd_bwd_disjoint:
  none
-/
#guard_msgs in
#print_trust_assumptions lightning_attention_fwd_bwd_disjoint

/--
info: Trust assumptions used by lightning_attention_inter_within_intra:
  none
-/
#guard_msgs in
#print_trust_assumptions lightning_attention_inter_within_intra

/--
info: Trust assumptions used by witness_footprints:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_footprints

end VeriTile.Bench.Equiv.Examples.StructuralAttnLightning
