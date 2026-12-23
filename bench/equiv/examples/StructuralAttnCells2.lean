import bench.equiv.examples.StructuralAttnCells
import bench.tritonbench_g.parallel_attention.Kernels
import bench.tritonbench_g.triton_attention.Kernels
import bench.tritonbench_g.parallel_retention_attention.Kernels
import VeriTile.Triton.Float.SignedCast

/-! # Cell-level structural Triton proofs for the remaining attention kernels (#2693)

Structural parts only; no floating-point value is claimed. Floating-point
payloads stay opaque: no theorem here says anything about the value that a
program stores. The final floating-point value waits for upstream.

`StructuralAttnCells` covers `mixed_sparse_attention` and three
`triton_attention` kernels. This file proves the same four cell-level parts
for the nine kernels that kept only the region write frame of
`StructuralAttnMulti`:
1. a per-program write frame on an explicit cell footprint; boundary-checked
   rows and columns are conjuncts of the footprint;
2. write-disjointness across the programs of one launch;
3. in-bounds writes below a bound implied by the launch grid and strides;
4. the whole-grid lift (`GridStructural`).

Covered: the `triton_attention` kernel `_bwd_kernel` (its `dq` store sits in
the inner loop, through an unchecked block pointer that the outer loop rewinds
with a signed advance); the four `parallel_attention` kernels
(`parallel_rebased_fwd_kernel`, `parallel_rebased_bwd_kernel` and their fused
variants); the four `parallel_retention_attention` kernels
(`parallel_retention_fwd_kernel`, `parallel_retention_bwd_kernel`, which
inlines `_parallel_retention_bwd_dq` and `_parallel_retention_bwd_dkv`, and
their fused variants). Each row also has premise and footprint witnesses.

The retention kernels compute block offsets in `tl.int32`; the footprints use
the wrapped offsets (`w32`), and the disjointness and bound theorems assume the
offsets do not wrap.
-/

namespace VeriTile.Bench.Equiv.Examples.StructuralAttnCells2

open VeriTile.Triton
open VeriTile.Bench.Equiv.Examples.StructuralAttnChunk
open VeriTile.Bench.Equiv.Examples.StructuralAttnLightning

set_option maxRecDepth 100000

/-! ### Shared helpers -/

@[simp] theorem bop_scalar {d : TileDType} (op : TileCarrier d → TileCarrier d → TileCarrier d) (a b : TileCarrier d) :
    Tile.bop op Broadcast.nil (Tile.scalar a) (Tile.scalar b) = Tile.scalar (op a b) := rfl

/-- Four scalar address registers hold `c`, `b`, `k`, `v`. -/
def pInv (c b k v : Nat) (s : BlockState) : Prop :=
  s.regs .nat [] "i_c" = some (Tile.scalar c) ∧ s.regs .nat [] "i_bh" = some (Tile.scalar b) ∧
    s.regs .nat [] "i_k" = some (Tile.scalar k) ∧ s.regs .nat [] "i_v" = some (Tile.scalar v)

def pX0 : List RegName := ["i_c", "i_bh", "i_k", "i_v"]

def pX : List RegName := ["i_c", "i_bh", "i_k", "i_v", "p_o", "p_z"]

theorem regDep_mono {X Y : List RegName} {I : BlockState → Prop} (hXY : ∀ n ∈ X, n ∈ Y) (h : RegDep X I) :
    RegDep Y I := fun s t he hs => h s t (fun n hn => he n (hXY n hn)) hs

theorem pInv_dep0 (c b k v : Nat) : RegDep pX0 (pInv c b k v) := by
  rintro s t he ⟨h1, h2, h3, h4⟩
  refine ⟨?_, ?_, ?_, ?_⟩ <;> (rw [he _ (by simp [pX0])]; assumption)

theorem pInv_dep (c b k v : Nat) : RegDep pX (pInv c b k v) :=
  regDep_mono (by simp [pX0, pX]) (pInv_dep0 c b k v)

/-- A checked block-pointer store through a register holding `bpTile`. -/
theorem hs_bp {I : BlockState → Prop} {P : WriteFootprint} {d : TileDType} {BK BV : Nat} {n : RegName}
    {vv : Op d [BK, BV]} {R : RegionName} {base K V s0 s1 o0 o1 : Nat}
    (hI : ∀ s t, t.regs = s.regs → I s → I t)
    (hr : ∀ s, I s → s.regs .blockPtr [BK, BV] n = some (bpTile R base K V BK BV s0 s1 o0 o1))
    (hP : ∀ a, tileFoot R base K V BK BV s0 s1 o0 o1 a → P a) :
    HS I I P (.store d [BK, BV] (.blockPtr (Op.ref .blockPtr [BK, BV] n) [0, 1]) vv .none) := by
  intro s t hs h
  obtain ⟨hreg, hw⟩ := bp_store n vv (hr s hs) h
  exact ⟨hI s t hreg hs, BlockState.writeWithin_mono hP hw⟩

/-- A cell `X * sh + row * st + col * sd` with `row < T`, `col < V` under the
nested strides `0 < sd`, `V * sd ≤ st`, `T * st ≤ sh` determines `X`, `row`
and `col`. -/
theorem hrc_inj {sh st sd T V X row col X' row' col' : Nat} (hsd : 0 < sd) (hV : V * sd ≤ st)
    (hT : T * st ≤ sh) (hrow : row < T) (hcol : col < V) (hrow' : row' < T) (hcol' : col' < V)
    (e : X * sh + row * st + col * sd = X' * sh + row' * st + col' * sd) :
    X = X' ∧ row = row' ∧ col = col' := by
  have hc : ∀ x, x < V → x * sd < st := fun x hx =>
    lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hx hsd) hV
  have hr : ∀ x y, x < T → y < V → x * st + y * sd < sh := fun x y hx hy =>
    calc x * st + y * sd < x * st + st := by have := hc y hy; omega
      _ = (x + 1) * st := by rw [Nat.succ_mul]
      _ ≤ T * st := Nat.mul_le_mul_right _ hx
      _ ≤ sh := hT
  obtain ⟨e1, e2⟩ := mr_inj (hr _ _ hrow hcol) (hr _ _ hrow' hcol') (by simpa [Nat.add_assoc] using e)
  obtain ⟨e3, e4⟩ := mr_inj (hc _ hcol) (hc _ hcol') e2
  exact ⟨e1, e3, Nat.eq_of_mul_eq_mul_right hsd e4⟩

/-- The same cell lies below `N * sh` when `X < N`. -/
theorem hrc_lt {sh st sd T V X row col N : Nat} (hsd : 0 < sd) (hV : V * sd ≤ st) (hT : T * st ≤ sh)
    (hX : X < N) (hrow : row < T) (hcol : col < V) : X * sh + row * st + col * sd < N * sh := by
  have hc : col * sd < st := lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hcol hsd) hV
  have hr : row * st + col * sd < sh :=
    calc row * st + col * sd < row * st + st := by omega
      _ = (row + 1) * st := by rw [Nat.succ_mul]
      _ ≤ T * st := Nat.mul_le_mul_right _ hrow
      _ ≤ sh := hT
  calc X * sh + row * st + col * sd = X * sh + (row * st + col * sd) := by omega
    _ < X * sh + sh := by omega
    _ = (X + 1) * sh := by rw [Nat.succ_mul]
    _ ≤ N * sh := Nat.mul_le_mul_right _ hX

/-- A head index `b + BH * k` with `b < BH` determines `b` and `k`. -/
theorem head_inj {BH b k b' k' : Nat} (hb : b < BH) (hb' : b' < BH) (e : b + BH * k = b' + BH * k') :
    b = b' ∧ k = k' := by
  obtain ⟨e1, e2⟩ := mr_inj hb hb' (show k * BH + b = k' * BH + b' by
    rw [Nat.mul_comm k, Nat.mul_comm k', Nat.add_comm, e, Nat.add_comm])
  exact ⟨e2, e1⟩

theorem head_lt {BH NK b k : Nat} (hb : b < BH) (hk : k < NK) : b + BH * k < BH * NK :=
  calc b + BH * k < BH + BH * k := by omega
    _ = BH * (k + 1) := by ring
    _ ≤ BH * NK := Nat.mul_le_mul_left _ hk

/-- `i_kv` is determined by `i_kv // NV` and `i_kv % NV`. -/
theorem kv_ext {NV x y : Nat} (h1 : x / NV = y / NV) (h2 : x % NV = y % NV) : x = y := by
  rw [← Nat.div_add_mod x NV, ← Nat.div_add_mod y NV, h1, h2]

theorem kv_div_lt {NV NK G0 x : Nat} (hx : x < G0) (hG0 : G0 ≤ NK * NV) : x / NV < NK := by
  rcases Nat.eq_zero_or_pos NV with h | h
  · subst h; simp at hG0; omega
  · exact (Nat.div_lt_iff_lt_mul h).mpr (lt_of_lt_of_le hx hG0)

/-! ## Row `parallel_attention` -/

section ParallelAttention

open VeriTile.Bench.Repairs.ParallelAttentionKernel

/-- Footprint of forward program `(k, v, c, b)` (with `i_k = k`, `i_v = v`):
the checked `BTL × BV` tile of `o` at head `b + B * H * k`, rows `c * BTL`,
columns `v * BV`, and, only when `v = 0`, the masked `z` lanes
`c * BTL + r < T` of row `b + B * H * k`. -/
def pfFoot (o z : RegionName) (s_vo_h s_vo_t s_vo_d BH T V BTL BV k v c b : Nat) : WriteFootprint :=
  fun a => tileFoot o ((b + BH * k) * s_vo_h) T V BTL BV s_vo_t s_vo_d (c * BTL) (v * BV) a ∨
    (v = 0 ∧ a.1 = z ∧ ∃ r, r < BTL ∧ c * BTL + r < T ∧ a.2 = (b + BH * k) * T + (c * BTL + r))

/-- After `p_o` is assigned. -/
def pfJ1 (o : RegionName) (s_vo_h s_vo_t s_vo_d BH T V BTL BV k v c b : Nat) (s : BlockState) : Prop :=
  pInv c b k v s ∧ s.regs .blockPtr [BTL, BV] "p_o" =
    some (bpTile o ((b + BH * k) * s_vo_h) T V BTL BV s_vo_t s_vo_d (c * BTL) (v * BV))

/-- After `p_z` is assigned. -/
def pfJ2 (o z : RegionName) (s_vo_h s_vo_t s_vo_d BH T V BTL BV k v c b : Nat) (s : BlockState) : Prop :=
  pfJ1 o s_vo_h s_vo_t s_vo_d BH T V BTL BV k v c b s ∧ ∃ pz : Tile .ptr [BTL],
    s.regs .ptr [BTL] "p_z" = some pz ∧ ∀ i, pz.data i = (z, (b + BH * k) * T + (c * BTL + i.1.val))

set_option hygiene false in
/-- Shared frame proof of the two `parallel_attention` forward kernels. -/
macro "pf_frame_tac" : tactic => `(tactic| (
  obtain ⟨s0, h0, h⟩ := cons_inv h
  obtain ⟨hm0, r1, r2, r3⟩ := cl_prefix "i_kv" "i_c" "i_bh" idx st s0 (by decide) (by decide) (by decide) h0
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w0, hw0, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w1, hw1, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w2, hw2, rfl⟩ := assign_inv hu
  clear hu h0
  simp at hw0
  subst hw0
  simp [evalOp, r1, NumericDType.add, NumericDType.sub, NumericDType.div, IntegralDType.floorDiv,
    IntegralDType.mod] at hw1 hw2
  by_cases hNV : ¬BV = 0 ∧ BV ≤ V + BV - 1
  swap
  · simp [hNV] at hw1
  simp [hNV, IntegralDType.floorDiv, IntegralDType.mod] at hw1 hw2
  subst hw1 hw2
  refine (fun hw => ?_) (HT_run (P := pfFoot o z s_vo_h s_vo_t s_vo_d (B * H) T V BTL BV
      (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2))
    (I := pInv (idx.toPids 1) (idx.toPids 2) (idx.toPids 0 / ((V + BV - 1) / BV))
      (idx.toPids 0 % ((V + BV - 1) / BV))) (J := fun _ => True) ?_ _ _ ?_ h)
  · intro r o' hno
    rw [← hw.2 r o' hno]
    simp [hm0, BlockState.withGridIndex]
  · clear h
    repeat refine ht_keeps_cons (pInv_dep _ _ _ _) rfl ?_
    refine ht_cons (J := pfJ1 o s_vo_h s_vo_t s_vo_d (B * H) T V BTL BV
      (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2)) (hs_assign ?_) ?_
    · rintro s w hs hw
      obtain ⟨h1, h2, h3, h4⟩ := hs
      simp [evalOp, h1, h2, h3, h4, NumericDType.add, NumericDType.mul] at hw
      subst hw
      refine ⟨regDep_setReg (pInv_dep0 _ _ _ _) rfl s _ _ _ ⟨h1, h2, h3, h4⟩, ?_⟩
      simp [BlockState.setReg, bpTile]
    refine ht_cons (J := pfJ2 o z s_vo_h s_vo_t s_vo_d (B * H) T V BTL BV
      (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2)) (hs_assign ?_) ?_
    · rintro s w ⟨⟨h1, h2, h3, h4⟩, h5⟩ hw
      simp [evalOp, h1, h2, h3, h4, NumericDType.add, NumericDType.mul] at hw
      subst hw
      refine ⟨⟨regDep_setReg (pInv_dep0 _ _ _ _) rfl s _ _ _ ⟨h1, h2, h3, h4⟩, ?_⟩, _,
        BlockState.setReg_same _ _ _ _ _, ?_⟩
      · simp [BlockState.setReg, h5]
      · intro i
        simp [NumericDType.add]
        omega
    have hJ2 : ∀ s t : BlockState, t.regs = s.regs → pfJ2 o z s_vo_h s_vo_t s_vo_d (B * H) T V BTL BV
        (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
        (idx.toPids 1) (idx.toPids 2) s → pfJ2 o z s_vo_h s_vo_t s_vo_d (B * H) T V BTL BV
        (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
        (idx.toPids 1) (idx.toPids 2) t := by
      intro s t he hs
      unfold pfJ2 pfJ1 pInv at *
      rw [he]
      exact hs
    refine ht_cons (hs_bp hJ2 (fun s hs => hs.1.2) (fun a ha => Or.inl ha)) ?_
    intro s t' hs hr
    refine ⟨trivial, ?_⟩
    obtain ⟨cv, hcv, ⟨htr, hr⟩ | ⟨-, rfl⟩⟩ := ifThen_inv (single_run hr)
    · have hv0 : idx.toPids 0 % ((V + BV - 1) / BV) = 0 := by
        simp [evalOp, hs.1.1.2.2.2, ComparableDType.eq] at hcv
        subst hcv
        simpa using htr
      refine (ht_single (hs_store_ref hJ2 ?_) s t' hs hr).2
      rintro s ⟨⟨⟨h1, -, -, -⟩, -⟩, pz, hpz, hpzd⟩ q hq act ha i hi
      rw [hpz] at hq
      cases hq
      simp [storeActive, evalOp, h1] at ha
      subst ha
      simp [NumericDType.add, NumericDType.mul, ComparableDType.lt] at hi
      rw [hpzd]
      exact Or.inr ⟨hv0, rfl, i.1, i.1.isLt, hi, rfl⟩
    · exact BlockState.writeWithin_refl _ _
  · refine ⟨?_, ?_, ?_, ?_⟩ <;> simp [BlockState.setReg, r2, r3]
  ))

/-- Row `parallel_attention`, kernel `parallel_rebased_fwd_kernel`: a successful
run of program `(i_kv, i_c, i_bh)` changes memory only inside `pfFoot`, with
`i_k = i_kv // NV` and `i_v = i_kv % NV`, `NV = cdiv(V, BV)`. Both loops load
only. Structural only; no floating-point value is claimed. -/
theorem pf_frame (q k v o z : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (K V BTL BTS BK BV : Nat) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) (st t : BlockState)
    (h : exec (forwardPastedKernel q k v o z s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale
      K V BTL BTS BK BV).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o', ¬ pfFoot o z s_vo_h s_vo_t s_vo_d (B * H) T V BTL BV
      (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2) (r, o') → t.mem r o' = st.mem r o' := by
  unfold exec at h
  simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind, ↓reduceIte] at h
  pf_frame_tac

/-- Row `parallel_attention`, kernel `parallel_rebased_fwd_fused_kernel`: the
same footprint as `pf_frame`. Structural only; no floating-point value is
claimed. -/
theorem pf_fused_frame (q k v o z : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (K V BTL BTS BK BV : Nat) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) (st t : BlockState)
    (h : exec (fusedForwardKernel q k v o z s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale
      K V BTL BTS BK BV).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o', ¬ pfFoot o z s_vo_h s_vo_t s_vo_d (B * H) T V BTL BV
      (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2) (r, o') → t.mem r o' = st.mem r o' := by
  unfold exec at h
  simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind, ↓reduceIte] at h
  pf_frame_tac

/-- Footprint of backward program `(k, v, c, b)`: the checked `BTL × BK` tiles
of `dq` and `dk` at head `b + B * H * v` (rows `c * BTL`, columns `k * BK`), and
the checked `BTL × BV` tile of `dv` at head `b + B * H * k` (rows `c * BTL`,
columns `v * BV`). -/
def pbFoot (dq dk dv : RegionName) (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T K V BTL BK BV k v c b : Nat) :
    WriteFootprint :=
  fun a => tileFoot dq ((b + BH * v) * s_qk_h) T K BTL BK s_qk_t s_qk_d (c * BTL) (k * BK) a ∨
    tileFoot dk ((b + BH * v) * s_qk_h) T K BTL BK s_qk_t s_qk_d (c * BTL) (k * BK) a ∨
    tileFoot dv ((b + BH * k) * s_vo_h) T V BTL BV s_vo_t s_vo_d (c * BTL) (v * BV) a

def pbX : List RegName := ["i_c", "i_bh", "i_k", "i_v", "query_p_dq", "p_dk", "p_dv"]

theorem pInv_depB (c b k v : Nat) : RegDep pbX (pInv c b k v) :=
  regDep_mono (by simp [pX0, pbX]) (pInv_dep0 c b k v)

/-- After `p_dq` is assigned. -/
def pbJ1 (dq : RegionName) (s_qk_h s_qk_t s_qk_d BH T K BTL BK k v c b : Nat) (s : BlockState) : Prop :=
  pInv c b k v s ∧ s.regs .blockPtr [BTL, BK] "query_p_dq" =
    some (bpTile dq ((b + BH * v) * s_qk_h) T K BTL BK s_qk_t s_qk_d (c * BTL) (k * BK))

theorem pbJ1_dep (dq : RegionName) (s_qk_h s_qk_t s_qk_d BH T K BTL BK k v c b : Nat) :
    RegDep pbX (pbJ1 dq s_qk_h s_qk_t s_qk_d BH T K BTL BK k v c b) := by
  rintro s t he ⟨h0, h1⟩
  exact ⟨pInv_depB c b k v s t he h0,
    by rw [he _ (by simp [pbX])]; exact h1⟩

set_option hygiene false in
/-- Shared frame proof of the two `parallel_attention` backward kernels. -/
macro "pb_frame_tac" : tactic => `(tactic| (
  obtain ⟨s0, h0, h⟩ := cons_inv h
  obtain ⟨hm0, r1, r2, r3⟩ := cl_prefix "i_kv" "i_c" "i_bh" idx st s0 (by decide) (by decide) (by decide) h0
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w0, hw0, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w1, hw1, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w2, hw2, rfl⟩ := assign_inv hu
  clear hu h0
  simp at hw0
  subst hw0
  simp [evalOp, r1, NumericDType.add, NumericDType.sub, NumericDType.div] at hw1 hw2
  by_cases hNV : ¬BV = 0 ∧ BV ≤ V + BV - 1
  swap
  · simp [hNV] at hw1
  simp [hNV, IntegralDType.floorDiv, IntegralDType.mod] at hw1 hw2
  subst hw1 hw2
  refine (fun hw => ?_) (HT_run (P := pbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T K V
      BTL BK BV (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2))
    (I := pInv (idx.toPids 1) (idx.toPids 2) (idx.toPids 0 / ((V + BV - 1) / BV))
      (idx.toPids 0 % ((V + BV - 1) / BV))) (J := fun _ => True) ?_ _ _ ?_ h)
  · intro r o' hno
    rw [← hw.2 r o' hno]
    simp [hm0, BlockState.withGridIndex]
  · clear h
    repeat refine ht_keeps_cons (pInv_depB _ _ _ _) rfl ?_
    refine ht_cons (J := pbJ1 dq s_qk_h s_qk_t s_qk_d (B * H) T K BTL BK
      (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2)) (hs_assign ?_) ?_
    · rintro s w hs hw
      obtain ⟨h1, h2, h3, h4⟩ := hs
      simp [evalOp, h1, h2, h3, h4, NumericDType.add, NumericDType.mul] at hw
      subst hw
      exact ⟨regDep_setReg (pInv_dep0 _ _ _ _) rfl s _ _ _ ⟨h1, h2, h3, h4⟩,
        by simp [BlockState.setReg, bpTile]⟩
    refine ht_cons (hs_bp (regDep_regs (pbJ1_dep _ _ _ _ _ _ _ _ _ _ _ _ _)) (fun s hs => hs.2)
      (fun a ha => Or.inl ha)) ?_
    repeat refine ht_keeps_cons (pbJ1_dep _ _ _ _ _ _ _ _ _ _ _ _ _) rfl ?_
    intro s t' hs hr
    refine ⟨trivial, ?_⟩
    obtain ⟨⟨h1, h2, h3, h4⟩, -⟩ := hs
    obtain ⟨_, hu, hr⟩ := cons_inv hr
    obtain ⟨x1, hx1, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, hr⟩ := cons_inv hr
    obtain ⟨x2, hx2, rfl⟩ := assign_inv hu
    obtain ⟨u3, hs3, hr⟩ := cons_inv hr
    have hs4 := single_run hr
    simp [evalOp, h1, h2, h3, h4, NumericDType.add, NumericDType.mul] at hx1
    subst hx1
    simp [evalOp, BlockState.setReg, h1, h2, h3, h4, NumericDType.add, NumericDType.mul] at hx2
    subst hx2
    obtain ⟨hreg, hw3⟩ := bp_store (R := dk)
      (base := (idx.toPids 2 + B * H * (idx.toPids 0 % ((V + BV - 1) / BV))) * s_qk_h) (K := T) (V := K)
      (s0 := s_qk_t) (s1 := s_qk_d) (o0 := idx.toPids 1 * BTL) (o1 := idx.toPids 0 / ((V + BV - 1) / BV) * BK)
      "p_dk" _ (by simp [BlockState.setReg, bpTile]) hs3
    obtain ⟨-, hw4⟩ := bp_store (R := dv)
      (base := (idx.toPids 2 + B * H * (idx.toPids 0 / ((V + BV - 1) / BV))) * s_vo_h) (K := T) (V := V)
      (s0 := s_vo_t) (s1 := s_vo_d) (o0 := idx.toPids 1 * BTL) (o1 := idx.toPids 0 % ((V + BV - 1) / BV) * BV)
      "p_dv" _ (by rw [hreg]; simp [BlockState.setReg, bpTile]) hs4
    intro r o' hno
    rw [← hw4 r o' (fun ha => hno (Or.inr (Or.inr ha))), ← hw3 r o' (fun ha => hno (Or.inr (Or.inl ha)))]
    simp
  · refine ⟨?_, ?_, ?_, ?_⟩ <;> simp [BlockState.setReg, r2, r3]
  ))

/-- Row `parallel_attention`, kernel `parallel_rebased_bwd_kernel` (with the
inlined `_parallel_rebased_bwd_dq` and `_parallel_rebased_bwd_dkv`): a
successful run of program `(i_kv, i_c, i_bh)` changes memory only inside
`pbFoot`, with `i_k = i_kv // NV` and `i_v = i_kv % NV`, `NV = cdiv(V, BV)`.
All loops load only. Structural only; no floating-point value is claimed. -/
theorem pb_frame (q k v «do» dz dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d : Nat) (scale : ℝ)
    (B H T K V BTL BTS BK BV : Nat) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) (st t : BlockState)
    (h : exec (backwardPastedKernel q k v «do» dz dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
      scale B H T K V BTL BTS BK BV).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o', ¬ pbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T K V BTL BK BV
      (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2) (r, o') → t.mem r o' = st.mem r o' := by
  unfold exec at h
  simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind, ↓reduceIte] at h
  pb_frame_tac

/-- Row `parallel_attention`, kernel `parallel_rebased_bwd_fused_kernel`: the
same footprint as `pb_frame`. Structural only; no floating-point value is
claimed. -/
theorem pb_fused_frame (q k v «do» dz dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d : Nat) (scale : ℝ)
    (B H T K V BTL BTS BK BV : Nat) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) (st t : BlockState)
    (h : exec (fusedBackwardKernel q k v «do» dz dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
      scale B H T K V BTL BTS BK BV).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o', ¬ pbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T K V BTL BK BV
      (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2) (r, o') → t.mem r o' = st.mem r o' := by
  unfold exec at h
  simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind, ↓reduceIte] at h
  pb_frame_tac

/-! ### Footprint facts and structural theorems -/

theorem pfFoot_disjoint {o z : RegionName} (hoz : o ≠ z) {s_vo_h s_vo_t s_vo_d BH T V BTL BV G0 G1 G2 : Nat}
    (hG2 : G2 ≤ BH) (hsd : 0 < s_vo_d) (hV : V * s_vo_d ≤ s_vo_t) (hT : T * s_vo_t ≤ s_vo_h)
    (i j : GridIndex (grid3D G0 G1 G2)) (hij : i ≠ j) (a : MemCellAddr) :
    pfFoot o z s_vo_h s_vo_t s_vo_d BH T V BTL BV (i.toPids 0 / ((V + BV - 1) / BV))
      (i.toPids 0 % ((V + BV - 1) / BV)) (i.toPids 1) (i.toPids 2) a →
    pfFoot o z s_vo_h s_vo_t s_vo_d BH T V BTL BV (j.toPids 0 / ((V + BV - 1) / BV))
      (j.toPids 0 % ((V + BV - 1) / BV)) (j.toPids 1) (j.toPids 2) a → False := by
  obtain ⟨-, -, hbi⟩ := grid3D_pid_lt i
  obtain ⟨-, -, hbj⟩ := grid3D_pid_lt j
  rintro (⟨h1, r, c, hr, hc, hrow, hcol, he⟩ | ⟨hv, h1, r, hr, hrow, he⟩)
    (⟨h2, r', c', hr', hc', hrow', hcol', he'⟩ | ⟨hv', h2, r', hr', hrow', he'⟩)
  · obtain ⟨e1, e2, e3⟩ := hrc_inj hsd hV hT hrow hcol hrow' hcol' (he.symm.trans he')
    obtain ⟨eb, ek⟩ := head_inj (by omega) (by omega) e1
    exact hij (grid3D_ext (kv_ext ek (mr_inj hc hc' e3).1) (mr_inj hr hr' e2).1 eb)
  · exact hoz (h1.symm.trans h2)
  · exact hoz (h2.symm.trans h1)
  · obtain ⟨e1, e2⟩ := mr_inj hrow hrow' (he.symm.trans he')
    obtain ⟨eb, ek⟩ := head_inj (by omega) (by omega) e1
    exact hij (grid3D_ext (kv_ext ek (hv.trans hv'.symm)) (mr_inj hr hr' e2).1 eb)

theorem pfFoot_inBounds {o z : RegionName} {s_vo_h s_vo_t s_vo_d BH T V BTL BV G0 G1 G2 NK : Nat}
    (hG0 : G0 ≤ NK * ((V + BV - 1) / BV)) (hG2 : G2 ≤ BH) (hsd : 0 < s_vo_d) (hV : V * s_vo_d ≤ s_vo_t)
    (hT : T * s_vo_t ≤ s_vo_h) (idx : GridIndex (grid3D G0 G1 G2)) (a : MemCellAddr)
    (ha : pfFoot o z s_vo_h s_vo_t s_vo_d BH T V BTL BV (idx.toPids 0 / ((V + BV - 1) / BV))
      (idx.toPids 0 % ((V + BV - 1) / BV)) (idx.toPids 1) (idx.toPids 2) a) :
    (a.1 = o ∧ a.2 < BH * NK * s_vo_h) ∨ (a.1 = z ∧ a.2 < BH * NK * T) := by
  obtain ⟨h0, -, h2⟩ := grid3D_pid_lt idx
  have hX := head_lt (lt_of_lt_of_le h2 hG2) (kv_div_lt h0 hG0)
  rcases ha with ⟨h1, r, c, hr, hc, hrow, hcol, he⟩ | ⟨-, h1, r, hr, hrow, he⟩
  · exact Or.inl ⟨h1, he ▸ hrc_lt hsd hV hT hX hrow hcol⟩
  · exact Or.inr ⟨h1, he ▸ row_lt hX hrow le_rfl⟩

theorem pbFoot_disjoint {dq dk dv : RegionName} (hqv : dq ≠ dv) (hkv : dk ≠ dv)
    {s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T K V BTL BK BV G0 G1 G2 : Nat}
    (hG2 : G2 ≤ BH) (hqd : 0 < s_qk_d) (hK : K * s_qk_d ≤ s_qk_t) (hTq : T * s_qk_t ≤ s_qk_h)
    (hsd : 0 < s_vo_d) (hV : V * s_vo_d ≤ s_vo_t) (hT : T * s_vo_t ≤ s_vo_h)
    (i j : GridIndex (grid3D G0 G1 G2)) (hij : i ≠ j) (a : MemCellAddr) :
    pbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T K V BTL BK BV
      (i.toPids 0 / ((V + BV - 1) / BV)) (i.toPids 0 % ((V + BV - 1) / BV)) (i.toPids 1) (i.toPids 2) a →
    pbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T K V BTL BK BV
      (j.toPids 0 / ((V + BV - 1) / BV)) (j.toPids 0 % ((V + BV - 1) / BV)) (j.toPids 1) (j.toPids 2) a →
    False := by
  obtain ⟨-, -, hbi⟩ := grid3D_pid_lt i
  obtain ⟨-, -, hbj⟩ := grid3D_pid_lt j
  have hq : ∀ {R R' : RegionName},
      tileFoot R ((i.toPids 2 + BH * (i.toPids 0 % ((V + BV - 1) / BV))) * s_qk_h) T K BTL BK s_qk_t s_qk_d
        (i.toPids 1 * BTL) (i.toPids 0 / ((V + BV - 1) / BV) * BK) a →
      tileFoot R' ((j.toPids 2 + BH * (j.toPids 0 % ((V + BV - 1) / BV))) * s_qk_h) T K BTL BK s_qk_t s_qk_d
        (j.toPids 1 * BTL) (j.toPids 0 / ((V + BV - 1) / BV) * BK) a → False := by
    rintro R R' ⟨-, r, c, hr, hc, hrow, hcol, he⟩ ⟨-, r', c', hr', hc', hrow', hcol', he'⟩
    obtain ⟨e1, e2, e3⟩ := hrc_inj hqd hK hTq hrow hcol hrow' hcol' (he.symm.trans he')
    obtain ⟨eb, ev⟩ := head_inj (by omega) (by omega) e1
    exact hij (grid3D_ext (kv_ext (mr_inj hc hc' e3).1 ev) (mr_inj hr hr' e2).1 eb)
  rintro (h | h | h) (h' | h' | h')
  · exact hq h h'
  · exact hq h h'
  · exact hqv (h.1.symm.trans h'.1)
  · exact hq h h'
  · exact hq h h'
  · exact hkv (h.1.symm.trans h'.1)
  · exact hqv (h'.1.symm.trans h.1)
  · exact hkv (h'.1.symm.trans h.1)
  · obtain ⟨-, r, c, hr, hc, hrow, hcol, he⟩ := h
    obtain ⟨-, r', c', hr', hc', hrow', hcol', he'⟩ := h'
    obtain ⟨e1, e2, e3⟩ := hrc_inj hsd hV hT hrow hcol hrow' hcol' (he.symm.trans he')
    obtain ⟨eb, ek⟩ := head_inj (by omega) (by omega) e1
    exact hij (grid3D_ext (kv_ext ek (mr_inj hc hc' e3).1) (mr_inj hr hr' e2).1 eb)

theorem pbFoot_inBounds {dq dk dv : RegionName}
    {s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T K V BTL BK BV G0 G1 G2 NK : Nat}
    (hNV : 0 < (V + BV - 1) / BV) (hG0 : G0 ≤ NK * ((V + BV - 1) / BV)) (hG2 : G2 ≤ BH)
    (hqd : 0 < s_qk_d) (hK : K * s_qk_d ≤ s_qk_t) (hTq : T * s_qk_t ≤ s_qk_h)
    (hsd : 0 < s_vo_d) (hV : V * s_vo_d ≤ s_vo_t) (hT : T * s_vo_t ≤ s_vo_h)
    (idx : GridIndex (grid3D G0 G1 G2)) (a : MemCellAddr)
    (ha : pbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T K V BTL BK BV
      (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV)) (idx.toPids 1) (idx.toPids 2) a) :
    ((a.1 = dq ∨ a.1 = dk) ∧ a.2 < BH * ((V + BV - 1) / BV) * s_qk_h) ∨
      (a.1 = dv ∧ a.2 < BH * NK * s_vo_h) := by
  obtain ⟨h0, -, h2⟩ := grid3D_pid_lt idx
  have hb := lt_of_lt_of_le h2 hG2
  rcases ha with ⟨h1, r, c, hr, hc, hrow, hcol, he⟩ | ⟨h1, r, c, hr, hc, hrow, hcol, he⟩ |
      ⟨h1, r, c, hr, hc, hrow, hcol, he⟩
  · exact Or.inl ⟨Or.inl h1, he ▸ hrc_lt hqd hK hTq (head_lt hb (Nat.mod_lt _ hNV)) hrow hcol⟩
  · exact Or.inl ⟨Or.inr h1, he ▸ hrc_lt hqd hK hTq (head_lt hb (Nat.mod_lt _ hNV)) hrow hcol⟩
  · exact Or.inr ⟨h1, he ▸ hrc_lt hsd hV hT (head_lt hb (kv_div_lt h0 hG0)) hrow hcol⟩

/-- Row `parallel_attention`, kernels `parallel_rebased_fwd_kernel` and
`parallel_rebased_fwd_fused_kernel` on grid `(G0, G1, G2)`: write-disjointness
across programs, the whole-grid lift, and in-bounds writes below
`B * H * NK * s_vo_h` (`o`) and `B * H * NK * T` (`z`). The `o` store's
`boundary_check=(0, 1)` gives the row and column conjuncts of `pfFoot`; the `z`
store is guarded by `i_v == 0` and masked by `i_c * BTL + r < T`. Premises:
`o ≠ z`; `G2 ≤ B * H`; the nested `o` strides `0 < s_vo_d`,
`V * s_vo_d ≤ s_vo_t` and `T * s_vo_t ≤ s_vo_h`; for the bound only,
`G0 ≤ NK * NV` with `NV = cdiv(V, BV)` (the host launches `NK * NV`
programs on axis 0, `NK = cdiv(K, BK)`). Structural only; FP value waits for
upstream. -/
theorem parallel_attention_fwd_structural (q k v o z : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (K V BTL BTS BK BV G0 G1 G2 NK : Nat) (st : BlockState) (hoz : o ≠ z)
    (hG0 : G0 ≤ NK * ((V + BV - 1) / BV)) (hG2 : G2 ≤ B * H) (hsd : 0 < s_vo_d)
    (hV : V * s_vo_d ≤ s_vo_t) (hT : T * s_vo_t ≤ s_vo_h) :
    GridStructural (forwardPastedKernel q k v o z s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale
        K V BTL BTS BK BV).toAlgKernel (grid3D G0 G1 G2)
        (fun idx => pfFoot o z s_vo_h s_vo_t s_vo_d (B * H) T V BTL BV (idx.toPids 0 / ((V + BV - 1) / BV))
          (idx.toPids 0 % ((V + BV - 1) / BV)) (idx.toPids 1) (idx.toPids 2)) st ∧
      GridStructural (fusedForwardKernel q k v o z s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale
        K V BTL BTS BK BV).toAlgKernel (grid3D G0 G1 G2)
        (fun idx => pfFoot o z s_vo_h s_vo_t s_vo_d (B * H) T V BTL BV (idx.toPids 0 / ((V + BV - 1) / BV))
          (idx.toPids 0 % ((V + BV - 1) / BV)) (idx.toPids 1) (idx.toPids 2)) st ∧
      (∀ (idx : GridIndex (grid3D G0 G1 G2)) a, pfFoot o z s_vo_h s_vo_t s_vo_d (B * H) T V BTL BV
        (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV)) (idx.toPids 1)
        (idx.toPids 2) a → (a.1 = o ∧ a.2 < B * H * NK * s_vo_h) ∨ (a.1 = z ∧ a.2 < B * H * NK * T)) :=
  ⟨gridStructural_of (fun idx t h => pf_frame q k v o z s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T
      scale K V BTL BTS BK BV idx st t h) (pfFoot_disjoint hoz hG2 hsd hV hT),
    gridStructural_of (fun idx t h => pf_fused_frame q k v o z s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
      B H T scale K V BTL BTS BK BV idx st t h) (pfFoot_disjoint hoz hG2 hsd hV hT),
    pfFoot_inBounds hG0 hG2 hsd hV hT⟩

/-- Row `parallel_attention`, kernels `parallel_rebased_bwd_kernel` and
`parallel_rebased_bwd_fused_kernel` on grid `(G0, G1, G2)`: write-disjointness
across programs, the whole-grid lift, and in-bounds writes below
`B * H * NV * s_qk_h` (`dq`, `dk`) and `B * H * NK * s_vo_h` (`dv`). Every
store has `boundary_check=(0, 1)`. Premises: `dv` differs from `dq` and `dk`
(`dq` and `dk` take the same offsets, so they need not differ from each other);
`G2 ≤ B * H`; the nested strides of `dq`, `dk` (`s_qk_*`) and `dv` (`s_vo_*`);
for the bound only, `0 < NV` and `G0 ≤ NK * NV`. Structural only; FP value
waits for upstream. -/
theorem parallel_attention_bwd_structural (q k v «do» dz dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d : Nat) (scale : ℝ)
    (B H T K V BTL BTS BK BV G0 G1 G2 NK : Nat) (st : BlockState) (hqv : dq ≠ dv) (hkv : dk ≠ dv)
    (hNV : 0 < (V + BV - 1) / BV) (hG0 : G0 ≤ NK * ((V + BV - 1) / BV)) (hG2 : G2 ≤ B * H)
    (hqd : 0 < s_qk_d) (hK : K * s_qk_d ≤ s_qk_t) (hTq : T * s_qk_t ≤ s_qk_h)
    (hsd : 0 < s_vo_d) (hV : V * s_vo_d ≤ s_vo_t) (hT : T * s_vo_t ≤ s_vo_h) :
    GridStructural (backwardPastedKernel q k v «do» dz dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
        scale B H T K V BTL BTS BK BV).toAlgKernel (grid3D G0 G1 G2)
        (fun idx => pbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T K V BTL BK BV
          (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV)) (idx.toPids 1)
          (idx.toPids 2)) st ∧
      GridStructural (fusedBackwardKernel q k v «do» dz dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
        scale B H T K V BTL BTS BK BV).toAlgKernel (grid3D G0 G1 G2)
        (fun idx => pbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T K V BTL BK BV
          (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV)) (idx.toPids 1)
          (idx.toPids 2)) st ∧
      (∀ (idx : GridIndex (grid3D G0 G1 G2)) a, pbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
        (B * H) T K V BTL BK BV (idx.toPids 0 / ((V + BV - 1) / BV)) (idx.toPids 0 % ((V + BV - 1) / BV))
        (idx.toPids 1) (idx.toPids 2) a →
        ((a.1 = dq ∨ a.1 = dk) ∧ a.2 < B * H * ((V + BV - 1) / BV) * s_qk_h) ∨
          (a.1 = dv ∧ a.2 < B * H * NK * s_vo_h)) :=
  ⟨gridStructural_of (fun idx t h => pb_frame q k v «do» dz dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t
      s_vo_d scale B H T K V BTL BTS BK BV idx st t h)
      (pbFoot_disjoint hqv hkv hG2 hqd hK hTq hsd hV hT),
    gridStructural_of (fun idx t h => pb_fused_frame q k v «do» dz dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h
      s_vo_t s_vo_d scale B H T K V BTL BTS BK BV idx st t h)
      (pbFoot_disjoint hqv hkv hG2 hqd hK hTq hsd hV hT),
    pbFoot_inBounds hNV hG0 hG2 hqd hK hTq hsd hV hT⟩

/-! ### Premise and footprint witnesses

Concrete parameters satisfy every premise above, each footprint is not empty
(a named program owns a named cell that a neighbour does not), and a masked or
boundary-checked cell is excluded. These witnesses do not show that a program
runs; the frame theorems hold for every successful run. -/

/-- Forward with `B * H = 2`, `T = 3`, `V = 2`, `BTL = 2`, `BV = 1` (so
`NV = 2`), `NK = 1`, grid `(2, 2, 2)` (so `G2 = 2 = B * H`), strides
`(6, 2, 1)`: the premises hold;
program `(k, v, c, b) = (0, 1, 0, 1)` owns `o[7]`, program `(0, 0, 0, 1)` does
not; program `(0, 0, 1, 0)` owns `z[2]`, program `(0, 1, 1, 0)` (with
`i_v ≠ 0`) owns no `z` cell, and the masked lane `z[3]` (row `3 = T`) is owned
by neither. -/
theorem witness_parallel_fwd :
    ("o" ≠ "z" ∧ 2 ≤ 1 * ((2 + 1 - 1) / 1) ∧ 2 ≤ 2 ∧ 0 < 1 ∧ 2 * 1 ≤ 2 ∧ 3 * 2 ≤ 6) ∧
    pfFoot "o" "z" 6 2 1 2 3 2 2 1 0 1 0 1 ("o", 7) ∧
    ¬ pfFoot "o" "z" 6 2 1 2 3 2 2 1 0 0 0 1 ("o", 7) ∧
    pfFoot "o" "z" 6 2 1 2 3 2 2 1 0 0 1 0 ("z", 2) ∧
    ¬ pfFoot "o" "z" 6 2 1 2 3 2 2 1 0 1 1 0 ("z", 2) ∧
    ¬ pfFoot "o" "z" 6 2 1 2 3 2 2 1 0 0 1 0 ("z", 3) := by
  refine ⟨by decide, Or.inl ⟨rfl, 0, 0, by decide, by decide, by decide, by decide, rfl⟩, ?_,
    Or.inr ⟨rfl, rfl, 0, by decide, by decide, rfl⟩, ?_, ?_⟩
  · rintro (⟨-, r, c, hr, hc, hrow, hcol, he⟩ | ⟨-, h, -⟩)
    · change 7 = (1 + 2 * 0) * 6 + (0 * 2 + r) * 2 + (0 * 1 + c) * 1 at he
      change r < 2 at hr
      change c < 1 at hc
      omega
    · exact absurd h (by decide)
  · rintro (⟨h, -⟩ | ⟨h, -⟩)
    · exact absurd h (by decide)
    · exact absurd h (by decide)
  · rintro (⟨h, -⟩ | ⟨-, -, r, hr, hrow, he⟩)
    · exact absurd h (by decide)
    · change 3 = (0 + 2 * 0) * 3 + (1 * 2 + r) at he
      change 1 * 2 + r < 3 at hrow
      omega

/-- Backward with `B * H = 2`, `T = K = V = 2`, `BTL = BK = BV = 1` (so
`NV = 2`), `NK = 2`, grid `(4, 3, 1)` (so `G2 = 1 ≤ B * H`), strides
`(4, 2, 1)` for both stride families: the premises hold (the `s_qk_*` and
`s_vo_*` numerals are equal, so the three stride conjuncts are stated once and
cover both families); program `(k, v, c, b) = (1, 0, 1, 0)` owns `dq[3]` and
`dv[10]`, program `(0, 0, 1, 0)` owns neither, and row `2 = T` (cell
`dq[5]` of program `(1, 0, 2, 0)`) fails the boundary check. -/
theorem witness_parallel_bwd :
    ("dq" ≠ "dv" ∧ "dk" ≠ "dv" ∧ 0 < (2 + 1 - 1) / 1 ∧ 4 ≤ 2 * ((2 + 1 - 1) / 1) ∧ 1 ≤ 2 ∧ 0 < 1 ∧
      2 * 1 ≤ 2 ∧ 2 * 2 ≤ 4) ∧
    pbFoot "dq" "dk" "dv" 4 2 1 4 2 1 2 2 2 2 1 1 1 1 0 1 0 ("dq", 3) ∧
    ¬ pbFoot "dq" "dk" "dv" 4 2 1 4 2 1 2 2 2 2 1 1 1 0 0 1 0 ("dq", 3) ∧
    pbFoot "dq" "dk" "dv" 4 2 1 4 2 1 2 2 2 2 1 1 1 1 0 1 0 ("dv", 10) ∧
    ¬ pbFoot "dq" "dk" "dv" 4 2 1 4 2 1 2 2 2 2 1 1 1 0 0 1 0 ("dv", 10) ∧
    ¬ pbFoot "dq" "dk" "dv" 4 2 1 4 2 1 2 2 2 2 1 1 1 1 0 2 0 ("dq", 5) := by
  refine ⟨by decide, Or.inl ⟨rfl, 0, 0, by decide, by decide, by decide, by decide, rfl⟩, ?_,
    Or.inr (Or.inr ⟨rfl, 0, 0, by decide, by decide, by decide, by decide, rfl⟩), ?_, ?_⟩
  · rintro (⟨-, r, c, hr, hc, hrow, hcol, he⟩ | ⟨h, -⟩ | ⟨h, -⟩)
    · change 3 = (0 + 2 * 0) * 4 + (1 * 1 + r) * 2 + (0 * 1 + c) * 1 at he
      change r < 1 at hr
      change c < 1 at hc
      omega
    · exact absurd h (by decide)
    · exact absurd h (by decide)
  · rintro (⟨h, -⟩ | ⟨h, -⟩ | ⟨-, r, c, hr, hc, hrow, hcol, he⟩)
    · exact absurd h (by decide)
    · exact absurd h (by decide)
    · change 10 = (0 + 2 * 0) * 4 + (1 * 1 + r) * 2 + (0 * 1 + c) * 1 at he
      change r < 1 at hr
      change c < 1 at hc
      omega
  · rintro (⟨-, r, c, hr, hc, hrow, hcol, he⟩ | ⟨h, -⟩ | ⟨h, -⟩)
    · change 2 * 1 + r < 2 at hrow
      omega
    · exact absurd h (by decide)
    · exact absurd h (by decide)

end ParallelAttention

/-! ## Row `triton_attention`, kernel `_bwd_kernel` -/

section TritonBwd

open VeriTile.Bench.Repairs.TritonAttentionScalarABI.Source

/-- A natural-number loop whose invariant follows the loop counter. On exit
the counter is at least `stop`. -/
theorem framedP_forRangeAux {Inv : Nat → BlockState → Prop} {P : WriteFootprint} {body : List Stmt}
    {idx : RegName} {stop step : Nat}
    (hb : ∀ cur : Nat, cur < stop → ∀ s t, Inv cur s →
      stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) = some t →
        Inv (cur + step) t ∧ BlockState.WriteWithin P s t) :
    ∀ (cur : Nat) (s t : BlockState), Inv cur s →
      stepForRangeAux idx cur stop step body s = some t →
        ∃ c', stop ≤ c' ∧ Inv c' t ∧ BlockState.WriteWithin P s t := by
  intro cur s t hs h
  by_cases hz : step = 0
  · subst hz
    simp at h
  · by_cases hlt : cur < stop
    · rw [stepForRangeAux.step_lt hz hlt] at h
      cases hu : stepStmts body (s.setReg idx .nat [] (Tile.scalar cur)) with
      | none => simp [hu] at h
      | some u =>
        simp only [hu] at h
        obtain ⟨hiu, hwu⟩ := hb cur hlt s u hs hu
        obtain ⟨c', hc', hit, hwt⟩ := framedP_forRangeAux hb (cur + step) u t hiu h
        exact ⟨c', hc', hit, BlockState.writeWithin_trans hwu hwt⟩
    · rw [stepForRangeAux.step_ge hz (by omega)] at h
      cases h
      exact ⟨cur, by omega, hs, BlockState.writeWithin_refl P s⟩
termination_by cur => stop - cur

/-- An unchecked store through a register holding `bpTile` writes every lane
`(r, c)` with `r < BK`, `c < BV` at `base + (o0 + r) * s0 + (o1 + c) * s1`
and changes no register. -/
theorem bp_store_nc {d : TileDType} {BK BV : Nat} (n : RegName) (vv : Op d [BK, BV]) {s t : BlockState}
    {R : RegionName} {base K V s0 s1 o0 o1 : Nat}
    (hr : s.regs .blockPtr [BK, BV] n = some (bpTile R base K V BK BV s0 s1 o0 o1))
    (h : stepStmt (.store d [BK, BV] (.blockPtr (Op.ref .blockPtr [BK, BV] n) []) vv .none) s = some t) :
    t.regs = s.regs ∧ BlockState.WriteWithin (fun a => a.1 = R ∧ ∃ r c, r < BK ∧ c < BV ∧
      a.2 = base + (o0 + r) * s0 + (o1 + c) * s1) s t := by
  refine ⟨store_blockPtr_regs _ _ _ h, ?_⟩
  obtain ⟨ptrs, hp, hw⟩ := store_blockPtr_writeWithin _ _ _ h
  simp only [evalOp, hr, Option.some.injEq] at hp
  subst hp
  intro r o hno
  rw [← hw r o ?_]
  rintro ⟨i, -, he⟩
  apply hno
  simp [bpTile] at he
  obtain ⟨rfl, rfl⟩ := he
  exact ⟨rfl, i.1.val, i.2.1.val, i.1.isLt, i.2.1.isLt, rfl⟩

/-- Footprint of backward program `x` with base row `R0`: every lane of the
unchecked `dq` tile over rows `R0 + m`, `m < num_block * BLOCK_M` (the inner
loop visits rows `R0 + start_m` for `start_m` in (paraphrased, with `lo`
replaced by its value) `range(start_n * BLOCK_M, num_block * BLOCK_M, BLOCK_M)`;
the source reads `range(lo, num_block * BLOCK_M, BLOCK_M)` after
`lo = start_n * BLOCK_M`, and the signed
advance by `lo + (1 - num_block) * BLOCK_M` puts the pointer back at
`R0 + (start_n + 1) * BLOCK_M`), and the boundary-checked `dk` and `dv` rows
`R0 + m < D0` over the same range. Row stride `stride_qm`, lane stride
`stride_qk`. -/
def btFoot (DQ DK DV : RegionName) (sqm sqk D0 BM BD nb R0 : Nat) : WriteFootprint :=
  fun a => (a.1 = DQ ∧ ∃ m c, m < nb * BM ∧ c < BD ∧ a.2 = (R0 + m) * sqm + c * sqk) ∨
    ((a.1 = DK ∨ a.1 = DV) ∧ ∃ m c, m < nb * BM ∧ c < BD ∧ R0 + m < D0 ∧ a.2 = (R0 + m) * sqm + c * sqk)

/-- Pointer registers at the start of outer iteration `n`. -/
def btOInv (DQ DK DV : RegionName) (sqm sqk D0 BM BD R0 : Nat) (n : Nat) (s : BlockState) : Prop :=
  s.regs .blockPtr [BM, BD] "dq_tile_ptr" = some (bpTile DQ 0 D0 BD BM BD sqm sqk (R0 + n * BM) 0) ∧
  s.regs .blockPtr [BM, BD] "dk_tile_ptr" = some (bpTile DK 0 D0 BD BM BD sqm sqk (R0 + n * BM) 0) ∧
  s.regs .blockPtr [BM, BD] "dv_tile_ptr" = some (bpTile DV 0 D0 BD BM BD sqm sqk (R0 + n * BM) 0)

def btX : List RegName := ["dq_tile_ptr", "dk_tile_ptr", "dv_tile_ptr", "lo"]

/-- Registers at inner counter `cur` of outer iteration `n`. -/
def btIInv (DQ DK DV : RegionName) (sqm sqk D0 BM BD R0 nb n : Nat) (cur : Nat) (s : BlockState) : Prop :=
  s.regs .blockPtr [BM, BD] "dq_tile_ptr" = some (bpTile DQ 0 D0 BD BM BD sqm sqk (R0 + cur) 0) ∧
  s.regs .blockPtr [BM, BD] "dk_tile_ptr" = some (bpTile DK 0 D0 BD BM BD sqm sqk (R0 + n * BM) 0) ∧
  s.regs .blockPtr [BM, BD] "dv_tile_ptr" = some (bpTile DV 0 D0 BD BM BD sqm sqk (R0 + n * BM) 0) ∧
  s.regs .nat [] "lo" = some (Tile.scalar (n * BM)) ∧ BM ∣ cur ∧ cur ≤ nb * BM

theorem btIInv_dep (DQ DK DV : RegionName) (sqm sqk D0 BM BD R0 nb n cur : Nat) :
    RegDep btX (btIInv DQ DK DV sqm sqk D0 BM BD R0 nb n cur) := by
  rintro s t he ⟨h1, h2, h3, h4, h5, h6⟩
  refine ⟨?_, ?_, ?_, ?_, h5, h6⟩ <;> (rw [he _ (by simp [btX])]; assumption)

/-- An unchecked block-pointer store, as an `HS` step. -/
theorem hs_bp_nc {I : BlockState → Prop} {P : WriteFootprint} {d : TileDType} {BK BV : Nat} {n : RegName}
    {vv : Op d [BK, BV]} {R : RegionName} {base K V s0 s1 o0 o1 : Nat}
    (hI : ∀ s t, t.regs = s.regs → I s → I t)
    (hr : ∀ s, I s → s.regs .blockPtr [BK, BV] n = some (bpTile R base K V BK BV s0 s1 o0 o1))
    (hP : ∀ r c, r < BK → c < BV → P (R, base + (o0 + r) * s0 + (o1 + c) * s1)) :
    HS I I P (.store d [BK, BV] (.blockPtr (Op.ref .blockPtr [BK, BV] n) []) vv .none) := by
  intro s t hs h
  obtain ⟨hreg, hw⟩ := bp_store_nc n vv (hr s hs) h
  refine ⟨hI s t hreg hs, BlockState.writeWithin_mono ?_ hw⟩
  rintro ⟨R', o⟩ ⟨rfl, r, c, hr', hc, rfl⟩
  exact hP r c hr' hc

/-- The checked `dk`/`dv` tile of outer iteration `n < nb` lies in `btFoot`. -/
theorem tile_in_btFoot {DQ DK DV R : RegionName} (hR : R = DK ∨ R = DV) {sqm sqk D0 BM BD nb R0 n : Nat}
    (hn : n < nb) (a : MemCellAddr) (ha : tileFoot R 0 D0 BD BM BD sqm sqk (R0 + n * BM) 0 a) :
    btFoot DQ DK DV sqm sqk D0 BM BD nb R0 a := by
  obtain ⟨h1, r, c, hr, hc, hrow, -, he⟩ := ha
  have hm : n * BM + r < nb * BM := by
    have := row_lt (B := BM) hn hr le_rfl
    simpa using this
  refine Or.inr ⟨h1 ▸ hR, n * BM + r, c, hm, hc, by omega, ?_⟩
  rw [he]
  simp [Nat.add_assoc]

/-- Advancing a `bpTile` by a signed row delta: the row offset becomes
`(o0 + δ).toNat`. -/
theorem bpTile_advance (R : RegionName) (base K V BK BV s0 s1 o0 o1 : Nat) (δ : Int) :
    (⟨fun i => ((bpTile R base K V BK BV s0 s1 o0 o1).data i).advance [δ, 0]⟩ : Tile .blockPtr [BK, BV]) =
      bpTile R base K V BK BV s0 s1 ((o0 : Int) + δ).toNat o1 := by
  simp only [bpTile, BlockPtr.advance, BlockPtr.advanceOffsets]
  congr

theorem bpTile_advance_nat (R : RegionName) (base K V BK BV s0 s1 o0 o1 d : Nat) :
    (⟨fun i => ((bpTile R base K V BK BV s0 s1 o0 o1).data i).advance [(d : Int), 0]⟩ :
      Tile .blockPtr [BK, BV]) = bpTile R base K V BK BV s0 s1 (o0 + d) o1 := by
  rw [bpTile_advance, ← Nat.cast_add, Int.toNat_natCast]

/-- `cur + r < nb * BM` for a multiple `cur < nb * BM` of `BM` and `r < BM`. -/
theorem dvd_row_lt {BM nb cur r : Nat} (hd : BM ∣ cur) (hc : cur < nb * BM) (hr : r < BM) :
    cur + r < nb * BM ∧ cur + BM ≤ nb * BM := by
  obtain ⟨j, rfl⟩ := hd
  have hj : j + 1 ≤ nb := by
    by_contra hn
    have : nb * BM ≤ BM * j := by rw [Nat.mul_comm]; exact Nat.mul_le_mul_left _ (by omega)
    omega
  have : BM * (j + 1) ≤ nb * BM := by rw [Nat.mul_comm nb]; exact Nat.mul_le_mul_left _ hj
  constructor <;> (rw [Nat.mul_succ] at this; omega)

theorem bt_frame (dt : FloatDType) (Q K V Out DO DQ DK DV L M D : RegionName) (sm_scale : ℝ)
    (sqz sqh sqm sqk skz skh skn skk svz svh svk svn Z H N_CTX D0 nb BM BD : Nat) {G : Nat}
    (idx : GridIndex (grid1D G)) (st t : BlockState)
    (h : exec (backwardTypedKernel dt Q K V Out DO DQ DK DV L M D sm_scale sqz sqh sqm sqk skz skh skn skk
      svz svh svk svn Z H N_CTX D0 nb BM BD).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o, ¬ btFoot DQ DK DV sqm sqk D0 BM BD nb
      (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk)) (r, o) →
      t.mem r o = st.mem r o := by
  unfold exec at h
  simp only [backwardTypedKernel, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind] at h
  have hpid : ∀ ax, (st.withGridIndex idx).pids ax = idx.toPids ax := by
    intro ax; simp [BlockState.withGridIndex]
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v0, hv0, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v1, hv1, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v2, hv2, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v3, hv3, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v4, hv4, rfl⟩ := assign_inv hu
  iterate 4
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨_, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v9, hv9, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v10, hv10, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v11, hv11, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨v12, -, rfl⟩ := assign_inv hu
  have hl := single_run h
  clear h hu
  simp [hpid] at hv0
  subst hv0
  by_cases hH : H = 0
  · simp [evalOp, hH] at hv1
  simp [evalOp, hH, IntegralDType.floorDiv, IntegralDType.mod] at hv1 hv2 hv3 hv4
  subst hv1 hv2 hv3 hv4
  simp [evalOp, NumericDType.add, NumericDType.mul] at hv9 hv10 hv11
  subst hv9 hv10 hv11
  rw [stepForRangeAux.forRange_unfold] at hl
  refine (fun hres => ?_) (framedP_forRangeAux (Inv := btOInv DQ DK DV sqm sqk D0 BM BD
    (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk)))
    (P := btFoot DQ DK DV sqm sqk D0 BM BD nb
      (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk))) ?_ 0 _ _ ?_ hl)
  · obtain ⟨c', -, -, hw⟩ := hres
    intro r o hno
    rw [← hw r o hno]
    simp [BlockState.withGridIndex]
  rotate_left
  · refine ⟨?_, ?_, ?_⟩ <;> simp [BlockState.setReg, bpTile]
  · clear hl
    intro n hn s t hs hr
    obtain ⟨_, hu, hr⟩ := cons_inv hr
    obtain ⟨w0, hw0, rfl⟩ := assign_inv hu
    simp [NumericDType.mul] at hw0
    subst hw0
    iterate 11
      obtain ⟨_, hu, hr⟩ := cons_inv hr
      obtain ⟨_, -, rfl⟩ := assign_inv hu
    obtain ⟨u1, hin, hr⟩ := cons_inv hr
    rw [stepForRangeAux.forRangeDyn_unfold] at hin
    simp [NumericDType.mul] at hin
    clear hu
    obtain ⟨h1, h2, h3⟩ := hs
    refine (fun hres => ?_) (framedP_forRangeAux (Inv := btIInv DQ DK DV sqm sqk D0 BM BD
      (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk)) nb n)
      (P := btFoot DQ DK DV sqm sqk D0 BM BD nb
        (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk))) ?_ (n * BM) _ _ ?_ hin)
    rotate_left
    · clear hin hr
      intro cur hcur s' t' hs' hr'
      have hs0 := regDep_setReg (btIInv_dep DQ DK DV sqm sqk D0 BM BD
        (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk)) nb n cur)
        (n := "start_m") rfl s' _ _
        (Tile.scalar (dtype := .nat) cur) hs'
      refine (fun hh => ⟨hh.1, writeWithin_setReg hh.2⟩) (HT_run ?_ _ _ hs0 hr')
      have dep := btIInv_dep DQ DK DV sqm sqk D0 BM BD
        (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk)) nb n cur
      repeat refine ht_keeps_cons dep rfl ?_
      refine ht_cons (hs_bp_nc (regDep_regs dep) (fun s hs => hs.1) ?_) ?_
      · intro r c hr hc
        obtain ⟨-, -, -, -, hd, -⟩ := hs'
        refine Or.inl ⟨rfl, cur + r, c, (dvd_row_lt hd hcur hr).1, hc, ?_⟩
        simp [Nat.add_assoc]
      repeat refine ht_keeps_cons dep rfl ?_
      refine ht_single (hs_assign ?_)
      rintro s w ⟨h1, h2, h3, h4, h5, h6⟩ hw
      simp only [evalOp, h1, Option.bind_eq_bind, Option.bind_some, Option.some.injEq,
        bpTile_advance_nat] at hw
      subst hw
      refine ⟨?_, ?_, ?_, ?_, Nat.dvd_add h5 (Nat.dvd_refl _), ?_⟩
      · simp [BlockState.setReg, Nat.add_assoc]
      · simp [BlockState.setReg, h2]
      · simp [BlockState.setReg, h3]
      · simp [BlockState.setReg, h4]
      · obtain ⟨-, -, -, -, hd, -⟩ := hs'
        exact (dvd_row_lt hd hcur (r := 0) (Nat.pos_of_ne_zero (by rintro rfl; simp at hcur))).2
    · refine ⟨?_, ?_, ?_, ?_, ⟨n, Nat.mul_comm _ _⟩, Nat.mul_le_mul_right _ hn.le⟩ <;>
        simp [BlockState.setReg, h1, h2, h3]
    obtain ⟨c', hc', ⟨k1, k2, k3, k4, -, k6⟩, hwI⟩ := hres
    obtain rfl : c' = nb * BM := le_antisymm k6 hc'
    clear hin
    obtain ⟨_, hu, hr⟩ := cons_inv hr
    obtain ⟨_, -, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, hr⟩ := cons_inv hr
    obtain ⟨_, -, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, hr⟩ := cons_inv hr
    obtain ⟨x3, hx3, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, hr⟩ := cons_inv hr
    obtain ⟨_, -, rfl⟩ := assign_inv hu
    obtain ⟨_, hu, hr⟩ := cons_inv hr
    obtain ⟨_, -, rfl⟩ := assign_inv hu
    obtain ⟨u6, hs6, hr⟩ := cons_inv hr
    obtain ⟨u7, hs7, hr⟩ := cons_inv hr
    obtain ⟨_, hu, hr⟩ := cons_inv hr
    obtain ⟨x8, hx8, rfl⟩ := assign_inv hu
    obtain ⟨x9, hx9, rfl⟩ := assign_inv (single_run hr)
    clear hu hr
    have hR : ((idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk) + nb * BM : Nat) : Int) +
        ((n : Int) * (BM : Int) + (1 - (nb : Int)) * (BM : Int), 0).1 =
        ((idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk) + (n + 1) * BM : Nat) : Int) := by
      push_cast; ring
    simp [evalOp, BlockState.setReg, k1, k4, NumericDType.add, NumericDType.mul, NumericDType.sub] at hx3
    rw [bpTile_advance, show ((n : Int) * (BM : Int) + (1 - (nb : Int)) * (BM : Int)) =
      ((n : Int) * (BM : Int) + (1 - (nb : Int)) * (BM : Int), 0).1 from rfl, hR, Int.toNat_natCast] at hx3
    subst hx3
    obtain ⟨hreg6, hw6⟩ := bp_store (R := DV) (base := 0) (K := D0) (V := BD) (s0 := sqm) (s1 := sqk)
      (o0 := (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk) + n * BM)) (o1 := 0) "dv_tile_ptr" _ (by simp [BlockState.setReg, k3]) hs6
    obtain ⟨hreg7, hw7⟩ := bp_store (R := DK) (base := 0) (K := D0) (V := BD) (s0 := sqm) (s1 := sqk)
      (o0 := (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk) + n * BM)) (o1 := 0) "dk_tile_ptr" _ (by rw [hreg6]; simp [BlockState.setReg, k2]) hs7
    have e8 : u7.regs .blockPtr [BM, BD] "dv_tile_ptr" = some (bpTile DV 0 D0 BD BM BD sqm sqk (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk) + n * BM) 0) := by
      rw [hreg7, hreg6]; simp [BlockState.setReg, k3]
    have e9 : (u7.setReg "dv_tile_ptr" .blockPtr [BM, BD] x8).regs .blockPtr [BM, BD] "dk_tile_ptr" =
        some (bpTile DK 0 D0 BD BM BD sqm sqk (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk) + n * BM) 0) := by
      rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), hreg7, hreg6]; simp [BlockState.setReg, k2]
    simp only [evalOp, e8, Option.bind_eq_bind, Option.bind_some, Option.some.injEq,
      bpTile_advance_nat] at hx8
    simp only [evalOp, e9, Option.bind_eq_bind, Option.bind_some, Option.some.injEq,
      bpTile_advance_nat] at hx9
    subst hx8 hx9
    refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
    · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide), BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide),
        hreg7, hreg6]
      simp [BlockState.setReg]
    · simp [BlockState.setReg, Nat.succ_mul, Nat.add_assoc]
    · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]
      simp [BlockState.setReg, Nat.succ_mul, Nat.add_assoc]
    · intro r o hno
      simp only [BlockState.setReg_mem]
      rw [← hw7 r o (fun ha => hno (tile_in_btFoot (Or.inl rfl) hn _ ha)),
        ← hw6 r o (fun ha => hno (tile_in_btFoot (Or.inr rfl) hn _ ha))]
      simp only [BlockState.setReg_mem]
      rw [← hwI r o hno]
      simp only [BlockState.setReg_mem]

theorem btFoot_disjoint {DQ DK DV : RegionName} (hQK : DQ ≠ DK) (hQV : DQ ≠ DV)
    {sqm sqk D0 BM BD nb H q2z q2h G : Nat} (hH : 0 < H) (hsqk : 0 < sqk) (hBD : BD * sqk ≤ sqm)
    (hnb : nb * BM ≤ q2h) (hHq : H * q2h ≤ q2z) (i j : GridIndex (grid1D G)) (hij : i ≠ j) (a : MemCellAddr) :
    btFoot DQ DK DV sqm sqk D0 BM BD nb (i.toPids 0 / H * q2z + i.toPids 0 % H * q2h) a →
    btFoot DQ DK DV sqm sqk D0 BM BD nb (j.toPids 0 / H * q2z + j.toPids 0 % H * q2h) a → False := by
  have hc : ∀ c, c < BD → c * sqk < sqm := fun c h =>
    lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right h hsqk) hBD
  have key : ∀ m c m' c', m < nb * BM → c < BD → m' < nb * BM → c' < BD →
      (i.toPids 0 / H * q2z + i.toPids 0 % H * q2h + m) * sqm + c * sqk =
        (j.toPids 0 / H * q2z + j.toPids 0 % H * q2h + m') * sqm + c' * sqk → False := by
    intro m c m' c' hm hcc hm' hcc' e
    obtain ⟨e1, -⟩ := mr_inj (hc _ hcc) (hc _ hcc') e
    obtain ⟨e2, e3, -⟩ := hrc_inj (sd := 1) Nat.one_pos (by simpa using hnb) hHq (Nat.mod_lt _ hH) hm
      (Nat.mod_lt _ hH) hm' (by simpa using e1)
    exact hij (grid1D_ext (kv_ext e2 e3))
  rintro (⟨h1, m, c, hm, hcc, he⟩ | ⟨h1, m, c, hm, hcc, -, he⟩)
    (⟨h2, m', c', hm', hcc', he'⟩ | ⟨h2, m', c', hm', hcc', -, he'⟩)
  · exact key m c m' c' hm hcc hm' hcc' (he.symm.trans he')
  · rcases h2 with h2 | h2
    · exact hQK (h1.symm.trans h2)
    · exact hQV (h1.symm.trans h2)
  · rcases h1 with h1 | h1
    · exact hQK (h2.symm.trans h1)
    · exact hQV (h2.symm.trans h1)
  · exact key m c m' c' hm hcc hm' hcc' (he.symm.trans he')

theorem btFoot_inBounds {DQ DK DV : RegionName} {sqm sqk D0 BM BD nb H q2z q2h Z G : Nat} (hH : 0 < H)
    (hG : G ≤ Z * H) (hsqk : 0 < sqk) (hBD : BD * sqk ≤ sqm) (hnb : nb * BM ≤ q2h) (hHq : H * q2h ≤ q2z)
    (idx : GridIndex (grid1D G)) (a : MemCellAddr)
    (ha : btFoot DQ DK DV sqm sqk D0 BM BD nb (idx.toPids 0 / H * q2z + idx.toPids 0 % H * q2h) a) :
    (a.1 = DQ ∧ a.2 < Z * q2z * sqm) ∨ ((a.1 = DK ∨ a.1 = DV) ∧ a.2 < D0 * sqm) := by
  have hc : ∀ c, c < BD → c * sqk < sqm := fun c h =>
    lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right h hsqk) hBD
  have hz : idx.toPids 0 / H < Z :=
    (Nat.div_lt_iff_lt_mul hH).mpr (lt_of_lt_of_le (grid1D_pid_lt idx) hG)
  rcases ha with ⟨h1, m, c, hm, hcc, he⟩ | ⟨h1, m, c, hm, hcc, hrow, he⟩
  · refine Or.inl ⟨h1, he ▸ row_lt ?_ (hc c hcc) le_rfl⟩
    have := hrc_lt (sd := 1) (row := idx.toPids 0 % H) (col := m) Nat.one_pos (by simpa using hnb) hHq hz
      (Nat.mod_lt (idx.toPids 0) hH) hm
    simpa using this
  · exact Or.inr ⟨h1, he ▸ row_lt hrow (hc c hcc) le_rfl⟩

/-- Row `triton_attention`, kernel `_bwd_kernel` on grid `G`: write-disjointness
across programs, the whole-grid lift, and in-bounds writes below
`Z * q2z * stride_qm` (`DQ`) and `D0 * stride_qm` (`DK`, `DV`), where
`q2z = stride_qz // stride_qm // stride_qk` and
`q2h = stride_qh // stride_qm // stride_qk`. The `dq` store in the inner loop
has no `boundary_check`, so its rows `R0 + m`, `m < num_block * BLOCK_M`,
are not bounded by `D0`; the `dk` and `dv` stores are checked. Premises:
`DQ` differs from `DK` and `DV`; `0 < H` and `G ≤ Z * H`;
`0 < stride_qk` and `BLOCK_DMODEL * stride_qk ≤ stride_qm`;
`num_block * BLOCK_M ≤ q2h` (one head's query rows fit in its head stride;
for contiguous tensors `q2h = N_CTX`, so this needs `N_CTX` to be a multiple
of `BLOCK_M` when `num_block = cdiv(N_CTX, BLOCK_M)`) and `H * q2h ≤ q2z`.
The pinned wrapper discharges these premises with equality: its input check
requires `N_CTX % 128 == 0` and canonical strides `(H*N_CTX*d, N_CTX*d, d, 1)`,
and its backward launch passes `BLOCK_M = 128` and
`num_block = cdiv(N_CTX, 128) = N_CTX / 128`, so `num_block * BLOCK_M = N_CTX =
q2h`, `H * q2h = q2z` and `BLOCK_DMODEL * stride_qk = stride_qm`. The
cross-head `dq` overlap outside these premises is a candidate reachable only by
launching the kernel directly. Structural only; FP value waits for upstream. -/
theorem triton_attention_bwd_structural (dt : FloatDType) (Q K V Out DO DQ DK DV L M D : RegionName)
    (sm_scale : ℝ) (sqz sqh sqm sqk skz skh skn skk svz svh svk svn Z H N_CTX D0 nb BM BD G : Nat)
    (st : BlockState) (hQK : DQ ≠ DK) (hQV : DQ ≠ DV) (hH : 0 < H) (hG : G ≤ Z * H) (hsqk : 0 < sqk)
    (hBD : BD * sqk ≤ sqm) (hnb : nb * BM ≤ sqh / sqm / sqk) (hHq : H * (sqh / sqm / sqk) ≤ sqz / sqm / sqk) :
    GridStructural (backwardTypedKernel dt Q K V Out DO DQ DK DV L M D sm_scale sqz sqh sqm sqk skz skh skn
        skk svz svh svk svn Z H N_CTX D0 nb BM BD).toAlgKernel (grid1D G)
        (fun idx => btFoot DQ DK DV sqm sqk D0 BM BD nb
          (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk))) st ∧
      (∀ (idx : GridIndex (grid1D G)) a, btFoot DQ DK DV sqm sqk D0 BM BD nb
        (idx.toPids 0 / H * (sqz / sqm / sqk) + idx.toPids 0 % H * (sqh / sqm / sqk)) a →
        (a.1 = DQ ∧ a.2 < Z * (sqz / sqm / sqk) * sqm) ∨ ((a.1 = DK ∨ a.1 = DV) ∧ a.2 < D0 * sqm)) :=
  ⟨gridStructural_of (fun idx t h => bt_frame dt Q K V Out DO DQ DK DV L M D sm_scale sqz sqh sqm sqk skz
      skh skn skk svz svh svk svn Z H N_CTX D0 nb BM BD idx st t h)
    (btFoot_disjoint hQK hQV hH hsqk hBD hnb hHq),
    btFoot_inBounds hH hG hsqk hBD hnb hHq⟩

/-- `_bwd_kernel` with `Z = 1`, `H = 2`, grid `2`, `BLOCK_M = BLOCK_DMODEL = 2`,
`num_block = 2`, `D0 = 3`, strides `stride_qk = 1`, `stride_qm = 2`,
`stride_qh = 8`, `stride_qz = 16` (so `q2h = 4`, `q2z = 8`): the premises
hold; program `1` (base row `4`) owns `DQ[8]`, program `0` does not; program
`0` owns `DQ[6]` (row `3`, past `D0`, because the `dq` store is unchecked)
but not `DK[6]` (the `dk` store checks row `3 < D0`), and owns `DK[4]`
(row `2`). -/
theorem witness_triton_bwd :
    ("DQ" ≠ "DK" ∧ "DQ" ≠ "DV" ∧ 0 < 2 ∧ 2 ≤ 1 * 2 ∧ 0 < 1 ∧ 2 * 1 ≤ 2 ∧ 2 * 2 ≤ 8 / 2 / 1 ∧
      2 * (8 / 2 / 1) ≤ 16 / 2 / 1) ∧
    btFoot "DQ" "DK" "DV" 2 1 3 2 2 2 (1 / 2 * (16 / 2 / 1) + 1 % 2 * (8 / 2 / 1)) ("DQ", 8) ∧
    ¬ btFoot "DQ" "DK" "DV" 2 1 3 2 2 2 (0 / 2 * (16 / 2 / 1) + 0 % 2 * (8 / 2 / 1)) ("DQ", 8) ∧
    btFoot "DQ" "DK" "DV" 2 1 3 2 2 2 (0 / 2 * (16 / 2 / 1) + 0 % 2 * (8 / 2 / 1)) ("DQ", 6) ∧
    ¬ btFoot "DQ" "DK" "DV" 2 1 3 2 2 2 (0 / 2 * (16 / 2 / 1) + 0 % 2 * (8 / 2 / 1)) ("DK", 6) ∧
    btFoot "DQ" "DK" "DV" 2 1 3 2 2 2 (0 / 2 * (16 / 2 / 1) + 0 % 2 * (8 / 2 / 1)) ("DK", 4) := by
  refine ⟨by decide, Or.inl ⟨rfl, 0, 0, by decide, by decide, by decide⟩, ?_,
    Or.inl ⟨rfl, 3, 0, by decide, by decide, by decide⟩, ?_,
    Or.inr ⟨Or.inl rfl, 2, 0, by decide, by decide, by decide, by decide⟩⟩
  · rintro (⟨-, m, c, hm, hc, he⟩ | ⟨h, -⟩)
    · change 8 = (0 / 2 * (16 / 2 / 1) + 0 % 2 * (8 / 2 / 1) + m) * 2 + c * 1 at he
      change m < 2 * 2 at hm
      change c < 2 at hc
      omega
    · rcases h with h | h <;> exact absurd h (by decide)
  · rintro (⟨h, -⟩ | ⟨-, m, c, hm, hc, hrow, he⟩)
    · exact absurd h (by decide)
    · change 6 = (0 / 2 * (16 / 2 / 1) + 0 % 2 * (8 / 2 / 1) + m) * 2 + c * 1 at he
      change 0 / 2 * (16 / 2 / 1) + 0 % 2 * (8 / 2 / 1) + m < 3 at hrow
      change c < 2 at hc
      omega

end TritonBwd


/-! ### `parallel_retention_attention` -/

section Retention

open VeriTile.Bench.Repairs.ParallelRetentionAttention.Kernel

/-- `tl.int32` wrap of a non-negative block offset, read back as `Nat`. -/
def w32 (x : Nat) : Nat := ((x : Int).bmod (2 ^ 32)).toNat

theorem w32_of_lt {x : Nat} (h : x < 2 ^ 31) : w32 x = x := by
  unfold w32
  rw [Int.bmod_def, Int.emod_eq_of_lt (by omega) (by norm_num; omega)]
  split
  · norm_num
  · norm_num at *; omega

/-- Address registers of the retention forward kernels: the `tl.int64`
argument copies `s_vo_h`, `s_vo_t`, `s_vo_d`, `B`, `H` and the program
coordinates `i_c`, `i_bh`, `i_k`, `i_v`. -/
def rInv (a3 a4 a5 a6 a7 c b k v : Nat) (s : BlockState) : Prop :=
  s.regs .int [] "__veritile_argument_12546945468679417523_3" = some (Tile.scalar (a3 : Int)) ∧
  s.regs .int [] "__veritile_argument_12546945468679417523_4" = some (Tile.scalar (a4 : Int)) ∧
  s.regs .int [] "__veritile_argument_12546945468679417523_5" = some (Tile.scalar (a5 : Int)) ∧
  s.regs .int [] "__veritile_argument_12546945468679417523_6" = some (Tile.scalar (a6 : Int)) ∧
  s.regs .int [] "__veritile_argument_12546945468679417523_7" = some (Tile.scalar (a7 : Int)) ∧
  s.regs .int [] "i_c" = some (Tile.scalar (c : Int)) ∧ s.regs .int [] "i_bh" = some (Tile.scalar (b : Int)) ∧
  s.regs .int [] "i_k" = some (Tile.scalar (k : Int)) ∧ s.regs .int [] "i_v" = some (Tile.scalar (v : Int))

def rX0 : List RegName := ["__veritile_argument_12546945468679417523_3", "__veritile_argument_12546945468679417523_4", "__veritile_argument_12546945468679417523_5", "__veritile_argument_12546945468679417523_6", "__veritile_argument_12546945468679417523_7", "i_c", "i_bh", "i_k", "i_v"]

def rX : List RegName := rX0 ++ ["p_o"]

theorem rInv_dep0 (a3 a4 a5 a6 a7 c b k v : Nat) : RegDep rX0 (rInv a3 a4 a5 a6 a7 c b k v) := by
  rintro s t he ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> (rw [he _ (by simp [rX0])]; assumption)

theorem rInv_dep (a3 a4 a5 a6 a7 c b k v : Nat) : RegDep rX (rInv a3 a4 a5 a6 a7 c b k v) :=
  regDep_mono (by simp [rX0, rX]) (rInv_dep0 a3 a4 a5 a6 a7 c b k v)

theorem eval_mbpdm {s : BlockState} {R : RegionName} {b st1 st2 o1 o2 : Op .nat []} {K V BK BV xb y1 y2 x1 x2 : Nat}
    (hb : evalOp b s = some (Tile.scalar xb)) (h1 : evalOp st1 s = some (Tile.scalar y1))
    (h2 : evalOp st2 s = some (Tile.scalar y2)) (h3 : evalOp o1 s = some (Tile.scalar x1))
    (h4 : evalOp o2 s = some (Tile.scalar x2)) :
    evalOp (Op.makeBlockPtrDynMetadata R b [K, V] [BK, BV] [st1, st2] [o1, o2]) s =
      some (bpTile R xb K V BK BV y1 y2 x1 x2) := by
  simp only [evalOp, hb, h1, h2, h3, h4, bpTile, List.mapM_cons, List.mapM_nil, Option.bind_some, bind, pure]
  rfl

theorem eval_toNat {s : BlockState} {e : Op .int []} {x : Int} (h : evalOp e s = some (Tile.scalar x)) :
    evalOp e.castIntToNat s = some (Tile.scalar x.toNat) := by
  simp only [evalOp, h, Option.bind_some, bind]
  rfl

theorem eval_toNat' {s : BlockState} {e : Op .int []} {x : Nat} (h : evalOp e s = some (Tile.scalar (x : Int))) :
    evalOp e.castIntToNat s = some (Tile.scalar x) := by
  simpa using eval_toNat h

theorem eval_off32 {s : BlockState} {a : Op .int []} {x : Nat} (n : Nat)
    (ha : evalOp a s = some (Tile.scalar (x : Int))) :
    evalOp (Op.intToSigned 32 (Op.mul NumericDType.int Broadcast.nil a (Op.constNat n).castNatToInt)).castIntToNat s =
      some (Tile.scalar (w32 (x * n))) := by
  apply eval_toNat
  rw [eval_intToSigned]
  simp only [evalOp, ha, Option.bind_some, bind]
  simp only [pure, Tile.scalar, Tile.bop, NumericDType.mul, BitVec.toInt_ofInt,
    Int.ofNat_eq_natCast, Nat.cast_mul]

/-- Footprint of forward program `(k, v, c, b)`: the checked `BTL × BV` tile of
`o` at head `b + B * H * k`, rows `w32 (c * BTL)`, columns `w32 (v * BV)`. -/
def rfFoot (o : RegionName) (s_vo_h s_vo_t s_vo_d BH T DV BTL BV k v c b : Nat) : WriteFootprint :=
  tileFoot o ((b + BH * k) * s_vo_h) T DV BTL BV s_vo_t s_vo_d (w32 (c * BTL)) (w32 (v * BV))

set_option hygiene false in
/-- Shared frame proof of the two `parallel_retention_attention` forward kernels. -/
macro "rf_frame_tac" : tactic => `(tactic| (
  iterate 18
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨_, hw, rfl⟩ := assign_inv hu
    simp [evalOp] at hw
    subst hw
  obtain ⟨s0, h0, h⟩ := cons_inv h
  obtain ⟨cv, hcv, ⟨-, h6⟩ | ⟨hf, -⟩⟩ := ifThen_inv h0
  swap
  · simp [evalOp] at hcv; subst hcv; simp at hf
  iterate 2
    obtain ⟨_, hu, h6⟩ := cons_inv h6
    obtain ⟨_, hw, rfl⟩ := assign_inv hu
    simp [evalOp, BlockState.withGridIndex] at hw
    subst hw
  obtain ⟨_, hw, rfl⟩ := assign_inv (single_run h6)
  simp [evalOp, BlockState.withGridIndex] at hw
  subst hw
  clear h0 hcv
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w0, hw0, rfl⟩ := assign_inv hu
  simp [evalOp, NumericDType.add, NumericDType.sub, NumericDType.div] at hw0
  subst hw0
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w1, hw1, rfl⟩ := assign_inv hu
  by_cases hNV : (DV + BV - 1) / BV = 0
  · unfold Op.truncDiv at hw1
    simp [evalOp, hNV, ComparableDType.ne] at hw1
  have hNV' : ¬ ((DV + BV - 1 : Nat) : Int) / (BV : Int) = 0 := by
    rw [← Int.natCast_div]; exact_mod_cast hNV
  rw [eval_truncDiv_of_eq _ _ _ _ (Tile.scalar (idx.toPids 0 : Int)) (Tile.scalar (((DV + BV - 1) / BV : Nat) : Int))
    (by simp [evalOp, BlockState.withGridIndex]) (by simp [evalOp, ComparableDType.ne, hNV'])] at hw1
  simp only [bop_scalar, ← Int.natCast_div, Option.some.injEq] at hw1
  subst hw1
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w2, hw2, rfl⟩ := assign_inv hu
  rw [eval_truncMod_of_eq _ _ _ _ (Tile.scalar (idx.toPids 0 : Int)) (Tile.scalar (((DV + BV - 1) / BV : Nat) : Int))
    (by simp [evalOp, BlockState.withGridIndex]) (by simp [evalOp, ComparableDType.ne, hNV'])] at hw2
  simp only [bop_scalar, ← Int.natCast_div, ← Int.ofNat_tmod, Option.some.injEq] at hw2
  subst hw2
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨_, -, rfl⟩ := assign_inv hu
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨_, -, rfl⟩ := assign_inv hu
  clear hu
  refine (fun hw => ?_) (HT_run (P := rfFoot o s_vo_h s_vo_t s_vo_d (B * H) T DV BTL BV
      (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2))
    (I := rInv s_vo_h s_vo_t s_vo_d B H (idx.toPids 1) (idx.toPids 2) (idx.toPids 0 / ((DV + BV - 1) / BV))
      (idx.toPids 0 % ((DV + BV - 1) / BV))) (J := fun _ => True) ?_ _ _ ?_ h)
  · intro r o' hno
    rw [← hw.2 r o' hno]
    simp [BlockState.withGridIndex]
  · clear h
    repeat refine ht_keeps_cons (rInv_dep _ _ _ _ _ _ _ _ _) rfl ?_
    refine ht_cons (J := fun s => s.regs .blockPtr [BTL, BV] "p_o" = some (bpTile o
      ((idx.toPids 2 + B * H * (idx.toPids 0 / ((DV + BV - 1) / BV))) * s_vo_h) T DV BTL BV s_vo_t s_vo_d
      (w32 (idx.toPids 1 * BTL)) (w32 (idx.toPids 0 % ((DV + BV - 1) / BV) * BV)))) (hs_assign ?_) ?_
    · rintro s w ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ hw
      rw [eval_mbpdm (eval_toNat' (x := (idx.toPids 2 + B * H * (idx.toPids 0 / ((DV + BV - 1) / BV))) * s_vo_h) ?_)
        (eval_toNat' (x := s_vo_t) ?_) (eval_toNat' (x := s_vo_d) ?_)
        (eval_off32 (x := idx.toPids 1) BTL ?_) (eval_off32 (x := idx.toPids 0 % ((DV + BV - 1) / BV)) BV ?_)] at hw
      · cases hw
        exact BlockState.setReg_same _ _ _ _ _
      · simp [evalOp, h1, h4, h5, h7, h8, NumericDType.add, NumericDType.mul]
      · simp [evalOp, h2]
      · simp [evalOp, h3]
      · simp [evalOp, h6]
      · simp [evalOp, h9]
    refine ht_cons (hs_bp (fun s t he hs => by rw [he]; exact hs) (fun s hs => hs) (fun a ha => ha)) ?_
    intro s t _ h
    simp at h
    subst h
    exact ⟨trivial, BlockState.writeWithin_refl _ _⟩
  · refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp
  ))

/-- Row `parallel_retention_attention`, kernel `parallel_retention_fwd_kernel`:
a successful run of program `(i_kv, i_c, i_bh)` changes memory only inside
`rfFoot`, with `i_k = i_kv // NV`, `i_v = i_kv % NV`, `NV = cdiv(DV, BV)`. The
loops load only. Structural only; FP value waits for upstream. -/
theorem rf_frame (q k v o : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BTL BTS BK BV DK DV : Nat) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) (st t : BlockState)
    (h : exec (forwardPastedKernel q k v o s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale
      BTL BTS BK BV DK DV).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o', ¬ rfFoot o s_vo_h s_vo_t s_vo_d (B * H) T DV BTL BV
      (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2) (r, o') → t.mem r o' = st.mem r o' := by
  unfold exec at h
  simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind, ↓reduceIte] at h
  rf_frame_tac

/-- Row `parallel_retention_attention`, kernel `parallel_retention_fwd_fused_kernel`:
the same footprint as `rf_frame`. Structural only; FP value waits for upstream. -/
theorem rf_fused_frame (q k v o : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BTL BTS BK BV DK DV : Nat) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) (st t : BlockState)
    (h : exec (fusedForwardPastedKernel q k v o s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale
      BTL BTS BK BV DK DV).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o', ¬ rfFoot o s_vo_h s_vo_t s_vo_d (B * H) T DV BTL BV
      (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2) (r, o') → t.mem r o' = st.mem r o' := by
  unfold exec at h
  simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind, ↓reduceIte] at h
  rf_frame_tac

theorem mul_lt_pow31 {c G X : Nat} (hc : c < G) (hG : G * X ≤ 2 ^ 31) : c * X < 2 ^ 31 := by
  rcases Nat.eq_zero_or_pos X with rfl | hX
  · simp
  · exact lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hc hX) hG

/-- Under the `tl.int32` no-overflow premises, the forward footprint of program
`idx` is `tileFoot` at rows `c * BTL` and columns `v * BV`. -/
theorem rfFoot_eq {o : RegionName} {s_vo_h s_vo_t s_vo_d BH T DV BTL BV G0 G1 G2 NK : Nat}
    (hG0 : G0 ≤ NK * ((DV + BV - 1) / BV)) (hG1 : G1 * BTL ≤ 2 ^ 31) (hNV : (DV + BV - 1) / BV * BV ≤ 2 ^ 31)
    (idx : GridIndex (grid3D G0 G1 G2)) :
    rfFoot o s_vo_h s_vo_t s_vo_d BH T DV BTL BV (idx.toPids 0 / ((DV + BV - 1) / BV))
      (idx.toPids 0 % ((DV + BV - 1) / BV)) (idx.toPids 1) (idx.toPids 2) =
    tileFoot o ((idx.toPids 2 + BH * (idx.toPids 0 / ((DV + BV - 1) / BV))) * s_vo_h) T DV BTL BV s_vo_t s_vo_d
      (idx.toPids 1 * BTL) (idx.toPids 0 % ((DV + BV - 1) / BV) * BV) := by
  obtain ⟨h0, h1, -⟩ := grid3D_pid_lt idx
  have hpos : 0 < (DV + BV - 1) / BV := Nat.pos_of_ne_zero (fun e => by
    rw [e, Nat.mul_zero] at hG0; omega)
  unfold rfFoot
  rw [w32_of_lt (mul_lt_pow31 h1 hG1), w32_of_lt (mul_lt_pow31 (Nat.mod_lt _ hpos) hNV)]

theorem rfFoot_disjoint {o : RegionName} {s_vo_h s_vo_t s_vo_d BH T DV BTL BV G0 G1 G2 NK : Nat}
    (hG0 : G0 ≤ NK * ((DV + BV - 1) / BV)) (hG1 : G1 * BTL ≤ 2 ^ 31) (hNV : (DV + BV - 1) / BV * BV ≤ 2 ^ 31)
    (hG2 : G2 ≤ BH) (hsd : 0 < s_vo_d) (hV : DV * s_vo_d ≤ s_vo_t) (hT : T * s_vo_t ≤ s_vo_h)
    (i j : GridIndex (grid3D G0 G1 G2)) (hij : i ≠ j) (a : MemCellAddr) :
    rfFoot o s_vo_h s_vo_t s_vo_d BH T DV BTL BV (i.toPids 0 / ((DV + BV - 1) / BV))
      (i.toPids 0 % ((DV + BV - 1) / BV)) (i.toPids 1) (i.toPids 2) a →
    rfFoot o s_vo_h s_vo_t s_vo_d BH T DV BTL BV (j.toPids 0 / ((DV + BV - 1) / BV))
      (j.toPids 0 % ((DV + BV - 1) / BV)) (j.toPids 1) (j.toPids 2) a → False := by
  obtain ⟨-, -, hbi⟩ := grid3D_pid_lt i
  obtain ⟨-, -, hbj⟩ := grid3D_pid_lt j
  rw [rfFoot_eq hG0 hG1 hNV, rfFoot_eq hG0 hG1 hNV]
  rintro ⟨h1, r, c, hr, hc, hrow, hcol, he⟩ ⟨h2, r', c', hr', hc', hrow', hcol', he'⟩
  obtain ⟨e1, e2, e3⟩ := hrc_inj hsd hV hT hrow hcol hrow' hcol' (he.symm.trans he')
  obtain ⟨eb, ek⟩ := head_inj (by omega) (by omega) e1
  exact hij (grid3D_ext (kv_ext ek (mr_inj hc hc' e3).1) (mr_inj hr hr' e2).1 eb)

theorem rfFoot_inBounds {o : RegionName} {s_vo_h s_vo_t s_vo_d BH T DV BTL BV G0 G1 G2 NK : Nat}
    (hG0 : G0 ≤ NK * ((DV + BV - 1) / BV)) (hG1 : G1 * BTL ≤ 2 ^ 31) (hNV : (DV + BV - 1) / BV * BV ≤ 2 ^ 31)
    (hG2 : G2 ≤ BH) (hsd : 0 < s_vo_d) (hV : DV * s_vo_d ≤ s_vo_t) (hT : T * s_vo_t ≤ s_vo_h)
    (idx : GridIndex (grid3D G0 G1 G2)) (a : MemCellAddr)
    (ha : rfFoot o s_vo_h s_vo_t s_vo_d BH T DV BTL BV (idx.toPids 0 / ((DV + BV - 1) / BV))
      (idx.toPids 0 % ((DV + BV - 1) / BV)) (idx.toPids 1) (idx.toPids 2) a) :
    a.1 = o ∧ a.2 < BH * NK * s_vo_h := by
  obtain ⟨h0, -, h2⟩ := grid3D_pid_lt idx
  have hX := head_lt (lt_of_lt_of_le h2 hG2) (kv_div_lt h0 hG0)
  rw [rfFoot_eq hG0 hG1 hNV] at ha
  obtain ⟨h1, r, c, hr, hc, hrow, hcol, he⟩ := ha
  exact ⟨h1, he ▸ hrc_lt hsd hV hT hX hrow hcol⟩

/-- Row `parallel_retention_attention`, kernels `parallel_retention_fwd_kernel`
and `parallel_retention_fwd_fused_kernel` on grid `(G0, G1, G2)`:
write-disjointness across programs, the whole-grid lift, and in-bounds writes
below `B * H * NK * s_vo_h`. The `o` store has `boundary_check=(0, 1)`.
Premises: `G0 ≤ NK * NV` (`NV = cdiv(DV, BV)`), `G2 ≤ B * H`, the nested
strides of `o`, and no `tl.int32` overflow of the block offsets
(`G1 * BTL ≤ 2^31`, `NV * BV ≤ 2^31`). Structural only; FP value waits for
upstream. -/
theorem parallel_retention_fwd_structural (q k v o : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BTL BTS BK BV DK DV G0 G1 G2 NK : Nat) (st : BlockState)
    (hG0 : G0 ≤ NK * ((DV + BV - 1) / BV)) (hG1 : G1 * BTL ≤ 2 ^ 31) (hNV : (DV + BV - 1) / BV * BV ≤ 2 ^ 31)
    (hG2 : G2 ≤ B * H) (hsd : 0 < s_vo_d) (hV : DV * s_vo_d ≤ s_vo_t) (hT : T * s_vo_t ≤ s_vo_h) :
    GridStructural (forwardPastedKernel q k v o s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale
        BTL BTS BK BV DK DV).toAlgKernel (grid3D G0 G1 G2)
        (fun idx => rfFoot o s_vo_h s_vo_t s_vo_d (B * H) T DV BTL BV (idx.toPids 0 / ((DV + BV - 1) / BV))
          (idx.toPids 0 % ((DV + BV - 1) / BV)) (idx.toPids 1) (idx.toPids 2)) st ∧
      GridStructural (fusedForwardPastedKernel q k v o s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T scale
        BTL BTS BK BV DK DV).toAlgKernel (grid3D G0 G1 G2)
        (fun idx => rfFoot o s_vo_h s_vo_t s_vo_d (B * H) T DV BTL BV (idx.toPids 0 / ((DV + BV - 1) / BV))
          (idx.toPids 0 % ((DV + BV - 1) / BV)) (idx.toPids 1) (idx.toPids 2)) st ∧
      (∀ (idx : GridIndex (grid3D G0 G1 G2)) a, rfFoot o s_vo_h s_vo_t s_vo_d (B * H) T DV BTL BV
        (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV)) (idx.toPids 1)
        (idx.toPids 2) a → a.1 = o ∧ a.2 < B * H * NK * s_vo_h) :=
  ⟨gridStructural_of (fun idx t h => rf_frame q k v o s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T
      scale BTL BTS BK BV DK DV idx st t h) (rfFoot_disjoint hG0 hG1 hNV hG2 hsd hV hT),
    gridStructural_of (fun idx t h => rf_fused_frame q k v o s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
      B H T scale BTL BTS BK BV DK DV idx st t h) (rfFoot_disjoint hG0 hG1 hNV hG2 hsd hV hT),
    rfFoot_inBounds hG0 hG1 hNV hG2 hsd hV hT⟩

/-! #### Tracked scalar registers

The backward kernels copy the program coordinates and the scalar arguments into
fresh procedure-argument registers before each inlined call. `RI Ln Li` tracks
the `nat` and `int` scalar registers listed in `Ln` and `Li`; the lemmas below
update the lists across one assignment. -/

def lk {α : Type} : List (RegName × Option α) → RegName → Option α
  | [], _ => none
  | p :: l, m => if p.1 = m then p.2 else lk l m

/-- The first entry for a name wins; `none` marks a register whose value is
not tracked. -/
def RI (Ln : List (RegName × Option Nat)) (Li : List (RegName × Option Int)) (s : BlockState) : Prop :=
  (∀ m x, lk Ln m = some x → s.regs .nat [] m = some (Tile.scalar x)) ∧
    (∀ m x, lk Li m = some x → s.regs .int [] m = some (Tile.scalar x))

/-- Tracked names plus the three store pointers, so `ht_keeps_cons` stops at
the pointer assignments. -/
def riX (Ln : List (RegName × Option Nat)) (Li : List (RegName × Option Int)) : List RegName :=
  ["query_p_dq", "p_dk", "p_dv"] ++ Ln.map Prod.fst ++ Li.map Prod.fst

theorem lk_mem {α : Type} {l : List (RegName × Option α)} {m : RegName} {x : α} (h : lk l m = some x) :
    m ∈ l.map Prod.fst := by
  induction l with
  | nil => simp [lk] at h
  | cons p l ih =>
    unfold lk at h
    split at h
    · rename_i hp; simp [hp]
    · exact List.mem_cons_of_mem _ (ih h)

theorem ri_dep (Ln : List (RegName × Option Nat)) (Li : List (RegName × Option Int)) :
    RegDep (riX Ln Li) (RI Ln Li) := by
  rintro s t he ⟨h1, h2⟩
  refine ⟨fun m x hm => ?_, fun m x hm => ?_⟩
  · rw [he _ (by simp only [riX, List.mem_append]; exact Or.inl (Or.inr (lk_mem hm)))]
    exact h1 m x hm
  · rw [he _ (by simp only [riX, List.mem_append]; exact Or.inr (lk_mem hm))]
    exact h2 m x hm

theorem lk_cons {α : Type} {l : List (RegName × Option α)} {n m : RegName} {a : Option α} {x : α}
    (h : lk ((n, a) :: l) m = some x) : (m = n ∧ a = some x) ∨ (m ≠ n ∧ lk l m = some x) := by
  unfold lk at h
  split at h
  · rename_i hp; exact Or.inl ⟨hp.symm, h⟩
  · rename_i hp; exact Or.inr ⟨fun e => hp e.symm, h⟩

theorem hs_ri_kill {Ln : List (RegName × Option Nat)} {Li : List (RegName × Option Int)} {P : WriteFootprint}
    {d : TileDType} {sh : TileShape} {n : RegName} {e : Op d sh}
    (_hn : (["query_p_dq", "p_dk", "p_dv"] : List RegName).contains n = Bool.false) :
    HS (RI Ln Li) (RI ((n, none) :: Ln) ((n, none) :: Li)) P (.assign d sh n e) := by
  refine hs_assign (fun s v h _ => ⟨fun m x hm => ?_, fun m x hm => ?_⟩)
  · rcases lk_cons hm with ⟨-, h'⟩ | ⟨hne, h'⟩
    · cases h'
    · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne]; exact h.1 m x h'
  · rcases lk_cons hm with ⟨-, h'⟩ | ⟨hne, h'⟩
    · cases h'
    · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne]; exact h.2 m x h'

theorem hs_ri_int {Ln : List (RegName × Option Nat)} {Li : List (RegName × Option Int)} {P : WriteFootprint}
    {n : RegName} {e : Op .int []} {x : Int} (he : ∀ s, RI Ln Li s → evalOp e s = some (Tile.scalar x)) :
    HS (RI Ln Li) (RI ((n, none) :: Ln) ((n, some x) :: Li)) P (.assign .int [] n e) := by
  refine hs_assign (fun s v h hv => ?_)
  rw [he s h] at hv
  cases hv
  refine ⟨fun m y hm => ?_, fun m y hm => ?_⟩
  · rcases lk_cons hm with ⟨-, h'⟩ | ⟨hne, h'⟩
    · cases h'
    · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne]; exact h.1 m y h'
  · rcases lk_cons hm with ⟨rfl, h'⟩ | ⟨hne, h'⟩
    · cases h'; exact BlockState.setReg_same _ _ _ _ _
    · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne]; exact h.2 m y h'

theorem hs_ri_nat {Ln : List (RegName × Option Nat)} {Li : List (RegName × Option Int)} {P : WriteFootprint}
    {n : RegName} {x : Nat} :
    HS (RI Ln Li) (RI ((n, some x) :: Ln) ((n, none) :: Li)) P (.assign .nat [] n (Op.constNat x)) := by
  refine hs_assign (fun s v h hv => ?_)
  simp at hv
  subst hv
  refine ⟨fun m y hm => ?_, fun m y hm => ?_⟩
  · rcases lk_cons hm with ⟨rfl, h'⟩ | ⟨hne, h'⟩
    · cases h'; exact BlockState.setReg_same _ _ _ _ _
    · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne]; exact h.1 m y h'
  · rcases lk_cons hm with ⟨-, h'⟩ | ⟨hne, h'⟩
    · cases h'
    · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ hne]; exact h.2 m y h'

theorem hs_ri_cast {Ln : List (RegName × Option Nat)} {Li : List (RegName × Option Int)} {P : WriteFootprint}
    {n m : RegName} {x : Nat} (hm : lk Ln m = some x) :
    HS (RI Ln Li) (RI ((n, none) :: Ln) ((n, some (x : Int)) :: Li)) P
      (.assign .int [] n (Op.ref .nat [] m).castNatToInt) :=
  hs_ri_int (fun s h => by simp [evalOp, h.1 m x hm])

theorem hs_ri_ref {Ln : List (RegName × Option Nat)} {Li : List (RegName × Option Int)} {P : WriteFootprint}
    {n m : RegName} {x : Int} (hm : lk Li m = some x) :
    HS (RI Ln Li) (RI ((n, none) :: Ln) ((n, some x) :: Li)) P (.assign .int [] n (Op.ref .int [] m)) :=
  hs_ri_int (fun s h => by simp [h.2 m x hm])

theorem ri_fresh {Ln : List (RegName × Option Nat)} {Li : List (RegName × Option Int)} {s : BlockState}
    (h : RI Ln Li s) {n : RegName} (hn : n ∉ Ln.map Prod.fst) (hn' : n ∉ Li.map Prod.fst)
    (d : TileDType) (sh : TileShape) (v : Tile d sh) : RI Ln Li (s.setReg n d sh v) := by
  refine ⟨fun m x hm => ?_, fun m x hm => ?_⟩
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (fun e => hn (by subst e; exact lk_mem hm))]; exact h.1 m x hm
  · rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (fun e => hn' (by subst e; exact lk_mem hm))]; exact h.2 m x hm

theorem ri_regs {Ln : List (RegName × Option Nat)} {Li : List (RegName × Option Int)} {s t : BlockState}
    (he : t.regs = s.regs) (h : RI Ln Li s) : RI Ln Li t := by
  unfold RI at *; rw [he]; exact h

theorem hs_ri_ptr {Ln : List (RegName × Option Nat)} {Li : List (RegName × Option Int)} {R : BlockState → Prop}
    {P : WriteFootprint} {sh : TileShape} {n : RegName} {e : Op .blockPtr sh} {T : Tile .blockPtr sh}
    (hn : n ∉ Ln.map Prod.fst) (hn' : n ∉ Li.map Prod.fst) (hR : ∀ s v, R s → R (s.setReg n .blockPtr sh v))
    (he : ∀ s, RI Ln Li s → evalOp e s = some T) :
    HS (fun s => RI Ln Li s ∧ R s) (fun s => (RI Ln Li s ∧ R s) ∧ s.regs .blockPtr sh n = some T) P
      (.assign .blockPtr sh n e) := by
  refine hs_assign (fun s v h hv => ?_)
  rw [he s h.1] at hv
  cases hv
  exact ⟨⟨ri_fresh h.1 hn hn' _ _ _, hR s _ h.2⟩, BlockState.setReg_same _ _ _ _ _⟩

theorem ht_weak {I I' J : BlockState → Prop} {P : WriteFootprint} {l : List Stmt} (hI : ∀ s, I s → I' s)
    (h : HT I' J P l) : HT I J P l := fun s t hs hr => h s t (hI s hs) hr

/-- Walks tracked-register assignments and register-only statements. -/
macro "ri_walk" : tactic => `(tactic| repeat (first
  | refine ht_cons hs_ri_nat ?_
  | refine ht_cons (hs_ri_cast rfl) ?_
  | refine ht_cons (hs_ri_ref rfl) ?_
  | refine ht_keeps_cons (ri_dep _ _) rfl ?_
  | refine ht_cons (hs_ri_kill rfl) ?_))

/-- Footprint of backward program `(k, v, c, b)`: the checked `BTL × BK` tiles
of `dq` and `dk` at head `b + B * H * v` (rows `w32 (c * BTL)`, columns
`w32 (k * BK)`) and the checked `BTL × BV` tile of `dv` at head
`b + B * H * k` (rows `w32 (c * BTL)`, columns `w32 (v * BV)`). -/
def rbFoot (dq dk dv : RegionName) (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T DK DV BTL BK BV k v c b : Nat) :
    WriteFootprint := fun a =>
  tileFoot dq ((b + BH * v) * s_qk_h) T DK BTL BK s_qk_t s_qk_d (w32 (c * BTL)) (w32 (k * BK)) a ∨
  tileFoot dk ((b + BH * v) * s_qk_h) T DK BTL BK s_qk_t s_qk_d (w32 (c * BTL)) (w32 (k * BK)) a ∨
  tileFoot dv ((b + BH * k) * s_vo_h) T DV BTL BV s_vo_t s_vo_d (w32 (c * BTL)) (w32 (v * BV)) a

set_option hygiene false in
/-- Shared frame proof of the two `parallel_retention_attention` backward kernels. -/
macro "rb_frame_tac" : tactic => `(tactic| (
  iterate 18
    obtain ⟨_, hu, h⟩ := cons_inv h
    obtain ⟨_, hw, rfl⟩ := assign_inv hu
    simp [evalOp] at hw
    subst hw
  obtain ⟨s0, h0, h⟩ := cons_inv h
  obtain ⟨cv, hcv, ⟨-, h6⟩ | ⟨hf, -⟩⟩ := ifThen_inv h0
  swap
  · simp [evalOp] at hcv; subst hcv; simp at hf
  iterate 2
    obtain ⟨_, hu, h6⟩ := cons_inv h6
    obtain ⟨_, hw, rfl⟩ := assign_inv hu
    simp [evalOp, BlockState.withGridIndex] at hw
    subst hw
  obtain ⟨_, hw, rfl⟩ := assign_inv (single_run h6)
  simp [evalOp, BlockState.withGridIndex] at hw
  subst hw
  clear h0 hcv
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w0, hw0, rfl⟩ := assign_inv hu
  simp [evalOp, NumericDType.add, NumericDType.sub, NumericDType.div] at hw0
  subst hw0
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w1, hw1, rfl⟩ := assign_inv hu
  by_cases hNV : (DV + BV - 1) / BV = 0
  · unfold Op.truncDiv at hw1
    simp [evalOp, hNV, ComparableDType.ne] at hw1
  have hNV' : ¬ ((DV + BV - 1 : Nat) : Int) / (BV : Int) = 0 := by
    rw [← Int.natCast_div]; exact_mod_cast hNV
  rw [eval_truncDiv_of_eq _ _ _ _ (Tile.scalar (idx.toPids 0 : Int)) (Tile.scalar (((DV + BV - 1) / BV : Nat) : Int))
    (by simp [evalOp, BlockState.withGridIndex]) (by simp [evalOp, ComparableDType.ne, hNV'])] at hw1
  simp only [bop_scalar, ← Int.natCast_div, Option.some.injEq] at hw1
  subst hw1
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨w2, hw2, rfl⟩ := assign_inv hu
  rw [eval_truncMod_of_eq _ _ _ _ (Tile.scalar (idx.toPids 0 : Int)) (Tile.scalar (((DV + BV - 1) / BV : Nat) : Int))
    (by simp [evalOp, BlockState.withGridIndex]) (by simp [evalOp, ComparableDType.ne, hNV'])] at hw2
  simp only [bop_scalar, ← Int.natCast_div, ← Int.ofNat_tmod, Option.some.injEq] at hw2
  subst hw2
  obtain ⟨_, hu, h⟩ := cons_inv h
  obtain ⟨_, -, rfl⟩ := assign_inv hu
  clear hu
  refine (fun hw => ?_) (HT_run (P := rbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T DK DV
      BTL BK BV (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2))
    (I := RI [] [("i_c", some (idx.toPids 1 : Int)), ("i_bh", some (idx.toPids 2 : Int)),
      ("i_k", some ((idx.toPids 0 / ((DV + BV - 1) / BV) : Nat) : Int)),
      ("i_v", some ((idx.toPids 0 % ((DV + BV - 1) / BV) : Nat) : Int))]) (J := fun _ => True) ?_ _ _ ?_ h)
  · intro r o' hno
    rw [← hw.2 r o' hno]
    simp [BlockState.withGridIndex]
  · clear h
    ri_walk
    refine ht_weak (I' := fun s => RI _ _ s ∧ True) (fun s hs => ⟨hs, trivial⟩) ?_
    refine ht_cons (hs_ri_ptr (by simp) (by simp) (fun _ _ _ => trivial)
      (fun s hs => eval_mbpdm
        (eval_toNat' (x := ((idx.toPids 2) + B * H * (idx.toPids 0 % ((DV + BV - 1) / BV))) * s_qk_h) (by simp [evalOp, hs.2 "__veritile_argument_18379874528259158415_0" _ rfl, hs.2 "__veritile_argument_18379874528259158415_11" _ rfl, hs.2 "__veritile_argument_18379874528259158415_12" _ rfl,
          hs.2 "__veritile_argument_18379874528259158415_3" _ rfl, hs.2 "__veritile_argument_18379874528259158415_5" _ rfl, NumericDType.add, NumericDType.mul]))
        (eval_toNat' (x := s_qk_t) (by simp [evalOp, hs.2 "__veritile_argument_18379874528259158415_6" _ rfl]))
        (eval_toNat' (x := s_qk_d) (by simp [evalOp, hs.2 "__veritile_argument_18379874528259158415_7" _ rfl]))
        (eval_off32 (x := (idx.toPids 1)) BTL (by simp [evalOp, hs.2 "__veritile_argument_18379874528259158415_1" _ rfl]))
        (eval_off32 (x := (idx.toPids 0 / ((DV + BV - 1) / BV))) BK (by simp [evalOp, hs.2 "__veritile_argument_18379874528259158415_2" _ rfl])))) ?_
    refine ht_cons (hs_bp (fun s t he hs => ⟨⟨ri_regs he hs.1.1, trivial⟩, he ▸ hs.2⟩) (fun s hs => hs.2)
      (fun a ha => Or.inl ha)) ?_
    refine ht_weak (fun s hs => hs.1.1) ?_
    ri_walk
    refine ht_weak (I' := fun s => RI _ _ s ∧ True) (fun s hs => ⟨hs, trivial⟩) ?_
    refine ht_cons (hs_ri_ptr (by simp) (by simp) (fun _ _ _ => trivial)
      (fun s hs => eval_mbpdm
        (eval_toNat' (x := ((idx.toPids 2) + B * H * (idx.toPids 0 % ((DV + BV - 1) / BV))) * s_qk_h) (by simp [evalOp, hs.2 "__veritile_argument_16973089353068028100_0" _ rfl, hs.2 "__veritile_argument_16973089353068028100_11" _ rfl, hs.2 "__veritile_argument_16973089353068028100_12" _ rfl,
          hs.2 "__veritile_argument_16973089353068028100_3" _ rfl, hs.2 "__veritile_argument_16973089353068028100_5" _ rfl, NumericDType.add, NumericDType.mul]))
        (eval_toNat' (x := s_qk_t) (by simp [evalOp, hs.2 "__veritile_argument_16973089353068028100_6" _ rfl]))
        (eval_toNat' (x := s_qk_d) (by simp [evalOp, hs.2 "__veritile_argument_16973089353068028100_7" _ rfl]))
        (eval_off32 (x := (idx.toPids 1)) BTL (by simp [evalOp, hs.2 "__veritile_argument_16973089353068028100_1" _ rfl]))
        (eval_off32 (x := (idx.toPids 0 / ((DV + BV - 1) / BV))) BK (by simp [evalOp, hs.2 "__veritile_argument_16973089353068028100_2" _ rfl])))) ?_
    refine ht_weak (I' := fun s => RI _ _ s ∧ (True ∧ s.regs .blockPtr [BTL, BK] "p_dk" = some (bpTile dk (((idx.toPids 2) + B * H * (idx.toPids 0 % ((DV + BV - 1) / BV))) * s_qk_h) T DK BTL BK s_qk_t s_qk_d (w32 ((idx.toPids 1) * BTL)) (w32 ((idx.toPids 0 / ((DV + BV - 1) / BV)) * BK)))))
      (fun s hs => ⟨hs.1.1, trivial, hs.2⟩) ?_
    refine ht_cons (hs_ri_ptr (R := fun s => True ∧ s.regs .blockPtr [BTL, BK] "p_dk" = some (bpTile dk (((idx.toPids 2) + B * H * (idx.toPids 0 % ((DV + BV - 1) / BV))) * s_qk_h) T DK BTL BK s_qk_t s_qk_d (w32 ((idx.toPids 1) * BTL)) (w32 ((idx.toPids 0 / ((DV + BV - 1) / BV)) * BK)))) (by simp) (by simp)
      (fun s v h => ⟨trivial, by rw [BlockState.setReg_ne_name _ _ _ _ _ _ _ _ (by decide)]; exact h.2⟩)
      (fun s hs => eval_mbpdm
        (eval_toNat' (x := ((idx.toPids 2) + B * H * (idx.toPids 0 / ((DV + BV - 1) / BV))) * s_vo_h) (by simp [evalOp, hs.2 "__veritile_argument_16973089353068028100_0" _ rfl, hs.2 "__veritile_argument_16973089353068028100_11" _ rfl, hs.2 "__veritile_argument_16973089353068028100_12" _ rfl,
          hs.2 "__veritile_argument_16973089353068028100_2" _ rfl, hs.2 "__veritile_argument_16973089353068028100_8" _ rfl, NumericDType.add, NumericDType.mul]))
        (eval_toNat' (x := s_vo_t) (by simp [evalOp, hs.2 "__veritile_argument_16973089353068028100_9" _ rfl]))
        (eval_toNat' (x := s_vo_d) (by simp [evalOp, hs.2 "__veritile_argument_16973089353068028100_10" _ rfl]))
        (eval_off32 (x := (idx.toPids 1)) BTL (by simp [evalOp, hs.2 "__veritile_argument_16973089353068028100_1" _ rfl]))
        (eval_off32 (x := (idx.toPids 0 % ((DV + BV - 1) / BV))) BV (by simp [evalOp, hs.2 "__veritile_argument_16973089353068028100_3" _ rfl])))) ?_
    refine ht_cons (hs_bp (fun s t he hs => ⟨⟨ri_regs he hs.1.1, trivial, he ▸ hs.1.2.2⟩, he ▸ hs.2⟩)
      (fun s hs => hs.1.2.2) (fun a ha => Or.inr (Or.inl ha))) ?_
    refine ht_cons (hs_bp (fun s t he hs => ⟨⟨ri_regs he hs.1.1, trivial, he ▸ hs.1.2.2⟩, he ▸ hs.2⟩)
      (fun s hs => hs.2) (fun a ha => Or.inr (Or.inr ha))) ?_
    intro s t _ h
    simp at h
    subst h
    exact ⟨trivial, BlockState.writeWithin_refl _ _⟩
  · refine ⟨fun m x hm => by simp [lk] at hm, fun m x hm => ?_⟩
    simp only [lk] at hm
    split_ifs at hm <;> subst_vars <;> cases hm <;> simp
  ))

set_option maxHeartbeats 1000000 in
/-- Row `parallel_retention_attention`, kernel `parallel_retention_bwd_kernel`
(which inlines `_parallel_retention_bwd_dq` and `_parallel_retention_bwd_dkv`):
a successful run of program `(i_kv, i_c, i_bh)` changes memory only inside
`rbFoot`. The loops load only; the procedure-argument copies of `i_bh`, `i_c`,
`i_k`, `i_v` and the strides are tracked with `RI`. Structural only; FP value
waits for upstream. -/
theorem rb_frame (q k v «do» dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BTL BTS BK BV DK DV : Nat) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) (st t : BlockState)
    (h : exec (backwardPastedKernel q k v «do» dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
      B H T scale BTL BTS BK BV DK DV).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o', ¬ rbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T DK DV BTL BK BV
      (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2) (r, o') → t.mem r o' = st.mem r o' := by
  unfold exec at h
  simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind, ↓reduceIte] at h
  rb_frame_tac

set_option maxHeartbeats 1000000 in
/-- Row `parallel_retention_attention`, kernel `parallel_retention_bwd_fused_kernel`:
the same footprint as `rb_frame`. Structural only; FP value waits for upstream. -/
theorem rb_fused_frame (q k v «do» dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BTL BTS BK BV DK DV : Nat) {G0 G1 G2 : Nat} (idx : GridIndex (grid3D G0 G1 G2)) (st t : BlockState)
    (h : exec (fusedBackwardPastedKernel q k v «do» dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
      B H T scale BTL BTS BK BV DK DV).toAlgKernel (st.withGridIndex idx) = some t) :
    ∀ r o', ¬ rbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T DK DV BTL BK BV
      (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV))
      (idx.toPids 1) (idx.toPids 2) (r, o') → t.mem r o' = st.mem r o' := by
  unfold exec at h
  simp only [ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
    ComputeOp.toAlgorithm?, ComputeDType.eraseDType, Except.bind, bind, ↓reduceIte] at h
  rb_frame_tac

theorem rbFoot_eq {dq dk dv : RegionName}
    {s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T DK DV BTL BK BV G0 G1 G2 NK : Nat}
    (hG0 : G0 ≤ NK * ((DV + BV - 1) / BV)) (hG1 : G1 * BTL ≤ 2 ^ 31) (hNK : NK * BK ≤ 2 ^ 31)
    (hNV : (DV + BV - 1) / BV * BV ≤ 2 ^ 31) (idx : GridIndex (grid3D G0 G1 G2)) :
    rbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T DK DV BTL BK BV
      (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV)) (idx.toPids 1) (idx.toPids 2) =
    pbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T DK DV BTL BK BV
      (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV)) (idx.toPids 1) (idx.toPids 2) := by
  obtain ⟨h0, h1, -⟩ := grid3D_pid_lt idx
  have hpos : 0 < (DV + BV - 1) / BV := Nat.pos_of_ne_zero (fun e => by
    rw [e, Nat.mul_zero] at hG0; omega)
  unfold rbFoot pbFoot
  rw [w32_of_lt (mul_lt_pow31 h1 hG1), w32_of_lt (mul_lt_pow31 (Nat.mod_lt _ hpos) hNV),
    w32_of_lt (mul_lt_pow31 (kv_div_lt h0 hG0) hNK)]

/-- Row `parallel_retention_attention`, kernels `parallel_retention_bwd_kernel`
and `parallel_retention_bwd_fused_kernel` on grid `(G0, G1, G2)`:
write-disjointness across programs, the whole-grid lift, and in-bounds writes
below `B * H * NV * s_qk_h` (`dq`, `dk`) and `B * H * NK * s_vo_h` (`dv`). Every
store has `boundary_check=(0, 1)`. Premises: `dv` differs from `dq` and `dk`;
`G0 ≤ NK * NV` (`NV = cdiv(DV, BV)`); `G2 ≤ B * H`; the nested strides of
`dq`, `dk` (`s_qk_*`) and `dv` (`s_vo_*`); no `tl.int32` overflow of the block
offsets (`G1 * BTL`, `NK * BK`, `NV * BV` at most `2^31`). Structural only; FP
value waits for upstream. -/
theorem parallel_retention_bwd_structural (q k v «do» dq dk dv : RegionName)
    (s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d B H T : Nat) (scale : ℝ)
    (BTL BTS BK BV DK DV G0 G1 G2 NK : Nat) (st : BlockState) (hqv : dq ≠ dv) (hkv : dk ≠ dv)
    (hG0 : G0 ≤ NK * ((DV + BV - 1) / BV)) (hG1 : G1 * BTL ≤ 2 ^ 31) (hNK : NK * BK ≤ 2 ^ 31)
    (hNV : (DV + BV - 1) / BV * BV ≤ 2 ^ 31) (hG2 : G2 ≤ B * H)
    (hqd : 0 < s_qk_d) (hK : DK * s_qk_d ≤ s_qk_t) (hTq : T * s_qk_t ≤ s_qk_h)
    (hsd : 0 < s_vo_d) (hV : DV * s_vo_d ≤ s_vo_t) (hT : T * s_vo_t ≤ s_vo_h) :
    GridStructural (backwardPastedKernel q k v «do» dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
        B H T scale BTL BTS BK BV DK DV).toAlgKernel (grid3D G0 G1 G2)
        (fun idx => rbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T DK DV BTL BK BV
          (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV))
          (idx.toPids 1) (idx.toPids 2)) st ∧
      GridStructural (fusedBackwardPastedKernel q k v «do» dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t
        s_vo_d B H T scale BTL BTS BK BV DK DV).toAlgKernel (grid3D G0 G1 G2)
        (fun idx => rbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T DK DV BTL BK BV
          (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV))
          (idx.toPids 1) (idx.toPids 2)) st ∧
      (∀ (idx : GridIndex (grid3D G0 G1 G2)) a, rbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d
        (B * H) T DK DV BTL BK BV (idx.toPids 0 / ((DV + BV - 1) / BV)) (idx.toPids 0 % ((DV + BV - 1) / BV))
        (idx.toPids 1) (idx.toPids 2) a →
        ((a.1 = dq ∨ a.1 = dk) ∧ a.2 < B * H * ((DV + BV - 1) / BV) * s_qk_h) ∨
          (a.1 = dv ∧ a.2 < B * H * NK * s_vo_h)) := by
  have hdis : ∀ i j : GridIndex (grid3D G0 G1 G2), i ≠ j → ∀ a,
      rbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T DK DV BTL BK BV
        (i.toPids 0 / ((DV + BV - 1) / BV)) (i.toPids 0 % ((DV + BV - 1) / BV)) (i.toPids 1) (i.toPids 2) a →
      rbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d (B * H) T DK DV BTL BK BV
        (j.toPids 0 / ((DV + BV - 1) / BV)) (j.toPids 0 % ((DV + BV - 1) / BV)) (j.toPids 1) (j.toPids 2) a →
      False := by
    intro i j hij a
    rw [rbFoot_eq hG0 hG1 hNK hNV, rbFoot_eq hG0 hG1 hNK hNV]
    exact pbFoot_disjoint hqv hkv hG2 hqd hK hTq hsd hV hT i j hij a
  refine ⟨gridStructural_of (fun idx t h => rb_frame q k v «do» dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t
      s_vo_d B H T scale BTL BTS BK BV DK DV idx st t h) hdis,
    gridStructural_of (fun idx t h => rb_fused_frame q k v «do» dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t
      s_vo_d B H T scale BTL BTS BK BV DK DV idx st t h) hdis, fun idx a ha => ?_⟩
  have hNV0 : 0 < (DV + BV - 1) / BV := Nat.pos_of_ne_zero (fun e => by
    have := (grid3D_pid_lt idx).1
    rw [e, Nat.mul_zero] at hG0; omega)
  rw [rbFoot_eq hG0 hG1 hNK hNV] at ha
  exact pbFoot_inBounds hNV0 hG0 hG2 hqd hK hTq hsd hV hT idx a ha

theorem rfFoot_lit {o : RegionName} {s_vo_h s_vo_t s_vo_d BH T DV BTL BV k v c b : Nat}
    (h1 : c * BTL < 2 ^ 31) (h3 : v * BV < 2 ^ 31) :
    rfFoot o s_vo_h s_vo_t s_vo_d BH T DV BTL BV k v c b =
      tileFoot o ((b + BH * k) * s_vo_h) T DV BTL BV s_vo_t s_vo_d (c * BTL) (v * BV) := by
  unfold rfFoot; rw [w32_of_lt h1, w32_of_lt h3]

theorem rbFoot_lit {dq dk dv : RegionName}
    {s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T DK DV BTL BK BV k v c b : Nat}
    (h1 : c * BTL < 2 ^ 31) (h2 : k * BK < 2 ^ 31) (h3 : v * BV < 2 ^ 31) :
    rbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T DK DV BTL BK BV k v c b =
      pbFoot dq dk dv s_qk_h s_qk_t s_qk_d s_vo_h s_vo_t s_vo_d BH T DK DV BTL BK BV k v c b := by
  unfold rbFoot pbFoot; rw [w32_of_lt h1, w32_of_lt h2, w32_of_lt h3]

/-- Retention forward with `B * H = 2`, `T = 3`, `DV = 2`, `BTL = 2`, `BV = 1`
(so `NV = 2`), `NK = 1`, grid `(2, 2, 2)`, strides `(6, 2, 1)`: the premises
hold; program `(k, v, c, b) = (0, 1, 0, 1)` owns `o[7]`, program `(0, 0, 0, 1)`
does not; program `(0, 0, 1, 0)` owns `o[4]` (row `2`) but not `o[6]` (row
`3 = T`, cut by the boundary check). -/
theorem witness_retention_fwd :
    (2 ≤ 1 * ((2 + 1 - 1) / 1) ∧ 2 * 2 ≤ 2 ^ 31 ∧ (2 + 1 - 1) / 1 * 1 ≤ 2 ^ 31 ∧ 2 ≤ 2 ∧ 0 < 1 ∧
      2 * 1 ≤ 2 ∧ 3 * 2 ≤ 6) ∧
    rfFoot "o" 6 2 1 2 3 2 2 1 0 1 0 1 ("o", 7) ∧
    ¬ rfFoot "o" 6 2 1 2 3 2 2 1 0 0 0 1 ("o", 7) ∧
    rfFoot "o" 6 2 1 2 3 2 2 1 0 0 1 0 ("o", 4) ∧
    ¬ rfFoot "o" 6 2 1 2 3 2 2 1 0 0 1 0 ("o", 6) := by
  simp (disch := norm_num) only [rfFoot_lit]
  refine ⟨by norm_num, ⟨rfl, 0, 0, by decide, by decide, by decide, by decide, rfl⟩, ?_,
    ⟨rfl, 0, 0, by decide, by decide, by decide, by decide, rfl⟩, ?_⟩
  · rintro ⟨-, r, c, hr, hc, hrow, hcol, he⟩
    change 7 = (1 + 2 * 0) * 6 + (0 * 2 + r) * 2 + (0 * 1 + c) * 1 at he
    change r < 2 at hr
    change c < 1 at hc
    omega
  · rintro ⟨-, r, c, hr, hc, hrow, hcol, he⟩
    change 6 = (0 + 2 * 0) * 6 + (1 * 2 + r) * 2 + (0 * 1 + c) * 1 at he
    change 1 * 2 + r < 3 at hrow
    change c < 1 at hc
    omega

/-- Retention backward with the parameters of `witness_parallel_bwd`
(`B * H = 2`, `T = DK = DV = 2`, `BTL = BK = BV = 1`, `NV = NK = 2`, grid
`(4, 3, 1)`, strides `(4, 2, 1)`): the premises hold (the three stride
conjuncts are stated once for both stride families, as in
`witness_parallel_bwd`), the `tl.int32` offsets
do not wrap, and the owned and excluded cells are those of
`witness_parallel_bwd`. -/
theorem witness_retention_bwd :
    ("dq" ≠ "dv" ∧ "dk" ≠ "dv" ∧ 4 ≤ 2 * ((2 + 1 - 1) / 1) ∧ 3 * 1 ≤ 2 ^ 31 ∧ 2 * 1 ≤ 2 ^ 31 ∧
      (2 + 1 - 1) / 1 * 1 ≤ 2 ^ 31 ∧ 1 ≤ 2 ∧ 0 < 1 ∧ 2 * 1 ≤ 2 ∧ 2 * 2 ≤ 4) ∧
    rbFoot "dq" "dk" "dv" 4 2 1 4 2 1 2 2 2 2 1 1 1 1 0 1 0 ("dq", 3) ∧
    ¬ rbFoot "dq" "dk" "dv" 4 2 1 4 2 1 2 2 2 2 1 1 1 0 0 1 0 ("dq", 3) ∧
    rbFoot "dq" "dk" "dv" 4 2 1 4 2 1 2 2 2 2 1 1 1 1 0 1 0 ("dv", 10) ∧
    ¬ rbFoot "dq" "dk" "dv" 4 2 1 4 2 1 2 2 2 2 1 1 1 0 0 1 0 ("dv", 10) ∧
    ¬ rbFoot "dq" "dk" "dv" 4 2 1 4 2 1 2 2 2 2 1 1 1 1 0 2 0 ("dq", 5) := by
  simp (disch := norm_num) only [rbFoot_lit]
  exact ⟨by decide, witness_parallel_bwd.2⟩

end Retention

/-! ## Audits -/

#axiomsClean pf_frame

#axiomsClean pf_fused_frame

#axiomsClean pb_frame

#axiomsClean pb_fused_frame

#axiomsClean parallel_attention_fwd_structural

#axiomsClean parallel_attention_bwd_structural

#axiomsClean witness_parallel_fwd

#axiomsClean witness_parallel_bwd

#axiomsClean bt_frame

#axiomsClean triton_attention_bwd_structural

#axiomsClean witness_triton_bwd

#axiomsClean rf_frame

#axiomsClean rf_fused_frame

#axiomsClean parallel_retention_fwd_structural

#axiomsClean witness_retention_fwd

#axiomsClean rb_frame

#axiomsClean rb_fused_frame

#axiomsClean parallel_retention_bwd_structural

#axiomsClean witness_retention_bwd

/--
info: Trust assumptions used by pf_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions pf_frame

/--
info: Trust assumptions used by pf_fused_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions pf_fused_frame

/--
info: Trust assumptions used by pb_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions pb_frame

/--
info: Trust assumptions used by pb_fused_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions pb_fused_frame

/--
info: Trust assumptions used by parallel_attention_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions parallel_attention_fwd_structural

/--
info: Trust assumptions used by parallel_attention_bwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions parallel_attention_bwd_structural

/--
info: Trust assumptions used by witness_parallel_fwd:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_parallel_fwd

/--
info: Trust assumptions used by witness_parallel_bwd:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_parallel_bwd

/--
info: Trust assumptions used by bt_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions bt_frame

/--
info: Trust assumptions used by triton_attention_bwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions triton_attention_bwd_structural

/--
info: Trust assumptions used by witness_triton_bwd:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_triton_bwd

/--
info: Trust assumptions used by rf_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions rf_frame

/--
info: Trust assumptions used by rf_fused_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions rf_fused_frame

/--
info: Trust assumptions used by parallel_retention_fwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions parallel_retention_fwd_structural

/--
info: Trust assumptions used by witness_retention_fwd:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_retention_fwd

/--
info: Trust assumptions used by rb_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions rb_frame

/--
info: Trust assumptions used by rb_fused_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions rb_fused_frame

/--
info: Trust assumptions used by parallel_retention_bwd_structural:
  none
-/
#guard_msgs in
#print_trust_assumptions parallel_retention_bwd_structural

/--
info: Trust assumptions used by witness_retention_bwd:
  none
-/
#guard_msgs in
#print_trust_assumptions witness_retention_bwd

end VeriTile.Bench.Equiv.Examples.StructuralAttnCells2
