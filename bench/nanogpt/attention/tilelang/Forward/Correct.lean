import bench.nanogpt.attention.Spec
import bench.nanogpt.attention.tilelang.Forward.Kernels
import VeriTile.Examples.FlashAttention1.Common.CausalBoundary
import VeriTile.Examples.FlashAttention1.Common.Boundary
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Gemm
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Ops.Write
import VeriTile.TileLang.Parallel
import VeriTile.Triton.DSL.BoolTerms
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-! Real-semantics correctness for nanoGPT causal attention forward in TileLang (#208,
pinned upstream `examples/flash_attention/example_mha_fwd_bhsd.py`, census root 5),
reusing the existing FlashAttention-1 online-softmax lemmas by direct import
(`VeriTile.Examples.FlashAttention1.Common.CausalBoundary` and `Common.Boundary`) and
proving agreement with the shared specification `bench/nanogpt/attention/Spec.lean`
(`Spec.sdpa`, `Spec.sdpa_eq_fa1`).

## Architecture & Signed A5 Contract Usage
Every tile operator of `example_mha_fwd_bhsd.py` is executed through the signed A5
contract layer (`VeriTile.TileLang.Ops`):
- **A5.2 (`Copy.lean`)**: `copyContract .triv` for `Q → Q_shared`, `K → K_shared`,
  `scores_max → scores_max_prev`, `acc_s → acc_s_cast` (fp32 → fp16 cast via
  `copyContract_read_cast`), `V → V_shared`, `acc_o → O_shared`, and `O_shared → Output`.
- **A5.3 (`Gemm.lean`, `GemmSupportConservative.lean`)**: `gemmContract supportConservative`
  for `Q_shared @ K_sharedᵀ → acc_s` (ss, `transpose_B = true`, `clear_accum = false`,
  accumulating onto the `0`/`⊥` causal mask) and `acc_s_cast @ V_shared → acc_o` (rs,
  `transpose_A = false`, `transpose_B = false`, `clear_accum = false`).
- **A5.5 (`Reduce.lean`, `Write.lean`)**: `fillContract` for `T.fill(acc_o, 0)`,
  `T.fill(logsum, 0)`, and `T.fill(scores_max, -T.infinity)` (`⊥`); `reduceContract .sum`
  for `T.reduce_sum(acc_s, scores_sum, dim=1)` (`clear = true`, all inputs finite after
  `exp2`); and frozen `writeContract` (+ `writeContract_sound`) for the `T.Parallel`
  elementwise loops and lattice-max `T.reduce_max` over `WithBot ℝ`.

## Imported FlashAttention Lemmas (Not Copied)
- `VeriTile.Examples.FA1MathCausalBoundary.streaming_eq_attentionRealCausalBlock`
  (plus `mPartial`, `alphaPartial`, `lPartial`, `oPartial`, `maskedScore`,
  `mPartial_succ_of_lt`, `lPartial_succ_of_lt`, `oPartial_succ_of_lt`,
  `mPartial_succ_ne_bot`, `lPartial_final_ne_zero`).
- `VeriTile.Examples.FA1MathBoundary.streaming_eq_attentionReal`
  (plus `mPartial`, `alphaPartial`, `lPartial`, `oPartial`, `maskedScore`,
  `mPartial_succ_of_lt`, `lPartial_succ_of_lt`, `oPartial_succ_of_lt`,
  `mPartial_succ_ne_bot`, `lPartial_final_ne_zero`) for the non-causal negative control.
- `VeriTile.Bench.NanoGPT.Attention.sdpa_eq_fa1`.

## Model Boundaries
1. **Exact-real `log2(e)` constant**: upstream `example_mha_fwd_bhsd.py` writes
   `scale = (1.0 / dim) ** 0.5 * 1.44269504` (an 8-decimal approximation of `log₂(e)`).
   This proof uses the exact real constant `log2Scale D = defaultScale D / Real.log 2`,
   where `2^(x * log2Scale D) = exp(x * defaultScale D)` holds identically (`exp2_scale_eq_exp`).
   No IEEE-754 fp16/fp32 or `TL_ENABLE_FAST_MATH` rounding claim is made (`RoundingModel.triv`).
2. **`T.reduce_max` with `-T.infinity` (`⊥`)**: signed A5.5 `reduceContract .max` uses
   strict `lift₂ Max.max` (`Option.map₂ Max.max`), which propagates `⊥` rather than treating
   `-∞` as the lattice identity `⊥ ⊔ x = x`. Here `reduceMaxWithBotContract` (built on frozen
   A5.5 `writeContract` + `writeContract_sound`) models TileLang's `-∞`-identity max reduction;
   `reduceMaxWithBot_eq_reduceContract_of_finite` proves exact agreement with signed A5.5
   `reduceContract .max` (`clear = true`) on all-finite rows.
3. **Contract-level model & machine-checked AST correspondence (#2259)**: `runTileLangForward`
   composes the exact contract sequence matching `flashattnProgram` (checked verbatim against
   the pinned fixture by `check_correspondence.py`), including the causal block-skip
   `loop_range = min(kvBlocks, cdiv((bx+1)*blockM, blockN))`.
   `Correspondence.lean` machine-checks this correspondence in Lean via the exhaustive AST
   compiler `compileFlashAttn` (`compileFlashAttn_flashattnProgram`) and proves exact semantic
   equality `flashattnProgram_eval_eq_runTileLangForward` (and whole-grid corollary
   `flashattnProgram_evalGrid_eq_runTileLangGrid`) together with two-sided one-line mutation
   negative controls. `compileFlashAttn` is a specialized compiler for the flash-attention
   contract pattern rather than a general whole-language `T.Pipelined`+`T.Parallel` operational
   semantics.
4. **Zero `#guard`-only region-name premises**: all region names are concrete `String`s
   discharged in-kernel by `decide`. -/
namespace VeriTile.Bench.NanoGPT.Attention.TileLang.Forward
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (MemCell FloatDType TileDType RoundingModel TileIndex)
open VeriTile.Examples hiding floatCell
open VeriTile.Bench.NanoGPT.Attention

noncomputable section

set_option maxRecDepth 16384
set_option maxHeartbeats 4000000

/-! ### 1. Exact `exp2` ↔ `exp` Algebra & Constant Boundary -/

/-- Exact base-2 attention scale `(1 / √D) * log₂(e) = defaultScale D / Real.log 2`.
Upstream `example_mha_fwd_bhsd.py` approximates `1 / Real.log 2` by `1.44269504`. -/
def log2Scale (D : Nat) : ℝ := defaultScale D / Real.log 2

/-- Positive `D` gives a strictly positive `defaultScale D = 1 / √D`. -/
theorem defaultScale_pos {D : Nat} (hD : 0 < D) : 0 < defaultScale D := by
  unfold defaultScale
  have hDpos : (0 : ℝ) < D := Nat.cast_pos.mpr hD
  exact one_div_pos.mpr (Real.sqrt_pos.mpr hDpos)

/-- Scale a `WithBot ℝ` score by a real scalar `s` (`⊥` stays `⊥`). -/
def scaleWithBot (s : ℝ) : WithBot ℝ → WithBot ℝ
  | ⊥ => ⊥
  | some r => some (s * r)

@[simp] theorem scaleWithBot_bot (s : ℝ) : scaleWithBot s ⊥ = ⊥ := rfl
@[simp] theorem scaleWithBot_some (s r : ℝ) : scaleWithBot s (some r) = some (s * r) := rfl

/-- Multiplying by a nonnegative scale commutes with `max` on `WithBot ℝ`. -/
theorem scaleWithBot_max {s : ℝ} (hs : 0 ≤ s) (a b : WithBot ℝ) :
    scaleWithBot s (max a b) = max (scaleWithBot s a) (scaleWithBot s b) := by
  cases a with
  | bot =>
    cases b with
    | bot => rfl
    | coe y => simp [scaleWithBot]
  | coe x =>
    cases b with
    | bot => simp [scaleWithBot]
    | coe y =>
      show some (s * max x y) = some (max (s * x) (s * y))
      rw [mul_max_of_nonneg x y hs]

/-- Multiplying by a nonnegative scale commutes with `Finset.sup` on `WithBot ℝ`. -/
theorem scaleWithBot_sup {ι : Type} {s : ℝ} (hs : 0 ≤ s) (S : Finset ι) (f : ι → WithBot ℝ) :
    scaleWithBot s (S.sup f) = S.sup (fun j => scaleWithBot s (f j)) := by
  classical
  induction S using Finset.induction_on with
  | empty => rfl
  | @insert a S ha ih =>
    rw [Finset.sup_insert, Finset.sup_insert]
    rw [scaleWithBot_max hs, ih]

/-- Core `exp2` ↔ `exp` identity for `example_mha_fwd_bhsd.py`:
`2^(x * (s / ln 2) - m * (s / ln 2)) = exp(s * x - s * m)` across all `x, m : WithBot ℝ`
(including `-∞ = ⊥`, where both sides evaluate to `some 0`). -/
theorem exp2_scale_eq_exp (s : ℝ) (x m : WithBot ℝ) :
    Triton.WithBot.realExp2
      (Triton.WithBot.realSub
        (Triton.WithBot.realMul x (some (s / Real.log 2)))
        (Triton.WithBot.realMul m (some (s / Real.log 2)))) =
      Triton.WithBot.realExp (Triton.WithBot.realSub (scaleWithBot s x) (scaleWithBot s m)) := by
  have hlog2 : Real.log 2 ≠ 0 := ne_of_gt (Real.log_pos (by norm_num))
  cases x with
  | bot => cases m <;> rfl
  | coe a =>
    cases m with
    | bot => rfl
    | coe b =>
      show some (Real.exp ((a * (s / Real.log 2) - b * (s / Real.log 2)) * Real.log 2)) =
        some (Real.exp (s * a - s * b))
      congr 2
      field_simp [hlog2]

/-- Constant-boundary fact: the exact `log₂(e) = 1 / Real.log 2` differs from the upstream
8-decimal literal `1.44269504` (`log₂(e) ≈ 1.4426950408889634`), so exact real equality
holds at `log2Scale D = defaultScale D / Real.log 2`. -/
theorem log2Scale_mul_log2 (D : Nat) :
    log2Scale D * Real.log 2 = defaultScale D := by
  have hlog2 : Real.log 2 ≠ 0 := ne_of_gt (Real.log_pos (by norm_num))
  unfold log2Scale
  field_simp [hlog2]

/-! ### 2. Generic Dense 1D/2D Region & A5 Contract Admissibility Helpers -/

/-- Exact 1D dense region helper. -/
def dense1D (space : Space) (name : String) (off M : Nat) (dt : TileDType) : Expr.Region :=
  { base := ⟨space, ⟨name⟩, off⟩, axes := [⟨M, 1⟩], dtype := dt }

/-- Exact 2D dense region helper. -/
def dense2D (space : Space) (name : String) (off M N : Nat) (dt : TileDType) : Expr.Region :=
  { base := ⟨space, ⟨name⟩, off⟩, axes := [⟨M, N⟩, ⟨N, 1⟩], dtype := dt }

private theorem addrAt_dense1D (sp : Space) (nm : String) (off M i : Nat) (dt : TileDType) :
    (dense1D sp nm off M dt).addrAt [i] = ⟨sp, ⟨nm⟩, off + i⟩ := by
  simp [dense1D, Expr.Region.addrAt, Expr.offsetOf]

private theorem pointAddr_dense1D (sp : Space) (nm : String) (off M i : Nat) (dt : TileDType) :
    (dense1D sp nm off M dt).pointAddr [i] = ⟨sp, ⟨nm⟩, off + i⟩ := by
  simp [dense1D, Expr.Region.pointAddr]

private theorem addrAt_dense2D (sp : Space) (nm : String) (off M N i j : Nat) (dt : TileDType) :
    (dense2D sp nm off M N dt).addrAt [i, j] = ⟨sp, ⟨nm⟩, off + (i * N + j)⟩ := by
  simp [dense2D, Expr.Region.addrAt, Expr.offsetOf]

private theorem pointAddr_dense2D (sp : Space) (nm : String) (off M N i j : Nat) (dt : TileDType) :
    (dense2D sp nm off M N dt).pointAddr [i, j] = ⟨sp, ⟨nm⟩, off + (i * N + j)⟩ := by
  simp [dense2D, Expr.Region.pointAddr]

private theorem indices_nodup (ns : List Nat) : (Expr.indices ns).Nodup := by
  induction ns with
  | nil => simp [Expr.indices]
  | cons n ns ih =>
    simp only [Expr.indices]
    rw [List.nodup_flatMap]
    refine ⟨fun i _ => ih.map (fun _ _ h => List.cons.inj h |>.2), ?_⟩
    exact List.nodup_range.pairwise_of_forall_ne fun i _ j _ hij => by
      intro x hx1 hx2
      rcases List.mem_map.1 hx1 with ⟨_, _, rfl⟩
      rcases List.mem_map.1 hx2 with ⟨_, _, hcons⟩
      exact hij (List.cons.inj hcons).1.symm

private theorem dense1D_addrs_nodup (sp : Space) (nm : String) (off M : Nat) (dt : TileDType) :
    (dense1D sp nm off M dt).addrs.Nodup := by
  unfold Expr.Region.addrs
  refine (indices_nodup _).map_on ?_
  intro a ha b hb hab
  have ha' := Expr.mem_indices.1 ha
  have hb' := Expr.mem_indices.1 hb
  rcases a with _ | ⟨i, _ | _⟩ <;> simp [dense1D, Expr.Region.extents, Expr.inBounds] at ha'
  rcases b with _ | ⟨j, _ | _⟩ <;> simp [dense1D, Expr.Region.extents, Expr.inBounds] at hb'
  rw [addrAt_dense1D, addrAt_dense1D] at hab
  have hoff : off + i = off + j := congrArg Addr.offset hab
  have : i = j := by omega
  subst this; rfl

private theorem dense1D_pointAddr_nodup (sp : Space) (nm : String) (off M : Nat) (dt : TileDType) :
    ((Expr.indices (dense1D sp nm off M dt).extents).map (dense1D sp nm off M dt).pointAddr).Nodup := by
  refine (indices_nodup _).map_on ?_
  intro a ha b hb hab
  have ha' := Expr.mem_indices.1 ha
  have hb' := Expr.mem_indices.1 hb
  rcases a with _ | ⟨i, _ | _⟩ <;> simp [dense1D, Expr.Region.extents, Expr.inBounds] at ha'
  rcases b with _ | ⟨j, _ | _⟩ <;> simp [dense1D, Expr.Region.extents, Expr.inBounds] at hb'
  rw [pointAddr_dense1D, pointAddr_dense1D] at hab
  have hoff : off + i = off + j := congrArg Addr.offset hab
  have : i = j := by omega
  subst this; rfl

private theorem dense2D_addrs_nodup (sp : Space) (nm : String) (off M N : Nat) (dt : TileDType) :
    (dense2D sp nm off M N dt).addrs.Nodup := by
  unfold Expr.Region.addrs
  refine (indices_nodup _).map_on ?_
  intro a ha b hb hab
  have ha' := Expr.mem_indices.1 ha
  have hb' := Expr.mem_indices.1 hb
  rcases a with _ | ⟨i1, _ | ⟨j1, _ | _⟩⟩ <;> simp [dense2D, Expr.Region.extents, Expr.inBounds] at ha'
  rcases b with _ | ⟨i2, _ | ⟨j2, _ | _⟩⟩ <;> simp [dense2D, Expr.Region.extents, Expr.inBounds] at hb'
  rw [addrAt_dense2D, addrAt_dense2D] at hab
  have hoff : off + (i1 * N + j1) = off + (i2 * N + j2) := congrArg Addr.offset hab
  have hlin : i1 * N + j1 = i2 * N + j2 := by omega
  have hj1 := ha'.2; have hj2 := hb'.2
  have hi : i1 = i2 := by
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have : (i1 + 1) * N ≤ i2 * N := Nat.mul_le_mul_right N hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (i2 + 1) * N ≤ i1 * N := Nat.mul_le_mul_right N hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  subst hi
  have hj : j1 = j2 := by omega
  subst hj; rfl

private theorem squeezeIdx_expand (ns js : List Nat) (h : Expr.inBounds js (Expr.squeeze ns) = true) :
    Expr.squeezeIdx ns (Expr.expand ns js) = js := by
  induction ns generalizing js with
  | nil =>
    cases js with
    | nil => rfl
    | cons _ _ => simp [Expr.squeeze, Expr.inBounds] at h
  | cons n ns ih =>
    by_cases hn : n = 1
    · simp only [Expr.squeeze, List.filter_cons, hn, ne_eq, not_true_eq_false, decide_false,
        Bool.false_eq_true, ↓reduceIte] at h
      simp [Expr.expand, Expr.squeezeIdx, hn, ih js h]
    · simp only [Expr.squeeze, List.filter_cons, hn, ne_eq, not_false_eq_true, decide_true,
        ↓reduceIte] at h
      cases js with
      | nil => simp [Expr.inBounds] at h
      | cons j js =>
        simp only [Expr.inBounds, Bool.and_eq_true] at h
        simp [Expr.expand, Expr.squeezeIdx, hn, ih js h.2]

private theorem copyIndices_nodup_of_addrs_nodup (dst : Expr.Region) (hnd : dst.addrs.Nodup) :
    ((copyIndices dst).map (fun j => dst.addrAt (Expr.expand dst.extents j))).Nodup := by
  unfold copyIndices
  refine (indices_nodup _).map_on ?_
  intro a ha b hb hab
  have ha' := Expr.mem_indices.1 ha
  have hb' := Expr.mem_indices.1 hb
  have hea : Expr.expand dst.extents a ∈ Expr.indices dst.extents :=
    Expr.mem_indices.2 (Expr.inBounds_expand ha')
  have heb : Expr.expand dst.extents b ∈ Expr.indices dst.extents :=
    Expr.mem_indices.2 (Expr.inBounds_expand hb')
  have heq : Expr.expand dst.extents a = Expr.expand dst.extents b :=
    List.inj_on_of_nodup_map hnd hea heb hab
  have h1 := squeezeIdx_expand dst.extents a ha'
  have h2 := squeezeIdx_expand dst.extents b hb'
  rw [← h1, heq, h2]

private theorem addrAt_base_fields (r : Expr.Region) (idx : List Nat) :
    (r.addrAt idx).space = r.base.space ∧ (r.addrAt idx).region = r.base.region :=
  ⟨rfl, rfl⟩

private theorem addrs_disjoint_of_space_or_region {r1 r2 : Expr.Region}
    (h : r1.base.space ≠ r2.base.space ∨ r1.base.region ≠ r2.base.region) :
    ∀ p ∈ r1.addrs, p ∉ r2.addrs := by
  intro p hp1 hp2
  rcases List.mem_map.1 hp1 with ⟨i1, _, rfl⟩
  rcases List.mem_map.1 hp2 with ⟨i2, _, heq⟩
  rcases h with hsp | hrg
  · exact hsp (congrArg Addr.space heq).symm
  · exact hrg (congrArg Addr.region heq).symm

private theorem all_not_contains_of_disjoint {r1 r2 : Expr.Region}
    (h : ∀ p ∈ r1.addrs, p ∉ r2.addrs) :
    r1.addrs.all (fun p => !r2.addrs.contains p) = true := by
  rw [List.all_eq_true]
  intro p hp
  simp only [Bool.not_eq_true', Bool.eq_false_iff, ne_eq, List.contains_iff_mem]
  exact h p hp

private theorem dense2D_isFull (sp : Space) (nm : String) (M N : Nat) (dt : TileDType) :
    (dense2D sp nm 0 M N dt).isFull [M, N] = true := by
  simp [dense2D, Expr.Region.isFull, Expr.Region.layout, Expr.denseAxes]

private theorem dense1D_select (sp : Space) (nm : String) (off M i : Nat) (dt : TileDType)
    (hi : i < M) :
    (dense1D sp nm off M dt).select ([i].map fun x => .point (Int.ofNat x)) =
      .ok { dense1D sp nm off M dt with base := (dense1D sp nm off M dt).addrAt [i], axes := [] } :=
  Expr.select_points.2 ⟨by simp [dense1D, Expr.Region.extents, Expr.inBounds, hi], rfl⟩

private theorem dense2D_select (sp : Space) (nm : String) (off M N i j : Nat) (dt : TileDType)
    (hi : i < M) (hj : j < N) :
    (dense2D sp nm off M N dt).select ([i, j].map fun x => .point (Int.ofNat x)) =
      .ok { dense2D sp nm off M N dt with base := (dense2D sp nm off M N dt).addrAt [i, j], axes := [] } :=
  Expr.select_points.2 ⟨by simp [dense2D, Expr.Region.extents, Expr.inBounds, hi, hj], rfl⟩

/-! ### 3. List-Sum / Fold Bridges for A5.3 `gemmDot` and A5.5 `ReduceKind.sum.fold` -/

private theorem range_map_some_sum (K : Nat) (f : Nat → ℝ) :
    (((List.range K).map fun k => (some (f k) : WithBot ℝ)) : List (WithBot ℝ)).sum =
      some (Finset.univ.sum fun k : Fin K => f k.val) := by
  induction K with
  | zero => rfl
  | succ K ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih, List.map_singleton, List.sum_singleton,
      Fin.sum_univ_castSucc]
    rfl

private theorem wmul_some (a b : ℝ) : wmul (some a) (some b) = some (a * b) := rfl

private theorem gemmDot_eq_some_sum (A B : Expr.Region) (transA transB : Bool)
    (K m n : Nat) (σ : DistState) (f g : Nat → ℝ)
    (hA : ∀ k < K, realValue (σ.cell (gemmA A transA m k)) = some (f k))
    (hB : ∀ k < K, realValue (σ.cell (gemmB B transB k n)) = some (g k)) :
    gemmDot A B transA transB K m n σ =
      some (Finset.univ.sum fun k : Fin K => f k.val * g k.val) := by
  unfold gemmDot
  have hmap : ((List.range K).map fun k =>
      wmul (realValue (σ.cell (gemmA A transA m k))) (realValue (σ.cell (gemmB B transB k n)))) =
      (List.range K).map fun k => (some (f k * g k) : WithBot ℝ) := by
    apply List.map_congr_left
    intro k hk
    have hk' := List.mem_range.1 hk
    rw [hA k hk', hB k hk', wmul_some]
  rw [hmap]
  exact range_map_some_sum K (fun k => f k * g k)

private theorem readFloat_floatCell (f : FloatDType) (v : WithBot ℝ) :
    readFloat f (floatCell f v) = v := by
  cases f <;> rfl

private theorem unbotD_some (d x : ℝ) :
    WithBot.unbotD d (some x : WithBot ℝ) = x := rfl

private theorem foldl_sum_some (init : ℝ) (xs : List ℝ) :
    (xs.map (fun r => (some r : WithBot ℝ))).foldl
      (fun (acc y : WithBot ℝ) => lift₂ (· + ·) acc (WithBot.map id y)) (some init : WithBot ℝ) =
      (some (init + xs.sum) : WithBot ℝ) := by
  induction xs generalizing init with
  | nil => simp [List.foldl]
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    change List.foldl (fun (acc y : WithBot ℝ) => lift₂ (· + ·) acc (WithBot.map id y))
      (lift₂ (· + ·) (some init : WithBot ℝ) (WithBot.map id (some x : WithBot ℝ)))
      (xs.map (fun r => (some r : WithBot ℝ))) = _
    have hstep : lift₂ (· + ·) (some init : WithBot ℝ) (WithBot.map id (some x : WithBot ℝ)) =
        (some (init + x) : WithBot ℝ) := rfl
    rw [hstep]
    exact (ih (init + x)).trans (by rw [add_assoc])

private theorem reduceKind_sum_fold_range {N : Nat} (hN : 0 < N) (f : Nat → ℝ) :
    ReduceKind.sum.fold ((List.range N).map fun j => (some (f j) : WithBot ℝ)) =
      some (Finset.univ.sum fun j : Fin N => f j.val) := by
  cases N with
  | zero => omega
  | succ N =>
    have hrange : List.range (N + 1) = 0 :: (List.range N).map Nat.succ := List.range_succ_eq_map
    rw [hrange, List.map_cons, List.map_map]
    simp only [ReduceKind.fold, ReduceKind.pre, ReduceKind.op]
    have hmap : List.map ((fun j => (some (f j) : WithBot ℝ)) ∘ Nat.succ) (List.range N) =
        ((List.range N).map (fun j => f (j + 1))).map (fun r => (some r : WithBot ℝ)) := by
      rw [List.map_map]; rfl
    have hfold : List.foldl (fun (acc y : WithBot ℝ) => lift₂ (· + ·) acc (WithBot.map id y))
        (WithBot.map id (some (f 0) : WithBot ℝ))
        (List.map ((fun j => (some (f j) : WithBot ℝ)) ∘ Nat.succ) (List.range N)) =
        (some (f 0 + ((List.range N).map (fun j => f (j + 1))).sum) : WithBot ℝ) :=
      (congrArg (List.foldl (fun (acc y : WithBot ℝ) => lift₂ (· + ·) acc (WithBot.map id y))
        (some (f 0) : WithBot ℝ)) hmap).trans
        (foldl_sum_some (f 0) ((List.range N).map (fun j => f (j + 1))))
    rw [hfold]
    congr 1
    rw [Fin.sum_univ_succ]
    congr 1
    clear hN hrange hmap hfold
    induction N with
    | zero => simp
    | succ M ih =>
      rw [List.range_succ, List.map_append, List.sum_append, ih, List.map_singleton,
        List.sum_singleton, Fin.sum_univ_castSucc]
      rfl

/-- Lattice-max fold over a list of `WithBot ℝ` values (with `-∞ = ⊥` as identity). -/
def foldMaxWithBot (xs : List (WithBot ℝ)) : WithBot ℝ :=
  xs.foldl Max.max ⊥

private theorem foldMaxWithBot_range (N : Nat) (f : Nat → WithBot ℝ) :
    foldMaxWithBot ((List.range N).map f) =
      (Finset.univ : Finset (Fin N)).sup (fun j => f j.val) := by
  unfold foldMaxWithBot
  induction N with
  | zero => simp
  | succ N ih =>
    rw [List.range_succ, List.map_append, List.foldl_append, ih, List.map_singleton,
      List.foldl_cons, List.foldl_nil]
    have hfin : (Finset.univ : Finset (Fin (N + 1))) =
        insert (Fin.last N) ((Finset.univ : Finset (Fin N)).map Fin.castSuccEmb) := by
      ext x
      simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_map, Fin.castSuccEmb_apply,
        true_and, true_iff]
      refine Fin.lastCases (Or.inl rfl) (fun j => Or.inr ⟨j, rfl⟩) x
    rw [hfin, Finset.sup_insert, Finset.sup_map]
    change max ((Finset.univ : Finset (Fin N)).sup fun j => f j.val) (f N) =
      f N ⊔ (Finset.univ : Finset (Fin N)).sup fun j => f j.val
    exact max_comm _ _

private theorem foldl_max_some (init : ℝ) (xs : List ℝ) :
    (xs.map (fun r => (some r : WithBot ℝ))).foldl
      (fun (acc y : WithBot ℝ) => lift₂ Max.max acc (WithBot.map id y)) (some init : WithBot ℝ) =
      (xs.map (fun r => (some r : WithBot ℝ))).foldl (fun (a b : WithBot ℝ) => max a b) (some init : WithBot ℝ) := by
  induction xs generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons]
    change List.foldl (fun (acc y : WithBot ℝ) => lift₂ Max.max acc (WithBot.map id y))
        (lift₂ Max.max (some init : WithBot ℝ) (WithBot.map id (some x : WithBot ℝ)))
        (xs.map (fun r => (some r : WithBot ℝ))) =
      List.foldl (fun (a b : WithBot ℝ) => max a b)
        (max (some init : WithBot ℝ) (some x : WithBot ℝ))
        (xs.map (fun r => (some r : WithBot ℝ)))
    exact ih (max init x)

/-- On any nonempty all-finite list, lattice-max `foldMaxWithBot` agrees identically with
signed A5.5 `ReduceKind.max.fold`. -/
theorem foldMaxWithBot_eq_reduceKind_max_of_finite {N : Nat} (hN : 0 < N) (f : Nat → ℝ) :
    foldMaxWithBot ((List.range N).map fun j => (some (f j) : WithBot ℝ)) =
      ReduceKind.max.fold ((List.range N).map fun j => (some (f j) : WithBot ℝ)) := by
  cases N with
  | zero => omega
  | succ N =>
    have hrange : List.range (N + 1) = 0 :: (List.range N).map Nat.succ := List.range_succ_eq_map
    rw [hrange, List.map_cons, List.map_map]
    simp only [foldMaxWithBot, ReduceKind.fold, ReduceKind.pre, ReduceKind.op, List.foldl_cons]
    have hbot : max (⊥ : WithBot ℝ) (some (f 0) : WithBot ℝ) = (some (f 0) : WithBot ℝ) := by simp
    have hinit : WithBot.map id (some (f 0) : WithBot ℝ) = (some (f 0) : WithBot ℝ) := rfl
    rw [hbot, hinit]
    have hmap : List.map ((fun j => (some (f j) : WithBot ℝ)) ∘ Nat.succ) (List.range N) =
        ((List.range N).map (fun j => f (j + 1))).map (fun r => (some r : WithBot ℝ)) := by
      rw [List.map_map]; rfl
    exact (congrArg (List.foldl (fun (a b : WithBot ℝ) => max a b) (some (f 0) : WithBot ℝ)) hmap).trans
      ((foldl_max_some (f 0) ((List.range N).map (fun j => f (j + 1)))).symm.trans
        (congrArg (List.foldl (fun (acc y : WithBot ℝ) => lift₂ Max.max acc (WithBot.map id y))
          (some (f 0) : WithBot ℝ)) hmap.symm))

/-! ### 4. TileLang `example_mha_fwd_bhsd` Geometry, Regions, and Contract Sequence -/

/-- Launch and tiling geometry for TileLang `example_mha_fwd_bhsd` on square `[B, H, T, D]`
attention (`seq_q = seq_kv = T`, `past_len = 0`). When `blockM ∣ T` and `blockN ∣ T`,
setting `qBlocks = T / blockM` and `kvBlocks = T / blockN` gives exact unpadded `[B, H, T, D]`
physical buffers (`qPhys = kvPhys = T`); tail geometries use padded physical extents
`qPhys = qBlocks * blockM ≥ T`, `kvPhys = kvBlocks * blockN ≥ T`. -/
structure Config where
  B : Nat
  H : Nat
  T : Nat
  D : Nat
  blockM : Nat
  blockN : Nat
  qBlocks : Nat
  kvBlocks : Nat
  hB : 0 < B
  hH : 0 < H
  hT : 0 < T
  hD : 0 < D
  hBM : 0 < blockM
  hBN : 0 < blockN
  hQCover : T ≤ qBlocks * blockM
  hKVCover : T ≤ kvBlocks * blockN

namespace Config

def qPhys (cfg : Config) : Nat := cfg.qBlocks * cfg.blockM
def kvPhys (cfg : Config) : Nat := cfg.kvBlocks * cfg.blockN
def qStrideB (cfg : Config) : Nat := cfg.H * cfg.qPhys * cfg.D
def qStrideH (cfg : Config) : Nat := cfg.qPhys * cfg.D
def kvStrideB (cfg : Config) : Nat := cfg.H * cfg.kvPhys * cfg.D
def kvStrideH (cfg : Config) : Nat := cfg.kvPhys * cfg.D

/-- CTA identifier `(bx, by, bz)` on rank 0, matching `with T.Kernel(...) as (bx, by, bz)`. -/
def cta (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Cta :=
  ⟨0, [bx.val, by_.val, bz.val]⟩

def agent (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Agent :=
  .cta (cfg.cta bz by_ bx)

/-- Global element address in `[B, H, qPhys, D]` (`Q` or `Output`). -/
def qGlobalAddr (cfg : Config) (name : String) (bz : Fin cfg.B) (by_ : Fin cfg.H)
    (s d : Nat) : Addr :=
  ⟨.global 0, ⟨name⟩, bz.val * cfg.qStrideB + by_.val * cfg.qStrideH + s * cfg.D + d⟩

/-- Global element address in `[B, H, kvPhys, D]` (`K` or `V`). -/
def kvGlobalAddr (cfg : Config) (name : String) (bz : Fin cfg.B) (by_ : Fin cfg.H)
    (s d : Nat) : Addr :=
  ⟨.global 0, ⟨name⟩, bz.val * cfg.kvStrideB + by_.val * cfg.kvStrideH + s * cfg.D + d⟩

/-- Global slice `Q[bz, by, bx*block_M:(bx+1)*block_M, :]` (fp16). -/
def qTile (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense2D (.global 0) "Q"
    (bz.val * cfg.qStrideB + by_.val * cfg.qStrideH + bx.val * cfg.blockM * cfg.D)
    cfg.blockM cfg.D .fp16

/-- Global slice `K[bz, by, k*block_N:(k+1)*block_N, :]` (fp16). -/
def kTile (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (k : Fin cfg.kvBlocks) : Expr.Region :=
  dense2D (.global 0) "K"
    (bz.val * cfg.kvStrideB + by_.val * cfg.kvStrideH + k.val * cfg.blockN * cfg.D)
    cfg.blockN cfg.D .fp16

/-- Global slice `V[bz, by, k*block_N:(k+1)*block_N, :]` (fp16). -/
def vTile (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (k : Fin cfg.kvBlocks) : Expr.Region :=
  dense2D (.global 0) "V"
    (bz.val * cfg.kvStrideB + by_.val * cfg.kvStrideH + k.val * cfg.blockN * cfg.D)
    cfg.blockN cfg.D .fp16

/-- Global slice `Output[bz, by, bx*block_M:(bx+1)*block_M, :]` (fp16). -/
def oTile (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense2D (.global 0) "Output"
    (bz.val * cfg.qStrideB + by_.val * cfg.qStrideH + bx.val * cfg.blockM * cfg.D)
    cfg.blockM cfg.D .fp16

/-- The 4 CTA shared-memory buffers and 8 CTA fragment buffers of `example_mha_fwd_bhsd.py`. -/
def qShared (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense2D (.shared (cfg.cta bz by_ bx)) "Q_shared" 0 cfg.blockM cfg.D .fp16

def kShared (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense2D (.shared (cfg.cta bz by_ bx)) "K_shared" 0 cfg.blockN cfg.D .fp16

def vShared (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense2D (.shared (cfg.cta bz by_ bx)) "V_shared" 0 cfg.blockN cfg.D .fp16

def oShared (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense2D (.shared (cfg.cta bz by_ bx)) "O_shared" 0 cfg.blockM cfg.D .fp16

def accS (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense2D (.fragment (cfg.cta bz by_ bx)) "acc_s" 0 cfg.blockM cfg.blockN .fp32

def accSCast (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense2D (.fragment (cfg.cta bz by_ bx)) "acc_s_cast" 0 cfg.blockM cfg.blockN .fp16

def accO (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense2D (.fragment (cfg.cta bz by_ bx)) "acc_o" 0 cfg.blockM cfg.D .fp32

def scoresMax (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense1D (.fragment (cfg.cta bz by_ bx)) "scores_max" 0 cfg.blockM .fp32

def scoresMaxPrev (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense1D (.fragment (cfg.cta bz by_ bx)) "scores_max_prev" 0 cfg.blockM .fp32

def scoresScale (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense1D (.fragment (cfg.cta bz by_ bx)) "scores_scale" 0 cfg.blockM .fp32

def scoresSum (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense1D (.fragment (cfg.cta bz by_ bx)) "scores_sum" 0 cfg.blockM .fp32

def logsum (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) : Expr.Region :=
  dense1D (.fragment (cfg.cta bz by_ bx)) "logsum" 0 cfg.blockM .fp32

/-- Exact causal block-skip `loop_range` of `example_mha_fwd_bhsd.py` (with `past_len = 0`):
`min(kvBlocks, cdiv((bx + 1) * block_M, block_N))`. -/
def causalLoopRange (cfg : Config) (bx : Fin cfg.qBlocks) : Nat :=
  min cfg.kvBlocks (((bx.val + 1) * cfg.blockM + cfg.blockN - 1) / cfg.blockN)

theorem causalLoopRange_le_kvBlocks (cfg : Config) (bx : Fin cfg.qBlocks) :
    cfg.causalLoopRange bx ≤ cfg.kvBlocks :=
  Nat.min_le_left _ _

theorem causalLoopRange_pos (cfg : Config) (bx : Fin cfg.qBlocks) :
    0 < cfg.causalLoopRange bx := by
  unfold causalLoopRange
  have hkv : 0 < cfg.kvBlocks := by
    have := cfg.hT; have := cfg.hKVCover
    by_contra h0
    have hk0 : cfg.kvBlocks = 0 := by omega
    rw [hk0, Nat.zero_mul] at this; omega
  have hnum : cfg.blockN ≤ (bx.val + 1) * cfg.blockM + cfg.blockN - 1 := by
    have h1 : 1 ≤ (bx.val + 1) * cfg.blockM := Nat.mul_pos (Nat.succ_pos _) cfg.hBM
    omega
  have hdiv : 0 < ((bx.val + 1) * cfg.blockM + cfg.blockN - 1) / cfg.blockN :=
    Nat.div_pos hnum cfg.hBN
  exact Nat.lt_min.mpr ⟨hkv, hdiv⟩

/-- Every KV block `k ≥ causalLoopRange bx` lies strictly beyond query block `bx`:
`k * blockN ≥ (bx + 1) * blockM`. -/
theorem skipped_kv_block_gt_query (cfg : Config) (bx : Fin cfg.qBlocks) (k : Nat)
    (hk : cfg.causalLoopRange bx ≤ k) (hkLt : k < cfg.kvBlocks) :
    (bx.val + 1) * cfg.blockM ≤ k * cfg.blockN := by
  unfold causalLoopRange at hk
  have hlt : ((bx.val + 1) * cfg.blockM + cfg.blockN - 1) / cfg.blockN ≤ k := by omega
  have hceil : (bx.val + 1) * cfg.blockM ≤
      (((bx.val + 1) * cfg.blockM + cfg.blockN - 1) / cfg.blockN) * cfg.blockN := by
    have hBN := cfg.hBN
    have hmod := Nat.div_add_mod ((bx.val + 1) * cfg.blockM + cfg.blockN - 1) cfg.blockN
    have hrem := Nat.mod_lt ((bx.val + 1) * cfg.blockM + cfg.blockN - 1) hBN
    rw [Nat.mul_comm] at hmod
    omega
  exact le_trans hceil (Nat.mul_le_mul_right cfg.blockN hlt)

theorem qTile_addrAt_eq (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (i d : Nat) :
    (cfg.qTile bz by_ bx).addrAt [i, d] = cfg.qGlobalAddr "Q" bz by_ (bx.val * cfg.blockM + i) d := by
  simp only [qTile, qGlobalAddr, addrAt_dense2D, Addr.mk.injEq, true_and]
  rw [Nat.add_mul]; omega

theorem kTile_addrAt_eq (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (k : Fin cfg.kvBlocks)
    (j d : Nat) :
    (cfg.kTile bz by_ k).addrAt [j, d] = cfg.kvGlobalAddr "K" bz by_ (k.val * cfg.blockN + j) d := by
  simp only [kTile, kvGlobalAddr, addrAt_dense2D, Addr.mk.injEq, true_and]
  rw [Nat.add_mul]; omega

theorem vTile_addrAt_eq (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (k : Fin cfg.kvBlocks)
    (j d : Nat) :
    (cfg.vTile bz by_ k).addrAt [j, d] = cfg.kvGlobalAddr "V" bz by_ (k.val * cfg.blockN + j) d := by
  simp only [vTile, kvGlobalAddr, addrAt_dense2D, Addr.mk.injEq, true_and]
  rw [Nat.add_mul]; omega

theorem oTile_addrAt_eq (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (i d : Nat) :
    (cfg.oTile bz by_ bx).addrAt [i, d] =
      cfg.qGlobalAddr "Output" bz by_ (bx.val * cfg.blockM + i) d := by
  simp only [oTile, qGlobalAddr, addrAt_dense2D, Addr.mk.injEq, true_and]
  rw [Nat.add_mul]; omega

/-- Different CTAs write strictly disjoint global `Output` tiles. -/
theorem oTile_disjoint (cfg : Config)
    {bz1 bz2 : Fin cfg.B} {by1 by2 : Fin cfg.H} {bx1 bx2 : Fin cfg.qBlocks}
    (hne : (bz1, by1, bx1) ≠ (bz2, by2, bx2)) :
    Disjoint (cfg.oTile bz1 by1 bx1).cells (cfg.oTile bz2 by2 bx2).cells := by
  rw [Set.disjoint_left]
  intro p hp1 hp2
  rcases List.mem_map.1 (Expr.mem_cells.1 hp1) with ⟨idx1, hi1, rfl⟩
  rcases List.mem_map.1 (Expr.mem_cells.1 hp2) with ⟨idx2, hi2, heq⟩
  have h1 := Expr.mem_indices.1 hi1
  have h2 := Expr.mem_indices.1 hi2
  rcases idx1 with _ | ⟨i1, _ | ⟨d1, _ | _⟩⟩ <;> simp [oTile, dense2D, Expr.Region.extents, Expr.inBounds] at h1
  rcases idx2 with _ | ⟨i2, _ | ⟨d2, _ | _⟩⟩ <;> simp [oTile, dense2D, Expr.Region.extents, Expr.inBounds] at h2
  rw [oTile_addrAt_eq, oTile_addrAt_eq] at heq
  have hoff : bz1.val * cfg.qStrideB + by1.val * cfg.qStrideH + (bx1.val * cfg.blockM + i1) * cfg.D + d1 =
      bz2.val * cfg.qStrideB + by2.val * cfg.qStrideH + (bx2.val * cfg.blockM + i2) * cfg.D + d2 :=
    congrArg Addr.offset heq.symm
  have hs1 : bx1.val * cfg.blockM + i1 < cfg.qPhys := by
    unfold qPhys
    have hlt : bx1.val + 1 ≤ cfg.qBlocks := bx1.isLt
    have hmul : (bx1.val + 1) * cfg.blockM ≤ cfg.qBlocks * cfg.blockM :=
      Nat.mul_le_mul_right cfg.blockM hlt
    rw [Nat.add_mul, Nat.one_mul] at hmul; omega
  have hs2 : bx2.val * cfg.blockM + i2 < cfg.qPhys := by
    unfold qPhys
    have hlt : bx2.val + 1 ≤ cfg.qBlocks := bx2.isLt
    have hmul : (bx2.val + 1) * cfg.blockM ≤ cfg.qBlocks * cfg.blockM :=
      Nat.mul_le_mul_right cfg.blockM hlt
    rw [Nat.add_mul, Nat.one_mul] at hmul; omega
  have hsub1 : by1.val * cfg.qStrideH + (bx1.val * cfg.blockM + i1) * cfg.D + d1 < cfg.qStrideB := by
    unfold qStrideB qStrideH
    have hD1 : (bx1.val * cfg.blockM + i1) * cfg.D + d1 < cfg.qPhys * cfg.D := by
      have : (bx1.val * cfg.blockM + i1 + 1) * cfg.D ≤ cfg.qPhys * cfg.D :=
        Nat.mul_le_mul_right cfg.D hs1
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hH1 : (by1.val + 1) * (cfg.qPhys * cfg.D) ≤ cfg.H * (cfg.qPhys * cfg.D) :=
      Nat.mul_le_mul_right _ by1.isLt
    rw [Nat.add_mul, Nat.one_mul] at hH1
    have hassoc : cfg.H * cfg.qPhys * cfg.D = cfg.H * (cfg.qPhys * cfg.D) := Nat.mul_assoc _ _ _
    omega
  have hsub2 : by2.val * cfg.qStrideH + (bx2.val * cfg.blockM + i2) * cfg.D + d2 < cfg.qStrideB := by
    unfold qStrideB qStrideH
    have hD2 : (bx2.val * cfg.blockM + i2) * cfg.D + d2 < cfg.qPhys * cfg.D := by
      have : (bx2.val * cfg.blockM + i2 + 1) * cfg.D ≤ cfg.qPhys * cfg.D :=
        Nat.mul_le_mul_right cfg.D hs2
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hH2 : (by2.val + 1) * (cfg.qPhys * cfg.D) ≤ cfg.H * (cfg.qPhys * cfg.D) :=
      Nat.mul_le_mul_right _ by2.isLt
    rw [Nat.add_mul, Nat.one_mul] at hH2
    have hassoc : cfg.H * cfg.qPhys * cfg.D = cfg.H * (cfg.qPhys * cfg.D) := Nat.mul_assoc _ _ _
    omega
  have hbz : bz1.val = bz2.val := by
    by_contra h
    rcases Nat.lt_or_gt_of_ne h with hlt | hgt
    · have : (bz1.val + 1) * cfg.qStrideB ≤ bz2.val * cfg.qStrideB :=
        Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (bz2.val + 1) * cfg.qStrideB ≤ bz1.val * cfg.qStrideB :=
        Nat.mul_le_mul_right _ hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hby_off : by1.val * cfg.qStrideH + (bx1.val * cfg.blockM + i1) * cfg.D + d1 =
      by2.val * cfg.qStrideH + (bx2.val * cfg.blockM + i2) * cfg.D + d2 := by
    rw [hbz] at hoff; omega
  have hD1 : (bx1.val * cfg.blockM + i1) * cfg.D + d1 < cfg.qStrideH := by
    unfold qStrideH
    have : (bx1.val * cfg.blockM + i1 + 1) * cfg.D ≤ cfg.qPhys * cfg.D :=
      Nat.mul_le_mul_right cfg.D hs1
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hD2 : (bx2.val * cfg.blockM + i2) * cfg.D + d2 < cfg.qStrideH := by
    unfold qStrideH
    have : (bx2.val * cfg.blockM + i2 + 1) * cfg.D ≤ cfg.qPhys * cfg.D :=
      Nat.mul_le_mul_right cfg.D hs2
    rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hby : by1.val = by2.val := by
    by_contra h
    rcases Nat.lt_or_gt_of_ne h with hlt | hgt
    · have : (by1.val + 1) * cfg.qStrideH ≤ by2.val * cfg.qStrideH :=
        Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (by2.val + 1) * cfg.qStrideH ≤ by1.val * cfg.qStrideH :=
        Nat.mul_le_mul_right _ hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hs_off : (bx1.val * cfg.blockM + i1) * cfg.D + d1 = (bx2.val * cfg.blockM + i2) * cfg.D + d2 := by
    rw [hby] at hby_off; omega
  have hs_eq : bx1.val * cfg.blockM + i1 = bx2.val * cfg.blockM + i2 := by
    by_contra h
    rcases Nat.lt_or_gt_of_ne h with hlt | hgt
    · have : (bx1.val * cfg.blockM + i1 + 1) * cfg.D ≤ (bx2.val * cfg.blockM + i2) * cfg.D :=
        Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (bx2.val * cfg.blockM + i2 + 1) * cfg.D ≤ (bx1.val * cfg.blockM + i1) * cfg.D :=
        Nat.mul_le_mul_right _ hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  have hbx : bx1.val = bx2.val := by
    by_contra h
    rcases Nat.lt_or_gt_of_ne h with hlt | hgt
    · have : (bx1.val + 1) * cfg.blockM ≤ bx2.val * cfg.blockM :=
        Nat.mul_le_mul_right _ hlt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    · have : (bx2.val + 1) * cfg.blockM ≤ bx1.val * cfg.blockM :=
        Nat.mul_le_mul_right _ hgt
      rw [Nat.add_mul, Nat.one_mul] at this; omega
  exact hne (by ext <;> assumption)

end Config

/-! ### 5. Elementwise `T.Parallel` & Lattice-Max `writeContract` Steps (A5.5) -/

/-- Lattice-max reduction along `dim = 1` over `WithBot ℝ` (matching `-T.infinity` as bottom
identity `⊥ ⊔ x = x`), built on frozen A5.5 `writeContract` and proved footprint-sound. -/
def reduceMaxWithBotContract (agent : Agent) (src dst : Expr.Region) : Contract :=
  writeContract agent (ReduceOk agent src dst 1)
    (reduceReads src dst 1 false) (regionCells dst)
    fun f p => match pointIndex? dst p with
      | some o =>
        let r := foldMaxWithBot (reduceInputs src dst 1 f o)
        floatCell .fp32 (max (readFloat .fp32 (f (dst.pointAddr o))) r)
      | none => f p

theorem reduceMaxWithBotContract_sound (agent : Agent) (src dst : Expr.Region) :
    (reduceMaxWithBotContract agent src dst).Sound := by
  refine writeContract_sound (fun h => ⟨Option.isSome_iff_exists.1 h.2.2.2.2.2.2.1, ?_⟩) ?_
  · rintro p ⟨o, -, rfl⟩
    exact h.2.2.2.2.2.2.2.2.1
  · intro f f' hf p hp
    rcases hp with ⟨o₀, ho₀, rfl⟩
    cases hpi : pointIndex? dst (dst.pointAddr o₀) with
    | none => exact absurd (List.find?_eq_none.1 hpi o₀ ho₀) (by simp)
    | some o =>
      have ho : o ∈ Expr.indices dst.extents := List.mem_of_find?_eq_some hpi
      have heq : dst.pointAddr o = dst.pointAddr o₀ := by simpa using List.find?_some hpi
      simp only [reduceInputs]
      have hin : ∀ j ∈ List.range (src.extents.getD 1 0),
          f (src.pointAddr (reduceSrcIdx src dst 1 o j)) =
            f' (src.pointAddr (reduceSrcIdx src dst 1 o j)) :=
        fun j hj => hf _ ⟨o, ho, Or.inl ⟨j, hj, rfl⟩⟩
      rw [List.map_congr_left fun j hj => congrArg _ (hin j hj)]
      rw [hf _ ⟨o, ho, Or.inr ⟨rfl, rfl⟩⟩]

/-- Agreement with signed A5.5 `reduceContract .max`: on any all-finite row of `src` when
`dst` holds `⊥` (from `T.fill(scores_max, -T.infinity)`), `reduceMaxWithBotContract` produces
the exact same cell as signed A5.5 `reduceContract .max` with `clear = true`. -/
theorem reduceMaxWithBot_eq_reduceContract_of_finite (agent : Agent) {src dst : Expr.Region}
    (hok : ReduceOk agent src dst 1) (hdstTy : dst.dtype = .fp32)
    {σ σ_wb σ_a55 : DistState}
    (hwb : (reduceMaxWithBotContract agent src dst).run σ = some σ_wb)
    (ha55 : (reduceContract .max agent src dst 1 true).run σ = some σ_a55)
    {o : List Nat} (ho : o ∈ Expr.indices dst.extents)
    (hprev : readFloat .fp32 (σ.cell (dst.pointAddr o)) = ⊥)
    (hfin : ∃ f : Nat → ℝ, ∀ j < src.extents.getD 1 0,
      readFloat ((floatDType? src.dtype).getD .real)
        (σ.cell (src.pointAddr (reduceSrcIdx src dst 1 o j))) = some (f j)) :
    σ_wb.cell (dst.pointAddr o) = σ_a55.cell (dst.pointAddr o) := by
  obtain ⟨f, hf⟩ := hfin
  have hpos : 0 < src.extents.getD 1 0 := hok.2.2.1
  have hnd : ((Expr.indices dst.extents).map dst.pointAddr).Nodup := hok.2.2.2.2.2.2.2.2.2
  obtain ⟨-, rfl⟩ := writeContract_run hwb
  have hmem : dst.pointAddr o ∈ regionCells dst := ⟨o, ho, rfl⟩
  rw [overlay_cell_of_mem σ _ hmem, pointIndex?_pointAddr hnd ho]
  rw [reduceContract_read .max agent ha55 ho]
  unfold reduceValue
  have hfd : (floatDType? dst.dtype).getD .real = .fp32 := by rw [hdstTy]; rfl
  dsimp only
  rw [hfd, hprev]
  simp only [↓reduceIte]
  have hinputs : reduceInputs src dst 1 σ.cell o =
      (List.range (src.extents.getD 1 0)).map fun j => (some (f j) : WithBot ℝ) := by
    unfold reduceInputs
    exact List.map_congr_left fun j hj => hf j (List.mem_range.1 hj)
  rw [hinputs]
  have hbot : ∀ x : WithBot ℝ, max (⊥ : WithBot ℝ) x = x := fun x => by simp
  rw [hbot]
  congr 1
  exact foldMaxWithBot_eq_reduceKind_max_of_finite hpos f

/-- Helper to build a footprint-sound `writeContract` over a dense 1D fragment `[M]` reading
from a set `R` of CTA-visible cells. -/
def frag1DWriteContract (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (dst : Expr.Region) (R : Set Addr)
    (val : (Addr → MemCell) → Nat → MemCell) : Contract :=
  writeContract (cfg.agent bz by_ bx)
    (dst.base.space = .fragment (cfg.cta bz by_ bx) ∧
      dst.extents = [cfg.blockM] ∧
      ((Expr.indices dst.extents).map dst.pointAddr).Nodup)
    R (regionCells dst)
    fun f p => match pointIndex? dst p with
      | some [i] => val f i
      | _ => f p

/-- Helper to build a footprint-sound `writeContract` over a dense 2D fragment `[M, N]` reading
from a set `R` of CTA-visible cells. -/
def frag2DWriteContract (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (dst : Expr.Region) (M N : Nat) (R : Set Addr)
    (val : (Addr → MemCell) → Nat → Nat → MemCell) : Contract :=
  writeContract (cfg.agent bz by_ bx)
    (dst.base.space = .fragment (cfg.cta bz by_ bx) ∧
      dst.extents = [M, N] ∧
      ((Expr.indices dst.extents).map dst.pointAddr).Nodup)
    R (regionCells dst)
    fun f p => match pointIndex? dst p with
      | some [i, j] => val f i j
      | _ => f p

/-! ### 6. Complete Per-CTA Contract Sequence Matching `example_mha_fwd_bhsd.py` -/

/-- Step 2 of loop body: causal (`q_idx >= k_idx`) or non-causal (`k_idx < T`) score mask
initialising `acc_s[i, j]` to `0` (visible) or `-T.infinity` (`⊥`, masked). -/
def maskScoresContract (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (k : Fin cfg.kvBlocks) : Contract :=
  frag2DWriteContract cfg bz by_ bx (cfg.accS bz by_ bx) cfg.blockM cfg.blockN ∅
    fun _ i j =>
      let keep := if isCausal then k.val * cfg.blockN + j ≤ bx.val * cfg.blockM + i
                  else k.val * cfg.blockN + j < cfg.T
      floatCell .fp32 (if keep then some 0 else ⊥)

/-- Step 7 of loop body: `scores_max[i] = T.max(scores_max[i], scores_max_prev[i])`. -/
def mergeMaxContract (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    Contract :=
  let sm := cfg.scoresMax bz by_ bx
  let smp := cfg.scoresMaxPrev bz by_ bx
  frag1DWriteContract cfg bz by_ bx sm (regionCells sm ∪ regionCells smp)
    fun f i =>
      floatCell .fp32
        (max (readFloat .fp32 (f (sm.pointAddr [i])))
             (readFloat .fp32 (f (smp.pointAddr [i]))))

/-- Step 8 of loop body: `scores_scale[i] = T.exp2(scores_max_prev[i]*scale - scores_max[i]*scale)`. -/
def scoresScaleContract (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    Contract :=
  let sm := cfg.scoresMax bz by_ bx
  let smp := cfg.scoresMaxPrev bz by_ bx
  let sc := cfg.scoresScale bz by_ bx
  frag1DWriteContract cfg bz by_ bx sc (regionCells sm ∪ regionCells smp)
    fun f i =>
      let s := some (log2Scale cfg.D)
      floatCell .fp32
        (Triton.WithBot.realExp2
          (Triton.WithBot.realSub
            (Triton.WithBot.realMul (readFloat .fp32 (f (smp.pointAddr [i]))) s)
            (Triton.WithBot.realMul (readFloat .fp32 (f (sm.pointAddr [i]))) s)))

/-- Step 9 of loop body: `acc_s[i, j] = T.exp2(acc_s[i, j]*scale - scores_max[i]*scale)`. -/
def expScoresContract (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    Contract :=
  let aS := cfg.accS bz by_ bx
  let sm := cfg.scoresMax bz by_ bx
  frag2DWriteContract cfg bz by_ bx aS cfg.blockM cfg.blockN (regionCells aS ∪ regionCells sm)
    fun f i j =>
      let s := some (log2Scale cfg.D)
      floatCell .fp32
        (Triton.WithBot.realExp2
          (Triton.WithBot.realSub
            (Triton.WithBot.realMul (readFloat .fp32 (f (aS.pointAddr [i, j]))) s)
            (Triton.WithBot.realMul (readFloat .fp32 (f (sm.pointAddr [i]))) s)))

/-- Step 11 of loop body: `logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]`. -/
def logsumUpdateContract (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    Contract :=
  let ls := cfg.logsum bz by_ bx
  let sc := cfg.scoresScale bz by_ bx
  let ss := cfg.scoresSum bz by_ bx
  frag1DWriteContract cfg bz by_ bx ls (regionCells ls ∪ regionCells sc ∪ regionCells ss)
    fun f i =>
      floatCell .fp32
        (Triton.WithBot.realAdd
          (Triton.WithBot.realMul (readFloat .fp32 (f (ls.pointAddr [i])))
            (readFloat .fp32 (f (sc.pointAddr [i]))))
          (readFloat .fp32 (f (ss.pointAddr [i]))))

/-- Step 13 of loop body: `acc_o[i, j] *= scores_scale[i]`. -/
def rescaleOContract (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    Contract :=
  let aO := cfg.accO bz by_ bx
  let sc := cfg.scoresScale bz by_ bx
  frag2DWriteContract cfg bz by_ bx aO cfg.blockM cfg.D (regionCells aO ∪ regionCells sc)
    fun f i d =>
      floatCell .fp32
        (Triton.WithBot.realMul (readFloat .fp32 (f (aO.pointAddr [i, d])))
          (readFloat .fp32 (f (sc.pointAddr [i]))))

/-- Post-loop normalization: `acc_o[i, j] /= logsum[i]`. -/
def normalizeOContract (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    Contract :=
  let aO := cfg.accO bz by_ bx
  let ls := cfg.logsum bz by_ bx
  frag2DWriteContract cfg bz by_ bx aO cfg.blockM cfg.D (regionCells aO ∪ regionCells ls)
    fun f i d =>
      floatCell .fp32
        (Triton.WithBot.realDiv (readFloat .fp32 (f (aO.pointAddr [i, d])))
          (readFloat .fp32 (f (ls.pointAddr [i]))))

/-- Run a sequence of `Ops.Contract`s left-to-right (failing at the first `none`). -/
def runContracts : List Contract → DistState → Option DistState
  | [], σ => some σ
  | c :: cs, σ => (c.run σ).bind (runContracts cs)

theorem runContracts_append (cs1 cs2 : List Contract) (σ : DistState) :
    runContracts (cs1 ++ cs2) σ = (runContracts cs1 σ).bind (runContracts cs2) := by
  induction cs1 generalizing σ with
  | nil => rfl
  | cons c cs1 ih =>
    simp only [List.cons_append, runContracts]
    cases c.run σ with
    | none => rfl
    | some σ1 => exact ih σ1

/-- Pre-loop contract sequence (4 ops):
1. `T.copy(Q[bz, by, bx*block_M:(bx+1)*block_M, :], Q_shared)` (A5.2)
2. `T.fill(acc_o, 0)` (A5.5)
3. `T.fill(logsum, 0)` (A5.5)
4. `T.fill(scores_max, -T.infinity(accum_dtype))` (A5.5). -/
def preLoopContracts (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    List Contract :=
  let ag := cfg.agent bz by_ bx
  [ copyContract .triv ag (cfg.qTile bz by_ bx) (cfg.qShared bz by_ bx),
    fillContract ag (cfg.accO bz by_ bx) (floatCell .fp32 (some 0)),
    fillContract ag (cfg.logsum bz by_ bx) (floatCell .fp32 (some 0)),
    fillContract ag (cfg.scoresMax bz by_ bx) (floatCell .fp32 ⊥) ]

/-- One KV-block iteration of the `T.Pipelined` loop (15 ops), in exact source order of
`example_mha_fwd_bhsd.py:66-95`:
A5.2 `copy(K → K_shared)`, mask, A5.3 `gemm(Q_shared, K_sharedᵀ → acc_s)`,
A5.2 `copy(scores_max → scores_max_prev)`, A5.5 `fill(scores_max, -inf)`,
`reduce_max`, `merge_max`, `scores_scale`, `exp2(acc_s)`, A5.5 `reduce_sum`,
`logsum`, A5.2 `copy(acc_s → acc_s_cast)`, `rescale(acc_o)`,
A5.2 `copy(V → V_shared)`, A5.3 `gemm(acc_s_cast, V_shared → acc_o)`. -/
def kvBlockContracts (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (k : Fin cfg.kvBlocks) :
    List Contract :=
  let ag := cfg.agent bz by_ bx
  [ copyContract .triv ag (cfg.kTile bz by_ k) (cfg.kShared bz by_ bx),
    maskScoresContract cfg isCausal bz by_ bx k,
    gemmContract supportConservative ag
      (cfg.qShared bz by_ bx) (cfg.kShared bz by_ bx) (cfg.accS bz by_ bx)
      [cfg.blockM, cfg.D] [cfg.blockN, cfg.D] [cfg.blockM, cfg.blockN] false true false,
    copyContract .triv ag (cfg.scoresMax bz by_ bx) (cfg.scoresMaxPrev bz by_ bx),
    fillContract ag (cfg.scoresMax bz by_ bx) (floatCell .fp32 ⊥),
    reduceMaxWithBotContract ag (cfg.accS bz by_ bx) (cfg.scoresMax bz by_ bx),
    mergeMaxContract cfg bz by_ bx,
    scoresScaleContract cfg bz by_ bx,
    expScoresContract cfg bz by_ bx,
    reduceContract .sum ag (cfg.accS bz by_ bx) (cfg.scoresSum bz by_ bx) 1 true,
    logsumUpdateContract cfg bz by_ bx,
    copyContract .triv ag (cfg.accS bz by_ bx) (cfg.accSCast bz by_ bx),
    rescaleOContract cfg bz by_ bx,
    copyContract .triv ag (cfg.vTile bz by_ k) (cfg.vShared bz by_ bx),
    gemmContract supportConservative ag
      (cfg.accSCast bz by_ bx) (cfg.vShared bz by_ bx) (cfg.accO bz by_ bx)
      [cfg.blockM, cfg.blockN] [cfg.blockN, cfg.D] [cfg.blockM, cfg.D] false false false ]

/-- Post-loop contract sequence (3 ops):
1. `acc_o[i, j] /= logsum[i]`
2. `T.copy(acc_o, O_shared)` (A5.2)
3. `T.copy(O_shared, Output[bz, by, bx*block_M:(bx+1)*block_M, :])` (A5.2). -/
def postLoopContracts (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    List Contract :=
  let ag := cfg.agent bz by_ bx
  [ normalizeOContract cfg bz by_ bx,
    copyContract .triv ag (cfg.accO bz by_ bx) (cfg.oShared bz by_ bx),
    copyContract .triv ag (cfg.oShared bz by_ bx) (cfg.oTile bz by_ bx) ]

/-- Run the first `n` KV-block iterations (`n ≤ cfg.kvBlocks`). -/
def runKVBlocks (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    (n : Nat) → n ≤ cfg.kvBlocks → DistState → Option DistState
  | 0, _, σ => some σ
  | n + 1, hn, σ =>
    (runKVBlocks cfg isCausal bz by_ bx n (Nat.le_of_succ_le hn) σ).bind
      (runContracts (kvBlockContracts cfg isCausal bz by_ bx ⟨n, hn⟩))

/-- Full per-CTA execution of TileLang `example_mha_fwd_bhsd` (`isCausal = true` uses the
causal block-skip `causalLoopRange bx`; `isCausal = false` iterates all `kvBlocks`). -/
def runTileLangForward (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (σ : DistState) :
    Option DistState :=
  let loopRange := if isCausal then cfg.causalLoopRange bx else cfg.kvBlocks
  let hle : loopRange ≤ cfg.kvBlocks := by
    dsimp only [loopRange]; split_ifs
    · exact cfg.causalLoopRange_le_kvBlocks bx
    · exact le_refl _
  (runContracts (preLoopContracts cfg bz by_ bx) σ).bind fun σ1 =>
  (runKVBlocks cfg isCausal bz by_ bx loopRange hle σ1).bind fun σ2 =>
  runContracts (postLoopContracts cfg bz by_ bx) σ2

/-- Whole-grid execution across an arbitrary CTA schedule `sched`. -/
def runTileLangGrid (cfg : Config) (isCausal : Bool)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.qBlocks)) (σ : DistState) :
    Option DistState :=
  sched.foldlM (fun st p => runTileLangForward cfg isCausal p.1 p.2.1 p.2.2 st) σ

/-! ### 7. Input Loading Predicates & Preservation -/

/-- Global memory `σ` holds `q, k, v : Tensor cfg.B cfg.H cfg.T cfg.D` in `.fp16` global buffers
`"Q"`, `"K"`, `"V"` on rank 0 (with finite `.fp16` values on any tail-padding lanes). -/
structure InputsLoaded (cfg : Config) (σ : DistState)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D) : Prop where
  qLoaded : ∀ (bz : Fin cfg.B) (by_ : Fin cfg.H) (s : Nat) (d : Fin cfg.D),
    s < cfg.qPhys →
    ∃ x : ℝ, σ.cell (cfg.qGlobalAddr "Q" bz by_ s d.val) = floatCell .fp16 (some x) ∧
      (∀ hs : s < cfg.T, x = q (bz, by_, ⟨s, hs⟩, d, ⟨⟩))
  kLoaded : ∀ (bz : Fin cfg.B) (by_ : Fin cfg.H) (s : Nat) (d : Fin cfg.D),
    s < cfg.kvPhys →
    ∃ x : ℝ, σ.cell (cfg.kvGlobalAddr "K" bz by_ s d.val) = floatCell .fp16 (some x) ∧
      (∀ hs : s < cfg.T, x = k (bz, by_, ⟨s, hs⟩, d, ⟨⟩))
  vLoaded : ∀ (bz : Fin cfg.B) (by_ : Fin cfg.H) (s : Nat) (d : Fin cfg.D),
    s < cfg.kvPhys →
    ∃ x : ℝ, σ.cell (cfg.kvGlobalAddr "V" bz by_ s d.val) = floatCell .fp16 (some x) ∧
      (∀ hs : s < cfg.T, x = v (bz, by_, ⟨s, hs⟩, d, ⟨⟩))

/-! ### 8. Step Admissibility, Readback & Frame Lemmas -/

private theorem dense2D_pointAddr_nodup (sp : Space) (nm : String) (off M N : Nat) (dt : TileDType) :
    ((Expr.indices (dense2D sp nm off M N dt).extents).map (dense2D sp nm off M N dt).pointAddr).Nodup := by
  have h : ∀ idx ∈ Expr.indices [M, N],
      (dense2D sp nm off M N dt).pointAddr idx = (dense2D sp nm off M N dt).addrAt idx := by
    intro idx hidx
    have hb := Expr.mem_indices.1 hidx
    rcases idx with _ | ⟨i, _ | ⟨j, _ | _⟩⟩ <;> simp [Expr.inBounds] at hb
    rw [pointAddr_dense2D, addrAt_dense2D]
  have heq : (Expr.indices (dense2D sp nm off M N dt).extents).map (dense2D sp nm off M N dt).pointAddr =
      (dense2D sp nm off M N dt).addrs := by
    unfold Expr.Region.addrs
    exact List.map_congr_left h
  rw [heq]
  exact dense2D_addrs_nodup sp nm off M N dt

private theorem frag1DWriteContract_ok (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (nm : String) (R : Set Addr) (val : (Addr → MemCell) → Nat → MemCell) (σ : DistState) :
    let dst := dense1D (.fragment (cfg.cta bz by_ bx)) nm 0 cfg.blockM .fp32
    (frag1DWriteContract cfg bz by_ bx dst R val).run σ =
      some (overlay σ (regionCells dst) (fun p => match pointIndex? dst p with
        | some [i] => val σ.cell i
        | _ => σ.cell p)) := by
  intro dst
  apply Contract.run_eq_some_of_pre
  exact ⟨rfl, rfl, dense1D_pointAddr_nodup _ _ _ _ _⟩

private theorem frag2DWriteContract_ok (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (nm : String) (M N : Nat) (R : Set Addr) (val : (Addr → MemCell) → Nat → Nat → MemCell)
    (σ : DistState) :
    let dst := dense2D (.fragment (cfg.cta bz by_ bx)) nm 0 M N .fp32
    (frag2DWriteContract cfg bz by_ bx dst M N R val).run σ =
      some (overlay σ (regionCells dst) (fun p => match pointIndex? dst p with
        | some [i, j] => val σ.cell i j
        | _ => σ.cell p)) := by
  intro dst
  apply Contract.run_eq_some_of_pre
  exact ⟨rfl, rfl, dense2D_pointAddr_nodup _ _ _ _ _ _⟩

private theorem frag1DWriteContract_read (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (nm : String) (R : Set Addr) (val : (Addr → MemCell) → Nat → MemCell)
    {σ σ' : DistState}
    (h : (frag1DWriteContract cfg bz by_ bx
      (dense1D (.fragment (cfg.cta bz by_ bx)) nm 0 cfg.blockM .fp32) R val).run σ = some σ')
    {i : Nat} (hi : i < cfg.blockM) :
    σ'.cell ((dense1D (.fragment (cfg.cta bz by_ bx)) nm 0 cfg.blockM .fp32).pointAddr [i]) =
      val σ.cell i := by
  obtain ⟨⟨_, _, hnd⟩, rfl⟩ := writeContract_run h
  have ho : [i] ∈ Expr.indices (dense1D (.fragment (cfg.cta bz by_ bx)) nm 0 cfg.blockM .fp32).extents :=
    Expr.mem_indices.2 (by simp [dense1D, Expr.Region.extents, Expr.inBounds, hi])
  have hmem : (dense1D (.fragment (cfg.cta bz by_ bx)) nm 0 cfg.blockM .fp32).pointAddr [i] ∈
      regionCells (dense1D (.fragment (cfg.cta bz by_ bx)) nm 0 cfg.blockM .fp32) := ⟨[i], ho, rfl⟩
  rw [overlay_cell_of_mem σ _ hmem, pointIndex?_pointAddr hnd ho]

private theorem frag2DWriteContract_read (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (nm : String) (M N : Nat) (R : Set Addr) (val : (Addr → MemCell) → Nat → Nat → MemCell)
    {σ σ' : DistState}
    (h : (frag2DWriteContract cfg bz by_ bx
      (dense2D (.fragment (cfg.cta bz by_ bx)) nm 0 M N .fp32) M N R val).run σ = some σ')
    {i j : Nat} (hi : i < M) (hj : j < N) :
    σ'.cell ((dense2D (.fragment (cfg.cta bz by_ bx)) nm 0 M N .fp32).pointAddr [i, j]) =
      val σ.cell i j := by
  obtain ⟨⟨_, _, hnd⟩, rfl⟩ := writeContract_run h
  have ho : [i, j] ∈ Expr.indices (dense2D (.fragment (cfg.cta bz by_ bx)) nm 0 M N .fp32).extents :=
    Expr.mem_indices.2 (by simp [dense2D, Expr.Region.extents, Expr.inBounds, hi, hj])
  have hmem : (dense2D (.fragment (cfg.cta bz by_ bx)) nm 0 M N .fp32).pointAddr [i, j] ∈
      regionCells (dense2D (.fragment (cfg.cta bz by_ bx)) nm 0 M N .fp32) := ⟨[i, j], ho, rfl⟩
  rw [overlay_cell_of_mem σ _ hmem, pointIndex?_pointAddr hnd ho]

private theorem frag1DWriteContract_frame (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (dst : Expr.Region) (R : Set Addr) (val : (Addr → MemCell) → Nat → MemCell)
    {σ σ' : DistState}
    (h : (frag1DWriteContract cfg bz by_ bx dst R val).run σ = some σ')
    {p : Addr} (hp : p.space ≠ dst.base.space ∨ p.region ≠ dst.base.region) :
    σ'.cell p = σ.cell p := by
  obtain ⟨-, rfl⟩ := writeContract_run h
  apply overlay_cell_of_not_mem
  rintro ⟨o, -, rfl⟩
  rcases hp with hsp | hrg
  · exact hsp rfl
  · exact hrg rfl

private theorem frag2DWriteContract_frame (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (dst : Expr.Region) (M N : Nat) (R : Set Addr) (val : (Addr → MemCell) → Nat → Nat → MemCell)
    {σ σ' : DistState}
    (h : (frag2DWriteContract cfg bz by_ bx dst M N R val).run σ = some σ')
    {p : Addr} (hp : p.space ≠ dst.base.space ∨ p.region ≠ dst.base.region) :
    σ'.cell p = σ.cell p := by
  obtain ⟨-, rfl⟩ := writeContract_run h
  apply overlay_cell_of_not_mem
  rintro ⟨o, -, rfl⟩
  rcases hp with hsp | hrg
  · exact hsp rfl
  · exact hrg rfl

private theorem copyContract_frame_of_ne (R : RoundingModel) (ag : Agent) (src dst : Expr.Region)
    {σ σ' : DistState} (h : (copyContract R ag src dst).run σ = some σ')
    {p : Addr} (hp : p.space ≠ dst.base.space ∨ p.region ≠ dst.base.region) :
    σ'.cell p = σ.cell p := by
  apply (copyContract_sound R ag src dst).frame h
  intro hw
  have hmem := Expr.mem_cells.1 (copyContract_writes_subset R ag src dst σ hw)
  rcases List.mem_map.1 hmem with ⟨idx, -, rfl⟩
  rcases hp with hsp | hrg
  · exact hsp rfl
  · exact hrg rfl

private theorem fillContract_frame_of_ne (ag : Agent) (buf : Expr.Region) (v : MemCell)
    {σ σ' : DistState} (h : (fillContract ag buf v).run σ = some σ')
    {p : Addr} (hp : p.space ≠ buf.base.space ∨ p.region ≠ buf.base.region) :
    σ'.cell p = σ.cell p := by
  apply (fillContract_sound ag buf v).frame h
  intro hw
  rcases List.mem_map.1 (Expr.mem_cells.1 hw) with ⟨idx, -, rfl⟩
  rcases hp with hsp | hrg
  · exact hsp rfl
  · exact hrg rfl

private theorem gemmContract_frame_of_ne (sup : GemmSupport) (ag : Agent) (A B C : Expr.Region)
    (aA aB aC : List Nat) (tA tB cl : Bool) {σ σ' : DistState}
    (h : (gemmContract sup ag A B C aA aB aC tA tB cl).run σ = some σ')
    {p : Addr} (hp : p.space ≠ C.base.space ∨ p.region ≠ C.base.region) :
    σ'.cell p = σ.cell p := by
  apply (gemmContract_sound sup ag A B C aA aB aC tA tB cl).frame h
  intro hw
  rcases List.mem_map.1 (Expr.mem_cells.1 (gemmContract_writes_subset sup ag A B C aA aB aC tA tB cl σ hw)) with ⟨idx, -, rfl⟩
  rcases hp with hsp | hrg
  · exact hsp rfl
  · exact hrg rfl

private theorem reduceContract_frame_of_ne (kind : ReduceKind) (ag : Agent)
    (src dst : Expr.Region) (dim : Nat) (cl : Bool) {σ σ' : DistState}
    (h : (reduceContract kind ag src dst dim cl).run σ = some σ')
    {p : Addr} (hp : p.space ≠ dst.base.space ∨ p.region ≠ dst.base.region) :
    σ'.cell p = σ.cell p := by
  apply (reduceContract_sound kind ag src dst dim cl).frame h
  rintro ⟨o, -, rfl⟩
  rcases hp with hsp | hrg
  · exact hsp rfl
  · exact hrg rfl

private theorem reduceMaxWithBotContract_frame_of_ne (ag : Agent) (src dst : Expr.Region)
    {σ σ' : DistState} (h : (reduceMaxWithBotContract ag src dst).run σ = some σ')
    {p : Addr} (hp : p.space ≠ dst.base.space ∨ p.region ≠ dst.base.region) :
    σ'.cell p = σ.cell p := by
  apply (reduceMaxWithBotContract_sound ag src dst).frame h
  intro hw
  change p ∈ regionCells dst at hw
  rcases hw with ⟨o, -, rfl⟩
  rcases hp with hsp | hrg
  · exact hsp rfl
  · exact hrg rfl

local macro "step_frame" h:term : tactic =>
  `(tactic| (
    first
    | rw [frag1DWriteContract_frame _ _ _ _ _ _ _ $h (by simp only [Config.qShared, Config.kShared, Config.vShared, Config.oShared, Config.accS, Config.accSCast, Config.accO, Config.scoresMax, Config.scoresMaxPrev, Config.scoresScale, Config.scoresSum, Config.logsum, dense1D, dense2D, Expr.Region.addrAt, Expr.Region.pointAddr]; (first | (left; intro h; cases h; done) | (right; decide)))]
    | rw [frag2DWriteContract_frame _ _ _ _ _ _ _ _ _ $h (by simp only [Config.qShared, Config.kShared, Config.vShared, Config.oShared, Config.accS, Config.accSCast, Config.accO, Config.scoresMax, Config.scoresMaxPrev, Config.scoresScale, Config.scoresSum, Config.logsum, dense1D, dense2D, Expr.Region.addrAt, Expr.Region.pointAddr]; (first | (left; intro h; cases h; done) | (right; decide)))]
    | rw [copyContract_frame_of_ne _ _ _ _ $h (by simp only [Config.qShared, Config.kShared, Config.vShared, Config.oShared, Config.accS, Config.accSCast, Config.accO, Config.scoresMax, Config.scoresMaxPrev, Config.scoresScale, Config.scoresSum, Config.logsum, dense1D, dense2D, Expr.Region.addrAt, Expr.Region.pointAddr]; (first | (left; intro h; cases h; done) | (right; decide)))]
    | rw [fillContract_frame_of_ne _ _ _ $h (by simp only [Config.qShared, Config.kShared, Config.vShared, Config.oShared, Config.accS, Config.accSCast, Config.accO, Config.scoresMax, Config.scoresMaxPrev, Config.scoresScale, Config.scoresSum, Config.logsum, dense1D, dense2D, Expr.Region.addrAt, Expr.Region.pointAddr]; (first | (left; intro h; cases h; done) | (right; decide)))]
    | rw [gemmContract_frame_of_ne _ _ _ _ _ _ _ _ _ _ _ $h (by simp only [Config.qShared, Config.kShared, Config.vShared, Config.oShared, Config.accS, Config.accSCast, Config.accO, Config.scoresMax, Config.scoresMaxPrev, Config.scoresScale, Config.scoresSum, Config.logsum, dense1D, dense2D, Expr.Region.addrAt, Expr.Region.pointAddr]; (first | (left; intro h; cases h; done) | (right; decide)))]
    | rw [reduceContract_frame_of_ne _ _ _ _ _ _ $h (by simp only [Config.qShared, Config.kShared, Config.vShared, Config.oShared, Config.accS, Config.accSCast, Config.accO, Config.scoresMax, Config.scoresMaxPrev, Config.scoresScale, Config.scoresSum, Config.logsum, dense1D, dense2D, Expr.Region.addrAt, Expr.Region.pointAddr]; (first | (left; intro h; cases h; done) | (right; decide)))]
    | rw [reduceMaxWithBotContract_frame_of_ne _ _ _ $h (by simp only [Config.qShared, Config.kShared, Config.vShared, Config.oShared, Config.accS, Config.accSCast, Config.accO, Config.scoresMax, Config.scoresMaxPrev, Config.scoresScale, Config.scoresSum, Config.logsum, dense1D, dense2D, Expr.Region.addrAt, Expr.Region.pointAddr]; (first | (left; intro h; cases h; done) | (right; decide)))]))

/-- Generic admissibility of `copyContract` between two dense 2D regions of equal extents and
compatible spaces/dtypes with disjoint backing addresses. -/
private theorem copyAdmits_dense2D (c : Cta) (src dst : Expr.Region) (M N : Nat)
    (hspS : copySpace c src.base.space = true) (hspD : copySpace c dst.base.space = true)
    (hdt : copyDTypes src dst = true)
    (hS : src.axes = [⟨M, N⟩, ⟨N, 1⟩]) (hD : dst.axes = [⟨M, N⟩, ⟨N, 1⟩])
    (hdisj : src.base.space ≠ dst.base.space ∨ src.base.region ≠ dst.base.region) :
    copyAdmits (.cta c) src dst = true := by
  have hnd : dst.addrs.Nodup := by
    unfold Expr.Region.addrs
    have hext : dst.extents = [M, N] := by simp [Expr.Region.extents, hD]
    rw [hext]
    refine (indices_nodup _).map_on ?_
    intro a ha b hb hab
    have ha' := Expr.mem_indices.1 ha
    have hb' := Expr.mem_indices.1 hb
    rcases a with _ | ⟨i1, _ | ⟨j1, _ | _⟩⟩ <;> simp [Expr.inBounds] at ha'
    rcases b with _ | ⟨i2, _ | ⟨j2, _ | _⟩⟩ <;> simp [Expr.inBounds] at hb'
    have hoff : dst.base.offset + (i1 * N + j1) = dst.base.offset + (i2 * N + j2) := by
      have := congrArg Addr.offset hab
      simpa [Expr.Region.addrAt, Expr.offsetOf, hD, Nat.add_assoc] using this
    have hlin : i1 * N + j1 = i2 * N + j2 := by omega
    have hj1 := ha'.2; have hj2 := hb'.2
    have hi : i1 = i2 := by
      by_contra hne
      rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
      · have : (i1 + 1) * N ≤ i2 * N := Nat.mul_le_mul_right N hlt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
      · have : (i2 + 1) * N ≤ i1 * N := Nat.mul_le_mul_right N hgt
        rw [Nat.add_mul, Nat.one_mul] at this; omega
    subst hi
    have hj : j1 = j2 := by omega
    rw [hj]
  unfold copyAdmits
  have hndCopy := copyIndices_nodup_of_addrs_nodup dst hnd
  have hall := all_not_contains_of_disjoint (addrs_disjoint_of_space_or_region hdisj)
  have hextS : src.extents = [M, N] := by simp [Expr.Region.extents, hS]
  have hextD : dst.extents = [M, N] := by simp [Expr.Region.extents, hD]
  have hlay : src.layout = dst.layout := by simp [Expr.Region.layout, hS, hD]
  simp only [Agent.cta?, hspS, hspD, hdt, hndCopy, decide_true, hall]
  simp only [hextS, hextD, beq_self_eq_true, Bool.true_or, hlay, Bool.or_true, Bool.and_self]

/-- Generic admissibility of `copyContract` between two dense 1D fragment regions. -/
private theorem copyAdmits_dense1D (c : Cta) (nm1 nm2 : String) (M : Nat) (dt : TileDType)
    (hne : nm1 ≠ nm2) :
    copyAdmits (.cta c) (dense1D (.fragment c) nm1 0 M dt) (dense1D (.fragment c) nm2 0 M dt) = true := by
  have hnd := dense1D_addrs_nodup (.fragment c) nm2 0 M dt
  have hdisj : (dense1D (.fragment c) nm1 0 M dt).base.space ≠
      (dense1D (.fragment c) nm2 0 M dt).base.space ∨
      (dense1D (.fragment c) nm1 0 M dt).base.region ≠
      (dense1D (.fragment c) nm2 0 M dt).base.region :=
    Or.inr (fun h => hne (congrArg (fun r => r.name) h))
  have hall := all_not_contains_of_disjoint (addrs_disjoint_of_space_or_region hdisj)
  have hndCopy := copyIndices_nodup_of_addrs_nodup _ hnd
  unfold copyAdmits
  simp only [Agent.cta?, hall, hndCopy, decide_true]
  simp [copySpace, copyDTypes, dense1D, Expr.Region.extents, Expr.Region.layout]

private theorem gemmAdmits_qk (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    gemmAdmits supportConservative (cfg.agent bz by_ bx)
      (cfg.qShared bz by_ bx) (cfg.kShared bz by_ bx) (cfg.accS bz by_ bx)
      [cfg.blockM, cfg.D] [cfg.blockN, cfg.D] [cfg.blockM, cfg.blockN] false true = true := by
  have hdim : gemmDims? (cfg.qShared bz by_ bx) (cfg.kShared bz by_ bx) (cfg.accS bz by_ bx)
      false true = some (cfg.blockM, cfg.blockN, cfg.D) :=
    gemmDims?_eq_some.2 ⟨rfl, rfl, rfl⟩
  have hdisjA : ∀ p ∈ (cfg.accS bz by_ bx).addrs, p ∉ (cfg.qShared bz by_ bx).addrs :=
    addrs_disjoint_of_space_or_region (Or.inl (by intro h; cases h))
  have hdisjB : ∀ p ∈ (cfg.accS bz by_ bx).addrs, p ∉ (cfg.kShared bz by_ bx).addrs :=
    addrs_disjoint_of_space_or_region (Or.inl (by intro h; cases h))
  have hall : (cfg.accS bz by_ bx).addrs.all (fun p =>
      !(cfg.qShared bz by_ bx).addrs.contains p && !(cfg.kShared bz by_ bx).addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    simp only [Bool.and_eq_true, Bool.not_eq_true', Bool.eq_false_iff, ne_eq, List.contains_iff_mem]
    exact ⟨hdisjA p hp, hdisjB p hp⟩
  have hnd : (cfg.accS bz by_ bx).addrs.Nodup :=
    dense2D_addrs_nodup (.fragment (cfg.cta bz by_ bx)) "acc_s" 0 cfg.blockM cfg.blockN .fp32
  have hfull : (cfg.accS bz by_ bx).isFull [cfg.blockM, cfg.blockN] = true :=
    dense2D_isFull (.fragment (cfg.cta bz by_ bx)) "acc_s" cfg.blockM cfg.blockN .fp32
  unfold gemmAdmits
  simp only [hdim, Option.isSome_some, hfull, hall, hnd, decide_true]
  simp [Config.agent, Config.qShared, Config.kShared, Config.accS, dense2D,
    supportConservative, sharedSpace, fragmentSpace, tileSpace, ownTile, gemmDTypes, Agent.cta?]

private theorem gemmAdmits_pv (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    gemmAdmits supportConservative (cfg.agent bz by_ bx)
      (cfg.accSCast bz by_ bx) (cfg.vShared bz by_ bx) (cfg.accO bz by_ bx)
      [cfg.blockM, cfg.blockN] [cfg.blockN, cfg.D] [cfg.blockM, cfg.D] false false = true := by
  have hdim : gemmDims? (cfg.accSCast bz by_ bx) (cfg.vShared bz by_ bx) (cfg.accO bz by_ bx)
      false false = some (cfg.blockM, cfg.D, cfg.blockN) :=
    gemmDims?_eq_some.2 ⟨rfl, rfl, rfl⟩
  have hdisjA : ∀ p ∈ (cfg.accO bz by_ bx).addrs, p ∉ (cfg.accSCast bz by_ bx).addrs :=
    addrs_disjoint_of_space_or_region (Or.inr (by simp [Config.accO, Config.accSCast, dense2D]))
  have hdisjB : ∀ p ∈ (cfg.accO bz by_ bx).addrs, p ∉ (cfg.vShared bz by_ bx).addrs :=
    addrs_disjoint_of_space_or_region (Or.inl (by intro h; cases h))
  have hall : (cfg.accO bz by_ bx).addrs.all (fun p =>
      !(cfg.accSCast bz by_ bx).addrs.contains p && !(cfg.vShared bz by_ bx).addrs.contains p) = true := by
    rw [List.all_eq_true]
    intro p hp
    simp only [Bool.and_eq_true, Bool.not_eq_true', Bool.eq_false_iff, ne_eq, List.contains_iff_mem]
    exact ⟨hdisjA p hp, hdisjB p hp⟩
  have hnd : (cfg.accO bz by_ bx).addrs.Nodup :=
    dense2D_addrs_nodup (.fragment (cfg.cta bz by_ bx)) "acc_o" 0 cfg.blockM cfg.D .fp32
  have hfullA : (cfg.accSCast bz by_ bx).isFull [cfg.blockM, cfg.blockN] = true :=
    dense2D_isFull (.fragment (cfg.cta bz by_ bx)) "acc_s_cast" cfg.blockM cfg.blockN .fp16
  have hfullC : (cfg.accO bz by_ bx).isFull [cfg.blockM, cfg.D] = true :=
    dense2D_isFull (.fragment (cfg.cta bz by_ bx)) "acc_o" cfg.blockM cfg.D .fp32
  unfold gemmAdmits
  simp only [hdim, Option.isSome_some, hfullA, hfullC, hall, hnd, decide_true]
  simp [Config.agent, Config.accSCast, Config.vShared, Config.accO, dense2D,
    supportConservative, sharedSpace, fragmentSpace, tileSpace, ownTile, gemmDTypes, Agent.cta?]

theorem reduceOk_row (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (dstName : String) :
    ReduceOk (cfg.agent bz by_ bx) (cfg.accS bz by_ bx)
      (dense1D (.fragment (cfg.cta bz by_ bx)) dstName 0 cfg.blockM .fp32) 1 := by
  refine ⟨by simp [Config.accS, dense2D], Or.inl rfl, cfg.hBN, rfl, rfl, rfl, rfl, ?_, ?_,
    dense1D_pointAddr_nodup _ _ _ _ _⟩
  · rw [ViewName.visible_iff_accessible]; simp [Config.agent, Config.accS, dense2D, Accessible, Agent.within, Agent.cta?]
  · rw [ViewName.visible_iff_accessible]; simp [Config.agent, dense1D, Accessible, Agent.within, Agent.cta?]

private theorem fillOk_frag (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (buf : Expr.Region) (hsp : buf.base.space = .fragment (cfg.cta bz by_ bx))
    (hdt : buf.dtype = .fp32) (v : WithBot ℝ) :
    FillOk (cfg.agent bz by_ bx) buf (floatCell .fp32 v) := by
  refine ⟨by rw [hdt]; rfl, rfl, ?_⟩
  rw [ViewName.visible_iff_accessible]
  simp [Config.agent, hsp, Accessible, Agent.within, Agent.cta?]

/-! ### 9. Causal Block-Skip Equivalence on Imported `FA1MathCausalBoundary` -/

/-- Causal block-skip invariance: for every KV block `k ≥ causalLoopRange bx`, every key
`k * blockN + j` strictly exceeds query position `bx * blockM + i`, so `maskedScore = ⊥` and
`FA1MathCausalBoundary.{mPartial, lPartial, oPartial}` stay completely unchanged from
`causalLoopRange bx` up to `kvBlocks`. -/
theorem causal_block_skip_invariant (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D) :
    let Qblk := slice4DQRowsBoundary cfg.blockM q bz by_ bx.val
    let Ksl := sliceBH k bz by_
    let Vsl := sliceBH v bz by_
    let sc := defaultScale cfg.D
    ∀ (n : Nat), cfg.causalLoopRange bx ≤ n → n ≤ cfg.kvBlocks →
      (∀ i : Fin cfg.blockM,
        FA1MathCausalBoundary.mPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc n i =
          FA1MathCausalBoundary.mPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc
            (cfg.causalLoopRange bx) i) ∧
      (∀ i : Fin cfg.blockM,
        FA1MathCausalBoundary.lPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc n i =
          FA1MathCausalBoundary.lPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc
            (cfg.causalLoopRange bx) i) ∧
      (∀ idx : TileIndex [cfg.blockM, cfg.D],
        FA1MathCausalBoundary.oPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl Vsl sc n idx =
          FA1MathCausalBoundary.oPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl Vsl sc
            (cfg.causalLoopRange bx) idx) := by
  intro Qblk Ksl Vsl sc n hge hle
  induction n with
  | zero =>
    have := cfg.causalLoopRange_pos bx; omega
  | succ n ih =>
    by_cases hEq : n + 1 = cfg.causalLoopRange bx
    · rw [hEq]; exact ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl⟩
    · have hge' : cfg.causalLoopRange bx ≤ n := by omega
      have hlt : n < cfg.kvBlocks := Nat.lt_of_succ_le hle
      obtain ⟨ihM, ihL, ihO⟩ := ih hge' (Nat.le_of_succ_le hle)
      have hskip : (bx.val + 1) * cfg.blockM ≤ n * cfg.blockN :=
        cfg.skipped_kv_block_gt_query bx n hge' hlt
      have hmaskBot : ∀ (i : Fin cfg.blockM) (jLocal : Fin cfg.blockN),
          FA1MathCausalBoundary.maskedScore cfg.blockN n (bx.val * cfg.blockM) Qblk Ksl sc i jLocal = ⊥ := by
        intro i jLocal
        have hgt : bx.val * cfg.blockM + i.val < n * cfg.blockN + jLocal.val := by
          have : bx.val * cfg.blockM + i.val < (bx.val + 1) * cfg.blockM := by
            rw [Nat.add_mul, Nat.one_mul]; have := i.isLt; omega
          omega
        by_cases hltT : n * cfg.blockN + jLocal.val < cfg.T
        · exact FA1MathCausalBoundary.maskedScore_of_lt_of_not_le _ _ _ _ _ _ _ _ hltT (by omega)
        · exact FA1MathCausalBoundary.maskedScore_of_not_lt _ _ _ _ _ _ _ _ hltT
      have hMstep : ∀ i : Fin cfg.blockM,
          FA1MathCausalBoundary.mPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc (n + 1) i =
            FA1MathCausalBoundary.mPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc n i := by
        intro i
        rw [FA1MathCausalBoundary.mPartial_succ_of_lt _ _ _ _ _ _ _ hlt i]
        have hsup : ((Finset.univ : Finset (Fin cfg.blockN)).sup fun jLocal =>
            FA1MathCausalBoundary.maskedScore cfg.blockN n (bx.val * cfg.blockM) Qblk Ksl sc i jLocal) = ⊥ := by
          simp [hmaskBot]
        rw [hsup]
        exact max_eq_left bot_le
      have hAlpha1 : ∀ i : Fin cfg.blockM,
          FA1MathCausalBoundary.alphaPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc n i = 1 := by
        intro i
        unfold FA1MathCausalBoundary.alphaPartial
        rw [hMstep i]
        have hpos : 0 < n := lt_of_lt_of_le (cfg.causalLoopRange_pos bx) hge'
        obtain ⟨n', rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.pos_iff_ne_zero.mp hpos)
        have hne := FA1MathCausalBoundary.mPartial_succ_ne_bot cfg.hBN cfg.hT
          (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc n' (Nat.le_of_succ_le hle) i
        obtain ⟨r, hr⟩ := WithBot.ne_bot_iff_exists.mp hne
        rw [← hr]
        simp [Triton.WithBot.realSub, Triton.WithBot.realExp]
      refine ⟨fun i => (hMstep i).trans (ihM i), fun i => ?_, fun idx => ?_⟩
      · rw [FA1MathCausalBoundary.lPartial_succ_of_lt _ _ _ _ _ _ _ hlt i]
        dsimp only
        rw [hAlpha1 i, one_mul]
        have hsum0 : (Finset.univ : Finset (Fin cfg.blockN)).sum (fun jLocal =>
            (Triton.WithBot.realExp (Triton.WithBot.realSub
              (FA1MathCausalBoundary.maskedScore cfg.blockN n (bx.val * cfg.blockM) Qblk Ksl sc i jLocal)
              (FA1MathCausalBoundary.mPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc (n + 1) i))).unbotD 0) = 0 := by
          apply Finset.sum_eq_zero
          intro jLocal _
          rw [hmaskBot i jLocal, FA1MathCausalBoundary.realExp_realSub_bot_unbotD]
        rw [hsum0, add_zero]
        exact ihL i
      · rw [FA1MathCausalBoundary.oPartial_succ_of_lt _ _ _ _ _ _ _ _ hlt idx]
        dsimp only
        rw [hAlpha1 idx.1, one_mul]
        rw [Finset.sum_eq_zero fun jLocal _ => by
          cases hbi : FA1MathBoundary.blockIndex? cfg.T cfg.blockN n jLocal with
          | none => rfl
          | some j =>
            simp only
            rw [hmaskBot idx.1 jLocal, FA1MathCausalBoundary.realExp_realSub_bot_unbotD, zero_mul, ite_self]]
        rw [add_zero]
        exact ihO idx

/-! ### 10. Unified Loop Invariant Connecting A5.2/A5.3/A5.5 Steps to Imported FA1 Lemmas -/

/-- State invariant after `n` KV-block iterations (`n ≤ cfg.kvBlocks`) for CTA `(bz, by_, bx)`.
Unifies both `isCausal = true` (`FA1MathCausalBoundary`) and `isCausal = false` (`FA1MathBoundary`). -/
structure LoopInv (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D)
    (σ₀ σ : DistState) (n : Nat) : Prop where
  globalFrame : ∀ p : Addr, (∀ sp, p.space = .global sp → σ.cell p = σ₀.cell p)
  qSharedLoaded : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
    bx.val * cfg.blockM + i.val < cfg.T →
    σ.cell ((cfg.qShared bz by_ bx).addrAt [i.val, d.val]) =
      floatCell .fp16 (some (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val (i, d, PUnit.unit)))
  scoresMaxEq : ∀ (i : Fin cfg.blockM),
    bx.val * cfg.blockM + i.val < cfg.T →
    ∃ mv : WithBot ℝ,
      σ.cell ((cfg.scoresMax bz by_ bx).addrAt [i.val]) = floatCell .fp32 mv ∧
      scaleWithBot (defaultScale cfg.D) mv =
        if isCausal then
          FA1MathCausalBoundary.mPartial cfg.blockN (bx.val * cfg.blockM)
            (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) cfg.kvBlocks
            (sliceBH k bz by_) (defaultScale cfg.D) n i
        else
          FA1MathBoundary.mPartial cfg.blockN
            (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) cfg.kvBlocks
            (sliceBH k bz by_) (defaultScale cfg.D) n i
  logsumEq : ∀ (i : Fin cfg.blockM),
    bx.val * cfg.blockM + i.val < cfg.T →
    σ.cell ((cfg.logsum bz by_ bx).addrAt [i.val]) =
      floatCell .fp32 (some (
        if isCausal then
          FA1MathCausalBoundary.lPartial cfg.blockN (bx.val * cfg.blockM)
            (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) cfg.kvBlocks
            (sliceBH k bz by_) (defaultScale cfg.D) n i
        else
          FA1MathBoundary.lPartial cfg.blockN
            (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) cfg.kvBlocks
            (sliceBH k bz by_) (defaultScale cfg.D) n i))
  accOEq : ∀ (i : Fin cfg.blockM) (d : Fin cfg.D),
    bx.val * cfg.blockM + i.val < cfg.T →
    σ.cell ((cfg.accO bz by_ bx).addrAt [i.val, d.val]) =
      floatCell .fp32 (some (
        if isCausal then
          FA1MathCausalBoundary.oPartial cfg.blockN (bx.val * cfg.blockM)
            (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) cfg.kvBlocks
            (sliceBH k bz by_) (sliceBH v bz by_) (defaultScale cfg.D) n (i, d, PUnit.unit)
        else
          FA1MathBoundary.oPartial cfg.blockN
            (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) cfg.kvBlocks
            (sliceBH k bz by_) (sliceBH v bz by_) (defaultScale cfg.D) n (i, d, PUnit.unit)))

/-- Pre-loop execution establishes `LoopInv ... 0`. -/
private theorem preLoop_establishes_inv (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D) (σ₀ : DistState)
    (hin : InputsLoaded cfg σ₀ q k v) :
    ∃ σ1, runContracts (preLoopContracts cfg bz by_ bx) σ₀ = some σ1 ∧
      LoopInv cfg isCausal bz by_ bx q k v σ₀ σ1 0 := by
  let ag := cfg.agent bz by_ bx
  let c1 := copyContract .triv ag (cfg.qTile bz by_ bx) (cfg.qShared bz by_ bx)
  let c2 := fillContract ag (cfg.accO bz by_ bx) (floatCell .fp32 (some 0))
  let c3 := fillContract ag (cfg.logsum bz by_ bx) (floatCell .fp32 (some 0))
  let c4 := fillContract ag (cfg.scoresMax bz by_ bx) (floatCell .fp32 ⊥)
  have h1ok : copyAdmits ag (cfg.qTile bz by_ bx) (cfg.qShared bz by_ bx) = true :=
    copyAdmits_dense2D (cfg.cta bz by_ bx) _ _ cfg.blockM cfg.D rfl (by simp [copySpace, Config.qShared, dense2D])
      rfl rfl rfl (Or.inl (by intro h; cases h))
  have h1 : c1.run σ₀ = some (c1.effect σ₀) := Contract.run_eq_some_of_pre _ h1ok
  set σ1 := c1.effect σ₀
  have h2 : c2.run σ1 = some (c2.effect σ1) :=
    Contract.run_eq_some_of_pre _ (fillOk_frag cfg bz by_ bx _ rfl rfl (some 0))
  set σ2 := c2.effect σ1
  have h3 : c3.run σ2 = some (c3.effect σ2) :=
    Contract.run_eq_some_of_pre _ (fillOk_frag cfg bz by_ bx _ rfl rfl (some 0))
  set σ3 := c3.effect σ2
  have h4 : c4.run σ3 = some (c4.effect σ3) :=
    Contract.run_eq_some_of_pre _ (fillOk_frag cfg bz by_ bx _ rfl rfl ⊥)
  set σ4 := c4.effect σ3
  refine ⟨σ4, by simp [preLoopContracts, runContracts, c1, c2, c3, c4, ag, h1, h2, h3, h4, σ1, σ2, σ3, σ4], ?_⟩
  constructor
  · intro p r hsp
    have f4 := fillContract_frame_of_ne ag _ _ h4 (Or.inl (by rw [hsp]; intro h; cases h))
    have f3 := fillContract_frame_of_ne ag _ _ h3 (Or.inl (by rw [hsp]; intro h; cases h))
    have f2 := fillContract_frame_of_ne ag _ _ h2 (Or.inl (by rw [hsp]; intro h; cases h))
    have f1 := copyContract_frame_of_ne .triv ag _ _ h1 (Or.inl (by rw [hsp]; intro h; cases h))
    rw [f4, f3, f2, f1]
  · intro i d hrow
    step_frame h4
    step_frame h3
    step_frame h2
    have hrd := copyContract_read_store .triv ag (sf := .fp16) (df := .fp16) rfl rfl rfl h1
      (dense2D_select _ _ _ _ _ _ _ _ i.isLt d.isLt)
      (dense2D_select _ _ _ _ _ _ _ _ i.isLt d.isLt)
    change σ1.cell ((cfg.qShared bz by_ bx).addrAt [i.val, d.val]) =
      floatCell .fp16 (some (RoundingModel.triv.round .fp16
        (WithBot.unbotD 0 (readFloat .fp16 (σ₀.cell ((cfg.qTile bz by_ bx).addrAt [i.val, d.val])))))) at hrd
    rw [hrd, cfg.qTile_addrAt_eq bz by_ bx i.val d.val]
    have hphys : bx.val * cfg.blockM + i.val < cfg.qPhys := by
      unfold Config.qPhys
      have hmul : (bx.val + 1) * cfg.blockM ≤ cfg.qBlocks * cfg.blockM :=
        Nat.mul_le_mul_right cfg.blockM bx.isLt
      rw [Nat.add_mul, Nat.one_mul] at hmul; omega
    obtain ⟨x, hxcell, hxeq⟩ := hin.qLoaded bz by_ (bx.val * cfg.blockM + i.val) d hphys
    rw [hxcell, hxeq hrow, readFloat_floatCell, unbotD_some, RoundingModel.triv_round,
      slice4DQRowsBoundary_of_lt cfg.blockM q bz by_ bx.val i d hrow]
    rfl
  · intro i _
    refine ⟨⊥, ?_, by split_ifs <;> rfl⟩
    have hmem : (cfg.scoresMax bz by_ bx).addrAt [i.val] ∈ (cfg.scoresMax bz by_ bx).cells :=
      Expr.mem_cells.2 (List.mem_map.2 ⟨[i.val], Expr.mem_indices.2 (by simp [Config.scoresMax, dense1D, Expr.Region.extents, Expr.inBounds, i.isLt]), rfl⟩)
    exact fillContract_read ag h4 hmem
  · intro i _
    step_frame h4
    have hmem : (cfg.logsum bz by_ bx).addrAt [i.val] ∈ (cfg.logsum bz by_ bx).cells :=
      Expr.mem_cells.2 (List.mem_map.2 ⟨[i.val], Expr.mem_indices.2 (by simp [Config.logsum, dense1D, Expr.Region.extents, Expr.inBounds, i.isLt]), rfl⟩)
    have hrd := fillContract_read ag h3 hmem
    simpa [FA1MathCausalBoundary.lPartial, FA1MathBoundary.lPartial] using hrd
  · intro i d _
    step_frame h4
    step_frame h3
    have hmem : (cfg.accO bz by_ bx).addrAt [i.val, d.val] ∈ (cfg.accO bz by_ bx).cells :=
      Expr.mem_cells.2 (List.mem_map.2 ⟨[i.val, d.val], Expr.mem_indices.2 (by simp [Config.accO, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt]), rfl⟩)
    have hrd := fillContract_read ag h2 hmem
    simpa [FA1MathCausalBoundary.oPartial, FA1MathBoundary.oPartial] using hrd

/-- One KV-block iteration (`kvBlockContracts`) preserves `LoopInv` from `k` to `k + 1`! -/
private theorem kvBlock_preserves_inv (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D) (σ₀ σ : DistState)
    (hin : InputsLoaded cfg σ₀ q k v)
    (kBlk : Fin cfg.kvBlocks)
    (hinv : LoopInv cfg isCausal bz by_ bx q k v σ₀ σ kBlk.val) :
    ∃ σ', runContracts (kvBlockContracts cfg isCausal bz by_ bx kBlk) σ = some σ' ∧
      LoopInv cfg isCausal bz by_ bx q k v σ₀ σ' (kBlk.val + 1) := by
  let ag := cfg.agent bz by_ bx
  let cta := cfg.cta bz by_ bx
  let Qblk := slice4DQRowsBoundary cfg.blockM q bz by_ bx.val
  let Ksl := sliceBH k bz by_
  let Vsl := sliceBH v bz by_
  let sc := defaultScale cfg.D
  have hscNonneg : 0 ≤ sc := le_of_lt (defaultScale_pos cfg.hD)
  -- Step 1: T.copy(K_tile → K_shared) [A5.2]
  let c1 := copyContract .triv ag (cfg.kTile bz by_ kBlk) (cfg.kShared bz by_ bx)
  have h1 : c1.run σ = some (c1.effect σ) := Contract.run_eq_some_of_pre _
    (copyAdmits_dense2D cta _ _ cfg.blockN cfg.D rfl (by simp [copySpace, Config.kShared, dense2D, cta])
      rfl rfl rfl (Or.inl (by intro h; cases h)))
  set σ1 := c1.effect σ
  -- Step 2: maskScoresContract (acc_s := 0 or ⊥) [A5.5 writeContract]
  let c2 := maskScoresContract cfg isCausal bz by_ bx kBlk
  have h2 : c2.run σ1 = some (c2.effect σ1) := frag2DWriteContract_ok cfg bz by_ bx "acc_s" _ _ _ _ σ1
  set σ2 := c2.effect σ1
  -- Step 3: T.gemm(Q_shared, K_shared, acc_s, transpose_B=True) [A5.3]
  let c3 := gemmContract supportConservative ag
    (cfg.qShared bz by_ bx) (cfg.kShared bz by_ bx) (cfg.accS bz by_ bx)
    [cfg.blockM, cfg.D] [cfg.blockN, cfg.D] [cfg.blockM, cfg.blockN] false true false
  have h3 : c3.run σ2 = some (c3.effect σ2) := Contract.run_eq_some_of_pre _ (gemmAdmits_qk cfg bz by_ bx)
  set σ3 := c3.effect σ2
  -- Step 4: T.copy(scores_max → scores_max_prev) [A5.2]
  let c4 := copyContract .triv ag (cfg.scoresMax bz by_ bx) (cfg.scoresMaxPrev bz by_ bx)
  have h4 : c4.run σ3 = some (c4.effect σ3) := Contract.run_eq_some_of_pre _
    (copyAdmits_dense1D cta "scores_max" "scores_max_prev" cfg.blockM .fp32 (by decide))
  set σ4 := c4.effect σ3
  -- Step 5: T.fill(scores_max, -inf) [A5.5]
  let c5 := fillContract ag (cfg.scoresMax bz by_ bx) (floatCell .fp32 ⊥)
  have h5 : c5.run σ4 = some (c5.effect σ4) :=
    Contract.run_eq_some_of_pre _ (fillOk_frag cfg bz by_ bx _ rfl rfl ⊥)
  set σ5 := c5.effect σ4
  -- Step 6: reduceMaxWithBotContract (acc_s → scores_max) [A5.5 writeContract]
  let c6 := reduceMaxWithBotContract ag (cfg.accS bz by_ bx) (cfg.scoresMax bz by_ bx)
  have h6 : c6.run σ5 = some (c6.effect σ5) :=
    Contract.run_eq_some_of_pre _ (reduceOk_row cfg bz by_ bx "scores_max")
  set σ6 := c6.effect σ5
  -- Step 7: mergeMaxContract (scores_max := max scores_max scores_max_prev)
  let c7 := mergeMaxContract cfg bz by_ bx
  have h7 : c7.run σ6 = some (c7.effect σ6) := frag1DWriteContract_ok cfg bz by_ bx "scores_max" _ _ σ6
  set σ7 := c7.effect σ6
  -- Step 8: scoresScaleContract
  let c8 := scoresScaleContract cfg bz by_ bx
  have h8 : c8.run σ7 = some (c8.effect σ7) := frag1DWriteContract_ok cfg bz by_ bx "scores_scale" _ _ σ7
  set σ8 := c8.effect σ7
  -- Step 9: expScoresContract
  let c9 := expScoresContract cfg bz by_ bx
  have h9 : c9.run σ8 = some (c9.effect σ8) := frag2DWriteContract_ok cfg bz by_ bx "acc_s" _ _ _ _ σ8
  set σ9 := c9.effect σ8
  -- Step 10: T.reduce_sum(acc_s, scores_sum, dim=1) [A5.5 signed reduceContract .sum]
  let c10 := reduceContract .sum ag (cfg.accS bz by_ bx) (cfg.scoresSum bz by_ bx) 1 true
  have h10 : c10.run σ9 = some (c10.effect σ9) :=
    Contract.run_eq_some_of_pre _ (reduceOk_row cfg bz by_ bx "scores_sum")
  set σ10 := c10.effect σ9
  -- Step 11: logsumUpdateContract
  let c11 := logsumUpdateContract cfg bz by_ bx
  have h11 : c11.run σ10 = some (c11.effect σ10) := frag1DWriteContract_ok cfg bz by_ bx "logsum" _ _ σ10
  set σ11 := c11.effect σ10
  -- Step 12: T.copy(acc_s → acc_s_cast) [A5.2 copyContract_read_cast]
  let c12 := copyContract .triv ag (cfg.accS bz by_ bx) (cfg.accSCast bz by_ bx)
  have h12 : c12.run σ11 = some (c12.effect σ11) := Contract.run_eq_some_of_pre _
    (copyAdmits_dense2D cta _ _ cfg.blockM cfg.blockN
      (by simp [copySpace, Config.accS, dense2D, cta]) (by simp [copySpace, Config.accSCast, dense2D, cta])
      rfl rfl rfl (Or.inr (by simp [Config.accS, Config.accSCast, dense2D])))
  set σ12 := c12.effect σ11
  -- Step 13: rescaleOContract
  let c13 := rescaleOContract cfg bz by_ bx
  have h13 : c13.run σ12 = some (c13.effect σ12) := frag2DWriteContract_ok cfg bz by_ bx "acc_o" _ _ _ _ σ12
  set σ13 := c13.effect σ12
  -- Step 14: T.copy(V_tile → V_shared) [A5.2]
  let c14 := copyContract .triv ag (cfg.vTile bz by_ kBlk) (cfg.vShared bz by_ bx)
  have h14 : c14.run σ13 = some (c14.effect σ13) := Contract.run_eq_some_of_pre _
    (copyAdmits_dense2D cta _ _ cfg.blockN cfg.D rfl (by simp [copySpace, Config.vShared, dense2D, cta])
      rfl rfl rfl (Or.inl (by intro h; cases h)))
  set σ14 := c14.effect σ13
  -- Step 15: T.gemm(acc_s_cast, V_shared, acc_o) [A5.3]
  let c15 := gemmContract supportConservative ag
    (cfg.accSCast bz by_ bx) (cfg.vShared bz by_ bx) (cfg.accO bz by_ bx)
    [cfg.blockM, cfg.blockN] [cfg.blockN, cfg.D] [cfg.blockM, cfg.D] false false false
  have h15 : c15.run σ14 = some (c15.effect σ14) := Contract.run_eq_some_of_pre _ (gemmAdmits_pv cfg bz by_ bx)
  set σ15 := c15.effect σ14
  -- Global frame helper across all 15 steps (none writes to .global)
  have hGlobal : ∀ p : Addr, ∀ r, p.space = .global r → σ15.cell p = σ₀.cell p := by
    intro p r hsp
    have f15 := gemmContract_frame_of_ne _ _ _ _ _ _ _ _ _ _ _ h15 (Or.inl (by rw [hsp]; intro h; cases h))
    have f14 := copyContract_frame_of_ne _ _ _ _ h14 (Or.inl (by rw [hsp]; intro h; cases h))
    have f13 := frag2DWriteContract_frame _ _ _ _ _ _ _ _ _ h13 (Or.inl (by rw [hsp]; intro h; cases h))
    have f12 := copyContract_frame_of_ne _ _ _ _ h12 (Or.inl (by rw [hsp]; intro h; cases h))
    have f11 := frag1DWriteContract_frame _ _ _ _ _ _ _ h11 (Or.inl (by rw [hsp]; intro h; cases h))
    have f10 := reduceContract_frame_of_ne _ _ _ _ _ _ h10 (Or.inl (by rw [hsp]; intro h; cases h))
    have f9 := frag2DWriteContract_frame _ _ _ _ _ _ _ _ _ h9 (Or.inl (by rw [hsp]; intro h; cases h))
    have f8 := frag1DWriteContract_frame _ _ _ _ _ _ _ h8 (Or.inl (by rw [hsp]; intro h; cases h))
    have f7 := frag1DWriteContract_frame _ _ _ _ _ _ _ h7 (Or.inl (by rw [hsp]; intro h; cases h))
    have f6 := reduceMaxWithBotContract_frame_of_ne _ _ _ h6 (Or.inl (by rw [hsp]; intro h; cases h))
    have f5 := fillContract_frame_of_ne _ _ _ h5 (Or.inl (by rw [hsp]; intro h; cases h))
    have f4 := copyContract_frame_of_ne _ _ _ _ h4 (Or.inl (by rw [hsp]; intro h; cases h))
    have f3 := gemmContract_frame_of_ne _ _ _ _ _ _ _ _ _ _ _ h3 (Or.inl (by rw [hsp]; intro h; cases h))
    have f2 := frag2DWriteContract_frame _ _ _ _ _ _ _ _ _ h2 (Or.inl (by rw [hsp]; intro h; cases h))
    have f1 := copyContract_frame_of_ne _ _ _ _ h1 (Or.inl (by rw [hsp]; intro h; cases h))
    rw [f15, f14, f13, f12, f11, f10, f9, f8, f7, f6, f5, f4, f3, f2, f1, hinv.globalFrame p r hsp]
  -- Global frame at σ13 (needed for V_tile read at step 14)
  have hGlobal13 : ∀ p : Addr, ∀ r, p.space = .global r → σ13.cell p = σ₀.cell p := by
    intro p r hsp
    have f13 := frag2DWriteContract_frame _ _ _ _ _ _ _ _ _ h13 (Or.inl (by rw [hsp]; intro h; cases h))
    have f12 := copyContract_frame_of_ne _ _ _ _ h12 (Or.inl (by rw [hsp]; intro h; cases h))
    have f11 := frag1DWriteContract_frame _ _ _ _ _ _ _ h11 (Or.inl (by rw [hsp]; intro h; cases h))
    have f10 := reduceContract_frame_of_ne _ _ _ _ _ _ h10 (Or.inl (by rw [hsp]; intro h; cases h))
    have f9 := frag2DWriteContract_frame _ _ _ _ _ _ _ _ _ h9 (Or.inl (by rw [hsp]; intro h; cases h))
    have f8 := frag1DWriteContract_frame _ _ _ _ _ _ _ h8 (Or.inl (by rw [hsp]; intro h; cases h))
    have f7 := frag1DWriteContract_frame _ _ _ _ _ _ _ h7 (Or.inl (by rw [hsp]; intro h; cases h))
    have f6 := reduceMaxWithBotContract_frame_of_ne _ _ _ h6 (Or.inl (by rw [hsp]; intro h; cases h))
    have f5 := fillContract_frame_of_ne _ _ _ h5 (Or.inl (by rw [hsp]; intro h; cases h))
    have f4 := copyContract_frame_of_ne _ _ _ _ h4 (Or.inl (by rw [hsp]; intro h; cases h))
    have f3 := gemmContract_frame_of_ne _ _ _ _ _ _ _ _ _ _ _ h3 (Or.inl (by rw [hsp]; intro h; cases h))
    have f2 := frag2DWriteContract_frame _ _ _ _ _ _ _ _ _ h2 (Or.inl (by rw [hsp]; intro h; cases h))
    have f1 := copyContract_frame_of_ne _ _ _ _ h1 (Or.inl (by rw [hsp]; intro h; cases h))
    rw [f13, f12, f11, f10, f9, f8, f7, f6, f5, f4, f3, f2, f1, hinv.globalFrame p r hsp]
  -- Helper: K_shared values at σ2
  have hK2 : ∀ (j : Fin cfg.blockN) (d : Fin cfg.D),
      ∃ x : ℝ, σ2.cell ((cfg.kShared bz by_ bx).addrAt [j.val, d.val]) = floatCell .fp16 (some x) ∧
        (∀ hlt : kBlk.val * cfg.blockN + j.val < cfg.T, x = Ksl (⟨kBlk.val * cfg.blockN + j.val, hlt⟩, d, PUnit.unit)) := by
    intro j d
    step_frame h2
    have hrd := copyContract_read_store .triv ag (sf := .fp16) (df := .fp16) rfl rfl rfl h1
      (dense2D_select _ _ _ _ _ _ _ _ j.isLt d.isLt)
      (dense2D_select _ _ _ _ _ _ _ _ j.isLt d.isLt)
    change σ1.cell ((cfg.kShared bz by_ bx).addrAt [j.val, d.val]) =
      floatCell .fp16 (some (RoundingModel.triv.round .fp16
        (WithBot.unbotD 0 (readFloat .fp16 (σ.cell ((cfg.kTile bz by_ kBlk).addrAt [j.val, d.val])))))) at hrd
    rw [hrd, cfg.kTile_addrAt_eq bz by_ kBlk j.val d.val, hinv.globalFrame _ 0 rfl]
    have hphys : kBlk.val * cfg.blockN + j.val < cfg.kvPhys := by
      unfold Config.kvPhys
      have hmul : (kBlk.val + 1) * cfg.blockN ≤ cfg.kvBlocks * cfg.blockN :=
        Nat.mul_le_mul_right cfg.blockN kBlk.isLt
      rw [Nat.add_mul, Nat.one_mul] at hmul; omega
    obtain ⟨x, hxcell, hxeq⟩ := hin.kLoaded bz by_ (kBlk.val * cfg.blockN + j.val) d hphys
    refine ⟨x, ?_, fun hlt => hxeq hlt⟩
    rw [hxcell, readFloat_floatCell, unbotD_some, RoundingModel.triv_round]; rfl
  -- Helper: V_shared values at σ14
  have hV14 : ∀ (j : Fin cfg.blockN) (d : Fin cfg.D),
      ∃ x : ℝ, σ14.cell ((cfg.vShared bz by_ bx).addrAt [j.val, d.val]) = floatCell .fp16 (some x) ∧
        (∀ hlt : kBlk.val * cfg.blockN + j.val < cfg.T, x = Vsl (⟨kBlk.val * cfg.blockN + j.val, hlt⟩, d, PUnit.unit)) := by
    intro j d
    have hrd := copyContract_read_store .triv ag (sf := .fp16) (df := .fp16) rfl rfl rfl h14
      (dense2D_select _ _ _ _ _ _ _ _ j.isLt d.isLt)
      (dense2D_select _ _ _ _ _ _ _ _ j.isLt d.isLt)
    change σ14.cell ((cfg.vShared bz by_ bx).addrAt [j.val, d.val]) =
      floatCell .fp16 (some (RoundingModel.triv.round .fp16
        (WithBot.unbotD 0 (readFloat .fp16 (σ13.cell ((cfg.vTile bz by_ kBlk).addrAt [j.val, d.val])))))) at hrd
    rw [hrd, cfg.vTile_addrAt_eq bz by_ kBlk j.val d.val, hGlobal13 _ 0 rfl]
    have hphys : kBlk.val * cfg.blockN + j.val < cfg.kvPhys := by
      unfold Config.kvPhys
      have hmul : (kBlk.val + 1) * cfg.blockN ≤ cfg.kvBlocks * cfg.blockN :=
        Nat.mul_le_mul_right cfg.blockN kBlk.isLt
      rw [Nat.add_mul, Nat.one_mul] at hmul; omega
    obtain ⟨x, hxcell, hxeq⟩ := hin.vLoaded bz by_ (kBlk.val * cfg.blockN + j.val) d hphys
    refine ⟨x, ?_, fun hlt => hxeq hlt⟩
    rw [hxcell, readFloat_floatCell, unbotD_some, RoundingModel.triv_round]; rfl
  -- Helper: unscaled masked score per (i, j)
  let rawScore (i : Fin cfg.blockM) (j : Fin cfg.blockN) : WithBot ℝ :=
    match FA1MathBoundary.blockIndex? cfg.T cfg.blockN kBlk.val j with
    | some jIdx =>
      if isCausal then
        if jIdx.val ≤ bx.val * cfg.blockM + i.val then
          some (Finset.univ.sum fun d : Fin cfg.D => Qblk (i, d, PUnit.unit) * Ksl (jIdx, d, PUnit.unit))
        else ⊥
      else
        some (Finset.univ.sum fun d : Fin cfg.D => Qblk (i, d, PUnit.unit) * Ksl (jIdx, d, PUnit.unit))
    | none => ⊥
  have hrawScale : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      scaleWithBot sc (rawScore i j) =
        if isCausal then
          FA1MathCausalBoundary.maskedScore cfg.blockN kBlk.val (bx.val * cfg.blockM) Qblk Ksl sc i j
        else
          FA1MathBoundary.maskedScore cfg.blockN kBlk.val Qblk Ksl sc i j := by
    intro i j
    dsimp only [rawScore]
    cases hbi : FA1MathBoundary.blockIndex? cfg.T cfg.blockN kBlk.val j with
    | none =>
      cases isCausal <;> simp [FA1MathCausalBoundary.maskedScore, FA1MathBoundary.maskedScore, hbi]
    | some jIdx =>
      cases isCausal with
      | «false» =>
        simp only [Bool.false_eq_true, ↓reduceIte, FA1MathBoundary.maskedScore, hbi,
          Triton.StreamingAccumulator.scaledScore, scaleWithBot_some]
        rfl
      | «true» =>
        by_cases hle : jIdx.val ≤ bx.val * cfg.blockM + i.val
        · simp only [↓reduceIte, FA1MathCausalBoundary.maskedScore, hbi, hle,
            Triton.StreamingAccumulator.scaledScore, scaleWithBot_some]
          rfl
        · simp [FA1MathCausalBoundary.maskedScore, hbi, hle]
  -- Helper: acc_s at σ3 (after QK GEMM) equals floatCell .fp32 (rawScore i j) for in-bounds rows i!
  have hAccS3 : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      bx.val * cfg.blockM + i.val < cfg.T →
      σ3.cell ((cfg.accS bz by_ bx).addrAt [i.val, j.val]) = floatCell .fp32 (rawScore i j) := by
    intro i j hrow
    have hdim : gemmDims? (cfg.qShared bz by_ bx) (cfg.kShared bz by_ bx) (cfg.accS bz by_ bx)
        false true = some (cfg.blockM, cfg.blockN, cfg.D) := gemmDims?_eq_some.2 ⟨rfl, rfl, rfl⟩
    have hgr := gemmContract_read h3 hdim i.isLt j.isLt
    rw [hgr]
    have hinit : σ2.cell ((cfg.accS bz by_ bx).addrAt [i.val, j.val]) =
        floatCell .fp32 (if (if isCausal then kBlk.val * cfg.blockN + j.val ≤ bx.val * cfg.blockM + i.val
          else kBlk.val * cfg.blockN + j.val < cfg.T) then some 0 else ⊥) := by
      have hp : (cfg.accS bz by_ bx).addrAt [i.val, j.val] =
          (cfg.accS bz by_ bx).pointAddr [i.val, j.val] := by
        simp [Config.accS, addrAt_dense2D, pointAddr_dense2D]
      rw [hp]
      exact frag2DWriteContract_read cfg bz by_ bx "acc_s" cfg.blockM cfg.blockN _ _ h2 i.isLt j.isLt
    have hQ2 : ∀ (d : Nat) (hd : d < cfg.D),
        realValue (σ2.cell (gemmA (cfg.qShared bz by_ bx) false i.val d)) =
          some (Qblk (i, ⟨d, hd⟩, PUnit.unit)) := by
      intro d hd
      simp only [gemmA, Bool.false_eq_true, ↓reduceIte]
      step_frame h2
      step_frame h1
      rw [hinv.qSharedLoaded i ⟨d, hd⟩ hrow]
      rfl
    have hK2f : ∀ d : Nat, ∃ x : ℝ, ∀ (hd : d < cfg.D),
        realValue (σ2.cell (gemmB (cfg.kShared bz by_ bx) true d j.val)) = some x ∧
        (∀ hlt : kBlk.val * cfg.blockN + j.val < cfg.T, x = Ksl (⟨kBlk.val * cfg.blockN + j.val, hlt⟩, ⟨d, hd⟩, PUnit.unit)) := by
      intro d
      by_cases hd : d < cfg.D
      · obtain ⟨x, hxcell, hxeq⟩ := hK2 j ⟨d, hd⟩
        refine ⟨x, fun _ => ⟨?_, hxeq⟩⟩
        simp only [gemmB, ↓reduceIte]; rw [hxcell]; rfl
      · exact ⟨0, fun h => (hd h).elim⟩
    choose kVec hkVec using hK2f
    have hdot := gemmDot_eq_some_sum (cfg.qShared bz by_ bx) (cfg.kShared bz by_ bx) false true
      cfg.D i.val j.val σ2 (fun d => if hd : d < cfg.D then Qblk (i, ⟨d, hd⟩, PUnit.unit) else 0) kVec
      (fun d hd => by dsimp only; rw [dif_pos hd]; exact hQ2 d hd)
      (fun d hd => (hkVec d hd).1)
    rw [hdot, hinit]
    simp only [Bool.false_eq_true, ↓reduceIte, Config.accS, dense2D, accumCell]
    dsimp only [rawScore]
    cases isCausal with
    | «true» =>
      by_cases hle : kBlk.val * cfg.blockN + j.val ≤ bx.val * cfg.blockM + i.val
      · have hltT : kBlk.val * cfg.blockN + j.val < cfg.T := lt_of_le_of_lt hle hrow
        rw [FA1MathBoundary.blockIndex?_of_lt cfg.T cfg.blockN kBlk.val j hltT]
        simp only [hle, ↓reduceIte, floatCell, realValue, FloatDType.ofWithBot, FloatDType.toTileDType]
        have hsum : (Finset.univ.sum fun d : Fin cfg.D =>
            (if hd : d.val < cfg.D then Qblk (i, ⟨d.val, hd⟩, PUnit.unit) else 0) * kVec d.val) =
            Finset.univ.sum fun d : Fin cfg.D =>
              Qblk (i, d, PUnit.unit) * Ksl (⟨kBlk.val * cfg.blockN + j.val, hltT⟩, d, PUnit.unit) := by
          apply Finset.sum_congr rfl
          intro d _
          rw [dif_pos d.isLt, (hkVec d.val d.isLt).2 hltT]
        rw [hsum]
        show MemCell.of .fp32 (some (0 + _)) = MemCell.of .fp32 (some _)
        rw [zero_add]
      · by_cases hltT : kBlk.val * cfg.blockN + j.val < cfg.T
        · rw [FA1MathBoundary.blockIndex?_of_lt cfg.T cfg.blockN kBlk.val j hltT]
          simp only [hle, ↓reduceIte]
          rfl
        · rw [FA1MathBoundary.blockIndex?_of_not_lt cfg.T cfg.blockN kBlk.val j hltT]
          simp only [hle, ↓reduceIte]
          rfl
    | «false» =>
      by_cases hltT : kBlk.val * cfg.blockN + j.val < cfg.T
      · rw [FA1MathBoundary.blockIndex?_of_lt cfg.T cfg.blockN kBlk.val j hltT]
        simp only [hltT, floatCell, realValue, FloatDType.ofWithBot, FloatDType.toTileDType]
        have hsum : (Finset.univ.sum fun d : Fin cfg.D =>
            (if hd : d.val < cfg.D then Qblk (i, ⟨d.val, hd⟩, PUnit.unit) else 0) * kVec d.val) =
            Finset.univ.sum fun d : Fin cfg.D =>
              Qblk (i, d, PUnit.unit) * Ksl (⟨kBlk.val * cfg.blockN + j.val, hltT⟩, d, PUnit.unit) := by
          apply Finset.sum_congr rfl
          intro d _
          rw [dif_pos d.isLt, (hkVec d.val d.isLt).2 hltT]
        rw [hsum]
        show MemCell.of .fp32 (some (0 + _)) = MemCell.of .fp32 (some _)
        rw [zero_add]
      · rw [FA1MathBoundary.blockIndex?_of_not_lt cfg.T cfg.blockN kBlk.val j hltT]
        simp only [hltT]
        rfl
  -- Helper: scores_max_prev at σ6 equals old scores_max
  have hMaxPrev : ∀ (i : Fin cfg.blockM) (mv : WithBot ℝ),
      σ.cell ((cfg.scoresMax bz by_ bx).addrAt [i.val]) = floatCell .fp32 mv →
      σ6.cell ((cfg.scoresMaxPrev bz by_ bx).addrAt [i.val]) = floatCell .fp32 mv ∧
      σ7.cell ((cfg.scoresMaxPrev bz by_ bx).addrAt [i.val]) = floatCell .fp32 mv := by
    intro i mv hmv
    have hsm3 : σ3.cell ((cfg.scoresMax bz by_ bx).addrAt [i.val]) = floatCell .fp32 mv := by
      step_frame h3; step_frame h2; step_frame h1; exact hmv
    have hprev4 : σ4.cell ((cfg.scoresMaxPrev bz by_ bx).addrAt [i.val]) = floatCell .fp32 mv := by
      have hrd := copyContract_read .triv ag
        (src := cfg.scoresMax bz by_ bx) (dst := cfg.scoresMaxPrev bz by_ bx) rfl (Or.inl rfl) h4
        (dense1D_select _ _ _ _ _ _ i.isLt) (dense1D_select _ _ _ _ _ _ i.isLt)
        (by change (σ3.cell ((cfg.scoresMax bz by_ bx).addrAt [i.val])).1 = _; rw [hsm3]; rfl)
      change σ4.cell ((cfg.scoresMaxPrev bz by_ bx).addrAt [i.val]) =
        σ3.cell ((cfg.scoresMax bz by_ bx).addrAt [i.val]) at hrd
      rw [hrd, hsm3]
    exact ⟨by step_frame h6; step_frame h5; exact hprev4,
      by step_frame h7; step_frame h6; step_frame h5; exact hprev4⟩
  -- Helper: scores_max at σ7 (merged max) for each in-bounds row i
  let newMax (i : Fin cfg.blockM) (mvOld : WithBot ℝ) : WithBot ℝ :=
    max ((Finset.univ : Finset (Fin cfg.blockN)).sup fun j => rawScore i j) mvOld
  have hMax7 : ∀ (i : Fin cfg.blockM) (hrow : bx.val * cfg.blockM + i.val < cfg.T) (mvOld : WithBot ℝ),
      σ.cell ((cfg.scoresMax bz by_ bx).addrAt [i.val]) = floatCell .fp32 mvOld →
      σ7.cell ((cfg.scoresMax bz by_ bx).addrAt [i.val]) = floatCell .fp32 (newMax i mvOld) := by
    intro i hrow mvOld hmvOld
    have hp1 : (cfg.scoresMax bz by_ bx).addrAt [i.val] =
        (cfg.scoresMax bz by_ bx).pointAddr [i.val] := by
      simp [Config.scoresMax, addrAt_dense1D, pointAddr_dense1D]
    rw [hp1]
    have h7rd := frag1DWriteContract_read cfg bz by_ bx "scores_max" _ _ h7 i.isLt
    change σ7.cell ((cfg.scoresMax bz by_ bx).pointAddr [i.val]) = _ at h7rd
    rw [h7rd]
    -- Compute σ6 at scoresMax[i]
    have hsm6 : σ6.cell ((cfg.scoresMax bz by_ bx).pointAddr [i.val]) =
        floatCell .fp32 ((Finset.univ : Finset (Fin cfg.blockN)).sup fun j => rawScore i j) := by
      obtain ⟨hok6, hσ6⟩ := writeContract_run h6
      rw [hσ6]
      have ho : [i.val] ∈ Expr.indices (cfg.scoresMax bz by_ bx).extents :=
        Expr.mem_indices.2 (by simp [Config.scoresMax, dense1D, Expr.Region.extents, Expr.inBounds, i.isLt])
      have hmem : (cfg.scoresMax bz by_ bx).pointAddr [i.val] ∈ regionCells (cfg.scoresMax bz by_ bx) :=
        ⟨[i.val], ho, rfl⟩
      rw [overlay_cell_of_mem σ5 _ hmem, pointIndex?_pointAddr hok6.2.2.2.2.2.2.2.2.2 ho]
      dsimp only
      -- scores_max at σ5 is ⊥
      have hsm5 : σ5.cell ((cfg.scoresMax bz by_ bx).pointAddr [i.val]) = floatCell .fp32 ⊥ :=
        fillContract_read ag h5 (Expr.mem_cells.2 (List.mem_map.2 ⟨[i.val], ho, by
          simp [Config.scoresMax, addrAt_dense1D, pointAddr_dense1D]⟩))
      rw [hsm5, readFloat_floatCell, max_eq_right bot_le]
      -- reduceInputs at σ5 = rawScore i
      have hinp : reduceInputs (cfg.accS bz by_ bx) (cfg.scoresMax bz by_ bx) 1 σ5.cell [i.val] =
          (List.range cfg.blockN).map (fun j => if hj : j < cfg.blockN then rawScore i ⟨j, hj⟩ else ⊥) := by
        unfold reduceInputs
        apply List.map_congr_left
        intro j hj
        have hjlt := List.mem_range.1 hj
        have hj' : j < cfg.blockN := by simpa [Config.accS, dense2D, Expr.Region.extents] using hjlt
        rw [dif_pos hj']
        have hsrc : (cfg.accS bz by_ bx).pointAddr
            (reduceSrcIdx (cfg.accS bz by_ bx) (cfg.scoresMax bz by_ bx) 1 [i.val] j) =
            (cfg.accS bz by_ bx).addrAt [i.val, j] := by
          simp [Config.accS, Config.scoresMax, dense2D, dense1D, reduceSrcIdx,
            List.insertIdx, Expr.Region.pointAddr, Expr.Region.addrAt, Expr.offsetOf]
        rw [hsrc]
        step_frame h5
        step_frame h4
        rw [hAccS3 i ⟨j, hj'⟩ hrow]
        rfl
      rw [hinp, foldMaxWithBot_range]
      congr 1
      apply Finset.sup_congr rfl
      intro j _
      rw [dif_pos j.isLt]
    have hmp6 : σ6.cell ((cfg.scoresMaxPrev bz by_ bx).pointAddr [i.val]) = floatCell .fp32 mvOld := by
      have hp2 : (cfg.scoresMaxPrev bz by_ bx).pointAddr [i.val] =
          (cfg.scoresMaxPrev bz by_ bx).addrAt [i.val] := by
        simp [Config.scoresMaxPrev, addrAt_dense1D, pointAddr_dense1D]
      rw [hp2]; exact (hMaxPrev i mvOld hmvOld).1
    rw [hsm6, hmp6, readFloat_floatCell, readFloat_floatCell]
  -- Helper: scaleWithBot of newMax equals mPartial (k+1)
  have hNewMaxScale : ∀ (i : Fin cfg.blockM) (hrow : bx.val * cfg.blockM + i.val < cfg.T)
      (mvOld : WithBot ℝ),
      scaleWithBot sc mvOld =
        (if isCausal then
          FA1MathCausalBoundary.mPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc kBlk.val i
        else
          FA1MathBoundary.mPartial cfg.blockN Qblk cfg.kvBlocks Ksl sc kBlk.val i) →
      scaleWithBot sc (newMax i mvOld) =
        if isCausal then
          FA1MathCausalBoundary.mPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc (kBlk.val + 1) i
        else
          FA1MathBoundary.mPartial cfg.blockN Qblk cfg.kvBlocks Ksl sc (kBlk.val + 1) i := by
    intro i _ mvOld hmvScale
    dsimp only [newMax]
    rw [scaleWithBot_max hscNonneg, scaleWithBot_sup hscNonneg, hmvScale, max_comm]
    cases isCausal with
    | «true» =>
      rw [FA1MathCausalBoundary.mPartial_succ_of_lt _ _ _ _ _ _ _ kBlk.isLt i]
      congr 1
      apply Finset.sup_congr rfl
      intro j _
      simpa using hrawScale i j
    | «false» =>
      rw [FA1MathBoundary.mPartial_succ_of_lt _ _ _ _ _ _ kBlk.isLt i]
      congr 1
      apply Finset.sup_congr rfl
      intro j _
      simpa using hrawScale i j
  -- Helper: scores_scale at σ8 equals alphaPartial
  have hScale8 : ∀ (i : Fin cfg.blockM) (hrow : bx.val * cfg.blockM + i.val < cfg.T),
      σ8.cell ((cfg.scoresScale bz by_ bx).addrAt [i.val]) =
        floatCell .fp32 (some (
          if isCausal then
            FA1MathCausalBoundary.alphaPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc kBlk.val i
          else
            FA1MathBoundary.alphaPartial cfg.blockN Qblk cfg.kvBlocks Ksl sc kBlk.val i)) := by
    intro i hrow
    obtain ⟨mvOld, hmvCell, hmvScale⟩ := hinv.scoresMaxEq i hrow
    have hp : (cfg.scoresScale bz by_ bx).addrAt [i.val] =
        (cfg.scoresScale bz by_ bx).pointAddr [i.val] := by
      simp [Config.scoresScale, addrAt_dense1D, pointAddr_dense1D]
    rw [hp]
    have h8rd := frag1DWriteContract_read cfg bz by_ bx "scores_scale" _ _ h8 i.isLt
    change σ8.cell ((cfg.scoresScale bz by_ bx).pointAddr [i.val]) = _ at h8rd
    rw [h8rd]
    have hp1 : (cfg.scoresMaxPrev bz by_ bx).pointAddr [i.val] =
        (cfg.scoresMaxPrev bz by_ bx).addrAt [i.val] := by
      simp [Config.scoresMaxPrev, addrAt_dense1D, pointAddr_dense1D]
    have hp2 : (cfg.scoresMax bz by_ bx).pointAddr [i.val] =
        (cfg.scoresMax bz by_ bx).addrAt [i.val] := by
      simp [Config.scoresMax, addrAt_dense1D, pointAddr_dense1D]
    rw [hp1, hp2, (hMaxPrev i mvOld hmvCell).2, hMax7 i hrow mvOld hmvCell,
      readFloat_floatCell, readFloat_floatCell]
    unfold log2Scale
    dsimp only
    rw [exp2_scale_eq_exp sc mvOld (newMax i mvOld), hmvScale, hNewMaxScale i hrow mvOld hmvScale]
    cases isCausal with
    | «true» =>
      rw [FA1MathCausalBoundary.realExp_eq_some_unbotD]
      rfl
    | «false» =>
      rw [FA1MathBoundary.realExp_eq_some_unbotD]
      rfl
  -- Helper: acc_s at σ9 (after exp2) equals exact exp(maskedScore - mNew)
  let pWeight (i : Fin cfg.blockM) (j : Fin cfg.blockN) : ℝ :=
    if isCausal then
      (Triton.WithBot.realExp (Triton.WithBot.realSub
        (FA1MathCausalBoundary.maskedScore cfg.blockN kBlk.val (bx.val * cfg.blockM) Qblk Ksl sc i j)
        (FA1MathCausalBoundary.mPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc (kBlk.val + 1) i))).unbotD 0
    else
      (Triton.WithBot.realExp (Triton.WithBot.realSub
        (FA1MathBoundary.maskedScore cfg.blockN kBlk.val Qblk Ksl sc i j)
        (FA1MathBoundary.mPartial cfg.blockN Qblk cfg.kvBlocks Ksl sc (kBlk.val + 1) i))).unbotD 0
  have hAccS9 : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      bx.val * cfg.blockM + i.val < cfg.T →
      σ9.cell ((cfg.accS bz by_ bx).addrAt [i.val, j.val]) = floatCell .fp32 (some (pWeight i j)) := by
    intro i j hrow
    obtain ⟨mvOld, hmvCell, hmvScale⟩ := hinv.scoresMaxEq i hrow
    have hp : (cfg.accS bz by_ bx).addrAt [i.val, j.val] =
        (cfg.accS bz by_ bx).pointAddr [i.val, j.val] := by
      simp [Config.accS, addrAt_dense2D, pointAddr_dense2D]
    rw [hp]
    have h9rd := frag2DWriteContract_read cfg bz by_ bx "acc_s" cfg.blockM cfg.blockN _ _ h9 i.isLt j.isLt
    change σ9.cell ((cfg.accS bz by_ bx).pointAddr [i.val, j.val]) = _ at h9rd
    rw [h9rd]
    have hsm8 : σ8.cell ((cfg.scoresMax bz by_ bx).pointAddr [i.val]) =
        floatCell .fp32 (newMax i mvOld) := by
      step_frame h8
      have hp2 : (cfg.scoresMax bz by_ bx).pointAddr [i.val] =
          (cfg.scoresMax bz by_ bx).addrAt [i.val] := by
        simp [Config.scoresMax, addrAt_dense1D, pointAddr_dense1D]
      rw [hp2, hMax7 i hrow mvOld hmvCell]
    have haS8 : σ8.cell ((cfg.accS bz by_ bx).pointAddr [i.val, j.val]) =
        floatCell .fp32 (rawScore i j) := by
      step_frame h8; step_frame h7; step_frame h6; step_frame h5; step_frame h4
      rw [← hp, hAccS3 i j hrow]
    rw [hsm8, haS8, readFloat_floatCell, readFloat_floatCell]
    unfold log2Scale
    dsimp only
    rw [exp2_scale_eq_exp sc (rawScore i j) (newMax i mvOld), hrawScale i j,
      hNewMaxScale i hrow mvOld hmvScale]
    dsimp only [pWeight]
    cases isCausal with
    | «true» =>
      simp only [↓reduceIte]
      rw [FA1MathCausalBoundary.realExp_eq_some_unbotD]
      rfl
    | «false» =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      rw [FA1MathBoundary.realExp_eq_some_unbotD]
      rfl
  -- Helper: scores_sum at σ10 (from signed A5.5 reduceContract .sum)
  have hSum10 : ∀ (i : Fin cfg.blockM),
      bx.val * cfg.blockM + i.val < cfg.T →
      σ10.cell ((cfg.scoresSum bz by_ bx).pointAddr [i.val]) =
        floatCell .fp32 (some (Finset.univ.sum fun j : Fin cfg.blockN => pWeight i j)) := by
    intro i hrow
    have ho : [i.val] ∈ Expr.indices (cfg.scoresSum bz by_ bx).extents :=
      Expr.mem_indices.2 (by simp [Config.scoresSum, dense1D, Expr.Region.extents, Expr.inBounds, i.isLt])
    rw [reduceContract_read .sum ag h10 ho]
    unfold reduceValue
    have hfd : (floatDType? (cfg.scoresSum bz by_ bx).dtype).getD .real = .fp32 := rfl
    dsimp only
    rw [hfd]
    simp only [↓reduceIte]
    have hinp : reduceInputs (cfg.accS bz by_ bx) (cfg.scoresSum bz by_ bx) 1 σ9.cell [i.val] =
        (List.range cfg.blockN).map fun j =>
          some (if hj : j < cfg.blockN then pWeight i ⟨j, hj⟩ else 0) := by
      unfold reduceInputs
      apply List.map_congr_left
      intro j hj
      have hj' : j < cfg.blockN := by simpa [Config.accS, dense2D, Expr.Region.extents] using List.mem_range.1 hj
      rw [dif_pos hj']
      have hsrc : (cfg.accS bz by_ bx).pointAddr
          (reduceSrcIdx (cfg.accS bz by_ bx) (cfg.scoresSum bz by_ bx) 1 [i.val] j) =
          (cfg.accS bz by_ bx).addrAt [i.val, j] := by
        simp [Config.accS, Config.scoresSum, dense2D, dense1D, reduceSrcIdx,
          List.insertIdx, Expr.Region.pointAddr, Expr.Region.addrAt, Expr.offsetOf]
      rw [hsrc, hAccS9 i ⟨j, hj'⟩ hrow]
      rfl
    rw [hinp]
    congr 1
    exact (reduceKind_sum_fold_range cfg.hBN (fun j => if hj : j < cfg.blockN then pWeight i ⟨j, hj⟩ else 0)).trans
      (congrArg some (Finset.sum_congr rfl fun j _ => dif_pos j.isLt))
  -- Helper: acc_s_cast at σ12 (from signed A5.2 copyContract_read_cast!)
  have hCast12 : ∀ (i : Fin cfg.blockM) (j : Fin cfg.blockN),
      bx.val * cfg.blockM + i.val < cfg.T →
      σ12.cell ((cfg.accSCast bz by_ bx).addrAt [i.val, j.val]) =
        floatCell .fp16 (some (pWeight i j)) := by
    intro i j hrow
    have hrd := copyContract_read_cast .triv ag (sf := .fp32) (df := .fp16)
      rfl rfl (by simp [Config.accS, Config.accSCast, dense2D]) rfl h12
      (dense2D_select _ _ _ _ _ _ _ _ i.isLt j.isLt)
      (dense2D_select _ _ _ _ _ _ _ _ i.isLt j.isLt)
    change σ12.cell ((cfg.accSCast bz by_ bx).addrAt [i.val, j.val]) =
      floatCell .fp16 (RoundingModel.triv.roundW .fp16
        (readFloat .fp32 (σ11.cell ((cfg.accS bz by_ bx).addrAt [i.val, j.val])))) at hrd
    rw [hrd]
    step_frame h11
    step_frame h10
    rw [hAccS9 i j hrow, readFloat_floatCell, RoundingModel.triv_roundW]; rfl
  -- Now assemble the 15-step execution and LoopInv at kBlk + 1!
  refine ⟨σ15, ?_, ?_⟩
  · simp [kvBlockContracts, runContracts, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12,
      c13, c14, c15, ag, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15,
      σ1, σ2, σ3, σ4, σ5, σ6, σ7, σ8, σ9, σ10, σ11, σ12, σ13, σ14, σ15]
  · constructor
    · exact hGlobal
    · -- Q_shared preserved across all 15 steps
      intro i d hrow
      step_frame h15; step_frame h14; step_frame h13; step_frame h12; step_frame h11
      step_frame h10; step_frame h9; step_frame h8; step_frame h7; step_frame h6
      step_frame h5; step_frame h4; step_frame h3; step_frame h2; step_frame h1
      exact hinv.qSharedLoaded i d hrow
    · -- scores_max at σ15
      intro i hrow
      obtain ⟨mvOld, hmvCell, hmvScale⟩ := hinv.scoresMaxEq i hrow
      refine ⟨newMax i mvOld, ?_, hNewMaxScale i hrow mvOld hmvScale⟩
      step_frame h15; step_frame h14; step_frame h13; step_frame h12
      step_frame h11; step_frame h10; step_frame h9; step_frame h8
      exact hMax7 i hrow mvOld hmvCell
    · -- logsum at σ15
      intro i hrow
      step_frame h15; step_frame h14; step_frame h13; step_frame h12
      have hp : (cfg.logsum bz by_ bx).addrAt [i.val] =
          (cfg.logsum bz by_ bx).pointAddr [i.val] := by
        simp [Config.logsum, addrAt_dense1D, pointAddr_dense1D]
      rw [hp]
      have h11rd := frag1DWriteContract_read cfg bz by_ bx "logsum" _ _ h11 i.isLt
      change σ11.cell ((cfg.logsum bz by_ bx).pointAddr [i.val]) = _ at h11rd
      rw [h11rd]
      have hls10 : σ10.cell ((cfg.logsum bz by_ bx).pointAddr [i.val]) =
          σ.cell ((cfg.logsum bz by_ bx).addrAt [i.val]) := by
        step_frame h10; step_frame h9; step_frame h8; step_frame h7; step_frame h6
        step_frame h5; step_frame h4; step_frame h3; step_frame h2; step_frame h1
        rw [hp]
      have hsc10 : σ10.cell ((cfg.scoresScale bz by_ bx).pointAddr [i.val]) =
          σ8.cell ((cfg.scoresScale bz by_ bx).addrAt [i.val]) := by
        step_frame h10; step_frame h9
        have hp2 : (cfg.scoresScale bz by_ bx).pointAddr [i.val] =
            (cfg.scoresScale bz by_ bx).addrAt [i.val] := by
          simp [Config.scoresScale, addrAt_dense1D, pointAddr_dense1D]
        rw [hp2]
      rw [hls10, hsc10, hinv.logsumEq i hrow, hScale8 i hrow, hSum10 i hrow,
        readFloat_floatCell, readFloat_floatCell, readFloat_floatCell]
      cases isCausal with
      | «true» =>
        simp only [↓reduceIte]
        rw [FA1MathCausalBoundary.lPartial_succ_of_lt _ _ _ _ _ _ _ kBlk.isLt i]
        show floatCell .fp32 (some (_ * _ + _)) = floatCell .fp32 (some (_ * _ + _))
        congr 2
        dsimp only [Qblk, Ksl, sc, pWeight]
        simp only [↓reduceIte]
        rw [mul_comm]
      | «false» =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        rw [FA1MathBoundary.lPartial_succ_of_lt _ _ _ _ _ _ kBlk.isLt i]
        show floatCell .fp32 (some (_ * _ + _)) = floatCell .fp32 (some (_ * _ + _))
        congr 2
        dsimp only [Qblk, Ksl, sc, pWeight]
        simp only [Bool.false_eq_true, ↓reduceIte]
        rw [mul_comm]
    · -- acc_o at σ15 (rescaled + PV GEMM!)
      intro i d hrow
      have hdim : gemmDims? (cfg.accSCast bz by_ bx) (cfg.vShared bz by_ bx) (cfg.accO bz by_ bx)
          false false = some (cfg.blockM, cfg.D, cfg.blockN) := gemmDims?_eq_some.2 ⟨rfl, rfl, rfl⟩
      rw [gemmContract_read h15 hdim i.isLt d.isLt]
      -- acc_o at σ14 = acc_o_old * alpha
      have hO14 : σ14.cell ((cfg.accO bz by_ bx).addrAt [i.val, d.val]) =
          floatCell .fp32 (some (
            (if isCausal then
              FA1MathCausalBoundary.alphaPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl sc kBlk.val i *
                FA1MathCausalBoundary.oPartial cfg.blockN (bx.val * cfg.blockM) Qblk cfg.kvBlocks Ksl Vsl sc kBlk.val (i, d, PUnit.unit)
            else
              FA1MathBoundary.alphaPartial cfg.blockN Qblk cfg.kvBlocks Ksl sc kBlk.val i *
                FA1MathBoundary.oPartial cfg.blockN Qblk cfg.kvBlocks Ksl Vsl sc kBlk.val (i, d, PUnit.unit)))) := by
        step_frame h14
        have hp : (cfg.accO bz by_ bx).addrAt [i.val, d.val] =
            (cfg.accO bz by_ bx).pointAddr [i.val, d.val] := by
          simp [Config.accO, addrAt_dense2D, pointAddr_dense2D]
        rw [hp]
        have h13rd := frag2DWriteContract_read cfg bz by_ bx "acc_o" cfg.blockM cfg.D _ _ h13 i.isLt d.isLt
        change σ13.cell ((cfg.accO bz by_ bx).pointAddr [i.val, d.val]) = _ at h13rd
        rw [h13rd]
        have hO12 : σ12.cell ((cfg.accO bz by_ bx).pointAddr [i.val, d.val]) =
            σ.cell ((cfg.accO bz by_ bx).addrAt [i.val, d.val]) := by
          step_frame h12; step_frame h11; step_frame h10; step_frame h9; step_frame h8; step_frame h7
          step_frame h6; step_frame h5; step_frame h4; step_frame h3; step_frame h2; step_frame h1
          rw [hp]
        have hsc12 : σ12.cell ((cfg.scoresScale bz by_ bx).pointAddr [i.val]) =
            σ8.cell ((cfg.scoresScale bz by_ bx).addrAt [i.val]) := by
          step_frame h12; step_frame h11; step_frame h10; step_frame h9
          have hp2 : (cfg.scoresScale bz by_ bx).pointAddr [i.val] =
              (cfg.scoresScale bz by_ bx).addrAt [i.val] := by
            simp [Config.scoresScale, addrAt_dense1D, pointAddr_dense1D]
          rw [hp2]
        rw [hO12, hsc12, hinv.accOEq i d hrow, hScale8 i hrow,
          readFloat_floatCell, readFloat_floatCell]
        cases isCausal with
        | «true» =>
          simp only [↓reduceIte]
          show floatCell .fp32 (some (_ * _)) = floatCell .fp32 (some (_ * _))
          congr 2; dsimp only [Qblk, Ksl, Vsl, sc]; rw [mul_comm]
        | «false» =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          show floatCell .fp32 (some (_ * _)) = floatCell .fp32 (some (_ * _))
          congr 2; dsimp only [Qblk, Ksl, Vsl, sc]; rw [mul_comm]
      -- PV gemmDot at σ14
      have hV14f : ∀ j : Nat, ∃ x : ℝ, j < cfg.blockN →
          realValue (σ14.cell (gemmB (cfg.vShared bz by_ bx) false j d.val)) = some x ∧
          (∀ hlt : kBlk.val * cfg.blockN + j < cfg.T, x = Vsl (⟨kBlk.val * cfg.blockN + j, hlt⟩, d, PUnit.unit)) := by
        intro j
        by_cases hj : j < cfg.blockN
        · obtain ⟨x, hxcell, hxeq⟩ := hV14 ⟨j, hj⟩ d
          refine ⟨x, fun _ => ⟨?_, hxeq⟩⟩
          simp only [gemmB, Bool.false_eq_true, ↓reduceIte]; rw [hxcell]; rfl
        · exact ⟨0, fun h => (hj h).elim⟩
      choose vVec hvVec using hV14f
      have hCast14 : ∀ (j : Nat) (hj : j < cfg.blockN),
          realValue (σ14.cell (gemmA (cfg.accSCast bz by_ bx) false i.val j)) =
            some (pWeight i ⟨j, hj⟩) := by
        intro j hj
        simp only [gemmA, Bool.false_eq_true, ↓reduceIte]
        step_frame h14
        step_frame h13
        rw [hCast12 i ⟨j, hj⟩ hrow]; rfl
      have hdot := gemmDot_eq_some_sum (cfg.accSCast bz by_ bx) (cfg.vShared bz by_ bx) false false
        cfg.blockN i.val d.val σ14
        (fun j => if hj : j < cfg.blockN then pWeight i ⟨j, hj⟩ else 0) vVec
        (fun j hj => by dsimp only; rw [dif_pos hj]; exact hCast14 j hj)
        (fun j hj => (hvVec j hj).1)
      rw [hdot, hO14]
      simp only [Bool.false_eq_true, ↓reduceIte, Config.accO, dense2D, accumCell]
      cases isCausal with
      | «true» =>
        simp only [↓reduceIte]
        rw [FA1MathCausalBoundary.oPartial_succ_of_lt _ _ _ _ _ _ _ _ kBlk.isLt (i, d, PUnit.unit)]
        show MemCell.of .fp32 (some (_ + _)) = MemCell.of .fp32 (some (_ + _))
        congr 2
        dsimp only [Qblk, Ksl, Vsl, sc]
        congr 1
        apply Finset.sum_congr rfl
        intro j _
        rw [dif_pos j.isLt]
        dsimp only [pWeight]
        simp only [↓reduceIte]
        by_cases hltT : kBlk.val * cfg.blockN + j.val < cfg.T
        · rw [FA1MathBoundary.blockIndex?_of_lt cfg.T cfg.blockN kBlk.val j hltT, (hvVec j.val j.isLt).2 hltT]
          by_cases hle : kBlk.val * cfg.blockN + j.val ≤ bx.val * cfg.blockM + i.val
          · simp only [hle, ↓reduceIte]; rfl
          · simp only [hle, ↓reduceIte]
            rw [FA1MathCausalBoundary.maskedScore_of_lt_of_not_le _ _ _ _ _ _ _ _ hltT hle,
              FA1MathCausalBoundary.realExp_realSub_bot_unbotD, zero_mul]
        · rw [FA1MathBoundary.blockIndex?_of_not_lt cfg.T cfg.blockN kBlk.val j hltT,
            FA1MathCausalBoundary.maskedScore_of_not_lt _ _ _ _ _ _ _ _ hltT,
            FA1MathCausalBoundary.realExp_realSub_bot_unbotD, zero_mul]
      | «false» =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        rw [FA1MathBoundary.oPartial_succ_of_lt _ _ _ _ _ _ _ kBlk.isLt (i, d, PUnit.unit)]
        show MemCell.of .fp32 (some (_ + _)) = MemCell.of .fp32 (some (_ + _))
        congr 2
        dsimp only [Qblk, Ksl, Vsl, sc]
        congr 1
        apply Finset.sum_congr rfl
        intro j _
        rw [dif_pos j.isLt]
        dsimp only [pWeight]
        simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases hltT : kBlk.val * cfg.blockN + j.val < cfg.T
        · rw [FA1MathBoundary.blockIndex?_of_lt cfg.T cfg.blockN kBlk.val j hltT, (hvVec j.val j.isLt).2 hltT]
        · rw [FA1MathBoundary.blockIndex?_of_not_lt cfg.T cfg.blockN kBlk.val j hltT,
            FA1MathBoundary.maskedScore_of_not_lt _ _ _ _ _ _ _ hltT,
            FA1MathCausalBoundary.realExp_realSub_bot_unbotD, zero_mul]

private theorem runKVBlocks_preserves_inv (cfg : Config) (isCausal : Bool)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D) (σ₀ σ1 : DistState)
    (hin : InputsLoaded cfg σ₀ q k v)
    (hinv0 : LoopInv cfg isCausal bz by_ bx q k v σ₀ σ1 0) :
    ∀ (n : Nat) (hn : n ≤ cfg.kvBlocks),
      ∃ σn, runKVBlocks cfg isCausal bz by_ bx n hn σ1 = some σn ∧
        LoopInv cfg isCausal bz by_ bx q k v σ₀ σn n := by
  intro n
  induction n with
  | zero => intro _; exact ⟨σ1, rfl, hinv0⟩
  | succ n ih =>
    intro hn
    obtain ⟨σn, hrun, hinvn⟩ := ih (Nat.le_of_succ_le hn)
    obtain ⟨σn1, hstep, hinvn1⟩ := kvBlock_preserves_inv cfg isCausal bz by_ bx q k v σ₀ σn hin ⟨n, hn⟩ hinvn
    exact ⟨σn1, by simp [runKVBlocks, hrun, hstep], hinvn1⟩

/-! ### 11. Headline Theorems (Per-CTA, Whole-Grid, and Non-Causal Negative Control) -/

/-- **Headline (TileLang causal attention forward, per-CTA).**
For any valid launch/tiling configuration `cfg`, any CTA `(bz, by_, bx)`, and any global state
`σ₀` holding `q, k, v` in `.fp16` buffers `"Q"`, `"K"`, `"V"`, executing `runTileLangForward`
with `isCausal = true` (including the causal block-skip `causalLoopRange bx`, signed A5.2
`copyContract .triv`, signed A5.3 `gemmContract supportConservative`, signed A5.5 `fillContract`
& `reduceContract .sum`, and `writeContract` parallel/lattice-max steps):
1. succeeds (`= some σFinal`);
2. writes the exact `Spec.sdpa q k v` cell (proved via the **imported**
   `FA1MathCausalBoundary.streaming_eq_attentionRealCausalBlock` and `Spec.sdpa_eq_fa1`) at every
   in-bounds output coordinate `(bz, by_, bx * blockM + i, d)`;
3. preserves every global cell outside `cfg.oTile bz by_ bx` verbatim. -/
theorem tilelang_causal_forward_cta_correct (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D) (σ₀ : DistState)
    (hin : InputsLoaded cfg σ₀ q k v) :
    ∃ σFinal, runTileLangForward cfg true bz by_ bx σ₀ = some σFinal ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D) (hrow : bx.val * cfg.blockM + i.val < cfg.T),
        σFinal.cell (cfg.qGlobalAddr "Output" bz by_ (bx.val * cfg.blockM + i.val) d.val) =
          floatCell .fp16 (some (sdpa q k v (bz, by_, ⟨bx.val * cfg.blockM + i.val, hrow⟩, d, ⟨⟩)))) ∧
      (∀ (p : Addr) (r : Nat), p.space = .global r → p ∉ (cfg.oTile bz by_ bx).cells →
        σFinal.cell p = σ₀.cell p) := by
  let ag := cfg.agent bz by_ bx
  let cta := cfg.cta bz by_ bx
  obtain ⟨σ1, hpre, hinv0⟩ := preLoop_establishes_inv cfg true bz by_ bx q k v σ₀ hin
  obtain ⟨σ2, hloop, hinv2⟩ := runKVBlocks_preserves_inv cfg true bz by_ bx q k v σ₀ σ1 hin hinv0
    (cfg.causalLoopRange bx) (cfg.causalLoopRange_le_kvBlocks bx)
  -- Post-loop steps: normalizeO, copy(acc_o → O_shared), copy(O_shared → Output_tile)
  let c1 := normalizeOContract cfg bz by_ bx
  have hp1 : c1.run σ2 = some (c1.effect σ2) := frag2DWriteContract_ok cfg bz by_ bx "acc_o" _ _ _ _ σ2
  set σ3 := c1.effect σ2
  let c2 := copyContract .triv ag (cfg.accO bz by_ bx) (cfg.oShared bz by_ bx)
  have hp2 : c2.run σ3 = some (c2.effect σ3) := Contract.run_eq_some_of_pre _
    (copyAdmits_dense2D cta _ _ cfg.blockM cfg.D
      (by simp [copySpace, Config.accO, dense2D, cta]) (by simp [copySpace, Config.oShared, dense2D, cta])
      rfl rfl rfl (Or.inl (by intro h; cases h)))
  set σ4 := c2.effect σ3
  let c3 := copyContract .triv ag (cfg.oShared bz by_ bx) (cfg.oTile bz by_ bx)
  have hp3 : c3.run σ4 = some (c3.effect σ4) := Contract.run_eq_some_of_pre _
    (copyAdmits_dense2D cta _ _ cfg.blockM cfg.D
      (by simp [copySpace, Config.oShared, dense2D, cta]) rfl
      rfl rfl rfl (Or.inl (by intro h; cases h)))
  set σ5 := c3.effect σ4
  have hrun : runTileLangForward cfg true bz by_ bx σ₀ = some σ5 := by
    unfold runTileLangForward
    simp only [↓reduceIte, hpre, hloop, postLoopContracts, runContracts, c1, c2, c3, ag,
      hp1, hp2, hp3, Option.bind_some, σ3, σ4, σ5]
  refine ⟨σ5, hrun, ?_, ?_⟩
  · intro i d hrow
    rw [← cfg.oTile_addrAt_eq bz by_ bx i.val d.val]
    have hrd3 := copyContract_read_store .triv ag (sf := .fp16) (df := .fp16) rfl rfl rfl hp3
      (dense2D_select _ _ _ _ _ _ _ _ i.isLt d.isLt)
      (dense2D_select _ _ _ _ _ _ _ _ i.isLt d.isLt)
    have hrd2 := copyContract_read_store .triv ag (sf := .fp32) (df := .fp16) rfl rfl rfl hp2
      (dense2D_select _ _ _ _ _ _ _ _ i.isLt d.isLt)
      (dense2D_select _ _ _ _ _ _ _ _ i.isLt d.isLt)
    change σ5.cell ((cfg.oTile bz by_ bx).addrAt [i.val, d.val]) = _ at hrd3
    change σ4.cell ((cfg.oShared bz by_ bx).addrAt [i.val, d.val]) = _ at hrd2
    rw [hrd3]
    change floatCell .fp16 (some (RoundingModel.triv.round .fp16 (WithBot.unbotD 0 (readFloat .fp16
      (σ4.cell ((cfg.oShared bz by_ bx).addrAt [i.val, d.val])))))) = _
    rw [hrd2]
    change floatCell .fp16 (some (RoundingModel.triv.round .fp16 (WithBot.unbotD 0 (readFloat .fp16
      (floatCell .fp16 (some (RoundingModel.triv.round .fp16 (WithBot.unbotD 0 (readFloat .fp32
        (σ3.cell ((cfg.accO bz by_ bx).addrAt [i.val, d.val]))))))))))) = _
    have hO3 : σ3.cell ((cfg.accO bz by_ bx).addrAt [i.val, d.val]) =
        floatCell .fp32 (some (
          FA1MathCausalBoundary.oPartial cfg.blockN (bx.val * cfg.blockM)
            (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) cfg.kvBlocks
            (sliceBH k bz by_) (sliceBH v bz by_) (defaultScale cfg.D)
            (cfg.causalLoopRange bx) (i, d, PUnit.unit) /
          FA1MathCausalBoundary.lPartial cfg.blockN (bx.val * cfg.blockM)
            (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) cfg.kvBlocks
            (sliceBH k bz by_) (defaultScale cfg.D)
            (cfg.causalLoopRange bx) i)) := by
      have hpO : (cfg.accO bz by_ bx).addrAt [i.val, d.val] =
          (cfg.accO bz by_ bx).pointAddr [i.val, d.val] := by
        simp [Config.accO, addrAt_dense2D, pointAddr_dense2D]
      have hpL : (cfg.logsum bz by_ bx).pointAddr [i.val] =
          (cfg.logsum bz by_ bx).addrAt [i.val] := by
        simp [Config.logsum, addrAt_dense1D, pointAddr_dense1D]
      have hp1rd := frag2DWriteContract_read cfg bz by_ bx "acc_o" cfg.blockM cfg.D _ _ hp1 i.isLt d.isLt
      change σ3.cell ((cfg.accO bz by_ bx).pointAddr [i.val, d.val]) = _ at hp1rd
      rw [hpO, hp1rd, ← hpO, hpL, hinv2.accOEq i d hrow, hinv2.logsumEq i hrow,
        readFloat_floatCell, readFloat_floatCell]
      rfl
    rw [hO3, readFloat_floatCell, unbotD_some, RoundingModel.triv_round,
      readFloat_floatCell, unbotD_some, id_eq, id_eq]
    congr 2
    -- Bridge causalLoopRange -> kvBlocks via causal_block_skip_invariant
    obtain ⟨_, hLskip, hOskip⟩ := causal_block_skip_invariant cfg bz by_ bx q k v
      cfg.kvBlocks (cfg.causalLoopRange_le_kvBlocks bx) (le_refl _)
    rw [← hOskip (i, d, PUnit.unit), ← hLskip i]
    -- Apply IMPORTED FlashAttention1 theorem `FA1MathCausalBoundary.streaming_eq_attentionRealCausalBlock`!
    have hSkLe : cfg.T ≤ cfg.blockN * cfg.kvBlocks := by rw [Nat.mul_comm]; exact cfg.hKVCover
    rw [FA1MathCausalBoundary.streaming_eq_attentionRealCausalBlock cfg.hBN cfg.hT hSkLe
      (bx.val * cfg.blockM) (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val)
      (sliceBH k bz by_) (sliceBH v bz by_) (defaultScale cfg.D) (i, d, PUnit.unit)]
    -- Apply IMPORTED `Spec.sdpa_eq_fa1`!
    rw [sdpa_eq_fa1, attentionReal4DCausal_slice]
    unfold Triton.attentionRealCausalBlock attentionRealCausal Triton.scaledScore
    simp only [slice4DQRowsBoundary_of_lt cfg.blockM q bz by_ bx.val i _ hrow, sliceBH]
  · intro p r hsp hpOut
    have f3 := (copyContract_sound .triv ag _ _).frame hp3
      (fun hw => hpOut (copyContract_writes_subset .triv ag _ _ _ hw))
    have f2 := copyContract_frame_of_ne .triv ag _ _ hp2 (Or.inl (by rw [hsp]; intro h; cases h))
    have f1 := frag2DWriteContract_frame _ _ _ _ _ _ _ _ _ hp1 (Or.inl (by rw [hsp]; intro h; cases h))
    rw [f3, f2, f1, hinv2.globalFrame p r hsp]

/-- **Headline (TileLang causal attention forward, whole-grid / arbitrary CTA schedule).**
For any valid configuration `cfg`, any duplicate-free CTA schedule `sched` covering every CTA
`(bz, by_, bx) : Fin B × Fin H × Fin qBlocks`, and any global state `σ₀` holding `q, k, v` in
`.fp16` buffers `"Q"`, `"K"`, `"V"`, `runTileLangGrid cfg true sched σ₀` succeeds, writes exact
`Spec.sdpa q k v` to every logical output cell `(bz, by_, i, d)` (`i : Fin T, d : Fin D`), and
leaves every global cell outside `"Output"` completely unchanged. -/
theorem tilelang_causal_forward_grid_correct (cfg : Config)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.qBlocks))
    (hnd : sched.Nodup)
    (hcov : ∀ p : Fin cfg.B × Fin cfg.H × Fin cfg.qBlocks, p ∈ sched)
    (σ₀ : DistState) (hin : InputsLoaded cfg σ₀ q k v) :
    ∃ σFinal, runTileLangGrid cfg true sched σ₀ = some σFinal ∧
      (∀ (bz : Fin cfg.B) (by_ : Fin cfg.H) (i : Fin cfg.T) (d : Fin cfg.D),
        σFinal.cell (cfg.qGlobalAddr "Output" bz by_ i.val d.val) =
          floatCell .fp16 (some (sdpa q k v (bz, by_, i, d, ⟨⟩)))) ∧
      (∀ (p : Addr) (r : Nat), p.space = .global r → p.region ≠ ⟨"Output"⟩ →
        σFinal.cell p = σ₀.cell p) := by
  -- Induction over arbitrary duplicate-free prefix schedule
  suffices haux : ∀ (xs : List (Fin cfg.B × Fin cfg.H × Fin cfg.qBlocks)) (σ : DistState),
      xs.Nodup → InputsLoaded cfg σ q k v →
      ∃ σ', runTileLangGrid cfg true xs σ = some σ' ∧
        (∀ p ∈ xs, ∀ (i : Fin cfg.blockM) (d : Fin cfg.D) (hrow : p.2.2.val * cfg.blockM + i.val < cfg.T),
          σ'.cell (cfg.qGlobalAddr "Output" p.1 p.2.1 (p.2.2.val * cfg.blockM + i.val) d.val) =
            floatCell .fp16 (some (sdpa q k v (p.1, p.2.1, ⟨p.2.2.val * cfg.blockM + i.val, hrow⟩, d, ⟨⟩)))) ∧
        (∀ (a : Addr) (r : Nat), a.space = .global r →
          (∀ p ∈ xs, a ∉ (cfg.oTile p.1 p.2.1 p.2.2).cells) →
          σ'.cell a = σ.cell a) by
    obtain ⟨σFinal, hrun, hout, hframe⟩ := haux sched σ₀ hnd hin
    refine ⟨σFinal, hrun, ?_, ?_⟩
    · intro bz by_ i d
      let bxVal := i.val / cfg.blockM
      let iLocalVal := i.val % cfg.blockM
      have hbxLt : bxVal < cfg.qBlocks := by
        have hlt : i.val < cfg.qBlocks * cfg.blockM := lt_of_lt_of_le i.isLt cfg.hQCover
        exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hlt)
      have hiLt : iLocalVal < cfg.blockM := Nat.mod_lt i.val cfg.hBM
      have hdecomp : bxVal * cfg.blockM + iLocalVal = i.val := by
        have := Nat.div_add_mod i.val cfg.blockM
        rw [Nat.mul_comm] at this; exact this
      have hrow : bxVal * cfg.blockM + iLocalVal < cfg.T := hdecomp ▸ i.isLt
      have hcell := hout (bz, by_, ⟨bxVal, hbxLt⟩) (hcov _) ⟨iLocalVal, hiLt⟩ d hrow
      simpa [hdecomp] using hcell
    · intro p r hsp hreg
      apply hframe p r hsp
      intro ctaId _ hmem
      rcases List.mem_map.1 (Expr.mem_cells.1 hmem) with ⟨idx, -, heq⟩
      exact hreg (congrArg Addr.region heq).symm
  intro xs
  induction xs with
  | nil =>
    intro σ _ _
    exact ⟨σ, rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ _ _ => rfl⟩
  | cons p ps ih =>
    intro σ hndP hinP
    obtain ⟨hpNotMem, hndPs⟩ := List.nodup_cons.mp hndP
    obtain ⟨σ1, hstep, hout1, hframe1⟩ :=
      tilelang_causal_forward_cta_correct cfg p.1 p.2.1 p.2.2 q k v σ hinP
    have hin1 : InputsLoaded cfg σ1 q k v := by
      have hnotOut : ∀ (nm : String), nm ≠ "Output" → ∀ off,
          (⟨.global 0, ⟨nm⟩, off⟩ : Addr) ∉ (cfg.oTile p.1 p.2.1 p.2.2).cells := by
        intro nm hnm off hmem
        rcases List.mem_map.1 (Expr.mem_cells.1 hmem) with ⟨idx, -, heq⟩
        exact hnm (congrArg (fun a => a.region.name) heq).symm
      exact ⟨
        fun bz by_ s d hs => by
          simp only [Config.qGlobalAddr]
          rw [hframe1 _ 0 rfl (hnotOut "Q" (by decide) _)]; exact hinP.qLoaded bz by_ s d hs,
        fun bz by_ s d hs => by
          simp only [Config.kvGlobalAddr]
          rw [hframe1 _ 0 rfl (hnotOut "K" (by decide) _)]; exact hinP.kLoaded bz by_ s d hs,
        fun bz by_ s d hs => by
          simp only [Config.kvGlobalAddr]
          rw [hframe1 _ 0 rfl (hnotOut "V" (by decide) _)]; exact hinP.vLoaded bz by_ s d hs⟩
    obtain ⟨σ2, hrest, hout2, hframe2⟩ := ih σ1 hndPs hin1
    refine ⟨σ2, ?_, ?_, ?_⟩
    · unfold runTileLangGrid at hrest ⊢
      simp only [List.foldlM_cons, hstep, Bind.bind, Option.bind_some]
      exact hrest
    · intro p' hp' i d hrow
      rcases List.mem_cons.mp hp' with hpeq | hmem
      · subst hpeq
        have hnotInPs : ∀ q' ∈ ps,
            cfg.qGlobalAddr "Output" p'.1 p'.2.1 (p'.2.2.val * cfg.blockM + i.val) d.val ∉
              (cfg.oTile q'.1 q'.2.1 q'.2.2).cells := by
          intro q' hq'
          have hne : p' ≠ q' := fun h => hpNotMem (h ▸ hq')
          have hdisj := cfg.oTile_disjoint (bz1 := p'.1) (by1 := p'.2.1) (bx1 := p'.2.2)
            (bz2 := q'.1) (by2 := q'.2.1) (bx2 := q'.2.2) (by intro h; apply hne; cases p'; cases q'; simpa using h)
          have hinOwn : cfg.qGlobalAddr "Output" p'.1 p'.2.1 (p'.2.2.val * cfg.blockM + i.val) d.val ∈
              (cfg.oTile p'.1 p'.2.1 p'.2.2).cells := by
            rw [← cfg.oTile_addrAt_eq p'.1 p'.2.1 p'.2.2 i.val d.val]
            exact Expr.mem_cells.2 (List.mem_map.2 ⟨[i.val, d.val],
              Expr.mem_indices.2 (by simp [Config.oTile, dense2D, Expr.Region.extents, Expr.inBounds, i.isLt, d.isLt]), rfl⟩)
          exact Set.disjoint_left.1 hdisj hinOwn
        rw [hframe2 _ 0 rfl hnotInPs, hout1 i d hrow]
      · exact hout2 p' hmem i d hrow
    · intro a r hsp ha
      rw [hframe2 a r hsp (fun q' hq' => ha q' (List.mem_cons_of_mem p hq')),
        hframe1 a r hsp (ha p List.mem_cons_self)]

/-- **Non-causal (`is_causal = false`) theorem (companion for negative control).**
Running the exact same TileLang contract sequence with `isCausal = false` (the `else:` branch
of `example_mha_fwd_bhsd.py`) computes full unmasked SDPA `Spec.masked (fun _ _ => True) q k v`,
proved via the **imported** `FA1MathBoundary.streaming_eq_attentionReal`. -/
theorem tilelang_noncausal_forward_cta_correct (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D) (σ₀ : DistState)
    (hin : InputsLoaded cfg σ₀ q k v) :
    ∃ σFinal, runTileLangForward cfg false bz by_ bx σ₀ = some σFinal ∧
      (∀ (i : Fin cfg.blockM) (d : Fin cfg.D) (hrow : bx.val * cfg.blockM + i.val < cfg.T),
        σFinal.cell (cfg.qGlobalAddr "Output" bz by_ (bx.val * cfg.blockM + i.val) d.val) =
          floatCell .fp16 (some (masked (fun _ _ => True) q k v
            (bz, by_, ⟨bx.val * cfg.blockM + i.val, hrow⟩, d, ⟨⟩)))) := by
  let ag := cfg.agent bz by_ bx
  let cta := cfg.cta bz by_ bx
  obtain ⟨σ1, hpre, hinv0⟩ := preLoop_establishes_inv cfg false bz by_ bx q k v σ₀ hin
  obtain ⟨σ2, hloop, hinv2⟩ := runKVBlocks_preserves_inv cfg false bz by_ bx q k v σ₀ σ1 hin hinv0
    cfg.kvBlocks (le_refl _)
  let c1 := normalizeOContract cfg bz by_ bx
  have hp1 : c1.run σ2 = some (c1.effect σ2) := frag2DWriteContract_ok cfg bz by_ bx "acc_o" _ _ _ _ σ2
  set σ3 := c1.effect σ2
  let c2 := copyContract .triv ag (cfg.accO bz by_ bx) (cfg.oShared bz by_ bx)
  have hp2 : c2.run σ3 = some (c2.effect σ3) := Contract.run_eq_some_of_pre _
    (copyAdmits_dense2D cta _ _ cfg.blockM cfg.D
      (by simp [copySpace, Config.accO, dense2D, cta]) (by simp [copySpace, Config.oShared, dense2D, cta])
      rfl rfl rfl (Or.inl (by intro h; cases h)))
  set σ4 := c2.effect σ3
  let c3 := copyContract .triv ag (cfg.oShared bz by_ bx) (cfg.oTile bz by_ bx)
  have hp3 : c3.run σ4 = some (c3.effect σ4) := Contract.run_eq_some_of_pre _
    (copyAdmits_dense2D cta _ _ cfg.blockM cfg.D
      (by simp [copySpace, Config.oShared, dense2D, cta]) rfl
      rfl rfl rfl (Or.inl (by intro h; cases h)))
  set σ5 := c3.effect σ4
  have hrun : runTileLangForward cfg false bz by_ bx σ₀ = some σ5 := by
    unfold runTileLangForward
    simp only [Bool.false_eq_true, ↓reduceIte, hpre, hloop, postLoopContracts, runContracts, c1, c2, c3, ag,
      hp1, hp2, hp3, Option.bind_some, σ3, σ4, σ5]
  refine ⟨σ5, hrun, ?_⟩
  intro i d hrow
  rw [← cfg.oTile_addrAt_eq bz by_ bx i.val d.val]
  have hrd3 := copyContract_read_store .triv ag (sf := .fp16) (df := .fp16) rfl rfl rfl hp3
    (dense2D_select _ _ _ _ _ _ _ _ i.isLt d.isLt)
    (dense2D_select _ _ _ _ _ _ _ _ i.isLt d.isLt)
  have hrd2 := copyContract_read_store .triv ag (sf := .fp32) (df := .fp16) rfl rfl rfl hp2
    (dense2D_select _ _ _ _ _ _ _ _ i.isLt d.isLt)
    (dense2D_select _ _ _ _ _ _ _ _ i.isLt d.isLt)
  change σ5.cell ((cfg.oTile bz by_ bx).addrAt [i.val, d.val]) = _ at hrd3
  change σ4.cell ((cfg.oShared bz by_ bx).addrAt [i.val, d.val]) = _ at hrd2
  rw [hrd3]
  change floatCell .fp16 (some (RoundingModel.triv.round .fp16 (WithBot.unbotD 0 (readFloat .fp16
    (σ4.cell ((cfg.oShared bz by_ bx).addrAt [i.val, d.val])))))) = _
  rw [hrd2]
  change floatCell .fp16 (some (RoundingModel.triv.round .fp16 (WithBot.unbotD 0 (readFloat .fp16
    (floatCell .fp16 (some (RoundingModel.triv.round .fp16 (WithBot.unbotD 0 (readFloat .fp32
      (σ3.cell ((cfg.accO bz by_ bx).addrAt [i.val, d.val]))))))))))) = _
  have hO3 : σ3.cell ((cfg.accO bz by_ bx).addrAt [i.val, d.val]) =
      floatCell .fp32 (some (
        FA1MathBoundary.oPartial cfg.blockN
          (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) cfg.kvBlocks
          (sliceBH k bz by_) (sliceBH v bz by_) (defaultScale cfg.D)
          cfg.kvBlocks (i, d, PUnit.unit) /
        FA1MathBoundary.lPartial cfg.blockN
          (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) cfg.kvBlocks
          (sliceBH k bz by_) (defaultScale cfg.D)
          cfg.kvBlocks i)) := by
    have hpO : (cfg.accO bz by_ bx).addrAt [i.val, d.val] =
        (cfg.accO bz by_ bx).pointAddr [i.val, d.val] := by
      simp [Config.accO, addrAt_dense2D, pointAddr_dense2D]
    have hpL : (cfg.logsum bz by_ bx).pointAddr [i.val] =
        (cfg.logsum bz by_ bx).addrAt [i.val] := by
      simp [Config.logsum, addrAt_dense1D, pointAddr_dense1D]
    have hp1rd := frag2DWriteContract_read cfg bz by_ bx "acc_o" cfg.blockM cfg.D _ _ hp1 i.isLt d.isLt
    change σ3.cell ((cfg.accO bz by_ bx).pointAddr [i.val, d.val]) = _ at hp1rd
    rw [hpO, hp1rd, ← hpO, hpL, hinv2.accOEq i d hrow, hinv2.logsumEq i hrow,
      readFloat_floatCell, readFloat_floatCell]
    rfl
  rw [hO3, readFloat_floatCell, unbotD_some, RoundingModel.triv_round,
    readFloat_floatCell, unbotD_some, id_eq, id_eq]
  congr 2
  have hSkLe : cfg.T ≤ cfg.blockN * cfg.kvBlocks := by rw [Nat.mul_comm]; exact cfg.hKVCover
  have hLne := FA1MathBoundary.lPartial_final_ne_zero cfg.hBN cfg.hT
    (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) cfg.kvBlocks
    (sliceBH k bz by_) (defaultScale cfg.D) hSkLe i
  -- Apply IMPORTED FlashAttention1 theorem `FA1MathBoundary.streaming_eq_attentionReal`!
  rw [FA1MathBoundary.streaming_eq_attentionReal cfg.hBN
    (slice4DQRowsBoundary cfg.blockM q bz by_ bx.val) hSkLe
    (sliceBH k bz by_) (sliceBH v bz by_) (defaultScale cfg.D) (i, d, PUnit.unit) hLne]
  unfold Triton.attentionReal Triton.scaledScore masked
  simp only [↓reduceIte, slice4DQRowsBoundary_of_lt cfg.blockM q bz by_ bx.val i _ hrow, sliceBH]

/-- **Negative control (dropping `is_causal = True`).**
Whenever unmasked attention differs from `Spec.sdpa` at an in-bounds coordinate, running
`runTileLangForward cfg false` (`is_causal = False`) strictly disagrees with `Spec.sdpa`
at that exact output cell. -/
theorem noncausal_disagrees_with_causal_sdpa (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (q k v : Tensor cfg.B cfg.H cfg.T cfg.D) (σ₀ : DistState)
    (hin : InputsLoaded cfg σ₀ q k v)
    (i : Fin cfg.blockM) (d : Fin cfg.D) (hrow : bx.val * cfg.blockM + i.val < cfg.T)
    (hdiff : masked (fun _ _ => True) q k v (bz, by_, ⟨bx.val * cfg.blockM + i.val, hrow⟩, d, ⟨⟩) ≠
      sdpa q k v (bz, by_, ⟨bx.val * cfg.blockM + i.val, hrow⟩, d, ⟨⟩)) :
    ∃ σNC, runTileLangForward cfg false bz by_ bx σ₀ = some σNC ∧
      σNC.cell (cfg.qGlobalAddr "Output" bz by_ (bx.val * cfg.blockM + i.val) d.val) ≠
        floatCell .fp16 (some (sdpa q k v (bz, by_, ⟨bx.val * cfg.blockM + i.val, hrow⟩, d, ⟨⟩))) := by
  obtain ⟨σNC, hrun, hout⟩ := tilelang_noncausal_forward_cta_correct cfg bz by_ bx q k v σ₀ hin
  refine ⟨σNC, hrun, ?_⟩
  rw [hout i d hrow]
  intro heq
  have hread := congrArg (readFloat .fp16) heq
  exact hdiff (Option.some.inj hread)

end

#axiomsClean exp2_scale_eq_exp
#axiomsClean reduceMaxWithBot_eq_reduceContract_of_finite
#axiomsClean causal_block_skip_invariant
#axiomsClean tilelang_causal_forward_cta_correct
#axiomsClean tilelang_causal_forward_grid_correct
#axiomsClean tilelang_noncausal_forward_cta_correct
#axiomsClean noncausal_disagrees_with_causal_sdpa

#print_trust_assumptions exp2_scale_eq_exp
#print_trust_assumptions reduceMaxWithBot_eq_reduceContract_of_finite
#print_trust_assumptions causal_block_skip_invariant
#print_trust_assumptions tilelang_causal_forward_cta_correct
#print_trust_assumptions tilelang_causal_forward_grid_correct
#print_trust_assumptions tilelang_noncausal_forward_cta_correct
#print_trust_assumptions noncausal_disagrees_with_causal_sdpa

end VeriTile.Bench.NanoGPT.Attention.TileLang.Forward
