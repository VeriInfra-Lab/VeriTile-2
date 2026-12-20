import VeriTile.Triton.DSL.BoolTerms
import bench.nanogpt.equiv.Batch2.Common
import bench.nanogpt.attention.triton.Forward.RealCorrect
import bench.nanogpt.attention.tilelang.Forward.Correspondence
import bench.nanogpt.attention.triton.Backward.RealCorrect
import bench.nanogpt.attention.tilelang.Backward.Check

/-!
# Batch 2 Family 1: nanoGPT Causal Attention Forward & Backward Cross-Frontend Equivalence (Triton ≡ TileLang, #223)

Proves V2.1 frozen `CrossFrontendEquiv` between the landed Triton and TileLang implementations
of **both** nanoGPT causal attention **forward** and **backward**, through shared input-reading
exact-real `AlgKernel`s:

## Part 1: Causal Attention Forward (`attentionForward_crossFrontend_equiv`)
- **Triton (`bench/nanogpt/attention/triton/Forward/`):** `Attention.Forward.kernel` (typed FP32
  quotation), reusing `Attention.Forward.projection_ok` and `Attention.Forward.forward_correct`.
- **TileLang (`bench/nanogpt/attention/tilelang/Forward/`):** AST-driven `evalFlashAttnProgram`
  over `flashattnProgram` (`compileFlashAttn_flashattnProgram`), reusing
  `flashattnProgram_causal_forward_cta_correct` and `flashattnProgram_eval_eq_runTileLangForward`.
- **Discriminating negative controls + same-state positive:**
  1. Running non-causal mismatch (`⟨flashattnProgram, false, cfg4, 0, 0, 1⟩`): executes to `some`
     via `evalFlashAttnProgram` on `attnFwdNegInit`, writing `Output[0, 0, 2, 0] > 90` while Triton
     causal attention writes `sdpa q4 k4 v4 (0, 0, 2, 0, ⟨⟩) < 5` (`attentionForward_noncausal_not_crossFrontend`, `∀ P₂`).
  2. AST mutation (`⟨mutFlashAttn_causalStrictGt, true, cfg4, 0, 0, 1⟩`): rejected by
     `compileFlashAttn` (`attentionForward_mutStrictGt_not_crossFrontend`, `∀ P₂`).
  3. Paired passing positive witness (`attentionForward_negInit_positive`) on the exact same `attnFwdNegInit`.

## Part 2: Causal Attention Backward (`attentionBackward_crossFrontend_equiv`)
- **Triton (`bench/nanogpt/attention/triton/Backward/`):** `Attention.Backward.kernel` (whole-grid
  KV-block launch with permutation-invariant `atomicAddRealSum` for `dQ` and unique-owner `dK`/`dV`),
  reusing `Attention.Backward.projection_ok` and `Attention.Backward.backward_correct`.
- **TileLang (`bench/nanogpt/attention/tilelang/Backward/`):** AST-driven `compileFlashAttnBwd` +
  `execCompiledBwdGrid` over `flashattnBwdProgram` (`compileFlashAttnBwd_ok`), reusing
  `compiled_causal_backward_correct` (single `(batch, head)` geometry `B = 1, H = 1`, exact
  row-major offset alignment with `CausalEvents.rowOff`, exact `lseBase2` base conversion and
  exact `rowCorrectionMasked` `Delta` precomputation matching Stage 1 preprocess).
- **Discriminating negative controls + same-state positive:**
  1. Running non-causal mismatch (`⟨flashattnBwdProgram, false, cfg4, ...⟩`): compiles and runs to
     `some` via `execCompiledBwdGrid` on `attnBwdNegInit`, writing `dQ[0, 0] = 1/2` while Triton
     causal backward writes `dQ[0, 0] = 0` (`attentionBackward_noncausal_not_crossFrontend`, `∀ P₂`).
  2. AST mutation (`⟨mutBwdDropCausalMask, true, cfg4, ...⟩`): rejected by `compileFlashAttnBwd`
     (`attentionBackward_mutDropCausalMask_not_crossFrontend`, `∀ P₂`).
  3. Paired passing positive witness (`attentionBackward_negInit_positive`) on the exact same `attnBwdNegInit`.

Model boundary: exact real arithmetic (`RoundingModel.triv`), no IEEE-754 rounding claim
(see `#1677`–`#1691`), no GPU execution. Zero `open private`, zero `native_decide`, zero `sorry`.
-/

namespace VeriTile.Bench.NanoGPT.Equiv.Batch2.Attention

open scoped BigOperators
open VeriTile.Triton hiding sliceBH
open VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Examples hiding floatCell
open VeriTile.Examples.FA1Backward
open VeriTile.Bench.NanoGPT.Attention
open VeriTile.Bench.NanoGPT.Equiv.Batch2

noncomputable section

set_option maxRecDepth 32768
set_option maxHeartbeats 16000000

/-! ## Shared `.real` `evalOpR` Helpers for Exponential, Folded Sums & Guarded Stores -/

private theorem evalOpR_expReal (R : RoundingModel) {a : Op .real []} {s : BlockState} {x : ℝ}
    (ha : evalOpR R a s = some (Tile.scalar (some x))) :
    evalOpR R (.exp a) s = some (Tile.scalar (some (Real.exp x))) := by
  simp [-Tile.scalar_eta, evalOpR, ha, Tile.uop, Tile.scalar, WithBot.realExp]

private theorem evalOpR_foldl_add {α : Type} (R : RoundingModel) (s : BlockState)
    (l : List α) (f : α → Op .real []) (g : α → ℝ)
    (hf : ∀ a ∈ l, evalOpR R (f a) s = some (Tile.scalar (some (g a)))) :
    ∀ (init : Op .real []) (v : ℝ),
      evalOpR R init s = some (Tile.scalar (some v)) →
      evalOpR R (l.foldl (fun acc a => .add .real .nil acc (f a)) init) s =
        some (Tile.scalar (some (v + (l.map g).sum))) := by
  induction l with
  | nil =>
    intro init v hinit
    simpa using hinit
  | cons a tl ih =>
    intro init v hinit
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    have ha := hf a List.mem_cons_self
    have hstep := evalOpR_addReal R hinit ha
    have hrest := ih (fun x hx => hf x (List.mem_cons_of_mem a hx)) _ (v + g a) hstep
    simpa [add_assoc] using hrest

private theorem sum_finRange_eq_univ {n : Nat} (g : Fin n → ℝ) :
    ((List.finRange n).map g).sum = ∑ i : Fin n, g i := by
  simp [List.finRange, List.map_ofFn, List.sum_ofFn, Function.comp]

private theorem list_sum_filter_eq_ite {n : Nat} (p : Fin n → Bool) (g : Fin n → ℝ) :
    (((List.finRange n).filter p).map g).sum = ∑ i : Fin n, if p i then g i else 0 := by
  rw [← sum_finRange_eq_univ]
  induction (List.finRange n) with
  | nil => simp
  | cons a tl ih =>
    cases hp : p a <;> simp [List.filter_cons, hp, ih]

private theorem readMem_writeMem_of_ne (s : BlockState) {r₁ r₂ : RegionName}
    (hne : r₁ ≠ r₂) (off₁ off₂ : Nat) (v : ℝ) :
    (s.writeMem r₁ off₁ v).readMem r₂ off₂ = s.readMem r₂ off₂ := by
  simp [BlockState.readMem, BlockState.writeMem, hne.symm]

private theorem stepStmtsR_storeSeq_of_inputs {α : Type} (R : RoundingModel)
    (P : RegionName → Prop)
    (l : List α) (rWrite : α → RegionName) (offWrite : α → Nat)
    (opOf : α → Op .real []) (valOf : α → ℝ) (s₀ : BlockState)
    (hdisj : ∀ a ∈ l, ¬ P (rWrite a))
    (heval : ∀ a ∈ l, ∀ st : BlockState,
      (∀ r, P r → ∀ off, st.readMem r off = s₀.readMem r off) →
      evalOpR R (opOf a) st = some (Tile.scalar (some (valOf a)))) :
    ∀ s : BlockState,
      (∀ r, P r → ∀ off, s.readMem r off = s₀.readMem r off) →
      stepStmtsR R (l.map fun a =>
        Stmt.store .real [] (.region (rWrite a) (.constNat (offWrite a))) (opOf a) .none) s =
        some (l.foldl (fun st a => st.writeMem (rWrite a) (offWrite a) (valOf a)) s) := by
  induction l with
  | nil =>
    intro s _
    simp [stepStmtsR]
  | cons a tl ih =>
    intro s hs
    simp only [List.map_cons, List.foldl_cons, stepStmtsR]
    have ha := heval a List.mem_cons_self s hs
    have hst := stepStmtR_storeRealAt R (rWrite a) (offWrite a) (opOf a) s ha
    unfold storeRealAt at hst
    rw [hst]
    dsimp only
    apply ih
    · intro x hx; exact hdisj x (List.mem_cons_of_mem a hx)
    · intro x hx st hst'
      exact heval x (List.mem_cons_of_mem a hx) st hst'
    · intro r hr off
      have hne : rWrite a ≠ r := fun heq => hdisj a List.mem_cons_self (heq ▸ hr)
      rw [readMem_writeMem_of_ne s hne _ _ _]
      exact hs r hr off

private theorem foldl_congr_val {α : Type} (l : List α) (r : RegionName) (off : α → Nat)
    (f g : α → ℝ) (hfg : ∀ a ∈ l, f a = g a) :
    ∀ s : BlockState,
      l.foldl (fun st a => st.writeMem r (off a) (f a)) s =
        l.foldl (fun st a => st.writeMem r (off a) (g a)) s := by
  induction l with
  | nil => intro _; rfl
  | cons a tl ih =>
    intro s
    simp only [List.foldl_cons, hfg a List.mem_cons_self]
    exact ih (fun x hx => hfg x (List.mem_cons_of_mem a hx)) _

private theorem foldl_writeMem_mem_of_nodup {α : Type} (s : BlockState)
    (l : List α) (r : RegionName) (off : α → Nat) (val : α → ℝ)
    (hnd : (l.map off).Nodup) :
    (∀ a ∈ l, (l.foldl (fun st x => st.writeMem r (off x) (val x)) s).readMem r (off a) = val a) ∧
    (∀ r' off', (r' ≠ r ∨ ∀ a ∈ l, off a ≠ off') →
      (l.foldl (fun st x => st.writeMem r (off x) (val x)) s).mem r' off' = s.mem r' off') := by
  induction l generalizing s with
  | nil =>
    exact ⟨(fun _ h => nomatch h), (fun _ _ _ => rfl)⟩
  | cons a tl ih =>
    simp only [List.map_cons, List.nodup_cons, List.mem_map] at hnd
    obtain ⟨hnotmem, hndTl⟩ := hnd
    have hnotoff : ∀ x ∈ tl, off x ≠ off a := fun x hx heq => hnotmem ⟨x, hx, heq⟩
    have ⟨ihRead, ihFrame⟩ := ih (s.writeMem r (off a) (val a)) hndTl
    constructor
    · intro b hb
      simp only [List.foldl_cons]
      rcases List.mem_cons.mp hb with rfl | hbtl
      · unfold BlockState.readMem
        rw [ihFrame r (off b) (Or.inr hnotoff)]
        simp [BlockState.writeMem]
      · exact ihRead b hbtl
    · intro r' off' hout
      simp only [List.foldl_cons]
      have houtTl : r' ≠ r ∨ ∀ x ∈ tl, off x ≠ off' := by
        rcases hout with hr | hall
        · exact Or.inl hr
        · exact Or.inr fun x hx => hall x (List.mem_cons_of_mem a hx)
      rw [ihFrame r' off' houtTl]
      rcases hout with hr | hall
      · simp [BlockState.writeMem, hr]
      · simp [BlockState.writeMem, (hall a List.mem_cons_self).symm]

private theorem stepStmtsR_append_local (R : RoundingModel) (a b : List Stmt) (s : BlockState) :
    stepStmtsR R (a ++ b) s = (stepStmtsR R a s).bind (stepStmtsR R b) := by
  induction a generalizing s with
  | nil => simp [stepStmtsR]
  | cons st ss ih =>
    simp only [List.cons_append, stepStmtsR]
    cases stepStmtR R st s <;> simp [ih]

private theorem readMem_foldl_writeMem_of_ne {α : Type} (s : BlockState)
    (l : List α) (r : RegionName) (off : α → Nat) (val : α → ℝ)
    {r' : RegionName} (hne : r ≠ r') (off' : Nat) :
    (l.foldl (fun st a => st.writeMem r (off a) (val a)) s).readMem r' off' = s.readMem r' off' := by
  induction l generalizing s with
  | nil => rfl
  | cons a tl ih =>
    simp only [List.foldl_cons]
    rw [ih (s.writeMem r (off a) (val a))]
    exact readMem_writeMem_of_ne s hne _ _ _

/-! # PART 1: Causal Attention Forward (Triton ≡ TileLang) -/

section AttentionForward

open VeriTile.Bench.NanoGPT.Attention.TileLang.Forward

/-- Exact 4D strided offset matching `TileLang.Forward.Config.qGlobalAddr`. -/
def fwdQOff (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (s d : Nat) : Nat :=
  bz.val * cfg.qStrideB + by_.val * cfg.qStrideH + s * cfg.D + d

/-- Exact 4D strided offset matching `TileLang.Forward.Config.kvGlobalAddr`. -/
def fwdKVOff (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (s d : Nat) : Nat :=
  bz.val * cfg.kvStrideB + by_.val * cfg.kvStrideH + s * cfg.D + d

private theorem fwdLayout_valid (cfg : Config) :
    Offset.StridesValid [cfg.B, cfg.H, cfg.T, cfg.D] [cfg.qStrideB, cfg.qStrideH, cfg.D, 1] := by
  have hB := cfg.hB; have hH := cfg.hH; have hT := cfg.hT; have hD := cfg.hD
  have hqPhys : cfg.T ≤ cfg.qPhys := cfg.hQCover
  have hqStrideH : cfg.qStrideH = cfg.qPhys * cfg.D := rfl
  have hqStrideB : cfg.qStrideB = cfg.H * cfg.qStrideH := by
    unfold Config.qStrideB Config.qStrideH
    exact Nat.mul_assoc cfg.H cfg.qPhys cfg.D
  simp only [Offset.StridesValid, Offset.maxOffset]
  refine ⟨?_, ?_, ?_, ?_, trivial⟩
  · have h1 : (cfg.T - 1) * cfg.D + (cfg.D - 1) * 1 < cfg.T * cfg.D := by
      have : (cfg.T - 1) * cfg.D + cfg.D = cfg.T * cfg.D := by
        cases hT' : cfg.T with
        | zero => omega
        | succ t => simp [Nat.succ_mul]
      omega
    have h2 : cfg.T * cfg.D ≤ cfg.qStrideH := Nat.mul_le_mul_right cfg.D hqPhys
    have h3 : (cfg.H - 1) * cfg.qStrideH + cfg.qStrideH = cfg.qStrideB := by
      rw [hqStrideB]
      cases hH' : cfg.H with
      | zero => omega
      | succ h => simp [Nat.succ_mul]
    omega
  · have h1 : (cfg.T - 1) * cfg.D + (cfg.D - 1) * 1 < cfg.T * cfg.D := by
      have : (cfg.T - 1) * cfg.D + cfg.D = cfg.T * cfg.D := by
        cases hT' : cfg.T with
        | zero => omega
        | succ t => simp [Nat.succ_mul]
      omega
    have h2 : cfg.T * cfg.D ≤ cfg.qStrideH := Nat.mul_le_mul_right cfg.D hqPhys
    omega
  · omega
  · omega

/-- Shared Triton `FA1Views4D` matching `TileLang.Forward.Config` strides and region names
`"Q"`, `"K"`, `"V"`, `"Output"`. -/
def attnFwdViews (cfg : Config) : FA1Views4D cfg.B cfg.H cfg.T cfg.T cfg.D where
  layout :=
    { qB := cfg.qStrideB, qH := cfg.qStrideH, qS := cfg.D, qD := 1
      kB := cfg.kvStrideB, kH := cfg.kvStrideH, kS := cfg.D, kD := 1
      vB := cfg.kvStrideB, vH := cfg.kvStrideH, vS := cfg.D, vD := 1
      oB := cfg.qStrideB, oH := cfg.qStrideH, oS := cfg.D, oD := 1
      hOValid := fwdLayout_valid cfg }
  qReg := "Q"
  kReg := "K"
  vReg := "V"
  outReg := "Output"

/-- Read logical tensor `Q` out of `s : BlockState` at `cfg`'s strided layout. -/
def fwdQOf (cfg : Config) (s : BlockState) : Tensor cfg.B cfg.H cfg.T cfg.D :=
  fun (bz, by_, row, d, _) => s.readMem "Q" (fwdQOff cfg bz by_ row.val d.val)

/-- Read logical tensor `K` out of `s : BlockState` at `cfg`'s strided layout. -/
def fwdKOf (cfg : Config) (s : BlockState) : Tensor cfg.B cfg.H cfg.T cfg.D :=
  fun (bz, by_, row, d, _) => s.readMem "K" (fwdKVOff cfg bz by_ row.val d.val)

/-- Read logical tensor `V` out of `s : BlockState` at `cfg`'s strided layout. -/
def fwdVOf (cfg : Config) (s : BlockState) : Tensor cfg.B cfg.H cfg.T cfg.D :=
  fun (bz, by_, row, d, _) => s.readMem "V" (fwdKVOff cfg bz by_ row.val d.val)

private theorem fwdViews_loaded (cfg : Config) (s : BlockState) :
    TensorView.loaded s (attnFwdViews cfg).qView (fwdQOf cfg s) ∧
    TensorView.loaded s (attnFwdViews cfg).kView (fwdKOf cfg s) ∧
    TensorView.loaded s (attnFwdViews cfg).vView (fwdVOf cfg s) := by
  refine ⟨?_, ?_, ?_⟩
  · intro ⟨bz, by_, row, d, u⟩
    simp [FA1Views4D.qView, FA1Layout4D.qView, FA1Layout4D.qStrides, attnFwdViews,
      TensorView.offset, Offset.strided, fwdQOf, fwdQOff]
  · intro ⟨bz, by_, row, d, u⟩
    simp [FA1Views4D.kView, FA1Layout4D.kView, FA1Layout4D.kStrides, attnFwdViews,
      TensorView.offset, Offset.strided, fwdKOf, fwdKVOff]
  · intro ⟨bz, by_, row, d, u⟩
    simp [FA1Views4D.vView, FA1Layout4D.vView, FA1Layout4D.vStrides, attnFwdViews,
      TensorView.offset, Offset.strided, fwdVOf, fwdKVOff]

/-- All valid in-bounds `(i, d)` output pairs owned by query CTA `bx`. -/
def fwdValidPairs (cfg : Config) (bx : Fin cfg.qBlocks) :
    List (Fin cfg.blockM × Fin cfg.D) :=
  ((List.finRange cfg.blockM).filter fun i => decide (bx.val * cfg.blockM + i.val < cfg.T)).flatMap
    fun i => (List.finRange cfg.D).map fun d => (i, d)

private theorem mem_fwdValidPairs_iff (cfg : Config) (bx : Fin cfg.qBlocks)
    (p : Fin cfg.blockM × Fin cfg.D) :
    p ∈ fwdValidPairs cfg bx ↔ bx.val * cfg.blockM + p.1.val < cfg.T := by
  rcases p with ⟨i, d⟩
  simp [fwdValidPairs]

private theorem fwdValidPairs_off_nodup (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H)
    (bx : Fin cfg.qBlocks) :
    ((fwdValidPairs cfg bx).map fun p =>
      fwdQOff cfg bz by_ (bx.val * cfg.blockM + p.1.val) p.2.val).Nodup := by
  have hPairNd : (fwdValidPairs cfg bx).Nodup := by
    unfold fwdValidPairs
    rw [List.nodup_flatMap]
    refine ⟨fun i _ => (List.nodup_finRange cfg.D).map (fun _ _ h => (Prod.mk.inj h).2), ?_⟩
    exact ((List.nodup_finRange cfg.blockM).filter _).pairwise_of_forall_ne fun i _ j _ hij => by
      intro x hx1 hx2
      rcases List.mem_map.mp hx1 with ⟨_, _, rfl⟩
      rcases List.mem_map.mp hx2 with ⟨_, _, h2⟩
      exact hij (Prod.mk.inj h2).1.symm
  refine hPairNd.map ?_
  intro ⟨i₁, d₁⟩ ⟨i₂, d₂⟩ heq
  simp only [fwdQOff] at heq
  have hd1 := d₁.isLt; have hd2 := d₂.isLt
  have hrest : (bx.val * cfg.blockM + i₁.val) * cfg.D + d₁.val =
      (bx.val * cfg.blockM + i₂.val) * cfg.D + d₂.val := by omega
  have hdiv : bx.val * cfg.blockM + i₁.val = bx.val * cfg.blockM + i₂.val := by
    have h1 := congrArg (· / cfg.D) hrest
    dsimp only at h1
    rw [Nat.mul_comm _ cfg.D, Nat.mul_comm _ cfg.D,
      Nat.mul_add_div cfg.hD, Nat.mul_add_div cfg.hD,
      Nat.div_eq_of_lt hd1, Nat.div_eq_of_lt hd2] at h1
    omega
  have hmod : d₁.val = d₂.val := by
    have h1 := congrArg (· % cfg.D) hrest
    dsimp only at h1
    rw [Nat.mul_comm _ cfg.D, Nat.mul_comm _ cfg.D,
      Nat.mul_add_mod, Nat.mul_add_mod, Nat.mod_eq_of_lt hd1, Nat.mod_eq_of_lt hd2] at h1
    exact h1
  have hi : i₁.val = i₂.val := by omega
  exact Prod.ext (Fin.ext hi) (Fin.ext hmod)

/-- Pure `.real` dot-product expression `∑ d, Q[bz, by_, row, d] * K[bz, by_, j, d]`. -/
def fwdDotOp (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (row : Nat) (j : Fin cfg.T) :
    Op .real [] :=
  (List.finRange cfg.D).foldl
    (fun acc (d : Fin cfg.D) =>
      .add .real .nil acc
        (.mul .real .nil
          (.load .real (.region "Q" (.constNat (fwdQOff cfg bz by_ row d.val))) .none)
          (.load .real (.region "K" (.constNat (fwdKVOff cfg bz by_ j.val d.val))) .none)))
    (.const 0)

/-- Pure `.real` causal unnormalized weight `exp (defaultScale D * (Q[row] · K[j]))`. -/
def fwdWeightOp (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (row : Nat) (j : Fin cfg.T) :
    Op .real [] :=
  .exp (.mul .real .nil (.const (defaultScale cfg.D)) (fwdDotOp cfg bz by_ row j))

/-- Pure `.real` exact causal SDPA expression for `(bz, by_, row, d)`. -/
def fwdSdpaOp (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (row : Nat) (d : Fin cfg.D) :
    Op .real [] :=
  let vis := (List.finRange cfg.T).filter fun j : Fin cfg.T => decide (j.val ≤ row)
  let num := vis.foldl
    (fun acc j =>
      .add .real .nil acc
        (.mul .real .nil (fwdWeightOp cfg bz by_ row j)
          (.load .real (.region "V" (.constNat (fwdKVOff cfg bz by_ j.val d.val))) .none)))
    (.const 0)
  let den := vis.foldl (fun acc j => .add .real .nil acc (fwdWeightOp cfg bz by_ row j)) (.const 0)
  .div .real .nil num den

private theorem evalOpR_fwdDotOp (R : RoundingModel) (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (row : Fin cfg.T) (j : Fin cfg.T) (s : BlockState) :
    evalOpR R (fwdDotOp cfg bz by_ row.val j) s =
      some (Tile.scalar (some (∑ d : Fin cfg.D,
        fwdQOf cfg s (bz, by_, row, d, ⟨⟩) * fwdKOf cfg s (bz, by_, j, d, ⟨⟩)))) := by
  have hf : ∀ d ∈ List.finRange cfg.D,
      evalOpR R (.mul .real .nil
        (.load .real (.region "Q" (.constNat (fwdQOff cfg bz by_ row.val d.val))) .none)
        (.load .real (.region "K" (.constNat (fwdKVOff cfg bz by_ j.val d.val))) .none)) s =
        some (Tile.scalar (some (fwdQOf cfg s (bz, by_, row, d, ⟨⟩) *
          fwdKOf cfg s (bz, by_, j, d, ⟨⟩)))) := by
    intro d _
    exact evalOpR_mulReal R (evalOpR_loadReal R "Q" _ s) (evalOpR_loadReal R "K" _ s)
  have h := evalOpR_foldl_add R s (List.finRange cfg.D) _ _ hf (.const 0) 0 (evalOpR_constReal R 0 s)
  simpa [fwdDotOp, sum_finRange_eq_univ] using h

private theorem evalOpR_fwdWeightOp (R : RoundingModel) (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (row : Fin cfg.T) (j : Fin cfg.T) (s : BlockState) :
    evalOpR R (fwdWeightOp cfg bz by_ row.val j) s =
      some (Tile.scalar (some (Real.exp (defaultScale cfg.D *
        ∑ d : Fin cfg.D, fwdQOf cfg s (bz, by_, row, d, ⟨⟩) * fwdKOf cfg s (bz, by_, j, d, ⟨⟩))))) := by
  unfold fwdWeightOp
  exact evalOpR_expReal R (evalOpR_mulReal R (evalOpR_constReal R _ s)
    (evalOpR_fwdDotOp R cfg bz by_ row j s))

private theorem evalOpR_fwdSdpaOp (R : RoundingModel) (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (row : Fin cfg.T) (d : Fin cfg.D) (s : BlockState) :
    evalOpR R (fwdSdpaOp cfg bz by_ row.val d) s =
      some (Tile.scalar (some (sdpa (fwdQOf cfg s) (fwdKOf cfg s) (fwdVOf cfg s) (bz, by_, row, d, ⟨⟩)))) := by
  unfold fwdSdpaOp
  dsimp only
  let w : Fin cfg.T → ℝ := fun j =>
    Real.exp (defaultScale cfg.D *
      ∑ k : Fin cfg.D, fwdQOf cfg s (bz, by_, row, k, ⟨⟩) * fwdKOf cfg s (bz, by_, j, k, ⟨⟩))
  have hNum := evalOpR_foldl_add R s
    ((List.finRange cfg.T).filter fun j : Fin cfg.T => decide (j.val ≤ row.val))
    (fun j => .mul .real .nil (fwdWeightOp cfg bz by_ row.val j)
      (.load .real (.region "V" (.constNat (fwdKVOff cfg bz by_ j.val d.val))) .none))
    (fun j => w j * fwdVOf cfg s (bz, by_, j, d, ⟨⟩))
    (fun j _ => evalOpR_mulReal R (evalOpR_fwdWeightOp R cfg bz by_ row j s)
      (evalOpR_loadReal R "V" _ s))
    (.const 0) 0 (evalOpR_constReal R 0 s)
  have hDen := evalOpR_foldl_add R s
    ((List.finRange cfg.T).filter fun j : Fin cfg.T => decide (j.val ≤ row.val))
    (fun j => fwdWeightOp cfg bz by_ row.val j) w
    (fun j _ => evalOpR_fwdWeightOp R cfg bz by_ row j s)
    (.const 0) 0 (evalOpR_constReal R 0 s)
  have hDiv := evalOpR_divReal R hNum hDen
  have hNumEq :
      (((List.finRange cfg.T).filter fun j : Fin cfg.T => decide (j.val ≤ row.val)).map
        fun j => w j * fwdVOf cfg s (bz, by_, j, d, ⟨⟩)).sum =
      ∑ j : Fin cfg.T, (if j.val ≤ row.val then w j else 0) * fwdVOf cfg s (bz, by_, j, d, ⟨⟩) := by
    rw [list_sum_filter_eq_ite]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hj : j.val ≤ row.val <;> simp [hj]
  have hDenEq :
      (((List.finRange cfg.T).filter fun j : Fin cfg.T => decide (j.val ≤ row.val)).map w).sum =
      ∑ j : Fin cfg.T, if j.val ≤ row.val then w j else 0 := by
    rw [list_sum_filter_eq_ite]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hj : j.val ≤ row.val <;> simp [hj]
  simp only [zero_add, hNumEq, hDenEq] at hDiv
  simpa [sdpa, masked, w] using hDiv

/-- Shared input-reading exact-real canonical `AlgKernel` for causal attention forward
on CTA `(bz, by_, bx)` under geometry `cfg`. -/
def attnFwdCanonAlg (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) :
    AlgKernel where
  inputs := ["Q", "K", "V"]
  outputs := ["Output"]
  body := (fwdValidPairs cfg bx).map fun p =>
    let row := bx.val * cfg.blockM + p.1.val
    .store .real [] (.region "Output" (.constNat (fwdQOff cfg bz by_ row p.2.val)))
      (fwdSdpaOp cfg bz by_ row p.2) .none

/-- Canonical final state produced by writing the CTA's exact causal SDPA outputs into `s`. -/
def attnFwdResultState (cfg : Config) (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (s : BlockState) : BlockState :=
  (fwdValidPairs cfg bx).foldl
    (fun st p =>
      let row := bx.val * cfg.blockM + p.1.val
      st.writeMem "Output" (fwdQOff cfg bz by_ row p.2.val)
        (if hrow : row < cfg.T then
          sdpa (fwdQOf cfg s) (fwdKOf cfg s) (fwdVOf cfg s) (bz, by_, ⟨row, hrow⟩, p.2, ⟨⟩)
         else 0))
    s

theorem attnFwdCanonAlg_execR (R : RoundingModel) (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks) (s : BlockState) :
    execR R (attnFwdCanonAlg cfg bz by_ bx) s = some (attnFwdResultState cfg bz by_ bx s) := by
  unfold execR attnFwdCanonAlg attnFwdResultState
  exact stepStmtsR_storeSeq_of_inputs R (fun r => r = "Q" ∨ r = "K" ∨ r = "V")
    (fwdValidPairs cfg bx)
    (fun _ => "Output")
    (fun p => fwdQOff cfg bz by_ (bx.val * cfg.blockM + p.1.val) p.2.val)
    (fun p => fwdSdpaOp cfg bz by_ (bx.val * cfg.blockM + p.1.val) p.2)
    (fun p =>
      if hrow : bx.val * cfg.blockM + p.1.val < cfg.T then
        sdpa (fwdQOf cfg s) (fwdKOf cfg s) (fwdVOf cfg s)
          (bz, by_, ⟨bx.val * cfg.blockM + p.1.val, hrow⟩, p.2, ⟨⟩)
      else 0)
    s
    (fun _ _ h => by rcases h with h | h | h <;> (dsimp only at h; simp at h))
    (fun p hp st hst => by
      have hrow : bx.val * cfg.blockM + p.1.val < cfg.T := (mem_fwdValidPairs_iff cfg bx p).mp hp
      dsimp only
      rw [dif_pos hrow]
      have hQeq : fwdQOf cfg st = fwdQOf cfg s := by
        funext ⟨b, h, r, d, u⟩
        exact hst "Q" (Or.inl rfl) _
      have hKeq : fwdKOf cfg st = fwdKOf cfg s := by
        funext ⟨b, h, r, d, u⟩
        exact hst "K" (Or.inr (Or.inl rfl)) _
      have hVeq : fwdVOf cfg st = fwdVOf cfg s := by
        funext ⟨b, h, r, d, u⟩
        exact hst "V" (Or.inr (Or.inr rfl)) _
      simpa [hQeq, hKeq, hVeq] using
        evalOpR_fwdSdpaOp R cfg bz by_ ⟨bx.val * cfg.blockM + p.1.val, hrow⟩ p.2 st)
    s (fun _ _ _ => rfl)

/-! ### Part 1A: Triton Attention Forward Frontend & `Projection` -/

/-- Triton causal attention forward launch descriptor for active query CTA `(bz, by_, bx)`. -/
structure TritonAttnFwdProg where
  cfg : Config
  bz : Fin cfg.B
  by_ : Fin cfg.H
  bx : Fin cfg.qBlocks
  hBxIn : bx.val * cfg.blockM < cfg.T

/-- Set CTA program IDs `[bx, by_, bz]` on `s : BlockState` for Triton attention forward. -/
def withFwdPids (p : TritonAttnFwdProg) (s : BlockState) : BlockState :=
  { s with pids := fun ax =>
      if ax = 0 then p.bx.val else if ax = 1 then p.by_.val else if ax = 2 then p.bz.val else 0 }

/-- Execute the landed Triton `Attention.Forward.kernel` on CTA `(bz, by_, bx)` and copy its
declared valid in-bounds `"Output"` cells onto `s`. -/
def runTritonAttnFwd (p : TritonAttnFwdProg) (s : BlockState) : Option BlockState :=
  let k := VeriTile.Bench.NanoGPT.Attention.Forward.kernel (attnFwdViews p.cfg)
    p.cfg.blockM p.cfg.D p.cfg.blockN p.cfg.kvBlocks
  (exec k.toAlgKernel (withFwdPids p s)).map fun finished =>
    (fwdValidPairs p.cfg p.bx).foldl
      (fun st pair =>
        let row := p.bx.val * p.cfg.blockM + pair.1.val
        let off := fwdQOff p.cfg p.bz p.by_ row pair.2.val
        st.writeMem "Output" off (finished.readMem "Output" off))
      s

/-- Signed-interface `FrontendSemantics` for landed Triton causal attention forward. -/
def tritonAttnFwdFrontend : FrontendSemantics TritonAttnFwdProg where
  inputs _ := ["Q", "K", "V"]
  outputs _ := ["Output"]
  run p _ s := runTritonAttnFwd p s

/-- `Projection` from Triton causal attention forward onto `attnFwdCanonAlg` (verifying
`Attention.Forward.projection_ok` and reusing `Attention.Forward.forward_correct`). -/
def tritonAttnFwdProjection : Projection tritonAttnFwdFrontend where
  lower p :=
    match (VeriTile.Bench.NanoGPT.Attention.Forward.kernel (attnFwdViews p.cfg)
      p.cfg.blockM p.cfg.D p.cfg.blockN p.cfg.kvBlocks).toAlgorithm? with
    | .ok _ => some (attnFwdCanonAlg p.cfg p.bz p.by_ p.bx)
    | .error _ => none
  ports p k hk := by
    rw [VeriTile.Bench.NanoGPT.Attention.Forward.projection_ok] at hk
    cases Option.some.inj hk
    exact ⟨rfl, rfl⟩
  adequate p k hk R s := by
    rw [VeriTile.Bench.NanoGPT.Attention.Forward.projection_ok] at hk
    cases Option.some.inj hk
    rw [attnFwdCanonAlg_execR]
    simp only [Option.map_some, tritonAttnFwdFrontend, runTritonAttnFwd]
    let s' := withFwdPids p s
    have hQ : fwdQOf p.cfg s' = fwdQOf p.cfg s := rfl
    have hK : fwdKOf p.cfg s' = fwdKOf p.cfg s := rfl
    have hV : fwdVOf p.cfg s' = fwdVOf p.cfg s := rfl
    have ⟨hqL, hkL, hvL⟩ := fwdViews_loaded p.cfg s'
    have hBatch : s'.pids 2 < p.cfg.B := by simp [s', withFwdPids, p.bz.isLt]
    have hHead : s'.pids 1 < p.cfg.H := by simp [s', withFwdPids, p.by_.isLt]
    have hCorr := fun (idx : TileIndex [p.cfg.blockM, p.cfg.D])
      (hrow : s'.pids 0 * p.cfg.blockM + idx.1.val < p.cfg.T) =>
      VeriTile.Bench.NanoGPT.Attention.Forward.forward_correct
        (M := p.cfg.blockM) (Bd := p.cfg.D) (Bk := p.cfg.blockN) (blocks := p.cfg.kvBlocks)
        p.cfg.hBN p.cfg.hT (by rw [Nat.mul_comm]; exact p.cfg.hKVCover) (le_refl p.cfg.D)
        (attnFwdViews p.cfg) (fwdQOf p.cfg s') (fwdKOf p.cfg s') (fwdVOf p.cfg s') s'
        hBatch hHead hqL hkL hvL idx hrow idx.2.1.isLt
    have hRow0 : s'.pids 0 * p.cfg.blockM + (⟨0, p.cfg.hBM⟩ : Fin p.cfg.blockM).val < p.cfg.T := by
      simpa [s', withFwdPids] using p.hBxIn
    obtain ⟨finished, hExec, _⟩ := hCorr (⟨0, p.cfg.hBM⟩, ⟨0, p.cfg.hD⟩, ⟨⟩) hRow0
    rw [hExec, Option.map_some, Option.map_some]
    congr 1
    apply congrArg BlockState.mem
    unfold attnFwdResultState
    symm
    apply foldl_congr_val
    intro pair hpair
    have hrow : p.bx.val * p.cfg.blockM + pair.1.val < p.cfg.T :=
      (mem_fwdValidPairs_iff p.cfg p.bx pair).mp hpair
    have hrow' : s'.pids 0 * p.cfg.blockM + pair.1.val < p.cfg.T := by
      simpa [s', withFwdPids] using hrow
    obtain ⟨f2, hExec2, hVal2⟩ := hCorr (pair.1, pair.2, ⟨⟩) hrow'
    have hfEq : f2 = finished := Option.some.inj (hExec2.symm.trans hExec)
    subst hfEq
    have hOffEq : (attnFwdViews p.cfg).outBlockOffsetD s' p.cfg.blockM p.cfg.D (pair.1, pair.2, ⟨⟩) =
        fwdQOff p.cfg p.bz p.by_ (p.bx.val * p.cfg.blockM + pair.1.val) pair.2.val := by
      simp [FA1Views4D.outBlockOffsetD, FA1Layout4D.outBlockOffsetD, attnFwdViews,
        s', withFwdPids, fwdQOff, Nat.add_mul]
      ring
    have hIdxEq :
        ((⟨s'.pids 2, hBatch⟩, ⟨s'.pids 1, hHead⟩, ⟨s'.pids 0 * p.cfg.blockM + pair.1.val, hrow'⟩,
          ⟨pair.2.val, pair.2.isLt⟩, PUnit.unit) : TileIndex [p.cfg.B, p.cfg.H, p.cfg.T, p.cfg.D]) =
        (p.bz, p.by_, ⟨p.bx.val * p.cfg.blockM + pair.1.val, hrow⟩, pair.2, PUnit.unit) := by
      refine Prod.ext (Fin.ext (by simp [s', withFwdPids])) ?_
      refine Prod.ext (Fin.ext (by simp [s', withFwdPids])) ?_
      refine Prod.ext (Fin.ext (by simp [s', withFwdPids])) ?_
      exact Prod.ext (Fin.ext rfl) rfl
    rw [dif_pos hrow, ← hOffEq]
    simpa [attnFwdViews, hQ, hK, hV, hIdxEq] using hVal2

/-! ### Part 1B: AST-Driven TileLang Attention Forward Frontend & `Projection` -/

/-- Lift `s : BlockState` to a single-rank `DistState` carrying all global `.fp16` cells for
TileLang causal attention forward. -/
def attnFwdBlockToDist (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then floatCell .fp16 (some (s.readMem p.region.name p.offset))
      else floatCell .fp32 (some 0) }

private theorem attnFwdBlockToDist_inputsLoaded (cfg : Config) (s : BlockState) :
    InputsLoaded cfg (attnFwdBlockToDist s) (fwdQOf cfg s) (fwdKOf cfg s) (fwdVOf cfg s) := by
  refine ⟨?_, ?_, ?_⟩
  · intro bz by_ row d _
    refine ⟨s.readMem "Q" (fwdQOff cfg bz by_ row d.val), ?_, fun _ => rfl⟩
    simp [attnFwdBlockToDist, Config.qGlobalAddr, fwdQOff]
  · intro bz by_ row d _
    refine ⟨s.readMem "K" (fwdKVOff cfg bz by_ row d.val), ?_, fun _ => rfl⟩
    simp [attnFwdBlockToDist, Config.kvGlobalAddr, fwdKVOff]
  · intro bz by_ row d _
    refine ⟨s.readMem "V" (fwdKVOff cfg bz by_ row d.val), ?_, fun _ => rfl⟩
    simp [attnFwdBlockToDist, Config.kvGlobalAddr, fwdKVOff]

/-- TileLang attention forward launch descriptor: carries an arbitrary `Program` AST and causal
flag executed directly through `evalFlashAttnProgram` (zero tag dispatch). -/
structure TileLangAttnFwdProg where
  prog : TileLang.Program
  isCausal : Bool
  cfg : Config
  bz : Fin cfg.B
  by_ : Fin cfg.H
  bx : Fin cfg.qBlocks

/-- Execute an arbitrary TileLang `Program` AST through `evalFlashAttnProgram` on CTA
`(bz, by_, bx)` and copy every valid in-bounds `"Output"` cell back into `s`. -/
def runTileLangAttnFwd (p : TileLangAttnFwdProg) (s : BlockState) : Option BlockState :=
  (evalFlashAttnProgram p.prog p.cfg p.isCausal p.bz p.by_ p.bx (attnFwdBlockToDist s)).map fun σFinal =>
    (fwdValidPairs p.cfg p.bx).foldl
      (fun st pair =>
        let row := p.bx.val * p.cfg.blockM + pair.1.val
        let off := fwdQOff p.cfg p.bz p.by_ row pair.2.val
        let v := WithBot.unbotD 0 (readFloat .fp16 (σFinal.cell (p.cfg.qGlobalAddr "Output" p.bz p.by_ row pair.2.val)))
        st.writeMem "Output" off v)
      s

/-- AST-driven `FrontendSemantics` for TileLang attention forward. -/
def tilelangAttnFwdFrontend : FrontendSemantics TileLangAttnFwdProg where
  inputs _ := ["Q", "K", "V"]
  outputs _ := ["Output"]
  run p _ s := runTileLangAttnFwd p s

/-- AST-driven `Projection` for TileLang causal attention forward: compiles `p.prog` with
`compileFlashAttn` and lowers to `attnFwdCanonAlg` ONLY when `p.isCausal = true` and the AST
compiles to `expectedCompiledFlashAttn`. -/
def tilelangAttnFwdProjection : Projection tilelangAttnFwdFrontend where
  lower p :=
    if p.isCausal && (compileFlashAttn p.prog == .ok expectedCompiledFlashAttn) then
      some (attnFwdCanonAlg p.cfg p.bz p.by_ p.bx)
    else none
  ports p k hk := by
    by_cases h : (p.isCausal && (compileFlashAttn p.prog == .ok expectedCompiledFlashAttn)) = true
    · simp only [h, ↓reduceIte, Option.some.injEq] at hk
      subst hk; exact ⟨rfl, rfl⟩
    · simp [h] at hk
  adequate p k hk R s := by
    by_cases h : (p.isCausal && (compileFlashAttn p.prog == .ok expectedCompiledFlashAttn)) = true
    · simp only [h, ↓reduceIte, Option.some.injEq] at hk
      subst hk
      obtain ⟨hCausal, hCompBeq⟩ := Bool.and_eq_true_iff.mp h
      have hcomp : compileFlashAttn p.prog = .ok expectedCompiledFlashAttn := beq_iff_eq.mp hCompBeq
      rw [attnFwdCanonAlg_execR]
      simp only [Option.map_some, tilelangAttnFwdFrontend, runTileLangAttnFwd, hCausal]
      have hEvalEq :
          evalFlashAttnProgram p.prog p.cfg true p.bz p.by_ p.bx (attnFwdBlockToDist s) =
            evalFlashAttnProgram flashattnProgram p.cfg true p.bz p.by_ p.bx (attnFwdBlockToDist s) := by
        unfold evalFlashAttnProgram
        rw [hcomp, compileFlashAttn_flashattnProgram]
      rw [hEvalEq]
      obtain ⟨σFinal, hRun, hOut, _⟩ :=
        flashattnProgram_causal_forward_cta_correct p.cfg p.bz p.by_ p.bx
          (fwdQOf p.cfg s) (fwdKOf p.cfg s) (fwdVOf p.cfg s) (attnFwdBlockToDist s)
          (attnFwdBlockToDist_inputsLoaded p.cfg s)
      rw [hRun, Option.map_some, Option.map_some]
      congr 1
      apply congrArg BlockState.mem
      unfold attnFwdResultState
      symm
      apply foldl_congr_val
      intro pair hpair
      have hrow : p.bx.val * p.cfg.blockM + pair.1.val < p.cfg.T :=
        (mem_fwdValidPairs_iff p.cfg p.bx pair).mp hpair
      rw [dif_pos hrow, hOut pair.1 pair.2 hrow]
      rfl
    · simp [h] at hk

/-! ### Part 1C: Headline Causal Attention Forward Equivalence Theorem -/

/-- **Headline Batch-2 Family 1A (`CrossFrontendEquiv` for Causal Attention Forward):**
For EVERY geometry `cfg : TileLang.Forward.Config`, EVERY active CTA `(bz, by_, bx)`
(`bx.val * cfg.blockM < cfg.T`), EVERY `RoundingModel R`, and EVERY `s : BlockState`,
landed Triton `Attention.Forward.kernel` and AST-driven TileLang `flashattnProgram` satisfy
frozen V2.1 `CrossFrontendEquiv` across every in-bounds output cell of `"Output"`. -/
theorem attentionForward_crossFrontend_equiv (cfg : Config)
    (bz : Fin cfg.B) (by_ : Fin cfg.H) (bx : Fin cfg.qBlocks)
    (hBxIn : bx.val * cfg.blockM < cfg.T)
    (R : RoundingModel) (s : BlockState) :
    CrossFrontendEquiv tritonAttnFwdProjection tilelangAttnFwdProjection
      ⟨cfg, bz, by_, bx, hBxIn⟩ ⟨flashattnProgram, true, cfg, bz, by_, bx⟩ R s := by
  have lp : tritonAttnFwdProjection.lower ⟨cfg, bz, by_, bx, hBxIn⟩ =
      some (attnFwdCanonAlg cfg bz by_ bx) := by
    simp [tritonAttnFwdProjection, VeriTile.Bench.NanoGPT.Attention.Forward.projection_ok]
  have rq : tilelangAttnFwdProjection.lower ⟨flashattnProgram, true, cfg, bz, by_, bx⟩ =
      some (attnFwdCanonAlg cfg bz by_ bx) := by
    simp [tilelangAttnFwdProjection, compileFlashAttn_flashattnProgram]
  exact crossFrontend_of_sameAlg tritonAttnFwdProjection tilelangAttnFwdProjection lp rq
    (attnFwdCanonAlg_execR R cfg bz by_ bx s)

/-! ### Part 1D: Discriminating Forward Negative Controls (`∀ P₂`) & Same-State Positive -/

/-- Shared discriminating start state for Attention Forward on `cfg4, CTA (0, 0, 1)` matching
`Forward.Check.q4, k4, v4, σ4` (`Q[0,0,i,0]=2`, `K[0,0,j,0]=[0,1,2,10]`, `V[0,0,j,0]=[1,3,5,100]`). -/
def attnFwdNegInit : BlockState where
  regs _ _ _ := none
  mem r off :=
    let s := off / 4
    let d := off % 4
    if r = "Q" then
      MemCell.real (if d = 0 then 2 else 0)
    else if r = "K" then
      MemCell.real (if d = 0 then (if s = 0 then 0 else if s = 1 then 1 else if s = 2 then 2 else 10) else 0)
    else if r = "V" then
      MemCell.real (if d = 0 then (if s = 0 then 1 else if s = 1 then 3 else if s = 2 then 5 else 100)
        else if d = 1 then (if s = 0 then 10 else if s = 1 then 20 else if s = 2 then 30 else 40)
        else 0)
    else MemCell.real 0
  pids _ := 0

private theorem attnFwdNegInit_qkv :
    fwdQOf Check.cfg4 attnFwdNegInit = Check.q4 ∧
    fwdKOf Check.cfg4 attnFwdNegInit = Check.k4 ∧
    fwdVOf Check.cfg4 attnFwdNegInit = Check.v4 := by
  have hdiv : ∀ (s d : Fin 4), (s.val * 4 + d.val) / 4 = s.val := fun s d => by omega
  have hmod : ∀ (s d : Fin 4), (s.val * 4 + d.val) % 4 = d.val := fun s d => by omega
  refine ⟨?_, ?_, ?_⟩
  · funext ⟨b, h, s, d, u⟩
    fin_cases b; fin_cases h
    simp [fwdQOf, fwdQOff, Check.cfg4, Config.qStrideB, Config.qStrideH, Config.qPhys,
      BlockState.readMem, attnFwdNegInit, hmod s d, Check.q4]
  · funext ⟨b, h, s, d, u⟩
    fin_cases b; fin_cases h; fin_cases s <;> fin_cases d <;>
      simp [fwdKOf, fwdKVOff, Check.cfg4, Config.kvStrideB, Config.kvStrideH, Config.kvPhys,
        BlockState.readMem, attnFwdNegInit, Check.k4]
  · funext ⟨b, h, s, d, u⟩
    fin_cases b; fin_cases h; fin_cases s <;> fin_cases d <;>
      simp [fwdVOf, fwdKVOff, Check.cfg4, Config.kvStrideB, Config.kvStrideH, Config.kvPhys,
        BlockState.readMem, attnFwdNegInit, Check.v4]

/-- Concrete CTA descriptor for `cfg4, (0, 0, 1)` (covers query rows `2` and `3`). -/
def attnFwdNegTritonProg : TritonAttnFwdProg :=
  ⟨Check.cfg4, 0, 0, 1, by decide⟩

/-- Running non-causal TileLang `flashattnProgram` (`isCausal = false`) genuinely succeeds on
`attnFwdNegInit` and writes `Output[0, 0, 2, 0] > 90` (attending to future key `j = 3`). -/
theorem attentionForward_noncausal_runs_on_negInit :
    ∃ u, tilelangAttnFwdFrontend.run ⟨flashattnProgram, false, Check.cfg4, 0, 0, 1⟩ .triv attnFwdNegInit = some u ∧
      u.readMem "Output" (fwdQOff Check.cfg4 0 0 2 0) =
        masked (fun _ _ => True) Check.q4 Check.k4 Check.v4 (0, 0, 2, 0, ⟨⟩) ∧
      (90 : ℝ) < u.readMem "Output" (fwdQOff Check.cfg4 0 0 2 0) := by
  have ⟨hQ, hK, hV⟩ := attnFwdNegInit_qkv
  obtain ⟨σNC, hRunNC, hOutNC⟩ :=
    tilelang_noncausal_forward_cta_correct Check.cfg4 0 0 1 Check.q4 Check.k4 Check.v4
      (attnFwdBlockToDist attnFwdNegInit)
      (by rw [← hQ, ← hK, ← hV]; exact attnFwdBlockToDist_inputsLoaded Check.cfg4 attnFwdNegInit)
  have hEvalNC : evalFlashAttnProgram flashattnProgram Check.cfg4 false 0 0 1
      (attnFwdBlockToDist attnFwdNegInit) = some σNC :=
    (flashattnProgram_eval_eq_runTileLangForward Check.cfg4 false 0 0 1 _).trans hRunNC
  let uNC : BlockState := (fwdValidPairs Check.cfg4 1).foldl
    (fun st pair =>
      let row := 1 * Check.cfg4.blockM + pair.1.val
      let off := fwdQOff Check.cfg4 0 0 row pair.2.val
      let v := WithBot.unbotD 0 (readFloat .fp16 (σNC.cell (Check.cfg4.qGlobalAddr "Output" 0 0 row pair.2.val)))
      st.writeMem "Output" off v)
    attnFwdNegInit
  refine ⟨uNC, ?_, ?_, ?_⟩
  · unfold tilelangAttnFwdFrontend runTileLangAttnFwd
    dsimp only
    rw [hEvalNC]
    rfl
  · have hmem : ((⟨0, by decide⟩, ⟨0, by decide⟩) : Fin Check.cfg4.blockM × Fin Check.cfg4.D) ∈
        fwdValidPairs Check.cfg4 1 :=
      (mem_fwdValidPairs_iff Check.cfg4 1 _).mpr (by decide)
    have hnd := fwdValidPairs_off_nodup Check.cfg4 0 0 1
    have hread := (foldl_writeMem_mem_of_nodup attnFwdNegInit (fwdValidPairs Check.cfg4 1) "Output"
      (fun pair => fwdQOff Check.cfg4 0 0 (1 * Check.cfg4.blockM + pair.1.val) pair.2.val)
      (fun pair => WithBot.unbotD 0 (readFloat .fp16
        (σNC.cell (Check.cfg4.qGlobalAddr "Output" 0 0 (1 * Check.cfg4.blockM + pair.1.val) pair.2.val))))
      hnd).1 (⟨0, by decide⟩, ⟨0, by decide⟩) hmem
    have hcell := hOutNC ⟨0, by decide⟩ ⟨0, by decide⟩ (by decide)
    change uNC.readMem "Output" (fwdQOff Check.cfg4 0 0 2 0) = _ at hread
    rw [hread]
    have haddr : (1 * Check.cfg4.blockM + (⟨0, by decide⟩ : Fin Check.cfg4.blockM).val) = 2 := rfl
    simpa [haddr] using congrArg (fun c => WithBot.unbotD 0 (readFloat .fp16 c)) hcell
  · have hmem : ((⟨0, by decide⟩, ⟨0, by decide⟩) : Fin Check.cfg4.blockM × Fin Check.cfg4.D) ∈
        fwdValidPairs Check.cfg4 1 :=
      (mem_fwdValidPairs_iff Check.cfg4 1 _).mpr (by decide)
    have hnd := fwdValidPairs_off_nodup Check.cfg4 0 0 1
    have hread := (foldl_writeMem_mem_of_nodup attnFwdNegInit (fwdValidPairs Check.cfg4 1) "Output"
      (fun pair => fwdQOff Check.cfg4 0 0 (1 * Check.cfg4.blockM + pair.1.val) pair.2.val)
      (fun pair => WithBot.unbotD 0 (readFloat .fp16
        (σNC.cell (Check.cfg4.qGlobalAddr "Output" 0 0 (1 * Check.cfg4.blockM + pair.1.val) pair.2.val))))
      hnd).1 (⟨0, by decide⟩, ⟨0, by decide⟩) hmem
    have hcell := hOutNC ⟨0, by decide⟩ ⟨0, by decide⟩ (by decide)
    have hgt90 : (90 : ℝ) < masked (fun _ _ => True) Check.q4 Check.k4 Check.v4 (0, 0, 2, 0, ⟨⟩) :=
      Check.witness_noncausal_negative_control.1
    change uNC.readMem "Output" (fwdQOff Check.cfg4 0 0 2 0) = _ at hread
    rw [hread]
    have hval : WithBot.unbotD 0 (readFloat .fp16
        (σNC.cell (Check.cfg4.qGlobalAddr "Output" 0 0 2 0))) =
        masked (fun _ _ => True) Check.q4 Check.k4 Check.v4 (0, 0, 2, 0, ⟨⟩) := by
      simpa using congrArg (fun c => WithBot.unbotD 0 (readFloat .fp16 c)) hcell
    simpa [hval] using hgt90

/-- **Universal (`∀ P₂`) Cross-Frontend Refutation for Attention Forward (Running Non-Causal Mismatch):**
For **every** `Projection P₂` of `tilelangAttnFwdFrontend`, non-causal `flashattnProgram` (`isCausal = false`)
is NOT `CrossFrontendEquiv` to Triton causal attention on `attnFwdNegInit` (`> 90` vs `< 5`). -/
theorem attentionForward_noncausal_not_crossFrontend
    (P₂ : Projection tilelangAttnFwdFrontend) :
    ¬ CrossFrontendEquiv tritonAttnFwdProjection P₂
        attnFwdNegTritonProg ⟨flashattnProgram, false, Check.cfg4, 0, 0, 1⟩ .triv attnFwdNegInit := by
  intro heq
  obtain ⟨u, huRun, huEq, hgt90⟩ := attentionForward_noncausal_runs_on_negInit
  have hTritonAd := tritonAttnFwdProjection.adequate attnFwdNegTritonProg
    (attnFwdCanonAlg Check.cfg4 0 0 1)
    (by simp [tritonAttnFwdProjection, attnFwdNegTritonProg,
      VeriTile.Bench.NanoGPT.Attention.Forward.projection_ok])
    .triv attnFwdNegInit
  rw [attnFwdCanonAlg_execR] at hTritonAd
  cases hTRun : tritonAttnFwdFrontend.run attnFwdNegTritonProg .triv attnFwdNegInit with
  | none => simp [hTRun] at hTritonAd
  | some t =>
    rw [hTRun, Option.map_some, Option.map_some] at hTritonAd
    have htMem : t.mem = (attnFwdResultState Check.cfg4 0 0 1 attnFwdNegInit).mem :=
      (Option.some.inj hTritonAd).symm
    have hAgree := crossFrontend_outputs_agree_of_run heq hTRun huRun ⟨0, by decide⟩
      (fwdQOff Check.cfg4 0 0 2 0)
    have hPort0 : (tritonAttnFwdFrontend.outputs attnFwdNegTritonProg).get ⟨0, by decide⟩ = "Output" := rfl
    rw [hPort0] at hAgree
    have hReadEq : t.readMem "Output" (fwdQOff Check.cfg4 0 0 2 0) =
        u.readMem "Output" (fwdQOff Check.cfg4 0 0 2 0) := by
      unfold BlockState.readMem
      exact congrArg (fun c => match c.readAs .real with | some (some x) => x | _ => 0) hAgree
    have hmem : ((⟨0, by decide⟩, ⟨0, by decide⟩) : Fin Check.cfg4.blockM × Fin Check.cfg4.D) ∈
        fwdValidPairs Check.cfg4 1 :=
      (mem_fwdValidPairs_iff Check.cfg4 1 _).mpr (by decide)
    have hnd := fwdValidPairs_off_nodup Check.cfg4 0 0 1
    have hTRead : t.readMem "Output" (fwdQOff Check.cfg4 0 0 2 0) =
        sdpa Check.q4 Check.k4 Check.v4 (0, 0, 2, 0, ⟨⟩) := by
      have hr : t.readMem "Output" (fwdQOff Check.cfg4 0 0 2 0) =
          (attnFwdResultState Check.cfg4 0 0 1 attnFwdNegInit).readMem "Output" (fwdQOff Check.cfg4 0 0 2 0) := by
        simp [BlockState.readMem, htMem]
      rw [hr]
      unfold attnFwdResultState
      have h1 := (foldl_writeMem_mem_of_nodup attnFwdNegInit (fwdValidPairs Check.cfg4 1) "Output"
        (fun pair => fwdQOff Check.cfg4 0 0 (1 * Check.cfg4.blockM + pair.1.val) pair.2.val)
        (fun pair => if hrow : 1 * Check.cfg4.blockM + pair.1.val < Check.cfg4.T then
          sdpa (fwdQOf Check.cfg4 attnFwdNegInit) (fwdKOf Check.cfg4 attnFwdNegInit)
            (fwdVOf Check.cfg4 attnFwdNegInit) (0, 0, ⟨1 * Check.cfg4.blockM + pair.1.val, hrow⟩, pair.2, ⟨⟩)
          else 0) hnd).1 (⟨0, by decide⟩, ⟨0, by decide⟩) hmem
      have ⟨hQ, hK, hV⟩ := attnFwdNegInit_qkv
      simpa [hQ, hK, hV] using h1
    have hlt5 : sdpa Check.q4 Check.k4 Check.v4 (0, 0, 2, 0, ⟨⟩) < 5 :=
      Check.witness_multi_tile_causal_forward.2.2.choose_spec.2.2.2.2.2.2.2.1
    rw [hTRead] at hReadEq
    linarith

/-- **Universal (`∀ P₂`) Cross-Frontend Refutation for Attention Forward (AST Mutation `mutFlashAttn_causalStrictGt`):**
Replacing `q_idx >= k_idx` by strict `q_idx > k_idx` in `flashattnProgram` causes `evalFlashAttnProgram`
to fail (`none`), refuting `CrossFrontendEquiv` for every `P₂` on `attnFwdNegInit`. -/
theorem attentionForward_mutStrictGt_not_crossFrontend
    (P₂ : Projection tilelangAttnFwdFrontend) :
    ¬ CrossFrontendEquiv tritonAttnFwdProjection P₂
        attnFwdNegTritonProg ⟨mutFlashAttn_causalStrictGt, true, Check.cfg4, 0, 0, 1⟩ .triv attnFwdNegInit := by
  intro heq
  obtain ⟨_, _, _, _, _, _, _, ⟨v, hv⟩, _⟩ := heq
  have hrej : (compileFlashAttn mutFlashAttn_causalStrictGt).isOk = false :=
    ast_mutations_rejected_in_kernel.1
  simp only [tilelangAttnFwdFrontend, runTileLangAttnFwd, evalFlashAttnProgram] at hv
  cases hc : compileFlashAttn mutFlashAttn_causalStrictGt with
  | error _ => rw [hc] at hv; simp at hv
  | ok _ => rw [hc] at hrej; simp [Except.isOk, Except.toBool] at hrej

/-- **Paired Passing Positive Witness on the EXACT Same `attnFwdNegInit`:**
On `attnFwdNegInit` (`cfg4, CTA (0, 0, 1)`), causal `flashattnProgram` (`isCausal = true`)
passes `CrossFrontendEquiv` against Triton causal attention! -/
theorem attentionForward_negInit_positive :
    CrossFrontendEquiv tritonAttnFwdProjection tilelangAttnFwdProjection
      attnFwdNegTritonProg ⟨flashattnProgram, true, Check.cfg4, 0, 0, 1⟩ .triv attnFwdNegInit :=
  attentionForward_crossFrontend_equiv Check.cfg4 0 0 1 (by decide) .triv attnFwdNegInit

end AttentionForward

/-! # PART 2: Causal Attention Backward (Triton ≡ TileLang) -/

section AttentionBackward

open VeriTile.Bench.NanoGPT.Attention.TileLang.Backward
open VeriTile.Bench.NanoGPT.Attention.CausalEvents (Regions Tensors Inputs rowOff blockOff distinct)

/-- Concrete region names shared between Triton backward (`CausalEvents.Regions`) and TileLang
backward (`"Q", "K", "V", "dO", "lse", "dQ", "dK", "dV"`). -/
def attnBwdRegions : Regions where
  q := "Q"
  k := "K"
  v := "V"
  dO := "dO"
  lse := "lse"
  dQ := "dQ"
  dK := "dK"
  dV := "dV"

private theorem attnBwdRegions_distinct : distinct attnBwdRegions := by
  simp [distinct, attnBwdRegions]

/-- Read 4D tensor (`B = 1, H = 1`) from `s : BlockState` at dense row-major offset `row * D + d`. -/
def bwdRead4D (T D : Nat) (reg : RegionName) (s : BlockState) : Tensor 1 1 T D :=
  fun (_, _, row, d, _) => s.readMem reg (row.val * D + d.val)

/-- Read 3D natural-log `lse` (`B = 1, H = 1`) from `s : BlockState` at offset `row`. -/
def bwdReadLSE3D (T : Nat) (s : BlockState) : TileIndex [1, 1, T] → ℝ :=
  fun (_, _, row, _) => s.readMem "lse" row.val

/-- Build Triton `CausalEvents.Tensors` from `s : BlockState` for geometry `cfg` (`B = 1, H = 1`). -/
def bwdTensorsOf (cfg : BwdConfig) (s : BlockState) :
    Tensors cfg.T cfg.D cfg.blockM cfg.kvBlocks where
  q := fun (i, d, _) => s.readMem "Q" (i.val * cfg.D + d.val)
  k := fun (j, d, _) => s.readMem "K" (j.val * cfg.D + d.val)
  v := fun (j, d, _) => s.readMem "V" (j.val * cfg.D + d.val)
  dO := fun (i, d, _) => s.readMem "dO" (i.val * cfg.D + d.val)
  lse := fun i => s.readMem "lse" i.val
  scale := defaultScale cfg.D

private theorem bwdTensorsOf_inputs (cfg : BwdConfig) (s : BlockState) :
    Inputs attnBwdRegions (bwdTensorsOf cfg s) s := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro ⟨i, d, _⟩; simp [bwdTensorsOf, attnBwdRegions, rowOff, Offset.rowMajor2D, Offset.strided]
  · intro ⟨j, d, _⟩; simp [bwdTensorsOf, attnBwdRegions, rowOff, Offset.rowMajor2D, Offset.strided]
  · intro ⟨j, d, _⟩; simp [bwdTensorsOf, attnBwdRegions, rowOff, Offset.rowMajor2D, Offset.strided]
  · intro ⟨i, d, _⟩; simp [bwdTensorsOf, attnBwdRegions, rowOff, Offset.rowMajor2D, Offset.strided]
  · intro ⟨i, _⟩; simp [bwdTensorsOf, attnBwdRegions]

/-- Precondition required by both Triton `Attention.Backward.backward_correct` and TileLang
`compiled_causal_backward_correct`: every `"dQ"` cell in `[0, T * D)` starts at `0`. -/
def bwdDQZero (T D : Nat) (s : BlockState) : Prop :=
  ∀ (i : Fin T) (d : Fin D), s.readMem "dQ" (i.val * D + d.val) = 0

/-- All `(row, d)` pairs of `[T, D]` in canonical order. -/
def bwdPairs (T D : Nat) : List (Fin T × Fin D) :=
  (List.finRange T).flatMap fun i => (List.finRange D).map fun d => (i, d)

private theorem mem_bwdPairs (T D : Nat) (p : Fin T × Fin D) : p ∈ bwdPairs T D := by
  simp [bwdPairs]

private theorem bwdPairs_off_nodup (T D : Nat) (hD : 0 < D) :
    ((bwdPairs T D).map fun p => p.1.val * D + p.2.val).Nodup := by
  have hPairNd : (bwdPairs T D).Nodup := by
    unfold bwdPairs
    rw [List.nodup_flatMap]
    refine ⟨fun i _ => (List.nodup_finRange D).map (fun _ _ h => (Prod.mk.inj h).2), ?_⟩
    exact (List.nodup_finRange T).pairwise_of_forall_ne fun i _ j _ hij => by
      intro x hx1 hx2
      rcases List.mem_map.mp hx1 with ⟨_, _, rfl⟩
      rcases List.mem_map.mp hx2 with ⟨_, _, h2⟩
      exact hij (Prod.mk.inj h2).1.symm
  refine hPairNd.map ?_
  intro ⟨i₁, d₁⟩ ⟨i₂, d₂⟩ heq
  have hd1 := d₁.isLt; have hd2 := d₂.isLt
  have hdiv : i₁.val = i₂.val := by
    have h1 := congrArg (· / D) heq
    dsimp only at h1
    rw [Nat.mul_comm _ D, Nat.mul_comm _ D,
      Nat.mul_add_div hD, Nat.mul_add_div hD, Nat.div_eq_of_lt hd1, Nat.div_eq_of_lt hd2] at h1
    omega
  have hmod : d₁.val = d₂.val := by
    have h1 := congrArg (· % D) heq
    dsimp only at h1
    rw [Nat.mul_comm _ D, Nat.mul_comm _ D,
      Nat.mul_add_mod, Nat.mul_add_mod, Nat.mod_eq_of_lt hd1, Nat.mod_eq_of_lt hd2] at h1
    exact h1
  exact Prod.ext (Fin.ext hdiv) (Fin.ext hmod)

/-- Guard statements checking `s.readMem "dQ" (i * D + d) = 0` for every `(i, d) ∈ bwdPairs T D`
using rounding-model-independent `.le .real` comparisons (`x ≤ 0 ∧ 0 ≤ x`). -/
def bwdDQZeroGuardStmts (T D : Nat) : List Stmt :=
  (bwdPairs T D).map fun p =>
    let x := Op.load .real (.region "dQ" (.constNat (p.1.val * D + p.2.val))) .none
    .ifThenElse (.le .real .nil x (.const 0))
      [.ifThenElse (.le .real .nil (.const 0) x) [] [failStmt]]
      [failStmt]

private theorem stepStmtsR_bwdDQZeroGuard (R : RoundingModel) (T D : Nat) (s : BlockState) :
    open Classical in
    stepStmtsR R (bwdDQZeroGuardStmts T D) s =
      if bwdDQZero T D s then some s else none := by
  classical
  have hgen : ∀ l : List (Fin T × Fin D),
      stepStmtsR R (l.map fun p =>
        let x := Op.load .real (.region "dQ" (.constNat (p.1.val * D + p.2.val))) .none
        Stmt.ifThenElse (.le .real .nil x (.const 0))
          [.ifThenElse (.le .real .nil (.const 0) x) [] [failStmt]]
          [failStmt]) s =
      if ∀ p ∈ l, s.readMem "dQ" (p.1.val * D + p.2.val) = 0 then some s else none := by
    intro l
    induction l with
    | nil => simp [stepStmtsR]
    | cons p tl ih =>
      simp only [List.map_cons, stepStmtsR]
      have hload := evalOpR_loadReal R "dQ" (p.1.val * D + p.2.val) s
      have hzero := evalOpR_constReal R 0 s
      have hle1 := evalOpR_leReal R hload hzero
      have hle2 := evalOpR_leReal R hzero hload
      by_cases hp : s.readMem "dQ" (p.1.val * D + p.2.val) = 0
      · have h1 : decide (s.readMem "dQ" (p.1.val * D + p.2.val) ≤ 0) = true := by
          rw [hp]; exact decide_eq_true (le_refl (0 : ℝ))
        have h2 : decide (0 ≤ s.readMem "dQ" (p.1.val * D + p.2.val)) = true := by
          rw [hp]; exact decide_eq_true (le_refl (0 : ℝ))
        have hstepOk : stepStmtR R
            (Stmt.ifThenElse (.le .real .nil
                (.load .real (.region "dQ" (.constNat (p.1.val * D + p.2.val))) .none) (.const 0))
              [.ifThenElse (.le .real .nil (.const 0)
                (.load .real (.region "dQ" (.constNat (p.1.val * D + p.2.val))) .none)) [] [failStmt]]
              [failStmt]) s = some s := by
          simp [-Tile.scalar_eta, stepStmtR, hle1, h1, Tile.scalar, stepStmtsR, hle2, h2]
        rw [hstepOk]
        dsimp only
        rw [ih]
        by_cases htl : ∀ q ∈ tl, s.readMem "dQ" (q.1.val * D + q.2.val) = 0
        · rw [if_pos htl, if_pos (by intro q hq; rcases List.mem_cons.mp hq with rfl | hq'; exact hp; exact htl q hq')]
        · rw [if_neg htl, if_neg (fun hall => htl fun q hq => hall q (List.mem_cons_of_mem p hq))]
      · have hneq : ¬ (s.readMem "dQ" (p.1.val * D + p.2.val) ≤ 0 ∧
            0 ≤ s.readMem "dQ" (p.1.val * D + p.2.val)) :=
          fun ⟨h1, h2⟩ => hp (le_antisymm h1 h2)
        have hfail : stepStmtR R
            (Stmt.ifThenElse (.le .real .nil
                (.load .real (.region "dQ" (.constNat (p.1.val * D + p.2.val))) .none) (.const 0))
              [.ifThenElse (.le .real .nil (.const 0)
                (.load .real (.region "dQ" (.constNat (p.1.val * D + p.2.val))) .none)) [] [failStmt]]
              [failStmt]) s = none := by
          by_cases h1 : s.readMem "dQ" (p.1.val * D + p.2.val) ≤ 0
          · have h2 : ¬ (0 ≤ s.readMem "dQ" (p.1.val * D + p.2.val)) := fun h => hneq ⟨h1, h⟩
            have hd1 : decide (s.readMem "dQ" (p.1.val * D + p.2.val) ≤ 0) = true := decide_eq_true h1
            have hd2 : decide (0 ≤ s.readMem "dQ" (p.1.val * D + p.2.val)) = false := decide_eq_false h2
            simp [-Tile.scalar_eta, stepStmtR, hle1, hd1, Tile.scalar, stepStmtsR, hle2, hd2, stepStmtR_failStmt]
          · have hd1 : decide (s.readMem "dQ" (p.1.val * D + p.2.val) ≤ 0) = false := decide_eq_false h1
            simp [-Tile.scalar_eta, stepStmtR, hle1, hd1, Tile.scalar, stepStmtsR, stepStmtR_failStmt]
        rw [hfail]
        dsimp only
        rw [if_neg (fun hall => hp (hall p List.mem_cons_self))]
  unfold bwdDQZeroGuardStmts
  rw [hgen (bwdPairs T D)]
  have hiff : (∀ p ∈ bwdPairs T D, s.readMem "dQ" (p.1.val * D + p.2.val) = 0) ↔ bwdDQZero T D s := by
    constructor
    · intro h i d; exact h (i, d) (mem_bwdPairs T D (i, d))
    · intro h ⟨i, d⟩ _; exact h i d
  by_cases hb : bwdDQZero T D s
  · rw [if_pos (hiff.mpr hb), if_pos hb]
  · rw [if_neg (fun h => hb (hiff.mp h)), if_neg hb]

/-! ### Pure `.real` Input-Reading Canonical Backward Expressions -/

def bwdDotOp (D : Nat) (r₁ r₂ : RegionName) (i j : Nat) : Op .real [] :=
  (List.finRange D).foldl
    (fun acc (d : Fin D) =>
      .add .real .nil acc
        (.mul .real .nil
          (.load .real (.region r₁ (.constNat (i * D + d.val))) .none)
          (.load .real (.region r₂ (.constNat (j * D + d.val))) .none)))
    (.const 0)

def bwdProbOp (T D : Nat) (i j : Fin T) : Op .real [] :=
  if j.val ≤ i.val then
    .exp (.sub .real .nil
      (.mul .real .nil (.const (defaultScale D)) (bwdDotOp D "Q" "K" i.val j.val))
      (.load .real (.region "lse" (.constNat i.val)) .none))
  else .const 0

def bwdDPOp (D : Nat) (i j : Nat) : Op .real [] :=
  bwdDotOp D "dO" "V" i j

def bwdRowCorrOp (T D : Nat) (i : Fin T) : Op .real [] :=
  (List.finRange T).foldl
    (fun acc (j : Fin T) => .add .real .nil acc (.mul .real .nil (bwdProbOp T D i j) (bwdDPOp D i.val j.val)))
    (.const 0)

def bwdDSOp (T D : Nat) (i j : Fin T) : Op .real [] :=
  .mul .real .nil (bwdProbOp T D i j) (.sub .real .nil (bwdDPOp D i.val j.val) (bwdRowCorrOp T D i))

def bwdDQOp (T D : Nat) (i : Fin T) (d : Fin D) : Op .real [] :=
  .mul .real .nil (.const (defaultScale D))
    ((List.finRange T).foldl
      (fun acc (j : Fin T) =>
        .add .real .nil acc
          (.mul .real .nil (bwdDSOp T D i j) (.load .real (.region "K" (.constNat (j.val * D + d.val))) .none)))
      (.const 0))

def bwdDKOp (T D : Nat) (j : Fin T) (d : Fin D) : Op .real [] :=
  .mul .real .nil (.const (defaultScale D))
    ((List.finRange T).foldl
      (fun acc (i : Fin T) =>
        .add .real .nil acc
          (.mul .real .nil (bwdDSOp T D i j) (.load .real (.region "Q" (.constNat (i.val * D + d.val))) .none)))
      (.const 0))

def bwdDVOp (T D : Nat) (j : Fin T) (d : Fin D) : Op .real [] :=
  (List.finRange T).foldl
    (fun acc (i : Fin T) =>
      .add .real .nil acc
        (.mul .real .nil (bwdProbOp T D i j) (.load .real (.region "dO" (.constNat (i.val * D + d.val))) .none)))
    (.const 0)

private theorem evalOpR_bwdDotOp (R : RoundingModel) (D : Nat) (r₁ r₂ : RegionName)
    (i j : Nat) (s : BlockState) :
    evalOpR R (bwdDotOp D r₁ r₂ i j) s =
      some (Tile.scalar (some (∑ d : Fin D, s.readMem r₁ (i * D + d.val) * s.readMem r₂ (j * D + d.val)))) := by
  have hf : ∀ d ∈ List.finRange D,
      evalOpR R (.mul .real .nil
        (.load .real (.region r₁ (.constNat (i * D + d.val))) .none)
        (.load .real (.region r₂ (.constNat (j * D + d.val))) .none)) s =
        some (Tile.scalar (some (s.readMem r₁ (i * D + d.val) * s.readMem r₂ (j * D + d.val)))) :=
    fun d _ => evalOpR_mulReal R (evalOpR_loadReal R r₁ _ s) (evalOpR_loadReal R r₂ _ s)
  have h := evalOpR_foldl_add R s (List.finRange D) _ _ hf (.const 0) 0 (evalOpR_constReal R 0 s)
  simpa [bwdDotOp, sum_finRange_eq_univ] using h

private theorem evalOpR_bwdProbOp (R : RoundingModel) (T D : Nat) (i j : Fin T) (s : BlockState) :
    evalOpR R (bwdProbOp T D i j) s =
      some (Tile.scalar (some (probabilityMasked (fun a b => decide (b.val ≤ a.val))
        (sliceBH (bwdRead4D T D "Q" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (sliceBH (bwdRead4D T D "K" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (sliceBHLSE (bwdReadLSE3D T s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (defaultScale D) i j))) := by
  unfold bwdProbOp probabilityMasked probability StreamingAccumulator.scaledScore
    sliceBH sliceBHLSE bwdRead4D bwdReadLSE3D
  by_cases hj : j.val ≤ i.val
  · simp only [hj, ↓reduceIte, decide_true]
    have hdot := evalOpR_bwdDotOp R D "Q" "K" i.val j.val s
    have hsc := evalOpR_mulReal R (evalOpR_constReal R (defaultScale D) s) hdot
    have hlse := evalOpR_loadReal R "lse" i.val s
    exact evalOpR_expReal R (evalOpR_subReal R hsc hlse)
  · simp only [hj, ↓reduceIte, decide_false]
    exact evalOpR_constReal R 0 s

private theorem evalOpR_bwdDPOp (R : RoundingModel) (T D : Nat) (i j : Fin T) (s : BlockState) :
    evalOpR R (bwdDPOp D i.val j.val) s =
      some (Tile.scalar (some (dP
        (sliceBH (bwdRead4D T D "V" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (sliceBH (bwdRead4D T D "dO" s) ⟨0, by decide⟩ ⟨0, by decide⟩) i j))) := by
  unfold bwdDPOp dP sliceBH bwdRead4D
  exact evalOpR_bwdDotOp R D "dO" "V" i.val j.val s

private theorem evalOpR_bwdRowCorrOp (R : RoundingModel) (T D : Nat) (i : Fin T) (s : BlockState) :
    evalOpR R (bwdRowCorrOp T D i) s =
      some (Tile.scalar (some (rowCorrectionMasked (fun a b => decide (b.val ≤ a.val))
        (sliceBH (bwdRead4D T D "Q" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (sliceBH (bwdRead4D T D "K" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (sliceBH (bwdRead4D T D "V" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (sliceBH (bwdRead4D T D "dO" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (sliceBHLSE (bwdReadLSE3D T s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (defaultScale D) i))) := by
  have hf : ∀ j ∈ List.finRange T,
      evalOpR R (.mul .real .nil (bwdProbOp T D i j) (bwdDPOp D i.val j.val)) s =
        some (Tile.scalar (some (
          probabilityMasked (fun a b => decide (b.val ≤ a.val))
            (sliceBH (bwdRead4D T D "Q" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBH (bwdRead4D T D "K" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBHLSE (bwdReadLSE3D T s) ⟨0, by decide⟩ ⟨0, by decide⟩) (defaultScale D) i j *
          dP (sliceBH (bwdRead4D T D "V" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBH (bwdRead4D T D "dO" s) ⟨0, by decide⟩ ⟨0, by decide⟩) i j))) :=
    fun j _ => evalOpR_mulReal R (evalOpR_bwdProbOp R T D i j s) (evalOpR_bwdDPOp R T D i j s)
  have h := evalOpR_foldl_add R s (List.finRange T) _ _ hf (.const 0) 0 (evalOpR_constReal R 0 s)
  simpa [bwdRowCorrOp, rowCorrectionMasked, sum_finRange_eq_univ] using h

private theorem evalOpR_bwdDSOp (R : RoundingModel) (T D : Nat) (i j : Fin T) (s : BlockState) :
    evalOpR R (bwdDSOp T D i j) s =
      some (Tile.scalar (some (dSMasked (fun a b => decide (b.val ≤ a.val))
        (sliceBH (bwdRead4D T D "Q" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (sliceBH (bwdRead4D T D "K" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (sliceBH (bwdRead4D T D "V" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (sliceBH (bwdRead4D T D "dO" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (sliceBHLSE (bwdReadLSE3D T s) ⟨0, by decide⟩ ⟨0, by decide⟩)
        (defaultScale D) i j))) := by
  unfold bwdDSOp dSMasked
  exact evalOpR_mulReal R (evalOpR_bwdProbOp R T D i j s)
    (evalOpR_subReal R (evalOpR_bwdDPOp R T D i j s) (evalOpR_bwdRowCorrOp R T D i s))

private theorem evalOpR_bwdDQOp (R : RoundingModel) (T D : Nat) (i : Fin T) (d : Fin D) (s : BlockState) :
    evalOpR R (bwdDQOp T D i d) s =
      some (Tile.scalar (some (
        (attentionBackwardReal4DCausal (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s)
          (bwdRead4D T D "V" s) (bwdRead4D T D "dO" s) (bwdReadLSE3D T s)
          (defaultScale D)).dQ (⟨0, by decide⟩, ⟨0, by decide⟩, i, d, ⟨⟩)))) := by
  unfold bwdDQOp
  have hf : ∀ j ∈ List.finRange T,
      evalOpR R (.mul .real .nil (bwdDSOp T D i j)
        (.load .real (.region "K" (.constNat (j.val * D + d.val))) .none)) s =
        some (Tile.scalar (some (
          dSMasked (fun a b => decide (b.val ≤ a.val))
            (sliceBH (bwdRead4D T D "Q" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBH (bwdRead4D T D "K" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBH (bwdRead4D T D "V" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBH (bwdRead4D T D "dO" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBHLSE (bwdReadLSE3D T s) ⟨0, by decide⟩ ⟨0, by decide⟩) (defaultScale D) i j *
          s.readMem "K" (j.val * D + d.val)))) :=
    fun j _ => evalOpR_mulReal R (evalOpR_bwdDSOp R T D i j s) (evalOpR_loadReal R "K" _ s)
  have hsum := evalOpR_foldl_add R s (List.finRange T) _ _ hf (.const 0) 0 (evalOpR_constReal R 0 s)
  have hmul := evalOpR_mulReal R (evalOpR_constReal R (defaultScale D) s) hsum
  simpa [attentionBackwardReal4DCausal, attentionBackwardReal4DMasked,
    attentionBackwardRealMasked, sliceBH, bwdRead4D, sum_finRange_eq_univ] using hmul

private theorem evalOpR_bwdDKOp (R : RoundingModel) (T D : Nat) (j : Fin T) (d : Fin D) (s : BlockState) :
    evalOpR R (bwdDKOp T D j d) s =
      some (Tile.scalar (some (
        (attentionBackwardReal4DCausal (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s)
          (bwdRead4D T D "V" s) (bwdRead4D T D "dO" s) (bwdReadLSE3D T s)
          (defaultScale D)).dK (⟨0, by decide⟩, ⟨0, by decide⟩, j, d, ⟨⟩)))) := by
  unfold bwdDKOp
  have hf : ∀ i ∈ List.finRange T,
      evalOpR R (.mul .real .nil (bwdDSOp T D i j)
        (.load .real (.region "Q" (.constNat (i.val * D + d.val))) .none)) s =
        some (Tile.scalar (some (
          dSMasked (fun a b => decide (b.val ≤ a.val))
            (sliceBH (bwdRead4D T D "Q" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBH (bwdRead4D T D "K" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBH (bwdRead4D T D "V" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBH (bwdRead4D T D "dO" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBHLSE (bwdReadLSE3D T s) ⟨0, by decide⟩ ⟨0, by decide⟩) (defaultScale D) i j *
          s.readMem "Q" (i.val * D + d.val)))) :=
    fun i _ => evalOpR_mulReal R (evalOpR_bwdDSOp R T D i j s) (evalOpR_loadReal R "Q" _ s)
  have hsum := evalOpR_foldl_add R s (List.finRange T) _ _ hf (.const 0) 0 (evalOpR_constReal R 0 s)
  have hmul := evalOpR_mulReal R (evalOpR_constReal R (defaultScale D) s) hsum
  simpa [attentionBackwardReal4DCausal, attentionBackwardReal4DMasked,
    attentionBackwardRealMasked, sliceBH, bwdRead4D, sum_finRange_eq_univ] using hmul

private theorem evalOpR_bwdDVOp (R : RoundingModel) (T D : Nat) (j : Fin T) (d : Fin D) (s : BlockState) :
    evalOpR R (bwdDVOp T D j d) s =
      some (Tile.scalar (some (
        (attentionBackwardReal4DCausal (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s)
          (bwdRead4D T D "V" s) (bwdRead4D T D "dO" s) (bwdReadLSE3D T s)
          (defaultScale D)).dV (⟨0, by decide⟩, ⟨0, by decide⟩, j, d, ⟨⟩)))) := by
  unfold bwdDVOp
  have hf : ∀ i ∈ List.finRange T,
      evalOpR R (.mul .real .nil (bwdProbOp T D i j)
        (.load .real (.region "dO" (.constNat (i.val * D + d.val))) .none)) s =
        some (Tile.scalar (some (
          probabilityMasked (fun a b => decide (b.val ≤ a.val))
            (sliceBH (bwdRead4D T D "Q" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBH (bwdRead4D T D "K" s) ⟨0, by decide⟩ ⟨0, by decide⟩)
            (sliceBHLSE (bwdReadLSE3D T s) ⟨0, by decide⟩ ⟨0, by decide⟩) (defaultScale D) i j *
          s.readMem "dO" (i.val * D + d.val)))) :=
    fun i _ => evalOpR_mulReal R (evalOpR_bwdProbOp R T D i j s) (evalOpR_loadReal R "dO" _ s)
  have hsum := evalOpR_foldl_add R s (List.finRange T) _ _ hf (.const 0) 0 (evalOpR_constReal R 0 s)
  simpa [attentionBackwardReal4DCausal, attentionBackwardReal4DMasked,
    attentionBackwardRealMasked, sliceBH, bwdRead4D, sum_finRange_eq_univ] using hsum

/-- Shared input-reading exact-real canonical `AlgKernel` for causal attention backward
on a single `(batch = 1, head = 1)` slice of shape `[T, D]`. Guarded by `dQ = 0`. -/
def attnBwdCanonAlg (T D : Nat) : AlgKernel where
  inputs := ["Q", "K", "V", "dO", "lse"]
  outputs := ["dQ", "dK", "dV"]
  body :=
    bwdDQZeroGuardStmts T D ++
    ((bwdPairs T D).map fun p =>
      .store .real [] (.region "dQ" (.constNat (p.1.val * D + p.2.val))) (bwdDQOp T D p.1 p.2) .none) ++
    ((bwdPairs T D).map fun p =>
      .store .real [] (.region "dK" (.constNat (p.1.val * D + p.2.val))) (bwdDKOp T D p.1 p.2) .none) ++
    ((bwdPairs T D).map fun p =>
      .store .real [] (.region "dV" (.constNat (p.1.val * D + p.2.val))) (bwdDVOp T D p.1 p.2) .none)

/-- Write `(dQ, dK, dV)` gradient tables into `s : BlockState` at dense `[T, D]` offsets. -/
def writeBwdGrads (T D : Nat) (s : BlockState)
    (dQFn dKFn dVFn : Fin T → Fin D → ℝ) : BlockState :=
  let s1 := (bwdPairs T D).foldl (fun st p => st.writeMem "dQ" (p.1.val * D + p.2.val) (dQFn p.1 p.2)) s
  let s2 := (bwdPairs T D).foldl (fun st p => st.writeMem "dK" (p.1.val * D + p.2.val) (dKFn p.1 p.2)) s1
  (bwdPairs T D).foldl (fun st p => st.writeMem "dV" (p.1.val * D + p.2.val) (dVFn p.1 p.2)) s2

/-- Canonical causal backward result state on `s : BlockState`. -/
def attnBwdResultState (T D : Nat) (s : BlockState) : BlockState :=
  let bw := attentionBackwardReal4DCausal (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s)
    (bwdRead4D T D "V" s) (bwdRead4D T D "dO" s) (bwdReadLSE3D T s) (defaultScale D)
  writeBwdGrads T D s
    (fun i d => bw.dQ (⟨0, by decide⟩, ⟨0, by decide⟩, i, d, ⟨⟩))
    (fun j d => bw.dK (⟨0, by decide⟩, ⟨0, by decide⟩, j, d, ⟨⟩))
    (fun j d => bw.dV (⟨0, by decide⟩, ⟨0, by decide⟩, j, d, ⟨⟩))

theorem attnBwdCanonAlg_execR (R : RoundingModel) (T D : Nat) (s : BlockState) :
    open Classical in
    execR R (attnBwdCanonAlg T D) s =
      if bwdDQZero T D s then some (attnBwdResultState T D s) else none := by
  classical
  unfold execR attnBwdCanonAlg
  rw [stepStmtsR_append_local, stepStmtsR_append_local, stepStmtsR_append_local]
  rw [stepStmtsR_bwdDQZeroGuard]
  by_cases h0 : bwdDQZero T D s
  · rw [if_pos h0, if_pos h0, Option.bind_some]
    let bw := attentionBackwardReal4DCausal (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s)
      (bwdRead4D T D "V" s) (bwdRead4D T D "dO" s) (bwdReadLSE3D T s) (defaultScale D)
    let inPred : RegionName → Prop := fun r => r ≠ "dQ" ∧ r ≠ "dK" ∧ r ≠ "dV"
    have hInputsEq : ∀ st : BlockState,
        (∀ r, inPred r → ∀ off, st.readMem r off = s.readMem r off) →
        bwdRead4D T D "Q" st = bwdRead4D T D "Q" s ∧
        bwdRead4D T D "K" st = bwdRead4D T D "K" s ∧
        bwdRead4D T D "V" st = bwdRead4D T D "V" s ∧
        bwdRead4D T D "dO" st = bwdRead4D T D "dO" s ∧
        bwdReadLSE3D T st = bwdReadLSE3D T s := by
      intro st hst
      refine ⟨?_, ?_, ?_, ?_, ?_⟩
      · funext ⟨_, _, r, d, _⟩; exact hst "Q" ⟨by decide, by decide, by decide⟩ _
      · funext ⟨_, _, r, d, _⟩; exact hst "K" ⟨by decide, by decide, by decide⟩ _
      · funext ⟨_, _, r, d, _⟩; exact hst "V" ⟨by decide, by decide, by decide⟩ _
      · funext ⟨_, _, r, d, _⟩; exact hst "dO" ⟨by decide, by decide, by decide⟩ _
      · funext ⟨_, _, r, _⟩; exact hst "lse" ⟨by decide, by decide, by decide⟩ _
    have hDQ := stepStmtsR_storeSeq_of_inputs R inPred (bwdPairs T D)
      (fun _ => "dQ") (fun p => p.1.val * D + p.2.val)
      (fun p => bwdDQOp T D p.1 p.2)
      (fun p => bw.dQ (⟨0, by decide⟩, ⟨0, by decide⟩, p.1, p.2, ⟨⟩))
      s
      (fun _ _ h => h.1 rfl)
      (fun p _ st hst => by
        have ⟨hQ, hK, hV, hDO, hL⟩ := hInputsEq st hst
        simpa [bw, hQ, hK, hV, hDO, hL] using evalOpR_bwdDQOp R T D p.1 p.2 st)
      s (fun _ _ _ => rfl)
    rw [hDQ, Option.bind_some]
    set s1 := (bwdPairs T D).foldl (fun st p => st.writeMem "dQ" (p.1.val * D + p.2.val)
      (bw.dQ (⟨0, by decide⟩, ⟨0, by decide⟩, p.1, p.2, ⟨⟩))) s
    have hs1In : ∀ (r : RegionName), inPred r → ∀ off, s1.readMem r off = s.readMem r off :=
      fun r hr off => readMem_foldl_writeMem_of_ne s _ "dQ" _ _ hr.1.symm off
    have hDK := stepStmtsR_storeSeq_of_inputs R inPred (bwdPairs T D)
      (fun _ => "dK") (fun p => p.1.val * D + p.2.val)
      (fun p => bwdDKOp T D p.1 p.2)
      (fun p => bw.dK (⟨0, by decide⟩, ⟨0, by decide⟩, p.1, p.2, ⟨⟩))
      s1
      (fun _ _ h => h.2.1 rfl)
      (fun p _ st hst => by
        have ⟨hQ, hK, hV, hDO, hL⟩ := hInputsEq st (fun r hr off => (hst r hr off).trans (hs1In r hr off))
        simpa [bw, hQ, hK, hV, hDO, hL] using evalOpR_bwdDKOp R T D p.1 p.2 st)
      s1 (fun _ _ _ => rfl)
    rw [hDK, Option.bind_some]
    set s2 := (bwdPairs T D).foldl (fun st p => st.writeMem "dK" (p.1.val * D + p.2.val)
      (bw.dK (⟨0, by decide⟩, ⟨0, by decide⟩, p.1, p.2, ⟨⟩))) s1
    have hs2In : ∀ (r : RegionName), inPred r → ∀ off, s2.readMem r off = s.readMem r off :=
      fun r hr off => (readMem_foldl_writeMem_of_ne s1 _ "dK" _ _ hr.2.1.symm off).trans (hs1In r hr off)
    have hDV := stepStmtsR_storeSeq_of_inputs R inPred (bwdPairs T D)
      (fun _ => "dV") (fun p => p.1.val * D + p.2.val)
      (fun p => bwdDVOp T D p.1 p.2)
      (fun p => bw.dV (⟨0, by decide⟩, ⟨0, by decide⟩, p.1, p.2, ⟨⟩))
      s2
      (fun _ _ h => h.2.2 rfl)
      (fun p _ st hst => by
        have ⟨hQ, hK, hV, hDO, hL⟩ := hInputsEq st (fun r hr off => (hst r hr off).trans (hs2In r hr off))
        simpa [bw, hQ, hK, hV, hDO, hL] using evalOpR_bwdDVOp R T D p.1 p.2 st)
      s2 (fun _ _ _ => rfl)
    rw [hDV]
    rfl
  · rw [if_neg h0, if_neg h0]; rfl

/-! ### Part 2A: Triton Attention Backward Frontend & `Projection` -/

/-- Triton causal attention backward launch descriptor (single `(batch, head)` launch,
`T = kvBlocks * blockM`, aligned with TileLang `BwdConfig`). -/
structure TritonAttnBwdProg where
  cfg : BwdConfig

/-- Execute the landed whole-grid Triton `Attention.Backward.kernel` on `s` (guarded by `dQ = 0`),
assembling atomic-add `dQ` events and unique-owner `dK`/`dV` writes into the returned `BlockState`. -/
def runTritonAttnBwd (p : TritonAttnBwdProg) (s : BlockState) : Option BlockState :=
  open Classical in
  if _ : bwdDQZero p.cfg.T p.cfg.D s then
    let x := bwdTensorsOf p.cfg s
    let k := VeriTile.Bench.NanoGPT.Attention.Backward.kernel attnBwdRegions x
    if hruns : ∀ i : GridIndex (VeriTile.Equiv.AtomicEvents.tokenGrid p.cfg.kvBlocks),
        Nonempty (Kernel.ProgramRun k.toAlgKernel (VeriTile.Equiv.AtomicEvents.tokenGrid p.cfg.kvBlocks) s i) then
      let runs := fun i => Classical.choice (hruns i)
      let allEv := VeriTile.Equiv.AtomicEvents.allEvents runs
      let dQFn : Fin p.cfg.T → Fin p.cfg.D → ℝ := fun i d =>
        s.readMem "dQ" (rowOff (i, d, PUnit.unit)) + allEv.atomicAddRealSum ("dQ", rowOff (i, d, PUnit.unit))
      let dKFn : Fin p.cfg.T → Fin p.cfg.D → ℝ := fun j d =>
        let blk : Fin p.cfg.kvBlocks := ⟨j.val / p.cfg.blockM, by
          have hj := j.isLt; have hkv := p.cfg.hKVDiv
          exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)⟩
        let loc : Fin p.cfg.blockM := ⟨j.val % p.cfg.blockM, Nat.mod_lt _ p.cfg.hBM⟩
        let gi := (VeriTile.Equiv.AtomicEvents.gridEquiv p.cfg.kvBlocks).symm blk
        (runs gi).final.readMem "dK" (blockOff p.cfg.blockM p.cfg.D blk.val (loc, d, PUnit.unit))
      let dVFn : Fin p.cfg.T → Fin p.cfg.D → ℝ := fun j d =>
        let blk : Fin p.cfg.kvBlocks := ⟨j.val / p.cfg.blockM, by
          have hj := j.isLt; have hkv := p.cfg.hKVDiv
          exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)⟩
        let loc : Fin p.cfg.blockM := ⟨j.val % p.cfg.blockM, Nat.mod_lt _ p.cfg.hBM⟩
        let gi := (VeriTile.Equiv.AtomicEvents.gridEquiv p.cfg.kvBlocks).symm blk
        (runs gi).final.readMem "dV" (blockOff p.cfg.blockM p.cfg.D blk.val (loc, d, PUnit.unit))
      some (writeBwdGrads p.cfg.T p.cfg.D s dQFn dKFn dVFn)
    else none
  else none

/-- Signed-interface `FrontendSemantics` for landed Triton causal attention backward. -/
def tritonAttnBwdFrontend : FrontendSemantics TritonAttnBwdProg where
  inputs _ := ["Q", "K", "V", "dO", "lse"]
  outputs _ := ["dQ", "dK", "dV"]
  run p _ s := runTritonAttnBwd p s

private theorem cast_blockIndex_eq (cfg : BwdConfig) (j : Fin cfg.T) :
    let blk : Fin cfg.kvBlocks := ⟨j.val / cfg.blockM, by
      have hj := j.isLt; have hkv := cfg.hKVDiv
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)⟩
    let loc : Fin cfg.blockM := ⟨j.val % cfg.blockM, Nat.mod_lt _ cfg.hBM⟩
    (StreamingAccumulator.blockIndex cfg.blockM cfg.kvBlocks blk.val blk.isLt loc).val = j.val := by
  dsimp only [StreamingAccumulator.blockIndex]
  have := Nat.div_add_mod j.val cfg.blockM
  rw [Nat.mul_comm]
  omega

/-- Equating `attentionBackwardRealCausal` on `bwdTensorsOf cfg s` with
`attentionBackwardReal4DCausal` on `bwdRead4D cfg.T cfg.D _ s`. -/
private theorem bwd_2D_eq_4D (cfg : BwdConfig) (s : BlockState) :
    let x := bwdTensorsOf cfg s
    let bw2 := attentionBackwardRealCausal x.q x.k x.v x.dO x.lse x.scale
    let bw4 := attentionBackwardReal4DCausal (bwdRead4D cfg.T cfg.D "Q" s)
      (bwdRead4D cfg.T cfg.D "K" s) (bwdRead4D cfg.T cfg.D "V" s)
      (bwdRead4D cfg.T cfg.D "dO" s) (bwdReadLSE3D cfg.T s) (defaultScale cfg.D)
    (∀ (i : Fin cfg.T) (d : Fin cfg.D),
      bw2.dQ (i, d, PUnit.unit) = bw4.dQ (⟨0, by decide⟩, ⟨0, by decide⟩, i, d, ⟨⟩)) ∧
    (∀ (j : Fin cfg.T) (j' : Fin (cfg.blockM * cfg.kvBlocks)) (d : Fin cfg.D),
      j'.val = j.val →
      bw2.dK (j', d, PUnit.unit) = bw4.dK (⟨0, by decide⟩, ⟨0, by decide⟩, j, d, ⟨⟩) ∧
      bw2.dV (j', d, PUnit.unit) = bw4.dV (⟨0, by decide⟩, ⟨0, by decide⟩, j, d, ⟨⟩)) := by
  have hT : cfg.blockM * cfg.kvBlocks = cfg.T := by rw [Nat.mul_comm]; exact cfg.hKVDiv
  rcases cfg with ⟨B, H, T, D, blockM, blockN, kvBlocks, qBlocks, hB, hH, hTpos, hD, hBM, hBN, hKVDiv, hQDiv⟩
  dsimp only at hT ⊢
  subst hT
  refine ⟨fun i d => rfl, fun j j' d hjj => ?_⟩
  have hfeq : j' = j := Fin.ext hjj
  subst hfeq
  exact ⟨rfl, rfl⟩

/-- `Projection` from landed Triton causal attention backward onto `attnBwdCanonAlg`,
checking `Attention.Backward.projection_ok` and reusing `Attention.Backward.backward_correct`. -/
def tritonAttnBwdProjection : Projection tritonAttnBwdFrontend where
  lower p := some (attnBwdCanonAlg p.cfg.T p.cfg.D)
  ports _ _ hk := by
    cases Option.some.inj hk
    exact ⟨rfl, rfl⟩
  adequate p k hk R s := by
    cases Option.some.inj hk
    rw [attnBwdCanonAlg_execR]
    unfold tritonAttnBwdFrontend runTritonAttnBwd
    dsimp only
    by_cases h0 : bwdDQZero p.cfg.T p.cfg.D s
    · rw [if_pos h0, dif_pos h0]
      have hzero : ∀ a : TileIndex [p.cfg.T, p.cfg.D], s.readMem attnBwdRegions.dQ (rowOff a) = 0 := by
        intro ⟨i, d, _⟩
        simpa [attnBwdRegions, rowOff, Offset.rowMajor2D, Offset.strided] using h0 i d
      have ⟨hruns, hcorr⟩ := VeriTile.Bench.NanoGPT.Attention.Backward.backward_correct
        attnBwdRegions (bwdTensorsOf p.cfg s) s (bwdTensorsOf_inputs p.cfg s)
        attnBwdRegions_distinct p.cfg.hBM p.cfg.hD hzero
      have _ := VeriTile.Bench.NanoGPT.Attention.Backward.projection_ok attnBwdRegions (bwdTensorsOf p.cfg s)
      rw [dif_pos hruns, Option.map_some, Option.map_some]
      congr 1
      apply congrArg BlockState.mem
      let runs := fun i => Classical.choice (hruns i)
      obtain ⟨hdQ, hdKV, _⟩ := hcorr runs
      obtain ⟨heqQ, heqKV⟩ := bwd_2D_eq_4D p.cfg s
      unfold attnBwdResultState writeBwdGrads
      have hQFn : ∀ (i : Fin p.cfg.T) (d : Fin p.cfg.D),
          s.readMem "dQ" (rowOff (i, d, PUnit.unit)) +
            (VeriTile.Equiv.AtomicEvents.allEvents runs).atomicAddRealSum ("dQ", rowOff (i, d, PUnit.unit)) =
          (attentionBackwardReal4DCausal (bwdRead4D p.cfg.T p.cfg.D "Q" s)
            (bwdRead4D p.cfg.T p.cfg.D "K" s) (bwdRead4D p.cfg.T p.cfg.D "V" s)
            (bwdRead4D p.cfg.T p.cfg.D "dO" s) (bwdReadLSE3D p.cfg.T s)
            (defaultScale p.cfg.D)).dQ (⟨0, by decide⟩, ⟨0, by decide⟩, i, d, ⟨⟩) := by
        intro i d
        exact (hdQ _ (List.Perm.refl _) (i, d, PUnit.unit)).trans (heqQ i d)
      have hKVFn : ∀ (j : Fin p.cfg.T) (d : Fin p.cfg.D),
          let blk : Fin p.cfg.kvBlocks := ⟨j.val / p.cfg.blockM, by
            have hj := j.isLt; have hkv := p.cfg.hKVDiv
            exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)⟩
          let loc : Fin p.cfg.blockM := ⟨j.val % p.cfg.blockM, Nat.mod_lt _ p.cfg.hBM⟩
          let gi := (VeriTile.Equiv.AtomicEvents.gridEquiv p.cfg.kvBlocks).symm blk
          (runs gi).final.readMem "dK" (blockOff p.cfg.blockM p.cfg.D blk.val (loc, d, PUnit.unit)) =
            (attentionBackwardReal4DCausal (bwdRead4D p.cfg.T p.cfg.D "Q" s)
              (bwdRead4D p.cfg.T p.cfg.D "K" s) (bwdRead4D p.cfg.T p.cfg.D "V" s)
              (bwdRead4D p.cfg.T p.cfg.D "dO" s) (bwdReadLSE3D p.cfg.T s)
              (defaultScale p.cfg.D)).dK (⟨0, by decide⟩, ⟨0, by decide⟩, j, d, ⟨⟩) ∧
          (runs gi).final.readMem "dV" (blockOff p.cfg.blockM p.cfg.D blk.val (loc, d, PUnit.unit)) =
            (attentionBackwardReal4DCausal (bwdRead4D p.cfg.T p.cfg.D "Q" s)
              (bwdRead4D p.cfg.T p.cfg.D "K" s) (bwdRead4D p.cfg.T p.cfg.D "V" s)
              (bwdRead4D p.cfg.T p.cfg.D "dO" s) (bwdReadLSE3D p.cfg.T s)
              (defaultScale p.cfg.D)).dV (⟨0, by decide⟩, ⟨0, by decide⟩, j, d, ⟨⟩) := by
        intro j d
        let blk : Fin p.cfg.kvBlocks := ⟨j.val / p.cfg.blockM, by
          have hj := j.isLt; have hkv := p.cfg.hKVDiv
          exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)⟩
        let loc : Fin p.cfg.blockM := ⟨j.val % p.cfg.blockM, Nat.mod_lt _ p.cfg.hBM⟩
        let gi := (VeriTile.Equiv.AtomicEvents.gridEquiv p.cfg.kvBlocks).symm blk
        have htok : VeriTile.Equiv.AtomicEvents.tokenOf gi = blk :=
          (VeriTile.Equiv.AtomicEvents.gridEquiv p.cfg.kvBlocks).apply_symm_apply blk
        have ⟨hk1, hv1, _⟩ := hdKV gi (loc, d, PUnit.unit)
        rw [htok] at hk1 hv1
        have hrowEq : (StreamingAccumulator.blockIndex p.cfg.blockM p.cfg.kvBlocks
            blk.val blk.isLt loc).val = j.val := cast_blockIndex_eq p.cfg j
        have ⟨hk2, hv2⟩ := heqKV j _ d hrowEq
        exact ⟨hk1.trans hk2, hv1.trans hv2⟩
      have h1 :
          (bwdPairs p.cfg.T p.cfg.D).foldl (fun st pair => st.writeMem "dQ" (pair.1.val * p.cfg.D + pair.2.val)
            ((attentionBackwardReal4DCausal (bwdRead4D p.cfg.T p.cfg.D "Q" s)
              (bwdRead4D p.cfg.T p.cfg.D "K" s) (bwdRead4D p.cfg.T p.cfg.D "V" s)
              (bwdRead4D p.cfg.T p.cfg.D "dO" s) (bwdReadLSE3D p.cfg.T s)
              (defaultScale p.cfg.D)).dQ (⟨0, by decide⟩, ⟨0, by decide⟩, pair.1, pair.2, ⟨⟩))) s =
          (bwdPairs p.cfg.T p.cfg.D).foldl (fun st pair => st.writeMem "dQ" (pair.1.val * p.cfg.D + pair.2.val)
            (s.readMem "dQ" (rowOff (pair.1, pair.2, PUnit.unit)) +
              (VeriTile.Equiv.AtomicEvents.allEvents runs).atomicAddRealSum
                ("dQ", rowOff (pair.1, pair.2, PUnit.unit)))) s :=
        foldl_congr_val _ _ _ _ _ (fun pair _ => (hQFn pair.1 pair.2).symm) s
      dsimp only
      rw [h1]
      set s1 := (bwdPairs p.cfg.T p.cfg.D).foldl (fun st pair => st.writeMem "dQ" (pair.1.val * p.cfg.D + pair.2.val)
        (s.readMem "dQ" (rowOff (pair.1, pair.2, PUnit.unit)) +
          (VeriTile.Equiv.AtomicEvents.allEvents runs).atomicAddRealSum
            ("dQ", rowOff (pair.1, pair.2, PUnit.unit)))) s
      have h2 := foldl_congr_val (bwdPairs p.cfg.T p.cfg.D) "dK" (fun pair => pair.1.val * p.cfg.D + pair.2.val)
        (fun pair => (attentionBackwardReal4DCausal (bwdRead4D p.cfg.T p.cfg.D "Q" s)
          (bwdRead4D p.cfg.T p.cfg.D "K" s) (bwdRead4D p.cfg.T p.cfg.D "V" s)
          (bwdRead4D p.cfg.T p.cfg.D "dO" s) (bwdReadLSE3D p.cfg.T s)
          (defaultScale p.cfg.D)).dK (⟨0, by decide⟩, ⟨0, by decide⟩, pair.1, pair.2, ⟨⟩))
        (fun pair =>
          let blk : Fin p.cfg.kvBlocks := ⟨pair.1.val / p.cfg.blockM, by
            have hj := pair.1.isLt; have hkv := p.cfg.hKVDiv
            exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)⟩
          let loc : Fin p.cfg.blockM := ⟨pair.1.val % p.cfg.blockM, Nat.mod_lt _ p.cfg.hBM⟩
          let gi := (VeriTile.Equiv.AtomicEvents.gridEquiv p.cfg.kvBlocks).symm blk
          (runs gi).final.readMem "dK" (blockOff p.cfg.blockM p.cfg.D blk.val (loc, pair.2, PUnit.unit)))
        (fun pair _ => (hKVFn pair.1 pair.2).1.symm) s1
      rw [h2]
      exact foldl_congr_val (bwdPairs p.cfg.T p.cfg.D) "dV" (fun pair => pair.1.val * p.cfg.D + pair.2.val)
        (fun pair => (attentionBackwardReal4DCausal (bwdRead4D p.cfg.T p.cfg.D "Q" s)
          (bwdRead4D p.cfg.T p.cfg.D "K" s) (bwdRead4D p.cfg.T p.cfg.D "V" s)
          (bwdRead4D p.cfg.T p.cfg.D "dO" s) (bwdReadLSE3D p.cfg.T s)
          (defaultScale p.cfg.D)).dV (⟨0, by decide⟩, ⟨0, by decide⟩, pair.1, pair.2, ⟨⟩))
        (fun pair =>
          let blk : Fin p.cfg.kvBlocks := ⟨pair.1.val / p.cfg.blockM, by
            have hj := pair.1.isLt; have hkv := p.cfg.hKVDiv
            exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)⟩
          let loc : Fin p.cfg.blockM := ⟨pair.1.val % p.cfg.blockM, Nat.mod_lt _ p.cfg.hBM⟩
          let gi := (VeriTile.Equiv.AtomicEvents.gridEquiv p.cfg.kvBlocks).symm blk
          (runs gi).final.readMem "dV" (blockOff p.cfg.blockM p.cfg.D blk.val (loc, pair.2, PUnit.unit)))
        (fun pair _ => (hKVFn pair.1 pair.2).2.symm) _
    · rw [if_neg h0, dif_neg h0]

/-! ### Part 2B: AST-Driven TileLang Attention Backward Frontend & `Projection` -/

/-- Exact causal `Delta` precomputation matching TileLang Stage 1 (`flashattnBwdPreprocessProgram`). -/
def bwdCausalDelta (T D : Nat) (s : BlockState) : TileIndex [1, 1, T] → ℝ :=
  fun (b, h, i, _) =>
    rowCorrectionMasked (fun a c => decide (c.val ≤ a.val))
      (sliceBH (bwdRead4D T D "Q" s) b h)
      (sliceBH (bwdRead4D T D "K" s) b h)
      (sliceBH (bwdRead4D T D "V" s) b h)
      (sliceBH (bwdRead4D T D "dO" s) b h)
      (sliceBHLSE (bwdReadLSE3D T s) b h) (defaultScale D) i

/-- Lift `s : BlockState` to a single-rank `DistState` for TileLang Stage 2 backward
(`B = 1, H = 1`), performing the exact `lseBase2` base conversion (`ln → log₂`) and
Stage 1 causal `Delta` precomputation. -/
def attnBwdBlockToDist (T D : Nat) (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨"Q"⟩ then floatCell .fp16 (some (s.readMem "Q" p.offset))
        else if p.region = ⟨"K"⟩ then floatCell .fp16 (some (s.readMem "K" p.offset))
        else if p.region = ⟨"V"⟩ then floatCell .fp16 (some (s.readMem "V" p.offset))
        else if p.region = ⟨"dO"⟩ then floatCell .fp16 (some (s.readMem "dO" p.offset))
        else if p.region = ⟨"lse"⟩ then
          if hs : p.offset < T then
            floatCell .fp32 (some (lseBase2 (bwdReadLSE3D T s)
              (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨p.offset, hs⟩, ⟨⟩)))
          else floatCell .fp32 (some 0)
        else if p.region = ⟨"Delta"⟩ then
          if hs : p.offset < T then
            floatCell .fp32 (some (bwdCausalDelta T D s
              (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨p.offset, hs⟩, ⟨⟩)))
          else floatCell .fp32 (some 0)
        else if p.region = ⟨"dQ"⟩ then floatCell .fp32 (some (s.readMem "dQ" p.offset))
        else floatCell .fp16 (some (s.readMem p.region.name p.offset))
      else floatCell .fp32 (some 0) }

private theorem attnBwdBlockToDist_loaded (cfg : BwdConfig) (hB : cfg.B = 1) (hH : cfg.H = 1)
    (s : BlockState) :
    let σ := attnBwdBlockToDist cfg.T cfg.D s
    BwdInputsLoaded cfg σ
      (hB ▸ hH ▸ bwdRead4D cfg.T cfg.D "Q" s)
      (hB ▸ hH ▸ bwdRead4D cfg.T cfg.D "K" s)
      (hB ▸ hH ▸ bwdRead4D cfg.T cfg.D "V" s)
      (hB ▸ hH ▸ bwdRead4D cfg.T cfg.D "dO" s)
      (hB ▸ hH ▸ bwdReadLSE3D cfg.T s)
      (hB ▸ hH ▸ bwdCausalDelta cfg.T cfg.D s) := by
  rcases cfg with ⟨B, H, T, D, blockM, blockN, kvBlocks, qBlocks, hBp, hHp, hT, hD, hBM, hBN, hKVDiv, hQDiv⟩
  dsimp only at hB hH ⊢
  subst hB; subst hH
  have hfin1 : ∀ x : Fin 1, x = ⟨0, by decide⟩ := fun x => Fin.ext (by omega)
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro b h row d
    rw [hfin1 b, hfin1 h]
    simp [attnBwdBlockToDist, global4DAddr, bwdRead4D]
  · intro b h row d
    rw [hfin1 b, hfin1 h]
    simp [attnBwdBlockToDist, global4DAddr, bwdRead4D]
  · intro b h row d
    rw [hfin1 b, hfin1 h]
    simp [attnBwdBlockToDist, global4DAddr, bwdRead4D]
  · intro b h row d
    rw [hfin1 b, hfin1 h]
    simp [attnBwdBlockToDist, global4DAddr, bwdRead4D]
  · intro b h row
    rw [hfin1 b, hfin1 h]
    simp [attnBwdBlockToDist, global3DAddr, row.isLt]
  · intro b h row
    rw [hfin1 b, hfin1 h]
    simp [attnBwdBlockToDist, global3DAddr, row.isLt]

private theorem attnBwdBlockToDist_dQZero (cfg : BwdConfig) (hB : cfg.B = 1) (hH : cfg.H = 1)
    (s : BlockState) (h0 : bwdDQZero cfg.T cfg.D s) :
    ∀ (b : Fin cfg.B) (h : Fin cfg.H) (row : Fin cfg.T) (d : Fin cfg.D),
      (attnBwdBlockToDist cfg.T cfg.D s).cell
        (global4DAddr cfg.H cfg.T cfg.D "dQ" b.val h.val row.val d.val) = floatCell .fp32 (some 0) := by
  rcases cfg with ⟨B, H, T, D, blockM, blockN, kvBlocks, qBlocks, hBp, hHp, hT, hD, hBM, hBN, hKVDiv, hQDiv⟩
  dsimp only at hB hH ⊢
  subst hB; subst hH
  intro b h row d
  have hb : b.val = 0 := by omega
  have hh : h.val = 0 := by omega
  simp [attnBwdBlockToDist, global4DAddr, hb, hh, h0 row d]

/-- AST-driven TileLang attention backward launch descriptor (`B = 1, H = 1`, arbitrary `Program`
AST, causal flag, and complete duplicate-free KV-CTA schedule). -/
structure TileLangAttnBwdProg where
  prog : TileLang.Program
  isCausal : Bool
  cfg : BwdConfig
  hB : cfg.B = 1
  hH : cfg.H = 1
  sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks)
  hnd : sched.Nodup
  hcov : ∀ x : Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks, x ∈ sched

/-- Compile `p.prog` with `compileFlashAttnBwd`, execute `execCompiledBwdGrid` on `p.sched`,
and write back `(dQ, dK, dV)` cells into `s : BlockState`. Guarded by `dQ = 0`. -/
def runTileLangAttnBwd (p : TileLangAttnBwdProg) (s : BlockState) : Option BlockState :=
  open Classical in
  if _ : bwdDQZero p.cfg.T p.cfg.D s then
    match compileFlashAttnBwd p.prog with
    | .error _ => none
    | .ok plan =>
      (execCompiledBwdGrid plan p.cfg p.isCausal p.sched (attnBwdBlockToDist p.cfg.T p.cfg.D s)).map
        fun (σFinal, _) =>
          writeBwdGrads p.cfg.T p.cfg.D s
            (fun i d => WithBot.unbotD 0 (readFloat .fp32
              (σFinal.cell (global4DAddr 1 p.cfg.T p.cfg.D "dQ" 0 0 i.val d.val))))
            (fun j d => WithBot.unbotD 0 (readFloat .fp16
              (σFinal.cell (global4DAddr 1 p.cfg.T p.cfg.D "dK" 0 0 j.val d.val))))
            (fun j d => WithBot.unbotD 0 (readFloat .fp16
              (σFinal.cell (global4DAddr 1 p.cfg.T p.cfg.D "dV" 0 0 j.val d.val))))
  else none

/-- AST-driven `FrontendSemantics` for TileLang attention backward. -/
def tilelangAttnBwdFrontend : FrontendSemantics TileLangAttnBwdProg where
  inputs _ := ["Q", "K", "V", "dO", "lse"]
  outputs _ := ["dQ", "dK", "dV"]
  run p _ s := runTileLangAttnBwd p s

/-- AST-driven `Projection` for TileLang causal attention backward: compiles `p.prog` with
`compileFlashAttnBwd` and lowers to `attnBwdCanonAlg` ONLY when `p.isCausal = true` and the AST
compiles to `compiledFlashAttnBwd`. -/
def tilelangAttnBwdProjection : Projection tilelangAttnBwdFrontend where
  lower p :=
    if p.isCausal && (compileFlashAttnBwd p.prog == .ok compiledFlashAttnBwd) then
      some (attnBwdCanonAlg p.cfg.T p.cfg.D)
    else none
  ports p k hk := by
    by_cases h : (p.isCausal && (compileFlashAttnBwd p.prog == .ok compiledFlashAttnBwd)) = true
    · simp only [h, ↓reduceIte, Option.some.injEq] at hk
      subst hk; exact ⟨rfl, rfl⟩
    · simp [h] at hk
  adequate p k hk R s := by
    by_cases h : (p.isCausal && (compileFlashAttnBwd p.prog == .ok compiledFlashAttnBwd)) = true
    · simp only [h, ↓reduceIte, Option.some.injEq] at hk
      subst hk
      obtain ⟨hCausal, hCompBeq⟩ := Bool.and_eq_true_iff.mp h
      have hcomp : compileFlashAttnBwd p.prog = .ok compiledFlashAttnBwd := beq_iff_eq.mp hCompBeq
      rw [attnBwdCanonAlg_execR]
      unfold tilelangAttnBwdFrontend runTileLangAttnBwd
      dsimp only
      by_cases h0 : bwdDQZero p.cfg.T p.cfg.D s
      · rw [if_pos h0, dif_pos h0, hcomp, hCausal]
        rcases p with ⟨prog, isCausal, cfg, hB, hH, sched, hnd, hcov⟩
        dsimp only at hB hH hcomp hCausal h0 ⊢
        rcases cfg with ⟨B, H, T, D, blockM, blockN, kvBlocks, qBlocks, hBp, hHp, hT, hD, hBM, hBN, hKVDiv, hQDiv⟩
        dsimp only at hB hH ⊢
        subst hB; subst hH
        let cfg1 : BwdConfig := ⟨1, 1, T, D, blockM, blockN, kvBlocks, qBlocks, hBp, hHp, hT, hD, hBM, hBN, hKVDiv, hQDiv⟩
        have hIn1 : BwdInputsLoaded cfg1 (attnBwdBlockToDist T D s)
            (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s) (bwdRead4D T D "V" s)
            (bwdRead4D T D "dO" s) (bwdReadLSE3D T s) (bwdCausalDelta T D s) := by
          have hfin1 : ∀ x : Fin 1, x = ⟨0, by decide⟩ := fun x => Fin.ext (by omega)
          refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro b h row d; rw [hfin1 b, hfin1 h]; simp [attnBwdBlockToDist, global4DAddr, bwdRead4D, cfg1]
          · intro b h row d; rw [hfin1 b, hfin1 h]; simp [attnBwdBlockToDist, global4DAddr, bwdRead4D, cfg1]
          · intro b h row d; rw [hfin1 b, hfin1 h]; simp [attnBwdBlockToDist, global4DAddr, bwdRead4D, cfg1]
          · intro b h row d; rw [hfin1 b, hfin1 h]; simp [attnBwdBlockToDist, global4DAddr, bwdRead4D, cfg1]
          · intro b h row; rw [hfin1 b, hfin1 h]; simp [attnBwdBlockToDist, global3DAddr, row.isLt, cfg1]
          · intro b h row; rw [hfin1 b, hfin1 h]; simp [attnBwdBlockToDist, global3DAddr, row.isLt, cfg1]
        obtain ⟨plan, σFinal, es, hplan, hRun, _, hVals, _, _⟩ :=
          compiled_causal_backward_correct cfg1
            (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s) (bwdRead4D T D "V" s)
            (bwdRead4D T D "dO" s) (bwdReadLSE3D T s)
            sched hnd hcov (attnBwdBlockToDist T D s) hIn1
            (attnBwdBlockToDist_dQZero cfg1 rfl rfl s h0)
        have hpeq : plan = compiledFlashAttnBwd :=
          Except.ok.inj (hplan.symm.trans compileFlashAttnBwd_ok)
        subst hpeq
        rw [hRun, Option.map_some, Option.map_some]
        congr 1
        apply congrArg BlockState.mem
        unfold attnBwdResultState writeBwdGrads
        dsimp only
        have hQ : ∀ (i : Fin T) (d : Fin D),
            WithBot.unbotD 0 (readFloat .fp32 (σFinal.cell (global4DAddr 1 T D "dQ" 0 0 i.val d.val))) =
            (attentionBackwardReal4DCausal (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s)
              (bwdRead4D T D "V" s) (bwdRead4D T D "dO" s) (bwdReadLSE3D T s)
              (defaultScale D)).dQ (⟨0, by decide⟩, ⟨0, by decide⟩, i, d, ⟨⟩) := by
          intro i d
          have h1 := (hVals ⟨0, cfg1.hB⟩ ⟨0, cfg1.hH⟩ i d).1
          dsimp only [cfg1] at h1
          rw [h1]; rfl
        have hK : ∀ (j : Fin T) (d : Fin D),
            WithBot.unbotD 0 (readFloat .fp16 (σFinal.cell (global4DAddr 1 T D "dK" 0 0 j.val d.val))) =
            (attentionBackwardReal4DCausal (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s)
              (bwdRead4D T D "V" s) (bwdRead4D T D "dO" s) (bwdReadLSE3D T s)
              (defaultScale D)).dK (⟨0, by decide⟩, ⟨0, by decide⟩, j, d, ⟨⟩) := by
          intro j d
          have h1 := (hVals ⟨0, cfg1.hB⟩ ⟨0, cfg1.hH⟩ j d).2.1
          dsimp only [cfg1] at h1
          rw [h1]; rfl
        have hV : ∀ (j : Fin T) (d : Fin D),
            WithBot.unbotD 0 (readFloat .fp16 (σFinal.cell (global4DAddr 1 T D "dV" 0 0 j.val d.val))) =
            (attentionBackwardReal4DCausal (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s)
              (bwdRead4D T D "V" s) (bwdRead4D T D "dO" s) (bwdReadLSE3D T s)
              (defaultScale D)).dV (⟨0, by decide⟩, ⟨0, by decide⟩, j, d, ⟨⟩) := by
          intro j d
          have h1 := (hVals ⟨0, cfg1.hB⟩ ⟨0, cfg1.hH⟩ j d).2.2
          dsimp only [cfg1] at h1
          rw [h1]; rfl
        have hf1 := foldl_congr_val (bwdPairs T D) "dQ" (fun pair => pair.1.val * D + pair.2.val)
          (fun pair => (attentionBackwardReal4DCausal (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s)
            (bwdRead4D T D "V" s) (bwdRead4D T D "dO" s) (bwdReadLSE3D T s)
            (defaultScale D)).dQ (⟨0, by decide⟩, ⟨0, by decide⟩, pair.1, pair.2, ⟨⟩))
          (fun pair => WithBot.unbotD 0 (readFloat .fp32 (σFinal.cell (global4DAddr 1 T D "dQ" 0 0 pair.1.val pair.2.val))))
          (fun pair _ => (hQ pair.1 pair.2).symm) s
        rw [hf1]
        set s1 := (bwdPairs T D).foldl (fun st pair => st.writeMem "dQ" (pair.1.val * D + pair.2.val)
          (WithBot.unbotD 0 (readFloat .fp32 (σFinal.cell (global4DAddr 1 T D "dQ" 0 0 pair.1.val pair.2.val))))) s
        have hf2 := foldl_congr_val (bwdPairs T D) "dK" (fun pair => pair.1.val * D + pair.2.val)
          (fun pair => (attentionBackwardReal4DCausal (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s)
            (bwdRead4D T D "V" s) (bwdRead4D T D "dO" s) (bwdReadLSE3D T s)
            (defaultScale D)).dK (⟨0, by decide⟩, ⟨0, by decide⟩, pair.1, pair.2, ⟨⟩))
          (fun pair => WithBot.unbotD 0 (readFloat .fp16 (σFinal.cell (global4DAddr 1 T D "dK" 0 0 pair.1.val pair.2.val))))
          (fun pair _ => (hK pair.1 pair.2).symm) s1
        rw [hf2]
        exact foldl_congr_val (bwdPairs T D) "dV" (fun pair => pair.1.val * D + pair.2.val)
          (fun pair => (attentionBackwardReal4DCausal (bwdRead4D T D "Q" s) (bwdRead4D T D "K" s)
            (bwdRead4D T D "V" s) (bwdRead4D T D "dO" s) (bwdReadLSE3D T s)
            (defaultScale D)).dV (⟨0, by decide⟩, ⟨0, by decide⟩, pair.1, pair.2, ⟨⟩))
          (fun pair => WithBot.unbotD 0 (readFloat .fp16 (σFinal.cell (global4DAddr 1 T D "dV" 0 0 pair.1.val pair.2.val))))
          (fun pair _ => (hV pair.1 pair.2).symm) _
      · rw [if_neg h0, dif_neg h0]
    · simp [h] at hk

/-! ### Part 2C: Headline Causal Attention Backward Equivalence Theorem -/

/-- **Headline Batch-2 Family 1B (`CrossFrontendEquiv` for Causal Attention Backward):**
For EVERY single-slice geometry `cfg : BwdConfig` (`cfg.B = 1`, `cfg.H = 1`), EVERY complete
duplicate-free KV-CTA schedule `sched`, EVERY `RoundingModel R`, and EVERY `s : BlockState`
with zero-initialized `"dQ"`, landed whole-grid Triton `Attention.Backward.kernel` and
AST-driven TileLang `flashattnBwdProgram` satisfy frozen V2.1 `CrossFrontendEquiv` across
all three gradient regions `["dQ", "dK", "dV"]`. -/
theorem attentionBackward_crossFrontend_equiv (cfg : BwdConfig)
    (hB : cfg.B = 1) (hH : cfg.H = 1)
    (sched : List (Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks))
    (hnd : sched.Nodup)
    (hcov : ∀ x : Fin cfg.B × Fin cfg.H × Fin cfg.kvBlocks, x ∈ sched)
    (R : RoundingModel) (s : BlockState) (hDQZero : bwdDQZero cfg.T cfg.D s) :
    CrossFrontendEquiv tritonAttnBwdProjection tilelangAttnBwdProjection
      ⟨cfg⟩ ⟨flashattnBwdProgram, true, cfg, hB, hH, sched, hnd, hcov⟩ R s := by
  have lp : tritonAttnBwdProjection.lower ⟨cfg⟩ = some (attnBwdCanonAlg cfg.T cfg.D) := rfl
  have rq : tilelangAttnBwdProjection.lower ⟨flashattnBwdProgram, true, cfg, hB, hH, sched, hnd, hcov⟩ =
      some (attnBwdCanonAlg cfg.T cfg.D) := by
    simp [tilelangAttnBwdProjection, compileFlashAttnBwd_ok]
  have hrun : execR R (attnBwdCanonAlg cfg.T cfg.D) s = some (attnBwdResultState cfg.T cfg.D s) := by
    rw [attnBwdCanonAlg_execR, if_pos hDQZero]
  exact crossFrontend_of_sameAlg tritonAttnBwdProjection tilelangAttnBwdProjection lp rq hrun

/-! ### Part 2D: Discriminating Backward Negative Controls (`∀ P₂`) & Same-State Positive -/

private theorem sched4Rev_nd_local : Check.sched4Rev.Nodup := by decide

private theorem sched4Rev_cov_local :
    ∀ x : Fin Check.cfg4.B × Fin Check.cfg4.H × Fin Check.cfg4.kvBlocks, x ∈ Check.sched4Rev := by
  rintro ⟨⟨b, hb⟩, ⟨h, hh⟩, ⟨k, hk⟩⟩
  change b < 1 at hb; change h < 1 at hh; change k < 2 at hk
  have hb0 : b = 0 := by omega
  have hh0 : h = 0 := by omega
  subst hb0; subst hh0
  have hk01 : k = 0 ∨ k = 1 := by omega
  rcases hk01 with rfl | rfl <;> simp [Check.sched4Rev]

/-- Shared discriminating start state for Attention Backward on `Check.cfg4` (`B=1, H=1, T=4, D=4`),
matching `Backward.Check.qFix, kFix, vFix, dOFix, causalLseNat` with zeroed `"dQ"`. -/
def attnBwdNegInit : BlockState where
  regs _ _ _ := none
  mem r off :=
    let s := off / 4
    let d := off % 4
    if r = "Q" then MemCell.real (if d = 1 then 1 else 0)
    else if r = "K" then MemCell.real (if s = 1 ∧ d = 0 then 1 else 0)
    else if r = "V" then MemCell.real (if s = 1 ∧ d = 0 then 1 else 0)
    else if r = "dO" then MemCell.real (if d = 0 then 1 else 0)
    else if r = "lse" then
      if hs : off < 4 then
        MemCell.real (causalLseNat Check.qFix Check.kFix (⟨0, by decide⟩, ⟨0, by decide⟩, ⟨off, hs⟩, ⟨⟩))
      else MemCell.real 0
    else MemCell.real 0
  pids _ := 0

theorem attnBwdNegInit_dQZero : bwdDQZero Check.cfg4.T Check.cfg4.D attnBwdNegInit := by
  intro i d
  simp [BlockState.readMem, attnBwdNegInit]

private theorem attnBwdNegInit_tensors :
    bwdRead4D 4 4 "Q" attnBwdNegInit = Check.qFix ∧
    bwdRead4D 4 4 "K" attnBwdNegInit = Check.kFix ∧
    bwdRead4D 4 4 "V" attnBwdNegInit = Check.vFix ∧
    bwdRead4D 4 4 "dO" attnBwdNegInit = Check.dOFix ∧
    bwdReadLSE3D 4 attnBwdNegInit = causalLseNat Check.qFix Check.kFix := by
  have hdiv : ∀ (s d : Fin 4), (s.val * 4 + d.val) / 4 = s.val := fun s d => by omega
  have hmod : ∀ (s d : Fin 4), (s.val * 4 + d.val) % 4 = d.val := fun s d => by omega
  have hfin1 : ∀ x : Fin 1, x = ⟨0, by decide⟩ := fun x => Fin.ext (by omega)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · funext ⟨b, h, s, d, _⟩
    simp [bwdRead4D, BlockState.readMem, attnBwdNegInit, hmod s d, Check.qFix]
  · funext ⟨b, h, s, d, _⟩
    simp [bwdRead4D, BlockState.readMem, attnBwdNegInit, hdiv s d, hmod s d, Check.kFix]
  · funext ⟨b, h, s, d, _⟩
    simp [bwdRead4D, BlockState.readMem, attnBwdNegInit, hdiv s d, hmod s d, Check.vFix]
  · funext ⟨b, h, s, d, _⟩
    simp [bwdRead4D, BlockState.readMem, attnBwdNegInit, hmod s d, Check.dOFix]
  · funext ⟨b, h, s, _⟩
    rw [hfin1 b, hfin1 h]
    simp [bwdReadLSE3D, BlockState.readMem, attnBwdNegInit, s.isLt]

/-- Concrete TileLang backward descriptor for the running non-causal mismatch (`isCausal = false`). -/
def attnBwdNegTileLangNonCausal : TileLangAttnBwdProg :=
  ⟨flashattnBwdProgram, false, Check.cfg4, rfl, rfl, Check.sched4Rev, sched4Rev_nd_local, sched4Rev_cov_local⟩

/-- Concrete TileLang backward descriptor for the causal positive run (`isCausal = true`). -/
def attnBwdNegTileLangCausal : TileLangAttnBwdProg :=
  ⟨flashattnBwdProgram, true, Check.cfg4, rfl, rfl, Check.sched4Rev, sched4Rev_nd_local, sched4Rev_cov_local⟩

/-- Concrete TileLang backward descriptor for the AST mutation `mutBwdDropCausalMask`. -/
def attnBwdNegTileLangMutDropMask : TileLangAttnBwdProg :=
  ⟨mutBwdDropCausalMask, true, Check.cfg4, rfl, rfl, Check.sched4Rev, sched4Rev_nd_local, sched4Rev_cov_local⟩

/-- Running non-causal TileLang `flashattnBwdProgram` (`isCausal = false`) genuinely compiles and
executes to `some u` on `attnBwdNegInit` with `dQ[0, 0] = 1/2`! -/
theorem attentionBackward_noncausal_runs_on_negInit :
    ∃ u, tilelangAttnBwdFrontend.run attnBwdNegTileLangNonCausal .triv attnBwdNegInit = some u ∧
      u.readMem "dQ" 0 = (1 : ℝ) / 2 := by
  have ⟨hQ, hK, hV, hDO, hL⟩ := attnBwdNegInit_tensors
  have hIn : BwdInputsLoaded Check.cfg4 (attnBwdBlockToDist 4 4 attnBwdNegInit)
      Check.qFix Check.kFix Check.vFix Check.dOFix (causalLseNat Check.qFix Check.kFix)
      (bwdCausalDelta 4 4 attnBwdNegInit) := by
    have h0 := attnBwdBlockToDist_loaded Check.cfg4 rfl rfl attnBwdNegInit
    dsimp only [Check.cfg4] at h0
    simpa [hQ, hK, hV, hDO, hL] using h0
  have hDQZ := attnBwdBlockToDist_dQZero Check.cfg4 rfl rfl attnBwdNegInit attnBwdNegInit_dQZero
  obtain ⟨σBad, esBad, hRunBad, _, hValsBad, _, _⟩ :=
    bwd_grid_correct_gen Check.cfg4 false Check.qFix Check.kFix Check.vFix Check.dOFix
      (causalLseNat Check.qFix Check.kFix) (bwdCausalDelta 4 4 attnBwdNegInit)
      Check.sched4Rev sched4Rev_nd_local sched4Rev_cov_local
      (attnBwdBlockToDist 4 4 attnBwdNegInit) hIn hDQZ
  have hExecBad : execCompiledBwdGrid compiledFlashAttnBwd Check.cfg4 false Check.sched4Rev
      (attnBwdBlockToDist 4 4 attnBwdNegInit) = some (σBad, esBad) :=
    (execCompiledBwdGrid_eq_runBwdGrid Check.cfg4 false Check.sched4Rev _).trans hRunBad
  -- Extract the exact value `1/2` for `σBad.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0)` from `Check.witness_correspondence_and_two_sided_mutations`!
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, σG, σB, esG, esB, _, hRunB', _, hBVal, _⟩ :=
    Check.witness_correspondence_and_two_sided_mutations
  have hRunB'_nc : runBwdGrid Check.cfg4 false Check.sched4Rev
      (Check.mkBwdState4 Check.qFix Check.kFix Check.vFix Check.dOFix (causalLseNat Check.qFix Check.kFix)
        (fun (b, h, i, _) => rowCorrectionMasked (fun a c => decide (c.val ≤ a.val))
          (sliceBH Check.qFix b h) (sliceBH Check.kFix b h) (sliceBH Check.vFix b h) (sliceBH Check.dOFix b h)
          (sliceBHLSE (causalLseNat Check.qFix Check.kFix) b h) (defaultScale 4) i)) = some (σB, esB) := by
    have hmut : execCompiledBwdGrid mutContractNoCausal Check.cfg4 true Check.sched4Rev
        (Check.mkBwdState4 Check.qFix Check.kFix Check.vFix Check.dOFix (causalLseNat Check.qFix Check.kFix)
          (fun (b, h, i, _) => rowCorrectionMasked (fun a c => decide (c.val ≤ a.val))
            (sliceBH Check.qFix b h) (sliceBH Check.kFix b h) (sliceBH Check.vFix b h) (sliceBH Check.dOFix b h)
            (sliceBHLSE (causalLseNat Check.qFix Check.kFix) b h) (defaultScale 4) i)) =
        runBwdGrid Check.cfg4 false Check.sched4Rev
          (Check.mkBwdState4 Check.qFix Check.kFix Check.vFix Check.dOFix (causalLseNat Check.qFix Check.kFix)
            (fun (b, h, i, _) => rowCorrectionMasked (fun a c => decide (c.val ≤ a.val))
              (sliceBH Check.qFix b h) (sliceBH Check.kFix b h) (sliceBH Check.vFix b h) (sliceBH Check.dOFix b h)
              (sliceBHLSE (causalLseNat Check.qFix Check.kFix) b h) (defaultScale 4) i)) := by
      unfold execCompiledBwdGrid runBwdGrid
      congr 1; funext acc c; rw [execMutContractNoCausal_eq_noncausal]
    exact hmut.symm.trans hRunB'
  -- Also compute `dQ[0,0]` of `σBad` directly from `hValsBad` and match `bwdCausalDelta` to `Check`'s `deltaCausal`:
  have hDeltaEq : bwdCausalDelta 4 4 attnBwdNegInit =
      fun (b, h, i, _) => rowCorrectionMasked (fun a c => decide (c.val ≤ a.val))
        (sliceBH Check.qFix b h) (sliceBH Check.kFix b h) (sliceBH Check.vFix b h) (sliceBH Check.dOFix b h)
        (sliceBHLSE (causalLseNat Check.qFix Check.kFix) b h) (defaultScale 4) i := by
    unfold bwdCausalDelta
    rw [hQ, hK, hV, hDO, hL]
  -- By `bwd_grid_correct_gen` on `mkBwdState4`, `σB.cell (dQ 0 0 0 0)` equals the EXACT same expression as `σBad.cell (dQ 0 0 0 0)`!
  have hMkIn : BwdInputsLoaded Check.cfg4
      (Check.mkBwdState4 Check.qFix Check.kFix Check.vFix Check.dOFix (causalLseNat Check.qFix Check.kFix)
        (bwdCausalDelta 4 4 attnBwdNegInit))
      Check.qFix Check.kFix Check.vFix Check.dOFix (causalLseNat Check.qFix Check.kFix)
      (bwdCausalDelta 4 4 attnBwdNegInit) := by
    have hdiv : ∀ (s d : Fin 4), (s.val * 4 + d.val) / 4 = s.val := fun s d => by omega
    have hmod : ∀ (s d : Fin 4), (s.val * 4 + d.val) % 4 = d.val := fun s d => by omega
    have hfin1 : ∀ x : Fin 1, x = ⟨0, by decide⟩ := fun x => Fin.ext (by omega)
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro b h s d; rw [hfin1 b, hfin1 h]; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global4DAddr 1 4 4 "Q" 0 0 s.val d.val) = _; simp [Check.mkBwdState4, global4DAddr, Check.sentinelAddr, hdiv s d, hmod s d]; rfl
    · intro b h s d; rw [hfin1 b, hfin1 h]; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global4DAddr 1 4 4 "K" 0 0 s.val d.val) = _; simp [Check.mkBwdState4, global4DAddr, Check.sentinelAddr, hdiv s d, hmod s d]; rfl
    · intro b h s d; rw [hfin1 b, hfin1 h]; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global4DAddr 1 4 4 "V" 0 0 s.val d.val) = _; simp [Check.mkBwdState4, global4DAddr, Check.sentinelAddr, hdiv s d, hmod s d]; rfl
    · intro b h s d; rw [hfin1 b, hfin1 h]; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global4DAddr 1 4 4 "dO" 0 0 s.val d.val) = _; simp [Check.mkBwdState4, global4DAddr, Check.sentinelAddr, hdiv s d, hmod s d]; rfl
    · intro b h s; rw [hfin1 b, hfin1 h]; have hs4 : s.val < 4 := s.isLt; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global3DAddr 1 4 "lse" 0 0 s.val) = _; simp [Check.mkBwdState4, global3DAddr, Check.sentinelAddr]; rw [if_pos hs4]; rfl
    · intro b h s; rw [hfin1 b, hfin1 h]; have hs4 : s.val < 4 := s.isLt; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global3DAddr 1 4 "Delta" 0 0 s.val) = _; simp [Check.mkBwdState4, global3DAddr, Check.sentinelAddr]; rw [if_pos hs4]; rfl
  have hMkDQZ : ∀ (b : Fin Check.cfg4.B) (h : Fin Check.cfg4.H) (s : Fin Check.cfg4.T) (d : Fin Check.cfg4.D),
      (Check.mkBwdState4 Check.qFix Check.kFix Check.vFix Check.dOFix (causalLseNat Check.qFix Check.kFix)
        (bwdCausalDelta 4 4 attnBwdNegInit)).cell
        (global4DAddr Check.cfg4.H Check.cfg4.T Check.cfg4.D "dQ" b.val h.val s.val d.val) = floatCell .fp32 (some 0) := by
    intro b h s d; simp [Check.mkBwdState4, global4DAddr, Check.sentinelAddr]
  obtain ⟨σB2, esB2, hRunB2, _, hValsB2, _, _⟩ :=
    bwd_grid_correct_gen Check.cfg4 false Check.qFix Check.kFix Check.vFix Check.dOFix
      (causalLseNat Check.qFix Check.kFix) (bwdCausalDelta 4 4 attnBwdNegInit)
      Check.sched4Rev sched4Rev_nd_local sched4Rev_cov_local _ hMkIn hMkDQZ
  rw [← hDeltaEq] at hRunB'_nc
  have hB2Eq : σB2 = σB := congrArg Prod.fst (Option.some.inj (hRunB2.symm.trans hRunB'_nc))
  have hCellHalf : σBad.cell (global4DAddr 1 4 4 "dQ" 0 0 0 0) = floatCell .fp32 (some ((1 : ℝ) / 2)) := by
    have h1 := (hValsBad ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).1
    have h2 := (hValsB2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).1
    rw [hB2Eq] at h2
    exact h1.trans (h2.symm.trans hBVal)
  let uBad : BlockState := writeBwdGrads 4 4 attnBwdNegInit
    (fun i d => WithBot.unbotD 0 (readFloat .fp32 (σBad.cell (global4DAddr 1 4 4 "dQ" 0 0 i.val d.val))))
    (fun j d => WithBot.unbotD 0 (readFloat .fp16 (σBad.cell (global4DAddr 1 4 4 "dK" 0 0 j.val d.val))))
    (fun j d => WithBot.unbotD 0 (readFloat .fp16 (σBad.cell (global4DAddr 1 4 4 "dV" 0 0 j.val d.val))))
  refine ⟨uBad, ?_, ?_⟩
  · unfold tilelangAttnBwdFrontend runTileLangAttnBwd attnBwdNegTileLangNonCausal
    dsimp only
    rw [dif_pos attnBwdNegInit_dQZero, compileFlashAttnBwd_ok]
    change (execCompiledBwdGrid compiledFlashAttnBwd Check.cfg4 false Check.sched4Rev
      (attnBwdBlockToDist 4 4 attnBwdNegInit)).map _ = some uBad
    rw [hExecBad]
    rfl
  · unfold uBad writeBwdGrads
    dsimp only
    rw [readMem_foldl_writeMem_of_ne _ _ "dV" _ _ (by decide) 0]
    rw [readMem_foldl_writeMem_of_ne _ _ "dK" _ _ (by decide) 0]
    have hnd := bwdPairs_off_nodup 4 4 (by decide)
    have hread := (foldl_writeMem_mem_of_nodup attnBwdNegInit (bwdPairs 4 4) "dQ"
      (fun pair => pair.1.val * 4 + pair.2.val)
      (fun pair => WithBot.unbotD 0 (readFloat .fp32
        (σBad.cell (global4DAddr 1 4 4 "dQ" 0 0 pair.1.val pair.2.val))))
      hnd).1 (⟨0, by decide⟩, ⟨0, by decide⟩) (mem_bwdPairs 4 4 _)
    dsimp only at hread ⊢
    rw [hread, hCellHalf]
    rfl

/-- **Universal (`∀ P₂`) Cross-Frontend Refutation for Attention Backward (Running Non-Causal Mismatch):**
For **every** `Projection P₂` of `tilelangAttnBwdFrontend`, non-causal `flashattnBwdProgram`
(`isCausal = false`) is NOT `CrossFrontendEquiv` to Triton causal backward on `attnBwdNegInit`
(`dQ[0, 0] = 1/2` vs `0`). -/
theorem attentionBackward_noncausal_not_crossFrontend
    (P₂ : Projection tilelangAttnBwdFrontend) :
    ¬ CrossFrontendEquiv tritonAttnBwdProjection P₂
        ⟨Check.cfg4⟩ attnBwdNegTileLangNonCausal .triv attnBwdNegInit := by
  intro heq
  obtain ⟨u, huRun, huVal⟩ := attentionBackward_noncausal_runs_on_negInit
  have hTritonAd := tritonAttnBwdProjection.adequate ⟨Check.cfg4⟩ (attnBwdCanonAlg 4 4) rfl .triv attnBwdNegInit
  have hDQZ4 : bwdDQZero 4 4 attnBwdNegInit := attnBwdNegInit_dQZero
  rw [attnBwdCanonAlg_execR, if_pos hDQZ4] at hTritonAd
  cases hTRun : tritonAttnBwdFrontend.run ⟨Check.cfg4⟩ .triv attnBwdNegInit with
  | none => simp [hTRun] at hTritonAd
  | some t =>
    rw [hTRun, Option.map_some, Option.map_some] at hTritonAd
    have htMem : t.mem = (attnBwdResultState 4 4 attnBwdNegInit).mem :=
      (Option.some.inj hTritonAd).symm
    have hAgree := crossFrontend_outputs_agree_of_run heq hTRun huRun ⟨0, by decide⟩ 0
    have hReadEq : t.readMem "dQ" 0 = u.readMem "dQ" 0 := by
      unfold BlockState.readMem
      simpa [tritonAttnBwdFrontend] using congrArg (fun c => match c.readAs .real with | some (some x) => x | _ => 0) hAgree
    have hTZero : t.readMem "dQ" 0 = 0 := by
      have hr : t.readMem "dQ" 0 = (attnBwdResultState 4 4 attnBwdNegInit).readMem "dQ" 0 := by
        simp [BlockState.readMem, htMem]
      rw [hr]
      unfold attnBwdResultState writeBwdGrads
      rw [readMem_foldl_writeMem_of_ne _ _ "dV" _ _ (by decide) 0]
      rw [readMem_foldl_writeMem_of_ne _ _ "dK" _ _ (by decide) 0]
      have hnd := bwdPairs_off_nodup 4 4 (by decide)
      have hread := (foldl_writeMem_mem_of_nodup attnBwdNegInit (bwdPairs 4 4) "dQ"
        (fun pair => pair.1.val * 4 + pair.2.val)
        (fun pair => (attentionBackwardReal4DCausal (bwdRead4D 4 4 "Q" attnBwdNegInit)
          (bwdRead4D 4 4 "K" attnBwdNegInit) (bwdRead4D 4 4 "V" attnBwdNegInit)
          (bwdRead4D 4 4 "dO" attnBwdNegInit) (bwdReadLSE3D 4 attnBwdNegInit)
          (defaultScale 4)).dQ (⟨0, by decide⟩, ⟨0, by decide⟩, pair.1, pair.2, ⟨⟩))
        hnd).1 (⟨0, by decide⟩, ⟨0, by decide⟩) (mem_bwdPairs 4 4 _)
      have ⟨hQ, hK, hV, hDO, hL⟩ := attnBwdNegInit_tensors
      dsimp only at hread ⊢
      rw [hread, hQ, hK, hV, hDO, hL]
      -- From `Check.witness_multi_tile_causal_backward`, `bw.dQ (0,0,0,0) = 0`:
      obtain ⟨_, _, plan, σFinal, es, hcomp, hrun, hdQ0, _, _, _, _, _⟩ :=
        Check.witness_multi_tile_causal_backward
      have hIn0 : BwdInputsLoaded Check.cfg4
          (Check.mkBwdState4 Check.qFix Check.kFix Check.vFix Check.dOFix (causalLseNat Check.qFix Check.kFix)
            (bwdCausalDelta 4 4 attnBwdNegInit))
          Check.qFix Check.kFix Check.vFix Check.dOFix (causalLseNat Check.qFix Check.kFix)
          (bwdCausalDelta 4 4 attnBwdNegInit) := by
        have hdiv : ∀ (s d : Fin 4), (s.val * 4 + d.val) / 4 = s.val := fun s d => by omega
        have hmod : ∀ (s d : Fin 4), (s.val * 4 + d.val) % 4 = d.val := fun s d => by omega
        have hfin1 : ∀ x : Fin 1, x = ⟨0, by decide⟩ := fun x => Fin.ext (by omega)
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
        · intro b h s d; rw [hfin1 b, hfin1 h]; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global4DAddr 1 4 4 "Q" 0 0 s.val d.val) = _; simp [Check.mkBwdState4, global4DAddr, Check.sentinelAddr, hdiv s d, hmod s d]; rfl
        · intro b h s d; rw [hfin1 b, hfin1 h]; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global4DAddr 1 4 4 "K" 0 0 s.val d.val) = _; simp [Check.mkBwdState4, global4DAddr, Check.sentinelAddr, hdiv s d, hmod s d]; rfl
        · intro b h s d; rw [hfin1 b, hfin1 h]; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global4DAddr 1 4 4 "V" 0 0 s.val d.val) = _; simp [Check.mkBwdState4, global4DAddr, Check.sentinelAddr, hdiv s d, hmod s d]; rfl
        · intro b h s d; rw [hfin1 b, hfin1 h]; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global4DAddr 1 4 4 "dO" 0 0 s.val d.val) = _; simp [Check.mkBwdState4, global4DAddr, Check.sentinelAddr, hdiv s d, hmod s d]; rfl
        · intro b h s; rw [hfin1 b, hfin1 h]; have hs4 : s.val < 4 := s.isLt; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global3DAddr 1 4 "lse" 0 0 s.val) = _; simp [Check.mkBwdState4, global3DAddr, Check.sentinelAddr]; rw [if_pos hs4]; rfl
        · intro b h s; rw [hfin1 b, hfin1 h]; have hs4 : s.val < 4 := s.isLt; change (Check.mkBwdState4 _ _ _ _ _ _).cell (global3DAddr 1 4 "Delta" 0 0 s.val) = _; simp [Check.mkBwdState4, global3DAddr, Check.sentinelAddr]; rw [if_pos hs4]; rfl
      have hDQZ0 : ∀ (b : Fin Check.cfg4.B) (h : Fin Check.cfg4.H) (s : Fin Check.cfg4.T) (d : Fin Check.cfg4.D),
          (Check.mkBwdState4 Check.qFix Check.kFix Check.vFix Check.dOFix (causalLseNat Check.qFix Check.kFix)
            (bwdCausalDelta 4 4 attnBwdNegInit)).cell
            (global4DAddr Check.cfg4.H Check.cfg4.T Check.cfg4.D "dQ" b.val h.val s.val d.val) = floatCell .fp32 (some 0) := by
        intro b h s d; simp [Check.mkBwdState4, global4DAddr, Check.sentinelAddr]
      have hDeltaEq : bwdCausalDelta 4 4 attnBwdNegInit =
          fun (b, h, i, _) => rowCorrectionMasked (fun a c => decide (c.val ≤ a.val))
            (sliceBH Check.qFix b h) (sliceBH Check.kFix b h) (sliceBH Check.vFix b h) (sliceBH Check.dOFix b h)
            (sliceBHLSE (causalLseNat Check.qFix Check.kFix) b h) (defaultScale 4) i := by
        unfold bwdCausalDelta; rw [hQ, hK, hV, hDO, hL]
      rw [hDeltaEq] at hIn0 hDQZ0
      obtain ⟨plan2, σ2, es2, hcomp2, hrun2, _, hvals2, _, _⟩ :=
        compiled_causal_backward_correct Check.cfg4 Check.qFix Check.kFix Check.vFix Check.dOFix
          (causalLseNat Check.qFix Check.kFix) Check.sched4Rev sched4Rev_nd_local sched4Rev_cov_local
          _ hIn0 hDQZ0
      have hpeq : plan2 = plan := Except.ok.inj (hcomp2.symm.trans hcomp)
      subst hpeq
      have hσeq : σ2 = σFinal := congrArg Prod.fst (Option.some.inj (hrun2.symm.trans hrun))
      have hcell := (hvals2 ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩).1
      rw [hσeq] at hcell
      have hval := hcell.symm.trans hdQ0
      exact Option.some.inj (congrArg (readFloat .fp32) hval)
    rw [hTZero, huVal] at hReadEq
    norm_num at hReadEq

/-- **Universal (`∀ P₂`) Cross-Frontend Refutation for Attention Backward (AST Mutation `mutBwdDropCausalMask`):**
Dropping the `if is_causal:` block from `flashattnBwdProgram` causes `compileFlashAttnBwd` to fail,
refuting `CrossFrontendEquiv` for every `P₂` on `attnBwdNegInit`. -/
theorem attentionBackward_mutDropCausalMask_not_crossFrontend
    (P₂ : Projection tilelangAttnBwdFrontend) :
    ¬ CrossFrontendEquiv tritonAttnBwdProjection P₂
        ⟨Check.cfg4⟩ attnBwdNegTileLangMutDropMask .triv attnBwdNegInit := by
  intro heq
  obtain ⟨_, _, _, _, _, _, _, ⟨v, hv⟩, _⟩ := heq
  have hrej : (compileFlashAttnBwd mutBwdDropCausalMask).isOk = false := mutBwdDropCausalMask_rejected
  unfold tilelangAttnBwdFrontend runTileLangAttnBwd attnBwdNegTileLangMutDropMask at hv
  dsimp only at hv
  rw [dif_pos attnBwdNegInit_dQZero] at hv
  cases hc : compileFlashAttnBwd mutBwdDropCausalMask with
  | error _ => rw [hc] at hv; simp at hv
  | ok _ => rw [hc] at hrej; simp [Except.isOk, Except.toBool] at hrej

/-- **Paired Passing Positive Witness on the EXACT Same `attnBwdNegInit`:**
On `attnBwdNegInit` (`cfg4, sched4Rev`), causal `flashattnBwdProgram` (`isCausal = true`)
passes `CrossFrontendEquiv` against landed whole-grid Triton causal attention backward! -/
theorem attentionBackward_negInit_positive :
    CrossFrontendEquiv tritonAttnBwdProjection tilelangAttnBwdProjection
      ⟨Check.cfg4⟩ attnBwdNegTileLangCausal .triv attnBwdNegInit :=
  attentionBackward_crossFrontend_equiv Check.cfg4 rfl rfl Check.sched4Rev
    sched4Rev_nd_local sched4Rev_cov_local .triv attnBwdNegInit attnBwdNegInit_dQZero

end AttentionBackward

end

#axiomsClean attentionForward_crossFrontend_equiv
#axiomsClean attentionForward_noncausal_runs_on_negInit
#axiomsClean attentionForward_noncausal_not_crossFrontend
#axiomsClean attentionForward_mutStrictGt_not_crossFrontend
#axiomsClean attentionForward_negInit_positive
#axiomsClean attentionBackward_crossFrontend_equiv
#axiomsClean attentionBackward_noncausal_runs_on_negInit
#axiomsClean attentionBackward_noncausal_not_crossFrontend
#axiomsClean attentionBackward_mutDropCausalMask_not_crossFrontend
#axiomsClean attentionBackward_negInit_positive

#print_trust_assumptions attentionForward_crossFrontend_equiv
#print_trust_assumptions attentionForward_noncausal_not_crossFrontend
#print_trust_assumptions attentionForward_mutStrictGt_not_crossFrontend
#print_trust_assumptions attentionForward_negInit_positive
#print_trust_assumptions attentionBackward_crossFrontend_equiv
#print_trust_assumptions attentionBackward_noncausal_not_crossFrontend
#print_trust_assumptions attentionBackward_mutDropCausalMask_not_crossFrontend
#print_trust_assumptions attentionBackward_negInit_positive

end VeriTile.Bench.NanoGPT.Equiv.Batch2.Attention