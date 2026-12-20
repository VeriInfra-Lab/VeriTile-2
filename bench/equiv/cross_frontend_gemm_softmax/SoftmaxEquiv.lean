import bench.equiv.cross_frontend_gemm_softmax.Kernels
import VeriTile.Triton.Math.Softmax
import VeriTile.Dist.Judgment
import VeriTile.Equiv.CrossFrontend
import VeriTile.Equiv.CrossFrontendSegments
import VeriTile.Equiv.Grid
import VeriTile.TileLang.DSL.RegionName
import VeriTile.TileLang.Ops.Copy
import VeriTile.TileLang.Ops.Reduce
import VeriTile.TileLang.Parallel
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# Cross-Frontend Row-Wise Stable Softmax Equivalence: Triton ≡ TileLang (V3.6 / #254)

Proves cross-frontend semantic equivalence between genuine Triton row-wise stable
softmax (`tritonSoftmaxKernel`, using `tl.max`, `tl.exp2`, `tl.sum`, and `/`) and
genuine TileLang row-wise stable softmax (`tilelangSoftmaxTemplate` /
`tilelangSoftmaxProgram`, using `TL_ENABLE_FAST_MATH: False`, `T.copy`,
`T.reduce_max`, `T.Parallel` + `T.exp2`, `T.reduce_sum`, and `T.Parallel` division),
**outside nanoGPT**, by projecting **both** sides onto the shared VeriTile semantic
base before comparison:

1. **AST-Driven TileLang A5 Execution (`execTileLangSoftmaxCta`):**
   - Executes `tilelangSoftmaxProgram M B`'s actual AST statements:
     * `T.copy` through signed A5.2 `Ops.copyContract R`;
     * `T.reduce_max` and `T.reduce_sum` through signed A5.5 `TileOpCall.run Ops.reduceLibrary`;
     * Both `T.Parallel(B)` loops through A3.4-f `Expr.step` AND signed A5.7
       `Parallel.Obligation` + `Parallel.runAll_perm` (invariance under arbitrary
       iteration permutations).
2. **V2.1 Frozen `CrossFrontendEquiv` (`softmax_crossFrontend_equiv`):**
   - Triton side: projects `tritonSoftmaxKernel B` via public
     `VeriTile.Equiv.CrossFrontend.tritonProjection` (`ComputeKernel.toAlgorithm?` → `AlgKernel`).
   - TileLang side: defines `tilelangSoftmaxSingleFrontend M B` running the real
     AST-driven A5 `execTileLangSoftmaxCta`, and proves a non-vacuous
     `Projection.adequate` theorem against `tilelangGuardedSoftmaxAlg M B` for
     **every** `RoundingModel R` and **every** `BlockState s`.
   - Proves frozen V2.1 `CrossFrontendEquiv` for every `RoundingModel R` with exact
     FP32 staging (`hfp32 : ∀ x : ℝ, R.round .fp32 x = x`, including `.triv`,
     `fp16ClampModel`, and every BF16/FP16-only rounding model) and every `BlockState s`
     with `s.pids 0 < M`.
     (Triton's `tl.load(...).to(tl.float32)` lowers to exact reals `.real` while
     TileLang's `T.copy` into `T.alloc_shared(..., T.float32)` rounds via `R.round .fp32`;
     `hfp32` states this staging boundary explicitly.)
3. **V2.2 Multi-CTA `DistCrossFrontendEquiv` (`softmax_distCrossFrontend_equiv`):**
   - Projects Triton `tritonSoftmaxKernel B` onto multi-CTA `tritonSoftmaxLaunch`
     and TileLang `tilelangSoftmaxProgram M B` onto multi-CTA `tilelangSoftmaxLaunch`.
   - Proves `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, `Completes`,
     V2.2 `DistCrossFrontendEquiv`, V1 `DistEquiv` on every `SmGlobalObserver`, exact
     cell-for-cell agreement with `roundedScaledSoftmaxCell`, full global frame
     preservation, and exact agreement at `R = .triv`, `Scale[0] = log₂(e)` with
     natural stable softmax `Real.exp (x j) / ∑ k, Real.exp (x k)` (matching
     `bench/examples/SoftmaxStable/RealCorrect.lean`).
4. **Negative Controls & FP16 Max-Shift Isolation:**
   - `neg_softmax_no_norm_not_crossFrontend`: omitting division by `s` breaks
     frozen V2.1 `CrossFrontendEquiv` at `R = .triv` (`1 ≠ 1/2` on `[0, 0]`).
   - `pos_softmax_with_max_fp16_crossFrontend` & `neg_softmax_no_max_fp16_not_crossFrontend`:
     on the exact same state `negSoftmaxOverflowState` (`[17, 16]`) and rounding model
     `fp16ClampModel`, max-shifted `tritonSoftmaxFp16Kernel 2` **satisfies** frozen
     V2.1 `CrossFrontendEquiv` against `tilelangSoftmaxProgram 2 2`, whereas omitting
     max-shift (`tritonSoftmaxNoMaxFp16Kernel 2`) **refutes** it (`1/2 ≠ 1/(1 + exp(-1))`),
     cleanly isolating the missing max-shift as the sole cause of failure.

Model boundary: real arithmetic with abstract store/cast rounding (`RoundingModel R`);
no IEEE-754 rounding error bound or GPU runtime execution is claimed here.
-/

namespace VeriTile.Bench.Equiv.CrossFrontendGemmSoftmax

open Lean VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.Triton VeriTile.Triton.TiledSoftmax
open scoped BigOperators

noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 4000000

/-! ## Section 1: Addresses, exact mathematical softmax spec, and `T.reduce_*` fold bridges -/

/-- Base-2 logarithm of Euler's constant `e`: `log₂(e) = 1 / ln(2)`. -/
def log2e : ℝ := 1 / Real.log 2

/-- Global rank-0 memory address for region `s` at element offset `off`. -/
def smAddr (s : String) (off : Nat := 0) : Addr :=
  ⟨.global 0, ⟨s⟩, off⟩

/-- Map a top-level TileLang tensor parameter/output `Name` to its global `RegionName`. -/
def smGlobalReg : Name → RegionName
  | .str .anonymous s => ⟨s⟩
  | n => ⟨n.toString⟩

/-- CTA shared-memory address for buffer `n` at offset `off`. -/
def smSharedAddr (cta : Cta) (n : Name) (off : Nat := 0) : Addr :=
  ⟨.shared cta, ⟨n.toString⟩, off⟩

/-- CTA fragment-memory address for buffer `n` at offset `off`. -/
def smFragAddr (cta : Cta) (n : Name) (off : Nat := 0) : Addr :=
  ⟨.fragment cta, ⟨n.toString⟩, off⟩

/-- Global address of `X[row, j]` in row-major `M × B` storage. -/
def addrX (B row j : Nat) : Addr := smAddr "X" (row * B + j)

/-- Global address of `Scale[0]`. -/
def addrScale : Addr := smAddr "Scale" 0

/-- Global address of `Y[row, j]` in row-major `M × B` storage. -/
def addrY (B row j : Nat) : Addr := smAddr "Y" (row * B + j)

/-- Set of all `B` output addresses of row `row` in `Y`. -/
def rowYSet (B row : Nat) : Set Addr :=
  {p | ∃ j < B, p = addrY B row j}

/-- Set of all `M × B` output addresses of `Y`. -/
def matYSet (M B : Nat) : Set Addr :=
  {p | ∃ row < M, ∃ j < B, p = addrY B row j}

/-- Read set of row `row` in global memory: all `B` cells of `X[row, :]` plus `Scale[0]`. -/
def rowReads (B row : Nat) : Set Addr :=
  {p | (∃ j < B, p = addrX B row j) ∨ p = addrScale}

/-- Whole-matrix observation of `Y[0..M, 0..B)`. -/
def observeY (M B : Nat) (cells : Addr → MemCell) : Fin M → Fin B → MemCell :=
  fun r j => cells (addrY B r.val j.val)

/-- Ordered list of all `M * B` global output addresses of `Y[M, B]`. -/
def allYAddrs (M B : Nat) : List Addr :=
  (List.range M).flatMap fun r => (List.range B).map fun j => addrY B r j

theorem allYAddrs_space (M B : Nat) {p : Addr} (hp : p ∈ allYAddrs M B) :
    p.space = .global 0 := by
  simp only [allYAddrs, List.mem_flatMap, List.mem_map, List.mem_range] at hp
  obtain ⟨r, _, j, _, rfl⟩ := hp
  rfl

/-- Global observer predicate (depends only on `.global 0` cells). -/
def SmGlobalObserver {O : Type} (obs : (Addr → MemCell) → O) : Prop :=
  ∀ c₁ c₂ : Addr → MemCell,
    (∀ p : Addr, p.space = .global 0 → c₁ p = c₂ p) → obs c₁ = obs c₂

theorem observeY_globalObserver (M B : Nat) : SmGlobalObserver (observeY M B) := by
  intro c₁ c₂ h; funext r j; exact h (addrY B r.val j.val) rfl

local macro "sm_name_ne" : tactic =>
  `(tactic| exact VeriTile.TileLang.DSL.atomicName_toString_ne)

private theorem smAddr_ne_region {a b : String} {i j : Nat}
    (heq : smAddr a i = smAddr b j) (h : a ≠ b := by decide) : False :=
  h (congrArg (fun x => x.region.name) heq)

private theorem smShared_ne_region {cta : Cta} {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : smSharedAddr cta a i ≠ smSharedAddr cta b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

private theorem smFrag_ne_region {cta : Cta} {a b : Name} {i j : Nat}
    (h : a.toString ≠ b.toString) : smFragAddr cta a i ≠ smFragAddr cta b j :=
  fun heq => h (congrArg (fun x => x.region.name) heq)

/-- BF16 real read from memory (`⊥` and mismatched dtypes fall back to `0`). -/
def rdBf16 (m : RegionName → Nat → MemCell) (reg : RegionName) (off : Nat) : ℝ :=
  (readFloat .bf16 (m reg off)).unbotD 0

/-- Row `row` of width `B` read as BF16 reals from `reg`. -/
def readRowBf16 (m : RegionName → Nat → MemCell) (reg : RegionName) (row B : Nat) : Fin B → ℝ :=
  fun j => rdBf16 m reg (row * B + j.val)

theorem readMemValue_bf16_eq (s : BlockState) (reg : RegionName) (off : Nat) :
    s.readMemValue .bf16 reg off = some (rdBf16 s.mem reg off) := by
  unfold BlockState.readMemValue BlockState.readMemAs rdBf16 readFloat
  cases hc : (s.mem reg off).readAs .bf16 with
  | none => simp [hc, FloatDType.ofReal, FloatDType.ofWithBot]
  | some v =>
    cases v with
    | none => simp [hc, FloatDType.storeValue, FloatDType.toWithBot, FloatDType.ofReal, FloatDType.ofWithBot]
    | some x => simp [hc, FloatDType.storeValue, FloatDType.toWithBot, FloatDType.ofReal, FloatDType.ofWithBot]

/-- Exact real scaled stable softmax value (no FP32 input staging rounding; matches
Triton's `tl.load(...).to(tl.float32)` which lowers to `.castFloat .bf16 .real`). -/
def exactScaledSoftmaxReal {B : Nat} (hB : 0 < B)
    (x : Fin B → ℝ) (scale : ℝ) (j : Fin B) : ℝ :=
  let m : ℝ := tileMax hB x
  let e : Fin B → ℝ := fun k => Real.exp ((x k - m) * scale * Real.log 2)
  e j / ∑ k : Fin B, e k

/-- Final BF16 global cell produced by Triton stable softmax under `R`. -/
def exactScaledSoftmaxCell (R : RoundingModel) {B : Nat} (hB : 0 < B)
    (x : Fin B → ℝ) (scale : ℝ) (j : Fin B) : MemCell :=
  .of .bf16 (some (R.round .bf16 (exactScaledSoftmaxReal hB x scale j)))

/-- Real scaled stable softmax value with FP32 staging rounding under `R`
(matches TileLang's `T.copy` into `T.alloc_shared(..., T.float32)`). -/
def roundedScaledSoftmaxReal (R : RoundingModel) {B : Nat} (hB : 0 < B)
    (x : Fin B → ℝ) (scale : ℝ) (j : Fin B) : ℝ :=
  let xr : Fin B → ℝ := fun k => R.round .fp32 (x k)
  let sr : ℝ := R.round .fp32 scale
  let m : ℝ := tileMax hB xr
  let e : Fin B → ℝ := fun k => Real.exp ((xr k - m) * sr * Real.log 2)
  e j / ∑ k : Fin B, e k

/-- Final BF16 global cell produced by TileLang stable softmax under `R`. -/
def roundedScaledSoftmaxCell (R : RoundingModel) {B : Nat} (hB : 0 < B)
    (x : Fin B → ℝ) (scale : ℝ) (j : Fin B) : MemCell :=
  .of .bf16 (some (R.round .bf16 (roundedScaledSoftmaxReal R hB x scale j)))

theorem roundedScaledSoftmaxReal_eq_exact (R : RoundingModel)
    (hfp32 : ∀ x : ℝ, R.round .fp32 x = x) {B : Nat} (hB : 0 < B)
    (x : Fin B → ℝ) (scale : ℝ) (j : Fin B) :
    roundedScaledSoftmaxReal R hB x scale j = exactScaledSoftmaxReal hB x scale j := by
  simp only [roundedScaledSoftmaxReal, exactScaledSoftmaxReal, hfp32]

theorem roundedScaledSoftmaxCell_eq_exact (R : RoundingModel)
    (hfp32 : ∀ x : ℝ, R.round .fp32 x = x) {B : Nat} (hB : 0 < B)
    (x : Fin B → ℝ) (scale : ℝ) (j : Fin B) :
    roundedScaledSoftmaxCell R hB x scale j = exactScaledSoftmaxCell R hB x scale j := by
  simp only [roundedScaledSoftmaxCell, exactScaledSoftmaxCell, roundedScaledSoftmaxReal_eq_exact R hfp32]

/-- Unnormalized shifted `exp2` value (negative control 2A). -/
def exactNoNormReal {B : Nat} (hB : 0 < B) (x : Fin B → ℝ) (scale : ℝ) (j : Fin B) : ℝ :=
  let m : ℝ := tileMax hB x
  Real.exp ((x j - m) * scale * Real.log 2)

/-- FP16-quantized MAX-SHIFTED softmax (positive FP16 counterpart to negative control 2B). -/
def exactFp16WithMaxReal (R : RoundingModel) {B : Nat} (hB : 0 < B)
    (x : Fin B → ℝ) (scale : ℝ) (j : Fin B) : ℝ :=
  let m : ℝ := tileMax hB x
  let e : Fin B → ℝ := fun k => R.round .fp16 (Real.exp ((x k - m) * scale * Real.log 2))
  e j / ∑ k : Fin B, e k

/-- FP16-quantized UNSHIFTED softmax (negative control 2B). -/
def exactFp16NoMaxReal (R : RoundingModel) {B : Nat}
    (x : Fin B → ℝ) (scale : ℝ) (j : Fin B) : ℝ :=
  let e : Fin B → ℝ := fun k => R.round .fp16 (Real.exp (x k * scale * Real.log 2))
  e j / ∑ k : Fin B, e k

theorem exp2_mul_log2e (z : ℝ) :
    Real.exp (z * log2e * Real.log 2) = Real.exp z := by
  have hlog : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
  unfold log2e
  congr 1
  field_simp [hlog]

/-- At `R = .triv` and `scale = log₂(e)`, `roundedScaledSoftmaxReal` equals exact natural
stable softmax `Real.exp (x j - m) / ∑ k, Real.exp (x k - m) = Real.exp (x j) / ∑ k, Real.exp (x k)`,
matching `bench/examples/SoftmaxStable/RealCorrect.lean` identically. -/
theorem roundedScaledSoftmaxReal_triv_log2e {B : Nat} (hB : 0 < B) (x : Fin B → ℝ) (j : Fin B) :
    roundedScaledSoftmaxReal .triv hB x log2e j =
      Real.exp (x j) / ∑ k : Fin B, Real.exp (x k) := by
  unfold roundedScaledSoftmaxReal
  simp only [RoundingModel.triv_round, id, exp2_mul_log2e]
  exact (congrFun (naive_eq_stable x (tileMax hB x)) j).symm

theorem softmax_denom_pos {B : Nat} (hB : 0 < B) (f : Fin B → ℝ) :
    0 < ∑ k : Fin B, Real.exp (f k) := by
  obtain ⟨k0⟩ : Nonempty (Fin B) := ⟨⟨0, hB⟩⟩
  exact Finset.sum_pos (fun k _ => Real.exp_pos (f k)) ⟨k0, Finset.mem_univ k0⟩

/-- Row-wise BF16 functional memory update. -/
def wrRowBf16 (m : RegionName → Nat → MemCell) (reg : RegionName) (row B : Nat)
    (vals : Fin B → ℝ) : RegionName → Nat → MemCell := fun r o =>
  if h : r = reg ∧ row * B ≤ o ∧ o < row * B + B then
    MemCell.of .bf16 (FloatDType.bf16.ofReal (vals ⟨o - row * B, Nat.sub_lt_left_of_lt_add h.2.1 h.2.2⟩))
  else m r o

theorem wrRowBf16_at (m : RegionName → Nat → MemCell) (reg : RegionName) (row B : Nat)
    (vals : Fin B → ℝ) (j : Fin B) :
    wrRowBf16 m reg row B vals reg (row * B + j.val) =
      MemCell.of .bf16 (FloatDType.bf16.ofReal (vals j)) := by
  have hcond : reg = reg ∧ row * B ≤ row * B + j.val ∧ row * B + j.val < row * B + B :=
    ⟨rfl, Nat.le_add_right _ _, Nat.add_lt_add_left j.isLt _⟩
  dsimp only [wrRowBf16]
  rw [dif_pos hcond]
  congr 2
  exact congrArg vals (Fin.ext (Nat.add_sub_cancel_left (row * B) j.val))

theorem wrRowBf16_other (m : RegionName → Nat → MemCell) (reg : RegionName) (row B : Nat)
    (vals : Fin B → ℝ) (r : RegionName) (o : Nat)
    (h : ¬ (r = reg ∧ ∃ j : Fin B, o = row * B + j.val)) :
    wrRowBf16 m reg row B vals r o = m r o := by
  have hn : ¬ (r = reg ∧ row * B ≤ o ∧ o < row * B + B) := by
    rintro ⟨rfl, h1, h2⟩
    exact h ⟨rfl, ⟨o - row * B, Nat.sub_lt_left_of_lt_add h1 h2⟩, (Nat.add_sub_of_le h1).symm⟩
  simp [wrRowBf16, hn]

private theorem foldl_writeMemAsR_bf16_row (R : RoundingModel) (s : BlockState)
    (reg : RegionName) (row B : Nat) (vals : TileIndex [B] → ℝ) :
    ((TileShape.allIndices [B]).foldl
      (fun acc (k : TileIndex [B]) =>
        acc.writeMemAsR R .bf16 reg (row * B + k.1.val) (some (vals k) : TileCarrier .bf16)) s).mem =
    wrRowBf16 s.mem reg row B (fun j => R.round .bf16 (vals (j, PUnit.unit))) := by
  funext r o
  by_cases h : r = reg ∧ row * B ≤ o ∧ o < row * B + B
  · obtain ⟨rfl, h1, h2⟩ := h
    let j : Fin B := ⟨o - row * B, Nat.sub_lt_left_of_lt_add h1 h2⟩
    have ho : o = row * B + j.val := (Nat.add_sub_of_le h1).symm
    rw [ho, wrRowBf16_at]
    have hgo : ∀ (l : List (TileIndex [B])) (acc : BlockState),
        ((j, PUnit.unit) ∈ l ∨
          acc.mem r (row * B + j.val) =
            MemCell.of .bf16 (FloatDType.bf16.ofReal (R.round .bf16 (vals (j, PUnit.unit))))) →
        (l.foldl (fun a k =>
            a.writeMemAsR R .bf16 r (row * B + k.1.val) (some (vals k) : TileCarrier .bf16)) acc).mem
          r (row * B + j.val) =
        MemCell.of .bf16 (FloatDType.bf16.ofReal (R.round .bf16 (vals (j, PUnit.unit)))) := by
      intro l
      induction l with
      | nil =>
        intro acc hc
        rcases hc with hm | heq
        · cases hm
        · exact heq
      | cons hd tl ih =>
        intro acc hc
        rw [List.foldl_cons]
        apply ih
        by_cases hhd : hd.1 = j
        · right
          have hhd' : hd = (j, PUnit.unit) := Prod.ext hhd rfl
          subst hhd'
          simp [BlockState.writeMemAsR, RoundingModel.storeValue, FloatDType.storeValue,
            FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot]
        · have hne : j.val ≠ hd.1.val := fun eq => hhd (Fin.ext eq.symm)
          rcases hc with hm | heq
          · rcases List.mem_cons.mp hm with hEq | htl
            · exact absurd (congrArg Prod.fst hEq).symm hhd
            · exact Or.inl htl
          · right
            have hmem' : (acc.writeMemAsR R .bf16 r (row * B + hd.1.val)
                (some (vals hd) : TileCarrier .bf16)).mem r (row * B + j.val) =
                acc.mem r (row * B + j.val) := by
              simp [BlockState.writeMemAsR, hne]
            rw [hmem', heq]
    exact hgo _ s (Or.inl (TileShape.mem_allIndices [B] (j, PUnit.unit)))
  · rw [wrRowBf16_other s.mem reg row B _ r o (by
      rintro ⟨rfl, j, rfl⟩
      exact h ⟨rfl, Nat.le_add_right _ _, Nat.add_lt_add_left j.isLt _⟩)]
    have hpres : ∀ (l : List (TileIndex [B])) (acc : BlockState),
        (l.foldl (fun a k =>
            a.writeMemAsR R .bf16 reg (row * B + k.1.val) (some (vals k) : TileCarrier .bf16)) acc).mem r o =
          acc.mem r o := by
      intro l
      induction l with
      | nil => intro acc; rfl
      | cons hd tl ih =>
        intro acc
        rw [List.foldl_cons, ih]
        have hne : ¬ (r = reg ∧ o = row * B + hd.1.val) := by
          rintro ⟨rfl, rfl⟩
          exact h ⟨rfl, Nat.le_add_right _ _, Nat.add_lt_add_left hd.1.isLt _⟩
        simp [BlockState.writeMemAsR, hne]
    exact hpres _ s

/-! ## Section 2: Closed-form `execR R` for Triton Softmax, TileLang-lowered Softmax, and Negative Controls -/

private theorem tile_reduceMax_some {B : Nat} (hB : 0 < B) (g : TileIndex [B] → ℝ) :
    Tile.reduceMax (shape := [B]) ⟨0, by simp⟩ Bool.false (⟨fun i => some (g i)⟩ : Tile .real [B]) =
      some ⟨fun _ => some (tileMax hB (fun k => g (k, PUnit.unit)))⟩ := by
  simp only [Tile.reduceMax, Tile.reduceMaxDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex, hB, ↓reduceDIte]
  congr 1
  ext ⟨⟩
  have hne : (Finset.univ : Finset (Fin B)).Nonempty := by
    obtain ⟨n, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
    exact Finset.univ_nonempty
  change Finset.univ.sup' hne (fun k : Fin B => ((g (k, PUnit.unit) : ℝ) : WithBot ℝ)) =
    ((Finset.univ.sup' hne (fun k : Fin B => g (k, PUnit.unit)) : ℝ) : WithBot ℝ)
  have hhom : ∀ (s : Finset (Fin B)) (hs : s.Nonempty),
      s.sup' hs (fun k => ((g (k, PUnit.unit) : ℝ) : WithBot ℝ)) =
        ((s.sup' hs (fun k => g (k, PUnit.unit)) : ℝ) : WithBot ℝ) := by
    intro s hs
    induction hs using Finset.Nonempty.cons_induction with
    | singleton a => rfl
    | cons a t ha ht ih =>
      rw [Finset.sup'_cons (H := ht), Finset.sup'_cons (H := ht), ih]
      rfl
  exact hhom Finset.univ hne

private theorem tile_reduceSum_some {B : Nat} (g : TileIndex [B] → ℝ) :
    (Tile.reduceSum (shape := [B]) ⟨0, by simp⟩ Bool.false (⟨fun i => some (g i)⟩ : Tile .real [B])).data PUnit.unit =
      some (∑ k : Fin B, g (k, PUnit.unit)) := by
  simp only [Tile.reduceSum, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex]
  change @Finset.sum (Fin B) (WithBot ℝ) _ Finset.univ (fun k => ((g (k, PUnit.unit) : ℝ) : WithBot ℝ)) =
    some (∑ k : Fin B, g (k, PUnit.unit))
  rw [← WithBot.coe_sum]; rfl

private theorem withBot_realSub_some (a b : ℝ) :
    WithBot.realSub (some a) (some b) = some (a - b) := rfl

private theorem withBot_realMul_some (a b : ℝ) :
    WithBot.realMul (some a) (some b) = some (a * b) := rfl

private theorem withBot_realExp2_some (x : ℝ) :
    WithBot.realExp2 (some x) = some (Real.exp (x * Real.log 2)) := rfl

private theorem withBot_realDiv_some (x y : ℝ) :
    WithBot.realDiv (some x) (some y) = some (x / y) := rfl

private theorem sm_evalOpR_ref (R : RoundingModel) {dtype : TileDType} {shape : TileShape}
    (name : RegName) (s : BlockState) :
    evalOpR R (.ref dtype shape name) s = s.regs dtype shape name := by
  simp [evalOpR]

private theorem sm_evalOpR_withPrecision_real (R : RoundingModel)
    (prec : IndexComputePrecision) {shape : TileShape}
    (a : Op .real shape) (s : BlockState) :
    @evalOpR .real shape R (.withPrecision .real prec a) s = evalOpR R a s := by
  change evalOpR R (.withPrecision .real prec a) s = _
  conv_lhs => unfold evalOpR
  rfl

private theorem sm_evalOpR_castFloat_real (R : RoundingModel) {src : FloatDType}
    {shape : TileShape} (a : Op src.toTileDType shape) (s : BlockState) :
    @evalOpR .real shape R (.castFloat src .real a) s =
      (evalOpR R a s).map fun va => ⟨fun i => R.cast src .real (va.data i)⟩ := by
  change evalOpR R (.castFloat src .real a) s = _
  simp only [evalOpR, bind, Option.bind, Option.map]
  cases evalOpR R a s <;> rfl

private theorem sm_evalOpR_castFloat_fp32 (R : RoundingModel) {src : FloatDType}
    {shape : TileShape} (a : Op src.toTileDType shape) (s : BlockState) :
    @evalOpR .fp32 shape R (.castFloat src .fp32 a) s =
      (evalOpR R a s).map fun va => ⟨fun i => R.cast src .fp32 (va.data i)⟩ := by
  change evalOpR R (.castFloat src .fp32 a) s = _
  simp only [evalOpR, bind, Option.bind, Option.map]
  cases evalOpR R a s <;> rfl

private theorem sm_evalOpR_castFloat_fp16 (R : RoundingModel) {src : FloatDType}
    {shape : TileShape} (a : Op src.toTileDType shape) (s : BlockState) :
    @evalOpR .fp16 shape R (.castFloat src .fp16 a) s =
      (evalOpR R a s).map fun va => ⟨fun i => R.cast src .fp16 (va.data i)⟩ := by
  change evalOpR R (.castFloat src .fp16 a) s = _
  simp only [evalOpR, bind, Option.bind, Option.map]
  cases evalOpR R a s <;> rfl

private theorem sm_evalOpR_castFloat_bf16 (R : RoundingModel) {src : FloatDType}
    {shape : TileShape} (a : Op src.toTileDType shape) (s : BlockState) :
    @evalOpR .bf16 shape R (.castFloat src .bf16 a) s =
      (evalOpR R a s).map fun va => ⟨fun i => R.cast src .bf16 (va.data i)⟩ := by
  change evalOpR R (.castFloat src .bf16 a) s = _
  simp only [evalOpR, bind, Option.bind, Option.map]
  cases evalOpR R a s <;> rfl

private theorem sm_evalOpR_reduceMax_1d (R : RoundingModel) {B : Nat}
    (a : Op .real [B]) (s : BlockState) :
    @evalOpR .real [] R (Op.reduceMax (shape := [B]) ⟨0, by simp⟩ Bool.false a) s =
      (evalOpR R a s).bind (Tile.reduceMax (shape := [B]) ⟨0, by simp⟩ Bool.false) := by
  conv_lhs => unfold evalOpR
  simp only [bind, Option.bind]

private theorem sm_evalOpR_reduceSum_1d (R : RoundingModel) {B : Nat}
    (a : Op .real [B]) (s : BlockState) :
    @evalOpR .real [] R (Op.reduceSum (shape := [B]) ⟨0, by simp⟩ Bool.false a) s =
      (evalOpR R a s).map (Tile.reduceSum (shape := [B]) ⟨0, by simp⟩ Bool.false) := by
  conv_lhs => unfold evalOpR
  simp only [bind, pure, Option.bind, Option.map]
  cases evalOpR R a s <;> rfl

private theorem sm_evalOpR_exp2 (R : RoundingModel) {shape : TileShape}
    (a : Op .real shape) (s : BlockState) :
    @evalOpR .real shape R (.exp2 a) s =
      (evalOpR R a s).map (Tile.uop WithBot.realExp2) := by
  simp only [evalOpR, bind, pure, Option.bind, Option.map]
  cases evalOpR R a s <;> rfl

private theorem sm_evalOpR_load_bf16 (R : RoundingModel) {shape : TileShape}
    (reg : RegionName) (off : Op .nat shape) (s : BlockState) :
    @evalOpR .bf16 shape R (.load .bf16 (.region reg off) .none) s =
      (evalOpR R off s).map fun vo => ⟨fun i => s.readMemValue .bf16 (Region.cast reg) (vo.data i)⟩ := by
  simp only [evalOpR, bind, Option.bind, Option.map]
  cases evalOpR R off s <;> rfl

private theorem tritonSoftmaxAlg_body_eq (B : Nat) :
    (tritonSoftmaxAlg B).body =
      [ .assign .nat [] "row" (.programId 0),
        .assign .nat [B] "offs"
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "row") (.constNat B)) (.arange B)),
        .assign .bf16 [B] "__veritile_load_0"
          (.load .bf16 (.region ⟨"X"⟩ (.ref .nat [B] "offs")) .none),
        .assign .real [B] "x"
          (.castFloat .bf16 .real (.ref .bf16 [B] "__veritile_load_0")),
        .assign .bf16 [] "__veritile_load_1"
          (.load .bf16 (.region ⟨"Scale"⟩ (.constNat 0)) .none),
        .assign .real [] "s_log2e"
          (.castFloat .bf16 .real (.ref .bf16 [] "__veritile_load_1")),
        .assign .real [] "m"
          (Op.reduceMax (shape := [B]) ⟨0, by simp⟩ Bool.false (.ref .real [B] "x")),
        .assign .real [B] "e"
          (.exp2 (.mul .real .scalarR
            (.sub .real .scalarR (.ref .real [B] "x") (.ref .real [] "m"))
            (.ref .real [] "s_log2e"))),
        .assign .real [] "s"
          (Op.reduceSum (shape := [B]) ⟨0, by simp⟩ Bool.false (.ref .real [B] "e")),
        .assign .real [B] "y"
          (.div .real .scalarR (.ref .real [B] "e") (.ref .real [] "s")),
        .store .bf16 [B] (.region ⟨"Y"⟩ (.ref .nat [B] "offs"))
          (.castFloat .real .bf16 (.withPrecision .real .fp32 (.ref .real [B] "y")))
          .none ] := rfl

private theorem tritonSoftmaxNoNormAlg_body_eq (B : Nat) :
    (tritonSoftmaxNoNormAlg B).body =
      [ .assign .nat [] "row" (.programId 0),
        .assign .nat [B] "offs"
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "row") (.constNat B)) (.arange B)),
        .assign .bf16 [B] "__veritile_load_0"
          (.load .bf16 (.region ⟨"X"⟩ (.ref .nat [B] "offs")) .none),
        .assign .real [B] "x"
          (.castFloat .bf16 .real (.ref .bf16 [B] "__veritile_load_0")),
        .assign .bf16 [] "__veritile_load_1"
          (.load .bf16 (.region ⟨"Scale"⟩ (.constNat 0)) .none),
        .assign .real [] "s_log2e"
          (.castFloat .bf16 .real (.ref .bf16 [] "__veritile_load_1")),
        .assign .real [] "m"
          (Op.reduceMax (shape := [B]) ⟨0, by simp⟩ Bool.false (.ref .real [B] "x")),
        .assign .real [B] "e"
          (.exp2 (.mul .real .scalarR
            (.sub .real .scalarR (.ref .real [B] "x") (.ref .real [] "m"))
            (.ref .real [] "s_log2e"))),
        .store .bf16 [B] (.region ⟨"Y"⟩ (.ref .nat [B] "offs"))
          (.castFloat .real .bf16 (.withPrecision .real .fp32 (.ref .real [B] "e")))
          .none ] := rfl

private theorem tritonSoftmaxFp16Alg_body_eq (B : Nat) :
    (tritonSoftmaxFp16Alg B).body =
      [ .assign .nat [] "row" (.programId 0),
        .assign .nat [B] "offs"
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "row") (.constNat B)) (.arange B)),
        .assign .bf16 [B] "__veritile_load_0"
          (.load .bf16 (.region ⟨"X"⟩ (.ref .nat [B] "offs")) .none),
        .assign .real [B] "x"
          (.castFloat .bf16 .real (.ref .bf16 [B] "__veritile_load_0")),
        .assign .bf16 [] "__veritile_load_1"
          (.load .bf16 (.region ⟨"Scale"⟩ (.constNat 0)) .none),
        .assign .real [] "s_log2e"
          (.castFloat .bf16 .real (.ref .bf16 [] "__veritile_load_1")),
        .assign .real [] "m"
          (Op.reduceMax (shape := [B]) ⟨0, by simp⟩ Bool.false (.ref .real [B] "x")),
        .assign .fp16 [B] "e"
          (.castFloat .real .fp16 (.withPrecision .real .fp32
            (.exp2 (.mul .real .scalarR
              (.sub .real .scalarR (.ref .real [B] "x") (.ref .real [] "m"))
              (.ref .real [] "s_log2e"))))),
        .assign .real [B] "e32"
          (.castFloat .fp16 .real (.ref .fp16 [B] "e")),
        .assign .real [] "s"
          (Op.reduceSum (shape := [B]) ⟨0, by simp⟩ Bool.false (.ref .real [B] "e32")),
        .assign .real [B] "y"
          (.div .real .scalarR (.ref .real [B] "e32") (.ref .real [] "s")),
        .store .bf16 [B] (.region ⟨"Y"⟩ (.ref .nat [B] "offs"))
          (.castFloat .real .bf16 (.withPrecision .real .fp32 (.ref .real [B] "y")))
          .none ] := rfl

private theorem tritonSoftmaxNoMaxFp16Alg_body_eq (B : Nat) :
    (tritonSoftmaxNoMaxFp16Alg B).body =
      [ .assign .nat [] "row" (.programId 0),
        .assign .nat [B] "offs"
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "row") (.constNat B)) (.arange B)),
        .assign .bf16 [B] "__veritile_load_0"
          (.load .bf16 (.region ⟨"X"⟩ (.ref .nat [B] "offs")) .none),
        .assign .real [B] "x"
          (.castFloat .bf16 .real (.ref .bf16 [B] "__veritile_load_0")),
        .assign .bf16 [] "__veritile_load_1"
          (.load .bf16 (.region ⟨"Scale"⟩ (.constNat 0)) .none),
        .assign .real [] "s_log2e"
          (.castFloat .bf16 .real (.ref .bf16 [] "__veritile_load_1")),
        .assign .fp16 [B] "e"
          (.castFloat .real .fp16 (.withPrecision .real .fp32
            (.exp2 (.mul .real .scalarR (.ref .real [B] "x") (.ref .real [] "s_log2e"))))),
        .assign .real [B] "e32"
          (.castFloat .fp16 .real (.ref .fp16 [B] "e")),
        .assign .real [] "s"
          (Op.reduceSum (shape := [B]) ⟨0, by simp⟩ Bool.false (.ref .real [B] "e32")),
        .assign .real [B] "y"
          (.div .real .scalarR (.ref .real [B] "e32") (.ref .real [] "s")),
        .store .bf16 [B] (.region ⟨"Y"⟩ (.ref .nat [B] "offs"))
          (.castFloat .real .bf16 (.withPrecision .real .fp32 (.ref .real [B] "y")))
          .none ] := rfl

/-- Staged `AlgKernel` body matching TileLang's `T.copy` into `T.alloc_shared(..., T.float32)`
followed by `T.reduce_max`, `T.Parallel` + `T.exp2`, `T.reduce_sum`, and `T.Parallel` `/`.
Applies `R.round .fp32` at the shared-memory staging boundary for EVERY `RoundingModel R`. -/
def tilelangSoftmaxInnerBody (B : Nat) : List Stmt :=
  [ .assign .nat [] "row" (.programId 0),
    .assign .nat [B] "offs"
      (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "row") (.constNat B)) (.arange B)),
    .assign .bf16 [B] "__veritile_load_0"
      (.load .bf16 (.region ⟨"X"⟩ (.ref .nat [B] "offs")) .none),
    .assign .real [B] "x"
      (.castFloat .fp32 .real (.castFloat .bf16 .fp32 (.ref .bf16 [B] "__veritile_load_0"))),
    .assign .bf16 [] "__veritile_load_1"
      (.load .bf16 (.region ⟨"Scale"⟩ (.constNat 0)) .none),
    .assign .real [] "s_log2e"
      (.castFloat .fp32 .real (.castFloat .bf16 .fp32 (.ref .bf16 [] "__veritile_load_1"))),
    .assign .real [] "m"
      (Op.reduceMax (shape := [B]) ⟨0, by simp⟩ Bool.false (.ref .real [B] "x")),
    .assign .real [B] "e"
      (.exp2 (.mul .real .scalarR
        (.sub .real .scalarR (.ref .real [B] "x") (.ref .real [] "m"))
        (.ref .real [] "s_log2e"))),
    .assign .real [] "s"
      (Op.reduceSum (shape := [B]) ⟨0, by simp⟩ Bool.false (.ref .real [B] "e")),
    .assign .real [B] "y"
      (.div .real .scalarR (.ref .real [B] "e") (.ref .real [] "s")),
    .store .bf16 [B] (.region ⟨"Y"⟩ (.ref .nat [B] "offs"))
      (.castFloat .real .bf16 (.withPrecision .real .fp32 (.ref .real [B] "y")))
      .none ]

/-- Exact per-block execution of `tritonSoftmaxAlg B` for EVERY `RoundingModel R`,
EVERY `0 < B`, and EVERY `BlockState s`. -/
theorem tritonSoftmaxAlg_execR (R : RoundingModel) {B : Nat} (hB : 0 < B) (s : BlockState) :
    ∃ f, execR R (tritonSoftmaxAlg B) s = some f ∧
      f.mem = wrRowBf16 s.mem ⟨"Y"⟩ (s.pids 0) B
        (fun j => R.round .bf16
          (exactScaledSoftmaxReal hB (readRowBf16 s.mem ⟨"X"⟩ (s.pids 0) B)
            (rdBf16 s.mem ⟨"Scale"⟩ 0) j)) ∧
      f.pids = s.pids := by
  unfold execR
  rw [tritonSoftmaxAlg_body_eq]
  simp only [stepStmtsR, stepStmtR, FloatDType.toTileDType,
    sm_evalOpR_ref, sm_evalOpR_withPrecision_real,
    sm_evalOpR_castFloat_real, sm_evalOpR_castFloat_bf16,
    sm_evalOpR_reduceMax_1d, sm_evalOpR_reduceSum_1d, sm_evalOpR_exp2,
    evalOpR, BlockState.setReg, readMemValue_bf16_eq,
    Tile.bop, Tile.uop, Tile.vec, Tile.scalar, Region.cast,
    NumericDType.mul, NumericDType.add, NumericDType.sub, NumericDType.div,
    Broadcast.leftIndex, Broadcast.rightIndex, castTile,
    BlockState.writeMemTypedR, bind, Option.bind, Option.map, ↓reduceDIte, ↓reduceIte, String.reduceEq,
    tile_reduceMax_some hB, tile_reduceSum_some,
    withBot_realSub_some, withBot_realMul_some, withBot_realExp2_some, withBot_realDiv_some,
    RoundingModel.cast, RoundingModel.roundW, RoundingModel.round_real,
    FloatDType.ofWithBot, FloatDType.toWithBot, WithBot.map, id]
  refine ⟨_, rfl, ?_, ?_⟩
  · rw [foldl_writeMemAsR_bf16_row]
    congr 1; funext j; exact R.round_idem .bf16 _
  · have hp : ∀ (l : List (TileIndex [B])) (acc : BlockState)
        (g : TileIndex [B] → TileCarrier .bf16),
        (l.foldl (fun a k => a.writeMemAsR R .bf16 ⟨"Y"⟩ (s.pids 0 * B + k.1.val) (g k)) acc).pids =
        acc.pids := by
      intro l
      induction l with
      | nil => intro _ _; rfl
      | cons hd tl ih => intro acc g; rw [List.foldl_cons, ih]; rfl
    rw [hp]

/-- Exact per-block execution of `tilelangSoftmaxInnerBody B` for EVERY `RoundingModel R`,
EVERY `0 < B`, and EVERY `BlockState s` (applies `R.round .fp32` at the staging boundary). -/
theorem tilelangSoftmaxInner_execR (R : RoundingModel) {B : Nat} (hB : 0 < B) (s : BlockState) :
    ∃ f, stepStmtsR R (tilelangSoftmaxInnerBody B) s = some f ∧
      f.mem = wrRowBf16 s.mem ⟨"Y"⟩ (s.pids 0) B
        (fun j => R.round .bf16
          (roundedScaledSoftmaxReal R hB (readRowBf16 s.mem ⟨"X"⟩ (s.pids 0) B)
            (rdBf16 s.mem ⟨"Scale"⟩ 0) j)) ∧
      f.pids = s.pids := by
  unfold tilelangSoftmaxInnerBody
  simp only [stepStmtsR, stepStmtR, FloatDType.toTileDType,
    sm_evalOpR_ref, sm_evalOpR_withPrecision_real,
    sm_evalOpR_castFloat_real, sm_evalOpR_castFloat_fp32, sm_evalOpR_castFloat_bf16,
    sm_evalOpR_reduceMax_1d, sm_evalOpR_reduceSum_1d, sm_evalOpR_exp2,
    evalOpR, BlockState.setReg, readMemValue_bf16_eq,
    Tile.bop, Tile.uop, Tile.vec, Tile.scalar, Region.cast,
    NumericDType.mul, NumericDType.add, NumericDType.sub, NumericDType.div,
    Broadcast.leftIndex, Broadcast.rightIndex, castTile,
    BlockState.writeMemTypedR, bind, Option.bind, Option.map, ↓reduceDIte, ↓reduceIte, String.reduceEq,
    tile_reduceMax_some hB, tile_reduceSum_some,
    withBot_realSub_some, withBot_realMul_some, withBot_realExp2_some, withBot_realDiv_some,
    RoundingModel.cast, RoundingModel.roundW, RoundingModel.round_real,
    FloatDType.ofWithBot, FloatDType.toWithBot, WithBot.map, id]
  refine ⟨_, rfl, ?_, ?_⟩
  · rw [foldl_writeMemAsR_bf16_row]
    congr 1; funext j; exact R.round_idem .bf16 _
  · have hp : ∀ (l : List (TileIndex [B])) (acc : BlockState)
        (g : TileIndex [B] → TileCarrier .bf16),
        (l.foldl (fun a k => a.writeMemAsR R .bf16 ⟨"Y"⟩ (s.pids 0 * B + k.1.val) (g k)) acc).pids =
        acc.pids := by
      intro l
      induction l with
      | nil => intro _ _; rfl
      | cons hd tl ih => intro acc g; rw [List.foldl_cons, ih]; rfl
    rw [hp]

/-- Exact per-block execution of negative control 2A (`tritonSoftmaxNoNormAlg B`). -/
theorem tritonSoftmaxNoNormAlg_execR (R : RoundingModel) {B : Nat} (hB : 0 < B) (s : BlockState) :
    ∃ f, execR R (tritonSoftmaxNoNormAlg B) s = some f ∧
      f.mem = wrRowBf16 s.mem ⟨"Y"⟩ (s.pids 0) B
        (fun j => R.round .bf16
          (exactNoNormReal hB (readRowBf16 s.mem ⟨"X"⟩ (s.pids 0) B)
            (rdBf16 s.mem ⟨"Scale"⟩ 0) j)) ∧
      f.pids = s.pids := by
  unfold execR
  rw [tritonSoftmaxNoNormAlg_body_eq]
  simp only [stepStmtsR, stepStmtR, FloatDType.toTileDType,
    sm_evalOpR_ref, sm_evalOpR_withPrecision_real,
    sm_evalOpR_castFloat_real, sm_evalOpR_castFloat_bf16,
    sm_evalOpR_reduceMax_1d, sm_evalOpR_exp2,
    evalOpR, BlockState.setReg, readMemValue_bf16_eq,
    Tile.bop, Tile.uop, Tile.vec, Tile.scalar, Region.cast,
    NumericDType.mul, NumericDType.add, NumericDType.sub,
    Broadcast.leftIndex, Broadcast.rightIndex, castTile,
    BlockState.writeMemTypedR, bind, Option.bind, Option.map, ↓reduceDIte, ↓reduceIte, String.reduceEq,
    tile_reduceMax_some hB, withBot_realSub_some, withBot_realMul_some, withBot_realExp2_some,
    RoundingModel.cast, RoundingModel.roundW, RoundingModel.round_real,
    FloatDType.ofWithBot, FloatDType.toWithBot, WithBot.map, id]
  refine ⟨_, rfl, ?_, ?_⟩
  · rw [foldl_writeMemAsR_bf16_row]
    congr 1; funext j; exact R.round_idem .bf16 _
  · have hp : ∀ (l : List (TileIndex [B])) (acc : BlockState)
        (g : TileIndex [B] → TileCarrier .bf16),
        (l.foldl (fun a k => a.writeMemAsR R .bf16 ⟨"Y"⟩ (s.pids 0 * B + k.1.val) (g k)) acc).pids =
        acc.pids := by
      intro l
      induction l with
      | nil => intro _ _; rfl
      | cons hd tl ih => intro acc g; rw [List.foldl_cons, ih]; rfl
    rw [hp]

/-- Exact per-block execution of the positive FP16 max-shifted counterpart (`tritonSoftmaxFp16Alg B`). -/
theorem tritonSoftmaxFp16Alg_execR (R : RoundingModel) {B : Nat} (hB : 0 < B) (s : BlockState) :
    ∃ f, execR R (tritonSoftmaxFp16Alg B) s = some f ∧
      f.mem = wrRowBf16 s.mem ⟨"Y"⟩ (s.pids 0) B
        (fun j => R.round .bf16
          (exactFp16WithMaxReal R hB (readRowBf16 s.mem ⟨"X"⟩ (s.pids 0) B)
            (rdBf16 s.mem ⟨"Scale"⟩ 0) j)) ∧
      f.pids = s.pids := by
  unfold execR
  rw [tritonSoftmaxFp16Alg_body_eq]
  simp only [stepStmtsR, stepStmtR, FloatDType.toTileDType,
    sm_evalOpR_ref, sm_evalOpR_withPrecision_real,
    sm_evalOpR_castFloat_real, sm_evalOpR_castFloat_fp16, sm_evalOpR_castFloat_bf16,
    sm_evalOpR_reduceMax_1d, sm_evalOpR_reduceSum_1d, sm_evalOpR_exp2,
    evalOpR, BlockState.setReg, readMemValue_bf16_eq,
    Tile.bop, Tile.uop, Tile.vec, Tile.scalar, Region.cast,
    NumericDType.mul, NumericDType.add, NumericDType.sub, NumericDType.div,
    Broadcast.leftIndex, Broadcast.rightIndex, castTile,
    BlockState.writeMemTypedR, bind, Option.bind, Option.map, ↓reduceDIte, ↓reduceIte, String.reduceEq,
    tile_reduceMax_some hB, tile_reduceSum_some,
    withBot_realSub_some, withBot_realMul_some, withBot_realExp2_some, withBot_realDiv_some,
    RoundingModel.cast, RoundingModel.roundW, RoundingModel.round_real,
    FloatDType.ofWithBot, FloatDType.toWithBot, WithBot.map, id]
  refine ⟨_, rfl, ?_, ?_⟩
  · rw [foldl_writeMemAsR_bf16_row]
    congr 1; funext j; exact R.round_idem .bf16 _
  · have hp : ∀ (l : List (TileIndex [B])) (acc : BlockState)
        (g : TileIndex [B] → TileCarrier .bf16),
        (l.foldl (fun a k => a.writeMemAsR R .bf16 ⟨"Y"⟩ (s.pids 0 * B + k.1.val) (g k)) acc).pids =
        acc.pids := by
      intro l
      induction l with
      | nil => intro _ _; rfl
      | cons hd tl ih => intro acc g; rw [List.foldl_cons, ih]; rfl
    rw [hp]

/-- Exact per-block execution of negative control 2B (`tritonSoftmaxNoMaxFp16Alg B`). -/
theorem tritonSoftmaxNoMaxFp16Alg_execR (R : RoundingModel) (B : Nat) (s : BlockState) :
    ∃ f, execR R (tritonSoftmaxNoMaxFp16Alg B) s = some f ∧
      f.mem = wrRowBf16 s.mem ⟨"Y"⟩ (s.pids 0) B
        (fun j => R.round .bf16
          (exactFp16NoMaxReal R (readRowBf16 s.mem ⟨"X"⟩ (s.pids 0) B)
            (rdBf16 s.mem ⟨"Scale"⟩ 0) j)) ∧
      f.pids = s.pids := by
  unfold execR
  rw [tritonSoftmaxNoMaxFp16Alg_body_eq]
  simp only [stepStmtsR, stepStmtR, FloatDType.toTileDType,
    sm_evalOpR_ref, sm_evalOpR_withPrecision_real,
    sm_evalOpR_castFloat_real, sm_evalOpR_castFloat_fp16, sm_evalOpR_castFloat_bf16,
    sm_evalOpR_reduceSum_1d, sm_evalOpR_exp2,
    evalOpR, BlockState.setReg, readMemValue_bf16_eq,
    Tile.bop, Tile.uop, Tile.vec, Tile.scalar, Region.cast,
    NumericDType.mul, NumericDType.add, NumericDType.div,
    Broadcast.leftIndex, Broadcast.rightIndex, castTile,
    BlockState.writeMemTypedR, bind, Option.bind, Option.map, ↓reduceDIte, ↓reduceIte, String.reduceEq,
    tile_reduceSum_some, withBot_realMul_some, withBot_realExp2_some, withBot_realDiv_some,
    RoundingModel.cast, RoundingModel.roundW, RoundingModel.round_real,
    FloatDType.ofWithBot, FloatDType.toWithBot, WithBot.map, id]
  refine ⟨_, rfl, ?_, ?_⟩
  · rw [foldl_writeMemAsR_bf16_row]
    congr 1; funext j; exact R.round_idem .bf16 _
  · have hp : ∀ (l : List (TileIndex [B])) (acc : BlockState)
        (g : TileIndex [B] → TileCarrier .bf16),
        (l.foldl (fun a k => a.writeMemAsR R .bf16 ⟨"Y"⟩ (s.pids 0 * B + k.1.val) (g k)) acc).pids =
        acc.pids := by
      intro l
      induction l with
      | nil => intro _ _; rfl
      | cons hd tl ih => intro acc g; rw [List.foldl_cons, ih]; rfl
    rw [hp]

/-! ## Section 3: AST-Driven TileLang A5 Softmax Execution (A3.4-f + A5.2 + A5.5 + A5.7) -/

/-- Resolve a TileLang buffer operand (`ident` or slice) in `f` to an `Expr.Region`. -/
def smResolveBuffer (f : Expr.Frame) : Value → Except String Expr.Region
  | .ident n => match f.names.lookup n with
      | some (.region r) => .ok r
      | _ => .error s!"unknown buffer {n}"
  | .index n idxs => do
      let view ← match f.names.lookup n with
        | some (.region r) => .ok r
        | _ => .error s!"unknown buffer {n}"
      view.select (← Expr.subscripts f idxs)
  | _ => .error "expected a buffer operand"

/-- Execute `k` iterations (`0, ..., k - 1`) of a `T.Parallel(k)` loop body via `Expr.step`. -/
def smExecParallelLoop (var : Name) (loopBody : List Statement) :
    Nat → Expr.Frame → Except String Expr.Frame
  | 0, f => .ok f
  | k + 1, f => do
      let fPrev ← smExecParallelLoop var loopBody k f
      let fIter := { fPrev with names := (var, .integer k) :: fPrev.names }
      let fAfter ← loopBody.foldlM Expr.step fIter
      return { fPrev with memory := fAfter.memory }

private def smMkRegion (base : Addr) (shape ty : Value) : Except String Expr.Region := do
  let ns ← match shape with
    | .list xs | .tuple xs => xs.mapM fun
        | .integer n => pure n
        | _ => throw "shape needs specialization"
    | _ => throw "expected a tensor shape"
  let (dtype, int64) ← match ty with
    | .ident `T.int32 => pure (TileDType.int, Bool.false)
    | .ident `T.int64 => pure (.int, Bool.true)
    | .ident `T.bool => pure (.bool, Bool.false)
    | .ident `T.float32 => pure (.fp32, Bool.false)
    | .ident `T.float16 => pure (.fp16, Bool.false)
    | .ident `T.bfloat16 => pure (.bf16, Bool.false)
    | _ => throw "expected one of the six admitted tensor dtypes"
  return ⟨base, Expr.denseAxes ns, dtype, int64⟩

/-- Execute one statement of an admitted TileLang Softmax CTA body:
1. Allocations (`T.alloc_shared` / `T.alloc_fragment`);
2. `T.copy` via **signed A5.2** `Ops.copyContract R`;
3. `T.reduce_max` / `T.reduce_sum` via **signed A5.5** `TileOpCall.run Ops.reduceLibrary`;
4. `T.Parallel` loops via **A3.4-f** `Expr.step`;
5. Scalar statements via **A3.4-f** `Expr.step`. -/
def execTileLangSoftmaxStmt (R : RoundingModel) (allocs : List Allocation) (cta : Cta)
    (f : Expr.Frame) (stmt : Statement) : Except String Expr.Frame := do
  if let .assign (.variable name) (.call _ _) := stmt then
    if let some a := allocs.find? (·.name == name) then
      let (shape, ty) ← match a.form with
        | .shared sh ty | .fragment sh ty | .local sh ty => pure (sh, ty)
        | _ => throw "expected a shaped element allocation"
      let reg ← smMkRegion (a.addr cta 0 0) shape ty
      return { f with names := (name, .region reg) :: f.names, fixed := name :: f.fixed }
  if let .invoke _ _ := stmt then
    let c ← stmt.tileOp
    if c.contract == `T.copy then
      let some srcV := c.operand? `src | throw "T.copy missing src"
      let some dstV := c.operand? `dst | throw "T.copy missing dst"
      let src ← smResolveBuffer f srcV
      let dst ← smResolveBuffer f dstV
      match (Ops.copyContract R (.cta cta) src dst).run f.memory with
      | some σ' => return { f with memory := σ' }
      | none => throw "T.copy contract precondition failed"
    else
      match TileOpCall.run Ops.reduceLibrary (.cta cta) f.names c f.memory with
      | some σ' => return { f with memory := σ' }
      | none => throw s!"tile op {c.contract} contract failed"
  if let .loop _ _ _ _ := stmt then
    let lf ← stmt.loopForm
    unless lf.schedule == .parallel do throw "expected T.Parallel loop"
    let [rng] := lf.ranges | throw "expected 1D T.Parallel loop"
    let .integer 0 := rng.start | throw "expected 0-based unit-stride T.Parallel loop"
    let .integer 1 := rng.step | throw "expected 0-based unit-stride T.Parallel loop"
    let .integer bound ← Expr.eval f rng.stop | throw "expected integer loop bound"
    unless 0 ≤ bound do throw "negative loop bound"
    return (← smExecParallelLoop rng.binder lf.body bound.toNat f)
  Expr.step f stmt

private def smBindGridOne (acc : List (Name × Expr.Scalar)) (b : Name) (e : Value) (i : Nat) :
    Except String (List (Name × Expr.Scalar)) :=
  match e with
  | .integer extent =>
    if (i : Int) < extent ∧ extent ≤ 2 ^ 31 then .ok ((b, .integer i) :: acc)
    else .error "CTA outside int32 grid"
  | _ => .error "grid needs specialization"

/-- Execute an admitted direct TileLang `Program` for one CTA `cta` on `s : DistState`
under `RoundingModel R`. -/
def execTileLangSoftmaxCta (R : RoundingModel) (p : Program) (cta : Cta) (s : DistState) :
    Except String DistState := do
  unless p.mode == .tileLang && p.accepted do throw "program outside the admitted TileLang syntax"
  let .direct proc := p.definition | throw "specialize the kernel factory first"
  let pre := Params.preludeOf proc.body
  let [.kernel _ _ body, .ret (.ident result)] := proc.body.drop pre.length
    | throw "expected a direct TileLang kernel"
  let declarations ← Params.readPrelude {} pre
  let decls := declarations.annotations
  unless (declarations.created.lookup result).isSome do
    throw "return requires a tensor created by T.empty"
  let ctx ← p.kernelContext
  let allocs ← p.allocations
  unless cta.pid.length == ctx.grid.length do throw "CTA outside launch"
  let params ← proc.params.mapM fun
    | .required n => do
        let some (sh, ty) := decls.lookup n | throw s!"missing tensor declaration {n}"
        return (n, .region (← smMkRegion ⟨.global cta.rank, smGlobalReg n, 0⟩ sh ty))
    | _ => throw "specialize kernel parameters first"
  let outputs ← declarations.created.mapM fun (n, sh, ty) => do
    return (n, .region (← smMkRegion ⟨.global cta.rank, smGlobalReg n, 0⟩ sh ty))
  let names0 := params ++ outputs
  let fixed := names0.map Prod.fst ++ ctx.binders
  unless fixed.Nodup do throw "duplicate buffer or grid binder"
  let names ← ((ctx.binders.zip ctx.grid).zip cta.pid).foldlM (init := names0) fun acc ((b, e), i) =>
    smBindGridOne acc b e i
  let fInit : Expr.Frame := ⟨s, names, fixed, some (.real R)⟩
  return (← body.foldlM (execTileLangSoftmaxStmt R allocs cta) fInit).memory

/-! ### Fold lemmas for `ReduceKind.max` and `ReduceKind.sum` -/

private theorem foldl_lift2_max (xs : List Nat) (acc : ℝ) (g : Nat → ℝ) :
    (xs.map (fun j => (some (g j) : WithBot ℝ))).foldl
      (fun a y => Ops.lift₂ Max.max a (y.map id)) (some acc) =
      some (xs.foldl (fun a j => max a (g j)) acc) := by
  induction xs generalizing acc with
  | nil => rfl
  | cons x rest ih =>
    have hstep : Ops.lift₂ Max.max (some acc) ((some (g x) : WithBot ℝ).map id) =
        some (max acc (g x)) := rfl
    change (rest.map (fun j => (some (g j) : WithBot ℝ))).foldl
      (fun a y => Ops.lift₂ Max.max a (y.map id))
      (Ops.lift₂ Max.max (some acc) ((some (g x) : WithBot ℝ).map id)) = _
    rw [hstep, ih (max acc (g x))]
    rfl

private theorem list_foldl_max_range (k : Nat) (g : Nat → ℝ) :
    ((List.range k).map (· + 1)).foldl (fun a j => max a (g j)) (g 0) =
      Finset.univ.sup' Finset.univ_nonempty (fun i : Fin (k + 1) => g i.val) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons,
      List.foldl_nil, ih]
    symm
    have huniv : (Finset.univ : Finset (Fin (k + 2))) =
        insert (Fin.last (k + 1)) (Finset.univ.image Fin.castSucc) := by
      ext i
      simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_image, true_and, true_iff]
      refine Fin.lastCases (Or.inl rfl) (fun j => Or.inr ⟨j, rfl⟩) i
    have hne : (Finset.univ.image (Fin.castSucc : Fin (k + 1) → Fin (k + 2))).Nonempty :=
      Finset.univ_nonempty.image Fin.castSucc
    have hsup : Finset.univ.sup' Finset.univ_nonempty (fun i : Fin (k + 2) => g i.val) =
        (insert (Fin.last (k + 1)) (Finset.univ.image Fin.castSucc)).sup'
          (Finset.insert_nonempty _ _) (fun i : Fin (k + 2) => g i.val) := by
      congr 1
    rw [hsup, Finset.sup'_insert (H := hne), Finset.sup'_image]
    simp only [Function.comp_def, Fin.val_castSucc, Fin.val_last, max_comm]

theorem reduceMax_fold_eq_tileMax {B : Nat} (hB : 0 < B) (g : Nat → ℝ) :
    Ops.ReduceKind.max.fold ((List.range B).map fun j => (some (g j) : WithBot ℝ)) =
      some (tileMax hB (fun i : Fin B => g i.val)) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  rw [List.range_succ_eq_map, List.map_cons]
  change (((List.range k).map (· + 1)).map (fun j => (some (g j) : WithBot ℝ))).foldl
      (fun a y => Ops.lift₂ Max.max a (y.map id)) (some (g 0)) = _
  rw [foldl_lift2_max, list_foldl_max_range]
  rfl

private theorem foldl_lift2_add (xs : List Nat) (acc : ℝ) (g : Nat → ℝ) :
    (xs.map (fun j => (some (g j) : WithBot ℝ))).foldl
      (fun a y => Ops.lift₂ (· + ·) a (y.map id)) (some acc) =
      some (acc + (xs.map g).sum) := by
  induction xs generalizing acc with
  | nil => simp
  | cons x rest ih =>
    have hstep : Ops.lift₂ (· + ·) (some acc) ((some (g x) : WithBot ℝ).map id) =
        some (acc + g x) := rfl
    change (rest.map (fun j => (some (g j) : WithBot ℝ))).foldl
      (fun a y => Ops.lift₂ (· + ·) a (y.map id))
      (Ops.lift₂ (· + ·) (some acc) ((some (g x) : WithBot ℝ).map id)) =
      some (acc + (g x + (rest.map g).sum))
    rw [hstep, ih (acc + g x), add_assoc]

theorem reduceSum_fold_eq_fin_sum {B : Nat} (hB : 0 < B) (g : Nat → ℝ) :
    Ops.ReduceKind.sum.fold ((List.range B).map fun j => (some (g j) : WithBot ℝ)) =
      some (∑ i : Fin B, g i.val) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  rw [List.range_succ_eq_map, List.map_cons, List.map_map]
  change ((List.range k).map (fun j => (some (g (j + 1)) : WithBot ℝ))).foldl
      (fun a y => Ops.lift₂ (· + ·) a (y.map id)) (some (g 0)) = _
  rw [foldl_lift2_add]
  congr 1
  have h1 : g 0 + ((List.range k).map fun x => g (x + 1)).sum =
      ((List.range (k + 1)).map g).sum := by
    rw [List.range_succ_eq_map, List.map_cons, List.sum_cons, List.map_map]; rfl
  rw [h1, Fin.sum_univ_eq_sum_range]
  have h2 : ∀ m : Nat, ((List.range m).map g).sum = ∑ i ∈ Finset.range m, g i := by
    intro m; induction m with
    | zero => simp
    | succ m ih => rw [List.range_succ, List.map_append, List.map_singleton, List.sum_append,
        List.sum_singleton, Finset.sum_range_succ, ih]
  exact h2 (k + 1)

/-! ### Exact per-CTA execution proof for `tilelangSoftmaxProgram M B` -/

private theorem sm_select_row_slice (m B row : Nat) (hrow : row < m) :
    Expr.Region.select { base := smAddr "X" 0, axes := [⟨m, B⟩, ⟨B, 1⟩], dtype := .bf16 }
      [.point (row : Int), .range none none] =
      .ok { base := smAddr "X" (row * B), axes := [⟨B, 1⟩], dtype := .bf16 } := by
  unfold Expr.Region.select
  have h0 : (0 : Int) ≤ (row : Int) := Int.natCast_nonneg row
  have hlt : (row : Int) < (m : Int) := Int.ofNat_lt.mpr hrow
  simp [h0, hlt, Int.toNat_natCast, smAddr]
  rfl

private theorem sm_select_scale_slice :
    Expr.Region.select { base := smAddr "Scale" 0, axes := [⟨1, 1⟩], dtype := .bf16 }
      [.range (some 0) (some 1)] =
      .ok { base := smAddr "Scale" 0, axes := [⟨1, 1⟩], dtype := .bf16 } := by
  unfold Expr.Region.select
  simp [smAddr]
  rfl

private theorem sm_select_1d (base : Addr) (n : Nat) (j : Fin n) (dt : TileDType) :
    Expr.Region.select { base := base, axes := [⟨n, 1⟩], dtype := dt } [.point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + j.val }, axes := [], dtype := dt } := by
  unfold Expr.Region.select
  have h0 : (0 : Int) ≤ (j.val : Int) := Int.natCast_nonneg j.val
  have hlt : (j.val : Int) < (n : Int) := Int.ofNat_lt.mpr j.isLt
  simp [h0, hlt, Int.toNat_natCast]
  rfl

private theorem sm_select_2d (base : Addr) (m B : Nat) (r : Fin m) (j : Fin B) (dt : TileDType) :
    Expr.Region.select { base := base, axes := [⟨m, B⟩, ⟨B, 1⟩], dtype := dt }
      [.point (r.val : Int), .point (j.val : Int)] =
      .ok { base := { base with offset := base.offset + r.val * B + j.val }, axes := [], dtype := dt } := by
  unfold Expr.Region.select
  have h0r : (0 : Int) ≤ (r.val : Int) := Int.natCast_nonneg r.val
  have hltr : (r.val : Int) < (m : Int) := Int.ofNat_lt.mpr r.isLt
  have h0j : (0 : Int) ≤ (j.val : Int) := Int.natCast_nonneg j.val
  have hltj : (j.val : Int) < (B : Int) := Int.ofNat_lt.mpr j.isLt
  simp [h0r, hltr, h0j, hltj, Int.toNat_natCast, Nat.add_assoc]
  rfl

private theorem sm_pointAddr_1d (base : Addr) (n j : Nat) (dt : TileDType) :
    Expr.Region.pointAddr { base := base, axes := [⟨n, 1⟩], dtype := dt } [j] =
      { base with offset := base.offset + j } := by
  simp [Expr.Region.pointAddr]

private theorem sm_copy1d_bf16_to_shared_fp32 (R : RoundingModel) (cta : Cta)
    (srcBase : Addr) (dstName : Name) (len : Nat) (σ : DistState)
    (hsrcSp : srcBase.space = .global cta.rank) :
    let src : Expr.Region := { base := srcBase, axes := [⟨len, 1⟩], dtype := .bf16 }
    let dst : Expr.Region := { base := smSharedAddr cta dstName 0, axes := [⟨len, 1⟩], dtype := .fp32 }
    ∃ σ', (Ops.copyContract R (.cta cta) src dst).run σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.context = σ.context ∧
      (∀ j : Fin len,
        σ'.cell (smSharedAddr cta dstName j.val) =
          .of .fp32 (some (R.round .fp32 ((readFloat .bf16 (σ.cell { srcBase with offset := srcBase.offset + j.val })).unbotD 0)))) ∧
      (∀ p : Addr, p.space ≠ .shared cta → σ'.cell p = σ.cell p) ∧
      (∀ p : Addr, p.region ≠ ⟨dstName.toString⟩ → σ'.cell p = σ.cell p) := by
  intro src dst
  have hnd : ((Ops.copyIndices dst).map (fun j => dst.addrAt (expand dst.extents j))).Nodup := by
    by_cases hlen1 : len = 1
    · subst hlen1
      simp [Ops.copyIndices, dst, Region.extents, squeeze, indices]
    · have hci : Ops.copyIndices dst = (List.range len).map (fun a => [a]) := by
        have hgo : ∀ (xs : List Nat), xs.flatMap (fun i => [[i]]) = xs.map (fun a => [a]) := by
          intro xs; induction xs with
          | nil => rfl
          | cons hd tl ih => simp [List.flatMap_cons, ih]
        simpa [Ops.copyIndices, dst, Region.extents, squeeze, hlen1, indices] using hgo (List.range len)
      rw [hci, List.map_map, List.nodup_map_iff_inj_on List.nodup_range]
      intro a _ b _ h
      have hoff := congrArg Addr.offset h
      simp [dst, Region.extents, expand, hlen1, Region.addrAt, offsetOf, smSharedAddr] at hoff
      exact hoff
  have hdisj : ∀ p ∈ src.addrs, p ∉ dst.addrs := by
    intro p hp hq
    have hsp1 : p.space = .global cta.rank := by
      have hm : p ∈ src.cells := mem_cells.2 hp
      simpa [src, hsrcSp] using Region.space_of_mem_cells hm
    have hsp2 : p.space = .shared cta := by
      have hm : p ∈ dst.cells := mem_cells.2 hq
      simpa [dst, smSharedAddr] using Region.space_of_mem_cells hm
    rw [hsp1] at hsp2; cases hsp2
  have hadm : Ops.copyAdmits (.cta cta) src dst = Bool.true := by
    unfold Ops.copyAdmits
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq,
      Agent.cta?, src, dst, smSharedAddr, hsrcSp, copySpace, beq_self_eq_true,
      copyDTypes, castDType, isFragment, Region.extents, List.map_cons, List.map_nil,
      List.all_eq_true, true_and, true_or, Bool.and_false]
    refine ⟨⟨⟨⟨Or.inr trivial, trivial⟩, trivial⟩, ?_⟩, hnd⟩
    intro p hp
    by_cases hc : dst.addrs.contains p = Bool.true
    · exact absurd (List.contains_iff_mem.1 hc) (hdisj p hp)
    · exact Bool.eq_false_iff.mpr hc
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.1 ((Ops.copyContract_run_isSome R (.cta cta) src dst σ).trans hadm)
  obtain ⟨-, hσ'eq⟩ := (Contract.run_eq_some_iff _).1 hrun
  have hkl : σ'.numRanks = σ.numRanks ∧ σ'.context = σ.context := by
    rw [← hσ'eq]; exact ⟨rfl, rfl⟩
  refine ⟨σ', hrun, hkl.1, hkl.2, ?_, ?_, ?_⟩
  · intro j
    by_cases hlen1 : len = 1
    · subst hlen1
      have hj0 : j = ⟨0, by decide⟩ := Fin.ext (by omega)
      subst hj0
      have hr := Ops.copyContract_read_expand (.cta cta) hrun
        (j := []) (by simp [dst, Region.extents, squeeze, inBounds])
      simp only [src, dst, Region.extents, List.map, expand, ↓reduceIte, Region.addrAt, offsetOf,
        Nat.mul_one, Nat.add_zero, smSharedAddr] at hr
      change σ'.cell { space := .shared cta, region := ⟨dstName.toString⟩, offset := 0 } = _
      rw [hr]
      simp [copyCell, floatDType?, Expr.storeCell, RoundingModel.storeValue, FloatDType.storeValue,
        FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot]
    · have hjb : inBounds [j.val] (squeeze dst.extents) = Bool.true := by
        simp [dst, Region.extents, squeeze, hlen1, inBounds, j.isLt]
      have hr := Ops.copyContract_read_expand (.cta cta) hrun hjb
      have hexp : expand [len] [j.val] = [j.val] := by simp [expand, hlen1]
      simp only [src, dst, Region.extents, List.map, hexp, Region.addrAt, offsetOf,
        Nat.mul_one, Nat.add_zero, smSharedAddr, Nat.zero_add] at hr
      change σ'.cell { space := .shared cta, region := ⟨dstName.toString⟩, offset := j.val } = _
      rw [hr]
      simp [copyCell, floatDType?, Expr.storeCell, RoundingModel.storeValue, FloatDType.storeValue,
        FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot]
  · intro p hp
    exact (Ops.copyContract_sound R (.cta cta) src dst).frame hrun fun hw => by
      have hm := Ops.copyContract_writes_subset R (.cta cta) src dst σ hw
      exact hp (Region.space_of_mem_cells hm)
  · intro p hp
    exact (Ops.copyContract_sound R (.cta cta) src dst).frame hrun fun hw => by
      have hm := Ops.copyContract_writes_subset R (.cta cta) src dst σ hw
      obtain ⟨_, _, hsel, rfl⟩ := hm
      exact hp (Region.select_base hsel).2.1

open private regionOperand dimOperand boolOperand from VeriTile.TileLang.Ops.Reduce in
private theorem sm_reduce_step (kind : ReduceKind) (cta : Cta) (srcSpace : Space)
    (srcName dstName : Name) {B : Nat} (hB : 0 < B)
    (hsp : Ops.reduceSpaces srcSpace (.fragment cta) = Bool.true)
    (hvis : ViewName.Visible (.cta cta) ⟨srcSpace, ⟨srcName.toString⟩, 0⟩)
    (names : List (Name × Expr.Scalar)) (σ : DistState) (vals : Fin B → ℝ)
    (hsrcReg : names.lookup srcName =
      some (.region { base := ⟨srcSpace, ⟨srcName.toString⟩, 0⟩, axes := [⟨B, 1⟩], dtype := .fp32 }))
    (hdstReg : names.lookup dstName =
      some (.region { base := smFragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }))
    (hvals : ∀ j : Fin B, σ.cell ⟨srcSpace, ⟨srcName.toString⟩, j.val⟩ = .of .fp32 (some (vals j))) :
    let call : TileOpCall :=
      ⟨match kind with | .max => `T.reduce_max | _ => `T.reduce_sum,
       [(`buffer, some (.ident srcName)), (`out, some (.ident dstName)),
        (`dim, some (.integer 0)), (`clear, some (.boolean Bool.true))]⟩
    (kind = .max ∨ kind = .sum) →
    ∃ σ', TileOpCall.run Ops.reduceLibrary (.cta cta) names call σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.context = σ.context ∧
      σ'.cell (smFragAddr cta dstName 0) =
        .of .fp32 (some (match kind with
          | .max => tileMax hB vals
          | _ => ∑ j : Fin B, vals j)) ∧
      (∀ a : Addr, a ≠ smFragAddr cta dstName 0 → σ'.cell a = σ.cell a) := by
  intro call hkind
  let src : Expr.Region := { base := ⟨srcSpace, ⟨srcName.toString⟩, 0⟩, axes := [⟨B, 1⟩], dtype := .fp32 }
  let dst : Expr.Region := { base := smFragAddr cta dstName 0, axes := [⟨1, 1⟩], dtype := .fp32 }
  have hbuild : Ops.reduceBuilder kind (.cta cta) names call =
      .ok (Ops.reduceContract kind (.cta cta) src dst 0 Bool.true) := by
    unfold Ops.reduceBuilder
    have h1 : call.operand? `buffer = some (.ident srcName) := by rcases hkind with rfl | rfl <;> rfl
    have h2 : call.operand? `out = some (.ident dstName) := by rcases hkind with rfl | rfl <;> rfl
    have h3 : call.operand? `dim = some (.integer 0) := by rcases hkind with rfl | rfl <;> rfl
    have h4 : call.operand? `clear = some (.boolean Bool.true) := by rcases hkind with rfl | rfl <;> rfl
    rw [h1, h2, h3, h4]
    simp only [regionOperand, hsrcReg, hdstReg, dimOperand, boolOperand,
      src, dst, bind, pure, Except.bind, Except.pure]
    rfl
  have hlib : Ops.reduceLibrary call.contract = some (Ops.reduceBuilder kind) := by
    rcases hkind with rfl | rfl <;> rfl
  have hrunEq : TileOpCall.run Ops.reduceLibrary (.cta cta) names call σ =
      (Ops.reduceContract kind (.cta cta) src dst 0 Bool.true).run σ :=
    TileOpCall.run_of_build hlib hbuild σ
  have hok : Ops.ReduceOk (.cta cta) src dst 0 := by
    refine ⟨by simp [src], Or.inr (by simp [src, dst]), ?_, by simp [src, Ops.floatDType?],
      by simp [dst, Ops.floatDType?], by simpa [src, dst, smFragAddr] using hsp,
      by simp [Agent.cta?], hvis, ?_, ?_⟩
    · simpa [src, Expr.Region.extents] using hB
    · rw [ViewName.visible_iff_accessible]; rfl
    · simp [dst, Expr.Region.extents, Expr.indices]
  obtain ⟨σ', hrun⟩ := Option.isSome_iff_exists.1
    ((Ops.reduceContract_run_isSome kind (.cta cta) src dst 0 Bool.true σ).mpr hok)
  obtain ⟨-, hσ'eq⟩ := Ops.writeContract_run hrun
  refine ⟨σ', hrunEq.trans hrun, by rw [hσ'eq]; rfl, by rw [hσ'eq]; rfl, ?_, ?_⟩
  · have hmem0 : [0] ∈ Expr.indices dst.extents := by simp [dst, Expr.Region.extents, Expr.indices]
    have hread := Ops.reduceContract_read kind (.cta cta) hrun hmem0
    have hdst0 : dst.pointAddr [0] = smFragAddr cta dstName 0 := by simp [dst, sm_pointAddr_1d, smFragAddr]
    rw [hdst0] at hread
    rw [hread]
    unfold Ops.reduceValue Ops.reduceInputs
    simp only [src, dst, Ops.floatDType?, Option.getD_some, Expr.Region.extents,
      List.map_cons, List.map_nil, List.getD_cons_zero, ↓reduceIte, Ops.reduceSrcIdx,
      List.length_cons, List.length_nil, lt_self_iff_false, List.set_cons_zero]
    let g : Nat → ℝ := fun j => if h : j < B then vals ⟨j, h⟩ else 0
    have hmap : (List.range B).map (fun j =>
        Ops.readFloat .fp32 (σ.cell (Expr.Region.pointAddr
          { base := ⟨srcSpace, ⟨srcName.toString⟩, 0⟩, axes := [⟨B, 1⟩], dtype := .fp32 } [j]))) =
        (List.range B).map (fun j => (some (g j) : WithBot ℝ)) := by
      apply List.map_congr_left
      intro j hj
      have hlt : j < B := List.mem_range.mp hj
      have hpa : Expr.Region.pointAddr
          { base := ⟨srcSpace, ⟨srcName.toString⟩, 0⟩, axes := [⟨B, 1⟩], dtype := .fp32 } [j] =
          ⟨srcSpace, ⟨srcName.toString⟩, j⟩ := by simp [sm_pointAddr_1d]
      rw [hpa, hvals ⟨j, hlt⟩]
      simp only [g, hlt, ↓reduceDIte]
      rfl
    change Ops.floatCell .fp32 (kind.fold _) = _
    rw [hmap]
    rcases hkind with rfl | rfl
    · have hmax := reduceMax_fold_eq_tileMax hB g
      change Ops.floatCell .fp32 (Ops.ReduceKind.max.fold ((List.range B).map fun j => (some (g j) : WithBot ℝ))) = _
      rw [hmax]
      have hge : (fun i : Fin B => g i.val) = vals := by funext i; simp [g, i.isLt]
      rw [hge]; rfl
    · have hsum0 := reduceSum_fold_eq_fin_sum hB g
      change Ops.floatCell .fp32 (Ops.ReduceKind.sum.fold ((List.range B).map fun j => (some (g j) : WithBot ℝ))) = _
      rw [hsum0]
      have hsum : (∑ i : Fin B, g i.val) = ∑ i : Fin B, vals i :=
        Finset.sum_congr rfl fun i _ => by simp [g, i.isLt]
      rw [hsum]; rfl
  · intro a ha
    refine (Ops.reduceContract_sound kind (.cta cta) src dst 0 Bool.true).frame hrun ?_
    intro hmem
    obtain ⟨o, ho, rfl⟩ := hmem
    have ho' : o = [0] := by simpa [dst, Expr.Region.extents, Expr.indices] using ho
    subst ho'
    exact ha (by simp [dst, sm_pointAddr_1d, smFragAddr])

open private Expr.read Expr.lookupView Expr.floatOfTile Expr.floats from VeriTile.TileLang.DSL.Expr in
private theorem sm_eval_index1_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (buf : Name) (base : Addr) (n : Nat)
    (idxExpr : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := base, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hc : f.memory.cell { base with offset := base.offset + j.val } = .of .fp32 (some v)) :
    Expr.eval f (.index buf [.atIndex idxExpr]) = .ok (.float .fp32 (some v)) := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf hc
  subst hfl
  have hlk : Expr.lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := base, axes := [⟨n, 1⟩], dtype := .fp32 } := by simp [Expr.lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex idxExpr] =
      .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  rw [Expr.eval, hlk, hsub]
  simp only [bind, Except.bind, sm_select_1d base n j .fp32]
  change Expr.read ⟨mem, names, fixed, some (.real R)⟩
    { base := { base with offset := base.offset + j.val }, axes := [], dtype := .fp32 } = _
  unfold Expr.read
  dsimp only
  rw [hc]
  simp only [List.isEmpty_nil, ↓reduceIte, ↓reduceDIte, Expr.floatOfTile, Expr.floats,
    FloatDType.toTileDType, MemCell.readAs, MemCell.of, FloatDType.toWithBot,
    bind, Except.bind, pure, Except.pure, cast_eq]

open private assign lookupView from VeriTile.TileLang.DSL.Expr in
private theorem sm_step_store1_fp32 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (buf : Name) (base : Addr) (n : Nat)
    (hfrag : base.space = .fragment cta) (idxExpr rhs : Value) (j : Fin n) (v : ℝ)
    (hbuf : f.names.lookup buf = some (.region { base := base, axes := [⟨n, 1⟩], dtype := .fp32 }))
    (hidx : Expr.eval f idxExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex idxExpr]) rhs) =
      .ok { f with memory :=
        (f.memory.putCell { base with offset := base.offset + j.val } (.of .fp32 (some v))) } := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf
  subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := base, axes := [⟨n, 1⟩], dtype := .fp32 } := by simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex idxExpr] =
      .ok [.point (j.val : Int)] := by
    simp [Expr.subscripts, hidx, bind, pure, Except.bind, Except.pure]; rfl
  unfold Expr.step
  dsimp only
  rw [hrhs]
  simp only [bind, Except.bind]
  unfold assign
  dsimp only
  rw [hlk, hsub]
  simp only [bind, Except.bind, sm_select_1d base n j .fp32, List.isEmpty_nil, ↓reduceIte]
  simp [hfrag, Expr.storeCell]
  rfl

open private assign lookupView from VeriTile.TileLang.DSL.Expr in
private theorem sm_step_store2_bf16 (f : Expr.Frame) (R : RoundingModel)
    (hfl : f.floats = some (.real R)) (buf : Name) (base : Addr) (m B : Nat)
    (hglob : base.space = .global 0) (rExpr jExpr rhs : Value) (r : Fin m) (j : Fin B) (v : ℝ)
    (hbuf : f.names.lookup buf =
      some (.region { base := base, axes := [⟨m, B⟩, ⟨B, 1⟩], dtype := .bf16 }))
    (hr : Expr.eval f rExpr = .ok (.integer r.val))
    (hj : Expr.eval f jExpr = .ok (.integer j.val))
    (hrhs : Expr.eval f rhs = .ok (.float .fp32 (some v))) :
    Expr.step f (.assign (.index buf [.atIndex rExpr, .atIndex jExpr]) rhs) =
      .ok { f with memory :=
        (f.memory.putCell { base with offset := base.offset + r.val * B + j.val }
          (.of .bf16 (some (R.round .bf16 v)))) } := by
  rcases f with ⟨mem, names, fixed, fl⟩
  dsimp only at hfl hbuf
  subst hfl
  have hlk : lookupView ⟨mem, names, fixed, some (.real R)⟩ buf =
      .ok { base := base, axes := [⟨m, B⟩, ⟨B, 1⟩], dtype := .bf16 } := by simp [lookupView, hbuf]
  have hsub : Expr.subscripts ⟨mem, names, fixed, some (.real R)⟩ [.atIndex rExpr, .atIndex jExpr] =
      .ok [.point (r.val : Int), .point (j.val : Int)] := by
    simp [Expr.subscripts, hr, hj, bind, pure, Except.bind, Except.pure]; rfl
  unfold Expr.step
  dsimp only
  rw [hrhs]
  simp only [bind, Except.bind]
  unfold assign
  dsimp only
  rw [hlk, hsub]
  simp only [bind, Except.bind, sm_select_2d base m B r j .bf16, List.isEmpty_nil, ↓reduceIte]
  simp [hglob, Expr.storeCell, RoundingModel.storeValue, FloatDType.storeValue,
    FloatDType.ofReal, FloatDType.ofWithBot, FloatDType.toWithBot]
  rfl

/-- Exact write set of TileLang CTA `row`: global output row `Y[row, 0..B)` plus the five
allocated CTA-private scratch buffers (`x_shared[0..B)`, `s_shared[0]`, `e_frag[0..B)`,
`m_frag[0]`, `sum_frag[0]`). Every cell in this set is overwritten purely from `rowReads B row`. -/
def tilelangSoftmaxWrites (B row : Nat) : Set Addr :=
  let cta : Cta := ⟨0, [row]⟩
  rowYSet B row ∪
    ({p | ∃ j < B, p = smSharedAddr cta `x_shared j} ∪
     {smSharedAddr cta `s_shared 0} ∪
     {p | ∃ j < B, p = smFragAddr cta `e_frag j} ∪
     {smFragAddr cta `m_frag 0} ∪
     {smFragAddr cta `sum_frag 0})

/-- **Exact AST-driven TileLang A5 CTA execution theorem (`tilelangSoftmaxProgram M B`):**
For EVERY `RoundingModel R`, EVERY `M B` with `0 < B`, `M ≤ 2^31`, EVERY `row < M`, and
EVERY `σ : DistState` (with `0 < σ.numRanks`):
`execTileLangSoftmaxCta R (tilelangSoftmaxProgram M B) ⟨0, [row]⟩ σ = .ok σ'` where:
- `σ'` writes exact `roundedScaledSoftmaxCell R hB (readRowBf16 ...) (rdBf16 ...) j` to
  every `Y[row, j]` (`j < B`) AND exact values purely determined by `rowReads B row` to
  all five scratch buffers in `tilelangSoftmaxWrites B row`,
- preserves `numRanks` and `context`, and
- leaves every cell outside `tilelangSoftmaxWrites B row` untouched! -/
private theorem execTileLangSoftmaxCta_branch (R : RoundingModel) (M B row : Nat) (σ : DistState) :
    execTileLangSoftmaxCta R (tilelangSoftmaxProgram M B) ⟨0, [row]⟩ σ =
      if (row : Int) < (M : Int) ∧ (M : Int) ≤ 2 ^ 31 then
        ((tilelangSoftmaxBody B).foldlM
          (execTileLangSoftmaxStmt R [
            ⟨`x_shared, .shared (.list [.integer B]) (.ident `T.float32)⟩,
            ⟨`s_shared, .shared (.list [.integer 1]) (.ident `T.float32)⟩,
            ⟨`e_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
            ⟨`m_frag, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
            ⟨`sum_frag, .fragment (.list [.integer 1]) (.ident `T.float32)⟩] ⟨0, [row]⟩)
          ⟨σ,
            [(`row, .integer row),
             (`X, .region { base := smAddr "X" 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .bf16 }),
             (`Scale, .region { base := smAddr "Scale" 0, axes := [⟨1, 1⟩], dtype := .bf16 }),
             (`Y, .region { base := smAddr "Y" 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .bf16 })],
            [`X, `Scale, `Y, `row], some (.real R)⟩).bind (fun f => .ok f.memory)
      else .error "CTA outside int32 grid" := by
  unfold execTileLangSoftmaxCta
  rw [tilelangSoftmaxProgram_accepted M B]
  have hctx : (tilelangSoftmaxProgram M B).kernelContext =
      .ok { grid := [.integer M], binders := [`row],
            threads := [.integer 128, .integer 1, .integer 1] } := rfl
  have hallocs : (tilelangSoftmaxProgram M B).allocations =
      .ok [⟨`x_shared, .shared (.list [.integer B]) (.ident `T.float32)⟩,
           ⟨`s_shared, .shared (.list [.integer 1]) (.ident `T.float32)⟩,
           ⟨`e_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
           ⟨`m_frag, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
           ⟨`sum_frag, .fragment (.list [.integer 1]) (.ident `T.float32)⟩] := rfl
  rw [hctx, hallocs]
  have haxMB : Expr.denseAxes [M, B] = [⟨M, B⟩, ⟨B, 1⟩] := by
    simp [Expr.denseAxes]
  let names0_raw : List (Name × Expr.Scalar) :=
    [(`X, .region { base := smAddr "X" 0, axes := Expr.denseAxes [M, B], dtype := .bf16 }),
     (`Scale, .region { base := smAddr "Scale" 0, axes := [⟨1, 1⟩], dtype := .bf16 }),
     (`Y, .region { base := smAddr "Y" 0, axes := Expr.denseAxes [M, B], dtype := .bf16 })]
  change (Except.bind
      (Except.bind (smBindGridOne names0_raw `row (.integer M) row) fun a => Except.ok a)
      fun names =>
        ((tilelangSoftmaxBody B).foldlM
          (execTileLangSoftmaxStmt R [
            ⟨`x_shared, .shared (.list [.integer B]) (.ident `T.float32)⟩,
            ⟨`s_shared, .shared (.list [.integer 1]) (.ident `T.float32)⟩,
            ⟨`e_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
            ⟨`m_frag, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
            ⟨`sum_frag, .fragment (.list [.integer 1]) (.ident `T.float32)⟩] ⟨0, [row]⟩)
          ⟨σ, names, [`X, `Scale, `Y, `row], some (.real R)⟩).bind (fun f => .ok f.memory)) = _
  unfold smBindGridOne
  dsimp only [names0_raw]
  rw [haxMB]
  split_ifs <;> first | rfl | omega

theorem tilelangSoftmax_cta_exact (R : RoundingModel) {M B row : Nat}
    (hB : 0 < B) (hMbound : M ≤ 2 ^ 31) (hBbound : B < 2 ^ 31) (hrow : row < M) (σ : DistState) :
    let cta : Cta := ⟨0, [row]⟩
    let xRow : Fin B → ℝ := fun j => R.round .fp32 (readRowBf16 (rankZeroMemory σ.cell) ⟨"X"⟩ row B j)
    let sVal : ℝ := R.round .fp32 (rdBf16 (rankZeroMemory σ.cell) ⟨"Scale"⟩ 0)
    let mVal : ℝ := tileMax hB xRow
    let eRow : Fin B → ℝ := fun j => Real.exp ((xRow j - mVal) * sVal * Real.log 2)
    let denomVal : ℝ := ∑ k : Fin B, eRow k
    ∃ σ', execTileLangSoftmaxCta R (tilelangSoftmaxProgram M B) cta σ = .ok σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.context = σ.context ∧
      (∀ j : Fin B,
        σ'.cell (addrY B row j.val) =
          roundedScaledSoftmaxCell R hB
            (readRowBf16 (rankZeroMemory σ.cell) ⟨"X"⟩ row B)
            (rdBf16 (rankZeroMemory σ.cell) ⟨"Scale"⟩ 0) j) ∧
      (∀ j : Fin B, σ'.cell (smSharedAddr cta `x_shared j.val) = .of .fp32 (some (xRow j))) ∧
      σ'.cell (smSharedAddr cta `s_shared 0) = .of .fp32 (some sVal) ∧
      (∀ j : Fin B, σ'.cell (smFragAddr cta `e_frag j.val) = .of .fp32 (some (eRow j))) ∧
      σ'.cell (smFragAddr cta `m_frag 0) = .of .fp32 (some mVal) ∧
      σ'.cell (smFragAddr cta `sum_frag 0) = .of .fp32 (some denomVal) ∧
      (∀ p : Addr, p ∉ tilelangSoftmaxWrites B row → σ'.cell p = σ.cell p) := by
  intro cta xRow sVal mVal eRow denomVal
  have hdenom_pos : 0 < denomVal := softmax_denom_pos hB (fun k => (xRow k - mVal) * sVal * Real.log 2)
  have hdenom_ne : denomVal ≠ 0 := hdenom_pos.ne'
  -- Step 1: copy X[row, :] -> x_shared
  obtain ⟨σ₁, hcX, hnr1, hctx1, hx_cells, hfr1_sp, hfr1_rg⟩ :=
    sm_copy1d_bf16_to_shared_fp32 R cta (smAddr "X" (row * B)) `x_shared B σ rfl
  -- Step 2: copy Scale[0:1] -> s_shared
  obtain ⟨σ₂, hcS, hnr2, hctx2, hs_cells, hfr2_sp, hfr2_rg⟩ :=
    sm_copy1d_bf16_to_shared_fp32 R cta (smAddr "Scale" 0) `s_shared 1 σ₁ rfl
  have hx_in_σ₂ : ∀ j : Fin B, σ₂.cell (smSharedAddr cta `x_shared j.val) = .of .fp32 (some (xRow j)) := by
    intro j
    rw [hfr2_rg _ (by intro h; exact (by sm_name_ne : (`x_shared).toString ≠ (`s_shared).toString) (congrArg (fun r : RegionName => r.name) h))]
    exact hx_cells j
  have hs_in_σ₂ : σ₂.cell (smSharedAddr cta `s_shared 0) = .of .fp32 (some sVal) := by
    have h0 := hs_cells ⟨0, by decide⟩
    simp only [smAddr, Nat.add_zero] at h0
    have h1 : σ₁.cell (smAddr "Scale" 0) = σ.cell (smAddr "Scale" 0) :=
      hfr1_sp (smAddr "Scale" 0) (by simp [smAddr])
    change σ₂.cell (smSharedAddr cta `s_shared 0) =
      .of .fp32 (some (R.round .fp32 ((readFloat .bf16 (σ₁.cell (smAddr "Scale" 0))).unbotD 0))) at h0
    rw [h1] at h0
    exact h0
  -- Build the initial frame after prelude + 5 allocations
  let names₀ : List (Name × Expr.Scalar) :=
    [(`row, .integer row),
     (`X, .region { base := smAddr "X" 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .bf16 }),
     (`Scale, .region { base := smAddr "Scale" 0, axes := [⟨1, 1⟩], dtype := .bf16 }),
     (`Y, .region { base := smAddr "Y" 0, axes := [⟨M, B⟩, ⟨B, 1⟩], dtype := .bf16 })]
  let names₅ : List (Name × Expr.Scalar) :=
    [(`sum_frag, .region { base := smFragAddr cta `sum_frag 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`m_frag, .region { base := smFragAddr cta `m_frag 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`e_frag, .region { base := smFragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }),
     (`s_shared, .region { base := smSharedAddr cta `s_shared 0, axes := [⟨1, 1⟩], dtype := .fp32 }),
     (`x_shared, .region { base := smSharedAddr cta `x_shared 0, axes := [⟨B, 1⟩], dtype := .fp32 })] ++ names₀
  let fixed₅ : List Name := [`sum_frag, `m_frag, `e_frag, `s_shared, `x_shared, `X, `Scale, `Y, `row]
  -- Step 3: T.reduce_max(x_shared, m_frag, dim=0, clear=True)
  obtain ⟨σ₃, hredMax, hnr3, hctx3, hm_cell, hfr3⟩ :=
    sm_reduce_step .max cta (.shared cta) `x_shared `m_frag hB (by simp [Ops.reduceSpaces])
      (by rw [ViewName.visible_iff_accessible]; simp [Accessible, Agent.within, Agent.cta?])
      names₅ σ₂ xRow rfl rfl hx_in_σ₂ (Or.inl rfl)
  -- Step 4: Parallel loop 1: e_frag[j] = T.exp2((x_shared[j] - m) * s_log2e)
  let names₇ : List (Name × Expr.Scalar) :=
    (`s_log2e, .float .fp32 (some sVal)) :: (`m, .float .fp32 (some mVal)) :: names₅
  let expBody : List Statement :=
    [.assign (.index `e_frag [.atIndex (.ident `j)])
      (.call `T.exp2 [.pos (.binary .mul (.binary .sub (.index `x_shared [.atIndex (.ident `j)]) (.ident `m)) (.ident `s_log2e))])]
  have hloop1 : ∀ k ≤ B, ∃ σe,
      smExecParallelLoop `j expBody k ⟨σ₃, names₇, fixed₅, some (.real R)⟩ =
        .ok ⟨σe, names₇, fixed₅, some (.real R)⟩ ∧
      σe.numRanks = σ₃.numRanks ∧ σe.context = σ₃.context ∧
      (∀ j : Fin B, j.val < k → σe.cell (smFragAddr cta `e_frag j.val) = .of .fp32 (some (eRow j))) ∧
      (∀ p : Addr, (∀ j : Fin B, j.val < k → p ≠ smFragAddr cta `e_frag j.val) → σe.cell p = σ₃.cell p) := by
    intro k
    induction k with
    | zero =>
      intro _; exact ⟨σ₃, rfl, rfl, rfl, fun _ h => by omega, fun _ _ => rfl⟩
    | succ k ih =>
      intro hk
      obtain ⟨σp, hp, hnrp, hctxp, hep, hfrp⟩ := ih (Nat.le_of_succ_le hk)
      let jk : Fin B := ⟨k, hk⟩
      have hx_jk : σp.cell (smSharedAddr cta `x_shared k) = .of .fp32 (some (xRow jk)) := by
        rw [hfrp _ (fun _ _ h => by have := congrArg Addr.space h; cases this)]
        rw [hfr3 _ (fun h => by have := congrArg Addr.space h; cases this)]
        exact hx_in_σ₂ jk
      let fIter : Expr.Frame := ⟨σp, (`j, .integer k) :: names₇, fixed₅, some (.real R)⟩
      have heval_j : Expr.eval fIter (.ident `j) = .ok (.integer jk.val) := by
        rw [Expr.eval]; rfl
      have heval_x : Expr.eval fIter (.index `x_shared [.atIndex (.ident `j)]) =
          .ok (.float .fp32 (some (xRow jk))) :=
        sm_eval_index1_fp32 fIter R rfl `x_shared (smSharedAddr cta `x_shared 0) B (.ident `j) jk (xRow jk)
          rfl heval_j (by simpa [smSharedAddr] using hx_jk)
      have heval_m : Expr.eval fIter (.ident `m) = .ok (.float .fp32 (some mVal)) := by
        rw [Expr.eval]; rfl
      have heval_s : Expr.eval fIter (.ident `s_log2e) = .ok (.float .fp32 (some sVal)) := by
        rw [Expr.eval]; rfl
      have heval_rhs : Expr.eval fIter
          (.call `T.exp2 [.pos (.binary .mul (.binary .sub (.index `x_shared [.atIndex (.ident `j)]) (.ident `m)) (.ident `s_log2e))]) =
          .ok (.float .fp32 (some (eRow jk))) := by
        simp only [Expr.eval, heval_x, heval_m, heval_s, bind, Except.bind]
        with_unfolding_all rfl
      have hstep : Expr.step fIter (.assign (.index `e_frag [.atIndex (.ident `j)])
          (.call `T.exp2 [.pos (.binary .mul (.binary .sub (.index `x_shared [.atIndex (.ident `j)]) (.ident `m)) (.ident `s_log2e))])) =
          .ok { fIter with memory := σp.putCell (smFragAddr cta `e_frag k) (.of .fp32 (some (eRow jk))) } := by
        simpa [smFragAddr] using
          sm_step_store1_fp32 fIter R rfl `e_frag (smFragAddr cta `e_frag 0) B (cta := cta) rfl
            (.ident `j) _ jk (eRow jk) rfl heval_j heval_rhs
      refine ⟨σp.putCell (smFragAddr cta `e_frag k) (.of .fp32 (some (eRow jk))), ?_,
        hnrp, hctxp, ?_, ?_⟩
      · simp only [smExecParallelLoop, hp, List.foldlM, bind, Except.bind, pure, Except.pure, expBody]
        rw [hstep]
      · intro j hj
        by_cases hjk : j.val = k
        · have hjEq : j = jk := Fin.ext hjk
          subst hjEq; simp [DistState.putCell, jk]
        · have hlt : j.val < k := by omega
          have hne : smFragAddr cta `e_frag j.val ≠ smFragAddr cta `e_frag k := fun h =>
            hjk (congrArg Addr.offset h)
          rw [DistState.cell_putCell_ne _ hne, hep j hlt]
      · intro p hne
        have hne_k : p ≠ smFragAddr cta `e_frag k := hne jk (Nat.lt_succ_self k)
        rw [DistState.cell_putCell_ne _ hne_k]
        exact hfrp p (fun j hj => hne j (Nat.lt_succ_of_lt hj))
  obtain ⟨σ₄, hloop1_eq, hnr4, hctx4, he_cells, hfr4⟩ := hloop1 B (Nat.le_refl B)
  -- Step 5: T.reduce_sum(e_frag, sum_frag, dim=0, clear=True)
  obtain ⟨σ₅, hredSum, hnr5, hctx5, hsum_cell, hfr5⟩ :=
    sm_reduce_step .sum cta (.fragment cta) `e_frag `sum_frag hB (by simp [Ops.reduceSpaces])
      (by rw [ViewName.visible_iff_accessible]; simp [Accessible, Agent.within, Agent.cta?])
      names₇ σ₄ eRow rfl rfl (fun j => he_cells j j.isLt) (Or.inr rfl)
  -- Step 6: Parallel loop 2: Y[row, j] = e_frag[j] / denom
  let names₈ : List (Name × Expr.Scalar) := (`denom, .float .fp32 (some denomVal)) :: names₇
  let divBody : List Statement :=
    [.assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
      (.binary .div (.index `e_frag [.atIndex (.ident `j)]) (.ident `denom))]
  have hloop2 : ∀ k ≤ B, ∃ σy,
      smExecParallelLoop `j divBody k ⟨σ₅, names₈, fixed₅, some (.real R)⟩ =
        .ok ⟨σy, names₈, fixed₅, some (.real R)⟩ ∧
      σy.numRanks = σ₅.numRanks ∧ σy.context = σ₅.context ∧
      (∀ j : Fin B, j.val < k →
        σy.cell (addrY B row j.val) = .of .bf16 (some (R.round .bf16 (eRow j / denomVal)))) ∧
      (∀ p : Addr, (∀ j : Fin B, j.val < k → p ≠ addrY B row j.val) → σy.cell p = σ₅.cell p) := by
    intro k
    induction k with
    | zero =>
      intro _; exact ⟨σ₅, rfl, rfl, rfl, fun _ h => by omega, fun _ _ => rfl⟩
    | succ k ih =>
      intro hk
      obtain ⟨σp, hp, hnrp, hctxp, hyp, hfrp⟩ := ih (Nat.le_of_succ_le hk)
      let jk : Fin B := ⟨k, hk⟩
      have he_jk : σp.cell (smFragAddr cta `e_frag k) = .of .fp32 (some (eRow jk)) := by
        rw [hfrp _ (fun _ _ h => by have := congrArg Addr.space h; cases this)]
        rw [hfr5 _ (smFrag_ne_region (by sm_name_ne))]
        exact he_cells jk jk.isLt
      let fIter : Expr.Frame := ⟨σp, (`j, .integer k) :: names₈, fixed₅, some (.real R)⟩
      have heval_j : Expr.eval fIter (.ident `j) = .ok (.integer jk.val) := by
        rw [Expr.eval]; rfl
      have heval_row : Expr.eval fIter (.ident `row) = .ok (.integer (⟨row, hrow⟩ : Fin M).val) := by
        rw [Expr.eval]; rfl
      have heval_e : Expr.eval fIter (.index `e_frag [.atIndex (.ident `j)]) =
          .ok (.float .fp32 (some (eRow jk))) :=
        sm_eval_index1_fp32 fIter R rfl `e_frag (smFragAddr cta `e_frag 0) B (.ident `j) jk (eRow jk)
          rfl heval_j (by simpa [smFragAddr] using he_jk)
      have heval_d : Expr.eval fIter (.ident `denom) = .ok (.float .fp32 (some denomVal)) := by
        rw [Expr.eval]; rfl
      have heval_rhs : Expr.eval fIter (.binary .div (.index `e_frag [.atIndex (.ident `j)]) (.ident `denom)) =
          .ok (.float .fp32 (some (eRow jk / denomVal))) := by
        simp only [Expr.eval, heval_e, heval_d, bind, Except.bind]
        with_unfolding_all rfl
      have hstep : Expr.step fIter (.assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)])
          (.binary .div (.index `e_frag [.atIndex (.ident `j)]) (.ident `denom))) =
          .ok { fIter with memory :=
            (σp.putCell (addrY B row k) (.of .bf16 (some (R.round .bf16 (eRow jk / denomVal))))) } := by
        simpa [addrY, smAddr] using
          sm_step_store2_bf16 fIter R rfl `Y (smAddr "Y" 0) M B rfl (.ident `row) (.ident `j) _
            ⟨row, hrow⟩ jk (eRow jk / denomVal) rfl heval_row heval_j heval_rhs
      refine ⟨σp.putCell (addrY B row k) (.of .bf16 (some (R.round .bf16 (eRow jk / denomVal)))),
        ?_, hnrp, hctxp, ?_, ?_⟩
      · simp only [smExecParallelLoop, hp, List.foldlM, bind, Except.bind, pure, Except.pure, divBody]
        rw [hstep]
      · intro j hj
        by_cases hjk : j.val = k
        · have hjEq : j = jk := Fin.ext hjk
          subst hjEq; simp [DistState.putCell, jk]
        · have hlt : j.val < k := by omega
          have hne : addrY B row j.val ≠ addrY B row k := fun h => by
            have := congrArg Addr.offset h; simp [addrY, smAddr] at this; omega
          rw [DistState.cell_putCell_ne _ hne, hyp j hlt]
      · intro p hne
        have hne_k : p ≠ addrY B row k := hne jk (Nat.lt_succ_self k)
        rw [DistState.cell_putCell_ne _ hne_k]
        exact hfrp p (fun j hj => hne j (Nat.lt_succ_of_lt hj))
  obtain ⟨σ₆, hloop2_eq, hnr6, hctx6, hy_cells, hfr6⟩ := hloop2 B (Nat.le_refl B)
  -- Assemble the full `execTileLangSoftmaxCta` execution
  refine ⟨σ₆, ?_, by omega, by rw [hctx6, hctx5, hctx4, hctx3, hctx2, hctx1], ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [execTileLangSoftmaxCta_branch R M B row σ]
    have hrowI : (row : Int) < (M : Int) := Int.ofNat_lt.2 hrow
    have hMI : (M : Int) ≤ 2 ^ 31 := Int.ofNat_le.2 hMbound
    simp only [hrowI, hMI, and_self, ↓reduceIte]
    let allocs : List Allocation :=
      [⟨`x_shared, .shared (.list [.integer B]) (.ident `T.float32)⟩,
       ⟨`s_shared, .shared (.list [.integer 1]) (.ident `T.float32)⟩,
       ⟨`e_frag, .fragment (.list [.integer B]) (.ident `T.float32)⟩,
       ⟨`m_frag, .fragment (.list [.integer 1]) (.ident `T.float32)⟩,
       ⟨`sum_frag, .fragment (.list [.integer 1]) (.ident `T.float32)⟩]
    have hzero_eval : ∀ f : Expr.Frame, Expr.eval f (.integer 0) = .ok (.integer (⟨0, by decide⟩ : Fin 1).val) :=
      fun _ => by rw [Expr.eval]; simp [bind, Except.bind, pure, Except.pure]
    have hone_eval : ∀ f : Expr.Frame, Expr.eval f (.integer 1) = .ok (.integer 1) :=
      fun _ => by rw [Expr.eval]; simp [bind, Except.bind, pure, Except.pure]
    have hB_eval : ∀ f : Expr.Frame, Expr.eval f (.integer B) = .ok (.integer B) :=
      fun _ => by
        rw [Expr.eval]
        simp only [hBbound, ↓reduceIte, bind, Except.bind, pure, Except.pure]
    have hrow_eval0 : Expr.eval ⟨σ, names₅, fixed₅, some (.real R)⟩ (.ident `row) = .ok (.integer row) := by
      rw [Expr.eval]; rfl
    have hsubX : Expr.subscripts ⟨σ, names₅, fixed₅, some (.real R)⟩ [.atIndex (.ident `row), .slice none none] =
        .ok [.point (row : Int), .range none none] := by
      simp only [Expr.subscripts, hrow_eval0, bind, Except.bind, pure, Except.pure]; rfl
    have hresX : smResolveBuffer ⟨σ, names₅, fixed₅, some (.real R)⟩
        (.index `X [.atIndex (.ident `row), .slice none none]) =
        .ok { base := smAddr "X" (row * B), axes := [⟨B, 1⟩], dtype := .bf16 } := by
      unfold smResolveBuffer
      dsimp only
      rw [hsubX]
      exact sm_select_row_slice M B row hrow
    have hresXs : smResolveBuffer ⟨σ, names₅, fixed₅, some (.real R)⟩ (.ident `x_shared) =
        .ok { base := smSharedAddr cta `x_shared 0, axes := [⟨B, 1⟩], dtype := .fp32 } := rfl
    have hsubS : Expr.subscripts ⟨σ₁, names₅, fixed₅, some (.real R)⟩
        [.slice (some (.integer 0)) (some (.integer 1))] = .ok [.range (some 0) (some 1)] := by
      have h0 : Expr.eval ⟨σ₁, names₅, fixed₅, some (.real R)⟩ (.integer 0) = .ok (.integer 0) :=
        hzero_eval _
      have h1 : Expr.eval ⟨σ₁, names₅, fixed₅, some (.real R)⟩ (.integer 1) = .ok (.integer 1) :=
        hone_eval _
      simp only [Expr.subscripts, h0, h1, bind, Except.bind, pure, Except.pure]; rfl
    have hresS : smResolveBuffer ⟨σ₁, names₅, fixed₅, some (.real R)⟩
        (.index `Scale [.slice (some (.integer 0)) (some (.integer 1))]) =
        .ok { base := smAddr "Scale" 0, axes := [⟨1, 1⟩], dtype := .bf16 } := by
      unfold smResolveBuffer
      dsimp only
      rw [hsubS]
      exact sm_select_scale_slice
    have hresSs : smResolveBuffer ⟨σ₁, names₅, fixed₅, some (.real R)⟩ (.ident `s_shared) =
        .ok { base := smSharedAddr cta `s_shared 0, axes := [⟨1, 1⟩], dtype := .fp32 } := rfl
    have hm_eval : Expr.eval ⟨σ₃, names₅, fixed₅, some (.real R)⟩ (.index `m_frag [.atIndex (.integer 0)]) =
        .ok (.float .fp32 (some mVal)) :=
      sm_eval_index1_fp32 _ R rfl `m_frag (smFragAddr cta `m_frag 0) 1 (.integer 0) ⟨0, by decide⟩ mVal
        rfl (hzero_eval _) (by simpa [smFragAddr] using hm_cell)
    have hs_eval : Expr.eval ⟨σ₃, (`m, .float .fp32 (some mVal)) :: names₅, fixed₅, some (.real R)⟩
        (.index `s_shared [.atIndex (.integer 0)]) = .ok (.float .fp32 (some sVal)) :=
      sm_eval_index1_fp32 _ R rfl `s_shared (smSharedAddr cta `s_shared 0) 1 (.integer 0) ⟨0, by decide⟩ sVal
        rfl (hzero_eval _) (by
          rw [hfr3 _ (fun h => by have := congrArg Addr.space h; cases this)]
          simpa [smSharedAddr] using hs_in_σ₂)
    have hd_eval : Expr.eval ⟨σ₅, names₇, fixed₅, some (.real R)⟩ (.index `sum_frag [.atIndex (.integer 0)]) =
        .ok (.float .fp32 (some denomVal)) :=
      sm_eval_index1_fp32 _ R rfl `sum_frag (smFragAddr cta `sum_frag 0) 1 (.integer 0) ⟨0, by decide⟩ denomVal
        rfl (hzero_eval _) (by simpa [smFragAddr] using hsum_cell)
    have hs1 : execTileLangSoftmaxStmt R allocs cta ⟨σ, names₅, fixed₅, some (.real R)⟩
        (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]), .pos (.ident `x_shared)]) =
        .ok ⟨σ₁, names₅, fixed₅, some (.real R)⟩ := by
      have hto : Statement.tileOp (.invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]),
          .pos (.ident `x_shared)]) =
        .ok ⟨`T.copy, [(`src, some (.index `X [.atIndex (.ident `row), .slice none none])),
          (`dst, some (.ident `x_shared))]⟩ := rfl
      unfold execTileLangSoftmaxStmt
      rw [hto]
      simp only [bind, Except.bind, pure, Except.pure, beq_self_eq_true, ↓reduceIte,
        TileOpCall.operand?, List.lookup, Option.join, Option.bind, id,
        show (`dst == `src) = Bool.false by decide, hresX, hresXs, hcX]
    have hs2 : execTileLangSoftmaxStmt R allocs cta ⟨σ₁, names₅, fixed₅, some (.real R)⟩
        (.invoke `T.copy [.pos (.index `Scale [.slice (some (.integer 0)) (some (.integer 1))]), .pos (.ident `s_shared)]) =
        .ok ⟨σ₂, names₅, fixed₅, some (.real R)⟩ := by
      have hto : Statement.tileOp (.invoke `T.copy [.pos (.index `Scale [.slice (some (.integer 0)) (some (.integer 1))]),
          .pos (.ident `s_shared)]) =
        .ok ⟨`T.copy, [(`src, some (.index `Scale [.slice (some (.integer 0)) (some (.integer 1))])),
          (`dst, some (.ident `s_shared))]⟩ := rfl
      unfold execTileLangSoftmaxStmt
      rw [hto]
      simp only [bind, Except.bind, pure, Except.pure, beq_self_eq_true, ↓reduceIte,
        TileOpCall.operand?, List.lookup, Option.join, Option.bind, id,
        show (`dst == `src) = Bool.false by decide, hresS, hresSs, hcS]
    have hs3 : execTileLangSoftmaxStmt R allocs cta ⟨σ₂, names₅, fixed₅, some (.real R)⟩
        (.invoke `T.reduce_max [.pos (.ident `x_shared), .pos (.ident `m_frag),
          .keyword `dim (.integer 0), .keyword `clear (.boolean Bool.true)]) =
        .ok ⟨σ₃, names₅, fixed₅, some (.real R)⟩ := by
      have hto : Statement.tileOp (.invoke `T.reduce_max [.pos (.ident `x_shared), .pos (.ident `m_frag),
          .keyword `dim (.integer 0), .keyword `clear (.boolean Bool.true)]) =
        .ok ⟨`T.reduce_max, [(`buffer, some (.ident `x_shared)), (`out, some (.ident `m_frag)),
          (`dim, some (.integer 0)), (`clear, some (.boolean Bool.true))]⟩ := rfl
      unfold execTileLangSoftmaxStmt
      rw [hto]
      simp only [bind, Except.bind, pure, Except.pure,
        show (`T.reduce_max == `T.copy) = Bool.false by decide, Bool.false_eq_true, ↓reduceIte, hredMax]
    have hs4 : execTileLangSoftmaxStmt R allocs cta ⟨σ₃, names₅, fixed₅, some (.real R)⟩
        (.assign (Place.variable `m) (.index `m_frag [.atIndex (.integer 0)])) =
        .ok ⟨σ₃, (`m, .float .fp32 (some mVal)) :: names₅, fixed₅, some (.real R)⟩ := by
      simp only [execTileLangSoftmaxStmt, Expr.step, hm_eval, bind, Except.bind, pure, Except.pure]
      with_unfolding_all rfl
    have hs5 : execTileLangSoftmaxStmt R allocs cta ⟨σ₃, (`m, .float .fp32 (some mVal)) :: names₅, fixed₅, some (.real R)⟩
        (.assign (Place.variable `s_log2e) (.index `s_shared [.atIndex (.integer 0)])) =
        .ok ⟨σ₃, names₇, fixed₅, some (.real R)⟩ := by
      simp only [execTileLangSoftmaxStmt, Expr.step, hs_eval, bind, Except.bind, pure, Except.pure]
      with_unfolding_all rfl
    have hpar_eq : (LoopSchedule.parallel == LoopSchedule.parallel) = Bool.true := rfl
    have hs6 : execTileLangSoftmaxStmt R allocs cta ⟨σ₃, names₇, fixed₅, some (.real R)⟩
        (.loop [`j] `T.Parallel [.pos (.integer B)] expBody) =
        .ok ⟨σ₄, names₇, fixed₅, some (.real R)⟩ := by
      have hlf : Statement.loopForm (.loop [`j] `T.Parallel [.pos (.integer B)] expBody) =
        .ok ⟨.parallel, [⟨`j, .integer 0, .integer B, .integer 1⟩], expBody⟩ := rfl
      unfold execTileLangSoftmaxStmt
      rw [hlf]
      simp only [bind, Except.bind, pure, Except.pure, hpar_eq, ↓reduceIte,
        hB_eval, Int.natCast_nonneg, Int.toNat_natCast]
      rw [hloop1_eq]
    have hs7 : execTileLangSoftmaxStmt R allocs cta ⟨σ₄, names₇, fixed₅, some (.real R)⟩
        (.invoke `T.reduce_sum [.pos (.ident `e_frag), .pos (.ident `sum_frag),
          .keyword `dim (.integer 0), .keyword `clear (.boolean Bool.true)]) =
        .ok ⟨σ₅, names₇, fixed₅, some (.real R)⟩ := by
      have hto : Statement.tileOp (.invoke `T.reduce_sum [.pos (.ident `e_frag), .pos (.ident `sum_frag),
          .keyword `dim (.integer 0), .keyword `clear (.boolean Bool.true)]) =
        .ok ⟨`T.reduce_sum, [(`buffer, some (.ident `e_frag)), (`out, some (.ident `sum_frag)),
          (`dim, some (.integer 0)), (`clear, some (.boolean Bool.true))]⟩ := rfl
      unfold execTileLangSoftmaxStmt
      rw [hto]
      simp only [bind, Except.bind, pure, Except.pure,
        show (`T.reduce_sum == `T.copy) = Bool.false by decide, Bool.false_eq_true, ↓reduceIte, hredSum]
    have hs8 : execTileLangSoftmaxStmt R allocs cta ⟨σ₅, names₇, fixed₅, some (.real R)⟩
        (.assign (Place.variable `denom) (.index `sum_frag [.atIndex (.integer 0)])) =
        .ok ⟨σ₅, names₈, fixed₅, some (.real R)⟩ := by
      simp only [execTileLangSoftmaxStmt, Expr.step, hd_eval, bind, Except.bind, pure, Except.pure]
      with_unfolding_all rfl
    have hs9 : execTileLangSoftmaxStmt R allocs cta ⟨σ₅, names₈, fixed₅, some (.real R)⟩
        (.loop [`j] `T.Parallel [.pos (.integer B)] divBody) =
        .ok ⟨σ₆, names₈, fixed₅, some (.real R)⟩ := by
      have hlf : Statement.loopForm (.loop [`j] `T.Parallel [.pos (.integer B)] divBody) =
        .ok ⟨.parallel, [⟨`j, .integer 0, .integer B, .integer 1⟩], divBody⟩ := rfl
      unfold execTileLangSoftmaxStmt
      rw [hlf]
      simp only [bind, Except.bind, pure, Except.pure, hpar_eq, ↓reduceIte,
        hB_eval, Int.natCast_nonneg, Int.toNat_natCast]
      rw [hloop2_eq]
    have hbody : (tilelangSoftmaxBody B).foldlM (execTileLangSoftmaxStmt R allocs cta)
        ⟨σ, names₀, [`X, `Scale, `Y, `row], some (.real R)⟩ =
        .ok ⟨σ₆, names₈, fixed₅, some (.real R)⟩ := by
      have ha1 : execTileLangSoftmaxStmt R allocs cta ⟨σ, names₀, [`X, `Scale, `Y, `row], some (.real R)⟩
          (.assign (Place.variable `x_shared) (.call `T.alloc_shared [.pos (.list [.integer B]), .pos (.ident `T.float32)])) =
          .ok ⟨σ, (`x_shared, .region { base := smSharedAddr cta `x_shared 0, axes := [⟨B, 1⟩], dtype := .fp32 }) :: names₀,
               `x_shared :: [`X, `Scale, `Y, `row], some (.real R)⟩ := by
        simp [execTileLangSoftmaxStmt, allocs, smMkRegion, Expr.denseAxes, Allocation.addr, smSharedAddr]; rfl
      have ha2 : execTileLangSoftmaxStmt R allocs cta
          ⟨σ, (`x_shared, .region { base := smSharedAddr cta `x_shared 0, axes := [⟨B, 1⟩], dtype := .fp32 }) :: names₀,
               `x_shared :: [`X, `Scale, `Y, `row], some (.real R)⟩
          (.assign (Place.variable `s_shared) (.call `T.alloc_shared [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
          .ok ⟨σ, (`s_shared, .region { base := smSharedAddr cta `s_shared 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
               (`x_shared, .region { base := smSharedAddr cta `x_shared 0, axes := [⟨B, 1⟩], dtype := .fp32 }) :: names₀,
               `s_shared :: `x_shared :: [`X, `Scale, `Y, `row], some (.real R)⟩ := by
        simp [execTileLangSoftmaxStmt, allocs, smMkRegion, Expr.denseAxes, Allocation.addr, smSharedAddr]; rfl
      have ha3 : execTileLangSoftmaxStmt R allocs cta
          ⟨σ, (`s_shared, .region { base := smSharedAddr cta `s_shared 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
               (`x_shared, .region { base := smSharedAddr cta `x_shared 0, axes := [⟨B, 1⟩], dtype := .fp32 }) :: names₀,
               `s_shared :: `x_shared :: [`X, `Scale, `Y, `row], some (.real R)⟩
          (.assign (Place.variable `e_frag) (.call `T.alloc_fragment [.pos (.list [.integer B]), .pos (.ident `T.float32)])) =
          .ok ⟨σ, (`e_frag, .region { base := smFragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }) ::
               (`s_shared, .region { base := smSharedAddr cta `s_shared 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
               (`x_shared, .region { base := smSharedAddr cta `x_shared 0, axes := [⟨B, 1⟩], dtype := .fp32 }) :: names₀,
               `e_frag :: `s_shared :: `x_shared :: [`X, `Scale, `Y, `row], some (.real R)⟩ := by
        simp [execTileLangSoftmaxStmt, allocs, smMkRegion, Expr.denseAxes, Allocation.addr, smFragAddr]; rfl
      have ha4 : execTileLangSoftmaxStmt R allocs cta
          ⟨σ, (`e_frag, .region { base := smFragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }) ::
               (`s_shared, .region { base := smSharedAddr cta `s_shared 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
               (`x_shared, .region { base := smSharedAddr cta `x_shared 0, axes := [⟨B, 1⟩], dtype := .fp32 }) :: names₀,
               `e_frag :: `s_shared :: `x_shared :: [`X, `Scale, `Y, `row], some (.real R)⟩
          (.assign (Place.variable `m_frag) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
          .ok ⟨σ, (`m_frag, .region { base := smFragAddr cta `m_frag 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
               (`e_frag, .region { base := smFragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }) ::
               (`s_shared, .region { base := smSharedAddr cta `s_shared 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
               (`x_shared, .region { base := smSharedAddr cta `x_shared 0, axes := [⟨B, 1⟩], dtype := .fp32 }) :: names₀,
               `m_frag :: `e_frag :: `s_shared :: `x_shared :: [`X, `Scale, `Y, `row], some (.real R)⟩ := by
        simp [execTileLangSoftmaxStmt, allocs, smMkRegion, Expr.denseAxes, Allocation.addr, smFragAddr]; rfl
      have ha5 : execTileLangSoftmaxStmt R allocs cta
          ⟨σ, (`m_frag, .region { base := smFragAddr cta `m_frag 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
               (`e_frag, .region { base := smFragAddr cta `e_frag 0, axes := [⟨B, 1⟩], dtype := .fp32 }) ::
               (`s_shared, .region { base := smSharedAddr cta `s_shared 0, axes := [⟨1, 1⟩], dtype := .fp32 }) ::
               (`x_shared, .region { base := smSharedAddr cta `x_shared 0, axes := [⟨B, 1⟩], dtype := .fp32 }) :: names₀,
               `m_frag :: `e_frag :: `s_shared :: `x_shared :: [`X, `Scale, `Y, `row], some (.real R)⟩
          (.assign (Place.variable `sum_frag) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)])) =
          .ok ⟨σ, names₅, fixed₅, some (.real R)⟩ := by
        simp [execTileLangSoftmaxStmt, allocs, smMkRegion, Expr.denseAxes, Allocation.addr, smFragAddr, names₅, fixed₅]; rfl
      dsimp only [expBody] at hs6
      dsimp only [divBody] at hs9
      simp only [tilelangSoftmaxBody, List.foldlM, bind, Except.bind, pure, Except.pure,
        ha1, ha2, ha3, ha4, ha5, hs1, hs2, hs3, hs4, hs5, hs6, hs7, hs8, hs9]
    change ((tilelangSoftmaxBody B).foldlM (execTileLangSoftmaxStmt R allocs cta)
        ⟨σ, names₀, [`X, `Scale, `Y, `row], some (.real R)⟩).bind (fun f => .ok f.memory) = .ok σ₆
    rw [hbody]; rfl
  · intro j
    exact hy_cells j j.isLt
  · intro j
    rw [hfr6 _ (fun _ _ h => by have := congrArg Addr.space h; cases this)]
    rw [hfr5 _ (fun h => by have := congrArg Addr.space h; cases this)]
    rw [hfr4 _ (fun _ _ h => by have := congrArg Addr.space h; cases this)]
    rw [hfr3 _ (fun h => by have := congrArg Addr.space h; cases this)]
    exact hx_in_σ₂ j
  · rw [hfr6 _ (fun _ _ h => by have := congrArg Addr.space h; cases this)]
    rw [hfr5 _ (fun h => by have := congrArg Addr.space h; cases this)]
    rw [hfr4 _ (fun _ _ h => by have := congrArg Addr.space h; cases this)]
    rw [hfr3 _ (fun h => by have := congrArg Addr.space h; cases this)]
    exact hs_in_σ₂
  · intro j
    rw [hfr6 _ (fun _ _ h => by have := congrArg Addr.space h; cases this)]
    rw [hfr5 _ (smFrag_ne_region (by sm_name_ne))]
    exact he_cells j j.isLt
  · rw [hfr6 _ (fun _ _ h => by have := congrArg Addr.space h; cases this)]
    rw [hfr5 _ (smFrag_ne_region (by sm_name_ne))]
    rw [hfr4 _ (fun _ _ h => smFrag_ne_region (by sm_name_ne) h)]
    exact hm_cell
  · rw [hfr6 _ (fun _ _ h => by have := congrArg Addr.space h; cases this)]
    exact hsum_cell
  · intro p hp
    have hny : p ∉ rowYSet B row := fun h => hp (Or.inl h)
    have hnx : ∀ j < B, p ≠ smSharedAddr cta `x_shared j := fun j hj h =>
      hp (Or.inr (Or.inl (Or.inl (Or.inl (Or.inl ⟨j, hj, h⟩)))))
    have hns : p ≠ smSharedAddr cta `s_shared 0 := fun h =>
      hp (Or.inr (Or.inl (Or.inl (Or.inl (Or.inr h)))))
    have hne : ∀ j < B, p ≠ smFragAddr cta `e_frag j := fun j hj h =>
      hp (Or.inr (Or.inl (Or.inl (Or.inr ⟨j, hj, h⟩))))
    have hnm : p ≠ smFragAddr cta `m_frag 0 := fun h =>
      hp (Or.inr (Or.inl (Or.inr h)))
    have hnsum : p ≠ smFragAddr cta `sum_frag 0 := fun h =>
      hp (Or.inr (Or.inr h))
    rw [hfr6 p (fun j _ h => hny ⟨j.val, j.isLt, h⟩)]
    rw [hfr5 p hnsum]
    rw [hfr4 p (fun j _ h => hne j.val j.isLt h)]
    rw [hfr3 p hnm]
    have hnotS : p ∉ ({ base := smSharedAddr cta `s_shared 0, axes := [⟨1, 1⟩], dtype := .fp32 } : Expr.Region).cells := by
      intro hm
      rw [mem_cells, Region.addrs, List.mem_map] at hm
      obtain ⟨idx, hidx, rfl⟩ := hm
      have hb := mem_indices.1 hidx
      rcases idx with _ | ⟨a, _ | _⟩ <;> simp [Region.extents, inBounds] at hb
      have ha : a = 0 := by omega
      subst ha
      exact hns (by simp [Region.addrAt, offsetOf, smSharedAddr])
    have hnotX : p ∉ ({ base := smSharedAddr cta `x_shared 0, axes := [⟨B, 1⟩], dtype := .fp32 } : Expr.Region).cells := by
      intro hm
      rw [mem_cells, Region.addrs, List.mem_map] at hm
      obtain ⟨idx, hidx, rfl⟩ := hm
      have hb := mem_indices.1 hidx
      rcases idx with _ | ⟨a, _ | _⟩ <;> simp [Region.extents, inBounds] at hb
      exact hnx a hb (by simp [Region.addrAt, offsetOf, smSharedAddr])
    rw [(Ops.copyContract_sound R (.cta cta) _ _).frame hcS fun hw =>
          hnotS (Ops.copyContract_writes_subset R (.cta cta) _ _ σ₁ hw)]
    rw [(Ops.copyContract_sound R (.cta cta) _ _).frame hcX fun hw =>
          hnotX (Ops.copyContract_writes_subset R (.cta cta) _ _ σ hw)]

/-- **Signed A5.7 `T.Parallel(B)` permutation invariance for BOTH parallel loops of
`tilelangSoftmaxProgram M B`:**
Loop 1 (shifted `T.exp2` writes to `e_frag[j]`) and Loop 2 (normalization writes to `Y[row, j]`)
each satisfy `Parallel.Obligation` on `List.finRange B` and yield the identical `DistState`
under EVERY permutation of `List.finRange B`. -/
theorem tilelangSoftmax_parallel_perm (R : RoundingModel) (cta : Cta) (B row : Nat)
    (mVal sVal denomVal : ℝ) (σ : DistState) :
    let expIter : Fin B → Segment := fun j =>
      (Ops.writeContract (.cta cta) True
        {smSharedAddr cta `x_shared j.val} {smFragAddr cta `e_frag j.val}
        (fun f p => if p = smFragAddr cta `e_frag j.val then
          .of .fp32 (some (Real.exp (((readFloat .fp32 (f (smSharedAddr cta `x_shared j.val))).unbotD 0 - mVal) * sVal * Real.log 2)))
        else f p)).segment
    let divIter : Fin B → Segment := fun j =>
      (Ops.writeContract (.cta cta) True
        {smFragAddr cta `e_frag j.val} {addrY B row j.val}
        (fun f p => if p = addrY B row j.val then
          .of .bf16 (some (R.round .bf16 ((readFloat .fp32 (f (smFragAddr cta `e_frag j.val))).unbotD 0 / denomVal)))
        else f p)).segment
    (Parallel.Obligation expIter (List.finRange B) σ ∧
      ∀ order : List (Fin B), order.Perm (List.finRange B) →
        Parallel.runAll (order.map expIter) σ = Parallel.runAll ((List.finRange B).map expIter) σ) ∧
    (Parallel.Obligation divIter (List.finRange B) σ ∧
      ∀ order : List (Fin B), order.Perm (List.finRange B) →
        Parallel.runAll (order.map divIter) σ = Parallel.runAll ((List.finRange B).map divIter) σ) := by
  intro expIter divIter
  let expFn : Fin B → (Addr → MemCell) → Addr → MemCell := fun j f p =>
    if p = smFragAddr cta `e_frag j.val then
      .of .fp32 (some (Real.exp (((readFloat .fp32 (f (smSharedAddr cta `x_shared j.val))).unbotD 0 - mVal) * sVal * Real.log 2)))
    else f p
  let divFn : Fin B → (Addr → MemCell) → Addr → MemCell := fun j f p =>
    if p = addrY B row j.val then
      .of .bf16 (some (R.round .bf16 ((readFloat .fp32 (f (smFragAddr cta `e_frag j.val))).unbotD 0 / denomVal)))
    else f p
  have hsound1 : ∀ j : Fin B, (Ops.writeContract (.cta cta) True
      {smSharedAddr cta `x_shared j.val} {smFragAddr cta `e_frag j.val} (expFn j)).Sound := by
    intro j
    apply Ops.writeContract_sound
    · intro _
      refine ⟨⟨cta, rfl⟩, fun p hp => ?_⟩
      simp only [Set.mem_singleton_iff] at hp; subst hp
      rw [ViewName.visible_iff_accessible]; simp [smFragAddr, Accessible, Agent.within, Agent.cta?]
    · intro f₁ f₂ hag p hp
      simp only [Set.mem_singleton_iff] at hp; subst hp
      simp only [expFn, ↓reduceIte, hag _ (Set.mem_singleton _)]
  have hsound2 : ∀ j : Fin B, (Ops.writeContract (.cta cta) True
      {smFragAddr cta `e_frag j.val} {addrY B row j.val} (divFn j)).Sound := by
    intro j
    apply Ops.writeContract_sound
    · intro _
      refine ⟨⟨cta, rfl⟩, fun p hp => ?_⟩
      simp only [Set.mem_singleton_iff] at hp; subst hp
      rw [ViewName.visible_iff_accessible]; simp [addrY, smAddr, Accessible]
    · intro f₁ f₂ hag p hp
      simp only [Set.mem_singleton_iff] at hp; subst hp
      simp only [divFn, ↓reduceIte, hag _ (Set.mem_singleton _)]
  have hob1 : Parallel.Obligation expIter (List.finRange B) σ :=
    { nodup := List.nodup_finRange B
      sound := fun j _ => hsound1 j
      apart := fun i _ j _ hne => by
        rw [Set.disjoint_left]
        intro p hp1 hp2
        simp only [expIter, Ops.writeContract, Set.mem_union] at hp1 hp2
        change p = smFragAddr cta `e_frag i.val at hp1
        subst hp1
        rcases hp2 with hsh | hfr
        · change smFragAddr cta `e_frag i.val = smSharedAddr cta `x_shared j.val at hsh
          have := congrArg Addr.space hsh; cases this
        · change smFragAddr cta `e_frag i.val = smFragAddr cta `e_frag j.val at hfr
          exact hne (Fin.ext (congrArg Addr.offset hfr))
      agents := fun i _ j _ _ => Or.inr ⟨
        fun _ _ h => by
          change (Ops.writeContract (.cta cta) True {smSharedAddr cta `x_shared i.val}
            {smFragAddr cta `e_frag i.val} (expFn i)).run _ = some _ at h
          obtain ⟨-, hEq⟩ := Ops.writeContract_run h; rw [hEq]; rfl,
        fun _ _ h => by
          change (Ops.writeContract (.cta cta) True {smSharedAddr cta `x_shared j.val}
            {smFragAddr cta `e_frag j.val} (expFn j)).run _ = some _ at h
          obtain ⟨-, hEq⟩ := Ops.writeContract_run h; rw [hEq]; rfl⟩ }
  have hob2 : Parallel.Obligation divIter (List.finRange B) σ :=
    { nodup := List.nodup_finRange B
      sound := fun j _ => hsound2 j
      apart := fun i _ j _ hne => by
        rw [Set.disjoint_left]
        intro p hp1 hp2
        simp only [divIter, Ops.writeContract, Set.mem_union] at hp1 hp2
        change p = addrY B row i.val at hp1
        subst hp1
        rcases hp2 with hfr | hy
        · change addrY B row i.val = smFragAddr cta `e_frag j.val at hfr
          have := congrArg Addr.space hfr; cases this
        · change addrY B row i.val = addrY B row j.val at hy
          have := congrArg Addr.offset hy
          simp only [addrY, smAddr] at this
          exact hne (Fin.ext (Nat.add_left_cancel this))
      agents := fun i _ j _ _ => Or.inr ⟨
        fun _ _ h => by
          change (Ops.writeContract (.cta cta) True {smFragAddr cta `e_frag i.val}
            {addrY B row i.val} (divFn i)).run _ = some _ at h
          obtain ⟨-, hEq⟩ := Ops.writeContract_run h; rw [hEq]; rfl,
        fun _ _ h => by
          change (Ops.writeContract (.cta cta) True {smFragAddr cta `e_frag j.val}
            {addrY B row j.val} (divFn j)).run _ = some _ at h
          obtain ⟨-, hEq⟩ := Ops.writeContract_run h; rw [hEq]; rfl⟩ }
  exact ⟨⟨hob1, fun o hp => Parallel.runAll_perm hob1 hp⟩,
         ⟨hob2, fun o hp => Parallel.runAll_perm hob2 hp⟩⟩

/-! ## Section 4: V2.1 Frozen `CrossFrontendEquiv` (Shared `AlgKernel` Base)

Projects BOTH:
- Triton `tritonSoftmaxKernel B` via public `VeriTile.Equiv.CrossFrontend.tritonProjection`, AND
- TileLang `tilelangSoftmaxProgram M B` via `tilelangSoftmaxSingleProjection`, whose source
  semantics executes the REAL AST-driven A5 `execTileLangSoftmaxCta` and whose `Projection.adequate`
  is proved non-vacuously for EVERY `RoundingModel R` and EVERY `BlockState s`! -/

/-- Guarded lowered `AlgKernel` for TileLang softmax (`row < M` executes `tilelangSoftmaxInnerBody B`
with FP32 staging rounding matching `T.copy` into FP32 shared memory; out-of-bounds `row ≥ M`
fails unconditionally via `Op.floatToInt`, matching `execTileLangSoftmaxCta` on every `BlockState s`). -/
def tilelangGuardedSoftmaxAlg (M B : Nat) : AlgKernel :=
  ⟨[⟨"X"⟩, ⟨"Scale"⟩], [⟨"Y"⟩],
    [.ifThenElse (.lt .nat .nil (.programId 0) (.constNat M))
      (tilelangSoftmaxInnerBody B)
      [.assign .int [] "__oob" (.floatToInt none .real 32 (.const 0))]]⟩

/-- Single-CTA TileLang Softmax frontend semantics: runs the REAL AST-driven A5
`execTileLangSoftmaxCta` (`T.copy`, `T.reduce_max`, `T.Parallel` + `T.exp2`, `T.reduce_sum`,
`T.Parallel` division) on `singleInitial s` and projects rank-0 memory back to `BlockState`. -/
def tilelangSoftmaxSingleFrontend (M B : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"X"⟩, ⟨"Scale"⟩]
  outputs _ := [⟨"Y"⟩]
  run p R s :=
    open Classical in
    if p = tilelangSoftmaxProgram M B then
      match execTileLangSoftmaxCta R p ⟨0, [s.pids 0]⟩ (singleInitial s) with
      | .ok σ' => some { s with mem := rankZeroMemory σ'.cell }
      | .error _ => none
    else none

private theorem execTileLangSoftmaxCta_oob (R : RoundingModel) {M B row : Nat}
    (hge : M ≤ row) (σ : DistState) :
    (execTileLangSoftmaxCta R (tilelangSoftmaxProgram M B) ⟨0, [row]⟩ σ).toOption = none := by
  rw [execTileLangSoftmaxCta_branch R M B row σ]
  have hnotlt : ¬ ((row : Int) < (M : Int)) := by omega
  simp [hnotlt, Except.toOption]

private theorem sm_evalOpR_floatToInt_none (R : RoundingModel) (s : BlockState) :
    @evalOpR .int [] R (.floatToInt none .real 32 (.const 0)) s = none := by
  conv_lhs => unfold evalOpR

/-- Genuine non-vacuous `Projection` from the AST-driven A5 TileLang Softmax semantics to
`AlgKernel` (`tilelangGuardedSoftmaxAlg M B`). Adequacy is PROVED against
`tilelangSoftmax_cta_exact` for EVERY `RoundingModel R` and EVERY `BlockState s`! -/
def tilelangSoftmaxSingleProjection (M B : Nat) (hB : 0 < B) (hMbound : M ≤ 2 ^ 31) (hBbound : B < 2 ^ 31) :
    Projection (tilelangSoftmaxSingleFrontend M B) where
  lower p := open Classical in if p = tilelangSoftmaxProgram M B then some (tilelangGuardedSoftmaxAlg M B) else none
  ports p k h := by
    by_cases hp : p = tilelangSoftmaxProgram M B
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = tilelangSoftmaxProgram M B
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h
      subst h; subst hp
      simp only [tilelangSoftmaxSingleFrontend, ↓reduceIte]
      by_cases hrow : s.pids 0 < M
      · obtain ⟨f, hf, hfmem, _⟩ := tilelangSoftmaxInner_execR R hB s
        obtain ⟨σ', hcta, _, _, hy, _, _, _, _, _, hfr⟩ :=
          tilelangSoftmax_cta_exact R hB hMbound hBbound hrow (singleInitial s)
        have hexec : execR R (tilelangGuardedSoftmaxAlg M B) s = some f := by
          simp only [execR, tilelangGuardedSoftmaxAlg, stepStmtsR, stepStmtR, evalOpR,
            Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hrow, ↓reduceIte]
          rw [hf]
        rw [hexec, hcta]
        simp only [Option.map_some, Option.some.injEq]
        rw [hfmem]
        funext reg off
        by_cases hc : reg = ⟨"Y"⟩ ∧ ∃ j : Fin B, off = s.pids 0 * B + j.val
        · obtain ⟨rfl, j, rfl⟩ := hc
          rw [wrRowBf16_at]
          have hyj := hy j
          change MemCell.of .bf16 (FloatDType.bf16.ofReal _) = σ'.cell (addrY B (s.pids 0) j.val)
          rw [hyj]
          rfl
        · rw [wrRowBf16_other s.mem ⟨"Y"⟩ (s.pids 0) B _ reg off hc]
          have hnotW : (⟨.global 0, reg, off⟩ : Addr) ∉ tilelangSoftmaxWrites B (s.pids 0) := by
            rintro (⟨j, hj, heq⟩ | ((((⟨_, _, heq⟩ | heq) | ⟨_, _, heq⟩) | heq) | heq))
            · exact hc ⟨congrArg Addr.region heq, ⟨j, hj⟩, congrArg Addr.offset heq⟩
            · cases congrArg Addr.space heq
            · cases congrArg Addr.space heq
            · cases congrArg Addr.space heq
            · cases congrArg Addr.space heq
            · cases congrArg Addr.space heq
          exact (hfr ⟨.global 0, reg, off⟩ hnotW).symm
      · have hge : M ≤ s.pids 0 := Nat.le_of_not_lt hrow
        have hoob := execTileLangSoftmaxCta_oob R (M := M) (B := B) hge (singleInitial s)
        have hexec : execR R (tilelangGuardedSoftmaxAlg M B) s = none := by
          simp only [execR, tilelangGuardedSoftmaxAlg, stepStmtsR, stepStmtR,
            sm_evalOpR_floatToInt_none, evalOpR,
            Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
            Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hrow, ↓reduceIte]
        rw [hexec]
        cases hres : execTileLangSoftmaxCta R (tilelangSoftmaxProgram M B) ⟨0, [s.pids 0]⟩ (singleInitial s) with
        | error _ => rfl
        | ok _ => simp [hres, Except.toOption] at hoob
    · simp [hp] at h

/-- **V2.1 Headline Theorem (Softmax, Shared `AlgKernel` Base):**
For every `RoundingModel R` with exact FP32 staging (`hfp32 : ∀ x : ℝ, R.round .fp32 x = x`,
including `.triv`, `fp16ClampModel`, and every BF16/FP16-only rounding model), every `M B` with
`0 < B` and `M ≤ 2^31`, and every `BlockState s` with `s.pids 0 < M`, the quoted Triton stable
softmax (`tritonSoftmaxKernel B`, projected via public `tritonProjection`) and the quoted
TileLang stable softmax (`tilelangSoftmaxProgram M B`, projected via
`tilelangSoftmaxSingleProjection` with real AST-driven A5 adequacy) satisfy frozen V2.1
`CrossFrontendEquiv` on the shared `AlgKernel` base! -/
theorem softmax_crossFrontend_equiv (R : RoundingModel)
    (hfp32 : ∀ x : ℝ, R.round .fp32 x = x) {M B : Nat}
    (hB : 0 < B) (hMbound : M ≤ 2 ^ 31) (hBbound : B < 2 ^ 31) (s : BlockState) (hrow : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangSoftmaxSingleProjection M B hB hMbound hBbound)
      (tritonSoftmaxKernel B) (tilelangSoftmaxProgram M B) R s := by
  let kT := tritonSoftmaxAlg B
  let kL := tilelangGuardedSoftmaxAlg M B
  have hT_low : tritonProjection.lower (tritonSoftmaxKernel B) = some kT := by
    change (tritonSoftmaxKernel B).toAlgorithm?.toOption = some kT
    rw [tritonSoftmaxKernel_projects]; rfl
  have hL_low : (tilelangSoftmaxSingleProjection M B hB hMbound hBbound).lower
      (tilelangSoftmaxProgram M B) = some kL := by
    simp [tilelangSoftmaxSingleProjection, kL]
  obtain ⟨fT, hfT, hfT_mem, _⟩ := tritonSoftmaxAlg_execR R hB s
  obtain ⟨fL, hfL_in, hfL_mem, _⟩ := tilelangSoftmaxInner_execR R hB s
  have hfL : execR R kL s = some fL := by
    simp only [execR, kL, tilelangGuardedSoftmaxAlg, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hrow, ↓reduceIte]
    rw [hfL_in]
  have hmemEq : fT.mem = fL.mem := by
    rw [hfT_mem, hfL_mem]
    congr 1; funext j
    rw [roundedScaledSoftmaxReal_eq_exact R hfp32]
  refine ⟨kT, kL, hT_low, hL_low, ?_, ?_, ?_, ?_, ?_⟩
  · exact (tritonProjection.ports _ _ hT_low).1.symm.trans
      ((tilelangSoftmaxSingleProjection M B hB hMbound hBbound).ports _ _ hL_low).1
  · exact (tritonProjection.ports _ _ hT_low).2.symm.trans
      ((tilelangSoftmaxSingleProjection M B hB hMbound hBbound).ports _ _ hL_low).2
  · exact ⟨fT, by
      change (tritonSoftmaxKernel B).toAlgorithm?.toOption.bind (fun k => execR R k s) = some fT
      rw [tritonSoftmaxKernel_projects]; exact hfT⟩
  · have had := (tilelangSoftmaxSingleProjection M B hB hMbound hBbound).adequate _ _ hL_low R s
    rw [hfL] at had
    cases hsrc : (tilelangSoftmaxSingleFrontend M B).run _ R s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    have hfT' : execR R kT s = some fT := hfT
    rw [ambientOutput, ambientOutput, hfT', hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i n; rw [hmemEq])

/-! ## Section 5: Multi-CTA Softmax Launches & V2.2 `DistCrossFrontendEquiv` -/

/-- Decode a 1D row CTA agent `⟨0, [row]⟩` with `row < M`. -/
def smCtaRow? (M : Nat) : Agent → Option Nat
  | .cta ⟨0, [row]⟩ => if row < M then some row else none
  | _ => none

theorem smCtaRow?_eq_some_iff {M : Nat} {a : Agent} {row : Nat} :
    smCtaRow? M a = some row ↔ a = .cta ⟨0, [row]⟩ ∧ row < M := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pid⟩
    cases r with
    | zero =>
      rcases pid with _ | ⟨x, _ | _⟩
      · simp [smCtaRow?]
      · simp only [smCtaRow?]
        by_cases hx : x < M
        · simp only [hx, ↓reduceIte, Option.some.injEq, Agent.cta.injEq, Cta.mk.injEq,
            List.cons.injEq, true_and, and_true]
          exact ⟨fun h => ⟨h, h ▸ hx⟩, fun ⟨h, _⟩ => h⟩
        · simp only [hx, ↓reduceIte, reduceCtorEq, Agent.cta.injEq, Cta.mk.injEq,
            List.cons.injEq, true_and, and_true, false_iff, not_and]
          intro h; subst h; exact hx
      · simp [smCtaRow?]
    | succ _ => simp [smCtaRow?]
  | rank _ => simp [smCtaRow?]
  | group _ _ => simp [smCtaRow?]
  | thread _ _ _ => simp [smCtaRow?]

private def smNoopSegment (a : Agent) : Segment where
  agent := a; run σ := some σ; reads _ := ∅; writes _ := ∅

private theorem smNoopSegment_footprintSound (a : Agent) : (smNoopSegment a).FootprintSound where
  frame _ _ h _ _ := by cases h; rfl
  confined σ _ h := by
    cases h
    refine ⟨?_, fun _ _ _ => rfl⟩
    cases a with
    | rank r => exact ⟨default, rfl⟩
    | cta c => exact ⟨σ.view (.cta c), (DistState.setView_view σ (.cta c)).symm⟩
    | group c g => exact ⟨σ.view (.group c g), (DistState.setView_view σ (.group c g)).symm⟩
    | thread c g t => exact ⟨σ.view (.thread c g t), (DistState.setView_view σ (.thread c g t)).symm⟩
  reads_determine _ σ₂ _ hloc := ⟨rfl, rfl, fun _ h => by cases h; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩

/-- `BlockState` for row CTA `row` reading rank-0 global memory of `σ`. -/
def tritonSoftmaxBlockState (row : Nat) (σ : DistState) : BlockState :=
  { (default : BlockState) with
    mem := rankZeroMemory σ.cell
    pids := fun ax => if ax = 0 then row else 0 }

/-- Triton softmax CTA segment for row `row`. -/
def tritonSoftmaxCtaSegment (R : RoundingModel) (B row : Nat) : Segment where
  agent := .cta ⟨0, [row]⟩
  run σ :=
    (execR R (tritonSoftmaxAlg B) (tritonSoftmaxBlockState row σ)).map fun f =>
      { σ with cell := fun p => if p.space = .global 0 then f.mem p.region p.offset else σ.cell p }
  reads _ := rowReads B row
  writes _ := rowYSet B row

/-- TileLang softmax CTA segment for row `row`, executing the REAL AST-driven A5
`execTileLangSoftmaxCta` (`T.copy`, `T.reduce_max`, `T.Parallel` + `T.exp2`, `T.reduce_sum`,
`T.Parallel` div). -/
def tilelangSoftmaxCtaSegment (R : RoundingModel) (M B row : Nat) : Segment where
  agent := .cta ⟨0, [row]⟩
  run σ := (execTileLangSoftmaxCta R (tilelangSoftmaxProgram M B) ⟨0, [row]⟩ σ).toOption
  reads _ := rowReads B row
  writes _ := tilelangSoftmaxWrites B row

/-- Expected final rank-0 global memory after executing either Triton or TileLang softmax
on `M × B` starting from `init` under `R`. -/
def expectedSoftmaxGlobalCell (R : RoundingModel) {M B : Nat} (hB : 0 < B) (init : DistState)
    (p : Addr) : MemCell :=
  open Classical in
  if p.space = .global 0 ∧ p.region = ⟨"Y"⟩ ∧ p.offset < M * B then
    roundedScaledSoftmaxCell R hB
      (readRowBf16 (rankZeroMemory init.cell) ⟨"X"⟩ (p.offset / B) B)
      (rdBf16 (rankZeroMemory init.cell) ⟨"Scale"⟩ 0)
      ⟨p.offset % B, Nat.mod_lt p.offset hB⟩
  else init.cell p

theorem expectedSoftmaxGlobalCell_at_Y (R : RoundingModel) {M B : Nat} (hB : 0 < B)
    (init : DistState) {row j : Nat} (hrow : row < M) (hj : j < B) :
    expectedSoftmaxGlobalCell R (M := M) hB init (addrY B row j) =
      roundedScaledSoftmaxCell R hB
        (readRowBf16 (rankZeroMemory init.cell) ⟨"X"⟩ row B)
        (rdBf16 (rankZeroMemory init.cell) ⟨"Scale"⟩ 0) ⟨j, hj⟩ := by
  have hoff : row * B + j < M * B := by
    have h1 : (row + 1) * B ≤ M * B := Nat.mul_le_mul_right B hrow
    rw [Nat.add_mul, Nat.one_mul] at h1; omega
  have hdiv : (row * B + j) / B = row := by
    rw [Nat.mul_comm, Nat.mul_add_div hB, Nat.div_eq_of_lt hj, Nat.add_zero]
  have hmod : (row * B + j) % B = j := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
  simp only [expectedSoftmaxGlobalCell, addrY, smAddr, hoff, and_self, ↓reduceIte, hdiv]
  congr 1
  exact Fin.ext hmod

theorem expectedSoftmaxGlobalCell_outside_Y (R : RoundingModel) {M B : Nat} (hB : 0 < B)
    (init : DistState) {p : Addr} (hsp : p.space = .global 0) (hout : p ∉ matYSet M B) :
    expectedSoftmaxGlobalCell R (M := M) hB init p = init.cell p := by
  unfold expectedSoftmaxGlobalCell
  split_ifs with h
  · exfalso
    obtain ⟨_, hreg, hlt⟩ := h
    have hr : p.offset / B < M := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have hj : p.offset % B < B := Nat.mod_lt p.offset hB
    apply hout
    refine ⟨p.offset / B, hr, p.offset % B, hj, ?_⟩
    cases p with | mk sp rg off =>
    simp only at hsp hreg
    subst hsp; subst hreg
    simp only [addrY, smAddr, Addr.mk.injEq, true_and]
    have := Nat.div_add_mod off B; rw [Nat.mul_comm] at this; exact this.symm
  · rfl

private theorem rowYSet_disjoint {B r1 r2 : Nat} (hne : r1 ≠ r2) :
    Disjoint (rowYSet B r1) (rowYSet B r2) := by
  rw [Set.disjoint_left]
  intro p ⟨j1, hj1, h1⟩ ⟨j2, hj2, h2⟩
  have hB : 0 < B := Nat.zero_lt_of_lt hj1
  have hoff : r1 * B + j1 = r2 * B + j2 := congrArg Addr.offset (h1.symm.trans h2)
  have hd1 : (r1 * B + j1) / B = r1 := by
    rw [Nat.mul_comm, Nat.mul_add_div hB, Nat.div_eq_of_lt hj1, Nat.add_zero]
  have hd2 : (r2 * B + j2) / B = r2 := by
    rw [Nat.mul_comm, Nat.mul_add_div hB, Nat.div_eq_of_lt hj2, Nat.add_zero]
  exact hne (by rw [← hd1, hoff, hd2])

/-- Generic row-CTA segment equivalence + launch-safety package shared by BOTH
`tritonSoftmaxLaunch` and `tilelangSoftmaxLaunch`! -/
private structure SoftmaxRowSegSpec (R : RoundingModel) (M B : Nat) (hB : 0 < B)
    (seg : Nat → Segment) : Prop where
  agent_eq : ∀ row, (seg row).agent = .cta ⟨0, [row]⟩
  reads_eq : ∀ row σ, (seg row).reads σ = rowReads B row
  writes_sub : ∀ row σ,
    (seg row).writes σ ⊆
      rowYSet B row ∪ {p | p.space = .shared ⟨0, [row]⟩ ∨ p.space = .fragment ⟨0, [row]⟩}
  run_exact : ∀ row < M, ∀ σ : DistState,
    ∃ σ', (seg row).run σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.context = σ.context ∧
      (∀ j : Fin B,
        σ'.cell (addrY B row j.val) =
          roundedScaledSoftmaxCell R hB
            (readRowBf16 (rankZeroMemory σ.cell) ⟨"X"⟩ row B)
            (rdBf16 (rankZeroMemory σ.cell) ⟨"Scale"⟩ 0) j) ∧
      (∀ p : Addr, p ∉ (seg row).writes σ → σ'.cell p = σ.cell p) ∧
      (∀ p : Addr, p.space = .global 0 → p ∉ rowYSet B row → σ'.cell p = σ.cell p)
  foot_sound : ∀ row < M, (seg row).FootprintSound

private def mkSoftmaxLaunch (w : CellWrites) (M : Nat) (seg : Nat → Segment) : Launch Unit where
  program a :=
    ⟨fun _ => match smCtaRow? M a with | some r => seg r | none => smNoopSegment a,
     fun _ _ => .finish⟩
  start a := (smCtaRow? M a).map fun _ => ()
  symm _ := Bool.false
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

private theorem seg_disjoint_of_spec {R M B hB seg} (hs : SoftmaxRowSegSpec R M B hB seg)
    {r1 r2 : Nat} (hne : r1 ≠ r2) (σ₁ σ₂ : DistState) :
    Disjoint ((seg r1).writes σ₁) ((seg r2).reads σ₂ ∪ (seg r2).writes σ₂) := by
  rw [Set.disjoint_left]
  intro p hp1 hp2
  have hw1 := hs.writes_sub r1 σ₁ hp1
  rw [hs.reads_eq] at hp2
  rcases hp2 with hr2 | hw2
  · rcases hw1 with hy1 | hsf1
    · obtain ⟨j1, _, rfl⟩ := hy1
      rcases hr2 with ⟨j2, _, hEq⟩ | hEq
      · exact smAddr_ne_region hEq
      · exact smAddr_ne_region hEq
    · rcases hr2 with ⟨j2, _, rfl⟩ | rfl
      · rcases hsf1 with h | h <;> cases h
      · rcases hsf1 with h | h <;> cases h
  · have hw2' := hs.writes_sub r2 σ₂ hw2
    rcases hw1 with hy1 | hsf1
    · rcases hw2' with hy2 | hsf2
      · exact Set.disjoint_left.1 (rowYSet_disjoint hne) hy1 hy2
      · obtain ⟨j1, _, rfl⟩ := hy1
        rcases hsf2 with h | h <;> cases h
    · rcases hw2' with hy2 | hsf2
      · obtain ⟨j2, _, rfl⟩ := hy2
        rcases hsf1 with h | h <;> cases h
      · rcases hsf1 with h1 | h1 <;> rcases hsf2 with h2 | h2
        · rw [h1] at h2; cases h2; exact hne rfl
        · rw [h1] at h2; cases h2
        · rw [h1] at h2; cases h2
        · rw [h1] at h2; cases h2; exact hne rfl

private structure SmLaunchInv (R : RoundingModel) (M : Nat) {B : Nat} (hB : 0 < B)
    (seg : Nat → Segment) (init : DistState) (c : Config Unit) : Prop where
  numRanksEq : c.mem.numRanks = init.numRanks
  pendingEmpty : c.pending = []
  pcReady : ∀ a cur, c.pc a = some cur → cur = .ready () ∧ (smCtaRow? M a).isSome = Bool.true
  histOk : ∀ (k : Nat) (occ : Occurrence), c.history[k]? = some occ →
    ∃ row < M, ∃ W,
      W ⊆ rowYSet B row ∪ {p | p.space = .shared ⟨0, [row]⟩ ∨ p.space = .fragment ⟨0, [row]⟩} ∧
      occ = Occurrence.segment (.cta ⟨0, [row]⟩) (rowReads B row) W ∧
      c.pc (.cta ⟨0, [row]⟩) = none
  histUnique : ∀ (i j : Nat) (row : Nat) (W₁ W₂ : Set Addr),
    c.history[i]? = some (Occurrence.segment (.cta ⟨0, [row]⟩) (rowReads B row) W₁) →
    c.history[j]? = some (Occurrence.segment (.cta ⟨0, [row]⟩) (rowReads B row) W₂) →
    i = j
  globalFrame : ∀ p : Addr, p.space = .global 0 → p ∉ matYSet M B → c.mem.cell p = init.cell p
  rowDone : ∀ row < M, c.pc (.cta ⟨0, [row]⟩) = none →
    ∀ j : Fin B,
      c.mem.cell (addrY B row j.val) =
        roundedScaledSoftmaxCell R hB
          (readRowBf16 (rankZeroMemory init.cell) ⟨"X"⟩ row B)
          (rdBf16 (rankZeroMemory init.cell) ⟨"Scale"⟩ 0) j

private theorem smLaunchInv_step {w R M B hB seg} (hs : SoftmaxRowSegSpec R M B hB seg)
    (init : DistState) {c c' : Config Unit} {ch : Choice}
    (inv : SmLaunchInv R M hB seg init c) (st : step (mkSoftmaxLaunch w M seg) c ch c') :
    SmLaunchInv R M hB seg init c' := by
  cases st with
  | @segment a pc s mem atPC code owner _ success =>
    obtain ⟨hpc, hsome⟩ := inv.pcReady a (.ready pc) atPC
    cases pc
    obtain ⟨row, hcoords⟩ := Option.isSome_iff_exists.1 hsome
    obtain ⟨rfl, hrow⟩ := smCtaRow?_eq_some_iff.1 hcoords
    have hseg : s = seg row := by simpa [mkSoftmaxLaunch, smCtaRow?, if_pos hrow] using code
    subst hseg
    obtain ⟨σ', hrun, hnr', _, hy', _, hfrG⟩ := hs.run_exact row hrow c.mem
    rw [hrun] at success; cases success
    have hagReads : ∀ j : Fin B, c.mem.cell (addrX B row j.val) = init.cell (addrX B row j.val) :=
      fun j => inv.globalFrame _ rfl (fun ⟨_, _, _, _, hEq⟩ => smAddr_ne_region hEq)
    have hagScale : c.mem.cell addrScale = init.cell addrScale :=
      inv.globalFrame _ rfl (fun ⟨_, _, _, _, hEq⟩ => smAddr_ne_region hEq)
    have hrowXEq : readRowBf16 (rankZeroMemory c.mem.cell) ⟨"X"⟩ row B =
        readRowBf16 (rankZeroMemory init.cell) ⟨"X"⟩ row B := by
      funext j; simp only [readRowBf16, rdBf16, rankZeroMemory]
      exact congrArg (fun cell => (readFloat .bf16 cell).unbotD 0) (hagReads j)
    have hscaleEq : rdBf16 (rankZeroMemory c.mem.cell) ⟨"Scale"⟩ 0 =
        rdBf16 (rankZeroMemory init.cell) ⟨"Scale"⟩ 0 := by
      simp only [rdBf16, rankZeroMemory]
      exact congrArg (fun cell => (readFloat .bf16 cell).unbotD 0) hagScale
    have hnext : Next.cursor (((mkSoftmaxLaunch w M seg).program (.cta ⟨0, [row]⟩)).next () c.mem) = none := rfl
    have hnotPrev : ∀ (k : Nat) W, c.history[k]? ≠ some (Occurrence.segment (.cta ⟨0, [row]⟩) (rowReads B row) W) := by
      intro k W hk
      obtain ⟨r', _, _, _, heq, hnone⟩ := inv.histOk k _ hk
      have hpid := congrArg (fun o => match o with | .segment (.cta ct) _ _ => ct.pid | _ => []) heq
      simp only [List.cons.injEq, and_true] at hpid; subst hpid
      rw [hnone] at atPC; cases atPC
    refine {
      numRanksEq := hnr'.trans inv.numRanksEq
      pendingEmpty := inv.pendingEmpty
      pcReady := fun a' cur' h' => by
        dsimp only at h'
        rw [hnext] at h'
        by_cases hEq : a' = .cta ⟨0, [row]⟩
        · subst hEq; simp at h'
        · rw [Function.update_of_ne hEq] at h'; exact inv.pcReady a' cur' h'
      histOk := fun k occ hk => by
        by_cases hlt : k < c.history.length
        · rw [List.getElem?_append_left hlt] at hk
          obtain ⟨r', hr', W', hW', hocc, hnone⟩ := inv.histOk k occ hk
          refine ⟨r', hr', W', hW', hocc, ?_⟩
          dsimp only
          rw [hnext]
          by_cases hEq : Agent.cta ⟨0, [r']⟩ = .cta ⟨0, [row]⟩
          · rw [hEq]; simp
          · rw [Function.update_of_ne hEq]; exact hnone
        · have hk' : k = c.history.length := by
            have hlt' := (List.getElem?_eq_some_iff.1 hk).1
            simp only [List.length_append, List.length_singleton] at hlt'; omega
          subst hk'
          simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
            List.getElem?_cons_zero, Option.some.injEq] at hk
          refine ⟨row, hrow, (seg row).writes c.mem, hs.writes_sub row c.mem, ?_, by rw [hnext]; simp⟩
          rw [← hk, hs.reads_eq]
      histUnique := fun i j r' W₁ W₂ hi hj => by
        have hcase : ∀ idx W, (c.history ++ [Occurrence.segment (.cta ⟨0, [row]⟩)
              ((seg row).reads c.mem) ((seg row).writes c.mem)])[idx]? =
            some (.segment (.cta ⟨0, [r']⟩) (rowReads B r') W) →
            (idx < c.history.length ∧ c.history[idx]? = some (.segment (.cta ⟨0, [r']⟩) (rowReads B r') W)) ∨
            (idx = c.history.length ∧ r' = row) := by
          intro idx W hidx
          by_cases hlt : idx < c.history.length
          · rw [List.getElem?_append_left hlt] at hidx; exact Or.inl ⟨hlt, hidx⟩
          · have hidx' : idx = c.history.length := by
              have hlt' := (List.getElem?_eq_some_iff.1 hidx).1
              simp only [List.length_append, List.length_singleton] at hlt'; omega
            subst hidx'
            simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
              List.getElem?_cons_zero, Option.some.injEq, Occurrence.segment.injEq] at hidx
            have hpid := congrArg (fun a => match a with | .cta ct => ct.pid | _ => []) hidx.1
            simp only [List.cons.injEq, and_true] at hpid
            exact Or.inr ⟨rfl, hpid.symm⟩
        rcases hcase i W₁ hi with ⟨_, hi'⟩ | ⟨rfl, rfl⟩
        · rcases hcase j W₂ hj with ⟨_, hj'⟩ | ⟨rfl, rfl⟩
          · exact inv.histUnique i j r' W₁ W₂ hi' hj'
          · exact absurd hi' (hnotPrev i W₁)
        · rcases hcase j W₂ hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
          · exact absurd hj' (hnotPrev j W₂)
          · rfl
      globalFrame := fun p hsp hout => by
        rw [hfrG p hsp (fun ⟨j, hj, hp⟩ => hout ⟨row, hrow, j, hj, hp⟩)]
        exact inv.globalFrame p hsp hout
      rowDone := fun r' hr' hpc' j => by
        dsimp only at hpc'
        rw [hnext] at hpc'
        by_cases hsame : r' = row
        · subst hsame
          rw [hy' j, hrowXEq, hscaleEq]
        · have hne : Agent.cta ⟨0, [r']⟩ ≠ .cta ⟨0, [row]⟩ := fun h => by
            have := congrArg (fun a => match a with | .cta ct => ct.pid | _ => []) h
            simp only [List.cons.injEq, and_true] at this; exact hsame this
          rw [Function.update_of_ne hne] at hpc'
          have hnt : addrY B r' j.val ∉ rowYSet B row := fun hm =>
            Set.disjoint_left.1 (rowYSet_disjoint (Ne.symm hsame)) hm ⟨j.val, j.isLt, rfl⟩
          rw [hfrG _ rfl hnt]
          exact inv.rowDone r' hr' hpc' j
    }
  | fire atPC _ _ => obtain ⟨hcur, _⟩ := inv.pcReady _ _ atPC; cases hcur
  | deliver outstanding _ _ _ _ _ _ => rw [inv.pendingEmpty] at outstanding; simp at outstanding

private theorem smLaunchInv_run {w R M B hB seg} (hs : SoftmaxRowSegSpec R M B hB seg)
    (init : DistState) {sched : Schedule} {final : Config Unit}
    (run : Run (mkSoftmaxLaunch w M seg) ((mkSoftmaxLaunch w M seg).initial init) sched final) :
    SmLaunchInv R M hB seg init final := by
  have hinit : SmLaunchInv R M hB seg init ((mkSoftmaxLaunch w M seg).initial init) :=
    { numRanksEq := rfl, pendingEmpty := rfl
      pcReady := fun a cur h => by
        simp only [Launch.initial, mkSoftmaxLaunch] at h
        cases hc : smCtaRow? M a with
        | none => simp [hc] at h
        | some r => simp only [hc, Option.map_some, Option.some.injEq] at h; exact ⟨h.symm, rfl⟩
      histOk := fun _ _ h => by simp [Launch.initial] at h
      histUnique := fun _ _ _ _ _ h _ => by simp [Launch.initial] at h
      globalFrame := fun _ _ _ => rfl
      rowDone := fun row hrow hpc => by simp [Launch.initial, mkSoftmaxLaunch, smCtaRow?, hrow] at hpc }
  have go : ∀ {s t : Config Unit} {cs}, Run (mkSoftmaxLaunch w M seg) s cs t →
      SmLaunchInv R M hB seg init s → SmLaunchInv R M hB seg init t := by
    intro s t cs r
    induction r with
    | nil => exact id
    | cons st _ ih => exact fun inv => ih (smLaunchInv_step hs init inv st)
  exact go run hinit

private theorem mkSoftmaxLaunch_structure_inv {w M seg} (s : DistState) {sched : Schedule}
    {final : Config Unit}
    (run : Run (mkSoftmaxLaunch w M seg) ((mkSoftmaxLaunch w M seg).initial s) sched final) :
    final.pending = [] ∧
    (∀ a cur, final.pc a = some cur → cur = .ready () ∧ (smCtaRow? M a).isSome = Bool.true) ∧
    (∀ occ ∈ final.history, ∃ row < M, ∃ R W, occ = .segment (.cta ⟨0, [row]⟩) R W) := by
  have go : ∀ {c0 c1 : Config Unit} {cs}, Run (mkSoftmaxLaunch w M seg) c0 cs c1 →
      (c0.pending = [] ∧
       (∀ a cur, c0.pc a = some cur → cur = .ready () ∧ (smCtaRow? M a).isSome = Bool.true) ∧
       (∀ occ ∈ c0.history, ∃ row < M, ∃ R W, occ = .segment (.cta ⟨0, [row]⟩) R W)) →
      (c1.pending = [] ∧
       (∀ a cur, c1.pc a = some cur → cur = .ready () ∧ (smCtaRow? M a).isSome = Bool.true) ∧
       (∀ occ ∈ c1.history, ∃ row < M, ∃ R W, occ = .segment (.cta ⟨0, [row]⟩) R W)) := by
    intro c0 c1 cs r
    induction r with
    | nil => exact id
    | cons st _ ih =>
      intro ⟨hp0, hpc0, hh0⟩
      apply ih
      cases st with
      | @segment a pc sg mem atPC code owner _ _ =>
        obtain ⟨_, hsome⟩ := hpc0 a (.ready pc) atPC
        obtain ⟨row, hcoords⟩ := Option.isSome_iff_exists.1 hsome
        obtain ⟨rfl, hrow⟩ := smCtaRow?_eq_some_iff.1 hcoords
        refine ⟨hp0, fun a' cur' h' => ?_, fun occ hocc => ?_⟩
        · dsimp only at h'
          simp only [mkSoftmaxLaunch, Next.cursor] at h'
          by_cases hEq : a' = .cta ⟨0, [row]⟩
          · subst hEq; simp at h'
          · rw [Function.update_of_ne hEq] at h'; exact hpc0 a' cur' h'
        · rcases List.mem_append.1 hocc with h1 | h2
          · exact hh0 occ h1
          · simp only [List.mem_singleton] at h2; subst h2
            exact ⟨row, hrow, _, _, rfl⟩
      | fire atPC _ _ => obtain ⟨hcur, _⟩ := hpc0 _ _ atPC; cases hcur
      | deliver out _ _ _ _ _ _ => rw [hp0] at out; simp at out
  apply go run
  refine ⟨rfl, fun a cur h => ?_, fun _ h => by cases h⟩
  simp only [Launch.initial, mkSoftmaxLaunch] at h
  cases hc : smCtaRow? M a with
  | none => simp [hc] at h
  | some r => simp only [hc, Option.map_some, Option.some.injEq] at h; exact ⟨h.symm, rfl⟩

private theorem mkSoftmaxLaunch_properties {w R M B hB seg}
    (hs : SoftmaxRowSegSpec R M B hB seg) (init : DistState) :
    let L := mkSoftmaxLaunch w M seg
    SoundLaunch L ∧ DRF L init ∧ Safe L init ∧
      CanCompleteFromEveryPrefix L init ∧ Completes L init ∧
      (∀ sched final, Run L (L.initial init) sched final → Complete final →
        (∀ (r : Fin M) (j : Fin B),
          final.mem.cell (addrY B r.val j.val) =
            roundedScaledSoftmaxCell R hB
              (readRowBf16 (rankZeroMemory init.cell) ⟨"X"⟩ r.val B)
              (rdBf16 (rankZeroMemory init.cell) ⟨"Scale"⟩ 0) j) ∧
        (∀ p : Addr, p.space = .global 0 → p ∉ matYSet M B → final.mem.cell p = init.cell p) ∧
        (∀ p : Addr, p.space = .global 0 →
          final.mem.cell p = expectedSoftmaxGlobalCell R (M := M) hB init p)) := by
  intro L
  have hdrf : DRF L init := by
    intro sched final run
    have inv := smLaunchInv_run hs init run
    rintro ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, hax, hay, hwr, _, _⟩
    obtain ⟨r1, _, W1, hW1, rfl, _⟩ := inv.histOk i x hi
    obtain ⟨r2, _, W2, hW2, rfl, _⟩ := inv.histOk j y hj
    have hne : r1 ≠ r2 := by
      intro heq; subst heq; have := inv.histUnique i j r1 W1 W2 hi hj; omega
    have hdisj : ∀ {a b : Nat} {Wa Wb : Set Addr}, a ≠ b →
        Wa ⊆ rowYSet B a ∪ {q | q.space = .shared ⟨0, [a]⟩ ∨ q.space = .fragment ⟨0, [a]⟩} →
        Wb ⊆ rowYSet B b ∪ {q | q.space = .shared ⟨0, [b]⟩ ∨ q.space = .fragment ⟨0, [b]⟩} →
        Disjoint Wa (rowReads B b ∪ Wb) := by
      intro a b Wa Wb hab hWa hWb
      rw [Set.disjoint_left]
      intro q hqa hqb
      rcases hWa hqa with hya | hsfa
      · rcases hqb with hrb | hwb
        · obtain ⟨j1, _, rfl⟩ := hya
          rcases hrb with ⟨j2, _, hEq⟩ | hEq
          · exact smAddr_ne_region hEq
          · exact smAddr_ne_region hEq
        · rcases hWb hwb with hyb | hsfb
          · exact Set.disjoint_left.1 (rowYSet_disjoint hab) hya hyb
          · obtain ⟨j1, _, rfl⟩ := hya; rcases hsfb with h | h <;> cases h
      · rcases hqb with hrb | hwb
        · rcases hrb with ⟨j2, _, rfl⟩ | rfl <;> (rcases hsfa with h | h <;> cases h)
        · rcases hWb hwb with hyb | hsfb
          · obtain ⟨j2, _, rfl⟩ := hyb; rcases hsfa with h | h <;> cases h
          · rcases hsfa with h1 | h1 <;> rcases hsfb with h2 | h2
            · rw [h1] at h2; cases h2; exact hab rfl
            · rw [h1] at h2; cases h2
            · rw [h1] at h2; cases h2
            · rw [h1] at h2; cases h2; exact hab rfl
    rcases hwr with hw1 | hw2
    · cases k <;> cases m <;> simp [Occurrence.access, AccessKind.writes] at hax hw1
      cases k' <;> cases m' <;> simp [Occurrence.access] at hay
      · exact Set.disjoint_left.1 (hdisj hne hW1 hW2) hax (Or.inl hay)
      · exact Set.disjoint_left.1 (hdisj hne hW1 hW2) hax (Or.inr hay)
    · cases k' <;> cases m' <;> simp [Occurrence.access, AccessKind.writes] at hay hw2
      cases k <;> cases m <;> simp [Occurrence.access] at hax
      · exact Set.disjoint_left.1 (hdisj (Ne.symm hne) hW2 hW1) hay (Or.inl hax)
      · exact Set.disjoint_left.1 (hdisj (Ne.symm hne) hW2 hW1) hay (Or.inr hax)
  have hsound : SoundLaunch L := {
    localNext := fun _ _ _ _ _ _ => rfl
    footprints := fun a _ => by
      simp only [L, mkSoftmaxLaunch]
      cases hc : smCtaRow? M a with
      | none => exact smNoopSegment_footprintSound a
      | some row => exact hs.foot_sound row (smCtaRow?_eq_some_iff.1 hc).2
    pidLength := fun a c hstart hcta => by
      simp only [L, mkSoftmaxLaunch, Option.isSome_map] at hstart
      obtain ⟨row, hc⟩ := Option.isSome_iff_exists.1 hstart
      obtain ⟨rfl, _⟩ := smCtaRow?_eq_some_iff.1 hc
      simp only [Agent.cta?, Option.some.injEq] at hcta; subst hcta; rfl
    groups := fun _ _ _ _ _ _ h => by cases h
    nestedPath := fun s sched f run x hx y hy a hpx hpy => by
      have ⟨_, _, hh⟩ := mkSoftmaxLaunch_structure_inv s run
      obtain ⟨_, _, _, _, rfl⟩ := hh x hx
      obtain ⟨_, _, _, _, rfl⟩ := hh y hy
      simp only [Occurrence.program?, Option.some.injEq] at hpx hpy
      simp only [Occurrence.owner, hpx, hpy]
      exact Or.inl (by cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?])
    uniqueThreadPath := fun s sched f run x hx _ _ _ _ _ hown _ _ _ _ _ => by
      have ⟨_, _, hh⟩ := mkSoftmaxLaunch_structure_inv s run
      obtain ⟨_, _, _, _, rfl⟩ := hh x hx
      simp [Occurrence.owner] at hown
    rosters := fun s sched f run pre x post htr => by
      have ⟨_, _, hh⟩ := mkSoftmaxLaunch_structure_inv s run
      have htrEmpty : f.trace = [] := by
        unfold Machine.trace
        rw [List.filterMap_eq_nil_iff]
        intro occ hocc
        obtain ⟨_, _, _, _, rfl⟩ := hh occ hocc
        rfl
      rw [htrEmpty] at htr
      cases pre <;> simp at htr
  }
  have hstepRow : ∀ (c : Config Unit), SmLaunchInv R M hB seg init c → ∀ (r : Nat), r < M →
      c.pc (.cta ⟨0, [r]⟩) = some (.ready ()) →
      ∃ next, step L c (.agent (.cta ⟨0, [r]⟩)) next ∧
        next.pc = Function.update c.pc (.cta ⟨0, [r]⟩) none := by
    intro c inv r hr hpc
    obtain ⟨σ', hrunSeg, _⟩ := hs.run_exact r hr c.mem
    have htrEmpty : c.trace = [] := by
      unfold Machine.trace
      rw [List.filterMap_eq_nil_iff]
      intro occ hocc
      obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hocc
      obtain ⟨_, _, _, _, rfl, _⟩ := inv.histOk k occ (by rw [List.getElem?_eq_getElem hk, hget])
      rfl
    refine ⟨_, step.segment (a := .cta ⟨0, [r]⟩) (pc := ()) (seg := seg r) (mem := σ')
      hpc (by simp [L, mkSoftmaxLaunch, smCtaRow?, hr]) (hs.agent_eq r)
      (fun p hp => ?_) hrunSeg, rfl⟩
    refine ⟨?_, ?_⟩
    · simp only [AccessibleAt, Accessible]
      rw [hs.reads_eq] at hp
      rcases hp with hre | hw
      · rcases hre with ⟨j, _, rfl⟩ | rfl
        · exact ⟨trivial, Or.inl rfl⟩
        · exact ⟨trivial, Or.inl rfl⟩
      · rcases hs.writes_sub r c.mem hw with ⟨j, _, rfl⟩ | hsf
        · exact ⟨trivial, Or.inl rfl⟩
        · rcases hsf with h | h <;> (rw [h]; simp [Agent.within, Agent.cta?])
    · simp [InFlight, htrEmpty, Transfer.pending]
  have hsafe : Safe L init := by
    refine ⟨hsound, hdrf, ?_⟩
    intro sched final run
    have inv := smLaunchInv_run hs init run
    rintro (⟨a, cur, hpc, hnoStep, _⟩ | ⟨o, ho, _⟩)
    · obtain ⟨rfl, hsome⟩ := inv.pcReady a cur hpc
      obtain ⟨row, hc⟩ := Option.isSome_iff_exists.1 hsome
      obtain ⟨rfl, hrow⟩ := smCtaRow?_eq_some_iff.1 hc
      obtain ⟨next, hst, _⟩ := hstepRow final inv row hrow hpc
      exact hnoStep ⟨next, hst⟩
    · rw [inv.pendingEmpty] at ho; cases ho
  have hdrain : ∀ (rows : List Nat) (c : Config Unit),
      SmLaunchInv R M hB seg init c → (∀ r ∈ rows, r < M) →
      ∃ rest g, Run L c rest g ∧ SmLaunchInv R M hB seg init g ∧
        (∀ a, c.pc a = none → g.pc a = none) ∧
        (∀ r ∈ rows, g.pc (.cta ⟨0, [r]⟩) = none) := by
    intro rows
    induction rows with
    | nil => intro c inv _; exact ⟨[], c, .nil _, inv, fun _ h => h, fun _ h => by cases h⟩
    | cons r rest ih =>
      intro c inv hbounds
      have hr : r < M := hbounds r (List.mem_cons_self ..)
      have hrest : ∀ z ∈ rest, z < M := fun z hz => hbounds z (List.mem_cons_of_mem r hz)
      cases hpc : c.pc (.cta ⟨0, [r]⟩) with
      | none =>
        obtain ⟨cs, g, hrun, invG, hkeep, hdone⟩ := ih c inv hrest
        refine ⟨cs, g, hrun, invG, hkeep, fun z hz => ?_⟩
        rcases List.mem_cons.1 hz with rfl | hz'
        · exact hkeep _ hpc
        · exact hdone z hz'
      | some cur =>
        obtain ⟨rfl, _⟩ := inv.pcReady _ cur hpc
        obtain ⟨next, hst, hpcNext⟩ := hstepRow c inv r hr hpc
        have invNext := smLaunchInv_step hs init inv hst
        obtain ⟨cs, g, hrun, invG, hkeep, hdone⟩ := ih next invNext hrest
        refine ⟨.agent (.cta ⟨0, [r]⟩) :: cs, g, .cons hst hrun, invG, ?_, ?_⟩
        · intro a ha
          apply hkeep a
          rw [hpcNext]
          by_cases hEq : a = .cta ⟨0, [r]⟩
          · subst hEq; simp
          · simp [Function.update_of_ne hEq, ha]
        · intro z hz
          rcases List.mem_cons.1 hz with rfl | hz'
          · apply hkeep; rw [hpcNext]; simp
          · exact hdone z hz'
  have hcanComp : CanCompleteFromEveryPrefix L init := by
    intro sched f run
    have inv := smLaunchInv_run hs init run
    obtain ⟨rest, g, hrun, invG, _, hdone⟩ :=
      hdrain (List.range M) f inv (fun r hr => List.mem_range.1 hr)
    refine ⟨rest, g, hrun, ?_, fun _ ho => by rw [invG.pendingEmpty] at ho; cases ho⟩
    intro a
    cases hpc : g.pc a with
    | none => rfl
    | some cur =>
      obtain ⟨_, hsome⟩ := invG.pcReady a cur hpc
      obtain ⟨r, hc⟩ := Option.isSome_iff_exists.1 hsome
      obtain ⟨rfl, hr⟩ := smCtaRow?_eq_some_iff.1 hc
      rw [hdone r (List.mem_range.2 hr)] at hpc; cases hpc
  have hcomp : Completes L init := by
    obtain ⟨sched, final, hrun, hc⟩ := hcanComp [] _ (.nil _)
    exact ⟨sched, final, hrun, hc, hdrf sched final hrun⟩
  refine ⟨hsound, hdrf, hsafe, hcanComp, hcomp, fun sched final hrun hfin => ?_⟩
  have inv := smLaunchInv_run hs init hrun
  have hY : ∀ (r : Fin M) (j : Fin B),
      final.mem.cell (addrY B r.val j.val) =
        roundedScaledSoftmaxCell R hB
          (readRowBf16 (rankZeroMemory init.cell) ⟨"X"⟩ r.val B)
          (rdBf16 (rankZeroMemory init.cell) ⟨"Scale"⟩ 0) j :=
    fun r j => inv.rowDone r.val r.isLt (hfin.1 (.cta ⟨0, [r.val]⟩)) j
  refine ⟨hY, inv.globalFrame, fun p hsp => ?_⟩
  by_cases hm : p ∈ matYSet M B
  · obtain ⟨r, hr, j, hj, rfl⟩ := hm
    rw [hY ⟨r, hr⟩ ⟨j, hj⟩, expectedSoftmaxGlobalCell_at_Y R hB init hr hj]
  · rw [inv.globalFrame p hsp hm, expectedSoftmaxGlobalCell_outside_Y R hB init hsp hm]

private theorem tritonSoftmaxCtaSegment_run_exact (R : RoundingModel)
    (hfp32 : ∀ x : ℝ, R.round .fp32 x = x) {B : Nat} (hB : 0 < B) (row : Nat) (σ : DistState) :
    ∃ σ', (tritonSoftmaxCtaSegment R B row).run σ = some σ' ∧
      σ'.numRanks = σ.numRanks ∧
      σ'.context = σ.context ∧
      (∀ j : Fin B,
        σ'.cell (addrY B row j.val) =
          roundedScaledSoftmaxCell R hB
            (readRowBf16 (rankZeroMemory σ.cell) ⟨"X"⟩ row B)
            (rdBf16 (rankZeroMemory σ.cell) ⟨"Scale"⟩ 0) j) ∧
      (∀ p ∉ rowYSet B row, σ'.cell p = σ.cell p) ∧
      (∀ p : Addr, p.space = .global 0 → p ∉ rowYSet B row → σ'.cell p = σ.cell p) := by
  obtain ⟨f, hf, hfmem, _⟩ := tritonSoftmaxAlg_execR R hB (tritonSoftmaxBlockState row σ)
  have hp0 : (tritonSoftmaxBlockState row σ).pids 0 = row := rfl
  rw [hp0] at hfmem
  let σ' : DistState := { σ with cell := fun p => if p.space = .global 0 then f.mem p.region p.offset else σ.cell p }
  have hrun : (tritonSoftmaxCtaSegment R B row).run σ = some σ' := by
    change (execR R (tritonSoftmaxAlg B) (tritonSoftmaxBlockState row σ)).map _ = some σ'
    rw [hf]; rfl
  refine ⟨σ', hrun, rfl, rfl, ?_, ?_, ?_⟩
  · intro j
    dsimp only [σ', addrY, smAddr]
    rw [if_pos rfl, hfmem, wrRowBf16_at]
    rw [roundedScaledSoftmaxCell_eq_exact R hfp32]; rfl
  · intro p hp
    dsimp only [σ']
    split_ifs with hsp
    · rw [hfmem, wrRowBf16_other]
      · cases p with | mk sp rg off => dsimp only at hsp; subst hsp; rfl
      · rintro ⟨hreg, j, hoff⟩
        apply hp
        refine ⟨j.val, j.isLt, ?_⟩
        cases p with | mk sp rg off =>
        dsimp only at hsp hreg hoff; subst hsp; subst hreg; subst hoff; rfl
    · rfl
  · intro p hsp hp
    dsimp only [σ']
    rw [if_pos hsp, hfmem, wrRowBf16_other]
    · cases p with | mk sp rg off => dsimp only at hsp; subst hsp; rfl
    · rintro ⟨hreg, j, hoff⟩
      apply hp
      refine ⟨j.val, j.isLt, ?_⟩
      cases p with | mk sp rg off =>
      dsimp only at hsp hreg hoff; subst hsp; subst hreg; subst hoff; rfl

private theorem tritonSoftmaxSegSpec (R : RoundingModel)
    (hfp32 : ∀ x : ℝ, R.round .fp32 x = x) (M : Nat) {B : Nat} (hB : 0 < B) :
    SoftmaxRowSegSpec R M B hB (tritonSoftmaxCtaSegment R B) where
  agent_eq _ := rfl
  reads_eq _ _ := rfl
  writes_sub _ _ _ hp := Or.inl hp
  run_exact row _ σ := tritonSoftmaxCtaSegment_run_exact R hfp32 hB row σ
  foot_sound row _ := by
    refine {
      frame := fun σ σ' hrun p hp => by
        obtain ⟨σ₁, h1, _, _, _, hfr, _⟩ := tritonSoftmaxCtaSegment_run_exact R hfp32 hB row σ
        rw [h1] at hrun; cases hrun
        exact hfr p hp
      confined := fun σ σ' hrun => by
        obtain ⟨σ₁, h1, hnr, hctx, _, hfr, _⟩ := tritonSoftmaxCtaSegment_run_exact R hfp32 hB row σ
        rw [h1] at hrun; cases hrun
        have hvis : ∀ p, ¬ ViewName.Visible (.cta ⟨0, [row]⟩) p → σ'.cell p = σ.cell p := fun p hnv => by
          apply hfr p
          intro ⟨j, hj, hp⟩
          subst hp
          apply hnv
          rw [ViewName.visible_iff_accessible]; trivial
        refine ⟨⟨σ'.view (.cta ⟨0, [row]⟩), ?_⟩, ?_⟩
        · have hcell : (σ.setView (.cta ⟨0, [row]⟩) (σ'.view (.cta ⟨0, [row]⟩))).cell = σ'.cell := by
            funext p
            rw [DistState.setView_eq_setSubView]
            by_cases hp : ViewName.Visible (.cta ⟨0, [row]⟩) p
            · rw [DistState.cell_setSubView_of_visible _ rfl _ _ hp,
                  DistState.view_eq_subView, DistState.subView_mem_visible _ rfl _ hp]
            · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
              exact (hvis p hp).symm
          have hnr' : (σ.setView (.cta ⟨0, [row]⟩) (σ'.view (.cta ⟨0, [row]⟩))).numRanks = σ'.numRanks :=
            hnr.symm
          have hctx' : (σ.setView (.cta ⟨0, [row]⟩) (σ'.view (.cta ⟨0, [row]⟩))).context = σ'.context := by
            cases σ with | mk n1 c1 x1 =>
            cases σ' with | mk n2 c2 x2 =>
            dsimp only at hnr hctx; subst hnr; subst hctx
            have hsame :
                (({ numRanks := n2, cell := c1, context := x2 } : DistState).setView
                  (.cta ⟨0, [row]⟩)
                  (({ numRanks := n2, cell := c2, context := x2 } : DistState).view (.cta ⟨0, [row]⟩))).context =
                (({ numRanks := n2, cell := c2, context := x2 } : DistState).setView
                  (.cta ⟨0, [row]⟩)
                  (({ numRanks := n2, cell := c2, context := x2 } : DistState).view (.cta ⟨0, [row]⟩))).context := rfl
            rw [hsame]
            exact congrArg DistState.context (DistState.setView_view ⟨n2, c2, x2⟩ (.cta ⟨0, [row]⟩))
          cases hs : σ.setView (.cta ⟨0, [row]⟩) (σ'.view (.cta ⟨0, [row]⟩))
          cases σ'
          simp only [hs] at hnr' hcell hctx'
          subst hnr'; subst hcell; subst hctx'
          exact hs.symm
        · intro a _ _
          cases σ; cases σ'; dsimp only at hnr hctx; subst hnr; subst hctx; cases a <;> rfl
      reads_determine := fun σ₁ σ₂ hag hloc => by
        refine ⟨rfl, rfl, fun σ₁' hrun1 => ?_⟩
        obtain ⟨σ₁'', h1, hnr1, hctx1, hy1, _, _⟩ := tritonSoftmaxCtaSegment_run_exact R hfp32 hB row σ₁
        obtain ⟨σ₂', h2, hnr2, hctx2, hy2, _, _⟩ := tritonSoftmaxCtaSegment_run_exact R hfp32 hB row σ₂
        rw [h1] at hrun1; cases hrun1
        refine ⟨σ₂', h2, ?_, ?_⟩
        · intro p ⟨j, hj, hp⟩
          subst hp
          have hxEq : readRowBf16 (rankZeroMemory σ₁.cell) ⟨"X"⟩ row B =
              readRowBf16 (rankZeroMemory σ₂.cell) ⟨"X"⟩ row B := by
            funext k; simp only [readRowBf16, rdBf16, rankZeroMemory]
            exact congrArg (fun c => (readFloat .bf16 c).unbotD 0) (hag _ (Or.inl ⟨k.val, k.isLt, rfl⟩))
          have hsEq : rdBf16 (rankZeroMemory σ₁.cell) ⟨"Scale"⟩ 0 =
              rdBf16 (rankZeroMemory σ₂.cell) ⟨"Scale"⟩ 0 := by
            simp only [rdBf16, rankZeroMemory]
            exact congrArg (fun c => (readFloat .bf16 c).unbotD 0) (hag _ (Or.inr rfl))
          rw [hy1 ⟨j, hj⟩, hy2 ⟨j, hj⟩, hxEq, hsEq]
        · cases σ₁; cases σ₂; cases σ₁'; cases σ₂'
          dsimp only at hnr1 hctx1 hnr2 hctx2
          subst hnr1; subst hctx1; subst hnr2; subst hctx2
          apply BlockState.ext
          · intro _ _; rfl
          · intro dt sh nm; exact congrFun (congrFun (congrFun (congrArg BlockState.regs hloc) dt) sh) nm
          · intro ax; exact congrFun (congrArg BlockState.pids hloc) ax
          · intro rg o; exact congrFun (congrFun (congrArg BlockState.undef hloc) rg) o
          · intro ax; exact congrFun (congrArg BlockState.numPids hloc) ax
    }

private theorem tilelangSoftmaxWrites_sub (B row : Nat) :
    tilelangSoftmaxWrites B row ⊆
      rowYSet B row ∪ {p | p.space = .shared ⟨0, [row]⟩ ∨ p.space = .fragment ⟨0, [row]⟩} := by
  intro p hp
  rcases hp with hy | ((((⟨_, _, rfl⟩ | rfl) | ⟨_, _, rfl⟩) | rfl) | rfl)
  · exact Or.inl hy
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inr rfl)
  · exact Or.inr (Or.inr rfl)
  · exact Or.inr (Or.inr rfl)

private theorem tilelangSoftmaxSegSpec (R : RoundingModel) {M B : Nat}
    (hB : 0 < B) (hMbound : M ≤ 2 ^ 31) (hBbound : B < 2 ^ 31) :
    SoftmaxRowSegSpec R M B hB (tilelangSoftmaxCtaSegment R M B) where
  agent_eq _ := rfl
  reads_eq _ _ := rfl
  writes_sub row _ := tilelangSoftmaxWrites_sub B row
  run_exact row hrow σ := by
    obtain ⟨σ', hcta, hnr, hctx, hy, _, _, _, _, _, hfr⟩ :=
      tilelangSoftmax_cta_exact R hB hMbound hBbound hrow σ
    refine ⟨σ', by simp [tilelangSoftmaxCtaSegment, hcta, Except.toOption], hnr, hctx, hy, hfr, ?_⟩
    intro p hsp hny
    apply hfr p
    intro hw
    rcases tilelangSoftmaxWrites_sub B row hw with hy' | hsf
    · exact hny hy'
    · rcases hsf with h | h <;> (rw [hsp] at h; cases h)
  foot_sound row hrow := by
    refine {
      frame := fun σ σ' hrun p hp => by
        obtain ⟨σ₁, hcta, _, _, _, _, _, _, _, _, hfr⟩ :=
          tilelangSoftmax_cta_exact R hB hMbound hBbound hrow σ
        simp only [tilelangSoftmaxCtaSegment, hcta, Except.toOption, Option.some.injEq] at hrun
        subst hrun
        exact hfr p hp
      confined := fun σ σ' hrun => by
        obtain ⟨σ₁, hcta, hnr, hctx, _, _, _, _, _, _, hfr⟩ :=
          tilelangSoftmax_cta_exact R hB hMbound hBbound hrow σ
        simp only [tilelangSoftmaxCtaSegment, hcta, Except.toOption, Option.some.injEq] at hrun
        subst hrun
        have hvis : ∀ p, ¬ ViewName.Visible (.cta ⟨0, [row]⟩) p → σ₁.cell p = σ.cell p :=
          fun p hnv => by
            apply hfr p
            intro hw
            apply hnv
            rw [ViewName.visible_iff_accessible]
            rcases tilelangSoftmaxWrites_sub B row hw with ⟨_, _, rfl⟩ | hsf
            · trivial
            · rcases hsf with h | h <;> (rw [h]; simp [Accessible, Agent.within, Agent.cta?])
        refine ⟨⟨σ₁.view (.cta ⟨0, [row]⟩), ?_⟩, fun a _ _ => ?_⟩
        · have hcell : (σ.setView (.cta ⟨0, [row]⟩) (σ₁.view (.cta ⟨0, [row]⟩))).cell = σ₁.cell := by
            funext p
            rw [DistState.setView_eq_setSubView]
            by_cases hp : ViewName.Visible (.cta ⟨0, [row]⟩) p
            · rw [DistState.cell_setSubView_of_visible _ rfl _ _ hp,
                  DistState.view_eq_subView, DistState.subView_mem_visible _ rfl _ hp]
            · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
              exact (hvis p hp).symm
          have hnr' : (σ.setView (.cta ⟨0, [row]⟩) (σ₁.view (.cta ⟨0, [row]⟩))).numRanks = σ₁.numRanks :=
            hnr.symm
          have hctx' : (σ.setView (.cta ⟨0, [row]⟩) (σ₁.view (.cta ⟨0, [row]⟩))).context = σ₁.context := by
            cases σ with | mk n1 c1 x1 =>
            cases σ₁ with | mk n2 c2 x2 =>
            dsimp only at hnr hctx; subst hnr; subst hctx
            have hsame :
                (({ numRanks := n2, cell := c1, context := x2 } : DistState).setView
                  (.cta ⟨0, [row]⟩)
                  (({ numRanks := n2, cell := c2, context := x2 } : DistState).view (.cta ⟨0, [row]⟩))).context =
                (({ numRanks := n2, cell := c2, context := x2 } : DistState).setView
                  (.cta ⟨0, [row]⟩)
                  (({ numRanks := n2, cell := c2, context := x2 } : DistState).view (.cta ⟨0, [row]⟩))).context := rfl
            rw [hsame]
            exact congrArg DistState.context (DistState.setView_view ⟨n2, c2, x2⟩ (.cta ⟨0, [row]⟩))
          cases hs : σ.setView (.cta ⟨0, [row]⟩) (σ₁.view (.cta ⟨0, [row]⟩))
          cases σ₁
          simp only [hs] at hnr' hcell hctx'
          subst hnr'; subst hcell; subst hctx'
          exact hs.symm
        · cases σ; cases σ₁; dsimp only at hnr hctx; subst hnr; subst hctx; cases a <;> rfl
      reads_determine := fun σ₁ σ₂ hag hloc => by
        refine ⟨rfl, rfl, fun σ₁' hrun1 => ?_⟩
        obtain ⟨σ₁'', hcta1, hnr1, hctx1, hy1, hx1, hs1, he1, hm1, hsum1, _⟩ :=
          tilelangSoftmax_cta_exact R hB hMbound hBbound hrow σ₁
        obtain ⟨σ₂', hcta2, hnr2, hctx2, hy2, hx2, hs2, he2, hm2, hsum2, _⟩ :=
          tilelangSoftmax_cta_exact R hB hMbound hBbound hrow σ₂
        simp only [tilelangSoftmaxCtaSegment, hcta1, Except.toOption, Option.some.injEq] at hrun1
        subst hrun1
        have hxEq : readRowBf16 (rankZeroMemory σ₁.cell) ⟨"X"⟩ row B =
            readRowBf16 (rankZeroMemory σ₂.cell) ⟨"X"⟩ row B := by
          funext k; simp only [readRowBf16, rdBf16, rankZeroMemory]
          exact congrArg (fun c => (readFloat .bf16 c).unbotD 0) (hag _ (Or.inl ⟨k.val, k.isLt, rfl⟩))
        have hsEq : rdBf16 (rankZeroMemory σ₁.cell) ⟨"Scale"⟩ 0 =
            rdBf16 (rankZeroMemory σ₂.cell) ⟨"Scale"⟩ 0 := by
          simp only [rdBf16, rankZeroMemory]
          exact congrArg (fun c => (readFloat .bf16 c).unbotD 0) (hag _ (Or.inr rfl))
        refine ⟨σ₂', by simp [tilelangSoftmaxCtaSegment, hcta2, Except.toOption], ?_, ?_⟩
        · intro p hp
          rcases hp with ⟨j, hj, rfl⟩ | ((((⟨j, hj, rfl⟩ | rfl) | ⟨j, hj, rfl⟩) | rfl) | rfl)
          · rw [hy1 ⟨j, hj⟩, hy2 ⟨j, hj⟩, hxEq, hsEq]
          · rw [hx1 ⟨j, hj⟩, hx2 ⟨j, hj⟩, hxEq]
          · rw [hs1, hs2, hsEq]
          · rw [he1 ⟨j, hj⟩, he2 ⟨j, hj⟩, hxEq, hsEq]
          · rw [hm1, hm2, hxEq]
          · rw [hsum1, hsum2, hxEq, hsEq]
        · cases σ₁; cases σ₂; cases σ₁''; cases σ₂'
          dsimp only at hnr1 hctx1 hnr2 hctx2
          subst hnr1; subst hctx1; subst hnr2; subst hctx2
          apply BlockState.ext
          · intro _ _; rfl
          · intro dt sh nm; exact congrFun (congrFun (congrFun (congrArg BlockState.regs hloc) dt) sh) nm
          · intro ax; exact congrFun (congrArg BlockState.pids hloc) ax
          · intro rg o; exact congrFun (congrFun (congrArg BlockState.undef hloc) rg) o
          · intro ax; exact congrFun (congrArg BlockState.numPids hloc) ax
    }

/-- Multi-CTA `Launch Unit` for Triton row-wise stable softmax (`tritonSoftmaxKernel B`). -/
def tritonSoftmaxLaunch (w : CellWrites) (R : RoundingModel) (M B : Nat) : Launch Unit :=
  mkSoftmaxLaunch w M (tritonSoftmaxCtaSegment R B)

/-- Multi-CTA `Launch Unit` for TileLang row-wise stable softmax (`tilelangSoftmaxProgram M B`). -/
def tilelangSoftmaxLaunch (w : CellWrites) (R : RoundingModel) (M B : Nat) : Launch Unit :=
  mkSoftmaxLaunch w M (tilelangSoftmaxCtaSegment R M B)

/-- Multi-CTA Triton Softmax `DistFrontendSemantics`. -/
def tritonSoftmaxDistFrontend (w : CellWrites) (R : RoundingModel) (M B : Nat) :
    DistFrontendSemantics ComputeKernel where
  outputs _ := allYAddrs M B
  complete p s mem :=
    match p.toAlgorithm?.toOption with
    | none => False
    | some k =>
      let seg : Nat → Segment := fun row =>
        { agent := .cta ⟨0, [row]⟩
          run σ := (execR R k (tritonSoftmaxBlockState row σ)).map fun f =>
            { σ with cell := fun a => if a.space = .global 0 then f.mem a.region a.offset else σ.cell a }
          reads _ := rowReads B row
          writes _ := rowYSet B row }
      let l := mkSoftmaxLaunch w M seg
      ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem

/-- `DistSegmentProjection` projecting Triton `ComputeKernel` via `toAlgorithm?` onto its
multi-CTA `Launch Unit` on the shared `DistState` base. -/
def tritonSoftmaxDistProjection (w : CellWrites) (R : RoundingModel) (M B : Nat) :
    DistSegmentProjection (P := Unit) (tritonSoftmaxDistFrontend w R M B) where
  lower p := p.toAlgorithm?.toOption.map fun k =>
    mkSoftmaxLaunch w M fun row =>
      { agent := .cta ⟨0, [row]⟩
        run σ := (execR R k (tritonSoftmaxBlockState row σ)).map fun f =>
          { σ with cell := fun a => if a.space = .global 0 then f.mem a.region a.offset else σ.cell a }
        reads _ := rowReads B row
        writes _ := rowYSet B row }
  adequate p l hl s mem := by
    cases hk : p.toAlgorithm?.toOption with
    | none => simp [hk] at hl
    | some k =>
      simp only [hk, Option.map_some, Option.some.injEq] at hl
      subst hl; simp [tritonSoftmaxDistFrontend, hk]

theorem tritonSoftmaxDistProjection_softmax (w : CellWrites) (R : RoundingModel) (M B : Nat) :
    (tritonSoftmaxDistProjection w R M B).lower (tritonSoftmaxKernel B) =
      some (tritonSoftmaxLaunch w R M B) := by
  unfold tritonSoftmaxDistProjection
  simp only [tritonSoftmaxKernel_projects]
  rfl

/-- Multi-CTA TileLang Softmax `DistFrontendSemantics`. -/
def tilelangSoftmaxDistFrontend (w : CellWrites) (R : RoundingModel) (M B : Nat) :
    DistFrontendSemantics Program where
  outputs _ := allYAddrs M B
  complete p s mem :=
    open Classical in
    if p = tilelangSoftmaxProgram M B then
      let l := tilelangSoftmaxLaunch w R M B
      ∃ sched final, Run l (l.initial s) sched final ∧ Complete final ∧ final.mem.cell = mem
    else False

/-- `DistSegmentProjection` projecting `tilelangSoftmaxProgram M B` onto its AST-driven A5
multi-CTA `tilelangSoftmaxLaunch` on the shared `DistState` base. -/
def tilelangSoftmaxDistProjection (w : CellWrites) (R : RoundingModel) (M B : Nat) :
    DistSegmentProjection (P := Unit) (tilelangSoftmaxDistFrontend w R M B) where
  lower p := open Classical in if p = tilelangSoftmaxProgram M B then some (tilelangSoftmaxLaunch w R M B) else none
  adequate p l hl s mem := by
    by_cases hp : p = tilelangSoftmaxProgram M B
    · simp only [hp, ↓reduceIte, Option.some.injEq] at hl; subst hl
      simp [tilelangSoftmaxDistFrontend, hp]
    · simp [hp] at hl

/-- **V2.2 Headline Theorem (Softmax, Shared Multi-CTA `Launch` Base):**
For every `RoundingModel R` with exact FP32 staging (`hfp32 : ∀ x : ℝ, R.round .fp32 x = x`),
every `M B : Nat` with `0 < B`, `M ≤ 2^31`, every `CellWrites w`, and every `init : DistState`:
1. Both frontends pass admission/projection (`tilelangSoftmaxProgram_accepted`,
   `tilelangSoftmaxProgram_fastMath_false`, `tritonSoftmaxKernel_projects`).
2. Both multi-CTA launches (`tritonSoftmaxLaunch w R M B` and `tilelangSoftmaxLaunch w R M B`)
   are `SoundLaunch`, `DRF`, `Safe`, `CanCompleteFromEveryPrefix`, and `Completes`.
3. **V2.2 `DistCrossFrontendEquiv`** holds on all `M * B` output cells of `Y` (`allYAddrs M B`).
4. **V1 `DistEquiv`** holds on `observeY M B` and on **every `SmGlobalObserver`**.
5. Every pair of complete schedules agrees cell-for-cell on all `M × B` cells of `Y` with
   `roundedScaledSoftmaxCell R hB`, and preserves every global cell outside `matYSet M B`. -/
theorem softmax_distCrossFrontend_equiv (w : CellWrites) (R : RoundingModel)
    (hfp32 : ∀ x : ℝ, R.round .fp32 x = x) {M B : Nat}
    (hB : 0 < B) (hMbound : M ≤ 2 ^ 31) (hBbound : B < 2 ^ 31) (init : DistState) :
    let LT := tritonSoftmaxLaunch w R M B
    let LL := tilelangSoftmaxLaunch w R M B
    ( (tilelangSoftmaxProgram M B).accepted = Bool.true ∧
      (tilelangSoftmaxProgram M B).fastMath = some Bool.false ∧
      (tritonSoftmaxKernel B).toAlgorithm? = .ok (tritonSoftmaxAlg B) ) ∧
    (SoundLaunch LT ∧ DRF LT init ∧ Safe LT init ∧
      CanCompleteFromEveryPrefix LT init ∧ Completes LT init) ∧
    (SoundLaunch LL ∧ DRF LL init ∧ Safe LL init ∧
      CanCompleteFromEveryPrefix LL init ∧ Completes LL init) ∧
    DistCrossFrontendEquiv (tritonSoftmaxDistProjection w R M B)
      (tilelangSoftmaxDistProjection w R M B)
      (tritonSoftmaxKernel B) (tilelangSoftmaxProgram M B) init ∧
    DistEquiv LT LL init (observeY M B) ∧
    (∀ {O : Type} (obs : (Addr → MemCell) → O), SmGlobalObserver obs → DistEquiv LT LL init obs) ∧
    (∀ schedT fT schedL fL,
      Run LT (LT.initial init) schedT fT → Complete fT →
      Run LL (LL.initial init) schedL fL → Complete fL →
      (∀ (r : Fin M) (j : Fin B),
        fT.mem.cell (addrY B r.val j.val) = fL.mem.cell (addrY B r.val j.val) ∧
        fT.mem.cell (addrY B r.val j.val) =
          roundedScaledSoftmaxCell R hB
            (readRowBf16 (rankZeroMemory init.cell) ⟨"X"⟩ r.val B)
            (rdBf16 (rankZeroMemory init.cell) ⟨"Scale"⟩ 0) j) ∧
      (∀ p : Addr, p.space = .global 0 → p ∉ matYSet M B →
        fT.mem.cell p = init.cell p ∧ fL.mem.cell p = init.cell p)) := by
  intro LT LL
  obtain ⟨hsT, hdrfT, hsafeT, hcanT, hcompT, hglobT⟩ :=
    mkSoftmaxLaunch_properties (w := w) (tritonSoftmaxSegSpec R hfp32 M hB) init
  obtain ⟨hsL, hdrfL, hsafeL, hcanL, hcompL, hglobL⟩ :=
    mkSoftmaxLaunch_properties (w := w) (tilelangSoftmaxSegSpec R hB hMbound hBbound) init
  have hCompleteIffT : ∀ {O : Type} (obs : (Addr → MemCell) → O), SmGlobalObserver obs →
      ∀ out, CompleteOutput LT init obs out ↔ out = obs (expectedSoftmaxGlobalCell R (M := M) hB init) := by
    intro O obs hobs out
    constructor
    · rintro ⟨sched, final, hrun, hc, rfl⟩
      exact hobs _ _ (hglobT sched final hrun hc).2.2
    · rintro rfl
      obtain ⟨sched, final, hrun, hc, _⟩ := hcompT
      exact ⟨sched, final, hrun, hc, hobs _ _ (hglobT sched final hrun hc).2.2⟩
  have hCompleteIffL : ∀ {O : Type} (obs : (Addr → MemCell) → O), SmGlobalObserver obs →
      ∀ out, CompleteOutput LL init obs out ↔ out = obs (expectedSoftmaxGlobalCell R (M := M) hB init) := by
    intro O obs hobs out
    constructor
    · rintro ⟨sched, final, hrun, hc, rfl⟩
      exact hobs _ _ (hglobL sched final hrun hc).2.2
    · rintro rfl
      obtain ⟨sched, final, hrun, hc, _⟩ := hcompL
      exact ⟨sched, final, hrun, hc, hobs _ _ (hglobL sched final hrun hc).2.2⟩
  have hDistAny : ∀ {O : Type} (obs : (Addr → MemCell) → O), SmGlobalObserver obs →
      DistEquiv LT LL init obs := fun obs hobs out => by
    rw [hCompleteIffT obs hobs out, hCompleteIffL obs hobs out]
  have hAllYObs : SmGlobalObserver
      (fun (mem : Addr → MemCell) (i : Fin (allYAddrs M B).length) => mem ((allYAddrs M B).get i)) := by
    intro c₁ c₂ h; funext i; exact h _ (allYAddrs_space M B (List.get_mem _ i))
  have ⟨schedT, fT, hrunT, hcT, _⟩ := hcompT
  have ⟨schedL, fL, hrunL, hcL, _⟩ := hcompL
  have hLowT := tritonSoftmaxDistProjection_softmax w R M B
  have hLowL : (tilelangSoftmaxDistProjection w R M B).lower (tilelangSoftmaxProgram M B) = some LL := by
    simp [tilelangSoftmaxDistProjection, LL]
  have hCompT_src : (tritonSoftmaxDistFrontend w R M B).complete (tritonSoftmaxKernel B) init fT.mem.cell :=
    ((tritonSoftmaxDistProjection w R M B).adequate _ _ hLowT init fT.mem.cell).mp
      ⟨schedT, fT, hrunT, hcT, rfl⟩
  have hCompL_src : (tilelangSoftmaxDistFrontend w R M B).complete (tilelangSoftmaxProgram M B) init fL.mem.cell :=
    ((tilelangSoftmaxDistProjection w R M B).adequate _ _ hLowL init fL.mem.cell).mp
      ⟨schedL, fL, hrunL, hcL, rfl⟩
  refine ⟨⟨tilelangSoftmaxProgram_accepted M B, tilelangSoftmaxProgram_fastMath_false M B,
      tritonSoftmaxKernel_projects B⟩,
    ⟨hsT, hdrfT, hsafeT, hcanT, hcompT⟩,
    ⟨hsL, hdrfL, hsafeL, hcanL, hcompL⟩,
    ⟨LT, LL, hLowT, hLowL, rfl, ⟨fT.mem.cell, hCompT_src⟩, ⟨fL.mem.cell, hCompL_src⟩,
      hDistAny _ hAllYObs⟩,
    hDistAny (observeY M B) (observeY_globalObserver M B),
    hDistAny,
    fun sT f1 sL f2 r1 c1 r2 c2 => ?_⟩
  have hg1 := hglobT sT f1 r1 c1
  have hg2 := hglobL sL f2 r2 c2
  refine ⟨fun r j => ⟨(hg1.1 r j).trans (hg2.1 r j).symm, hg1.1 r j⟩,
    fun p hsp hout => ⟨hg1.2.1 p hsp hout, hg2.2.1 p hsp hout⟩⟩

/-- **Natural Stable Softmax Specialization (`Scale[0] = log₂(e)` at `R = .triv`):**
When `Scale[0]` holds `log₂(e) = 1 / Real.log 2`, BOTH the Triton and TileLang multi-CTA
launches write the exact natural stable softmax `Real.exp (x j) / ∑ k, Real.exp (x k)`
(the exact mathematical specification of `bench/examples/SoftmaxStable/RealCorrect.lean`). -/
theorem softmax_at_log2e_equals_natural_stable (w : CellWrites) {M B : Nat}
    (hB : 0 < B) (hMbound : M ≤ 2 ^ 31) (hBbound : B < 2 ^ 31) (init : DistState)
    (hscale : init.cell addrScale = .of .bf16 (some log2e))
    {schedT schedL : Schedule} {fT fL : Config Unit}
    (rT : Run (tritonSoftmaxLaunch w .triv M B) ((tritonSoftmaxLaunch w .triv M B).initial init) schedT fT)
    (cT : Complete fT)
    (rL : Run (tilelangSoftmaxLaunch w .triv M B) ((tilelangSoftmaxLaunch w .triv M B).initial init) schedL fL)
    (cL : Complete fL)
    (r : Fin M) (j : Fin B) :
    let xRow := readRowBf16 (rankZeroMemory init.cell) ⟨"X"⟩ r.val B
    fT.mem.cell (addrY B r.val j.val) = .of .bf16 (some (Real.exp (xRow j) / ∑ k : Fin B, Real.exp (xRow k))) ∧
    fL.mem.cell (addrY B r.val j.val) = .of .bf16 (some (Real.exp (xRow j) / ∑ k : Fin B, Real.exp (xRow k))) := by
  intro xRow
  have hmain := (softmax_distCrossFrontend_equiv w .triv (fun _ => rfl) hB hMbound hBbound init).2.2.2.2.2.2
    schedT fT schedL fL rT cT rL cL
  have ⟨hEq, hT⟩ := hmain.1 r j
  have hsVal : rdBf16 (rankZeroMemory init.cell) ⟨"Scale"⟩ 0 = log2e := by
    change (readFloat .bf16 (init.cell addrScale)).unbotD 0 = log2e
    rw [hscale]; rfl
  have hNat : roundedScaledSoftmaxCell .triv hB xRow (rdBf16 (rankZeroMemory init.cell) ⟨"Scale"⟩ 0) j =
      .of .bf16 (some (Real.exp (xRow j) / ∑ k : Fin B, Real.exp (xRow k))) := by
    unfold roundedScaledSoftmaxCell
    rw [hsVal, roundedScaledSoftmaxReal_triv_log2e hB xRow j]
    rfl
  exact ⟨hT.trans hNat, hEq.symm.trans (hT.trans hNat)⟩

/-! ## Section 6: Softmax Negative Controls (Omitted Normalization & Omitted Max-Shift) -/

/-- Concrete 2-row, 2-column `BlockState` with `X[0, :] = [0, 0]`, `Scale[0] = log₂(e)`.
Stable softmax outputs `(1/2, 1/2)`, whereas unnormalized `exp2` outputs `(1, 1)`. -/
def negSoftmaxZeroState : BlockState :=
  { (default : BlockState) with
    mem := fun r o =>
      if r = ⟨"Scale"⟩ ∧ o = 0 then .of .bf16 (some log2e)
      else .of .bf16 (some 0) }

/-- **Negative Control 2A (Omitted Normalization):**
Omitting division by the row sum `s` (`tritonSoftmaxNoNormKernel`) breaks frozen V2.1
`CrossFrontendEquiv` against TileLang stable softmax at `R = .triv` on `negSoftmaxZeroState`
(`1 ≠ 1/2` at `Y[0]`). -/
theorem neg_softmax_no_norm_not_crossFrontend :
    ¬ CrossFrontendEquiv tritonProjection
        (tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide))
        (tritonSoftmaxNoNormKernel 2)
        (tilelangSoftmaxProgram 2 2)
        .triv negSoftmaxZeroState := by
  rintro ⟨kT, kL, hT, hL, -, -, -, -, hgrid⟩
  have hT_eq : tritonProjection.lower (tritonSoftmaxNoNormKernel 2) =
      some (tritonSoftmaxNoNormAlg 2) := by
    change (tritonSoftmaxNoNormKernel 2).toAlgorithm?.toOption = _
    rw [tritonSoftmaxNoNormKernel_projects]; rfl
  have hL_eq : (tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide)).lower
      (tilelangSoftmaxProgram 2 2) = some (tilelangGuardedSoftmaxAlg 2 2) := by
    simp [tilelangSoftmaxSingleProjection]
  rw [hT_eq] at hT; cases hT
  rw [hL_eq] at hL; cases hL
  obtain ⟨fT, hfT, hfT_mem, _⟩ := tritonSoftmaxNoNormAlg_execR .triv (by decide : 0 < 2) negSoftmaxZeroState
  obtain ⟨fL, hfL, hfL_mem, _⟩ := tilelangSoftmaxInner_execR .triv (by decide : 0 < 2) negSoftmaxZeroState
  have hfL_g : execR .triv (tilelangGuardedSoftmaxAlg 2 2) negSoftmaxZeroState = some fL := by
    have hp0 : negSoftmaxZeroState.pids 0 = 0 := rfl
    simp only [execR, tilelangGuardedSoftmaxAlg, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, bind, pure, Option.bind, hp0, decide_eq_true_eq,
      show (0 : Nat) < 2 by decide, ↓reduceIte]
    rw [hfL]
  have hout := (hgrid (fun i n => fT.mem ((tritonFrontend.outputs _).get i) n)).mp
    ((ambientOutput .triv _ _ _).mpr ⟨fT, hfT, rfl⟩)
  obtain ⟨fL', hfL', hobs⟩ := (ambientOutput .triv _ _ _).mp hout
  rw [hfL_g] at hfL'; cases hfL'
  have hcell := congrArg (fun g => (g ⟨0, by decide⟩ 0).readAs .bf16) hobs
  have hp0 : negSoftmaxZeroState.pids 0 = 0 := rfl
  have hrow0 : readRowBf16 negSoftmaxZeroState.mem ⟨"X"⟩ 0 2 = fun _ => 0 := by
    funext j; simp [readRowBf16, rdBf16, negSoftmaxZeroState, readFloat, MemCell.readAs,
      MemCell.of, FloatDType.toWithBot]
  have hs0 : rdBf16 negSoftmaxZeroState.mem ⟨"Scale"⟩ 0 = log2e := by
    simp [rdBf16, negSoftmaxZeroState, readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
  have hT0 : fT.mem ⟨"Y"⟩ 0 = .of .bf16 (some 1) := by
    rw [hfT_mem, hp0]
    conv_lhs => change wrRowBf16 _ ⟨"Y"⟩ 0 2 _ ⟨"Y"⟩ (0 * 2 + (⟨0, by decide⟩ : Fin 2).val)
    rw [wrRowBf16_at, hrow0, hs0]
    simp only [RoundingModel.triv_round, id, exactNoNormReal, FloatDType.ofReal, FloatDType.ofWithBot]
    have hm : tileMax (by decide : 0 < 2) (fun _ : Fin 2 => (0 : ℝ)) = 0 := by
      simp [tileMax, TiledLogSumExp.blockMax]
    rw [hm]; norm_num
  have hL0 : fL.mem ⟨"Y"⟩ 0 = .of .bf16 (some (1 / 2)) := by
    rw [hfL_mem, hp0]
    conv_lhs => change wrRowBf16 _ ⟨"Y"⟩ 0 2 _ ⟨"Y"⟩ (0 * 2 + (⟨0, by decide⟩ : Fin 2).val)
    rw [wrRowBf16_at, hrow0, hs0]
    simp only [RoundingModel.triv_round, id, FloatDType.ofReal, FloatDType.ofWithBot]
    rw [roundedScaledSoftmaxReal_triv_log2e (by decide : 0 < 2)]
    simp
  have hget : (tritonFrontend.outputs (tritonSoftmaxNoNormKernel 2)).get ⟨0, by decide⟩ = ⟨"Y"⟩ := rfl
  dsimp only at hcell
  rw [hget, hT0, hL0] at hcell
  simp only [MemCell.readAs, MemCell.of] at hcell
  have hne : (1 / 2 : ℝ) = 1 := Option.some.inj (Option.some.inj hcell)
  norm_num at hne

/-- Clamping FP16 rounding model (`fp16` clamps to `[-65504, 65504]`, all other dtypes exact).
Satisfies `round_real` and `round_idem`, modeling finite FP16 dynamic range overflow. -/
def fp16ClampModel : RoundingModel where
  round
    | .fp16, x => max (-65504) (min 65504 x)
    | _, x => x
  round_real := rfl
  round_idem dt x := by
    cases dt <;> simp only []
    by_cases h1 : x ≤ 65504
    · rw [min_eq_right h1]
      by_cases h2 : -65504 ≤ x
      · rw [max_eq_right h2, min_eq_right h1, max_eq_right h2]
      · push Not at h2
        rw [max_eq_left h2.le, min_eq_right (by norm_num : (-65504 : ℝ) ≤ 65504), max_eq_left le_rfl]
    · push Not at h1
      rw [min_eq_left h1.le, max_eq_right (by norm_num : (-65504 : ℝ) ≤ 65504),
        min_eq_left le_rfl, max_eq_right (by norm_num : (-65504 : ℝ) ≤ 65504)]

/-- Concrete 2-lane input `[17, 16]` with `Scale[0] = log₂(e)`.
Since `exp(16) > 65504`, unshifted `exp2` clamps both entries to `65504` (giving `(1/2, 1/2)`),
whereas max-shifted `exp2` produces `(1 / (1 + exp(-1)), exp(-1) / (1 + exp(-1))) ≠ (1/2, 1/2)`. -/
def negSoftmaxOverflowState : BlockState :=
  { (default : BlockState) with
    mem := fun r o =>
      if r = ⟨"X"⟩ ∧ o = 0 then .of .bf16 (some 17)
      else if r = ⟨"X"⟩ ∧ o = 1 then .of .bf16 (some 16)
      else if r = ⟨"Scale"⟩ ∧ o = 0 then .of .bf16 (some log2e)
      else .of .bf16 (some 0) }

private theorem exp16_gt_65504 : (65504 : ℝ) < Real.exp 16 := by
  have h1 : (2 : ℝ) < Real.exp 1 := by
    have := Real.add_one_lt_exp (by norm_num : (1 : ℝ) ≠ 0)
    linarith
  have h2 : (2 : ℝ) ^ 16 < (Real.exp 1) ^ 16 :=
    pow_lt_pow_left₀ h1 (by norm_num) (by decide)
  rw [← Real.exp_nat_mul] at h2
  norm_num at h2
  linarith

private theorem exp17_gt_65504 : (65504 : ℝ) < Real.exp 17 :=
  lt_trans exp16_gt_65504 (Real.exp_lt_exp.mpr (by norm_num))

/-- **Negative Control 2B (Omitted Max-Shift under FP16 Overflow Model):**
Omitting max subtraction (`tritonSoftmaxNoMaxFp16Kernel`) breaks frozen V2.1 `CrossFrontendEquiv`
against genuine TileLang stable softmax (`tilelangSoftmaxProgram 2 2`) under `fp16ClampModel`
on `negSoftmaxOverflowState` (`[17, 16]`): unshifted FP16 `exp2` clamps both entries to `65504`
and outputs `1/2`, whereas max-shifted TileLang outputs `1 / (1 + exp(-1)) ≠ 1/2`. -/
theorem neg_softmax_no_max_fp16_not_crossFrontend :
    ¬ CrossFrontendEquiv tritonProjection
        (tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide))
        (tritonSoftmaxNoMaxFp16Kernel 2)
        (tilelangSoftmaxProgram 2 2)
        fp16ClampModel negSoftmaxOverflowState := by
  rintro ⟨k1, k2, h1, h2, -, -, -, -, hgrid⟩
  have h1_eq : tritonProjection.lower (tritonSoftmaxNoMaxFp16Kernel 2) =
      some (tritonSoftmaxNoMaxFp16Alg 2) := by
    change (tritonSoftmaxNoMaxFp16Kernel 2).toAlgorithm?.toOption = _
    rw [tritonSoftmaxNoMaxFp16Kernel_projects]; rfl
  have h2_eq : (tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide)).lower
      (tilelangSoftmaxProgram 2 2) = some (tilelangGuardedSoftmaxAlg 2 2) := by
    simp [tilelangSoftmaxSingleProjection]
  rw [h1_eq] at h1; cases h1
  rw [h2_eq] at h2; cases h2
  obtain ⟨f1, hf1, hf1_mem, _⟩ := tritonSoftmaxNoMaxFp16Alg_execR fp16ClampModel 2 negSoftmaxOverflowState
  obtain ⟨f2, hf2, hf2_mem, _⟩ :=
    tilelangSoftmaxInner_execR fp16ClampModel (by decide : 0 < 2) negSoftmaxOverflowState
  have hf2_g : execR fp16ClampModel (tilelangGuardedSoftmaxAlg 2 2) negSoftmaxOverflowState = some f2 := by
    have hp0 : negSoftmaxOverflowState.pids 0 = 0 := rfl
    simp only [execR, tilelangGuardedSoftmaxAlg, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, bind, pure, Option.bind, hp0, decide_eq_true_eq,
      show (0 : Nat) < 2 by decide, ↓reduceIte]
    rw [hf2]
  have hout := (hgrid (fun i n => f1.mem ((tritonFrontend.outputs _).get i) n)).mp
    ((ambientOutput fp16ClampModel _ _ _).mpr ⟨f1, hf1, rfl⟩)
  obtain ⟨f2', hf2', hobs⟩ := (ambientOutput fp16ClampModel _ _ _).mp hout
  rw [hf2_g] at hf2'; cases hf2'
  have hcell := congrArg (fun g => (g ⟨0, by decide⟩ 0).readAs .bf16) hobs
  have hp0 : negSoftmaxOverflowState.pids 0 = 0 := rfl
  have hx0 : readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 0 = 17 := by
    simp [readRowBf16, rdBf16, negSoftmaxOverflowState, readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
  have hx0' : readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 ⟨0, by decide⟩ = 17 := hx0
  have hx1 : readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 1 = 16 := by
    simp [readRowBf16, rdBf16, negSoftmaxOverflowState, readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
  have hs0 : rdBf16 negSoftmaxOverflowState.mem ⟨"Scale"⟩ 0 = log2e := by
    simp [rdBf16, negSoftmaxOverflowState, readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
  have hclamp : ∀ x : ℝ, 65504 < x → fp16ClampModel.round .fp16 x = 65504 := fun x hx => by
    simp only [fp16ClampModel, min_eq_left hx.le, max_eq_right (by norm_num : (-65504 : ℝ) ≤ 65504)]
  have h1_val : f1.mem ⟨"Y"⟩ 0 = .of .bf16 (some (1 / 2)) := by
    rw [hf1_mem, hp0]
    conv_lhs => change wrRowBf16 _ ⟨"Y"⟩ 0 2 _ ⟨"Y"⟩ (0 * 2 + (⟨0, by decide⟩ : Fin 2).val)
    rw [wrRowBf16_at]
    simp only [exactFp16NoMaxReal, Fin.sum_univ_two, hx0, hx0', hx1, hs0, fp16ClampModel,
      exp2_mul_log2e, FloatDType.ofReal, FloatDType.ofWithBot]
    have h17 := hclamp (Real.exp 17) exp17_gt_65504
    have h16 := hclamp (Real.exp 16) exp16_gt_65504
    simp only [fp16ClampModel] at h17 h16
    rw [h17, h16]; norm_num
  have h2_val : f2.mem ⟨"Y"⟩ 0 = .of .bf16 (some (1 / (1 + Real.exp (-1)))) := by
    rw [hf2_mem, hp0]
    conv_lhs => change wrRowBf16 _ ⟨"Y"⟩ 0 2 _ ⟨"Y"⟩ (0 * 2 + (⟨0, by decide⟩ : Fin 2).val)
    rw [wrRowBf16_at]
    simp only [roundedScaledSoftmaxReal, Fin.sum_univ_two, hs0, FloatDType.ofReal, FloatDType.ofWithBot]
    have hfp32 : ∀ x : ℝ, fp16ClampModel.round .fp32 x = x := fun _ => rfl
    have hbf16 : ∀ x : ℝ, fp16ClampModel.round .bf16 x = x := fun _ => rfl
    simp only [hfp32, hbf16]
    have hm : tileMax (by decide : 0 < 2) (readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2) = 17 := by
      unfold tileMax TiledLogSumExp.blockMax
      apply le_antisymm
      · refine Finset.sup'_le _ _ fun i _ => ?_
        fin_cases i
        · change readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 0 ≤ 17; rw [hx0]
        · change readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 1 ≤ 17; rw [hx1]; norm_num
      · exact hx0 ▸ Finset.le_sup' (readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2) (Finset.mem_univ (0 : Fin 2))
    rw [hm, hx0, hx0', hx1]
    simp only [sub_self, show (16 : ℝ) - 17 = -1 by norm_num, exp2_mul_log2e, Real.exp_zero]
  have hget : (tritonFrontend.outputs (tritonSoftmaxNoMaxFp16Kernel 2)).get ⟨0, by decide⟩ = ⟨"Y"⟩ := rfl
  dsimp only at hcell
  rw [hget, h1_val, h2_val] at hcell
  simp only [MemCell.readAs, MemCell.of] at hcell
  have heq : 1 / (1 + Real.exp (-1)) = (1 / 2 : ℝ) := Option.some.inj (Option.some.inj hcell)
  have hpos : 0 < 1 + Real.exp (-1) := by linarith [Real.exp_pos (-1)]
  have hexp1 : Real.exp (-1) = 1 := by
    have hmul : 1 = (1 / 2 : ℝ) * (1 + Real.exp (-1)) := (div_eq_iff hpos.ne').mp heq
    linarith
  have hlt1 : Real.exp (-1) < 1 := Real.exp_lt_one_iff.mpr (by norm_num)
  linarith

/-- **Positive FP16 Counterpart (Max-Shifted FP16 Softmax under `fp16ClampModel`):**
On the exact same overflow state `negSoftmaxOverflowState` (`[17, 16]`) and rounding model
`fp16ClampModel` used in `neg_softmax_no_max_fp16_not_crossFrontend`, the max-shifted
FP16-quantized Triton kernel (`tritonSoftmaxFp16Kernel 2`) **satisfies** frozen V2.1
`CrossFrontendEquiv` against genuine TileLang stable softmax (`tilelangSoftmaxProgram 2 2`).
Because `exp(0) = 1` and `exp(-1) ∈ (0, 1)` stay well inside `[-65504, 65504]`, clamping is
the identity; pairing this theorem with `neg_softmax_no_max_fp16_not_crossFrontend` isolates
the omitted max-shift as the exact cause of disagreement. -/
theorem pos_softmax_with_max_fp16_crossFrontend :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide))
      (tritonSoftmaxFp16Kernel 2)
      (tilelangSoftmaxProgram 2 2)
      fp16ClampModel negSoftmaxOverflowState := by
  let kT := tritonSoftmaxFp16Alg 2
  let kL := tilelangGuardedSoftmaxAlg 2 2
  have hT_low : tritonProjection.lower (tritonSoftmaxFp16Kernel 2) = some kT := by
    change (tritonSoftmaxFp16Kernel 2).toAlgorithm?.toOption = some kT
    rw [tritonSoftmaxFp16Kernel_projects]; rfl
  have hL_low : (tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide)).lower
      (tilelangSoftmaxProgram 2 2) = some kL := by
    simp [tilelangSoftmaxSingleProjection, kL]
  obtain ⟨fT, hfT, hfT_mem, _⟩ :=
    tritonSoftmaxFp16Alg_execR fp16ClampModel (by decide : 0 < 2) negSoftmaxOverflowState
  obtain ⟨fL, hfL, hfL_mem, _⟩ :=
    tilelangSoftmaxInner_execR fp16ClampModel (by decide : 0 < 2) negSoftmaxOverflowState
  have hfL_g : execR fp16ClampModel (tilelangGuardedSoftmaxAlg 2 2) negSoftmaxOverflowState = some fL := by
    have hp0 : negSoftmaxOverflowState.pids 0 = 0 := rfl
    simp only [execR, tilelangGuardedSoftmaxAlg, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, bind, pure, Option.bind, hp0, decide_eq_true_eq,
      show (0 : Nat) < 2 by decide, ↓reduceIte]
    rw [hfL]
  have hp0 : negSoftmaxOverflowState.pids 0 = 0 := rfl
  have hx0 : readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 0 = 17 := by
    simp [readRowBf16, rdBf16, negSoftmaxOverflowState, readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
  have hx1 : readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 1 = 16 := by
    simp [readRowBf16, rdBf16, negSoftmaxOverflowState, readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
  have hs0 : rdBf16 negSoftmaxOverflowState.mem ⟨"Scale"⟩ 0 = log2e := by
    simp [rdBf16, negSoftmaxOverflowState, readFloat, MemCell.readAs, MemCell.of, FloatDType.toWithBot]
  have hm : tileMax (by decide : 0 < 2) (readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2) = 17 := by
    unfold tileMax TiledLogSumExp.blockMax
    apply le_antisymm
    · refine Finset.sup'_le _ _ fun i _ => ?_
      fin_cases i
      · change readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 0 ≤ 17; rw [hx0]
      · change readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 1 ≤ 17; rw [hx1]; norm_num
    · exact hx0 ▸ Finset.le_sup' (readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2) (Finset.mem_univ (0 : Fin 2))
  have hclamp_in : ∀ x : ℝ, -65504 ≤ x → x ≤ 65504 → fp16ClampModel.round .fp16 x = x := fun x hlo hhi => by
    simp only [fp16ClampModel, min_eq_right hhi, max_eq_right hlo]
  have hexp_eq : ∀ k : Fin 2,
      fp16ClampModel.round .fp16
        (Real.exp ((readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 k -
          tileMax (by decide : 0 < 2) (readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2)) *
          log2e * Real.log 2)) =
      Real.exp ((readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 k -
          tileMax (by decide : 0 < 2) (readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2)) *
          log2e * Real.log 2) := by
    intro k
    rw [hm, exp2_mul_log2e]
    fin_cases k
    · change fp16ClampModel.round .fp16 (Real.exp (readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 0 - 17)) =
        Real.exp (readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 0 - 17)
      rw [hx0, sub_self, Real.exp_zero]
      exact hclamp_in 1 (by norm_num) (by norm_num)
    · change fp16ClampModel.round .fp16 (Real.exp (readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 1 - 17)) =
        Real.exp (readRowBf16 negSoftmaxOverflowState.mem ⟨"X"⟩ 0 2 1 - 17)
      rw [hx1, show (16 : ℝ) - 17 = -1 by norm_num]
      have hpos : (0 : ℝ) < Real.exp (-1) := Real.exp_pos (-1)
      have hlt : Real.exp (-1) < 1 := Real.exp_lt_one_iff.mpr (by norm_num)
      exact hclamp_in (Real.exp (-1)) (by linarith) (by linarith)
  have hmemEq : fT.mem = fL.mem := by
    rw [hfT_mem, hfL_mem, hp0]
    congr 1
    funext j
    simp only [exactFp16WithMaxReal, roundedScaledSoftmaxReal, hs0]
    have hfp32 : ∀ x : ℝ, fp16ClampModel.round .fp32 x = x := fun _ => rfl
    simp only [hfp32, hexp_eq]
  refine ⟨kT, kL, hT_low, hL_low, ?_, ?_, ?_, ?_, ?_⟩
  · exact (tritonProjection.ports _ _ hT_low).1.symm.trans
      ((tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide)).ports _ _ hL_low).1
  · exact (tritonProjection.ports _ _ hT_low).2.symm.trans
      ((tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide)).ports _ _ hL_low).2
  · exact ⟨fT, by simp only [tritonFrontend, tritonSoftmaxFp16Kernel_projects]; exact hfT⟩
  · have had := (tilelangSoftmaxSingleProjection 2 2 (by decide) (by decide) (by decide)).adequate
      _ _ hL_low fp16ClampModel negSoftmaxOverflowState
    rw [hfL_g] at had
    cases hsrc : (tilelangSoftmaxSingleFrontend 2 2).run _ fp16ClampModel negSoftmaxOverflowState with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput]
    dsimp only [kT, kL]
    simp only [hfT, hfL_g, Option.some.injEq, exists_eq_left', hmemEq]

/-! ## Section 7: Axiom and trust-assumption audits -/

#axiomsClean tilelangSoftmax_cta_exact
#axiomsClean tilelangSoftmax_parallel_perm
#axiomsClean tilelangSoftmaxSingleProjection
#axiomsClean softmax_crossFrontend_equiv
#axiomsClean softmax_distCrossFrontend_equiv
#axiomsClean softmax_at_log2e_equals_natural_stable
#axiomsClean neg_softmax_no_norm_not_crossFrontend
#axiomsClean neg_softmax_no_max_fp16_not_crossFrontend
#axiomsClean pos_softmax_with_max_fp16_crossFrontend

/--
info: Trust assumptions used by softmax_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions softmax_crossFrontend_equiv

/--
info: Trust assumptions used by softmax_distCrossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions softmax_distCrossFrontend_equiv

/--
info: Trust assumptions used by softmax_at_log2e_equals_natural_stable:
  none
-/
#guard_msgs in
#print_trust_assumptions softmax_at_log2e_equals_natural_stable

/--
info: Trust assumptions used by neg_softmax_no_norm_not_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_softmax_no_norm_not_crossFrontend

/--
info: Trust assumptions used by neg_softmax_no_max_fp16_not_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_softmax_no_max_fp16_not_crossFrontend

/--
info: Trust assumptions used by pos_softmax_with_max_fp16_crossFrontend:
  none
-/
#guard_msgs in
#print_trust_assumptions pos_softmax_with_max_fp16_crossFrontend

end
end VeriTile.Bench.Equiv.CrossFrontendGemmSoftmax

