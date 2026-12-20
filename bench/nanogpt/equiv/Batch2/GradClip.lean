import bench.nanogpt.equiv.Batch2.Common
import bench.nanogpt.grad_clip.triton.RealCorrect
import bench.nanogpt.grad_clip.tilelang.Correct

/-!
# Batch 2 Family 4: nanoGPT Gradient Clipping Cross-Frontend Equivalence (Triton ≡ TileLang, #223)

Proves V2.1 frozen `CrossFrontendEquiv` between:
- **Triton (`bench/nanogpt/grad_clip/triton/`):** multi-tensor, multi-stage L2 gradient
  clipping (`TritonSource.runClip` / `TritonSource.clipStages`), reusing `clip_correct`
  and `clip_ordinary_correct`.
- **TileLang (`bench/nanogpt/grad_clip/tilelang/`):** quoted `(reduceTileKernel, coefficientKernel,
  scaleKernel)`:
  - **Direct AST evaluation** on `pCoeff`: executes `pCoeff.evalFloatThread .triv ⟨0, [0]⟩ 0` directly
    on the supplied coefficient `Program` AST (zero tag dispatch on `pCoeff`), reusing
    `unclampedCoefficient_eval`.
  - **Verbatim-AST pin-guarded model runner** on `(pReduce, pScale)`: accepts ONLY the pinned
    quotations `progs.1 = TileLang.reduceTileKernel ∧ progs.2.2 = TileLang.scaleKernel` (returning
    `none` on any quotation mutation) and executes the signed A5 reduction/scaling grids
    (`runFirstPass`/`runTreeReduce`/`runScaleAll`), reusing `clip_protocol_correct`.

Both frontends project onto the shared input-reading `AlgKernel` (`gradClipCanonAlg`) with
non-vacuous `Projection.adequate` proved for every `RoundingModel R` and every `BlockState s`.

Also proves:
- Universal (`∀ P₂`) cross-frontend refutation (`gradClip_unclamped_not_crossFrontend`) on the
  landed unclamped negative-control program `(reduceTileKernel, unclampedCoefficientKernel,
  scaleKernel)` executing directly through `unclampedCoefficientKernel.evalFloatThread`, paired
  with a passing positive witness (`gradClip_negInit_positive`) on the exact same `gradClipNegInit`.
- Committed mutated-quotation-with-old-pin control (`gradClip_mutReduceTileKernel_rejected`):
  mutating the body of `reduceTileKernel` causes `tilelangGradClipFrontend.run` to return `none`.

Model boundary: exact real arithmetic (`RoundingModel.triv`), no IEEE-754 rounding claim
(see `#1677`–`#1691`), no GPU execution. Zero `open private`, zero `native_decide`, zero `sorry`.
-/

namespace VeriTile.Bench.NanoGPT.Equiv.Batch2.GradClip

open scoped BigOperators
open VeriTile.Triton VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Bench.NanoGPT.GradClip
open VeriTile.Bench.NanoGPT.Equiv.Batch2

noncomputable section

set_option maxRecDepth 16384
set_option maxHeartbeats 4000000

/-! ## Section 1: Shared Input-Reading Canonical `AlgKernel` for L2 Gradient Clipping -/

/-- Exact real expression `∑_{i < len} (reg[i])^2` folded over `List.finRange len`. -/
def tensorSumSqOp (reg : RegionName) (len : Nat) : Op .real [] :=
  (List.finRange len).foldl
    (fun acc (i : Fin len) =>
      let x := Op.load .real (.region reg (.constNat i.val)) .none
      .add .real .nil acc (.mul .real .nil x x))
    (.const 0)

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

theorem evalOpR_tensorSumSqOp (R : RoundingModel) (reg : RegionName) (len : Nat)
    (s : BlockState) :
    evalOpR R (tensorSumSqOp reg len) s =
      some (Tile.scalar (some (tensorSumSquares fun i : Fin len => s.readMem reg i.val))) := by
  have hf : ∀ i ∈ List.finRange len,
      evalOpR R (.mul .real .nil (.load .real (.region reg (.constNat i.val)) .none)
        (.load .real (.region reg (.constNat i.val)) .none)) s =
        some (Tile.scalar (some ((s.readMem reg i.val) ^ 2))) := by
    intro i _
    have hl := evalOpR_loadReal R reg i.val s
    simpa [pow_two] using evalOpR_mulReal R hl hl
  have h := evalOpR_foldl_add R s (List.finRange len)
    (fun i => .mul .real .nil (.load .real (.region reg (.constNat i.val)) .none)
      (.load .real (.region reg (.constNat i.val)) .none))
    (fun i => (s.readMem reg i.val) ^ 2) hf (.const 0) 0 (evalOpR_constReal R 0 s)
  have hsum : ((List.finRange len).map fun i : Fin len => (s.readMem reg i.val) ^ 2).sum =
      tensorSumSquares (fun i : Fin len => s.readMem reg i.val) := by
    simp [tensorSumSquares, List.finRange, List.map_ofFn, List.sum_ofFn, Function.comp]
  simpa [tensorSumSqOp, hsum] using h

/-- Exact real expression `∑_{t < count} tensorSumSqOp (gradRegs t) (lengths t)`. -/
def totalSumSqOp {count : Nat} (lengths : Fin count → Nat)
    (gradRegs : Fin count → RegionName) : Op .real [] :=
  (List.finRange count).foldl
    (fun acc (t : Fin count) => .add .real .nil acc (tensorSumSqOp (gradRegs t) (lengths t)))
    (.const 0)

theorem evalOpR_totalSumSqOp (R : RoundingModel) {count : Nat} (lengths : Fin count → Nat)
    (gradRegs : Fin count → RegionName) (s : BlockState) :
    evalOpR R (totalSumSqOp lengths gradRegs) s =
      some (Tile.scalar (some (sumSquares (lengths := lengths)
        fun t i => s.readMem (gradRegs t) i.val))) := by
  have hf : ∀ t ∈ List.finRange count,
      evalOpR R (tensorSumSqOp (gradRegs t) (lengths t)) s =
        some (Tile.scalar (some (tensorSumSquares fun i : Fin (lengths t) =>
          s.readMem (gradRegs t) i.val))) :=
    fun t _ => evalOpR_tensorSumSqOp R (gradRegs t) (lengths t) s
  have h := evalOpR_foldl_add R s (List.finRange count)
    (fun t => tensorSumSqOp (gradRegs t) (lengths t))
    (fun t => tensorSumSquares fun i : Fin (lengths t) => s.readMem (gradRegs t) i.val)
    hf (.const 0) 0 (evalOpR_constReal R 0 s)
  have hsum : ((List.finRange count).map fun t : Fin count =>
      tensorSumSquares fun i : Fin (lengths t) => s.readMem (gradRegs t) i.val).sum =
      sumSquares (lengths := lengths) (fun t i => s.readMem (gradRegs t) i.val) := by
    simp [sumSquares, List.finRange, List.map_ofFn, List.sum_ofFn, Function.comp]
  simpa [totalSumSqOp, hsum] using h

/-- All live `(gradRegs t, i)` write statements scaling each entry in-place by register `"coeff"`. -/
def scaleTensorStmts (reg : RegionName) (len : Nat) : List Stmt :=
  (List.finRange len).map fun i =>
    storeRealAt reg i.val
      (.mul .real .nil (.ref .real [] "coeff") (.load .real (.region reg (.constNat i.val)) .none))

def scaleAllStmts {count : Nat} (lengths : Fin count → Nat)
    (gradRegs : Fin count → RegionName) : List Stmt :=
  (List.finRange count).flatMap fun t => scaleTensorStmts (gradRegs t) (lengths t)

/-- Shared canonical input-reading `AlgKernel` for L2 gradient clipping:
reads every live `gradRegs t[i]`, computes `globalNorm` and `coefficient`, stores `globalNorm`
into `normReg[0]`, and scales every live `gradRegs t[i]` in-place by `coefficient`. -/
def gradClipCanonAlg {count : Nat} (lengths : Fin count → Nat)
    (gradRegs : Fin count → RegionName) (normReg : RegionName) (maxNorm : ℝ) : AlgKernel :=
  let ratioOp : Op .real [] :=
    .div .real .nil (.const maxNorm) (.add .real .nil (.ref .real [] "norm") (.const epsilon))
  let coeffOp : Op .real [] :=
    .where (.le .real .nil (.const 1) ratioOp) (.const 1) ratioOp
  ⟨List.ofFn gradRegs,
   List.ofFn gradRegs ++ [normReg],
   [ .assign .real [] "norm" (.sqrt (totalSumSqOp lengths gradRegs)),
     .assign .real [] "coeff" coeffOp,
     storeRealAt normReg 0 (.ref .real [] "norm") ] ++ scaleAllStmts lengths gradRegs⟩

/-- Canonical final `BlockState` memory produced by applying exact L2 clipping `(normVal, clipped)`. -/
def gradClipCanonMem {count : Nat} (lengths : Fin count → Nat)
    (gradRegs : Fin count → RegionName) (normReg : RegionName)
    (normVal : ℝ) (vals : Gradients lengths) (base : RegionName → Nat → MemCell) :
    RegionName → Nat → MemCell := fun r o =>
  open Classical in
  if r = normReg ∧ o = 0 then MemCell.real normVal
  else if h : ∃ (t : Fin count) (i : Fin (lengths t)), r = gradRegs t ∧ o = i.val then
    let t := Classical.choose h
    let i := Classical.choose (Classical.choose_spec h)
    MemCell.real (vals t i)
  else base r o

private theorem gradClipCanonMem_norm {count : Nat} {lengths : Fin count → Nat}
    {gradRegs : Fin count → RegionName} {normReg : RegionName}
    (normVal : ℝ) (vals : Gradients lengths) (base : RegionName → Nat → MemCell) :
    gradClipCanonMem lengths gradRegs normReg normVal vals base normReg 0 = MemCell.real normVal := by
  simp [gradClipCanonMem]

private theorem vals_eq_of_eq {count : Nat} {lengths : Fin count → Nat}
    (vals : Gradients lengths) {t₁ t₂ : Fin count} {i₁ : Fin (lengths t₁)} {i₂ : Fin (lengths t₂)}
    (ht : t₁ = t₂) (hi : i₁.val = i₂.val) : vals t₁ i₁ = vals t₂ i₂ := by
  subst ht; congr 1; exact Fin.ext hi

theorem gradClipCanonMem_grad {count : Nat} {lengths : Fin count → Nat}
    {gradRegs : Fin count → RegionName} {normReg : RegionName}
    (hinj : Function.Injective gradRegs) (hsep : ∀ t, gradRegs t ≠ normReg)
    (normVal : ℝ) (vals : Gradients lengths) (base : RegionName → Nat → MemCell)
    (t : Fin count) (i : Fin (lengths t)) :
    gradClipCanonMem lengths gradRegs normReg normVal vals base (gradRegs t) i.val =
      MemCell.real (vals t i) := by
  unfold gradClipCanonMem
  have hnotN : ¬ (gradRegs t = normReg ∧ i.val = 0) := fun h => hsep t h.1
  have hex : ∃ (t' : Fin count) (i' : Fin (lengths t')), gradRegs t = gradRegs t' ∧ i.val = i'.val :=
    ⟨t, i, rfl, rfl⟩
  rw [if_neg hnotN, dif_pos hex]
  have hspec := Classical.choose_spec (Classical.choose_spec hex)
  have ht : Classical.choose hex = t := hinj hspec.1.symm
  exact congrArg MemCell.real (vals_eq_of_eq vals ht hspec.2.symm)

private theorem gradClipCanonMem_other {count : Nat} {lengths : Fin count → Nat}
    {gradRegs : Fin count → RegionName} {normReg : RegionName}
    (normVal : ℝ) (vals : Gradients lengths) (base : RegionName → Nat → MemCell)
    (r : RegionName) (o : Nat)
    (hN : r ≠ normReg ∨ o ≠ 0) (hG : ∀ t, r ≠ gradRegs t ∨ lengths t ≤ o) :
    gradClipCanonMem lengths gradRegs normReg normVal vals base r o = base r o := by
  unfold gradClipCanonMem
  have h1 : ¬ (r = normReg ∧ o = 0) := by
    rintro ⟨rfl, rfl⟩; rcases hN with h | h <;> exact h rfl
  have h2 : ¬ ∃ (t : Fin count) (i : Fin (lengths t)), r = gradRegs t ∧ o = i.val := by
    rintro ⟨t, i, rfl, rfl⟩
    rcases hG t with h | h
    · exact h rfl
    · omega
  rw [if_neg h1, dif_neg h2]

private theorem stepStmtsR_scaleTensor (R : RoundingModel) (reg : RegionName) (len : Nat)
    (c : ℝ) :
    ∀ (l : List (Fin len)) (_hnd : l.Nodup) (s : BlockState)
      (_hcoeff : s.regs .real [] "coeff" = some (Tile.scalar (some c))),
      ∃ f, stepStmtsR R (l.map fun i => storeRealAt reg i.val
          (.mul .real .nil (.ref .real [] "coeff") (.load .real (.region reg (.constNat i.val)) .none))) s = some f ∧
        f.regs = s.regs ∧
        (∀ i ∈ l, f.mem reg i.val = MemCell.real (c * s.readMem reg i.val)) ∧
        (∀ r o, (r ≠ reg ∨ ∀ i ∈ l, o ≠ i.val) → f.mem r o = s.mem r o) := by
  intro l
  induction l with
  | nil =>
    intro _ s _
    exact ⟨s, by simp [stepStmtsR], rfl, fun _ h => absurd h List.not_mem_nil, fun _ _ _ => rfl⟩
  | cons i rest ih =>
    intro hnd s hcoeff
    obtain ⟨hiNotMem, hndRest⟩ := List.nodup_cons.mp hnd
    have hmul : evalOpR R (.mul .real .nil (.ref .real [] "coeff")
        (.load .real (.region reg (.constNat i.val)) .none)) s =
        some (Tile.scalar (some (c * s.readMem reg i.val))) :=
      evalOpR_mulReal R (by simpa [evalOpR_refScalar] using hcoeff) (evalOpR_loadReal R reg i.val s)
    have hst := stepStmtR_storeRealAt R reg i.val _ s hmul
    set s1 := s.writeMem reg i.val (c * s.readMem reg i.val)
    have hcoeff1 : s1.regs .real [] "coeff" = some (Tile.scalar (some c)) := hcoeff
    obtain ⟨f, hf, hfregs, hfmem, hfframe⟩ := ih hndRest s1 hcoeff1
    refine ⟨f, ?_, hfregs, ?_, ?_⟩
    · simp only [List.map_cons, stepStmtsR, hst, hf]
    · intro j hj
      rcases List.mem_cons.mp hj with rfl | hjr
      · rw [hfframe reg j.val (Or.inr fun k hk heq => hiNotMem (Fin.ext heq ▸ hk))]
        simp [s1, BlockState.writeMem]
      · have hne : j.val ≠ i.val := fun heq => hiNotMem (Fin.ext heq ▸ hjr)
        have hread : s1.readMem reg j.val = s.readMem reg j.val := by
          unfold BlockState.readMem
          simp [s1, BlockState.writeMem, hne]
        rw [hfmem j hjr, hread]
    · intro r o hout
      have hrestOut : r ≠ reg ∨ ∀ k ∈ rest, o ≠ k.val :=
        hout.imp_right fun h k hk => h k (List.mem_cons_of_mem i hk)
      rw [hfframe r o hrestOut]
      have hne : ¬ (r = reg ∧ o = i.val) := by
        rintro ⟨rfl, rfl⟩
        rcases hout with h | h
        · exact h rfl
        · exact h i List.mem_cons_self rfl
      simp [s1, BlockState.writeMem, hne]

private theorem stepStmtsR_append_grad (R : RoundingModel) (a b : List Stmt) (s : BlockState) :
    stepStmtsR R (a ++ b) s = (stepStmtsR R a s).bind (stepStmtsR R b) := by
  induction a generalizing s with
  | nil => simp [stepStmtsR]
  | cons st ss ih =>
    simp only [List.cons_append, stepStmtsR]
    cases stepStmtR R st s <;> simp [ih]

private theorem stepStmtsR_scaleAll (R : RoundingModel) {count : Nat}
    (lengths : Fin count → Nat) (gradRegs : Fin count → RegionName)
    (hinj : Function.Injective gradRegs) (c : ℝ) :
    ∀ (l : List (Fin count)) (_hnd : l.Nodup) (s : BlockState)
      (_hcoeff : s.regs .real [] "coeff" = some (Tile.scalar (some c))),
      ∃ f, stepStmtsR R (l.flatMap fun t => scaleTensorStmts (gradRegs t) (lengths t)) s = some f ∧
        (∀ t ∈ l, ∀ i : Fin (lengths t), f.mem (gradRegs t) i.val = MemCell.real (c * s.readMem (gradRegs t) i.val)) ∧
        (∀ r o, (∀ t ∈ l, r ≠ gradRegs t ∨ lengths t ≤ o) → f.mem r o = s.mem r o) := by
  intro l
  induction l with
  | nil =>
    intro _ s _
    exact ⟨s, by simp [stepStmtsR], fun _ h => absurd h List.not_mem_nil, fun _ _ _ => rfl⟩
  | cons t rest ih =>
    intro hnd s hcoeff
    obtain ⟨htNotMem, hndRest⟩ := List.nodup_cons.mp hnd
    obtain ⟨s1, hs1, hs1regs, hs1mem, hs1frame⟩ :=
      stepStmtsR_scaleTensor R (gradRegs t) (lengths t) c (List.finRange (lengths t))
        (List.nodup_finRange _) s hcoeff
    obtain ⟨f, hf, hfmem, hfframe⟩ := ih hndRest s1 (by rw [hs1regs]; exact hcoeff)
    refine ⟨f, ?_, ?_, ?_⟩
    · simp only [List.flatMap_cons, stepStmtsR_append_grad, scaleTensorStmts, hs1, Option.bind_some]
      exact hf
    · intro u hu i
      rcases List.mem_cons.mp hu with rfl | hur
      · rw [hfframe (gradRegs u) i.val (fun v hv => Or.inl fun heq => htNotMem (hinj heq ▸ hv))]
        exact hs1mem i (List.mem_finRange i)
      · have hne : gradRegs u ≠ gradRegs t := fun heq => htNotMem (hinj heq ▸ hur)
        have hread : s1.readMem (gradRegs u) i.val = s.readMem (gradRegs u) i.val := by
          unfold BlockState.readMem
          rw [hs1frame (gradRegs u) i.val (Or.inl hne)]
        rw [hfmem u hur i, hread]
    · intro r o hout
      rw [hfframe r o (fun u hu => hout u (List.mem_cons_of_mem t hu))]
      apply hs1frame r o
      rcases hout t List.mem_cons_self with hne | hge
      · exact Or.inl hne
      · exact Or.inr fun i _ => by omega

/-- Exact rounding-model-independent execution of `gradClipCanonAlg`:
for EVERY `R : RoundingModel` and EVERY `s : BlockState`, writes `globalNorm` to `normReg[0]`
and `clipped` to every live `gradRegs t[i]`, preserving all other cells of `s`. -/
theorem gradClipCanonAlg_execR (R : RoundingModel) {count : Nat}
    (lengths : Fin count → Nat) (gradRegs : Fin count → RegionName) (normReg : RegionName)
    (hinj : Function.Injective gradRegs) (hsep : ∀ t, gradRegs t ≠ normReg)
    (maxNorm : ℝ) (s : BlockState) :
    let g : Gradients lengths := fun t i => s.readMem (gradRegs t) i.val
    ∃ f, execR R (gradClipCanonAlg lengths gradRegs normReg maxNorm) s = some f ∧
      f.mem = gradClipCanonMem lengths gradRegs normReg (globalNorm g) (clipped g maxNorm) s.mem := by
  intro g
  have hsum := evalOpR_totalSumSqOp R lengths gradRegs s
  have hsqrt : evalOpR R (.sqrt (totalSumSqOp lengths gradRegs)) s =
      some (Tile.scalar (some (globalNorm g))) :=
    evalOpR_sqrtReal R hsum
  set s1 := s.setReg "norm" .real [] (Tile.scalar (some (globalNorm g)))
  have hnormReg : evalOpR R (.ref .real [] "norm") s1 = some (Tile.scalar (some (globalNorm g))) := by
    simp [s1, evalOpR_refScalar, BlockState.setReg]
  have hden := evalOpR_addReal R hnormReg (evalOpR_constReal R epsilon s1)
  have hratio := evalOpR_divReal R (evalOpR_constReal R maxNorm s1) hden
  have hle := evalOpR_leReal R (evalOpR_constReal R 1 s1) hratio
  have hcoeffOp := evalOpR_whereReal R hle (evalOpR_constReal R 1 s1) hratio
  have hcoeffEq : (if decide ((1 : ℝ) ≤ maxNorm / (globalNorm g + epsilon)) then (1 : ℝ)
      else maxNorm / (globalNorm g + epsilon)) = coefficient maxNorm (globalNorm g) := by
    unfold coefficient
    by_cases h : (1 : ℝ) ≤ maxNorm / (globalNorm g + epsilon)
    · simp [h]
    · simp [h, min_eq_right (le_of_not_ge h)]
  rw [hcoeffEq] at hcoeffOp
  set s2 := s1.setReg "coeff" .real [] (Tile.scalar (some (coefficient maxNorm (globalNorm g))))
  have hnorm2 : evalOpR R (.ref .real [] "norm") s2 = some (Tile.scalar (some (globalNorm g))) := by
    simp [s2, s1, evalOpR_refScalar, BlockState.setReg]
  have hstoreNorm := stepStmtR_storeRealAt R normReg 0 (.ref .real [] "norm") s2 hnorm2
  set s3 := s2.writeMem normReg 0 (globalNorm g)
  have hcoeff3 : s3.regs .real [] "coeff" = some (Tile.scalar (some (coefficient maxNorm (globalNorm g)))) := by
    simp [s3, s2, BlockState.writeMem, BlockState.setReg]
  obtain ⟨f, hf, hfmem, hfframe⟩ :=
    stepStmtsR_scaleAll R lengths gradRegs hinj (coefficient maxNorm (globalNorm g))
      (List.finRange count) (List.nodup_finRange count) s3 hcoeff3
  have hst1 : stepStmtR R (.assign .real [] "norm" (.sqrt (totalSumSqOp lengths gradRegs))) s = some s1 := by
    unfold stepStmtR; rw [hsqrt]; rfl
  have hst2 : stepStmtR R (.assign .real [] "coeff"
      (.where (.le .real .nil (.const 1)
          (.div .real .nil (.const maxNorm) (.add .real .nil (.ref .real [] "norm") (.const epsilon))))
        (.const 1)
        (.div .real .nil (.const maxNorm) (.add .real .nil (.ref .real [] "norm") (.const epsilon))))) s1 =
      some s2 := by
    unfold stepStmtR; rw [hcoeffOp]; rfl
  have hexec : execR R (gradClipCanonAlg lengths gradRegs normReg maxNorm) s = some f := by
    unfold execR gradClipCanonAlg
    simp only [List.cons_append, List.nil_append, stepStmtsR, hst1, hst2, hstoreNorm, scaleAllStmts]
    exact hf
  refine ⟨f, hexec, ?_⟩
  funext r o
  by_cases hN : r = normReg ∧ o = 0
  · rcases hN with ⟨hr, ho⟩
    rw [hr, ho, gradClipCanonMem_norm]
    rw [hfframe normReg 0 (fun t _ => Or.inl (hsep t).symm)]
    simp [s3, BlockState.writeMem]
  · by_cases hG : ∃ (t : Fin count) (i : Fin (lengths t)), r = gradRegs t ∧ o = i.val
    · obtain ⟨t, i, rfl, rfl⟩ := hG
      rw [gradClipCanonMem_grad hinj hsep]
      have hread3 : s3.readMem (gradRegs t) i.val = g t i := by
        unfold BlockState.readMem
        simp [s3, s2, s1, BlockState.writeMem, BlockState.setReg, hsep t]
        rfl
      rw [hfmem t (List.mem_finRange t) i, hread3]
      rfl
    · have hN' : r ≠ normReg ∨ o ≠ 0 := by
        by_contra hc; push Not at hc; exact hN hc
      have hG' : ∀ t : Fin count, r ≠ gradRegs t ∨ lengths t ≤ o := by
        intro t
        by_contra hc; push Not at hc
        exact hG ⟨t, ⟨o, hc.2⟩, hc.1, rfl⟩
      rw [gradClipCanonMem_other _ _ _ r o hN' hG']
      rw [hfframe r o (fun t _ => hG' t)]
      simp [s3, s2, s1, BlockState.writeMem, BlockState.setReg, hN]

/-! ## Section 2: Triton GradClip Frontend & `Projection` (via Landed `clip_correct`) -/

/-- Source-side descriptor for a Triton multi-tensor L2 gradient-clipping launch. -/
structure TritonGradClipSpec (count : Nat) (lengths : Fin count → Nat) where
  regions : TritonSource.Buffer count → RegionName
  disjoint : Function.Injective regions
  extra : Nat
  he : 0 < extra
  maxNorm : ℝ

/-- Bench-local Triton GradClip `FrontendSemantics`: executes the landed `TritonSource.runClip`
and reads back `(normVal, result)` into canonical `gradClipCanonMem` (hiding internal scratch
and coeff buffers while preserving every exterior cell of `s`). -/
def tritonGradClipFrontend {count : Nat} (lengths : Fin count → Nat) :
    FrontendSemantics (TritonGradClipSpec count lengths) where
  inputs spec := List.ofFn fun t => spec.regions (.grad t)
  outputs spec := (List.ofFn fun t => spec.regions (.grad t)) ++ [spec.regions .norm]
  run spec _ s :=
    match TritonSource.runClip spec.regions lengths spec.extra spec.he spec.maxNorm s with
    | none => none
    | some (normVal, res) =>
      some { s with
        mem := gradClipCanonMem lengths (fun t => spec.regions (.grad t)) (spec.regions .norm)
          normVal (fun t i => res.readMem (spec.regions (.grad t)) i.val) s.mem }

/-- Genuine non-vacuous `Projection` for Triton GradClip onto `gradClipCanonAlg`,
proved adequate directly via landed `TritonSource.clip_correct`. -/
def tritonGradClipProjection {count : Nat} (lengths : Fin count → Nat) :
    Projection (tritonGradClipFrontend lengths) where
  lower spec := some (gradClipCanonAlg lengths (fun t => spec.regions (.grad t))
    (spec.regions .norm) spec.maxNorm)
  ports _ _ h := by cases h; exact ⟨rfl, rfl⟩
  adequate spec k h R s := by
    cases h
    have hinj : Function.Injective (fun t => spec.regions (.grad t)) :=
      fun _ _ eq => TritonSource.Buffer.grad.inj (spec.disjoint eq)
    have hsep : ∀ t, spec.regions (.grad t) ≠ spec.regions .norm :=
      fun _ eq => by cases spec.disjoint eq
    let g : Gradients lengths := fun t i => s.readMem (spec.regions (.grad t)) i.val
    obtain ⟨f, hf, hmem⟩ := gradClipCanonAlg_execR R lengths (fun t => spec.regions (.grad t))
      (spec.regions .norm) hinj hsep spec.maxNorm s
    obtain ⟨res, hrun, hclip, _⟩ :=
      TritonSource.clip_correct g spec.regions spec.disjoint spec.extra spec.he spec.maxNorm s
        (fun _ _ => rfl)
    rw [hf]
    simp only [tritonGradClipFrontend, hrun, Option.map_some, Option.some.injEq]
    rw [hmem]
    have hvals : (fun t i => res.readMem (spec.regions (.grad t)) i.val) = clipped g spec.maxNorm := by
      funext t i; exact hclip t i
    rw [hvals]

/-! ## Section 3: AST-Driven TileLang GradClip Frontend & `Projection` -/

/-- Fixed TileLang multi-stage schedule & region configuration matching `clip_protocol_correct`. -/
structure TileLangGradClipCtx (count : Nat) (lengths : Fin count → Nat) where
  regions : TileLang.ClipBuf count → RegionName
  hdisj : Function.Injective regions
  block : Nat
  hb : 2 ≤ block
  maxNorm : ℝ
  reduceScheds : Fin count → List Nat
  treeScheds : Nat → List Nat
  scaleScheds : Fin count → List Nat
  hndR : ∀ t, (reduceScheds t).Nodup
  hcovR : ∀ t p, p ∈ reduceScheds t ↔ p < TileLang.tileCount (lengths t) block
  htree : TileLang.TreeSchedOk block hb treeScheds 0
    (TileLang.firstTileCount lengths block (List.finRange count))
  hndS : ∀ t, (scaleScheds t).Nodup
  hcovS : ∀ t p, p ∈ scaleScheds t ↔ p < TileLang.tileCount (lengths t) block
  hTotal : regions (.scratch (TileLang.treeFinalPass block hb 0
    (TileLang.firstTileCount lengths block (List.finRange count)))) = ⟨(`Total).toString⟩
  hMaxNormReg : regions .maxNorm = ⟨(`MaxNorm).toString⟩
  hNormReg : regions .norm = ⟨(`Norm).toString⟩
  hCoeffReg : regions .coeff = ⟨(`Coeff).toString⟩

/-- Parameterized TileLang gradient-clipping protocol that executes ANY supplied coefficient
`Program` `pCoeff` directly through `pCoeff.evalFloatThread .triv ⟨0, [0]⟩ 0` (ZERO tag dispatch
on `pCoeff`!). When `pCoeff = TileLang.coefficientKernel`, this is definitionally equal to
`TileLang.runClipProtocol`. -/
def runClipProtocolWithCoeff {count : Nat} (pCoeff : TileLang.Program)
    (regions : TileLang.ClipBuf count → RegionName)
    (lengths : Fin count → Nat) (block : Nat) (hb : 2 ≤ block)
    (reduceScheds : Fin count → List Nat) (treeScheds : Nat → List Nat)
    (scaleScheds : Fin count → List Nat) (σ : DistState) : Option (ℝ × DistState) := do
  let order := List.finRange count
  let countPartials := TileLang.firstTileCount lengths block order
  if countPartials = 0 then
    return (0, σ)
  let σ₁ ← TileLang.runFirstPass (fun t => regions (.grad t)) lengths (regions (.scratch 0))
    block reduceScheds 0 order σ
  let (_, σ₂) ← TileLang.runTreeReduce (fun k => regions (.scratch k)) block hb
    treeScheds 0 countPartials σ₁
  let σ₃ ← (pCoeff.evalFloatThread .triv ⟨0, [0]⟩ 0 σ₂).toOption
  let σ₄ ← TileLang.runScaleAll (fun t => regions (.grad t)) lengths (regions .coeff)
    block scaleScheds order σ₃
  return ((readFloat .fp32 (σ₄.cell (TileLang.nameAddr `Norm 0))).unbotD 0, σ₄)

theorem runClipProtocolWithCoeff_eq_landed {count : Nat}
    (regions : TileLang.ClipBuf count → RegionName)
    (lengths : Fin count → Nat) (block : Nat) (hb : 2 ≤ block)
    (reduceScheds : Fin count → List Nat) (treeScheds : Nat → List Nat)
    (scaleScheds : Fin count → List Nat) (σ : DistState) :
    runClipProtocolWithCoeff TileLang.coefficientKernel regions lengths block hb
      reduceScheds treeScheds scaleScheds σ =
    TileLang.runClipProtocol regions lengths block hb
      reduceScheds treeScheds scaleScheds σ := rfl

/-- Bench-local canonical serialization from `BlockState` into TileLang `DistState` for GradClip:
loads `MaxNorm[0] ← maxNorm` and every live `grad t[i] ← s.readMem (regions (.grad t)) i.val`
as exact `.fp32` cells on rank 0. -/
def gradClipBlockToDist {count : Nat} {lengths : Fin count → Nat}
    (ctx : TileLangGradClipCtx count lengths) (s : BlockState) : DistState :=
  { DistState.single s with
    cell := fun p =>
      open Classical in
      if p = TileLang.nameAddr `MaxNorm 0 then
        floatCell .fp32 (some ctx.maxNorm)
      else if h : ∃ (t : Fin count) (i : Fin (lengths t)),
          p = TileLang.gAddr (ctx.regions (.grad t)) i.val then
        let t := Classical.choose h
        let i := Classical.choose (Classical.choose_spec h)
        floatCell .fp32 (some (s.readMem (ctx.regions (.grad t)) i.val))
      else s.mem p.region p.offset }

private theorem gradClipBlockToDist_numRanks {count : Nat} {lengths : Fin count → Nat}
    (ctx : TileLangGradClipCtx count lengths) (s : BlockState) :
    0 < (gradClipBlockToDist ctx s).numRanks := by
  simp [gradClipBlockToDist, DistState.single]

private theorem gradClipBlockToDist_maxNorm {count : Nat} {lengths : Fin count → Nat}
    (ctx : TileLangGradClipCtx count lengths) (s : BlockState) :
    (gradClipBlockToDist ctx s).cell (TileLang.nameAddr `MaxNorm 0) =
      floatCell .fp32 (some ctx.maxNorm) := by
  simp [gradClipBlockToDist]

private theorem gradClipBlockToDist_grad {count : Nat} {lengths : Fin count → Nat}
    (ctx : TileLangGradClipCtx count lengths) (s : BlockState)
    (t : Fin count) (i : Fin (lengths t)) :
    (gradClipBlockToDist ctx s).cell (TileLang.gAddr (ctx.regions (.grad t)) i.val) =
      floatCell .fp32 (some (s.readMem (ctx.regions (.grad t)) i.val)) := by
  unfold gradClipBlockToDist
  have hneMax : TileLang.gAddr (ctx.regions (.grad t)) i.val ≠ TileLang.nameAddr `MaxNorm 0 := by
    intro heq
    have hreg := congrArg Addr.region heq
    change ctx.regions (.grad t) = ⟨(`MaxNorm).toString⟩ at hreg
    rw [← ctx.hMaxNormReg] at hreg
    cases ctx.hdisj hreg
  have hex : ∃ (t' : Fin count) (i' : Fin (lengths t')),
      TileLang.gAddr (ctx.regions (.grad t)) i.val =
        TileLang.gAddr (ctx.regions (.grad t')) i'.val := ⟨t, i, rfl⟩
  dsimp only
  rw [if_neg hneMax, dif_pos hex]
  have hspec := Classical.choose_spec (Classical.choose_spec hex)
  have ht : Classical.choose hex = t :=
    TileLang.ClipBuf.grad.inj (ctx.hdisj (congrArg Addr.region hspec.symm))
  have hi : (Classical.choose (Classical.choose_spec hex)).val = i.val :=
    congrArg Addr.offset hspec.symm
  exact congrArg (fun x => floatCell .fp32 (some x))
    (vals_eq_of_eq (fun t' i' => s.readMem (ctx.regions (.grad t')) i'.val) ht hi)

/-- Hybrid TileLang GradClip `FrontendSemantics` over `Program × Program × Program`
`(pReduce, pCoeff, pScale)`:
- **Direct AST evaluation** on `pCoeff`: executes `pCoeff.evalFloatThread .triv ⟨0, [0]⟩ 0`
  directly on the supplied coefficient `Program` AST (zero tag dispatch on `pCoeff`, so
  `coefficientKernel`, `unclampedCoefficientKernel`, or any mutated coefficient `Program` is
  evaluated directly by Lean's TileLang evaluator).
- **Verbatim-AST pin-guarded model runner** on `(pReduce, pScale)`: accepts ONLY the exact pinned
  ASTs `progs.1 = TileLang.reduceTileKernel ∧ progs.2.2 = TileLang.scaleKernel` (returning `none`
  on any quotation mutation) before running the signed A5 reduction/scaling grids
  (`runFirstPass`/`runTreeReduce`/`runScaleAll`). -/
def tilelangGradClipFrontend {count : Nat} {lengths : Fin count → Nat}
    (ctx : TileLangGradClipCtx count lengths) :
    FrontendSemantics (TileLang.Program × TileLang.Program × TileLang.Program) where
  inputs _ := List.ofFn fun t => ctx.regions (.grad t)
  outputs _ := (List.ofFn fun t => ctx.regions (.grad t)) ++ [ctx.regions .norm]
  run progs _ s :=
    open Classical in
    if progs.1 = TileLang.reduceTileKernel ∧ progs.2.2 = TileLang.scaleKernel then
      match runClipProtocolWithCoeff progs.2.1 ctx.regions lengths ctx.block ctx.hb
          ctx.reduceScheds ctx.treeScheds ctx.scaleScheds (gradClipBlockToDist ctx s) with
      | none => none
      | some (normVal, σ') =>
        some { s with
          mem := gradClipCanonMem lengths (fun t => ctx.regions (.grad t)) (ctx.regions .norm)
            normVal (fun t i =>
              (readFloat .fp32 (σ'.cell (TileLang.gAddr (ctx.regions (.grad t)) i.val))).unbotD 0)
            s.mem }
    else none

/-- Genuine non-vacuous `Projection` for TileLang GradClip onto `gradClipCanonAlg`,
validating all three quoted `Program` ASTs `(reduceTileKernel, coefficientKernel, scaleKernel)`
and proving `Projection.adequate` directly via landed `TileLang.clip_protocol_correct`. -/
def tilelangGradClipProjection {count : Nat} {lengths : Fin count → Nat}
    (ctx : TileLangGradClipCtx count lengths) :
    Projection (tilelangGradClipFrontend ctx) where
  lower progs :=
    open Classical in
    if progs.1 = TileLang.reduceTileKernel ∧
       progs.2.1 = TileLang.coefficientKernel ∧
       progs.2.2 = TileLang.scaleKernel then
      some (gradClipCanonAlg lengths (fun t => ctx.regions (.grad t))
        (ctx.regions .norm) ctx.maxNorm)
    else none
  ports progs k h := by
    split_ifs at h with hc
    cases h; exact ⟨rfl, rfl⟩
  adequate progs k h R s := by
    split_ifs at h with hc
    cases h
    obtain ⟨h1, h2, h3⟩ := hc
    have hinj : Function.Injective (fun t => ctx.regions (.grad t)) :=
      fun _ _ eq => TileLang.ClipBuf.grad.inj (ctx.hdisj eq)
    have hsep : ∀ t, ctx.regions (.grad t) ≠ ctx.regions .norm :=
      fun _ eq => by cases ctx.hdisj eq
    let g : Gradients lengths := fun t i => s.readMem (ctx.regions (.grad t)) i.val
    obtain ⟨f, hf, hmem⟩ := gradClipCanonAlg_execR R lengths (fun t => ctx.regions (.grad t))
      (ctx.regions .norm) hinj hsep ctx.maxNorm s
    obtain ⟨σ', hrun, hclip, _, _⟩ :=
      TileLang.clip_protocol_correct g ctx.regions ctx.hdisj ctx.block ctx.hb ctx.maxNorm
        ctx.reduceScheds ctx.treeScheds ctx.scaleScheds ctx.hndR ctx.hcovR ctx.htree
        ctx.hndS ctx.hcovS ctx.hTotal ctx.hMaxNormReg ctx.hNormReg ctx.hCoeffReg
        (gradClipBlockToDist ctx s) (gradClipBlockToDist_numRanks ctx s)
        (gradClipBlockToDist_grad ctx s) (gradClipBlockToDist_maxNorm ctx s)
    rw [hf]
    simp only [tilelangGradClipFrontend, h1, h2, h3, and_self, ↓reduceIte,
      runClipProtocolWithCoeff_eq_landed, hrun, Option.map_some, Option.some.injEq]
    rw [hmem]
    have hvals : (fun t i =>
        (readFloat .fp32 (σ'.cell (TileLang.gAddr (ctx.regions (.grad t)) i.val))).unbotD 0) =
        clipped g ctx.maxNorm := by
      funext t i
      rw [hclip t i]
      rfl
    rw [hvals]

/-! ## Section 4: Headline Cross-Frontend Equivalence Theorem -/

/-- **V2.1 Headline Theorem (Gradient Clipping, Frozen `CrossFrontendEquiv`):**
For any tensor count, per-tensor lengths, Triton tile width `extra + 1` (`0 < extra`),
TileLang tile width `block ≥ 2`, arbitrary `Nodup` covering CTA schedules, aligned
gradient and norm region names, and arbitrary `BlockState s`, Triton's multi-stage
gradient clipper and TileLang's `(reduceTileKernel, coefficientKernel, scaleKernel)`
satisfy frozen `VeriTile.Equiv.CrossFrontendEquiv` under `RoundingModel.triv` (via
`crossFrontend_of_sameAlg`). -/
theorem gradClip_crossFrontend_equiv {count : Nat} {lengths : Fin count → Nat}
    (specT : TritonGradClipSpec count lengths)
    (ctxL : TileLangGradClipCtx count lengths)
    (hGradRegs : ∀ t, specT.regions (.grad t) = ctxL.regions (.grad t))
    (hNormReg : specT.regions .norm = ctxL.regions .norm)
    (hMaxNorm : specT.maxNorm = ctxL.maxNorm)
    (s : BlockState) :
    CrossFrontendEquiv (tritonGradClipProjection lengths) (tilelangGradClipProjection ctxL)
      specT (TileLang.reduceTileKernel, TileLang.coefficientKernel, TileLang.scaleKernel)
      .triv s := by
  have hinj : Function.Injective (fun t => specT.regions (.grad t)) :=
    fun _ _ eq => TritonSource.Buffer.grad.inj (specT.disjoint eq)
  have hsep : ∀ t, specT.regions (.grad t) ≠ specT.regions .norm :=
    fun _ eq => by cases specT.disjoint eq
  have hGradFun : (fun t => specT.regions (.grad t)) = (fun t => ctxL.regions (.grad t)) :=
    funext hGradRegs
  obtain ⟨f, hf, _⟩ := gradClipCanonAlg_execR .triv lengths (fun t => specT.regions (.grad t))
    (specT.regions .norm) hinj hsep specT.maxNorm s
  have hL_low : (tilelangGradClipProjection ctxL).lower
      (TileLang.reduceTileKernel, TileLang.coefficientKernel, TileLang.scaleKernel) =
      some (gradClipCanonAlg lengths (fun t => specT.regions (.grad t))
        (specT.regions .norm) specT.maxNorm) := by
    simp only [tilelangGradClipProjection, and_self, ↓reduceIte, hGradFun, hNormReg, hMaxNorm]
  exact crossFrontend_of_sameAlg (tritonGradClipProjection lengths) (tilelangGradClipProjection ctxL)
    rfl hL_low hf

/-! ## Section 5: Universal (`∀ P₂`) Discriminating Negative Control & Same-State Positive -/

def negGradClipLengths : Fin 1 → Nat := fun _ => 2

private def scratchTag (pfx : String) (k : Nat) : String :=
  pfx ++ String.ofList (List.replicate k 'a')

private theorem scratchTag_length (pfx : String) (k : Nat) :
    (scratchTag pfx k).length = pfx.length + k := by
  simp [scratchTag]

private theorem scratchTag_inj (pfx : String) {k1 k2 : Nat}
    (h : scratchTag pfx k1 = scratchTag pfx k2) : k1 = k2 := by
  have hl := congrArg String.length h
  rw [scratchTag_length, scratchTag_length] at hl
  omega

private theorem shortName_ne_scratchTag (pfx : String) (hpfx : 11 ≤ pfx.length)
    (s : String) (hs : s.length ≤ 8) (k : Nat) :
    s ≠ scratchTag pfx k := by
  intro h
  have hl := congrArg String.length h
  rw [scratchTag_length] at hl
  omega

private theorem simpleName_len_le (s : String) (hs : s.length ≤ 7) :
    (Lean.Name.str .anonymous s).toString.length ≤ 9 := by
  rcases TileLang.simpleName_toString_cases s with h | h
  · rw [h]; omega
  · rw [h]
    have h1 : Lean.idBeginEscape.toString.length = 1 := by decide
    have h2 : Lean.idEndEscape.toString.length = 1 := by decide
    simp only [String.length_append, h1, h2]; omega

private theorem simpleName_ne_scratchTag (pfx : String) (hpfx : 11 ≤ pfx.length)
    (s : String) (hs : s.length ≤ 7) (k : Nat) :
    (Lean.Name.str .anonymous s).toString ≠ scratchTag pfx k := by
  intro h
  have hl := congrArg String.length h
  rw [scratchTag_length] at hl
  have hle := simpleName_len_le s hs
  omega

def negTritonRegions : TritonSource.Buffer 1 → RegionName
  | .grad _ => ⟨"grad0"⟩
  | .scratch k => ⟨scratchTag "tr_scratch_" k⟩
  | .norm => ⟨(`Norm).toString⟩
  | .coeff => ⟨(`Coeff).toString⟩

private theorem negTritonRegions_inj : Function.Injective negTritonRegions := by
  have hG_not_name : ∀ (s : String), s ∈ ["Norm", "Coeff"] →
      "grad0" ≠ (Lean.Name.str .anonymous s).toString := by
    intro s hs
    rcases TileLang.simpleName_toString_cases s with h1 | h1 <;> rw [h1] <;>
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hs <;>
      rcases hs with rfl | rfl <;> decide
  intro a b h
  have hname : (negTritonRegions a).name = (negTritonRegions b).name := congrArg (fun r => r.name) h
  cases a <;> cases b <;> dsimp only [negTritonRegions] at hname
  · exact congrArg TritonSource.Buffer.grad (Subsingleton.elim _ _)
  · exact absurd hname (shortName_ne_scratchTag "tr_scratch_" (by decide) "grad0" (by decide) _)
  · exact absurd hname (hG_not_name "Norm" (by simp))
  · exact absurd hname (hG_not_name "Coeff" (by simp))
  · exact absurd hname.symm (shortName_ne_scratchTag "tr_scratch_" (by decide) "grad0" (by decide) _)
  · exact congrArg TritonSource.Buffer.scratch (scratchTag_inj "tr_scratch_" hname)
  · exact absurd hname.symm (simpleName_ne_scratchTag "tr_scratch_" (by decide) "Norm" (by decide) _)
  · exact absurd hname.symm (simpleName_ne_scratchTag "tr_scratch_" (by decide) "Coeff" (by decide) _)
  · exact absurd hname.symm (hG_not_name "Norm" (by simp))
  · exact absurd hname (simpleName_ne_scratchTag "tr_scratch_" (by decide) "Norm" (by decide) _)
  · rfl
  · exact absurd hname TileLang.norm_toString_ne_coeff
  · exact absurd hname.symm (hG_not_name "Coeff" (by simp))
  · exact absurd hname (simpleName_ne_scratchTag "tr_scratch_" (by decide) "Coeff" (by decide) _)
  · exact absurd hname TileLang.norm_toString_ne_coeff.symm
  · rfl

private def negTileLangRegions : TileLang.ClipBuf 1 → RegionName
  | .grad _ => ⟨"grad0"⟩
  | .scratch 0 => ⟨(`Total).toString⟩
  | .scratch (k + 1) => ⟨scratchTag "tl_scratch_" k⟩
  | .maxNorm => ⟨(`MaxNorm).toString⟩
  | .norm => ⟨(`Norm).toString⟩
  | .coeff => ⟨(`Coeff).toString⟩

private theorem negTileLangRegions_inj : Function.Injective negTileLangRegions := by
  have hG_not_name : ∀ (s : String), s ∈ ["Total", "MaxNorm", "Norm", "Coeff"] →
      "grad0" ≠ (Lean.Name.str .anonymous s).toString := by
    intro s hs
    rcases TileLang.simpleName_toString_cases s with h1 | h1 <;> rw [h1] <;>
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hs <;>
      rcases hs with rfl | rfl | rfl | rfl <;> decide
  intro a b h
  have hname : (negTileLangRegions a).name = (negTileLangRegions b).name := congrArg (fun r => r.name) h
  cases a <;> cases b
  · exact congrArg TileLang.ClipBuf.grad (Subsingleton.elim _ _)
  · rename_i k; cases k <;> dsimp only [negTileLangRegions] at hname
    · exact absurd hname (hG_not_name "Total" (by simp))
    · exact absurd hname (shortName_ne_scratchTag "tl_scratch_" (by decide) "grad0" (by decide) _)
  · exact absurd hname (hG_not_name "MaxNorm" (by simp))
  · exact absurd hname (hG_not_name "Norm" (by simp))
  · exact absurd hname (hG_not_name "Coeff" (by simp))
  · rename_i k _; cases k <;> dsimp only [negTileLangRegions] at hname
    · exact absurd hname.symm (hG_not_name "Total" (by simp))
    · exact absurd hname.symm (shortName_ne_scratchTag "tl_scratch_" (by decide) "grad0" (by decide) _)
  · rename_i k1 k2; cases k1 <;> cases k2 <;> dsimp only [negTileLangRegions] at hname
    · rfl
    · exact absurd hname (simpleName_ne_scratchTag "tl_scratch_" (by decide) "Total" (by decide) _)
    · exact absurd hname.symm (simpleName_ne_scratchTag "tl_scratch_" (by decide) "Total" (by decide) _)
    · exact congrArg (fun m => TileLang.ClipBuf.scratch (m + 1)) (scratchTag_inj "tl_scratch_" hname)
  · rename_i k; cases k <;> dsimp only [negTileLangRegions] at hname
    · exact absurd hname TileLang.total_toString_ne_maxNorm
    · exact absurd hname.symm (simpleName_ne_scratchTag "tl_scratch_" (by decide) "MaxNorm" (by decide) _)
  · rename_i k; cases k <;> dsimp only [negTileLangRegions] at hname
    · exact absurd hname TileLang.total_toString_ne_norm
    · exact absurd hname.symm (simpleName_ne_scratchTag "tl_scratch_" (by decide) "Norm" (by decide) _)
  · rename_i k; cases k <;> dsimp only [negTileLangRegions] at hname
    · exact absurd hname TileLang.total_toString_ne_coeff
    · exact absurd hname.symm (simpleName_ne_scratchTag "tl_scratch_" (by decide) "Coeff" (by decide) _)
  · exact absurd hname.symm (hG_not_name "MaxNorm" (by simp))
  · rename_i k; cases k <;> dsimp only [negTileLangRegions] at hname
    · exact absurd hname.symm TileLang.total_toString_ne_maxNorm
    · exact absurd hname (simpleName_ne_scratchTag "tl_scratch_" (by decide) "MaxNorm" (by decide) _)
  · rfl
  · exact absurd hname TileLang.maxNorm_toString_ne_norm
  · exact absurd hname TileLang.maxNorm_toString_ne_coeff
  · exact absurd hname.symm (hG_not_name "Norm" (by simp))
  · rename_i k; cases k <;> dsimp only [negTileLangRegions] at hname
    · exact absurd hname.symm TileLang.total_toString_ne_norm
    · exact absurd hname (simpleName_ne_scratchTag "tl_scratch_" (by decide) "Norm" (by decide) _)
  · exact absurd hname.symm TileLang.maxNorm_toString_ne_norm
  · rfl
  · exact absurd hname TileLang.norm_toString_ne_coeff
  · exact absurd hname.symm (hG_not_name "Coeff" (by simp))
  · rename_i k; cases k <;> dsimp only [negTileLangRegions] at hname
    · exact absurd hname.symm TileLang.total_toString_ne_coeff
    · exact absurd hname (simpleName_ne_scratchTag "tl_scratch_" (by decide) "Coeff" (by decide) _)
  · exact absurd hname.symm TileLang.maxNorm_toString_ne_coeff
  · exact absurd hname.symm TileLang.norm_toString_ne_coeff
  · rfl

/-- Concrete Triton spec for the discriminating negative control (`maxNorm = 5`, 1 tensor of len 2). -/
def gradClipNegTritonSpec : TritonGradClipSpec 1 negGradClipLengths where
  regions := negTritonRegions
  disjoint := negTritonRegions_inj
  extra := 1
  he := by decide
  maxNorm := 5

/-- Concrete TileLang context for the discriminating negative control (`block = 2, maxNorm = 5`). -/
def gradClipNegTileLangCtx : TileLangGradClipCtx 1 negGradClipLengths where
  regions := negTileLangRegions
  hdisj := negTileLangRegions_inj
  block := 2
  hb := by decide
  maxNorm := 5
  reduceScheds := fun _ => [0]
  treeScheds := fun _ => [0]
  scaleScheds := fun _ => [0]
  hndR := fun _ => by decide
  hcovR := fun _ p => by simp [negGradClipLengths, TileLang.tileCount]
  htree := by
    have hfc : TileLang.firstTileCount negGradClipLengths 2 (List.finRange 1) = 1 := rfl
    rw [hfc]
    unfold TileLang.TreeSchedOk
    simp
  hndS := fun _ => by decide
  hcovS := fun _ p => by simp [negGradClipLengths, TileLang.tileCount]
  hTotal := by
    have hfc : TileLang.firstTileCount negGradClipLengths 2 (List.finRange 1) = 1 := rfl
    have hfp : TileLang.treeFinalPass 2 (by decide) 0 1 = 0 := by
      unfold TileLang.treeFinalPass; simp
    rw [hfc, hfp]; rfl
  hMaxNormReg := rfl
  hNormReg := rfl
  hCoeffReg := rfl

/-- Shared discriminating initial state (`grad0 = [1, 0]`, `globalNorm = 1`, `maxNorm = 5`):
- Clamped GradClip (`coefficientKernel` & Triton) computes `coeff = 1` → `grad0[0] = 1`.
- Unclamped GradClip (`unclampedCoefficientKernel`) computes `coeff = 5 / (1 + 1e-6) > 1`
  → inflates `grad0[0] = 5 / (1 + 1e-6) > 1 ≠ 1`. -/
def gradClipNegInit : BlockState :=
  { (default : BlockState) with
    mem := fun r o => MemCell.real (if r = ⟨"grad0"⟩ ∧ o = 0 then 1 else 0) }

private theorem gradClipNegInit_grad :
    (fun (t : Fin 1) (i : Fin (negGradClipLengths t)) =>
      gradClipNegInit.readMem (negTileLangRegions (.grad t)) i.val) =
    (fun _ i => if i.val = 0 then (1 : ℝ) else 0) := by
  funext t i
  fin_cases t; fin_cases i <;> simp [gradClipNegInit, negTileLangRegions, BlockState.readMem]

private theorem gradClipNegInit_norm :
    globalNorm (lengths := negGradClipLengths)
      (fun t i => gradClipNegInit.readMem (negTileLangRegions (.grad t)) i.val) = 1 := by
  rw [gradClipNegInit_grad]
  unfold globalNorm sumSquares tensorSumSquares
  rw [Fin.sum_univ_one]
  change Real.sqrt (∑ i : Fin 2, (if i.val = 0 then (1 : ℝ) else 0) ^ 2) = 1
  rw [Fin.sum_univ_two]
  norm_num

/-- Concrete AST execution witness: `(reduceTileKernel, unclampedCoefficientKernel, scaleKernel)`
SUCCEEDS through `unclampedCoefficientKernel.evalFloatThread` on `gradClipNegInit` and inflates
`grad0[0]` to `5 / (1 + epsilon) ≠ 1`. -/
theorem gradClip_unclamped_runs_on_negInit :
    ∃ v, (tilelangGradClipFrontend gradClipNegTileLangCtx).run
        (TileLang.reduceTileKernel, TileLang.unclampedCoefficientKernel, TileLang.scaleKernel)
        .triv gradClipNegInit = some v ∧
      v.mem ⟨"grad0"⟩ 0 = MemCell.real (5 / (1 + epsilon)) := by
  let ctx := gradClipNegTileLangCtx
  let g : Gradients negGradClipLengths :=
    fun t i => gradClipNegInit.readMem (ctx.regions (.grad t)) i.val
  let σ₀ := gradClipBlockToDist ctx gradClipNegInit
  have hfc : TileLang.firstTileCount negGradClipLengths 2 (List.finRange 1) = 1 := rfl
  have hsepGS : ∀ t : Fin 1, ctx.regions (.grad t) ≠ ctx.regions (.scratch 0) :=
    fun _ h => by cases ctx.hdisj h
  obtain ⟨σ₁, hfirst, hnr₁, hload₁, hsum₁, hfr₁⟩ :=
    TileLang.firstPass_correct g (fun t => ctx.regions (.grad t)) (ctx.regions (.scratch 0))
      hsepGS 2 (by decide) ctx.reduceScheds ctx.hndR ctx.hcovR (List.finRange 1) 0 σ₀
      (gradClipBlockToDist_grad ctx gradClipNegInit)
  have hsum1_eq : TileLang.spanSum σ₁ (ctx.regions (.scratch 0)) 0 1 = sumSquares g := by
    rw [hfc] at hsum₁
    rw [hsum₁]
    simp [sumSquares, List.finRange]
  have htot₁ : σ₁.cell (TileLang.nameAddr `Total 0) = floatCell .fp32 (some (sumSquares g)) := by
    have h0 : ∃ v : ℝ, σ₁.cell (TileLang.gAddr (ctx.regions (.scratch 0)) 0) = floatCell .fp32 (some v) := by
      simpa [hfc] using hload₁ 0 (by omega)
    obtain ⟨v0, hv0⟩ := h0
    have hsp : TileLang.spanSum σ₁ (ctx.regions (.scratch 0)) 0 1 = v0 := by
      simp [TileLang.spanSum, hv0]
      rfl
    have hveq : v0 = sumSquares g := hsp.symm.trans hsum1_eq
    subst hveq
    exact hv0
  have hmax₁ : σ₁.cell (TileLang.nameAddr `MaxNorm 0) = floatCell .fp32 (some 5) := by
    have hpres := hfr₁ ⟨(`MaxNorm).toString⟩ 0 (Or.inl fun h => by
      have : ctx.regions .maxNorm = ctx.regions (.scratch 0) := ctx.hMaxNormReg.trans h
      cases ctx.hdisj this)
    exact hpres.trans (gradClipBlockToDist_maxNorm ctx gradClipNegInit)
  have htreeRun : TileLang.runTreeReduce (fun k => ctx.regions (.scratch k)) 2 (by decide)
      ctx.treeScheds 0 1 σ₁ = some (0, σ₁) := by
    unfold TileLang.runTreeReduce; simp
  have hlt : globalNorm g + epsilon < (5 : ℝ) := by
    have hn1 : globalNorm g = 1 := gradClipNegInit_norm
    rw [hn1]; norm_num [epsilon]
  obtain ⟨σ₃, hcoeffRun, hC₃, _, _, _⟩ :=
    TileLang.unclamped_coefficient_disagrees_spec g hlt σ₁
      (by rw [hnr₁]; exact gradClipBlockToDist_numRanks ctx gradClipNegInit) htot₁ hmax₁
  have hgrad₃ : ∀ t ∈ List.finRange 1, ∀ i : Fin (negGradClipLengths t),
      σ₃.cell (TileLang.gAddr (ctx.regions (.grad t)) i.val) = floatCell .fp32 (some (g t i)) := by
    intro t _ i
    obtain ⟨σ₃', hcoeffRun', _, _, hfr₃⟩ :=
      TileLang.unclampedCoefficient_eval .triv σ₁
        (by rw [hnr₁]; exact gradClipBlockToDist_numRanks ctx gradClipNegInit)
        (sumSquares_nonneg g) htot₁ hmax₁
    rw [hcoeffRun'] at hcoeffRun; cases hcoeffRun
    have hneN : TileLang.gAddr (ctx.regions (.grad t)) i.val ≠ TileLang.nameAddr `Norm 0 := by
      intro h
      have hr : ctx.regions (.grad t) = ⟨(`Norm).toString⟩ := congrArg Addr.region h
      rw [← ctx.hNormReg] at hr
      cases ctx.hdisj hr
    have hneC : TileLang.gAddr (ctx.regions (.grad t)) i.val ≠ TileLang.nameAddr `Coeff 0 := by
      intro h
      have hr : ctx.regions (.grad t) = ⟨(`Coeff).toString⟩ := congrArg Addr.region h
      rw [← ctx.hCoeffReg] at hr
      cases ctx.hdisj hr
    rw [hfr₃ _ hneN hneC, hfr₁ _ _ (Or.inl (hsepGS t))]
    exact gradClipBlockToDist_grad ctx gradClipNegInit t i
  have hsepGrad : Function.Injective (fun t => ctx.regions (.grad t)) :=
    fun _ _ h => TileLang.ClipBuf.grad.inj (ctx.hdisj h)
  have hsepGC : ∀ t, ctx.regions (.grad t) ≠ ctx.regions .coeff :=
    fun _ h => by cases ctx.hdisj h
  let rawCoeff : ℝ := 5 / (globalNorm g + epsilon)
  obtain ⟨σ₄, hscaleRun, _, hscaled₄, _⟩ :=
    TileLang.runScaleAll_correct g (fun t => ctx.regions (.grad t)) (ctx.regions .coeff)
      hsepGrad hsepGC rawCoeff 2 (by decide) ctx.scaleScheds ctx.hndS ctx.hcovS
      (List.finRange 1) (List.nodup_finRange 1) σ₃ hgrad₃ (by simpa [ctx, gradClipNegTileLangCtx, negTileLangRegions] using hC₃)
  have hproto : runClipProtocolWithCoeff TileLang.unclampedCoefficientKernel ctx.regions
      negGradClipLengths 2 (by decide) ctx.reduceScheds ctx.treeScheds ctx.scaleScheds σ₀ =
      some ((readFloat .fp32 (σ₄.cell (TileLang.nameAddr `Norm 0))).unbotD 0, σ₄) := by
    simp only [runClipProtocolWithCoeff, hfc, Nat.one_ne_zero, ↓reduceIte,
      hfirst, htreeRun, hcoeffRun, Except.toOption, hscaleRun,
      Bind.bind, Option.bind_some, Pure.pure]
  refine ⟨{ gradClipNegInit with
      mem := gradClipCanonMem negGradClipLengths (fun t => ctx.regions (.grad t)) (ctx.regions .norm)
        ((readFloat .fp32 (σ₄.cell (TileLang.nameAddr `Norm 0))).unbotD 0)
        (fun t i => (readFloat .fp32 (σ₄.cell (TileLang.gAddr (ctx.regions (.grad t)) i.val))).unbotD 0)
        gradClipNegInit.mem }, ?_, ?_⟩
  · unfold tilelangGradClipFrontend
    simp only [and_self, ↓reduceIte]
    change (match runClipProtocolWithCoeff TileLang.unclampedCoefficientKernel ctx.regions
        negGradClipLengths 2 (by decide) ctx.reduceScheds ctx.treeScheds ctx.scaleScheds σ₀ with
      | none => none
      | some (normVal, σ') => some _) = some _
    rw [hproto]
  · have hinj : Function.Injective (fun t => ctx.regions (.grad t)) := hsepGrad
    have hsep : ∀ t, ctx.regions (.grad t) ≠ ctx.regions .norm :=
      fun _ h => by cases ctx.hdisj h
    have hcell := gradClipCanonMem_grad hinj hsep
      ((readFloat .fp32 (σ₄.cell (TileLang.nameAddr `Norm 0))).unbotD 0)
      (fun t i => (readFloat .fp32 (σ₄.cell (TileLang.gAddr (ctx.regions (.grad t)) i.val))).unbotD 0)
      gradClipNegInit.mem
      (⟨0, by decide⟩ : Fin 1) (⟨0, by decide⟩ : Fin (negGradClipLengths ⟨0, by decide⟩))
    dsimp only
    rw [show (⟨"grad0"⟩ : RegionName) = ctx.regions (.grad ⟨0, by decide⟩) from rfl]
    rw [hcell, hscaled₄ ⟨0, by decide⟩ (List.mem_finRange _) ⟨0, by decide⟩]
    have hg0 : g ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 := by
      simp [g, ctx, gradClipNegTileLangCtx, negTileLangRegions, gradClipNegInit, BlockState.readMem]
    have hn1 : globalNorm g = 1 := gradClipNegInit_norm
    simp only [rawCoeff, hn1]
    rw [hg0, mul_one]
    rfl

/-- **Universal (`∀ P₂`) Cross-Frontend Refutation (GradClip Unclamped vs Clamped):**
For **every** `Projection P₂` of `tilelangGradClipFrontend gradClipNegTileLangCtx`, replacing
`coefficientKernel` with `unclampedCoefficientKernel` breaks frozen `CrossFrontendEquiv`
against Triton on `gradClipNegInit` (`grad0[0] = 1` vs `5 / (1 + 1e-6)`). -/
theorem gradClip_unclamped_not_crossFrontend
    (P₂ : Projection (tilelangGradClipFrontend gradClipNegTileLangCtx)) :
    ¬ CrossFrontendEquiv (tritonGradClipProjection negGradClipLengths) P₂
      gradClipNegTritonSpec
      (TileLang.reduceTileKernel, TileLang.unclampedCoefficientKernel, TileLang.scaleKernel)
      .triv gradClipNegInit := by
  intro heq
  let g : Gradients negGradClipLengths :=
    fun t i => gradClipNegInit.readMem (negTritonRegions (.grad t)) i.val
  obtain ⟨res, hrunT, hclipT, _⟩ :=
    TritonSource.clip_correct g negTritonRegions negTritonRegions_inj 1 (by decide) 5 gradClipNegInit
      (fun _ _ => rfl)
  have hu : (tritonGradClipFrontend negGradClipLengths).run gradClipNegTritonSpec .triv gradClipNegInit =
      some { gradClipNegInit with
        mem := gradClipCanonMem negGradClipLengths (fun t => negTritonRegions (.grad t))
          (negTritonRegions .norm) (globalNorm g)
          (fun t i => res.readMem (negTritonRegions (.grad t)) i.val) gradClipNegInit.mem } := by
    simp [tritonGradClipFrontend, gradClipNegTritonSpec, hrunT]
  obtain ⟨v, hv, hv0⟩ := gradClip_unclamped_runs_on_negInit
  have hOutEq := crossFrontend_outputs_agree_of_run heq hu hv ⟨0, by decide⟩ 0
  have hPort0 : ((tritonGradClipFrontend negGradClipLengths).outputs gradClipNegTritonSpec).get
      ⟨0, by decide⟩ = ⟨"grad0"⟩ := rfl
  rw [hPort0, hv0] at hOutEq
  have hinj : Function.Injective (fun t => negTritonRegions (.grad t)) :=
    fun _ _ eq => TritonSource.Buffer.grad.inj (negTritonRegions_inj eq)
  have hsep : ∀ t, negTritonRegions (.grad t) ≠ negTritonRegions .norm :=
    fun _ eq => by cases negTritonRegions_inj eq
  have hT0 : gradClipCanonMem negGradClipLengths (fun t => negTritonRegions (.grad t))
      (negTritonRegions .norm) (globalNorm g)
      (fun t i => res.readMem (negTritonRegions (.grad t)) i.val) gradClipNegInit.mem
      ⟨"grad0"⟩ 0 = MemCell.real 1 := by
    have hcell := gradClipCanonMem_grad hinj hsep (globalNorm g)
      (fun t i => res.readMem (negTritonRegions (.grad t)) i.val) gradClipNegInit.mem
      (⟨0, by decide⟩ : Fin 1) (⟨0, by decide⟩ : Fin (negGradClipLengths ⟨0, by decide⟩))
    change gradClipCanonMem negGradClipLengths (fun t => negTritonRegions (.grad t))
      (negTritonRegions .norm) _ _ _ (negTritonRegions (.grad ⟨0, by decide⟩)) 0 = _
    rw [hcell, hclipT ⟨0, by decide⟩ ⟨0, by decide⟩]
    have hgEq : g = fun t i => gradClipNegInit.readMem (negTileLangRegions (.grad t)) i.val := by
      funext t i; fin_cases t; rfl
    have hn1 : globalNorm g = 1 := by rw [hgEq]; exact gradClipNegInit_norm
    have hc1 : coefficient 5 (globalNorm g) = 1 :=
      (coefficient_eq_one_iff (globalNorm_nonneg g)).mpr (by rw [hn1]; norm_num [epsilon])
    have hg0 : g ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 := by
      simp [g, negTritonRegions, gradClipNegInit, BlockState.readMem]
    simp only [clipped, hc1, one_mul]
    exact congrArg MemCell.real hg0
  have hOutEq' : gradClipCanonMem negGradClipLengths (fun t => negTritonRegions (.grad t))
      (negTritonRegions .norm) (globalNorm g)
      (fun t i => res.readMem (negTritonRegions (.grad t)) i.val) gradClipNegInit.mem
      ⟨"grad0"⟩ 0 = MemCell.real (5 / (1 + epsilon)) := hOutEq
  rw [hT0] at hOutEq'
  exact memCell_real_ne (by norm_num [epsilon]) hOutEq'

/-- **Same-State Positive Witness (GradClip):**
On the exact same `gradClipNegInit` state where `unclampedCoefficientKernel` fails for every `P₂`,
`(reduceTileKernel, coefficientKernel, scaleKernel)` PASSES frozen `CrossFrontendEquiv`! -/
theorem gradClip_negInit_positive :
    CrossFrontendEquiv (tritonGradClipProjection negGradClipLengths)
      (tilelangGradClipProjection gradClipNegTileLangCtx)
      gradClipNegTritonSpec
      (TileLang.reduceTileKernel, TileLang.coefficientKernel, TileLang.scaleKernel)
      .triv gradClipNegInit :=
  gradClip_crossFrontend_equiv gradClipNegTritonSpec gradClipNegTileLangCtx
    (fun t => by fin_cases t; rfl) rfl rfl gradClipNegInit

/-- Mutated quotation of `TileLang.reduceTileKernel` (body erased while preserving signature/mode),
used for the committed mutated-quotation-with-old-pin control (`#2328` pattern). -/
def mutReduceTileKernel : TileLang.Program :=
  { TileLang.reduceTileKernel with
    definition := match TileLang.reduceTileKernel.definition with
      | .direct fn => .direct { fn with body := [] }
      | .factory fn macros prim ret => .factory fn macros { prim with body := [] } ret }

/-- **Committed Mutated-Quotation-with-Old-Pin Control (GradClip):**
Mutating `reduceTileKernel` breaks the verbatim-AST pin guard, causing
`tilelangGradClipFrontend.run` to return `none` on every context, rounding model, and start state. -/
theorem gradClip_mutReduceTileKernel_rejected
    {count : Nat} {lengths : Fin count → Nat} (ctx : TileLangGradClipCtx count lengths)
    (R : RoundingModel) (s : BlockState) :
    (tilelangGradClipFrontend ctx).run
      (mutReduceTileKernel, TileLang.coefficientKernel, TileLang.scaleKernel) R s = none := by
  have hne : mutReduceTileKernel ≠ TileLang.reduceTileKernel := by
    intro h
    have hlen := congrArg (fun p : TileLang.Program =>
      match p.definition with
      | .direct fn => fn.body.length
      | .factory _ _ prim _ => prim.body.length) h
    exact absurd hlen (by decide)
  unfold tilelangGradClipFrontend
  simp [hne]

/-! ## Section 6: Axiom and Trust-Assumption Audits -/

#axiomsClean gradClip_crossFrontend_equiv
#axiomsClean gradClip_unclamped_runs_on_negInit
#axiomsClean gradClip_unclamped_not_crossFrontend
#axiomsClean gradClip_negInit_positive
#axiomsClean gradClip_mutReduceTileKernel_rejected

#print_trust_assumptions gradClip_crossFrontend_equiv
#print_trust_assumptions gradClip_unclamped_not_crossFrontend
#print_trust_assumptions gradClip_negInit_positive
#print_trust_assumptions gradClip_mutReduceTileKernel_rejected

end
end VeriTile.Bench.NanoGPT.Equiv.Batch2.GradClip
