import bench.nanogpt.equiv.Batch1.Common
import bench.nanogpt.layernorm.triton.RowKernels
import bench.nanogpt.layernorm.triton.AffineKernel
import bench.nanogpt.layernorm.tilelang.Correct

/-!
# Batch 1, Family 2: LayerNorm (`Triton ≡ TileLang`)

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` (`original ≡[.triv] candidate`)
between the landed Triton (`bench/nanogpt/layernorm/triton/{RowKernels,AffineKernel}.lean`)
and landed TileLang (`bench/nanogpt/layernorm/tilelang/{Kernels,Correct}.lean`, `#202`)
versions of all five nanoGPT LayerNorm kernels (forward with/without bias, backward `dx`,
and backward affine `dw`/`db` with/without bias):

1. **Forward (`layernorm_forward_crossFrontend_equiv`, both `hasBias = Bool.false` and `Bool.true`):**
   Single-row CTA (`row = s.pids 0 < m`, `0 < n < 2^31`, `n ≤ block`, `m ≤ 2^31`):
   - Triton side executes the landed `(Source._forward "x" "w" "b" "y" "mean" "rstd" n block hasBias).eraseDType.toAlgKernel`
     and projects the row outputs (`"y"[row*n..row*n+n)`, `"mean"[row]`, `"rstd"[row]`).
   - The TileLang wrapper `LayerNorm.Tile.execTileLangCta` calls `Program.execCta` with
     `Ops.supportConservative`. Copies use A5.2, reductions use A5.5 via `Ops.libraryAt`,
     and scalar statements in `T.Parallel` use A3.4-f `Expr.step`.
2. **BackwardX (`layernorm_backwardX_crossFrontend_equiv`):**
   Single-row CTA (`row = s.pids 0 < m`, `0 < n < 2^31`, `n ≤ block`, `m ≤ 2^31`) with
   saved forward statistics (`"mean"[row] = mean (x row)`, `"rstd"[row] = invStd (x row)`):
   - Triton side executes `(Source._backward_x "dy" "x" "w" "mean" "rstd" "dx" n block).eraseDType.toAlgKernel`.
   - The TileLang wrapper `LayerNorm.Tile.execTileLangCta` calls the shared `Program.execCta`.
3. **BackwardAffine (`layernorm_backwardAffine_crossFrontend_equiv`, both `hasBias = Bool.false` and `Bool.true`):**
   Single-column CTA (`col = s.pids 0 < n`, `0 < m < 2^31`, `m ≤ chunks * tile`, `n ≤ 2^31`)
   with saved forward statistics for all rows `r : Fin m`:
   - Triton side executes `(Source._backward_affine "dy" "x" "mean" "rstd" "dwOut" "dbOut" m n tile chunks hasBias).eraseDType.toAlgKernel`.
   - The TileLang wrapper `LayerNorm.Tile.execTileLangCta` calls the shared `Program.execCta`.
4. **Discriminating universal (`∀ P₂`) negative controls:**
   - `neg_layernorm_forward_nobias_vs_bias_not_crossFrontend`: running landed
     `LayerNorm.Tile.forwardKernel m n Bool.false` (bias omitted) against biased Triton
     `Source._forward ... Bool.true` via live `execTileLangCta` refutes `CrossFrontendEquiv`
     for every `Projection P₂` whenever `b[j] ≠ 0`.
   - `neg_layernorm_backwardAffine_nobias_vs_bias_not_crossFrontend`: running landed
     `LayerNorm.Tile.backwardAffineKernel m n Bool.false` against biased Triton
     `Source._backward_affine ... Bool.true` via live `execTileLangCta` refutes
     `CrossFrontendEquiv` for every `Projection P₂` whenever `biasGrad dy col ≠ s.readMem ⟨"dbOut"⟩ col`.

Claim class: **proved on an abstract model** (exact real arithmetic at `RoundingModel.triv`;
no IEEE-754 rounding claim — see `#1677`–`#1691` — and no GPU execution).
-/
namespace VeriTile.Bench.NanoGPT.Equiv.Batch1.LayerNorm

open scoped BigOperators
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Equiv
open VeriTile.Bench.NanoGPT.LayerNorm
open VeriTile.Bench.NanoGPT.LayerNorm.Tile
open VeriTile.Bench.NanoGPT.Equiv.Batch1

noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 4000000

/-! ## Generic `AlgKernel` Helpers -/

private theorem stepForLoopAuxR_self (R : RoundingModel) (var : RegName) (n : Nat)
    (body : List Stmt) (s : BlockState) :
    stepForLoopAuxR R var n n body s = some s := by
  unfold stepForLoopAuxR; simp

private theorem stepForLoopAuxR_lt (R : RoundingModel) (var : RegName) (k n : Nat)
    (body : List Stmt) (s : BlockState) (hlt : k < n) :
    stepForLoopAuxR R var k n body s =
      (stepStmtsR R body (s.setReg var .nat [] (Tile.scalar k))).bind
        (stepForLoopAuxR R var (k + 1) n body) := by
  conv_lhs => unfold stepForLoopAuxR
  simp only [hlt, ↓reduceIte]
  cases stepStmtsR R body (s.setReg var .nat [] (Tile.scalar k)) <;> rfl

private theorem stepStmtR_assign_real (R : RoundingModel) (name : RegName) (e : Op .real [])
    (s : BlockState) (v : ℝ) (he : evalOpR R e s = some (Tile.scalar (some v))) :
    stepStmtR R (.assign .real [] name e) s = some (s.setReg name .real [] (Tile.scalar (some v))) := by
  unfold stepStmtR; simp only [he, bind, Option.bind]

/-- Sum a real expression `termOp` (parametrized by loop index `var`) over `0 .. n - 1` into
register `accReg` (initialized to `0`), preserving memory, pids, and all other registers. -/
def sumLoopStmts (accReg var : RegName) (n : Nat) (termOp : Op .real []) : List Stmt :=
  [ .assign .real [] accReg (.const 0),
    .forLoop var n
      [ .assign .real [] accReg (.add .real .nil (.ref .real [] accReg) termOp) ] ]

private theorem sumLoopAux_run (R : RoundingModel) (accReg var : RegName) (n : Nat)
    (termOp : Op .real []) (f : Nat → ℝ) (hne : accReg ≠ var) (s0 : BlockState)
    (hterm : ∀ (k : Nat) (s : BlockState),
      s.mem = s0.mem → s.pids = s0.pids →
      (∀ d sh r, r ≠ accReg → r ≠ var → s.regs d sh r = s0.regs d sh r) →
      s.regs .nat [] var = some (Tile.scalar k) →
      evalOpR R termOp s = some (Tile.scalar (some (f k))))
    (k : Nat) (hk : k ≤ n) (s : BlockState) (acc : ℝ)
    (hmem : s.mem = s0.mem) (hpids : s.pids = s0.pids)
    (hreg : ∀ d sh r, r ≠ accReg → r ≠ var → s.regs d sh r = s0.regs d sh r)
    (hacc : s.regs .real [] accReg = some (Tile.scalar (some acc))) :
    ∃ F, stepForLoopAuxR R var k n
        [ .assign .real [] accReg (.add .real .nil (.ref .real [] accReg) termOp) ] s = some F ∧
      F.mem = s0.mem ∧ F.pids = s0.pids ∧
      F.regs .real [] accReg = some (Tile.scalar (some (acc + ∑ j : Fin n, if k ≤ j.val then f j.val else 0))) ∧
      (∀ d sh r, r ≠ accReg → r ≠ var → F.regs d sh r = s0.regs d sh r) := by
  by_cases heq : k = n
  · subst heq
    refine ⟨s, stepForLoopAuxR_self R var k _ s, hmem, hpids, ?_, hreg⟩
    simp [show ∀ j : Fin k, ¬ k ≤ j.val by intro j; omega, hacc]
  · have hlt : k < n := by omega
    let s1 := s.setReg var .nat [] (Tile.scalar k)
    have hs1Var : s1.regs .nat [] var = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    have hs1Reg : ∀ d sh r, r ≠ accReg → r ≠ var → s1.regs d sh r = s0.regs d sh r := by
      intro d sh r hr1 hr2; simp [s1, BlockState.setReg, hr2, hreg d sh r hr1 hr2]
    have hs1Acc : s1.regs .real [] accReg = some (Tile.scalar (some acc)) := by
      simp [s1, BlockState.setReg, hne, hacc]
    have ht1 : evalOpR R termOp s1 = some (Tile.scalar (some (f k))) :=
      hterm k s1 hmem hpids hs1Reg hs1Var
    have hrefAcc : evalOpR R (.ref .real [] accReg) s1 = some (Tile.scalar (some acc)) := by
      conv_lhs => unfold evalOpR
      exact hs1Acc
    have hadd : evalOpR R (.add .real .nil (.ref .real [] accReg) termOp) s1 =
        some (Tile.scalar (some (acc + f k))) := by
      conv_lhs => unfold evalOpR
      rw [hrefAcc, ht1]; rfl
    let s2 := s1.setReg accReg .real [] (Tile.scalar (some (acc + f k)))
    have hstep1 := stepStmtR_assign_real R accReg (.add .real .nil (.ref .real [] accReg) termOp) s1 (acc + f k) hadd
    have hs2Reg : ∀ d sh r, r ≠ accReg → r ≠ var → s2.regs d sh r = s0.regs d sh r := by
      intro d sh r hr1 hr2; simp [s2, BlockState.setReg, hr1, hs1Reg d sh r hr1 hr2]
    obtain ⟨F, hRest, hFmem, hFpids, hFacc, hFother⟩ :=
      sumLoopAux_run R accReg var n termOp f hne s0 hterm (k + 1) (by omega) s2 (acc + f k)
        hmem hpids hs2Reg (by simp [s2, BlockState.setReg])
    refine ⟨F, ?_, hFmem, hFpids, ?_, hFother⟩
    · rw [stepForLoopAuxR_lt R var k n _ s hlt]
      dsimp only [s1] at hstep1
      simp only [stepStmtsR, hstep1, Option.bind]
      exact hRest
    · rw [hFacc]
      congr 1; congr 1; congr 1
      rw [add_assoc]; congr 1
      let kf : Fin n := ⟨k, hlt⟩
      conv_rhs => rw [← Finset.add_sum_erase _ _ (Finset.mem_univ kf)]
      have hkf : (if k ≤ kf.val then f kf.val else 0) = f k := by simp [kf]
      rw [hkf]; congr 1
      conv_lhs => rw [← Finset.add_sum_erase _ _ (Finset.mem_univ kf)]
      have hz : (if k + 1 ≤ kf.val then f kf.val else 0) = 0 := by simp [kf]
      rw [hz, zero_add]
      apply Finset.sum_congr rfl
      intro j hj
      have hneJ : j.val ≠ k := fun h => (Finset.mem_erase.mp hj).1 (Fin.ext h)
      by_cases hkj : k ≤ j.val
      · simp [hkj, show k + 1 ≤ j.val by omega]
      · simp [hkj, show ¬ k + 1 ≤ j.val by omega]
termination_by n - k

private theorem run_sumLoop (R : RoundingModel) (accReg var : RegName) (n : Nat)
    (termOp : Op .real []) (f : Nat → ℝ) (hne : accReg ≠ var) (s : BlockState)
    (hterm : ∀ (k : Nat) (s' : BlockState),
      s'.mem = s.mem → s'.pids = s.pids →
      (∀ d sh r, r ≠ accReg → r ≠ var → s'.regs d sh r = s.regs d sh r) →
      s'.regs .nat [] var = some (Tile.scalar k) →
      evalOpR R termOp s' = some (Tile.scalar (some (f k)))) :
    ∃ F, stepStmtsR R (sumLoopStmts accReg var n termOp) s = some F ∧
      F.mem = s.mem ∧ F.pids = s.pids ∧
      F.regs .real [] accReg = some (Tile.scalar (some (∑ j : Fin n, f j.val))) ∧
      (∀ d sh r, r ≠ accReg → r ≠ var → F.regs d sh r = s.regs d sh r) := by
  let s1 := s.setReg accReg .real [] (Tile.scalar (some 0))
  have hc0 : evalOpR R (.const (0 : ℝ)) s = some (Tile.scalar (some 0)) := by unfold evalOpR; rfl
  have hst0 := stepStmtR_assign_real R accReg (.const 0) s 0 hc0
  have hs1Reg : ∀ d sh r, r ≠ accReg → r ≠ var → s1.regs d sh r = s.regs d sh r := by
    intro d sh r hr1 _; simp [s1, BlockState.setReg, hr1]
  obtain ⟨F, hLoop, hFmem, hFpids, hFacc, hFother⟩ :=
    sumLoopAux_run R accReg var n termOp f hne s hterm 0 (Nat.zero_le n) s1 0
      rfl rfl hs1Reg (by simp [s1, BlockState.setReg])
  refine ⟨F, ?_, hFmem, hFpids, ?_, hFother⟩
  · unfold sumLoopStmts
    dsimp only [s1] at hLoop
    simp only [stepStmtsR, hst0, stepStmtR, hLoop, bind, Option.bind]
  · simpa using hFacc

private theorem stepStmtsR_append (R : RoundingModel) (l₁ l₂ : List Stmt) (s : BlockState) :
    stepStmtsR R (l₁ ++ l₂) s = (stepStmtsR R l₁ s).bind (stepStmtsR R l₂) := by
  induction l₁ generalizing s with
  | nil => simp [stepStmtsR]
  | cons st rest ih =>
    simp only [List.cons_append, stepStmtsR, bind, Option.bind]
    cases stepStmtR R st s with
    | none => rfl
    | some s' => exact ih s'

private theorem evalOpR_pid0_lt (R : RoundingModel) (bound : Nat) (s : BlockState) :
    evalOpR R (.lt .nat .nil (.programId 0) (.constNat bound)) s =
      some (Tile.scalar (decide (s.pids 0 < bound))) := by
  have h1 : evalOpR R (.programId 0) s = some (Tile.scalar (s.pids 0)) := by unfold evalOpR; rfl
  have h2 : evalOpR R (.constNat bound) s = some (Tile.scalar bound) := by unfold evalOpR; rfl
  conv_lhs => unfold evalOpR
  rw [h1, h2]
  simp only [bind, Option.bind, Tile.cop, ComparableDType.lt, Tile.scalar,
    Broadcast.leftIndex, Broadcast.rightIndex]
  rfl

private theorem evalOpR_eq_real (R : RoundingModel) (a b : Op .real []) (s : BlockState)
    (va vb : ℝ) (ha : evalOpR R a s = some (Tile.scalar (some va)))
    (hb : evalOpR R b s = some (Tile.scalar (some vb))) :
    evalOpR R (.eq .real .nil a b) s = some (Tile.scalar (decide (va = vb))) := by
  conv_lhs => unfold evalOpR
  rw [ha, hb]
  simp only [bind, Option.bind, Tile.cop, ComparableDType.eq, Tile.scalar,
    Broadcast.leftIndex, Broadcast.rightIndex]
  congr 1; congr 1; funext _
  by_cases h : va = vb
  · subst h; simp
  · simp [h]; exact fun h' => h (Option.some.inj h')

private theorem execTileLangCta_congr (R : RoundingModel) (p q : Program) (cta : Cta) (σ : DistState)
    (hm : p.mode = q.mode) (ha : p.accepted = q.accepted) (hd : p.definition = q.definition) :
    LayerNorm.Tile.execTileLangCta R p cta σ = LayerNorm.Tile.execTileLangCta R q cta σ := by
  have hkc : p.kernelContext = q.kernelContext := by
    unfold Program.kernelContext Alloc.parts; rw [hd]
  have hal : p.allocations = q.allocations := by
    unfold Program.allocations Alloc.parts; rw [hd, hm]
  unfold LayerNorm.Tile.execTileLangCta Program.execCta Exec.prepare
  rw [hm, ha, hd, hkc, hal]

/-- Helper: compute row mean and invStd in `AlgKernel` registers `"__mu"` and `"__rstd"` for
row `rowOp : Op .nat []` of `"x"` (width `n`). -/
def computeRowStatsStmts (n : Nat) (rowOp : Op .nat []) : List Stmt :=
  let xAtJ : Op .real [] :=
    .load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil rowOp (.constNat n)) (.ref .nat [] "__j"))) .none
  sumLoopStmts "__sx" "__j" n xAtJ ++
  [ .assign .real [] "__mu" (.div .real .nil (.ref .real [] "__sx") (.const (n : ℝ))) ] ++
  sumLoopStmts "__ssq" "__j" n
    (.mul .real .nil (.sub .real .nil xAtJ (.ref .real [] "__mu")) (.sub .real .nil xAtJ (.ref .real [] "__mu"))) ++
  [ .assign .real [] "__rstd"
      (.div .real .nil (.const 1)
        (.sqrt (.add .real .nil (.div .real .nil (.ref .real [] "__ssq") (.const (n : ℝ))) (.const epsilon)))) ]

private theorem run_computeRowStats (R : RoundingModel) (n : Nat) (rowOp : Op .nat [])
    (row : Nat) (s : BlockState)
    (hrow : ∀ s' : BlockState, s'.mem = s.mem → s'.pids = s.pids →
      (∀ d sh r, r ≠ "__sx" → r ≠ "__ssq" → r ≠ "__j" → r ≠ "__mu" → r ≠ "__rstd" → s'.regs d sh r = s.regs d sh r) →
      evalOpR R rowOp s' = some (Tile.scalar row)) :
    let xRow : Row n := fun j => s.readMem ⟨"x"⟩ (row * n + j.val)
    ∃ F, stepStmtsR R (computeRowStatsStmts n rowOp) s = some F ∧
      F.mem = s.mem ∧ F.pids = s.pids ∧
      F.regs .real [] "__mu" = some (Tile.scalar (some (mean xRow))) ∧
      F.regs .real [] "__rstd" = some (Tile.scalar (some (invStd xRow))) ∧
      (∀ d sh r, r ≠ "__sx" → r ≠ "__ssq" → r ≠ "__j" → r ≠ "__mu" → r ≠ "__rstd" → F.regs d sh r = s.regs d sh r) := by
  intro xRow
  have hne1 : ("__sx" : RegName) ≠ "__j" := by decide
  have hne2 : ("__ssq" : RegName) ≠ "__j" := by decide
  -- Loop 1: sum x
  obtain ⟨s1, hL1, h1m, h1p, h1sx, h1reg⟩ :=
    run_sumLoop R "__sx" "__j" n _ (fun k => s.readMem ⟨"x"⟩ (row * n + k)) hne1 s
      (fun k u hum hup hureg huk => by
        have hr := hrow u hum hup (fun d sh r h1 _ h3 _ _ => hureg d sh r h1 h3)
        have hcn : evalOpR R (.constNat n) u = some (Tile.scalar n) := by unfold evalOpR; rfl
        have hmul : evalOpR R (.mul .nat .nil rowOp (.constNat n)) u = some (Tile.scalar (row * n)) := by
          conv_lhs => unfold evalOpR
          rw [hr, hcn]; rfl
        have hj : evalOpR R (.ref .nat [] "__j") u = some (Tile.scalar k) := by
          conv_lhs => unfold evalOpR
          exact huk
        have hoff : evalOpR R (.add .nat .nil (.mul .nat .nil rowOp (.constNat n)) (.ref .nat [] "__j")) u =
            some (Tile.scalar (row * n + k)) := by
          conv_lhs => unfold evalOpR
          rw [hmul, hj]; rfl
        have hl := evalOpR_load_real R ⟨"x"⟩ _ u _ hoff
        have hrm : u.readMem ⟨"x"⟩ (row * n + k) = s.readMem ⟨"x"⟩ (row * n + k) := by
          simp [BlockState.readMem, hum]
        rwa [hrm] at hl)
  -- Assign __mu
  have hmuEval : evalOpR R (.div .real .nil (.ref .real [] "__sx") (.const (n : ℝ))) s1 =
      some (Tile.scalar (some (mean xRow))) := by
    have h1 : evalOpR R (.ref .real [] "__sx") s1 = some (Tile.scalar (some (∑ j : Fin n, s.readMem ⟨"x"⟩ (row * n + j.val)))) := by
      conv_lhs => unfold evalOpR
      exact h1sx
    have h2 : evalOpR R (.const (n : ℝ)) s1 = some (Tile.scalar (some (n : ℝ))) := by unfold evalOpR; rfl
    conv_lhs => unfold evalOpR
    rw [h1, h2]; rfl
  let s2 := s1.setReg "__mu" .real [] (Tile.scalar (some (mean xRow)))
  have hstMu := stepStmtR_assign_real R "__mu" _ s1 (mean xRow) hmuEval
  have hs2mu : s2.regs .real [] "__mu" = some (Tile.scalar (some (mean xRow))) := by simp [s2, BlockState.setReg]
  have hs2reg : ∀ d sh r, r ≠ "__sx" → r ≠ "__ssq" → r ≠ "__j" → r ≠ "__mu" → r ≠ "__rstd" → s2.regs d sh r = s.regs d sh r := by
    intro d sh r h1 _ h3 h4 _
    simp [s2, BlockState.setReg, h4, h1reg d sh r h1 h3]
  -- Loop 2: sum (x - mu)^2
  let xAtJ : Op .real [] :=
    .load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil rowOp (.constNat n)) (.ref .nat [] "__j"))) .none
  obtain ⟨s3, hL2, h3m, h3p, h3ssq, h3reg⟩ :=
    run_sumLoop R "__ssq" "__j" n
      (.mul .real .nil (.sub .real .nil xAtJ (.ref .real [] "__mu")) (.sub .real .nil xAtJ (.ref .real [] "__mu")))
      (fun k => (s.readMem ⟨"x"⟩ (row * n + k) - mean xRow) * (s.readMem ⟨"x"⟩ (row * n + k) - mean xRow)) hne2 s2
      (fun k u hum hup hureg huk => by
        have huReg0 : ∀ d sh r, r ≠ "__sx" → r ≠ "__ssq" → r ≠ "__j" → r ≠ "__mu" → r ≠ "__rstd" → u.regs d sh r = s.regs d sh r := by
          intro d sh r h1 h2 h3 h4 h5
          rw [hureg d sh r h2 h3, hs2reg d sh r h1 h2 h3 h4 h5]
        have hr := hrow u (hum.trans h1m) (hup.trans h1p) huReg0
        have hcn : evalOpR R (.constNat n) u = some (Tile.scalar n) := by unfold evalOpR; rfl
        have hmul : evalOpR R (.mul .nat .nil rowOp (.constNat n)) u = some (Tile.scalar (row * n)) := by
          conv_lhs => unfold evalOpR
          rw [hr, hcn]; rfl
        have hj : evalOpR R (.ref .nat [] "__j") u = some (Tile.scalar k) := by
          conv_lhs => unfold evalOpR
          exact huk
        have hoff : evalOpR R (.add .nat .nil (.mul .nat .nil rowOp (.constNat n)) (.ref .nat [] "__j")) u =
            some (Tile.scalar (row * n + k)) := by
          conv_lhs => unfold evalOpR
          rw [hmul, hj]; rfl
        have hl := evalOpR_load_real R ⟨"x"⟩ _ u _ hoff
        have hrm : u.readMem ⟨"x"⟩ (row * n + k) = s.readMem ⟨"x"⟩ (row * n + k) := by
          simp [BlockState.readMem, hum, s2, BlockState.setReg, h1m]
        rw [hrm] at hl
        have hmu : evalOpR R (.ref .real [] "__mu") u = some (Tile.scalar (some (mean xRow))) := by
          conv_lhs => unfold evalOpR
          rw [hureg .real [] "__mu" (by decide) (by decide), hs2mu]
        have hsub : evalOpR R (.sub .real .nil xAtJ (.ref .real [] "__mu")) u =
            some (Tile.scalar (some (s.readMem ⟨"x"⟩ (row * n + k) - mean xRow))) := by
          conv_lhs => unfold evalOpR
          rw [hl, hmu]; rfl
        conv_lhs => unfold evalOpR
        rw [hsub]; rfl)
  -- Assign __rstd
  have hvarEq : (∑ j : Fin n, (s.readMem ⟨"x"⟩ (row * n + j.val) - mean xRow) * (s.readMem ⟨"x"⟩ (row * n + j.val) - mean xRow)) / (n : ℝ) =
      variance xRow := by
    unfold variance center; congr 1
    apply Finset.sum_congr rfl; intro j _; ring
  have hrstdEval : evalOpR R (.div .real .nil (.const 1)
      (.sqrt (.add .real .nil (.div .real .nil (.ref .real [] "__ssq") (.const (n : ℝ))) (.const epsilon)))) s3 =
      some (Tile.scalar (some (invStd xRow))) := by
    have h1 : evalOpR R (.ref .real [] "__ssq") s3 = some (Tile.scalar (some (∑ j : Fin n, (s.readMem ⟨"x"⟩ (row * n + j.val) - mean xRow) * (s.readMem ⟨"x"⟩ (row * n + j.val) - mean xRow)))) := by
      conv_lhs => unfold evalOpR
      exact h3ssq
    have h2 : evalOpR R (.const (n : ℝ)) s3 = some (Tile.scalar (some (n : ℝ))) := by unfold evalOpR; rfl
    have h3 : evalOpR R (.div .real .nil (.ref .real [] "__ssq") (.const (n : ℝ))) s3 =
        some (Tile.scalar (some (variance xRow))) := by
      conv_lhs => unfold evalOpR
      rw [h1, h2, ← hvarEq]; rfl
    have h4 : evalOpR R (.const epsilon) s3 = some (Tile.scalar (some epsilon)) := by unfold evalOpR; rfl
    have h5 : evalOpR R (.add .real .nil (.div .real .nil (.ref .real [] "__ssq") (.const (n : ℝ))) (.const epsilon)) s3 = some (Tile.scalar (some (variance xRow + epsilon))) := by
      conv_lhs => unfold evalOpR
      rw [h3, h4]; rfl
    have h6 : evalOpR R (.sqrt (.add .real .nil (.div .real .nil (.ref .real [] "__ssq") (.const (n : ℝ))) (.const epsilon))) s3 = some (Tile.scalar (some (Real.sqrt (variance xRow + epsilon)))) := by
      conv_lhs => unfold evalOpR
      rw [h5]; rfl
    have h7 : evalOpR R (.const (1 : ℝ)) s3 = some (Tile.scalar (some 1)) := by unfold evalOpR; rfl
    conv_lhs => unfold evalOpR
    rw [h7, h6]
    change some (Tile.scalar (dtype := .real) (some (1 / Real.sqrt (variance xRow + epsilon)))) =
      some (Tile.scalar (dtype := .real) (some (invStd xRow)))
    rw [invStd, one_div]
  let s4 := s3.setReg "__rstd" .real [] (Tile.scalar (some (invStd xRow)))
  have hstRstd := stepStmtR_assign_real R "__rstd" _ s3 (invStd xRow) hrstdEval
  refine ⟨s4, ?_, h3m.trans h1m, h3p.trans h1p, ?_, ?_, ?_⟩
  · unfold computeRowStatsStmts
    dsimp only [s2, xAtJ] at hL2
    dsimp only [s4]
    rw [stepStmtsR_append, stepStmtsR_append, stepStmtsR_append, hL1]
    simp only [Option.bind, stepStmtsR, hstMu, hL2, hstRstd]
  · simp [s4, BlockState.setReg, show ("__mu" : RegName) ≠ "__rstd" by decide,
      h3reg .real [] "__mu" (by decide) (by decide), hs2mu]
  · simp [s4, BlockState.setReg]
  · intro d sh r h1 h2 h3 h4 h5
    simp [s4, BlockState.setReg, h5, h3reg d sh r h2 h3, hs2reg d sh r h1 h2 h3 h4 h5]

/-! ## Section 1: LayerNorm Forward (`hasBias = Bool.false` and `Bool.true`) -/

/-- Triton single-row LayerNorm forward descriptor wrapping landed `Source._forward`. -/
structure TritonLNFwdProg where
  m : Nat
  n : Nat
  block : Nat
  hasBias : Bool

/-- Project one row's LayerNorm forward outputs (`"y"[row*n..row*n+n)`, `"mean"[row]`, `"rstd"[row]`)
from an executed `BlockState t` onto `s`. -/
def projectLNFwdTriton (n : Nat) (s t : BlockState) : BlockState :=
  let row := s.pids 0
  { s with
    mem := fun r o =>
      if r = ⟨"y"⟩ ∧ row * n ≤ o ∧ o < row * n + n then
        MemCell.real (t.readMem ⟨"y"⟩ o)
      else if r = ⟨"mean"⟩ ∧ o = row then
        MemCell.real (t.readMem ⟨"mean"⟩ row)
      else if r = ⟨"rstd"⟩ ∧ o = row then
        MemCell.real (t.readMem ⟨"rstd"⟩ row)
      else s.mem r o }

/-- Triton LayerNorm forward `FrontendSemantics`: executes landed `Source._forward` and
projects the active row's outputs (`"y"`, `"mean"`, `"rstd"`). -/
def tritonLayerNormFwdFrontend : FrontendSemantics TritonLNFwdProg where
  inputs p := if p.hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩]
  outputs _ := [⟨"y"⟩, ⟨"mean"⟩, ⟨"rstd"⟩]
  run p _R s :=
    if 0 < p.n ∧ p.n ≤ p.block ∧ s.pids 0 < p.m then
      match exec (Source._forward ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ ⟨"mean"⟩ ⟨"rstd"⟩ p.n p.block p.hasBias).eraseDType.toAlgKernel s with
      | some t => some (projectLNFwdTriton p.n s t)
      | none => none
    else none

/-- Lowered `AlgKernel` for single-row LayerNorm forward (`withTileLangGuards = Bool.false` for Triton;
`Bool.true` for TileLang with `guardConstExact .fp32 (n : ℝ)` and `roundVia .fp32`). -/
def lnFwdAlg (m n : Nat) (hasBias withTileLangGuards : Bool) : AlgKernel where
  inputs := if hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩]
  outputs := [⟨"y"⟩, ⟨"mean"⟩, ⟨"rstd"⟩]
  body :=
    [ .ifThenElse (.lt .nat .nil (.programId 0) (.constNat m))
        ((if withTileLangGuards then [guardConstExact .fp32 (n : ℝ)] else []) ++
         computeRowStatsStmts n (.programId 0) ++
         [ .store .real [] (.region ⟨"mean"⟩ (.programId 0))
             (if withTileLangGuards then roundVia .fp32 (.ref .real [] "__mu") else .ref .real [] "__mu") .none,
           .store .real [] (.region ⟨"rstd"⟩ (.programId 0))
             (if withTileLangGuards then roundVia .fp32 (.ref .real [] "__rstd") else .ref .real [] "__rstd") .none,
           .forLoop "__j" n
             [ .store .real []
                 (.region ⟨"y"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j")))
                 (let scaled : Op .real [] :=
                    .mul .real .nil
                      (.mul .real .nil
                        (.sub .real .nil
                          (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none)
                          (.ref .real [] "__mu"))
                        (.ref .real [] "__rstd"))
                      (.load .real (.region ⟨"w"⟩ (.ref .nat [] "__j")) .none)
                  let yVal : Op .real [] :=
                    if hasBias then .add .real .nil scaled (.load .real (.region ⟨"b"⟩ (.ref .nat [] "__j")) .none)
                    else scaled
                  if withTileLangGuards then roundVia .fp32 yVal else yVal)
                 .none ] ])
        [ failStmt ] ]

private theorem lnFwdWriteLoop_spec (R : RoundingModel) (n : Nat) (hasBias withRound : Bool)
    (s0 : BlockState) (muVal rstdVal : ℝ)
    (k : Nat) (hk : k ≤ n) (s : BlockState)
    (hpids : s.pids = s0.pids)
    (hmu : s.regs .real [] "__mu" = some (Tile.scalar (some muVal)))
    (hrstd : s.regs .real [] "__rstd" = some (Tile.scalar (some rstdVal)))
    (hx : ∀ o, s.mem ⟨"x"⟩ o = s0.mem ⟨"x"⟩ o)
    (hw : ∀ o, s.mem ⟨"w"⟩ o = s0.mem ⟨"w"⟩ o)
    (hb : ∀ o, s.mem ⟨"b"⟩ o = s0.mem ⟨"b"⟩ o) :
    let row := s0.pids 0
    ∃ F, stepForLoopAuxR R "__j" k n
      [ .store .real []
          (.region ⟨"y"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j")))
          (let scaled : Op .real [] :=
             .mul .real .nil
               (.mul .real .nil
                 (.sub .real .nil
                   (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none)
                   (.ref .real [] "__mu"))
                 (.ref .real [] "__rstd"))
               (.load .real (.region ⟨"w"⟩ (.ref .nat [] "__j")) .none)
           let yVal : Op .real [] :=
             if hasBias then .add .real .nil scaled (.load .real (.region ⟨"b"⟩ (.ref .nat [] "__j")) .none)
             else scaled
           if withRound then roundVia .fp32 yVal else yVal)
          .none ] s = some F ∧
      (∀ j, k ≤ j → j < n →
        let rawY := (s0.readMem ⟨"x"⟩ (row * n + j) - muVal) * rstdVal * s0.readMem ⟨"w"⟩ j +
          if hasBias then s0.readMem ⟨"b"⟩ j else 0
        F.mem ⟨"y"⟩ (row * n + j) = MemCell.real (if withRound then R.round .fp32 rawY else rawY)) ∧
      (∀ r o, (r ≠ ⟨"y"⟩ ∨ ∀ j, k ≤ j → j < n → o ≠ row * n + j) → F.mem r o = s.mem r o) := by
  intro row
  by_cases heq : k = n
  · subst heq
    exact ⟨s, stepForLoopAuxR_self R "__j" k _ s, fun _ h1 h2 => by omega, fun _ _ _ => rfl⟩
  · have hlt : k < n := by omega
    let s1 := s.setReg "__j" .nat [] (Tile.scalar k)
    have hs1p : s1.pids 0 = row := by simp [s1, BlockState.setReg, hpids, row]
    have hs1j : s1.regs .nat [] "__j" = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    have hs1mu : s1.regs .real [] "__mu" = some (Tile.scalar (some muVal)) := by
      simp [s1, BlockState.setReg, show ("__mu" : RegName) ≠ "__j" by decide, hmu]
    have hs1rstd : s1.regs .real [] "__rstd" = some (Tile.scalar (some rstdVal)) := by
      simp [s1, BlockState.setReg, show ("__rstd" : RegName) ≠ "__j" by decide, hrstd]
    have hoff : evalOpR R (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j")) s1 =
        some (Tile.scalar (row * n + k)) := by
      have h1 : evalOpR R (.programId 0) s1 = some (Tile.scalar row) := by
        conv_lhs => unfold evalOpR
        simp [hs1p]
      have h2 : evalOpR R (.constNat n) s1 = some (Tile.scalar n) := by unfold evalOpR; rfl
      have h3 : evalOpR R (.mul .nat .nil (.programId 0) (.constNat n)) s1 = some (Tile.scalar (row * n)) := by
        conv_lhs => unfold evalOpR
        rw [h1, h2]; rfl
      have h4 : evalOpR R (.ref .nat [] "__j") s1 = some (Tile.scalar k) := by
        conv_lhs => unfold evalOpR
        exact hs1j
      conv_lhs => unfold evalOpR
      rw [h3, h4]; rfl
    have hxj : evalOpR R (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none) s1 = some (Tile.scalar (some (s0.readMem ⟨"x"⟩ (row * n + k)))) := by
      have hl := evalOpR_load_real R ⟨"x"⟩ _ s1 _ hoff
      have hm : s1.readMem ⟨"x"⟩ (row * n + k) = s0.readMem ⟨"x"⟩ (row * n + k) := by
        simp [BlockState.readMem, s1, BlockState.setReg, hx]
      rwa [hm] at hl
    have hmuE : evalOpR R (.ref .real [] "__mu") s1 = some (Tile.scalar (some muVal)) := by
      conv_lhs => unfold evalOpR
      exact hs1mu
    have hrstdE : evalOpR R (.ref .real [] "__rstd") s1 = some (Tile.scalar (some rstdVal)) := by
      conv_lhs => unfold evalOpR
      exact hs1rstd
    have hjE : evalOpR R (.ref .nat [] "__j") s1 = some (Tile.scalar k) := by
      conv_lhs => unfold evalOpR
      exact hs1j
    have hwj : evalOpR R (.load .real (.region ⟨"w"⟩ (.ref .nat [] "__j")) .none) s1 =
        some (Tile.scalar (some (s0.readMem ⟨"w"⟩ k))) := by
      have hl := evalOpR_load_real R ⟨"w"⟩ _ s1 _ hjE
      have hm : s1.readMem ⟨"w"⟩ k = s0.readMem ⟨"w"⟩ k := by simp [BlockState.readMem, s1, BlockState.setReg, hw]
      rwa [hm] at hl
    have hsc : evalOpR R (.mul .real .nil (.mul .real .nil (.sub .real .nil
        (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none)
        (.ref .real [] "__mu")) (.ref .real [] "__rstd"))
        (.load .real (.region ⟨"w"⟩ (.ref .nat [] "__j")) .none)) s1 =
        some (Tile.scalar (some ((s0.readMem ⟨"x"⟩ (row * n + k) - muVal) * rstdVal * s0.readMem ⟨"w"⟩ k))) := by
      have h1 : evalOpR R (.sub .real .nil (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none) (.ref .real [] "__mu")) s1 =
          some (Tile.scalar (some (s0.readMem ⟨"x"⟩ (row * n + k) - muVal))) := by
        conv_lhs => unfold evalOpR
        rw [hxj, hmuE]; rfl
      have h2 : evalOpR R (.mul .real .nil (.sub .real .nil (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none) (.ref .real [] "__mu")) (.ref .real [] "__rstd")) s1 =
          some (Tile.scalar (some ((s0.readMem ⟨"x"⟩ (row * n + k) - muVal) * rstdVal))) := by
        conv_lhs => unfold evalOpR
        rw [h1, hrstdE]; rfl
      conv_lhs => unfold evalOpR
      rw [h2, hwj]; rfl
    let rawYK := (s0.readMem ⟨"x"⟩ (row * n + k) - muVal) * rstdVal * s0.readMem ⟨"w"⟩ k +
      if hasBias then s0.readMem ⟨"b"⟩ k else 0
    let scaledOp : Op .real [] :=
      .mul .real .nil (.mul .real .nil (.sub .real .nil
        (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none)
        (.ref .real [] "__mu")) (.ref .real [] "__rstd"))
        (.load .real (.region ⟨"w"⟩ (.ref .nat [] "__j")) .none)
    have hyRaw : evalOpR R (if hasBias then .add .real .nil scaledOp (.load .real (.region ⟨"b"⟩ (.ref .nat [] "__j")) .none) else scaledOp) s1 =
        some (Tile.scalar (some rawYK)) := by
      by_cases hbi : hasBias = Bool.true
      · simp only [hbi, ↓reduceIte, rawYK]
        have hbj : evalOpR R (.load .real (.region ⟨"b"⟩ (.ref .nat [] "__j")) .none) s1 =
            some (Tile.scalar (some (s0.readMem ⟨"b"⟩ k))) := by
          have hl := evalOpR_load_real R ⟨"b"⟩ _ s1 _ hjE
          have hm : s1.readMem ⟨"b"⟩ k = s0.readMem ⟨"b"⟩ k := by simp [BlockState.readMem, s1, BlockState.setReg, hb]
          rwa [hm] at hl
        conv_lhs => unfold evalOpR
        rw [hsc, hbj]; rfl
      · simp only [rawYK, hbi, Bool.false_eq_true, ↓reduceIte, add_zero]
        dsimp only [scaledOp]; exact hsc
    let vK := if withRound then R.round .fp32 rawYK else rawYK
    let yValOp : Op .real [] := if hasBias then .add .real .nil scaledOp (.load .real (.region ⟨"b"⟩ (.ref .nat [] "__j")) .none) else scaledOp
    have hyVal : evalOpR R (if withRound then roundVia .fp32 yValOp else yValOp) s1 = some (Tile.scalar (some vK)) := by
      by_cases hwr : withRound = Bool.true
      · simp only [hwr, vK]
        exact evalOpR_roundVia R .fp32 _ s1 rawYK hyRaw
      · simp only [hwr, ↓reduceIte, vK]
        exact hyRaw
    have hstep1 := stepStmtR_store_real R ⟨"y"⟩ _ _ s1 (row * n + k) vK hoff hyVal
    let s2 := s1.writeMemTyped .real ⟨"y"⟩ (row * n + k) (some vK)
    have hXNeY : (⟨"x"⟩ : RegionName) ≠ ⟨"y"⟩ := by decide
    have hWNeY : (⟨"w"⟩ : RegionName) ≠ ⟨"y"⟩ := by decide
    have hBNeY : (⟨"b"⟩ : RegionName) ≠ ⟨"y"⟩ := by decide
    obtain ⟨F, hRest, hFOut, hFFrame⟩ :=
      lnFwdWriteLoop_spec R n hasBias withRound s0 muVal rstdVal (k + 1) (by omega) s2
        hpids hs1mu hs1rstd
        (fun o => (writeMemTyped_real_miss s1 ⟨"y"⟩ ⟨"x"⟩ (row * n + k) o vK (Or.inl hXNeY)).trans (hx o))
        (fun o => (writeMemTyped_real_miss s1 ⟨"y"⟩ ⟨"w"⟩ (row * n + k) o vK (Or.inl hWNeY)).trans (hw o))
        (fun o => (writeMemTyped_real_miss s1 ⟨"y"⟩ ⟨"b"⟩ (row * n + k) o vK (Or.inl hBNeY)).trans (hb o))
    refine ⟨F, ?_, ?_, ?_⟩
    · rw [stepForLoopAuxR_lt R "__j" k n _ s hlt]
      dsimp only [s1, yValOp, scaledOp] at hstep1
      simp only [stepStmtsR, hstep1, Option.bind]
      exact hRest
    · intro j hkj hjn
      by_cases hjk : j = k
      · subst hjk
        rw [hFFrame ⟨"y"⟩ (row * n + j) (Or.inr fun j' hj' _ heq => by dsimp only [row] at heq; omega)]
        exact writeMemTyped_real_hit s1 ⟨"y"⟩ (row * n + j) vK
      · exact hFOut j (by omega) hjn
    · intro r o h
      rw [hFFrame r o (h.imp id fun ho j' hj' hjn => ho j' (by omega) hjn)]
      apply writeMemTyped_real_miss
      exact h.imp id fun ho => ho k le_rfl hlt
termination_by n - k

private theorem lnFwdAlg_execR_ok (R : RoundingModel) (m n : Nat) (hasBias withGuard : Bool)
    (s : BlockState) (hrow : s.pids 0 < m)
    (hNExact : withGuard = Bool.true → R.round .fp32 (n : ℝ) = (n : ℝ)) :
    let row := s.pids 0
    let xRow : Row n := fun j => s.readMem ⟨"x"⟩ (row * n + j.val)
    let wRow : Row n := fun j => s.readMem ⟨"w"⟩ j.val
    let bOpt : Option (Row n) := if hasBias then some (fun j => s.readMem ⟨"b"⟩ j.val) else none
    ∃ F, execR R (lnFwdAlg m n hasBias withGuard) s = some F ∧
      F.mem ⟨"mean"⟩ row = MemCell.real (if withGuard then R.round .fp32 (mean xRow) else mean xRow) ∧
      F.mem ⟨"rstd"⟩ row = MemCell.real (if withGuard then R.round .fp32 (invStd xRow) else invStd xRow) ∧
      (∀ j : Fin n, F.mem ⟨"y"⟩ (row * n + j.val) =
        MemCell.real (if withGuard then R.round .fp32 (affine xRow wRow bOpt j) else affine xRow wRow bOpt j)) ∧
      (∀ r o, ¬ (r = ⟨"y"⟩ ∧ row * n ≤ o ∧ o < row * n + n) →
        ¬ (r = ⟨"mean"⟩ ∧ o = row) → ¬ (r = ⟨"rstd"⟩ ∧ o = row) → F.mem r o = s.mem r o) := by
  intro row xRow wRow bOpt
  have hCond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat m)) s = some (Tile.scalar Bool.true) := by

    rw [evalOpR_pid0_lt, decide_eq_true hrow]
  have hGuardStep : stepStmtsR R (if withGuard then [guardConstExact .fp32 (n : ℝ)] else []) s = some s := by
    cases withGuard
    · simp only [Bool.false_eq_true, ↓reduceIte, stepStmtsR]
    · simp only [↓reduceIte, stepStmtsR, stepStmtR_guardConstExact, hNExact rfl]
  obtain ⟨sStats, hStats, hStM, hStP, hStMu, hStRstd, _⟩ :=
    run_computeRowStats R n (.programId 0) row s (fun s' _ hp _ => by
      conv_lhs => unfold evalOpR
      simp [hp, row])
  have hpidSt : evalOpR R (.programId 0) sStats = some (Tile.scalar row) := by
    conv_lhs => unfold evalOpR
    simp [hStP, row]
  have hmuOp : evalOpR R (if withGuard then roundVia .fp32 (.ref .real [] "__mu") else .ref .real [] "__mu") sStats =
      some (Tile.scalar (some (if withGuard then R.round .fp32 (mean xRow) else mean xRow))) := by
    have hraw : evalOpR R (.ref .real [] "__mu") sStats = some (Tile.scalar (some (mean xRow))) := by
      conv_lhs => unfold evalOpR
      exact hStMu
    by_cases hg : withGuard = Bool.true
    · simp only [hg]; exact evalOpR_roundVia R .fp32 _ sStats (mean xRow) hraw
    · simp only [hg, ↓reduceIte]; exact hraw
  have hstMean := stepStmtR_store_real R ⟨"mean"⟩ (.programId 0) _ sStats row _ hpidSt hmuOp
  let sM := sStats.writeMemTyped .real ⟨"mean"⟩ row (some (if withGuard then R.round .fp32 (mean xRow) else mean xRow))
  have hpidM : evalOpR R (.programId 0) sM = some (Tile.scalar row) := by
    conv_lhs => unfold evalOpR
    simp [sM, BlockState.writeMemTyped, hStP, row]
  have hrstdOp : evalOpR R (if withGuard then roundVia .fp32 (.ref .real [] "__rstd") else .ref .real [] "__rstd") sM =
      some (Tile.scalar (some (if withGuard then R.round .fp32 (invStd xRow) else invStd xRow))) := by
    have hraw : evalOpR R (.ref .real [] "__rstd") sM = some (Tile.scalar (some (invStd xRow))) := by
      conv_lhs => unfold evalOpR
      exact hStRstd
    by_cases hg : withGuard = Bool.true
    · simp only [hg]; exact evalOpR_roundVia R .fp32 _ sM (invStd xRow) hraw
    · simp only [hg, ↓reduceIte]; exact hraw
  have hstRstd := stepStmtR_store_real R ⟨"rstd"⟩ (.programId 0) _ sM row _ hpidM hrstdOp
  let sR := sM.writeMemTyped .real ⟨"rstd"⟩ row (some (if withGuard then R.round .fp32 (invStd xRow) else invStd xRow))
  have hXNeM : (⟨"x"⟩ : RegionName) ≠ ⟨"mean"⟩ := by decide
  have hXNeR : (⟨"x"⟩ : RegionName) ≠ ⟨"rstd"⟩ := by decide
  have hWNeM : (⟨"w"⟩ : RegionName) ≠ ⟨"mean"⟩ := by decide
  have hWNeR : (⟨"w"⟩ : RegionName) ≠ ⟨"rstd"⟩ := by decide
  have hBNeM : (⟨"b"⟩ : RegionName) ≠ ⟨"mean"⟩ := by decide
  have hBNeR : (⟨"b"⟩ : RegionName) ≠ ⟨"rstd"⟩ := by decide
  obtain ⟨F, hYLoop, hFY, hFFrame⟩ :=
    lnFwdWriteLoop_spec R n hasBias withGuard s (mean xRow) (invStd xRow) 0 (Nat.zero_le n) sR
      hStP hStMu hStRstd
      (fun o => (writeMemTyped_real_miss sM ⟨"rstd"⟩ ⟨"x"⟩ row o _ (Or.inl hXNeR)).trans
        ((writeMemTyped_real_miss sStats ⟨"mean"⟩ ⟨"x"⟩ row o _ (Or.inl hXNeM)).trans (congrFun (congrFun hStM _) _)))
      (fun o => (writeMemTyped_real_miss sM ⟨"rstd"⟩ ⟨"w"⟩ row o _ (Or.inl hWNeR)).trans
        ((writeMemTyped_real_miss sStats ⟨"mean"⟩ ⟨"w"⟩ row o _ (Or.inl hWNeM)).trans (congrFun (congrFun hStM _) _)))
      (fun o => (writeMemTyped_real_miss sM ⟨"rstd"⟩ ⟨"b"⟩ row o _ (Or.inl hBNeR)).trans
        ((writeMemTyped_real_miss sStats ⟨"mean"⟩ ⟨"b"⟩ row o _ (Or.inl hBNeM)).trans (congrFun (congrFun hStM _) _)))
  refine ⟨F, ?_, ?_, ?_, ?_, ?_⟩
  · unfold execR lnFwdAlg
    simp only [stepStmtsR, stepStmtR, hCond, Tile.scalar, ↓reduceIte, bind, Option.bind]
    dsimp only [sM] at hstRstd
    dsimp only [sR, sM] at hYLoop
    rw [stepStmtsR_append, stepStmtsR_append, hGuardStep]
    simp only [Option.bind, hStats, stepStmtsR, hstMean, hstRstd, stepStmtR, hYLoop]
  · rw [hFFrame ⟨"mean"⟩ row (Or.inl (by decide)),
        writeMemTyped_real_miss sM ⟨"rstd"⟩ ⟨"mean"⟩ row row _ (Or.inl (by decide))]
    exact writeMemTyped_real_hit sStats ⟨"mean"⟩ row _
  · rw [hFFrame ⟨"rstd"⟩ row (Or.inl (by decide))]
    exact writeMemTyped_real_hit sM ⟨"rstd"⟩ row _
  · intro j
    rw [hFY j.val (Nat.zero_le _) j.isLt]
    congr 1
    have haff : (s.readMem ⟨"x"⟩ (row * n + j.val) - mean xRow) * invStd xRow * s.readMem ⟨"w"⟩ j.val +
        (if hasBias then s.readMem ⟨"b"⟩ j.val else 0) = affine xRow wRow bOpt j := by
      by_cases hbi : hasBias = Bool.true
      · simp [hbi, affine, normalized, center, xRow, wRow, bOpt]
      · simp [hbi, affine, normalized, center, xRow, wRow, bOpt]
    rw [haff]
  · intro r o hny hnm hnr
    rw [hFFrame r o (by
      by_cases hr : r = ⟨"y"⟩
      · exact Or.inr fun j _ hjn heq => hny ⟨hr, by dsimp only [row] at *; omega, by dsimp only [row] at *; omega⟩
      · exact Or.inl hr)]
    rw [writeMemTyped_real_miss sM ⟨"rstd"⟩ r row o _ (by by_cases hr : r = ⟨"rstd"⟩; exact Or.inr fun h => hnr ⟨hr, h⟩; exact Or.inl hr)]
    rw [writeMemTyped_real_miss sStats ⟨"mean"⟩ r row o _ (by by_cases hr : r = ⟨"mean"⟩; exact Or.inr fun h => hnm ⟨hr, h⟩; exact Or.inl hr)]
    rw [hStM]

private theorem lnFwdAlg_execR_oob (R : RoundingModel) (m n : Nat) (hasBias withGuard : Bool)
    (s : BlockState) (hoob : ¬ s.pids 0 < m) :
    execR R (lnFwdAlg m n hasBias withGuard) s = none := by
  have hCond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat m)) s = some (Tile.scalar Bool.false) := by

    rw [evalOpR_pid0_lt, decide_eq_false hoob]
  unfold execR lnFwdAlg
  simp only [stepStmtsR, stepStmtR, hCond, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
    stepStmtR_failStmt, bind, Option.bind]

/-- Triton LayerNorm forward projection (`Projection tritonLayerNormFwdFrontend`). -/
def tritonLayerNormFwdProjection : Projection tritonLayerNormFwdFrontend where
  lower p :=
    if 0 < p.n ∧ p.n ≤ p.block then some (lnFwdAlg p.m p.n p.hasBias Bool.false) else none
  ports := by
    intro p k hlow
    by_cases hok : 0 < p.n ∧ p.n ≤ p.block
    · simp only [hok, and_self, ↓reduceIte, Option.some.injEq] at hlow
      subst hlow; exact ⟨rfl, rfl⟩
    · simp only [hok, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    by_cases hok : 0 < p.n ∧ p.n ≤ p.block
    · simp only [hok, and_self, ↓reduceIte, Option.some.injEq] at hlow
      subst hlow
      rcases hok with ⟨hn0, hnb⟩
      by_cases hrow : s.pids 0 < p.m
      · obtain ⟨F1, hExec1, hM1, hR1, hY1, hFr1⟩ :=
          lnFwdAlg_execR_ok R p.m p.n p.hasBias Bool.false s hrow (fun h => by cases h)
        obtain ⟨t, hTriExec, hTriMean, hTriRstd⟩ :=
          LayerNorm.forwardStats_exec p.n p.block hnb s p.hasBias
        have hSrc : tritonLayerNormFwdFrontend.run p R s = some (projectLNFwdTriton p.n s t) := by
          dsimp only [tritonLayerNormFwdFrontend]
          simp only [hn0, hnb, hrow, and_self, ↓reduceIte, hTriExec]
        rw [hExec1, hSrc]
        simp only [Option.map_some, Option.some.injEq]
        funext r o
        unfold projectLNFwdTriton
        by_cases hy : r = ⟨"y"⟩ ∧ s.pids 0 * p.n ≤ o ∧ o < s.pids 0 * p.n + p.n
        · rcases hy with ⟨rfl, h1, h2⟩
          simp only [h1, h2, and_self, ↓reduceIte]
          let j : Fin p.n := ⟨o - s.pids 0 * p.n, by omega⟩
          have hoEq : o = s.pids 0 * p.n + j.val := by dsimp only [j]; omega
          have hTriY := LayerNorm.forward_exec p.n p.block hnb s p.hasBias j
          rw [hTriExec] at hTriY
          simp only [Option.map_some, Option.some.injEq] at hTriY
          have hL := hY1 j
          rw [← hoEq] at hL hTriY
          rw [hL, hTriY]; rfl
        · by_cases hm : r = ⟨"mean"⟩ ∧ o = s.pids 0
          · rcases hm with ⟨rfl, rfl⟩
            simp only [hy, ↓reduceIte, and_self, hM1, hTriMean]; rfl
          · by_cases hr : r = ⟨"rstd"⟩ ∧ o = s.pids 0
            · rcases hr with ⟨rfl, rfl⟩
              simp only [hy, hm, ↓reduceIte, and_self, hR1, hTriRstd]; rfl
            · simp only [hy, hm, hr, ↓reduceIte]
              exact hFr1 r o hy hm hr
      · rw [lnFwdAlg_execR_oob R p.m p.n p.hasBias Bool.false s hrow]
        dsimp only [tritonLayerNormFwdFrontend]
        simp [hrow]
    · simp only [hok, ↓reduceIte] at hlow; cases hlow

/-! ### TileLang LayerNorm forward frontend (AST-driven via `LayerNorm.Tile.execTileLangCta`) -/

/-- Parse `(m, n, hasBias)` structurally from a direct TileLang LayerNorm forward `Program`. -/
def parseLNFwdDims (p : Program) : Option (Nat × Nat × Bool) :=
  if p.mode == .tileLang && p.fastMath == some Bool.false && p.accepted then
    match p.definition with
    | .direct ⟨_, [.required `X, .required `W, .required `B, .required `Mean, .required `Rstd],
        [ .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
          .annotate `W (.list [.integer n1]) (.ident `T.float32),
          .annotate `B (.list [.integer n2]) (.ident `T.float32),
          .annotate `Mean (.list [.integer m1]) (.ident `T.float32),
          .annotate `Rstd (.list [.integer m2]) (.ident `T.float32),
          .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m3, .integer n3]), .pos (.ident `T.float32)]),
          .kernel [.pos (.integer m4), .keyword `threads (.integer 128)] [`row] _,
          .ret (.ident `Y) ]⟩ =>
      if m == m1 && m == m2 && m == m3 && m == m4 && n == n1 && n == n2 && n == n3 &&
          m ≤ 2 ^ 31 && 0 < n && n < 2 ^ 31 then some (m, n, Bool.true) else none
    | .direct ⟨_, [.required `X, .required `W, .required `Mean, .required `Rstd],
        [ .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
          .annotate `W (.list [.integer n1]) (.ident `T.float32),
          .annotate `Mean (.list [.integer m1]) (.ident `T.float32),
          .annotate `Rstd (.list [.integer m2]) (.ident `T.float32),
          .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m3, .integer n3]), .pos (.ident `T.float32)]),
          .kernel [.pos (.integer m4), .keyword `threads (.integer 128)] [`row] _,
          .ret (.ident `Y) ]⟩ =>
      if m == m1 && m == m2 && m == m3 && m == m4 && n == n1 && n == n3 &&
          m ≤ 2 ^ 31 && 0 < n && n < 2 ^ 31 then some (m, n, Bool.false) else none
    | _ => none
  else none

theorem parseLNFwdDims_forwardKernel {m n : Nat} (hm : m ≤ 2 ^ 31) (hn0 : 0 < n) (hn : n < 2 ^ 31)
    (hasBias : Bool) :
    parseLNFwdDims (LayerNorm.Tile.forwardKernel m n hasBias) = some (m, n, hasBias) := by
  unfold parseLNFwdDims
  rw [LayerNorm.Tile.forwardKernel_fastMath, LayerNorm.Tile.forwardKernel_accepted]
  have hmode : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  have hfm : (some Bool.false == some Bool.false) = Bool.true := by decide
  cases hasBias
  · dsimp only [LayerNorm.Tile.forwardKernel, LayerNorm.Tile.forwardNoBiasTemplate]
    simp only [hmode, hfm, beq_self_eq_true, Bool.false_eq_true, decide_eq_true hm, decide_eq_true hn0, decide_eq_true hn,
      Bool.and_self, ↓reduceIte]
  · dsimp only [LayerNorm.Tile.forwardKernel, LayerNorm.Tile.forwardBiasTemplate]
    simp only [hmode, hfm, beq_self_eq_true, Bool.false_eq_true, decide_eq_true hm, decide_eq_true hn0, decide_eq_true hn,
      Bool.and_self, ↓reduceIte]

/-- Initialize rank-0 `DistState` from `BlockState` for TileLang LayerNorm forward. -/
def lnFwdDistInit (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 ∧ a.region = ⟨(`X).toString⟩ then .of .fp32 (some (s.readMem ⟨"x"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`W).toString⟩ then .of .fp32 (some (s.readMem ⟨"w"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`B).toString⟩ then .of .fp32 (some (s.readMem ⟨"b"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`Mean).toString⟩ then .of .fp32 (some (s.readMem ⟨"mean"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`Rstd).toString⟩ then .of .fp32 (some (s.readMem ⟨"rstd"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`Y).toString⟩ then .of .fp32 (some (s.readMem ⟨"y"⟩ a.offset))
      else .of .fp32 (some 0) }

theorem lnFwdDistInit_numRanks (s : BlockState) : 0 < (lnFwdDistInit s).numRanks := by change 0 < 1; omega

theorem lnFwdDistInit_X (s : BlockState) (off : Nat) :
    (lnFwdDistInit s).cell (LayerNorm.Tile.addr `X off) = .of .fp32 (some (s.readMem ⟨"x"⟩ off)) := by
  simp [lnFwdDistInit, LayerNorm.Tile.addr]

theorem lnFwdDistInit_W (s : BlockState) (off : Nat) :
    (lnFwdDistInit s).cell (LayerNorm.Tile.addr `W off) = .of .fp32 (some (s.readMem ⟨"w"⟩ off)) := by
  have h1 : (`W).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  simp [lnFwdDistInit, LayerNorm.Tile.addr, h1]

theorem lnFwdDistInit_B (s : BlockState) (off : Nat) :
    (lnFwdDistInit s).cell (LayerNorm.Tile.addr `B off) = .of .fp32 (some (s.readMem ⟨"b"⟩ off)) := by
  have h1 : (`B).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  have h2 : (`B).toString ≠ (`W).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  simp [lnFwdDistInit, LayerNorm.Tile.addr, h1, h2]

/-- Project TileLang LayerNorm forward row outputs (`Y`, `Mean`, `Rstd`) back onto `BlockState`. -/
def projectLNFwdTileLang (n : Nat) (s : BlockState) (σ : DistState) : BlockState :=
  let row := s.pids 0
  { s with
    mem := fun r o =>
      if r = ⟨"y"⟩ ∧ row * n ≤ o ∧ o < row * n + n then
        MemCell.of .real (readFloat .fp32 (σ.cell (LayerNorm.Tile.addr `Y o)))
      else if r = ⟨"mean"⟩ ∧ o = row then
        MemCell.of .real (readFloat .fp32 (σ.cell (LayerNorm.Tile.addr `Mean row)))
      else if r = ⟨"rstd"⟩ ∧ o = row then
        MemCell.of .real (readFloat .fp32 (σ.cell (LayerNorm.Tile.addr `Rstd row)))
      else s.mem r o }

/-- TileLang LayerNorm forward `FrontendSemantics`: executes `p : Program` directly via landed
AST-driven `LayerNorm.Tile.execTileLangCta` (ZERO tag dispatch). -/
def tilelangLayerNormFwdFrontend : FrontendSemantics Program where
  inputs p :=
    match parseLNFwdDims p with
    | some (_, _, Bool.true) => [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩]
    | _ => [⟨"x"⟩, ⟨"w"⟩]
  outputs _ := [⟨"y"⟩, ⟨"mean"⟩, ⟨"rstd"⟩]
  run p R s :=
    match parseLNFwdDims p with
    | some (m, n, _hasBias) =>
      if s.pids 0 < m ∧ R.round .fp32 (n : ℝ) = (n : ℝ) then
        match LayerNorm.Tile.execTileLangCta R p ⟨0, [s.pids 0]⟩ (lnFwdDistInit s) with
        | .ok σ' => some (projectLNFwdTileLang n s σ')
        | .error _ => none
      else none
    | none => none

/-- TileLang LayerNorm forward `Projection`: structurally recognizes `forwardKernel m n hasBias`
and lowers to `lnFwdAlg m n hasBias Bool.true`. -/
def tilelangLayerNormFwdProjection : Projection tilelangLayerNormFwdFrontend where
  lower p :=
    match parseLNFwdDims p with
    | some (m, n, hasBias) =>
      open Classical in
      if p.definition = (LayerNorm.Tile.forwardKernel m n hasBias).definition then
        some (lnFwdAlg m n hasBias Bool.true)
      else none
    | none => none
  ports := by
    intro p k hlow
    cases hparse : parseLNFwdDims p with
    | none => simp [hparse] at hlow
    | some dims =>
      rcases dims with ⟨m, n, hasBias⟩
      simp only [hparse] at hlow
      by_cases hdef : p.definition = (LayerNorm.Tile.forwardKernel m n hasBias).definition
      · simp only [hdef, ↓reduceIte, Option.some.injEq] at hlow
        subst hlow
        refine ⟨?_, rfl⟩
        dsimp only [tilelangLayerNormFwdFrontend, lnFwdAlg]
        rw [hparse]
        cases hasBias <;> rfl
      · simp only [hdef, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    cases hparse : parseLNFwdDims p with
    | none => simp [hparse] at hlow
    | some dims =>
      rcases dims with ⟨m, n, hasBias⟩
      simp only [hparse] at hlow
      by_cases hdef : p.definition = (LayerNorm.Tile.forwardKernel m n hasBias).definition
      · simp only [hdef, ↓reduceIte, Option.some.injEq] at hlow
        subst hlow
        have hbounds : p.mode = .tileLang ∧ p.accepted = Bool.true ∧ m ≤ 2 ^ 31 ∧ 0 < n ∧ n < 2 ^ 31 := by
          unfold parseLNFwdDims at hparse
          by_cases hhead : (p.mode == .tileLang && p.fastMath == some Bool.false && p.accepted) = Bool.true
          · simp only [hhead, ↓reduceIte] at hparse
            rcases Bool.and_eq_true_iff.mp hhead with ⟨hhead', hacc⟩
            rcases Bool.and_eq_true_iff.mp hhead' with ⟨hmode, _⟩
            have hmodeEq : p.mode = .tileLang := by
              cases hpm : p.mode with
              | tileLang => rfl
              | tileScale => rw [hpm] at hmode; exact absurd hmode (by decide)
            split at hparse
            · split at hparse
              · rename_i hc
                simp only [Option.some.injEq, Prod.mk.injEq] at hparse
                rcases hparse with ⟨rfl, rfl, _⟩
                simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
                exact ⟨hmodeEq, hacc, hc.1.1.2, hc.1.2, hc.2⟩
              · cases hparse
            · split at hparse
              · rename_i hc
                simp only [Option.some.injEq, Prod.mk.injEq] at hparse
                rcases hparse with ⟨rfl, rfl, _⟩
                simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
                exact ⟨hmodeEq, hacc, hc.1.1.2, hc.1.2, hc.2⟩
              · cases hparse
            · cases hparse
          · simp only [hhead, ↓reduceIte] at hparse; cases hparse
        rcases hbounds with ⟨hmode, hacc, hm, hn0, hn⟩
        have hExecEq : ∀ cta σ, LayerNorm.Tile.execTileLangCta R p cta σ =
            LayerNorm.Tile.execTileLangCta R (LayerNorm.Tile.forwardKernel m n hasBias) cta σ := by
          intro cta σ
          exact execTileLangCta_congr R p (LayerNorm.Tile.forwardKernel m n hasBias) cta σ
            (hmode.trans (by cases hasBias <;> rfl))
            (hacc.trans (LayerNorm.Tile.forwardKernel_accepted m n hasBias).symm)
            hdef
        by_cases hrow : s.pids 0 < m
        · by_cases hNE : R.round .fp32 (n : ℝ) = (n : ℝ)
          · obtain ⟨F1, hExec1, hM1, hR1, hY1, hFr1⟩ :=
              lnFwdAlg_execR_ok R m n hasBias Bool.true s hrow (fun _ => hNE)
            let row : Fin m := ⟨s.pids 0, hrow⟩
            let xMat : Fin m → Row n := fun r j => s.readMem ⟨"x"⟩ (r.val * n + j.val)
            let wRow : Row n := fun j => s.readMem ⟨"w"⟩ j.val
            let bOpt : Option (Row n) := if hasBias then some (fun j => s.readMem ⟨"b"⟩ j.val) else none
            have hbiEq : hasBias = bOpt.isSome := by
              by_cases hbi : hasBias = Bool.true <;> simp [hbi, bOpt]
            obtain ⟨σFinal, hTileRun, _, hTM, hTR, hTY, _⟩ :=
              LayerNorm.Tile.forward_cta R m n hm hn0 hn hNE hasBias bOpt hbiEq
                (lnFwdDistInit s) (lnFwdDistInit_numRanks s) xMat wRow row
                (fun j => lnFwdDistInit_X s (row.val * n + j.val))
                (fun j => lnFwdDistInit_W s j.val)
                (fun b hb j => by
                  have hbi : hasBias = Bool.true := by
                    by_cases h : hasBias = Bool.true
                    · exact h
                    · simp [bOpt, h] at hb
                  simp only [bOpt, hbi, ↓reduceIte, Option.some.injEq] at hb
                  subst hb
                  exact lnFwdDistInit_B s j.val)
            have hSrc : tilelangLayerNormFwdFrontend.run p R s =
                some (projectLNFwdTileLang n s σFinal) := by
              dsimp only [tilelangLayerNormFwdFrontend]
              rw [hparse]; dsimp only
              simp only [hrow, hNE, and_self, ↓reduceIte]; rw [hExecEq, hTileRun]
            rw [hExec1, hSrc]
            simp only [Option.map_some, Option.some.injEq]
            funext r o
            unfold projectLNFwdTileLang
            by_cases hy : r = ⟨"y"⟩ ∧ s.pids 0 * n ≤ o ∧ o < s.pids 0 * n + n
            · rcases hy with ⟨rfl, h1, h2⟩
              simp only [h1, h2, and_self, ↓reduceIte]
              let j : Fin n := ⟨o - s.pids 0 * n, by omega⟩
              have hoEq : o = s.pids 0 * n + j.val := by dsimp only [j]; omega
              have hL := hY1 j
              have hR := hTY j
              rw [← hoEq] at hL hR
              rw [hL, hR, storeCell_readFloat]; rfl
            · by_cases hmn : r = ⟨"mean"⟩ ∧ o = s.pids 0
              · rcases hmn with ⟨rfl, rfl⟩
                simp only [hy, ↓reduceIte, and_self, hM1]
                change MemCell.real _ = MemCell.of .real (readFloat .fp32 (σFinal.cell (LayerNorm.Tile.addr `Mean row.val)))
                rw [hTM, storeCell_readFloat]; rfl
              · by_cases hrs : r = ⟨"rstd"⟩ ∧ o = s.pids 0
                · rcases hrs with ⟨rfl, rfl⟩
                  simp only [hy, hmn, ↓reduceIte, and_self, hR1]
                  change MemCell.real _ = MemCell.of .real (readFloat .fp32 (σFinal.cell (LayerNorm.Tile.addr `Rstd row.val)))
                  rw [hTR, storeCell_readFloat]; rfl
                · simp only [hy, hmn, hrs, ↓reduceIte]
                  exact hFr1 r o hy hmn hrs
          · -- `R.round .fp32 n ≠ n`: both `guardConstExact` and `tilelangLayerNormFwdFrontend` return `none`
            have hCond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat m)) s = some (Tile.scalar Bool.true) := by

              rw [evalOpR_pid0_lt, decide_eq_true hrow]
            have hExecNone : execR R (lnFwdAlg m n hasBias Bool.true) s = none := by
              unfold execR lnFwdAlg
              simp only [stepStmtsR, stepStmtR, hCond, Tile.scalar, ↓reduceIte, bind, Option.bind]
              rw [stepStmtsR_append, stepStmtsR_append]
              simp only [stepStmtsR, stepStmtR_guardConstExact, hNE, ↓reduceIte, bind, Option.bind]
            have hSrcNone : tilelangLayerNormFwdFrontend.run p R s = none := by
              dsimp only [tilelangLayerNormFwdFrontend]
              rw [hparse]; dsimp only; simp [hNE]
            rw [hExecNone, hSrcNone]
        · rw [lnFwdAlg_execR_oob R m n hasBias Bool.true s hrow]
          dsimp only [tilelangLayerNormFwdFrontend]
          rw [hparse]; dsimp only; simp [hrow]
      · simp only [hdef, ↓reduceIte] at hlow; cases hlow

/-- **Headline Theorem 2a (LayerNorm Forward, Frozen V2.1 `CrossFrontendEquiv`, with & without bias):**
Landed Triton `Source._forward` and landed TileLang `LayerNorm.Tile.forwardKernel` (`#202`)
are cross-frontend equivalent (`original ≡[.triv] candidate`) through the shared base for
both `hasBias = Bool.false` and `hasBias = Bool.true`, for every `m ≤ 2^31`, `0 < n < 2^31`,
`n ≤ block`, and every `BlockState`. -/
theorem layernorm_forward_crossFrontend_equiv
    {m n block : Nat} (hm : m ≤ 2 ^ 31) (hn0 : 0 < n) (hn : n < 2 ^ 31) (hnb : n ≤ block)
    (hasBias : Bool) (s : BlockState) (hrow : s.pids 0 < m) :
    CrossFrontendEquiv tritonLayerNormFwdProjection tilelangLayerNormFwdProjection
      ⟨m, n, block, hasBias⟩ (LayerNorm.Tile.forwardKernel m n hasBias) .triv s := by
  have hL : tritonLayerNormFwdProjection.lower ⟨m, n, block, hasBias⟩ =
      some (lnFwdAlg m n hasBias Bool.false) := by
    change (if 0 < n ∧ n ≤ block then some (lnFwdAlg m n hasBias Bool.false) else none) = _
    simp [hn0, hnb]
  have hR : tilelangLayerNormFwdProjection.lower (LayerNorm.Tile.forwardKernel m n hasBias) =
      some (lnFwdAlg m n hasBias Bool.true) := by
    change (match parseLNFwdDims (LayerNorm.Tile.forwardKernel m n hasBias) with
      | some (m', n', hb') =>
        open Classical in
        if (LayerNorm.Tile.forwardKernel m n hasBias).definition =
            (LayerNorm.Tile.forwardKernel m' n' hb').definition then
          some (lnFwdAlg m' n' hb' Bool.true)
        else none
      | none => none) = _
    rw [parseLNFwdDims_forwardKernel hm hn0 hn hasBias]
    simp
  have hIn : tritonLayerNormFwdFrontend.inputs ⟨m, n, block, hasBias⟩ =
      tilelangLayerNormFwdFrontend.inputs (LayerNorm.Tile.forwardKernel m n hasBias) := by
    dsimp only [tritonLayerNormFwdFrontend, tilelangLayerNormFwdFrontend]
    rw [parseLNFwdDims_forwardKernel hm hn0 hn hasBias]
    cases hasBias <;> rfl
  obtain ⟨F1, hE1, hM1, hR1, hY1, hFr1⟩ :=
    lnFwdAlg_execR_ok .triv m n hasBias Bool.false s hrow (fun h => by cases h)
  obtain ⟨F2, hE2, hM2, hR2, hY2, hFr2⟩ :=
    lnFwdAlg_execR_ok .triv m n hasBias Bool.true s hrow (fun _ => rfl)
  refine crossFrontendEquiv_of_execR_agree
    tritonLayerNormFwdProjection tilelangLayerNormFwdProjection
    ⟨m, n, block, hasBias⟩ (LayerNorm.Tile.forwardKernel m n hasBias) .triv s
    hL hR hIn rfl hE1 hE2 ?_
  intro idx o
  fin_cases idx
  · change F1.mem ⟨"y"⟩ o = F2.mem ⟨"y"⟩ o
    by_cases hy : s.pids 0 * n ≤ o ∧ o < s.pids 0 * n + n
    · let j : Fin n := ⟨o - s.pids 0 * n, by omega⟩
      have hoEq : o = s.pids 0 * n + j.val := by dsimp only [j]; omega
      have hL' := hY1 j; have hR' := hY2 j
      rw [← hoEq] at hL' hR'
      rw [hL', hR']; rfl
    · rw [hFr1 ⟨"y"⟩ o (fun h => hy h.2) (fun h => absurd h.1 (by decide)) (fun h => absurd h.1 (by decide)),
          hFr2 ⟨"y"⟩ o (fun h => hy h.2) (fun h => absurd h.1 (by decide)) (fun h => absurd h.1 (by decide))]
  · change F1.mem ⟨"mean"⟩ o = F2.mem ⟨"mean"⟩ o
    by_cases hmn : o = s.pids 0
    · subst hmn; rw [hM1, hM2]; rfl
    · rw [hFr1 ⟨"mean"⟩ o (fun h => absurd h.1 (by decide)) (fun h => hmn h.2) (fun h => absurd h.1 (by decide)),
          hFr2 ⟨"mean"⟩ o (fun h => absurd h.1 (by decide)) (fun h => hmn h.2) (fun h => absurd h.1 (by decide))]
  · change F1.mem ⟨"rstd"⟩ o = F2.mem ⟨"rstd"⟩ o
    by_cases hrs : o = s.pids 0
    · subst hrs; rw [hR1, hR2]; rfl
    · rw [hFr1 ⟨"rstd"⟩ o (fun h => absurd h.1 (by decide)) (fun h => absurd h.1 (by decide)) (fun h => hrs h.2),
          hFr2 ⟨"rstd"⟩ o (fun h => absurd h.1 (by decide)) (fun h => absurd h.1 (by decide)) (fun h => hrs h.2)]

/-- **Discriminating Universal (`∀ P₂`) Negative Control 2a (LayerNorm Forward):**
Running the landed bias-free TileLang kernel `LayerNorm.Tile.forwardKernel m n Bool.false`
against the biased Triton kernel `Source._forward ... Bool.true` via live `execTileLangCta`
refutes frozen V2.1 `CrossFrontendEquiv` for EVERY `Projection P₂` of
`tilelangLayerNormFwdFrontend` whenever `s.pids 0 < m` and `∃ j : Fin n, s.readMem ⟨"b"⟩ j ≠ 0`. -/
theorem neg_layernorm_forward_nobias_vs_bias_not_crossFrontend
    {m n block : Nat} (hm : m ≤ 2 ^ 31) (hn0 : 0 < n) (hn : n < 2 ^ 31) (hnb : n ≤ block)
    (s : BlockState) (hrow : s.pids 0 < m)
    (j : Fin n) (hbNz : s.readMem ⟨"b"⟩ j.val ≠ 0) :
    ∀ P₂ : Projection tilelangLayerNormFwdFrontend,
      ¬ CrossFrontendEquiv tritonLayerNormFwdProjection P₂
          ⟨m, n, block, Bool.true⟩ (LayerNorm.Tile.forwardKernel m n Bool.false) .triv s := by
  have hL : tritonLayerNormFwdProjection.lower ⟨m, n, block, Bool.true⟩ =
      some (lnFwdAlg m n Bool.true Bool.false) := by
    change (if 0 < n ∧ n ≤ block then some (lnFwdAlg m n Bool.true Bool.false) else none) = _
    simp [hn0, hnb]
  obtain ⟨F1, hExecT, _, _, hY1, _⟩ :=
    lnFwdAlg_execR_ok .triv m n Bool.true Bool.false s hrow (fun h => by cases h)
  let row : Fin m := ⟨s.pids 0, hrow⟩
  let xMat : Fin m → Row n := fun r k => s.readMem ⟨"x"⟩ (r.val * n + k.val)
  let wRow : Row n := fun k => s.readMem ⟨"w"⟩ k.val
  obtain ⟨σFinal, hTileRun, _, _, _, hTY, _⟩ :=
    LayerNorm.Tile.forward_cta .triv m n hm hn0 hn rfl Bool.false none rfl
      (lnFwdDistInit s) (lnFwdDistInit_numRanks s) xMat wRow row
      (fun k => lnFwdDistInit_X s (row.val * n + k.val))
      (fun k => lnFwdDistInit_W s k.val)
      (fun _ hb => by cases hb)
  have hRightRun : tilelangLayerNormFwdFrontend.run (LayerNorm.Tile.forwardKernel m n Bool.false) .triv s =
      some (projectLNFwdTileLang n s σFinal) := by
    dsimp only [tilelangLayerNormFwdFrontend]
    rw [parseLNFwdDims_forwardKernel hm hn0 hn Bool.false]; dsimp only
    simp only [hrow, show RoundingModel.triv.round .fp32 (n : ℝ) = (n : ℝ) from rfl, and_self, ↓reduceIte]; rw [hTileRun]
  refine not_crossFrontendEquiv_of_run_disagree
    tritonLayerNormFwdProjection ⟨m, n, block, Bool.true⟩ (LayerNorm.Tile.forwardKernel m n Bool.false) .triv s
    hL hExecT hRightRun ⟨0, by simp [tritonLayerNormFwdFrontend]⟩ (s.pids 0 * n + j.val) ?_
  intro hcell
  have hLcell : F1.mem ⟨"y"⟩ (s.pids 0 * n + j.val) =
      MemCell.real (affine (xMat row) wRow (some (fun k => s.readMem ⟨"b"⟩ k.val)) j) := by
    simpa [xMat, wRow, row] using hY1 j
  have hRcell : (projectLNFwdTileLang n s σFinal).mem ⟨"y"⟩ (s.pids 0 * n + j.val) =
      MemCell.real (affine (xMat row) wRow none j) := by
    unfold projectLNFwdTileLang
    simp only [show s.pids 0 * n ≤ s.pids 0 * n + j.val by omega,
      show s.pids 0 * n + j.val < s.pids 0 * n + n by omega, and_self, ↓reduceIte]
    have hR := hTY j
    change MemCell.of .real (readFloat .fp32 (σFinal.cell (LayerNorm.Tile.addr `Y (row.val * n + j.val)))) = _
    rw [hR, storeCell_readFloat]; rfl
  change F1.mem ⟨"y"⟩ (s.pids 0 * n + j.val) = (projectLNFwdTileLang n s σFinal).mem ⟨"y"⟩ (s.pids 0 * n + j.val) at hcell
  rw [hLcell, hRcell] at hcell
  have hv := congrArg (fun c => c.readAs .real) hcell
  simp only [MemCell.real, MemCell.readAs_of_same, Option.some.injEq] at hv
  have hEq := Option.some.inj hv
  unfold affine at hEq; simp only [Option.getD_some, Option.getD_none] at hEq
  exact hbNz (by linarith)

/-! ## Section 2: LayerNorm BackwardX (`layernorm_backwardX_crossFrontend_equiv`) -/

/-- Triton single-row LayerNorm backward-X descriptor wrapping landed `Source._backward_x`. -/
structure TritonLNBwdXProg where
  m : Nat
  n : Nat
  block : Nat

/-- Project one row's LayerNorm backward-X outputs (`"dx"[row*n..row*n+n)`) onto `s`. -/
def projectLNBwdXTriton (n : Nat) (s t : BlockState) : BlockState :=
  let row := s.pids 0
  { s with
    mem := fun r o =>
      if r = ⟨"dx"⟩ ∧ row * n ≤ o ∧ o < row * n + n then
        MemCell.real (t.readMem ⟨"dx"⟩ o)
      else s.mem r o }

/-- Predicate: saved forward statistics `"mean"[row]` and `"rstd"[row]` match row `row` of `"x"`. -/
def rowStatsMatch (n : Nat) (s : BlockState) : Prop :=
  let xRow : Row n := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * n + j.val)
  s.readMem ⟨"mean"⟩ (s.pids 0) = mean xRow ∧ s.readMem ⟨"rstd"⟩ (s.pids 0) = invStd xRow

/-- Triton LayerNorm backward-X `FrontendSemantics`: executes landed `Source._backward_x` on
any state satisfying `rowStatsMatch n s` (the precondition of `LayerNorm.backwardX_exec`). -/
def tritonLayerNormBwdXFrontend : FrontendSemantics TritonLNBwdXProg where
  inputs _ := [⟨"dy"⟩, ⟨"x"⟩, ⟨"w"⟩, ⟨"mean"⟩, ⟨"rstd"⟩]
  outputs _ := [⟨"dx"⟩]
  run p _R s :=
    open Classical in
    if 0 < p.n ∧ p.n ≤ p.block ∧ s.pids 0 < p.m ∧ rowStatsMatch p.n s then
      match exec (Source._backward_x ⟨"dy"⟩ ⟨"x"⟩ ⟨"w"⟩ ⟨"mean"⟩ ⟨"rstd"⟩ ⟨"dx"⟩ p.n p.block).eraseDType.toAlgKernel s with
      | some t => some (projectLNBwdXTriton p.n s t)
      | none => none
    else none

/-- Lowered `AlgKernel` for single-row LayerNorm backward-X. -/
def lnBwdXAlg (m n : Nat) (withTileLangGuards : Bool) : AlgKernel where
  inputs := [⟨"dy"⟩, ⟨"x"⟩, ⟨"w"⟩, ⟨"mean"⟩, ⟨"rstd"⟩]
  outputs := [⟨"dx"⟩]
  body :=
    [ .ifThenElse (.lt .nat .nil (.programId 0) (.constNat m))
        ((if withTileLangGuards then [guardConstExact .fp32 (n : ℝ)] else []) ++
         computeRowStatsStmts n (.programId 0) ++
         [ .ifThenElse
             (.boolAnd .nil
               (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.programId 0)) .none) (.ref .real [] "__mu"))
               (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.programId 0)) .none) (.ref .real [] "__rstd")))
             (let gAtJ : Op .real [] :=
                .mul .real .nil
                  (.load .real (.region ⟨"dy"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none)
                  (.load .real (.region ⟨"w"⟩ (.ref .nat [] "__j")) .none)
              let zAtJ : Op .real [] :=
                .mul .real .nil
                  (.sub .real .nil
                    (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none)
                    (.ref .real [] "__mu"))
                  (.ref .real [] "__rstd")
              sumLoopStmts "__sg" "__j" n gAtJ ++
              sumLoopStmts "__sgz" "__j" n (.mul .real .nil gAtJ zAtJ) ++
              [ .assign .real [] "__mg" (.div .real .nil (.ref .real [] "__sg") (.const (n : ℝ))),
                .assign .real [] "__mgz" (.div .real .nil (.ref .real [] "__sgz") (.const (n : ℝ))),
                .forLoop "__j" n
                  [ .store .real []
                      (.region ⟨"dx"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j")))
                      (let dxVal : Op .real [] :=
                         .mul .real .nil
                           (.sub .real .nil (.sub .real .nil gAtJ (.ref .real [] "__mg"))
                             (.mul .real .nil zAtJ (.ref .real [] "__mgz")))
                           (.ref .real [] "__rstd")
                       if withTileLangGuards then roundVia .fp32 dxVal else dxVal)
                      .none ] ])
             [ failStmt ] ])
        [ failStmt ] ]

private theorem lnBwdXWriteLoop_spec (R : RoundingModel) (n : Nat) (withRound : Bool)
    (s0 : BlockState) (muVal rstdVal mgVal mgzVal : ℝ)
    (k : Nat) (hk : k ≤ n) (s : BlockState)
    (hpids : s.pids = s0.pids)
    (hmu : s.regs .real [] "__mu" = some (Tile.scalar (some muVal)))
    (hrstd : s.regs .real [] "__rstd" = some (Tile.scalar (some rstdVal)))
    (hmg : s.regs .real [] "__mg" = some (Tile.scalar (some mgVal)))
    (hmgz : s.regs .real [] "__mgz" = some (Tile.scalar (some mgzVal)))
    (hx : ∀ o, s.mem ⟨"x"⟩ o = s0.mem ⟨"x"⟩ o)
    (hdy : ∀ o, s.mem ⟨"dy"⟩ o = s0.mem ⟨"dy"⟩ o)
    (hw : ∀ o, s.mem ⟨"w"⟩ o = s0.mem ⟨"w"⟩ o) :
    let row := s0.pids 0
    let gAtJ : Op .real [] :=
      .mul .real .nil
        (.load .real (.region ⟨"dy"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none)
        (.load .real (.region ⟨"w"⟩ (.ref .nat [] "__j")) .none)
    let zAtJ : Op .real [] :=
      .mul .real .nil
        (.sub .real .nil
          (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none)
          (.ref .real [] "__mu"))
        (.ref .real [] "__rstd")
    ∃ F, stepForLoopAuxR R "__j" k n
      [ .store .real []
          (.region ⟨"dx"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j")))
          (let dxVal : Op .real [] :=
             .mul .real .nil
               (.sub .real .nil (.sub .real .nil gAtJ (.ref .real [] "__mg"))
                 (.mul .real .nil zAtJ (.ref .real [] "__mgz")))
               (.ref .real [] "__rstd")
           if withRound then roundVia .fp32 dxVal else dxVal)
          .none ] s = some F ∧
      (∀ j, k ≤ j → j < n →
        let g := s0.readMem ⟨"dy"⟩ (row * n + j) * s0.readMem ⟨"w"⟩ j
        let z := (s0.readMem ⟨"x"⟩ (row * n + j) - muVal) * rstdVal
        let rawDX := (g - mgVal - z * mgzVal) * rstdVal
        F.mem ⟨"dx"⟩ (row * n + j) = MemCell.real (if withRound then R.round .fp32 rawDX else rawDX)) ∧
      (∀ r o, (r ≠ ⟨"dx"⟩ ∨ ∀ j, k ≤ j → j < n → o ≠ row * n + j) → F.mem r o = s.mem r o) := by
  intro row gAtJ zAtJ
  by_cases heq : k = n
  · subst heq
    exact ⟨s, stepForLoopAuxR_self R "__j" k _ s, fun _ h1 h2 => by omega, fun _ _ _ => rfl⟩
  · have hlt : k < n := by omega
    let s1 := s.setReg "__j" .nat [] (Tile.scalar k)
    have hs1p : s1.pids 0 = row := by simp [s1, BlockState.setReg, hpids, row]
    have hs1j : s1.regs .nat [] "__j" = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    have hs1mu : s1.regs .real [] "__mu" = some (Tile.scalar (some muVal)) := by
      simp [s1, BlockState.setReg, show ("__mu" : RegName) ≠ "__j" by decide, hmu]
    have hs1rstd : s1.regs .real [] "__rstd" = some (Tile.scalar (some rstdVal)) := by
      simp [s1, BlockState.setReg, show ("__rstd" : RegName) ≠ "__j" by decide, hrstd]
    have hs1mg : s1.regs .real [] "__mg" = some (Tile.scalar (some mgVal)) := by
      simp [s1, BlockState.setReg, show ("__mg" : RegName) ≠ "__j" by decide, hmg]
    have hs1mgz : s1.regs .real [] "__mgz" = some (Tile.scalar (some mgzVal)) := by
      simp [s1, BlockState.setReg, show ("__mgz" : RegName) ≠ "__j" by decide, hmgz]
    have hoff : evalOpR R (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j")) s1 =
        some (Tile.scalar (row * n + k)) := by
      have h1 : evalOpR R (.programId 0) s1 = some (Tile.scalar row) := by
          conv_lhs => unfold evalOpR
          simp [hs1p]
      have h2 : evalOpR R (.constNat n) s1 = some (Tile.scalar n) := by unfold evalOpR; rfl
      have h3 : evalOpR R (.mul .nat .nil (.programId 0) (.constNat n)) s1 = some (Tile.scalar (row * n)) := by
        conv_lhs => unfold evalOpR
        rw [h1, h2]; rfl
      have h4 : evalOpR R (.ref .nat [] "__j") s1 = some (Tile.scalar k) := by
          conv_lhs => unfold evalOpR
          exact hs1j
      conv_lhs => unfold evalOpR
      rw [h3, h4]; rfl
    have hjE : evalOpR R (.ref .nat [] "__j") s1 = some (Tile.scalar k) := by
          conv_lhs => unfold evalOpR
          exact hs1j
    have hdyk : evalOpR R (.load .real (.region ⟨"dy"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none) s1 = some (Tile.scalar (some (s0.readMem ⟨"dy"⟩ (row * n + k)))) := by
      have hl := evalOpR_load_real R ⟨"dy"⟩ _ s1 _ hoff
      have hm : s1.readMem ⟨"dy"⟩ (row * n + k) = s0.readMem ⟨"dy"⟩ (row * n + k) := by simp [BlockState.readMem, s1, BlockState.setReg, hdy]
      rwa [hm] at hl
    have hwk : evalOpR R (.load .real (.region ⟨"w"⟩ (.ref .nat [] "__j")) .none) s1 = some (Tile.scalar (some (s0.readMem ⟨"w"⟩ k))) := by
      have hl := evalOpR_load_real R ⟨"w"⟩ _ s1 _ hjE
      have hm : s1.readMem ⟨"w"⟩ k = s0.readMem ⟨"w"⟩ k := by simp [BlockState.readMem, s1, BlockState.setReg, hw]
      rwa [hm] at hl
    have hxk : evalOpR R (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none) s1 = some (Tile.scalar (some (s0.readMem ⟨"x"⟩ (row * n + k)))) := by
      have hl := evalOpR_load_real R ⟨"x"⟩ _ s1 _ hoff
      have hm : s1.readMem ⟨"x"⟩ (row * n + k) = s0.readMem ⟨"x"⟩ (row * n + k) := by simp [BlockState.readMem, s1, BlockState.setReg, hx]
      rwa [hm] at hl
    have hgE : evalOpR R gAtJ s1 = some (Tile.scalar (some (s0.readMem ⟨"dy"⟩ (row * n + k) * s0.readMem ⟨"w"⟩ k))) := by
      dsimp only [gAtJ]
      conv_lhs => unfold evalOpR
      rw [hdyk, hwk]; rfl
    have hmuE : evalOpR R (.ref .real [] "__mu") s1 = some (Tile.scalar (some muVal)) := by
          conv_lhs => unfold evalOpR
          exact hs1mu
    have hrstdE : evalOpR R (.ref .real [] "__rstd") s1 = some (Tile.scalar (some rstdVal)) := by
          conv_lhs => unfold evalOpR
          exact hs1rstd
    have hzE : evalOpR R zAtJ s1 = some (Tile.scalar (some ((s0.readMem ⟨"x"⟩ (row * n + k) - muVal) * rstdVal))) := by
      dsimp only [zAtJ]
      have hsub : evalOpR R (.sub .real .nil (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none) (.ref .real [] "__mu")) s1 =
          some (Tile.scalar (some (s0.readMem ⟨"x"⟩ (row * n + k) - muVal))) := by
        conv_lhs => unfold evalOpR
        rw [hxk, hmuE]; rfl
      conv_lhs => unfold evalOpR
      rw [hsub, hrstdE]; rfl
    have hmgE : evalOpR R (.ref .real [] "__mg") s1 = some (Tile.scalar (some mgVal)) := by
          conv_lhs => unfold evalOpR
          exact hs1mg
    have hmgzE : evalOpR R (.ref .real [] "__mgz") s1 = some (Tile.scalar (some mgzVal)) := by
          conv_lhs => unfold evalOpR
          exact hs1mgz
    let gK := s0.readMem ⟨"dy"⟩ (row * n + k) * s0.readMem ⟨"w"⟩ k
    let zK := (s0.readMem ⟨"x"⟩ (row * n + k) - muVal) * rstdVal
    let rawK := (gK - mgVal - zK * mgzVal) * rstdVal
    have hdxRaw : evalOpR R (.mul .real .nil (.sub .real .nil (.sub .real .nil gAtJ (.ref .real [] "__mg"))
        (.mul .real .nil zAtJ (.ref .real [] "__mgz"))) (.ref .real [] "__rstd")) s1 =
        some (Tile.scalar (some rawK)) := by
      have h1 : evalOpR R (.sub .real .nil gAtJ (.ref .real [] "__mg")) s1 = some (Tile.scalar (some (gK - mgVal))) := by
        conv_lhs => unfold evalOpR
        rw [hgE, hmgE]; rfl
      have h2 : evalOpR R (.mul .real .nil zAtJ (.ref .real [] "__mgz")) s1 = some (Tile.scalar (some (zK * mgzVal))) := by
        conv_lhs => unfold evalOpR
        rw [hzE, hmgzE]; rfl
      have h3 : evalOpR R (.sub .real .nil (.sub .real .nil gAtJ (.ref .real [] "__mg")) (.mul .real .nil zAtJ (.ref .real [] "__mgz"))) s1 = some (Tile.scalar (some (gK - mgVal - zK * mgzVal))) := by
        conv_lhs => unfold evalOpR
        rw [h1, h2]; rfl
      conv_lhs => unfold evalOpR
      rw [h3, hrstdE]; rfl
    let vK := if withRound then R.round .fp32 rawK else rawK
    let dxOp : Op .real [] :=
      .mul .real .nil (.sub .real .nil (.sub .real .nil gAtJ (.ref .real [] "__mg"))
        (.mul .real .nil zAtJ (.ref .real [] "__mgz"))) (.ref .real [] "__rstd")
    have hdxVal : evalOpR R (if withRound then roundVia .fp32 dxOp else dxOp) s1 =
        some (Tile.scalar (some vK)) := by
      by_cases hwr : withRound = Bool.true
      · simp only [hwr, vK]; exact evalOpR_roundVia R .fp32 _ s1 rawK hdxRaw
      · simp only [hwr, ↓reduceIte, vK]; exact hdxRaw
    have hstep1 := stepStmtR_store_real R ⟨"dx"⟩ _ _ s1 (row * n + k) vK hoff hdxVal
    let s2 := s1.writeMemTyped .real ⟨"dx"⟩ (row * n + k) (some vK)
    obtain ⟨F, hRest, hFOut, hFFrame⟩ :=
      lnBwdXWriteLoop_spec R n withRound s0 muVal rstdVal mgVal mgzVal (k + 1) (by omega) s2
        hpids hs1mu hs1rstd hs1mg hs1mgz
        (fun o => (writeMemTyped_real_miss s1 ⟨"dx"⟩ ⟨"x"⟩ (row * n + k) o vK (Or.inl (by decide))).trans (hx o))
        (fun o => (writeMemTyped_real_miss s1 ⟨"dx"⟩ ⟨"dy"⟩ (row * n + k) o vK (Or.inl (by decide))).trans (hdy o))
        (fun o => (writeMemTyped_real_miss s1 ⟨"dx"⟩ ⟨"w"⟩ (row * n + k) o vK (Or.inl (by decide))).trans (hw o))
    refine ⟨F, ?_, ?_, ?_⟩
    · rw [stepForLoopAuxR_lt R "__j" k n _ s hlt]
      dsimp only [s1, dxOp] at hstep1
      simp only [stepStmtsR, hstep1, Option.bind]
      exact hRest
    · intro j hkj hjn
      by_cases hjk : j = k
      · subst hjk
        rw [hFFrame ⟨"dx"⟩ (row * n + j) (Or.inr fun j' hj' _ heq => by dsimp only [row] at heq; omega)]
        exact writeMemTyped_real_hit s1 ⟨"dx"⟩ (row * n + j) vK
      · exact hFOut j (by omega) hjn
    · intro r o h
      rw [hFFrame r o (h.imp id fun ho j' hj' hjn => ho j' (by omega) hjn)]
      apply writeMemTyped_real_miss
      exact h.imp id fun ho => ho k le_rfl hlt
termination_by n - k

private theorem lnBwdXAlg_execR_ok (R : RoundingModel) (m n : Nat) (withGuard : Bool)
    (s : BlockState) (hrow : s.pids 0 < m)
    (hNExact : withGuard = Bool.true → R.round .fp32 (n : ℝ) = (n : ℝ))
    (hStats : rowStatsMatch n s) :
    let row := s.pids 0
    let xRow : Row n := fun j => s.readMem ⟨"x"⟩ (row * n + j.val)
    let wRow : Row n := fun j => s.readMem ⟨"w"⟩ j.val
    let dyRow : Row n := fun j => s.readMem ⟨"dy"⟩ (row * n + j.val)
    ∃ F, execR R (lnBwdXAlg m n withGuard) s = some F ∧
      (∀ j : Fin n, F.mem ⟨"dx"⟩ (row * n + j.val) =
        MemCell.real (if withGuard then R.round .fp32 (inputGrad xRow wRow dyRow j) else inputGrad xRow wRow dyRow j)) ∧
      (∀ r o, ¬ (r = ⟨"dx"⟩ ∧ row * n ≤ o ∧ o < row * n + n) → F.mem r o = s.mem r o) := by
  intro row xRow wRow dyRow
  have hCond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat m)) s = some (Tile.scalar Bool.true) := by

    rw [evalOpR_pid0_lt, decide_eq_true hrow]
  have hGuardStep : stepStmtsR R (if withGuard then [guardConstExact .fp32 (n : ℝ)] else []) s = some s := by
    cases withGuard
    · simp only [Bool.false_eq_true, ↓reduceIte, stepStmtsR]
    · simp only [↓reduceIte, stepStmtsR, stepStmtR_guardConstExact, hNExact rfl]
  obtain ⟨sSt, hStRun, hStM, hStP, hStMu, hStRstd, _⟩ :=
    run_computeRowStats R n (.programId 0) row s (fun s' _ hp _ => by
          conv_lhs => unfold evalOpR
          simp [hp, row])
  have hEqCond : evalOpR R (.boolAnd .nil
      (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.programId 0)) .none) (.ref .real [] "__mu"))
      (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.programId 0)) .none) (.ref .real [] "__rstd"))) sSt =
      some (Tile.scalar Bool.true) := by
    have hp : evalOpR R (.programId 0) sSt = some (Tile.scalar row) := by
          conv_lhs => unfold evalOpR
          simp [hStP, row]
    have hlm := evalOpR_load_real R ⟨"mean"⟩ (.programId 0) sSt row hp
    have hlr := evalOpR_load_real R ⟨"rstd"⟩ (.programId 0) sSt row hp
    have hrm : sSt.readMem ⟨"mean"⟩ row = mean xRow := by simp [BlockState.readMem, hStM]; exact hStats.1
    have hrr : sSt.readMem ⟨"rstd"⟩ row = invStd xRow := by simp [BlockState.readMem, hStM]; exact hStats.2
    rw [hrm] at hlm; rw [hrr] at hlr
    have hmu : evalOpR R (.ref .real [] "__mu") sSt = some (Tile.scalar (some (mean xRow))) := by
          conv_lhs => unfold evalOpR
          exact hStMu
    have hrstd : evalOpR R (.ref .real [] "__rstd") sSt = some (Tile.scalar (some (invStd xRow))) := by
          conv_lhs => unfold evalOpR
          exact hStRstd
    have he1 : evalOpR R (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.programId 0)) .none) (.ref .real [] "__mu")) sSt = some (Tile.scalar Bool.true) := by
      rw [evalOpR_eq_real R _ _ sSt _ _ hlm hmu, decide_eq_true rfl]
    have he2 : evalOpR R (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.programId 0)) .none) (.ref .real [] "__rstd")) sSt = some (Tile.scalar Bool.true) := by
      rw [evalOpR_eq_real R _ _ sSt _ _ hlr hrstd, decide_eq_true rfl]
    conv_lhs => unfold evalOpR
    rw [he1, he2]; rfl
  -- Sum g
  let offOp : Op .nat [] := .add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j")
  obtain ⟨sG, hSG, hGm, hGp, hGsg, hGreg⟩ :=
    run_sumLoop R "__sg" "__j" n
      (.mul .real .nil (.load .real (.region ⟨"dy"⟩ offOp) .none) (.load .real (.region ⟨"w"⟩ (.ref .nat [] "__j")) .none))
      (fun k => s.readMem ⟨"dy"⟩ (row * n + k) * s.readMem ⟨"w"⟩ k) (by decide) sSt
      (fun k u hum hup _ huk => by
        have hp : evalOpR R (.programId 0) u = some (Tile.scalar row) := by
          conv_lhs => unfold evalOpR
          simp [hup, hStP, row]
        have hcn : evalOpR R (.constNat n) u = some (Tile.scalar n) := by unfold evalOpR; rfl
        have hmul : evalOpR R (.mul .nat .nil (.programId 0) (.constNat n)) u = some (Tile.scalar (row * n)) := by
          conv_lhs => unfold evalOpR
          rw [hp, hcn]; rfl
        have hj : evalOpR R (.ref .nat [] "__j") u = some (Tile.scalar k) := by
          conv_lhs => unfold evalOpR
          exact huk
        have hoff : evalOpR R (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j")) u = some (Tile.scalar (row * n + k)) := by
          conv_lhs => unfold evalOpR
          rw [hmul, hj]; rfl
        have hdy := evalOpR_load_real R ⟨"dy"⟩ _ u _ hoff
        have hw := evalOpR_load_real R ⟨"w"⟩ _ u _ hj
        have hrm1 : u.readMem ⟨"dy"⟩ (row * n + k) = s.readMem ⟨"dy"⟩ (row * n + k) := by simp [BlockState.readMem, hum, hStM]
        have hrm2 : u.readMem ⟨"w"⟩ k = s.readMem ⟨"w"⟩ k := by simp [BlockState.readMem, hum, hStM]
        rw [hrm1] at hdy; rw [hrm2] at hw
        conv_lhs => unfold evalOpR
        rw [hdy, hw]; rfl)
  -- Sum g * z
  have hGmu : sG.regs .real [] "__mu" = some (Tile.scalar (some (mean xRow))) := by
    rw [hGreg .real [] "__mu" (by decide) (by decide), hStMu]
  have hGrstd : sG.regs .real [] "__rstd" = some (Tile.scalar (some (invStd xRow))) := by
    rw [hGreg .real [] "__rstd" (by decide) (by decide), hStRstd]
  obtain ⟨sGZ, hSGZ, hGZm, hGZp, hGZsgz, hGZreg⟩ :=
    run_sumLoop R "__sgz" "__j" n
      (.mul .real .nil
        (.mul .real .nil (.load .real (.region ⟨"dy"⟩ offOp) .none) (.load .real (.region ⟨"w"⟩ (.ref .nat [] "__j")) .none))
        (.mul .real .nil (.sub .real .nil (.load .real (.region ⟨"x"⟩ offOp) .none) (.ref .real [] "__mu")) (.ref .real [] "__rstd")))
      (fun k => (s.readMem ⟨"dy"⟩ (row * n + k) * s.readMem ⟨"w"⟩ k) * ((s.readMem ⟨"x"⟩ (row * n + k) - mean xRow) * invStd xRow))
      (by decide) sG
      (fun k u hum hup hureg huk => by
        have hp : evalOpR R (.programId 0) u = some (Tile.scalar row) := by
          conv_lhs => unfold evalOpR
          simp [hup, hGp, hStP, row]
        have hcn : evalOpR R (.constNat n) u = some (Tile.scalar n) := by unfold evalOpR; rfl
        have hmul : evalOpR R (.mul .nat .nil (.programId 0) (.constNat n)) u = some (Tile.scalar (row * n)) := by
          conv_lhs => unfold evalOpR
          rw [hp, hcn]; rfl
        have hj : evalOpR R (.ref .nat [] "__j") u = some (Tile.scalar k) := by
          conv_lhs => unfold evalOpR
          exact huk
        have hoff : evalOpR R (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j")) u = some (Tile.scalar (row * n + k)) := by
          conv_lhs => unfold evalOpR
          rw [hmul, hj]; rfl
        have hdy := evalOpR_load_real R ⟨"dy"⟩ _ u _ hoff
        have hw := evalOpR_load_real R ⟨"w"⟩ _ u _ hj
        have hx := evalOpR_load_real R ⟨"x"⟩ _ u _ hoff
        have hrm1 : u.readMem ⟨"dy"⟩ (row * n + k) = s.readMem ⟨"dy"⟩ (row * n + k) := by simp [BlockState.readMem, hum, hGm, hStM]
        have hrm2 : u.readMem ⟨"w"⟩ k = s.readMem ⟨"w"⟩ k := by simp [BlockState.readMem, hum, hGm, hStM]
        have hrm3 : u.readMem ⟨"x"⟩ (row * n + k) = s.readMem ⟨"x"⟩ (row * n + k) := by simp [BlockState.readMem, hum, hGm, hStM]
        rw [hrm1] at hdy; rw [hrm2] at hw; rw [hrm3] at hx
        have hmu : evalOpR R (.ref .real [] "__mu") u = some (Tile.scalar (some (mean xRow))) := by
          conv_lhs => unfold evalOpR
          rw [hureg .real [] "__mu" (by decide) (by decide), hGmu]
        have hrstd : evalOpR R (.ref .real [] "__rstd") u = some (Tile.scalar (some (invStd xRow))) := by
          conv_lhs => unfold evalOpR
          rw [hureg .real [] "__rstd" (by decide) (by decide), hGrstd]
        have hgE : evalOpR R (.mul .real .nil (.load .real (.region ⟨"dy"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none) (.load .real (.region ⟨"w"⟩ (.ref .nat [] "__j")) .none)) u = some (Tile.scalar (some (s.readMem ⟨"dy"⟩ (row * n + k) * s.readMem ⟨"w"⟩ k))) := by
          conv_lhs => unfold evalOpR
          rw [hdy, hw]; rfl
        have hsub : evalOpR R (.sub .real .nil (.load .real (.region ⟨"x"⟩ offOp) .none) (.ref .real [] "__mu")) u =
            some (Tile.scalar (some (s.readMem ⟨"x"⟩ (row * n + k) - mean xRow))) := by
          conv_lhs => unfold evalOpR
          rw [hx, hmu]; rfl
        have hzE : evalOpR R (.mul .real .nil (.sub .real .nil (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.programId 0) (.constNat n)) (.ref .nat [] "__j"))) .none) (.ref .real [] "__mu")) (.ref .real [] "__rstd")) u =
            some (Tile.scalar (some ((s.readMem ⟨"x"⟩ (row * n + k) - mean xRow) * invStd xRow))) := by
          conv_lhs => unfold evalOpR
          rw [hsub, hrstd]; rfl
        conv_lhs => unfold evalOpR
        rw [hgE, hzE]; rfl)
  -- Assign __mg, __mgz
  let mgVal := mean (fun j : Fin n => dyRow j * wRow j)
  let mgzVal := mean (fun j : Fin n => dyRow j * wRow j * normalized xRow j)
  have hmgEval : evalOpR R (.div .real .nil (.ref .real [] "__sg") (.const (n : ℝ))) sGZ =
      some (Tile.scalar (some mgVal)) := by
    have h1 : evalOpR R (.ref .real [] "__sg") sGZ = some (Tile.scalar (some (∑ j : Fin n, dyRow j * wRow j))) := by
      conv_lhs => unfold evalOpR
      rw [hGZreg .real [] "__sg" (by decide) (by decide), hGsg]
    have h2 : evalOpR R (.const (n : ℝ)) sGZ = some (Tile.scalar (some (n : ℝ))) := by unfold evalOpR; rfl
    conv_lhs => unfold evalOpR
    rw [h1, h2]; rfl
  let sMG := sGZ.setReg "__mg" .real [] (Tile.scalar (some mgVal))
  have hstMG := stepStmtR_assign_real R "__mg" _ sGZ mgVal hmgEval
  have hmgzEval : evalOpR R (.div .real .nil (.ref .real [] "__sgz") (.const (n : ℝ))) sMG =
      some (Tile.scalar (some mgzVal)) := by
    have h1 : evalOpR R (.ref .real [] "__sgz") sMG = some (Tile.scalar (some (∑ j : Fin n, dyRow j * wRow j * normalized xRow j))) := by
      conv_lhs => unfold evalOpR
      simp only [sMG, BlockState.setReg, show ("__sgz" : RegName) ≠ "__mg" by decide, ↓reduceIte, hGZsgz]
      rfl
    have h2 : evalOpR R (.const (n : ℝ)) sMG = some (Tile.scalar (some (n : ℝ))) := by unfold evalOpR; rfl
    conv_lhs => unfold evalOpR
    rw [h1, h2]; rfl
  let sMGZ := sMG.setReg "__mgz" .real [] (Tile.scalar (some mgzVal))
  have hstMGZ := stepStmtR_assign_real R "__mgz" _ sMG mgzVal hmgzEval
  have hM : sMGZ.mem = s.mem := hGZm.trans (hGm.trans hStM)
  have hP : sMGZ.pids = s.pids := hGZp.trans (hGp.trans hStP)
  obtain ⟨F, hLoop, hFDX, hFFrame⟩ :=
    lnBwdXWriteLoop_spec R n withGuard s (mean xRow) (invStd xRow) mgVal mgzVal 0 (Nat.zero_le n) sMGZ hP
      (by simp [sMGZ, sMG, BlockState.setReg, show ("__mu" : RegName) ≠ "__mgz" by decide,
            show ("__mu" : RegName) ≠ "__mg" by decide, hGZreg .real [] "__mu" (by decide) (by decide), hGmu])
      (by simp [sMGZ, sMG, BlockState.setReg, show ("__rstd" : RegName) ≠ "__mgz" by decide,
            show ("__rstd" : RegName) ≠ "__mg" by decide, hGZreg .real [] "__rstd" (by decide) (by decide), hGrstd])
      (by simp [sMGZ, sMG, BlockState.setReg, show ("__mg" : RegName) ≠ "__mgz" by decide])
      (by simp [sMGZ, BlockState.setReg])
      (fun o => congrFun (congrFun hM _) _)
      (fun o => congrFun (congrFun hM _) _)
      (fun o => congrFun (congrFun hM _) _)
  refine ⟨F, ?_, ?_, ?_⟩
  · unfold execR lnBwdXAlg
    simp only [stepStmtsR, stepStmtR, hCond, Tile.scalar, ↓reduceIte, bind, Option.bind]
    rw [stepStmtsR_append, stepStmtsR_append, hGuardStep]
    simp only [Option.bind, bind, hStRun, stepStmtsR, stepStmtR, hEqCond, Tile.scalar, ↓reduceIte]
    dsimp only [sMG] at hstMGZ
    dsimp only [offOp] at hSG hSGZ
    dsimp only [sMGZ, sMG] at hLoop
    rw [stepStmtsR_append, stepStmtsR_append, hSG]
    simp only [Option.bind, hSGZ, stepStmtsR, hstMG, hstMGZ, stepStmtR, hLoop]
  · intro j
    rw [hFDX j.val (Nat.zero_le _) j.isLt]
    rfl
  · intro r o hndx
    rw [hFFrame r o (by
      by_cases hr : r = ⟨"dx"⟩
      · exact Or.inr fun j _ hjn heq => hndx ⟨hr, by dsimp only [row] at *; omega, by dsimp only [row] at *; omega⟩
      · exact Or.inl hr), hM]

private theorem lnBwdXAlg_execR_fail (R : RoundingModel) (m n : Nat) (withGuard : Bool)
    (s : BlockState)
    (hFail : ¬ (s.pids 0 < m ∧ (withGuard = Bool.true → R.round .fp32 (n : ℝ) = (n : ℝ)) ∧ rowStatsMatch n s)) :
    execR R (lnBwdXAlg m n withGuard) s = none := by
  by_cases hrow : s.pids 0 < m
  · have hCond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat m)) s = some (Tile.scalar Bool.true) := by
      rw [evalOpR_pid0_lt, decide_eq_true hrow]
    by_cases hNE : withGuard = Bool.true → R.round .fp32 (n : ℝ) = (n : ℝ)
    · have hNotStats : ¬ rowStatsMatch n s := fun hs => hFail ⟨hrow, hNE, hs⟩
      have hGuardStep : stepStmtsR R (if withGuard then [guardConstExact .fp32 (n : ℝ)] else []) s = some s := by
        cases withGuard
        · simp only [Bool.false_eq_true, ↓reduceIte, stepStmtsR]
        · simp only [↓reduceIte, stepStmtsR, stepStmtR_guardConstExact, hNE rfl]
      obtain ⟨sSt, hStRun, hStM, hStP, hStMu, hStRstd, _⟩ :=
        run_computeRowStats R n (.programId 0) (s.pids 0) s (fun s' _ hp _ => by
          conv_lhs => unfold evalOpR
          simp [hp])
      let xRow : Row n := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * n + j.val)
      have hEqFalse : evalOpR R (.boolAnd .nil
          (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.programId 0)) .none) (.ref .real [] "__mu"))
          (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.programId 0)) .none) (.ref .real [] "__rstd"))) sSt =
          some (Tile.scalar Bool.false) := by
        have hp : evalOpR R (.programId 0) sSt = some (Tile.scalar (s.pids 0)) := by
          conv_lhs => unfold evalOpR
          simp [hStP]
        have hlm := evalOpR_load_real R ⟨"mean"⟩ (.programId 0) sSt (s.pids 0) hp
        have hlr := evalOpR_load_real R ⟨"rstd"⟩ (.programId 0) sSt (s.pids 0) hp
        have hrm : sSt.readMem ⟨"mean"⟩ (s.pids 0) = s.readMem ⟨"mean"⟩ (s.pids 0) := by simp [BlockState.readMem, hStM]
        have hrr : sSt.readMem ⟨"rstd"⟩ (s.pids 0) = s.readMem ⟨"rstd"⟩ (s.pids 0) := by simp [BlockState.readMem, hStM]
        rw [hrm] at hlm; rw [hrr] at hlr
        have hmu : evalOpR R (.ref .real [] "__mu") sSt = some (Tile.scalar (some (mean xRow))) := by
          conv_lhs => unfold evalOpR
          exact hStMu
        have hrstd : evalOpR R (.ref .real [] "__rstd") sSt = some (Tile.scalar (some (invStd xRow))) := by
          conv_lhs => unfold evalOpR
          exact hStRstd
        have he1 : evalOpR R (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.programId 0)) .none) (.ref .real [] "__mu")) sSt =
            some (Tile.scalar (decide (s.readMem ⟨"mean"⟩ (s.pids 0) = mean xRow))) :=
          evalOpR_eq_real R _ _ sSt _ _ hlm hmu
        have he2 : evalOpR R (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.programId 0)) .none) (.ref .real [] "__rstd")) sSt =
            some (Tile.scalar (decide (s.readMem ⟨"rstd"⟩ (s.pids 0) = invStd xRow))) :=
          evalOpR_eq_real R _ _ sSt _ _ hlr hrstd
        conv_lhs => unfold evalOpR
        rw [he1, he2]
        by_cases h1 : s.readMem ⟨"mean"⟩ (s.pids 0) = mean xRow
        · have h2 : s.readMem ⟨"rstd"⟩ (s.pids 0) ≠ invStd xRow := fun h => hNotStats ⟨h1, h⟩
          rw [decide_eq_true h1, decide_eq_false h2]; rfl
        · rw [decide_eq_false h1]; cases decide (s.readMem ⟨"rstd"⟩ (s.pids 0) = invStd xRow) <;> rfl
      unfold execR lnBwdXAlg
      simp only [stepStmtsR, stepStmtR, hCond, Tile.scalar, ↓reduceIte, bind, Option.bind]
      rw [stepStmtsR_append, stepStmtsR_append, hGuardStep]
      simp only [Option.bind, bind, hStRun, stepStmtsR, stepStmtR, hEqFalse, Tile.scalar,
        Bool.false_eq_true, ↓reduceIte, stepStmtR_failStmt]
    · push Not at hNE
      rcases hNE with ⟨hg, hne⟩
      unfold execR lnBwdXAlg
      simp only [hg, stepStmtsR, stepStmtR, hCond, Tile.scalar, ↓reduceIte, bind, Option.bind]
      rw [stepStmtsR_append, stepStmtsR_append]
      simp only [stepStmtsR, stepStmtR_guardConstExact, hne, ↓reduceIte, bind, Option.bind]
  · have hCond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat m)) s = some (Tile.scalar Bool.false) := by
      rw [evalOpR_pid0_lt, decide_eq_false hrow]
    unfold execR lnBwdXAlg
    simp only [stepStmtsR, stepStmtR, hCond, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
      stepStmtR_failStmt, bind, Option.bind]

/-- Triton LayerNorm backward-X projection (`Projection tritonLayerNormBwdXFrontend`). -/
def tritonLayerNormBwdXProjection : Projection tritonLayerNormBwdXFrontend where
  lower p := if 0 < p.n ∧ p.n ≤ p.block then some (lnBwdXAlg p.m p.n Bool.false) else none
  ports := by
    intro p k hlow
    by_cases hok : 0 < p.n ∧ p.n ≤ p.block
    · simp only [hok, and_self, ↓reduceIte, Option.some.injEq] at hlow; subst hlow; exact ⟨rfl, rfl⟩
    · simp only [hok, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    by_cases hok : 0 < p.n ∧ p.n ≤ p.block
    · simp only [hok, and_self, ↓reduceIte, Option.some.injEq] at hlow
      subst hlow
      rcases hok with ⟨hn0, hnb⟩
      by_cases hgood : s.pids 0 < p.m ∧ rowStatsMatch p.n s
      · rcases hgood with ⟨hrow, hStats⟩
        obtain ⟨F1, hExec1, hDX1, hFr1⟩ :=
          lnBwdXAlg_execR_ok R p.m p.n Bool.false s hrow (fun h => by cases h) hStats
        have hTri0 := LayerNorm.backwardX_exec p.n p.block hnb s ⟨0, hn0⟩ hStats.1 hStats.2
        cases hTri : exec (Source._backward_x ⟨"dy"⟩ ⟨"x"⟩ ⟨"w"⟩ ⟨"mean"⟩ ⟨"rstd"⟩ ⟨"dx"⟩ p.n p.block).eraseDType.toAlgKernel s with
        | none => simp [hTri] at hTri0
        | some t =>
          have hSrc : tritonLayerNormBwdXFrontend.run p R s = some (projectLNBwdXTriton p.n s t) := by
            dsimp only [tritonLayerNormBwdXFrontend]
            simp only [hn0, hnb, hrow, hStats, and_self, ↓reduceIte, hTri]
          rw [hExec1, hSrc]
          simp only [Option.map_some, Option.some.injEq]
          funext r o
          unfold projectLNBwdXTriton
          by_cases hdx : r = ⟨"dx"⟩ ∧ s.pids 0 * p.n ≤ o ∧ o < s.pids 0 * p.n + p.n
          · rcases hdx with ⟨rfl, h1, h2⟩
            simp only [h1, h2, and_self, ↓reduceIte]
            let j : Fin p.n := ⟨o - s.pids 0 * p.n, by omega⟩
            have hoEq : o = s.pids 0 * p.n + j.val := by dsimp only [j]; omega
            have hTriJ := LayerNorm.backwardX_exec p.n p.block hnb s j hStats.1 hStats.2
            rw [hTri] at hTriJ
            simp only [Option.map_some, Option.some.injEq] at hTriJ
            have hL := hDX1 j
            rw [← hoEq] at hL hTriJ
            rw [hL, hTriJ]; rfl
          · simp only [hdx, ↓reduceIte]
            exact hFr1 r o hdx
      · rw [lnBwdXAlg_execR_fail R p.m p.n Bool.false s (fun ⟨h1, _, h3⟩ => hgood ⟨h1, h3⟩)]
        dsimp only [tritonLayerNormBwdXFrontend]
        have hneg : ¬ (0 < p.n ∧ p.n ≤ p.block ∧ s.pids 0 < p.m ∧ rowStatsMatch p.n s) :=
          fun ⟨_, _, h1, h2⟩ => hgood ⟨h1, h2⟩
        simp [hneg]
    · simp only [hok, ↓reduceIte] at hlow; cases hlow

/-! ### TileLang LayerNorm backward-X frontend (AST-driven via `LayerNorm.Tile.execTileLangCta`) -/

def parseLNBwdXDims (p : Program) : Option (Nat × Nat) :=
  if p.mode == .tileLang && p.fastMath == some Bool.false && p.accepted then
    match p.definition with
    | .direct ⟨_, [.required `DY, .required `X, .required `W, .required `Mean, .required `Rstd],
        [ .annotate `DY (.list [.integer m, .integer n]) (.ident `T.float32),
          .annotate `X (.list [.integer m1, .integer n1]) (.ident `T.float32),
          .annotate `W (.list [.integer n2]) (.ident `T.float32),
          .annotate `Mean (.list [.integer m2]) (.ident `T.float32),
          .annotate `Rstd (.list [.integer m3]) (.ident `T.float32),
          .assign (.variable `DX) (.call `T.empty [.pos (.list [.integer m4, .integer n3]), .pos (.ident `T.float32)]),
          .kernel [.pos (.integer m5), .keyword `threads (.integer 128)] [`row] _,
          .ret (.ident `DX) ]⟩ =>
      if m == m1 && m == m2 && m == m3 && m == m4 && m == m5 && n == n1 && n == n2 && n == n3 &&
          m ≤ 2 ^ 31 && 0 < n && n < 2 ^ 31 then some (m, n) else none
    | _ => none
  else none

theorem parseLNBwdXDims_backwardXKernel {m n : Nat} (hm : m ≤ 2 ^ 31) (hn0 : 0 < n) (hn : n < 2 ^ 31) :
    parseLNBwdXDims (LayerNorm.Tile.backwardXKernel m n) = some (m, n) := by
  unfold parseLNBwdXDims
  rw [LayerNorm.Tile.backwardXKernel_fastMath, LayerNorm.Tile.backwardXKernel_accepted]
  have hmode : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  have hfm : (some Bool.false == some Bool.false) = Bool.true := by decide
  dsimp only [LayerNorm.Tile.backwardXKernel, LayerNorm.Tile.backwardXTemplate]
  simp only [hmode, hfm, beq_self_eq_true, Bool.false_eq_true, decide_eq_true hm, decide_eq_true hn0, decide_eq_true hn,
    Bool.and_self, ↓reduceIte]

def lnBwdXDistInit (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 ∧ a.region = ⟨(`X).toString⟩ then .of .fp32 (some (s.readMem ⟨"x"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`DY).toString⟩ then .of .fp32 (some (s.readMem ⟨"dy"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`W).toString⟩ then .of .fp32 (some (s.readMem ⟨"w"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`Mean).toString⟩ then .of .fp32 (some (s.readMem ⟨"mean"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`Rstd).toString⟩ then .of .fp32 (some (s.readMem ⟨"rstd"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`DX).toString⟩ then .of .fp32 (some (s.readMem ⟨"dx"⟩ a.offset))
      else .of .fp32 (some 0) }

def projectLNBwdXTileLang (n : Nat) (s : BlockState) (σ : DistState) : BlockState :=
  let row := s.pids 0
  { s with
    mem := fun r o =>
      if r = ⟨"dx"⟩ ∧ row * n ≤ o ∧ o < row * n + n then
        MemCell.of .real (readFloat .fp32 (σ.cell (LayerNorm.Tile.addr `DX o)))
      else s.mem r o }

def tilelangLayerNormBwdXFrontend : FrontendSemantics Program where
  inputs _ := [⟨"dy"⟩, ⟨"x"⟩, ⟨"w"⟩, ⟨"mean"⟩, ⟨"rstd"⟩]
  outputs _ := [⟨"dx"⟩]
  run p R s :=
    open Classical in
    match parseLNBwdXDims p with
    | some (m, n) =>
      if s.pids 0 < m ∧ R.round .fp32 (n : ℝ) = (n : ℝ) ∧ rowStatsMatch n s then
        match LayerNorm.Tile.execTileLangCta R p ⟨0, [s.pids 0]⟩ (lnBwdXDistInit s) with
        | .ok σ' => some (projectLNBwdXTileLang n s σ')
        | .error _ => none
      else none
    | none => none

def tilelangLayerNormBwdXProjection : Projection tilelangLayerNormBwdXFrontend where
  lower p :=
    match parseLNBwdXDims p with
    | some (m, n) =>
      open Classical in
      if p.definition = (LayerNorm.Tile.backwardXKernel m n).definition then
        some (lnBwdXAlg m n Bool.true)
      else none
    | none => none
  ports := by
    intro p k hlow
    cases hparse : parseLNBwdXDims p with
    | none => simp [hparse] at hlow
    | some dims =>
      rcases dims with ⟨m, n⟩
      simp only [hparse] at hlow
      by_cases hdef : p.definition = (LayerNorm.Tile.backwardXKernel m n).definition
      · simp only [hdef, ↓reduceIte, Option.some.injEq] at hlow
        subst hlow; exact ⟨rfl, rfl⟩
      · simp only [hdef, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    cases hparse : parseLNBwdXDims p with
    | none => simp [hparse] at hlow
    | some dims =>
      rcases dims with ⟨m, n⟩
      simp only [hparse] at hlow
      by_cases hdef : p.definition = (LayerNorm.Tile.backwardXKernel m n).definition
      · simp only [hdef, ↓reduceIte, Option.some.injEq] at hlow
        subst hlow
        have hbounds : p.mode = .tileLang ∧ p.accepted = Bool.true ∧ m ≤ 2 ^ 31 ∧ 0 < n ∧ n < 2 ^ 31 := by
          unfold parseLNBwdXDims at hparse
          by_cases hhead : (p.mode == .tileLang && p.fastMath == some Bool.false && p.accepted) = Bool.true
          · simp only [hhead, ↓reduceIte] at hparse
            rcases Bool.and_eq_true_iff.mp hhead with ⟨hhead', hacc⟩
            rcases Bool.and_eq_true_iff.mp hhead' with ⟨hmode, _⟩
            have hmodeEq : p.mode = .tileLang := by
              cases hpm : p.mode with
              | tileLang => rfl
              | tileScale => rw [hpm] at hmode; exact absurd hmode (by decide)
            split at hparse
            · split at hparse
              · rename_i hc
                simp only [Option.some.injEq, Prod.mk.injEq] at hparse
                rcases hparse with ⟨rfl, rfl⟩
                simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
                exact ⟨hmodeEq, hacc, hc.1.1.2, hc.1.2, hc.2⟩
              · cases hparse
            · cases hparse
          · simp only [hhead, ↓reduceIte] at hparse; cases hparse
        rcases hbounds with ⟨hmode, hacc, hm, hn0, hn⟩
        have hExecEq : ∀ cta σ, LayerNorm.Tile.execTileLangCta R p cta σ =
            LayerNorm.Tile.execTileLangCta R (LayerNorm.Tile.backwardXKernel m n) cta σ := by
          intro cta σ
          exact execTileLangCta_congr R p (LayerNorm.Tile.backwardXKernel m n) cta σ
            hmode (hacc.trans (LayerNorm.Tile.backwardXKernel_accepted m n).symm) hdef
        by_cases hgood : s.pids 0 < m ∧ R.round .fp32 (n : ℝ) = (n : ℝ) ∧ rowStatsMatch n s
        · rcases hgood with ⟨hrow, hNE, hStats⟩
          obtain ⟨F1, hExec1, hDX1, hFr1⟩ :=
            lnBwdXAlg_execR_ok R m n Bool.true s hrow (fun _ => hNE) hStats
          let row : Fin m := ⟨s.pids 0, hrow⟩
          let xMat : Fin m → Row n := fun r j => s.readMem ⟨"x"⟩ (r.val * n + j.val)
          let dyMat : Fin m → Row n := fun r j => s.readMem ⟨"dy"⟩ (r.val * n + j.val)
          let wRow : Row n := fun j => s.readMem ⟨"w"⟩ j.val
          have h1 : (`DY).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h2 : (`W).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h3 : (`W).toString ≠ (`DY).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h4 : (`Mean).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h5 : (`Mean).toString ≠ (`DY).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h6 : (`Mean).toString ≠ (`W).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h7 : (`Rstd).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h8 : (`Rstd).toString ≠ (`DY).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h9 : (`Rstd).toString ≠ (`W).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h10 : (`Rstd).toString ≠ (`Mean).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          obtain ⟨σFinal, hTileRun, _, hTDX, _⟩ :=
            LayerNorm.Tile.backwardX_cta R m n hm hn0 hn hNE (lnBwdXDistInit s) (by change 0 < 1; omega)
              xMat dyMat wRow row
              (fun j => by simp [lnBwdXDistInit, LayerNorm.Tile.addr, xMat])
              (fun j => by simp [lnBwdXDistInit, LayerNorm.Tile.addr, h1, dyMat])
              (fun j => by simp [lnBwdXDistInit, LayerNorm.Tile.addr, h2, h3, wRow])
              (by simp [lnBwdXDistInit, LayerNorm.Tile.addr, h4, h5, h6]; exact congrArg (fun v => MemCell.of .fp32 (some v)) hStats.1)
              (by simp [lnBwdXDistInit, LayerNorm.Tile.addr, h7, h8, h9, h10]; exact congrArg (fun v => MemCell.of .fp32 (some v)) hStats.2)
          have hSrc : tilelangLayerNormBwdXFrontend.run p R s =
              some (projectLNBwdXTileLang n s σFinal) := by
            dsimp only [tilelangLayerNormBwdXFrontend]
            rw [hparse]; dsimp only
            simp only [hrow, hNE, hStats, and_self, ↓reduceIte]; rw [hExecEq, hTileRun]
          rw [hExec1, hSrc]
          simp only [Option.map_some, Option.some.injEq]
          funext r o
          unfold projectLNBwdXTileLang
          by_cases hdx : r = ⟨"dx"⟩ ∧ s.pids 0 * n ≤ o ∧ o < s.pids 0 * n + n
          · rcases hdx with ⟨rfl, h1', h2'⟩
            simp only [h1', h2', and_self, ↓reduceIte]
            let j : Fin n := ⟨o - s.pids 0 * n, by omega⟩
            have hoEq : o = s.pids 0 * n + j.val := by dsimp only [j]; omega
            have hL := hDX1 j; have hR := hTDX j
            rw [← hoEq] at hL hR
            rw [hL, hR, storeCell_readFloat]; rfl
          · simp only [hdx, ↓reduceIte]
            exact hFr1 r o hdx
        · rw [lnBwdXAlg_execR_fail R m n Bool.true s (fun ⟨h1, h2, h3⟩ => hgood ⟨h1, h2 rfl, h3⟩)]
          dsimp only [tilelangLayerNormBwdXFrontend]
          rw [hparse]; dsimp only; simp [hgood]
      · simp only [hdef, ↓reduceIte] at hlow; cases hlow

/-- **Headline Theorem 2b (LayerNorm BackwardX, Frozen V2.1 `CrossFrontendEquiv`):**
Landed Triton `Source._backward_x` and landed TileLang `LayerNorm.Tile.backwardXKernel`
(`#202`) are cross-frontend equivalent (`original ≡[.triv] candidate`) through the shared base
for every `m ≤ 2^31`, `0 < n < 2^31`, `n ≤ block`, and every `BlockState`. -/
theorem layernorm_backwardX_crossFrontend_equiv
    {m n block : Nat} (hm : m ≤ 2 ^ 31) (hn0 : 0 < n) (hn : n < 2 ^ 31) (hnb : n ≤ block)
    (s : BlockState) (hrow : s.pids 0 < m) (hStats : rowStatsMatch n s) :
    CrossFrontendEquiv tritonLayerNormBwdXProjection tilelangLayerNormBwdXProjection
      ⟨m, n, block⟩ (LayerNorm.Tile.backwardXKernel m n) .triv s := by
  have hL : tritonLayerNormBwdXProjection.lower ⟨m, n, block⟩ = some (lnBwdXAlg m n Bool.false) := by
    change (if 0 < n ∧ n ≤ block then some (lnBwdXAlg m n Bool.false) else none) = _
    simp [hn0, hnb]
  have hR : tilelangLayerNormBwdXProjection.lower (LayerNorm.Tile.backwardXKernel m n) =
      some (lnBwdXAlg m n Bool.true) := by
    change (match parseLNBwdXDims (LayerNorm.Tile.backwardXKernel m n) with
      | some (m', n') =>
        open Classical in
        if (LayerNorm.Tile.backwardXKernel m n).definition =
            (LayerNorm.Tile.backwardXKernel m' n').definition then
          some (lnBwdXAlg m' n' Bool.true) else none
      | none => none) = _
    rw [parseLNBwdXDims_backwardXKernel hm hn0 hn]; simp
  obtain ⟨F1, hE1, hD1, hFr1⟩ := lnBwdXAlg_execR_ok .triv m n Bool.false s hrow (fun h => by cases h) hStats
  obtain ⟨F2, hE2, hD2, hFr2⟩ := lnBwdXAlg_execR_ok .triv m n Bool.true s hrow (fun _ => rfl) hStats
  refine crossFrontendEquiv_of_execR_agree
    tritonLayerNormBwdXProjection tilelangLayerNormBwdXProjection
    ⟨m, n, block⟩ (LayerNorm.Tile.backwardXKernel m n) .triv s
    hL hR rfl rfl hE1 hE2 ?_
  intro idx o
  fin_cases idx
  change F1.mem ⟨"dx"⟩ o = F2.mem ⟨"dx"⟩ o
  by_cases hdx : s.pids 0 * n ≤ o ∧ o < s.pids 0 * n + n
  · let j : Fin n := ⟨o - s.pids 0 * n, by omega⟩
    have hoEq : o = s.pids 0 * n + j.val := by dsimp only [j]; omega
    have hL' := hD1 j; have hR' := hD2 j
    rw [← hoEq] at hL' hR'
    rw [hL', hR']; rfl
  · rw [hFr1 ⟨"dx"⟩ o (fun h => hdx h.2), hFr2 ⟨"dx"⟩ o (fun h => hdx h.2)]

/-! ## Section 3: LayerNorm BackwardAffine (`hasBias = Bool.false` and `Bool.true`) -/

/-- Triton single-column LayerNorm backward-affine descriptor wrapping landed `Source._backward_affine`. -/
structure TritonLNBwdAffProg where
  m : Nat
  n : Nat
  tile : Nat
  chunks : Nat
  hasBias : Bool

/-- Predicate: saved forward statistics `"mean"[r]` and `"rstd"[r]` match every row `r : Fin m`. -/
def allRowStatsMatch (m n : Nat) (s : BlockState) : Prop :=
  ∀ r : Fin m,
    let xRow : Row n := fun j => s.readMem ⟨"x"⟩ (r.val * n + j.val)
    s.readMem ⟨"mean"⟩ r.val = mean xRow ∧ s.readMem ⟨"rstd"⟩ r.val = invStd xRow

def projectLNBwdAffTriton (hasBias : Bool) (s t : BlockState) : BlockState :=
  let col := s.pids 0
  { s with
    mem := fun r o =>
      if r = ⟨"dwOut"⟩ ∧ o = col then MemCell.real (t.readMem ⟨"dwOut"⟩ col)
      else if hasBias ∧ r = ⟨"dbOut"⟩ ∧ o = col then MemCell.real (t.readMem ⟨"dbOut"⟩ col)
      else s.mem r o }

def tritonLayerNormBwdAffFrontend : FrontendSemantics TritonLNBwdAffProg where
  inputs _ := [⟨"dy"⟩, ⟨"x"⟩, ⟨"mean"⟩, ⟨"rstd"⟩]
  outputs p := if p.hasBias then [⟨"dwOut"⟩, ⟨"dbOut"⟩] else [⟨"dwOut"⟩]
  run p _R s :=
    open Classical in
    if 0 < p.m ∧ p.m ≤ p.chunks * p.tile ∧ s.pids 0 < p.n ∧ allRowStatsMatch p.m p.n s then
      match exec (Source._backward_affine ⟨"dy"⟩ ⟨"x"⟩ ⟨"mean"⟩ ⟨"rstd"⟩ ⟨"dwOut"⟩ ⟨"dbOut"⟩
          p.m p.n p.tile p.chunks p.hasBias).eraseDType.toAlgKernel s with
      | some t => some (projectLNBwdAffTriton p.hasBias s t)
      | none => none
    else none

/-- Guard statement checking `allRowStatsMatch m n s`. -/
def guardAllRowStats (m n : Nat) : Stmt :=
  .forLoop "__r" m
    (computeRowStatsStmts n (.ref .nat [] "__r") ++
     [ .ifThenElse
         (.boolAnd .nil
           (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__mu"))
           (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__rstd")))
         [] [ failStmt ] ])

private theorem stepForLoopAuxR_guardAllRowStats (R : RoundingModel) (m n : Nat) (s0 : BlockState)
    (k : Nat) (hk : k ≤ m) (s : BlockState) (hmem : s.mem = s0.mem) (hpids : s.pids = s0.pids) :
    ((∃ s', stepForLoopAuxR R "__r" k m
        (computeRowStatsStmts n (.ref .nat [] "__r") ++
         [ .ifThenElse
             (.boolAnd .nil
               (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__mu"))
               (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__rstd")))
             [] [ failStmt ] ]) s = some s' ∧ s'.mem = s0.mem ∧ s'.pids = s0.pids) ∧
     ∀ r : Fin m, k ≤ r.val →
       let xRow : Row n := fun j => s0.readMem ⟨"x"⟩ (r.val * n + j.val)
       s0.readMem ⟨"mean"⟩ r.val = mean xRow ∧ s0.readMem ⟨"rstd"⟩ r.val = invStd xRow) ∨
    (stepForLoopAuxR R "__r" k m
        (computeRowStatsStmts n (.ref .nat [] "__r") ++
         [ .ifThenElse
             (.boolAnd .nil
               (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__mu"))
               (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__rstd")))
             [] [ failStmt ] ]) s = none ∧
     ∃ r : Fin m, k ≤ r.val ∧
       let xRow : Row n := fun j => s0.readMem ⟨"x"⟩ (r.val * n + j.val)
       ¬ (s0.readMem ⟨"mean"⟩ r.val = mean xRow ∧ s0.readMem ⟨"rstd"⟩ r.val = invStd xRow)) := by
  by_cases heq : k = m
  · subst heq
    left
    exact ⟨⟨s, stepForLoopAuxR_self R "__r" k _ s, hmem, hpids⟩, fun r hr => by omega⟩
  · have hlt : k < m := by omega
    let s1 := s.setReg "__r" .nat [] (Tile.scalar k)
    have hs1r : s1.regs .nat [] "__r" = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    obtain ⟨sSt, hStRun, hStM, hStP, hStMu, hStRstd, hStReg⟩ :=
      run_computeRowStats R n (.ref .nat [] "__r") k s1 (fun u _ _ hureg => by
        conv_lhs => unfold evalOpR
        rw [hureg .nat [] "__r" (by decide) (by decide) (by decide) (by decide) (by decide), hs1r])
    have hStR : sSt.regs .nat [] "__r" = some (Tile.scalar k) := by
      rw [hStReg .nat [] "__r" (by decide) (by decide) (by decide) (by decide) (by decide), hs1r]
    let xRow : Row n := fun j => s0.readMem ⟨"x"⟩ (k * n + j.val)
    have hRowEq : (fun j : Fin n => s1.readMem ⟨"x"⟩ (k * n + j.val)) = xRow := by
      funext j; simp [BlockState.readMem, s1, BlockState.setReg, hmem, xRow]
    rw [hRowEq] at hStMu hStRstd
    have hrE : evalOpR R (.ref .nat [] "__r") sSt = some (Tile.scalar k) := by
          conv_lhs => unfold evalOpR
          exact hStR
    have hlm := evalOpR_load_real R ⟨"mean"⟩ (.ref .nat [] "__r") sSt k hrE
    have hlr := evalOpR_load_real R ⟨"rstd"⟩ (.ref .nat [] "__r") sSt k hrE
    have hrm : sSt.readMem ⟨"mean"⟩ k = s0.readMem ⟨"mean"⟩ k := by simp [BlockState.readMem, hStM, s1, BlockState.setReg, hmem]
    have hrr : sSt.readMem ⟨"rstd"⟩ k = s0.readMem ⟨"rstd"⟩ k := by simp [BlockState.readMem, hStM, s1, BlockState.setReg, hmem]
    rw [hrm] at hlm; rw [hrr] at hlr
    have hmuE : evalOpR R (.ref .real [] "__mu") sSt = some (Tile.scalar (some (mean xRow))) := by
          conv_lhs => unfold evalOpR
          exact hStMu
    have hrstdE : evalOpR R (.ref .real [] "__rstd") sSt = some (Tile.scalar (some (invStd xRow))) := by
          conv_lhs => unfold evalOpR
          exact hStRstd
    by_cases hcur : s0.readMem ⟨"mean"⟩ k = mean xRow ∧ s0.readMem ⟨"rstd"⟩ k = invStd xRow
    · have hEqTrue : evalOpR R (.boolAnd .nil
          (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__mu"))
          (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__rstd"))) sSt =
          some (Tile.scalar Bool.true) := by
        have h1 : evalOpR R (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__mu")) sSt = some (Tile.scalar Bool.true) := by
          rw [evalOpR_eq_real R _ _ sSt _ _ hlm hmuE, decide_eq_true hcur.1]
        have h2 : evalOpR R (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__rstd")) sSt = some (Tile.scalar Bool.true) := by
          rw [evalOpR_eq_real R _ _ sSt _ _ hlr hrstdE, decide_eq_true hcur.2]
        conv_lhs => unfold evalOpR
        rw [h1, h2]; rfl
      have hBodyOk : stepStmtsR R (computeRowStatsStmts n (.ref .nat [] "__r") ++ [.ifThenElse
            (.boolAnd .nil
              (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__mu"))
              (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__rstd")))
            [] [ failStmt ]]) s1 = some sSt := by
        rw [stepStmtsR_append, hStRun]
        simp only [Option.bind, bind, stepStmtsR, stepStmtR, hEqTrue, Tile.scalar, ↓reduceIte]
      rcases stepForLoopAuxR_guardAllRowStats R m n s0 (k + 1) (by omega) sSt (hStM.trans hmem) (hStP.trans hpids) with
        ⟨⟨s', hs', hsm', hsp'⟩, hall⟩ | ⟨hnone, ⟨r, hr1, hr2⟩⟩
      · left
        refine ⟨⟨s', ?_, hsm', hsp'⟩, fun r hr => ?_⟩
        · dsimp only [s1] at hBodyOk; rw [stepForLoopAuxR_lt R "__r" k m _ s hlt, hBodyOk]; exact hs'
        · by_cases hrk : r.val = k
          · rw [hrk]; exact hcur
          · exact hall r (by omega)
      · right
        refine ⟨?_, ⟨r, by omega, hr2⟩⟩
        dsimp only [s1] at hBodyOk; rw [stepForLoopAuxR_lt R "__r" k m _ s hlt, hBodyOk]; exact hnone
    · have hEqFalse : evalOpR R (.boolAnd .nil
          (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__mu"))
          (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__rstd"))) sSt =
          some (Tile.scalar Bool.false) := by
        have h1 : evalOpR R (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__mu")) sSt =
            some (Tile.scalar (decide (s0.readMem ⟨"mean"⟩ k = mean xRow))) :=
          evalOpR_eq_real R _ _ sSt _ _ hlm hmuE
        have h2 : evalOpR R (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__rstd")) sSt =
            some (Tile.scalar (decide (s0.readMem ⟨"rstd"⟩ k = invStd xRow))) :=
          evalOpR_eq_real R _ _ sSt _ _ hlr hrstdE
        conv_lhs => unfold evalOpR
        rw [h1, h2]
        by_cases h1' : s0.readMem ⟨"mean"⟩ k = mean xRow
        · have h2' : s0.readMem ⟨"rstd"⟩ k ≠ invStd xRow := fun h => hcur ⟨h1', h⟩
          rw [decide_eq_true h1', decide_eq_false h2']; rfl
        · rw [decide_eq_false h1']; cases decide (s0.readMem ⟨"rstd"⟩ k = invStd xRow) <;> rfl
      have hBodyNone : stepStmtsR R (computeRowStatsStmts n (.ref .nat [] "__r") ++ [.ifThenElse
            (.boolAnd .nil
              (.eq .real .nil (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__mu"))
              (.eq .real .nil (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none) (.ref .real [] "__rstd")))
            [] [ failStmt ]]) s1 = none := by
        rw [stepStmtsR_append, hStRun]
        simp only [Option.bind, bind, stepStmtsR, stepStmtR, hEqFalse, Tile.scalar, Bool.false_eq_true, ↓reduceIte, stepStmtR_failStmt]
      right
      refine ⟨?_, ⟨⟨k, hlt⟩, le_rfl, hcur⟩⟩
      dsimp only [s1] at hBodyNone; rw [stepForLoopAuxR_lt R "__r" k m _ s hlt, hBodyNone]; rfl
termination_by m - k

/-- Lowered `AlgKernel` for single-column LayerNorm backward-affine. -/
def lnBwdAffAlg (m n : Nat) (hasBias withRound : Bool) : AlgKernel where
  inputs := [⟨"dy"⟩, ⟨"x"⟩, ⟨"mean"⟩, ⟨"rstd"⟩]
  outputs := if hasBias then [⟨"dwOut"⟩, ⟨"dbOut"⟩] else [⟨"dwOut"⟩]
  body :=
    [ .ifThenElse (.lt .nat .nil (.programId 0) (.constNat n))
        ([ guardAllRowStats m n ] ++
         sumLoopStmts "__dw" "__r" m
           (.mul .real .nil
             (.load .real (.region ⟨"dy"⟩ (.add .nat .nil (.mul .nat .nil (.ref .nat [] "__r") (.constNat n)) (.programId 0))) .none)
             (.mul .real .nil
               (.sub .real .nil
                 (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.ref .nat [] "__r") (.constNat n)) (.programId 0))) .none)
                 (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none))
               (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none))) ++
         sumLoopStmts "__db" "__r" m
           (.load .real (.region ⟨"dy"⟩ (.add .nat .nil (.mul .nat .nil (.ref .nat [] "__r") (.constNat n)) (.programId 0))) .none) ++
         [ .store .real [] (.region ⟨"dwOut"⟩ (.programId 0))
             (if withRound then roundVia .fp32 (.ref .real [] "__dw") else .ref .real [] "__dw") .none ] ++
         (if hasBias then
            [ .store .real [] (.region ⟨"dbOut"⟩ (.programId 0))
                (if withRound then roundVia .fp32 (.ref .real [] "__db") else .ref .real [] "__db") .none ]
          else []))
        [ failStmt ] ]

private theorem lnBwdAffAlg_execR_ok (R : RoundingModel) (m n : Nat) (hasBias withRound : Bool)
    (s : BlockState) (hcol : s.pids 0 < n) (hStats : allRowStatsMatch m n s) :
    let col : Fin n := ⟨s.pids 0, hcol⟩
    let xMat : Fin m → Row n := fun r j => s.readMem ⟨"x"⟩ (r.val * n + j.val)
    let dyMat : Fin m → Row n := fun r j => s.readMem ⟨"dy"⟩ (r.val * n + j.val)
    ∃ F, execR R (lnBwdAffAlg m n hasBias withRound) s = some F ∧
      F.mem ⟨"dwOut"⟩ col.val = MemCell.real (if withRound then R.round .fp32 (weightGrad xMat dyMat col) else weightGrad xMat dyMat col) ∧
      (hasBias = Bool.true → F.mem ⟨"dbOut"⟩ col.val = MemCell.real (if withRound then R.round .fp32 (biasGrad dyMat col) else biasGrad dyMat col)) ∧
      (∀ r o, ¬ (r = ⟨"dwOut"⟩ ∧ o = col.val) → ¬ (hasBias = Bool.true ∧ r = ⟨"dbOut"⟩ ∧ o = col.val) → F.mem r o = s.mem r o) := by
  intro col xMat dyMat
  have hCond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat n)) s = some (Tile.scalar Bool.true) := by

    rw [evalOpR_pid0_lt, decide_eq_true hcol]
  have hGuard : ∃ sG, stepStmtR R (guardAllRowStats m n) s = some sG ∧ sG.mem = s.mem ∧ sG.pids = s.pids := by
    rcases stepForLoopAuxR_guardAllRowStats R m n s 0 (Nat.zero_le m) s rfl rfl with
      ⟨⟨sG, hsG, hsm, hsp⟩, _⟩ | ⟨_, ⟨r, _, hbad⟩⟩
    · exact ⟨sG, by simpa [guardAllRowStats, stepStmtR] using hsG, hsm, hsp⟩
    · exact absurd (hStats r) hbad
  rcases hGuard with ⟨sG, hGuardRun, hGm, hGp⟩
  let rOff : Op .nat [] := .add .nat .nil (.mul .nat .nil (.ref .nat [] "__r") (.constNat n)) (.programId 0)
  obtain ⟨sDW, hSDW, hDWm, hDWp, hDWreg, _⟩ :=
    run_sumLoop R "__dw" "__r" m
      (.mul .real .nil
        (.load .real (.region ⟨"dy"⟩ rOff) .none)
        (.mul .real .nil
          (.sub .real .nil (.load .real (.region ⟨"x"⟩ rOff) .none) (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none))
          (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none)))
      (fun r => s.readMem ⟨"dy"⟩ (r * n + col.val) * ((s.readMem ⟨"x"⟩ (r * n + col.val) - s.readMem ⟨"mean"⟩ r) * s.readMem ⟨"rstd"⟩ r))
      (by decide) sG
      (fun r u hum hup _ hur => by
        have hr : evalOpR R (.ref .nat [] "__r") u = some (Tile.scalar r) := by
          conv_lhs => unfold evalOpR
          exact hur
        have hcn : evalOpR R (.constNat n) u = some (Tile.scalar n) := by unfold evalOpR; rfl
        have hmul : evalOpR R (.mul .nat .nil (.ref .nat [] "__r") (.constNat n)) u = some (Tile.scalar (r * n)) := by
          conv_lhs => unfold evalOpR
          rw [hr, hcn]; rfl
        have hp : evalOpR R (.programId 0) u = some (Tile.scalar col.val) := by
          conv_lhs => unfold evalOpR
          simp [hup, hGp, col]
        have hoff : evalOpR R (.add .nat .nil (.mul .nat .nil (.ref .nat [] "__r") (.constNat n)) (.programId 0)) u = some (Tile.scalar (r * n + col.val)) := by
          conv_lhs => unfold evalOpR
          rw [hmul, hp]; rfl
        have hdy := evalOpR_load_real R ⟨"dy"⟩ _ u _ hoff
        have hx := evalOpR_load_real R ⟨"x"⟩ _ u _ hoff
        have hmn := evalOpR_load_real R ⟨"mean"⟩ _ u _ hr
        have hrs := evalOpR_load_real R ⟨"rstd"⟩ _ u _ hr
        have h1 : u.readMem ⟨"dy"⟩ (r * n + col.val) = s.readMem ⟨"dy"⟩ (r * n + col.val) := by simp [BlockState.readMem, hum, hGm]
        have h2 : u.readMem ⟨"x"⟩ (r * n + col.val) = s.readMem ⟨"x"⟩ (r * n + col.val) := by simp [BlockState.readMem, hum, hGm]
        have h3 : u.readMem ⟨"mean"⟩ r = s.readMem ⟨"mean"⟩ r := by simp [BlockState.readMem, hum, hGm]
        have h4 : u.readMem ⟨"rstd"⟩ r = s.readMem ⟨"rstd"⟩ r := by simp [BlockState.readMem, hum, hGm]
        rw [h1] at hdy; rw [h2] at hx; rw [h3] at hmn; rw [h4] at hrs
        have hsub : evalOpR R (.sub .real .nil (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.ref .nat [] "__r") (.constNat n)) (.programId 0))) .none) (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none)) u = some (Tile.scalar (some (s.readMem ⟨"x"⟩ (r * n + col.val) - s.readMem ⟨"mean"⟩ r))) := by
          conv_lhs => unfold evalOpR
          rw [hx, hmn]; rfl
        have hz : evalOpR R (.mul .real .nil (.sub .real .nil (.load .real (.region ⟨"x"⟩ (.add .nat .nil (.mul .nat .nil (.ref .nat [] "__r") (.constNat n)) (.programId 0))) .none) (.load .real (.region ⟨"mean"⟩ (.ref .nat [] "__r")) .none)) (.load .real (.region ⟨"rstd"⟩ (.ref .nat [] "__r")) .none)) u = some (Tile.scalar (some ((s.readMem ⟨"x"⟩ (r * n + col.val) - s.readMem ⟨"mean"⟩ r) * s.readMem ⟨"rstd"⟩ r))) := by
          conv_lhs => unfold evalOpR
          rw [hsub, hrs]; rfl
        conv_lhs => unfold evalOpR
        rw [hdy, hz]; rfl)
  obtain ⟨sDB, hSDB, hDBm, hDBp, hDBreg, hDBother⟩ :=
    run_sumLoop R "__db" "__r" m _ (fun r => s.readMem ⟨"dy"⟩ (r * n + col.val)) (by decide) sDW
      (fun r u hum hup _ hur => by
        have hr : evalOpR R (.ref .nat [] "__r") u = some (Tile.scalar r) := by
          conv_lhs => unfold evalOpR
          exact hur
        have hcn : evalOpR R (.constNat n) u = some (Tile.scalar n) := by unfold evalOpR; rfl
        have hmul : evalOpR R (.mul .nat .nil (.ref .nat [] "__r") (.constNat n)) u = some (Tile.scalar (r * n)) := by
          conv_lhs => unfold evalOpR
          rw [hr, hcn]; rfl
        have hp : evalOpR R (.programId 0) u = some (Tile.scalar col.val) := by
          conv_lhs => unfold evalOpR
          simp [hup, hDWp, hGp, col]
        have hoff : evalOpR R (.add .nat .nil (.mul .nat .nil (.ref .nat [] "__r") (.constNat n)) (.programId 0)) u = some (Tile.scalar (r * n + col.val)) := by
          conv_lhs => unfold evalOpR
          rw [hmul, hp]; rfl
        have hdy := evalOpR_load_real R ⟨"dy"⟩ _ u _ hoff
        have h1 : u.readMem ⟨"dy"⟩ (r * n + col.val) = s.readMem ⟨"dy"⟩ (r * n + col.val) := by simp [BlockState.readMem, hum, hDWm, hGm]
        rwa [h1] at hdy)
  have hwgEq : (∑ r : Fin m, s.readMem ⟨"dy"⟩ (r.val * n + col.val) *
      ((s.readMem ⟨"x"⟩ (r.val * n + col.val) - s.readMem ⟨"mean"⟩ r.val) * s.readMem ⟨"rstd"⟩ r.val)) =
      weightGrad xMat dyMat col := by
    unfold weightGrad normalized center
    apply Finset.sum_congr rfl; intro r _
    rw [(hStats r).1, (hStats r).2]
  have hdwRef : sDB.regs .real [] "__dw" = some (Tile.scalar (some (weightGrad xMat dyMat col))) := by
    rw [hDBother .real [] "__dw" (by decide) (by decide), hDWreg, hwgEq]
  have hdbRef : sDB.regs .real [] "__db" = some (Tile.scalar (some (biasGrad dyMat col))) := hDBreg
  have hpDB : evalOpR R (.programId 0) sDB = some (Tile.scalar col.val) := by
    conv_lhs => unfold evalOpR
    simp [hDBp, hDWp, hGp, col]
  have hdwVal : evalOpR R (if withRound then roundVia .fp32 (.ref .real [] "__dw") else .ref .real [] "__dw") sDB =
      some (Tile.scalar (some (if withRound then R.round .fp32 (weightGrad xMat dyMat col) else weightGrad xMat dyMat col))) := by
    have hraw : evalOpR R (.ref .real [] "__dw") sDB = some (Tile.scalar (some (weightGrad xMat dyMat col))) := by
      conv_lhs => unfold evalOpR
      exact hdwRef
    by_cases hwr : withRound = Bool.true
    · simp only [hwr]; exact evalOpR_roundVia R .fp32 _ sDB _ hraw
    · simp only [hwr, ↓reduceIte]; exact hraw
  have hstDW := stepStmtR_store_real R ⟨"dwOut"⟩ (.programId 0) _ sDB col.val _ hpDB hdwVal
  let sW := sDB.writeMemTyped .real ⟨"dwOut"⟩ col.val (some (if withRound then R.round .fp32 (weightGrad xMat dyMat col) else weightGrad xMat dyMat col))
  have hMemDB : sDB.mem = s.mem := hDBm.trans (hDWm.trans hGm)
  by_cases hbi : hasBias = Bool.true
  · subst hbi
    have hpW : evalOpR R (.programId 0) sW = some (Tile.scalar col.val) := by
      conv_lhs => unfold evalOpR
      simp [sW, BlockState.writeMemTyped, hDBp, hDWp, hGp, col]
    have hdbVal : evalOpR R (if withRound then roundVia .fp32 (.ref .real [] "__db") else .ref .real [] "__db") sW =
        some (Tile.scalar (some (if withRound then R.round .fp32 (biasGrad dyMat col) else biasGrad dyMat col))) := by
      have hraw : evalOpR R (.ref .real [] "__db") sW = some (Tile.scalar (some (biasGrad dyMat col))) := by
        conv_lhs => unfold evalOpR
        exact hdbRef
      by_cases hwr : withRound = Bool.true
      · simp only [hwr]; exact evalOpR_roundVia R .fp32 _ sW _ hraw
      · simp only [hwr, ↓reduceIte]; exact hraw
    have hstDB := stepStmtR_store_real R ⟨"dbOut"⟩ (.programId 0) _ sW col.val _ hpW hdbVal
    let sB := sW.writeMemTyped .real ⟨"dbOut"⟩ col.val (some (if withRound then R.round .fp32 (biasGrad dyMat col) else biasGrad dyMat col))
    refine ⟨sB, ?_, ?_, ?_, ?_⟩
    · unfold execR lnBwdAffAlg
      dsimp only [rOff] at hSDW
      dsimp only [sB, sW] at hstDB ⊢
      simp only [stepStmtsR, stepStmtR, hCond, Tile.scalar, ↓reduceIte, bind, Option.bind]
      rw [stepStmtsR_append, stepStmtsR_append, stepStmtsR_append, stepStmtsR_append]
      simp only [stepStmtsR, hGuardRun, hSDW, hSDB, hstDW, hstDB, Option.bind, ↓reduceIte]
    · rw [writeMemTyped_real_miss sW ⟨"dbOut"⟩ ⟨"dwOut"⟩ col.val col.val _ (Or.inl (by decide))]
      exact writeMemTyped_real_hit sDB ⟨"dwOut"⟩ col.val _
    · intro _; exact writeMemTyped_real_hit sW ⟨"dbOut"⟩ col.val _
    · intro r o hnw hnb
      rw [writeMemTyped_real_miss sW ⟨"dbOut"⟩ r col.val o _ (by by_cases hr : r = ⟨"dbOut"⟩; exact Or.inr fun h => hnb ⟨rfl, hr, h⟩; exact Or.inl hr)]
      rw [writeMemTyped_real_miss sDB ⟨"dwOut"⟩ r col.val o _ (by by_cases hr : r = ⟨"dwOut"⟩; exact Or.inr fun h => hnw ⟨hr, h⟩; exact Or.inl hr)]
      rw [hMemDB]
  · have hbf : hasBias = Bool.false := by cases hasBias <;> simp_all
    subst hbf
    refine ⟨sW, ?_, ?_, (fun h => nomatch h), ?_⟩
    · unfold execR lnBwdAffAlg
      dsimp only [rOff] at hSDW
      dsimp only [sW]
      simp only [stepStmtsR, stepStmtR, hCond, Tile.scalar, Bool.false_eq_true, ↓reduceIte, bind, Option.bind]
      rw [stepStmtsR_append, stepStmtsR_append, stepStmtsR_append, stepStmtsR_append]
      simp only [stepStmtsR, hGuardRun, hSDW, hSDB, hstDW, Option.bind, List.append_nil]
    · exact writeMemTyped_real_hit sDB ⟨"dwOut"⟩ col.val _
    · intro r o hnw _
      rw [writeMemTyped_real_miss sDB ⟨"dwOut"⟩ r col.val o _ (by by_cases hr : r = ⟨"dwOut"⟩; exact Or.inr fun h => hnw ⟨hr, h⟩; exact Or.inl hr)]
      rw [hMemDB]

private theorem lnBwdAffAlg_execR_fail (R : RoundingModel) (m n : Nat) (hasBias withRound : Bool)
    (s : BlockState) (hFail : ¬ (s.pids 0 < n ∧ allRowStatsMatch m n s)) :
    execR R (lnBwdAffAlg m n hasBias withRound) s = none := by
  by_cases hcol : s.pids 0 < n
  · have hNotStats : ¬ allRowStatsMatch m n s := fun hs => hFail ⟨hcol, hs⟩
    have hCond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat n)) s = some (Tile.scalar Bool.true) := by

      rw [evalOpR_pid0_lt, decide_eq_true hcol]
    have hGuardFail : stepStmtR R (guardAllRowStats m n) s = none := by
      rcases stepForLoopAuxR_guardAllRowStats R m n s 0 (Nat.zero_le m) s rfl rfl with
        ⟨_, hall⟩ | ⟨hnone, _⟩
      · exact absurd (fun r => hall r (Nat.zero_le _)) hNotStats
      · simpa [guardAllRowStats, stepStmtR] using hnone
    unfold execR lnBwdAffAlg
    simp only [stepStmtsR, stepStmtR, hCond, Tile.scalar, ↓reduceIte, bind, Option.bind]
    rw [stepStmtsR_append, stepStmtsR_append, stepStmtsR_append, stepStmtsR_append]
    simp only [stepStmtsR, hGuardFail, Option.bind]
  · have hCond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat n)) s = some (Tile.scalar Bool.false) := by
      rw [evalOpR_pid0_lt, decide_eq_false hcol]
    unfold execR lnBwdAffAlg
    simp only [stepStmtsR, stepStmtR, hCond, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
      stepStmtR_failStmt, bind, Option.bind]

def tritonLayerNormBwdAffProjection : Projection tritonLayerNormBwdAffFrontend where
  lower p := if 0 < p.m ∧ p.m ≤ p.chunks * p.tile then some (lnBwdAffAlg p.m p.n p.hasBias Bool.false) else none
  ports := by
    intro p k hlow
    by_cases hok : 0 < p.m ∧ p.m ≤ p.chunks * p.tile
    · simp only [hok, and_self, ↓reduceIte, Option.some.injEq] at hlow; subst hlow; exact ⟨rfl, rfl⟩
    · simp only [hok, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    by_cases hok : 0 < p.m ∧ p.m ≤ p.chunks * p.tile
    · simp only [hok, and_self, ↓reduceIte, Option.some.injEq] at hlow
      subst hlow
      rcases hok with ⟨hm0, hcov⟩
      by_cases hgood : s.pids 0 < p.n ∧ allRowStatsMatch p.m p.n s
      · rcases hgood with ⟨hcol, hStats⟩
        obtain ⟨F1, hExec1, hDW1, hDB1, hFr1⟩ :=
          lnBwdAffAlg_execR_ok R p.m p.n p.hasBias Bool.false s hcol hStats
        let xMat : Fin p.m → Row p.n := fun r j => s.readMem ⟨"x"⟩ (r.val * p.n + j.val)
        let dyMat : Fin p.m → Row p.n := fun r j => s.readMem ⟨"dy"⟩ (r.val * p.n + j.val)
        obtain ⟨u, hTriExec, hTriDW, hTriDB⟩ :=
          LayerNorm.AffineExec.backward_affine_exec hcov p.hasBias s xMat dyMat ⟨s.pids 0, hcol⟩ rfl
            (fun _ _ => rfl) (fun _ _ => rfl) (fun r => (hStats r).1) (fun r => (hStats r).2)
        have hSrc : tritonLayerNormBwdAffFrontend.run p R s = some (projectLNBwdAffTriton p.hasBias s u) := by
          dsimp only [tritonLayerNormBwdAffFrontend]
          simp only [hm0, hcov, hcol, hStats, and_self, ↓reduceIte, hTriExec]
        rw [hExec1, hSrc]
        simp only [Option.map_some, Option.some.injEq]
        funext r o
        unfold projectLNBwdAffTriton
        by_cases hdw : r = ⟨"dwOut"⟩ ∧ o = s.pids 0
        · rcases hdw with ⟨rfl, rfl⟩
          simp only [and_self, ↓reduceIte, hDW1, hTriDW]; rfl
        · by_cases hdb : p.hasBias = Bool.true ∧ r = ⟨"dbOut"⟩ ∧ o = s.pids 0
          · rcases hdb with ⟨hbi, rfl, rfl⟩
            simp only [hdw, hbi, and_self, ↓reduceIte, hDB1 hbi, hTriDB]; rfl
          · simp only [hdw, hdb, ↓reduceIte]
            exact hFr1 r o hdw hdb
      · rw [lnBwdAffAlg_execR_fail R p.m p.n p.hasBias Bool.false s hgood]
        dsimp only [tritonLayerNormBwdAffFrontend]
        have hneg : ¬ (0 < p.m ∧ p.m ≤ p.chunks * p.tile ∧ s.pids 0 < p.n ∧ allRowStatsMatch p.m p.n s) :=
          fun ⟨_, _, h1, h2⟩ => hgood ⟨h1, h2⟩
        simp [hneg]
    · simp only [hok, ↓reduceIte] at hlow; cases hlow

/-! ### TileLang LayerNorm backward-affine frontend (AST-driven via `LayerNorm.Tile.execTileLangCta`) -/

def parseLNBwdAffDims (p : Program) : Option (Nat × Nat × Bool) :=
  if p.mode == .tileLang && p.fastMath == some Bool.false && p.accepted then
    match p.definition with
    | .direct ⟨_, [.required `DY, .required `X, .required `Mean, .required `Rstd, .required `DB],
        [ .annotate `DY (.list [.integer m, .integer n]) (.ident `T.float32),
          .annotate `X (.list [.integer m1, .integer n1]) (.ident `T.float32),
          .annotate `Mean (.list [.integer m2]) (.ident `T.float32),
          .annotate `Rstd (.list [.integer m3]) (.ident `T.float32),
          .annotate `DB (.list [.integer n2]) (.ident `T.float32),
          .assign (.variable `DW) (.call `T.empty [.pos (.list [.integer n3]), .pos (.ident `T.float32)]),
          .kernel [.pos (.integer n4), .keyword `threads (.integer 128)] [`col] _,
          .ret (.ident `DW) ]⟩ =>
      if m == m1 && m == m2 && m == m3 && n == n1 && n == n2 && n == n3 && n == n4 &&
          0 < m && m < 2 ^ 31 && n ≤ 2 ^ 31 then some (m, n, Bool.true) else none
    | .direct ⟨_, [.required `DY, .required `X, .required `Mean, .required `Rstd],
        [ .annotate `DY (.list [.integer m, .integer n]) (.ident `T.float32),
          .annotate `X (.list [.integer m1, .integer n1]) (.ident `T.float32),
          .annotate `Mean (.list [.integer m2]) (.ident `T.float32),
          .annotate `Rstd (.list [.integer m3]) (.ident `T.float32),
          .assign (.variable `DW) (.call `T.empty [.pos (.list [.integer n3]), .pos (.ident `T.float32)]),
          .kernel [.pos (.integer n4), .keyword `threads (.integer 128)] [`col] _,
          .ret (.ident `DW) ]⟩ =>
      if m == m1 && m == m2 && m == m3 && n == n1 && n == n3 && n == n4 &&
          0 < m && m < 2 ^ 31 && n ≤ 2 ^ 31 then some (m, n, Bool.false) else none
    | _ => none
  else none

theorem parseLNBwdAffDims_backwardAffineKernel {m n : Nat} (hm0 : 0 < m) (hm : m < 2 ^ 31)
    (hn : n ≤ 2 ^ 31) (hasBias : Bool) :
    parseLNBwdAffDims (LayerNorm.Tile.backwardAffineKernel m n hasBias) = some (m, n, hasBias) := by
  unfold parseLNBwdAffDims
  rw [LayerNorm.Tile.backwardAffineKernel_fastMath, LayerNorm.Tile.backwardAffineKernel_accepted]
  have hmode : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  have hfm : (some Bool.false == some Bool.false) = Bool.true := by decide
  cases hasBias
  · dsimp only [LayerNorm.Tile.backwardAffineKernel, LayerNorm.Tile.backwardAffineNoBiasTemplate]
    simp only [hmode, hfm, beq_self_eq_true, Bool.false_eq_true, decide_eq_true hm0, decide_eq_true hm, decide_eq_true hn,
      Bool.and_self, ↓reduceIte]
  · dsimp only [LayerNorm.Tile.backwardAffineKernel, LayerNorm.Tile.backwardAffineBiasTemplate]
    simp only [hmode, hfm, beq_self_eq_true, Bool.false_eq_true, decide_eq_true hm0, decide_eq_true hm, decide_eq_true hn,
      Bool.and_self, ↓reduceIte]

def lnBwdAffDistInit (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 ∧ a.region = ⟨(`X).toString⟩ then .of .fp32 (some (s.readMem ⟨"x"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`DY).toString⟩ then .of .fp32 (some (s.readMem ⟨"dy"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`Mean).toString⟩ then .of .fp32 (some (s.readMem ⟨"mean"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`Rstd).toString⟩ then .of .fp32 (some (s.readMem ⟨"rstd"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`DW).toString⟩ then .of .fp32 (some (s.readMem ⟨"dwOut"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`DB).toString⟩ then .of .fp32 (some (s.readMem ⟨"dbOut"⟩ a.offset))
      else .of .fp32 (some 0) }

def projectLNBwdAffTileLang (hasBias : Bool) (s : BlockState) (σ : DistState) : BlockState :=
  let col := s.pids 0
  { s with
    mem := fun r o =>
      if r = ⟨"dwOut"⟩ ∧ o = col then
        MemCell.of .real (readFloat .fp32 (σ.cell (LayerNorm.Tile.addr `DW col)))
      else if hasBias ∧ r = ⟨"dbOut"⟩ ∧ o = col then
        MemCell.of .real (readFloat .fp32 (σ.cell (LayerNorm.Tile.addr `DB col)))
      else s.mem r o }

def tilelangLayerNormBwdAffFrontend : FrontendSemantics Program where
  inputs _ := [⟨"dy"⟩, ⟨"x"⟩, ⟨"mean"⟩, ⟨"rstd"⟩]
  outputs p :=
    match parseLNBwdAffDims p with
    | some (_, _, Bool.true) => [⟨"dwOut"⟩, ⟨"dbOut"⟩]
    | _ => [⟨"dwOut"⟩]
  run p R s :=
    open Classical in
    match parseLNBwdAffDims p with
    | some (m, n, hasBias) =>
      if s.pids 0 < n ∧ allRowStatsMatch m n s then
        match LayerNorm.Tile.execTileLangCta R p ⟨0, [s.pids 0]⟩ (lnBwdAffDistInit s) with
        | .ok σ' => some (projectLNBwdAffTileLang hasBias s σ')
        | .error _ => none
      else none
    | none => none

def tilelangLayerNormBwdAffProjection : Projection tilelangLayerNormBwdAffFrontend where
  lower p :=
    match parseLNBwdAffDims p with
    | some (m, n, hasBias) =>
      open Classical in
      if p.definition = (LayerNorm.Tile.backwardAffineKernel m n hasBias).definition then
        some (lnBwdAffAlg m n hasBias Bool.true)
      else none
    | none => none
  ports := by
    intro p k hlow
    cases hparse : parseLNBwdAffDims p with
    | none => simp [hparse] at hlow
    | some dims =>
      rcases dims with ⟨m, n, hasBias⟩
      simp only [hparse] at hlow
      by_cases hdef : p.definition = (LayerNorm.Tile.backwardAffineKernel m n hasBias).definition
      · simp only [hdef, ↓reduceIte, Option.some.injEq] at hlow
        subst hlow
        refine ⟨rfl, ?_⟩
        dsimp only [tilelangLayerNormBwdAffFrontend, lnBwdAffAlg]
        rw [hparse]
        cases hasBias <;> rfl
      · simp only [hdef, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    cases hparse : parseLNBwdAffDims p with
    | none => simp [hparse] at hlow
    | some dims =>
      rcases dims with ⟨m, n, hasBias⟩
      simp only [hparse] at hlow
      by_cases hdef : p.definition = (LayerNorm.Tile.backwardAffineKernel m n hasBias).definition
      · simp only [hdef, ↓reduceIte, Option.some.injEq] at hlow
        subst hlow
        have hbounds : p.mode = .tileLang ∧ p.accepted = Bool.true ∧ 0 < m ∧ m < 2 ^ 31 ∧ n ≤ 2 ^ 31 := by
          unfold parseLNBwdAffDims at hparse
          by_cases hhead : (p.mode == .tileLang && p.fastMath == some Bool.false && p.accepted) = Bool.true
          · simp only [hhead, ↓reduceIte] at hparse
            rcases Bool.and_eq_true_iff.mp hhead with ⟨hhead', hacc⟩
            rcases Bool.and_eq_true_iff.mp hhead' with ⟨hmode, _⟩
            have hmodeEq : p.mode = .tileLang := by
              cases hpm : p.mode with
              | tileLang => rfl
              | tileScale => rw [hpm] at hmode; exact absurd hmode (by decide)
            split at hparse
            · split at hparse
              · rename_i hc
                simp only [Option.some.injEq, Prod.mk.injEq] at hparse
                rcases hparse with ⟨rfl, rfl, _⟩
                simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
                exact ⟨hmodeEq, hacc, hc.1.1.2, hc.1.2, hc.2⟩
              · cases hparse
            · split at hparse
              · rename_i hc
                simp only [Option.some.injEq, Prod.mk.injEq] at hparse
                rcases hparse with ⟨rfl, rfl, _⟩
                simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
                exact ⟨hmodeEq, hacc, hc.1.1.2, hc.1.2, hc.2⟩
              · cases hparse
            · cases hparse
          · simp only [hhead, ↓reduceIte] at hparse; cases hparse
        rcases hbounds with ⟨hmode, hacc, hm0, hm, hn⟩
        have hExecEq : ∀ cta σ, LayerNorm.Tile.execTileLangCta R p cta σ =
            LayerNorm.Tile.execTileLangCta R (LayerNorm.Tile.backwardAffineKernel m n hasBias) cta σ := by
          intro cta σ
          exact execTileLangCta_congr R p (LayerNorm.Tile.backwardAffineKernel m n hasBias) cta σ
            (hmode.trans (by cases hasBias <;> rfl))
            (hacc.trans (LayerNorm.Tile.backwardAffineKernel_accepted m n hasBias).symm)
            hdef
        by_cases hgood : s.pids 0 < n ∧ allRowStatsMatch m n s
        · rcases hgood with ⟨hcol, hStats⟩
          obtain ⟨F1, hExec1, hDW1, hDB1, hFr1⟩ :=
            lnBwdAffAlg_execR_ok R m n hasBias Bool.true s hcol hStats
          let col : Fin n := ⟨s.pids 0, hcol⟩
          let xMat : Fin m → Row n := fun r j => s.readMem ⟨"x"⟩ (r.val * n + j.val)
          let dyMat : Fin m → Row n := fun r j => s.readMem ⟨"dy"⟩ (r.val * n + j.val)
          have h1 : (`DY).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h2 : (`Mean).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h3 : (`Mean).toString ≠ (`DY).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h4 : (`Rstd).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h5 : (`Rstd).toString ≠ (`DY).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          have h6 : (`Rstd).toString ≠ (`Mean).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
          obtain ⟨σFinal, hTileRun, _, hTDW, hTDB, _⟩ :=
            LayerNorm.Tile.backwardAffine_cta R m n hm0 hm hn hasBias (lnBwdAffDistInit s) (by change 0 < 1; omega)
              xMat dyMat col
              (fun r => by simp [lnBwdAffDistInit, LayerNorm.Tile.addr, xMat])
              (fun r => by simp [lnBwdAffDistInit, LayerNorm.Tile.addr, h1, dyMat])
              (fun r => by simp [lnBwdAffDistInit, LayerNorm.Tile.addr, h2, h3]; exact congrArg (fun v => MemCell.of .fp32 (some v)) (hStats r).1)
              (fun r => by simp [lnBwdAffDistInit, LayerNorm.Tile.addr, h4, h5, h6]; exact congrArg (fun v => MemCell.of .fp32 (some v)) (hStats r).2)
          have hSrc : tilelangLayerNormBwdAffFrontend.run p R s =
              some (projectLNBwdAffTileLang hasBias s σFinal) := by
            dsimp only [tilelangLayerNormBwdAffFrontend]
            rw [hparse]; dsimp only
            simp only [hcol, hStats, and_self, ↓reduceIte]; rw [hExecEq, hTileRun]
          rw [hExec1, hSrc]
          simp only [Option.map_some, Option.some.injEq]
          funext r o
          unfold projectLNBwdAffTileLang
          by_cases hdw : r = ⟨"dwOut"⟩ ∧ o = s.pids 0
          · rcases hdw with ⟨rfl, rfl⟩
            simp only [and_self, ↓reduceIte, hDW1]
            change MemCell.real _ = MemCell.of .real (readFloat .fp32 (σFinal.cell (LayerNorm.Tile.addr `DW col.val)))
            rw [hTDW, storeCell_readFloat]; rfl
          · by_cases hdb : hasBias = Bool.true ∧ r = ⟨"dbOut"⟩ ∧ o = s.pids 0
            · rcases hdb with ⟨hbi, rfl, rfl⟩
              simp only [hdw, hbi, and_self, ↓reduceIte, hDB1 hbi]
              change MemCell.real _ = MemCell.of .real (readFloat .fp32 (σFinal.cell (LayerNorm.Tile.addr `DB col.val)))
              rw [hTDB hbi, storeCell_readFloat]; rfl
            · simp only [hdw, hdb, ↓reduceIte]
              exact hFr1 r o hdw hdb
        · rw [lnBwdAffAlg_execR_fail R m n hasBias Bool.true s hgood]
          dsimp only [tilelangLayerNormBwdAffFrontend]
          rw [hparse]; dsimp only; simp [hgood]
      · simp only [hdef, ↓reduceIte] at hlow; cases hlow

/-- **Headline Theorem 2c (LayerNorm BackwardAffine, Frozen V2.1 `CrossFrontendEquiv`, with & without bias):**
Landed Triton `Source._backward_affine` and landed TileLang `LayerNorm.Tile.backwardAffineKernel`
(`#202`) are cross-frontend equivalent (`original ≡[.triv] candidate`) through the shared base
for both `hasBias = Bool.false` and `hasBias = Bool.true`, for every `0 < m < 2^31`,
`m ≤ chunks * tile`, `n ≤ 2^31`, and every `BlockState`. -/
theorem layernorm_backwardAffine_crossFrontend_equiv
    {m n tile chunks : Nat} (hm0 : 0 < m) (hm : m < 2 ^ 31) (hcov : m ≤ chunks * tile)
    (hn : n ≤ 2 ^ 31) (hasBias : Bool) (s : BlockState)
    (hcol : s.pids 0 < n) (hStats : allRowStatsMatch m n s) :
    CrossFrontendEquiv tritonLayerNormBwdAffProjection tilelangLayerNormBwdAffProjection
      ⟨m, n, tile, chunks, hasBias⟩ (LayerNorm.Tile.backwardAffineKernel m n hasBias) .triv s := by
  have hL : tritonLayerNormBwdAffProjection.lower ⟨m, n, tile, chunks, hasBias⟩ =
      some (lnBwdAffAlg m n hasBias Bool.false) := by
    change (if 0 < m ∧ m ≤ chunks * tile then some (lnBwdAffAlg m n hasBias Bool.false) else none) = _
    simp [hm0, hcov]
  have hR : tilelangLayerNormBwdAffProjection.lower (LayerNorm.Tile.backwardAffineKernel m n hasBias) =
      some (lnBwdAffAlg m n hasBias Bool.true) := by
    change (match parseLNBwdAffDims (LayerNorm.Tile.backwardAffineKernel m n hasBias) with
      | some (m', n', hb') =>
        open Classical in
        if (LayerNorm.Tile.backwardAffineKernel m n hasBias).definition =
            (LayerNorm.Tile.backwardAffineKernel m' n' hb').definition then
          some (lnBwdAffAlg m' n' hb' Bool.true) else none
      | none => none) = _
    rw [parseLNBwdAffDims_backwardAffineKernel hm0 hm hn hasBias]; simp
  have hOut : tritonLayerNormBwdAffFrontend.outputs ⟨m, n, tile, chunks, hasBias⟩ =
      tilelangLayerNormBwdAffFrontend.outputs (LayerNorm.Tile.backwardAffineKernel m n hasBias) := by
    dsimp only [tritonLayerNormBwdAffFrontend, tilelangLayerNormBwdAffFrontend]
    rw [parseLNBwdAffDims_backwardAffineKernel hm0 hm hn hasBias]
    cases hasBias <;> rfl
  obtain ⟨F1, hE1, hDW1, hDB1, hFr1⟩ := lnBwdAffAlg_execR_ok .triv m n hasBias Bool.false s hcol hStats
  obtain ⟨F2, hE2, hDW2, hDB2, hFr2⟩ := lnBwdAffAlg_execR_ok .triv m n hasBias Bool.true s hcol hStats
  refine crossFrontendEquiv_of_execR_agree
    tritonLayerNormBwdAffProjection tilelangLayerNormBwdAffProjection
    ⟨m, n, tile, chunks, hasBias⟩ (LayerNorm.Tile.backwardAffineKernel m n hasBias) .triv s
    hL hR rfl hOut hE1 hE2 ?_
  intro idx o
  cases hasBias
  · fin_cases idx
    change F1.mem ⟨"dwOut"⟩ o = F2.mem ⟨"dwOut"⟩ o
    by_cases hdw : o = s.pids 0
    · subst hdw; rw [hDW1, hDW2]; rfl
    · rw [hFr1 ⟨"dwOut"⟩ o (fun h => hdw h.2) (fun h => absurd h.1 (by decide)),
          hFr2 ⟨"dwOut"⟩ o (fun h => hdw h.2) (fun h => absurd h.1 (by decide))]
  · fin_cases idx
    · change F1.mem ⟨"dwOut"⟩ o = F2.mem ⟨"dwOut"⟩ o
      by_cases hdw : o = s.pids 0
      · subst hdw; rw [hDW1, hDW2]; rfl
      · rw [hFr1 ⟨"dwOut"⟩ o (fun h => hdw h.2) (fun h => absurd h.2.1 (by decide)),
            hFr2 ⟨"dwOut"⟩ o (fun h => hdw h.2) (fun h => absurd h.2.1 (by decide))]
    · change F1.mem ⟨"dbOut"⟩ o = F2.mem ⟨"dbOut"⟩ o
      by_cases hdb : o = s.pids 0
      · subst hdb; rw [hDB1 rfl, hDB2 rfl]; rfl
      · rw [hFr1 ⟨"dbOut"⟩ o (fun h => absurd h.1 (by decide)) (fun h => hdb h.2.2),
            hFr2 ⟨"dbOut"⟩ o (fun h => absurd h.1 (by decide)) (fun h => hdb h.2.2)]

/-- **Discriminating Universal (`∀ P₂`) Negative Control 2b (LayerNorm BackwardAffine):**
Running the bias-free TileLang `backwardAffineKernel m n Bool.false` (which leaves `dbOut` untouched)
against biased Triton `Source._backward_affine ... Bool.true` via live `execTileLangCta`
refutes frozen V2.1 `CrossFrontendEquiv` for EVERY `Projection P₂` whenever
`s.mem ⟨"dbOut"⟩ col ≠ MemCell.real (biasGrad dyMat col)`. -/
theorem neg_layernorm_backwardAffine_nobias_vs_bias_not_crossFrontend
    {m n tile chunks : Nat} (hm0 : 0 < m) (hm : m < 2 ^ 31) (hcov : m ≤ chunks * tile)
    (hn : n ≤ 2 ^ 31) (s : BlockState)
    (hcol : s.pids 0 < n) (hStats : allRowStatsMatch m n s)
    (hDbDiff : s.mem ⟨"dbOut"⟩ (s.pids 0) ≠
      MemCell.real (biasGrad (fun (r : Fin m) (j : Fin n) => s.readMem ⟨"dy"⟩ (r.val * n + j.val)) ⟨s.pids 0, hcol⟩)) :
    ∀ P₂ : Projection tilelangLayerNormBwdAffFrontend,
      ¬ CrossFrontendEquiv tritonLayerNormBwdAffProjection P₂
          ⟨m, n, tile, chunks, Bool.true⟩ (LayerNorm.Tile.backwardAffineKernel m n Bool.false) .triv s := by
  have hL : tritonLayerNormBwdAffProjection.lower ⟨m, n, tile, chunks, Bool.true⟩ =
      some (lnBwdAffAlg m n Bool.true Bool.false) := by
    change (if 0 < m ∧ m ≤ chunks * tile then some (lnBwdAffAlg m n Bool.true Bool.false) else none) = _
    simp [hm0, hcov]
  let col : Fin n := ⟨s.pids 0, hcol⟩
  let xMat : Fin m → Row n := fun r j => s.readMem ⟨"x"⟩ (r.val * n + j.val)
  let dyMat : Fin m → Row n := fun r j => s.readMem ⟨"dy"⟩ (r.val * n + j.val)
  obtain ⟨F1, hExecT, _, hDB1, _⟩ :=
    lnBwdAffAlg_execR_ok .triv m n Bool.true Bool.false s hcol hStats
  have h1 : (`DY).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  have h2 : (`Mean).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  have h3 : (`Mean).toString ≠ (`DY).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  have h4 : (`Rstd).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  have h5 : (`Rstd).toString ≠ (`DY).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  have h6 : (`Rstd).toString ≠ (`Mean).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  obtain ⟨σFinal, hTileRun, _, _, _, _⟩ :=
    LayerNorm.Tile.backwardAffine_cta .triv m n hm0 hm hn Bool.false (lnBwdAffDistInit s) (by change 0 < 1; omega)
      xMat dyMat col
      (fun r => by simp [lnBwdAffDistInit, LayerNorm.Tile.addr, xMat])
      (fun r => by simp [lnBwdAffDistInit, LayerNorm.Tile.addr, h1, dyMat])
      (fun r => by simp [lnBwdAffDistInit, LayerNorm.Tile.addr, h2, h3]; exact congrArg (fun v => MemCell.of .fp32 (some v)) (hStats r).1)
      (fun r => by simp [lnBwdAffDistInit, LayerNorm.Tile.addr, h4, h5, h6]; exact congrArg (fun v => MemCell.of .fp32 (some v)) (hStats r).2)
  have hRightRun : tilelangLayerNormBwdAffFrontend.run (LayerNorm.Tile.backwardAffineKernel m n Bool.false) .triv s =
      some (projectLNBwdAffTileLang Bool.false s σFinal) := by
    dsimp only [tilelangLayerNormBwdAffFrontend]
    rw [parseLNBwdAffDims_backwardAffineKernel hm0 hm hn Bool.false]; dsimp only
    simp only [hcol, hStats, and_self, ↓reduceIte]; rw [hTileRun]
  refine not_crossFrontendEquiv_of_run_disagree
    tritonLayerNormBwdAffProjection ⟨m, n, tile, chunks, Bool.true⟩
    (LayerNorm.Tile.backwardAffineKernel m n Bool.false) .triv s
    hL hExecT hRightRun ⟨1, by simp [tritonLayerNormBwdAffFrontend]⟩ col.val ?_
  intro hcell
  change F1.mem ⟨"dbOut"⟩ col.val = (projectLNBwdAffTileLang Bool.false s σFinal).mem ⟨"dbOut"⟩ col.val at hcell
  have hLcell : F1.mem ⟨"dbOut"⟩ col.val = MemCell.real (biasGrad dyMat col) := by
    simpa [dyMat, col] using hDB1 rfl
  have hRcell : (projectLNBwdAffTileLang Bool.false s σFinal).mem ⟨"dbOut"⟩ col.val =
      s.mem ⟨"dbOut"⟩ col.val := by
    unfold projectLNBwdAffTileLang
    simp [show (⟨"dbOut"⟩ : RegionName) ≠ ⟨"dwOut"⟩ by decide]
  rw [hLcell, hRcell] at hcell
  exact hDbDiff hcell.symm

/-! ## Section 4: Axiom Cleanliness Audit -/

#axiomsClean tritonLayerNormFwdProjection
#axiomsClean tilelangLayerNormFwdProjection
#axiomsClean layernorm_forward_crossFrontend_equiv
#axiomsClean neg_layernorm_forward_nobias_vs_bias_not_crossFrontend
#axiomsClean tritonLayerNormBwdXProjection
#axiomsClean tilelangLayerNormBwdXProjection
#axiomsClean layernorm_backwardX_crossFrontend_equiv
#axiomsClean tritonLayerNormBwdAffProjection
#axiomsClean tilelangLayerNormBwdAffProjection
#axiomsClean layernorm_backwardAffine_crossFrontend_equiv
#axiomsClean neg_layernorm_backwardAffine_nobias_vs_bias_not_crossFrontend

end
end VeriTile.Bench.NanoGPT.Equiv.Batch1.LayerNorm
