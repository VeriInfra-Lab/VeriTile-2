import bench.nanogpt.equiv.Batch1.Common
import bench.nanogpt.linear.Spec
import bench.nanogpt.linear.triton.Kernels
import bench.nanogpt.linear.triton.Correct
import bench.nanogpt.linear.triton.Grid
import bench.nanogpt.linear.tilelang.Forward.Kernels
import bench.nanogpt.linear.tilelang.Forward.Correct
import bench.nanogpt.linear.tilelang.Backward.Kernels
import bench.nanogpt.linear.tilelang.Backward.Correspondence
import bench.nanogpt.linear.tilelang.Backward.Correct

/-! Frozen V2.1 `CrossFrontendEquiv` (`original ≡[R] candidate`, #222) for nanoGPT
**Linear** (Family 3 — BOTH Forward AND Backward):

1. **Linear Forward (`Y = X @ W^T` and `Y = X @ W^T + B`):**
   - Landed Triton `Linear.Triton.Kernel.forward` (`forward_correct` / `forward_grid`)
   - Landed TileLang `Linear.TileLang.Forward.forwardKernel` (`#204`, parametric in
     `d : Forward.LinearDType`, `numStages`, tile sizes `(blockM, blockN, blockK)`, grid sizes
     `(gridM, gridN, numKTiles)`, and `hasBias ∈ {false, true}`), compiled and executed
     directly from its quoted `Program` AST via `compileForwardProgram` /
     `runForwardProgramGrid` (ZERO tag dispatch).
2. **Linear Backward `dX = dY @ W` (`dxKernel`, `#205`):**
   - Landed Triton `Linear.Triton.Kernel.gradX` (`gradX_correct` / `gradX_grid`)
   - Landed TileLang `Linear.TileLang.Backward.dxKernel`, executed directly from its quoted
     `Program` AST via landed `Backward.runGemmProgramGrid`.
3. **Linear Backward `dW = dY^T @ X` (`dwKernel`, `#205`):**
   - Landed Triton `Linear.Triton.Kernel.gradW` (`gradW_correct` / `gradW_grid`)
   - Landed TileLang `Linear.TileLang.Backward.dwKernel`, executed directly via landed
     `Backward.runGemmProgramGrid`.
4. **Linear Backward `dB = ∑_r dY[r, ·]` (`dbKernel`, `#205`):**
   - Landed Triton `Linear.Triton.Kernel.gradB` (`gradB_correct` / `gradB_grid`)
   - Landed TileLang `Linear.TileLang.Backward.dbKernel`, executed directly via landed
     `Backward.runReduceProgramGrid`.

**Pipelining & claim boundary:**
- TileLang Linear pipelining (`T.Pipelined(..., num_stages=...)`) uses unsigned `#102`
  `VeriTile.TileLang.EraseGemm` / `LoopForm.erasePipelining` (NOT signed A5.8).
- Exact real-valued arithmetic (`RoundingModel.triv`) for cross-frontend equivalence;
  IEEE-754 floating-point rounding bounds are tracked separately (`#1677`–`#1691`).
- **Discriminating universal (`∀ P₂`) negative controls:**
  - `neg_linear_forward_untransposed_w_not_crossFrontend` (same-ports AST mutation
    `transpose_B = false` on `forwardKernel ... false`),
  - `neg_linear_bwd_dx_wrong_trans_not_crossFrontend` (landed `dxWrongTransKernel`),
  - `neg_linear_bwd_dw_no_trans_not_crossFrontend` (landed `dwNoTransKernel`),
  - `neg_linear_bwd_db_clear_true_not_crossFrontend` (landed `dbClearTrueKernel`). -/
namespace VeriTile.Bench.NanoGPT.Equiv.Batch1.Linear

open Lean VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.TileLang.Expr
open VeriTile.TileLang.EraseGemm VeriTile.TileLang.EraseGemm.GemmTileConfig
open VeriTile.Triton
open VeriTile.NanoGPT.Linear
open VeriTile.Bench.NanoGPT.Equiv.Batch1

open VeriTile.Bench.NanoGPT.Linear.TileLang

noncomputable section
set_option maxHeartbeats 2000000

/-! ## Section 0: Shared `AlgKernel` building blocks (`matDotAlg` & `colSumAlg`) -/

private theorem stepForLoopAuxR_self (R : RoundingModel) (v : RegName) (k : Nat)
    (body : List Stmt) (s : BlockState) :
    stepForLoopAuxR R v k k body s = some s := by
  unfold stepForLoopAuxR; simp

private theorem stepStmtsR_append (R : RoundingModel) (l₁ l₂ : List Stmt) (s : BlockState) :
    stepStmtsR R (l₁ ++ l₂) s = (stepStmtsR R l₁ s).bind (stepStmtsR R l₂) := by
  induction l₁ generalizing s with
  | nil => simp [stepStmtsR]
  | cons st rest ih =>
    simp only [List.cons_append, stepStmtsR]
    cases stepStmtR R st s with
    | none => rfl
    | some s' => exact ih s'

private theorem stepForLoopAuxR_lt (R : RoundingModel) (v : RegName) (k bound : Nat)
    (body : List Stmt) (s : BlockState) (hlt : k < bound) :
    stepForLoopAuxR R v k bound body s =
      (stepStmtsR R body (s.setReg v .nat [] (Tile.scalar k))).bind
        (stepForLoopAuxR R v (k + 1) bound body) := by
  conv_lhs => unfold stepForLoopAuxR
  simp only [hlt, ↓reduceIte]
  cases stepStmtsR R body (s.setReg v .nat [] (Tile.scalar k)) <;> rfl

private theorem evalOpR_assign_real (R : RoundingModel) (name : RegName) (e : Op .real [])
    (s : BlockState) (v : ℝ) (he : evalOpR R e s = some (Tile.scalar (some v))) :
    stepStmtR R (.assign .real [] name e) s = some (s.setReg name .real [] (Tile.scalar (some v))) := by
  unfold stepStmtR
  simp only [he, bind, Option.bind]

private def linAddrOp (rA : RegName) (sA : Nat) (rB : RegName) (sB : Nat) : Op .nat [] :=
  .add .nat .nil
    (.mul .nat .nil (.ref .nat [] rA) (.constNat sA))
    (.mul .nat .nil (.ref .nat [] rB) (.constNat sB))

private theorem evalOpR_linAddrOp (R : RoundingModel) (rA : RegName) (sA : Nat)
    (rB : RegName) (sB : Nat) (s : BlockState) (vA vB : Nat)
    (hA : s.regs .nat [] rA = some (Tile.scalar vA))
    (hB : s.regs .nat [] rB = some (Tile.scalar vB)) :
    evalOpR R (linAddrOp rA sA rB sB) s = some (Tile.scalar (vA * sA + vB * sB)) := by
  have ha : evalOpR R (.ref .nat [] rA) s = some (Tile.scalar vA) := by
    conv_lhs => unfold evalOpR
    exact hA
  have hca : evalOpR R (.constNat sA) s = some (Tile.scalar sA) := by unfold evalOpR; rfl
  have hm1 : evalOpR R (.mul .nat .nil (.ref .nat [] rA) (.constNat sA)) s =
      some (Tile.scalar (vA * sA)) := by
    conv_lhs => unfold evalOpR
    rw [ha, hca]; rfl
  have hb : evalOpR R (.ref .nat [] rB) s = some (Tile.scalar vB) := by
    conv_lhs => unfold evalOpR
    exact hB
  have hcb : evalOpR R (.constNat sB) s = some (Tile.scalar sB) := by unfold evalOpR; rfl
  have hm2 : evalOpR R (.mul .nat .nil (.ref .nat [] rB) (.constNat sB)) s =
      some (Tile.scalar (vB * sB)) := by
    conv_lhs => unfold evalOpR
    rw [hb, hcb]; rfl
  conv_lhs => unfold linAddrOp evalOpR
  rw [hm1, hm2]; rfl

/-- Generic 2D matrix dot-product `AlgKernel` covering Forward (nobias & bias), `dx`, and `dw`,
with optional rounding at output store (`outRound?`) and optional leading representability guards. -/
def matDotAlg (inRegs : List RegionName) (lhs rhs bias out : RegionName)
    (rows cols inner aRow aK bCol bK : Nat) (hasBias : Bool)
    (outRound? : Option FloatDType) (guards : List Stmt) : AlgKernel where
  inputs := inRegs
  outputs := [out]
  body := guards ++
    [ .forLoop "r" rows
        [ .forLoop "c" cols
            [ .assign .real [] "acc"
                (if hasBias then .load .real (.region bias (.ref .nat [] "c")) .none
                 else .const 0),
              .forLoop "k" inner
                [ .assign .real [] "acc"
                    (.add .real .nil
                      (.ref .real [] "acc")
                      (.mul .real .nil
                        (.load .real (.region lhs (linAddrOp "r" aRow "k" aK)) .none)
                        (.load .real (.region rhs (linAddrOp "c" bCol "k" bK)) .none))) ],
              .store .real []
                (.region out (linAddrOp "r" cols "c" 1))
                (match outRound? with
                 | none => .ref .real [] "acc"
                 | some df => roundVia df (.ref .real [] "acc"))
                .none ] ] ]

private theorem matDotKLoop_spec (R : RoundingModel) (lhs rhs : RegionName)
    (inner aRow aK bCol bK r c : Nat) (s0 : BlockState)
    (k : Nat) (hk : k ≤ inner) (acc : ℝ) (s : BlockState)
    (hr : s.regs .nat [] "r" = some (Tile.scalar r))
    (hc : s.regs .nat [] "c" = some (Tile.scalar c))
    (hacc : s.regs .real [] "acc" = some (Tile.scalar (some acc)))
    (hLhs : ∀ o, s.mem lhs o = s0.mem lhs o)
    (hRhs : ∀ o, s.mem rhs o = s0.mem rhs o) :
    ∃ F, stepForLoopAuxR R "k" k inner
      [ .assign .real [] "acc"
          (.add .real .nil
            (.ref .real [] "acc")
            (.mul .real .nil
              (.load .real (.region lhs (linAddrOp "r" aRow "k" aK)) .none)
              (.load .real (.region rhs (linAddrOp "c" bCol "k" bK)) .none))) ] s = some F ∧
      F.regs .nat [] "r" = some (Tile.scalar r) ∧
      F.regs .nat [] "c" = some (Tile.scalar c) ∧
      F.regs .real [] "acc" = some (Tile.scalar (some (acc +
        ∑ j : Fin inner, if k ≤ j.val then
          s0.readMem lhs (r * aRow + j.val * aK) * s0.readMem rhs (c * bCol + j.val * bK)
        else 0))) ∧
      F.mem = s.mem := by
  by_cases heq : k = inner
  · subst heq
    refine ⟨s, stepForLoopAuxR_self R "k" k _ s, hr, hc, ?_, rfl⟩
    have hz : (∑ j : Fin k, if k ≤ j.val then
        s0.readMem lhs (r * aRow + j.val * aK) * s0.readMem rhs (c * bCol + j.val * bK) else 0) = 0 :=
      Finset.sum_eq_zero fun j _ => if_neg (by omega)
    simpa [hz] using hacc
  · have hlt : k < inner := by omega
    let jk : Fin inner := ⟨k, hlt⟩
    let s1 := s.setReg "k" .nat [] (Tile.scalar k)
    have hs1r : s1.regs .nat [] "r" = some (Tile.scalar r) := by
      simp [s1, BlockState.setReg, show ("r" : RegName) ≠ "k" by decide, hr]
    have hs1c : s1.regs .nat [] "c" = some (Tile.scalar c) := by
      simp [s1, BlockState.setReg, show ("c" : RegName) ≠ "k" by decide, hc]
    have hs1k : s1.regs .nat [] "k" = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    have hs1acc : s1.regs .real [] "acc" = some (Tile.scalar (some acc)) := by
      simp [s1, BlockState.setReg, show ("acc" : RegName) ≠ "k" by decide, hacc]
    have hLhsOff := evalOpR_linAddrOp R "r" aRow "k" aK s1 r k hs1r hs1k
    have hRhsOff := evalOpR_linAddrOp R "c" bCol "k" bK s1 c k hs1c hs1k
    have hLhsVal : evalOpR R (.load .real (.region lhs (linAddrOp "r" aRow "k" aK)) .none) s1 =
        some (Tile.scalar (some (s0.readMem lhs (r * aRow + k * aK)))) := by
      have hl := evalOpR_load_real R lhs _ s1 _ hLhsOff
      have hm : s1.readMem lhs (r * aRow + k * aK) = s0.readMem lhs (r * aRow + k * aK) := by
        simp [BlockState.readMem, s1, BlockState.setReg, hLhs]
      rwa [hm] at hl
    have hRhsVal : evalOpR R (.load .real (.region rhs (linAddrOp "c" bCol "k" bK)) .none) s1 =
        some (Tile.scalar (some (s0.readMem rhs (c * bCol + k * bK)))) := by
      have hl := evalOpR_load_real R rhs _ s1 _ hRhsOff
      have hm : s1.readMem rhs (c * bCol + k * bK) = s0.readMem rhs (c * bCol + k * bK) := by
        simp [BlockState.readMem, s1, BlockState.setReg, hRhs]
      rwa [hm] at hl
    let term : ℝ := s0.readMem lhs (r * aRow + k * aK) * s0.readMem rhs (c * bCol + k * bK)
    have hProd : evalOpR R (.mul .real .nil
        (.load .real (.region lhs (linAddrOp "r" aRow "k" aK)) .none)
        (.load .real (.region rhs (linAddrOp "c" bCol "k" bK)) .none)) s1 =
        some (Tile.scalar (some term)) := by
      conv_lhs => unfold evalOpR
      rw [hLhsVal, hRhsVal]; rfl
    have hAccOp : evalOpR R (.ref .real [] "acc") s1 = some (Tile.scalar (some acc)) := by
      conv_lhs => unfold evalOpR
      exact hs1acc
    have hSumOp : evalOpR R (.add .real .nil (.ref .real [] "acc")
        (.mul .real .nil
          (.load .real (.region lhs (linAddrOp "r" aRow "k" aK)) .none)
          (.load .real (.region rhs (linAddrOp "c" bCol "k" bK)) .none))) s1 =
        some (Tile.scalar (some (acc + term))) := by
      conv_lhs => unfold evalOpR
      rw [hAccOp, hProd]; rfl
    let s2 := s1.setReg "acc" .real [] (Tile.scalar (some (acc + term)))
    have hstep := evalOpR_assign_real R "acc" _ s1 (acc + term) hSumOp
    have hs2r : s2.regs .nat [] "r" = some (Tile.scalar r) := by
      simp [s2, BlockState.setReg, show ("r" : RegName) ≠ "acc" by decide, hs1r]
    have hs2c : s2.regs .nat [] "c" = some (Tile.scalar c) := by
      simp [s2, BlockState.setReg, show ("c" : RegName) ≠ "acc" by decide, hs1c]
    have hs2acc : s2.regs .real [] "acc" = some (Tile.scalar (some (acc + term))) := by
      simp [s2, BlockState.setReg]
    obtain ⟨F, hRest, hFr, hFc, hFacc, hFmem⟩ :=
      matDotKLoop_spec R lhs rhs inner aRow aK bCol bK r c s0 (k + 1) (by omega) (acc + term) s2
        hs2r hs2c hs2acc hLhs hRhs
    refine ⟨F, ?_, hFr, hFc, ?_, hFmem⟩
    · rw [stepForLoopAuxR_lt R "k" k inner _ s hlt]
      dsimp only [s1] at hstep
      simp only [stepStmtsR, hstep, Option.bind]
      exact hRest
    · rw [hFacc]
      congr 1; congr 1; congr 1
      rw [add_assoc]; congr 1
      conv_rhs => rw [← Finset.add_sum_erase _ _ (Finset.mem_univ jk)]
      have hjk : (if k ≤ jk.val then
          s0.readMem lhs (r * aRow + jk.val * aK) * s0.readMem rhs (c * bCol + jk.val * bK) else 0) =
          term := by simp [jk, term]
      rw [hjk]; congr 1
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ jk)]
      have hz : (if k + 1 ≤ jk.val then
          s0.readMem lhs (r * aRow + jk.val * aK) * s0.readMem rhs (c * bCol + jk.val * bK) else 0) = 0 := by
        simp [jk]
      rw [hz, zero_add]
      apply Finset.sum_congr rfl
      intro j hj
      have hne : j.val ≠ k := fun h => (Finset.mem_erase.mp hj).1 (Fin.ext h)
      by_cases hkj : k ≤ j.val
      · simp [hkj, show k + 1 ≤ j.val by omega]
      · simp [hkj, show ¬ k + 1 ≤ j.val by omega]
termination_by inner - k

private theorem matDotColLoop_spec (R : RoundingModel) (lhs rhs bias out : RegionName)
    (cols inner aRow aK bCol bK r : Nat) (hasBias : Bool) (outRound? : Option FloatDType)
    (hOutLhs : out ≠ lhs) (hOutRhs : out ≠ rhs) (hOutBias : out ≠ bias)
    (s0 : BlockState) (k : Nat) (hk : k ≤ cols) (s : BlockState)
    (hr : s.regs .nat [] "r" = some (Tile.scalar r))
    (hLhs : ∀ o, s.mem lhs o = s0.mem lhs o)
    (hRhs : ∀ o, s.mem rhs o = s0.mem rhs o)
    (hBias : ∀ o, s.mem bias o = s0.mem bias o) :
    ∃ F, stepForLoopAuxR R "c" k cols
      [ .assign .real [] "acc"
          (if hasBias then .load .real (.region bias (.ref .nat [] "c")) .none
           else .const 0),
        .forLoop "k" inner
          [ .assign .real [] "acc"
              (.add .real .nil
                (.ref .real [] "acc")
                (.mul .real .nil
                  (.load .real (.region lhs (linAddrOp "r" aRow "k" aK)) .none)
                  (.load .real (.region rhs (linAddrOp "c" bCol "k" bK)) .none))) ],
        .store .real []
          (.region out (linAddrOp "r" cols "c" 1))
          (match outRound? with
           | none => .ref .real [] "acc"
           | some df => roundVia df (.ref .real [] "acc"))
          .none ] s = some F ∧
      F.regs .nat [] "r" = some (Tile.scalar r) ∧
      (∀ c, k ≤ c → c < cols →
        let rawVal := (∑ j : Fin inner,
            s0.readMem lhs (r * aRow + j.val * aK) * s0.readMem rhs (c * bCol + j.val * bK)) +
            if hasBias then s0.readMem bias c else 0
        F.mem out (r * cols + c) = MemCell.real
          (match outRound? with | none => rawVal | some df => R.round df rawVal)) ∧
      (∀ reg o, (reg ≠ out ∨ ∀ c, k ≤ c → c < cols → o ≠ r * cols + c) → F.mem reg o = s.mem reg o) := by
  by_cases heq : k = cols
  · subst heq
    exact ⟨s, stepForLoopAuxR_self R "c" k _ s, hr, fun _ h1 h2 => by omega, fun _ _ _ => rfl⟩
  · have hlt : k < cols := by omega
    let s1 := s.setReg "c" .nat [] (Tile.scalar k)
    have hs1r : s1.regs .nat [] "r" = some (Tile.scalar r) := by
      simp [s1, BlockState.setReg, show ("r" : RegName) ≠ "c" by decide, hr]
    have hs1c : s1.regs .nat [] "c" = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    let initAcc : ℝ := if hasBias then s0.readMem bias k else 0
    have hInitEval : evalOpR R
        (if hasBias then .load .real (.region bias (.ref .nat [] "c")) .none else .const 0) s1 =
        some (Tile.scalar (some initAcc)) := by
      by_cases hb : hasBias = Bool.true
      · simp only [hb, ↓reduceIte, initAcc]
        have hcOp : evalOpR R (.ref .nat [] "c") s1 = some (Tile.scalar k) := by
          conv_lhs => unfold evalOpR
          exact hs1c
        have hl := evalOpR_load_real R bias _ s1 k hcOp
        have hm : s1.readMem bias k = s0.readMem bias k := by
          simp [BlockState.readMem, s1, BlockState.setReg, hBias]
        rwa [hm] at hl
      · have hbf : hasBias = Bool.false := by cases hasBias <;> simp_all
        simp only [hbf, Bool.false_eq_true, ↓reduceIte, initAcc]
        unfold evalOpR; rfl
    let s2 := s1.setReg "acc" .real [] (Tile.scalar (some initAcc))
    have hstep1 := evalOpR_assign_real R "acc" _ s1 initAcc hInitEval
    have hs2r : s2.regs .nat [] "r" = some (Tile.scalar r) := by
      simp [s2, BlockState.setReg, show ("r" : RegName) ≠ "acc" by decide, hs1r]
    have hs2c : s2.regs .nat [] "c" = some (Tile.scalar k) := by
      simp [s2, BlockState.setReg, show ("c" : RegName) ≠ "acc" by decide, hs1c]
    have hs2acc : s2.regs .real [] "acc" = some (Tile.scalar (some initAcc)) := by
      simp [s2, BlockState.setReg]
    obtain ⟨s3, hKLoop, hs3r, hs3c, hs3acc, hs3mem⟩ :=
      matDotKLoop_spec R lhs rhs inner aRow aK bCol bK r k s0 0 (Nat.zero_le inner) initAcc s2
        hs2r hs2c hs2acc hLhs hRhs
    let rawVal : ℝ := (∑ j : Fin inner,
        s0.readMem lhs (r * aRow + j.val * aK) * s0.readMem rhs (k * bCol + j.val * bK)) +
        if hasBias then s0.readMem bias k else 0
    have hs3acc' : s3.regs .real [] "acc" = some (Tile.scalar (some rawVal)) := by
      rw [hs3acc]
      congr 1; congr 1; congr 1
      simp only [Nat.zero_le, ↓reduceIte, initAcc, rawVal, add_comm]
    have hOutOff : evalOpR R (linAddrOp "r" cols "c" 1) s3 = some (Tile.scalar (r * cols + k)) := by
      simpa [Nat.mul_one] using evalOpR_linAddrOp R "r" cols "c" 1 s3 r k hs3r hs3c
    let storedVal : ℝ := match outRound? with | none => rawVal | some df => R.round df rawVal
    have hOutVal : evalOpR R
        (match outRound? with | none => .ref .real [] "acc" | some df => roundVia df (.ref .real [] "acc")) s3 =
        some (Tile.scalar (some storedVal)) := by
      have href : evalOpR R (.ref .real [] "acc") s3 = some (Tile.scalar (some rawVal)) := by
        conv_lhs => unfold evalOpR
        exact hs3acc'
      cases outRound? with
      | none => exact href
      | some df => exact evalOpR_roundVia R df _ s3 rawVal href
    have hstep3 := stepStmtR_store_real R out _ _ s3 (r * cols + k) storedVal hOutOff hOutVal
    let s4 := s3.writeMemTyped .real out (r * cols + k) (some storedVal)
    obtain ⟨F, hRest, hFr, hFOut, hFFrame⟩ :=
      matDotColLoop_spec R lhs rhs bias out cols inner aRow aK bCol bK r hasBias outRound?
        hOutLhs hOutRhs hOutBias s0 (k + 1) (by omega) s4
        (by simpa [s4, BlockState.writeMemTyped] using hs3r)
        (fun o => (writeMemTyped_real_miss s3 out lhs (r * cols + k) o storedVal (Or.inl hOutLhs.symm)).trans
          (by rw [hs3mem]; exact hLhs o))
        (fun o => (writeMemTyped_real_miss s3 out rhs (r * cols + k) o storedVal (Or.inl hOutRhs.symm)).trans
          (by rw [hs3mem]; exact hRhs o))
        (fun o => (writeMemTyped_real_miss s3 out bias (r * cols + k) o storedVal (Or.inl hOutBias.symm)).trans
          (by rw [hs3mem]; exact hBias o))
    refine ⟨F, ?_, hFr, ?_, ?_⟩
    · rw [stepForLoopAuxR_lt R "c" k cols _ s hlt]
      dsimp only [s1, s2] at hstep1 hKLoop hstep3
      simp only [stepStmtsR, hstep1, stepStmtR, hKLoop, hstep3, Option.bind]
      exact hRest
    · intro c hkc hcc
      by_cases hck : c = k
      · subst hck
        rw [hFFrame out (r * cols + c) (Or.inr fun c' hc' _ heq => by omega)]
        exact writeMemTyped_real_hit s3 out (r * cols + c) storedVal
      · exact hFOut c (by omega) hcc
    · intro reg o h
      rw [hFFrame reg o (h.imp id fun ho c' hc' hcc => ho c' (by omega) hcc)]
      rw [writeMemTyped_real_miss s3 out reg (r * cols + k) o storedVal (h.imp id fun ho => ho k le_rfl hlt)]
      rw [hs3mem]; rfl
termination_by cols - k

private theorem matDotRowLoop_spec (R : RoundingModel) (lhs rhs bias out : RegionName)
    (rows cols inner aRow aK bCol bK : Nat) (hasBias : Bool) (outRound? : Option FloatDType)
    (hOutLhs : out ≠ lhs) (hOutRhs : out ≠ rhs) (hOutBias : out ≠ bias)
    (s0 : BlockState) (k : Nat) (hk : k ≤ rows) (s : BlockState)
    (hLhs : ∀ o, s.mem lhs o = s0.mem lhs o)
    (hRhs : ∀ o, s.mem rhs o = s0.mem rhs o)
    (hBias : ∀ o, s.mem bias o = s0.mem bias o) :
    ∃ F, stepForLoopAuxR R "r" k rows
      [ .forLoop "c" cols
          [ .assign .real [] "acc"
              (if hasBias then .load .real (.region bias (.ref .nat [] "c")) .none
               else .const 0),
            .forLoop "k" inner
              [ .assign .real [] "acc"
                  (.add .real .nil
                    (.ref .real [] "acc")
                    (.mul .real .nil
                      (.load .real (.region lhs (linAddrOp "r" aRow "k" aK)) .none)
                      (.load .real (.region rhs (linAddrOp "c" bCol "k" bK)) .none))) ],
            .store .real []
              (.region out (linAddrOp "r" cols "c" 1))
              (match outRound? with
               | none => .ref .real [] "acc"
               | some df => roundVia df (.ref .real [] "acc"))
              .none ] ] s = some F ∧
      (∀ r c, k ≤ r → r < rows → c < cols →
        let rawVal := (∑ j : Fin inner,
            s0.readMem lhs (r * aRow + j.val * aK) * s0.readMem rhs (c * bCol + j.val * bK)) +
            if hasBias then s0.readMem bias c else 0
        F.mem out (r * cols + c) = MemCell.real
          (match outRound? with | none => rawVal | some df => R.round df rawVal)) ∧
      (∀ reg o, (reg ≠ out ∨ ∀ r c, k ≤ r → r < rows → c < cols → o ≠ r * cols + c) → F.mem reg o = s.mem reg o) := by
  by_cases heq : k = rows
  · subst heq
    exact ⟨s, stepForLoopAuxR_self R "r" k _ s, fun _ _ h1 h2 _ => by omega, fun _ _ _ => rfl⟩
  · have hlt : k < rows := by omega
    let s1 := s.setReg "r" .nat [] (Tile.scalar k)
    have hs1r : s1.regs .nat [] "r" = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    obtain ⟨sRow, hInner, _, hRowOut, hRowFrame⟩ :=
      matDotColLoop_spec R lhs rhs bias out cols inner aRow aK bCol bK k hasBias outRound?
        hOutLhs hOutRhs hOutBias s0 0 (Nat.zero_le cols) s1 hs1r hLhs hRhs hBias
    obtain ⟨F, hRest, hFOut, hFFrame⟩ :=
      matDotRowLoop_spec R lhs rhs bias out rows cols inner aRow aK bCol bK hasBias outRound?
        hOutLhs hOutRhs hOutBias s0 (k + 1) (by omega) sRow
        (fun o => (hRowFrame lhs o (Or.inl hOutLhs.symm)).trans (hLhs o))
        (fun o => (hRowFrame rhs o (Or.inl hOutRhs.symm)).trans (hRhs o))
        (fun o => (hRowFrame bias o (Or.inl hOutBias.symm)).trans (hBias o))
    refine ⟨F, ?_, ?_, ?_⟩
    · rw [stepForLoopAuxR_lt R "r" k rows _ s hlt]
      dsimp only [s1] at hInner
      simp only [stepStmtsR, stepStmtR, hInner, Option.bind]
      exact hRest
    · intro r c hkr hrR hcC
      by_cases hrk : r = k
      · subst hrk
        have hpres := hFFrame out (r * cols + c) (Or.inr fun r' c' hr' _ hc' heq => by
          have hcPos : 0 < cols := by omega
          have hdiv := congrArg (· / cols) heq
          simp only [Nat.mul_comm _ cols, Nat.mul_add_div hcPos,
            Nat.div_eq_of_lt hcC, Nat.div_eq_of_lt hc', Nat.add_zero] at hdiv
          omega)
        rw [hpres]
        exact hRowOut c (Nat.zero_le _) hcC
      · exact hFOut r c (by omega) hrR hcC
    · intro reg o h
      rw [hFFrame reg o (h.imp id fun ho r' c' hr' hrR hcC => ho r' c' (by omega) hrR hcC)]
      exact hRowFrame reg o (h.imp id fun ho c' _ hcC => ho k c' le_rfl hlt hcC)
termination_by rows - k

/-- 1D column-sum `AlgKernel` for `gradB` (`dB[c] = ∑_r dY[r, c]`). -/
def colSumAlg (lhs out : RegionName) (rows cols : Nat)
    (outRound? : Option FloatDType) (guards : List Stmt) : AlgKernel where
  inputs := [lhs]
  outputs := [out]
  body := guards ++
    [ .forLoop "c" cols
        [ .assign .real [] "acc" (.const 0),
          .forLoop "r" rows
            [ .assign .real [] "acc"
                (.add .real .nil
                  (.ref .real [] "acc")
                  (.load .real (.region lhs (linAddrOp "r" cols "c" 1)) .none)) ],
          .store .real []
            (.region out (.ref .nat [] "c"))
            (match outRound? with
             | none => .ref .real [] "acc"
             | some df => roundVia df (.ref .real [] "acc"))
            .none ] ]

private theorem colSumRLoop_spec (R : RoundingModel) (lhs : RegionName)
    (rows cols c : Nat) (s0 : BlockState)
    (k : Nat) (hk : k ≤ rows) (acc : ℝ) (s : BlockState)
    (hc : s.regs .nat [] "c" = some (Tile.scalar c))
    (hacc : s.regs .real [] "acc" = some (Tile.scalar (some acc)))
    (hLhs : ∀ o, s.mem lhs o = s0.mem lhs o) :
    ∃ F, stepForLoopAuxR R "r" k rows
      [ .assign .real [] "acc"
          (.add .real .nil
            (.ref .real [] "acc")
            (.load .real (.region lhs (linAddrOp "r" cols "c" 1)) .none)) ] s = some F ∧
      F.regs .nat [] "c" = some (Tile.scalar c) ∧
      F.regs .real [] "acc" = some (Tile.scalar (some (acc +
        ∑ r : Fin rows, if k ≤ r.val then s0.readMem lhs (r.val * cols + c) else 0))) ∧
      F.mem = s.mem := by
  by_cases heq : k = rows
  · subst heq
    refine ⟨s, stepForLoopAuxR_self R "r" k _ s, hc, ?_, rfl⟩
    have hz : (∑ r : Fin k, if k ≤ r.val then s0.readMem lhs (r.val * cols + c) else 0) = 0 :=
      Finset.sum_eq_zero fun r _ => if_neg (by omega)
    simpa [hz] using hacc
  · have hlt : k < rows := by omega
    let rk : Fin rows := ⟨k, hlt⟩
    let s1 := s.setReg "r" .nat [] (Tile.scalar k)
    have hs1c : s1.regs .nat [] "c" = some (Tile.scalar c) := by
      simp [s1, BlockState.setReg, show ("c" : RegName) ≠ "r" by decide, hc]
    have hs1r : s1.regs .nat [] "r" = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    have hs1acc : s1.regs .real [] "acc" = some (Tile.scalar (some acc)) := by
      simp [s1, BlockState.setReg, show ("acc" : RegName) ≠ "r" by decide, hacc]
    have hOff : evalOpR R (linAddrOp "r" cols "c" 1) s1 = some (Tile.scalar (k * cols + c)) := by
      simpa [Nat.mul_one] using evalOpR_linAddrOp R "r" cols "c" 1 s1 k c hs1r hs1c
    have hVal : evalOpR R (.load .real (.region lhs (linAddrOp "r" cols "c" 1)) .none) s1 =
        some (Tile.scalar (some (s0.readMem lhs (k * cols + c)))) := by
      have hl := evalOpR_load_real R lhs _ s1 _ hOff
      have hm : s1.readMem lhs (k * cols + c) = s0.readMem lhs (k * cols + c) := by
        simp [BlockState.readMem, s1, BlockState.setReg, hLhs]
      rwa [hm] at hl
    have hAccOp : evalOpR R (.ref .real [] "acc") s1 = some (Tile.scalar (some acc)) := by
      conv_lhs => unfold evalOpR
      exact hs1acc
    have hSumOp : evalOpR R (.add .real .nil (.ref .real [] "acc")
        (.load .real (.region lhs (linAddrOp "r" cols "c" 1)) .none)) s1 =
        some (Tile.scalar (some (acc + s0.readMem lhs (k * cols + c)))) := by
      conv_lhs => unfold evalOpR
      rw [hAccOp, hVal]; rfl
    let s2 := s1.setReg "acc" .real [] (Tile.scalar (some (acc + s0.readMem lhs (k * cols + c))))
    have hstep := evalOpR_assign_real R "acc" _ s1 _ hSumOp
    have hs2c : s2.regs .nat [] "c" = some (Tile.scalar c) := by
      simp [s2, BlockState.setReg, show ("c" : RegName) ≠ "acc" by decide, hs1c]
    have hs2acc : s2.regs .real [] "acc" = some (Tile.scalar (some (acc + s0.readMem lhs (k * cols + c)))) := by
      simp [s2, BlockState.setReg]
    obtain ⟨F, hRest, hFc, hFacc, hFmem⟩ :=
      colSumRLoop_spec R lhs rows cols c s0 (k + 1) (by omega)
        (acc + s0.readMem lhs (k * cols + c)) s2 hs2c hs2acc hLhs
    refine ⟨F, ?_, hFc, ?_, hFmem⟩
    · rw [stepForLoopAuxR_lt R "r" k rows _ s hlt]
      dsimp only [s1] at hstep
      simp only [stepStmtsR, hstep, Option.bind]
      exact hRest
    · rw [hFacc]
      congr 1; congr 1; congr 1
      rw [add_assoc]; congr 1
      conv_rhs => rw [← Finset.add_sum_erase _ _ (Finset.mem_univ rk)]
      have hrk : (if k ≤ rk.val then s0.readMem lhs (rk.val * cols + c) else 0) =
          s0.readMem lhs (k * cols + c) := by simp [rk]
      rw [hrk]; congr 1
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ rk)]
      have hz : (if k + 1 ≤ rk.val then s0.readMem lhs (rk.val * cols + c) else 0) = 0 := by
        simp [rk]
      rw [hz, zero_add]
      apply Finset.sum_congr rfl
      intro r hr
      have hne : r.val ≠ k := fun h => (Finset.mem_erase.mp hr).1 (Fin.ext h)
      by_cases hkr : k ≤ r.val
      · simp [hkr, show k + 1 ≤ r.val by omega]
      · simp [hkr, show ¬ k + 1 ≤ r.val by omega]
termination_by rows - k

private theorem colSumCLoop_spec (R : RoundingModel) (lhs out : RegionName)
    (rows cols : Nat) (outRound? : Option FloatDType) (hOutLhs : out ≠ lhs)
    (s0 : BlockState) (k : Nat) (hk : k ≤ cols) (s : BlockState)
    (hLhs : ∀ o, s.mem lhs o = s0.mem lhs o) :
    ∃ F, stepForLoopAuxR R "c" k cols
      [ .assign .real [] "acc" (.const 0),
        .forLoop "r" rows
          [ .assign .real [] "acc"
              (.add .real .nil
                (.ref .real [] "acc")
                (.load .real (.region lhs (linAddrOp "r" cols "c" 1)) .none)) ],
        .store .real []
          (.region out (.ref .nat [] "c"))
          (match outRound? with
           | none => .ref .real [] "acc"
           | some df => roundVia df (.ref .real [] "acc"))
          .none ] s = some F ∧
      (∀ c, k ≤ c → c < cols →
        let rawVal := ∑ r : Fin rows, s0.readMem lhs (r.val * cols + c)
        F.mem out c = MemCell.real
          (match outRound? with | none => rawVal | some df => R.round df rawVal)) ∧
      (∀ reg o, (reg ≠ out ∨ o < k ∨ cols ≤ o) → F.mem reg o = s.mem reg o) := by
  by_cases heq : k = cols
  · subst heq
    exact ⟨s, stepForLoopAuxR_self R "c" k _ s, fun _ h1 h2 => by omega, fun _ _ _ => rfl⟩
  · have hlt : k < cols := by omega
    let s1 := s.setReg "c" .nat [] (Tile.scalar k)
    have hs1c : s1.regs .nat [] "c" = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    let s2 := s1.setReg "acc" .real [] (Tile.scalar (some 0))
    have hstep1 := evalOpR_assign_real R "acc" (.const 0) s1 0 (by unfold evalOpR; rfl)
    have hs2c : s2.regs .nat [] "c" = some (Tile.scalar k) := by
      simp [s2, BlockState.setReg, show ("c" : RegName) ≠ "acc" by decide, hs1c]
    have hs2acc : s2.regs .real [] "acc" = some (Tile.scalar (some 0)) := by
      simp [s2, BlockState.setReg]
    obtain ⟨s3, hRLoop, hs3c, hs3acc, hs3mem⟩ :=
      colSumRLoop_spec R lhs rows cols k s0 0 (Nat.zero_le rows) 0 s2 hs2c hs2acc hLhs
    let rawVal : ℝ := ∑ r : Fin rows, s0.readMem lhs (r.val * cols + k)
    have hs3acc' : s3.regs .real [] "acc" = some (Tile.scalar (some rawVal)) := by
      rw [hs3acc]
      congr 1; congr 1; congr 1
      simp only [Nat.zero_le, ↓reduceIte, zero_add, rawVal]
    have hOutOff : evalOpR R (.ref .nat [] "c") s3 = some (Tile.scalar k) := by
      conv_lhs => unfold evalOpR
      exact hs3c
    let storedVal : ℝ := match outRound? with | none => rawVal | some df => R.round df rawVal
    have hOutVal : evalOpR R
        (match outRound? with | none => .ref .real [] "acc" | some df => roundVia df (.ref .real [] "acc")) s3 =
        some (Tile.scalar (some storedVal)) := by
      have href : evalOpR R (.ref .real [] "acc") s3 = some (Tile.scalar (some rawVal)) := by
        conv_lhs => unfold evalOpR
        exact hs3acc'
      cases outRound? with
      | none => exact href
      | some df => exact evalOpR_roundVia R df _ s3 rawVal href
    have hstep3 := stepStmtR_store_real R out _ _ s3 k storedVal hOutOff hOutVal
    let s4 := s3.writeMemTyped .real out k (some storedVal)
    obtain ⟨F, hRest, hFOut, hFFrame⟩ :=
      colSumCLoop_spec R lhs out rows cols outRound? hOutLhs s0 (k + 1) (by omega) s4
        (fun o => (writeMemTyped_real_miss s3 out lhs k o storedVal (Or.inl hOutLhs.symm)).trans
          (by rw [hs3mem]; exact hLhs o))
    refine ⟨F, ?_, ?_, ?_⟩
    · rw [stepForLoopAuxR_lt R "c" k cols _ s hlt]
      dsimp only [s1, s2] at hstep1 hRLoop hstep3
      simp only [stepStmtsR, hstep1, stepStmtR, hRLoop, hstep3, Option.bind]
      exact hRest
    · intro c hkc hcc
      by_cases hck : c = k
      · subst hck
        rw [hFFrame out c (Or.inr (Or.inl (by omega)))]
        exact writeMemTyped_real_hit s3 out c storedVal
      · exact hFOut c (by omega) hcc
    · intro reg o h
      rw [hFFrame reg o (by rcases h with hr | h1 | h2; exact Or.inl hr; exact Or.inr (Or.inl (by omega)); exact Or.inr (Or.inr h2))]
      rw [writeMemTyped_real_miss s3 out reg k o storedVal (by rcases h with hr | h1 | h2; exact Or.inl hr; exact Or.inr (by omega); exact Or.inr (by omega))]
      rw [hs3mem]; rfl
termination_by cols - k

/-! ## Section 1: Shared Triton 2D & 1D Grid Serialisation Helpers -/

/-- Execute one Triton 2D grid kernel `k` over every `(r, c) ∈ Fin rows × Fin cols`, recording
each CTA's single output cell `(out, r * cols + c)` into the merged `BlockState`. -/
def runTriton2DGrid (k : ComputeKernel) (out : RegionName) (rows cols : Nat) (s0 : BlockState) :
    Option BlockState :=
  let coords : List (Fin rows × Fin cols) :=
    (List.finRange rows).flatMap fun r => (List.finRange cols).map fun c => (r, c)
  coords.foldlM (fun acc p => do
    let sCta ← exec k.toAlgKernel { s0 with pids := fun | 0 => p.1.val | 1 => p.2.val | _ => 0 }
    let off := p.1.val * cols + p.2.val
    pure { acc with mem := fun reg o => if reg = out ∧ o = off then MemCell.real (sCta.readMem out off) else acc.mem reg o })
    s0

private theorem runTriton2DGrid_spec (k : ComputeKernel) (out : RegionName) (rows cols : Nat)
    (s0 : BlockState) (val : Fin rows → Fin cols → ℝ)
    (hWrites : ∀ (r : Fin rows) (c : Fin cols),
      VeriTile.NanoGPT.Linear.Triton.Writes k { s0 with pids := fun | 0 => r.val | 1 => c.val | _ => 0 } out
        (r.val * cols + c.val) (val r c)) :
    ∃ F, runTriton2DGrid k out rows cols s0 = some F ∧
      (∀ (r : Fin rows) (c : Fin cols), F.mem out (r.val * cols + c.val) = MemCell.real (val r c)) ∧
      (∀ reg o, (reg ≠ out ∨ ∀ (r : Fin rows) (c : Fin cols), o ≠ r.val * cols + c.val) → F.mem reg o = s0.mem reg o) := by
  have haux : ∀ (ls : List (Fin rows × Fin cols)) (acc : BlockState),
      ls.Nodup →
      ∃ F, ls.foldlM (fun acc p => do
        let sCta ← exec k.toAlgKernel { s0 with pids := fun | 0 => p.1.val | 1 => p.2.val | _ => 0 }
        let off := p.1.val * cols + p.2.val
        pure { acc with mem := fun reg o => if reg = out ∧ o = off then MemCell.real (sCta.readMem out off) else acc.mem reg o })
        acc = some F ∧
      (∀ p ∈ ls, F.mem out (p.1.val * cols + p.2.val) = MemCell.real (val p.1 p.2)) ∧
      (∀ reg o, (reg ≠ out ∨ ∀ p ∈ ls, o ≠ p.1.val * cols + p.2.val) → F.mem reg o = acc.mem reg o) := by
    intro ls
    induction ls with
    | nil => intro acc _; exact ⟨acc, rfl, (fun _ h => nomatch h), fun _ _ _ => rfl⟩
    | cons p rest ih =>
      intro acc hnd
      obtain ⟨hpNot, hrestNd⟩ := List.nodup_cons.mp hnd
      obtain ⟨t, htExec, htVal, _⟩ := hWrites p.1 p.2
      let acc1 : BlockState :=
        { acc with mem := fun reg o =>
            if reg = out ∧ o = p.1.val * cols + p.2.val then MemCell.real (t.readMem out (p.1.val * cols + p.2.val))
            else acc.mem reg o }
      obtain ⟨F, hRest, hFHit, hFFrame⟩ := ih acc1 hrestNd
      refine ⟨F, ?_, ?_, ?_⟩
      · simp only [List.foldlM_cons, htExec, bind, Option.bind, pure]
        exact hRest
      · intro q hq
        rcases List.mem_cons.mp hq with hqp | hqr
        · subst hqp
          have hdisj : ∀ q' ∈ rest, q.1.val * cols + q.2.val ≠ q'.1.val * cols + q'.2.val := by
            intro q' hq' heq
            have hcPos : 0 < cols := Nat.lt_of_le_of_lt (Nat.zero_le _) q.2.isLt
            have hdiv := congrArg (· / cols) heq
            simp only [Nat.mul_comm _ cols, Nat.mul_add_div hcPos,
              Nat.div_eq_of_lt q.2.isLt, Nat.div_eq_of_lt q'.2.isLt, Nat.add_zero] at hdiv
            have h1 : q.1 = q'.1 := Fin.ext hdiv
            have h2 : q.2 = q'.2 := Fin.ext (by rw [hdiv] at heq; omega)
            exact hpNot (by rwa [Prod.ext h1 h2])
          rw [hFFrame out _ (Or.inr hdisj)]
          simp [acc1, htVal]
        · exact hFHit q hqr
      · intro reg o h
        rw [hFFrame reg o (h.imp id fun ho q hq => ho q (List.mem_cons_of_mem _ hq))]
        have hnotP : ¬ (reg = out ∧ o = p.1.val * cols + p.2.val) := by
          rcases h with hr | ho
          · exact fun h' => hr h'.1
          · exact fun h' => ho p (List.mem_cons_self ..) h'.2
        simp [acc1, hnotP]
  have hnd : ((List.finRange rows).flatMap fun r => (List.finRange cols).map fun c => (r, c)).Nodup := by
    rw [List.nodup_flatMap]
    refine ⟨fun r _ => (List.nodup_finRange cols).map (fun _ _ h => (Prod.mk.inj h).2), ?_⟩
    exact (List.nodup_finRange rows).imp fun {a b} hne => by
      dsimp [Function.onFun]
      rw [List.disjoint_left]
      intro x hx hy
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
      obtain ⟨_, _, heq⟩ := List.mem_map.mp hy
      exact hne (Prod.mk.inj heq).1.symm
  obtain ⟨F, hRun, hHit, hFrame⟩ := haux _ s0 hnd
  refine ⟨F, hRun, ?_, ?_⟩
  · intro r c
    apply hHit (r, c)
    simp [List.mem_flatMap, List.mem_map, List.mem_finRange]
  · intro reg o h
    apply hFrame reg o
    exact h.imp id fun ho p _ => ho p.1 p.2

/-- Execute one Triton 1D grid kernel `k` over every `c ∈ Fin cols`, recording each CTA's
output cell `(out, c)` into the merged `BlockState`. -/
def runTriton1DGrid (k : ComputeKernel) (out : RegionName) (cols : Nat) (s0 : BlockState) :
    Option BlockState :=
  (List.finRange cols).foldlM (fun acc c => do
    let sCta ← exec k.toAlgKernel { s0 with pids := fun | 0 => c.val | _ => 0 }
    pure { acc with mem := fun reg o => if reg = out ∧ o = c.val then MemCell.real (sCta.readMem out c.val) else acc.mem reg o })
    s0

private theorem runTriton1DGrid_spec (k : ComputeKernel) (out : RegionName) (cols : Nat)
    (s0 : BlockState) (val : Fin cols → ℝ)
    (hWrites : ∀ c : Fin cols,
      VeriTile.NanoGPT.Linear.Triton.Writes k { s0 with pids := fun | 0 => c.val | _ => 0 } out c.val (val c)) :
    ∃ F, runTriton1DGrid k out cols s0 = some F ∧
      (∀ c : Fin cols, F.mem out c.val = MemCell.real (val c)) ∧
      (∀ reg o, (reg ≠ out ∨ cols ≤ o) → F.mem reg o = s0.mem reg o) := by
  have haux : ∀ (ls : List (Fin cols)) (acc : BlockState),
      ls.Nodup →
      ∃ F, ls.foldlM (fun acc c => do
        let sCta ← exec k.toAlgKernel { s0 with pids := fun | 0 => c.val | _ => 0 }
        pure { acc with mem := fun reg o => if reg = out ∧ o = c.val then MemCell.real (sCta.readMem out c.val) else acc.mem reg o })
        acc = some F ∧
      (∀ c ∈ ls, F.mem out c.val = MemCell.real (val c)) ∧
      (∀ reg o, (reg ≠ out ∨ ∀ c ∈ ls, o ≠ c.val) → F.mem reg o = acc.mem reg o) := by
    intro ls
    induction ls with
    | nil => intro acc _; exact ⟨acc, rfl, (fun _ h => nomatch h), fun _ _ _ => rfl⟩
    | cons c rest ih =>
      intro acc hnd
      obtain ⟨hcNot, hrestNd⟩ := List.nodup_cons.mp hnd
      obtain ⟨t, htExec, htVal, _⟩ := hWrites c
      let acc1 : BlockState :=
        { acc with mem := fun reg o =>
            if reg = out ∧ o = c.val then MemCell.real (t.readMem out c.val) else acc.mem reg o }
      obtain ⟨F, hRest, hFHit, hFFrame⟩ := ih acc1 hrestNd
      refine ⟨F, ?_, ?_, ?_⟩
      · simp only [List.foldlM_cons, htExec, bind, Option.bind, pure]
        exact hRest
      · intro q hq
        rcases List.mem_cons.mp hq with hqc | hqr
        · subst hqc
          rw [hFFrame out q.val (Or.inr fun q' hq' heq => hcNot (by rwa [Fin.ext heq]))]
          simp [acc1, htVal]
        · exact hFHit q hqr
      · intro reg o h
        rw [hFFrame reg o (h.imp id fun ho q hq => ho q (List.mem_cons_of_mem _ hq))]
        have hnotC : ¬ (reg = out ∧ o = c.val) := by
          rcases h with hr | ho
          · exact fun h' => hr h'.1
          · exact fun h' => ho c (List.mem_cons_self ..) h'.2
        simp [acc1, hnotC]
  obtain ⟨F, hRun, hHit, hFrame⟩ := haux (List.finRange cols) s0 (List.nodup_finRange cols)
  refine ⟨F, hRun, fun c => hHit c (List.mem_finRange c), fun reg o h => hFrame reg o ?_⟩
  exact h.imp id fun ho c _ => by omega

/-! ## Section 2: Family 3a — Linear Forward (`Y = X @ W^T (+ B)`) -/

/-- Triton Linear forward program descriptor wrapping landed `Linear.Triton.Kernel.forward`. -/
structure TritonLinFwdProg where
  M : Nat
  N : Nat
  K : Nat
  BLOCK : Nat
  hasBias : Bool
  deriving DecidableEq, Repr

/-- Triton Linear forward `FrontendSemantics`. -/
def tritonLinearFwdFrontend : FrontendSemantics TritonLinFwdProg where
  inputs p := if p.hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩]
  outputs _ := [⟨"y"⟩]
  run p _R s :=
    if p.K ≤ p.BLOCK then
      runTriton2DGrid (VeriTile.NanoGPT.Linear.Triton.Kernel.forward p.K p.N p.BLOCK p.hasBias) ⟨"y"⟩ p.M p.N s
    else none

/-- Triton Linear forward `Projection`. -/
def tritonLinearFwdProjection : Projection tritonLinearFwdFrontend where
  lower p :=
    if p.K ≤ p.BLOCK then
      some (matDotAlg (if p.hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩])
        ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ p.M p.N p.K p.K 1 p.K 1 p.hasBias none [])
    else none
  ports := by
    intro p k hlow
    by_cases h : p.K ≤ p.BLOCK
    · simp only [h, ↓reduceIte, Option.some.injEq] at hlow
      subst hlow; exact ⟨rfl, rfl⟩
    · simp only [h, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    by_cases h : p.K ≤ p.BLOCK
    · simp only [h, ↓reduceIte, Option.some.injEq] at hlow
      subst hlow
      let x : Matrix p.M p.K := fun r j => s.readMem ⟨"x"⟩ (r.val * p.K + j.val)
      let w : Matrix p.N p.K := fun o j => s.readMem ⟨"w"⟩ (o.val * p.K + j.val)
      let biasOpt : Option (Fin p.N → ℝ) :=
        if p.hasBias then some (fun o => s.readMem ⟨"b"⟩ o.val) else none
      have hBiasSome : biasOpt.isSome = p.hasBias := by
        dsimp only [biasOpt]; cases p.hasBias <;> rfl
      obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
        matDotRowLoop_spec R ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ p.M p.N p.K p.K 1 p.K 1 p.hasBias none
          (by decide) (by decide) (by decide) s 0 (Nat.zero_le p.M) s
          (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
      have hExecAlg : execR R (matDotAlg (if p.hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩])
          ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ p.M p.N p.K p.K 1 p.K 1 p.hasBias none []) s = some F1 := by
        unfold execR matDotAlg
        simp only [List.nil_append, stepStmtsR, stepStmtR, hLoop1, Option.bind]
      obtain ⟨F2, hRun2, hOut2, hFrame2⟩ :=
        runTriton2DGrid_spec (VeriTile.NanoGPT.Linear.Triton.Kernel.forward p.K p.N p.BLOCK p.hasBias) ⟨"y"⟩ p.M p.N s
          (fun r o => forward x w biasOpt r o)
          (fun r o => by
            rw [← hBiasSome]
            exact VeriTile.NanoGPT.Linear.Triton.forward_correct _ x w biasOpt r o p.BLOCK h rfl rfl
              (fun _ _ => rfl) (fun _ _ => rfl)
              (fun b hb o' => by
                dsimp only [biasOpt] at hb
                cases hp : p.hasBias <;> simp [hp] at hb
                subst hb; rfl))
      have hSrc : tritonLinearFwdFrontend.run p R s = some F2 := by
        dsimp only [tritonLinearFwdFrontend]
        simp only [h, ↓reduceIte, hRun2]
      rw [hExecAlg, hSrc]
      simp only [Option.map_some, Option.some.injEq]
      funext reg off
      by_cases hhit : reg = ⟨"y"⟩ ∧ ∃ (r : Fin p.M) (o : Fin p.N), off = r.val * p.N + o.val
      · rcases hhit with ⟨rfl, r, o, rfl⟩
        rw [hOut1 r.val o.val (Nat.zero_le _) r.isLt o.isLt, hOut2 r o]
        congr 1
        dsimp only [forward, biasOpt, x, w]
        cases hp : p.hasBias <;> simp [hp, Nat.mul_one]
      · have hmiss1 : reg ≠ ⟨"y"⟩ ∨ ∀ r c, 0 ≤ r → r < p.M → c < p.N → off ≠ r * p.N + c := by
          by_cases hr : reg = ⟨"y"⟩
          · exact Or.inr fun r c _ hrM hcN heq => hhit ⟨hr, ⟨r, hrM⟩, ⟨c, hcN⟩, heq⟩
          · exact Or.inl hr
        have hmiss2 : reg ≠ ⟨"y"⟩ ∨ ∀ (r : Fin p.M) (o : Fin p.N), off ≠ r.val * p.N + o.val := by
          by_cases hr : reg = ⟨"y"⟩
          · exact Or.inr fun r o heq => hhit ⟨hr, r, o, heq⟩
          · exact Or.inl hr
        rw [hFrame1 reg off hmiss1, hFrame2 reg off hmiss2]
    · simp only [h, ↓reduceIte] at hlow; cases hlow

/-! ### AST-driven TileLang Linear Forward Compiler & Executor (ZERO tag dispatch) -/

/-- Convert a parsed `TileDType` back to `Forward.LinearDType`. -/
def tileDTypeToFwd : TileDType → Except String Forward.LinearDType
  | .fp16 => .ok .fp16
  | .bf16 => .ok .bf16
  | .fp32 => .ok .fp32
  | _ => .error "unsupported LinearDType"

/-- Convert a parsed `TileDType` back to `Backward.LinearDType`. -/
def tileDTypeToBwd : TileDType → Except String Backward.LinearDType
  | .fp16 => .ok .fp16
  | .bf16 => .ok .bf16
  | .fp32 => .ok .fp32
  | _ => .error "unsupported LinearDType"

/-- Compiled execution plan extracted structurally from a quoted TileLang Linear forward `Program`. -/
structure CompiledForwardKernel where
  gridM : Nat
  gridN : Nat
  numKTiles : Nat
  blockM : Nat
  blockN : Nat
  blockK : Nat
  numStages : Nat
  dtype : Forward.LinearDType
  hasBias : Bool
  transA : Bool
  transB : Bool
  clearAccum : Bool
  deriving DecidableEq, Repr

/-- Parse a 1D tensor annotation `nm : T.Tensor([len], dt)`. -/
def parseAnnotate1D : Statement → Except String (Name × Nat × TileDType)
  | .annotate nm shapeVal dtVal => do
    let shape ← Backward.parseNatList shapeVal
    let dt ← Backward.parseTileDType dtVal
    match shape with
    | [len] => .ok (nm, len, dt)
    | _ => .error "expected rank-1 tensor annotation"
  | _ => .error "expected tensor annotation"

private def checkBiasParallelStmt (gyBlk gxBlk : Nat) : Statement → Bool
  | .loop [`i, `j] `T.Parallel [.pos (.integer m0), .pos (.integer n0)]
      [ .assign (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)])
          (.binary .add
            (.index `C_local [.atIndex (.ident `i), .atIndex (.ident `j)])
            (.index `B [.atIndex (.binary .add (.binary .mul (.ident `bx) (.integer n1)) (.ident `j))])) ] =>
    m0 == gyBlk && n0 == gxBlk && n1 == gxBlk
  | _ => Bool.false

private theorem checkBiasParallelStmt_eq (blockM blockN : Nat) :
    checkBiasParallelStmt blockM blockN (Forward.biasParallelStmt blockM blockN) = Bool.true := by
  dsimp only [checkBiasParallelStmt, Forward.biasParallelStmt]
  simp only [beq_self_eq_true, Bool.and_self]

/-- Structurally parse and validate a quoted TileLang Linear forward `Program` AST
(verifying `mode = .tileLang`, `fastMath = some false`, `accepted = true`, tensor
annotations, `T.Kernel` grid, shared/fragment allocations, `T.clear`, `T.Pipelined` loop
with `T.copy`/`T.copy`/`T.gemm`, optional `T.Parallel` bias epilogue, and epilogue `T.copy`). -/
def compileForwardProgram (p : Program) : Except String CompiledForwardKernel := do
  if p.mode != .tileLang then throw "expected tileLang mode"
  if p.fastMath != some Bool.false then throw "TL_ENABLE_FAST_MATH must be False"
  if !p.accepted then throw "program rejected by Program.accepted"
  let .direct proc := p.definition | throw "expected direct procedure"
  let (m, n, k, dt, hasBias, gridArgs, binders, kBody, retName) ←
    match proc.params, proc.body with
    | [.required `X, .required `W], [sX, sW, sY, .kernel gArgs bnds body, .ret (.ident rnm)] =>
      (Backward.parseAnnotate2D sX).bind fun (nx, m1, k1, d1) =>
      (Backward.parseAnnotate2D sW).bind fun (nw, n1, k2, d2) =>
      (Backward.parseEmpty2D sY).bind fun (ny, m2, n2, d3) =>
      if nx != `X || nw != `W || ny != `Y then .error "unexpected tensor names"
      else if m1 != m2 || n1 != n2 || k1 != k2 || d1 != d2 || d1 != d3 then .error "mismatched tensor shapes/dtypes"
      else .ok (m1, n1, k1, d1, Bool.false, gArgs, bnds, body, rnm)
    | [.required `X, .required `W, .required `B],
      [sX, sW, sB, sY, .kernel gArgs bnds body, .ret (.ident rnm)] =>
      (Backward.parseAnnotate2D sX).bind fun (nx, m1, k1, d1) =>
      (Backward.parseAnnotate2D sW).bind fun (nw, n1, k2, d2) =>
      (parseAnnotate1D sB).bind fun (nb, n3, dB) =>
      (Backward.parseEmpty2D sY).bind fun (ny, m2, n2, d3) =>
      if nx != `X || nw != `W || nb != `B || ny != `Y then .error "unexpected tensor names"
      else if m1 != m2 || n1 != n2 || n1 != n3 || k1 != k2 || d1 != d2 || d1 != d3 || d1 != dB then
        .error "mismatched biased tensor shapes/dtypes"
      else .ok (m1, n1, k1, d1, Bool.true, gArgs, bnds, body, rnm)
    | _, _ => .error "unsupported forward procedure shape"
  if retName != `Y then throw "kernel must return Y"
  if binders != [`bx, `by] then throw "expected kernel binders [bx, by]"
  let (gxTot, gxBlk, gyTot, gyBlk) ←
    match gridArgs with
    | [.pos gX, .pos gY, .keyword `threads (.integer _)] =>
      (Backward.parseCeilDivVal gX).bind fun (xt, xb) =>
      (Backward.parseCeilDivVal gY).bind fun (yt, yb) =>
      .ok (xt, xb, yt, yb)
    | _ => .error "expected 2D T.Kernel(ceildiv, ceildiv, threads=...)"
  if gxTot != n || gyTot != m then throw "grid totals do not match M, N"
  let (sA, sB, sC, sClr, sPipe, optBias, sEpi) ←
    match hasBias, kBody with
    | Bool.false, [s1, s2, s3, s4, s5, s6] => .ok (s1, s2, s3, s4, s5, none, s6)
    | Bool.true, [s1, s2, s3, s4, s5, sBias, s6] => .ok (s1, s2, s3, s4, s5, some sBias, s6)
    | _, _ => .error "unexpected forward kernel body length"
  let (aNm, aSh, aDt) ← Backward.parseSharedAlloc sA
  let (bNm, bSh, bDt) ← Backward.parseSharedAlloc sB
  let (cNm, cSh, cDt) ← Backward.parseFragAlloc sC
  let clrNm ← Backward.parseClearStmt sClr
  if aNm != `A_shared || bNm != `B_shared || cNm != `C_local || clrNm != `C_local then
    throw "unexpected buffer names"
  if aDt != dt || bDt != dt || cDt != TileDType.fp32 then throw "unexpected buffer dtypes"
  let (kTot, bK, numStages, loopBody) ←
    match sPipe with
    | .loop [`k] `T.Pipelined [.pos kRange, .keyword `num_stages (.integer stg)] lBody =>
      (Backward.parseCeilDivVal kRange).bind fun (kt, kb) =>
      .ok (kt, kb, stg, lBody)
    | _ => .error "expected T.Pipelined K-loop"
  if kTot != k then throw "K-loop bound mismatch"
  if aSh != [gyBlk, bK] || bSh != [gxBlk, bK] || cSh != [gyBlk, gxBlk] then
    throw "shared/fragment tile shape mismatch"
  let (cX, cW, sGemm) ←
    match loopBody with
    | [st1, st2, st3] => .ok (st1, st2, st3)
    | _ => throw "expected [T.copy, T.copy, T.gemm] inside T.Pipelined"
  let (xSrc, xDst) ← Backward.parseCopyStmt cX
  let (wSrc, wDst) ← Backward.parseCopyStmt cW
  let (xBuf, xv1, xb1, xv2, xb2) ← Backward.parseTileSlice2DVal xSrc
  let xDstNm ← Backward.parseIdentVal xDst
  let (wBuf, wv1, wb1, wv2, wb2) ← Backward.parseTileSlice2DVal wSrc
  let wDstNm ← Backward.parseIdentVal wDst
  if xBuf != `X || xv1 != `by || xb1 != gyBlk || xv2 != `k || xb2 != bK || xDstNm != `A_shared then
    throw "X tile copy mismatch"
  if wBuf != `W || wv1 != `bx || wb1 != gxBlk || wv2 != `k || wb2 != bK || wDstNm != `B_shared then
    throw "W tile copy mismatch"
  let (gA, gB, gC, transA, transB, clearAccum) ← Backward.parseGemmStmt sGemm
  if gA != `A_shared || gB != `B_shared || gC != `C_local then throw "T.gemm buffer mismatch"
  match optBias with
  | none => pure ()
  | some sBias =>
    if !checkBiasParallelStmt gyBlk gxBlk sBias then throw "bias T.Parallel statement mismatch"
  let (eSrc, eDst) ← Backward.parseCopyStmt sEpi
  let eSrcNm ← Backward.parseIdentVal eSrc
  let (yBuf, yv1, yb1, yv2, yb2) ← Backward.parseTileSlice2DVal eDst
  if eSrcNm != `C_local || yBuf != `Y || yv1 != `by || yb1 != gyBlk || yv2 != `bx || yb2 != gxBlk then
    throw "epilogue Y copy mismatch"
  if gyBlk == 0 || gxBlk == 0 || bK == 0 then throw "zero tile dimension"
  if m % gyBlk != 0 || n % gxBlk != 0 || k % bK != 0 then throw "non-divisible tile dimensions"
  if !(n < 2 ^ 31 && gyBlk < 2 ^ 31) then throw "dimension exceeds int32 bound"
  let linDt ← tileDTypeToFwd dt
  return {
    gridM := m / gyBlk
    gridN := n / gxBlk
    numKTiles := k / bK
    blockM := gyBlk
    blockN := gxBlk
    blockK := bK
    numStages := numStages
    dtype := linDt
    hasBias := hasBias
    transA := transA
    transB := transB
    clearAccum := clearAccum
  }

/-- Execute one CTA `(bx, by_)` of a compiled forward plan directly through signed A5 contracts
and unsigned `#102` `EraseGemm` pipelining. When `transA = false ∧ transB = true ∧ clearAccum = false`,
this reduces directly to `Forward.runLinearCtaPipelined`; otherwise it executes the parsed
`transA`/`transB`/`clearAccum` flags directly via `gemmContract supportConservative`. -/
def runCompiledForwardCta (R : RoundingModel) (plan : CompiledForwardKernel) (bx by_ : Nat)
    (σ : DistState) : Option DistState :=
  if plan.transA == Bool.false && plan.transB == Bool.true && plan.clearAccum == Bool.false then
    Forward.runLinearCtaPipelined R plan.gridN plan.numKTiles plan.blockM plan.blockN plan.blockK
      plan.numStages plan.dtype plan.hasBias bx by_ σ
  else
    let cta := Forward.linearCta bx by_
    let sA : Expr.Region :=
      { base := Forward.sharedAddr cta `A_shared 0, axes := denseAxes [plan.blockM, plan.blockK], dtype := plan.dtype.toTileDType }
    let sB : Expr.Region :=
      { base := Forward.sharedAddr cta `B_shared 0, axes := denseAxes [plan.blockN, plan.blockK], dtype := plan.dtype.toTileDType }
    let rC := Forward.accumC plan.blockM plan.blockN bx by_
    let s₁ := (clearContract (.cta cta) rC).run σ
    let s₂ := (List.range plan.numKTiles).foldl
      (fun acc kt =>
        let tX := Forward.tileX plan.numKTiles plan.blockM plan.blockK plan.dtype by_ kt
        let tW := Forward.tileW plan.numKTiles plan.blockN plan.blockK plan.dtype bx kt
        let a₁ := runContractOpt (copyContract R (.cta cta) tX sA) acc
        let a₂ := runContractOpt (copyContract R (.cta cta) tW sB) a₁
        runContractOpt (gemmContract supportConservative (.cta cta) sA sB rC
          sA.extents sB.extents rC.extents plan.transA plan.transB plan.clearAccum) a₂)
      s₁
    let s₃ := if plan.hasBias then Forward.runBiasLoop R plan.gridN plan.blockM plan.blockN plan.dtype bx by_ s₂ else s₂
    runContractOpt (copyContract R (.cta cta) rC (Forward.tileY plan.gridN plan.blockM plan.blockN plan.dtype bx by_)) s₃

/-- AST-driven whole-grid executor for a quoted TileLang Linear forward `Program`. -/
def runForwardProgramGrid (R : RoundingModel) (p : Program) (σ : DistState) :
    Option (CompiledForwardKernel × DistState) := do
  let plan ← (compileForwardProgram p).toOption
  let σ' ← (Forward.canonicalGrid plan.gridN plan.gridM).foldlM
    (fun acc coord => runCompiledForwardCta R plan coord.1.val coord.2.val acc) σ
  pure (plan, σ')

/-- Build rank-0 `DistState` from `BlockState` for TileLang Linear forward (`x → X`, `w → W`, `b → B`). -/
def linFwdDistInit (d : Forward.LinearDType) (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 ∧ a.region = ⟨(`X).toString⟩ then
        Forward.cellOf d (s.readMem ⟨"x"⟩ a.offset)
      else if a.space = .global 0 ∧ a.region = ⟨(`W).toString⟩ then
        Forward.cellOf d (s.readMem ⟨"w"⟩ a.offset)
      else if a.space = .global 0 ∧ a.region = ⟨(`B).toString⟩ then
        Forward.cellOf d (s.readMem ⟨"b"⟩ a.offset)
      else Forward.cellOf d 0 }

private theorem linFwdDistInit_loadedX (d : Forward.LinearDType)
    (gridM numKTiles blockM blockK : Nat) (s : BlockState) :
    Forward.LoadedX d (gridM := gridM) (numKTiles := numKTiles) (blockM := blockM) (blockK := blockK)
      (fun (r : Fin (gridM * blockM)) (k : Fin (numKTiles * blockK)) =>
        s.readMem ⟨"x"⟩ (r.val * (numKTiles * blockK) + k.val))
      (linFwdDistInit d s) := by
  intro r k
  simp [linFwdDistInit, Forward.addr]

private theorem linFwdDistInit_loadedW (d : Forward.LinearDType)
    (gridN numKTiles blockN blockK : Nat) (s : BlockState) :
    Forward.LoadedW d (gridN := gridN) (numKTiles := numKTiles) (blockN := blockN) (blockK := blockK)
      (fun (o : Fin (gridN * blockN)) (k : Fin (numKTiles * blockK)) =>
        s.readMem ⟨"w"⟩ (o.val * (numKTiles * blockK) + k.val))
      (linFwdDistInit d s) := by
  intro o k
  have hne : (`W).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  simp [linFwdDistInit, Forward.addr, hne]

private theorem linFwdDistInit_loadedBias (d : Forward.LinearDType)
    (gridN blockN : Nat) (hasBias : Bool) (s : BlockState) :
    Forward.LoadedBias d (gridN := gridN) (blockN := blockN)
      (if hasBias then some (fun (o : Fin (gridN * blockN)) => s.readMem ⟨"b"⟩ o.val) else none)
      (linFwdDistInit d s) := by
  intro b hb o
  have h1 : (`B).toString ≠ (`X).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  have h2 : (`B).toString ≠ (`W).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  cases hc : hasBias <;> simp [hc] at hb
  subst hb
  simp [linFwdDistInit, Forward.addr, h1, h2]

/-- Check representability of all Linear forward inputs under `R` (always true at `R = .triv`). -/
def linFwdInputsExact (R : RoundingModel) (plan : CompiledForwardKernel) (s : BlockState) : Prop :=
  let M := plan.gridM * plan.blockM
  let N := plan.gridN * plan.blockN
  let K := plan.numKTiles * plan.blockK
  (∀ i : Fin (M * K), R.round plan.dtype.toFloatDType (s.readMem ⟨"x"⟩ i.val) = s.readMem ⟨"x"⟩ i.val) ∧
  (∀ i : Fin (N * K), R.round plan.dtype.toFloatDType (s.readMem ⟨"w"⟩ i.val) = s.readMem ⟨"w"⟩ i.val) ∧
  (plan.hasBias = Bool.true → plan.dtype ≠ .fp32 →
    ∀ i : Fin N, R.round .fp32 (s.readMem ⟨"b"⟩ i.val) = s.readMem ⟨"b"⟩ i.val)

/-- TileLang Linear forward `FrontendSemantics`: 100% AST-driven via `compileForwardProgram`
and `runForwardProgramGrid` (ZERO tag dispatch). -/
def tilelangLinearFwdFrontend : FrontendSemantics Program where
  inputs p :=
    match compileForwardProgram p with
    | .ok plan => if plan.hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩]
    | .error _ => []
  outputs _ := [⟨"y"⟩]
  run p R s :=
    match compileForwardProgram p with
    | .ok plan =>
      open Classical in
      if linFwdInputsExact R plan s then
        match (Forward.canonicalGrid plan.gridN plan.gridM).foldlM
            (fun acc coord => runCompiledForwardCta R plan coord.1.val coord.2.val acc)
            (linFwdDistInit plan.dtype s) with
        | some σ' =>
          some (projectVecOut s ⟨"y"⟩ `Y plan.dtype.toFloatDType
            ((plan.gridM * plan.blockM) * (plan.gridN * plan.blockN)) σ')
        | none => none
      else none
    | .error _ => none

private theorem parseAnnotate1D_eq (nm : Name) (a : Nat) (d : Forward.LinearDType) :
    parseAnnotate1D (.annotate nm (.list [.integer a]) d.toValue) = .ok (nm, a, d.toTileDType) := by
  cases d <;> rfl

private theorem parseAnnotate2D_fwd_eq (nm : Name) (a b : Nat) (d : Forward.LinearDType) :
    Backward.parseAnnotate2D (.annotate nm (.list [.integer a, .integer b]) d.toValue) =
      .ok (nm, a, b, d.toTileDType) := by
  cases d <;> rfl

private theorem parseEmpty2D_fwd_eq (nm : Name) (a b : Nat) (d : Forward.LinearDType) :
    Backward.parseEmpty2D (.assign (.variable nm)
      (.call `T.empty [.pos (.list [.integer a, .integer b]), .pos d.toValue])) =
      .ok (nm, a, b, d.toTileDType) := by
  cases d <;> rfl

private theorem parseSharedAlloc_fwd_eq (nm : Name) (a b : Nat) (d : Forward.LinearDType) :
    Backward.parseSharedAlloc (.assign (.variable nm)
      (.call `T.alloc_shared [.pos (.list [.integer a, .integer b]), .pos d.toValue])) =
      .ok (nm, [a, b], d.toTileDType) := by
  cases d <;> rfl

private theorem parseTileSlice2DVal_fwd_eq (buf v1 : Name) (b1 : Nat) (v2 : Name) (b2 : Nat) :
    Backward.parseTileSlice2DVal (Forward.tileSlice2D buf v1 b1 v2 b2) = .ok (buf, v1, b1, v2, b2) := by
  simp [Backward.parseTileSlice2DVal, Forward.tileSlice2D, Backward.parseTileSliceAxis,
    bind, Except.bind, pure, Except.pure]

private theorem tileDTypeToFwd_eq (d : Forward.LinearDType) :
    tileDTypeToFwd d.toTileDType = .ok d := by
  cases d <;> rfl

private theorem parseCopyStmt_fwd_eq (src dst : Value) :
    Backward.parseCopyStmt (.invoke `T.copy [.pos src, .pos dst]) = .ok (src, dst) := by
  have h : Statement.tileOp (.invoke `T.copy [.pos src, .pos dst]) =
      .ok ⟨`T.copy, [(`src, some src), (`dst, some dst)]⟩ := by with_unfolding_all rfl
  simp only [Backward.parseCopyStmt, h, TileOpCall.operand?, List.lookup,
    show (`dst == `src) = Bool.false by decide, beq_self_eq_true, Option.join,
    bind, Except.bind, pure, Except.pure, ↓reduceIte]
  rfl

private theorem parseClearStmt_fwd_eq (nm : Name) :
    Backward.parseClearStmt (.invoke `T.clear [.pos (.ident nm)]) = .ok nm := by
  have h : Statement.tileOp (.invoke `T.clear [.pos (.ident nm)]) =
      .ok ⟨`T.clear, [(`buffer, some (.ident nm))]⟩ := by with_unfolding_all rfl
  simp only [Backward.parseClearStmt, h, TileOpCall.operand?, List.lookup,
    beq_self_eq_true, Option.join, Backward.parseIdentVal,
    bind, Except.bind, pure, Except.pure, ↓reduceIte]
  rfl

private theorem parseGemmStmt_fwd_transB :
    Backward.parseGemmStmt (.invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared),
        .pos (.ident `C_local), .keyword `transpose_B (.boolean Bool.true)]) =
      .ok (`A_shared, `B_shared, `C_local, Bool.false, Bool.true, Bool.false) := by
  with_unfolding_all rfl

private theorem parseGemmStmt_fwd_noTrans :
    Backward.parseGemmStmt (.invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared),
        .pos (.ident `C_local)]) =
      .ok (`A_shared, `B_shared, `C_local, Bool.false, Bool.false, Bool.false) := by
  with_unfolding_all rfl

/-- Exact AST compilation theorem for landed `Forward.forwardKernel` (both `hasBias = false` and `true`). -/
theorem compileForwardProgram_forwardKernel
    {gridM gridN numKTiles blockM blockN blockK numStages : Nat} (d : Forward.LinearDType)
    (hasBias : Bool)
    (hBM : 0 < blockM) (hBN : 0 < blockN) (hBK : 0 < blockK)
    (hNBound : gridN * blockN < 2 ^ 31) (hMBound : blockM < 2 ^ 31) :
    compileForwardProgram (Forward.forwardKernel (gridM * blockM) (gridN * blockN) (numKTiles * blockK)
      blockM blockN blockK numStages d hasBias) =
    .ok { gridM := gridM, gridN := gridN, numKTiles := numKTiles,
          blockM := blockM, blockN := blockN, blockK := blockK,
          numStages := numStages, dtype := d, hasBias := hasBias,
          transA := Bool.false, transB := Bool.true, clearAccum := Bool.false } := by
  have hmode : (Forward.forwardKernel (gridM * blockM) (gridN * blockN) (numKTiles * blockK)
      blockM blockN blockK numStages d hasBias).mode = .tileLang := by
    cases hasBias <;> rfl
  have hfm := Forward.forwardKernel_fastMath (gridM * blockM) (gridN * blockN) (numKTiles * blockK)
    blockM blockN blockK numStages d hasBias
  have hacc := Forward.forwardKernel_accepted (gridM * blockM) (gridN * blockN) (numKTiles * blockK)
    blockM blockN blockK numStages d hasBias
  unfold compileForwardProgram
  rw [hmode, hfm, hacc]
  have hmeq : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  have hbm0 : (blockM == 0) = Bool.false := beq_false_of_ne (Nat.ne_of_gt hBM)
  have hbn0 : (blockN == 0) = Bool.false := beq_false_of_ne (Nat.ne_of_gt hBN)
  have hbk0 : (blockK == 0) = Bool.false := beq_false_of_ne (Nat.ne_of_gt hBK)
  have hmodM : (gridM * blockM % blockM == 0) = Bool.true := by simp [Nat.mul_mod_left]
  have hmodN : (gridN * blockN % blockN == 0) = Bool.true := by simp [Nat.mul_mod_left]
  have hmodK : (numKTiles * blockK % blockK == 0) = Bool.true := by simp [Nat.mul_mod_left]
  have hdivM : gridM * blockM / blockM = gridM := Nat.mul_div_cancel _ hBM
  have hdivN : gridN * blockN / blockN = gridN := Nat.mul_div_cancel _ hBN
  have hdivK : numKTiles * blockK / blockK = numKTiles := Nat.mul_div_cancel _ hBK
  cases hasBias
  · dsimp only [Forward.forwardKernel, Forward.forwardBody, Forward.gemmKLoopBody]
    simp only [hmeq, bne, beq_self_eq_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      parseAnnotate2D_fwd_eq, parseEmpty2D_fwd_eq, parseSharedAlloc_fwd_eq,
      parseCopyStmt_fwd_eq, parseClearStmt_fwd_eq, parseGemmStmt_fwd_transB,
      parseTileSlice2DVal_fwd_eq, tileDTypeToFwd_eq,
      Backward.parseCeilDivVal, Backward.parseFragAlloc, Backward.parseNatList, Backward.parseNatVal,
      Backward.parseTileDType, Backward.parseIdentVal,
      hbm0, hbn0, hbk0, hmodM, hmodN, hmodK, hdivM, hdivN, hdivK,
      decide_eq_true hNBound, decide_eq_true hMBound,
      List.mapM_cons, List.mapM_nil, Bool.or_false, Bool.and_self,
      bind, Except.bind, pure, Except.pure]
  · dsimp only [Forward.forwardKernel, Forward.forwardBody, Forward.gemmKLoopBody]
    simp only [hmeq, checkBiasParallelStmt_eq, bne, beq_self_eq_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      parseAnnotate2D_fwd_eq, parseAnnotate1D_eq, parseEmpty2D_fwd_eq, parseSharedAlloc_fwd_eq,
      parseCopyStmt_fwd_eq, parseClearStmt_fwd_eq, parseGemmStmt_fwd_transB,
      parseTileSlice2DVal_fwd_eq, tileDTypeToFwd_eq,
      Backward.parseCeilDivVal, Backward.parseFragAlloc, Backward.parseNatList, Backward.parseNatVal,
      Backward.parseTileDType, Backward.parseIdentVal,
      hbm0, hbn0, hbk0, hmodM, hmodN, hmodK, hdivM, hdivN, hdivK,
      decide_eq_true hNBound, decide_eq_true hMBound,
      List.mapM_cons, List.mapM_nil, Bool.or_false, Bool.and_self,
      bind, Except.bind, pure, Except.pure]

/-- Lowering guards for TileLang Linear forward representability. -/
def linFwdGuards (plan : CompiledForwardKernel) : List Stmt :=
  let M := plan.gridM * plan.blockM
  let N := plan.gridN * plan.blockN
  let K := plan.numKTiles * plan.blockK
  [guardVecExact plan.dtype.toFloatDType ⟨"x"⟩ (M * K),
   guardVecExact plan.dtype.toFloatDType ⟨"w"⟩ (N * K)] ++
  if plan.hasBias && plan.dtype != Forward.LinearDType.fp32 then [guardVecExact .fp32 ⟨"b"⟩ N] else []

/-- TileLang Linear forward `Projection`: structurally accepts any AST-compiled forward plan
with standard GEMM flags (`transA = false`, `transB = true`, `clearAccum = false`) and lowers
to `matDotAlg` with representability guards and output rounding `plan.dtype.toFloatDType`. -/
def tilelangLinearFwdProjection : Projection tilelangLinearFwdFrontend where
  lower p :=
    match compileForwardProgram p with
    | .ok plan =>
      open Classical in
      if (plan.transA == Bool.false && plan.transB == Bool.true && plan.clearAccum == Bool.false) = Bool.true ∧
          0 < plan.blockM ∧ 0 < plan.blockN ∧ 0 < plan.blockK ∧
          plan.gridN * plan.blockN < 2 ^ 31 ∧ plan.blockM < 2 ^ 31 then
        let M := plan.gridM * plan.blockM
        let N := plan.gridN * plan.blockN
        let K := plan.numKTiles * plan.blockK
        some (matDotAlg (if plan.hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩])
          ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ M N K K 1 K 1 plan.hasBias
          (some plan.dtype.toFloatDType) (linFwdGuards plan))
      else none
    | .error _ => none
  ports := by
    intro p k hlow
    cases hc : compileForwardProgram p with
    | error _ => simp [hc] at hlow
    | ok plan =>
      simp only [hc] at hlow
      by_cases hfl : (plan.transA == Bool.false && plan.transB == Bool.true && plan.clearAccum == Bool.false) = Bool.true ∧
          0 < plan.blockM ∧ 0 < plan.blockN ∧ 0 < plan.blockK ∧
          plan.gridN * plan.blockN < 2 ^ 31 ∧ plan.blockM < 2 ^ 31
      · simp only [hfl, and_self, ↓reduceIte, Option.some.injEq] at hlow
        subst hlow
        refine ⟨?_, rfl⟩
        dsimp only [tilelangLinearFwdFrontend, matDotAlg]
        rw [hc]
      · simp only [hfl, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    cases hc : compileForwardProgram p with
    | error _ => simp [hc] at hlow
    | ok plan =>
      simp only [hc] at hlow
      by_cases hflAll : (plan.transA == Bool.false && plan.transB == Bool.true && plan.clearAccum == Bool.false) = Bool.true ∧
          0 < plan.blockM ∧ 0 < plan.blockN ∧ 0 < plan.blockK ∧
          plan.gridN * plan.blockN < 2 ^ 31 ∧ plan.blockM < 2 ^ 31
      · simp only [hflAll, and_self, ↓reduceIte, Option.some.injEq] at hlow
        subst hlow
        rcases hflAll with ⟨hfl, hBM, hBN, hBK, hNBound, hMBound⟩
        let M := plan.gridM * plan.blockM
        let N := plan.gridN * plan.blockN
        let K := plan.numKTiles * plan.blockK
        have hCtaEq : ∀ bx by_ σ,
            runCompiledForwardCta R plan bx by_ σ =
              Forward.runLinearCtaPipelined R plan.gridN plan.numKTiles plan.blockM plan.blockN
                plan.blockK plan.numStages plan.dtype plan.hasBias bx by_ σ := by
          intro bx by_ σ
          unfold runCompiledForwardCta
          simp only [hfl, ↓reduceIte]
        by_cases hEx : linFwdInputsExact R plan s
        · rcases hEx with ⟨hExX, hExW, hExB⟩
          obtain ⟨s1, hG1, hM1⟩ := stepStmtR_guardVecExact_ok R plan.dtype.toFloatDType ⟨"x"⟩ (M * K) s hExX
          obtain ⟨s2, hG2, hM2⟩ := stepStmtR_guardVecExact_ok R plan.dtype.toFloatDType ⟨"w"⟩ (N * K) s1
            (fun i => by simpa [BlockState.readMem, hM1] using hExW i)
          have hGuards : ∃ sG, stepStmtsR R (linFwdGuards plan) s = some sG ∧ sG.mem = s.mem := by
            unfold linFwdGuards
            dsimp only [M, N, K] at hG1 hG2
            by_cases hbf : (plan.hasBias && plan.dtype != Forward.LinearDType.fp32) = Bool.true
            · simp only [hbf, ↓reduceIte, List.cons_append, List.nil_append]
              rcases Bool.and_eq_true_iff.mp hbf with ⟨hhb, hne⟩
              have hne' : plan.dtype ≠ Forward.LinearDType.fp32 := bne_iff_ne.mp hne
              obtain ⟨s3, hG3, hM3⟩ := stepStmtR_guardVecExact_ok R .fp32 ⟨"b"⟩ (plan.gridN * plan.blockN) s2
                (fun i => by simpa [BlockState.readMem, hM2, hM1] using hExB hhb hne' i)
              refine ⟨s3, ?_, hM3.trans (hM2.trans hM1)⟩
              simp only [stepStmtsR, hG1, hG2, hG3]
            · simp only [hbf, Bool.false_eq_true, ↓reduceIte, List.append_nil]
              refine ⟨s2, ?_, hM2.trans hM1⟩
              simp only [stepStmtsR, hG1, hG2]
          rcases hGuards with ⟨sG, hGExec, hGMem⟩
          obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
            matDotRowLoop_spec R ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ M N K K 1 K 1 plan.hasBias
              (some plan.dtype.toFloatDType) (by decide) (by decide) (by decide) s 0 (Nat.zero_le M) sG
              (fun o => congrFun (congrFun hGMem _) o)
              (fun o => congrFun (congrFun hGMem _) o)
              (fun o => congrFun (congrFun hGMem _) o)
          have hExecAlg : execR R (matDotAlg (if plan.hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩])
              ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ M N K K 1 K 1 plan.hasBias
              (some plan.dtype.toFloatDType) (linFwdGuards plan)) s = some F1 := by
            unfold execR matDotAlg
            rw [stepStmtsR_append, hGExec]
            simp only [Option.bind, stepStmtsR, stepStmtR, hLoop1]
          let x : Matrix M K := fun r j => s.readMem ⟨"x"⟩ (r.val * K + j.val)
          let w : Matrix N K := fun o j => s.readMem ⟨"w"⟩ (o.val * K + j.val)
          let biasOpt : Option (Fin N → ℝ) :=
            if plan.hasBias then some (fun o => s.readMem ⟨"b"⟩ o.val) else none
          have hBiasSome : biasOpt.isSome = plan.hasBias := by dsimp only [biasOpt]; cases plan.hasBias <;> rfl
          have hRoundX : ∀ r k, R.round plan.dtype.toFloatDType (x r k) = x r k := fun r k =>
            hExX ⟨r.val * K + k.val, by
              have : r.val * K + k.val < (r.val + 1) * K := by rw [Nat.add_mul, Nat.one_mul]; omega
              exact lt_of_lt_of_le this (Nat.mul_le_mul_right K r.isLt)⟩
          have hRoundW : ∀ o k, R.round plan.dtype.toFloatDType (w o k) = w o k := fun o k =>
            hExW ⟨o.val * K + k.val, by
              have : o.val * K + k.val < (o.val + 1) * K := by rw [Nat.add_mul, Nat.one_mul]; omega
              exact lt_of_lt_of_le this (Nat.mul_le_mul_right K o.isLt)⟩
          have hRoundB : ∀ b, biasOpt = some b → ∀ o, plan.dtype ≠ .fp32 → R.round .fp32 (b o) = b o := by
            intro b hb o hne
            dsimp only [biasOpt] at hb
            cases hp : plan.hasBias <;> simp [hp] at hb
            subst hb; exact hExB hp hne o
          obtain ⟨σFinal, hTileRun, hTileOut, _⟩ :=
            Forward.linear_forward_grid_canonical R plan.gridM plan.gridN plan.numKTiles
              plan.blockM plan.blockN plan.blockK plan.numStages plan.dtype
              hBM hBN hNBound hMBound plan.hasBias biasOpt hBiasSome x w
              (linFwdDistInit plan.dtype s)
              (linFwdDistInit_loadedX plan.dtype plan.gridM plan.numKTiles plan.blockM plan.blockK s)
              (linFwdDistInit_loadedW plan.dtype plan.gridN plan.numKTiles plan.blockN plan.blockK s)
              (linFwdDistInit_loadedBias plan.dtype plan.gridN plan.blockN plan.hasBias s)
              hRoundX hRoundW hRoundB
          have hGridEq : (Forward.canonicalGrid plan.gridN plan.gridM).foldlM
              (fun acc coord => runCompiledForwardCta R plan coord.1.val coord.2.val acc)
              (linFwdDistInit plan.dtype s) = some σFinal := by
            have hfn : (fun acc (coord : Fin plan.gridN × Fin plan.gridM) =>
                runCompiledForwardCta R plan coord.1.val coord.2.val acc) =
              (fun acc (coord : Fin plan.gridN × Fin plan.gridM) =>
                Forward.runLinearCtaPipelined R plan.gridN plan.numKTiles plan.blockM plan.blockN
                  plan.blockK plan.numStages plan.dtype plan.hasBias coord.1.val coord.2.val acc) := by
              funext acc coord; exact hCtaEq coord.1.val coord.2.val acc
            rw [hfn]; exact hTileRun
          have hSrc : tilelangLinearFwdFrontend.run p R s =
              some (projectVecOut s ⟨"y"⟩ `Y plan.dtype.toFloatDType (M * N) σFinal) := by
            dsimp only [tilelangLinearFwdFrontend]
            rw [hc]; dsimp only
            simp only [show linFwdInputsExact R plan s from ⟨hExX, hExW, hExB⟩, ↓reduceIte, hGridEq]
            rfl
          dsimp only [M, N, K] at hExecAlg hSrc
          rw [hExecAlg, hSrc]
          simp only [Option.map_some, Option.some.injEq]
          funext reg off
          by_cases hhit : reg = ⟨"y"⟩ ∧ off < M * N
          · rcases hhit with ⟨rfl, hoff⟩
            have hNPos : 0 < N := by
              by_cases hN0 : N = 0
              · rw [hN0, Nat.mul_zero] at hoff; omega
              · omega
            have hr : off / N < M := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
            have hc' : off % N < N := Nat.mod_lt off hNPos
            have hoEq : off = (off / N) * N + (off % N) := by
              rw [Nat.mul_comm]; exact (Nat.div_add_mod off N).symm
            have h1 := hOut1 (off / N) (off % N) (Nat.zero_le _) hr hc'
            rw [← hoEq] at h1; rw [h1]
            unfold projectVecOut
            have hoff' : off < plan.gridM * plan.blockM * (plan.gridN * plan.blockN) := hoff
            simp only [hoff', and_self, ↓reduceIte]
            have h2 := hTileOut ⟨off / N, hr⟩ ⟨off % N, hc'⟩
            rw [← hoEq] at h2
            change MemCell.real _ = MemCell.of .real (readFloat plan.dtype.toFloatDType (σFinal.cell (Forward.addr `Y off)))
            rw [h2, storeCell_readFloat]
            change MemCell.of .real (some (R.round plan.dtype.toFloatDType _)) =
              MemCell.of .real (some (R.round plan.dtype.toFloatDType _))
            congr 3
            unfold forward
            dsimp only [biasOpt, x, w, M, N, K]
            cases hp : plan.hasBias <;> simp [hp, Nat.mul_one]
          · have hmiss1 : reg ≠ ⟨"y"⟩ ∨ ∀ r c, 0 ≤ r → r < M → c < N → off ≠ r * N + c := by
              by_cases hr : reg = ⟨"y"⟩
              · exact Or.inr fun r c _ hrM hcN heq => hhit ⟨hr, by
                  rw [heq]; have : r * N + c < (r + 1) * N := by rw [Nat.add_mul, Nat.one_mul]; omega
                  exact lt_of_lt_of_le this (Nat.mul_le_mul_right N hrM)⟩
              · exact Or.inl hr
            rw [hFrame1 reg off hmiss1, hGMem]
            unfold projectVecOut
            have hhit' : ¬ (reg = ⟨"y"⟩ ∧ off < plan.gridM * plan.blockM * (plan.gridN * plan.blockN)) := hhit
            simp only [hhit', ↓reduceIte]
        · have hGFail : stepStmtsR R (linFwdGuards plan) s = none := by
            unfold linFwdGuards
            by_cases hX : ∀ i : Fin (M * K), R.round plan.dtype.toFloatDType (s.readMem ⟨"x"⟩ i.val) = s.readMem ⟨"x"⟩ i.val
            · obtain ⟨s1, hG1, hM1⟩ := stepStmtR_guardVecExact_ok R plan.dtype.toFloatDType ⟨"x"⟩ (M * K) s hX
              by_cases hW : ∀ i : Fin (N * K), R.round plan.dtype.toFloatDType (s.readMem ⟨"w"⟩ i.val) = s.readMem ⟨"w"⟩ i.val
              · obtain ⟨s2, hG2, hM2⟩ := stepStmtR_guardVecExact_ok R plan.dtype.toFloatDType ⟨"w"⟩ (N * K) s1
                  (fun i => by simpa [BlockState.readMem, hM1] using hW i)
                have hNotB : ¬ (plan.hasBias = Bool.true → plan.dtype ≠ .fp32 →
                    ∀ i : Fin N, R.round .fp32 (s.readMem ⟨"b"⟩ i.val) = s.readMem ⟨"b"⟩ i.val) :=
                  fun hB => hEx ⟨hX, hW, hB⟩
                push Not at hNotB
                rcases hNotB with ⟨hhb, hne, iBad, hBad⟩
                have hbf : (plan.hasBias && plan.dtype != Forward.LinearDType.fp32) = Bool.true := by
                  simp [hhb, bne_iff_ne.mpr hne]
                simp only [hbf, ↓reduceIte]
                have hG3 := stepStmtR_guardVecExact_fail R .fp32 ⟨"b"⟩ N s2 (fun hall =>
                  hBad (by simpa [BlockState.readMem, hM2, hM1] using hall iBad))
                dsimp only [M, N, K] at hG1 hG2 hG3
                simp only [List.cons_append, List.nil_append, stepStmtsR, hG1, hG2, hG3, Option.bind]
              · have hG2 := stepStmtR_guardVecExact_fail R plan.dtype.toFloatDType ⟨"w"⟩ (N * K) s1 (fun hall =>
                  hW (fun i => by simpa [BlockState.readMem, hM1] using hall i))
                dsimp only [M, N, K] at hG1 hG2
                rw [stepStmtsR_append]; simp only [stepStmtsR, hG1, hG2, Option.bind]
            · have hG1 := stepStmtR_guardVecExact_fail R plan.dtype.toFloatDType ⟨"x"⟩ (M * K) s hX
              dsimp only [M, N, K] at hG1
              rw [stepStmtsR_append]; simp only [stepStmtsR, hG1, Option.bind]
          have hExecAlg : execR R (matDotAlg (if plan.hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩])
              ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ M N K K 1 K 1 plan.hasBias
              (some plan.dtype.toFloatDType) (linFwdGuards plan)) s = none := by
            unfold execR matDotAlg
            rw [stepStmtsR_append, hGFail]; rfl
          have hSrc : tilelangLinearFwdFrontend.run p R s = none := by
            dsimp only [tilelangLinearFwdFrontend]
            rw [hc]; dsimp only
            simp [hEx]
          dsimp only [M, N, K] at hExecAlg
          rw [hExecAlg, hSrc]
      · simp only [hflAll, ↓reduceIte] at hlow; cases hlow

/-- **Headline Theorem 3a (Linear Forward, Frozen V2.1 `CrossFrontendEquiv`):**
Landed Triton `Linear.Triton.Kernel.forward` and landed TileLang
`Linear.TileLang.Forward.forwardKernel` (`#204`) are cross-frontend equivalent
(`original ≡[.triv] candidate`) through the shared base for EVERY storage dtype
`d : Forward.LinearDType`, EVERY `numStages : Nat`, BOTH `hasBias ∈ {false, true}`,
every positive tiled geometry `(gridM, gridN, numKTiles, blockM, blockN, blockK)` with
`numKTiles * blockK ≤ BLOCK`, and every `BlockState`. -/
theorem linear_forward_crossFrontend_equiv
    {gridM gridN numKTiles blockM blockN blockK numStages BLOCK : Nat}
    (d : Forward.LinearDType) (hasBias : Bool)
    (hBM : 0 < blockM) (hBN : 0 < blockN) (hBK : 0 < blockK)
    (hNBound : gridN * blockN < 2 ^ 31) (hMBound : blockM < 2 ^ 31)
    (hCover : numKTiles * blockK ≤ BLOCK)
    (s : BlockState) :
    CrossFrontendEquiv tritonLinearFwdProjection tilelangLinearFwdProjection
      ⟨gridM * blockM, gridN * blockN, numKTiles * blockK, BLOCK, hasBias⟩
      (Forward.forwardKernel (gridM * blockM) (gridN * blockN) (numKTiles * blockK)
        blockM blockN blockK numStages d hasBias) .triv s := by
  let M := gridM * blockM
  let N := gridN * blockN
  let K := numKTiles * blockK
  let plan : CompiledForwardKernel :=
    { gridM := gridM, gridN := gridN, numKTiles := numKTiles,
      blockM := blockM, blockN := blockN, blockK := blockK,
      numStages := numStages, dtype := d, hasBias := hasBias,
      transA := Bool.false, transB := Bool.true, clearAccum := Bool.false }
  have hComp := compileForwardProgram_forwardKernel (gridM := gridM) (gridN := gridN)
    (numKTiles := numKTiles) (numStages := numStages) d hasBias hBM hBN hBK hNBound hMBound
  have hL : tritonLinearFwdProjection.lower ⟨M, N, K, BLOCK, hasBias⟩ =
      some (matDotAlg (if hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩])
        ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ M N K K 1 K 1 hasBias none []) := by
    change (if K ≤ BLOCK then _ else none) = _
    dsimp only [K]; simp only [hCover, ↓reduceIte]
  have hR : tilelangLinearFwdProjection.lower (Forward.forwardKernel M N K blockM blockN blockK numStages d hasBias) =
      some (matDotAlg (if hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩])
        ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ M N K K 1 K 1 hasBias (some d.toFloatDType) (linFwdGuards plan)) := by
    dsimp only [tilelangLinearFwdProjection]
    rw [hComp]; dsimp only
    simp only [hBM, hBN, hBK, hNBound, hMBound, beq_self_eq_true, Bool.and_self, and_self, ↓reduceIte]
    rfl
  obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
    matDotRowLoop_spec .triv ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ M N K K 1 K 1 hasBias none
      (by decide) (by decide) (by decide) s 0 (Nat.zero_le M) s
      (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  have hA1 : execR .triv (matDotAlg (if hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩])
      ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ M N K K 1 K 1 hasBias none []) s = some F1 := by
    unfold execR matDotAlg; simp only [List.nil_append, stepStmtsR, stepStmtR, hLoop1, Option.bind]
  obtain ⟨s1, hG1, hM1⟩ := stepStmtR_guardVecExact_ok .triv d.toFloatDType ⟨"x"⟩ (M * K) s (fun _ => rfl)
  obtain ⟨s2, hG2, hM2⟩ := stepStmtR_guardVecExact_ok .triv d.toFloatDType ⟨"w"⟩ (N * K) s1 (fun _ => rfl)
  have hGuards : ∃ sG, stepStmtsR .triv (linFwdGuards plan) s = some sG ∧ sG.mem = s.mem := by
    unfold linFwdGuards
    dsimp only [plan]
    dsimp only [M, N, K] at hG1 hG2
    by_cases hbf : (hasBias && d != Forward.LinearDType.fp32) = Bool.true
    · simp only [hbf, ↓reduceIte, List.cons_append, List.nil_append]
      obtain ⟨s3, hG3, hM3⟩ := stepStmtR_guardVecExact_ok .triv .fp32 ⟨"b"⟩ (gridN * blockN) s2 (fun _ => rfl)
      exact ⟨s3, by simp only [stepStmtsR, hG1, hG2, hG3, Option.bind], hM3.trans (hM2.trans hM1)⟩
    · simp only [hbf, Bool.false_eq_true, ↓reduceIte, List.append_nil]
      exact ⟨s2, by simp only [stepStmtsR, hG1, hG2, Option.bind], hM2.trans hM1⟩
  rcases hGuards with ⟨sG, hGExec, hGMem⟩
  obtain ⟨F2, hLoop2, hOut2, hFrame2⟩ :=
    matDotRowLoop_spec .triv ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ M N K K 1 K 1 hasBias (some d.toFloatDType)
      (by decide) (by decide) (by decide) s 0 (Nat.zero_le M) sG
      (fun o => congrFun (congrFun hGMem _) o)
      (fun o => congrFun (congrFun hGMem _) o)
      (fun o => congrFun (congrFun hGMem _) o)
  have hA2 : execR .triv (matDotAlg (if hasBias then [⟨"x"⟩, ⟨"w"⟩, ⟨"b"⟩] else [⟨"x"⟩, ⟨"w"⟩])
      ⟨"x"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"y"⟩ M N K K 1 K 1 hasBias (some d.toFloatDType) (linFwdGuards plan)) s = some F2 := by
    unfold execR matDotAlg
    rw [stepStmtsR_append, hGExec]; simp only [Option.bind, stepStmtsR, stepStmtR, hLoop2]
  have hIn : tritonLinearFwdFrontend.inputs ⟨M, N, K, BLOCK, hasBias⟩ =
      tilelangLinearFwdFrontend.inputs (Forward.forwardKernel M N K blockM blockN blockK numStages d hasBias) := by
    dsimp only [tritonLinearFwdFrontend, tilelangLinearFwdFrontend]
    rw [hComp]
  refine crossFrontendEquiv_of_execR_agree tritonLinearFwdProjection tilelangLinearFwdProjection
    ⟨M, N, K, BLOCK, hasBias⟩
    (Forward.forwardKernel M N K blockM blockN blockK numStages d hasBias)
    .triv s hL hR hIn rfl hA1 hA2 ?_
  intro idx off
  have hOutName : (tritonLinearFwdFrontend.outputs ⟨M, N, K, BLOCK, hasBias⟩).get idx = ⟨"y"⟩ := by
    fin_cases idx; rfl
  rw [hOutName]
  by_cases hhit : ∃ r < M, ∃ c < N, off = r * N + c
  · rcases hhit with ⟨r, hr, c, hc, rfl⟩
    rw [hOut1 r c (Nat.zero_le _) hr hc, hOut2 r c (Nat.zero_le _) hr hc]; rfl
  · have hmiss : (⟨"y"⟩ : RegionName) ≠ ⟨"y"⟩ ∨ ∀ r c, 0 ≤ r → r < M → c < N → off ≠ r * N + c :=
      Or.inr fun r c _ hr hc heq => hhit ⟨r, hr, c, hc, heq⟩
    rw [hFrame1 ⟨"y"⟩ off hmiss, hFrame2 ⟨"y"⟩ off hmiss, hGMem]

/-! ### Discriminating Universal (`∀ P₂`) Negative Control 3a: Forward Untransposed `W` (`transpose_B = False`) -/

/-- Live AST mutation of `Forward.forwardKernel ... false` dropping `transpose_B = True`
(same ports `[X, W] → [Y]`, same `T.Kernel` grid and shared/fragment shapes). -/
def forwardNoTransWKernel (m n k blockM blockN blockK numStages : Nat) (d : Forward.LinearDType) :
    Program :=
  let gridArgs : List Argument :=
    [ .pos (.call `T.ceildiv [.pos (.integer n), .pos (.integer blockN)]),
      .pos (.call `T.ceildiv [.pos (.integer m), .pos (.integer blockM)]),
      .keyword `threads (.integer 128) ]
  let badLoopBody : List Statement :=
    [ .invoke `T.copy [.pos (Forward.tileSlice2D `X `by blockM `k blockK), .pos (.ident `A_shared)],
      .invoke `T.copy [.pos (Forward.tileSlice2D `W `bx blockN `k blockK), .pos (.ident `B_shared)],
      .invoke `T.gemm [.pos (.ident `A_shared), .pos (.ident `B_shared), .pos (.ident `C_local)] ]
  let badBody : List Statement :=
    [ .assign (.variable `A_shared) (.call `T.alloc_shared [.pos (.list [.integer blockM, .integer blockK]), .pos d.toValue]),
      .assign (.variable `B_shared) (.call `T.alloc_shared [.pos (.list [.integer blockN, .integer blockK]), .pos d.toValue]),
      .assign (.variable `C_local) (.call `T.alloc_fragment [.pos (.list [.integer blockM, .integer blockN]), .pos (.ident `T.float32)]),
      .invoke `T.clear [.pos (.ident `C_local)],
      .loop [`k] `T.Pipelined
        [.pos (.call `T.ceildiv [.pos (.integer k), .pos (.integer blockK)]),
         .keyword `num_stages (.integer numStages)]
        badLoopBody,
      .invoke `T.copy [.pos (.ident `C_local), .pos (Forward.tileSlice2D `Y `by blockM `bx blockN)] ]
  { Forward.forwardNoBiasTemplate with
    definition := .direct ⟨`linear_forward_nobias, [.required `X, .required `W], [
      .annotate `X (.list [.integer m, .integer k]) d.toValue,
      .annotate `W (.list [.integer n, .integer k]) d.toValue,
      .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos d.toValue]),
      .kernel gridArgs [`bx, `by] badBody,
      .ret (.ident `Y)
    ]⟩ }

/-- **Discriminating Universal (`∀ P₂`) Negative Control 3a (Linear Forward):**
Dropping `transpose_B = True` from `linear_forward_nobias` on non-square tiles (`blockN = 1 ≠ 2 = blockK`)
compiles via live `compileForwardProgram` to `transB = false` and fails `gemmDims? = none`,
refuting frozen V2.1 `CrossFrontendEquiv` for EVERY `Projection P₂` of `tilelangLinearFwdFrontend`
on every `BlockState` (while `forwardKernel 1 1 2 1 1 2 0 d false` passes on the exact same state). -/
theorem neg_linear_forward_untransposed_w_not_crossFrontend (BLOCK : Nat) (d : Forward.LinearDType)
    (s : BlockState) :
    ∀ P₂ : Projection tilelangLinearFwdFrontend,
      ¬ CrossFrontendEquiv tritonLinearFwdProjection P₂
          ⟨1, 1, 2, BLOCK, Bool.false⟩ (forwardNoTransWKernel 1 1 2 1 1 2 0 d) .triv s := by
  have hComp : compileForwardProgram (forwardNoTransWKernel 1 1 2 1 1 2 0 d) =
      .ok { gridM := 1, gridN := 1, numKTiles := 1, blockM := 1, blockN := 1, blockK := 2,
            numStages := 0, dtype := d, hasBias := Bool.false,
            transA := Bool.false, transB := Bool.false, clearAccum := Bool.false } := by
    have hacc : (forwardNoTransWKernel 1 1 2 1 1 2 0 d).accepted = Bool.true := by
      cases d <;> with_unfolding_all rfl
    have hmeq : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
    unfold compileForwardProgram
    rw [hacc]
    dsimp only [forwardNoTransWKernel, Forward.forwardNoBiasTemplate]
    simp only [hmeq, bne, beq_self_eq_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      parseAnnotate2D_fwd_eq, parseEmpty2D_fwd_eq, parseSharedAlloc_fwd_eq,
      parseCopyStmt_fwd_eq, parseClearStmt_fwd_eq, parseGemmStmt_fwd_noTrans,
      parseTileSlice2DVal_fwd_eq, tileDTypeToFwd_eq,
      Backward.parseCeilDivVal, Backward.parseFragAlloc, Backward.parseNatList, Backward.parseNatVal,
      Backward.parseTileDType, Backward.parseIdentVal,
      List.mapM_cons, List.mapM_nil, Bool.or_false, Bool.and_self,
      bind, Except.bind, pure, Except.pure]
    cases d <;> rfl
  have hRightNone : tilelangLinearFwdFrontend.run (forwardNoTransWKernel 1 1 2 1 1 2 0 d) .triv s = none := by
    dsimp only [tilelangLinearFwdFrontend]
    rw [hComp]; dsimp only
    have hEx : linFwdInputsExact .triv
        { gridM := 1, gridN := 1, numKTiles := 1, blockM := 1, blockN := 1, blockK := 2,
          numStages := 0, dtype := d, hasBias := Bool.false,
          transA := Bool.false, transB := Bool.false, clearAccum := Bool.false } s :=
      ⟨fun _ => rfl, fun _ => rfl, fun h _ _ => by cases h⟩
    simp only [hEx, ↓reduceIte]
    have hgrid : Forward.canonicalGrid 1 1 = [(⟨0, by omega⟩, ⟨0, by omega⟩)] := rfl
    rw [hgrid]
    simp only [List.foldlM_cons, List.foldlM_nil]
    have hCtaNone : runCompiledForwardCta .triv
        { gridM := 1, gridN := 1, numKTiles := 1, blockM := 1, blockN := 1, blockK := 2,
          numStages := 0, dtype := d, hasBias := Bool.false,
          transA := Bool.false, transB := Bool.false, clearAccum := Bool.false }
        0 0 (linFwdDistInit d s) = none := by
      unfold runCompiledForwardCta
      simp only [Bool.false_eq_true, Bool.and_false, ↓reduceIte, List.range_one, List.foldl_cons, List.foldl_nil]
      set sGemm := runContractOpt (gemmContract supportConservative (.cta (Forward.linearCta 0 0))
        { base := Forward.sharedAddr (Forward.linearCta 0 0) `A_shared 0, axes := denseAxes [1, 2], dtype := d.toTileDType }
        { base := Forward.sharedAddr (Forward.linearCta 0 0) `B_shared 0, axes := denseAxes [1, 2], dtype := d.toTileDType }
        (Forward.accumC 1 1 0 0)
        ({ base := Forward.sharedAddr (Forward.linearCta 0 0) `A_shared 0, axes := denseAxes [1, 2], dtype := d.toTileDType } : Expr.Region).extents
        ({ base := Forward.sharedAddr (Forward.linearCta 0 0) `B_shared 0, axes := denseAxes [1, 2], dtype := d.toTileDType } : Expr.Region).extents
        (Forward.accumC 1 1 0 0).extents Bool.false Bool.false Bool.false)
        (runContractOpt (copyContract .triv (.cta (Forward.linearCta 0 0))
          (Forward.tileW 1 1 2 d 0 0)
          { base := Forward.sharedAddr (Forward.linearCta 0 0) `B_shared 0, axes := denseAxes [1, 2], dtype := d.toTileDType })
          (runContractOpt (copyContract .triv (.cta (Forward.linearCta 0 0))
            (Forward.tileX 1 1 2 d 0 0)
            { base := Forward.sharedAddr (Forward.linearCta 0 0) `A_shared 0, axes := denseAxes [1, 2], dtype := d.toTileDType })
            ((clearContract (.cta (Forward.linearCta 0 0)) (Forward.accumC 1 1 0 0)).run (linFwdDistInit d s))))
      have hNone : sGemm = none := by
        dsimp only [sGemm]
        cases hAcc : runContractOpt (copyContract .triv (.cta (Forward.linearCta 0 0))
          (Forward.tileW 1 1 2 d 0 0)
          { base := Forward.sharedAddr (Forward.linearCta 0 0) `B_shared 0, axes := denseAxes [1, 2], dtype := d.toTileDType })
          (runContractOpt (copyContract .triv (.cta (Forward.linearCta 0 0))
            (Forward.tileX 1 1 2 d 0 0)
            { base := Forward.sharedAddr (Forward.linearCta 0 0) `A_shared 0, axes := denseAxes [1, 2], dtype := d.toTileDType })
            ((clearContract (.cta (Forward.linearCta 0 0)) (Forward.accumC 1 1 0 0)).run (linFwdDistInit d s))) with
        | none => rfl
        | some σ' =>
          simp only [runContractOpt, Option.bind_some]
          apply Contract.run_eq_none_of_not_pre
          intro hpre
          have hdim : (gemmDims?
            { base := Forward.sharedAddr (Forward.linearCta 0 0) `A_shared 0, axes := denseAxes [1, 2], dtype := d.toTileDType }
            { base := Forward.sharedAddr (Forward.linearCta 0 0) `B_shared 0, axes := denseAxes [1, 2], dtype := d.toTileDType }
            (Forward.accumC 1 1 0 0) Bool.false Bool.false).isSome = Bool.false := by
            simp [gemmDims?, Region.extents, denseAxes, Forward.accumC]
          simp [gemmContract, Contract.update, gemmAdmits, hdim] at hpre
      rw [hNone]; rfl
    rw [hCtaNone]; rfl
  exact not_crossFrontendEquiv_of_right_fails tritonLinearFwdProjection
    ⟨1, 1, 2, BLOCK, Bool.false⟩ (forwardNoTransWKernel 1 1 2 1 1 2 0 d) .triv s hRightNone

/-! ## Section 3: Family 3b — Linear Backward `dX = dY @ W` (`dxKernel`) -/

/-- Triton Linear backward `dX` program descriptor wrapping `Linear.Triton.Kernel.gradX`. -/
structure TritonLinDxProg where
  M : Nat
  N : Nat
  K : Nat
  BLOCK : Nat
  deriving DecidableEq, Repr

/-- Triton Linear backward `dX` `FrontendSemantics`. -/
def tritonLinearDxFrontend : FrontendSemantics TritonLinDxProg where
  inputs _ := [⟨"dy"⟩, ⟨"w"⟩]
  outputs _ := [⟨"dx"⟩]
  run p _R s :=
    if p.N ≤ p.BLOCK then
      runTriton2DGrid (VeriTile.NanoGPT.Linear.Triton.Kernel.gradX p.K p.N p.BLOCK) ⟨"dx"⟩ p.M p.K s
    else none

/-- Triton Linear backward `dX` `Projection`. -/
def tritonLinearDxProjection : Projection tritonLinearDxFrontend where
  lower p :=
    if p.N ≤ p.BLOCK then
      some (matDotAlg [⟨"dy"⟩, ⟨"w"⟩] ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ p.M p.K p.N p.N 1 1 p.K Bool.false none [])
    else none
  ports := by
    intro p k hlow
    by_cases h : p.N ≤ p.BLOCK
    · simp only [h, ↓reduceIte, Option.some.injEq] at hlow; subst hlow; exact ⟨rfl, rfl⟩
    · simp only [h, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    by_cases h : p.N ≤ p.BLOCK
    · simp only [h, ↓reduceIte, Option.some.injEq] at hlow; subst hlow
      let dy : Matrix p.M p.N := fun r o => s.readMem ⟨"dy"⟩ (r.val * p.N + o.val)
      let w : Matrix p.N p.K := fun o i => s.readMem ⟨"w"⟩ (o.val * p.K + i.val)
      obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
        matDotRowLoop_spec R ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ p.M p.K p.N p.N 1 1 p.K Bool.false none
          (by decide) (by decide) (by decide) s 0 (Nat.zero_le p.M) s
          (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
      have hExecAlg : execR R (matDotAlg [⟨"dy"⟩, ⟨"w"⟩] ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩
          p.M p.K p.N p.N 1 1 p.K Bool.false none []) s = some F1 := by
        unfold execR matDotAlg; simp only [List.nil_append, stepStmtsR, stepStmtR, hLoop1, Option.bind]
      obtain ⟨F2, hRun2, hOut2, hFrame2⟩ :=
        runTriton2DGrid_spec (VeriTile.NanoGPT.Linear.Triton.Kernel.gradX p.K p.N p.BLOCK) ⟨"dx"⟩ p.M p.K s
          (fun r i => gradX dy w r i)
          (fun r i => VeriTile.NanoGPT.Linear.Triton.gradX_correct _ dy w r i p.BLOCK h rfl rfl (fun _ _ => rfl) (fun _ _ => rfl))
      have hSrc : tritonLinearDxFrontend.run p R s = some F2 := by
        dsimp only [tritonLinearDxFrontend]; simp only [h, ↓reduceIte, hRun2]
      rw [hExecAlg, hSrc]; simp only [Option.map_some, Option.some.injEq]
      funext reg off
      by_cases hhit : reg = ⟨"dx"⟩ ∧ ∃ (r : Fin p.M) (i : Fin p.K), off = r.val * p.K + i.val
      · rcases hhit with ⟨rfl, r, i, rfl⟩
        rw [hOut1 r.val i.val (Nat.zero_le _) r.isLt i.isLt, hOut2 r i]
        congr 1; unfold gradX
        simp only [dy, w, Bool.false_eq_true, ↓reduceIte, add_zero, Nat.mul_one, Nat.add_comm i.val]
      · have hmiss1 : reg ≠ ⟨"dx"⟩ ∨ ∀ r c, 0 ≤ r → r < p.M → c < p.K → off ≠ r * p.K + c := by
          by_cases hr : reg = ⟨"dx"⟩
          · exact Or.inr fun r c _ hrM hcK heq => hhit ⟨hr, ⟨r, hrM⟩, ⟨c, hcK⟩, heq⟩
          · exact Or.inl hr
        have hmiss2 : reg ≠ ⟨"dx"⟩ ∨ ∀ (r : Fin p.M) (i : Fin p.K), off ≠ r.val * p.K + i.val := by
          by_cases hr : reg = ⟨"dx"⟩
          · exact Or.inr fun r i heq => hhit ⟨hr, r, i, heq⟩
          · exact Or.inl hr
        rw [hFrame1 reg off hmiss1, hFrame2 reg off hmiss2]
    · simp only [h, ↓reduceIte] at hlow; cases hlow

/-- Initialize rank-0 `DistState` from `BlockState` for TileLang Linear backward `dX` (`dy → dY`, `w → W`). -/
def linDxDistInit (d : Backward.LinearDType) (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 ∧ a.region = ⟨(`dY).toString⟩ then
        Backward.cellOf d (s.readMem ⟨"dy"⟩ a.offset)
      else if a.space = .global 0 ∧ a.region = ⟨(`W).toString⟩ then
        Backward.cellOf d (s.readMem ⟨"w"⟩ a.offset)
      else Backward.cellOf d 0 }

private theorem linDxDistInit_loadedDY (d : Backward.LinearDType) (M N : Nat) (s : BlockState) :
    Backward.LoadedMat `dY d (fun (r : Fin M) (o : Fin N) => s.readMem ⟨"dy"⟩ (r.val * N + o.val))
      (linDxDistInit d s) := by
  intro r o; simp [linDxDistInit, Backward.addr]

private theorem linDxDistInit_loadedW (d : Backward.LinearDType) (N K : Nat) (s : BlockState) :
    Backward.LoadedMat `W d (fun (o : Fin N) (i : Fin K) => s.readMem ⟨"w"⟩ (o.val * K + i.val))
      (linDxDistInit d s) := by
  intro o i
  have hne : (`W).toString ≠ (`dY).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  simp [linDxDistInit, Backward.addr, hne]

/-- TileLang Linear backward `dX` `FrontendSemantics`: reuses landed AST-driven
`Backward.compileGemmProgram` and `Backward.runGemmProgramGrid` directly (ZERO tag dispatch). -/
def tilelangLinearDxFrontend : FrontendSemantics Program where
  inputs _ := [⟨"dy"⟩, ⟨"w"⟩]
  outputs _ := [⟨"dx"⟩]
  run p R s :=
    match Backward.compileGemmProgram p with
    | .ok plan =>
      match tileDTypeToBwd plan.sliceC.dtype with
      | .ok d =>
        let M := plan.gridYTotal
        let N := plan.kTotal
        let K := plan.gridXTotal
        open Classical in
        if 0 < plan.gridXBlk ∧ 0 < plan.gridYBlk ∧ 0 < plan.kBlk ∧
            (∀ i : Fin (M * N), R.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val) ∧
            (∀ i : Fin (N * K), R.round d.toFloatDType (s.readMem ⟨"w"⟩ i.val) = s.readMem ⟨"w"⟩ i.val) then
          match Backward.runGemmProgramGrid R p
              (Backward.canonicalGrid2D (Params.ceilDiv K plan.gridXBlk) (Params.ceilDiv M plan.gridYBlk))
              (linDxDistInit d s) with
          | some σ' => some (projectVecOut s ⟨"dx"⟩ `dX d.toFloatDType (M * K) σ')
          | none => none
        else none
      | .error _ => none
    | .error _ => none

/-- TileLang Linear backward `dX` `Projection`. -/
def tilelangLinearDxProjection : Projection tilelangLinearDxFrontend where
  lower p :=
    match Backward.compileGemmProgram p with
    | .ok plan =>
      match tileDTypeToBwd plan.sliceC.dtype with
      | .ok d =>
        let M := plan.gridYTotal
        let N := plan.kTotal
        let K := plan.gridXTotal
        let bM := plan.gridYBlk
        let bN := plan.kBlk
        let bK := plan.gridXBlk
        open Classical in
        if 0 < bM ∧ 0 < bN ∧ 0 < bK ∧ 0 < K / bK ∧
            M % bM = 0 ∧ N % bN = 0 ∧ K % bK = 0 ∧
            plan = Backward.expectedDxPlan M N K bM bN bK plan.numStages d Bool.false then
          some (matDotAlg [⟨"dy"⟩, ⟨"w"⟩] ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ M K N N 1 1 K Bool.false
            (some d.toFloatDType)
            [guardVecExact d.toFloatDType ⟨"dy"⟩ (M * N), guardVecExact d.toFloatDType ⟨"w"⟩ (N * K)])
        else none
      | .error _ => none
    | .error _ => none
  ports := by
    intro p k hlow
    cases hc : Backward.compileGemmProgram p with
    | error _ => simp [hc] at hlow
    | ok plan =>
      simp only [hc] at hlow
      cases hd : tileDTypeToBwd plan.sliceC.dtype with
      | error _ => simp [hd] at hlow
      | ok d =>
        simp only [hd] at hlow
        split_ifs at hlow with hok
        · cases hlow; exact ⟨rfl, rfl⟩
  adequate := by
    intro p k hlow R s
    cases hc : Backward.compileGemmProgram p with
    | error _ => simp [hc] at hlow
    | ok plan =>
      simp only [hc] at hlow
      cases hd : tileDTypeToBwd plan.sliceC.dtype with
      | error _ => simp [hd] at hlow
      | ok d =>
        simp only [hd] at hlow
        split_ifs at hlow with hok
        · cases hlow
          rcases hok with ⟨hbM, hbN, hbK, hgridK, hdivM, hdivN, hdivK, hplanEq⟩
          let gridM := plan.gridYTotal / plan.gridYBlk
          let gridN := plan.kTotal / plan.kBlk
          let gridK := plan.gridXTotal / plan.gridXBlk
          have hMEq : gridM * plan.gridYBlk = plan.gridYTotal := by
            rw [Nat.mul_comm]; exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hdivM)
          have hNEq : gridN * plan.kBlk = plan.kTotal := by
            rw [Nat.mul_comm]; exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hdivN)
          have hKEq : gridK * plan.gridXBlk = plan.gridXTotal := by
            rw [Nat.mul_comm]; exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hdivK)
          have hGridEq : ∀ sched σ,
              Backward.runGemmProgramGrid R p sched σ =
                Backward.runGemmProgramGrid R
                  (Backward.dxKernel (gridM * plan.gridYBlk) (gridN * plan.kBlk) (gridK * plan.gridXBlk)
                    plan.gridYBlk plan.kBlk plan.gridXBlk plan.numStages d) sched σ := by
            intro sched σ
            have hCta : ∀ bx by_ σ',
                Backward.runGemmProgramCta R p bx by_ σ' =
                  Backward.runGemmProgramCta R
                    (Backward.dxKernel (gridM * plan.gridYBlk) (gridN * plan.kBlk) (gridK * plan.gridXBlk)
                      plan.gridYBlk plan.kBlk plan.gridXBlk plan.numStages d) bx by_ σ' := by
              intro bx by_ σ'
              unfold Backward.runGemmProgramCta
              rw [hc, Backward.compile_dxKernel_eq, hMEq, hNEq, hKEq, ← hplanEq]
            unfold Backward.runGemmProgramGrid
            congr 1; funext acc coord; rcases coord with ⟨bx, by_⟩
            cases acc <;> simp [Option.bind, hCta]
          by_cases hEx :
              (∀ i : Fin (plan.gridYTotal * plan.kTotal),
                R.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val) ∧
              (∀ i : Fin (plan.kTotal * plan.gridXTotal),
                R.round d.toFloatDType (s.readMem ⟨"w"⟩ i.val) = s.readMem ⟨"w"⟩ i.val)
          · rcases hEx with ⟨hExDY, hExW⟩
            obtain ⟨s1, hG1, hM1⟩ := stepStmtR_guardVecExact_ok R d.toFloatDType ⟨"dy"⟩ _ s hExDY
            obtain ⟨s2, hG2, hM2⟩ := stepStmtR_guardVecExact_ok R d.toFloatDType ⟨"w"⟩ _ s1
              (fun i => by simpa [BlockState.readMem, hM1] using hExW i)
            obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
              matDotRowLoop_spec R ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩
                plan.gridYTotal plan.gridXTotal plan.kTotal plan.kTotal 1 1 plan.gridXTotal Bool.false
                (some d.toFloatDType) (by decide) (by decide) (by decide) s 0 (Nat.zero_le _) s2
                (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
                (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
                (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
            have hExecAlg : execR R (matDotAlg [⟨"dy"⟩, ⟨"w"⟩] ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩
                plan.gridYTotal plan.gridXTotal plan.kTotal plan.kTotal 1 1 plan.gridXTotal Bool.false
                (some d.toFloatDType)
                [guardVecExact d.toFloatDType ⟨"dy"⟩ (plan.gridYTotal * plan.kTotal),
                 guardVecExact d.toFloatDType ⟨"w"⟩ (plan.kTotal * plan.gridXTotal)]) s = some F1 := by
              unfold execR matDotAlg
              simp only [List.cons_append, List.nil_append, stepStmtsR, hG1, hG2, stepStmtR, hLoop1, Option.bind]
            let dy : Matrix (gridM * plan.gridYBlk) (gridN * plan.kBlk) :=
              fun r o => s.readMem ⟨"dy"⟩ (r.val * (gridN * plan.kBlk) + o.val)
            let w : Matrix (gridN * plan.kBlk) (gridK * plan.gridXBlk) :=
              fun o i => s.readMem ⟨"w"⟩ (o.val * (gridK * plan.gridXBlk) + i.val)
            obtain ⟨σFinal, hTileRun, hTileOut, _⟩ :=
              Backward.linear_bwd_dx_grid_canonical R gridM gridN gridK
                plan.gridYBlk plan.kBlk plan.gridXBlk plan.numStages d hgridK hbM hbN hbK dy w
                (linDxDistInit d s)
                (linDxDistInit_loadedDY d _ _ s) (linDxDistInit_loadedW d _ _ s)
                (fun r o => by
                  have h := hExDY ⟨r.val * plan.kTotal + o.val, by
                    rw [← hMEq, ← hNEq]
                    have : r.val * (gridN * plan.kBlk) + o.val < (r.val + 1) * (gridN * plan.kBlk) := by
                      rw [Nat.add_mul, Nat.one_mul]; omega
                    exact lt_of_lt_of_le this (Nat.mul_le_mul_right _ r.isLt)⟩
                  simpa [dy, hNEq] using h)
                (fun o i => by
                  have h := hExW ⟨o.val * plan.gridXTotal + i.val, by
                    rw [← hNEq, ← hKEq]
                    have : o.val * (gridK * plan.gridXBlk) + i.val < (o.val + 1) * (gridK * plan.gridXBlk) := by
                      rw [Nat.add_mul, Nat.one_mul]; omega
                    exact lt_of_lt_of_le this (Nat.mul_le_mul_right _ o.isLt)⟩
                  simpa [w, hKEq] using h)
            have hCD1 : Params.ceilDiv plan.gridXTotal plan.gridXBlk = gridK := by
              rw [← hKEq]; exact Backward.ceildiv_mul_eq gridK plan.gridXBlk hbK
            have hCD2 : Params.ceilDiv plan.gridYTotal plan.gridYBlk = gridM := by
              rw [← hMEq]; exact Backward.ceildiv_mul_eq gridM plan.gridYBlk hbM
            have hSrc : tilelangLinearDxFrontend.run p R s =
                some (projectVecOut s ⟨"dx"⟩ `dX d.toFloatDType (plan.gridYTotal * plan.gridXTotal) σFinal) := by
              dsimp only [tilelangLinearDxFrontend]
              rw [hc]; dsimp only; rw [hd]; dsimp only
              simp only [hbK, hbM, hbN, hExDY, hExW, implies_true, and_self, ↓reduceIte]
              rw [hCD1, hCD2, hGridEq, hTileRun]
            rw [hExecAlg, hSrc]; simp only [Option.map_some, Option.some.injEq]
            funext reg off
            by_cases hhit : reg = ⟨"dx"⟩ ∧ off < plan.gridYTotal * plan.gridXTotal
            · rcases hhit with ⟨rfl, hoff⟩
              have hKPos : 0 < plan.gridXTotal := by rw [← hKEq]; exact Nat.mul_pos hgridK hbK
              have hr : off / plan.gridXTotal < plan.gridYTotal :=
                Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
              have hc' : off % plan.gridXTotal < plan.gridXTotal := Nat.mod_lt off hKPos
              have hoEq : off = (off / plan.gridXTotal) * plan.gridXTotal + (off % plan.gridXTotal) := by
                rw [Nat.mul_comm]; exact (Nat.div_add_mod off plan.gridXTotal).symm
              have h1 := hOut1 (off / plan.gridXTotal) (off % plan.gridXTotal) (Nat.zero_le _) hr hc'
              rw [← hoEq] at h1; rw [h1]
              unfold projectVecOut; simp only [hoff, and_self, ↓reduceIte]
              have h2 := hTileOut ⟨off / plan.gridXTotal, by rwa [hMEq]⟩ ⟨off % plan.gridXTotal, by rwa [hKEq]⟩
              simp only [hKEq, ← hoEq] at h2
              change MemCell.real _ = MemCell.of .real (readFloat d.toFloatDType (σFinal.cell (Backward.addr `dX off)))
              rw [h2, storeCell_readFloat]
              congr 1; congr 1; congr 1
              unfold gradX
              simp only [Bool.false_eq_true, ↓reduceIte, add_zero, Nat.mul_one, dy, w, hNEq, hKEq]
              have hsumEq : (∑ j : Fin plan.kTotal,
                  s.readMem ⟨"dy"⟩ (off / plan.gridXTotal * plan.kTotal + j.val) *
                  s.readMem ⟨"w"⟩ (off % plan.gridXTotal + j.val * plan.gridXTotal)) =
                (∑ o : Fin (gridN * plan.kBlk),
                  s.readMem ⟨"dy"⟩ (off / plan.gridXTotal * plan.kTotal + o.val) *
                  s.readMem ⟨"w"⟩ (o.val * plan.gridXTotal + off % plan.gridXTotal)) := by
                refine Fintype.sum_equiv (finCongr hNEq.symm) _ _ fun j => ?_
                simp [Nat.add_comm (off % plan.gridXTotal)]
              exact hsumEq
            · have hmiss1 : reg ≠ ⟨"dx"⟩ ∨ ∀ r c, 0 ≤ r → r < plan.gridYTotal → c < plan.gridXTotal →
                  off ≠ r * plan.gridXTotal + c := by
                by_cases hr : reg = ⟨"dx"⟩
                · exact Or.inr fun r c _ hrM hcK heq => hhit ⟨hr, by
                    rw [heq]
                    have : r * plan.gridXTotal + c < (r + 1) * plan.gridXTotal := by rw [Nat.add_mul, Nat.one_mul]; omega
                    exact lt_of_lt_of_le this (Nat.mul_le_mul_right _ hrM)⟩
                · exact Or.inl hr
              rw [hFrame1 reg off hmiss1, hM2, hM1]
              unfold projectVecOut; simp only [hhit, ↓reduceIte]
          · have hGFail : stepStmtsR R
                [guardVecExact d.toFloatDType ⟨"dy"⟩ (plan.gridYTotal * plan.kTotal),
                 guardVecExact d.toFloatDType ⟨"w"⟩ (plan.kTotal * plan.gridXTotal)] s = none := by
              by_cases hDY : ∀ i : Fin (plan.gridYTotal * plan.kTotal),
                  R.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val
              · obtain ⟨s1, hG1, hM1⟩ := stepStmtR_guardVecExact_ok R d.toFloatDType ⟨"dy"⟩ _ s hDY
                have hNotW : ¬ ∀ i : Fin (plan.kTotal * plan.gridXTotal),
                    R.round d.toFloatDType (s.readMem ⟨"w"⟩ i.val) = s.readMem ⟨"w"⟩ i.val :=
                  fun hW => hEx ⟨hDY, hW⟩
                have hG2 := stepStmtR_guardVecExact_fail R d.toFloatDType ⟨"w"⟩ _ s1
                  (fun hall => hNotW (fun i => by simpa [BlockState.readMem, hM1] using hall i))
                simp [stepStmtsR, hG1, hG2]
              · have hG1 := stepStmtR_guardVecExact_fail R d.toFloatDType ⟨"dy"⟩ _ s hDY
                simp [stepStmtsR, hG1]
            have hExecAlg : execR R (matDotAlg [⟨"dy"⟩, ⟨"w"⟩] ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩
                plan.gridYTotal plan.gridXTotal plan.kTotal plan.kTotal 1 1 plan.gridXTotal Bool.false
                (some d.toFloatDType)
                [guardVecExact d.toFloatDType ⟨"dy"⟩ (plan.gridYTotal * plan.kTotal),
                 guardVecExact d.toFloatDType ⟨"w"⟩ (plan.kTotal * plan.gridXTotal)]) s = none := by
              unfold execR matDotAlg; rw [stepStmtsR_append, hGFail]; rfl
            have hSrc : tilelangLinearDxFrontend.run p R s = none := by
              dsimp only [tilelangLinearDxFrontend]
              rw [hc]; dsimp only; rw [hd]; dsimp only
              have hCond : ¬ (0 < plan.gridXBlk ∧ 0 < plan.gridYBlk ∧ 0 < plan.kBlk ∧
                  (∀ i : Fin (plan.gridYTotal * plan.kTotal),
                    R.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val) ∧
                  (∀ i : Fin (plan.kTotal * plan.gridXTotal),
                    R.round d.toFloatDType (s.readMem ⟨"w"⟩ i.val) = s.readMem ⟨"w"⟩ i.val)) :=
                fun ⟨_, _, _, h1, h2⟩ => hEx ⟨h1, h2⟩
              simp [hCond]
            rw [hExecAlg, hSrc]

private theorem tileDTypeToBwd_eq (d : Backward.LinearDType) :
    tileDTypeToBwd d.toTileDType = .ok d := by
  cases d <;> rfl

/-- **Headline Theorem 3b (Linear Backward `dX`, Frozen V2.1 `CrossFrontendEquiv`):**
Landed Triton `Linear.Triton.Kernel.gradX` and landed TileLang `Linear.TileLang.Backward.dxKernel`
(`#205`) are cross-frontend equivalent (`original ≡[.triv] candidate`) through the shared base. -/
theorem linear_bwd_dx_crossFrontend_equiv
    {gridM gridN gridK blockM blockN blockK numStages BLOCK : Nat}
    (d : Backward.LinearDType)
    (hgridK : 0 < gridK) (hbM : 0 < blockM) (hbN : 0 < blockN) (hbK : 0 < blockK)
    (hCover : gridN * blockN ≤ BLOCK)
    (s : BlockState) :
    CrossFrontendEquiv tritonLinearDxProjection tilelangLinearDxProjection
      ⟨gridM * blockM, gridN * blockN, gridK * blockK, BLOCK⟩
      (Backward.dxKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
        blockM blockN blockK numStages d) .triv s := by
  let M := gridM * blockM
  let N := gridN * blockN
  let K := gridK * blockK
  have hComp := Backward.compile_dxKernel_eq M N K blockM blockN blockK numStages d
  have hL : tritonLinearDxProjection.lower ⟨M, N, K, BLOCK⟩ =
      some (matDotAlg [⟨"dy"⟩, ⟨"w"⟩] ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ M K N N 1 1 K Bool.false none []) := by
    change (if N ≤ BLOCK then _ else none) = _; dsimp only [N]; simp only [hCover, ↓reduceIte]
  have hR : tilelangLinearDxProjection.lower (Backward.dxKernel M N K blockM blockN blockK numStages d) =
      some (matDotAlg [⟨"dy"⟩, ⟨"w"⟩] ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ M K N N 1 1 K Bool.false
        (some d.toFloatDType)
        [guardVecExact d.toFloatDType ⟨"dy"⟩ (M * N), guardVecExact d.toFloatDType ⟨"w"⟩ (N * K)]) := by
    dsimp only [tilelangLinearDxProjection]
    rw [hComp]; dsimp only [Backward.expectedDxPlan]
    rw [tileDTypeToBwd_eq d]; dsimp only
    have hdivK : gridK * blockK / blockK = gridK := Nat.mul_div_cancel gridK hbK
    dsimp only [M, N, K]
    simp only [hbM, hbN, hbK, hdivK, hgridK, Nat.mul_mod_left, and_self, ↓reduceIte]
  obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
    matDotRowLoop_spec .triv ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ M K N N 1 1 K Bool.false none
      (by decide) (by decide) (by decide) s 0 (Nat.zero_le M) s
      (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  have hA1 : execR .triv (matDotAlg [⟨"dy"⟩, ⟨"w"⟩] ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ M K N N 1 1 K Bool.false none []) s =
      some F1 := by
    unfold execR matDotAlg; simp only [List.nil_append, stepStmtsR, stepStmtR, hLoop1, Option.bind]
  obtain ⟨s1, hG1, hM1⟩ := stepStmtR_guardVecExact_ok .triv d.toFloatDType ⟨"dy"⟩ (M * N) s (fun _ => rfl)
  obtain ⟨s2, hG2, hM2⟩ := stepStmtR_guardVecExact_ok .triv d.toFloatDType ⟨"w"⟩ (N * K) s1 (fun _ => rfl)
  obtain ⟨F2, hLoop2, hOut2, hFrame2⟩ :=
    matDotRowLoop_spec .triv ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ M K N N 1 1 K Bool.false (some d.toFloatDType)
      (by decide) (by decide) (by decide) s 0 (Nat.zero_le M) s2
      (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
      (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
      (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
  have hA2 : execR .triv (matDotAlg [⟨"dy"⟩, ⟨"w"⟩] ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ M K N N 1 1 K Bool.false
      (some d.toFloatDType)
      [guardVecExact d.toFloatDType ⟨"dy"⟩ (M * N), guardVecExact d.toFloatDType ⟨"w"⟩ (N * K)]) s = some F2 := by
    unfold execR matDotAlg
    simp only [List.cons_append, List.nil_append, stepStmtsR, hG1, hG2, stepStmtR, hLoop2, Option.bind]
  refine crossFrontendEquiv_of_execR_agree tritonLinearDxProjection tilelangLinearDxProjection
    ⟨M, N, K, BLOCK⟩ (Backward.dxKernel M N K blockM blockN blockK numStages d) .triv s
    hL hR rfl rfl hA1 hA2 ?_
  intro idx off
  have hOutName : (tritonLinearDxFrontend.outputs ⟨M, N, K, BLOCK⟩).get idx = ⟨"dx"⟩ := by
    fin_cases idx; rfl
  rw [hOutName]
  by_cases hhit : ∃ r < M, ∃ c < K, off = r * K + c
  · rcases hhit with ⟨r, hr, c, hc, rfl⟩
    rw [hOut1 r c (Nat.zero_le _) hr hc, hOut2 r c (Nat.zero_le _) hr hc]; rfl
  · have hmiss : (⟨"dx"⟩ : RegionName) ≠ ⟨"dx"⟩ ∨ ∀ r c, 0 ≤ r → r < M → c < K → off ≠ r * K + c :=
      Or.inr fun r c _ hr hc heq => hhit ⟨r, hr, c, hc, heq⟩
    rw [hFrame1 ⟨"dx"⟩ off hmiss, hFrame2 ⟨"dx"⟩ off hmiss, hM2, hM1]

/-- **Discriminating Universal (`∀ P₂`) Negative Control 3b (Linear Backward `dX`):**
The landed mutated TileLang kernel `Backward.dxWrongTransKernel 1 2 2 1 2 2 0 d` (flipping
`transpose_B = True`) executes through the live AST-driven `Backward.runGemmProgramGrid` and
disagrees with Triton `Kernel.gradX` at `dx[0, 0]` whenever `dy[0, 1] * (w[0, 1] - w[1, 0]) ≠ 0`,
refuting frozen V2.1 `CrossFrontendEquiv` for EVERY `Projection P₂` of `tilelangLinearDxFrontend`. -/
theorem neg_linear_bwd_dx_wrong_trans_not_crossFrontend (BLOCK : Nat) (hCover : 2 ≤ BLOCK)
    (d : Backward.LinearDType) (s : BlockState)
    (hNe :
      let dy : Matrix (1 * 1) (1 * 2) := fun r o => s.readMem ⟨"dy"⟩ (r.val * 2 + o.val)
      let w : Matrix (1 * 2) (1 * 2) := fun o i => s.readMem ⟨"w"⟩ (o.val * 2 + i.val)
      Backward.dxWrongTransValue dy w ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨0, by omega⟩ ≠
        gradX dy w ⟨0, by omega⟩ ⟨0, by omega⟩) :
    ∀ P₂ : Projection tilelangLinearDxFrontend,
      ¬ CrossFrontendEquiv tritonLinearDxProjection P₂
          ⟨1, 2, 2, BLOCK⟩ (Backward.dxWrongTransKernel 1 2 2 1 2 2 0 d) .triv s := by
  let dy : Matrix (1 * 1) (1 * 2) := fun r o => s.readMem ⟨"dy"⟩ (r.val * 2 + o.val)
  let w : Matrix (1 * 2) (1 * 2) := fun o i => s.readMem ⟨"w"⟩ (o.val * 2 + i.val)
  have hL : tritonLinearDxProjection.lower ⟨1, 2, 2, BLOCK⟩ =
      some (matDotAlg [⟨"dy"⟩, ⟨"w"⟩] ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ 1 2 2 2 1 1 2 Bool.false none []) := by
    change (if 2 ≤ BLOCK then _ else none) = _; simp [hCover]
  obtain ⟨F1, hLoop1, hOut1, _⟩ :=
    matDotRowLoop_spec .triv ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ 1 2 2 2 1 1 2 Bool.false none
      (by decide) (by decide) (by decide) s 0 (Nat.zero_le 1) s
      (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  have hA1 : execR .triv (matDotAlg [⟨"dy"⟩, ⟨"w"⟩] ⟨"dy"⟩ ⟨"w"⟩ ⟨"b"⟩ ⟨"dx"⟩ 1 2 2 2 1 1 2 Bool.false none []) s =
      some F1 := by
    unfold execR matDotAlg; simp only [List.nil_append, stepStmtsR, stepStmtR, hLoop1, Option.bind]
  obtain ⟨σBad, hBadCta, hBadCell, _⟩ :=
    Backward.negative_dx_wrong_trans_cta_disagrees 1 1 1 1 2 0 d (by omega) (by omega)
      ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨0, by omega⟩ dy w (linDxDistInit d s)
      (linDxDistInit_loadedDY d 1 2 s) (linDxDistInit_loadedW d 2 2 s) hNe
  have hComp := Backward.compile_dxWrongTransKernel_eq 1 2 2 1 2 2 0 d
  have hRightRun : tilelangLinearDxFrontend.run (Backward.dxWrongTransKernel 1 2 2 1 2 2 0 d) .triv s =
      some (projectVecOut s ⟨"dx"⟩ `dX d.toFloatDType (1 * 2) σBad) := by
    dsimp only [tilelangLinearDxFrontend]
    rw [hComp]; dsimp only [Backward.expectedDxPlan]
    rw [tileDTypeToBwd_eq d]; dsimp only
    have hcd1 : Params.ceilDiv 2 2 = 1 := by decide
    have hcd2 : Params.ceilDiv 1 1 = 1 := by decide
    have hgrid : Backward.canonicalGrid2D 1 1 = [(0, 0)] := rfl
    have hExTriv : (0 < 2 ∧ 0 < 1 ∧ 0 < 2 ∧
        (∀ i : Fin (1 * 2), RoundingModel.triv.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val) ∧
        (∀ i : Fin (2 * 2), RoundingModel.triv.round d.toFloatDType (s.readMem ⟨"w"⟩ i.val) = s.readMem ⟨"w"⟩ i.val)) :=
      ⟨by omega, by omega, by omega, fun _ => rfl, fun _ => rfl⟩
    simp only [hExTriv, ↓reduceIte, hcd1, hcd2, hgrid]
    simp only [Backward.runGemmProgramGrid, List.foldl_cons, List.foldl_nil, Option.bind_some]
    change (match Backward.runGemmProgramCta .triv (Backward.dxWrongTransKernel (1 * 1) (1 * 2) (1 * 2) 1 2 2 0 d) 0 0 (linDxDistInit d s) with
      | some σ' => some (projectVecOut s ⟨"dx"⟩ `dX d.toFloatDType (1 * 2) σ') | none => none) = _
    rw [hBadCta]
  refine not_crossFrontendEquiv_of_run_disagree tritonLinearDxProjection
    ⟨1, 2, 2, BLOCK⟩ (Backward.dxWrongTransKernel 1 2 2 1 2 2 0 d) .triv s
    hL hA1 hRightRun ⟨0, by simp [tritonLinearDxFrontend]⟩ 0 ?_
  have hL0 := hOut1 0 0 (Nat.zero_le _) (by omega) (by omega)
  simp only [Nat.zero_mul, Nat.zero_add, Bool.false_eq_true, ↓reduceIte, add_zero] at hL0
  have hR0 : (projectVecOut s ⟨"dx"⟩ `dX d.toFloatDType (1 * 2) σBad).mem ⟨"dx"⟩ 0 =
      MemCell.real (Backward.dxWrongTransValue dy w ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨0, by omega⟩) := by
    unfold projectVecOut
    simp only [show (0 : Nat) < 1 * 2 by omega, and_self, ↓reduceIte]
    change MemCell.of .real (readFloat d.toFloatDType (σBad.cell (Backward.addr `dX 0))) = _
    simp only [Fin.val_zero, Nat.zero_mul, Nat.zero_add] at hBadCell
    change MemCell.of .real (readFloat d.toFloatDType (σBad.cell (Backward.addr `dX 0))) = _
    rw [hBadCell]
    cases d <;> simp [Backward.cellOf, readFloat, MemCell.readAs, Backward.LinearDType.toFloatDType,
      FloatDType.toTileDType, MemCell.real]
  change F1.mem ⟨"dx"⟩ 0 ≠ (projectVecOut s ⟨"dx"⟩ `dX d.toFloatDType (1 * 2) σBad).mem ⟨"dx"⟩ 0
  rw [hL0, hR0]
  intro hEq
  have hv := congrArg (fun c => c.readAs .real) hEq
  simp only [MemCell.real, MemCell.readAs_of_same, Option.some.injEq] at hv
  have hVal := Option.some.inj hv
  apply hNe
  rw [← hVal]
  unfold gradX
  simp [dy, w]

/-! ## Section 4: Family 3c — Linear Backward `dW = dY^T @ X` (`dwKernel`) -/

/-- Triton Linear backward `dW` program descriptor wrapping `Linear.Triton.Kernel.gradW`. -/
structure TritonLinDwProg where
  M : Nat
  N : Nat
  K : Nat
  BLOCK : Nat
  deriving DecidableEq, Repr

/-- Triton Linear backward `dW` `FrontendSemantics`. -/
def tritonLinearDwFrontend : FrontendSemantics TritonLinDwProg where
  inputs _ := [⟨"dy"⟩, ⟨"x"⟩]
  outputs _ := [⟨"dw"⟩]
  run p _R s :=
    if p.M ≤ p.BLOCK then
      runTriton2DGrid (VeriTile.NanoGPT.Linear.Triton.Kernel.gradW p.M p.K p.N p.BLOCK) ⟨"dw"⟩ p.N p.K s
    else none

/-- Triton Linear backward `dW` `Projection`. -/
def tritonLinearDwProjection : Projection tritonLinearDwFrontend where
  lower p :=
    if p.M ≤ p.BLOCK then
      some (matDotAlg [⟨"dy"⟩, ⟨"x"⟩] ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩ p.N p.K p.M 1 p.N 1 p.K Bool.false none [])
    else none
  ports := by
    intro p k hlow
    by_cases h : p.M ≤ p.BLOCK
    · simp only [h, ↓reduceIte, Option.some.injEq] at hlow; subst hlow; exact ⟨rfl, rfl⟩
    · simp only [h, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    by_cases h : p.M ≤ p.BLOCK
    · simp only [h, ↓reduceIte, Option.some.injEq] at hlow; subst hlow
      let dy : Matrix p.M p.N := fun r o => s.readMem ⟨"dy"⟩ (r.val * p.N + o.val)
      let x : Matrix p.M p.K := fun r i => s.readMem ⟨"x"⟩ (r.val * p.K + i.val)
      obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
        matDotRowLoop_spec R ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩ p.N p.K p.M 1 p.N 1 p.K Bool.false none
          (by decide) (by decide) (by decide) s 0 (Nat.zero_le p.N) s
          (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
      have hExecAlg : execR R (matDotAlg [⟨"dy"⟩, ⟨"x"⟩] ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩
          p.N p.K p.M 1 p.N 1 p.K Bool.false none []) s = some F1 := by
        unfold execR matDotAlg; simp only [List.nil_append, stepStmtsR, stepStmtR, hLoop1, Option.bind]
      obtain ⟨F2, hRun2, hOut2, hFrame2⟩ :=
        runTriton2DGrid_spec (VeriTile.NanoGPT.Linear.Triton.Kernel.gradW p.M p.K p.N p.BLOCK) ⟨"dw"⟩ p.N p.K s
          (fun o i => gradW dy x o i)
          (fun o i => VeriTile.NanoGPT.Linear.Triton.gradW_correct _ dy x o i p.BLOCK h rfl rfl (fun _ _ => rfl) (fun _ _ => rfl))
      have hSrc : tritonLinearDwFrontend.run p R s = some F2 := by
        dsimp only [tritonLinearDwFrontend]; simp only [h, ↓reduceIte, hRun2]
      rw [hExecAlg, hSrc]; simp only [Option.map_some, Option.some.injEq]
      funext reg off
      by_cases hhit : reg = ⟨"dw"⟩ ∧ ∃ (o : Fin p.N) (i : Fin p.K), off = o.val * p.K + i.val
      · rcases hhit with ⟨rfl, o, i, rfl⟩
        rw [hOut1 o.val i.val (Nat.zero_le _) o.isLt i.isLt, hOut2 o i]
        congr 1; unfold gradW
        simp only [dy, x, Bool.false_eq_true, ↓reduceIte, add_zero, Nat.mul_one,
          Nat.add_comm o.val, Nat.add_comm i.val]
      · have hmiss1 : reg ≠ ⟨"dw"⟩ ∨ ∀ r c, 0 ≤ r → r < p.N → c < p.K → off ≠ r * p.K + c := by
          by_cases hr : reg = ⟨"dw"⟩
          · exact Or.inr fun r c _ hrN hcK heq => hhit ⟨hr, ⟨r, hrN⟩, ⟨c, hcK⟩, heq⟩
          · exact Or.inl hr
        have hmiss2 : reg ≠ ⟨"dw"⟩ ∨ ∀ (o : Fin p.N) (i : Fin p.K), off ≠ o.val * p.K + i.val := by
          by_cases hr : reg = ⟨"dw"⟩
          · exact Or.inr fun o i heq => hhit ⟨hr, o, i, heq⟩
          · exact Or.inl hr
        rw [hFrame1 reg off hmiss1, hFrame2 reg off hmiss2]
    · simp only [h, ↓reduceIte] at hlow; cases hlow

/-- Initialize rank-0 `DistState` from `BlockState` for TileLang Linear backward `dW` (`dy → dY`, `x → X`). -/
def linDwDistInit (d : Backward.LinearDType) (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 ∧ a.region = ⟨(`dY).toString⟩ then
        Backward.cellOf d (s.readMem ⟨"dy"⟩ a.offset)
      else if a.space = .global 0 ∧ a.region = ⟨(`X).toString⟩ then
        Backward.cellOf d (s.readMem ⟨"x"⟩ a.offset)
      else Backward.cellOf d 0 }

private theorem linDwDistInit_loadedDY (d : Backward.LinearDType) (M N : Nat) (s : BlockState) :
    Backward.LoadedMat `dY d (fun (r : Fin M) (o : Fin N) => s.readMem ⟨"dy"⟩ (r.val * N + o.val))
      (linDwDistInit d s) := by
  intro r o; simp [linDwDistInit, Backward.addr]

private theorem linDwDistInit_loadedX (d : Backward.LinearDType) (M K : Nat) (s : BlockState) :
    Backward.LoadedMat `X d (fun (r : Fin M) (i : Fin K) => s.readMem ⟨"x"⟩ (r.val * K + i.val))
      (linDwDistInit d s) := by
  intro r i
  have hne : (`X).toString ≠ (`dY).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  simp [linDwDistInit, Backward.addr, hne]

/-- TileLang Linear backward `dW` `FrontendSemantics`: reuses landed AST-driven
`Backward.compileGemmProgram` and `Backward.runGemmProgramGrid` directly (ZERO tag dispatch). -/
def tilelangLinearDwFrontend : FrontendSemantics Program where
  inputs _ := [⟨"dy"⟩, ⟨"x"⟩]
  outputs _ := [⟨"dw"⟩]
  run p R s :=
    match Backward.compileGemmProgram p with
    | .ok plan =>
      match tileDTypeToBwd plan.sliceC.dtype with
      | .ok d =>
        let M := plan.kTotal
        let N := plan.gridYTotal
        let K := plan.gridXTotal
        open Classical in
        if 0 < plan.gridXBlk ∧ 0 < plan.gridYBlk ∧ 0 < plan.kBlk ∧
            (∀ i : Fin (M * N), R.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val) ∧
            (∀ i : Fin (M * K), R.round d.toFloatDType (s.readMem ⟨"x"⟩ i.val) = s.readMem ⟨"x"⟩ i.val) then
          match Backward.runGemmProgramGrid R p
              (Backward.canonicalGrid2D (Params.ceilDiv K plan.gridXBlk) (Params.ceilDiv N plan.gridYBlk))
              (linDwDistInit d s) with
          | some σ' => some (projectVecOut s ⟨"dw"⟩ `dW d.toFloatDType (N * K) σ')
          | none => none
        else none
      | .error _ => none
    | .error _ => none

/-- TileLang Linear backward `dW` `Projection`. -/
def tilelangLinearDwProjection : Projection tilelangLinearDwFrontend where
  lower p :=
    match Backward.compileGemmProgram p with
    | .ok plan =>
      match tileDTypeToBwd plan.sliceC.dtype with
      | .ok d =>
        let M := plan.kTotal
        let N := plan.gridYTotal
        let K := plan.gridXTotal
        let bM := plan.kBlk
        let bN := plan.gridYBlk
        let bK := plan.gridXBlk
        open Classical in
        if 0 < bM ∧ 0 < bN ∧ 0 < bK ∧ 0 < K / bK ∧
            M % bM = 0 ∧ N % bN = 0 ∧ K % bK = 0 ∧
            plan = Backward.expectedDwPlan M N K bM bN bK plan.numStages d Bool.true then
          some (matDotAlg [⟨"dy"⟩, ⟨"x"⟩] ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩ N K M 1 N 1 K Bool.false
            (some d.toFloatDType)
            [guardVecExact d.toFloatDType ⟨"dy"⟩ (M * N), guardVecExact d.toFloatDType ⟨"x"⟩ (M * K)])
        else none
      | .error _ => none
    | .error _ => none
  ports := by
    intro p k hlow
    cases hc : Backward.compileGemmProgram p with
    | error _ => simp [hc] at hlow
    | ok plan =>
      simp only [hc] at hlow
      cases hd : tileDTypeToBwd plan.sliceC.dtype with
      | error _ => simp [hd] at hlow
      | ok d =>
        simp only [hd] at hlow
        split_ifs at hlow with hok
        · cases hlow; exact ⟨rfl, rfl⟩
  adequate := by
    intro p k hlow R s
    cases hc : Backward.compileGemmProgram p with
    | error _ => simp [hc] at hlow
    | ok plan =>
      simp only [hc] at hlow
      cases hd : tileDTypeToBwd plan.sliceC.dtype with
      | error _ => simp [hd] at hlow
      | ok d =>
        simp only [hd] at hlow
        split_ifs at hlow with hok
        · cases hlow
          rcases hok with ⟨hbM, hbN, hbK, hgridK, hdivM, hdivN, hdivK, hplanEq⟩
          let gridM := plan.kTotal / plan.kBlk
          let gridN := plan.gridYTotal / plan.gridYBlk
          let gridK := plan.gridXTotal / plan.gridXBlk
          have hMEq : gridM * plan.kBlk = plan.kTotal := by
            rw [Nat.mul_comm]; exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hdivM)
          have hNEq : gridN * plan.gridYBlk = plan.gridYTotal := by
            rw [Nat.mul_comm]; exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hdivN)
          have hKEq : gridK * plan.gridXBlk = plan.gridXTotal := by
            rw [Nat.mul_comm]; exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hdivK)
          have hGridEq : ∀ sched σ,
              Backward.runGemmProgramGrid R p sched σ =
                Backward.runGemmProgramGrid R
                  (Backward.dwKernel (gridM * plan.kBlk) (gridN * plan.gridYBlk) (gridK * plan.gridXBlk)
                    plan.kBlk plan.gridYBlk plan.gridXBlk plan.numStages d) sched σ := by
            intro sched σ
            have hCta : ∀ bx by_ σ',
                Backward.runGemmProgramCta R p bx by_ σ' =
                  Backward.runGemmProgramCta R
                    (Backward.dwKernel (gridM * plan.kBlk) (gridN * plan.gridYBlk) (gridK * plan.gridXBlk)
                      plan.kBlk plan.gridYBlk plan.gridXBlk plan.numStages d) bx by_ σ' := by
              intro bx by_ σ'
              unfold Backward.runGemmProgramCta
              rw [hc, Backward.compile_dwKernel_eq, hMEq, hNEq, hKEq, ← hplanEq]
            unfold Backward.runGemmProgramGrid
            congr 1; funext acc coord; rcases coord with ⟨bx, by_⟩
            cases acc <;> simp [Option.bind, hCta]
          by_cases hEx :
              (∀ i : Fin (plan.kTotal * plan.gridYTotal),
                R.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val) ∧
              (∀ i : Fin (plan.kTotal * plan.gridXTotal),
                R.round d.toFloatDType (s.readMem ⟨"x"⟩ i.val) = s.readMem ⟨"x"⟩ i.val)
          · rcases hEx with ⟨hExDY, hExX⟩
            obtain ⟨s1, hG1, hM1⟩ := stepStmtR_guardVecExact_ok R d.toFloatDType ⟨"dy"⟩ _ s hExDY
            obtain ⟨s2, hG2, hM2⟩ := stepStmtR_guardVecExact_ok R d.toFloatDType ⟨"x"⟩ _ s1
              (fun i => by simpa [BlockState.readMem, hM1] using hExX i)
            obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
              matDotRowLoop_spec R ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩
                plan.gridYTotal plan.gridXTotal plan.kTotal 1 plan.gridYTotal 1 plan.gridXTotal Bool.false
                (some d.toFloatDType) (by decide) (by decide) (by decide) s 0 (Nat.zero_le _) s2
                (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
                (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
                (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
            have hExecAlg : execR R (matDotAlg [⟨"dy"⟩, ⟨"x"⟩] ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩
                plan.gridYTotal plan.gridXTotal plan.kTotal 1 plan.gridYTotal 1 plan.gridXTotal Bool.false
                (some d.toFloatDType)
                [guardVecExact d.toFloatDType ⟨"dy"⟩ (plan.kTotal * plan.gridYTotal),
                 guardVecExact d.toFloatDType ⟨"x"⟩ (plan.kTotal * plan.gridXTotal)]) s = some F1 := by
              unfold execR matDotAlg
              simp only [List.cons_append, List.nil_append, stepStmtsR, hG1, hG2, stepStmtR, hLoop1, Option.bind]
            let dy : Matrix (gridM * plan.kBlk) (gridN * plan.gridYBlk) :=
              fun r o => s.readMem ⟨"dy"⟩ (r.val * (gridN * plan.gridYBlk) + o.val)
            let x : Matrix (gridM * plan.kBlk) (gridK * plan.gridXBlk) :=
              fun r i => s.readMem ⟨"x"⟩ (r.val * (gridK * plan.gridXBlk) + i.val)
            obtain ⟨σFinal, hTileRun, hTileOut, _⟩ :=
              Backward.linear_bwd_dw_grid_canonical R gridM gridN gridK
                plan.kBlk plan.gridYBlk plan.gridXBlk plan.numStages d hgridK hbM hbN hbK dy x
                (linDwDistInit d s)
                (linDwDistInit_loadedDY d _ _ s) (linDwDistInit_loadedX d _ _ s)
                (fun r o => by
                  have h := hExDY ⟨r.val * plan.gridYTotal + o.val, by
                    rw [← hMEq, ← hNEq]
                    have : r.val * (gridN * plan.gridYBlk) + o.val < (r.val + 1) * (gridN * plan.gridYBlk) := by
                      rw [Nat.add_mul, Nat.one_mul]; omega
                    exact lt_of_lt_of_le this (Nat.mul_le_mul_right _ r.isLt)⟩
                  simpa [dy, hNEq] using h)
                (fun r i => by
                  have h := hExX ⟨r.val * plan.gridXTotal + i.val, by
                    rw [← hMEq, ← hKEq]
                    have : r.val * (gridK * plan.gridXBlk) + i.val < (r.val + 1) * (gridK * plan.gridXBlk) := by
                      rw [Nat.add_mul, Nat.one_mul]; omega
                    exact lt_of_lt_of_le this (Nat.mul_le_mul_right _ r.isLt)⟩
                  simpa [x, hKEq] using h)
            have hCD1 : Params.ceilDiv plan.gridXTotal plan.gridXBlk = gridK := by
              rw [← hKEq]; exact Backward.ceildiv_mul_eq gridK plan.gridXBlk hbK
            have hCD2 : Params.ceilDiv plan.gridYTotal plan.gridYBlk = gridN := by
              rw [← hNEq]; exact Backward.ceildiv_mul_eq gridN plan.gridYBlk hbN
            have hSrc : tilelangLinearDwFrontend.run p R s =
                some (projectVecOut s ⟨"dw"⟩ `dW d.toFloatDType (plan.gridYTotal * plan.gridXTotal) σFinal) := by
              dsimp only [tilelangLinearDwFrontend]
              rw [hc]; dsimp only; rw [hd]; dsimp only
              simp only [hbK, hbN, hbM, hExDY, hExX, implies_true, and_self, ↓reduceIte]
              rw [hCD1, hCD2, hGridEq, hTileRun]
            rw [hExecAlg, hSrc]; simp only [Option.map_some, Option.some.injEq]
            funext reg off
            by_cases hhit : reg = ⟨"dw"⟩ ∧ off < plan.gridYTotal * plan.gridXTotal
            · rcases hhit with ⟨rfl, hoff⟩
              have hKPos : 0 < plan.gridXTotal := by rw [← hKEq]; exact Nat.mul_pos hgridK hbK
              have ho : off / plan.gridXTotal < plan.gridYTotal :=
                Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
              have hi : off % plan.gridXTotal < plan.gridXTotal := Nat.mod_lt off hKPos
              have hoEq : off = (off / plan.gridXTotal) * plan.gridXTotal + (off % plan.gridXTotal) := by
                rw [Nat.mul_comm]; exact (Nat.div_add_mod off plan.gridXTotal).symm
              have h1 := hOut1 (off / plan.gridXTotal) (off % plan.gridXTotal) (Nat.zero_le _) ho hi
              rw [← hoEq] at h1; rw [h1]
              unfold projectVecOut; simp only [hoff, and_self, ↓reduceIte]
              have h2 := hTileOut ⟨off / plan.gridXTotal, by rwa [hNEq]⟩ ⟨off % plan.gridXTotal, by rwa [hKEq]⟩
              simp only [hKEq, ← hoEq] at h2
              change MemCell.real _ = MemCell.of .real (readFloat d.toFloatDType (σFinal.cell (Backward.addr `dW off)))
              rw [h2, storeCell_readFloat]
              congr 1; congr 1; congr 1
              unfold gradW
              simp only [Bool.false_eq_true, ↓reduceIte, add_zero, Nat.mul_one, dy, x, hNEq, hKEq]
              refine Fintype.sum_equiv (finCongr hMEq.symm) _ _ fun r => ?_
              simp [Nat.add_comm (off / plan.gridXTotal), Nat.add_comm (off % plan.gridXTotal)]
            · have hmiss1 : reg ≠ ⟨"dw"⟩ ∨ ∀ r c, 0 ≤ r → r < plan.gridYTotal → c < plan.gridXTotal →
                  off ≠ r * plan.gridXTotal + c := by
                by_cases hr : reg = ⟨"dw"⟩
                · exact Or.inr fun r c _ hrN hcK heq => hhit ⟨hr, by
                    rw [heq]
                    have : r * plan.gridXTotal + c < (r + 1) * plan.gridXTotal := by rw [Nat.add_mul, Nat.one_mul]; omega
                    exact lt_of_lt_of_le this (Nat.mul_le_mul_right _ hrN)⟩
                · exact Or.inl hr
              rw [hFrame1 reg off hmiss1, hM2, hM1]
              unfold projectVecOut; simp only [hhit, ↓reduceIte]
          · have hGFail : stepStmtsR R
                [guardVecExact d.toFloatDType ⟨"dy"⟩ (plan.kTotal * plan.gridYTotal),
                 guardVecExact d.toFloatDType ⟨"x"⟩ (plan.kTotal * plan.gridXTotal)] s = none := by
              by_cases hDY : ∀ i : Fin (plan.kTotal * plan.gridYTotal),
                  R.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val
              · obtain ⟨s1, hG1, hM1⟩ := stepStmtR_guardVecExact_ok R d.toFloatDType ⟨"dy"⟩ _ s hDY
                have hNotX : ¬ ∀ i : Fin (plan.kTotal * plan.gridXTotal),
                    R.round d.toFloatDType (s.readMem ⟨"x"⟩ i.val) = s.readMem ⟨"x"⟩ i.val :=
                  fun hX => hEx ⟨hDY, hX⟩
                have hG2 := stepStmtR_guardVecExact_fail R d.toFloatDType ⟨"x"⟩ _ s1
                  (fun hall => hNotX (fun i => by simpa [BlockState.readMem, hM1] using hall i))
                simp [stepStmtsR, hG1, hG2]
              · have hG1 := stepStmtR_guardVecExact_fail R d.toFloatDType ⟨"dy"⟩ _ s hDY
                simp [stepStmtsR, hG1]
            have hExecAlg : execR R (matDotAlg [⟨"dy"⟩, ⟨"x"⟩] ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩
                plan.gridYTotal plan.gridXTotal plan.kTotal 1 plan.gridYTotal 1 plan.gridXTotal Bool.false
                (some d.toFloatDType)
                [guardVecExact d.toFloatDType ⟨"dy"⟩ (plan.kTotal * plan.gridYTotal),
                 guardVecExact d.toFloatDType ⟨"x"⟩ (plan.kTotal * plan.gridXTotal)]) s = none := by
              unfold execR matDotAlg; rw [stepStmtsR_append, hGFail]; rfl
            have hSrc : tilelangLinearDwFrontend.run p R s = none := by
              dsimp only [tilelangLinearDwFrontend]
              rw [hc]; dsimp only; rw [hd]; dsimp only
              have hCond : ¬ (0 < plan.gridXBlk ∧ 0 < plan.gridYBlk ∧ 0 < plan.kBlk ∧
                  (∀ i : Fin (plan.kTotal * plan.gridYTotal),
                    R.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val) ∧
                  (∀ i : Fin (plan.kTotal * plan.gridXTotal),
                    R.round d.toFloatDType (s.readMem ⟨"x"⟩ i.val) = s.readMem ⟨"x"⟩ i.val)) :=
                fun ⟨_, _, _, h1, h2⟩ => hEx ⟨h1, h2⟩
              simp [hCond]
            rw [hExecAlg, hSrc]

/-- **Headline Theorem 3c (Linear Backward `dW`, Frozen V2.1 `CrossFrontendEquiv`):**
Landed Triton `Linear.Triton.Kernel.gradW` and landed TileLang `Linear.TileLang.Backward.dwKernel`
(`#205`) are cross-frontend equivalent (`original ≡[.triv] candidate`) through the shared base. -/
theorem linear_bwd_dw_crossFrontend_equiv
    {gridM gridN gridK blockM blockN blockK numStages BLOCK : Nat}
    (d : Backward.LinearDType)
    (hgridK : 0 < gridK) (hbM : 0 < blockM) (hbN : 0 < blockN) (hbK : 0 < blockK)
    (hCover : gridM * blockM ≤ BLOCK)
    (s : BlockState) :
    CrossFrontendEquiv tritonLinearDwProjection tilelangLinearDwProjection
      ⟨gridM * blockM, gridN * blockN, gridK * blockK, BLOCK⟩
      (Backward.dwKernel (gridM * blockM) (gridN * blockN) (gridK * blockK)
        blockM blockN blockK numStages d) .triv s := by
  let M := gridM * blockM
  let N := gridN * blockN
  let K := gridK * blockK
  have hComp := Backward.compile_dwKernel_eq M N K blockM blockN blockK numStages d
  have hL : tritonLinearDwProjection.lower ⟨M, N, K, BLOCK⟩ =
      some (matDotAlg [⟨"dy"⟩, ⟨"x"⟩] ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩ N K M 1 N 1 K Bool.false none []) := by
    change (if M ≤ BLOCK then _ else none) = _; dsimp only [M]; simp only [hCover, ↓reduceIte]
  have hR : tilelangLinearDwProjection.lower (Backward.dwKernel M N K blockM blockN blockK numStages d) =
      some (matDotAlg [⟨"dy"⟩, ⟨"x"⟩] ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩ N K M 1 N 1 K Bool.false
        (some d.toFloatDType)
        [guardVecExact d.toFloatDType ⟨"dy"⟩ (M * N), guardVecExact d.toFloatDType ⟨"x"⟩ (M * K)]) := by
    dsimp only [tilelangLinearDwProjection]
    rw [hComp]; dsimp only [Backward.expectedDwPlan]
    rw [tileDTypeToBwd_eq d]; dsimp only
    have hdivK : gridK * blockK / blockK = gridK := Nat.mul_div_cancel gridK hbK
    dsimp only [M, N, K]
    simp only [hbM, hbN, hbK, hdivK, hgridK, Nat.mul_mod_left, and_self, ↓reduceIte]
  obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
    matDotRowLoop_spec .triv ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩ N K M 1 N 1 K Bool.false none
      (by decide) (by decide) (by decide) s 0 (Nat.zero_le N) s
      (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  have hA1 : execR .triv (matDotAlg [⟨"dy"⟩, ⟨"x"⟩] ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩ N K M 1 N 1 K Bool.false none []) s =
      some F1 := by
    unfold execR matDotAlg; simp only [List.nil_append, stepStmtsR, stepStmtR, hLoop1, Option.bind]
  obtain ⟨s1, hG1, hM1⟩ := stepStmtR_guardVecExact_ok .triv d.toFloatDType ⟨"dy"⟩ (M * N) s (fun _ => rfl)
  obtain ⟨s2, hG2, hM2⟩ := stepStmtR_guardVecExact_ok .triv d.toFloatDType ⟨"x"⟩ (M * K) s1 (fun _ => rfl)
  obtain ⟨F2, hLoop2, hOut2, hFrame2⟩ :=
    matDotRowLoop_spec .triv ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩ N K M 1 N 1 K Bool.false (some d.toFloatDType)
      (by decide) (by decide) (by decide) s 0 (Nat.zero_le N) s2
      (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
      (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
      (fun o => congrFun (congrFun (hM2.trans hM1) _) o)
  have hA2 : execR .triv (matDotAlg [⟨"dy"⟩, ⟨"x"⟩] ⟨"dy"⟩ ⟨"x"⟩ ⟨"b"⟩ ⟨"dw"⟩ N K M 1 N 1 K Bool.false
      (some d.toFloatDType)
      [guardVecExact d.toFloatDType ⟨"dy"⟩ (M * N), guardVecExact d.toFloatDType ⟨"x"⟩ (M * K)]) s = some F2 := by
    unfold execR matDotAlg
    simp only [List.cons_append, List.nil_append, stepStmtsR, hG1, hG2, stepStmtR, hLoop2, Option.bind]
  refine crossFrontendEquiv_of_execR_agree tritonLinearDwProjection tilelangLinearDwProjection
    ⟨M, N, K, BLOCK⟩ (Backward.dwKernel M N K blockM blockN blockK numStages d) .triv s
    hL hR rfl rfl hA1 hA2 ?_
  intro idx off
  have hOutName : (tritonLinearDwFrontend.outputs ⟨M, N, K, BLOCK⟩).get idx = ⟨"dw"⟩ := by
    fin_cases idx; rfl
  rw [hOutName]
  by_cases hhit : ∃ r < N, ∃ c < K, off = r * K + c
  · rcases hhit with ⟨r, hr, c, hc, rfl⟩
    rw [hOut1 r c (Nat.zero_le _) hr hc, hOut2 r c (Nat.zero_le _) hr hc]; rfl
  · have hmiss : (⟨"dw"⟩ : RegionName) ≠ ⟨"dw"⟩ ∨ ∀ r c, 0 ≤ r → r < N → c < K → off ≠ r * K + c :=
      Or.inr fun r c _ hr hc heq => hhit ⟨r, hr, c, hc, heq⟩
    rw [hFrame1 ⟨"dw"⟩ off hmiss, hFrame2 ⟨"dw"⟩ off hmiss, hM2, hM1]

/-- **Discriminating Universal (`∀ P₂`) Negative Control 3c (Linear Backward `dW`):**
The landed live AST mutation `Backward.dwNoTransKernel 2 1 1 2 1 1 0 d` (dropping `transpose_A = True`
on non-square tiles `blockM = 2 ≠ 1 = blockN`) fails `gemmDims? = none` inside
`Backward.runGemmProgramGrid`, refuting frozen V2.1 `CrossFrontendEquiv` for EVERY `Projection P₂` of
`tilelangLinearDwFrontend` on every `BlockState` (while `Backward.dwKernel 2 1 1 2 1 1 0 d` passes on
the exact same state). -/
theorem neg_linear_bwd_dw_no_trans_not_crossFrontend (BLOCK : Nat) (d : Backward.LinearDType)
    (s : BlockState) :
    ∀ P₂ : Projection tilelangLinearDwFrontend,
      ¬ CrossFrontendEquiv tritonLinearDwProjection P₂
          ⟨2, 1, 1, BLOCK⟩ (Backward.dwNoTransKernel 2 1 1 2 1 1 0 d) .triv s := by
  have hComp := Backward.compile_dwNoTransKernel_eq 2 1 1 2 1 1 0 d
  have hCtaFail := Backward.negative_dw_no_trans_nonsquare_fails .triv 1 1 1 2 1 1 0 d
    (by omega) (by omega) (by omega) 0 0 (linDwDistInit d s)
  have hRightNone : tilelangLinearDwFrontend.run (Backward.dwNoTransKernel 2 1 1 2 1 1 0 d) .triv s = none := by
    dsimp only [tilelangLinearDwFrontend]
    rw [hComp]; dsimp only [Backward.expectedDwPlan]
    rw [tileDTypeToBwd_eq d]; dsimp only
    have hcd : Params.ceilDiv 1 1 = 1 := by decide
    have hgrid : Backward.canonicalGrid2D 1 1 = [(0, 0)] := rfl
    have hExTriv : (0 < 1 ∧ 0 < 1 ∧ 0 < 2 ∧
        (∀ i : Fin (2 * 1), RoundingModel.triv.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val) ∧
        (∀ i : Fin (2 * 1), RoundingModel.triv.round d.toFloatDType (s.readMem ⟨"x"⟩ i.val) = s.readMem ⟨"x"⟩ i.val)) :=
      ⟨by omega, by omega, by omega, fun _ => rfl, fun _ => rfl⟩
    simp only [hExTriv, ↓reduceIte, hcd, hgrid]
    simp only [Backward.runGemmProgramGrid, List.foldl_cons, List.foldl_nil, Option.bind_some]
    change (match Backward.runGemmProgramCta .triv (Backward.dwNoTransKernel (1 * 2) (1 * 1) (1 * 1) 2 1 1 0 d) 0 0 (linDwDistInit d s) with
      | some σ' => some (projectVecOut s ⟨"dw"⟩ `dW d.toFloatDType (1 * 1) σ') | none => none) = none
    rw [hCtaFail]
  exact not_crossFrontendEquiv_of_right_fails tritonLinearDwProjection
    ⟨2, 1, 1, BLOCK⟩ (Backward.dwNoTransKernel 2 1 1 2 1 1 0 d) .triv s hRightNone

/-! ## Section 5: Family 3d — Linear Backward `dB = ∑_r dY[r, ·]` (`dbKernel`) -/

/-- Triton Linear backward `dB` program descriptor wrapping `Linear.Triton.Kernel.gradB`. -/
structure TritonLinDbProg where
  M : Nat
  N : Nat
  BLOCK : Nat
  deriving DecidableEq, Repr

/-- Triton Linear backward `dB` `FrontendSemantics`. -/
def tritonLinearDbFrontend : FrontendSemantics TritonLinDbProg where
  inputs _ := [⟨"dy"⟩]
  outputs _ := [⟨"db"⟩]
  run p _R s :=
    if p.M ≤ p.BLOCK then
      runTriton1DGrid (VeriTile.NanoGPT.Linear.Triton.Kernel.gradB p.M p.N p.BLOCK) ⟨"db"⟩ p.N s
    else none

/-- Triton Linear backward `dB` `Projection`. -/
def tritonLinearDbProjection : Projection tritonLinearDbFrontend where
  lower p :=
    if p.M ≤ p.BLOCK then
      some (colSumAlg ⟨"dy"⟩ ⟨"db"⟩ p.M p.N none [])
    else none
  ports := by
    intro p k hlow
    by_cases h : p.M ≤ p.BLOCK
    · simp only [h, ↓reduceIte, Option.some.injEq] at hlow; subst hlow; exact ⟨rfl, rfl⟩
    · simp only [h, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    by_cases h : p.M ≤ p.BLOCK
    · simp only [h, ↓reduceIte, Option.some.injEq] at hlow; subst hlow
      let dy : Matrix p.M p.N := fun r o => s.readMem ⟨"dy"⟩ (r.val * p.N + o.val)
      obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
        colSumCLoop_spec R ⟨"dy"⟩ ⟨"db"⟩ p.M p.N none (by decide) s 0 (Nat.zero_le p.N) s (fun _ => rfl)
      have hExecAlg : execR R (colSumAlg ⟨"dy"⟩ ⟨"db"⟩ p.M p.N none []) s = some F1 := by
        unfold execR colSumAlg; simp only [List.nil_append, stepStmtsR, stepStmtR, hLoop1, Option.bind]
      obtain ⟨F2, hRun2, hOut2, hFrame2⟩ :=
        runTriton1DGrid_spec (VeriTile.NanoGPT.Linear.Triton.Kernel.gradB p.M p.N p.BLOCK) ⟨"db"⟩ p.N s
          (fun o => gradB dy o)
          (fun o => VeriTile.NanoGPT.Linear.Triton.gradB_correct _ dy o p.BLOCK h rfl (fun _ _ => rfl))
      have hSrc : tritonLinearDbFrontend.run p R s = some F2 := by
        dsimp only [tritonLinearDbFrontend]; simp only [h, ↓reduceIte, hRun2]
      rw [hExecAlg, hSrc]; simp only [Option.map_some, Option.some.injEq]
      funext reg off
      by_cases hhit : reg = ⟨"db"⟩ ∧ off < p.N
      · rcases hhit with ⟨rfl, hoff⟩
        rw [hOut1 off (Nat.zero_le _) hoff, hOut2 ⟨off, hoff⟩]; rfl
      · have hmiss : reg ≠ ⟨"db"⟩ ∨ p.N ≤ off := by
          by_cases hr : reg = ⟨"db"⟩
          · exact Or.inr (Nat.le_of_not_lt fun hlt => hhit ⟨hr, hlt⟩)
          · exact Or.inl hr
        rw [hFrame1 reg off (hmiss.imp id Or.inr), hFrame2 reg off hmiss]
    · simp only [h, ↓reduceIte] at hlow; cases hlow

/-- Initialize rank-0 `DistState` from `BlockState` for TileLang Linear backward `dB` (`dy → dY`). -/
def linDbDistInit (d : Backward.LinearDType) (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 ∧ a.region = ⟨(`dY).toString⟩ then
        Backward.cellOf d (s.readMem ⟨"dy"⟩ a.offset)
      else Backward.cellOf d 0 }

private theorem linDbDistInit_loadedDY (d : Backward.LinearDType) (M N : Nat) (s : BlockState) :
    Backward.LoadedMat `dY d (fun (r : Fin M) (o : Fin N) => s.readMem ⟨"dy"⟩ (r.val * N + o.val))
      (linDbDistInit d s) := by
  intro r o; simp [linDbDistInit, Backward.addr]

/-- TileLang Linear backward `dB` `FrontendSemantics`: reuses landed AST-driven
`Backward.compileReduceProgram` and `Backward.runReduceProgramGrid` directly (ZERO tag dispatch). -/
def tilelangLinearDbFrontend : FrontendSemantics Program where
  inputs _ := [⟨"dy"⟩]
  outputs _ := [⟨"db"⟩]
  run p R s :=
    match Backward.compileReduceProgram p with
    | .ok plan =>
      match tileDTypeToBwd plan.sliceOut.dtype with
      | .ok d =>
        let M := plan.kTotal
        let N := plan.gridXTotal
        open Classical in
        if 0 < plan.kBlk ∧ 0 < plan.gridXBlk ∧
            (∀ i : Fin (M * N), R.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val) then
          match Backward.runReduceProgramGrid R p
              (List.range (Params.ceilDiv N plan.gridXBlk)) (linDbDistInit d s) with
          | some σ' => some (projectVecOut s ⟨"db"⟩ `dB d.toFloatDType N σ')
          | none => none
        else none
      | .error _ => none
    | .error _ => none

/-- TileLang Linear backward `dB` `Projection`. -/
def tilelangLinearDbProjection : Projection tilelangLinearDbFrontend where
  lower p :=
    match Backward.compileReduceProgram p with
    | .ok plan =>
      match tileDTypeToBwd plan.sliceOut.dtype with
      | .ok d =>
        let M := plan.kTotal
        let N := plan.gridXTotal
        let bM := plan.kBlk
        let bN := plan.gridXBlk
        open Classical in
        if 0 < bM ∧ 0 < bN ∧ M % bM = 0 ∧ N % bN = 0 ∧
            plan = Backward.expectedDbPlan M N bM bN d Bool.false then
          some (colSumAlg ⟨"dy"⟩ ⟨"db"⟩ M N (some d.toFloatDType)
            [guardVecExact d.toFloatDType ⟨"dy"⟩ (M * N)])
        else none
      | .error _ => none
    | .error _ => none
  ports := by
    intro p k hlow
    cases hc : Backward.compileReduceProgram p with
    | error _ => simp [hc] at hlow
    | ok plan =>
      simp only [hc] at hlow
      cases hd : tileDTypeToBwd plan.sliceOut.dtype with
      | error _ => simp [hd] at hlow
      | ok d =>
        simp only [hd] at hlow
        split_ifs at hlow with hok
        · cases hlow; exact ⟨rfl, rfl⟩
  adequate := by
    intro p k hlow R s
    cases hc : Backward.compileReduceProgram p with
    | error _ => simp [hc] at hlow
    | ok plan =>
      simp only [hc] at hlow
      cases hd : tileDTypeToBwd plan.sliceOut.dtype with
      | error _ => simp [hd] at hlow
      | ok d =>
        simp only [hd] at hlow
        split_ifs at hlow with hok
        · cases hlow
          rcases hok with ⟨hbM, hbN, hdivM, hdivN, hplanEq⟩
          let gridM := plan.kTotal / plan.kBlk
          let gridN := plan.gridXTotal / plan.gridXBlk
          have hMEq : gridM * plan.kBlk = plan.kTotal := by
            rw [Nat.mul_comm]; exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hdivM)
          have hNEq : gridN * plan.gridXBlk = plan.gridXTotal := by
            rw [Nat.mul_comm]; exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hdivN)
          have hGridEq : ∀ sched σ,
              Backward.runReduceProgramGrid R p sched σ =
                Backward.runReduceProgramGrid R
                  (Backward.dbKernel (gridM * plan.kBlk) (gridN * plan.gridXBlk)
                    plan.kBlk plan.gridXBlk d) sched σ := by
            intro sched σ
            have hCta : ∀ bx σ',
                Backward.runReduceProgramCta R p bx σ' =
                  Backward.runReduceProgramCta R
                    (Backward.dbKernel (gridM * plan.kBlk) (gridN * plan.gridXBlk)
                      plan.kBlk plan.gridXBlk d) bx σ' := by
              intro bx σ'
              unfold Backward.runReduceProgramCta
              rw [hc, Backward.compile_dbKernel_eq, hMEq, hNEq, ← hplanEq]
            unfold Backward.runReduceProgramGrid
            congr 1; funext acc bx; cases acc <;> simp [Option.bind, hCta]
          by_cases hEx : ∀ i : Fin (plan.kTotal * plan.gridXTotal),
              R.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val
          · obtain ⟨s1, hG1, hM1⟩ := stepStmtR_guardVecExact_ok R d.toFloatDType ⟨"dy"⟩ _ s hEx
            obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
              colSumCLoop_spec R ⟨"dy"⟩ ⟨"db"⟩ plan.kTotal plan.gridXTotal (some d.toFloatDType)
                (by decide) s 0 (Nat.zero_le _) s1 (fun o => congrFun (congrFun hM1 _) o)
            have hExecAlg : execR R (colSumAlg ⟨"dy"⟩ ⟨"db"⟩ plan.kTotal plan.gridXTotal
                (some d.toFloatDType)
                [guardVecExact d.toFloatDType ⟨"dy"⟩ (plan.kTotal * plan.gridXTotal)]) s = some F1 := by
              unfold execR colSumAlg
              simp only [List.cons_append, List.nil_append, stepStmtsR, hG1, stepStmtR, hLoop1, Option.bind]
            let dy : Matrix (gridM * plan.kBlk) (gridN * plan.gridXBlk) :=
              fun r o => s.readMem ⟨"dy"⟩ (r.val * (gridN * plan.gridXBlk) + o.val)
            obtain ⟨σFinal, hTileRun, hTileOut, _⟩ :=
              Backward.linear_bwd_db_grid_canonical R gridM gridN plan.kBlk plan.gridXBlk d hbM hbN dy
                (linDbDistInit d s) (linDbDistInit_loadedDY d _ _ s)
                (fun r o => by
                  have h := hEx ⟨r.val * plan.gridXTotal + o.val, by
                    rw [← hMEq, ← hNEq]
                    have : r.val * (gridN * plan.gridXBlk) + o.val < (r.val + 1) * (gridN * plan.gridXBlk) := by
                      rw [Nat.add_mul, Nat.one_mul]; omega
                    exact lt_of_lt_of_le this (Nat.mul_le_mul_right _ r.isLt)⟩
                  simpa [dy, hNEq] using h)
            have hCD : Params.ceilDiv plan.gridXTotal plan.gridXBlk = gridN := by
              rw [← hNEq]; exact Backward.ceildiv_mul_eq gridN plan.gridXBlk hbN
            have hSrc : tilelangLinearDbFrontend.run p R s =
                some (projectVecOut s ⟨"db"⟩ `dB d.toFloatDType plan.gridXTotal σFinal) := by
              dsimp only [tilelangLinearDbFrontend]
              rw [hc]; dsimp only; rw [hd]; dsimp only
              simp only [hbM, hbN, hEx, implies_true, and_self, ↓reduceIte]
              rw [hCD, hGridEq, hTileRun]
            rw [hExecAlg, hSrc]; simp only [Option.map_some, Option.some.injEq]
            funext reg off
            by_cases hhit : reg = ⟨"db"⟩ ∧ off < plan.gridXTotal
            · rcases hhit with ⟨rfl, hoff⟩
              rw [hOut1 off (Nat.zero_le _) hoff]
              unfold projectVecOut; simp only [hoff, and_self, ↓reduceIte]
              have h2 := hTileOut ⟨off, by rwa [hNEq]⟩
              change MemCell.real _ = MemCell.of .real (readFloat d.toFloatDType (σFinal.cell (Backward.addr `dB off)))
              rw [h2, storeCell_readFloat]
              have hSumEq : (∑ r : Fin plan.kTotal, s.readMem ⟨"dy"⟩ (r.val * plan.gridXTotal + off)) =
                  gradB dy ⟨off, by rwa [hNEq]⟩ := by
                unfold gradB; simp only [dy, hNEq]
                exact Fintype.sum_equiv (finCongr hMEq.symm) _ _ fun _ => rfl
              rw [hSumEq]; rfl
            · have hmiss : reg ≠ ⟨"db"⟩ ∨ plan.gridXTotal ≤ off := by
                by_cases hr : reg = ⟨"db"⟩
                · exact Or.inr (Nat.le_of_not_lt fun hlt => hhit ⟨hr, hlt⟩)
                · exact Or.inl hr
              rw [hFrame1 reg off (hmiss.imp id Or.inr), hM1]
              unfold projectVecOut; simp only [hhit, ↓reduceIte]
          · have hG1 := stepStmtR_guardVecExact_fail R d.toFloatDType ⟨"dy"⟩ _ s hEx
            have hExecAlg : execR R (colSumAlg ⟨"dy"⟩ ⟨"db"⟩ plan.kTotal plan.gridXTotal
                (some d.toFloatDType)
                [guardVecExact d.toFloatDType ⟨"dy"⟩ (plan.kTotal * plan.gridXTotal)]) s = none := by
              unfold execR colSumAlg; simp [stepStmtsR, hG1]
            have hSrc : tilelangLinearDbFrontend.run p R s = none := by
              dsimp only [tilelangLinearDbFrontend]
              rw [hc]; dsimp only; rw [hd]; dsimp only
              have hCond : ¬ (0 < plan.kBlk ∧ 0 < plan.gridXBlk ∧
                  ∀ i : Fin (plan.kTotal * plan.gridXTotal),
                    R.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val) :=
                fun ⟨_, _, h1⟩ => hEx h1
              simp [hCond]
            rw [hExecAlg, hSrc]

/-- **Headline Theorem 3d (Linear Backward `dB`, Frozen V2.1 `CrossFrontendEquiv`):**
Landed Triton `Linear.Triton.Kernel.gradB` and landed TileLang `Linear.TileLang.Backward.dbKernel`
(`#205`) are cross-frontend equivalent (`original ≡[.triv] candidate`) through the shared base. -/
theorem linear_bwd_db_crossFrontend_equiv
    {gridM gridN blockM blockN BLOCK : Nat}
    (d : Backward.LinearDType)
    (hbM : 0 < blockM) (hbN : 0 < blockN)
    (hCover : gridM * blockM ≤ BLOCK)
    (s : BlockState) :
    CrossFrontendEquiv tritonLinearDbProjection tilelangLinearDbProjection
      ⟨gridM * blockM, gridN * blockN, BLOCK⟩
      (Backward.dbKernel (gridM * blockM) (gridN * blockN) blockM blockN d) .triv s := by
  let M := gridM * blockM
  let N := gridN * blockN
  have hComp := Backward.compile_dbKernel_eq M N blockM blockN d
  have hL : tritonLinearDbProjection.lower ⟨M, N, BLOCK⟩ =
      some (colSumAlg ⟨"dy"⟩ ⟨"db"⟩ M N none []) := by
    change (if M ≤ BLOCK then _ else none) = _; dsimp only [M]; simp only [hCover, ↓reduceIte]
  have hR : tilelangLinearDbProjection.lower (Backward.dbKernel M N blockM blockN d) =
      some (colSumAlg ⟨"dy"⟩ ⟨"db"⟩ M N (some d.toFloatDType)
        [guardVecExact d.toFloatDType ⟨"dy"⟩ (M * N)]) := by
    dsimp only [tilelangLinearDbProjection]
    rw [hComp]; dsimp only [Backward.expectedDbPlan]
    rw [tileDTypeToBwd_eq d]; dsimp only
    dsimp only [M, N]
    simp only [hbM, hbN, Nat.mul_mod_left, and_self, ↓reduceIte]
  obtain ⟨F1, hLoop1, hOut1, hFrame1⟩ :=
    colSumCLoop_spec .triv ⟨"dy"⟩ ⟨"db"⟩ M N none (by decide) s 0 (Nat.zero_le N) s (fun _ => rfl)
  have hA1 : execR .triv (colSumAlg ⟨"dy"⟩ ⟨"db"⟩ M N none []) s = some F1 := by
    unfold execR colSumAlg; simp only [List.nil_append, stepStmtsR, stepStmtR, hLoop1, Option.bind]
  obtain ⟨s1, hG1, hM1⟩ := stepStmtR_guardVecExact_ok .triv d.toFloatDType ⟨"dy"⟩ (M * N) s (fun _ => rfl)
  obtain ⟨F2, hLoop2, hOut2, hFrame2⟩ :=
    colSumCLoop_spec .triv ⟨"dy"⟩ ⟨"db"⟩ M N (some d.toFloatDType) (by decide) s 0 (Nat.zero_le N) s1
      (fun o => congrFun (congrFun hM1 _) o)
  have hA2 : execR .triv (colSumAlg ⟨"dy"⟩ ⟨"db"⟩ M N (some d.toFloatDType)
      [guardVecExact d.toFloatDType ⟨"dy"⟩ (M * N)]) s = some F2 := by
    unfold execR colSumAlg
    simp only [List.cons_append, List.nil_append, stepStmtsR, hG1, stepStmtR, hLoop2, Option.bind]
  refine crossFrontendEquiv_of_execR_agree tritonLinearDbProjection tilelangLinearDbProjection
    ⟨M, N, BLOCK⟩ (Backward.dbKernel M N blockM blockN d) .triv s hL hR rfl rfl hA1 hA2 ?_
  intro idx off
  have hOutName : (tritonLinearDbFrontend.outputs ⟨M, N, BLOCK⟩).get idx = ⟨"db"⟩ := by
    fin_cases idx; rfl
  rw [hOutName]
  by_cases hhit : off < N
  · rw [hOut1 off (Nat.zero_le _) hhit, hOut2 off (Nat.zero_le _) hhit]; rfl
  · have hmiss : (⟨"db"⟩ : RegionName) ≠ ⟨"db"⟩ ∨ off < 0 ∨ N ≤ off := Or.inr (Or.inr (Nat.le_of_not_lt hhit))
    rw [hFrame1 ⟨"db"⟩ off hmiss, hFrame2 ⟨"db"⟩ off hmiss, hM1]

/-- **Discriminating Universal (`∀ P₂`) Negative Control 3d (Linear Backward `dB`):**
The landed live AST mutation `Backward.dbClearTrueKernel 2 1 1 1 d` (`clear = True` on
`T.reduce_sum`) overwrites `db_local` on each M-tile and retains only row 1, refuting frozen
V2.1 `CrossFrontendEquiv` against Triton `Kernel.gradB` for EVERY `Projection P₂` of
`tilelangLinearDbFrontend` whenever `dy[0, 0] ≠ 0`. -/
theorem neg_linear_bwd_db_clear_true_not_crossFrontend (BLOCK : Nat) (hCover : 2 ≤ BLOCK)
    (d : Backward.LinearDType) (s : BlockState)
    (hDy0Nz : s.readMem ⟨"dy"⟩ 0 ≠ 0) :
    ∀ P₂ : Projection tilelangLinearDbFrontend,
      ¬ CrossFrontendEquiv tritonLinearDbProjection P₂
          ⟨2, 1, BLOCK⟩ (Backward.dbClearTrueKernel 2 1 1 1 d) .triv s := by
  let dy : Matrix (2 * 1) (1 * 1) := fun r o => s.readMem ⟨"dy"⟩ (r.val * 1 + o.val)
  have hNe : (∑ lm : Fin 1, dy ⟨(2 - 1) * 1 + lm.val, by omega⟩ ⟨0, by omega⟩) ≠ gradB dy ⟨0, by omega⟩ := by
    unfold gradB
    simp only [Fin.sum_univ_one, dy, Fin.val_zero, Nat.zero_mul, Nat.one_mul, Nat.zero_add, Nat.add_zero]
    intro h
    have h2 : s.readMem ⟨"dy"⟩ 1 = ∑ x : Fin 2, s.readMem ⟨"dy"⟩ x.val := by
      simpa using h
    rw [Fin.sum_univ_two] at h2
    simp only [Fin.val_zero, Fin.val_one] at h2
    exact hDy0Nz (by linarith)
  have hL : tritonLinearDbProjection.lower ⟨2, 1, BLOCK⟩ =
      some (colSumAlg ⟨"dy"⟩ ⟨"db"⟩ 2 1 none []) := by
    change (if 2 ≤ BLOCK then _ else none) = _; simp [hCover]
  obtain ⟨F1, hLoop1, hOut1, _⟩ :=
    colSumCLoop_spec .triv ⟨"dy"⟩ ⟨"db"⟩ 2 1 none (by decide) s 0 (Nat.zero_le 1) s (fun _ => rfl)
  have hA1 : execR .triv (colSumAlg ⟨"dy"⟩ ⟨"db"⟩ 2 1 none []) s = some F1 := by
    unfold execR colSumAlg; simp only [List.nil_append, stepStmtsR, stepStmtR, hLoop1, Option.bind]
  obtain ⟨σBad, hBadCta, hBadNe⟩ :=
    Backward.negative_db_clear_true_disagrees 2 1 1 1 d (by omega) (by omega)
      ⟨0, by omega⟩ ⟨0, by omega⟩ dy (linDbDistInit d s) (linDbDistInit_loadedDY d 2 1 s) hNe
  have hComp := Backward.compile_dbClearTrueKernel_eq 2 1 1 1 d
  have hRightRun : tilelangLinearDbFrontend.run (Backward.dbClearTrueKernel 2 1 1 1 d) .triv s =
      some (projectVecOut s ⟨"db"⟩ `dB d.toFloatDType 1 σBad) := by
    dsimp only [tilelangLinearDbFrontend]
    rw [hComp]; dsimp only [Backward.expectedDbPlan]
    rw [tileDTypeToBwd_eq d]; dsimp only
    have hcd : Params.ceilDiv 1 1 = 1 := by decide
    have hExTriv : (0 < 1 ∧ 0 < 1 ∧
        ∀ i : Fin (2 * 1), RoundingModel.triv.round d.toFloatDType (s.readMem ⟨"dy"⟩ i.val) = s.readMem ⟨"dy"⟩ i.val) :=
      ⟨by omega, by omega, fun _ => rfl⟩
    simp only [hExTriv, ↓reduceIte, hcd,
      List.range_one, Backward.runReduceProgramGrid, List.foldl_cons, List.foldl_nil, Option.bind_some]
    change (match Backward.runReduceProgramCta .triv (Backward.dbClearTrueKernel (2 * 1) (1 * 1) 1 1 d) 0 (linDbDistInit d s) with
      | some σ' => some (projectVecOut s ⟨"db"⟩ `dB d.toFloatDType 1 σ') | none => none) = _
    rw [hBadCta]
  refine not_crossFrontendEquiv_of_run_disagree tritonLinearDbProjection
    ⟨2, 1, BLOCK⟩ (Backward.dbClearTrueKernel 2 1 1 1 d) .triv s
    hL hA1 hRightRun ⟨0, by simp [tritonLinearDbFrontend]⟩ 0 ?_
  have hL0 := hOut1 0 (Nat.zero_le _) (by omega)
  change F1.mem ⟨"db"⟩ 0 ≠ (projectVecOut s ⟨"db"⟩ `dB d.toFloatDType 1 σBad).mem ⟨"db"⟩ 0
  rw [hL0]
  unfold projectVecOut
  simp only [Nat.zero_lt_one, and_self, ↓reduceIte]
  intro hEq
  have hv := congrArg (fun c => c.readAs .real) hEq
  simp only [MemCell.real, MemCell.readAs_of_same, Option.some.injEq] at hv
  -- `σBad.cell (addr dB 0)` has dtype `d.toTileDType`, and its readFloat equals `gradB dy 0`,
  -- contradicting `hBadNe : σBad.cell (addr dB 0) ≠ cellOf d (gradB dy 0)`.
  -- Extract the exact cell value from `hBadCta` via `readFloat`!
  have hReadEq : readFloat d.toFloatDType (σBad.cell (Backward.addr `dB 0)) = some (gradB dy ⟨0, by omega⟩) := by
    have hSum : (∑ r : Fin 2, s.readMem ⟨"dy"⟩ (r.val * 1 + 0)) = gradB dy ⟨0, by omega⟩ := by
      unfold gradB; simp [dy]
    rw [← hSum]; exact hv.symm
  -- Since `readFloat d.toFloatDType c = some v` only holds when `c = cellOf d v`, we get `hBadNe` contradiction.
  apply hBadNe
  cases hcell : σBad.cell (Backward.addr `dB 0) with
  | mk dt v =>
    rw [hcell] at hReadEq
    cases d <;> cases dt
    all_goals
      simp only [readFloat, MemCell.readAs, Backward.LinearDType.toFloatDType, FloatDType.toTileDType,
        FloatDType.toWithBot, Backward.cellOf, ↓reduceDIte, reduceCtorEq] at hReadEq ⊢
    all_goals
      (try cases hReadEq)
    all_goals rfl

/-! ## Section 6: Axiom Cleanliness Audit -/

#axiomsClean tritonLinearFwdProjection
#axiomsClean tilelangLinearFwdProjection
#axiomsClean linear_forward_crossFrontend_equiv
#axiomsClean neg_linear_forward_untransposed_w_not_crossFrontend
#axiomsClean tritonLinearDxProjection
#axiomsClean tilelangLinearDxProjection
#axiomsClean linear_bwd_dx_crossFrontend_equiv
#axiomsClean neg_linear_bwd_dx_wrong_trans_not_crossFrontend
#axiomsClean tritonLinearDwProjection
#axiomsClean tilelangLinearDwProjection
#axiomsClean linear_bwd_dw_crossFrontend_equiv
#axiomsClean neg_linear_bwd_dw_no_trans_not_crossFrontend
#axiomsClean tritonLinearDbProjection
#axiomsClean tilelangLinearDbProjection
#axiomsClean linear_bwd_db_crossFrontend_equiv
#axiomsClean neg_linear_bwd_db_clear_true_not_crossFrontend

end
end VeriTile.Bench.NanoGPT.Equiv.Batch1.Linear
