import bench.nanogpt.equiv.Batch1.Common
import bench.nanogpt.embedding.triton.Forward
import bench.nanogpt.embedding.triton.Backward
import bench.nanogpt.embedding.tilelang.Correct

/-!
# Batch 1, Family 1: Embedding (`Triton ≡ TileLang`)

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` (`original ≡[.triv] candidate`)
between the landed Triton (`bench/nanogpt/embedding/triton/{Forward,Backward}.lean`,
signed `#199`) and landed TileLang (`bench/nanogpt/embedding/tilelang/{Kernels,Correct}.lean`,
`#200`) versions of nanoGPT token + position embedding for **both forward and backward**:

1. **Forward (`embedding_forward_crossFrontend_equiv`):**
   Whole-grid equivalence over all `N` tokens and `C` embedding channels (`0 < T < 2^31`,
   `0 < N ≤ 2^31`, `0 < C ≤ 2^31`, `C ≤ BLOCK`, `V ≤ 2^63`) under `Spec.IdsInRange V`.
   - Triton side executes the landed `Embedding.fwd` kernel (`Embedding.forwardKernel`)
     per token across `Fin N` (`embedding_forward_agrees_with_triton_launch` connects
     directly to signed `Embedding.forward_correct`).
   - TileLang side executes `p : Program` directly via `Program.evalFloatThread` over
     `canonicalGridOrder N C` (zero tag dispatch, zero hand-copied expected values).
2. **Backward (`embedding_backward_crossFrontend_equiv` + `embedding_backward_schedule_equiv`):**
   Whole-grid equivalence handling **repeated token IDs**, **position wrap-around `n % T`**,
   and **tied weights** (`dWte` initialized to `dLmHead` → `Spec.wteGradTied`, `dWpe` → `initWpe + Spec.wpeGrad`).
   - Triton side executes the landed `Embedding.bwd` kernel (`Embedding.backwardKernel`) via
     `Kernel.AtomicTraceStatefulList` and applies `Trace.atomicAddRealSum` across all tokens.
   - TileLang side parses the quoted `Program` AST directly, runs the scalar prefix via
     `Expr.step`, elaborates each `T.atomic_add` via A3.6 `Statement.tileOp` and signed A5.6
     `Embedding.Tile.evalAtomicAddStmt` (`atomicRMW .add`), and applies each emitted update.
   - `embedding_backward_schedule_equiv` additionally bridges signed Triton
     `Embedding.backward_correct` (arbitrary permutation `sched.Perm (allEvents runs)`) with
     TileLang `Embedding.Tile.backward_correct` (every complete concurrent S3 interleaving).
3. **Discriminating universal (`∀ P₂`) negative controls:**
   - `neg_embedding_forward_no_pos_not_crossFrontend`: landed TileLang `noPosForwardKernel`
     (omitting `+ Wpe[pos, c]`) executed via `Program.evalFloatThread` refutes
     `CrossFrontendEquiv` for every `Projection P₂` whenever `Wpe[0, 0] ≠ 0`.
   - `neg_embedding_backward_store_scatter_not_crossFrontend`: landed TileLang
     `storeScatterBackwardKernel` (replacing `T.atomic_add` with plain global stores) fails
     AST-driven atomic emission and refutes `CrossFrontendEquiv` for every `Projection P₂`.

Claim class: **proved on an abstract model** (exact real arithmetic at `RoundingModel.triv`;
no IEEE-754 rounding claim — see `#1677`–`#1691` — and no GPU execution).
-/
namespace VeriTile.Bench.NanoGPT.Equiv.Batch1.Embedding

open scoped BigOperators
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Equiv
open VeriTile.Bench.NanoGPT.Embedding
open VeriTile.Bench.NanoGPT.Embedding.Tile
open VeriTile.Bench.NanoGPT.Equiv.Batch1

noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 4000000

private def setPid0 (s : BlockState) (k : Nat) : BlockState :=
  { s with pids := Function.update s.pids 0 k }

private theorem stepForLoopAuxR_self (R : RoundingModel) (var : RegName) (n : Nat)
    (body : List Stmt) (s : BlockState) :
    stepForLoopAuxR R var n n body s = some s := by
  unfold stepForLoopAuxR
  simp

private theorem stepForLoopAuxR_lt (R : RoundingModel) (var : RegName) (k n : Nat)
    (body : List Stmt) (s : BlockState) (hlt : k < n) :
    stepForLoopAuxR R var k n body s =
      (stepStmtsR R body (s.setReg var .nat [] (Tile.scalar k))).bind
        (stepForLoopAuxR R var (k + 1) n body) := by
  conv_lhs => unfold stepForLoopAuxR
  simp only [hlt, ↓reduceIte]
  cases stepStmtsR R body (s.setReg var .nat [] (Tile.scalar k)) <;> rfl

private theorem evalOpR_load_int (R : RoundingModel) (reg : RegionName) (offOp : Op .nat [])
    (s : BlockState) (off : Nat)
    (hoff : evalOpR R offOp s = some (Tile.scalar off)) :
    evalOpR R (.load .int (.region reg offOp) .none) s =
      some (Tile.scalar (s.readMemValue .int reg off)) := by
  rw [evalOpR.eq_def]
  simp only [hoff, bind, Option.bind, Tile.scalar]
  rfl

private theorem evalOpR_assign_real (R : RoundingModel) (name : RegName) (e : Op .real [])
    (s : BlockState) (v : ℝ) (he : evalOpR R e s = some (Tile.scalar (some v))) :
    stepStmtR R (.assign .real [] name e) s = some (s.setReg name .real [] (Tile.scalar (some v))) := by
  unfold stepStmtR
  simp only [he, bind, Option.bind]

private theorem finRange_split (N n0 : Nat) (h : n0 < N) :
    List.finRange N = (List.finRange N).take n0 ++ ⟨n0, h⟩ :: (List.finRange N).drop (n0 + 1) := by
  apply List.ext_getElem
  · simp; omega
  · intro i hi1 hi2
    by_cases hlt : i < n0
    · rw [List.getElem_append_left (by simp; omega), List.getElem_take]
    · by_cases heq : i = n0
      · subst heq
        rw [List.getElem_append_right (by simp)]
        simp [Nat.min_eq_left (Nat.le_of_lt h)]
      · have hlenT : ((List.finRange N).take n0).length = n0 := by simp; omega
        rw [List.getElem_append_right (by omega)]
        have hgt : 0 < i - ((List.finRange N).take n0).length := by omega
        obtain ⟨d, hd⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hgt)
        simp only [hd, List.getElem_cons_succ, List.getElem_drop, List.getElem_finRange]
        apply Fin.ext
        simp only [Fin.val_cast, Fin.val_mk]
        omega

private theorem int64_of_range {V : Nat} (hV : V ≤ 2 ^ 63) {z : ℤ}
    (h0 : 0 ≤ z) (h1 : z < (V : ℤ)) : -(2 ^ 63 : ℤ) ≤ z ∧ z < 2 ^ 63 :=
  ⟨Int.le_trans (by decide) h0, Int.lt_of_lt_of_le h1 (by exact_mod_cast hV)⟩

/-! ## Section 1: Embedding Forward (Whole-Grid `CrossFrontendEquiv`) -/

/-- Triton whole-grid embedding forward program descriptor wrapping landed
`Embedding.Kernels.forwardKernel`. -/
structure TritonEmbFwdProg where
  N : Nat
  T_seq : Nat
  V : Nat
  C : Nat
  BLOCK : Nat

/-- Run landed Triton `Embedding.fwd` sequentially for tokens `0, ..., n - 1`
(all rows are disjoint, so sequential execution matches every ordinary launch). -/
def runTritonEmbFwdLoop (T C BLOCK : Nat) : Nat → BlockState → Option BlockState
  | 0, s => some s
  | k + 1, s => do
      let sPrev ← runTritonEmbFwdLoop T C BLOCK k s
      let sRow ← exec (Embedding.fwd ⟨"Idx"⟩ ⟨"Wte"⟩ ⟨"Wpe"⟩ ⟨"Out"⟩ T C BLOCK) (setPid0 sPrev k)
      some { sPrev with mem := sRow.mem }

theorem runTritonEmbFwdLoop_spec (T C BLOCK : Nat) (hC : C ≤ BLOCK) (hT : 0 < T) :
    ∀ (k : Nat) (s : BlockState),
      ∃ F, runTritonEmbFwdLoop T C BLOCK k s = some F ∧
        (∀ (n : Nat) (c : Fin C), n < k →
          F.mem ⟨"Out"⟩ (n * C + c.val) =
            MemCell.real (Embedding.fwdValue ⟨"Idx"⟩ ⟨"Wte"⟩ ⟨"Wpe"⟩ T C BLOCK s n (Embedding.lane hC c))) ∧
        (∀ r o, (r ≠ ⟨"Out"⟩ ∨ ∀ n < k, ∀ c : Fin C, o ≠ n * C + c.val) →
          F.mem r o = s.mem r o) := by
  intro k
  induction k with
  | zero =>
    intro s
    exact ⟨s, rfl, fun _ _ hn => by omega, fun _ _ _ => rfl⟩
  | succ k ih =>
    intro s
    obtain ⟨sPrev, hPrev, hOutPrev, hFramePrev⟩ := ih s
    obtain ⟨sRow, hRow, hRowHit, hRowFrame⟩ :=
      Embedding.fwd_exec ⟨"Idx"⟩ ⟨"Wte"⟩ ⟨"Wpe"⟩ ⟨"Out"⟩ T C BLOCK (setPid0 sPrev k) hT
    have hOutNeIdx : (⟨"Idx"⟩ : RegionName) ≠ ⟨"Out"⟩ := by decide
    have hOutNeWte : (⟨"Wte"⟩ : RegionName) ≠ ⟨"Out"⟩ := by decide
    have hOutNeWpe : (⟨"Wpe"⟩ : RegionName) ≠ ⟨"Out"⟩ := by decide
    have hPrevIdx : ∀ o, sPrev.mem ⟨"Idx"⟩ o = s.mem ⟨"Idx"⟩ o :=
      fun o => hFramePrev ⟨"Idx"⟩ o (Or.inl hOutNeIdx)
    have hPrevWte : ∀ o, sPrev.mem ⟨"Wte"⟩ o = s.mem ⟨"Wte"⟩ o :=
      fun o => hFramePrev ⟨"Wte"⟩ o (Or.inl hOutNeWte)
    have hPrevWpe : ∀ o, sPrev.mem ⟨"Wpe"⟩ o = s.mem ⟨"Wpe"⟩ o :=
      fun o => hFramePrev ⟨"Wpe"⟩ o (Or.inl hOutNeWpe)
    have hFwdValEq : ∀ c : Fin C,
        Embedding.fwdValue ⟨"Idx"⟩ ⟨"Wte"⟩ ⟨"Wpe"⟩ T C BLOCK (setPid0 sPrev k) k (Embedding.lane hC c) =
          Embedding.fwdValue ⟨"Idx"⟩ ⟨"Wte"⟩ ⟨"Wpe"⟩ T C BLOCK s k (Embedding.lane hC c) := by
      intro c
      have hidx : (setPid0 sPrev k).readMemValue .int ⟨"Idx"⟩ k = s.readMemValue .int ⟨"Idx"⟩ k := by
        simp [BlockState.readMemValue, BlockState.readMemTyped, setPid0, hPrevIdx]
      have hwte : ∀ o, (setPid0 sPrev k).readMem ⟨"Wte"⟩ o = s.readMem ⟨"Wte"⟩ o := fun o => by
        simp [BlockState.readMem, setPid0, hPrevWte]
      have hwpe : ∀ o, (setPid0 sPrev k).readMem ⟨"Wpe"⟩ o = s.readMem ⟨"Wpe"⟩ o := fun o => by
        simp [BlockState.readMem, setPid0, hPrevWpe]
      simp [Embedding.fwdValue, Embedding.lane, c.isLt, hidx, hwte, hwpe]
    refine ⟨{ sPrev with mem := sRow.mem }, ?_, ?_, ?_⟩
    · simp only [runTritonEmbFwdLoop, hPrev, hRow, bind, Option.bind]
    · intro n c hn
      by_cases hnk : n = k
      · subst hnk
        have hh := hRowHit hC c
        have hpid0 : (setPid0 sPrev n).pids 0 = n := by simp [setPid0]
        rw [hpid0] at hh
        exact hh.trans (congrArg MemCell.real (hFwdValEq c))
      · have hnlt : n < k := by omega
        have hpres := hRowFrame ⟨"Out"⟩ (n * C + c.val) (Or.inr fun j hjC _ heq => by
          have hpid0 : (setPid0 sPrev k).pids 0 = k := by simp [setPid0]
          rw [hpid0] at heq
          have hrow := Embedding.row_eq c.isLt hjC heq
          exact hnk hrow.1)
        exact hpres.trans (hOutPrev n c hnlt)
    · intro r o h
      have hrowP : sRow.mem r o = (setPid0 sPrev k).mem r o := by
        apply hRowFrame
        rcases h with hr | ho
        · exact Or.inl hr
        · exact Or.inr fun j hjC _ => by
            have hpid0 : (setPid0 sPrev k).pids 0 = k := by simp [setPid0]
            rw [hpid0]
            exact ho k (Nat.lt_succ_self k) ⟨j, hjC⟩
      exact hrowP.trans (hFramePrev r o (h.imp id fun ho n hn => ho n (Nat.lt_succ_of_lt hn)))

/-- Triton whole-grid embedding forward frontend: executes landed `Embedding.fwd` over all
`N` tokens when `0 < T_seq ∧ 0 < N ∧ 0 < C ∧ C ≤ BLOCK`. -/
def tritonEmbeddingFwdFrontend : FrontendSemantics TritonEmbFwdProg where
  inputs _ := [⟨"Idx"⟩, ⟨"Wte"⟩, ⟨"Wpe"⟩]
  outputs _ := [⟨"Out"⟩]
  run p _R s :=
    if 0 < p.T_seq ∧ 0 < p.N ∧ 0 < p.C ∧ p.C ≤ p.BLOCK then
      runTritonEmbFwdLoop p.T_seq p.C p.BLOCK p.N s
    else none

/-- Lowered `AlgKernel` for embedding forward (`withTileLangGuards = Bool.false` for exact Triton `.real`
stores; `withTileLangGuards = Bool.true` for TileLang `.fp32` stores with `guardIntRangeStmt`). -/
def embFwdAlg (N T_seq V C : Nat) (withTileLangGuards : Bool) : AlgKernel where
  inputs := [⟨"Idx"⟩, ⟨"Wte"⟩, ⟨"Wpe"⟩]
  outputs := [⟨"Out"⟩]
  body :=
    (if withTileLangGuards then [guardIntRangeStmt ⟨"Idx"⟩ N V] else []) ++
    [ .forLoop "n" N
        [ .forLoop "c" C
            [ .store .real []
                (.region ⟨"Out"⟩
                  (.add .nat .nil
                    (.mul .nat .nil (.ref .nat [] "n") (.constNat C))
                    (.ref .nat [] "c")))
                (let valOp : Op .real [] :=
                  .add .real .nil
                    (.load .real
                      (.region ⟨"Wte"⟩
                        (.castIntToNat
                          (.add .int .nil
                            (.mul .int .nil
                              (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none)
                              (.constInt C))
                            (.castNatToInt (.ref .nat [] "c")))))
                      .none)
                    (.load .real
                      (.region ⟨"Wpe"⟩
                        (.add .nat .nil
                          (.mul .nat .nil
                            (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq))
                            (.constNat C))
                          (.ref .nat [] "c")))
                      .none)
                 if withTileLangGuards then roundVia .fp32 valOp else valOp)
                .none ] ] ]

private theorem evalOpR_embFwdCell (R : RoundingModel) (T_seq C n c : Nat)
    (withRound : Bool) (s : BlockState)
    (hn : s.regs .nat [] "n" = some (Tile.scalar n))
    (hc : s.regs .nat [] "c" = some (Tile.scalar c)) :
    let valOp : Op .real [] :=
      .add .real .nil
        (.load .real
          (.region ⟨"Wte"⟩
            (.castIntToNat
              (.add .int .nil
                (.mul .int .nil
                  (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none)
                  (.constInt C))
                (.castNatToInt (.ref .nat [] "c")))))
          .none)
        (.load .real
          (.region ⟨"Wpe"⟩
            (.add .nat .nil
              (.mul .nat .nil
                (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq))
                (.constNat C))
              (.ref .nat [] "c")))
          .none)
    let rawVal : ℝ :=
      s.readMem ⟨"Wte"⟩ (Int.toNat (s.readMemValue .int ⟨"Idx"⟩ n * C + (c : Int))) +
      s.readMem ⟨"Wpe"⟩ ((n % T_seq) * C + c)
    evalOpR R (if withRound then roundVia .fp32 valOp else valOp) s =
      some (Tile.scalar (some (if withRound then R.round .fp32 rawVal else rawVal))) := by
  intro valOp rawVal
  have hrefN : evalOpR R (.ref .nat [] "n") s = some (Tile.scalar n) := by
    conv_lhs => unfold evalOpR
    exact hn
  have hrefC : evalOpR R (.ref .nat [] "c") s = some (Tile.scalar c) := by
    conv_lhs => unfold evalOpR
    exact hc
  have hloadIdx : evalOpR R (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none) s =
      some (Tile.scalar (s.readMemValue .int ⟨"Idx"⟩ n)) :=
    evalOpR_load_int R ⟨"Idx"⟩ (.ref .nat [] "n") s n hrefN
  have hconstC : evalOpR R (.constInt C) s = some (Tile.scalar (C : Int)) := by unfold evalOpR; rfl
  have hmulIdx : evalOpR R (.mul .int .nil (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none) (.constInt C)) s =
      some (Tile.scalar (s.readMemValue .int ⟨"Idx"⟩ n * (C : Int))) := by
    conv_lhs => unfold evalOpR
    rw [hloadIdx, hconstC]; rfl
  have hcastC : evalOpR R (.castNatToInt (.ref .nat [] "c")) s = some (Tile.scalar (c : Int)) := by
    conv_lhs => unfold evalOpR
    rw [hrefC]; rfl
  have haddIdx : evalOpR R (.add .int .nil
      (.mul .int .nil (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none) (.constInt C))
      (.castNatToInt (.ref .nat [] "c"))) s =
      some (Tile.scalar (s.readMemValue .int ⟨"Idx"⟩ n * (C : Int) + (c : Int))) := by
    conv_lhs => unfold evalOpR
    rw [hmulIdx, hcastC]; rfl
  have htoNat : evalOpR R (.castIntToNat (.add .int .nil
      (.mul .int .nil (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none) (.constInt C))
      (.castNatToInt (.ref .nat [] "c")))) s =
      some (Tile.scalar (Int.toNat (s.readMemValue .int ⟨"Idx"⟩ n * (C : Int) + (c : Int)))) := by
    conv_lhs => unfold evalOpR
    rw [haddIdx]; rfl
  have hloadWte : evalOpR R (.load .real (.region ⟨"Wte"⟩ (.castIntToNat (.add .int .nil
      (.mul .int .nil (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none) (.constInt C))
      (.castNatToInt (.ref .nat [] "c"))))) .none) s =
      some (Tile.scalar (some (s.readMem ⟨"Wte"⟩ (Int.toNat (s.readMemValue .int ⟨"Idx"⟩ n * (C : Int) + (c : Int)))))) :=
    evalOpR_load_real R ⟨"Wte"⟩ _ s _ htoNat
  have hconstT : evalOpR R (.constNat T_seq) s = some (Tile.scalar T_seq) := by unfold evalOpR; rfl
  have hconstCN : evalOpR R (.constNat C) s = some (Tile.scalar C) := by unfold evalOpR; rfl
  have hmod : evalOpR R (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq)) s =
      some (Tile.scalar (n % T_seq)) := by
    conv_lhs => unfold evalOpR
    rw [hrefN, hconstT]; rfl
  have hmulPos : evalOpR R (.mul .nat .nil (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq)) (.constNat C)) s =
      some (Tile.scalar ((n % T_seq) * C)) := by
    conv_lhs => unfold evalOpR
    rw [hmod, hconstCN]; rfl
  have haddPos : evalOpR R (.add .nat .nil
      (.mul .nat .nil (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq)) (.constNat C))
      (.ref .nat [] "c")) s =
      some (Tile.scalar ((n % T_seq) * C + c)) := by
    conv_lhs => unfold evalOpR
    rw [hmulPos, hrefC]; rfl
  have hloadWpe : evalOpR R (.load .real (.region ⟨"Wpe"⟩ (.add .nat .nil
      (.mul .nat .nil (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq)) (.constNat C))
      (.ref .nat [] "c"))) .none) s =
      some (Tile.scalar (some (s.readMem ⟨"Wpe"⟩ ((n % T_seq) * C + c)))) :=
    evalOpR_load_real R ⟨"Wpe"⟩ _ s _ haddPos
  have hval : evalOpR R valOp s = some (Tile.scalar (some rawVal)) := by
    dsimp only [valOp]
    conv_lhs => unfold evalOpR
    rw [hloadWte, hloadWpe]; rfl
  by_cases hwr : withRound = Bool.true
  · simp only [hwr]
    exact evalOpR_roundVia R .fp32 valOp s rawVal hval
  · simp only [hwr, ↓reduceIte]
    exact hval

private theorem embFwdInnerLoop_spec (R : RoundingModel) (T_seq C n : Nat) (withRound : Bool)
    (s0 : BlockState) (k : Nat) (hk : k ≤ C) (s : BlockState)
    (hn : s.regs .nat [] "n" = some (Tile.scalar n))
    (hIdx : ∀ o, s.mem ⟨"Idx"⟩ o = s0.mem ⟨"Idx"⟩ o)
    (hWte : ∀ o, s.mem ⟨"Wte"⟩ o = s0.mem ⟨"Wte"⟩ o)
    (hWpe : ∀ o, s.mem ⟨"Wpe"⟩ o = s0.mem ⟨"Wpe"⟩ o) :
    ∃ F, stepForLoopAuxR R "c" k C
      [ .store .real []
          (.region ⟨"Out"⟩
            (.add .nat .nil
              (.mul .nat .nil (.ref .nat [] "n") (.constNat C))
              (.ref .nat [] "c")))
          (let valOp : Op .real [] :=
            .add .real .nil
              (.load .real
                (.region ⟨"Wte"⟩
                  (.castIntToNat
                    (.add .int .nil
                      (.mul .int .nil
                        (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none)
                        (.constInt C))
                      (.castNatToInt (.ref .nat [] "c")))))
                .none)
              (.load .real
                (.region ⟨"Wpe"⟩
                  (.add .nat .nil
                    (.mul .nat .nil
                      (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq))
                      (.constNat C))
                    (.ref .nat [] "c")))
                .none)
           if withRound then roundVia .fp32 valOp else valOp)
          .none ] s = some F ∧
      F.regs .nat [] "n" = some (Tile.scalar n) ∧
      (∀ c : Nat, k ≤ c → c < C →
        let rawVal :=
          s0.readMem ⟨"Wte"⟩ (Int.toNat (s0.readMemValue .int ⟨"Idx"⟩ n * (C : Int) + (c : Int))) +
          s0.readMem ⟨"Wpe"⟩ ((n % T_seq) * C + c)
        F.mem ⟨"Out"⟩ (n * C + c) =
          MemCell.real (if withRound then R.round .fp32 rawVal else rawVal)) ∧
      (∀ r o, (r ≠ ⟨"Out"⟩ ∨ ∀ c, k ≤ c → c < C → o ≠ n * C + c) → F.mem r o = s.mem r o) := by
  by_cases heq : k = C
  · subst heq
    exact ⟨s, stepForLoopAuxR_self R "c" k _ s, hn, fun c h1 h2 => by omega, fun _ _ _ => rfl⟩
  · have hlt : k < C := by omega
    let s1 := s.setReg "c" .nat [] (Tile.scalar k)
    have hs1n : s1.regs .nat [] "n" = some (Tile.scalar n) := by
      simp [s1, BlockState.setReg, show ("n" : RegName) ≠ "c" by decide, hn]
    have hs1c : s1.regs .nat [] "c" = some (Tile.scalar k) := by
      simp [s1, BlockState.setReg]
    have hoff : evalOpR R (.add .nat .nil (.mul .nat .nil (.ref .nat [] "n") (.constNat C)) (.ref .nat [] "c")) s1 =
        some (Tile.scalar (n * C + k)) := by
      have h1 : evalOpR R (.ref .nat [] "n") s1 = some (Tile.scalar n) := by
        conv_lhs => unfold evalOpR
        exact hs1n
      have h2 : evalOpR R (.constNat C) s1 = some (Tile.scalar C) := by unfold evalOpR; rfl
      have h3 : evalOpR R (.mul .nat .nil (.ref .nat [] "n") (.constNat C)) s1 = some (Tile.scalar (n * C)) := by
        conv_lhs => unfold evalOpR
        rw [h1, h2]; rfl
      have h4 : evalOpR R (.ref .nat [] "c") s1 = some (Tile.scalar k) := by
        conv_lhs => unfold evalOpR
        exact hs1c
      conv_lhs => unfold evalOpR
      rw [h3, h4]; rfl
    have hval := evalOpR_embFwdCell R T_seq C n k withRound s1 hs1n hs1c
    have hvalEq : s1.readMem ⟨"Wte"⟩ (Int.toNat (s1.readMemValue .int ⟨"Idx"⟩ n * (C : Int) + (k : Int))) +
        s1.readMem ⟨"Wpe"⟩ ((n % T_seq) * C + k) =
        s0.readMem ⟨"Wte"⟩ (Int.toNat (s0.readMemValue .int ⟨"Idx"⟩ n * (C : Int) + (k : Int))) +
        s0.readMem ⟨"Wpe"⟩ ((n % T_seq) * C + k) := by
      have hi : s1.readMemValue .int ⟨"Idx"⟩ n = s0.readMemValue .int ⟨"Idx"⟩ n := by
        simp [s1, BlockState.setReg, BlockState.readMemValue, BlockState.readMemTyped, hIdx]
      have hw : ∀ o, s1.readMem ⟨"Wte"⟩ o = s0.readMem ⟨"Wte"⟩ o := fun o => by
        simp [s1, BlockState.setReg, BlockState.readMem, hWte]
      have hp : ∀ o, s1.readMem ⟨"Wpe"⟩ o = s0.readMem ⟨"Wpe"⟩ o := fun o => by
        simp [s1, BlockState.setReg, BlockState.readMem, hWpe]
      rw [hi, hw, hp]
    let rawValK :=
      s0.readMem ⟨"Wte"⟩ (Int.toNat (s0.readMemValue .int ⟨"Idx"⟩ n * (C : Int) + (k : Int))) +
      s0.readMem ⟨"Wpe"⟩ ((n % T_seq) * C + k)
    let vK := if withRound then R.round .fp32 rawValK else rawValK
    have hstep1 : stepStmtR R (.store .real []
        (.region ⟨"Out"⟩ (.add .nat .nil (.mul .nat .nil (.ref .nat [] "n") (.constNat C)) (.ref .nat [] "c")))
        (let valOp : Op .real [] :=
          .add .real .nil
            (.load .real
              (.region ⟨"Wte"⟩
                (.castIntToNat
                  (.add .int .nil
                    (.mul .int .nil
                      (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none)
                      (.constInt C))
                    (.castNatToInt (.ref .nat [] "c")))))
              .none)
            (.load .real
              (.region ⟨"Wpe"⟩
                (.add .nat .nil
                  (.mul .nat .nil
                    (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq))
                    (.constNat C))
                  (.ref .nat [] "c")))
              .none)
         if withRound then roundVia .fp32 valOp else valOp) .none) s1 =
        some (s1.writeMemTyped .real ⟨"Out"⟩ (n * C + k) (some vK)) :=
      stepStmtR_store_real R ⟨"Out"⟩ _ _ s1 (n * C + k) vK hoff (by simpa [rawValK, vK, hvalEq] using hval)
    let s2 := s1.writeMemTyped .real ⟨"Out"⟩ (n * C + k) (some vK)
    have hOutNeIdx : (⟨"Idx"⟩ : RegionName) ≠ ⟨"Out"⟩ := by decide
    have hOutNeWte : (⟨"Wte"⟩ : RegionName) ≠ ⟨"Out"⟩ := by decide
    have hOutNeWpe : (⟨"Wpe"⟩ : RegionName) ≠ ⟨"Out"⟩ := by decide
    obtain ⟨F, hRest, hFn, hFOut, hFFrame⟩ :=
      embFwdInnerLoop_spec R T_seq C n withRound s0 (k + 1) (by omega) s2
        (by simpa [s2, BlockState.writeMemTyped] using hs1n)
        (fun o => (writeMemTyped_real_miss s1 ⟨"Out"⟩ ⟨"Idx"⟩ (n * C + k) o vK (Or.inl hOutNeIdx)).trans (hIdx o))
        (fun o => (writeMemTyped_real_miss s1 ⟨"Out"⟩ ⟨"Wte"⟩ (n * C + k) o vK (Or.inl hOutNeWte)).trans (hWte o))
        (fun o => (writeMemTyped_real_miss s1 ⟨"Out"⟩ ⟨"Wpe"⟩ (n * C + k) o vK (Or.inl hOutNeWpe)).trans (hWpe o))
    refine ⟨F, ?_, hFn, ?_, ?_⟩
    · rw [stepForLoopAuxR_lt R "c" k C _ s hlt]
      dsimp only [s1] at hstep1
      simp only [stepStmtsR, hstep1, Option.bind]
      exact hRest
    · intro c hkc hcC
      by_cases hck : c = k
      · subst hck
        have hpres := hFFrame ⟨"Out"⟩ (n * C + c) (Or.inr fun c' hc' _ heq => by omega)
        rw [hpres]
        exact writeMemTyped_real_hit s1 ⟨"Out"⟩ (n * C + c) vK
      · exact hFOut c (by omega) hcC
    · intro r o h
      have hpres := hFFrame r o (h.imp id fun ho c' hc' hcC => ho c' (by omega) hcC)
      rw [hpres]
      apply writeMemTyped_real_miss
      exact h.imp id fun ho => ho k le_rfl hlt
termination_by C - k

private theorem embFwdOuterLoop_spec (R : RoundingModel) (N T_seq C : Nat) (withRound : Bool)
    (s0 : BlockState) (k : Nat) (hk : k ≤ N) (s : BlockState)
    (hIdx : ∀ o, s.mem ⟨"Idx"⟩ o = s0.mem ⟨"Idx"⟩ o)
    (hWte : ∀ o, s.mem ⟨"Wte"⟩ o = s0.mem ⟨"Wte"⟩ o)
    (hWpe : ∀ o, s.mem ⟨"Wpe"⟩ o = s0.mem ⟨"Wpe"⟩ o) :
    ∃ F, stepForLoopAuxR R "n" k N
      [ .forLoop "c" C
          [ .store .real []
              (.region ⟨"Out"⟩
                (.add .nat .nil
                  (.mul .nat .nil (.ref .nat [] "n") (.constNat C))
                  (.ref .nat [] "c")))
              (let valOp : Op .real [] :=
                .add .real .nil
                  (.load .real
                    (.region ⟨"Wte"⟩
                      (.castIntToNat
                        (.add .int .nil
                          (.mul .int .nil
                            (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none)
                            (.constInt C))
                          (.castNatToInt (.ref .nat [] "c")))))
                    .none)
                  (.load .real
                    (.region ⟨"Wpe"⟩
                      (.add .nat .nil
                        (.mul .nat .nil
                          (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq))
                          (.constNat C))
                        (.ref .nat [] "c")))
                    .none)
               if withRound then roundVia .fp32 valOp else valOp)
              .none ] ] s = some F ∧
      (∀ n c, k ≤ n → n < N → c < C →
        let rawVal :=
          s0.readMem ⟨"Wte"⟩ (Int.toNat (s0.readMemValue .int ⟨"Idx"⟩ n * (C : Int) + (c : Int))) +
          s0.readMem ⟨"Wpe"⟩ ((n % T_seq) * C + c)
        F.mem ⟨"Out"⟩ (n * C + c) =
          MemCell.real (if withRound then R.round .fp32 rawVal else rawVal)) ∧
      (∀ r o, (r ≠ ⟨"Out"⟩ ∨ ∀ n c, k ≤ n → n < N → c < C → o ≠ n * C + c) → F.mem r o = s.mem r o) := by
  by_cases heq : k = N
  · subst heq
    exact ⟨s, stepForLoopAuxR_self R "n" k _ s, fun _ _ h1 h2 _ => by omega, fun _ _ _ => rfl⟩
  · have hlt : k < N := by omega
    let s1 := s.setReg "n" .nat [] (Tile.scalar k)
    have hs1n : s1.regs .nat [] "n" = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    obtain ⟨sRow, hInner, _, hRowOut, hRowFrame⟩ :=
      embFwdInnerLoop_spec R T_seq C k withRound s0 0 (Nat.zero_le C) s1 hs1n hIdx hWte hWpe
    have hOutNeIdx : (⟨"Idx"⟩ : RegionName) ≠ ⟨"Out"⟩ := by decide
    have hOutNeWte : (⟨"Wte"⟩ : RegionName) ≠ ⟨"Out"⟩ := by decide
    have hOutNeWpe : (⟨"Wpe"⟩ : RegionName) ≠ ⟨"Out"⟩ := by decide
    obtain ⟨F, hRest, hFOut, hFFrame⟩ :=
      embFwdOuterLoop_spec R N T_seq C withRound s0 (k + 1) (by omega) sRow
        (fun o => (hRowFrame ⟨"Idx"⟩ o (Or.inl hOutNeIdx)).trans (hIdx o))
        (fun o => (hRowFrame ⟨"Wte"⟩ o (Or.inl hOutNeWte)).trans (hWte o))
        (fun o => (hRowFrame ⟨"Wpe"⟩ o (Or.inl hOutNeWpe)).trans (hWpe o))
    refine ⟨F, ?_, ?_, ?_⟩
    · rw [stepForLoopAuxR_lt R "n" k N _ s hlt]
      dsimp only [s1] at hInner
      simp only [stepStmtsR, stepStmtR, hInner, Option.bind]
      exact hRest
    · intro n c hkn hnN hcC
      by_cases hnk : n = k
      · subst hnk
        have hpres := hFFrame ⟨"Out"⟩ (n * C + c) (Or.inr fun n' c' hn' _ hc' heq => by
          have := Embedding.row_eq hcC hc' heq; omega)
        rw [hpres]
        exact hRowOut c (Nat.zero_le _) hcC
      · exact hFOut n c (by omega) hnN hcC
    · intro r o h
      have hpres := hFFrame r o (h.imp id fun ho n' c' hn' hnN hcC => ho n' c' (by omega) hnN hcC)
      rw [hpres]
      exact hRowFrame r o (h.imp id fun ho c' _ hcC => ho k c' le_rfl hlt hcC)
termination_by N - k

/-- Triton whole-grid embedding forward projection (`Projection tritonEmbeddingFwdFrontend`). -/
def tritonEmbeddingFwdProjection : Projection tritonEmbeddingFwdFrontend where
  lower p :=
    if 0 < p.T_seq ∧ 0 < p.N ∧ 0 < p.C ∧ p.C ≤ p.BLOCK then
      some (embFwdAlg p.N p.T_seq p.V p.C Bool.false)
    else none
  ports := by
    intro p k hlow
    by_cases hok : 0 < p.T_seq ∧ 0 < p.N ∧ 0 < p.C ∧ p.C ≤ p.BLOCK
    · simp only [hok, and_self, ↓reduceIte, Option.some.injEq] at hlow
      subst hlow
      exact ⟨rfl, rfl⟩
    · simp only [hok, ↓reduceIte] at hlow
      cases hlow
  adequate := by
    intro p k hlow R s
    by_cases hok : 0 < p.T_seq ∧ 0 < p.N ∧ 0 < p.C ∧ p.C ≤ p.BLOCK
    · simp only [hok, and_self, ↓reduceIte, Option.some.injEq] at hlow
      subst hlow
      rcases hok with ⟨hT, hN, hC, hCB⟩
      obtain ⟨F1, hExec1, hOut1, hFrame1⟩ :=
        embFwdOuterLoop_spec R p.N p.T_seq p.C Bool.false s 0 (Nat.zero_le _) s
          (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
      have hExecAlg : execR R (embFwdAlg p.N p.T_seq p.V p.C Bool.false) s = some F1 := by
        unfold execR embFwdAlg
        simp only [Bool.false_eq_true, ↓reduceIte] at hExec1 ⊢
        simp only [List.nil_append, stepStmtsR, stepStmtR, hExec1, bind, Option.bind]
      obtain ⟨F2, hRun2, hOut2, hFrame2⟩ := runTritonEmbFwdLoop_spec p.T_seq p.C p.BLOCK hCB hT p.N s
      have hSrc : tritonEmbeddingFwdFrontend.run p R s = some F2 := by
        unfold tritonEmbeddingFwdFrontend
        simp only [hT, hN, hC, hCB, and_self, ↓reduceIte, hRun2]
      rw [hExecAlg, hSrc]
      simp only [Option.map_some, Option.some.injEq]
      funext r o
      by_cases hhit : r = ⟨"Out"⟩ ∧ ∃ n < p.N, ∃ c : Fin p.C, o = n * p.C + c.val
      · rcases hhit with ⟨rfl, n, hn, c, rfl⟩
        rw [hOut1 n c.val (Nat.zero_le _) hn c.isLt, hOut2 n c hn]
        simp [Embedding.fwdValue, Embedding.lane, c.isLt]
      · have hmiss1 : r ≠ ⟨"Out"⟩ ∨ ∀ n c, 0 ≤ n → n < p.N → c < p.C → o ≠ n * p.C + c := by
          by_cases hr : r = ⟨"Out"⟩
          · exact Or.inr fun n c _ hn hc heq => hhit ⟨hr, n, hn, ⟨c, hc⟩, heq⟩
          · exact Or.inl hr
        have hmiss2 : r ≠ ⟨"Out"⟩ ∨ ∀ n < p.N, ∀ c : Fin p.C, o ≠ n * p.C + c.val := by
          by_cases hr : r = ⟨"Out"⟩
          · exact Or.inr fun n hn c heq => hhit ⟨hr, n, hn, c, heq⟩
          · exact Or.inl hr
        rw [hFrame1 r o hmiss1, hFrame2 r o hmiss2]
    · simp only [hok, ↓reduceIte] at hlow
      cases hlow

/-! ### TileLang embedding forward frontend (AST-driven via `Program.evalFloatThread`) -/

/-- Parse `(N, T_seq, V, C)` structurally from a direct TileLang embedding forward `Program`. -/
def parseEmbFwdDims (p : Program) : Option (Nat × Nat × Nat × Nat) :=
  if p.mode == .tileLang && p.fastMath == some Bool.false && p.accepted then
    match p.definition with
    | .direct ⟨_, [.required `Idx, .required `Wte, .required `Wpe],
        [ .annotate `Idx (.list [.integer N]) (.ident `T.int64),
          .annotate `Wte (.list [.integer V, .integer C]) (.ident `T.float32),
          .annotate `Wpe (.list [.integer T_seq, .integer C0]) (.ident `T.float32),
          .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer N', .integer C']), .pos (.ident `T.float32)]),
          .kernel [.pos (.integer N''), .pos (.integer C''), .keyword `threads (.integer 1)] [`n, `c] _,
          .ret (.ident `Out) ]⟩ =>
      if N == N' && N == N'' && C == C0 && C == C' && C == C'' &&
          0 < T_seq && T_seq < 2 ^ 31 && 0 < N && N ≤ 2 ^ 31 && 0 < C && C ≤ 2 ^ 31 && V ≤ 2 ^ 63 then
        some (N, T_seq, V, C)
      else none
    | _ => none
  else none

theorem parseEmbFwdDims_forwardKernel {N T_seq V C : Nat}
    (hT0 : 0 < T_seq) (hT31 : T_seq < 2 ^ 31)
    (hN0 : 0 < N) (hN31 : N ≤ 2 ^ 31)
    (hC0 : 0 < C) (hC31 : C ≤ 2 ^ 31) (hV : V ≤ 2 ^ 63) :
    parseEmbFwdDims (Embedding.Tile.forwardKernel N T_seq V C) = some (N, T_seq, V, C) := by
  unfold parseEmbFwdDims
  rw [Embedding.Tile.forwardKernel_fastMath, Embedding.Tile.forwardKernel_accepted]
  have hm : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  dsimp only [Embedding.Tile.forwardKernel, Embedding.Tile.forwardTemplate]
  simp only [hm, beq_self_eq_true, decide_eq_true hT0, decide_eq_true hT31, decide_eq_true hN0,
    decide_eq_true hN31, decide_eq_true hC0, decide_eq_true hC31, decide_eq_true hV,
    Bool.and_self, ↓reduceIte]

/-- Initialize rank-0 `DistState` from `BlockState` for TileLang embedding forward.
Integer IDs outside signed `int64` range are marked non-int so `readInt64Cell` rejects them
rather than wrapping modulo `2^64`. -/
def embFwdDistInit (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 ∧ a.region = ⟨(`Idx).toString⟩ then
        let z := s.readMemValue .int ⟨"Idx"⟩ a.offset
        if -(2 ^ 63 : Int) ≤ z ∧ z < 2 ^ 63 then .of .int z else .of .bool Bool.false
      else if a.space = .global 0 ∧ a.region = ⟨(`Wte).toString⟩ then
        .of .fp32 (some (s.readMem ⟨"Wte"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`Wpe).toString⟩ then
        .of .fp32 (some (s.readMem ⟨"Wpe"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`Out).toString⟩ then
        .of .fp32 (some (s.readMem ⟨"Out"⟩ a.offset))
      else .of .fp32 (some 0) }

theorem embFwdDistInit_numRanks (s : BlockState) : 0 < (embFwdDistInit s).numRanks := by
  change 0 < 1; omega

theorem embFwdDistInit_idx (s : BlockState) (n : Nat)
    (hfit : -(2 ^ 63 : Int) ≤ s.readMemValue .int ⟨"Idx"⟩ n ∧ s.readMemValue .int ⟨"Idx"⟩ n < 2 ^ 63) :
    (embFwdDistInit s).cell (Embedding.Tile.addr `Idx n) = .of .int (s.readMemValue .int ⟨"Idx"⟩ n) := by
  simp only [embFwdDistInit, Embedding.Tile.addr, and_self, ↓reduceIte, hfit]

theorem embFwdDistInit_idx_oob64 (s : BlockState) (n : Nat)
    (hoob : ¬ (-(2 ^ 63 : Int) ≤ s.readMemValue .int ⟨"Idx"⟩ n ∧ s.readMemValue .int ⟨"Idx"⟩ n < 2 ^ 63)) :
    (embFwdDistInit s).cell (Embedding.Tile.addr `Idx n) = .of .bool Bool.false := by
  simp only [embFwdDistInit, Embedding.Tile.addr, and_self, ↓reduceIte, hoob]

theorem embFwdDistInit_wte (s : BlockState) (off : Nat) :
    (embFwdDistInit s).cell (Embedding.Tile.addr `Wte off) = .of .fp32 (some (s.readMem ⟨"Wte"⟩ off)) := by
  have hne : (`Wte).toString ≠ (`Idx).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  simp [embFwdDistInit, Embedding.Tile.addr, hne]

theorem embFwdDistInit_wpe (s : BlockState) (off : Nat) :
    (embFwdDistInit s).cell (Embedding.Tile.addr `Wpe off) = .of .fp32 (some (s.readMem ⟨"Wpe"⟩ off)) := by
  have h1 : (`Wpe).toString ≠ (`Idx).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  have h2 : (`Wpe).toString ≠ (`Wte).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  simp [embFwdDistInit, Embedding.Tile.addr, h1, h2]

/-- AST-driven whole-grid execution of an arbitrary TileLang embedding forward `Program`
through `Program.evalFloatThread` (ZERO tag dispatch). -/
def runTileLangEmbFwdProgram (R : RoundingModel) (p : Program) {N C : Nat} :
    List (Fin N × Fin C) → DistState → Except String DistState
  | [], σ => .ok σ
  | (n, c) :: rest, σ => do
      let σ' ← p.evalFloatThread R ⟨0, [n.val, c.val]⟩ 0 σ
      runTileLangEmbFwdProgram R p rest σ'

private theorem runForwardGrid_append (R : RoundingModel) (N T_seq V C : Nat)
    (l₁ l₂ : List (Fin N × Fin C)) (σ : DistState) :
    Embedding.Tile.runForwardGrid R N T_seq V C (l₁ ++ l₂) σ =
      (Embedding.Tile.runForwardGrid R N T_seq V C l₁ σ).bind
        (Embedding.Tile.runForwardGrid R N T_seq V C l₂) := by
  induction l₁ generalizing σ with
  | nil => rfl
  | cons q rest ih =>
    rcases q with ⟨n, c⟩
    simp only [List.cons_append, Embedding.Tile.runForwardGrid, bind, Except.bind]
    cases (Embedding.Tile.forwardKernel N T_seq V C).evalFloatThread R ⟨0, [n.val, c.val]⟩ 0 σ with
    | error e => rfl
    | ok σ' => exact ih σ'

/-- TileLang embedding forward `FrontendSemantics`: AST-driven `Program.evalFloatThread`
over `canonicalGridOrder N C`, projecting `Out[0..N*C)` back to `BlockState`. -/
def tilelangEmbeddingFwdFrontend : FrontendSemantics Program where
  inputs _ := [⟨"Idx"⟩, ⟨"Wte"⟩, ⟨"Wpe"⟩]
  outputs _ := [⟨"Out"⟩]
  run p R s :=
    match parseEmbFwdDims p with
    | some (N, _T_seq, _V, C) =>
      match runTileLangEmbFwdProgram R p (canonicalGridOrder N C) (embFwdDistInit s) with
      | .ok σ' => some (projectVecOut s ⟨"Out"⟩ `Out .fp32 (N * C) σ')
      | .error _ => none
    | none => none

open private read from VeriTile.TileLang.DSL.Expr in
private def readInt64Cell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read ({ memory := { DistState.single default with cell := fun _ => v },
          names := [], fixed := [], floats := some (.real R) } : Expr.Frame)
    { base := Embedding.Tile.addr `Idx 0, axes := [], dtype := .int, int64 := Bool.true }

open private lookupView from VeriTile.TileLang.DSL.Expr in
open private runForwardBody fwdFrame from bench.nanogpt.embedding.tilelang.Correct in
private theorem forwardKernel_eval_oob64_err (R : RoundingModel) {N T_seq V C : Nat}
    (hN : N ≤ 2 ^ 31) (hC : C ≤ 2 ^ 31)
    (σ : DistState) (hr : 0 < σ.numRanks) (n : Fin N) (c : Fin C)
    (hBad : σ.cell (Embedding.Tile.addr `Idx n.val) = .of .bool Bool.false) :
    ∃ msg, (Embedding.Tile.forwardKernel N T_seq V C).evalFloatThread R ⟨0, [n.val, c.val]⟩ 0 σ = .error msg := by
  rw [runForwardBody R N T_seq V C hN hC n c σ hr]
  unfold Embedding.Tile.forwardBody
  simp only [List.foldlM_cons, List.foldlM_nil]
  have hsel : Expr.Region.select
      { base := Embedding.Tile.addr `Idx 0, axes := [⟨N, 1⟩], dtype := .int, int64 := Bool.true }
      [.point (n.val : Int)] =
      .ok { base := Embedding.Tile.addr `Idx n.val, axes := [], dtype := .int, int64 := Bool.true } := by
    have hb0 : decide ((0 : Int) ≤ (n.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg n.val)
    have hbn : decide ((n.val : Int) < (N : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr n.isLt)
    unfold Expr.Region.select
    simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
      hb0, hbn, Bool.and_self, Int.toNat_natCast, Nat.mul_one, Nat.zero_add,
      Embedding.Tile.addr, beq_self_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]
  have hlk : lookupView (fwdFrame R N T_seq V C n c σ) `Idx =
      .ok { base := Embedding.Tile.addr `Idx 0, axes := [⟨N, 1⟩], dtype := .int, int64 := Bool.true } := by
    with_unfolding_all rfl
  have hsub : Expr.subscripts (fwdFrame R N T_seq V C n c σ) [.atIndex (.ident `n)] = .ok [.point (n.val : Int)] := by
    with_unfolding_all rfl
  have hstepErr : Expr.step (fwdFrame R N T_seq V C n c σ) (.assign (.variable `tok) (.index `Idx [.atIndex (.ident `n)])) =
      .error "buffer cell is not an integer" := by
    have hread : Expr.eval (fwdFrame R N T_seq V C n c σ) (.index `Idx [.atIndex (.ident `n)]) =
        readInt64Cell R (σ.cell (Embedding.Tile.addr `Idx n.val)) := by
      rw [Expr.eval, hlk, hsub]
      simp only [bind, Except.bind, hsel]
      with_unfolding_all rfl
    rw [Expr.step, hread, hBad]
    with_unfolding_all rfl
  refine ⟨"buffer cell is not an integer", ?_⟩
  rw [hstepErr]; rfl

private theorem runForwardGrid_prefix_ok (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hN : N ≤ 2 ^ 31) (hV : V ≤ 2 ^ 63) (hC : C ≤ 2 ^ 31)
    (s : BlockState)
    (pref : List (Fin N × Fin C))
    (hOk : ∀ p ∈ pref, 0 ≤ s.readMemValue .int ⟨"Idx"⟩ p.1.val ∧ s.readMemValue .int ⟨"Idx"⟩ p.1.val < V)
    (σ : DistState) (hr : 0 < σ.numRanks)
    (hIdxEq : ∀ k, σ.cell (Embedding.Tile.addr `Idx k) = (embFwdDistInit s).cell (Embedding.Tile.addr `Idx k))
    (hWteEq : ∀ k, σ.cell (Embedding.Tile.addr `Wte k) = (embFwdDistInit s).cell (Embedding.Tile.addr `Wte k))
    (hWpeEq : ∀ k, σ.cell (Embedding.Tile.addr `Wpe k) = (embFwdDistInit s).cell (Embedding.Tile.addr `Wpe k)) :
    ∃ σ', Embedding.Tile.runForwardGrid R N T_seq V C pref σ = .ok σ' ∧
      0 < σ'.numRanks ∧
      (∀ k, σ'.cell (Embedding.Tile.addr `Idx k) = (embFwdDistInit s).cell (Embedding.Tile.addr `Idx k)) ∧
      (∀ k, σ'.cell (Embedding.Tile.addr `Wte k) = (embFwdDistInit s).cell (Embedding.Tile.addr `Wte k)) ∧
      (∀ k, σ'.cell (Embedding.Tile.addr `Wpe k) = (embFwdDistInit s).cell (Embedding.Tile.addr `Wpe k)) := by
  induction pref generalizing σ with
  | nil => exact ⟨σ, rfl, hr, hIdxEq, hWteEq, hWpeEq⟩
  | cons q rest ih =>
    rcases q with ⟨n, c⟩
    have hqn : 0 ≤ s.readMemValue .int ⟨"Idx"⟩ n.val ∧ s.readMemValue .int ⟨"Idx"⟩ n.val < (V : Int) :=
      hOk (n, c) List.mem_cons_self
    let raw1 : Fin N → ℤ := fun m => if m = n then s.readMemValue .int ⟨"Idx"⟩ n.val else 0
    have hVpos : (0 : Int) < (V : Int) := Int.lt_of_le_of_lt hqn.1 hqn.2
    have hR1 : Spec.IdsInRange V raw1 := by
      intro m
      dsimp only [raw1]
      split_ifs with hm
      · exact hqn
      · exact ⟨le_refl 0, hVpos⟩
    let wte : Fin V → Fin C → ℝ := fun v c' => s.readMem ⟨"Wte"⟩ (v.val * C + c'.val)
    let wpe : Fin T_seq → Fin C → ℝ := fun t c' => s.readMem ⟨"Wpe"⟩ (t.val * C + c'.val)
    have hfitN : -(2 ^ 63 : Int) ≤ s.readMemValue .int ⟨"Idx"⟩ n.val ∧ s.readMemValue .int ⟨"Idx"⟩ n.val < 2 ^ 63 :=
      int64_of_range hV hqn.1 hqn.2
    have hStep := Embedding.Tile.forward_cta R hT hT31 hN hV hC σ hr raw1 hR1 wte wpe n c
      (by
        rw [hIdxEq n.val, embFwdDistInit_idx s n.val hfitN]
        simp [raw1])
      (by rw [hWteEq, embFwdDistInit_wte])
      (by rw [hWpeEq, embFwdDistInit_wpe])
    let σ1 := σ.putCell (Embedding.Tile.addr `Out (n.val * C + c.val))
      (Expr.storeCell R (.global 0) .fp32 .fp32
        (some (Spec.forward hT (Spec.ids raw1 hR1) wte wpe n c)))
    have hOutIdx : ∀ i j, Embedding.Tile.addr `Out i ≠ Embedding.Tile.addr `Idx j := fun _ _ =>
      Embedding.Tile.addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    have hOutWte : ∀ i j, Embedding.Tile.addr `Out i ≠ Embedding.Tile.addr `Wte j := fun _ _ =>
      Embedding.Tile.addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    have hOutWpe : ∀ i j, Embedding.Tile.addr `Out i ≠ Embedding.Tile.addr `Wpe j := fun _ _ =>
      Embedding.Tile.addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    obtain ⟨σ', hRun, hr', hi', hw', hp'⟩ :=
      ih (fun p hp => hOk p (List.mem_cons_of_mem _ hp)) σ1 hr
        (fun k => by simp [σ1, DistState.putCell, (hOutIdx _ _).symm, hIdxEq k])
        (fun k => by simp [σ1, DistState.putCell, (hOutWte _ _).symm, hWteEq k])
        (fun k => by simp [σ1, DistState.putCell, (hOutWpe _ _).symm, hWpeEq k])
    refine ⟨σ', ?_, hr', hi', hw', hp'⟩
    simp only [Embedding.Tile.runForwardGrid, hStep, bind, Except.bind]
    exact hRun

private theorem runForwardGrid_fails_if_bad_id (R : RoundingModel) {N T_seq V C : Nat}
    (hT : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hN : N ≤ 2 ^ 31) (hV : V ≤ 2 ^ 63)
    (hC0 : 0 < C) (hC : C ≤ 2 ^ 31)
    (s : BlockState)
    (hBad : ¬ ∀ n : Fin N, 0 ≤ s.readMemValue .int ⟨"Idx"⟩ n.val ∧ s.readMemValue .int ⟨"Idx"⟩ n.val < V) :
    ∃ msg, Embedding.Tile.runForwardGrid R N T_seq V C (canonicalGridOrder N C) (embFwdDistInit s) = .error msg := by
  classical
  have hEx : ∃ k : Nat, k < N ∧ ¬ (0 ≤ s.readMemValue .int ⟨"Idx"⟩ k ∧ s.readMemValue .int ⟨"Idx"⟩ k < V) := by
    by_contra hall
    push Not at hall
    exact hBad (fun n => hall n.val n.isLt)
  let n0 : Nat := Nat.find hEx
  have hn0Spec := Nat.find_spec hEx
  have hn0Lt : n0 < N := hn0Spec.1
  have hn0Bad : ¬ (0 ≤ s.readMemValue .int ⟨"Idx"⟩ n0 ∧ s.readMemValue .int ⟨"Idx"⟩ n0 < V) := hn0Spec.2
  have hn0Min : ∀ k < n0, 0 ≤ s.readMemValue .int ⟨"Idx"⟩ k ∧ s.readMemValue .int ⟨"Idx"⟩ k < V := by
    intro k hk
    by_contra hnb
    exact Nat.find_min hEx hk ⟨by omega, hnb⟩
  have hSplitFin := finRange_split N n0 hn0Lt
  have hSplitC : List.finRange C = ⟨0, hC0⟩ :: (List.finRange C).drop 1 := by
    simpa using finRange_split C 0 hC0
  let pref : List (Fin N × Fin C) :=
    ((List.finRange N).take n0).flatMap (fun n => (List.finRange C).map (n, ·))
  let suf : List (Fin N × Fin C) :=
    ((List.finRange C).drop 1).map (⟨n0, hn0Lt⟩, ·) ++
    ((List.finRange N).drop (n0 + 1)).flatMap (fun n => (List.finRange C).map (n, ·))
  have hOrderEq : canonicalGridOrder N C = pref ++ (⟨n0, hn0Lt⟩, ⟨0, hC0⟩) :: suf := by
    unfold canonicalGridOrder
    rw [hSplitFin, List.flatMap_append, List.flatMap_cons]
    conv_lhs => rhs; lhs; rw [hSplitC, List.map_cons]
    simp [pref, suf, List.cons_append]
  have hPrefOk : ∀ p ∈ pref, 0 ≤ s.readMemValue .int ⟨"Idx"⟩ p.1.val ∧ s.readMemValue .int ⟨"Idx"⟩ p.1.val < V := by
    intro p hp
    simp only [pref, List.mem_flatMap, List.mem_map] at hp
    rcases hp with ⟨n, hnTake, c, _, rfl⟩
    have hnLt : n.val < n0 := by
      have hmem := List.mem_iff_getElem.mp hnTake
      rcases hmem with ⟨i, hi, heq⟩
      have hlenT : ((List.finRange N).take n0).length = n0 := by simp; omega
      have hi0 : i < n0 := by omega
      have hiN : i < (List.finRange N).length := by simp; omega
      have hge : ((List.finRange N).take n0)[i]'hi = (List.finRange N)[i]'hiN := List.getElem_take
      rw [hge, List.getElem_finRange] at heq
      have hval : i = n.val := by simpa using congrArg Fin.val heq
      omega
    exact hn0Min n.val hnLt
  obtain ⟨σMid, hPrefRun, hrMid, hIdxMid, _, _⟩ :=
    runForwardGrid_prefix_ok R hT hT31 hN hV hC s pref hPrefOk (embFwdDistInit s)
      (embFwdDistInit_numRanks s) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  rw [hOrderEq, runForwardGrid_append, hPrefRun]
  simp only [Except.bind, Embedding.Tile.runForwardGrid, bind]
  by_cases hFit : -(2 ^ 63 : Int) ≤ s.readMemValue .int ⟨"Idx"⟩ n0 ∧ s.readMemValue .int ⟨"Idx"⟩ n0 < 2 ^ 63
  · have hOob : s.readMemValue .int ⟨"Idx"⟩ n0 < 0 ∨ (V : Int) ≤ s.readMemValue .int ⟨"Idx"⟩ n0 := by
      by_cases h0 : 0 ≤ s.readMemValue .int ⟨"Idx"⟩ n0
      · exact Or.inr (Int.not_lt.mp (fun hlt => hn0Bad ⟨h0, hlt⟩))
      · exact Or.inl (Int.not_le.mp h0)
    have hErr := (Embedding.Tile.outOfRange_id_fails R hT hT31 hN hC σMid hrMid
      (fun m : Fin N => s.readMemValue .int ⟨"Idx"⟩ m.val) ⟨n0, hn0Lt⟩ ⟨0, hC0⟩
      hFit hOob (by rw [hIdxMid n0, embFwdDistInit_idx s n0 hFit])).2
    rw [hErr]
    exact ⟨"element index outside region", rfl⟩
  · obtain ⟨msg, hErr⟩ := forwardKernel_eval_oob64_err R hN hC σMid hrMid ⟨n0, hn0Lt⟩ ⟨0, hC0⟩
      (by rw [hIdxMid n0, embFwdDistInit_idx_oob64 s n0 hFit])
    rw [hErr]
    exact ⟨msg, rfl⟩

/-- TileLang embedding forward `Projection`: structurally recognizes `forwardKernel N T_seq V C`
with valid bounds and lowers to `embFwdAlg N T_seq V C Bool.true`. -/
def tilelangEmbeddingFwdProjection : Projection tilelangEmbeddingFwdFrontend where
  lower p :=
    match parseEmbFwdDims p with
    | some (N, T_seq, V, C) =>
      open Classical in
      if p.definition = (Embedding.Tile.forwardKernel N T_seq V C).definition then
        some (embFwdAlg N T_seq V C Bool.true)
      else none
    | none => none
  ports := by
    intro p k hlow
    cases hparse : parseEmbFwdDims p with
    | none => simp [hparse] at hlow
    | some dims =>
      rcases dims with ⟨N, T_seq, V, C⟩
      simp only [hparse] at hlow
      split_ifs at hlow with hdef
      · cases hlow; exact ⟨rfl, rfl⟩
  adequate := by
    intro p k hlow R s
    cases hparse : parseEmbFwdDims p with
    | none => simp [hparse] at hlow
    | some dims =>
      rcases dims with ⟨N, T_seq, V, C⟩
      simp only [hparse] at hlow
      split_ifs at hlow with hdef
      · cases hlow
        have hbounds : p.mode = .tileLang ∧ p.fastMath = some Bool.false ∧ p.accepted = Bool.true ∧
            0 < T_seq ∧ T_seq < 2 ^ 31 ∧ 0 < N ∧ N ≤ 2 ^ 31 ∧ 0 < C ∧ C ≤ 2 ^ 31 ∧ V ≤ 2 ^ 63 := by
          unfold parseEmbFwdDims at hparse
          split_ifs at hparse with hhead
          · rcases Bool.and_eq_true_iff.mp hhead with ⟨hhead', hacc⟩
            rcases Bool.and_eq_true_iff.mp hhead' with ⟨hmode, hfm⟩
            have hmodeEq : p.mode = .tileLang := by
              cases hpm : p.mode with
              | tileLang => rfl
              | tileScale => rw [hpm] at hmode; exact absurd hmode (by decide)
            have hfmEq : p.fastMath = some Bool.false := beq_iff_eq.mp hfm
            cases hd : p.definition with
            | factory _ _ _ _ => simp [hd] at hparse
            | direct proc =>
              rw [hd] at hparse
              rcases proc with ⟨fn, params, body⟩
              split at hparse
              · split_ifs at hparse with hc
                · cases hparse
                  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
                  exact ⟨hmodeEq, hfmEq, hacc,
                    hc.1.1.1.1.1.1.2, hc.1.1.1.1.1.2, hc.1.1.1.1.2, hc.1.1.1.2, hc.1.1.2, hc.1.2, hc.2⟩
              · cases hparse
        rcases hbounds with ⟨hmode, hfm, hacc, hT0, hT31, hN0, hN31, hC0, hC31, hV⟩
        have hPEq : ∀ cta σ, p.evalFloatThread R cta 0 σ =
            (Embedding.Tile.forwardKernel N T_seq V C).evalFloatThread R cta 0 σ := by
          intro cta σ
          have hfmMode : (Embedding.Tile.forwardKernel N T_seq V C).mode = .tileLang := rfl
          have hparts : Alloc.parts p = Alloc.parts (Embedding.Tile.forwardKernel N T_seq V C) := by
            unfold Alloc.parts; rw [hdef]
          have hKC : p.kernelContext = (Embedding.Tile.forwardKernel N T_seq V C).kernelContext := by
            unfold Program.kernelContext; rw [hparts]
          have hAL : p.allocations = (Embedding.Tile.forwardKernel N T_seq V C).allocations := by
            unfold Program.allocations; rw [hparts, hmode, ← hfmMode]
          unfold Program.evalFloatThread Program.evalExprThread
          rw [hmode, hacc, hdef, hKC, hAL, ← hfmMode, ← Embedding.Tile.forwardKernel_accepted]
        have hGridEq : runTileLangEmbFwdProgram R p (canonicalGridOrder N C) (embFwdDistInit s) =
            Embedding.Tile.runForwardGrid R N T_seq V C (canonicalGridOrder N C) (embFwdDistInit s) := by
          have hgen : ∀ (ord : List (Fin N × Fin C)) (σ : DistState),
              runTileLangEmbFwdProgram R p ord σ =
                Embedding.Tile.runForwardGrid R N T_seq V C ord σ := by
            intro ord
            induction ord with
            | nil => intro _; rfl
            | cons q rest ih =>
              intro σ; rcases q with ⟨n, c⟩
              simp only [runTileLangEmbFwdProgram, Embedding.Tile.runForwardGrid, hPEq, bind, Except.bind]
              cases (Embedding.Tile.forwardKernel N T_seq V C).evalFloatThread R ⟨0, [n.val, c.val]⟩ 0 σ with
              | error e => rfl
              | ok σ' => exact ih σ'
          exact hgen _ _
        by_cases hRange : ∀ n : Fin N, 0 ≤ s.readMemValue .int ⟨"Idx"⟩ n.val ∧ s.readMemValue .int ⟨"Idx"⟩ n.val < V
        · obtain ⟨sG, hGuard, hGuardMem⟩ :=
            stepStmtR_guardIntRange_ok R ⟨"Idx"⟩ N V s hRange
          obtain ⟨F1, hExec1, hOut1, hFrame1⟩ :=
            embFwdOuterLoop_spec R N T_seq C Bool.true s 0 (Nat.zero_le _) sG
              (fun _ => congrFun (congrFun hGuardMem _) _)
              (fun _ => congrFun (congrFun hGuardMem _) _)
              (fun _ => congrFun (congrFun hGuardMem _) _)
          have hExecAlg : execR R (embFwdAlg N T_seq V C Bool.true) s = some F1 := by
            unfold execR embFwdAlg
            simp only [↓reduceIte] at hExec1 ⊢
            simp only [List.cons_append, List.nil_append, stepStmtsR, hGuard, stepStmtR, hExec1, Option.bind]
          let raw : Fin N → ℤ := fun n => s.readMemValue .int ⟨"Idx"⟩ n.val
          let wte : Fin V → Fin C → ℝ := fun v c => s.readMem ⟨"Wte"⟩ (v.val * C + c.val)
          let wpe : Fin T_seq → Fin C → ℝ := fun t c => s.readMem ⟨"Wpe"⟩ (t.val * C + c.val)
          have hV63 : (V : Int) ≤ (2 ^ 63 : Int) := by exact_mod_cast hV
          obtain ⟨σFinal, hTileRun, hTileOut, _⟩ :=
            Embedding.Tile.forward_grid_canonical R hT0 hT31 hN31 hV hC31 raw hRange wte wpe
              (embFwdDistInit s) (embFwdDistInit_numRanks s)
              (fun n => embFwdDistInit_idx s n.val (int64_of_range hV (hRange n).1 (hRange n).2))
              (fun v c => embFwdDistInit_wte s (v.val * C + c.val))
              (fun t c => embFwdDistInit_wpe s (t.val * C + c.val))
          have hSrc : tilelangEmbeddingFwdFrontend.run p R s =
              some (projectVecOut s ⟨"Out"⟩ `Out .fp32 (N * C) σFinal) := by
            dsimp only [tilelangEmbeddingFwdFrontend]
            rw [hparse]
            dsimp only
            rw [hGridEq, hTileRun]
          rw [hExecAlg, hSrc]
          simp only [Option.map_some, Option.some.injEq]
          funext r o
          by_cases hhit : r = ⟨"Out"⟩ ∧ o < N * C
          · rcases hhit with ⟨rfl, ho⟩
            have hn : o / C < N := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
            have hc : o % C < C := Nat.mod_lt o hC0
            have hoEq : o = (o / C) * C + (o % C) := by
              rw [Nat.mul_comm]; exact (Nat.div_add_mod o C).symm
            have h1 := hOut1 (o / C) (o % C) (Nat.zero_le _) hn hc
            rw [← hoEq] at h1
            rw [h1]
            unfold projectVecOut
            simp only [ho, and_self, ↓reduceIte]
            have h2 := hTileOut ⟨o / C, hn⟩ ⟨o % C, hc⟩
            rw [← hoEq] at h2
            change MemCell.real _ = MemCell.of .real (readFloat .fp32 (σFinal.cell (Embedding.Tile.addr `Out o)))
            rw [h2, storeCell_readFloat]
            congr 1; congr 1
            have hrn := hRange ⟨o / C, hn⟩
            have hto : Int.toNat (raw ⟨o / C, hn⟩ * (C : Int) + ((o % C : Nat) : Int)) =
                (Spec.ids raw hRange ⟨o / C, hn⟩).val * C + (o % C) := by
              simpa [Spec.ids] using Embedding.toNat_row (raw ⟨o / C, hn⟩) hrn.1 C (o % C)
            simp only [Spec.forward, wte, wpe, raw, hto]
          · have hmiss1 : r ≠ ⟨"Out"⟩ ∨ ∀ n c, 0 ≤ n → n < N → c < C → o ≠ n * C + c := by
              by_cases hr : r = ⟨"Out"⟩
              · exact Or.inr fun n c _ hn hc heq => hhit ⟨hr, by
                  rw [heq]; have : n * C + c < (n + 1) * C := by rw [Nat.add_mul, Nat.one_mul]; omega
                  exact lt_of_lt_of_le this (Nat.mul_le_mul_right C hn)⟩
              · exact Or.inl hr
            rw [hFrame1 r o hmiss1, hGuardMem]
            unfold projectVecOut
            simp only [hhit, ↓reduceIte]
        · have hGuardFail : stepStmtR R (guardIntRangeStmt ⟨"Idx"⟩ N V) s = none :=
            stepStmtR_guardIntRange_fail R ⟨"Idx"⟩ N V s hRange
          have hExecAlg : execR R (embFwdAlg N T_seq V C Bool.true) s = none := by
            unfold execR embFwdAlg
            simp only [↓reduceIte, List.cons_append, List.nil_append, stepStmtsR, hGuardFail, Option.bind]
          obtain ⟨msg, hErr⟩ := runForwardGrid_fails_if_bad_id R hT0 hT31 hN31 hV hC0 hC31 s hRange
          have hSrc : tilelangEmbeddingFwdFrontend.run p R s = none := by
            dsimp only [tilelangEmbeddingFwdFrontend]
            rw [hparse]
            dsimp only
            rw [hGridEq, hErr]
          rw [hExecAlg, hSrc]

/-- **Headline Theorem 1a (Embedding Forward, Frozen V2.1 `CrossFrontendEquiv`):**
Landed Triton `Embedding.forwardKernel` (`#199`) and landed TileLang `Embedding.Tile.forwardKernel`
(`#200`) are cross-frontend equivalent (`original ≡[.triv] candidate`) through the shared base
for every valid geometry (`0 < T_seq < 2^31`, `0 < N ≤ 2^31`, `0 < C ≤ 2^31`, `C ≤ BLOCK`,
`V ≤ 2^63`) and every `BlockState` satisfying `Spec.IdsInRange V`. -/
theorem embedding_forward_crossFrontend_equiv
    {N T_seq V C BLOCK : Nat}
    (hT0 : 0 < T_seq) (hT31 : T_seq < 2 ^ 31)
    (hN0 : 0 < N) (hN31 : N ≤ 2 ^ 31)
    (hC0 : 0 < C) (hC31 : C ≤ 2 ^ 31)
    (hCB : C ≤ BLOCK) (hV : V ≤ 2 ^ 63)
    (s : BlockState)
    (hRange : Spec.IdsInRange V (fun n : Fin N => s.readMemValue .int ⟨"Idx"⟩ n.val)) :
    CrossFrontendEquiv tritonEmbeddingFwdProjection tilelangEmbeddingFwdProjection
      ⟨N, T_seq, V, C, BLOCK⟩ (Embedding.Tile.forwardKernel N T_seq V C) .triv s := by
  have hL : tritonEmbeddingFwdProjection.lower ⟨N, T_seq, V, C, BLOCK⟩ =
      some (embFwdAlg N T_seq V C Bool.false) := by
    change (if 0 < T_seq ∧ 0 < N ∧ 0 < C ∧ C ≤ BLOCK then some (embFwdAlg N T_seq V C Bool.false) else none) = _
    simp [hT0, hN0, hC0, hCB]
  have hR : tilelangEmbeddingFwdProjection.lower (Embedding.Tile.forwardKernel N T_seq V C) =
      some (embFwdAlg N T_seq V C Bool.true) := by
    change (match parseEmbFwdDims (Embedding.Tile.forwardKernel N T_seq V C) with
      | some (N', T', V', C') =>
        open Classical in
        if (Embedding.Tile.forwardKernel N T_seq V C).definition =
            (Embedding.Tile.forwardKernel N' T' V' C').definition then
          some (embFwdAlg N' T' V' C' Bool.true)
        else none
      | none => none) = _
    rw [parseEmbFwdDims_forwardKernel hT0 hT31 hN0 hN31 hC0 hC31 hV]
    simp
  obtain ⟨F1, hExec1, hOut1, hFrame1⟩ :=
    embFwdOuterLoop_spec .triv N T_seq C Bool.false s 0 (Nat.zero_le _) s
      (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  obtain ⟨sG, hGuard, hGuardMem⟩ :=
    stepStmtR_guardIntRange_ok .triv ⟨"Idx"⟩ N V s hRange
  obtain ⟨F2, hExec2, hOut2, hFrame2⟩ :=
    embFwdOuterLoop_spec .triv N T_seq C Bool.true s 0 (Nat.zero_le _) sG
      (fun _ => congrFun (congrFun hGuardMem _) _)
      (fun _ => congrFun (congrFun hGuardMem _) _)
      (fun _ => congrFun (congrFun hGuardMem _) _)
  have hA1 : execR .triv (embFwdAlg N T_seq V C Bool.false) s = some F1 := by
    unfold execR embFwdAlg
    simp only [Bool.false_eq_true, ↓reduceIte] at hExec1 ⊢
    simp only [List.nil_append, stepStmtsR, stepStmtR, hExec1, Option.bind]
  have hA2 : execR .triv (embFwdAlg N T_seq V C Bool.true) s = some F2 := by
    unfold execR embFwdAlg
    simp only [↓reduceIte] at hExec2 ⊢
    simp only [List.cons_append, List.nil_append, stepStmtsR, hGuard, stepStmtR, hExec2, Option.bind]
  refine crossFrontendEquiv_of_execR_agree tritonEmbeddingFwdProjection tilelangEmbeddingFwdProjection
    ⟨N, T_seq, V, C, BLOCK⟩ (Embedding.Tile.forwardKernel N T_seq V C) .triv s
    hL hR rfl rfl hA1 hA2 ?_
  intro idx o
  have hOutName : (tritonEmbeddingFwdFrontend.outputs ⟨N, T_seq, V, C, BLOCK⟩).get idx = ⟨"Out"⟩ := by
    fin_cases idx; rfl
  rw [hOutName]
  by_cases hhit : ∃ n < N, ∃ c < C, o = n * C + c
  · rcases hhit with ⟨n, hn, c, hc, rfl⟩
    rw [hOut1 n c (Nat.zero_le _) hn hc, hOut2 n c (Nat.zero_le _) hn hc]
    rfl
  · have hmiss : (⟨"Out"⟩ : RegionName) ≠ ⟨"Out"⟩ ∨ ∀ n c, 0 ≤ n → n < N → c < C → o ≠ n * C + c :=
      Or.inr fun n c _ hn hc heq => hhit ⟨n, hn, c, hc, heq⟩
    rw [hFrame1 ⟨"Out"⟩ o hmiss, hFrame2 ⟨"Out"⟩ o hmiss, hGuardMem]

/-- **Headline Theorem 1b (Direct Triton Ordinary-Launch Link — Embedding Forward):**
On any valid state `s`, every ordinary launch from signed `Embedding.forward_correct`
agrees value-for-value on `Out[n, c]` with TileLang `Embedding.Tile.forward_grid_canonical`. -/
theorem embedding_forward_agrees_with_triton_launch
    {N T_seq V C BLOCK : Nat}
    (hT0 : 0 < T_seq) (hT31 : T_seq < 2 ^ 31)
    (hN31 : N ≤ 2 ^ 31) (hC31 : C ≤ 2 ^ 31) (hCB : C ≤ BLOCK) (hV : V ≤ 2 ^ 63)
    (s : BlockState)
    (hRange : Spec.IdsInRange V (fun n : Fin N => s.readMemValue .int ⟨"Idx"⟩ n.val)) :
    (∃ sFinal, Nonempty (Kernel.GridLaunchedOrdinary
        (Embedding.fwd ⟨"Idx"⟩ ⟨"Wte"⟩ ⟨"Wpe"⟩ ⟨"Out"⟩ T_seq C BLOCK)
        (Embedding.tokenGrid N) s sFinal)) ∧
    (∃ σFinal, Embedding.Tile.runForwardGrid .triv N T_seq V C (canonicalGridOrder N C) (embFwdDistInit s) = .ok σFinal ∧
      ∀ sFinal, Kernel.GridLaunchedOrdinary
        (Embedding.fwd ⟨"Idx"⟩ ⟨"Wte"⟩ ⟨"Wpe"⟩ ⟨"Out"⟩ T_seq C BLOCK)
        (Embedding.tokenGrid N) s sFinal →
        ∀ (n : Fin N) (c : Fin C),
          some (sFinal.readMem ⟨"Out"⟩ (n.val * C + c.val)) =
            readFloat .fp32 (σFinal.cell (Embedding.Tile.addr `Out (n.val * C + c.val)))) := by
  let raw : Fin N → ℤ := fun n => s.readMemValue .int ⟨"Idx"⟩ n.val
  let wte : Fin V → Fin C → ℝ := fun v c => s.readMem ⟨"Wte"⟩ (v.val * C + c.val)
  let wpe : Fin T_seq → Fin C → ℝ := fun t c => s.readMem ⟨"Wpe"⟩ (t.val * C + c.val)
  have hOutNotIn : (⟨"Out"⟩ : RegionName) ∉ [⟨"Idx"⟩, ⟨"Wte"⟩, ⟨"Wpe"⟩] := by decide
  obtain ⟨hLaunchEx, hLaunchCorr⟩ := Embedding.forward_correct hT0 hCB ⟨"Idx"⟩ ⟨"Wte"⟩ ⟨"Wpe"⟩ ⟨"Out"⟩
    hOutNotIn s raw hRange (fun _ => rfl) wte (fun _ _ => rfl) wpe (fun _ _ => rfl)
  have hV63 : (V : Int) ≤ (2 ^ 63 : Int) := by exact_mod_cast hV
  obtain ⟨σFinal, hTileRun, hTileOut, _⟩ :=
    Embedding.Tile.forward_grid_canonical .triv hT0 hT31 hN31 hV hC31 raw hRange wte wpe
      (embFwdDistInit s) (embFwdDistInit_numRanks s)
      (fun n => embFwdDistInit_idx s n.val (int64_of_range hV (hRange n).1 (hRange n).2))
      (fun v c => embFwdDistInit_wte s (v.val * C + c.val))
      (fun t c => embFwdDistInit_wpe s (t.val * C + c.val))
  refine ⟨hLaunchEx, σFinal, hTileRun, fun sFinal hLaunch n c => ?_⟩
  rw [hTileOut n c, storeCell_readFloat, hLaunchCorr sFinal hLaunch n c]
  rfl

/-! ### Discriminating Universal (`∀ P₂`) Negative Control 1a: Forward Omitting `+ Wpe[pos, c]` -/

theorem parseEmbFwdDims_noPos {N T_seq V C : Nat}
    (hT0 : 0 < T_seq) (hT31 : T_seq < 2 ^ 31)
    (hN0 : 0 < N) (hN31 : N ≤ 2 ^ 31)
    (hC0 : 0 < C) (hC31 : C ≤ 2 ^ 31) (hV : V ≤ 2 ^ 63) :
    parseEmbFwdDims (Embedding.Tile.noPosForwardKernel N T_seq V C) = some (N, T_seq, V, C) := by
  unfold parseEmbFwdDims
  rw [Embedding.Tile.noPosForwardKernel_fastMath, Embedding.Tile.noPosForwardKernel_accepted]
  have hm : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  dsimp only [Embedding.Tile.noPosForwardKernel, Embedding.Tile.noPosForwardTemplate]
  simp only [hm, beq_self_eq_true, decide_eq_true hT0, decide_eq_true hT31, decide_eq_true hN0,
    decide_eq_true hN31, decide_eq_true hC0, decide_eq_true hC31, decide_eq_true hV,
    Bool.and_self, ↓reduceIte]

/-- **Discriminating Universal (`∀ P₂`) Negative Control 1a (Embedding Forward):**
The landed mutated TileLang kernel `Embedding.Tile.noPosForwardKernel 1 1 2 1` (omitting
`+ Wpe[pos, c]`) executes through the live AST-driven `Program.evalFloatThread` to
`Wte[tok, 0]`, refuting frozen V2.1 `CrossFrontendEquiv` against Triton
`Embedding.forwardKernel` for EVERY `Projection P₂` of `tilelangEmbeddingFwdFrontend`
whenever `Idx[0] ∈ [0, 2)` and `Wpe[0, 0] ≠ 0`. -/
theorem neg_embedding_forward_no_pos_not_crossFrontend (BLOCK : Nat) (hB : 1 ≤ BLOCK)
    (s : BlockState)
    (hRange : Spec.IdsInRange 2 (fun n : Fin 1 => s.readMemValue .int ⟨"Idx"⟩ n.val))
    (hWpeNz : s.readMem ⟨"Wpe"⟩ 0 ≠ 0) :
    ∀ P₂ : Projection tilelangEmbeddingFwdFrontend,
      ¬ CrossFrontendEquiv tritonEmbeddingFwdProjection P₂
          ⟨1, 1, 2, 1, BLOCK⟩ (Embedding.Tile.noPosForwardKernel 1 1 2 1) .triv s := by
  have hL : tritonEmbeddingFwdProjection.lower ⟨1, 1, 2, 1, BLOCK⟩ =
      some (embFwdAlg 1 1 2 1 Bool.false) := by
    change (if 0 < 1 ∧ 0 < 1 ∧ 0 < 1 ∧ 1 ≤ BLOCK then some (embFwdAlg 1 1 2 1 Bool.false) else none) = _
    simp [hB]
  let raw : Fin 1 → ℤ := fun n => s.readMemValue .int ⟨"Idx"⟩ n.val
  let wte : Fin 2 → Fin 1 → ℝ := fun v c => s.readMem ⟨"Wte"⟩ (v.val * 1 + c.val)
  let wpe : Fin 1 → Fin 1 → ℝ := fun t c => s.readMem ⟨"Wpe"⟩ (t.val * 1 + c.val)
  have hBadRun := Embedding.Tile.noPos_forward_fails (N := 1) (T_seq := 1) (V := 2) (C := 1)
    (by omega) (by decide) (by decide) (by decide) (by decide)
    (embFwdDistInit s) (embFwdDistInit_numRanks s) raw hRange wte wpe ⟨0, by omega⟩ ⟨0, by omega⟩
    (by simpa [wpe] using hWpeNz)
    (embFwdDistInit_idx s 0 (int64_of_range (by decide) (hRange ⟨0, by omega⟩).1 (hRange ⟨0, by omega⟩).2))
    (embFwdDistInit_wte s ((Spec.ids raw hRange ⟨0, by omega⟩).val * 1 + 0))
  rcases hBadRun with ⟨σBad, hEvalBad, hCellBad, _⟩
  have hOrder : canonicalGridOrder 1 1 = [(⟨0, by omega⟩, ⟨0, by omega⟩)] := rfl
  have hRightRun : tilelangEmbeddingFwdFrontend.run (Embedding.Tile.noPosForwardKernel 1 1 2 1) .triv s =
      some (projectVecOut s ⟨"Out"⟩ `Out .fp32 (1 * 1) σBad) := by
    dsimp only [tilelangEmbeddingFwdFrontend]
    rw [parseEmbFwdDims_noPos (by omega) (by decide) (by omega) (by decide) (by omega) (by decide) (by decide)]
    dsimp only
    rw [hOrder]
    simp only [runTileLangEmbFwdProgram, hEvalBad, bind, Except.bind]
  obtain ⟨F1, hExec1, hOut1, _⟩ :=
    embFwdOuterLoop_spec .triv 1 1 1 Bool.false s 0 (Nat.zero_le _) s
      (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
  have hA1 : execR .triv (embFwdAlg 1 1 2 1 Bool.false) s = some F1 := by
    unfold execR embFwdAlg
    simp only [Bool.false_eq_true, ↓reduceIte] at hExec1 ⊢
    simp only [List.nil_append, stepStmtsR, stepStmtR, hExec1, Option.bind]
  refine not_crossFrontendEquiv_of_run_disagree tritonEmbeddingFwdProjection
    ⟨1, 1, 2, 1, BLOCK⟩ (Embedding.Tile.noPosForwardKernel 1 1 2 1) .triv s
    hL hA1 hRightRun ⟨0, by simp [tritonEmbeddingFwdFrontend]⟩ 0 ?_
  have hL0 := hOut1 0 0 (Nat.zero_le _) (by omega) (by omega)
  simp only [Nat.zero_mul, Nat.zero_add, Nat.zero_mod, Bool.false_eq_true, ↓reduceIte] at hL0
  have hR0 : (projectVecOut s ⟨"Out"⟩ `Out .fp32 (1 * 1) σBad).mem ⟨"Out"⟩ 0 =
      MemCell.real (wte (Spec.ids raw hRange ⟨0, by omega⟩) ⟨0, by omega⟩) := by
    unfold projectVecOut
    simp only [show (0 : Nat) < 1 * 1 by omega, and_self, ↓reduceIte]
    change MemCell.of .real (readFloat .fp32 (σBad.cell (Embedding.Tile.addr `Out 0))) = _
    rw [show Embedding.Tile.addr `Out 0 = Embedding.Tile.addr `Out (0 * 1 + 0) from rfl, hCellBad]
    rfl
  change F1.mem ⟨"Out"⟩ 0 ≠ (projectVecOut s ⟨"Out"⟩ `Out .fp32 (1 * 1) σBad).mem ⟨"Out"⟩ 0
  rw [hL0, hR0]
  intro hEq
  have hv := congrArg (fun c => c.readAs .real) hEq
  simp only [MemCell.real, MemCell.readAs_of_same, Option.some.injEq] at hv
  have hVal := Option.some.inj hv
  have hto : Int.toNat (s.readMemValue .int ⟨"Idx"⟩ 0 * ((1 : Nat) : Int) + ((0 : Nat) : Int)) =
      (Spec.ids raw hRange ⟨0, by omega⟩).val * 1 + 0 := by
    simpa [Spec.ids, raw] using Embedding.toNat_row (s.readMemValue .int ⟨"Idx"⟩ 0) (hRange ⟨0, by omega⟩).1 1 0
  simp only [wte, hto] at hVal
  exact hWpeNz (by linarith)

/-! ## Section 2: Embedding Backward (Whole-Grid `CrossFrontendEquiv` + Schedule-Independent Link) -/

/-- Triton whole-grid embedding backward program descriptor wrapping landed
`Embedding.Kernels.backwardKernel` (`#199`). -/
structure TritonEmbBwdProg where
  N : Nat
  T_seq : Nat
  V : Nat
  C : Nat
  BLOCK : Nat

/-- Collect all Triton atomic-add events across tokens `0, ..., N - 1` by executing landed
`Embedding.bwd` (`Embedding.backwardKernel`) via `Kernel.AtomicTraceStatefulList`. -/
def tritonEmbBwdAllEvents (T_seq C BLOCK N : Nat) (s : BlockState) : Option Triton.Trace :=
  (List.finRange N).foldlM (fun acc (n : Fin N) => do
    let (ev, _) ← Kernel.AtomicTraceStatefulList ⟨[n.val], 0⟩
      (Embedding.bwd ⟨"Idx"⟩ ⟨"dOut"⟩ ⟨"dWte"⟩ ⟨"dWpe"⟩ T_seq C BLOCK).body (setPid0 s n.val)
    pure (acc ++ ev)) []

/-- Apply a Triton atomic-add trace's exact real sums onto `dWte[0..V*C)` and `dWpe[0..T*C)`. -/
def applyTritonEmbBwdTrace (T_seq V C : Nat) (tr : Triton.Trace) (s : BlockState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"dWte"⟩ ∧ o < V * C then
        MemCell.real (s.readMem ⟨"dWte"⟩ o + tr.atomicAddRealSum (⟨"dWte"⟩, o))
      else if r = ⟨"dWpe"⟩ ∧ o < T_seq * C then
        MemCell.real (s.readMem ⟨"dWpe"⟩ o + tr.atomicAddRealSum (⟨"dWpe"⟩, o))
      else s.mem r o }

/-- Triton embedding backward `FrontendSemantics`: validates `Spec.IdsInRange` (matching the
precondition of signed `Embedding.backward_correct`), executes landed `Embedding.bwd` via
`Kernel.AtomicTraceStatefulList`, and applies exact real atomic-add sums. -/
def tritonEmbeddingBwdFrontend : FrontendSemantics TritonEmbBwdProg where
  inputs _ := [⟨"Idx"⟩, ⟨"dOut"⟩, ⟨"dWte"⟩, ⟨"dWpe"⟩]
  outputs _ := [⟨"dWte"⟩, ⟨"dWpe"⟩]
  run p _R s :=
    if 0 < p.T_seq ∧ 0 < p.N ∧ 0 < p.C ∧ p.C ≤ p.BLOCK ∧
        Spec.IdsInRange p.V (fun n : Fin p.N => s.readMemValue .int ⟨"Idx"⟩ n.val) then
      match tritonEmbBwdAllEvents p.T_seq p.C p.BLOCK p.N s with
      | some tr => some (applyTritonEmbBwdTrace p.T_seq p.V p.C tr s)
      | none => none
    else none

/-- Lowered `AlgKernel` for embedding backward: checks `guardIntRangeStmt ⟨"Idx"⟩ N V`,
normalizes `dWte[0..V*C)` and `dWpe[0..T*C)` to `.real` cells, and accumulates `dOut[n, c]`
into `dWte[Idx[n], c]` and `dWpe[n % T_seq, c]` for every `(n, c)`. -/
def embBwdAlg (N T_seq V C : Nat) : AlgKernel where
  inputs := [⟨"Idx"⟩, ⟨"dOut"⟩, ⟨"dWte"⟩, ⟨"dWpe"⟩]
  outputs := [⟨"dWte"⟩, ⟨"dWpe"⟩]
  body :=
    [ guardIntRangeStmt ⟨"Idx"⟩ N V,
      .forLoop "i" (V * C)
        [ .store .real [] (.region ⟨"dWte"⟩ (.ref .nat [] "i"))
            (.load .real (.region ⟨"dWte"⟩ (.ref .nat [] "i")) .none) .none ],
      .forLoop "i" (T_seq * C)
        [ .store .real [] (.region ⟨"dWpe"⟩ (.ref .nat [] "i"))
            (.load .real (.region ⟨"dWpe"⟩ (.ref .nat [] "i")) .none) .none ],
      .forLoop "n" N
        [ .forLoop "c" C
            [ .assign .real [] "g"
                (.load .real
                  (.region ⟨"dOut"⟩
                    (.add .nat .nil
                      (.mul .nat .nil (.ref .nat [] "n") (.constNat C))
                      (.ref .nat [] "c")))
                  .none),
              .store .real []
                (.region ⟨"dWte"⟩
                  (.castIntToNat
                    (.add .int .nil
                      (.mul .int .nil
                        (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none)
                        (.constInt C))
                      (.castNatToInt (.ref .nat [] "c")))))
                (.add .real .nil
                  (.load .real
                    (.region ⟨"dWte"⟩
                      (.castIntToNat
                        (.add .int .nil
                          (.mul .int .nil
                            (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none)
                            (.constInt C))
                          (.castNatToInt (.ref .nat [] "c")))))
                    .none)
                  (.ref .real [] "g"))
                .none,
              .store .real []
                (.region ⟨"dWpe"⟩
                  (.add .nat .nil
                    (.mul .nat .nil
                      (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq))
                      (.constNat C))
                    (.ref .nat [] "c")))
                (.add .real .nil
                  (.load .real
                    (.region ⟨"dWpe"⟩
                      (.add .nat .nil
                        (.mul .nat .nil
                          (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq))
                          (.constNat C))
                        (.ref .nat [] "c")))
                    .none)
                  (.ref .real [] "g"))
                .none ] ] ]

private theorem normRegionLoop_spec (R : RoundingModel) (reg : RegionName) (len : Nat) (s0 : BlockState)
    (k : Nat) (hk : k ≤ len) (s : BlockState)
    (hrem : ∀ o, k ≤ o → s.mem reg o = s0.mem reg o) :
    ∃ F, stepForLoopAuxR R "i" k len
      [ .store .real [] (.region reg (.ref .nat [] "i"))
          (.load .real (.region reg (.ref .nat [] "i")) .none) .none ] s = some F ∧
      (∀ o, k ≤ o → o < len → F.mem reg o = MemCell.real (s0.readMem reg o)) ∧
      (∀ r o, (r ≠ reg ∨ o < k ∨ len ≤ o) → F.mem r o = s.mem r o) := by
  by_cases heq : k = len
  · subst heq
    exact ⟨s, stepForLoopAuxR_self R "i" k _ s, fun _ h1 h2 => by omega, fun _ _ _ => rfl⟩
  · have hlt : k < len := by omega
    let s1 := s.setReg "i" .nat [] (Tile.scalar k)
    have hri : evalOpR R (.ref .nat [] "i") s1 = some (Tile.scalar k) := by
      conv_lhs => unfold evalOpR
      simp [s1, BlockState.setReg]
    have hload : evalOpR R (.load .real (.region reg (.ref .nat [] "i")) .none) s1 =
        some (Tile.scalar (some (s0.readMem reg k))) := by
      have hl := evalOpR_load_real R reg (.ref .nat [] "i") s1 k hri
      have hmk : s1.readMem reg k = s0.readMem reg k := by
        simp [BlockState.readMem, s1, BlockState.setReg, hrem k le_rfl]
      rwa [hmk] at hl
    have hst := stepStmtR_store_real R reg (.ref .nat [] "i")
      (.load .real (.region reg (.ref .nat [] "i")) .none) s1 k (s0.readMem reg k) hri hload
    let s2 := s1.writeMemTyped .real reg k (some (s0.readMem reg k))
    obtain ⟨F, hRest, hFHit, hFFrame⟩ :=
      normRegionLoop_spec R reg len s0 (k + 1) (by omega) s2
        (fun o ho => (writeMemTyped_real_miss s1 reg reg k o _ (Or.inr (by omega))).trans (hrem o (by omega)))
    refine ⟨F, ?_, ?_, ?_⟩
    · rw [stepForLoopAuxR_lt R "i" k len _ s hlt]
      dsimp only [s1] at hst
      simp only [stepStmtsR, hst, Option.bind]
      exact hRest
    · intro o hko holen
      by_cases hok : o = k
      · subst hok
        rw [hFFrame reg o (Or.inr (Or.inl (by omega)))]
        exact writeMemTyped_real_hit s1 reg o (s0.readMem reg o)
      · exact hFHit o (by omega) holen
    · intro r o h
      rw [hFFrame r o (by rcases h with hr | h1 | h2; exact Or.inl hr; exact Or.inr (Or.inl (by omega)); exact Or.inr (Or.inr h2))]
      apply writeMemTyped_real_miss
      rcases h with hr | h1 | h2
      · exact Or.inl hr
      · exact Or.inr (by omega)
      · exact Or.inr (by omega)
termination_by len - k

private theorem embBwdInnerLoop_spec (R : RoundingModel) {N T_seq V C : Nat}
    (hT0 : 0 < T_seq) (n : Fin N) (s0 : BlockState)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (hIdx0 : ∀ m : Fin N, s0.readMemValue .int ⟨"Idx"⟩ m.val = raw m)
    (k : Nat) (hk : k ≤ C) (s : BlockState)
    (wteCur : Fin V → Fin C → ℝ) (wpeCur : Fin T_seq → Fin C → ℝ)
    (hn : s.regs .nat [] "n" = some (Tile.scalar n.val))
    (hIdx : ∀ o, s.mem ⟨"Idx"⟩ o = s0.mem ⟨"Idx"⟩ o)
    (hDout : ∀ o, s.mem ⟨"dOut"⟩ o = s0.mem ⟨"dOut"⟩ o)
    (hWte : ∀ (v : Fin V) (c : Fin C), s.mem ⟨"dWte"⟩ (v.val * C + c.val) = MemCell.real (wteCur v c))
    (hWpe : ∀ (t : Fin T_seq) (c : Fin C), s.mem ⟨"dWpe"⟩ (t.val * C + c.val) = MemCell.real (wpeCur t c)) :
    ∃ F, stepForLoopAuxR R "c" k C
      [ .assign .real [] "g"
          (.load .real
            (.region ⟨"dOut"⟩
              (.add .nat .nil
                (.mul .nat .nil (.ref .nat [] "n") (.constNat C))
                (.ref .nat [] "c")))
            .none),
        .store .real []
          (.region ⟨"dWte"⟩
            (.castIntToNat
              (.add .int .nil
                (.mul .int .nil
                  (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none)
                  (.constInt C))
                (.castNatToInt (.ref .nat [] "c")))))
          (.add .real .nil
            (.load .real
              (.region ⟨"dWte"⟩
                (.castIntToNat
                  (.add .int .nil
                    (.mul .int .nil
                      (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none)
                      (.constInt C))
                    (.castNatToInt (.ref .nat [] "c")))))
              .none)
            (.ref .real [] "g"))
          .none,
        .store .real []
          (.region ⟨"dWpe"⟩
            (.add .nat .nil
              (.mul .nat .nil
                (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq))
                (.constNat C))
              (.ref .nat [] "c")))
          (.add .real .nil
            (.load .real
              (.region ⟨"dWpe"⟩
                (.add .nat .nil
                  (.mul .nat .nil
                    (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq))
                    (.constNat C))
                  (.ref .nat [] "c")))
              .none)
            (.ref .real [] "g"))
          .none ] s = some F ∧
      F.regs .nat [] "n" = some (Tile.scalar n.val) ∧
      (∀ o, F.mem ⟨"Idx"⟩ o = s0.mem ⟨"Idx"⟩ o) ∧
      (∀ o, F.mem ⟨"dOut"⟩ o = s0.mem ⟨"dOut"⟩ o) ∧
      (∀ (v : Fin V) (c : Fin C), F.mem ⟨"dWte"⟩ (v.val * C + c.val) =
        MemCell.real (wteCur v c + if k ≤ c.val ∧ Spec.ids raw hRange n = v then s0.readMem ⟨"dOut"⟩ (n.val * C + c.val) else 0)) ∧
      (∀ (t : Fin T_seq) (c : Fin C), F.mem ⟨"dWpe"⟩ (t.val * C + c.val) =
        MemCell.real (wpeCur t c + if k ≤ c.val ∧ n.val % T_seq = t.val then s0.readMem ⟨"dOut"⟩ (n.val * C + c.val) else 0)) ∧
      (∀ r o, r ≠ ⟨"dWte"⟩ → r ≠ ⟨"dWpe"⟩ → F.mem r o = s.mem r o) ∧
      (∀ o, V * C ≤ o → F.mem ⟨"dWte"⟩ o = s.mem ⟨"dWte"⟩ o) ∧
      (∀ o, T_seq * C ≤ o → F.mem ⟨"dWpe"⟩ o = s.mem ⟨"dWpe"⟩ o) := by
  by_cases heq : k = C
  · subst heq
    refine ⟨s, stepForLoopAuxR_self R "c" k _ s, hn, hIdx, hDout, ?_, ?_, fun _ _ _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩
    · intro v c; simp [show ¬ k ≤ c.val by omega, hWte v c]
    · intro t c; simp [show ¬ k ≤ c.val by omega, hWpe t c]
  · have hlt : k < C := by omega
    let ck : Fin C := ⟨k, hlt⟩
    let v0 : Fin V := Spec.ids raw hRange n
    let t0 : Fin T_seq := ⟨n.val % T_seq, Nat.mod_lt _ hT0⟩
    let gVal : ℝ := s0.readMem ⟨"dOut"⟩ (n.val * C + k)
    let s1 := s.setReg "c" .nat [] (Tile.scalar k)
    have hs1n : s1.regs .nat [] "n" = some (Tile.scalar n.val) := by
      simp [s1, BlockState.setReg, show ("n" : RegName) ≠ "c" by decide, hn]
    have hs1c : s1.regs .nat [] "c" = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    have hgEval : evalOpR R (.load .real (.region ⟨"dOut"⟩
        (.add .nat .nil (.mul .nat .nil (.ref .nat [] "n") (.constNat C)) (.ref .nat [] "c"))) .none) s1 =
        some (Tile.scalar (some gVal)) := by
      have h1 : evalOpR R (.ref .nat [] "n") s1 = some (Tile.scalar n.val) := by
        conv_lhs => unfold evalOpR
        exact hs1n
      have h2 : evalOpR R (.constNat C) s1 = some (Tile.scalar C) := by unfold evalOpR; rfl
      have h3 : evalOpR R (.mul .nat .nil (.ref .nat [] "n") (.constNat C)) s1 = some (Tile.scalar (n.val * C)) := by
        conv_lhs => unfold evalOpR
        rw [h1, h2]; rfl
      have h4 : evalOpR R (.ref .nat [] "c") s1 = some (Tile.scalar k) := by
        conv_lhs => unfold evalOpR
        exact hs1c
      have h5 : evalOpR R (.add .nat .nil (.mul .nat .nil (.ref .nat [] "n") (.constNat C)) (.ref .nat [] "c")) s1 =
          some (Tile.scalar (n.val * C + k)) := by
        conv_lhs => unfold evalOpR
        rw [h3, h4]; rfl
      have hl := evalOpR_load_real R ⟨"dOut"⟩ _ s1 _ h5
      have hm : s1.readMem ⟨"dOut"⟩ (n.val * C + k) = gVal := by
        simp [BlockState.readMem, s1, BlockState.setReg, hDout, gVal]
      rwa [hm] at hl
    let s2 := s1.setReg "g" .real [] (Tile.scalar (some gVal))
    have hstep1 : stepStmtR R (.assign .real [] "g"
        (.load .real (.region ⟨"dOut"⟩ (.add .nat .nil (.mul .nat .nil (.ref .nat [] "n") (.constNat C)) (.ref .nat [] "c"))) .none)) s1 =
        some s2 := evalOpR_assign_real R "g" _ s1 gVal hgEval
    have hs2n : s2.regs .nat [] "n" = some (Tile.scalar n.val) := by
      simp [s2, BlockState.setReg, show ("n" : RegName) ≠ "g" by decide, hs1n]
    have hs2c : s2.regs .nat [] "c" = some (Tile.scalar k) := by
      simp [s2, BlockState.setReg, show ("c" : RegName) ≠ "g" by decide, hs1c]
    have hs2g : s2.regs .real [] "g" = some (Tile.scalar (some gVal)) := by
      simp [s2, BlockState.setReg]
    have hwteOff : evalOpR R (.castIntToNat (.add .int .nil
        (.mul .int .nil (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none) (.constInt C))
        (.castNatToInt (.ref .nat [] "c")))) s2 = some (Tile.scalar (v0.val * C + k)) := by
      have h1 : evalOpR R (.ref .nat [] "n") s2 = some (Tile.scalar n.val) := by
        conv_lhs => unfold evalOpR
        exact hs2n
      have h2 : evalOpR R (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none) s2 =
          some (Tile.scalar (raw n)) := by
        have hl := evalOpR_load_int R ⟨"Idx"⟩ (.ref .nat [] "n") s2 n.val h1
        have hi : s2.readMemValue .int ⟨"Idx"⟩ n.val = raw n := by
          rw [← hIdx0 n]; simp [s2, s1, BlockState.setReg, BlockState.readMemValue, BlockState.readMemTyped, hIdx]
        rwa [hi] at hl
      have h3 : evalOpR R (.constInt C) s2 = some (Tile.scalar (C : Int)) := by unfold evalOpR; rfl
      have h4 : evalOpR R (.mul .int .nil (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none) (.constInt C)) s2 =
          some (Tile.scalar (raw n * (C : Int))) := by
        conv_lhs => unfold evalOpR
        rw [h2, h3]; rfl
      have h5 : evalOpR R (.ref .nat [] "c") s2 = some (Tile.scalar k) := by
        conv_lhs => unfold evalOpR
        exact hs2c
      have h6 : evalOpR R (.castNatToInt (.ref .nat [] "c")) s2 = some (Tile.scalar (k : Int)) := by
        conv_lhs => unfold evalOpR
        rw [h5]; rfl
      have h7 : evalOpR R (.add .int .nil
          (.mul .int .nil (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none) (.constInt C))
          (.castNatToInt (.ref .nat [] "c"))) s2 = some (Tile.scalar (raw n * (C : Int) + (k : Int))) := by
        conv_lhs => unfold evalOpR
        rw [h4, h6]; rfl
      conv_lhs => unfold evalOpR
      rw [h7]
      have hto : Int.toNat (raw n * (C : Int) + (k : Int)) = v0.val * C + k := by
        simpa [v0, Spec.ids] using Embedding.toNat_row (raw n) (hRange n).1 C k
      simp only [bind, Option.bind]
      congr 1; apply congrArg Tile.mk; funext _; exact hto
    have hwteVal : evalOpR R (.add .real .nil
        (.load .real (.region ⟨"dWte"⟩ (.castIntToNat (.add .int .nil
          (.mul .int .nil (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none) (.constInt C))
          (.castNatToInt (.ref .nat [] "c"))))) .none)
        (.ref .real [] "g")) s2 = some (Tile.scalar (some (wteCur v0 ck + gVal))) := by
      have hl : evalOpR R (.load .real (.region ⟨"dWte"⟩ (.castIntToNat (.add .int .nil
          (.mul .int .nil (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none) (.constInt C))
          (.castNatToInt (.ref .nat [] "c"))))) .none) s2 = some (Tile.scalar (some (wteCur v0 ck))) := by
        have hl' := evalOpR_load_real R ⟨"dWte"⟩ _ s2 _ hwteOff
        have hm : s2.readMem ⟨"dWte"⟩ (v0.val * C + k) = wteCur v0 ck := by
          have := hWte v0 ck
          simp [s2, s1, BlockState.setReg, BlockState.readMem, ck] at this ⊢
          rw [this]; rfl
        rwa [hm] at hl'
      have hg : evalOpR R (.ref .real [] "g") s2 = some (Tile.scalar (some gVal)) := by
        conv_lhs => unfold evalOpR
        exact hs2g
      conv_lhs => unfold evalOpR
      rw [hl, hg]; rfl
    have hstep2 := stepStmtR_store_real R ⟨"dWte"⟩ _ _ s2 (v0.val * C + k) (wteCur v0 ck + gVal) hwteOff hwteVal
    let s3 := s2.writeMemTyped .real ⟨"dWte"⟩ (v0.val * C + k) (some (wteCur v0 ck + gVal))
    have hs3n : s3.regs .nat [] "n" = some (Tile.scalar n.val) := by simpa [s3, BlockState.writeMemTyped] using hs2n
    have hs3c : s3.regs .nat [] "c" = some (Tile.scalar k) := by simpa [s3, BlockState.writeMemTyped] using hs2c
    have hs3g : s3.regs .real [] "g" = some (Tile.scalar (some gVal)) := by simpa [s3, BlockState.writeMemTyped] using hs2g
    have hwpeOff : evalOpR R (.add .nat .nil (.mul .nat .nil (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq)) (.constNat C)) (.ref .nat [] "c")) s3 =
        some (Tile.scalar (t0.val * C + k)) := by
      have h1 : evalOpR R (.ref .nat [] "n") s3 = some (Tile.scalar n.val) := by
        conv_lhs => unfold evalOpR
        exact hs3n
      have h2 : evalOpR R (.constNat T_seq) s3 = some (Tile.scalar T_seq) := by unfold evalOpR; rfl
      have h3 : evalOpR R (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq)) s3 = some (Tile.scalar t0.val) := by
        conv_lhs => unfold evalOpR
        rw [h1, h2]; rfl
      have h4 : evalOpR R (.constNat C) s3 = some (Tile.scalar C) := by unfold evalOpR; rfl
      have h5 : evalOpR R (.mul .nat .nil (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq)) (.constNat C)) s3 = some (Tile.scalar (t0.val * C)) := by
        conv_lhs => unfold evalOpR
        rw [h3, h4]; rfl
      have h6 : evalOpR R (.ref .nat [] "c") s3 = some (Tile.scalar k) := by
        conv_lhs => unfold evalOpR
        exact hs3c
      conv_lhs => unfold evalOpR
      rw [h5, h6]; rfl
    have hWpeNeWte : (⟨"dWpe"⟩ : RegionName) ≠ ⟨"dWte"⟩ := by decide
    have hwpeVal : evalOpR R (.add .real .nil
        (.load .real (.region ⟨"dWpe"⟩ (.add .nat .nil (.mul .nat .nil (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq)) (.constNat C)) (.ref .nat [] "c"))) .none)
        (.ref .real [] "g")) s3 = some (Tile.scalar (some (wpeCur t0 ck + gVal))) := by
      have hl : evalOpR R (.load .real (.region ⟨"dWpe"⟩ (.add .nat .nil (.mul .nat .nil (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq)) (.constNat C)) (.ref .nat [] "c"))) .none) s3 = some (Tile.scalar (some (wpeCur t0 ck))) := by
        have hl' := evalOpR_load_real R ⟨"dWpe"⟩ _ s3 _ hwpeOff
        have hm : s3.readMem ⟨"dWpe"⟩ (t0.val * C + k) = wpeCur t0 ck := by
          have hmem : s3.mem ⟨"dWpe"⟩ (t0.val * C + k) = MemCell.real (wpeCur t0 ck) := by
            have hpres := writeMemTyped_real_miss s2 ⟨"dWte"⟩ ⟨"dWpe"⟩ (v0.val * C + k) (t0.val * C + k)
              (wteCur v0 ck + gVal) (Or.inl hWpeNeWte)
            exact hpres.trans (hWpe t0 ck)
          simp only [BlockState.readMem, BlockState.readMemValue, BlockState.readMemTyped,
            hmem, MemCell.real, MemCell.readAs_of_same]
        rwa [hm] at hl'
      have hg : evalOpR R (.ref .real [] "g") s3 = some (Tile.scalar (some gVal)) := by
        conv_lhs => unfold evalOpR
        exact hs3g
      conv_lhs => unfold evalOpR
      rw [hl, hg]; rfl
    have hstep3 := stepStmtR_store_real R ⟨"dWpe"⟩ _ _ s3 (t0.val * C + k) (wpeCur t0 ck + gVal) hwpeOff hwpeVal
    let s4 := s3.writeMemTyped .real ⟨"dWpe"⟩ (t0.val * C + k) (some (wpeCur t0 ck + gVal))
    let wteNext : Fin V → Fin C → ℝ := fun v c => wteCur v c + if c = ck ∧ v0 = v then gVal else 0
    let wpeNext : Fin T_seq → Fin C → ℝ := fun t c => wpeCur t c + if c = ck ∧ t0 = t then gVal else 0
    have hIdxNeWte : (⟨"Idx"⟩ : RegionName) ≠ ⟨"dWte"⟩ := by decide
    have hIdxNeWpe : (⟨"Idx"⟩ : RegionName) ≠ ⟨"dWpe"⟩ := by decide
    have hOutNeWte : (⟨"dOut"⟩ : RegionName) ≠ ⟨"dWte"⟩ := by decide
    have hOutNeWpe : (⟨"dOut"⟩ : RegionName) ≠ ⟨"dWpe"⟩ := by decide
    have hWteNeWpe : (⟨"dWte"⟩ : RegionName) ≠ ⟨"dWpe"⟩ := by decide
    obtain ⟨F, hRest, hFn, hFIdx, hFDout, hFWte, hFWpe, hFFrame, hFWteOob, hFWpeOob⟩ :=
      embBwdInnerLoop_spec R hT0 n s0 raw hRange hIdx0 (k + 1) (by omega) s4 wteNext wpeNext
        (by simpa [s4, BlockState.writeMemTyped] using hs3n)
        (fun o => (writeMemTyped_real_miss s3 ⟨"dWpe"⟩ ⟨"Idx"⟩ _ o _ (Or.inl hIdxNeWpe)).trans
          ((writeMemTyped_real_miss s2 ⟨"dWte"⟩ ⟨"Idx"⟩ _ o _ (Or.inl hIdxNeWte)).trans (hIdx o)))
        (fun o => (writeMemTyped_real_miss s3 ⟨"dWpe"⟩ ⟨"dOut"⟩ _ o _ (Or.inl hOutNeWpe)).trans
          ((writeMemTyped_real_miss s2 ⟨"dWte"⟩ ⟨"dOut"⟩ _ o _ (Or.inl hOutNeWte)).trans (hDout o)))
        (fun v c => by
          rw [writeMemTyped_real_miss s3 ⟨"dWpe"⟩ ⟨"dWte"⟩ _ _ _ (Or.inl hWteNeWpe)]
          by_cases hhit : c = ck ∧ v0 = v
          · rcases hhit with ⟨rfl, rfl⟩
            have hw := writeMemTyped_real_hit s2 ⟨"dWte"⟩ (v0.val * C + k) (wteCur v0 ck + gVal)
            simpa [wteNext, s3, ck] using hw
          · rw [writeMemTyped_real_miss s2 ⟨"dWte"⟩ ⟨"dWte"⟩ _ _ _ (Or.inr fun heq => by
              have hrc := Embedding.row_eq c.isLt hlt heq
              exact hhit ⟨Fin.ext hrc.2, Fin.ext hrc.1.symm⟩)]
            simp [wteNext, hhit, s2, s1, BlockState.setReg, hWte v c])
        (fun t c => by
          by_cases hhit : c = ck ∧ t0 = t
          · rcases hhit with ⟨rfl, rfl⟩
            have hw := writeMemTyped_real_hit s3 ⟨"dWpe"⟩ (t0.val * C + k) (wpeCur t0 ck + gVal)
            simpa [wpeNext, s4, ck] using hw
          · rw [writeMemTyped_real_miss s3 ⟨"dWpe"⟩ ⟨"dWpe"⟩ _ _ _ (Or.inr fun heq => by
              have hrc := Embedding.row_eq c.isLt hlt heq
              exact hhit ⟨Fin.ext hrc.2, Fin.ext hrc.1.symm⟩)]
            rw [writeMemTyped_real_miss s2 ⟨"dWte"⟩ ⟨"dWpe"⟩ _ _ _ (Or.inl hWpeNeWte)]
            simp [wpeNext, hhit, s2, s1, BlockState.setReg, hWpe t c])
    refine ⟨F, ?_, hFn, hFIdx, hFDout, ?_, ?_, ?_, ?_, ?_⟩
    · rw [stepForLoopAuxR_lt R "c" k C _ s hlt]
      dsimp only [s1, s2, s3] at hstep1 hstep2 hstep3
      simp only [stepStmtsR, hstep1, hstep2, hstep3, Option.bind]
      exact hRest
    · intro v c
      rw [hFWte v c]
      congr 1; dsimp only [wteNext, v0, ck, gVal]
      by_cases hc : c.val = k
      · have hck : c = ⟨k, hlt⟩ := Fin.ext hc
        subst hck
        by_cases hv : Spec.ids raw hRange n = v <;> simp [hv, show ¬ k + 1 ≤ k by omega]
      · have hne : c ≠ ⟨k, hlt⟩ := fun h => hc (congrArg Fin.val h)
        by_cases hkc : k ≤ c.val
        · have hkc1 : k + 1 ≤ c.val := by omega
          by_cases hv : Spec.ids raw hRange n = v <;> simp [hne, hkc, hkc1, hv]
        · have hkc1 : ¬ k + 1 ≤ c.val := by omega
          simp [hne, hkc, hkc1]
    · intro t c
      rw [hFWpe t c]
      congr 1; dsimp only [wpeNext, t0, ck, gVal]
      by_cases hc : c.val = k
      · have hck : c = ⟨k, hlt⟩ := Fin.ext hc
        subst hck
        by_cases ht : n.val % T_seq = t.val
        · have hteq : (⟨n.val % T_seq, Nat.mod_lt _ hT0⟩ : Fin T_seq) = t := Fin.ext ht
          simp [ht, hteq, show ¬ k + 1 ≤ k by omega]
        · have htne : (⟨n.val % T_seq, Nat.mod_lt _ hT0⟩ : Fin T_seq) ≠ t := fun h => ht (congrArg Fin.val h)
          simp [ht, htne, show ¬ k + 1 ≤ k by omega]
      · have hne : c ≠ ⟨k, hlt⟩ := fun h => hc (congrArg Fin.val h)
        by_cases hkc : k ≤ c.val
        · have hkc1 : k + 1 ≤ c.val := by omega
          by_cases ht : n.val % T_seq = t.val <;> simp [hne, hkc, hkc1, ht]
        · have hkc1 : ¬ k + 1 ≤ c.val := by omega
          simp [hne, hkc, hkc1]
    · intro r o hr1 hr2
      rw [hFFrame r o hr1 hr2,
          writeMemTyped_real_miss s3 ⟨"dWpe"⟩ r _ o _ (Or.inl hr2),
          writeMemTyped_real_miss s2 ⟨"dWte"⟩ r _ o _ (Or.inl hr1)]
      rfl
    · intro o ho
      rw [hFWteOob o ho,
          writeMemTyped_real_miss s3 ⟨"dWpe"⟩ ⟨"dWte"⟩ _ o _ (Or.inl hWteNeWpe),
          writeMemTyped_real_miss s2 ⟨"dWte"⟩ ⟨"dWte"⟩ _ o _ (Or.inr fun heq => by
            have : v0.val * C + k < (v0.val + 1) * C := by rw [Nat.add_mul, Nat.one_mul]; omega
            have : (v0.val + 1) * C ≤ V * C := Nat.mul_le_mul_right C v0.isLt
            omega)]
      rfl
    · intro o ho
      rw [hFWpeOob o ho,
          writeMemTyped_real_miss s3 ⟨"dWpe"⟩ ⟨"dWpe"⟩ _ o _ (Or.inr fun heq => by
            have : t0.val * C + k < (t0.val + 1) * C := by rw [Nat.add_mul, Nat.one_mul]; omega
            have : (t0.val + 1) * C ≤ T_seq * C := Nat.mul_le_mul_right C t0.isLt
            omega),
          writeMemTyped_real_miss s2 ⟨"dWte"⟩ ⟨"dWpe"⟩ _ o _ (Or.inl hWpeNeWte)]
      rfl
termination_by C - k

private theorem embBwdOuterLoop_spec (R : RoundingModel) {N T_seq V C : Nat}
    (hT0 : 0 < T_seq) (s0 : BlockState)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (hIdx0 : ∀ m : Fin N, s0.readMemValue .int ⟨"Idx"⟩ m.val = raw m)
    (k : Nat) (hk : k ≤ N) (s : BlockState)
    (wteCur : Fin V → Fin C → ℝ) (wpeCur : Fin T_seq → Fin C → ℝ)
    (hIdx : ∀ o, s.mem ⟨"Idx"⟩ o = s0.mem ⟨"Idx"⟩ o)
    (hDout : ∀ o, s.mem ⟨"dOut"⟩ o = s0.mem ⟨"dOut"⟩ o)
    (hWte : ∀ (v : Fin V) (c : Fin C), s.mem ⟨"dWte"⟩ (v.val * C + c.val) = MemCell.real (wteCur v c))
    (hWpe : ∀ (t : Fin T_seq) (c : Fin C), s.mem ⟨"dWpe"⟩ (t.val * C + c.val) = MemCell.real (wpeCur t c)) :
    ∃ F, stepForLoopAuxR R "n" k N
      [ .forLoop "c" C
          [ .assign .real [] "g"
              (.load .real
                (.region ⟨"dOut"⟩
                  (.add .nat .nil
                    (.mul .nat .nil (.ref .nat [] "n") (.constNat C))
                    (.ref .nat [] "c")))
                .none),
            .store .real []
              (.region ⟨"dWte"⟩
                (.castIntToNat
                  (.add .int .nil
                    (.mul .int .nil
                      (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none)
                      (.constInt C))
                    (.castNatToInt (.ref .nat [] "c")))))
              (.add .real .nil
                (.load .real
                  (.region ⟨"dWte"⟩
                    (.castIntToNat
                      (.add .int .nil
                        (.mul .int .nil
                          (.load .int (.region ⟨"Idx"⟩ (.ref .nat [] "n")) .none)
                          (.constInt C))
                        (.castNatToInt (.ref .nat [] "c")))))
                  .none)
                (.ref .real [] "g"))
              .none,
            .store .real []
              (.region ⟨"dWpe"⟩
                (.add .nat .nil
                  (.mul .nat .nil
                    (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq))
                    (.constNat C))
                  (.ref .nat [] "c")))
              (.add .real .nil
                (.load .real
                  (.region ⟨"dWpe"⟩
                    (.add .nat .nil
                      (.mul .nat .nil
                        (.mod .nat .nil (.ref .nat [] "n") (.constNat T_seq))
                        (.constNat C))
                      (.ref .nat [] "c")))
                  .none)
                (.ref .real [] "g"))
              .none ] ] s = some F ∧
      (∀ (v : Fin V) (c : Fin C), F.mem ⟨"dWte"⟩ (v.val * C + c.val) =
        MemCell.real (wteCur v c +
          ∑ n : Fin N, if k ≤ n.val ∧ Spec.ids raw hRange n = v then s0.readMem ⟨"dOut"⟩ (n.val * C + c.val) else 0)) ∧
      (∀ (t : Fin T_seq) (c : Fin C), F.mem ⟨"dWpe"⟩ (t.val * C + c.val) =
        MemCell.real (wpeCur t c +
          ∑ n : Fin N, if k ≤ n.val ∧ n.val % T_seq = t.val then s0.readMem ⟨"dOut"⟩ (n.val * C + c.val) else 0)) ∧
      (∀ r o, r ≠ ⟨"dWte"⟩ → r ≠ ⟨"dWpe"⟩ → F.mem r o = s.mem r o) ∧
      (∀ o, V * C ≤ o → F.mem ⟨"dWte"⟩ o = s.mem ⟨"dWte"⟩ o) ∧
      (∀ o, T_seq * C ≤ o → F.mem ⟨"dWpe"⟩ o = s.mem ⟨"dWpe"⟩ o) := by
  by_cases heq : k = N
  · subst heq
    refine ⟨s, stepForLoopAuxR_self R "n" k _ s, ?_, ?_, fun _ _ _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩
    · intro v c; simp [show ∀ n : Fin k, ¬ k ≤ n.val by intro n; omega, hWte v c]
    · intro t c; simp [show ∀ n : Fin k, ¬ k ≤ n.val by intro n; omega, hWpe t c]
  · have hlt : k < N := by omega
    let nk : Fin N := ⟨k, hlt⟩
    let s1 := s.setReg "n" .nat [] (Tile.scalar k)
    have hs1n : s1.regs .nat [] "n" = some (Tile.scalar k) := by simp [s1, BlockState.setReg]
    obtain ⟨sRow, hInner, _, hRowIdx, hRowDout, hRowWte, hRowWpe, hRowFrame, hRowWteOob, hRowWpeOob⟩ :=
      embBwdInnerLoop_spec R hT0 nk s0 raw hRange hIdx0 0 (Nat.zero_le C) s1 wteCur wpeCur
        hs1n hIdx hDout hWte hWpe
    let wteNext : Fin V → Fin C → ℝ := fun v c =>
      wteCur v c + if Spec.ids raw hRange nk = v then s0.readMem ⟨"dOut"⟩ (k * C + c.val) else 0
    let wpeNext : Fin T_seq → Fin C → ℝ := fun t c =>
      wpeCur t c + if k % T_seq = t.val then s0.readMem ⟨"dOut"⟩ (k * C + c.val) else 0
    obtain ⟨F, hRest, hFWte, hFWpe, hFFrame, hFWteOob, hFWpeOob⟩ :=
      embBwdOuterLoop_spec R hT0 s0 raw hRange hIdx0 (k + 1) (by omega) sRow wteNext wpeNext
        hRowIdx hRowDout
        (fun v c => by simpa [wteNext, nk] using hRowWte v c)
        (fun t c => by simpa [wpeNext, nk] using hRowWpe t c)
    refine ⟨F, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [stepForLoopAuxR_lt R "n" k N _ s hlt]
      dsimp only [s1] at hInner
      simp only [stepStmtsR, stepStmtR, hInner, Option.bind]
      exact hRest
    · intro v c
      rw [hFWte v c]
      congr 1
      dsimp only [wteNext]
      rw [add_assoc]; congr 1
      conv_rhs => rw [← Finset.add_sum_erase _ _ (Finset.mem_univ nk)]
      have hnk : (if k ≤ nk.val ∧ Spec.ids raw hRange nk = v then s0.readMem ⟨"dOut"⟩ (nk.val * C + c.val) else 0) =
          (if Spec.ids raw hRange nk = v then s0.readMem ⟨"dOut"⟩ (k * C + c.val) else 0) := by simp [nk]
      rw [hnk]; congr 1
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ nk)]
      have hz : (if k + 1 ≤ nk.val ∧ Spec.ids raw hRange nk = v then s0.readMem ⟨"dOut"⟩ (nk.val * C + c.val) else 0) = 0 := by
        simp [nk]
      rw [hz, zero_add]
      apply Finset.sum_congr rfl
      intro n hn
      have hne : n.val ≠ k := fun h => (Finset.mem_erase.mp hn).1 (Fin.ext h)
      by_cases hkn : k ≤ n.val
      · have hkn1 : k + 1 ≤ n.val := by omega
        simp [hkn, hkn1]
      · have hkn1 : ¬ k + 1 ≤ n.val := by omega
        simp [hkn, hkn1]
    · intro t c
      rw [hFWpe t c]
      congr 1
      dsimp only [wpeNext]
      rw [add_assoc]; congr 1
      conv_rhs => rw [← Finset.add_sum_erase _ _ (Finset.mem_univ nk)]
      have hnk : (if k ≤ nk.val ∧ nk.val % T_seq = t.val then s0.readMem ⟨"dOut"⟩ (nk.val * C + c.val) else 0) =
          (if k % T_seq = t.val then s0.readMem ⟨"dOut"⟩ (k * C + c.val) else 0) := by simp [nk]
      rw [hnk]; congr 1
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ nk)]
      have hz : (if k + 1 ≤ nk.val ∧ nk.val % T_seq = t.val then s0.readMem ⟨"dOut"⟩ (nk.val * C + c.val) else 0) = 0 := by
        simp [nk]
      rw [hz, zero_add]
      apply Finset.sum_congr rfl
      intro n hn
      have hne : n.val ≠ k := fun h => (Finset.mem_erase.mp hn).1 (Fin.ext h)
      by_cases hkn : k ≤ n.val
      · have hkn1 : k + 1 ≤ n.val := by omega
        simp [hkn, hkn1]
      · have hkn1 : ¬ k + 1 ≤ n.val := by omega
        simp [hkn, hkn1]
    · intro r o hr1 hr2
      rw [hFFrame r o hr1 hr2, hRowFrame r o hr1 hr2]; rfl
    · intro o ho
      rw [hFWteOob o ho, hRowWteOob o ho]; rfl
    · intro o ho
      rw [hFWpeOob o ho, hRowWpeOob o ho]; rfl
termination_by N - k

private theorem embBwdAlg_execR_ok (R : RoundingModel) {N T_seq V C : Nat}
    (hT0 : 0 < T_seq) (s : BlockState)
    (hRange : Spec.IdsInRange V (fun n : Fin N => s.readMemValue .int ⟨"Idx"⟩ n.val)) :
    ∃ F, execR R (embBwdAlg N T_seq V C) s = some F ∧
      (∀ (v : Fin V) (c : Fin C), F.mem ⟨"dWte"⟩ (v.val * C + c.val) =
        MemCell.real (Spec.wteGradTied
          (fun v' c' => s.readMem ⟨"dWte"⟩ (v'.val * C + c'.val))
          (Spec.ids (fun n : Fin N => s.readMemValue .int ⟨"Idx"⟩ n.val) hRange)
          (fun n c' => s.readMem ⟨"dOut"⟩ (n.val * C + c'.val)) v c)) ∧
      (∀ (t : Fin T_seq) (c : Fin C), F.mem ⟨"dWpe"⟩ (t.val * C + c.val) =
        MemCell.real (s.readMem ⟨"dWpe"⟩ (t.val * C + c.val) +
          Spec.wpeGrad (fun (n : Fin N) c' => s.readMem ⟨"dOut"⟩ (n.val * C + c'.val)) t c)) ∧
      (∀ r o, r ≠ ⟨"dWte"⟩ → r ≠ ⟨"dWpe"⟩ → F.mem r o = s.mem r o) ∧
      (∀ o, V * C ≤ o → F.mem ⟨"dWte"⟩ o = s.mem ⟨"dWte"⟩ o) ∧
      (∀ o, T_seq * C ≤ o → F.mem ⟨"dWpe"⟩ o = s.mem ⟨"dWpe"⟩ o) := by
  obtain ⟨sG, hGuard, hGuardMem⟩ :=
    stepStmtR_guardIntRange_ok R ⟨"Idx"⟩ N V s hRange
  obtain ⟨s1, hNorm1, hNorm1Hit, hNorm1Frame⟩ :=
    normRegionLoop_spec R ⟨"dWte"⟩ (V * C) s 0 (Nat.zero_le _) sG
      (fun _ _ => congrFun (congrFun hGuardMem _) _)
  have hWpeNeWte : (⟨"dWpe"⟩ : RegionName) ≠ ⟨"dWte"⟩ := by decide
  have hWteNeWpe : (⟨"dWte"⟩ : RegionName) ≠ ⟨"dWpe"⟩ := by decide
  have hIdxNeWte : (⟨"Idx"⟩ : RegionName) ≠ ⟨"dWte"⟩ := by decide
  have hIdxNeWpe : (⟨"Idx"⟩ : RegionName) ≠ ⟨"dWpe"⟩ := by decide
  have hOutNeWte : (⟨"dOut"⟩ : RegionName) ≠ ⟨"dWte"⟩ := by decide
  have hOutNeWpe : (⟨"dOut"⟩ : RegionName) ≠ ⟨"dWpe"⟩ := by decide
  obtain ⟨s2, hNorm2, hNorm2Hit, hNorm2Frame⟩ :=
    normRegionLoop_spec R ⟨"dWpe"⟩ (T_seq * C) s 0 (Nat.zero_le _) s1
      (fun o _ => (hNorm1Frame ⟨"dWpe"⟩ o (Or.inl hWpeNeWte)).trans (congrFun (congrFun hGuardMem _) _))
  let raw : Fin N → ℤ := fun n => s.readMemValue .int ⟨"Idx"⟩ n.val
  let dLmHead : Fin V → Fin C → ℝ := fun v c => s.readMem ⟨"dWte"⟩ (v.val * C + c.val)
  let initWpe : Fin T_seq → Fin C → ℝ := fun t c => s.readMem ⟨"dWpe"⟩ (t.val * C + c.val)
  obtain ⟨F, hLoop, hFWte, hFWpe, hFFrame, hFWteOob, hFWpeOob⟩ :=
    embBwdOuterLoop_spec R hT0 s raw hRange (fun _ => rfl) 0 (Nat.zero_le _) s2 dLmHead initWpe
      (fun o => (hNorm2Frame ⟨"Idx"⟩ o (Or.inl hIdxNeWpe)).trans
        ((hNorm1Frame ⟨"Idx"⟩ o (Or.inl hIdxNeWte)).trans (congrFun (congrFun hGuardMem _) _)))
      (fun o => (hNorm2Frame ⟨"dOut"⟩ o (Or.inl hOutNeWpe)).trans
        ((hNorm1Frame ⟨"dOut"⟩ o (Or.inl hOutNeWte)).trans (congrFun (congrFun hGuardMem _) _)))
      (fun v c => by
        rw [hNorm2Frame ⟨"dWte"⟩ _ (Or.inl hWteNeWpe)]
        have hlt : v.val * C + c.val < V * C := by
          have : v.val * C + c.val < (v.val + 1) * C := by rw [Nat.add_mul, Nat.one_mul]; omega
          exact lt_of_lt_of_le this (Nat.mul_le_mul_right C v.isLt)
        exact hNorm1Hit _ (Nat.zero_le _) hlt)
      (fun t c => by
        have hlt : t.val * C + c.val < T_seq * C := by
          have : t.val * C + c.val < (t.val + 1) * C := by rw [Nat.add_mul, Nat.one_mul]; omega
          exact lt_of_lt_of_le this (Nat.mul_le_mul_right C t.isLt)
        exact hNorm2Hit _ (Nat.zero_le _) hlt)
  refine ⟨F, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold execR embBwdAlg
    simp only [stepStmtsR, hGuard, stepStmtR, hNorm1, hNorm2, hLoop]
  · intro v c
    rw [hFWte v c]
    congr 1
    simp only [Spec.wteGradTied, Spec.wteGrad, Finset.sum_filter, Nat.zero_le, true_and, dLmHead, raw]
  · intro t c
    rw [hFWpe t c]
    congr 1
    simp only [Spec.wpeGrad, Finset.sum_filter, Nat.zero_le, true_and, initWpe]
  · intro r o hr1 hr2
    rw [hFFrame r o hr1 hr2, hNorm2Frame r o (Or.inl hr2), hNorm1Frame r o (Or.inl hr1), hGuardMem]
  · intro o ho
    rw [hFWteOob o ho, hNorm2Frame ⟨"dWte"⟩ o (Or.inl hWteNeWpe), hNorm1Frame ⟨"dWte"⟩ o (Or.inr (Or.inr ho)), hGuardMem]
  · intro o ho
    rw [hFWpeOob o ho, hNorm2Frame ⟨"dWpe"⟩ o (Or.inr (Or.inr ho)), hNorm1Frame ⟨"dWpe"⟩ o (Or.inl hWpeNeWte), hGuardMem]

private theorem tritonEmbBwdAllEvents_eq (T_seq C BLOCK N : Nat) (s : BlockState) (hT : 0 < T_seq) :
    tritonEmbBwdAllEvents T_seq C BLOCK N s =
      some ((List.finRange N).flatMap fun n : Fin N =>
        Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWte"⟩ ⟨"dOut"⟩
          (fun j => Int.toNat (s.readMemValue .int ⟨"Idx"⟩ n.val * C + j)) n.val C BLOCK s ++
        Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWpe"⟩ ⟨"dOut"⟩
          (fun j => n.val % T_seq * C + j) n.val C BLOCK s) := by
  have hgen : ∀ (l : List (Fin N)) (acc : Triton.Trace),
      l.foldlM (fun acc (n : Fin N) => do
        let (ev, _) ← Kernel.AtomicTraceStatefulList ⟨[n.val], 0⟩
          (Embedding.bwd ⟨"Idx"⟩ ⟨"dOut"⟩ ⟨"dWte"⟩ ⟨"dWpe"⟩ T_seq C BLOCK).body (setPid0 s n.val)
        pure (acc ++ ev)) acc =
      some (acc ++ l.flatMap fun n : Fin N =>
        Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWte"⟩ ⟨"dOut"⟩
          (fun j => Int.toNat (s.readMemValue .int ⟨"Idx"⟩ n.val * C + j)) n.val C BLOCK s ++
        Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWpe"⟩ ⟨"dOut"⟩
          (fun j => n.val % T_seq * C + j) n.val C BLOCK s) := by
    intro l
    induction l with
    | nil => intro acc; simp
    | cons n rest ih =>
      intro acc
      obtain ⟨F, hF⟩ := Embedding.backward_trace ⟨"Idx"⟩ ⟨"dOut"⟩ ⟨"dWte"⟩ ⟨"dWpe"⟩ T_seq C BLOCK ⟨[n.val], 0⟩ (setPid0 s n.val) hT
      have hpid : (setPid0 s n.val).pids 0 = n.val := by simp [setPid0]
      have hidx : (setPid0 s n.val).readMemValue .int ⟨"Idx"⟩ n.val = s.readMemValue .int ⟨"Idx"⟩ n.val := rfl
      have hrowEq1 : Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWte"⟩ ⟨"dOut"⟩
          (fun j => Int.toNat ((setPid0 s n.val).readMemValue .int ⟨"Idx"⟩ ((setPid0 s n.val).pids 0) * C + j))
          ((setPid0 s n.val).pids 0) C BLOCK (setPid0 s n.val) =
          Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWte"⟩ ⟨"dOut"⟩
          (fun j => Int.toNat (s.readMemValue .int ⟨"Idx"⟩ n.val * C + j)) n.val C BLOCK s := by
        unfold Embedding.rowEvents
        simp [setPid0, BlockState.readMem, BlockState.readMemValue, BlockState.readMemTyped]
      have hrowEq2 : Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWpe"⟩ ⟨"dOut"⟩
          (fun j => (setPid0 s n.val).pids 0 % T_seq * C + j)
          ((setPid0 s n.val).pids 0) C BLOCK (setPid0 s n.val) =
          Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWpe"⟩ ⟨"dOut"⟩
          (fun j => n.val % T_seq * C + j) n.val C BLOCK s := by
        unfold Embedding.rowEvents
        simp [setPid0, BlockState.readMem]
      rw [hrowEq1, hrowEq2] at hF
      change Kernel.AtomicTraceStatefulList ⟨[n.val], 0⟩
        (Embedding.bwd ⟨"Idx"⟩ ⟨"dOut"⟩ ⟨"dWte"⟩ ⟨"dWpe"⟩ T_seq C BLOCK).body (setPid0 s n.val) = _ at hF
      rw [List.foldlM_cons]
      have hStep : (do
          let (ev, _) ← Kernel.AtomicTraceStatefulList ⟨[n.val], 0⟩
            (Embedding.bwd ⟨"Idx"⟩ ⟨"dOut"⟩ ⟨"dWte"⟩ ⟨"dWpe"⟩ T_seq C BLOCK).body (setPid0 s n.val)
          pure (acc ++ ev)) =
          some (acc ++ (Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWte"⟩ ⟨"dOut"⟩
              (fun j => Int.toNat (s.readMemValue .int ⟨"Idx"⟩ n.val * C + j)) n.val C BLOCK s ++
            Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWpe"⟩ ⟨"dOut"⟩
              (fun j => n.val % T_seq * C + j) n.val C BLOCK s)) := by
        simp only [hF, bind, Option.bind, pure]
      rw [hStep]
      change List.foldlM _ _ rest = _
      rw [ih, List.flatMap_cons, List.append_assoc]
  unfold tritonEmbBwdAllEvents
  simpa using hgen (List.finRange N) []

/-- Triton whole-grid embedding backward projection (`Projection tritonEmbeddingBwdFrontend`). -/
def tritonEmbeddingBwdProjection : Projection tritonEmbeddingBwdFrontend where
  lower p :=
    if 0 < p.T_seq ∧ 0 < p.N ∧ 0 < p.C ∧ p.C ≤ p.BLOCK then
      some (embBwdAlg p.N p.T_seq p.V p.C)
    else none
  ports := by
    intro p k hlow
    by_cases hok : 0 < p.T_seq ∧ 0 < p.N ∧ 0 < p.C ∧ p.C ≤ p.BLOCK
    · simp only [hok, and_self, ↓reduceIte, Option.some.injEq] at hlow
      subst hlow; exact ⟨rfl, rfl⟩
    · simp only [hok, ↓reduceIte] at hlow; cases hlow
  adequate := by
    intro p k hlow R s
    by_cases hok : 0 < p.T_seq ∧ 0 < p.N ∧ 0 < p.C ∧ p.C ≤ p.BLOCK
    · simp only [hok, and_self, ↓reduceIte, Option.some.injEq] at hlow
      subst hlow
      rcases hok with ⟨hT0, hN0, hC0, hCB⟩
      by_cases hRange : Spec.IdsInRange p.V (fun n : Fin p.N => s.readMemValue .int ⟨"Idx"⟩ n.val)
      · obtain ⟨F1, hExec1, hFWte, hFWpe, hFFrame, hFWteOob, hFWpeOob⟩ :=
          embBwdAlg_execR_ok (C := p.C) R hT0 s hRange
        have hEv := tritonEmbBwdAllEvents_eq p.T_seq p.C p.BLOCK p.N s hT0
        let tr : Triton.Trace := (List.finRange p.N).flatMap fun n : Fin p.N =>
          Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWte"⟩ ⟨"dOut"⟩
            (fun j => Int.toNat (s.readMemValue .int ⟨"Idx"⟩ n.val * p.C + j)) n.val p.C p.BLOCK s ++
          Embedding.rowEvents ⟨[n.val], 0⟩ ⟨"dWpe"⟩ ⟨"dOut"⟩
            (fun j => n.val % p.T_seq * p.C + j) n.val p.C p.BLOCK s
        have hSrc : tritonEmbeddingBwdFrontend.run p R s =
            some (applyTritonEmbBwdTrace p.T_seq p.V p.C tr s) := by
          dsimp only [tritonEmbeddingBwdFrontend, tr]
          simp only [hT0, hN0, hC0, hCB, hRange, and_self, ↓reduceIte, hEv]
        rw [hExec1, hSrc]
        simp only [Option.map_some, Option.some.injEq]
        have hWteNeWpe : (⟨"dWte"⟩ : RegionName) ≠ ⟨"dWpe"⟩ := by decide
        have hWpeNeWte : (⟨"dWpe"⟩ : RegionName) ≠ ⟨"dWte"⟩ := by decide
        funext r o
        unfold applyTritonEmbBwdTrace
        by_cases h1 : r = ⟨"dWte"⟩ ∧ o < p.V * p.C
        · rcases h1 with ⟨rfl, ho⟩
          simp only [ho, and_self, ↓reduceIte]
          have hv : o / p.C < p.V := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
          have hc : o % p.C < p.C := Nat.mod_lt o hC0
          have hoEq : o = (o / p.C) * p.C + (o % p.C) := by
            rw [Nat.mul_comm]; exact (Nat.div_add_mod o p.C).symm
          have hL := hFWte ⟨o / p.C, hv⟩ ⟨o % p.C, hc⟩
          rw [← hoEq] at hL; rw [hL]
          congr 1
          have hSum : tr.atomicAddRealSum (⟨"dWte"⟩, o) =
              Spec.wteGrad (Spec.ids (fun n : Fin p.N => s.readMemValue .int ⟨"Idx"⟩ n.val) hRange)
                (fun n c' => s.readMem ⟨"dOut"⟩ (n.val * p.C + c'.val)) ⟨o / p.C, hv⟩ ⟨o % p.C, hc⟩ := by
            dsimp only [tr]
            rw [Embedding.SumLemmas.atomicAddRealSum_flatMap, ← Fin.sum_univ_def]
            unfold Spec.wteGrad
            rw [Finset.sum_filter]
            refine Finset.sum_congr rfl fun n _ => ?_
            rw [Embedding.SumLemmas.atomicAddRealSum_append, Embedding.rowEvents_sum, Embedding.rowEvents_sum,
              Embedding.region_sum_zero _ _ hWpeNeWte, add_zero]
            have hto : ∀ j : Nat, Int.toNat (s.readMemValue .int ⟨"Idx"⟩ n.val * p.C + j) =
                (Spec.ids (fun m : Fin p.N => s.readMemValue .int ⟨"Idx"⟩ m.val) hRange n).val * p.C + j := by
              intro j
              simpa [Spec.ids] using Embedding.toNat_row (s.readMemValue .int ⟨"Idx"⟩ n.val) (hRange n).1 p.C j
            simp only [hto]
            conv_lhs => rw [hoEq]
            rw [Embedding.row_sum ⟨"dWte"⟩ _ (o / p.C) (o % p.C) p.C p.BLOCK hc hCB]
            simp [Fin.ext_iff]
          rw [hSum, Spec.wteGradTied, ← hoEq]
        · by_cases h2 : r = ⟨"dWpe"⟩ ∧ o < p.T_seq * p.C
          · rcases h2 with ⟨rfl, ho⟩
            simp only [h1, ↓reduceIte, ho, and_self]
            have ht : o / p.C < p.T_seq := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
            have hc : o % p.C < p.C := Nat.mod_lt o hC0
            have hoEq : o = (o / p.C) * p.C + (o % p.C) := by
              rw [Nat.mul_comm]; exact (Nat.div_add_mod o p.C).symm
            have hL := hFWpe ⟨o / p.C, ht⟩ ⟨o % p.C, hc⟩
            rw [← hoEq] at hL; rw [hL]
            congr 1
            have hSum : tr.atomicAddRealSum (⟨"dWpe"⟩, o) =
                Spec.wpeGrad (fun (n : Fin p.N) c' => s.readMem ⟨"dOut"⟩ (n.val * p.C + c'.val)) ⟨o / p.C, ht⟩ ⟨o % p.C, hc⟩ := by
              dsimp only [tr]
              rw [Embedding.SumLemmas.atomicAddRealSum_flatMap, ← Fin.sum_univ_def]
              unfold Spec.wpeGrad
              rw [Finset.sum_filter]
              refine Finset.sum_congr rfl fun n _ => ?_
              rw [Embedding.SumLemmas.atomicAddRealSum_append, Embedding.rowEvents_sum, Embedding.rowEvents_sum,
                Embedding.region_sum_zero _ _ hWteNeWpe, zero_add]
              conv_lhs => rw [hoEq]
              rw [Embedding.row_sum ⟨"dWpe"⟩ _ (o / p.C) (o % p.C) p.C p.BLOCK hc hCB]
            rw [hSum]
          · simp only [h1, h2, ↓reduceIte]
            by_cases hr1 : r = ⟨"dWte"⟩
            · subst hr1
              have ho : p.V * p.C ≤ o := Nat.le_of_not_lt (fun hlt => h1 ⟨rfl, hlt⟩)
              exact hFWteOob o ho
            · by_cases hr2 : r = ⟨"dWpe"⟩
              · subst hr2
                have ho : p.T_seq * p.C ≤ o := Nat.le_of_not_lt (fun hlt => h2 ⟨rfl, hlt⟩)
                exact hFWpeOob o ho
              · exact hFFrame r o hr1 hr2
      · have hGuardFail : stepStmtR R (guardIntRangeStmt ⟨"Idx"⟩ p.N p.V) s = none :=
          stepStmtR_guardIntRange_fail R ⟨"Idx"⟩ p.N p.V s hRange
        have hExecAlg : execR R (embBwdAlg p.N p.T_seq p.V p.C) s = none := by
          unfold execR embBwdAlg
          simp only [stepStmtsR, hGuardFail, bind, Option.bind]
        have hSrc : tritonEmbeddingBwdFrontend.run p R s = none := by
          dsimp only [tritonEmbeddingBwdFrontend]
          simp [hRange]
        rw [hExecAlg, hSrc]
    · simp only [hok, ↓reduceIte] at hlow
      cases hlow

/-! ### TileLang embedding backward frontend (AST-driven via `Expr.step` + `evalAtomicAddStmt`) -/

/-- Parse `(N, T_seq, V, C)` and device body structurally from a TileLang embedding backward
`.factory` `Program`. -/
def parseEmbBwdProgram (p : Program) : Option (Nat × Nat × Nat × Nat × List Statement) :=
  if p.mode == .tileLang && p.fastMath == some Bool.false && p.accepted then
    match p.definition with
    | .factory _ []
        ⟨`main,
          [ .tensor `Idx (.list [.integer N]) (.ident `T.int64)
          , .tensor `dOut (.list [.integer N', .integer C]) (.ident `T.float32)
          , .tensor `dWte (.list [.integer V, .integer C']) (.ident `T.float32)
          , .tensor `dWpe (.list [.integer T_seq, .integer C'']) (.ident `T.float32) ],
          [ .kernel [.pos (.integer N''), .pos (.integer C'''), .keyword `threads (.integer 1)] [`n, `c] body ]⟩
        `main =>
      if N == N' && N == N'' && C == C' && C == C'' && C == C''' &&
          0 < T_seq && T_seq < 2 ^ 31 && 0 < N && N ≤ 2 ^ 31 && 0 < C && C ≤ 2 ^ 31 && V ≤ 2 ^ 63 then
        some (N, T_seq, V, C, body)
      else none
    | _ => none
  else none

theorem parseEmbBwdProgram_backwardKernel {N T_seq V C : Nat}
    (hT0 : 0 < T_seq) (hT31 : T_seq < 2 ^ 31)
    (hN0 : 0 < N) (hN31 : N ≤ 2 ^ 31)
    (hC0 : 0 < C) (hC31 : C ≤ 2 ^ 31) (hV : V ≤ 2 ^ 63) :
    parseEmbBwdProgram (Embedding.Tile.backwardKernel N T_seq V C) =
      some (N, T_seq, V, C, Embedding.Tile.backwardBody T_seq) := by
  unfold parseEmbBwdProgram
  rw [Embedding.Tile.backwardKernel_fastMath, Embedding.Tile.backwardKernel_accepted]
  have hm : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  dsimp only [Embedding.Tile.backwardKernel, Embedding.Tile.backwardTemplate]
  simp only [hm, beq_self_eq_true, decide_eq_true hT0, decide_eq_true hT31, decide_eq_true hN0,
    decide_eq_true hN31, decide_eq_true hC0, decide_eq_true hC31, decide_eq_true hV,
    Bool.and_self, ↓reduceIte]

/-- Initialize rank-0 `DistState` from `BlockState` for TileLang embedding backward. -/
def embBwdDistInit (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space = .global 0 ∧ a.region = ⟨(`Idx).toString⟩ then
        let z := s.readMemValue .int ⟨"Idx"⟩ a.offset
        if -(2 ^ 63 : Int) ≤ z ∧ z < 2 ^ 63 then .of .int z else .of .bool Bool.false
      else if a.space = .global 0 ∧ a.region = ⟨(`dOut).toString⟩ then
        .of .fp32 (some (s.readMem ⟨"dOut"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`dWte).toString⟩ then
        .of .fp32 (some (s.readMem ⟨"dWte"⟩ a.offset))
      else if a.space = .global 0 ∧ a.region = ⟨(`dWpe).toString⟩ then
        .of .fp32 (some (s.readMem ⟨"dWpe"⟩ a.offset))
      else .of .fp32 (some 0) }

theorem embBwdDistInit_idx (s : BlockState) (n : Nat)
    (hfit : -(2 ^ 63 : Int) ≤ s.readMemValue .int ⟨"Idx"⟩ n ∧ s.readMemValue .int ⟨"Idx"⟩ n < 2 ^ 63) :
    (embBwdDistInit s).cell (Embedding.Tile.addr `Idx n) = .of .int (s.readMemValue .int ⟨"Idx"⟩ n) := by
  simp only [embBwdDistInit, Embedding.Tile.addr, and_self, ↓reduceIte, hfit]

theorem embBwdDistInit_dout (s : BlockState) (off : Nat) :
    (embBwdDistInit s).cell (Embedding.Tile.addr `dOut off) = .of .fp32 (some (s.readMem ⟨"dOut"⟩ off)) := by
  have h1 : (`dOut).toString ≠ (`Idx).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  simp [embBwdDistInit, Embedding.Tile.addr, h1]

theorem embBwdDistInit_dwte (s : BlockState) (off : Nat) :
    (embBwdDistInit s).cell (Embedding.Tile.addr `dWte off) = .of .fp32 (some (s.readMem ⟨"dWte"⟩ off)) := by
  have h1 : (`dWte).toString ≠ (`Idx).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  have h2 : (`dWte).toString ≠ (`dOut).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  simp [embBwdDistInit, Embedding.Tile.addr, h1, h2]

theorem embBwdDistInit_dwpe (s : BlockState) (off : Nat) :
    (embBwdDistInit s).cell (Embedding.Tile.addr `dWpe off) = .of .fp32 (some (s.readMem ⟨"dWpe"⟩ off)) := by
  have h1 : (`dWpe).toString ≠ (`Idx).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  have h2 : (`dWpe).toString ≠ (`dOut).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  have h3 : (`dWpe).toString ≠ (`dWte).toString := simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
  simp [embBwdDistInit, Embedding.Tile.addr, h1, h2, h3]

/-- Split a TileLang backward CTA body into scalar prefix and trailing `.invoke` statements. -/
def splitPrefixAtomics : List Statement → List Statement × List Statement
  | [] => ([], [])
  | s :: rest =>
    match s with
    | .invoke _ _ => ([], s :: rest)
    | _ =>
      let (pre, ats) := splitPrefixAtomics rest
      (s :: pre, ats)

/-- Apply one emitted A5.6 `atomicRMW .add` `Emission` directly to `DistState`. -/
def applyEmissionToDist (em : Emission) (σ : DistState) : Except String DistState :=
  match em.event, em.data with
  | .access .update a _, .update f => .ok (σ.putCell a (f (σ.cell a)))
  | _, _ => .error "expected atomic update emission"

/-- AST-driven single-CTA execution of a TileLang embedding backward body: runs scalar prefix
via `Expr.step`, requires non-empty trailing atomic statements, elaborates each via landed
`Embedding.Tile.evalAtomicAddStmt` (A3.6 `Statement.tileOp` + A5.6 `atomicRMW .add`), and
applies each emitted update to `DistState`. -/
def execTileLangEmbBwdCta (R : RoundingModel) (N T_seq V C : Nat) (body : List Statement)
    (n : Fin N) (c : Fin C) (σ : DistState) : Except String DistState := do
  let (pre, ats) := splitPrefixAtomics body
  if ats.isEmpty then throw "expected T.atomic_add statements"
  let f ← pre.foldlM Expr.step (Embedding.Tile.bwdInitFrame R N T_seq V C n.val c.val σ)
  let ems ← ats.mapM (Embedding.Tile.evalAtomicAddStmt (Embedding.Tile.ctaAgent n.val c.val) f)
  ems.foldlM (fun acc em => applyEmissionToDist em acc) σ

/-- AST-driven whole-grid execution over a CTA schedule `order : List (Fin N × Fin C)`. -/
def runTileLangEmbBwdGrid (R : RoundingModel) (N T_seq V C : Nat) (body : List Statement) :
    List (Fin N × Fin C) → DistState → Except String DistState
  | [], σ => .ok σ
  | (n, c) :: rest, σ => do
      let σ' ← execTileLangEmbBwdCta R N T_seq V C body n c σ
      runTileLangEmbBwdGrid R N T_seq V C body rest σ'

/-- Project `dWte[0..V*C)` and `dWpe[0..T_seq*C)` back from `DistState` to `BlockState`. -/
def projectEmbBwdOut (T_seq V C : Nat) (s : BlockState) (σ : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"dWte"⟩ ∧ o < V * C then
        MemCell.of .real (readFloat .fp32 (σ.cell (Embedding.Tile.addr `dWte o)))
      else if r = ⟨"dWpe"⟩ ∧ o < T_seq * C then
        MemCell.of .real (readFloat .fp32 (σ.cell (Embedding.Tile.addr `dWpe o)))
      else s.mem r o }

/-- TileLang embedding backward `FrontendSemantics`: 100% AST-driven (`Expr.step` +
`evalAtomicAddStmt` + `atomicRMW .add`), ZERO tag dispatch. -/
def tilelangEmbeddingBwdFrontend : FrontendSemantics Program where
  inputs _ := [⟨"Idx"⟩, ⟨"dOut"⟩, ⟨"dWte"⟩, ⟨"dWpe"⟩]
  outputs _ := [⟨"dWte"⟩, ⟨"dWpe"⟩]
  run p R s :=
    match parseEmbBwdProgram p with
    | some (N, T_seq, V, C, body) =>
      if Spec.IdsInRange V (fun n : Fin N => s.readMemValue .int ⟨"Idx"⟩ n.val) then
        match runTileLangEmbBwdGrid R N T_seq V C body (canonicalGridOrder N C) (embBwdDistInit s) with
        | .ok σ' => some (projectEmbBwdOut T_seq V C s σ')
        | .error _ => none
      else none
    | none => none

private theorem execTileLangEmbBwdCta_backwardBody (R : RoundingModel) {N T_seq V C : Nat}
    (hT0 : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    (σ : DistState) (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) (n : Fin N) (c : Fin C)
    (hIdx : σ.cell (Embedding.Tile.addr `Idx n.val) = .of .int (raw n))
    (hDout : σ.cell (Embedding.Tile.addr `dOut (n.val * C + c.val)) = .of .fp32 (some (dout n c))) :
    execTileLangEmbBwdCta R N T_seq V C (Embedding.Tile.backwardBody T_seq) n c σ =
      .ok ((σ.putCell (Embedding.Tile.addr `dWte ((Spec.ids raw hRange n).val * C + c.val))
              (AtomicKind.add.apply (.of .fp32 (some (dout n c)))
                (σ.cell (Embedding.Tile.addr `dWte ((Spec.ids raw hRange n).val * C + c.val))))).putCell
            (Embedding.Tile.addr `dWpe ((n.val % T_seq) * C + c.val))
            (AtomicKind.add.apply (.of .fp32 (some (dout n c)))
              (σ.cell (Embedding.Tile.addr `dWpe ((n.val % T_seq) * C + c.val))))) := by
  have hEm := Embedding.Tile.backward_cta_emissions R hT0 hT31 hV σ raw hRange dout n c hIdx hDout
  have hsplit : splitPrefixAtomics (Embedding.Tile.backwardBody T_seq) =
      (Embedding.Tile.backwardPrefix T_seq, [Embedding.Tile.wteAtomicStmt, Embedding.Tile.wpeAtomicStmt]) := rfl
  unfold execTileLangEmbBwdCta
  rw [hsplit]
  simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, bind, Except.bind]
  have hEm0 := hEm.1
  have hEm1 := hEm.2
  unfold Embedding.Tile.evalBackwardEmission at hEm0 hEm1
  cases hpre : (Embedding.Tile.backwardPrefix T_seq).foldlM Expr.step
      (Embedding.Tile.bwdInitFrame R N T_seq V C n.val c.val σ) with
  | error e =>
    rw [hpre] at hEm0
    simp only [bind, Except.bind] at hEm0
    cases hEm0
  | ok f =>
    rw [hpre] at hEm0 hEm1
    simp only [bind, Except.bind] at hEm0 hEm1
    simp only [List.mapM_cons, List.mapM_nil, hEm0, hEm1, bind, Except.bind, pure, Except.pure,
      List.foldlM_cons, List.foldlM_nil]
    have hne : Embedding.Tile.addr `dWpe ((n.val % T_seq) * C + c.val) ≠
        Embedding.Tile.addr `dWte ((Spec.ids raw hRange n).val * C + c.val) :=
      Embedding.Tile.addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    simp [applyEmissionToDist, Embedding.Tile.wteEmission, Embedding.Tile.wpeEmission,
      DistState.putCell, Function.update_of_ne hne]

private theorem runTileLangEmbBwdGrid_spec (R : RoundingModel) {N T_seq V C : Nat}
    (hT0 : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63)
    (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) :
    ∀ (order : List (Fin N × Fin C)) (σ : DistState)
      (wteCur : Fin V → Fin C → ℝ) (wpeCur : Fin T_seq → Fin C → ℝ),
      (∀ n : Fin N, σ.cell (Embedding.Tile.addr `Idx n.val) = .of .int (raw n)) →
      (∀ (n : Fin N) (c : Fin C), σ.cell (Embedding.Tile.addr `dOut (n.val * C + c.val)) = .of .fp32 (some (dout n c))) →
      (∀ (v : Fin V) (c : Fin C), σ.cell (Embedding.Tile.addr `dWte (v.val * C + c.val)) = .of .fp32 (some (wteCur v c))) →
      (∀ (t : Fin T_seq) (c : Fin C), σ.cell (Embedding.Tile.addr `dWpe (t.val * C + c.val)) = .of .fp32 (some (wpeCur t c))) →
      ∃ σFinal, runTileLangEmbBwdGrid R N T_seq V C (Embedding.Tile.backwardBody T_seq) order σ = .ok σFinal ∧
        (∀ (v : Fin V) (c : Fin C), σFinal.cell (Embedding.Tile.addr `dWte (v.val * C + c.val)) =
          .of .fp32 (some (wteCur v c + (order.map fun p => if Spec.ids raw hRange p.1 = v ∧ p.2 = c then dout p.1 p.2 else 0).sum))) ∧
        (∀ (t : Fin T_seq) (c : Fin C), σFinal.cell (Embedding.Tile.addr `dWpe (t.val * C + c.val)) =
          .of .fp32 (some (wpeCur t c + (order.map fun p => if p.1.val % T_seq = t.val ∧ p.2 = c then dout p.1 p.2 else 0).sum))) := by
  intro order
  induction order with
  | nil =>
    intro σ wteCur wpeCur _ _ hWte hWpe
    exact ⟨σ, rfl, fun v c => by simpa using hWte v c, fun t c => by simpa using hWpe t c⟩
  | cons q rest ih =>
    intro σ wteCur wpeCur hIdx hDout hWte hWpe
    rcases q with ⟨n0, c0⟩
    have hStep := execTileLangEmbBwdCta_backwardBody R hT0 hT31 hV σ raw hRange dout n0 c0 (hIdx n0) (hDout n0 c0)
    let v0 : Fin V := Spec.ids raw hRange n0
    let t0 : Fin T_seq := ⟨n0.val % T_seq, Nat.mod_lt _ hT0⟩
    let σ1 := (σ.putCell (Embedding.Tile.addr `dWte (v0.val * C + c0.val))
        (AtomicKind.add.apply (.of .fp32 (some (dout n0 c0)))
          (σ.cell (Embedding.Tile.addr `dWte (v0.val * C + c0.val))))).putCell
      (Embedding.Tile.addr `dWpe (t0.val * C + c0.val))
      (AtomicKind.add.apply (.of .fp32 (some (dout n0 c0)))
        (σ.cell (Embedding.Tile.addr `dWpe (t0.val * C + c0.val))))
    let wte1 : Fin V → Fin C → ℝ := fun v c => wteCur v c + if v0 = v ∧ c0 = c then dout n0 c0 else 0
    let wpe1 : Fin T_seq → Fin C → ℝ := fun t c => wpeCur t c + if n0.val % T_seq = t.val ∧ c0 = c then dout n0 c0 else 0
    have hWteNeWpe : ∀ i j, Embedding.Tile.addr `dWte i ≠ Embedding.Tile.addr `dWpe j := fun _ _ =>
      Embedding.Tile.addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    have hIdxNeWte : ∀ i j, Embedding.Tile.addr `Idx i ≠ Embedding.Tile.addr `dWte j := fun _ _ =>
      Embedding.Tile.addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    have hIdxNeWpe : ∀ i j, Embedding.Tile.addr `Idx i ≠ Embedding.Tile.addr `dWpe j := fun _ _ =>
      Embedding.Tile.addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    have hDoutNeWte : ∀ i j, Embedding.Tile.addr `dOut i ≠ Embedding.Tile.addr `dWte j := fun _ _ =>
      Embedding.Tile.addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    have hDoutNeWpe : ∀ i j, Embedding.Tile.addr `dOut i ≠ Embedding.Tile.addr `dWpe j := fun _ _ =>
      Embedding.Tile.addr_ne_of_simple (by decide) (by decide) (by decide) (by decide)
    obtain ⟨σFinal, hRest, hFWte, hFWpe⟩ := ih σ1 wte1 wpe1
      (fun n => by simp [σ1, DistState.putCell, hIdxNeWpe, hIdxNeWte, hIdx n])
      (fun n c => by simp [σ1, DistState.putCell, hDoutNeWpe, hDoutNeWte, hDout n c])
      (fun v c => by
        rw [DistState.cell_putCell_ne _ (hWteNeWpe _ _) _]
        by_cases hhit : v0 = v ∧ c0 = c
        · rcases hhit with ⟨rfl, rfl⟩
          rw [DistState.cell_putCell, hWte v0 c0, Embedding.Tile.atomicAdd_fp32_apply]
          simp [wte1]
        · have hne : Embedding.Tile.addr `dWte (v.val * C + c.val) ≠ Embedding.Tile.addr `dWte (v0.val * C + c0.val) := by
            intro heq
            have hrc := Embedding.row_eq c.isLt c0.isLt (congrArg Addr.offset heq)
            exact hhit ⟨Fin.ext hrc.1.symm, Fin.ext hrc.2.symm⟩
          rw [DistState.cell_putCell_ne _ hne _, hWte v c]
          simp [wte1, hhit])
      (fun t c => by
        by_cases hhit : n0.val % T_seq = t.val ∧ c0 = c
        · rcases hhit with ⟨ht, rfl⟩
          have hteq : t0 = t := Fin.ext ht
          subst hteq
          rw [DistState.cell_putCell, hWpe t0 c0, Embedding.Tile.atomicAdd_fp32_apply]
          simp [wpe1, t0]
        · have hne : Embedding.Tile.addr `dWpe (t.val * C + c.val) ≠ Embedding.Tile.addr `dWpe (t0.val * C + c0.val) := by
            intro heq
            have hrc := Embedding.row_eq c.isLt c0.isLt (congrArg Addr.offset heq)
            exact hhit ⟨hrc.1.symm, Fin.ext hrc.2.symm⟩
          rw [DistState.cell_putCell_ne _ hne _, DistState.cell_putCell_ne _ (hWteNeWpe _ _).symm _, hWpe t c]
          simp [wpe1, hhit])
    refine ⟨σFinal, ?_, ?_, ?_⟩
    · simp only [runTileLangEmbBwdGrid, hStep, bind, Except.bind]
      exact hRest
    · intro v c
      rw [hFWte v c]
      simp only [wte1, v0, List.map_cons, List.sum_cons, add_assoc]
    · intro t c
      rw [hFWpe t c]
      simp only [wpe1, List.map_cons, List.sum_cons, add_assoc]

private theorem list_sum_flatMap {α : Type*} (l : List α) (f : α → List ℝ) :
    (l.flatMap f).sum = (l.map fun x => (f x).sum).sum := by
  induction l with
  | nil => simp
  | cons x rest ih => simp [List.flatMap_cons, List.sum_append, ih]

private theorem canonicalGridOrder_sum_wte {N V C : Nat} (raw : Fin N → ℤ) (hRange : Spec.IdsInRange V raw)
    (dout : Fin N → Fin C → ℝ) (v : Fin V) (c : Fin C) :
    ((canonicalGridOrder N C).map fun p => if Spec.ids raw hRange p.1 = v ∧ p.2 = c then dout p.1 p.2 else 0).sum =
      Spec.wteGrad (Spec.ids raw hRange) dout v c := by
  unfold canonicalGridOrder Spec.wteGrad
  rw [List.map_flatMap, list_sum_flatMap, ← Fin.sum_univ_def, Finset.sum_filter]
  refine Finset.sum_congr rfl fun n _ => ?_
  rw [List.map_map, ← Fin.sum_univ_def]
  simp only [Function.comp]
  rw [Finset.sum_eq_single c]
  · simp
  · intro c' _ hne; simp [hne]
  · simp

private theorem canonicalGridOrder_sum_wpe {N T_seq C : Nat}
    (dout : Fin N → Fin C → ℝ) (t : Fin T_seq) (c : Fin C) :
    ((canonicalGridOrder N C).map fun p => if p.1.val % T_seq = t.val ∧ p.2 = c then dout p.1 p.2 else 0).sum =
      Spec.wpeGrad dout t c := by
  unfold canonicalGridOrder Spec.wpeGrad
  rw [List.map_flatMap, list_sum_flatMap, ← Fin.sum_univ_def, Finset.sum_filter]
  refine Finset.sum_congr rfl fun n _ => ?_
  rw [List.map_map, ← Fin.sum_univ_def]
  simp only [Function.comp]
  rw [Finset.sum_eq_single c]
  · simp
  · intro c' _ hne; simp [hne]
  · simp

/-- TileLang embedding backward `Projection`: structurally recognizes `backwardKernel N T_seq V C`
and lowers to `embBwdAlg N T_seq V C`. -/
def tilelangEmbeddingBwdProjection : Projection tilelangEmbeddingBwdFrontend where
  lower p :=
    match parseEmbBwdProgram p with
    | some (N, T_seq, V, C, body) =>
      open Classical in
      if body = Embedding.Tile.backwardBody T_seq then
        some (embBwdAlg N T_seq V C)
      else none
    | none => none
  ports := by
    intro p k hlow
    cases hparse : parseEmbBwdProgram p with
    | none => simp [hparse] at hlow
    | some parsed =>
      rcases parsed with ⟨N, T_seq, V, C, body⟩
      simp only [hparse] at hlow
      split_ifs at hlow with hbody
      · cases hlow; exact ⟨rfl, rfl⟩
  adequate := by
    intro p k hlow R s
    cases hparse : parseEmbBwdProgram p with
    | none => simp [hparse] at hlow
    | some parsed =>
      rcases parsed with ⟨N, T_seq, V, C, body⟩
      simp only [hparse] at hlow
      split_ifs at hlow with hbody
      · cases hlow
        subst hbody
        have hbounds : 0 < T_seq ∧ T_seq < 2 ^ 31 ∧ 0 < N ∧ N ≤ 2 ^ 31 ∧ 0 < C ∧ C ≤ 2 ^ 31 ∧ V ≤ 2 ^ 63 := by
          unfold parseEmbBwdProgram at hparse
          split_ifs at hparse with hhead
          · cases hd : p.definition with
            | direct _ => simp [hd] at hparse
            | factory f1 l1 proc ret1 =>
              rw [hd] at hparse
              split at hparse
              · split_ifs at hparse with hc
                · cases hparse
                  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
                  exact ⟨hc.1.1.1.1.1.1.2, hc.1.1.1.1.1.2, hc.1.1.1.1.2, hc.1.1.1.2, hc.1.1.2, hc.1.2, hc.2⟩
              · cases hparse
        rcases hbounds with ⟨hT0, hT31, hN0, hN31, hC0, hC31, hV⟩
        by_cases hRange : Spec.IdsInRange V (fun n : Fin N => s.readMemValue .int ⟨"Idx"⟩ n.val)
        · obtain ⟨F1, hExec1, hFWte, hFWpe, hFFrame, hFWteOob, hFWpeOob⟩ :=
            embBwdAlg_execR_ok R hT0 s hRange
          let raw : Fin N → ℤ := fun n => s.readMemValue .int ⟨"Idx"⟩ n.val
          let dout : Fin N → Fin C → ℝ := fun n c => s.readMem ⟨"dOut"⟩ (n.val * C + c.val)
          let dLmHead : Fin V → Fin C → ℝ := fun v c => s.readMem ⟨"dWte"⟩ (v.val * C + c.val)
          let initWpe : Fin T_seq → Fin C → ℝ := fun t c => s.readMem ⟨"dWpe"⟩ (t.val * C + c.val)
          have hV63 : (V : Int) ≤ (2 ^ 63 : Int) := by exact_mod_cast hV
          obtain ⟨σFinal, hGridRun, hGridWte, hGridWpe⟩ :=
            runTileLangEmbBwdGrid_spec R hT0 hT31 hV raw hRange dout (canonicalGridOrder N C)
              (embBwdDistInit s) dLmHead initWpe
              (fun n => embBwdDistInit_idx s n.val (int64_of_range hV (hRange n).1 (hRange n).2))
              (fun n c => embBwdDistInit_dout s (n.val * C + c.val))
              (fun v c => embBwdDistInit_dwte s (v.val * C + c.val))
              (fun t c => embBwdDistInit_dwpe s (t.val * C + c.val))
          have hSrc : tilelangEmbeddingBwdFrontend.run p R s =
              some (projectEmbBwdOut T_seq V C s σFinal) := by
            dsimp only [tilelangEmbeddingBwdFrontend]
            rw [hparse]
            dsimp only
            simp only [hRange, ↓reduceIte, hGridRun]
          rw [hExec1, hSrc]
          simp only [Option.map_some, Option.some.injEq]
          funext r o
          unfold projectEmbBwdOut
          by_cases h1 : r = ⟨"dWte"⟩ ∧ o < V * C
          · rcases h1 with ⟨rfl, ho⟩
            simp only [ho, and_self, ↓reduceIte]
            have hv : o / C < V := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
            have hc : o % C < C := Nat.mod_lt o hC0
            have hoEq : o = (o / C) * C + (o % C) := by
              rw [Nat.mul_comm]; exact (Nat.div_add_mod o C).symm
            have hL := hFWte ⟨o / C, hv⟩ ⟨o % C, hc⟩
            have hR := hGridWte ⟨o / C, hv⟩ ⟨o % C, hc⟩
            rw [← hoEq] at hL hR
            rw [hL, hR, canonicalGridOrder_sum_wte]
            simp only [Spec.wteGradTied, readFloat, FloatDType.toTileDType, MemCell.readAs_of_same,
              FloatDType.toWithBot, Option.map_some, Option.getD_some, MemCell.real, dLmHead, dout, raw, ← hoEq]
          · by_cases h2 : r = ⟨"dWpe"⟩ ∧ o < T_seq * C
            · rcases h2 with ⟨rfl, ho⟩
              simp only [h1, ↓reduceIte, ho, and_self]
              have ht : o / C < T_seq := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
              have hc : o % C < C := Nat.mod_lt o hC0
              have hoEq : o = (o / C) * C + (o % C) := by
                rw [Nat.mul_comm]; exact (Nat.div_add_mod o C).symm
              have hL := hFWpe ⟨o / C, ht⟩ ⟨o % C, hc⟩
              have hR := hGridWpe ⟨o / C, ht⟩ ⟨o % C, hc⟩
              rw [← hoEq] at hL hR
              rw [hL, hR, canonicalGridOrder_sum_wpe]
              simp only [readFloat, FloatDType.toTileDType, MemCell.readAs_of_same,
                FloatDType.toWithBot, Option.map_some, Option.getD_some, MemCell.real, initWpe, dout, ← hoEq]
            · simp only [h1, h2, ↓reduceIte]
              by_cases hr1 : r = ⟨"dWte"⟩
              · subst hr1; exact hFWteOob o (Nat.le_of_not_lt (fun hlt => h1 ⟨rfl, hlt⟩))
              · by_cases hr2 : r = ⟨"dWpe"⟩
                · subst hr2; exact hFWpeOob o (Nat.le_of_not_lt (fun hlt => h2 ⟨rfl, hlt⟩))
                · exact hFFrame r o hr1 hr2
        · have hGuardFail : stepStmtR R (guardIntRangeStmt ⟨"Idx"⟩ N V) s = none :=
            stepStmtR_guardIntRange_fail R ⟨"Idx"⟩ N V s hRange
          have hExecAlg : execR R (embBwdAlg N T_seq V C) s = none := by
            unfold execR embBwdAlg
            simp only [stepStmtsR, hGuardFail, Option.bind]
          have hSrc : tilelangEmbeddingBwdFrontend.run p R s = none := by
            dsimp only [tilelangEmbeddingBwdFrontend]
            rw [hparse]
            dsimp only
            simp [hRange]
          rw [hExecAlg, hSrc]

/-- **Headline Theorem 1c (Embedding Backward, Frozen V2.1 `CrossFrontendEquiv`):**
Landed Triton `Embedding.backwardKernel` (`#199`) and landed TileLang
`Embedding.Tile.backwardKernel` (`#200`) are cross-frontend equivalent (`original ≡[.triv] candidate`)
through the shared base — handling arbitrary repeated token IDs, position wrap-around `n % T_seq`,
and tied weights (`dWte` initialized to `dLmHead` → `Spec.wteGradTied`). -/
theorem embedding_backward_crossFrontend_equiv
    {N T_seq V C BLOCK : Nat}
    (hT0 : 0 < T_seq) (hT31 : T_seq < 2 ^ 31)
    (hN0 : 0 < N) (hN31 : N ≤ 2 ^ 31)
    (hC0 : 0 < C) (hC31 : C ≤ 2 ^ 31)
    (hCB : C ≤ BLOCK) (hV : V ≤ 2 ^ 63)
    (s : BlockState)
    (hRange : Spec.IdsInRange V (fun n : Fin N => s.readMemValue .int ⟨"Idx"⟩ n.val)) :
    CrossFrontendEquiv tritonEmbeddingBwdProjection tilelangEmbeddingBwdProjection
      ⟨N, T_seq, V, C, BLOCK⟩ (Embedding.Tile.backwardKernel N T_seq V C) .triv s := by
  have hL : tritonEmbeddingBwdProjection.lower ⟨N, T_seq, V, C, BLOCK⟩ =
      some (embBwdAlg N T_seq V C) := by
    change (if 0 < T_seq ∧ 0 < N ∧ 0 < C ∧ C ≤ BLOCK then some (embBwdAlg N T_seq V C) else none) = _
    simp [hT0, hN0, hC0, hCB]
  have hR : tilelangEmbeddingBwdProjection.lower (Embedding.Tile.backwardKernel N T_seq V C) =
      some (embBwdAlg N T_seq V C) := by
    change (match parseEmbBwdProgram (Embedding.Tile.backwardKernel N T_seq V C) with
      | some (N', T', V', C', body) =>
        open Classical in
        if body = Embedding.Tile.backwardBody T' then some (embBwdAlg N' T' V' C') else none
      | none => none) = _
    rw [parseEmbBwdProgram_backwardKernel hT0 hT31 hN0 hN31 hC0 hC31 hV]
    simp
  obtain ⟨F, hExec, _, _, _, _, _⟩ := embBwdAlg_execR_ok .triv hT0 s hRange
  exact crossFrontendEquiv_of_execR_agree tritonEmbeddingBwdProjection tilelangEmbeddingBwdProjection
    ⟨N, T_seq, V, C, BLOCK⟩ (Embedding.Tile.backwardKernel N T_seq V C) .triv s
    hL hR rfl rfl hExec hExec (fun _ _ => rfl)

/-- **Headline Theorem 1d (Schedule-Independent Embedding Backward Equivalence):**
Directly bridges signed Triton `Embedding.backward_correct` (over EVERY permutation
`sched.Perm (allEvents runs)`) with TileLang `Embedding.Tile.backward_correct` (over EVERY
complete concurrent S3 interleaving `Run (backwardLaunch ...) ...` + `Complete`): both
converge to the exact same `Spec.wteGradTied` and `Spec.wpeGrad` on every `(v, c)` and `(t, c)`. -/
theorem embedding_backward_schedule_equiv
    {N T_seq V C BLOCK : Nat}
    (hT0 : 0 < T_seq) (hT31 : T_seq < 2 ^ 31) (hV : V ≤ 2 ^ 63) (hCB : C ≤ BLOCK)
    (s : BlockState)
    (hRange : Spec.IdsInRange V (fun n : Fin N => s.readMemValue .int ⟨"Idx"⟩ n.val))
    (hZeroWpe : ∀ (t : Fin T_seq) (c : Fin C), s.readMem ⟨"dWpe"⟩ (t.val * C + c.val) = 0) :
    (∃ cs f, Run (Embedding.Tile.backwardLaunch .triv N T_seq V C)
        ((Embedding.Tile.backwardLaunch .triv N T_seq V C).initial (embBwdDistInit s)) cs f ∧
        Complete f) ∧
    ∀ (runs : (i : GridIndex (Embedding.tokenGrid N)) →
        Kernel.ProgramRun (Embedding.bwd ⟨"Idx"⟩ ⟨"dOut"⟩ ⟨"dWte"⟩ ⟨"dWpe"⟩ T_seq C BLOCK)
          (Embedding.tokenGrid N) s i)
      (sched : Triton.Trace), sched.Perm (Embedding.allEvents runs) →
      ∀ (cs : Schedule) (f : Config Nat),
        Run (Embedding.Tile.backwardLaunch .triv N T_seq V C)
          ((Embedding.Tile.backwardLaunch .triv N T_seq V C).initial (embBwdDistInit s)) cs f →
        Complete f →
        (∀ (v : Fin V) (c : Fin C),
          some (s.readMem ⟨"dWte"⟩ (v.val * C + c.val) + Triton.Trace.atomicAddRealSum sched (⟨"dWte"⟩, v.val * C + c.val)) =
            readFloat .fp32 (f.mem.cell (Embedding.Tile.addr `dWte (v.val * C + c.val)))) ∧
        (∀ (t : Fin T_seq) (c : Fin C),
          some (Triton.Trace.atomicAddRealSum sched (⟨"dWpe"⟩, t.val * C + c.val)) =
            readFloat .fp32 (f.mem.cell (Embedding.Tile.addr `dWpe (t.val * C + c.val)))) := by
  let raw : Fin N → ℤ := fun n => s.readMemValue .int ⟨"Idx"⟩ n.val
  let dout : Fin N → Fin C → ℝ := fun n c => s.readMem ⟨"dOut"⟩ (n.val * C + c.val)
  let dLmHead : Fin V → Fin C → ℝ := fun v c => s.readMem ⟨"dWte"⟩ (v.val * C + c.val)
  let initWpe : Fin T_seq → Fin C → ℝ := fun _ _ => 0
  have hRegs : ([⟨"Idx"⟩, ⟨"dOut"⟩, ⟨"dWte"⟩, ⟨"dWpe"⟩] : List RegionName).Nodup := by decide
  have hV63 : (V : Int) ≤ (2 ^ 63 : Int) := by exact_mod_cast hV
  have hTri := (Embedding.backward_correct (T := T_seq) ⟨"Idx"⟩ ⟨"dOut"⟩ ⟨"dWte"⟩ ⟨"dWpe"⟩ s hRegs hCB (fun _ => hT0) raw hRange
    (fun _ => rfl) dout (fun _ _ => rfl) dLmHead (fun _ _ => rfl)).2
  have hEx := Embedding.Tile.backward_run_exists .triv hT0 hT31 hV (embBwdDistInit s) raw hRange dout dLmHead initWpe
    (fun n => embBwdDistInit_idx s n.val (int64_of_range hV (hRange n).1 (hRange n).2))
    (fun n c => embBwdDistInit_dout s (n.val * C + c.val))
    (fun v c => embBwdDistInit_dwte s (v.val * C + c.val))
    (fun t c => by rw [embBwdDistInit_dwpe, hZeroWpe t c])
  refine ⟨hEx, fun runs sched hPerm cs f hRun hComp => ?_⟩
  obtain ⟨hTrWte, hTrWpe⟩ := hTri runs sched hPerm
  obtain ⟨hTlWte, hTlWpe, _⟩ := Embedding.Tile.backward_correct .triv hT0 hT31 hV (embBwdDistInit s) raw hRange dout dLmHead initWpe
    (fun n => embBwdDistInit_idx s n.val (int64_of_range hV (hRange n).1 (hRange n).2))
    (fun n c => embBwdDistInit_dout s (n.val * C + c.val))
    (fun v c => embBwdDistInit_dwte s (v.val * C + c.val))
    (fun t c => by rw [embBwdDistInit_dwpe, hZeroWpe t c]) hRun hComp
  refine ⟨fun v c => ?_, fun t c => ?_⟩
  · rw [hTrWte v c, hTlWte v c]; rfl
  · rw [hTrWpe t c, hTlWpe t c]; simp [initWpe]; rfl

/-! ### Discriminating Universal (`∀ P₂`) Negative Control 1b: Plain-Store Scatter Backward -/

theorem parseEmbBwdProgram_storeScatter {N T_seq V C : Nat}
    (hT0 : 0 < T_seq) (hT31 : T_seq < 2 ^ 31)
    (hN0 : 0 < N) (hN31 : N ≤ 2 ^ 31)
    (hC0 : 0 < C) (hC31 : C ≤ 2 ^ 31) (hV : V ≤ 2 ^ 63) :
    parseEmbBwdProgram (Embedding.Tile.storeScatterBackwardKernel N T_seq V C) =
      some (N, T_seq, V, C, Embedding.Tile.storeScatterBackwardBody T_seq) := by
  unfold parseEmbBwdProgram
  rw [Embedding.Tile.storeScatterBackwardKernel_fastMath, Embedding.Tile.storeScatterBackwardKernel_accepted]
  have hm : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  dsimp only [Embedding.Tile.storeScatterBackwardKernel, Embedding.Tile.storeScatterBackwardTemplate]
  simp only [hm, beq_self_eq_true, decide_eq_true hT0, decide_eq_true hT31, decide_eq_true hN0,
    decide_eq_true hN31, decide_eq_true hC0, decide_eq_true hC31, decide_eq_true hV,
    Bool.and_self, ↓reduceIte]

/-- **Discriminating Universal (`∀ P₂`) Negative Control 1b (Embedding Backward):**
Replacing `T.atomic_add` with plain global stores (`storeScatterBackwardKernel`) emits zero
atomic updates and fails AST-driven `execTileLangEmbBwdCta`, refuting frozen V2.1
`CrossFrontendEquiv` against Triton `Embedding.backwardKernel` for EVERY `Projection P₂` of
`tilelangEmbeddingBwdFrontend` on every valid `BlockState`. -/
theorem neg_embedding_backward_store_scatter_not_crossFrontend
    {N T_seq V C BLOCK : Nat}
    (hT0 : 0 < T_seq) (hT31 : T_seq < 2 ^ 31)
    (hN0 : 0 < N) (hN31 : N ≤ 2 ^ 31)
    (hC0 : 0 < C) (hC31 : C ≤ 2 ^ 31)
    (hV : V ≤ 2 ^ 63)
    (s : BlockState)
    (hRange : Spec.IdsInRange V (fun n : Fin N => s.readMemValue .int ⟨"Idx"⟩ n.val)) :
    ∀ P₂ : Projection tilelangEmbeddingBwdFrontend,
      ¬ CrossFrontendEquiv tritonEmbeddingBwdProjection P₂
          ⟨N, T_seq, V, C, BLOCK⟩ (Embedding.Tile.storeScatterBackwardKernel N T_seq V C) .triv s := by
  have hRightNone : tilelangEmbeddingBwdFrontend.run (Embedding.Tile.storeScatterBackwardKernel N T_seq V C) .triv s = none := by
    dsimp only [tilelangEmbeddingBwdFrontend]
    rw [parseEmbBwdProgram_storeScatter hT0 hT31 hN0 hN31 hC0 hC31 hV]
    dsimp only
    simp only [hRange, ↓reduceIte]
    have hNonEmpty : ∃ p rest, canonicalGridOrder N C = p :: rest := by
      have hmem : (⟨0, hN0⟩, ⟨0, hC0⟩) ∈ canonicalGridOrder N C :=
        canonicalGridOrder_covers N C ⟨0, hN0⟩ ⟨0, hC0⟩
      cases hord : canonicalGridOrder N C with
      | nil => rw [hord] at hmem; cases hmem
      | cons p rest => exact ⟨p, rest, rfl⟩
    rcases hNonEmpty with ⟨⟨n0, c0⟩, rest, hord⟩
    rw [hord]
    have hSplitEmpty : splitPrefixAtomics (Embedding.Tile.storeScatterBackwardBody T_seq) =
        (Embedding.Tile.storeScatterBackwardBody T_seq, []) := rfl
    simp [runTileLangEmbBwdGrid, execTileLangEmbBwdCta, hSplitEmpty, throw, bind, Except.bind]
  exact not_crossFrontendEquiv_of_right_fails tritonEmbeddingBwdProjection
    ⟨N, T_seq, V, C, BLOCK⟩ (Embedding.Tile.storeScatterBackwardKernel N T_seq V C) .triv s hRightNone

/-! ## Section 3: Axiom Cleanliness Audit -/

#axiomsClean tritonEmbeddingFwdProjection
#axiomsClean tilelangEmbeddingFwdProjection
#axiomsClean embedding_forward_crossFrontend_equiv
#axiomsClean embedding_forward_agrees_with_triton_launch
#axiomsClean neg_embedding_forward_no_pos_not_crossFrontend
#axiomsClean tritonEmbeddingBwdProjection
#axiomsClean tilelangEmbeddingBwdProjection
#axiomsClean embedding_backward_crossFrontend_equiv
#axiomsClean embedding_backward_schedule_equiv
#axiomsClean neg_embedding_backward_store_scatter_not_crossFrontend

end
end VeriTile.Bench.NanoGPT.Equiv.Batch1.Embedding
