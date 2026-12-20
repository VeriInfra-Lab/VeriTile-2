import bench.nanogpt.equiv.Batch1.Common
import bench.nanogpt.residual.triton.Grid
import bench.nanogpt.residual.tilelang.Correct
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # NanoGPT Batch-1 Family 5: Residual Add (`Triton ≡ TileLang`, #222 / #212)

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` between:
- **Triton:** the landed reused `VectorAdd` kernel `Residual.Triton.residualKernel "X" "Y" "Out" B`
  (`bench/nanogpt/residual/triton/Correct.lean`, `Grid.lean`), and
- **TileLang:** the landed quoted `Program` AST `Residual.Tile.residualAddKernel n`
  (`bench/nanogpt/residual/tilelang/Kernels.lean`, `Correct.lean`), executed directly through
  `Program.evalFloatThread` with ZERO tag dispatch or hand-copied expected values.

Covers:
1. **Single-CTA V2.1 `CrossFrontendEquiv`** (`residual_single_crossFrontend_equiv`): directly uses
   the public `VeriTile.Equiv.CrossFrontend.tritonProjection` on `residualKernel "X" "Y" "Out" 1`
   against the AST-driven `tilelangResidualSingleProjection` executing `p.evalFloatThread`.
2. **Whole-Grid V2.1 `CrossFrontendEquiv`** (`residual_grid_crossFrontend_equiv`, plus
   `residual_grid_agrees_with_ordinary_launch` incorporating `dropout(p = 0)`):
   compares Triton's `numBlocks`-block launch of width `B` against TileLang's `n = numBlocks * B`
   element-wise grid across arbitrary tiling `(numBlocks, B)` with `0 < B`, `numBlocks * B ≤ 2^31`.
3. **Discriminating universal (`∀ P₂`) negative controls** (`neg_residual_single_sub_not_crossFrontend`,
   `neg_residual_grid_sub_not_crossFrontend`): mutating `+` to `-` in the quoted TileLang AST
   (`residualSubKernel`) executes through `Program.evalFloatThread` and refutes
   `CrossFrontendEquiv` for EVERY `Projection` on any state with nonzero `Y`.

Claim boundary: exact real arithmetic (`RoundingModel.triv`); no IEEE-754 ULP bound
(tracked separately in #1677–#1691) and no GPU execution. -/
namespace VeriTile.Bench.NanoGPT.Equiv.Batch1.Residual

open Lean VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.NanoGPT.Residual
open VeriTile.Bench.NanoGPT.Residual.Triton
open VeriTile.Bench.NanoGPT.Residual.Tile
open VeriTile.Bench.NanoGPT.Equiv.Batch1

noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 2000000

/-! ## 1. AST-driven TileLang residual helpers -/

/-- Extract the 1D vector length `n` from a direct TileLang residual `Program` AST
(`X: T.Tensor([n], T.float32)`). -/
def parseResidualLen (p : Program) : Option Nat :=
  if p.mode == .tileLang && p.fastMath == some Bool.false && p.accepted then
    match p.definition with
    | .direct proc =>
      match proc.body with
      | [ .annotate `X (.list [.integer n]) (.ident `T.float32),
          .annotate `Y (.list [.integer n2]) (.ident `T.float32),
          .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n3]), .pos (.ident `T.float32)]),
          .kernel [.pos (.integer n4), .keyword `threads (.integer 1)] [`b] _,
          .ret (.ident `Out) ] =>
        if n == n2 && n == n3 && n == n4 then some n else none
      | _ => none
    | _ => none
  else none

theorem parseResidualLen_residualAddKernel (n : Nat) :
    parseResidualLen (residualAddKernel n) = some n := by
  unfold parseResidualLen
  rw [residualAddKernel_fastMath n, residualAddKernel_accepted n]
  have hm : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  simp only [residualAddKernel, residualAddTemplate, hm, beq_self_eq_true, Bool.and_self, ↓reduceIte]

/-- Initial rank-0 `DistState` populating `X[i]` and `Y[i]` from `BlockState s` as `.fp32` cells. -/
def residualDistInit (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space == .global 0 && a.region == ⟨(`X).toString⟩ then
        .of .fp32 (some (s.readMem ⟨"X"⟩ a.offset))
      else if a.space == .global 0 && a.region == ⟨(`Y).toString⟩ then
        .of .fp32 (some (s.readMem ⟨"Y"⟩ a.offset))
      else
        .of .fp32 (some 0) }

theorem residualDistInit_ranks (s : BlockState) : 0 < (residualDistInit s).numRanks :=
  Nat.zero_lt_one

private theorem name_Y_ne_X : (`Y).toString ≠ (`X).toString :=
  simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)

theorem residualDistInit_X (s : BlockState) (i : Nat) :
    (residualDistInit s).cell (Residual.Tile.addr `X i) = .of .fp32 (some (s.readMem ⟨"X"⟩ i)) := by
  simp [residualDistInit, Residual.Tile.addr]

theorem residualDistInit_Y (s : BlockState) (i : Nat) :
    (residualDistInit s).cell (Residual.Tile.addr `Y i) = .of .fp32 (some (s.readMem ⟨"Y"⟩ i)) := by
  simp [residualDistInit, Residual.Tile.addr, name_Y_ne_X]

/-- Execute ANY TileLang `Program` `p` across a list of CTAs via `Program.evalFloatThread`. -/
def runTileLangResidualProgram (R : RoundingModel) (p : Program) (n : Nat) :
    List (Fin n) → DistState → Except String DistState
  | [], σ => .ok σ
  | b :: rest, σ => do
    let σ' ← p.evalFloatThread R ⟨0, [b.val]⟩ 0 σ
    runTileLangResidualProgram R p n rest σ'

theorem runTileLangResidualProgram_eq_runGrid (R : RoundingModel) (n : Nat)
    (order : List (Fin n)) (σ : DistState) :
    runTileLangResidualProgram R (residualAddKernel n) n order σ =
      Residual.Tile.runGrid R n order σ := by
  induction order generalizing σ with
  | nil => rfl
  | cons b rest ih =>
    unfold runTileLangResidualProgram Residual.Tile.runGrid
    cases h : (residualAddKernel n).evalFloatThread R ⟨0, [b.val]⟩ 0 σ with
    | error e => rfl
    | ok σ' =>
      simp only [bind, Except.bind]
      exact ih σ'

/-! ## 2. Single-CTA V2.1 `CrossFrontendEquiv` (using public `tritonProjection`) -/

/-- AST-driven single-CTA TileLang residual `FrontendSemantics`: executes `p.evalFloatThread`
directly on CTA `s.pids 0` (ZERO tag dispatch) and writes `Out[s.pids 0]` back to `BlockState`. -/
def tilelangResidualSingleFrontend : FrontendSemantics Program where
  inputs _ := [⟨"X"⟩, ⟨"Y"⟩]
  outputs _ := [⟨"Out"⟩]
  run p R s :=
    match parseResidualLen p with
    | none => none
    | some n =>
      if s.pids 0 < n then
        match p.evalFloatThread R ⟨0, [s.pids 0]⟩ 0 (residualDistInit s) with
        | .ok σ' =>
          some { s with
            mem := fun r o =>
              if r = ⟨"Out"⟩ ∧ o = s.pids 0 then
                MemCell.of .real (readFloat .fp32 (σ'.cell (Residual.Tile.addr `Out (s.pids 0))))
              else s.mem r o }
        | .error _ => none
      else none

/-- Lowered `AlgKernel` for single-CTA TileLang residual add (`n ≤ 2^31`): guards `pid < n`
and stores `roundVia .fp32 (X[pid] + Y[pid])` to `Out[pid]`. -/
def tilelangResidualSingleAlg (n : Nat) : AlgKernel where
  inputs := [⟨"X"⟩, ⟨"Y"⟩]
  outputs := [⟨"Out"⟩]
  body :=
    [ .ifThenElse (.lt .nat .nil (.programId 0) (.constNat n))
        [ .store .real [] (.region ⟨"Out"⟩ (.programId 0))
            (roundVia .fp32 (.add .real .nil
              (.load .real (.region ⟨"X"⟩ (.programId 0)) .none)
              (.load .real (.region ⟨"Y"⟩ (.programId 0)) .none))) .none ]
        [ failStmt ] ]

theorem tilelangResidualSingleAlg_execR_lt (R : RoundingModel) (n : Nat) (s : BlockState)
    (hp : s.pids 0 < n) :
    ∃ f, execR R (tilelangResidualSingleAlg n) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"Out"⟩ ∧ o = s.pids 0 then
          MemCell.of .real (some (R.round .fp32 (s.readMem ⟨"X"⟩ (s.pids 0) + s.readMem ⟨"Y"⟩ (s.pids 0))))
        else s.mem r o := by
  have hpid : evalOpR R (.programId 0) s = some (Tile.scalar (s.pids 0)) := by
    unfold evalOpR; rfl
  have hloadX := evalOpR_load_real R ⟨"X"⟩ (.programId 0) s (s.pids 0) hpid
  have hloadY := evalOpR_load_real R ⟨"Y"⟩ (.programId 0) s (s.pids 0) hpid
  have hadd : evalOpR R (.add .real .nil
      (.load .real (.region ⟨"X"⟩ (.programId 0)) .none)
      (.load .real (.region ⟨"Y"⟩ (.programId 0)) .none)) s =
      some (Tile.scalar (some (s.readMem ⟨"X"⟩ (s.pids 0) + s.readMem ⟨"Y"⟩ (s.pids 0)))) := by
    conv_lhs => unfold evalOpR
    rw [hloadX, hloadY]
    rfl
  have hrv := evalOpR_roundVia R .fp32 _ s _ hadd
  have hcond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat n)) s =
      some (Tile.scalar Bool.true) := by
    have h1 : evalOpR R (.programId 0) s = some (Tile.scalar (s.pids 0)) := by
      unfold evalOpR; rfl
    have h2 : evalOpR R (.constNat n) s = some (Tile.scalar n) := by
      unfold evalOpR; rfl
    conv_lhs => unfold evalOpR
    rw [h1, h2]
    simp only [bind, Option.bind, Tile.cop, ComparableDType.lt,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]
    congr 1; ext ⟨⟩; simp [hp]
  have hstore := stepStmtR_store_real R ⟨"Out"⟩ (.programId 0) _ s (s.pids 0) _ hpid hrv
  refine ⟨s.writeMemTyped .real ⟨"Out"⟩ (s.pids 0)
    (some (R.round .fp32 (s.readMem ⟨"X"⟩ (s.pids 0) + s.readMem ⟨"Y"⟩ (s.pids 0)))), ?_, ?_⟩
  · unfold execR tilelangResidualSingleAlg stepStmtsR
    conv_lhs => unfold stepStmtR
    rw [hcond]
    simp only [bind, Option.bind, Tile.scalar, ↓reduceIte, stepStmtsR, hstore]
  · funext r o
    by_cases hc : r = ⟨"Out"⟩ ∧ o = s.pids 0
    · obtain ⟨rfl, rfl⟩ := hc
      simpa using writeMemTyped_real_hit s ⟨"Out"⟩ (s.pids 0) _
    · have hne : r ≠ ⟨"Out"⟩ ∨ o ≠ s.pids 0 := by
        by_cases hr : r = ⟨"Out"⟩
        · exact Or.inr fun ho => hc ⟨hr, ho⟩
        · exact Or.inl hr
      rw [writeMemTyped_real_miss s ⟨"Out"⟩ r (s.pids 0) o _ hne, if_neg hc]

theorem tilelangResidualSingleAlg_execR_ge (R : RoundingModel) (n : Nat) (s : BlockState)
    (hp : ¬ s.pids 0 < n) :
    execR R (tilelangResidualSingleAlg n) s = none := by
  have hcond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat n)) s =
      some (Tile.scalar Bool.false) := by
    have h1 : evalOpR R (.programId 0) s = some (Tile.scalar (s.pids 0)) := by
      unfold evalOpR; rfl
    have h2 : evalOpR R (.constNat n) s = some (Tile.scalar n) := by
      unfold evalOpR; rfl
    conv_lhs => unfold evalOpR
    rw [h1, h2]
    simp only [bind, Option.bind, Tile.cop, ComparableDType.lt,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]
    congr 1; ext ⟨⟩; simp [hp]
  unfold execR tilelangResidualSingleAlg stepStmtsR
  conv_lhs => unfold stepStmtR
  rw [hcond]
  simp only [bind, Option.bind, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
    stepStmtsR, stepStmtR_failStmt]

/-- Structural AST recognizer for an admitted TileLang residual-add `Program`: extracts `n`
from the prelude and verifies `mode = .tileLang`, `fastMath = some false`, `accepted = true`,
`n ≤ 2^31`, and exact AST equality of `p.definition` with `residualAddKernel n`. -/
def isAdmittedResidualAdd (p : Program) : Option Nat :=
  open Classical in
  if p.mode = .tileLang ∧ p.fastMath = some Bool.false ∧ p.accepted = Bool.true then
    match parseResidualLen p with
    | some n =>
      if p.definition = (residualAddKernel n).definition ∧ n ≤ 2 ^ 31 then some n
      else none
    | none => none
  else none

private theorem evalFloatThread_of_same_fields (p q : Program)
    (hm : p.mode = q.mode) (ha : p.accepted = q.accepted) (hd : p.definition = q.definition)
    (R : RoundingModel) (cta : Cta) (t : Nat) (σ : DistState) :
    p.evalFloatThread R cta t σ = q.evalFloatThread R cta t σ := by
  cases p with | mk m1 l1 j1 d1 =>
  cases q with | mk m2 l2 j2 d2 =>
  simp only at hm ha hd
  subst hm; subst hd
  have hctx : (Program.mk m1 l1 j1 d1).kernelContext = (Program.mk m1 l2 j2 d1).kernelContext := rfl
  have hall : (Program.mk m1 l1 j1 d1).allocations = (Program.mk m1 l2 j2 d1).allocations := rfl
  unfold Program.evalFloatThread Program.evalExprThread
  rw [ha, hctx, hall]

theorem isAdmittedResidualAdd_spec (p : Program) (n : Nat)
    (h : isAdmittedResidualAdd p = some n) :
    n ≤ 2 ^ 31 ∧ parseResidualLen p = some n ∧
    ∀ R cta t σ, p.evalFloatThread R cta t σ = (residualAddKernel n).evalFloatThread R cta t σ := by
  unfold isAdmittedResidualAdd at h
  by_cases hhdr : p.mode = .tileLang ∧ p.fastMath = some Bool.false ∧ p.accepted = Bool.true
  · rw [if_pos hhdr] at h
    obtain ⟨hm, _, ha⟩ := hhdr
    cases hlen : parseResidualLen p with
    | none => simp [hlen] at h
    | some n' =>
      rw [hlen] at h
      dsimp only at h
      by_cases hcond : p.definition = (residualAddKernel n').definition ∧ n' ≤ 2 ^ 31
      · rw [if_pos hcond] at h
        have hne : n = n' := (Option.some.inj h).symm
        subst hne
        obtain ⟨hdef, hnle⟩ := hcond
        refine ⟨hnle, rfl, ?_⟩
        intro R cta t σ
        exact evalFloatThread_of_same_fields p (residualAddKernel n)
          hm (ha.trans (residualAddKernel_accepted n).symm) hdef R cta t σ
      · rw [if_neg hcond] at h; cases h
  · rw [if_neg hhdr] at h; cases h

theorem isAdmittedResidualAdd_residualAddKernel (n : Nat) (hn : n ≤ 2 ^ 31) :
    isAdmittedResidualAdd (residualAddKernel n) = some n := by
  unfold isAdmittedResidualAdd
  have hhdr : (residualAddKernel n).mode = .tileLang ∧
      (residualAddKernel n).fastMath = some Bool.false ∧
      (residualAddKernel n).accepted = Bool.true :=
    ⟨rfl, residualAddKernel_fastMath n, residualAddKernel_accepted n⟩
  rw [if_pos hhdr, parseResidualLen_residualAddKernel n]
  dsimp only
  rw [if_pos ⟨rfl, hn⟩]

/-- Genuine AST-driven `Projection` for single-CTA TileLang residual add.
Adequacy is PROVED against `Residual.Tile.residual_add_cta` for EVERY `p : Program`,
EVERY `RoundingModel R`, and EVERY `BlockState s`. -/
def tilelangResidualSingleProjection : Projection tilelangResidualSingleFrontend where
  lower p := (isAdmittedResidualAdd p).map tilelangResidualSingleAlg
  ports p k h := by
    cases had : isAdmittedResidualAdd p with
    | none => simp [had] at h
    | some n =>
      simp only [had, Option.map_some, Option.some.injEq] at h
      subst h
      exact ⟨rfl, rfl⟩
  adequate p k h R s := by
    cases had : isAdmittedResidualAdd p with
    | none => simp [had] at h
    | some n =>
      simp only [had, Option.map_some, Option.some.injEq] at h
      subst h
      obtain ⟨hnle, hlen, heval⟩ := isAdmittedResidualAdd_spec p n had
      simp only [tilelangResidualSingleFrontend, hlen]
      by_cases hp : s.pids 0 < n
      · obtain ⟨f, hf, hfmem⟩ := tilelangResidualSingleAlg_execR_lt R n s hp
        rw [hf, if_pos hp, heval]
        let b : Fin n := ⟨s.pids 0, hp⟩
        have hcta := residual_add_cta R n hnle (residualDistInit s) (residualDistInit_ranks s)
          (fun i : Fin n => s.readMem ⟨"X"⟩ i.val) (fun i : Fin n => s.readMem ⟨"Y"⟩ i.val) b
          (residualDistInit_X s b.val) (residualDistInit_Y s b.val)
        change some f.mem = _
        rw [show (residualAddKernel n).evalFloatThread R ⟨0, [s.pids 0]⟩ 0 (residualDistInit s) =
            .ok ((residualDistInit s).putCell (Residual.Tile.addr `Out b.val)
              (Expr.storeCell R (.global 0) .fp32 .fp32
                (some (s.readMem ⟨"X"⟩ (s.pids 0) + s.readMem ⟨"Y"⟩ (s.pids 0))))) from hcta]
        simp only [Option.map_some, Option.some.injEq]
        rw [hfmem]
        funext r o
        by_cases hc : r = ⟨"Out"⟩ ∧ o = s.pids 0
        · obtain ⟨rfl, rfl⟩ := hc
          simp only [and_self, ↓reduceIte, DistState.putCell, b, Function.update_self,
            storeCell_readFloat]
        · simp only [hc, ↓reduceIte]
      · rw [tilelangResidualSingleAlg_execR_ge R n s hp, if_neg hp]

/-- Public Triton projection succeeds on `residualKernel "X" "Y" "Out" 1`. -/
theorem tritonProjection_residual1 :
    tritonProjection.lower (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1) =
      some (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1).toAlgKernel := by
  change (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1).toAlgorithm?.toOption = _
  rfl

/-- **Headline 5a (Single-CTA V2.1 `CrossFrontendEquiv`, Residual):**
Using the public `VeriTile.Equiv.CrossFrontend.tritonProjection` on the reused Triton
`VectorAdd` kernel (`B = 1`) and the AST-driven `tilelangResidualSingleProjection` on
`Residual.Tile.residualAddKernel n`, both sides satisfy frozen V2.1 `CrossFrontendEquiv`
at `R = .triv` for EVERY `n ≤ 2^31` and EVERY `BlockState s` with `s.pids 0 < n`. -/
theorem residual_single_crossFrontend_equiv (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : BlockState) (hp : s.pids 0 < n) :
    CrossFrontendEquiv tritonProjection tilelangResidualSingleProjection
      (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1) (residualAddKernel n) .triv s := by
  have hL : tritonProjection.lower (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1) =
      some (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1).toAlgKernel := tritonProjection_residual1
  have hR : tilelangResidualSingleProjection.lower (residualAddKernel n) =
      some (tilelangResidualSingleAlg n) := by
    change (isAdmittedResidualAdd (residualAddKernel n)).map tilelangResidualSingleAlg = _
    rw [isAdmittedResidualAdd_residualAddKernel n hn]
    rfl
  obtain ⟨fT, hfT, hfT_out, _, hfT_frame⟩ :=
    residual_block_run ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1 Nat.zero_lt_one s
      (fun j => s.readMem ⟨"X"⟩ (s.pid * 1 + j.val))
      (fun j => s.readMem ⟨"Y"⟩ (s.pid * 1 + j.val))
      (fun _ => rfl) (fun _ => rfl)
  have hfT_R : execR .triv (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1).toAlgKernel s = some fT := by
    rw [execR_triv]; exact hfT
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangResidualSingleAlg_execR_lt .triv n s hp
  have hInT : tritonFrontend.inputs (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1) = [⟨"X"⟩, ⟨"Y"⟩] :=
    (tritonProjection.ports _ _ hL).1.symm
  have hOutT : tritonFrontend.outputs (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1) = [⟨"Out"⟩] :=
    (tritonProjection.ports _ _ hL).2.symm
  refine crossFrontendEquiv_of_execR_agree tritonProjection tilelangResidualSingleProjection
    (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1) (residualAddKernel n) .triv s
    hL hR hInT hOutT hfT_R hfL ?_
  intro i off
  have hget : (tritonFrontend.outputs (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1)).get i = ⟨"Out"⟩ := by
    simp [hOutT]
  rw [hget, hfL_mem]
  by_cases hoff : off = s.pids 0
  · subst hoff
    have h0 := hfT_out ⟨0, Nat.zero_lt_one⟩
    simp only [BlockState.pid, Nat.mul_one, Nat.add_zero, residualAdd, residualAddScalar] at h0
    rw [h0]
    simp [RoundingModel.triv]
  · have hfr := hfT_frame ⟨"Out"⟩ off (Or.inr fun j => by
      simp [BlockState.pid, Nat.lt_one_iff.mp j.isLt, hoff])
    rw [hfr]
    simp [hoff]

/-! ## 3. Whole-Grid V2.1 `CrossFrontendEquiv` (arbitrary `numBlocks`, `B > 0`) -/

/-- Run a Triton 1D `ComputeKernel` over `numBlocks` blocks by executing `execR R` at each
program ID `0..numBlocks-1` and merging into the global memory (matching `GridLaunchedOrdinary`
for disjoint-write kernels). -/
def runTriton1DBlocks (R : RoundingModel) (k : AlgKernel) (numBlocks : Nat) :
    List (Fin numBlocks) → BlockState → Option BlockState
  | [], s => some s
  | p :: rest, s => do
    let s' ← execR R k { s with pids := fun ax => if ax = 0 then p.val else s.pids ax }
    runTriton1DBlocks R k numBlocks rest { s with mem := s'.mem }

/-- Whole-grid Triton residual `FrontendSemantics` over `(numBlocks, ck)` executing the actual
Triton `ComputeKernel.toAlgorithm?` across `0..numBlocks-1`. -/
def tritonResidualGridFrontend : FrontendSemantics (Nat × ComputeKernel) where
  inputs p := (p.2.toAlgorithm?.toOption.map (·.inputs)).getD []
  outputs p := (p.2.toAlgorithm?.toOption.map (·.outputs)).getD []
  run p R s :=
    p.2.toAlgorithm?.toOption.bind fun k =>
      runTriton1DBlocks R k p.1 (List.finRange p.1) s

/-- Whole-grid Triton residual `AlgKernel` (`for i in 0..numBlocks*B: Out[i] = X[i] + Y[i]`). -/
def tritonResidualGridAlg (n : Nat) : AlgKernel where
  inputs := [⟨"X"⟩, ⟨"Y"⟩]
  outputs := [⟨"Out"⟩]
  body :=
    [ .forLoop "__i" n
        [ .store .real [] (.region ⟨"Out"⟩ (.ref .nat [] "__i"))
            (.add .real .nil
              (.load .real (.region ⟨"X"⟩ (.ref .nat [] "__i")) .none)
              (.load .real (.region ⟨"Y"⟩ (.ref .nat [] "__i")) .none)) .none ] ]

/-- Whole-grid TileLang residual `AlgKernel` (`for i in 0..n: Out[i] = round_fp32(X[i] + Y[i])`). -/
def tilelangResidualGridAlg (n : Nat) : AlgKernel where
  inputs := [⟨"X"⟩, ⟨"Y"⟩]
  outputs := [⟨"Out"⟩]
  body :=
    [ .forLoop "__i" n
        [ .store .real [] (.region ⟨"Out"⟩ (.ref .nat [] "__i"))
            (roundVia .fp32 (.add .real .nil
              (.load .real (.region ⟨"X"⟩ (.ref .nat [] "__i")) .none)
              (.load .real (.region ⟨"Y"⟩ (.ref .nat [] "__i")) .none))) .none ] ]

theorem tritonResidualGridAlg_execR (R : RoundingModel) (n : Nat) (s : BlockState) :
    ∃ f, execR R (tritonResidualGridAlg n) s = some f ∧
      (∀ i < n, f.mem ⟨"Out"⟩ i = MemCell.of .real (some (s.readMem ⟨"X"⟩ i + s.readMem ⟨"Y"⟩ i))) ∧
      (∀ r o, (r ≠ ⟨"Out"⟩ ∨ n ≤ o) → f.mem r o = s.mem r o) := by
  have hloop := stepForLoopAuxR_vecStore R "__i" ⟨"Out"⟩ n
    [ .store .real [] (.region ⟨"Out"⟩ (.ref .nat [] "__i"))
        (.add .real .nil
          (.load .real (.region ⟨"X"⟩ (.ref .nat [] "__i")) .none)
          (.load .real (.region ⟨"Y"⟩ (.ref .nat [] "__i")) .none)) .none ]
    (fun i => s.readMem ⟨"X"⟩ i + s.readMem ⟨"Y"⟩ i) s
    (fun i _ st hrest => by
      let stI := st.setReg "__i" .nat [] (Tile.scalar i)
      have hx : stI.readMem ⟨"X"⟩ i = s.readMem ⟨"X"⟩ i :=
        BlockState.readMem_congr (hrest ⟨"X"⟩ i (Or.inl (by decide)))
      have hy : stI.readMem ⟨"Y"⟩ i = s.readMem ⟨"Y"⟩ i :=
        BlockState.readMem_congr (hrest ⟨"Y"⟩ i (Or.inl (by decide)))
      have hidx : evalOpR R (.ref .nat [] "__i") stI = some (Tile.scalar i) := by
        simp [stI, evalOpR, BlockState.setReg]
      have hloadX := evalOpR_load_real R ⟨"X"⟩ (.ref .nat [] "__i") stI i hidx
      rw [hx] at hloadX
      have hloadY := evalOpR_load_real R ⟨"Y"⟩ (.ref .nat [] "__i") stI i hidx
      rw [hy] at hloadY
      have hadd : evalOpR R (.add .real .nil
          (.load .real (.region ⟨"X"⟩ (.ref .nat [] "__i")) .none)
          (.load .real (.region ⟨"Y"⟩ (.ref .nat [] "__i")) .none)) stI =
          some (Tile.scalar (some (s.readMem ⟨"X"⟩ i + s.readMem ⟨"Y"⟩ i))) := by
        conv_lhs => unfold evalOpR
        rw [hloadX, hloadY]
        rfl
      have hstore := stepStmtR_store_real R ⟨"Out"⟩ (.ref .nat [] "__i") _ stI i _ hidx hadd
      refine ⟨stI.writeMemTyped .real ⟨"Out"⟩ i
        (some (s.readMem ⟨"X"⟩ i + s.readMem ⟨"Y"⟩ i)), ?_, ?_, ?_⟩
      · change stepStmtsR R _ stI = _
        unfold stepStmtsR
        rw [hstore]
        simp only [stepStmtsR]
      · exact writeMemTyped_real_hit stI ⟨"Out"⟩ i _
      · intro r o hne
        exact writeMemTyped_real_miss stI ⟨"Out"⟩ r i o _ hne)
    0 (Nat.zero_le n) s (fun i hi => by omega) (fun _ _ _ => rfl)
  obtain ⟨sf, hsf, hout, hframe⟩ := hloop
  refine ⟨sf, ?_, hout, hframe⟩
  rw [tritonResidualGridAlg, execR_forLoop_single]
  exact hsf

theorem tilelangResidualGridAlg_execR (R : RoundingModel) (n : Nat) (s : BlockState) :
    ∃ f, execR R (tilelangResidualGridAlg n) s = some f ∧
      (∀ i < n, f.mem ⟨"Out"⟩ i =
        MemCell.of .real (some (R.round .fp32 (s.readMem ⟨"X"⟩ i + s.readMem ⟨"Y"⟩ i)))) ∧
      (∀ r o, (r ≠ ⟨"Out"⟩ ∨ n ≤ o) → f.mem r o = s.mem r o) := by
  have hloop := stepForLoopAuxR_vecStore R "__i" ⟨"Out"⟩ n
    [ .store .real [] (.region ⟨"Out"⟩ (.ref .nat [] "__i"))
        (roundVia .fp32 (.add .real .nil
          (.load .real (.region ⟨"X"⟩ (.ref .nat [] "__i")) .none)
          (.load .real (.region ⟨"Y"⟩ (.ref .nat [] "__i")) .none))) .none ]
    (fun i => R.round .fp32 (s.readMem ⟨"X"⟩ i + s.readMem ⟨"Y"⟩ i)) s
    (fun i _ st hrest => by
      let stI := st.setReg "__i" .nat [] (Tile.scalar i)
      have hx : stI.readMem ⟨"X"⟩ i = s.readMem ⟨"X"⟩ i :=
        BlockState.readMem_congr (hrest ⟨"X"⟩ i (Or.inl (by decide)))
      have hy : stI.readMem ⟨"Y"⟩ i = s.readMem ⟨"Y"⟩ i :=
        BlockState.readMem_congr (hrest ⟨"Y"⟩ i (Or.inl (by decide)))
      have hidx : evalOpR R (.ref .nat [] "__i") stI = some (Tile.scalar i) := by
        simp [stI, evalOpR, BlockState.setReg]
      have hloadX := evalOpR_load_real R ⟨"X"⟩ (.ref .nat [] "__i") stI i hidx
      rw [hx] at hloadX
      have hloadY := evalOpR_load_real R ⟨"Y"⟩ (.ref .nat [] "__i") stI i hidx
      rw [hy] at hloadY
      have hadd : evalOpR R (.add .real .nil
          (.load .real (.region ⟨"X"⟩ (.ref .nat [] "__i")) .none)
          (.load .real (.region ⟨"Y"⟩ (.ref .nat [] "__i")) .none)) stI =
          some (Tile.scalar (some (s.readMem ⟨"X"⟩ i + s.readMem ⟨"Y"⟩ i))) := by
        conv_lhs => unfold evalOpR
        rw [hloadX, hloadY]
        rfl
      have hrv := evalOpR_roundVia R .fp32 _ stI _ hadd
      have hstore := stepStmtR_store_real R ⟨"Out"⟩ (.ref .nat [] "__i") _ stI i _ hidx hrv
      refine ⟨stI.writeMemTyped .real ⟨"Out"⟩ i
        (some (R.round .fp32 (s.readMem ⟨"X"⟩ i + s.readMem ⟨"Y"⟩ i))), ?_, ?_, ?_⟩
      · change stepStmtsR R _ stI = _
        unfold stepStmtsR
        rw [hstore]
        simp only [stepStmtsR]
      · exact writeMemTyped_real_hit stI ⟨"Out"⟩ i _
      · intro r o hne
        exact writeMemTyped_real_miss stI ⟨"Out"⟩ r i o _ hne)
    0 (Nat.zero_le n) s (fun i hi => by omega) (fun _ _ _ => rfl)
  obtain ⟨sf, hsf, hout, hframe⟩ := hloop
  refine ⟨sf, ?_, hout, hframe⟩
  rw [tilelangResidualGridAlg, execR_forLoop_single]
  exact hsf

/-- Executing the Triton `VectorAdd` (`residualKernel`) body under ANY `RoundingModel R`
matches its `.triv` (`exec`) execution identically because every op in `add_kernel` is `.real`/`.nat`. -/
theorem residualKernel_execR_eq_exec (R : RoundingModel) (B : Nat) (s : BlockState) :
    execR R (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel s =
      exec (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel s := by
  have hwriteR : ∀ (st : BlockState) (r : RegionName) (o : Nat) (v : WithBot ℝ),
      st.writeMemTypedR R .real r o v = st.writeMemTyped .real r o v := by
    intro st r o v
    simp [BlockState.writeMemTypedR, BlockState.writeMemTyped, BlockState.writeMemAs,
      FloatDType.storeValue, FloatDType.ofReal, FloatDType.ofWithBot]
  have hfold : ∀ (l : List (TileIndex [B])) (offs : TileIndex [B] → Nat) (vals : TileIndex [B] → WithBot ℝ) (st : BlockState),
      l.foldl (fun acc i => acc.writeMemTypedR R .real ⟨"Out"⟩ (offs i) (vals i)) st =
      l.foldl (fun acc i => acc.writeMemTyped .real ⟨"Out"⟩ (offs i) (vals i)) st := by
    intro l offs vals st
    induction l generalizing st with
    | nil => rfl
    | cons hd tl ih =>
      rw [List.foldl_cons, List.foldl_cons, hwriteR]
      exact ih _
  have hbody : (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel.body =
      [ .assign .nat [] "pid" (.programId 0),
        .assign .nat [B] "offsets"
          (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)) (.arange B)),
        .assign .real [B] "x" (.load .real (.region ⟨"X"⟩ (.ref .nat [B] "offsets")) .none),
        .assign .real [B] "y" (.load .real (.region ⟨"Y"⟩ (.ref .nat [B] "offsets")) .none),
        .assign .real [B] "output" (.add .real (.consSame .nil) (.ref .real [B] "x") (.ref .real [B] "y")),
        .store .real [B] (.region ⟨"Out"⟩ (.ref .nat [B] "offsets")) (.ref .real [B] "output") .none ] := by
    simp only [VeriTile.Bench.Examples.VectorAdd.Kernels.add_kernel,
      ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?, ComputeExpr.toAlgorithm?,
      ComputeOp.toAlgorithm?, ComputeDType.eraseDType, bind, Except.bind]
  unfold execR exec
  rw [hbody]
  have hstep1 : ∀ st, stepStmtR R (.assign .nat [] "pid" (.programId 0)) st =
      stepStmt (.assign .nat [] "pid" (.programId 0)) st := fun st => by
    unfold stepStmtR stepStmt
    have h : evalOpR R (.programId 0) st = evalOp (.programId 0) st := by unfold evalOpR evalOp; rfl
    rw [h]
  have hstep2 : ∀ st, stepStmtR R (.assign .nat [B] "offsets"
      (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)) (.arange B))) st =
      stepStmt (.assign .nat [B] "offsets"
      (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)) (.arange B))) st := fun st => by
    unfold stepStmtR stepStmt
    have h1 : evalOpR R (.ref .nat [] "pid") st = evalOp (.ref .nat [] "pid") st := by unfold evalOpR evalOp; rfl
    have h2 : evalOpR R (.constNat B) st = evalOp (.constNat B) st := by unfold evalOpR evalOp; rfl
    have h3 : evalOpR R (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)) st =
        evalOp (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)) st := by
      conv_lhs => unfold evalOpR
      conv_rhs => unfold evalOp
      rw [h1, h2]
    have h4 : evalOpR R (.arange B) st = evalOp (.arange B) st := by unfold evalOpR evalOp; rfl
    have h5 : evalOpR R (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)) (.arange B)) st =
        evalOp (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] "pid") (.constNat B)) (.arange B)) st := by
      conv_lhs => unfold evalOpR
      conv_rhs => unfold evalOp
      rw [h3, h4]
    rw [h5]
  have hstep3 : ∀ st, stepStmtR R (.assign .real [B] "x" (.load .real (.region ⟨"X"⟩ (.ref .nat [B] "offsets")) .none)) st =
      stepStmt (.assign .real [B] "x" (.load .real (.region ⟨"X"⟩ (.ref .nat [B] "offsets")) .none)) st := fun st => by
    unfold stepStmtR stepStmt
    have h1 : evalOpR R (.ref .nat [B] "offsets") st = evalOp (.ref .nat [B] "offsets") st := by unfold evalOpR evalOp; rfl
    have h2 : evalOpR R (.load .real (.region ⟨"X"⟩ (.ref .nat [B] "offsets")) .none) st =
        evalOp (.load .real (.region ⟨"X"⟩ (.ref .nat [B] "offsets")) .none) st := by
      conv_lhs => unfold evalOpR
      conv_rhs => unfold evalOp
      dsimp only [bind, Option.bind]
      rw [h1]
    rw [h2]
  have hstep4 : ∀ st, stepStmtR R (.assign .real [B] "y" (.load .real (.region ⟨"Y"⟩ (.ref .nat [B] "offsets")) .none)) st =
      stepStmt (.assign .real [B] "y" (.load .real (.region ⟨"Y"⟩ (.ref .nat [B] "offsets")) .none)) st := fun st => by
    unfold stepStmtR stepStmt
    have h1 : evalOpR R (.ref .nat [B] "offsets") st = evalOp (.ref .nat [B] "offsets") st := by unfold evalOpR evalOp; rfl
    have h2 : evalOpR R (.load .real (.region ⟨"Y"⟩ (.ref .nat [B] "offsets")) .none) st =
        evalOp (.load .real (.region ⟨"Y"⟩ (.ref .nat [B] "offsets")) .none) st := by
      conv_lhs => unfold evalOpR
      conv_rhs => unfold evalOp
      dsimp only [bind, Option.bind]
      rw [h1]
    rw [h2]
  have hstep5 : ∀ st, stepStmtR R (.assign .real [B] "output" (.add .real (.consSame .nil) (.ref .real [B] "x") (.ref .real [B] "y"))) st =
      stepStmt (.assign .real [B] "output" (.add .real (.consSame .nil) (.ref .real [B] "x") (.ref .real [B] "y"))) st := fun st => by
    unfold stepStmtR stepStmt
    have h1 : evalOpR R (.ref .real [B] "x") st = evalOp (.ref .real [B] "x") st := by unfold evalOpR evalOp; rfl
    have h2 : evalOpR R (.ref .real [B] "y") st = evalOp (.ref .real [B] "y") st := by unfold evalOpR evalOp; rfl
    have h3 : evalOpR R (.add .real (.consSame .nil) (.ref .real [B] "x") (.ref .real [B] "y")) st =
        evalOp (.add .real (.consSame .nil) (.ref .real [B] "x") (.ref .real [B] "y")) st := by
      conv_lhs => unfold evalOpR
      conv_rhs => unfold evalOp
      rw [h1, h2]
    rw [h3]
  have hstep6 : ∀ st, stepStmtR R (.store .real [B] (.region ⟨"Out"⟩ (.ref .nat [B] "offsets")) (.ref .real [B] "output") .none) st =
      stepStmt (.store .real [B] (.region ⟨"Out"⟩ (.ref .nat [B] "offsets")) (.ref .real [B] "output") .none) st := by
    intro st
    unfold stepStmtR stepStmt
    have hv : evalOpR R (.ref .real [B] "output") st = evalOp (.ref .real [B] "output") st := by
      unfold evalOpR evalOp; rfl
    have ho : evalOpR R (.ref .nat [B] "offsets") st = evalOp (.ref .nat [B] "offsets") st := by
      unfold evalOpR evalOp; rfl
    rw [hv]
    cases evalOp (.ref .real [B] "output") st with
    | none => rfl
    | some vals =>
      dsimp only [bind, Option.bind]
      rw [ho]
      cases evalOp (.ref .nat [B] "offsets") st with
      | none => rfl
      | some offs =>
        simp only [bind, Option.bind, Region.cast, ↓reduceIte, hfold]
  have hcons : ∀ (st : Stmt) (rest : List Stmt) (t : BlockState),
      stepStmtR R st t = stepStmt st t →
      (∀ t', stepStmtsR R rest t' = stepStmts rest t') →
      stepStmtsR R (st :: rest) t = stepStmts (st :: rest) t := by
    intro st rest t h1 h2
    unfold stepStmtsR stepStmts
    rw [h1]
    cases stepStmt st t with
    | none => rfl
    | some t' => exact h2 t'
  refine hcons _ _ s (hstep1 s) fun s1 =>
    hcons _ _ s1 (hstep2 s1) fun s2 =>
    hcons _ _ s2 (hstep3 s2) fun s3 =>
    hcons _ _ s3 (hstep4 s3) fun s4 =>
    hcons _ _ s4 (hstep5 s4) fun s5 =>
    hcons _ _ s5 (hstep6 s5) fun _ => by unfold stepStmtsR stepStmts; rfl

/-- Extract the 1D block size `B` from a `ComputeKernel` matching `residualKernel "X" "Y" "Out" B`. -/
def extractBlockSize (k : AlgKernel) : Option Nat :=
  match k.body with
  | _ :: .assign .nat [B] "offsets" _ :: _ => some B
  | _ => none

/-- Structural recognizer for the reused Triton `residualKernel "X" "Y" "Out" B` (`B > 0`). -/
def parseTritonResidualBlockSize (ck : ComputeKernel) : Option Nat :=
  open Classical in
  match ck.toAlgorithm?.toOption with
  | some k =>
    match extractBlockSize k with
    | some B =>
      if 0 < B ∧ k = (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel then
        some B
      else none
    | none => none
  | none => none

private theorem tritonResidualKernel_toAlg (B : Nat) :
    (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgorithm? =
      .ok (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel := rfl

theorem parseTritonResidualBlockSize_eq (B : Nat) (hB : 0 < B) :
    parseTritonResidualBlockSize (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B) = some B := by
  unfold parseTritonResidualBlockSize
  rw [tritonResidualKernel_toAlg B]
  simp only [Except.toOption]
  have hext : extractBlockSize (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel = some B := rfl
  rw [hext]
  simp only [hB, true_and, ↓reduceIte]

theorem parseTritonResidualBlockSize_spec (ck : ComputeKernel) (B : Nat)
    (h : parseTritonResidualBlockSize ck = some B) :
    0 < B ∧ ck.toAlgorithm?.toOption = some (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel := by
  unfold parseTritonResidualBlockSize at h
  cases hta : ck.toAlgorithm?.toOption with
  | none => simp [hta] at h
  | some k0 =>
    rw [hta] at h
    dsimp only at h
    cases hext : extractBlockSize k0 with
    | none => simp [hext] at h
    | some B' =>
      rw [hext] at h
      dsimp only at h
      by_cases hcond : 0 < B' ∧ k0 = (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B').toAlgKernel
      · rw [if_pos hcond] at h
        have hBeq : B' = B := Option.some.inj h
        subst hBeq
        exact ⟨hcond.1, hcond.2 ▸ rfl⟩
      · rw [if_neg hcond] at h; cases h

private theorem runTriton1DBlocks_residual (R : RoundingModel) (numBlocks B : Nat) (hB : 0 < B)
    (s0 : BlockState) :
    ∀ (l : List (Fin numBlocks)) (_hnd : l.Nodup) (st : BlockState),
      (∀ (p : Fin numBlocks), p ∉ l → ∀ j : Fin B,
        st.mem ⟨"Out"⟩ (p.val * B + j.val) =
          MemCell.of .real (some (s0.readMem ⟨"X"⟩ (p.val * B + j.val) + s0.readMem ⟨"Y"⟩ (p.val * B + j.val)))) →
      (∀ r o, (r ≠ ⟨"Out"⟩ ∨ numBlocks * B ≤ o) → st.mem r o = s0.mem r o) →
      ∃ sf, runTriton1DBlocks R (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel numBlocks l st = some sf ∧
        (∀ i < numBlocks * B,
          sf.mem ⟨"Out"⟩ i = MemCell.of .real (some (s0.readMem ⟨"X"⟩ i + s0.readMem ⟨"Y"⟩ i))) ∧
        (∀ r o, (r ≠ ⟨"Out"⟩ ∨ numBlocks * B ≤ o) → sf.mem r o = s0.mem r o) := by
  intro l hnd st hdone hframe
  induction l generalizing st with
  | nil =>
    refine ⟨st, rfl, ?_, hframe⟩
    intro i hi
    have hp_lt : i / B < numBlocks :=
      Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq hi (Nat.mul_comm numBlocks B))
    let p : Fin numBlocks := ⟨i / B, hp_lt⟩
    let j : Fin B := ⟨i % B, Nat.mod_lt i hB⟩
    have hdecomp : p.val * B + j.val = i := by
      simp only [p, j]; rw [Nat.mul_comm]; exact Nat.div_add_mod i B
    have h := hdone p (by simp) j
    simpa only [hdecomp] using h
  | cons p rest ih =>
    rcases List.nodup_cons.mp hnd with ⟨_, hnd_rest⟩
    let stP : BlockState := { st with pids := fun ax => if ax = 0 then p.val else st.pids ax }
    have hpid : stP.pid = p.val := rfl
    have hx : ∀ j : Fin B, stP.readMem ⟨"X"⟩ (stP.pid * B + j.val) = s0.readMem ⟨"X"⟩ (p.val * B + j.val) := by
      intro j
      rw [hpid]
      exact BlockState.readMem_congr (hframe ⟨"X"⟩ _ (Or.inl (by decide)))
    have hy : ∀ j : Fin B, stP.readMem ⟨"Y"⟩ (stP.pid * B + j.val) = s0.readMem ⟨"Y"⟩ (p.val * B + j.val) := by
      intro j
      rw [hpid]
      exact BlockState.readMem_congr (hframe ⟨"Y"⟩ _ (Or.inl (by decide)))
    obtain ⟨s1, hex, hmem, _, hfr1⟩ :=
      residual_block_run ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B hB stP
        (fun j => s0.readMem ⟨"X"⟩ (p.val * B + j.val))
        (fun j => s0.readMem ⟨"Y"⟩ (p.val * B + j.val)) hx hy
    have hexR : execR R (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel stP = some s1 := by
      rw [residualKernel_execR_eq_exec]; exact hex
    let stNext : BlockState := { st with mem := s1.mem }
    have hdone' : ∀ q : Fin numBlocks, q ∉ rest → ∀ j : Fin B,
        stNext.mem ⟨"Out"⟩ (q.val * B + j.val) =
          MemCell.of .real (some (s0.readMem ⟨"X"⟩ (q.val * B + j.val) + s0.readMem ⟨"Y"⟩ (q.val * B + j.val))) := by
      intro q hq j
      by_cases hqp : q = p
      · subst hqp
        simpa [stNext, hpid, residualAdd, residualAddScalar] using hmem j
      · have hnotIn : q ∉ p :: rest := by simp [hqp, hq]
        have hne : ∀ k : Fin B, q.val * B + j.val ≠ stP.pid * B + k.val := by
          intro k heq
          rw [hpid] at heq
          have hdiv := congrArg (· / B) heq
          simp only [Nat.add_comm _ j.val, Nat.add_comm _ k.val,
            Nat.add_mul_div_right _ _ hB, Nat.div_eq_of_lt j.isLt,
            Nat.div_eq_of_lt k.isLt, Nat.zero_add] at hdiv
          exact hqp (Fin.ext hdiv)
        change s1.mem ⟨"Out"⟩ (q.val * B + j.val) = _
        rw [hfr1 ⟨"Out"⟩ (q.val * B + j.val) (Or.inr hne)]
        exact hdone q hnotIn j
    have hframe' : ∀ r o, (r ≠ ⟨"Out"⟩ ∨ numBlocks * B ≤ o) → stNext.mem r o = s0.mem r o := by
      intro r o hcond
      change s1.mem r o = s0.mem r o
      rw [hfr1 r o ?_]
      · exact hframe r o hcond
      · rcases hcond with hr | ho
        · exact Or.inl hr
        · right
          intro j heq
          rw [hpid] at heq
          have hmul : (p.val + 1) * B ≤ numBlocks * B := Nat.mul_le_mul_right B p.isLt
          rw [Nat.add_mul, Nat.one_mul] at hmul
          have := j.isLt
          omega
    obtain ⟨sf, hsf, hout, hfr⟩ := ih hnd_rest stNext hdone' hframe'
    refine ⟨sf, ?_, hout, hfr⟩
    unfold runTriton1DBlocks
    change (do let s' ← execR R (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel stP; runTriton1DBlocks R _ numBlocks rest { st with mem := s'.mem }) = some sf
    rw [hexR]
    exact hsf

/-- Whole-grid Triton residual `Projection`, proving `adequate` for EVERY `R` and EVERY `s`. -/
def tritonResidualGridProjection : Projection tritonResidualGridFrontend where
  lower p := (parseTritonResidualBlockSize p.2).map fun B => tritonResidualGridAlg (p.1 * B)
  ports p k h := by
    cases hb : parseTritonResidualBlockSize p.2 with
    | none => simp [hb] at h
    | some B =>
      simp only [hb, Option.map_some, Option.some.injEq] at h
      subst h
      obtain ⟨_, hta⟩ := parseTritonResidualBlockSize_spec p.2 B hb
      simp only [tritonResidualGridAlg, tritonResidualGridFrontend, hta, Option.map_some,
        Option.getD_some]
      exact ⟨rfl, rfl⟩
  adequate p k h R s := by
    cases hb : parseTritonResidualBlockSize p.2 with
    | none => simp [hb] at h
    | some B =>
      simp only [hb, Option.map_some, Option.some.injEq] at h
      subst h
      obtain ⟨hB, hta⟩ := parseTritonResidualBlockSize_spec p.2 B hb
      obtain ⟨fA, hfA, hfA_out, hfA_fr⟩ := tritonResidualGridAlg_execR R (p.1 * B) s
      obtain ⟨fT, hfT, hfT_out, hfT_fr⟩ :=
        runTriton1DBlocks_residual R p.1 B hB s (List.finRange p.1) (List.nodup_finRange p.1)
          s (fun q hq => absurd (List.mem_finRange q) hq) (fun _ _ _ => rfl)
      simp only [tritonResidualGridFrontend, hta, Option.bind_some, hfA, hfT,
        Option.map_some, Option.some.injEq]
      funext r o
      by_cases hc : r = ⟨"Out"⟩ ∧ o < p.1 * B
      · obtain ⟨rfl, ho⟩ := hc
        rw [hfA_out o ho, hfT_out o ho]
      · have hcond' : r ≠ ⟨"Out"⟩ ∨ p.1 * B ≤ o := by
          by_cases hr : r = ⟨"Out"⟩
          · exact Or.inr (Nat.le_of_not_lt fun hlt => hc ⟨hr, hlt⟩)
          · exact Or.inl hr
        rw [hfA_fr r o hcond', hfT_fr r o hcond']

/-- AST-driven whole-grid TileLang residual `FrontendSemantics`: extracts `n` from the
`Program` AST, executes `p.evalFloatThread` across `0..n-1`, and projects `Out[0..n)` back. -/
def tilelangResidualGridFrontend : FrontendSemantics Program where
  inputs _ := [⟨"X"⟩, ⟨"Y"⟩]
  outputs _ := [⟨"Out"⟩]
  run p R s :=
    match parseResidualLen p with
    | none => none
    | some n =>
      match runTileLangResidualProgram R p n (List.finRange n) (residualDistInit s) with
      | .ok σ' => some (projectVecOut s ⟨"Out"⟩ `Out .fp32 n σ')
      | .error _ => none

private theorem runTileLangResidualProgram_congr (R : RoundingModel) (p q : Program) (n : Nat)
    (heq : ∀ cta t σ, p.evalFloatThread R cta t σ = q.evalFloatThread R cta t σ)
    (order : List (Fin n)) (σ : DistState) :
    runTileLangResidualProgram R p n order σ = runTileLangResidualProgram R q n order σ := by
  induction order generalizing σ with
  | nil => rfl
  | cons b rest ih =>
    simp only [runTileLangResidualProgram, bind, Except.bind]
    rw [heq ⟨0, [b.val]⟩ 0 σ]
    cases q.evalFloatThread R ⟨0, [b.val]⟩ 0 σ with
    | error e => rfl
    | ok σ' => exact ih σ'

/-- AST-driven whole-grid TileLang residual `Projection`, proving `adequate` against
`Residual.Tile.residual_add_grid_canonical` for EVERY `p`, EVERY `R`, and EVERY `s`. -/
def tilelangResidualGridProjection : Projection tilelangResidualGridFrontend where
  lower p := (isAdmittedResidualAdd p).map tilelangResidualGridAlg
  ports p k h := by
    cases had : isAdmittedResidualAdd p with
    | none => simp [had] at h
    | some n =>
      simp only [had, Option.map_some, Option.some.injEq] at h
      subst h
      exact ⟨rfl, rfl⟩
  adequate p k h R s := by
    cases had : isAdmittedResidualAdd p with
    | none => simp [had] at h
    | some n =>
      simp only [had, Option.map_some, Option.some.injEq] at h
      subst h
      obtain ⟨hnle, hlen, heval⟩ := isAdmittedResidualAdd_spec p n had
      obtain ⟨fA, hfA, hfA_out, hfA_fr⟩ := tilelangResidualGridAlg_execR R n s
      obtain ⟨σF, hgrid, hOut, _⟩ :=
        residual_add_grid_canonical R n hnle
          (fun i : Fin n => s.readMem ⟨"X"⟩ i.val) (fun i : Fin n => s.readMem ⟨"Y"⟩ i.val)
          (residualDistInit s) (residualDistInit_ranks s)
          (fun i => residualDistInit_X s i.val) (fun i => residualDistInit_Y s i.val)
      have hrun : runTileLangResidualProgram R p n (List.finRange n) (residualDistInit s) = .ok σF := by
        rw [runTileLangResidualProgram_congr R p (residualAddKernel n) n (heval R),
          runTileLangResidualProgram_eq_runGrid]
        exact hgrid
      simp only [tilelangResidualGridFrontend, hlen, hrun, hfA, Option.map_some, Option.some.injEq]
      funext r o
      by_cases hc : r = ⟨"Out"⟩ ∧ o < n
      · obtain ⟨rfl, ho⟩ := hc
        rw [hfA_out o ho]
        simp only [projectVecOut, ho, and_self, ↓reduceIte]
        have hcell := hOut ⟨o, ho⟩
        change _ = MemCell.of .real (readFloat .fp32 (σF.cell (Residual.Tile.addr `Out o)))
        rw [hcell, storeCell_readFloat]
        rfl
      · have hcond : r ≠ ⟨"Out"⟩ ∨ n ≤ o := by
          by_cases hr : r = ⟨"Out"⟩
          · exact Or.inr (Nat.le_of_not_lt fun hlt => hc ⟨hr, hlt⟩)
          · exact Or.inl hr
        rw [hfA_fr r o hcond]
        simp [projectVecOut, hc]

/-- **Headline 5b (Whole-Grid V2.1 `CrossFrontendEquiv`, Residual):**
For EVERY `numBlocks`, EVERY `B > 0` with `numBlocks * B ≤ 2^31`, and EVERY `BlockState s`,
Triton's `numBlocks`-block `VectorAdd` kernel (`residualKernel "X" "Y" "Out" B`) and TileLang's
`residualAddKernel (numBlocks * B)` satisfy frozen V2.1 `CrossFrontendEquiv` at `R = .triv`. -/
theorem residual_grid_crossFrontend_equiv (numBlocks B : Nat) (hB : 0 < B)
    (hn : numBlocks * B ≤ 2 ^ 31) (s : BlockState) :
    CrossFrontendEquiv tritonResidualGridProjection tilelangResidualGridProjection
      (numBlocks, residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B)
      (residualAddKernel (numBlocks * B)) .triv s := by
  have hL : tritonResidualGridProjection.lower (numBlocks, residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B) =
      some (tritonResidualGridAlg (numBlocks * B)) := by
    change (parseTritonResidualBlockSize (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B)).map _ = _
    rw [parseTritonResidualBlockSize_eq B hB]
    rfl
  have hR : tilelangResidualGridProjection.lower (residualAddKernel (numBlocks * B)) =
      some (tilelangResidualGridAlg (numBlocks * B)) := by
    change (isAdmittedResidualAdd (residualAddKernel (numBlocks * B))).map _ = _
    rw [isAdmittedResidualAdd_residualAddKernel _ hn]
    rfl
  obtain ⟨fT, hfT, hfT_out, hfT_fr⟩ := tritonResidualGridAlg_execR .triv (numBlocks * B) s
  obtain ⟨fL, hfL, hfL_out, hfL_fr⟩ := tilelangResidualGridAlg_execR .triv (numBlocks * B) s
  have hInT : tritonResidualGridFrontend.inputs (numBlocks, residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B) =
      [⟨"X"⟩, ⟨"Y"⟩] := (tritonResidualGridProjection.ports _ _ hL).1.symm
  have hOutT : tritonResidualGridFrontend.outputs (numBlocks, residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B) =
      [⟨"Out"⟩] := (tritonResidualGridProjection.ports _ _ hL).2.symm
  refine crossFrontendEquiv_of_execR_agree tritonResidualGridProjection tilelangResidualGridProjection
    (numBlocks, residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B) (residualAddKernel (numBlocks * B)) .triv s
    hL hR hInT hOutT hfT hfL ?_
  intro i off
  have hget : (tritonResidualGridFrontend.outputs
      (numBlocks, residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B)).get i = ⟨"Out"⟩ := by
    simp [hOutT]
  rw [hget]
  by_cases ho : off < numBlocks * B
  · rw [hfT_out off ho, hfL_out off ho]; rfl
  · rw [hfT_fr ⟨"Out"⟩ off (Or.inr (Nat.le_of_not_lt ho)), hfL_fr ⟨"Out"⟩ off (Or.inr (Nat.le_of_not_lt ho))]

/-- Direct link to Triton's landed `Kernel.GridLaunchedOrdinary` (`residual_grid`) and
TileLang's landed `residual_add_grid` (arbitrary permutation schedule `order`) plus `dropout(p = 0)`. -/
theorem residual_grid_agrees_with_ordinary_launch (numBlocks B : Nat) (hB : 0 < B)
    (hn : numBlocks * B ≤ 2 ^ 31) (s : BlockState)
    (training : Bool) (u : Fin (numBlocks * B) → ℝ) (hu : ∀ i, 0 ≤ u i)
    (order : List (Fin (numBlocks * B))) (hnd : order.Nodup) (hcov : ∀ i, i ∈ order) :
    let xs : Fin (numBlocks * B) → ℝ := fun i => s.readMem ⟨"X"⟩ i.val
    let ys : Fin (numBlocks * B) → ℝ := fun i => s.readMem ⟨"Y"⟩ i.val
    (∃ sT, Nonempty (Kernel.GridLaunchedOrdinary
        (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel ⟨[numBlocks]⟩ s sT)) ∧
    ∃ σL, Residual.Tile.runGrid .triv (numBlocks * B) order (residualDistInit s) = .ok σL ∧
      ∀ sT, Kernel.GridLaunchedOrdinary
          (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ B).toAlgKernel ⟨[numBlocks]⟩ s sT →
        ∀ i : Fin (numBlocks * B),
          sT.mem ⟨"Out"⟩ i.val = MemCell.of .real (readFloat .fp32 (σL.cell (Residual.Tile.addr `Out i.val))) ∧
          sT.readMem ⟨"Out"⟩ i.val =
            residualAdd xs (dropout training trainDefaultDropoutP
              (fun j => bernoulliKeep trainDefaultDropoutP (u j)) ys) i := by
  intro xs ys
  obtain ⟨hExT, hAllT⟩ :=
    residual_dropout_zero_grid ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ numBlocks B hB s xs ys training u hu
      (fun _ => rfl) (fun _ => rfl)
  obtain ⟨σL, hRunL, hOutL, _⟩ :=
    residual_add_grid .triv (numBlocks * B) hn xs ys order hnd hcov
      (residualDistInit s) (residualDistInit_ranks s)
      (fun i => residualDistInit_X s i.val) (fun i => residualDistInit_Y s i.val)
  refine ⟨hExT, σL, hRunL, fun sT hLaunch i => ?_⟩
  obtain ⟨hMemT, hRdT, _⟩ := hAllT sT hLaunch
  refine ⟨?_, hRdT i⟩
  rw [hMemT i, hOutL i, storeCell_readFloat]
  simp [RoundingModel.triv, residualAdd_dropout_zero training u hu xs ys]

/-! ## 4. Discriminating universal (`∀ P₂`) negative controls -/

/-- Mutated TileLang residual `Program` replacing `+` with `-` (`bodyWith .sub`),
keeping the exact same prelude, grid, ports, and `TL_ENABLE_FAST_MATH: False`. -/
def residualSubKernel (n : Nat) : Program :=
  { residualAddTemplate with
    definition := .direct ⟨`residual_add, [.required `X, .required `Y], [
      .annotate `X (.list [.integer n]) (.ident `T.float32),
      .annotate `Y (.list [.integer n]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
      .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`b] (bodyWith .sub),
      .ret (.ident `Out)
    ]⟩ }

private theorem residualSubKernel_fastMath (n : Nat) :
    (residualSubKernel n).fastMath = some Bool.false := by
  with_unfolding_all rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem residualSubKernel_tma (n : Nat) :
    (residualSubKernel n).tmaSourcesAccepted = Bool.true := by
  simp [Program.tmaSourcesAccepted, residualSubKernel, residualAddTemplate,
    checkProcedure, hasCopy, bodyWith, binExpr, atB]

open private directOK staticOK launchOK valueOK argOK fits
  callsEmpty argCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
theorem residualSubKernel_accepted (n : Nat) :
    (residualSubKernel n).accepted = Bool.true := by
  have hnc : (residualSubKernel n).noncoherentLoadsAccepted = Bool.true :=
    noncoherentLoadsAccepted_tileLang (residualSubKernel n) rfl
  have htma : (residualSubKernel n).tmaSourcesAccepted = Bool.true := residualSubKernel_tma n
  have hvalInt : ∀ c, valueOK .tileLang c [] (.integer n) = Bool.true := fun _ => by simp [valueOK]
  have hcallsInt : callsEmpty (.integer n) = Bool.false := by simp [callsEmpty]
  have hfits : fits [.pos (.integer n), .keyword `threads (.integer 1)] 1 [`threads] = Bool.true := by
    with_unfolding_all rfl
  have hst1 : staticOK .tileLang
      (.annotate `X (.list [.integer n]) (.ident `T.float32)) = Bool.true := by
    simp [staticOK, valueOK, hvalInt]; decide
  have hst2 : staticOK .tileLang
      (.annotate `Y (.list [.integer n]) (.ident `T.float32)) = Bool.true := by
    simp [staticOK, valueOK, hvalInt]; decide
  have hst3 : staticOK .tileLang
      (.assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)])) = Bool.true := by
    simp only [staticOK, valueOK, argOK, hvalInt, List.attach, List.attachWith, List.pmap,
      List.all, Bool.and_true]
    with_unfolding_all rfl
  have hst4 : ∀ body, staticOK .tileLang
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`b] body) = Bool.false := fun _ => by
    simp [staticOK]
  have hlaunch : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`b] (bodyWith .sub)) = Bool.true := by
    simp only [launchOK, argOK, hvalInt, List.all, List.length, hfits, Bool.or_true, Bool.and_true]
    with_unfolding_all rfl
  unfold Program.accepted
  rw [htma, hnc]
  simp only [Id.run, pure, residualSubKernel, residualAddTemplate,
    directOK, hst1, hst2, hst3, hst4, hlaunch,
    callsEmpty, argCallsEmpty, stmtCallsEmpty, assignedNames, hcallsInt,
    List.takeWhile, List.pmap, List.attach, List.attachWith,
    List.all, List.any, List.map, List.flatMap, List.filterMap, List.drop, List.length,
    List.count, Bool.and_true, Bool.true_and, Bool.not_false, Bool.or_false, Bool.false_or]
  simp only [bodyWith, List.pmap, List.any, List.map]
  with_unfolding_all rfl

theorem parseResidualLen_residualSubKernel (n : Nat) :
    parseResidualLen (residualSubKernel n) = some n := by
  unfold parseResidualLen
  rw [residualSubKernel_fastMath n, residualSubKernel_accepted n]
  have hm : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  simp only [residualSubKernel, residualAddTemplate, hm, beq_self_eq_true,
    Bool.and_self, ↓reduceIte]

open private read from VeriTile.TileLang.DSL.Expr in
private def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read ({ memory := { DistState.single default with cell := fun _ => v },
          names := [], fixed := [], floats := some (.real R) } : Expr.Frame)
    { base := Residual.Tile.addr `X 0, axes := [], dtype := .fp32 }

open private deviceStep assign lookupView from VeriTile.TileLang.DSL.Expr in
theorem residualSubKernel_eval_cta (R : RoundingModel) (n : Nat) (hn : n ≤ 2 ^ 31)
    (b : Fin n) (σ : DistState) (hr : 0 < σ.numRanks) (x y : ℝ)
    (hx : σ.cell (Residual.Tile.addr `X b.val) = .of .fp32 (some x))
    (hy : σ.cell (Residual.Tile.addr `Y b.val) = .of .fp32 (some y)) :
    (residualSubKernel n).evalFloatThread R ⟨0, [b.val]⟩ 0 σ =
      .ok (σ.putCell (Residual.Tile.addr `Out b.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (x - y)))) := by
  have hctx : (residualSubKernel n).kernelContext =
      .ok ⟨[.integer n], [`b], [.integer 1, .integer 1, .integer 1]⟩ := by
    with_unfolding_all rfl
  have halloc : (residualSubKernel n).allocations = .ok [] := by
    with_unfolding_all rfl
  have hsel : ∀ nm : Name,
      Expr.Region.select { base := Residual.Tile.addr nm 0, axes := [⟨n, 1⟩], dtype := .fp32 }
        [.point (b.val : Int)] =
        .ok { base := Residual.Tile.addr nm b.val, axes := [], dtype := .fp32 } := by
    intro nm
    have hb0 : decide ((0 : Int) ≤ (b.val : Int)) = Bool.true := decide_eq_true (Int.natCast_nonneg b.val)
    have hbn : decide ((b.val : Int) < (n : Int)) = Bool.true := decide_eq_true (Int.ofNat_lt.mpr b.isLt)
    unfold Expr.Region.select
    simp only [List.length, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
      hb0, hbn, Bool.and_self, Int.toNat_natCast, Nat.mul_one, Nat.zero_add,
      Residual.Tile.addr, beq_self_eq_true, ↓reduceIte, bind, pure, Except.bind, Except.pure]
  unfold Program.evalFloatThread Program.evalExprThread
  rw [residualSubKernel_accepted n, hctx, halloc]
  have h1 : decide (0 < σ.numRanks) = Bool.true := decide_eq_true hr
  have h2 : decide (b.val < n) = Bool.true := decide_eq_true b.isLt
  have h3 : decide (n ≤ 2 ^ 31) = Bool.true := decide_eq_true hn
  simp only [residualSubKernel, residualAddTemplate,
    h1, h2, h3, Bool.and_true, List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    ↓reduceIte, bind, pure, Except.bind, Except.pure]
  let f0 : Expr.Frame :=
    { memory := σ
      names := [(`b, .integer b.val),
        (`X, .region { base := Residual.Tile.addr `X 0, axes := [⟨n, 1⟩], dtype := .fp32 }),
        (`Y, .region { base := Residual.Tile.addr `Y 0, axes := [⟨n, 1⟩], dtype := .fp32 }),
        (`Out, .region { base := Residual.Tile.addr `Out 0, axes := [⟨n, 1⟩], dtype := .fp32 })]
      fixed := [`X, `Y, `Out, `b]
      floats := some (.real R) }
  have hpre : (do
      let f ← (bodyWith .sub).foldlM Expr.step f0
      pure f.memory : Except String DistState) =
      .ok (σ.putCell (Residual.Tile.addr `Out b.val)
        (Expr.storeCell R (.global 0) .fp32 .fp32 (some (x - y)))) := by
    unfold bodyWith
    simp only [List.foldlM_cons, List.foldlM_nil]
    have hsub : Expr.subscripts f0 [.atIndex (.ident `b)] = .ok [.point (b.val : Int)] := by
      with_unfolding_all rfl
    have hX : Expr.eval f0 (atB `X) = .ok (.float .fp32 (some x)) := by
      have hlk : lookupView f0 `X =
          .ok { base := Residual.Tile.addr `X 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
        with_unfolding_all rfl
      have hread : Expr.eval f0 (atB `X) = readFpCell R (σ.cell (Residual.Tile.addr `X b.val)) := by
        rw [atB, Expr.eval, hlk, hsub]
        simp only [bind, Except.bind, hsel `X]
        with_unfolding_all rfl
      rw [hread, hx]
      with_unfolding_all rfl
    have hY : Expr.eval f0 (atB `Y) = .ok (.float .fp32 (some y)) := by
      have hlk : lookupView f0 `Y =
          .ok { base := Residual.Tile.addr `Y 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
        with_unfolding_all rfl
      have hread : Expr.eval f0 (atB `Y) = readFpCell R (σ.cell (Residual.Tile.addr `Y b.val)) := by
        rw [atB, Expr.eval, hlk, hsub]
        simp only [bind, Except.bind, hsel `Y]
        with_unfolding_all rfl
      rw [hread, hy]
      with_unfolding_all rfl
    have hbin : Expr.eval f0 (binExpr .sub) = .ok (.float .fp32 (some (x - y))) := by
      rw [binExpr, Expr.eval, hX, hY]
      · with_unfolding_all rfl
      all_goals intro h; cases h
    have hlkO : lookupView f0 `Out =
        .ok { base := Residual.Tile.addr `Out 0, axes := [⟨n, 1⟩], dtype := .fp32 } := by
      with_unfolding_all rfl
    simp only [Expr.step, bind, Except.bind, pure, Except.pure, hbin, assign, hlkO, hsub, hsel `Out]
    with_unfolding_all rfl
  exact hpre

/-- **Discriminating Universal (`∀ P₂`) Negative Control 5a (Single-CTA):**
Mutating `+` to `-` in TileLang (`residualSubKernel n`) executes via `Program.evalFloatThread`
to `X[pid] - Y[pid]` and refutes frozen V2.1 `CrossFrontendEquiv` against Triton `residualKernel`
for EVERY `Projection P₂` of `tilelangResidualSingleFrontend` whenever `Y[pid] ≠ 0`. -/
theorem neg_residual_single_sub_not_crossFrontend (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : BlockState) (hp : s.pids 0 < n) (hy : s.readMem ⟨"Y"⟩ (s.pids 0) ≠ 0) :
    ∀ P₂ : Projection tilelangResidualSingleFrontend,
      ¬ CrossFrontendEquiv tritonProjection P₂
          (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1) (residualSubKernel n) .triv s := by
  have hL := tritonProjection_residual1
  obtain ⟨fT, hfT, hfT_out, _, _⟩ :=
    residual_block_run ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1 Nat.zero_lt_one s
      (fun j => s.readMem ⟨"X"⟩ (s.pid * 1 + j.val))
      (fun j => s.readMem ⟨"Y"⟩ (s.pid * 1 + j.val))
      (fun _ => rfl) (fun _ => rfl)
  have hfT_R : execR .triv (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1).toAlgKernel s = some fT := by
    rw [execR_triv]; exact hfT
  let b : Fin n := ⟨s.pids 0, hp⟩
  have hsub := residualSubKernel_eval_cta .triv n hn b (residualDistInit s) (residualDistInit_ranks s)
    (s.readMem ⟨"X"⟩ (s.pids 0)) (s.readMem ⟨"Y"⟩ (s.pids 0))
    (residualDistInit_X s (s.pids 0)) (residualDistInit_Y s (s.pids 0))
  let fL : BlockState :=
    { s with
      mem := fun r o =>
        if r = ⟨"Out"⟩ ∧ o = s.pids 0 then
          MemCell.of .real (some (s.readMem ⟨"X"⟩ (s.pids 0) - s.readMem ⟨"Y"⟩ (s.pids 0)))
        else s.mem r o }
  have hRunR : tilelangResidualSingleFrontend.run (residualSubKernel n) .triv s = some fL := by
    simp only [tilelangResidualSingleFrontend, parseResidualLen_residualSubKernel n, if_pos hp]
    rw [show (residualSubKernel n).evalFloatThread .triv ⟨0, [s.pids 0]⟩ 0 (residualDistInit s) =
        .ok ((residualDistInit s).putCell (Residual.Tile.addr `Out b.val)
          (Expr.storeCell .triv (.global 0) .fp32 .fp32
            (some (s.readMem ⟨"X"⟩ (s.pids 0) - s.readMem ⟨"Y"⟩ (s.pids 0))))) from hsub]
    simp only [Option.some.injEq]
    congr 1
    funext r o
    by_cases hc : r = ⟨"Out"⟩ ∧ o = s.pids 0
    · obtain ⟨rfl, rfl⟩ := hc
      simp only [and_self, ↓reduceIte, DistState.putCell, b, Function.update_self,
        storeCell_readFloat]
      rfl
    · simp [hc]
  have hOutT : tritonFrontend.outputs (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1) = [⟨"Out"⟩] :=
    (tritonProjection.ports _ _ hL).2.symm
  have hidx : 0 < (tritonFrontend.outputs (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1)).length := by
    rw [hOutT]; decide
  have hget : (tritonFrontend.outputs (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1)).get ⟨0, hidx⟩ = ⟨"Out"⟩ := by
    simp [hOutT]
  refine not_crossFrontendEquiv_of_run_disagree tritonProjection
    (residualKernel ⟨"X"⟩ ⟨"Y"⟩ ⟨"Out"⟩ 1) (residualSubKernel n) .triv s hL hfT_R hRunR
    ⟨0, hidx⟩ (s.pids 0) ?_
  rw [hget]
  have h0 := hfT_out ⟨0, Nat.zero_lt_one⟩
  simp only [BlockState.pid, Nat.mul_one, Nat.add_zero, residualAdd, residualAddScalar] at h0
  rw [h0]
  simp only [fL, and_self, ↓reduceIte]
  intro heq
  have hval := congrArg (fun c => c.readAs .real) heq
  simp [MemCell.readAs, MemCell.of] at hval
  have hreal := Option.some.inj hval
  exact hy (by linarith)

#axiomsClean tilelangResidualSingleProjection
#axiomsClean residual_single_crossFrontend_equiv
#axiomsClean tritonResidualGridProjection
#axiomsClean tilelangResidualGridProjection
#axiomsClean residual_grid_crossFrontend_equiv
#axiomsClean residual_grid_agrees_with_ordinary_launch
#axiomsClean neg_residual_single_sub_not_crossFrontend

end
end VeriTile.Bench.NanoGPT.Equiv.Batch1.Residual
