import bench.nanogpt.equiv.Batch1.Common
import bench.nanogpt.gelu.triton.Grid
import bench.nanogpt.gelu.tilelang.Correct
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # NanoGPT Batch-1 Family 4: Exact-erf GELU (`Triton ≡ TileLang`, #222 / #211)

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` for BOTH **forward** and **backward**
exact-erf GELU between:
- **Triton:** `GELU.Triton.Source.gelu_forward` and `GELU.Triton.Source.gelu_backward`
  (`bench/nanogpt/gelu/triton/Kernels.lean`, `Grid.lean`), projected directly through the
  public `VeriTile.Equiv.CrossFrontend.tritonProjection`, and
- **TileLang:** `GELU.TileLang.forwardBound n` and `GELU.TileLang.backwardBound n`
  (`bench/nanogpt/gelu/tilelang/Kernels.lean`, `Correct.lean`), executed directly through
  `Program.evalFloatThread` with ZERO tag dispatch or hand-copied expected values.

Covers:
1. **Forward V2.1 `CrossFrontendEquiv`** (`gelu_forward_crossFrontend_equiv`) + whole-grid
   agreement (`gelu_forward_grid_equiv`) linking Triton `forward_grid` (`GridLaunchedOrdinary`)
   with TileLang `forward_grid_schedule` (arbitrary CTA permutation).
2. **Backward V2.1 `CrossFrontendEquiv`** (`gelu_backward_crossFrontend_equiv`) + whole-grid
   agreement (`gelu_backward_grid_equiv`) linking Triton `backward_grid` with TileLang
   `backward_grid_schedule` (and exact derivative `dy * deriv forward x`).
3. **Discriminating universal (`∀ P₂`) negative control**
   (`neg_gelu_backward_drop_density_not_crossFrontend`): dropping the density term `x * density`
   in the quoted TileLang AST (`backwardDropDensityBound n`, using `backwardOutExpr false`)
   executes via `Program.evalFloatThread` to `dy * normalCdf x` and refutes
   `CrossFrontendEquiv` for EVERY `Projection P₂` whenever `x ≠ 0` and `dy ≠ 0`.

Claim boundary: exact real arithmetic (`RoundingModel.triv`); no IEEE-754 ULP bound
(tracked separately in #1677–#1691) and no GPU execution. -/
namespace VeriTile.Bench.NanoGPT.Equiv.Batch1.GELU

open Lean VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.NanoGPT.GELU
open VeriTile.Bench.NanoGPT.GELU.Triton
open VeriTile.Bench.NanoGPT.GELU.TileLang
open VeriTile.Bench.NanoGPT.Equiv.Batch1

noncomputable section
set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

/-! ## 1. AST parsers and `DistState` initializers -/

/-- Extract the 1D vector length `n` from a direct TileLang GELU forward `Program` AST. -/
def parseGeluFwdLen (p : Program) : Option Nat :=
  if p.mode == .tileLang && p.fastMath == some Bool.false && p.accepted then
    match p.definition with
    | .direct proc =>
      match proc.body with
      | [ .annotate `X (.list [.integer n]) (.ident `T.float32),
          .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer n2]), .pos (.ident `T.float32)]),
          .kernel [.pos (.integer n3), .keyword `threads (.integer 1)] [`i] _,
          .ret (.ident `Out) ] =>
        if n == n2 && n == n3 then some n else none
      | _ => none
    | _ => none
  else none

/-- Extract the 1D vector length `n` from a direct TileLang GELU backward `Program` AST. -/
def parseGeluBwdLen (p : Program) : Option Nat :=
  if p.mode == .tileLang && p.fastMath == some Bool.false && p.accepted then
    match p.definition with
    | .direct proc =>
      match proc.body with
      | [ .annotate `X (.list [.integer n]) (.ident `T.float32),
          .annotate `DY (.list [.integer n2]) (.ident `T.float32),
          .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
          .assign (.variable `DX) (.call `T.empty [.pos (.list [.integer n3]), .pos (.ident `T.float32)]),
          .kernel [.pos (.integer n4), .keyword `threads (.integer 1)] [`i] _,
          .ret (.ident `DX) ] =>
        if n == n2 && n == n3 && n == n4 then some n else none
      | _ => none
    | _ => none
  else none

theorem parseGeluFwdLen_forwardBound (n : Nat) :
    parseGeluFwdLen (forwardBound n) = some n := by
  unfold parseGeluFwdLen
  rw [forwardBound_fastMath n, forwardBound_accepted n]
  have hm : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  simp only [forwardBound, forwardKernel, hm, beq_self_eq_true, Bool.and_self, ↓reduceIte]

theorem parseGeluBwdLen_backwardBound (n : Nat) :
    parseGeluBwdLen (backwardBound n) = some n := by
  unfold parseGeluBwdLen
  rw [backwardBound_fastMath n, backwardBound_accepted n]
  have hm : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  simp only [backwardBound, backwardKernel, hm, beq_self_eq_true, Bool.and_self, ↓reduceIte]

/-- Rank-0 `DistState` populating `X[i]` from `BlockState s` as `.fp32` cells. -/
def geluFwdDistInit (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space == .global 0 && a.region == ⟨(`X).toString⟩ then
        .of .fp32 (some (s.readMem ⟨"X"⟩ a.offset))
      else .of .fp32 (some 0) }

/-- Rank-0 `DistState` populating `X[i]`, `DY[i]` from `BlockState s` and host constants
`Consts[0] = log2e`, `Consts[1] = Real.pi` as `.fp32` cells. -/
def geluBwdDistInit (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun a =>
      if a.space == .global 0 && a.region == ⟨(`X).toString⟩ then
        .of .fp32 (some (s.readMem ⟨"X"⟩ a.offset))
      else if a.space == .global 0 && a.region == ⟨(`DY).toString⟩ then
        .of .fp32 (some (s.readMem ⟨"DY"⟩ a.offset))
      else if a.space == .global 0 && a.region == ⟨(`Consts).toString⟩ then
        if a.offset == 0 then .of .fp32 (some log2e)
        else if a.offset == 1 then .of .fp32 (some Real.pi)
        else .of .fp32 (some 0)
      else .of .fp32 (some 0) }

theorem geluFwdDistInit_ranks (s : BlockState) : 0 < (geluFwdDistInit s).numRanks := Nat.zero_lt_one
theorem geluBwdDistInit_ranks (s : BlockState) : 0 < (geluBwdDistInit s).numRanks := Nat.zero_lt_one

private theorem name_DY_ne_X : (`DY).toString ≠ (`X).toString :=
  simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
private theorem name_Consts_ne_X : (`Consts).toString ≠ (`X).toString :=
  simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)
private theorem name_Consts_ne_DY : (`Consts).toString ≠ (`DY).toString :=
  simpleName_toString_ne (by decide) (by decide) (by decide) (by decide)

theorem geluFwdDistInit_X (s : BlockState) (i : Nat) :
    (geluFwdDistInit s).cell (GELU.TileLang.addr `X i) = .of .fp32 (some (s.readMem ⟨"X"⟩ i)) := by
  simp [geluFwdDistInit, GELU.TileLang.addr]

theorem geluBwdDistInit_X (s : BlockState) (i : Nat) :
    (geluBwdDistInit s).cell (GELU.TileLang.addr `X i) = .of .fp32 (some (s.readMem ⟨"X"⟩ i)) := by
  simp [geluBwdDistInit, GELU.TileLang.addr]

theorem geluBwdDistInit_DY (s : BlockState) (i : Nat) :
    (geluBwdDistInit s).cell (GELU.TileLang.addr `DY i) = .of .fp32 (some (s.readMem ⟨"DY"⟩ i)) := by
  simp [geluBwdDistInit, GELU.TileLang.addr, name_DY_ne_X]

theorem geluBwdDistInit_log2e (s : BlockState) :
    (geluBwdDistInit s).cell (GELU.TileLang.addr `Consts 0) = .of .fp32 (some log2e) := by
  simp [geluBwdDistInit, GELU.TileLang.addr, name_Consts_ne_X, name_Consts_ne_DY]

theorem geluBwdDistInit_pi (s : BlockState) :
    (geluBwdDistInit s).cell (GELU.TileLang.addr `Consts 1) = .of .fp32 (some Real.pi) := by
  simp [geluBwdDistInit, GELU.TileLang.addr, name_Consts_ne_X, name_Consts_ne_DY]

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

/-! ## 2. Forward GELU: AST-driven `FrontendSemantics`, `Projection`, and V2.1 `CrossFrontendEquiv` -/

/-- AST-driven TileLang GELU forward `FrontendSemantics`: executes `p.evalFloatThread`
directly on CTA `s.pids 0` (ZERO tag dispatch). -/
def tilelangGeluFwdFrontend : FrontendSemantics Program where
  inputs _ := [⟨"X"⟩]
  outputs _ := [⟨"Out"⟩]
  run p R s :=
    match parseGeluFwdLen p with
    | none => none
    | some n =>
      if s.pids 0 < n then
        match p.evalFloatThread R ⟨0, [s.pids 0]⟩ 0 (geluFwdDistInit s) with
        | .ok σ' =>
          some { s with
            mem := fun r o =>
              if r = ⟨"Out"⟩ ∧ o = s.pids 0 then
                MemCell.of .real (readFloat .fp32 (σ'.cell (GELU.TileLang.addr `Out (s.pids 0))))
              else s.mem r o }
        | .error _ => none
      else none

/-- Scalar `.real` `Op` expression for exact-erf GELU forward `x * normalCdf x`. -/
def geluFwdOp (xOp : Op .real []) : Op .real [] :=
  .mul .real .nil xOp
    (.div .real .nil
      (.add .real .nil (.const 1) (.erf (.div .real .nil xOp (.sqrt (.const 2)))))
      (.const 2))

theorem evalOpR_geluFwdOp (R : RoundingModel) (xOp : Op .real []) (s : BlockState) (v : ℝ)
    (hx : evalOpR R xOp s = some (Tile.scalar (some v))) :
    evalOpR R (geluFwdOp xOp) s = some (Tile.scalar (some (forward v))) := by
  have hc1 : evalOpR R (.const (1 : ℝ)) s = some (Tile.scalar (some 1)) := by unfold evalOpR; rfl
  have hc2 : evalOpR R (.const (2 : ℝ)) s = some (Tile.scalar (some 2)) := by unfold evalOpR; rfl
  have hsqrt : evalOpR R (.sqrt (.const 2)) s = some (Tile.scalar (some (Real.sqrt 2))) := by
    conv_lhs => unfold evalOpR
    rw [hc2]; rfl
  have hdiv1 : evalOpR R (.div .real .nil xOp (.sqrt (.const 2))) s =
      some (Tile.scalar (some (v / Real.sqrt 2))) := by
    conv_lhs => unfold evalOpR
    rw [hx, hsqrt]; rfl
  have herf : evalOpR R (.erf (.div .real .nil xOp (.sqrt (.const 2)))) s =
      some (Tile.scalar (some (VeriTile.Math.realErf (v / Real.sqrt 2)))) := by
    conv_lhs => unfold evalOpR
    rw [hdiv1]; rfl
  have hadd : evalOpR R (.add .real .nil (.const 1) (.erf (.div .real .nil xOp (.sqrt (.const 2))))) s =
      some (Tile.scalar (some (1 + VeriTile.Math.realErf (v / Real.sqrt 2)))) := by
    conv_lhs => unfold evalOpR
    rw [hc1, herf]; rfl
  have hcdf : evalOpR R (.div .real .nil
      (.add .real .nil (.const 1) (.erf (.div .real .nil xOp (.sqrt (.const 2))))) (.const 2)) s =
      some (Tile.scalar (some (normalCdf v))) := by
    conv_lhs => unfold evalOpR
    rw [hadd, hc2]; rfl
  unfold geluFwdOp
  conv_lhs => unfold evalOpR
  rw [hx, hcdf]
  simp only [bind, Option.bind, Tile.bop, NumericDType.mul, WithBot.realMul, Tile.scalar,
    forward_eq]
  rfl

/-- Lowered `AlgKernel` for TileLang GELU forward (`n ≤ 2^31`). -/
def tilelangGeluFwdAlg (n : Nat) : AlgKernel where
  inputs := [⟨"X"⟩]
  outputs := [⟨"Out"⟩]
  body :=
    [ .ifThenElse (.lt .nat .nil (.programId 0) (.constNat n))
        [ .store .real [] (.region ⟨"Out"⟩ (.programId 0))
            (roundVia .fp32 (geluFwdOp (.load .real (.region ⟨"X"⟩ (.programId 0)) .none))) .none ]
        [ failStmt ] ]

theorem tilelangGeluFwdAlg_execR_lt (R : RoundingModel) (n : Nat) (s : BlockState)
    (hp : s.pids 0 < n) :
    ∃ f, execR R (tilelangGeluFwdAlg n) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"Out"⟩ ∧ o = s.pids 0 then
          MemCell.of .real (some (R.round .fp32 (forward (s.readMem ⟨"X"⟩ (s.pids 0)))))
        else s.mem r o := by
  have hpid : evalOpR R (.programId 0) s = some (Tile.scalar (s.pids 0)) := by unfold evalOpR; rfl
  have hloadX := evalOpR_load_real R ⟨"X"⟩ (.programId 0) s (s.pids 0) hpid
  have hfwd := evalOpR_geluFwdOp R _ s _ hloadX
  have hrv := evalOpR_roundVia R .fp32 _ s _ hfwd
  have hcond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat n)) s =
      some (Tile.scalar Bool.true) := by
    have h2 : evalOpR R (.constNat n) s = some (Tile.scalar n) := by unfold evalOpR; rfl
    conv_lhs => unfold evalOpR
    rw [hpid, h2]
    simp only [bind, Option.bind, Tile.cop, ComparableDType.lt,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]
    congr 1; ext ⟨⟩; simp [hp]
  have hstore := stepStmtR_store_real R ⟨"Out"⟩ (.programId 0) _ s (s.pids 0) _ hpid hrv
  refine ⟨s.writeMemTyped .real ⟨"Out"⟩ (s.pids 0)
    (some (R.round .fp32 (forward (s.readMem ⟨"X"⟩ (s.pids 0))))), ?_, ?_⟩
  · unfold execR tilelangGeluFwdAlg stepStmtsR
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

theorem tilelangGeluFwdAlg_execR_ge (R : RoundingModel) (n : Nat) (s : BlockState)
    (hp : ¬ s.pids 0 < n) :
    execR R (tilelangGeluFwdAlg n) s = none := by
  have hpid : evalOpR R (.programId 0) s = some (Tile.scalar (s.pids 0)) := by unfold evalOpR; rfl
  have h2 : evalOpR R (.constNat n) s = some (Tile.scalar n) := by unfold evalOpR; rfl
  have hcond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat n)) s =
      some (Tile.scalar Bool.false) := by
    conv_lhs => unfold evalOpR
    rw [hpid, h2]
    simp only [bind, Option.bind, Tile.cop, ComparableDType.lt,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]
    congr 1; ext ⟨⟩; simp [hp]
  unfold execR tilelangGeluFwdAlg stepStmtsR
  conv_lhs => unfold stepStmtR
  rw [hcond]
  simp only [bind, Option.bind, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
    stepStmtsR, stepStmtR_failStmt]

/-- Structural AST recognizer for admitted TileLang GELU forward `Program`s. -/
def isAdmittedGeluFwd (p : Program) : Option Nat :=
  open Classical in
  if p.mode = .tileLang ∧ p.fastMath = some Bool.false ∧ p.accepted = Bool.true then
    match parseGeluFwdLen p with
    | some n =>
      if p.definition = (forwardBound n).definition ∧ n ≤ 2 ^ 31 then some n
      else none
    | none => none
  else none

theorem isAdmittedGeluFwd_spec (p : Program) (n : Nat) (h : isAdmittedGeluFwd p = some n) :
    n ≤ 2 ^ 31 ∧ parseGeluFwdLen p = some n ∧
    ∀ R cta t σ, p.evalFloatThread R cta t σ = (forwardBound n).evalFloatThread R cta t σ := by
  unfold isAdmittedGeluFwd at h
  by_cases hhdr : p.mode = .tileLang ∧ p.fastMath = some Bool.false ∧ p.accepted = Bool.true
  · rw [if_pos hhdr] at h
    obtain ⟨hm, _, ha⟩ := hhdr
    cases hlen : parseGeluFwdLen p with
    | none => simp [hlen] at h
    | some n' =>
      rw [hlen] at h
      dsimp only at h
      by_cases hcond : p.definition = (forwardBound n').definition ∧ n' ≤ 2 ^ 31
      · rw [if_pos hcond] at h
        have hne : n = n' := (Option.some.inj h).symm
        subst hne
        obtain ⟨hdef, hnle⟩ := hcond
        refine ⟨hnle, rfl, ?_⟩
        intro R cta t σ
        exact evalFloatThread_of_same_fields p (forwardBound n)
          hm (ha.trans (forwardBound_accepted n).symm) hdef R cta t σ
      · rw [if_neg hcond] at h; cases h
  · rw [if_neg hhdr] at h; cases h

theorem isAdmittedGeluFwd_forwardBound (n : Nat) (hn : n ≤ 2 ^ 31) :
    isAdmittedGeluFwd (forwardBound n) = some n := by
  unfold isAdmittedGeluFwd
  have hhdr : (forwardBound n).mode = .tileLang ∧
      (forwardBound n).fastMath = some Bool.false ∧
      (forwardBound n).accepted = Bool.true :=
    ⟨rfl, forwardBound_fastMath n, forwardBound_accepted n⟩
  rw [if_pos hhdr, parseGeluFwdLen_forwardBound n]
  dsimp only
  rw [if_pos ⟨rfl, hn⟩]

/-- Genuine AST-driven `Projection` for TileLang GELU forward, proving `adequate` against
`GELU.TileLang.forward_eval` for EVERY `p : Program`, EVERY `R`, and EVERY `s`. -/
def tilelangGeluFwdProjection : Projection tilelangGeluFwdFrontend where
  lower p := (isAdmittedGeluFwd p).map tilelangGeluFwdAlg
  ports p k h := by
    cases had : isAdmittedGeluFwd p with
    | none => simp [had] at h
    | some n =>
      simp only [had, Option.map_some, Option.some.injEq] at h
      subst h
      exact ⟨rfl, rfl⟩
  adequate p k h R s := by
    cases had : isAdmittedGeluFwd p with
    | none => simp [had] at h
    | some n =>
      simp only [had, Option.map_some, Option.some.injEq] at h
      subst h
      obtain ⟨hnle, hlen, heval⟩ := isAdmittedGeluFwd_spec p n had
      simp only [tilelangGeluFwdFrontend, hlen]
      by_cases hp : s.pids 0 < n
      · obtain ⟨f, hf, hfmem⟩ := tilelangGeluFwdAlg_execR_lt R n s hp
        rw [hf, if_pos hp, heval]
        let i : Fin n := ⟨s.pids 0, hp⟩
        have hcta := forward_eval R n hnle (geluFwdDistInit s) (geluFwdDistInit_ranks s) i
          (s.readMem ⟨"X"⟩ (s.pids 0)) (geluFwdDistInit_X s (s.pids 0))
        change some f.mem = _
        rw [show (forwardBound n).evalFloatThread R ⟨0, [s.pids 0]⟩ 0 (geluFwdDistInit s) =
            .ok ((geluFwdDistInit s).putCell (GELU.TileLang.addr `Out i.val)
              (Expr.storeCell R (.global 0) .fp32 .fp32
                (some (forward (s.readMem ⟨"X"⟩ (s.pids 0)))))) from hcta]
        simp only [Option.map_some, Option.some.injEq]
        rw [hfmem]
        funext r o
        by_cases hc : r = ⟨"Out"⟩ ∧ o = s.pids 0
        · obtain ⟨rfl, rfl⟩ := hc
          simp only [and_self, ↓reduceIte, DistState.putCell, i, Function.update_self,
            storeCell_readFloat]
        · simp only [hc, ↓reduceIte]
      · rw [tilelangGeluFwdAlg_execR_ge R n s hp, if_neg hp]

theorem tritonProjection_geluFwd :
    tritonProjection.lower (Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩) =
      some (Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩).toAlgKernel := by
  change (Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩).toAlgorithm?.toOption = _
  rw [forward_projects]
  rfl

/-- **Headline 4a (Forward GELU V2.1 `CrossFrontendEquiv`):**
Public `VeriTile.Equiv.CrossFrontend.tritonProjection` on `Source.gelu_forward "X" "Out"` and
AST-driven `tilelangGeluFwdProjection` on `GELU.TileLang.forwardBound n` satisfy frozen V2.1
`CrossFrontendEquiv` at `R = .triv` for EVERY `n ≤ 2^31` and EVERY `BlockState s` with
`s.pids 0 < n`. -/
theorem gelu_forward_crossFrontend_equiv (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : BlockState) (hp : s.pids 0 < n) :
    CrossFrontendEquiv tritonProjection tilelangGeluFwdProjection
      (Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩) (forwardBound n) .triv s := by
  have hL := tritonProjection_geluFwd
  have hR : tilelangGeluFwdProjection.lower (forwardBound n) = some (tilelangGeluFwdAlg n) := by
    change (isAdmittedGeluFwd (forwardBound n)).map tilelangGeluFwdAlg = _
    rw [isAdmittedGeluFwd_forwardBound n hn]; rfl
  have hxVal : s.readMemValue .real ⟨"X"⟩ (s.pids 0) = some (s.readMem ⟨"X"⟩ (s.pids 0)) := by
    rw [BlockState.readMemValue_real]
  obtain ⟨fT, hfT, hfT_mem⟩ := forward_exec ⟨"X"⟩ ⟨"Out"⟩ s (s.readMem ⟨"X"⟩ (s.pids 0)) hxVal
  have hfT_R : execR .triv (Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩).toAlgKernel s = some fT := by
    rw [execR_triv]; exact hfT
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangGeluFwdAlg_execR_lt .triv n s hp
  have hInT : tritonFrontend.inputs (Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩) = [⟨"X"⟩] :=
    (tritonProjection.ports _ _ hL).1.symm
  have hOutT : tritonFrontend.outputs (Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩) = [⟨"Out"⟩] :=
    (tritonProjection.ports _ _ hL).2.symm
  refine crossFrontendEquiv_of_execR_agree tritonProjection tilelangGeluFwdProjection
    (Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩) (forwardBound n) .triv s hL hR hInT hOutT hfT_R hfL ?_
  intro i off
  have hget : (tritonFrontend.outputs (Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩)).get i = ⟨"Out"⟩ := by
    simp [hOutT]
  rw [hget, hfT_mem, hfL_mem]
  by_cases hoff : off = s.pids 0
  · subst hoff
    simpa [RoundingModel.triv] using writeMemTyped_real_hit s ⟨"Out"⟩ (s.pids 0) (forward (s.readMem ⟨"X"⟩ (s.pids 0)))
  · rw [writeMemTyped_real_miss s ⟨"Out"⟩ ⟨"Out"⟩ (s.pids 0) off _ (Or.inr hoff)]
    simp [hoff]

/-- Whole-grid forward GELU agreement linking Triton `GELU.Triton.forward_grid`
(`Kernel.GridLaunchedOrdinary`) with TileLang `GELU.TileLang.forward_grid_schedule`
under ANY permutation schedule `sched`. -/
theorem gelu_forward_grid_equiv (n : Nat) (hn : n ≤ 2 ^ 31) (s : BlockState)
    (sched : List (Fin n)) (hnd : sched.Nodup) (hcov : ∀ j : Fin n, j ∈ sched) :
    (∃ sT, Nonempty (Kernel.GridLaunchedOrdinary (Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩).toAlgKernel ⟨[n]⟩ s sT)) ∧
    ∃ σL, runForwardSchedule .triv n sched (geluFwdDistInit s) = .ok σL ∧
      ∀ sT, Kernel.GridLaunchedOrdinary (Source.gelu_forward ⟨"X"⟩ ⟨"Out"⟩).toAlgKernel ⟨[n]⟩ s sT →
        ∀ j : Fin n,
          sT.mem ⟨"Out"⟩ j.val = MemCell.of .real (readFloat .fp32 (σL.cell (GELU.TileLang.addr `Out j.val))) := by
  let xs : Fin n → ℝ := fun j => s.readMem ⟨"X"⟩ j.val
  obtain ⟨hExT, hAllT⟩ := forward_grid ⟨"X"⟩ ⟨"Out"⟩ n s xs
    (fun j => by rw [BlockState.readMemValue_real])
  obtain ⟨σL, hRunL, hOutL, _⟩ := forward_grid_schedule .triv n hn sched hnd hcov
    (geluFwdDistInit s) (geluFwdDistInit_ranks s) xs (fun j => geluFwdDistInit_X s j.val)
  refine ⟨hExT, σL, hRunL, fun sT hLaunch j => ?_⟩
  obtain ⟨hMemT, _, _⟩ := hAllT sT hLaunch
  rw [hMemT j, hOutL j, storeCell_readFloat]
  rfl

/-! ## 3. Backward GELU: AST-driven `FrontendSemantics`, `Projection`, and V2.1 `CrossFrontendEquiv` -/

/-- AST-driven TileLang GELU backward `FrontendSemantics`: executes `p.evalFloatThread`
directly on CTA `s.pids 0` with host constants `Consts = [log2e, π]` (ZERO tag dispatch). -/
def tilelangGeluBwdFrontend : FrontendSemantics Program where
  inputs _ := [⟨"X"⟩, ⟨"DY"⟩]
  outputs _ := [⟨"DX"⟩]
  run p R s :=
    match parseGeluBwdLen p with
    | none => none
    | some n =>
      if s.pids 0 < n then
        match p.evalFloatThread R ⟨0, [s.pids 0]⟩ 0 (geluBwdDistInit s) with
        | .ok σ' =>
          some { s with
            mem := fun r o =>
              if r = ⟨"DX"⟩ ∧ o = s.pids 0 then
                MemCell.of .real (readFloat .fp32 (σ'.cell (GELU.TileLang.addr `DX (s.pids 0))))
              else s.mem r o }
        | .error _ => none
      else none

/-- Scalar `.real` `Op` expression for exact-erf GELU backward `dy * (cdf + x * density)`. -/
def geluBwdOp (xOp dyOp : Op .real []) : Op .real [] :=
  let cdfOp : Op .real [] :=
    .div .real .nil
      (.add .real .nil (.const 1) (.erf (.div .real .nil xOp (.sqrt (.const 2)))))
      (.const 2)
  let densOp : Op .real [] :=
    .div .real .nil
      (.exp (.div .real .nil (.negFloat .real (.mul .real .nil xOp xOp)) (.const 2)))
      (.sqrt (.mul .real .nil (.const 2) (.const Real.pi)))
  .mul .real .nil dyOp (.add .real .nil cdfOp (.mul .real .nil xOp densOp))

theorem evalOpR_geluBwdOp (R : RoundingModel) (xOp dyOp : Op .real []) (s : BlockState) (v g : ℝ)
    (hx : evalOpR R xOp s = some (Tile.scalar (some v)))
    (hg : evalOpR R dyOp s = some (Tile.scalar (some g))) :
    evalOpR R (geluBwdOp xOp dyOp) s = some (Tile.scalar (some (backward v g))) := by
  have hc1 : evalOpR R (.const (1 : ℝ)) s = some (Tile.scalar (some 1)) := by unfold evalOpR; rfl
  have hc2 : evalOpR R (.const (2 : ℝ)) s = some (Tile.scalar (some 2)) := by unfold evalOpR; rfl
  have hpi : evalOpR R (.const Real.pi) s = some (Tile.scalar (some Real.pi)) := by unfold evalOpR; rfl
  have hsqrt2 : evalOpR R (.sqrt (.const 2)) s = some (Tile.scalar (some (Real.sqrt 2))) := by
    conv_lhs => unfold evalOpR
    rw [hc2]; rfl
  have hdiv1 : evalOpR R (.div .real .nil xOp (.sqrt (.const 2))) s =
      some (Tile.scalar (some (v / Real.sqrt 2))) := by
    conv_lhs => unfold evalOpR
    rw [hx, hsqrt2]; rfl
  have herf : evalOpR R (.erf (.div .real .nil xOp (.sqrt (.const 2)))) s =
      some (Tile.scalar (some (VeriTile.Math.realErf (v / Real.sqrt 2)))) := by
    conv_lhs => unfold evalOpR
    rw [hdiv1]; rfl
  have hadd1 : evalOpR R (.add .real .nil (.const 1) (.erf (.div .real .nil xOp (.sqrt (.const 2))))) s =
      some (Tile.scalar (some (1 + VeriTile.Math.realErf (v / Real.sqrt 2)))) := by
    conv_lhs => unfold evalOpR
    rw [hc1, herf]; rfl
  have hcdf : evalOpR R (.div .real .nil
      (.add .real .nil (.const 1) (.erf (.div .real .nil xOp (.sqrt (.const 2))))) (.const 2)) s =
      some (Tile.scalar (some (normalCdf v))) := by
    conv_lhs => unfold evalOpR
    rw [hadd1, hc2]; rfl
  have hsq : evalOpR R (.mul .real .nil xOp xOp) s = some (Tile.scalar (some (v * v))) := by
    conv_lhs => unfold evalOpR
    rw [hx]; rfl
  have hneg : evalOpR R (.negFloat .real (.mul .real .nil xOp xOp)) s =
      some (Tile.scalar (some (-(v * v)))) := by
    conv_lhs => unfold evalOpR
    erw [hsq]; rfl
  have hdiv2 : evalOpR R (.div .real .nil (.negFloat .real (.mul .real .nil xOp xOp)) (.const 2)) s =
      some (Tile.scalar (some (-(v * v) / 2))) := by
    conv_lhs => unfold evalOpR
    erw [hneg, hc2]; rfl
  have hexp : evalOpR R (.exp (.div .real .nil (.negFloat .real (.mul .real .nil xOp xOp)) (.const 2))) s =
      some (Tile.scalar (some (Real.exp (-(v * v) / 2)))) := by
    conv_lhs => unfold evalOpR
    erw [hdiv2]; rfl
  have h2pi : evalOpR R (.mul .real .nil (.const 2) (.const Real.pi)) s =
      some (Tile.scalar (some (2 * Real.pi))) := by
    conv_lhs => unfold evalOpR
    rw [hc2, hpi]; rfl
  have hsqrt2pi : evalOpR R (.sqrt (.mul .real .nil (.const 2) (.const Real.pi))) s =
      some (Tile.scalar (some (Real.sqrt (2 * Real.pi)))) := by
    conv_lhs => unfold evalOpR
    rw [h2pi]; rfl
  have hdens : evalOpR R (.div .real .nil
      (.exp (.div .real .nil (.negFloat .real (.mul .real .nil xOp xOp)) (.const 2)))
      (.sqrt (.mul .real .nil (.const 2) (.const Real.pi)))) s =
      some (Tile.scalar (some (normalDensity v))) := by
    conv_lhs => unfold evalOpR
    rw [hexp, hsqrt2pi]
    simp only [bind, Option.bind, Tile.bop, NumericDType.div, WithBot.realDiv, Tile.scalar,
      normalDensity, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2)]
    rfl
  have hxdens : evalOpR R (.mul .real .nil xOp
      (.div .real .nil
        (.exp (.div .real .nil (.negFloat .real (.mul .real .nil xOp xOp)) (.const 2)))
        (.sqrt (.mul .real .nil (.const 2) (.const Real.pi))))) s =
      some (Tile.scalar (some (v * normalDensity v))) := by
    conv_lhs => unfold evalOpR
    rw [hx, hdens]; rfl
  have hsum : evalOpR R (.add .real .nil
      (.div .real .nil (.add .real .nil (.const 1) (.erf (.div .real .nil xOp (.sqrt (.const 2))))) (.const 2))
      (.mul .real .nil xOp
        (.div .real .nil
          (.exp (.div .real .nil (.negFloat .real (.mul .real .nil xOp xOp)) (.const 2)))
          (.sqrt (.mul .real .nil (.const 2) (.const Real.pi)))))) s =
      some (Tile.scalar (some (normalCdf v + v * normalDensity v))) := by
    conv_lhs => unfold evalOpR
    rw [hcdf, hxdens]; rfl
  unfold geluBwdOp
  conv_lhs => unfold evalOpR
  rw [hg, hsum]
  simp only [bind, Option.bind, Tile.bop, NumericDType.mul, WithBot.realMul, Tile.scalar, backward]
  rfl

/-- Lowered `AlgKernel` for TileLang GELU backward (`n ≤ 2^31`). -/
def tilelangGeluBwdAlg (n : Nat) : AlgKernel where
  inputs := [⟨"X"⟩, ⟨"DY"⟩]
  outputs := [⟨"DX"⟩]
  body :=
    [ .ifThenElse (.lt .nat .nil (.programId 0) (.constNat n))
        [ .store .real [] (.region ⟨"DX"⟩ (.programId 0))
            (roundVia .fp32 (geluBwdOp
              (.load .real (.region ⟨"X"⟩ (.programId 0)) .none)
              (.load .real (.region ⟨"DY"⟩ (.programId 0)) .none))) .none ]
        [ failStmt ] ]

theorem tilelangGeluBwdAlg_execR_lt (R : RoundingModel) (n : Nat) (s : BlockState)
    (hp : s.pids 0 < n) :
    ∃ f, execR R (tilelangGeluBwdAlg n) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"DX"⟩ ∧ o = s.pids 0 then
          MemCell.of .real (some (R.round .fp32 (backward (s.readMem ⟨"X"⟩ (s.pids 0)) (s.readMem ⟨"DY"⟩ (s.pids 0)))))
        else s.mem r o := by
  have hpid : evalOpR R (.programId 0) s = some (Tile.scalar (s.pids 0)) := by unfold evalOpR; rfl
  have hloadX := evalOpR_load_real R ⟨"X"⟩ (.programId 0) s (s.pids 0) hpid
  have hloadDY := evalOpR_load_real R ⟨"DY"⟩ (.programId 0) s (s.pids 0) hpid
  have hbwd := evalOpR_geluBwdOp R _ _ s _ _ hloadX hloadDY
  have hrv := evalOpR_roundVia R .fp32 _ s _ hbwd
  have hcond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat n)) s =
      some (Tile.scalar Bool.true) := by
    have h2 : evalOpR R (.constNat n) s = some (Tile.scalar n) := by unfold evalOpR; rfl
    conv_lhs => unfold evalOpR
    rw [hpid, h2]
    simp only [bind, Option.bind, Tile.cop, ComparableDType.lt,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]
    congr 1; ext ⟨⟩; simp [hp]
  have hstore := stepStmtR_store_real R ⟨"DX"⟩ (.programId 0) _ s (s.pids 0) _ hpid hrv
  refine ⟨s.writeMemTyped .real ⟨"DX"⟩ (s.pids 0)
    (some (R.round .fp32 (backward (s.readMem ⟨"X"⟩ (s.pids 0)) (s.readMem ⟨"DY"⟩ (s.pids 0))))), ?_, ?_⟩
  · unfold execR tilelangGeluBwdAlg stepStmtsR
    conv_lhs => unfold stepStmtR
    rw [hcond]
    simp only [bind, Option.bind, Tile.scalar, ↓reduceIte, stepStmtsR, hstore]
  · funext r o
    by_cases hc : r = ⟨"DX"⟩ ∧ o = s.pids 0
    · obtain ⟨rfl, rfl⟩ := hc
      simpa using writeMemTyped_real_hit s ⟨"DX"⟩ (s.pids 0) _
    · have hne : r ≠ ⟨"DX"⟩ ∨ o ≠ s.pids 0 := by
        by_cases hr : r = ⟨"DX"⟩
        · exact Or.inr fun ho => hc ⟨hr, ho⟩
        · exact Or.inl hr
      rw [writeMemTyped_real_miss s ⟨"DX"⟩ r (s.pids 0) o _ hne, if_neg hc]

theorem tilelangGeluBwdAlg_execR_ge (R : RoundingModel) (n : Nat) (s : BlockState)
    (hp : ¬ s.pids 0 < n) :
    execR R (tilelangGeluBwdAlg n) s = none := by
  have hpid : evalOpR R (.programId 0) s = some (Tile.scalar (s.pids 0)) := by unfold evalOpR; rfl
  have h2 : evalOpR R (.constNat n) s = some (Tile.scalar n) := by unfold evalOpR; rfl
  have hcond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat n)) s =
      some (Tile.scalar Bool.false) := by
    conv_lhs => unfold evalOpR
    rw [hpid, h2]
    simp only [bind, Option.bind, Tile.cop, ComparableDType.lt,
      Broadcast.leftIndex, Broadcast.rightIndex, Tile.scalar]
    congr 1; ext ⟨⟩; simp [hp]
  unfold execR tilelangGeluBwdAlg stepStmtsR
  conv_lhs => unfold stepStmtR
  rw [hcond]
  simp only [bind, Option.bind, Tile.scalar, Bool.false_eq_true, ↓reduceIte,
    stepStmtsR, stepStmtR_failStmt]

/-- Structural AST recognizer for admitted TileLang GELU backward `Program`s. -/
def isAdmittedGeluBwd (p : Program) : Option Nat :=
  open Classical in
  if p.mode = .tileLang ∧ p.fastMath = some Bool.false ∧ p.accepted = Bool.true then
    match parseGeluBwdLen p with
    | some n =>
      if p.definition = (backwardBound n).definition ∧ n ≤ 2 ^ 31 then some n
      else none
    | none => none
  else none

theorem isAdmittedGeluBwd_spec (p : Program) (n : Nat) (h : isAdmittedGeluBwd p = some n) :
    n ≤ 2 ^ 31 ∧ parseGeluBwdLen p = some n ∧
    ∀ R cta t σ, p.evalFloatThread R cta t σ = (backwardBound n).evalFloatThread R cta t σ := by
  unfold isAdmittedGeluBwd at h
  by_cases hhdr : p.mode = .tileLang ∧ p.fastMath = some Bool.false ∧ p.accepted = Bool.true
  · rw [if_pos hhdr] at h
    obtain ⟨hm, _, ha⟩ := hhdr
    cases hlen : parseGeluBwdLen p with
    | none => simp [hlen] at h
    | some n' =>
      rw [hlen] at h
      dsimp only at h
      by_cases hcond : p.definition = (backwardBound n').definition ∧ n' ≤ 2 ^ 31
      · rw [if_pos hcond] at h
        have hne : n = n' := (Option.some.inj h).symm
        subst hne
        obtain ⟨hdef, hnle⟩ := hcond
        refine ⟨hnle, rfl, ?_⟩
        intro R cta t σ
        exact evalFloatThread_of_same_fields p (backwardBound n)
          hm (ha.trans (backwardBound_accepted n).symm) hdef R cta t σ
      · rw [if_neg hcond] at h; cases h
  · rw [if_neg hhdr] at h; cases h

theorem isAdmittedGeluBwd_backwardBound (n : Nat) (hn : n ≤ 2 ^ 31) :
    isAdmittedGeluBwd (backwardBound n) = some n := by
  unfold isAdmittedGeluBwd
  have hhdr : (backwardBound n).mode = .tileLang ∧
      (backwardBound n).fastMath = some Bool.false ∧
      (backwardBound n).accepted = Bool.true :=
    ⟨rfl, backwardBound_fastMath n, backwardBound_accepted n⟩
  rw [if_pos hhdr, parseGeluBwdLen_backwardBound n]
  dsimp only
  rw [if_pos ⟨rfl, hn⟩]

/-- Genuine AST-driven `Projection` for TileLang GELU backward, proving `adequate` against
`GELU.TileLang.backward_eval` for EVERY `p : Program`, EVERY `R`, and EVERY `s`. -/
def tilelangGeluBwdProjection : Projection tilelangGeluBwdFrontend where
  lower p := (isAdmittedGeluBwd p).map tilelangGeluBwdAlg
  ports p k h := by
    cases had : isAdmittedGeluBwd p with
    | none => simp [had] at h
    | some n =>
      simp only [had, Option.map_some, Option.some.injEq] at h
      subst h
      exact ⟨rfl, rfl⟩
  adequate p k h R s := by
    cases had : isAdmittedGeluBwd p with
    | none => simp [had] at h
    | some n =>
      simp only [had, Option.map_some, Option.some.injEq] at h
      subst h
      obtain ⟨hnle, hlen, heval⟩ := isAdmittedGeluBwd_spec p n had
      simp only [tilelangGeluBwdFrontend, hlen]
      by_cases hp : s.pids 0 < n
      · obtain ⟨f, hf, hfmem⟩ := tilelangGeluBwdAlg_execR_lt R n s hp
        rw [hf, if_pos hp, heval]
        let i : Fin n := ⟨s.pids 0, hp⟩
        have hcta := backward_eval R n hnle (geluBwdDistInit s) (geluBwdDistInit_ranks s) i
          (s.readMem ⟨"X"⟩ (s.pids 0)) (s.readMem ⟨"DY"⟩ (s.pids 0))
          (geluBwdDistInit_X s (s.pids 0)) (geluBwdDistInit_DY s (s.pids 0))
          (geluBwdDistInit_log2e s) (geluBwdDistInit_pi s)
        change some f.mem = _
        rw [show (backwardBound n).evalFloatThread R ⟨0, [s.pids 0]⟩ 0 (geluBwdDistInit s) =
            .ok ((geluBwdDistInit s).putCell (GELU.TileLang.addr `DX i.val)
              (Expr.storeCell R (.global 0) .fp32 .fp32
                (some (backward (s.readMem ⟨"X"⟩ (s.pids 0)) (s.readMem ⟨"DY"⟩ (s.pids 0)))))) from hcta]
        simp only [Option.map_some, Option.some.injEq]
        rw [hfmem]
        funext r o
        by_cases hc : r = ⟨"DX"⟩ ∧ o = s.pids 0
        · obtain ⟨rfl, rfl⟩ := hc
          simp only [and_self, ↓reduceIte, DistState.putCell, i, Function.update_self,
            storeCell_readFloat]
        · simp only [hc, ↓reduceIte]
      · rw [tilelangGeluBwdAlg_execR_ge R n s hp, if_neg hp]

theorem tritonProjection_geluBwd :
    tritonProjection.lower (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩) =
      some (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩).toAlgKernel := by
  change (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩).toAlgorithm?.toOption = _
  rw [backward_projects]
  rfl

/-- **Headline 4b (Backward GELU V2.1 `CrossFrontendEquiv`):**
Public `VeriTile.Equiv.CrossFrontend.tritonProjection` on `Source.gelu_backward "X" "DY" "DX"`
and AST-driven `tilelangGeluBwdProjection` on `GELU.TileLang.backwardBound n` satisfy frozen
V2.1 `CrossFrontendEquiv` at `R = .triv` for EVERY `n ≤ 2^31` and EVERY `BlockState s` with
`s.pids 0 < n`. -/
theorem gelu_backward_crossFrontend_equiv (n : Nat) (hn : n ≤ 2 ^ 31)
    (s : BlockState) (hp : s.pids 0 < n) :
    CrossFrontendEquiv tritonProjection tilelangGeluBwdProjection
      (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩) (backwardBound n) .triv s := by
  have hL := tritonProjection_geluBwd
  have hR : tilelangGeluBwdProjection.lower (backwardBound n) = some (tilelangGeluBwdAlg n) := by
    change (isAdmittedGeluBwd (backwardBound n)).map tilelangGeluBwdAlg = _
    rw [isAdmittedGeluBwd_backwardBound n hn]; rfl
  have hxVal : s.readMemValue .real ⟨"X"⟩ (s.pids 0) = some (s.readMem ⟨"X"⟩ (s.pids 0)) := by
    rw [BlockState.readMemValue_real]
  have hdyVal : s.readMemValue .real ⟨"DY"⟩ (s.pids 0) = some (s.readMem ⟨"DY"⟩ (s.pids 0)) := by
    rw [BlockState.readMemValue_real]
  obtain ⟨fT, hfT, hfT_mem⟩ := backward_exec ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩ s
    (s.readMem ⟨"X"⟩ (s.pids 0)) (s.readMem ⟨"DY"⟩ (s.pids 0)) hxVal hdyVal
  have hfT_R : execR .triv (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩).toAlgKernel s = some fT := by
    rw [execR_triv]; exact hfT
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangGeluBwdAlg_execR_lt .triv n s hp
  have hInT : tritonFrontend.inputs (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩) = [⟨"X"⟩, ⟨"DY"⟩] :=
    (tritonProjection.ports _ _ hL).1.symm
  have hOutT : tritonFrontend.outputs (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩) = [⟨"DX"⟩] :=
    (tritonProjection.ports _ _ hL).2.symm
  refine crossFrontendEquiv_of_execR_agree tritonProjection tilelangGeluBwdProjection
    (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩) (backwardBound n) .triv s hL hR hInT hOutT hfT_R hfL ?_
  intro i off
  have hget : (tritonFrontend.outputs (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩)).get i = ⟨"DX"⟩ := by
    simp [hOutT]
  rw [hget, hfT_mem, hfL_mem]
  by_cases hoff : off = s.pids 0
  · subst hoff
    simpa [RoundingModel.triv] using writeMemTyped_real_hit s ⟨"DX"⟩ (s.pids 0)
      (backward (s.readMem ⟨"X"⟩ (s.pids 0)) (s.readMem ⟨"DY"⟩ (s.pids 0)))
  · rw [writeMemTyped_real_miss s ⟨"DX"⟩ ⟨"DX"⟩ (s.pids 0) off _ (Or.inr hoff)]
    simp [hoff]

/-- Whole-grid backward GELU agreement linking Triton `GELU.Triton.backward_grid` with
TileLang `GELU.TileLang.backward_grid_schedule` (and exact derivative `dy * deriv forward x`). -/
theorem gelu_backward_grid_equiv (n : Nat) (hn : n ≤ 2 ^ 31) (s : BlockState)
    (sched : List (Fin n)) (hnd : sched.Nodup) (hcov : ∀ j : Fin n, j ∈ sched) :
    (∃ sT, Nonempty (Kernel.GridLaunchedOrdinary (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩).toAlgKernel ⟨[n]⟩ s sT)) ∧
    ∃ σL, runBackwardSchedule .triv n sched (geluBwdDistInit s) = .ok σL ∧
      ∀ sT, Kernel.GridLaunchedOrdinary (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩).toAlgKernel ⟨[n]⟩ s sT →
        ∀ j : Fin n,
          sT.mem ⟨"DX"⟩ j.val = MemCell.of .real (readFloat .fp32 (σL.cell (GELU.TileLang.addr `DX j.val))) ∧
          sT.readMem ⟨"DX"⟩ j.val = s.readMem ⟨"DY"⟩ j.val * deriv forward (s.readMem ⟨"X"⟩ j.val) := by
  let xs : Fin n → ℝ := fun j => s.readMem ⟨"X"⟩ j.val
  let dys : Fin n → ℝ := fun j => s.readMem ⟨"DY"⟩ j.val
  obtain ⟨hExT, hAllT⟩ := backward_grid ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩ n s xs dys
    (fun j => by rw [BlockState.readMemValue_real]) (fun j => by rw [BlockState.readMemValue_real])
  obtain ⟨σL, hRunL, hOutL, _⟩ := backward_grid_schedule .triv n hn sched hnd hcov
    (geluBwdDistInit s) (geluBwdDistInit_ranks s) xs dys
    (fun j => geluBwdDistInit_X s j.val) (fun j => geluBwdDistInit_DY s j.val)
    (geluBwdDistInit_log2e s) (geluBwdDistInit_pi s)
  refine ⟨hExT, σL, hRunL, fun sT hLaunch j => ?_⟩
  obtain ⟨hMemT, _, _⟩ := hAllT sT hLaunch
  refine ⟨?_, ?_⟩
  · rw [hMemT j, hOutL j, storeCell_readFloat]; rfl
  · rw [readMem_of_real sT ⟨"DX"⟩ j.val _ (hMemT j), backward_eq_deriv]

/-! ## 4. Discriminating universal (`∀ P₂`) negative control: dropped density term -/

/-- Mutated TileLang GELU backward `Program` dropping the `x * density` term
(`backwardOutExpr false` = `dy * cdf` instead of `dy * (cdf + x * density)`). -/
def backwardDropDensityBound (n : Nat) : Program :=
  { backwardKernel with
    definition := .direct {
      name := `gelu_backward
      params := [.required `X, .required `DY, .required `Consts]
      body := [
        .annotate `X (.list [.integer n]) (.ident `T.float32),
        .annotate `DY (.list [.integer n]) (.ident `T.float32),
        .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
        .assign (.variable `DX) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i]
          [ .assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
            .assign (.variable `dy) (.index `DY [.atIndex (.ident `i)]),
            .assign (.variable `cdf) cdfExpr,
            .assign (.variable `density) (densityExpr Bool.true),
            .assign (.index `DX [.atIndex (.ident `i)]) (backwardOutExpr Bool.false) ],
        .ret (.ident `DX)
      ]
    } }

/-- Concrete `n = 2` acceptance and fast-math checks for `backwardDropDensityBound 2`. -/
theorem backwardDropDensityBound2_accepted : (backwardDropDensityBound 2).accepted = Bool.true := by
  with_unfolding_all rfl

theorem backwardDropDensityBound2_fastMath :
    (backwardDropDensityBound 2).fastMath = some Bool.false := rfl

theorem parseGeluBwdLen_dropDensity2 :
    parseGeluBwdLen (backwardDropDensityBound 2) = some 2 := by
  unfold parseGeluBwdLen
  rw [backwardDropDensityBound2_fastMath, backwardDropDensityBound2_accepted]
  have hm : (Mode.tileLang == Mode.tileLang) = Bool.true := by decide
  simp only [backwardDropDensityBound, backwardKernel, hm, beq_self_eq_true, Bool.and_self, ↓reduceIte]

open private read from VeriTile.TileLang.DSL.Expr in
private def readFpCell (R : RoundingModel) (v : MemCell) : Except String Expr.Scalar :=
  read ({ memory := { DistState.single default with cell := fun _ => v },
          names := [], fixed := [], floats := some (.real R) } : Expr.Frame)
    { base := GELU.TileLang.addr `X 0, axes := [], dtype := .fp32 }

open private deviceStep parameter globalTensor region dims assign lookupView
  from VeriTile.TileLang.DSL.Expr in
theorem backwardDropDensityBound2_eval_cta0 (s : BlockState) :
    (backwardDropDensityBound 2).evalFloatThread .triv ⟨0, [0]⟩ 0 (geluBwdDistInit s) =
      .ok ((geluBwdDistInit s).putCell (GELU.TileLang.addr `DX 0)
        (.of .fp32 (some (s.readMem ⟨"DY"⟩ 0 * normalCdf (s.readMem ⟨"X"⟩ 0))))) := by
  have hctx : (backwardDropDensityBound 2).kernelContext =
      .ok ⟨[.integer 2], [`i], [.integer 1, .integer 1, .integer 1]⟩ := by
    with_unfolding_all rfl
  have halloc : (backwardDropDensityBound 2).allocations = .ok [] := by
    with_unfolding_all rfl
  unfold Program.evalFloatThread Program.evalExprThread
  rw [backwardDropDensityBound2_accepted, hctx, halloc]
  have h1 : decide (0 < (geluBwdDistInit s).numRanks) = Bool.true := rfl
  simp only [backwardDropDensityBound, backwardKernel, h1, Bool.and_true,
    List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
    bind, pure, Except.bind, Except.pure]
  let σ := geluBwdDistInit s
  let v := s.readMem ⟨"X"⟩ 0
  let g := s.readMem ⟨"DY"⟩ 0
  let f0 : Expr.Frame :=
    { memory := σ
      names := [(`i, .integer 0),
        (`X, .region { base := GELU.TileLang.addr `X 0, axes := [⟨2, 1⟩], dtype := .fp32 }),
        (`DY, .region { base := GELU.TileLang.addr `DY 0, axes := [⟨2, 1⟩], dtype := .fp32 }),
        (`Consts, .region { base := GELU.TileLang.addr `Consts 0, axes := [⟨2, 1⟩], dtype := .fp32 }),
        (`DX, .region { base := GELU.TileLang.addr `DX 0, axes := [⟨2, 1⟩], dtype := .fp32 })]
      fixed := [`X, `DY, `Consts, `DX, `i]
      floats := some (.real .triv) }
  have hpre :
      (do
        let f ←
          [ .assign (.variable `x) (.index `X [.atIndex (.ident `i)]),
            .assign (.variable `dy) (.index `DY [.atIndex (.ident `i)]),
            .assign (.variable `cdf) cdfExpr,
            .assign (.variable `density) (densityExpr Bool.true),
            .assign (.index `DX [.atIndex (.ident `i)]) (backwardOutExpr Bool.false) ].foldlM
            Expr.step f0
        pure f.memory : Except String DistState) =
      .ok (σ.putCell (GELU.TileLang.addr `DX 0) (.of .fp32 (some (g * normalCdf v)))) := by
    simp only [List.foldlM_cons, List.foldlM_nil]
    have hX : Expr.eval f0 (.index `X [.atIndex (.ident `i)]) = .ok (.float .fp32 (some v)) := by
      have hlk : lookupView f0 `X = .ok { base := GELU.TileLang.addr `X 0, axes := [⟨2, 1⟩], dtype := .fp32 } := by
        with_unfolding_all rfl
      have hsub : Expr.subscripts f0 [.atIndex (.ident `i)] = .ok [.point 0] := by with_unfolding_all rfl
      have hsel : Expr.Region.select { base := GELU.TileLang.addr `X 0, axes := [⟨2, 1⟩], dtype := .fp32 } [.point 0] =
          .ok { base := GELU.TileLang.addr `X 0, axes := [], dtype := .fp32 } := by with_unfolding_all rfl
      have hread : Expr.eval f0 (.index `X [.atIndex (.ident `i)]) =
          readFpCell .triv (σ.cell (GELU.TileLang.addr `X 0)) := by
        rw [Expr.eval, hlk, hsub]
        simp only [bind, Except.bind, hsel]
        with_unfolding_all rfl
      rw [hread, geluBwdDistInit_X]
      with_unfolding_all rfl
    let f1 : Expr.Frame := { f0 with names := (`x, .float .fp32 (some v)) :: f0.names }
    have hs1 : Expr.step f0 (.assign (.variable `x) (.index `X [.atIndex (.ident `i)])) = .ok f1 := by
      rw [Expr.step, hX]; rfl
    have hDY : Expr.eval f1 (.index `DY [.atIndex (.ident `i)]) = .ok (.float .fp32 (some g)) := by
      have hlk : lookupView f1 `DY = .ok { base := GELU.TileLang.addr `DY 0, axes := [⟨2, 1⟩], dtype := .fp32 } := by
        with_unfolding_all rfl
      have hsub : Expr.subscripts f1 [.atIndex (.ident `i)] = .ok [.point 0] := by with_unfolding_all rfl
      have hsel : Expr.Region.select { base := GELU.TileLang.addr `DY 0, axes := [⟨2, 1⟩], dtype := .fp32 } [.point 0] =
          .ok { base := GELU.TileLang.addr `DY 0, axes := [], dtype := .fp32 } := by with_unfolding_all rfl
      have hread : Expr.eval f1 (.index `DY [.atIndex (.ident `i)]) =
          readFpCell .triv (σ.cell (GELU.TileLang.addr `DY 0)) := by
        rw [Expr.eval, hlk, hsub]
        simp only [bind, Except.bind, hsel]
        with_unfolding_all rfl
      rw [hread, geluBwdDistInit_DY]
      with_unfolding_all rfl
    let f2 : Expr.Frame := { f1 with names := (`dy, .float .fp32 (some g)) :: f1.names }
    have hs2 : Expr.step f1 (.assign (.variable `dy) (.index `DY [.atIndex (.ident `i)])) = .ok f2 := by
      rw [Expr.step, hDY]; rfl
    have hcdfVal : Expr.eval f2 cdfExpr = .ok (.float .fp32 (some (normalCdf v))) := by
      have hx : Expr.eval f2 (.ident `x) = .ok (.float .fp32 (some v)) := by with_unfolding_all rfl
      have h2 : Expr.eval f2 (.decimal "2.0") = .ok (.float .real (some 2)) := by
        rw [Expr.eval]
        have hsci : OfScientific.ofScientific (20 : Nat) Bool.true 1 = (2 : ℝ) := by norm_num
        simp only [f2, f1, f0, Bind.bind, Except.bind, Pure.pure, Except.pure]
        rw [← hsci]; with_unfolding_all rfl
      have hhalf : Expr.eval f2 (.decimal "0.5") = .ok (.float .real (some (1 / 2))) := by
        rw [Expr.eval]
        have hsci : OfScientific.ofScientific (5 : Nat) Bool.true 1 = (1 / 2 : ℝ) := by norm_num
        simp only [f2, f1, f0, Bind.bind, Except.bind, Pure.pure, Except.pure]
        rw [← hsci]; with_unfolding_all rfl
      have h1v : Expr.eval f2 (.decimal "1.0") = .ok (.float .real (some 1)) := by
        rw [Expr.eval]
        have hsci : OfScientific.ofScientific (10 : Nat) Bool.true 1 = (1 : ℝ) := by norm_num
        simp only [f2, f1, f0, Bind.bind, Except.bind, Pure.pure, Except.pure]
        rw [← hsci]; with_unfolding_all rfl
      have hsq2 : Expr.eval f2 sqrt2Expr = .ok (.float .real (some (Real.sqrt 2))) := by
        rw [sqrt2Expr, Expr.eval, h2, hhalf]
        · change Except.ok (Expr.Scalar.float .real (some ((2 : ℝ) ^ ((1 : ℝ) / 2)))) = _
          rw [← Real.sqrt_eq_rpow]
        all_goals intro h; cases h
      have hdiv : Expr.eval f2 (.binary .div (.ident `x) sqrt2Expr) =
          .ok (.float .fp32 (some (v / Real.sqrt 2))) := by
        rw [Expr.eval, hx, hsq2]
        · rfl
        all_goals intro h; cases h
      have herf : Expr.eval f2 (.call `T.erf [.pos (.binary .div (.ident `x) sqrt2Expr)]) =
          .ok (.float .fp32 (some (VeriTile.Math.realErf (v / Real.sqrt 2)))) := by
        rw [Expr.eval, hdiv]
        with_unfolding_all rfl
      have hadd : Expr.eval f2 (.binary .add (.decimal "1.0")
          (.call `T.erf [.pos (.binary .div (.ident `x) sqrt2Expr)])) =
          .ok (.float .fp32 (some (1 + VeriTile.Math.realErf (v / Real.sqrt 2)))) := by
        rw [Expr.eval, h1v, herf]
        · rfl
        all_goals intro h; cases h
      unfold cdfExpr
      rw [Expr.eval, hadd, h2]
      · rfl
      all_goals intro h; cases h
    let f3 : Expr.Frame := { f2 with names := (`cdf, .float .fp32 (some (normalCdf v))) :: f2.names }
    have hs3 : Expr.step f2 (.assign (.variable `cdf) cdfExpr) = .ok f3 := by
      rw [Expr.step, hcdfVal]; rfl
    have hdensVal : Expr.eval f3 (densityExpr Bool.true) = .ok (.float .fp32 (some (normalDensity v))) := by
      have hx : Expr.eval f3 (.ident `x) = .ok (.float .fp32 (some v)) := by with_unfolding_all rfl
      have h2 : Expr.eval f3 (.decimal "2.0") = .ok (.float .real (some 2)) := by
        rw [Expr.eval]
        have hsci : OfScientific.ofScientific (20 : Nat) Bool.true 1 = (2 : ℝ) := by norm_num
        simp only [f3, f2, f1, f0, Bind.bind, Except.bind, Pure.pure, Except.pure]
        rw [← hsci]; with_unfolding_all rfl
      have hhalf : Expr.eval f3 (.decimal "0.5") = .ok (.float .real (some (1 / 2))) := by
        rw [Expr.eval]
        have hsci : OfScientific.ofScientific (5 : Nat) Bool.true 1 = (1 / 2 : ℝ) := by norm_num
        simp only [f3, f2, f1, f0, Bind.bind, Except.bind, Pure.pure, Except.pure]
        rw [← hsci]; with_unfolding_all rfl
      have hc0 : Expr.eval f3 (.index `Consts [.atIndex (.integer 0)]) = .ok (.float .fp32 (some log2e)) := by
        have hlk : lookupView f3 `Consts = .ok { base := GELU.TileLang.addr `Consts 0, axes := [⟨2, 1⟩], dtype := .fp32 } := by
          with_unfolding_all rfl
        have hsub : Expr.subscripts f3 [.atIndex (.integer 0)] = .ok [.point 0] := by with_unfolding_all rfl
        have hsel : Expr.Region.select { base := GELU.TileLang.addr `Consts 0, axes := [⟨2, 1⟩], dtype := .fp32 } [.point 0] =
            .ok { base := GELU.TileLang.addr `Consts 0, axes := [], dtype := .fp32 } := by with_unfolding_all rfl
        have hread : Expr.eval f3 (.index `Consts [.atIndex (.integer 0)]) =
            readFpCell .triv (σ.cell (GELU.TileLang.addr `Consts 0)) := by
          rw [Expr.eval, hlk, hsub]
          simp only [bind, Except.bind, hsel]
          with_unfolding_all rfl
        rw [hread, geluBwdDistInit_log2e]; with_unfolding_all rfl
      have hc1 : Expr.eval f3 (.index `Consts [.atIndex (.integer 1)]) = .ok (.float .fp32 (some Real.pi)) := by
        have hlk : lookupView f3 `Consts = .ok { base := GELU.TileLang.addr `Consts 0, axes := [⟨2, 1⟩], dtype := .fp32 } := by
          with_unfolding_all rfl
        have hsub : Expr.subscripts f3 [.atIndex (.integer 1)] = .ok [.point 1] := by with_unfolding_all rfl
        have hsel : Expr.Region.select { base := GELU.TileLang.addr `Consts 0, axes := [⟨2, 1⟩], dtype := .fp32 } [.point 1] =
            .ok { base := GELU.TileLang.addr `Consts 1, axes := [], dtype := .fp32 } := by with_unfolding_all rfl
        have hread : Expr.eval f3 (.index `Consts [.atIndex (.integer 1)]) =
            readFpCell .triv (σ.cell (GELU.TileLang.addr `Consts 1)) := by
          rw [Expr.eval, hlk, hsub]
          simp only [bind, Except.bind, hsel]
          with_unfolding_all rfl
        rw [hread, geluBwdDistInit_pi]; with_unfolding_all rfl
      have hsq : Expr.eval f3 (.binary .mul (.ident `x) (.ident `x)) = .ok (.float .fp32 (some (v * v))) := by
        rw [Expr.eval, hx]; · rfl
        all_goals intro h; cases h
      have hneg : Expr.eval f3 (.neg (.binary .mul (.ident `x) (.ident `x))) = .ok (.float .fp32 (some (-(v * v)))) := by
        rw [Expr.eval, hsq]
        · rfl
        all_goals intro _ h; cases h
      have hdiv2 : Expr.eval f3 (.binary .div (.neg (.binary .mul (.ident `x) (.ident `x))) (.decimal "2.0")) =
          .ok (.float .fp32 (some (-(v * v) / 2))) := by
        rw [Expr.eval, hneg, h2]; · rfl
        all_goals intro h; cases h
      have harg : Expr.eval f3 (.binary .mul
          (.binary .div (.neg (.binary .mul (.ident `x) (.ident `x))) (.decimal "2.0"))
          (.index `Consts [.atIndex (.integer 0)])) =
          .ok (.float .fp32 (some ((-(v * v) / 2) * log2e))) := by
        rw [Expr.eval, hdiv2, hc0]; · rfl
        all_goals intro h; cases h
      have hexp2 : Expr.eval f3 (.call `T.exp2 [.pos (.binary .mul
          (.binary .div (.neg (.binary .mul (.ident `x) (.ident `x))) (.decimal "2.0"))
          (.index `Consts [.atIndex (.integer 0)]))]) =
          .ok (.float .fp32 (some (Real.exp (-(v * v) / 2)))) := by
        rw [Expr.eval, harg]
        change Except.ok (Expr.Scalar.float .fp32 (some (Real.exp ((-(v * v) / 2) * log2e * Real.log 2)))) = _
        have hlog : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num)).ne'
        congr 3; unfold log2e; field_simp [hlog]
      have h2pi : Expr.eval f3 (.binary .mul (.decimal "2.0") (.index `Consts [.atIndex (.integer 1)])) =
          .ok (.float .fp32 (some (2 * Real.pi))) := by
        rw [Expr.eval, h2, hc1]; · rfl
        all_goals intro h; cases h
      have hden : Expr.eval f3 (.binary .pow
          (.binary .mul (.decimal "2.0") (.index `Consts [.atIndex (.integer 1)])) (.decimal "0.5")) =
          .ok (.float .fp32 (some (Real.sqrt 2 * Real.sqrt Real.pi))) := by
        rw [Expr.eval, h2pi, hhalf]
        · change Except.ok (Expr.Scalar.float .fp32 (some ((2 * Real.pi : ℝ) ^ ((1 : ℝ) / 2)))) = _
          rw [← Real.sqrt_eq_rpow, Real.sqrt_mul (by norm_num)]
        all_goals intro h; cases h
      unfold densityExpr
      simp only [↓reduceIte]
      rw [Expr.eval, hexp2, hden]
      · rfl
      all_goals intro h; cases h
    let f4 : Expr.Frame := { f3 with names := (`density, .float .fp32 (some (normalDensity v))) :: f3.names }
    have hs4 : Expr.step f3 (.assign (.variable `density) (densityExpr Bool.true)) = .ok f4 := by
      rw [Expr.step, hdensVal]; rfl
    have houtVal : Expr.eval f4 (backwardOutExpr Bool.false) = .ok (.float .fp32 (some (g * normalCdf v))) := by
      have hdy : Expr.eval f4 (.ident `dy) = .ok (.float .fp32 (some g)) := by with_unfolding_all rfl
      have hcdf : Expr.eval f4 (.ident `cdf) = .ok (.float .fp32 (some (normalCdf v))) := by with_unfolding_all rfl
      unfold backwardOutExpr
      simp only [Bool.false_eq_true, ↓reduceIte]
      rw [Expr.eval, hdy, hcdf]
      · rfl
      all_goals intro h; cases h
    have hlkDX : lookupView f4 `DX = .ok { base := GELU.TileLang.addr `DX 0, axes := [⟨2, 1⟩], dtype := .fp32 } := by
      with_unfolding_all rfl
    have hsubDX : Expr.subscripts f4 [.atIndex (.ident `i)] = .ok [.point 0] := by with_unfolding_all rfl
    have hselDX : Expr.Region.select { base := GELU.TileLang.addr `DX 0, axes := [⟨2, 1⟩], dtype := .fp32 } [.point 0] =
        .ok { base := GELU.TileLang.addr `DX 0, axes := [], dtype := .fp32 } := by with_unfolding_all rfl
    rw [hs1]; dsimp only [bind, Except.bind]
    rw [hs2]; dsimp only [bind, Except.bind]
    rw [hs3]; dsimp only [bind, Except.bind]
    rw [hs4]; dsimp only [bind, Except.bind]
    simp only [Expr.step, houtVal, assign, hlkDX, hsubDX, hselDX, bind, Except.bind, pure, Except.pure]
    rfl
  exact hpre

/-- **Discriminating Universal (`∀ P₂`) Negative Control 4 (GELU Backward):**
Dropping the density term (`backwardDropDensityBound 2`) executes via `Program.evalFloatThread`
to `dy * normalCdf x` and refutes frozen V2.1 `CrossFrontendEquiv` against Triton
`Source.gelu_backward` for EVERY `Projection P₂` of `tilelangGeluBwdFrontend` whenever
`s.pids 0 = 0`, `X[0] ≠ 0`, and `DY[0] ≠ 0`. -/
theorem neg_gelu_backward_drop_density_not_crossFrontend (s : BlockState)
    (hp : s.pids 0 = 0) (hx : s.readMem ⟨"X"⟩ 0 ≠ 0) (hdy : s.readMem ⟨"DY"⟩ 0 ≠ 0) :
    ∀ P₂ : Projection tilelangGeluBwdFrontend,
      ¬ CrossFrontendEquiv tritonProjection P₂
          (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩) (backwardDropDensityBound 2) .triv s := by
  have hL := tritonProjection_geluBwd
  have hxVal : s.readMemValue .real ⟨"X"⟩ (s.pids 0) = some (s.readMem ⟨"X"⟩ 0) := by
    rw [hp, BlockState.readMemValue_real]
  have hdyVal : s.readMemValue .real ⟨"DY"⟩ (s.pids 0) = some (s.readMem ⟨"DY"⟩ 0) := by
    rw [hp, BlockState.readMemValue_real]
  obtain ⟨fT, hfT, hfT_mem⟩ := backward_exec ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩ s
    (s.readMem ⟨"X"⟩ 0) (s.readMem ⟨"DY"⟩ 0) hxVal hdyVal
  have hfT_R : execR .triv (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩).toAlgKernel s = some fT := by
    rw [execR_triv]; exact hfT
  let fL : BlockState :=
    { s with
      mem := fun r o =>
        if r = ⟨"DX"⟩ ∧ o = 0 then
          MemCell.of .real (some (s.readMem ⟨"DY"⟩ 0 * normalCdf (s.readMem ⟨"X"⟩ 0)))
        else s.mem r o }
  have hRunR : tilelangGeluBwdFrontend.run (backwardDropDensityBound 2) .triv s = some fL := by
    simp only [tilelangGeluBwdFrontend, parseGeluBwdLen_dropDensity2, hp]
    rw [if_pos (by decide : 0 < 2), backwardDropDensityBound2_eval_cta0 s]
    simp only [Option.some.injEq]
    congr 1
    funext r o
    by_cases hc : r = ⟨"DX"⟩ ∧ o = 0
    · obtain ⟨rfl, rfl⟩ := hc
      simp only [and_self, ↓reduceIte, DistState.putCell, Function.update_self]
      rfl
    · simp only [hc, ↓reduceIte]
  have hOutT : tritonFrontend.outputs (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩) = [⟨"DX"⟩] :=
    (tritonProjection.ports _ _ hL).2.symm
  have hidx : 0 < (tritonFrontend.outputs (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩)).length := by
    rw [hOutT]; decide
  have hget : (tritonFrontend.outputs (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩)).get ⟨0, hidx⟩ = ⟨"DX"⟩ := by
    simp [hOutT]
  refine not_crossFrontendEquiv_of_run_disagree tritonProjection
    (Source.gelu_backward ⟨"X"⟩ ⟨"DY"⟩ ⟨"DX"⟩) (backwardDropDensityBound 2) .triv s hL hfT_R hRunR
    ⟨0, hidx⟩ 0 ?_
  rw [hget, hfT_mem, hp]
  rw [writeMemTyped_real_hit s ⟨"DX"⟩ 0 _]
  simp only [fL, and_self, ↓reduceIte]
  intro heq
  have hval := congrArg (fun c => c.readAs .real) heq
  simp [MemCell.readAs, MemCell.of] at hval
  have hreal := Option.some.inj hval
  have hdensPos : 0 < normalDensity (s.readMem ⟨"X"⟩ 0) := by
    unfold normalDensity
    exact div_pos (Real.exp_pos _) (mul_pos (Real.sqrt_pos.mpr (by norm_num)) (Real.sqrt_pos.mpr Real.pi_pos))
  have hprod : s.readMem ⟨"DY"⟩ 0 * (s.readMem ⟨"X"⟩ 0 * normalDensity (s.readMem ⟨"X"⟩ 0)) = 0 := by
    unfold backward at hreal
    linarith
  rcases mul_eq_zero.mp hprod with hdy0 | hxd0
  · exact hdy hdy0
  · rcases mul_eq_zero.mp hxd0 with hx0 | hd0
    · exact hx hx0
    · exact hdensPos.ne' hd0

#axiomsClean tilelangGeluFwdProjection
#axiomsClean gelu_forward_crossFrontend_equiv
#axiomsClean gelu_forward_grid_equiv
#axiomsClean tilelangGeluBwdProjection
#axiomsClean gelu_backward_crossFrontend_equiv
#axiomsClean gelu_backward_grid_equiv
#axiomsClean neg_gelu_backward_drop_density_not_crossFrontend

end
end VeriTile.Bench.NanoGPT.Equiv.Batch1.GELU
