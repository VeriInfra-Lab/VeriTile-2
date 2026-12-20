import bench.tilelang.examples.softmax.RealCorrect
import bench.examples.OnlineSoftmax.RealCorrect
import bench.examples.SoftmaxStable.RealCorrect
import VeriTile.Equiv.CrossFrontend
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import Mathlib.Tactic.FinCases

/-! # #248 (V2.3): First Worked Cross-Frontend Pair — Row-Wise Softmax in Triton and TileLang

Reuses the landed K-L.4 row-wise softmax pair (`bench/examples/{OnlineSoftmax,SoftmaxStable}/`
and `bench/tilelang/examples/softmax/`) and proves frozen V2.1
`VeriTile.Equiv.CrossFrontendEquiv` across both front ends on the shared `AlgKernel` /
`BlockState` base, measures the shared-proof ratio directly from Lean's environment, and
provides discriminating committed pin-failure and violated-precondition negative controls.

## Claim Class and Model Boundaries

- **Claim class:** **proved on an abstract model** (UNSIGNED; no GPU run; no compiler, TIR,
  or PTX correspondence; no IEEE-754 / ULP rounding bound; zero new FP rules `#1677`–`#1691`).
- **Arithmetic model:** Exact real arithmetic (`RoundingModel.triv`) over the shared
  `AlgKernel` / `BlockState` base.
- **Triton side (bench-local models & public adapter):**
  Unmodified K-L.4 Triton kernels `(OnlineSoftmax.batchSoftmaxIO B).kernel`,
  `(OnlineSoftmax.onlineSoftmaxIO B).kernel`, `(SoftmaxStableCorrect.stableIO B).kernel`,
  and `(SoftmaxStableCorrect.naiveIO B).kernel`, projected through the public frozen-interface
  adapter `VeriTile.Equiv.CrossFrontend.tritonProjection` (`ComputeKernel.toAlgorithm?`,
  adequacy by construction over `execR`).
- **TileLang side (pin-guarded model rule, `#2309` / `#2312` / `#2328`):**
  `tilelangSoftmaxFrontend` delegates to the landed K-L.4
  `VeriTile.Bench.TileLang.Examples.Softmax.runCTA` model, which accepts ONLY the pinned
  `Shape.bound` (including `Shape.onlineBody`) bound form and then runs the K-L.4 model over
  signed A5.5 `reduceLibrary` (batch/stable/naive) or the two-pass exact scalar scan (online).
  Any quotation that does not match the pin fails to resolve (`none`); moving the quotation
  and the pin together changes the pinned program being modeled. Two committed
  mutated-quotation-with-old-pin controls (`mutatedBatchDoubledStore`,
  `mutatedOnlineMissingRescale`) verify that admitted quotations preserving `tileOps` return
  `none` under `runCTA` and cannot witness `CrossFrontendEquiv` under any `Projection`.
- **Violated-precondition negative controls (`#248`):**
  1. Empty row width (`B = 0`, violating `0 < B`) on `sampleState` (same concrete state where
     `B = 2` passes): `runCTA` returns `none`, refuting `CrossFrontendEquiv` universally
     (`∀ P₂`) for both batch and online softmax.
  2. Out-of-grid CTA index (`i = M = 2`, violating `i < M`) on `oobState` (same memory as
     `sampleState`, with `pids 0 = 2`): Triton still runs while TileLang `runCTA` returns
     `none`, refuting `CrossFrontendEquiv` universally (`∀ P₂`).
  3. Violated `T.gemm` K-dimension precondition under signed A5.3 `gemmContract` +
     `supportConservative` on `gemmSampleState`: valid `2×2 × 2×2 → 2×2` succeeds and writes
     exact `A @ B`, while mismatched `B` shape `[3, 2]` (`aK = 2 ≠ 3 = bK`) fails with `none`.
- **Shared-proof ratio measurement:**
  Section 6 runs a Lean `run_cmd` dependency-graph lemma-line counter over the exact proofs
  reused here (following the K-L.4 `bench/tilelang/examples/softmax/Reuse.lean` methodology),
  verifying that both front ends genuinely reach `VeriTile.Triton.TiledSoftmax.naive_eq_stable`
  and `VeriTile.Bench.Examples.OnlineSoftmax.online_softmax_recurrence_eq_batch`:
  - Full 4-form K-L.4 softmax suite: Triton = 658 lemma lines, TileLang = 448 lemma lines,
    shared = 138 lemma lines, union = 968 lemma lines (**14.3%** of union, **30.8%** of TileLang).
  - Focused OnlineSoftmax (batch + online) pair: Triton = 710 lemma lines, TileLang = 429
    lemma lines, shared = 130 lemma lines, union = 1009 lemma lines (**12.9%** of union,
    **30.3%** of TileLang).
  - Cross-frontend equivalence layer in this file: all five Section 2 theorems reuse the single
    shared TileLang frontend, pin-guarded `Projection`, and `softmax_crossFrontend_of_region_run`
    bridge (verified by `run_cmd`).

Every headline theorem below is audited with `#axiomsClean` and
`#guard_msgs in #print_trust_assumptions` pinning `none`.
-/

namespace VeriTile.Tests.Dist.CrossFrontendPair

open VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton VeriTile.Triton.TiledSoftmax
open VeriTile.Bench.TileLang.Examples.Softmax
open VeriTile.Bench.Examples

noncomputable section
set_option maxHeartbeats 4000000

/-! ## Section 1: Shared TileLang Softmax Frontend, Projection, and Equivalence Bridge -/

/-- Lift a `BlockState` (`.real` channel) into a rank-0 `DistState` for K-L.4 `Softmax.runCTA`.
Global `"X"` holds `.fp32` cells copied from `"x"`; `"Consts"[0]` supplies exact `log₂(e)`;
`"Consts"[1]` supplies the `-∞` seed (`⊥`) for online softmax; `"Out"` and all other cells
hold the non-float sentinel `.of .nat 0` so projection back to `BlockState` updates only cells
written by TileLang. -/
def liftSoftmaxDist (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨"X"⟩ then floatCell .fp32 (some (s.readMem ⟨"x"⟩ p.offset))
        else if p.region = ⟨"Consts"⟩ ∧ p.offset = 0 then floatCell .fp32 (some log2e)
        else if p.region = ⟨"Consts"⟩ ∧ p.offset = 1 then floatCell .fp32 ⊥
        else .of .nat 0
      else .of .nat 0 }

/-- Project rank-0 `Out` cells written by TileLang back onto `"y"` in `BlockState`. -/
def projectSoftmaxDist (s : BlockState) (σ' : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"y"⟩ then
        match σ'.cell ⟨.global 0, ⟨"Out"⟩, o⟩ with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else s.mem r o }

private theorem liftSoftmaxDist_numRanks (s : BlockState) :
    0 < (liftSoftmaxDist s).numRanks := by
  simp [liftSoftmaxDist, DistState.single]

private theorem liftSoftmaxDist_input (i B : Nat) (s : BlockState) :
    Input i (liftSoftmaxDist s) (fun j : Fin B => s.readMem ⟨"x"⟩ (i * B + j.val)) where
  row j := by simp [liftSoftmaxDist, globalCell]
  scale := by
    simp [liftSoftmaxDist, constant, show (⟨"Consts"⟩ : RegionName) ≠ ⟨"X"⟩ by decide]

private theorem liftSoftmaxDist_seed (s : BlockState) :
    Seed (liftSoftmaxDist s) := by
  simp [Seed, liftSoftmaxDist, constant, show (⟨"Consts"⟩ : RegionName) ≠ ⟨"X"⟩ by decide]

private theorem liftSoftmaxDist_out (s : BlockState) (o : Nat) :
    (liftSoftmaxDist s).cell ⟨.global 0, ⟨"Out"⟩, o⟩ = .of .nat 0 := by
  simp [liftSoftmaxDist,
    show (⟨"Out"⟩ : RegionName) ≠ ⟨"X"⟩ by decide,
    show (⟨"Out"⟩ : RegionName) ≠ ⟨"Consts"⟩ by decide]

/-- Pin-guarded single-CTA TileLang softmax frontend: delegates directly to the landed K-L.4
`Softmax.runCTA f .triv M B` at CTA `i = s.pids 0` on the supplied quoted `Program` `p`.
Any quotation that does not match the pinned `Shape.bound f M B` form returns `none`. -/
def tilelangSoftmaxFrontend (f : Form) (M B : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩]
  outputs _ := [⟨"y"⟩]
  run p _ s := (runCTA f .triv M B (s.pids 0) (liftSoftmaxDist s) p).map (projectSoftmaxDist s)

private theorem evalOpR_floatToInt_none (R : RoundingModel) (s : BlockState) :
    @evalOpR .int [] R (.floatToInt none .real 32 (.const 0)) s = none := by
  conv_lhs => unfold evalOpR

private def failBody : List Stmt :=
  [.assign .int [] "__oob" (.floatToInt none .real 32 (.const 0))]

private theorem stepStmtsR_failBody (R : RoundingModel) (s : BlockState) :
    stepStmtsR R failBody s = none := by
  simp [failBody, stepStmtsR, stepStmtR, evalOpR_floatToInt_none]

private def rowOffsOp (B : Nat) : Op .nat [B] :=
  .add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat B)) (.arange B)

private def rowExpOp (B : Nat) : Op .real [B] :=
  .exp (.load .real (.region ⟨"x"⟩ (rowOffsOp B)) .none)

/-- Shared `.real` `AlgKernel` target for all four K-L.4 TileLang softmax forms:
when `programId 0 < M`, stores `naiveSoftmaxMath` into `y[pid*B .. pid*B + B - 1]`;
when `programId 0 ≥ M`, fails unconditionally, matching the `i < M` guard of `Softmax.runCTA`. -/
def tilelangSoftmaxAlg (M B : Nat) : AlgKernel :=
  ⟨[⟨"x"⟩], [⟨"y"⟩],
    [.ifThenElse (.lt .nat .nil (.programId 0) (.constNat M))
      [.store .real [B]
        (.region ⟨"y"⟩ (rowOffsOp B))
        (.div .real .scalarR (rowExpOp B) (@Op.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false (rowExpOp B)))
        .none]
      failBody]⟩

private theorem evalOpR_rowOffs (R : RoundingModel) (B : Nat) (s : BlockState) :
    evalOpR R (rowOffsOp B) s =
      some ⟨fun idx => s.pids 0 * B + idx.1.val⟩ := by
  simp [-Tile.scalar_eta, rowOffsOp, evalOpR, Tile.bop, Tile.scalar, Tile.vec,
    NumericDType.mul, NumericDType.add, Broadcast.leftIndex, Broadcast.rightIndex]

private theorem evalOpR_rowExp (R : RoundingModel) (B : Nat) (s : BlockState) :
    evalOpR R (rowExpOp B) s =
      some ⟨fun idx => some (Real.exp (s.readMem ⟨"x"⟩ (s.pids 0 * B + idx.1.val)))⟩ := by
  unfold rowExpOp
  simp only [evalOpR, evalOpR_rowOffs, Bind.bind, Option.bind, Pure.pure]
  congr 1
  ext idx
  simp [Tile.uop, BlockState.readMemValue, Region.cast, BlockState.readMem, WithBot.realExp]

private theorem evalOpR_sumExp (R : RoundingModel) (B : Nat) (s : BlockState) :
    evalOpR R (@Op.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false (rowExpOp B)) s =
      some (Tile.scalar (some (∑ j : Fin B, Real.exp (s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))))) := by
  simp only [evalOpR, evalOpR_rowExp, Bind.bind, Option.bind, Pure.pure,
    Tile.reduceSum, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex, Tile.scalar]
  congr 1
  ext ⟨⟩
  change (@Finset.sum (Fin B) (WithBot ℝ) _ Finset.univ
      (fun j => ((Real.exp (s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)) : ℝ) : WithBot ℝ))) =
    ((∑ j : Fin B, Real.exp (s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)) : ℝ) : WithBot ℝ)
  induction (Finset.univ : Finset (Fin B)) using Finset.cons_induction with
  | empty => rfl
  | cons a t ha ih =>
    rw [Finset.sum_cons, Finset.sum_cons, ih]
    rfl

/-- Memory update produced by executing `tilelangSoftmaxAlg M B` when `s.pids 0 < M`. -/
def softmaxOutMem (B : Nat) (s : BlockState) : RegionName → Nat → MemCell :=
  fun r o =>
    if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
      MemCell.real (naiveSoftmaxMath (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))
        ⟨o - s.pids 0 * B, by omega⟩)
    else s.mem r o

private theorem writeMemTyped_real_mem (st : BlockState) (r r' : RegionName) (o o' : Nat) (v : ℝ) :
    (st.writeMemTyped .real r' o' (some v)).mem r o =
      if r = r' ∧ o = o' then MemCell.real v else st.mem r o := by
  simp [BlockState.writeMemTyped, BlockState.writeMemAs, MemCell.real, MemCell.of,
    FloatDType.ofReal, FloatDType.storeValue]

private theorem execR_tilelangSoftmaxAlg_in (R : RoundingModel) (M B : Nat)
    (s : BlockState) (hi : s.pids 0 < M) :
    ∃ f, execR R (tilelangSoftmaxAlg M B) s = some f ∧ f.mem = softmaxOutMem B s := by
  unfold execR tilelangSoftmaxAlg
  simp only [stepStmtsR, stepStmtR]
  have hcond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat M)) s =
      some (Tile.scalar Bool.true) := by
    simp [-Tile.scalar_eta, evalOpR, Tile.cop, Tile.scalar, ComparableDType.lt, hi]
  rw [hcond]
  have hdiv : evalOpR R (.div .real .scalarR (rowExpOp B)
      (@Op.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false (rowExpOp B))) s =
      some ⟨fun idx => some (Real.exp (s.readMem ⟨"x"⟩ (s.pids 0 * B + idx.1.val)) /
        ∑ j : Fin B, Real.exp (s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)))⟩ := by
    conv_lhs => unfold evalOpR
    rw [evalOpR_rowExp]
    simp only [Bind.bind, Option.bind]
    erw [evalOpR_sumExp]
    rfl
  simp only [Tile.scalar, evalOpR_rowOffs, hdiv, Bind.bind, Option.bind, ↓reduceIte]
  refine ⟨_, rfl, ?_⟩
  funext r o
  simp only [BlockState.writeMemTypedR, Region.cast, softmaxOutMem]
  have hmem : ∀ (l : List (TileIndex [B])) (st : BlockState),
      (l.foldl (fun acc (i : TileIndex [B]) =>
        acc.writeMemTyped .real ⟨"y"⟩ (s.pids 0 * B + i.1.val)
          (some (Real.exp (s.readMem ⟨"x"⟩ (s.pids 0 * B + i.1.val)) /
            ∑ j : Fin B, Real.exp (s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))))) st).mem r o =
      if ∃ i ∈ l, r = ⟨"y"⟩ ∧ s.pids 0 * B + i.1.val = o then
        MemCell.real (Real.exp (s.readMem ⟨"x"⟩ o) /
          ∑ j : Fin B, Real.exp (s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)))
      else st.mem r o := by
    intro l
    induction l with
    | nil => intro st; simp
    | cons a t ih =>
      intro st
      rw [List.foldl_cons, ih]
      split_ifs with h1 h2 h2
      · rfl
      · exfalso; obtain ⟨i, hi', hr, ho⟩ := h1; exact h2 ⟨i, List.mem_cons_of_mem a hi', hr, ho⟩
      · obtain ⟨i, hi', hr, ho⟩ := h2
        rcases List.mem_cons.mp hi' with rfl | ht
        · subst hr; subst ho; rw [writeMemTyped_real_mem, if_pos ⟨rfl, rfl⟩]
        · exact absurd ⟨i, ht, hr, ho⟩ h1
      · rw [writeMemTyped_real_mem, if_neg]
        rintro ⟨hr, ho⟩
        exact h2 ⟨a, List.mem_cons_self, hr, ho.symm⟩
  rw [hmem]
  split_ifs with h1 h2 h2
  · obtain ⟨_, _, hr, ho⟩ := h1
    rcases h2 with ⟨_, hge, hlt⟩
    have heq : s.pids 0 * B + (o - s.pids 0 * B) = o := by omega
    simp [naiveSoftmaxMath, heq]
  · exfalso
    obtain ⟨⟨idx, _⟩, _, hr, ho⟩ := h1
    exact h2 ⟨hr, by omega, by omega⟩
  · exfalso
    rcases h2 with ⟨hr, hge, hlt⟩
    let j : Fin B := ⟨o - s.pids 0 * B, by omega⟩
    exact h1 ⟨⟨j, PUnit.unit⟩, TileShape.mem_allIndices [B] _, hr, by simp [j]; omega⟩
  · rfl

private theorem execR_tilelangSoftmaxAlg_oob (R : RoundingModel) (M B : Nat)
    (s : BlockState) (hi : ¬ s.pids 0 < M) :
    execR R (tilelangSoftmaxAlg M B) s = none := by
  unfold execR tilelangSoftmaxAlg
  simp only [stepStmtsR, stepStmtR]
  have hcond : evalOpR R (.lt .nat .nil (.programId 0) (.constNat M)) s =
      some (Tile.scalar Bool.false) := by
    simp [-Tile.scalar_eta, evalOpR, Tile.cop, Tile.scalar, ComparableDType.lt, hi]
  rw [hcond]
  simp only [Tile.scalar, Bind.bind, Option.bind, Bool.false_eq_true, ↓reduceIte,
    stepStmtsR_failBody]

private theorem runCTA_eq_of_pin (f : Form) (R : RoundingModel) (M B i : Nat) (σ : DistState)
    (p : Program)
    (hbind : p.bind [(`M, .integer M), (`B, .integer B)] = .ok (Shape.bound f M B))
    (hops : p.tileOps = f.source.tileOps) :
    runCTA f R M B i σ p = runCTA f R M B i σ f.source := by
  unfold runCTA
  rw [hbind, specialization f M B, hops]

private theorem tilelangSoftmax_runs_mem (f : Form) (M B : Nat)
    (hB : 0 < B) (hM : M ≤ 2^31) (hB31 : B < 2^31)
    (s : BlockState) (hi : s.pids 0 < M) :
    ∃ σ', runCTA f .triv M B (s.pids 0) (liftSoftmaxDist s) f.source = some σ' ∧
      (projectSoftmaxDist s σ').mem = softmaxOutMem B s := by
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)
  have hv : Valid M B (s.pids 0) (liftSoftmaxDist s) :=
    ⟨hB, hi, hM, hB31, liftSoftmaxDist_numRanks s⟩
  have hx : Input (s.pids 0) (liftSoftmaxDist s) xs := liftSoftmaxDist_input (s.pids 0) B s
  have hw : Writes f .triv M B (s.pids 0) (liftSoftmaxDist s) (naiveSoftmaxMath xs) := by
    cases f with
    | naive => exact naive_softmax .triv hv hx
    | stable => exact stable_softmax .triv hv hx
    | batch => exact batch_softmax .triv hv hx
    | online => exact online_softmax .triv hv hx (liftSoftmaxDist_seed s)
  obtain ⟨σ', hrun, hvals, hframe⟩ := hw
  refine ⟨σ', hrun, ?_⟩
  funext r o
  simp only [projectSoftmaxDist, softmaxOutMem]
  by_cases hr : r = ⟨"y"⟩
  · subst hr
    simp only [↓reduceIte]
    by_cases ho : s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B
    · have hlt : o - s.pids 0 * B < B := by omega
      let j : Fin B := ⟨o - s.pids 0 * B, hlt⟩
      have hcell := hvals j
      have hoff : s.pids 0 * B + j.val = o := by simp [j]; omega
      have haddr : globalCell "Out" (s.pids 0) B j.val = ⟨.global 0, ⟨"Out"⟩, o⟩ := by
        simp [globalCell, hoff]
      rw [haddr] at hcell
      rw [hcell, dif_pos ⟨trivial, ho⟩]
      have htriv : RoundingModel.triv.round f.dtype (naiveSoftmaxMath xs j) = naiveSoftmaxMath xs j := rfl
      rw [htriv]
      have herase : ∀ (d : FloatDType) (v : ℝ),
          (match floatCell d (some v) with
           | ⟨.nat, _⟩ => s.mem ⟨"y"⟩ o
           | c => c.eraseDType) = MemCell.real v := by
        intro d v; cases d <;> rfl
      exact herase f.dtype (naiveSoftmaxMath xs j)
    · rw [dif_neg (fun ⟨_, h1, h2⟩ => ho ⟨h1, h2⟩)]
      have hmiss : ∀ j : Fin B, (⟨.global 0, ⟨"Out"⟩, o⟩ : Addr) ≠ globalCell "Out" (s.pids 0) B j.val := by
        intro j heq
        have hoff := congrArg Addr.offset heq
        simp only [globalCell] at hoff
        exact ho ⟨by omega, by omega⟩
      rw [hframe _ rfl hmiss, liftSoftmaxDist_out]
      rfl
  · simp [hr]

open Classical in
/-- Pin-guarded `Projection` for K-L.4 TileLang softmax onto `tilelangSoftmaxAlg M B`.
A quoted `Program` lowers if and only if it matches the exact K-L.4 pin (`Shape.bound f M B`
and `f.source.tileOps`); adequacy holds for every rounding model `R` and every `BlockState s`. -/
def tilelangSoftmaxProjection (f : Form) (M B : Nat)
    (hB : 0 < B) (hM : M ≤ 2^31) (hB31 : B < 2^31) :
    Projection (tilelangSoftmaxFrontend f M B) where
  lower p :=
    if p.bind [(`M, .integer M), (`B, .integer B)] = .ok (Shape.bound f M B) ∧
        p.tileOps = f.source.tileOps
    then some (tilelangSoftmaxAlg M B)
    else none
  ports p k hk := by
    split_ifs at hk with hpin
    cases hk; exact ⟨rfl, rfl⟩
  adequate p k hk R s := by
    split_ifs at hk with hpin
    cases hk
    obtain ⟨hbind, hops⟩ := hpin
    change (execR R (tilelangSoftmaxAlg M B) s).map BlockState.mem =
      ((runCTA f .triv M B (s.pids 0) (liftSoftmaxDist s) p).map
        (projectSoftmaxDist s)).map BlockState.mem
    rw [runCTA_eq_of_pin f .triv M B (s.pids 0) (liftSoftmaxDist s) p hbind hops]
    by_cases hi : s.pids 0 < M
    · obtain ⟨f1, hf1, hmem1⟩ := execR_tilelangSoftmaxAlg_in R M B s hi
      obtain ⟨σ', hσ', hmem2⟩ := tilelangSoftmax_runs_mem f M B hB hM hB31 s hi
      rw [hf1, hσ']
      simp [hmem1, hmem2]
    · rw [execR_tilelangSoftmaxAlg_oob R M B s hi]
      have hnone : runCTA f .triv M B (s.pids 0) (liftSoftmaxDist s) f.source = none := by
        simp [runCTA, guard, hi]
      rw [hnone]
      rfl

private theorem tilelangSoftmaxProjection_lowers (f : Form) (M B : Nat)
    (hB : 0 < B) (hM : M ≤ 2^31) (hB31 : B < 2^31) :
    (tilelangSoftmaxProjection f M B hB hM hB31).lower f.source = some (tilelangSoftmaxAlg M B) := by
  simp [tilelangSoftmaxProjection, specialization f M B]

/-- Any cell whose `readMem` value is strictly nonzero must hold that exact `.real` `MemCell`.
Used to recover exact `MemCell` output equality for Triton softmax without re-stepping kernels. -/
private theorem mem_eq_real_of_readMem_ne_zero {s : BlockState} {r : RegionName} {o : Nat} {v : ℝ}
    (hread : s.readMem r o = v) (hne : v ≠ 0) :
    s.mem r o = MemCell.real v := by
  unfold BlockState.readMem at hread
  cases hcell : s.mem r o with
  | mk dt val =>
    rw [hcell] at hread
    cases dt with
    | real =>
      cases val with
      | none => simp [MemCell.readAs] at hread; exact absurd hread.symm hne
      | some w =>
        simp [MemCell.readAs] at hread
        subst hread
        rfl
    | _ =>
      simp [MemCell.readAs] at hread
      exact absurd hread.symm hne

private theorem naiveSoftmaxMath_pos {B : Nat} (hB : 0 < B) (xs : Fin B → ℝ) (j : Fin B) :
    0 < naiveSoftmaxMath xs j :=
  div_pos (Real.exp_pos (xs j)) (div_pos_denominator hB xs)

private theorem toAlgorithm?_ports {ck : ComputeKernel} {alg : AlgKernel}
    (h : ck.toAlgorithm? = .ok alg) :
    alg.inputs = ck.inputs ∧ alg.outputs = ck.outputs := by
  cases ck with
  | mk ins outs body =>
    unfold ComputeKernel.toAlgorithm? at h
    cases hbody : ComputeStmt.listToAlgorithm? body with
    | error e =>
      change (ComputeStmt.listToAlgorithm? body >>= _) = _ at h
      rw [hbody] at h
      cases h
    | ok b =>
      change (ComputeStmt.listToAlgorithm? body >>= _) = _ at h
      rw [hbody] at h
      cases h
      simp [ComputeKernel.inputs, ComputeKernel.outputs, hbody]

private theorem eraseDType_ports (ck : ComputeKernel) (k : AlgKernel)
    (h : ck.toAlgorithm? = .ok k) :
    ck.eraseDType.inputs = k.inputs ∧ ck.eraseDType.outputs = k.outputs := by
  simp [ComputeKernel.eraseDType, h, ComputeKernel.fromKernelBody, Kernel.eraseDType,
    ComputeKernel.inputs, ComputeKernel.outputs]

/-- **Shared cross-frontend equivalence bridge** reused across all four K-L.4 softmax variants
and across the cross-variant (Triton online ≡ TileLang batch) theorem: any Triton `ComputeKernel`
with ports `["x"]` / `["y"]` whose real-execution theorem writes `naiveSoftmaxMath` with
frame preservation satisfies frozen `CrossFrontendEquiv` against any K-L.4 TileLang softmax form. -/
theorem softmax_crossFrontend_of_region_run
    (ck : ComputeKernel) (alg : AlgKernel) (f : Form) (M B : Nat)
    (hB : 0 < B) (hM : M ≤ 2^31) (hB31 : B < 2^31)
    (s : BlockState) (hi : s.pids 0 < M)
    (hlow : ck.toAlgorithm? = .ok alg)
    (hin : ck.inputs = [⟨"x"⟩]) (hout : ck.outputs = [⟨"y"⟩])
    (hrun : ∃ t, exec alg s = some t ∧
      (∀ j : Fin B, t.readMem ⟨"y"⟩ (s.pid * B + j.val) =
        naiveSoftmaxMath (fun k : Fin B => s.readMem ⟨"x"⟩ (s.pid * B + k.val)) j) ∧
      (∀ r o, (r ≠ ⟨"y"⟩ ∨ ∀ j : Fin B, o ≠ s.pid * B + j.val) → t.mem r o = s.mem r o)) :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection f M B hB hM hB31) ck f.source .triv s := by
  have htritLow : tritonProjection.lower ck = some alg := by
    change ck.toAlgorithm?.toOption = some alg
    rw [hlow]; rfl
  have htlLow := tilelangSoftmaxProjection_lowers f M B hB hM hB31
  obtain ⟨halgIn, halgOut⟩ := toAlgorithm?_ports hlow
  obtain ⟨t, htExec, htVal, htFrame⟩ := hrun
  have htExecR : execR .triv alg s = some t := by
    rw [execR_triv]; exact htExec
  obtain ⟨u, huExecR, huMem⟩ := execR_tilelangSoftmaxAlg_in .triv M B s hi
  obtain ⟨σ', hσ', _⟩ := tilelangSoftmax_runs_mem f M B hB hM hB31 s hi
  have htMem : t.mem = softmaxOutMem B s := by
    funext r o
    simp only [softmaxOutMem]
    by_cases hhit : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B
    · rw [dif_pos hhit]
      obtain ⟨rfl, hge, hlt⟩ := hhit
      let j : Fin B := ⟨o - s.pids 0 * B, by omega⟩
      have hoff : s.pid * B + j.val = o := by
        change s.pids 0 * B + (o - s.pids 0 * B) = o; omega
      have hread : t.readMem ⟨"y"⟩ o =
          naiveSoftmaxMath (fun k : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + k.val)) j := by
        rw [← hoff]; exact htVal j
      exact mem_eq_real_of_readMem_ne_zero hread (naiveSoftmaxMath_pos hB _ j).ne'
    · rw [dif_neg hhit]
      apply htFrame
      by_cases hr : r = ⟨"y"⟩
      · right
        intro j heq
        apply hhit
        refine ⟨hr, ?_, ?_⟩
        · change s.pids 0 * B ≤ o; rw [heq]; change s.pids 0 * B ≤ s.pids 0 * B + j.val; omega
        · change o < s.pids 0 * B + B; rw [heq]; change s.pids 0 * B + j.val < s.pids 0 * B + B; omega
      · exact Or.inl hr
  have htritIn : tritonFrontend.inputs ck = [⟨"x"⟩] := by
    simp [tritonFrontend, hlow, Except.toOption, halgIn, hin]
  have htritOut : tritonFrontend.outputs ck = [⟨"y"⟩] := by
    simp [tritonFrontend, hlow, Except.toOption, halgOut, hout]
  refine ⟨alg, tilelangSoftmaxAlg M B, htritLow, htlLow, htritIn, htritOut,
    ⟨t, by simp [tritonFrontend, hlow, Except.toOption, htExecR]⟩,
    ⟨projectSoftmaxDist s σ', by simp [tilelangSoftmaxFrontend, hσ']⟩, ?_⟩
  intro out
  simp only [ambientOutput, htExecR, huExecR, Option.some.injEq, exists_eq_left']
  rw [htMem, huMem]

/-! ## Section 2: Universal Symbolic Cross-Frontend Equivalence Theorems (K-L.4 Softmax) -/

/-- **Worked Pair 1 (Batch Stable Softmax, universal):**
Unmodified Triton `(OnlineSoftmax.batchSoftmaxIO B).kernel` ≡ unmodified TileLang
`batchKernel` via frozen `CrossFrontendEquiv` under `RoundingModel.triv`. -/
theorem batchSoftmax_crossFrontend_equiv (M B : Nat)
    (hB : 0 < B) (hM : M ≤ 2^31) (hB31 : B < 2^31)
    (s : BlockState) (hi : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .batch M B hB hM hB31)
      (OnlineSoftmax.batchSoftmaxIO B).kernel batchKernel .triv s := by
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pid * B + j.val)
  have hlow : (OnlineSoftmax.batchSoftmaxIO B).kernel.toAlgorithm? =
      .ok (OnlineSoftmax.RealSource.batchSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).toAlgKernel := by
    change (OnlineSoftmax.Kernels.stableSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).eraseDType.toAlgorithm? = _
    rw [OnlineSoftmax.RealSource.stable_projection]
    exact OnlineSoftmax.RealSource.stable_projectable ⟨"x"⟩ ⟨"y"⟩ B
  have hreg : ∃ t, exec (OnlineSoftmax.RealSource.batchSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).toAlgKernel s = some t ∧
      (∀ j : Fin B, t.readMem ⟨"y"⟩ (s.pid * B + j.val) = naiveSoftmaxMath xs j) ∧
      (∀ r o, (r ≠ ⟨"y"⟩ ∨ ∀ j : Fin B, o ≠ s.pid * B + j.val) → t.mem r o = s.mem r o) := by
    obtain ⟨t, ht, hv, hf⟩ := OnlineSoftmax.batchSoftmax_region_run B hB s xs (fun _ => rfl)
    refine ⟨t, ht, fun j => ?_, hf⟩
    rw [hv j, (OnlineSoftmax.online_softmax_recurrence_eq_batch hB xs).1,
      (OnlineSoftmax.online_softmax_recurrence_eq_batch hB xs).2]
    exact (congrFun (naive_eq_stable xs (tileMax hB xs)) j).symm
  have hports := eraseDType_ports (OnlineSoftmax.Kernels.batchSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B) _ rfl
  exact softmax_crossFrontend_of_region_run _ _ .batch M B hB hM hB31 s hi hlow
    hports.1 hports.2 hreg

/-- **Worked Pair 2 (Two-Pass Online Softmax, universal):**
Unmodified Triton `(OnlineSoftmax.onlineSoftmaxIO B).kernel` ≡ unmodified TileLang
`onlineKernel` via frozen `CrossFrontendEquiv` under `RoundingModel.triv`. -/
theorem onlineSoftmax_crossFrontend_equiv (M B : Nat)
    (hB : 0 < B) (hM : M ≤ 2^31) (hB31 : B < 2^31)
    (s : BlockState) (hi : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .online M B hB hM hB31)
      (OnlineSoftmax.onlineSoftmaxIO B).kernel onlineKernel .triv s := by
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pid * B + j.val)
  have hlow : (OnlineSoftmax.onlineSoftmaxIO B).kernel.toAlgorithm? =
      .ok (OnlineSoftmax.RealSource.onlineSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).toAlgKernel := by
    change (OnlineSoftmax.Kernels.onlineSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).eraseDType.toAlgorithm? = _
    rw [OnlineSoftmax.RealSource.online_projection]
    exact OnlineSoftmax.RealSource.online_projectable ⟨"x"⟩ ⟨"y"⟩ B
  have hreg : ∃ t, exec (OnlineSoftmax.RealSource.onlineSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).toAlgKernel s = some t ∧
      (∀ j : Fin B, t.readMem ⟨"y"⟩ (s.pid * B + j.val) = naiveSoftmaxMath xs j) ∧
      (∀ r o, (r ≠ ⟨"y"⟩ ∨ ∀ j : Fin B, o ≠ s.pid * B + j.val) → t.mem r o = s.mem r o) := by
    obtain ⟨t, ht, hv, hf⟩ := OnlineSoftmax.online_output_run B hB s xs (fun _ => rfl)
    refine ⟨t, ht, fun j => ?_, hf⟩
    rw [hv j]
    exact (congrFun (naive_eq_stable xs (tileMax hB xs)) j).symm
  have hports := eraseDType_ports (OnlineSoftmax.Kernels.onlineSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B) _ rfl
  exact softmax_crossFrontend_of_region_run _ _ .online M B hB hM hB31 s hi hlow
    hports.1 hports.2 hreg

/-- **Worked Pair 3 (SoftmaxStable BF16-output source, universal):**
Unmodified Triton `(SoftmaxStableCorrect.stableIO B).kernel` ≡ unmodified TileLang
`stableKernel` via frozen `CrossFrontendEquiv` under `RoundingModel.triv`. -/
theorem stableSoftmax_crossFrontend_equiv (M B : Nat)
    (hB : 0 < B) (hM : M ≤ 2^31) (hB31 : B < 2^31)
    (s : BlockState) (hi : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .stable M B hB hM hB31)
      (SoftmaxStableCorrect.stableIO B).kernel stableKernel .triv s := by
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pid * B + j.val)
  have hlow : (SoftmaxStableCorrect.stableIO B).kernel.toAlgorithm? =
      .ok (OnlineSoftmax.RealSource.batchSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).toAlgKernel :=
    SoftmaxStableCorrect.stable_projection ⟨"x"⟩ ⟨"y"⟩ B
  have hreg : ∃ t, exec (OnlineSoftmax.RealSource.batchSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).toAlgKernel s = some t ∧
      (∀ j : Fin B, t.readMem ⟨"y"⟩ (s.pid * B + j.val) = naiveSoftmaxMath xs j) ∧
      (∀ r o, (r ≠ ⟨"y"⟩ ∨ ∀ j : Fin B, o ≠ s.pid * B + j.val) → t.mem r o = s.mem r o) := by
    obtain ⟨t, ht, hv, hf⟩ := OnlineSoftmax.batchSoftmax_region_run B hB s xs (fun _ => rfl)
    refine ⟨t, ht, fun j => ?_, hf⟩
    rw [hv j, (OnlineSoftmax.online_softmax_recurrence_eq_batch hB xs).1,
      (OnlineSoftmax.online_softmax_recurrence_eq_batch hB xs).2]
    exact (congrFun (naive_eq_stable xs (tileMax hB xs)) j).symm
  have hports := eraseDType_ports (SoftmaxStable.Kernels.stable_softmaxKernel ⟨"x"⟩ ⟨"y"⟩ B) _ rfl
  exact softmax_crossFrontend_of_region_run _ _ .stable M B hB hM hB31 s hi hlow
    hports.1 hports.2 hreg

/-- **Worked Pair 4 (Naive Softmax BF16-output source, universal):**
Unmodified Triton `(SoftmaxStableCorrect.naiveIO B).kernel` ≡ unmodified TileLang
`naiveKernel` via frozen `CrossFrontendEquiv` under `RoundingModel.triv`. -/
theorem naiveSoftmax_crossFrontend_equiv (M B : Nat)
    (hB : 0 < B) (hM : M ≤ 2^31) (hB31 : B < 2^31)
    (s : BlockState) (hi : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .naive M B hB hM hB31)
      (SoftmaxStableCorrect.naiveIO B).kernel naiveKernel .triv s := by
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pid * B + j.val)
  have hlow : (SoftmaxStableCorrect.naiveIO B).kernel.toAlgorithm? =
      .ok (SoftmaxStableCorrect.naiveMathKernel ⟨"x"⟩ ⟨"y"⟩ B).toAlgKernel :=
    SoftmaxStableCorrect.naive_projection ⟨"x"⟩ ⟨"y"⟩ B
  have hreg : ∃ t, exec (SoftmaxStableCorrect.naiveMathKernel ⟨"x"⟩ ⟨"y"⟩ B).toAlgKernel s = some t ∧
      (∀ j : Fin B, t.readMem ⟨"y"⟩ (s.pid * B + j.val) = naiveSoftmaxMath xs j) ∧
      (∀ r o, (r ≠ ⟨"y"⟩ ∨ ∀ j : Fin B, o ≠ s.pid * B + j.val) → t.mem r o = s.mem r o) := by
    obtain ⟨t, ht, hv, hf⟩ := SoftmaxStableCorrect.naive_region_run B s xs (fun _ => rfl)
    exact ⟨t, ht, hv, hf⟩
  have hports := eraseDType_ports (SoftmaxStable.Kernels.naive_softmaxKernel ⟨"x"⟩ ⟨"y"⟩ B) _ rfl
  exact softmax_crossFrontend_of_region_run _ _ .naive M B hB hM hB31 s hi hlow
    hports.1 hports.2 hreg

/-- **Cross-Variant Worked Pair (Triton 2-pass Online ≡ TileLang A5.5 Batch, universal):**
Two algorithmically distinct implementations — Triton's 2-pass online scalar recurrence
(`OnlineSoftmax.onlineSoftmaxIO B`) and TileLang's fragment-reduction batch kernel
(`batchKernel`, using signed A5.5 `T.reduce_max` + `T.reduce_sum`) — satisfy frozen
`CrossFrontendEquiv` under `RoundingModel.triv`. -/
theorem tritonOnline_tilelangBatch_crossFrontend_equiv (M B : Nat)
    (hB : 0 < B) (hM : M ≤ 2^31) (hB31 : B < 2^31)
    (s : BlockState) (hi : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .batch M B hB hM hB31)
      (OnlineSoftmax.onlineSoftmaxIO B).kernel batchKernel .triv s := by
  let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pid * B + j.val)
  have hlow : (OnlineSoftmax.onlineSoftmaxIO B).kernel.toAlgorithm? =
      .ok (OnlineSoftmax.RealSource.onlineSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).toAlgKernel := by
    change (OnlineSoftmax.Kernels.onlineSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).eraseDType.toAlgorithm? = _
    rw [OnlineSoftmax.RealSource.online_projection]
    exact OnlineSoftmax.RealSource.online_projectable ⟨"x"⟩ ⟨"y"⟩ B
  have hreg : ∃ t, exec (OnlineSoftmax.RealSource.onlineSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B).toAlgKernel s = some t ∧
      (∀ j : Fin B, t.readMem ⟨"y"⟩ (s.pid * B + j.val) = naiveSoftmaxMath xs j) ∧
      (∀ r o, (r ≠ ⟨"y"⟩ ∨ ∀ j : Fin B, o ≠ s.pid * B + j.val) → t.mem r o = s.mem r o) := by
    obtain ⟨t, ht, hv, hf⟩ := OnlineSoftmax.online_output_run B hB s xs (fun _ => rfl)
    refine ⟨t, ht, fun j => ?_, hf⟩
    rw [hv j]
    exact (congrFun (naive_eq_stable xs (tileMax hB xs)) j).symm
  have hports := eraseDType_ports (OnlineSoftmax.Kernels.onlineSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ B) _ rfl
  exact softmax_crossFrontend_of_region_run _ _ .batch M B hB hM hB31 s hi hlow
    hports.1 hports.2 hreg

/-! ## Section 3: Closed Zero-Binder Concrete Positive Witnesses & Both-Side Readback -/

/-- Concrete nonconstant second-row input state (`M = 2, B = 2, pid = 1`):
row 1 holds `x[2] = 0, x[3] = 1`; all other cells (including every initial `y` cell) hold
the sentinel `41` outside `(0, 1)`. -/
def sampleState : BlockState :=
  { (default : BlockState) with
    pids := fun _ => 1
    mem := fun r o =>
      if r = ⟨"x"⟩ ∧ o = 2 then MemCell.real 0
      else if r = ⟨"x"⟩ ∧ o = 3 then MemCell.real 1
      else MemCell.real 41 }

private theorem h2pos : 0 < (2 : Nat) := by decide
private theorem h2le : (2 : Nat) ≤ 2^31 := by decide
private theorem h2lt : (2 : Nat) < 2^31 := by decide
private theorem hSamplePid : sampleState.pids 0 < 2 := by decide

/-- Closed zero-binder positive witness: batch softmax on `sampleState`. -/
theorem batchSoftmax_positive_closed :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .batch 2 2 h2pos h2le h2lt)
      (OnlineSoftmax.batchSoftmaxIO 2).kernel batchKernel .triv sampleState :=
  batchSoftmax_crossFrontend_equiv 2 2 h2pos h2le h2lt sampleState hSamplePid

/-- Closed zero-binder positive witness: two-pass online softmax on `sampleState`. -/
theorem onlineSoftmax_positive_closed :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .online 2 2 h2pos h2le h2lt)
      (OnlineSoftmax.onlineSoftmaxIO 2).kernel onlineKernel .triv sampleState :=
  onlineSoftmax_crossFrontend_equiv 2 2 h2pos h2le h2lt sampleState hSamplePid

/-- Closed zero-binder positive witness: Triton online ≡ TileLang batch on `sampleState`. -/
theorem tritonOnline_tilelangBatch_positive_closed :
    CrossFrontendEquiv tritonProjection
      (tilelangSoftmaxProjection .batch 2 2 h2pos h2le h2lt)
      (OnlineSoftmax.onlineSoftmaxIO 2).kernel batchKernel .triv sampleState :=
  tritonOnline_tilelangBatch_crossFrontend_equiv 2 2 h2pos h2le h2lt sampleState hSamplePid

private theorem sample_read_x2 : sampleState.readMem ⟨"x"⟩ 2 = 0 := by
  simp [sampleState, BlockState.readMem, MemCell.real, MemCell.of, MemCell.readAs]

private theorem sample_read_x3 : sampleState.readMem ⟨"x"⟩ 3 = 1 := by
  simp [sampleState, BlockState.readMem, MemCell.real, MemCell.of, MemCell.readAs]

private theorem sample_softmax_0 :
    naiveSoftmaxMath (fun j : Fin 2 => sampleState.readMem ⟨"x"⟩ (1 * 2 + j.val)) ⟨0, by decide⟩ =
      1 / (1 + Real.exp 1) := by
  simp [naiveSoftmaxMath, Fin.sum_univ_two, sample_read_x2, sample_read_x3]

private theorem sample_softmax_1 :
    naiveSoftmaxMath (fun j : Fin 2 => sampleState.readMem ⟨"x"⟩ (1 * 2 + j.val)) ⟨1, by decide⟩ =
      Real.exp 1 / (1 + Real.exp 1) := by
  simp [naiveSoftmaxMath, Fin.sum_univ_two, sample_read_x2, sample_read_x3]

/-- Closed concrete both-side output readback on `sampleState`:
both Triton (`onlineSoftmaxIO 2`) and TileLang (`onlineKernel` via pinned `Softmax.runCTA`)
succeed, write exact distinct values `1 / (1 + e)` at `y[2]` and `e / (1 + e)` at `y[3]`
(neither equal to the initial sentinel `41`, and `y[2] ≠ y[3]`), and preserve untouched
sentinels `y[0] = 41` and `y[4] = 41`. -/
theorem sampleState_concrete_readback :
    ∃ u v,
      tritonFrontend.run (OnlineSoftmax.onlineSoftmaxIO 2).kernel .triv sampleState = some u ∧
      (tilelangSoftmaxFrontend .online 2 2).run onlineKernel .triv sampleState = some v ∧
      u.mem ⟨"y"⟩ 2 = MemCell.real (1 / (1 + Real.exp 1)) ∧
      v.mem ⟨"y"⟩ 2 = MemCell.real (1 / (1 + Real.exp 1)) ∧
      u.mem ⟨"y"⟩ 3 = MemCell.real (Real.exp 1 / (1 + Real.exp 1)) ∧
      v.mem ⟨"y"⟩ 3 = MemCell.real (Real.exp 1 / (1 + Real.exp 1)) ∧
      u.mem ⟨"y"⟩ 2 ≠ u.mem ⟨"y"⟩ 3 ∧
      u.mem ⟨"y"⟩ 0 = MemCell.real 41 ∧
      v.mem ⟨"y"⟩ 0 = MemCell.real 41 ∧
      u.mem ⟨"y"⟩ 4 = MemCell.real 41 ∧
      v.mem ⟨"y"⟩ 4 = MemCell.real 41 := by
  have hlow : (OnlineSoftmax.onlineSoftmaxIO 2).kernel.toAlgorithm? =
      .ok (OnlineSoftmax.RealSource.onlineSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ 2).toAlgKernel := by
    change (OnlineSoftmax.Kernels.onlineSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ 2).eraseDType.toAlgorithm? = _
    rw [OnlineSoftmax.RealSource.online_projection]
    exact OnlineSoftmax.RealSource.online_projectable ⟨"x"⟩ ⟨"y"⟩ 2
  let xs : Fin 2 → ℝ := fun j => sampleState.readMem ⟨"x"⟩ (sampleState.pid * 2 + j.val)
  obtain ⟨u, huExec, huVal, huFrame⟩ := OnlineSoftmax.online_output_run 2 h2pos sampleState xs (fun _ => rfl)
  obtain ⟨σ', hσ', hσMem⟩ := tilelangSoftmax_runs_mem .online 2 2 h2pos h2le h2lt sampleState hSamplePid
  have hpid01 : sampleState.pids 0 = 1 := rfl
  rw [hpid01] at hσ'
  change runCTA .online .triv 2 2 1 (liftSoftmaxDist sampleState) onlineKernel = some σ' at hσ'
  have hread2 : u.readMem ⟨"y"⟩ 2 = 1 / (1 + Real.exp 1) := by
    have h := huVal ⟨0, by decide⟩
    have hst : stableSoftmaxMath xs (tileMax h2pos xs) ⟨0, by decide⟩ =
        naiveSoftmaxMath xs ⟨0, by decide⟩ :=
      (congrFun (naive_eq_stable xs (tileMax h2pos xs)) ⟨0, by decide⟩).symm
    change u.readMem ⟨"y"⟩ (sampleState.pid * 2 + 0) =
      stableSoftmaxMath xs (tileMax h2pos xs) ⟨0, by decide⟩ at h
    rw [hst] at h
    change u.readMem ⟨"y"⟩ (1 * 2 + 0) =
      naiveSoftmaxMath (fun j : Fin 2 => sampleState.readMem ⟨"x"⟩ (1 * 2 + j.val)) ⟨0, by decide⟩ at h
    exact h.trans sample_softmax_0
  have hread3 : u.readMem ⟨"y"⟩ 3 = Real.exp 1 / (1 + Real.exp 1) := by
    have h := huVal ⟨1, by decide⟩
    have hst : stableSoftmaxMath xs (tileMax h2pos xs) ⟨1, by decide⟩ =
        naiveSoftmaxMath xs ⟨1, by decide⟩ :=
      (congrFun (naive_eq_stable xs (tileMax h2pos xs)) ⟨1, by decide⟩).symm
    change u.readMem ⟨"y"⟩ (sampleState.pid * 2 + 1) =
      stableSoftmaxMath xs (tileMax h2pos xs) ⟨1, by decide⟩ at h
    rw [hst] at h
    change u.readMem ⟨"y"⟩ (1 * 2 + 1) =
      naiveSoftmaxMath (fun j : Fin 2 => sampleState.readMem ⟨"x"⟩ (1 * 2 + j.val)) ⟨1, by decide⟩ at h
    exact h.trans sample_softmax_1
  refine ⟨u, projectSoftmaxDist sampleState σ', ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [tritonFrontend, hlow, Except.toOption, execR_triv, huExec]
  · simp [tilelangSoftmaxFrontend, hpid01, hσ']
  · exact mem_eq_real_of_readMem_ne_zero hread2 (by positivity)
  · rw [hσMem]; simp only [softmaxOutMem, hpid01,
      show (⟨"y"⟩ : RegionName) = ⟨"y"⟩ ∧ 1 * 2 ≤ 2 ∧ 2 < 1 * 2 + 2 by decide]
    exact congrArg MemCell.real sample_softmax_0
  · exact mem_eq_real_of_readMem_ne_zero hread3 (by positivity)
  · rw [hσMem]; simp only [softmaxOutMem, hpid01,
      show (⟨"y"⟩ : RegionName) = ⟨"y"⟩ ∧ 1 * 2 ≤ 3 ∧ 3 < 1 * 2 + 2 by decide]
    exact congrArg MemCell.real sample_softmax_1
  · intro heq
    have hEqVal : (1 : ℝ) / (1 + Real.exp 1) = Real.exp 1 / (1 + Real.exp 1) := by
      rw [← hread2, ← hread3]
      simp [BlockState.readMem, heq]
    have hden : 0 < 1 + Real.exp 1 := by positivity
    have hmul : (1 : ℝ) * (1 + Real.exp 1) = Real.exp 1 * (1 + Real.exp 1) :=
      (div_eq_div_iff hden.ne' hden.ne').mp hEqVal
    have h1 : (1 : ℝ) = Real.exp 1 := mul_right_cancel₀ hden.ne' hmul
    have hgt : (1 : ℝ) < Real.exp 1 := by
      have := Real.add_one_lt_exp (show (1 : ℝ) ≠ 0 by norm_num)
      linarith
    linarith
  · rw [huFrame ⟨"y"⟩ 0 (Or.inr fun j => by fin_cases j <;> simp [sampleState, BlockState.pid])]
    simp [sampleState]
  · rw [hσMem]; simp [softmaxOutMem, sampleState]
  · rw [huFrame ⟨"y"⟩ 4 (Or.inr fun j => by fin_cases j <;> simp [sampleState, BlockState.pid])]
    simp [sampleState]
  · rw [hσMem]; simp [softmaxOutMem, sampleState]

/-! ## Section 4: Committed Mutated-Quotation-With-Old-Pin Failure Controls (`#2309` / `#2312` / `#2328`) -/

/-- Mutated TileLang batch softmax quotation: identical to `batchKernel` (same
`T.reduce_max` and `T.reduce_sum` tile calls, fast math off) except the final store doubles
the normalized output (`(E[0, j] / Total[0]) * 2.0`). -/
def mutatedBatchDoubledStore : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def stableSoftmaxKernel(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Row = T.alloc_fragment([1, B], T.float32);
      E = T.alloc_fragment([1, B], T.float32);
      Total = T.alloc_fragment([1], T.float32);
      Peak = T.alloc_fragment([1], T.float32);
      for j in T.serial(B): {
        Row[0, j] = X[i, j]
      };
      T.reduce_max(Row, Peak, dim=1, clear=True);
      for j in T.serial(B): {
        E[0, j] = T.exp2((Row[0, j] - Peak[0]) * Consts[0])
      };
      T.reduce_sum(E, Total, dim=1, clear=True);
      for j in T.serial(B): {
        Out[i, j] = (E[0, j] / Total[0]) * 2.0
      }
    };
    return Out
  }
}

/-- Mutated TileLang online softmax quotation: identical to `onlineKernel` (fast math
off, empty `tileOps`) except the online running-sum rescale factor `scale *` is dropped. -/
def mutatedOnlineMissingRescale : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def onlineSoftmaxKernel(X, Consts, M, B): {
    X: T.Tensor([M, B], T.float32);
    Consts: T.Tensor([2], T.float32);
    Out = T.empty([M, B], T.float32);
    with T.Kernel(M, threads=1) as i: {
      Peak = T.alloc_local([1], T.float32);
      Total = T.alloc_local([1], T.float32);
      Peak[0] = Consts[1];
      Total[0] = 0.0;
      for j in T.serial(B): {
        x = X[i, j];
        next_peak = T.if_then_else(Peak[0] < x, x, Peak[0]);
        scale = T.exp2((Peak[0] - next_peak) * Consts[0]);
        term = T.exp2((x - next_peak) * Consts[0]);
        Total[0] = Total[0] + term;
        Peak[0] = next_peak
      };
      for j in T.serial(B): {
        Out[i, j] = T.exp2((X[i, j] - Peak[0]) * Consts[0]) / Total[0]
      }
    };
    return Out
  }
}

/-- **Committed pin-failure control 1 (batch softmax, doubled store):**
`mutatedBatchDoubledStore` is admitted (`accepted = Bool.true`) and retains the exact same
`tileOps` as `batchKernel`, yet fails the K-L.4 `runCTA` pin check with `none` on
`sampleState`, refuting `CrossFrontendEquiv` under EVERY `Projection P₂` (paired with
`batchSoftmax_positive_closed` on the exact same `sampleState`). -/
theorem pin_control_batch_doubled_store_fails :
    mutatedBatchDoubledStore.accepted = Bool.true ∧
    mutatedBatchDoubledStore.tileOps = batchKernel.tileOps ∧
    runCTA .batch .triv 2 2 1 (liftSoftmaxDist sampleState) mutatedBatchDoubledStore = none ∧
    ∀ P₂ : Projection (tilelangSoftmaxFrontend .batch 2 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
        (OnlineSoftmax.batchSoftmaxIO 2).kernel mutatedBatchDoubledStore .triv sampleState := by
  have ha : mutatedBatchDoubledStore.accepted = Bool.true := by decide +kernel
  have hops : mutatedBatchDoubledStore.tileOps = batchKernel.tileOps := by
    rw [show batchKernel = Form.batch.source from rfl, calls .batch]
    unfold Program.tileOps
    rw [ha]
    simp [mutatedBatchDoubledStore, Statement.tileOps, tileSignature?]
    rfl
  have hbad : mutatedBatchDoubledStore.bind [(`M, .integer 2), (`B, .integer 2)] ≠
      .ok (Shape.bound .batch 2 2) := by
    intro h
    let isDiv : Except String Program → Bool := fun r =>
      match r with
      | .ok ⟨_, _, _, .direct f⟩ =>
        match (f.body[3]? : Option Statement) with
        | some (.kernel _ _ body) =>
          match body.getLast? with
          | some (.loop _ _ _ [.assign _ (.binary .div _ _)]) => Bool.true
          | _ => Bool.false
        | _ => Bool.false
      | _ => Bool.false
    exact Bool.false_ne_true (congrArg isDiv h)
  have hnone : runCTA .batch .triv 2 2 1 (liftSoftmaxDist sampleState)
      mutatedBatchDoubledStore = none := by
    simp [runCTA, guard, hbad]
  refine ⟨ha, hops, hnone, ?_⟩
  have hpid01 : sampleState.pids 0 = 1 := rfl
  intro P₂ heq
  rcases heq with ⟨_, _, _, _, _, _, _, ⟨v, hv⟩, _⟩
  simp [tilelangSoftmaxFrontend, hpid01, hnone] at hv

/-- **Committed pin-failure control 2 (online softmax, dropped rescale):**
`mutatedOnlineMissingRescale` is admitted (`accepted = Bool.true`) and retains empty
`tileOps = onlineKernel.tileOps`, yet fails the K-L.4 `runCTA` pin check with `none`
on `sampleState`, refuting `CrossFrontendEquiv` under EVERY `Projection P₂` (paired with
`onlineSoftmax_positive_closed` on the exact same `sampleState`). -/
theorem pin_control_online_missing_rescale_fails :
    mutatedOnlineMissingRescale.accepted = Bool.true ∧
    mutatedOnlineMissingRescale.tileOps = onlineKernel.tileOps ∧
    runCTA .online .triv 2 2 1 (liftSoftmaxDist sampleState) mutatedOnlineMissingRescale = none ∧
    ∀ P₂ : Projection (tilelangSoftmaxFrontend .online 2 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
        (OnlineSoftmax.onlineSoftmaxIO 2).kernel mutatedOnlineMissingRescale .triv sampleState := by
  have ha : mutatedOnlineMissingRescale.accepted = Bool.true := by decide +kernel
  have hops : mutatedOnlineMissingRescale.tileOps = onlineKernel.tileOps := by
    rw [show onlineKernel = Form.online.source from rfl, calls .online]
    unfold Program.tileOps
    rw [ha]
    simp [mutatedOnlineMissingRescale, Statement.tileOps]
    rfl
  have hbad : mutatedOnlineMissingRescale.bind [(`M, .integer 2), (`B, .integer 2)] ≠
      .ok (Shape.bound .online 2 2) := by
    intro h
    let hasMul : Except String Program → Bool := fun r =>
      match r with
      | .ok ⟨_, _, _, .direct f⟩ =>
        match (f.body[3]? : Option Statement) with
        | some (.kernel _ _ body) =>
          match (body[4]? : Option Statement) with
          | some (.loop _ _ _ loopBody) =>
            match (loopBody[4]? : Option Statement) with
            | some (.assign _ (.binary .add (.binary .mul _ _) _)) => Bool.true
            | _ => Bool.false
          | _ => Bool.false
        | _ => Bool.false
      | _ => Bool.false
    exact Bool.false_ne_true (congrArg hasMul h)
  have hnone : runCTA .online .triv 2 2 1 (liftSoftmaxDist sampleState)
      mutatedOnlineMissingRescale = none := by
    simp [runCTA, guard, hbad]
  refine ⟨ha, hops, hnone, ?_⟩
  have hpid01 : sampleState.pids 0 = 1 := rfl
  intro P₂ heq
  rcases heq with ⟨_, _, _, _, _, _, _, ⟨v, hv⟩, _⟩
  simp [tilelangSoftmaxFrontend, hpid01, hnone] at hv

/-! ## Section 5: Violated-Precondition Negative Controls (`#248`) -/

/-- **Violated kernel precondition 1 (empty row width `B = 0`, violates `0 < B`):**
On the exact same `sampleState` (where `B = 2` passes in `batchSoftmax_positive_closed` and
`onlineSoftmax_positive_closed`), changing only `B = 2` to `B = 0` causes K-L.4 `runCTA` to
fail with `none`, refuting `CrossFrontendEquiv` under EVERY `Projection P₂`. -/
theorem neg_violated_width_precondition :
    runCTA .batch .triv 2 0 1 (liftSoftmaxDist sampleState) batchKernel = none ∧
    runCTA .online .triv 2 0 1 (liftSoftmaxDist sampleState) onlineKernel = none ∧
    (∀ P₂ : Projection (tilelangSoftmaxFrontend .batch 2 0),
      ¬ CrossFrontendEquiv tritonProjection P₂
        (OnlineSoftmax.batchSoftmaxIO 0).kernel batchKernel .triv sampleState) ∧
    (∀ P₂ : Projection (tilelangSoftmaxFrontend .online 2 0),
      ¬ CrossFrontendEquiv tritonProjection P₂
        (OnlineSoftmax.onlineSoftmaxIO 0).kernel onlineKernel .triv sampleState) := by
  have hnb : runCTA .batch .triv 2 0 1 (liftSoftmaxDist sampleState) batchKernel = none := by
    simp [runCTA, guard]
  have hno : runCTA .online .triv 2 0 1 (liftSoftmaxDist sampleState) onlineKernel = none := by
    simp [runCTA, guard]
  refine ⟨hnb, hno, ?_, ?_⟩
  · have hpid01 : sampleState.pids 0 = 1 := rfl
    intro P₂ heq
    rcases heq with ⟨_, _, _, _, _, _, _, ⟨v, hv⟩, _⟩
    simp [tilelangSoftmaxFrontend, hpid01, hnb] at hv
  · have hpid01 : sampleState.pids 0 = 1 := rfl
    intro P₂ heq
    rcases heq with ⟨_, _, _, _, _, _, _, ⟨v, hv⟩, _⟩
    simp [tilelangSoftmaxFrontend, hpid01, hno] at hv

/-- Same memory contents as `sampleState`, with CTA index `pids 0 = 2 = M` violating `i < M`. -/
def oobState : BlockState :=
  { sampleState with pids := fun _ => 2 }

/-- **Violated kernel precondition 2 (out-of-grid CTA `i = M = 2`, violates `i < M`):**
Keeping the exact same memory as `sampleState` and moving only `pids 0` from `1` (`1 < 2`)
to `2` (`¬ 2 < 2`): Triton still executes on `oobState`, whereas TileLang `runCTA` fails with
`none`, refuting `CrossFrontendEquiv` under EVERY `Projection P₂`. -/
theorem neg_violated_grid_precondition :
    (∃ u, tritonFrontend.run (OnlineSoftmax.batchSoftmaxIO 2).kernel .triv oobState = some u) ∧
    runCTA .batch .triv 2 2 2 (liftSoftmaxDist oobState) batchKernel = none ∧
    ∀ P₂ : Projection (tilelangSoftmaxFrontend .batch 2 2),
      ¬ CrossFrontendEquiv tritonProjection P₂
        (OnlineSoftmax.batchSoftmaxIO 2).kernel batchKernel .triv oobState := by
  have hlow : (OnlineSoftmax.batchSoftmaxIO 2).kernel.toAlgorithm? =
      .ok (OnlineSoftmax.RealSource.batchSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ 2).toAlgKernel := by
    change (OnlineSoftmax.Kernels.stableSoftmaxKernel ⟨"x"⟩ ⟨"y"⟩ 2).eraseDType.toAlgorithm? = _
    rw [OnlineSoftmax.RealSource.stable_projection]
    exact OnlineSoftmax.RealSource.stable_projectable ⟨"x"⟩ ⟨"y"⟩ 2
  let xs : Fin 2 → ℝ := fun j => oobState.readMem ⟨"x"⟩ (oobState.pid * 2 + j.val)
  obtain ⟨u, huExec, _, _⟩ := OnlineSoftmax.batchSoftmax_region_run 2 h2pos oobState xs (fun _ => rfl)
  have hnone : runCTA .batch .triv 2 2 2 (liftSoftmaxDist oobState) batchKernel = none := by
    simp [runCTA, guard]
  refine ⟨⟨u, by simp [tritonFrontend, hlow, Except.toOption, execR_triv, huExec]⟩, hnone, ?_⟩
  have hpid02 : oobState.pids 0 = 2 := rfl
  intro P₂ heq
  rcases heq with ⟨_, _, _, _, _, _, _, ⟨v, hv⟩, _⟩
  simp [tilelangSoftmaxFrontend, hpid02, hnone] at hv

/-- Concrete CTA, shared operands `A` (`2×2`), `B` (`2×2`), mismatched `B_bad` (`3×2`), and
fragment accumulator `C` (`2×2`) for the signed A5.3 `T.gemm` precondition control. -/
private def gemmCta : Cta := ⟨0, [0]⟩
private def gemmAgent : Agent := .cta gemmCta

private def gemmA2x2 : Expr.Region :=
  { base := ⟨.shared gemmCta, ⟨"A"⟩, 0⟩, axes := [⟨2, 2⟩, ⟨2, 1⟩], dtype := .fp32 }

private def gemmB2x2 : Expr.Region :=
  { base := ⟨.shared gemmCta, ⟨"B"⟩, 0⟩, axes := [⟨2, 2⟩, ⟨2, 1⟩], dtype := .fp32 }

private def gemmB3x2 : Expr.Region :=
  { base := ⟨.shared gemmCta, ⟨"B"⟩, 0⟩, axes := [⟨3, 2⟩, ⟨2, 1⟩], dtype := .fp32 }

private def gemmC2x2 : Expr.Region :=
  { base := ⟨.fragment gemmCta, ⟨"C"⟩, 0⟩, axes := [⟨2, 2⟩, ⟨2, 1⟩], dtype := .fp32 }

/-- Concrete `DistState` holding `A = [[1, 2], [3, 4]]` and `B = [[5, 6], [7, 8]]` in shared
memory of `gemmCta`, with sentinel `99` in `C`. -/
def gemmSampleState : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .shared gemmCta ∧ p.region = ⟨"A"⟩ then
        floatCell .fp32 (some ((p.offset + 1 : Nat) : ℝ))
      else if p.space = .shared gemmCta ∧ p.region = ⟨"B"⟩ then
        floatCell .fp32 (some ((p.offset + 5 : Nat) : ℝ))
      else floatCell .fp32 (some 99) }

/-- **Discriminating positive witness for signed A5.3 `T.gemm` precondition on `gemmSampleState`:**
With matching shapes `A : [2, 2]`, `B : [2, 2]`, `C : [2, 2]`, `gemmContract supportConservative`
succeeds and computes `C[0, 0] = 1*5 + 2*7 = 19` and `C[1, 1] = 3*6 + 4*8 = 50`. -/
theorem gemm_precondition_valid_passes :
    ∃ σ',
      (gemmContract supportConservative gemmAgent gemmA2x2 gemmB2x2 gemmC2x2
        [2, 2] [2, 2] [2, 2] Bool.false Bool.false Bool.true).run gemmSampleState = some σ' ∧
      σ'.cell (gemmC2x2.addrAt [0, 0]) = floatCell .fp32 (some 19) ∧
      σ'.cell (gemmC2x2.addrAt [1, 1]) = floatCell .fp32 (some 50) := by
  have hadm : gemmAdmits supportConservative gemmAgent gemmA2x2 gemmB2x2 gemmC2x2
      [2, 2] [2, 2] [2, 2] Bool.false Bool.false = Bool.true := by decide
  have his : ((gemmContract supportConservative gemmAgent gemmA2x2 gemmB2x2 gemmC2x2
      [2, 2] [2, 2] [2, 2] Bool.false Bool.false Bool.true).run gemmSampleState).isSome = Bool.true := by
    rw [gemmContract_run_isSome]; exact hadm
  rcases Option.isSome_iff_exists.mp his with ⟨σ', hσ'⟩
  have hdims : gemmDims? gemmA2x2 gemmB2x2 gemmC2x2 Bool.false Bool.false = some (2, 2, 2) := by decide
  have hBA : (⟨"B"⟩ : RegionName) ≠ ⟨"A"⟩ := by decide
  have hrange2 : List.range 2 = [0, 1] := rfl
  have hadd : ∀ a b : ℝ, ((a : WithBot ℝ) + (b : WithBot ℝ)) = ((a + b : ℝ) : WithBot ℝ) :=
    fun _ _ => rfl
  refine ⟨σ', hσ', ?_, ?_⟩
  · rw [gemmContract_read hσ' hdims (by decide) (by decide)]
    simp [gemmDot, hrange2, gemmA, gemmB, gemmA2x2, gemmB2x2, gemmC2x2, Expr.Region.addrAt,
      Expr.offsetOf, gemmSampleState, floatCell, realValue, wmul, accumCell, Option.map₂,
      FloatDType.ofWithBot, MemCell.of, hBA]
    erw [hadd]
    norm_num
    rfl
  · rw [gemmContract_read hσ' hdims (by decide) (by decide)]
    simp [gemmDot, hrange2, gemmA, gemmB, gemmA2x2, gemmB2x2, gemmC2x2, Expr.Region.addrAt,
      Expr.offsetOf, gemmSampleState, floatCell, realValue, wmul, accumCell, Option.map₂,
      FloatDType.ofWithBot, MemCell.of, hBA]
    erw [hadd]
    norm_num
    rfl

/-- **Violated `T.gemm` precondition negative control (`#248`):**
On the exact same `gemmSampleState` (where `gemm_precondition_valid_passes` succeeds),
violating ONLY `B`'s inner `K` dimension (`[3, 2]` vs `A`'s `[2, 2]`, so `aK = 2 ≠ 3 = bK`)
causes `gemmDims? = none` and signed A5.3 `gemmContract` to fail with `none`. -/
theorem neg_violated_gemm_k_precondition :
    gemmDims? gemmA2x2 gemmB3x2 gemmC2x2 Bool.false Bool.false = none ∧
    (gemmContract supportConservative gemmAgent gemmA2x2 gemmB3x2 gemmC2x2
      [2, 2] [3, 2] [2, 2] Bool.false Bool.false Bool.true).run gemmSampleState = none := by
  have hdims : gemmDims? gemmA2x2 gemmB3x2 gemmC2x2 Bool.false Bool.false = none := by decide
  have hadm : gemmAdmits supportConservative gemmAgent gemmA2x2 gemmB3x2 gemmC2x2
      [2, 2] [3, 2] [2, 2] Bool.false Bool.false = Bool.false := by decide
  have his : ((gemmContract supportConservative gemmAgent gemmA2x2 gemmB3x2 gemmC2x2
      [2, 2] [3, 2] [2, 2] Bool.false Bool.false Bool.true).run gemmSampleState).isSome = Bool.false := by
    rw [gemmContract_run_isSome]; exact hadm
  refine ⟨hdims, ?_⟩
  cases hrun : (gemmContract supportConservative gemmAgent gemmA2x2 gemmB3x2 gemmC2x2
      [2, 2] [3, 2] [2, 2] Bool.false Bool.false Bool.true).run gemmSampleState with
  | none => rfl
  | some _ => simp [hrun] at his

/-! ## Section 6: Machine-Checked Shared-Proof Ratio Measurement (`#248`) -/

section SharedProofRatio
open Lean

private def softmaxProofRelevant (m : Name) : Bool :=
  [`bench.examples.OnlineSoftmax, `bench.examples.SoftmaxStable,
   `bench.tilelang.examples.softmax, `bench.tilelang.examples.reduce,
   `VeriTile.Triton.Math].any (·.isPrefixOf m)

/-- Follow theorem proof terms inside the softmax/reduce examples and their math layer,
counting each physical `(module, sourceLine)` at most once (exact K-L.4 `Reuse.lean` metric). -/
private def countProofLines (roots : List Name) (mustReach : List Name) :
    Elab.Command.CommandElabM (Std.HashSet (Name × Nat)) := do
  let env ← getEnv
  let modules := env.header.moduleNames
  let mut todo := roots
  let mut seen : NameSet := {}
  let mut covered : Std.HashSet (Name × Nat) := {}
  repeat
    let n :: tail := todo | break
    todo := tail
    if seen.contains n then continue
    seen := seen.insert n
    let some idx := env.getModuleIdxFor? n | continue
    let m := modules[idx.toNat]!
    if !softmaxProofRelevant m then continue
    let some (.thmInfo thm) := env.find? n | continue
    todo := thm.value.getUsedConstants.toList ++ todo
    let some loc ← findDeclarationRanges? n | continue
    for i in [loc.selectionRange.pos.line : loc.range.endPos.line + 1] do
      covered := covered.insert (m, i)
  for n in mustReach do
    unless seen.contains n do
      throwError "missing expected shared softmax proof dependency {n}"
  return covered

private def formatPct (num den : Nat) : String :=
  if den = 0 then "0.0%"
  else
    let tenths := (num * 1000 + den / 2) / den
    s!"{tenths / 10}.{tenths % 10}%"

run_cmd do
  let mustBoth := [``VeriTile.Triton.TiledSoftmax.naive_eq_stable,
    ``VeriTile.Bench.Examples.OnlineSoftmax.online_softmax_recurrence_eq_batch]
  -- 1. Full 4-form K-L.4 softmax suite (all four worked pairs in Section 2):
  let tritonAll ← countProofLines
    [``SoftmaxStableCorrect.naive_softmax_correct,
     ``SoftmaxStableCorrect.stable_softmax_correct,
     ``OnlineSoftmax.online_softmax_correctness,
     ``OnlineSoftmax.online_softmax_output_correctness] mustBoth
  let tileAll ← countProofLines
    [``VeriTile.Bench.TileLang.Examples.Softmax.naive_softmax,
     ``VeriTile.Bench.TileLang.Examples.Softmax.stable_softmax,
     ``VeriTile.Bench.TileLang.Examples.Softmax.batch_softmax,
     ``VeriTile.Bench.TileLang.Examples.Softmax.online_softmax] mustBoth
  let sharedAll := tileAll.filter tritonAll.contains
  let unionAll := tileAll.union tritonAll
  if sharedAll.isEmpty then throwError "expected shared softmax proof lines across 4-form suite"
  logInfo m!"#248 shared-proof ratio (4-form K-L.4 softmax suite): Triton={tritonAll.size}, TileLang={tileAll.size}, shared={sharedAll.size}, union={unionAll.size}, shared/union={formatPct sharedAll.size unionAll.size}, shared/TileLang={formatPct sharedAll.size tileAll.size}"

  -- 2. Focused OnlineSoftmax pair (batch + online):
  let tritonOnlinePair ← countProofLines
    [``OnlineSoftmax.online_softmax_correctness,
     ``OnlineSoftmax.online_softmax_output_correctness,
     ``OnlineSoftmax.online_softmax_flat_correctness]
    [``VeriTile.Bench.Examples.OnlineSoftmax.online_softmax_recurrence_eq_batch]
  let tileOnlinePair ← countProofLines
    [``VeriTile.Bench.TileLang.Examples.Softmax.batch_softmax,
     ``VeriTile.Bench.TileLang.Examples.Softmax.online_softmax] mustBoth
  let sharedOnlinePair := tileOnlinePair.filter tritonOnlinePair.contains
  let unionOnlinePair := tileOnlinePair.union tritonOnlinePair
  if sharedOnlinePair.isEmpty then throwError "expected shared lines in OnlineSoftmax pair"
  logInfo m!"#248 shared-proof ratio (OnlineSoftmax batch+online pair): Triton={tritonOnlinePair.size}, TileLang={tileOnlinePair.size}, shared={sharedOnlinePair.size}, union={unionOnlinePair.size}, shared/union={formatPct sharedOnlinePair.size unionOnlinePair.size}, shared/TileLang={formatPct sharedOnlinePair.size tileOnlinePair.size}"

  -- 3. Verify all five Section 2 cross-frontend equivalence theorems share the common bridge:
  let env ← getEnv
  for thmName in [``batchSoftmax_crossFrontend_equiv, ``onlineSoftmax_crossFrontend_equiv,
      ``stableSoftmax_crossFrontend_equiv, ``naiveSoftmax_crossFrontend_equiv,
      ``tritonOnline_tilelangBatch_crossFrontend_equiv] do
    let some (.thmInfo info) := env.find? thmName
      | throwError "missing cross-frontend theorem {thmName}"
    let used := info.value.getUsedConstants
    unless used.contains ``softmax_crossFrontend_of_region_run do
      throwError "theorem {thmName} does not reuse shared bridge softmax_crossFrontend_of_region_run"

end SharedProofRatio

/-! ## Section 7: Axiom and Trust-Assumption Audits -/

#axiomsClean softmax_crossFrontend_of_region_run
#axiomsClean batchSoftmax_crossFrontend_equiv
#axiomsClean onlineSoftmax_crossFrontend_equiv
#axiomsClean stableSoftmax_crossFrontend_equiv
#axiomsClean naiveSoftmax_crossFrontend_equiv
#axiomsClean tritonOnline_tilelangBatch_crossFrontend_equiv
#axiomsClean batchSoftmax_positive_closed
#axiomsClean onlineSoftmax_positive_closed
#axiomsClean tritonOnline_tilelangBatch_positive_closed
#axiomsClean sampleState_concrete_readback
#axiomsClean pin_control_batch_doubled_store_fails
#axiomsClean pin_control_online_missing_rescale_fails
#axiomsClean neg_violated_width_precondition
#axiomsClean neg_violated_grid_precondition
#axiomsClean gemm_precondition_valid_passes
#axiomsClean neg_violated_gemm_k_precondition

/--
info: Trust assumptions used by softmax_crossFrontend_of_region_run:
  none
-/
#guard_msgs in
#print_trust_assumptions softmax_crossFrontend_of_region_run

/--
info: Trust assumptions used by batchSoftmax_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions batchSoftmax_crossFrontend_equiv

/--
info: Trust assumptions used by onlineSoftmax_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions onlineSoftmax_crossFrontend_equiv

/--
info: Trust assumptions used by stableSoftmax_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions stableSoftmax_crossFrontend_equiv

/--
info: Trust assumptions used by naiveSoftmax_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions naiveSoftmax_crossFrontend_equiv

/--
info: Trust assumptions used by tritonOnline_tilelangBatch_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonOnline_tilelangBatch_crossFrontend_equiv

/--
info: Trust assumptions used by batchSoftmax_positive_closed:
  none
-/
#guard_msgs in
#print_trust_assumptions batchSoftmax_positive_closed

/--
info: Trust assumptions used by onlineSoftmax_positive_closed:
  none
-/
#guard_msgs in
#print_trust_assumptions onlineSoftmax_positive_closed

/--
info: Trust assumptions used by tritonOnline_tilelangBatch_positive_closed:
  none
-/
#guard_msgs in
#print_trust_assumptions tritonOnline_tilelangBatch_positive_closed

/--
info: Trust assumptions used by sampleState_concrete_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions sampleState_concrete_readback

/--
info: Trust assumptions used by pin_control_batch_doubled_store_fails:
  none
-/
#guard_msgs in
#print_trust_assumptions pin_control_batch_doubled_store_fails

/--
info: Trust assumptions used by pin_control_online_missing_rescale_fails:
  none
-/
#guard_msgs in
#print_trust_assumptions pin_control_online_missing_rescale_fails

/--
info: Trust assumptions used by neg_violated_width_precondition:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_violated_width_precondition

/--
info: Trust assumptions used by neg_violated_grid_precondition:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_violated_grid_precondition

/--
info: Trust assumptions used by gemm_precondition_valid_passes:
  none
-/
#guard_msgs in
#print_trust_assumptions gemm_precondition_valid_passes

/--
info: Trust assumptions used by neg_violated_gemm_k_precondition:
  none
-/
#guard_msgs in
#print_trust_assumptions neg_violated_gemm_k_precondition

end
end VeriTile.Tests.Dist.CrossFrontendPair
