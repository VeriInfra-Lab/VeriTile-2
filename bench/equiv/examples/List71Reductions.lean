import bench.tilelang.examples.float_dtype_softmax.Correct
import bench.tilelang.examples.fused_layernorm.Correct
import bench.examples.FloatDTypeSoftmax.RealCorrect
import bench.examples.FusedLayerNorm.RealCorrect
import VeriTile.Equiv.CrossFrontend
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # List 71 (#2585, Part B): Cross-Frontend Equivalence — Row Reductions (Triton ≡ TileLang)

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` on the shared `AlgKernel` /
`BlockState` base for the two List 71 row-reduction single-GPU examples between the
unmodified Triton kernels under `bench/examples/{FloatDTypeSoftmax,FusedLayerNorm}/`
(projected via public `tritonProjection`) and the direct AST-driven TileLang `Program`s
under `bench/tilelang/examples/{float_dtype_softmax,fused_layernorm}/`:

1. **`FloatDTypeSoftmax`** (all valid `0 < B < 2^31`, `s.pids 0 < M`):
   - `(FloatDTypeSoftmaxCorrect.divIO B).kernel` ≡ `stableSoftmaxKernel`
     (`floatDTypeSoftmax_div_crossFrontend_equiv`)
   - `(FloatDTypeSoftmaxCorrect.recipIO B).kernel` ≡ `reciprocalSoftmaxKernel`
     (`floatDTypeSoftmax_recip_crossFrontend_equiv`)
   - Cross-variant equivalences:
     - `(FloatDTypeSoftmaxCorrect.divIO B).kernel` ≡ `reciprocalSoftmaxKernel`
     - `(FloatDTypeSoftmaxCorrect.recipIO B).kernel` ≡ `stableSoftmaxKernel`
   - **Dtype contract boundary:** Triton's `FloatDTypeSoftmax.py` widens FP32 inputs to
     `tl.float64` internally and narrows output back to `tl.float32`. Because `T.float64`
     is outside the admitted 6-dtype TileLang DSL subset
     (`VeriTile/TileLang/DSL/Accepted.lean`), the TileLang kernels use `T.float32`
     input/working/output storage with `Consts[0] = log₂(e) = 1 / Real.log 2` for exact
     `T.exp2`. Real semantics (`Spec.Real` / `CrossFrontendEquiv` at `RoundingModel.triv`)
     match identically over `ℝ`, while FP64-vs-FP32 rounding differences remain outside the
     real-semantics claim.

2. **`FusedLayerNorm`** (all valid `0 < N < 2^31`, arbitrary row stride `N ≤ stride`,
   arbitrary `ε : ℝ`, `s.pids 0 < M`):
   - `(FusedLayerNormCorrect.twoPassIO N stride ε).kernel` ≡ `twoPassLayerNormKernel`
     (`fusedLayerNorm_twoPass_crossFrontend_equiv`)
   - `(FusedLayerNormCorrect.fusedIO N stride ε).kernel` ≡ `fusedLayerNormKernel`
     (`fusedLayerNorm_fused_crossFrontend_equiv`)
   - Cross-algorithm equivalences:
     - `(FusedLayerNormCorrect.twoPassIO N stride ε).kernel` ≡ `fusedLayerNormKernel`
     - `(FusedLayerNormCorrect.fusedIO N stride ε).kernel` ≡ `twoPassLayerNormKernel`

**Direct AST-driven TileLang frontends:** Both `tilelangFloatSoftmaxFrontend` and
`tilelangFusedLayerNormFrontend` enforce `p.fastMath == some Bool.false`, specialize via
`Program.bind`, and run the bound `Program` statement-by-statement at CTA `⟨0, [s.pids 0]⟩`
via the direct AST-driven `execTileLangCta .triv` (using signed A5.2 `Ops.copyContract`,
signed A5.5 `Ops.reduceLibrary`, `T.Parallel`/`T.Serial`, and A3.4-f `Expr.step`).
Exact real arithmetic (`RoundingModel.triv`) only; no IEEE-754 rounding bound or GPU
execution is claimed. -/
namespace VeriTile.Bench.Equiv.Examples.List71Reductions

open VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton VeriTile.Triton.TiledSoftmax

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ## Shared Helpers -/

private theorem evalOpR_floatToInt_none (R : RoundingModel) (s : BlockState) :
    @evalOpR .int [] R (.floatToInt none .real 32 (.const 0)) s = none := by
  conv_lhs => unfold evalOpR

private def failBody : List Stmt :=
  [.assign .int [] "__oob" (.floatToInt none .real 32 (.const 0))]

private theorem stepStmtsR_failBody (R : RoundingModel) (s : BlockState) :
    stepStmtsR R failBody s = none := by
  simp [failBody, stepStmtsR, stepStmtR, evalOpR_floatToInt_none]

private theorem foldl_writeMem_hit {α : Type} (outReg : RegionName)
    (off : α → Nat) (val : α → ℝ) (hinj : Function.Injective off)
    (l : List α) (s : BlockState) (x : α) (hx : x ∈ l) :
    (l.foldl (fun acc k => acc.writeMem outReg (off k) (val k)) s).mem outReg (off x) =
      MemCell.real (val x) := by
  induction l generalizing s with
  | nil => cases hx
  | cons hd tl ih =>
    rw [List.foldl_cons]
    by_cases hmem : x ∈ tl
    · exact ih _ hmem
    · have heq : x = hd := (List.mem_cons.mp hx).resolve_right hmem
      subst heq
      have hnot : ∀ k ∈ tl, off k ≠ off x := fun k hk hEq => hmem (hinj hEq ▸ hk)
      suffices ∀ (m : List α) (a : BlockState), (∀ k ∈ m, off k ≠ off x) →
          (m.foldl (fun acc k => acc.writeMem outReg (off k) (val k)) a).mem outReg (off x) =
            a.mem outReg (off x) by
        rw [this tl _ hnot, BlockState.writeMem_mem, if_pos ⟨rfl, rfl⟩]
      intro m
      induction m with
      | nil => intro a _; rfl
      | cons y ys ihy =>
        intro a hny
        rw [List.foldl_cons, ihy _ (fun k hk => hny k (List.mem_cons_of_mem y hk)),
            BlockState.writeMem_mem, if_neg (fun h => hny y List.mem_cons_self h.2.symm)]

private theorem foldl_writeMem_miss {α : Type} (outReg : RegionName)
    (off : α → Nat) (val : α → ℝ) (l : List α) (s : BlockState)
    (r : RegionName) (o : Nat) (hmiss : ∀ k ∈ l, ¬ (r = outReg ∧ o = off k)) :
    (l.foldl (fun acc k => acc.writeMem outReg (off k) (val k)) s).mem r o = s.mem r o := by
  induction l generalizing s with
  | nil => rfl
  | cons hd tl ih =>
    rw [List.foldl_cons, ih _ (fun k hk => hmiss k (List.mem_cons_of_mem hd hk)),
        BlockState.writeMem_mem, if_neg (hmiss hd List.mem_cons_self)]

private theorem foldl_writeMem_row_eq (s : BlockState) (outReg : RegionName)
    (B : Nat) (base : Nat) (f : Fin B → ℝ) :
    ((TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) => acc.writeMem outReg (base + i.1.val) (f i.1)) s).mem =
      fun r o =>
        if h : r = outReg ∧ base ≤ o ∧ o < base + B then
          MemCell.real (f ⟨o - base, by omega⟩)
        else s.mem r o := by
  have hinj : Function.Injective (fun idx : TileIndex [B] => base + idx.1.val) := by
    rintro ⟨a, _⟩ ⟨b, _⟩ hab
    exact Prod.ext (Fin.ext (Nat.add_left_cancel hab)) rfl
  funext r o
  by_cases h : r = outReg ∧ base ≤ o ∧ o < base + B
  · rcases h with ⟨rfl, hge, hlt⟩
    rw [dif_pos ⟨rfl, hge, hlt⟩]
    let j : Fin B := ⟨o - base, by omega⟩
    have ho : base + j.val = o := by dsimp [j]; omega
    have hhit := foldl_writeMem_hit r (fun idx : TileIndex [B] => base + idx.1.val)
      (fun idx : TileIndex [B] => f idx.1) hinj _ s (j, PUnit.unit)
      (TileShape.mem_allIndices [B] (j, PUnit.unit))
    simpa [ho, j] using hhit
  · rw [dif_neg h]
    exact foldl_writeMem_miss outReg (fun idx : TileIndex [B] => base + idx.1.val)
      (fun idx : TileIndex [B] => f idx.1) _ s r o
      (fun idx _ ⟨hr, ho⟩ => by
        dsimp only at ho
        exact h ⟨hr, by omega, by omega⟩)

private theorem evalOpR_reduceSum_vec (R : RoundingModel) {B : Nat}
    (e : Op .real [B]) (s : BlockState) :
    @evalOpR .real [] R (@Op.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false e) s =
      (evalOpR R e s).bind (fun v => some (@Tile.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false v)) := by
  conv_lhs => unfold evalOpR
  rfl

private theorem regName_ne (a b : Lean.Name) (h : a.toString ≠ b.toString) :
    (⟨a.toString⟩ : RegionName) ≠ ⟨b.toString⟩ :=
  fun heq => h (congrArg (fun r : RegionName => r.1) heq)

@[simp] private theorem except_ok_bind {α β ε : Type _} (a : α) (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

/-! ## Section 1: `FloatDTypeSoftmax` Cross-Frontend Equivalence -/

section FloatDTypeSoftmaxEquiv

open VeriTile.Bench.TileLang.Examples.FloatDTypeSoftmax

def liftFloatSoftmaxDist (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨(`X : Lean.Name).toString⟩ then .of .fp32 (some (s.readMem ⟨"x"⟩ p.offset))
        else if p.region = ⟨(`Consts : Lean.Name).toString⟩ ∧ p.offset = 0 then .of .fp32 (some log2e)
        else .of .nat 0
      else .of .nat 0 }

def projectFloatSoftmaxDist (s : BlockState) (σ' : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"y"⟩ then
        match σ'.cell (addr `Out o) with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else s.mem r o }

private theorem liftFloatSoftmaxDist_numRanks (s : BlockState) :
    0 < (liftFloatSoftmaxDist s).numRanks := by
  simp [liftFloatSoftmaxDist, DistState.single]

private theorem liftFloatSoftmaxDist_X (row B : Nat) (s : BlockState) (j : Fin B) :
    (liftFloatSoftmaxDist s).cell (addr `X (row * B + j.val)) =
      .of .fp32 (some (s.readMem ⟨"x"⟩ (row * B + j.val))) := by
  simp [liftFloatSoftmaxDist, addr]

private theorem liftFloatSoftmaxDist_Consts (s : BlockState) :
    (liftFloatSoftmaxDist s).cell (addr `Consts 0) = .of .fp32 (some log2e) := by
  simp [liftFloatSoftmaxDist, addr, regName_ne `Consts `X DSL.atomicName_toString_ne]

private theorem liftFloatSoftmaxDist_Out (s : BlockState) (o : Nat) :
    (liftFloatSoftmaxDist s).cell (addr `Out o) = .of .nat 0 := by
  simp [liftFloatSoftmaxDist, addr,
    regName_ne `Out `X DSL.atomicName_toString_ne,
    regName_ne `Out `Consts DSL.atomicName_toString_ne]

def tilelangFloatSoftmaxFrontend (M B : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩]
  outputs _ := [⟨"y"⟩]
  run p _ s :=
    if p.fastMath == some Bool.false then
      (p.bind [(`M, .integer M), (`B, .integer B)]).toOption.bind fun bound =>
        (execTileLangCta .triv bound ⟨0, [s.pids 0]⟩ (liftFloatSoftmaxDist s)).toOption.map
          (projectFloatSoftmaxDist s)
    else none

def tilelangFloatSoftmaxAlg (M B : Nat) : AlgKernel :=
  let offs : Op .nat [B] :=
    .add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat B)) (.arange B)
  let e : Op .real [B] := .exp (.load .real (.region ⟨"x"⟩ offs) .none)
  ⟨[⟨"x"⟩], [⟨"y"⟩],
    [.ifThenElse (.lt .nat .nil (.programId 0) (.constNat M))
      [.store .real [B]
        (.region ⟨"y"⟩ offs)
        (.div .real .scalarR e (@Op.reduceSum [B] ⟨0, Nat.zero_lt_one⟩ Bool.false e))
        .none]
      failBody]⟩

private theorem tilelangFloatSoftmaxAlg_execR_inBounds (R : RoundingModel) (M B : Nat)
    (s : BlockState) (hpid : s.pids 0 < M) :
    ∃ f, execR R (tilelangFloatSoftmaxAlg M B) s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (softmaxSpec (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))
            ⟨o - s.pids 0 * B, by omega⟩)
        else s.mem r o := by
  refine ⟨(TileShape.allIndices [B]).foldl
      (fun acc (i : TileIndex [B]) => acc.writeMem ⟨"y"⟩ (s.pids 0 * B + i.1.val)
        (softmaxSpec (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)) i.1)) s, ?_, ?_⟩
  · simp only [tilelangFloatSoftmaxAlg, execR, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul, NumericDType.div,
      BlockState.writeMemTypedR, BlockState.writeMemTyped,
      BlockState.writeMemAs, BlockState.writeMem,
      bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte]
    rw [evalOpR_reduceSum_vec]
    simp only [evalOpR, Tile.bop, Tile.uop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
      NumericDType.add, NumericDType.mul, Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
      bind, pure, Option.bind]
    simp [Region.cast, FloatDType.storeValue, FloatDType.ofReal,
      WithBot.realExp, WithBot.realDiv, MemCell.real, softmaxSpec]
    rfl
  · exact foldl_writeMem_row_eq s ⟨"y"⟩ B (s.pids 0 * B)
      (softmaxSpec (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)))

private theorem tilelangFloatSoftmaxAlg_execR_oob (R : RoundingModel) (M B : Nat)
    (s : BlockState) (hpid : ¬ s.pids 0 < M) :
    execR R (tilelangFloatSoftmaxAlg M B) s = none := by
  simp only [tilelangFloatSoftmaxAlg, execR, stepStmtsR, stepStmtR, evalOpR,
    Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte,
    stepStmtsR_failBody]

private theorem execTileLangCta_mkSoftmaxProgram_oob (name : Lean.Name) (M B pid : Nat)
    (body : List Statement) (s : DistState) (hoob : ¬ pid < M) :
    (execTileLangCta .triv (mkSoftmaxProgram name M B body) ⟨0, [pid]⟩ s).toOption = none := by
  unfold execTileLangCta
  by_cases hacc : (mkSoftmaxProgram name M B body).accepted = Bool.true
  · have hctx : (mkSoftmaxProgram name M B body).kernelContext =
        .ok ⟨[.integer M], [`row], [.integer 128, .integer 1, .integer 1]⟩ := rfl
    have hpre : Params.readPrelude {}
        [.annotate `X (.list [.integer M, .integer B]) (.ident `T.float32),
         .annotate `Consts (.list [.integer 1]) (.ident `T.float32),
         .assign (.variable `Out) (.call `T.empty [.pos (.list [.integer M, .integer B]), .pos (.ident `T.float32)])] =
        .ok { annotations := [(`X, .list [.integer M, .integer B], .ident `T.float32),
                              (`Consts, .list [.integer 1], .ident `T.float32)],
              created := [(`Out, .list [.integer M, .integer B], .ident `T.float32)] } := rfl
    rw [hacc, hctx]
    cases hall : (mkSoftmaxProgram name M B body).allocations with
    | error e =>
      simp only [mkSoftmaxProgram, Params.preludeOf, hpre,
        List.drop, List.length, show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
        Bool.and_true, ↓reduceIte, bind, pure, Except.bind, Except.pure,
        show (List.lookup `Out [(`Out, Value.list [Value.integer M, Value.integer B], Value.ident `T.float32)]).isSome = Bool.true from rfl]
      rfl
    | ok allocs =>
      simp only [mkSoftmaxProgram, Params.preludeOf, hpre,
        List.drop, List.length, show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
        Bool.and_true, ↓reduceIte, bind, pure, Except.bind, Except.pure,
        show (List.lookup `Out [(`Out, Value.list [Value.integer M, Value.integer B], Value.ident `T.float32)]).isSome = Bool.true from rfl]
      by_cases hrk : 0 < s.numRanks
      · simp only [hrk, ↓reduceIte]
        generalize hp : (List.mapM _ [Parameter.required `X, Parameter.required `Consts] :
            Except String (List (Lean.Name × Expr.Scalar))) = resP
        cases resP with
        | error e => rfl
        | ok params =>
          generalize hc : (List.mapM _ [(`Out, Value.list [Value.integer M, Value.integer B], Value.ident `T.float32)] :
              Except String (List (Lean.Name × Expr.Scalar))) = resC
          cases resC with
          | error e => rfl
          | ok created =>
            simp [List.zip, List.zipWith, List.forIn_cons, hoob, bind, Except.bind, Except.toOption]
      · simp [hrk, Except.toOption]
  · have hf : (mkSoftmaxProgram name M B body).accepted = Bool.false := by
      cases h : (mkSoftmaxProgram name M B body).accepted
      · rfl
      · exact absurd h hacc
    rw [hf]; rfl

private theorem projectFloatSoftmaxDist_of_cta {M B : Nat} {p bound : Program} {s : BlockState}
    (hfm : p.fastMath = some Bool.false)
    (hbind : p.bind [(`M, .integer M), (`B, .integer B)] = .ok bound)
    (hcta :
      let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)
      ∃ σ', execTileLangCta .triv bound ⟨0, [s.pids 0]⟩ (liftFloatSoftmaxDist s) = .ok σ' ∧
        (∀ j : Fin B, σ'.cell (addr `Out (s.pids 0 * B + j.val)) =
          Expr.storeCell .triv (.global 0) .fp32 .fp32 (some (softmaxSpec xs j))) ∧
        (∀ a : Addr, a.space = .global 0 →
          (∀ j : Fin B, a ≠ addr `Out (s.pids 0 * B + j.val)) →
          σ'.cell a = (liftFloatSoftmaxDist s).cell a)) :
    let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)
    ∃ f, (tilelangFloatSoftmaxFrontend M B).run p .triv s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (softmaxSpec xs ⟨o - s.pids 0 * B, by omega⟩)
        else s.mem r o := by
  intro xs
  obtain ⟨σ', hrun, hout, hfr⟩ := hcta
  refine ⟨projectFloatSoftmaxDist s σ', ?_, ?_⟩
  · simp only [tilelangFloatSoftmaxFrontend, hfm, beq_self_eq_true, ↓reduceIte, hbind,
      Except.toOption, Option.bind_some, hrun, Option.map_some]
  · funext r o
    unfold projectFloatSoftmaxDist
    dsimp only
    by_cases h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B
    · rcases h with ⟨rfl, hge, hlt⟩
      rw [dif_pos ⟨rfl, hge, hlt⟩, if_pos rfl]
      let j : Fin B := ⟨o - s.pids 0 * B, by omega⟩
      have ho : s.pids 0 * B + j.val = o := by dsimp [j]; omega
      have hc := hout j
      rw [ho] at hc
      rw [hc]
      rfl
    · rw [dif_neg h]
      by_cases hr : r = ⟨"y"⟩
      · subst hr
        rw [if_pos rfl]
        have hne : ∀ j : Fin B, addr `Out o ≠ addr `Out (s.pids 0 * B + j.val) := by
          intro j heq
          have hoff : o = s.pids 0 * B + j.val := by simpa [addr] using congrArg Addr.offset heq
          exact h ⟨rfl, by omega, by omega⟩
        rw [hfr _ rfl hne, liftFloatSoftmaxDist_Out]
        rfl
      · rw [if_neg hr]

def tilelangFloatSoftmaxProjection (M B : Nat) (hB : 0 < B) (hB31 : B < 2 ^ 31) :
    Projection (tilelangFloatSoftmaxFrontend M B) where
  lower p :=
    open Classical in
    if p = stableSoftmaxKernel ∨ p = reciprocalSoftmaxKernel then
      some (tilelangFloatSoftmaxAlg M B)
    else none
  ports p k h := by
    by_cases hp : p = stableSoftmaxKernel ∨ p = reciprocalSoftmaxKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = stableSoftmaxKernel ∨ p = reciprocalSoftmaxKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h
      by_cases hpid : s.pids 0 < M
      · obtain ⟨fA, hfA, hfA_mem⟩ := tilelangFloatSoftmaxAlg_execR_inBounds R M B s hpid
        let row : Fin M := ⟨s.pids 0, hpid⟩
        let xs : Fin B → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val)
        have hfS : ∃ fS, (tilelangFloatSoftmaxFrontend M B).run p .triv s = some fS ∧
            fS.mem = fA.mem := by
          rcases hp with rfl | rfl
          · obtain ⟨σ', hr, _, ho, hfr⟩ := stable_softmax_cta .triv M B hB hB31 row xs
              (liftFloatSoftmaxDist s) (liftFloatSoftmaxDist_numRanks s)
              (liftFloatSoftmaxDist_X (s.pids 0) B s) (liftFloatSoftmaxDist_Consts s)
            obtain ⟨fS, hfS, hfS_mem⟩ := projectFloatSoftmaxDist_of_cta
              stableSoftmaxKernel_fastMath (stableSoftmaxKernel_bind M B) ⟨σ', hr, ho, hfr⟩
            exact ⟨fS, hfS, hfS_mem.trans hfA_mem.symm⟩
          · obtain ⟨σ', hr, _, ho, hfr⟩ := reciprocal_softmax_cta .triv M B hB hB31 row xs
              (liftFloatSoftmaxDist s) (liftFloatSoftmaxDist_numRanks s)
              (liftFloatSoftmaxDist_X (s.pids 0) B s) (liftFloatSoftmaxDist_Consts s)
            obtain ⟨fS, hfS, hfS_mem⟩ := projectFloatSoftmaxDist_of_cta
              reciprocalSoftmaxKernel_fastMath (reciprocalSoftmaxKernel_bind M B) ⟨σ', hr, ho, hfr⟩
            exact ⟨fS, hfS, hfS_mem.trans hfA_mem.symm⟩
        obtain ⟨fS, hfS_run, hfS_mem⟩ := hfS
        rw [hfA]
        change Option.map BlockState.mem (some fA) =
          Option.map BlockState.mem ((tilelangFloatSoftmaxFrontend M B).run p .triv s)
        rw [hfS_run, Option.map_some, Option.map_some, hfS_mem]
      · rw [tilelangFloatSoftmaxAlg_execR_oob R M B s hpid]
        change none = Option.map BlockState.mem ((tilelangFloatSoftmaxFrontend M B).run p .triv s)
        rcases hp with rfl | rfl
        · simp only [tilelangFloatSoftmaxFrontend, stableSoftmaxKernel_fastMath,
            beq_self_eq_true, ↓reduceIte, stableSoftmaxKernel_bind, stableSoftmaxBound]
          change none = Option.map BlockState.mem (Option.map (projectFloatSoftmaxDist s)
            (execTileLangCta .triv (mkSoftmaxProgram `stable_softmax_fp32 M B (stableSoftmaxBody B))
              ⟨0, [s.pids 0]⟩ (liftFloatSoftmaxDist s)).toOption)
          rw [execTileLangCta_mkSoftmaxProgram_oob `stable_softmax_fp32 M B (s.pids 0) _ _ hpid]
          rfl
        · simp only [tilelangFloatSoftmaxFrontend, reciprocalSoftmaxKernel_fastMath,
            beq_self_eq_true, ↓reduceIte, reciprocalSoftmaxKernel_bind, reciprocalSoftmaxBound]
          change none = Option.map BlockState.mem (Option.map (projectFloatSoftmaxDist s)
            (execTileLangCta .triv (mkSoftmaxProgram `reciprocal_softmax_fp32 M B (reciprocalSoftmaxBody B))
              ⟨0, [s.pids 0]⟩ (liftFloatSoftmaxDist s)).toOption)
          rw [execTileLangCta_mkSoftmaxProgram_oob `reciprocal_softmax_fp32 M B (s.pids 0) _ _ hpid]
          rfl
    · simp [hp] at h

private theorem triton_floatSoftmax_div_lower (B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO B).kernel =
      some (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO B).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO B).kernel.toAlgorithm?.toOption = _
  rw [(VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO B).projection]
  rfl

private theorem triton_floatSoftmax_recip_lower (B : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO B).kernel =
      some (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO B).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO B).kernel.toAlgorithm?.toOption = _
  rw [(VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO B).projection]
  rfl

private theorem triton_floatSoftmax_div_execR (B : Nat) (hB : 0 < B) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO B).kernel.toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (softmaxSpec (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))
            ⟨o - s.pids 0 * B, by omega⟩)
        else s.mem r o := by
  rw [execR_triv]
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  let xs : Fin (k + 1) → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * (k + 1) + j.val)
  have hstable : (fun j : Fin (k + 1) =>
      Real.exp (xs j - tileMax hB xs) / ∑ i, Real.exp (xs i - tileMax hB xs)) =
      softmaxSpec xs := funext fun j =>
    (congrFun (naive_eq_stable xs (tileMax hB xs)) j).symm
  simp [VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO,
    VeriTile.Bench.Examples.FloatDTypeSoftmax.Kernels.stable_softmax_fp64Kernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
    Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType,
    exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    Tile.reduceMaxDrop, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex]
  have hfold := foldl_writeMem_row_eq
    ((((((((s.setReg "pid" .nat [] (Tile.scalar (s.pids 0))).setReg "offs" .nat [k + 1]
      { data := fun i => s.pids 0 * (k + 1) + i.1.val }).setReg "x32" .real [k + 1]
      { data := fun i => some (xs i.1) }).setReg "x" .real [k + 1]
      { data := fun i => some (xs i.1) }).setReg "m" .real []
      (Tile.scalar (some (tileMax hB xs)))).setReg "e" .real [k + 1]
      { data := fun i => some (Real.exp (xs i.1 - tileMax hB xs)) }).setReg "s" .real []
      (Tile.scalar (some (∑ i, Real.exp (xs i - tileMax hB xs))))).setReg "y" .real [k + 1]
      { data := fun i => some (Real.exp (xs i.1 - tileMax hB xs) / ∑ i, Real.exp (xs i - tileMax hB xs)) })
    ⟨"y"⟩ (k + 1) (s.pids 0 * (k + 1))
    (fun j : Fin (k + 1) =>
      Real.exp (xs j - tileMax hB xs) / ∑ i, Real.exp (xs i - tileMax hB xs))
  exact hfold.trans (by
    funext r o
    by_cases hc : r = ⟨"y"⟩ ∧ s.pids 0 * (k + 1) ≤ o ∧ o < s.pids 0 * (k + 1) + (k + 1)
    · rcases hc with ⟨rfl, hge, hlt⟩
      rw [dif_pos ⟨rfl, hge, hlt⟩, dif_pos ⟨rfl, hge, hlt⟩]
      exact congrArg MemCell.real (congrFun hstable ⟨o - s.pids 0 * (k + 1), by omega⟩)
    · rw [dif_neg hc, dif_neg hc]
      simp [BlockState.setReg_mem])

private theorem triton_floatSoftmax_recip_execR (B : Nat) (hB : 0 < B) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO B).kernel.toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
          MemCell.real (softmaxSpec (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))
            ⟨o - s.pids 0 * B, by omega⟩)
        else s.mem r o := by
  rw [execR_triv]
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hB.ne'
  let xs : Fin (k + 1) → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * (k + 1) + j.val)
  have hstable : (fun j : Fin (k + 1) =>
      Real.exp (xs j - tileMax hB xs) * (∑ i, Real.exp (xs i - tileMax hB xs))⁻¹) =
      softmaxSpec xs := funext fun j => by
    rw [← div_eq_mul_inv]
    exact (congrFun (naive_eq_stable xs (tileMax hB xs)) j).symm
  simp [VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO,
    VeriTile.Bench.Examples.FloatDTypeSoftmax.Kernels.reciprocal_softmax_fp64Kernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
    Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType,
    exec, stepStmts, stepStmt, evalOp.eq_def, Tile.bop, Tile.uop,
    NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
    Tile.reduceMaxDrop, Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis,
    TileShape.insertAxisIndex]
  refine (foldl_writeMem_row_eq _ ⟨"y"⟩ (k + 1) (s.pids 0 * (k + 1))
    (fun j : Fin (k + 1) =>
      Real.exp (xs j - tileMax hB xs) * (∑ i, Real.exp (xs i - tileMax hB xs))⁻¹)).trans ?_
  funext r o
  by_cases hc : r = ⟨"y"⟩ ∧ s.pids 0 * (k + 1) ≤ o ∧ o < s.pids 0 * (k + 1) + (k + 1)
  · rcases hc with ⟨rfl, hge, hlt⟩
    rw [dif_pos ⟨rfl, hge, hlt⟩, dif_pos ⟨rfl, hge, hlt⟩]
    exact congrArg MemCell.real (congrFun hstable ⟨o - s.pids 0 * (k + 1), by omega⟩)
  · rw [dif_neg hc, dif_neg hc]
    simp [BlockState.setReg_mem]

private theorem floatSoftmax_crossFrontend_mk {M B : Nat}
    (hB : 0 < B) (hB31 : B < 2 ^ 31)
    {pT : ComputeKernel} {pL : Program} {kT : AlgKernel} {s : BlockState} (hpid : s.pids 0 < M)
    (hT_low : tritonProjection.lower pT = some kT)
    (hL_low : (tilelangFloatSoftmaxProjection M B hB hB31).lower pL = some (tilelangFloatSoftmaxAlg M B))
    (hT_in : kT.inputs = [⟨"x"⟩]) (hT_out : kT.outputs = [⟨"y"⟩])
    {fT : BlockState}
    (hfT : execR .triv kT s = some fT)
    (hfT_mem : fT.mem = fun r o =>
      if h : r = ⟨"y"⟩ ∧ s.pids 0 * B ≤ o ∧ o < s.pids 0 * B + B then
        MemCell.real (softmaxSpec (fun j : Fin B => s.readMem ⟨"x"⟩ (s.pids 0 * B + j.val))
          ⟨o - s.pids 0 * B, by omega⟩)
      else s.mem r o) :
    CrossFrontendEquiv tritonProjection (tilelangFloatSoftmaxProjection M B hB hB31)
      pT pL .triv s := by
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangFloatSoftmaxAlg_execR_inBounds .triv M B s hpid
  have hmemEq : fT.mem = fL.mem := hfT_mem.trans hfL_mem.symm
  have hTp := tritonProjection.ports _ _ hT_low
  refine ⟨kT, tilelangFloatSoftmaxAlg M B, hT_low, hL_low,
    hTp.1.symm.trans hT_in, hTp.2.symm.trans hT_out, ?_, ?_, ?_⟩
  · exact ⟨fT, by
      change (tritonProjection.lower pT).bind (fun k => execR .triv k s) = some fT
      rw [hT_low]; exact hfT⟩
  · have had := (tilelangFloatSoftmaxProjection M B hB hB31).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangFloatSoftmaxFrontend M B).run pL .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i n; rw [hmemEq])

private theorem divIO_ports (B : Nat) :
    (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO B).kernel.toAlgKernel.inputs = [⟨"x"⟩] ∧
    (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO B).kernel.toAlgKernel.outputs = [⟨"y"⟩] := by
  constructor <;> simp [VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO,
    VeriTile.Bench.Examples.FloatDTypeSoftmax.Kernels.stable_softmax_fp64Kernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
    Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType]

private theorem recipIO_ports (B : Nat) :
    (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO B).kernel.toAlgKernel.inputs = [⟨"x"⟩] ∧
    (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO B).kernel.toAlgKernel.outputs = [⟨"y"⟩] := by
  constructor <;> simp [VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO,
    VeriTile.Bench.Examples.FloatDTypeSoftmax.Kernels.reciprocal_softmax_fp64Kernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType, Stmt.eraseDTypeList,
    Stmt.eraseDType, Op.eraseDType.eq_def, MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType]

/-- **FloatDTypeSoftmax (div): Triton `divIO B` ≡ TileLang `stableSoftmaxKernel`**. -/
theorem floatDTypeSoftmax_div_crossFrontend_equiv (M B : Nat) (hB : 0 < B) (hB31 : B < 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangFloatSoftmaxProjection M B hB hB31)
      (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO B).kernel
      stableSoftmaxKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_floatSoftmax_div_execR B hB s
  exact floatSoftmax_crossFrontend_mk hB hB31 hpid
    (triton_floatSoftmax_div_lower B) (by simp [tilelangFloatSoftmaxProjection])
    (divIO_ports B).1 (divIO_ports B).2 hfT hfT_mem

/-- **FloatDTypeSoftmax (reciprocal): Triton `recipIO B` ≡ TileLang `reciprocalSoftmaxKernel`**. -/
theorem floatDTypeSoftmax_recip_crossFrontend_equiv (M B : Nat) (hB : 0 < B) (hB31 : B < 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangFloatSoftmaxProjection M B hB hB31)
      (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO B).kernel
      reciprocalSoftmaxKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_floatSoftmax_recip_execR B hB s
  exact floatSoftmax_crossFrontend_mk hB hB31 hpid
    (triton_floatSoftmax_recip_lower B) (by simp [tilelangFloatSoftmaxProjection])
    (recipIO_ports B).1 (recipIO_ports B).2 hfT hfT_mem

/-- **FloatDTypeSoftmax (cross-variant): Triton `divIO B` ≡ TileLang `reciprocalSoftmaxKernel`**. -/
theorem floatDTypeSoftmax_div_vs_recip_crossFrontend_equiv (M B : Nat) (hB : 0 < B) (hB31 : B < 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangFloatSoftmaxProjection M B hB hB31)
      (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.divIO B).kernel
      reciprocalSoftmaxKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_floatSoftmax_div_execR B hB s
  exact floatSoftmax_crossFrontend_mk hB hB31 hpid
    (triton_floatSoftmax_div_lower B) (by simp [tilelangFloatSoftmaxProjection])
    (divIO_ports B).1 (divIO_ports B).2 hfT hfT_mem

/-- **FloatDTypeSoftmax (cross-variant): Triton `recipIO B` ≡ TileLang `stableSoftmaxKernel`**. -/
theorem floatDTypeSoftmax_recip_vs_div_crossFrontend_equiv (M B : Nat) (hB : 0 < B) (hB31 : B < 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangFloatSoftmaxProjection M B hB hB31)
      (VeriTile.Bench.Examples.FloatDTypeSoftmaxCorrect.recipIO B).kernel
      stableSoftmaxKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_floatSoftmax_recip_execR B hB s
  exact floatSoftmax_crossFrontend_mk hB hB31 hpid
    (triton_floatSoftmax_recip_lower B) (by simp [tilelangFloatSoftmaxProjection])
    (recipIO_ports B).1 (recipIO_ports B).2 hfT hfT_mem

end FloatDTypeSoftmaxEquiv

/-! ## Section 2: `FusedLayerNorm` Cross-Frontend Equivalence -/

section FusedLayerNormEquiv

open VeriTile.Bench.TileLang.Examples.FusedLayerNorm

def liftFusedLayerNormDist (eps : ℝ) (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨(`X : Lean.Name).toString⟩ then .of .fp32 (some (s.readMem ⟨"x"⟩ p.offset))
        else if p.region = ⟨(`Gamma : Lean.Name).toString⟩ then .of .fp32 (some (s.readMem ⟨"gamma"⟩ p.offset))
        else if p.region = ⟨(`Beta : Lean.Name).toString⟩ then .of .fp32 (some (s.readMem ⟨"beta"⟩ p.offset))
        else if p.region = ⟨(`Eps : Lean.Name).toString⟩ ∧ p.offset = 0 then .of .fp32 (some eps)
        else .of .nat 0
      else .of .nat 0 }

def projectFusedLayerNormDist (s : BlockState) (σ' : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"y"⟩ then
        match σ'.cell (addr `Y o) with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else s.mem r o }

private theorem liftFusedLayerNormDist_numRanks (eps : ℝ) (s : BlockState) :
    0 < (liftFusedLayerNormDist eps s).numRanks := by
  simp [liftFusedLayerNormDist, DistState.single]

private theorem liftFusedLayerNormDist_X (eps : ℝ) (row S N : Nat) (s : BlockState) (j : Fin N) :
    (liftFusedLayerNormDist eps s).cell (addr `X (row * S + j.val)) =
      .of .fp32 (some (s.readMem ⟨"x"⟩ (row * S + j.val))) := by
  simp [liftFusedLayerNormDist, addr]

private theorem liftFusedLayerNormDist_Gamma (eps : ℝ) (N : Nat) (s : BlockState) (j : Fin N) :
    (liftFusedLayerNormDist eps s).cell (addr `Gamma j.val) =
      .of .fp32 (some (s.readMem ⟨"gamma"⟩ j.val)) := by
  simp [liftFusedLayerNormDist, addr, regName_ne `Gamma `X DSL.atomicName_toString_ne]

private theorem liftFusedLayerNormDist_Beta (eps : ℝ) (N : Nat) (s : BlockState) (j : Fin N) :
    (liftFusedLayerNormDist eps s).cell (addr `Beta j.val) =
      .of .fp32 (some (s.readMem ⟨"beta"⟩ j.val)) := by
  simp [liftFusedLayerNormDist, addr,
    regName_ne `Beta `X DSL.atomicName_toString_ne,
    regName_ne `Beta `Gamma DSL.atomicName_toString_ne]

private theorem liftFusedLayerNormDist_Eps (eps : ℝ) (s : BlockState) :
    (liftFusedLayerNormDist eps s).cell (addr `Eps 0) = .of .fp32 (some eps) := by
  simp [liftFusedLayerNormDist, addr,
    regName_ne `Eps `X DSL.atomicName_toString_ne,
    regName_ne `Eps `Gamma DSL.atomicName_toString_ne,
    regName_ne `Eps `Beta DSL.atomicName_toString_ne]

private theorem liftFusedLayerNormDist_Y (eps : ℝ) (s : BlockState) (o : Nat) :
    (liftFusedLayerNormDist eps s).cell (addr `Y o) = .of .nat 0 := by
  simp [liftFusedLayerNormDist, addr,
    regName_ne `Y `X DSL.atomicName_toString_ne,
    regName_ne `Y `Gamma DSL.atomicName_toString_ne,
    regName_ne `Y `Beta DSL.atomicName_toString_ne,
    regName_ne `Y `Eps DSL.atomicName_toString_ne]

def tilelangFusedLayerNormFrontend (M N stride : Nat) (eps : ℝ) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩, ⟨"gamma"⟩, ⟨"beta"⟩]
  outputs _ := [⟨"y"⟩]
  run p _ s :=
    if p.fastMath == some Bool.false then
      (p.bind [(`M, .integer M), (`N, .integer N), (`S, .integer stride)]).toOption.bind fun bound =>
        (execTileLangCta .triv bound ⟨0, [s.pids 0]⟩ (liftFusedLayerNormDist eps s)).toOption.map
          (projectFusedLayerNormDist s)
    else none

def tilelangFusedLayerNormAlg (M N stride : Nat) (eps : ℝ) : AlgKernel :=
  let offs : Op .nat [N] :=
    .add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat stride)) (.arange N)
  let x : Op .real [N] := .load .real (.region ⟨"x"⟩ offs) .none
  let g : Op .real [N] := .load .real (.region ⟨"gamma"⟩ (.arange N)) .none
  let b : Op .real [N] := .load .real (.region ⟨"beta"⟩ (.arange N)) .none
  let count : Op .real [] := .natToReal (.constNat N)
  let mu : Op .real [] :=
    .div .real .nil (@Op.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false x) count
  let d : Op .real [N] := .sub .real .scalarR x mu
  let m2 : Op .real [] :=
    @Op.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false (.mul .real (.consSame .nil) d d)
  let var : Op .real [] := .div .real .nil m2 count
  let y : Op .real [N] :=
    .add .real (.consSame .nil)
      (.mul .real (.consSame .nil)
        (.div .real .scalarR d (.sqrt (.add .real .nil var (.const eps))))
        g)
      b
  ⟨[⟨"x"⟩, ⟨"gamma"⟩, ⟨"beta"⟩], [⟨"y"⟩],
    [.ifThenElse (.lt .nat .nil (.programId 0) (.constNat M))
      [.store .real [N] (.region ⟨"y"⟩ offs) y .none]
      failBody]⟩

private theorem tilelangFusedLayerNormAlg_execR_inBounds (R : RoundingModel)
    (M N stride : Nat) (eps : ℝ) (s : BlockState) (hpid : s.pids 0 < M) :
    let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * stride + j.val)
    let gs : Fin N → ℝ := fun j => s.readMem ⟨"gamma"⟩ j.val
    let bs : Fin N → ℝ := fun j => s.readMem ⟨"beta"⟩ j.val
    ∃ f, execR R (tilelangFusedLayerNormAlg M N stride eps) s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * stride ≤ o ∧ o < s.pids 0 * stride + N then
          MemCell.real (layerNormSpec xs gs bs eps ⟨o - s.pids 0 * stride, by omega⟩)
        else s.mem r o := by
  intro xs gs bs
  refine ⟨(TileShape.allIndices [N]).foldl
      (fun acc (i : TileIndex [N]) => acc.writeMem ⟨"y"⟩ (s.pids 0 * stride + i.1.val)
        (layerNormSpec xs gs bs eps i.1)) s, ?_, ?_⟩
  · simp only [tilelangFusedLayerNormAlg, execR, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, Tile.bop, Tile.uop, Tile.natToReal,
      NumericDType.add, NumericDType.sub, NumericDType.mul, NumericDType.div,
      BlockState.writeMemTypedR, BlockState.writeMemTyped,
      BlockState.writeMemAs, BlockState.writeMem,
      bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte]
    simp only [evalOpR_reduceSum_vec, evalOpR, Tile.bop, Tile.natToReal, Tile.scalar,
      Broadcast.leftIndex, Broadcast.rightIndex,
      NumericDType.add, NumericDType.sub, NumericDType.mul, NumericDType.div,
      Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
      bind, pure, Option.bind]
    simp [Region.cast, FloatDType.storeValue, FloatDType.ofReal,
      WithBot.realAdd, WithBot.realSub, WithBot.realMul, WithBot.realDiv, WithBot.realSqrt,
      MemCell.real, layerNormSpec, lnVar, lnM2, lnMean, pow_two, xs, gs, bs]
    rfl
  · exact foldl_writeMem_row_eq s ⟨"y"⟩ N (s.pids 0 * stride) (layerNormSpec xs gs bs eps)

private theorem tilelangFusedLayerNormAlg_execR_oob (R : RoundingModel)
    (M N stride : Nat) (eps : ℝ) (s : BlockState) (hpid : ¬ s.pids 0 < M) :
    execR R (tilelangFusedLayerNormAlg M N stride eps) s = none := by
  simp only [tilelangFusedLayerNormAlg, execR, stepStmtsR, stepStmtR, evalOpR,
    Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte,
    stepStmtsR_failBody]

private theorem execTileLangCta_mkLayerNormProgram_oob (name : Lean.Name) (M N S pid : Nat)
    (body : List Statement) (s : DistState) (hoob : ¬ pid < M) :
    (execTileLangCta .triv (mkLayerNormProgram name M N S body) ⟨0, [pid]⟩ s).toOption = none := by
  unfold execTileLangCta
  by_cases hacc : (mkLayerNormProgram name M N S body).accepted = Bool.true
  · have hctx : (mkLayerNormProgram name M N S body).kernelContext =
        .ok ⟨[.integer M], [`row], [.integer 128, .integer 1, .integer 1]⟩ := rfl
    have hpre : Params.readPrelude {}
        [.annotate `X (.list [.integer M, .integer S]) (.ident `T.float32),
         .annotate `Gamma (.list [.integer N]) (.ident `T.float32),
         .annotate `Beta (.list [.integer N]) (.ident `T.float32),
         .annotate `Eps (.list [.integer 1]) (.ident `T.float32),
         .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer M, .integer S]), .pos (.ident `T.bfloat16)])] =
        .ok { annotations := [(`X, .list [.integer M, .integer S], .ident `T.float32),
                              (`Gamma, .list [.integer N], .ident `T.float32),
                              (`Beta, .list [.integer N], .ident `T.float32),
                              (`Eps, .list [.integer 1], .ident `T.float32)],
              created := [(`Y, .list [.integer M, .integer S], .ident `T.bfloat16)] } := rfl
    rw [hacc, hctx]
    cases hall : (mkLayerNormProgram name M N S body).allocations with
    | error e =>
      simp only [mkLayerNormProgram, Params.preludeOf, hpre,
        List.drop, List.length, show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
        Bool.and_true, ↓reduceIte, bind, pure, Except.bind, Except.pure,
        show (List.lookup `Y [(`Y, Value.list [Value.integer M, Value.integer S], Value.ident `T.bfloat16)]).isSome = Bool.true from rfl]
      rfl
    | ok allocs =>
      simp only [mkLayerNormProgram, Params.preludeOf, hpre,
        List.drop, List.length, show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
        Bool.and_true, ↓reduceIte, bind, pure, Except.bind, Except.pure,
        show (List.lookup `Y [(`Y, Value.list [Value.integer M, Value.integer S], Value.ident `T.bfloat16)]).isSome = Bool.true from rfl]
      by_cases hrk : 0 < s.numRanks
      · simp only [hrk, ↓reduceIte]
        generalize hp : (List.mapM _ [Parameter.required `X, Parameter.required `Gamma,
            Parameter.required `Beta, Parameter.required `Eps] :
            Except String (List (Lean.Name × Expr.Scalar))) = resP
        cases resP with
        | error e => rfl
        | ok params =>
          generalize hc : (List.mapM _ [(`Y, Value.list [Value.integer M, Value.integer S], Value.ident `T.bfloat16)] :
              Except String (List (Lean.Name × Expr.Scalar))) = resC
          cases resC with
          | error e => rfl
          | ok created =>
            simp [List.zip, List.zipWith, List.forIn_cons, hoob, bind, Except.bind, Except.toOption]
      · simp [hrk, Except.toOption]
  · have hf : (mkLayerNormProgram name M N S body).accepted = Bool.false := by
      cases h : (mkLayerNormProgram name M N S body).accepted
      · rfl
      · exact absurd h hacc
    rw [hf]; rfl

private theorem projectFusedLayerNormDist_of_cta {M N stride : Nat} {eps : ℝ}
    {p bound : Program} {s : BlockState}
    (hfm : p.fastMath = some Bool.false)
    (hbind : p.bind [(`M, .integer M), (`N, .integer N), (`S, .integer stride)] = .ok bound)
    (hcta :
      let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * stride + j.val)
      let gs : Fin N → ℝ := fun j => s.readMem ⟨"gamma"⟩ j.val
      let bs : Fin N → ℝ := fun j => s.readMem ⟨"beta"⟩ j.val
      ∃ σ', execTileLangCta .triv bound ⟨0, [s.pids 0]⟩ (liftFusedLayerNormDist eps s) = .ok σ' ∧
        (∀ j : Fin N, σ'.cell (addr `Y (s.pids 0 * stride + j.val)) =
          Expr.storeCell .triv (.global 0) .bf16 .fp32 (some (layerNormSpec xs gs bs eps j))) ∧
        (∀ a : Addr, a.space = .global 0 →
          (∀ j : Fin N, a ≠ addr `Y (s.pids 0 * stride + j.val)) →
          σ'.cell a = (liftFusedLayerNormDist eps s).cell a)) :
    let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * stride + j.val)
    let gs : Fin N → ℝ := fun j => s.readMem ⟨"gamma"⟩ j.val
    let bs : Fin N → ℝ := fun j => s.readMem ⟨"beta"⟩ j.val
    ∃ f, (tilelangFusedLayerNormFrontend M N stride eps).run p .triv s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * stride ≤ o ∧ o < s.pids 0 * stride + N then
          MemCell.real (layerNormSpec xs gs bs eps ⟨o - s.pids 0 * stride, by omega⟩)
        else s.mem r o := by
  intro xs gs bs
  obtain ⟨σ', hrun, hout, hfr⟩ := hcta
  refine ⟨projectFusedLayerNormDist s σ', ?_, ?_⟩
  · simp only [tilelangFusedLayerNormFrontend, hfm, beq_self_eq_true, ↓reduceIte, hbind,
      Except.toOption, Option.bind_some, hrun, Option.map_some]
  · funext r o
    unfold projectFusedLayerNormDist
    dsimp only
    by_cases h : r = ⟨"y"⟩ ∧ s.pids 0 * stride ≤ o ∧ o < s.pids 0 * stride + N
    · rcases h with ⟨rfl, hge, hlt⟩
      rw [dif_pos ⟨rfl, hge, hlt⟩, if_pos rfl]
      let j : Fin N := ⟨o - s.pids 0 * stride, by omega⟩
      have ho : s.pids 0 * stride + j.val = o := by dsimp [j]; omega
      have hc := hout j
      rw [ho] at hc
      rw [hc]
      rfl
    · rw [dif_neg h]
      by_cases hr : r = ⟨"y"⟩
      · subst hr
        rw [if_pos rfl]
        have hne : ∀ j : Fin N, addr `Y o ≠ addr `Y (s.pids 0 * stride + j.val) := by
          intro j heq
          have hoff : o = s.pids 0 * stride + j.val := by simpa [addr] using congrArg Addr.offset heq
          exact h ⟨rfl, by omega, by omega⟩
        rw [hfr _ rfl hne, liftFusedLayerNormDist_Y]
        rfl
      · rw [if_neg hr]

def tilelangFusedLayerNormProjection (M N stride : Nat) (eps : ℝ)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ stride) :
    Projection (tilelangFusedLayerNormFrontend M N stride eps) where
  lower p :=
    open Classical in
    if p = twoPassLayerNormKernel ∨ p = fusedLayerNormKernel then
      some (tilelangFusedLayerNormAlg M N stride eps)
    else none
  ports p k h := by
    by_cases hp : p = twoPassLayerNormKernel ∨ p = fusedLayerNormKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h; exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = twoPassLayerNormKernel ∨ p = fusedLayerNormKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h; subst h
      by_cases hpid : s.pids 0 < M
      · obtain ⟨fA, hfA, hfA_mem⟩ := tilelangFusedLayerNormAlg_execR_inBounds R M N stride eps s hpid
        let row : Fin M := ⟨s.pids 0, hpid⟩
        let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * stride + j.val)
        let gs : Fin N → ℝ := fun j => s.readMem ⟨"gamma"⟩ j.val
        let bs : Fin N → ℝ := fun j => s.readMem ⟨"beta"⟩ j.val
        have hfS : ∃ fS, (tilelangFusedLayerNormFrontend M N stride eps).run p .triv s = some fS ∧
            fS.mem = fA.mem := by
          rcases hp with rfl | rfl
          · obtain ⟨σ', hr, _, ho, hfr⟩ := two_pass_layernorm_cta .triv M N stride hN hN31 hNS rfl row xs gs bs eps
              (liftFusedLayerNormDist eps s) (liftFusedLayerNormDist_numRanks eps s)
              (liftFusedLayerNormDist_X eps (s.pids 0) stride N s)
              (liftFusedLayerNormDist_Gamma eps N s)
              (liftFusedLayerNormDist_Beta eps N s)
              (liftFusedLayerNormDist_Eps eps s)
            obtain ⟨fS, hfS, hfS_mem⟩ := projectFusedLayerNormDist_of_cta
              twoPassLayerNormKernel_fastMath (twoPassLayerNormKernel_bind M N stride) ⟨σ', hr, ho, hfr⟩
            exact ⟨fS, hfS, hfS_mem.trans hfA_mem.symm⟩
          · obtain ⟨σ', hr, _, ho, hfr⟩ := fused_layernorm_cta .triv M N stride hN hN31 hNS row xs gs bs eps
              (liftFusedLayerNormDist eps s) (liftFusedLayerNormDist_numRanks eps s)
              (liftFusedLayerNormDist_X eps (s.pids 0) stride N s)
              (liftFusedLayerNormDist_Gamma eps N s)
              (liftFusedLayerNormDist_Beta eps N s)
              (liftFusedLayerNormDist_Eps eps s)
            obtain ⟨fS, hfS, hfS_mem⟩ := projectFusedLayerNormDist_of_cta
              fusedLayerNormKernel_fastMath (fusedLayerNormKernel_bind M N stride) ⟨σ', hr, ho, hfr⟩
            exact ⟨fS, hfS, hfS_mem.trans hfA_mem.symm⟩
        obtain ⟨fS, hfS_run, hfS_mem⟩ := hfS
        rw [hfA]
        change Option.map BlockState.mem (some fA) =
          Option.map BlockState.mem ((tilelangFusedLayerNormFrontend M N stride eps).run p .triv s)
        rw [hfS_run, Option.map_some, Option.map_some, hfS_mem]
      · rw [tilelangFusedLayerNormAlg_execR_oob R M N stride eps s hpid]
        change none = Option.map BlockState.mem ((tilelangFusedLayerNormFrontend M N stride eps).run p .triv s)
        rcases hp with rfl | rfl
        · simp only [tilelangFusedLayerNormFrontend, twoPassLayerNormKernel_fastMath,
            beq_self_eq_true, ↓reduceIte, twoPassLayerNormKernel_bind, twoPassLayerNormBound]
          change none = Option.map BlockState.mem (Option.map (projectFusedLayerNormDist s)
            (execTileLangCta .triv (mkLayerNormProgram `two_pass_layernorm M N stride (twoPassLayerNormBody N))
              ⟨0, [s.pids 0]⟩ (liftFusedLayerNormDist eps s)).toOption)
          rw [execTileLangCta_mkLayerNormProgram_oob `two_pass_layernorm M N stride (s.pids 0) _ _ hpid]
          rfl
        · simp only [tilelangFusedLayerNormFrontend, fusedLayerNormKernel_fastMath,
            beq_self_eq_true, ↓reduceIte, fusedLayerNormKernel_bind, fusedLayerNormBound]
          change none = Option.map BlockState.mem (Option.map (projectFusedLayerNormDist s)
            (execTileLangCta .triv (mkLayerNormProgram `fused_layernorm M N stride (fusedLayerNormBody N))
              ⟨0, [s.pids 0]⟩ (liftFusedLayerNormDist eps s)).toOption)
          rw [execTileLangCta_mkLayerNormProgram_oob `fused_layernorm M N stride (s.pids 0) _ _ hpid]
          rfl
    · simp [hp] at h

private theorem triton_twoPassLayerNorm_lower (N stride : Nat) (eps : ℝ) :
    tritonProjection.lower (VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPassIO N stride eps).kernel =
      some (VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPassMathKernel "x" "gamma" "beta" "y" N stride eps).toAlgKernel := by
  change (VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPassIO N stride eps).kernel.toAlgorithm?.toOption = _
  rw [VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPassIO,
      VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPass_projection]
  rfl

private theorem triton_fusedLayerNorm_lower (N stride : Nat) (eps : ℝ) :
    tritonProjection.lower (VeriTile.Bench.Examples.FusedLayerNormCorrect.fusedIO N stride eps).kernel =
      some (VeriTile.Bench.Examples.FusedLayerNormCorrect.fusedMathKernel "x" "gamma" "beta" "y" N stride eps).toAlgKernel := by
  change (VeriTile.Bench.Examples.FusedLayerNormCorrect.fusedIO N stride eps).kernel.toAlgorithm?.toOption = _
  rw [VeriTile.Bench.Examples.FusedLayerNormCorrect.fusedIO,
      VeriTile.Bench.Examples.FusedLayerNormCorrect.fused_projection]
  rfl

private theorem triton_twoPassLayerNorm_execR (N stride : Nat) (hWord : N < 2 ^ 64) (eps : ℝ) (s : BlockState) :
    let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * stride + j.val)
    let gs : Fin N → ℝ := fun j => s.readMem ⟨"gamma"⟩ j.val
    let bs : Fin N → ℝ := fun j => s.readMem ⟨"beta"⟩ j.val
    ∃ f, execR .triv (VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPassMathKernel "x" "gamma" "beta" "y" N stride eps).toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * stride ≤ o ∧ o < s.pids 0 * stride + N then
          MemCell.real (layerNormSpec xs gs bs eps ⟨o - s.pids 0 * stride, by omega⟩)
        else s.mem r o := by
  intro xs gs bs
  rw [execR_triv, VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPass_algorithm]
  have hmod : N % 18446744073709551616 = N := Nat.mod_eq_of_lt (by simpa using hWord)
  simp [VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPassStatements,
    VeriTile.Bench.Examples.FusedLayerNormCorrect.affineTail,
    VeriTile.Bench.Examples.WelfordCorrect.twoPassStatements,
    exec, stepStmts, stepStmt, evalOp.eq_def, hmod,
    Tile.bop, Tile.uop, Tile.natToReal, NumericDType.add, NumericDType.mul, NumericDType.sub,
    NumericDType.div, Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  have hfn : (fun i : Fin N =>
      (xs i - (∑ x : Fin N, xs x) / (N : ℝ)) *
        (Real.sqrt ((∑ x : Fin N, (xs x - (∑ y : Fin N, xs y) / (N : ℝ)) *
          (xs x - (∑ y : Fin N, xs y) / (N : ℝ))) / (N : ℝ) + eps))⁻¹ * gs i + bs i) =
      layerNormSpec xs gs bs eps := by
    funext i
    simp [layerNormSpec, lnVar, lnM2, lnMean, pow_two, div_eq_mul_inv]
  refine (foldl_writeMem_row_eq _ ⟨"y"⟩ N (s.pids 0 * stride)
    (fun i : Fin N =>
      (xs i - (∑ x : Fin N, xs x) / (N : ℝ)) *
        (Real.sqrt ((∑ x : Fin N, (xs x - (∑ y : Fin N, xs y) / (N : ℝ)) *
          (xs x - (∑ y : Fin N, xs y) / (N : ℝ))) / (N : ℝ) + eps))⁻¹ * gs i + bs i)).trans ?_
  funext r o
  by_cases hc : r = ⟨"y"⟩ ∧ s.pids 0 * stride ≤ o ∧ o < s.pids 0 * stride + N
  · rcases hc with ⟨rfl, hge, hlt⟩
    rw [dif_pos ⟨rfl, hge, hlt⟩, dif_pos ⟨rfl, hge, hlt⟩]
    exact congrArg MemCell.real (congrFun hfn ⟨o - s.pids 0 * stride, by omega⟩)
  · rw [dif_neg hc, dif_neg hc]
    simp [BlockState.setReg_mem]

private theorem triton_fusedLayerNorm_execR (N stride : Nat) (hWord : N < 2 ^ 64) (eps : ℝ) (s : BlockState) :
    let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * stride + j.val)
    let gs : Fin N → ℝ := fun j => s.readMem ⟨"gamma"⟩ j.val
    let bs : Fin N → ℝ := fun j => s.readMem ⟨"beta"⟩ j.val
    ∃ f, execR .triv (VeriTile.Bench.Examples.FusedLayerNormCorrect.fusedMathKernel "x" "gamma" "beta" "y" N stride eps).toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * stride ≤ o ∧ o < s.pids 0 * stride + N then
          MemCell.real (layerNormSpec xs gs bs eps ⟨o - s.pids 0 * stride, by omega⟩)
        else s.mem r o := by
  intro xs gs bs
  rw [execR_triv, VeriTile.Bench.Examples.FusedLayerNormCorrect.fused_algorithm]
  have hmod : N % 18446744073709551616 = N := Nat.mod_eq_of_lt (by simpa using hWord)
  have hx : VeriTile.Examples.InputRowLoadedAt s "x" stride N xs := fun _ => rfl
  obtain ⟨t, he, hM, hS, hp, _, hmem⟩ := VeriTile.Bench.Examples.WelfordCorrect.welford_loop_run N stride "x" s xs hx
  have hxt : ∀ i : Fin N, t.readMem "x" (s.pids 0 * stride + i.val) = xs i := fun i =>
    (BlockState.readMem_congr (hmem _ _)).trans rfl
  have hgt : ∀ i : Fin N, t.readMem "gamma" i.val = gs i := fun i =>
    (BlockState.readMem_congr (hmem _ _)).trans rfl
  have hbt : ∀ i : Fin N, t.readMem "beta" i.val = bs i := fun i =>
    (BlockState.readMem_congr (hmem _ _)).trans rfl
  simp only [BlockState.pid_eq] at hp
  simp [VeriTile.Bench.Examples.FusedLayerNormCorrect.fusedStatements,
    VeriTile.Bench.Examples.FusedLayerNormCorrect.affineTail,
    VeriTile.Bench.Examples.WelfordCorrect.onlineStatements,
    exec, stepStmts, stepStmt, evalOp.eq_def, hmod, Tile.bop, Tile.uop, Tile.natToReal]
  have hzero : (0.0 : ℝ) = 0 := by norm_num
  simp only [hzero]
  simp only [VeriTile.Bench.Examples.WelfordCorrect.loopInitial] at he
  rw [he]
  simp [hM, hS, hp, NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div]
  have hfn : (fun i : Fin N =>
      (t.readMem "x" (s.pids 0 * stride + i.val) - VeriTile.Triton.TiledReduction.WelfordRec.twoPassMean xs) *
        (Real.sqrt (VeriTile.Triton.TiledReduction.WelfordRec.twoPassS xs / (N : ℝ) + eps))⁻¹ *
        t.readMem "gamma" i.val + t.readMem "beta" i.val) =
      layerNormSpec xs gs bs eps := by
    funext i
    rw [hxt i, hgt i, hbt i]
    simp [layerNormSpec, lnVar, lnM2, lnMean, VeriTile.Triton.TiledReduction.WelfordRec.twoPassMean,
      VeriTile.Triton.TiledReduction.WelfordRec.twoPassS, div_eq_mul_inv]
  rw [foldl_writeMem_row_eq (f := fun i : Fin N =>
      (t.readMem "x" (s.pids 0 * stride + i.val) - VeriTile.Triton.TiledReduction.WelfordRec.twoPassMean xs) *
        (Real.sqrt (VeriTile.Triton.TiledReduction.WelfordRec.twoPassS xs / (N : ℝ) + eps))⁻¹ *
        t.readMem "gamma" i.val + t.readMem "beta" i.val)]
  funext r o
  by_cases hc : r = ⟨"y"⟩ ∧ s.pids 0 * stride ≤ o ∧ o < s.pids 0 * stride + N
  · rcases hc with ⟨rfl, hge, hlt⟩
    rw [dif_pos ⟨rfl, hge, hlt⟩, dif_pos ⟨rfl, hge, hlt⟩]
    exact congrArg MemCell.real (congrFun hfn ⟨o - s.pids 0 * stride, by omega⟩)
  · rw [dif_neg hc, dif_neg hc]
    simp [BlockState.setReg_mem, hmem]

private theorem fusedLayerNorm_crossFrontend_mk {M N stride : Nat} {eps : ℝ}
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ stride)
    {pT : ComputeKernel} {pL : Program} {kT : AlgKernel} {s : BlockState} (hpid : s.pids 0 < M)
    (hT_low : tritonProjection.lower pT = some kT)
    (hL_low : (tilelangFusedLayerNormProjection M N stride eps hN hN31 hNS).lower pL =
      some (tilelangFusedLayerNormAlg M N stride eps))
    (hT_in : kT.inputs = [⟨"x"⟩, ⟨"gamma"⟩, ⟨"beta"⟩]) (hT_out : kT.outputs = [⟨"y"⟩])
    {fT : BlockState}
    (hfT : execR .triv kT s = some fT)
    (hfT_mem :
      let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * stride + j.val)
      let gs : Fin N → ℝ := fun j => s.readMem ⟨"gamma"⟩ j.val
      let bs : Fin N → ℝ := fun j => s.readMem ⟨"beta"⟩ j.val
      fT.mem = fun r o =>
        if h : r = ⟨"y"⟩ ∧ s.pids 0 * stride ≤ o ∧ o < s.pids 0 * stride + N then
          MemCell.real (layerNormSpec xs gs bs eps ⟨o - s.pids 0 * stride, by omega⟩)
        else s.mem r o) :
    CrossFrontendEquiv tritonProjection (tilelangFusedLayerNormProjection M N stride eps hN hN31 hNS)
      pT pL .triv s := by
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangFusedLayerNormAlg_execR_inBounds .triv M N stride eps s hpid
  have hmemEq : fT.mem = fL.mem := hfT_mem.trans hfL_mem.symm
  have hTp := tritonProjection.ports _ _ hT_low
  refine ⟨kT, tilelangFusedLayerNormAlg M N stride eps, hT_low, hL_low,
    hTp.1.symm.trans hT_in, hTp.2.symm.trans hT_out, ?_, ?_, ?_⟩
  · exact ⟨fT, by
      change (tritonProjection.lower pT).bind (fun k => execR .triv k s) = some fT
      rw [hT_low]; exact hfT⟩
  · have had := (tilelangFusedLayerNormProjection M N stride eps hN hN31 hNS).adequate _ _ hL_low .triv s
    rw [hfL] at had
    cases hsrc : (tilelangFusedLayerNormFrontend M N stride eps).run pL .triv s with
    | none => simp [hsrc] at had
    | some v => exact ⟨v, rfl⟩
  · intro out
    rw [ambientOutput, ambientOutput, hfT, hfL]
    simp only [Option.some.injEq, exists_eq_left']
    constructor <;> (intro h; subst h; funext i n; rw [hmemEq])

/-- **FusedLayerNorm (two-pass): Triton `twoPassIO N stride eps` ≡ TileLang `twoPassLayerNormKernel`**. -/
theorem fusedLayerNorm_twoPass_crossFrontend_equiv (M N stride : Nat) (eps : ℝ)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ stride)
    (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangFusedLayerNormProjection M N stride eps hN hN31 hNS)
      (VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPassIO N stride eps).kernel
      twoPassLayerNormKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_twoPassLayerNorm_execR N stride (by omega) eps s
  exact fusedLayerNorm_crossFrontend_mk hN hN31 hNS hpid
    (triton_twoPassLayerNorm_lower N stride eps) (by simp [tilelangFusedLayerNormProjection])
    (by rw [VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPass_algorithm])
    (by rw [VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPass_algorithm])
    hfT hfT_mem

/-- **FusedLayerNorm (fused Welford): Triton `fusedIO N stride eps` ≡ TileLang `fusedLayerNormKernel`**. -/
theorem fusedLayerNorm_fused_crossFrontend_equiv (M N stride : Nat) (eps : ℝ)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ stride)
    (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangFusedLayerNormProjection M N stride eps hN hN31 hNS)
      (VeriTile.Bench.Examples.FusedLayerNormCorrect.fusedIO N stride eps).kernel
      fusedLayerNormKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_fusedLayerNorm_execR N stride (by omega) eps s
  exact fusedLayerNorm_crossFrontend_mk hN hN31 hNS hpid
    (triton_fusedLayerNorm_lower N stride eps) (by simp [tilelangFusedLayerNormProjection])
    (by rw [VeriTile.Bench.Examples.FusedLayerNormCorrect.fused_algorithm])
    (by rw [VeriTile.Bench.Examples.FusedLayerNormCorrect.fused_algorithm])
    hfT hfT_mem

/-- **FusedLayerNorm (cross-algorithm): Triton `twoPassIO N stride eps` ≡ TileLang `fusedLayerNormKernel`**. -/
theorem fusedLayerNorm_twoPass_vs_fused_crossFrontend_equiv (M N stride : Nat) (eps : ℝ)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ stride)
    (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangFusedLayerNormProjection M N stride eps hN hN31 hNS)
      (VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPassIO N stride eps).kernel
      fusedLayerNormKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_twoPassLayerNorm_execR N stride (by omega) eps s
  exact fusedLayerNorm_crossFrontend_mk hN hN31 hNS hpid
    (triton_twoPassLayerNorm_lower N stride eps) (by simp [tilelangFusedLayerNormProjection])
    (by rw [VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPass_algorithm])
    (by rw [VeriTile.Bench.Examples.FusedLayerNormCorrect.twoPass_algorithm])
    hfT hfT_mem

/-- **FusedLayerNorm (cross-algorithm): Triton `fusedIO N stride eps` ≡ TileLang `twoPassLayerNormKernel`**. -/
theorem fusedLayerNorm_fused_vs_twoPass_crossFrontend_equiv (M N stride : Nat) (eps : ℝ)
    (hN : 0 < N) (hN31 : N < 2 ^ 31) (hNS : N ≤ stride)
    (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangFusedLayerNormProjection M N stride eps hN hN31 hNS)
      (VeriTile.Bench.Examples.FusedLayerNormCorrect.fusedIO N stride eps).kernel
      twoPassLayerNormKernel .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := triton_fusedLayerNorm_execR N stride (by omega) eps s
  exact fusedLayerNorm_crossFrontend_mk hN hN31 hNS hpid
    (triton_fusedLayerNorm_lower N stride eps) (by simp [tilelangFusedLayerNormProjection])
    (by rw [VeriTile.Bench.Examples.FusedLayerNormCorrect.fused_algorithm])
    (by rw [VeriTile.Bench.Examples.FusedLayerNormCorrect.fused_algorithm])
    hfT hfT_mem

end FusedLayerNormEquiv

/-! ## Section 3: Axiom and Trust-Assumption Audits -/

#axiomsClean tilelangFloatSoftmaxProjection
#axiomsClean floatDTypeSoftmax_div_crossFrontend_equiv
#axiomsClean floatDTypeSoftmax_recip_crossFrontend_equiv
#axiomsClean floatDTypeSoftmax_div_vs_recip_crossFrontend_equiv
#axiomsClean floatDTypeSoftmax_recip_vs_div_crossFrontend_equiv

#axiomsClean tilelangFusedLayerNormProjection
#axiomsClean fusedLayerNorm_twoPass_crossFrontend_equiv
#axiomsClean fusedLayerNorm_fused_crossFrontend_equiv
#axiomsClean fusedLayerNorm_twoPass_vs_fused_crossFrontend_equiv
#axiomsClean fusedLayerNorm_fused_vs_twoPass_crossFrontend_equiv

/--
info: Trust assumptions used by floatDTypeSoftmax_div_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions floatDTypeSoftmax_div_crossFrontend_equiv

/--
info: Trust assumptions used by floatDTypeSoftmax_recip_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions floatDTypeSoftmax_recip_crossFrontend_equiv

/--
info: Trust assumptions used by floatDTypeSoftmax_div_vs_recip_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions floatDTypeSoftmax_div_vs_recip_crossFrontend_equiv

/--
info: Trust assumptions used by floatDTypeSoftmax_recip_vs_div_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions floatDTypeSoftmax_recip_vs_div_crossFrontend_equiv

/--
info: Trust assumptions used by fusedLayerNorm_twoPass_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions fusedLayerNorm_twoPass_crossFrontend_equiv

/--
info: Trust assumptions used by fusedLayerNorm_fused_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions fusedLayerNorm_fused_crossFrontend_equiv

/--
info: Trust assumptions used by fusedLayerNorm_twoPass_vs_fused_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions fusedLayerNorm_twoPass_vs_fused_crossFrontend_equiv

/--
info: Trust assumptions used by fusedLayerNorm_fused_vs_twoPass_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions fusedLayerNorm_fused_vs_twoPass_crossFrontend_equiv

end
end VeriTile.Bench.Equiv.Examples.List71Reductions
