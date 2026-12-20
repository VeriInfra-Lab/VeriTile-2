import bench.tilelang.examples.welford.Correct
import bench.examples.Welford.RealCorrect
import VeriTile.Equiv.CrossFrontend
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # K-L.7 (#234): Cross-Frontend Equivalence — Welford Pair (Triton ≡ TileLang)

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` on the shared `AlgKernel` /
`BlockState` base for **Pair 9 (`Welford`, K-L.5)** between the unmodified Triton
kernels under `bench/examples/Welford/` (projected via public `tritonProjection`) and
the unmodified quoted TileLang `Program`s under `bench/tilelang/examples/welford/` on
the shared single-row domain (`s.pids 0 = 0`, `0 < M`, arbitrary `stride : Nat`,
matching K-L.5's `welford_agrees_with_triton_spec` and Triton's address-`0` per-program
output contract):

1. `(WelfordCorrect.onlineIO N stride).kernel` ≡ `welfordOnlineKernel`
   (`welfordOnline_crossFrontend_equiv` — TileLang `T.Serial(N)` with loop-carried
   fragment buffers `cnt_f`, `mean_f`, `m2_f`)
2. `(WelfordCorrect.twopassIO N stride).kernel` ≡ `welfordTwoPassKernel`
   (`welfordTwoPass_crossFrontend_equiv` — TileLang `T.Parallel(N)` + `T.reduce_sum`)
3. Cross-algorithm equivalences:
   - `onlineIO` ≡ `welfordTwoPassKernel` (`welfordOnline_vs_twoPass_crossFrontend_equiv`)
   - `twopassIO` ≡ `welfordOnlineKernel` (`welfordTwoPass_vs_online_crossFrontend_equiv`)

**Direct AST-driven runner & abstract-model boundary (`proved on an abstract model`):**
`tilelangWelfordFrontend` is **direct AST-driven** (not pin-guarded): it enforces the
exact-math gate `p.fastMath == some Bool.false`, specializes `(M, N)` via `Program.bind`,
and executes the bound `Program` statement-by-statement at CTA `⟨0, [s.pids 0]⟩` via the
bench-local K-L.5 executor `Welford.execTileLangCta` (`execTileLangStmts`, `runLoopIters`
executing `T.Serial` loop-carried fragment state and `T.Parallel` in index order, signed
A5.2 `Ops.copyContract`, signed A5.5 `TileOpCall.run Ops.reduceLibrary`, and A3.4-f
`Expr.step`). No tag dispatch or bound-form pin is used in `FrontendSemantics.run`;
`tilelangWelfordProjection.lower` is partial over the two verified positive quotations
(`welfordOnlineKernel`, `welfordTwoPassKernel`). TileLang's auxiliary third global output
`M2` is omitted from `projectWelfordDist` to match Triton's 2-output ABI (`"mean"`,
`"var"`). Exact real arithmetic (`RoundingModel.triv`) only; no IEEE-754 rounding bound
(`#1677`–`#1691`) and no GPU execution are claimed. -/

namespace VeriTile.Bench.Equiv.Examples.Welford

open VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.Welford

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ## Section 1: Direct AST-Driven TileLang Welford Frontend & Memory Bridge -/

/-- Lift a `BlockState` (`.real` channel) into a rank-0 `DistState` for TileLang
`Welford`. Global `"X"` holds `.fp32` values from `"x"`; `"Mean"`, `"M2"`, `"Var"`, and
all other cells carry the non-float sentinel `.of .nat 0` so projection back to
`BlockState` updates only `"mean"` and `"var"` cells written by `execTileLangCta`. -/
def liftWelfordDist (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨(`X : Lean.Name).toString⟩ then
          .of .fp32 (some (s.readMem ⟨"x"⟩ p.offset))
        else .of .nat 0
      else .of .nat 0 }

/-- Project rank-0 `Mean` and `Var` cells written by TileLang back onto `"mean"` and
`"var"` in `BlockState`, erasing their float dtype tag to `.real` and preserving untouched
(`.nat` sentinel) cells and all other regions verbatim. TileLang's auxiliary third output
`M2` is not projected into `BlockState` so the shared port ABI matches Triton's
`[⟨"mean"⟩, ⟨"var"⟩]`. -/
def projectWelfordDist (s : BlockState) (σ' : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"mean"⟩ then
        match σ'.cell (addr `Mean o) with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else if r = ⟨"var"⟩ then
        match σ'.cell (addr `Var o) with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else s.mem r o }

private theorem regName_ne (a b : Lean.Name) (h : a.toString ≠ b.toString) :
    (⟨a.toString⟩ : RegionName) ≠ ⟨b.toString⟩ :=
  fun heq => h (congrArg (fun r : RegionName => r.1) heq)

private theorem liftWelfordDist_numRanks (s : BlockState) :
    0 < (liftWelfordDist s).numRanks := by
  simp [liftWelfordDist, DistState.single]

private theorem liftWelfordDist_X (row N : Nat) (s : BlockState) (j : Fin N) :
    (liftWelfordDist s).cell (addr `X (row * N + j.val)) =
      .of .fp32 (some (s.readMem ⟨"x"⟩ (row * N + j.val))) := by
  simp [liftWelfordDist, addr]

private theorem liftWelfordDist_Mean (s : BlockState) (o : Nat) :
    (liftWelfordDist s).cell (addr `Mean o) = .of .nat 0 := by
  simp [liftWelfordDist, addr, regName_ne `Mean `X DSL.atomicName_toString_ne]

private theorem liftWelfordDist_Var (s : BlockState) (o : Nat) :
    (liftWelfordDist s).cell (addr `Var o) = .of .nat 0 := by
  simp [liftWelfordDist, addr, regName_ne `Var `X DSL.atomicName_toString_ne]

/-- Direct AST-driven single-CTA TileLang `Welford` frontend: enforces the exact-math gate
`p.fastMath == some Bool.false`, binds `(M, N)` via `Program.bind`, and executes CTA
`⟨0, [s.pids 0]⟩` directly through K-L.5's `Welford.execTileLangCta .triv`. -/
def tilelangWelfordFrontend (M N : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩]
  outputs _ := [⟨"mean"⟩, ⟨"var"⟩]
  run p _ s :=
    if p.fastMath == some Bool.false then
      (p.bind [(`M, .integer M), (`N, .integer N)]).toOption.bind fun bound =>
        (execTileLangCta .triv bound ⟨0, [s.pids 0]⟩ (liftWelfordDist s)).toOption.map
          (projectWelfordDist s)
    else none

private theorem evalOpR_floatToInt_none (R : RoundingModel) (s : BlockState) :
    @evalOpR .int [] R (.floatToInt none .real 32 (.const 0)) s = none := by
  conv_lhs => unfold evalOpR

private def failBody : List Stmt :=
  [.assign .int [] "__oob" (.floatToInt none .real 32 (.const 0))]

private theorem stepStmtsR_failBody (R : RoundingModel) (s : BlockState) :
    stepStmtsR R failBody s = none := by
  simp [failBody, stepStmtsR, stepStmtR, evalOpR_floatToInt_none]

/-- Guarded exact-`.real` `AlgKernel` for TileLang `Welford`: when `pid < M`, stores
`welfordMean` into `mean[pid]` and `welfordVar` into `var[pid]`; when `pid ≥ M`, fails
unconditionally (`none`), matching `Welford.execTileLangCta`. -/
def tilelangWelfordAlg (M N : Nat) : AlgKernel :=
  let offs : Op .nat [N] :=
    .add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat N)) (.arange N)
  let x : Op .real [N] := .load .real (.region ⟨"x"⟩ offs) .none
  let count : Op .real [] := .natToReal (.constNat N)
  let mean : Op .real [] :=
    .div .real .nil (@Op.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false x) count
  let d : Op .real [N] := .sub .real .scalarR x mean
  let m2 : Op .real [] := @Op.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false
    (.mul .real (Broadcast.consSame Broadcast.nil) d d)
  let var : Op .real [] := .div .real .nil m2 count
  ⟨[⟨"x"⟩], [⟨"mean"⟩, ⟨"var"⟩],
    [.ifThenElse (.lt .nat .nil (.programId 0) (.constNat M))
      [.store .real [] (.region ⟨"mean"⟩ (.programId 0)) mean .none,
       .store .real [] (.region ⟨"var"⟩ (.programId 0)) var .none]
      failBody]⟩

private theorem evalOpR_reduceSum_vec (R : RoundingModel) {N : Nat}
    (e : Op .real [N]) (s : BlockState) :
    @evalOpR .real [] R (@Op.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false e) s =
      (evalOpR R e s).bind (fun v => some (@Tile.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false v)) := by
  conv_lhs => unfold evalOpR
  rfl

private theorem mean_ne_var : (⟨"mean"⟩ : RegionName) ≠ ⟨"var"⟩ := by decide
private theorem x_ne_mean : (⟨"x"⟩ : RegionName) ≠ ⟨"mean"⟩ := by decide

theorem tilelangWelfordAlg_execR_inBounds (R : RoundingModel) (M N : Nat)
    (s : BlockState) (hpid : s.pids 0 < M) :
    let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)
    ∃ f, execR R (tilelangWelfordAlg M N) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"var"⟩ ∧ o = s.pids 0 then MemCell.real (welfordVar xs)
        else if r = ⟨"mean"⟩ ∧ o = s.pids 0 then MemCell.real (welfordMean xs)
        else s.mem r o := by
  intro xs
  let s1 := s.writeMem ⟨"mean"⟩ (s.pids 0) (welfordMean xs)
  let s2 := s1.writeMem ⟨"var"⟩ (s.pids 0) (welfordVar xs)
  have hread_s1 : ∀ o, s1.readMem ⟨"x"⟩ o = s.readMem ⟨"x"⟩ o := by
    intro o
    simp [s1, BlockState.readMem, BlockState.writeMem_mem]
  have hstep1 :
      stepStmtR R (.store .real [] (.region ⟨"mean"⟩ (.programId 0))
        (.div .real .nil
          (@Op.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false
            (.load .real (.region ⟨"x"⟩ (.add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat N)) (.arange N))) .none))
          (.natToReal (.constNat N))) .none) s = some s1 := by
    simp only [stepStmtR, evalOpR, Tile.bop, Tile.natToReal, Tile.scalar,
      Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.div,
      BlockState.writeMemTypedR, BlockState.writeMemTyped,
      BlockState.writeMemAs, TileShape.allIndices, List.foldl,
      bind, pure, Option.bind]
    rw [evalOpR_reduceSum_vec]
    simp only [evalOpR, Tile.bop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
      NumericDType.add, NumericDType.mul, Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
      bind, Option.bind]
    simp [Region.cast, FloatDType.storeValue, FloatDType.ofReal,
      WithBot.realDiv, s1, BlockState.writeMem, welfordMean, xs]
    rfl
  have hstep2 :
      stepStmtR R (.store .real [] (.region ⟨"var"⟩ (.programId 0))
        (.div .real .nil
          (@Op.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false
            (.mul .real (Broadcast.consSame Broadcast.nil)
              (.sub .real .scalarR
                (.load .real (.region ⟨"x"⟩ (.add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat N)) (.arange N))) .none)
                (.div .real .nil
                  (@Op.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false
                    (.load .real (.region ⟨"x"⟩ (.add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat N)) (.arange N))) .none))
                  (.natToReal (.constNat N))))
              (.sub .real .scalarR
                (.load .real (.region ⟨"x"⟩ (.add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat N)) (.arange N))) .none)
                (.div .real .nil
                  (@Op.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false
                    (.load .real (.region ⟨"x"⟩ (.add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat N)) (.arange N))) .none))
                  (.natToReal (.constNat N))))))
          (.natToReal (.constNat N))) .none) s1 = some s2 := by
    simp only [stepStmtR, evalOpR, Tile.bop, Tile.natToReal, Tile.scalar,
      Broadcast.leftIndex, Broadcast.rightIndex, NumericDType.div,
      BlockState.writeMemTypedR, BlockState.writeMemTyped,
      BlockState.writeMemAs, TileShape.allIndices, List.foldl,
      bind, pure, Option.bind]
    rw [evalOpR_reduceSum_vec]
    simp only [evalOpR, Tile.bop, Tile.natToReal, Tile.scalar,
      Broadcast.leftIndex, Broadcast.rightIndex,
      NumericDType.add, NumericDType.mul, NumericDType.sub, NumericDType.div,
      bind, Option.bind]
    rw [evalOpR_reduceSum_vec]
    simp only [evalOpR, Tile.bop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
      NumericDType.add, NumericDType.mul, Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
      bind, Option.bind]
    have hpid1 : s1.pids 0 = s.pids 0 := rfl
    simp [Region.cast, FloatDType.storeValue, FloatDType.ofReal,
      WithBot.realSub, WithBot.realMul, WithBot.realDiv,
      hpid1, hread_s1, welfordVar, welfordM2, welfordMean, xs, s2, pow_two]
    rfl
  refine ⟨s2, ?_, ?_⟩
  · simp only [tilelangWelfordAlg, execR, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte,
      hstep1, hstep2]
  · funext r o
    simp [s2, s1, BlockState.writeMem_mem]

private theorem tilelangWelfordAlg_execR_oob (R : RoundingModel) (M N : Nat)
    (s : BlockState) (hpid : ¬ s.pids 0 < M) :
    execR R (tilelangWelfordAlg M N) s = none := by
  simp only [tilelangWelfordAlg, execR, stepStmtsR, stepStmtR, evalOpR,
    Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte,
    stepStmtsR_failBody]

/-- Whenever `¬ pid < M`, `Welford.execTileLangCta` rejects `mkWelfordProgram name M N body`
at CTA `⟨0, [pid]⟩` (returning `.error`), without unfolding any private helpers. -/
private theorem execTileLangCta_mkWelfordProgram_oob (name : Lean.Name) (M N pid : Nat)
    (body : List Statement) (s : DistState) (hoob : ¬ pid < M) :
    (execTileLangCta .triv (mkWelfordProgram name M N body) ⟨0, [pid]⟩ s).toOption = none := by
  unfold execTileLangCta
  by_cases hacc : (mkWelfordProgram name M N body).accepted = Bool.true
  · have hctx : (mkWelfordProgram name M N body).kernelContext =
        .ok ⟨[.integer M], [`row], [.integer 128, .integer 1, .integer 1]⟩ := rfl
    have hpre : Params.readPrelude {}
        [.annotate `X (.list [.integer M, .integer N]) (.ident `T.float32),
         .annotate `Mean (.list [.integer M]) (.ident `T.bfloat16),
         .annotate `M2 (.list [.integer M]) (.ident `T.float32),
         .assign (.variable `Var) (.call `T.empty [.pos (.list [.integer M]), .pos (.ident `T.bfloat16)])] =
        .ok { annotations := [(`X, .list [.integer M, .integer N], .ident `T.float32),
                              (`Mean, .list [.integer M], .ident `T.bfloat16),
                              (`M2, .list [.integer M], .ident `T.float32)],
              created := [(`Var, .list [.integer M], .ident `T.bfloat16)] } := rfl
    rw [hacc, hctx]
    cases hall : (mkWelfordProgram name M N body).allocations with
    | error e =>
      simp only [mkWelfordProgram, Params.preludeOf, hpre,
        List.drop, List.length, show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
        Bool.and_true, ↓reduceIte, bind, pure, Except.bind, Except.pure,
        show (List.lookup `Var [(`Var, Value.list [Value.integer M], Value.ident `T.bfloat16)]).isSome = Bool.true from rfl]
      rfl
    | ok allocs =>
      simp only [mkWelfordProgram, Params.preludeOf, hpre,
        List.drop, List.length, show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
        Bool.and_true, ↓reduceIte, bind, pure, Except.bind, Except.pure,
        show (List.lookup `Var [(`Var, Value.list [Value.integer M], Value.ident `T.bfloat16)]).isSome = Bool.true from rfl]
      by_cases hrk : 0 < s.numRanks
      · simp only [hrk, ↓reduceIte]
        generalize hp : (List.mapM _ [Parameter.required `X, Parameter.required `Mean, Parameter.required `M2] :
            Except String (List (Lean.Name × Expr.Scalar))) = resP
        cases resP with
        | error e => rfl
        | ok params =>
          generalize hc : (List.mapM _ [(`Var, Value.list [Value.integer M], Value.ident `T.bfloat16)] :
              Except String (List (Lean.Name × Expr.Scalar))) = resC
          cases resC with
          | error e => rfl
          | ok created =>
            simp [List.zip, List.zipWith, List.forIn_cons,
              hoob, bind, Except.bind, Except.toOption]
      · simp [hrk, Except.toOption]
  · have hf : (mkWelfordProgram name M N body).accepted = Bool.false := by
      cases h : (mkWelfordProgram name M N body).accepted
      · rfl
      · exact absurd h hacc
    rw [hf]
    rfl

private theorem projectWelfordDist_of_cta {M N : Nat} {p bound : Program} {s : BlockState}
    (hfm : p.fastMath = some Bool.false)
    (hbind : p.bind [(`M, .integer M), (`N, .integer N)] = .ok bound)
    (hcta :
      let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)
      ∃ σ', execTileLangCta .triv bound ⟨0, [s.pids 0]⟩ (liftWelfordDist s) = .ok σ' ∧
        σ'.cell (addr `Mean (s.pids 0)) = Expr.storeCell .triv (.global 0) .bf16 .fp32 (some (welfordMean xs)) ∧
        σ'.cell (addr `Var (s.pids 0)) = Expr.storeCell .triv (.global 0) .bf16 .fp32 (some (welfordVar xs)) ∧
        (∀ a : Addr, a.space = .global 0 →
          a ≠ addr `Mean (s.pids 0) → a ≠ addr `M2 (s.pids 0) → a ≠ addr `Var (s.pids 0) →
          σ'.cell a = (liftWelfordDist s).cell a)) :
    let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)
    ∃ f, (tilelangWelfordFrontend M N).run p .triv s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"var"⟩ ∧ o = s.pids 0 then MemCell.real (welfordVar xs)
        else if r = ⟨"mean"⟩ ∧ o = s.pids 0 then MemCell.real (welfordMean xs)
        else s.mem r o := by
  intro xs
  obtain ⟨σ', hrun, hmean, hvar, hfr⟩ := hcta
  refine ⟨projectWelfordDist s σ', ?_, ?_⟩
  · simp only [tilelangWelfordFrontend, hfm, beq_self_eq_true, ↓reduceIte, hbind,
      Except.toOption, Option.bind_some, hrun, Option.map_some]
  · funext r o
    unfold projectWelfordDist
    dsimp only
    by_cases hv : r = ⟨"var"⟩ ∧ o = s.pids 0
    · rcases hv with ⟨rfl, rfl⟩
      simp only [mean_ne_var.symm, and_self, ↓reduceIte, hvar]
      rfl
    · rw [if_neg hv]
      by_cases hm : r = ⟨"mean"⟩ ∧ o = s.pids 0
      · rcases hm with ⟨rfl, rfl⟩
        simp only [and_self, ↓reduceIte, hmean]
        rfl
      · rw [if_neg hm]
        by_cases hrM : r = ⟨"mean"⟩
        · subst hrM
          rw [if_pos rfl]
          have ho : o ≠ s.pids 0 := fun h => hm ⟨rfl, h⟩
          have hneM : addr `Mean o ≠ addr `Mean (s.pids 0) :=
            fun heq => ho (by simpa [addr] using congrArg Addr.offset heq)
          have hneM2 : addr `Mean o ≠ addr `M2 (s.pids 0) :=
            fun heq => (DSL.atomicName_toString_ne : (`Mean).toString ≠ (`M2).toString)
              (congrArg (fun a => a.region.name) heq)
          have hneV : addr `Mean o ≠ addr `Var (s.pids 0) :=
            fun heq => (DSL.atomicName_toString_ne : (`Mean).toString ≠ (`Var).toString)
              (congrArg (fun a => a.region.name) heq)
          rw [hfr _ rfl hneM hneM2 hneV, liftWelfordDist_Mean]
          rfl
        · rw [if_neg hrM]
          by_cases hrV : r = ⟨"var"⟩
          · subst hrV
            rw [if_pos rfl]
            have ho : o ≠ s.pids 0 := fun h => hv ⟨rfl, h⟩
            have hneM : addr `Var o ≠ addr `Mean (s.pids 0) :=
              fun heq => (DSL.atomicName_toString_ne : (`Var).toString ≠ (`Mean).toString)
                (congrArg (fun a => a.region.name) heq)
            have hneM2 : addr `Var o ≠ addr `M2 (s.pids 0) :=
              fun heq => (DSL.atomicName_toString_ne : (`Var).toString ≠ (`M2).toString)
                (congrArg (fun a => a.region.name) heq)
            have hneV : addr `Var o ≠ addr `Var (s.pids 0) :=
              fun heq => ho (by simpa [addr] using congrArg Addr.offset heq)
            rw [hfr _ rfl hneM hneM2 hneV, liftWelfordDist_Var]
            rfl
          · rw [if_neg hrV]

/-- Non-vacuous `Projection` for the direct AST-driven TileLang `Welford` frontend,
covering both positive K-L.5 quotations (`welfordOnlineKernel` with `T.Serial` loop-carried
fragment buffers and `welfordTwoPassKernel`). Adequacy is proved against K-L.5's
`welford_online_cta` and `welford_twopass_cta` for every `RoundingModel R` and every
`BlockState s`. -/
def tilelangWelfordProjection (M N : Nat) (hN : 0 < N) (hN31 : N < 2 ^ 31) :
    Projection (tilelangWelfordFrontend M N) where
  lower p :=
    open Classical in
    if p = welfordOnlineKernel ∨ p = welfordTwoPassKernel then
      some (tilelangWelfordAlg M N)
    else none
  ports p k h := by
    by_cases hp : p = welfordOnlineKernel ∨ p = welfordTwoPassKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h
      subst h
      exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = welfordOnlineKernel ∨ p = welfordTwoPassKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h
      subst h
      by_cases hpid : s.pids 0 < M
      · obtain ⟨fA, hfA, hfA_mem⟩ := tilelangWelfordAlg_execR_inBounds R M N s hpid
        let row : Fin M := ⟨s.pids 0, hpid⟩
        let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)
        have hfS : ∃ fS, (tilelangWelfordFrontend M N).run p .triv s = some fS ∧
            fS.mem = fA.mem := by
          rcases hp with rfl | rfl
          · obtain ⟨σ', hr, _, hm, _, hv, hfr⟩ := welford_online_cta .triv M N hN hN31 row xs
              (liftWelfordDist s) (liftWelfordDist_numRanks s) (liftWelfordDist_X (s.pids 0) N s)
            obtain ⟨fS, hfS, hfS_mem⟩ := projectWelfordDist_of_cta
              (by decide : welfordOnlineKernel.fastMath = some Bool.false)
              (welfordOnlineKernel_bind M N) ⟨σ', hr, hm, hv, hfr⟩
            exact ⟨fS, hfS, hfS_mem.trans hfA_mem.symm⟩
          · obtain ⟨σ', hr, _, hm, _, hv, hfr⟩ := welford_twopass_cta .triv M N hN hN31 row xs
              (liftWelfordDist s) (liftWelfordDist_numRanks s) (liftWelfordDist_X (s.pids 0) N s)
            obtain ⟨fS, hfS, hfS_mem⟩ := projectWelfordDist_of_cta
              (by decide : welfordTwoPassKernel.fastMath = some Bool.false)
              (welfordTwoPassKernel_bind M N) ⟨σ', hr, hm, hv, hfr⟩
            exact ⟨fS, hfS, hfS_mem.trans hfA_mem.symm⟩
        obtain ⟨fS, hfS_run, hfS_mem⟩ := hfS
        rw [hfA]
        change Option.map BlockState.mem (some fA) =
          Option.map BlockState.mem ((tilelangWelfordFrontend M N).run p .triv s)
        rw [hfS_run, Option.map_some, Option.map_some, hfS_mem]
      · rw [tilelangWelfordAlg_execR_oob R M N s hpid]
        change none = Option.map BlockState.mem ((tilelangWelfordFrontend M N).run p .triv s)
        rcases hp with rfl | rfl
        · simp only [tilelangWelfordFrontend,
            show welfordOnlineKernel.fastMath = some Bool.false by decide,
            beq_self_eq_true, ↓reduceIte, welfordOnlineKernel_bind, welfordOnlineBound]
          change none = Option.map BlockState.mem (Option.map (projectWelfordDist s)
            (execTileLangCta .triv (mkWelfordProgram `welford_online M N (welfordOnlineBody N))
              ⟨0, [s.pids 0]⟩ (liftWelfordDist s)).toOption)
          rw [execTileLangCta_mkWelfordProgram_oob `welford_online M N (s.pids 0) _ _ hpid]
          rfl
        · simp only [tilelangWelfordFrontend,
            show welfordTwoPassKernel.fastMath = some Bool.false by decide,
            beq_self_eq_true, ↓reduceIte, welfordTwoPassKernel_bind, welfordTwoPassBound]
          change none = Option.map BlockState.mem (Option.map (projectWelfordDist s)
            (execTileLangCta .triv (mkWelfordProgram `welford_twopass M N (welfordTwoPassBody N))
              ⟨0, [s.pids 0]⟩ (liftWelfordDist s)).toOption)
          rw [execTileLangCta_mkWelfordProgram_oob `welford_twopass M N (s.pids 0) _ _ hpid]
          rfl
    · simp [hp] at h

/-! ## Section 2: Triton `Welford` Lowering, Execution & Port Lemmas -/

theorem triton_twopassWelford_lower (N stride : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.WelfordCorrect.twopassIO N stride).kernel =
      some (VeriTile.Bench.Examples.WelfordCorrect.twopassMathKernel "x" "mean" "var" N stride).toAlgKernel := by
  change (VeriTile.Bench.Examples.WelfordCorrect.twopassIO N stride).kernel.toAlgorithm?.toOption = _
  rw [VeriTile.Bench.Examples.WelfordCorrect.twopassIO,
      VeriTile.Bench.Examples.WelfordCorrect.twopass_projection]
  rfl

theorem triton_onlineWelford_lower (N stride : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.WelfordCorrect.onlineIO N stride).kernel =
      some (VeriTile.Bench.Examples.WelfordCorrect.onlineMathKernel "x" "mean" "var" N stride).toAlgKernel := by
  change (VeriTile.Bench.Examples.WelfordCorrect.onlineIO N stride).kernel.toAlgorithm?.toOption = _
  simp only [VeriTile.Bench.Examples.WelfordCorrect.onlineIO, KernelIO₁ₓ₂.withKernel,
    VeriTile.Bench.Examples.WelfordCorrect.online_projection]
  rfl

private theorem triton_twopassWelford_ports (N stride : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.WelfordCorrect.twopassIO N stride).kernel = [⟨"x"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.WelfordCorrect.twopassIO N stride).kernel =
      [⟨"mean"⟩, ⟨"var"⟩] := by
  have hl := triton_twopassWelford_lower N stride
  have hp := tritonProjection.ports _ _ hl
  rw [VeriTile.Bench.Examples.WelfordCorrect.twopass_algorithm] at hp
  exact ⟨hp.1.symm, hp.2.symm⟩

private theorem triton_onlineWelford_ports (N stride : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.WelfordCorrect.onlineIO N stride).kernel = [⟨"x"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.WelfordCorrect.onlineIO N stride).kernel =
      [⟨"mean"⟩, ⟨"var"⟩] := by
  have hl := triton_onlineWelford_lower N stride
  have hp := tritonProjection.ports _ _ hl
  rw [VeriTile.Bench.Examples.WelfordCorrect.online_algorithm] at hp
  exact ⟨hp.1.symm, hp.2.symm⟩

theorem triton_twopassWelford_execR (N stride : Nat) (hWord : N < 2 ^ 64) (s : BlockState) :
    let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * stride + j.val)
    ∃ f, execR .triv (VeriTile.Bench.Examples.WelfordCorrect.twopassMathKernel "x" "mean" "var" N stride).toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"var"⟩ ∧ o = 0 then MemCell.real (welfordVar xs)
        else if r = ⟨"mean"⟩ ∧ o = 0 then MemCell.real (welfordMean xs)
        else s.mem r o := by
  intro xs
  rw [execR_triv, VeriTile.Bench.Examples.WelfordCorrect.twopass_algorithm]
  have hmod : N % 18446744073709551616 = N := Nat.mod_eq_of_lt (by simpa using hWord)
  simp [VeriTile.Bench.Examples.WelfordCorrect.twoPassStatements, exec, stepStmts, stepStmt,
    evalOp.eq_def, Tile.bop, Tile.natToReal, NumericDType.add, NumericDType.mul,
    NumericDType.sub, NumericDType.div, Tile.reduceSumDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex, hmod]
  funext r o
  simp [BlockState.writeMem_mem, BlockState.setReg_mem, welfordVar, welfordM2, welfordMean, xs, pow_two]
  rfl

theorem triton_onlineWelford_execR (N stride : Nat) (hWord : N < 2 ^ 64) (s : BlockState) :
    let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * stride + j.val)
    ∃ f, execR .triv (VeriTile.Bench.Examples.WelfordCorrect.onlineMathKernel "x" "mean" "var" N stride).toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"var"⟩ ∧ o = 0 then MemCell.real (welfordVar xs)
        else if r = ⟨"mean"⟩ ∧ o = 0 then MemCell.real (welfordMean xs)
        else s.mem r o := by
  intro xs
  rw [execR_triv, VeriTile.Bench.Examples.WelfordCorrect.online_algorithm]
  have hmod : N % 18446744073709551616 = N := Nat.mod_eq_of_lt (by simpa using hWord)
  have hx : VeriTile.Examples.InputRowLoadedAt s "x" stride N xs := fun _ => rfl
  obtain ⟨t, he, hM, hS, _, _, hmem⟩ :=
    VeriTile.Bench.Examples.WelfordCorrect.welford_loop_run N stride "x" s xs hx
  let counted := t.setReg "count" .real [] (Tile.scalar (some (N : ℝ)))
  let result := (counted.writeMem "mean" 0 (welfordMean xs)).writeMem "var" 0 (welfordVar xs)
  refine ⟨result, ?_, ?_⟩
  · simp [VeriTile.Bench.Examples.WelfordCorrect.onlineStatements, exec, stepStmts, stepStmt,
      evalOp.eq_def, Tile.bop, Tile.natToReal, VeriTile.Examples.onlineWelfordLoopBody]
    simp only [VeriTile.Bench.Examples.WelfordCorrect.loopInitial,
      VeriTile.Examples.onlineWelfordLoopBody] at he
    have hz : (0.0 : ℝ) = 0 := by norm_num
    simp only [hz]
    rw [he]
    have hm_eq : VeriTile.Triton.TiledReduction.WelfordRec.twoPassMean xs = welfordMean xs := rfl
    have hv_eq : VeriTile.Triton.TiledReduction.WelfordRec.twoPassS xs / (N : ℝ) = welfordVar xs := rfl
    simp [NumericDType.div, hM, hS, hm_eq, hv_eq, result, counted, hmod]
  · funext r o
    simp [result, counted, BlockState.writeMem_mem, BlockState.setReg_mem, hmem]

/-! ## Section 3: Headline Cross-Frontend Equivalence Theorems (Pair 9: `Welford`) -/

private theorem welford_crossFrontend_of_exec
    {pT : ComputeKernel} {pL : Program} {kT : AlgKernel}
    (M N stride : Nat) (hM : 0 < M) (hN : 0 < N) (hN31 : N < 2 ^ 31)
    (s : BlockState) (hpid0 : s.pids 0 = 0)
    (hT_low : tritonProjection.lower pT = some kT)
    (hL_low : (tilelangWelfordProjection M N hN hN31).lower pL = some (tilelangWelfordAlg M N))
    (hT_ports : tritonFrontend.inputs pT = [⟨"x"⟩] ∧ tritonFrontend.outputs pT = [⟨"mean"⟩, ⟨"var"⟩])
    (hT_exec :
      let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * stride + j.val)
      ∃ f, execR .triv kT s = some f ∧
        f.mem = fun r o =>
          if r = ⟨"var"⟩ ∧ o = 0 then MemCell.real (welfordVar xs)
          else if r = ⟨"mean"⟩ ∧ o = 0 then MemCell.real (welfordMean xs)
          else s.mem r o) :
    CrossFrontendEquiv tritonProjection (tilelangWelfordProjection M N hN hN31)
      pT pL .triv s := by
  have hpidLt : s.pids 0 < M := by rw [hpid0]; exact hM
  obtain ⟨fT, hfT, hfT_mem⟩ := hT_exec
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangWelfordAlg_execR_inBounds .triv M N s hpidLt
  have hT_src : ∃ u, tritonFrontend.run pT .triv s = some u := by
    have had := tritonProjection.adequate pT kT hT_low .triv s
    cases hrun : tritonFrontend.run pT .triv s with
    | none => simp [hfT, hrun] at had
    | some u => exact ⟨u, rfl⟩
  have hL_src : ∃ v, (tilelangWelfordFrontend M N).run pL .triv s = some v := by
    have had := (tilelangWelfordProjection M N hN hN31).adequate pL _ hL_low .triv s
    cases hrun : (tilelangWelfordFrontend M N).run pL .triv s with
    | none => simp [hfL, hrun] at had
    | some v => exact ⟨v, rfl⟩
  refine ⟨kT, tilelangWelfordAlg M N, hT_low, hL_low,
    hT_ports.1, hT_ports.2, hT_src, hL_src, ?_⟩
  intro obs
  simp only [ambientOutput, hfT, hfL, Option.some.injEq, exists_eq_left']
  have hmem_eq : fT.mem = fL.mem := by
    rw [hfT_mem, hfL_mem]
    simp [hpid0]
  rw [hmem_eq]

/-- **Pair 9a (`Welford` — Online `T.Serial` with loop-carried fragments):** Triton
`WelfordCorrect.onlineIO N stride` is `CrossFrontendEquiv` to TileLang
`welfordOnlineKernel` on the shared single-row domain (`s.pids 0 = 0`, `0 < M`) under
`RoundingModel.triv`. -/
theorem welfordOnline_crossFrontend_equiv (M N stride : Nat)
    (hM : 0 < M) (hN : 0 < N) (hN31 : N < 2 ^ 31)
    (s : BlockState) (hpid0 : s.pids 0 = 0) :
    CrossFrontendEquiv tritonProjection (tilelangWelfordProjection M N hN hN31)
      (VeriTile.Bench.Examples.WelfordCorrect.onlineIO N stride).kernel
      welfordOnlineKernel .triv s :=
  welford_crossFrontend_of_exec M N stride hM hN hN31 s hpid0
    (triton_onlineWelford_lower N stride)
    (by simp [tilelangWelfordProjection])
    (triton_onlineWelford_ports N stride)
    (triton_onlineWelford_execR N stride (by omega) s)

/-- **Pair 9b (`Welford` — Two-pass `T.Parallel` + `T.reduce_sum`):** Triton
`WelfordCorrect.twopassIO N stride` is `CrossFrontendEquiv` to TileLang
`welfordTwoPassKernel` on the shared single-row domain (`s.pids 0 = 0`, `0 < M`) under
`RoundingModel.triv`. -/
theorem welfordTwoPass_crossFrontend_equiv (M N stride : Nat)
    (hM : 0 < M) (hN : 0 < N) (hN31 : N < 2 ^ 31)
    (s : BlockState) (hpid0 : s.pids 0 = 0) :
    CrossFrontendEquiv tritonProjection (tilelangWelfordProjection M N hN hN31)
      (VeriTile.Bench.Examples.WelfordCorrect.twopassIO N stride).kernel
      welfordTwoPassKernel .triv s :=
  welford_crossFrontend_of_exec M N stride hM hN hN31 s hpid0
    (triton_twopassWelford_lower N stride)
    (by simp [tilelangWelfordProjection])
    (triton_twopassWelford_ports N stride)
    (triton_twopassWelford_execR N stride (by omega) s)

/-- **Pair 9c (Cross-algorithm):** Triton `WelfordCorrect.onlineIO N stride` is
`CrossFrontendEquiv` to TileLang `welfordTwoPassKernel` on the shared single-row domain. -/
theorem welfordOnline_vs_twoPass_crossFrontend_equiv (M N stride : Nat)
    (hM : 0 < M) (hN : 0 < N) (hN31 : N < 2 ^ 31)
    (s : BlockState) (hpid0 : s.pids 0 = 0) :
    CrossFrontendEquiv tritonProjection (tilelangWelfordProjection M N hN hN31)
      (VeriTile.Bench.Examples.WelfordCorrect.onlineIO N stride).kernel
      welfordTwoPassKernel .triv s :=
  welford_crossFrontend_of_exec M N stride hM hN hN31 s hpid0
    (triton_onlineWelford_lower N stride)
    (by simp [tilelangWelfordProjection])
    (triton_onlineWelford_ports N stride)
    (triton_onlineWelford_execR N stride (by omega) s)

/-- **Pair 9d (Cross-algorithm):** Triton `WelfordCorrect.twopassIO N stride` is
`CrossFrontendEquiv` to TileLang `welfordOnlineKernel` on the shared single-row domain. -/
theorem welfordTwoPass_vs_online_crossFrontend_equiv (M N stride : Nat)
    (hM : 0 < M) (hN : 0 < N) (hN31 : N < 2 ^ 31)
    (s : BlockState) (hpid0 : s.pids 0 = 0) :
    CrossFrontendEquiv tritonProjection (tilelangWelfordProjection M N hN hN31)
      (VeriTile.Bench.Examples.WelfordCorrect.twopassIO N stride).kernel
      welfordOnlineKernel .triv s :=
  welford_crossFrontend_of_exec M N stride hM hN hN31 s hpid0
    (triton_twopassWelford_lower N stride)
    (by simp [tilelangWelfordProjection])
    (triton_twopassWelford_ports N stride)
    (triton_twopassWelford_execR N stride (by omega) s)

/-! ## Section 4: Axiom and Trust-Assumption Audits -/

#axiomsClean welfordOnline_crossFrontend_equiv
#axiomsClean welfordTwoPass_crossFrontend_equiv
#axiomsClean welfordOnline_vs_twoPass_crossFrontend_equiv
#axiomsClean welfordTwoPass_vs_online_crossFrontend_equiv

/--
info: Trust assumptions used by welfordOnline_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions welfordOnline_crossFrontend_equiv

/--
info: Trust assumptions used by welfordTwoPass_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions welfordTwoPass_crossFrontend_equiv

/--
info: Trust assumptions used by welfordOnline_vs_twoPass_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions welfordOnline_vs_twoPass_crossFrontend_equiv

/--
info: Trust assumptions used by welfordTwoPass_vs_online_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions welfordTwoPass_vs_online_crossFrontend_equiv

end
end VeriTile.Bench.Equiv.Examples.Welford
