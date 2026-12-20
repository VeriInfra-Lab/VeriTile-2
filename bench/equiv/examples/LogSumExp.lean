import bench.tilelang.examples.logsumexp.Correct
import bench.examples.StableLogSumExp.RealCorrect
import VeriTile.Equiv.CrossFrontend
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # K-L.7 (#234): Cross-Frontend Equivalence — StableLogSumExp Pair (Triton ≡ TileLang)

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` on the shared `AlgKernel` /
`BlockState` base for **Pair 8 (`StableLogSumExp`, K-L.5)** between the unmodified
Triton kernels under `bench/examples/StableLogSumExp/` (projected via public
`tritonProjection`) and the unmodified quoted TileLang `Program`s under
`bench/tilelang/examples/logsumexp/`:

1. `(StableLogSumExpCorrect.directIO N).kernel` ≡ `directLogSumExpKernel`
   (`directLogSumExp_crossFrontend_equiv`)
2. `(StableLogSumExpCorrect.directIO N).kernel` ≡ `stableLogSumExpKernel`
   (`stableLogSumExp_crossFrontend_equiv`)
3. `(StableLogSumExpCorrect.optimizedIO N).kernel` ≡ `guardedLogSumExpKernel`
   (`guardedLogSumExp_crossFrontend_equiv` — universally covering all three guarded
   branches `keep`, `simplify`, and `fallback`)
4. Cross-variant equivalences:
   - `directIO` ≡ `guardedLogSumExpKernel` (`direct_vs_guarded_logSumExp_crossFrontend_equiv`)
   - `optimizedIO` ≡ `stableLogSumExpKernel` (`optimized_vs_stable_logSumExp_crossFrontend_equiv`)
   - `optimizedIO` ≡ `directLogSumExpKernel` (`optimized_vs_direct_logSumExp_crossFrontend_equiv`)

**Direct AST-driven runner & abstract-model boundary (`proved on an abstract model`):**
`tilelangLogSumExpFrontend` is **direct AST-driven** (not pin-guarded): it enforces the
exact-math gate `p.fastMath == some Bool.false`, specializes `(M, N)` via `Program.bind`,
and executes the bound `Program` statement-by-statement at CTA `⟨0, [s.pids 0]⟩` via the
bench-local K-L.5 executor `LogSumExp.execTileLangCta` (`execTileLangStmt`,
`execParallelLoop` running `T.Parallel` in index order, signed A5.2 `Ops.copyContract`,
signed A5.5 `TileOpCall.run Ops.reduceLibrary`, and A3.4-f `Expr.step`). No tag dispatch
or bound-form pin is used in `FrontendSemantics.run`; `tilelangLogSumExpProjection.lower`
is partial over the three verified positive quotations (`directLogSumExpKernel`,
`stableLogSumExpKernel`, `guardedLogSumExpKernel`). Exact real arithmetic (`RoundingModel.triv`)
only; no IEEE-754 rounding bound (`#1677`–`#1691`) and no GPU execution are claimed. -/

namespace VeriTile.Bench.Equiv.Examples.LogSumExp

open VeriTile.Dist VeriTile.Equiv VeriTile.Equiv.CrossFrontend
open VeriTile.TileLang VeriTile.TileLang.Ops VeriTile.Triton
open VeriTile.Bench.TileLang.Examples.LogSumExp

noncomputable section
set_option maxRecDepth 32768
set_option maxHeartbeats 4000000

/-! ## Section 1: Direct AST-Driven TileLang LogSumExp Frontend & Memory Bridge -/

/-- Lift a `BlockState` (`.real` channel) into a rank-0 `DistState` for TileLang
`StableLogSumExp`. Global `"X"` holds `.fp32` values from `"x"`; `"Consts"[0]` supplies
exact `1 / ln 2` (`log2e`) and `"Consts"[1]` supplies exact `ln 2` (`ln2`); `"Y"` and all
other cells carry the non-float sentinel `.of .nat 0` so projection back to `BlockState`
updates only cells actually written by `execTileLangCta`. -/
def liftLogSumExpDist (s : BlockState) : DistState :=
  { DistState.single default with
    cell := fun p =>
      if p.space = .global 0 then
        if p.region = ⟨(`X : Lean.Name).toString⟩ then
          .of .fp32 (some (s.readMem ⟨"x"⟩ p.offset))
        else if p.region = ⟨(`Consts : Lean.Name).toString⟩ ∧ p.offset = 0 then
          .of .fp32 (some log2e)
        else if p.region = ⟨(`Consts : Lean.Name).toString⟩ ∧ p.offset = 1 then
          .of .fp32 (some ln2)
        else .of .nat 0
      else .of .nat 0 }

/-- Project rank-0 `Y` cells written by TileLang back onto `"y"` in `BlockState`, erasing
their float dtype tag to `.real` and preserving untouched (`.nat` sentinel) cells and all
non-`"y"` cells verbatim. -/
def projectLogSumExpDist (s : BlockState) (σ' : DistState) : BlockState :=
  { s with
    mem := fun r o =>
      if r = ⟨"y"⟩ then
        match σ'.cell (addr `Y o) with
        | ⟨.nat, _⟩ => s.mem r o
        | c => c.eraseDType
      else s.mem r o }

private theorem regName_ne (a b : Lean.Name) (h : a.toString ≠ b.toString) :
    (⟨a.toString⟩ : RegionName) ≠ ⟨b.toString⟩ :=
  fun heq => h (congrArg (fun r : RegionName => r.1) heq)

private theorem liftLogSumExpDist_numRanks (s : BlockState) :
    0 < (liftLogSumExpDist s).numRanks := by
  simp [liftLogSumExpDist, DistState.single]

private theorem liftLogSumExpDist_X (row N : Nat) (s : BlockState) (j : Fin N) :
    (liftLogSumExpDist s).cell (addr `X (row * N + j.val)) =
      .of .fp32 (some (s.readMem ⟨"x"⟩ (row * N + j.val))) := by
  simp [liftLogSumExpDist, addr]

private theorem liftLogSumExpDist_c0 (s : BlockState) :
    (liftLogSumExpDist s).cell (addr `Consts 0) = .of .fp32 (some log2e) := by
  simp [liftLogSumExpDist, addr, regName_ne `Consts `X DSL.atomicName_toString_ne]

private theorem liftLogSumExpDist_c1 (s : BlockState) :
    (liftLogSumExpDist s).cell (addr `Consts 1) = .of .fp32 (some ln2) := by
  simp [liftLogSumExpDist, addr, regName_ne `Consts `X DSL.atomicName_toString_ne]

private theorem liftLogSumExpDist_Y (s : BlockState) (o : Nat) :
    (liftLogSumExpDist s).cell (addr `Y o) = .of .nat 0 := by
  simp [liftLogSumExpDist, addr,
    regName_ne `Y `X DSL.atomicName_toString_ne,
    regName_ne `Y `Consts DSL.atomicName_toString_ne]

/-- Direct AST-driven single-CTA TileLang `StableLogSumExp` frontend: enforces the
exact-math gate `p.fastMath == some Bool.false`, binds `(M, N)` via `Program.bind`, and
executes CTA `⟨0, [s.pids 0]⟩` directly through K-L.5's `execTileLangCta .triv`. -/
def tilelangLogSumExpFrontend (M N : Nat) : FrontendSemantics Program where
  inputs _ := [⟨"x"⟩]
  outputs _ := [⟨"y"⟩]
  run p _ s :=
    if p.fastMath == some Bool.false then
      (p.bind [(`M, .integer M), (`N, .integer N)]).toOption.bind fun bound =>
        (execTileLangCta .triv bound ⟨0, [s.pids 0]⟩ (liftLogSumExpDist s)).toOption.map
          (projectLogSumExpDist s)
    else none

private theorem evalOpR_floatToInt_none (R : RoundingModel) (s : BlockState) :
    @evalOpR .int [] R (.floatToInt none .real 32 (.const 0)) s = none := by
  conv_lhs => unfold evalOpR

private def failBody : List Stmt :=
  [.assign .int [] "__oob" (.floatToInt none .real 32 (.const 0))]

private theorem stepStmtsR_failBody (R : RoundingModel) (s : BlockState) :
    stepStmtsR R failBody s = none := by
  simp [failBody, stepStmtsR, stepStmtR, evalOpR_floatToInt_none]

/-- Guarded exact-`.real` `AlgKernel` for TileLang `StableLogSumExp`: when `pid < M`,
computes `Real.log (∑ j : Fin N, Real.exp (x[pid * N + j]))` and stores it into `y[pid]`;
when `pid ≥ M`, fails unconditionally (`none`), matching `execTileLangCta`. -/
def tilelangLogSumExpAlg (M N : Nat) : AlgKernel :=
  let offs : Op .nat [N] :=
    .add .nat .scalarL (.mul .nat .nil (.programId 0) (.constNat N)) (.arange N)
  let e : Op .real [N] := .exp (.load .real (.region ⟨"x"⟩ offs) .none)
  let sum : Op .real [] := @Op.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false e
  ⟨[⟨"x"⟩], [⟨"y"⟩],
    [.ifThenElse (.lt .nat .nil (.programId 0) (.constNat M))
      [.store .real [] (.region ⟨"y"⟩ (.programId 0)) (.log sum) .none]
      failBody]⟩

private theorem evalOpR_reduceSum_vec (R : RoundingModel) {N : Nat}
    (e : Op .real [N]) (s : BlockState) :
    @evalOpR .real [] R (@Op.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false e) s =
      (evalOpR R e s).bind (fun v => some (@Tile.reduceSum [N] ⟨0, Nat.zero_lt_one⟩ Bool.false v)) := by
  conv_lhs => unfold evalOpR
  rfl

theorem tilelangLogSumExpAlg_execR_inBounds (R : RoundingModel) (M N : Nat)
    (s : BlockState) (hpid : s.pids 0 < M) :
    ∃ f, execR R (tilelangLogSumExpAlg M N) s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then
          MemCell.real (logSumExpSpec (fun j : Fin N => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))
        else s.mem r o := by
  refine ⟨s.writeMem ⟨"y"⟩ (s.pids 0)
      (logSumExpSpec (fun j : Fin N => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val))), ?_, ?_⟩
  · simp only [tilelangLogSumExpAlg, execR, stepStmtsR, stepStmtR, evalOpR,
      Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
      Tile.scalar, Tile.uop,
      BlockState.writeMemTypedR, BlockState.writeMemTyped,
      BlockState.writeMemAs, BlockState.writeMem,
      TileShape.allIndices, List.foldl,
      bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte]
    rw [evalOpR_reduceSum_vec]
    simp only [evalOpR, Tile.bop, Tile.uop, Tile.scalar, Broadcast.leftIndex, Broadcast.rightIndex,
      NumericDType.add, NumericDType.mul, Tile.reduceSum, Tile.reduceSumDrop,
      TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex,
      bind, Option.bind]
    simp [Region.cast, FloatDType.storeValue, FloatDType.ofReal,
      WithBot.realExp, WithBot.realLog, MemCell.real, logSumExpSpec]
    rfl
  · rfl

private theorem tilelangLogSumExpAlg_execR_oob (R : RoundingModel) (M N : Nat)
    (s : BlockState) (hpid : ¬ s.pids 0 < M) :
    execR R (tilelangLogSumExpAlg M N) s = none := by
  simp only [tilelangLogSumExpAlg, execR, stepStmtsR, stepStmtR, evalOpR,
    Tile.cop, ComparableDType.lt, Broadcast.leftIndex, Broadcast.rightIndex,
    Tile.scalar, bind, pure, Option.bind, decide_eq_true_eq, hpid, ↓reduceIte,
    stepStmtsR_failBody]

/-- Whenever `¬ pid < M`, `execTileLangCta` rejects `mkLogSumExpProgram name M N body` at
CTA `⟨0, [pid]⟩` (returning `.error`), without unfolding any private helpers. -/
private theorem execTileLangCta_mkLogSumExpProgram_oob (name : Lean.Name) (M N pid : Nat)
    (body : List Statement) (s : DistState) (hoob : ¬ pid < M) :
    (execTileLangCta .triv (mkLogSumExpProgram name M N body) ⟨0, [pid]⟩ s).toOption = none := by
  unfold execTileLangCta
  by_cases hacc : (mkLogSumExpProgram name M N body).accepted = Bool.true
  · have hctx : (mkLogSumExpProgram name M N body).kernelContext =
        .ok ⟨[.integer M], [`row], [.integer 128, .integer 1, .integer 1]⟩ := rfl
    have hpre : Params.readPrelude {}
        [.annotate `X (.list [.integer M, .integer N]) (.ident `T.float32),
         .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
         .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer M]), .pos (.ident `T.bfloat16)])] =
        .ok { annotations := [(`X, .list [.integer M, .integer N], .ident `T.float32),
                              (`Consts, .list [.integer 2], .ident `T.float32)],
              created := [(`Y, .list [.integer M], .ident `T.bfloat16)] } := rfl
    rw [hacc, hctx]
    cases hall : (mkLogSumExpProgram name M N body).allocations with
    | error e =>
      simp only [mkLogSumExpProgram, Params.preludeOf, hpre,
        List.drop, List.length, show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
        Bool.and_true, ↓reduceIte, bind, pure, Except.bind, Except.pure,
        show (List.lookup `Y [(`Y, Value.list [Value.integer M], Value.ident `T.bfloat16)]).isSome = Bool.true from rfl]
      rfl
    | ok allocs =>
      simp only [mkLogSumExpProgram, Params.preludeOf, hpre,
        List.drop, List.length, show (Mode.tileLang == Mode.tileLang) = Bool.true from rfl,
        Bool.and_true, ↓reduceIte, bind, pure, Except.bind, Except.pure,
        show (List.lookup `Y [(`Y, Value.list [Value.integer M], Value.ident `T.bfloat16)]).isSome = Bool.true from rfl]
      by_cases hrk : 0 < s.numRanks
      · simp only [hrk, beq_self_eq_true, decide_true, Bool.and_self, ↓reduceIte]
        generalize hp : (List.mapM _ [Parameter.required `X, Parameter.required `Consts] :
            Except String (List (Lean.Name × Expr.Scalar))) = resP
        cases resP with
        | error e => rfl
        | ok params =>
          generalize ho : (List.mapM _ [(`Y, Value.list [Value.integer M], Value.ident `T.bfloat16)] :
              Except String (List (Lean.Name × Expr.Scalar))) = resO
          cases resO with
          | error e => rfl
          | ok outputs =>
            simp only [List.zip, List.zipWith, List.forIn_cons, List.forIn_nil,
              bind, pure, Except.bind, Except.pure, Except.toOption]
            split_ifs with hnd hlt
            · simp [hoob] at hlt
            · rfl
            · rfl
      · simp [hrk, Except.toOption]
  · have hf : (mkLogSumExpProgram name M N body).accepted = Bool.false := by
      cases h : (mkLogSumExpProgram name M N body).accepted
      · rfl
      · exact absurd h hacc
    rw [hf]
    rfl

private theorem projectLogSumExpDist_of_cta {M N : Nat} {p bound : Program} {s : BlockState}
    (hfm : p.fastMath = some Bool.false)
    (hbind : p.bind [(`M, .integer M), (`N, .integer N)] = .ok bound)
    (hcta : ∃ σ', execTileLangCta .triv bound ⟨0, [s.pids 0]⟩ (liftLogSumExpDist s) = .ok σ' ∧
      σ'.cell (addr `Y (s.pids 0)) =
        Expr.storeCell .triv (.global 0) .bf16 .fp32
          (some (logSumExpSpec (fun j : Fin N => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))) ∧
      (∀ a : Addr, a.space = .global 0 → a ≠ addr `Y (s.pids 0) →
        σ'.cell a = (liftLogSumExpDist s).cell a)) :
    ∃ f, (tilelangLogSumExpFrontend M N).run p .triv s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then
          MemCell.real (logSumExpSpec (fun j : Fin N => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))
        else s.mem r o := by
  obtain ⟨σ', hrun, hval, hfr⟩ := hcta
  refine ⟨projectLogSumExpDist s σ', ?_, ?_⟩
  · simp only [tilelangLogSumExpFrontend, hfm, beq_self_eq_true, ↓reduceIte, hbind,
      Except.toOption, Option.bind_some, hrun, Option.map_some]
  · funext r o
    unfold projectLogSumExpDist
    dsimp only
    by_cases h : r = ⟨"y"⟩ ∧ o = s.pids 0
    · rcases h with ⟨rfl, rfl⟩
      simp only [and_self, ↓reduceIte, hval]
      rfl
    · rw [if_neg h]
      by_cases hr : r = ⟨"y"⟩
      · subst hr
        rw [if_pos rfl]
        have hne : addr `Y o ≠ addr `Y (s.pids 0) :=
          addr_ne_of_offset (fun ho => h ⟨rfl, ho⟩)
        rw [hfr _ rfl hne, liftLogSumExpDist_Y]
        rfl
      · rw [if_neg hr]

/-- Non-vacuous `Projection` for the direct AST-driven TileLang `StableLogSumExp` frontend,
covering all three positive K-L.5 quotations (`directLogSumExpKernel`,
`stableLogSumExpKernel`, `guardedLogSumExpKernel`). Adequacy is proved against K-L.5's
`direct_logsumexp_cta`, `stable_logsumexp_cta`, and `guarded_logsumexp_cta` for every
`RoundingModel R` and every `BlockState s`. -/
def tilelangLogSumExpProjection (M N : Nat) (hN : 0 < N) (hM31 : M ≤ 2 ^ 31) (hN31 : N < 2 ^ 31) :
    Projection (tilelangLogSumExpFrontend M N) where
  lower p :=
    open Classical in
    if p = directLogSumExpKernel ∨ p = stableLogSumExpKernel ∨ p = guardedLogSumExpKernel then
      some (tilelangLogSumExpAlg M N)
    else none
  ports p k h := by
    by_cases hp : p = directLogSumExpKernel ∨ p = stableLogSumExpKernel ∨ p = guardedLogSumExpKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h
      subst h
      exact ⟨rfl, rfl⟩
    · simp [hp] at h
  adequate p k h R s := by
    by_cases hp : p = directLogSumExpKernel ∨ p = stableLogSumExpKernel ∨ p = guardedLogSumExpKernel
    · simp only [hp, ↓reduceIte, Option.some.injEq] at h
      subst h
      by_cases hpid : s.pids 0 < M
      · obtain ⟨fA, hfA, hfA_mem⟩ := tilelangLogSumExpAlg_execR_inBounds R M N s hpid
        let row : Fin M := ⟨s.pids 0, hpid⟩
        let xs : Fin N → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)
        have hfS : ∃ fS, (tilelangLogSumExpFrontend M N).run p .triv s = some fS ∧
            fS.mem = fA.mem := by
          rcases hp with rfl | rfl | rfl
          · obtain ⟨σ', hr, _, hv, hfr⟩ := direct_logsumexp_cta .triv M N hN hM31 hN31 row xs
              (liftLogSumExpDist s) (liftLogSumExpDist_numRanks s)
              (liftLogSumExpDist_X (s.pids 0) N s) (liftLogSumExpDist_c0 s) (liftLogSumExpDist_c1 s)
            obtain ⟨fS, hfS, hfS_mem⟩ := projectLogSumExpDist_of_cta directLogSumExpKernel_fastMath
              (directLogSumExpKernel_bind M N) ⟨σ', hr, hv, hfr⟩
            exact ⟨fS, hfS, hfS_mem.trans hfA_mem.symm⟩
          · obtain ⟨σ', hr, _, hv, hfr⟩ := stable_logsumexp_cta .triv M N hN hM31 hN31 row xs
              (liftLogSumExpDist s) (liftLogSumExpDist_numRanks s)
              (liftLogSumExpDist_X (s.pids 0) N s) (liftLogSumExpDist_c0 s) (liftLogSumExpDist_c1 s)
            obtain ⟨fS, hfS, hfS_mem⟩ := projectLogSumExpDist_of_cta stableLogSumExpKernel_fastMath
              (stableLogSumExpKernel_bind M N) ⟨σ', hr, hv, hfr⟩
            exact ⟨fS, hfS, hfS_mem.trans hfA_mem.symm⟩
          · obtain ⟨σ', hr, _, hv, hfr⟩ := guarded_logsumexp_cta .triv M N hN hM31 hN31 row xs
              (liftLogSumExpDist s) (liftLogSumExpDist_numRanks s)
              (liftLogSumExpDist_X (s.pids 0) N s) (liftLogSumExpDist_c0 s) (liftLogSumExpDist_c1 s)
            obtain ⟨fS, hfS, hfS_mem⟩ := projectLogSumExpDist_of_cta guardedLogSumExpKernel_fastMath
              (guardedLogSumExpKernel_bind M N) ⟨σ', hr, hv, hfr⟩
            exact ⟨fS, hfS, hfS_mem.trans hfA_mem.symm⟩
        obtain ⟨fS, hfS_run, hfS_mem⟩ := hfS
        rw [hfA]
        change Option.map BlockState.mem (some fA) =
          Option.map BlockState.mem ((tilelangLogSumExpFrontend M N).run p .triv s)
        rw [hfS_run, Option.map_some, Option.map_some, hfS_mem]
      · rw [tilelangLogSumExpAlg_execR_oob R M N s hpid]
        change none = Option.map BlockState.mem ((tilelangLogSumExpFrontend M N).run p .triv s)
        rcases hp with rfl | rfl | rfl
        · simp only [tilelangLogSumExpFrontend, directLogSumExpKernel_fastMath, beq_self_eq_true,
            ↓reduceIte, directLogSumExpKernel_bind, directLogSumExpBound]
          change none = Option.map BlockState.mem (Option.map (projectLogSumExpDist s)
            (execTileLangCta .triv (mkLogSumExpProgram `direct_logsumexp M N (directLogSumExpBody N))
              ⟨0, [s.pids 0]⟩ (liftLogSumExpDist s)).toOption)
          rw [execTileLangCta_mkLogSumExpProgram_oob `direct_logsumexp M N (s.pids 0) _ _ hpid]
          rfl
        · simp only [tilelangLogSumExpFrontend, stableLogSumExpKernel_fastMath, beq_self_eq_true,
            ↓reduceIte, stableLogSumExpKernel_bind, stableLogSumExpBound]
          change none = Option.map BlockState.mem (Option.map (projectLogSumExpDist s)
            (execTileLangCta .triv (mkLogSumExpProgram `stable_logsumexp M N (stableLogSumExpBody N))
              ⟨0, [s.pids 0]⟩ (liftLogSumExpDist s)).toOption)
          rw [execTileLangCta_mkLogSumExpProgram_oob `stable_logsumexp M N (s.pids 0) _ _ hpid]
          rfl
        · simp only [tilelangLogSumExpFrontend, guardedLogSumExpKernel_fastMath, beq_self_eq_true,
            ↓reduceIte, guardedLogSumExpKernel_bind, guardedLogSumExpBound]
          change none = Option.map BlockState.mem (Option.map (projectLogSumExpDist s)
            (execTileLangCta .triv (mkLogSumExpProgram `guarded_logsumexp M N (guardedLogSumExpBody N))
              ⟨0, [s.pids 0]⟩ (liftLogSumExpDist s)).toOption)
          rw [execTileLangCta_mkLogSumExpProgram_oob `guarded_logsumexp M N (s.pids 0) _ _ hpid]
          rfl
    · simp [hp] at h

/-! ## Section 2: Triton `StableLogSumExp` Lowering, Execution & Port Lemmas -/

@[simp] private theorem lse_except_ok_bind {α β ε : Type _} (a : α) (f : α → Except ε β) :
    (Except.ok a : Except ε α) >>= f = f a := rfl

theorem triton_directLogSumExp_lower (N : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO N).kernel =
      some (VeriTile.Bench.Examples.StableLogSumExpCorrect.directMathKernel "x" "y" N).toAlgKernel := by
  change (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO N).kernel.toAlgorithm?.toOption = _
  rw [VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO,
      VeriTile.Bench.Examples.StableLogSumExpCorrect.direct_projection]
  rfl

theorem triton_optimizedLogSumExp_lower (N : Nat) :
    tritonProjection.lower (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO N).kernel =
      some (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO N).kernel.toAlgKernel := by
  change (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO N).kernel.toAlgorithm?.toOption = _
  rw [VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO,
      VeriTile.Bench.Examples.StableLogSumExpCorrect.candidate_projection]
  rfl

private theorem triton_directLogSumExp_ports (N : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO N).kernel = [⟨"x"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO N).kernel = [⟨"y"⟩] := by
  have hl := triton_directLogSumExp_lower N
  have hp := tritonProjection.ports _ _ hl
  refine ⟨hp.1.symm.trans ?_, hp.2.symm.trans ?_⟩ <;>
    simp [VeriTile.Bench.Examples.StableLogSumExpCorrect.directMathKernel,
      VeriTile.Bench.Examples.StableLogSumExp.Kernels.direct_log_sum_expKernel,
      ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType,
      Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
      MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
      VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType]

private theorem triton_optimizedLogSumExp_ports (N : Nat) :
    tritonFrontend.inputs (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO N).kernel = [⟨"x"⟩] ∧
    tritonFrontend.outputs (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO N).kernel = [⟨"y"⟩] := by
  have hl := triton_optimizedLogSumExp_lower N
  have hp := tritonProjection.ports _ _ hl
  refine ⟨hp.1.symm.trans ?_, hp.2.symm.trans ?_⟩ <;>
    simp [VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO,
      VeriTile.Bench.Examples.StableLogSumExp.Kernels.guarded_log_sum_expKernel,
      ComputeKernel.eraseDType, ComputeKernel.toAlgKernel, ComputeKernel.toAlgorithm?,
      ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
      ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType,
      Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
      MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
      VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType,
      ComputeDType.eraseDType]

theorem triton_directLogSumExp_execR (N : Nat) (hN : 0 < N) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.StableLogSumExpCorrect.directMathKernel "x" "y" N).toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then
          MemCell.real (logSumExpSpec (fun j : Fin N => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))
        else s.mem r o := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
  rw [execR_triv]
  simp [VeriTile.Bench.Examples.StableLogSumExpCorrect.directMathKernel,
    VeriTile.Bench.Examples.StableLogSumExp.Kernels.direct_log_sum_expKernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType,
    Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComputeDType.eraseDType,
    exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, Tile.uop, NumericDType.add, NumericDType.mul,
    Tile.reduceSumDrop, TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  funext r o
  by_cases h : r = ⟨"y"⟩ ∧ o = s.pids 0
  · rcases h with ⟨rfl, rfl⟩
    simp [BlockState.writeMem_mem, logSumExpSpec]
    rfl
  · simp [BlockState.writeMem_mem, BlockState.setReg_mem, h]

theorem triton_optimizedLogSumExp_execR (N : Nat) (hN : 0 < N) (s : BlockState) :
    ∃ f, execR .triv (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO N).kernel.toAlgKernel s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then
          MemCell.real (logSumExpSpec (fun j : Fin N => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))
        else s.mem r o := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hN.ne'
  let xs : Fin (k + 1) → ℝ := fun j => s.readMem ⟨"x"⟩ (s.pids 0 * (k + 1) + j.val)
  have hs (m : ℝ) : Real.log (∑ i, Real.exp (xs i - m)) + m = logSumExpSpec xs := by
    have h := stable_logSumExp_identity hN xs m
    linarith
  have hp (m : ℝ) : Real.log ((∑ i, Real.exp (xs i - m)) * Real.exp m) = logSumExpSpec xs := by
    have hpos : 0 < ∑ i, Real.exp (xs i - m) := sum_exp_pos hN (fun i => xs i - m)
    rw [Real.log_mul hpos.ne' (Real.exp_ne_zero m), Real.log_exp]
    exact hs m
  rw [execR_triv]
  simp [VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO,
    VeriTile.Bench.Examples.StableLogSumExp.Kernels.guarded_log_sum_expKernel,
    ComputeKernel.eraseDType, ComputeKernel.toAlgorithm?, ComputeKernel.toAlgKernel,
    ComputeKernel.fromKernelBody, ComputeStmt.listToAlgorithm?, ComputeStmt.toAlgorithm?,
    ComputeExpr.toAlgorithm?, ComputeOp.toAlgorithm?, Kernel.eraseDType,
    Stmt.eraseDTypeList, Stmt.eraseDType, Op.eraseDType.eq_def,
    MemAccess.eraseDType.eq_def, MaskOpt.eraseDType.eq_def,
    VeriTile.Triton.eraseDType, NumericDType.eraseDType, ComparableDType.eraseDType,
    ComputeDType.eraseDType,
    exec, stepStmts, stepStmt, evalOp.eq_def,
    Tile.bop, Tile.uop, Tile.cop, NumericDType.add, NumericDType.mul, NumericDType.sub,
    Tile.reduceSumDrop, Tile.reduceMaxDrop,
    TileShape.axisDim, TileShape.eraseAxis, TileShape.insertAxisIndex]
  funext r o
  by_cases h : r = ⟨"y"⟩ ∧ o = s.pids 0
  · rcases h with ⟨rfl, rfl⟩
    simp only [BlockState.writeMem_mem, and_self, ↓reduceIte]
    split
    · simp_all [WithBot.realLog]
      exact congrArg MemCell.real (hp _)
    · simp_all [WithBot.realExp, WithBot.realLog]
      exact congrArg MemCell.real (hs _)
  · simp [BlockState.writeMem_mem, BlockState.setReg_mem, h]

/-! ## Section 3: Headline Cross-Frontend Equivalence Theorems (Pair 8: `StableLogSumExp`) -/

private theorem logSumExp_crossFrontend_of_exec
    {pT : ComputeKernel} {pL : Program} {kT : AlgKernel}
    (M N : Nat) (hN : 0 < N) (hM31 : M ≤ 2 ^ 31) (hN31 : N < 2 ^ 31)
    (s : BlockState) (hpid : s.pids 0 < M)
    (hT_low : tritonProjection.lower pT = some kT)
    (hL_low : (tilelangLogSumExpProjection M N hN hM31 hN31).lower pL = some (tilelangLogSumExpAlg M N))
    (hT_ports : tritonFrontend.inputs pT = [⟨"x"⟩] ∧ tritonFrontend.outputs pT = [⟨"y"⟩])
    (hT_exec : ∃ f, execR .triv kT s = some f ∧
      f.mem = fun r o =>
        if r = ⟨"y"⟩ ∧ o = s.pids 0 then
          MemCell.real (logSumExpSpec (fun j : Fin N => s.readMem ⟨"x"⟩ (s.pids 0 * N + j.val)))
        else s.mem r o) :
    CrossFrontendEquiv tritonProjection (tilelangLogSumExpProjection M N hN hM31 hN31)
      pT pL .triv s := by
  obtain ⟨fT, hfT, hfT_mem⟩ := hT_exec
  obtain ⟨fL, hfL, hfL_mem⟩ := tilelangLogSumExpAlg_execR_inBounds .triv M N s hpid
  have hT_src : ∃ u, tritonFrontend.run pT .triv s = some u := by
    have had := tritonProjection.adequate pT kT hT_low .triv s
    cases hrun : tritonFrontend.run pT .triv s with
    | none => simp [hfT, hrun] at had
    | some u => exact ⟨u, rfl⟩
  have hL_src : ∃ v, (tilelangLogSumExpFrontend M N).run pL .triv s = some v := by
    have had := (tilelangLogSumExpProjection M N hN hM31 hN31).adequate pL _ hL_low .triv s
    cases hrun : (tilelangLogSumExpFrontend M N).run pL .triv s with
    | none => simp [hfL, hrun] at had
    | some v => exact ⟨v, rfl⟩
  refine ⟨kT, tilelangLogSumExpAlg M N, hT_low, hL_low,
    hT_ports.1, hT_ports.2, hT_src, hL_src, ?_⟩
  intro obs
  simp only [ambientOutput, hfT, hfL, Option.some.injEq, exists_eq_left']
  rw [hfT_mem, hfL_mem]

/-- **Pair 8a (`StableLogSumExp` — Direct):** Triton `StableLogSumExpCorrect.directIO N`
is `CrossFrontendEquiv` to TileLang `directLogSumExpKernel` for every in-bounds CTA
`s.pids 0 < M` under exact real arithmetic (`RoundingModel.triv`). -/
theorem directLogSumExp_crossFrontend_equiv (M N : Nat) (hN : 0 < N)
    (hM31 : M ≤ 2 ^ 31) (hN31 : N < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangLogSumExpProjection M N hN hM31 hN31)
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO N).kernel
      directLogSumExpKernel .triv s :=
  logSumExp_crossFrontend_of_exec M N hN hM31 hN31 s hpid
    (triton_directLogSumExp_lower N)
    (by simp [tilelangLogSumExpProjection])
    (triton_directLogSumExp_ports N)
    (triton_directLogSumExp_execR N hN s)

/-- **Pair 8b (`StableLogSumExp` — Stable max-shifted):** Triton
`StableLogSumExpCorrect.directIO N` is `CrossFrontendEquiv` to TileLang
`stableLogSumExpKernel` for every in-bounds CTA `s.pids 0 < M` under `RoundingModel.triv`. -/
theorem stableLogSumExp_crossFrontend_equiv (M N : Nat) (hN : 0 < N)
    (hM31 : M ≤ 2 ^ 31) (hN31 : N < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangLogSumExpProjection M N hN hM31 hN31)
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO N).kernel
      stableLogSumExpKernel .triv s :=
  logSumExp_crossFrontend_of_exec M N hN hM31 hN31 s hpid
    (triton_directLogSumExp_lower N)
    (by simp [tilelangLogSumExpProjection])
    (triton_directLogSumExp_ports N)
    (triton_directLogSumExp_execR N hN s)

/-- **Pair 8c (`StableLogSumExp` — Guarded 3-branch optimization):** Triton
`StableLogSumExpCorrect.optimizedIO N` is `CrossFrontendEquiv` to TileLang
`guardedLogSumExpKernel` across all three branch regimes (`keep`, `simplify`, `fallback`)
for every in-bounds CTA `s.pids 0 < M` under `RoundingModel.triv`. -/
theorem guardedLogSumExp_crossFrontend_equiv (M N : Nat) (hN : 0 < N)
    (hM31 : M ≤ 2 ^ 31) (hN31 : N < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangLogSumExpProjection M N hN hM31 hN31)
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO N).kernel
      guardedLogSumExpKernel .triv s :=
  logSumExp_crossFrontend_of_exec M N hN hM31 hN31 s hpid
    (triton_optimizedLogSumExp_lower N)
    (by simp [tilelangLogSumExpProjection])
    (triton_optimizedLogSumExp_ports N)
    (triton_optimizedLogSumExp_execR N hN s)

/-- **Pair 8d (Cross-variant):** Triton `directIO N` is `CrossFrontendEquiv` to TileLang
`guardedLogSumExpKernel` for every in-bounds CTA `s.pids 0 < M`. -/
theorem direct_vs_guarded_logSumExp_crossFrontend_equiv (M N : Nat) (hN : 0 < N)
    (hM31 : M ≤ 2 ^ 31) (hN31 : N < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangLogSumExpProjection M N hN hM31 hN31)
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.directIO N).kernel
      guardedLogSumExpKernel .triv s :=
  logSumExp_crossFrontend_of_exec M N hN hM31 hN31 s hpid
    (triton_directLogSumExp_lower N)
    (by simp [tilelangLogSumExpProjection])
    (triton_directLogSumExp_ports N)
    (triton_directLogSumExp_execR N hN s)

/-- **Pair 8e (Cross-variant):** Triton `optimizedIO N` is `CrossFrontendEquiv` to TileLang
`stableLogSumExpKernel` for every in-bounds CTA `s.pids 0 < M`. -/
theorem optimized_vs_stable_logSumExp_crossFrontend_equiv (M N : Nat) (hN : 0 < N)
    (hM31 : M ≤ 2 ^ 31) (hN31 : N < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangLogSumExpProjection M N hN hM31 hN31)
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO N).kernel
      stableLogSumExpKernel .triv s :=
  logSumExp_crossFrontend_of_exec M N hN hM31 hN31 s hpid
    (triton_optimizedLogSumExp_lower N)
    (by simp [tilelangLogSumExpProjection])
    (triton_optimizedLogSumExp_ports N)
    (triton_optimizedLogSumExp_execR N hN s)

/-- **Pair 8f (Cross-variant):** Triton `optimizedIO N` is `CrossFrontendEquiv` to TileLang
`directLogSumExpKernel` for every in-bounds CTA `s.pids 0 < M`. -/
theorem optimized_vs_direct_logSumExp_crossFrontend_equiv (M N : Nat) (hN : 0 < N)
    (hM31 : M ≤ 2 ^ 31) (hN31 : N < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangLogSumExpProjection M N hN hM31 hN31)
      (VeriTile.Bench.Examples.StableLogSumExpCorrect.optimizedIO N).kernel
      directLogSumExpKernel .triv s :=
  logSumExp_crossFrontend_of_exec M N hN hM31 hN31 s hpid
    (triton_optimizedLogSumExp_lower N)
    (by simp [tilelangLogSumExpProjection])
    (triton_optimizedLogSumExp_ports N)
    (triton_optimizedLogSumExp_execR N hN s)

/-! ## Section 4: Axiom and Trust-Assumption Audits -/

#axiomsClean directLogSumExp_crossFrontend_equiv
#axiomsClean stableLogSumExp_crossFrontend_equiv
#axiomsClean guardedLogSumExp_crossFrontend_equiv
#axiomsClean direct_vs_guarded_logSumExp_crossFrontend_equiv
#axiomsClean optimized_vs_stable_logSumExp_crossFrontend_equiv
#axiomsClean optimized_vs_direct_logSumExp_crossFrontend_equiv

/--
info: Trust assumptions used by directLogSumExp_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions directLogSumExp_crossFrontend_equiv

/--
info: Trust assumptions used by stableLogSumExp_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions stableLogSumExp_crossFrontend_equiv

/--
info: Trust assumptions used by guardedLogSumExp_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions guardedLogSumExp_crossFrontend_equiv

/--
info: Trust assumptions used by direct_vs_guarded_logSumExp_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions direct_vs_guarded_logSumExp_crossFrontend_equiv

/--
info: Trust assumptions used by optimized_vs_stable_logSumExp_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions optimized_vs_stable_logSumExp_crossFrontend_equiv

/--
info: Trust assumptions used by optimized_vs_direct_logSumExp_crossFrontend_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions optimized_vs_direct_logSumExp_crossFrontend_equiv

end
end VeriTile.Bench.Equiv.Examples.LogSumExp
