import VeriTile.TileLang
import bench.nanogpt.adamw.tilelang.Kernels

/-! #2782 (owner decision (a)): the AdamW quotations of `Kernels.lean` with the square root
written `T.sqrt(v1 / Cfg[5])` instead of `(v1 / Cfg[5]) ** 0.5`, which pinned TileLang rejects on
a TIR operand. They match `bench/nanogpt/adamw/tilelang/kernels_sqrt.py`. Everything else is as in
`Kernels.lean`, whose definitions and theorems are kept unchanged; the names here live in
namespace `Sqrt`. -/
namespace VeriTile.Bench.NanoGPT.AdamW.TileLang.Sqrt
open VeriTile.TileLang

def adamwKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def adamw_step(P_in, G, M, V, Cfg, N): {
    P_in: T.Tensor([N], T.float32);
    G: T.Tensor([N], T.float32);
    M: T.Tensor([N], T.float32);
    V: T.Tensor([N], T.float32);
    Cfg: T.Tensor([7], T.float32);
    P = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      p = P_in[i];
      g = G[i];
      m = M[i];
      v = V[i];
      m1 = Cfg[2] * m + (1.0 - Cfg[2]) * g;
      v1 = Cfg[3] * v + (1.0 - Cfg[3]) * (g * g);
      p1 = p * (1.0 - Cfg[0] * Cfg[1]) - Cfg[0] * (m1 / Cfg[4]) / (T.sqrt(v1 / Cfg[5]) + Cfg[6]);
      P[i] = p1;
      M[i] = m1;
      V[i] = v1
    };
    return P
  }
}

def coupledL2Kernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def adamw_coupled_l2_step(P_in, G, M, V, Cfg, N): {
    P_in: T.Tensor([N], T.float32);
    G: T.Tensor([N], T.float32);
    M: T.Tensor([N], T.float32);
    V: T.Tensor([N], T.float32);
    Cfg: T.Tensor([7], T.float32);
    P = T.empty([N], T.float32);
    with T.Kernel(N, threads=1) as i: {
      p = P_in[i];
      g_eff = G[i] + Cfg[1] * p;
      m = M[i];
      v = V[i];
      m1 = Cfg[2] * m + (1.0 - Cfg[2]) * g_eff;
      v1 = Cfg[3] * v + (1.0 - Cfg[3]) * (g_eff * g_eff);
      p1 = p - Cfg[0] * (m1 / Cfg[4]) / (T.sqrt(v1 / Cfg[5]) + Cfg[6]);
      P[i] = p1;
      M[i] = m1;
      V[i] = v1
    };
    return P
  }
}

def cfgAt (k : Nat) : Value := .index `Cfg [.atIndex (.integer k)]

def gEffExpr : Value :=
  .binary .add (.index `G [.atIndex (.ident `i)]) (.binary .mul (cfgAt 1) (.ident `p))

def m1Expr (gradVar : Lean.Name) : Value :=
  .binary .add
    (.binary .mul (cfgAt 2) (.ident `m))
    (.binary .mul (.binary .sub (.decimal "1.0") (cfgAt 2)) (.ident gradVar))

def v1Expr (gradVar : Lean.Name) : Value :=
  .binary .add
    (.binary .mul (cfgAt 3) (.ident `v))
    (.binary .mul (.binary .sub (.decimal "1.0") (cfgAt 3))
      (.binary .mul (.ident gradVar) (.ident gradVar)))

def stepTermExpr : Value :=
  .binary .div
    (.binary .mul (cfgAt 0) (.binary .div (.ident `m1) (cfgAt 4)))
    (.binary .add
      (.call `T.sqrt [.pos (.binary .div (.ident `v1) (cfgAt 5))])
      (cfgAt 6))

def adamwP1Expr : Value :=
  .binary .sub
    (.binary .mul (.ident `p) (.binary .sub (.decimal "1.0") (.binary .mul (cfgAt 0) (cfgAt 1))))
    stepTermExpr

def coupledL2P1Expr : Value :=
  .binary .sub (.ident `p) stepTermExpr

def adamwBody : List Statement :=
  [.assign (.variable `p) (.index `P_in [.atIndex (.ident `i)]),
   .assign (.variable `g) (.index `G [.atIndex (.ident `i)]),
   .assign (.variable `m) (.index `M [.atIndex (.ident `i)]),
   .assign (.variable `v) (.index `V [.atIndex (.ident `i)]),
   .assign (.variable `m1) (m1Expr `g),
   .assign (.variable `v1) (v1Expr `g),
   .assign (.variable `p1) adamwP1Expr,
   .assign (.index `P [.atIndex (.ident `i)]) (.ident `p1),
   .assign (.index `M [.atIndex (.ident `i)]) (.ident `m1),
   .assign (.index `V [.atIndex (.ident `i)]) (.ident `v1)]

def coupledL2Body : List Statement :=
  [.assign (.variable `p) (.index `P_in [.atIndex (.ident `i)]),
   .assign (.variable `g_eff) gEffExpr,
   .assign (.variable `m) (.index `M [.atIndex (.ident `i)]),
   .assign (.variable `v) (.index `V [.atIndex (.ident `i)]),
   .assign (.variable `m1) (m1Expr `g_eff),
   .assign (.variable `v1) (v1Expr `g_eff),
   .assign (.variable `p1) coupledL2P1Expr,
   .assign (.index `P [.atIndex (.ident `i)]) (.ident `p1),
   .assign (.index `M [.atIndex (.ident `i)]) (.ident `m1),
   .assign (.index `V [.atIndex (.ident `i)]) (.ident `v1)]

def adamwBound (n : Nat) : Program :=
  { adamwKernel with
    definition := .direct {
      name := `adamw_step
      params := [.required `P_in, .required `G, .required `M, .required `V, .required `Cfg]
      body := [
        .annotate `P_in (.list [.integer n]) (.ident `T.float32),
        .annotate `G (.list [.integer n]) (.ident `T.float32),
        .annotate `M (.list [.integer n]) (.ident `T.float32),
        .annotate `V (.list [.integer n]) (.ident `T.float32),
        .annotate `Cfg (.list [.integer 7]) (.ident `T.float32),
        .assign (.variable `P) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] adamwBody,
        .ret (.ident `P)
      ]
    } }

def coupledL2Bound (n : Nat) : Program :=
  { coupledL2Kernel with
    definition := .direct {
      name := `adamw_coupled_l2_step
      params := [.required `P_in, .required `G, .required `M, .required `V, .required `Cfg]
      body := [
        .annotate `P_in (.list [.integer n]) (.ident `T.float32),
        .annotate `G (.list [.integer n]) (.ident `T.float32),
        .annotate `M (.list [.integer n]) (.ident `T.float32),
        .annotate `V (.list [.integer n]) (.ident `T.float32),
        .annotate `Cfg (.list [.integer 7]) (.ident `T.float32),
        .assign (.variable `P) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] coupledL2Body,
        .ret (.ident `P)
      ]
    } }

/-- Specializing `N := n` in `adamwKernel` via `Program.bind` produces `adamwBound n`. -/
theorem adamwKernel_bind (n : Nat) :
    adamwKernel.bind [(`N, .integer n)] = .ok (adamwBound n) := rfl

/-- Specializing `N := n` in `coupledL2Kernel` via `Program.bind` produces `coupledL2Bound n`. -/
theorem coupledL2Kernel_bind (n : Nat) :
    coupledL2Kernel.bind [(`N, .integer n)] = .ok (coupledL2Bound n) := rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem adamwBound_tma (n : Nat) : (adamwBound n).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [adamwBound, adamwBody, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem coupledL2Bound_tma (n : Nat) : (coupledL2Bound n).tmaSourcesAccepted = true := by
  unfold Program.tmaSourcesAccepted checkProcedure
  simp [coupledL2Bound, coupledL2Body, hasCopy]

open private Context.prelude callAllowed from VeriTile.TileLang.DSL.Accepted in
private theorem callAllowed_empty (n : Nat) :
    callAllowed .tileLang Context.prelude [] `T.empty
      [.pos (.list [.integer n]), .pos (.ident `T.float32)] = true := rfl

open private fits from VeriTile.TileLang.DSL.Accepted in
private theorem fits_grid1 (n : Nat) :
    fits [.pos (.integer n), .keyword `threads (.integer 1)] 1 [`threads] = true := rfl

set_option maxRecDepth 16384 in
open private directOK launchOK staticOK valueOK argOK stmtCallsEmpty callsEmpty
    argCallsEmpty from VeriTile.TileLang.DSL.Accepted in
private theorem adamwBound_directOK (n : Nat) :
    directOK .tileLang [] (match (adamwBound n).definition with
      | .direct f => f
      | _ => ⟨`x, [], []⟩) = true := by
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] adamwBody) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  simp only [adamwBound, directOK, staticOK, valueOK, argOK, callAllowed_empty,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all,
    List.any, List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map,
    List.flatten, List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.false_or,
    Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `P_in = true from rfl,
    show sourceIdentifier `G = true from rfl,
    show sourceIdentifier `M = true from rfl,
    show sourceIdentifier `V = true from rfl,
    show sourceIdentifier `Cfg = true from rfl,
    show sourceIdentifier `P = true from rfl,
    show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

set_option maxRecDepth 16384 in
open private directOK launchOK staticOK valueOK argOK stmtCallsEmpty callsEmpty
    argCallsEmpty from VeriTile.TileLang.DSL.Accepted in
private theorem coupledL2Bound_directOK (n : Nat) :
    directOK .tileLang [] (match (coupledL2Bound n).definition with
      | .direct f => f
      | _ => ⟨`x, [], []⟩) = true := by
  have h1 : launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 1)] [`i] coupledL2Body) = true := by
    simp only [launchOK, valueOK, argOK, List.all, Bool.and_true, List.length_singleton, fits_grid1,
      Bool.or_true]
    with_unfolding_all rfl
  simp only [coupledL2Bound, directOK, staticOK, valueOK, argOK, callAllowed_empty,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, List.takeWhile, List.length, List.drop, List.all,
    List.any, List.attach, List.attachWith, List.pmap, List.filterMap, List.flatMap, List.map,
    List.flatten, List.mapM, assignedNames, Bool.and_true, Bool.true_and, Bool.false_or,
    Bool.or_false, Bool.not_false, Id.run, Pure.pure,
    show sourceIdentifier `P_in = true from rfl,
    show sourceIdentifier `G = true from rfl,
    show sourceIdentifier `M = true from rfl,
    show sourceIdentifier `V = true from rfl,
    show sourceIdentifier `Cfg = true from rfl,
    show sourceIdentifier `P = true from rfl,
    show sourceValueName `T.float32 = true from rfl, h1]
  with_unfolding_all rfl

open private optionsOK parametersOK from VeriTile.TileLang.DSL.Accepted in
/-- Every specialized instance `adamwBound n` stays inside the admitted TileLang subset. -/
theorem adamwBound_accepted (n : Nat) : (adamwBound n).accepted = true := by
  have htma := adamwBound_tma n
  have hnc : (adamwBound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdir := adamwBound_directOK n
  unfold Program.accepted
  rw [htma, hnc]
  simpa [adamwBound, adamwKernel, optionsOK, parametersOK, sourceIdentifier, Id.run] using hdir

open private optionsOK parametersOK from VeriTile.TileLang.DSL.Accepted in
/-- Every specialized instance `coupledL2Bound n` stays inside the admitted TileLang subset. -/
theorem coupledL2Bound_accepted (n : Nat) : (coupledL2Bound n).accepted = true := by
  have htma := coupledL2Bound_tma n
  have hnc : (coupledL2Bound n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hdir := coupledL2Bound_directOK n
  unfold Program.accepted
  rw [htma, hnc]
  simpa [coupledL2Bound, coupledL2Kernel, optionsOK, parametersOK, sourceIdentifier, Id.run] using hdir

theorem adamwBound_fastMath (n : Nat) : (adamwBound n).fastMath = some false := rfl
theorem coupledL2Bound_fastMath (n : Nat) : (coupledL2Bound n).fastMath = some false := rfl

def statements (p : Program) : List Statement :=
  match p.definition with
  | .direct f => f.body.findSome? (fun | .kernel _ _ b => some b | _ => none) |>.getD []
  | _ => []

#guard adamwKernel.accepted
#guard coupledL2Kernel.accepted
#guard adamwKernel.fastMath == some false
#guard coupledL2Kernel.fastMath == some false
#guard statements adamwKernel == adamwBody
#guard statements coupledL2Kernel == coupledL2Body

/-! ### The `**` refusal (#2782, DL-99): the originals are refused, the restatements pass. -/

theorem original_adamwKernel_powRefused :
    VeriTile.Bench.NanoGPT.AdamW.TileLang.adamwKernel.powRefusal? = some powRefusal := by decide +kernel
theorem original_coupledL2Kernel_powRefused :
    VeriTile.Bench.NanoGPT.AdamW.TileLang.coupledL2Kernel.powRefusal? = some powRefusal := by
  decide +kernel
theorem adamwKernel_powFree : adamwKernel.powRefusal? = none := by decide +kernel
theorem coupledL2Kernel_powFree : coupledL2Kernel.powRefusal? = none := by decide +kernel
#guard (adamwBound 37).powRefusal?.isNone && (coupledL2Bound 37).powRefusal?.isNone

end VeriTile.Bench.NanoGPT.AdamW.TileLang.Sqrt
