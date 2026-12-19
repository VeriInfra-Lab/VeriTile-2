import VeriTile.TileLang
import VeriTile.TileLang.DSL.Params

/-! Native `tilelang { }` quotations of the five nanoGPT LayerNorm kernels in
`kernels.py` (K-N.5, #202):
1. `forwardBiasTemplate` (`layernorm_forward_bias`): forward with affine weight + bias,
   saving per-row `Mean` and `Rstd`.
2. `forwardNoBiasTemplate` (`layernorm_forward_nobias`): forward with affine weight only
   (no bias buffer), saving per-row `Mean` and `Rstd`.
3. `backwardXTemplate` (`layernorm_backward_x`): input gradient `DX` using saved `Mean`/`Rstd`.
4. `backwardAffineBiasTemplate` (`layernorm_backward_affine_bias`): parameter gradients `DW`, `DB`.
5. `backwardAffineNoBiasTemplate` (`layernorm_backward_affine_nobias`): weight gradient `DW` only.

Each template binds `(M, N)` structurally via `Program.bind` (reducing definitionally to
the corresponding explicit `Program`), stays in the admitted TileLang subset
(`Program.accepted = true`), and disables fast math (`Program.fastMath = some false`). -/
namespace VeriTile.Bench.NanoGPT.LayerNorm.Tile

open Lean VeriTile.TileLang

/-! ## Verbatim `tilelang { }` quotations matching `kernels.py` -/

def forwardBiasTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def layernorm_forward_bias(X, W, B, Mean, Rstd, M, N): {
    X: T.Tensor([M, N], T.float32);
    W: T.Tensor([N], T.float32);
    B: T.Tensor([N], T.float32);
    Mean: T.Tensor([M], T.float32);
    Rstd: T.Tensor([M], T.float32);
    Y = T.empty([M, N], T.float32);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      diff_sq = T.alloc_fragment([N], T.float32);
      sum_x = T.alloc_fragment([1], T.float32);
      sum_sq = T.alloc_fragment([1], T.float32);
      T.copy(X[row, :], x_frag);
      T.reduce_sum(x_frag, sum_x, dim=0, clear=True);
      mu = sum_x[0] / N;
      Mean[row] = mu;
      for j in T.Parallel(N): {
        diff_sq[j] = (x_frag[j] - mu) * (x_frag[j] - mu)
      };
      T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True);
      var = sum_sq[0] / N;
      rstd = 1.0 / ((var + 1.0e-5) ** 0.5);
      Rstd[row] = rstd;
      for j in T.Parallel(N): {
        Y[row, j] = (x_frag[j] - mu) * rstd * W[j] + B[j]
      }
    };
    return Y
  }
}

def forwardNoBiasTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def layernorm_forward_nobias(X, W, Mean, Rstd, M, N): {
    X: T.Tensor([M, N], T.float32);
    W: T.Tensor([N], T.float32);
    Mean: T.Tensor([M], T.float32);
    Rstd: T.Tensor([M], T.float32);
    Y = T.empty([M, N], T.float32);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      diff_sq = T.alloc_fragment([N], T.float32);
      sum_x = T.alloc_fragment([1], T.float32);
      sum_sq = T.alloc_fragment([1], T.float32);
      T.copy(X[row, :], x_frag);
      T.reduce_sum(x_frag, sum_x, dim=0, clear=True);
      mu = sum_x[0] / N;
      Mean[row] = mu;
      for j in T.Parallel(N): {
        diff_sq[j] = (x_frag[j] - mu) * (x_frag[j] - mu)
      };
      T.reduce_sum(diff_sq, sum_sq, dim=0, clear=True);
      var = sum_sq[0] / N;
      rstd = 1.0 / ((var + 1.0e-5) ** 0.5);
      Rstd[row] = rstd;
      for j in T.Parallel(N): {
        Y[row, j] = (x_frag[j] - mu) * rstd * W[j]
      }
    };
    return Y
  }
}

def backwardXTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def layernorm_backward_x(DY, X, W, Mean, Rstd, M, N): {
    DY: T.Tensor([M, N], T.float32);
    X: T.Tensor([M, N], T.float32);
    W: T.Tensor([N], T.float32);
    Mean: T.Tensor([M], T.float32);
    Rstd: T.Tensor([M], T.float32);
    DX = T.empty([M, N], T.float32);
    with T.Kernel(M, threads=128) as row: {
      x_frag = T.alloc_fragment([N], T.float32);
      dy_frag = T.alloc_fragment([N], T.float32);
      g_frag = T.alloc_fragment([N], T.float32);
      z_frag = T.alloc_fragment([N], T.float32);
      gz_frag = T.alloc_fragment([N], T.float32);
      sum_g = T.alloc_fragment([1], T.float32);
      sum_gz = T.alloc_fragment([1], T.float32);
      T.copy(X[row, :], x_frag);
      T.copy(DY[row, :], dy_frag);
      mu = Mean[row];
      rstd = Rstd[row];
      for j in T.Parallel(N): {
        z_frag[j] = (x_frag[j] - mu) * rstd;
        g_frag[j] = dy_frag[j] * W[j];
        gz_frag[j] = g_frag[j] * z_frag[j]
      };
      T.reduce_sum(g_frag, sum_g, dim=0, clear=True);
      T.reduce_sum(gz_frag, sum_gz, dim=0, clear=True);
      mean_g = sum_g[0] / N;
      mean_gz = sum_gz[0] / N;
      for j in T.Parallel(N): {
        DX[row, j] = (g_frag[j] - mean_g - z_frag[j] * mean_gz) * rstd
      }
    };
    return DX
  }
}

def backwardAffineBiasTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def layernorm_backward_affine_bias(DY, X, Mean, Rstd, DB, M, N): {
    DY: T.Tensor([M, N], T.float32);
    X: T.Tensor([M, N], T.float32);
    Mean: T.Tensor([M], T.float32);
    Rstd: T.Tensor([M], T.float32);
    DB: T.Tensor([N], T.float32);
    DW = T.empty([N], T.float32);
    with T.Kernel(N, threads=128) as col: {
      dw_terms = T.alloc_fragment([M], T.float32);
      db_terms = T.alloc_fragment([M], T.float32);
      sum_dw = T.alloc_fragment([1], T.float32);
      sum_db = T.alloc_fragment([1], T.float32);
      for r in T.Parallel(M): {
        dw_terms[r] = DY[r, col] * ((X[r, col] - Mean[r]) * Rstd[r]);
        db_terms[r] = DY[r, col]
      };
      T.reduce_sum(dw_terms, sum_dw, dim=0, clear=True);
      T.reduce_sum(db_terms, sum_db, dim=0, clear=True);
      DW[col] = sum_dw[0];
      DB[col] = sum_db[0]
    };
    return DW
  }
}

def backwardAffineNoBiasTemplate : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def layernorm_backward_affine_nobias(DY, X, Mean, Rstd, M, N): {
    DY: T.Tensor([M, N], T.float32);
    X: T.Tensor([M, N], T.float32);
    Mean: T.Tensor([M], T.float32);
    Rstd: T.Tensor([M], T.float32);
    DW = T.empty([N], T.float32);
    with T.Kernel(N, threads=128) as col: {
      dw_terms = T.alloc_fragment([M], T.float32);
      sum_dw = T.alloc_fragment([1], T.float32);
      for r in T.Parallel(M): {
        dw_terms[r] = DY[r, col] * ((X[r, col] - Mean[r]) * Rstd[r])
      };
      T.reduce_sum(dw_terms, sum_dw, dim=0, clear=True);
      DW[col] = sum_dw[0]
    };
    return DW
  }
}

/-! ## Structural specialization at symbolic `(m, n : Nat)` -/

def forwardBiasAt (m n : Nat) : Except String Program :=
  forwardBiasTemplate.bind [(`M, .integer m), (`N, .integer n)]

def forwardNoBiasAt (m n : Nat) : Except String Program :=
  forwardNoBiasTemplate.bind [(`M, .integer m), (`N, .integer n)]

def backwardXAt (m n : Nat) : Except String Program :=
  backwardXTemplate.bind [(`M, .integer m), (`N, .integer n)]

def backwardAffineBiasAt (m n : Nat) : Except String Program :=
  backwardAffineBiasTemplate.bind [(`M, .integer m), (`N, .integer n)]

def backwardAffineNoBiasAt (m n : Nat) : Except String Program :=
  backwardAffineNoBiasTemplate.bind [(`M, .integer m), (`N, .integer n)]

/-- Device statements shared by the forward kernels (parameterized by `hasBias`). -/
def forwardBody (n : Nat) (hasBias : Bool) : List Statement :=
  let yRhs : Value :=
    let scaled := .binary .mul (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd))
      (.index `W [.atIndex (.ident `j)])
    if hasBias then .binary .add scaled (.index `B [.atIndex (.ident `j)]) else scaled
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `diff_sq) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_x) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_sq) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]), .pos (.ident `x_frag)],
    .invoke `T.reduce_sum [.pos (.ident `x_frag), .pos (.ident `sum_x), .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `mu) (.binary .div (.index `sum_x [.atIndex (.integer 0)]) (.integer n)),
    .assign (.index `Mean [.atIndex (.ident `row)]) (.ident `mu),
    .loop [`j] `T.Parallel [.pos (.integer n)]
      [.assign (.index `diff_sq [.atIndex (.ident `j)])
        (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu))
                      (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)))],
    .invoke `T.reduce_sum [.pos (.ident `diff_sq), .pos (.ident `sum_sq), .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `var) (.binary .div (.index `sum_sq [.atIndex (.integer 0)]) (.integer n)),
    .assign (.variable `rstd) (.binary .div (.decimal "1.0") (.binary .pow (.binary .add (.ident `var) (.decimal "1.0e-5")) (.decimal "0.5"))),
    .assign (.index `Rstd [.atIndex (.ident `row)]) (.ident `rstd),
    .loop [`j] `T.Parallel [.pos (.integer n)]
      [.assign (.index `Y [.atIndex (.ident `row), .atIndex (.ident `j)]) yRhs] ]

/-- Explicit bound forward `Program` for `hasBias = true` (`layernorm_forward_bias`) or
`hasBias = false` (`layernorm_forward_nobias`). -/
def forwardKernel (m n : Nat) (hasBias : Bool) : Program :=
  if hasBias then
    { forwardBiasTemplate with
      definition := .direct ⟨`layernorm_forward_bias,
        [.required `X, .required `W, .required `B, .required `Mean, .required `Rstd], [
        .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
        .annotate `W (.list [.integer n]) (.ident `T.float32),
        .annotate `B (.list [.integer n]) (.ident `T.float32),
        .annotate `Mean (.list [.integer m]) (.ident `T.float32),
        .annotate `Rstd (.list [.integer m]) (.ident `T.float32),
        .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (forwardBody n true),
        .ret (.ident `Y)
      ]⟩ }
  else
    { forwardNoBiasTemplate with
      definition := .direct ⟨`layernorm_forward_nobias,
        [.required `X, .required `W, .required `Mean, .required `Rstd], [
        .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
        .annotate `W (.list [.integer n]) (.ident `T.float32),
        .annotate `Mean (.list [.integer m]) (.ident `T.float32),
        .annotate `Rstd (.list [.integer m]) (.ident `T.float32),
        .assign (.variable `Y) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (forwardBody n false),
        .ret (.ident `Y)
      ]⟩ }

/-- Device statements of `layernorm_backward_x`. -/
def backwardXBody (n : Nat) : List Statement :=
  [ .assign (.variable `x_frag) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `dy_frag) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `g_frag) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `z_frag) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `gz_frag) (.call `T.alloc_fragment [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_g) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .assign (.variable `sum_gz) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
    .invoke `T.copy [.pos (.index `X [.atIndex (.ident `row), .slice none none]), .pos (.ident `x_frag)],
    .invoke `T.copy [.pos (.index `DY [.atIndex (.ident `row), .slice none none]), .pos (.ident `dy_frag)],
    .assign (.variable `mu) (.index `Mean [.atIndex (.ident `row)]),
    .assign (.variable `rstd) (.index `Rstd [.atIndex (.ident `row)]),
    .loop [`j] `T.Parallel [.pos (.integer n)]
      [ .assign (.index `z_frag [.atIndex (.ident `j)])
          (.binary .mul (.binary .sub (.index `x_frag [.atIndex (.ident `j)]) (.ident `mu)) (.ident `rstd)),
        .assign (.index `g_frag [.atIndex (.ident `j)])
          (.binary .mul (.index `dy_frag [.atIndex (.ident `j)]) (.index `W [.atIndex (.ident `j)])),
        .assign (.index `gz_frag [.atIndex (.ident `j)])
          (.binary .mul (.index `g_frag [.atIndex (.ident `j)]) (.index `z_frag [.atIndex (.ident `j)])) ],
    .invoke `T.reduce_sum [.pos (.ident `g_frag), .pos (.ident `sum_g), .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .invoke `T.reduce_sum [.pos (.ident `gz_frag), .pos (.ident `sum_gz), .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
    .assign (.variable `mean_g) (.binary .div (.index `sum_g [.atIndex (.integer 0)]) (.integer n)),
    .assign (.variable `mean_gz) (.binary .div (.index `sum_gz [.atIndex (.integer 0)]) (.integer n)),
    .loop [`j] `T.Parallel [.pos (.integer n)]
      [ .assign (.index `DX [.atIndex (.ident `row), .atIndex (.ident `j)])
          (.binary .mul
            (.binary .sub
              (.binary .sub (.index `g_frag [.atIndex (.ident `j)]) (.ident `mean_g))
              (.binary .mul (.index `z_frag [.atIndex (.ident `j)]) (.ident `mean_gz)))
            (.ident `rstd)) ] ]

/-- Explicit bound `Program` for `layernorm_backward_x`. -/
def backwardXKernel (m n : Nat) : Program :=
  { backwardXTemplate with
    definition := .direct ⟨`layernorm_backward_x,
      [.required `DY, .required `X, .required `W, .required `Mean, .required `Rstd], [
        .annotate `DY (.list [.integer m, .integer n]) (.ident `T.float32),
        .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
        .annotate `W (.list [.integer n]) (.ident `T.float32),
        .annotate `Mean (.list [.integer m]) (.ident `T.float32),
        .annotate `Rstd (.list [.integer m]) (.ident `T.float32),
        .assign (.variable `DX) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (backwardXBody n),
        .ret (.ident `DX)
      ]⟩ }

/-- Device statements of `layernorm_backward_affine_bias` (`hasBias = true`) and
`layernorm_backward_affine_nobias` (`hasBias = false`). -/
def backwardAffineBody (m : Nat) (hasBias : Bool) : List Statement :=
  let dwStmt : Statement :=
    .assign (.index `dw_terms [.atIndex (.ident `r)])
      (.binary .mul (.index `DY [.atIndex (.ident `r), .atIndex (.ident `col)])
        (.binary .mul
          (.binary .sub (.index `X [.atIndex (.ident `r), .atIndex (.ident `col)]) (.index `Mean [.atIndex (.ident `r)]))
          (.index `Rstd [.atIndex (.ident `r)])))
  if hasBias then
    [ .assign (.variable `dw_terms) (.call `T.alloc_fragment [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
      .assign (.variable `db_terms) (.call `T.alloc_fragment [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
      .assign (.variable `sum_dw) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
      .assign (.variable `sum_db) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
      .loop [`r] `T.Parallel [.pos (.integer m)]
        [dwStmt, .assign (.index `db_terms [.atIndex (.ident `r)]) (.index `DY [.atIndex (.ident `r), .atIndex (.ident `col)])],
      .invoke `T.reduce_sum [.pos (.ident `dw_terms), .pos (.ident `sum_dw), .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
      .invoke `T.reduce_sum [.pos (.ident `db_terms), .pos (.ident `sum_db), .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
      .assign (.index `DW [.atIndex (.ident `col)]) (.index `sum_dw [.atIndex (.integer 0)]),
      .assign (.index `DB [.atIndex (.ident `col)]) (.index `sum_db [.atIndex (.integer 0)]) ]
  else
    [ .assign (.variable `dw_terms) (.call `T.alloc_fragment [.pos (.list [.integer m]), .pos (.ident `T.float32)]),
      .assign (.variable `sum_dw) (.call `T.alloc_fragment [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
      .loop [`r] `T.Parallel [.pos (.integer m)] [dwStmt],
      .invoke `T.reduce_sum [.pos (.ident `dw_terms), .pos (.ident `sum_dw), .keyword `dim (.integer 0), .keyword `clear (.boolean true)],
      .assign (.index `DW [.atIndex (.ident `col)]) (.index `sum_dw [.atIndex (.integer 0)]) ]

/-- Explicit bound `Program` for `layernorm_backward_affine_bias` / `_nobias`. -/
def backwardAffineKernel (m n : Nat) (hasBias : Bool) : Program :=
  if hasBias then
    { backwardAffineBiasTemplate with
      definition := .direct ⟨`layernorm_backward_affine_bias,
        [.required `DY, .required `X, .required `Mean, .required `Rstd, .required `DB], [
          .annotate `DY (.list [.integer m, .integer n]) (.ident `T.float32),
          .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
          .annotate `Mean (.list [.integer m]) (.ident `T.float32),
          .annotate `Rstd (.list [.integer m]) (.ident `T.float32),
          .annotate `DB (.list [.integer n]) (.ident `T.float32),
          .assign (.variable `DW) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
          .kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`col] (backwardAffineBody m true),
          .ret (.ident `DW)
        ]⟩ }
  else
    { backwardAffineNoBiasTemplate with
      definition := .direct ⟨`layernorm_backward_affine_nobias,
        [.required `DY, .required `X, .required `Mean, .required `Rstd], [
          .annotate `DY (.list [.integer m, .integer n]) (.ident `T.float32),
          .annotate `X (.list [.integer m, .integer n]) (.ident `T.float32),
          .annotate `Mean (.list [.integer m]) (.ident `T.float32),
          .annotate `Rstd (.list [.integer m]) (.ident `T.float32),
          .assign (.variable `DW) (.call `T.empty [.pos (.list [.integer n]), .pos (.ident `T.float32)]),
          .kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`col] (backwardAffineBody m false),
          .ret (.ident `DW)
        ]⟩ }

/-! ## Definitional structural-binding theorems -/

theorem forwardBiasAt_eq (m n : Nat) :
    forwardBiasAt m n = .ok (forwardKernel m n true) := rfl

theorem forwardNoBiasAt_eq (m n : Nat) :
    forwardNoBiasAt m n = .ok (forwardKernel m n false) := rfl

theorem backwardXAt_eq (m n : Nat) :
    backwardXAt m n = .ok (backwardXKernel m n) := rfl

theorem backwardAffineBiasAt_eq (m n : Nat) :
    backwardAffineBiasAt m n = .ok (backwardAffineKernel m n true) := rfl

theorem backwardAffineNoBiasAt_eq (m n : Nat) :
    backwardAffineNoBiasAt m n = .ok (backwardAffineKernel m n false) := rfl

/-! ## Parametric `fastMath = some false` and `accepted = true` proofs -/

theorem forwardKernel_fastMath (m n : Nat) (hasBias : Bool) :
    (forwardKernel m n hasBias).fastMath = some false := by
  cases hasBias <;> with_unfolding_all rfl

theorem backwardXKernel_fastMath (m n : Nat) :
    (backwardXKernel m n).fastMath = some false := by
  with_unfolding_all rfl

theorem backwardAffineKernel_fastMath (m n : Nat) (hasBias : Bool) :
    (backwardAffineKernel m n hasBias).fastMath = some false := by
  cases hasBias <;> with_unfolding_all rfl

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem forwardKernel_tma (m n : Nat) (hasBias : Bool) :
    (forwardKernel m n hasBias).tmaSourcesAccepted = true := by
  cases hasBias <;>
    simp [Program.tmaSourcesAccepted, forwardKernel, forwardBiasTemplate, forwardNoBiasTemplate,
      forwardBody, checkProcedure, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem backwardXKernel_tma (m n : Nat) :
    (backwardXKernel m n).tmaSourcesAccepted = true := by
  simp [Program.tmaSourcesAccepted, backwardXKernel, backwardXTemplate, backwardXBody,
    checkProcedure, hasCopy]

open private checkProcedure hasCopy from VeriTile.TileLang.DSL.Transfer in
private theorem backwardAffineKernel_tma (m n : Nat) (hasBias : Bool) :
    (backwardAffineKernel m n hasBias).tmaSourcesAccepted = true := by
  cases hasBias <;>
    simp [Program.tmaSourcesAccepted, backwardAffineKernel, backwardAffineBiasTemplate,
      backwardAffineNoBiasTemplate, backwardAffineBody, checkProcedure, hasCopy]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem valueOK_int (c) (k : Nat) : valueOK .tileLang c [] (.integer k) = true := by
  simp [valueOK]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem callsEmpty_int (k : Nat) : callsEmpty (.integer k) = false := by
  simp [callsEmpty]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_ann1 (nm : Name) (k : Nat) (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang (.annotate nm (.list [.integer k]) (.ident `T.float32)) = true := by
  simp [staticOK, valueOK, valueOK_int, hnm]; decide

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_ann2 (nm : Name) (m n : Nat) (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang (.annotate nm (.list [.integer m, .integer n]) (.ident `T.float32)) = true := by
  simp [staticOK, valueOK, valueOK_int, hnm]; decide

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_empty1 (nm : Name) (k : Nat) (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang
      (.assign (.variable nm) (.call `T.empty [.pos (.list [.integer k]), .pos (.ident `T.float32)])) = true := by
  simp only [staticOK, hnm, Bool.true_and, valueOK, argOK, valueOK_int,
    List.attach, List.attachWith, List.pmap, List.all, Bool.and_true]
  with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_empty2 (nm : Name) (m n : Nat) (hnm : sourceIdentifier nm = true) :
    staticOK .tileLang
      (.assign (.variable nm) (.call `T.empty [.pos (.list [.integer m, .integer n]), .pos (.ident `T.float32)])) = true := by
  simp only [staticOK, hnm, Bool.true_and, valueOK, argOK, valueOK_int,
    List.attach, List.attachWith, List.pmap, List.all, Bool.and_true]
  with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem staticOK_kernel (args : List Argument) (bs : List Name) (body : List Statement) :
    staticOK .tileLang (.kernel args bs body) = false := by
  simp [staticOK]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem stmtCallsEmpty_forwardKernel (m n : Nat) (hasBias : Bool) :
    stmtCallsEmpty (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (forwardBody n hasBias)) = false := by
  cases hasBias <;> (
    simp only [forwardBody, ↓reduceIte, Bool.false_eq_true, stmtCallsEmpty, callsEmpty,
      argCallsEmpty, indexCallsEmpty, callsEmpty_int, List.attach, List.attachWith, List.pmap,
      List.any, Bool.or_false, Bool.false_or]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem stmtCallsEmpty_backwardXKernel (m n : Nat) :
    stmtCallsEmpty (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (backwardXBody n)) = false := by
  simp only [backwardXBody, stmtCallsEmpty, callsEmpty, argCallsEmpty, indexCallsEmpty,
    callsEmpty_int, List.attach, List.attachWith, List.pmap, List.any, Bool.or_false, Bool.false_or]
  with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem stmtCallsEmpty_backwardAffineKernel (m n : Nat) (hasBias : Bool) :
    stmtCallsEmpty (.kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`col] (backwardAffineBody m hasBias)) = false := by
  cases hasBias <;> (
    simp only [backwardAffineBody, ↓reduceIte, Bool.false_eq_true, stmtCallsEmpty, callsEmpty,
      argCallsEmpty, indexCallsEmpty, callsEmpty_int, List.attach, List.attachWith, List.pmap,
      List.any, Bool.or_false, Bool.false_or]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem launchOK_forward (m n : Nat) (hasBias : Bool) :
    launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (forwardBody n hasBias)) = true := by
  cases hasBias <;> (
    simp only [launchOK, forwardBody, ↓reduceIte, Bool.false_eq_true, statementOK, topAllocationOK,
      valueOK, argOK, indexOK, valueOK_int, List.attach, List.attachWith, List.pmap, List.all,
      Bool.and_true, Bool.true_and]
    with_unfolding_all rfl)

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem launchOK_backwardX (m n : Nat) :
    launchOK .tileLang []
      (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (backwardXBody n)) = true := by
  simp only [launchOK, backwardXBody, statementOK, topAllocationOK, valueOK, argOK, indexOK,
    valueOK_int, List.attach, List.attachWith, List.pmap, List.all, Bool.and_true, Bool.true_and]
  with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty
  from VeriTile.TileLang.DSL.Accepted in
private theorem launchOK_backwardAffine (m n : Nat) (hasBias : Bool) :
    launchOK .tileLang []
      (.kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`col] (backwardAffineBody m hasBias)) = true := by
  cases hasBias <;> (
    simp only [launchOK, backwardAffineBody, ↓reduceIte, Bool.false_eq_true, statementOK,
      topAllocationOK, valueOK, argOK, indexOK, valueOK_int, List.attach, List.attachWith,
      List.pmap, List.all, Bool.and_true, Bool.true_and]
    with_unfolding_all rfl)

private theorem assignedNames_forward (m n : Nat) (hasBias : Bool) :
    assignedNames (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (forwardBody n hasBias)) =
      [`row, `x_frag, `diff_sq, `sum_x, `sum_sq, `mu, `j, `var, `rstd, `j] := by
  cases hasBias <;>
    simp [forwardBody, assignedNames]

private theorem assignedNames_backwardX (m n : Nat) :
    assignedNames (.kernel [.pos (.integer m), .keyword `threads (.integer 128)] [`row] (backwardXBody n)) =
      [`row, `x_frag, `dy_frag, `g_frag, `z_frag, `gz_frag, `sum_g, `sum_gz, `mu, `rstd, `j, `mean_g, `mean_gz, `j] := by
  simp [backwardXBody, assignedNames]

private theorem assignedNames_backwardAffine (m n : Nat) (hasBias : Bool) :
    assignedNames (.kernel [.pos (.integer n), .keyword `threads (.integer 128)] [`col] (backwardAffineBody m hasBias)) =
      if hasBias then [`col, `dw_terms, `db_terms, `sum_dw, `sum_db, `r]
      else [`col, `dw_terms, `sum_dw, `r] := by
  cases hasBias <;>
    simp [backwardAffineBody, assignedNames]

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty optionsOK parametersOK
  from VeriTile.TileLang.DSL.Accepted in
private theorem accepted_of_direct (p : Program) (name : Name) (params : List Parameter)
    (body : List Statement)
    (hmode : p.mode = .tileLang)
    (htma : p.tmaSourcesAccepted = true)
    (hnc : p.noncoherentLoadsAccepted = true)
    (hlay : p.layouts = [])
    (hjit : p.jit = some [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) false])
    (hdef : p.definition = .direct ⟨name, params, body⟩)
    (hname : sourceIdentifier name = true)
    (hparams : parametersOK .tileLang params = true)
    (hdir : directOK .tileLang [] ⟨name, params, body⟩ = true) :
    p.accepted = true := by
  unfold Program.accepted
  rw [htma, hnc, hlay, hjit, hdef, hmode]
  simp only [Id.run, pure, List.map, List.all, List.any, Option.getD_some,
    Bool.and_true, Bool.true_and, Bool.not_false, hname, hparams, hdir]
  have hopt : optionsOK [.flag (.symbol `tilelang.PassConfigKey.TL_ENABLE_FAST_MATH) false] = true := by
    decide
  have hnd : ([] : List Name).Nodup := List.nodup_nil
  simp only [hopt, hnd, decide_true, Bool.and_self, ↓reduceIte]
  rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty parametersOK
  from VeriTile.TileLang.DSL.Accepted in
theorem forwardKernel_accepted (m n : Nat) (hasBias : Bool) :
    (forwardKernel m n hasBias).accepted = true := by
  have htma := forwardKernel_tma m n hasBias
  have hnc : (forwardKernel m n hasBias).noncoherentLoadsAccepted = true := by
    cases hasBias <;> exact noncoherentLoadsAccepted_tileLang _ rfl
  have hX := staticOK_ann2 `X m n (by decide)
  have hW := staticOK_ann1 `W n (by decide)
  have hB := staticOK_ann1 `B n (by decide)
  have hM := staticOK_ann1 `Mean m (by decide)
  have hR := staticOK_ann1 `Rstd m (by decide)
  have hY := staticOK_empty2 `Y m n (by decide)
  have hlaunch := launchOK_forward m n hasBias
  have hempty := stmtCallsEmpty_forwardKernel m n hasBias
  have hassign := assignedNames_forward m n hasBias
  cases hasBias with
  | true =>
    refine accepted_of_direct _ `layernorm_forward_bias
      [.required `X, .required `W, .required `B, .required `Mean, .required `Rstd] _
      rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
    simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, hX, hW, hB, hM, hR, hY, staticOK_kernel, hlaunch, hempty,
      List.takeWhile, List.drop, List.length, List.filterMap, List.all,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int,
      List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
      assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
    with_unfolding_all rfl
  | false =>
    refine accepted_of_direct _ `layernorm_forward_nobias
      [.required `X, .required `W, .required `Mean, .required `Rstd] _
      rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
    simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, hX, hW, hM, hR, hY, staticOK_kernel, hlaunch, hempty,
      List.takeWhile, List.drop, List.length, List.filterMap, List.all,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int,
      List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
      assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
    with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty parametersOK
  from VeriTile.TileLang.DSL.Accepted in
theorem backwardXKernel_accepted (m n : Nat) :
    (backwardXKernel m n).accepted = true := by
  have htma := backwardXKernel_tma m n
  have hnc : (backwardXKernel m n).noncoherentLoadsAccepted = true :=
    noncoherentLoadsAccepted_tileLang _ rfl
  have hDY := staticOK_ann2 `DY m n (by decide)
  have hX := staticOK_ann2 `X m n (by decide)
  have hW := staticOK_ann1 `W n (by decide)
  have hM := staticOK_ann1 `Mean m (by decide)
  have hR := staticOK_ann1 `Rstd m (by decide)
  have hDX := staticOK_empty2 `DX m n (by decide)
  have hlaunch := launchOK_backwardX m n
  have hempty := stmtCallsEmpty_backwardXKernel m n
  have hassign := assignedNames_backwardX m n
  refine accepted_of_direct _ `layernorm_backward_x
    [.required `DY, .required `X, .required `W, .required `Mean, .required `Rstd] _
    rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
  simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
    List.reverseAux, hDY, hX, hW, hM, hR, hDX, staticOK_kernel, hlaunch, hempty,
    List.takeWhile, List.drop, List.length, List.filterMap, List.all,
    stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int,
    List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
    assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
  with_unfolding_all rfl

open private directOK staticOK launchOK statementOK topAllocationOK valueOK argOK indexOK
  callsEmpty argCallsEmpty indexCallsEmpty stmtCallsEmpty parametersOK
  from VeriTile.TileLang.DSL.Accepted in
theorem backwardAffineKernel_accepted (m n : Nat) (hasBias : Bool) :
    (backwardAffineKernel m n hasBias).accepted = true := by
  have htma := backwardAffineKernel_tma m n hasBias
  have hnc : (backwardAffineKernel m n hasBias).noncoherentLoadsAccepted = true := by
    cases hasBias <;> exact noncoherentLoadsAccepted_tileLang _ rfl
  have hDY := staticOK_ann2 `DY m n (by decide)
  have hX := staticOK_ann2 `X m n (by decide)
  have hM := staticOK_ann1 `Mean m (by decide)
  have hR := staticOK_ann1 `Rstd m (by decide)
  have hDB := staticOK_ann1 `DB n (by decide)
  have hDW := staticOK_empty1 `DW n (by decide)
  have hlaunch := launchOK_backwardAffine m n hasBias
  have hempty := stmtCallsEmpty_backwardAffineKernel m n hasBias
  have hassign := assignedNames_backwardAffine m n hasBias
  cases hasBias with
  | true =>
    refine accepted_of_direct _ `layernorm_backward_affine_bias
      [.required `DY, .required `X, .required `Mean, .required `Rstd, .required `DB] _
      rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
    simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, hDY, hX, hM, hR, hDB, hDW, staticOK_kernel, hlaunch, hempty,
      List.takeWhile, List.drop, List.length, List.filterMap, List.all,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int,
      List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
      ↓reduceIte, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false, Bool.not_false]
    with_unfolding_all rfl
  | false =>
    refine accepted_of_direct _ `layernorm_backward_affine_nobias
      [.required `DY, .required `X, .required `Mean, .required `Rstd] _
      rfl htma hnc rfl rfl rfl (by decide) (by decide) ?_
    simp only [directOK, Id.run, pure, bind, Option.bind, List.mapM, List.mapM.loop, List.reverse,
      List.reverseAux, hDY, hX, hM, hR, hDW, staticOK_kernel, hlaunch, hempty,
      List.takeWhile, List.drop, List.length, List.filterMap, List.all,
      stmtCallsEmpty, callsEmpty, argCallsEmpty, callsEmpty_int,
      List.attach, List.attachWith, List.pmap, List.any, List.flatMap, List.map, hassign,
      Bool.false_eq_true, ↓reduceIte, assignedNames, Bool.and_true, Bool.true_and, Bool.or_false,
      Bool.not_false]
    with_unfolding_all rfl

/-! ## Concrete front-end guards -/

#guard forwardBiasTemplate.accepted
#guard forwardNoBiasTemplate.accepted
#guard backwardXTemplate.accepted
#guard backwardAffineBiasTemplate.accepted
#guard backwardAffineNoBiasTemplate.accepted

#guard forwardBiasTemplate.fastMath == some false
#guard forwardNoBiasTemplate.fastMath == some false
#guard backwardXTemplate.fastMath == some false
#guard backwardAffineBiasTemplate.fastMath == some false
#guard backwardAffineNoBiasTemplate.fastMath == some false

#guard (forwardBiasAt 2 3).bind Program.signature == .ok
  ⟨`layernorm_forward_bias, [],
    [⟨`X, [.static 2, .static 3], .float32⟩, ⟨`W, [.static 3], .float32⟩,
     ⟨`B, [.static 3], .float32⟩, ⟨`Mean, [.static 2], .float32⟩, ⟨`Rstd, [.static 2], .float32⟩],
    [⟨`Y, [.static 2, .static 3], .float32⟩]⟩
#guard (forwardNoBiasAt 2 3).bind Program.signature == .ok
  ⟨`layernorm_forward_nobias, [],
    [⟨`X, [.static 2, .static 3], .float32⟩, ⟨`W, [.static 3], .float32⟩,
     ⟨`Mean, [.static 2], .float32⟩, ⟨`Rstd, [.static 2], .float32⟩],
    [⟨`Y, [.static 2, .static 3], .float32⟩]⟩
#guard (backwardXAt 2 3).bind Program.signature == .ok
  ⟨`layernorm_backward_x, [],
    [⟨`DY, [.static 2, .static 3], .float32⟩, ⟨`X, [.static 2, .static 3], .float32⟩,
     ⟨`W, [.static 3], .float32⟩, ⟨`Mean, [.static 2], .float32⟩, ⟨`Rstd, [.static 2], .float32⟩],
    [⟨`DX, [.static 2, .static 3], .float32⟩]⟩
#guard (backwardAffineBiasAt 2 3).bind Program.signature == .ok
  ⟨`layernorm_backward_affine_bias, [],
    [⟨`DY, [.static 2, .static 3], .float32⟩, ⟨`X, [.static 2, .static 3], .float32⟩,
     ⟨`Mean, [.static 2], .float32⟩, ⟨`Rstd, [.static 2], .float32⟩, ⟨`DB, [.static 3], .float32⟩],
    [⟨`DW, [.static 3], .float32⟩]⟩
#guard (backwardAffineNoBiasAt 2 3).bind Program.signature == .ok
  ⟨`layernorm_backward_affine_nobias, [],
    [⟨`DY, [.static 2, .static 3], .float32⟩, ⟨`X, [.static 2, .static 3], .float32⟩,
     ⟨`Mean, [.static 2], .float32⟩, ⟨`Rstd, [.static 2], .float32⟩],
    [⟨`DW, [.static 3], .float32⟩]⟩

end VeriTile.Bench.NanoGPT.LayerNorm.Tile
