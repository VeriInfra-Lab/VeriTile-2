import VeriTile.TileLang
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit
import bench.nanogpt.grad_clip.tilelang.Kernels

/-! #2782 (owner decision (a)): the gradient-clipping coefficient quotation of `Kernels.lean` with
the norm written `norm = T.sqrt(Total[0])` instead of `norm = Total[0] ** 0.5`, which pinned TileLang
rejects on a TIR operand. It matches `bench/nanogpt/grad_clip/tilelang/kernels_sqrt.py`. Only the
definitions that change are repeated here, in namespace `Sqrt`: `coefficientKernel`, `normExpr`,
`coefficientBody` and the negative-control variant `unclampedCoefficientKernel` built from it. The
reduction and scaling kernels and the unchanged expressions (`rawRatioExpr`, `coeffExpr`) are those
of `Kernels.lean`, which is kept unchanged. -/
namespace VeriTile.Bench.NanoGPT.GradClip.TileLang.Sqrt
open VeriTile.TileLang

def coefficientKernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def coefficient(Total, MaxNorm, Norm): {
    Total: T.Tensor([1], T.float32);
    MaxNorm: T.Tensor([1], T.float32);
    Norm: T.Tensor([1], T.float32);
    Coeff = T.empty([1], T.float32);
    with T.Kernel(1, threads=1) as pid: {
      norm = T.sqrt(Total[0]);
      coeff = T.min(1.0, MaxNorm[0] / (norm + 1.0e-6));
      Norm[0] = norm;
      Coeff[0] = coeff
    };
    return Coeff
  }
}

/-! ### Explicit AST components and bound / expanded forms -/

def normExpr : Value :=
  .call `T.sqrt [.pos (.index `Total [.atIndex (.integer 0)])]

def coefficientBody (clamped : Bool := true) : List Statement :=
  [.assign (.variable `norm) normExpr,
   .assign (.variable `coeff) (coeffExpr clamped),
   .assign (.index `Norm [.atIndex (.integer 0)]) (.ident `norm),
   .assign (.index `Coeff [.atIndex (.integer 0)]) (.ident `coeff)]

/-- Negative-control variant of `coefficientKernel` omitting `T.min(1.0, ...)`. -/
def unclampedCoefficientKernel : Program :=
  { coefficientKernel with
    definition := .direct {
      name := `coefficient
      params := [.required `Total, .required `MaxNorm, .required `Norm]
      body := [
        .annotate `Total (.list [.integer 1]) (.ident `T.float32),
        .annotate `MaxNorm (.list [.integer 1]) (.ident `T.float32),
        .annotate `Norm (.list [.integer 1]) (.ident `T.float32),
        .assign (.variable `Coeff) (.call `T.empty [.pos (.list [.integer 1]), .pos (.ident `T.float32)]),
        .kernel [.pos (.integer 1), .keyword `threads (.integer 1)] [`pid] (coefficientBody false),
        .ret (.ident `Coeff)
      ]
    } }

/-! ### Binding, admission, fast-math, tileOps, loops, and expansion theorems -/

theorem coefficientKernel_accepted : coefficientKernel.accepted = true := by
  with_unfolding_all rfl

theorem unclampedCoefficientKernel_accepted : unclampedCoefficientKernel.accepted = true := by
  with_unfolding_all rfl

theorem coefficientKernel_fastMath : coefficientKernel.fastMath = some false := rfl
theorem unclampedCoefficientKernel_fastMath : unclampedCoefficientKernel.fastMath = some false := rfl

/-! ### Executable checks of `bind`, `expand`, `signature`, `allocations`, and `tileOps` -/

#guard coefficientKernel.accepted
#guard unclampedCoefficientKernel.accepted
#guard coefficientKernel.fastMath == some false
#guard unclampedCoefficientKernel.fastMath == some false

/-! ### Axiom and trust-assumption audit -/

#axiomsClean coefficientKernel_accepted
#axiomsClean unclampedCoefficientKernel_accepted

/-! ### The `**` refusal (#2782, DL-99)

The original coefficient kernel is refused and the restatement passes. Two probes: `**` on an
outer parameter and literals passes, and the builtin `pow` on a buffer value is refused. -/

theorem original_coefficientKernel_powRefused :
    VeriTile.Bench.NanoGPT.GradClip.TileLang.coefficientKernel.powRefusal? = some powRefusal := by
  decide +kernel
theorem coefficientKernel_powFree : coefficientKernel.powRefusal? = none := by decide +kernel
theorem unclampedCoefficientKernel_powFree :
    unclampedCoefficientKernel.powRefusal? = none := by decide +kernel

private def powParamProbe : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def probe(Total, Norm, K): {
    Total: T.Tensor([1], T.float32);
    Norm: T.Tensor([1], T.float32);
    Coeff = T.empty([1], T.float32);
    with T.Kernel(1, threads=1) as pid: {
      Coeff[0] = Total[0] * ((2.0 * K) ** 0.5)
    };
    return Coeff
  }
}

private def builtinPowProbe : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False}) def probe(Total, Norm): {
    Total: T.Tensor([1], T.float32);
    Norm: T.Tensor([1], T.float32);
    Coeff = T.empty([1], T.float32);
    with T.Kernel(1, threads=1) as pid: {
      Coeff[0] = pow(Total[0], 0.5)
    };
    return Coeff
  }
}

#guard powParamProbe.powRefusal? == none
#guard builtinPowProbe.powRefusal? == some powRefusal

end VeriTile.Bench.NanoGPT.GradClip.TileLang.Sqrt

