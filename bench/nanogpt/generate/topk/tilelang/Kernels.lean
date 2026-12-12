import VeriTile.TileLang

/-! One FP32 cell of nanoGPT's temperature and threshold operation (#224).
The caller supplies the k-th largest value of the scaled row. -/
namespace VeriTile.Bench.NanoGPT.Generate.TopK.Tile
open VeriTile.TileLang

def kernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def filter_cell(X: T.Tensor([1], T.float32), Temp: T.Tensor([1], T.float32),
      Cut: T.Tensor([1], T.float32)): {
    Z = T.empty([1], T.float32);
    with T.Kernel(1, threads=1) as b: {
      scaled = X[0] / Temp[0];
      Z[0] = T.if_then_else(scaled < Cut[0], -T.infinity(T.float32), scaled)
    }; return Z
  }
}

def atZero (name : Lean.Name) : Value := .index name [.atIndex (.integer 0)]
def scaleExpr : Value := .binary .div (atZero `X) (atZero `Temp)
def filterExpr (op : Binary) : Value :=
  .call `T.if_then_else [.pos (.binary op (.ident `scaled) (atZero `Cut)),
    .pos (.neg (.call `T.infinity [.pos (.ident `T.float32)])), .pos (.ident `scaled)]

def statements (p : Program) : List Statement :=
  match p.definition with
  | .direct f => f.body.findSome? (fun | .kernel _ _ b => some b | _ => none) |>.getD []
  | _ => []

#guard kernel.accepted
#guard kernel.fastMath == some false
#guard statements kernel ==
  [.assign (.variable `scaled) scaleExpr,
   .assign (.index `Z [.atIndex (.integer 0)]) (filterExpr .lt)]

end VeriTile.Bench.NanoGPT.Generate.TopK.Tile
