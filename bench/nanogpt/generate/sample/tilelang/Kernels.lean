import VeriTile.TileLang

/-! One inverse-CDF accumulation step of nanoGPT's multinomial sampling (#226).
`State` packs `[PrevCdf, Prob, U, Acc]` as four FP32 scalars: the exclusive
cumulative probability before the current bin, the current bin's probability,
the uniform draw `u` (from deterministic `rand`), and the running count of bins
whose inclusive CDF is at most `u`. -/
namespace VeriTile.Bench.NanoGPT.Generate.Sample.Tile
open VeriTile.TileLang

def kernel : Program := tilelang {
  @tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False})
  def sample_step(State: T.Tensor([4], T.float32)): {
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=1) as b: {
      cdf = State[0] + State[1];
      Out[0] = T.if_then_else(cdf <= State[2], State[3] + 1.0, State[3])
    }; return Out
  }
}

def stateAt (k : Nat) : Value := .index `State [.atIndex (.integer k)]
def cdfExpr : Value := .binary .add (stateAt 0) (stateAt 1)
def stepExpr (op : Binary) : Value :=
  .call `T.if_then_else [.pos (.binary op (.ident `cdf) (stateAt 2)),
    .pos (.binary .add (stateAt 3) (.decimal "1.0")), .pos (stateAt 3)]

def statements (p : Program) : List Statement :=
  match p.definition with
  | .direct f => f.body.findSome? (fun | .kernel _ _ b => some b | _ => none) |>.getD []
  | _ => []

#guard kernel.accepted
#guard kernel.fastMath == some false
#guard statements kernel ==
  [.assign (.variable `cdf) cdfExpr,
   .assign (.index `Out [.atIndex (.integer 0)]) (stepExpr .le)]

end VeriTile.Bench.NanoGPT.Generate.Sample.Tile
