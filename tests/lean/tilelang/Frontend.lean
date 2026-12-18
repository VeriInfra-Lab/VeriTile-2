import tests.lean.TileLangPinnedRoots

/-! Check the public TileLang syntax and the admission split of the A0.2
corpus. Both fused MoE roots parse. Their two launches violate T1. -/
open VeriTile.TileLang
namespace VeriTile.Tests.TileLangCorpus

set_option maxRecDepth 16384
set_option maxHeartbeats 16000000

example : PinnedRoots.programs.map Program.accepted =
    [true, true, true, true, true, false, false, true, true] := by decide +kernel

private def singleLaunch : Program := tilelang {
  @tilelang.jit def move(X): {
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=32) as b: { T.copy(X, Out) };
    return Out
  }
}

private def twoLaunches : Program := tilelang {
  @tilelang.jit def move(X): {
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=32) as b: { T.copy(X, Out) };
    with T.Kernel(1, threads=32) as b: { T.copy(X, Out) };
    return Out
  }
}

example : singleLaunch.accepted = true := by decide +kernel
example : twoLaunches.accepted = false := by decide +kernel

end VeriTile.Tests.TileLangCorpus
