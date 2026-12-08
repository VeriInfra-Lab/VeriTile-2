import VeriTile.TileLang
import VeriTile.Interp.Exec
import VeriTile.Interp.Carrier.Float

/-! Differential test of the two TileLang scalar evaluation paths (#1084, #971).
Each program reads `X[b]` and `D[b]` in CTA `b` and writes `Y[b]`. Input 0 stays
in int32 range; input 1 overflows. Where the scalar evaluator succeeds, the
lowered kernel, run in the core interpreter, writes the same int32 value. Where
the evaluator reports `signed int32 overflow`, the lowered kernel writes the
two's-complement wrap. `Program.lower` rejects `//`, `%` and `+=`, so for these
the test checks the evaluator and the rejection. -/
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.Triton VeriTile.Interp
namespace TileLangScalarPathsTests

/-- The constructors that `Program.lower` emits, renamed to the interpreter's mirror. -/
private partial def qop : Op d s → Option (QOp d s)
  | .constInt n => some (.constInt n)
  | .constNat n => some (.constNat n)
  | .constBool b => some (.constBool b)
  | .programId a => some (.programId a)
  | .ref d s r => some (.ref d s r)
  | .castNatToInt x => .castNatToInt <$> qop x
  | .castIntToNat x => .castIntToNat <$> qop x
  | .full s x => .full s <$> qop x
  | .where c x y => return .where (← qop c) (← qop x) (← qop y)
  | .add t bc x y => return .add t bc (← qop x) (← qop y)
  | .sub t bc x y => return .sub t bc (← qop x) (← qop y)
  | .mul t bc x y => return .mul t bc (← qop x) (← qop y)
  | .mod t bc x y => return .mod t bc (← qop x) (← qop y)
  | .lt t bc x y => return .lt t bc (← qop x) (← qop y)
  | .eq t bc x y => return .eq t bc (← qop x) (← qop y)
  | .load d (.region r o) .none p => return .load d (.region r (← qop o)) .none p
  | _ => none

private partial def qstmt : Stmt → Option QAlgStmt
  | .assign d s r x => .assign d s r <$> qop x
  | .store d s (.region r o) x .none => return .store d s (.region r (← qop o)) (← qop x) .none
  | .ifThenElse c t e => return .ifThenElse (← qop c) (← t.mapM qstmt) (← e.mapM qstmt)
  | .forLoop i n b => .forLoop i n <$> b.mapM qstmt
  | _ => none

private def inputs (xs ds : List Int) (region : String) (i : Nat) : Int :=
  (if region == "X" then xs else if region == "D" then ds else []).getD i 0

/-- The scalar evaluator's `Y[b]` in each of the two CTAs. -/
private def evaluate (p : Program) (xs ds : List Int) : List (Except String Int) :=
  (List.range 2).map fun b => do
    let s ← p.evalExprThread ⟨0,[b]⟩ 0
      { DistState.single default with cell := fun a => .of .int (inputs xs ds a.region.name a.offset) }
    let some y := (s.cell ⟨.global 0,"Y",b⟩).readAs .int | throw "Y is not an integer"
    return y

/-- `Y` after running the lowered kernel for every program id in the core interpreter. -/
private def run (p : Program) (xs ds : List Int) : Except String (List Int) := do
  let l ← p.lower
  let some body := l.kernel.body.mapM qstmt | throw "lowered statement outside this test's mirror"
  let k : QKernel := .mk l.kernel.inputs l.kernel.outputs (body.map .alg)
  let mut st : State Float := {
    init := fun r i => .mk .int (inputs xs ds r.name i)
    pids := fun _ => 0, numPids := fun _ => l.grid
    undef := fun d _ _ => FP.Structural.defaultValue d }
  for i in [:l.grid] do
    let some next := interp Binary64.algebra k { st with pids := fun _ => i }
      | throw "interpreter failure"
    st := next
  return (List.range l.grid).map fun i => (st.read "Y" i).read .int

/-- Both paths as stated in the module header, with the evaluator's results and the
lowered kernel's results given explicitly. -/
private def related (p : Program) (xs ds : List Int) (evaluated : List (Except String Int))
    (lowered : List Int) : Bool :=
  decide (evaluate p xs ds = evaluated) && decide (run p xs ds = .ok lowered) &&
    (evaluated.zip lowered).all fun
      | (.ok v, w) => v == w
      | (.error e, _) => e == "signed int32 overflow"

private def overflow : Except String Int := .error "signed int32 overflow"
private def rejected : Except String (List Int) :=
  .error "unavailable scalar operator or incompatible operand types (outside Program.lower; see Program.evalExprThread)"

private def add : Program := tilelang {
  @tilelang.jit def add(X, D): {
    X: T.Tensor([2], T.int32); D: T.Tensor([2], T.int32); Y = T.empty([2], T.int32);
    with T.Kernel(2, threads=1) as b: {Y[b] = X[b] + D[b]}; return Y
  }
}
#guard related add [2^31-8, 2^31-1] [7, 1] [.ok (2^31-1), overflow] [2^31-1, -2^31]

private def sub : Program := tilelang {
  @tilelang.jit def sub(X, D): {
    X: T.Tensor([2], T.int32); D: T.Tensor([2], T.int32); Y = T.empty([2], T.int32);
    with T.Kernel(2, threads=1) as b: {Y[b] = X[b] - D[b]}; return Y
  }
}
#guard related sub [-(2^31)+7, -(2^31)] [7, 1] [.ok (-(2^31)), overflow] [-(2^31), 2^31-1]

private def mul : Program := tilelang {
  @tilelang.jit def mul(X, D): {
    X: T.Tensor([2], T.int32); D: T.Tensor([2], T.int32); Y = T.empty([2], T.int32);
    with T.Kernel(2, threads=1) as b: {Y[b] = X[b] * D[b]}; return Y
  }
}
#guard related mul [-(2^15), 2^15+1] [2^16, 2^16] [.ok (-(2^31)), overflow] [-(2^31), -(2^31)+2^16]

private def neg : Program := tilelang {
  @tilelang.jit def neg(X, D): {
    X: T.Tensor([2], T.int32); D: T.Tensor([2], T.int32); Y = T.empty([2], T.int32);
    with T.Kernel(2, threads=1) as b: {Y[b] = -X[b]}; return Y
  }
}
#guard related neg [2^31-1, -(2^31)] [0, 0] [.ok (-(2^31)+1), overflow] [-(2^31)+1, -(2^31)]

private def floorDiv : Program := tilelang {
  @tilelang.jit def floorDiv(X, D): {
    X: T.Tensor([2], T.int32); D: T.Tensor([2], T.int32); Y = T.empty([2], T.int32);
    with T.Kernel(2, threads=1) as b: {Y[b] = X[b] // D[b]}; return Y
  }
}
#guard decide (evaluate floorDiv [7, -(2^31)] [-3, -1] = [.ok (-3), overflow])
#guard decide (run floorDiv [7, -(2^31)] [-3, -1] = rejected)

-- A floor remainder is 0 or has the divisor's sign and a smaller magnitude, so `%` cannot overflow;
-- input 1 is the pair on which `//` overflows.
private def mod : Program := tilelang {
  @tilelang.jit def mod(X, D): {
    X: T.Tensor([2], T.int32); D: T.Tensor([2], T.int32); Y = T.empty([2], T.int32);
    with T.Kernel(2, threads=1) as b: {Y[b] = X[b] % D[b]}; return Y
  }
}
#guard decide (evaluate mod [7, -(2^31)] [-3, -1] = [.ok (-2), .ok 0])
#guard decide (run mod [7, -(2^31)] [-3, -1] = rejected)

private def update : Program := tilelang {
  @tilelang.jit def update(X, D): {
    X: T.Tensor([2], T.int32); D: T.Tensor([2], T.int32); Y = T.empty([2], T.int32);
    with T.Kernel(2, threads=1) as b: {Y[b] = X[b]; Y[b] += D[b]}; return Y
  }
}
#guard decide (evaluate update [2^31-8, 2^31-1] [7, 1] = [.ok (2^31-1), overflow])
#guard decide (run update [2^31-8, 2^31-1] [7, 1] =
  .error "statement needs a TileLang control or operator contract (#85–#90)")

end TileLangScalarPathsTests
