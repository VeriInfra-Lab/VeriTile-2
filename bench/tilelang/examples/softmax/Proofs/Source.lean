import bench.tilelang.examples.softmax.Kernels

/-! Full source decomposition for the four K-L.4 quotations. Checking the entire
bound program also fixes the arithmetic graph and both passes of the online form. -/
namespace VeriTile.Bench.TileLang.Examples.Softmax
open VeriTile.TileLang

set_option maxRecDepth 8192
set_option maxHeartbeats 2400000

inductive Form where
  | naive | stable | batch | online
  deriving DecidableEq, BEq

def Form.source : Form → Program
  | .naive => naiveKernel
  | .stable => stableKernel
  | .batch => batchKernel
  | .online => onlineKernel

def Form.dtype : Form → VeriTile.Triton.FloatDType
  | .naive | .stable => .bf16
  | .batch | .online => .fp32

namespace Shape

private def globalIndex : List Index := [.atIndex (.ident `i), .atIndex (.ident `j)]
private def rowIndex : List Index := [.atIndex (.integer 0), .atIndex (.ident `j)]
private def zero : List Index := [.atIndex (.integer 0)]
private def peak : Value := .index `Peak zero
private def total : Value := .index `Total zero

private def alloc (name op : Lean.Name) (shape : List Value) : Statement :=
  .assign (.variable name) (.call op [.pos (.list shape), .pos (.ident `T.float32)])

private def loop (B : Nat) (body : List Statement) : Statement :=
  .loop [`j] `T.serial [.pos (.integer B)] body

private def exp (v : Value) : Value :=
  .call `T.exp2 [.pos (.binary .mul v (.index `Consts zero))]

private def reduce (op src dst : Lean.Name) : Statement :=
  .invoke op [.pos (.ident src), .pos (.ident dst),
              .keyword `dim (.integer 1), .keyword `clear (.boolean true)]

private def batchBody (B : Nat) (shift : Bool) : List Statement :=
  let row := Value.index `Row rowIndex
  let x := if shift then Value.binary .sub row peak else row
  [alloc `Row `T.alloc_fragment [.integer 1, .integer B],
   alloc `E `T.alloc_fragment [.integer 1, .integer B],
   alloc `Total `T.alloc_fragment [.integer 1]] ++
  (if shift then [alloc `Peak `T.alloc_fragment [.integer 1]] else []) ++
  [loop B [.assign (.index `Row rowIndex) (.index `X globalIndex)]] ++
  (if shift then [reduce `T.reduce_max `Row `Peak] else []) ++
  [loop B [.assign (.index `E rowIndex) (exp x)],
   reduce `T.reduce_sum `E `Total,
   loop B [.assign (.index `Out globalIndex) (.binary .div (.index `E rowIndex) total)]]

private def onlineBody (B : Nat) : List Statement :=
  [alloc `Peak `T.alloc_local [.integer 1], alloc `Total `T.alloc_local [.integer 1],
   .assign (.index `Peak zero) (.index `Consts [.atIndex (.integer 1)]),
   .assign (.index `Total zero) (.decimal "0.0"),
   loop B [
     .assign (.variable `x) (.index `X globalIndex),
     .assign (.variable `next_peak) (.call `T.if_then_else
       [.pos (.binary .lt peak (.ident `x)), .pos (.ident `x), .pos peak]),
     .assign (.variable `scale) (exp (.binary .sub peak (.ident `next_peak))),
     .assign (.variable `term) (exp (.binary .sub (.ident `x) (.ident `next_peak))),
     .assign (.index `Total zero) (.binary .add (.binary .mul (.ident `scale) total) (.ident `term)),
     .assign (.index `Peak zero) (.ident `next_peak)],
   loop B [.assign (.index `Out globalIndex)
     (.binary .div (exp (.binary .sub (.index `X globalIndex) peak)) total)]]

def bound (f : Form) (M B : Nat) : Program :=
  let name := match f with
    | .naive => `naive_softmax
    | .stable => `stable_softmax
    | .batch => `stableSoftmaxKernel
    | .online => `onlineSoftmaxKernel
  let body := if f == .online then onlineBody B else batchBody B (f != .naive)
  let dtype := if f.dtype == .bf16 then `T.bfloat16 else `T.float32
  let shape := Value.list [.integer M, .integer B]
  { f.source with definition := .direct {
    name := name, params := [.required `X, .required `Consts], body := [
      .annotate `X shape (.ident `T.float32),
      .annotate `Consts (.list [.integer 2]) (.ident `T.float32),
      .assign (.variable `Out) (.call `T.empty [.pos shape, .pos (.ident dtype)]),
      .kernel [.pos (.integer M), .keyword `threads (.integer 1)] [`i] body,
      .ret (.ident `Out)] } }

end Shape

theorem admitted (f : Form) : f.source.accepted = true := by
  cases f <;> decide +kernel

theorem fast_math_off (f : Form) : f.source.fastMath = some false := by
  cases f <;> rfl

theorem specialization (f : Form) (M B : Nat) :
    f.source.bind [(`M, .integer M), (`B, .integer B)] = .ok (Shape.bound f M B) := by
  cases f <;> rfl

def sumCall : TileOpCall :=
  ⟨`T.reduce_sum, [(`buffer, some (.ident `E)), (`out, some (.ident `Total)),
    (`dim, some (.integer 1)), (`clear, some (.boolean true))]⟩

def maxCall : TileOpCall :=
  ⟨`T.reduce_max, [(`buffer, some (.ident `Row)), (`out, some (.ident `Peak)),
    (`dim, some (.integer 1)), (`clear, some (.boolean true))]⟩

theorem calls (f : Form) : f.source.tileOps = .ok (match f with
    | .naive => [sumCall]
    | .stable | .batch => [maxCall, sumCall]
    | .online => []) := by
  unfold Program.tileOps
  rw [admitted]
  cases f <;> simp [Form.source, naiveKernel, stableKernel, batchKernel, onlineKernel,
    Statement.tileOps, tileSignature?] <;> rfl

end VeriTile.Bench.TileLang.Examples.Softmax
