import VeriTile.TileLang.Exec.Library
import VeriTile.TileLang.Ops.GemmSupportConservative

/-! Local operator boundary of the two Program modes (#2594). -/
namespace TileLangExecTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Ops
open VeriTile.Triton (RoundingModel TileDType)

private def cta : Cta := ⟨0, [0]⟩
private def buf (s : Space) (name : String) (shape : List Nat := [2,2])
    (ty : TileDType := .fp16) : Expr.Scalar :=
  .region ⟨⟨s, ⟨name⟩, 0⟩, Expr.denseAxes shape, ty, false⟩

private def names : List (Name × Expr.Scalar) :=
  [(`A, buf (.shared cta) "A"), (`B, buf (.shared cta) "B"),
   (`F, buf (.fragment cta) "F"), (`C, buf (.fragment cta) "C" [2,2] .fp32),
   (`Z, buf (.fragment cta) "Z" [1,2,2] .fp32), (`L, buf (.local cta 0) "L"),
   (`clear, .boolean true)]

private def bind (mode : Mode) (n : Name) (args : List Argument) :=
  (Statement.invoke n args).tileOpAt mode

private def pair : List Argument := [.pos (.ident `A), .pos (.ident `B)]

example : (bind .tileScale `T.copy (pair ++ [.keyword `dst_pe (.integer 3)])).toOption.bind
    (·.operand? `dst_pe) = some (.integer 3) := by rfl
example : (bind .tileLang `T.copy (pair ++ [.keyword `src_pe (.integer 3)])).toOption = none := by rfl
example : (bind .tileScale `T.copy (pair ++ [.pos (.integer 3)])).toOption = none := by rfl
example : (bind .tileScale `T.copy (pair ++ [.keyword `disable_tma (.boolean true)])).toOption =
    none := by rfl
example : (bind .tileScale `T.gemm (pair ++ [.pos (.ident `C), .keyword `wg_wait (.integer 0)])).toOption =
    none := by rfl

private noncomputable def build (mode : Mode) (n : Name) (args : List Argument) :
    Except String Contract := do
  let call ← bind mode n args
  let some builder := libraryAt mode supportConservative .triv call.contract | throw "missing builder"
  builder (.cta cta) names call

private def diagnostic (r : Except String Contract) : Option String :=
  match r with | .error e => some e | .ok _ => none

-- Check resolution separately from the contract's state-dependent precondition.
example : diagnostic (build .tileScale `T.copy pair) = none := by rfl
example : diagnostic (build .tileScale `T.copy (pair ++ [.keyword `src_pe (.integer 1)])) =
    some "T.copy: peer transfer requires a communication step" := by rfl

private def point (n : Name) : Argument :=
  .pos (.index n [.atIndex (.integer 0), .atIndex (.integer 0)])

example : diagnostic (build .tileLang `T.copy [point `A, point `C]) = none := by rfl
example : diagnostic (build .tileScale `T.copy [point `A, point `C]) =
    some "T.copy: TileScale scalar copy requires the same dtype" := by rfl
example : diagnostic (build .tileScale `T.copy [point `A, point `B]) = none := by rfl

private def gemm (a b : Name) (clear : Value) : List Argument :=
  [.pos (.ident a), .pos (.ident b), .pos (.ident `C), .keyword `clear_accum clear]

example : diagnostic (build .tileScale `T.gemm (gemm `A `B (.boolean true))) = none := by rfl
example : diagnostic (build .tileLang `T.gemm (gemm `F `B (.boolean true))) = none := by rfl
example : diagnostic (build .tileScale `T.gemm (gemm `F `B (.boolean false))) = none := by rfl
example : diagnostic (build .tileScale `T.gemm (gemm `F `B (.boolean true))) =
    some "T.gemm: TileScale fragment input with clear_accum=True" := by rfl
example : diagnostic (build .tileScale `T.gemm (gemm `A `F (.ident `clear))) =
    some "T.gemm: TileScale fragment input with clear_accum=True" := by rfl

private def full : Index := .slice none none
example : diagnostic (build .tileScale `T.gemm
    (pair ++ [.pos (.index `Z [.atIndex (.integer 0), full, full])])) =
    some "T.gemm: TileScale C must have rank two" := by rfl
example : diagnostic (build .tileScale `T.gemm
    [.pos (.index `A [.slice (some (.integer 1)) none, full]), .pos (.ident `B), .pos (.ident `C)]) =
    some "T.gemm: nonzero TileScale row offset" := by rfl
example : diagnostic (build .tileScale `T.reduce_sum
    [.pos (.ident `L), .pos (.ident `B), .pos (.integer 0)]) =
    some "TileScale reduction needs shared or fragment buffers" := by rfl
example : diagnostic (build .tileScale `T.reduce_sum
    [.pos (.index `A [full, full]), .pos (.ident `B), .pos (.integer 0)]) =
    some "TileScale reduction needs whole buffers" := by rfl

end TileLangExecTests
