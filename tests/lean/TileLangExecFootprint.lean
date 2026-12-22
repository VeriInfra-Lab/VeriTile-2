import VeriTile.TileLang.Scale.Cursor
import bench.tilelang.examples.reduce.Kernels
import VeriTile.TileLang.Ops.GemmSupportConservative
import bench.nanogpt.layernorm.tilelang.Kernels

/-! Non-vacuity of `Segment.ofTileStmts_footprintSound` (#2596): every hypothesis holds for the
LayerNorm forward body of the nanoGPT pilot, so its segment has sound footprints. -/
namespace TileLangExecFootprintTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.Bench.NanoGPT.LayerNorm.Tile (forwardBody)

private def cta : Cta := ⟨0, [0]⟩

private def frag (n : Name) (k : Nat) : Allocation :=
  ⟨n, .fragment (.list [.integer k]) (.ident `T.float32)⟩

private def ctx : Context :=
  { mode := .tileLang, rounding := .triv, support := Ops.supportConservative,
    allocs := [frag `x_frag 4, frag `diff_sq 4, frag `sum_x 1, frag `sum_sq 1], cta }

private def glob (name : String) (shape : List Nat) : Expr.Scalar :=
  .region ⟨⟨.global 0, ⟨name⟩, 0⟩, Expr.denseAxes shape, .fp32, false⟩

private def names : List (Name × Expr.Scalar) :=
  [(`row, .integer 1), (`X, glob "X" [2, 4]), (`W, glob "W" [4]), (`B, glob "B" [4]),
   (`Y, glob "Y" [2, 4]), (`Mean, glob "Mean" [2]), (`Rstd, glob "Rstd" [2])]

private noncomputable def frame (σ : DistState) : Expr.Frame :=
  ⟨σ, names, names.map Prod.fst, some (.real .triv)⟩

theorem allocsScoped : AllocsScoped ctx := by
  intro a ha
  simp only [ctx, List.mem_cons, List.not_mem_nil, or_false] at ha
  rcases ha with rfl | rfl | rfl | rfl <;> decide

theorem namesScoped (σ : DistState) : Expr.Scoped (.cta ctx.cta) (frame σ).names := by
  intro n r h
  simp only [frame, names, glob, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  rcases h with ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ <;> cases h <;> decide

/-- The LayerNorm forward segment of CTA 0 has sound footprints. -/
theorem forward_footprintSound (σ : DistState) :
    (Segment.ofTileStmts ctx (frame σ) (forwardBody 4 true)).FootprintSound :=
  Segment.ofTileStmts_footprintSound ctx (frame σ) _ (contractsSound ctx) allocsScoped
    (namesScoped σ)

end TileLangExecFootprintTests

/-! #2637, adapted: counter spelling of an existing loop. Read the staging body from K-L.3. Only its loop header and final
increment are adapted here. The original quotation still uses T.serial. -/
namespace TileLangCounterTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec
open VeriTile.Bench.TileLang.Examples.Reduce (rowWiseSumKernel)
open VeriTile.TileLang.Ops (floatCell)

private def cta : Cta := ⟨0, [0]⟩

private def ctx : Context :=
  { mode := .tileLang, rounding := .triv, support := Ops.supportConservative,
    allocs := [], cta }

private def staging : List Statement :=
  match rowWiseSumKernel.definition with
  | .direct ⟨_, _, [_, _, .kernel _ _ [_, _, .loop [`j] `T.serial [.pos (.ident `B)] body, _, _], _]⟩ => body
  | _ => []

example : staging = [.assign (.index `Row [.atIndex (.integer 0), .atIndex (.ident `j)])
    (.index `X [.atIndex (.ident `i), .atIndex (.ident `j)])] := by rfl

private def test : Value := .binary .lt (.ident `j) (.ident `B)
private def stage (step : Nat) : List Statement :=
  [.assign (.variable `j) (.integer 0),
   .whileLoop test (staging ++ [.update (.variable `j) .add (.integer step)])]

private def row (j : Nat) : Addr := ⟨.fragment cta, ⟨"Row"⟩, j⟩

private noncomputable def initial : DistState :=
  { DistState.single default with
    cell := fun p => floatCell .fp32 (some (if p.region.name = "X" then (p.offset : ℝ) + 1 else 0)) }

private noncomputable def input : Expr.Frame :=
  ⟨initial, [(`i, .integer 0), (`B, .integer 2),
    (`Row, .region ⟨row 0, Expr.denseAxes [1, 2], .fp32, false⟩),
    (`X, .region ⟨⟨.global 0, ⟨"X"⟩, 0⟩, Expr.denseAxes [1, 2], .fp32, false⟩)],
    [`i, `B, `Row, `X], some (.real .triv)⟩

private theorem input_scoped : Expr.Scoped (.cta cta) input.names := by
  intro n r h
  simp only [input, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  rcases h with ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ | ⟨-, h⟩ <;> cases h <;> decide

theorem stage_sound : (Segment.ofTileStmts ctx input (stage 1)).FootprintSound :=
  Segment.ofTileStmts_footprintSound ctx input _ (contractsSound ctx)
    (by simp [AllocsScoped, ctx]) input_scoped

set_option maxRecDepth 8000 in
set_option maxHeartbeats 1000000 in
theorem staging_runs :
    ((Segment.ofTileStmts ctx input (stage 1)).run initial).map
        (fun σ => (σ.cell (row 0), σ.cell (row 1))) =
      some (initial.cell ⟨.global 0, ⟨"X"⟩, 0⟩, initial.cell ⟨.global 0, ⟨"X"⟩, 1⟩) := by
  rfl'

example : execStmts ctx input (stage 2) = .error "expected a final unit counter increment" := by
  rfl'

private def waitSite : Statement := .invoke `T.wait_eq [.pos (.ident `flag), .pos (.integer 2)]

set_option maxRecDepth 8000 in
set_option maxHeartbeats 1000000 in
example :
    let p := Scale.Cursor.start input (stage 1 ++ [waitSite, .ret (.ident `j)])
    ((p.next ctx initial).toOption.join.map fun (s, q) => (s, q.names.lookup `j, q.todo)) =
      some (waitSite, some (.integer 2), [.ret (.ident `j)]) := by
  rfl'

end TileLangCounterTests
