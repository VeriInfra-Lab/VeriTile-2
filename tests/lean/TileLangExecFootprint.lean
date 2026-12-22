import VeriTile.TileLang.Exec.Footprint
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

example : whileFreeList (forwardBody 4 true) = true := by decide

theorem allocsScoped : AllocsScoped ctx := by
  intro a ha
  simp only [ctx, List.mem_cons, List.not_mem_nil, or_false] at ha
  rcases ha with rfl | rfl | rfl | rfl <;> decide

theorem namesScoped (σ : DistState) : Expr.Scoped (.cta ctx.cta) (frame σ).names := by
  intro n r h
  simp only [frame, names, glob, List.mem_cons, Prod.mk.injEq, reduceCtorEq, false_and,
    Expr.Scalar.region.injEq, List.not_mem_nil, or_false, false_or] at h
  rcases h with ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> decide

/-- The LayerNorm forward segment of CTA 0 has sound footprints. -/
theorem forward_footprintSound (σ : DistState) :
    (Segment.ofTileStmts ctx (frame σ) (forwardBody 4 true)).FootprintSound :=
  Segment.ofTileStmts_footprintSound ctx (frame σ) _ (contractsSound ctx) allocsScoped
    (namesScoped σ) (by decide)

end TileLangExecFootprintTests
