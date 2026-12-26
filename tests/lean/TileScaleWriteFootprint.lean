import VeriTile.TileLang.Scale.WriteFootprint
import VeriTile.Meta.StatementAudit

/-! #2804 P17 (for K23, #2597). The name-level write footprint on a small program.

Two global buffers of rank `0` are in scope: `out`, which the body stores to, and `counts`,
which it only reads. `storeNamesL` computes `[out]`, so the bound `StoreCells` contains the
written cell and no `counts` cell (`counts_not_storeCells`): the bound is tight on the global
cells. With the per-thread library, no segment at that cursor writes a `counts` cell, for every
thread, fill plan, layout and state (`counts_frame`), with no premise left. `AccessibleAt`
cannot separate the two: both are own-rank global cells.

Negative cases: a builder that writes a buffer none of its operands names is not
`BuilderStores`; a call's source operand counts as a store name (the documented shortcut); a
load event writes no cell. -/

namespace TileScaleWriteFootprintTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale

/-- A dense int32 global tensor of rank `0`. -/
def view (region : String) : Expr.Region :=
  { base := ⟨.global 0, ⟨region⟩, 0⟩, axes := Expr.denseAxes [4], dtype := .int }

/-- `out` is stored to, `counts` only read. -/
def names : List (Name × Expr.Scalar) :=
  [(`out, .region (view "out")), (`counts, .region (view "counts"))]

/-- `out[0] = counts[0]`. -/
def body : List Statement :=
  [.assign (.index `out [.atIndex (.integer 0)]) (.index `counts [.atIndex (.integer 0)])]

/-- The store names are computed: only `out`. -/
example : Statement.storeNamesL body = [`out] := rfl

/-- The written cell is in the bound. -/
example : (view "out").base ∈ Unroll.StoreCells names (Statement.storeNamesL body) :=
  .inl ⟨`out, by decide, view "out", by simp [names], rfl, rfl⟩

/-- Tight: no `counts` cell is in the bound. -/
theorem counts_not_storeCells (o : Nat) :
    (⟨.global 0, ⟨"counts"⟩, o⟩ : Addr) ∉ Unroll.StoreCells names (Statement.storeNamesL body) := by
  rintro (⟨n, hn, r, hm, -, hr⟩ | h)
  · have hb : Statement.storeNamesL body = [`out] := rfl
    have hn' : n = `out := by rw [hb] at hn; simpa using hn
    subst hn'
    simp only [names, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq, List.not_mem_nil,
      or_false] at hm
    rcases hm with ⟨-, rfl⟩ | ⟨h, -⟩
    · simp [view] at hr
    · exact absurd h (by decide)
  · exact h 0 rfl

/-- The cursor with these names and this body. -/
def cursor : Cursor := { names := names, fixed := [], floats := none, todo := body }

/-- (1) with no premise: no segment of any thread at `cursor`, with the per-thread library,
writes a `counts` cell, in every state. -/
theorem counts_frame (ctx : Worker) (mode : VeriTile.TileLang.Mode) (support : Ops.GemmSupport)
    (R : VeriTile.Triton.RoundingModel) (plan : Ops.FillPlan)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (σ : DistState) (o : Nat) :
    (⟨.global 0, ⟨"counts"⟩, o⟩ : Addr) ∉
      ((Unroll.program ctx layout (Ops.threadLibraryAt mode support R plan)).segment
        (.ok cursor)).writes σ :=
  fun h => counts_not_storeCells o
    (Unroll.program_segment_writes_thread ctx mode support R plan layout cursor σ _ h)

/-! Negative cases. -/

/-- A builder that writes a `counts` cell whatever its operands is not `BuilderStores` for a
bound that excludes `counts`: the property is not vacuous. -/
noncomputable def strayWriter : Ops.Builder := fun a _ _ =>
  .ok (Ops.writeContract a True ∅ {(view "counts").base} fun f p => f p)

example (a : Agent) (σ : DistState) :
    ¬ BuilderStores (fun p => p.region ≠ ⟨"counts"⟩) a strayWriter := fun h =>
  h [] default _ (fun _ _ _ _ _ _ hm => by simp at hm) rfl σ _ rfl rfl

/-- The shortcut: a call's source operand is a store name too. -/
example : Statement.storeNames (.invoke `T.copy [.pos (.ident `src), .pos (.ident `dst)]) =
    [`src, `dst] := rfl

/-- A store writes its cell; a load writes none. -/
example (p : Addr) (m : VeriTile.Dist.Mode) : (Event.access .store p m).writeCells = {p} := rfl
example (p : Addr) (m : VeriTile.Dist.Mode) : (Event.access .load p m).writeCells = ∅ := rfl

#axiomsClean VeriTile.TileLang.Scale.Unroll.walk_stores
#axiomsClean VeriTile.TileLang.Scale.Unroll.program_segment_writes
#axiomsClean VeriTile.TileLang.Scale.Unroll.program_segment_writes_thread
#axiomsClean VeriTile.TileLang.Scale.Unroll.walk_keeps
#axiomsClean VeriTile.TileLang.Scale.Unroll.walk_keeps_stores
#axiomsClean VeriTile.TileLang.Exec.threadLibraryAt_contractsStore
#axiomsClean VeriTile.TileLang.Exec.libraryAt_contractsStore
#axiomsClean VeriTile.Dist.FireGroup.cell_frame
#axiomsClean VeriTile.Dist.deliver_cell_frame
#axiomsClean VeriTile.Dist.step_cell_frame
#axiomsClean VeriTile.TileLang.Scale.resolveSt_writes
#axiomsClean TileScaleWriteFootprintTests.counts_frame

end TileScaleWriteFootprintTests
