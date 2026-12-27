import VeriTile.TileLang.Scale.WalkFootprintExtra
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! #2804 follow-ups from #2971 review (8099200698):
- **(b) Symbolic-rank `tensorsHomeB`:** proves `tensorsHomeB` and `TensorsHome` for K27's
  `genArgs N C M r b tx` shape at a free symbolic rank `r : Nat` and arbitrary `symm` by `simp`
  (plus symbolic `k27_frame_home_symbolic`, `k27_start_home_symbolic`, and
  `k27_segment_home_symbolic` with `Ops.threadLibraryAt`), along with a symbolic negative
  control at rank `r + 1`.
- **(a) Semantic negative cases for `Unroll.program_segment_home` and `Unroll.walk_home`:**
  1. A one-statement body calling a bad builder that reads a remote non-symmetric cell outside
     its (empty, `Home`) frame fails both `WalkHome` (`walk_home_fails_remote_builder`) and the
     conclusion of `Unroll.program_segment_home` (`program_segment_home_fails_remote_builder`).
  2. A one-statement body loading from a remote non-symmetric buffer in scope (with a passing
     empty library) fails the conclusion of `Unroll.program_segment_home`
     (`program_segment_home_fails_remote_load`). -/

namespace TileScaleWalkFootprintExtraTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Expr (Home)

/-! ## (b) Symbolic-rank K27 `tensorsHomeB` and `Home` -/

def denseView (r : Nat) (region : String) (shape : List Nat) : Expr.Region :=
  { base := ⟨.global r, ⟨region⟩, 0⟩, axes := Expr.denseAxes shape, dtype := .int }

def barrierView (N r : Nat) : Expr.Region :=
  ⟨⟨.global r, "barrier_signal", 0⟩, [⟨N, 1⟩], .int, Bool.false⟩

def k27Tensors (N C M r : Nat) : List (Name × Expr.Scalar) :=
  [(`send_head, .region (denseView r "send_head" [M, N])),
   (`channel_head_idx, .region (denseView r "channel_head_idx" [C, N])),
   (`channel_tail_idx, .region (denseView r "channel_tail_idx" [C, N])),
   (`barrier_signal, .region (barrierView N r))]

def k27Args (N C M r b tx : Nat) : ScaleArgs where
  rank := r
  numRanks := N
  cta := ⟨r, [b]⟩
  grid := [C + 1]
  binders := [`bx]
  threads := [max 128 (32 * N), 1, 1]
  threadCoord := [tx, 0, 0]
  tensors := k27Tensors N C M r
  support := Ops.supportConservative

/-- At a free symbolic rank `r : Nat` and arbitrary `symm`, `tensorsHomeB` closes by `simp`
(unlike `rfl`, which only reduces at a numeral rank). -/
theorem k27_tensorsHomeB_symbolic (N C M r b tx : Nat) (symm : VeriTile.Triton.RegionName → Bool) :
    (k27Args N C M r b tx).tensorsHomeB symm = Bool.true := by
  simp [ScaleArgs.tensorsHomeB, k27Args, k27Tensors, denseView, barrierView]

theorem k27_tensorsHome_symbolic (N C M r b tx : Nat) (symm : VeriTile.Triton.RegionName → Bool) :
    (k27Args N C M r b tx).TensorsHome symm :=
  ScaleArgs.tensorsHome_of_B (k27_tensorsHomeB_symbolic N C M r b tx symm)

theorem k27_frame_home_symbolic (N C M r b tx : Nat) (symm : VeriTile.Triton.RegionName → Bool)
    {σ : DistState} {f : Expr.Frame} (h : (k27Args N C M r b tx).toExecFrame σ = .ok f) :
    Home symm (.thread ⟨r, [b]⟩ (tx / 32) tx) f.names :=
  ScaleArgs.toExecFrame_home h (k27_tensorsHome_symbolic N C M r b tx symm) rfl

theorem k27_segment_home_symbolic (N C M r b tx : Nat) (symm : VeriTile.Triton.RegionName → Bool)
    (ctx : Context) (hc : ctx.cta = ⟨r, [b]⟩) (plan : Ops.FillPlan)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {σ₀ : DistState} {f : Expr.Frame}
    (h : (k27Args N C M r b tx).toExecFrame σ₀ = .ok f) (body : List Statement) (σ : DistState) :
    let w : Worker := ⟨ctx, some (tx / 32, tx)⟩
    let bindW := WarpShuffle.bindings ⟨r, [b]⟩ tx 1 WarpShuffle.occurrenceBound
    let fW : Expr.Frame := ⟨f.memory, bindW ++ f.names, bindW.map (·.1) ++ f.fixed, f.floats⟩
    let lib := Ops.threadLibraryAt w.mode w.support w.rounding plan
    ∀ q ∈ ((Unroll.program w layout lib).segment (.ok (Cursor.start fW body []))).reads σ ∪
        ((Unroll.program w layout lib).segment (.ok (Cursor.start fW body []))).writes σ,
      AccessibleAt symm (.thread ⟨r, [b]⟩ (tx / 32) tx) q := by
  intro w bindW fW lib
  have hw : w.agent = .thread ⟨r, [b]⟩ (tx / 32) tx := by simp [w, Worker.agent, hc]
  rw [← hw]
  exact Unroll.program_segment_home (threadLibraryAt_contractsHome symm _ _ _ _ plan)
    (thread_allocsScoped ctx (tx / 32) tx) layout _
    (by
      rw [hw]
      exact Expr.home_append (bindings_home symm _ (tx / 32) tx _ _)
        (k27_frame_home_symbolic N C M r b tx symm h)) σ

/-- Symbolic negative control for (b): tensors on rank `r + 1` fail `tensorsHomeB` when `symm`
is everywhere false, for every symbolic `r : Nat`. -/
theorem k27_tensorsHomeB_remote_false (N C M r b tx : Nat) :
    ({ k27Args N C M r b tx with tensors := k27Tensors N C M (r + 1) } : ScaleArgs).tensorsHomeB
      (fun _ => Bool.false) = Bool.false := by
  simp [ScaleArgs.tensorsHomeB, k27Args, k27Tensors, denseView, barrierView]

/-! ## (a) Semantic negative cases for `Unroll.walk_home` and `Unroll.program_segment_home` -/

private def remoteCell : Addr := (Unroll.remoteUnitRegion 1 "remote").base

private theorem remoteCell_not_accessible (ctx : Context) (hc : ctx.cta = ⟨0, [1]⟩) :
    ¬ AccessibleAt (fun _ => Bool.false) (⟨ctx, some (0, 0)⟩ : Worker).agent remoteCell := by
  have hw : (⟨ctx, some (0, 0)⟩ : Worker).agent = .thread ⟨0, [1]⟩ 0 0 := by
    simp [Worker.agent, hc]
  rw [hw]
  exact not_accessibleAt_of_remote_not_symm (p := remoteCell) rfl (by decide) rfl

/-- Semantic negative 1a: a program whose segment reads a remote non-symmetric cell outside its
(empty, `Home`) frame via a bad library builder fails `WalkHome`. -/
theorem walk_home_fails_remote_builder (ctx : Context) (hc : ctx.cta = ⟨0, [1]⟩)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (σ : DistState) :
    ¬ WalkHome (fun _ => Bool.false) (⟨ctx, some (0, 0)⟩ : Worker).agent
        (Unroll.walk ⟨ctx, some (0, 0)⟩ layout
          (Cursor.start ⟨σ, [], [], none⟩ [.invoke `T.clear [.pos (.ident `x)]] [])
          (Unroll.badReadLib remoteCell)) :=
  Unroll.walk_home_fails_of_bad_builder ⟨ctx, some (0, 0)⟩ layout remoteCell
    (remoteCell_not_accessible ctx hc) σ

/-- Semantic negative 1b: the same bad-builder program violates the conclusion of
`Unroll.program_segment_home` even though its cursor's names are `Home` and `AllocsScoped` holds. -/
theorem program_segment_home_fails_remote_builder (ctx : Context) (hc : ctx.cta = ⟨0, [1]⟩)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (σ₀ σ : DistState) :
    ¬ (∀ q ∈ ((Unroll.program ⟨ctx, some (0, 0)⟩ layout
            (Unroll.badReadLib remoteCell)).segment
          (.ok (Cursor.start ⟨σ₀, [], [], none⟩ [.invoke `T.clear [.pos (.ident `x)]] []))).reads σ ∪
        ((Unroll.program ⟨ctx, some (0, 0)⟩ layout
            (Unroll.badReadLib remoteCell)).segment
          (.ok (Cursor.start ⟨σ₀, [], [], none⟩ [.invoke `T.clear [.pos (.ident `x)]] []))).writes σ,
        AccessibleAt (fun _ => Bool.false) (⟨ctx, some (0, 0)⟩ : Worker).agent q) :=
  Unroll.program_segment_home_fails_of_bad_builder ⟨ctx, some (0, 0)⟩ layout
    remoteCell (remoteCell_not_accessible ctx hc) σ₀ σ

/-- Semantic negative 2: with a passing empty library (`ContractsHome` holds), a one-statement
load from a remote non-symmetric buffer in scope violates the conclusion of
`Unroll.program_segment_home`. -/
theorem program_segment_home_fails_remote_load (ctx : Context) (hc : ctx.cta = ⟨0, [1]⟩)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (σ₀ σ : DistState) :
    let f₀ : Expr.Frame := ⟨σ₀, [(`remote, .region (Unroll.remoteUnitRegion 1 "remote"))], [], none⟩
    let p : Cursor := Cursor.start f₀ [.assign (.variable `x) (.index `remote [.atIndex (.integer 0)])] []
    ¬ (∀ q ∈ ((Unroll.program ⟨ctx, some (0, 0)⟩ layout (fun _ => none)).segment (.ok p)).reads σ ∪
        ((Unroll.program ⟨ctx, some (0, 0)⟩ layout (fun _ => none)).segment (.ok p)).writes σ,
        AccessibleAt (fun _ => Bool.false) (⟨ctx, some (0, 0)⟩ : Worker).agent q) :=
  Unroll.program_segment_home_fails_of_remote_load ⟨ctx, some (0, 0)⟩ layout `remote `x 1 "remote"
    (remoteCell_not_accessible ctx hc) σ₀ σ

#axiomsClean ScaleArgs.tensorsHome_iff_B
#axiomsClean ScaleArgs.tensorsHomeB_of_all_rank
#axiomsClean Unroll.walk_home_fails_of_bad_builder
#axiomsClean Unroll.program_segment_home_fails_of_bad_builder
#axiomsClean Unroll.program_segment_home_fails_of_remote_load
#axiomsClean k27_tensorsHomeB_symbolic
#axiomsClean k27_tensorsHome_symbolic
#axiomsClean k27_frame_home_symbolic
#axiomsClean k27_segment_home_symbolic
#axiomsClean k27_tensorsHomeB_remote_false
#axiomsClean walk_home_fails_remote_builder
#axiomsClean program_segment_home_fails_remote_builder
#axiomsClean program_segment_home_fails_remote_load

#print axioms ScaleArgs.tensorsHome_iff_B
#print axioms Unroll.walk_home_fails_of_bad_builder
#print axioms Unroll.program_segment_home_fails_of_bad_builder
#print axioms Unroll.program_segment_home_fails_of_remote_load
#print axioms k27_tensorsHomeB_symbolic
#print axioms k27_segment_home_symbolic
#print axioms walk_home_fails_remote_builder
#print axioms program_segment_home_fails_remote_builder
#print axioms program_segment_home_fails_remote_load

end TileScaleWalkFootprintExtraTests
