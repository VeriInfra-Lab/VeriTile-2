import VeriTile.TileLang.Scale.WalkFootprint
import VeriTile.TileLang.Scale.BuilderHome
import VeriTile.TileLang.Ops.GemmSupportConservative

/-! #2804 (for K27, #2597). The footprint-scoping lemmas on K27's scan thread at `N = 1`,
`C = 1`, `M = 0`: thread `0` of CTA `1` on rank `0`.

K27's generated launch (`bench/tilelang/deepep_v1/GeneratedK27Launch.lean`) is on #2917 and
not on main, so this test restates its launch shape: the four rank-`r` tensors of
`GeneratedK27Launch.tensors`, the grid `[C + 1]` with binder `bx`, `threadsOf 1 = 128`
threads, and the start frame `frameW` (the warp exchange cells bound before the launch
frame).

- (b) `k27_frame_home`: every region of the launch frame is `AccessibleAt symm` for the scan
  thread, for every `symm` (all four tensors are on rank `0`).
- (a) `k27_start_home` and `k27_segment_home`: the start frame's names are `Home`, so every
  footprint cell of the `Unroll.program` segment at the start cursor, for any start body
  (in particular `genBodyW 1 1 0 0`), is `AccessibleAt symm`, in every state.
- `k27_segment_home` keeps `ContractsHome symm w lib` as a premise, for any library `lib`.
  `k27_segment_home_genLib` drops it for K27's library `genLib` (`Ops.threadLibraryAt` at this
  thread's mode, GEMM support and rounding model, for every fill plan), by
  `threadLibraryAt_contractsHome` (`BuilderHome` for every entry, module `BuilderHome`). -/

namespace TileScaleWalkFootprintTests
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Expr (Home)

/-- A dense int32 global tensor of rank `r` (`GeneratedK27Launch.denseView`). -/
def denseView (r : Nat) (region : String) (shape : List Nat) : Expr.Region :=
  { base := ⟨.global r, ⟨region⟩, 0⟩, axes := Expr.denseAxes shape, dtype := .int }

/-- `GeneratedK27Launch.barrierView`. -/
def barrierView (N r : Nat) : Expr.Region :=
  ⟨⟨.global r, "barrier_signal", 0⟩, [⟨N, 1⟩], .int, Bool.false⟩

/-- `GeneratedK27Launch.tensors`. -/
def tensors (N C M r : Nat) : List (Name × Expr.Scalar) :=
  [(`send_head, .region (denseView r "send_head" [M, N])),
   (`channel_head_idx, .region (denseView r "channel_head_idx" [C, N])),
   (`channel_tail_idx, .region (denseView r "channel_tail_idx" [C, N])),
   (`barrier_signal, .region (barrierView N r))]

/-- Thread `0` of CTA `1` on rank `0` of the `N = 1`, `C = 1`, `M = 0` launch
(`GeneratedK27Launch.genArgs 1 1 0 0 1 0` without its allocations). -/
def args110 : ScaleArgs where
  rank := 0
  numRanks := 1
  cta := ⟨0, [1]⟩
  grid := [2]
  binders := [`bx]
  threads := [128, 1, 1]
  threadCoord := [0, 0, 0]
  tensors := tensors 1 1 0 0
  support := Ops.supportConservative

/-- The scan thread's agent, `genAgent 0 1 0`. -/
def agent110 : Agent := .thread ⟨0, [1]⟩ 0 0

theorem tensorsHome110 (symm : VeriTile.Triton.RegionName → Bool) :
    args110.TensorsHome symm :=
  ScaleArgs.tensorsHome_of_B rfl

/-- (b) on K27's launch frame, for every symmetric-heap predicate. -/
theorem k27_frame_home (symm : VeriTile.Triton.RegionName → Bool) {σ : DistState}
    {f : Expr.Frame}
    (h : args110.toExecFrame σ = .ok f) : Home symm agent110 f.names :=
  ScaleArgs.toExecFrame_home h (tensorsHome110 symm) rfl

/-- The exchange cells of the scan thread (`GeneratedK27Launch.bindW 0 1 0`). -/
def bindW110 : List (Name × Expr.Scalar) :=
  WarpShuffle.bindings ⟨0, [1]⟩ 0 1 WarpShuffle.occurrenceBound

/-- `GeneratedK27Launch.frameW`: the exchange cells bound before the launch frame `f`. -/
def frameW110 (f : Expr.Frame) : Expr.Frame :=
  ⟨f.memory, bindW110 ++ f.names, bindW110.map (·.1) ++ f.fixed, f.floats⟩

/-- The scan thread's worker over a context of CTA `⟨0, [1]⟩`. -/
def worker110 (ctx : Context) : Worker := ⟨ctx, some (0, 0)⟩

theorem k27_start_home (symm : VeriTile.Triton.RegionName → Bool) {σ : DistState}
    {f : Expr.Frame} (h : args110.toExecFrame σ = .ok f) :
    Home symm agent110 (frameW110 f).names :=
  Expr.home_append (bindings_home symm _ 0 0 _ _) (k27_frame_home symm h)

/-- (a) at K27's start cursor: every footprint cell of the program segment at `Cursor.start`
of the start frame is accessible, for every start body, library and state, under
`ContractsHome`. -/
theorem k27_segment_home (symm : VeriTile.Triton.RegionName → Bool) (ctx : Context)
    (hc : ctx.cta = ⟨0, [1]⟩) {lib : Ops.Library} (hk : ContractsHome symm (worker110 ctx) lib)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {σ₀ : DistState} {f : Expr.Frame}
    (h : args110.toExecFrame σ₀ = .ok f) (body : List Statement) (σ : DistState) :
    ∀ q ∈ ((Unroll.program (worker110 ctx) layout lib).segment
          (.ok (Cursor.start (frameW110 f) body []))).reads σ ∪
        ((Unroll.program (worker110 ctx) layout lib).segment
          (.ok (Cursor.start (frameW110 f) body []))).writes σ,
      AccessibleAt symm agent110 q := by
  have hw : (worker110 ctx).agent = agent110 := by simp [worker110, Worker.agent, agent110, hc]
  rw [← hw]
  exact Unroll.program_segment_home hk (thread_allocsScoped ctx 0 0) layout _
    (by rw [hw]; exact k27_start_home symm h) σ

/-- `GeneratedK27Launch.genLib` at this thread, for the fill plan `plan`. -/
noncomputable def lib110 (plan : Ops.FillPlan) : Ops.Library :=
  Ops.threadLibraryAt args110.worker.mode args110.worker.support args110.worker.rounding plan

/-- (a) at K27's start cursor with K27's library: every footprint cell of the program segment
is accessible, for every start body, fill plan and state, with no `ContractsHome` premise. -/
theorem k27_segment_home_genLib (symm : VeriTile.Triton.RegionName → Bool) (ctx : Context)
    (hc : ctx.cta = ⟨0, [1]⟩) (plan : Ops.FillPlan)
    (layout : Addr → Option Frontend.SignalRegion.Reading) {σ₀ : DistState} {f : Expr.Frame}
    (h : args110.toExecFrame σ₀ = .ok f) (body : List Statement) (σ : DistState) :
    ∀ q ∈ ((Unroll.program (worker110 ctx) layout (lib110 plan)).segment
          (.ok (Cursor.start (frameW110 f) body []))).reads σ ∪
        ((Unroll.program (worker110 ctx) layout (lib110 plan)).segment
          (.ok (Cursor.start (frameW110 f) body []))).writes σ,
      AccessibleAt symm agent110 q :=
  k27_segment_home symm ctx hc (threadLibraryAt_contractsHome symm _ _ _ _ plan) layout h body σ

/-! Negative cases: the premises are needed. -/

/-- A builder that writes a fixed cell of a remote, non-symmetric buffer, whatever its operands,
is not `BuilderHome`: the property is not vacuous. -/
noncomputable def remoteWriter : Ops.Builder := fun a _ _ =>
  .ok (Ops.writeContract a True ∅ {(denseView 1 "send_head" [0, 1]).base} fun f p => f p)

example (σ : DistState) : ¬ BuilderHome (fun _ => Bool.false) agent110 remoteWriter := fun h =>
  not_accessibleAt_of_remote_not_symm (p := (denseView 1 "send_head" [0, 1]).base) rfl
    (by decide) rfl (h [] default _ (fun _ _ hm => by simp at hm) rfl σ _ (Or.inr rfl))

/-- A tensor on another rank, outside the symmetric heap, fails `tensorsHomeB`. -/
example : (({ args110 with tensors := tensors 1 1 0 1 } : ScaleArgs).tensorsHomeB
    fun _ => Bool.false) = Bool.false := rfl

/-- On the symmetric heap it passes. -/
example : (({ args110 with tensors := tensors 1 1 0 1 } : ScaleArgs).tensorsHomeB
    fun _ => Bool.true) = Bool.true := rfl

/-- A remote, non-symmetric buffer in scope is not `Home`. -/
example : ¬ Home (fun _ => Bool.false) agent110 (tensors 1 1 0 1) := fun h =>
  not_accessibleAt_of_remote_not_symm (p := (denseView 1 "send_head" [0, 1]).base) rfl
    (by decide) rfl (h `send_head _ (by simp [tensors]))

end TileScaleWalkFootprintTests
