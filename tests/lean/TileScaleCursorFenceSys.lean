import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.FenceSysCut
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). Concrete positive witnesses, P2P-style multi-cut witnesses,
metatheorem instantiations, and negative controls for `FenceSysCut`,
`Cursor.resolveFenceSys`, `Cursor.resolveCutWithFenceSys`, `Cursor.programWithFenceSys`,
`Nested.programWithFenceSys`, `Nested.threadLaunchWithFenceSys`,
`Unroll.programWithFenceSys`, `Unroll.threadLaunchWithFenceSys`, and
`Nested.threadLaunchAtWithFenceSys`:
- **Top-level lowering & resumption**: `T.fence_sys()` and `T.fence_gpu()` lower via
  `Rows.TileScale.«fence_sys»` and `Rows.TileScale.«fence_gpu»` to `.fence .plain`, emit a
  singleton `CASGroup` for both thread and CTA agents, and resume trailing statements cleanly.
- **P2P sequence & control-flow layers**: `T.st(...)` → `T.fence_sys()` → `T.st(...)` trace,
  branch-nested `T.fence_sys()` via `Nested.programWithFenceSys`, `T.serial` loop-nested
  `T.fence_sys()` via `Unroll.programWithFenceSys`, and `Nested.threadLaunchAtWithFenceSys`.
- **Symbolic metatheorem instantiations**: W6 no-`SyncEdge` on both sides and `Dist.CASGroup`,
  `FootprintSound`, `Cursor.programWithFenceSys_frame`, cursor invariants (`keeps`, `readFree`,
  `scoped`), and exact frozen-program agreement across `Cursor`, `Nested`, and `Unroll` (including
  a `T.serial` loop with no extra loop-exclusion hypothesis).
- **Negative controls (exact error strings)**: positional and keyword arguments refused
  fail-closed for both `T.fence_sys` and `T.fence_gpu`. -/

namespace VeriTile.Tests.TileScaleCursorFenceSys
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨1, [0]⟩

def threadCtx (t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, t)⟩

def ctaCtx : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    none⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def global (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

def frame : Expr.Frame :=
  { memory := .single default,
    fixed := [`peer_rank],
    floats := none,
    names :=
      [(SyncCut.threadsName, Expr.Scalar.integer 2),
       (MemCut.ranksName, .integer 4),
       (`peer_rank, .integer 2),
       (`idx0, .integer 0),
       (`idx1, .integer 1),
       (`signal_buf, global "signal_buf" [4] .int)] }

def fenceSysStmt : Statement := .invoke `T.fence_sys []

def fenceGpuStmt : Statement := .invoke `T.fence_gpu []

def z1 : Statement := .assign (.variable `z) (.integer 1)

def stStmt (idx : Name) (val : Nat) : Statement :=
  .invoke `T.st
    [.pos (.index `signal_buf [.atIndex (.ident idx)]), .pos (.integer val),
     .keyword `scope (.string "sys"), .keyword `sem (.string "release"),
     .keyword `dst_pe (.ident `peer_rank)]

/-- Drive a worker cursor through `Cursor.cutAfterWithFenceSys`. -/
noncomputable def trace (w : Worker) : List (List (Option MemCell)) → Cursor →
    List (Agent × Event × AccessValue) × Option (List Statement)
  | [], p => ([], some p.todo)
  | vs :: rest, p =>
    match p.cutAfterWithFenceSys w layout (p.frame (.single default)) with
    | .ok (.emitGroup ⟨a, e, d⟩ [] k) => match k vs with
      | .ok p' => let r := trace w rest p'; ((a, e, d) :: r.1, r.2)
      | .error _ => ([(a, e, d)], none)
    | _ => ([], none)

private def headEmission : Next (Except String Cursor) → Option (Agent × Event × AccessValue)
  | .emitGroup ⟨a, e, d⟩ [] _ => some (a, e, d)
  | _ => none

/-! ## Positive Witnesses: Top-Level `T.fence_sys()` and `T.fence_gpu()` -/

/-- Top-level `T.fence_sys()` for a thread agent emits `.fence .plain` and resumes `z = 1`. -/
theorem top_fence_sys_thread :
    trace (threadCtx 0) [[]] (Cursor.start frame [fenceSysStmt, z1] [`signal_buf]) =
      ([(.thread cta 0 0, .fence .plain, .noValue)], some [z1]) := by
  rfl'

/-- Top-level `T.fence_gpu()` for a thread agent emits `.fence .plain` and resumes `z = 1`. -/
theorem top_fence_gpu_thread :
    trace (threadCtx 1) [[]] (Cursor.start frame [fenceGpuStmt, z1] [`signal_buf]) =
      ([(.thread cta 0 1, .fence .plain, .noValue)], some [z1]) := by
  rfl'

/-- Both `T.fence_sys()` and `T.fence_gpu()` also work for a CTA agent (not thread-only). -/
theorem top_fences_cta :
    trace ctaCtx [[], []] (Cursor.start frame [fenceSysStmt, fenceGpuStmt, z1] [`signal_buf]) =
      ([(.cta cta, .fence .plain, .noValue), (.cta cta, .fence .plain, .noValue)], some [z1]) := by
  rfl'

/-- Top-level `T.fence_sys()` and `T.fence_gpu()` resolve through `Cursor.programWithFenceSys`. -/
theorem cursor_program_fences :
    headEmission ((Cursor.programWithFenceSys (threadCtx 0) layout).next
        (.ok (Cursor.start frame [fenceSysStmt, z1] [`signal_buf])) (.single default)) =
      some (.thread cta 0 0, .fence .plain, .noValue) ∧
    headEmission ((Cursor.programWithFenceSys (threadCtx 1) layout).next
        (.ok (Cursor.start frame [fenceGpuStmt, z1] [`signal_buf])) (.single default)) =
      some (.thread cta 0 1, .fence .plain, .noValue) := by
  exact ⟨by rfl', by rfl'⟩

/-! ## P2P Sequence & Control-Flow Layers (`Nested`, `Unroll`, `threadLaunchAtWithFenceSys`) -/

/-- Realistic P2P-style sequence `T.st(signal_buf[0], 1, ...) -> T.fence_sys() ->
T.st(signal_buf[1], 2, ...)` followed by trailing `z = 1`. -/
theorem p2p_st_fence_st_trace :
    let body := [stStmt `idx0 1, fenceSysStmt, stStmt `idx1 2, z1]
    trace (threadCtx 0) [[], [], []] (Cursor.start frame body [`signal_buf]) =
      ([(.thread cta 0 0, .access .store ⟨.global 2, ⟨"signal_buf"⟩, 0⟩ (.atomic .sys .release),
          .store (.of .nat 1)),
        (.thread cta 0 0, .fence .plain, .noValue),
        (.thread cta 0 0, .access .store ⟨.global 2, ⟨"signal_buf"⟩, 1⟩ (.atomic .sys .release),
          .store (.of .nat 2))],
       some [z1]) := by
  rfl'

/-- Branch-nested `T.fence_sys()` and `T.fence_gpu()` resolve through
`Nested.programWithFenceSys`. -/
theorem nested_branch_fence_sys :
    headEmission ((Nested.programWithFenceSys (threadCtx 0) layout).next
        (.ok (Cursor.start frame [.branch (.boolean Bool.true) [fenceSysStmt] [fenceGpuStmt]]))
        (.single default)) =
      some (.thread cta 0 0, .fence .plain, .noValue) ∧
    headEmission ((Nested.programWithFenceSys (threadCtx 0) layout).next
        (.ok (Cursor.start frame [.branch (.boolean Bool.false) [fenceSysStmt] [fenceGpuStmt]]))
        (.single default)) =
      some (.thread cta 0 0, .fence .plain, .noValue) := by
  exact ⟨by rfl', by rfl'⟩

/-- `T.serial` loop-nested `T.fence_sys()` resolves through `Unroll.programWithFenceSys`. -/
theorem unroll_loop_fence_sys :
    let loopStmt : Statement := .loop [`i] `T.serial [.pos (.integer 1)] [fenceSysStmt]
    headEmission ((Unroll.programWithFenceSys (threadCtx 0) layout).next
        (.ok (Cursor.start frame [loopStmt])) (.single default)) =
      some (.thread cta 0 0, .fence .plain, .noValue) := by
  rfl'

/-- `T.serial` loop-and-branch nested `T.fence_sys()` resolves through
`Unroll.programWithFenceSys`. -/
theorem unroll_loop_branch_fence_sys :
    let loopStmt : Statement := .loop [`step] `T.serial [.pos (.integer 1)]
      [.branch (.boolean Bool.true) [fenceSysStmt] []]
    headEmission ((Unroll.programWithFenceSys (threadCtx 0) layout).next
        (.ok (Cursor.start frame [loopStmt])) (.single default)) =
      some (.thread cta 0 0, .fence .plain, .noValue) := by
  rfl'

/-- `Nested.threadLaunchAtWithFenceSys` program dispatch & `FootprintSound` instantiation for
a `T.serial` loop containing `T.fence_sys()`. -/
theorem threadLaunchAt_loop_fence_sys (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (a : ScaleArgs) (h : threads a.threadAgent = some a)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a' p, threads actor = some a' → pc = .ok p → Expr.Scoped a'.threadAgent p.names) :
    let loopStmt : Statement := .loop [`i] `T.serial [.pos (.integer 2)] [fenceSysStmt]
    (Nested.threadLaunchAtWithFenceSys plan env σ threads [loopStmt] []).program a.threadAgent =
      Unroll.programWithFenceSys a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) ∧
    (((Nested.threadLaunchAtWithFenceSys plan env σ threads [loopStmt] []).program actor).segment
      pc).FootprintSound :=
  ⟨Nested.threadLaunchAtWithFenceSys_program h,
   Nested.threadLaunchAtWithFenceSys_footprints actor pc hs⟩

/-! ## Symbolic Metatheorem Instantiations -/

/-- W6 no-`SyncEdge` (both sides) and `Dist.CASGroup` instantiation for `T.fence_sys()` and
`T.fence_gpu()` on an arbitrary cursor `q` and arbitrary issuing agent `a`. -/
theorem w6_no_syncEdge_and_casGroup (q : Cursor) (a : Agent) (reach : ShmemReach) (p : Addr)
    (other : Agent × Event) :
    (∃ k, q.resolveFenceSys `T.fence_sys a [] =
      .ok (.emitGroup ⟨a, .fence .plain, .noValue⟩ [] k) ∧
      Dist.CASGroup ⟨a, .fence .plain, .noValue⟩ [] ∧
      ¬ Dist.SyncEdge reach p (a, .fence .plain) other ∧
      ¬ Dist.SyncEdge reach p other (a, .fence .plain)) ∧
    (∃ k, q.resolveFenceSys `T.fence_gpu a [] =
      .ok (.emitGroup ⟨a, .fence .plain, .noValue⟩ [] k) ∧
      Dist.CASGroup ⟨a, .fence .plain, .noValue⟩ [] ∧
      ¬ Dist.SyncEdge reach p (a, .fence .plain) other ∧
      ¬ Dist.SyncEdge reach p other (a, .fence .plain)) := by
  have hsys : q.resolveFenceSys `T.fence_sys a [] =
      .ok (.emitGroup ⟨a, .fence .plain, .noValue⟩ [] fun _ => .ok q) := rfl
  have hgpu : q.resolveFenceSys `T.fence_gpu a [] =
      .ok (.emitGroup ⟨a, .fence .plain, .noValue⟩ [] fun _ => .ok q) := rfl
  obtain ⟨-, hcas1, -, hno1⟩ := Cursor.resolveFenceSys_no_syncEdge hsys
  obtain ⟨-, hcas2, -, hno2⟩ := Cursor.resolveFenceSys_no_syncEdge hgpu
  exact ⟨⟨_, hsys, hcas1, (hno1 reach p other).1, (hno1 reach p other).2⟩,
         ⟨_, hgpu, hcas2, (hno2 reach p other).1, (hno2 reach p other).2⟩⟩

/-- Launch-level `FootprintSound` instantiation across `Cursor`, `Nested`, and `Unroll`. -/
theorem footprint_sound_all_layers (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names)
    (w : Worker) (haw : AllocsScoped w) (l : Addr → Option Frontend.SignalRegion.Reading)
    (hsw : ∀ p, pc = .ok p → Expr.Scoped w.agent p.names) :
    ((Cursor.programWithFenceSys w l).segment pc).FootprintSound ∧
    (((Nested.threadLaunchWithFenceSys env σ threads body signals).program actor).segment
      pc).FootprintSound ∧
    (((Unroll.threadLaunchWithFenceSys env σ threads body signals).program actor).segment
      pc).FootprintSound :=
  ⟨Cursor.programWithFenceSys_sound haw l pc hsw,
   Nested.threadLaunchWithFenceSys_footprints_lib actor pc
     (fun a _ => contractsSoundAt_libraryAt a.worker) hs,
   Unroll.threadLaunchWithFenceSys_footprints actor pc hs⟩

/-- Symbolic `Cursor.programWithFenceSys_frame` instantiation at default library. -/
theorem cursor_frame_witness (ctx : Worker) (ha : AllocsScoped ctx)
    (l : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hs : Expr.Scoped ctx.agent p.names) (σ τ σ' : DistState)
    (hrun : ((Cursor.programWithFenceSys ctx l).segment (.ok p)).run σ = some τ)
    (hag : DistState.AgreesOn (((Cursor.programWithFenceSys ctx l).segment (.ok p)).reads σ) σ σ')
    (hl : DistState.SameLocal ctx.agent σ σ') :
    (∀ addr, addr ∉ ((Cursor.programWithFenceSys ctx l).segment (.ok p)).writes σ →
      τ.cell addr = σ.cell addr) ∧
    (Cursor.programWithFenceSys ctx l).next (.ok p) σ' =
      (Cursor.programWithFenceSys ctx l).next (.ok p) σ := by
  have h := Cursor.programWithFenceSys_frame (contractsSoundAt_libraryAt ctx) ha hs hrun hag hl
  exact ⟨h.1, h.2.2⟩

/-- Cursor invariants (`keeps`, `readFree`, `scoped`) instantiated for `T.fence_sys()`. -/
theorem cursor_invariants_witness (ctx : Context) (q : Cursor) (a : Agent)
    (hrf : Cursor.ReadFreeCode ctx q.signals (fenceSysStmt :: q.todo))
    (hscoped : Expr.Scoped a q.names) :
    Cursor.Conts (fun q' => Cursor.KeepsSignals q q' ∧ q' = q)
      (.emitGroup ⟨a, .fence .plain, .noValue⟩ [] fun _ => .ok q) ∧
    Cursor.Conts (Cursor.ReadFree ctx)
      (.emitGroup ⟨a, .fence .plain, .noValue⟩ [] fun _ => .ok q) ∧
    Cursor.Conts (fun q' => Expr.Scoped a q'.names)
      (.emitGroup ⟨a, .fence .plain, .noValue⟩ [] fun _ => .ok q) := by
  have h : q.resolveFenceSys `T.fence_sys a [] =
      .ok (.emitGroup ⟨a, .fence .plain, .noValue⟩ [] fun _ => .ok q) := rfl
  exact ⟨Cursor.resolveFenceSys_keeps h,
         Cursor.resolveFenceSys_readFree hrf h,
         Cursor.resolveFenceSys_scoped hscoped h⟩

/-- Exact frozen-program agreement across `Cursor`, `Nested`, and `Unroll` on a loop-bearing
program with no `T.fence_sys` / `T.fence_gpu` (demonstrating no extra loop-exclusion hypothesis). -/
theorem frozen_agreement_with_loop (ctx : Worker) (l : Addr → Option Frontend.SignalRegion.Reading)
    (f : Expr.Frame) (signals : List Name) (σ : DistState) :
    let loopNoFence : Statement :=
      .loop [`i] `T.serial [.pos (.integer 2)] [.branch (.boolean Bool.true) [z1] [stStmt `idx0 1]]
    let p : Cursor := Cursor.start f [loopNoFence] signals
    (Cursor.programWithFenceSys ctx l).segment (.ok p) = (Cursor.program ctx l).segment (.ok p) ∧
    (Cursor.programWithFenceSys ctx l).next (.ok p) σ = (Cursor.program ctx l).next (.ok p) σ ∧
    (Nested.programWithFenceSys ctx l).segment (.ok p) = (Nested.program ctx l).segment (.ok p) ∧
    (Nested.programWithFenceSys ctx l).next (.ok p) σ = (Nested.program ctx l).next (.ok p) σ ∧
    (Unroll.programWithFenceSys ctx l).segment (.ok p) = (Unroll.program ctx l).segment (.ok p) ∧
    (Unroll.programWithFenceSys ctx l).next (.ok p) σ = (Unroll.program ctx l).next (.ok p) σ := by
  let loopNoFence : Statement :=
    .loop [`i] `T.serial [.pos (.integer 2)] [.branch (.boolean Bool.true) [z1] [stStmt `idx0 1]]
  let p : Cursor := Cursor.start f [loopNoFence] signals
  have hnf : FenceSysCut.noFenceList p.todo := by
    refine ⟨⟨⟨⟨trivial, trivial⟩, ⟨⟨by decide, by decide⟩, trivial⟩⟩, trivial⟩, trivial⟩
  have hc := Cursor.programWithFenceSys_eq_program ctx l (p := p) (h := hnf)
  have hn := Nested.programWithFenceSys_eq_program ctx l (p := p) (h := hnf)
  have hu := Unroll.programWithFenceSys_eq_program ctx l (p := p) (h := hnf)
  exact ⟨hc.1, hc.2 σ, hn.1, hn.2 σ, hu.1, hu.2 σ⟩

/-! ## Negative Controls (Exact Fail-Closed Error Strings) -/

noncomputable def cutOf (s : Statement) (a : Agent := .thread cta 0 0) : Except String Unit :=
  match (Cursor.start frame [] [`signal_buf]).resolveCutWithFenceSys s a layout with
  | .ok (.emitGroup _ [] _) => .ok ()
  | .ok _ => .error "not one event"
  | .error e => .error e

/-- Negative control 1: `T.fence_sys(0)` positional argument is refused fail-closed. -/
theorem neg_fence_sys_pos_arg :
    cutOf (.invoke `T.fence_sys [.pos (.integer 0)]) = .error "fence_sys takes no arguments" ∧
    FenceSysCut.fenceEvent `T.fence_sys (.thread cta 0 0) [.pos (.integer 0)] =
      .error "fence_sys takes no arguments" := by
  exact ⟨by rfl', rfl⟩

/-- Negative control 2: `T.fence_sys(scope="sys")` keyword argument is refused fail-closed. -/
theorem neg_fence_sys_kw_arg :
    cutOf (.invoke `T.fence_sys [.keyword `scope (.string "sys")]) =
      .error "fence_sys takes no arguments" ∧
    FenceSysCut.fenceEvent `T.fence_sys (.cta cta) [.keyword `scope (.string "sys")] =
      .error "fence_sys takes no arguments" := by
  exact ⟨by rfl', rfl⟩

/-- Negative control 3: `T.fence_gpu(1)` positional argument is refused fail-closed. -/
theorem neg_fence_gpu_pos_arg :
    cutOf (.invoke `T.fence_gpu [.pos (.integer 1)]) = .error "fence_gpu takes no arguments" ∧
    FenceSysCut.fenceEvent `T.fence_gpu (.thread cta 0 1) [.pos (.integer 1)] =
      .error "fence_gpu takes no arguments" := by
  exact ⟨by rfl', rfl⟩

/-- Negative control 4: `T.fence_gpu(scope="gpu")` keyword argument is refused fail-closed. -/
theorem neg_fence_gpu_kw_arg :
    cutOf (.invoke `T.fence_gpu [.keyword `scope (.string "gpu")]) =
      .error "fence_gpu takes no arguments" ∧
    FenceSysCut.fenceEvent `T.fence_gpu (.cta cta) [.keyword `scope (.string "gpu")] =
      .error "fence_gpu takes no arguments" := by
  exact ⟨by rfl', rfl⟩

/-! ## Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.top_fence_sys_thread
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.top_fence_gpu_thread
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.top_fences_cta
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.cursor_program_fences
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.p2p_st_fence_st_trace
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.nested_branch_fence_sys
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.unroll_loop_fence_sys
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.unroll_loop_branch_fence_sys
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.threadLaunchAt_loop_fence_sys
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.w6_no_syncEdge_and_casGroup
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.footprint_sound_all_layers
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.cursor_frame_witness
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.cursor_invariants_witness
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.frozen_agreement_with_loop
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.neg_fence_sys_pos_arg
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.neg_fence_sys_kw_arg
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.neg_fence_gpu_pos_arg
#axiomsClean VeriTile.Tests.TileScaleCursorFenceSys.neg_fence_gpu_kw_arg

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorFenceSys.p2p_st_fence_st_trace:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorFenceSys.p2p_st_fence_st_trace

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorFenceSys.w6_no_syncEdge_and_casGroup:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorFenceSys.w6_no_syncEdge_and_casGroup

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleCursorFenceSys.frozen_agreement_with_loop:
  none
-/
#guard_msgs in #print_trust_assumptions VeriTile.Tests.TileScaleCursorFenceSys.frozen_agreement_with_loop

/--
info: Trust assumptions used by Cursor.resolveFenceSys_no_syncEdge:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.resolveFenceSys_no_syncEdge

/--
info: Trust assumptions used by Cursor.programWithFenceSys_frame:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.programWithFenceSys_frame

/--
info: Trust assumptions used by Unroll.programWithFenceSys_eq_program:
  none
-/
#guard_msgs in #print_trust_assumptions Unroll.programWithFenceSys_eq_program

end VeriTile.Tests.TileScaleCursorFenceSys
