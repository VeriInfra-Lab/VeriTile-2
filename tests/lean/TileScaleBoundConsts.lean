import VeriTile.TileLang.Scale.BoundConsts
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! #2804 P9 tests: the bound start frame `ScaleArgs.toExecFrameBound` and `Scale.bindLaunch`.

- **K22-shaped arguments.** Valid arguments with the reference's one grid binder `bx` and the
  K22 captures (`threads = 256`, `experts_per_sm = 4`, `ranks_per_sm = 8`, `num_experts`,
  `num_ranks`, the `K22Consts` values). On the bound frame each of the five frame names of
  `K22FrameCaptures` looks up to its capture, so the frame form of `K22FrameCaptures` holds
  together with `K22Consts`; on the unbound `toExecFrame` frame `threads` is unbound, the
  obstruction of `k22FrameCaptures_false` and `k22Count2Prem_false` (#2597 round 17).
- **The launch.** `bindLaunch` over `Scale.threadLaunch` starts the participant at the bound frame.
- **Controls.** An assignment to a capture is refused on the bound frame; a non-integer capture and a
  reserved lowering name are not bound. -/

namespace VeriTile.Tests.TileScaleBoundConsts
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale

/-- The capture values of `K22Consts` (`DL:69–71`), plus two factory arguments. -/
def k22Captures : List (Name × Expr.Scalar) :=
  [(`threads, .integer 256), (`experts_per_sm, .integer 4), (`ranks_per_sm, .integer 8),
    (`num_experts, .integer 32), (`num_ranks, .integer 8)]

/-- The five frame names of `K22FrameCaptures`. -/
def k22FrameNames : List Name := [`threads, `experts_per_sm, `num_experts, `ranks_per_sm, `num_ranks]

/-- K22-shaped arguments: one rank, grid `[2]` with binder `bx`, CTA 1, thread 5 of 256. -/
def args : ScaleArgs :=
  { rank := 0, numRanks := 1, cta := ⟨0, [1]⟩, grid := [2], binders := [`bx],
    threads := [256, 1, 1], threadCoord := [5, 0, 0], support := Ops.supportConservative,
    consts := k22Captures }

def state1 : DistState := DistState.single default

#guard args.valid
#guard state1.numRanks == 1

theorem args_valid : args.Valid := (ScaleArgs.valid_iff args).1 (by decide)

theorem toExecFrame_ok : ∃ f, args.toExecFrame state1 none = .ok f := ⟨_, rfl⟩

theorem toExecFrameBound_ok : ∃ g, args.toExecFrameBound state1 none = .ok g := ⟨_, rfl⟩

/-- **P9 on K22-shaped arguments.** The bound frame binds the five frame names to their captures
(the frame form of `K22FrameCaptures`), the captures are the `K22Consts` values, and `bx` is the
CTA's coordinate. -/
theorem bound_frame_captures {g : Expr.Frame} (hg : args.toExecFrameBound state1 none = .ok g) :
    (∀ n ∈ k22FrameNames, g.names.lookup n = args.consts.lookup n) ∧
      args.consts.lookup `threads = some (.integer 256) ∧
      args.consts.lookup `experts_per_sm = some (.integer 4) ∧
      args.consts.lookup `ranks_per_sm = some (.integer 8) ∧
      g.names.lookup `bx = some (.integer 1) := by
  have hc : ∀ n ∈ k22FrameNames, ∃ v, args.consts.lookup n = some (.integer v) ∧
      n ∉ args.binders ∧ args.tensors.lookup n = none ∧ isLoweringName n = Bool.false := by
    intro n hn
    simp only [k22FrameNames, List.mem_cons, List.not_mem_nil, or_false] at hn
    rcases hn with rfl | rfl | rfl | rfl | rfl <;> exact ⟨_, rfl, by decide, rfl, rfl⟩
  refine ⟨fun n hn => ?_, rfl, rfl, rfl, ?_⟩
  · obtain ⟨v, hv, hb, ht, hr⟩ := hc n hn
    rw [hv]; exact toExecFrameBound_lookup_const hg hb ht hv hr
  · obtain ⟨f, hf, -⟩ := toExecFrameBound_spec hg
    exact toExecFrameBound_lookup_of_some hf hg (ScaleArgs.toExecFrame_lookup_binder hf (i := 0) (by decide))

/-- `K22Count2Prem.hth'` on the bound frame: `threads = 256`. -/
theorem bound_threads {g : Expr.Frame} (hg : args.toExecFrameBound state1 none = .ok g) :
    g.names.lookup `threads = some (.integer 256) := by
  have := (bound_frame_captures hg).1 `threads (by simp [k22FrameNames]); rw [this]; rfl

/-- Control: the unbound frame does not bind `threads` (the round-17 obstruction). -/
theorem unbound_threads {f : Expr.Frame} (hf : args.toExecFrame state1 none = .ok f) :
    f.names.lookup `threads = none := by
  unfold ScaleArgs.toExecFrame at hf
  simp only [show args.valid = Bool.true by decide, show (args.numRanks != state1.numRanks) = Bool.false by decide,
    Bool.not_true, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hf
  subst hf; rfl

/-- The launch's only participant. -/
noncomputable def participants : Agent → Option ScaleArgs := fun t =>
  if t = args.threadAgent then some args else none

theorem participants_self : participants args.threadAgent = some args := if_pos rfl

/-- The launch: `bindLaunch` over `Scale.threadLaunch` starts the participant at the bound frame. -/
theorem launch_start (env : Dist.Launch Unit) (body : List Statement) {p : Cursor}
    (hp : args.initialCursor state1 body [] none = .ok p) :
    ∃ g, args.toExecFrameBound state1 none = .ok g ∧
      (bindLaunch participants (threadLaunch env state1 participants body [])).start
          args.threadAgent = some (.ok (p.bindConsts args.boundConsts)) ∧
      (p.bindConsts args.boundConsts).names.lookup `threads = some (.integer 256) := by
  obtain ⟨g, hg, hs, hn, -⟩ := bindLaunch_start_frame (L := threadLaunch env state1 participants body [])
    participants_self (threadLaunch_start participants_self) hp
  exact ⟨g, hg, hs, by rw [hn]; exact bound_threads hg⟩

/-! ## Controls -/

-- An assignment to a capture is refused on the bound frame, as `Program.bind` refuses it.
#guard match args.toExecFrameBound state1 none with
  | .ok g => g.fixed.contains `threads && g.fixed.contains `num_ranks
  | .error _ => Bool.false

-- A non-integer capture and a reserved lowering name are not bound.
#guard (({ args with consts := [(`r, .boolean Bool.true), (`w, .int64 3),
    (Name.mkSimple "#threads", .integer 3), (`n, .integer 7)] } : ScaleArgs).boundConsts.map
    Prod.fst) == [`n]

#axiomsClean bound_frame_captures
#axiomsClean bound_threads
#axiomsClean unbound_threads
#axiomsClean launch_start
#axiomsClean VeriTile.TileLang.Scale.toExecFrameBound_lookup_const
#axiomsClean VeriTile.TileLang.Scale.toExecFrameBound_lookup_of_some
#axiomsClean VeriTile.TileLang.Scale.bindLaunch_start_frame
#axiomsClean VeriTile.TileLang.Scale.Cursor.bindConsts_scoped

end VeriTile.Tests.TileScaleBoundConsts
