import bench.tilelang.deepep_v1.GeneratedK22Correct
import bench.tilelang.deepep_v1.ReachWrap

/-! # K22 runs with reachable program states (#2597)

UNSIGNED. Owner list 85 supplement item 4. This is a separate launch. No change to the
candidate `GenK22Correct` or to the meaning of `SoundLaunch`. Every source-side run below
is a run of the generated program, not a run of the hand model. The wrapper carries
`PCReach` but the arguments about stuck segments use only actual runs from the pinned input.
-/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22Wrapper

open VeriTile.Dist VeriTile.TileLang
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22Correct
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer

abbrev Tokens := Fin 64 → Fin 8 → Int

/-- The generated nine-CTA table, both compiler barriers and the rank clear barrier. -/
noncomputable def generated (tk : Tokens) (env : Launch Unit) :=
  genLaunchC (k22WEnvR env) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear

/-- Reachability certificates are part of the program state, not premises of the caller. -/
noncomputable def k22WrapLaunch (tk : Tokens) (env : Launch Unit) :=
  wrapLaunch (generated tk env)

/-- Any generated schedule lifts in full, including the same memory, history and pending
transfers. Completion agrees in both directions. This does not assume a complete input run. -/
theorem k22_to_wrap_sim (tk : Tokens) (env : Launch Unit) {xs : Schedule}
    {g : Config (Except String Scale.Cursor)}
    (r : Run (generated tk env) ((generated tk env).initial (k22WMemTk tk)) xs g) :
    ∃ w, Run (k22WrapLaunch tk env) ((k22WrapLaunch tk env).initial (k22WMemTk tk)) xs w ∧
      CfgRel (generated tk env) w g ∧ w.mem = g.mem ∧ w.history = g.history ∧
      w.pending = g.pending ∧ (Complete w ↔ Complete g) := by
  obtain ⟨w, rw, he⟩ := wrap_run_rev_initial _ r
  exact ⟨w, rw, he, congrArg Machine.mem he.1, congrArg Machine.history he.1,
    congrArg Machine.pending he.1, wrap_complete he, wrap_complete_rev he⟩

/-- Lift a suffix at the current wrapper PC. Replaying the generated prefix with a
different wrapper endpoint would not establish this result. -/
theorem wrap_prefix {P : Type} {l : Launch P} {m : DistState}
    (h : CanCompleteFromEveryPrefix l m) :
    CanCompleteFromEveryPrefix (wrapLaunch l) m := by
  intro xs w r
  obtain ⟨g, rg, he⟩ := wrap_run_sim (wrap_initial_rel l m) r
  obtain ⟨ys, f, rf, hf⟩ := h xs g rg
  obtain ⟨v, rv, hv, _⟩ := wrap_run_rev he (wrap_run_own (wrap_initial_own l m) r) rf
  exact ⟨ys, v, rv, wrap_complete_rev hv hf⟩

theorem k22_wrap_drf (tk : Tokens)
    (hrng : ∀ t j, -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Launch Unit) (initH : DistState) (hc : LoweredAllocs k22WCfg)
    (hesc : K22EscapeLabels) (hDL : GeneratedLayout.DL135StepScoped) :
    DRF (k22WrapLaunch tk env) (k22WMemTk tk) :=
  wrap_drf (k22_generated_drf tk hrng env initH hc hesc hDL)

/-- Faults of a wrapper run can only be failed generated segment evaluations on some
matching run. The reverse implication also holds, so wrapping cannot hide a stuck PC. -/
theorem k22_wrap_fault_iff (tk : Tokens)
    (hrng : ∀ t j, -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Launch Unit) (initH : DistState) (hc : LoweredAllocs k22WCfg)
    (hesc : K22EscapeLabels) (hDL : GeneratedLayout.DL135StepScoped)
    {xs : Schedule} {w : Config (RPC (generated tk env))}
    (r : Run (k22WrapLaunch tk env) ((k22WrapLaunch tk env).initial (k22WMemTk tk)) xs w) :
    Fault (k22WrapLaunch tk env) w ↔
      ∃ g, Run (generated tk env) ((generated tk env).initial (k22WMemTk tk)) xs g ∧
        CfgRel (generated tk env) w g ∧ ∃ a p, g.pc a = some (.ready (.ok p)) ∧
          (((generated tk env).program a).segment (.ok p)).run g.mem = none := by
  constructor
  · intro hf
    obtain ⟨g, rg, he⟩ := wrap_run_sim (wrap_initial_rel (generated tk env) (k22WMemTk tk)) r
    exact ⟨g, rg, he, (k22_fault_segment tk hrng env initH hc hesc hDL rg).mp
      (wrap_fault_transfer he (wrap_run_own (wrap_initial_own _ _) r) hf)⟩
  · rintro ⟨g, _, he, a, p, hp, hfail⟩
    obtain ⟨c, hw, hrel⟩ := optionRel_some_r (hp ▸ he.2 a)
    cases c with
    | waiting => exact hrel.elim
    | ready =>
      refine .inl ⟨a, _, hw, ?_, trivial⟩
      rintro ⟨_, stepW⟩
      obtain ⟨_, stepG, _⟩ := wrap_step_sim he stepW
      cases stepG with
      | segment hat code _ _ success =>
        rw [hp] at hat
        cases hat
        rw [code, hfail] at success
        cases success
      | fire hat => rw [hp] at hat; cases hat

#axiomsClean k22_to_wrap_sim
#axiomsClean wrap_prefix
#axiomsClean k22_wrap_drf
#axiomsClean k22_wrap_fault_iff

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22Wrapper
