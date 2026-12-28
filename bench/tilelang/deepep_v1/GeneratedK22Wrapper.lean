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
    (env : Launch Unit) (initH : DistState) :
    DRF (k22WrapLaunch tk env) (k22WMemTk tk) :=
  wrap_drf (k22_generated_drf tk hrng env initH pinnedAllocs pinnedEscape Scale.Nested.dl135StepScoped)

/-- Faults of a wrapper run can only be failed generated segment evaluations on some
matching run. The reverse implication also holds, so wrapping cannot hide a stuck PC. -/
theorem k22_wrap_fault_iff (tk : Tokens)
    (hrng : ∀ t j, -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Launch Unit) (initH : DistState)
    {xs : Schedule} {w : Config (RPC (generated tk env))}
    (r : Run (k22WrapLaunch tk env) ((k22WrapLaunch tk env).initial (k22WMemTk tk)) xs w) :
    Fault (k22WrapLaunch tk env) w ↔
      ∃ g, Run (generated tk env) ((generated tk env).initial (k22WMemTk tk)) xs g ∧
        CfgRel (generated tk env) w g ∧ ∃ a p, g.pc a = some (.ready (.ok p)) ∧
          (((generated tk env).program a).segment (.ok p)).run g.mem = none := by
  constructor
  · intro hf
    obtain ⟨g, rg, he⟩ := wrap_run_sim (wrap_initial_rel (generated tk env) (k22WMemTk tk)) r
    exact ⟨g, rg, he, (k22_fault_segment tk hrng env initH pinnedAllocs pinnedEscape Scale.Nested.dl135StepScoped rg).mp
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

/-- The simulation has an actual nonempty history even before a complete run is known.
This lifts the pinned start-segment witness, without assuming a barrier firing. -/
theorem k22_wrap_nonempty (tk : Tokens)
    (hrng : ∀ t j, -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Launch Unit) (initH : DistState) :
    ∃ xs w, Run (k22WrapLaunch tk env) ((k22WrapLaunch tk env).initial (k22WMemTk tk)) xs w ∧
      w.history ≠ [] := by
  obtain ⟨xs, g, rg, hg⟩ := k22_generated_drf_nonvacuous'.2 tk hrng env initH pinnedAllocs
  obtain ⟨w, rw, _, _, hh, _⟩ := k22_to_wrap_sim tk env rg
  exact ⟨xs, w, rw, hh.symm ▸ hg⟩

private theorem appendRuns {P : Type} {l : Launch P} {s f g : Config P} {xs ys : Schedule}
    (r : Run l s xs f) (t : Run l f ys g) : Run l s (xs ++ ys) g := by
  induction r with
  | nil => exact t
  | cons st _ ih => exact .cons st (ih t)

/-- From every wrapper prefix, some race-free terminal extension exists. The only
alternative to completion is a fault at a ready cursor. In particular, an endpoint
consisting entirely of blocked barrier waits is impossible. -/
theorem k22_wrap_terminal (tk : Tokens)
    (hrng : ∀ t j, -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Launch Unit) (initH : DistState)
    {xs : Schedule} {w : Config (RPC (generated tk env))}
    (r : Run (k22WrapLaunch tk env) ((k22WrapLaunch tk env).initial (k22WMemTk tk)) xs w) :
    ∃ ys v, Run (k22WrapLaunch tk env) w ys v ∧
      (∀ a z, ¬ step (k22WrapLaunch tk env) v a z) ∧
      ¬ DataRace (k22WrapLaunch tk env) v.history ∧
      (Complete v ∨ Fault (k22WrapLaunch tk env) v) := by
  obtain ⟨g, rg, he⟩ := wrap_run_sim (wrap_initial_rel (generated tk env) (k22WMemTk tk)) r
  obtain ⟨ys, f, rf, ht, hd, hf⟩ := k22_terminal_extension tk hrng env initH
    pinnedAllocs pinnedEscape Scale.Nested.dl135StepScoped rg
  obtain ⟨v, rv, hv, _⟩ := wrap_run_rev he (wrap_run_own (wrap_initial_own _ _) r) rf
  have halt : ∀ a z, ¬ step (k22WrapLaunch tk env) v a z := by
    intro a z h
    obtain ⟨z', st, _⟩ := wrap_step_sim hv h
    exact ht a z' st
  refine ⟨ys, v, rv, halt, ?_, ?_⟩
  · rw [show v.history = f.history from congrArg Machine.history hv.1]
    exact hd
  rcases hf with done | fault
  · exact .inl (wrap_complete_rev hv done)
  have allRuns : Run (generated tk env) ((generated tk env).initial (k22WMemTk tk)) (xs ++ ys) f :=
    appendRuns rg rf
  obtain ⟨a, p, hp, _⟩ := (k22_fault_segment tk hrng env initH pinnedAllocs pinnedEscape Scale.Nested.dl135StepScoped allRuns).mp fault
  obtain ⟨c, hw, hrel⟩ := optionRel_some_r (hp ▸ hv.2 a)
  cases c with
  | waiting => exact hrel.elim
  | ready =>
    exact .inr (.inl ⟨a, _, hw, fun ⟨z, hz⟩ => halt (.agent a) z hz, trivial⟩)

#axiomsClean k22_wrap_nonempty
#axiomsClean k22_wrap_terminal

/-- No wrapper run faults, including prefixes before the last barrier releases. -/
theorem k22_wrap_no_fault (tk : Tokens)
    (hrng : ∀ t j, -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Launch Unit) (initH : DistState) :
    ∀ xs w, Run (k22WrapLaunch tk env) ((k22WrapLaunch tk env).initial (k22WMemTk tk)) xs w →
      ¬ Fault (k22WrapLaunch tk env) w :=
  wrap_not_fault (k22_no_fault tk hrng env initH)

/-- Each wrapper prefix has a completing extension. This is existential progress,
without a claim about all infinite schedules or physical termination. -/
theorem k22_wrap_completion (tk : Tokens)
    (hrng : ∀ t j, -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Launch Unit) (initH : DistState) :
    CanCompleteFromEveryPrefix (k22WrapLaunch tk env) (k22WMemTk tk) ∧
    Completes (k22WrapLaunch tk env) (k22WMemTk tk) := by
  obtain ⟨extend, done⟩ := k22_completion tk hrng env initH
  exact ⟨wrap_prefix extend, wrap_completes done⟩

/-- The ordered, cross-thread conflict from the generated DL-85 witness occurs on a
wrapper prefix which is fault-free and has a completing extension. The observation
is made on that prefix, without assuming that every execution visits this pair. -/
theorem k22_wrap_ordered_prefix (tk : Tokens) (hrng : ∀ t j, -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env : Launch Unit) (initH : DistState) :
    let l := k22WrapLaunch tk env
    ∃ xs w, Run l (l.initial (k22WMemTk tk)) xs w ∧ ¬ Fault l w ∧
      (∃ ys v, Run l w ys v ∧ Complete v) ∧
      ∃ i j x y p k k' m m', i < j ∧ w.history[i]? = some x ∧ w.history[j]? = some y ∧
        x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
        ¬ Mode.AtomicFor x.owner y.owner m m' ∧ x.owner ≠ y.owner ∧ HB l w.history p i j := by
  intro l
  obtain ⟨xs, g, rg, pair⟩ := (k22_generated_drf_nonvacuousJoint tk hrng env initH
    pinnedAllocs pinnedEscape Scale.Nested.dl135StepScoped).2
  obtain ⟨w, rw, _, _, hh, _⟩ := k22_to_wrap_sim tk env rg
  refine ⟨xs, w, rw, k22_wrap_no_fault tk hrng env initH xs w rw,
    (k22_wrap_completion tk hrng env initH).1 xs w rw, ?_⟩
  rw [hh]
  exact pair
#axiomsClean k22_wrap_ordered_prefix

#axiomsClean k22_wrap_no_fault
#axiomsClean k22_wrap_completion
#axiomsClean k22_to_wrap_sim
#axiomsClean wrap_prefix
#axiomsClean k22_wrap_drf
#axiomsClean k22_wrap_fault_iff

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22Wrapper
