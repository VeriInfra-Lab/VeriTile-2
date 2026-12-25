import bench.tilelang.deepep_v1.GeneratedK27Launch
import bench.tilelang.deepep_v1.ReachWrap

/-! # #2597 K27: the reachable-state wrapper of the generated launch (owner option (d))

UNSIGNED, CANDIDATE, NO CLAIM. Owner list 81 item 14 chose option (d) for K24: a wrapper launch
plus a simulation from generated runs to wrapper runs, with no change to signed definitions.
This module applies the same construction (`ReachWrap.wrapLaunch`) to the generated K27 launch
`genK27Launch`. No `SoundLaunch`, `Safe`, `Completes` or `ImplementsAll` fact about either launch
is claimed here.

- `k27WrapLaunch`: the generated K27 launch over its reachable program states.
- `k27Wrap_run_sim`, `k27Wrap_run_rev_initial`: the simulation in both directions between runs
  of the wrapper and runs of `genK27Launch` from the initial configurations.
- `genK27_localNext`, `k27Wrap_localNext`: the `localNext` field, for every fill plan.
- `genK27_start_some`, `genK27_pidLength`, `k27Wrap_pidLength_field`: the `pidLength` field,
  under the environment premise `K27GridRank` (each rank's grid has one dimension).
- `k27Wrap_soundLaunch_of`: `SoundLaunch` of the wrapper from the five remaining obligations on
  the generated launch (`footprints` and `groups` at reachable states, and the three run fields).

Open for the remaining fields (`footprints` and `groups` at reachable states, `nestedPath`,
`uniqueThreadPath`, `rosters`): the clear-arm thread run (the K24 `genK24P_thread_run` analogue),
and the scan arm, which the walk refuses at `DC:52` (`genK27_dc52_refused`), so every scan
thread's segment there is the failing segment. -/

namespace VeriTile.Bench.DeepEP.GeneratedK27Wrap
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK27 VeriTile.Bench.DeepEP.ReachWrap

/-! ## `localNext` of the generated launch -/

theorem sameLocal_symm' {a : Agent} {σ τ : DistState} (h : DistState.SameLocal a σ τ) :
    DistState.SameLocal a τ σ := by
  unfold DistState.SameLocal at *
  rw [← h]

/-- **`localNext` of the nested-site program** (`Nested.next_determine_lib`, with the failing walk
failing in every state that agrees on its reads). -/
theorem nested_nextLocal {ctx : Worker} {lib : Ops.Library} (hk : ContractsSoundAt ctx lib)
    (ha : AllocsScoped ctx) (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (Nested.program ctx layout lib).NextLocal := by
  intro pc σ τ hag hl
  cases pc with
  | error e => rfl
  | ok p =>
    have hag' : DistState.AgreesOn ((Nested.walk ctx layout p lib).reads (p.frame σ)) σ τ := hag
    have hl' : DistState.SameLocal ctx.agent σ τ := hl
    cases hr : (Nested.walk ctx layout p lib).run (p.frame σ) with
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      exact (Nested.next_determine_lib hk ha hag' hl' hr).symm
    | error e =>
      have hτ : ∀ g, (Nested.walk ctx layout p lib).run (p.frame τ) ≠ .ok g := by
        intro g hg
        have hS := (Nested.walk_sound_lib hk ha layout p).fx
        have hr' := (hS.determine (p.frame σ) τ hag' hl').1
        obtain ⟨-, -, hrun⟩ := hS.determine (p.frame τ) σ (fun q hq => by
            have hq' : q ∈ (Nested.walk ctx layout p lib).fx.reads (p.frame σ) := by
              rw [← hr']; exact hq
            exact (hag' q hq').symm) (sameLocal_symm' hl')
        obtain ⟨υ, hυ, -⟩ := hrun g.1 (by show Prod.fst <$> _ = _; rw [hg]; rfl)
        change Prod.fst <$> (Nested.walk ctx layout p lib).run (p.frame σ) = _ at hυ
        rw [hr] at hυ
        cases hυ
      cases hτr : (Nested.walk ctx layout p lib).run (p.frame τ) with
      | ok g => exact absurd hτr (hτ g)
      | error e' =>
        show ((Nested.walk ctx layout p lib).run (p.frame σ) >>= _).toOption.getD VeriTile.Dist.Next.finish =
          ((Nested.walk ctx layout p lib).run (p.frame τ) >>= _).toOption.getD VeriTile.Dist.Next.finish
        rw [hr, hτr]; rfl

/-- Only the `T` threads of each of the `C + 1` CTAs of each rank, under their own warp index,
start. -/
theorem genK27_start_some {plan : Ops.FillPlan} {env : Dist.Launch Unit} {σ₀ : DistState}
    {N C M : Nat} {a : Agent} {pc : Except String Cursor}
    (h : (genK27Launch plan env σ₀ N C M).start a = some pc) :
    ∃ r b tx, r < N ∧ b ≤ C ∧ tx < threadsOf N ∧ a = genAgent r b tx := by
  rw [genK27Launch, Nested.threadLaunchAt_start (genK27_uniform N C M)] at h
  simp only [Scale.threadLaunchAt, threadLaunch, Option.map_eq_some_iff] at h
  obtain ⟨x, hx, -⟩ := h
  obtain ⟨r, b, tx, hr, hb, htx, rfl, -⟩ := genThreads_some hx
  exact ⟨r, b, tx, hr, hb, htx, rfl⟩

/-- **`localNext` of the generated launch**, for every fill plan. -/
theorem genK27_localNext (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N C M : Nat) : ∀ a, ((genK27Launch plan env σ₀ N C M).program a).NextLocal := by
  intro a
  simp only [genK27Launch, Nested.threadLaunchAt, Nested.threadLaunch]
  split
  · rename_i args hargs
    split
    · obtain ⟨r, b, tx, -, -, -, rfl, rfl⟩ := genThreads_some hargs
      exact nested_nextLocal (contractsSoundAt_threadLibraryAt _ plan) (thread_allocsScoped _ _ _) _
    · intro _ _ _ _ _; rfl
  · intro _ _ _ _ _; rfl

/-- Environment premise (named, not proved): the grid of every rank `r < N` has one dimension,
as `T.Kernel(num_channels + 1, ...)` gives. -/
def K27GridRank (env : Dist.Launch Unit) (N : Nat) : Prop := ∀ r, r < N → env.gridRank r = 1

/-- **`pidLength` of the generated launch**, under `K27GridRank`. -/
theorem genK27_pidLength (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N C M : Nat} (hg : K27GridRank env N) :
    ∀ a c, ((genK27Launch plan env σ₀ N C M).start a).isSome → a.cta? = some c →
      c.pid.length = (genK27Launch plan env σ₀ N C M).gridRank c.rank := by
  intro a c hs hc
  obtain ⟨pc, hpc⟩ := Option.isSome_iff_exists.mp hs
  obtain ⟨r, b, tx, hr, -, -, rfl⟩ := genK27_start_some hpc
  simp only [genAgent, Agent.cta?, Option.some.injEq] at hc
  subst hc
  exact (hg r hr).symm

/-! ## The wrapper -/

-- The start of `genK27Launch` matches on `uniformCheck`, which `whnf` would evaluate.
attribute [local irreducible] genK27Launch

/-- CANDIDATE. **The K27 wrapper launch**: `genK27Launch` over its reachable program states. -/
noncomputable abbrev k27WrapLaunch (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N C M : Nat) : Launch (RPC (genK27Launch plan env σ₀ N C M)) :=
  wrapLaunch (genK27Launch plan env σ₀ N C M)

/-- CANDIDATE. **Generated-to-wrapper simulation**: every run of the generated launch from its
initial configuration is a run of the wrapper with the same schedule, ending in a related
configuration (same machine). -/
theorem k27Wrap_run_rev_initial (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N C M : Nat) {σ : DistState} {xs : Schedule} {f' : Config (Except String Cursor)}
    (run : Run (genK27Launch plan env σ₀ N C M) ((genK27Launch plan env σ₀ N C M).initial σ) xs f') :
    ∃ f, Run (k27WrapLaunch plan env σ₀ N C M) ((k27WrapLaunch plan env σ₀ N C M).initial σ) xs f ∧
      CfgRel (genK27Launch plan env σ₀ N C M) f f' :=
  wrap_run_rev_initial (genK27Launch plan env σ₀ N C M) run

/-- CANDIDATE. **Wrapper-to-generated simulation**: every wrapper run from its initial
configuration is a run of the generated launch with the same schedule and machine. -/
theorem k27Wrap_run_sim (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N C M : Nat) {σ : DistState} {xs : Schedule} {f : Config (RPC (genK27Launch plan env σ₀ N C M))}
    (run : Run (k27WrapLaunch plan env σ₀ N C M) ((k27WrapLaunch plan env σ₀ N C M).initial σ) xs f) :
    ∃ f', Run (genK27Launch plan env σ₀ N C M) ((genK27Launch plan env σ₀ N C M).initial σ) xs f' ∧
      CfgRel (genK27Launch plan env σ₀ N C M) f f' :=
  wrap_run_sim (L := genK27Launch plan env σ₀ N C M) (wrap_initial_rel _ σ) run

/-- CANDIDATE. **`localNext` for the wrapper.** -/
theorem k27Wrap_localNext (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N C M : Nat) : ∀ a, ((k27WrapLaunch plan env σ₀ N C M).program a).NextLocal :=
  wrap_localNext (L := genK27Launch plan env σ₀ N C M) (genK27_localNext plan env σ₀ N C M)

/-- CANDIDATE. **`pidLength` for the wrapper**, under `K27GridRank`. -/
theorem k27Wrap_pidLength (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N C M : Nat} (hg : K27GridRank env N) :
    ∀ a c, ((k27WrapLaunch plan env σ₀ N C M).start a).isSome → a.cta? = some c →
      c.pid.length = env.gridRank c.rank := by
  intro a c hs hc
  rw [wrap_start_isSome (genK27Launch plan env σ₀ N C M) a] at hs
  obtain ⟨pc, hpc⟩ := Option.isSome_iff_exists.mp hs
  obtain ⟨r, b, tx, hr, -, -, rfl⟩ := genK27_start_some hpc
  simp only [genAgent, Agent.cta?, Option.some.injEq] at hc
  subst hc
  exact (hg r hr).symm

/-- The wrapper's grid ranks are the environment's. -/
theorem k27Wrap_gridRank (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    (N C M : Nat) : (k27WrapLaunch plan env σ₀ N C M).gridRank = env.gridRank := by
  unfold k27WrapLaunch wrapLaunch genK27Launch
  rfl

/-- CANDIDATE. **The `pidLength` field of `SoundLaunch` for the wrapper**, under `K27GridRank`. -/
theorem k27Wrap_pidLength_field (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N C M : Nat} (hg : K27GridRank env N) :
    ∀ a c, ((k27WrapLaunch plan env σ₀ N C M).start a).isSome → a.cta? = some c →
      c.pid.length = (k27WrapLaunch plan env σ₀ N C M).gridRank c.rank := by
  rw [k27Wrap_gridRank]
  exact k27Wrap_pidLength plan env σ₀ hg

/-- CANDIDATE. **What remains for `SoundLaunch` of the K27 wrapper.** Under `K27GridRank`, the
wrapper is a `SoundLaunch` once the generated launch has sound footprints and singleton groups at
its reachable states and the three run fields; `localNext` and `pidLength` are discharged. -/
theorem k27Wrap_soundLaunch_of (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N C M : Nat} (hg : K27GridRank env N)
    (hfp : ∀ a pc, PCReach (genK27Launch plan env σ₀ N C M) a (.ready pc) →
      (((genK27Launch plan env σ₀ N C M).program a).segment pc).FootprintSound)
    (hgr : ∀ a h t k, PCReach (genK27Launch plan env σ₀ N C M) a (.waiting h t k) →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor.within a)
    (hn : ∀ s sched f, Run (genK27Launch plan env σ₀ N C M)
        ((genK27Launch plan env σ₀ N C M).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ a, x.program? = some a → y.program? = some a →
        x.owner.within y.owner ∨ y.owner.within x.owner)
    (hu : ∀ s sched f, Run (genK27Launch plan env σ₀ N C M)
        ((genK27Launch plan env σ₀ N C M).initial s) sched f →
      ∀ x ∈ f.history, ∀ y ∈ f.history, ∀ c g t, x.owner = .thread c g t →
        y.owner = .thread c g t → ∀ a b, x.program? = some a → y.program? = some b → a = b)
    (hr : ∀ s sched f, Run (genK27Launch plan env σ₀ N C M)
        ((genK27Launch plan env σ₀ N C M).initial s) sched f →
      RosterDiscipline (genK27Launch plan env σ₀ N C M) f.trace) :
    SoundLaunch (k27WrapLaunch plan env σ₀ N C M) :=
  ⟨wrap_localNext (L := genK27Launch plan env σ₀ N C M) (genK27_localNext plan env σ₀ N C M),
    wrap_footprints hfp, k27Wrap_pidLength_field plan env σ₀ hg, wrap_groups hgr,
    wrap_nestedPath hn, wrap_uniqueThreadPath hu, wrap_rosters hr⟩

#axiomsClean nested_nextLocal
#axiomsClean genK27_start_some
#axiomsClean genK27_localNext
#axiomsClean genK27_pidLength
#axiomsClean k27Wrap_run_rev_initial
#axiomsClean k27Wrap_run_sim
#axiomsClean k27Wrap_localNext
#axiomsClean k27Wrap_pidLength
#axiomsClean k27Wrap_gridRank
#axiomsClean k27Wrap_pidLength_field
#axiomsClean k27Wrap_soundLaunch_of

#print axioms k27Wrap_run_rev_initial
#print axioms k27Wrap_run_sim
#print axioms k27Wrap_localNext
#print axioms k27Wrap_pidLength
#print axioms k27Wrap_soundLaunch_of

end VeriTile.Bench.DeepEP.GeneratedK27Wrap
