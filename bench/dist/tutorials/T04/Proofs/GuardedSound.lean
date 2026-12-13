import bench.dist.tutorials.T04.Proofs.GuardedInv

/-! # Soundness of the guarded whole K6 launch (#1452)

All seven obligations quantify over arbitrary states and all finite runs.
The per-actor script gives both rounds of the singleton CTA phase roster. -/
namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeView WholeSim WholeStage

noncomputable section

namespace Guard
open GridCompleted.Params (agentRoute)
open HostReturnGrid (hostRank hostActor)

variable {c : Bool} {bank roundCount : Nat} {sizes : Nat → Nat → Nat}
  {reach : ShmemReach} {w : CellWrites} {σ : DistState} {s : Config PC}
local notation "G" => guardedLaunch c bank roundCount sizes reach w

theorem Inv.waiting (inv : Inv c s) {a x xs k} (atA : s.pc a = some (.waiting x xs k)) :
    xs = [] ∧ Legal a x ∧ (∀ b, agentRoute 2 b = none → slice b [event x] = []) ∧
    ∀ q : Route 2, agentOf q = a → ∀ vs, Ready c q s.mem (s.trace ++ [event x]) (k vs) := by
  rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨ha, hd⟩
  · have live := inv.live q
    change s.pc (agentOf q) = _ at atA
    rw [atA] at live
    cases live with
    | fire legal pref after =>
      refine ⟨rfl, legal, ?_, ?_⟩
      · intro b hb
        exact legal.away (fun eq => route_owner_ne q (by rw [eq] at hb; exact hb))
      · intro r hr _
        cases owner_inj hr
        exact after
  · obtain ⟨rfl, rfl⟩ := inv.host d _ _ _ atA
    refine ⟨rfl, ⟨Or.inl rfl, fun _ => rfl, fun _ h => by cases h⟩, ?_, ?_⟩
    · intro b _
      have quiet : mark (HostReturnGrid.hostJoin 2 d).event = Bool.false := rfl
      simp [slice, select, event, quiet]
    · intro q eq; cases eq
  · rw [inv.other _ ha hd] at atA; cases atA

theorem Inv.fire (inv : Inv c s) {l : Launch PC} {a x xs k final vs}
    (atA : s.pc a = some (.waiting x xs k))
    (events : FireGroup l a s.toMachine (x :: xs) final vs) :
    Inv c { final with pc := Function.update s.pc a (some (.ready (k vs))) } := by
  obtain ⟨rfl, legal, off, after⟩ := inv.waiting atA
  cases events with
  | @cons _ _ mem pending v _ _ _ _ _ _ fire rest =>
    cases rest
    obtain ⟨valid, loc⟩ := fire_facts legal inv.pending fire
    have tr : (s.history ++ [Occurrence.issued a x]).filterMap Occurrence.event? =
        s.trace ++ [event x] := by rw [List.filterMap_append]; rfl
    refine ⟨?_, ?_, inv.other_update atA _, ?_, valid, inv.add atA rfl legal.actor⟩
    · intro q
      dsimp only [Machine.trace]
      rw [tr]
      by_cases eq : agentOf q = a
      · rw [eq, Function.update_self]
        exact .ready ((after q eq _).move (loc _) rfl)
      · rw [Function.update_of_ne eq]
        exact (inv.live q).move (loc _) (by rw [slice_append, legal.away eq, List.append_nil])
    · intro b hb
      dsimp only [Machine.trace]
      rw [tr, slice_append, inv.off b hb, off b hb]
      rfl
    · intro d y ys f h
      dsimp only at h
      by_cases eq : hostActor d = a
      · rw [eq, Function.update_self] at h
        cases h
      · rw [Function.update_of_ne eq] at h
        exact inv.host d _ _ _ h

theorem Inv.step (inv : Inv c s) {ch f} (st : step G s ch f) : Inv c f := by
  cases st with
  | segment atA code owner _ run =>
    subst code
    exact inv.segment atA owner run
  | fire atA _ events => exact inv.fire atA events
  | deliver pending _ _ _ _ _ _ => exact inv.deliver pending _ _ _

theorem Inv.run {cs f} (r : Run G s cs f) (inv : Inv c s) : Inv c f := by
  induction r with
  | nil => exact inv
  | cons st _ ih => exact ih (inv.step st)

theorem invariant {cs f} (r : Run G ((G).initial σ) cs f) : Inv c f := Inv.run r initial

theorem Inv.nested (inv : Inv c s) {x y a} (hx : x ∈ s.history) (hy : y ∈ s.history)
    (px : x.program? = some a) (py : y.program? = some a) :
    x.owner.within y.owner ∨ y.owner.within x.owner := by
  have refl_w : ∀ z : Agent, z.within z := by
    intro z; cases z <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  rcases (inv.path _ hx _ px).1 with ex | ⟨q, rfl, ex⟩ <;>
    rcases (inv.path _ hy _ py).1 with ey | ⟨r, er, ey⟩
  · rw [ex, ey]; exact Or.inl (refl_w _)
  · rw [ex, er, ey]; exact Or.inr rfl
  · rw [ex, ey]; exact Or.inl rfl
  · cases owner_inj er
    rw [ex, ey]; exact Or.inl (refl_w _)

theorem Inv.thread (inv : Inv c s) {x a b g t} (hx : x ∈ s.history) (px : x.program? = some a)
    (eq : x.owner = .thread b g t) : a = .cta b := by
  obtain ⟨actor, nt⟩ := inv.path _ hx _ px
  rcases actor with ex | ⟨q, rfl, ex⟩
  · exact (nt _ _ _ (ex.symm.trans eq)).elim
  · cases ex.symm.trans eq
    rfl

theorem rosters {cs f} (r : Run G ((G).initial σ) cs f) : RosterDiscipline G f.trace := by
  have inv := invariant r
  apply of_slices
  intro a
  cases route : agentRoute 2 a with
  | none =>
    rw [inv.off a route]
    exact RosterDiscipline.of_quiet (fun x h => by cases h)
  | some q =>
    have eq := GridCompleted.Params.owner_of_agentRoute route
    subst a
    exact (script_roster c bank roundCount sizes reach w q).of_prefix (inv.live q).prefix_of

end Guard

/-- UNSIGNED. All seven fields, for either repaired T04 body, including
arbitrary initial states, unreachable PCs and arbitrary cell writers. -/
theorem guardedLaunch_soundLaunch (c : Bool) (bank roundCount : Nat) (sizes : Nat → Nat → Nat)
    (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (guardedLaunch c bank roundCount sizes reach w) where
  localNext := guarded_local c bank roundCount sizes reach w
  footprints := guarded_footprints c bank roundCount sizes reach w
  pidLength := guarded_pid c bank roundCount sizes reach w
  groups a pc σ h t k hn := by
    obtain ⟨rfl, owned⟩ := guarded_single c bank roundCount sizes reach w hn
    exact ⟨Or.inl rfl, fun x hx => (List.mem_singleton.mp hx).symm ▸ owned⟩
  nestedPath _ _ _ r _ hx _ hy _ px py := (Guard.invariant r).nested hx hy px py
  uniqueThreadPath _ _ _ r _ hx _ hy _ _ _ ex ey _ _ px py :=
    ((Guard.invariant r).thread hx px ex).trans ((Guard.invariant r).thread hy py ey).symm
  rosters _ _ _ r := Guard.rosters r

#axiomsClean guardedLaunch_soundLaunch
#print_trust_assumptions guardedLaunch_soundLaunch

end
end VeriTile.Bench.T04.WholeLaunch
