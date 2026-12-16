import bench.dist.moe.moe_reduce_ar.Proofs.RepairedSourceConsumer
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # Obstruction Theorems for `SoundLaunch` on Raw `Launch Cursor` (`#188`)

Investigates whether `SoundLaunch` can be proved directly on the raw `agentProgram`
launch `RepairedSourceConsumer.repairedSourceLaunch w : Launch Cursor` (without the
`RepPC` / `agentProgramLocal` wrapper `repairedLocalLaunch w`).

Result: `SoundLaunch (repairedSourceLaunch w)` is **provably false**, for three
independent structural reasons in `VeriTile.Dist.SoundLaunch` and
`VeriTile.Dist.Frontend.TritonDist.agentProgram`:

1. **`localNext` fails (`repairedSource_not_nextLocal`):**
   `agentProgram (arArgs 0 0)` calls `prepareIn`, which guards `σ.numRanks = 2`.
   Because `DistState.view` and `DistState.SameLocal` do not observe `σ.numRanks`,
   two states `σ₁` (`numRanks = 2`) and `σ₂ = { σ₁ with numRanks := 0 }` satisfy
   both `DistState.AgreesOn` (identical cells everywhere) and `DistState.SameLocal`,
   yet `(agentProgram (arArgs 0 0)).next arFixedBody.start σ₁` emits `gWaitGemm 0`
   while `next arFixedBody.start σ₂ = .finish`.
2. **`footprints` fails (`repairedSource_not_footprintSound`):**
   On the exact same `(σ₁, σ₂)` witness, `Segment.FootprintSound.reads_determine`
   fails because `segment.run σ₁ = some _` whereas `segment.run σ₂ = none`.
3. **`groups` fails on raw `Launch Cursor` even under `agentProgramLocal`
   (`repairedSource_not_groups`, `rawLocalCursor_not_groups`,
   `rawLocalCursor_not_actor_within`, `rawLocalCursor_not_sound`):**
   `SoundLaunch.groups` quantifies universally over ALL `pc : Cursor`, including
   unreachable cursors whose `work` begins with a non-CAS two-element `SiteGroup`
   or a foreign-CTA `.threadZero` emission. Thus dropping the `numRanks` guard
   alone (switching from `agentProgram` to `agentProgramLocal` on raw `Launch Cursor`)
   still leaves `SoundLaunch` false; restricting the PC type to reachable valid
   cuts (as `RepPC` in `RepairedSourceConsumer.lean` does, paired with exact
   lockstep simulation to `repairedSourceLaunch`) is structurally required under
   the frozen `SoundLaunch` and `agentProgram` definitions. -/

namespace VeriTile.Bench.MoeReduceAR.RawSoundBarrier
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR.RepairedSourceConsumer

noncomputable section

/-- Valid 2-rank witness state for `cta 0 0` (`numRanks = 2`, `initRegs 0`, grid width `2`). -/
def stateNumRanks2 : DistState :=
  { (DistState.single default) with
    numRanks := 2
    context := fun a =>
      match a with
      | .cta ⟨r, _⟩ => ⟨initRegs r, fun _ _ => 0, fun ax => if ax = 0 then 2 else 1⟩
      | _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩ }

/-- Identical state except `numRanks := 0` (same cells, same `context`, same `view`). -/
def stateNumRanks0 : DistState :=
  { stateNumRanks2 with numRanks := 0 }

private theorem states_sameLocal :
    DistState.SameLocal (cta 0 0) stateNumRanks2 stateNumRanks0 := rfl

private theorem states_agreesOn (s : Set Addr) :
    DistState.AgreesOn s stateNumRanks2 stateNumRanks0 :=
  fun _ _ => rfl

set_option maxRecDepth 20000 in
private theorem start_prepare_some :
    ∃ cut, arFixedBody.start.prepare (arArgs 0 0) (stateNumRanks2.view (cta 0 0)) = some cut ∧
      cut.next.isSome = Bool.true := by
  refine ⟨(arFixedBody.start.prepare (arArgs 0 0) (stateNumRanks2.view (cta 0 0))).get (by rfl'),
    by rfl', by rfl'⟩

set_option maxRecDepth 20000 in
/-- `agentProgram (arArgs 0 0)` emits `gWaitGemm 0` on `stateNumRanks2` (`numRanks = 2`)
but returns `.finish` on `stateNumRanks0` (`numRanks = 0`). -/
theorem repairedSource_next_differs (w : CellWrites) :
    ((repairedSourceLaunch w).program (cta 0 0)).next arFixedBody.start stateNumRanks2 ≠
      ((repairedSourceLaunch w).program (cta 0 0)).next arFixedBody.start stateNumRanks0 := by
  have h0 : ((repairedSourceLaunch w).program (cta 0 0)).next arFixedBody.start stateNumRanks0 = .finish := rfl
  rw [h0]
  obtain ⟨cut, hp, hsome⟩ := start_prepare_some
  cases hn : cut.next with
  | none => simp [hn] at hsome
  | some pair =>
    rcases pair with ⟨g, rest⟩
    have h1 : ((repairedSourceLaunch w).program (cta 0 0)).next arFixedBody.start stateNumRanks2 =
        Next.emitGroup (g.head.emission (cta 0 0)) (g.tail.map (SiteEvent.emission (cta 0 0))) (rest.resume g) := by
      change (agentProgram (arArgs 0 0)).next arFixedBody.start stateNumRanks2 = _
      rw [← agentProgramLocal_next_eq_agentProgram (args := arArgs 0 0) (pc := arFixedBody.start)
        (σ := stateNumRanks2) rfl]
      change (match (arFixedBody.start.prepare (arArgs 0 0) (stateNumRanks2.view (cta 0 0))).bind (·.next) with
        | none => Next.finish
        | some (group, rest) =>
          Next.emitGroup (group.head.emission (cta 0 0)) (group.tail.map (SiteEvent.emission (cta 0 0)))
            (rest.resume group)) = _
      rw [hp, Option.bind_some, hn]
    rw [h1]
    intro heq
    cases heq

/-- **Obstruction 1 (`localNext`):** `(repairedSourceLaunch w).program (cta 0 0)`
(`= agentProgram (arArgs 0 0)`) fails `AgentProgram.NextLocal`. -/
theorem repairedSource_not_nextLocal (w : CellWrites) :
    ¬ ((repairedSourceLaunch w).program (cta 0 0)).NextLocal := by
  intro hloc
  have heq := hloc arFixedBody.start stateNumRanks2 stateNumRanks0
    (states_agreesOn _) states_sameLocal
  exact repairedSource_next_differs w heq

set_option maxRecDepth 20000 in
/-- **Obstruction 2 (`footprints`):** `((repairedSourceLaunch w).program (cta 0 0)).segment arFixedBody.start`
fails `Segment.FootprintSound` (`reads_determine`) on `(stateNumRanks2, stateNumRanks0)`. -/
theorem repairedSource_not_footprintSound (w : CellWrites) :
    ¬ (((repairedSourceLaunch w).program (cta 0 0)).segment arFixedBody.start).FootprintSound := by
  intro hfs
  obtain ⟨cut, hp, _⟩ := start_prepare_some
  have hstep : stepStmts cut.evaluated.code (stateNumRanks2.view (cta 0 0)) = some cut.evaluated.state :=
    Cursor.prepare_code_runs hp rfl
  have hrun2 : (((repairedSourceLaunch w).program (cta 0 0)).segment arFixedBody.start).run stateNumRanks2 =
      some (stateNumRanks2.setView (cta 0 0) cut.evaluated.state) := by
    have h1 : (((repairedSourceLaunch w).program (cta 0 0)).segment arFixedBody.start).run stateNumRanks2 =
        (arFixedBody.start.prepare (arArgs 0 0) (stateNumRanks2.view (cta 0 0))).bind fun c =>
          (Segment.ofStmts (cta 0 0) c.evaluated.code).run stateNumRanks2 := rfl
    rw [h1, hp, Option.bind_some, Segment.ofStmts_run_view, hstep]
    rfl
  have hrun0 : (((repairedSourceLaunch w).program (cta 0 0)).segment arFixedBody.start).run stateNumRanks0 = none := rfl
  have ⟨_, _, hdet⟩ := hfs.reads_determine stateNumRanks2 stateNumRanks0
    (states_agreesOn _) states_sameLocal
  obtain ⟨σ₂', hrun0', _, _⟩ := hdet (stateNumRanks2.setView (cta 0 0) cut.evaluated.state) hrun2
  rw [hrun0] at hrun0'
  cases hrun0'

/-- An unreachable `Cursor` whose `work` immediately emits a two-element non-CAS group. -/
def nonCasCursor : Cursor :=
  let ev : SiteEvent := .mk (.access .store (outCell 0 0) .plain) (some (.of .nat 0))
  { work := [.emit { head := ev, tail := [ev] }] }

/-- An unreachable `Cursor` whose `work` immediately emits a `.threadZero` event
owned by a foreign CTA (`rank 1`, CTA `[0]`). -/
def foreignActorCursor : Cursor :=
  { work := [.emit { head := .threadZero ⟨1, [0]⟩ (.access .store (outCell 1 0) .plain) }] }

private def storeEv : SiteEvent :=
  .mk (.access .store (outCell 0 0) .plain) (some (.of .nat 0))

private theorem nonCas_not_casGroup :
    ¬ CASGroup (storeEv.emission (cta 0 0)) [storeEv.emission (cta 0 0)] := by
  intro hcas
  rcases hcas with h | ⟨_, _, _, _, _, _, _, hh, _, _, _⟩
  · cases h
  · simp [storeEv, SiteEvent.emission] at hh

/-- **Obstruction 3 (`groups`):** Even on valid `numRanks = 2`, `repairedSourceLaunch w`
fails `SoundLaunch.groups` on unreachable `nonCasCursor`. -/
theorem repairedSource_not_groups (w : CellWrites) :
    ∃ pc s h t k,
      ((repairedSourceLaunch w).program (cta 0 0)).next pc s = .emitGroup h t k ∧
      ¬ CASGroup h t := by
  refine ⟨nonCasCursor, stateNumRanks2, storeEv.emission (cta 0 0), [storeEv.emission (cta 0 0)],
    ({ work := [] } : Cursor).resume { head := storeEv, tail := [storeEv] }, rfl, nonCas_not_casGroup⟩

/-- **Main obstruction theorem for `repairedSourceLaunch`:**
`SoundLaunch (repairedSourceLaunch w)` is provably false for every `w : CellWrites`. -/
theorem repairedSource_not_sound (w : CellWrites) :
    ¬ SoundLaunch (repairedSourceLaunch w) :=
  fun hs => repairedSource_not_nextLocal w (hs.localNext (cta 0 0))

/-- Raw `Launch Cursor` identical to `repairedSourceLaunch w` except switching
`agentProgram` to `agentProgramLocal` (dropping the `numRanks` guard while keeping
the unrestricted `Cursor` PC type). -/
noncomputable def rawLocalCursorLaunch (w : CellWrites) : Launch Cursor where
  program
    | .cta ⟨0, [0]⟩ => agentProgramLocal (arArgs 0 0)
    | .cta ⟨0, [1]⟩ => agentProgramLocal (arArgs 0 1)
    | .cta ⟨1, [0]⟩ => agentProgramLocal (arArgs 1 0)
    | .cta ⟨1, [1]⟩ => agentProgramLocal (arArgs 1 1)
    | a => { segment := fun _ => { agent := a, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ },
             next := fun _ _ => .finish }
  start := (repairedSourceLaunch w).start
  symm := (repairedSourceLaunch w).symm
  reach := (repairedSourceLaunch w).reach
  gridRank := (repairedSourceLaunch w).gridRank
  abstractInitial := (repairedSourceLaunch w).abstractInitial
  roster := (repairedSourceLaunch w).roster
  cells := w

/-- Switching `agentProgram` to `agentProgramLocal` on raw `Launch Cursor` still
fails `SoundLaunch.groups` (`CASGroup`) on `nonCasCursor`. -/
theorem rawLocalCursor_not_groups (w : CellWrites) :
    ∃ pc s h t k,
      ((rawLocalCursorLaunch w).program (cta 0 0)).next pc s = .emitGroup h t k ∧
      ¬ CASGroup h t := by
  refine ⟨nonCasCursor, stateNumRanks2, storeEv.emission (cta 0 0), [storeEv.emission (cta 0 0)],
    ({ work := [] } : Cursor).resume { head := storeEv, tail := [storeEv] }, rfl, nonCas_not_casGroup⟩

/-- Switching `agentProgram` to `agentProgramLocal` on raw `Launch Cursor` also
fails `SoundLaunch.groups` (`actor.within`) on `foreignActorCursor`. -/
theorem rawLocalCursor_not_actor_within (w : CellWrites) :
    ∃ pc s h t k,
      ((rawLocalCursorLaunch w).program (cta 0 0)).next pc s = .emitGroup h t k ∧
      ¬ (∀ x ∈ h :: t, x.actor.within (cta 0 0)) := by
  let ev : SiteEvent := .threadZero ⟨1, [0]⟩ (.access .store (outCell 1 0) .plain)
  refine ⟨foreignActorCursor, stateNumRanks2, ev.emission (cta 0 0), [],
    ({ work := [] } : Cursor).resume { head := ev }, rfl, ?_⟩
  intro hall
  have h0 := hall (ev.emission (cta 0 0)) (List.mem_cons_self ..)
  simp [ev, SiteEvent.emission, cta, Agent.within, Agent.cta?] at h0

/-- Dropping the `numRanks` guard alone (`agentProgramLocal` on raw `Launch Cursor`)
still leaves `SoundLaunch` provably false. -/
theorem rawLocalCursor_not_sound (w : CellWrites) :
    ¬ SoundLaunch (rawLocalCursorLaunch w) := by
  intro hs
  obtain ⟨pc, s, h, t, k, hnext, hnc⟩ := rawLocalCursor_not_groups w
  exact hnc (hs.groups (cta 0 0) pc s h t k hnext).1

#axiomsClean repairedSource_next_differs
#axiomsClean repairedSource_not_nextLocal
#axiomsClean repairedSource_not_footprintSound
#axiomsClean repairedSource_not_groups
#axiomsClean repairedSource_not_sound
#axiomsClean rawLocalCursor_not_groups
#axiomsClean rawLocalCursor_not_actor_within
#axiomsClean rawLocalCursor_not_sound

#print_trust_assumptions repairedSource_next_differs
#print_trust_assumptions repairedSource_not_nextLocal
#print_trust_assumptions repairedSource_not_footprintSound
#print_trust_assumptions repairedSource_not_groups
#print_trust_assumptions repairedSource_not_sound
#print_trust_assumptions rawLocalCursor_not_groups
#print_trust_assumptions rawLocalCursor_not_actor_within
#print_trust_assumptions rawLocalCursor_not_sound

end
end VeriTile.Bench.MoeReduceAR.RawSoundBarrier
