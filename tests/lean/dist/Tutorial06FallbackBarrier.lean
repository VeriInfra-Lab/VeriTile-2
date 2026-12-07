import bench.dist.tutorials.T06.Proofs.FallbackBarrier
import tests.lean.dist.FetchAddObservation
import VeriTile.Meta.StatementAudit

/-! #1208: Public concrete client and `n`-word host-allocation negative check for
K15/K16 fallback barrier happens-before correctness (`FallbackBarrier.lean`).

Contents:
1. Concrete zero-initialized `2n = 4`-word initial state (`k15ZeroInit`) and
   concrete non-flag payload caller segments (`payloadSegs`: `preSeg` writes
   `payload1`, `midSeg` reads the peer's `payload1` and writes `payload2`,
   `postSeg` reads the peer's `payload2`).
2. Single-round concrete client (`k15_oneRound_concrete_hb`) directly on
   `#1066`'s `k15CursorLaunch putCellWrites`.
3. Two-round concrete client (`k15_twoRound_concrete_hb`) on
   `k15TwoRoundLaunch putCellWrites payloadSegs`, exercising bank-1 alternation
   and cross-rank payload HB in both rounds.
4. Negative check (`k15_host_n_word_allocation_oob`) tying `Fallback.host_extent_client`
   and `k15Round_bank1_oob_host_n` to the actual bank-1 events emitted on every
   complete run: with the T06 host's `n = 2`-word allocation (`checkedWord 2`),
   every complete run reaches out-of-allocation bank-1 accesses (`indices 2, 3`),
   while K15's documented `2n = 4`-word allocation (`checkedWord 4`) accepts all
   flag accesses in both rounds. -/

namespace VeriTile.Tests.Tutorial06FallbackBarrier

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests.K15CursorLaunch
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Bench.T06.Fallback
open VeriTile.Bench.T06.Proofs.FallbackBarrier
open private prepareLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private k15Body cuts from tests.lean.dist.TritonDistRegions
open private prepare_agree k15CursorLaunch_segment k15CursorLaunch_next from tests.lean.dist.K15CursorLaunch
open private DistState.cell_write_of_visible ViewName.spaceAt ViewName.tagOf ViewName.unpack ViewName.threadSpace
  from VeriTile.Dist.State
open private K15Run1Inv k15Run1Inv_initial k15Run1Inv_step
  K15Run1Inv.pendingEmpty K15Run1Inv.liveOnly K15Run1Inv.fired K15Run1Inv.firedLe
  K15Run1Inv.posLt K15Run1Inv.posMono K15Run1Inv.posIssued K15Run1Inv.histClassify
  K15Run1Inv.pcSync K15Run1Inv.flag0Val K15Run1Inv.flag1Val K15Run1Inv.phaseVal
  K15Run2Inv k15Run2Inv_initial k15Run2Inv_step k15Run2Inv_run laneAgent_inj
  K15Run2Inv.pendingEmpty K15Run2Inv.liveOnly K15Run2Inv.fired K15Run2Inv.firedLe
  K15Run2Inv.posLt K15Run2Inv.posMono K15Run2Inv.posIssued K15Run2Inv.histClassify
  K15Run2Inv.pcSync K15Run2Inv.flag0Val K15Run2Inv.flag1Val K15Run2Inv.phase0Val K15Run2Inv.phase1Val
  K15Run2Inv.ld1r1Order K15Run2Inv.ld1r2Order
  k15TwoRoundLaunch_prog k15TwoRoundLaunch_next_pre_emit k15TwoRoundLaunch_next_round1_emit
  k15TwoRoundLaunch_next_mid_emit k15TwoRoundLaunch_next_round2_emit k15TwoRoundLaunch_next_post
  k15Cuts_any_state_target1 k15Cuts_any_state_target2 k15Body2_readFree seqCallerAndEntry
  k15Start_entry_step agentProgramLocal_step_of_cuts fireGroup_singleton_inv fire_cell_eq_of_nonwriting
  run_snoc run_ind_snoc
  from bench.dist.tutorials.T06.Proofs.FallbackBarrier

/-! ## 1. Concrete zero-initialized state and payload caller segments -/

/-- Concrete two-rank `DistState` whose `2n = 4` symmetric flag words per rank
start at `MemCell.of .nat 0`. -/
noncomputable def k15ZeroInit : DistState :=
  { numRanks := 2
    context := (DistState.single default).context
    cell := fun _ => MemCell.of .nat 0 }

theorem k15ZeroInit_flagsZero : FlagsInitZero k15ZeroInit :=
  fun _ _ => rfl

/-- Concrete round-1 and round-2 payload cells, disjoint from `"flag"`. -/
def payload1 (r l : Fin 2) : Addr := ⟨.global r.val, "payload1", l.val⟩
def payload2 (r l : Fin 2) : Addr := ⟨.global r.val, "payload2", l.val⟩

private theorem flagAddr_ne_payload1 (r' r l : Fin 2) (k : Nat) :
    flagAddr r' k ≠ payload1 r l := by
  intro h; unfold flagAddr payload1 at h; injection h with _ hreg; exact absurd hreg (by decide)

private theorem flagAddr_ne_payload2 (r' r l : Fin 2) (k : Nat) :
    flagAddr r' k ≠ payload2 r l := by
  intro h; unfold flagAddr payload2 at h; injection h with _ hreg; exact absurd hreg (by decide)

private theorem putCell_sameLocal (a : Agent) (σ : DistState) (p : Addr) (v : MemCell) :
    DistState.SameLocal a σ (σ.putCell p v) := by
  unfold DistState.SameLocal DistState.view
  cases a <;> rfl

private theorem putCell_sameLocal_congr (a : Agent) {σ₁ σ₂ : DistState}
    (hloc : DistState.SameLocal a σ₁ σ₂) (p₁ p₂ : Addr) (v₁ v₂ : MemCell) :
    DistState.SameLocal a (σ₁.putCell p₁ v₁) (σ₂.putCell p₂ v₂) := by
  unfold DistState.SameLocal at hloc ⊢
  have heq1 : (σ₁.putCell p₁ v₁).view a = { σ₁.view a with mem := ((σ₁.putCell p₁ v₁).view a).mem } := by
    cases a <;> rfl
  have heq2 : (σ₂.putCell p₂ v₂).view a = { σ₂.view a with mem := ((σ₂.putCell p₂ v₂).view a).mem } := by
    cases a <;> rfl
  rw [heq1, heq2]
  exact congrArg (fun b => { b with mem := ((σ₂.putCell p₂ v₂).view a).mem }) hloc

private theorem putCell_eq_setView (r l : Fin 2) (σ : DistState) (p : Addr) (v : MemCell)
    (hvis : ViewName.Visible (laneAgent r l) p) :
    σ.putCell p v = σ.setView (laneAgent r l) ((σ.putCell p v).view (laneAgent r l)) := by
  have hsub : (laneAgent r l).cta? = some ⟨r.val, [0]⟩ := rfl
  have hEq := (σ.putCell p v).setView_view (laneAgent r l)
  cases σ with
  | mk nr cell ctx =>
    have hcells : (DistState.putCell ⟨nr, cell, ctx⟩ p v).cell =
        (DistState.setView ⟨nr, cell, ctx⟩ (laneAgent r l)
          ((DistState.putCell ⟨nr, cell, ctx⟩ p v).view (laneAgent r l))).cell := by
      funext q
      by_cases hq : ViewName.Visible (laneAgent r l) q
      · have h2 : (DistState.setView ⟨nr, cell, ctx⟩ (laneAgent r l)
            ((DistState.putCell ⟨nr, cell, ctx⟩ p v).view (laneAgent r l))).cell q =
            ((DistState.putCell ⟨nr, cell, ctx⟩ p v).view (laneAgent r l)).mem
              (ViewName.name (laneAgent r l) q hq) q.offset := by
          rw [DistState.setView_eq_setSubView]
          exact DistState.cell_write_of_visible _ (laneAgent r l) _ q hq
        rw [h2, DistState.view_eq_subView, DistState.subView_mem_visible _ hsub q hq]
      · have hne : q ≠ p := fun heq => hq (heq ▸ hvis)
        rw [DistState.setView_eq_setSubView, DistState.cell_setSubView_of_not_visible _ _ _ _ hq]
        exact DistState.cell_putCell_ne ⟨nr, cell, ctx⟩ hne v
    have hctx : (DistState.putCell ⟨nr, cell, ctx⟩ p v).context =
        (DistState.setView ⟨nr, cell, ctx⟩ (laneAgent r l)
          ((DistState.putCell ⟨nr, cell, ctx⟩ p v).view (laneAgent r l))).context := by
      funext t
      by_cases ht : t = laneAgent r l
      · subst ht
        have h1 := congrArg (fun d => d.context (laneAgent r l)) hEq
        simpa [DistState.putCell] using h1.symm
      · rw [DistState.setView_eq_setSubView, DistState.context_setSubView_ne _ ht]
        rfl
    cases h1 : DistState.setView ⟨nr, cell, ctx⟩ (laneAgent r l)
        ((DistState.putCell ⟨nr, cell, ctx⟩ p v).view (laneAgent r l)) with
    | mk nr' cell' ctx' =>
      have hnr : nr' = nr := by
        have := congrArg DistState.numRanks h1
        simpa [DistState.setView_eq_setSubView, DistState.setSubView, laneAgent] using this.symm
      have hcell' : (DistState.putCell ⟨nr, cell, ctx⟩ p v).cell = cell' := by
        simpa [h1] using hcells
      have hctx' : (DistState.putCell ⟨nr, cell, ctx⟩ p v).context = ctx' := by
        simpa [h1] using hctx
      subst hnr
      dsimp only [DistState.putCell] at hcell' hctx' ⊢
      rw [hcell', hctx']

/-- Pre-round-1 caller segment: writes `payload1 r l := 10*r + l + 1`. -/
def prePayloadSeg (r l : Fin 2) : Segment where
  agent := laneAgent r l
  reads _ := ∅
  writes _ := {payload1 r l}
  run σ := some (σ.putCell (payload1 r l) (.of .nat (10 * r.val + l.val + 1)))

private theorem prePayloadSeg_sound (r l : Fin 2) : (prePayloadSeg r l).FootprintSound where
  frame σ σ' hrun p hp := by
    simp only [prePayloadSeg, Option.some.injEq] at hrun
    subst hrun
    have hne : p ≠ payload1 r l := fun heq => hp (by simp [prePayloadSeg, heq])
    exact DistState.cell_putCell_ne σ hne _
  confined σ σ' hrun := by
    simp only [prePayloadSeg, Option.some.injEq] at hrun
    subst hrun
    exact ⟨⟨_, putCell_eq_setView r l σ (payload1 r l) _
      (by simp [payload1, ViewName.Visible, ViewName.tagOf, ViewName.spaceAt,
        ViewName.threadSpace, Agent.rankOf])⟩,
      fun a _ _ => putCell_sameLocal a σ _ _⟩
  reads_determine σ₁ σ₂ _ hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    simp only [prePayloadSeg, Option.some.injEq] at hrun
    subst hrun
    refine ⟨σ₂.putCell (payload1 r l) (.of .nat (10 * r.val + l.val + 1)), rfl, ?_, ?_⟩
    · intro p hp
      simp only [prePayloadSeg, Set.mem_singleton_iff] at hp
      subst hp
      rw [DistState.cell_putCell, DistState.cell_putCell]
    · exact putCell_sameLocal_congr (laneAgent r l) hloc _ _ _ _

/-- Between-round caller segment: reads peer's `payload1 l r` and writes `payload2 r l`. -/
def midPayloadSeg (r l : Fin 2) : Segment where
  agent := laneAgent r l
  reads _ := {payload1 l r}
  writes _ := {payload2 r l}
  run σ := some (σ.putCell (payload2 r l) (σ.cell (payload1 l r)))

private theorem midPayloadSeg_sound (r l : Fin 2) : (midPayloadSeg r l).FootprintSound where
  frame σ σ' hrun p hp := by
    simp only [midPayloadSeg, Option.some.injEq] at hrun
    subst hrun
    have hne : p ≠ payload2 r l := fun heq => hp (by simp [midPayloadSeg, heq])
    exact DistState.cell_putCell_ne σ hne _
  confined σ σ' hrun := by
    simp only [midPayloadSeg, Option.some.injEq] at hrun
    subst hrun
    exact ⟨⟨_, putCell_eq_setView r l σ (payload2 r l) _
      (by simp [payload2, ViewName.Visible, ViewName.tagOf, ViewName.spaceAt,
        ViewName.threadSpace, Agent.rankOf])⟩,
      fun a _ _ => putCell_sameLocal a σ _ _⟩
  reads_determine σ₁ σ₂ hagr hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    simp only [midPayloadSeg, Option.some.injEq] at hrun
    subst hrun
    refine ⟨σ₂.putCell (payload2 r l) (σ₂.cell (payload1 l r)), rfl, ?_, ?_⟩
    · intro p hp
      simp only [midPayloadSeg, Set.mem_singleton_iff] at hp
      subst hp
      rw [DistState.cell_putCell, DistState.cell_putCell]
      exact hagr (payload1 l r) (by simp [midPayloadSeg])
    · exact putCell_sameLocal_congr (laneAgent r l) hloc _ _ _ _

/-- Post-round-2 caller segment: reads peer's `payload2 l r`, writes nothing. -/
def postPayloadSeg (r l : Fin 2) : Segment where
  agent := laneAgent r l
  reads _ := {payload2 l r}
  writes _ := ∅
  run σ := some σ

private theorem postPayloadSeg_sound (r l : Fin 2) : (postPayloadSeg r l).FootprintSound where
  frame σ σ' hrun _ _ := by
    simp only [postPayloadSeg, Option.some.injEq] at hrun
    subst hrun; rfl
  confined σ σ' hrun := by
    simp only [postPayloadSeg, Option.some.injEq] at hrun
    subst hrun
    exact ⟨⟨σ.view (laneAgent r l), (DistState.setView_view σ (laneAgent r l)).symm⟩,
      fun a _ _ => by unfold DistState.SameLocal; rfl⟩
  reads_determine σ₁ σ₂ _ hloc := by
    refine ⟨rfl, rfl, fun σ₁' hrun => ?_⟩
    simp only [postPayloadSeg, Option.some.injEq] at hrun
    subst hrun
    exact ⟨σ₂, rfl, fun _ hp => by simp [postPayloadSeg] at hp, hloc⟩

/-- Concrete non-flag caller segments (`preSeg`, `midSeg`, `postSeg`) for `k15TwoRoundLaunch`. -/
def payloadSegs : K15CallerSegments where
  preSeg := prePayloadSeg
  midSeg := midPayloadSeg
  postSeg := postPayloadSeg
  preAgent _ _ := rfl
  midAgent _ _ := rfl
  postAgent _ _ := rfl
  preSound := prePayloadSeg_sound
  midSound := midPayloadSeg_sound
  postSound := postPayloadSeg_sound
  preNoFlag r l _ r' k h := by
    simp only [prePayloadSeg, Set.mem_singleton_iff] at h
    exact flagAddr_ne_payload1 r' r l k h
  midNoFlag r l _ r' k h := by
    simp only [midPayloadSeg, Set.mem_singleton_iff] at h
    exact flagAddr_ne_payload2 r' r l k h
  postNoFlag _ _ _ _ _ h := by simp [postPayloadSeg] at h

/-! ## 2. Concrete single-round and two-round barrier HB clients -/

/-- Concrete single-round client on `#1066`'s `k15CursorLaunch putCellWrites`:
on every complete run from `k15ZeroInit`, all 4 flag words on ranks 0 and 1 end
at `1`, and both cross-rank bank-0-arrival → bank-1-wait happens-before edges
hold on concrete payload addresses. -/
theorem k15_oneRound_concrete_hb (sched : Schedule) (final : Config K15State)
    (hrun : Run (k15CursorLaunch putCellWrites) ((k15CursorLaunch putCellWrites).initial k15ZeroInit) sched final)
    (hcomp : Complete final) :
    (∀ r : Fin 2, ∀ k : Fin 4, (final.mem.cell (flagAddr r k.val)).readAs .nat = some 1) ∧
    ∃ pos : Fin 2 → Fin 2 → Fin 8 → Nat,
      HB (k15CursorLaunch putCellWrites) final.history (payload1 0 0)
        (pos 0 0 ⟨2, by omega⟩) (pos 1 1 ⟨7, by omega⟩) ∧
      HB (k15CursorLaunch putCellWrites) final.history (payload1 1 0)
        (pos 1 0 ⟨2, by omega⟩) (pos 0 1 ⟨7, by omega⟩) := by
  obtain ⟨hflags, pos, hiss, _, hhb⟩ :=
    k15CursorLaunch_barrier_hb putCellWrites k15ZeroInit k15ZeroInit_flagsZero sched final hrun hcomp
  refine ⟨hflags, pos, ?_, ?_⟩
  · exact hhb 0 0 1 1 (payload1 0 0) (pos 0 0 ⟨2, by omega⟩) (pos 1 1 ⟨7, by omega⟩)
      (le_refl _) (by rw [(hiss 0 0 ⟨2, by omega⟩).2]; rfl)
      (le_refl _) (by rw [(hiss 1 1 ⟨7, by omega⟩).2]; rfl)
  · exact hhb 1 0 0 1 (payload1 1 0) (pos 1 0 ⟨2, by omega⟩) (pos 0 1 ⟨7, by omega⟩)
      (le_refl _) (by rw [(hiss 1 0 ⟨2, by omega⟩).2]; rfl)
      (le_refl _) (by rw [(hiss 0 1 ⟨7, by omega⟩).2]; rfl)

/-- Unconditional `SoundLaunch` for the concrete two-round payload launch (`#1259`). -/
theorem k15_twoRound_sound :
    SoundLaunch (k15TwoRoundLaunch putCellWrites payloadSegs) :=
  k15TwoRoundLaunch_sound putCellWrites payloadSegs

/-- Concrete two-round client on `k15TwoRoundLaunch putCellWrites payloadSegs`
(whose `SoundLaunch` is proved by `k15_twoRound_sound`):
on every complete run from `k15ZeroInit`:
- all `2n = 4` flag words on both ranks finish at `2`;
- `pos1`/`pos2` are tied to the real round-1 and round-2 `.issued` occurrences in
  `final.history`, and bank-1 alternation holds across rounds
  (`pos1 l r 4 < pos1 r l 5 < pos2 l r 4 < pos2 r l 5`);
- `prePos 0 0`, `midPos 1 1`, `postPos 0 0` are tied via `SegmentAt` to the real
  prefix configurations along `sched` and their `.segment` occurrences with the
  declared footprints of `prePayloadSeg 0 0` (`∅ / {payload1 0 0}`),
  `midPayloadSeg 1 1` (`{payload1 1 1} / {payload2 1 1}`), and
  `postPayloadSeg 0 0` (`{payload2 0 0} / ∅`), bracketed by rounds 1 and 2;
- round 1 orders `prePos 0 0` happens-before `midPos 1 1` on `payload1 0 0`, and
  round 2 orders `midPos 1 1` happens-before `postPos 0 0` on `payload2 1 1`. -/
theorem k15_twoRound_concrete_hb (sched : Schedule) (final : Config K15TwoRoundState)
    (hrun : Run (k15TwoRoundLaunch putCellWrites payloadSegs)
      ((k15TwoRoundLaunch putCellWrites payloadSegs).initial k15ZeroInit) sched final)
    (hcomp : Complete final) :
    (∀ r : Fin 2, ∀ k : Fin 4, (final.mem.cell (flagAddr r k.val)).readAs .nat = some 2) ∧
    ∃ (prePos midPos postPos : Fin 2 → Fin 2 → Nat) (pos1 pos2 : Fin 2 → Fin 2 → Fin 8 → Nat),
      (∀ r l (k : Fin 8),
        final.history[pos1 r l k]? = some (.issued (laneAgent r l) (k15RoundEm 0 1 r l k)) ∧
        final.history[pos2 r l k]? = some (.issued (laneAgent r l) (k15RoundEm 1 2 r l k))) ∧
      (∀ r l, pos1 l r ⟨4, by omega⟩ < pos1 r l ⟨5, by omega⟩ ∧
        pos1 r l ⟨5, by omega⟩ < pos2 l r ⟨4, by omega⟩ ∧
        pos2 l r ⟨4, by omega⟩ < pos2 r l ⟨5, by omega⟩) ∧
      (SegmentAt (k15TwoRoundLaunch putCellWrites payloadSegs) k15ZeroInit sched final
          (laneAgent 0 0) (prePayloadSeg 0 0) (prePos 0 0) ∧
        final.history[prePos 0 0]? = some (.segment (laneAgent 0 0) ∅ {payload1 0 0}) ∧
        prePos 0 0 < pos1 0 0 ⟨0, by omega⟩) ∧
      (SegmentAt (k15TwoRoundLaunch putCellWrites payloadSegs) k15ZeroInit sched final
          (laneAgent 1 1) (midPayloadSeg 1 1) (midPos 1 1) ∧
        final.history[midPos 1 1]? = some (.segment (laneAgent 1 1) {payload1 1 1} {payload2 1 1}) ∧
        pos1 1 1 ⟨7, by omega⟩ < midPos 1 1 ∧ midPos 1 1 < pos2 1 1 ⟨0, by omega⟩) ∧
      (SegmentAt (k15TwoRoundLaunch putCellWrites payloadSegs) k15ZeroInit sched final
          (laneAgent 0 0) (postPayloadSeg 0 0) (postPos 0 0) ∧
        final.history[postPos 0 0]? = some (.segment (laneAgent 0 0) {payload2 0 0} ∅) ∧
        pos2 0 0 ⟨7, by omega⟩ < postPos 0 0) ∧
      HB (k15TwoRoundLaunch putCellWrites payloadSegs) final.history (payload1 0 0)
        (prePos 0 0) (midPos 1 1) ∧
      HB (k15TwoRoundLaunch putCellWrites payloadSegs) final.history (payload2 1 1)
        (midPos 1 1) (postPos 0 0) := by
  obtain ⟨hflags, prePos, midPos, postPos, pos1, pos2, hposIss, hposMono, _, hnonOver, hsegs, hhb1, hhb2⟩ :=
    k15TwoRound_barrier_hb putCellWrites payloadSegs k15ZeroInit k15ZeroInit_flagsZero sched final hrun hcomp
  have hpreSat : SegmentAt (k15TwoRoundLaunch putCellWrites payloadSegs) k15ZeroInit sched final
      (laneAgent 0 0) (prePayloadSeg 0 0) (prePos 0 0) := (hsegs 0 0).2.1
  have hmidSat : SegmentAt (k15TwoRoundLaunch putCellWrites payloadSegs) k15ZeroInit sched final
      (laneAgent 1 1) (midPayloadSeg 1 1) (midPos 1 1) := (hsegs 1 1).2.2.2.2.1
  have hpostSat : SegmentAt (k15TwoRoundLaunch putCellWrites payloadSegs) k15ZeroInit sched final
      (laneAgent 0 0) (postPayloadSeg 0 0) (postPos 0 0) := (hsegs 0 0).2.2.2.2.2.2.2.2.1
  have hpre00 : final.history[prePos 0 0]? = some (.segment (laneAgent 0 0) ∅ {payload1 0 0}) := by
    obtain ⟨_, _, _, _, _, _, _, _, _, _, h, _⟩ := hpreSat
    simpa [prePayloadSeg] using h
  have hmid11 : final.history[midPos 1 1]? = some (.segment (laneAgent 1 1) {payload1 1 1} {payload2 1 1}) := by
    obtain ⟨_, _, _, _, _, _, _, _, _, _, h, _⟩ := hmidSat
    simpa [midPayloadSeg] using h
  have hpost00 : final.history[postPos 0 0]? = some (.segment (laneAgent 0 0) {payload2 0 0} ∅) := by
    obtain ⟨_, _, _, _, _, _, _, _, _, _, h, _⟩ := hpostSat
    simpa [postPayloadSeg] using h
  have hpreLt : prePos 0 0 < pos1 0 0 ⟨0, by omega⟩ := (hsegs 0 0).2.2.1
  have hmidLt1 : pos1 1 1 ⟨7, by omega⟩ < midPos 1 1 := (hsegs 1 1).2.2.2.2.2.1
  have hmidLt2 : midPos 1 1 < pos2 1 1 ⟨0, by omega⟩ := (hsegs 1 1).2.2.2.2.2.2.1
  have hpostGt : pos2 0 0 ⟨7, by omega⟩ < postPos 0 0 := (hsegs 0 0).2.2.2.2.2.2.2.2.2
  have h02_1 : pos1 0 0 ⟨0, by omega⟩ < pos1 0 0 ⟨2, by omega⟩ := (hposMono 0 0 ⟨0, by omega⟩ ⟨2, by omega⟩ (by dsimp; omega)).1
  have h02_2 : pos2 1 1 ⟨0, by omega⟩ < pos2 1 1 ⟨2, by omega⟩ := (hposMono 1 1 ⟨0, by omega⟩ ⟨2, by omega⟩ (by dsimp; omega)).2
  refine ⟨hflags, prePos, midPos, postPos, pos1, pos2,
    fun r l k => ⟨(hposIss r l k).2.1, (hposIss r l k).2.2.2⟩,
    hnonOver, ⟨hpreSat, hpre00, hpreLt⟩, ⟨hmidSat, hmid11, hmidLt1, hmidLt2⟩, ⟨hpostSat, hpost00, hpostGt⟩, ?_, ?_⟩
  · exact hhb1 0 0 1 1 (payload1 0 0) (prePos 0 0) (midPos 1 1)
      (by omega) (by rw [hpre00]; rfl) (le_of_lt hmidLt1) (by rw [hmid11]; rfl)
  · exact hhb2 1 1 0 0 (payload2 1 1) (midPos 1 1) (postPos 0 0)
      (by omega) (by rw [hmid11]; rfl) (le_of_lt hpostGt) (by rw [hpost00]; rfl)

/-! ## 3. Negative check: T06 host `n`-word allocation reaches OOB bank-1 accesses -/

/-- Negative check (`#1208`): under the T06 host's `n = 2`-word flag allocation
(`Fallback.checkedWord 2`), the host-extent check (`Fallback.host_extent_client`)
and the two-rank K15 cursor launch (`k15CursorLaunch`) both reach bank-1 flag
accesses (offsets `2` and `3`) that fall outside the 2-word allocation
(`"pointer view: pointer outside allocation"` / `"pointer view: access outside allocation"`),
whereas K15's documented `2n = 4`-word allocation (`Fallback.checkedWord 4`)
accepts every flag access emitted across both rounds. -/
theorem k15_host_n_word_allocation_oob (sched : Schedule) (final : Config K15State)
    (hrun : Run (k15CursorLaunch putCellWrites) ((k15CursorLaunch putCellWrites).initial k15ZeroInit) sched final)
    (hcomp : Complete final) :
    -- 1. Pinned T06 4-PE node-1 projection (`Fallback.host_extent_client`):
    --    bank 1 fails at 2 words and passes at 4 words.
    (∃ gs, sourceLane 1 0 = some gs ∧
      checkedAccessAt 2 gs 4 = some (.error "pointer view: pointer outside allocation") ∧
      checkedAccessAt 2 gs 5 = some (.error "pointer view: access outside allocation") ∧
      checkedAccessAt 4 gs 4 = some (.ok [.write .i32 ⟨⟨.global 2, "flag", 3⟩, 1⟩]) ∧
      checkedAccessAt 4 gs 5 = some (.ok [.read .i32 ⟨⟨.global 3, "flag", 2⟩, 1⟩])) ∧
    -- 2. Every complete run of `k15CursorLaunch` reaches bank-1 events whose
    --    addresses fail `checkedWord 2` and pass `checkedWord 4`.
    (∀ r l : Fin 2, ∃ idx4 idx5 : Nat,
      final.history[idx4]? = some (.issued (laneAgent r l) (k15RoundEm 0 1 r l ⟨4, by omega⟩)) ∧
      final.history[idx5]? = some (.issued (laneAgent r l) (k15RoundEm 0 1 r l ⟨5, by omega⟩)) ∧
      (checkedWord 2 (k15RoundEm 0 1 r l ⟨4, by omega⟩)).isOk = Bool.false ∧
      (checkedWord 2 (k15RoundEm 0 1 r l ⟨5, by omega⟩)).isOk = Bool.false ∧
      (checkedWord 4 (k15RoundEm 0 1 r l ⟨4, by omega⟩)).isOk = Bool.true ∧
      (checkedWord 4 (k15RoundEm 0 1 r l ⟨5, by omega⟩)).isOk = Bool.true) := by
  constructor
  · obtain ⟨gs, hsrc, _, _, h24, h25, h44, h45⟩ := host_extent_client
    exact ⟨gs, hsrc, h24, h25, h44, h45⟩
  · obtain ⟨_, pos, hiss, _, _⟩ :=
      k15CursorLaunch_barrier_hb putCellWrites k15ZeroInit k15ZeroInit_flagsZero sched final hrun hcomp
    intro r l
    obtain ⟨h24, h25⟩ := k15Round_bank1_oob_host_n 0 1 r l
    obtain ⟨_, _, h44, h45⟩ := k15Round_flags_within_2n 0 1 r l
    exact ⟨pos r l ⟨4, by omega⟩, pos r l ⟨5, by omega⟩,
      (hiss r l ⟨4, by omega⟩).2, (hiss r l ⟨5, by omega⟩).2, h24, h25, h44, h45⟩

/-! ## 4. Concrete completing runs (non-vacuity witnesses) -/

private theorem run_append {P} {l : Launch P} {a b c : Config P} {s₁ s₂ : Schedule}
    (h₁ : Run l a s₁ b) (h₂ : Run l b s₂ c) : Run l a (s₁ ++ s₂) c := by
  induction h₁ with
  | nil => exact h₂
  | cons st _ ih => exact .cons st (ih h₂)

private theorem not_inFlight_of_no_init {tr : Dist.Trace}
    (hno : ∀ x ∈ tr, ∀ t, x.2 ≠ Event.initiate t) (p : Addr) : ¬ InFlight tr p := by
  rintro ⟨t, hpos, _⟩
  have hz : tr.countP (fun x => decide (x.2 = Event.initiate t)) = 0 :=
    List.countP_eq_zero.mpr (fun x hx => by simp [hno x hx t])
  unfold Transfer.pending at hpos
  omega

private theorem not_pendingFence_of_empty {s : Machine} {x : Emission}
    (hp : s.pending = []) : ¬ PendingFence s x := by
  rintro (⟨o, ho, _⟩ | ⟨_, o, ho, _⟩) <;> (rw [hp] at ho; simp at ho)

private theorem accessibleAt_ofStmts (r l : Fin 2) (code : List Stmt) (σ : DistState) (p : Addr)
    (hp : p ∈ (Segment.ofStmts (laneAgent r l) code).reads σ ∪
              (Segment.ofStmts (laneAgent r l) code).writes σ) :
    AccessibleAt (fun _ => Bool.true) (laneAgent r l) p := by
  rcases hp with ⟨reg, _, rfl⟩ | ⟨reg, _, rfl⟩
  all_goals
    unfold ViewName.address AccessibleAt
    rcases htag : (ViewName.unpack reg.1).1 with _ | _ | _ | _ | _ | _ | k
    all_goals simp [laneAgent, ViewName.spaceAt, ViewName.threadSpace, Accessible, Agent.within, Agent.cta?, htag]

private def issuedCount (a : Agent) (h : History) : Nat :=
  h.countP (fun x => match x with
    | .issued a' _ => decide (a' = a)
    | _ => Bool.false)

private theorem issuedCount_append_segment (a b : Agent) (rd wr : Set Addr) (h : History) :
    issuedCount a (h ++ [.segment b rd wr]) = issuedCount a h := by
  simp [issuedCount, List.countP_append]

private theorem issuedCount_append_issued (a b : Agent) (e : Emission) (h : History) :
    issuedCount a (h ++ [.issued b e]) = issuedCount a h + if b = a then 1 else 0 := by
  by_cases hba : b = a <;> simp [issuedCount, List.countP_append, hba]

private theorem issuedCount_eq_of_pos {a : Agent} {h : History} {fired : Nat}
    {pos : Fin fired → Nat}
    (hposLt : ∀ k, pos k < h.length)
    (hposMono : ∀ k₁ k₂, k₁.val < k₂.val → pos k₁ < pos k₂)
    (hposMatch : ∀ k, ∃ e, h[pos k]? = some (.issued a e))
    (honly : ∀ idx < h.length, ∀ e, h[idx]? = some (.issued a e) → ∃ k, idx = pos k) :
    issuedCount a h = fired := by
  let p : Occurrence → Bool := fun x => match x with
    | .issued a' _ => decide (a' = a)
    | _ => Bool.false
  have hgo : ∀ m, (h.take m).countP p =
      ((List.finRange fired).filter (fun k => decide (pos k < m))).length := by
    intro m
    induction m with
    | zero => simp
    | succ m ih =>
        by_cases hlt : m < h.length
        · have hget : h[m]? = some h[m] := List.getElem?_eq_getElem hlt
          rw [List.take_add_one, hget, Option.toList_some, List.countP_append, ih]
          cases hx : h[m] with
          | segment _ _ _ | delivered _ _ _ =>
              have hnone : ∀ k : Fin fired, pos k ≠ m := by
                intro k heq
                obtain ⟨e, he⟩ := hposMatch k
                rw [heq, hget, hx] at he; cases he
              have hfilt : (List.finRange fired).filter (fun k => decide (pos k < m + 1)) =
                  (List.finRange fired).filter (fun k => decide (pos k < m)) := by
                apply List.filter_congr; intro k _
                have hne := hnone k
                by_cases hkm : pos k < m
                · simp [hkm, show pos k < m + 1 by omega]
                · simp [hkm, show ¬ (pos k < m + 1) by omega]
              rw [hfilt]; simp [p]
          | issued b e =>
              by_cases hba : b = a
              · subst hba
                obtain ⟨k₀, hk₀⟩ := honly m hlt e (by rw [hget, hx])
                have huniq : ∀ k : Fin fired, pos k = m → k = k₀ := by
                  intro k hkm
                  by_contra hne
                  rcases lt_or_gt_of_ne (fun h => hne (Fin.ext h)) with hlt' | hgt'
                  · have := hposMono k k₀ hlt'; omega
                  · have := hposMono k₀ k hgt'; omega
                have hstep : ∀ (l : List (Fin fired)), l.Nodup →
                    (l.filter (fun k => decide (pos k < m + 1))).length =
                    (l.filter (fun k => decide (pos k < m))).length + if k₀ ∈ l then 1 else 0 := by
                  intro l hnd
                  induction l with
                  | nil => simp
                  | cons hd tl ihtl =>
                      obtain ⟨hnot, hnd'⟩ := List.nodup_cons.mp hnd
                      have hi := ihtl hnd'
                      by_cases heq : hd = k₀
                      · subst heq
                        have h1 : decide (pos hd < m + 1) = Bool.true := decide_eq_true (by omega)
                        have h2 : decide (pos hd < m) = Bool.false := decide_eq_false (by omega)
                        simp only [List.filter_cons, h1, h2, ↓reduceIte, Bool.false_eq_true,
                          List.length_cons, List.mem_cons, true_or, hnot] at hi ⊢
                        omega
                      · have hne : pos hd ≠ m := fun h => heq (huniq hd h)
                        by_cases hkm : pos hd < m
                        · have h1 : decide (pos hd < m + 1) = Bool.true := decide_eq_true (by omega)
                          have h2 : decide (pos hd < m) = Bool.true := decide_eq_true hkm
                          have hne' : k₀ ≠ hd := Ne.symm heq
                          simp only [List.filter_cons, h1, h2, ↓reduceIte, List.length_cons,
                            List.mem_cons, hne', false_or]
                          omega
                        · have h1 : decide (pos hd < m + 1) = Bool.false := decide_eq_false (by omega)
                          have h2 : decide (pos hd < m) = Bool.false := decide_eq_false hkm
                          have hne' : k₀ ≠ hd := Ne.symm heq
                          simp only [List.filter_cons, h1, h2, Bool.false_eq_true, ↓reduceIte,
                            List.mem_cons, hne', false_or]
                          exact hi
                have hin : k₀ ∈ List.finRange fired := List.mem_finRange k₀
                have hlen := hstep (List.finRange fired) (List.nodup_finRange fired)
                simp only [p, decide_true, List.countP_cons, List.countP_nil, ↓reduceIte,
                  hin] at hlen ⊢
                omega
              · have hnone : ∀ k : Fin fired, pos k ≠ m := by
                  intro k heq
                  obtain ⟨e', he'⟩ := hposMatch k
                  rw [heq, hget, hx] at he'
                  injection he' with hi; injection hi with hb; exact hba hb
                have hfilt : (List.finRange fired).filter (fun k => decide (pos k < m + 1)) =
                    (List.finRange fired).filter (fun k => decide (pos k < m)) := by
                  apply List.filter_congr; intro k _
                  have hne := hnone k
                  by_cases hkm : pos k < m
                  · simp [hkm, show pos k < m + 1 by omega]
                  · simp [hkm, show ¬ (pos k < m + 1) by omega]
                rw [hfilt]; simp [p, hba]
        · have htake : h.take (m + 1) = h.take m := by
            rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega)]
          rw [htake, ih]
          have hfilt : (List.finRange fired).filter (fun k => decide (pos k < m + 1)) =
              (List.finRange fired).filter (fun k => decide (pos k < m)) := by
            apply List.filter_congr; intro k _
            have := hposLt k
            simp [show pos k < m by omega, show pos k < m + 1 by omega]
          rw [hfilt]
  have hfull := hgo h.length
  rw [List.take_length] at hfull
  have hall : (List.finRange fired).filter (fun k => decide (pos k < h.length)) = List.finRange fired :=
    List.filter_eq_self.mpr (fun k _ => decide_eq_true (hposLt k))
  rw [hall, List.length_finRange] at hfull
  exact hfull

private theorem k15Run1Inv_fired_eq {c : Config K15State} (inv : K15Run1Inv putCellWrites c) (r l : Fin 2) :
    (K15Run1Inv.fired inv) r l = issuedCount (laneAgent r l) c.history := by
  symm
  refine issuedCount_eq_of_pos ((K15Run1Inv.posLt inv) r l) ((K15Run1Inv.posMono inv) r l)
    (fun k => ⟨_, (K15Run1Inv.posIssued inv) r l k⟩) ?_
  intro idx hlt e hx
  rcases (K15Run1Inv.histClassify inv) idx hlt _ hx with ⟨_, _, _, h⟩ | ⟨r', l', k', hidx, h⟩
  · cases h
  · injection h with ha
    obtain ⟨rfl, rfl⟩ := laneAgent_inj ha.symm
    exact ⟨k', hidx⟩

private theorem k15Run1Inv_not_inFlight {c : Config K15State} (inv : K15Run1Inv putCellWrites c) (p : Addr) :
    ¬ InFlight c.trace p := by
  apply not_inFlight_of_no_init
  intro x hx t heq
  simp only [Machine.trace, List.mem_filterMap] at hx
  obtain ⟨occ, hocc, hsome⟩ := hx
  obtain ⟨i, hi, heqi⟩ := List.mem_iff_getElem.mp hocc
  have hget : c.history[i]? = some occ := by rw [List.getElem?_eq_getElem hi, heqi]
  rcases (K15Run1Inv.histClassify inv) i hi occ hget with ⟨_, _, _, rfl⟩ | ⟨r', l', k', _, rfl⟩
  · simp [Occurrence.event?] at hsome
  · simp only [Occurrence.event?, Option.some.injEq] at hsome
    subst hsome
    obtain ⟨j, hj⟩ : ∃ j, k'.val = j := ⟨_, rfl⟩
    have hjl : j < 8 := by have := (K15Run1Inv.firedLe inv) r' l'; have := k'.isLt; omega
    simp only [hj] at heq
    interval_cases j <;> simp [k15RoundEm, k15RoundGroups] at heq

private theorem k15Run1_seg_step {c : Config K15State} (inv : K15Run1Inv putCellWrites c)
    (r l : Fin 2) {st : K15State} (atPC : c.pc (laneAgent r l) = some (.ready st)) :
    ∃ d, step (k15CursorLaunch putCellWrites) c (.agent (laneAgent r l)) d ∧
      Nonempty (K15Run1Inv putCellWrites d) ∧
      (∀ a, a ≠ laneAgent r l → d.pc a = c.pc a) ∧
      ((K15Run1Inv.fired inv) r l < 8 → ∃ h t cont, d.pc (laneAgent r l) = some (.waiting h t cont)) ∧
      ((K15Run1Inv.fired inv) r l = 8 → d.pc (laneAgent r l) = none) ∧
      (∀ r' l', issuedCount (laneAgent r' l') d.history = issuedCount (laneAgent r' l') c.history) := by
  have hpc := (K15Run1Inv.pcSync inv) r l
  rw [atPC] at hpc
  obtain ⟨own, s₀, n, agree, hcut, _⟩ := hpc
  have hrf := st.cursor_readFree
  have hbr := k15LaneArgs_byteRangeRespects r l
  have hprepEx : ∃ prep, st.cursor.prepare (k15LaneArgs r l) s₀ = some prep := by
    cases n with
    | zero => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
    | succ n' => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
  obtain ⟨prep, hprep⟩ := hprepEx
  obtain ⟨prep', hprep', _, _, _, enter⟩ := prepare_agree hbr hrf agree hprep
  have hpl : prepareLocal (k15LaneArgs r l) st.cursor c.mem = some prep' := hprep'
  have hent : enterDist (k15LaneArgs r l) st.cursor c.mem = some c.mem := by simp [enterDist, hrf.1]
  have runs := Cursor.prepare_code_runs hprep' enter
  let seg := ((k15CursorLaunch putCellWrites).program (laneAgent r l)).segment st
  have hseg_agent : seg.agent = laneAgent r l := by
    dsimp only [seg]; rw [k15CursorLaunch_segment]; rfl
  have hseg_acc : ∀ p ∈ seg.reads c.mem ∪ seg.writes c.mem,
      AccessibleAt (k15CursorLaunch putCellWrites).symm (laneAgent r l) p := by
    intro p hp
    dsimp only [seg] at hp
    rw [k15CursorLaunch_segment] at hp
    dsimp only [agentProgramLocal] at hp
    rw [hpl, hent] at hp
    exact accessibleAt_ofStmts r l _ c.mem p hp
  have hrun : seg.run c.mem = some (c.mem.setView (laneAgent r l) prep'.evaluated.state) := by
    dsimp only [seg]
    rw [k15CursorLaunch_segment]
    dsimp only [agentProgramLocal]
    rw [hpl, hent]
    simp [Segment.ofStmts, k15LaneArgs, runs]
  have hst : step (k15CursorLaunch putCellWrites) c (.agent (laneAgent r l)) _ :=
    step.segment atPC rfl hseg_agent (fun p hp =>
      ⟨hseg_acc p hp, k15Run1Inv_not_inFlight inv p⟩) hrun
  obtain ⟨inv'⟩ := k15Run1Inv_step ⟨inv⟩ hst
  refine ⟨_, hst, ⟨inv'⟩, fun a hne => Function.update_of_ne hne _ _, ?_, ?_,
    fun r' l' => issuedCount_append_segment _ _ _ _ _⟩
  · intro hlt
    have hpc' := (K15Run1Inv.pcSync inv') r l
    have hfeq : (K15Run1Inv.fired inv') r l = (K15Run1Inv.fired inv) r l := by
      rw [k15Run1Inv_fired_eq inv', k15Run1Inv_fired_eq inv]; exact issuedCount_append_segment _ _ _ _ _
    cases hcur : (((k15CursorLaunch putCellWrites).program (laneAgent r l)).next st c.mem).cursor with
    | none =>
        simp only [Function.update_self, hcur] at hpc'; omega
    | some cur =>
        cases cur with
        | ready pc' =>
            cases hnx : ((k15CursorLaunch putCellWrites).program (laneAgent r l)).next st c.mem <;>
              simp [hnx, Next.cursor] at hcur
        | waiting h t cont => exact ⟨h, t, cont, by simp⟩
  · intro h8
    have hpc' := (K15Run1Inv.pcSync inv') r l
    have hfeq : (K15Run1Inv.fired inv') r l = 8 := by
      rw [k15Run1Inv_fired_eq inv', issuedCount_append_segment, ← k15Run1Inv_fired_eq inv, h8]
    cases hcur : (((k15CursorLaunch putCellWrites).program (laneAgent r l)).next st c.mem).cursor with
    | none => simp
    | some cur =>
        cases cur with
        | ready _ =>
            cases hnx : ((k15CursorLaunch putCellWrites).program (laneAgent r l)).next st c.mem <;>
              simp [hnx, Next.cursor] at hcur
        | waiting h t cont =>
            simp only [Function.update_self, hcur, hfeq] at hpc'
            have hlt' := (List.getElem?_eq_some_iff.mp hpc'.1).1
            simp [k15RoundGroups] at hlt'

private theorem k15Run1_fire_step {c : Config K15State} (inv : K15Run1Inv putCellWrites c)
    (r l : Fin 2) {h : Emission} {t : List Emission} {cont : List (Option MemCell) → K15State}
    (atPC : c.pc (laneAgent r l) = some (.waiting h t cont))
    (hen1 : (K15Run1Inv.fired inv) r l = 1 → 1 ≤ (K15Run1Inv.fired inv) l r)
    (hen3 : (K15Run1Inv.fired inv) r l = 3 → ∀ u : Fin 2, 3 ≤ (K15Run1Inv.fired inv) r u)
    (hen5 : (K15Run1Inv.fired inv) r l = 5 → 5 ≤ (K15Run1Inv.fired inv) l r)
    (hen7 : (K15Run1Inv.fired inv) r l = 7 → ∀ u : Fin 2, 7 ≤ (K15Run1Inv.fired inv) r u) :
    ∃ d, step (k15CursorLaunch putCellWrites) c (.agent (laneAgent r l)) d ∧
      Nonempty (K15Run1Inv putCellWrites d) ∧
      (∀ a, a ≠ laneAgent r l → d.pc a = c.pc a) ∧
      (∃ st', d.pc (laneAgent r l) = some (.ready st')) ∧
      (∀ r' l', issuedCount (laneAgent r' l') d.history =
        issuedCount (laneAgent r' l') c.history + if r = r' ∧ l = l' then 1 else 0) := by
  have hpc := (K15Run1Inv.pcSync inv) r l
  rw [atPC] at hpc
  have hfLt : (K15Run1Inv.fired inv) r l < 8 := by
    have := (List.getElem?_eq_some_iff.mp hpc.1).1; simpa [k15RoundGroups] using this
  have hget := (List.getElem?_eq_some_iff.mp hpc.1).2
  have htNil : t = [] ∧ h = k15RoundEm 0 1 r l ⟨(K15Run1Inv.fired inv) r l, hfLt⟩ := by
    have ht0 : (k15RoundGroups 0 1 r l)[(K15Run1Inv.fired inv) r l].2 = [] := by
      obtain ⟨j, hj⟩ : ∃ j, (K15Run1Inv.fired inv) r l = j := ⟨_, rfl⟩
      have hjl : j < 8 := by omega
      simp only [hj]; interval_cases j <;> rfl
    exact ⟨(congrArg Prod.snd hget).symm.trans ht0, (congrArg Prod.fst hget).symm⟩
  obtain ⟨rfl, rfl⟩ := htNil
  have hacc : (k15RoundEm 0 1 r l ⟨(K15Run1Inv.fired inv) r l, hfLt⟩).event.AccessibleBy
      (k15CursorLaunch putCellWrites).symm (laneAgent r l) := by
    intro kind p mode hmem
    obtain ⟨j, hj⟩ : ∃ j, (K15Run1Inv.fired inv) r l = j := ⟨_, rfl⟩
    have hjl : j < 8 := by omega
    simp only [hj] at hmem
    interval_cases j <;> simp [k15RoundEm, k15RoundGroups, Event.accesses, Bump.accesses] at hmem
    all_goals (rcases hmem with ⟨_, hp, _⟩ <;> (rw [hp]; exact ⟨trivial, Or.inr rfl⟩))
  have hfireEx : ∃ mem pend rv, Fire (k15CursorLaunch putCellWrites) c.toMachine
      (k15RoundEm 0 1 r l ⟨(K15Run1Inv.fired inv) r l, hfLt⟩) mem pend rv := by
    obtain ⟨j, hj⟩ : ∃ j, (K15Run1Inv.fired inv) r l = j := ⟨_, rfl⟩
    have hjl : j < 8 := by omega
    simp only [hj] at hen1 hen3 hen5 hen7 ⊢
    interval_cases j
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := (K15Run1Inv.flag0Val inv) l r
      have hge1 := hen1 rfl
      have hnz : (K15Run1Inv.fired inv) l r ≠ 0 := by omega
      simp only [hnz, ↓reduceIte] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddr r (0 + l.val))) .eq 1 (.atomic .sys .acquire) 1
        (by simpa [Machine.count?] using hfl) rfl⟩
    · have hph := (K15Run1Inv.phaseVal inv) r
      exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => hph)⟩
    · have hph := (K15Run1Inv.phaseVal inv) r
      have h30 := hen3 rfl 0; have h31 := hen3 rfl 1
      have hle0 := (K15Run1Inv.firedLe inv) r 0; have hle1 := (K15Run1Inv.firedLe inv) r 1
      have hge2 : 2 ≤ (if (K15Run1Inv.fired inv) r 0 ≤ 2 then 0 else if (K15Run1Inv.fired inv) r 0 ≤ 6 then 1 else 2) +
          (if (K15Run1Inv.fired inv) r 1 ≤ 2 then 0 else if (K15Run1Inv.fired inv) r 1 ≤ 6 then 1 else 2) := by split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounter r 0) .ge 2 (.atomic .cta .acquire) _ hph hge2⟩
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := (K15Run1Inv.flag1Val inv) l r
      have hge5 := hen5 rfl
      have hgt4 : ¬ ((K15Run1Inv.fired inv) l r ≤ 4) := by omega
      simp only [hgt4, ↓reduceIte] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddr r (2 + l.val))) .eq 1 (.atomic .sys .acquire) 1
        (by simpa [Machine.count?] using hfl) rfl⟩
    · have hph := (K15Run1Inv.phaseVal inv) r
      exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => hph)⟩
    · have hph := (K15Run1Inv.phaseVal inv) r
      have h70 := hen7 rfl 0; have h71 := hen7 rfl 1
      have hge4 : 4 ≤ (if (K15Run1Inv.fired inv) r 0 ≤ 2 then 0 else if (K15Run1Inv.fired inv) r 0 ≤ 6 then 1 else 2) +
          (if (K15Run1Inv.fired inv) r 1 ≤ 2 then 0 else if (K15Run1Inv.fired inv) r 1 ≤ 6 then 1 else 2) := by split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounter r 0) .ge 4 (.atomic .cta .acquire) _ hph hge4⟩
  obtain ⟨mem, pend, rv, hfire⟩ := hfireEx
  have hact : (k15RoundEm 0 1 r l ⟨(K15Run1Inv.fired inv) r l, hfLt⟩).actor = laneAgent r l := by
    obtain ⟨j, hj⟩ : ∃ j, (K15Run1Inv.fired inv) r l = j := ⟨_, rfl⟩
    have hjl : j < 8 := by omega
    simp only [hj]; interval_cases j <;> rfl
  have hfg : FireGroup (k15CursorLaunch putCellWrites) (laneAgent r l) c.toMachine
      [k15RoundEm 0 1 r l ⟨(K15Run1Inv.fired inv) r l, hfLt⟩]
      ⟨mem, c.history ++ [.issued (laneAgent r l) (k15RoundEm 0 1 r l ⟨(K15Run1Inv.fired inv) r l, hfLt⟩)], pend⟩ [rv] :=
    FireGroup.cons (by rw [hact]; exact hacc)
      (fun _ p _ _ => k15Run1Inv_not_inFlight inv p)
      (not_pendingFence_of_empty (K15Run1Inv.pendingEmpty inv)) hfire (FireGroup.nil _)
  have hst : step (k15CursorLaunch putCellWrites) c (.agent (laneAgent r l)) _ :=
    step.fire atPC (by intro x hx; simp at hx; subst hx; rw [hact]; simp [Agent.within]) hfg
  obtain ⟨inv'⟩ := k15Run1Inv_step ⟨inv⟩ hst
  refine ⟨_, hst, ⟨inv'⟩, fun a hne => Function.update_of_ne hne _ _,
    ⟨cont [rv], Function.update_self _ _ _⟩, fun r' l' => ?_⟩
  rw [issuedCount_append_issued]
  by_cases hrl : r = r' ∧ l = l'
  · rcases hrl with ⟨rfl, rfl⟩; simp
  · have hne : laneAgent r l ≠ laneAgent r' l' := fun h => hrl (laneAgent_inj h)
    simp [hne, hrl]

/-- Non-vacuity witness for `#1208` Part 1: `k15CursorLaunch putCellWrites`
has an explicit complete run from `k15ZeroInit` (lockstep across all 4 lanes),
so `k15_oneRound_concrete_hb` and `k15_host_n_word_allocation_oob` apply to a
real reachable completed configuration. -/
theorem k15_oneRound_completes_concrete :
    ∃ sched final,
      Run (k15CursorLaunch putCellWrites) ((k15CursorLaunch putCellWrites).initial k15ZeroInit) sched final ∧
      Complete final ∧
      (∀ r : Fin 2, ∀ k : Fin 4, (final.mem.cell (flagAddr r k.val)).readAs .nat = some 1) ∧
      ∃ pos : Fin 2 → Fin 2 → Fin 8 → Nat,
        HB (k15CursorLaunch putCellWrites) final.history (payload1 0 0)
          (pos 0 0 ⟨2, by omega⟩) (pos 1 1 ⟨7, by omega⟩) ∧
        HB (k15CursorLaunch putCellWrites) final.history (payload1 1 0)
          (pos 1 0 ⟨2, by omega⟩) (pos 0 1 ⟨7, by omega⟩) := by
  have hstepRound : ∀ (k : Nat), k < 8 → ∀ (c : Config K15State) (inv : K15Run1Inv putCellWrites c),
      (∀ r l : Fin 2, (K15Run1Inv.fired inv) r l = k ∧ ∃ st, c.pc (laneAgent r l) = some (.ready st)) →
      ∃ s d, Run (k15CursorLaunch putCellWrites) c s d ∧
        ∃ inv' : K15Run1Inv putCellWrites d,
          ∀ r l : Fin 2, (K15Run1Inv.fired inv') r l = k + 1 ∧ ∃ st, d.pc (laneAgent r l) = some (.ready st) := by
    intro k hk c0 inv0 hall0
    have h00 := (hall0 0 0).2; obtain ⟨st00, hpc00⟩ := h00
    obtain ⟨c1, hs1, ⟨inv1⟩, hoth1, hw1, _, hc1⟩ := k15Run1_seg_step inv0 0 0 hpc00
    have h01 : ∃ st, c1.pc (laneAgent 0 1) = some (.ready st) := by
      rw [hoth1 _ (by decide)]; exact (hall0 0 1).2
    obtain ⟨st01, hpc01⟩ := h01
    obtain ⟨c2, hs2, ⟨inv2⟩, hoth2, hw2, _, hc2⟩ := k15Run1_seg_step inv1 0 1 hpc01
    have h10 : ∃ st, c2.pc (laneAgent 1 0) = some (.ready st) := by
      rw [hoth2 _ (by decide), hoth1 _ (by decide)]; exact (hall0 1 0).2
    obtain ⟨st10, hpc10⟩ := h10
    obtain ⟨c3, hs3, ⟨inv3⟩, hoth3, hw3, _, hc3⟩ := k15Run1_seg_step inv2 1 0 hpc10
    have h11 : ∃ st, c3.pc (laneAgent 1 1) = some (.ready st) := by
      rw [hoth3 _ (by decide), hoth2 _ (by decide), hoth1 _ (by decide)]; exact (hall0 1 1).2
    obtain ⟨st11, hpc11⟩ := h11
    obtain ⟨c4, hs4, ⟨inv4⟩, hoth4, hw4, _, hc4⟩ := k15Run1_seg_step inv3 1 1 hpc11
    have hf4 : ∀ r l : Fin 2, (K15Run1Inv.fired inv4) r l = k := fun r l => by
      rw [k15Run1Inv_fired_eq inv4, hc4, hc3, hc2, hc1, ← k15Run1Inv_fired_eq inv0, (hall0 r l).1]
    have hinv1f : (K15Run1Inv.fired inv1) 0 1 = k := by
      rw [k15Run1Inv_fired_eq inv1, hc1, ← k15Run1Inv_fired_eq inv0, (hall0 0 1).1]
    have hinv2f : (K15Run1Inv.fired inv2) 1 0 = k := by
      rw [k15Run1Inv_fired_eq inv2, hc2, hc1, ← k15Run1Inv_fired_eq inv0, (hall0 1 0).1]
    have hinv3f : (K15Run1Inv.fired inv3) 1 1 = k := by
      rw [k15Run1Inv_fired_eq inv3, hc3, hc2, hc1, ← k15Run1Inv_fired_eq inv0, (hall0 1 1).1]
    obtain ⟨h00, t00, cont00, hw00⟩ := hw1 (by rw [(hall0 0 0).1]; exact hk)
    obtain ⟨h01, t01, cont01, hw01⟩ := hw2 (by rw [hinv1f]; exact hk)
    obtain ⟨h10, t10, cont10, hw10⟩ := hw3 (by rw [hinv2f]; exact hk)
    obtain ⟨h11, t11, cont11, hw11⟩ := hw4 (by rw [hinv3f]; exact hk)
    have hpc4_00 : c4.pc (laneAgent 0 0) = some (.waiting h00 t00 cont00) := by
      rw [hoth4 _ (by decide), hoth3 _ (by decide), hoth2 _ (by decide)]; exact hw00
    obtain ⟨c5, hs5, ⟨inv5⟩, hoth5, hr5, hc5⟩ := k15Run1_fire_step inv4 0 0 hpc4_00
      (by intro h; simp only [hf4] at h ⊢; omega)
      (by intro h u; simp only [hf4] at h ⊢; omega)
      (by intro h; simp only [hf4] at h ⊢; omega)
      (by intro h u; simp only [hf4] at h ⊢; omega)
    have hf5 : ∀ r l : Fin 2, (K15Run1Inv.fired inv5) r l = k + if (0 : Fin 2) = r ∧ (0 : Fin 2) = l then 1 else 0 := fun r l => by
      rw [k15Run1Inv_fired_eq inv5, hc5, ← k15Run1Inv_fired_eq inv4, hf4]
    have hpc5_01 : c5.pc (laneAgent 0 1) = some (.waiting h01 t01 cont01) := by
      rw [hoth5 _ (by decide), hoth4 _ (by decide), hoth3 _ (by decide)]; exact hw01
    obtain ⟨c6, hs6, ⟨inv6⟩, hoth6, hr6, hc6⟩ := k15Run1_fire_step inv5 0 1 hpc5_01
      (by intro h; simp only [hf5] at h ⊢; split_ifs at h ⊢ <;> omega)
      (by intro h u; fin_cases u <;> (simp only [hf5] at h ⊢; split_ifs at h ⊢ <;> omega))
      (by intro h; simp only [hf5] at h ⊢; split_ifs at h ⊢ <;> omega)
      (by intro h u; fin_cases u <;> (simp only [hf5] at h ⊢; split_ifs at h ⊢ <;> omega))
    have hf6 : ∀ r l : Fin 2, (K15Run1Inv.fired inv6) r l = k +
        (if (0 : Fin 2) = r ∧ (0 : Fin 2) = l then 1 else 0) +
        (if (0 : Fin 2) = r ∧ (1 : Fin 2) = l then 1 else 0) := fun r l => by
      rw [k15Run1Inv_fired_eq inv6, hc6, ← k15Run1Inv_fired_eq inv5, hf5]
    have hpc6_10 : c6.pc (laneAgent 1 0) = some (.waiting h10 t10 cont10) := by
      rw [hoth6 _ (by decide), hoth5 _ (by decide), hoth4 _ (by decide)]; exact hw10
    obtain ⟨c7, hs7, ⟨inv7⟩, hoth7, hr7, hc7⟩ := k15Run1_fire_step inv6 1 0 hpc6_10
      (by intro h; simp only [hf6] at h ⊢; split_ifs at h ⊢ <;> omega)
      (by intro h u; fin_cases u <;> (simp only [hf6] at h ⊢; split_ifs at h ⊢ <;> omega))
      (by intro h; simp only [hf6] at h ⊢; split_ifs at h ⊢ <;> omega)
      (by intro h u; fin_cases u <;> (simp only [hf6] at h ⊢; split_ifs at h ⊢ <;> omega))
    have hf7 : ∀ r l : Fin 2, (K15Run1Inv.fired inv7) r l = k +
        (if (0 : Fin 2) = r ∧ (0 : Fin 2) = l then 1 else 0) +
        (if (0 : Fin 2) = r ∧ (1 : Fin 2) = l then 1 else 0) +
        (if (1 : Fin 2) = r ∧ (0 : Fin 2) = l then 1 else 0) := fun r l => by
      rw [k15Run1Inv_fired_eq inv7, hc7, ← k15Run1Inv_fired_eq inv6, hf6]
    have hpc7_11 : c7.pc (laneAgent 1 1) = some (.waiting h11 t11 cont11) := by
      rw [hoth7 _ (by decide), hoth6 _ (by decide), hoth5 _ (by decide)]; exact hw11
    obtain ⟨c8, hs8, ⟨inv8⟩, hoth8, hr8, hc8⟩ := k15Run1_fire_step inv7 1 1 hpc7_11
      (by intro h; simp only [hf7] at h ⊢; split_ifs at h ⊢ <;> omega)
      (by intro h u; fin_cases u <;> (simp only [hf7] at h ⊢; split_ifs at h ⊢ <;> omega))
      (by intro h; simp only [hf7] at h ⊢; split_ifs at h ⊢ <;> omega)
      (by intro h u; fin_cases u <;> (simp only [hf7] at h ⊢; split_ifs at h ⊢ <;> omega))
    refine ⟨_, c8,
      .cons hs1 (.cons hs2 (.cons hs3 (.cons hs4 (.cons hs5 (.cons hs6 (.cons hs7 (.cons hs8 (.nil _)))))))),
      inv8, fun r l => ?_⟩
    constructor
    · rw [k15Run1Inv_fired_eq inv8, hc8, ← k15Run1Inv_fired_eq inv7, hf7]
      fin_cases r <;> fin_cases l <;> simp
    · fin_cases r <;> fin_cases l
      · rw [hoth8 _ (by decide), hoth7 _ (by decide), hoth6 _ (by decide)]; exact hr5
      · rw [hoth8 _ (by decide), hoth7 _ (by decide)]; exact hr6
      · rw [hoth8 _ (by decide)]; exact hr7
      · exact hr8
  have hreach : ∀ m ≤ 8, ∃ s d,
      Run (k15CursorLaunch putCellWrites) ((k15CursorLaunch putCellWrites).initial k15ZeroInit) s d ∧
      ∃ inv : K15Run1Inv putCellWrites d,
        ∀ r l : Fin 2, (K15Run1Inv.fired inv) r l = m ∧ ∃ st, d.pc (laneAgent r l) = some (.ready st) := by
    intro m hm
    induction m with
    | zero =>
        obtain ⟨inv0⟩ := k15Run1Inv_initial putCellWrites k15ZeroInit k15ZeroInit_flagsZero
        refine ⟨[], _, .nil _, inv0, fun r l => ⟨?_, ?_⟩⟩
        · rw [k15Run1Inv_fired_eq inv0]; rfl
        · simp only [Launch.initial, k15CursorLaunch]
          split
          · exact ⟨_, rfl⟩
          · rename_i h'; rw [k15ThreadSpec_lane r l] at h'; cases h'
    | succ m ih =>
        obtain ⟨s₁, d₁, hr₁, inv₁, hall₁⟩ := ih (by omega)
        obtain ⟨s₂, d₂, hr₂, inv₂, hall₂⟩ := hstepRound m (by omega) d₁ inv₁ hall₁
        exact ⟨s₁ ++ s₂, d₂, run_append hr₁ hr₂, inv₂, hall₂⟩
  obtain ⟨s8, d8, hr8, inv8, hall8⟩ := hreach 8 (le_refl _)
  obtain ⟨st00, hpc00⟩ := (hall8 0 0).2
  obtain ⟨f1, hs1, ⟨invf1⟩, hoth1, _, hfin1, hc1⟩ := k15Run1_seg_step inv8 0 0 hpc00
  have hpc01 : ∃ st, f1.pc (laneAgent 0 1) = some (.ready st) := by rw [hoth1 _ (by decide)]; exact (hall8 0 1).2
  obtain ⟨st01, hpc01⟩ := hpc01
  obtain ⟨f2, hs2, ⟨invf2⟩, hoth2, _, hfin2, hc2⟩ := k15Run1_seg_step invf1 0 1 hpc01
  have hpc10 : ∃ st, f2.pc (laneAgent 1 0) = some (.ready st) := by
    rw [hoth2 _ (by decide), hoth1 _ (by decide)]; exact (hall8 1 0).2
  obtain ⟨st10, hpc10⟩ := hpc10
  obtain ⟨f3, hs3, ⟨invf3⟩, hoth3, _, hfin3, hc3⟩ := k15Run1_seg_step invf2 1 0 hpc10
  have hpc11 : ∃ st, f3.pc (laneAgent 1 1) = some (.ready st) := by
    rw [hoth3 _ (by decide), hoth2 _ (by decide), hoth1 _ (by decide)]; exact (hall8 1 1).2
  obtain ⟨st11, hpc11⟩ := hpc11
  obtain ⟨f4, hs4, ⟨invf4⟩, hoth4, _, hfin4, _⟩ := k15Run1_seg_step invf3 1 1 hpc11
  have hrun : Run (k15CursorLaunch putCellWrites) ((k15CursorLaunch putCellWrites).initial k15ZeroInit) _ f4 :=
    run_append hr8 (.cons hs1 (.cons hs2 (.cons hs3 (.cons hs4 (.nil _)))))
  have hcomp : Complete f4 := by
    refine ⟨fun a => ?_, fun o ho => by rw [(K15Run1Inv.pendingEmpty invf4)] at ho; simp at ho⟩
    by_cases hsome : (f4.pc a).isSome
    · obtain ⟨r, l, rfl⟩ := (K15Run1Inv.liveOnly invf4) a hsome
      fin_cases r <;> fin_cases l
      · rw [hoth4 _ (by decide), hoth3 _ (by decide), hoth2 _ (by decide)]
        exact hfin1 (hall8 0 0).1
      · rw [hoth4 _ (by decide), hoth3 _ (by decide)]
        exact hfin2 (by rw [k15Run1Inv_fired_eq invf1, hc1, ← k15Run1Inv_fired_eq inv8, (hall8 0 1).1])
      · rw [hoth4 _ (by decide)]
        exact hfin3 (by rw [k15Run1Inv_fired_eq invf2, hc2, hc1, ← k15Run1Inv_fired_eq inv8, (hall8 1 0).1])
      · exact hfin4 (by rw [k15Run1Inv_fired_eq invf3, hc3, hc2, hc1, ← k15Run1Inv_fired_eq inv8, (hall8 1 1).1])
    · exact Option.not_isSome_iff_eq_none.mp hsome
  obtain ⟨hflags, pos, hhb0, hhb1⟩ := k15_oneRound_concrete_hb _ f4 hrun hcomp
  exact ⟨_, f4, hrun, hcomp, hflags, pos, hhb0, hhb1⟩

private theorem k15Run2Inv_fired_eq {init : DistState} {s : Schedule} {c : Config K15TwoRoundState}
    (inv : K15Run2Inv putCellWrites payloadSegs init s c) (r l : Fin 2) :
    (K15Run2Inv.fired inv) r l = issuedCount (laneAgent r l) c.history := by
  symm
  refine issuedCount_eq_of_pos ((K15Run2Inv.posLt inv) r l) ((K15Run2Inv.posMono inv) r l)
    (fun k => ⟨_, (K15Run2Inv.posIssued inv) r l k⟩) ?_
  intro idx hlt e hx
  rcases (K15Run2Inv.histClassify inv) idx hlt _ hx with ⟨_, _, _, _, _, h⟩ | ⟨r', l', k', hidx, h⟩
  · cases h
  · injection h with ha
    obtain ⟨rfl, rfl⟩ := laneAgent_inj ha.symm
    exact ⟨k', hidx⟩

private theorem k15Run2Inv_not_inFlight {init : DistState} {s : Schedule} {c : Config K15TwoRoundState}
    (inv : K15Run2Inv putCellWrites payloadSegs init s c) (p : Addr) :
    ¬ InFlight c.trace p := by
  apply not_inFlight_of_no_init
  intro x hx t heq
  simp only [Machine.trace, List.mem_filterMap] at hx
  obtain ⟨occ, hocc, hsome⟩ := hx
  obtain ⟨i, hi, heqi⟩ := List.mem_iff_getElem.mp hocc
  have hget : c.history[i]? = some occ := by rw [List.getElem?_eq_getElem hi, heqi]
  rcases (K15Run2Inv.histClassify inv) i hi occ hget with ⟨_, _, _, _, _, rfl⟩ | ⟨r', l', k', _, rfl⟩
  · simp [Occurrence.event?] at hsome
  · simp only [Occurrence.event?, Option.some.injEq] at hsome
    subst hsome
    obtain ⟨j, hj⟩ : ∃ j, k'.val = j := ⟨_, rfl⟩
    have hjl : j < 16 := by have := (K15Run2Inv.firedLe inv) r' l'; have := k'.isLt; omega
    simp only [hj] at heq
    interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq

private theorem k15Run2_seg_step {s : Schedule} {c : Config K15TwoRoundState}
    (hpre : Run (k15TwoRoundLaunch putCellWrites payloadSegs)
      ((k15TwoRoundLaunch putCellWrites payloadSegs).initial k15ZeroInit) s c)
    (inv : K15Run2Inv putCellWrites payloadSegs k15ZeroInit s c)
    (r l : Fin 2) {st : K15TwoRoundState} (atPC : c.pc (laneAgent r l) = some (.ready st)) :
    ∃ d, step (k15TwoRoundLaunch putCellWrites payloadSegs) c (.agent (laneAgent r l)) d ∧
      Nonempty (K15Run2Inv putCellWrites payloadSegs k15ZeroInit (s ++ [.agent (laneAgent r l)]) d) ∧
      (∀ a, a ≠ laneAgent r l → d.pc a = c.pc a) ∧
      ((K15Run2Inv.fired inv) r l < 16 → ∃ h t cont, d.pc (laneAgent r l) = some (.waiting h t cont)) ∧
      ((K15Run2Inv.fired inv) r l = 16 → d.pc (laneAgent r l) = none) ∧
      (∀ r' l', issuedCount (laneAgent r' l') d.history = issuedCount (laneAgent r' l') c.history) := by
  have hpc := (K15Run2Inv.pcSync inv) r l
  rw [atPC] at hpc
  have hbr := k15LaneArgs_byteRangeRespects r l
  have hsegRun : ∃ mem,
      (((k15TwoRoundLaunch putCellWrites payloadSegs).program (laneAgent r l)).segment st).agent = laneAgent r l ∧
      (∀ p ∈ (((k15TwoRoundLaunch putCellWrites payloadSegs).program (laneAgent r l)).segment st).reads c.mem ∪
             (((k15TwoRoundLaunch putCellWrites payloadSegs).program (laneAgent r l)).segment st).writes c.mem,
        AccessibleAt (k15TwoRoundLaunch putCellWrites payloadSegs).symm (laneAgent r l) p) ∧
      (((k15TwoRoundLaunch putCellWrites payloadSegs).program (laneAgent r l)).segment st).run c.mem = some mem := by
    cases st with
    | pre r' l' =>
        rcases hpc with ⟨hr', hl', _⟩; subst r'; subst l'
        rw [k15TwoRoundLaunch_prog]
        let mem₁ := c.mem.putCell (payload1 r l) (.of .nat (10 * r.val + l.val + 1))
        have hrf := Body.start_readFree (k15Body_readFree r)
        have hcuts := (k15Cuts_any_state_target1 r l (mem₁.view (laneAgent r l))).1
        unfold cuts at hcuts
        obtain ⟨prep, hprep, _⟩ := Option.bind_eq_some_iff.mp hcuts
        have hpl : prepareLocal (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 1).start mem₁ = some prep := hprep
        have hent : enterDist (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 1).start mem₁ = some mem₁ := by
          simp [enterDist, hrf.1]
        have runs := Cursor.prepare_code_runs hprep
          (show _ = some (mem₁.view (laneAgent r l)) by simp [Cursor.enter, Body.start, guard])
        refine ⟨mem₁.setView (laneAgent r l) prep.evaluated.state, rfl, ?_, ?_⟩
        · intro p hp
          dsimp only [seqCallerAndEntry] at hp
          rcases hp with hpre | hpre
          · simp [payloadSegs, prePayloadSeg] at hpre
          · simp only [payloadSegs, prePayloadSeg, Set.mem_singleton_iff] at hpre
            subst hpre; exact ⟨trivial, Or.inr rfl⟩
        · dsimp only [seqCallerAndEntry, payloadSegs, prePayloadSeg, agentProgramLocal]
          rw [Option.bind_some, hpl, hent]
          simp [Segment.ofStmts, k15LaneArgs, runs]
    | round1 r' l' rem cur hrf _ =>
        rcases hpc with ⟨hr', hl', _, _, _, s₀, n, agree, hcut, _⟩; subst r'; subst l'
        rw [k15TwoRoundLaunch_prog]
        have hprepEx : ∃ prep, cur.prepare (k15LaneArgs r l) s₀ = some prep := by
          cases n with
          | zero => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
          | succ n' => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
        obtain ⟨prep, hprep⟩ := hprepEx
        obtain ⟨prep', hprep', _, _, _, enter⟩ := prepare_agree hbr hrf agree hprep
        have hpl : prepareLocal (k15LaneArgs r l) cur c.mem = some prep' := hprep'
        have hent : enterDist (k15LaneArgs r l) cur c.mem = some c.mem := by simp [enterDist, hrf.1]
        have runs := Cursor.prepare_code_runs hprep' enter
        refine ⟨c.mem.setView (laneAgent r l) prep'.evaluated.state, rfl, ?_, ?_⟩
        · intro p hp
          dsimp only [agentProgramLocal] at hp; rw [hpl, hent] at hp
          exact accessibleAt_ofStmts r l _ c.mem p hp
        · dsimp only [agentProgramLocal]; rw [hpl, hent]; simp [Segment.ofStmts, k15LaneArgs, runs]
    | mid r' l' =>
        rcases hpc with ⟨hr', hl', _⟩; subst r'; subst l'
        rw [k15TwoRoundLaunch_prog]
        let mem₁ := c.mem.putCell (payload2 r l) (c.mem.cell (payload1 l r))
        have hrf := Body.start_readFree (k15Body2_readFree r)
        have hcuts := (k15Cuts_any_state_target2 r l (mem₁.view (laneAgent r l))).1
        unfold cuts at hcuts
        obtain ⟨prep, hprep, _⟩ := Option.bind_eq_some_iff.mp hcuts
        have hpl : prepareLocal (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 2).start mem₁ = some prep := hprep
        have hent : enterDist (k15LaneArgs r l) (k15Body "flag" r.val r.val 2 2).start mem₁ = some mem₁ := by
          simp [enterDist, hrf.1]
        have runs := Cursor.prepare_code_runs hprep
          (show _ = some (mem₁.view (laneAgent r l)) by simp [Cursor.enter, Body.start, guard])
        refine ⟨mem₁.setView (laneAgent r l) prep.evaluated.state, rfl, ?_, ?_⟩
        · intro p hp
          dsimp only [seqCallerAndEntry] at hp
          rcases hp with hmid | hmid
          · simp only [payloadSegs, midPayloadSeg, Set.mem_singleton_iff] at hmid
            subst hmid; exact ⟨trivial, Or.inr rfl⟩
          · simp only [payloadSegs, midPayloadSeg, Set.mem_singleton_iff] at hmid
            subst hmid; exact ⟨trivial, Or.inr rfl⟩
        · dsimp only [seqCallerAndEntry, payloadSegs, midPayloadSeg, agentProgramLocal]
          rw [Option.bind_some, hpl, hent]
          simp [Segment.ofStmts, k15LaneArgs, runs]
    | round2 r' l' rem cur hrf _ =>
        rcases hpc with ⟨hr', hl', _, _, _, s₀, n, agree, hcut, _⟩; subst r'; subst l'
        rw [k15TwoRoundLaunch_prog]
        have hprepEx : ∃ prep, cur.prepare (k15LaneArgs r l) s₀ = some prep := by
          cases n with
          | zero => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
          | succ n' => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
        obtain ⟨prep, hprep⟩ := hprepEx
        obtain ⟨prep', hprep', _, _, _, enter⟩ := prepare_agree hbr hrf agree hprep
        have hpl : prepareLocal (k15LaneArgs r l) cur c.mem = some prep' := hprep'
        have hent : enterDist (k15LaneArgs r l) cur c.mem = some c.mem := by simp [enterDist, hrf.1]
        have runs := Cursor.prepare_code_runs hprep' enter
        refine ⟨c.mem.setView (laneAgent r l) prep'.evaluated.state, rfl, ?_, ?_⟩
        · intro p hp
          dsimp only [agentProgramLocal] at hp; rw [hpl, hent] at hp
          exact accessibleAt_ofStmts r l _ c.mem p hp
        · dsimp only [agentProgramLocal]; rw [hpl, hent]; simp [Segment.ofStmts, k15LaneArgs, runs]
    | post r' l' =>
        rcases hpc with ⟨hr', hl', _⟩; subst r'; subst l'
        rw [k15TwoRoundLaunch_prog]
        refine ⟨c.mem, rfl, ?_, rfl⟩
        intro p hp
        rcases hp with hp | hp
        · simp only [payloadSegs, postPayloadSeg, Set.mem_singleton_iff] at hp
          subst hp; exact ⟨trivial, Or.inr rfl⟩
        · simp [payloadSegs, postPayloadSeg] at hp
  obtain ⟨mem, hown, hacc, hrun⟩ := hsegRun
  have hst : step (k15TwoRoundLaunch putCellWrites payloadSegs) c (.agent (laneAgent r l)) _ :=
    step.segment atPC rfl hown (fun p hp => ⟨hacc p hp, k15Run2Inv_not_inFlight inv p⟩) hrun
  obtain ⟨inv'⟩ := k15Run2Inv_step hpre ⟨inv⟩ hst
  refine ⟨_, hst, ⟨inv'⟩, fun a hne => Function.update_of_ne hne _ _, ?_, ?_,
    fun r' l' => issuedCount_append_segment _ _ _ _ _⟩
  · intro hlt
    have hpc' := (K15Run2Inv.pcSync inv') r l
    have hfeq : (K15Run2Inv.fired inv') r l = (K15Run2Inv.fired inv) r l := by
      rw [k15Run2Inv_fired_eq inv', k15Run2Inv_fired_eq inv]; exact issuedCount_append_segment _ _ _ _ _
    cases hcur : (((k15TwoRoundLaunch putCellWrites payloadSegs).program (laneAgent r l)).next st c.mem).cursor with
    | none => simp only [Function.update_self, hcur] at hpc'; omega
    | some cur =>
        cases cur with
        | ready _ =>
            cases hnx : ((k15TwoRoundLaunch putCellWrites payloadSegs).program (laneAgent r l)).next st c.mem <;>
              simp [hnx, Next.cursor] at hcur
        | waiting h t cont => exact ⟨h, t, cont, by simp⟩
  · intro h16
    have hpc' := (K15Run2Inv.pcSync inv') r l
    have hfeq : (K15Run2Inv.fired inv') r l = 16 := by
      rw [k15Run2Inv_fired_eq inv', issuedCount_append_segment, ← k15Run2Inv_fired_eq inv, h16]
    cases hcur : (((k15TwoRoundLaunch putCellWrites payloadSegs).program (laneAgent r l)).next st c.mem).cursor with
    | none => simp
    | some cur =>
        cases cur with
        | ready _ =>
            cases hnx : ((k15TwoRoundLaunch putCellWrites payloadSegs).program (laneAgent r l)).next st c.mem <;>
              simp [hnx, Next.cursor] at hcur
        | waiting h t cont =>
            simp only [Function.update_self, hcur, hfeq] at hpc'
            obtain ⟨hlt', _, _, _⟩ := hpc'
            omega

private theorem k15Run2_fire_step {s : Schedule} {c : Config K15TwoRoundState}
    (hpre : Run (k15TwoRoundLaunch putCellWrites payloadSegs)
      ((k15TwoRoundLaunch putCellWrites payloadSegs).initial k15ZeroInit) s c)
    (inv : K15Run2Inv putCellWrites payloadSegs k15ZeroInit s c)
    (r l : Fin 2) {h : Emission} {t : List Emission} {cont : List (Option MemCell) → K15TwoRoundState}
    (atPC : c.pc (laneAgent r l) = some (.waiting h t cont))
    (hen1 : (K15Run2Inv.fired inv) r l = 1 → 1 ≤ (K15Run2Inv.fired inv) l r ∧ (K15Run2Inv.fired inv) l r < 9)
    (hen3 : (K15Run2Inv.fired inv) r l = 3 → ∀ u : Fin 2, 3 ≤ (K15Run2Inv.fired inv) r u)
    (hen5 : (K15Run2Inv.fired inv) r l = 5 → 5 ≤ (K15Run2Inv.fired inv) l r ∧ (K15Run2Inv.fired inv) l r < 13)
    (hen7 : (K15Run2Inv.fired inv) r l = 7 → ∀ u : Fin 2, 7 ≤ (K15Run2Inv.fired inv) r u)
    (hen9 : (K15Run2Inv.fired inv) r l = 9 → 9 ≤ (K15Run2Inv.fired inv) l r)
    (hen11 : (K15Run2Inv.fired inv) r l = 11 → ∀ u : Fin 2, 11 ≤ (K15Run2Inv.fired inv) r u)
    (hen13 : (K15Run2Inv.fired inv) r l = 13 → 13 ≤ (K15Run2Inv.fired inv) l r)
    (hen15 : (K15Run2Inv.fired inv) r l = 15 → ∀ u : Fin 2, 15 ≤ (K15Run2Inv.fired inv) r u) :
    ∃ d, step (k15TwoRoundLaunch putCellWrites payloadSegs) c (.agent (laneAgent r l)) d ∧
      Nonempty (K15Run2Inv putCellWrites payloadSegs k15ZeroInit (s ++ [.agent (laneAgent r l)]) d) ∧
      (∀ a, a ≠ laneAgent r l → d.pc a = c.pc a) ∧
      (∃ st', d.pc (laneAgent r l) = some (.ready st')) ∧
      (∀ r' l', issuedCount (laneAgent r' l') d.history =
        issuedCount (laneAgent r' l') c.history + if r = r' ∧ l = l' then 1 else 0) := by
  have hpc := (K15Run2Inv.pcSync inv) r l
  rw [atPC] at hpc
  obtain ⟨hfLt, rfl, rfl, _⟩ := hpc
  have hacc : (k15TwoEm r l ⟨(K15Run2Inv.fired inv) r l, hfLt⟩).event.AccessibleBy
      (k15TwoRoundLaunch putCellWrites payloadSegs).symm (laneAgent r l) := by
    intro kind p mode hmem
    obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r l = j := ⟨_, rfl⟩
    have hjl : j < 16 := by omega
    simp only [hj] at hmem
    interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups, Event.accesses, Bump.accesses] at hmem
    all_goals (rcases hmem with ⟨_, hp, _⟩ <;> (rw [hp]; exact ⟨trivial, Or.inr rfl⟩))
  have hfireEx : ∃ mem pend rv, Fire (k15TwoRoundLaunch putCellWrites payloadSegs) c.toMachine
      (k15TwoEm r l ⟨(K15Run2Inv.fired inv) r l, hfLt⟩) mem pend rv := by
    obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r l = j := ⟨_, rfl⟩
    have hjl : j < 16 := by omega
    simp only [hj] at hen1 hen3 hen5 hen7 hen9 hen11 hen13 hen15 ⊢
    interval_cases j
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := (K15Run2Inv.flag0Val inv) l r
      obtain ⟨hlo, hhi⟩ := hen1 rfl
      have hv : (if 9 ≤ (K15Run2Inv.fired inv) l r then 2 else if 1 ≤ (K15Run2Inv.fired inv) l r then 1 else 0) = 1 := by
        split_ifs <;> omega
      rw [hv] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddr r (0 + l.val))) .eq 1 (.atomic .sys .acquire) 1
        (by simpa [Machine.count?] using hfl) rfl⟩
    · exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => (K15Run2Inv.phase0Val inv) r)⟩
    · have hph := (K15Run2Inv.phase0Val inv) r
      have h30 := hen3 rfl 0; have h31 := hen3 rfl 1
      have hge2 : 2 ≤ (if (K15Run2Inv.fired inv) r 0 ≤ 2 then 0 else if (K15Run2Inv.fired inv) r 0 ≤ 6 then 1 else 2) +
          (if (K15Run2Inv.fired inv) r 1 ≤ 2 then 0 else if (K15Run2Inv.fired inv) r 1 ≤ 6 then 1 else 2) := by split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounter r 0) .ge 2 (.atomic .cta .acquire) _ hph hge2⟩
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := (K15Run2Inv.flag1Val inv) l r
      obtain ⟨hlo, hhi⟩ := hen5 rfl
      have hv : (if 13 ≤ (K15Run2Inv.fired inv) l r then 2 else if 5 ≤ (K15Run2Inv.fired inv) l r then 1 else 0) = 1 := by
        split_ifs <;> omega
      rw [hv] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddr r (2 + l.val))) .eq 1 (.atomic .sys .acquire) 1
        (by simpa [Machine.count?] using hfl) rfl⟩
    · exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => (K15Run2Inv.phase0Val inv) r)⟩
    · have hph := (K15Run2Inv.phase0Val inv) r
      have h70 := hen7 rfl 0; have h71 := hen7 rfl 1
      have hge4 : 4 ≤ (if (K15Run2Inv.fired inv) r 0 ≤ 2 then 0 else if (K15Run2Inv.fired inv) r 0 ≤ 6 then 1 else 2) +
          (if (K15Run2Inv.fired inv) r 1 ≤ 2 then 0 else if (K15Run2Inv.fired inv) r 1 ≤ 6 then 1 else 2) := by split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounter r 0) .ge 4 (.atomic .cta .acquire) _ hph hge4⟩
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := (K15Run2Inv.flag0Val inv) l r
      have hlo := hen9 rfl
      have hv : (if 9 ≤ (K15Run2Inv.fired inv) l r then 2 else if 1 ≤ (K15Run2Inv.fired inv) l r then 1 else 0) = 2 :=
        if_pos hlo
      rw [hv] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddr r (0 + l.val))) .eq 2 (.atomic .sys .acquire) 2
        (by simpa [Machine.count?] using hfl) rfl⟩
    · exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => (K15Run2Inv.phase1Val inv) r)⟩
    · have hph := (K15Run2Inv.phase1Val inv) r
      have h110 := hen11 rfl 0; have h111 := hen11 rfl 1
      have hge2 : 2 ≤ (if (K15Run2Inv.fired inv) r 0 ≤ 10 then 0 else if (K15Run2Inv.fired inv) r 0 ≤ 14 then 1 else 2) +
          (if (K15Run2Inv.fired inv) r 1 ≤ 10 then 0 else if (K15Run2Inv.fired inv) r 1 ≤ 14 then 1 else 2) := by split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounter r 1) .ge 2 (.atomic .cta .acquire) _ hph hge2⟩
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := (K15Run2Inv.flag1Val inv) l r
      have hlo := hen13 rfl
      have hv : (if 13 ≤ (K15Run2Inv.fired inv) l r then 2 else if 5 ≤ (K15Run2Inv.fired inv) l r then 1 else 0) = 2 :=
        if_pos hlo
      rw [hv] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddr r (2 + l.val))) .eq 2 (.atomic .sys .acquire) 2
        (by simpa [Machine.count?] using hfl) rfl⟩
    · exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => (K15Run2Inv.phase1Val inv) r)⟩
    · have hph := (K15Run2Inv.phase1Val inv) r
      have h150 := hen15 rfl 0; have h151 := hen15 rfl 1
      have hge4 : 4 ≤ (if (K15Run2Inv.fired inv) r 0 ≤ 10 then 0 else if (K15Run2Inv.fired inv) r 0 ≤ 14 then 1 else 2) +
          (if (K15Run2Inv.fired inv) r 1 ≤ 10 then 0 else if (K15Run2Inv.fired inv) r 1 ≤ 14 then 1 else 2) := by split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounter r 1) .ge 4 (.atomic .cta .acquire) _ hph hge4⟩
  obtain ⟨mem, pend, rv, hfire⟩ := hfireEx
  have hact : (k15TwoEm r l ⟨(K15Run2Inv.fired inv) r l, hfLt⟩).actor = laneAgent r l := by
    obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r l = j := ⟨_, rfl⟩
    have hjl : j < 16 := by omega
    simp only [hj]; interval_cases j <;> rfl
  have hfg : FireGroup (k15TwoRoundLaunch putCellWrites payloadSegs) (laneAgent r l) c.toMachine
      [k15TwoEm r l ⟨(K15Run2Inv.fired inv) r l, hfLt⟩]
      ⟨mem, c.history ++ [.issued (laneAgent r l) (k15TwoEm r l ⟨(K15Run2Inv.fired inv) r l, hfLt⟩)], pend⟩ [rv] :=
    FireGroup.cons (by rw [hact]; exact hacc)
      (fun _ p _ _ => k15Run2Inv_not_inFlight inv p)
      (not_pendingFence_of_empty (K15Run2Inv.pendingEmpty inv)) hfire (FireGroup.nil _)
  have hst : step (k15TwoRoundLaunch putCellWrites payloadSegs) c (.agent (laneAgent r l)) _ :=
    step.fire atPC (by intro x hx; simp at hx; subst hx; rw [hact]; simp [Agent.within]) hfg
  obtain ⟨inv'⟩ := k15Run2Inv_step hpre ⟨inv⟩ hst
  refine ⟨_, hst, ⟨inv'⟩, fun a hne => Function.update_of_ne hne _ _,
    ⟨cont [rv], Function.update_self _ _ _⟩, fun r' l' => ?_⟩
  rw [issuedCount_append_issued]
  by_cases hrl : r = r' ∧ l = l'
  · rcases hrl with ⟨rfl, rfl⟩; simp
  · have hne : laneAgent r l ≠ laneAgent r' l' := fun h => hrl (laneAgent_inj h)
    simp [hne, hrl]

/-- Non-vacuity witness for `#1208` Part 2: `k15TwoRoundLaunch putCellWrites payloadSegs`
has an explicit complete run from `k15ZeroInit`, instantiating `k15_twoRound_concrete_hb`
on a concrete reachable completed configuration. -/
theorem k15_twoRound_completes_concrete :
    ∃ sched final,
      Run (k15TwoRoundLaunch putCellWrites payloadSegs)
        ((k15TwoRoundLaunch putCellWrites payloadSegs).initial k15ZeroInit) sched final ∧
      Complete final ∧
      (∀ r : Fin 2, ∀ k : Fin 4, (final.mem.cell (flagAddr r k.val)).readAs .nat = some 2) ∧
      ∃ (prePos midPos postPos : Fin 2 → Fin 2 → Nat) (pos1 pos2 : Fin 2 → Fin 2 → Fin 8 → Nat),
        (∀ r l (k : Fin 8),
          final.history[pos1 r l k]? = some (.issued (laneAgent r l) (k15RoundEm 0 1 r l k)) ∧
          final.history[pos2 r l k]? = some (.issued (laneAgent r l) (k15RoundEm 1 2 r l k))) ∧
        (∀ r l, pos1 l r ⟨4, by omega⟩ < pos1 r l ⟨5, by omega⟩ ∧
          pos1 r l ⟨5, by omega⟩ < pos2 l r ⟨4, by omega⟩ ∧
          pos2 l r ⟨4, by omega⟩ < pos2 r l ⟨5, by omega⟩) ∧
        (SegmentAt (k15TwoRoundLaunch putCellWrites payloadSegs) k15ZeroInit sched final
            (laneAgent 0 0) (prePayloadSeg 0 0) (prePos 0 0) ∧
          final.history[prePos 0 0]? = some (.segment (laneAgent 0 0) ∅ {payload1 0 0}) ∧
          prePos 0 0 < pos1 0 0 ⟨0, by omega⟩) ∧
        (SegmentAt (k15TwoRoundLaunch putCellWrites payloadSegs) k15ZeroInit sched final
            (laneAgent 1 1) (midPayloadSeg 1 1) (midPos 1 1) ∧
          final.history[midPos 1 1]? = some (.segment (laneAgent 1 1) {payload1 1 1} {payload2 1 1}) ∧
          pos1 1 1 ⟨7, by omega⟩ < midPos 1 1 ∧ midPos 1 1 < pos2 1 1 ⟨0, by omega⟩) ∧
        (SegmentAt (k15TwoRoundLaunch putCellWrites payloadSegs) k15ZeroInit sched final
            (laneAgent 0 0) (postPayloadSeg 0 0) (postPos 0 0) ∧
          final.history[postPos 0 0]? = some (.segment (laneAgent 0 0) {payload2 0 0} ∅) ∧
          pos2 0 0 ⟨7, by omega⟩ < postPos 0 0) ∧
        HB (k15TwoRoundLaunch putCellWrites payloadSegs) final.history (payload1 0 0)
          (prePos 0 0) (midPos 1 1) ∧
        HB (k15TwoRoundLaunch putCellWrites payloadSegs) final.history (payload2 1 1)
          (midPos 1 1) (postPos 0 0) := by
  have hstepRound : ∀ (k : Nat), k < 16 → ∀ (s0 : Schedule) (c : Config K15TwoRoundState)
      (hpre0 : Run (k15TwoRoundLaunch putCellWrites payloadSegs)
        ((k15TwoRoundLaunch putCellWrites payloadSegs).initial k15ZeroInit) s0 c)
      (inv : K15Run2Inv putCellWrites payloadSegs k15ZeroInit s0 c),
      (∀ r l : Fin 2, (K15Run2Inv.fired inv) r l = k ∧ ∃ st, c.pc (laneAgent r l) = some (.ready st)) →
      ∃ s' d, Run (k15TwoRoundLaunch putCellWrites payloadSegs)
        ((k15TwoRoundLaunch putCellWrites payloadSegs).initial k15ZeroInit) s' d ∧
        ∃ inv' : K15Run2Inv putCellWrites payloadSegs k15ZeroInit s' d,
          ∀ r l : Fin 2, (K15Run2Inv.fired inv') r l = k + 1 ∧ ∃ st, d.pc (laneAgent r l) = some (.ready st) := by
    intro k hk s0 c0 hpre0 inv0 hall0
    obtain ⟨st00, hpc00⟩ := (hall0 0 0).2
    obtain ⟨c1, hs1, ⟨inv1⟩, hoth1, hw1, _, hc1⟩ := k15Run2_seg_step hpre0 inv0 0 0 hpc00
    have hpre1 := run_snoc hpre0 hs1
    have h01 : ∃ st, c1.pc (laneAgent 0 1) = some (.ready st) := by
      rw [hoth1 _ (by decide)]; exact (hall0 0 1).2
    obtain ⟨st01, hpc01⟩ := h01
    obtain ⟨c2, hs2, ⟨inv2⟩, hoth2, hw2, _, hc2⟩ := k15Run2_seg_step hpre1 inv1 0 1 hpc01
    have hpre2 := run_snoc hpre1 hs2
    have h10 : ∃ st, c2.pc (laneAgent 1 0) = some (.ready st) := by
      rw [hoth2 _ (by decide), hoth1 _ (by decide)]; exact (hall0 1 0).2
    obtain ⟨st10, hpc10⟩ := h10
    obtain ⟨c3, hs3, ⟨inv3⟩, hoth3, hw3, _, hc3⟩ := k15Run2_seg_step hpre2 inv2 1 0 hpc10
    have hpre3 := run_snoc hpre2 hs3
    have h11 : ∃ st, c3.pc (laneAgent 1 1) = some (.ready st) := by
      rw [hoth3 _ (by decide), hoth2 _ (by decide), hoth1 _ (by decide)]; exact (hall0 1 1).2
    obtain ⟨st11, hpc11⟩ := h11
    obtain ⟨c4, hs4, ⟨inv4⟩, hoth4, hw4, _, hc4⟩ := k15Run2_seg_step hpre3 inv3 1 1 hpc11
    have hpre4 := run_snoc hpre3 hs4
    have hf4 : ∀ r l : Fin 2, (K15Run2Inv.fired inv4) r l = k := fun r l => by
      rw [k15Run2Inv_fired_eq inv4, hc4, hc3, hc2, hc1, ← k15Run2Inv_fired_eq inv0, (hall0 r l).1]
    have hinv1f : (K15Run2Inv.fired inv1) 0 1 = k := by
      rw [k15Run2Inv_fired_eq inv1, hc1, ← k15Run2Inv_fired_eq inv0, (hall0 0 1).1]
    have hinv2f : (K15Run2Inv.fired inv2) 1 0 = k := by
      rw [k15Run2Inv_fired_eq inv2, hc2, hc1, ← k15Run2Inv_fired_eq inv0, (hall0 1 0).1]
    have hinv3f : (K15Run2Inv.fired inv3) 1 1 = k := by
      rw [k15Run2Inv_fired_eq inv3, hc3, hc2, hc1, ← k15Run2Inv_fired_eq inv0, (hall0 1 1).1]
    obtain ⟨h00, t00, cont00, hw00⟩ := hw1 (by rw [(hall0 0 0).1]; exact hk)
    obtain ⟨h01, t01, cont01, hw01⟩ := hw2 (by rw [hinv1f]; exact hk)
    obtain ⟨h10, t10, cont10, hw10⟩ := hw3 (by rw [hinv2f]; exact hk)
    obtain ⟨h11, t11, cont11, hw11⟩ := hw4 (by rw [hinv3f]; exact hk)
    have hpc4_00 : c4.pc (laneAgent 0 0) = some (.waiting h00 t00 cont00) := by
      rw [hoth4 _ (by decide), hoth3 _ (by decide), hoth2 _ (by decide)]; exact hw00
    obtain ⟨c5, hs5, ⟨inv5⟩, hoth5, hr5, hc5⟩ := k15Run2_fire_step hpre4 inv4 0 0 hpc4_00
      (by intro h; simp only [hf4] at h ⊢; omega)
      (by intro h u; simp only [hf4] at h ⊢; omega)
      (by intro h; simp only [hf4] at h ⊢; omega)
      (by intro h u; simp only [hf4] at h ⊢; omega)
      (by intro h; simp only [hf4] at h ⊢; omega)
      (by intro h u; simp only [hf4] at h ⊢; omega)
      (by intro h; simp only [hf4] at h ⊢; omega)
      (by intro h u; simp only [hf4] at h ⊢; omega)
    have hpre5 := run_snoc hpre4 hs5
    have hf5 : ∀ r l : Fin 2, (K15Run2Inv.fired inv5) r l = k + if (0 : Fin 2) = r ∧ (0 : Fin 2) = l then 1 else 0 := fun r l => by
      rw [k15Run2Inv_fired_eq inv5, hc5, ← k15Run2Inv_fired_eq inv4, hf4]
    have hf5_01 : (K15Run2Inv.fired inv5) 0 1 = k := by simp [hf5]
    have hf5_10 : (K15Run2Inv.fired inv5) 1 0 = k := by simp [hf5]
    have hf5_ge : ∀ r l, k ≤ (K15Run2Inv.fired inv5) r l := fun r l => by rw [hf5]; omega
    have hpc5_01 : c5.pc (laneAgent 0 1) = some (.waiting h01 t01 cont01) := by
      rw [hoth5 _ (by decide), hoth4 _ (by decide), hoth3 _ (by decide)]; exact hw01
    obtain ⟨c6, hs6, ⟨inv6⟩, hoth6, hr6, hc6⟩ := k15Run2_fire_step hpre5 inv5 0 1 hpc5_01
      (by intro h; rw [hf5_01] at h; rw [hf5_10]; omega)
      (by intro h u; rw [hf5_01] at h; have := hf5_ge 0 u; omega)
      (by intro h; rw [hf5_01] at h; rw [hf5_10]; omega)
      (by intro h u; rw [hf5_01] at h; have := hf5_ge 0 u; omega)
      (by intro h; rw [hf5_01] at h; rw [hf5_10]; omega)
      (by intro h u; rw [hf5_01] at h; have := hf5_ge 0 u; omega)
      (by intro h; rw [hf5_01] at h; rw [hf5_10]; omega)
      (by intro h u; rw [hf5_01] at h; have := hf5_ge 0 u; omega)
    have hpre6 := run_snoc hpre5 hs6
    have hf6 : ∀ r l : Fin 2, (K15Run2Inv.fired inv6) r l = k +
        (if (0 : Fin 2) = r ∧ (0 : Fin 2) = l then 1 else 0) +
        (if (0 : Fin 2) = r ∧ (1 : Fin 2) = l then 1 else 0) := fun r l => by
      rw [k15Run2Inv_fired_eq inv6, hc6, ← k15Run2Inv_fired_eq inv5, hf5]
    have hf6_10 : (K15Run2Inv.fired inv6) 1 0 = k := by simp [hf6]
    have hf6_01 : (K15Run2Inv.fired inv6) 0 1 = k + 1 := by simp [hf6]
    have hf6_ge : ∀ r l, k ≤ (K15Run2Inv.fired inv6) r l := fun r l => by rw [hf6]; omega
    have hpc6_10 : c6.pc (laneAgent 1 0) = some (.waiting h10 t10 cont10) := by
      rw [hoth6 _ (by decide), hoth5 _ (by decide), hoth4 _ (by decide)]; exact hw10
    obtain ⟨c7, hs7, ⟨inv7⟩, hoth7, hr7, hc7⟩ := k15Run2_fire_step hpre6 inv6 1 0 hpc6_10
      (by intro h; rw [hf6_10] at h; rw [hf6_01]; omega)
      (by intro h u; rw [hf6_10] at h; have := hf6_ge 1 u; omega)
      (by intro h; rw [hf6_10] at h; rw [hf6_01]; omega)
      (by intro h u; rw [hf6_10] at h; have := hf6_ge 1 u; omega)
      (by intro h; rw [hf6_10] at h; rw [hf6_01]; omega)
      (by intro h u; rw [hf6_10] at h; have := hf6_ge 1 u; omega)
      (by intro h; rw [hf6_10] at h; rw [hf6_01]; omega)
      (by intro h u; rw [hf6_10] at h; have := hf6_ge 1 u; omega)
    have hpre7 := run_snoc hpre6 hs7
    have hf7 : ∀ r l : Fin 2, (K15Run2Inv.fired inv7) r l = k +
        (if (0 : Fin 2) = r ∧ (0 : Fin 2) = l then 1 else 0) +
        (if (0 : Fin 2) = r ∧ (1 : Fin 2) = l then 1 else 0) +
        (if (1 : Fin 2) = r ∧ (0 : Fin 2) = l then 1 else 0) := fun r l => by
      rw [k15Run2Inv_fired_eq inv7, hc7, ← k15Run2Inv_fired_eq inv6, hf6]
    have hf7_11 : (K15Run2Inv.fired inv7) 1 1 = k := by simp [hf7]
    have hf7_ge : ∀ r l, k ≤ (K15Run2Inv.fired inv7) r l := fun r l => by rw [hf7]; omega
    have hpc7_11 : c7.pc (laneAgent 1 1) = some (.waiting h11 t11 cont11) := by
      rw [hoth7 _ (by decide), hoth6 _ (by decide), hoth5 _ (by decide)]; exact hw11
    obtain ⟨c8, hs8, ⟨inv8⟩, hoth8, hr8, hc8⟩ := k15Run2_fire_step hpre7 inv7 1 1 hpc7_11
      (by intro h; rw [hf7_11] at h; omega)
      (by intro h u; rw [hf7_11] at h; have := hf7_ge 1 u; omega)
      (by intro h; rw [hf7_11] at h; omega)
      (by intro h u; rw [hf7_11] at h; have := hf7_ge 1 u; omega)
      (by intro h; rw [hf7_11] at h; omega)
      (by intro h u; rw [hf7_11] at h; have := hf7_ge 1 u; omega)
      (by intro h; rw [hf7_11] at h; omega)
      (by intro h u; rw [hf7_11] at h; have := hf7_ge 1 u; omega)
    have hpre8 := run_snoc hpre7 hs8
    refine ⟨_, c8, hpre8, inv8, fun r l => ?_⟩
    constructor
    · rw [k15Run2Inv_fired_eq inv8, hc8, ← k15Run2Inv_fired_eq inv7, hf7]
      fin_cases r <;> fin_cases l <;> simp
    · fin_cases r <;> fin_cases l
      · rw [hoth8 _ (by decide), hoth7 _ (by decide), hoth6 _ (by decide)]; exact hr5
      · rw [hoth8 _ (by decide), hoth7 _ (by decide)]; exact hr6
      · rw [hoth8 _ (by decide)]; exact hr7
      · exact hr8
  have hreach : ∀ m ≤ 16, ∃ s d,
      Run (k15TwoRoundLaunch putCellWrites payloadSegs)
        ((k15TwoRoundLaunch putCellWrites payloadSegs).initial k15ZeroInit) s d ∧
      ∃ inv : K15Run2Inv putCellWrites payloadSegs k15ZeroInit s d,
        ∀ r l : Fin 2, (K15Run2Inv.fired inv) r l = m ∧ ∃ st, d.pc (laneAgent r l) = some (.ready st) := by
    intro m hm
    induction m with
    | zero =>
        obtain ⟨inv0⟩ := k15Run2Inv_initial putCellWrites payloadSegs k15ZeroInit k15ZeroInit_flagsZero
        refine ⟨[], _, .nil _, inv0, fun r l => ⟨?_, ?_⟩⟩
        · rw [k15Run2Inv_fired_eq inv0]; rfl
        · refine ⟨.pre r l, ?_⟩
          fin_cases r <;> fin_cases l <;> rfl
    | succ m ih =>
        obtain ⟨s₁, d₁, hr₁, inv₁, hall₁⟩ := ih (by omega)
        exact hstepRound m (by omega) s₁ d₁ hr₁ inv₁ hall₁
  obtain ⟨s16, d16, hr16, inv16, hall16⟩ := hreach 16 (le_refl _)
  obtain ⟨st00, hpc00⟩ := (hall16 0 0).2
  obtain ⟨f1, hs1, ⟨invf1⟩, hoth1, _, hfin1, hc1⟩ := k15Run2_seg_step hr16 inv16 0 0 hpc00
  have hrf1 := run_snoc hr16 hs1
  have hpc01 : ∃ st, f1.pc (laneAgent 0 1) = some (.ready st) := by rw [hoth1 _ (by decide)]; exact (hall16 0 1).2
  obtain ⟨st01, hpc01⟩ := hpc01
  obtain ⟨f2, hs2, ⟨invf2⟩, hoth2, _, hfin2, hc2⟩ := k15Run2_seg_step hrf1 invf1 0 1 hpc01
  have hrf2 := run_snoc hrf1 hs2
  have hpc10 : ∃ st, f2.pc (laneAgent 1 0) = some (.ready st) := by
    rw [hoth2 _ (by decide), hoth1 _ (by decide)]; exact (hall16 1 0).2
  obtain ⟨st10, hpc10⟩ := hpc10
  obtain ⟨f3, hs3, ⟨invf3⟩, hoth3, _, hfin3, hc3⟩ := k15Run2_seg_step hrf2 invf2 1 0 hpc10
  have hrf3 := run_snoc hrf2 hs3
  have hpc11 : ∃ st, f3.pc (laneAgent 1 1) = some (.ready st) := by
    rw [hoth3 _ (by decide), hoth2 _ (by decide), hoth1 _ (by decide)]; exact (hall16 1 1).2
  obtain ⟨st11, hpc11⟩ := hpc11
  obtain ⟨f4, hs4, ⟨invf4⟩, hoth4, _, hfin4, _⟩ := k15Run2_seg_step hrf3 invf3 1 1 hpc11
  have hrun := run_snoc hrf3 hs4
  have hcomp : Complete f4 := by
    refine ⟨fun a => ?_, fun o ho => by rw [(K15Run2Inv.pendingEmpty invf4)] at ho; simp at ho⟩
    by_cases hsome : (f4.pc a).isSome
    · obtain ⟨r, l, rfl⟩ := (K15Run2Inv.liveOnly invf4) a hsome
      fin_cases r <;> fin_cases l
      · rw [hoth4 _ (by decide), hoth3 _ (by decide), hoth2 _ (by decide)]
        exact hfin1 (hall16 0 0).1
      · rw [hoth4 _ (by decide), hoth3 _ (by decide)]
        exact hfin2 (by rw [k15Run2Inv_fired_eq invf1, hc1, ← k15Run2Inv_fired_eq inv16, (hall16 0 1).1])
      · rw [hoth4 _ (by decide)]
        exact hfin3 (by rw [k15Run2Inv_fired_eq invf2, hc2, hc1, ← k15Run2Inv_fired_eq inv16, (hall16 1 0).1])
      · exact hfin4 (by rw [k15Run2Inv_fired_eq invf3, hc3, hc2, hc1, ← k15Run2Inv_fired_eq inv16, (hall16 1 1).1])
    · exact Option.not_isSome_iff_eq_none.mp hsome
  obtain ⟨hflags, prePos, midPos, postPos, pos1, pos2, hposIss, hnonOver, hpre, hmid, hpost, hhb1, hhb2⟩ :=
    k15_twoRound_concrete_hb _ f4 hrun hcomp
  exact ⟨_, f4, hrun, hcomp, hflags, prePos, midPos, postPos, pos1, pos2, hposIss, hnonOver, hpre, hmid, hpost, hhb1, hhb2⟩

/-! ## 5. End-to-end two-round payload data-flow client (`#1259`) -/

private theorem payload1_inj {r l r' l' : Fin 2} (h : payload1 r l = payload1 r' l') :
    r = r' ∧ l = l' := by
  unfold payload1 at h
  injection h with hsp _ ho
  injection hsp with hr
  exact ⟨Fin.ext hr, Fin.ext ho⟩

private theorem payload2_inj {r l r' l' : Fin 2} (h : payload2 r l = payload2 r' l') :
    r = r' ∧ l = l' := by
  unfold payload2 at h
  injection h with hsp _ ho
  injection hsp with hr
  exact ⟨Fin.ext hr, Fin.ext ho⟩

private theorem payload1_ne_payload2 (r l r' l' : Fin 2) :
    payload1 r l ≠ payload2 r' l' := by
  intro h; unfold payload1 payload2 at h; injection h with _ hreg; exact absurd hreg (by decide)

/-- Payload value invariant along any reachable run of `k15TwoRoundLaunch putCellWrites payloadSegs`
from `FlagsInitZero init`: once lane `(r, l)` leaves `.pre`, `payload1 r l` holds `10*r + l + 1`;
once it leaves `.mid`, `payload2 r l` holds the peer `(l, r)`'s `prePayloadSeg` value `10*l + r + 1`. -/
private def PayloadDataInv {init : DistState} {sched : Schedule} {c : Config K15TwoRoundState}
    (inv : K15Run2Inv putCellWrites payloadSegs init sched c) : Prop :=
  (∀ r l : Fin 2, c.pc (laneAgent r l) ≠ some (.ready (.pre r l)) →
    c.mem.cell (payload1 r l) = .of .nat (10 * r.val + l.val + 1)) ∧
  (∀ r l : Fin 2,
    (8 < (K15Run2Inv.fired inv) r l ∨
      ((K15Run2Inv.fired inv) r l = 8 ∧ c.pc (laneAgent r l) ≠ some (.ready (.mid r l)))) →
    c.mem.cell (payload2 r l) = .of .nat (10 * l.val + r.val + 1))

private theorem payloadDataInv_run {init : DistState} (hzero : FlagsInitZero init)
    {sched : Schedule} {final : Config K15TwoRoundState}
    (hrun : Run (k15TwoRoundLaunch putCellWrites payloadSegs)
      ((k15TwoRoundLaunch putCellWrites payloadSegs).initial init) sched final) :
    ∃ inv : K15Run2Inv putCellWrites payloadSegs init sched final, PayloadDataInv inv := by
  refine run_ind_snoc
    (fun s c => ∃ inv : K15Run2Inv putCellWrites payloadSegs init s c, PayloadDataInv inv)
    ?_ ?_ hrun
  · obtain ⟨inv0⟩ := k15Run2Inv_initial putCellWrites payloadSegs init hzero
    refine ⟨inv0, fun r l hne => ?_, fun r l hcond => ?_⟩
    · exfalso
      have hst : ((k15TwoRoundLaunch putCellWrites payloadSegs).initial init).pc (laneAgent r l) =
          some (.ready (.pre r l)) := by fin_cases r <;> fin_cases l <;> rfl
      exact hne hst
    · exfalso
      have hpc0 := (K15Run2Inv.pcSync inv0) r l
      have hst : ((k15TwoRoundLaunch putCellWrites payloadSegs).initial init).pc (laneAgent r l) =
          some (.ready (.pre r l)) := by fin_cases r <;> fin_cases l <;> rfl
      rw [hst] at hpc0
      omega
  · intro s c ch d hpre hs ⟨inv, hp1, hp2⟩
    obtain ⟨inv'⟩ := k15Run2Inv_step hpre ⟨inv⟩ hs
    refine ⟨inv', ?_, ?_⟩
    · cases hs with
      | @segment a st seg mem atPC code _ _ success =>
          obtain ⟨r₀, l₀, rfl⟩ := (K15Run2Inv.liveOnly inv) a (by simp [atPC])
          have hpc₀ := (K15Run2Inv.pcSync inv) r₀ l₀
          rw [atPC] at hpc₀
          intro r l hne
          cases st with
          | pre r' l' =>
              rcases hpc₀ with ⟨hr', hl', _⟩; subst r'; subst l'
              rw [code, k15TwoRoundLaunch_prog] at success
              obtain ⟨⟨σ₁, hrun1, hcell1⟩, _, _, _, _, _⟩ := k15Start_entry_step (Or.inl rfl)
                (payloadSegs.preSound r₀ l₀) (payloadSegs.preAgent r₀ l₀) (payloadSegs.preNoFlag r₀ l₀) success
              simp only [payloadSegs, prePayloadSeg, Option.some.injEq] at hrun1
              subst hrun1
              rw [hcell1]
              by_cases hrl : r = r₀ ∧ l = l₀
              · rcases hrl with ⟨rfl, rfl⟩; exact DistState.cell_putCell _ _ _
              · have hneP : payload1 r l ≠ payload1 r₀ l₀ := fun h => hrl (payload1_inj h)
                rw [DistState.cell_putCell_ne _ hneP]
                have hneA : laneAgent r l ≠ laneAgent r₀ l₀ := fun h => hrl (laneAgent_inj h)
                exact hp1 r l (by simpa [Function.update_of_ne hneA] using hne)
          | round1 r' l' rem cur hrf _ =>
              rcases hpc₀ with ⟨hr', hl', hlo, hhi, _, s₀, n, agree, hcut, hassign⟩; subst r'; subst l'
              have hdrop : (k15RoundGroups 0 1 r₀ l₀).drop ((K15Run2Inv.fired inv) r₀ l₀) =
                  (k15RoundEm 0 1 r₀ l₀ ⟨(K15Run2Inv.fired inv) r₀ l₀, by omega⟩, []) ::
                  (k15RoundGroups 0 1 r₀ l₀).drop ((K15Run2Inv.fired inv) r₀ l₀ + 1) := by
                have hlen : (K15Run2Inv.fired inv) r₀ l₀ < (k15RoundGroups 0 1 r₀ l₀).length := by
                  simp [k15RoundGroups]; omega
                rw [List.drop_eq_getElem_cons hlen]
                have ht0 : (k15RoundGroups 0 1 r₀ l₀)[(K15Run2Inv.fired inv) r₀ l₀].2 = [] := by
                  obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r₀ l₀ = j := ⟨_, rfl⟩
                  have hjl : j < 8 := by omega
                  simp only [hj]; interval_cases j <;> rfl
                congr 1; exact Prod.ext rfl ht0
              rw [hdrop] at hcut
              obtain ⟨_, hstep⟩ := agentProgramLocal_step_of_cuts hrf agree hcut hassign
              rw [code, k15TwoRoundLaunch_prog] at success
              obtain ⟨hcell, _, _, _, _⟩ := hstep mem success
              rw [hcell]
              by_cases same : laneAgent r l = laneAgent r₀ l₀
              · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
                exact hp1 r l (by rw [atPC]; intro h; cases h)
              · exact hp1 r l (by simpa [Function.update_of_ne same] using hne)
          | mid r' l' =>
              rcases hpc₀ with ⟨hr', hl', _⟩; subst r'; subst l'
              rw [code, k15TwoRoundLaunch_prog] at success
              obtain ⟨⟨σ₁, hrun1, hcell1⟩, _, _, _, _, _⟩ := k15Start_entry_step (Or.inr rfl)
                (payloadSegs.midSound r₀ l₀) (payloadSegs.midAgent r₀ l₀) (payloadSegs.midNoFlag r₀ l₀) success
              simp only [payloadSegs, midPayloadSeg, Option.some.injEq] at hrun1
              subst hrun1
              rw [hcell1, DistState.cell_putCell_ne _ (payload1_ne_payload2 r l r₀ l₀)]
              by_cases same : laneAgent r l = laneAgent r₀ l₀
              · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
                exact hp1 r l (by rw [atPC]; intro h; cases h)
              · exact hp1 r l (by simpa [Function.update_of_ne same] using hne)
          | round2 r' l' rem cur hrf _ =>
              rcases hpc₀ with ⟨hr', hl', hlo, hhi, _, s₀, n, agree, hcut, hassign⟩; subst r'; subst l'
              have hdrop : (k15RoundGroups 0 2 r₀ l₀).drop ((K15Run2Inv.fired inv) r₀ l₀ - 8) =
                  (k15RoundEm 0 2 r₀ l₀ ⟨(K15Run2Inv.fired inv) r₀ l₀ - 8, by omega⟩, []) ::
                  (k15RoundGroups 0 2 r₀ l₀).drop ((K15Run2Inv.fired inv) r₀ l₀ + 1 - 8) := by
                have hlen : (K15Run2Inv.fired inv) r₀ l₀ - 8 < (k15RoundGroups 0 2 r₀ l₀).length := by
                  simp [k15RoundGroups]; omega
                rw [List.drop_eq_getElem_cons hlen]
                have ht0 : (k15RoundGroups 0 2 r₀ l₀)[(K15Run2Inv.fired inv) r₀ l₀ - 8].2 = [] := by
                  obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r₀ l₀ - 8 = j := ⟨_, rfl⟩
                  have hjl : j < 8 := by omega
                  simp only [hj]; interval_cases j <;> rfl
                have hidxEq : (K15Run2Inv.fired inv) r₀ l₀ - 8 + 1 = (K15Run2Inv.fired inv) r₀ l₀ + 1 - 8 := by omega
                rw [hidxEq]; congr 1; exact Prod.ext rfl ht0
              rw [hdrop] at hcut
              obtain ⟨_, hstep⟩ := agentProgramLocal_step_of_cuts hrf agree hcut hassign
              rw [code, k15TwoRoundLaunch_prog] at success
              obtain ⟨hcell, _, _, _, _⟩ := hstep mem success
              rw [hcell]
              by_cases same : laneAgent r l = laneAgent r₀ l₀
              · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
                exact hp1 r l (by rw [atPC]; intro h; cases h)
              · exact hp1 r l (by simpa [Function.update_of_ne same] using hne)
          | post r' l' =>
              rcases hpc₀ with ⟨hr', hl', _⟩; subst r'; subst l'
              rw [code, k15TwoRoundLaunch_prog] at success
              simp only [payloadSegs, postPayloadSeg, Option.some.injEq] at success
              subst success
              by_cases same : laneAgent r l = laneAgent r₀ l₀
              · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
                exact hp1 r l (by rw [atPC]; intro h; cases h)
              · exact hp1 r l (by simpa [Function.update_of_ne same] using hne)
      | @fire a h t cont final values atPC _ events =>
          obtain ⟨r₀, l₀, rfl⟩ := (K15Run2Inv.liveOnly inv) a (by simp [atPC])
          have hpc₀ := (K15Run2Inv.pcSync inv) r₀ l₀
          rw [atPC] at hpc₀
          obtain ⟨hfLt, rfl, rfl, _⟩ := hpc₀
          obtain ⟨_, rfl, _, hfire⟩ := fireGroup_singleton_inv events
          intro r l hne
          have hcell : final.mem.cell (payload1 r l) = c.mem.cell (payload1 r l) := by
            refine fire_cell_eq_of_nonwriting hfire ?_ ?_ ?_
            · intro m heq
              obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r₀ l₀ = j := ⟨_, rfl⟩
              have hjl : j < 16 := by omega
              simp only [hj] at heq
              interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
              all_goals exact flagAddr_ne_payload1 _ r l _ heq.1
            · intro m heq
              obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r₀ l₀ = j := ⟨_, rfl⟩
              have hjl : j < 16 := by omega
              simp only [hj] at heq
              interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
            · intro b heq hbw
              obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r₀ l₀ = j := ⟨_, rfl⟩
              have hjl : j < 16 := by omega
              simp only [hj] at heq
              interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
              all_goals (subst heq; simp [phaseCounter] at hbw)
          rw [hcell]
          by_cases same : laneAgent r l = laneAgent r₀ l₀
          · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
            exact hp1 r l (by rw [atPC]; intro h; cases h)
          · exact hp1 r l (by simpa [Function.update_of_ne same] using hne)
      | deliver _ _ _ _ _ _ _ =>
          rename_i outstanding _ _ _ _ _ _
          rw [K15Run2Inv.pendingEmpty inv] at outstanding; simp at outstanding
    · cases hs with
      | @segment a st seg mem atPC code _ _ success =>
          obtain ⟨r₀, l₀, rfl⟩ := (K15Run2Inv.liveOnly inv) a (by simp [atPC])
          have hpc₀ := (K15Run2Inv.pcSync inv) r₀ l₀
          rw [atPC] at hpc₀
          have hfiredEq : ∀ r l, (K15Run2Inv.fired inv') r l = (K15Run2Inv.fired inv) r l := by
            intro r l
            rw [k15Run2Inv_fired_eq inv', k15Run2Inv_fired_eq inv]
            exact issuedCount_append_segment _ _ _ _ _
          intro r l hcond
          rw [hfiredEq] at hcond
          cases st with
          | pre r' l' =>
              rcases hpc₀ with ⟨hr', hl', hf0⟩; subst r'; subst l'
              rw [code, k15TwoRoundLaunch_prog] at success
              obtain ⟨⟨σ₁, hrun1, hcell1⟩, _, _, _, _, _⟩ := k15Start_entry_step (Or.inl rfl)
                (payloadSegs.preSound r₀ l₀) (payloadSegs.preAgent r₀ l₀) (payloadSegs.preNoFlag r₀ l₀) success
              simp only [payloadSegs, prePayloadSeg, Option.some.injEq] at hrun1
              subst hrun1
              rw [hcell1, DistState.cell_putCell_ne _ (Ne.symm (payload1_ne_payload2 r₀ l₀ r l))]
              by_cases same : laneAgent r l = laneAgent r₀ l₀
              · obtain ⟨rfl, rfl⟩ := laneAgent_inj same; omega
              · exact hp2 r l (by simpa [Function.update_of_ne same] using hcond)
          | round1 r' l' rem cur hrf _ =>
              rcases hpc₀ with ⟨hr', hl', hlo, hhi, _, s₀, n, agree, hcut, hassign⟩; subst r'; subst l'
              have hdrop : (k15RoundGroups 0 1 r₀ l₀).drop ((K15Run2Inv.fired inv) r₀ l₀) =
                  (k15RoundEm 0 1 r₀ l₀ ⟨(K15Run2Inv.fired inv) r₀ l₀, by omega⟩, []) ::
                  (k15RoundGroups 0 1 r₀ l₀).drop ((K15Run2Inv.fired inv) r₀ l₀ + 1) := by
                have hlen : (K15Run2Inv.fired inv) r₀ l₀ < (k15RoundGroups 0 1 r₀ l₀).length := by
                  simp [k15RoundGroups]; omega
                rw [List.drop_eq_getElem_cons hlen]
                have ht0 : (k15RoundGroups 0 1 r₀ l₀)[(K15Run2Inv.fired inv) r₀ l₀].2 = [] := by
                  obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r₀ l₀ = j := ⟨_, rfl⟩
                  have hjl : j < 8 := by omega
                  simp only [hj]; interval_cases j <;> rfl
                congr 1; exact Prod.ext rfl ht0
              rw [hdrop] at hcut
              obtain ⟨_, hstep⟩ := agentProgramLocal_step_of_cuts hrf agree hcut hassign
              rw [code, k15TwoRoundLaunch_prog] at success
              obtain ⟨hcell, _, _, _, _⟩ := hstep mem success
              rw [hcell]
              by_cases same : laneAgent r l = laneAgent r₀ l₀
              · obtain ⟨rfl, rfl⟩ := laneAgent_inj same; omega
              · exact hp2 r l (by simpa [Function.update_of_ne same] using hcond)
          | mid r' l' =>
              rcases hpc₀ with ⟨hr', hl', hf8⟩; subst r'; subst l'
              rw [code, k15TwoRoundLaunch_prog] at success
              obtain ⟨⟨σ₁, hrun1, hcell1⟩, _, _, _, _, _⟩ := k15Start_entry_step (Or.inr rfl)
                (payloadSegs.midSound r₀ l₀) (payloadSegs.midAgent r₀ l₀) (payloadSegs.midNoFlag r₀ l₀) success
              simp only [payloadSegs, midPayloadSeg, Option.some.injEq] at hrun1
              subst hrun1
              rw [hcell1]
              by_cases hrl : r = r₀ ∧ l = l₀
              · rcases hrl with ⟨rfl, rfl⟩
                rw [DistState.cell_putCell]
                obtain ⟨h5, _⟩ := (K15Run2Inv.ld1r1Order inv) r l (by omega)
                have hnePre : c.pc (laneAgent l r) ≠ some (.ready (.pre l r)) := by
                  intro hpreEq
                  have hpcPeer := (K15Run2Inv.pcSync inv) l r
                  rw [hpreEq] at hpcPeer; omega
                exact hp1 l r hnePre
              · have hneP : payload2 r l ≠ payload2 r₀ l₀ := fun h => hrl (payload2_inj h)
                rw [DistState.cell_putCell_ne _ hneP]
                have hneA : laneAgent r l ≠ laneAgent r₀ l₀ := fun h => hrl (laneAgent_inj h)
                exact hp2 r l (by simpa [Function.update_of_ne hneA] using hcond)
          | round2 r' l' rem cur hrf _ =>
              rcases hpc₀ with ⟨hr', hl', hlo, hhi, _, s₀, n, agree, hcut, hassign⟩; subst r'; subst l'
              have hdrop : (k15RoundGroups 0 2 r₀ l₀).drop ((K15Run2Inv.fired inv) r₀ l₀ - 8) =
                  (k15RoundEm 0 2 r₀ l₀ ⟨(K15Run2Inv.fired inv) r₀ l₀ - 8, by omega⟩, []) ::
                  (k15RoundGroups 0 2 r₀ l₀).drop ((K15Run2Inv.fired inv) r₀ l₀ + 1 - 8) := by
                have hlen : (K15Run2Inv.fired inv) r₀ l₀ - 8 < (k15RoundGroups 0 2 r₀ l₀).length := by
                  simp [k15RoundGroups]; omega
                rw [List.drop_eq_getElem_cons hlen]
                have ht0 : (k15RoundGroups 0 2 r₀ l₀)[(K15Run2Inv.fired inv) r₀ l₀ - 8].2 = [] := by
                  obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r₀ l₀ - 8 = j := ⟨_, rfl⟩
                  have hjl : j < 8 := by omega
                  simp only [hj]; interval_cases j <;> rfl
                have hidxEq : (K15Run2Inv.fired inv) r₀ l₀ - 8 + 1 = (K15Run2Inv.fired inv) r₀ l₀ + 1 - 8 := by omega
                rw [hidxEq]; congr 1; exact Prod.ext rfl ht0
              rw [hdrop] at hcut
              obtain ⟨_, hstep⟩ := agentProgramLocal_step_of_cuts hrf agree hcut hassign
              rw [code, k15TwoRoundLaunch_prog] at success
              obtain ⟨hcell, _, _, _, _⟩ := hstep mem success
              rw [hcell]
              by_cases same : laneAgent r l = laneAgent r₀ l₀
              · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
                exact hp2 r l (Or.inl (by omega))
              · exact hp2 r l (by simpa [Function.update_of_ne same] using hcond)
          | post r' l' =>
              rcases hpc₀ with ⟨hr', hl', hf16⟩; subst r'; subst l'
              rw [code, k15TwoRoundLaunch_prog] at success
              simp only [payloadSegs, postPayloadSeg, Option.some.injEq] at success
              subst success
              by_cases same : laneAgent r l = laneAgent r₀ l₀
              · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
                exact hp2 r l (Or.inl (by omega))
              · exact hp2 r l (by simpa [Function.update_of_ne same] using hcond)
      | @fire a h t cont final values atPC _ events =>
          obtain ⟨r₀, l₀, rfl⟩ := (K15Run2Inv.liveOnly inv) a (by simp [atPC])
          have hpc₀ := (K15Run2Inv.pcSync inv) r₀ l₀
          rw [atPC] at hpc₀
          obtain ⟨hfLt, rfl, rfl, resumes⟩ := hpc₀
          obtain ⟨v, rfl, hhist, hfire⟩ := fireGroup_singleton_inv events
          have hfiredEq : ∀ r l, (K15Run2Inv.fired inv') r l =
              (K15Run2Inv.fired inv) r l + if r = r₀ ∧ l = l₀ then 1 else 0 := by
            intro r l
            rw [k15Run2Inv_fired_eq inv', k15Run2Inv_fired_eq inv, hhist, issuedCount_append_issued]
            by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩; simp
            · have hne : laneAgent r₀ l₀ ≠ laneAgent r l := fun h => hrl (laneAgent_inj h.symm)
              simp [hne, hrl]
          intro r l hcond
          have hcell : final.mem.cell (payload2 r l) = c.mem.cell (payload2 r l) := by
            refine fire_cell_eq_of_nonwriting hfire ?_ ?_ ?_
            · intro m heq
              obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r₀ l₀ = j := ⟨_, rfl⟩
              have hjl : j < 16 := by omega
              simp only [hj] at heq
              interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
              all_goals exact flagAddr_ne_payload2 _ r l _ heq.1
            · intro m heq
              obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r₀ l₀ = j := ⟨_, rfl⟩
              have hjl : j < 16 := by omega
              simp only [hj] at heq
              interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
            · intro b heq hbw
              obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired inv) r₀ l₀ = j := ⟨_, rfl⟩
              have hjl : j < 16 := by omega
              simp only [hj] at heq
              interval_cases j <;> simp [k15TwoEm, k15RoundEm, k15RoundGroups] at heq
              all_goals (subst heq; simp [phaseCounter] at hbw)
          rw [hcell]
          by_cases same : laneAgent r l = laneAgent r₀ l₀
          · obtain ⟨rfl, rfl⟩ := laneAgent_inj same
            rw [hfiredEq] at hcond
            simp only [and_self, ↓reduceIte, Function.update_self] at hcond
            rcases hcond with hgt8 | ⟨h8, hneMid⟩
            · by_cases h8old : (K15Run2Inv.fired inv) r l = 8
              · exact hp2 r l (Or.inr ⟨h8old, by rw [atPC]; intro h; cases h⟩)
              · exact hp2 r l (Or.inl (by omega))
            · exfalso
              have hf7 : (K15Run2Inv.fired inv) r l = 7 := by omega
              have hr := resumes [v] rfl
              revert hneMid hr
              cases cont [v] with
              | pre _ _ => exact fun _ h => False.elim h
              | round1 _ _ _ _ _ _ => intro _ ⟨_, _, hle, _⟩; omega
              | mid r' l' => intro hne ⟨hr, hl, _⟩; exact hne (by rw [hr, hl])
              | round2 _ _ _ _ _ _ => intro _ ⟨_, _, hge, _⟩; omega
              | post _ _ => intro _ ⟨_, _, h15⟩; omega
          · have hne' : ¬ (r = r₀ ∧ l = l₀) := fun ⟨hr, hl⟩ => same (by subst hr; subst hl; rfl)
            rw [hfiredEq] at hcond
            simp only [hne', ↓reduceIte, Nat.add_zero, Function.update_of_ne same] at hcond
            exact hp2 r l hcond
      | deliver _ _ _ _ _ _ _ =>
          rename_i outstanding _ _ _ _ _ _
          rw [K15Run2Inv.pendingEmpty inv] at outstanding; simp at outstanding

/-- Data-flow client (`#1259`, Deliverable 3): on EVERY complete run of
`k15TwoRoundLaunch putCellWrites payloadSegs` from ANY `FlagsInitZero init`:
1. In `final.mem`, every `payload1 r l` holds `10*r + l + 1` and every `payload2 r l`
   holds the peer `(l, r)`'s `prePayloadSeg` value `10*l + r + 1`.
2. For every lane `(r, l)`, at its actual `midPos r l` `SegmentAt` prefix
   configuration `cMid → cMidPost` along `sched`, `midPayloadSeg r l` observes
   peer `(l, r)`'s value `10*l + r + 1` in `cMid.mem.cell (payload1 l r)` and
   writes it into `cMidPost.mem.cell (payload2 r l)`.
3. For every lane `(r, l)`, at its actual `postPos r l` `SegmentAt` prefix
   configuration `cPost` along `sched`, `postPayloadSeg r l` observes peer `(l, r)`'s
   copied value `10*r + l + 1` in `cPost.mem.cell (payload2 l r)`. -/
theorem k15_twoRound_payload_dataflow (init : DistState) (hzero : FlagsInitZero init)
    (sched : Schedule) (final : Config K15TwoRoundState)
    (hrun : Run (k15TwoRoundLaunch putCellWrites payloadSegs)
      ((k15TwoRoundLaunch putCellWrites payloadSegs).initial init) sched final)
    (hcomp : Complete final) :
    (∀ r l : Fin 2,
      final.mem.cell (payload1 r l) = .of .nat (10 * r.val + l.val + 1) ∧
      final.mem.cell (payload2 r l) = .of .nat (10 * l.val + r.val + 1)) ∧
    (∀ r l : Fin 2, ∃ midIdx postIdx,
      (∃ sPre ch sSuf cMid cMidPost,
        sched = sPre ++ ch :: sSuf ∧
        Run (k15TwoRoundLaunch putCellWrites payloadSegs)
          ((k15TwoRoundLaunch putCellWrites payloadSegs).initial init) sPre cMid ∧
        step (k15TwoRoundLaunch putCellWrites payloadSegs) cMid ch cMidPost ∧
        Run (k15TwoRoundLaunch putCellWrites payloadSegs) cMidPost sSuf final ∧
        cMid.history.length = midIdx ∧
        final.history[midIdx]? = some (.segment (laneAgent r l) {payload1 l r} {payload2 r l}) ∧
        cMid.mem.cell (payload1 l r) = .of .nat (10 * l.val + r.val + 1) ∧
        cMidPost.mem.cell (payload2 r l) = .of .nat (10 * l.val + r.val + 1)) ∧
      (∃ sPre ch sSuf cPost cPostAfter,
        sched = sPre ++ ch :: sSuf ∧
        Run (k15TwoRoundLaunch putCellWrites payloadSegs)
          ((k15TwoRoundLaunch putCellWrites payloadSegs).initial init) sPre cPost ∧
        step (k15TwoRoundLaunch putCellWrites payloadSegs) cPost ch cPostAfter ∧
        Run (k15TwoRoundLaunch putCellWrites payloadSegs) cPostAfter sSuf final ∧
        cPost.history.length = postIdx ∧
        final.history[postIdx]? = some (.segment (laneAgent r l) {payload2 l r} ∅) ∧
        cPost.mem.cell (payload2 l r) = .of .nat (10 * r.val + l.val + 1))) := by
  obtain ⟨invF, hp1F, hp2F⟩ := payloadDataInv_run hzero hrun
  obtain ⟨_, prePos, midPos, postPos, _, _, _, _, _, _, hsegs, _, _⟩ :=
    k15TwoRound_barrier_hb putCellWrites payloadSegs init hzero sched final hrun hcomp
  constructor
  · intro r l
    have hpcNone := hcomp.1 (laneAgent r l)
    have h16 : (K15Run2Inv.fired invF) r l = 16 := by
      have h := (K15Run2Inv.pcSync invF) r l; rw [hpcNone] at h; exact h
    exact ⟨hp1F r l (by rw [hpcNone]; intro h; cases h), hp2F r l (Or.inl (by omega))⟩
  · intro r l
    refine ⟨midPos r l, postPos r l, ?_, ?_⟩
    · obtain ⟨sPre, ch, sSuf, cMid, cMidPost, hEq, hPre, hMid, hSuf, hLen, hGet, σ₁, hRun1, hCell1⟩ :=
        (hsegs r l).2.2.2.2.1
      obtain ⟨invMid, hp1Mid, _⟩ := payloadDataInv_run hzero hPre
      have hMidGet : cMidPost.history[cMid.history.length]? =
          some (.segment (laneAgent r l) {payload1 l r} {payload2 r l}) := by
        have hlenPost : cMid.history.length < cMidPost.history.length := by
          cases hMid with
          | segment _ _ _ _ _ => simp
          | fire _ _ hfg =>
              cases hfg with
              | cons _ _ _ _ rest =>
                  have hmono : ∀ {a m f es vs}, FireGroup (k15TwoRoundLaunch putCellWrites payloadSegs) a m es f vs →
                      m.history.length ≤ f.history.length := by
                    intro a m f es vs g
                    induction g with
                    | nil => exact le_refl _
                    | cons _ _ _ _ _ ih => exact le_trans (by simp) ih
                  exact Nat.lt_of_lt_of_le (by simp) (hmono rest)
          | deliver _ _ _ _ _ _ _ => simp
        have hrunExt : ∀ {a b : Config K15TwoRoundState} {cs},
            Run (k15TwoRoundLaunch putCellWrites payloadSegs) a cs b →
            ∀ i < a.history.length, b.history[i]? = a.history[i]? := by
          intro a b cs hr
          induction hr with
          | nil => intro i _; rfl
          | cons st _ ih =>
              intro i hi
              have hstepExt : ∀ {x y : Config K15TwoRoundState} {ch'},
                  step (k15TwoRoundLaunch putCellWrites payloadSegs) x ch' y →
                  ∀ j < x.history.length, y.history[j]? = x.history[j]? ∧ x.history.length ≤ y.history.length := by
                intro x y ch' hst j hj
                cases hst with
                | segment _ _ _ _ _ => exact ⟨List.getElem?_append_left hj, by simp⟩
                | fire _ _ hfg =>
                    have hfgExt : ∀ {a m f es vs}, FireGroup (k15TwoRoundLaunch putCellWrites payloadSegs) a m es f vs →
                        ∀ j < m.history.length, f.history[j]? = m.history[j]? ∧ m.history.length ≤ f.history.length := by
                      intro a m f es vs g
                      induction g with
                      | nil => intro j _; exact ⟨rfl, le_refl _⟩
                      | cons _ _ _ _ _ ihg =>
                          intro j hj
                          have h1 := ihg j (by simp; omega)
                          exact ⟨h1.1.trans (List.getElem?_append_left hj), le_trans (by simp) h1.2⟩
                    exact hfgExt hfg j hj
                | deliver _ _ _ _ _ _ _ => exact ⟨List.getElem?_append_left hj, by simp⟩
              have h1 := hstepExt st i hi
              exact (ih i (Nat.lt_of_lt_of_le hi h1.2)).trans h1.1
        rw [← hrunExt hSuf _ hlenPost, hLen]
        simpa [payloadSegs, midPayloadSeg] using hGet
      have hIsMid : cMid.pc (laneAgent r l) = some (.ready (.mid r l)) := by
        cases hMid with
        | @segment a st seg mem atPC code _ _ _ =>
            rw [List.getElem?_append_right (le_refl _)] at hMidGet
            simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq,
              Occurrence.segment.injEq] at hMidGet
            obtain ⟨rfl, hRd, hWr⟩ := hMidGet
            have hpcM := (K15Run2Inv.pcSync invMid) r l
            rw [atPC] at hpcM
            cases st with
            | mid r' l' => rcases hpcM with ⟨hr', hl', _⟩; subst r'; subst l'; exact atPC
            | pre r' l' =>
                exfalso
                rw [code, k15TwoRoundLaunch_prog] at hWr
                simp only [seqCallerAndEntry, payloadSegs, prePayloadSeg] at hWr
                have hmem : payload2 r l ∈ ({payload1 r l} : Set Addr) := hWr ▸ Set.mem_singleton _
                exact payload1_ne_payload2 r l r l (Set.mem_singleton_iff.mp hmem).symm
            | round1 r' l' rem cur hrf _ =>
                exfalso
                rcases hpcM with ⟨hr', hl', hlo, hhi, _, s₀, n, agree, hcut, hassign⟩; subst r'; subst l'
                have hdrop : (k15RoundGroups 0 1 r l).drop ((K15Run2Inv.fired invMid) r l) =
                    (k15RoundEm 0 1 r l ⟨(K15Run2Inv.fired invMid) r l, by omega⟩, []) ::
                    (k15RoundGroups 0 1 r l).drop ((K15Run2Inv.fired invMid) r l + 1) := by
                  have hlen : (K15Run2Inv.fired invMid) r l < (k15RoundGroups 0 1 r l).length := by
                    simp [k15RoundGroups]; omega
                  rw [List.drop_eq_getElem_cons hlen]
                  have ht0 : (k15RoundGroups 0 1 r l)[(K15Run2Inv.fired invMid) r l].2 = [] := by
                    obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired invMid) r l = j := ⟨_, rfl⟩
                    have hjl : j < 8 := by omega
                    simp only [hj]; interval_cases j <;> rfl
                  congr 1; exact Prod.ext rfl ht0
                rw [hdrop] at hcut
                have hw0 := (agentProgramLocal_step_of_cuts hrf agree hcut hassign).1
                rw [code, k15TwoRoundLaunch_prog, hw0] at hWr
                have hmem : payload2 r l ∈ (∅ : Set Addr) := hWr ▸ Set.mem_singleton _
                exact hmem
            | round2 r' l' rem cur hrf _ =>
                exfalso
                rcases hpcM with ⟨hr', hl', hlo, hhi, _, s₀, n, agree, hcut, hassign⟩; subst r'; subst l'
                have hdrop : (k15RoundGroups 0 2 r l).drop ((K15Run2Inv.fired invMid) r l - 8) =
                    (k15RoundEm 0 2 r l ⟨(K15Run2Inv.fired invMid) r l - 8, by omega⟩, []) ::
                    (k15RoundGroups 0 2 r l).drop ((K15Run2Inv.fired invMid) r l + 1 - 8) := by
                  have hlen : (K15Run2Inv.fired invMid) r l - 8 < (k15RoundGroups 0 2 r l).length := by
                    simp [k15RoundGroups]; omega
                  rw [List.drop_eq_getElem_cons hlen]
                  have ht0 : (k15RoundGroups 0 2 r l)[(K15Run2Inv.fired invMid) r l - 8].2 = [] := by
                    obtain ⟨j, hj⟩ : ∃ j, (K15Run2Inv.fired invMid) r l - 8 = j := ⟨_, rfl⟩
                    have hjl : j < 8 := by omega
                    simp only [hj]; interval_cases j <;> rfl
                  have hidxEq : (K15Run2Inv.fired invMid) r l - 8 + 1 = (K15Run2Inv.fired invMid) r l + 1 - 8 := by omega
                  rw [hidxEq]; congr 1; exact Prod.ext rfl ht0
                rw [hdrop] at hcut
                have hw0 := (agentProgramLocal_step_of_cuts hrf agree hcut hassign).1
                rw [code, k15TwoRoundLaunch_prog, hw0] at hWr
                have hmem : payload2 r l ∈ (∅ : Set Addr) := hWr ▸ Set.mem_singleton _
                exact hmem
            | post r' l' =>
                exfalso
                rw [code, k15TwoRoundLaunch_prog] at hWr
                have hmem : payload2 r l ∈ (payloadSegs.postSeg r l).writes cMid.mem := hWr ▸ Set.mem_singleton _
                simp [payloadSegs, postPayloadSeg] at hmem
        | @fire a _ _ _ _ _ atPC _ hfg =>
            exfalso
            obtain ⟨r₀, l₀, rfl⟩ := (K15Run2Inv.liveOnly invMid) a (by simp [atPC])
            have hpc₀ := (K15Run2Inv.pcSync invMid) r₀ l₀
            rw [atPC] at hpc₀
            obtain ⟨_, rfl, rfl, _⟩ := hpc₀
            obtain ⟨_, _, hhist, _⟩ := fireGroup_singleton_inv hfg
            rw [hhist, List.getElem?_append_right (le_refl _)] at hMidGet
            simp at hMidGet
        | deliver _ _ _ _ _ _ _ =>
            exfalso
            rw [List.getElem?_append_right (le_refl _)] at hMidGet; simp at hMidGet
      have hfMid : (K15Run2Inv.fired invMid) r l = 8 := by
        have h := (K15Run2Inv.pcSync invMid) r l; rw [hIsMid] at h; exact h.2.2
      obtain ⟨h5, _⟩ := (K15Run2Inv.ld1r1Order invMid) r l (by omega)
      have hnePre : cMid.pc (laneAgent l r) ≠ some (.ready (.pre l r)) := by
        intro hpreEq
        have hpcPeer := (K15Run2Inv.pcSync invMid) l r
        rw [hpreEq] at hpcPeer; omega
      have hMidRead : cMid.mem.cell (payload1 l r) = .of .nat (10 * l.val + r.val + 1) :=
        hp1Mid l r hnePre
      simp only [payloadSegs, midPayloadSeg, Option.some.injEq] at hRun1
      subst hRun1
      have hMidWrite : cMidPost.mem.cell (payload2 r l) = .of .nat (10 * l.val + r.val + 1) := by
        rw [hCell1, DistState.cell_putCell, hMidRead]
      exact ⟨sPre, ch, sSuf, cMid, cMidPost, hEq, hPre, hMid, hSuf, hLen,
        by simpa [payloadSegs, midPayloadSeg] using hGet, hMidRead, hMidWrite⟩
    · obtain ⟨sPre, ch, sSuf, cPost, cPostAfter, hEq, hPre, hMid, hSuf, hLen, hGet, _, _, _⟩ :=
        (hsegs r l).2.2.2.2.2.2.2.2.1
      obtain ⟨invPost, _, hp2Post⟩ := payloadDataInv_run hzero hPre
      have hPostGet : cPostAfter.history[cPost.history.length]? =
          some (.segment (laneAgent r l) {payload2 l r} ∅) := by
        have hlenPost : cPost.history.length < cPostAfter.history.length := by
          cases hMid with
          | segment _ _ _ _ _ => simp
          | fire _ _ hfg =>
              cases hfg with
              | cons _ _ _ _ rest =>
                  have hmono : ∀ {a m f es vs}, FireGroup (k15TwoRoundLaunch putCellWrites payloadSegs) a m es f vs →
                      m.history.length ≤ f.history.length := by
                    intro a m f es vs g
                    induction g with
                    | nil => exact le_refl _
                    | cons _ _ _ _ _ ih => exact le_trans (by simp) ih
                  exact Nat.lt_of_lt_of_le (by simp) (hmono rest)
          | deliver _ _ _ _ _ _ _ => simp
        have hrunExt : ∀ {a b : Config K15TwoRoundState} {cs},
            Run (k15TwoRoundLaunch putCellWrites payloadSegs) a cs b →
            ∀ i < a.history.length, b.history[i]? = a.history[i]? := by
          intro a b cs hr
          induction hr with
          | nil => intro i _; rfl
          | cons st _ ih =>
              intro i hi
              have hstepExt : ∀ {x y : Config K15TwoRoundState} {ch'},
                  step (k15TwoRoundLaunch putCellWrites payloadSegs) x ch' y →
                  ∀ j < x.history.length, y.history[j]? = x.history[j]? ∧ x.history.length ≤ y.history.length := by
                intro x y ch' hst j hj
                cases hst with
                | segment _ _ _ _ _ => exact ⟨List.getElem?_append_left hj, by simp⟩
                | fire _ _ hfg =>
                    have hfgExt : ∀ {a m f es vs}, FireGroup (k15TwoRoundLaunch putCellWrites payloadSegs) a m es f vs →
                        ∀ j < m.history.length, f.history[j]? = m.history[j]? ∧ m.history.length ≤ f.history.length := by
                      intro a m f es vs g
                      induction g with
                      | nil => intro j _; exact ⟨rfl, le_refl _⟩
                      | cons _ _ _ _ _ ihg =>
                          intro j hj
                          have h1 := ihg j (by simp; omega)
                          exact ⟨h1.1.trans (List.getElem?_append_left hj), le_trans (by simp) h1.2⟩
                    exact hfgExt hfg j hj
                | deliver _ _ _ _ _ _ _ => exact ⟨List.getElem?_append_left hj, by simp⟩
              have h1 := hstepExt st i hi
              exact (ih i (Nat.lt_of_lt_of_le hi h1.2)).trans h1.1
        rw [← hrunExt hSuf _ hlenPost, hLen]
        simpa [payloadSegs, postPayloadSeg] using hGet
      have hIsPost : cPost.pc (laneAgent r l) = some (.ready (.post r l)) := by
        cases hMid with
        | @segment a st seg mem atPC code _ _ _ =>
            rw [List.getElem?_append_right (le_refl _)] at hPostGet
            simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq,
              Occurrence.segment.injEq] at hPostGet
            obtain ⟨rfl, hRd, hWr⟩ := hPostGet
            have hpcP := (K15Run2Inv.pcSync invPost) r l
            rw [atPC] at hpcP
            cases st with
            | post r' l' => rcases hpcP with ⟨hr', hl', _⟩; subst r'; subst l'; exact atPC
            | pre r' l' =>
                exfalso
                rw [code, k15TwoRoundLaunch_prog] at hRd
                simp only [seqCallerAndEntry, payloadSegs, prePayloadSeg] at hRd
                have hmem : payload2 l r ∈ (∅ : Set Addr) := hRd ▸ Set.mem_singleton _
                exact hmem
            | mid r' l' =>
                exfalso
                rw [code, k15TwoRoundLaunch_prog] at hRd
                simp only [seqCallerAndEntry, payloadSegs, midPayloadSeg] at hRd
                have hmem : payload2 l r ∈ ({payload1 l r} : Set Addr) := hRd ▸ Set.mem_singleton _
                exact payload1_ne_payload2 l r l r (Set.mem_singleton_iff.mp hmem).symm
            | round1 r' l' rem cur hrf _ =>
                exfalso
                rw [code, k15TwoRoundLaunch_prog] at hRd
                have hr0 : ((agentProgramLocal (k15LaneArgs r l)).segment cur).reads cPost.mem = ∅ := by
                  have hent : enterDist (k15LaneArgs r l) cur cPost.mem = some cPost.mem := by simp [enterDist, hrf.1]
                  dsimp only [agentProgramLocal]; rw [hent]
                  cases hprep : prepareLocal (k15LaneArgs r l) cur cPost.mem with
                  | none => rfl
                  | some prep =>
                      have hp : cur.prepare (k15LaneArgs r l) (cPost.mem.view (laneAgent r l)) = some prep := hprep
                      have hreads := (Cursor.prepare_readFree hrf hp).1 (cPost.mem.view (laneAgent r l))
                      ext p; simp [Segment.ofStmts, k15LaneArgs, hreads]
                rw [hr0] at hRd
                have hmem : payload2 l r ∈ (∅ : Set Addr) := hRd ▸ Set.mem_singleton _
                exact hmem
            | round2 r' l' rem cur hrf _ =>
                exfalso
                rw [code, k15TwoRoundLaunch_prog] at hRd
                have hr0 : ((agentProgramLocal (k15LaneArgs r l)).segment cur).reads cPost.mem = ∅ := by
                  have hent : enterDist (k15LaneArgs r l) cur cPost.mem = some cPost.mem := by simp [enterDist, hrf.1]
                  dsimp only [agentProgramLocal]; rw [hent]
                  cases hprep : prepareLocal (k15LaneArgs r l) cur cPost.mem with
                  | none => rfl
                  | some prep =>
                      have hp : cur.prepare (k15LaneArgs r l) (cPost.mem.view (laneAgent r l)) = some prep := hprep
                      have hreads := (Cursor.prepare_readFree hrf hp).1 (cPost.mem.view (laneAgent r l))
                      ext p; simp [Segment.ofStmts, k15LaneArgs, hreads]
                rw [hr0] at hRd
                have hmem : payload2 l r ∈ (∅ : Set Addr) := hRd ▸ Set.mem_singleton _
                exact hmem
        | @fire a _ _ _ _ _ atPC _ hfg =>
            exfalso
            obtain ⟨r₀, l₀, rfl⟩ := (K15Run2Inv.liveOnly invPost) a (by simp [atPC])
            have hpc₀ := (K15Run2Inv.pcSync invPost) r₀ l₀
            rw [atPC] at hpc₀
            obtain ⟨_, rfl, rfl, _⟩ := hpc₀
            obtain ⟨_, _, hhist, _⟩ := fireGroup_singleton_inv hfg
            rw [hhist, List.getElem?_append_right (le_refl _)] at hPostGet
            simp at hPostGet
        | deliver _ _ _ _ _ _ _ =>
            exfalso
            rw [List.getElem?_append_right (le_refl _)] at hPostGet; simp at hPostGet
      have hfPost : (K15Run2Inv.fired invPost) r l = 16 := by
        have h := (K15Run2Inv.pcSync invPost) r l; rw [hIsPost] at h; exact h.2.2
      obtain ⟨h13, _⟩ := (K15Run2Inv.ld1r2Order invPost) r l (by omega)
      have hPostRead : cPost.mem.cell (payload2 l r) = .of .nat (10 * r.val + l.val + 1) :=
        hp2Post l r (Or.inl (by omega))
      exact ⟨sPre, ch, sSuf, cPost, cPostAfter, hEq, hPre, hMid, hSuf, hLen,
        by simpa [payloadSegs, postPayloadSeg] using hGet, hPostRead⟩


/-- Non-vacuity corollary chaining `k15_twoRound_completes_concrete` into
`k15_twoRound_payload_dataflow`: from `k15ZeroInit` (where `payload2 0 1` starts
at `0`), there exists a complete run where every wait fires and `final.mem.cell
(payload2 0 1) = .of .nat 11` (peer `(1, 0)`'s `prePayloadSeg` value). -/
theorem k15_twoRound_payload_dataflow_concrete :
    k15ZeroInit.cell (payload2 0 1) = .of .nat 0 ∧
    ∃ sched final,
      Run (k15TwoRoundLaunch putCellWrites payloadSegs)
        ((k15TwoRoundLaunch putCellWrites payloadSegs).initial k15ZeroInit) sched final ∧
      Complete final ∧
      final.mem.cell (payload2 0 1) = .of .nat 11 := by
  obtain ⟨sched, final, hrun, hcomp, _⟩ := k15_twoRound_completes_concrete
  exact ⟨rfl, sched, final, hrun, hcomp,
    ((k15_twoRound_payload_dataflow k15ZeroInit k15ZeroInit_flagsZero sched final hrun hcomp).1 0 1).2⟩

#axiomsClean k15ZeroInit_flagsZero
#axiomsClean k15_oneRound_concrete_hb
#axiomsClean k15_twoRound_sound
#axiomsClean k15_twoRound_concrete_hb
#axiomsClean k15_twoRound_payload_dataflow
#axiomsClean k15_twoRound_payload_dataflow_concrete
#axiomsClean k15_host_n_word_allocation_oob
#axiomsClean k15_oneRound_completes_concrete
#axiomsClean k15_twoRound_completes_concrete

end VeriTile.Tests.Tutorial06FallbackBarrier
