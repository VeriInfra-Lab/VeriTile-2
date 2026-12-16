import bench.dist.tutorials.T06.Proofs.FallbackBarrierNOneRound

/-! #1814: Symbolic-rank-count (`N : Nat`, `hN : 2 ≤ N`) two-round sequential K15/K16
fallback barrier happens-before proof (`k15TwoRoundN_barrier_hb_aux`) and symbolic-`N`
two-round completion theorem (`k15TwoRoundLaunchN_completes_aux`).

Sits **beside** the unchanged signed fixed-configuration (`N = 2`) rows in
`FallbackBarrier.lean`. -/

namespace VeriTile.Bench.T06.Proofs.FallbackBarrierN

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T06.Proofs.FallbackBarrier (stmtsAssignOnly cutsAssignOnly SegmentAt)
open private prepareLocal blockAgree_empty_of_sameLocal enterDist
  from VeriTile.Staging.Dist.TritonDistProgram
open private k15Body cuts from tests.lean.dist.TritonDistRegions
open private prepare_agree blockAgree_trans fireGroup_frame
  from tests.lean.dist.K15CursorLaunch
open private run_snoc run_ind_snoc SegmentAt.snoc
  from bench.dist.tutorials.T06.Proofs.FallbackBarrier
open private seqCallerAndEntryN from bench.dist.tutorials.T06.Proofs.FallbackBarrierNLaunch
open private bumpMem from VeriTile.Dist.Exec

/-! ## 1. Round-2 phase contribution and `K15Run2InvN` -/

/-- Number of epoch-1 CTA phase arrivals (`0`, `1`, or `2`) contributed by a lane
with `f` total fired events across both rounds. -/
def phaseContrib2 (f : Nat) : Nat :=
  if f ≤ 10 then 0 else if f ≤ 14 then 1 else 2

theorem phaseContrib2_le_two (f : Nat) : phaseContrib2 f ≤ 2 := by
  unfold phaseContrib2; split_ifs <;> omega

theorem phaseContrib2_le_one {f : Nat} (hf : f ≤ 14) : phaseContrib2 f ≤ 1 := by
  unfold phaseContrib2; split_ifs <;> omega

private structure K15Run2InvN (N : Nat) (w : CellWrites) (segs : K15CallerSegmentsN N)
    (init : DistState) (sched : Schedule) (c : Config (K15TwoRoundStateN N)) where
  pendingEmpty : c.pending = []
  liveOnly : ∀ a, (c.pc a).isSome → ∃ r l : Fin N, a = laneAgentN r l
  fired : Fin N → Fin N → Nat
  firedLe : ∀ r l, fired r l ≤ 16
  pos : ∀ r l, Fin (fired r l) → Nat
  posLt : ∀ r l k, pos r l k < c.history.length
  posMono : ∀ r l (k₁ k₂ : Fin (fired r l)), k₁.val < k₂.val → pos r l k₁ < pos r l k₂
  posIssued : ∀ r l (k : Fin (fired r l)),
    c.history[pos r l k]? =
      some (.issued (laneAgentN r l) (k15TwoEmN N r l ⟨k.val, by have := firedLe r l; omega⟩))
  histClassify : ∀ idx < c.history.length, ∀ x, c.history[idx]? = some x →
    (∃ (r l : Fin N), ∃ rd wr, (∀ (r' : Fin N) k', flagAddrN r' k' ∉ wr) ∧ x = .segment (laneAgentN r l) rd wr) ∨
    (∃ (r l : Fin N) (k : Fin (fired r l)), idx = pos r l k ∧
      x = .issued (laneAgentN r l) (k15TwoEmN N r l ⟨k.val, by have := firedLe r l; omega⟩))
  preSegOk : ∀ r l, c.pc (laneAgentN r l) ≠ some (.ready (.pre r l)) →
    ∃ idx < c.history.length,
      SegmentAt (k15TwoRoundLaunchN N w segs) init sched c (laneAgentN r l) (segs.preSeg r l) idx ∧
      ∀ h0 : 0 < fired r l, idx < pos r l ⟨0, h0⟩
  midSegOk : ∀ r l, (8 ≤ fired r l ∧ c.pc (laneAgentN r l) ≠ some (.ready (.mid r l))) →
    ∃ idx < c.history.length,
      SegmentAt (k15TwoRoundLaunchN N w segs) init sched c (laneAgentN r l) (segs.midSeg r l) idx ∧
      (∀ h7 : 7 < fired r l, pos r l ⟨7, h7⟩ < idx) ∧
      (∀ h8 : 8 < fired r l, idx < pos r l ⟨8, h8⟩)
  postSegOk : ∀ r l, c.pc (laneAgentN r l) = none →
    ∃ idx < c.history.length,
      SegmentAt (k15TwoRoundLaunchN N w segs) init sched c (laneAgentN r l) (segs.postSeg r l) idx ∧
      ∀ h15 : 15 < fired r l, pos r l ⟨15, h15⟩ < idx
  pcSync : ∀ r l, match c.pc (laneAgentN r l) with
    | none => fired r l = 16
    | some (.ready (.pre r' l')) => r' = r ∧ l' = l ∧ fired r l = 0
    | some (.ready (.round1 r' l' rem cur _ _)) =>
        r' = r ∧ l' = l ∧ 1 ≤ fired r l ∧ fired r l ≤ 7 ∧ rem = 8 - fired r l ∧
        ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
          cuts (k15LaneArgsN N r l) cur s₀ n = some ((k15RoundGroupsN N 0 1 r l).drop (fired r l)) ∧
          cutsAssignOnly (k15LaneArgsN N r l) cur s₀ n = some Bool.true
    | some (.ready (.mid r' l')) => r' = r ∧ l' = l ∧ fired r l = 8
    | some (.ready (.round2 r' l' rem cur _ _)) =>
        r' = r ∧ l' = l ∧ 9 ≤ fired r l ∧ fired r l ≤ 15 ∧ rem = 16 - fired r l ∧
        ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
          cuts (k15LaneArgsN N r l) cur s₀ n = some ((k15RoundGroupsN N 0 2 r l).drop (fired r l - 8)) ∧
          cutsAssignOnly (k15LaneArgsN N r l) cur s₀ n = some Bool.true
    | some (.ready (.post r' l')) => r' = r ∧ l' = l ∧ fired r l = 16
    | some (.waiting h t cont) =>
        ∃ hlt : fired r l < 16, h = k15TwoEmN N r l ⟨fired r l, hlt⟩ ∧ t = [] ∧
        ∀ vs : List (Option MemCell), vs.length = 1 →
          match cont vs with
          | .pre _ _ => False
          | .round1 r' l' rem cur _ _ =>
              r' = r ∧ l' = l ∧ fired r l ≤ 6 ∧ rem = 8 - (fired r l + 1) ∧
              ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
                cuts (k15LaneArgsN N r l) cur s₀ n =
                  some ((k15RoundGroupsN N 0 1 r l).drop (fired r l + 1)) ∧
                cutsAssignOnly (k15LaneArgsN N r l) cur s₀ n = some Bool.true
          | .mid r' l' => r' = r ∧ l' = l ∧ fired r l = 7
          | .round2 r' l' rem cur _ _ =>
              r' = r ∧ l' = l ∧ 8 ≤ fired r l ∧ fired r l ≤ 14 ∧ rem = 16 - (fired r l + 1) ∧
              ∃ s₀ n, BlockAgree ∅ s₀ (c.mem.view (laneAgentN r l)) ∧
                cuts (k15LaneArgsN N r l) cur s₀ n =
                  some ((k15RoundGroupsN N 0 2 r l).drop (fired r l + 1 - 8)) ∧
                cutsAssignOnly (k15LaneArgsN N r l) cur s₀ n = some Bool.true
          | .post r' l' => r' = r ∧ l' = l ∧ fired r l = 15
  flag0Val : ∀ l r : Fin N,
    (c.mem.cell (flagAddrN r (0 + l.val))).readAs .nat =
      some (if fired l r = 0 then 0 else if fired l r ≤ 8 then 1 else 2)
  flag1Val : ∀ l r : Fin N,
    (c.mem.cell (flagAddrN r (N + l.val))).readAs .nat =
      some (if fired l r ≤ 4 then 0 else if fired l r ≤ 12 then 1 else 2)
  phase0Val : ∀ r : Fin N,
    c.toMachine.count? (k15TwoRoundLaunchN N w segs).initialCount (phaseCounterN r 0) =
      some (∑ u : Fin N, phaseContrib (fired r u))
  phase1Val : ∀ r : Fin N,
    c.toMachine.count? (k15TwoRoundLaunchN N w segs).initialCount (phaseCounterN r 1) =
      some (∑ u : Fin N, phaseContrib2 (fired r u))
  wait0r1Order : ∀ r l, (h4 : 4 ≤ fired r l) →
    ∀ u : Fin N, ∃ h3 : 3 ≤ fired r u, pos r u ⟨2, by omega⟩ < pos r l ⟨3, by omega⟩
  wait1r1Order : ∀ r l, (h8 : 8 ≤ fired r l) →
    ∀ u : Fin N, ∃ h7 : 7 ≤ fired r u, pos r u ⟨6, by omega⟩ < pos r l ⟨7, by omega⟩
  ld1r1Order : ∀ r l, (h6 : 6 ≤ fired r l) →
    ∃ h5 : 5 ≤ fired l r, pos l r ⟨4, by omega⟩ < pos r l ⟨5, by omega⟩
  ld0r2Order : ∀ r l, (h10 : 10 ≤ fired r l) →
    ∃ h9 : 9 ≤ fired l r, pos l r ⟨8, by omega⟩ < pos r l ⟨9, by omega⟩
  wait0r2Order : ∀ r l, (h12 : 12 ≤ fired r l) →
    ∀ u : Fin N, ∃ h11 : 11 ≤ fired r u, pos r u ⟨10, by omega⟩ < pos r l ⟨11, by omega⟩
  wait1r2Order : ∀ r l, (h16 : 16 ≤ fired r l) →
    ∀ u : Fin N, ∃ h15 : 15 ≤ fired r u, pos r u ⟨14, by omega⟩ < pos r l ⟨15, by omega⟩
  ld1r2Order : ∀ r l, (h14 : 14 ≤ fired r l) →
    ∃ h13 : 13 ≤ fired l r, pos l r ⟨12, by omega⟩ < pos r l ⟨13, by omega⟩

private def k15Run2InvN_initial {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    {init : DistState} (hzero : FlagsInitZeroN N init) :
    K15Run2InvN N w segs init [] ((k15TwoRoundLaunchN N w segs).initial init) where
  pendingEmpty := rfl
  liveOnly a ha := k15TwoRoundLaunchN_start_lanes N w segs a (by simpa [Launch.initial] using ha)
  fired _ _ := 0
  firedLe _ _ := by omega
  pos _ _ k := absurd k.isLt (by omega)
  posLt _ _ k := absurd k.isLt (by omega)
  posMono _ _ k₁ _ _ := absurd k₁.isLt (by omega)
  posIssued _ _ k := absurd k.isLt (by omega)
  histClassify _ hlt := by simp [Launch.initial] at hlt
  preSegOk r l hne := absurd (by simp [Launch.initial, k15TwoRoundLaunchN_start_lane]) hne
  midSegOk _ _ h := by omega
  postSegOk r l hnone := by simp [Launch.initial, k15TwoRoundLaunchN_start_lane] at hnone
  pcSync r l := by simp [Launch.initial, k15TwoRoundLaunchN_start_lane]
  flag0Val l r := by simpa [Launch.initial, zero_add] using hzero r ⟨l.val, by have := l.isLt; omega⟩
  flag1Val l r := by simpa [Launch.initial] using hzero r ⟨N + l.val, by have := l.isLt; omega⟩
  phase0Val r := by
    simp [Launch.initial, Machine.count?, Machine.trace, Counter.value,
      Launch.initialCount, k15TwoRoundLaunchN, phaseCounterN, phaseContrib]
  phase1Val r := by
    simp [Launch.initial, Machine.count?, Machine.trace, Counter.value,
      Launch.initialCount, k15TwoRoundLaunchN, phaseCounterN, phaseContrib2]
  wait0r1Order _ _ h := by omega
  wait1r1Order _ _ h := by omega
  ld1r1Order _ _ h := by omega
  ld0r2Order _ _ h := by omega
  wait0r2Order _ _ h := by omega
  wait1r2Order _ _ h := by omega
  ld1r2Order _ _ h := by omega

set_option maxHeartbeats 2000000 in
private theorem k15Run2InvN_step {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    {init : DistState} {sched : Schedule}
    {c d : Config (K15TwoRoundStateN N)} {ch : Choice}
    (hpreRun : Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched c)
    (hinv : Nonempty (K15Run2InvN N w segs init sched c))
    (hs : step (k15TwoRoundLaunchN N w segs) c ch d) :
    Nonempty (K15Run2InvN N w segs init (sched ++ [ch]) d) := by
  obtain ⟨inv⟩ := hinv
  cases hs with
  | @segment a st seg mem atPC code owner hacc success =>
      have hstOrig : step (k15TwoRoundLaunchN N w segs) c (.agent a)
          { mem := mem
            history := c.history ++ [.segment a (seg.reads c.mem) (seg.writes c.mem)]
            pending := c.pending
            pc := Function.update c.pc a (((k15TwoRoundLaunchN N w segs).program a).next st c.mem).cursor } :=
        step.segment atPC code owner hacc success
      obtain ⟨r₀, l₀, rfl⟩ := inv.liveOnly a (by simp [atPC])
      have hpc₀ := inv.pcSync r₀ l₀
      rw [atPC] at hpc₀
      have hnoFlag : ∀ (r' : Fin N) k', flagAddrN r' k' ∉ seg.writes c.mem := by
        rw [code, k15TwoRoundLaunchN_prog]
        cases st with
        | pre _ _ => exact segs.preNoFlag r₀ l₀ c.mem
        | round1 r' l' rem cur hrf hvw =>
            rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
            subst r'; subst l'
            have hdrop : (k15RoundGroupsN N 0 1 r₀ l₀).drop (inv.fired r₀ l₀) =
                (k15RoundEmN N 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, by omega⟩, []) ::
                  (k15RoundGroupsN N 0 1 r₀ l₀).drop (inv.fired r₀ l₀ + 1) := by
              rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; omega)]
              congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 1 r₀ l₀ ⟨inv.fired r₀ l₀, by omega⟩)
            rw [hdrop] at hcut
            intro r' k' hp
            exact (agentProgramLocal_step_of_cutsN hrf agree hcut hassign).1 (flagAddrN r' k') hp
        | mid _ _ => exact segs.midNoFlag r₀ l₀ c.mem
        | round2 r' l' rem cur hrf hvw =>
            rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
            subst r'; subst l'
            have hdrop : (k15RoundGroupsN N 0 2 r₀ l₀).drop (inv.fired r₀ l₀ - 8) =
                (k15RoundEmN N 0 2 r₀ l₀ ⟨inv.fired r₀ l₀ - 8, by omega⟩, []) ::
                  (k15RoundGroupsN N 0 2 r₀ l₀).drop (inv.fired r₀ l₀ - 8 + 1) := by
              rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; omega)]
              congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 2 r₀ l₀ ⟨inv.fired r₀ l₀ - 8, by omega⟩)
            rw [hdrop] at hcut
            intro r' k' hp
            exact (agentProgramLocal_step_of_cutsN hrf agree hcut hassign).1 (flagAddrN r' k') hp
        | post _ _ => exact segs.postNoFlag r₀ l₀ c.mem
      have hflagEq : ∀ (r' : Fin N) k', mem.cell (flagAddrN r' k') = c.mem.cell (flagAddrN r' k') := by
        intro r' k'
        have hsound := k15TwoRoundLaunchN_footprints N w segs (laneAgentN r₀ l₀) st
        exact hsound.frame c.mem mem (code ▸ success) (flagAddrN r' k')
          (by rw [← code]; exact hnoFlag r' k')
      have hotherLocal : ∀ r l : Fin N, laneAgentN r l ≠ laneAgentN r₀ l₀ →
          DistState.SameLocal (laneAgentN r l) c.mem mem := by
        intro r l hne
        have hsound := k15TwoRoundLaunchN_footprints N w segs (laneAgentN r₀ l₀) st
        obtain ⟨-, conf⟩ := hsound.confined c.mem mem (code ▸ success)
        exact conf (laneAgentN r l)
          (by rw [← code, owner]; simpa [Agent.within] using hne)
          (by rw [← code, owner]; simpa [Agent.within] using hne.symm)
      refine ⟨{
        pendingEmpty := inv.pendingEmpty
        liveOnly := fun b hb => by
          by_cases hba : b = laneAgentN r₀ l₀
          · exact ⟨r₀, l₀, hba⟩
          · exact inv.liveOnly b (by simpa [Function.update_of_ne hba] using hb)
        fired := inv.fired
        firedLe := inv.firedLe
        pos := inv.pos
        posLt := fun r l k => by
          simp only [List.length_append, List.length_singleton]
          exact Nat.lt_trans (inv.posLt r l k) (Nat.lt_succ_self _)
        posMono := inv.posMono
        posIssued := fun r l k => by
          rw [List.getElem?_append_left (inv.posLt r l k)]
          exact inv.posIssued r l k
        histClassify := fun idx hlt x hx => by
          simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt0 : idx < c.history.length
          · rw [List.getElem?_append_left hlt0] at hx
            exact inv.histClassify idx hlt0 x hx
          · have heq : idx = c.history.length := by omega
            subst heq
            rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
              Option.some.injEq] at hx
            subst hx
            exact Or.inl ⟨r₀, l₀, seg.reads c.mem, seg.writes c.mem, hnoFlag, rfl⟩
        preSegOk := fun r l hne => by
          by_cases same : laneAgentN r l = laneAgentN r₀ l₀
          · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
            cases st with
            | pre r' l' =>
                rcases hpc₀ with ⟨hr', hl', hf0⟩; subst r'; subst l'
                rw [code, k15TwoRoundLaunchN_prog] at success
                obtain ⟨⟨σ₁, hrun1, hcell1⟩, -, -, -, -⟩ := k15Start_entry_stepN (Or.inl rfl)
                  (segs.preSound r l) (segs.preAgent r l) (segs.preNoFlag r l) success
                refine ⟨c.history.length, by simp, ?_, fun h0 => by omega⟩
                refine ⟨sched, .agent (laneAgentN r l), [], c, _, by simp, hpreRun, hstOrig,
                  .nil _, rfl, ?_, ⟨σ₁, hrun1, hcell1⟩⟩
                rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero]
                rw [code, k15TwoRoundLaunchN_prog]; rfl
            | _ =>
                have hneOld : c.pc (laneAgentN r l) ≠ some (.ready (.pre r l)) := by
                  rw [atPC]; intro heq; cases heq
                obtain ⟨idx, hlt, hsat, h0⟩ := inv.preSegOk r l hneOld
                exact ⟨idx, by simp; omega,
                  SegmentAt.snoc hsat hstOrig (List.getElem?_append_left hlt), h0⟩
          · have hneOld : c.pc (laneAgentN r l) ≠ some (.ready (.pre r l)) := by
              simpa [Function.update_of_ne same] using hne
            obtain ⟨idx, hlt, hsat, h0⟩ := inv.preSegOk r l hneOld
            exact ⟨idx, by simp; omega,
              SegmentAt.snoc hsat hstOrig (List.getElem?_append_left hlt), h0⟩
        midSegOk := fun r l hcond => by
          by_cases same : laneAgentN r l = laneAgentN r₀ l₀
          · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
            cases st with
            | mid r' l' =>
                rcases hpc₀ with ⟨hr', hl', hf8⟩; subst r'; subst l'
                rw [code, k15TwoRoundLaunchN_prog] at success
                obtain ⟨⟨σ₁, hrun1, hcell1⟩, -, -, -, -⟩ := k15Start_entry_stepN (Or.inr rfl)
                  (segs.midSound r l) (segs.midAgent r l) (segs.midNoFlag r l) success
                refine ⟨c.history.length, by simp, ?_, fun h7 => inv.posLt r l ⟨7, h7⟩, fun h8 => by omega⟩
                refine ⟨sched, .agent (laneAgentN r l), [], c, _, by simp, hpreRun, hstOrig,
                  .nil _, rfl, ?_, ⟨σ₁, hrun1, hcell1⟩⟩
                rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero]
                rw [code, k15TwoRoundLaunchN_prog]; rfl
            | _ =>
                have hneOld : c.pc (laneAgentN r l) ≠ some (.ready (.mid r l)) := by
                  rw [atPC]; intro heq; cases heq
                obtain ⟨idx, hlt, hsat, h7, h8⟩ := inv.midSegOk r l ⟨hcond.1, hneOld⟩
                exact ⟨idx, by simp; omega,
                  SegmentAt.snoc hsat hstOrig (List.getElem?_append_left hlt), h7, h8⟩
          · have hneOld : c.pc (laneAgentN r l) ≠ some (.ready (.mid r l)) := by
              simpa [Function.update_of_ne same] using hcond.2
            obtain ⟨idx, hlt, hsat, h7, h8⟩ := inv.midSegOk r l ⟨hcond.1, hneOld⟩
            exact ⟨idx, by simp; omega,
              SegmentAt.snoc hsat hstOrig (List.getElem?_append_left hlt), h7, h8⟩
        postSegOk := fun r l hnone => by
          by_cases same : laneAgentN r l = laneAgentN r₀ l₀
          · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
            cases st with
            | post r' l' =>
                rcases hpc₀ with ⟨hr', hl', hf16⟩; subst r'; subst l'
                refine ⟨c.history.length, by simp, ?_, fun h15 => inv.posLt r l ⟨15, h15⟩⟩
                refine ⟨sched, .agent (laneAgentN r l), [], c, _, by simp, hpreRun, hstOrig,
                  .nil _, rfl, ?_, ⟨mem, ?_, fun _ => rfl⟩⟩
                · rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero]
                  rw [code, k15TwoRoundLaunchN_prog]
                · rw [code, k15TwoRoundLaunchN_prog] at success; exact success
            | pre r' l' =>
                rcases hpc₀ with ⟨hr', hl', hf0⟩; subst r'; subst l'
                rw [code, k15TwoRoundLaunchN_prog] at success
                obtain ⟨-, -, -, k, hnext, -⟩ := k15Start_entry_stepN (Or.inl rfl)
                  (segs.preSound r l) (segs.preAgent r l) (segs.preNoFlag r l) success
                rw [k15TwoRoundLaunchN_next_pre_emit N w segs r l c.mem _ _ _ hnext] at hnone
                simp [Next.cursor] at hnone
            | round1 r' l' rem cur hrf hvw =>
                rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
                subst r'; subst l'
                have hdrop : (k15RoundGroupsN N 0 1 r l).drop (inv.fired r l) =
                    (k15RoundEmN N 0 1 r l ⟨inv.fired r l, by omega⟩, []) ::
                      (k15RoundGroupsN N 0 1 r l).drop (inv.fired r l + 1) := by
                  rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; omega)]
                  congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 1 r l ⟨inv.fired r l, by omega⟩)
                rw [hdrop] at hcut
                obtain ⟨-, hstep⟩ := agentProgramLocal_step_of_cutsN hrf agree hcut hassign
                rw [code, k15TwoRoundLaunchN_prog] at success
                obtain ⟨-, -, k, hnext, -⟩ := hstep mem success
                rw [k15TwoRoundLaunchN_next_round1_emit N w segs r l rem cur hrf hvw c.mem _ _ _ hnext] at hnone
                simp [Next.cursor] at hnone
            | mid r' l' =>
                rcases hpc₀ with ⟨hr', hl', hf8⟩; subst r'; subst l'
                rw [code, k15TwoRoundLaunchN_prog] at success
                obtain ⟨-, -, -, k, hnext, -⟩ := k15Start_entry_stepN (Or.inr rfl)
                  (segs.midSound r l) (segs.midAgent r l) (segs.midNoFlag r l) success
                rw [k15TwoRoundLaunchN_next_mid_emit N w segs r l c.mem _ _ _ hnext] at hnone
                simp [Next.cursor] at hnone
            | round2 r' l' rem cur hrf hvw =>
                rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
                subst r'; subst l'
                have hdrop : (k15RoundGroupsN N 0 2 r l).drop (inv.fired r l - 8) =
                    (k15RoundEmN N 0 2 r l ⟨inv.fired r l - 8, by omega⟩, []) ::
                      (k15RoundGroupsN N 0 2 r l).drop (inv.fired r l - 8 + 1) := by
                  rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; omega)]
                  congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 2 r l ⟨inv.fired r l - 8, by omega⟩)
                rw [hdrop] at hcut
                obtain ⟨-, hstep⟩ := agentProgramLocal_step_of_cutsN hrf agree hcut hassign
                rw [code, k15TwoRoundLaunchN_prog] at success
                obtain ⟨-, -, k, hnext, -⟩ := hstep mem success
                rw [k15TwoRoundLaunchN_next_round2_emit N w segs r l rem cur hrf hvw c.mem _ _ _ hnext] at hnone
                simp [Next.cursor] at hnone
          · have hnoneOld : c.pc (laneAgentN r l) = none := by
              simpa [Function.update_of_ne same] using hnone
            obtain ⟨idx, hlt, hsat, h15⟩ := inv.postSegOk r l hnoneOld
            exact ⟨idx, by simp; omega,
              SegmentAt.snoc hsat hstOrig (List.getElem?_append_left hlt), h15⟩
        pcSync := fun r l => by
          by_cases same : laneAgentN r l = laneAgentN r₀ l₀
          · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
            simp only [Function.update_self]
            cases st with
            | pre r' l' =>
                rcases hpc₀ with ⟨hr', hl', hf0⟩; subst r'; subst l'
                rw [code, k15TwoRoundLaunchN_prog] at success
                obtain ⟨-, -, -, k, hnext, hcont⟩ := k15Start_entry_stepN (Or.inl rfl)
                  (segs.preSound r l) (segs.preAgent r l) (segs.preNoFlag r l) success
                rw [k15TwoRoundLaunchN_next_pre_emit N w segs r l c.mem _ _ _ hnext]
                dsimp only [Next.cursor]
                refine ⟨by omega, by simp [k15TwoEmN, hf0], rfl, fun vs _ => ?_⟩
                exact ⟨rfl, rfl, by omega, by omega, by simpa [hf0] using hcont vs⟩
            | round1 r' l' rem cur hrf hvw =>
                rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
                subst r'; subst l'
                have hdrop : (k15RoundGroupsN N 0 1 r l).drop (inv.fired r l) =
                    (k15RoundEmN N 0 1 r l ⟨inv.fired r l, by omega⟩, []) ::
                      (k15RoundGroupsN N 0 1 r l).drop (inv.fired r l + 1) := by
                  rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; omega)]
                  congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 1 r l ⟨inv.fired r l, by omega⟩)
                rw [hdrop] at hcut
                obtain ⟨-, hstep⟩ := agentProgramLocal_step_of_cutsN hrf agree hcut hassign
                rw [code, k15TwoRoundLaunchN_prog] at success
                obtain ⟨-, -, k, hnext, hcont⟩ := hstep mem success
                rw [k15TwoRoundLaunchN_next_round1_emit N w segs r l rem cur hrf hvw c.mem _ _ _ hnext]
                dsimp only [Next.cursor]
                refine ⟨by omega, by simp [k15TwoEmN, show inv.fired r l < 8 by omega], rfl, fun vs _ => ?_⟩
                by_cases h7 : inv.fired r l = 7
                · have hrem1 : rem ≤ 1 := by omega
                  simp only [hrem1, ↓reduceIte]; exact ⟨trivial, trivial, h7⟩
                · have hremGt : ¬ (rem ≤ 1) := by omega
                  simp only [hremGt, ↓reduceIte]; exact ⟨trivial, trivial, by omega, by omega, hcont vs⟩
            | mid r' l' =>
                rcases hpc₀ with ⟨hr', hl', hf8⟩; subst r'; subst l'
                rw [code, k15TwoRoundLaunchN_prog] at success
                obtain ⟨-, -, -, k, hnext, hcont⟩ := k15Start_entry_stepN (Or.inr rfl)
                  (segs.midSound r l) (segs.midAgent r l) (segs.midNoFlag r l) success
                rw [k15TwoRoundLaunchN_next_mid_emit N w segs r l c.mem _ _ _ hnext]
                simp only [List.map_nil, Next.cursor]
                refine ⟨by omega, ?_, trivial, fun vs _ => ?_⟩
                · simp only [k15TwoEmN, hf8, show ¬ (8 < 8) by omega, ↓reduceDIte]
                  exact k15RoundEmN_qualify N 1 2 r l ⟨0, by omega⟩
                · exact ⟨trivial, trivial, by omega, by omega, by omega, by simpa [hf8] using hcont vs⟩
            | round2 r' l' rem cur hrf hvw =>
                rcases hpc₀ with ⟨hr', hl', hlo, hhi, hrem, s₀, n, agree, hcut, hassign⟩
                subst r'; subst l'
                have hdrop : (k15RoundGroupsN N 0 2 r l).drop (inv.fired r l - 8) =
                    (k15RoundEmN N 0 2 r l ⟨inv.fired r l - 8, by omega⟩, []) ::
                      (k15RoundGroupsN N 0 2 r l).drop (inv.fired r l + 1 - 8) := by
                  rw [List.drop_eq_getElem_cons (by simp [k15RoundGroupsN_length]; omega)]
                  have hidxEq : inv.fired r l - 8 + 1 = inv.fired r l + 1 - 8 := by omega
                  rw [hidxEq]
                  congr 1; exact Prod.ext rfl (k15RoundGroupsN_snd_nil N 0 2 r l ⟨inv.fired r l - 8, by omega⟩)
                rw [hdrop] at hcut
                obtain ⟨-, hstep⟩ := agentProgramLocal_step_of_cutsN hrf agree hcut hassign
                rw [code, k15TwoRoundLaunchN_prog] at success
                obtain ⟨-, -, k, hnext, hcont⟩ := hstep mem success
                rw [k15TwoRoundLaunchN_next_round2_emit N w segs r l rem cur hrf hvw c.mem _ _ _ hnext]
                simp only [List.map_nil, Next.cursor]
                refine ⟨by omega, ?_, trivial, fun vs _ => ?_⟩
                · simp only [k15TwoEmN, show ¬ (inv.fired r l < 8) by omega, ↓reduceDIte]
                  exact k15RoundEmN_qualify N 1 2 r l ⟨inv.fired r l - 8, by omega⟩
                · by_cases h15 : inv.fired r l = 15
                  · have hrem1 : rem ≤ 1 := by omega
                    simp only [hrem1, ↓reduceIte]; exact ⟨trivial, trivial, h15⟩
                  · have hremGt : ¬ (rem ≤ 1) := by omega
                    simp only [hremGt, ↓reduceIte]; exact ⟨trivial, trivial, by omega, by omega, by omega, hcont vs⟩
            | post r' l' =>
                rcases hpc₀ with ⟨hr', hl', hf16⟩; subst r'; subst l'
                rw [k15TwoRoundLaunchN_next_post]; simp [Next.cursor, hf16]
          · simp only [Function.update_of_ne same]
            have hbg := blockAgree_empty_of_sameLocal (hotherLocal r l same)
            have hpc := inv.pcSync r l
            revert hpc
            cases c.pc (laneAgentN r l) with
            | none => exact id
            | some cur =>
                cases cur with
                | ready st' =>
                    cases st' with
                    | pre _ _ | mid _ _ | post _ _ => exact id
                    | round1 _ _ _ _ _ _ =>
                        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                    | round2 _ _ _ _ _ _ =>
                        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | waiting h' t' cont' =>
                    intro ⟨hlt, hh, ht, hres⟩
                    refine ⟨hlt, hh, ht, fun vs hl => ?_⟩
                    have hr := hres vs hl; revert hr
                    cases cont' vs with
                    | pre _ _ | mid _ _ | post _ _ => exact id
                    | round1 _ _ _ _ _ _ =>
                        exact fun ⟨h1, h2, h3, h4, s₁, m, ag, hc, ha⟩ =>
                          ⟨h1, h2, h3, h4, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                    | round2 _ _ _ _ _ _ =>
                        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
        flag0Val := fun l r => by rw [hflagEq]; exact inv.flag0Val l r
        flag1Val := fun l r => by rw [hflagEq]; exact inv.flag1Val l r
        phase0Val := fun r => by simpa [count_append_segmentN] using inv.phase0Val r
        phase1Val := fun r => by simpa [count_append_segmentN] using inv.phase1Val r
        wait0r1Order := inv.wait0r1Order
        wait1r1Order := inv.wait1r1Order
        ld1r1Order := inv.ld1r1Order
        ld0r2Order := inv.ld0r2Order
        wait0r2Order := inv.wait0r2Order
        wait1r2Order := inv.wait1r2Order
        ld1r2Order := inv.ld1r2Order }⟩
  | @fire a h t cont final values atPC hown hfg =>
      have hstOrig : step (k15TwoRoundLaunchN N w segs) c (.agent a)
          { mem := final.mem, history := final.history, pending := final.pending,
            pc := Function.update c.pc a (some (.ready (cont values))) } :=
        step.fire atPC hown hfg
      obtain ⟨r₀, l₀, rfl⟩ := inv.liveOnly a (by simp [atPC])
      have hpc₀ := inv.pcSync r₀ l₀
      rw [atPC] at hpc₀
      obtain ⟨hfLt, rfl, rfl, hres⟩ := hpc₀
      obtain ⟨rv, rfl, hhist, hfire⟩ := fireGroup_singleton_invN hfg
      have hnotInit : ¬ ∃ tr, (k15TwoEmN N r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩).event = .initiate tr := by
        obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
        have hjl : j < 16 := by omega
        simp only [hj]; interval_cases j <;> simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN]
      obtain ⟨_, hpend, hagree, _⟩ := fireGroup_frame hfg (by
        intro x hx tr heq; simp at hx; subst hx; exact hnotInit ⟨tr, heq⟩)
      have hfired' : ∀ r l : Fin N,
          (if r = r₀ ∧ l = l₀ then inv.fired r l + 1 else inv.fired r l) ≤ 16 := by
        intro r l; split_ifs with h
        · rcases h with ⟨rfl, rfl⟩; omega
        · exact inv.firedLe r l
      let newPos : ∀ r l : Fin N,
          Fin (if r = r₀ ∧ l = l₀ then inv.fired r l + 1 else inv.fired r l) → Nat :=
        fun r l k =>
          if hrl : r = r₀ ∧ l = l₀ then
            if hlt : k.val < inv.fired r l then inv.pos r l ⟨k.val, hlt⟩ else c.history.length
          else inv.pos r l ⟨k.val, by have hk := k.isLt; simp only [hrl, ↓reduceIte] at hk; exact hk⟩
      have hnewPos_old : ∀ r l (k : Nat) (hk : k < inv.fired r l),
          newPos r l ⟨k, by split_ifs <;> omega⟩ = inv.pos r l ⟨k, hk⟩ := by
        intro r l k hk; dsimp only [newPos]
        by_cases hrl : r = r₀ ∧ l = l₀
        · rw [dif_pos hrl, dif_pos hk]
        · rw [dif_neg hrl]
      have hnewPos_last : newPos r₀ l₀ ⟨inv.fired r₀ l₀, by simp⟩ = c.history.length := by
        simp [newPos]
      have hwait0r1New : inv.fired r₀ l₀ = 3 → ∀ u : Fin N, 3 ≤ inv.fired r₀ u := by
        intro hf3 u
        by_cases hex : ∃ v : Fin N, 4 ≤ inv.fired r₀ v
        · obtain ⟨v, hv⟩ := hex; exact (inv.wait0r1Order r₀ v hv u).1
        · push Not at hex
          have hle1 : ∀ v : Fin N, phaseContrib (inv.fired r₀ v) ≤ 1 := fun v =>
            phaseContrib_le_one (by have := hex v; omega)
          have hph := inv.phase0Val r₀
          have hge : 1 * N ≤ ∑ v : Fin N, phaseContrib (inv.fired r₀ v) := by
            have hf' := hfire
            simp only [hf3, k15TwoEmN, k15RoundEmN, k15RoundGroupsN] at hf'
            obtain ⟨-, -, old, hread, hcmp⟩ := fire_wait_memN hf'
            rw [hph, Option.some.injEq] at hread; subst hread
            simpa [Cmp.holds, Nat.one_mul, Nat.mul_one] using hcmp
          have heq1 := eq_of_le_of_sum_ge hle1 hge u
          unfold phaseContrib at heq1; split_ifs at heq1 <;> omega
      have hwait1r1New : inv.fired r₀ l₀ = 7 → ∀ u : Fin N, 7 ≤ inv.fired r₀ u := by
        intro hf7 u
        have hph := inv.phase0Val r₀
        have hge : 2 * N ≤ ∑ v : Fin N, phaseContrib (inv.fired r₀ v) := by
          have hf' := hfire
          simp only [hf7, k15TwoEmN, k15RoundEmN, k15RoundGroupsN] at hf'
          obtain ⟨-, -, old, hread, hcmp⟩ := fire_wait_memN hf'
          rw [hph, Option.some.injEq] at hread; subst hread
          simpa [Cmp.holds, Nat.mul_comm] using hcmp
        have heq2 := eq_of_le_of_sum_ge (fun v => phaseContrib_le_two (inv.fired r₀ v)) hge u
        unfold phaseContrib at heq2; split_ifs at heq2 <;> omega
      have hld1r1New : inv.fired r₀ l₀ = 5 → 5 ≤ inv.fired l₀ r₀ := by
        intro hf5
        have hle12 : inv.fired l₀ r₀ ≤ 12 := by
          by_contra hgt
          have h10 : 10 ≤ inv.fired l₀ r₀ := by omega
          have h9 := (inv.ld0r2Order l₀ r₀ h10).1
          omega
        have hf' := hfire
        simp only [hf5, k15TwoEmN, k15RoundEmN, k15RoundGroupsN] at hf'
        obtain ⟨-, -, old, hread, hcmp⟩ := fire_wait_memN hf'
        have hfl := inv.flag1Val l₀ r₀
        simp only [Machine.count?] at hread
        rw [hfl, Option.some.injEq] at hread
        have h1 : old = 1 := hcmp
        rw [h1] at hread
        split_ifs at hread
        omega
      have hld0r2New : inv.fired r₀ l₀ = 9 → 9 ≤ inv.fired l₀ r₀ := by
        intro hf9
        have hf' := hfire
        simp only [hf9, k15TwoEmN, k15RoundEmN, k15RoundGroupsN] at hf'
        obtain ⟨-, -, old, hread, hcmp⟩ := fire_wait_memN hf'
        have hfl := inv.flag0Val l₀ r₀
        simp only [Machine.count?] at hread
        rw [hfl, Option.some.injEq] at hread
        have h2 : old = 2 := hcmp
        rw [h2] at hread
        (split_ifs at hread <;> try cases hread); omega
      have hwait0r2New : inv.fired r₀ l₀ = 11 → ∀ u : Fin N, 11 ≤ inv.fired r₀ u := by
        intro hf11 u
        by_cases hex : ∃ v : Fin N, 12 ≤ inv.fired r₀ v
        · obtain ⟨v, hv⟩ := hex; exact (inv.wait0r2Order r₀ v hv u).1
        · push Not at hex
          have hle1 : ∀ v : Fin N, phaseContrib2 (inv.fired r₀ v) ≤ 1 := fun v =>
            phaseContrib2_le_one (by have := hex v; omega)
          have hph := inv.phase1Val r₀
          have hge : 1 * N ≤ ∑ v : Fin N, phaseContrib2 (inv.fired r₀ v) := by
            have hf' := hfire
            simp only [hf11, k15TwoEmN, k15RoundEmN, k15RoundGroupsN] at hf'
            obtain ⟨-, -, old, hread, hcmp⟩ := fire_wait_memN hf'
            rw [hph, Option.some.injEq] at hread; subst hread
            simpa [Cmp.holds, Nat.one_mul, Nat.mul_one] using hcmp
          have heq1 := eq_of_le_of_sum_ge hle1 hge u
          unfold phaseContrib2 at heq1; split_ifs at heq1 <;> omega
      have hwait1r2New : inv.fired r₀ l₀ = 15 → ∀ u : Fin N, 15 ≤ inv.fired r₀ u := by
        intro hf15 u
        have hph := inv.phase1Val r₀
        have hge : 2 * N ≤ ∑ v : Fin N, phaseContrib2 (inv.fired r₀ v) := by
          have hf' := hfire
          simp only [hf15, k15TwoEmN, k15RoundEmN, k15RoundGroupsN] at hf'
          obtain ⟨-, -, old, hread, hcmp⟩ := fire_wait_memN hf'
          rw [hph, Option.some.injEq] at hread; subst hread
          simpa [Cmp.holds, Nat.mul_comm] using hcmp
        have heq2 := eq_of_le_of_sum_ge (fun v => phaseContrib2_le_two (inv.fired r₀ v)) hge u
        unfold phaseContrib2 at heq2; split_ifs at heq2 <;> omega
      have hld1r2New : inv.fired r₀ l₀ = 13 → 13 ≤ inv.fired l₀ r₀ := by
        intro hf13
        have hf' := hfire
        simp only [hf13, k15TwoEmN, k15RoundEmN, k15RoundGroupsN] at hf'
        obtain ⟨-, -, old, hread, hcmp⟩ := fire_wait_memN hf'
        have hfl := inv.flag1Val l₀ r₀
        simp only [Machine.count?] at hread
        rw [hfl, Option.some.injEq] at hread
        have h2 : old = 2 := hcmp
        rw [h2] at hread
        (split_ifs at hread <;> try cases hread); omega
      refine ⟨{
        pendingEmpty := hpend.trans inv.pendingEmpty
        liveOnly := fun b hb => by
          by_cases hba : b = laneAgentN r₀ l₀
          · exact ⟨r₀, l₀, hba⟩
          · exact inv.liveOnly b (by simpa [Function.update_of_ne hba] using hb)
        fired := fun r l => if r = r₀ ∧ l = l₀ then inv.fired r l + 1 else inv.fired r l
        firedLe := hfired'
        pos := newPos
        posLt := fun r l k => by
          rw [hhist, List.length_append, List.length_singleton]
          dsimp only [newPos]
          by_cases hrl : r = r₀ ∧ l = l₀
          · rw [dif_pos hrl]
            by_cases hlt : k.val < inv.fired r l
            · rw [dif_pos hlt]; exact Nat.lt_trans (inv.posLt r l ⟨k.val, hlt⟩) (Nat.lt_succ_self _)
            · rw [dif_neg hlt]; exact Nat.lt_succ_self _
          · rw [dif_neg hrl]; exact Nat.lt_trans (inv.posLt r l _) (Nat.lt_succ_self _)
        posMono := fun r l k₁ k₂ hlt => by
          dsimp only [newPos]
          by_cases hrl : r = r₀ ∧ l = l₀
          · rw [dif_pos hrl, dif_pos hrl]
            by_cases h1 : k₁.val < inv.fired r l
            · rw [dif_pos h1]
              by_cases h2 : k₂.val < inv.fired r l
              · rw [dif_pos h2]; exact inv.posMono r l ⟨k₁.val, h1⟩ ⟨k₂.val, h2⟩ hlt
              · rw [dif_neg h2]; exact inv.posLt r l ⟨k₁.val, h1⟩
            · rw [dif_neg h1]
              by_cases h2 : k₂.val < inv.fired r l
              · omega
              · rcases hrl with ⟨rfl, rfl⟩
                have hk1 := k₁.isLt; have hk2 := k₂.isLt
                simp only [and_self, ↓reduceIte] at hk1 hk2; omega
          · rw [dif_neg hrl, dif_neg hrl]; exact inv.posMono r l _ _ hlt
        posIssued := fun r l k => by
          rw [hhist]; dsimp only [newPos]
          by_cases hrl : r = r₀ ∧ l = l₀
          · rw [dif_pos hrl]
            by_cases hlt : k.val < inv.fired r l
            · rw [dif_pos hlt, List.getElem?_append_left (inv.posLt r l ⟨k.val, hlt⟩)]
              exact inv.posIssued r l ⟨k.val, hlt⟩
            · rw [dif_neg hlt]
              rcases hrl with ⟨rfl, rfl⟩
              have hk : k.val = inv.fired r l := by
                have hk' := k.isLt; simp only [and_self, ↓reduceIte] at hk'; omega
              rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero]
              simp only [hk]
          · rw [dif_neg hrl]
            have hk := k.isLt; simp only [hrl, ↓reduceIte] at hk
            rw [List.getElem?_append_left (inv.posLt r l ⟨k.val, hk⟩)]
            exact inv.posIssued r l ⟨k.val, hk⟩
        histClassify := fun idx hlt x hx => by
          rw [hhist] at hlt hx; simp only [List.length_append, List.length_singleton] at hlt
          by_cases hlt0 : idx < c.history.length
          · rw [List.getElem?_append_left hlt0] at hx
            rcases inv.histClassify idx hlt0 x hx with hseg | ⟨r, l, k, hidx, hxEq⟩
            · exact Or.inl hseg
            · right; refine ⟨r, l, ⟨k.val, by split_ifs <;> omega⟩, ?_, hxEq⟩
              rw [hnewPos_old r l k.val k.isLt]; exact hidx
          · have heq : idx = c.history.length := by omega
            subst heq
            rw [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero,
              Option.some.injEq] at hx
            subst hx
            right; exact ⟨r₀, l₀, ⟨inv.fired r₀ l₀, by simp⟩, hnewPos_last.symm, rfl⟩
        preSegOk := fun r l hne => by
          have hneOld : c.pc (laneAgentN r l) ≠ some (.ready (.pre r l)) := by
            by_cases same : laneAgentN r l = laneAgentN r₀ l₀
            · rw [same, atPC]; intro h; cases h
            · simpa [Function.update_of_ne same] using hne
          obtain ⟨idx, hlt, hsat, h0⟩ := inv.preSegOk r l hneOld
          refine ⟨idx, by rw [hhist]; simp; omega,
            SegmentAt.snoc hsat hstOrig (by rw [hhist, List.getElem?_append_left hlt]), fun h0' => ?_⟩
          by_cases hrl : r = r₀ ∧ l = l₀
          · rcases hrl with ⟨rfl, rfl⟩
            by_cases hf0 : inv.fired r l = 0
            · have heq0 : (⟨0, h0'⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                  ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
              rw [heq0, hnewPos_last]; exact hlt
            · rw [hnewPos_old r l 0 (by omega)]; exact h0 (by omega)
          · simp only [hrl, ↓reduceIte] at h0'
            rw [hnewPos_old r l 0 h0']; exact h0 h0'
        midSegOk := fun r l hcond => by
          have hcondOld : 8 ≤ inv.fired r l ∧ c.pc (laneAgentN r l) ≠ some (.ready (.mid r l)) := by
            by_cases same : laneAgentN r l = laneAgentN r₀ l₀
            · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
              rcases hcond with ⟨h8, hne⟩
              simp only [and_self, ↓reduceIte, Function.update_self] at h8 hne
              by_cases hf7 : inv.fired r l = 7
              · have hr := hres [rv] rfl
                cases hc : cont [rv] with
                | pre _ _ => simp only [hc] at hr
                | round1 _ _ _ _ _ _ => simp only [hc] at hr; obtain ⟨_, _, hle6, _⟩ := hr; omega
                | mid r' l' =>
                    simp only [hc] at hr hne
                    obtain ⟨rfl, rfl, _⟩ := hr
                    exact absurd rfl hne
                | round2 _ _ _ _ _ _ => simp only [hc] at hr; obtain ⟨_, _, h8', _⟩ := hr; omega
                | post _ _ => simp only [hc] at hr; obtain ⟨_, _, h15⟩ := hr; omega
              · exact ⟨by omega, by rw [atPC]; intro h; cases h⟩
            · have hne : ¬ (r = r₀ ∧ l = l₀) := fun h => same (by rcases h with ⟨rfl, rfl⟩; rfl)
              simpa [hne, Function.update_of_ne same] using hcond
          obtain ⟨idx, hlt, hsat, h7, h8⟩ := inv.midSegOk r l hcondOld
          refine ⟨idx, by rw [hhist]; simp; omega,
            SegmentAt.snoc hsat hstOrig (by rw [hhist, List.getElem?_append_left hlt]), fun h7' => ?_, fun h8' => ?_⟩
          · rw [hnewPos_old r l 7 (by omega)]; exact h7 (by omega)
          · by_cases hrl : r = r₀ ∧ l = l₀
            · rcases hrl with ⟨rfl, rfl⟩
              by_cases hf8 : inv.fired r l = 8
              · have heq8 : (⟨8, h8'⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                    ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
                rw [heq8, hnewPos_last]; exact hlt
              · rw [hnewPos_old r l 8 (by omega)]; exact h8 (by omega)
            · simp only [hrl, ↓reduceIte] at h8'
              rw [hnewPos_old r l 8 h8']; exact h8 h8'
        postSegOk := fun r l hnone => by
          by_cases same : laneAgentN r l = laneAgentN r₀ l₀
          · rw [same] at hnone; simp at hnone
          · have hnoneOld : c.pc (laneAgentN r l) = none := by
              simpa [Function.update_of_ne same] using hnone
            obtain ⟨idx, hlt, hsat, h15⟩ := inv.postSegOk r l hnoneOld
            have hne : ¬ (r = r₀ ∧ l = l₀) := fun h => same (by rcases h with ⟨rfl, rfl⟩; rfl)
            refine ⟨idx, by rw [hhist]; simp; omega,
              SegmentAt.snoc hsat hstOrig (by rw [hhist, List.getElem?_append_left hlt]), fun h15' => ?_⟩
            simp only [hne, ↓reduceIte] at h15'
            rw [hnewPos_old r l 15 h15']; exact h15 h15'
        pcSync := fun r l => by
          by_cases same : laneAgentN r l = laneAgentN r₀ l₀
          · obtain ⟨rfl, rfl⟩ := laneAgentN_inj same
            simp only [Function.update_self, and_self, ↓reduceIte]
            have hbg := hagree (laneAgentN r l)
            have hr := hres [rv] rfl
            revert hr
            cases cont [rv] with
            | pre _ _ => exact False.elim
            | round1 _ _ _ _ _ _ =>
                intro ⟨h1, h2, h3, h4, s₁, m, ag, hc, ha⟩
                exact ⟨h1, h2, by omega, by omega, h4, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
            | mid _ _ =>
                intro ⟨h1, h2, h7⟩; exact ⟨h1, h2, by omega⟩
            | round2 _ _ _ _ _ _ =>
                intro ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩
                exact ⟨h1, h2, by omega, by omega, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
            | post _ _ =>
                intro ⟨h1, h2, h15⟩; exact ⟨h1, h2, by omega⟩
          · have hne : ¬ (r = r₀ ∧ l = l₀) := fun h => same (by rcases h with ⟨rfl, rfl⟩; rfl)
            simp only [Function.update_of_ne same, hne, ↓reduceIte]
            have hbg := hagree (laneAgentN r l)
            have hpc := inv.pcSync r l
            revert hpc
            cases c.pc (laneAgentN r l) with
            | none => exact id
            | some cur =>
                cases cur with
                | ready st' =>
                    cases st' with
                    | pre _ _ | mid _ _ | post _ _ => exact id
                    | round1 _ _ _ _ _ _ =>
                        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                    | round2 _ _ _ _ _ _ =>
                        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                | waiting h' t' cont' =>
                    intro ⟨hlt, hh, ht, hres'⟩
                    refine ⟨hlt, hh, ht, fun vs hl => ?_⟩
                    have hr := hres' vs hl; revert hr
                    cases cont' vs with
                    | pre _ _ | mid _ _ | post _ _ => exact id
                    | round1 _ _ _ _ _ _ =>
                        exact fun ⟨h1, h2, h3, h4, s₁, m, ag, hc, ha⟩ =>
                          ⟨h1, h2, h3, h4, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
                    | round2 _ _ _ _ _ _ =>
                        exact fun ⟨h1, h2, h3, h4, h5, s₁, m, ag, hc, ha⟩ =>
                          ⟨h1, h2, h3, h4, h5, s₁, m, blockAgree_trans ag hbg, hc, ha⟩
        flag0Val := fun l r => by
          have hfl := inv.flag0Val l r
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have hjl : j < 16 := by omega
          have hf' := hfire; simp only [hj] at hf'
          by_cases hmatch : l = r₀ ∧ r = l₀
          · rcases hmatch with ⟨rfl, rfl⟩
            simp only [and_self, ↓reduceIte]
            interval_cases j
            · have hcell := fire_store_cell_sameN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')
              rw [zero_add, hcell, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hcell := fire_store_cell_otherN (p' := flagAddrN r (0 + l.val))
                (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')
                (by intro heq; obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := l.isLt; omega)
              rw [hcell, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hcell := fire_store_cell_sameN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')
              rw [zero_add, hcell, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hcell := fire_store_cell_otherN (p' := flagAddrN r (0 + l.val))
                (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')
                (by intro heq; obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := l.isLt; omega)
              rw [hcell, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
          · simp only [hmatch, ↓reduceIte]
            interval_cases j
            all_goals first
              | (have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
                 rw [hmem]; exact hfl)
              | (have hmem := (fire_phase_bump_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
                 rw [hmem]; exact hfl)
              | (have hcell := fire_store_cell_otherN (p' := flagAddrN r (0 + l.val))
                  (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')
                  (by intro heq; obtain ⟨hr', hi'⟩ := flagAddrN_inj heq
                      exact hmatch ⟨Fin.ext (by omega : l.val = r₀.val), hr'⟩)
                 rw [hcell, hfl])
        flag1Val := fun l r => by
          have hfl := inv.flag1Val l r
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have hjl : j < 16 := by omega
          have hf' := hfire; simp only [hj] at hf'
          by_cases hmatch : l = r₀ ∧ r = l₀
          · rcases hmatch with ⟨rfl, rfl⟩
            simp only [and_self, ↓reduceIte]
            interval_cases j
            · have hcell := fire_store_cell_otherN (p' := flagAddrN r (N + l.val))
                (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')
                (by intro heq; obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := l.isLt; omega)
              rw [hcell, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hcell := fire_store_cell_sameN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')
              rw [hcell, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hcell := fire_store_cell_otherN (p' := flagAddrN r (N + l.val))
                (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')
                (by intro heq; obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := l.isLt; omega)
              rw [hcell, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hcell := fire_store_cell_sameN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')
              rw [hcell, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_phase_bump_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
              rw [hmem, hfl, hj]; rfl
            · have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
              rw [hmem, hfl, hj]; rfl
          · simp only [hmatch, ↓reduceIte]
            interval_cases j
            all_goals first
              | (have hmem := (fire_wait_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')).1
                 rw [hmem]; exact hfl)
              | (have hmem := (fire_phase_bump_memN (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, phaseCounterN] using hf')).1
                 rw [hmem]; exact hfl)
              | (have hcell := fire_store_cell_otherN (p' := flagAddrN r (N + l.val))
                  (by simpa [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] using hf')
                  (by intro heq; obtain ⟨hr', hi'⟩ := flagAddrN_inj heq
                      exact hmatch ⟨Fin.ext (by omega : l.val = r₀.val), hr'⟩)
                 rw [hcell, hfl])
        phase0Val := fun r => by
          have hph := inv.phase0Val r
          let e0 := k15TwoEmN N r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩
          have hstep := count_append_eventN (l := k15TwoRoundLaunchN N w segs) (s := c.toMachine)
            (a := laneAgentN r₀ l₀) (e := e0) (r := r) (epoch := 0)
          have hcntEq :
              final.count? (k15TwoRoundLaunchN N w segs).initialCount (phaseCounterN r 0) =
              ({ c.toMachine with history := c.history ++ [.issued (laneAgentN r₀ l₀) e0] } : Machine).count?
                (k15TwoRoundLaunchN N w segs).initialCount (phaseCounterN r 0) := by
            simp [Machine.count?, Machine.trace, hhist, e0, phaseCounterN]
          change final.count? (k15TwoRoundLaunchN N w segs).initialCount (phaseCounterN r 0) = _
          rw [hcntEq, hstep, hph]; simp only [Option.map_some, Option.some.injEq]
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have hjl : j < 16 := by omega
          have he0 : e0 = k15TwoEmN N r₀ l₀ ⟨j, hjl⟩ := by
            dsimp only [e0]; congr 1; exact Fin.ext hj
          rw [he0]
          by_cases hrr : r = r₀
          · subst hrr
            have hsumEq : (∑ u : Fin N, phaseContrib (if r = r ∧ u = l₀ then inv.fired r u + 1 else inv.fired r u)) =
                ∑ u : Fin N, if u = l₀ then phaseContrib (inv.fired r u + 1) else phaseContrib (inv.fired r u) := by
              apply Finset.sum_congr rfl; intro u _; by_cases hu : u = l₀ <;> simp [hu]
            rw [hsumEq]
            interval_cases j
            all_goals
              simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?, phaseCounterN, SignalOp.apply]
            all_goals first
              | (apply Finset.sum_congr rfl; intro u _
                 by_cases hu : u = l₀
                 · subst hu; simp [hj, phaseContrib]
                 · simp [hu])
              | (have := sum_update_add (fun u => phaseContrib (inv.fired r u)) l₀ 1
                 rw [← this]; apply Finset.sum_congr rfl; intro u _
                 by_cases hu : u = l₀
                 · subst hu; simp [hj, phaseContrib]
                 · simp [hu])
          · have hsumEq : (∑ u : Fin N, phaseContrib (if r = r₀ ∧ u = l₀ then inv.fired r u + 1 else inv.fired r u)) =
                ∑ u : Fin N, phaseContrib (inv.fired r u) := by
              apply Finset.sum_congr rfl; intro u _; simp [hrr]
            rw [hsumEq]
            have hneC : phaseCounterN r₀ 0 ≠ phaseCounterN r 0 := by
              intro hc; unfold phaseCounterN at hc; injection hc with hcta; injection hcta with hrv
              exact hrr (Fin.ext hrv.symm)
            have hneC1 : phaseCounterN r₀ 1 ≠ phaseCounterN r 0 := by
              intro hc; unfold phaseCounterN at hc; injection hc with _ he; cases he
            interval_cases j <;> simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?, hneC, hneC1]
        phase1Val := fun r => by
          have hph := inv.phase1Val r
          let e0 := k15TwoEmN N r₀ l₀ ⟨inv.fired r₀ l₀, hfLt⟩
          have hstep := count_append_eventN (l := k15TwoRoundLaunchN N w segs) (s := c.toMachine)
            (a := laneAgentN r₀ l₀) (e := e0) (r := r) (epoch := 1)
          have hcntEq :
              final.count? (k15TwoRoundLaunchN N w segs).initialCount (phaseCounterN r 1) =
              ({ c.toMachine with history := c.history ++ [.issued (laneAgentN r₀ l₀) e0] } : Machine).count?
                (k15TwoRoundLaunchN N w segs).initialCount (phaseCounterN r 1) := by
            simp [Machine.count?, Machine.trace, hhist, e0, phaseCounterN]
          change final.count? (k15TwoRoundLaunchN N w segs).initialCount (phaseCounterN r 1) = _
          rw [hcntEq, hstep, hph]; simp only [Option.map_some, Option.some.injEq]
          obtain ⟨j, hj⟩ : ∃ j, inv.fired r₀ l₀ = j := ⟨_, rfl⟩
          have hjl : j < 16 := by omega
          have he0 : e0 = k15TwoEmN N r₀ l₀ ⟨j, hjl⟩ := by
            dsimp only [e0]; congr 1; exact Fin.ext hj
          rw [he0]
          by_cases hrr : r = r₀
          · subst hrr
            have hsumEq : (∑ u : Fin N, phaseContrib2 (if r = r ∧ u = l₀ then inv.fired r u + 1 else inv.fired r u)) =
                ∑ u : Fin N, if u = l₀ then phaseContrib2 (inv.fired r u + 1) else phaseContrib2 (inv.fired r u) := by
              apply Finset.sum_congr rfl; intro u _; by_cases hu : u = l₀ <;> simp [hu]
            rw [hsumEq]
            interval_cases j
            all_goals
              simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?, phaseCounterN, SignalOp.apply]
            all_goals first
              | (apply Finset.sum_congr rfl; intro u _
                 by_cases hu : u = l₀
                 · subst hu; simp [hj, phaseContrib2]
                 · simp [hu])
              | (have := sum_update_add (fun u => phaseContrib2 (inv.fired r u)) l₀ 1
                 rw [← this]; apply Finset.sum_congr rfl; intro u _
                 by_cases hu : u = l₀
                 · subst hu; simp [hj, phaseContrib2]
                 · simp [hu])
          · have hsumEq : (∑ u : Fin N, phaseContrib2 (if r = r₀ ∧ u = l₀ then inv.fired r u + 1 else inv.fired r u)) =
                ∑ u : Fin N, phaseContrib2 (inv.fired r u) := by
              apply Finset.sum_congr rfl; intro u _; simp [hrr]
            rw [hsumEq]
            have hneC0 : phaseCounterN r₀ 0 ≠ phaseCounterN r 1 := by
              intro hc; unfold phaseCounterN at hc; injection hc with _ he; cases he
            have hneC1 : phaseCounterN r₀ 1 ≠ phaseCounterN r 1 := by
              intro hc; unfold phaseCounterN at hc; injection hc with hcta; injection hcta with hrv
              exact hrr (Fin.ext hrv.symm)
            interval_cases j <;> simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?, hneC0, hneC1]
        wait0r1Order := fun r l h4 u => by
          by_cases hrl : r = r₀ ∧ l = l₀
          · rcases hrl with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at h4
            by_cases hf3 : inv.fired r l = 3
            · have h3u := hwait0r1New hf3 u
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old r u 2 (by omega)]
              have heq : (⟨3, by simp; omega⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                  ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
              rw [heq, hnewPos_last]; exact inv.posLt r u ⟨2, by omega⟩
            · obtain ⟨h3u, hlt⟩ := inv.wait0r1Order r l (by omega) u
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old r u 2 (by omega), hnewPos_old r l 3 (by omega)]; exact hlt
          · simp only [hrl, ↓reduceIte] at h4
            obtain ⟨h3u, hlt⟩ := inv.wait0r1Order r l h4 u
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old r u 2 (by omega), hnewPos_old r l 3 (by omega)]; exact hlt
        wait1r1Order := fun r l h8 u => by
          by_cases hrl : r = r₀ ∧ l = l₀
          · rcases hrl with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at h8
            by_cases hf7 : inv.fired r l = 7
            · have h7u := hwait1r1New hf7 u
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old r u 6 (by omega)]
              have heq : (⟨7, by simp; omega⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                  ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
              rw [heq, hnewPos_last]; exact inv.posLt r u ⟨6, by omega⟩
            · obtain ⟨h7u, hlt⟩ := inv.wait1r1Order r l (by omega) u
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old r u 6 (by omega), hnewPos_old r l 7 (by omega)]; exact hlt
          · simp only [hrl, ↓reduceIte] at h8
            obtain ⟨h7u, hlt⟩ := inv.wait1r1Order r l h8 u
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old r u 6 (by omega), hnewPos_old r l 7 (by omega)]; exact hlt
        ld1r1Order := fun r l h6 => by
          by_cases hrl : r = r₀ ∧ l = l₀
          · rcases hrl with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at h6
            by_cases hf5 : inv.fired r l = 5
            · have h5lr := hld1r1New hf5
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old l r 4 (by omega)]
              have heq : (⟨5, by simp; omega⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                  ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
              rw [heq, hnewPos_last]; exact inv.posLt l r ⟨4, by omega⟩
            · obtain ⟨h5lr, hlt⟩ := inv.ld1r1Order r l (by omega)
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old l r 4 (by omega), hnewPos_old r l 5 (by omega)]; exact hlt
          · simp only [hrl, ↓reduceIte] at h6
            obtain ⟨h5lr, hlt⟩ := inv.ld1r1Order r l h6
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old l r 4 (by omega), hnewPos_old r l 5 (by omega)]; exact hlt
        ld0r2Order := fun r l h10 => by
          by_cases hrl : r = r₀ ∧ l = l₀
          · rcases hrl with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at h10
            by_cases hf9 : inv.fired r l = 9
            · have h9lr := hld0r2New hf9
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old l r 8 (by omega)]
              have heq : (⟨9, by simp; omega⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                  ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
              rw [heq, hnewPos_last]; exact inv.posLt l r ⟨8, by omega⟩
            · obtain ⟨h9lr, hlt⟩ := inv.ld0r2Order r l (by omega)
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old l r 8 (by omega), hnewPos_old r l 9 (by omega)]; exact hlt
          · simp only [hrl, ↓reduceIte] at h10
            obtain ⟨h9lr, hlt⟩ := inv.ld0r2Order r l h10
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old l r 8 (by omega), hnewPos_old r l 9 (by omega)]; exact hlt
        wait0r2Order := fun r l h12 u => by
          by_cases hrl : r = r₀ ∧ l = l₀
          · rcases hrl with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at h12
            by_cases hf11 : inv.fired r l = 11
            · have h11u := hwait0r2New hf11 u
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old r u 10 (by omega)]
              have heq : (⟨11, by simp; omega⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                  ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
              rw [heq, hnewPos_last]; exact inv.posLt r u ⟨10, by omega⟩
            · obtain ⟨h11u, hlt⟩ := inv.wait0r2Order r l (by omega) u
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old r u 10 (by omega), hnewPos_old r l 11 (by omega)]; exact hlt
          · simp only [hrl, ↓reduceIte] at h12
            obtain ⟨h11u, hlt⟩ := inv.wait0r2Order r l h12 u
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old r u 10 (by omega), hnewPos_old r l 11 (by omega)]; exact hlt
        wait1r2Order := fun r l h16 u => by
          by_cases hrl : r = r₀ ∧ l = l₀
          · rcases hrl with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at h16
            have hf15 : inv.fired r l = 15 := by omega
            have h15u := hwait1r2New hf15 u
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old r u 14 (by omega)]
            have heq : (⟨15, by simp; omega⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
            rw [heq, hnewPos_last]; exact inv.posLt r u ⟨14, by omega⟩
          · simp only [hrl, ↓reduceIte] at h16
            obtain ⟨h15u, hlt⟩ := inv.wait1r2Order r l h16 u
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old r u 14 (by omega), hnewPos_old r l 15 (by omega)]; exact hlt
        ld1r2Order := fun r l h14 => by
          by_cases hrl : r = r₀ ∧ l = l₀
          · rcases hrl with ⟨rfl, rfl⟩; simp only [and_self, ↓reduceIte] at h14
            by_cases hf13 : inv.fired r l = 13
            · have h13lr := hld1r2New hf13
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old l r 12 (by omega)]
              have heq : (⟨13, by simp; omega⟩ : Fin (if r = r ∧ l = l then inv.fired r l + 1 else inv.fired r l)) =
                  ⟨inv.fired r l, by simp⟩ := Fin.ext (by dsimp; omega)
              rw [heq, hnewPos_last]; exact inv.posLt l r ⟨12, by omega⟩
            · obtain ⟨h13lr, hlt⟩ := inv.ld1r2Order r l (by omega)
              refine ⟨by split_ifs <;> omega, ?_⟩
              rw [hnewPos_old l r 12 (by omega), hnewPos_old r l 13 (by omega)]; exact hlt
          · simp only [hrl, ↓reduceIte] at h14
            obtain ⟨h13lr, hlt⟩ := inv.ld1r2Order r l h14
            refine ⟨by split_ifs <;> omega, ?_⟩
            rw [hnewPos_old l r 12 (by omega), hnewPos_old r l 13 (by omega)]; exact hlt }⟩
  | @deliver _ _ _ _ _ outstanding _ _ _ _ _ =>
      rw [inv.pendingEmpty] at outstanding; simp at outstanding

private theorem k15Run2InvN_run {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    {init : DistState} (hzero : FlagsInitZeroN N init)
    {sched : Schedule} {final : Config (K15TwoRoundStateN N)}
    (hrun : Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched final) :
    Nonempty (K15Run2InvN N w segs init sched final) :=
  run_ind_snoc (fun s c => Nonempty (K15Run2InvN N w segs init s c))
    ⟨k15Run2InvN_initial hzero⟩
    (fun hpre hs hinv => k15Run2InvN_step hpre hinv hs)
    hrun

/-! ## 2. Two-round symbolic-`N` barrier HB theorem (`k15TwoRoundN_barrier_hb_aux`) -/

theorem k15TwoRoundN_barrier_hb_aux (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (init : DistState) (hzero : FlagsInitZeroN N init)
    (sched : Schedule) (final : Config (K15TwoRoundStateN N))
    (hrun : Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched final)
    (hcomp : Complete final) :
    (∀ r : Fin N, ∀ k : Fin (2 * N), (final.mem.cell (flagAddrN r k.val)).readAs .nat = some 2) ∧
    ∃ (prePos midPos postPos : Fin N → Fin N → Nat)
      (pos1 pos2 : Fin N → Fin N → Fin 8 → Nat),
      (∀ r l (k : Fin 8),
        pos1 r l k < final.history.length ∧
        final.history[pos1 r l k]? = some (.issued (laneAgentN r l) (k15RoundEmN N 0 1 r l k)) ∧
        pos2 r l k < final.history.length ∧
        final.history[pos2 r l k]? = some (.issued (laneAgentN r l) (k15RoundEmN N 1 2 r l k))) ∧
      (∀ r l (k₁ k₂ : Fin 8), k₁.val < k₂.val →
        pos1 r l k₁ < pos1 r l k₂ ∧ pos2 r l k₁ < pos2 r l k₂) ∧
      (∀ r l, pos1 r l ⟨7, by omega⟩ < pos2 r l ⟨0, by omega⟩) ∧
      (∀ r l, pos1 l r ⟨4, by omega⟩ < pos1 r l ⟨5, by omega⟩ ∧
        pos1 r l ⟨5, by omega⟩ < pos2 l r ⟨4, by omega⟩ ∧
        pos2 l r ⟨4, by omega⟩ < pos2 r l ⟨5, by omega⟩) ∧
      (∀ r l,
        prePos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.preSeg r l) (prePos r l) ∧
        prePos r l < pos1 r l ⟨0, by omega⟩ ∧
        midPos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.midSeg r l) (midPos r l) ∧
        pos1 r l ⟨7, by omega⟩ < midPos r l ∧ midPos r l < pos2 r l ⟨0, by omega⟩ ∧
        postPos r l < final.history.length ∧
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.postSeg r l) (postPos r l) ∧
        pos2 r l ⟨7, by omega⟩ < postPos r l) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin N, ∀ (p : Addr) (iBefore iAfter : Nat),
        iBefore ≤ pos1 r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁) →
        pos1 r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂) →
        HB (k15TwoRoundLaunchN N w segs) final.history p iBefore iAfter) ∧
      (∀ r₁ t₁ r₂ t₂ : Fin N, ∀ (p : Addr) (iBefore iAfter : Nat),
        iBefore ≤ pos2 r₁ t₁ ⟨2, by omega⟩ →
        (final.history[iBefore]? >>= Occurrence.program?) = some (laneAgentN r₁ t₁) →
        pos2 r₂ t₂ ⟨7, by omega⟩ ≤ iAfter →
        (final.history[iAfter]? >>= Occurrence.program?) = some (laneAgentN r₂ t₂) →
        HB (k15TwoRoundLaunchN N w segs) final.history p iBefore iAfter) := by
  obtain ⟨inv⟩ := k15Run2InvN_run hzero hrun
  have hall16 : ∀ r l : Fin N, inv.fired r l = 16 := by
    intro r l
    have hpc := inv.pcSync r l
    rw [hcomp.1 (laneAgentN r l)] at hpc
    exact hpc
  constructor
  · intro r k
    by_cases hlt : k.val < N
    · have h0 := inv.flag0Val ⟨k.val, hlt⟩ r
      simpa [hall16 ⟨k.val, hlt⟩ r, zero_add] using h0
    · have hlt' : k.val - N < N := by have := k.isLt; omega
      have h1 := inv.flag1Val ⟨k.val - N, hlt'⟩ r
      have heq : N + (k.val - N) = k.val := by omega
      rw [heq] at h1
      simpa [hall16 ⟨k.val - N, hlt'⟩ r] using h1
  · let pos1 : Fin N → Fin N → Fin 8 → Nat :=
      fun r l k => inv.pos r l ⟨k.val, by rw [hall16 r l]; omega⟩
    let pos2 : Fin N → Fin N → Fin 8 → Nat :=
      fun r l k => inv.pos r l ⟨k.val + 8, by rw [hall16 r l]; omega⟩
    have hposIss : ∀ r l (k : Fin 8),
        pos1 r l k < final.history.length ∧
        final.history[pos1 r l k]? = some (.issued (laneAgentN r l) (k15RoundEmN N 0 1 r l k)) ∧
        pos2 r l k < final.history.length ∧
        final.history[pos2 r l k]? = some (.issued (laneAgentN r l) (k15RoundEmN N 1 2 r l k)) := by
      intro r l k
      refine ⟨inv.posLt r l _, ?_, inv.posLt r l _, ?_⟩
      · have h := inv.posIssued r l ⟨k.val, by rw [hall16 r l]; omega⟩
        simpa [k15TwoEmN, k.isLt] using h
      · have h := inv.posIssued r l ⟨k.val + 8, by rw [hall16 r l]; omega⟩
        simpa [k15TwoEmN, show ¬ (k.val + 8 < 8) by omega] using h
    have hposMono : ∀ r l (k₁ k₂ : Fin 8), k₁.val < k₂.val →
        pos1 r l k₁ < pos1 r l k₂ ∧ pos2 r l k₁ < pos2 r l k₂ :=
      fun r l k₁ k₂ hlt => ⟨inv.posMono r l _ _ hlt, inv.posMono r l _ _ (by dsimp; omega)⟩
    have hposCross : ∀ r l, pos1 r l ⟨7, by omega⟩ < pos2 r l ⟨0, by omega⟩ :=
      fun r l => inv.posMono r l _ _ (by dsimp; omega)
    have hpreEx : ∀ r l, ∃ idx < final.history.length,
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.preSeg r l) idx ∧
        idx < pos1 r l ⟨0, by omega⟩ := by
      intro r l
      obtain ⟨idx, hlt, hsat, hlt0⟩ := inv.preSegOk r l (by rw [hcomp.1 (laneAgentN r l)]; intro h; cases h)
      exact ⟨idx, hlt, hsat, hlt0 (by rw [hall16 r l]; omega)⟩
    have hmidEx : ∀ r l, ∃ idx < final.history.length,
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.midSeg r l) idx ∧
        pos1 r l ⟨7, by omega⟩ < idx ∧ idx < pos2 r l ⟨0, by omega⟩ := by
      intro r l
      obtain ⟨idx, hlt, hsat, h7, h8⟩ := inv.midSegOk r l
        ⟨by rw [hall16 r l]; omega, by rw [hcomp.1 (laneAgentN r l)]; intro h; cases h⟩
      exact ⟨idx, hlt, hsat, h7 (by rw [hall16 r l]; omega), h8 (by rw [hall16 r l]; omega)⟩
    have hpostEx : ∀ r l, ∃ idx < final.history.length,
        SegmentAt (k15TwoRoundLaunchN N w segs) init sched final (laneAgentN r l) (segs.postSeg r l) idx ∧
        pos2 r l ⟨7, by omega⟩ < idx := by
      intro r l
      obtain ⟨idx, hlt, hsat, h15⟩ := inv.postSegOk r l (hcomp.1 (laneAgentN r l))
      exact ⟨idx, hlt, hsat, h15 (by rw [hall16 r l]; omega)⟩
    let prePos : Fin N → Fin N → Nat := fun r l => Classical.choose (hpreEx r l)
    let midPos : Fin N → Fin N → Nat := fun r l => Classical.choose (hmidEx r l)
    let postPos : Fin N → Fin N → Nat := fun r l => Classical.choose (hpostEx r l)
    have hnonOver : ∀ r l : Fin N,
        pos1 l r ⟨4, by omega⟩ < pos1 r l ⟨5, by omega⟩ ∧
        pos1 r l ⟨5, by omega⟩ < pos2 l r ⟨4, by omega⟩ ∧
        pos2 l r ⟨4, by omega⟩ < pos2 r l ⟨5, by omega⟩ := by
      intro r l
      have h1 : pos1 l r ⟨4, by omega⟩ < pos1 r l ⟨5, by omega⟩ :=
        (inv.ld1r1Order r l (by rw [hall16 r l]; omega)).2
      have h2a : pos1 r l ⟨5, by omega⟩ < pos2 r l ⟨0, by omega⟩ :=
        inv.posMono r l _ _ (by dsimp; omega)
      have h2b : pos2 r l ⟨0, by omega⟩ < pos2 l r ⟨1, by omega⟩ :=
        (inv.ld0r2Order l r (by rw [hall16 l r]; omega)).2
      have h2c : pos2 l r ⟨1, by omega⟩ < pos2 l r ⟨4, by omega⟩ :=
        inv.posMono l r _ _ (by dsimp; omega)
      have h3 : pos2 l r ⟨4, by omega⟩ < pos2 r l ⟨5, by omega⟩ :=
        (inv.ld1r2Order r l (by rw [hall16 r l]; omega)).2
      exact ⟨h1, by omega, h3⟩
    refine ⟨prePos, midPos, postPos, pos1, pos2, hposIss, hposMono, hposCross, hnonOver,
      fun r l => ?_, ?_, ?_⟩
    · have hpre := Classical.choose_spec (hpreEx r l)
      have hmid := Classical.choose_spec (hmidEx r l)
      have hpost := Classical.choose_spec (hpostEx r l)
      exact ⟨hpre.1, hpre.2.1, hpre.2.2, hmid.1, hmid.2.1, hmid.2.2.1, hmid.2.2.2,
        hpost.1, hpost.2.1, hpost.2.2⟩
    · -- Round 1 universal HB
      intro r₁ t₁ r₂ t₂ p iBefore iAfter hiLe hiProg hjGe hjProg
      refine k15_five_hop_hbN (epoch := 0) (target := 1)
        (fun r => k15TwoRoundLaunchN_roster N w segs r ⟨0, by omega⟩)
        (fun r => by simp [k15TwoRoundLaunchN, Launch.initialCount, phaseCounterN])
        pos1 (fun r l k => (hposIss r l k).1) (fun r l k₁ k₂ hlt => (hposMono r l k₁ k₂ hlt).1)
        (fun r l k => (hposIss r l k).2.1)
        ?honlyBump1 ?hwait0_1 ?hwait1_1 ?hld1_1 ?hnoWrite1_1
        r₁ t₁ r₂ t₂ hiLe hiProg hjGe hjProg
      case honlyBump1 =>
        intro r idx hlt x hx ae hae b hb hc
        rcases inv.histClassify idx hlt x hx with ⟨_, _, _, _, _, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
        · simp [Occurrence.event?] at hae
        · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae; subst hae
          have hkVal : k'.val < 16 := by rw [← hall16 r' l']; exact k'.isLt
          have hkfEq : ∀ kf : Fin 16, k'.val = kf.val →
              b ∈ (k15TwoEmN N r' l' kf).event.bump? →
              ∃ l : Fin N, (idx = pos1 r l ⟨2, by omega⟩ ∨ idx = pos1 r l ⟨6, by omega⟩) ∧
                ((k15TwoEmN N r' l' kf).actor, (k15TwoEmN N r' l' kf).event) =
                  (laneAgentN r l, .bump ⟨phaseCounterN r 0, .add, 1, .atomic .cta .release⟩) := by
            intro kf hkv hb'
            fin_cases kf
            all_goals first
              | (simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?] at hb'; done)
              | (simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?] at hb'; subst hb'
                 unfold phaseCounterN at hc; injection hc with _ hne; cases hne; done)
              | (simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?] at hb'; subst hb'
                 have hrr : r' = r := by
                   unfold phaseCounterN at hc; injection hc with hcta; injection hcta with hrv; exact Fin.ext hrv
                 subst hrr
                 refine ⟨l', ?_, by simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN]⟩
                 first
                 | (left; have heqk : k' = ⟨2, by rw [hall16 r' l']; omega⟩ := Fin.ext (by dsimp at hkv ⊢; exact hkv); rw [heqk] at hidx; exact hidx)
                 | (right; have heqk : k' = ⟨6, by rw [hall16 r' l']; omega⟩ := Fin.ext (by dsimp at hkv ⊢; exact hkv); rw [heqk] at hidx; exact hidx))
          exact hkfEq ⟨k'.val, hkVal⟩ rfl hb
      case hwait0_1 => intro r l t; exact (inv.wait0r1Order r l (by rw [hall16 r l]; omega) t).2
      case hwait1_1 => intro r l t; exact (inv.wait1r1Order r l (by rw [hall16 r l]; omega) t).2
      case hld1_1 => intro r l; exact (hnonOver r l).1
      case hnoWrite1_1 =>
        intro ra rb m x hlo hhi hm
        have hmLt : m < final.history.length := (List.getElem?_eq_some_iff.mp hm).1
        rcases inv.histClassify m hmLt x hm with ⟨_, _, _, _, hnf, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
        · exact segment_extendsReleaseN (hnf rb (N + ra.val))
        · by_cases hk8 : k'.val < 8
          · simp only [k15TwoEmN, hk8, ↓reduceDIte]
            apply k15EmN_extendsRelease
            · intro _ heq; obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := r'.isLt; omega
            · intro hk4 heq
              obtain ⟨hlEq, hiEq⟩ := flagAddrN_inj heq
              have hrEq : ra = r' := Fin.ext (by omega)
              subst hrEq; subst hlEq
              have hkf : k' = ⟨4, by rw [hall16 ra l']; omega⟩ := Fin.ext hk4
              rw [hkf] at hidx; exact absurd hidx (Nat.ne_of_gt hlo)
          · simp only [k15TwoEmN, hk8, ↓reduceDIte]
            apply k15EmN_extendsRelease
            · intro _ heq; obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := r'.isLt; omega
            · intro hk4 heq
              obtain ⟨hlEq, hiEq⟩ := flagAddrN_inj heq
              have hrEq : ra = r' := Fin.ext (by omega)
              subst hrEq; subst hlEq
              have hkf : k' = ⟨12, by rw [hall16 ra l']; omega⟩ := Fin.ext (by dsimp at hk4 ⊢; omega)
              rw [hkf] at hidx
              have hno := (hnonOver l' ra).2.1
              have hposEq : inv.pos ra l' ⟨12, by rw [hall16 ra l']; omega⟩ = pos2 ra l' ⟨4, by omega⟩ := rfl
              rw [hposEq] at hidx
              omega
    · -- Round 2 universal HB
      intro r₁ t₁ r₂ t₂ p iBefore iAfter hiLe hiProg hjGe hjProg
      refine k15_five_hop_hbN (epoch := 1) (target := 2)
        (fun r => k15TwoRoundLaunchN_roster N w segs r ⟨1, by omega⟩)
        (fun r => by simp [k15TwoRoundLaunchN, Launch.initialCount, phaseCounterN])
        pos2 (fun r l k => (hposIss r l k).2.2.1) (fun r l k₁ k₂ hlt => (hposMono r l k₁ k₂ hlt).2)
        (fun r l k => (hposIss r l k).2.2.2)
        ?honlyBump2 ?hwait0_2 ?hwait1_2 ?hld1_2 ?hnoWrite1_2
        r₁ t₁ r₂ t₂ hiLe hiProg hjGe hjProg
      case honlyBump2 =>
        intro r idx hlt x hx ae hae b hb hc
        rcases inv.histClassify idx hlt x hx with ⟨_, _, _, _, _, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
        · simp [Occurrence.event?] at hae
        · simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae; subst hae
          have hkVal : k'.val < 16 := by rw [← hall16 r' l']; exact k'.isLt
          have hkfEq : ∀ kf : Fin 16, k'.val = kf.val →
              b ∈ (k15TwoEmN N r' l' kf).event.bump? →
              ∃ l : Fin N, (idx = pos2 r l ⟨2, by omega⟩ ∨ idx = pos2 r l ⟨6, by omega⟩) ∧
                ((k15TwoEmN N r' l' kf).actor, (k15TwoEmN N r' l' kf).event) =
                  (laneAgentN r l, .bump ⟨phaseCounterN r 1, .add, 1, .atomic .cta .release⟩) := by
            intro kf hkv hb'
            fin_cases kf
            all_goals first
              | (simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?] at hb'; done)
              | (simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?] at hb'; subst hb'
                 unfold phaseCounterN at hc; injection hc with _ hne; cases hne; done)
              | (simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.bump?] at hb'; subst hb'
                 have hrr : r' = r := by
                   unfold phaseCounterN at hc; injection hc with hcta; injection hcta with hrv; exact Fin.ext hrv
                 subst hrr
                 refine ⟨l', ?_, by simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN]⟩
                 first
                 | (left; have heqk : k' = ⟨10, by rw [hall16 r' l']; omega⟩ := Fin.ext (by dsimp at hkv ⊢; exact hkv); rw [heqk] at hidx; exact hidx)
                 | (right; have heqk : k' = ⟨14, by rw [hall16 r' l']; omega⟩ := Fin.ext (by dsimp at hkv ⊢; exact hkv); rw [heqk] at hidx; exact hidx))
          exact hkfEq ⟨k'.val, hkVal⟩ rfl hb
      case hwait0_2 => intro r l t; exact (inv.wait0r2Order r l (by rw [hall16 r l]; omega) t).2
      case hwait1_2 => intro r l t; exact (inv.wait1r2Order r l (by rw [hall16 r l]) t).2
      case hld1_2 => intro r l; exact (hnonOver r l).2.2
      case hnoWrite1_2 =>
        intro ra rb m x hlo hhi hm
        have hmLt : m < final.history.length := (List.getElem?_eq_some_iff.mp hm).1
        rcases inv.histClassify m hmLt x hm with ⟨_, _, _, _, hnf, rfl⟩ | ⟨r', l', k', hidx, rfl⟩
        · exact segment_extendsReleaseN (hnf rb (N + ra.val))
        · by_cases hk8 : k'.val < 8
          · simp only [k15TwoEmN, hk8, ↓reduceDIte]
            apply k15EmN_extendsRelease
            · intro _ heq; obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := r'.isLt; omega
            · intro hk4 heq
              obtain ⟨hlEq, hiEq⟩ := flagAddrN_inj heq
              have hrEq : ra = r' := Fin.ext (by omega)
              subst hrEq; subst hlEq
              have hkf : k' = ⟨4, by rw [hall16 ra l']; omega⟩ := Fin.ext hk4
              rw [hkf] at hidx
              have hlt412 : pos1 ra l' ⟨4, by omega⟩ < pos2 ra l' ⟨4, by omega⟩ :=
                inv.posMono ra l' _ _ (by dsimp; omega)
              dsimp only [pos1, pos2] at hlt412 hlo ⊢
              omega
          · simp only [k15TwoEmN, hk8, ↓reduceDIte]
            apply k15EmN_extendsRelease
            · intro _ heq; obtain ⟨_, hi⟩ := flagAddrN_inj heq; have := r'.isLt; omega
            · intro hk4 heq
              obtain ⟨hlEq, hiEq⟩ := flagAddrN_inj heq
              have hrEq : ra = r' := Fin.ext (by omega)
              subst hrEq; subst hlEq
              have hkf : k' = ⟨12, by rw [hall16 ra l']; omega⟩ := Fin.ext (by dsimp at hk4 ⊢; omega)
              rw [hkf] at hidx; exact absurd hidx (Nat.ne_of_gt hlo)

/-! ## 3. Symbolic-`N` two-round completion theorem (`k15TwoRoundLaunchN_completes_aux`) -/

private theorem k15Run2InvN_fired_eq {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    {init : DistState} {sched : Schedule} {c : Config (K15TwoRoundStateN N)}
    (inv : K15Run2InvN N w segs init sched c) (r l : Fin N) :
    inv.fired r l = issuedCountN (laneAgentN r l) c.history := by
  symm
  refine issuedCountN_eq_of_pos (inv.posLt r l) (inv.posMono r l)
    (fun k => ⟨_, inv.posIssued r l k⟩) ?_
  intro idx hlt e hx
  rcases inv.histClassify idx hlt _ hx with ⟨_, _, _, _, _, h⟩ | ⟨r', l', k', hidx, h⟩
  · cases h
  · injection h with ha
    obtain ⟨rfl, rfl⟩ := laneAgentN_inj ha.symm
    exact ⟨k', hidx⟩

private theorem k15Run2InvN_not_inFlight {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    {init : DistState} {sched : Schedule} {c : Config (K15TwoRoundStateN N)}
    (inv : K15Run2InvN N w segs init sched c) (p : Addr) : ¬ InFlight c.trace p := by
  apply not_inFlight_of_no_initN
  intro x hx t heq
  change x ∈ c.toMachine.trace at hx
  simp only [Machine.trace, List.mem_filterMap] at hx
  obtain ⟨occ, hocc, hsome⟩ := hx
  obtain ⟨i, hi, heqi⟩ := List.mem_iff_getElem.mp hocc
  have hget : c.history[i]? = some occ := by rw [List.getElem?_eq_getElem hi, heqi]
  rcases inv.histClassify i hi occ hget with ⟨_, _, _, _, _, rfl⟩ | ⟨r', l', k', _, rfl⟩
  · simp [Occurrence.event?] at hsome
  · simp only [Occurrence.event?, Option.some.injEq] at hsome; subst hsome
    obtain ⟨j, hj⟩ : ∃ j, k'.val = j := ⟨_, rfl⟩
    have hjl : j < 16 := by have := inv.firedLe r' l'; have := k'.isLt; omega
    simp only [hj] at heq
    interval_cases j <;> simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN] at heq

private theorem k15Run2N_seg_step {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    (htot : segs.Total) {init : DistState} {sched : Schedule} {c : Config (K15TwoRoundStateN N)}
    (hpreRun : Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched c)
    (inv : K15Run2InvN N w segs init sched c) (r l : Fin N) {st : K15TwoRoundStateN N}
    (atPC : c.pc (laneAgentN r l) = some (.ready st)) :
    ∃ d, step (k15TwoRoundLaunchN N w segs) c (.agent (laneAgentN r l)) d ∧
      Nonempty (K15Run2InvN N w segs init (sched ++ [.agent (laneAgentN r l)]) d) ∧
      (∀ a, a ≠ laneAgentN r l → d.pc a = c.pc a) ∧
      (inv.fired r l < 16 → ∃ h t cont, d.pc (laneAgentN r l) = some (.waiting h t cont)) ∧
      (inv.fired r l = 16 → d.pc (laneAgentN r l) = none) ∧
      (∀ (r' l' : Fin N), issuedCountN (laneAgentN r' l') d.history = issuedCountN (laneAgentN r' l') c.history) := by
  have hpc := inv.pcSync r l
  rw [atPC] at hpc
  let seg := ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).segment st
  have hsegEx : seg.agent = laneAgentN r l ∧
      (∀ p ∈ seg.reads c.mem ∪ seg.writes c.mem,
        AccessibleAt (k15TwoRoundLaunchN N w segs).symm (laneAgentN r l) p) ∧
      ∃ mem, seg.run c.mem = some mem := by
    dsimp only [seg]
    rw [k15TwoRoundLaunchN_prog]
    cases st with
    | pre r' l' =>
        rcases hpc with ⟨hr', hl', _⟩
        subst r'; subst l'
        refine ⟨segs.preAgent r l, fun p hp => htot.preAcc r l c.mem p hp, ?_⟩
        obtain ⟨σ₁, h1⟩ := htot.preRun r l c.mem
        have hcuts := (k15CutsN_any_state N r l (Or.inl rfl) (σ₁.view (laneAgentN r l))).1
        unfold cuts at hcuts
        obtain ⟨prep, hprep, _⟩ := Option.bind_eq_some_iff.mp hcuts
        have hrf : (k15Body "flag" r.val r.val N 1).start.ReadFree :=
          Body.start_readFree (k15BodyN_readFree r.val N 1)
        have hpl : prepareLocal (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N 1).start σ₁ =
            some prep := hprep
        have hent : enterDist (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N 1).start σ₁ =
            some σ₁ := by simp [enterDist, hrf.1]
        have hruns := Cursor.prepare_code_runs hprep (by
          unfold Cursor.prepare at hprep
          obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
          obtain ⟨entered, henter, _⟩ := Option.bind_eq_some_iff.mp hprep
          have : entered = σ₁.view (laneAgentN r l) := by
            unfold Cursor.enter at henter
            obtain ⟨_, _, he⟩ := Option.bind_eq_some_iff.mp henter
            simp [Body.start] at he; exact he.symm
          rwa [this] at henter)
        refine ⟨σ₁.setView (laneAgentN r l) prep.evaluated.state, ?_⟩
        simp only [seqCallerAndEntryN, h1, Option.bind_some, agentProgramLocal]
        rw [hpl, hent]
        simp [Segment.ofStmts, k15LaneArgsN, hruns]
    | round1 r' l' _ cur hrf _ =>
        rcases hpc with ⟨hr', hl', _, _, _, s₀, n, agree, hcut, _⟩
        subst r'; subst l'
        have hprepEx : ∃ prep, cur.prepare (k15LaneArgsN N r l) s₀ = some prep := by
          cases n with
          | zero => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
          | succ n' => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
        obtain ⟨prep, hprep⟩ := hprepEx
        obtain ⟨prep', hprep', _, _, _, enter⟩ :=
          prepare_agree (k15LaneArgsN_byteRangeRespects N r l) hrf agree hprep
        have hpl : prepareLocal (k15LaneArgsN N r l) cur c.mem = some prep' := hprep'
        have hent : enterDist (k15LaneArgsN N r l) cur c.mem = some c.mem := by simp [enterDist, hrf.1]
        have hruns := Cursor.prepare_code_runs hprep' enter
        refine ⟨rfl, fun p hp => ?_, c.mem.setView (laneAgentN r l) prep'.evaluated.state, ?_⟩
        · dsimp only [agentProgramLocal] at hp; rw [hpl, hent] at hp
          exact accessibleAt_ofStmtsN r l _ c.mem p hp
        · dsimp only [agentProgramLocal]; rw [hpl, hent]
          simp [Segment.ofStmts, k15LaneArgsN, hruns]
    | mid r' l' =>
        rcases hpc with ⟨hr', hl', _⟩
        subst r'; subst l'
        refine ⟨segs.midAgent r l, fun p hp => htot.midAcc r l c.mem p hp, ?_⟩
        obtain ⟨σ₁, h1⟩ := htot.midRun r l c.mem
        have hcuts := (k15CutsN_any_state N r l (Or.inr rfl) (σ₁.view (laneAgentN r l))).1
        unfold cuts at hcuts
        obtain ⟨prep, hprep, _⟩ := Option.bind_eq_some_iff.mp hcuts
        have hrf : (k15Body "flag" r.val r.val N 2).start.ReadFree :=
          Body.start_readFree (k15BodyN_readFree r.val N 2)
        have hpl : prepareLocal (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N 2).start σ₁ =
            some prep := hprep
        have hent : enterDist (k15LaneArgsN N r l) (k15Body "flag" r.val r.val N 2).start σ₁ =
            some σ₁ := by simp [enterDist, hrf.1]
        have hruns := Cursor.prepare_code_runs hprep (by
          unfold Cursor.prepare at hprep
          obtain ⟨_, _, hprep⟩ := Option.bind_eq_some_iff.mp hprep
          obtain ⟨entered, henter, _⟩ := Option.bind_eq_some_iff.mp hprep
          have : entered = σ₁.view (laneAgentN r l) := by
            unfold Cursor.enter at henter
            obtain ⟨_, _, he⟩ := Option.bind_eq_some_iff.mp henter
            simp [Body.start] at he; exact he.symm
          rwa [this] at henter)
        refine ⟨σ₁.setView (laneAgentN r l) prep.evaluated.state, ?_⟩
        simp only [seqCallerAndEntryN, h1, Option.bind_some, agentProgramLocal]
        rw [hpl, hent]
        simp [Segment.ofStmts, k15LaneArgsN, hruns]
    | round2 r' l' _ cur hrf _ =>
        rcases hpc with ⟨hr', hl', _, _, _, s₀, n, agree, hcut, _⟩
        subst r'; subst l'
        have hprepEx : ∃ prep, cur.prepare (k15LaneArgsN N r l) s₀ = some prep := by
          cases n with
          | zero => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
          | succ n' => unfold cuts at hcut; obtain ⟨p, hp, _⟩ := Option.bind_eq_some_iff.mp hcut; exact ⟨p, hp⟩
        obtain ⟨prep, hprep⟩ := hprepEx
        obtain ⟨prep', hprep', _, _, _, enter⟩ :=
          prepare_agree (k15LaneArgsN_byteRangeRespects N r l) hrf agree hprep
        have hpl : prepareLocal (k15LaneArgsN N r l) cur c.mem = some prep' := hprep'
        have hent : enterDist (k15LaneArgsN N r l) cur c.mem = some c.mem := by simp [enterDist, hrf.1]
        have hruns := Cursor.prepare_code_runs hprep' enter
        refine ⟨rfl, fun p hp => ?_, c.mem.setView (laneAgentN r l) prep'.evaluated.state, ?_⟩
        · dsimp only [agentProgramLocal] at hp; rw [hpl, hent] at hp
          exact accessibleAt_ofStmtsN r l _ c.mem p hp
        · dsimp only [agentProgramLocal]; rw [hpl, hent]
          simp [Segment.ofStmts, k15LaneArgsN, hruns]
    | post r' l' =>
        rcases hpc with ⟨hr', hl', _⟩
        subst r'; subst l'
        exact ⟨segs.postAgent r l, fun p hp => htot.postAcc r l c.mem p hp, htot.postRun r l c.mem⟩
  obtain ⟨hagent, hacc, mem, hrun⟩ := hsegEx
  have hst : step (k15TwoRoundLaunchN N w segs) c (.agent (laneAgentN r l)) _ :=
    step.segment atPC rfl hagent (fun p hp =>
      ⟨hacc p hp, k15Run2InvN_not_inFlight inv p⟩) hrun
  obtain ⟨inv'⟩ := k15Run2InvN_step hpreRun ⟨inv⟩ hst
  refine ⟨_, hst, ⟨inv'⟩, fun a hne => Function.update_of_ne hne _ _, ?_, ?_,
    fun r' l' => issuedCountN_append_segment _ _ _ _ _⟩
  · intro hlt
    have hpc' := inv'.pcSync r l
    have hfeq : inv'.fired r l = inv.fired r l := by
      rw [k15Run2InvN_fired_eq inv', k15Run2InvN_fired_eq inv]; exact issuedCountN_append_segment _ _ _ _ _
    cases hcur : (((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next st c.mem).cursor with
    | none => simp only [Function.update_self, hcur] at hpc'; omega
    | some cur =>
        cases cur with
        | ready _ =>
            cases hnx : ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next st c.mem <;>
              simp [hnx, Next.cursor] at hcur
        | waiting h t cont => exact ⟨h, t, cont, by simp⟩
  · intro h16
    have hpc' := inv'.pcSync r l
    have hfeq : inv'.fired r l = 16 := by
      rw [k15Run2InvN_fired_eq inv', issuedCountN_append_segment, ← k15Run2InvN_fired_eq inv, h16]
    cases hcur : (((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next st c.mem).cursor with
    | none => simp
    | some cur =>
        cases cur with
        | ready _ =>
            cases hnx : ((k15TwoRoundLaunchN N w segs).program (laneAgentN r l)).next st c.mem <;>
              simp [hnx, Next.cursor] at hcur
        | waiting h t cont =>
            simp only [Function.update_self, hcur, hfeq] at hpc'
            obtain ⟨hlt, _⟩ := hpc'; omega

private theorem k15Run2N_fire_step {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    {init : DistState} {sched : Schedule} {c : Config (K15TwoRoundStateN N)}
    (hpreRun : Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched c)
    (inv : K15Run2InvN N w segs init sched c) (r l : Fin N)
    {h : Emission} {t : List Emission} {cont : List (Option MemCell) → K15TwoRoundStateN N}
    (atPC : c.pc (laneAgentN r l) = some (.waiting h t cont))
    (hbound : ∀ r' l' : Fin N, inv.fired r l ≤ inv.fired r' l' ∧ inv.fired r' l' ≤ inv.fired r l + 1) :
    ∃ d, step (k15TwoRoundLaunchN N w segs) c (.agent (laneAgentN r l)) d ∧
      Nonempty (K15Run2InvN N w segs init (sched ++ [.agent (laneAgentN r l)]) d) ∧
      (∀ a, a ≠ laneAgentN r l → d.pc a = c.pc a) ∧
      (∃ st', d.pc (laneAgentN r l) = some (.ready st')) ∧
      (∀ (r' l' : Fin N), issuedCountN (laneAgentN r' l') d.history =
        issuedCountN (laneAgentN r' l') c.history + if r = r' ∧ l = l' then 1 else 0) := by
  have hpc := inv.pcSync r l
  rw [atPC] at hpc
  obtain ⟨hfLt, rfl, rfl, _⟩ := hpc
  have hacc : (k15TwoEmN N r l ⟨inv.fired r l, hfLt⟩).event.AccessibleBy
      (k15TwoRoundLaunchN N w segs).symm (laneAgentN r l) := by
    intro kind p mode hmem
    obtain ⟨j, hj⟩ : ∃ j, inv.fired r l = j := ⟨_, rfl⟩
    have hjl : j < 16 := by omega
    simp only [hj] at hmem
    interval_cases j <;> simp [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, Event.accesses, Bump.accesses] at hmem
    all_goals (rcases hmem with ⟨_, hp, _⟩ <;> (rw [hp]; exact ⟨trivial, Or.inr rfl⟩))
  have hfireEx : ∃ mem pend rv, Fire (k15TwoRoundLaunchN N w segs) c.toMachine
      (k15TwoEmN N r l ⟨inv.fired r l, hfLt⟩) mem pend rv := by
    obtain ⟨j, hj⟩ : ∃ j, inv.fired r l = j := ⟨_, rfl⟩
    have hjl : j < 16 := by omega
    have he : k15TwoEmN N r l ⟨inv.fired r l, hfLt⟩ = k15TwoEmN N r l ⟨j, hjl⟩ := by
      congr 1; exact Fin.ext hj
    rw [he]
    have hbl := hbound l r
    simp only [hj] at hbl
    interval_cases j
    all_goals simp only [k15TwoEmN, k15RoundEmN, k15RoundGroupsN, List.cons_append, List.nil_append,
      List.getElem_cons_zero, List.getElem_cons_succ]
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := inv.flag0Val l r
      have h1 : (if inv.fired l r = 0 then 0 else if inv.fired l r ≤ 8 then 1 else 2) = 1 := by
        split_ifs <;> omega
      rw [h1] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddrN r (0 + l.val))) .eq 1 (.atomic .sys .acquire) 1
        (by simpa [Machine.count?] using hfl) rfl⟩
    · exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => inv.phase0Val r)⟩
    · have hph := inv.phase0Val r
      have hgeN : N * 1 ≤ ∑ u : Fin N, phaseContrib (inv.fired r u) := by
        calc N * 1 = ∑ _u : Fin N, 1 := by simp
          _ ≤ ∑ u : Fin N, phaseContrib (inv.fired r u) := by
              apply Finset.sum_le_sum; intro u _
              have hu := (hbound r u).1; rw [hj] at hu
              unfold phaseContrib; split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounterN r 0) .ge (N * 1) (.atomic .cta .acquire) _ hph hgeN⟩
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := inv.flag1Val l r
      have h1 : (if inv.fired l r ≤ 4 then 0 else if inv.fired l r ≤ 12 then 1 else 2) = 1 := by
        split_ifs <;> omega
      rw [h1] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddrN r (N + l.val))) .eq 1 (.atomic .sys .acquire) 1
        (by simpa [Machine.count?] using hfl) rfl⟩
    · exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => inv.phase0Val r)⟩
    · have hph := inv.phase0Val r
      have hge2N : N * 2 ≤ ∑ u : Fin N, phaseContrib (inv.fired r u) := by
        calc N * 2 = ∑ _u : Fin N, 2 := by simp
          _ ≤ ∑ u : Fin N, phaseContrib (inv.fired r u) := by
              apply Finset.sum_le_sum; intro u _
              have hu := (hbound r u).1; rw [hj] at hu
              unfold phaseContrib; split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounterN r 0) .ge (N * 2) (.atomic .cta .acquire) _ hph hge2N⟩
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := inv.flag0Val l r
      have h2 : (if inv.fired l r = 0 then 0 else if inv.fired l r ≤ 8 then 1 else 2) = 2 := by
        split_ifs <;> omega
      rw [h2] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddrN r (0 + l.val))) .eq 2 (.atomic .sys .acquire) 2
        (by simpa [Machine.count?] using hfl) rfl⟩
    · exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => inv.phase1Val r)⟩
    · have hph := inv.phase1Val r
      have hgeN : N * 1 ≤ ∑ u : Fin N, phaseContrib2 (inv.fired r u) := by
        calc N * 1 = ∑ _u : Fin N, 1 := by simp
          _ ≤ ∑ u : Fin N, phaseContrib2 (inv.fired r u) := by
              apply Finset.sum_le_sum; intro u _
              have hu := (hbound r u).1; rw [hj] at hu
              unfold phaseContrib2; split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounterN r 1) .ge (N * 1) (.atomic .cta .acquire) _ hph hgeN⟩
    · exact ⟨_, _, _, Fire.store _ _ _ _⟩
    · have hfl := inv.flag1Val l r
      have h2 : (if inv.fired l r ≤ 4 then 0 else if inv.fired l r ≤ 12 then 1 else 2) = 2 := by
        split_ifs <;> omega
      rw [h2] at hfl
      exact ⟨_, _, _, Fire.wait _ (.word (flagAddrN r (N + l.val))) .eq 2 (.atomic .sys .acquire) 2
        (by simpa [Machine.count?] using hfl) rfl⟩
    · exact ⟨_, _, _, Fire.bump _ _ _ (fun _ => inv.phase1Val r)⟩
    · have hph := inv.phase1Val r
      have hge2N : N * 2 ≤ ∑ u : Fin N, phaseContrib2 (inv.fired r u) := by
        calc N * 2 = ∑ _u : Fin N, 2 := by simp
          _ ≤ ∑ u : Fin N, phaseContrib2 (inv.fired r u) := by
              apply Finset.sum_le_sum; intro u _
              have hu := (hbound r u).1; rw [hj] at hu
              unfold phaseContrib2; split_ifs <;> omega
      exact ⟨_, _, _, Fire.wait _ (phaseCounterN r 1) .ge (N * 2) (.atomic .cta .acquire) _ hph hge2N⟩
  obtain ⟨mem, pend, rv, hfire⟩ := hfireEx
  have hact := k15TwoEmN_actor N r l ⟨inv.fired r l, hfLt⟩
  have hfg : FireGroup (k15TwoRoundLaunchN N w segs) (laneAgentN r l) c.toMachine
      [k15TwoEmN N r l ⟨inv.fired r l, hfLt⟩]
      ⟨mem, c.history ++ [.issued (laneAgentN r l) (k15TwoEmN N r l ⟨inv.fired r l, hfLt⟩)], pend⟩ [rv] :=
    FireGroup.cons (by rw [hact]; exact hacc)
      (fun _ p _ _ => k15Run2InvN_not_inFlight inv p)
      (not_pendingFence_of_emptyN inv.pendingEmpty) hfire (FireGroup.nil _)
  have hst : step (k15TwoRoundLaunchN N w segs) c (.agent (laneAgentN r l)) _ :=
    step.fire atPC (by intro x hx; simp at hx; subst hx; rw [hact]; simp [Agent.within]) hfg
  obtain ⟨inv'⟩ := k15Run2InvN_step hpreRun ⟨inv⟩ hst
  refine ⟨_, hst, ⟨inv'⟩, fun a hne => Function.update_of_ne hne _ _,
    ⟨cont [rv], Function.update_self _ _ _⟩, fun r' l' => ?_⟩
  rw [issuedCountN_append_issued]
  by_cases hrl : r = r' ∧ l = l'
  · rcases hrl with ⟨rfl, rfl⟩; simp
  · have hne : laneAgentN r l ≠ laneAgentN r' l' := fun h => hrl (laneAgentN_inj h)
    simp [hne, hrl]

private theorem k15Run2N_wave_list {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    (htot : segs.Total) {init : DistState} (k : Nat) (hk : k < 16)
    (todo : List (Fin N × Fin N)) (hnd : todo.Nodup)
    (sched0 : Schedule) (c : Config (K15TwoRoundStateN N))
    (hpreRun : Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched0 c)
    (inv : K15Run2InvN N w segs init sched0 c)
    (hready : ∀ r l : Fin N, ∃ st, c.pc (laneAgentN r l) = some (.ready st))
    (hcnt : ∀ r l : Fin N, issuedCountN (laneAgentN r l) c.history =
      if (r, l) ∈ todo then k else k + 1) :
    ∃ sched1 d, Run (k15TwoRoundLaunchN N w segs)
        ((k15TwoRoundLaunchN N w segs).initial init) sched1 d ∧
      Nonempty (K15Run2InvN N w segs init sched1 d) ∧
      (∀ r l : Fin N, ∃ st, d.pc (laneAgentN r l) = some (.ready st)) ∧
      (∀ r l : Fin N, issuedCountN (laneAgentN r l) d.history = k + 1) := by
  induction todo generalizing sched0 c with
  | nil =>
      exact ⟨sched0, c, hpreRun, ⟨inv⟩, hready, fun r l => by simpa using hcnt r l⟩
  | cons hd tl ih =>
      obtain ⟨r, l⟩ := hd
      obtain ⟨hnotIn, hnd'⟩ := List.nodup_cons.mp hnd
      obtain ⟨st, hpc⟩ := hready r l
      have hfr : inv.fired r l = k := by
        rw [k15Run2InvN_fired_eq inv r l, hcnt r l]; simp
      obtain ⟨c₁, hs1, ⟨inv₁⟩, hpc1Other, hwait1, -, hcnt1⟩ :=
        k15Run2N_seg_step htot hpreRun inv r l hpc
      have hrun1 := run_snoc hpreRun hs1
      obtain ⟨h, t, cont, hpc1⟩ := hwait1 (by omega)
      have hfr1 : ∀ r' l' : Fin N, inv₁.fired r' l' =
          if (r', l') ∈ (r, l) :: tl then k else k + 1 := fun r' l' => by
        rw [k15Run2InvN_fired_eq inv₁ r' l', hcnt1 r' l', hcnt r' l']
      obtain ⟨c₂, hs2, ⟨inv₂⟩, hpc2Other, ⟨st2, hpc2⟩, hcnt2⟩ :=
        k15Run2N_fire_step hrun1 inv₁ r l hpc1 (fun r' l' => by
          rw [hfr1 r l, hfr1 r' l']; simp; split_ifs <;> omega)
      have hrun2 := run_snoc hrun1 hs2
      have hready2 : ∀ r' l' : Fin N, ∃ st', c₂.pc (laneAgentN r' l') = some (.ready st') := by
        intro r' l'
        by_cases hrl : r' = r ∧ l' = l
        · rcases hrl with ⟨rfl, rfl⟩; exact ⟨st2, hpc2⟩
        · have hne : laneAgentN r' l' ≠ laneAgentN r l := fun h => hrl (laneAgentN_inj h)
          rw [hpc2Other _ hne, hpc1Other _ hne]; exact hready r' l'
      have hcnt2' : ∀ r' l' : Fin N, issuedCountN (laneAgentN r' l') c₂.history =
          if (r', l') ∈ tl then k else k + 1 := by
        intro r' l'
        rw [hcnt2 r' l', hcnt1 r' l', hcnt r' l']
        by_cases hrl : r = r' ∧ l = l'
        · rcases hrl with ⟨rfl, rfl⟩; simp [hnotIn]
        · have hne : (r', l') ≠ (r, l) := fun heq => hrl (by injection heq with h1 h2; exact ⟨h1.symm, h2.symm⟩)
          simp [hrl, hne]
      exact ih hnd' _ c₂ hrun2 inv₂ hready2 hcnt2'

private theorem k15Run2N_exit_list {N : Nat} {w : CellWrites} {segs : K15CallerSegmentsN N}
    (htot : segs.Total) {init : DistState}
    (todo : List (Fin N × Fin N)) (hnd : todo.Nodup)
    (sched0 : Schedule) (c : Config (K15TwoRoundStateN N))
    (hpreRun : Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched0 c)
    (inv : K15Run2InvN N w segs init sched0 c)
    (hcnt : ∀ r l : Fin N, issuedCountN (laneAgentN r l) c.history = 16)
    (hpc : ∀ r l : Fin N, if (r, l) ∈ todo then ∃ st, c.pc (laneAgentN r l) = some (.ready st)
      else c.pc (laneAgentN r l) = none) :
    ∃ sched1 d, Run (k15TwoRoundLaunchN N w segs)
        ((k15TwoRoundLaunchN N w segs).initial init) sched1 d ∧
      Nonempty (K15Run2InvN N w segs init sched1 d) ∧
      (∀ r l : Fin N, d.pc (laneAgentN r l) = none) := by
  induction todo generalizing sched0 c with
  | nil =>
      exact ⟨sched0, c, hpreRun, ⟨inv⟩, fun r l => by simpa using hpc r l⟩
  | cons hd tl ih =>
      obtain ⟨r, l⟩ := hd
      obtain ⟨hnotIn, hnd'⟩ := List.nodup_cons.mp hnd
      have hst0 := hpc r l; simp only [List.mem_cons, true_or, ↓reduceIte] at hst0
      obtain ⟨st, hpcRL⟩ := hst0
      have hfr : inv.fired r l = 16 := by rw [k15Run2InvN_fired_eq inv r l, hcnt r l]
      obtain ⟨c₁, hs1, ⟨inv₁⟩, hpc1Other, -, hnone1, hcnt1⟩ :=
        k15Run2N_seg_step htot hpreRun inv r l hpcRL
      have hrun1 := run_snoc hpreRun hs1
      have hpc1 : ∀ r' l' : Fin N, if (r', l') ∈ tl then ∃ st', c₁.pc (laneAgentN r' l') = some (.ready st')
          else c₁.pc (laneAgentN r' l') = none := by
        intro r' l'
        by_cases hrl : r' = r ∧ l' = l
        · rcases hrl with ⟨rfl, rfl⟩; simp only [hnotIn, ↓reduceIte]; exact hnone1 hfr
        · have hne : laneAgentN r' l' ≠ laneAgentN r l := fun h => hrl (laneAgentN_inj h)
          have hnePair : (r', l') ≠ (r, l) := fun heq => hrl (by injection heq with h1 h2; exact ⟨h1, h2⟩)
          rw [hpc1Other _ hne]
          have := hpc r' l'; simpa [hnePair] using this
      exact ih hnd' _ c₁ hrun1 inv₁ (fun r' l' => (hcnt1 r' l').trans (hcnt r' l')) hpc1

/-- Symbolic-`N` two-round completion theorem: for every `N ≥ 2`, every `w : CellWrites`,
every total caller segment bundle `segs` (`segs.Total`), and every initial state satisfying
`FlagsInitZeroN N init`, `k15TwoRoundLaunchN N w segs` admits a complete run (witnessing
non-vacuity of `k15TwoRoundN_barrier_hb` for all `N ≥ 2`). -/
theorem k15TwoRoundLaunchN_completes_aux (N : Nat) (_hN : 2 ≤ N) (w : CellWrites)
    (segs : K15CallerSegmentsN N) (htot : segs.Total)
    (init : DistState) (hzero : FlagsInitZeroN N init) :
    ∃ sched final,
      Run (k15TwoRoundLaunchN N w segs) ((k15TwoRoundLaunchN N w segs).initial init) sched final ∧
      Complete final := by
  let c₀ := (k15TwoRoundLaunchN N w segs).initial init
  have hwaves : ∀ m ≤ 16, ∃ sched c,
      Run (k15TwoRoundLaunchN N w segs) c₀ sched c ∧
      Nonempty (K15Run2InvN N w segs init sched c) ∧
      (∀ r l : Fin N, ∃ st, c.pc (laneAgentN r l) = some (.ready st)) ∧
      (∀ r l : Fin N, issuedCountN (laneAgentN r l) c.history = m) := by
    intro m hm
    induction m with
    | zero =>
        refine ⟨[], c₀, .nil c₀, ⟨k15Run2InvN_initial hzero⟩, fun r l => ?_, fun r l => by
          simp [c₀, Launch.initial, issuedCountN]⟩
        exact ⟨.pre r l, by simp [c₀, Launch.initial, k15TwoRoundLaunchN_start_lane]⟩
    | succ k ih =>
        obtain ⟨s₁, c₁, hr₁, ⟨inv₁⟩, hready₁, hcnt₁⟩ := ih (by omega)
        exact k15Run2N_wave_list htot k (by omega) (allLanesN N) (allLanesN_nodup N)
          s₁ c₁ hr₁ inv₁ hready₁ (fun r l => by simp [mem_allLanesN, hcnt₁ r l])
  obtain ⟨s₁₆, c₁₆, hr₁₆, ⟨inv₁₆⟩, hready₁₆, hcnt₁₆⟩ := hwaves 16 (le_refl _)
  obtain ⟨sF, f, hrF, ⟨invF⟩, hnoneF⟩ :=
    k15Run2N_exit_list htot (allLanesN N) (allLanesN_nodup N) s₁₆ c₁₆ hr₁₆ inv₁₆ hcnt₁₆
      (fun r l => by simp [mem_allLanesN, hready₁₆ r l])
  refine ⟨sF, f, hrF, ?_, fun o ho => by rw [invF.pendingEmpty] at ho; cases ho⟩
  intro a
  cases hpc : f.pc a with
  | none => rfl
  | some cur =>
      obtain ⟨r, l, rfl⟩ := invF.liveOnly a (by simp [hpc])
      rw [hnoneF r l] at hpc; cases hpc

end VeriTile.Bench.T06.Proofs.FallbackBarrierN
