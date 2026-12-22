import bench.tilelang.deepep_v1_combine.CombineContract
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! # DeepEP v1 K28 Two-Flag Race Control — Option (A) Prep (`#2610`, Waiting Item 35)

UNSIGNED PREP ONLY — **owner choice pending (Option A vs Option B)** per waiting item 35
and coordinator refill (21:12 UTC). This file is kept standalone and untouched by any signed
or frozen file (`CombineContract.lean` is unchanged). If the owner chooses Option (B)
(parametric N-agent S4 two-flag control), this theorem serves as the concrete 2-rank instance
check.

## What is proved
`unrepairedBothModesVariant` turns on BOTH reverted memory-mode sites of K28 (`combine_main`)
simultaneously:
- `headStoreRelaxed := Bool.true` (`DC:265` head store `.atomic .sys .relaxed`, G2(a)), and
- `ctaSharedPlain := Bool.true` (G3 `#636` `warp_channel_head_idx` / `warp_retired` `.plain`).

`unrepairedBothModes_not_drf` proves `¬ DRF (twoRankCombineLaunch unrepairedBothModesVariant)
initialCombineState` on the full 7-agent two-rank S4 launch (`CombineContract.lean`), exhibiting
a concrete cross-rank `DataRace` on `channelSlot 0` between `recvW1_0`'s plain load (history
index 13) and `sender1`'s plain slot-reuse store of `5` (history index 29), with zero `HB` edge
leaving `recvW1_0`.

## Classification (waiting item 31)
K28's two memory-mode findings count as **1** candidate of class `"undocumented reliance
(E-CU2, E-CU3)"`. -/

namespace VeriTile.Bench.TileScaleDeepEPV1Combine.TwoFlagPrep

open VeriTile.Dist
open VeriTile.Bench.TileScaleDeepEPV1Combine.Contract

/-- UNSIGNED. Two-flag reverted variant of K28 (`combine_main`): both G2(a) (`DC:265` relaxed
head store) and G3 (`#636` plain CTA-shared `warpHead`/`warpRetired`) reverted simultaneously. -/
def unrepairedBothModesVariant : CombineVariant :=
  { headStoreRelaxed := Bool.true, ctaSharedPlain := Bool.true }

private def doN (a : Agent) (n : Nat) : List Agent := List.replicate (2 * n) a

private def racePrefixSchedule : List Agent :=
  doN sender1 3 ++
  doN recvW0_0 2 ++
  doN recvW1_0 5 ++
  doN recvW0_0 3 ++
  doN sender1 2

private def modeNoRelease : Mode → Bool
  | .plain => Bool.true
  | .atomic _ o => !o.releases
  | .shmem o => !o.releases

private theorem not_modePairs_of_noRelease {reach : ShmemReach} {p : Addr} {a b : Agent}
    {m m' : Mode} (hm : modeNoRelease m = Bool.true) : ¬ Mode.Pairs reach p a b m m' := by
  cases m with
  | plain => cases m' <;> simp [Mode.Pairs]
  | atomic sc o =>
    cases m' <;> simp [Mode.Pairs]
    intro hRel; simp [modeNoRelease, hRel] at hm
  | shmem o =>
    cases m' <;> simp [Mode.Pairs]
    intro hRel; simp [modeNoRelease, hRel] at hm

private theorem no_hb_out_of_pred {l : Launch PC} {h : History} {p : Addr}
    (P : Agent → Prop)
    (hActor : ∀ y ∈ h, ∀ eb, y.event? = some eb → y.program? = some eb.1)
    (hClosed : ∀ x ∈ h, ∀ a, x.program? = some a → P a →
      (∀ ea, x.event? = some ea →
        ea.1 = a ∧ ea.2.bump? = none ∧ (∀ t, ea.2 ≠ .initiate t) ∧
        (∀ (c : Counter) (m m' : Mode) (eb : Agent × Event),
          ea.2.releaseOf? = some (c, m) → Mode.Pairs l.reach p ea.1 eb.1 m m' → P eb.1)) ∧
      (∀ b t st, x ≠ .delivered b t st))
    {i j : Nat} {xi xj : Occurrence} {a : Agent}
    (hi : h[i]? = some xi) (hpi : xi.program? = some a) (hPa : P a)
    (hj : h[j]? = some xj) (hHB : HB l h p i j) :
    ∃ b, xj.program? = some b ∧ P b := by
  have step_closed : ∀ {u v : Nat} {xu xv : Occurrence} {au : Agent},
      h[u]? = some xu → xu.program? = some au → P au → h[v]? = some xv →
      DirectHB l h p u v → ∃ av, xv.program? = some av ∧ P av := by
    intro u v xu xv au hu hpu hPau hv d
    rcases d with ⟨x, y, hx, hy, -, hEdge⟩
    rw [hu] at hx; cases hx
    rw [hv] at hy; cases hy
    have hcl := hClosed xu (List.mem_of_getElem? hu) au hpu hPau
    rcases hEdge with ⟨c, hpx, hpy⟩ | hRound | ⟨c, t, hInit, _⟩ |
      ⟨ea, eb, c, m, hEv, hEvY, hRel, _, hSync⟩ | hCount | hBar | hQuiet
    · rw [hpu] at hpx; cases hpx; exact ⟨au, hpy, hPau⟩
    · rcases hRound with ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hAt, _⟩
      rw [hu] at hAt
      have hBump := (hcl.1 _ hAt).2.1
      simp [Event.bump?] at hBump
    · exact absurd rfl ((hcl.1 _ hInit).2.2.1 t)
    · obtain ⟨_, m1, m2, hr1, _, hPairs⟩ := hSync
      have hPb := (hcl.1 ea hEv).2.2.2 _ m1 m2 eb hr1 hPairs
      exact ⟨eb.1, hActor xv (List.mem_of_getElem? hv) eb hEvY, hPb⟩
    · rcases hCount with ⟨_, _, _, _, _, _, _, _, _, _, hAt, hBump, _⟩
      rw [hu] at hAt
      have := (hcl.1 _ hAt).2.1; rw [hBump] at this; cases this
    · rcases hBar with ⟨ca, t, st, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hcl.2 ca t st)
    · rcases hQuiet with ⟨ca, t, st, _, _, _, _, _, hDel, _⟩
      rw [hu] at hDel; cases hDel; exact absurd rfl (hcl.2 ca t st)
  induction hHB generalizing xj with
  | single d => exact step_closed hi hpi hPa hj d
  | tail _ d ih =>
    have ⟨xm, _, hm, _, _, _⟩ := d
    obtain ⟨am, hpm, hPam⟩ := ih hm
    exact step_closed hm hpm hPam hj d

private def isIssuedLoadPlain (a : Agent) (p : Addr) : Option Occurrence → Bool
  | some (.issued a' ⟨b, .access .load p' .plain, .noValue⟩) =>
    decide (a' = a) && decide (b = a) && decide (p' = p)
  | _ => Bool.false

private def isIssuedStorePlainNat (a : Agent) (p : Addr) (n : Nat) : Option Occurrence → Bool
  | some (.issued a' ⟨b, .access .store p' .plain, .store val⟩) =>
    decide (a' = a) && decide (b = a) && decide (p' = p) && decide (val.readAs .nat = some n)
  | _ => Bool.false

private def occActorOk : Occurrence → Bool
  | .segment _ _ _ => Bool.true
  | .issued a e => decide (e.actor = a)
  | .delivered _ _ _ => Bool.false

private def eventNoRelease (e : Event) : Bool :=
  match e.releaseOf? with
  | none => Bool.true
  | some (_, m) => modeNoRelease m

private def occClosedNoRelease (inSet : Agent → Bool) : Occurrence → Bool
  | .segment _ _ _ => Bool.true
  | .issued a e =>
    if inSet a then
      decide (e.actor = a) && e.event.bump?.isNone &&
      (match e.event with | .initiate _ => Bool.false | _ => Bool.true) &&
      eventNoRelease e.event
    else Bool.true
  | .delivered _ _ _ => Bool.false

private def unrepairedBothModesCheck : Bool :=
  match replaySchedule unrepairedBothModesVariant racePrefixSchedule
      ((twoRankCombineLaunch unrepairedBothModesVariant).initial initialCombineState) with
  | some f =>
    isIssuedLoadPlain recvW1_0 (channelSlot 0) f.history[13]? &&
    isIssuedStorePlainNat sender1 (channelSlot 0) 5 f.history[29]? &&
    f.history.all occActorOk &&
    f.history.all (occClosedNoRelease (fun a => decide (a = recvW1_0)))
  | none => Bool.false

private theorem unrepairedBothModesCheck_true : unrepairedBothModesCheck = Bool.true := by
  decide +kernel

/-- UNSIGNED (Option A prep, owner choice pending A vs B).
Two-flag reverted memory-mode negative control (`headStoreRelaxed := true` AND
`ctaSharedPlain := true`): kernel-proved `¬ DRF` on the full 7-agent two-rank combine launch,
exhibiting a concrete cross-rank `DataRace` on `channelSlot 0` between `recvW1_0`'s plain load
(index 13) and `sender1`'s plain slot-reuse store of `5` (index 29), because no releasing edge
leaves `recvCta 0`. -/
theorem unrepairedBothModes_not_drf :
    ¬ DRF (twoRankCombineLaunch unrepairedBothModesVariant) initialCombineState := by
  intro hDRF
  have hc := unrepairedBothModesCheck_true
  unfold unrepairedBothModesCheck at hc
  cases hRep : replaySchedule unrepairedBothModesVariant racePrefixSchedule
      ((twoRankCombineLaunch unrepairedBothModesVariant).initial initialCombineState) with
  | none => simp [hRep] at hc
  | some f =>
    simp only [hRep, Bool.and_eq_true, List.all_eq_true] at hc
    obtain ⟨⟨⟨h13B, h29B⟩, hActAll⟩, hClsAll⟩ := hc
    have hRun := replaySchedule_sound unrepairedBothModesVariant racePrefixSchedule hRep
    cases h13 : f.history[13]? with
    | none => simp [h13, isIssuedLoadPlain] at h13B
    | some x13 =>
      cases x13 with
      | segment _ _ _ | delivered _ _ _ => simp [h13, isIssuedLoadPlain] at h13B
      | issued a13 e13 =>
        rcases e13 with ⟨b13, ev13, d13⟩
        cases ev13 <;> simp [h13, isIssuedLoadPlain] at h13B
        rename_i ak13 p13 m13
        cases ak13 <;> cases m13 <;> cases d13 <;> simp at h13B
        rcases h13B with ⟨⟨rfl, rfl⟩, rfl⟩
        cases h29 : f.history[29]? with
        | none => simp [h29, isIssuedStorePlainNat] at h29B
        | some x29 =>
          cases x29 with
          | segment _ _ _ | delivered _ _ _ => simp [h29, isIssuedStorePlainNat] at h29B
          | issued a29 e29 =>
            rcases e29 with ⟨b29, ev29, d29⟩
            cases ev29 <;> simp [h29, isIssuedStorePlainNat] at h29B
            rename_i ak29 p29 m29
            cases ak29 <;> cases m29 <;> cases d29 <;> simp at h29B
            rcases h29B with ⟨⟨⟨rfl, rfl⟩, rfl⟩, _⟩
            apply hDRF _ f hRun
            refine ⟨13, 29, _, _, channelSlot 0, .load, .store, .plain, .plain,
              by omega, h13, h29,
              by simp [Occurrence.access, Event.accesses],
              by simp [Occurrence.access, Event.accesses],
              Or.inr rfl, ?_, ?_⟩
            · rintro ⟨_, _, _, _, h, _⟩
            · intro hHB
              have hActor : ∀ y ∈ f.history, ∀ eb, y.event? = some eb → y.program? = some eb.1 := by
                intro y hy eb hev
                have ha := hActAll y hy
                cases y with
                | segment => simp [Occurrence.event?] at hev
                | delivered => simp [occActorOk] at ha
                | issued a e =>
                  simp only [occActorOk, decide_eq_true_eq] at ha
                  simp only [Occurrence.event?, Option.some.injEq] at hev
                  subst hev
                  simp [Occurrence.program?, ha]
              have hClosed : ∀ x ∈ f.history, ∀ a, x.program? = some a → a = recvW1_0 →
                  (∀ ea, x.event? = some ea →
                    ea.1 = a ∧ ea.2.bump? = none ∧ (∀ t, ea.2 ≠ .initiate t) ∧
                    (∀ (c : Counter) (m m' : Mode) (eb : Agent × Event),
                      ea.2.releaseOf? = some (c, m) →
                      Mode.Pairs (twoRankCombineLaunch unrepairedBothModesVariant).reach (channelSlot 0)
                        ea.1 eb.1 m m' → eb.1 = recvW1_0)) ∧
                  (∀ b t st, x ≠ .delivered b t st) := by
                intro x hx a hpx ha
                subst ha
                have hb := hClsAll x hx
                cases x with
                | segment =>
                  exact ⟨fun _ he => (by cases he), fun _ _ _ h => (by cases h)⟩
                | delivered => simp [occClosedNoRelease] at hb
                | issued a' e =>
                  simp only [Occurrence.program?, Option.some.injEq] at hpx
                  subst hpx
                  simp only [occClosedNoRelease, decide_true, ↓reduceIte, Bool.and_eq_true,
                    decide_eq_true_eq, Option.isNone_iff_eq_none] at hb
                  obtain ⟨⟨⟨heact, hnobump⟩, hnoinit⟩, hrelok⟩ := hb
                  refine ⟨fun ea hea => ?_, fun _ _ _ h => by cases h⟩
                  simp only [Occurrence.event?, Option.some.injEq] at hea
                  subst hea
                  refine ⟨heact, hnobump, fun t ht => ?_, fun c m m' eb hrel hpairs => ?_⟩
                  · dsimp only at ht; rw [ht] at hnoinit; cases hnoinit
                  · simp only [eventNoRelease, hrel] at hrelok
                    exact absurd hpairs (not_modePairs_of_noRelease hrelok)
              obtain ⟨b, hpb, hbEq⟩ := no_hb_out_of_pred (fun a => a = recvW1_0)
                hActor hClosed h13 rfl rfl h29 hHB
              simp only [Occurrence.program?, Option.some.injEq] at hpb
              subst hpb
              simp [sender1, recvW1_0, sendCta, recvCta] at hbEq

#axiomsClean unrepairedBothModes_not_drf

/--
info: Trust assumptions used by unrepairedBothModes_not_drf:
  none
-/
#guard_msgs in #print_trust_assumptions unrepairedBothModes_not_drf

end VeriTile.Bench.TileScaleDeepEPV1Combine.TwoFlagPrep
