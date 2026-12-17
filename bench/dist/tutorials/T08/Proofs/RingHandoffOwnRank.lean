import bench.dist.tutorials.T08.Proofs.RingHandoff
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-!
# Tutorial 08: Single-Node `N = 4` Repaired Ring at `reach := .ownRank`

Companion `reach := .ownRank` verification for Tutorial 08 (`K19` / `K21`, `#1794`
Option (a)), sitting beside the unchanged signed `.global` rows
(`documents/dist/FrozenStatements.tsv:179–185`).

`launchOwnRank w vals` (`{ launch w vals with reach := .ownRank }`) agrees with
`RingHandoff.launch w vals` on every field except `reach := .ownRank`. Because
`Fire`, `FireGroup`, `step`, `Run`, `Fault`, `SoundLaunch`, and
`CanCompleteFromEveryPrefix` are independent of `Launch.reach`, execution and
`RingHandoff.InvAt` transport directly between the two launches. Data-race
freedom (`ring_drf_ownRank`) holds at `reach := .ownRank` with zero
`CountingEdge`s and zero `.atomic .sys` accesses (zero ML1 sites):
- Producer-to-consumer publication (`prodStore` → `prodRmw` → `prodSet` → `waitIn`)
  uses GPU-scope atomics on rank `r`, whose `Mode.Pairs` does not depend on `reach`.
- Incoming ring delivery to `waitRedEmit` (`ringTransfer (fromRank r) k` → `ring r`)
  uses `.shmem .release` → `.shmem .acquire` on `redAddr r s q`, which resides on
  the acquiring agent's own rank (`p.space = .global (ring r).rankOf`), satisfying
  `Mode.Pairs .ownRank` in one step.

Proves all seven `ownRank` companion theorems sitting beside signed rows 179–185:
- `ring_gemm_reduce_scatter_ownRank` (beside row 179),
- `ring_implements_all_ownRank` (beside row 180; carries widened A24
  `t08_ring_wait_acquire` per owner list 45 item 12 D1 (a), and keeps the same-rank
  happens-before half `∀ (s : Fin 4) (q : Bool), ..., ∀ p : Addr, HB ... iProd iOut`
  directly as its 3rd postcondition conjunct per owner list 45 item 12 D2 (a),
  omitting only the cross-rank `r' ≠ s` part not proved at `.ownRank`:
  `Mode.Pairs .ownRank` restricts each `.shmem` edge to cells of the acquiring rank,
  so the row-180 proof route does not carry over),
- `ring_completes_ownRank` (beside row 181; carries widened A24
  `t08_ring_wait_acquire` per owner list 45 item 12 D1 (a)),
- `ring_can_complete_from_every_prefix_ownRank` (beside row 182),
- `no_early_ring_before_counter_ownRank` (beside row 183),
- `no_early_k21_before_delivery_ownRank` (beside row 184),
- `stale_inFlag_allows_early_ring_ownRank` (beside row 185),
together with auxiliary own-rank theorems `sound_launch_ownRank`, `ring_drf_ownRank`,
`ring_no_fault_ownRank`, `ring_post_ownRank`, `ring_same_rank_hb_ownRank`, and
`ring_hop_hb_ownRank`. All theorems pass `#axiomsClean`; `ring_implements_all_ownRank`
and `ring_completes_ownRank` print `t08_ring_wait_acquire (semantic source)` under
`#print_trust_assumptions`, while all other theorems print `none`.
-/

namespace VeriTile.Bench.T08.RingHandoffOwnRank

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T08 VeriTile.Bench.T08.RingHandoff

noncomputable section

/-! ## Section 1: Launch definition at `reach := .ownRank` -/

/-- Single-node `N = 4` repaired ring launch with `reach := .ownRank`, identical on every
other field to `RingHandoff.launch`, sitting beside the unchanged signed `.global` launch. -/
def launchOwnRank (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) : Launch PC :=
  { launch w vals with reach := .ownRank }

theorem launchOwnRank_reach (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) :
    (launchOwnRank w vals).reach = .ownRank := rfl

/-! ## Section 2: Reach-invariance of execution, faults, soundness, and prefix completion -/

private theorem initialCount_withReach {P : Type} (l : Launch P) (r : ShmemReach) :
    ({ l with reach := r } : Launch P).initialCount = l.initialCount := by
  funext c
  cases c <;> rfl

private theorem fire_withReach {P : Type} {l : Launch P} {r : ShmemReach} {s : Machine}
    {e : Emission} {m : DistState} {p : List Outstanding} {v : Option MemCell} :
    Fire { l with reach := r } s e m p v ↔ Fire l s e m p v := by
  have hic := initialCount_withReach l r
  constructor <;> intro h <;> cases h with
  | load a q mode => exact .load a q mode
  | store a q mode val => exact .store a q mode val
  | update a q mode f => exact .update a q mode f
  | fence a mode => exact .fence a mode
  | wait a c cmp n mode old hread hen =>
      exact .wait a c cmp n mode old (by simpa [hic] using hread) hen
  | bump a b old hread =>
      exact .bump a b old (fun h => by simpa [hic] using hread h)
  | discardAdd a q n mode old hread =>
      exact .discardAdd a q n mode old (by simpa [hic] using hread)
  | initiate a t hsz => exact .initiate a t hsz

private theorem fireGroup_withReach {P : Type} {l : Launch P} {r : ShmemReach} {a : Agent}
    {s f : Machine} {es : List Emission} {vs : List (Option MemCell)} :
    FireGroup { l with reach := r } a s es f vs ↔ FireGroup l a s es f vs := by
  constructor <;> intro h
  · induction h with
    | nil s => exact .nil s
    | cons acc avail ord fire _ ih =>
        exact .cons acc avail ord (fire_withReach.mp fire) ih
  · induction h with
    | nil s => exact .nil s
    | cons acc avail ord fire _ ih =>
        exact .cons acc avail ord (fire_withReach.mpr fire) ih

private theorem step_withReach {P : Type} {l : Launch P} {r : ShmemReach}
    {s t : Config P} {c : Choice} :
    step { l with reach := r } s c t ↔ step l s c t := by
  have hic := initialCount_withReach l r
  constructor
  · intro h
    cases h with
    | segment atPC code owner acc succ =>
        exact .segment atPC code owner acc succ
    | fire atPC owned evs =>
        exact .fire atPC owned (fireGroup_withReach.mp evs)
    | deliver out bound cnt ord disj acc free =>
        exact .deliver out bound (fun h => by simpa [hic] using cnt h) ord disj acc free
  · intro h
    cases h with
    | segment atPC code owner acc succ =>
        exact .segment atPC code owner acc succ
    | fire atPC owned evs =>
        exact .fire atPC owned (fireGroup_withReach.mpr evs)
    | deliver out bound cnt ord disj acc free =>
        exact .deliver out bound (fun h => by simpa [hic] using cnt h) ord disj acc free

private theorem run_withReach {P : Type} {l : Launch P} {r : ShmemReach}
    {s t : Config P} {cs : Schedule} :
    Run { l with reach := r } s cs t ↔ Run l s cs t := by
  constructor <;> intro h
  · induction h with
    | nil s => exact .nil s
    | cons st _ ih => exact .cons (step_withReach.mp st) ih
  · induction h with
    | nil s => exact .nil s
    | cons st _ ih => exact .cons (step_withReach.mpr st) ih

private theorem blockedMember_withReach {P : Type} {l : Launch P} {r : ShmemReach}
    {s : Machine} {x : Emission} :
    BlockedMember { l with reach := r } s x ↔ BlockedMember l s x := by
  simp [BlockedMember, initialCount_withReach]

private theorem blockedGroup_withReach {P : Type} {l : Launch P} {r : ShmemReach}
    {a : Agent} {s : Machine} {es : List Emission} :
    BlockedGroup { l with reach := r } a s es ↔ BlockedGroup l a s es := by
  constructor <;> rintro ⟨pre, x, post, mid, vs, h1, h2, h3⟩
  · exact ⟨pre, x, post, mid, vs, h1, fireGroup_withReach.mp h2, blockedMember_withReach.mp h3⟩
  · exact ⟨pre, x, post, mid, vs, h1, fireGroup_withReach.mpr h2, blockedMember_withReach.mpr h3⟩

private theorem pendingFault_withReach {P : Type} {l : Launch P} {r : ShmemReach}
    {s : Config P} {o : Outstanding} :
    PendingFault { l with reach := r } s o ↔ PendingFault l s o := by
  simp [PendingFault, initialCount_withReach]

private theorem fault_withReach {P : Type} {l : Launch P} {r : ShmemReach} {s : Config P} :
    Fault { l with reach := r } s ↔ Fault l s := by
  constructor <;> rintro (⟨a, cur, hpc, hno, hcur⟩ | ⟨o, ho, hpf⟩)
  · left
    refine ⟨a, cur, hpc, fun ⟨next, hst⟩ => hno ⟨next, step_withReach.mpr hst⟩, ?_⟩
    cases cur with
    | ready _ => exact hcur
    | waiting h t k =>
        intro ⟨hown, hbg⟩
        exact hcur ⟨hown, blockedGroup_withReach.mpr hbg⟩
  · exact Or.inr ⟨o, ho, pendingFault_withReach.mp hpf⟩
  · left
    refine ⟨a, cur, hpc, fun ⟨next, hst⟩ => hno ⟨next, step_withReach.mp hst⟩, ?_⟩
    cases cur with
    | ready _ => exact hcur
    | waiting h t k =>
        intro ⟨hown, hbg⟩
        exact hcur ⟨hown, blockedGroup_withReach.mp hbg⟩
  · exact Or.inr ⟨o, ho, pendingFault_withReach.mpr hpf⟩

private theorem rosterDiscipline_withReach {P : Type} {l : Launch P} {r : ShmemReach}
    {tr : Trace} :
    RosterDiscipline { l with reach := r } tr ↔ RosterDiscipline l tr := by
  simp [RosterDiscipline, initialCount_withReach]

private theorem soundLaunch_withReach {P : Type} {l : Launch P} {r : ShmemReach} :
    SoundLaunch { l with reach := r } ↔ SoundLaunch l := by
  constructor <;> intro hs
  · exact
      { localNext := hs.localNext
        footprints := hs.footprints
        pidLength := hs.pidLength
        groups := hs.groups
        nestedPath := fun s cs f hrun => hs.nestedPath s cs f (run_withReach.mpr hrun)
        uniqueThreadPath := fun s cs f hrun => hs.uniqueThreadPath s cs f (run_withReach.mpr hrun)
        rosters := fun s cs f hrun =>
          rosterDiscipline_withReach.mp (hs.rosters s cs f (run_withReach.mpr hrun)) }
  · exact
      { localNext := hs.localNext
        footprints := hs.footprints
        pidLength := hs.pidLength
        groups := hs.groups
        nestedPath := fun s cs f hrun => hs.nestedPath s cs f (run_withReach.mp hrun)
        uniqueThreadPath := fun s cs f hrun => hs.uniqueThreadPath s cs f (run_withReach.mp hrun)
        rosters := fun s cs f hrun =>
          rosterDiscipline_withReach.mpr (hs.rosters s cs f (run_withReach.mp hrun)) }

private theorem canCompleteFromEveryPrefix_withReach {P : Type} {l : Launch P} {r : ShmemReach}
    {s : DistState} :
    CanCompleteFromEveryPrefix { l with reach := r } s ↔ CanCompleteFromEveryPrefix l s := by
  constructor <;> intro hc cs f hrun
  · obtain ⟨rest, g, hrest, hcomp⟩ := hc cs f (run_withReach.mpr hrun)
    exact ⟨rest, g, run_withReach.mp hrest, hcomp⟩
  · obtain ⟨rest, g, hrest, hcomp⟩ := hc cs f (run_withReach.mp hrun)
    exact ⟨rest, g, run_withReach.mpr hrest, hcomp⟩

private theorem initial_withReach {P : Type} (l : Launch P) (r : ShmemReach) (s : DistState) :
    ({ l with reach := r } : Launch P).initial s = l.initial s := rfl

/-! ## Section 3: Auxiliary transported theorems -/

/-- `SoundLaunch` for `launchOwnRank w vals` (zero trust assumptions). -/
theorem sound_launch_ownRank (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ) :
    SoundLaunch (launchOwnRank w vals) :=
  soundLaunch_withReach.mpr (sound_launch w vals)

/-- Every reachable prefix of `launchOwnRank w vals` from `ClearedRingFlags ∧ RingK21Env`
is fault-free. -/
theorem ring_no_fault_ownRank {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launchOwnRank w vals) ((launchOwnRank w vals).initial init) sched final) :
    ¬ Fault (launchOwnRank w vals) final := by
  intro hf
  exact ring_no_fault hClr hEnv (run_withReach.mp run) (fault_withReach.mp hf)

/-- Completed-run S7 `ringOrder` outputs and frame for `launchOwnRank w vals`. -/
theorem ring_post_ownRank {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launchOwnRank w vals) ((launchOwnRank w vals).initial init) sched final)
    (done_ : Complete final) :
    (∀ (r : Fin 4) (q : Bool),
      final.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder r).eval (fun p => vals p r q)))) ∧
    (∀ p, ¬ WrittenByRing p → final.mem.cell p = init.cell p) :=
  ring_post hClr hEnv (run_withReach.mp run) done_

/-- Candidate companion sitting beside signed row 183 (`RingHandoff.no_early_ring_before_counter`),
at `reach := .ownRank`: before both producers on `(r, s)` increment `cntAddr r s` to 2,
`inFlagAddr r s` stays 0, `waitInEmit r s` cannot fire, `ring r` has not run K21 for `s` nor
initiated `ringTransfer r h` for `s`, and at stage 0 has not passed stage 0's `waitIn` cursor. -/
theorem no_early_ring_before_counter_ownRank {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launchOwnRank w vals) ((launchOwnRank w vals).initial init) sched final)
    (r s : Fin 4) {n : Nat}
    (hcnt : (final.mem.cell (cntAddr r s)).readAs .nat = some n) (hlt : n < 2) :
    final.mem.cell (inFlagAddr r s) = .of .nat 0 ∧
    (¬ ∃ mem' pend' v, Fire (launchOwnRank w vals) final.toMachine (waitInEmit r s) mem' pend' v) ∧
    (∀ (k : Fin 3), segOf r ⟨k.val + 1, by omega⟩ = s →
      ∀ (j : Nat), final.history[j]? ≠
        some (.segment (ring r)
          {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
          (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
           else {redAddr r s Bool.false, redAddr r s Bool.true}))) ∧
    (∀ (h : Fin 3), segOf r ⟨h.val, by omega⟩ = s →
      ∀ x ∈ final.history, x.event? ≠ some (ring r, .initiate (ringTransfer r h))) ∧
    (segOf r ⟨0, by decide⟩ = s →
      final.pc (ring r) = some (.ready (.ringWaitIn ⟨0, by decide⟩)) ∨
      final.pc (ring r) = some (.waiting (waitInEmit r s) [] (fun _ => .ringPut0))) := by
  have h := no_early_ring_before_counter hClr hEnv (run_withReach.mp run) r s hcnt hlt
  refine ⟨h.1, ?_, h.2.2.1, h.2.2.2.1, h.2.2.2.2⟩
  rintro ⟨mem', pend', v, hf⟩
  exact h.2.1 ⟨mem', pend', v, fire_withReach.mp hf⟩

/-- Candidate companion sitting beside signed row 184 (`RingHandoff.no_early_k21_before_delivery`),
at `reach := .ownRank`: while `redFlagAddr r s = 0`, `waitRedEmit r s` cannot fire and `ring r`
has not executed its stage-`(k + 1)` K21 segment. -/
theorem no_early_k21_before_delivery_ownRank {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launchOwnRank w vals) ((launchOwnRank w vals).initial init) sched final)
    (r : Fin 4) (k : Fin 3)
    (hflag0 : final.mem.cell (redFlagAddr r (segOf r ⟨k.val + 1, by omega⟩)) = .of .nat 0) :
    (¬ ∃ mem' pend' v, Fire (launchOwnRank w vals) final.toMachine
      (waitRedEmit r (segOf r ⟨k.val + 1, by omega⟩)) mem' pend' v) ∧
    (∀ (j : Nat), final.history[j]? ≠
      some (.segment (ring r)
        {inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
         inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true,
         redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
         redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true}
        (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
               redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true}))) := by
  have h := no_early_k21_before_delivery hClr hEnv (run_withReach.mp run) r k hflag0
  refine ⟨?_, h.2⟩
  rintro ⟨mem', pend', v, hf⟩
  exact h.1 ⟨mem', pend', v, fire_withReach.mp hf⟩

/-- Candidate companion sitting beside signed row 185 (`RingHandoff.stale_inFlag_allows_early_ring`),
at `reach := .ownRank`: a stale `inFlagAddr 0 (segOf 0 0) = 1` lets `ring 0` forward pre-store
sentinels to rank `3` (`toRank 0`) before any producer CTA executes. -/
theorem stale_inFlag_allows_early_ring_ownRank (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (init : DistState) (sentinel0 sentinel1 : ℝ)
    (hStaleFlag : init.cell (inFlagAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 1)
    (hSent0 : init.cell (inAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.false) = .of .bf16 (some sentinel0))
    (hSent1 : init.cell (inAddr ⟨0, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.true) = .of .bf16 (some sentinel1)) :
    ∃ sched final,
      Run (launchOwnRank w vals) ((launchOwnRank w vals).initial init) sched final ∧
      (∀ r s q, final.pc (prod r s q) = some (.ready .prodStore)) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.false) = .of .bf16 (some sentinel0) ∧
      final.mem.cell (redAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩) Bool.true) = .of .bf16 (some sentinel1) ∧
      final.mem.cell (redFlagAddr ⟨3, by decide⟩ (segOf ⟨0, by decide⟩ ⟨0, by decide⟩)) = .of .nat 1 := by
  obtain ⟨sched, final, run, h1, h2, h3, h4⟩ :=
    stale_inFlag_allows_early_ring w vals init sentinel0 sentinel1 hStaleFlag hSent0 hSent1
  exact ⟨sched, final, run_withReach.mpr run, h1, h2, h3, h4⟩

/-! ## Section 4: Own-rank `HB` invariant and `DRF` at `reach := .ownRank` -/

/-- `RingHB` witnesses under `launchOwnRank w vals` needed for `DRF`, `ring_same_rank_hb_ownRank`,
and `ring_hop_hb_ownRank`. Uses only program order, transfer delivery, GPU-scope atomic
`SyncEdge`s (reach-independent), and single-hop `.shmem` `SyncEdge`s scoped to `p.space = .global r.val`. -/
private structure OwnRankHB (w : CellWrites) (vals : Fin 4 → Fin 4 → Bool → ℝ)
    (st : InvState) (h : History) : Prop where
  winnerRmw : ∀ r s q, st.winner r s = some q →
    ∃ j, h[j]? = some (.issued (prod r s q) (prodRmwEmit r s q)) ∧
      ∀ q', ∃ i, h[i]? = some (.segment (prod r s q') ∅ {inAddr r s q'}) ∧
        ∀ p, RingHB (launchOwnRank w vals) h p i j
  pubSet : ∀ r s, pubDone st r s →
    ∃ q j, h[j]? = some (.issued (prod r s q) (prodSetEmit r s q)) ∧
      ∀ q', ∃ i, h[i]? = some (.segment (prod r s q') ∅ {inAddr r s q'}) ∧
        ∀ p, RingHB (launchOwnRank w vals) h p i j
  waitIn : ∀ (r : Fin 4) (k : Fin 4), waitInDonePh k ≤ (st.stR r).val →
    ∃ j, h[j]? = some (.issued (ring r) (waitInEmit r (segOf r k))) ∧
      ∀ q', ∃ i, h[i]? = some (.segment (prod r (segOf r k) q') ∅ {inAddr r (segOf r k) q'}) ∧
        ∀ p, RingHB (launchOwnRank w vals) h p i j
  k21 : ∀ (r : Fin 4) (k : Fin 3), k21DonePh k ≤ (st.stR r).val →
    let s := segOf r ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {redAddr r s Bool.false, redAddr r s Bool.true}
    ∃ j sIdx dIdx,
      st.xfer (fromRank r) k = .delivered sIdx dIdx ∧
      h[j]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
        redAddr r s Bool.false, redAddr r s Bool.true} outR) ∧
      (∀ q', ∃ i, h[i]? = some (.segment (prod r s q') ∅ {inAddr r s q'}) ∧
        ∀ p, RingHB (launchOwnRank w vals) h p i j) ∧
      (∀ p, p.space = .global r.val → RingHB (launchOwnRank w vals) h p dIdx j)
  put0 : ∀ (r : Fin 4) (sIdx : Nat),
    (st.xfer r ⟨0, by decide⟩ = .inFlight sIdx ∨ ∃ dIdx, st.xfer r ⟨0, by decide⟩ = .delivered sIdx dIdx) →
    ∀ q', ∃ i, h[i]? = some (.segment (prod r (segOf r ⟨0, by decide⟩) q') ∅ {inAddr r (segOf r ⟨0, by decide⟩) q'}) ∧
      ∀ p, RingHB (launchOwnRank w vals) h p i sIdx

private theorem waitRed_ownRank_of_inv {w vals init st c} (inv : InvAt w vals init st c)
    (r : Fin 4) (k : Fin 3) (hk : waitRedDonePh k ≤ (st.stR r).val) :
    ∃ j sIdx dIdx,
      st.xfer (fromRank r) k = .delivered sIdx dIdx ∧
      c.history[dIdx]? = some (.delivered (ring (fromRank r)) (ringTransfer (fromRank r) k) sIdx) ∧
      c.history[j]? = some (.issued (ring r) (waitRedEmit r (segOf r ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩))) ∧
      ∀ p : Addr, p.space = .global r.val → RingHB (launchOwnRank w vals) c.history p dIdx j := by
  obtain ⟨j, sIdx, dIdx, hxf, hd, hj, hhb, _⟩ := inv.histWaitRed r k hk
  refine ⟨j, sIdx, dIdx, hxf, hd, hj, fun p hp => ?_⟩
  have hlt : dIdx < j := (hhb p).toHB.lt
  have hsync : SyncEdge (launchOwnRank w vals).reach p
      (ring (fromRank r), Event.complete (ringTransfer (fromRank r) k))
      (ring r, (waitRedEmit r (segOf r ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩)).event) := by
    refine ⟨.word (redFlagAddr r (segOf r ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩)),
      .shmem .release, .shmem .acquire, ?_, rfl, ⟨rfl, rfl, Or.inr hp⟩⟩
    simp [Event.releaseOf?, ringTransfer, toRank_fromRank, segOf_fromRank]
  have hrf : ReadsFrom c.history dIdx j
      (.word (redFlagAddr r (segOf r ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩))) := by
    refine ⟨hlt, ?_, by simp [Counter.IsBarrier]⟩
    intro m x h1 h2 hm
    refine allowed_extendsRelease_redFlag (inv.histAllowed m x hm) (fun sI' heq => ?_)
    subst heq
    have hEq := inv.uniqDeliv m sI' (fromRank r) k hm
    rw [hxf] at hEq; cases hEq; omega
  exact RingHB.rf hsync (by rw [hd]; rfl) (by rw [hj]; rfl)
    (by simp only [Event.releaseOf?, ringTransfer, toRank_fromRank, segOf_fromRank]; rfl) hrf

private theorem prodPC_inj' {r s : Fin 4} {q : Bool} {a b : Fin 6}
    (h : prodPC r s q a = prodPC r s q b) : a = b := by
  fin_cases a <;> fin_cases b <;>
    first
    | rfl
    | (simp [prodPC, prodRmwEmit, prodSetEmit] at h)

private theorem ringPC_inj' {r : Fin 4} {a b : Fin 22} (h : ringPC r a = ringPC r b) : a = b := by
  fin_cases a <;> fin_cases b <;>
    first
    | rfl
    | (simp only [ringPC, Option.some.injEq, Cursor.waiting.injEq, Cursor.ready.injEq] at h;
       try (have hfn := congrFun h.2.2 []; cases hfn);
       try cases h)

private theorem ringPC_step_even {r : Fin 4} {m : DistState} {pc : PC} {p p' : Fin 22}
    (h0 : some (.ready pc) = ringPC r p)
    (h1 : ((ringProg r).next pc m).cursor = ringPC r p') :
    p'.val = p.val + 1 ∧ p.val % 2 = 0 := by
  fin_cases p <;> simp [ringPC] at h0
  all_goals
    subst h0; simp only [ringProg, Next.cursor] at h1
    fin_cases p' <;> simp only [ringPC, Option.some.injEq, Cursor.waiting.injEq] at h1
    all_goals
      first
      | exact ⟨rfl, rfl⟩
      | (have hfn := congrFun h1.2.2 []; cases hfn)
      | cases h1

private theorem waiting_es_eq_nil {w vals init st c a e es k} (inv : InvAt w vals init st c)
    (atPC : c.pc a = some (.waiting e es k)) : es = [] := by
  cases hp : prodLookup a with
  | some u =>
    rcases u with ⟨r, s, q⟩
    have haEq := prodLookup_eq_some hp; subst haEq
    have hpc := inv.pcProd r s q; rw [atPC] at hpc
    generalize hstP : st.stP r s q = pP at hpc
    fin_cases pP <;> simp [prodPC] at hpc
    · exact hpc.2.1
    · exact hpc.2.1
  | none =>
    cases hr : ringLookup a with
    | some r =>
      have haEq := ringLookup_eq_some hr; subst haEq
      have hpc := inv.pcRing r; rw [atPC] at hpc
      generalize hstR : st.stR r = pR at hpc
      fin_cases pR <;> simp [ringPC] at hpc
      all_goals exact hpc.2.1
    | none =>
      have hpc := inv.pcOther a (fun r s q h => by subst h; rw [prodLookup_prod] at hp; cases hp)
        (fun r h => by subst h; rw [ringLookup_ring] at hr; cases hr)
      rw [atPC] at hpc; cases hpc

private theorem step_history_singleton {w vals init st c ch c'} (inv : InvAt w vals init st c)
    (hstep : step (launch w vals) c ch c') :
    ∃ occNew, c'.history = c.history ++ [occNew] := by
  cases hstep with
  | segment _ _ _ _ _ => exact ⟨_, rfl⟩
  | @fire a e es k final0 vs0 atPC _ evs =>
    have hes := waiting_es_eq_nil inv atPC; subst hes
    obtain ⟨_, _, _, _, rfl, _⟩ := fireGroup_singleton_inv evs
    exact ⟨_, rfl⟩
  | deliver _ _ _ _ _ _ _ => exact ⟨_, rfl⟩

/-! Helper: if `(st.stP r s q0).val < 2` and `2 ≤ (st'.stP r s q0).val`, then `hstep` must be
a `.fire` of `prod r s q0` on `prodRmwEmit r s q0`. -/
private theorem prod_crosses_two_is_rmw {w vals init st st' c ch c'}
    (inv : InvAt w vals init st c) (inv' : InvAt w vals init st' c')
    (hstep : step (launch w vals) c ch c') {r s : Fin 4} {q0 : Bool}
    (hlt : (st.stP r s q0).val < 2) (hge : 2 ≤ (st'.stP r s q0).val) :
    c'.history = c.history ++ [.issued (prod r s q0) (prodRmwEmit r s q0)] := by
  have hpc0 := inv.pcProd r s q0
  have hpc' := inv'.pcProd r s q0
  cases hstep with
  | @segment a pc _ _ atPC _ _ _ _ =>
    by_cases ha : a = prod r s q0
    · subst ha
      rw [atPC] at hpc0
      simp only [Function.update_self] at hpc'
      generalize hpp : st.stP r s q0 = pp at hpc0 hlt
      fin_cases pp <;> simp [prodPC] at hpc0 hlt
      subst hpc0
      rw [launch_prog_prod] at hpc'; simp [prodProg, Next.cursor] at hpc'
      generalize hpp' : st'.stP r s q0 = pp' at hpc' hge
      fin_cases pp' <;> simp [prodPC, prodRmwEmit, prodSetEmit] at hpc' hge
    · simp only [Function.update_of_ne (Ne.symm ha)] at hpc'
      have hEq := prodPC_inj' (hpc0.symm.trans hpc'); rw [← hEq] at hge; omega
  | @fire a e es k final0 vs0 atPC _ evs =>
    by_cases ha : a = prod r s q0
    · subst ha
      have hes := waiting_es_eq_nil inv atPC; subst hes
      obtain ⟨_, _, _, _, rfl, _⟩ := fireGroup_singleton_inv evs
      rw [atPC] at hpc0
      generalize hpp : st.stP r s q0 = pp at hpc0 hlt
      fin_cases pp <;> simp [prodPC] at hpc0 hlt
      obtain ⟨rfl, _⟩ := hpc0
      rfl
    · simp only [Function.update_of_ne (Ne.symm ha)] at hpc'
      have hEq := prodPC_inj' (hpc0.symm.trans hpc'); rw [← hEq] at hge; omega
  | deliver _ _ _ _ _ _ _ =>
    have hEq := prodPC_inj' (hpc0.symm.trans hpc'); rw [← hEq] at hge; omega

private theorem ownRankHB_step_winnerRmw {w vals init st st' c ch c' occNew}
    (inv : InvAt w vals init st c) (ohb : OwnRankHB w vals st c.history)
    (hstep : step (launch w vals) c ch c') (inv' : InvAt w vals init st' c')
    (hHist : c'.history = c.history ++ [occNew])
    (r s : Fin 4) (q : Bool) (hw' : st'.winner r s = some q) :
    ∃ j, c'.history[j]? = some (.issued (prod r s q) (prodRmwEmit r s q)) ∧
      ∀ q', ∃ i, c'.history[i]? = some (.segment (prod r s q') ∅ {inAddr r s q'}) ∧
        ∀ p, RingHB (launchOwnRank w vals) c'.history p i j := by
  have hApp : ∀ {p i j}, RingHB (launchOwnRank w vals) c.history p i j →
      RingHB (launchOwnRank w vals) c'.history p i j := fun h => by
    rw [hHist]; exact hb_append h
  have hMem : ∀ {j x}, c.history[j]? = some x → c'.history[j]? = some x := fun hj => by
    rw [hHist, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj
  by_cases hw : st.winner r s = some q
  · obtain ⟨j, hj, hprods⟩ := ohb.winnerRmw r s q hw
    exact ⟨j, hMem hj, fun q' => let ⟨i, hi, hhb⟩ := hprods q'; ⟨i, hMem hi, fun p => hApp (hhb p)⟩⟩
  · cases hw0 : st.winner r s with
    | some q0 =>
      have hne : q0 ≠ q := fun h => hw (by rw [hw0, h])
      have hq0 : q0 = !q := by cases q <;> cases q0 <;> simp at hne ⊢
      subst hq0
      by_cases hp0 : pubDone st r s
      · obtain ⟨qP, jP, hjP, _⟩ := inv.histPubSet r s hp0
        have hup := inv.uniqPubSet jP r s qP hjP
        rw [hw0] at hup; obtain ⟨hqP, _⟩ := hup; cases hqP
        have hup' := inv'.uniqPubSet jP r s (!q) (hMem hjP)
        rw [hw'] at hup'
        have hEq : q = !q := Option.some.inj hup'.1
        cases q <;> simp at hEq
      · have hws0 := inv.winnerSome r s (!q) hw0
        have hlt4 : (st.stP r s (!q)).val < 4 := by
          by_contra hge
          exact hp0 ⟨!q, hw0, Nat.le_of_not_lt hge⟩
        have hws' := inv'.winnerSome r s q hw'
        have hge4' : 4 ≤ (st'.stP r s (!q)).val := hws'.2.2
        have hpc0 := inv.pcProd r s (!q)
        have hpc' := inv'.pcProd r s (!q)
        cases hstep with
        | @segment a pc _ _ atPC _ _ _ _ =>
          by_cases ha : a = prod r s (!q)
          · subst ha
            simp only [Function.update_self] at hpc'
            rw [atPC] at hpc0
            have hp2 : (st.stP r s (!q)).val = 2 := by
              generalize hpp : st.stP r s (!q) = pp at hpc0 hws0 hlt4
              fin_cases pp <;> simp [prodPC] at hpc0 hws0 hlt4 ⊢
            have hEq2 : st.stP r s (!q) = ⟨2, by decide⟩ := Fin.ext hp2
            rw [hEq2] at hpc0; simp [prodPC] at hpc0; subst hpc0
            rw [launch_prog_prod] at hpc'; simp [prodProg, Next.cursor] at hpc'
            generalize hpp' : st'.stP r s (!q) = pp' at hpc' hge4'
            fin_cases pp' <;> simp [prodPC, prodRmwEmit, prodSetEmit] at hpc' hge4'
          · simp only [Function.update_of_ne (Ne.symm ha)] at hpc'
            have := prodPC_inj' (hpc0.symm.trans hpc'); rw [← this] at hge4'; omega
        | @fire a e es k final0 vs0 atPC _ evs =>
          by_cases ha : a = prod r s (!q)
          · subst ha
            rw [atPC] at hpc0
            have hp3 : (st.stP r s (!q)).val = 3 := by
              generalize hpp : st.stP r s (!q) = pp at hpc0 hws0 hlt4
              fin_cases pp <;> simp [prodPC] at hpc0 hws0 hlt4 ⊢
            have hEq3 : st.stP r s (!q) = ⟨3, by decide⟩ := Fin.ext hp3
            rw [hEq3] at hpc0; simp [prodPC] at hpc0
            obtain ⟨rfl, rfl, _⟩ := hpc0
            obtain ⟨_, _, _, _, rfl, _⟩ := fireGroup_singleton_inv evs
            have hjSet : (c.history ++ [.issued (prod r s (!q)) (prodSetEmit r s (!q))])[c.history.length]? =
                some (.issued (prod r s (!q)) (prodSetEmit r s (!q))) := by simp
            have hup' := inv'.uniqPubSet c.history.length r s (!q) hjSet
            rw [hw'] at hup'
            have hEq : q = !q := Option.some.inj hup'.1
            cases q <;> simp at hEq
          · simp only [Function.update_of_ne (Ne.symm ha)] at hpc'
            have := prodPC_inj' (hpc0.symm.trans hpc'); rw [← this] at hge4'; omega
        | deliver _ _ _ _ _ _ _ =>
          have := prodPC_inj' (hpc0.symm.trans hpc'); rw [← this] at hge4'; omega
    | none =>
      have hcntLe : cntCount st r s ≤ 1 := by
        have h0 := inv.winnerNone r s hw0 Bool.false
        have h1 := inv.winnerNone r s hw0 Bool.true
        simp only [cntCount, Bool.not_false, Bool.not_true] at h0 h1 ⊢
        rcases h0 with h0 | h0 | ⟨h0a, h0b⟩ <;> rcases h1 with h1 | h1 | ⟨h1a, h1b⟩ <;>
          split_ifs <;> omega
      have hws' := inv'.winnerSome r s q hw'
      have hcntEq2 : cntCount st' r s = 2 := by
        cases q <;> simp only [cntCount, Bool.not_false, Bool.not_true] at hws' ⊢ <;> split_ifs <;> omega
      have hExRmw : ∃ q0, c'.history = c.history ++ [.issued (prod r s q0) (prodRmwEmit r s q0)] := by
        by_cases hlt0 : (st.stP r s q).val < 2
        · exact ⟨q, prod_crosses_two_is_rmw inv inv' hstep hlt0 hws'.1⟩
        · have hlt1 : (st.stP r s (!q)).val < 2 := by
            cases q <;> simp only [cntCount, Bool.not_false, Bool.not_true] at hcntLe hlt0 ⊢ <;>
              split_ifs at hcntLe <;> omega
          exact ⟨!q, prod_crosses_two_is_rmw inv inv' hstep hlt1 hws'.2.1⟩
      obtain ⟨q0, hHistRmw⟩ := hExRmw
      have hq0Eq : q0 = q := by
        by_contra hne
        have hq0Not : q0 = !q := by cases q <;> cases q0 <;> simp at hne ⊢
        subst hq0Not
        cases hstep with
        | segment _ _ _ _ _ =>
          have := List.append_cancel_left hHistRmw; cases this
        | deliver _ _ _ _ _ _ _ =>
          have := List.append_cancel_left hHistRmw; cases this
        | @fire a e es k final0 vs0 atPC _ evs =>
          have hes := waiting_es_eq_nil inv atPC; subst hes
          obtain ⟨_, _, _, hfire, rfl, rfl⟩ := fireGroup_singleton_inv evs
          have hIss := List.append_cancel_left hHistRmw
          simp only [List.cons.injEq, and_true, Occurrence.issued.injEq] at hIss
          obtain ⟨rfl, rfl⟩ := hIss
          have hpc0 := inv.pcProd r s (!q); rw [atPC] at hpc0
          have hp1 : (st.stP r s (!q)).val = 1 := by
            generalize hpp : st.stP r s (!q) = pp at hpc0
            fin_cases pp <;> simp [prodPC, prodRmwEmit, prodSetEmit] at hpc0 ⊢
          have hEq1 : st.stP r s (!q) = ⟨1, by decide⟩ := Fin.ext hp1
          rw [hEq1] at hpc0; simp [prodPC] at hpc0
          subst hpc0
          cases hfire with
          | update _ _ _ _ =>
            have hcnt1 : cntCount st r s = 1 := by
              have h1 : c.mem.cell (cntAddr r s) = .of .nat (cntCount st r s) := inv.cntCell r s
              have h2 : (w.put c.mem (cntAddr r s) (addOne (c.mem.cell (cntAddr r s)))).cell (cntAddr r s) =
                  .of .nat 2 := by
                rw [← hcntEq2]; exact inv'.cntCell r s
              rw [w.read_same, h1] at h2
              have h2' := congrArg (fun x => x.readAs .nat) h2
              change some (cntCount st r s + 1) = some 2 at h2'
              have h2'' := Option.some.inj h2'
              omega
            have hpc' := inv'.pcProd r s (!q)
            simp only [Function.update_self, inv.cntCell r s, hcnt1, prodAfterRmw, MemCell.of] at hpc'
            have hge4' := hws'.2.2
            generalize hpp' : st'.stP r s (!q) = pp' at hpc' hge4'
            fin_cases pp' <;> simp [prodPC] at hpc' hge4'
      rw [hq0Eq] at hHistRmw
      have hjNew : c'.history[c.history.length]? = some (.issued (prod r s q) (prodRmwEmit r s q)) := by
        rw [hHistRmw]; simp
      have hstQ1 : (st.stP r s q).val = 1 := by
        cases hstep with
        | segment _ _ _ _ _ => have := List.append_cancel_left hHistRmw; cases this
        | deliver _ _ _ _ _ _ _ => have := List.append_cancel_left hHistRmw; cases this
        | @fire a e es k final0 vs0 atPC _ evs =>
          have hes := waiting_es_eq_nil inv atPC; subst hes
          obtain ⟨_, _, _, _, rfl, _⟩ := fireGroup_singleton_inv evs
          have hIss := List.append_cancel_left hHistRmw
          simp only [List.cons.injEq, and_true, Occurrence.issued.injEq] at hIss
          obtain ⟨rfl, rfl⟩ := hIss
          have hpc0 := inv.pcProd r s q; rw [atPC] at hpc0
          generalize hpp : st.stP r s q = pp at hpc0
          fin_cases pp <;> simp [prodPC, prodRmwEmit, prodSetEmit] at hpc0 ⊢
      have hOthRmw : prodRmwed st r s (!q) := by
        have hpc0 := inv.pcProd r s (!q)
        have hpc' := inv'.pcProd r s (!q)
        cases hstep with
        | segment _ _ _ _ _ => have := List.append_cancel_left hHistRmw; cases this
        | deliver _ _ _ _ _ _ _ => have := List.append_cancel_left hHistRmw; cases this
        | @fire a e es k final0 vs0 atPC _ evs =>
          have hes := waiting_es_eq_nil inv atPC; subst hes
          obtain ⟨_, _, _, _, rfl, _⟩ := fireGroup_singleton_inv evs
          have hIss := List.append_cancel_left hHistRmw
          simp only [List.cons.injEq, and_true, Occurrence.issued.injEq] at hIss
          obtain ⟨rfl, _⟩ := hIss
          have hneA : prod r s (!q) ≠ prod r s q := fun h => by
            have := (prod_inj h).2.2; cases q <;> simp at this
          simp only [Function.update_of_ne hneA] at hpc'
          have hEq := prodPC_inj' (hpc0.symm.trans hpc')
          show 2 ≤ (st.stP r s (!q)).val
          rw [hEq]; exact hws'.2.1
      refine ⟨c.history.length, hjNew, fun q' => ?_⟩
      by_cases hqq : q' = q
      · rcases hqq.symm with rfl
        obtain ⟨iSelf, hiSelf⟩ := inv.histProdStore r s q (by simp [prodStored, hstQ1])
        have hiLt : iSelf < c.history.length := (List.getElem?_eq_some_iff.mp hiSelf).1
        exact ⟨iSelf, hMem hiSelf, fun p =>
          hb_of_programOrder (hMem hiSelf) hjNew hiLt rfl rfl⟩
      · have hq'Eq : q' = !q := by cases q <;> cases q' <;> simp at hqq ⊢
        subst hq'Eq
        obtain ⟨jOth, hjOth, iOth, hiOth, hhbOth⟩ := inv.histProdRmw r s (!q) hOthRmw
        have hiLt : iOth < jOth := (hhbOth (cntAddr r s)).toHB.lt
        have hjLt : jOth < c.history.length := (List.getElem?_eq_some_iff.mp hjOth).1
        refine ⟨iOth, hMem hiOth, fun p => ?_⟩
        have h1 : RingHB (launchOwnRank w vals) c'.history p iOth jOth :=
          hb_of_programOrder (hMem hiOth) (hMem hjOth) hiLt rfl rfl
        have hsync : SyncEdge (launchOwnRank w vals).reach p
            (prod r s (!q), (prodRmwEmit r s (!q)).event)
            (prod r s q, (prodRmwEmit r s q).event) :=
          ⟨.word (cntAddr r s), .atomic .gpu .acqRel, .atomic .gpu .acqRel,
            rfl, rfl, ⟨rfl, rfl, rfl, rfl⟩⟩
        have hrf : ReadsFrom c'.history jOth c.history.length (.word (cntAddr r s)) := by
          refine ⟨hjLt, ?_, by simp [Counter.IsBarrier]⟩
          intro m x _ h2 hm
          rw [hHistRmw, List.getElem?_append_left h2] at hm
          exact allowed_extendsRelease_cnt (inv.histAllowed m x hm)
        have h2 : RingHB (launchOwnRank w vals) c'.history p jOth c.history.length :=
          RingHB.rf hsync (by rw [hMem hjOth]; rfl) (by rw [hjNew]; rfl) rfl hrf
        exact h1.trans h2

private theorem ownRankHB_step_pubSet {w vals init st st' c ch c' occNew}
    (inv : InvAt w vals init st c) (ohb : OwnRankHB w vals st c.history)
    (hstep : step (launch w vals) c ch c') (inv' : InvAt w vals init st' c')
    (hHist : c'.history = c.history ++ [occNew])
    (r s : Fin 4) (hp' : pubDone st' r s) :
    ∃ q j, c'.history[j]? = some (.issued (prod r s q) (prodSetEmit r s q)) ∧
      ∀ q', ∃ i, c'.history[i]? = some (.segment (prod r s q') ∅ {inAddr r s q'}) ∧
        ∀ p, RingHB (launchOwnRank w vals) c'.history p i j := by
  have hApp : ∀ {p i j}, RingHB (launchOwnRank w vals) c.history p i j →
      RingHB (launchOwnRank w vals) c'.history p i j := fun h => by
    rw [hHist]; exact hb_append h
  have hMem : ∀ {j x}, c.history[j]? = some x → c'.history[j]? = some x := fun hj => by
    rw [hHist, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj
  by_cases hp : pubDone st r s
  · obtain ⟨q, j, hj, hprods⟩ := ohb.pubSet r s hp
    exact ⟨q, j, hMem hj, fun q' => let ⟨i, hi, hhb⟩ := hprods q'; ⟨i, hMem hi, fun p => hApp (hhb p)⟩⟩
  · obtain ⟨q, jSet, hjSet, _⟩ := inv'.histPubSet r s hp'
    rw [hHist] at hjSet
    rcases getElem?_append_singleton hjSet with ⟨_, hjOld⟩ | ⟨rfl, hOcc⟩
    · obtain ⟨hw0, h4⟩ := inv.uniqPubSet jSet r s q hjOld
      exact (hp ⟨q, hw0, h4⟩).elim
    · have hjNew : c'.history[c.history.length]? = some (.issued (prod r s q) (prodSetEmit r s q)) := by
        rw [hHist, ← hOcc]; simp
      have hstQ3 : (st.stP r s q).val = 3 := by
        cases hstep with
        | segment _ _ _ _ _ =>
          have := List.append_cancel_left hHist; rw [← hOcc] at this; cases this
        | deliver _ _ _ _ _ _ _ =>
          have := List.append_cancel_left hHist; rw [← hOcc] at this; cases this
        | @fire a e es k final0 vs0 atPC _ evs =>
          have hes := waiting_es_eq_nil inv atPC; subst hes
          obtain ⟨_, _, _, _, rfl, _⟩ := fireGroup_singleton_inv evs
          have hIss := List.append_cancel_left hHist
          rw [← hOcc] at hIss
          simp only [List.cons.injEq, and_true, Occurrence.issued.injEq] at hIss
          obtain ⟨rfl, rfl⟩ := hIss
          have hpc0 := inv.pcProd r s q; rw [atPC] at hpc0
          generalize hpp : st.stP r s q = pp at hpc0
          fin_cases pp <;> simp [prodPC, prodRmwEmit, prodSetEmit] at hpc0 ⊢
      have hwQ : st.winner r s = some q := by
        cases hw0 : st.winner r s with
        | none =>
          rcases inv.winnerNone r s hw0 q with h | h | ⟨h, _⟩ <;> omega
        | some q0 =>
          by_cases hEq : q0 = q
          · rw [hEq]
          · have hq0 : q0 = !q := by cases q <;> cases q0 <;> simp at hEq ⊢
            subst hq0
            have h4 := (inv.winnerSome r s (!q) hw0).2.2
            simp at h4; omega
      obtain ⟨jRmw, hjRmw, hprods⟩ := ohb.winnerRmw r s q hwQ
      have hjLt : jRmw < c.history.length := (List.getElem?_eq_some_iff.mp hjRmw).1
      refine ⟨q, c.history.length, hjNew, fun q' => ?_⟩
      obtain ⟨i, hi, hhb⟩ := hprods q'
      exact ⟨i, hMem hi, fun p =>
        (hApp (hhb p)).trans (hb_of_programOrder (hMem hjRmw) hjNew hjLt rfl rfl)⟩

private theorem ownRankHB_step_waitIn {w vals init st st' c ch c' occNew}
    (inv : InvAt w vals init st c) (ohb : OwnRankHB w vals st c.history)
    (hstep : step (launch w vals) c ch c') (inv' : InvAt w vals init st' c')
    (hHist : c'.history = c.history ++ [occNew])
    (r : Fin 4) (k : Fin 4) (hk' : waitInDonePh k ≤ (st'.stR r).val) :
    ∃ j, c'.history[j]? = some (.issued (ring r) (waitInEmit r (segOf r k))) ∧
      ∀ q', ∃ i, c'.history[i]? = some (.segment (prod r (segOf r k) q') ∅ {inAddr r (segOf r k) q'}) ∧
        ∀ p, RingHB (launchOwnRank w vals) c'.history p i j := by
  have hApp : ∀ {p i j}, RingHB (launchOwnRank w vals) c.history p i j →
      RingHB (launchOwnRank w vals) c'.history p i j := fun h => by
    rw [hHist]; exact hb_append h
  have hMem : ∀ {j x}, c.history[j]? = some x → c'.history[j]? = some x := fun hj => by
    rw [hHist, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj
  by_cases hk : waitInDonePh k ≤ (st.stR r).val
  · obtain ⟨j, hj, hprods⟩ := ohb.waitIn r k hk
    exact ⟨j, hMem hj, fun q' => let ⟨i, hi, hhb⟩ := hprods q'; ⟨i, hMem hi, fun p => hApp (hhb p)⟩⟩
  · have hpc0 := inv.pcRing r
    have hpc' := inv'.pcRing r
    cases hstep with
    | @segment a pc _ _ atPC _ _ _ _ =>
      by_cases ha : a = ring r
      · subst ha
        rw [atPC] at hpc0
        simp only [Function.update_self, launch_prog_ring] at hpc'
        obtain ⟨hStep, hEven⟩ := ringPC_step_even hpc0 hpc'
        fin_cases k <;> simp [waitInDonePh] at hk hk' <;> omega
      · simp only [Function.update_of_ne (Ne.symm ha)] at hpc'
        have hEq := ringPC_inj' (hpc0.symm.trans hpc'); rw [← hEq] at hk'; exact (hk hk').elim
    | deliver _ _ _ _ _ _ _ =>
      have hEq := ringPC_inj' (hpc0.symm.trans hpc'); rw [← hEq] at hk'; exact (hk hk').elim
    | @fire a e es kCont final0 vs0 atPC _ evs =>
      by_cases ha : a = ring r
      · subst ha
        rw [atPC] at hpc0
        simp only [Function.update_self] at hpc'
        have hStepWaitIn : final0.history = c.history ++ [.issued (ring r) (waitInEmit r (segOf r k))] ∧
            pubDone st r (segOf r k) := by
          generalize hpp : st.stR r = pp at hpc0 hk
          fin_cases pp <;> simp [ringPC] at hpc0
          all_goals
            obtain ⟨rfl, rfl, hkC⟩ := hpc0; subst hkC
            obtain ⟨_, _, _, hfire, rfl, rfl⟩ := fireGroup_singleton_inv evs
            generalize hq' : st'.stR r = q' at hpc' hk'
            fin_cases q' <;> simp [ringPC] at hpc'
          · have hk0 : k = ⟨0, by decide⟩ := by
              fin_cases k <;> simp [waitInDonePh] at hk hk' ⊢
            subst hk0
            cases hfire with
            | wait _ _ _ _ _ old hread henabled =>
              have hf := inv.inFlagCell r (segOf r ⟨0, by decide⟩)
              have hval : inFlagVal st r (segOf r ⟨0, by decide⟩) = old := by
                have hread' : (c.mem.cell (inFlagAddr r (segOf r ⟨0, by decide⟩))).readAs .nat = some old := hread
                rw [hf] at hread'; exact Option.some.inj hread'
              subst hval; simp [Cmp.holds] at henabled
              exact ⟨rfl, inFlagVal_eq_one_iff.mp henabled⟩
          · fin_cases k <;> simp [waitInDonePh] at hk hk'
          · have hk1 : k = ⟨1, by decide⟩ := by
              fin_cases k <;> simp [waitInDonePh] at hk hk' ⊢
            subst hk1
            cases hfire with
            | wait _ _ _ _ _ old hread henabled =>
              have hf := inv.inFlagCell r (segOf r ⟨1, by decide⟩)
              have hval : inFlagVal st r (segOf r ⟨1, by decide⟩) = old := by
                have hread' : (c.mem.cell (inFlagAddr r (segOf r ⟨1, by decide⟩))).readAs .nat = some old := hread
                rw [hf] at hread'; exact Option.some.inj hread'
              subst hval; simp [Cmp.holds] at henabled
              exact ⟨rfl, inFlagVal_eq_one_iff.mp henabled⟩
          · fin_cases k <;> simp [waitInDonePh] at hk hk'
          · fin_cases k <;> simp [waitInDonePh] at hk hk'
          · have hk2 : k = ⟨2, by decide⟩ := by
              fin_cases k <;> simp [waitInDonePh] at hk hk' ⊢
            subst hk2
            cases hfire with
            | wait _ _ _ _ _ old hread henabled =>
              have hf := inv.inFlagCell r (segOf r ⟨2, by decide⟩)
              have hval : inFlagVal st r (segOf r ⟨2, by decide⟩) = old := by
                have hread' : (c.mem.cell (inFlagAddr r (segOf r ⟨2, by decide⟩))).readAs .nat = some old := hread
                rw [hf] at hread'; exact Option.some.inj hread'
              subst hval; simp [Cmp.holds] at henabled
              exact ⟨rfl, inFlagVal_eq_one_iff.mp henabled⟩
          · fin_cases k <;> simp [waitInDonePh] at hk hk'
          · fin_cases k <;> simp [waitInDonePh] at hk hk'
          · have hk3 : k = ⟨3, by decide⟩ := by
              fin_cases k <;> simp [waitInDonePh] at hk hk' ⊢
            subst hk3
            cases hfire with
            | wait _ _ _ _ _ old hread henabled =>
              have hf := inv.inFlagCell r (segOf r ⟨3, by decide⟩)
              have hval : inFlagVal st r (segOf r ⟨3, by decide⟩) = old := by
                have hread' : (c.mem.cell (inFlagAddr r (segOf r ⟨3, by decide⟩))).readAs .nat = some old := hread
                rw [hf] at hread'; exact Option.some.inj hread'
              subst hval; simp [Cmp.holds] at henabled
              exact ⟨rfl, inFlagVal_eq_one_iff.mp henabled⟩
          · fin_cases k <;> simp [waitInDonePh] at hk hk'
        obtain ⟨hHistWI, hpub0⟩ := hStepWaitIn
        have hjNew : final0.history[c.history.length]? =
            some (.issued (ring r) (waitInEmit r (segOf r k))) := by
          rw [hHistWI]; simp
        obtain ⟨qW, jSet, hjSet, hprods⟩ := ohb.pubSet r (segOf r k) hpub0
        have hjLt : jSet < c.history.length := (List.getElem?_eq_some_iff.mp hjSet).1
        refine ⟨c.history.length, hjNew, fun q' => ?_⟩
        obtain ⟨i, hi, hhb⟩ := hprods q'
        refine ⟨i, hMem hi, fun p => ?_⟩
        have hsync : SyncEdge (launchOwnRank w vals).reach p
            (prod r (segOf r k) qW, (prodSetEmit r (segOf r k) qW).event)
            (ring r, (waitInEmit r (segOf r k)).event) :=
          ⟨.word (inFlagAddr r (segOf r k)), .atomic .gpu .release, .atomic .gpu .acquire,
            rfl, rfl, ⟨rfl, rfl, rfl, rfl⟩⟩
        have hrf : ReadsFrom final0.history jSet c.history.length (.word (inFlagAddr r (segOf r k))) := by
          refine ⟨hjLt, ?_, by simp [Counter.IsBarrier]⟩
          intro m x h1 h2 hm
          rw [hHistWI, List.getElem?_append_left h2] at hm
          refine allowed_extendsRelease_inFlag (inv.histAllowed m x hm) (fun q' heq => ?_)
          subst heq
          have hEq := inv.uniqPubSetEq jSet m r (segOf r k) qW q' hjSet hm
          omega
        exact (hApp (hhb p)).trans (RingHB.rf hsync (by rw [hMem hjSet]; rfl) (by rw [hjNew]; rfl) rfl hrf)
      · simp only [Function.update_of_ne (Ne.symm ha)] at hpc'
        have hEq := ringPC_inj' (hpc0.symm.trans hpc'); rw [← hEq] at hk'; exact (hk hk').elim

private theorem ownRankHB_step_k21 {w vals init st st' c ch c' occNew}
    (inv : InvAt w vals init st c) (ohb : OwnRankHB w vals st c.history)
    (hstep : step (launch w vals) c ch c') (inv' : InvAt w vals init st' c')
    (hHist : c'.history = c.history ++ [occNew])
    (r : Fin 4) (k : Fin 3) (hk' : k21DonePh k ≤ (st'.stR r).val) :
    let s := segOf r ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩
    let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                else {redAddr r s Bool.false, redAddr r s Bool.true}
    ∃ j sIdx dIdx,
      st'.xfer (fromRank r) k = .delivered sIdx dIdx ∧
      c'.history[j]? = some (.segment (ring r) {inAddr r s Bool.false, inAddr r s Bool.true,
        redAddr r s Bool.false, redAddr r s Bool.true} outR) ∧
      (∀ q', ∃ i, c'.history[i]? = some (.segment (prod r s q') ∅ {inAddr r s q'}) ∧
        ∀ p, RingHB (launchOwnRank w vals) c'.history p i j) ∧
      (∀ p, p.space = .global r.val → RingHB (launchOwnRank w vals) c'.history p dIdx j) := by
  have hApp : ∀ {p i j}, RingHB (launchOwnRank w vals) c.history p i j →
      RingHB (launchOwnRank w vals) c'.history p i j := fun h => by
    rw [hHist]; exact hb_append h
  have hMem : ∀ {j x}, c.history[j]? = some x → c'.history[j]? = some x := fun hj => by
    rw [hHist, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj
  by_cases hk : k21DonePh k ≤ (st.stR r).val
  · obtain ⟨j, sIdx, dIdx, hxf, hj, hprods, hdel⟩ := ohb.k21 r k hk
    have hd0 := (inv.histXferDeliv (fromRank r) k sIdx dIdx hxf).1
    have hxf' := inv'.uniqDeliv dIdx sIdx (fromRank r) k (hMem hd0)
    exact ⟨j, sIdx, dIdx, hxf', hMem hj,
      fun q' => let ⟨i, hi, hhb⟩ := hprods q'; ⟨i, hMem hi, fun p => hApp (hhb p)⟩,
      fun p hp => hApp (hdel p hp)⟩
  · obtain ⟨jK, sIdx', dIdx', hxf', hjK, _, _⟩ := inv'.histK21 r k hk'
    rw [hHist] at hjK
    rcases getElem?_append_singleton hjK with ⟨_, hjOld⟩ | ⟨rfl, hOcc⟩
    · exact (hk (inv.uniqK21 jK r k hjOld)).elim
    · have hjNew : c'.history[c.history.length]? =
          some (.segment (ring r)
            {inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
             inAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true,
             redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
             redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true}
            (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
             else {redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.false,
                   redAddr r (segOf r ⟨k.val + 1, by omega⟩) Bool.true})) := by
        rw [hHist, ← hOcc]; simp
      have hstR : (st.stR r).val = waitRedDonePh k := by
        have hpc0 := inv.pcRing r
        have hpc' := inv'.pcRing r
        cases hstep with
        | @fire a e es kCont final0 vs0 atPC _ evs =>
          have hes := waiting_es_eq_nil inv atPC; subst hes
          obtain ⟨_, _, _, _, rfl, _⟩ := fireGroup_singleton_inv evs
          have hIss := List.append_cancel_left hHist; rw [← hOcc] at hIss; cases hIss
        | deliver _ _ _ _ _ _ _ =>
          have hDel := List.append_cancel_left hHist; rw [← hOcc] at hDel; cases hDel
        | @segment a pc _ _ atPC _ _ _ _ =>
          have hSeg := List.append_cancel_left hHist
          rw [← hOcc] at hSeg
          simp only [List.cons.injEq, and_true, Occurrence.segment.injEq] at hSeg
          obtain ⟨rfl, _, _⟩ := hSeg
          rw [atPC] at hpc0
          simp only [Function.update_self, launch_prog_ring] at hpc'
          obtain ⟨hStep, _⟩ := ringPC_step_even hpc0 hpc'
          fin_cases k <;> simp [k21DonePh, waitRedDonePh] at hk hk' ⊢ <;> omega
      have hwiLe : waitInDonePh ⟨k.val + 1, by omega⟩ ≤ (st.stR r).val := by
        rw [hstR]; fin_cases k <;> simp [waitInDonePh, waitRedDonePh]
      obtain ⟨jWI, hjWI, hprodsWI⟩ := ohb.waitIn r ⟨k.val + 1, by omega⟩ hwiLe
      have hjWILt : jWI < c.history.length := (List.getElem?_eq_some_iff.mp hjWI).1
      obtain ⟨jWR, sIdx0, dIdx0, hxf0, hd0, hjWR, hhbWR⟩ :=
        waitRed_ownRank_of_inv inv r k (by rw [hstR])
      have hjWRLt : jWR < c.history.length := (List.getElem?_eq_some_iff.mp hjWR).1
      have hxf0' : st'.xfer (fromRank r) k = .delivered sIdx0 dIdx0 :=
        inv'.uniqDeliv dIdx0 sIdx0 (fromRank r) k (hMem hd0)
      refine ⟨c.history.length, sIdx0, dIdx0, hxf0', hjNew, fun q' => ?_, fun p hp => ?_⟩
      · obtain ⟨i, hi, hhb⟩ := hprodsWI q'
        exact ⟨i, hMem hi, fun p =>
          (hApp (hhb p)).trans (hb_of_programOrder (hMem hjWI) hjNew hjWILt rfl rfl)⟩
      · exact (hApp (hhbWR p hp)).trans (hb_of_programOrder (hMem hjWR) hjNew hjWRLt rfl rfl)

private theorem ownRankHB_step_put0 {w vals init st st' c ch c' occNew}
    (inv : InvAt w vals init st c) (ohb : OwnRankHB w vals st c.history)
    (hstep : step (launch w vals) c ch c') (inv' : InvAt w vals init st' c')
    (hHist : c'.history = c.history ++ [occNew])
    (r : Fin 4) (sIdx : Nat)
    (h0' : st'.xfer r ⟨0, by decide⟩ = .inFlight sIdx ∨
      ∃ dIdx, st'.xfer r ⟨0, by decide⟩ = .delivered sIdx dIdx) :
    ∀ q', ∃ i, c'.history[i]? = some (.segment (prod r (segOf r ⟨0, by decide⟩) q') ∅ {inAddr r (segOf r ⟨0, by decide⟩) q'}) ∧
      ∀ p, RingHB (launchOwnRank w vals) c'.history p i sIdx := by
  have hApp : ∀ {p i j}, RingHB (launchOwnRank w vals) c.history p i j →
      RingHB (launchOwnRank w vals) c'.history p i j := fun h => by
    rw [hHist]; exact hb_append h
  have hMem : ∀ {j x}, c.history[j]? = some x → c'.history[j]? = some x := fun hj => by
    rw [hHist, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hj).1]; exact hj
  by_cases h0 : st.xfer r ⟨0, by decide⟩ = .inFlight sIdx ∨
      ∃ dIdx, st.xfer r ⟨0, by decide⟩ = .delivered sIdx dIdx
  · intro q'
    obtain ⟨i, hi, hhb⟩ := ohb.put0 r sIdx h0 q'
    exact ⟨i, hMem hi, fun p => hApp (hhb p)⟩
  · obtain ⟨hsIdx, _, _⟩ := inv'.histXferInit r ⟨0, by decide⟩ sIdx h0'
    rw [hHist] at hsIdx
    rcases getElem?_append_singleton hsIdx with ⟨_, hsOld⟩ | ⟨rfl, hOcc⟩
    · exact (h0 (inv.uniqInit sIdx r ⟨0, by decide⟩ hsOld)).elim
    · have hjNew : c'.history[c.history.length]? = some (.issued (ring r) (putEmit r ⟨0, by decide⟩)) := by
        rw [hHist, ← hOcc]; simp
      have hstR3 : (st.stR r).val = 3 := by
        cases hstep with
        | segment _ _ _ _ _ =>
          have hSeg := List.append_cancel_left hHist; rw [← hOcc] at hSeg; cases hSeg
        | deliver _ _ _ _ _ _ _ =>
          have hDel := List.append_cancel_left hHist; rw [← hOcc] at hDel; cases hDel
        | @fire a e es kCont final0 vs0 atPC _ evs =>
          have hes := waiting_es_eq_nil inv atPC; subst hes
          obtain ⟨_, _, _, _, rfl, _⟩ := fireGroup_singleton_inv evs
          have hIss := List.append_cancel_left hHist
          rw [← hOcc] at hIss
          simp only [List.cons.injEq, and_true, Occurrence.issued.injEq] at hIss
          obtain ⟨rfl, rfl⟩ := hIss
          have hpc0 := inv.pcRing r; rw [atPC] at hpc0
          generalize hpp : st.stR r = pp at hpc0
          fin_cases pp <;>
            first
            | (simp [ringPC] at hpc0; rfl)
            | (fin_cases r <;> simp [ringPC, waitInEmit, waitRedEmit, putEmit, segOf, inFlagAddr,
                redFlagAddr, ringTransfer, toRank, inAddr, redAddr, inReg, redReg] at hpc0)
      obtain ⟨jWI, hjWI, hprodsWI⟩ := ohb.waitIn r ⟨0, by decide⟩ (by simp [waitInDonePh, hstR3])
      have hjWILt : jWI < c.history.length := (List.getElem?_eq_some_iff.mp hjWI).1
      intro q'
      obtain ⟨i, hi, hhb⟩ := hprodsWI q'
      exact ⟨i, hMem hi, fun p =>
        (hApp (hhb p)).trans (hb_of_programOrder (hMem hjWI) hjNew hjWILt rfl rfl)⟩

private theorem ownRankHB_step {w vals init st st' c ch c'}
    (inv : InvAt w vals init st c) (ohb : OwnRankHB w vals st c.history)
    (hstep : step (launch w vals) c ch c') (inv' : InvAt w vals init st' c') :
    OwnRankHB w vals st' c'.history := by
  obtain ⟨occNew, hHist⟩ := step_history_singleton inv hstep
  exact {
    winnerRmw := ownRankHB_step_winnerRmw inv ohb hstep inv' hHist
    pubSet := ownRankHB_step_pubSet inv ohb hstep inv' hHist
    waitIn := ownRankHB_step_waitIn inv ohb hstep inv' hHist
    k21 := ownRankHB_step_k21 inv ohb hstep inv' hHist
    put0 := ownRankHB_step_put0 inv ohb hstep inv' hHist
  }

private theorem run_inv_ownRank {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launchOwnRank w vals) ((launchOwnRank w vals).initial init) sched final) :
    ∃ st, InvAt w vals init st final ∧ OwnRankHB w vals st final.history := by
  have go : ∀ {c1 c2 cs} {st1},
      InvAt w vals init st1 c1 → OwnRankHB w vals st1 c1.history →
      Run (launch w vals) c1 cs c2 →
      ∃ st2, InvAt w vals init st2 c2 ∧ OwnRankHB w vals st2 c2.history := by
    intro c1 c2 cs st1 inv1 ohb1 r
    induction r generalizing st1 with
    | nil => exact ⟨st1, inv1, ohb1⟩
    | cons stp _ ih =>
      obtain ⟨stMid, invMid⟩ := inv_step inv1 stp
      exact ih invMid (ownRankHB_step inv1 ohb1 stp invMid)
  have ohb0 : OwnRankHB w vals initInvState ((launch w vals).initial init).history := {
    winnerRmw := fun _ _ _ h => by simp [initInvState] at h
    pubSet := fun _ _ h => by rcases h with ⟨_, h, _⟩; simp [initInvState] at h
    waitIn := fun _ k h => by fin_cases k <;> simp [initInvState, waitInDonePh] at h
    k21 := fun _ k h => by fin_cases k <;> simp [initInvState, k21DonePh] at h
    put0 := fun _ _ h => by rcases h with h | ⟨_, h⟩ <;> simp [initInvState] at h
  }
  exact go (init_inv w vals init hClr hEnv) ohb0 (run_withReach.mp run)

private theorem mem_complete_ringTransfer_accesses_or {r' : Fin 4} {h' : Fin 3} {ak : AccessKind}
    {p : Addr} {m : Mode} (h : (ak, p, m) ∈ (Event.complete (ringTransfer r' h')).accesses) :
    (ak = .store ∧ m = .plain ∧
      (p = redAddr (toRank r') (segOf r' ⟨h'.val, by omega⟩) Bool.false ∨
       p = redAddr (toRank r') (segOf r' ⟨h'.val, by omega⟩) Bool.true)) ∨
    (ak = .load ∧ m = .plain ∧
      ((h'.val = 0 ∧ (p = inAddr r' (segOf r' ⟨0, by decide⟩) Bool.false ∨
                      p = inAddr r' (segOf r' ⟨0, by decide⟩) Bool.true)) ∨
       (h'.val ≠ 0 ∧ (p = redAddr r' (segOf r' ⟨h'.val, by omega⟩) Bool.false ∨
                      p = redAddr r' (segOf r' ⟨h'.val, by omega⟩) Bool.true)))) ∨
    (ak = .store ∧ m = .shmem .release ∧
      p = redFlagAddr (toRank r') (segOf r' ⟨h'.val, by omega⟩)) := by
  simp only [Event.accesses, ringTransfer, List.mem_append, List.mem_map,
    List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at h
  rcases h with (⟨p', hp', rfl, rfl, rfl⟩ | hsrc) | hcomp
  · exact Or.inl ⟨rfl, rfl, hp'⟩
  · simp only [↓reduceIte, List.mem_map, Prod.mk.injEq] at hsrc
    by_cases h0 : h'.val = 0
    · simp only [h0, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hsrc
      obtain ⟨p', hp', rfl, rfl, rfl⟩ := hsrc
      exact Or.inr (Or.inl ⟨rfl, rfl, Or.inl ⟨h0, by simpa [h0] using hp'⟩⟩)
    · simp only [h0, ↓reduceIte, List.mem_cons, List.not_mem_nil, or_false] at hsrc
      obtain ⟨p', hp', rfl, rfl, rfl⟩ := hsrc
      exact Or.inr (Or.inl ⟨rfl, rfl, Or.inr ⟨h0, hp'⟩⟩)
  · simp [Bump.accesses] at hcomp
    obtain ⟨rfl, rfl, rfl⟩ := hcomp
    exact Or.inr (Or.inr ⟨rfl, rfl, rfl⟩)

private theorem or5' {A B C D E : Prop} (h : E) : A ∨ B ∨ C ∨ D ∨ E := by tauto

private theorem allowed_access_cases_or {occ : Occurrence} {p : Addr} {ak : AccessKind} {m : Mode}
    (hall : AllowedOcc occ) (hacc : occ.access p ak m) :
    (∃ (r s : Fin 4) (q : Bool), p = inAddr r s q ∧ ak = .store ∧ m = .plain ∧
      occ = .segment (prod r s q) ∅ {inAddr r s q}) ∨
    (∃ (r s : Fin 4) (q : Bool) (k : Fin 3), p = inAddr r s q ∧ s = segOf r ⟨k.val + 1, by omega⟩ ∧
      ak = .load ∧ m = .plain ∧
      occ = .segment (ring r)
        {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
        (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r s Bool.false, redAddr r s Bool.true})) ∨
    (∃ (r s : Fin 4) (q : Bool) (sIdx : Nat), p = inAddr r s q ∧ s = segOf r ⟨0, by decide⟩ ∧
      ak = .load ∧ m = .plain ∧
      occ = .delivered (ring r) (ringTransfer r ⟨0, by decide⟩) sIdx) ∨
    (∃ (r s : Fin 4) (q : Bool) (k : Fin 3) (sIdx : Nat), p = redAddr r s q ∧ s = segOf r ⟨k.val + 1, by omega⟩ ∧
      ak = .store ∧ m = .plain ∧
      occ = .delivered (ring (fromRank r)) (ringTransfer (fromRank r) k) sIdx) ∨
    (∃ (r s : Fin 4) (q : Bool) (k : Fin 3), p = redAddr r s q ∧ s = segOf r ⟨k.val + 1, by omega⟩ ∧
      (ak = .load ∨ (ak = .store ∧ k.val ≠ 2)) ∧ m = .plain ∧
      occ = .segment (ring r)
        {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
        (if k.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r s Bool.false, redAddr r s Bool.true})) ∨
    (∃ (r s : Fin 4) (q : Bool) (k : Fin 2) (sIdx : Nat), p = redAddr r s q ∧ s = segOf r ⟨k.val + 1, by omega⟩ ∧
      ak = .load ∧ m = .plain ∧
      occ = .delivered (ring r) (ringTransfer r ⟨k.val + 1, by omega⟩) sIdx) ∨
    (∃ (r : Fin 4) (q : Bool), p = outAddr r q ∧ ak = .store ∧ m = .plain ∧
      occ = .segment (ring r)
        {inAddr r r Bool.false, inAddr r r Bool.true, redAddr r r Bool.false, redAddr r r Bool.true}
        {outAddr r Bool.false, outAddr r Bool.true}) ∨
    (∃ r s o, (p = cntAddr r s ∨ p = inFlagAddr r s) ∧ m = .atomic .gpu o ∧ occ.owner.rankOf = r.val) ∨
    (∃ r s o, p = redFlagAddr r s ∧ m = .shmem o) := by
  rcases hall with ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ | ⟨r', s', q', rfl⟩ |
      ⟨r', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', k', rfl⟩ | ⟨r', h', rfl⟩ | ⟨r', h', sI, rfl⟩
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
    exact Or.inl ⟨r', s', q', hacc, rfl, rfl, rfl⟩
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
  · simp [Occurrence.access, prodRmwEmit, Event.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', s', .acqRel, Or.inl rfl, rfl, rfl⟩)))))))
  · simp [Occurrence.access, prodSetEmit, Event.accesses, Bump.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', s', .release, Or.inr rfl, rfl, rfl⟩)))))))
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
  · cases ak <;> cases m <;> simp [Occurrence.access] at hacc
    · rcases hacc with rfl | rfl | rfl | rfl
      · exact Or.inr (Or.inl ⟨r', _, Bool.false, k', rfl, rfl, rfl, rfl, rfl⟩)
      · exact Or.inr (Or.inl ⟨r', _, Bool.true, k', rfl, rfl, rfl, rfl, rfl⟩)
      · exact or5' (Or.inl ⟨r', _, Bool.false, k', rfl, rfl, Or.inl rfl, rfl, rfl⟩)
      · exact or5' (Or.inl ⟨r', _, Bool.true, k', rfl, rfl, Or.inl rfl, rfl, rfl⟩)
    · by_cases hk2 : k'.val = 2
      · have hkEq : k' = ⟨2, by decide⟩ := Fin.ext hk2
        subst hkEq
        have hs3 : segOf r' 3 = r' := segOf_three r'
        simp only [↓reduceIte, Set.mem_insert_iff, Set.mem_singleton_iff] at hacc
        rcases hacc with rfl | rfl
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', Bool.false, rfl, rfl, rfl, by simp [hs3]⟩))))))
        · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', Bool.true, rfl, rfl, rfl, by simp [hs3]⟩))))))
      · rw [if_neg hk2] at hacc
        rcases hacc with rfl | rfl
        · exact or5' (Or.inl ⟨r', _, Bool.false, k', rfl, rfl, Or.inr ⟨rfl, hk2⟩, rfl, rfl⟩)
        · exact or5' (Or.inl ⟨r', _, Bool.true, k', rfl, rfl, Or.inr ⟨rfl, hk2⟩, rfl, rfl⟩)
  · simp [Occurrence.access, waitInEmit, Event.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', segOf r' k', .acquire, Or.inr rfl, rfl, rfl⟩)))))))
  · simp [Occurrence.access, waitRedEmit, Event.accesses] at hacc
    obtain ⟨_, rfl, rfl⟩ := hacc
    exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r', _, .acquire, rfl, rfl⟩)))))))
  · simp [Occurrence.access, putEmit, ringTransfer, Event.accesses] at hacc
  · rcases mem_complete_ringTransfer_accesses_or hacc with
        ⟨rfl, rfl, rfl | rfl⟩ | ⟨rfl, rfl, ⟨h0, rfl | rfl⟩ | ⟨hne0, rfl | rfl⟩⟩ | ⟨rfl, rfl, rfl⟩
    · have hfr : fromRank (toRank r') = r' := fromRank_toRank r'
      have hsEq : segOf r' ⟨h'.val, by omega⟩ = segOf (toRank r') ⟨h'.val + 1, by omega⟩ := by
        rw [← segOf_fromRank (toRank r') h', hfr]
      exact Or.inr (Or.inr (Or.inr (Or.inl ⟨toRank r', segOf r' ⟨h'.val, by omega⟩, Bool.false, h', sI,
        rfl, hsEq, rfl, rfl, by rw [hfr]⟩)))
    · have hfr : fromRank (toRank r') = r' := fromRank_toRank r'
      have hsEq : segOf r' ⟨h'.val, by omega⟩ = segOf (toRank r') ⟨h'.val + 1, by omega⟩ := by
        rw [← segOf_fromRank (toRank r') h', hfr]
      exact Or.inr (Or.inr (Or.inr (Or.inl ⟨toRank r', segOf r' ⟨h'.val, by omega⟩, Bool.true, h', sI,
        rfl, hsEq, rfl, rfl, by rw [hfr]⟩)))
    · have hh0 : h' = ⟨0, by decide⟩ := Fin.ext h0; subst hh0
      exact Or.inr (Or.inr (Or.inl ⟨r', _, Bool.false, sI, rfl, rfl, rfl, rfl, rfl⟩))
    · have hh0 : h' = ⟨0, by decide⟩ := Fin.ext h0; subst hh0
      exact Or.inr (Or.inr (Or.inl ⟨r', _, Bool.true, sI, rfl, rfl, rfl, rfl, rfl⟩))
    · have hkLt : h'.val - 1 < 2 := by have := h'.isLt; omega
      let k2 : Fin 2 := ⟨h'.val - 1, hkLt⟩
      have hhEq : h' = ⟨k2.val + 1, by omega⟩ := Fin.ext (by dsimp [k2]; omega)
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', _, Bool.false, k2, sI, rfl,
        by congr 1; exact Fin.ext (by dsimp [k2]; omega), rfl, rfl, by rw [← hhEq]⟩)))))
    · have hkLt : h'.val - 1 < 2 := by have := h'.isLt; omega
      let k2 : Fin 2 := ⟨h'.val - 1, hkLt⟩
      have hhEq : h' = ⟨k2.val + 1, by omega⟩ := Fin.ext (by dsimp [k2]; omega)
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', _, Bool.true, k2, sI, rfl,
        by congr 1; exact Fin.ext (by dsimp [k2]; omega), rfl, rfl, by rw [← hhEq]⟩)))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨toRank r', _, .release, rfl, rfl⟩)))))))

/-- Every reachable prefix of `launchOwnRank w vals` from `ClearedRingFlags ∧ RingK21Env` is
race-free at `reach := .ownRank` (zero `CountingEdge`s, zero `.atomic .sys` accesses). -/
theorem ring_drf_ownRank {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    DRF (launchOwnRank w vals) init := by
  intro sched final run
  obtain ⟨st, inv, ohb⟩ := run_inv_ownRank hClr hEnv run
  rintro ⟨i, j, x, y, p, k, k', m, m', hlt, hi, hj, hax, hay, hwr, hnotAt, hnotHB⟩
  have hcx := allowed_access_cases_or (inv.histAllowed i x hi) hax
  have hcy := allowed_access_cases_or (inv.histAllowed j y hj) hay
  have hInProdBeforeK21 : ∀ (r s : Fin 4) (q : Bool) (k2 : Fin 3) (i1 i2 : Nat),
      s = segOf r ⟨k2.val + 1, by omega⟩ →
      final.history[i1]? = some (.segment (prod r s q) ∅ {inAddr r s q}) →
      final.history[i2]? = some (.segment (ring r)
        {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
        (if k2.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r s Bool.false, redAddr r s Bool.true})) →
      HB (launchOwnRank w vals) final.history p i1 i2 := by
    intro r s q k2 i1 i2 hs h1 h2
    subst hs
    have hle := inv.uniqK21 i2 r k2 h2
    obtain ⟨jK, _, _, _, hjK, hprods, _⟩ := ohb.k21 r k2 hle
    have heq2 : i2 = jK := inv.uniqK21Eq i2 jK r k2 h2 hjK
    subst heq2
    obtain ⟨iP, hiP, hHB⟩ := hprods q
    have heq1 : i1 = iP := inv.uniqProdStoreEq i1 iP r _ q h1 hiP
    subst heq1; exact (hHB p).toHB
  have hInProdBeforeDel0 : ∀ (r s : Fin 4) (q : Bool) (sIdx i1 i2 : Nat),
      s = segOf r ⟨0, by decide⟩ →
      final.history[i1]? = some (.segment (prod r s q) ∅ {inAddr r s q}) →
      final.history[i2]? = some (.delivered (ring r) (ringTransfer r ⟨0, by decide⟩) sIdx) →
      HB (launchOwnRank w vals) final.history p i1 i2 := by
    intro r s q sIdx i1 i2 hs h1 h2
    subst hs
    have hdel := inv.uniqDeliv i2 sIdx r ⟨0, by decide⟩ h2
    obtain ⟨hd, hSD, _⟩ := inv.histXferDeliv r ⟨0, by decide⟩ sIdx i2 hdel
    obtain ⟨hsI, _, _⟩ := inv.histXferInit r ⟨0, by decide⟩ sIdx (Or.inr ⟨i2, hdel⟩)
    obtain ⟨iP, hiP, hHB⟩ := ohb.put0 r sIdx (Or.inr ⟨i2, hdel⟩) q
    have heq1 : i1 = iP := inv.uniqProdStoreEq i1 iP r _ q h1 hiP
    subst heq1
    have hltSD : sIdx < i2 := (hSD p).toHB.lt
    have hDelEdge : RingHB (launchOwnRank w vals) final.history p sIdx i2 :=
      hb_of_delivery hsI hd hltSD rfl
    exact ((hHB p).trans hDelEdge).toHB
  have hRedDelBeforeK21 : ∀ (r s : Fin 4) (k2 : Fin 3) (sIdx i1 i2 : Nat),
      s = segOf r ⟨k2.val + 1, by omega⟩ →
      p.space = .global r.val →
      final.history[i1]? = some (.delivered (ring (fromRank r)) (ringTransfer (fromRank r) k2) sIdx) →
      final.history[i2]? = some (.segment (ring r)
        {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
        (if k2.val = 2 then {outAddr r Bool.false, outAddr r Bool.true}
         else {redAddr r s Bool.false, redAddr r s Bool.true})) →
      HB (launchOwnRank w vals) final.history p i1 i2 := by
    intro r s k2 sIdx i1 i2 hs hpOwn h1 h2
    subst hs
    have hdel1 := inv.uniqDeliv i1 sIdx (fromRank r) k2 h1
    have hle2 := inv.uniqK21 i2 r k2 h2
    obtain ⟨jK, sI, dI, hxf, hjK, _, hHB⟩ := ohb.k21 r k2 hle2
    rw [hdel1] at hxf; cases hxf
    have heq2 : i2 = jK := inv.uniqK21Eq i2 jK r k2 h2 hjK
    subst heq2; exact (hHB p hpOwn).toHB
  have hRedK21BeforeDelOut : ∀ (r s : Fin 4) (k2 : Fin 2) (sIdx i1 i2 : Nat),
      s = segOf r ⟨k2.val + 1, by omega⟩ →
      final.history[i1]? = some (.segment (ring r)
        {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
        {redAddr r s Bool.false, redAddr r s Bool.true}) →
      final.history[i2]? = some (.delivered (ring r) (ringTransfer r ⟨k2.val + 1, by omega⟩) sIdx) →
      HB (launchOwnRank w vals) final.history p i1 i2 := by
    intro r s k2 sIdx i1 i2 hs h1 h2
    subst hs
    have hdel2 := inv.uniqDeliv i2 sIdx r ⟨k2.val + 1, by omega⟩ h2
    obtain ⟨hd, hInitDel, _⟩ := inv.histXferDeliv r ⟨k2.val + 1, by omega⟩ sIdx i2 hdel2
    obtain ⟨hsI, _, hk21⟩ := inv.histXferInit r ⟨k2.val + 1, by omega⟩ sIdx (Or.inr ⟨i2, hdel2⟩)
    obtain ⟨jK, hjK, hKInit⟩ := hk21 k2 rfl
    have hk2Ne2 : (⟨k2.val, by omega⟩ : Fin 3).val ≠ 2 := by have := k2.isLt; dsimp; omega
    have heq1 : i1 = jK := inv.uniqK21Eq i1 jK r ⟨k2.val, by omega⟩
      (by simpa [hk2Ne2] using h1) (by simpa [hk2Ne2] using hjK)
    subst heq1
    have h12 : RingHB (launchOwnRank w vals) final.history p i1 sIdx :=
      hb_of_programOrder hjK hsI (hKInit p).toHB.lt rfl rfl
    have h23 : RingHB (launchOwnRank w vals) final.history p sIdx i2 :=
      hb_of_delivery hsI hd (hInitDel p).toHB.lt rfl
    exact (h12.trans h23).toHB
  have hRedStageEq : ∀ (r : Fin 4) (k1 k2 : Fin 3),
      segOf r ⟨k1.val + 1, by omega⟩ = segOf r ⟨k2.val + 1, by omega⟩ → k1 = k2 := by
    intro r k1 k2 hs
    have hst := congrArg (stageOf r) hs
    rw [stageOf_segOf, stageOf_segOf] at hst
    exact Fin.ext (by have := congrArg Fin.val hst; simp at this; omega)
  rcases hcx with ⟨rx, sx, qx, hpX, rfl, rfl, rfl⟩ | ⟨rx, sx, qx, kx, hpX, hsX, rfl, rfl, rfl⟩ |
      ⟨rx, sx, qx, sIx, hpX, hsX, rfl, rfl, rfl⟩ | ⟨rx, sx, qx, kx, sIx, hpX, hsX, rfl, rfl, rfl⟩ |
      ⟨rx, sx, qx, kx, hpX, hsX, hakX, rfl, rfl⟩ | ⟨rx, sx, qx, kx, sIx, hpX, hsX, rfl, rfl, rfl⟩ |
      ⟨rx, qx, hpX, rfl, rfl, rfl⟩ | ⟨rx, sx, ox, hpX, rfl, hownX⟩ | ⟨rx, sx, ox, hpX, rfl⟩
  -- Case 1: prodStore (`inAddr`)
  · rcases hcy with ⟨ry, sy, qy, hpY, rfl, rfl, rfl⟩ | ⟨ry, sy, qy, ky, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨ry, sy, qy, sIy, hpY, hsY, rfl, rfl, rfl⟩ | ⟨ry, sy, qy, _, _, hpY, _, _, _, _⟩ |
        ⟨ry, sy, qy, _, hpY, _, _, _, _⟩ | ⟨ry, sy, qy, _, _, hpY, _, _, _, _⟩ |
        ⟨ry, qy, hpY, _, _, _⟩ | ⟨ry, sy, _, hpY, _, _⟩ | ⟨ry, sy, _, hpY, _⟩
    · obtain ⟨rfl, rfl, rfl⟩ := inAddr_inj (hpX.symm.trans hpY)
      exact Nat.ne_of_lt hlt (inv.uniqProdStoreEq i j rx sx qx hi hj)
    · obtain ⟨rfl, rfl, rfl⟩ := inAddr_inj (hpX.symm.trans hpY)
      exact hnotHB (hInProdBeforeK21 rx sx qx ky i j hsY hi hj)
    · obtain ⟨rfl, rfl, rfl⟩ := inAddr_inj (hpX.symm.trans hpY)
      exact hnotHB (hInProdBeforeDel0 rx sx qx sIy i j hsY hi hj)
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 2: K21 load of `inAddr`
  · rcases hcy with ⟨ry, sy, qy, hpY, rfl, rfl, rfl⟩ | ⟨_, _, _, _, _, _, rfl, _, _⟩ |
        ⟨_, _, _, _, _, _, rfl, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · obtain ⟨rfl, rfl, rfl⟩ := inAddr_inj (hpX.symm.trans hpY)
      have hji := (hInProdBeforeK21 rx sx qx kx j i hsX hj hi).lt; omega
    · simp [AccessKind.writes] at hwr
    · simp [AccessKind.writes] at hwr
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 3: stage-0 delivery load of `inAddr`
  · rcases hcy with ⟨ry, sy, qy, hpY, rfl, rfl, rfl⟩ | ⟨_, _, _, _, _, _, rfl, _, _⟩ |
        ⟨_, _, _, _, _, _, rfl, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · obtain ⟨rfl, rfl, rfl⟩ := inAddr_inj (hpX.symm.trans hpY)
      have hji := (hInProdBeforeDel0 rx sx qx sIx j i hsX hj hi).lt; omega
    · simp [AccessKind.writes] at hwr
    · simp [AccessKind.writes] at hwr
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 4: incoming delivery store to `redAddr`
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨ry, sy, qy, ky, sIy, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨ry, sy, qy, ky, hpY, hsY, _, rfl, rfl⟩ | ⟨ry, sy, qy, ky, sIy, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq := hRedStageEq rx kx ky (hsX.symm.trans hsY); subst hkEq
      have hd1 := inv.uniqDeliv i sIx (fromRank rx) kx hi
      have hd2 := inv.uniqDeliv j sIy (fromRank rx) kx hj
      rw [hd1] at hd2; cases hd2; omega
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq := hRedStageEq rx kx ky (hsX.symm.trans hsY); subst hkEq
      exact hnotHB (hRedDelBeforeK21 rx sx kx sIx i j hsX (by rw [hpX]; rfl) hi hj)
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq : kx = ⟨ky.val, by omega⟩ := hRedStageEq rx kx ⟨ky.val, by omega⟩ (hsX.symm.trans hsY)
      rw [hkEq] at hi hsX
      have hdel2 := inv.uniqDeliv j sIy rx ⟨ky.val + 1, by omega⟩ hj
      obtain ⟨_, _, hk21⟩ := inv.histXferInit rx ⟨ky.val + 1, by omega⟩ sIy (Or.inr ⟨j, hdel2⟩)
      obtain ⟨jK, hjK, _⟩ := hk21 ky rfl
      have hk2Ne2 : (⟨ky.val, by omega⟩ : Fin 3).val ≠ 2 := by have := ky.isLt; dsimp; omega
      have h1K := hRedDelBeforeK21 rx sx ⟨ky.val, by omega⟩ sIx i jK hsX (by rw [hpX]; rfl) hi (by simpa [hsX, hk2Ne2] using hjK)
      have hK2 := hRedK21BeforeDelOut rx sx ky sIy jK j hsY (by simpa [hsY] using hjK) hj
      exact hnotHB (h1K.trans hK2)
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 5: K21 access (read or write) to `redAddr`
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨ry, sy, qy, ky, sIy, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨ry, sy, qy, ky, hpY, hsY, _, rfl, rfl⟩ | ⟨ry, sy, qy, ky, sIy, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq := hRedStageEq rx kx ky (hsX.symm.trans hsY); subst hkEq
      have hji := (hRedDelBeforeK21 rx sx kx sIy j i hsX (by rw [hpX]; rfl) hj hi).lt; omega
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq := hRedStageEq rx kx ky (hsX.symm.trans hsY); subst hkEq
      subst hsX
      exact Nat.ne_of_lt hlt (inv.uniqK21Eq i j rx kx hi hj)
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq : kx = ⟨ky.val, by omega⟩ := hRedStageEq rx kx ⟨ky.val, by omega⟩ (hsX.symm.trans hsY)
      rw [hkEq] at hi hsX
      have hk2Ne2 : (⟨ky.val, by omega⟩ : Fin 3).val ≠ 2 := by have := ky.isLt; dsimp; omega
      exact hnotHB (hRedK21BeforeDelOut rx sx ky sIy i j hsY (by simpa [hk2Ne2] using hi) hj)
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 6: outgoing delivery load of `redAddr`
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨ry, sy, qy, ky, sIy, hpY, hsY, rfl, rfl, rfl⟩ |
        ⟨ry, sy, qy, ky, hpY, hsY, _, rfl, rfl⟩ | ⟨_, _, _, _, _, _, _, rfl, _, _⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redAddr _ _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq : ky = ⟨kx.val, by omega⟩ := hRedStageEq rx ky ⟨kx.val, by omega⟩ (hsY.symm.trans hsX)
      rw [hkEq] at hj hsY
      have hdel1 := inv.uniqDeliv i sIx rx ⟨kx.val + 1, by omega⟩ hi
      obtain ⟨_, _, hk21⟩ := inv.histXferInit rx ⟨kx.val + 1, by omega⟩ sIx (Or.inr ⟨i, hdel1⟩)
      obtain ⟨jK, hjK, _⟩ := hk21 kx rfl
      have hk2Ne2 : (⟨kx.val, by omega⟩ : Fin 3).val ≠ 2 := by have := kx.isLt; dsimp; omega
      have h2K := hRedDelBeforeK21 rx sx ⟨kx.val, by omega⟩ sIy j jK hsY (by rw [hpX]; rfl) hj (by simpa [hsY, hk2Ne2] using hjK)
      have hK1 := hRedK21BeforeDelOut rx sx kx sIx jK i hsX (by simpa [hsX] using hjK) hi
      have hji := (h2K.trans hK1).lt; omega
    · obtain ⟨rfl, rfl, rfl⟩ := redAddr_inj (hpX.symm.trans hpY)
      have hkEq : ky = ⟨kx.val, by omega⟩ := hRedStageEq rx ky ⟨kx.val, by omega⟩ (hsY.symm.trans hsX)
      rw [hkEq] at hj hsY
      have hk2Ne2 : (⟨kx.val, by omega⟩ : Fin 3).val ≠ 2 := by have := kx.isLt; dsimp; omega
      have hji := (hRedK21BeforeDelOut rx sx kx sIx j i hsX (by simpa [hk2Ne2] using hj) hi).lt; omega
    · simp [AccessKind.writes] at hwr
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
    · rcases hpY with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 7: stage-3 K21 store to `outAddr`
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨ry, qy, hpY, rfl, rfl, rfl⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, hpY, _⟩
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_outAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · obtain ⟨rfl, rfl⟩ := outAddr_inj (hpX.symm.trans hpY)
      have hs3 : segOf rx 3 = rx := segOf_three rx
      have heq := inv.uniqK21Eq i j rx ⟨2, by decide⟩
        (by simpa [hs3] using hi) (by simpa [hs3] using hj)
      omega
    · rcases hpY with h1 | h2
      · exact (outAddr_ne_cntAddr _ _ _ _ (hpX.symm.trans h1)).elim
      · exact (outAddr_ne_inFlagAddr _ _ _ _ (hpX.symm.trans h2)).elim
    · exact (outAddr_ne_redFlagAddr _ _ _ _ (hpX.symm.trans hpY)).elim
  -- Case 8: GPU atomic access to `cntAddr` or `inFlagAddr`
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨ry, sy, oy, hpY, rfl, hownY⟩ | ⟨_, _, _, hpY, _⟩
    · rcases hpX with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (inAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (inAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (redAddr_ne_cntAddr _ _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (redAddr_ne_inFlagAddr _ _ _ _ _ (hpY.symm.trans h2)).elim
    · rcases hpX with h1 | h2
      · exact (outAddr_ne_cntAddr _ _ _ _ (hpY.symm.trans h1)).elim
      · exact (outAddr_ne_inFlagAddr _ _ _ _ (hpY.symm.trans h2)).elim
    · have hrEq : rx = ry := by
        rcases hpX with h1 | h2 <;> rcases hpY with h3 | h4
        · exact (cntAddr_inj (h1.symm.trans h3)).1
        · exact (cntAddr_ne_inFlagAddr _ _ _ _ (h1.symm.trans h4)).elim
        · exact (cntAddr_ne_inFlagAddr _ _ _ _ (h3.symm.trans h2)).elim
        · exact (inFlagAddr_inj (h2.symm.trans h4)).1
      subst hrEq
      exact hnotAt ⟨by simp [Scope.covers, hownX, hownY], by simp [Scope.covers, hownX, hownY]⟩
    · rcases hpX with h1 | h2
      · exact (cntAddr_ne_redFlagAddr _ _ _ _ (h1.symm.trans hpY)).elim
      · exact (inFlagAddr_ne_redFlagAddr _ _ _ _ (h2.symm.trans hpY)).elim
  -- Case 9: SHMEM access to `redFlagAddr`
  · rcases hcy with ⟨_, _, _, hpY, _, _, _⟩ | ⟨_, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, _, _, hpY, _, _, _, _⟩ | ⟨_, _, _, _, _, hpY, _, _, _, _⟩ |
        ⟨_, _, hpY, _, _, _⟩ | ⟨_, _, _, hpY, _, _⟩ | ⟨_, _, _, _, rfl⟩
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (inAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (redAddr_ne_redFlagAddr _ _ _ _ _ (hpY.symm.trans hpX)).elim
    · exact (outAddr_ne_redFlagAddr _ _ _ _ (hpY.symm.trans hpX)).elim
    · rcases hpY with h1 | h2
      · exact (cntAddr_ne_redFlagAddr _ _ _ _ (h1.symm.trans hpX)).elim
      · exact (inFlagAddr_ne_redFlagAddr _ _ _ _ (h2.symm.trans hpX)).elim
    · exact hnotAt trivial

/-! ## Section 5: Auxiliary own-rank `HB` theorems (same-rank and per-hop) -/

/-- Auxiliary (not a sign candidate): on every completed schedule of `launchOwnRank w vals`,
each rank `s`'s own producer store (`prod s s q`) happens-before `ring s`'s final K21 output
write for every cell `p` (via intra-rank GPU-scope atomics and program order). -/
theorem ring_same_rank_hb_ownRank {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launchOwnRank w vals) ((launchOwnRank w vals).initial init) sched final)
    (done_ : Complete final) :
    ∀ (s : Fin 4) (q : Bool),
      ∃ (iProd iOut : Nat),
        iProd < iOut ∧
        final.history[iProd]? = some (.segment (prod s s q) ∅ {inAddr s s q}) ∧
        final.history[iOut]? = some (.segment (ring s)
          {inAddr s s Bool.false, inAddr s s Bool.true, redAddr s s Bool.false, redAddr s s Bool.true}
          {outAddr s Bool.false, outAddr s Bool.true}) ∧
        ∀ p : Addr, HB (launchOwnRank w vals) final.history p iProd iOut := by
  obtain ⟨st, inv, ohb⟩ := run_inv_ownRank hClr hEnv run
  intro s q
  have hpcS := inv.pcRing s
  rw [done_.1 (ring s)] at hpcS
  have hph21 : (st.stR s).val = 21 := by
    generalize hstS : st.stR s = pS at hpcS
    fin_cases pS <;> simp [ringPC] at hpcS ⊢
  obtain ⟨jOut, _, _, _, hjOut, hprods, _⟩ := ohb.k21 s ⟨2, by decide⟩ (by simp [k21DonePh, hph21])
  have hs3 : segOf s ⟨(⟨2, by decide⟩ : Fin 3).val + 1, by omega⟩ = s := segOf_three s
  simp only [hs3, ↓reduceIte] at hjOut hprods
  obtain ⟨iProd, hiProd, hHB⟩ := hprods q
  exact ⟨iProd, jOut, (hHB (outAddr s q)).toHB.lt, hiProd, hjOut, fun p => (hHB p).toHB⟩

/-- Auxiliary (not a sign candidate): on every completed schedule of `launchOwnRank w vals`,
each ring hop's incoming transfer delivery (`fromRank r → r` at stage `k`) happens-before
`ring r`'s stage-`(k + 1)` K21 segment for every cell `p` on `r`'s own rank (`p.space = .global r.val`). -/
theorem ring_hop_hb_ownRank {w vals init sched final}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (run : Run (launchOwnRank w vals) ((launchOwnRank w vals).initial init) sched final)
    (done_ : Complete final) :
    ∀ (r : Fin 4) (k : Fin 3),
      let s := segOf r ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩
      let outR := if k.val = 2 then ({outAddr r Bool.false, outAddr r Bool.true} : Set Addr)
                  else {redAddr r s Bool.false, redAddr r s Bool.true}
      ∃ (sIdx dIdx jK : Nat),
        dIdx < jK ∧
        final.history[dIdx]? = some (.delivered (ring (fromRank r)) (ringTransfer (fromRank r) k) sIdx) ∧
        final.history[jK]? = some (.segment (ring r)
          {inAddr r s Bool.false, inAddr r s Bool.true, redAddr r s Bool.false, redAddr r s Bool.true}
          outR) ∧
        ∀ p : Addr, p.space = .global r.val → HB (launchOwnRank w vals) final.history p dIdx jK := by
  obtain ⟨st, inv, ohb⟩ := run_inv_ownRank hClr hEnv run
  intro r k
  have hpcR := inv.pcRing r
  rw [done_.1 (ring r)] at hpcR
  have hph21 : (st.stR r).val = 21 := by
    generalize hstR : st.stR r = pR at hpcR
    fin_cases pR <;> simp [ringPC] at hpcR ⊢
  have hkLe : k21DonePh k ≤ (st.stR r).val := by
    rw [hph21]; fin_cases k <;> simp [k21DonePh]
  obtain ⟨jK, sIdx, dIdx, hxf, hjK, _, hHB⟩ := ohb.k21 r k hkLe
  obtain ⟨hd, _, _⟩ := inv.histXferDeliv (fromRank r) k sIdx dIdx hxf
  exact ⟨sIdx, dIdx, jK, (hHB (redAddr r (segOf r ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩) Bool.false) rfl).toHB.lt,
    hd, hjK, fun p hp => (hHB p hp).toHB⟩

/-! ## Section 6: Seven `ownRank` companion candidate theorems (beside signed rows 179–185) -/

/-- Candidate companion sitting beside signed row 179 (`RingHandoff.ring_gemm_reduce_scatter`),
at `reach := .ownRank`: every completed schedule of `launchOwnRank` computes the signed S7
real-valued `gemmReduceScatter` on all 4 ranks and both columns plus untouched-cell frame
(dtype-erased S3 real semantics; no floating-point rounding claim). -/
theorem ring_gemm_reduce_scatter_ownRank {K : Nat} (w : CellWrites)
    (A : RankTensor 4 (TileIndex [4 * 1, K]))
    (B : RankTensor 4 (TileIndex [K, 2]))
    (init : DistState)
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    {sched final}
    (run : Run (launchOwnRank w (fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit)))
      ((launchOwnRank w (fun p s q => gemm (A p) (B p) (finProdFinEquiv (s, ⟨0, by decide⟩), colFin q, PUnit.unit))).initial init)
      sched final)
    (done_ : Complete final) :
    (∀ (r : Fin 4) (q : Bool),
      final.mem.cell (outAddr r q) =
        .of .bf16 (some (gemmReduceScatter (fun r' _ => ringOrder r') A B r (⟨0, by decide⟩, colFin q, PUnit.unit))) ∧
      final.mem.cell (outAddr r q) =
        .of .bf16 (some (∑ p : Fin 4, ∑ k : Fin K,
          A p (finProdFinEquiv (r, ⟨0, by decide⟩), k, PUnit.unit) *
            B p (k, colFin q, PUnit.unit)))) ∧
    (∀ p, ¬ WrittenByRing p → final.mem.cell p = init.cell p) :=
  ring_gemm_reduce_scatter w A B init hClr hEnv (run_withReach.mp run) done_

/-- Candidate companion sitting beside signed row 180 (`RingHandoff.ring_implements_all`),
at `reach := .ownRank`: full `ImplementsAll` judgment (`SoundLaunch`, `DRF`, fault freedom,
S7 `ringOrder` outputs, untouched-cell frame, and same-rank producer-to-K21 `HB`), carrying
widened A24 (`t08_ring_wait_acquire`) as an explicit premise (owner list 45 item 12 D1 (a);
no proof step uses its content). Per owner list 45 item 12 D2 (a), keeps the same-rank
happens-before half (`r' = s`, proved via `ring_same_rank_hb_ownRank`) directly as the 3rd
postcondition conjunct, omitting only the cross-rank `r' ≠ s` part of signed row 180 (not
proved at `.ownRank`: `Mode.Pairs .ownRank` restricts each `.shmem` edge to cells of the
acquiring rank, so the row-180 proof route does not carry over; per-hop own-rank `HB` holds
separately in `ring_hop_hb_ownRank`). -/
theorem ring_implements_all_ownRank {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (_hA24 : Assumption.t08_ring_wait_acquire) :
    ImplementsAll (launchOwnRank w vals) init
      (fun f =>
        (∀ (r : Fin 4) (q : Bool),
          f.mem.cell (outAddr r q) = .of .bf16 (some ((ringOrder r).eval (fun p => vals p r q)))) ∧
        (∀ p, ¬ WrittenByRing p → f.mem.cell p = init.cell p) ∧
        (∀ (s : Fin 4) (q : Bool),
          ∃ (iProd iOut : Nat),
            iProd < iOut ∧
            f.history[iProd]? = some (.segment (prod s s q) ∅ {inAddr s s q}) ∧
            f.history[iOut]? = some (.segment (ring s)
              {inAddr s s Bool.false, inAddr s s Bool.true, redAddr s s Bool.false, redAddr s s Bool.true}
              {outAddr s Bool.false, outAddr s Bool.true}) ∧
            ∀ p : Addr, HB (launchOwnRank w vals) f.history p iProd iOut)) := by
  refine ⟨⟨sound_launch_ownRank w vals, ring_drf_ownRank hClr hEnv,
      fun _ _ run => ring_no_fault_ownRank hClr hEnv run⟩,
    fun _ _ run done_ => ?_⟩
  obtain ⟨hOut, hFrame⟩ := ring_post_ownRank hClr hEnv run done_
  exact ⟨hOut, hFrame, ring_same_rank_hb_ownRank hClr hEnv run done_⟩

/-- Candidate companion sitting beside signed row 182 (`RingHandoff.ring_can_complete_from_every_prefix`),
at `reach := .ownRank`: deadlock freedom of the 4-rank cyclic ring from every reachable prefix. -/
theorem ring_can_complete_from_every_prefix_ownRank {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init) :
    CanCompleteFromEveryPrefix (launchOwnRank w vals) init :=
  canCompleteFromEveryPrefix_withReach.mpr (ring_can_complete_from_every_prefix hClr hEnv)

/-- Candidate companion sitting beside signed row 181 (`RingHandoff.ring_completes`),
at `reach := .ownRank`: a complete, race-free execution exists from `ClearedRingFlags ∧ RingK21Env`,
carrying widened A24 (`t08_ring_wait_acquire`) as an explicit premise (owner list 45 item 12 D1 (a);
no proof step uses its content). -/
theorem ring_completes_ownRank {w vals init}
    (hClr : ClearedRingFlags init) (hEnv : RingK21Env init)
    (_hA24 : Assumption.t08_ring_wait_acquire) :
    Completes (launchOwnRank w vals) init := by
  obtain ⟨sched, final, run, done_⟩ :=
    ring_can_complete_from_every_prefix_ownRank hClr hEnv [] _ (.nil _)
  exact ⟨sched, final, run, done_, ring_drf_ownRank hClr hEnv sched final run⟩

/-! ## Section 7: Axiom cleanliness and pinned trust prints -/

#axiomsClean sound_launch_ownRank
#axiomsClean ring_drf_ownRank
#axiomsClean ring_no_fault_ownRank
#axiomsClean ring_post_ownRank
#axiomsClean ring_same_rank_hb_ownRank
#axiomsClean ring_hop_hb_ownRank
#axiomsClean ring_gemm_reduce_scatter_ownRank
#axiomsClean ring_implements_all_ownRank
#axiomsClean ring_completes_ownRank
#axiomsClean ring_can_complete_from_every_prefix_ownRank
#axiomsClean no_early_ring_before_counter_ownRank
#axiomsClean no_early_k21_before_delivery_ownRank
#axiomsClean stale_inFlag_allows_early_ring_ownRank

/--
info: Trust assumptions used by ring_gemm_reduce_scatter_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions ring_gemm_reduce_scatter_ownRank

/--
info: Trust assumptions used by ring_implements_all_ownRank:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions ring_implements_all_ownRank

/--
info: Trust assumptions used by ring_completes_ownRank:
  t08_ring_wait_acquire (semantic source)
-/
#guard_msgs in
#print_trust_assumptions ring_completes_ownRank

/--
info: Trust assumptions used by ring_can_complete_from_every_prefix_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions ring_can_complete_from_every_prefix_ownRank

/--
info: Trust assumptions used by no_early_ring_before_counter_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions no_early_ring_before_counter_ownRank

/--
info: Trust assumptions used by no_early_k21_before_delivery_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions no_early_k21_before_delivery_ownRank

/--
info: Trust assumptions used by stale_inFlag_allows_early_ring_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions stale_inFlag_allows_early_ring_ownRank

/--
info: Trust assumptions used by ring_same_rank_hb_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions ring_same_rank_hb_ownRank

/--
info: Trust assumptions used by ring_hop_hb_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions ring_hop_hb_ownRank

end
end VeriTile.Bench.T08.RingHandoffOwnRank

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoffOwnRank.ring_gemm_reduce_scatter_ownRank ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.RingK21Env, VeriTile.Bench.T08.RingHandoff.WrittenByRing,
   VeriTile.Bench.T08.RingHandoff.colFin, VeriTile.Bench.T08.RingHandoff.outAddr,
   VeriTile.Bench.T08.RingHandoff.ringOrder,
   VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank, VeriTile.Dist.Addr,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Complete, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.mem, VeriTile.Dist.RankTensor,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Dist.gemm, VeriTile.Dist.gemmReduceScatter,
   VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of, VeriTile.Triton.TileDType.bf16,
   VeriTile.Triton.TileIndex]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoffOwnRank.ring_implements_all_ownRank ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.RingK21Env, VeriTile.Bench.T08.RingHandoff.WrittenByRing,
   VeriTile.Bench.T08.RingHandoff.inAddr, VeriTile.Bench.T08.RingHandoff.outAddr,
   VeriTile.Bench.T08.RingHandoff.prod, VeriTile.Bench.T08.RingHandoff.redAddr,
   VeriTile.Bench.T08.RingHandoff.ring, VeriTile.Bench.T08.RingHandoff.ringOrder,
   VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank, VeriTile.Dist.Addr,
   VeriTile.Dist.Assumption.t08_ring_wait_acquire, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.HB, VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.Machine.history, VeriTile.Dist.Machine.mem, VeriTile.Dist.Occurrence,
   VeriTile.Dist.Occurrence.segment, VeriTile.Dist.ReduceOrder.eval, VeriTile.Triton.MemCell,
   VeriTile.Triton.MemCell.of, VeriTile.Triton.TileDType.bf16]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoffOwnRank.ring_completes_ownRank ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.RingK21Env,
   VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank,
   VeriTile.Dist.Assumption.t08_ring_wait_acquire, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoffOwnRank.ring_can_complete_from_every_prefix_ownRank ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.RingK21Env,
   VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank, VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.PC.ringPut0, VeriTile.Bench.T08.RingHandoff.PC.ringWaitIn,
   VeriTile.Bench.T08.RingHandoff.RingK21Env, VeriTile.Bench.T08.RingHandoff.cntAddr,
   VeriTile.Bench.T08.RingHandoff.inAddr, VeriTile.Bench.T08.RingHandoff.inFlagAddr,
   VeriTile.Bench.T08.RingHandoff.outAddr, VeriTile.Bench.T08.RingHandoff.redAddr,
   VeriTile.Bench.T08.RingHandoff.ring, VeriTile.Bench.T08.RingHandoff.ringTransfer,
   VeriTile.Bench.T08.RingHandoff.segOf, VeriTile.Bench.T08.RingHandoff.waitInEmit,
   VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank,
   VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank._proof_1,
   VeriTile.Bench.T08.RingHandoffOwnRank.no_early_ring_before_counter_ownRank._proof_2,
   VeriTile.Dist.Addr, VeriTile.Dist.Agent, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.pc, VeriTile.Dist.Config.toMachine, VeriTile.Dist.Cursor,
   VeriTile.Dist.Cursor.ready, VeriTile.Dist.Cursor.waiting, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.Emission, VeriTile.Dist.Event,
   VeriTile.Dist.Event.initiate, VeriTile.Dist.Fire, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.history, VeriTile.Dist.Machine.mem, VeriTile.Dist.Occurrence,
   VeriTile.Dist.Occurrence.event?, VeriTile.Dist.Occurrence.segment, VeriTile.Dist.Outstanding,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of,
   VeriTile.Triton.MemCell.readAs, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank ⊆
  [VeriTile.Bench.T08.RingHandoff.ClearedRingFlags, VeriTile.Bench.T08.RingHandoff.PC,
   VeriTile.Bench.T08.RingHandoff.RingK21Env, VeriTile.Bench.T08.RingHandoff.inAddr,
   VeriTile.Bench.T08.RingHandoff.outAddr, VeriTile.Bench.T08.RingHandoff.redAddr,
   VeriTile.Bench.T08.RingHandoff.redFlagAddr, VeriTile.Bench.T08.RingHandoff.ring,
   VeriTile.Bench.T08.RingHandoff.segOf, VeriTile.Bench.T08.RingHandoff.waitRedEmit,
   VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank,
   VeriTile.Bench.T08.RingHandoffOwnRank.no_early_k21_before_delivery_ownRank._proof_1,
   VeriTile.Dist.Addr, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.Fire, VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.history,
   VeriTile.Dist.Machine.mem, VeriTile.Dist.Occurrence, VeriTile.Dist.Occurrence.segment,
   VeriTile.Dist.Outstanding, VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Triton.MemCell,
   VeriTile.Triton.MemCell.of, VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.nat]

#stmtSurfaceSubset VeriTile.Bench.T08.RingHandoffOwnRank.stale_inFlag_allows_early_ring_ownRank ⊆
  [VeriTile.Bench.T08.RingHandoff.PC, VeriTile.Bench.T08.RingHandoff.PC.prodStore,
   VeriTile.Bench.T08.RingHandoff.inAddr, VeriTile.Bench.T08.RingHandoff.inFlagAddr,
   VeriTile.Bench.T08.RingHandoff.prod, VeriTile.Bench.T08.RingHandoff.redAddr,
   VeriTile.Bench.T08.RingHandoff.redFlagAddr, VeriTile.Bench.T08.RingHandoff.segOf,
   VeriTile.Bench.T08.RingHandoffOwnRank.launchOwnRank, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Config, VeriTile.Dist.Config.pc, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.Cursor, VeriTile.Dist.Cursor.ready, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.mem,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of,
   VeriTile.Triton.TileCarrier, VeriTile.Triton.TileDType.bf16, VeriTile.Triton.TileDType.nat]
