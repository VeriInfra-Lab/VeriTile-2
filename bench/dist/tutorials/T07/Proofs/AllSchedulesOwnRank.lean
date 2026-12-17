import bench.dist.tutorials.T07.Correct
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! Whole-launch all-schedules verification for T07 (`K17` / `K18`) at `reach := .ownRank`
(issue `#1794`), sitting beside the unchanged signed `.global` rows
(`documents/dist/FrozenStatements.tsv:217–220`).

`launchOwnRank g w` and `skipWaitLaunchOwnRank g w dst0 pid0` agree with
`GlobalShape.t07Launch g w` and `GlobalShape.t07SkipWaitLaunch g w dst0 pid0` on every field
except `reach := .ownRank`. Because `Fire`, `FireGroup`, `step`, `Run`, `Fault`, `SoundLaunch`,
and `CanCompleteFromEveryPrefix` are independent of `Launch.reach`, execution and invariants
transport directly between the two launches. Data-race freedom (`t07_drf_ownRank`) holds at
`reach := .ownRank` with zero `CountingEdge`s and zero `.atomic .sys` accesses (zero ML1 sites):
every `.shmem .release` → `.shmem .acquire` payload handoff in T07 (`K17` reading delivered `A`
on `dst`, and `relayWaitAgent` waiting on `relay` before `relayPutAgent` reads delivered `A` on
`relay`) observes cells on the acquiring agent's own rank (`p.space = .global aAcq.rankOf`),
and the same-rank relay stream handoff (`await_forward` → `put_segment_signal` on `relay`)
uses GPU-scope atomics via signed B3(b) `same_rank_current_stream_order`.

Proves the four `ownRank` companion theorems sitting beside signed rows 217–220:
- `t07_implementsAll_ownRank` (beside `VeriTile.Bench.T07.t07_implementsAll`),
- `t07_completes_ownRank` (beside `GlobalShape.t07_completes`),
- `t07_canCompleteFromEveryPrefix_ownRank` (beside `GlobalShape.t07_canCompleteFromEveryPrefix`),
- `t07_skipWait_fails_ownRank` (beside `GlobalShape.t07_skipWait_fails`),
together with `t07_exterior_frame_ownRank` (preserving all exterior regions across every run)
and `t07_relay_hb_ownRank` (both own-rank relay HB legs). -/

namespace VeriTile.Bench.T07.AllSchedulesOwnRank
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T07
open VeriTile.Bench.T07.AllSchedules
open VeriTile.Bench.T07.PersistentTurns
open VeriTile.Bench.T07.RelayOrder

open private GlobalShape.Inv GlobalShape.HistKind GlobalShape.K17Ctrl
  GlobalShape.Inv.histSpec GlobalShape.Inv.pendingSpec GlobalShape.Inv.delivUnique
  GlobalShape.Inv.k17WriteUnique GlobalShape.Inv.k17Ctrl
  GlobalShape.init_inv GlobalShape.run_inv
  GlobalShape.access_segment_iff GlobalShape.access_init_sliceTransfer_iff
  GlobalShape.access_delivered_sliceTransfer_iff GlobalShape.sliceTransfer_src_region
  GlobalShape.sliceWriter_ne_k17 GlobalShape.no_write_ready_after_deliv
  GlobalShape.hist_onlyAdds_relayMark
  from bench.dist.tutorials.T07.Proofs.AllSchedules

open private deliverMemory bumpMem from VeriTile.Dist.Exec

noncomputable section
open scoped Classical
set_option maxRecDepth 8000
set_option maxHeartbeats 4000000

/-! ### Section 1: Launch definitions at `reach := .ownRank` -/

/-- Whole-launch T07 model with `reach := .ownRank`, identical on every other field to
`GlobalShape.t07Launch`, sitting beside the unchanged signed `.global` launch. -/
def launchOwnRank (g : GlobalShape) (w : CellWrites) : Launch GlobalShape.T07PC :=
  { g.t07Launch w with reach := .ownRank }

/-- Missing-wait negative T07 launch with `reach := .ownRank`, identical on every other field to
`GlobalShape.t07SkipWaitLaunch`, sitting beside the unchanged signed `.global` negative launch. -/
def skipWaitLaunchOwnRank (g : GlobalShape) (w : CellWrites)
    (dst0 : Fin g.w) (pid0 : Fin g.activeCtas) : Launch GlobalShape.T07PC :=
  { g.t07SkipWaitLaunch w dst0 pid0 with reach := .ownRank }

theorem launchOwnRank_reach (g : GlobalShape) (w : CellWrites) :
    (launchOwnRank g w).reach = .ownRank := rfl

theorem skipWaitLaunchOwnRank_reach (g : GlobalShape) (w : CellWrites)
    (dst0 : Fin g.w) (pid0 : Fin g.activeCtas) :
    (skipWaitLaunchOwnRank g w dst0 pid0).reach = .ownRank := rfl

/-! ### Section 2: Reach-invariance of execution, faults, soundness, and prefix completion -/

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

/-! ### Section 3: Own-rank `HB` handoff, B3(b) guarded history, and `DRF` at `.ownRank` -/

/-- NVSHMEM release-completion to acquire-wait edge in `HB` under any `Launch.reach` whenever the
observed cell `p` resides on the acquiring agent's own rank (`p.space = .global aAcq.rankOf`),
via `SyncEdge.hb_of_readsFrom` (zero `CountingEdge`s). -/
private theorem hb_shmem_handoff_ownRank {P : Type} {l : Launch P} {h : History}
    {p sig : Addr} {i j val : Nat} {aRel aAcq : Agent} {t : Transfer}
    {initIdx : Nat} {res : AccessValue}
    (hown : p.space = .global aAcq.rankOf)
    (hrel : h[i]? = some (.delivered aRel t initIdx))
    (hcomp : t.completion = some ⟨.word sig, .set, val, .shmem .release⟩)
    (hacq : h[j]? = some (.issued aAcq ⟨aAcq, .wait (.word sig) .eq val (.shmem .acquire), res⟩))
    (hlt : i < j)
    (hclean : ∀ k x, i < k → k < j → h[k]? = some x →
      ∀ kind mode, x.access sig kind mode → kind.writes = Bool.false) :
    HB l h p i j := by
  apply SyncEdge.hb_of_readsFrom
    (rel := (aRel, .complete t))
    (acq := (aAcq, .wait (.word sig) .eq val (.shmem .acquire)))
    (c := .word sig) (m := .shmem .release)
  · exact ⟨.word sig, .shmem .release, .shmem .acquire,
      by simp [Event.releaseOf?, hcomp], rfl, rfl, rfl, Or.inr hown⟩
  · simp [hrel, Occurrence.event?]
  · simp [hacq, Occurrence.event?]
  · simp [Event.releaseOf?, hcomp]
  · refine ⟨hlt, ?_, by simp [Counter.IsBarrier]⟩
    intro k x hk1 hk2 hkx kind mode hacc hwr
    have hf := hclean k x hk1 hk2 hkx kind mode hacc
    rw [hf] at hwr; cases hwr

private theorem writerPath_relayed_eq (g : GlobalShape) {dst src relay : Fin g.w}
    (hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay) :
    relay = RelayOrder.relayRank g.n g.l g.posL dst src := by
  unfold RelayOrder.writerPath at hpath
  split_ifs at hpath
  exact RelayOrder.WriterPath.relayed.inj hpath.symm

/-- Signed B3(b) `CurrentStreamOrder.GuardedHistory` on `launchOwnRank g w` witnessing that
`await_forward` (`irw`) precedes `put_segment_signal` (`irs`) on `intranode_ag_stream`. -/
private def build_relay_guardedHistory_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState} {sched : Schedule}
    {s : Config GlobalShape.T07PC}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder)
    (hrun : Run (launchOwnRank g w) ((launchOwnRank g w).initial init) sched s)
    {dst src relay : Fin g.w} (hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay)
    {irw irm irs : Nat} (h1 : irw < irm) (h2 : irm < irs)
    (hirw : s.history[irw]? = some (Occurrence.issued (g.relayWaitAgent src dst)
      ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩))
    (hirm : s.history[irm]? = some (Occurrence.issued (g.relayWaitAgent src dst)
      ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩))
    (hirs : s.history[irs]? = some (Occurrence.issued (g.relayPutAgent src dst)
      ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩)) :
    CurrentStreamOrder.GuardedHistory (launchOwnRank g w) (g.relayStreamUse src dst)
      (g.relayBook src dst) ((g.relayBook src dst).plan (g.relayStreamUse src dst)) s irs where
  source :=
    have hspec := RelayOrder.writerPath_spec g.posL dst src g.sliceSize
    have hspec' := hpath ▸ hspec
    .pinned (order src dst hspec'.1 hspec'.2.1) (g.relayBook_valid src dst)
  initial := init
  schedule := sched
  run := hrun
  initialZero := by
    change (init.cell (g.relayMarkWord dst src)).readAs .nat = some 0
    rw [hinit.relayMarkInit dst src]; rfl
  completionAt := fun _ => irw
  releaseAt := fun _ => irm
  beforeRelease := fun _ _ => h1
  atCompletion := fun entry hentry => by
    simp only [CurrentStreamOrder.Bookkeeping.plan, GlobalShape.relayBook, List.map_cons,
      List.map_nil, List.mem_singleton] at hentry
    subst hentry
    exact ⟨_, hirw, rfl⟩
  beforeWait := fun _ _ => h2
  atRelease := fun entry hentry => by
    simp only [CurrentStreamOrder.Bookkeeping.plan, GlobalShape.relayBook, List.map_cons,
      List.map_nil, List.mem_singleton] at hentry
    subst hentry
    exact hirm
  atWait := hirs

/-- Unconditional `SoundLaunch` for `launchOwnRank g w`. -/
theorem t07_soundLaunch_ownRank (g : GlobalShape) (w : CellWrites) :
    SoundLaunch (launchOwnRank g w) :=
  soundLaunch_withReach.mpr (g.t07_soundLaunch w)

/-- No reachable configuration of `launchOwnRank g w` ever faults. -/
theorem t07_no_fault_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState} (hinit : g.InitData aIn bIn init) :
    ∀ sched final,
      Run (launchOwnRank g w) ((launchOwnRank g w).initial init) sched final →
        ¬ Fault (launchOwnRank g w) final := by
  intro sched final hrun hfault
  exact g.t07_no_fault w hinit sched final (run_withReach.mp hrun) (fault_withReach.mp hfault)

/-- Data-race freedom for `launchOwnRank g w` across all schedules from any `InitData` state,
given signed B3(b) `RelayStreamOrder` (`same_rank_current_stream_order`). Every `.shmem`
handoff orders a delivered slice on the acquiring agent's own rank (`p.space = .global aAcq.rankOf`),
requiring neither `reach := .global` nor `CountingEdge`. -/
theorem t07_drf_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    DRF (launchOwnRank g w) init := by
  intro sched s hrun
  have inv : GlobalShape.Inv g aIn bIn s :=
    GlobalShape.run_inv g w (GlobalShape.init_inv g w hinit) (run_withReach.mp hrun)
  rintro ⟨i, j, x, y, p, k, k', m, m', hij, hi, hj, hax, hay, hwr, hnotAtom, hnoHB⟩
  have hready_shmem : ∀ {idx : Nat} {occ : Occurrence} {kind : AccessKind} {mode : Mode},
      s.history[idx]? = some occ → occ.access p kind mode → p.region = "ready" →
      ∃ sm, mode = .shmem sm := by
    intro idx occ kind mode hidx hacc hreg
    cases GlobalShape.Inv.histSpec inv idx occ hidx with
    | emptySeg _ => rw [GlobalShape.access_segment_iff] at hacc; simp at hacc
    | k17Gemm _ _ _ _ _ _ hrd hwr' _ =>
      rw [GlobalShape.access_segment_iff] at hacc
      rcases hacc with ⟨_, _, hm⟩ | ⟨_, _, hm⟩
      · rcases (hrd p hm).2 with hA | hB
        · exact False.elim ((by decide : ("ready" : RegionName) ≠ "A") (hreg.symm.trans hA.1))
        · exact False.elim ((by decide : ("ready" : RegionName) ≠ "B") (hreg.symm.trans hB.1))
      · exact False.elim ((by decide : ("ready" : RegionName) ≠ "C") (hreg.symm.trans (hwr' p hm).2.1))
    | initSlice d0 s0 _ _ =>
      rw [GlobalShape.access_init_sliceTransfer_iff g] at hacc
      exact False.elim ((by decide : ("ready" : RegionName) ≠ "A") (hreg.symm.trans (GlobalShape.sliceTransfer_src_region g hacc.2.1)))
    | relayWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses] at hacc; exact ⟨.acquire, hacc.2.2⟩
    | relayMarkEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
        CurrentStreamOrder.Bookkeeping.release, Bump.accesses, GlobalShape.relayMarkWord] at hacc
      exact False.elim ((by decide : ("ready" : RegionName) ≠ "t07_relay_stream") (hreg.symm.trans (congrArg Addr.region hacc.2.1)))
    | relayPutWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
        CurrentStreamOrder.Bookkeeping.acquire, GlobalShape.relayMarkWord] at hacc
      exact False.elim ((by decide : ("ready" : RegionName) ≠ "t07_relay_stream") (hreg.symm.trans (congrArg Addr.region hacc.2.1)))
    | k17WaitEv _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, Shape.waitEvent] at hacc; exact ⟨.acquire, hacc.2.2⟩
    | delivSlice d0 s0 _ _ _ _ =>
      rw [GlobalShape.access_delivered_sliceTransfer_iff g] at hacc
      rcases hacc with ⟨_, hm, _⟩ | ⟨_, _, rfl⟩
      · rw [g.sliceCells_mem_iff] at hm
        exact False.elim ((by decide : ("ready" : RegionName) ≠ "A") (hreg.symm.trans hm.2.1))
      · exact ⟨.release, rfl⟩
  by_cases hpReady : p.region = "ready"
  · obtain ⟨sm1, rfl⟩ := hready_shmem hi hax hpReady
    obtain ⟨sm2, rfl⟩ := hready_shmem hj hay hpReady
    exact hnotAtom trivial
  have hmark_gpu : ∀ {idx : Nat} {occ : Occurrence} {kind : AccessKind} {mode : Mode},
      s.history[idx]? = some occ → occ.access p kind mode → p.region = "t07_relay_stream" →
      (∃ mo, mode = .atomic .gpu mo) ∧ p.space = .global occ.owner.rankOf := by
    intro idx occ kind mode hidx hacc hreg
    cases GlobalShape.Inv.histSpec inv idx occ hidx with
    | emptySeg _ => rw [GlobalShape.access_segment_iff] at hacc; simp at hacc
    | k17Gemm _ _ _ _ _ _ hrd hwr' _ =>
      rw [GlobalShape.access_segment_iff] at hacc
      rcases hacc with ⟨_, _, hm⟩ | ⟨_, _, hm⟩
      · rcases (hrd p hm).2 with hA | hB
        · exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "A") (hreg.symm.trans hA.1))
        · exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "B") (hreg.symm.trans hB.1))
      · exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "C") (hreg.symm.trans (hwr' p hm).2.1))
    | initSlice d0 s0 _ _ =>
      rw [GlobalShape.access_init_sliceTransfer_iff g] at hacc
      exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "A") (hreg.symm.trans (GlobalShape.sliceTransfer_src_region g hacc.2.1)))
    | relayWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses] at hacc
      exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "ready") (hreg.symm.trans (congrArg Addr.region hacc.2.1)))
    | relayMarkEv d0 s0 _ _ _ =>
      simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
        CurrentStreamOrder.Bookkeeping.release, Bump.accesses, GlobalShape.relayMarkWord] at hacc
      exact ⟨⟨.release, hacc.2.2⟩, by rw [hacc.2.1]; rfl⟩
    | relayPutWaitEv d0 s0 _ _ _ =>
      simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
        CurrentStreamOrder.Bookkeeping.acquire, GlobalShape.relayMarkWord] at hacc
      exact ⟨⟨.acquire, hacc.2.2⟩, by rw [hacc.2.1]; rfl⟩
    | k17WaitEv _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, Shape.waitEvent] at hacc
      exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "ready") (hreg.symm.trans (congrArg Addr.region hacc.2.1)))
    | delivSlice d0 s0 _ _ _ _ =>
      rw [GlobalShape.access_delivered_sliceTransfer_iff g] at hacc
      rcases hacc with ⟨_, hm, _⟩ | ⟨_, heq, _⟩
      · rw [g.sliceCells_mem_iff] at hm
        exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "A") (hreg.symm.trans hm.2.1))
      · exact False.elim ((by decide : ("t07_relay_stream" : RegionName) ≠ "ready") (hreg.symm.trans (congrArg Addr.region heq)))
  by_cases hpMark : p.region = "t07_relay_stream"
  · obtain ⟨⟨mo1, rfl⟩, hsp1⟩ := hmark_gpu hi hax hpMark
    obtain ⟨⟨mo2, rfl⟩, hsp2⟩ := hmark_gpu hj hay hpMark
    have hrank : x.owner.rankOf = y.owner.rankOf := Space.global.inj (hsp1.symm.trans hsp2)
    exact hnotAtom ⟨hrank, hrank⟩
  have hwrite_class : ∀ {idx : Nat} {occ : Occurrence} {kind : AccessKind} {mode : Mode},
      s.history[idx]? = some occ → occ.access p kind mode → kind.writes = Bool.true →
      (∃ dst pid turn rd wr, occ = .segment (g.k17Agent dst pid) rd wr ∧ p ∈ wr ∧
        turn < (g.shape dst).ctaTurns pid.val ∧
        (∀ q ∈ wr, q.space = .global dst.val ∧ (q.region, q.offset) ∈ (g.shape dst).tileWriteSet ((g.shape dst).tileId pid.val turn))) ∨
      (∃ dst src initIdx, src ≠ dst ∧ occ = .delivered (g.sliceWriter dst src) (g.sliceTransfer dst src) initIdx ∧
        p ∈ g.sliceCells dst.val src.val) := by
    intro idx occ kind mode hidx hacc hkw
    cases GlobalShape.Inv.histSpec inv idx occ hidx with
    | emptySeg _ => rw [GlobalShape.access_segment_iff] at hacc; simp at hacc
    | k17Gemm dst pid turn rd wr ht hrd hwr' _ =>
      rw [GlobalShape.access_segment_iff] at hacc
      rcases hacc with ⟨rfl, _, _⟩ | ⟨rfl, _, hm⟩
      · cases hkw
      · exact Or.inl ⟨dst, pid, turn, rd, wr, rfl, hm, ht, hwr'⟩
    | initSlice _ _ _ _ =>
      rw [GlobalShape.access_init_sliceTransfer_iff g] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hkw
    | relayWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hkw
    | relayMarkEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
        CurrentStreamOrder.Bookkeeping.release, Bump.accesses, GlobalShape.relayMarkWord] at hacc
      exact False.elim (hpMark (congrArg Addr.region hacc.2.1))
    | relayPutWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
        CurrentStreamOrder.Bookkeeping.acquire, GlobalShape.relayMarkWord] at hacc
      exact False.elim (hpMark (congrArg Addr.region hacc.2.1))
    | k17WaitEv _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, Shape.waitEvent] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hkw
    | delivSlice dst src hne initIdx _ _ =>
      rw [GlobalShape.access_delivered_sliceTransfer_iff g] at hacc
      rcases hacc with ⟨rfl, hm, rfl⟩ | ⟨rfl, rfl, rfl⟩
      · exact Or.inr ⟨dst, src, initIdx, hne, rfl, hm⟩
      · exact False.elim (hpReady rfl)
  have hno_read_C : ∀ {idx : Nat} {occ : Occurrence} {kind : AccessKind} {mode : Mode},
      s.history[idx]? = some occ → occ.access p kind mode → p.region = "C" → kind.writes = Bool.true := by
    intro idx occ kind mode hidx hacc hregC
    cases GlobalShape.Inv.histSpec inv idx occ hidx with
    | emptySeg _ => rw [GlobalShape.access_segment_iff] at hacc; simp at hacc
    | k17Gemm _ _ _ _ _ _ hrd _ _ =>
      rw [GlobalShape.access_segment_iff] at hacc
      rcases hacc with ⟨rfl, _, hm⟩ | ⟨rfl, _, _⟩
      · rcases (hrd p hm).2 with hA | hB
        · exact False.elim ((by decide : ("C" : RegionName) ≠ "A") (hregC.symm.trans hA.1))
        · exact False.elim ((by decide : ("C" : RegionName) ≠ "B") (hregC.symm.trans hB.1))
      · rfl
    | initSlice d0 s0 _ _ =>
      rw [GlobalShape.access_init_sliceTransfer_iff g] at hacc
      exact False.elim ((by decide : ("C" : RegionName) ≠ "A") (hregC.symm.trans (GlobalShape.sliceTransfer_src_region g hacc.2.1)))
    | relayWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨_, rfl, _⟩ := hacc; exact False.elim (hpReady rfl)
    | relayMarkEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
        CurrentStreamOrder.Bookkeeping.release, Bump.accesses, GlobalShape.relayMarkWord] at hacc
      exact False.elim (hpMark (congrArg Addr.region hacc.2.1))
    | relayPutWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
        CurrentStreamOrder.Bookkeeping.acquire, GlobalShape.relayMarkWord] at hacc
      exact False.elim (hpMark (congrArg Addr.region hacc.2.1))
    | k17WaitEv _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, Shape.waitEvent] at hacc; obtain ⟨_, rfl, _⟩ := hacc; exact False.elim (hpReady rfl)
    | delivSlice _ _ _ _ _ _ =>
      rw [GlobalShape.access_delivered_sliceTransfer_iff g] at hacc
      rcases hacc with ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ <;> rfl
  have hdeliv_pair : ∀ {idxD idxO : Nat} {occO : Occurrence} {kO : AccessKind} {mO : Mode}
      {dst src : Fin g.w} {initIdx : Nat},
      src ≠ dst →
      s.history[idxD]? = some (.delivered (g.sliceWriter dst src) (g.sliceTransfer dst src) initIdx) →
      p ∈ g.sliceCells dst.val src.val →
      s.history[idxO]? = some occO → occO.access p kO mO → idxD ≠ idxO →
      idxD < idxO ∧ HB (launchOwnRank g w) s.history p idxD idxO := by
    intro idxD idxO occO kO mO dst src initIdx hne hD hpD hO haccO hneIdx
    have hD_at : g.DeliveredAt dst src s.history idxD := ⟨initIdx, hD⟩
    cases GlobalShape.Inv.histSpec inv idxO occO hO with
    | emptySeg _ => rw [GlobalShape.access_segment_iff] at haccO; simp at haccO
    | k17Gemm dst' pid' turn' rd' wr' ht' hrd' hwr' hwaits' =>
      rw [GlobalShape.access_segment_iff] at haccO
      rcases haccO with ⟨rfl, rfl, hm⟩ | ⟨rfl, rfl, hm⟩
      · have ⟨hsp, htrd⟩ := hrd' p hm
        rw [g.sliceCells_mem_iff] at hpD
        have hdEq : dst' = dst := Fin.ext (Space.global.inj (hsp.symm.trans hpD.1))
        subst hdEq
        rcases htrd with ⟨_, row, col, hoff, hlo, hhi, hM, hkK⟩ | hB
        · dsimp only [GlobalShape.shape] at hoff hlo hhi hM hkK
          have hsrcEq : row / g.rows = src.val := by
            have hq : (row * g.K + col) / g.sliceSize = row / g.rows := by
              unfold GlobalShape.sliceSize
              have hdiv1 : (row * g.K + col) / g.K = row := by
                rw [Nat.add_comm, Nat.add_mul_div_right _ _ g.posK, Nat.div_eq_of_lt hkK, Nat.zero_add]
              rw [Nat.mul_comm g.rows g.K, ← Nat.div_div_eq_div_mul, hdiv1]
            have hlo' := hpD.2.2.1; have hhi' := hpD.2.2.2
            rw [Nat.add_mul, one_mul] at hhi'
            rw [hoff] at hlo' hhi'
            have h1 : src.val ≤ (row * g.K + col) / g.sliceSize := (Nat.le_div_iff_mul_le g.posSlice).mpr hlo'
            have h2 : (row * g.K + col) / g.sliceSize < src.val + 1 := (Nat.div_lt_iff_lt_mul g.posSlice).mpr (by rw [Nat.add_mul, one_mul]; exact hhi')
            omega
          have htLt' := (g.shape dst').tile_lt_total pid'.isLt ht'
          have hcov' := (g.shape dst').tile_coverage htLt'
          have hqB := hcov'.2.2.2.2.2.2 row hlo hhi hM
          dsimp only [GlobalShape.shape] at hqB
          rw [hsrcEq] at hqB
          obtain ⟨iw, hiw_lt, hiw⟩ := hwaits' src.val hqB.1 hqB.2
          generalize hew : Occurrence.issued (g.k17Agent dst' pid')
            ⟨g.k17Agent dst' pid', (g.shape dst').waitEvent src.val, .noValue⟩ = occW at hiw
          have hkw := GlobalShape.Inv.histSpec inv iw occW hiw
          cases hkw with
          | emptySeg _ => cases hew
          | k17Gemm _ _ _ _ _ _ _ _ _ => cases hew
          | delivSlice _ _ _ _ _ _ => cases hew
          | initSlice _ _ hne' _ =>
            exact False.elim (GlobalShape.sliceWriter_ne_k17 g hne' (Occurrence.issued.inj hew).1.symm)
          | relayWaitEv _ _ _ _ _ =>
            have ha := (Occurrence.issued.inj hew).1; simp [GlobalShape.relayWaitAgent, GlobalShape.k17Agent] at ha
          | relayMarkEv _ _ _ _ _ =>
            have ha := (Occurrence.issued.inj hew).1; simp [GlobalShape.relayWaitAgent, GlobalShape.k17Agent] at ha
          | relayPutWaitEv _ _ _ _ _ =>
            have ha := (Occurrence.issued.inj hew).1; simp [GlobalShape.relayPutAgent, GlobalShape.k17Agent] at ha
          | k17WaitEv d2 p2 q' hpub' =>
            have ⟨ha, hev⟩ := Occurrence.issued.inj hew
            have hd2 : d2 = dst' := Fin.ext (by simp only [GlobalShape.k17Agent, Agent.cta.injEq, Cta.mk.injEq] at ha; exact ha.1.symm)
            subst hd2
            have hq' : q' = src := by
              have hwe := congrArg Emission.event hev
              simp only [Shape.waitEvent, Event.wait.injEq, Counter.word.injEq, Addr.mk.injEq] at hwe
              exact Fin.ext hwe.1.2.2.symm
            subst hq'
            obtain ⟨idel, hidel_lt, hidel⟩ := hpub' hne
            have hsame : idel = idxD := GlobalShape.Inv.delivUnique inv d2 q' idel idxD hidel hD_at
            subst hsame
            have hhb1 : HB (launchOwnRank g w) s.history p idel iw :=
              hb_shmem_handoff_ownRank (aAcq := g.k17Agent d2 pid') hpD.1 hD
                (g.sliceTransfer_completion d2 q') (hew ▸ hiw) hidel_lt
                (GlobalShape.no_write_ready_after_deliv g inv hD_at)
            have hhb2 : HB (launchOwnRank g w) s.history p iw idxO :=
              RelayOrder.hb_po (hew ▸ hiw) hO hiw_lt rfl rfl
            exact ⟨lt_trans hidel_lt hiw_lt, hhb1.trans hhb2⟩
        · exact False.elim ((by decide : ("A" : RegionName) ≠ "B") (hpD.2.1.symm.trans hB.1))
      · rw [g.sliceCells_mem_iff] at hpD
        exact False.elim ((by decide : ("A" : RegionName) ≠ "C") (hpD.2.1.symm.trans (hwr' p hm).2.1))
    | initSlice d0 s0 hne0 hrelW =>
      rw [GlobalShape.access_init_sliceTransfer_iff g] at haccO
      obtain ⟨rfl, hm, rfl⟩ := haccO
      unfold GlobalShape.sliceTransfer at hm
      split at hm <;> rename_i hp0
      · rename_i relay
        have heq : dst = relay ∧ src = s0 := by
          by_contra hne'
          have hne'' : dst.val ≠ relay.val ∨ src.val ≠ s0.val := by
            by_contra h; push Not at h; exact hne' ⟨Fin.ext h.1, Fin.ext h.2⟩
          exact g.sliceCells_disjoint hne'' hpD hm
        obtain ⟨rfl, rfl⟩ := heq
        obtain ⟨irw, irm, irs, hlt_wm, hlt_ms, hlt_so, hirw, hirm, hirs⟩ := hrelW dst hp0
        generalize herw : Occurrence.issued (g.relayWaitAgent src d0)
          ⟨g.relayWaitAgent src d0, .wait (.word (g.readyCell dst.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩ = occRW at hirw
        have hkrw := GlobalShape.Inv.histSpec inv irw occRW hirw
        cases hkrw with
        | emptySeg _ => cases herw
        | k17Gemm _ _ _ _ _ _ _ _ _ => cases herw
        | delivSlice _ _ _ _ _ _ => cases herw
        | initSlice _ _ _ _ =>
          have hev := congrArg Emission.event (Occurrence.issued.inj herw).2
          cases hev
        | relayMarkEv _ _ _ _ _ =>
          have hev := congrArg Emission.event (Occurrence.issued.inj herw).2
          simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release] at hev
        | relayPutWaitEv _ _ _ _ _ =>
          have ha := (Occurrence.issued.inj herw).1; simp [GlobalShape.relayWaitAgent, GlobalShape.relayPutAgent] at ha
        | k17WaitEv _ _ _ _ =>
          have ha := (Occurrence.issued.inj herw).1; simp [GlobalShape.relayWaitAgent, GlobalShape.k17Agent] at ha
        | relayWaitEv d1 s1 rel1 hp1 hdel1 =>
          have hev := congrArg Emission.event (Occurrence.issued.inj herw).2
          simp only [Event.wait.injEq, Counter.word.injEq, GlobalShape.readyCell, Addr.mk.injEq, Space.global.injEq] at hev
          have hrel_eq : rel1 = dst ∧ s1 = src := ⟨Fin.ext hev.1.1.symm, Fin.ext hev.1.2.2.symm⟩
          obtain ⟨rfl, rfl⟩ := hrel_eq
          obtain ⟨idel, hidel_lt, hidel⟩ := hdel1
          have hsame : idel = idxD := GlobalShape.Inv.delivUnique inv rel1 s1 idel idxD hidel hD_at
          subst hsame
          have hownRel : p.space = .global (g.relayWaitAgent s1 d0).rankOf := by
            have hsp := ((g.sliceCells_mem_iff rel1.val s1.val p).mp hpD).1
            have hrelRank := writerPath_relayed_eq g hp0
            simpa [GlobalShape.relayWaitAgent, Agent.rankOf, hrelRank] using hsp
          have hhb1 : HB (launchOwnRank g w) s.history p idel irw :=
            hb_shmem_handoff_ownRank hownRel hD (g.sliceTransfer_completion rel1 s1) (herw ▸ hirw) hidel_lt
              (GlobalShape.no_write_ready_after_deliv g inv hD_at)
          let hgh := build_relay_guardedHistory_ownRank g w hinit order hrun hp0 hlt_wm hlt_ms
            (herw ▸ hirw) hirm hirs
          have hhb2 : HB (launchOwnRank g w) s.history p irw irs :=
            CurrentStreamOrder.sourceCompletion (g.relayStreamUse s1 d0) (g.relayBook s1 d0)
              ((g.relayBook s1 d0).plan (g.relayStreamUse s1 d0)) hgh
              (GlobalShape.hist_onlyAdds_relayMark g inv d0 s1 irs) p (g.relayWaitAgent s1 d0)
              (by simp [GlobalShape.relayBook])
          have hhb3 : HB (launchOwnRank g w) s.history p irs idxO :=
            RelayOrder.hb_po hirs hO hlt_so rfl
              (by have hspec := RelayOrder.writerPath_spec g.posL d0 s1 g.sliceSize; rw [hp0] at hspec
                  rw [g.sliceWriter_relayed hspec.1 hspec.2.1]; rfl)
          exact ⟨lt_trans (lt_trans (lt_trans hidel_lt hlt_wm) hlt_ms) hlt_so, (hhb1.trans hhb2).trans hhb3⟩
      · have hne' : dst.val ≠ s0.val ∨ src.val ≠ s0.val := by
          by_contra h; push Not at h; exact hne (Fin.ext (h.2.trans h.1.symm))
        exact False.elim (g.sliceCells_disjoint hne' hpD hm)
    | relayWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses] at haccO
      rw [g.sliceCells_mem_iff] at hpD
      exact False.elim ((by decide : ("A" : RegionName) ≠ "ready") (hpD.2.1.symm.trans (congrArg Addr.region haccO.2.1)))
    | relayMarkEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
        CurrentStreamOrder.Bookkeeping.release, Bump.accesses, GlobalShape.relayMarkWord] at haccO
      rw [g.sliceCells_mem_iff] at hpD
      exact False.elim ((by decide : ("A" : RegionName) ≠ "t07_relay_stream") (hpD.2.1.symm.trans (congrArg Addr.region haccO.2.1)))
    | relayPutWaitEv _ _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
        CurrentStreamOrder.Bookkeeping.acquire, GlobalShape.relayMarkWord] at haccO
      rw [g.sliceCells_mem_iff] at hpD
      exact False.elim ((by decide : ("A" : RegionName) ≠ "t07_relay_stream") (hpD.2.1.symm.trans (congrArg Addr.region haccO.2.1)))
    | k17WaitEv _ _ _ _ =>
      simp [Occurrence.access, Event.accesses, Shape.waitEvent] at haccO
      rw [g.sliceCells_mem_iff] at hpD
      exact False.elim ((by decide : ("A" : RegionName) ≠ "ready") (hpD.2.1.symm.trans (congrArg Addr.region haccO.2.1)))
    | delivSlice d0 s0 hne0 initIdx0 _ _ =>
      rw [GlobalShape.access_delivered_sliceTransfer_iff g] at haccO
      rcases haccO with ⟨_, hm, _⟩ | ⟨_, heq, _⟩
      · have heqDS : d0 = dst ∧ s0 = src := by
          by_contra hne'
          have hne'' : d0.val ≠ dst.val ∨ s0.val ≠ src.val := by
            by_contra h; push Not at h; exact hne' ⟨Fin.ext h.1, Fin.ext h.2⟩
          exact g.sliceCells_disjoint hne'' hm hpD
        obtain ⟨rfl, rfl⟩ := heqDS
        exact False.elim (hneIdx (GlobalShape.Inv.delivUnique inv d0 s0 idxD idxO hD_at ⟨initIdx0, hO⟩))
      · rw [g.sliceCells_mem_iff] at hpD
        exact False.elim ((by decide : ("A" : RegionName) ≠ "ready") (hpD.2.1.symm.trans (congrArg Addr.region heq)))
  rcases hwr with hkw | hkw'
  · rcases hwrite_class hi hax hkw with ⟨dst1, pid1, t1, rd1, wr1, rfl, hp1, ht1, hw1⟩ | ⟨dst1, src1, init1, hne1, rfl, hp1⟩
    · have hpC : p.region = "C" := (hw1 p hp1).2.1
      have hkw2 := hno_read_C hj hay hpC
      rcases hwrite_class hj hay hkw2 with ⟨dst2, pid2, t2, rd2, wr2, rfl, hp2, ht2, hw2⟩ | ⟨dst2, src2, _, _, _, hp2⟩
      · have hdEq : dst1 = dst2 := Fin.ext (Space.global.inj ((hw1 p hp1).1.symm.trans (hw2 p hp2).1))
        subst hdEq
        have heq := GlobalShape.Inv.k17WriteUnique inv dst1 pid1 pid2 t1 t2 i j rd1 wr1 rd2 wr2 p hi hj hp1 hp2 hw1 hw2 ht1 ht2
        omega
      · rw [g.sliceCells_mem_iff] at hp2
        exact False.elim ((by decide : ("C" : RegionName) ≠ "A") (hpC.symm.trans hp2.2.1))
    · obtain ⟨_, hhb⟩ := hdeliv_pair hne1 hi hp1 hj hay (Nat.ne_of_lt hij)
      exact hnoHB hhb
  · rcases hwrite_class hj hay hkw' with ⟨dst2, pid2, t2, rd2, wr2, rfl, hp2, ht2, hw2⟩ | ⟨dst2, src2, init2, hne2, rfl, hp2⟩
    · have hpC : p.region = "C" := (hw2 p hp2).2.1
      have hkw1 := hno_read_C hi hax hpC
      rcases hwrite_class hi hax hkw1 with ⟨dst1, pid1, t1, rd1, wr1, rfl, hp1, ht1, hw1⟩ | ⟨dst1, src1, _, _, _, hp1⟩
      · have hdEq : dst1 = dst2 := Fin.ext (Space.global.inj ((hw1 p hp1).1.symm.trans (hw2 p hp2).1))
        subst hdEq
        have heq := GlobalShape.Inv.k17WriteUnique inv dst1 pid1 pid2 t1 t2 i j rd1 wr1 rd2 wr2 p hi hj hp1 hp2 hw1 hw2 ht1 ht2
        omega
      · rw [g.sliceCells_mem_iff] at hp1
        exact False.elim ((by decide : ("C" : RegionName) ≠ "A") (hpC.symm.trans hp1.2.1))
    · obtain ⟨hlt, _⟩ := hdeliv_pair hne2 hj hp2 hi hax (Nat.ne_of_gt hij)
      omega

/-! ### Section 4: Exterior frame preservation across every run of `launchOwnRank` -/

private theorem run_append {P : Type} {l : Launch P} {s t u : Config P} {xs ys : Schedule}
    (r1 : Run l s xs t) (r2 : Run l t ys u) : Run l s (xs ++ ys) u := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

private theorem fire_frame_exterior (g : GlobalShape) (w : CellWrites)
    {s : Machine} {e : Emission} {m : DistState} {pend : List Outstanding} {v : Option MemCell}
    (hf : Fire (launchOwnRank g w) s e m pend v) {p : Addr}
    (hnoWrite : ∀ q k mode, (k, q, mode) ∈ e.event.accesses → k.writes = Bool.true → q ≠ p) :
    m.cell p = s.mem.cell p := by
  cases hf with
  | load _ _ _ => rfl
  | fence _ _ => rfl
  | wait _ _ _ _ _ _ _ _ => rfl
  | initiate _ _ _ => rfl
  | store a q mode val =>
      have hne : q ≠ p := hnoWrite q .store mode (by simp [Event.accesses]) rfl
      exact w.read_other s.mem q p val (Ne.symm hne)
  | update a q mode f =>
      have hne : q ≠ p := hnoWrite q .update mode (by simp [Event.accesses]) rfl
      exact w.read_other s.mem q p (f (s.mem.cell q)) (Ne.symm hne)
  | bump a b old _ =>
      unfold bumpMem
      cases hb : b.counter with
      | word q =>
          have hne : q ≠ p := by
            apply hnoWrite q b.op.kind b.mode
            · simp [Event.accesses, Bump.accesses, hb]
            · cases b.op <;> rfl
          exact w.read_other s.mem q p _ (Ne.symm hne)
      | phase _ _ => rfl
      | rendezvous _ => rfl
      | delivered _ => rfl
  | discardAdd a q n mode old _ =>
      have hne : q ≠ p :=
        hnoWrite q SignalOp.add.kind mode (by simp [Event.accesses, Bump.accesses]) rfl
      exact w.read_other s.mem q p _ (Ne.symm hne)

private theorem fireGroup_frame_exterior (g : GlobalShape) (w : CellWrites)
    {a : Agent} {s f : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (hfg : FireGroup (launchOwnRank g w) a s es f vs) {p : Addr}
    (hnoWrite : ∀ e ∈ es, ∀ q k mode, (k, q, mode) ∈ e.event.accesses → k.writes = Bool.true → q ≠ p) :
    f.mem.cell p = s.mem.cell p := by
  induction hfg with
  | nil _ => rfl
  | @cons s0 x mem pend v xs final vs _ _ _ hf rest ih =>
      have h1 : mem.cell p = s0.mem.cell p :=
        fire_frame_exterior g w hf (fun q k mode hm hkw => hnoWrite x (List.mem_cons_self ..) q k mode hm hkw)
      have h2 : final.mem.cell p = mem.cell p :=
        ih (fun e he => hnoWrite e (List.mem_cons_of_mem _ he))
      exact h2.trans h1

private theorem fireGroup_history_suffix {P : Type} {l : Launch P} {a : Agent}
    {s f : Machine} {es : List Emission} {vs : List (Option MemCell)}
    (hfg : FireGroup l a s es f vs) :
    f.history = s.history ++ es.map (Occurrence.issued a) := by
  induction hfg with
  | nil _ => simp
  | @cons s0 x mem pend v xs final vs _ _ _ _ rest ih =>
      simp [ih, List.append_assoc]

private theorem foldl_put_other (w : CellWrites) (pairs : List (Addr × MemCell))
    (m : DistState) (p : Addr) (hnot : ∀ pair ∈ pairs, pair.1 ≠ p) :
    (pairs.foldl (fun acc (q, v) => w.put acc q v) m).cell p = m.cell p := by
  induction pairs generalizing m with
  | nil => rfl
  | cons hd tl ih =>
      dsimp only [List.foldl]
      rw [ih (w.put m hd.1 hd.2) (fun pair hp => hnot pair (List.mem_cons_of_mem _ hp))]
      exact w.read_other m hd.1 p hd.2 (Ne.symm (hnot hd (List.mem_cons_self ..)))

/-- Every cell `p` outside the four written T07 regions (`"A"`, `"ready"`, `"C"`, `"t07_relay_stream"`)
is preserved unchanged across every finite run of `launchOwnRank g w` from any `InitData` state. -/
theorem t07_exterior_frame_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState} (hinit : g.InitData aIn bIn init)
    {sched : Schedule} {final : Config GlobalShape.T07PC}
    (hrun : Run (launchOwnRank g w) ((launchOwnRank g w).initial init) sched final)
    {p : Addr} (hA : p.region ≠ "A") (hR : p.region ≠ "ready")
    (hC : p.region ≠ "C") (hM : p.region ≠ "t07_relay_stream") :
    final.mem.cell p = init.cell p := by
  have hstep : ∀ {s t : Config GlobalShape.T07PC} {c : Choice},
      GlobalShape.Inv g aIn bIn s → GlobalShape.Inv g aIn bIn t →
      step (launchOwnRank g w) s c t → t.mem.cell p = s.mem.cell p := by
    intro s t c invS invT hst
    cases hst with
    | @segment a pc seg mem atPC code owner acc succ =>
        have hfoot : seg.FootprintSound := by
          rw [code]; exact (t07_soundLaunch_ownRank g w).footprints a pc
        have hlast : (s.history ++ [.segment a (seg.reads s.mem) (seg.writes s.mem)])[s.history.length]? =
            some (.segment a (seg.reads s.mem) (seg.writes s.mem)) := by
          simp
        have hnotWr : p ∉ seg.writes s.mem := by
          intro hpm
          have hspec := GlobalShape.Inv.histSpec invT s.history.length
            (.segment a (seg.reads s.mem) (seg.writes s.mem)) hlast
          generalize hocc : Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem) = occ at hspec
          cases hspec with
          | emptySeg _ =>
              have hwrEq : seg.writes s.mem = ∅ := (Occurrence.segment.inj hocc).2.2
              rw [hwrEq] at hpm; exact hpm
          | k17Gemm _ _ _ _ _ _ _ hwr _ =>
              have hwrEq := (Occurrence.segment.inj hocc).2.2
              exact hC (hwr p (hwrEq ▸ hpm)).2.1
          | initSlice _ _ _ _ => cases hocc
          | relayWaitEv _ _ _ _ _ => cases hocc
          | relayMarkEv _ _ _ _ _ => cases hocc
          | relayPutWaitEv _ _ _ _ _ => cases hocc
          | k17WaitEv _ _ _ _ => cases hocc
          | delivSlice _ _ _ _ _ _ => cases hocc
        exact hfoot.frame s.mem mem succ p hnotWr
    | @fire a h tl k finalM values atPC owned evs =>
        have hhist : finalM.history = s.history ++ (h :: tl).map (Occurrence.issued a) :=
          fireGroup_history_suffix evs
        apply fireGroup_frame_exterior g w evs
        intro e he q kind mode hmem hkw hqp
        have hin : Occurrence.issued a e ∈ finalM.history := by
          rw [hhist]
          exact List.mem_append_right _ (List.mem_map_of_mem he)
        obtain ⟨idx, hidx⟩ := List.mem_iff_getElem?.mp hin
        have hacc : (Occurrence.issued a e).access q kind mode := hmem
        cases GlobalShape.Inv.histSpec invT idx (Occurrence.issued a e) hidx with
        | initSlice _ _ _ _ =>
            rw [GlobalShape.access_init_sliceTransfer_iff g] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hkw
        | relayWaitEv _ _ _ _ _ =>
            simp [Occurrence.access, Event.accesses] at hacc; obtain ⟨rfl, _⟩ := hacc; cases hkw
        | relayMarkEv _ _ _ _ _ =>
            simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
              CurrentStreamOrder.Bookkeeping.release, Bump.accesses, GlobalShape.relayMarkWord] at hacc
            exact hM (hqp ▸ congrArg Addr.region hacc.2.1)
        | relayPutWaitEv _ _ _ _ _ =>
            simp [Occurrence.access, Event.accesses, GlobalShape.relayBook,
              CurrentStreamOrder.Bookkeeping.acquire, GlobalShape.relayMarkWord] at hacc
            exact hM (hqp ▸ congrArg Addr.region hacc.2.1)
        | k17WaitEv _ _ _ _ =>
            simp [Occurrence.access, Event.accesses, Shape.waitEvent] at hacc
            obtain ⟨rfl, _⟩ := hacc; cases hkw
    | @deliver pre post o b old hout hbound _ _ _ _ _ =>
        have ho : o ∈ s.pending := by rw [hout]; simp
        obtain ⟨dst, src, _, _, htr, _, _, _, _⟩ := GlobalShape.Inv.pendingSpec invS o ho
        have hdst : o.transfer.dst = g.sliceCells dst.val src.val := by
          rw [htr]; exact g.sliceTransfer_dst dst src
        have hcomp : o.transfer.completion =
            some ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ := by
          rw [htr]; exact g.sliceTransfer_completion dst src
        have hbEq : b = ⟨.word (g.readyCell dst.val src.val), .set, g.value, .shmem .release⟩ :=
          Option.some.inj (hbound.symm.trans hcomp)
        have hnotDst : p ∉ o.transfer.dst := by
          rw [hdst, g.sliceCells_mem_iff]
          intro hm; exact hA hm.2.1
        have hneReady : g.readyCell dst.val src.val ≠ p := by
          intro heq; exact hR (congrArg Addr.region heq.symm)
        unfold deliverMemory
        dsimp only [launchOwnRank, GlobalShape.t07Launch]
        rw [hbEq]
        unfold bumpMem
        dsimp only
        rw [w.read_other _ _ _ _ (Ne.symm hneReady)]
        exact foldl_put_other w _ s.mem p (by
          intro pair hpair
          have hmem := List.of_mem_zip hpair
          intro hEq; subst hEq; exact hnotDst hmem.1)
  have haux : ∀ {s t : Config GlobalShape.T07PC} {cs : Schedule},
      Run (launchOwnRank g w) ((launchOwnRank g w).initial init) cs s →
      ∀ {cs' : Schedule}, Run (launchOwnRank g w) s cs' t → t.mem.cell p = s.mem.cell p := by
    intro s t cs hpref cs' hrem
    induction hrem generalizing cs with
    | nil _ => rfl
    | @cons s0 s1 s2 c rest hst _ ih =>
        have hpref1 : Run (launchOwnRank g w) ((launchOwnRank g w).initial init) (cs ++ [c]) s1 :=
          run_append hpref (.cons hst (.nil _))
        have inv0 := GlobalShape.run_inv g w (GlobalShape.init_inv g w hinit) (run_withReach.mp hpref)
        have inv1 := GlobalShape.run_inv g w (GlobalShape.init_inv g w hinit) (run_withReach.mp hpref1)
        exact (ih hpref1).trans (hstep inv0 inv1 hst)
  exact haux (.nil _) hrun

/-! ### Section 5: The four `ownRank` companion theorems (sitting beside signed rows 217–220) -/

/-- Unsigned `#1794` `ownRank` companion sitting beside signed row 217
(`VeriTile.Bench.T07.t07_implementsAll`). On every completed schedule of `launchOwnRank g w`
(`reach := .ownRank`) from any `InitData` state, every in-bounds output cell `C[dst][r, c]`
holds the signed S7.1 `allGatherGemm` value in an FP16-tagged cell (S3 real arithmetic, no
rounding), with `SoundLaunch`, `DRF` at `reach := .ownRank`, and no `Fault`. Carries signed
B3(b) `order : g.RelayStreamOrder` (`same_rank_current_stream_order`). -/
theorem t07_implementsAll_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    ImplementsAll (launchOwnRank g w) init (fun final =>
      ∀ (dst : Fin g.w) (r c : Nat) (hr : r < g.M) (hc : c < g.N),
        final.mem.cell (g.cCell dst.val r c) =
          MemCell.of .fp16 (some (allGatherGemm (specA g aIn) (specB g bIn) dst
            (finProdFinEquiv
              (⟨r / g.rows, (Nat.div_lt_iff_lt_mul g.posRows).mpr (by simpa [GlobalShape.M, Nat.mul_comm] using hr)⟩,
               ⟨r % g.rows, Nat.mod_lt r g.posRows⟩),
             ⟨c, hc⟩, PUnit.unit)))) := by
  refine ⟨⟨t07_soundLaunch_ownRank g w, t07_drf_ownRank g w hinit order,
    t07_no_fault_ownRank g w hinit⟩, ?_⟩
  intro sched final hrun hcomp dst r c hr hc
  rw [← expectedC_eq_allGatherGemm g aIn bIn dst r c hr hc]
  have inv := GlobalShape.run_inv g w (GlobalShape.init_inv g w hinit) (run_withReach.mp hrun)
  obtain ⟨pid, turn, i, j, hturn, hrEq, hcEq⟩ := g.tile_covers_coord dst hr hc
  have hpcNone := hcomp.1 (g.k17Agent dst pid)
  cases GlobalShape.Inv.k17Ctrl inv dst pid with
  | atStart hp0 _ _ => rw [hpcNone] at hp0; cases hp0
  | waitingAt _ _ _ _ _ hp0 _ _ _ _ => rw [hpcNone] at hp0; cases hp0
  | readyAfterWait _ _ _ _ _ hp0 _ _ _ _ => rw [hpcNone] at hp0; cases hp0
  | retired _ hall =>
    have hcell := (hall turn hturn).2 i j (hrEq ▸ hr) (hcEq ▸ hc)
    rw [hrEq, hcEq] at hcell
    exact hcell

/-- Unsigned `#1794` `ownRank` companion sitting beside signed row 219
(`GlobalShape.t07_canCompleteFromEveryPrefix`): every reachable finite prefix of
`launchOwnRank g w` from any `InitData` state can be extended to a completed schedule
(trust `none`). -/
theorem t07_canCompleteFromEveryPrefix_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState} (hinit : g.InitData aIn bIn init) :
    CanCompleteFromEveryPrefix (launchOwnRank g w) init :=
  canCompleteFromEveryPrefix_withReach.mpr (g.t07_canCompleteFromEveryPrefix w hinit)

/-- Unsigned `#1794` `ownRank` companion sitting beside signed row 218
(`GlobalShape.t07_completes`): there exists a completed race-free schedule of `launchOwnRank g w`
from any `InitData` state, given signed B3(b) `order : g.RelayStreamOrder`. -/
theorem t07_completes_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder) :
    Completes (launchOwnRank g w) init := by
  obtain ⟨sched, final, hrun, hcomp⟩ :=
    t07_canCompleteFromEveryPrefix_ownRank g w hinit [] _ (.nil _)
  exact ⟨sched, final, hrun, hcomp, t07_drf_ownRank g w hinit order sched final hrun⟩

/-- Unsigned `#1794` `ownRank` companion sitting beside signed row 220
(`GlobalShape.t07_skipWait_fails`): on `skipWaitLaunchOwnRank g w dst0 pid0` (`reach := .ownRank`),
there exists a concrete completed schedule (`Complete final`) writing `C[dst0][offM pid0, offN pid0]`
from the pre-delivery `aBad` backing (trust `none`). -/
theorem t07_skipWait_fails_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (dst0 : Fin g.w) (pid0 : Fin g.activeCtas)
    (aBad : Nat → Nat → ℝ)
    (hbacked : (g.shape dst0).TileBacked pid0.val (init.view (g.k17Agent dst0 pid0)) aBad (bIn dst0.val)) :
    ∃ sched final,
      Run (skipWaitLaunchOwnRank g w dst0 pid0)
        ((skipWaitLaunchOwnRank g w dst0 pid0).initial init) sched final ∧
      Complete final ∧
      final.mem.cell (g.cCell dst0.val ((g.shape dst0).offM pid0.val) ((g.shape dst0).offN pid0.val)) =
        MemCell.of .fp16 (some (gemmSum (aBad ((g.shape dst0).offM pid0.val))
          (bIn dst0.val ((g.shape dst0).offN pid0.val)) g.K)) := by
  obtain ⟨sched, final, hrun, hcomp, hcell⟩ :=
    g.t07_skipWait_fails w hinit dst0 pid0 aBad hbacked
  exact ⟨sched, final, run_withReach.mpr hrun, hcomp, hcell⟩

/-! ### Section 6: Own-rank two-leg relay HB witness -/

/-- Auxiliary own-rank relay happens-before witness on `launchOwnRank g w`: on every completed
schedule, for every relayed pair `(dst, src)` with relay rank `relay` and every K17 tile
`(pid, turn)` covering `src`, both legs hold strictly at `reach := .ownRank` on their respective
destination ranks:
- leg 1 (`K18 delivery → await_forward → B3(b) → put_segment_signal start → initiate`) for every
  address `p` on rank `relay` (`p.space = .global relay.val`), and
- leg 2 (`put_segment_signal delivery → K17 acquire → K17 GEMM segment`) for every address `p`
  on rank `dst` (`p.space = .global dst.val`). -/
theorem t07_relay_hb_ownRank (g : GlobalShape) (w : CellWrites)
    {aIn bIn : Nat → Nat → Nat → ℝ} {init : DistState}
    (hinit : g.InitData aIn bIn init) (order : g.RelayStreamOrder)
    {sched : Schedule} {final : Config GlobalShape.T07PC}
    (hrun : Run (launchOwnRank g w) ((launchOwnRank g w).initial init) sched final)
    (hcomp : Complete final)
    {dst src : Fin g.w} (hnode : src.val / g.l ≠ dst.val / g.l)
    (hloc : src.val % g.l ≠ dst.val % g.l)
    {pid : Fin g.activeCtas} {turn : Nat} (hturn : turn < (g.shape dst).ctaTurns pid.val)
    (hlo : (g.shape dst).rankBeg ((g.shape dst).tileId pid.val turn) ≤ src.val)
    (hhi : src.val ≤ (g.shape dst).rankEnd ((g.shape dst).tileId pid.val turn)) :
    let relay := RelayOrder.relayRank g.n g.l g.posL dst src
    ∃ i_k18 i_rwait i_rstart i_rinit i_rdeliv i_cwait i_cread,
      g.DeliveredAt relay src final.history i_k18 ∧
      final.history[i_rwait]? = some (Occurrence.issued (g.relayWaitAgent src dst)
        ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩) ∧
      final.history[i_rstart]? = some (Occurrence.issued (g.relayPutAgent src dst)
        ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩) ∧
      final.history[i_rinit]? = some (Occurrence.issued (g.relayPutAgent src dst)
        ⟨g.relayPutAgent src dst, .initiate (g.sliceTransfer dst src), .noValue⟩) ∧
      g.DeliveredAt dst src final.history i_rdeliv ∧
      final.history[i_cwait]? = some (Occurrence.issued (g.k17Agent dst pid)
        ⟨g.k17Agent dst pid, (g.shape dst).waitEvent src.val, .noValue⟩) ∧
      g.K17TurnDoneAt dst pid turn final.history i_cread ∧
      (∀ p : Addr, p.space = .global relay.val →
        HB (launchOwnRank g w) final.history p i_k18 i_rwait ∧
        HB (launchOwnRank g w) final.history p i_rwait i_rstart ∧
        HB (launchOwnRank g w) final.history p i_k18 i_rinit) ∧
      (∀ p : Addr, p.space = .global dst.val →
        HB (launchOwnRank g w) final.history p i_rdeliv i_cwait ∧
        HB (launchOwnRank g w) final.history p i_rdeliv i_cread) := by
  intro relay
  have inv := GlobalShape.run_inv g w (GlobalShape.init_inv g w hinit) (run_withReach.mp hrun)
  have hne : src ≠ dst := fun h => hnode (by rw [h])
  have hpath : RelayOrder.writerPath g.n g.l g.posL dst src = .relayed relay := by
    simp [RelayOrder.writerPath, hnode, hloc, relay]; exact hne
  have hw_eq := g.sliceWriter_relayed hnode hloc
  have hpcNone := hcomp.1 (g.k17Agent dst pid)
  have htd : ∃ i_cread, g.K17TurnDoneAt dst pid turn final.history i_cread := by
    cases GlobalShape.Inv.k17Ctrl inv dst pid with
    | atStart hp0 _ _ => rw [hpcNone] at hp0; cases hp0
    | waitingAt _ _ _ _ _ hp0 _ _ _ _ => rw [hpcNone] at hp0; cases hp0
    | readyAfterWait _ _ _ _ _ hp0 _ _ _ _ => rw [hpcNone] at hp0; cases hp0
    | retired _ hall => exact (hall turn hturn).1
  obtain ⟨i_cread, rdC, wrC, hsegC, hrdC, hwrC, hwaitsC⟩ := htd
  obtain ⟨i_cwait, hlt56, hcwait⟩ := hwaitsC src.val hlo hhi
  have hdeliv_dst : ∃ i_rdeliv < i_cwait, g.DeliveredAt dst src final.history i_rdeliv := by
    generalize he : Occurrence.issued (g.k17Agent dst pid)
      ⟨g.k17Agent dst pid, (g.shape dst).waitEvent src.val, .noValue⟩ = occ at hcwait
    cases GlobalShape.Inv.histSpec inv i_cwait occ hcwait with
    | emptySeg _ => cases he
    | k17Gemm _ _ _ _ _ _ _ _ _ => cases he
    | delivSlice _ _ _ _ _ _ => cases he
    | initSlice _ _ hne' _ =>
        exact False.elim (GlobalShape.sliceWriter_ne_k17 g hne' (Occurrence.issued.inj he).1.symm)
    | relayWaitEv _ _ _ _ _ =>
        have ha := (Occurrence.issued.inj he).1; simp [GlobalShape.relayWaitAgent, GlobalShape.k17Agent] at ha
    | relayMarkEv _ _ _ _ _ =>
        have ha := (Occurrence.issued.inj he).1; simp [GlobalShape.relayWaitAgent, GlobalShape.k17Agent] at ha
    | relayPutWaitEv _ _ _ _ _ =>
        have ha := (Occurrence.issued.inj he).1; simp [GlobalShape.relayPutAgent, GlobalShape.k17Agent] at ha
    | k17WaitEv d2 p2 q' hpub' =>
        have ⟨ha, hev⟩ := Occurrence.issued.inj he
        have hd2 : d2 = dst := Fin.ext (by simp only [GlobalShape.k17Agent, Agent.cta.injEq, Cta.mk.injEq] at ha; exact ha.1.symm)
        subst hd2
        have hq' : q' = src := by
          have hwe := congrArg Emission.event hev
          simp only [Shape.waitEvent, Event.wait.injEq, Counter.word.injEq, Addr.mk.injEq] at hwe
          exact Fin.ext hwe.1.2.2.symm
        subst hq'
        exact hpub' hne
  obtain ⟨i_rdeliv, hlt45, initD, hD_dst⟩ := hdeliv_dst
  have hinit_dst : initD < i_rdeliv ∧
      final.history[initD]? = some (Occurrence.issued (g.sliceWriter dst src)
        ⟨g.sliceWriter dst src, .initiate (g.sliceTransfer dst src), .noValue⟩) := by
    generalize he : Occurrence.delivered (g.sliceWriter dst src) (g.sliceTransfer dst src) initD = occ at hD_dst
    cases GlobalShape.Inv.histSpec inv i_rdeliv occ hD_dst with
    | emptySeg _ => cases he
    | k17Gemm _ _ _ _ _ _ _ _ _ => cases he
    | initSlice _ _ _ _ => cases he
    | relayWaitEv _ _ _ _ _ => cases he
    | relayMarkEv _ _ _ _ _ => cases he
    | relayPutWaitEv _ _ _ _ _ => cases he
    | k17WaitEv _ _ _ _ => cases he
    | delivSlice d0 s0 _ init0 hlt0 hinit0 =>
        have ⟨hown, htr, hidx⟩ := Occurrence.delivered.inj he
        subst hidx
        rw [hown, htr]
        exact ⟨hlt0, hinit0⟩
  have hrelW : ∃ irw irm irs, irw < irm ∧ irm < irs ∧ irs < initD ∧
      final.history[irw]? = some (Occurrence.issued (g.relayWaitAgent src dst)
        ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩) ∧
      final.history[irm]? = some (Occurrence.issued (g.relayWaitAgent src dst)
        ⟨g.relayWaitAgent src dst, (g.relayBook src dst).release, .noValue⟩) ∧
      final.history[irs]? = some (Occurrence.issued (g.relayPutAgent src dst)
        ⟨g.relayPutAgent src dst, (g.relayBook src dst).acquire, .noValue⟩) := by
    have hinit' := hinit_dst.2
    generalize he : Occurrence.issued (g.sliceWriter dst src)
      ⟨g.sliceWriter dst src, .initiate (g.sliceTransfer dst src), .noValue⟩ = occ at hinit'
    cases GlobalShape.Inv.histSpec inv initD occ hinit' with
    | emptySeg _ => cases he
    | k17Gemm _ _ _ _ _ _ _ _ _ => cases he
    | delivSlice _ _ _ _ _ _ => cases he
    | relayWaitEv _ _ _ _ _ =>
        have hev := congrArg Emission.event (Occurrence.issued.inj he).2; cases hev
    | relayMarkEv _ _ _ _ _ =>
        have hev := congrArg Emission.event (Occurrence.issued.inj he).2
        simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release] at hev
    | relayPutWaitEv _ _ _ _ _ =>
        have hev := congrArg Emission.event (Occurrence.issued.inj he).2
        simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.acquire] at hev
    | k17WaitEv _ _ _ _ =>
        have hev := congrArg Emission.event (Occurrence.issued.inj he).2; cases hev
    | initSlice d0 s0 hne0 hrw0 =>
        have ⟨hown, hev⟩ := Occurrence.issued.inj he
        have htr : g.sliceTransfer d0 s0 = g.sliceTransfer dst src :=
          (Event.initiate.inj (congrArg Emission.event hev)).symm
        have hdstEq : g.sliceCells d0.val s0.val = g.sliceCells dst.val src.val := by
          rw [← g.sliceTransfer_dst, htr, g.sliceTransfer_dst]
        have hd0 : d0 = dst ∧ s0 = src := by
          by_contra hne'
          have hne'' : d0.val ≠ dst.val ∨ s0.val ≠ src.val := by
            by_contra h; push Not at h; exact hne' ⟨Fin.ext h.1, Fin.ext h.2⟩
          have hp0 : g.aCell d0.val (s0.val * g.rows + 0) 0 ∈ g.sliceCells d0.val s0.val :=
            g.aCell_mem_sliceCells d0.val s0.val 0 0 g.posRows g.posK
          exact g.sliceCells_disjoint hne'' hp0 (hdstEq ▸ hp0)
        obtain ⟨rfl, rfl⟩ := hd0
        exact hrw0 relay hpath
  obtain ⟨i_rwait, i_rmark, i_rstart, hlt_wm, hlt_ms, hlt_s3, hirw, hirm, hirs⟩ := hrelW
  have hdeliv_rel : ∃ i_k18 < i_rwait, g.DeliveredAt relay src final.history i_k18 := by
    generalize he : Occurrence.issued (g.relayWaitAgent src dst)
      ⟨g.relayWaitAgent src dst, .wait (.word (g.readyCell relay.val src.val)) .eq g.value (.shmem .acquire), .noValue⟩ = occ at hirw
    cases GlobalShape.Inv.histSpec inv i_rwait occ hirw with
    | emptySeg _ => cases he
    | k17Gemm _ _ _ _ _ _ _ _ _ => cases he
    | delivSlice _ _ _ _ _ _ => cases he
    | initSlice _ _ _ _ =>
        have hev := congrArg Emission.event (Occurrence.issued.inj he).2; cases hev
    | relayMarkEv _ _ _ _ _ =>
        have hev := congrArg Emission.event (Occurrence.issued.inj he).2
        simp [GlobalShape.relayBook, CurrentStreamOrder.Bookkeeping.release] at hev
    | relayPutWaitEv _ _ _ _ _ =>
        have ha := (Occurrence.issued.inj he).1; simp [GlobalShape.relayWaitAgent, GlobalShape.relayPutAgent] at ha
    | k17WaitEv _ _ _ _ =>
        have ha := (Occurrence.issued.inj he).1; simp [GlobalShape.relayWaitAgent, GlobalShape.k17Agent] at ha
    | relayWaitEv d1 s1 rel1 _ hdel1 =>
        have hev := congrArg Emission.event (Occurrence.issued.inj he).2
        simp only [Event.wait.injEq, Counter.word.injEq, GlobalShape.readyCell, Addr.mk.injEq, Space.global.injEq] at hev
        have hrel_eq : rel1 = relay ∧ s1 = src := ⟨Fin.ext hev.1.1.symm, Fin.ext hev.1.2.2.symm⟩
        obtain ⟨rfl, rfl⟩ := hrel_eq
        exact hdel1
  obtain ⟨i_k18, hlt12, initK, hD_rel⟩ := hdeliv_rel
  have hinit_put : final.history[initD]? = some (Occurrence.issued (g.relayPutAgent src dst)
      ⟨g.relayPutAgent src dst, .initiate (g.sliceTransfer dst src), .noValue⟩) := by
    simpa [hw_eq] using hinit_dst.2
  refine ⟨i_k18, i_rwait, i_rstart, initD, i_rdeliv, i_cwait, i_cread,
    ⟨initK, hD_rel⟩, hirw, hirs, hinit_put, ⟨initD, hD_dst⟩, hcwait,
    ⟨rdC, wrC, hsegC, hrdC, hwrC, hwaitsC⟩, ?_, ?_⟩
  · intro p hpRel
    have hownRel : p.space = .global (g.relayWaitAgent src dst).rankOf := by
      simpa [GlobalShape.relayWaitAgent, Agent.rankOf, relay] using hpRel
    have hb12 : HB (launchOwnRank g w) final.history p i_k18 i_rwait :=
      hb_shmem_handoff_ownRank hownRel hD_rel (g.sliceTransfer_completion relay src) hirw hlt12
        (GlobalShape.no_write_ready_after_deliv g inv ⟨initK, hD_rel⟩)
    let hgh := build_relay_guardedHistory_ownRank g w hinit order hrun hpath hlt_wm hlt_ms
      hirw hirm hirs
    have hb2s : HB (launchOwnRank g w) final.history p i_rwait i_rstart :=
      CurrentStreamOrder.sourceCompletion (g.relayStreamUse src dst) (g.relayBook src dst)
        ((g.relayBook src dst).plan (g.relayStreamUse src dst)) hgh
        (GlobalShape.hist_onlyAdds_relayMark g inv dst src i_rstart) p (g.relayWaitAgent src dst)
        (by simp [GlobalShape.relayBook])
    have hbs3 : HB (launchOwnRank g w) final.history p i_rstart initD :=
      RelayOrder.hb_po hirs hinit_put hlt_s3 rfl rfl
    exact ⟨hb12, hb2s, (hb12.trans hb2s).trans hbs3⟩
  · intro p hpDst
    have hownDst : p.space = .global (g.k17Agent dst pid).rankOf := by
      simpa [GlobalShape.k17Agent, Agent.rankOf] using hpDst
    have hb45 : HB (launchOwnRank g w) final.history p i_rdeliv i_cwait :=
      hb_shmem_handoff_ownRank hownDst hD_dst (g.sliceTransfer_completion dst src) hcwait hlt45
        (GlobalShape.no_write_ready_after_deliv g inv ⟨initD, hD_dst⟩)
    have hb56 : HB (launchOwnRank g w) final.history p i_cwait i_cread :=
      RelayOrder.hb_po hcwait hsegC hlt56 rfl rfl
    exact ⟨hb45, hb45.trans hb56⟩

/-! ### Section 7: Axiom and trust-assumption audits -/

#axiomsClean t07_soundLaunch_ownRank
#axiomsClean t07_no_fault_ownRank
#axiomsClean t07_drf_ownRank
#axiomsClean t07_exterior_frame_ownRank
#axiomsClean t07_implementsAll_ownRank
#axiomsClean t07_completes_ownRank
#axiomsClean t07_canCompleteFromEveryPrefix_ownRank
#axiomsClean t07_skipWait_fails_ownRank
#axiomsClean t07_relay_hb_ownRank

/--
info: Trust assumptions used by t07_implementsAll_ownRank:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t07_implementsAll_ownRank

/--
info: Trust assumptions used by t07_completes_ownRank:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t07_completes_ownRank

/--
info: Trust assumptions used by t07_canCompleteFromEveryPrefix_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions t07_canCompleteFromEveryPrefix_ownRank

/--
info: Trust assumptions used by t07_skipWait_fails_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions t07_skipWait_fails_ownRank

/--
info: Trust assumptions used by t07_exterior_frame_ownRank:
  none
-/
#guard_msgs in
#print_trust_assumptions t07_exterior_frame_ownRank

/--
info: Trust assumptions used by t07_relay_hb_ownRank:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions t07_relay_hb_ownRank

end
end VeriTile.Bench.T07.AllSchedulesOwnRank

#stmtSurfaceSubset VeriTile.Bench.T07.AllSchedulesOwnRank.t07_implementsAll_ownRank ⊆
  [VeriTile.Bench.T07.AllSchedules.GlobalShape,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.InitData,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.K, VeriTile.Bench.T07.AllSchedules.GlobalShape.M,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.N,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.RelayStreamOrder,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.T07PC,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.cCell,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.posRows,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.rows,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.w,
   VeriTile.Bench.T07.AllSchedulesOwnRank.launchOwnRank, VeriTile.Bench.T07.specA,
   VeriTile.Bench.T07.specB, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Machine.mem, VeriTile.Dist.allGatherGemm,
   VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of, VeriTile.Triton.TileDType.fp16,
   VeriTile.Triton.TileIndex]

#stmtSurfaceSubset VeriTile.Bench.T07.AllSchedulesOwnRank.t07_completes_ownRank ⊆
  [VeriTile.Bench.T07.AllSchedules.GlobalShape,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.InitData,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.RelayStreamOrder,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.T07PC,
   VeriTile.Bench.T07.AllSchedulesOwnRank.launchOwnRank, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.T07.AllSchedulesOwnRank.t07_canCompleteFromEveryPrefix_ownRank ⊆
  [VeriTile.Bench.T07.AllSchedules.GlobalShape,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.InitData,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.T07PC,
   VeriTile.Bench.T07.AllSchedulesOwnRank.launchOwnRank, VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites, VeriTile.Dist.DistState]

#stmtSurfaceSubset VeriTile.Bench.T07.AllSchedulesOwnRank.t07_skipWait_fails_ownRank ⊆
  [VeriTile.Bench.T07.AllSchedules.GlobalShape,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.InitData,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.K,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.T07PC,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.activeCtas,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.cCell,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.k17Agent,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.shape,
   VeriTile.Bench.T07.AllSchedules.GlobalShape.w,
   VeriTile.Bench.T07.AllSchedulesOwnRank.skipWaitLaunchOwnRank,
   VeriTile.Bench.T07.PersistentTurns.Shape.TileBacked,
   VeriTile.Bench.T07.PersistentTurns.Shape.offM, VeriTile.Bench.T07.PersistentTurns.Shape.offN,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Complete, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.DistState.view, VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.mem,
   VeriTile.Dist.Run, VeriTile.Dist.Schedule, VeriTile.Triton.MemCell, VeriTile.Triton.MemCell.of,
   VeriTile.Triton.TileDType.fp16, VeriTile.Triton.gemmSum]
