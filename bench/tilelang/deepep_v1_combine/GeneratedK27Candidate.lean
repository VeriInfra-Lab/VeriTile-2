import tests.lean.TileScaleWarpShuffleShared
import bench.tilelang.deepep_v1_combine.NotifyCombineContract

/-!
# K27 shared shuffle, progress on the generated scan warp

Unsigned candidate (#2804, #2597). This uses the step lemmas for #3024's M = 1
scan fixture. Its only live agents are the 32 lanes of warp 0 in CTA 1. The
send-head value 42 selects the nonnegative branch. No statement about the
control CTA, any other warp or the negative-value writeback is implied.
The pure backward scan agrees on this input. A single token cannot have
routing position 42, as the final negative control makes explicit.
-/

namespace VeriTile.Bench.DeepEP.K27Candidate
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.TileLang.Scale.WarpShuffleShared
open VeriTile.Tests.TileScaleWarpShuffleShared
open private cta1 σZero outerOf bodyOf TileScaleWarpShuffleShared.k27Warp0Members TileScaleWarpShuffleShared.k27P'
  k27GenThreads k27RealRosterEnv TileScaleWarpShuffleShared.k27Allocs
  TileScaleWarpShuffleShared.k27Code k27StepSpecs
  from tests.lean.TileScaleWarpShuffleShared
open private K27LanePhase K27StepSpecs K27Inv K27InvData
  K27FullDrf.k27SendHeadAddr K27FullDrf.k27ExAddr k27PhaseCounter K27FullDrf.k27Warp0Members
  K27FullDrf.k27LdEm K27FullDrf.k27BumpEm K27FullDrf.k27WaitEm
  K27FullDrf.k27BumpEv K27FullDrf.k27WaitEv phaseArrivals phaseArrivals_append_bump
  k27Inv_run k27Inv_step k27Inv_init
  k27Inv_no_dataRace k27_runAppend
  from tests.lean.TileScaleWarpShuffleShared
open private K27InvData.no_initiate K27InvData.pending_nil K27InvData.ph K27InvData.pc_match
  K27InvData.count_eq K27InvData.sendHead_val K27InvData.occ_zero K27InvData.bump_count_lane
  K27InvData.non_warp0_none K27InvData.ex0_val K27InvData.ch_val K27InvData.wait_recorded
  K27StepSpecs.hStartWarp0 K27StepSpecs.hLane0Init K27StepSpecs.hLaneGe1Init
  K27StepSpecs.hLane0AfterLd K27StepSpecs.hLaneWait
  K27StepSpecs.hLanePostWait K27StepSpecs.afterLdCur K27StepSpecs.waitCur
  K27StepSpecs.postWaitCur K27LanePhase.bumped K27LanePhase.done K27LanePhase.postWait
  from tests.lean.TileScaleWarpShuffleShared

abbrev State := Dist.Config (Except String Cursor)
abbrev scanCTA : Cta := ⟨0, [1]⟩
abbrev scanLane (j : Nat) := Agent.thread scanCTA 0 j
private abbrev lane (j : Nat) := Agent.thread cta1 0 j

variable {l : Dist.Launch (Except String Cursor)} {S : K27StepSpecs l} {s t : State}
private def Extends (l : Dist.Launch (Except String Cursor)) (s t : State) : Prop :=
  (∃ cs, Run l s cs t) ∧ (∃ r, t.history = s.history ++ r) ∧
  ∀ a, s.pc a = none → t.pc a = none

private theorem Extends.refl : Extends l s s := ⟨⟨[], .nil _⟩, ⟨[], by simp⟩, fun _ => id⟩

private theorem Extends.trans {u : State} (h : Extends l s t) (k : Extends l t u) : Extends l s u := by
  obtain ⟨⟨_, hr⟩, ⟨xs, hx⟩, hf⟩ := h
  obtain ⟨⟨_, kr⟩, ⟨ys, hy⟩, kf⟩ := k
  exact ⟨⟨_, k27_runAppend hr kr⟩, ⟨xs ++ ys, by rw [hy, hx, List.append_assoc]⟩,
    fun a ha => kf a (hf a ha)⟩

private theorem Extends.inv (h : Extends l s t) (i : K27InvData S s) : K27Inv S t := by
  obtain ⟨_, hr⟩ := h.1
  exact k27Inv_run hr ⟨i⟩

private def Arrived (s : State) (j : Fin 32) := 1 ≤ phaseArrivals s.history (lane j)

private theorem Extends.arrived (h : Extends l s t) {j} (a : Arrived s j) : Arrived t j := by
  obtain ⟨r, hr⟩ := h.2.1
  unfold Arrived phaseArrivals at *
  rw [hr, List.filterMap_append, List.countP_append]
  exact Nat.le_add_right_of_le a

private theorem free (i : K27InvData S s) (p : Addr) : ¬ InFlight s.trace p := by
  rintro ⟨t, ht, _⟩
  have hinit : (s.trace.countP (fun x => decide (x.2 = .initiate t))) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx
    obtain ⟨occ, hm, ho⟩ := List.mem_filterMap.mp hx
    simp only [decide_eq_true_eq]
    intro he
    exact (K27InvData.no_initiate i) occ hm x.1 t (by rw [ho, ← he])
  simp [Transfer.pending, hinit] at ht

private theorem noFence (i : K27InvData S s) (x : Emission) : ¬ PendingFence s.toMachine x := by
  rintro (⟨_, ho, _⟩ | ⟨_, _, ho, _⟩) <;> simp [(K27InvData.pending_nil i)] at ho

private theorem localAccess {j : Nat} {p : Addr} (h : p.space = .local cta1 j) :
    AccessibleAt l.symm (lane j) p := by simp [AccessibleAt, Accessible, h, lane]

private theorem exchangeAccess {j k : Nat} : AccessibleAt l.symm (lane j) (K27FullDrf.k27ExAddr k) := by
  simp [AccessibleAt, Accessible, Agent.within, K27FullDrf.k27ExAddr, sharedExchangeAddr, Agent.cta?, lane]

private theorem advance {a : Agent} (h : step l s (.agent a) t) : Extends l s t := by
  refine ⟨⟨_, .cons h (.nil _)⟩, ?_⟩
  cases h with
  | segment pc _ _ _ _ =>
    refine ⟨⟨[_], rfl⟩, fun b hb => ?_⟩
    have hne : b ≠ a := by rintro rfl; rw [hb] at pc; contradiction
    simp [Function.update, hne, hb]
  | fire pc _ events =>
    have hist : ∀ {m es u vs}, FireGroup l a m es u vs → ∃ r, u.history = m.history ++ r := by
      intro m es u vs g
      induction g with
      | nil => exact ⟨[], by simp⟩
      | cons _ _ _ _ _ ih =>
        obtain ⟨r, hr⟩ := ih
        exact ⟨_ :: r, by simpa using hr⟩
    refine ⟨hist events, fun b hb => ?_⟩
    have hne : b ≠ a := by rintro rfl; rw [hb] at pc; contradiction
    simp [Function.update, hne, hb]

private def Enabled (l : Dist.Launch (Except String Cursor)) (s : State) (j : Nat) : Prop :=
  ∃ t, step l s (.agent (lane j)) t

private def Release (l : Dist.Launch (Except String Cursor)) (s : State) (j : Fin 32) : Prop :=
  Enabled l s j ∧ ∃ t, Extends l s t ∧ Arrived t j

private theorem Release.cons {j : Fin 32} (st : step l s (.agent (lane j)) t)
    (r : Release l t j) : Release l s j := by
  obtain ⟨u, e, b⟩ := r.2
  exact ⟨⟨_, st⟩, u, (advance st).trans e, b⟩

private theorem bump (i : K27InvData S s) (j : Fin 32)
    (pc : s.pc (lane j) = some (.waiting (K27FullDrf.k27BumpEm j) [] (fun _ => .ok ((K27StepSpecs.waitCur S) j)))) :
    Release l s j := by
  have st : step l s (.agent (lane j))
      ⟨⟨s.mem, s.history ++ [.issued (lane j) (K27FullDrf.k27BumpEm j)], s.pending⟩,
        Function.update s.pc (lane j) (some (.ready (.ok ((K27StepSpecs.waitCur S) j))))⟩ :=
    .fire pc (by intro x hx; simp at hx; subst x; simp [K27FullDrf.k27BumpEm, Agent.within])
      (.cons (by simp [K27FullDrf.k27BumpEm, K27FullDrf.k27BumpEv, WarpSyncCut.half, WarpSyncCut.phaseObject,
                Event.AccessibleBy, Event.accesses, Bump.accesses])
        (fun _ p _ _ => free i p) (noFence i _)
        (Fire.bump (lane j) ⟨k27PhaseCounter, .add, 1, .atomic .cta .release⟩ _ (fun _ => (K27InvData.count_eq i)))
        (.nil _))
  refine ⟨⟨_, st⟩, _, advance st, ?_⟩
  simp [Arrived, phaseArrivals_append_bump, lane]

private theorem after (i : K27InvData S s)
    (pc : s.pc (lane 0) = some (.ready (.ok (K27StepSpecs.afterLdCur S))))
    (occ : (s.mem.cell ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0) :
    Release l s 0 := by
  obtain ⟨own, ⟨m, run, _⟩, rd, wr, _, nx⟩ := (K27StepSpecs.hLane0AfterLd S) s.mem occ
  have st := step.segment (l := l) pc rfl own (fun p hp => by
    refine ⟨?_, free i p⟩
    rcases hp with h|h
    · exact localAccess (rd _ h)
    · rcases wr _ h with hl|rfl
      · exact localAccess hl
      · exact exchangeAccess) run
  refine Release.cons (j := 0) st ?_
  obtain ⟨k⟩ := (advance st).inv i
  apply bump k
  simp [Function.update, nx, Next.cursor, lane]

private theorem load0 (i : K27InvData S s)
    {k} (pc : s.pc (lane 0) = some (.waiting K27FullDrf.k27LdEm [] k))
    (hk : k [some (VeriTile.Triton.MemCell.of .int 42)] = .ok (K27StepSpecs.afterLdCur S))
    (occ : (s.mem.cell ⟨.local cta1 0, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0) :
    Release l s 0 := by
  have fg : FireGroup l (lane 0) s.toMachine [K27FullDrf.k27LdEm]
      ⟨s.mem, s.history ++ [.issued (lane 0) K27FullDrf.k27LdEm], s.pending⟩ [some (s.mem.cell K27FullDrf.k27SendHeadAddr)] :=
    .cons (by intro _ _ _ h; simp [K27FullDrf.k27LdEm, Event.accesses] at h; rcases h with ⟨rfl, rfl, rfl⟩
              simp [K27FullDrf.k27LdEm, AccessibleAt, Accessible, K27FullDrf.k27SendHeadAddr, cta1, Agent.rankOf])
      (fun _ p _ _ => free i p) (noFence i _)
      (Fire.load (lane 0) K27FullDrf.k27SendHeadAddr .plain) (.nil _)
  have st := step.fire pc (by intro x hx; simp at hx; subst x; simp [K27FullDrf.k27LdEm, Agent.within]) fg
  refine Release.cons (j := 0) st ?_
  obtain ⟨g⟩ := (advance st).inv i
  exact after g (by simp [Function.update, (K27InvData.sendHead_val i), hk]) occ

private theorem release (i : K27InvData S s) (j : Fin 32) (h : ¬ Arrived s j) :
    Release l s j := by
  have pc := (K27InvData.pc_match i) j
  have b := (K27InvData.bump_count_lane i) j
  unfold Arrived lane at h
  cases hp : (K27InvData.ph i) j <;> rw [hp] at pc b <;> try exact (h (by rw [b]; decide)).elim
  case init =>
    by_cases hz : j.val = 0
    · have hj : j = 0 := Fin.ext hz
      subst j
      obtain ⟨own, ⟨m, run, _, occ, _⟩, rd, wr, k, nx, hk⟩ := (K27StepSpecs.hLane0Init S) s.mem
      have st := step.segment (l := l) pc rfl own (fun p hmem => by
        have hn : (↑(0 : Fin 32) : Nat) = 0 := rfl
        rw [hn, rd, Set.empty_union] at hmem
        exact ⟨localAccess (wr p hmem), free i p⟩) run
      refine Release.cons (j := 0) st ?_
      obtain ⟨v⟩ := (advance st).inv i
      exact load0 v (by simp [Function.update, nx, Next.cursor, lane]) hk occ
    · obtain ⟨own, ⟨m, run, _⟩, rd, wr, nx⟩ := (K27StepSpecs.hLaneGe1Init S) j j.isLt hz s.mem
      have st := step.segment (l := l) pc rfl own (fun p hmem => by
        refine ⟨?_, free i p⟩
        rcases hmem with hr|hw
        · exact localAccess (rd _ hr)
        · rcases wr _ hw with hl|rfl
          · exact localAccess hl
          · exact exchangeAccess) run
      refine Release.cons (j := j) st ?_
      obtain ⟨v⟩ := (advance st).inv i
      exact bump v j (by simp [Function.update, nx, Next.cursor, lane])
  case ldWait =>
    rcases pc with ⟨hz, k, hpc, hk⟩
    have hj : j = 0 := Fin.ext hz
    subst j
    exact load0 i hpc hk ((K27InvData.occ_zero i) _ (by rw [hp]; decide))
  case afterLd =>
    have hj : j = 0 := Fin.ext pc.1
    subst j
    exact after i pc.2 ((K27InvData.occ_zero i) _ (by rw [hp]; decide))
  case bumpWait => exact bump i j pc

private def Quorum (s : State) : Prop := ∀ j, Arrived s j

/-- Advance the writer (through its load and store) and each other pre-release
lane up to its own bump. Already-arrived lanes are left alone. -/
private theorem collect (i : K27InvData S s) (js : List (Fin 32)) :
    ∃ t, Extends l s t ∧ ∀ j ∈ js, Arrived t j := by
  induction js generalizing s with
  | nil => exact ⟨s, .refl, by simp⟩
  | cons j js ih =>
    obtain ⟨t, e, h⟩ := ih i
    by_cases a : Arrived t j
    · exact ⟨t, e, by simp only [List.forall_mem_cons]; exact ⟨a,h⟩⟩
    obtain ⟨k⟩ := e.inv i
    obtain ⟨u, f, b⟩ := (release k j a).2
    refine ⟨u, e.trans f, ?_⟩
    intro m hm
    rcases List.mem_cons.mp hm with rfl|hm
    · exact b
    · exact f.arrived (h _ hm)

private theorem arrived_iff (i : K27InvData S s) (j : Fin 32) :
    Arrived s j ↔ K27LanePhase.bumped ((K27InvData.ph i) j) = Bool.true := by
  unfold Arrived lane
  rw [(K27InvData.bump_count_lane i) j]
  cases K27LanePhase.bumped ((K27InvData.ph i) j) <;> decide

private theorem count_iff (i : K27InvData S s) :
    Quorum s ↔ s.count? l.initialCount k27PhaseCounter = some 32 := by
  rw [(K27InvData.count_eq i), Option.some.injEq]
  unfold Quorum
  simp_rw [arrived_iff i]
  have hf := List.length_finRange (n := 32)
  exact ⟨fun h => (List.countP_eq_length.mpr (fun j _ => h j)).trans hf,
    fun h j => List.countP_eq_length.mp (h.trans hf.symm) j (List.mem_finRange _)⟩

private theorem releasedCell (i : K27InvData S s) (q : Quorum s) :
    (s.mem.cell (K27FullDrf.k27ExAddr 0)).readAs .int = some 42 := by
  apply (K27InvData.ex0_val i)
  have h := (arrived_iff i 0).mp (q 0)
  change (K27InvData.ph i) 0 ∈ _
  cases hp : (K27InvData.ph i) 0 <;> rw [hp] at h <;> first | decide | contradiction

private def Retires (l : Dist.Launch (Except String Cursor)) (s : State) (j : Fin 32) : Prop :=
  Enabled l s j ∧ ∃ t, Extends l s t ∧ t.pc (lane j) = none

private theorem Retires.cons {j : Fin 32} (st : step l s (.agent (lane j)) t)
    (r : Retires l t j) : Retires l s j := by
  obtain ⟨u, e, b⟩ := r.2
  exact ⟨⟨_, st⟩, u, (advance st).trans e, b⟩

private def Inputs (s : State) (j : Fin 32) : Prop :=
  (s.mem.cell (K27FullDrf.k27ExAddr 0)).readAs .int = some 42 ∧
  (s.mem.cell ⟨.local cta1 j, ⟨"#warp_occurrence"⟩, 0⟩).readAs .int = some 0 ∧
  (s.mem.cell ⟨.local cta1 j, ⟨"current_head"⟩, 0⟩).readAs .int =
    some (if j.val = 0 then 42 else -1)

private theorem finish (i : K27InvData S s) (j : Fin 32) (inp : Inputs s j)
    (pc : s.pc (lane j) = some (.ready (.ok ((K27StepSpecs.postWaitCur S) j)))) :
    Retires l s j := by
  obtain ⟨own, ⟨m, run, _⟩, rd, wr, nx⟩ :=
    (K27StepSpecs.hLanePostWait S) j j.isLt s.mem inp.1 inp.2.1 inp.2.2
  have st := step.segment (l := l) pc rfl own (fun p hmem => by
    refine ⟨?_, free i p⟩
    rcases hmem with hr|hw
    · rcases rd _ hr with hl|rfl
      · exact localAccess hl
      · exact exchangeAccess
    · exact localAccess (wr _ hw)) run
  exact ⟨⟨_, st⟩, _, advance st, by simp [Function.update, lane, nx, Next.cursor]⟩

private theorem acquire (i : K27InvData S s) (j : Fin 32) (inp : Inputs s j) (q : Quorum s)
    (pc : s.pc (lane j) = some (.waiting (K27FullDrf.k27WaitEm j) [] (fun _ => .ok ((K27StepSpecs.postWaitCur S) j)))) :
    Retires l s j := by
  have fg : FireGroup l (lane j) s.toMachine [K27FullDrf.k27WaitEm j]
      ⟨s.mem, s.history ++ [.issued (lane j) (K27FullDrf.k27WaitEm j)], s.pending⟩ [none] :=
    .cons (by simp [K27FullDrf.k27WaitEm, K27FullDrf.k27WaitEv, WarpSyncCut.half, WarpSyncCut.phaseObject,
                Event.AccessibleBy, Event.accesses])
      (fun _ p _ _ => free i p) (noFence i _)
      (Fire.wait (lane j) k27PhaseCounter .ge 32 (.atomic .cta .acquire) 32
        ((count_iff i).mp q) (show 32 ≥ 32 from le_rfl)) (.nil _)
  have st := step.fire pc (by intro x hx; simp at hx; subst x; simp [K27FullDrf.k27WaitEm, Agent.within]) fg
  refine Retires.cons (j := j) st ?_
  obtain ⟨k⟩ := (advance st).inv i
  exact finish k j inp (by simp [Function.update])

private theorem waitSegment (i : K27InvData S s) (j : Fin 32)
    (pc : s.pc (lane j) = some (.ready (.ok ((K27StepSpecs.waitCur S) j)))) :
    Enabled l s j ∧ (Inputs s j → Quorum s → Retires l s j) := by
  obtain ⟨own, run, rd, wr, nx⟩ := (K27StepSpecs.hLaneWait S) j j.isLt s.mem
  have st := step.segment (l := l) pc rfl own (fun p hp => by simp [rd, wr, lane] at hp) run
  refine ⟨⟨_, st⟩, fun inp q => Retires.cons (j := j) st ?_⟩
  obtain ⟨k⟩ := (advance st).inv i
  exact acquire k j inp (fun b => (advance st).arrived (q b))
    (by simp [Function.update, nx, Next.cursor, lane])

private theorem retire (i : K27InvData S s) (j : Fin 32) (q : Quorum s)
    (live : s.pc (lane j) ≠ none) : Retires l s j := by
  have pc := (K27InvData.pc_match i) j
  have b := (arrived_iff i j).mp (q j)
  cases hp : (K27InvData.ph i) j <;> rw [hp] at pc b <;> try contradiction
  case waitSeg =>
    exact (waitSegment i j pc).2 ⟨releasedCell i q, (K27InvData.occ_zero i) j (by rw [hp]; decide),
      (K27InvData.ch_val i) j (by rw [hp]; decide)⟩ q
  case waitWait =>
    exact acquire i j ⟨releasedCell i q, (K27InvData.occ_zero i) j (by rw [hp]; decide),
      (K27InvData.ch_val i) j (by rw [hp]; decide)⟩ q pc
  case postWait =>
    exact finish i j ⟨releasedCell i q, (K27InvData.occ_zero i) j (by rw [hp]; decide),
      (K27InvData.ch_val i) j (by rw [hp]; decide)⟩ pc

/-- With every release recorded, the acquire phases of the remaining lanes
can run to completion without rescheduling any finished lane. -/
private theorem retireAll (i : K27InvData S s) (q : Quorum s) (js : List (Fin 32)) :
    ∃ t, Extends l s t ∧ ∀ j ∈ js, t.pc (lane j) = none := by
  induction js generalizing s with
  | nil => exact ⟨s, .refl, by simp⟩
  | cons j js ih =>
    obtain ⟨t, e, h⟩ := ih i q
    by_cases a : t.pc (lane j) = none
    · exact ⟨t, e, by simp only [List.forall_mem_cons]; exact ⟨a,h⟩⟩
    obtain ⟨k⟩ := e.inv i
    obtain ⟨u, f, b⟩ := (retire k j (fun m => e.arrived (q m)) a).2
    refine ⟨u, e.trans f, ?_⟩
    intro m hm
    rcases List.mem_cons.mp hm with rfl|hm
    · exact b
    · exact f.2.2 _ (h _ hm)

private theorem extend (i : K27InvData S s) :
    ∃ cs t, Run l s cs t ∧ Complete t := by
  obtain ⟨u, e, h⟩ := collect i (List.finRange 32)
  obtain ⟨k⟩ := e.inv i
  obtain ⟨t, f, ht⟩ := retireAll k (fun j => h _ (List.mem_finRange j)) (List.finRange 32)
  obtain ⟨v⟩ := f.inv k
  obtain ⟨cs, r⟩ := (e.trans f).1
  refine ⟨cs, t, r, fun a => ?_, by simp [K27InvData.pending_nil v]⟩
  by_cases ha : ∃ j : Fin 32, a = lane j
  · obtain ⟨j, rfl⟩ := ha
    exact ht j (List.mem_finRange j)
  exact K27InvData.non_warp0_none v a (fun j hj he => ha ⟨⟨j,hj⟩,he⟩)

private theorem active (i : K27InvData S s) {a : Agent} {p}
    (pc : s.pc a = some p) : ∃ j : Fin 32, a = lane j := by
  by_contra hn
  rw [K27InvData.non_warp0_none i a (fun j hj he => hn ⟨⟨j,hj⟩,he⟩)] at pc
  contradiction

private theorem postQuorum (i : K27InvData S s) (j : Fin 32)
    (h : K27InvData.ph i j = K27LanePhase.postWait) : Quorum s := by
  obtain ⟨n, _, _, all, _⟩ := K27InvData.wait_recorded i j (by rw [h]; decide)
  intro k
  have hk := all (lane k) (by simp [K27FullDrf.k27Warp0Members, lane, k.isLt])
  unfold Arrived phaseArrivals
  rw [← List.take_append_drop n s.history, List.filterMap_append, List.countP_append]
  exact Nat.le_add_right_of_le hk

private theorem noFault (i : K27InvData S s) : ¬ Fault l s := by
  rintro (⟨a, c, hpc, hs, bad⟩ | ⟨o, ho, _⟩)
  · obtain ⟨j, rfl⟩ := active i hpc
    by_cases q : Quorum s
    · exact hs (retire i j q (by rw [hpc]; simp)).1
    by_cases a : Arrived s j
    · have pc := (K27InvData.pc_match i) j
      have b := (arrived_iff i j).mp a
      cases hp : (K27InvData.ph i) j <;> rw [hp] at pc b <;> try contradiction
      · exact hs (waitSegment i j pc).1
      · change s.pc (.thread cta1 0 j.val) = some c at hpc
        rw [pc] at hpc
        cases hpc
        apply bad
        refine ⟨by intro x hx; simp at hx; subst x; simp [K27FullDrf.k27WaitEm, Agent.within],
          [], K27FullDrf.k27WaitEm j, [], _, [], rfl, .nil _, ?_⟩
        refine ⟨by simp [K27FullDrf.k27WaitEm, K27FullDrf.k27WaitEv, WarpSyncCut.half, WarpSyncCut.phaseObject,
                 Event.AccessibleBy, Event.accesses], fun _ p _ _ => free i p, Or.inr ?_⟩
        refine ⟨k27PhaseCounter, .ge, 32, .atomic .cta .acquire, _, rfl, rfl, (K27InvData.count_eq i), ?_⟩
        intro h
        apply q
        rw [count_iff i, (K27InvData.count_eq i)]
        exact congrArg some (Nat.le_antisymm (List.countP_le_length.trans_eq List.length_finRange) h)
      · exact q (postQuorum i j hp)
      · change s.pc (lane j) = none at pc
        rw [pc] at hpc
        contradiction
    · exact hs (release i j a).1
  · simp [(K27InvData.pending_nil i)] at ho

private def lastCell (j : Nat) : Addr := ⟨.local cta1 j, ⟨"last_head"⟩, 0⟩

private def Last (s : State) : Prop :=
  ∀ j : Fin 32, s.pc (lane j) = none → (s.mem.cell (lastCell j)).readAs .int = some 42

private theorem Last.frame {m : DistState} {a : Nat} {n : Option (Dist.Cursor (Except String Cursor))}
    (h : Last s) (frame : ∀ j, j ≠ a → m.cell (lastCell j) = s.mem.cell (lastCell j))
    (own : n = none → (m.cell (lastCell a)).readAs .int = some 42) (hist : History) :
    Last { s with mem := m, history := hist, pc := Function.update s.pc (lane a) n } := by
  intro j hj
  change (m.cell (lastCell j)).readAs .int = some 42
  change Function.update s.pc (lane a) n (lane j) = none at hj
  by_cases he : j.val = a
  · subst a
    exact own (by simpa using hj)
  have hn : lane j ≠ lane a := by simp [lane, he]
  rw [frame _ he]
  exact h _ (by simpa [Function.update, hn] using hj)

/-- On the step that retires a lane, its final segment returns the shared value.
Other agents never write its local state and the three event kinds preserve memory. -/
private theorem last_step (i : K27InvData S s) (h : Last s) {c} (st : step l s c t) : Last t := by
  cases st with
  | deliver ho => simp [K27InvData.pending_nil i] at ho
  | @segment a p seg m atPC code own acc run =>
    subst seg
    obtain ⟨j, rfl⟩ := active i atPC
    have pc := K27InvData.pc_match i j
    change s.pc (.thread cta1 0 j.val) = _ at atPC
    cases hp : K27InvData.ph i j <;> rw [hp] at pc
    · rw [pc] at atPC
      cases atPC
      by_cases z : j.val = 0
      · have hj : j = 0 := Fin.ext z
        subst j
        obtain ⟨_, ⟨_, hx, _, _, frame⟩, _, _, _, nx, _⟩ := K27StepSpecs.hLane0Init S s.mem
        cases Option.some.inj (run.symm.trans hx)
        refine h.frame (a := 0) (fun k hk => frame _ (by simp [lastCell, hk])) ?_ _
        simp [lane, nx, Next.cursor]
      · obtain ⟨_, ⟨_, hx, _, _, _, frame⟩, _, _, nx⟩ := K27StepSpecs.hLaneGe1Init S j j.isLt z s.mem
        cases Option.some.inj (run.symm.trans hx)
        refine h.frame (a := j) (fun k hk => frame _ (by simp [lastCell, hk]) (by
          simp [lastCell, K27FullDrf.k27ExAddr, sharedExchangeAddr])) ?_ _
        simp [lane, nx, Next.cursor]
    · obtain ⟨_, _, eq, _⟩ := pc; rw [eq] at atPC; cases atPC
    · obtain ⟨hz, eq⟩ := pc
      rw [eq] at atPC
      cases atPC
      have hj : j = 0 := Fin.ext hz
      subst j
      obtain ⟨_, ⟨_, hx, _, _, _, _, frame⟩, _, _, _, nx⟩ :=
        K27StepSpecs.hLane0AfterLd S s.mem (K27InvData.occ_zero i 0 (by rw [hp]; decide))
      cases Option.some.inj (run.symm.trans hx)
      refine h.frame (a := 0) (fun k hk => frame _ (by simp [lastCell, hk]) (by
        simp [lastCell, K27FullDrf.k27ExAddr, sharedExchangeAddr])) ?_ _
      simp [lane, nx, Next.cursor]
    · rw [pc] at atPC; cases atPC
    · rw [pc] at atPC
      cases atPC
      obtain ⟨_, hx, _, _, nx⟩ := K27StepSpecs.hLaneWait S j j.isLt s.mem
      cases Option.some.inj (run.symm.trans hx)
      refine h.frame (a := j) (fun _ _ => rfl) ?_ _
      simp [lane, nx, Next.cursor]
    · rw [pc] at atPC; cases atPC
    · rw [pc] at atPC
      cases atPC
      obtain ⟨_, ⟨_, hx, last, frame⟩, _, _, _⟩ :=
        K27StepSpecs.hLanePostWait S j j.isLt s.mem (releasedCell i (postQuorum i j hp))
          (K27InvData.occ_zero i j (by rw [hp]; decide)) (K27InvData.ch_val i j (by rw [hp]; decide))
      cases Option.some.inj (run.symm.trans hx)
      exact h.frame (a := j) (fun k hk => frame _ (by simp [lastCell, hk])) (fun _ => last) _
    · rw [pc] at atPC; cases atPC
  | @fire a x xs k final values atPC _ events =>
    obtain ⟨j, rfl⟩ := active i atPC
    have pc := K27InvData.pc_match i j
    change s.pc (.thread cta1 0 j.val) = _ at atPC
    have unchanged : final.mem = s.mem := by
      cases hp : K27InvData.ph i j <;> rw [hp] at pc
      · rw [pc] at atPC; cases atPC
      · obtain ⟨_, _, eq, _⟩ := pc
        rw [eq] at atPC; cases atPC
        cases events with | cons _ _ _ fired rest => cases rest; cases fired; rfl
      · rw [pc.2] at atPC; cases atPC
      · rw [pc] at atPC; cases atPC
        cases events with | cons _ _ _ fired rest => cases rest; cases fired; rfl
      · rw [pc] at atPC; cases atPC
      · rw [pc] at atPC; cases atPC
        cases events with | cons _ _ _ fired rest => cases rest; cases fired; rfl
      · rw [pc] at atPC; cases atPC
      · rw [pc] at atPC; cases atPC
    intro b hb
    by_cases eq : lane b = lane j
    · simp [Function.update, eq] at hb
    change (final.mem.cell _).readAs .int = _
    rw [unchanged]
    exact h _ (by simpa [Function.update, eq] using hb)

private theorem last_run (i : K27InvData S s) (h : Last s)
    {cs} (r : Run l s cs t) : Last t := by
  induction r with
  | nil => exact h
  | cons st _ ih =>
    obtain ⟨v⟩ := k27Inv_step (S := S) ⟨i⟩ st
    exact ih v (last_step i h st)

/-- A warp that has reached a terminal state has actually passed every acquire:
the history records each wait after the lane-zero release. -/
private theorem waits (i : K27InvData S s) (hc : Complete s) (j : Fin 32) :
    ∃ b a, b < a ∧ a < s.history.length ∧
      s.history[b]? = some (.issued (lane 0) (K27FullDrf.k27BumpEm 0)) ∧
      s.history[a]? = some (.issued (lane j) (K27FullDrf.k27WaitEm j)) := by
  have pc := K27InvData.pc_match i j
  have d : K27InvData.ph i j = K27LanePhase.done := by
    have h := hc.1 (.thread cta1 0 j.val)
    rw [h] at pc
    cases hp : K27InvData.ph i j <;> rw [hp] at pc <;> simp_all only [reduceCtorEq,
      and_false, false_and, exists_false]
  obtain ⟨a, ha, hw, _, _, b, _, hba, _, _, hb, _⟩ :=
    K27InvData.wait_recorded i j (by rw [d]; decide)
  exact ⟨b, a, hba, ha, hb, hw⟩

/-- The exact 32-agent generated scan launch used by the shared-exchange test. -/
noncomputable abbrev scanLaunch (fuel : Nat) (plan : Ops.FillPlan) :=
  bindLaunch k27GenThreads
    (sharedExchangeRewrittenLaunchAt 0 fuel plan k27RealRosterEnv (σZero 42) k27GenThreads
      (outerOf TileScaleWarpShuffleShared.k27P') (bodyOf TileScaleWarpShuffleShared.k27P') [] none {})

def scanInput : DistState := σZero 42

/-- Executable launch-body premise from #3024. -/
def BodyOK : Prop :=
  UnifiedLaunch.launchBody (outerOf TileScaleWarpShuffleShared.k27P')
    (bodyOf TileScaleWarpShuffleShared.k27P') =
      .ok (TileScaleWarpShuffleShared.k27Allocs, TileScaleWarpShuffleShared.k27Code)

private noncomputable def specs (fuel : Nat) (plan : Ops.FillPlan) (hb : BodyOK) :
    K27StepSpecs (scanLaunch fuel plan) :=
  k27StepSpecs fuel plan k27RealRosterEnv hb
    (by simp [k27RealRosterEnv, WarpSyncCut.phaseObject, Primitive.warpPhaseId,
      TileScaleWarpShuffleShared.k27Warp0Members]) rfl

/-- Every finite prefix is fault-free and admits a finite continuation to completion.
This is an existential scheduling property, with no fairness assumption. -/
theorem k27_scan_progress (fuel : Nat) (plan : Ops.FillPlan) (hb : BodyOK) :
    let l := scanLaunch fuel plan
    DRF l scanInput ∧ Completes l scanInput ∧ CanCompleteFromEveryPrefix l scanInput ∧
    ∀ cs f, Run l (l.initial scanInput) cs f → ¬ Fault l f := by
  intro l
  have h := k27Inv_init (specs fuel plan hb) scanInput
    (by simp [scanInput, σZero, K27FullDrf.k27SendHeadAddr])
  have ⟨i⟩ := h
  obtain ⟨cs, f, r, c⟩ := extend i
  refine ⟨fun _ _ hr => k27Inv_no_dataRace (k27Inv_run hr h),
    ⟨cs, f, r, c, k27Inv_no_dataRace (k27Inv_run r h)⟩, ?_, ?_⟩
  · intro _ _ hr
    obtain ⟨k⟩ := k27Inv_run hr h
    exact extend k
  · intro _ _ hr
    obtain ⟨k⟩ := k27Inv_run hr h
    exact noFault k

#axiomsClean k27_scan_progress

/-- Even at completion, `send_head` remains unchanged for this nonnegative input.
Every lane has consumed the acquire and read 42 into its private last_head,
including the 31 lanes without an input load. -/
theorem k27_scan_completed (fuel : Nat) (plan : Ops.FillPlan) (hb : BodyOK)
    (cs : Schedule) (f : State)
    (run : Run (scanLaunch fuel plan) ((scanLaunch fuel plan).initial scanInput) cs f)
    (hc : Complete f) :
    f.mem.cell ⟨.global 0, ⟨"send_head"⟩, 0⟩ = VeriTile.Triton.MemCell.of .int 42 ∧
    (∀ j : Fin 32, (f.mem.cell ⟨.local scanCTA j, ⟨"last_head"⟩, 0⟩).readAs .int = some 42) ∧
    ∀ j : Fin 32, ∃ b a, b < a ∧ a < f.history.length ∧
      f.history[b]? = some (.issued (scanLane 0) ⟨scanLane 0, WarpSyncCut.half [] scanCTA 0 0, .noValue⟩) ∧
      f.history[a]? = some (.issued (scanLane j) ⟨scanLane j, WarpSyncCut.half [] scanCTA 0 1, .noValue⟩) := by
  have h := k27Inv_init (specs fuel plan hb) scanInput
    (by simp [scanInput, σZero, K27FullDrf.k27SendHeadAddr])
  obtain ⟨i⟩ := k27Inv_run run h
  have h0 : Last ((scanLaunch fuel plan).initial scanInput) := by
    intro j
    simp [Launch.initial, lane, K27StepSpecs.hStartWarp0 (specs fuel plan hb) j j.isLt]
  obtain ⟨v⟩ := h
  exact ⟨K27InvData.sendHead_val i, fun j => last_run v h0 run j (hc.1 _), waits i hc⟩

#axiomsClean k27_scan_completed

open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract
open VeriTile.Bench.TileScaleDeepEPV1Combine.NotifyCombineContract

/-- The generated result agrees with the pure single-token backward scan, for
both the running head and the in-place output. The input is read from memory. -/
theorem k27_scan_matches_backward (fuel : Nat) (plan : Ops.FillPlan) (hb : BodyOK)
    (cs : Schedule) (f : State)
    (run : Run (scanLaunch fuel plan) ((scanLaunch fuel plan).initial scanInput) cs f)
    (hc : Complete f) :
    let sh := (combineNotifyViewOfState 1 1 scanInput).sendHead
    (combineNotifyViewOfState 1 1 f.mem).sendHead = k27BackwardScan sh ∧
    ∀ j : Fin 32, (f.mem.cell ⟨.local scanCTA j, ⟨"last_head"⟩, 0⟩).readAs .int =
      some ((k27BackwardScanAux (fun t => sh 0 t 0) 1 le_rfl).1 : Int) := by
  obtain ⟨head, last, _⟩ := k27_scan_completed fuel plan hb cs f run hc
  constructor
  · funext s t d
    have hs : s = 0 := Subsingleton.elim _ _
    have ht : t = 0 := Subsingleton.elim _ _
    have hd : d = 0 := Subsingleton.elim _ _
    subst s t d
    change ((f.mem.cell ⟨.global 0, ⟨"send_head"⟩, 0⟩).readAs .int).getD 0 = _
    rw [head]
    rfl
  · exact last

/-- The value 42 is a shuffle test input. A single routed token has position
zero, so no routing table can turn this scan-only fixture into AfterNotifyCombine. -/
theorem k27_scan_fixture_not_afterNotify (fuel : Nat) (plan : Ops.FillPlan) (hb : BodyOK)
    (cs : Schedule) (f : State)
    (run : Run (scanLaunch fuel plan) ((scanLaunch fuel plan).initial scanInput) cs f)
    (hc : Complete f) (R : MoERouting 1 1) :
    ¬ AfterNotifyCombine R (combineNotifyViewOfState 1 1 f.mem) := by
  rintro ⟨_, _, out⟩
  have value : (combineNotifyViewOfState 1 1 f.mem).sendHead 0 0 0 = 42 := by
    change ((f.mem.cell ⟨.global 0, ⟨"send_head"⟩, 0⟩).readAs .int).getD 0 = _
    rw [(k27_scan_completed fuel plan hb cs f run hc).1]
    rfl
  rw [out] at value
  change k27SendHead R 0 0 0 = 42 at value
  simp [k27SendHead, pos_zero, k27Sentinel, count] at value
  split at value <;> omega

#axiomsClean k27_scan_matches_backward
#axiomsClean k27_scan_fixture_not_afterNotify

end VeriTile.Bench.DeepEP.K27Candidate
