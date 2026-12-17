import bench.dist.tutorials.T05.Proofs.SymbolicHB

/-! #1810. K11 wave schedule and full judgment for the parameterized launch. -/
namespace VeriTile.Bench.T05.Symbolic
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T05
open VeriTile.Tests.E2ReadsFromDetermined (flag w0 s1 w1 s0 Quiet quiet_free)
open VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole (phase take give)
open VeriTile.Bench.T05.BarrierSpec (preAgent laneAgent preEmission entryEmission postEmission
  K11Initial ctaArriveEmission)
open private bumpMem from VeriTile.Dist.Exec
open private noopSeg preAgent_inj laneAgent_inj preAgent_ne_laneAgent groupEntries fireGroup_frame
  K11Counter k11Recorded k11Tracked k11Recorded_snoc_none k11Recorded_snoc_wait k11Recorded_snoc_bump
  k11_event_accessible flag_inj' run_trans groupEntries_take_inj k11Recorded_snoc_cas
  K11Counter.phase K11Counter.flag K11Counter.stream
  from bench.dist.tutorials.T05.Proofs.BarrierSpec
open private k11BarrierProgram
  from bench.dist.tutorials.T05.Proofs.SymbolicLaunch
open private k11BarrierInv_quiet laneGroup_emission k11ExpectedGroups_length laneFullGroups_length
  laneFullGroups_getElem_zero k11BarrierInv_run
  from bench.dist.tutorials.T05.Proofs.SymbolicInvariant
open private k11Clock_run k11_ready_segment_runs
  from bench.dist.tutorials.T05.Proofs.SymbolicSafety
open private lane_complete_issued
  from bench.dist.tutorials.T05.Proofs.SymbolicHB

/-- Helper: advance a ready `preAgent r` (at `j = 0`) all the way to `none` in 3 steps,
bumping `Stream.streamCounter r false` by 1 and preserving all other `pc`s and counters. -/
private theorem k11_run_pre (threads : Nat) {n : Nat} {w : CellWrites} {s : DistState} (init : K11Initial n s)
    {sched : Schedule} {c : Config (K11BarrierState threads n)}
    (run : Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched c)
    (r : Fin n) (hready : c.pc (preAgent r.val) = some (.ready (.pre r))) :
    ∃ cs c', Run (k11BarrierLaunch threads n w) c cs c' ∧
      c'.pc = Function.update c.pc (preAgent r.val) none ∧
      (∀ ctr, k11Recorded ctr c'.history =
        if ctr = Stream.streamCounter r.val Bool.false
        then k11Recorded ctr c.history + 1 else k11Recorded ctr c.history) ∧
      (∀ (q : Fin n) (t : Fin threads),
        c'.trace.filter (fun y => decide (y.1 = laneAgent q.val t.val)) =
          c.trace.filter (fun y => decide (y.1 = laneAgent q.val t.val))) := by
  have inv := k11BarrierInv_run threads run
  -- Step 1: ready (.pre r) -> waiting (preEmission r) [] (fun _ => .done (preAgent r))
  have hseg : ((k11BarrierLaunch threads n w).program (preAgent r.val)).segment (.pre r) =
      noopSeg (preAgent r.val) := by
    simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt]
  have mv1 : step (k11BarrierLaunch threads n w) c (.agent (preAgent r.val))
      { c with
        history := c.history ++ [.segment (preAgent r.val) ∅ ∅]
        pc := Function.update c.pc (preAgent r.val)
          (some (.waiting (preEmission r.val) [] (fun _ => .done (preAgent r.val)))) } := by
    have hnext : ((k11BarrierLaunch threads n w).program (preAgent r.val)).next (.pre r) c.mem =
        .emitGroup (preEmission r.val) [] (fun _ => .done (preAgent r.val)) := by
      simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt]
    simpa [hseg, noopSeg, hnext, Next.cursor] using
      @step.segment _ (k11BarrierLaunch threads n w) c (preAgent r.val) (.pre r) (noopSeg (preAgent r.val)) c.mem
        hready hseg.symm rfl (fun p hp => by simp [noopSeg] at hp) rfl
  let c₁ : Config (K11BarrierState threads n) :=
    { c with
      history := c.history ++ [.segment (preAgent r.val) ∅ ∅]
      pc := Function.update c.pc (preAgent r.val)
        (some (.waiting (preEmission r.val) [] (fun _ => .done (preAgent r.val)))) }
  have run1 := run_trans run (.cons mv1 (.nil _))
  have inv1 := k11BarrierInv_run threads run1
  have hclk1 := (k11Clock_run threads init run1 (K11Counter.stream r Bool.false)).now
  -- Step 2: fire (preEmission r)
  have hacc : (preEmission r.val).event.AccessibleBy (k11BarrierLaunch threads n w).symm (preEmission r.val).actor :=
    k11_event_accessible (n := n) (a := preAgent r.val) ⟨rfl, .inr ⟨_, rfl, K11Counter.stream r Bool.false⟩⟩
  have hfree : ∀ k p md, (k, p, md) ∈ (preEmission r.val).event.accesses → ¬ InFlight c₁.trace p :=
    fun _ p _ _ => quiet_free (k11BarrierInv_quiet threads inv1) p
  have hnf : ¬ PendingFence c₁.toMachine (preEmission r.val) := by simp [PendingFence, c₁, inv.pending]
  have hfire : Fire (k11BarrierLaunch threads n w) c₁.toMachine (preEmission r.val)
      (bumpMem w c₁.mem ⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩
        (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history))
      c₁.pending (some (.of .nat (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history))) :=
    .bump _ _ _ (fun _ => hclk1)
  have hfg : FireGroup (k11BarrierLaunch threads n w) (preAgent r.val) c₁.toMachine [preEmission r.val]
      ⟨bumpMem w c₁.mem ⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩
        (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history),
       c₁.history ++ [.issued (preAgent r.val) (preEmission r.val)], c₁.pending⟩
      [some (.of .nat (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history))] :=
    .cons hacc hfree hnf hfire (.nil _)
  have hown : ∀ x ∈ [preEmission r.val], x.actor.within (preAgent r.val) := fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx
    simp [preEmission, give, preAgent, Stream.host, Agent.within, Agent.cta?]
  have mv2 : step (k11BarrierLaunch threads n w) c₁ (.agent (preAgent r.val))
      { toMachine := ⟨bumpMem w c₁.mem ⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩
          (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history),
          c₁.history ++ [.issued (preAgent r.val) (preEmission r.val)], c₁.pending⟩
        pc := Function.update c₁.pc (preAgent r.val) (some (.ready (.done (preAgent r.val)))) } :=
    step.fire (k := fun _ => .done (preAgent r.val)) (by simp [c₁]) hown hfg
  let c₂ : Config (K11BarrierState threads n) :=
    { toMachine := ⟨bumpMem w c₁.mem ⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩
        (k11Recorded (Stream.streamCounter r.val Bool.false) c₁.history),
        c₁.history ++ [.issued (preAgent r.val) (preEmission r.val)], c₁.pending⟩
      pc := Function.update c₁.pc (preAgent r.val) (some (.ready (.done (preAgent r.val)))) }
  -- Step 3: ready (.done (preAgent r)) -> none
  have hseg3 : ((k11BarrierLaunch threads n w).program (preAgent r.val)).segment (.done (preAgent r.val)) =
      noopSeg (preAgent r.val) := by
    simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt]
  have hnext3 : ((k11BarrierLaunch threads n w).program (preAgent r.val)).next (.done (preAgent r.val)) c₂.mem = .finish := by
    simp [k11BarrierLaunch, k11BarrierProgram, preAgent, Stream.host, r.isLt]
  have mv3 : step (k11BarrierLaunch threads n w) c₂ (.agent (preAgent r.val))
      { c₂ with
        history := c₂.history ++ [.segment (preAgent r.val) ∅ ∅]
        pc := Function.update c₂.pc (preAgent r.val) none } := by
    simpa [hseg3, noopSeg, hnext3, Next.cursor] using
      @step.segment _ (k11BarrierLaunch threads n w) c₂ (preAgent r.val) (.done (preAgent r.val))
        (noopSeg (preAgent r.val)) c₂.mem (by simp [c₂]) hseg3.symm rfl
        (fun p hp => by simp [noopSeg] at hp) rfl
  refine ⟨[.agent (preAgent r.val), .agent (preAgent r.val), .agent (preAgent r.val)], _,
    .cons mv1 (.cons mv2 (.cons mv3 (.nil _))), ?_, ?_, ?_⟩
  · simp [c₂, c₁, Function.update_idem]
  · intro ctr
    change k11Recorded ctr (((c.history ++ [.segment (preAgent r.val) ∅ ∅]) ++
      [.issued (preAgent r.val) (preEmission r.val)]) ++ [.segment (preAgent r.val) ∅ ∅]) = _
    rw [k11Recorded_snoc_none rfl]
    dsimp only [preEmission, give]
    rw [k11Recorded_snoc_bump, k11Recorded_snoc_none rfl]
    by_cases hctr : ctr = Stream.streamCounter r.val Bool.false
    · simp [hctr, SignalOp.apply]
    · have hne : Stream.streamCounter r.val Bool.false ≠ ctr := Ne.symm hctr
      simp [hctr, hne]
  · intro q t
    have hne : preAgent r.val ≠ laneAgent q.val t.val := preAgent_ne_laneAgent r.val q.val t.val
    simp [c₂, c₁, Machine.trace, Occurrence.event?, preEmission, give, hne]

/-- Advance a ready lane `(r, t)` through one group `j` of `laneFullGroups threads n r t`
whose emissions can fire on the current counter state. -/
private theorem k11_advance_lane_group (threads : Nat) {n : Nat} {w : CellWrites} {s : DistState}
    (init : K11Initial n s) {sched : Schedule} {c : Config (K11BarrierState threads n)}
    (run : Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched c)
    (r : Fin n) (t : Fin threads) (j : Nat) {hd : Emission} {tl : List Emission}
    (hready : ∃ st, c.pc (laneAgent r.val t.val) = some (.ready st))
    (htr : c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
      groupEntries ((laneFullGroups threads n r.val t.val).take j))
    (hget : (laneFullGroups threads n r.val t.val)[j]? = some (hd, tl))
    (hfireOk : ∀ (m : Machine), m.pending = [] → Quiet m.history →
      (∀ ctr, K11Counter n ctr → k11Tracked (k11BarrierLaunch threads n w) m ctr) →
      (∀ ctr, k11Recorded ctr m.history = k11Recorded ctr c.history) →
      ∃ f vs, FireGroup (k11BarrierLaunch threads n w) (laneAgent r.val t.val) m (hd :: tl) f vs) :
    ∃ cs c', Run (k11BarrierLaunch threads n w) c cs c' ∧
      (∃ st', c'.pc = Function.update c.pc (laneAgent r.val t.val) (some (.ready st'))) ∧
      c'.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
        groupEntries ((laneFullGroups threads n r.val t.val).take (j + 1)) ∧
      (∀ (q : Fin n) (u : Fin threads), laneAgent q.val u.val ≠ laneAgent r.val t.val →
        c'.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val)) =
          c.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val))) ∧
      (∀ ctr, k11Recorded ctr c'.history =
        k11Recorded ctr (c.history ++ (hd :: tl).map (.issued (laneAgent r.val t.val)))) := by
  have inv := k11BarrierInv_run threads run
  obtain ⟨st, atPC⟩ := hready
  -- Step 1: ready -> waiting
  obtain ⟨c₁, mv1⟩ := k11_ready_segment_runs threads (w := w) inv atPC
  have run1 := run_trans run (.cons mv1 (.nil _))
  have inv1 := k11BarrierInv_run threads run1
  have hhjlt : j < (laneFullGroups threads n r.val t.val).length := (List.getElem?_eq_some_iff.mp hget).1
  -- Inspect mv1 to see c₁'s pc, history, trace
  cases mv1 with
  | fire atW _ _ => rw [atPC] at atW; cases atW
  | @segment _ pc' seg mem atPC1 code owner acc success =>
    let c₁ : Config (K11BarrierState threads n) :=
      { mem := mem
        history := c.history ++ [.segment (laneAgent r.val t.val) (seg.reads c.mem) (seg.writes c.mem)]
        pending := c.pending
        pc := Function.update c.pc (laneAgent r.val t.val)
          (((k11BarrierLaunch threads n w).program (laneAgent r.val t.val)).next pc' c.mem).cursor }
    have htr1_eq : c₁.trace = c.trace := by simp [c₁, Machine.trace, Occurrence.event?]
    have hrec1 : ∀ ctr, k11Recorded ctr c₁.history = k11Recorded ctr c.history := fun ctr =>
      k11Recorded_snoc_none rfl
    obtain ⟨j₁, hj₁le, htr1, hpc1⟩ := inv1.laneInv r t
    have hj1 : j₁ = j := by
      have : groupEntries ((laneFullGroups threads n r.val t.val).take j₁) =
          groupEntries ((laneFullGroups threads n r.val t.val).take j) := by
        rw [← htr1]; exact (congrArg (List.filter (fun y => decide (y.1 = laneAgent r.val t.val))) htr1_eq).trans htr
      exact groupEntries_take_inj hj₁le (Nat.le_of_lt hhjlt) this
    subst hj1
    -- Because pc' was ready at j < length, c₁.pc (laneAgent r t) must be waiting (hd, tl, k)!
    have hwait : ∃ k, c₁.pc (laneAgent r.val t.val) = some (.waiting hd tl k) := by
      have hpc1_eq : c₁.pc (laneAgent r.val t.val) = (((k11BarrierLaunch threads n w).program (laneAgent r.val t.val)).next pc' c.mem).cursor := by
        simp [c₁]
      cases hcur : c₁.pc (laneAgent r.val t.val) with
      | none =>
        change (match c₁.pc (laneAgent r.val t.val) with | _ => _) at hpc1
        rw [hcur] at hpc1; omega
      | some cur =>
        cases cur with
        | ready st' =>
          cases hnx : ((k11BarrierLaunch threads n w).program (laneAgent r.val t.val)).next pc' c.mem <;>
            simp [hnx, Next.cursor] at hpc1_eq <;> rw [hpc1_eq] at hcur <;> cases hcur
        | waiting hd' tl' k' =>
          change (match c₁.pc (laneAgent r.val t.val) with | _ => _) at hpc1
          rw [hcur] at hpc1
          have hpair := hpc1.1
          rw [hget, Option.some.injEq, Prod.mk.injEq] at hpair
          obtain ⟨rfl, rfl⟩ := hpair
          exact ⟨k', rfl⟩
    obtain ⟨k, atWait⟩ := hwait
    -- Step 2: fire (hd :: tl)
    obtain ⟨final, vals, fg⟩ := hfireOk c₁.toMachine inv1.pending (k11BarrierInv_quiet threads inv1)
      (fun ctr hc => (k11Clock_run threads init run1 hc).now) hrec1
    have hemis := laneGroup_emission threads (List.mem_of_getElem? hget)
    have hown : ∀ x ∈ hd :: tl, x.actor.within (laneAgent r.val t.val) := fun x hx => by
      rw [(hemis x hx).1]; simp [laneAgent, Stream.lane, Agent.within]
    obtain ⟨hh, hp, _, _⟩ := fireGroup_frame fg (fun x hx => (hemis x hx).2.2)
    have mv2 : step (k11BarrierLaunch threads n w) c₁ (.agent (laneAgent r.val t.val))
        { toMachine := final, pc := Function.update c₁.pc (laneAgent r.val t.val) (some (.ready (k vals))) } :=
      .fire atWait hown fg
    refine ⟨[.agent (laneAgent r.val t.val), .agent (laneAgent r.val t.val)], _,
      .cons (.segment atPC1 code owner acc success) (.cons mv2 (.nil _)), ?_, ?_, ?_, ?_⟩
    · exact ⟨k vals, by simp [c₁, Function.update_idem]⟩
    · change final.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) = _
      have htr2 : final.trace = c.trace ++ (hd :: tl).map fun x => (x.actor, x.event) := by
        simp [Machine.trace, hh, c₁, List.filterMap_map, Occurrence.event?]
      rw [htr2, List.filter_append, htr,
        List.filter_eq_self.2 (fun y hy => by
          obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy; exact decide_eq_true (hemis x hx).1),
        List.take_add_one, hget]
      simp [groupEntries]
    · intro q u hne
      change final.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val)) = _
      have htr2 : final.trace = c.trace ++ (hd :: tl).map fun x => (x.actor, x.event) := by
        simp [Machine.trace, hh, c₁, List.filterMap_map, Occurrence.event?]
      have hnone : ((hd :: tl).map fun x => (x.actor, x.event)).filter
          (fun y => decide (y.1 = laneAgent q.val u.val)) = [] :=
        List.filter_eq_nil_iff.2 fun y hy hya => by
          obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
          exact hne ((of_decide_eq_true hya).symm.trans (hemis x hx).1)
      rw [htr2, List.filter_append, hnone, List.append_nil]
    · intro ctr
      change k11Recorded ctr final.history = _
      rw [hh]
      simp only [c₁, k11Recorded, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        Occurrence.event?, List.append_nil]

private theorem k11_finish_lane (threads : Nat) {n : Nat} {w : CellWrites} {s : DistState}
    {sched : Schedule} {c : Config (K11BarrierState threads n)}
    (run : Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched c)
    (r : Fin n) (t : Fin threads)
    (hready : ∃ st, c.pc (laneAgent r.val t.val) = some (.ready st))
    (htr : c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
      groupEntries (laneFullGroups threads n r.val t.val)) :
    ∃ cs c', Run (k11BarrierLaunch threads n w) c cs c' ∧
      c'.pc = Function.update c.pc (laneAgent r.val t.val) none ∧
      (∀ (q : Fin n) (u : Fin threads),
        c'.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val)) =
          c.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val))) ∧
      (∀ ctr, k11Recorded ctr c'.history = k11Recorded ctr c.history) := by
  have inv := k11BarrierInv_run threads run
  obtain ⟨st, atPC⟩ := hready
  obtain ⟨j, hjle, htr0, hpc0⟩ := inv.laneInv r t
  have hjlen : j = (laneFullGroups threads n r.val t.val).length := by
    have : groupEntries ((laneFullGroups threads n r.val t.val).take j) =
        groupEntries ((laneFullGroups threads n r.val t.val).take (laneFullGroups threads n r.val t.val).length) := by
      rw [List.take_length, ← htr, htr0]
    exact groupEntries_take_inj hjle (Nat.le_refl _) this
  subst hjlen
  rw [atPC] at hpc0
  cases st with
  | pre _ => exact False.elim hpc0
  | laneEntry _ _ =>
    obtain ⟨_, _, h0⟩ := hpc0
    simp [laneFullGroups_length threads, k11ExpectedGroups_length threads] at h0
  | laneCursor _ _ _ _ => obtain ⟨_, _, _, hlt, _⟩ := hpc0; omega
  | done a =>
    obtain ⟨rfl, _⟩ := hpc0
    have hseg : ((k11BarrierLaunch threads n w).program (laneAgent r.val t.val)).segment (.done (laneAgent r.val t.val)) =
        noopSeg (laneAgent r.val t.val) := by
      simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
    have hnext : ((k11BarrierLaunch threads n w).program (laneAgent r.val t.val)).next
        (.done (laneAgent r.val t.val)) c.mem = .finish := by
      simp [k11BarrierLaunch, k11BarrierProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
    have mv : step (k11BarrierLaunch threads n w) c (.agent (laneAgent r.val t.val))
        { c with
          history := c.history ++ [.segment (laneAgent r.val t.val) ∅ ∅]
          pc := Function.update c.pc (laneAgent r.val t.val) none } := by
      simpa [hseg, noopSeg, hnext, Next.cursor] using
        @step.segment _ (k11BarrierLaunch threads n w) c (laneAgent r.val t.val)
          (.done (laneAgent r.val t.val)) (noopSeg (laneAgent r.val t.val)) c.mem
          atPC hseg.symm rfl (fun p hp => by simp [noopSeg] at hp) rfl
    exact ⟨[.agent (laneAgent r.val t.val)], _, .cons mv (.nil _), rfl,
      fun _ _ => by simp [Machine.trace, Occurrence.event?],
      fun ctr => k11Recorded_snoc_none rfl⟩

/-- Single bump firing helper for `k11_advance_lane_group threads`. -/
private theorem fireGroup_single_bump (threads : Nat) {n : Nat} {w : CellWrites} {a : Agent} {m : Machine}
    {b : Bump} (hp : m.pending = []) (hq : Quiet m.history) (hc : K11Counter n b.counter)
    (htr : ∀ ctr, K11Counter n ctr → k11Tracked (k11BarrierLaunch threads n w) m ctr) :
    ∃ f vs, FireGroup (k11BarrierLaunch threads n w) a m [⟨a, .bump b, .noValue⟩] f vs := by
  have hacc : (Event.bump b).AccessibleBy (k11BarrierLaunch threads n w).symm a :=
    k11_event_accessible (n := n) (a := a) (e := ⟨a, .bump b, .noValue⟩) ⟨rfl, .inr ⟨b, rfl, hc⟩⟩
  have hfree : ∀ k p md, (k, p, md) ∈ (Event.bump b).accesses → ¬ InFlight m.trace p :=
    fun _ p _ _ => quiet_free hq p
  have hnf : ¬ PendingFence m ⟨a, .bump b, .noValue⟩ := by simp [PendingFence, hp]
  exact ⟨_, _, .cons hacc hfree hnf (.bump _ _ _ (fun _ => htr b.counter hc)) (.nil _)⟩

/-- Single satisfied wait firing helper for `k11_advance_lane_group threads`. -/
private theorem fireGroup_single_wait (threads : Nat) {n : Nat} {w : CellWrites} {a : Agent} {m : Machine}
    {ctr : Counter} {cmp : Cmp} {k : Nat} {md : Mode}
    (hp : m.pending = []) (hq : Quiet m.history) (hc : K11Counter n ctr)
    (htr : ∀ c', K11Counter n c' → k11Tracked (k11BarrierLaunch threads n w) m c')
    (hok : cmp.holds (k11Recorded ctr m.history) k) :
    ∃ f vs, FireGroup (k11BarrierLaunch threads n w) a m [⟨a, .wait ctr cmp k md, .noValue⟩] f vs := by
  have hacc : (Event.wait ctr cmp k md).AccessibleBy (k11BarrierLaunch threads n w).symm a :=
    k11_event_accessible (n := n) (a := a) (e := ⟨a, .wait ctr cmp k md, .noValue⟩) ⟨rfl, .inl ⟨ctr, cmp, k, md, rfl, hc⟩⟩
  have hfree : ∀ k' p md', (k', p, md') ∈ (Event.wait ctr cmp k md).accesses → ¬ InFlight m.trace p :=
    fun _ p _ _ => quiet_free hq p
  have hnf : ¬ PendingFence m ⟨a, .wait ctr cmp k md, .noValue⟩ := by simp [PendingFence, hp]
  exact ⟨_, _, .cons hacc hfree hnf (.wait _ _ _ _ _ _ (htr ctr hc) hok) (.nil _)⟩

/-- Satisfied CAS pair firing helper for `k11_advance_lane_group threads`. -/
private theorem fireGroup_cas_pair (threads : Nat) {n : Nat} {w : CellWrites} {a : Agent} {m : Machine}
    {p : Addr} {exp nv : Nat} {md₁ md₂ : Mode}
    (hp : m.pending = []) (hq : Quiet m.history) (hc : K11Counter n (.word p))
    (htr : ∀ c', K11Counter n c' → k11Tracked (k11BarrierLaunch threads n w) m c')
    (hok : k11Recorded (.word p) m.history = exp) :
    ∃ f vs, FireGroup (k11BarrierLaunch threads n w) a m
      [⟨a, .wait (.word p) .eq exp md₁, .noValue⟩,
       ⟨a, .bump ⟨.word p, .set, nv, md₂⟩, .noValue⟩] f vs := by
  let e₁ : Emission := ⟨a, .wait (.word p) .eq exp md₁, .noValue⟩
  let e₂ : Emission := ⟨a, .bump ⟨.word p, .set, nv, md₂⟩, .noValue⟩
  have hacc₁ : e₁.event.AccessibleBy (k11BarrierLaunch threads n w).symm a :=
    k11_event_accessible (n := n) (a := a) (e := e₁) ⟨rfl, .inl ⟨.word p, .eq, exp, md₁, rfl, hc⟩⟩
  have hfree₁ : ∀ k' q md', (k', q, md') ∈ e₁.event.accesses → ¬ InFlight m.trace q :=
    fun _ q _ _ => quiet_free hq q
  have hnf₁ : ¬ PendingFence m e₁ := by simp [PendingFence, hp]
  have hf₁ : Fire (k11BarrierLaunch threads n w) m e₁ m.mem m.pending (some (.of .nat (k11Recorded (.word p) m.history))) :=
    .wait _ _ _ _ _ _ (htr (.word p) hc) hok
  let m₁ : Machine := ⟨m.mem, m.history ++ [.issued a e₁], m.pending⟩
  have hq₁ : Quiet m₁.history := by
    intro ae hae tf he
    obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
    rcases List.mem_append.mp ho with ho | ho
    · exact hq ae (List.mem_filterMap.mpr ⟨o, ho, heo⟩) tf he
    · simp only [List.mem_singleton] at ho; subst ho
      simp only [Occurrence.event?, Option.some.injEq] at heo
      rw [← heo] at he; cases he
  have hacc₂ : e₂.event.AccessibleBy (k11BarrierLaunch threads n w).symm a :=
    k11_event_accessible (n := n) (a := a) (e := e₂) ⟨rfl, .inr ⟨_, rfl, hc⟩⟩
  have hfree₂ : ∀ k' q md', (k', q, md') ∈ e₂.event.accesses → ¬ InFlight m₁.trace q :=
    fun _ q _ _ => quiet_free hq₁ q
  have hnf₂ : ¬ PendingFence m₁ e₂ := by simp [PendingFence, m₁, hp]
  have hf₂ : Fire (k11BarrierLaunch threads n w) m₁ e₂
      (bumpMem (k11BarrierLaunch threads n w).cells m₁.mem ⟨.word p, .set, nv, md₂⟩ 0) m₁.pending none :=
    .bump _ _ 0 (fun h => by cases h)
  exact ⟨_, _, .cons hacc₁ hfree₁ hnf₁ hf₁ (.cons hacc₂ hfree₂ hnf₂ hf₂ (.nil _))⟩

/-- Wave 1: finish all `preAgent r` (`r ∈ rs`). -/
private theorem k11_wave1 (threads : Nat) {n : Nat} {w : CellWrites} {s : DistState} (init : K11Initial n s)
    (rs : List (Fin n)) (hnodup : rs.Nodup) :
    ∀ {sched} {c : Config (K11BarrierState threads n)},
      Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched c →
      (∀ r ∈ rs, c.pc (preAgent r.val) = some (.ready (.pre r))) →
      ∃ cs c', Run (k11BarrierLaunch threads n w) c cs c' ∧
        (∀ r ∈ rs, c'.pc (preAgent r.val) = none) ∧
        (∀ a, (∀ r ∈ rs, a ≠ preAgent r.val) → c'.pc a = c.pc a) ∧
        (∀ ctr, k11Recorded ctr c'.history =
          if ∃ r ∈ rs, ctr = Stream.streamCounter r.val Bool.false
          then k11Recorded ctr c.history + 1 else k11Recorded ctr c.history) ∧
        (∀ (q : Fin n) (t : Fin threads),
          c'.trace.filter (fun y => decide (y.1 = laneAgent q.val t.val)) =
            c.trace.filter (fun y => decide (y.1 = laneAgent q.val t.val))) := by
  induction rs with
  | nil =>
    intro sched c _ _
    exact ⟨[], c, .nil _, (fun _ h => by cases h), (fun _ _ => rfl), (fun _ => by simp), (fun _ _ => rfl)⟩
  | cons r rest ih =>
    intro sched c run hready
    obtain ⟨hnotmem, hnd⟩ := List.nodup_cons.mp hnodup
    obtain ⟨cs1, c1, r1, hpc1, hrec1, htr1⟩ := k11_run_pre threads init run r (hready r (List.mem_cons_self ..))
    have hready1 : ∀ r' ∈ rest, c1.pc (preAgent r'.val) = some (.ready (.pre r')) := fun r' hr' => by
      rw [hpc1, Function.update_of_ne (fun h => hnotmem (by have := Fin.ext (preAgent_inj h); subst this; exact hr'))]
      exact hready r' (List.mem_cons_of_mem _ hr')
    obtain ⟨cs2, c2, r2, hnone2, hother2, hrec2, htr2⟩ := ih hnd (run_trans run r1) hready1
    refine ⟨cs1 ++ cs2, c2, run_trans r1 r2, ?_, ?_, ?_, fun q t => (htr2 q t).trans (htr1 q t)⟩
    · intro r' hr'
      rcases List.mem_cons.mp hr' with rfl | hr'
      · rw [hother2 _ (fun r'' hr'' h => hnotmem (by have := Fin.ext (preAgent_inj h); subst this; exact hr'')), hpc1]
        simp
      · exact hnone2 r' hr'
    · intro a ha
      rw [hother2 a (fun r' hr' => ha r' (List.mem_cons_of_mem _ hr')), hpc1,
        Function.update_of_ne (ha r (List.mem_cons_self ..))]
    · intro ctr
      rw [hrec2 ctr, hrec1 ctr]
      by_cases h1 : ctr = Stream.streamCounter r.val Bool.false
      · have h2 : ¬ ∃ r' ∈ rest, ctr = Stream.streamCounter r'.val Bool.false := by
          rintro ⟨r', hr', heq⟩
          rw [h1] at heq
          have : r = r' := Fin.ext (by simpa [Stream.streamCounter, Stream.mark] using heq)
          exact hnotmem (this ▸ hr')
        rw [if_neg h2, if_pos h1, if_pos ⟨r, List.mem_cons_self .., h1⟩]
      · simp [h1]

/-- Generic wave over a nodup list of lanes `(r, t)` advancing each by 1 group. -/
private theorem k11_lane_wave (threads : Nat) {n : Nat} {w : CellWrites} {s : DistState}
    (jOf : Fin n → Fin threads → Nat)
    (P : Config (K11BarrierState threads n) → List (Fin n × Fin threads) → Prop)
    (hstep : ∀ {sched c}, Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched c →
      ∀ (r : Fin n) (t : Fin threads) (rest : List (Fin n × Fin threads)),
      (r, t) ∉ rest → P c ((r, t) :: rest) →
      (∃ st, c.pc (laneAgent r.val t.val) = some (.ready st)) →
      c.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
        groupEntries ((laneFullGroups threads n r.val t.val).take (jOf r t)) →
      ∃ cs c', Run (k11BarrierLaunch threads n w) c cs c' ∧
        (∃ st', c'.pc = Function.update c.pc (laneAgent r.val t.val) (some (.ready st'))) ∧
        c'.trace.filter (fun y => decide (y.1 = laneAgent r.val t.val)) =
          groupEntries ((laneFullGroups threads n r.val t.val).take (jOf r t + 1)) ∧
        (∀ (q : Fin n) (u : Fin threads), laneAgent q.val u.val ≠ laneAgent r.val t.val →
          c'.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val)) =
            c.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val))) ∧
        P c' rest)
    (lanes : List (Fin n × Fin threads)) (hnodup : lanes.Nodup) :
    ∀ {sched} {c : Config (K11BarrierState threads n)},
      Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched c →
      P c lanes →
      (∀ p ∈ lanes, ∃ st, c.pc (laneAgent p.1.val p.2.val) = some (.ready st)) →
      (∀ p ∈ lanes, c.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups threads n p.1.val p.2.val).take (jOf p.1 p.2))) →
      ∃ cs c', Run (k11BarrierLaunch threads n w) c cs c' ∧
        P c' [] ∧
        (∀ p ∈ lanes, ∃ st', c'.pc (laneAgent p.1.val p.2.val) = some (.ready st')) ∧
        (∀ a, (∀ p ∈ lanes, a ≠ laneAgent p.1.val p.2.val) → c'.pc a = c.pc a) ∧
        (∀ p ∈ lanes, c'.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
          groupEntries ((laneFullGroups threads n p.1.val p.2.val).take (jOf p.1 p.2 + 1))) ∧
        (∀ (q : Fin n) (u : Fin threads), (q, u) ∉ lanes →
          c'.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val)) =
            c.trace.filter (fun y => decide (y.1 = laneAgent q.val u.val))) := by
  induction lanes with
  | nil =>
    intro sched c _ hP _ _
    exact ⟨[], c, .nil _, hP, (fun _ h => by cases h), (fun _ _ => rfl), (fun _ h => by cases h), (fun _ _ _ => rfl)⟩
  | cons rt rest ih =>
    rcases rt with ⟨r, t⟩
    intro sched c run hP hready htr
    obtain ⟨hnm, hnd⟩ := List.nodup_cons.mp hnodup
    obtain ⟨cs1, c1, r1, ⟨st1, hpc1⟩, htr1_self, htr1_other, hP1⟩ :=
      hstep run r t rest hnm hP (hready (r, t) (List.mem_cons_self ..)) (htr (r, t) (List.mem_cons_self ..))
    have hne_rest : ∀ p ∈ rest, laneAgent p.1.val p.2.val ≠ laneAgent r.val t.val := fun p hp h => by
      obtain ⟨h1, h2⟩ := laneAgent_inj h
      exact hnm (by cases p; have : (r, t) = (_, _) := Prod.ext (Fin.ext h1.symm) (Fin.ext h2.symm); rwa [this])
    have hready1 : ∀ p ∈ rest, ∃ st, c1.pc (laneAgent p.1.val p.2.val) = some (.ready st) := fun p hp => by
      rw [hpc1, Function.update_of_ne (hne_rest p hp)]
      exact hready p (List.mem_cons_of_mem _ hp)
    have htr1 : ∀ p ∈ rest, c1.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups threads n p.1.val p.2.val).take (jOf p.1 p.2)) := fun p hp => by
      rw [htr1_other p.1 p.2 (hne_rest p hp)]
      exact htr p (List.mem_cons_of_mem _ hp)
    obtain ⟨cs2, c2, r2, hP2, hready2, hother2, htr2_in, htr2_out⟩ :=
      ih hnd (run_trans run r1) hP1 hready1 htr1
    refine ⟨cs1 ++ cs2, c2, run_trans r1 r2, hP2, ?_, ?_, ?_, ?_⟩
    · intro p hp
      rcases List.mem_cons.mp hp with rfl | hp
      · rw [hother2 _ (fun p' hp' h => hne_rest p' hp' h.symm), hpc1]
        exact ⟨st1, by simp⟩
      · exact hready2 p hp
    · intro a ha
      rw [hother2 a (fun p hp => ha p (List.mem_cons_of_mem _ hp)), hpc1,
        Function.update_of_ne (ha (r, t) (List.mem_cons_self ..))]
    · intro p hp
      rcases List.mem_cons.mp hp with rfl | hp
      · rw [htr2_out r t hnm, htr1_self]
      · exact htr2_in p hp
    · intro q u hq
      have hne1 : laneAgent q.val u.val ≠ laneAgent r.val t.val := fun h => by
        obtain ⟨h1, h2⟩ := laneAgent_inj h
        exact hq (List.mem_cons.mpr (.inl (Prod.ext (Fin.ext h1) (Fin.ext h2))))
      rw [htr2_out q u (fun h => hq (List.mem_cons_of_mem _ h)), htr1_other q u hne1]

/-- Final wave: finish all ready lanes at `j = L.length` to `pc = none`. -/
private theorem k11_finish_wave (threads : Nat) {n : Nat} {w : CellWrites} {s : DistState}
    (lanes : List (Fin n × Fin threads)) (hnodup : lanes.Nodup) :
    ∀ {sched} {c : Config (K11BarrierState threads n)},
      Run (k11BarrierLaunch threads n w) ((k11BarrierLaunch threads n w).initial s) sched c →
      (∀ p ∈ lanes, ∃ st, c.pc (laneAgent p.1.val p.2.val) = some (.ready st)) →
      (∀ p ∈ lanes, c.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries (laneFullGroups threads n p.1.val p.2.val)) →
      ∃ cs c', Run (k11BarrierLaunch threads n w) c cs c' ∧
        (∀ p ∈ lanes, c'.pc (laneAgent p.1.val p.2.val) = none) ∧
        (∀ a, (∀ p ∈ lanes, a ≠ laneAgent p.1.val p.2.val) → c'.pc a = c.pc a) := by
  induction lanes with
  | nil =>
    intro sched c _ _ _
    exact ⟨[], c, .nil _, (fun _ h => by cases h), (fun _ _ => rfl)⟩
  | cons rt rest ih =>
    rcases rt with ⟨r, t⟩
    intro sched c run hready htr
    obtain ⟨hnm, hnd⟩ := List.nodup_cons.mp hnodup
    obtain ⟨cs1, c1, r1, hpc1, htr1, _⟩ :=
      k11_finish_lane threads run r t (hready (r, t) (List.mem_cons_self ..)) (htr (r, t) (List.mem_cons_self ..))
    have hne_rest : ∀ p ∈ rest, laneAgent p.1.val p.2.val ≠ laneAgent r.val t.val := fun p hp h => by
      obtain ⟨h1, h2⟩ := laneAgent_inj h
      exact hnm (by cases p; have : (r, t) = (_, _) := Prod.ext (Fin.ext h1.symm) (Fin.ext h2.symm); rwa [this])
    obtain ⟨cs2, c2, r2, hnone2, hother2⟩ :=
      ih hnd (run_trans run r1)
        (fun p hp => by rw [hpc1, Function.update_of_ne (hne_rest p hp)]; exact hready p (List.mem_cons_of_mem _ hp))
        (fun p hp => by rw [htr1 p.1 p.2]; exact htr p (List.mem_cons_of_mem _ hp))
    refine ⟨cs1 ++ cs2, c2, run_trans r1 r2, ?_, ?_⟩
    · intro p hp
      rcases List.mem_cons.mp hp with rfl | hp
      · rw [hother2 _ (fun p' hp' h => hne_rest p' hp' h.symm), hpc1]; simp
      · exact hnone2 p hp
    · intro a ha
      rw [hother2 a (fun p hp => ha p (List.mem_cons_of_mem _ hp)), hpc1,
        Function.update_of_ne (ha (r, t) (List.mem_cons_self ..))]

private def allLanes (threads : Nat) (n : Nat) : List (Fin n × Fin threads) :=
  (List.finRange n).flatMap fun r => (List.finRange threads).map fun t => (r, t)

private theorem allLanes_mem (threads : Nat) {n : Nat} (r : Fin n) (t : Fin threads) : (r, t) ∈ allLanes threads n :=
  List.mem_flatMap.mpr ⟨r, List.mem_finRange r, List.mem_map.mpr ⟨t, List.mem_finRange t, rfl⟩⟩

private theorem allLanes_nodup (threads : Nat) (n : Nat) : (allLanes threads n).Nodup := by
  unfold allLanes
  rw [List.nodup_flatMap]
  refine ⟨fun r _ => (List.nodup_finRange threads).map (fun _ _ h => (Prod.mk.inj h).2), ?_⟩
  exact (List.nodup_finRange n).imp fun hne x hx₁ hx₂ => by
    obtain ⟨_, _, h1⟩ := List.mem_map.mp hx₁
    obtain ⟨_, _, h2⟩ := List.mem_map.mp hx₂
    exact hne (Prod.mk.inj (h1.trans h2.symm)).1

private def activeLanes (threads : Nat) (n : Nat) (fits : n ≤ threads) : List (Fin n × Fin threads) :=
  (List.finRange n).flatMap fun r => (List.finRange n).map fun t => (r, ⟨t.val, t.isLt.trans_le fits⟩)

private theorem activeLanes_mem (threads : Nat) {n : Nat} (fits : n ≤ threads) (r : Fin n) (t : Fin threads) :
    (r, t) ∈ activeLanes threads n fits ↔ t.val < n := by
  unfold activeLanes
  simp only [List.mem_flatMap, List.mem_finRange, true_and, List.mem_map, Prod.mk.injEq]
  constructor
  · rintro ⟨_, t', rfl, rfl⟩; exact t'.isLt
  · intro ht; exact ⟨r, ⟨t.val, ht⟩, rfl, Fin.ext rfl⟩

private theorem activeLanes_nodup (threads : Nat) (n : Nat) (fits : n ≤ threads) : (activeLanes threads n fits).Nodup := by
  unfold activeLanes
  rw [List.nodup_flatMap]
  refine ⟨fun r _ => (List.nodup_finRange n).map (fun a b h => Fin.ext (congrArg (Fin.val : Fin threads → Nat) (Prod.mk.inj h).2)), ?_⟩
  exact (List.nodup_finRange n).imp fun hne x hx₁ hx₂ => by
    obtain ⟨_, _, h1⟩ := List.mem_map.mp hx₁
    obtain ⟨_, _, h2⟩ := List.mem_map.mp hx₂
    exact hne (Prod.mk.inj (h1.trans h2.symm)).1

private theorem allLanes_countP_rank (threads : Nat) {n : Nat} (r : Fin n) :
    (allLanes threads n).countP (fun p => decide (p.1 = r)) = threads := by
  unfold allLanes
  have hfm : ∀ (rs : List (Fin n)),
      (rs.flatMap fun q => (List.finRange threads).map fun t => (q, t)).countP
        (fun p => decide (p.1 = r)) =
      (rs.countP (fun q => decide (q = r))) * threads := by
    intro rs
    induction rs with
    | nil => simp
    | cons q rest ih =>
      simp only [List.flatMap_cons, List.countP_append, List.countP_map, List.countP_cons, ih]
      by_cases hqr : q = r
      · subst hqr
        have hmap : ((List.finRange threads).countP (fun _ => Bool.true)) = threads := by
          rw [List.countP_eq_length_filter, List.filter_eq_self.2 (fun _ _ => rfl), List.length_finRange]
        simp [Function.comp_def, hmap, Nat.add_mul, Nat.add_comm]
      · have hmap : ((List.finRange threads).countP (fun _ => Bool.false)) = 0 := by
          rw [List.countP_eq_length_filter, List.filter_eq_nil_iff.2 (fun _ _ => Bool.false_ne_true), List.length_nil]
        simp [Function.comp_def, hqr, hmap]
  rw [hfm]
  have h1 : (List.finRange n).countP (fun q => decide (q = r)) = 1 := by
    have hc : (List.finRange n).count r = 1 := by
      rw [List.Nodup.count (List.nodup_finRange n), if_pos (List.mem_finRange r)]
    simpa [List.count_eq_countP, BEq.beq] using hc
  rw [h1, Nat.one_mul]

private theorem laneFullGroups_getElem_one_active (threads : Nat) {n r t : Nat} (hact : t < n) :
    (laneFullGroups threads n r t)[1]? = some (w0 r t, [s1 r t]) := by
  simp [laneFullGroups, k11ExpectedGroups, hact]

private theorem laneFullGroups_getElem_two_active (threads : Nat) {n r t : Nat} (hact : t < n) :
    (laneFullGroups threads n r t)[2]? = some (w1 r t, [s0 r t]) := by
  simp [laneFullGroups, k11ExpectedGroups, hact]

private theorem laneFullGroups_getElem_ctaArrive (threads : Nat) (n r t : Nat) :
    (laneFullGroups threads n r t)[if t < n then 3 else 1]? = some (ctaArriveEmission r t, []) := by
  by_cases hact : t < n <;> simp [laneFullGroups, k11ExpectedGroups, hact, ctaArriveEmission]

private theorem laneFullGroups_getElem_ctaExit (threads : Nat) (n r t : Nat) :
    (laneFullGroups threads n r t)[if t < n then 4 else 2]? = some (ctaExitEmission threads r t, []) := by
  by_cases hact : t < n <;> simp [laneFullGroups, k11ExpectedGroups, hact, ctaExitEmission]

private theorem laneFullGroups_getElem_post (threads : Nat) (n r t : Nat) :
    (laneFullGroups threads n r t)[if t < n then 5 else 3]? = some (postEmission r t, []) := by
  by_cases hact : t < n <;> simp [laneFullGroups, k11ExpectedGroups, hact]

private theorem laneFullGroups_take_post_done (threads : Nat) (n r t : Nat) :
    (laneFullGroups threads n r t).take ((if t < n then 5 else 3) + 1) = laneFullGroups threads n r t := by
  apply List.take_of_length_le
  by_cases hact : t < n <;> simp [laneFullGroups, k11ExpectedGroups, hact]

/-- **Completion (`Completes`)** of `k11BarrierLaunch threads n w` via an explicit 7-wave schedule
for every rank count `n ≤ threads` and every zero-initialized state `K11Initial n s`. -/
theorem k11BarrierLaunch_completes (threads : Nat) (n : Nat) (fits : n ≤ threads) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) : Completes (k11BarrierLaunch threads n w) s := by
  let l := k11BarrierLaunch threads n w
  let c0 := l.initial s
  have run0 : Run l c0 [] c0 := .nil c0
  -- Wave 1: all preAgent r finish; Stream.streamCounter r false = 1; flags and phases = 0
  obtain ⟨cs1, c1, r1, hpre1, hother1, hrec1, htr1⟩ :=
    k11_wave1 threads init (List.finRange n) (List.nodup_finRange n) run0 (fun r _ => by
      simp [c0, l, Launch.initial, k11BarrierLaunch, preAgent, Stream.host, r.isLt])
  have run1 := run_trans run0 r1
  have hlaneReady1 : ∀ p ∈ allLanes threads n, ∃ st, c1.pc (laneAgent p.1.val p.2.val) = some (.ready st) := fun p _ => by
    rw [hother1 _ (fun r _ => (preAgent_ne_laneAgent r.val p.1.val p.2.val).symm)]
    exact ⟨.laneEntry p.1 p.2, by simp [c0, l, Launch.initial, k11BarrierLaunch, laneAgent, Stream.lane, p.1.isLt, p.2.isLt]⟩
  have hlaneTr1 : ∀ p ∈ allLanes threads n,
      c1.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups threads n p.1.val p.2.val).take 0) := fun p _ => by
    rw [htr1 p.1 p.2]; simp [c0, Launch.initial, Machine.trace, groupEntries]
  have hrec1_stream : ∀ r : Fin n, k11Recorded (Stream.streamCounter r.val Bool.false) c1.history = 1 := fun r => by
    rw [hrec1, if_pos ⟨r, List.mem_finRange r, rfl⟩]; rfl
  have hrec1_flag : ∀ r t : Fin n, k11Recorded (.word (flag r.val t.val)) c1.history = 0 := fun r t => by
    rw [hrec1]
    have hno : ¬ ∃ q ∈ List.finRange n, Counter.word (flag r.val t.val) = Stream.streamCounter q.val Bool.false := by
      rintro ⟨q, _, h⟩; simp [Stream.streamCounter, Stream.mark, flag] at h
    rw [if_neg hno]; rfl
  have hrec1_phase : ∀ r : Fin n, k11Recorded (phase r.val) c1.history = 0 := fun r => by
    rw [hrec1]
    have hno : ¬ ∃ q ∈ List.finRange n, phase r.val = Stream.streamCounter q.val Bool.false := by
      rintro ⟨q, _, h⟩; simp [Stream.streamCounter, phase] at h
    rw [if_neg hno]; rfl
  -- Wave 2: all lanes take entryEmission (j = 0 -> 1); counters unchanged
  let P2 (c : Config (K11BarrierState threads n)) (_ : List (Fin n × Fin threads)) : Prop :=
    (∀ r : Fin n, k11Recorded (Stream.streamCounter r.val Bool.false) c.history = 1) ∧
    (∀ r t : Fin n, k11Recorded (.word (flag r.val t.val)) c.history = 0) ∧
    (∀ r : Fin n, k11Recorded (phase r.val) c.history = 0)
  obtain ⟨cs2, c2, r2, hP2, hready2, hother2, htr2, _⟩ :=
    k11_lane_wave threads (fun _ _ => 0) P2
      (fun run r t rest _ hP hrd htr => by
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, hrec'⟩ :=
          k11_advance_lane_group threads init run r t 0 hrd htr (laneFullGroups_getElem_zero threads n r.val t.val)
            (fun m hp hq htrk hrm =>
              fireGroup_single_wait threads hp hq (K11Counter.stream r Bool.false) htrk
                (by change 1 ≤ k11Recorded _ m.history; rw [hrm, hP.1 r]))
        refine ⟨cs', c', r', hpc', htr_s, htr_o, ?_, ?_, ?_⟩
        · intro q; rw [hrec']; simpa [entryEmission, take, k11Recorded_snoc_wait] using hP.1 q
        · intro q u; rw [hrec']; simpa [entryEmission, take, k11Recorded_snoc_wait] using hP.2.1 q u
        · intro q; rw [hrec']; simpa [entryEmission, take, k11Recorded_snoc_wait] using hP.2.2 q)
      (allLanes threads n) (allLanes_nodup threads n) run1 ⟨hrec1_stream, hrec1_flag, hrec1_phase⟩ hlaneReady1 hlaneTr1
  have run2 := run_trans run1 r2
  have hpre2 : ∀ r : Fin n, c2.pc (preAgent r.val) = none := fun r => by
    rw [hother2 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre1 r (List.mem_finRange r)
  -- Wave 3: active lanes execute (w0 r t, [s1 r t]) (j = 1 -> 2), setting flag t r = 1
  let P3 (c : Config (K11BarrierState threads n)) (rem : List (Fin n × Fin threads)) : Prop :=
    (∀ p ∈ rem, p.2.val < n) ∧
    (∀ (r t : Fin n),
      k11Recorded (.word (flag t.val r.val)) c.history =
        if (r, ⟨t.val, t.isLt.trans_le fits⟩) ∈ rem then 0 else 1) ∧
    (∀ r : Fin n, k11Recorded (phase r.val) c.history = 0)
  obtain ⟨cs3, c3, r3, hP3, hready3_act, hother3, htr3_act, htr3_inact⟩ :=
    k11_lane_wave threads (fun _ _ => 1) P3
      (fun run r t rest hnm hP hrd htr => by
        have hact : t.val < n := hP.1 (r, t) (List.mem_cons_self ..)
        let t' : Fin n := ⟨t.val, hact⟩
        have ht_zero := hP.2.1 r t'
        simp only [t', List.mem_cons_self, ↓reduceIte] at ht_zero
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, hrec'⟩ :=
          k11_advance_lane_group threads init run r t 1 hrd htr (laneFullGroups_getElem_one_active threads hact)
            (fun m hp hq htrk hrm =>
              fireGroup_cas_pair threads hp hq (K11Counter.flag t' r) htrk (by rw [hrm, ht_zero]))
        refine ⟨cs', c', r', hpc', htr_s, htr_o,
          fun p hp => hP.1 p (List.mem_cons_of_mem _ hp), ?_, ?_⟩
        · intro q u
          rw [hrec']
          dsimp only [w0, s1]
          rw [k11Recorded_snoc_cas]
          by_cases hqu : Counter.word (flag u.val q.val) = Counter.word (flag t.val r.val)
          · obtain ⟨hu, hq⟩ := flag_inj' (Counter.word.inj hqu)
            have hq' : q = r := Fin.ext hq
            have hu' : (⟨u.val, u.isLt.trans_le fits⟩ : Fin threads) = t := Fin.ext hu
            subst hq'
            rw [if_pos hqu, hu', if_neg hnm]
          · rw [if_neg hqu, hP.2.1 q u]
            have hne : (q, (⟨u.val, u.isLt.trans_le fits⟩ : Fin threads)) ≠ (r, t) := by
              intro h; apply hqu
              have h1 := congrArg (fun x => x.1.val) h
              have h2 := congrArg (fun x => x.2.val) h
              dsimp at h1 h2; rw [h1, h2]
            simp [List.mem_cons, hne]
        · intro q
          rw [hrec']
          dsimp only [w0, s1]
          rw [k11Recorded_snoc_cas]
          have hne : phase q.val ≠ .word (flag t.val r.val) := by simp [phase]
          rw [if_neg hne, hP.2.2 q])
      (activeLanes threads n fits) (activeLanes_nodup threads n fits) run2
      ⟨fun p hp => (activeLanes_mem threads fits p.1 p.2).mp hp,
       fun r t => by simp [hP2.2.1 t r, activeLanes_mem threads fits r ⟨t.val, t.isLt.trans_le fits⟩, t.isLt],
       hP2.2.2⟩
      (fun p _ => hready2 p (allLanes_mem threads p.1 p.2))
      (fun p _ => htr2 p (allLanes_mem threads p.1 p.2))
  have run3 := run_trans run2 r3
  have hpre3 : ∀ r : Fin n, c3.pc (preAgent r.val) = none := fun r => by
    rw [hother3 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre2 r
  -- Wave 4: active lanes execute (w1 r t, [s0 r t]) (j = 2 -> 3), resetting flag r t = 0
  let P4 (c : Config (K11BarrierState threads n)) (rem : List (Fin n × Fin threads)) : Prop :=
    (∀ p ∈ rem, p.2.val < n) ∧
    (∀ (r t : Fin n),
      k11Recorded (.word (flag r.val t.val)) c.history =
        if (r, ⟨t.val, t.isLt.trans_le fits⟩) ∈ rem then 1 else 0) ∧
    (∀ r : Fin n, k11Recorded (phase r.val) c.history = 0)
  obtain ⟨cs4, c4, r4, hP4, hready4_act, hother4, htr4_act, htr4_inact⟩ :=
    k11_lane_wave threads (fun _ _ => 2) P4
      (fun run r t rest hnm hP hrd htr => by
        have hact : t.val < n := hP.1 (r, t) (List.mem_cons_self ..)
        let t' : Fin n := ⟨t.val, hact⟩
        have ht_one := hP.2.1 r t'
        simp only [t', List.mem_cons_self, ↓reduceIte] at ht_one
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, hrec'⟩ :=
          k11_advance_lane_group threads init run r t 2 hrd htr (laneFullGroups_getElem_two_active threads hact)
            (fun m hp hq htrk hrm =>
              fireGroup_cas_pair threads hp hq (K11Counter.flag r t') htrk (by rw [hrm, ht_one]))
        refine ⟨cs', c', r', hpc', htr_s, htr_o,
          fun p hp => hP.1 p (List.mem_cons_of_mem _ hp), ?_, ?_⟩
        · intro q u
          rw [hrec']
          dsimp only [w1, s0]
          rw [k11Recorded_snoc_cas]
          by_cases hqu : Counter.word (flag q.val u.val) = Counter.word (flag r.val t.val)
          · obtain ⟨hq, hu⟩ := flag_inj' (Counter.word.inj hqu)
            have hq' : q = r := Fin.ext hq
            have hu' : (⟨u.val, u.isLt.trans_le fits⟩ : Fin threads) = t := Fin.ext hu
            subst hq'
            rw [if_pos hqu, hu', if_neg hnm]
          · rw [if_neg hqu, hP.2.1 q u]
            have hne : (q, (⟨u.val, u.isLt.trans_le fits⟩ : Fin threads)) ≠ (r, t) := by
              intro h; apply hqu
              have h1 := congrArg (fun x => x.1.val) h
              have h2 := congrArg (fun x => x.2.val) h
              dsimp at h1 h2; rw [h1, h2]
            simp [List.mem_cons, hne]
        · intro q
          rw [hrec']
          dsimp only [w1, s0]
          rw [k11Recorded_snoc_cas]
          have hne : phase q.val ≠ .word (flag r.val t.val) := by simp [phase]
          rw [if_neg hne, hP.2.2 q])
      (activeLanes threads n fits) (activeLanes_nodup threads n fits) run3
      ⟨fun p hp => (activeLanes_mem threads fits p.1 p.2).mp hp,
       fun r t => by
         have h1 : k11Recorded (.word (flag r.val t.val)) c3.history = 1 := by
           simpa using hP3.2.1 t r
         simp [h1, activeLanes_mem threads fits r ⟨t.val, t.isLt.trans_le fits⟩, t.isLt],
       hP3.2.2⟩
      hready3_act htr3_act
  have run4 := run_trans run3 r4
  have hpre4 : ∀ r : Fin n, c4.pc (preAgent r.val) = none := fun r => by
    rw [hother4 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre3 r
  have hready4_all : ∀ p ∈ allLanes threads n, ∃ st, c4.pc (laneAgent p.1.val p.2.val) = some (.ready st) := fun p _ => by
    by_cases hact : p.2.val < n
    · exact hready4_act p ((activeLanes_mem threads fits p.1 p.2).mpr hact)
    · have hnotin : p ∉ activeLanes threads n fits := fun hm => hact ((activeLanes_mem threads fits p.1 p.2).mp hm)
      have hne_act : ∀ q ∈ activeLanes threads n fits, laneAgent p.1.val p.2.val ≠ laneAgent q.1.val q.2.val := by
        intro q hq heq
        obtain ⟨h1, h2⟩ := laneAgent_inj heq
        exact hnotin (by
          have : p = q := Prod.ext (Fin.ext h1) (Fin.ext h2)
          rwa [this])
      rw [hother4 _ hne_act, hother3 _ hne_act]
      exact hready2 p (allLanes_mem threads p.1 p.2)
  have htr4_all : ∀ p ∈ allLanes threads n,
      c4.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups threads n p.1.val p.2.val).take (if p.2.val < n then 3 else 1)) := fun p _ => by
    by_cases hact : p.2.val < n
    · simp only [hact, ↓reduceIte]
      exact htr4_act p ((activeLanes_mem threads fits p.1 p.2).mpr hact)
    · simp only [hact, ↓reduceIte]
      have hnotin : p ∉ activeLanes threads n fits := fun hm => hact ((activeLanes_mem threads fits p.1 p.2).mp hm)
      rw [htr4_inact p.1 p.2 hnotin, htr3_inact p.1 p.2 hnotin]
      exact htr2 p (allLanes_mem threads p.1 p.2)
  -- Wave 5: all lanes execute ctaArriveEmission (j = (3 or 1) -> (4 or 2)), raising each phase r to threads
  let P5 (c : Config (K11BarrierState threads n)) (rem : List (Fin n × Fin threads)) : Prop :=
    ∀ r : Fin n, k11Recorded (phase r.val) c.history + rem.countP (fun p => decide (p.1 = r)) = threads
  obtain ⟨cs5, c5, r5, hP5, hready5, hother5, htr5, _⟩ :=
    k11_lane_wave threads (fun _ t => if t.val < n then 3 else 1) P5
      (fun run r t rest _ hP hrd htr => by
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, hrec'⟩ :=
          k11_advance_lane_group threads init run r t (if t.val < n then 3 else 1) hrd htr
            (laneFullGroups_getElem_ctaArrive threads n r.val t.val)
            (fun m hp hq htrk _ => fireGroup_single_bump threads hp hq (K11Counter.phase r) htrk)
        refine ⟨cs', c', r', hpc', htr_s, htr_o, fun q => ?_⟩
        rw [hrec']
        dsimp only [ctaArriveEmission]
        simp only [List.map_cons, List.map_nil]
        rw [k11Recorded_snoc_bump]
        have hq := hP q
        simp only [List.countP_cons] at hq
        by_cases hqr : r = q
        · subst hqr
          simp only [↓reduceIte, SignalOp.apply, decide_true] at hq ⊢
          omega
        · have hne : phase r.val ≠ phase q.val := by
            intro h; exact hqr (Fin.ext (by simpa [phase] using h))
          simp only [hne, ↓reduceIte, hqr, decide_false, Bool.false_eq_true] at hq ⊢
          omega)
      (allLanes threads n) (allLanes_nodup threads n) run4
      (fun r => by rw [hP4.2.2 r, allLanes_countP_rank threads r, Nat.zero_add])
      hready4_all htr4_all
  have run5 := run_trans run4 r5
  have hpre5 : ∀ r : Fin n, c5.pc (preAgent r.val) = none := fun r => by
    rw [hother5 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre4 r
  have hphase5 : ∀ r : Fin n, k11Recorded (phase r.val) c5.history = threads := fun r => by
    have := hP5 r; simp at this; exact this
  have htr5' : ∀ p ∈ allLanes threads n,
      c5.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups threads n p.1.val p.2.val).take (if p.2.val < n then 4 else 2)) := fun p hp => by
    have := htr5 p hp
    by_cases hact : p.2.val < n <;> simpa [hact] using this
  -- Wave 6: all lanes execute ctaExitEmission (j = (4 or 2) -> (5 or 3))
  let P6 (c : Config (K11BarrierState threads n)) (_ : List (Fin n × Fin threads)) : Prop :=
    ∀ r : Fin n, k11Recorded (phase r.val) c.history = threads
  obtain ⟨cs6, c6, r6, _, hready6, hother6, htr6, _⟩ :=
    k11_lane_wave threads (fun _ t => if t.val < n then 4 else 2) P6
      (fun run r t rest _ hP hrd htr => by
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, hrec'⟩ :=
          k11_advance_lane_group threads init run r t (if t.val < n then 4 else 2) hrd htr
            (laneFullGroups_getElem_ctaExit threads n r.val t.val)
            (fun m hp hq htrk hrm =>
              fireGroup_single_wait threads hp hq (K11Counter.phase r) htrk
                (by change threads ≤ k11Recorded (phase r.val) m.history; rw [hrm, hP r]))
        refine ⟨cs', c', r', hpc', htr_s, htr_o, fun q => ?_⟩
        rw [hrec']; simpa [ctaExitEmission, k11Recorded_snoc_wait] using hP q)
      (allLanes threads n) (allLanes_nodup threads n) run5 hphase5 hready5 htr5'
  have run6 := run_trans run5 r6
  have hpre6 : ∀ r : Fin n, c6.pc (preAgent r.val) = none := fun r => by
    rw [hother6 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre5 r
  have htr6' : ∀ p ∈ allLanes threads n,
      c6.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries ((laneFullGroups threads n p.1.val p.2.val).take (if p.2.val < n then 5 else 3)) := fun p hp => by
    have := htr6 p hp
    by_cases hact : p.2.val < n <;> simpa [hact] using this
  -- Wave 7: all lanes execute postEmission (j = (5 or 3) -> full length), then finish to pc = none
  obtain ⟨cs7, c7, r7, _, hready7, hother7, htr7, _⟩ :=
    k11_lane_wave threads (fun _ t => if t.val < n then 5 else 3) (fun _ _ => True)
      (fun run r t rest _ _ hrd htr => by
        obtain ⟨cs', c', r', hpc', htr_s, htr_o, _⟩ :=
          k11_advance_lane_group threads init run r t (if t.val < n then 5 else 3) hrd htr
            (laneFullGroups_getElem_post threads n r.val t.val)
            (fun m hp hq htrk _ => fireGroup_single_bump threads hp hq (K11Counter.stream r Bool.true) htrk)
        exact ⟨cs', c', r', hpc', htr_s, htr_o, trivial⟩)
      (allLanes threads n) (allLanes_nodup threads n) run6 trivial hready6 htr6'
  have run7 := run_trans run6 r7
  have hpre7 : ∀ r : Fin n, c7.pc (preAgent r.val) = none := fun r => by
    rw [hother7 _ (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)]
    exact hpre6 r
  have htr7_full : ∀ p ∈ allLanes threads n,
      c7.trace.filter (fun y => decide (y.1 = laneAgent p.1.val p.2.val)) =
        groupEntries (laneFullGroups threads n p.1.val p.2.val) := fun p hp => by
    rw [htr7 p hp, laneFullGroups_take_post_done threads]
  obtain ⟨cs8, c8, r8, hlane8, hother8⟩ :=
    k11_finish_wave threads (allLanes threads n) (allLanes_nodup threads n) run7 hready7 htr7_full
  have run8 := run_trans run7 r8
  have inv8 := k11BarrierInv_run threads run8
  have hcomplete : Complete c8 := by
    refine ⟨?_, fun o ho => by rw [inv8.pending] at ho; cases ho⟩
    intro a
    cases hpc : c8.pc a with
    | none => rfl
    | some cur =>
      rcases inv8.live a (by simp [hpc]) with ⟨r, rfl⟩ | ⟨r, t, rfl⟩
      · have := hother8 (preAgent r.val) (fun p _ => preAgent_ne_laneAgent r.val p.1.val p.2.val)
        rw [hpre7 r] at this; rw [this] at hpc; cases hpc
      · have := hlane8 (r, t) (allLanes_mem threads r t)
        rw [this] at hpc; cases hpc
  exact ⟨_, c8, run8, hcomplete, k11BarrierLaunch_drf threads n w s _ _ run8⟩

/-- Postcondition of the one-round K11 barrier launch over zero-initialized flags:
1. Every rank-pair flag `flag r t` (`r, t : Fin n`) is back at `0`.
2. For every sender rank `r₁`, every receiver rank `r₂`, every lane `t₂ : Fin threads`
   (both active `t₂ < n` and inactive `t₂ ≥ n`), and every cell `p`, rank `r₁`'s
   pre-K11 event and lane `(r₂, t₂)`'s post-K11 event both occur in `f.history` and
   satisfy `HB (k11BarrierLaunch threads n w) f.history p i j`. -/
def K11Post (threads : Nat) (n : Nat) (w : CellWrites) (f : Config (K11BarrierState threads n)) : Prop :=
  (∀ r t : Fin n, (f.mem.cell (flag r.val t.val)).readAs .nat = some 0) ∧
  (∀ (r₁ r₂ : Fin n) (t₂ : Fin threads) (p : Addr),
    ∃ i j,
      f.history[i]? = some (.issued (preAgent r₁.val) (preEmission r₁.val)) ∧
      f.history[j]? = some (.issued (laneAgent r₂.val t₂.val) (postEmission r₂.val t₂.val)) ∧
      HB (k11BarrierLaunch threads n w) f.history p i j)

/-- **`ImplementsAll` for the K11 source-cursor launch** (T05 call shape: one round from
zeroed flags, one CTA of `threads` lanes per rank, `n ≤ threads`). -/
theorem k11BarrierLaunch_implementsAll (threads : Nat) (n : Nat) (fits : n ≤ threads) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) :
    ImplementsAll (k11BarrierLaunch threads n w) s (K11Post threads n w) := by
  refine ⟨k11BarrierLaunch_safe threads n w init, fun sched f run done => ?_⟩
  refine ⟨fun r t => k11BarrierLaunch_flags_zero threads n fits w init run done r t, ?_⟩
  intro r₁ r₂ t₂ p
  have inv := k11BarrierInv_run threads run
  let postIdx : Nat := if t₂.val < n then 7 else 3
  have hpostGet : (groupEntries (laneFullGroups threads n r₂.val t₂.val))[postIdx]? =
      some (laneAgent r₂.val t₂.val, (postEmission r₂.val t₂.val).event) := by
    by_cases hact : t₂.val < n <;>
      simp [postIdx, laneFullGroups, k11ExpectedGroups, hact, groupEntries, postEmission, give]
  obtain ⟨j, atPost, _⟩ := lane_complete_issued threads inv done r₂ t₂ (k := postIdx)
    (e := postEmission r₂.val t₂.val) rfl rfl hpostGet
  obtain ⟨i, atPre, hhb⟩ := k11BarrierLaunch_hb threads n fits w init run r₁ r₂ t₂ p atPost
  exact ⟨i, j, atPre, atPost, hhb⟩

/-- One round for arbitrary CTA width with enough lanes for all peers.
The host provides the zeroed flags and stream markers. Every complete run
restores the flags and orders each rank’s stream release before every lane’s
post marker. The explicit schedule also witnesses completion. -/
theorem k11BarrierLaunch_correct (threads : Nat) (n : Nat) (fits : n ≤ threads) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) :
    ImplementsAll (k11BarrierLaunch threads n w) s (K11Post threads n w) ∧
    Completes (k11BarrierLaunch threads n w) s :=
  ⟨k11BarrierLaunch_implementsAll threads n fits w init, k11BarrierLaunch_completes threads n fits w init⟩

#axiomsClean k11_run_pre
#print_trust_assumptions k11_run_pre
#axiomsClean k11_advance_lane_group
#print_trust_assumptions k11_advance_lane_group
#axiomsClean k11_finish_lane
#print_trust_assumptions k11_finish_lane
#axiomsClean fireGroup_single_bump
#print_trust_assumptions fireGroup_single_bump
#axiomsClean fireGroup_single_wait
#print_trust_assumptions fireGroup_single_wait
#axiomsClean fireGroup_cas_pair
#print_trust_assumptions fireGroup_cas_pair
#axiomsClean k11_wave1
#print_trust_assumptions k11_wave1
#axiomsClean k11_lane_wave
#print_trust_assumptions k11_lane_wave
#axiomsClean k11_finish_wave
#print_trust_assumptions k11_finish_wave
#axiomsClean allLanes_mem
#print_trust_assumptions allLanes_mem
#axiomsClean allLanes_nodup
#print_trust_assumptions allLanes_nodup
#axiomsClean activeLanes_mem
#print_trust_assumptions activeLanes_mem
#axiomsClean activeLanes_nodup
#print_trust_assumptions activeLanes_nodup
#axiomsClean allLanes_countP_rank
#print_trust_assumptions allLanes_countP_rank
#axiomsClean laneFullGroups_getElem_one_active
#print_trust_assumptions laneFullGroups_getElem_one_active
#axiomsClean laneFullGroups_getElem_two_active
#print_trust_assumptions laneFullGroups_getElem_two_active
#axiomsClean laneFullGroups_getElem_ctaArrive
#print_trust_assumptions laneFullGroups_getElem_ctaArrive
#axiomsClean laneFullGroups_getElem_ctaExit
#print_trust_assumptions laneFullGroups_getElem_ctaExit
#axiomsClean laneFullGroups_getElem_post
#print_trust_assumptions laneFullGroups_getElem_post
#axiomsClean laneFullGroups_take_post_done
#print_trust_assumptions laneFullGroups_take_post_done
#axiomsClean k11BarrierLaunch_completes
#print_trust_assumptions k11BarrierLaunch_completes
#axiomsClean k11BarrierLaunch_implementsAll
#print_trust_assumptions k11BarrierLaunch_implementsAll
#axiomsClean k11BarrierLaunch_correct
#print_trust_assumptions k11BarrierLaunch_correct

end VeriTile.Bench.T05.Symbolic

#stmtSurfaceSubset VeriTile.Bench.T05.Symbolic.k11BarrierLaunch_correct ⊆
  [VeriTile.Bench.T05.BarrierSpec.K11Initial, VeriTile.Bench.T05.Symbolic.K11BarrierState,
   VeriTile.Bench.T05.Symbolic.K11Post,
   VeriTile.Bench.T05.Symbolic.k11BarrierLaunch, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll]
