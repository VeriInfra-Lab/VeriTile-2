import bench.dist.tutorials.T05.Proofs.BarrierSpec
import VeriTile.Meta.StatementAudit

/-! #1036 ([K-T05.4]): Public client and three committed negative checks for
`k11BarrierLaunch` (`bench/dist/tutorials/T05/Proofs/BarrierSpec.lean`),
the source-cursor K11 barrier launch in the T05 call shape (one round from
zeroed flags, one CTA of four warps = 128 threads per rank, `n ≤ 128`).

Contents:
1. Positive instantiations on concrete two-rank zero-initialized state
   (`k11_twoRank_correct`, `k11_twoRank_inactive_hb`) and general `n ≤ 128`
   (`k11_general_correct`).
2. Parameterized source-cursor launch `k11MutantLaunch body 2 w` running any
   quoted mutated K11 body through `agentProgramLocal (sourceArgs 2 r t)` in
   the same 128-thread-per-rank launch harness.
3. Three committed negative checks showing that deleting each synchronization
   component from the quoted `barrierAt` body breaks the K11 barrier theorem:
   - Delete acquire CAS (`barrierNoAcquireAt`): `noAcquire_breaks_hb` and
     `noAcquire_breaks_implementsAll` (complete two-rank run where rank 1
     reaches `postEmission 1 0` before rank 0 emits `preEmission 0`).
   - Delete reset CAS (`barrierNoResetAt`, keeping the acquire wait on `1` and
     writing `1` instead of `0`): `noReset_breaks_flags_zero` and
     `noReset_breaks_implementsAll` (complete two-rank run ending with
     `flag 0 1 = 1 ≠ 0`).
   - Delete CTA barrier (`barrierNoCtaBarrierAt`, dropping `__syncthreads()`):
     `noCtaBarrier_breaks_hb` and `noCtaBarrier_breaks_implementsAll`
     (complete two-rank run where inactive lane `(1, 2)` reaches
     `postEmission 1 2` before rank 0 emits `preEmission 0`).
-/

namespace VeriTile.Tests.K11BarrierSpec

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.T05 VeriTile.Bench.T05.RankedBarrier VeriTile.Bench.T05.BarrierSpec
open VeriTile.Tests.E2ReadsFromDetermined (flag w0 s1 w1 s0 Quiet quiet_free)
open VeriTile.Tests.T05Pilot
open VeriTile.Tests.T05Pilot.Whole (phase take give)

open private laneArgs from bench.dist.tutorials.T05.Client
open private prepareLocal blockAgree_empty_of_sameLocal enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private bumpMem from VeriTile.Dist.Exec
open private stmtWriteFreeBool ofStmts_writes_empty_of_bool
  noopSeg preAgent_inj laneAgent_inj preAgent_ne_laneAgent blockAgree_trans
  prepare_agree fireGroup_frame k11Recorded k11Tracked k11Recorded_snoc_none k11Recorded_snoc_bump
  k11Recorded_snoc_wait k11Recorded_snoc_cas flag_inj' run_trans from
  bench.dist.tutorials.T05.Proofs.BarrierSpec

/-! ## 1. Positive Instantiations -/

/-- Concrete zero-initialized `DistState` for `n` ranks: every flag cell and stream
marker starts at `MemCell.of .nat 0`. -/
noncomputable def k11ZeroInit (n : Nat) : DistState :=
  { numRanks := n
    context := (DistState.single default).context
    cell := fun _ => MemCell.of .nat 0 }

theorem k11ZeroInit_initial (n : Nat) : K11Initial n (k11ZeroInit n) :=
  ⟨fun _ _ => rfl, fun _ _ => rfl⟩

/-- Concrete two-rank instantiation of the full K11 source-cursor barrier theorem. -/
theorem k11_twoRank_correct (w : CellWrites) :
    ImplementsAll (k11BarrierLaunch 2 w) (k11ZeroInit 2) (K11Post 2 w) ∧
    Completes (k11BarrierLaunch 2 w) (k11ZeroInit 2) :=
  k11BarrierLaunch_correct 2 (by omega) w (k11ZeroInit_initial 2)

/-- Concrete two-rank HB instantiation on an inactive lane (`t₂ = 2 ≥ 2`): rank 0's
pre-K11 release happens-before rank 1 lane 2's post-K11 marker on every reachable run. -/
theorem k11_twoRank_inactive_hb (w : CellWrites) {sched f}
    (run : Run (k11BarrierLaunch 2 w) ((k11BarrierLaunch 2 w).initial (k11ZeroInit 2)) sched f)
    (p : Addr) {j : Nat}
    (atPost : f.history[j]? = some (.issued (laneAgent 1 2) (postEmission 1 2))) :
    ∃ i, f.history[i]? = some (.issued (preAgent 0) (preEmission 0)) ∧
      HB (k11BarrierLaunch 2 w) f.history p i j :=
  k11BarrierLaunch_hb 2 (by omega) w (k11ZeroInit_initial 2) run
    (0 : Fin 2) (1 : Fin 2) ⟨2, by omega⟩ p atPost

/-- General `n ≤ 128` instantiation re-exported from the client boundary. -/
theorem k11_general_correct (n : Nat) (fits : n ≤ 128) (w : CellWrites) {s : DistState}
    (init : K11Initial n s) :
    ImplementsAll (k11BarrierLaunch n w) s (K11Post n w) ∧
    Completes (k11BarrierLaunch n w) s :=
  k11BarrierLaunch_correct n fits w init

/-! ## 2. Parameterized Source-Cursor Mutant Launch Harness -/

abbrev MutantBody := RegionName → Nat → Nat → Nat → Body

/-- Control state for a mutated K11 body launched in the exact same T05 call shape
as `k11BarrierLaunch` (`agentProgramLocal (sourceArgs n r t)` per lane). -/
inductive K11MutantState (n : Nat) where
  | pre (r : Fin n)
  | laneEntry (r : Fin n) (t : Fin 128)
  | laneCursor (r : Fin n) (t : Fin 128) (pc : VeriTile.Dist.Frontend.TritonDist.Cursor)
  | done (a : Agent)

private noncomputable def k11MutantProgram (body : MutantBody) (n : Nat) (a : Agent) :
    AgentProgram (K11MutantState n) :=
  match a with
  | .cta ⟨r, pid⟩ =>
    if r < n ∧ pid = [1] then
      { segment := fun _ => noopSeg (.cta ⟨r, pid⟩)
        next := fun st _ => match st with
          | .pre r' =>
            if r'.val = r then
              .emitGroup (preEmission r) [] (fun _ => .done (.cta ⟨r, pid⟩))
            else .finish
          | _ => .finish }
    else
      { segment := fun _ => { agent := .cta ⟨r, pid⟩, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
        next := fun _ _ => .finish }
  | .thread ⟨r, pid⟩ 0 t =>
    if h : r < n ∧ pid = [0] ∧ t < 128 then
      { segment := fun st => match st with
          | .laneCursor r' t' pc =>
            if r'.val = r ∧ t'.val = t then
              (agentProgramLocal (sourceArgs n r t)).segment pc
            else noopSeg (.thread ⟨r, pid⟩ 0 t)
          | _ => noopSeg (.thread ⟨r, pid⟩ 0 t)
        next := fun st σ => match st with
          | .laneEntry r' t' =>
            if r'.val = r ∧ t'.val = t then
              .emitGroup (entryEmission r t) []
                (fun _ => .laneCursor ⟨r, h.1⟩ ⟨t, h.2.2⟩ (body "flag" r r n).start)
            else .finish
          | .laneCursor r' t' pc =>
            if r'.val = r ∧ t'.val = t then
              match (agentProgramLocal (sourceArgs n r t)).next pc σ with
              | .emitGroup hd tl k =>
                .emitGroup hd tl fun vs => .laneCursor ⟨r, h.1⟩ ⟨t, h.2.2⟩ (k vs)
              | .finish =>
                .emitGroup (postEmission r t) [] (fun _ => .done (.thread ⟨r, pid⟩ 0 t))
            else .finish
          | _ => .finish }
    else
      { segment := fun _ => { agent := .thread ⟨r, pid⟩ 0 t, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
        next := fun _ _ => .finish }
  | other =>
    { segment := fun _ => { agent := other, run := fun _ => none, reads := fun _ => ∅, writes := fun _ => ∅ }
      next := fun _ _ => .finish }

/-- Source-cursor launch of a mutated K11 body in the exact same geometry, roster,
and stream harness as `k11BarrierLaunch`. -/
noncomputable def k11MutantLaunch (body : MutantBody) (n : Nat) (w : CellWrites) :
    Launch (K11MutantState n) where
  program := k11MutantProgram body n
  start a := match a with
    | .cta ⟨r, pid⟩ => if h : r < n ∧ pid = [1] then some (.pre ⟨r, h.1⟩) else none
    | .thread ⟨r, pid⟩ 0 t =>
      if h : r < n ∧ pid = [0] ∧ t < 128 then some (.laneEntry ⟨r, h.1⟩ ⟨t, h.2.2⟩) else none
    | _ => none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := match c with
    | .phase ⟨r, [0]⟩ 0 => if r < n then some (k11CtaRoster r) else none
    | _ => none
  cells := w

/-- The exact K11 barrier postcondition (`K11Post`) stated on `k11MutantLaunch body n w`. -/
def K11MutantPost (body : MutantBody) (n : Nat) (w : CellWrites)
    (f : Config (K11MutantState n)) : Prop :=
  (∀ r t : Fin n, (f.mem.cell (flag r.val t.val)).readAs .nat = some 0) ∧
  (∀ (r₁ r₂ : Fin n) (t₂ : Fin 128) (p : Addr),
    ∃ i j,
      f.history[i]? = some (.issued (preAgent r₁.val) (preEmission r₁.val)) ∧
      f.history[j]? = some (.issued (laneAgent r₂.val t₂.val) (postEmission r₂.val t₂.val)) ∧
      HB (k11MutantLaunch body n w) f.history p i j)

/-! ## 3. Unified Forward-Execution Engine for `k11MutantLaunch body 2 w` -/

private inductive MCounter : Counter → Prop where
  | stream (r : Fin 2) (b : Bool) : MCounter (Stream.streamCounter r.val b)
  | flag (r t : Fin 2) : MCounter (.word (flag r.val t.val))
  | phase (r : Fin 2) : MCounter (phase r.val)

private structure MutantOk (body : MutantBody) (w : CellWrites)
    (c : Config (K11MutantState 2)) : Prop where
  pending : c.pending = []
  quiet : Quiet c.history
  tracked : ∀ ctr, MCounter ctr → k11Tracked (k11MutantLaunch body 2 w) c.toMachine ctr

private def LaneAt (r : Fin 2) (t : Fin 128) (c : Config (K11MutantState 2))
    (gs : List BarrierGroup) : Prop :=
  ∃ pc, c.pc (laneAgent r.val t.val) = some (.ready (.laneCursor r t pc)) ∧
    pc.ReadFree ∧
    ∃ s₀, BlockAgree ∅ s₀ (c.mem.view (laneAgent r.val t.val)) ∧
      cursorCuts (sourceArgs 2 r.val t.val) pc s₀ gs.length = some gs

private theorem blockAgree_refl_view (σ : DistState) (a : Agent) :
    BlockAgree ∅ (σ.view a) (σ.view a) :=
  blockAgree_empty_of_sameLocal rfl

private theorem mutantOk_initial (body : MutantBody) (w : CellWrites) :
    MutantOk body w ((k11MutantLaunch body 2 w).initial (k11ZeroInit 2)) where
  pending := rfl
  quiet _ h := by simp [Launch.initial] at h
  tracked ctr _ := by
    cases ctr with
    | word p => rfl
    | phase _ _ | rendezvous _ | delivered _ => trivial

private theorem mutant_accessible (body : MutantBody) (w : CellWrites) (a : Agent) (ev : Event)
    (h : (∃ ctr cmp k md, ev = .wait ctr cmp k md ∧ MCounter ctr) ∨
         (∃ b, ev = .bump b ∧ MCounter b.counter)) :
    ev.AccessibleBy (k11MutantLaunch body 2 w).symm a := by
  intro k p md hmem
  rcases h with ⟨ctr, cmp, v, md', rfl, hc⟩ | ⟨b, rfl, hc⟩
  · cases hc <;> simp [Event.accesses, Stream.streamCounter, Stream.mark, flag, phase] at hmem
    · rcases hmem with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, k11MutantLaunch]
    · rcases hmem with ⟨_, rfl, _⟩; simp [AccessibleAt, Accessible, k11MutantLaunch]
  · simp [Event.accesses, Bump.accesses] at hmem
    cases hb : b.counter with
    | word q =>
      rw [hb] at hc hmem; simp at hmem
      rcases hmem with ⟨_, rfl, _⟩
      cases hc <;> simp [AccessibleAt, Accessible, k11MutantLaunch, Stream.mark, flag]
    | phase _ _ | rendezvous _ | delivered _ => rw [hb] at hmem; simp at hmem

private theorem bumpMem_sameLocal (w : CellWrites) (mem : DistState) (b : Bump) (v : Nat)
    (a : Agent) : BlockAgree ∅ (mem.view a) ((bumpMem w mem b v).view a) := by
  cases hctr : b.counter with
  | phase _ _ | rendezvous _ | delivered _ =>
    simp only [bumpMem, hctr]
    exact blockAgree_refl_view mem a
  | word p =>
    simp only [bumpMem, hctr]
    exact blockAgree_empty_of_sameLocal (w.local_frame mem p _ a)

private theorem bumpMem_tracked (body : MutantBody) (w : CellWrites)
    {c : Config (K11MutantState 2)} (ok : MutantOk body w c)
    {a : Agent} {b : Bump} :
    ∀ ctr, MCounter ctr →
      k11Tracked (k11MutantLaunch body 2 w)
        ⟨bumpMem w c.mem b (k11Recorded b.counter c.history),
         c.history ++ [.issued a ⟨a, .bump b, .noValue⟩], c.pending⟩ ctr := by
  intro ctr hctr
  cases ctr with
  | phase _ _ | rendezvous _ | delivered _ => trivial
  | word q =>
    change ((bumpMem w c.mem b (k11Recorded b.counter c.history)).cell q).readAs .nat =
      some (k11Recorded (.word q) (c.history ++ [.issued a ⟨a, .bump b, .noValue⟩]))
    rw [k11Recorded_snoc_bump]
    cases hb : b.counter with
    | phase _ _ | rendezvous _ | delivered _ =>
      simp [bumpMem, hb]
      exact ok.tracked (.word q) hctr
    | word p =>
      by_cases hpq : p = q
      · subst hpq
        simp only [bumpMem, hb, ↓reduceIte]
        rw [w.read_same]; rfl
      · have hne : Counter.word p ≠ Counter.word q := fun h => hpq (Counter.word.inj h)
        simp only [bumpMem, hb, hne, ↓reduceIte]
        rw [w.read_other c.mem p q _ (Ne.symm hpq)]
        exact ok.tracked (.word q) hctr

private theorem quiet_snoc_issued {h : History} (hq : Quiet h) {a : Agent} {e : Emission}
    (hni : ∀ tf, e.event ≠ .initiate tf) : Quiet (h ++ [.issued a e]) := by
  intro ae hae tf he
  obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
  rcases List.mem_append.mp ho with ho | ho
  · exact hq ae (List.mem_filterMap.mpr ⟨o, ho, heo⟩) tf he
  · simp only [List.mem_singleton] at ho; subst ho
    simp only [Occurrence.event?, Option.some.injEq] at heo
    rw [← heo] at he; exact hni tf he

private theorem quiet_snoc_seg {h : History} (hq : Quiet h) {a : Agent} {rd wr : Set Addr} :
    Quiet (h ++ [.segment a rd wr]) := by
  intro ae hae tf he
  obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
  rcases List.mem_append.mp ho with ho | ho
  · exact hq ae (List.mem_filterMap.mpr ⟨o, ho, heo⟩) tf he
  · simp only [List.mem_singleton] at ho; subst ho; simp [Occurrence.event?] at heo

private theorem mutant_fire_bump {body : MutantBody} {w : CellWrites}
    {m : Machine} (hp : m.pending = []) (hq : Quiet m.history)
    (htrk : ∀ ctr, MCounter ctr → k11Tracked (k11MutantLaunch body 2 w) m ctr)
    {a : Agent} {b : Bump} (hc : MCounter b.counter) :
    ∃ vs, FireGroup (k11MutantLaunch body 2 w) a m [⟨a, .bump b, .noValue⟩]
      ⟨bumpMem w m.mem b (k11Recorded b.counter m.history),
       m.history ++ [.issued a ⟨a, .bump b, .noValue⟩], m.pending⟩ vs := by
  have hacc := mutant_accessible body w a (.bump b) (.inr ⟨b, rfl, hc⟩)
  have hfree : ∀ k p md, (k, p, md) ∈ (Event.bump b).accesses → ¬ InFlight m.trace p :=
    fun _ p _ _ => quiet_free hq p
  have hnf : ¬ PendingFence m ⟨a, .bump b, .noValue⟩ := by simp [PendingFence, hp]
  exact ⟨_, .cons hacc hfree hnf (.bump _ _ _ (fun _ => htrk b.counter hc)) (.nil _)⟩

private theorem mutant_fire_wait {body : MutantBody} {w : CellWrites}
    {m : Machine} (hp : m.pending = []) (hq : Quiet m.history)
    (htrk : ∀ ctr, MCounter ctr → k11Tracked (k11MutantLaunch body 2 w) m ctr)
    {a : Agent} {ctr : Counter} {cmp : Cmp} {v : Nat} {md : Mode}
    (hc : MCounter ctr) (hok : cmp.holds (k11Recorded ctr m.history) v) :
    ∃ vs, FireGroup (k11MutantLaunch body 2 w) a m [⟨a, .wait ctr cmp v md, .noValue⟩]
      ⟨m.mem, m.history ++ [.issued a ⟨a, .wait ctr cmp v md, .noValue⟩], m.pending⟩ vs := by
  have hacc := mutant_accessible body w a (.wait ctr cmp v md) (.inl ⟨ctr, cmp, v, md, rfl, hc⟩)
  have hfree : ∀ k p md', (k, p, md') ∈ (Event.wait ctr cmp v md).accesses → ¬ InFlight m.trace p :=
    fun _ p _ _ => quiet_free hq p
  have hnf : ¬ PendingFence m ⟨a, .wait ctr cmp v md, .noValue⟩ := by simp [PendingFence, hp]
  exact ⟨_, .cons hacc hfree hnf (.wait _ _ _ _ _ _ (htrk ctr hc) hok) (.nil _)⟩

private theorem mutant_fire_cas {body : MutantBody} {w : CellWrites}
    {m : Machine} (hp : m.pending = []) (hq : Quiet m.history)
    (htrk : ∀ ctr, MCounter ctr → k11Tracked (k11MutantLaunch body 2 w) m ctr)
    {a : Agent} {p : Addr} {exp nv : Nat} {md₁ md₂ : Mode}
    (hc : MCounter (.word p)) (hok : k11Recorded (.word p) m.history = exp) :
    FireGroup (k11MutantLaunch body 2 w) a m
      [⟨a, .wait (.word p) .eq exp md₁, .noValue⟩,
       ⟨a, .bump ⟨.word p, .set, nv, md₂⟩, .noValue⟩]
      ⟨bumpMem w m.mem ⟨.word p, .set, nv, md₂⟩ 0,
       (m.history ++ [.issued a ⟨a, .wait (.word p) .eq exp md₁, .noValue⟩]) ++
         [.issued a ⟨a, .bump ⟨.word p, .set, nv, md₂⟩, .noValue⟩],
       m.pending⟩
      [some (.of .nat (k11Recorded (.word p) m.history)), none] := by
  let e₁ : Emission := ⟨a, .wait (.word p) .eq exp md₁, .noValue⟩
  let e₂ : Emission := ⟨a, .bump ⟨.word p, .set, nv, md₂⟩, .noValue⟩
  have hacc₁ := mutant_accessible body w a e₁.event (.inl ⟨.word p, .eq, exp, md₁, rfl, hc⟩)
  have hfree₁ : ∀ k q md', (k, q, md') ∈ e₁.event.accesses → ¬ InFlight m.trace q :=
    fun _ q _ _ => quiet_free hq q
  have hnf₁ : ¬ PendingFence m e₁ := by simp [PendingFence, hp]
  have hf₁ : Fire (k11MutantLaunch body 2 w) m e₁ m.mem m.pending
      (some (.of .nat (k11Recorded (.word p) m.history))) :=
    .wait _ _ _ _ _ _ (htrk (.word p) hc) hok
  let m₁ : Machine := ⟨m.mem, m.history ++ [.issued a e₁], m.pending⟩
  have hq₁ : Quiet m₁.history := quiet_snoc_issued hq (fun _ h => by cases h)
  have hacc₂ := mutant_accessible body w a e₂.event (.inr ⟨_, rfl, hc⟩)
  have hfree₂ : ∀ k q md', (k, q, md') ∈ e₂.event.accesses → ¬ InFlight m₁.trace q :=
    fun _ q _ _ => quiet_free hq₁ q
  have hnf₂ : ¬ PendingFence m₁ e₂ := by simp [PendingFence, m₁, hp]
  have hf₂ : Fire (k11MutantLaunch body 2 w) m₁ e₂
      (bumpMem (k11MutantLaunch body 2 w).cells m₁.mem ⟨.word p, .set, nv, md₂⟩ 0) m₁.pending none :=
    .bump _ _ 0 (fun h => by cases h)
  exact .cons hacc₁ hfree₁ hnf₁ hf₁ (.cons hacc₂ hfree₂ hnf₂ hf₂ (.nil _))

/-- Step `preAgent r` from `ready (.pre r)` to `pc = none`, bumping `Stream.streamCounter r false`. -/
private theorem mutant_run_pre {body : MutantBody} {w : CellWrites}
    {c : Config (K11MutantState 2)} (ok : MutantOk body w c) (r : Fin 2)
    (hready : c.pc (preAgent r.val) = some (.ready (.pre r))) :
    ∃ cs c', Run (k11MutantLaunch body 2 w) c cs c' ∧
      MutantOk body w c' ∧
      c'.pc = Function.update c.pc (preAgent r.val) none ∧
      (∀ q t gs, LaneAt q t c gs → LaneAt q t c' gs) ∧
      (∀ ctr, k11Recorded ctr c'.history =
        if ctr = Stream.streamCounter r.val Bool.false
        then k11Recorded ctr c.history + 1 else k11Recorded ctr c.history) ∧
      c'.history = c.history ++ [.segment (preAgent r.val) ∅ ∅,
        .issued (preAgent r.val) (preEmission r.val), .segment (preAgent r.val) ∅ ∅] := by
  have hseg1 : ((k11MutantLaunch body 2 w).program (preAgent r.val)).segment (.pre r) =
      noopSeg (preAgent r.val) := by
    simp [k11MutantLaunch, k11MutantProgram, preAgent, Stream.host, r.isLt]
  have hnext1 : ((k11MutantLaunch body 2 w).program (preAgent r.val)).next (.pre r) c.mem =
      .emitGroup (preEmission r.val) [] (fun _ => .done (preAgent r.val)) := by
    simp [k11MutantLaunch, k11MutantProgram, preAgent, Stream.host, r.isLt]
  let c₁ : Config (K11MutantState 2) :=
    { c with
      history := c.history ++ [.segment (preAgent r.val) ∅ ∅]
      pc := Function.update c.pc (preAgent r.val)
        (some (.waiting (preEmission r.val) [] (fun _ => .done (preAgent r.val)))) }
  have mv1 : step (k11MutantLaunch body 2 w) c (.agent (preAgent r.val)) c₁ := by
    simpa [c₁, hseg1, noopSeg, hnext1, Next.cursor] using
      @step.segment _ (k11MutantLaunch body 2 w) c (preAgent r.val) (.pre r)
        (noopSeg (preAgent r.val)) c.mem hready hseg1.symm rfl
        (fun p hp => by simp [noopSeg] at hp) rfl
  have ok1 : MutantOk body w c₁ :=
    ⟨ok.pending, quiet_snoc_seg ok.quiet, fun ctr hc => by
      cases ctr with
      | phase _ _ | rendezvous _ | delivered _ => trivial
      | word p =>
        change (c.mem.cell p).readAs .nat = some (k11Recorded (.word p) (c.history ++ [.segment _ ∅ ∅]))
        rw [k11Recorded_snoc_none rfl]; exact ok.tracked (.word p) hc⟩
  have hown : ∀ x ∈ [preEmission r.val], x.actor.within (preAgent r.val) := fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx
    simp [preEmission, give, preAgent, Stream.host, Agent.within, Agent.cta?]
  let b : Bump := ⟨Stream.streamCounter r.val Bool.false, .add, 1, .atomic .gpu .release⟩
  obtain ⟨_, hfg⟩ := mutant_fire_bump ok1.pending ok1.quiet ok1.tracked (a := preAgent r.val) (b := b)
    (.stream r Bool.false)
  let c₂ : Config (K11MutantState 2) :=
    { mem := bumpMem w c₁.mem b (k11Recorded b.counter c₁.history)
      history := c₁.history ++ [.issued (preAgent r.val) (preEmission r.val)]
      pending := c₁.pending
      pc := Function.update c₁.pc (preAgent r.val) (some (.ready (.done (preAgent r.val)))) }
  have mv2 : step (k11MutantLaunch body 2 w) c₁ (.agent (preAgent r.val)) c₂ :=
    @step.fire _ (k11MutantLaunch body 2 w) c₁ (preAgent r.val) (preEmission r.val) []
      (fun _ => .done (preAgent r.val)) _ _ (by simp [c₁]) hown hfg
  have ok2 : MutantOk body w c₂ :=
    ⟨ok1.pending, quiet_snoc_issued ok1.quiet (fun _ h => by simp [preEmission, give] at h),
     bumpMem_tracked body w ok1⟩
  have hseg3 : ((k11MutantLaunch body 2 w).program (preAgent r.val)).segment (.done (preAgent r.val)) =
      noopSeg (preAgent r.val) := by
    simp [k11MutantLaunch, k11MutantProgram, preAgent, Stream.host, r.isLt]
  have hnext3 : ((k11MutantLaunch body 2 w).program (preAgent r.val)).next (.done (preAgent r.val)) c₂.mem =
      .finish := by
    simp [k11MutantLaunch, k11MutantProgram, preAgent, Stream.host, r.isLt]
  let c₃ : Config (K11MutantState 2) :=
    { c₂ with
      history := c₂.history ++ [.segment (preAgent r.val) ∅ ∅]
      pc := Function.update c₂.pc (preAgent r.val) none }
  have mv3 : step (k11MutantLaunch body 2 w) c₂ (.agent (preAgent r.val)) c₃ := by
    simpa [c₃, hseg3, noopSeg, hnext3, Next.cursor] using
      @step.segment _ (k11MutantLaunch body 2 w) c₂ (preAgent r.val) (.done (preAgent r.val))
        (noopSeg (preAgent r.val)) c₂.mem (by simp [c₂]) hseg3.symm rfl
        (fun p hp => by simp [noopSeg] at hp) rfl
  have ok3 : MutantOk body w c₃ :=
    ⟨ok2.pending, quiet_snoc_seg ok2.quiet, fun ctr hc => by
      cases ctr with
      | phase _ _ | rendezvous _ | delivered _ => trivial
      | word p =>
        change (c₂.mem.cell p).readAs .nat = some (k11Recorded (.word p) (c₂.history ++ [.segment _ ∅ ∅]))
        rw [k11Recorded_snoc_none rfl]; exact ok2.tracked (.word p) hc⟩
  refine ⟨_, c₃, .cons mv1 (.cons mv2 (.cons mv3 (.nil _))), ok3,
    by simp [c₃, c₂, c₁, Function.update_idem], ?_, ?_, by simp [c₃, c₂, c₁]⟩
  · rintro q t gs ⟨pc, hpc, hrf, s₀, hagr, hcuts⟩
    refine ⟨pc, ?_, hrf, s₀, blockAgree_trans hagr (bumpMem_sameLocal w c.mem b _ _), hcuts⟩
    have hne : laneAgent q.val t.val ≠ preAgent r.val := (preAgent_ne_laneAgent r.val q.val t.val).symm
    simp [c₃, c₂, c₁, Function.update_of_ne hne, hpc]
  · intro ctr
    change k11Recorded ctr (((c.history ++ [.segment _ ∅ ∅]) ++
      [.issued (preAgent r.val) (preEmission r.val)]) ++ [.segment _ ∅ ∅]) = _
    rw [k11Recorded_snoc_none rfl]
    dsimp only [preEmission, give]
    rw [k11Recorded_snoc_bump, k11Recorded_snoc_none rfl]
    by_cases hc : ctr = Stream.streamCounter r.val Bool.false
    · simp [hc, SignalOp.apply]
    · have hne : Stream.streamCounter r.val Bool.false ≠ ctr := Ne.symm hc
      simp [hc, hne]

/-- Step lane `(r, t)` from `ready (.laneEntry r t)` to `LaneAt r t c' gs`, firing `entryEmission`. -/
private theorem mutant_lane_entry {body : MutantBody} {w : CellWrites}
    {c : Config (K11MutantState 2)} (ok : MutantOk body w c) (r : Fin 2) (t : Fin 128)
    (hready : c.pc (laneAgent r.val t.val) = some (.ready (.laneEntry r t)))
    (hstream : 1 ≤ k11Recorded (Stream.streamCounter r.val Bool.false) c.history)
    (hrfBody : Nodes.ReadFree (body "flag" r.val r.val 2).nodes)
    {gs : List BarrierGroup}
    (hcuts : ∀ s₀, cursorCuts (sourceArgs 2 r.val t.val) (body "flag" r.val r.val 2).start s₀ gs.length = some gs) :
    ∃ cs c', Run (k11MutantLaunch body 2 w) c cs c' ∧
      MutantOk body w c' ∧
      c'.pc = Function.update c.pc (laneAgent r.val t.val)
        (some (.ready (.laneCursor r t (body "flag" r.val r.val 2).start))) ∧
      LaneAt r t c' gs ∧
      (∀ q u gs', laneAgent q.val u.val ≠ laneAgent r.val t.val → LaneAt q u c gs' → LaneAt q u c' gs') ∧
      (∀ ctr, k11Recorded ctr c'.history = k11Recorded ctr c.history) ∧
      c'.history = c.history ++ [.segment (laneAgent r.val t.val) ∅ ∅,
        .issued (laneAgent r.val t.val) (entryEmission r.val t.val)] := by
  have hseg : ((k11MutantLaunch body 2 w).program (laneAgent r.val t.val)).segment (.laneEntry r t) =
      noopSeg (laneAgent r.val t.val) := by
    simp [k11MutantLaunch, k11MutantProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
  have hnext : ((k11MutantLaunch body 2 w).program (laneAgent r.val t.val)).next (.laneEntry r t) c.mem =
      .emitGroup (entryEmission r.val t.val) []
        (fun _ => .laneCursor r t (body "flag" r.val r.val 2).start) := by
    simp [k11MutantLaunch, k11MutantProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
  let c₁ : Config (K11MutantState 2) :=
    { c with
      history := c.history ++ [.segment (laneAgent r.val t.val) ∅ ∅]
      pc := Function.update c.pc (laneAgent r.val t.val)
        (some (.waiting (entryEmission r.val t.val) []
          (fun _ => .laneCursor r t (body "flag" r.val r.val 2).start))) }
  have mv1 : step (k11MutantLaunch body 2 w) c (.agent (laneAgent r.val t.val)) c₁ := by
    simpa [c₁, hseg, noopSeg, hnext, Next.cursor] using
      @step.segment _ (k11MutantLaunch body 2 w) c (laneAgent r.val t.val) (.laneEntry r t)
        (noopSeg (laneAgent r.val t.val)) c.mem hready hseg.symm rfl
        (fun p hp => by simp [noopSeg] at hp) rfl
  have ok1 : MutantOk body w c₁ :=
    ⟨ok.pending, quiet_snoc_seg ok.quiet, fun ctr hc => by
      cases ctr with
      | phase _ _ | rendezvous _ | delivered _ => trivial
      | word p =>
        change (c.mem.cell p).readAs .nat = some (k11Recorded (.word p) (c.history ++ [.segment _ ∅ ∅]))
        rw [k11Recorded_snoc_none rfl]; exact ok.tracked (.word p) hc⟩
  have hown : ∀ x ∈ [entryEmission r.val t.val], x.actor.within (laneAgent r.val t.val) := fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx
    simp [entryEmission, take, laneAgent, Stream.lane, Agent.within]
  obtain ⟨_, hfg⟩ := mutant_fire_wait ok1.pending ok1.quiet ok1.tracked (a := laneAgent r.val t.val)
    (ctr := Stream.streamCounter r.val Bool.false) (cmp := .ge) (v := 1) (md := .atomic .gpu .acquire)
    (.stream r Bool.false) (by change 1 ≤ k11Recorded _ (c.history ++ [.segment _ ∅ ∅]); rw [k11Recorded_snoc_none rfl]; exact hstream)
  let c₂ : Config (K11MutantState 2) :=
    { mem := c₁.mem
      history := c₁.history ++ [.issued (laneAgent r.val t.val) (entryEmission r.val t.val)]
      pending := c₁.pending
      pc := Function.update c₁.pc (laneAgent r.val t.val)
        (some (.ready (.laneCursor r t (body "flag" r.val r.val 2).start))) }
  have mv2 : step (k11MutantLaunch body 2 w) c₁ (.agent (laneAgent r.val t.val)) c₂ :=
    @step.fire _ (k11MutantLaunch body 2 w) c₁ (laneAgent r.val t.val) (entryEmission r.val t.val) []
      (fun _ => .laneCursor r t (body "flag" r.val r.val 2).start) _ _ (by simp [c₁]) hown hfg
  have ok2 : MutantOk body w c₂ :=
    ⟨ok1.pending, quiet_snoc_issued ok1.quiet (fun _ h => by simp [entryEmission, take] at h), fun ctr hc => by
      cases ctr with
      | phase _ _ | rendezvous _ | delivered _ => trivial
      | word p =>
        change (c.mem.cell p).readAs .nat = some (k11Recorded (.word p) (c₁.history ++ [.issued _ (entryEmission _ _)]))
        dsimp only [entryEmission, take]
        rw [k11Recorded_snoc_wait, k11Recorded_snoc_none rfl]
        exact ok.tracked (.word p) hc⟩
  refine ⟨_, c₂, .cons mv1 (.cons mv2 (.nil _)), ok2,
    by simp [c₂, c₁, Function.update_idem], ?_, ?_, ?_, by simp [c₂, c₁]⟩
  · exact ⟨(body "flag" r.val r.val 2).start, by simp [c₂, c₁], Body.start_readFree hrfBody,
      c.mem.view (laneAgent r.val t.val), blockAgree_refl_view _ _, hcuts _⟩
  · rintro q u gs' hne ⟨pc, hpc, hrf, s₀, hagr, hcs⟩
    exact ⟨pc, by simp [c₂, c₁, Function.update_of_ne hne, hpc], hrf, s₀, hagr, hcs⟩
  · intro ctr
    change k11Recorded ctr ((c.history ++ [.segment _ ∅ ∅]) ++ [.issued _ (entryEmission _ _)]) = _
    dsimp only [entryEmission, take]
    rw [k11Recorded_snoc_wait, k11Recorded_snoc_none rfl]

/-- Step lane `(r, t)` through one source-cursor group `(hd, tl)` from `LaneAt r t c ((hd, tl) :: rest)`
to `LaneAt r t c' rest`. -/
private theorem mutant_lane_step {body : MutantBody} {w : CellWrites}
    {c : Config (K11MutantState 2)} (ok : MutantOk body w c) (r : Fin 2) (t : Fin 128)
    {hd : Emission} {tl : List Emission} {rest : List BarrierGroup}
    (hat : LaneAt r t c ((hd, tl) :: rest))
    (hact : ∀ x ∈ hd :: tl, x.actor = laneAgent r.val t.val ∧ x.data = .noValue ∧
      (∀ tf, x.event ≠ .initiate tf))
    (hfire : ∀ (m : Machine), m.pending = [] → Quiet m.history →
      (∀ ctr, MCounter ctr → k11Tracked (k11MutantLaunch body 2 w) m ctr) →
      (∀ ctr, k11Recorded ctr m.history = k11Recorded ctr c.history) →
      ∃ f vs, FireGroup (k11MutantLaunch body 2 w) (laneAgent r.val t.val) m (hd :: tl) f vs ∧
        (∀ ctr, MCounter ctr → k11Tracked (k11MutantLaunch body 2 w) f ctr) ∧
        (∀ a, BlockAgree ∅ (m.mem.view a) (f.mem.view a))) :
    ∃ cs c', Run (k11MutantLaunch body 2 w) c cs c' ∧
      MutantOk body w c' ∧
      (∃ pc', c'.pc = Function.update c.pc (laneAgent r.val t.val) (some (.ready (.laneCursor r t pc')))) ∧
      LaneAt r t c' rest ∧
      (∀ q u gs', laneAgent q.val u.val ≠ laneAgent r.val t.val → LaneAt q u c gs' → LaneAt q u c' gs') ∧
      (∀ ctr, k11Recorded ctr c'.history =
        k11Recorded ctr (c.history ++ (hd :: tl).map (.issued (laneAgent r.val t.val)))) ∧
      c'.history = c.history ++ [.segment (laneAgent r.val t.val) ∅ ∅] ++
        (hd :: tl).map (.issued (laneAgent r.val t.val)) := by
  obtain ⟨pc, hpc, hrf, s₀, hagr, hcuts⟩ := hat
  -- Unfold `cursorCuts` at `rest.length + 1`
  simp only [List.length_cons, cursorCuts, Bind.bind, Option.bind] at hcuts
  cases hprep0 : pc.prepare (sourceArgs 2 r.val t.val) s₀ with
  | none => rw [hprep0] at hcuts; cases hcuts
  | some ready =>
  rw [hprep0] at hcuts
  have hrest0 := hcuts
  simp only [guard, Option.pure_def] at hrest0
  by_cases hwf : ready.evaluated.code.all stmtWriteFreeBool = Bool.true
  swap; · simp [hwf] at hrest0
  simp only [hwf, ↓reduceIte] at hrest0
  cases hnx : ready.next with
  | none => rw [hnx] at hrest0; cases hrest0
  | some gr =>
    rcases gr with ⟨g, restPc⟩
    rw [hnx] at hrest0
    dsimp only at hrest0
    by_cases hrl : g.readLane.isNone = Bool.true
    swap; · simp [hrl] at hrest0
    simp only [hrl, ↓reduceIte] at hrest0
    have hrl' : g.readLane = none := Option.isNone_iff_eq_none.mp hrl
    cases htail : cursorCuts (sourceArgs 2 r.val t.val) restPc ready.evaluated.state rest.length with
    | none => rw [htail] at hrest0; cases hrest0
    | some gsTail =>
      rw [htail] at hrest0
      simp only [Option.some.injEq, List.cons.injEq, Prod.mk.injEq] at hrest0
      obtain ⟨⟨rfl, rfl⟩, rfl⟩ := hrest0
      -- Transport `hprep0` from `s₀` to `c.mem.view (laneAgent r t)`
      obtain ⟨ready', hprep', hnxEq, hcodeEq, hstAgr, henter⟩ :=
        prepare_agree (sourceArgs_byteRangeRespects 2 r.val t.val) hrf hagr hprep0
      have hcta : (sourceArgs 2 r.val t.val).agent.cta? = some ⟨r.val, [0]⟩ := by
        simp [sourceArgs, laneArgs, Agent.cta?]
      have hpl : prepareLocal (sourceArgs 2 r.val t.val) pc c.mem = some ready' := hprep'
      have hent : enterDist (sourceArgs 2 r.val t.val) pc c.mem = some c.mem := by
        simp [enterDist, hrf.1]
      have hseg : ((k11MutantLaunch body 2 w).program (laneAgent r.val t.val)).segment (.laneCursor r t pc) =
          (agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc := by
        simp [k11MutantLaunch, k11MutantProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
      have hseg_foot : (Segment.ofStmts (laneAgent r.val t.val) ready'.evaluated.code).reads c.mem = ∅ ∧
          (Segment.ofStmts (laneAgent r.val t.val) ready'.evaluated.code).writes c.mem = ∅ := by
        constructor
        · ext p
          have hrf' : (stmtsFoot ready'.evaluated.code (c.mem.view (laneAgent r.val t.val))).1 = ∅ :=
            (Cursor.prepare_readFree hrf hprep').1 _
          simp [Segment.ofStmts, hrf']
        · exact ofStmts_writes_empty_of_bool _ (hcodeEq ▸ hwf) c.mem
      have hseg_run : ∃ mem, ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc).run c.mem = some mem ∧
          mem.cell = c.mem.cell ∧
          BlockAgree ∅ ready.evaluated.state (mem.view (laneAgent r.val t.val)) ∧
          (∀ q u, laneAgent q u ≠ laneAgent r.val t.val →
            BlockAgree ∅ (c.mem.view (laneAgent q u)) (mem.view (laneAgent q u))) := by
        have hstep := Cursor.prepare_code_runs hprep' henter
        have hrun : (Segment.ofStmts (laneAgent r.val t.val) ready'.evaluated.code).run c.mem =
            some (c.mem.setView (laneAgent r.val t.val) ready'.evaluated.state) := by
          change (stepStmts ready'.evaluated.code (c.mem.view (laneAgent r.val t.val))).map
            (c.mem.setView (laneAgent r.val t.val)) = _
          rw [hstep]; rfl
        refine ⟨c.mem.setView (laneAgent r.val t.val) ready'.evaluated.state, ?_, ?_, ?_, ?_⟩
        · unfold agentProgramLocal; dsimp only; rw [hpl, hent]; exact hrun
        · funext p
          have hfs := agentProgramLocal_segment_footprintSound_of_readFree (c := ⟨r.val, [0]⟩)
            hcta (sourceArgs_byteRangeRespects 2 r.val t.val) hrf
          have hrun' : ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc).run c.mem =
              some (c.mem.setView (laneAgent r.val t.val) ready'.evaluated.state) := by
            unfold agentProgramLocal; dsimp only; rw [hpl, hent]; exact hrun
          exact hfs.frame c.mem _ hrun' p (by
            unfold agentProgramLocal; dsimp only; rw [hpl, hent]; dsimp only
            exact hseg_foot.2 ▸ fun h => h)
        · have hv := DistState.view_setView_after_stepStmts (a := laneAgent r.val t.val)
            (c := ⟨r.val, [0]⟩) (by simp [laneAgent, Stream.lane, Agent.cta?]) c.mem
            ready'.evaluated.code hstep
          have : (c.mem.setView (laneAgent r.val t.val) ready'.evaluated.state).view (laneAgent r.val t.val) =
              ready'.evaluated.state := hv
          rw [this]; exact hstAgr
        · intro q u hne
          have hfs := agentProgramLocal_segment_footprintSound_of_readFree (c := ⟨r.val, [0]⟩)
            hcta (sourceArgs_byteRangeRespects 2 r.val t.val) hrf
          have hrun' : ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc).run c.mem =
              some (c.mem.setView (laneAgent r.val t.val) ready'.evaluated.state) := by
            unfold agentProgramLocal; dsimp only; rw [hpl, hent]; exact hrun
          have hconf := (hfs.confined c.mem _ hrun').2 (laneAgent q u)
            (by simpa [agentProgramLocal, hpl, hent, Segment.ofStmts, sourceArgs, laneArgs,
              laneAgent, Stream.lane, Agent.within] using hne)
            (by simpa [agentProgramLocal, hpl, hent, Segment.ofStmts, sourceArgs, laneArgs,
              laneAgent, Stream.lane, Agent.within] using Ne.symm hne)
          exact blockAgree_empty_of_sameLocal hconf
      obtain ⟨mem, hrun, hcell, hviewSelf, hviewOther⟩ := hseg_run
      have hseg_reads : ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc).reads c.mem = ∅ := by
        unfold agentProgramLocal; dsimp only; rw [hpl, hent]; exact hseg_foot.1
      have hseg_writes : ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc).writes c.mem = ∅ := by
        unfold agentProgramLocal; dsimp only; rw [hpl, hent]; exact hseg_foot.2
      have hseg_owner : ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc).agent = laneAgent r.val t.val := by
        unfold agentProgramLocal; dsimp only; simp [sourceArgs, laneArgs, laneAgent, Stream.lane]
      have hnextLocal : (agentProgramLocal (sourceArgs 2 r.val t.val)).next pc c.mem =
          .emitGroup (g.head.emission (laneAgent r.val t.val))
            (g.tail.map (·.emission (laneAgent r.val t.val)))
            (restPc.resume g) := by
        unfold agentProgramLocal; dsimp only; rw [hpl]; simp [hnxEq, hnx, sourceArgs, laneArgs, laneAgent, Stream.lane]
      have hnextMut : ((k11MutantLaunch body 2 w).program (laneAgent r.val t.val)).next (.laneCursor r t pc) c.mem =
          .emitGroup (g.head.emission (laneAgent r.val t.val))
            (g.tail.map (·.emission (laneAgent r.val t.val)))
            (fun vs => .laneCursor r t (restPc.resume g vs)) := by
        simp [k11MutantLaunch, k11MutantProgram, laneAgent, Stream.lane, r.isLt, t.isLt, hnextLocal]
      let kCont : List (Option MemCell) → K11MutantState 2 :=
        fun vs => .laneCursor r t (restPc.resume g vs)
      let c₁ : Config (K11MutantState 2) :=
        { mem := mem
          history := c.history ++ [.segment (laneAgent r.val t.val) ∅ ∅]
          pending := c.pending
          pc := Function.update c.pc (laneAgent r.val t.val)
            (some (.waiting (g.head.emission (laneAgent r.val t.val))
              (g.tail.map (·.emission (laneAgent r.val t.val))) kCont)) }
      have mv1 : step (k11MutantLaunch body 2 w) c (.agent (laneAgent r.val t.val)) c₁ := by
        have hstep1 := @step.segment _ (k11MutantLaunch body 2 w) c (laneAgent r.val t.val)
          (.laneCursor r t pc) ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc) mem
          hpc hseg.symm hseg_owner (fun p hp => by rw [hseg_reads, hseg_writes] at hp; simp at hp) hrun
        simpa [c₁, hseg_reads, hseg_writes, hnextMut, Next.cursor, kCont] using hstep1
      have hrec1 : ∀ ctr, k11Recorded ctr c₁.history = k11Recorded ctr c.history := fun ctr =>
        k11Recorded_snoc_none rfl
      have ok1 : MutantOk body w c₁ :=
        ⟨ok.pending, quiet_snoc_seg ok.quiet, fun ctr hc => by
          cases ctr with
          | phase _ _ | rendezvous _ | delivered _ => trivial
          | word p =>
            change (mem.cell p).readAs .nat = some (k11Recorded (.word p) c₁.history)
            rw [hcell, hrec1]; exact ok.tracked (.word p) hc⟩
      obtain ⟨final, vals, hfg, htrkF, hviewF⟩ := hfire c₁.toMachine ok1.pending ok1.quiet ok1.tracked hrec1
      have hown : ∀ x ∈ g.head.emission (laneAgent r.val t.val) :: g.tail.map (·.emission (laneAgent r.val t.val)),
          x.actor.within (laneAgent r.val t.val) := fun x hx => by
        rw [(hact x hx).1]; simp [laneAgent, Stream.lane, Agent.within]
      obtain ⟨hhF, hpF, _, _⟩ := fireGroup_frame hfg (fun x hx => (hact x hx).2.2)
      let c₂ : Config (K11MutantState 2) :=
        { toMachine := final
          pc := Function.update c₁.pc (laneAgent r.val t.val) (some (.ready (kCont vals))) }
      have mv2 : step (k11MutantLaunch body 2 w) c₁ (.agent (laneAgent r.val t.val)) c₂ :=
        .fire (by simp [c₁]) hown hfg
      have hqF : Quiet final.history := by
        rw [hhF]
        intro ae hae tf he
        obtain ⟨o, ho, heo⟩ := List.mem_filterMap.mp hae
        rcases List.mem_append.mp ho with ho | ho
        · exact ok1.quiet ae (List.mem_filterMap.mpr ⟨o, ho, heo⟩) tf he
        · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp ho
          simp only [Occurrence.event?, Option.some.injEq] at heo
          rw [← heo] at he
          exact (hact x hx).2.2 tf he
      have ok2 : MutantOk body w c₂ := ⟨hpF.trans ok1.pending, hqF, htrkF⟩
      have hresEq : restPc.resume g vals = restPc := by
        simp [hrl', Cursor.resume]
      have hrfRest : restPc.ReadFree := by
        have := agentProgramLocal_next_readFree hrf hnextLocal vals
        rwa [hresEq] at this
      refine ⟨_, c₂, .cons mv1 (.cons mv2 (.nil _)), ok2,
        ⟨restPc, by simp [c₂, c₁, kCont, hresEq, Function.update_idem]⟩, ?_, ?_, ?_, ?_⟩
      · exact ⟨restPc, by simp [c₂, c₁, kCont, hresEq], hrfRest, ready.evaluated.state,
          blockAgree_trans hviewSelf (hviewF _), htail⟩
      · rintro q u gs' hne ⟨pcQ, hpcQ, hrfQ, sQ, hagrQ, hcutsQ⟩
        exact ⟨pcQ, by simp [c₂, c₁, Function.update_of_ne hne, hpcQ], hrfQ, sQ,
          blockAgree_trans hagrQ (blockAgree_trans (hviewOther q.val u.val hne) (hviewF _)), hcutsQ⟩
      · intro ctr
        change k11Recorded ctr final.history = _
        rw [hhF]
        simp only [c₁, k11Recorded, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
          Occurrence.event?, List.append_nil]
      · change final.history = _
        rw [hhF]

/-- Finish lane `(r, t)` from `LaneAt r t c []` through `postEmission r t` to `pc = none`. -/
private theorem mutant_lane_finish {body : MutantBody} {w : CellWrites}
    {c : Config (K11MutantState 2)} (ok : MutantOk body w c) (r : Fin 2) (t : Fin 128)
    (hat : LaneAt r t c []) :
    ∃ cs c', Run (k11MutantLaunch body 2 w) c cs c' ∧
      MutantOk body w c' ∧
      c'.pc = Function.update c.pc (laneAgent r.val t.val) none ∧
      (∀ q u gs', laneAgent q.val u.val ≠ laneAgent r.val t.val → LaneAt q u c gs' → LaneAt q u c' gs') ∧
      (∀ ctr, k11Recorded ctr c'.history =
        if ctr = Stream.streamCounter r.val Bool.true
        then k11Recorded ctr c.history + 1 else k11Recorded ctr c.history) ∧
      c'.history = c.history ++ [.segment (laneAgent r.val t.val) ∅ ∅,
        .issued (laneAgent r.val t.val) (postEmission r.val t.val),
        .segment (laneAgent r.val t.val) ∅ ∅] := by
  obtain ⟨pc, hpc, hrf, s₀, hagr, hcuts⟩ := hat
  simp only [List.length_nil, cursorCuts, Bind.bind, Option.bind] at hcuts
  cases hprep0 : pc.prepare (sourceArgs 2 r.val t.val) s₀ with
  | none => rw [hprep0] at hcuts; cases hcuts
  | some ready =>
  rw [hprep0] at hcuts
  have hrest0 := hcuts
  simp only [guard, Option.pure_def] at hrest0
  by_cases hwf : ready.evaluated.code.all stmtWriteFreeBool = Bool.true
  swap; · simp [hwf] at hrest0
  simp only [hwf, ↓reduceIte] at hrest0
  by_cases hnone : ready.next.isNone = Bool.true
  swap; · simp [hnone] at hrest0
  have hnx : ready.next = none := Option.isNone_iff_eq_none.mp hnone
  obtain ⟨ready', hprep', hnxEq, hcodeEq, _, henter⟩ :=
    prepare_agree (sourceArgs_byteRangeRespects 2 r.val t.val) hrf hagr hprep0
  have hcta : (sourceArgs 2 r.val t.val).agent.cta? = some ⟨r.val, [0]⟩ := by
    simp [sourceArgs, laneArgs, Agent.cta?]
  have hpl : prepareLocal (sourceArgs 2 r.val t.val) pc c.mem = some ready' := hprep'
  have hent : enterDist (sourceArgs 2 r.val t.val) pc c.mem = some c.mem := by
    simp [enterDist, hrf.1]
  have hseg : ((k11MutantLaunch body 2 w).program (laneAgent r.val t.val)).segment (.laneCursor r t pc) =
      (agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc := by
    simp [k11MutantLaunch, k11MutantProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
  have hseg_foot : (Segment.ofStmts (laneAgent r.val t.val) ready'.evaluated.code).reads c.mem = ∅ ∧
      (Segment.ofStmts (laneAgent r.val t.val) ready'.evaluated.code).writes c.mem = ∅ := by
    constructor
    · ext p
      have hrf' : (stmtsFoot ready'.evaluated.code (c.mem.view (laneAgent r.val t.val))).1 = ∅ :=
        (Cursor.prepare_readFree hrf hprep').1 _
      simp [Segment.ofStmts, hrf']
    · exact ofStmts_writes_empty_of_bool _ (hcodeEq ▸ hwf) c.mem
  have hstep := Cursor.prepare_code_runs hprep' henter
  let mem : DistState := c.mem.setView (laneAgent r.val t.val) ready'.evaluated.state
  have hrun : ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc).run c.mem = some mem := by
    unfold agentProgramLocal; dsimp only; rw [hpl, hent]
    change (stepStmts ready'.evaluated.code (c.mem.view (laneAgent r.val t.val))).map
      (c.mem.setView (laneAgent r.val t.val)) = _
    rw [hstep]; rfl
  have hfs := agentProgramLocal_segment_footprintSound_of_readFree (c := ⟨r.val, [0]⟩)
    hcta (sourceArgs_byteRangeRespects 2 r.val t.val) hrf
  have hseg_reads : ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc).reads c.mem = ∅ := by
    unfold agentProgramLocal; dsimp only; rw [hpl, hent]; exact hseg_foot.1
  have hseg_writes : ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc).writes c.mem = ∅ := by
    unfold agentProgramLocal; dsimp only; rw [hpl, hent]; exact hseg_foot.2
  have hseg_owner : ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc).agent = laneAgent r.val t.val := by
    unfold agentProgramLocal; dsimp only; simp [sourceArgs, laneArgs, laneAgent, Stream.lane]
  have hcell : mem.cell = c.mem.cell := by
    funext p; exact hfs.frame c.mem mem hrun p (by rw [hseg_writes]; exact fun h => h)
  have hviewOther : ∀ q u, laneAgent q u ≠ laneAgent r.val t.val →
      BlockAgree ∅ (c.mem.view (laneAgent q u)) (mem.view (laneAgent q u)) := fun q u hne =>
    blockAgree_empty_of_sameLocal ((hfs.confined c.mem mem hrun).2 (laneAgent q u)
      (by simpa [hseg_owner, laneAgent, Stream.lane, Agent.within] using hne)
      (by simpa [hseg_owner, laneAgent, Stream.lane, Agent.within] using Ne.symm hne))
  have hnextLocal : (agentProgramLocal (sourceArgs 2 r.val t.val)).next pc c.mem = .finish := by
    unfold agentProgramLocal; dsimp only; rw [hpl]; simp [hnxEq, hnx]
  have hnextMut : ((k11MutantLaunch body 2 w).program (laneAgent r.val t.val)).next (.laneCursor r t pc) c.mem =
      .emitGroup (postEmission r.val t.val) [] (fun _ => .done (laneAgent r.val t.val)) := by
    simp [k11MutantLaunch, k11MutantProgram, laneAgent, Stream.lane, r.isLt, t.isLt, hnextLocal]
  let c₁ : Config (K11MutantState 2) :=
    { mem := mem
      history := c.history ++ [.segment (laneAgent r.val t.val) ∅ ∅]
      pending := c.pending
      pc := Function.update c.pc (laneAgent r.val t.val)
        (some (.waiting (postEmission r.val t.val) [] (fun _ => .done (laneAgent r.val t.val)))) }
  have mv1 : step (k11MutantLaunch body 2 w) c (.agent (laneAgent r.val t.val)) c₁ := by
    have hs := @step.segment _ (k11MutantLaunch body 2 w) c (laneAgent r.val t.val)
      (.laneCursor r t pc) ((agentProgramLocal (sourceArgs 2 r.val t.val)).segment pc) mem
      hpc hseg.symm hseg_owner (fun p hp => by rw [hseg_reads, hseg_writes] at hp; simp at hp) hrun
    simpa [c₁, hseg_reads, hseg_writes, hnextMut, Next.cursor] using hs
  have ok1 : MutantOk body w c₁ :=
    ⟨ok.pending, quiet_snoc_seg ok.quiet, fun ctr hc => by
      cases ctr with
      | phase _ _ | rendezvous _ | delivered _ => trivial
      | word p =>
        change (mem.cell p).readAs .nat = some (k11Recorded (.word p) (c.history ++ [.segment _ ∅ ∅]))
        rw [hcell, k11Recorded_snoc_none rfl]; exact ok.tracked (.word p) hc⟩
  let b : Bump := ⟨Stream.streamCounter r.val Bool.true, .add, 1, .atomic .gpu .release⟩
  obtain ⟨_, hfg⟩ := mutant_fire_bump ok1.pending ok1.quiet ok1.tracked (a := laneAgent r.val t.val) (b := b)
    (.stream r Bool.true)
  have hown : ∀ x ∈ [postEmission r.val t.val], x.actor.within (laneAgent r.val t.val) := fun x hx => by
    simp only [List.mem_singleton] at hx; subst hx
    simp [postEmission, give, laneAgent, Stream.lane, Agent.within]
  let c₂ : Config (K11MutantState 2) :=
    { mem := bumpMem w c₁.mem b (k11Recorded b.counter c₁.history)
      history := c₁.history ++ [.issued (laneAgent r.val t.val) (postEmission r.val t.val)]
      pending := c₁.pending
      pc := Function.update c₁.pc (laneAgent r.val t.val) (some (.ready (.done (laneAgent r.val t.val)))) }
  have mv2 : step (k11MutantLaunch body 2 w) c₁ (.agent (laneAgent r.val t.val)) c₂ := by
    simpa [c₂, postEmission, give, b] using
      step.fire (k := fun _ => .done (laneAgent r.val t.val)) (by simp [c₁]) hown hfg
  have ok2 : MutantOk body w c₂ :=
    ⟨ok1.pending, quiet_snoc_issued ok1.quiet (fun _ h => by simp [postEmission, give] at h),
     bumpMem_tracked body w ok1⟩
  have hseg3 : ((k11MutantLaunch body 2 w).program (laneAgent r.val t.val)).segment (.done (laneAgent r.val t.val)) =
      noopSeg (laneAgent r.val t.val) := by
    simp [k11MutantLaunch, k11MutantProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
  have hnext3 : ((k11MutantLaunch body 2 w).program (laneAgent r.val t.val)).next (.done (laneAgent r.val t.val)) c₂.mem =
      .finish := by
    simp [k11MutantLaunch, k11MutantProgram, laneAgent, Stream.lane, r.isLt, t.isLt]
  let c₃ : Config (K11MutantState 2) :=
    { c₂ with
      history := c₂.history ++ [.segment (laneAgent r.val t.val) ∅ ∅]
      pc := Function.update c₂.pc (laneAgent r.val t.val) none }
  have mv3 : step (k11MutantLaunch body 2 w) c₂ (.agent (laneAgent r.val t.val)) c₃ := by
    simpa [c₃, hseg3, noopSeg, hnext3, Next.cursor] using
      @step.segment _ (k11MutantLaunch body 2 w) c₂ (laneAgent r.val t.val) (.done (laneAgent r.val t.val))
        (noopSeg (laneAgent r.val t.val)) c₂.mem (by simp [c₂]) hseg3.symm rfl
        (fun p hp => by simp [noopSeg] at hp) rfl
  have ok3 : MutantOk body w c₃ :=
    ⟨ok2.pending, quiet_snoc_seg ok2.quiet, fun ctr hc => by
      cases ctr with
      | phase _ _ | rendezvous _ | delivered _ => trivial
      | word p =>
        change (c₂.mem.cell p).readAs .nat = some (k11Recorded (.word p) (c₂.history ++ [.segment _ ∅ ∅]))
        rw [k11Recorded_snoc_none rfl]; exact ok2.tracked (.word p) hc⟩
  refine ⟨_, c₃, .cons mv1 (.cons mv2 (.cons mv3 (.nil _))), ok3,
    by simp [c₃, c₂, c₁, Function.update_idem], ?_, ?_, by simp [c₃, c₂, c₁]⟩
  · rintro q u gs' hne ⟨pcQ, hpcQ, hrfQ, sQ, hagrQ, hcutsQ⟩
    exact ⟨pcQ, by simp [c₃, c₂, c₁, Function.update_of_ne hne, hpcQ], hrfQ, sQ,
      blockAgree_trans hagrQ (blockAgree_trans (hviewOther q.val u.val hne) (bumpMem_sameLocal w mem b _ _)), hcutsQ⟩
  · intro ctr
    change k11Recorded ctr (((c.history ++ [.segment _ ∅ ∅]) ++
      [.issued (laneAgent r.val t.val) (postEmission r.val t.val)]) ++ [.segment _ ∅ ∅]) = _
    rw [k11Recorded_snoc_none rfl]
    dsimp only [postEmission, give]
    rw [k11Recorded_snoc_bump, k11Recorded_snoc_none rfl]
    by_cases hc : ctr = Stream.streamCounter r.val Bool.true
    · simp [hc, SignalOp.apply]
    · have hne : Stream.streamCounter r.val Bool.true ≠ ctr := Ne.symm hc
      simp [hc, hne]

/-! ## 6. Wave Helpers over Rank-Scoped Lane Lists (`Fin 128`) -/

private theorem mutant_rank_entries {body : MutantBody} {w : CellWrites}
    (r : Fin 2) (hrfBody : Nodes.ReadFree (body "flag" r.val r.val 2).nodes)
    (gsOf : Fin 128 → List BarrierGroup)
    (hcuts : ∀ t s₀, cursorCuts (sourceArgs 2 r.val t.val) (body "flag" r.val r.val 2).start s₀ (gsOf t).length = some (gsOf t))
    (ts : List (Fin 128)) (hnd : ts.Nodup) :
    ∀ {c : Config (K11MutantState 2)},
      MutantOk body w c →
      1 ≤ k11Recorded (Stream.streamCounter r.val Bool.false) c.history →
      (∀ t ∈ ts, c.pc (laneAgent r.val t.val) = some (.ready (.laneEntry r t))) →
      ∃ cs c', Run (k11MutantLaunch body 2 w) c cs c' ∧
        MutantOk body w c' ∧
        (∀ t ∈ ts, LaneAt r t c' (gsOf t)) ∧
        (∀ a, (∀ t ∈ ts, a ≠ laneAgent r.val t.val) → c'.pc a = c.pc a) ∧
        (∀ q u gs', (∀ t ∈ ts, laneAgent q.val u.val ≠ laneAgent r.val t.val) →
          LaneAt q u c gs' → LaneAt q u c' gs') ∧
        (∀ ctr, k11Recorded ctr c'.history = k11Recorded ctr c.history) ∧
        (∃ ext, c'.history = c.history ++ ext ∧
          ∀ x ∈ ext, x ≠ .issued (preAgent 0) (preEmission 0)) := by
  induction ts with
  | nil =>
    intro c ok _ _
    exact ⟨[], c, .nil _, ok, (fun _ h => by cases h), (fun _ _ => rfl),
      (fun _ _ _ _ h => h), (fun _ => rfl), ⟨[], by simp, fun _ h => by cases h⟩⟩
  | cons t rest ih =>
    intro c ok hstr hready
    obtain ⟨hnm, hnd'⟩ := List.nodup_cons.mp hnd
    obtain ⟨cs1, c1, r1, ok1, hpc1, hat1, hpres1, hrec1, hhist1⟩ :=
      mutant_lane_entry ok r t (hready t (List.mem_cons_self ..)) hstr hrfBody (hcuts t)
    have hne : ∀ u ∈ rest, laneAgent r.val u.val ≠ laneAgent r.val t.val := fun u hu h =>
      hnm (by have := Fin.ext (laneAgent_inj h).2; subst this; exact hu)
    obtain ⟨cs2, c2, r2, ok2, hat2, hother2, hpres2, hrec2, ⟨ext2, hhist2, hno2⟩⟩ :=
      ih hnd' ok1 (by rw [hrec1]; exact hstr)
        (fun u hu => by rw [hpc1, Function.update_of_ne (hne u hu)]; exact hready u (List.mem_cons_of_mem _ hu))
    refine ⟨cs1 ++ cs2, c2, run_trans r1 r2, ok2, ?_, ?_, ?_, fun ctr => (hrec2 ctr).trans (hrec1 ctr), ?_⟩
    · intro u hu
      rcases List.mem_cons.mp hu with rfl | hu
      · exact hpres2 r u (gsOf u) (fun v hv h => hne v hv h.symm) hat1
      · exact hat2 u hu
    · intro a ha
      rw [hother2 a (fun u hu => ha u (List.mem_cons_of_mem _ hu)), hpc1,
        Function.update_of_ne (ha t (List.mem_cons_self ..))]
    · intro q u gs' hneq hatQ
      exact hpres2 q u gs' (fun v hv => hneq v (List.mem_cons_of_mem _ hv))
        (hpres1 q u gs' (hneq t (List.mem_cons_self ..)) hatQ)
    · refine ⟨[.segment (laneAgent r.val t.val) ∅ ∅,
        .issued (laneAgent r.val t.val) (entryEmission r.val t.val)] ++ ext2, by rw [hhist2, hhist1, List.append_assoc], ?_⟩
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl
        · intro h; cases h
        · intro h; cases h
      · exact hno2 x hx

private theorem mutant_rank_cta_arrive {body : MutantBody} {w : CellWrites} (r : Fin 2)
    (ts : List (Fin 128)) (hnd : ts.Nodup) :
    ∀ {c : Config (K11MutantState 2)},
      MutantOk body w c →
      (∀ t ∈ ts, LaneAt r t c [(ctaArriveEmission r.val t.val, []), (ctaExitEmission r.val t.val, [])]) →
      ∃ cs c', Run (k11MutantLaunch body 2 w) c cs c' ∧
        MutantOk body w c' ∧
        (∀ t ∈ ts, LaneAt r t c' [(ctaExitEmission r.val t.val, [])]) ∧
        (∀ a, (∀ t ∈ ts, a ≠ laneAgent r.val t.val) → c'.pc a = c.pc a) ∧
        (∀ q u gs', (∀ t ∈ ts, laneAgent q.val u.val ≠ laneAgent r.val t.val) →
          LaneAt q u c gs' → LaneAt q u c' gs') ∧
        (∀ ctr, k11Recorded ctr c'.history =
          if ctr = phase r.val then k11Recorded ctr c.history + ts.length else k11Recorded ctr c.history) ∧
        (∃ ext, c'.history = c.history ++ ext ∧
          ∀ x ∈ ext, x ≠ .issued (preAgent 0) (preEmission 0)) := by
  induction ts with
  | nil =>
    intro c ok _
    exact ⟨[], c, .nil _, ok, (fun _ h => by cases h), (fun _ _ => rfl),
      (fun _ _ _ _ h => h), (fun ctr => by simp), ⟨[], by simp, fun _ h => by cases h⟩⟩
  | cons t rest ih =>
    intro c ok hat
    obtain ⟨hnm, hnd'⟩ := List.nodup_cons.mp hnd
    have hne : ∀ u ∈ rest, laneAgent r.val u.val ≠ laneAgent r.val t.val := fun u hu h =>
      hnm (by have := Fin.ext (laneAgent_inj h).2; subst this; exact hu)
    let b : Bump := ⟨phase r.val, .add, 1, .atomic .cta .release⟩
    obtain ⟨cs1, c1, r1, ok1, ⟨pc1, hpc1⟩, hat1, hpres1, hrec1, hhist1⟩ :=
      mutant_lane_step ok r t (hat t (List.mem_cons_self ..))
        (fun x hx => by
          simp only [List.mem_singleton] at hx; subst hx
          exact ⟨rfl, rfl, fun _ h => by cases h⟩)
        (fun m hp hq htrk _ =>
          let ⟨vs, hfg⟩ := mutant_fire_bump hp hq htrk (a := laneAgent r.val t.val) (b := b) (.phase r)
          ⟨_, vs, hfg,
           fun ctr hc => by
             cases ctr with
             | phase _ _ | rendezvous _ | delivered _ => trivial
             | word p =>
               change ((bumpMem w m.mem b (k11Recorded b.counter m.history)).cell p).readAs .nat = _
               simp only [bumpMem, b]
               rw [k11Recorded_snoc_bump]
               have hneP : phase r.val ≠ .word p := by simp [phase]
               rw [if_neg hneP]; exact htrk (.word p) hc,
           fun a => bumpMem_sameLocal w m.mem b (k11Recorded b.counter m.history) a⟩)
    obtain ⟨cs2, c2, r2, ok2, hat2, hother2, hpres2, hrec2, ⟨ext2, hhist2, hno2⟩⟩ :=
      ih hnd' ok1 (fun u hu => hpres1 r u _ (hne u hu) (hat u (List.mem_cons_of_mem _ hu)))
    refine ⟨cs1 ++ cs2, c2, run_trans r1 r2, ok2, ?_, ?_, ?_, ?_, ?_⟩
    · intro u hu
      rcases List.mem_cons.mp hu with rfl | hu
      · exact hpres2 r u _ (fun v hv h => hne v hv h.symm) hat1
      · exact hat2 u hu
    · intro a ha
      rw [hother2 a (fun u hu => ha u (List.mem_cons_of_mem _ hu)), hpc1,
        Function.update_of_ne (ha t (List.mem_cons_self ..))]
    · intro q u gs' hneq hatQ
      exact hpres2 q u gs' (fun v hv => hneq v (List.mem_cons_of_mem _ hv))
        (hpres1 q u gs' (hneq t (List.mem_cons_self ..)) hatQ)
    · intro ctr
      rw [hrec2 ctr, hrec1 ctr]
      dsimp only [ctaArriveEmission]
      simp only [List.map_cons, List.map_nil]
      rw [k11Recorded_snoc_bump]
      by_cases hcp : ctr = phase r.val
      · subst hcp; simp [SignalOp.apply]; omega
      · have hneP : phase r.val ≠ ctr := Ne.symm hcp
        simp [hcp, hneP]
    · refine ⟨[.segment (laneAgent r.val t.val) ∅ ∅] ++
        [.issued (laneAgent r.val t.val) (ctaArriveEmission r.val t.val)] ++ ext2,
        by rw [hhist2, hhist1]; simp [List.append_assoc], ?_⟩
      intro x hx
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with (rfl | rfl) | hx
      · intro h; cases h
      · intro h; cases h
      · exact hno2 x hx

private theorem mutant_rank_cta_exit {body : MutantBody} {w : CellWrites} (r : Fin 2)
    (ts : List (Fin 128)) (hnd : ts.Nodup) :
    ∀ {c : Config (K11MutantState 2)},
      MutantOk body w c →
      128 ≤ k11Recorded (phase r.val) c.history →
      (∀ t ∈ ts, LaneAt r t c [(ctaExitEmission r.val t.val, [])]) →
      ∃ cs c', Run (k11MutantLaunch body 2 w) c cs c' ∧
        MutantOk body w c' ∧
        (∀ t ∈ ts, LaneAt r t c' []) ∧
        (∀ a, (∀ t ∈ ts, a ≠ laneAgent r.val t.val) → c'.pc a = c.pc a) ∧
        (∀ q u gs', (∀ t ∈ ts, laneAgent q.val u.val ≠ laneAgent r.val t.val) →
          LaneAt q u c gs' → LaneAt q u c' gs') ∧
        (∀ ctr, k11Recorded ctr c'.history = k11Recorded ctr c.history) ∧
        (∃ ext, c'.history = c.history ++ ext ∧
          ∀ x ∈ ext, x ≠ .issued (preAgent 0) (preEmission 0)) := by
  induction ts with
  | nil =>
    intro c ok _ _
    exact ⟨[], c, .nil _, ok, (fun _ h => by cases h), (fun _ _ => rfl),
      (fun _ _ _ _ h => h), (fun _ => rfl), ⟨[], by simp, fun _ h => by cases h⟩⟩
  | cons t rest ih =>
    intro c ok hph hat
    obtain ⟨hnm, hnd'⟩ := List.nodup_cons.mp hnd
    have hne : ∀ u ∈ rest, laneAgent r.val u.val ≠ laneAgent r.val t.val := fun u hu h =>
      hnm (by have := Fin.ext (laneAgent_inj h).2; subst this; exact hu)
    obtain ⟨cs1, c1, r1, ok1, ⟨pc1, hpc1⟩, hat1, hpres1, hrec1, hhist1⟩ :=
      mutant_lane_step ok r t (hat t (List.mem_cons_self ..))
        (fun x hx => by
          simp only [List.mem_singleton] at hx; subst hx
          exact ⟨rfl, rfl, fun _ h => by cases h⟩)
        (fun m hp hq htrk hrm =>
          let ⟨vs, hfg⟩ := mutant_fire_wait hp hq htrk (a := laneAgent r.val t.val)
            (ctr := phase r.val) (cmp := .ge) (v := 128) (md := .atomic .cta .acquire)
            (.phase r) (by change 128 ≤ k11Recorded (phase r.val) m.history; rw [hrm]; exact hph)
          ⟨_, vs, hfg,
           fun ctr hc => by
             cases ctr with
             | phase _ _ | rendezvous _ | delivered _ => trivial
             | word p =>
               change (m.mem.cell p).readAs .nat = _
               rw [k11Recorded_snoc_wait]; exact htrk (.word p) hc,
           fun _ => blockAgree_refl_view _ _⟩)
    have hrec1' : ∀ ctr, k11Recorded ctr c1.history = k11Recorded ctr c.history := fun ctr => by
      rw [hrec1]; dsimp only [ctaExitEmission]; simp [k11Recorded_snoc_wait]
    obtain ⟨cs2, c2, r2, ok2, hat2, hother2, hpres2, hrec2, ⟨ext2, hhist2, hno2⟩⟩ :=
      ih hnd' ok1 (by rw [hrec1']; exact hph) (fun u hu => hpres1 r u _ (hne u hu) (hat u (List.mem_cons_of_mem _ hu)))
    refine ⟨cs1 ++ cs2, c2, run_trans r1 r2, ok2, ?_, ?_, ?_, fun ctr => (hrec2 ctr).trans (hrec1' ctr), ?_⟩
    · intro u hu
      rcases List.mem_cons.mp hu with rfl | hu
      · exact hpres2 r u _ (fun v hv h => hne v hv h.symm) hat1
      · exact hat2 u hu
    · intro a ha
      rw [hother2 a (fun u hu => ha u (List.mem_cons_of_mem _ hu)), hpc1,
        Function.update_of_ne (ha t (List.mem_cons_self ..))]
    · intro q u gs' hneq hatQ
      exact hpres2 q u gs' (fun v hv => hneq v (List.mem_cons_of_mem _ hv))
        (hpres1 q u gs' (hneq t (List.mem_cons_self ..)) hatQ)
    · refine ⟨[.segment (laneAgent r.val t.val) ∅ ∅] ++
        [.issued (laneAgent r.val t.val) (ctaExitEmission r.val t.val)] ++ ext2,
        by rw [hhist2, hhist1]; simp [List.append_assoc], ?_⟩
      intro x hx
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with (rfl | rfl) | hx
      · intro h; cases h
      · intro h; cases h
      · exact hno2 x hx

private theorem mutant_rank_finish {body : MutantBody} {w : CellWrites} (r : Fin 2)
    (ts : List (Fin 128)) (hnd : ts.Nodup) :
    ∀ {c : Config (K11MutantState 2)},
      MutantOk body w c →
      (∀ t ∈ ts, LaneAt r t c []) →
      ∃ cs c', Run (k11MutantLaunch body 2 w) c cs c' ∧
        MutantOk body w c' ∧
        (∀ t ∈ ts, c'.pc (laneAgent r.val t.val) = none) ∧
        (∀ a, (∀ t ∈ ts, a ≠ laneAgent r.val t.val) → c'.pc a = c.pc a) ∧
        (∀ q u gs', (∀ t ∈ ts, laneAgent q.val u.val ≠ laneAgent r.val t.val) →
          LaneAt q u c gs' → LaneAt q u c' gs') ∧
        (∀ r' t' : Fin 2, k11Recorded (.word (flag r'.val t'.val)) c'.history =
          k11Recorded (.word (flag r'.val t'.val)) c.history) ∧
        (∀ q : Fin 2, k11Recorded (Stream.streamCounter q.val Bool.false) c'.history =
          k11Recorded (Stream.streamCounter q.val Bool.false) c.history) ∧
        (∀ q : Fin 2, k11Recorded (phase q.val) c'.history = k11Recorded (phase q.val) c.history) ∧
        (∀ t ∈ ts, ∃ j, j < c'.history.length ∧
          c'.history[j]? = some (.issued (laneAgent r.val t.val) (postEmission r.val t.val))) ∧
        (∃ ext, c'.history = c.history ++ ext ∧
          ∀ x ∈ ext, x ≠ .issued (preAgent 0) (preEmission 0)) := by
  induction ts with
  | nil =>
    intro c ok _
    exact ⟨[], c, .nil _, ok, (fun _ h => by cases h), (fun _ _ => rfl),
      (fun _ _ _ _ h => h), (fun _ _ => rfl), (fun _ => rfl), (fun _ => rfl),
      (fun _ h => by cases h), ⟨[], by simp, fun _ h => by cases h⟩⟩
  | cons t rest ih =>
    intro c ok hat
    obtain ⟨hnm, hnd'⟩ := List.nodup_cons.mp hnd
    have hne : ∀ u ∈ rest, laneAgent r.val u.val ≠ laneAgent r.val t.val := fun u hu h =>
      hnm (by have := Fin.ext (laneAgent_inj h).2; subst this; exact hu)
    obtain ⟨cs1, c1, r1, ok1, hpc1, hpres1, hrec1, hhist1⟩ :=
      mutant_lane_finish ok r t (hat t (List.mem_cons_self ..))
    obtain ⟨cs2, c2, r2, ok2, hnone2, hother2, hpres2, hfl2, hst2, hph2, hpost2, ⟨ext2, hhist2, hno2⟩⟩ :=
      ih hnd' ok1 (fun u hu => hpres1 r u [] (hne u hu) (hat u (List.mem_cons_of_mem _ hu)))
    have hnoFlag : ∀ r' t' : Fin 2, Counter.word (flag r'.val t'.val) ≠ Stream.streamCounter r.val Bool.true := by
      intro r' t' h; simp [Stream.streamCounter, Stream.mark, flag] at h
    have hnoStr : ∀ q : Fin 2, Stream.streamCounter q.val Bool.false ≠ Stream.streamCounter r.val Bool.true := by
      intro q h; simp [Stream.streamCounter, Stream.mark] at h
    have hnoPh : ∀ q : Fin 2, phase q.val ≠ Stream.streamCounter r.val Bool.true := by
      intro q h; simp [Stream.streamCounter, phase] at h
    refine ⟨cs1 ++ cs2, c2, run_trans r1 r2, ok2, ?_, ?_, ?_,
      (fun r' t' => by rw [hfl2, hrec1, if_neg (hnoFlag r' t')]),
      (fun q => by rw [hst2, hrec1, if_neg (hnoStr q)]),
      (fun q => by rw [hph2, hrec1, if_neg (hnoPh q)]), ?_, ?_⟩
    · intro u hu
      rcases List.mem_cons.mp hu with rfl | hu
      · rw [hother2 _ (fun v hv h => hne v hv h.symm), hpc1]; simp
      · exact hnone2 u hu
    · intro a ha
      rw [hother2 a (fun u hu => ha u (List.mem_cons_of_mem _ hu)), hpc1,
        Function.update_of_ne (ha t (List.mem_cons_self ..))]
    · intro q u gs' hneq hatQ
      exact hpres2 q u gs' (fun v hv => hneq v (List.mem_cons_of_mem _ hv))
        (hpres1 q u gs' (hneq t (List.mem_cons_self ..)) hatQ)
    · intro u hu
      rcases List.mem_cons.mp hu with rfl | hu
      · refine ⟨c.history.length + 1, ?_, ?_⟩
        · rw [hhist2, hhist1]; simp
        · rw [hhist2, hhist1, List.append_assoc, List.getElem?_append_right (by omega)]
          have : c.history.length + 1 - c.history.length = 1 := by omega
          rw [this]; rfl
      · exact hpost2 u hu
    · refine ⟨[.segment (laneAgent r.val t.val) ∅ ∅,
        .issued (laneAgent r.val t.val) (postEmission r.val t.val),
        .segment (laneAgent r.val t.val) ∅ ∅] ++ ext2,
        by rw [hhist2, hhist1, List.append_assoc], ?_⟩
      intro x hx
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with (rfl | rfl | rfl) | hx
      · intro h; cases h
      · intro h; cases h
      · intro h; cases h
      · exact hno2 x hx

/-- Helper to fire a CAS pair `(wait flag p == exp, set flag p := nv)` on a lane `(r, t)`. -/
private theorem mutant_lane_cas {body : MutantBody} {w : CellWrites}
    {c : Config (K11MutantState 2)} (ok : MutantOk body w c) (r : Fin 2) (t : Fin 128)
    {fp : Fin 2} {fq : Fin 2} {exp nv : Nat} {md₁ md₂ : Mode} {rest : List BarrierGroup}
    (hat : LaneAt r t c ((⟨laneAgent r.val t.val, .wait (.word (flag fp.val fq.val)) .eq exp md₁, .noValue⟩,
      [⟨laneAgent r.val t.val, .bump ⟨.word (flag fp.val fq.val), .set, nv, md₂⟩, .noValue⟩]) :: rest))
    (hval : k11Recorded (.word (flag fp.val fq.val)) c.history = exp) :
    ∃ cs c', Run (k11MutantLaunch body 2 w) c cs c' ∧
      MutantOk body w c' ∧
      (∃ pc', c'.pc = Function.update c.pc (laneAgent r.val t.val) (some (.ready (.laneCursor r t pc')))) ∧
      LaneAt r t c' rest ∧
      (∀ q u gs', laneAgent q.val u.val ≠ laneAgent r.val t.val → LaneAt q u c gs' → LaneAt q u c' gs') ∧
      (∀ ctr, k11Recorded ctr c'.history =
        if ctr = .word (flag fp.val fq.val) then nv else k11Recorded ctr c.history) ∧
      (∃ ext, c'.history = c.history ++ ext ∧
        ∀ x ∈ ext, x ≠ .issued (preAgent 0) (preEmission 0)) := by
  let b : Bump := ⟨.word (flag fp.val fq.val), .set, nv, md₂⟩
  obtain ⟨cs', c', r', ok', hpc', hat', hpres', hrec', hhist'⟩ :=
    mutant_lane_step ok r t hat
      (fun x hx => by
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
        rcases hx with rfl | rfl <;> exact ⟨rfl, rfl, fun _ h => by cases h⟩)
      (fun m hp hq htrk hrm =>
        ⟨_, _, mutant_fire_cas hp hq htrk (a := laneAgent r.val t.val)
          (p := flag fp.val fq.val) (exp := exp) (nv := nv) (md₁ := md₁) (md₂ := md₂)
          (.flag fp fq) (by rw [hrm, hval]),
         fun ctr hc => by
           cases ctr with
           | phase _ _ | rendezvous _ | delivered _ => trivial
           | word p =>
             change ((bumpMem w m.mem b 0).cell p).readAs .nat = _
             rw [k11Recorded_snoc_bump, k11Recorded_snoc_wait]
             by_cases hpq : flag fp.val fq.val = p
             · subst hpq
               simp only [bumpMem, b, ↓reduceIte, SignalOp.apply]
               rw [w.read_same]; rfl
             · have hne : Counter.word (flag fp.val fq.val) ≠ Counter.word p := fun h => hpq (Counter.word.inj h)
               simp only [bumpMem, b, hne, ↓reduceIte]
               rw [w.read_other m.mem _ _ _ (Ne.symm hpq)]
               exact htrk (.word p) hc,
         fun a => bumpMem_sameLocal w m.mem b 0 a⟩)
  refine ⟨cs', c', r', ok', hpc', hat', hpres', ?_, ?_⟩
  · intro ctr; rw [hrec', k11Recorded_snoc_cas]
  · refine ⟨[.segment (laneAgent r.val t.val) ∅ ∅] ++
        [⟨laneAgent r.val t.val, .wait (.word (flag fp.val fq.val)) .eq exp md₁, .noValue⟩,
         ⟨laneAgent r.val t.val, .bump ⟨.word (flag fp.val fq.val), .set, nv, md₂⟩, .noValue⟩].map
          (.issued (laneAgent r.val t.val)), by rw [hhist', List.append_assoc], ?_⟩
    intro x hx
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false, List.map_cons, List.map_nil] at hx
    rcases hx with rfl | (rfl | rfl)
    · intro h; cases h
    · intro h; cases h
    · intro h; cases h

private theorem fireGroup_issued_actor {P : Type} {l : Launch P} {a : Agent}
    {m f : Machine} {xs : List Emission} {vs : List (Option MemCell)}
    (fg : FireGroup l a m xs f vs) :
    ∃ ext, f.history = m.history ++ ext ∧ ∀ x ∈ ext, ∃ e, x = .issued a e := by
  induction fg with
  | nil => exact ⟨[], by simp, fun _ h => by cases h⟩
  | @cons _ e _ _ _ _ _ _ _ _ _ _ _ ih =>
    obtain ⟨ext, hex, hall⟩ := ih
    refine ⟨[.issued a e] ++ ext, by rw [hex, List.append_assoc], fun x hx => ?_⟩
    rcases List.mem_append.mp hx with hx | hx
    · simp only [List.mem_singleton] at hx; exact ⟨e, hx⟩
    · exact hall x hx

/-- Once an agent `target` has `cA.pc target = none`, no continuation `Run l cA cs cB`
can ever emit `.issued target e` into `history`. -/
private theorem run_no_issued_of_pc_none {P : Type} {l : Launch P} {target : Agent}
    {cA cB : Config P} {cs : Schedule} (run : Run l cA cs cB)
    (hnone : cA.pc target = none) :
    ∃ ext, cB.history = cA.history ++ ext ∧ ∀ x ∈ ext, ∀ e, x ≠ .issued target e := by
  induction run with
  | nil _ => exact ⟨[], by simp, fun _ h => by cases h⟩
  | @cons cA cM cB ch rest stp _ ih =>
    cases stp with
    | @segment a _ _ _ atPC _ _ _ _ =>
      have hne : a ≠ target := fun h => by subst h; rw [hnone] at atPC; cases atPC
      obtain ⟨ext, hex, hno⟩ := ih (by dsimp only; rw [Function.update_of_ne (Ne.symm hne)]; exact hnone)
      refine ⟨[.segment a _ _] ++ ext, by rw [hex, List.append_assoc], fun x hx e => ?_⟩
      rcases List.mem_append.mp hx with hx | hx
      · simp only [List.mem_singleton] at hx; subst hx; intro h; cases h
      · exact hno x hx e
    | @fire a _ _ _ _ _ atPC _ hfg =>
      have hne : a ≠ target := fun h => by subst h; rw [hnone] at atPC; cases atPC
      obtain ⟨ext1, hex1, hall1⟩ := fireGroup_issued_actor hfg
      obtain ⟨ext2, hex2, hno2⟩ := ih (by dsimp only; rw [Function.update_of_ne (Ne.symm hne)]; exact hnone)
      refine ⟨ext1 ++ ext2, by rw [hex2, hex1, List.append_assoc], fun x hx e => ?_⟩
      rcases List.mem_append.mp hx with hx | hx
      · obtain ⟨e', rfl⟩ := hall1 x hx
        intro h; cases h; exact hne rfl
      · exact hno2 x hx e
    | deliver _ _ _ _ _ =>
      obtain ⟨ext, hex, hno⟩ := ih hnone
      refine ⟨[.delivered _ _ _] ++ ext, by rw [hex, List.append_assoc], fun x hx e => ?_⟩
      rcases List.mem_append.mp hx with hx | hx
      · simp only [List.mem_singleton] at hx; subst hx; intro h; cases h
      · exact hno x hx e

/-- Helper: if `c.pc` is `none` on both `preAgent 0, 1` and all 256 lanes, and equals
`initial` on all other agents, and `c.pending = []`, then `Complete c`. -/
private theorem mutant_complete {body : MutantBody} {w : CellWrites}
    {c : Config (K11MutantState 2)} (hp : c.pending = [])
    (hpre : ∀ r : Fin 2, c.pc (preAgent r.val) = none)
    (hlane : ∀ (r : Fin 2) (t : Fin 128), c.pc (laneAgent r.val t.val) = none)
    (hother : ∀ a, (∀ r : Fin 2, a ≠ preAgent r.val) →
      (∀ (r : Fin 2) (t : Fin 128), a ≠ laneAgent r.val t.val) →
      c.pc a = ((k11MutantLaunch body 2 w).initial (k11ZeroInit 2)).pc a) :
    Complete c := by
  refine ⟨?_, fun o ho => by rw [hp] at ho; cases ho⟩
  intro a
  by_cases hp0 : a = preAgent 0
  · rw [hp0]; exact hpre 0
  by_cases hp1 : a = preAgent 1
  · rw [hp1]; exact hpre 1
  by_cases hl : ∃ (r : Fin 2) (t : Fin 128), a = laneAgent r.val t.val
  · obtain ⟨r, t, rfl⟩ := hl; exact hlane r t
  rw [hother a (fun r h => by fin_cases r <;> contradiction) (fun r t h => hl ⟨r, t, h⟩)]
  simp only [Launch.initial, k11MutantLaunch]
  cases a with
  | rank _ | group _ _ => rfl
  | cta ct =>
    rcases ct with ⟨r, pid⟩
    by_cases h : r < 2 ∧ pid = [1]
    · exfalso; rcases h with ⟨hr, rfl⟩
      cases r with
      | zero => exact hp0 rfl
      | succ r' =>
        cases r' with
        | zero => exact hp1 rfl
        | succ r'' => exact Nat.not_lt_zero _ (Nat.lt_of_succ_lt_succ (Nat.lt_of_succ_lt_succ hr))
    · simp only [dif_neg h, Option.map_none]
  | thread ct g t =>
    rcases ct with ⟨r, pid⟩
    cases g with
    | succ _ => rfl
    | zero =>
      by_cases h : r < 2 ∧ pid = [0] ∧ t < 128
      · exfalso; exact hl ⟨⟨r, h.1⟩, ⟨t, h.2.2⟩, by simp [laneAgent, Stream.lane, h.2.1]⟩
      · simp only [dif_neg h, Option.map_none]

/-! ## 7. Negative Check 1: Deleting the Acquire CAS (`barrierNoAcquireAt`) -/

/-- Run rank `r` completely in `barrierNoAcquireAt` (assuming `flag 0 r = 0` and `flag 1 r = 0`
and `phase r = 0`), touching ONLY rank `r`'s `preAgent` and 128 lanes. -/
private theorem noAcquire_run_rank (w : CellWrites) (r : Fin 2)
    {c : Config (K11MutantState 2)} (ok : MutantOk barrierNoAcquireAt w c)
    (hpre : c.pc (preAgent r.val) = some (.ready (.pre r)))
    (hlanes : ∀ t : Fin 128, c.pc (laneAgent r.val t.val) = some (.ready (.laneEntry r t)))
    (hf0 : k11Recorded (.word (flag 0 r.val)) c.history = 0)
    (hf1 : k11Recorded (.word (flag 1 r.val)) c.history = 0)
    (hph : k11Recorded (phase r.val) c.history = 0) :
    ∃ cs c', Run (k11MutantLaunch barrierNoAcquireAt 2 w) c cs c' ∧
      MutantOk barrierNoAcquireAt w c' ∧
      c'.pc (preAgent r.val) = none ∧
      (∀ t : Fin 128, c'.pc (laneAgent r.val t.val) = none) ∧
      (∀ a, a ≠ preAgent r.val → (∀ t : Fin 128, a ≠ laneAgent r.val t.val) → c'.pc a = c.pc a) ∧
      (∀ t : Fin 2, k11Recorded (.word (flag t.val (1 - r.val))) c'.history =
        k11Recorded (.word (flag t.val (1 - r.val))) c.history) ∧
      k11Recorded (phase (1 - r.val)) c'.history = k11Recorded (phase (1 - r.val)) c.history ∧
      (∃ j, j < c'.history.length ∧
        c'.history[j]? = some (.issued (laneAgent r.val 0) (postEmission r.val 0))) ∧
      (r.val = 1 → ∃ ext, c'.history = c.history ++ ext ∧
        ∀ x ∈ ext, x ≠ .issued (preAgent 0) (preEmission 0)) := by
  -- 1. preAgent r finishes
  obtain ⟨cs1, c1, r1, ok1, hpc1, _, hrec1, hhist1⟩ := mutant_run_pre ok r hpre
  have hstr1 : 1 ≤ k11Recorded (Stream.streamCounter r.val Bool.false) c1.history := by
    rw [hrec1]; simp
  have hfl1 : ∀ t : Fin 2, k11Recorded (.word (flag t.val r.val)) c1.history = 0 := fun t => by
    rw [hrec1]
    have hne : Counter.word (flag t.val r.val) ≠ Stream.streamCounter r.val Bool.false := by
      simp [Stream.streamCounter, Stream.mark, flag]
    rw [if_neg hne]; fin_cases t <;> assumption
  have hflO1 : ∀ t : Fin 2, k11Recorded (.word (flag t.val (1 - r.val))) c1.history =
      k11Recorded (.word (flag t.val (1 - r.val))) c.history := fun t => by
    rw [hrec1, if_neg (by simp [Stream.streamCounter, Stream.mark, flag])]
  have hph1 : k11Recorded (phase r.val) c1.history = 0 := by
    rw [hrec1, if_neg (by simp [Stream.streamCounter, phase])]; exact hph
  have hphO1 : k11Recorded (phase (1 - r.val)) c1.history = k11Recorded (phase (1 - r.val)) c.history := by
    rw [hrec1, if_neg (by simp [Stream.streamCounter, phase])]
  -- 2. All 128 lanes of rank r take entryEmission
  obtain ⟨cs2, c2, r2, ok2, hat2, hother2, _, hrec2, ⟨ext2, hhist2, hno2⟩⟩ :=
    mutant_rank_entries r (barrierNoAcquireAt_readFree r.val) (fun t => noAcquireGroups r.val t.val)
      (fun t => noAcquireCuts r t) (List.finRange 128) (List.nodup_finRange 128) ok1 hstr1
      (fun t _ => by rw [hpc1, Function.update_of_ne (preAgent_ne_laneAgent r.val r.val t.val).symm]; exact hlanes t)
  -- 3. Active lanes (r, 0) and (r, 1) execute (w0 r t, [s1 r t])
  let t0 : Fin 128 := ⟨0, by omega⟩
  let t1 : Fin 128 := ⟨1, by omega⟩
  have hat2_0 : LaneAt r t0 c2 ((w0 r.val 0, [s1 r.val 0]) ::
      [(ctaArriveEmission r.val 0, []), (ctaExitEmission r.val 0, [])]) := by
    simpa [noAcquireGroups, t0] using hat2 t0 (List.mem_finRange t0)
  obtain ⟨cs3, c3, r3, ok3, ⟨pc3, hpc3⟩, hat3_0, hpres3, hrec3, ⟨ext3, hhist3, hno3⟩⟩ :=
    mutant_lane_cas (fp := 0) (fq := r) (exp := 0) (nv := 1) ok2 r t0 hat2_0
      (by rw [hrec2]; exact hfl1 0)
  have hat3_1 : LaneAt r t1 c3 ((w0 r.val 1, [s1 r.val 1]) ::
      [(ctaArriveEmission r.val 1, []), (ctaExitEmission r.val 1, [])]) := by
    have h01 : laneAgent r.val 1 ≠ laneAgent r.val 0 := fun h => by
      have := (laneAgent_inj h).2; simp at this
    exact hpres3 r t1 _ h01 (by simpa [noAcquireGroups, t1] using hat2 t1 (List.mem_finRange t1))
  have hfl3_1 : k11Recorded (.word (flag 1 r.val)) c3.history = 0 := by
    rw [hrec3, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this), hrec2]
    exact hfl1 1
  obtain ⟨cs4, c4, r4, ok4, ⟨pc4, hpc4⟩, hat4_1, hpres4, hrec4, ⟨ext4, hhist4, hno4⟩⟩ :=
    mutant_lane_cas (fp := 1) (fq := r) (exp := 0) (nv := 1) ok3 r t1 hat3_1 hfl3_1
  -- Now all 128 lanes of rank r are at [ctaArrive, ctaExit]
  have hat4_all : ∀ t ∈ List.finRange 128,
      LaneAt r t c4 [(ctaArriveEmission r.val t.val, []), (ctaExitEmission r.val t.val, [])] := fun t _ => by
    by_cases h0 : t = t0
    · subst h0
      exact hpres4 r t0 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this) hat3_0
    · by_cases h1 : t = t1
      · subst h1; exact hat4_1
      · have htge : ¬ t.val < 2 := by
          intro hlt
          have : t.val = 0 ∨ t.val = 1 := by omega
          rcases this with hv | hv
          · exact h0 (Fin.ext hv)
          · exact h1 (Fin.ext hv)
        have hne0 : laneAgent r.val t.val ≠ laneAgent r.val 0 := fun h => h0 (Fin.ext (laneAgent_inj h).2)
        have hne1 : laneAgent r.val t.val ≠ laneAgent r.val 1 := fun h => h1 (Fin.ext (laneAgent_inj h).2)
        exact hpres4 r t _ hne1 (hpres3 r t _ hne0 (by simpa [noAcquireGroups, htge] using hat2 t (List.mem_finRange t)))
  -- 4. CTA arrive for all 128 lanes of rank r -> phase r = 128
  obtain ⟨cs5, c5, r5, ok5, hat5, hother5, _, hrec5, ⟨ext5, hhist5, hno5⟩⟩ :=
    mutant_rank_cta_arrive r (List.finRange 128) (List.nodup_finRange 128) ok4 hat4_all
  have hph5 : 128 ≤ k11Recorded (phase r.val) c5.history := by
    rw [hrec5, if_pos rfl, hrec4, if_neg (by simp [phase]), hrec3, if_neg (by simp [phase]), hrec2, hph1]
    simp
  -- 5. CTA exit for all 128 lanes of rank r
  obtain ⟨cs6, c6, r6, ok6, hat6, hother6, _, hrec6, ⟨ext6, hhist6, hno6⟩⟩ :=
    mutant_rank_cta_exit r (List.finRange 128) (List.nodup_finRange 128) ok5 hph5 hat5
  -- 6. Post emission and finish for all 128 lanes of rank r
  obtain ⟨cs7, c7, r7, ok7, hnone7, hother7, _, hfl7, _, hph7, hpost7, ⟨ext7, hhist7, hno7⟩⟩ :=
    mutant_rank_finish r (List.finRange 128) (List.nodup_finRange 128) ok6 hat6
  have rAll := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4 (run_trans r5 (run_trans r6 r7)))))
  have hotherAll : ∀ a, a ≠ preAgent r.val → (∀ t : Fin 128, a ≠ laneAgent r.val t.val) → c7.pc a = c.pc a := by
    intro a hap hal
    rw [hother7 a (fun t _ => hal t), hother6 a (fun t _ => hal t), hother5 a (fun t _ => hal t),
      hpc4, Function.update_of_ne (hal t1), hpc3, Function.update_of_ne (hal t0),
      hother2 a (fun t _ => hal t), hpc1, Function.update_of_ne hap]
  have hpreNone : c7.pc (preAgent r.val) = none := by
    have hap : ∀ t : Fin 128, preAgent r.val ≠ laneAgent r.val t.val := fun t => preAgent_ne_laneAgent r.val r.val t.val
    rw [hother7 _ (fun t _ => hap t), hother6 _ (fun t _ => hap t), hother5 _ (fun t _ => hap t),
      hpc4, Function.update_of_ne (hap t1), hpc3, Function.update_of_ne (hap t0),
      hother2 _ (fun t _ => hap t), hpc1]; simp
  refine ⟨_, c7, rAll, ok7, hpreNone, fun t => hnone7 t (List.mem_finRange t), hotherAll, ?_, ?_,
    hpost7 t0 (List.mem_finRange t0), ?_⟩
  · intro t
    have hneR : r.val ≠ 1 - r.val := by omega
    let rO : Fin 2 := ⟨1 - r.val, by omega⟩
    have hfl7' := hfl7 t rO
    dsimp only [rO] at hfl7'
    rw [hfl7', hrec6, hrec5, if_neg (by simp [phase]), hrec4,
      if_neg (fun h => hneR (flag_inj' (Counter.word.inj h)).2.symm), hrec3,
      if_neg (fun h => hneR (flag_inj' (Counter.word.inj h)).2.symm), hrec2, hflO1]
  · have hneR : phase (1 - r.val) ≠ phase r.val := fun h => by
      have : 1 - r.val = r.val := by simpa [phase] using h
      omega
    let rO : Fin 2 := ⟨1 - r.val, by omega⟩
    have hph7' := hph7 rO
    dsimp only [rO] at hph7'
    rw [hph7', hrec6, hrec5, if_neg hneR, hrec4, if_neg (by simp [phase]),
      hrec3, if_neg (by simp [phase]), hrec2, hphO1]
  · intro hr1
    refine ⟨[.segment (preAgent r.val) ∅ ∅, .issued (preAgent r.val) (preEmission r.val),
      .segment (preAgent r.val) ∅ ∅] ++ ext2 ++ ext3 ++ ext4 ++ ext5 ++ ext6 ++ ext7,
      by rw [hhist7, hhist6, hhist5, hhist4, hhist3, hhist2, hhist1]; simp [List.append_assoc], ?_⟩
    intro x hx
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with ((((((rfl | rfl | rfl) | h) | h) | h) | h) | h) | h
    · intro h; cases h
    · intro h
      have h1 : preAgent r.val = preAgent 0 := by injection h
      have := preAgent_inj h1; omega
    · intro h; cases h
    · exact hno2 x h
    · exact hno3 x h
    · exact hno4 x h
    · exact hno5 x h
    · exact hno6 x h
    · exact hno7 x h

/-- **Committed Negative Check 1a (delete acquire CAS — prefix HB):** in `k11MutantLaunch
barrierNoAcquireAt 2 w`, there is a reachable run where rank 1 completes `postEmission 1 0`
while rank 0 has never issued `preEmission 0`, breaking the K11 HB theorem. -/
theorem noAcquire_breaks_hb (w : CellWrites) :
    ¬ (∀ sched f,
      Run (k11MutantLaunch barrierNoAcquireAt 2 w)
        ((k11MutantLaunch barrierNoAcquireAt 2 w).initial (k11ZeroInit 2)) sched f →
      ∀ (r₁ r₂ : Fin 2) (t₂ : Fin 128) (p : Addr) (j : Nat),
        f.history[j]? = some (.issued (laneAgent r₂.val t₂.val) (postEmission r₂.val t₂.val)) →
        ∃ i, f.history[i]? = some (.issued (preAgent r₁.val) (preEmission r₁.val)) ∧
          HB (k11MutantLaunch barrierNoAcquireAt 2 w) f.history p i j) := by
  intro hAll
  obtain ⟨cs1, c1, run1, _, _, _, _, _, _, ⟨j, _, hj⟩, hno⟩ :=
    noAcquire_run_rank w (1 : Fin 2) (mutantOk_initial barrierNoAcquireAt w)
      (by simp [Launch.initial, k11MutantLaunch, preAgent, Stream.host])
      (fun t => by simp [Launch.initial, k11MutantLaunch, laneAgent, Stream.lane, t.isLt])
      rfl rfl rfl
  obtain ⟨ext, hhist, hnoPre0⟩ := hno rfl
  obtain ⟨i, hi, _⟩ := hAll cs1 c1 run1 (0 : Fin 2) (1 : Fin 2) ⟨0, by omega⟩ (flag 0 0) j hj
  have hmem : Occurrence.issued (preAgent 0) (preEmission 0) ∈ c1.history := List.mem_of_getElem? hi
  rw [hhist] at hmem
  simp only [Launch.initial, List.nil_append] at hmem
  exact hnoPre0 _ hmem rfl

/-- **Committed Negative Check 1b (delete acquire CAS — complete-run `ImplementsAll`):**
there is a **complete** two-rank run of `k11MutantLaunch barrierNoAcquireAt 2 w` where
`postEmission 1 0` precedes every `preEmission 0`, refuting `ImplementsAll ... (K11MutantPost ...)`. -/
theorem noAcquire_breaks_implementsAll (w : CellWrites) :
    ¬ ImplementsAll (k11MutantLaunch barrierNoAcquireAt 2 w) (k11ZeroInit 2)
        (K11MutantPost barrierNoAcquireAt 2 w) := by
  intro ⟨_, hPost⟩
  -- Phase A: finish rank 1 completely before rank 0 starts
  obtain ⟨cs1, c1, run1, ok1, hpre1, hlane1, hother1, hflO1, hphO1, ⟨j, hjlt, hj⟩, hno1⟩ :=
    noAcquire_run_rank w (1 : Fin 2) (mutantOk_initial barrierNoAcquireAt w)
      (by simp [Launch.initial, k11MutantLaunch, preAgent, Stream.host])
      (fun t => by simp [Launch.initial, k11MutantLaunch, laneAgent, Stream.lane, t.isLt])
      rfl rfl rfl
  obtain ⟨ext1, hhist1, hnoPre0⟩ := hno1 rfl
  -- Phase B: finish rank 0 completely
  obtain ⟨cs2, c2, run2, ok2, hpre0, hlane0, hother2, _, _, _, _⟩ :=
    noAcquire_run_rank w (0 : Fin 2) ok1
      (by
        rw [hother1 _ (fun h => by have := preAgent_inj h; simp at this) (fun t => preAgent_ne_laneAgent _ _ _)]
        simp [Launch.initial, k11MutantLaunch, preAgent, Stream.host])
      (fun t => by
        rw [hother1 _ (preAgent_ne_laneAgent _ _ _).symm (fun u h => by have := (laneAgent_inj h).1; simp at this)]
        simp [Launch.initial, k11MutantLaunch, laneAgent, Stream.lane, t.isLt])
      (by simpa using hflO1 0) (by simpa using hflO1 1) (by simpa using hphO1)
  have hcomp : Complete c2 := mutant_complete ok2.pending
    (fun r => by
      fin_cases r
      · exact hpre0
      · rw [hother2 _ (fun h => by have := preAgent_inj h; simp at this) (fun t => preAgent_ne_laneAgent _ _ _)]
        exact hpre1)
    (fun r t => by
      fin_cases r
      · exact hlane0 t
      · rw [hother2 _ (preAgent_ne_laneAgent _ _ _).symm (fun u h => by have := (laneAgent_inj h).1; simp at this)]
        exact hlane1 t)
    (fun a hap hal => by
      rw [hother2 a (hap 0) (fun t => hal 0 t), hother1 a (hap 1) (fun t => hal 1 t)])
  -- Every occurrence of `postEmission 1 0` at `j` occurs before every `preEmission 0`
  have hrun := run_trans run1 run2
  obtain ⟨_, hhbAll⟩ := hPost _ c2 hrun hcomp
  obtain ⟨i, j', hi, hj', hhb⟩ := hhbAll (0 : Fin 2) (1 : Fin 2) ⟨0, by omega⟩ (flag 0 0)
  -- `c1.history` is a prefix of `c2.history`, and `laneAgent 1 0` is already `none` at `c1`
  obtain ⟨suf, hsuf, hnoPost1⟩ := run_no_issued_of_pc_none (target := laneAgent 1 0) run2
    (hlane1 ⟨0, by omega⟩)
  have hi_ge : c1.history.length ≤ i := by
    by_contra hlt
    have h1 : c1.history[i]? = some (.issued (preAgent 0) (preEmission 0)) := by
      rw [hsuf, List.getElem?_append_left (by omega)] at hi; exact hi
    have hmem := List.mem_of_getElem? h1
    rw [hhist1] at hmem; simp only [Launch.initial, List.nil_append] at hmem
    exact hnoPre0 _ hmem rfl
  have hj'_lt : j' < c1.history.length := by
    by_contra hge
    have hmem : Occurrence.issued (laneAgent 1 0) (postEmission 1 0) ∈ suf := by
      rw [hsuf, List.getElem?_append_right (by omega)] at hj'
      exact List.mem_of_getElem? hj'
    exact hnoPost1 _ hmem _ rfl
  have hlt := HB.lt hhb
  omega

/-! ## 8. Negative Check 2: Deleting the Reset CAS (`barrierNoResetAt`) -/

/-- **Committed Negative Check 2a (delete reset CAS — flags back at `0`):**
there is a **complete** two-rank run of `k11MutantLaunch barrierNoResetAt 2 w`
(keeping the acquire CAS wait on `1`, deleting the reset-to-`0`) whose final memory
leaves `flag 0 1 = 1 ≠ 0`. -/
theorem noReset_breaks_flags_zero (w : CellWrites) :
    ¬ (∀ sched f,
      Run (k11MutantLaunch barrierNoResetAt 2 w)
        ((k11MutantLaunch barrierNoResetAt 2 w).initial (k11ZeroInit 2)) sched f →
      Complete f →
      ∀ r t : Fin 2, (f.mem.cell (flag r.val t.val)).readAs .nat = some 0) := by
  intro hAll
  let t0 : Fin 128 := ⟨0, by omega⟩
  let t1 : Fin 128 := ⟨1, by omega⟩
  -- Wave 1: preAgent 0 and preAgent 1 finish
  obtain ⟨cs1, c1, r1, ok1, hpc1, _, hrec1, _⟩ :=
    mutant_run_pre (mutantOk_initial barrierNoResetAt w) (0 : Fin 2)
      (by simp [Launch.initial, k11MutantLaunch, preAgent, Stream.host])
  obtain ⟨cs2, c2, r2, ok2, hpc2, _, hrec2, _⟩ :=
    mutant_run_pre ok1 (1 : Fin 2)
      (by rw [hpc1, Function.update_of_ne (fun h => by have := preAgent_inj h; simp at this)]
          simp [Launch.initial, k11MutantLaunch, preAgent, Stream.host])
  simp only [Fin.val_zero, Fin.val_one] at hpc1 hpc2 hrec1 hrec2
  have hstr0 : 1 ≤ k11Recorded (Stream.streamCounter 0 Bool.false) c2.history := by
    rw [hrec2, if_neg (by simp [Stream.streamCounter, Stream.mark]), hrec1]; simp
  have hstr1 : 1 ≤ k11Recorded (Stream.streamCounter 1 Bool.false) c2.history := by
    rw [hrec2, if_pos rfl]; simp
  have hfl2 : ∀ r t : Fin 2, k11Recorded (.word (flag r.val t.val)) c2.history = 0 := fun r t => by
    rw [hrec2, if_neg (by simp [Stream.streamCounter, Stream.mark, flag]),
      hrec1, if_neg (by simp [Stream.streamCounter, Stream.mark, flag])]; rfl
  have hph2 : ∀ r : Fin 2, k11Recorded (phase r.val) c2.history = 0 := fun r => by
    rw [hrec2, if_neg (by simp [Stream.streamCounter, phase]),
      hrec1, if_neg (by simp [Stream.streamCounter, phase])]; rfl
  -- Wave 2: all 256 lanes take entryEmission
  obtain ⟨cs3, c3, r3, ok3, hat3_0, hother3, _, hrec3, _⟩ :=
    mutant_rank_entries (0 : Fin 2) (barrierNoResetAt_readFree 0) (fun t => noResetGroups 0 t.val)
      (fun t => noResetCuts 0 t) (List.finRange 128) (List.nodup_finRange 128) ok2 hstr0
      (fun t _ => by
        rw [hpc2, Function.update_of_ne (preAgent_ne_laneAgent _ _ _).symm,
          hpc1, Function.update_of_ne (preAgent_ne_laneAgent _ _ _).symm]
        simp [Launch.initial, k11MutantLaunch, laneAgent, Stream.lane, t.isLt])
  obtain ⟨cs4, c4, r4, ok4, hat4_1, hother4, hpres4, hrec4, _⟩ :=
    mutant_rank_entries (1 : Fin 2) (barrierNoResetAt_readFree 1) (fun t => noResetGroups 1 t.val)
      (fun t => noResetCuts 1 t) (List.finRange 128) (List.nodup_finRange 128) ok3 (by rw [hrec3]; exact hstr1)
      (fun t _ => by
        rw [hother3 _ (fun u _ h => by have := (laneAgent_inj h).1; simp at this),
          hpc2, Function.update_of_ne (preAgent_ne_laneAgent _ _ _).symm,
          hpc1, Function.update_of_ne (preAgent_ne_laneAgent _ _ _).symm]
        simp [Launch.initial, k11MutantLaunch, laneAgent, Stream.lane, t.isLt])
  have hat4_0 : ∀ t : Fin 128, LaneAt (0 : Fin 2) t c4 (noResetGroups 0 t.val) := fun t =>
    hpres4 0 t _ (fun u _ h => by have := (laneAgent_inj h).1; simp at this) (hat3_0 t (List.mem_finRange t))
  -- Wave 3: 4 active lanes execute (w0 r t, [s1 r t]) -> all 4 flags = 1
  obtain ⟨cs5a, c5a, r5a, ok5a, ⟨_, hpc5a⟩, hat5a_00, hpres5a, hrec5a, _⟩ :=
    mutant_lane_cas (fp := 0) (fq := 0) (exp := 0) (nv := 1) ok4 0 t0
      (by simpa [noResetGroups, t0] using hat4_0 t0) (by rw [hrec4, hrec3]; exact hfl2 0 0)
  obtain ⟨cs5b, c5b, r5b, ok5b, ⟨_, hpc5b⟩, hat5b_01, hpres5b, hrec5b, _⟩ :=
    mutant_lane_cas (fp := 1) (fq := 0) (exp := 0) (nv := 1) ok5a 0 t1
      (hpres5a 0 t1 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this)
        (by simpa [noResetGroups, t1] using hat4_0 t1))
      (by rw [hrec5a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this), hrec4, hrec3]; exact hfl2 1 0)
  obtain ⟨cs5c, c5c, r5c, ok5c, ⟨_, hpc5c⟩, hat5c_10, hpres5c, hrec5c, _⟩ :=
    mutant_lane_cas (fp := 0) (fq := 1) (exp := 0) (nv := 1) ok5b 1 t0
      (hpres5b 1 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
        (hpres5a 1 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (by simpa [noResetGroups, t0] using hat4_1 t0 (List.mem_finRange t0))))
      (by rw [hrec5b, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this),
        hrec5a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this), hrec4, hrec3]; exact hfl2 0 1)
  obtain ⟨cs5d, c5d, r5d, ok5d, ⟨_, hpc5d⟩, hat5d_11, hpres5d, hrec5d, _⟩ :=
    mutant_lane_cas (fp := 1) (fq := 1) (exp := 0) (nv := 1) ok5c 1 t1
      (hpres5c 1 t1 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this)
        (hpres5b 1 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres5a 1 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
            (by simpa [noResetGroups, t1] using hat4_1 t1 (List.mem_finRange t1)))))
      (by rw [hrec5c, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this),
        hrec5b, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this),
        hrec5a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this), hrec4, hrec3]; exact hfl2 1 1)
  have hfl5 : ∀ r t : Fin 2, k11Recorded (.word (flag r.val t.val)) c5d.history = 1 := by
    intro r t; fin_cases r <;> fin_cases t
    · rw [hrec5d, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this),
        hrec5c, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this),
        hrec5b, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this), hrec5a]; rfl
    · rw [hrec5d, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this), hrec5c]; rfl
    · rw [hrec5d, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this),
        hrec5c, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this), hrec5b]; rfl
    · rw [hrec5d]; rfl
  -- Wave 4: 4 active lanes execute (w1 r t, [s1Self r t]) -> all 4 flags STAY 1!
  obtain ⟨cs6a, c6a, r6a, ok6a, ⟨_, hpc6a⟩, hat6a_00, hpres6a, hrec6a, _⟩ :=
    mutant_lane_cas (fp := 0) (fq := 0) (exp := 1) (nv := 1) ok5d 0 t0
      (hpres5d 0 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
        (hpres5c 0 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres5b 0 t0 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this) hat5a_00)))
      (hfl5 0 0)
  obtain ⟨cs6b, c6b, r6b, ok6b, ⟨_, hpc6b⟩, hat6b_01, hpres6b, hrec6b, _⟩ :=
    mutant_lane_cas (fp := 0) (fq := 1) (exp := 1) (nv := 1) ok6a 0 t1
      (hpres6a 0 t1 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this)
        (hpres5d 0 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres5c 0 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this) hat5b_01)))
      (by rw [hrec6a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this)]; exact hfl5 0 1)
  obtain ⟨cs6c, c6c, r6c, ok6c, ⟨_, hpc6c⟩, hat6c_10, hpres6c, hrec6c, _⟩ :=
    mutant_lane_cas (fp := 1) (fq := 0) (exp := 1) (nv := 1) ok6b 1 t0
      (hpres6b 1 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
        (hpres6a 1 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres5d 1 t0 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this) hat5c_10)))
      (by rw [hrec6b, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this),
        hrec6a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this)]; exact hfl5 1 0)
  obtain ⟨cs6d, c6d, r6d, ok6d, ⟨_, hpc6d⟩, hat6d_11, hpres6d, hrec6d, _⟩ :=
    mutant_lane_cas (fp := 1) (fq := 1) (exp := 1) (nv := 1) ok6c 1 t1
      (hpres6c 1 t1 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this)
        (hpres6b 1 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres6a 1 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this) hat5d_11)))
      (by rw [hrec6c, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this),
        hrec6b, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this),
        hrec6a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this)]; exact hfl5 1 1)
  have hfl6_01 : k11Recorded (.word (flag 0 1)) c6d.history = 1 := by
    rw [hrec6d, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this),
      hrec6c, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this), hrec6b]; rfl
  -- Now all 256 lanes are at [ctaArrive, ctaExit]
  have hat6_0 : ∀ t ∈ List.finRange 128,
      LaneAt (0 : Fin 2) t c6d [(ctaArriveEmission 0 t.val, []), (ctaExitEmission 0 t.val, [])] := fun t _ => by
    by_cases h0 : t = t0
    · subst h0
      exact hpres6d 0 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
        (hpres6c 0 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres6b 0 t0 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this) hat6a_00))
    · by_cases h1 : t = t1
      · subst h1
        exact hpres6d 0 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres6c 0 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this) hat6b_01)
      · have htge : ¬ t.val < 2 := by
          intro hlt; have : t.val = 0 ∨ t.val = 1 := by omega
          rcases this with hv | hv; exact h0 (Fin.ext hv); exact h1 (Fin.ext hv)
        have hne0 : laneAgent 0 t.val ≠ laneAgent 0 0 := fun h => h0 (Fin.ext (laneAgent_inj h).2)
        have hne1 : laneAgent 0 t.val ≠ laneAgent 0 1 := fun h => h1 (Fin.ext (laneAgent_inj h).2)
        have hne10 : laneAgent 0 t.val ≠ laneAgent 1 0 := fun h => by have := (laneAgent_inj h).1; simp at this
        have hne11 : laneAgent 0 t.val ≠ laneAgent 1 1 := fun h => by have := (laneAgent_inj h).1; simp at this
        exact hpres6d 0 t _ hne11 (hpres6c 0 t _ hne10 (hpres6b 0 t _ hne1 (hpres6a 0 t _ hne0
          (hpres5d 0 t _ hne11 (hpres5c 0 t _ hne10 (hpres5b 0 t _ hne1 (hpres5a 0 t _ hne0
            (by simpa [noResetGroups, htge] using hat4_0 t))))))))
  have hat6_1 : ∀ t ∈ List.finRange 128,
      LaneAt (1 : Fin 2) t c6d [(ctaArriveEmission 1 t.val, []), (ctaExitEmission 1 t.val, [])] := fun t _ => by
    by_cases h0 : t = t0
    · subst h0
      exact hpres6d 1 t0 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this) hat6c_10
    · by_cases h1 : t = t1
      · subst h1; exact hat6d_11
      · have htge : ¬ t.val < 2 := by
          intro hlt; have : t.val = 0 ∨ t.val = 1 := by omega
          rcases this with hv | hv; exact h0 (Fin.ext hv); exact h1 (Fin.ext hv)
        have hne0 : laneAgent 1 t.val ≠ laneAgent 1 0 := fun h => h0 (Fin.ext (laneAgent_inj h).2)
        have hne1 : laneAgent 1 t.val ≠ laneAgent 1 1 := fun h => h1 (Fin.ext (laneAgent_inj h).2)
        have hne00 : laneAgent 1 t.val ≠ laneAgent 0 0 := fun h => by have := (laneAgent_inj h).1; simp at this
        have hne01 : laneAgent 1 t.val ≠ laneAgent 0 1 := fun h => by have := (laneAgent_inj h).1; simp at this
        exact hpres6d 1 t _ hne1 (hpres6c 1 t _ hne0 (hpres6b 1 t _ hne01 (hpres6a 1 t _ hne00
          (hpres5d 1 t _ hne1 (hpres5c 1 t _ hne0 (hpres5b 1 t _ hne01 (hpres5a 1 t _ hne00
            (by simpa [noResetGroups, htge] using hat4_1 t (List.mem_finRange t)))))))))
  have hph6 : ∀ r : Fin 2, k11Recorded (phase r.val) c6d.history = 0 := fun r => by
    rw [hrec6d, if_neg (by simp [phase]), hrec6c, if_neg (by simp [phase]),
      hrec6b, if_neg (by simp [phase]), hrec6a, if_neg (by simp [phase]),
      hrec5d, if_neg (by simp [phase]), hrec5c, if_neg (by simp [phase]),
      hrec5b, if_neg (by simp [phase]), hrec5a, if_neg (by simp [phase]),
      hrec4, hrec3]; exact hph2 r
  -- Waves 5-7: CTA arrive, CTA exit, postEmission + finish on rank 0 then rank 1
  obtain ⟨cs7a, c7a, r7a, ok7a, hat7a_0, hother7a, hpres7a, hrec7a, _⟩ :=
    mutant_rank_cta_arrive (0 : Fin 2) (List.finRange 128) (List.nodup_finRange 128) ok6d hat6_0
  obtain ⟨cs7b, c7b, r7b, ok7b, hat7b_0, hother7b, hpres7b, hrec7b, _⟩ :=
    mutant_rank_cta_exit (0 : Fin 2) (List.finRange 128) (List.nodup_finRange 128) ok7a
      (by rw [hrec7a, if_pos rfl, hph6 0]; simp) hat7a_0
  obtain ⟨cs7c, c7c, r7c, ok7c, hnone7c_0, hother7c, hpres7c, hfl7c, _, hph7c, _, _⟩ :=
    mutant_rank_finish (0 : Fin 2) (List.finRange 128) (List.nodup_finRange 128) ok7b hat7b_0
  have hat7c_1 : ∀ t ∈ List.finRange 128,
      LaneAt (1 : Fin 2) t c7c [(ctaArriveEmission 1 t.val, []), (ctaExitEmission 1 t.val, [])] := fun t ht =>
    hpres7c 1 t _ (fun u _ h => by have := (laneAgent_inj h).1; simp at this)
      (hpres7b 1 t _ (fun u _ h => by have := (laneAgent_inj h).1; simp at this)
        (hpres7a 1 t _ (fun u _ h => by have := (laneAgent_inj h).1; simp at this) (hat6_1 t ht)))
  obtain ⟨cs8a, c8a, r8a, ok8a, hat8a_1, hother8a, _, hrec8a, _⟩ :=
    mutant_rank_cta_arrive (1 : Fin 2) (List.finRange 128) (List.nodup_finRange 128) ok7c hat7c_1
  obtain ⟨cs8b, c8b, r8b, ok8b, hat8b_1, hother8b, _, hrec8b, _⟩ :=
    mutant_rank_cta_exit (1 : Fin 2) (List.finRange 128) (List.nodup_finRange 128) ok8a
      (by
        rw [hrec8a, if_pos rfl, hph7c 1, hrec7b, hrec7a,
          if_neg (by intro h; simp [phase] at h), hph6 1]; simp) hat8a_1
  obtain ⟨cs8c, c8c, r8c, ok8c, hnone8c_1, hother8c, _, hfl8c, _, _, _, _⟩ :=
    mutant_rank_finish (1 : Fin 2) (List.finRange 128) (List.nodup_finRange 128) ok8b hat8b_1
  have rAll := run_trans r1 (run_trans r2 (run_trans r3 (run_trans r4
    (run_trans r5a (run_trans r5b (run_trans r5c (run_trans r5d
      (run_trans r6a (run_trans r6b (run_trans r6c (run_trans r6d
        (run_trans r7a (run_trans r7b (run_trans r7c
          (run_trans r8a (run_trans r8b r8c))))))))))))))))
  have hotherFrom2 : ∀ a, (∀ (r : Fin 2) (t : Fin 128), a ≠ laneAgent r.val t.val) → c8c.pc a = c2.pc a := by
    intro a hal
    rw [hother8c a (fun t _ => hal 1 t), hother8b a (fun t _ => hal 1 t), hother8a a (fun t _ => hal 1 t),
      hother7c a (fun t _ => hal 0 t), hother7b a (fun t _ => hal 0 t), hother7a a (fun t _ => hal 0 t),
      hpc6d, Function.update_of_ne (hal 1 t1), hpc6c, Function.update_of_ne (hal 1 t0),
      hpc6b, Function.update_of_ne (hal 0 t1), hpc6a, Function.update_of_ne (hal 0 t0),
      hpc5d, Function.update_of_ne (hal 1 t1), hpc5c, Function.update_of_ne (hal 1 t0),
      hpc5b, Function.update_of_ne (hal 0 t1), hpc5a, Function.update_of_ne (hal 0 t0),
      hother4 a (fun t _ => hal 1 t), hother3 a (fun t _ => hal 0 t)]
  have hcomp : Complete c8c := mutant_complete ok8c.pending
    (fun r => by
      rw [hotherFrom2 _ (fun q t => preAgent_ne_laneAgent r.val q.val t.val)]
      fin_cases r
      · rw [hpc2, Function.update_of_ne (fun h => by have := preAgent_inj h; simp at this), hpc1]; simp
      · rw [hpc2]; simp)
    (fun r t => by
      fin_cases r
      · rw [hother8c _ (fun u _ h => by have := (laneAgent_inj h).1; simp at this),
          hother8b _ (fun u _ h => by have := (laneAgent_inj h).1; simp at this),
          hother8a _ (fun u _ h => by have := (laneAgent_inj h).1; simp at this)]
        exact hnone7c_0 t (List.mem_finRange t)
      · exact hnone8c_1 t (List.mem_finRange t))
    (fun a hap hal => by
      have hap1 : a ≠ preAgent 1 := hap 1
      have hap0 : a ≠ preAgent 0 := hap 0
      rw [hotherFrom2 a hal, hpc2, Function.update_of_ne hap1, hpc1, Function.update_of_ne hap0])
  -- Final memory has flag 0 1 = 1 ≠ 0!
  have hflag1 : (c8c.mem.cell (flag 0 1)).readAs .nat = some 1 := by
    have htrk := ok8c.tracked (.word (flag 0 1)) (.flag 0 1)
    change (c8c.mem.cell (flag 0 1)).readAs .nat = some (k11Recorded (.word (flag 0 1)) c8c.history) at htrk
    have hf8 := hfl8c 0 1; have hf7 := hfl7c 0 1
    simp only [Fin.val_zero, Fin.val_one] at hf8 hf7
    rw [htrk, hf8, hrec8b, hrec8a, if_neg (by simp [phase]), hf7, hrec7b, hrec7a,
      if_neg (by simp [phase]), hfl6_01]
  have hflag0 := hAll _ c8c rAll hcomp 0 1
  simp only [Fin.val_zero, Fin.val_one] at hflag0
  rw [hflag1] at hflag0
  cases hflag0

/-- **Committed Negative Check 2b (delete reset CAS — `ImplementsAll`):**
`barrierNoResetAt` breaks `ImplementsAll (k11MutantLaunch barrierNoResetAt 2 w) ...`. -/
theorem noReset_breaks_implementsAll (w : CellWrites) :
    ¬ ImplementsAll (k11MutantLaunch barrierNoResetAt 2 w) (k11ZeroInit 2)
        (K11MutantPost barrierNoResetAt 2 w) := by
  intro ⟨_, hPost⟩
  exact noReset_breaks_flags_zero w (fun sched f run done => (hPost sched f run done).1)

/-! ## 9. Negative Check 3: Deleting the CTA Barrier (`barrierNoCtaBarrierAt`) -/

/-- **Committed Negative Check 3a (delete `__syncthreads()` — prefix HB):**
in `k11MutantLaunch barrierNoCtaBarrierAt 2 w`, inactive lane `(1, 2)` completes
`postEmission 1 2` in 8 steps while rank 0 has never issued `preEmission 0`. -/
theorem noCtaBarrier_breaks_hb (w : CellWrites) :
    ¬ (∀ sched f,
      Run (k11MutantLaunch barrierNoCtaBarrierAt 2 w)
        ((k11MutantLaunch barrierNoCtaBarrierAt 2 w).initial (k11ZeroInit 2)) sched f →
      ∀ (r₁ r₂ : Fin 2) (t₂ : Fin 128) (p : Addr) (j : Nat),
        f.history[j]? = some (.issued (laneAgent r₂.val t₂.val) (postEmission r₂.val t₂.val)) →
        ∃ i, f.history[i]? = some (.issued (preAgent r₁.val) (preEmission r₁.val)) ∧
          HB (k11MutantLaunch barrierNoCtaBarrierAt 2 w) f.history p i j) := by
  intro hAll
  let t2 : Fin 128 := ⟨2, by omega⟩
  -- Step 1: preAgent 1 finishes
  obtain ⟨cs1, c1, r1, ok1, hpc1, _, hrec1, hhist1⟩ :=
    mutant_run_pre (mutantOk_initial barrierNoCtaBarrierAt w) (1 : Fin 2)
      (by simp [Launch.initial, k11MutantLaunch, preAgent, Stream.host])
  simp only [Fin.val_one] at hpc1 hrec1 hhist1
  -- Step 2: inactive lane (1, 2) enters cursor -> [] (0 cuts!)
  obtain ⟨cs2, c2, r2, ok2, _, hat2, _, _, hhist2⟩ :=
    mutant_lane_entry ok1 (1 : Fin 2) t2
      (by rw [hpc1, Function.update_of_ne (preAgent_ne_laneAgent _ _ _).symm]
          simp [Launch.initial, k11MutantLaunch, laneAgent, Stream.lane, t2])
      (by rw [hrec1]; simp)
      (barrierNoCtaBarrierAt_readFree 1)
      (gs := []) (fun s₀ => by simpa [noCtaGroups, t2] using noCtaCuts (1 : Fin 2) t2 s₀)
  -- Step 3: inactive lane (1, 2) emits postEmission 1 2 and finishes!
  obtain ⟨cs3, c3, r3, _, _, _, _, hhist3⟩ := mutant_lane_finish ok2 (1 : Fin 2) t2 hat2
  have rAll := run_trans r1 (run_trans r2 r3)
  have hAt : c3.history[c2.history.length + 1]? = some (.issued (laneAgent 1 2) (postEmission 1 2)) := by
    rw [hhist3, List.getElem?_append_right (by omega)]
    have : c2.history.length + 1 - c2.history.length = 1 := by omega
    rw [this]; rfl
  obtain ⟨i, hi, _⟩ := hAll _ c3 rAll (0 : Fin 2) (1 : Fin 2) t2 (flag 0 0) _ hAt
  have hmem := List.mem_of_getElem? hi
  rw [hhist3, hhist2, hhist1] at hmem
  simp [Launch.initial, preAgent, laneAgent, Stream.host, Stream.lane, t2] at hmem

/-- **Committed Negative Check 3b (delete `__syncthreads()` — complete-run `ImplementsAll`):**
there is a **complete** two-rank run of `k11MutantLaunch barrierNoCtaBarrierAt 2 w` where
inactive lane `(1, 2)` emits `postEmission 1 2` before rank 0 emits `preEmission 0`,
refuting `ImplementsAll ... (K11MutantPost ...)`. -/
theorem noCtaBarrier_breaks_implementsAll (w : CellWrites) :
    ¬ ImplementsAll (k11MutantLaunch barrierNoCtaBarrierAt 2 w) (k11ZeroInit 2)
        (K11MutantPost barrierNoCtaBarrierAt 2 w) := by
  intro ⟨_, hPost⟩
  let t0 : Fin 128 := ⟨0, by omega⟩
  let t1 : Fin 128 := ⟨1, by omega⟩
  let t2 : Fin 128 := ⟨2, by omega⟩
  let rank1Rest : List (Fin 128) := (List.finRange 128).filter (fun t => decide (t ≠ t2))
  have hndRest : rank1Rest.Nodup := (List.nodup_finRange 128).filter _
  have hmemRest : ∀ t : Fin 128, t ∈ rank1Rest ↔ t ≠ t2 := fun t => by
    simp [rank1Rest, List.mem_finRange]
  -- Phase A: preAgent 1 + inactive lane (1, 2) finishes -> postEmission 1 2 is emitted BEFORE preAgent 0!
  obtain ⟨cs1, c1, r1, ok1, hpc1, _, hrec1, hhist1⟩ :=
    mutant_run_pre (mutantOk_initial barrierNoCtaBarrierAt w) (1 : Fin 2)
      (by simp [Launch.initial, k11MutantLaunch, preAgent, Stream.host])
  simp only [Fin.val_one] at hpc1 hrec1 hhist1
  obtain ⟨cs2, c2, r2, ok2, hpc2, hat2, _, hrec2, hhist2⟩ :=
    mutant_lane_entry ok1 (1 : Fin 2) t2
      (by rw [hpc1, Function.update_of_ne (preAgent_ne_laneAgent _ _ _).symm]
          simp [Launch.initial, k11MutantLaunch, laneAgent, Stream.lane, t2])
      (by rw [hrec1]; simp)
      (barrierNoCtaBarrierAt_readFree 1)
      (gs := []) (fun s₀ => by simpa [noCtaGroups, t2] using noCtaCuts (1 : Fin 2) t2 s₀)
  obtain ⟨cs3, c3, r3, ok3, hpc3, _, hrec3, hhist3⟩ := mutant_lane_finish ok2 (1 : Fin 2) t2 hat2
  simp only [Fin.val_one, t2] at hpc2 hpc3 hrec2 hrec3 hhist2 hhist3
  -- Phase B: preAgent 0 + all remaining 255 lanes finish!
  obtain ⟨cs4, c4, r4, ok4, hpc4, _, hrec4, _⟩ :=
    mutant_run_pre ok3 (0 : Fin 2)
      (by rw [hpc3, Function.update_of_ne (preAgent_ne_laneAgent _ _ _),
              hpc2, Function.update_of_ne (preAgent_ne_laneAgent _ _ _),
              hpc1, Function.update_of_ne (fun h => by have := preAgent_inj h; simp at this)]
          simp [Launch.initial, k11MutantLaunch, preAgent, Stream.host])
  simp only [Fin.val_zero] at hpc4 hrec4
  have hstr0 : 1 ≤ k11Recorded (Stream.streamCounter 0 Bool.false) c4.history := by
    rw [hrec4]; simp
  have hstr1 : 1 ≤ k11Recorded (Stream.streamCounter 1 Bool.false) c4.history := by
    rw [hrec4, if_neg (by simp [Stream.streamCounter, Stream.mark]),
      hrec3, if_neg (by simp [Stream.streamCounter, Stream.mark]),
      hrec2, hrec1]; simp
  have hfl4 : ∀ r t : Fin 2, k11Recorded (.word (flag r.val t.val)) c4.history = 0 := fun r t => by
    rw [hrec4, if_neg (by simp [Stream.streamCounter, Stream.mark, flag]),
      hrec3, if_neg (by simp [Stream.streamCounter, Stream.mark, flag]),
      hrec2, hrec1, if_neg (by simp [Stream.streamCounter, Stream.mark, flag])]; rfl
  -- All 128 lanes of rank 0 + 127 remaining lanes of rank 1 enter
  obtain ⟨cs5, c5, r5, ok5, hat5_0, hother5, _, hrec5, _⟩ :=
    mutant_rank_entries (0 : Fin 2) (barrierNoCtaBarrierAt_readFree 0) (fun t => noCtaGroups 0 t.val)
      (fun t => noCtaCuts 0 t) (List.finRange 128) (List.nodup_finRange 128) ok4 hstr0
      (fun t _ => by
        rw [hpc4, Function.update_of_ne (preAgent_ne_laneAgent _ _ _).symm,
            hpc3, Function.update_of_ne (fun h => by have := (laneAgent_inj h).1; simp at this),
            hpc2, Function.update_of_ne (fun h => by have := (laneAgent_inj h).1; simp at this),
            hpc1, Function.update_of_ne (preAgent_ne_laneAgent _ _ _).symm]
        simp [Launch.initial, k11MutantLaunch, laneAgent, Stream.lane, t.isLt])
  obtain ⟨cs6, c6, r6, ok6, hat6_1, hother6, hpres6, hrec6, _⟩ :=
    mutant_rank_entries (1 : Fin 2) (barrierNoCtaBarrierAt_readFree 1) (fun t => noCtaGroups 1 t.val)
      (fun t => noCtaCuts 1 t) rank1Rest hndRest ok5 (by rw [hrec5]; exact hstr1)
      (fun t ht => by
        have hne2 : laneAgent (1 : Fin 2).val t.val ≠ laneAgent 1 2 := fun h =>
          (hmemRest t).mp ht (Fin.ext (laneAgent_inj h).2)
        rw [hother5 _ (fun u _ h => by have := (laneAgent_inj h).1; simp at this),
            hpc4, Function.update_of_ne (preAgent_ne_laneAgent _ _ _).symm,
            hpc3, Function.update_of_ne hne2, hpc2, Function.update_of_ne hne2,
            hpc1, Function.update_of_ne (preAgent_ne_laneAgent _ _ _).symm]
        simp [Launch.initial, k11MutantLaunch, laneAgent, Stream.lane, t.isLt])
  have hat6_0 : ∀ t : Fin 128, LaneAt (0 : Fin 2) t c6 (noCtaGroups 0 t.val) := fun t =>
    hpres6 0 t _ (fun u _ h => by have := (laneAgent_inj h).1; simp at this) (hat5_0 t (List.mem_finRange t))
  -- 4 active lanes run (w0, [s1]) then (w1, [s0])
  obtain ⟨cs7a, c7a, r7a, ok7a, ⟨_, hpc7a⟩, hat7a_00, hpres7a, hrec7a, _⟩ :=
    mutant_lane_cas (fp := 0) (fq := 0) (exp := 0) (nv := 1) ok6 0 t0
      (by simpa [noCtaGroups, t0] using hat6_0 t0) (by rw [hrec6, hrec5]; exact hfl4 0 0)
  obtain ⟨cs7b, c7b, r7b, ok7b, ⟨_, hpc7b⟩, hat7b_01, hpres7b, hrec7b, _⟩ :=
    mutant_lane_cas (fp := 1) (fq := 0) (exp := 0) (nv := 1) ok7a 0 t1
      (hpres7a 0 t1 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this)
        (by simpa [noCtaGroups, t1] using hat6_0 t1))
      (by rw [hrec7a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this), hrec6, hrec5]; exact hfl4 1 0)
  have ht0Rest : t0 ∈ rank1Rest := (hmemRest t0).mpr (by intro h; have := congrArg Fin.val h; simp [t0, t2] at this)
  have ht1Rest : t1 ∈ rank1Rest := (hmemRest t1).mpr (by intro h; have := congrArg Fin.val h; simp [t1, t2] at this)
  obtain ⟨cs7c, c7c, r7c, ok7c, ⟨_, hpc7c⟩, hat7c_10, hpres7c, hrec7c, _⟩ :=
    mutant_lane_cas (fp := 0) (fq := 1) (exp := 0) (nv := 1) ok7b 1 t0
      (hpres7b 1 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
        (hpres7a 1 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (by simpa [noCtaGroups, t0] using hat6_1 t0 ht0Rest)))
      (by rw [hrec7b, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this),
        hrec7a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this), hrec6, hrec5]; exact hfl4 0 1)
  obtain ⟨cs7d, c7d, r7d, ok7d, ⟨_, hpc7d⟩, hat7d_11, hpres7d, hrec7d, _⟩ :=
    mutant_lane_cas (fp := 1) (fq := 1) (exp := 0) (nv := 1) ok7c 1 t1
      (hpres7c 1 t1 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this)
        (hpres7b 1 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres7a 1 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
            (by simpa [noCtaGroups, t1] using hat6_1 t1 ht1Rest))))
      (by rw [hrec7c, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this),
        hrec7b, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this),
        hrec7a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this), hrec6, hrec5]; exact hfl4 1 1)
  have hfl7 : ∀ r t : Fin 2, k11Recorded (.word (flag r.val t.val)) c7d.history = 1 := by
    intro r t; fin_cases r <;> fin_cases t
    · rw [hrec7d, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this),
        hrec7c, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this),
        hrec7b, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this), hrec7a]; rfl
    · rw [hrec7d, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this), hrec7c]; rfl
    · rw [hrec7d, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this),
        hrec7c, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this), hrec7b]; rfl
    · rw [hrec7d]; rfl
  obtain ⟨cs8a, c8a, r8a, ok8a, ⟨_, hpc8a⟩, hat8a_00, hpres8a, hrec8a, _⟩ :=
    mutant_lane_cas (fp := 0) (fq := 0) (exp := 1) (nv := 0) ok7d 0 t0
      (hpres7d 0 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
        (hpres7c 0 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres7b 0 t0 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this) hat7a_00)))
      (hfl7 0 0)
  obtain ⟨cs8b, c8b, r8b, ok8b, ⟨_, hpc8b⟩, hat8b_01, hpres8b, hrec8b, _⟩ :=
    mutant_lane_cas (fp := 0) (fq := 1) (exp := 1) (nv := 0) ok8a 0 t1
      (hpres8a 0 t1 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this)
        (hpres7d 0 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres7c 0 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this) hat7b_01)))
      (by rw [hrec8a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this)]; exact hfl7 0 1)
  obtain ⟨cs8c, c8c, r8c, ok8c, ⟨_, hpc8c⟩, hat8c_10, hpres8c, hrec8c, _⟩ :=
    mutant_lane_cas (fp := 1) (fq := 0) (exp := 1) (nv := 0) ok8b 1 t0
      (hpres8b 1 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
        (hpres8a 1 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres7d 1 t0 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this) hat7c_10)))
      (by rw [hrec8b, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this),
        hrec8a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this)]; exact hfl7 1 0)
  obtain ⟨cs8d, c8d, r8d, ok8d, ⟨_, hpc8d⟩, hat8d_11, hpres8d, _, _⟩ :=
    mutant_lane_cas (fp := 1) (fq := 1) (exp := 1) (nv := 0) ok8c 1 t1
      (hpres8c 1 t1 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this)
        (hpres8b 1 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres8a 1 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this) hat7d_11)))
      (by rw [hrec8c, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).2; simp at this),
        hrec8b, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this),
        hrec8a, if_neg (by intro h; have := (flag_inj' (Counter.word.inj h)).1; simp at this)]; exact hfl7 1 1)
  -- All 128 lanes of rank 0 + 127 remaining lanes of rank 1 are at `LaneAt []` -> finish!
  have hat8_0 : ∀ t ∈ List.finRange 128, LaneAt (0 : Fin 2) t c8d [] := fun t _ => by
    by_cases h0 : t = t0
    · subst h0
      exact hpres8d 0 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
        (hpres8c 0 t0 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres8b 0 t0 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this) hat8a_00))
    · by_cases h1 : t = t1
      · subst h1
        exact hpres8d 0 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this)
          (hpres8c 0 t1 _ (fun h => by have := (laneAgent_inj h).1; simp at this) hat8b_01)
      · have htge : ¬ t.val < 2 := by
          intro hlt; have : t.val = 0 ∨ t.val = 1 := by omega
          rcases this with hv | hv; exact h0 (Fin.ext hv); exact h1 (Fin.ext hv)
        have hne0 : laneAgent 0 t.val ≠ laneAgent 0 0 := fun h => h0 (Fin.ext (laneAgent_inj h).2)
        have hne1 : laneAgent 0 t.val ≠ laneAgent 0 1 := fun h => h1 (Fin.ext (laneAgent_inj h).2)
        have hne10 : laneAgent 0 t.val ≠ laneAgent 1 0 := fun h => by have := (laneAgent_inj h).1; simp at this
        have hne11 : laneAgent 0 t.val ≠ laneAgent 1 1 := fun h => by have := (laneAgent_inj h).1; simp at this
        exact hpres8d 0 t _ hne11 (hpres8c 0 t _ hne10 (hpres8b 0 t _ hne1 (hpres8a 0 t _ hne0
          (hpres7d 0 t _ hne11 (hpres7c 0 t _ hne10 (hpres7b 0 t _ hne1 (hpres7a 0 t _ hne0
            (by simpa [noCtaGroups, htge] using hat6_0 t))))))))
  have hat8_1 : ∀ t ∈ rank1Rest, LaneAt (1 : Fin 2) t c8d [] := fun t ht => by
    by_cases h0 : t = t0
    · subst h0; exact hpres8d 1 t0 _ (fun h => by have := (laneAgent_inj h).2; simp [t0, t1] at this) hat8c_10
    · by_cases h1 : t = t1
      · subst h1; exact hat8d_11
      · have htge : ¬ t.val < 2 := by
          intro hlt; have : t.val = 0 ∨ t.val = 1 := by omega
          rcases this with hv | hv; exact h0 (Fin.ext hv); exact h1 (Fin.ext hv)
        have hne0 : laneAgent 1 t.val ≠ laneAgent 1 0 := fun h => h0 (Fin.ext (laneAgent_inj h).2)
        have hne1 : laneAgent 1 t.val ≠ laneAgent 1 1 := fun h => h1 (Fin.ext (laneAgent_inj h).2)
        have hne00 : laneAgent 1 t.val ≠ laneAgent 0 0 := fun h => by have := (laneAgent_inj h).1; simp at this
        have hne01 : laneAgent 1 t.val ≠ laneAgent 0 1 := fun h => by have := (laneAgent_inj h).1; simp at this
        exact hpres8d 1 t _ hne1 (hpres8c 1 t _ hne0 (hpres8b 1 t _ hne01 (hpres8a 1 t _ hne00
          (hpres7d 1 t _ hne1 (hpres7c 1 t _ hne0 (hpres7b 1 t _ hne01 (hpres7a 1 t _ hne00
            (by simpa [noCtaGroups, htge] using hat6_1 t ht))))))))
  obtain ⟨cs9a, c9a, r9a, ok9a, hnone9a_0, hother9a, hpres9a, _, _, _, _, _⟩ :=
    mutant_rank_finish (0 : Fin 2) (List.finRange 128) (List.nodup_finRange 128) ok8d hat8_0
  obtain ⟨cs9b, c9b, r9b, ok9b, hnone9b_1, hother9b, _, _, _, _, _, _⟩ :=
    mutant_rank_finish (1 : Fin 2) rank1Rest hndRest ok9a
      (fun t ht => hpres9a 1 t [] (fun u _ h => by have := (laneAgent_inj h).1; simp at this) (hat8_1 t ht))
  have rPhaseB := run_trans r4 (run_trans r5 (run_trans r6
    (run_trans r7a (run_trans r7b (run_trans r7c (run_trans r7d
      (run_trans r8a (run_trans r8b (run_trans r8c (run_trans r8d
        (run_trans r9a r9b)))))))))))
  have rAll := run_trans (run_trans r1 (run_trans r2 r3)) rPhaseB
  have hotherFrom4 : ∀ a, (∀ t : Fin 128, a ≠ laneAgent 0 t.val) →
      (∀ t ∈ rank1Rest, a ≠ laneAgent 1 t.val) → c9b.pc a = c4.pc a := by
    intro a hal0 hal1
    simp only [Fin.val_zero, Fin.val_one] at hpc8d hpc8c hpc8b hpc8a hpc7d hpc7c hpc7b hpc7a
    rw [hother9b a hal1, hother9a a (fun t _ => hal0 t),
      hpc8d, Function.update_of_ne (hal1 t1 ht1Rest), hpc8c, Function.update_of_ne (hal1 t0 ht0Rest),
      hpc8b, Function.update_of_ne (hal0 t1), hpc8a, Function.update_of_ne (hal0 t0),
      hpc7d, Function.update_of_ne (hal1 t1 ht1Rest), hpc7c, Function.update_of_ne (hal1 t0 ht0Rest),
      hpc7b, Function.update_of_ne (hal0 t1), hpc7a, Function.update_of_ne (hal0 t0),
      hother6 a hal1, hother5 a (fun t _ => hal0 t)]
  have hcomp : Complete c9b := mutant_complete ok9b.pending
    (fun r => by
      rw [hotherFrom4 _ (fun t => preAgent_ne_laneAgent r.val 0 t.val) (fun t _ => preAgent_ne_laneAgent r.val 1 t.val)]
      fin_cases r
      · rw [hpc4]; simp
      · rw [hpc4, Function.update_of_ne (fun h => by have := preAgent_inj h; simp at this),
            hpc3, Function.update_of_ne (preAgent_ne_laneAgent _ _ _),
            hpc2, Function.update_of_ne (preAgent_ne_laneAgent _ _ _), hpc1]; simp)
    (fun r t => by
      fin_cases r
      · rw [hother9b _ (fun u _ h => by have := (laneAgent_inj h).1; simp at this)]
        exact hnone9a_0 t (List.mem_finRange t)
      · by_cases ht2 : t = t2
        · subst ht2
          rw [hotherFrom4 _ (fun u h => by have := (laneAgent_inj h).1; simp at this)
              (fun u hu h => (hmemRest u).mp hu (Fin.ext (laneAgent_inj h).2.symm)),
              hpc4, Function.update_of_ne (preAgent_ne_laneAgent _ _ _).symm, hpc3]; simp [t2]
        · exact hnone9b_1 t ((hmemRest t).mpr ht2))
    (fun a hap hal => by
      have hap0 : a ≠ preAgent 0 := hap 0
      have hap1 : a ≠ preAgent 1 := hap 1
      have hal12 : a ≠ laneAgent 1 2 := hal 1 t2
      rw [hotherFrom4 a (fun t => hal 0 t) (fun t _ => hal 1 t),
          hpc4, Function.update_of_ne hap0,
          hpc3, Function.update_of_ne hal12,
          hpc2, Function.update_of_ne hal12,
          hpc1, Function.update_of_ne hap1])
  obtain ⟨_, hhbAll⟩ := hPost _ c9b rAll hcomp
  obtain ⟨i, j', hi, hj', hhb⟩ := hhbAll (0 : Fin 2) (1 : Fin 2) t2 (flag 0 0)
  -- `c3.history` has NO `preEmission 0` (so `c3.history.length ≤ i`),
  -- and `laneAgent 1 2` is ALREADY `none` at `c3`, so `rPhaseB` never emits for `laneAgent 1 2` (so `j' < c3.history.length`)!
  obtain ⟨suf, hsuf, hnoPost12⟩ := run_no_issued_of_pc_none (target := laneAgent 1 2) rPhaseB
    (by simp [hpc3])
  have hi_ge : c3.history.length ≤ i := by
    by_contra hlt
    have h1 : c3.history[i]? = some (.issued (preAgent 0) (preEmission 0)) := by
      rw [hsuf, List.getElem?_append_left (by omega)] at hi; exact hi
    have hmem := List.mem_of_getElem? h1
    rw [hhist3, hhist2, hhist1] at hmem
    simp [Launch.initial, preAgent, laneAgent, Stream.host, Stream.lane] at hmem
  have hj'_lt : j' < c3.history.length := by
    by_contra hge
    have hmem : Occurrence.issued (laneAgent 1 2) (postEmission 1 2) ∈ suf := by
      rw [hsuf, List.getElem?_append_right (by omega)] at hj'
      exact List.mem_of_getElem? hj'
    exact hnoPost12 _ hmem _ rfl
  have hlt := HB.lt hhb
  omega

#axiomsClean k11_twoRank_correct
#axiomsClean k11_twoRank_inactive_hb
#axiomsClean k11_general_correct
#axiomsClean noAcquire_breaks_hb
#axiomsClean noAcquire_breaks_implementsAll
#axiomsClean noReset_breaks_flags_zero
#axiomsClean noReset_breaks_implementsAll
#axiomsClean noCtaBarrier_breaks_hb
#axiomsClean noCtaBarrier_breaks_implementsAll

end VeriTile.Tests.K11BarrierSpec
