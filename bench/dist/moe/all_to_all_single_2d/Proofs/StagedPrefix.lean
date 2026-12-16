import bench.dist.moe.all_to_all_single_2d.Proofs.Staging

/-! #1472, fixed D1:177 and D1:180. Insert the local staging operation and
the B3(b) markers in the same history as the sender. The marker is private
to the rank. This gives no ordering between different ranks. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (copyAgent sendAgent)
open Staging (book handoff)

/-- On the D1 grid, the copy role does not otherwise use `.done` and
the sender does not otherwise use `.copyAcquire`. Preserve inactive CTAs
and the grid's barrier plans, reach and rosters. -/
noncomputable def prepend (p : Params) (base : Launch PC) : Launch PC :=
  { base with
    start := fun a => (base.start a).map fun pc =>
      match roleOf p.W a with
      | some (.copy _) => .done
      | some (.send ..) => .copyAcquire
      | _ => pc
    program := fun a =>
      { segment := fun pc =>
          match roleOf p.W a, pc with
          | some (.copy r), .done => p.stageSendSeg r "input_tensor"
          | _, _ => (base.program a).segment pc
        next := fun pc σ =>
          match roleOf p.W a, pc with
          | some (.copy r), .done =>
            .emitGroup ⟨a, (book r).release, .noValue⟩ [] (fun _ => .copyAcquire)
          | some (.send s _), .copyAcquire =>
            .emitGroup ⟨a, (book s).acquire, .noValue⟩ [] (fun _ => (base.start a).getD .done)
          | _, _ => (base.program a).next pc σ } }

/-- The five cuts on one path from a rank's input staging through
one sender to an NBI completion. The delivery cites the initiation ticket. -/
structure Cuts (p : Params) (s : Fin p.W) (pid : Nat) (t : Transfer)
    (h : History) (stage rel acq issue delivery : Nat) : Prop where
  staged : h[stage]? = some (.segment (copyAgent s)
    (p.stageSendReads s "input_tensor") (p.stageSendWrites s))
  released : h[rel]? = some (.issued (copyAgent s) ⟨copyAgent s, (book s).release, .noValue⟩)
  waited : h[acq]? = some (.issued (sendAgent s pid) ⟨sendAgent s pid, (book s).acquire, .noValue⟩)
  initiated : h[issue]? = some (.issued (sendAgent s pid) ⟨sendAgent s pid, .initiate t, .noValue⟩)
  delivered : h[delivery]? = some (.delivered (sendAgent s pid) t issue)
  sequence : stage < rel ∧ rel < acq ∧ acq < issue ∧ issue < delivery
  additive : ∀ x ∈ h.take acq, x.onlyAddsTo (.word (book s).word)

/-- The local B3(b) handoff orders staging before the NBI delivery at
the send-buffer cell. The matching plan, successful wait and delivery
belong to the given run. No claim is made about the peer's later reads. -/
theorem ordered_put {p : Params} {base : Launch PC} {m cs f}
    (run : Run (prepend p base) ((prepend p base).initial m) cs f)
    {s : Fin p.W} {pid : Nat} {t : Transfer} {stage rel acq issue delivery : Nat}
    (cuts : Cuts p s pid t f.history stage rel acq issue delivery)
    (fresh : (m.cell (book s).word).readAs .nat = some 0)
    (order : Assumption.same_rank_current_stream_order (handoff s pid))
    (q : Addr) : HB (prepend p base) f.history q stage delivery := by
  obtain ⟨sr, ra, ai, idel⟩ := cuts.sequence
  let g : CurrentStreamOrder.GuardedHistory (prepend p base) (handoff s pid) (book s)
      ((book s).plan (handoff s pid)) f acq :=
    { source := Staging.marker_plan s pid order
      initial := m
      schedule := cs
      run := run
      initialZero := fresh
      completionAt := fun _ => stage
      releaseAt := fun _ => rel
      beforeRelease := fun _ _ => sr
      atCompletion := by
        intro e he
        simp [CurrentStreamOrder.Bookkeeping.plan, book] at he
        subst e
        exact ⟨_, cuts.staged, rfl⟩
      beforeWait := fun _ _ => ra
      atRelease := by
        intro e he
        simp [CurrentStreamOrder.Bookkeeping.plan, book] at he
        subst e
        exact cuts.released
      atWait := cuts.waited }
  have start : HB (prepend p base) f.history q stage acq :=
    CurrentStreamOrder.sourceCompletion _ _ _ g cuts.additive q (copyAgent s)
      (List.mem_singleton_self _)
  have put : HB (prepend p base) f.history q acq issue :=
    .single ⟨_, _, cuts.waited, cuts.initiated, ai, Or.inl ⟨_, rfl, rfl⟩⟩
  exact (start.trans put).trans (.single ⟨_, _, cuts.initiated, cuts.delivered, idel,
    Or.inr (Or.inr (Or.inl ⟨_, _, rfl, rfl⟩))⟩)

#axiomsClean ordered_put
/--
info: Trust assumptions used by ordered_put:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions ordered_put

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
