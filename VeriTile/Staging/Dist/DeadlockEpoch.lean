import VeriTile.Staging.Dist.DeadlockSpec
import VeriTile.Staging.Dist.Protocol.RingQueue
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #1786 and #276. A finite continuation for the list-program ring.
This proof is in the event model. It does not assert scheduling fairness
or termination of a device polling loop. -/

namespace VeriTile.Dist.Protocol.RingQueue

/-- The two participants can finish from every reachable prefix, even
when the same parity bit is used again after two epochs. -/
theorem continues (q : RingQueue) (env : Launch Q) (s : DistState)
    (acc : q.AccessibleIn env.symm) (init : q.Initialized s)
    (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit) :
    CanCompleteFromEveryPrefix (launch env q.body) s := by
  intro cs f run
  obtain ⟨p, c, last, inv⟩ := Proof.run_at (Proof.init_at q env s init) reuse bits run
  exact Proof.completes_from acc reuse bits _ f p c last (Nat.lt_succ_self _) inv

/-- The extension can be empty only if all cursors are already absent. -/
theorem never_stuck (q : RingQueue) (env : Launch Q) (s : DistState)
    (acc : q.AccessibleIn env.symm) (init : q.Initialized s)
    (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit)
    {cs f} (run : Run (launch env q.body) ((launch env q.body).initial s) cs f) :
    ¬ Stuck (launch env q.body) f := by
  rintro ⟨⟨a, live⟩, blocked⟩
  obtain ⟨_, _, suffix, done⟩ := q.continues env s acc init reuse bits _ _ run
  cases suffix with
  | nil => exact live (done.1 a)
  | cons first _ => exact blocked _ _ first

/-- A realization can start at its actual program counters. Project the
prefix to the body, extend that state, and lift just the new suffix. -/
theorem realized_continues (q : RingQueue) (l : Launch P) (s : DistState)
    (code : Realizes l q.body) (acc : q.AccessibleIn l.symm) (init : q.Initialized s)
    (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit) :
    CanCompleteFromEveryPrefix l s := by
  intro cs f run
  obtain ⟨encode, spec⟩ := code
  obtain ⟨rel, valid⟩ := Transfer.initial (encode := encode) spec s
  obtain ⟨c, prefixRun, rf, vc⟩ := Transfer.run_back spec rel valid run
  obtain ⟨rest, g, suffix, done⟩ := q.continues l s acc init reuse bits cs c prefixRun
  obtain ⟨out, lifted, pair⟩ := Transfer.run_fwd spec rf vc suffix
  exact ⟨rest, out, lifted, (Transfer.complete_iff pair).mpr done⟩

#axiomsClean realized_continues
#print_trust_assumptions realized_continues
#axiomsClean continues
#print_trust_assumptions continues
#axiomsClean never_stuck
#print_trust_assumptions never_stuck

end VeriTile.Dist.Protocol.RingQueue

/--
info: Trust assumptions used by VeriTile.Dist.Protocol.RingQueue.realized_continues:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Protocol.RingQueue.realized_continues

/--
info: Trust assumptions used by VeriTile.Dist.Protocol.RingQueue.continues:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Protocol.RingQueue.continues

/--
info: Trust assumptions used by VeriTile.Dist.Protocol.RingQueue.never_stuck:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.Protocol.RingQueue.never_stuck
