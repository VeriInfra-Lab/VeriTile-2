import bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue
import bench.dist.moe.all_to_all_single_2d.Proofs.GridDrain

/-! #1472. Extend any reachable prefix through all sends and deliveries.
The physical issuer count is read back through Machine.count?. This cut
does not imply that the copy or either rendezvous has finished. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent)
open private accounting Accounting.history count_eq from bench.dist.moe.all_to_all_single_2d.Proofs.GridDelivery
open private lengths from bench.dist.moe.all_to_all_single_2d.Proofs.GridDeliveryCover

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

private theorem chain {P} {l : Launch P} {a b c : Config P} {xs ys}
    (one : Run l a xs b) (two : Run l b ys c) : Run l a (xs ++ ys) c := by
  induction one with
  | nil => exact two
  | cons h _ ih => exact .cons h (ih two)

/-- Read the counter of a physical issuer. Repeated equal transfers
contribute separately. -/
theorem counter_exact
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (a : Agent) :
    f.count? (launch p sms w).initialCount (.delivered a) =
      some (deliveries a f.history).length := by
  change some (Counter.value (fun _ => 0) _ _) = _
  rw [lengths, ← count_eq a f.history (Accounting.history (accounting run))]
  rfl

/-- All physical sends have ended and the two proxies' per-issuer
delivery thresholds have been reached. The proxies need not have run. -/
def Sent (p : Params) (sms : Nat) (w : CellWrites) (f : Config PC) : Prop :=
  f.pending = [] ∧
    ∀ s pid : Fin p.W,
      let a := sendAgent s pid
      f.pc a = none ∧
      agentEvents a f.history = (planned p s sms pid).map Event.initiate ∧
      List.Perm (deliveries a f.history) (planned p s sms pid) ∧
      f.count? (launch p sms w).initialCount (.delivered a) =
        some (targets p.W sms pid).length

/-- The suffix first advances senders, then delivers exactly the
outstanding transfers. No scheduling or completion premise. -/
theorem send_and_drain (cap : p.FitsCapacity)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) :
    ∃ suffix g, Run (launch p sms w) f suffix g ∧ Sent p sms w g := by
  obtain ⟨xs,t,issue,allSent⟩ := issue_all run
  obtain ⟨ys,g,drain,empty,pc,hist,_,_⟩ := drain_pending cap (chain run issue)
  have done := chain issue drain
  have reached := chain run done
  refine ⟨xs ++ ys, g, done, empty, ?_⟩
  intro s pid
  have seq := (allSent s pid).2
  rw [← hist] at seq
  have perm := deliveries_of_issued reached s pid seq empty
  refine ⟨by rw [pc]; exact (allSent s pid).1, seq, perm, ?_⟩
  rw [counter_exact reached, perm.length_eq]
  simp [planned]

/-- Every logical route has a physical issuer and a delivery in the
extended history, including when several targets have empty payloads. -/
theorem Sent.route (sent : Sent p sms w f) (pos : 0 < sms) (s d : Fin p.W) :
    ∃ pid : Fin p.W, pid.val < sms ∧ pid.val = d.val % sms ∧ ∃ i start : Nat, f.history[i]? =
      some (.delivered (sendAgent s pid) (transfer p s pid d) start) := by
  let pid : Fin p.W := ⟨d.val % sms, lt_of_le_of_lt (Nat.mod_le _ _) d.isLt⟩
  have target : d ∈ targets p.W sms pid := by simp [pid, targets]
  have covered := (sent.2 s pid).2.2.1
  have hit := covered.mem_iff.mpr (List.mem_map_of_mem (f := transfer p s pid) target)
  obtain ⟨o, mem, get⟩ := List.mem_filterMap.mp hit
  obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp mem
  refine ⟨pid, Nat.mod_lt _ pos, rfl, i, ?_⟩
  cases o with
  | delivered a t start =>
    simp only at get
    split at get
    · rename_i he
      cases Option.some.inj get
      exact ⟨start, by rw [← he] at *; exact hi⟩
    · contradiction
  | _ => contradiction

#axiomsClean Sent.route
/--
info: Trust assumptions used by Sent.route:
  none
-/
#guard_msgs in
#print_trust_assumptions Sent.route

#axiomsClean chain
/--
info: Trust assumptions used by chain:
  none
-/
#guard_msgs in
#print_trust_assumptions chain

#axiomsClean counter_exact
/--
info: Trust assumptions used by counter_exact:
  none
-/
#guard_msgs in
#print_trust_assumptions counter_exact

#axiomsClean send_and_drain
/--
info: Trust assumptions used by send_and_drain:
  none
-/
#guard_msgs in
#print_trust_assumptions send_and_drain

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
