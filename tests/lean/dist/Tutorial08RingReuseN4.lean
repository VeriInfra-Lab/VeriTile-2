import bench.dist.tutorials.T08.Proofs.RingReuseN
import tests.lean.dist.FetchAddObservation

namespace VeriTile.Tests.T08RingReuseN4
open VeriTile.Dist
open VeriTile.Bench.T08.RingReuse (proxy arrival depart)
open VeriTile.Bench.T08.RingReuseN

/-- Single-node, four-PE instance (GPU batch `t08-path-001` primary target, #1184).
Each PE's second-call entry covers its own earlier same-stream reset (`RS:106`),
stage-0 CE copy (`RS:277`) and driver SET (`RS:280`), and intermediate stages 1
and 2 (`RS:279.stage1/2`, `RS:280.stage1/2`). Moving `RS:106` to an unjoined
stream drops it from coverage. The plan emits no device delivery waits (under
the supplied empty `Issued` map), and the two plans are `[arrival, depart 4]`
then `[arrival, depart 8]`. -/
theorem four_pe_plan (r : Nat) :
    action r "RS:106" 1 ∈ (callN 4 r Bool.true).covered ∧
    action r "RS:280" 1 ∈ (callN 4 r Bool.true).covered ∧
    action r "RS:277" 1 ∈ (callN 4 r Bool.true).covered ∧
    action r "RS:279.stage1" 1 ∈ (callN 4 r Bool.true).covered ∧
    action r "RS:280.stage1" 1 ∈ (callN 4 r Bool.true).covered ∧
    action r "RS:279.stage2" 1 ∈ (callN 4 r Bool.true).covered ∧
    action r "RS:280.stage2" 1 ∈ (callN 4 r Bool.true).covered ∧
    action r "RS:106" 1 ∉ (callN 4 r Bool.true 1).covered ∧
    (teamN 4 Bool.true).flatMap (·.waits (fun _ => [])) = [] ∧
    planN 4 r Bool.false = [arrival, depart 4] ∧
    planN 4 r Bool.true = [arrival, depart 8] := by
  have h := reuse_planN 4 r (by decide)
  have hs1 := h.2.2.2.1 1 (by decide) (by decide)
  have hs2 := h.2.2.2.1 2 (by decide) (by decide)
  exact ⟨h.1, h.2.1, h.2.2.1, hs1.1, hs1.2, hs2.1, hs2.2,
         h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2⟩

/-- Single-node, four-PE instance with a physical writer (`FetchAddObservation.putCellWrites`).
All four proxies complete round 1 at GE4. In round 2, after three of the four PEs
(PE1, PE2, PE3) arrive, the counter is 7 and **no** proxy can fire GE8. Once PE0
arrives, the counter reaches 8 and all four proxies fire GE8 and finish with `s` preserved. -/
theorem four_pe_two_calls (s : DistState) :
    ∃ mid final,
      Run (launchN 4 FetchAddObservation.putCellWrites)
        ((launchN 4 FetchAddObservation.putCellWrites).initial s)
        (prefixScheduleN 4 3) mid ∧
      mid.count? (launchN 4 FetchAddObservation.putCellWrites).initialCount (.rendezvous 1) = some 7 ∧
      (∀ r, ¬ ∃ m p v, Fire (launchN 4 FetchAddObservation.putCellWrites) mid.toMachine
        ⟨proxy r, depart 8, .noValue⟩ m p v) ∧
      Run (launchN 4 FetchAddObservation.putCellWrites) mid (suffixScheduleN 4 3) final ∧
      final.trace =
        [(proxy 0, arrival), (proxy 1, arrival), (proxy 2, arrival), (proxy 3, arrival),
         (proxy 0, depart 4), (proxy 1, depart 4), (proxy 2, depart 4), (proxy 3, depart 4),
         (proxy 1, arrival), (proxy 2, arrival), (proxy 3, arrival), (proxy 0, arrival),
         (proxy 0, depart 8), (proxy 1, depart 8), (proxy 2, depart 8), (proxy 3, depart 8)] ∧
      final.mem = s := by
  obtain ⟨mid, final, hpre, hcnt, hblk, hsuf, htr, hmem, _⟩ :=
    roundsN 4 3 (by decide) (by decide) FetchAddObservation.putCellWrites s
  refine ⟨mid, final, hpre, hcnt, hblk, hsuf, ?_, hmem⟩
  simpa [expectedN] using htr

/-- Negative mutation check for `N = 4`: if PE0 drops its second `RS:828` barrier call,
then across **every** schedule and **every** reachable state, the rendezvous count stays
strictly below 8 and no proxy can ever fire `depart 8`. -/
theorem four_pe_omit_pe0_blocks_round2 (s : DistState) (sched : Schedule) (t : Config Nat)
    (hrun : Run (launchNOmitSecondArrival 4 FetchAddObservation.putCellWrites)
      ((launchNOmitSecondArrival 4 FetchAddObservation.putCellWrites).initial s) sched t) :
    Counter.value (launchNOmitSecondArrival 4 FetchAddObservation.putCellWrites).initialCount
      t.trace (.rendezvous 1) < 8 ∧
    ∀ r, ¬ ∃ m p v, Fire (launchNOmitSecondArrival 4 FetchAddObservation.putCellWrites) t.toMachine
      ⟨proxy r, depart 8, .noValue⟩ m p v :=
  omitSecondArrival_blocks_round2 4 (by decide) FetchAddObservation.putCellWrites s sched t hrun

/-- Negative check: a 3-PE team cannot satisfy the 4-PE round-2 barrier plan (`depart 8`). -/
theorem three_pe_plan_ne_four_pe (r : Nat) :
    planN 3 r Bool.true ≠ [arrival, depart 8] := by
  have h := (reuse_planN 3 r (by decide)).2.2.2.2.2.2.2
  rw [h]
  decide

#axiomsClean four_pe_plan
#axiomsClean four_pe_two_calls
#axiomsClean four_pe_omit_pe0_blocks_round2
#axiomsClean three_pe_plan_ne_four_pe
#print_trust_assumptions four_pe_two_calls
#print_trust_assumptions four_pe_omit_pe0_blocks_round2
end VeriTile.Tests.T08RingReuseN4
