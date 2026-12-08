import bench.dist.tutorials.T03.Proofs.AllSchedules
import tests.lean.dist.Tutorial03HostRounds

namespace VeriTile.Tests.T03AllCalls
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T03 HostRounds
open private fixture writer reference alternate from tests.lean.dist.Tutorial03HostRounds

/-- The benchmark tests the reference only on EQ11. The fifteen timing
calls increment to EQ26. A reused flag is two behind the newly required EQ. -/
theorem thresholds : hostCalls.map Call.count = List.range' 11 16 ∧
    (hostCalls.take 15).getLast? = some (.timing 11) ∧ hostCalls.getLast? = some (.timing 12) := by
  decide

/-- One physical fixture for all 16 calls, with distinct source and
destination bytes on both banks. The signed receiver wait is independently present in every completed
round by `all_completed`. -/
theorem sixteen :
    (∃ f, Calls writer fixture hostCalls f) ∧
    ((fixture.cell (byte (.timing 12) 1 0)).readAs .int = some 90) ∧
    (∀ f, Calls writer fixture hostCalls f →
      (f.cell (byte .first 1 0)).readAs .int = some 1 ∧
      (f.cell (byte .first 1 1)).readAs .int = some 2 ∧
      (f.cell (byte (.timing 12) 1 0)).readAs .int = some (-79) ∧
      (f.cell (byte (.timing 12) 1 1)).readAs .int = some (-79) ∧
      (f.cell (flag (.timing 11))).readAs .nat = some 25 ∧
      (f.cell (flag (.timing 12))).readAs .nat = some 26 ∧
      (f.cell (byte .first 1 2)).readAs .int = some 3) := by
  refine ⟨some_return _ _ _,rfl,?_⟩
  intro f sequence_
  rw [all_returns sequence_]
  exact ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩

/-- Before call 16, the reused flag still contains 24. A matching EQ26
cannot fire in its pre-delivery configuration for any first-15 schedules. -/
theorem last_stale (f : DistState) (earlier : Calls writer fixture (hostCalls.take 15) f) :
    (f.cell (flag (.timing 12))).readAs .nat = some 24 ∧
    ¬ ∃ m ps v, Fire (launch (.timing 12) writer)
      (issuedState (.timing 12) writer f).toMachine (poll (.timing 12)) m ps v := by
  have old : (f.cell (flag (.timing 12))).readAs .nat = some 24 := by
    rw [all_returns earlier]; rfl
  refine ⟨old,?_⟩
  rintro ⟨_,_,_,fire_⟩
  exact stale_blocks (.timing 12) writer f (by rw [old]; decide) fire_

/-- Use the published theorem on the terminal callback of the actual two-bank
fixture. Its old physical flag is 24, and a complete run exists from that state. -/
theorem last_ordered {s} (earlier : Calls writer fixture (hostCalls.take 15) s) :
    ∃ f, Completed (.timing 12) writer s f ∧ PublicationBeforePoll (.timing 12) f.history := by
  obtain ⟨f,finished,_,_⟩ := complete_call (.timing 12) writer s
  refine ⟨f,finished,publication_before_poll _ _ _ ?_ finished.1 finished.2.1⟩
  rw [(last_stale s earlier).1]
  decide

/-- If the receiver finds the expected value at entry, the signed wait itself
can fire on empty history, before any publication. -/
theorem preset_eq_fires (q : Call) :
    let s := writer.put fixture (flag q) (.of .nat q.count)
    Fire (launch q writer) ((launch q writer).initial s).toMachine (poll q) s []
      (some (.of .nat q.count)) := by
  apply Fire.wait receiver (.word (flag q)) .eq q.count (.shmem .acquire) q.count _ rfl
  change ((writer.put fixture (flag q) _).cell (flag q)).readAs .nat = _
  rw [writer.read_same]
  rfl

#axiomsClean last_ordered
#axiomsClean preset_eq_fires
#print_trust_assumptions last_ordered
#print_trust_assumptions preset_eq_fires

/-- Concrete negative control at call 1 (EQ11, initial flag 0 ≠ 11, destination
sentinels 90 vs PE0 source bytes 1, 2): splitting the combined put-signal into
a plain `putmem` plus a separate unordered `SET` admits a completed S4 schedule
where `EQ11` fires at index 5 while the plain put is still pending and PE1's
destination bytes still hold 90, before delivery at index 6; attempting the
receiver's post-`EQ` read before delivery cannot step, and completing the read
after delivery produces a signed `DataRace` with `¬ PublicationBeforePoll` and
`¬ PlainDeliveryBeforePoll`. -/
theorem first_unordered_negative :
    let l := unorderedLaunch .first writer
    (fixture.cell (flag .first)).readAs .nat = some 0 ∧
    ∃ mid f,
      Run l (l.initial fixture)
        [.agent sender, .agent sender, .agent sender, .agent sender,
          .agent receiver, .agent receiver] mid ∧
      mid.history[5]? = some (.issued receiver (poll .first)) ∧
      InFlight mid.trace (byte .first 1 0) ∧
      (mid.mem.cell (flag .first)).readAs .nat = some 11 ∧
      (mid.mem.cell (byte .first 1 0)).readAs .int = some 90 ∧
      (mid.mem.cell (byte .first 1 1)).readAs .int = some 90 ∧
      (¬ ∃ next, step l mid (.agent receiver) next) ∧
      Run l mid [.delivery 1, .agent receiver, .agent sender] f ∧
      Complete f ∧
      f.history[5]? = some (.issued receiver (poll .first)) ∧
      f.history[6]? = some (.delivered sender (plainTransfer .first) 1) ∧
      PollBeforePlainDelivery .first f.history ∧
      ¬ PublicationBeforePoll .first f.history ∧
      ¬ PlainDeliveryBeforePoll .first f.history ∧
      DataRace l f.history ∧
      (f.mem.cell (byte .first 1 0)).readAs .int = some 1 ∧
      (f.mem.cell (byte .first 1 1)).readAs .int = some 2 := by
  dsimp only
  obtain ⟨mid, f, rMid, hMidEq, _, hInf, hMidFlag, hMid0, hMid1, hBlk,
    rRest, hComp, hEq, hDel, hBefore, hNoComb, hNoPlain, hRace, hCopied⟩ :=
    unordered_completed_poll_before_delivery .first writer fixture
  refine ⟨rfl, mid, f, rMid, hMidEq, hInf, by rw [hMidFlag]; rfl,
    by rw [hMid0]; rfl, by rw [hMid1]; rfl, hBlk, rRest, hComp, hEq, hDel,
    hBefore, hNoComb, hNoPlain, hRace,
    by rw [hCopied ⟨0, by decide⟩]; rfl, by rw [hCopied ⟨1, by decide⟩]; rfl⟩

/-- Concrete negative control on the exact post-15-call state of `last_ordered`
(EQ26, reused flag 24 ≠ 26): replacing the combined put-signal by plain `putmem`
plus separate `SET` reverses the ordering proved in `last_ordered` on a
completed schedule and introduces a signed `DataRace`. -/
theorem last_unordered_negative {s} (earlier : Calls writer fixture (hostCalls.take 15) s) :
    let l := unorderedLaunch (.timing 12) writer
    (s.cell (flag (.timing 12))).readAs .nat = some 24 ∧
    ∃ mid f,
      Run l (l.initial s)
        [.agent sender, .agent sender, .agent sender, .agent sender,
          .agent receiver, .agent receiver] mid ∧
      InFlight mid.trace (byte (.timing 12) 1 0) ∧
      (¬ ∃ next, step l mid (.agent receiver) next) ∧
      Run l mid [.delivery 1, .agent receiver, .agent sender] f ∧
      Complete f ∧
      PollBeforePlainDelivery (.timing 12) f.history ∧
      ¬ PublicationBeforePoll (.timing 12) f.history ∧
      ¬ PlainDeliveryBeforePoll (.timing 12) f.history ∧
      DataRace l f.history := by
  dsimp only
  obtain ⟨mid, f, rMid, _, _, hInf, _, _, _, hBlk,
    rRest, hComp, _, _, hBefore, hNoComb, hNoPlain, hRace, _⟩ :=
    unordered_completed_poll_before_delivery (.timing 12) writer s
  exact ⟨(last_stale s earlier).1, mid, f, rMid, hInf, hBlk, rRest, hComp,
    hBefore, hNoComb, hNoPlain, hRace⟩

#axiomsClean first_unordered_negative
#axiomsClean last_unordered_negative
#print_trust_assumptions first_unordered_negative
#print_trust_assumptions last_unordered_negative

/-- The final callback starts with whatever the prior fifteen completed
schedules returned. Its two sampled outputs equal the signed all-gather
of buf1, which differs from the first call's reference at PE0. -/
theorem last_s7 {s cs f} (earlier : Calls writer fixture (hostCalls.take 15) s)
    (run : Run (launch (.timing 12) writer) ((launch (.timing 12) writer).initial s) cs f)
    (done_ : Complete f) (i : Fin 2) :
    ((f.mem.cell (byte (.timing 12) 1 i)).readAs .int).map (fun z => (z:ℝ)) =
      some (allGather (tensor alternate) 1 (finProdFinEquiv ((0:Fin 4),i),())) ∧
    allGather (tensor alternate) 1 (finProdFinEquiv ((0:Fin 4),i),()) ≠
      allGather (tensor reference) 1 (finProdFinEquiv ((0:Fin 4),i),()) := by
  have placement : InputsAt (.timing 12) alternate s := by
    intro r j
    rw [all_returns earlier]
    fin_cases r <;> fin_cases j <;> rfl
  refine ⟨all_selected_s7 (.timing 12) writer s alternate placement run done_ i,?_⟩
  rw [allGather_apply,allGather_apply]
  fin_cases i
  · change ((-79 : Int) : ℝ) ≠ ((1 : Int) : ℝ)
    norm_num
  · change ((-79 : Int) : ℝ) ≠ ((2 : Int) : ℝ)
    norm_num

#axiomsClean last_s7

#axiomsClean thresholds
#axiomsClean sixteen
#axiomsClean last_stale
#print_trust_assumptions sixteen
end VeriTile.Tests.T03AllCalls
