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
