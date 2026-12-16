import VeriTile.Dist.FiniteRuns
import bench.dist.tutorials.T04.Proofs.QuantFinalMemory

/-! #1786. The pure CTA launch shared by T04 quantization and D6. -/

namespace VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile VeriTile.Triton VeriTile.Dist
open private PureStructInv pureStructInv_run pureStructInv_step pureGridLaunch_next_finish
  from bench.dist.tutorials.T04.Proofs.QuantFinalMemory

private noncomputable def livePids (r : Rank) (size : Nat) (s : Config Unit) : Finset Nat :=
  (Finset.range size).filter fun i => (s.pc (gridAgent r i)).isSome

private theorem live_smaller {body r size symm reach w} {s u : Config Unit} {ch : Choice}
    (inv : PureStructInv r size s)
    (mv : step (pureGridLaunch body r size symm reach w) s ch u) :
    (livePids r size u).card < (livePids r size s).card := by
  obtain ⟨pending, _, pc⟩ := inv
  cases mv with
  | @segment a k seg mem atPC =>
    rcases pc a with none | ⟨i, hi, rfl, ready⟩
    · rw [none] at atPC; cases atPC
    apply Finset.card_lt_card
    constructor
    · intro j hj
      simp only [livePids, Finset.mem_filter] at hj ⊢
      by_cases eq : gridAgent r j = gridAgent r i
      · obtain rfl := gridAgent_injective r eq
        exact ⟨hj.1, by simp [ready]⟩
      · simpa only [Function.update_of_ne eq] using hj
    · intro sub
      have hi' : i ∈ livePids r size s := by simp [livePids, hi, ready]
      have := sub hi'
      simp [livePids, pureGridLaunch_next_finish, Next.cursor] at this
  | @fire a _ _ _ _ _ atPC =>
    rcases pc a with none | ⟨_, _, _, ready⟩
    · rw [none] at atPC; cases atPC
    · rw [ready] at atPC; cases atPC
  | deliver outstanding _ _ _ _ _ _ => simp [pending] at outstanding

/-- Each active CTA retires in its sole segment. There are no deliveries
or firing groups. An unsuccessful execution prefix also obeys this bound. -/
theorem pureGridLaunch_run_length_le (body : List Stmt) (r : Rank) (size : Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites)
    (init : DistState) {cs f}
    (run : Run (pureGridLaunch body r size symm reach w)
      ((pureGridLaunch body r size symm reach w).initial init) cs f) :
    cs.length ≤ size := by
  let l := pureGridLaunch body r size symm reach w
  let I := fun (s : Config Unit) n => PureStructInv r size s ∧ n = (livePids r size s).card
  have base : PureStructInv r size (l.initial init) :=
    pureStructInv_run (Run.nil (l := l) (l.initial init))
  refine le_trans (run.length_le_of_decreasing I ?_ ⟨base, rfl⟩) ?_
  · rintro s n c t ⟨inv, rfl⟩ mv
    exact ⟨_, live_smaller inv mv, pureStructInv_step inv mv, rfl⟩
  · simpa only [Finset.card_range] using
      (Finset.card_filter_le (Finset.range size) (fun i => ((l.initial init).pc (gridAgent r i)).isSome = Bool.true))

#axiomsClean live_smaller
#print_trust_assumptions live_smaller
#axiomsClean pureGridLaunch_run_length_le
#print_trust_assumptions pureGridLaunch_run_length_le

end VeriTile.Bench.T04.Proofs.QuantFinalMemory
