import bench.dist.tutorials.T03.Proofs.RoundOrder

/-! Unsigned polling coverage for the separate chunked T03 repair.
The indices are natural numbers. This does not lower the loop into S4. -/
namespace VeriTile.Bench.T03.ChunkedPolling
open RoundOrder

/-- A uniform number of chunks. Even lanes with no peer reach the final join. -/
abbrev Slot (world threads : Nat) :=
  Fin ((world + threads - 1) / threads) × Fin threads

def poll {world threads : Nat} (rank : Fin world) (s : Slot world threads) : Option Nat :=
  let peer := s.1.val * threads + s.2.val
  if peer < world ∧ peer ≠ rank.val then some peer else none

theorem valid {world threads : Nat} (rank : Fin world) (s : Slot world threads)
    (peer : Nat) (hit : poll rank s = some peer) : peer < world ∧ peer ≠ rank.val := by
  dsimp only [poll] at hit
  split at hit <;> simp_all

/-- The unique poll for a packet is indexed by its source segment.
In K4 the last hop can have a different issuer. -/
theorem unique_poll {n l threads : Nat} (pos : 0 < threads) (p : Pair n l) :
    ∃! s : Slot (n*l) threads,
      poll (finProdFinEquiv (dst p)) s = some (finProdFinEquiv (src p)).val := by
  let peer := finProdFinEquiv (src p)
  have other : peer.val ≠ (finProdFinEquiv (dst p)).val :=
    fun h => p.property (finProdFinEquiv.injective (Fin.ext h))
  have bound : peer.val / threads < (n*l + threads - 1) / threads := by
    apply (Nat.le_div_iff_mul_le pos).2
    rw [Nat.succ_mul]
    have := Nat.div_mul_le_self peer.val threads
    omega
  refine ⟨(⟨_, bound⟩, ⟨_, Nat.mod_lt peer.val pos⟩), ?_, ?_⟩
  · dsimp only [poll]
    rw [Nat.div_add_mod', if_pos ⟨peer.isLt, other⟩]
  · rintro ⟨j,t⟩ h
    have eq : j.val * threads + t.val = peer.val := by
      dsimp only [poll] at h
      split at h
      · exact Option.some.inj h
      · cases h
    apply Prod.ext <;> apply Fin.ext <;> dsimp
    · rw [← eq, Nat.add_comm (j.val * threads) t.val, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt t.isLt, zero_add]
    · rw [← eq, Nat.add_comm (j.val * threads) t.val, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt t.isLt]

#axiomsClean valid
#axiomsClean unique_poll
#print_trust_assumptions unique_poll

end VeriTile.Bench.T03.ChunkedPolling
