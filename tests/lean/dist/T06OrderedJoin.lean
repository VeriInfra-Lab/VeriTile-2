import bench.dist.tutorials.T06.Proofs.Nodes.JoinAdmission
import tests.lean.dist.T06Nodes

/-! The admission companion on completed runs at two distinct node counts.
One local rank per node and a nonempty K14 shard at each rank. -/
namespace VeriTile.Tests.T06OrderedJoin

open VeriTile VeriTile.Dist
open VeriTile.Bench.T06
open VeriTile.Bench.T06.Nodes.Grid
open VeriTile.Bench.T06.WorldBarrier (round)
open VeriTile.Bench.T06.WholeGrid (proxy)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Tests.T06Nodes (word initial)

noncomputable section

private def seed (N : Nat) : DistState := { initial 1 with numRanks := N }

def observed (N : Nat) : Prop :=
  let l := launch N 1 Bool.false 2 3 putCellWrites
  ∃ cs f, Run l (l.initial (seed N)) cs f ∧ Complete f ∧
    ∀ r : Fin (N*1), (call N Bool.false 2 3 r.val).RunAdmitted
      (world N 1 Bool.false 2 3) (issued N) round l f.history ∧
      let a := proxy Bool.false 2 3 r.val
      ∃ p : Nat → Nat, StrictMono p ∧
        (∀ q : Fin (N*1), f.history[p q.val]? = some (.issued a ⟨a, waitFor N q.val, .noValue⟩)) ∧
        f.history[p (N*1+1)]? = some (.issued a ⟨a, waitAll N 1, .noValue⟩)

private theorem sample (N : Nat) (hn : 2 ≤ N)
    (order : ∀ k ∈ world N 1 Bool.false 2 3, ∀ u ∈ k.joins, StreamJoinOrder.ordered u) :
    observed N := by
  let words := fun (_ : Fin (N*1)) (n : Fin N) (_ : Fin (2*3)) => word (1 * (n.val + 1))
  have valid : ValidInit 2 3 (seed N) words := by
    refine ⟨fun _ => rfl, ?_, ?_⟩
    · intro r _ j
      change readBF16 (bf16Payload (word (1 * (r.val / 1 + 1)))) = _
      rw [read_written_word]; rfl
    · intro r j
      change readBF16 (bf16Payload (word (1 * (r.val / 1 + 1)))) = _
      rw [read_written_word]; rfl
  obtain ⟨cs,f,run,done,_⟩ := whole_grid_completes (tma := Bool.false) (w := putCellWrites) valid
  refine ⟨cs,f,run,done,fun r => ⟨whole_grid_ordered_admission hn r run order, ?_⟩⟩
  obtain ⟨p,inc,hits,_,all,_⟩ := completed_proxy run done r
  exact ⟨p,inc,hits,all⟩

theorem three_and_four
    (h3 : ∀ k ∈ world 3 1 Bool.false 2 3, ∀ u ∈ k.joins, StreamJoinOrder.ordered u)
    (h4 : ∀ k ∈ world 4 1 Bool.false 2 3, ∀ u ∈ k.joins, StreamJoinOrder.ordered u) :
    observed 3 ∧ observed 4 :=
  ⟨sample 3 (by decide) h3, sample 4 (by decide) h4⟩

end

#axiomsClean three_and_four
/--
info: Trust assumptions used by three_and_four:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions three_and_four

end VeriTile.Tests.T06OrderedJoin
