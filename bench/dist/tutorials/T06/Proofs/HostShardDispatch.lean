import bench.dist.tutorials.T06.Proofs.HostShardRanges

/-! Unsigned #2071. Each native local dispatch can be implemented by an
arbitrary complete interleaving of its threads. The outer host schedule
retains the dispatch boundaries, native flags and stream joins. -/
namespace VeriTile.Bench.T06.HostShard.Stream.Sweep
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16
open LocalReduction
open WholeGrid (GlobalWords GlobalValues LocalExact NodeExact)
open VeriTile.Tests.T05Pilot (senders)
noncomputable section
open Classical

open private reduce_join from bench.dist.tutorials.T06.Proofs.HostShardLocal

def Stage.agent (g : Shape) (r : Fin 4) : Stage → Agent
  | .scatterRound _ => main g r
  | .early | .late => reduce g r

def Stage.pc : Stage → Nat
  | .scatterRound e => 2 * e.val
  | .early => 1
  | .late => 4

def Stage.aggregate (g : Shape) (r : Fin 4) : Stage → Segment
  | .scatterRound e => scatterSeg g r e
  | .early => reduceCode g r 1
  | .late => reduceCode g r 4

theorem dispatch (g : Shape) (r : Fin 4) (d : Stage) :
    ((launch g).program (d.agent g r)).segment d.pc = d.aggregate g r := by
  cases d with
  | scatterRound e =>
    rw [Stage.agent,(hosts g r).2.1]
    fin_cases e <;> rfl
  | early | late => rw [Stage.agent,(hosts g r).2.2.2]; rfl

variable {g : Shape} {r : Fin 4} {k : Nat} {e : Fin 2} {d : Stage}

theorem pair_value {x ambient cs s}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs s)
    (joined : Joined g s r e) (j : Fin g.size) :
    partialWord g e s.mem (r,j) =
      (reduced g.tma g.rows g.cols e s.mem).cell (result e (r,j)) := by
  rw [rank_result run joined j]
  unfold partialWord words expected
  congr 2
  apply List.map_congr_left
  intro q _
  have ready : Past s (main g (pull e (r,q,j)).1) (2 * e.val) := joined q
  simp only [(scatter_inv run).filled e (r,q,j) ready, inputWord, read_written_word,
    Option.getD_some]
  rfl

theorem result_at (g : Shape) (r : Fin 4) (k : Nat) (d : Stage) (m : DistState)
    (p : Addr) :
    (workers g r k d).result m p =
      if p ∈ d.write g r then (d.eval g m).cell p else m.cell p := by
  unfold Job.result
  by_cases hp : p ∈ d.write g r
  · have ex : ∃ a ∈ (workers g r k d).lanes, p ∈ (workers g r k d).writes a :=
      ⟨_,lane_mem d p,hp,rfl⟩
    rw [dif_pos ex,if_pos hp]; rfl
  · have no : ¬ ∃ a ∈ (workers g r k d).lanes, p ∈ (workers g r k d).writes a :=
      fun ⟨_,_,h⟩ => hp h.1
    rw [dif_neg no,if_neg hp]

theorem matches_dispatch {x ambient cs s}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs s)
    (r : Fin 4) (k : Nat) (d : Stage)
    (pc : s.pc (d.agent g r) = some (.ready d.pc)) :
    (((launch g).program (d.agent g r)).segment d.pc).run s.mem =
      some {s.mem with cell := (workers g r k d).result s.mem} := by
  rw [dispatch]
  cases d with
  | scatterRound e =>
    change some {s.mem with cell := fun p => if p ∈ scatterSet g r e then
      (copied g.size e s.mem).cell p else s.mem.cell p} = _
    exact congrArg (fun cell => some {s.mem with cell := cell})
      (funext fun p => (result_at g r k (.scatterRound e) s.mem p).symm)
  | early =>
    have join := reduce_join run r 0 pc
    refine congrArg (fun cell : Addr → MemCell => some ({s.mem with cell := cell} : DistState)) ?_
    funext p
    rw [result_at]
    change (if p ∈ resultSet g r 0 then (g.early s.mem).cell p else s.mem.cell p) =
      (if p ∈ resultSet g r 0 then (partials g 0 s.mem).cell p else s.mem.cell p)
    split
    · rename_i h
      obtain ⟨j,rfl⟩ := h
      rw [get_partial]
      exact (pair_value run join j).symm
    · rfl
  | late =>
    have join := reduce_join run r 1 pc
    refine congrArg (fun cell : Addr → MemCell => some ({s.mem with cell := cell} : DistState)) ?_
    funext p
    rw [result_at]
    change (if p ∈ Stage.late.write g r then (g.late s.mem).cell p else s.mem.cell p) =
      (if p ∈ Stage.late.write g r then (Stage.late.eval g s.mem).cell p else s.mem.cell p)
    split
    · rename_i h
      rcases h with ⟨j,rfl⟩ | ⟨j,rfl⟩
      · have sep : ∀ i : Slice g.size, own i ≠ result 1 (r,j) := by
          intro i eq; simp [own,ShardReaders.slot,result] at eq
        rw [(late_cells g s.mem r j).1,Shape.late,copyOwn,frame sep,pair_value run join]
      · rw [(late_cells g s.mem r j).2,Shape.late,copyOwn,get (own_inj _),pair_value run join]
    · rfl

#axiomsClean dispatch
/--
info: Trust assumptions used by dispatch:
  none
-/
#guard_msgs in
#print_trust_assumptions dispatch

#axiomsClean pair_value
/--
info: Trust assumptions used by pair_value:
  none
-/
#guard_msgs in
#print_trust_assumptions pair_value

#axiomsClean result_at
/--
info: Trust assumptions used by result_at:
  none
-/
#guard_msgs in
#print_trust_assumptions result_at

#axiomsClean matches_dispatch
/--
info: Trust assumptions used by matches_dispatch:
  none
-/
#guard_msgs in
#print_trust_assumptions matches_dispatch

end
end VeriTile.Bench.T06.HostShard.Stream.Sweep
