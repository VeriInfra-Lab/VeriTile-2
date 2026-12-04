import bench.dist.tutorials.T01.Correct

namespace VeriTile.Bench.T01.Fixed.PayloadTrace.Client
open VeriTile.Triton VeriTile.Dist Output

private def initial : DistState :=
  { DistState.single (entryState 0) with numRanks := 2, cell := fun p =>
    match p.space,p.region.name with
    | .global 0,"input" => .real (if p.offset < 4096 then 17 else 31)
    | .global _,"input" => .real 53
    | _,_ => .real (-7) }

private theorem finite (r : Fin 2) (i : Item) (k : Lane) :
    ∃ v : ℝ, initial.cell (inputAddr r i k) = .real v := by
  unfold inputAddr initial; dsimp only; split <;> exact ⟨_,rfl⟩

/-- A complete execution exists on the two-PE fixture. Universally over all
completed payload interleavings, reused slot zero and the reverse rank have
the three independently expected physical outputs. -/
theorem completed_readbacks :
    ∃ f count, Relation.ReflTransGen (Step 2) (initial,fun _ => 0) (f,count) ∧
      f.cell ⟨.global 1,"output",127⟩ = .real 17 ∧
      f.cell ⟨.global 1,"output",4223⟩ = .real 31 ∧
      f.cell ⟨.global 0,"output",4223⟩ = .real 53 := by
  obtain ⟨f,c,path,done⟩ := complete_payload_trace 2 initial
  have ok := output_of_interleaved_payloads initial f c finite path done
  refine ⟨f,c,path,?_,?_,?_⟩
  · exact (ok (⟨1,by decide⟩ : Fin 2) ⟨0,by decide⟩ ⟨127,by decide⟩).trans (by rfl)
  · exact (ok (⟨1,by decide⟩ : Fin 2) ⟨32,by decide⟩ ⟨127,by decide⟩).trans (by rfl)
  · exact (ok (⟨0,by decide⟩ : Fin 2) ⟨32,by decide⟩ ⟨127,by decide⟩).trans (by rfl)

/-- Overwriting a live queue slot changes item zero's physical output from
17 to 31. This executes both source stores and the original item-zero consumer. -/
theorem overwritten_live_slot :
    ∃ u v f, sendPhysical 0 1 initial 0 = some u ∧ sendPhysical 0 1 u 32 = some v ∧
      receivePhysical 1 v 0 = some f ∧ f.cell ⟨.global 1,"output",127⟩ = .real 31 ∧
      f.cell ⟨.global 1,"output",127⟩ ≠ initial.cell ⟨.global 0,"input",127⟩ := by
  obtain ⟨u,send0,_⟩ := sendCell 0 1 initial 0 127
  obtain ⟨v,send32,buffer⟩ := sendCell 0 1 u 32 127
  obtain ⟨f,take0,out⟩ := receiveCell 1 v 0 127
  have original : u.cell ⟨.global 0,"input",4223⟩ = .real 31 := by
    exact (send_frame send0 _ (fun _ eqn => by cases eqn)).trans rfl
  change v.cell ⟨.global 1,"queue",127⟩ = .real (match (u.cell ⟨.global 0,"input",4223⟩).readAs .real with
    | some (some x) => x | _ => 0) at buffer
  rw [original] at buffer
  change v.cell ⟨.global 1,"queue",127⟩ = .real 31 at buffer
  change f.cell ⟨.global 1,"output",127⟩ = .real (match (v.cell ⟨.global 1,"queue",127⟩).readAs .real with
    | some (some x) => x | _ => 0) at out
  rw [buffer] at out
  change f.cell ⟨.global 1,"output",127⟩ = .real 31 at out
  refine ⟨u,v,f,send0,send32,take0,out,?_⟩
  rw [out]
  change MemCell.real 31 ≠ MemCell.real 17
  intro e
  have values := congrArg (fun m => m.readAs .real) e
  change some (some (31 : ℝ)) = some (some 17) at values
  norm_num at values

#axiomsClean completed_readbacks
#axiomsClean overwritten_live_slot
end VeriTile.Bench.T01.Fixed.PayloadTrace.Client
