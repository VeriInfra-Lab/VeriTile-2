import bench.dist.tutorials.T01.Proofs.SlotCompletion
import bench.dist.tutorials.T01.Proofs.ConsumerOutput

namespace VeriTile.Bench.T01.Fixed.SlotProtocol.Client
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

private def initial : DistState :=
  { DistState.single (entryState 0) with numRanks := 2, cell := fun p =>
    match p.space,p.region.name with
    | _,"signal" => .of .nat 0
    | .global 0,"input" => .real (if p.offset < 4096 then 17 else 31)
    | .global _,"input" => .real 53
    | _,_ => .real (-7) }

private theorem zero (r : Fin 2) (pos : Fin slots) : (initial.cell (sig r pos)).readAs .nat = some 0 := by
  rfl
private theorem input (r : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane) :
    ∃ v : ℝ, initial.cell (PayloadTrace.inputAddr r i k) = .real v := by
  unfold PayloadTrace.inputAddr
  generalize (r.val+2-1)%2 = src
  cases src <;> exact ⟨_,rfl⟩

/-- The producer has already written lane 127, but its release SET has
not happened. The physical queue contains 17 and neither reading admits
the consumer wait, even if the producer wrote the payload successfully. -/
theorem missing_publish (rd : DL.WaitReading) :
    ∃ q, Output.sendPhysical 0 1 initial 0 = some q ∧ q.cell ⟨.global 1,"queue",127⟩ = .real 17 ∧
      ¬ ∃ t pending result, Fire (Execution.hostLaunch rd ConsumerOutput.physicalWriter) ⟨q,[],[]⟩
        ⟨Execution.consumer0,firstWait rd 1 0 1,.noValue⟩ t pending result := by
  obtain ⟨q,push,word⟩ := Output.sendCell 0 1 initial 0 127
  refine ⟨q,push,word,?_⟩
  rintro ⟨t,pending,result,fire⟩
  cases fire with
  | wait _ _ _ _ _ old read enabled =>
    change (q.cell ⟨.global 1,"signal",0⟩).readAs .nat = some old at read
    rw [PayloadTrace.send_frame push _ (fun _ eqn => (by decide : ("queue" : RegionName) ≠ "signal") (congrArg Addr.region eqn))] at read
    change some 0 = some old at read
    cases read
    cases rd <;> simp [waitCmp,Cmp.holds] at enabled


/-- A complete role-local execution exists for the two-PE fixture for each
D6 reading. Every such execution has these independently expected physical
outputs after slot zero is reused, including in the opposite ring direction. -/
theorem complete_readback (rd : DL.WaitReading) :
    let l := Execution.hostLaunch rd ConsumerOutput.physicalWriter
    ∃ t cs, Relation.ReflTransGen (GridStep l rd) (initial,fun _ => ⟨0,0⟩) (t,cs) ∧
      t.cell ⟨.global 1,"output",127⟩ = .real 17 ∧
      t.cell ⟨.global 1,"output",4223⟩ = .real 31 ∧
      t.cell ⟨.global 0,"output",259199⟩ = .real 53 ∧
      (t.cell (sig 1 8)).readAs .nat = some 128 ∧ (t.cell (sig 0 9)).readAs .nat = some 126 := by
  let l := Execution.hostLaunch rd ConsumerOutput.physicalWriter
  obtain ⟨t,cs,path,done,words⟩ := complete_protocol_witness l rd initial zero
  have eqn := output_of_protocol l rd initial t cs zero input path done
  refine ⟨t,cs,path,?_,?_,?_,words 1 ⟨8,by decide⟩,words 0 ⟨9,by decide⟩⟩
  · exact (eqn (⟨1,by decide⟩ : Fin 2) ⟨0,by decide⟩ ⟨127,by decide⟩).trans (by rfl)
  · exact (eqn (⟨1,by decide⟩ : Fin 2) ⟨32,by decide⟩ ⟨127,by decide⟩).trans (by rfl)
  · exact (eqn (⟨0,by decide⟩ : Fin 2) ⟨2024,by decide⟩ ⟨127,by decide⟩).trans (by rfl)

#axiomsClean complete_readback

#axiomsClean missing_publish
end VeriTile.Bench.T01.Fixed.SlotProtocol.Client
