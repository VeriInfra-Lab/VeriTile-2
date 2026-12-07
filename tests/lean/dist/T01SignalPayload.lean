import bench.dist.tutorials.T01.Proofs.PrefixExtension
import bench.dist.tutorials.T01.Proofs.ConsumerOutput

namespace VeriTile.Bench.T01.Fixed.SlotProtocol.Client
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist

private def initial : DistState :=
  { DistState.single (entryState 0) with numRanks := 2, cell := fun p =>
    match p.space,p.region.name with
    | _,"signal" => .of .nat 0
    | .global 0,"input" => .real (if p.offset % 128 = 127 then (if p.offset < 4096 then 17 else 31) else (p.offset : ℝ))
    | .global _,"input" => .real (if p.offset % 128 = 127 then 53 else -(p.offset : ℝ))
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


/-- For each D6 reading, a complete role-local execution on two PEs checks
all outputs from the final physical signal table. The expected readbacks
distinguish reused slots, adjacent lanes, and opposite ring directions. -/
theorem complete_readback (rd : DL.WaitReading) :
    let l := Execution.hostLaunch rd ConsumerOutput.physicalWriter
    ∃ t cs, Relation.ReflTransGen (GridStep l rd) (initial,fun _ => ⟨0,0⟩) (t,cs) ∧
      t.cell ⟨.global 1,"output",127⟩ = .real 17 ∧
      t.cell ⟨.global 1,"output",4223⟩ = .real 31 ∧
      t.cell ⟨.global 0,"output",259199⟩ = .real 53 ∧
      t.cell ⟨.global 1,"output",4097⟩ = .real 4097 ∧ t.cell ⟨.global 0,"output",4097⟩ = .real (-4097) ∧
      (t.cell (sig 1 8)).readAs .nat = some 128 ∧ (t.cell (sig 0 9)).readAs .nat = some 126 ∧
      OutputMatches 2 initial t := by
  let l := Execution.hostLaunch rd ConsumerOutput.physicalWriter
  obtain ⟨t,cs,path,_,words⟩ := complete_protocol_witness l rd initial zero
  have eqn := output_of_terminal_words l rd initial t cs zero input path words
  refine ⟨t,cs,path,?_,?_,?_,?_,?_,words 1 ⟨8,by decide⟩,words 0 ⟨9,by decide⟩,eqn⟩
  · exact (eqn (⟨1,by decide⟩ : Fin 2) ⟨0,by decide⟩ ⟨127,by decide⟩).trans (by rfl)
  · exact (eqn (⟨1,by decide⟩ : Fin 2) ⟨32,by decide⟩ ⟨127,by decide⟩).trans (by rfl)
  · exact (eqn (⟨0,by decide⟩ : Fin 2) ⟨2024,by decide⟩ ⟨127,by decide⟩).trans (by rfl)
  · exact (eqn (1 : Fin 2) ⟨32,by decide⟩ ⟨1,by decide⟩).trans (by norm_num [initial,PayloadTrace.inputAddr,tileWidth])
  · exact (eqn (0 : Fin 2) ⟨32,by decide⟩ ⟨1,by decide⟩).trans (by norm_num [initial,PayloadTrace.inputAddr,tileWidth])

#axiomsClean complete_readback

private theorem interrupted {P} (l : Launch P) (rd : DL.WaitReading) (s q : DistState)
    (z : (s.cell (sig 1 0)).readAs .nat = some 0)
    (send : Output.sendPhysical 0 1 s 0 = some q) :
    ∃ cs, Relation.ReflTransGen (GridStep l rd) (s,fun _ => ⟨0,0⟩) (q,cs) ∧ cs (1,0) = ⟨2,0⟩ := by
  let d : Fin 2 := 1
  let p : Fin slots := ⟨0,by decide⟩
  let fresh : Grid := fun _ => ⟨0,0⟩
  let started := Function.update fresh (d,p.val) ⟨1,0⟩
  have fired : Fire l ⟨s,[],[]⟩
      ⟨.cta ⟨(d.val+1)%2,[p.val%16]⟩,firstWait rd d p 0,.noValue⟩ s [] (some (.of .nat 0)) := by
    exact Fire.wait _ _ _ _ _ 0 z (by cases rd <;> simp [waitCmp,Cmp.holds])
  have startStep : EventStep l rd d p (s,⟨0,0⟩) (s,⟨1,0⟩) :=
    EventStep.producerWait (c := (⟨0,0⟩ : Cursors)) (by decide)
      ⟨[],[],[],some (.of .nat 0),fired⟩
  have park : GridStep l rd (s,fresh) (s,started) := GridStep.atSlot (cs := fresh) d p startStep
  have copy : EventStep l rd d p (s,⟨1,0⟩) (q,⟨2,0⟩) :=
    EventStep.send (c := (⟨1,0⟩ : Cursors)) (by decide) (by decide) (by
      change Output.sendPhysical ((d.val+1)%2) d.val s (1/3*32+p.val) = some q
      rw [show (d.val+1)%2 = 0 by decide, show d.val = 1 by decide, show 1/3*32+p.val = 0 by decide]
      exact send)
  have source : started (d,p.val) = ⟨1,0⟩ := Function.update_self ..
  have stepCopy : EventStep l rd d p (s,started (d,p.val)) (q,⟨2,0⟩) := by rw [source]; exact copy
  have next : GridStep l rd (s,started) (q, Function.update started (d,p.val) ⟨2,0⟩) :=
    GridStep.atSlot (s := s) (t := q) (cs := started) d p stepCopy
  have prefix_ : Relation.ReflTransGen (GridStep l rd) (s,fresh) (q,Function.update started (d,p.val) ⟨2,0⟩) :=
    (Relation.ReflTransGen.single park).tail next
  exact ⟨_,prefix_,Function.update_self ..⟩

/-- The producer has published one under either reading. The queue contains the
peer's data but the output retains its sentinel until the consumer copies.
This reachable protocol prefix rules out using the odd publication threshold. -/
theorem publication_before_output (rd : DL.WaitReading) :
    let l := Execution.hostLaunch rd ConsumerOutput.physicalWriter
    ∃ t cs, Relation.ReflTransGen (GridStep l rd) (initial,fun _ => ⟨0,0⟩) (t,cs) ∧
      (t.cell (sig 1 0)).readAs .nat = some 1 ∧
      t.cell ⟨.global 1,"queue",127⟩ = .real 17 ∧ t.cell ⟨.global 1,"output",127⟩ = .real (-7) := by
  let l := Execution.hostLaunch rd ConsumerOutput.physicalWriter
  let d : Fin 2 := 1
  let p : Fin slots := ⟨0,by decide⟩
  obtain ⟨q,send,queue,_⟩ := missing_publish rd
  obtain ⟨cs,pre,cursor⟩ := interrupted l rd initial q (zero 1 p) send
  let t := l.cells.put q (sig d p) (.of .nat 1)
  have pub : EventStep l rd d p (q,cs (d,p.val)) (t,⟨3,0⟩) := by
    rw [show cs (d,p.val) = ⟨2,0⟩ from cursor]
    apply EventStep.publish (c := (⟨2,0⟩ : Cursors)) (by decide)
    exact ⟨[],[],[],none,Fire.bump _ _ 0 (by intro eqn; cases eqn)⟩
  refine ⟨t,_,pre.tail (GridStep.atSlot (cs := cs) d p pub),?_,?_,?_⟩
  · change ((l.cells.put q (sig d p) (.of .nat 1)).cell (sig d p)).readAs .nat = some 1
    rw [l.cells.read_same]; rfl
  · exact (l.cells.read_other q (sig d p) _ _ (by decide)).trans queue
  · exact (l.cells.read_other q (sig d p) _ _ (by decide)).trans
      ((PayloadTrace.send_frame send _ (fun _ eqn =>
        (by decide : ("queue" : RegionName) ≠ "output") (congrArg Addr.region eqn))).trans (by rfl))

#axiomsClean publication_before_output

/-- An interrupted first producer has already written the queue, while the
first consumer still cannot fire. Resume this same state and check the opposite
PE's last item and the second generation of slot zero. -/
theorem resume_before_publish (rd : DL.WaitReading) :
    let l := Execution.hostLaunch rd ConsumerOutput.physicalWriter
    ∃ (q : DistState) (cs : Grid) (y : DistState × Grid),
      Relation.ReflTransGen (GridStep l rd) (initial,fun _ => ⟨0,0⟩) (q,cs) ∧
      q.cell ⟨.global 1,"queue",127⟩ = .real 17 ∧ q.cell ⟨.global 1,"output",127⟩ = .real (-7) ∧
      (¬ ∃ t pending result, Fire l ⟨q,[],[]⟩
        ⟨Execution.consumer0,firstWait rd 1 0 1,.noValue⟩ t pending result) ∧
      Relation.ReflTransGen (GridStep l rd) (q,cs) y ∧
      y.1.cell ⟨.global 1,"output",127⟩ = .real 17 ∧
      y.1.cell ⟨.global 1,"output",4223⟩ = .real 31 ∧
      y.1.cell ⟨.global 0,"output",259199⟩ = .real 53 := by
  let l := Execution.hostLaunch rd ConsumerOutput.physicalWriter
  obtain ⟨q,send,word,blocked⟩ := missing_publish rd
  obtain ⟨cs,prefix_,_⟩ := interrupted l rd initial q (zero 1 ⟨0,by decide⟩) send
  obtain ⟨y,extended,_,out⟩ := extend_protocol_prefix l rd initial _ zero input prefix_
  refine ⟨q,cs,y,prefix_,word,?_,blocked,extended,?_,?_,?_⟩
  · exact (PayloadTrace.send_frame send _ (by intro k eq; exact (by decide : ("queue" : RegionName) ≠ "output") (congrArg Addr.region eq))).trans (by rfl)
  · exact (out (1 : Fin 2) ⟨0,by decide⟩ ⟨127,by decide⟩).trans (by rfl)
  · exact (out (1 : Fin 2) ⟨32,by decide⟩ ⟨127,by decide⟩).trans (by rfl)
  · exact (out (0 : Fin 2) ⟨2024,by decide⟩ ⟨127,by decide⟩).trans (by rfl)

#print_trust_assumptions resume_before_publish
#axiomsClean resume_before_publish

#axiomsClean missing_publish
end VeriTile.Bench.T01.Fixed.SlotProtocol.Client
