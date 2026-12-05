import bench.dist.tutorials.T04.Proofs.Completed
import tests.lean.dist.Tutorial04Repaired
namespace VeriTile.Tests.Tutorial04Completed
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T04 SignalBeforeDelivery
open private code putsCount returned announced secondReturn secondArrival fenced beforeFence firstReturn firstArrival localStep fired opening snapshot fenceTurn announceTurn waitTurn append from bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery
open private deliverMemory from VeriTile.Dist.Exec
noncomputable section
private def retire (s : Config Nat) (a : Agent) : Config Nat :=
  {s with pc := Function.update s.pc a none,history := s.history ++ [.segment a ∅ ∅]}
private theorem retireStep {d w s a pc} (atPC : s.pc a = some (.ready pc)) (end_ : (code d a)[pc]? = none) :
    step (launch d w) s (.agent a) (retire s a) := by
  have h := step.segment (l := launch d w) (s := s) (a := a) (pc := pc) atPC rfl rfl (by simp [launch]) rfl
  simpa [retire,launch,end_,Next.cursor] using h
private def cb : Bump := ⟨.delivered writer,.add,1,.shmem .release⟩
private def engine (w : CellWrites) (s : Config Nat) (o : Outstanding) (remaining : List Outstanding) : Config Nat :=
  {s with mem := deliverMemory w s.toMachine o cb (Counter.value (fun _ => 0) s.trace cb.counter),
          pending := remaining, history := s.history ++ [.delivered o.owner o.transfer o.start]}
private theorem engineStep {d w} (s : Config Nat) (o : Outstanding) (pre post : List Outstanding)
    (queue : s.pending = pre ++ o :: post) (bound : o.transfer.completion = some cb)
    (priorNbi : ∀ p ∈ pre ++ post, p.transfer.nbi = Bool.true)
    (access : (Event.complete o.transfer).AccessibleBy (launch d w).symm o.owner)
    (free : ∀ k p m, (k,p,m) ∈ (Event.complete o.transfer).accesses → ∀ other ∈ pre++post, p ∉ other.transfer.dst) :
    step (launch d w) s (.delivery o.start) (engine w s o (pre++post)) := by
  exact step.deliver queue bound (by intro _; rfl) (by intro p mem h; exact Bool.noConfusion ((priorNbi p mem).symm.trans h.1)) (by simp [cb]) access free
private def dataO (d : Bool) : Outstanding := ⟨writer,dataPut d,5,none⟩
private def headerO : Outstanding := ⟨writer,headerPut,7,none⟩
private def extra (d : Bool) := if d then [headerO] else []
private def ended (d : Bool) (w : CellWrites) (s : DistState) := retire (retire (returned d w s) writer) reader
private def firstDelivery (d : Bool) (w : CellWrites) (s : DistState) := engine w (ended d w s) (dataO d) (extra d)
private theorem endedRun (d : Bool) (w : CellWrites) (s : DistState) :
    ∃ cs, Run (launch d w) ((launch d w).initial s) cs (ended d w s) := by
  obtain ⟨_,past⟩ := fenceTurn d w s
  have mid := append past (append (announceTurn d w s) (waitTurn d w s))
  have writeF : step (launch d w) (returned d w s) (.agent writer) (retire (returned d w s) writer) := by
    apply retireStep (pc := putsCount d + 6)
    · simp [returned,announced,fired,opening,show writer ≠ reader by decide]
    · cases d <;> rfl
  have readF : step (launch d w) (retire (returned d w s) writer) (.agent reader) (ended d w s) := by
    apply retireStep (pc := 1)
    · simp [retire,returned,fired,opening,show reader ≠ writer by decide]
    · rfl
  exact ⟨_,append mid (.cons writeF (.cons readF (.nil _)))⟩
private theorem noActors (d : Bool) (w : CellWrites) (s : DistState) (a : Agent) : (ended d w s).pc a = none := by
  by_cases wr : a = writer <;> by_cases rd : a = reader <;> cases d <;>
    simp [ended,retire,returned,announced,secondReturn,secondArrival,fenced,beforeFence,firstReturn,firstArrival,localStep,fired,opening,snapshot,Launch.initial,launch,wr,rd,show writer ≠ reader by decide]
private theorem payloadFrom {d : Bool} {w : CellWrites} (s : Config Nat)
    (queue : s.pending = extra d ++ [dataO d]) :
    step (launch d w) s (.delivery 5) (engine w s (dataO d) (extra d)) := by
  rw [← List.append_nil (extra d)]
  apply engineStep s (dataO d) (extra d) []
  · exact queue
  · rfl
  · cases d <;> simp [extra,headerO,headerPut]
  · intro k p m h; cases d <;> simp [dataO,dataPut,Event.accesses,Bump.accesses] at h
    all_goals rcases h with h|h|h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> exact ⟨trivial,Or.inr rfl⟩
  · intro k p m h; cases d <;> simp [extra,dataO,dataPut,Event.accesses,Bump.accesses,headerO,headerPut] at *
    all_goals rcases h with h|h|h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> decide
private theorem headerFrom {w : CellWrites} (s : Config Nat) (queue : s.pending = [headerO]) :
    step (launch Bool.true w) s (.delivery 7) (engine w s headerO []) := by
  apply engineStep s headerO [] [] queue rfl (by simp)
  · intro k p m h; simp [headerO,headerPut,Event.accesses,Bump.accesses] at h
    rcases h with h|h|h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> exact ⟨trivial,Or.inr rfl⟩
  · simp
private theorem payloadStep (d : Bool) (w : CellWrites) (s : DistState) :
    step (launch d w) (ended d w s) (.delivery 5) (firstDelivery d w s) := by
  apply payloadFrom
  cases d <;> rfl
private theorem headStep (w : CellWrites) (s : DistState) :
    step (launch Bool.true w) (firstDelivery Bool.true w s) (.delivery 7) (engine w (firstDelivery Bool.true w s) headerO []) := headerFrom _ rfl
/-- An actual completing schedule with the peer EQ2 returning before engine drain. -/
theorem completes (d : Bool) (w : CellWrites) (s : DistState) : ∃ cs f, Run (launch d w) ((launch d w).initial s) cs f ∧ Complete f := by
  obtain ⟨_,r⟩ := endedRun d w s
  cases d
  · exact ⟨_,_,append r (.cons (payloadStep _ _ _) (.nil _)),noActors _ _ _,by simp [firstDelivery,engine,extra]⟩
  · exact ⟨_,_,append r (.cons (payloadStep _ _ _) (.cons (headStep _ _) (.nil _))),noActors _ _ _,by simp [engine]⟩
open private communicationInput sourceCase from tests.lean.dist.Tutorial04Repaired
open VeriTile.Tests.FetchAddObservation (putCellWrites)
private def count (s e : Nat) : Nat := if s = 0 ∧ e < 2 then 1 else 0
private def layout := HostLayout.slotted 2 1 4 count

/-- Discharge the universal premises with the actual scalar values staged by
both repaired quoted source bodies, the first-round distinct flag, and a
completed two-CTA schedule. The saved receiver word starts at seven. -/
theorem source_readback (d : Bool) : ∃ cs f,
    Run (launch d putCellWrites) ((launch d putCellWrites).initial (communicationInput d)) cs f ∧ Complete f ∧
    Occurrence.issued reader poll ∈ f.history ∧
    f.mem.cell (addr 1 "dst" (if d then 0 else 6)) = .of .bf16 (some 9) ∧
    f.mem.cell (addr 1 "dst" ((if d then 0 else 6)+1)) = .of .bf16 (some 11) ∧
    (d = Bool.true → f.mem.cell (addr 1 "splits_dst" 0) = .of .int 1 ∧ f.mem.cell (addr 1 "splits_dst" 1) = .of .int 1) ∧
    (d = Bool.true → Delivered.On layout [(0,1)] (@Delivered.tensor 2 2 (communicationInput d) "src") (Delivered.tensor f.mem "dst")) ∧
    (d = Bool.true → ∀ j : Fin 2, HostLayout.hostPacked 1 4 0 (Delivered.headerRead f.mem) (@Delivered.tensor 2 2 f.mem "dst") 1 (0,j) =
      (@Delivered.tensor 2 2 (communicationInput d) "src") 0 (1,j)) := by
  obtain ⟨cs,f,run,done_⟩ := completes d putCellWrites (communicationInput d)
  have fresh : ((communicationInput d).cell flag).readAs .nat ≠ some 2 := by change (some 0 : Option Nat) ≠ some 2; decide
  obtain ⟨_,eq,payload,head_⟩ := Completed.completed_route d _ _ fresh run done_
  refine ⟨cs,f,run,done_,eq,?_,?_,?_,?_,?_⟩
  · refine (payload 0).trans ?_
    have h := (Repaired.source_payload (!d) Bool.false Bool.false).1
    cases d <;> exact congrArg (fun q => q.getD (SignalBeforeDelivery.bf16Cell 7)) h
  · refine (payload 1).trans ?_
    have h := (Repaired.source_payload (!d) Bool.false Bool.false).2.1
    cases d <;> exact congrArg (fun q => q.getD (SignalBeforeDelivery.bf16Cell 7)) h
  · rintro rfl
    have h := Repaired.source_header Bool.false Bool.false Bool.false
    exact ⟨(head_ rfl 0).trans (congrArg (fun q => q.getD (SignalBeforeDelivery.bf16Cell 7)) h.1),
      (head_ rfl 1).trans (congrArg (fun q => q.getD (SignalBeforeDelivery.bf16Cell 7)) h.2.1)⟩
  · rintro rfl; exact Completed.completed_s7 Bool.true _ _ fresh run done_ layout (by decide) (by decide) (by decide)

  · rintro rfl j
    have staged : (communicationInput Bool.true).cell (addr 0 "splits_src" 2) = .of .int 1 :=
      congrArg (fun q => q.getD (SignalBeforeDelivery.bf16Cell 7)) (Repaired.source_header Bool.false Bool.false Bool.false).1
    exact Completed.dispatch_packed _ _ fresh (by rw [staged]; rfl) run done_ j

/-- The combine source fixture has prefix [0,1,2] and return offset 3.
This explicit prior header realizes those inputs through the actual host layout. -/
theorem combine_source_layout :
    let header := fun (_ field : Nat) => if field = 3 then 3 else 1
    ∃ cs f, Run (launch Bool.false putCellWrites) ((launch Bool.false putCellWrites).initial (communicationInput Bool.false)) cs f ∧
      Complete f ∧ Delivered.On (HostLayout.combine 2 1 0 header) [(0,1)]
        (HostLayout.hostPacked 1 4 0 header (@Delivered.tensor 2 2 (communicationInput Bool.false) "src")) (Delivered.tensor f.mem "dst") := by
  obtain ⟨cs,f,run,done_⟩ := completes Bool.false putCellWrites (communicationInput Bool.false)
  exact ⟨cs,f,run,done_,Completed.combine_packed _ _ (by change (some 0 : Option Nat) ≠ some 2; decide) _ rfl rfl rfl run done_⟩

#axiomsClean combine_source_layout
/-- Without round freshness the genuine EQ can read a matching old signal
before either actor has issued any payload transfer. -/
theorem stale_signal_permits_initial_eq :
    let stale := putCellWrites.put (communicationInput Bool.true) flag (.of .nat 2)
    let initial := (launch Bool.true putCellWrites).initial stale
    initial.pending = [] ∧ Fire (launch Bool.true putCellWrites) initial.toMachine poll stale [] (some (.of .nat 2)) := by
  refine ⟨rfl, Fire.wait _ _ _ _ _ 2 ?_ rfl⟩
  simp only [Machine.count?,Launch.initial,putCellWrites.read_same]
  rfl

/-- Replacing EQ by GE also changes the launch contract. An old three differs
from this round's two, yet GE2 is already enabled before the first transfer. -/
theorem older_larger_word :
    let stale := putCellWrites.put (communicationInput Bool.true) flag (.of .nat 3)
    let initial := (launch Bool.true putCellWrites).initial stale
    (stale.cell flag).readAs .nat ≠ some 2 ∧
    (∀ m os ret, ¬ Fire (launch Bool.true putCellWrites) initial.toMachine poll m os ret) ∧
    Fire (launch Bool.true putCellWrites) initial.toMachine
      ⟨readerLane,.wait (.word flag) .ge 2 (.shmem .acquire),.noValue⟩ stale [] (some (.of .nat 3)) := by
  have actual : ((putCellWrites.put (communicationInput Bool.true) flag (.of .nat 3)).cell flag).readAs .nat = some 3 := by rw [putCellWrites.read_same]; rfl
  refine ⟨by rw [actual]; decide,?_,Fire.wait _ _ _ _ _ 3 actual (by change 2 ≤ 3; decide)⟩
  intro m os ret fire_
  cases fire_ with
  | wait _ _ _ _ _ n read enabled =>
    change n = 2 at enabled
    have h := actual.symm.trans (enabled ▸ read)
    contradiction

#axiomsClean older_larger_word
#axiomsClean stale_signal_permits_initial_eq
#axiomsClean completes
#axiomsClean source_readback
#print_trust_assumptions source_readback
end
end VeriTile.Tests.Tutorial04Completed
