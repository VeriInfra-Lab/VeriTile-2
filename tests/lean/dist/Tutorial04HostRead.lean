import bench.dist.tutorials.T04.Proofs.HostReadPoint
import tests.lean.dist.Tutorial04Prepared
import bench.dist.tutorials.T04.Proofs.QuietHost

namespace VeriTile.Tests.Tutorial04HostRead
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T04 SignalBeforeDelivery HostReadPoint
open private cellAt Values.tickets everyValues parts from bench.dist.tutorials.T04.Proofs.Completed
open private communicationInput from tests.lean.dist.Tutorial04Repaired
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Tests.Tutorial04Completed

/-- Apply the signed host read to an actually run, drained two-PE transfer in each source mode.
The named observation cell is written and read back, with 9 and 11 distinguished by offset.
For dispatch both int32 header locations are independently read as 1. -/
theorem signed_hosts (d : Bool) : ∃ cs s,
    Run (launch d putCellWrites) ((launch d putCellWrites).initial (communicationInput d)) cs s ∧
    (∀ i : Fin 2, ∃ f, step (hostLaunch putCellWrites (cellAt d Bool.false Bool.true i))
      (attach putCellWrites (cellAt d Bool.false Bool.true i) s.toMachine) (.agent proxy) f ∧
      f.mem.cell observation = .of .bf16 (some (if i = 0 then 9 else 11))) ∧
    (d = Bool.true → ∀ i : Fin 2, ∃ f, step (hostLaunch putCellWrites (cellAt d Bool.true Bool.true i))
      (attach putCellWrites (cellAt d Bool.true Bool.true i) s.toMachine) (.agent proxy) f ∧
      f.mem.cell observation = .of .int 1) := by
  obtain ⟨cs,s,run,done_,eq,p0,p1,hdr,_⟩ := source_readback d
  have fresh : ((communicationInput d).cell flag).readAs .nat ≠ some 2 := by change (some 0 : Option Nat) ≠ some 2; decide
  have queue : s.pending = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro o member
    obtain ⟨h,desc,_⟩ := Values.tickets (everyValues run) o member
    have bound := done_.2 o member
    rw [desc,(parts d h).2.2.1] at bound; contradiction
  refine ⟨cs,s,run,?_,?_⟩
  · intro i
    obtain ⟨f,read_,_⟩ := observe_drained Bool.false i rfl fresh (by intro e; cases e) run eq queue
    refine ⟨f,read_,(observed read_).2.trans ?_⟩
    fin_cases i <;> first | exact p0 | exact p1
  · rintro rfl i
    obtain ⟨f,read_,_⟩ := observe_drained Bool.true i rfl fresh (fun _ => rfl) run eq queue
    refine ⟨f,read_,(observed read_).2.trans ?_⟩
    fin_cases i <;> first | exact (hdr rfl).1 | exact (hdr rfl).2

#axiomsClean signed_hosts
#print_trust_assumptions signed_hosts

/-- The original compiled K6 source provides each input; both actual runs start from
the associated PE0/pid1 communication fixture. The signed 512-thread quiet group fires
before exit GE2 and the SET. After the matching EQ2 the host proxy records the selected word. -/
theorem protected_host (d h : Bool) (i : Fin 2) (active : h = Bool.true → d = Bool.true) :
    let init := communicationInput d
    let l := SignalBeforeDelivery.launch d putCellWrites
    let p := cellAt d h Bool.true i
    l.reach = .global ∧ ∃ cs s q g rest mid f,
      Run l (l.initial init) cs s ∧
      step l (QuietHost.atQuiet d s) (.agent writer) g ∧ g.toMachine = q ∧
      Run (QuietHost.launch putCellWrites p) (QuietHost.enter putCellWrites p q) rest mid ∧
      Occurrence.issued writer (atPhase 2) ∈ mid.history ∧ Occurrence.issued writer notify ∈ mid.history ∧
      Occurrence.issued proxy poll ∈ mid.history ∧
      step (QuietHost.launch putCellWrites p) mid (.agent proxy) f ∧
      f.mem.cell observation = (if h then .of .int 1 else .of .bf16 (some (if i = 0 then 9 else 11))) := by
  dsimp only
  obtain ⟨cs,s,run,place,_,one,done_,_⟩ := VeriTile.Tests.Tutorial04Prepared.prepared d putCellWrites (communicationInput d)
  have fresh : ((communicationInput d).cell flag).readAs .nat ≠ some 2 := by change (some 0 : Option Nat) ≠ some 2; decide
  obtain ⟨q,vs,xs,mid,f,wait_,rest,ge,set,eq,read_,value⟩ := QuietHost.read_witness h i fresh active run place one done_
  obtain ⟨g,quiet_,mem,_⟩ := QuietHost.quiet_step wait_
  refine ⟨rfl,cs,s,q,g,xs,mid,f,run,quiet_,mem,rest,ge,set,eq,read_,value.trans ?_⟩
  cases h with
  | «false» =>
    have input := Repaired.source_payload (!d) Bool.false Bool.false
    fin_cases i <;> cases d
    all_goals first
      | exact congrArg (fun q => q.getD (bf16Cell 7)) input.1
      | exact congrArg (fun q => q.getD (bf16Cell 7)) input.2.1
  | «true» =>
    have dd := active rfl; subst d
    have header_ := Repaired.source_header Bool.false Bool.false Bool.false
    fin_cases i
    · exact congrArg (fun q => q.getD (bf16Cell 7)) header_.1
    · exact congrArg (fun q => q.getD (bf16Cell 7)) header_.2.1

#axiomsClean protected_host
#print_trust_assumptions protected_host

end VeriTile.Tests.Tutorial04HostRead
