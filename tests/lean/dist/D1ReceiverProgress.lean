import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFault
import tests.lean.dist.D1ReceiverSchedules

/-! #1472. Select the receiver before its sender. Its marker wait
cannot fire at this cut, but the prefix is fault-free and extends to
a complete history containing the actual acquire and correct output. -/

namespace VeriTile.Tests.D1ReceiverProgress
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout SingleCall Receive.Distributed
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b fits cap initial fresh from tests.lean.dist.D1SenderRoutes
open private launch5 from tests.lean.dist.D1ReceiverSchedules

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

private theorem fired {l : Launch PC} {f g : Config PC} {cs : Schedule}
    {w : Agent} {x : Emission} {k : List (Option MemCell) → PC}
    (run : Run l f cs g) (pc : f.pc w = some (.waiting x [] k)) (done : g.pc w = none) :
    Occurrence.issued w x ∈ g.history := by
  induction run with
  | nil => rw [pc] at done; contradiction
  | @cons u v z c xs first rest ih =>
    cases first with
    | deliver => exact ih pc done
    | @segment y q seg m hit =>
      have ne : w ≠ y := by intro e; rw [← e,pc] at hit; cases hit
      apply ih _ done
      simp only [Function.update_of_ne ne,pc]
    | @fire y h t cont final vs hit own group =>
      by_cases eq : w = y
      · subst y
        rw [pc] at hit
        cases hit
        cases group with
        | cons _ _ _ _ tail =>
          cases tail
          obtain ⟨more,hist⟩ := rest.history_ext
          rw [hist]
          exact List.mem_append_left _ (List.mem_append_right _ (by simp))
      · apply ih _ done
        simp only [Function.update_of_ne eq,pc]

private def waitB : Emission := ⟨worker b a,(HostBarrier.midBook b).acquire,.noValue⟩

private theorem blocked (l : Launch PC) (f : Machine)
    (zero : (f.mem.cell (HostBarrier.midMarker b)).readAs .nat = some 0) :
    ∀ m os v, ¬ Fire l f waitB m os v := by
  intro m os v ev
  unfold waitB at ev
  cases ev with
  | wait _ _ _ _ _ old read enabled =>
    change (f.mem.cell (HostBarrier.midMarker b)).readAs .nat = some old at read
    rw [zero] at read
    cases read
    exact Nat.not_succ_le_zero _ enabled

theorem early :
    ∃ f, Run launch5 (launch5.initial (Staging.ready five initial)) [.agent (worker b a)] f ∧
      f.pc (worker b a) = some (.waiting waitB [] (fun _ => .copyAll)) ∧
      (∀ m os v, ¬ Fire launch5 f.toMachine waitB m os v) ∧ ¬ Fault launch5 f ∧
      f.mem.cell (outAddr b 12) = .of .bf16 (some 7) ∧
      ∃ ys g, Run launch5 f ys g ∧ Complete g ∧
        Occurrence.issued (worker b a) waitB ∈ g.history ∧
        ((g.mem.cell (outAddr b 12)).readAs .bf16).join.getD 0 = 90 := by
  let m := Staging.ready five initial
  let u := launch5.initial m
  let w := worker b a
  let f : Config PC := { u with
    history := [.segment w ∅ ∅]
    pc := Function.update u.pc w (some (.waiting waitB [] (fun _ => .copyAll))) }
  have start : u.pc w = some (.ready .copyAcquire) := by
    simp [u,w,Launch.initial,launch5,start_worker]
  have mv : step launch5 u (.agent w) f := by
    have prog : launch5.program w = program five 1024 2 b a := program_worker _
    have st := step.segment (l := launch5) (s := u) (a := w) (seg := idleSeg w) (mem := m)
      start (by rw [prog];rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl
    rw [prog] at st
    exact st
  have path := Run.cons mv (.nil _)
  have waiting : f.pc w = some (.waiting waitB [] (fun _ => .copyAll)) := by simp [f]
  obtain ⟨safe,ys,g,tail,done,out⟩ := (Shadow.extend five 2 1024 2 (by decide) (by decide)
    fits cap (by decide) (by decide) (by decide) (by decide) putCellWrites initial fresh).2 _ _ path
  refine ⟨f,path,waiting,?_,safe,?_,ys,g,tail,done,fired tail waiting (done.1 _),?_⟩
  · apply blocked
    change ((Staging.stage five (List.finRange five.W) initial).cell _).readAs .nat = _
    rw [Staging.frame]
    · exact fresh b
    · rintro i _ ⟨k,_,he⟩
      have := congrArg Addr.region he
      simp [HostBarrier.midMarker,sendAddr] at this
  · change (Staging.stage five (List.finRange five.W) initial).cell _ = _
    rw [Staging.frame]
    · rfl
    · rintro i _ ⟨k,_,he⟩
      have := congrArg Addr.region he
      simp [outAddr,sendAddr] at this
  · have h := out.compact a b 0 (by decide) ⟨0,by decide⟩
    simpa [tensor,Params.compactLayout,Params.recvOffset,Params.sendOffset,prefixSum,
      outAddr,five,a,b,initial] using h


#axiomsClean fired
/--
info: Trust assumptions used by fired:
  none
-/
#guard_msgs in
#print_trust_assumptions fired

#axiomsClean blocked
/--
info: Trust assumptions used by blocked:
  none
-/
#guard_msgs in
#print_trust_assumptions blocked

#axiomsClean early
/--
info: Trust assumptions used by early:
  none
-/
#guard_msgs in
#print_trust_assumptions early

end VeriTile.Tests.D1ReceiverProgress
