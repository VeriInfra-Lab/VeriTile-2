import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedExecution
import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedSound
import tests.lean.dist.D1StageGrid
import tests.lean.dist.D1ReceiverProgress

/-! D1 #1472. Stage the five ranks in reverse order. After retirement,
start a real receiver before sending and extend the blocked prefix. -/

namespace VeriTile.Tests.D1Combined
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout StagedPrefix SingleCall Receive.Distributed
open Staging (book)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b first cap fits initial from tests.lean.dist.D1SenderRoutes
open private init base ranks from tests.lean.dist.D1StageGrid
open private fired blocked waitB from tests.lean.dist.D1ReceiverProgress

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

theorem stage_to_worker :
    let l := Combined.launch five 1024 2 base
    let u := Combined.cut five 2 1024 2 putCellWrites init ranks
    SoundLaunch l ∧ init.cell (sendAddr a 20) = .of .bf16 (some 7) ∧
    u.mem.cell (sendAddr a 20) = .of .bf16 (some 90) ∧
    u.history.length = 35 ∧
    (∀ xs z, Run l u xs z → Choice.delivery 34 ∉ xs) ∧
    ∃ v ys g, Run l u [.agent (worker b a)] v ∧
      (∀ m os x, ¬ Fire l v.toMachine waitB m os x) ∧
      Run l v ys g ∧ Run l (l.initial init) (Combined.setup 2 ranks ++ .agent (worker b a) :: ys) g ∧
      Complete g ∧ g.history[21]? = some (.issued (sendAgentOf a first)
        ⟨sendAgentOf a first,(book a).acquire,.noValue⟩) ∧
      Occurrence.issued (worker b a) waitB ∈ g.history ∧
      g.mem.cell (recvAddr b 14) = .of .bf16 (some 90) ∧
      ((g.mem.cell (outAddr b 12)).readAs .bf16).join.getD 0 = 90 ∧
      g.mem.cell (outAddr b 60) = .of .bf16 (some 7) := by
  intro l u
  have fresh (r : Fin five.W) : (init.cell (book r).word).readAs .nat = some 0 := rfl
  have mid : FreshMidMarkers five.W init := by
    intro r
    change Fin 5 at r
    fin_cases r <;> rfl
  obtain ⟨start,_,cont⟩ := Combined.execute five 2 1024 2 putCellWrites (by decide) (by decide)
    fits cap (by decide) (by decide) (by decide) (by decide) init fresh mid ranks
    (by simp [ranks,List.nodup_finRange]) (by simp [ranks])
  have sound : SoundLaunch l := by
    unfold l base
    rw [Sender.launch_all five 2 putCellWrites (by decide) (by decide) fits]
    exact Combined.sound cap (by decide) (Receive.shapes (by decide) (by decide)
      (by decide) (by decide) cap (by decide))
  have word : u.mem.cell (sendAddr a 20) = .of .bf16 (some 90) :=
    staged_input five putCellWrites ranks init a (by simp [ranks]) (off := 20) (by decide)
  let w := worker b a
  let v : Config PC := { u with
    history := u.history ++ [.segment w ∅ ∅]
    pc := Function.update u.pc w (some (.waiting waitB [] (fun _ => .copyAll))) }
  have pc : u.pc w = some (.ready .copyAcquire) := by
    simp [u,Combined.cut,resume,Launch.initial,w,start_worker]
  have mv : step l u (.agent w) v := by
    have prog : l.program w = program five 1024 2 b a := by
      simp [l,Combined.launch,w,decode_worker]
    have st := step.segment (l := l) (s := u) (a := w) (seg := idleSeg w) (mem := u.mem)
      pc (by rw [prog];rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl
    rw [prog] at st
    exact st
  have firstStep := Run.cons mv (.nil _)
  obtain ⟨ys,g,tail,done⟩ := (cont _ _ firstStep).2.1
  have rest := Run.cons mv tail
  have out := (cont _ _ rest).2.2 done
  have waiting : v.pc w = some (.waiting waitB [] (fun _ => .copyAll)) := by simp [v]
  refine ⟨sound,rfl,word,rfl,?_,v,ys,g,firstStep,?_,tail,run_then start rest,done,?_,
    fired tail waiting (done.1 _),?_,?_,out.frame b 60 (by decide)⟩
  · intro xs z run hit
    have le : 35 ≤ 34 := (cont xs z run).1 _ hit
    omega
  · exact blocked l v.toMachine (Combined.middle five putCellWrites ranks init mid b)
  · obtain ⟨more,eq⟩ := rest.history_ext
    rw [eq,List.getElem?_append_left (show 21 < u.history.length from (by change 21 < 35; decide))]
    rfl
  · exact out.slot a b 0 (by decide) ⟨0,by decide⟩
  · simpa [tensor,Params.compactLayout,Params.recvOffset,Params.sendOffset,prefixSum,
      outAddr,five,a,b,init,initial] using out.compact a b 0 (by decide) ⟨0,by decide⟩

#axiomsClean stage_to_worker
/--
info: Trust assumptions used by stage_to_worker:
  none
-/
#guard_msgs in
#print_trust_assumptions stage_to_worker

end VeriTile.Tests.D1Combined
