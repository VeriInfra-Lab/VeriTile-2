import bench.dist.moe.all_to_all_single_2d.Proofs.MixedAll
import tests.lean.dist.D1StageGrid
import tests.lean.dist.D1ReceiverProgress

/-! D1 #1472. Before any staging, start a receiver for a nonempty
tile. Its initially blocked wait must actually fire on completion. -/

namespace VeriTile.Tests.D1Mixed
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout StagedPrefix SingleCall Receive.Distributed
open Staging (book)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b first cap fits initial from tests.lean.dist.D1SenderRoutes
open private init base from tests.lean.dist.D1StageGrid
open private fired blocked waitB from tests.lean.dist.D1ReceiverProgress

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000


theorem mixed :
    let l := Combined.launch five 1024 2 base
    let u := l.initial init
    l.reach = .ownRank ∧ SoundLaunch l ∧
    ∃ v ys g, Run l u [.agent (worker b a)] v ∧
      v.mem.cell (sendAddr a 20) = .of .bf16 (some 7) ∧
      (∀ m os x, ¬ Fire l v.toMachine waitB m os x) ∧
      Run l v ys g ∧ Run l u (.agent (worker b a) :: ys) g ∧ Complete g ∧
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
  obtain ⟨scope,sound,progress,post⟩ := Combined.Mixed.execute five 2 1024 2 putCellWrites
    (by decide) (by decide) fits cap (by decide) (by decide) (by decide) (by decide) init fresh mid
  let w := worker b a
  let v : Config PC := { u with
    history := u.history ++ [.segment w ∅ ∅]
    pc := Function.update u.pc w (some (.waiting waitB [] (fun _ => .copyAll))) }
  have pc : u.pc w = some (.ready .copyAcquire) := by
    unfold u l base
    rw [Sender.launch_all five 2 putCellWrites (by decide) (by decide) fits]
    simp [Launch.initial,w,Combined.worker_start]
  have mv : step l u (.agent w) v := by
    have prog : l.program w = program five 1024 2 b a := by
      simp [l,Combined.launch,w,decode_worker]
    have st := step.segment (l := l) (s := u) (a := w) (seg := idleSeg w) (mem := u.mem)
      pc (by rw [prog];rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl
    rw [prog] at st
    exact st
  have firstStep := Run.cons mv (.nil _)
  obtain ⟨ys,g,tail,done⟩ := progress _ _ firstStep
  have rest := Run.cons mv tail
  have out := post _ _ rest done
  have waiting : v.pc w = some (.waiting waitB [] (fun _ => .copyAll)) := by simp [v]
  refine ⟨scope,sound,v,ys,g,firstStep,rfl,blocked l v.toMachine (mid b),tail,rest,done,
    fired tail waiting (done.1 _),?_,?_,out.frame b 60 (by decide)⟩
  · exact out.slot a b 0 (by decide) ⟨0,by decide⟩
  · simpa [tensor,Params.compactLayout,Params.recvOffset,Params.sendOffset,prefixSum,
      outAddr,five,a,b,init,initial] using out.compact a b 0 (by decide) ⟨0,by decide⟩

#axiomsClean mixed
/--
info: Trust assumptions used by mixed:
  none
-/
#guard_msgs in
#print_trust_assumptions mixed

end VeriTile.Tests.D1Mixed
