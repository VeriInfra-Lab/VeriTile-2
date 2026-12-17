import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFault
import tests.lean.dist.D1StageGrid
import tests.lean.dist.D1ReceiverProgress

/-! D1 #1472. The first sender attempts its acquire before any copy.
Zero blocks it without fault. A completion actually fires that acquire. -/

namespace VeriTile.Tests.D1MixedFault
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout StagedPrefix SingleCall Receive.Distributed
open Staging (book)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b first cap fits initial from tests.lean.dist.D1SenderRoutes
open private init base from tests.lean.dist.D1StageGrid
open private fired from tests.lean.dist.D1ReceiverProgress

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000


theorem sender_first :
    let l := Combined.launch five 1024 2 base
    let u := l.initial init
    let w := sendAgentOf a first
    let e : Emission := ⟨w,(book a).acquire,.noValue⟩
    ∃ v ys g, Run l u [.agent w] v ∧
      v.pc w = some (.waiting e [] (fun _ => .proxy 0)) ∧
      (∀ m os x, ¬ Fire l v.toMachine e m os x) ∧ ¬ Fault l v ∧
      Run l v ys g ∧ Complete g ∧ Occurrence.issued w e ∈ g.history ∧
      g.mem.cell (recvAddr b 14) = .of .bf16 (some 90) ∧
      ((g.mem.cell (outAddr b 12)).readAs .bf16).join.getD 0 = 90 := by
  intro l u w e
  have fresh (r : Fin five.W) : (init.cell (book r).word).readAs .nat = some 0 := rfl
  have mid : FreshMidMarkers five.W init := by
    intro r
    change Fin 5 at r
    fin_cases r <;> rfl
  let v : Config PC := { u with
    history := u.history ++ [.segment w ∅ ∅]
    pc := Function.update u.pc w (some (.waiting e [] (fun _ => .proxy 0))) }
  have mv : step l u (.agent w) v := by
    unfold v u l base
    rw [Sender.launch_all five 2 putCellWrites (by decide) (by decide) fits]
    exact step.segment (a := w) (pc := PC.copyAcquire) (seg := idleSeg w)
      (mem := init) rfl rfl rfl (fun _ h => by simp [idleSeg] at h) rfl
  have run := Run.cons mv (.nil _)
  obtain ⟨ok,ys,g,tail,done,out⟩ := Combined.Mixed.extend five 2 1024 2 putCellWrites
    (by decide) (by decide) fits cap (by decide) (by decide) (by decide) (by decide)
    init fresh mid _ _ run
  have wait : v.pc w = some (.waiting e [] (fun _ => .proxy 0)) := by simp [v]
  refine ⟨v,ys,g,run,wait,fun _ _ _ => no_acquire_zero (f := v) a first rfl,
    ok,tail,done,fired tail wait (done.1 _),?_,?_⟩
  · exact out.slot a b 0 (by decide) ⟨0,by decide⟩
  · simpa [tensor,Params.compactLayout,Params.recvOffset,Params.sendOffset,prefixSum,
      outAddr,five,a,b,init,initial] using out.compact a b 0 (by decide) ⟨0,by decide⟩

#axiomsClean sender_first
/--
info: Trust assumptions used by sender_first:
  none
-/
#guard_msgs in
#print_trust_assumptions sender_first

end VeriTile.Tests.D1MixedFault
