import bench.dist.moe.all_to_all_single_2d.Proofs.MixedJudgment
import tests.lean.dist.D1StageGrid
import tests.lean.dist.D1ReceiverProgress

/-! D1 #1472. Start both a sender and a receiver before any staging.
Both blocked acquires fire in the same completed, race-free execution. -/

namespace VeriTile.Tests.D1MixedRace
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

theorem both_first
    (stage : ∀ r i : Fin five.W, i.val < 2 →
      Assumption.same_rank_current_stream_order (Staging.handoff r i))
    (order : ∀ d s : Fin five.W, Assumption.same_rank_current_stream_order (Shadow.midUse d s)) :
    let l := Combined.launch five 1024 2 base
    let u := l.initial init
    let w := sendAgentOf a first
    let e : Emission := ⟨w,(book a).acquire,.noValue⟩
    ImplementsAll l init (fun g => Output five init g.mem) ∧
    ∃ z ys g, Run l u [.agent w,.agent (worker b a)] z ∧
      (∀ m os x, ¬ Fire l z.toMachine e m os x) ∧
      (∀ m os x, ¬ Fire l z.toMachine waitB m os x) ∧
      ¬ Fault l z ∧ Run l z ys g ∧ Complete g ∧ ¬ DataRace l g.history ∧
      Occurrence.issued w e ∈ g.history ∧ Occurrence.issued (worker b a) waitB ∈ g.history ∧
      g.mem.cell (recvAddr b 14) = .of .bf16 (some 90) ∧
      ((g.mem.cell (outAddr b 12)).readAs .bf16).join.getD 0 = 90 ∧
      g.mem.cell (outAddr b 60) = .of .bf16 (some 7) := by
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
  let r := worker b a
  let z : Config PC := { v with
    history := v.history ++ [.segment r ∅ ∅]
    pc := Function.update v.pc r (some (.waiting waitB [] (fun _ => .copyAll))) }
  have ne : r ≠ w := by
    intro h
    have eq : b.val = a.val := congrArg Agent.rankOf h
    revert eq
    decide
  have pc : v.pc r = some (.ready .copyAcquire) := by
    simp only [v,Function.update_of_ne ne]
    unfold u l base
    rw [Sender.launch_all five 2 putCellWrites (by decide) (by decide) fits]
    simp [Launch.initial,r,Combined.worker_start]
  have next : step l v (.agent r) z := by
    have prog : l.program r = program five 1024 2 b a := by
      simp [l,Combined.launch,r,decode_worker]
    have st := step.segment (l := l) (s := v) (a := r) (seg := idleSeg r) (mem := v.mem)
      pc (by rw [prog];rfl) rfl (fun _ h => by simp [idleSeg] at h) rfl
    rw [prog] at st
    exact st
  have run := Run.cons mv (.cons next (.nil _))
  obtain ⟨_,can,_,all⟩ := Combined.Mixed.correct five 2 1024 2 putCellWrites
    (by decide) (by decide) fits cap (by decide) (by decide) (by decide) (by decide)
    init fresh mid stage order
  obtain ⟨ys,g,tail,done⟩ := can _ _ run
  have path := Run.cons mv (.cons next tail)
  have out := all.2 _ _ path done
  have wait : z.pc w = some (.waiting e [] (fun _ => .proxy 0)) := by
    simp only [z,Function.update_of_ne ne.symm,v,Function.update_self]
  have work : z.pc r = some (.waiting waitB [] (fun _ => .copyAll)) := by simp [z]
  refine ⟨all,z,ys,g,run,fun _ _ _ => no_acquire_zero (f := z) a first rfl,
    blocked l z.toMachine (mid b),all.1.2.2 _ _ run,tail,done,all.1.2.1 _ _ path,
    fired tail wait (done.1 _),fired tail work (done.1 _),?_,?_,out.frame b 60 (by decide)⟩
  · exact out.slot a b 0 (by decide) ⟨0,by decide⟩
  · simpa [tensor,Params.compactLayout,Params.recvOffset,Params.sendOffset,prefixSum,
      outAddr,five,a,b,init,initial] using out.compact a b 0 (by decide) ⟨0,by decide⟩

#axiomsClean both_first
/--
info: Trust assumptions used by both_first:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions both_first

end VeriTile.Tests.D1MixedRace
