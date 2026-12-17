import bench.dist.moe.all_to_all_single_2d.Proofs.MixedAlign
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedLift

/-! #1472. An arbitrary finite interleaving extends to completion.
Every completed execution satisfies the original-input receive and
compact-output specification. This does not establish race freedom. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem execute (p : Params) (sms rows cols : Nat) (w : CellWrites)
    (active : 0 < sms) (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < rows) (wide : p.H ≤ cols)
    (limit : (p.W*p.M + rows - 1) * p.H < 2^31)
    (m : DistState) (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (mid : FreshMidMarkers p.W m) :
    let l := Combined.launch p rows cols (Sender.launch p sms w (Sender.ready_all p sms small fit))
    l.reach = .ownRank ∧ SoundLaunch l ∧ CanCompleteFromEveryPrefix l m ∧
      (∀ cs f, Run l (l.initial m) cs f → Complete f → Output p m f.mem) := by
  rw [Sender.launch_all p sms w active small fit]
  have safe := shapes pos width wide small cap limit
  refine ⟨rfl,Combined.sound cap width safe,?_,?_⟩
  · intro cs f run
    obtain ⟨_,g,reach,rel⟩ := project safe fresh run
    obtain ⟨_,v,stagingRun,syn⟩ := align safe reach rel
    have markers : FreshMidMarkers p.W (Staging.ready p m) := by
      intro r
      unfold Staging.ready
      rw [Staging.frame]
      · exact mid r
      · rintro i _ ⟨k,_,he⟩
        have := congrArg Addr.region he
        simp [midMarker,sendAddr] at this
    obtain ⟨_,z,path,done⟩ := Shadow.progress cap safe markers _ g reach
    obtain ⟨_,u,tail,last⟩ := lift_run safe reach syn path
    exact ⟨_,u,chain stagingRun tail,last.complete done⟩
  · intro cs f run done
    obtain ⟨_,g,reach,rel⟩ := project safe fresh run
    have post := (Shadow.compiled p sms rows cols active small fit cap width pos wide limit w m mid).2.2
    rw [Sender.launch_all p sms w active small fit] at post
    exact transfer_output rel.same (post _ g reach (complete rel done))


#axiomsClean execute
/--
info: Trust assumptions used by execute:
  none
-/
#guard_msgs in
#print_trust_assumptions execute

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
