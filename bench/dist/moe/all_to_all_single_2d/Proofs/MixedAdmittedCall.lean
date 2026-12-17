import bench.dist.moe.all_to_all_single_2d.Proofs.MixedPlans

/-! #1472. State §5.9 admission and the judgments together. Both
physical proxy teams run their own plans on every reachable prefix. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open Shadow (midUse)
open Staging (handoff)

def AdmittedCall (p : Params) (sms : Nat) (l : Launch PC) (start original : DistState) : Prop :=
  l.reach = .ownRank ∧ CanCompleteFromEveryPrefix l start ∧ Completes l start ∧
    ImplementsAll l start (fun g => Output p original g.mem) ∧
    ∀ cs f, Run l (l.initial start) cs f → ∀ r : Fin p.W, Both p.W sms l f.history r

theorem receiver_correct (p : Params) (sms rows cols : Nat) (w : CellWrites)
    (active : 0 < sms) (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < rows) (wide : p.H ≤ cols)
    (limit : (p.W*p.M + rows - 1) * p.H < 2^31)
    (m : DistState)
    (mid : FreshMidMarkers p.W m)
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s)) :
    let l := plug p rows cols (Sender.launch p sms w (Sender.ready_all p sms small fit))
    AdmittedCall p sms l (Staging.ready p m) m := by
  obtain ⟨own,can,done,impl⟩ := Shadow.correct p sms rows cols active small fit cap width pos
    wide limit w m mid order
  refine ⟨own,can,done,impl,?_⟩
  rw [Sender.launch_all p sms w active small fit]
  exact fun _ _ run => receiver_admitted (shapes pos width wide small cap limit) run

theorem combined_correct (p : Params) (sms rows cols : Nat) (w : CellWrites)
    (active : 0 < sms) (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < rows) (wide : p.H ≤ cols)
    (limit : (p.W*p.M + rows - 1) * p.H < 2^31)
    (m : DistState) (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (mid : FreshMidMarkers p.W m)
    (stage : ∀ r i : Fin p.W, i.val < sms →
      Assumption.same_rank_current_stream_order (handoff r i))
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s)) :
    let l := Combined.launch p rows cols (Sender.launch p sms w (Sender.ready_all p sms small fit))
    AdmittedCall p sms l m m := by
  obtain ⟨own,can,done,impl⟩ := correct p sms rows cols w active small fit cap width pos wide
    limit m fresh mid stage order
  refine ⟨own,can,done,impl,?_⟩
  rw [Sender.launch_all p sms w active small fit]
  exact fun _ _ run => combined_admitted (shapes pos width wide small cap limit) fresh run


#axiomsClean receiver_correct
/--
info: Trust assumptions used by receiver_correct:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions receiver_correct

#axiomsClean combined_correct
/--
info: Trust assumptions used by combined_correct:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions combined_correct

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
