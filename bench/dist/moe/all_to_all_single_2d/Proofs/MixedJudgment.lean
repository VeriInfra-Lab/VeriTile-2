import bench.dist.moe.all_to_all_single_2d.Proofs.MixedRace

/-! #1472. One call from unstaged input. The result includes all
finite schedules under the two families of local stream contracts. -/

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

theorem correct (p : Params) (sms rows cols : Nat) (w : CellWrites)
    (active : 0 < sms) (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < rows) (wide : p.H ≤ cols)
    (limit : (p.W*p.M + rows - 1) * p.H < 2^31)
    (m : DistState) (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (mid : FreshMidMarkers p.W m)
    (stage : ∀ r i : Fin p.W, i.val < sms →
      Assumption.same_rank_current_stream_order (handoff r i))
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s)) :
    let l := Combined.launch p rows cols (Sender.launch p sms w (Sender.ready_all p sms small fit))
    l.reach = .ownRank ∧ CanCompleteFromEveryPrefix l m ∧ Completes l m ∧
      ImplementsAll l m (fun g => Output p m g.mem) := by
  obtain ⟨scope,sound,can,post⟩ := execute p sms rows cols w active small fit cap width pos
    wide limit m fresh mid
  have ok := extend p sms rows cols w active small fit cap width pos wide limit m fresh mid
  have race := drf (w := w) (shapes pos width wide small cap limit) active cap width
    (init := m) fresh mid stage order
  rw [← Sender.launch_all p sms w active small fit (Sender.ready_all p sms small fit)] at race
  obtain ⟨cs,g,run,done⟩ := can [] _ (.nil _)
  exact ⟨scope,can,⟨cs,g,run,done,race cs g run⟩,
    ⟨sound,race,fun xs f path => (ok xs f path).1⟩,post⟩


#axiomsClean correct
/--
info: Trust assumptions used by correct:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions correct

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
