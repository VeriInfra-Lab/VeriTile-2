import bench.dist.moe.all_to_all_single_2d.Proofs.MixedEarlyFault
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedOrdinaryFault
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedPendingFault
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedCopyFault

/-! #1472. Execution faults are excluded on every reachable prefix,
including before a rank's input is staged and with live transfers. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem no_fault (pos : 0 < sms) (safe : ∀ d s, Shape p d s rows cols)
    (fresh : ∀ r : Fin p.W, Flag init r 0) (mid : FreshMidMarkers p.W init)
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f) :
    ¬ Fault (Combined.launch p rows cols (Grid.launch p sms w)) f := by
  obtain ⟨_,g,reach,rel⟩ := project safe fresh run
  have markers : FreshMidMarkers p.W (Staging.ready p init) := by
    intro r
    unfold Staging.ready
    rw [Staging.frame]
    · exact mid r
    · rintro i _ ⟨k,_,he⟩
      have := congrArg Addr.region he
      simp [midMarker,sendAddr] at this
  rintro (⟨a,cur,pc,disabled,bad⟩ | ⟨o,ho,fault⟩)
  · rcases rel.pc a with ⟨_,eq,_⟩ | ⟨s,i,q,rfl,start,original,early⟩ | ⟨r,rfl,_⟩
    · have ok := ordinary_ok pos safe reach markers rel eq pc disabled
      cases cur
      · exact ok
      · exact bad ok
    · have ok := early_ok safe reach rel start original early pc disabled
      cases cur
      · exact ok
      · exact bad ok
    · exact disabled (copy_enabled safe reach rel r pc)
  · exact pending_ok safe reach rel o ho fault

/-- An execution-fault and output guarantee for every finite prefix of
the single-call program. Race freedom is a separate requirement. -/
theorem extend (p : Params) (sms rows cols : Nat) (w : CellWrites)
    (active : 0 < sms) (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < rows) (wide : p.H ≤ cols)
    (limit : (p.W*p.M + rows - 1) * p.H < 2^31)
    (m : DistState) (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (mid : FreshMidMarkers p.W m) :
    let l := Combined.launch p rows cols (Sender.launch p sms w (Sender.ready_all p sms small fit))
    ∀ cs f, Run l (l.initial m) cs f →
      ¬ Fault l f ∧ ∃ ys g, Run l f ys g ∧ Complete g ∧ Output p m g.mem := by
  obtain ⟨_,_,progress,post⟩ := execute p sms rows cols w active small fit cap width pos wide
    limit m fresh mid
  dsimp only
  intro cs f run
  obtain ⟨ys,g,tail,done⟩ := progress _ _ run
  refine ⟨?_,ys,g,tail,done,post _ _ (chain run tail) done⟩
  rw [Sender.launch_all p sms w active small fit] at run ⊢
  exact no_fault active (shapes pos width wide small cap limit) fresh mid run


#axiomsClean no_fault
/--
info: Trust assumptions used by no_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions no_fault

#axiomsClean extend
/--
info: Trust assumptions used by extend:
  none
-/
#guard_msgs in
#print_trust_assumptions extend

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
