import bench.dist.moe.all_to_all_single_2d.Proofs.StageCopyOrder
import bench.dist.moe.all_to_all_single_2d.Proofs.StageSenderOrder
import bench.dist.moe.all_to_all_single_2d.Proofs.StageReleaseOrder
import bench.dist.moe.all_to_all_single_2d.Proofs.SenderRoutes

/-! #1472. In the staged D1 launch, recover the five cuts from
an actual delivery, even when other ranks have yet to stage. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)
open Staging (handoff)

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule}
  {f : Config PC}


/-- Every delivery has an actual local staging, release, successful
acquire, and initiation in this history. Only the source marker must be fresh. -/
theorem staged_delivery_cuts (run : Run (prepend p (Grid.launch p sms w))
    ((prepend p (Grid.launch p sms w)).initial init) cs f)
    {s pid : Fin p.W} {t : Transfer} {issue delivery : Nat}
    (seen : f.history[delivery]? = some (.delivered (sendAgentOf s pid) t issue))
    (fresh : (init.cell (book s).word).readAs .nat = some 0) :
    ∃ stage rel acq, Cuts p s pid t f.history stage rel acq issue delivery := by
  obtain ⟨_,_,_,idlt,put⟩ := staged_delivery_origin run seen
  obtain ⟨acq,ai,wait⟩ := staged_sender_before (s := s) (pid := pid) run put
  have inv := staged_marker_inv run s fresh
  obtain ⟨rel,ra,release⟩ := inv.beforeWait pid acq wait
  obtain ⟨stage,sr,copy⟩ := staged_copy_before (s := s) run release
  exact ⟨stage,rel,acq,copy,release,wait,put,seen,⟨sr,ra,ai,idlt⟩,
    fun x hx => inv.adds x (List.mem_of_mem_take hx)⟩

/-- Compiled sender route table, aggregate receiver. The existing B3(b)
contract suffices for the stage-to-delivery HB edge on each address.
No global prefix order, completion or receiver access is assumed. -/
theorem compiled_delivery_order (pos : 0 < sms) (small : p.W ≤ 2^31)
    (fit : ∀ s, p.totalSend s < 2^31) (ok : Sender.Ready p sms)
    (run : Run (prepend p (Sender.launch p sms w ok))
      ((prepend p (Sender.launch p sms w ok)).initial init) cs f)
    {s pid : Fin p.W} {t : Transfer} {issue delivery : Nat}
    (seen : f.history[delivery]? = some (.delivered (sendAgentOf s pid) t issue))
    (fresh : (init.cell (book s).word).readAs .nat = some 0)
    (order : Assumption.same_rank_current_stream_order (handoff s pid)) :
    ∃ stage rel acq, Cuts p s pid t f.history stage rel acq issue delivery ∧
      ∀ q, HB (prepend p (Sender.launch p sms w ok)) f.history q stage delivery := by
  rw [Sender.launch_all p sms w pos small fit ok] at run ⊢
  obtain ⟨stage,rel,acq,cuts⟩ := staged_delivery_cuts (s := s) (pid := pid) run seen fresh
  exact ⟨stage,rel,acq,cuts,ordered_put run cuts fresh order⟩

#axiomsClean staged_delivery_cuts
/--
info: Trust assumptions used by staged_delivery_cuts:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_delivery_cuts

#axiomsClean compiled_delivery_order
/--
info: Trust assumptions used by compiled_delivery_order:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions compiled_delivery_order

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
