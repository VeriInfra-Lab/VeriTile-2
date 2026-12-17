import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveAgreement
import bench.dist.moe.all_to_all_single_2d.Proofs.SenderJudgment

/-! #1472. For each completed D1 grid execution, run the compiled
receivers on its final receive slots. This does not insert extra
receiver events into the distributed history. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist Layout

set_option maxHeartbeats 1200000
set_option maxRecDepth 16000

open SingleCall

theorem replay (p : Params) (sms rows cols : Nat) (active : 0 < sms)
    (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < rows) (wide : p.H ≤ cols)
    (limit : (p.W*p.M + rows - 1) * p.H < 2^31)
    (w : CellWrites) (m : DistState) (fresh : FreshMidMarkers p.W m)
    (order : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := Sender.launch p sms w (Sender.ready_all p sms small fit)
    CanCompleteFromEveryPrefix l (Staging.ready p m) ∧ Completes l (Staging.ready p m) ∧
    ImplementsAll l (Staging.ready p m) (fun f =>
      Unpacked p rows cols f.mem (tensor (H := p.H) m "input_tensor")) := by
  obtain ⟨extend,done,safe,post⟩ :=
    Sender.compiled_staged p sms active small fit cap width w m fresh order
  refine ⟨extend,done,safe,?_⟩
  intro cs f run complete
  exact compact (shapes pos width wide small cap limit) f.mem _ (post cs f run complete).2

#axiomsClean replay
/--
info: Trust assumptions used by replay:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions replay

end VeriTile.Bench.MoeAllToAllSingle2D.Receive
