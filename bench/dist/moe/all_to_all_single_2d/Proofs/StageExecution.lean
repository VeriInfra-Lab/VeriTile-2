import bench.dist.moe.all_to_all_single_2d.Proofs.StageResult
import bench.dist.moe.all_to_all_single_2d.Proofs.StageCovered

/-! D1 #1472. Execute a complete grid after staging. Both observer waits and
their matching deliveries belong to the same execution as the input copy. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall

variable {h : History} {p : Params} {l : Launch PC} {m : Machine}

open Staging (book)

/-- A witness for any permutation of ranks at the staging cut. The
receiver here is the grid's aggregate copy agent for each rank. -/
theorem staged_execution (p : Params) (sms : Nat) (w : CellWrites)
    (pos : 0 < sms) (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H)
    (m : DistState) (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (mid : FreshMidMarkers p.W m)
    (rs : List (Fin p.W)) (nd : rs.Nodup) (all : ∀ r, r ∈ rs) :
    let l := prepend p (Sender.launch p sms w (Sender.ready_all p sms small fit))
    let cs := rs.flatMap (rankChoices sms)
    ∃ ys f, Run l (l.initial m) (cs ++ ys) f ∧ Complete f ∧
      rs.flatMap (rankHistory p sms) <+: f.history ∧
      AllToAllV p.compactLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "output") ∧
      AllToAllV p.slottedLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "recv_buf") ∧
      ∀ s pid d : Fin p.W, pid.val < sms →
        Grid.Covered p sms s pid f.history (midProxyOf d) ∧
        Grid.Covered p sms s pid f.history (trailProxyOf d) := by
  rw [Sender.launch_all p sms w pos small fit]
  obtain ⟨g,_,_,clear,lift⟩ := after_stage p sms w pos cap width m fresh mid rs nd all
  obtain ⟨ys,f,run,done,_⟩ := Grid.extend_to_post (w := w) cap width pos (.nil _) clear
  obtain ⟨history,post⟩ := lift ys f run
  obtain ⟨complete,compact,slotted⟩ := post done
  refine ⟨_,_,history,complete,⟨_,rfl⟩,compact,slotted,?_⟩
  intro s pid d active
  obtain ⟨one,two⟩ := Grid.completed_waits run done s pid d active
  exact ⟨covered_shift (markers rs sms) one,covered_shift (markers rs sms) two⟩

#axiomsClean staged_execution
/--
info: Trust assumptions used by staged_execution:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_execution

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
