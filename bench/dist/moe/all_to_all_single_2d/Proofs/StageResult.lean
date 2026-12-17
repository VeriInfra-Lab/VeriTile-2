import bench.dist.moe.all_to_all_single_2d.Proofs.StageReplay
import bench.dist.moe.all_to_all_single_2d.Proofs.GridPost

/-! D1 #1472. Readback from the same execution as the stage and acquires.
This simulation covers grid suffixes following the serial staging prefix. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall

variable {h : History} {p : Params} {l : Launch PC} {m : Machine}

open Staging (book)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

theorem resumed_entry {l : Launch PC} {g : Config PC} (hist : g.history = h)
    (empty : g.pending = []) (pc : g.pc = (l.initial g.mem).pc) :
    resume h (l.initial g.mem) = g := by
  cases g with
  | mk machine state =>
    cases machine
    simp only [Launch.initial] at pc
    simp only at hist empty
    subst_vars
    simp [resume,extend,Launch.initial]

theorem input_post {m staged : DistState} {f : Config PC}
    (input : ∀ s : Fin p.W, ∀ off < p.totalSend s * p.H,
      staged.cell (sendAddr s off) = m.cell (regAddr s "input_tensor" off))
    (ok : Post p staged f) :
    AllToAllV p.compactLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "output") ∧
    AllToAllV p.slottedLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "recv_buf") := by
  have sent (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :
      tensor (W := p.W) (H := p.H) staged "send_buf" s (p.sendOffset s d + i, j) =
        tensor (W := p.W) (H := p.H) m "input_tensor" s (p.sendOffset s d + i, j) := by
    have bound : (p.sendOffset s d + i) * p.H + j.val < p.totalSend s * p.H := by
      apply lt_of_lt_of_le _ (Nat.mul_le_mul_right _
        (show p.sendOffset s d + i + 1 ≤ p.totalSend s by
          have := p.sendOffset_add_le_totalSend s d
          omega))
      rw [Nat.succ_mul]
      omega
    simpa [tensor, sendAddr, regAddr] using congrArg
      (fun x : MemCell => (x.readAs .bf16).join.getD 0) (input s _ bound)
  exact ⟨fun s d i hi j => (ok.1 s d i hi j).trans (sent s d i hi j),
    fun s d i hi j => (ok.2.1 s d i hi j).trans (sent s d i hi j)⟩

/-- Every grid run from the memory at this cut can be played after
the prefix. Its original initial memory need not contain the input
in send_buf. The output claims concern completed suffixes. -/
theorem after_stage (p : Params) (sms : Nat) (w : CellWrites)
    (pos : 0 < sms) (cap : p.FitsCapacity) (width : 0 < p.H)
    (m : DistState) (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (mid : FreshMidMarkers p.W m)
    (rs : List (Fin p.W)) (nd : rs.Nodup) (all : ∀ r, r ∈ rs) :
    let base := Grid.launch p sms w
    let l := prepend p base
    let cs := rs.flatMap (rankChoices sms)
    let hs := rs.flatMap (rankHistory p sms)
    ∃ g, Run l (l.initial m) cs g ∧ g.history = hs ∧ FreshMidMarkers p.W g.mem ∧
      ∀ ys f, Run base (base.initial g.mem) ys f →
        Run l (l.initial m) (cs ++ ys.map (shiftChoice hs.length)) (resume hs f) ∧
        (Complete f → Complete (resume hs f) ∧
          AllToAllV p.compactLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "output") ∧
          AllToAllV p.slottedLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "recv_buf")) := by
  intro base l cs hs
  obtain ⟨g,start,hist,empty,_,pc,_,input,frame⟩ := grid_entry p sms w pos m fresh rs nd all
  have clear : FreshMidMarkers p.W g.mem := by
    intro r
    rw [frame _ (by simp [HostBarrier.midMarker,book]),Staging.frame]
    · exact mid r
    · simp [Params.stageSendWrites,sendAddr,HostBarrier.midMarker]
  refine ⟨g,start,hist,clear,?_⟩
  intro ys f suffix
  have lifted := suffix_shift (markers rs sms) (.nil _) suffix
  rw [resumed_entry (l := base) hist empty pc] at lifted
  exact ⟨chain start lifted,fun done => ⟨complete_shift hs done,
    input_post input (Grid.post cap width pos suffix clear done)⟩⟩

#axiomsClean resumed_entry
/--
info: Trust assumptions used by resumed_entry:
  none
-/
#guard_msgs in
#print_trust_assumptions resumed_entry

#axiomsClean input_post
/--
info: Trust assumptions used by input_post:
  none
-/
#guard_msgs in
#print_trust_assumptions input_post

#axiomsClean after_stage
/--
info: Trust assumptions used by after_stage:
  none
-/
#guard_msgs in
#print_trust_assumptions after_stage

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
