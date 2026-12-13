import bench.dist.moe.all_to_all_single_2d.Proofs.Grid

/-! Unsigned D1:177. Stage the input on every PE, then start the abstract
D1 launch from the resulting memory. This is a sequential composition at the
host call boundary. B3(b) selects the local handoff plan separately; this
module does not insert new release or wait steps in the signed S4 history. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Staging
open VeriTile.Dist VeriTile.Triton Layout

theorem input_plain : PlainRegion "input_tensor" := fun _ _ => rfl

/-- One occurrence of the host copy before the sender launch on stream zero. -/
def handoff (r pid : Nat) : CurrentStreamOrder.Use :=
  ⟨⟨r, 0⟩, ⟨HostBarrier.copyAgent r, "all_to_all_single_2d_fixed.py:177", 0⟩,
    ⟨HostBarrier.sendAgent r pid, "all_to_all_single_2d_fixed.py:180", 0⟩,
    0, .queued ⟨r, 0⟩ 1⟩

def book (r : Nat) : CurrentStreamOrder.Bookkeeping :=
  ⟨⟨.global r, "D1.stage.stream", 0⟩, {q | q.region ≠ "D1.stage.stream"},
    [HostBarrier.copyAgent r]⟩

theorem marker_plan (r pid : Nat)
    (order : Assumption.same_rank_current_stream_order (handoff r pid)) :
    CurrentStreamOrder.SourceHandoff (handoff r pid) (book r) ((book r).plan (handoff r pid)) :=
  .pinned order ⟨rfl, by simp [book], by simp [book], by simp [book], by
    intro a ha
    simp [book] at ha
    subst a
    rfl⟩

noncomputable def stage (p : Params) (rs : List (Fin p.W)) (m : DistState) : DistState :=
  rs.foldl (fun acc s => p.stageSendState s "input_tensor" acc) m

theorem run_copies (p : Params) (rs : List (Fin p.W)) (m : DistState) :
    rs.foldlM (fun acc s => (p.stageSendSeg s "input_tensor").run acc) m =
      some (stage p rs m) := by
  induction rs generalizing m with
  | nil => rfl
  | cons r rs ih => exact ih _

theorem frame (p : Params) (rs : List (Fin p.W)) (m : DistState) (q : Addr)
    (outside : ∀ r ∈ rs, q ∉ p.stageSendWrites r) :
    (stage p rs m).cell q = m.cell q := by
  induction rs generalizing m with
  | nil => rfl
  | cons r rs ih =>
    exact (ih _ (fun i hi => outside i (List.mem_cons_of_mem _ hi))).trans
      (p.stageSendState_cell_frame r "input_tensor" m (outside r List.mem_cons_self))

theorem staged (p : Params) (rs : List (Fin p.W)) (m : DistState)
    (s : Fin p.W) (hs : s ∈ rs) {off : Nat} (bound : off < p.totalSend s * p.H) :
    (stage p rs m).cell (sendAddr s off) = m.cell (regAddr s "input_tensor" off) := by
  induction rs generalizing m with
  | nil => cases hs
  | cons r rs ih =>
    change (stage p rs (p.stageSendState r "input_tensor" m)).cell _ = _
    by_cases tail : s ∈ rs
    · rw [ih _ tail]
      apply p.stageSendState_cell_frame
      rintro ⟨k, _, he⟩
      have := congrArg Addr.region he
      simp [regAddr, sendAddr] at this
    · have he : s = r := (List.mem_cons.mp hs).resolve_right tail
      subst r
      refine (frame p rs _ _ ?_).trans (p.stageSendState_cell_hit s input_plain m bound)
      rintro i hi ⟨k, _, hk⟩
      have : s = i := by
        have eq := congrArg Addr.space hk
        simpa [sendAddr, Fin.ext_iff] using eq
      exact tail (this.symm ▸ hi)

noncomputable abbrev ready (p : Params) (m : DistState) := stage p (List.finRange p.W) m

theorem post (p : Params) (m : DistState) (f : Config SingleCall.PC)
    (ok : SingleCall.Post p (ready p m) f) :
    AllToAllV p.compactLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "output") ∧
    AllToAllV p.slottedLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "recv_buf") := by
  have sent (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :
      tensor (W := p.W) (H := p.H) (ready p m) "send_buf" s (p.sendOffset s d + i, j) =
        tensor (W := p.W) (H := p.H) m "input_tensor" s (p.sendOffset s d + i, j) := by
    have bound : (p.sendOffset s d + i) * p.H + j.val < p.totalSend s * p.H := by
      apply lt_of_lt_of_le _ (Nat.mul_le_mul_right _
        (show p.sendOffset s d + i + 1 ≤ p.totalSend s by
          have := p.sendOffset_add_le_totalSend s d
          omega))
      rw [Nat.succ_mul]
      omega
    have eq := staged p _ m s (List.mem_finRange s) bound
    simpa [tensor, sendAddr, regAddr] using congrArg
      (fun x : MemCell => (x.readAs .bf16).join.getD 0) eq
  exact ⟨fun s d i hi j => (ok.1 s d i hi j).trans (sent s d i hi j),
    fun s d i hi j => (ok.2.1 s d i hi j).trans (sent s d i hi j)⟩

/-- All schedules from the fully staged memory. The S7 reference is the
original input tensor, with no premise on the initial send buffer. -/
theorem staged_correct (p : Params) (sms : Nat) (wide : p.W ≤ sms)
    (cap : p.FitsCapacity) (width : 0 < p.H) (w : CellWrites) (m : DistState)
    (fresh : SingleCall.FreshMidMarkers p.W m)
    (order : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val)) :
    let l := Grid.launch p sms w
    CanCompleteFromEveryPrefix l (ready p m) ∧ Completes l (ready p m) ∧
    ImplementsAll l (ready p m) (fun f =>
      AllToAllV p.compactLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "output") ∧
      AllToAllV p.slottedLayout (tensor (H := p.H) m "input_tensor") (tensor f.mem "recv_buf")) := by
  have hf : SingleCall.FreshMidMarkers p.W (ready p m) := by
    intro r
    unfold ready
    rw [frame]
    · exact fresh r
    · rintro i _ ⟨k, _, he⟩
      have := congrArg Addr.region he
      simp [HostBarrier.midMarker, sendAddr] at this
  obtain ⟨_,_,_,_,_,extend,done,imp⟩ := Grid.wide_correct p sms wide cap width w (ready p m) hf order
  exact ⟨extend,done,imp.1,fun cs f run complete => post p m f (imp.2 cs f run complete)⟩

open private inv_of_run proxyCursor_none_iff from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall
open SingleCall

/-- Check the actual events in the completed suffix. Both §5.9 proxies
finish their plans, and the copy CTA consumes the mid-stream marker. -/
def Fired (p : Params) (f : Config PC) : Prop :=
  ∀ r : Fin p.W,
    VeriTile.Dist.HostBarrier.agentEvents (midProxyOf r) f.history = midEvents p.W r.val ∧
    VeriTile.Dist.HostBarrier.agentEvents (trailProxyOf r) f.history = trailEvents p.W r.val ∧
    ∃ i : Nat, f.history[i]? = some (Occurrence.issued (copyAgentOf r)
      ⟨copyAgentOf r, (HostBarrier.midBook r.val).acquire, .noValue⟩)

theorem fired (p : Params) (sms : Nat) (wide : p.W ≤ sms)
    (cap : p.FitsCapacity) (width : 0 < p.H) (w : CellWrites) (m : DistState)
    {cs : Schedule} {f : Config PC}
    (run : Run (Grid.launch p sms w) ((Grid.launch p sms w).initial m) cs f)
    (complete : Complete f) : Fired p f := by
  rw [Grid.launch_wide p sms wide w] at run
  obtain ⟨st, inv⟩ := inv_of_run cap width run
  intro r
  refine ⟨?_, ?_, inv.copyAcqExists r ?_⟩
  · have pc := complete.1 (midProxyOf r)
    rw [inv.pcMid r] at pc
    have done := (proxyCursor_none_iff (by rw [midEvents_length]; exact inv.midLe r)).mp pc
    rw [inv.midEventsHist, done, List.take_of_length_le (by omega)]
  · have pc := complete.1 (trailProxyOf r)
    rw [inv.pcTrail r] at pc
    have done := (proxyCursor_none_iff (by rw [trailEvents_length]; exact inv.trailLe r)).mp pc
    rw [inv.trailEventsHist, done, List.take_of_length_le (by omega)]
  · have pc := complete.1 (copyAgentOf r)
    rw [inv.pcCopy r] at pc
    unfold copyCursor at pc
    split_ifs at pc
    omega

#axiomsClean fired
#print_trust_assumptions fired

#axiomsClean input_plain
#axiomsClean marker_plan
#axiomsClean run_copies
#axiomsClean frame
#axiomsClean staged
#axiomsClean post
#axiomsClean staged_correct
#print_trust_assumptions marker_plan
#print_trust_assumptions staged_correct

end VeriTile.Bench.MoeAllToAllSingle2D.Staging
