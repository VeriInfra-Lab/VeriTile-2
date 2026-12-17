import bench.dist.moe.all_to_all_single_2d.Proofs.MixedOrigin
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFirst
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedStageOrder

/-! #1472. From the segment staging the sender's input through the
actual release and acquire to initiation and delivery in the same run. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open HostBarrier (copyAgent)
open Staging (handoff)

theorem stage_order (safe : ∀ d s, Shape p d s rows cols)
    (fresh : ∀ r : Fin p.W, Flag init r 0)
    (run : Run (Combined.launch p rows cols (Grid.launch p sms w))
      ((Combined.launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    {s pid : Fin p.W} {t : Transfer} {issue delivery : Nat}
    (seen : f.history[delivery]? = some (.delivered (sendAgentOf s pid) t issue))
    (order : Assumption.same_rank_current_stream_order (handoff s pid)) :
    ∃ stage rel acq, Cuts p s pid t f.history stage rel acq issue delivery ∧
      ∀ q, HB (Combined.launch p rows cols (Grid.launch p sms w)) f.history q stage delivery := by
  obtain ⟨idlt,putAt⟩ := delivery_origin safe fresh run seen
  obtain ⟨acq,ai',wait⟩ := sender_before (s := s) (pid := pid) run putAt
  have inv := marker_inv safe fresh run s
  obtain ⟨rel,ra',release⟩ := inv.beforeWait pid acq wait
  obtain ⟨stage,sr',copy⟩ := copy_before (s := s) run release
  have cuts : Cuts p s pid t f.history stage rel acq issue delivery :=
    ⟨copy,release,wait,putAt,seen,⟨sr',ra',ai',idlt⟩,
      fun x hx => inv.adds x (List.mem_of_mem_take hx)⟩
  refine ⟨stage,rel,acq,cuts,fun q => ?_⟩
  let l := Combined.launch p rows cols (Grid.launch p sms w)
  obtain ⟨sr, ra, ai, idel⟩ := cuts.sequence
  let g : CurrentStreamOrder.GuardedHistory l (handoff s pid) (book s)
      ((book s).plan (handoff s pid)) f acq :=
    { source := Staging.marker_plan s pid order
      initial := init
      schedule := cs
      run := run
      initialZero := fresh s
      completionAt := fun _ => stage
      releaseAt := fun _ => rel
      beforeRelease := fun _ _ => sr
      atCompletion := by
        intro e he
        simp [CurrentStreamOrder.Bookkeeping.plan, book] at he
        subst e
        exact ⟨_, cuts.staged, rfl⟩
      beforeWait := fun _ _ => ra
      atRelease := by
        intro e he
        simp [CurrentStreamOrder.Bookkeeping.plan, book] at he
        subst e
        exact cuts.released
      atWait := cuts.waited }
  have start : HB l f.history q stage acq :=
    CurrentStreamOrder.sourceCompletion _ _ _ g cuts.additive q (copyAgent s)
      (List.mem_singleton_self _)
  have put : HB l f.history q acq issue :=
    .single ⟨_, _, cuts.waited, cuts.initiated, ai, Or.inl ⟨_, rfl, rfl⟩⟩
  exact (start.trans put).trans (.single ⟨_, _, cuts.initiated, cuts.delivered, idel,
    Or.inr (Or.inr (Or.inl ⟨_, _, rfl, rfl⟩))⟩)



#axiomsClean stage_order
/--
info: Trust assumptions used by stage_order:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions stage_order

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
