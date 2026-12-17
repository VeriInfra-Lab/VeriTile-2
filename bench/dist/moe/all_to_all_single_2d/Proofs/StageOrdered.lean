import bench.dist.moe.all_to_all_single_2d.Proofs.StageSweep
import bench.dist.moe.all_to_all_single_2d.Proofs.StageWitness
import bench.dist.moe.all_to_all_single_2d.Proofs.SenderRoutes

/-! #1472. D1:177 through D1:180 in one staged launch. The wait has
already fired in this history before the sender is ready to run. The
order source only relates the staging segment to the local sender. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)

variable {p : Params} {sms : Nat} {w : CellWrites}

open Staging (handoff)

def Handoff (p : Params) (l : Launch PC) (f : Config PC) (r i : Fin p.W) : Prop :=
  ∃ stage acq : Nat,
    f.history[stage]? = some (.segment (copyAgentOf r)
      (p.stageSendReads r "input_tensor") (p.stageSendWrites r)) ∧
    f.history[acq]? = some (.issued (sendAgentOf r i)
      ⟨sendAgentOf r i,(book r).acquire,.noValue⟩) ∧
    stage < acq ∧ ∀ q, HB l f.history q stage acq

theorem ordered_entry {l : Launch PC} {m cs f} {rs : List (Fin p.W)}
    (run : Run l (l.initial m) cs f) (hist : f.history = rs.flatMap (rankHistory p sms))
    (r i : Fin p.W) (hr : r ∈ rs) (hi : i.val < sms)
    (fresh : (m.cell (book r).word).readAs .nat = some 0)
    (order : Assumption.same_rank_current_stream_order (handoff r i)) :
    Handoff p l f r i := by
  obtain ⟨stage,rel,acq,staged,released,waited,sr,ra⟩ :=
    stage_witness (p := p) r i hr hi
  rw [← hist] at staged released waited
  have additive : ∀ x ∈ f.history.take acq, x.onlyAddsTo (.word (book r).word) := by
    rw [hist]
    exact fun x hx => stage_additive (p := p) sms rs r x (List.mem_of_mem_take hx)
  let guard : CurrentStreamOrder.GuardedHistory l (handoff r i) (book r)
      ((book r).plan (handoff r i)) f acq :=
    { source := Staging.marker_plan r i order
      initial := m
      schedule := cs
      run := run
      initialZero := fresh
      completionAt := fun _ => stage
      releaseAt := fun _ => rel
      beforeRelease := fun _ _ => sr
      atCompletion := by
        intro e he
        simp [CurrentStreamOrder.Bookkeeping.plan, book] at he
        subst e
        exact ⟨_,staged,rfl⟩
      beforeWait := fun _ _ => ra
      atRelease := by
        intro e he
        simp [CurrentStreamOrder.Bookkeeping.plan, book] at he
        subst e
        exact released
      atWait := waited }
  exact ⟨stage,acq,staged,waited,lt_trans sr ra,fun q =>
    CurrentStreamOrder.sourceCompletion _ _ _ guard additive q (copyAgentOf r)
      (List.mem_singleton_self _)⟩

/-- The compiled route table, a staging segment for every rank and all
active sender acquires. The order premise is local to each sender and is
needed only to extract its happens-before relation. -/
theorem compiled_entry (p : Params) (sms : Nat) (w : CellWrites)
    (pos : 0 < sms) (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (m : DistState) (fresh : ∀ r : Fin p.W, (m.cell (book r).word).readAs .nat = some 0)
    (rs : List (Fin p.W)) (nd : rs.Nodup) (all : ∀ r, r ∈ rs) :
    let base := Sender.launch p sms w (Sender.ready_all p sms small fit)
    let l := prepend p base
    ∃ g, Run l (l.initial m) (rs.flatMap (rankChoices sms)) g ∧
      g.history = rs.flatMap (rankHistory p sms) ∧ g.pending = [] ∧
      (∀ q, ¬ InFlight g.trace q) ∧ g.pc = (base.initial m).pc ∧
      (∀ r : Fin p.W, g.mem.cell (book r).word = .of .nat 1) ∧
      (∀ r : Fin p.W, ∀ off < p.totalSend r * p.H,
        g.mem.cell (sendAddr r off) = m.cell (regAddr r "input_tensor" off)) ∧
      (∀ q, (∀ r : Fin p.W, q ≠ (book r).word) →
        g.mem.cell q = (Staging.stage p rs m).cell q) ∧
      ∀ r i : Fin p.W, i.val < sms →
        Assumption.same_rank_current_stream_order (handoff r i) → Handoff p l g r i := by
  rw [Sender.launch_all p sms w pos small fit]
  obtain ⟨g,run,hist,pend,clear,pc,words,input,frame⟩ := grid_entry p sms w pos m fresh rs nd all
  exact ⟨g,run,hist,pend,clear,pc,words,input,frame,
    fun r i hi => ordered_entry run hist r i (all r) hi (fresh r)⟩

#axiomsClean ordered_entry
/--
info: Trust assumptions used by ordered_entry:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions ordered_entry

#axiomsClean compiled_entry
/--
info: Trust assumptions used by compiled_entry:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions compiled_entry

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
