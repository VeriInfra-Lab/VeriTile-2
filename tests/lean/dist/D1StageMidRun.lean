import bench.dist.moe.all_to_all_single_2d.Proofs.StageAllDeliveries
import tests.lean.dist.D1StageGrid

/-! D1 #1472, #1995 F1. Run just the staging copy of rank 1, its
release, the acquire of sender CTA 4, and the put to rank 4. The
seven choices stop at delivery, before rank 4 stages its own input. -/

namespace VeriTile.Tests.D1StageMidRun
open VeriTile.Dist VeriTile.Triton
open VeriTile.Bench.MoeAllToAllSingle2D
open Layout StagedPrefix SingleCall
open Staging (book handoff)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open private five from tests.lean.dist.D1SenderPrelude
open private a b fits from tests.lean.dist.D1SenderRoutes
open private init from tests.lean.dist.D1StageGrid

set_option maxRecDepth 16000
set_option maxHeartbeats 1600000

private abbrev sender := sendAgentOf a b
private def route := Grid.transfer five a b b
private def choices : Schedule :=
  [.agent (copyAgentOf a), .agent (copyAgentOf a), .agent sender, .agent sender,
   .agent sender, .agent sender, .delivery 5]

private noncomputable def compiled :=
  Sender.launch five 5 putCellWrites (Sender.ready_all five 5 (by decide) fits)

/-- The last choice delivers the only initiation. Rank 4's own copy
has no segment in this prefix and its staging marker is still zero. -/
private theorem delivery :
    let l := prepend five compiled
    ∃ f, Run l (l.initial init) choices f ∧
      f.history.length = 7 ∧ f.history[6]? = some (.delivered sender route 5) ∧
      (∀ rs ws, .segment (copyAgentOf b) rs ws ∉ f.history) ∧
      f.pc (copyAgentOf b) = some (.ready .done) ∧
      (f.mem.cell (book b).word).readAs .nat = some 0 ∧
      f.mem.cell (recvAddr b 14) = .of .bf16 (some 90) := by
  unfold compiled
  rw [Sender.launch_all five 5 putCellWrites (by decide) (by decide) fits]
  intro l
  let u := l.initial init
  have prep : Prepared five 5 u a := prepared_initial (w := putCellWrites) init a rfl
  have clear : ∀ q, ¬ InFlight u.trace q := by
    rintro _ ⟨_,h,_⟩
    exact Nat.lt_irrefl 0 h
  obtain ⟨v,store,hv,pv,mv,_,other,_,free⟩ :=
    stage_release (sms := 5) (w := putCellWrites) a prep.copy clear prep.fresh
  have start : v.pc sender = some (.ready .copyAcquire) :=
    (other _ (HostBarrier.sendAgent_ne_copyAgent _ _ _)).trans (prep.send b (by decide))
  obtain ⟨g,take,hg,_,pg,keep,mg,pend,_⟩ :=
    stage_acquire (sms := 5) (w := putCellWrites) a b (by decide) start free
      (by rw [mv,putCellWrites.read_same]; rfl)
  have pc : g.pc sender = some (.ready .send) := pg
  let x : Emission := ⟨sender,.initiate route,.noValue⟩
  let mid : Config PC := { g with
    history := g.history ++ [.segment sender ∅ ∅]
    pc := Function.update g.pc sender (some (.waiting x [] (fun _ => .done))) }
  have seg : step l g (.agent sender) mid :=
    step.segment (mem := g.mem) (seg := idleSeg sender) pc rfl rfl
      (fun _ h => by simp [idleSeg] at h) rfl
  have wait : mid.pc sender = some (.waiting x [] (fun _ => .done)) :=
    by simp only [mid,Function.update_self]
  let o : Outstanding := ⟨sender,route,mid.history.length,none⟩
  let issued : Config PC := { mid with
    history := mid.history ++ [.issued sender x]
    pending := o :: mid.pending
    pc := Function.update mid.pc sender (some (.ready .done)) }
  have fire : step l mid (.agent sender) issued := by
    refine step.fire wait (fun e he => by obtain rfl := List.mem_singleton.mp he; rfl)
      (.cons ?_ ?_ ?_ (.initiate sender route (sendTransfer_lengths five a b)) (.nil _))
    · exact fun _ _ _ h => by cases h
    · exact fun _ _ _ h => by cases h
    · simp [PendingFence,x]
  have idx : o.start = 5 := by
    change (g.history ++ [_]).length = 5
    rw [hg,hv]
    rfl
  have pending : issued.pending = [o] := by
    change o :: g.pending = _
    rw [pend,pv]
    rfl
  let add : Bump := ⟨.delivered sender,.add,1,.shmem .release⟩
  have last := step.deliver (l := l) (s := issued) (pre := []) (post := [])
    (o := o) (b := add) (old := Counter.value l.initialCount issued.trace add.counter)
    pending rfl (fun _ => rfl) (fun _ h => by cases h) (fun _ h => by cases h)
    (sendTransfer_accessible five a b) (fun _ _ _ _ _ h => by cases h)
  rw [idx] at last
  have run := run_then store (run_then take (.cons seg (.cons fire (.cons last (.nil _)))))
  refine ⟨_,run,?_,?_,?_,?_,?_,?_⟩
  · simp only [issued,mid,hg,hv]
    rfl
  · simp only [issued,mid,hg,hv]
    rfl
  · intro rs ws
    simp [issued,mid,hg,hv,u,Launch.initial,show copyAgentOf b ≠ copyAgentOf a by decide,
      show copyAgentOf b ≠ sender by decide]
  · have ne : copyAgentOf b ≠ sender := by decide
    change issued.pc (copyAgentOf b) = _
    simp only [issued,mid,Function.update_of_ne ne,keep _ ne,other (copyAgentOf b) (by decide)]
    exact copy_initial five 5 putCellWrites init b
  · apply (staged_marker_inv run b rfl).cell.resolve_right
    simp [releaseAt,issued,mid,hg,hv,u,Launch.initial,show copyAgentOf b ≠ copyAgentOf a by decide,
      show copyAgentOf b ≠ sender by decide]
  · simp only [issued,mid,mg,mv]
    rfl

/-- Apply the arbitrary-prefix theorem to that exact delivery. The
receiver's sender cannot yet acquire its own rank's stage marker. -/
theorem mid_run (order : Assumption.same_rank_current_stream_order (handoff a b)) :
    let l := prepend five compiled
    route.src.length = 12 ∧ route.src.head? = some (sendAddr a 20) ∧
    init.cell (recvAddr b 14) = .of .bf16 (some 7) ∧
    ∃ f, Run l (l.initial init) choices f ∧ ¬ Complete f ∧
      f.history.length = 7 ∧ f.history[6]? = some (.delivered sender route 5) ∧
      (∀ rs ws, .segment (copyAgentOf b) rs ws ∉ f.history) ∧
      (∀ m pending v, ¬ Fire l f.toMachine
        ⟨sendAgentOf b b,(book b).acquire,.noValue⟩ m pending v) ∧
      f.mem.cell (recvAddr b 14) = .of .bf16 (some 90) ∧
      ∃ stage rel acq, Cuts five a b route f.history stage rel acq 5 6 ∧
        HB l f.history (sendAddr a 20) stage 6 := by
  obtain ⟨f,run,len,seen,absent,pc,zero,value⟩ := delivery
  obtain ⟨stage,rel,acq,cuts,hb⟩ := compiled_delivery_order
    (p := five) (sms := 5) (w := putCellWrites) (s := a) (pid := b)
    (by decide) (by decide) fits (Sender.ready_all five 5 (by decide) fits)
    run seen rfl order
  have incomplete : ¬ Complete f := by
    intro done
    have h := done.1 (copyAgentOf b)
    rw [pc] at h
    cases h
  refine ⟨rfl,rfl,rfl,f,run,incomplete,len,seen,absent,?_,value,stage,rel,acq,cuts,hb _⟩
  exact fun _ _ _ => no_acquire_zero (f := f) b b zero

#axiomsClean delivery
/--
info: Trust assumptions used by delivery:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery

#axiomsClean mid_run
/--
info: Trust assumptions used by mid_run:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions mid_run

end VeriTile.Tests.D1StageMidRun
