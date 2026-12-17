import bench.dist.moe.all_to_all_single_2d.Proofs.StageRelease
import bench.dist.moe.all_to_all_single_2d.Proofs.StageAcquire

/-! D1 (#1472). A single prefix runs the staging CTA and the acquires
of all active sender CTAs on one rank. Each acquire has its own idle
segment and issue. These choices initiate no transfer. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (sendAgent_ne_copyAgent)
open Staging (book)

variable {p : Params} {sms : Nat} {w : CellWrites} {f : Config PC}

/-- The sender roster has size min W sms. For a positive grid size
these are exactly the nonempty strided routes. -/
def activePids (W sms : Nat) : List (Fin W) :=
  (List.finRange W).filter fun i => i.val < sms

theorem mem_activePids {W sms : Nat} {i : Fin W} :
    i ∈ activePids W sms ↔ i.val < sms := by
  simp [activePids]

/-- Senders with no work retain the inactive grid entry. -/
theorem sender_initial (p : Params) (sms : Nat) (w : CellWrites) (m : DistState)
    (r pid : Fin p.W) (pos : 0 < sms) :
    ((prepend p (Grid.launch p sms w)).initial m).pc (sendAgentOf r pid) =
      if pid.val < sms then some (.ready .copyAcquire) else none := by
  by_cases lt : pid.val < sms
  · simp only [Launch.initial,(acquire_start (w := w) r pid lt).1,Option.map_some,if_pos lt]
  · have empty : Grid.targets p.W sms pid = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro d hd
      have eq := beq_iff_eq.mp (List.mem_filter.mp hd).2
      exact lt (eq ▸ Nat.mod_lt d.val pos)
    simp only [Launch.initial,prepend,Grid.launch,Grid.withRoutes,Grid.start,roleOf_send,
      Grid.routes,Grid.planned,empty,List.map_nil,Grid.first,Option.map_none,if_neg lt]

theorem copy_initial (p : Params) (sms : Nat) (w : CellWrites) (m : DistState) (r : Fin p.W) :
    ((prepend p (Grid.launch p sms w)).initial m).pc (copyAgentOf r) = some (.ready .done) := by
  simp only [Launch.initial,prepend,Grid.launch,Grid.withRoutes,Grid.start,roleOf_copy,
    launch_start_copy,Option.map_some]

def acquireChoices {W : Nat} (r : Fin W) (ids : List (Fin W)) : Schedule :=
  ids.flatMap fun i => [.agent (sendAgentOf r i),.agent (sendAgentOf r i)]

def acquireHistory {W : Nat} (r : Fin W) (ids : List (Fin W)) : History :=
  ids.flatMap fun i => [.segment (sendAgentOf r i) ∅ ∅,
    .issued (sendAgentOf r i) ⟨sendAgentOf r i,(book r).acquire,.noValue⟩]

def acquireTrace {W : Nat} (r : Fin W) (ids : List (Fin W)) : Trace :=
  ids.map fun i => (sendAgentOf r i,(book r).acquire)

private theorem two {l : Launch PC} {s t u : Config PC} {a : Agent} {rest : Schedule}
    (first : Run l s [.agent a,.agent a] t) (tail : Run l t rest u) :
    Run l s (.agent a :: .agent a :: rest) u := by
  cases first with
  | cons one next =>
    cases next with
    | cons second last =>
      cases last
      exact .cons one (.cons second tail)

/-- The order may be any duplicate-free list of active local senders.
The supplied memory already contains the rank's release marker. -/
theorem acquire_all (r : Fin p.W) (ids : List (Fin p.W)) (nd : ids.Nodup)
    (active : ∀ i ∈ ids, i.val < sms)
    (atPC : ∀ i ∈ ids, f.pc (sendAgentOf r i) = some (.ready .copyAcquire))
    (clear : ∀ q, ¬ InFlight f.trace q)
    (one : (f.mem.cell (book r).word).readAs .nat = some 1) :
    ∃ g, Run (prepend p (Grid.launch p sms w)) f (acquireChoices r ids) g ∧
      g.history = f.history ++ acquireHistory r ids ∧
      g.trace = f.trace ++ acquireTrace r ids ∧
      g.mem = f.mem ∧ g.pending = f.pending ∧ (∀ q, ¬ InFlight g.trace q) ∧
      (∀ i ∈ ids, g.pc (sendAgentOf r i) =
        ((Grid.launch p sms w).start (sendAgentOf r i)).map Cursor.ready) ∧
      ∀ a, (∀ i ∈ ids, a ≠ sendAgentOf r i) → g.pc a = f.pc a := by
  induction ids generalizing f with
  | nil =>
    exact ⟨f,.nil _,by simp [acquireHistory],by simp [acquireTrace],rfl,rfl,clear,
      fun _ h => by contradiction,fun _ _ => rfl⟩
  | cons i ids ih =>
    obtain ⟨fresh,distinct⟩ := List.nodup_cons.mp nd
    obtain ⟨mid,first,hist,tr,pc,other,mem,pending,free⟩ :=
      stage_acquire (w := w) r i (active i List.mem_cons_self)
        (atPC i List.mem_cons_self) clear one
    have apart : ∀ j ∈ ids, sendAgentOf r j ≠ sendAgentOf r i := by
      intro j hj eq
      exact fresh ((sendAgentOf_inj eq).2 ▸ hj)
    have ready : ∀ j ∈ ids, mid.pc (sendAgentOf r j) = some (.ready .copyAcquire) := by
      intro j hj
      rw [other _ (apart j hj)]
      exact atPC j (List.mem_cons_of_mem i hj)
    obtain ⟨g,tail,hs,ts,ms,ps,done,activePC,keep⟩ := ih distinct
      (fun j hj => active j (List.mem_cons_of_mem i hj)) ready free (by rw [mem]; exact one)
    refine ⟨g,two first tail,?_,?_,ms.trans mem,ps.trans pending,done,?_,?_⟩
    · simp [hs,hist,acquireHistory]
    · simp [ts,tr,acquireTrace]
    · intro j hj
      rcases List.mem_cons.mp hj with rfl | hit
      · exact (keep _ (fun k hk => (apart k hk).symm)).trans pc
      · exact activePC _ hit
    · intro a outside
      exact (keep a (fun j hj => outside j (List.mem_cons_of_mem i hj))).trans
        (other a (outside i List.mem_cons_self))

def rankChoices {W : Nat} (sms : Nat) (r : Fin W) : Schedule :=
  .agent (copyAgentOf r) :: .agent (copyAgentOf r) :: acquireChoices r (activePids W sms)

def rankHistory (p : Params) (sms : Nat) (r : Fin p.W) : History :=
  .segment (copyAgentOf r) (p.stageSendReads r "input_tensor") (p.stageSendWrites r) ::
    .issued (copyAgentOf r) ⟨copyAgentOf r,(book r).release,.noValue⟩ ::
    acquireHistory r (activePids p.W sms)

def rankTrace {W : Nat} (sms : Nat) (r : Fin W) : Trace :=
  (copyAgentOf r,(book r).release) :: acquireTrace r (activePids W sms)

/-- Stage one rank and restore the original grid entries for its copy
and active sender CTAs. Other ranks' cursors are untouched. -/
theorem stage_fanout (r : Fin p.W)
    (copy : f.pc (copyAgentOf r) = some (.ready .done))
    (send : ∀ pid : Fin p.W, pid.val < sms → f.pc (sendAgentOf r pid) = some (.ready .copyAcquire))
    (clear : ∀ q, ¬ InFlight f.trace q)
    (fresh : (f.mem.cell (book r).word).readAs .nat = some 0) :
    ∃ g, Run (prepend p (Grid.launch p sms w)) f (rankChoices sms r) g ∧
      g.history = f.history ++ rankHistory p sms r ∧
      g.trace = f.trace ++ rankTrace sms r ∧
      g.mem = w.put (p.stageSendState r "input_tensor" f.mem) (book r).word (.of .nat 1) ∧
      g.pending = f.pending ∧ (∀ q, ¬ InFlight g.trace q) ∧
      g.pc (copyAgentOf r) = ((Grid.launch p sms w).start (copyAgentOf r)).map Cursor.ready ∧
      (∀ pid : Fin p.W, pid.val < sms → g.pc (sendAgentOf r pid) =
        ((Grid.launch p sms w).start (sendAgentOf r pid)).map Cursor.ready) ∧
      ∀ a, a ≠ copyAgentOf r → (∀ pid : Fin p.W, pid.val < sms → a ≠ sendAgentOf r pid) →
        g.pc a = f.pc a := by
  obtain ⟨mid,first,hist,pending,mem,pc,other,tr,free⟩ :=
    stage_release (sms := sms) (w := w) r copy clear fresh
  have one : (mid.mem.cell (book r).word).readAs .nat = some 1 := by
    rw [mem,w.read_same]
    rfl
  have ready : ∀ i ∈ activePids p.W sms, mid.pc (sendAgentOf r i) = some (.ready .copyAcquire) := by
    intro i hi
    rw [other _ (sendAgent_ne_copyAgent _ _ _)]
    exact send i (mem_activePids.mp hi)
  obtain ⟨g,tail,hs,ts,ms,ps,done,activePC,keep⟩ :=
    acquire_all (w := w) r (activePids p.W sms) ((List.nodup_finRange _).filter _)
      (fun _ hi => mem_activePids.mp hi) ready free one
  refine ⟨g,two first tail,?_,?_,ms.trans mem,ps.trans pending,done,?_,?_,?_⟩
  · simp [hs,hist,rankHistory,copyAgentOf]
  · simp [ts,tr,rankTrace,copyAgentOf]
  · rw [keep _ (fun _ _ => (sendAgent_ne_copyAgent _ _ _).symm)]
    simpa only [Grid.launch,Grid.withRoutes,Grid.start,roleOf_copy,launch_start_copy,Option.map_some]
      using pc
  · exact fun i hi => activePC i (mem_activePids.mpr hi)
  · intro a nc ns
    exact (keep a (fun i hi => ns i (mem_activePids.mp hi))).trans (other a nc)

#axiomsClean mem_activePids
/--
info: Trust assumptions used by mem_activePids:
  none
-/
#guard_msgs in
#print_trust_assumptions mem_activePids

#axiomsClean sender_initial
/--
info: Trust assumptions used by sender_initial:
  none
-/
#guard_msgs in
#print_trust_assumptions sender_initial

#axiomsClean copy_initial
/--
info: Trust assumptions used by copy_initial:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_initial

#axiomsClean two
/--
info: Trust assumptions used by two:
  none
-/
#guard_msgs in
#print_trust_assumptions two

#axiomsClean acquire_all
/--
info: Trust assumptions used by acquire_all:
  none
-/
#guard_msgs in
#print_trust_assumptions acquire_all

#axiomsClean stage_fanout
/--
info: Trust assumptions used by stage_fanout:
  none
-/
#guard_msgs in
#print_trust_assumptions stage_fanout

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
