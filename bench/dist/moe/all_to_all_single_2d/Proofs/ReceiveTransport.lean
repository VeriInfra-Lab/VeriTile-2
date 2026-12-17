import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveNetwork

/-! #1472. Replay network steps without the old aggregate copy.
All occurrences and packet tickets retain their exact indices. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}

open Grid
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue
variable {init : DistState} {cs : Schedule} {f : Config PC}

variable {l : Launch PC}

noncomputable def park (p : Params) (rows cols : Nat) (l : Launch PC) (f : Config PC) : Config PC :=
  { f with pc := fun a => if net p.W a then f.pc a
      else ((plug p rows cols l).start a).map Cursor.ready }

private theorem unchanged {a : Agent} (h : net p.W a = true) :
    (plug p rows cols l).start a = l.start a ∧ (plug p rows cols l).program a = l.program a := by
  unfold net at h
  cases e : roleOf p.W a with
  | some r =>
    have no := decode_none e
    cases r <;> simp [e] at h <;> simp [plug,e,no]
  | none => simp [e] at h

private theorem park_initial :
    park p rows cols l (l.initial init) = (plug p rows cols l).initial init := by
  simp only [park,Launch.initial,Config.mk.injEq,true_and]
  funext a
  split
  · rename_i h
    rw [(unchanged (p := p) h).1]
  · rfl

private theorem park_update {a : Agent} (netA : net p.W a = true) (m : Machine)
    (pc : Agent → Option (Cursor PC)) (next : Option (Cursor PC)) :
    park p rows cols l ⟨m, Function.update pc a next⟩ =
      ⟨m,Function.update (park p rows cols l ⟨m,pc⟩).pc a next⟩ := by
  simp only [park,Config.mk.injEq,true_and]
  funext b
  by_cases eq : b = a
  · subst b
    simp [netA]
  · rw [Function.update_of_ne eq,Function.update_of_ne eq]

private theorem plug_fire {s h m os v} (action : Fire l s h m os v) :
    Fire (plug p rows cols l) s h m os v := by
  cases action with
  | load => exact .load _ _ _
  | store => exact .store _ _ _ _
  | update => exact .update _ _ _ _
  | fence => exact .fence _ _
  | wait a c cmp n mode old read ok => exact .wait a c cmp n mode old read ok
  | bump a b old read => exact .bump a b old read
  | discardAdd a q n mode old read => exact .discardAdd a q n mode old read
  | initiate a t sizes => exact .initiate a t sizes

private theorem plug_group {s a xs g vs} (grp : FireGroup l a s xs g vs) :
    FireGroup (plug p rows cols l) a s xs g vs := by
  induction grp with
  | nil => exact .nil _
  | cons ac free ord event _ ih => exact .cons ac free ord (plug_fire event) ih

private theorem park_step {g c} (ok : ∀ a, c = .agent a → net p.W a = true)
    (st : step l f c g) :
    step (plug p rows cols l) (park p rows cols l f) c (park p rows cols l g) := by
  cases st with
  | @segment a pc seg m atPC code own access success =>
    have good := ok a rfl
    have eq := (unchanged (p := p) (rows := rows) (cols := cols) (l := l) good).2
    have lifted := step.segment (l := plug p rows cols l) (s := park p rows cols l f)
      (a := a) (pc := pc) (seg := seg) (mem := m) (by simp [park,good,atPC])
      (by rw [eq];exact code) own access success
    rw [eq] at lifted
    rw [park_update good]
    exact lifted
  | @fire a h t k final vs atPC owned events =>
    have good := ok a rfl
    rw [park_update good]
    exact step.fire (k := k) (by simp [park,good,atPC]) owned (plug_group events)
  | @deliver left right o b old pending bound read ord disjoint access free =>
    exact step.deliver (pre := left) (post := right) (o := o) (b := b) (old := old)
      pending bound read ord disjoint access free

theorem network_run (run : Run l (l.initial init) cs f) (ok : Network p.W cs) :
    Run (plug p rows cols l) ((plug p rows cols l).initial init) cs (park p rows cols l f) := by
  have go {u v ys} (rest : Run l u ys v) (netOnly : Network p.W ys) :
      Run (plug p rows cols l) (park p rows cols l u) ys (park p rows cols l v) := by
    induction rest with
    | nil => exact .nil _
    | cons mv _ ih =>
      exact .cons (park_step (fun a h => netOnly a (by simp [h])) mv)
        (ih (fun a h => netOnly a (List.mem_cons_of_mem _ h)))
  rw [← park_initial]
  exact go run ok

theorem park_worker :
    (park p rows cols l f).pc (worker d s) = some (.ready .copyAcquire) := by
  simp [park,net,role_worker,start_worker]

#axiomsClean unchanged
/--
info: Trust assumptions used by unchanged:
  none
-/
#guard_msgs in
#print_trust_assumptions unchanged

#axiomsClean park_initial
/--
info: Trust assumptions used by park_initial:
  none
-/
#guard_msgs in
#print_trust_assumptions park_initial

#axiomsClean park_update
/--
info: Trust assumptions used by park_update:
  none
-/
#guard_msgs in
#print_trust_assumptions park_update

#axiomsClean plug_fire
/--
info: Trust assumptions used by plug_fire:
  none
-/
#guard_msgs in
#print_trust_assumptions plug_fire

#axiomsClean plug_group
/--
info: Trust assumptions used by plug_group:
  none
-/
#guard_msgs in
#print_trust_assumptions plug_group

#axiomsClean park_step
/--
info: Trust assumptions used by park_step:
  none
-/
#guard_msgs in
#print_trust_assumptions park_step

#axiomsClean network_run
/--
info: Trust assumptions used by network_run:
  none
-/
#guard_msgs in
#print_trust_assumptions network_run

#axiomsClean park_worker
/--
info: Trust assumptions used by park_worker:
  none
-/
#guard_msgs in
#print_trust_assumptions park_worker

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
