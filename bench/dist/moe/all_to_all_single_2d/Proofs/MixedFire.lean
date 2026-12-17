import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFrame

/-! #1472. Synchronized sender, proxy and receiver events survive
erasure of staging. Each new NBI packet uses its own history index,
and its sender's local stage has already completed. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open Shadow (packet)
open private Grid.issued_access from bench.dist.moe.all_to_all_single_2d.Proofs.GridAccess
open private bumpMem from VeriTile.Dist.Exec

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

private def Ordinary (c : Counter) : Prop :=
  ∀ q, c = .word q → q.region = "D1.mid.stream"

private def Normal : Event → Prop
  | .wait c .. => Ordinary c
  | .bump b => Ordinary b.counter
  | .initiate t => t.nbi = true
  | _ => False

private theorem queued {a h t k} (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs g)
    (pc : g.pc a = some (.waiting h t k)) :
    h.actor = a ∧ h.data = .noValue ∧ t = [] ∧ Normal h.event := by
  rcases Shadow.active reach pc with ctrl | ⟨d,s,rfl⟩
  · obtain ⟨_,z,base,shadow⟩ := Shadow.project safe reach
    have atPC := (shadow.pc _ ctrl).symm.trans pc
    obtain ⟨actor,data,tail,_⟩ := Grid.waiting_kind base atPC
    refine ⟨actor,data,tail,?_⟩
    have ok := Shadow.allowed base ctrl atPC
    have region {u q mode} (hit : (u,q,mode) ∈ h.event.accesses) : q.region = "D1.mid.stream" := by
      rcases Grid.issued_access base atPC hit with ⟨d,_,eq⟩ | ⟨d,rfl,_⟩
      · simp only [eq,midBook,CurrentStreamOrder.Bookkeeping.release,Event.accesses,
          Bump.accesses,List.mem_singleton,Prod.mk.injEq] at hit
        rw [hit.2.1]
        rfl
      · simp [Shadow.control,roleOf_copy] at ctrl
    cases e : h.event <;> rw [e] at ok <;> try contradiction
    case bump b =>
      intro q word
      exact region (u := b.op.kind) (mode := b.mode) (by simp [e,Event.accesses,Bump.accesses,word])
    case wait c cmp n mode =>
      intro q word
      exact region (u := .load) (mode := mode) (by simp [e,word,Event.accesses])
    case initiate => exact ok
  · obtain ⟨i,m,emit⟩ := Shadow.emitted reach pc
    rw [program_worker] at emit
    cases i <;> cases emit
    refine ⟨rfl,rfl,rfl,?_⟩
    simp [Normal,Ordinary,midBook,midMarker,CurrentStreamOrder.Bookkeeping.acquire]

private theorem count_eq (rel : Rel p (Grid.launch p sms w) f g)
    (initial : Counter → Nat) (c : Counter) (ok : Ordinary c) :
    f.count? initial c = g.count? initial c := by
  have eq := rel.log.counter (x := f.toMachine) (y := g.toMachine) initial c
    (fun q word => by rw [ok q word]; decide)
  cases c with
  | word q =>
    exact congrArg (fun v : MemCell => v.readAs .nat)
      (rel.same q (by rw [ok q rfl]; decide) (by rw [ok q rfl]; decide))
  | _ => simp only [Machine.count?,eq]

private theorem ordered (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs g)
    (rel : Rel p (Grid.launch p sms w) f g) (x : Emission) (ok : ¬ PendingFence f.toMachine x) :
    ¬ PendingFence g.toMachine x := by
  rintro (⟨o,ho,_,_,_,_,_,blocking,_⟩ | ⟨arrive,o,ho,own,bound⟩)
  · obtain ⟨_,z,base,shadow⟩ := Shadow.project safe reach
    have h := List.mem_map_of_mem (f := packet) ho
    rw [shadow.pending] at h
    obtain ⟨a,ha,eq⟩ := List.mem_map.mp h
    simp only [packet,Prod.mk.injEq] at eq
    obtain ⟨s,i,d,_,_,route⟩ := Grid.pending_route base a ha
    rw [← eq.2.1,route] at blocking
    contradiction
  · have h := List.mem_map_of_mem (f := packet) ho
    rw [← rel.pending] at h
    obtain ⟨a,ha,eq⟩ := List.mem_map.mp h
    simp only [packet,Prod.mk.injEq] at eq
    exact ok (.inr ⟨arrive,a,ha,eq.1.trans own,eq.2.1.symm ▸ bound⟩)

private theorem bump_frame {m n : DistState} (same : Same m n) (w : CellWrites)
    (b : Bump) (v : Nat) (ok : Ordinary b.counter) :
    Same (bumpMem w m b v) (bumpMem w n b v) ∧
    Stable (bumpMem w m b v) m ∧ Stable (bumpMem w n b v) n := by
  unfold bumpMem
  split
  · rename_i q hit
    have keep (s : DistState) (val : MemCell) : Stable (w.put s q val) s := by
      intro r hr
      refine w.read_other _ _ _ _ ?_
      rintro rfl
      rw [ok _ hit] at hr
      revert hr
      decide
    exact ⟨same.put _ _ _,keep _ _,keep _ _⟩
  · exact ⟨same,fun _ _ => rfl,fun _ _ => rfl⟩

private theorem project_event {x : Emission} {m pending v}
    (rel : Rel p (Grid.launch p sms w) f g) (ok : Normal x.event) (data : x.data = .noValue)
    (ready : ∀ s pid : Fin p.W, x.actor = sendAgentOf s pid → Ready p s f.mem g.mem)
    (ev : Fire (launch p rows cols (Grid.launch p sms w)) f.toMachine x m pending v) :
    ∃ n os, Fire (plug p rows cols (Grid.launch p sms w)) g.toMachine x n os v ∧
      Same m n ∧ Stable m f.mem ∧ Stable n g.mem ∧ pending.map packet = os.map packet ∧
      ∀ o ∈ pending, ∀ s i : Fin p.W, o.owner = sendAgentOf s i → Ready p s f.mem g.mem := by
  have counts := count_eq rel (Grid.launch p sms w).initialCount
  cases ev with
  | load | store | update | fence | discardAdd => contradiction
  | wait a c cmp n mode old read enabled =>
    have val := (counts c ok).symm.trans read
    exact ⟨_,_,.wait a c cmp n mode old val enabled,rel.same,
      fun _ _ => rfl,fun _ _ => rfl,rel.pending,rel.live⟩
  | bump a b old read =>
    have val := fun add => (counts b.counter ok).symm.trans (read add)
    obtain ⟨same,left,right⟩ := bump_frame rel.same w b old ok
    exact ⟨_,_,.bump a b old val,same,left,right,rel.pending,rel.live⟩
  | initiate a t size =>
    change t.nbi = true at ok
    refine ⟨_,_,.initiate a t size,rel.same,fun _ _ => rfl,fun _ _ => rfl,?_,?_⟩
    · simp only [List.map_cons,ok,if_true,rel.pending]
      rfl
    · intro o ho
      rcases List.mem_cons.mp ho with rfl | before
      · exact ready
      · exact rel.live o before

/-- An ordinary event of an agent with matching cursors also fires
in the receiver launch. Both histories keep the same issued occurrence,
and both continuations use the same returned values. -/
theorem fire {a h t k final vs} (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (rel : Rel p (Grid.launch p sms w) f g)
    (nc : ∀ r : Fin p.W, a ≠ copyAgentOf r) (eq : f.pc a = g.pc a)
    (ready : ∀ s pid : Fin p.W, a = sendAgentOf s pid → f.pc a ≠ none → Ready p s f.mem g.mem)
    (pc : f.pc a = some (.waiting h t k)) (own : ∀ x ∈ h :: t, x.actor.within a)
    (evs : FireGroup (launch p rows cols (Grid.launch p sms w)) a f.toMachine (h :: t) final vs) :
    ∃ z, step (plug p rows cols (Grid.launch p sms w)) g (.agent a) z ∧
      Rel p (Grid.launch p sms w) { final with pc := Function.update f.pc a (some (.ready (k vs))) } z := by
  have waiting := eq.symm.trans pc
  obtain ⟨actor,data,rfl,ok⟩ := queued safe reach waiting
  cases evs with
  | cons access free ord action rest =>
    cases rest
    obtain ⟨n,os,action',same,left,right,pending,live⟩ :=
      project_event rel ok data (fun _ _ e => ready _ _ (actor.symm.trans e) (by simp [pc])) action
    have available : ∀ u q mode, (u,q,mode) ∈ h.event.accesses → ¬ InFlight g.trace q :=
      fun u q mode hit flight =>
        free u q mode hit ((Log.flight (x := f.toMachine) (y := g.toMachine) rel.log q).mpr flight)
    have grp := FireGroup.cons (l := plug p rows cols (Grid.launch p sms w)) (program := a)
      access available (ordered safe reach rel h ord) action' (.nil _)
    refine ⟨_,step.fire waiting own grp,same,rel.source.stable left right,pending,
      fun o ho s i e => (live o ho s i e).stable left right,rel.log.keep _,?_⟩
    intro b
    by_cases hit : b = a
    · subst b
      simp only [Function.update_self]
      exact .inl ⟨nc,rfl,fun s i e _ => (ready s i e (by simp [pc])).stable left right⟩
    · simp only [Function.update_of_ne hit]
      exact (rel.pc b).stable left right

#axiomsClean queued
/--
info: Trust assumptions used by queued:
  none
-/
#guard_msgs in
#print_trust_assumptions queued

#axiomsClean count_eq
/--
info: Trust assumptions used by count_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions count_eq

#axiomsClean ordered
/--
info: Trust assumptions used by ordered:
  none
-/
#guard_msgs in
#print_trust_assumptions ordered

#axiomsClean bump_frame
/--
info: Trust assumptions used by bump_frame:
  none
-/
#guard_msgs in
#print_trust_assumptions bump_frame

#axiomsClean project_event
/--
info: Trust assumptions used by project_event:
  none
-/
#guard_msgs in
#print_trust_assumptions project_event

#axiomsClean fire
/--
info: Trust assumptions used by fire:
  none
-/
#guard_msgs in
#print_trust_assumptions fire

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
