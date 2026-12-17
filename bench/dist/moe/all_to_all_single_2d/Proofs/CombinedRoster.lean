import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedLaunch

/-! #1472. Staging releases a marker and the senders and receive
workers acquire marker words. These extra events leave the two
rendezvous scripts unchanged under arbitrary interleavings. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open Grid (observer eventsOf)
open private PendingInv PendingInv.step from VeriTile.Dist.Judgment
open private Grid.singleton Grid.pre_snoc
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private Grid.no_proxy_put from bench.dist.moe.all_to_all_single_2d.Proofs.GridDrain
open private Grid.emits from bench.dist.moe.all_to_all_single_2d.Proofs.GridDelivery
open private Grid.observer_script_ok from bench.dist.moe.all_to_all_single_2d.Proofs.GridRoster
open private projected Follows Follows.mk Follows.pre Follows.ready Follows.waiting pending_initial
  from bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveWorkerSound

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f : Config PC}

/-- Each emission either comes from the grid or is a singleton marker
operation. The staging agent's final idle segment emits nothing. -/
private theorem origin {a : Agent} {pc : PC} {m h t k}
    (eq : ((launch p rows cols (Grid.launch p sms w)).program a).next pc m = .emitGroup h t k) :
    ((Grid.launch p sms w).program a).next pc m = .emitGroup h t k ∨
      (h.actor = a ∧ t = [] ∧ ∃ b : CurrentStreamOrder.Bookkeeping,
        h.event = b.release ∨ h.event = b.acquire) := by
  cases dec : decode p.W a with
  | none =>
    simp only [launch,dec,prepend] at eq
    split at eq
    · contradiction
    split at eq
    · rename_i r _ _
      cases eq
      exact .inr ⟨rfl,rfl,Staging.book r,.inl rfl⟩
    · rename_i s _ _ _
      cases eq
      exact .inr ⟨rfl,rfl,Staging.book s,.inr rfl⟩
    · exact .inl eq
  | some pair =>
    obtain ⟨d,s⟩ := pair
    simp only [launch,dec,program] at eq
    cases pc <;> cases eq
    exact .inr ⟨(of_decode dec).symm,rfl,HostBarrier.midBook d,.inr rfl⟩

theorem single_emit {a : Agent} {pc : PC} {m h t k}
    (eq : ((launch p rows cols (Grid.launch p sms w)).program a).next pc m = .emitGroup h t k) :
    h.actor = a ∧ t = [] := by
  rcases origin eq with base | ⟨own,tail,_⟩
  · exact Grid.singleton base
  · exact ⟨own,tail⟩

private theorem trace_step {a : Agent} {es : List Event} {u v : Config PC} {c : Choice}
    (prog : (launch p rows cols (Grid.launch p sms w)).program a = proxyProgram a es)
    (noPut : ∀ t, Event.initiate t ∉ es)
    (valid : PendingInv (launch p rows cols (Grid.launch p sms w)) u)
    (inv : Follows a es u) (mv : step (launch p rows cols (Grid.launch p sms w)) u c v) :
    Follows a es v := by
  cases mv with
  | @segment b pc seg mem atPC =>
    refine Follows.mk (by simpa [projected,Machine.trace,Occurrence.event?] using (Follows.pre inv)) ?_ ?_
    · intro q h
      dsimp only at h
      by_cases same : a = b
      · rw [← same, Function.update_self] at h
        cases hn : ((launch p rows cols (Grid.launch p sms w)).program a).next pc u.mem <;>
          simp [hn,Next.cursor] at h
      · rw [Function.update_of_ne same] at h
        simpa [projected,Machine.trace,Occurrence.event?] using Follows.ready inv q h
    · intro h t k hw
      dsimp only at hw
      by_cases same : a = b
      · subst same
        rw [Function.update_self,prog,Follows.ready inv _ atPC] at hw
        simp only [proxyProgram] at hw
        split at hw
        · rename_i hit
          simp only [Next.cursor,Option.some.injEq,Cursor.waiting.injEq] at hw
          obtain ⟨rfl,rfl,rfl⟩ := hw
          simp [projected,Machine.trace,Occurrence.event?] at hit ⊢
          exact hit
        · contradiction
      · rw [Function.update_of_ne same] at hw
        simpa [projected,Machine.trace,Occurrence.event?] using Follows.waiting inv h t k hw
  | @fire b h t k final vs pc _ group =>
    obtain ⟨_,_,emit⟩ := valid.2 _ _ _ _ pc
    obtain ⟨own,rfl⟩ := single_emit emit
    cases group with
    | cons _ _ _ _ rest =>
      cases rest
      by_cases same : a = b
      · subst same
        obtain ⟨hit,next⟩ := Follows.waiting inv _ _ _ pc
        refine Follows.mk ?_ ?_ ?_
        · have atNext := List.getElem?_map (f := Prod.mk a) (l := es)
            (i := (projected a u).length)
          rw [hit] at atNext
          simpa [projected,Machine.trace,Occurrence.event?,own] using Grid.pre_snoc (Follows.pre inv) atNext
        · intro q hq
          dsimp only at hq
          rw [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hq
          simp [← hq,next,projected,Machine.trace,Occurrence.event?,own]
        · intro _ _ _ hw
          simp at hw
      · have ne := Ne.symm same
        refine Follows.mk ?_ ?_ ?_
        · simpa [projected,Machine.trace,Occurrence.event?,own,ne] using (Follows.pre inv)
        · intro q hq
          simp only [Function.update_of_ne same] at hq
          simpa [projected,Machine.trace,Occurrence.event?,own,ne] using Follows.ready inv q hq
        · intro g t k hw
          simp only [Function.update_of_ne same] at hw
          simpa [projected,Machine.trace,Occurrence.event?,own,ne] using Follows.waiting inv g t k hw
  | @deliver pre post o b old pend =>
    have ne : o.owner ≠ a := by
      intro same
      obtain ⟨who,q,m,h,t,k,emit,e,he,actor,init⟩ :=
        valid.1 o (by rw [pend]; simp)
      obtain ⟨own,rfl⟩ := single_emit emit
      obtain rfl := List.mem_singleton.mp he
      have eq : who = a := own.symm.trans (actor.trans same)
      rw [eq,prog] at emit
      exact Grid.no_proxy_put emit init noPut
    have pre := Follows.pre inv
    have ready := Follows.ready inv
    have wait := Follows.waiting inv
    apply Follows.mk <;> simp [projected,Machine.trace,Occurrence.event?,ne] at pre ready wait ⊢ <;> assumption

private theorem observer_pre (run : Run (launch p rows cols (Grid.launch p sms w))
    ((launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    (trail : Bool) (r : Fin p.W) :
    projected (observer trail r) f <+: (eventsOf trail p.W sms r).map (Prod.mk (observer trail r)) := by
  let l := launch p rows cols (Grid.launch p sms w)
  let a := observer trail r
  let es := eventsOf trail p.W sms r
  obtain ⟨entry,prog,noPut⟩ := Grid.observer_plan p sms w trail r
  have idle : decode p.W a = none := by
    cases trail
    · exact decode_none (roleOf_mid r)
    · exact decode_none (roleOf_trail r)
  have start : l.start a = some (.proxy 0) := by
    simp only [l,launch,idle,prepend]
    rw [entry]
    cases trail <;> simp [a,observer,roleOf_mid,roleOf_trail]
  have code : l.program a = proxyProgram a es := by
    simp only [l,launch,idle,prepend]
    rw [prog]
    cases trail <;> simp [a,observer,roleOf_mid,roleOf_trail] <;> rfl
  have go {u v ys} (path : Run l u ys v) : PendingInv l u → Follows a es u → Follows a es v := by
    induction path with
    | nil => exact fun _ h => h
    | cons mv _ ih =>
      intro valid inv
      exact ih (PendingInv.step valid mv) (trace_step code noPut valid inv mv)
  refine Follows.pre (go run pending_initial ?_)
  apply Follows.mk <;> simp [Launch.initial,projected,Machine.trace]
  exact fun q h => Option.some.inj (h.symm.trans start)

private theorem other_ok (run : Run (launch p rows cols (Grid.launch p sms w))
    ((launch p rows cols (Grid.launch p sms w)).initial init) cs f)
    (a : Agent) (other : ∀ trail, ∀ r : Fin p.W, a ≠ observer trail r) :
    RosterDiscipline (launch p rows cols (Grid.launch p sms w)) (projected a f) := by
  have closed : (launch p rows cols (Grid.launch p sms w)).Closed (fun _ _ => True) :=
    ⟨fun _ _ _ => trivial, fun _ _ _ _ _ _ _ _ _ => trivial⟩
  apply RosterDiscipline.of_quiet
  intro x hx
  obtain ⟨mem, same⟩ := List.mem_filter.mp hx
  have actor : x.1 = a := of_decide_eq_true same
  rcases Run.sources_within closed run x mem with
    ⟨e, ⟨b, pc, m, h, t, k, _, eq, hit⟩, rfl⟩ |
    ⟨e, tr, ⟨b, pc, m, h, t, k, _, eq, hit⟩, initiated, rfl⟩
  · obtain ⟨own, rfl⟩ := single_emit eq
    obtain rfl := List.mem_singleton.mp hit
    have who : a = b := actor.symm.trans own
    rcases origin eq with base | ⟨_,_,book,release | acquire⟩
    · clear eq
      rename' base => eq
      simp only [Grid.launch, Grid.withRoutes, Grid.program] at eq
      rcases roleOf_cases (W := p.W) b with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
      · simp only [roleOf_send] at eq
        unfold Grid.sender at eq
        split at eq
        · cases eq
        · cases pc <;> cases eq
          simp [Event.bump?]
        · cases pc <;> simp only [proxyProgram] at eq <;> try contradiction
          split at eq
          · rename_i atIdx
            cases eq
            obtain ⟨d, _, ev⟩ := List.mem_map.mp (List.mem_of_getElem? atIdx)
            rw [← ev]
            simp [Event.bump?]
          · contradiction
      · exact (other Bool.false r who).elim
      · simp only [roleOf_copy, launch_program_copy] at eq
        cases pc <;> cases eq
        constructor
        · intro y hy; cases hy
        · intro d cmp n m ev; cases ev; simp [Counter.IsBarrier]
      · exact (other Bool.true r who).elim
      · simp only [hn, launch_program_dummy_of_role p w hn] at eq
        cases eq
    · simp [release,CurrentStreamOrder.Bookkeeping.release,Event.bump?,Counter.IsBarrier]
    · rw [acquire]
      constructor
      · intro y hy; cases hy
      · intro d cmp n m ev; cases ev; simp [Counter.IsBarrier]
  · obtain ⟨_,rfl⟩ := single_emit eq
    obtain rfl := List.mem_singleton.mp hit
    rcases origin eq with base | ⟨_,_,book,release | acquire⟩
    · have completed : tr.completion = _ := (Grid.emits base).2 tr initiated
      simp [Event.bump?,completed,Counter.IsBarrier]
    · rw [release] at initiated
      contradiction
    · rw [acquire] at initiated
      contradiction

/-- Staging and worker operations leave both proxy rosters unchanged. -/
theorem roster_ok (run : Run (launch p rows cols (Grid.launch p sms w))
    ((launch p rows cols (Grid.launch p sms w)).initial init) cs f) :
    RosterDiscipline (launch p rows cols (Grid.launch p sms w)) f.trace := by
  apply RosterDiscipline.of_actors
  intro a
  by_cases obs : ∃ trail, ∃ r : Fin p.W, a = observer trail r
  · obtain ⟨trail,r,rfl⟩ := obs
    exact (Grid.observer_script_ok p sms w trail r).of_prefix (observer_pre run trail r)
  · exact other_ok run a (fun trail r h => obs ⟨trail,r,h⟩)

#axiomsClean origin
/--
info: Trust assumptions used by origin:
  none
-/
#guard_msgs in
#print_trust_assumptions origin

#axiomsClean single_emit
/--
info: Trust assumptions used by single_emit:
  none
-/
#guard_msgs in
#print_trust_assumptions single_emit

#axiomsClean trace_step
/--
info: Trust assumptions used by trace_step:
  none
-/
#guard_msgs in
#print_trust_assumptions trace_step

#axiomsClean observer_pre
/--
info: Trust assumptions used by observer_pre:
  none
-/
#guard_msgs in
#print_trust_assumptions observer_pre

#axiomsClean other_ok
/--
info: Trust assumptions used by other_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions other_ok

#axiomsClean roster_ok
/--
info: Trust assumptions used by roster_ok:
  none
-/
#guard_msgs in
#print_trust_assumptions roster_ok

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
