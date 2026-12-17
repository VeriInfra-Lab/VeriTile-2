import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFootprint

/-! D1 #1472. Replacing the aggregate copy with one receiver CTA per
source preserves both observer rosters under arbitrary interleavings.
Only the local footprint proof depends on the receiver tile geometry. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Grid (observer eventsOf)
open private PendingInv PendingInv.step from VeriTile.Dist.Judgment
open private Grid.singleton Grid.pre_snoc
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private Grid.no_proxy_put from bench.dist.moe.all_to_all_single_2d.Proofs.GridDrain
open private Grid.emits from bench.dist.moe.all_to_all_single_2d.Proofs.GridDelivery
open private Grid.observer_script_ok from bench.dist.moe.all_to_all_single_2d.Proofs.GridRoster

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f : Config PC}

private theorem single_emit {a : Agent} {pc : PC} {m h t k}
    (eq : ((plug p rows cols (Grid.launch p sms w)).program a).next pc m = .emitGroup h t k) :
    h.actor = a ∧ t = [] := by
  cases dec : decode p.W a with
  | none =>
    simp only [plug, dec] at eq
    exact Grid.singleton eq
  | some pair =>
    obtain ⟨d,s⟩ := pair
    rw [of_decode dec, program_worker] at eq
    cases pc <;> cases eq
    exact ⟨(of_decode dec).symm,rfl⟩

private theorem pending_initial {l : Launch PC} : PendingInv l (l.initial init) := by
  refine ⟨by simp [Launch.initial], ?_⟩
  intro b
  cases h : l.start b <;> simp [Launch.initial, h]

/-- Even the new workers emit as their own CTA, never as a sibling
thread or as a different program. -/
theorem owner_eq (run : Run (plug p rows cols (Grid.launch p sms w))
    ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (x : Occurrence) (hx : x ∈ f.history) (a : Agent) (eq : x.program? = some a) :
    x.owner = a := by
  let l := plug p rows cols (Grid.launch p sms w)
  let same := fun (u : Config PC) => ∀ y ∈ u.history, ∀ b, y.program? = some b → y.owner = b
  have go {u v xs} (path : Run l u xs v) : PendingInv l u → same u → same v := by
    induction path with
    | nil => exact fun _ h => h
    | cons mv _ ih =>
      intro inv old
      apply ih (PendingInv.step inv mv)
      intro y hy b hb
      cases mv with
      | segment =>
        rcases List.mem_append.mp hy with earlier | last
        · exact old y earlier b hb
        obtain rfl := List.mem_singleton.mp last
        exact Option.some.inj hb
      | @fire who h t k _ _ pc _ group =>
        obtain ⟨_,_,emit⟩ := inv.2 _ _ _ _ pc
        obtain ⟨own,rfl⟩ := single_emit emit
        cases group with
        | cons _ _ _ _ rest =>
          cases rest
          rcases List.mem_append.mp hy with earlier | last
          · exact old y earlier b hb
          obtain rfl := List.mem_singleton.mp last
          exact own.trans (Option.some.inj hb)
      | deliver =>
        rcases List.mem_append.mp hy with earlier | last
        · exact old y earlier b hb
        obtain rfl := List.mem_singleton.mp last
        contradiction
  exact go run pending_initial (by simp [same,Launch.initial]) x hx a eq

private def projected (a : Agent) (u : Config PC) : Trace :=
  u.trace.filter (fun x => decide (x.1 = a))

private structure Follows (a : Agent) (es : List Event) (u : Config PC) : Prop where
  pre : projected a u <+: es.map (Prod.mk a)
  ready : ∀ q, u.pc a = some (.ready q) → q = .proxy (projected a u).length
  waiting : ∀ h t k, u.pc a = some (.waiting h t k) →
    es[(projected a u).length]? = some h.event ∧
    ∀ vs, k vs = .proxy ((projected a u).length + 1)

private theorem trace_step {a : Agent} {es : List Event} {u v : Config PC} {c : Choice}
    (prog : (plug p rows cols (Grid.launch p sms w)).program a = proxyProgram a es)
    (noPut : ∀ t, Event.initiate t ∉ es)
    (valid : PendingInv (plug p rows cols (Grid.launch p sms w)) u)
    (inv : Follows a es u) (mv : step (plug p rows cols (Grid.launch p sms w)) u c v) :
    Follows a es v := by
  cases mv with
  | @segment b pc seg mem atPC =>
    refine ⟨by simpa [projected,Machine.trace,Occurrence.event?] using inv.pre,?_,?_⟩
    · intro q h
      dsimp only at h
      by_cases same : a = b
      · rw [← same, Function.update_self] at h
        cases hn : ((plug p rows cols (Grid.launch p sms w)).program a).next pc u.mem <;>
          simp [hn,Next.cursor] at h
      · rw [Function.update_of_ne same] at h
        simpa [projected,Machine.trace,Occurrence.event?] using inv.ready q h
    · intro h t k hw
      dsimp only at hw
      by_cases same : a = b
      · subst same
        rw [Function.update_self,prog,inv.ready _ atPC] at hw
        simp only [proxyProgram] at hw
        split at hw
        · rename_i hit
          simp only [Next.cursor,Option.some.injEq,Cursor.waiting.injEq] at hw
          obtain ⟨rfl,rfl,rfl⟩ := hw
          simp [projected,Machine.trace,Occurrence.event?] at hit ⊢
          exact hit
        · contradiction
      · rw [Function.update_of_ne same] at hw
        simpa [projected,Machine.trace,Occurrence.event?] using inv.waiting h t k hw
  | @fire b h t k final vs pc _ group =>
    obtain ⟨_,_,emit⟩ := valid.2 _ _ _ _ pc
    obtain ⟨own,rfl⟩ := single_emit emit
    cases group with
    | cons _ _ _ _ rest =>
      cases rest
      by_cases same : a = b
      · subst same
        obtain ⟨hit,next⟩ := inv.waiting _ _ _ pc
        refine ⟨?_,?_,?_⟩
        · have atNext := List.getElem?_map (f := Prod.mk a) (l := es)
            (i := (projected a u).length)
          rw [hit] at atNext
          simpa [projected,Machine.trace,Occurrence.event?,own] using Grid.pre_snoc inv.pre atNext
        · intro q hq
          dsimp only at hq
          rw [Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hq
          simp [← hq,next,projected,Machine.trace,Occurrence.event?,own]
        · intro _ _ _ hw
          simp at hw
      · have ne := Ne.symm same
        refine ⟨?_,?_,?_⟩
        · simpa [projected,Machine.trace,Occurrence.event?,own,ne] using inv.pre
        · intro q hq
          simp only [Function.update_of_ne same] at hq
          simpa [projected,Machine.trace,Occurrence.event?,own,ne] using inv.ready q hq
        · intro g t k hw
          simp only [Function.update_of_ne same] at hw
          simpa [projected,Machine.trace,Occurrence.event?,own,ne] using inv.waiting g t k hw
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
    rcases inv with ⟨pre,ready,wait⟩
    constructor <;> simp [projected,Machine.trace,Occurrence.event?,ne] at pre ready wait ⊢ <;> assumption

private theorem observer_pre (run : Run (plug p rows cols (Grid.launch p sms w))
    ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (trail : Bool) (r : Fin p.W) :
    projected (observer trail r) f <+: (eventsOf trail p.W sms r).map (Prod.mk (observer trail r)) := by
  let l := plug p rows cols (Grid.launch p sms w)
  let a := observer trail r
  let es := eventsOf trail p.W sms r
  obtain ⟨entry,prog,noPut⟩ := Grid.observer_plan p sms w trail r
  have idle : decode p.W a = none := by
    cases trail
    · exact decode_none (roleOf_mid r)
    · exact decode_none (roleOf_trail r)
  have start : l.start a = some (.proxy 0) := by
    simp only [l,plug,idle]
    cases trail <;> simp [a,observer,roleOf_mid,roleOf_trail] at entry ⊢ <;> exact entry
  have code : l.program a = proxyProgram a es := by
    simp only [l,plug,idle]
    exact prog
  have go {u v ys} (path : Run l u ys v) : PendingInv l u → Follows a es u → Follows a es v := by
    induction path with
    | nil => exact fun _ h => h
    | cons mv _ ih =>
      intro valid inv
      exact ih (PendingInv.step valid mv) (trace_step code noPut valid inv mv)
  refine (go run pending_initial ?_).pre
  constructor <;> simp [Launch.initial,projected,Machine.trace]
  exact fun q h => Option.some.inj (h.symm.trans start)

private theorem other_ok (run : Run (plug p rows cols (Grid.launch p sms w))
    ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (a : Agent) (other : ∀ trail, ∀ r : Fin p.W, a ≠ observer trail r) :
    RosterDiscipline (plug p rows cols (Grid.launch p sms w)) (projected a f) := by
  have closed : (plug p rows cols (Grid.launch p sms w)).Closed (fun _ _ => True) :=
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
    cases dec : decode p.W b with
    | some xy =>
      obtain ⟨d,s⟩ := xy
      rw [of_decode dec,program_worker] at eq
      cases pc <;> cases eq
      constructor
      · intro y hy; cases hy
      · intro d cmp n m ev; cases ev; simp [Counter.IsBarrier]
    | none =>
      simp only [plug, dec, Grid.launch, Grid.withRoutes, Grid.program] at eq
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
  · obtain ⟨_, rfl⟩ := single_emit eq
    obtain rfl := List.mem_singleton.mp hit
    cases dec : decode p.W b with
    | some xy =>
      obtain ⟨d,s⟩ := xy
      rw [of_decode dec,program_worker] at eq
      cases pc <;> cases eq
      cases initiated
    | none =>
      simp only [plug,dec] at eq
      have completed : tr.completion = _ := (Grid.emits eq).2 tr initiated
      simp [Event.bump?, completed, Counter.IsBarrier]

/-- Workers wait on marker words, leaving the two proxy rosters unchanged. -/
theorem roster_ok (run : Run (plug p rows cols (Grid.launch p sms w))
    ((plug p rows cols (Grid.launch p sms w)).initial init) cs f) :
    RosterDiscipline (plug p rows cols (Grid.launch p sms w)) f.trace := by
  apply RosterDiscipline.of_actors
  intro a
  by_cases obs : ∃ trail, ∃ r : Fin p.W, a = observer trail r
  · obtain ⟨trail,r,rfl⟩ := obs
    exact (Grid.observer_script_ok p sms w trail r).of_prefix (observer_pre run trail r)
  · exact other_ok run a (fun trail r h => obs ⟨trail,r,h⟩)

/-- Each worker contributes one variable footprint. The grid supplies
the remaining local segments, including all the control proxies. -/
theorem sound_of_footprints (cap : p.FitsCapacity) (width : 0 < p.H)
    (foot : ∀ d s, (segment p rows cols d s).FootprintSound) :
    SoundLaunch (plug p rows cols (Grid.launch p sms w)) where
  localNext a := by
    cases dec : decode p.W a with
    | none =>
      simp only [plug,dec]
      exact (Grid.sound p sms w cap width).localNext a
    | some xy =>
      obtain ⟨d,s⟩ := xy
      rw [of_decode dec,program_worker]
      exact fun _ _ _ _ _ => rfl
  footprints a pc := by
    cases dec : decode p.W a with
    | none =>
      simp only [plug,dec]
      exact (Grid.sound p sms w cap width).footprints a pc
    | some xy =>
      obtain ⟨d,s⟩ := xy
      rw [of_decode dec,program_worker]
      cases pc <;> first | exact foot d s | exact idleSeg_footprintSound _
  pidLength a c active cta := by
    cases dec : decode p.W a with
    | none =>
      apply Grid.grid_pid p sms w a c _ cta
      simp only [plug,dec] at active
      split at active <;> first | exact active | contradiction
    | some xy =>
      obtain ⟨d,s⟩ := xy
      rw [of_decode dec] at cta
      cases Option.some.inj cta
      rfl
  groups a _ _ _ _ _ eq := by
    obtain ⟨actor,rfl⟩ := single_emit eq
    refine ⟨Or.inl rfl,?_⟩
    intro x hx
    obtain rfl := List.mem_singleton.mp hx
    rw [actor]
    cases a <;> simp [Agent.within,Agent.rankOf,Agent.cta?]
  nestedPath _ _ _ run x hx y hy a xp yp := by
    rw [owner_eq run x hx a xp,owner_eq run y hy a yp]
    exact Or.inl (by cases a <;> simp [Agent.within,Agent.rankOf,Agent.cta?])
  uniqueThreadPath _ _ _ run x hx y hy _ _ _ ox oy a b xp yp :=
    (owner_eq run x hx a xp).symm.trans (ox.trans (oy.symm.trans (owner_eq run y hy b yp)))
  rosters _ _ _ run := roster_ok run

/-- Soundness of the launch with all compiled receiver workers.
Progress, freedom from races and the received values are separate claims. -/
theorem sound (cap : p.FitsCapacity) (width : 0 < p.H)
    (safe : ∀ d s, Shape p d s rows cols) :
    SoundLaunch (plug p rows cols (Grid.launch p sms w)) :=
  sound_of_footprints cap width (fun d s => segment_sound (safe d s))

#axiomsClean single_emit
/--
info: Trust assumptions used by single_emit:
  none
-/
#guard_msgs in
#print_trust_assumptions single_emit

#axiomsClean pending_initial
/--
info: Trust assumptions used by pending_initial:
  none
-/
#guard_msgs in
#print_trust_assumptions pending_initial

#axiomsClean owner_eq
/--
info: Trust assumptions used by owner_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions owner_eq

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

#axiomsClean sound_of_footprints
/--
info: Trust assumptions used by sound_of_footprints:
  none
-/
#guard_msgs in
#print_trust_assumptions sound_of_footprints

#axiomsClean sound
/--
info: Trust assumptions used by sound:
  none
-/
#guard_msgs in
#print_trust_assumptions sound

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed
