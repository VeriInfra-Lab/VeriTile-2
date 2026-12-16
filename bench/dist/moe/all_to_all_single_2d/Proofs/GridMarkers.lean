import bench.dist.moe.all_to_all_single_2d.Proofs.GridDrain

/-! D1 (#1472). Only the mid-barrier proxy can increment its own stream
marker, at most once and only at the end of its plan. Neither the strided routes nor
the copy segments modify the marker, even for zero-length payloads. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents Call Issued)
open HostBarrier (midCall midTeam midRound midProxy midMarker midBook)
open private AtPlan AtPlan.mk AtPlan.advance AtPlan.pre singleton plan_aux
  from bench.dist.moe.all_to_all_single_2d.Proofs.GridAdmission
open private write_cell_plain from bench.dist.moe.all_to_all_single_2d.Proofs.Layout
open private PendingInv PendingInv.step from VeriTile.Dist.Judgment
open private deliverMemory bumpMem from VeriTile.Dist.Exec

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState}
  {cs : Schedule} {f : Config PC}

private def ordinary : Event → Prop
  | .initiate _ | .wait .. => True
  | .bump b => ∃ n, b.counter = .rendezvous n
  | _ => False

private theorem ordinary_plan (c : Call) (team : List Call) (iss : Issued)
    (round : VeriTile.Dist.Frontend.TritonDist.Shmem.TeamRound) :
    ∀ e ∈ c.plan team iss round, ordinary e := by
  intro e he
  rcases List.mem_append.mp he with wait | barrier
  · obtain ⟨d, _, hd⟩ := List.mem_flatMap.mp wait
    obtain ⟨a, _, ha⟩ := List.mem_filterMap.mp hd
    split at ha <;> cases ha
    exact True.intro
  · rcases List.mem_cons.mp barrier with rfl | last
    · exact ⟨_, rfl⟩
    · obtain rfl := List.mem_singleton.mp last
      exact True.intro

private def permitted (a : Agent) (e : Event) : Prop :=
  ordinary e ∨ ∃ j : Nat, a = midProxy j ∧ e = (midBook j).release

private theorem proxy_kind {a : Agent} {es : List Event} {pc : PC} {m h t k}
    (eq : (proxyProgram a es).next pc m = .emitGroup h t k)
    (ok : ∀ e ∈ es, permitted a e) :
    h.data = .noValue ∧ permitted a h.event := by
  cases pc <;> simp only [proxyProgram] at eq <;> try contradiction
  split at eq
  · rename_i he
    cases eq
    exact ⟨rfl, ok _ (List.mem_of_getElem? he)⟩
  · contradiction

private theorem marker_kind {a : Agent} {pc : PC} {m h t k}
    (eq : ((launch p sms w).program a).next pc m = .emitGroup h t k) :
    h.data = .noValue ∧ permitted a h.event := by
  simp only [launch, withRoutes, program] at eq
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · simp only [roleOf_send] at eq
    unfold sender at eq
    split at eq
    · cases eq
    · cases pc <;> cases eq
      exact ⟨rfl, .inl True.intro⟩
    · apply proxy_kind eq
      intro e he
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp he
      exact .inl True.intro
  · simp only [roleOf_mid] at eq
    apply proxy_kind eq
    intro e he
    rcases List.mem_append.mp he with plan | rel
    · exact .inl (ordinary_plan _ _ _ _ _ plan)
    · exact .inr ⟨r, rfl, List.mem_singleton.mp rel⟩
  · simp only [roleOf_copy, launch_program_copy] at eq
    cases pc <;> cases eq
    exact ⟨rfl, .inl True.intro⟩
  · simp only [roleOf_trail] at eq
    apply proxy_kind eq
    exact fun e he => .inl (ordinary_plan _ _ _ _ _ he)
  · simp only [hn, launch_program_dummy_of_role p w hn] at eq
    cases eq

private theorem segment_marker {a : Agent} {pc : PC} {s m : DistState} (r : Nat)
    (ok : (((launch p sms w).program a).segment pc).run s = some m) :
    m.cell (midMarker r) = s.cell (midMarker r) := by
  simp only [launch, withRoutes, program] at ok
  rcases roleOf_cases (W := p.W) a with ⟨src,i,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | ⟨d,rfl⟩ | hn
  · simp only [roleOf_send] at ok
    unfold sender at ok
    split at ok <;> cases ok <;> rfl
  · simp only [roleOf_mid] at ok
    cases ok
    rfl
  · simp only [roleOf_copy, launch_program_copy] at ok
    cases pc <;> cases ok <;> try rfl
    unfold Params.copyAllState
    rw [write_cell_plain s d plainRegion_output]
    exact if_neg (by simp [midMarker])
  · simp only [roleOf_trail] at ok
    cases ok
    rfl
  · simp only [hn, launch_program_dummy_of_role p w hn] at ok
    cases ok
    rfl

private theorem delivery_marker (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (r old : Nat) (o : Outstanding) (b : Bump) (ho : o ∈ f.pending)
    (bound : o.transfer.completion = some b) :
    (deliverMemory w f.toMachine o b old).cell (midMarker r) = f.mem.cell (midMarker r) := by
  obtain ⟨src, pid, d, _, _, tr⟩ := pending_route run o ho
  have vals := pending_values run o ho
  rcases o with ⟨owner,t,ticket,values⟩
  dsimp only at tr vals bound
  subst t values
  cases bound
  exact deliverMemory_sendTransfer_frame p w f.toMachine src d ticket old (by
    intro k _ he
    have := congrArg Addr.region he
    simp [midMarker, Params.recvCell, recvAddr] at this)

private def midPlan (p : Params) (sms : Nat) (r : Fin p.W) :=
  (midCall r 0).plan (midTeam p.W 0) (issued p.W sms) midRound

private theorem marker_prefix (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (r : Fin p.W) :
    agentEvents (midProxyOf r) f.history <+: midPlan p sms r ++ [(midBook r).release] := by
  let a := midProxyOf r
  let es := midPlan p sms r ++ [(midBook r).release]
  have start : (launch p sms w).start a = some (.proxy 0) := by
    change Grid.start p w (routes p sms) (midProxyOf r) = _
    simp [Grid.start, roleOf_mid, launch_start_mid]
  have prog : (launch p sms w).program a = proxyProgram a es := by
    change program p sms w (routes p sms) (midProxyOf r) = _
    simp only [program, roleOf_mid]
    rfl
  have noPut : ∀ t, Event.initiate t ∉ es :=
    (plan_aux (midCall r 0) (midTeam p.W 0) (issued p.W sms)
      midRound [(midBook r).release] (by
        intro e he
        obtain rfl := List.mem_singleton.mp he
        exact ⟨(fun _ h => by cases h), rfl⟩)).1
  have go : ∀ {s u ds}, Run (launch p sms w) s ds u → AtPlan a es s → AtPlan a es u := by
    intro s u ds path
    induction path with
    | nil => exact id
    | cons first _ ih => exact fun inv => ih (AtPlan.advance prog noPut inv first)
  exact AtPlan.pre (go run (AtPlan.mk (by simp [Launch.initial]) (by simp [Launch.initial])
    (by simp [Launch.initial, agentEvents]) (by simp [Launch.initial, start, agentEvents])
    (by intro b; cases hb : (launch p sms w).start b <;> simp [Launch.initial, hb])))

private theorem first_release {h : List Event} (r : Fin p.W)
    (pre : h ++ [(midBook r).release] <+: midPlan p sms r ++ [(midBook r).release]) :
    (midBook r).release ∉ h := by
  have len := pre.length_le
  simp only [List.length_append, List.length_singleton] at len
  have sub : h <+: midPlan p sms r :=
    List.prefix_of_prefix_length_le ((List.prefix_append _ _).trans pre)
      (List.prefix_append _ _) (by omega)
  intro mem
  have ordinaryHit := ordinary_plan (midCall r 0) (midTeam p.W 0) (issued p.W sms) midRound
    _ (sub.subset mem)
  simp [ordinary, midBook, CurrentStreamOrder.Bookkeeping.release] at ordinaryHit

private theorem ordinary_fire {h : Emission} {s : Machine} {m os v}
    (fire : Fire (launch p sms w) s h m os v) (ok : ordinary h.event) (r : Nat) :
    m = s.mem ∧ (midBook r).release ≠ h.event := by
  constructor
  · cases fire with
    | bump a b old _ =>
      obtain ⟨n, hn⟩ := ok
      simp [bumpMem, hn]
    | discardAdd => simp [ordinary] at ok
    | _ => first | rfl | contradiction
  · intro eq
    rw [← eq] at ok
    simp [ordinary, midBook, CurrentStreamOrder.Bookkeeping.release] at ok

private theorem marker_fire {a : Agent} {h : Emission} {s : Machine} {m os v} (r : Fin p.W)
    (old : (s.mem.cell (midMarker r)).readAs .nat =
      some (if (midBook r).release ∈ agentEvents (midProxyOf r) s.history then 1 else 0))
    (kind : h.data = .noValue ∧ permitted a h.event)
    (fire : Fire (launch p sms w) s h m os v)
    (pre : agentEvents (midProxyOf r) (s.history ++ [.issued a h]) <+:
      midPlan p sms r ++ [(midBook r).release]) :
    (m.cell (midMarker r)).readAs .nat =
      some (if (midBook r).release ∈ agentEvents (midProxyOf r) (s.history ++ [.issued a h])
        then 1 else 0) := by
  have ev : agentEvents (midProxyOf r) (s.history ++ [.issued a h]) =
      agentEvents (midProxyOf r) s.history ++ (if a = midProxyOf r then [h.event] else []) := by
    by_cases e : a = midProxyOf r <;> simp [agentEvents, e]
  rw [ev] at pre ⊢
  rcases kind with ⟨data, basic | ⟨j, rfl, rel⟩⟩
  · obtain ⟨rfl, ne⟩ := ordinary_fire fire basic r
    split <;> simpa [ne] using old
  · rcases h with ⟨actor, e, d⟩
    dsimp only at data rel
    subst d e
    change Fire _ _ ⟨actor,.bump ⟨.word (midMarker j),.add,1,.atomic .gpu .release⟩,.noValue⟩
      _ _ _ at fire
    cases fire with
    | bump _ _ n read =>
      change ((w.put s.mem (midMarker j) (.of .nat (n+1))).cell (midMarker r)).readAs .nat = _
      by_cases eq : j = r.val
      · subst j
        rw [if_pos (show midProxy r = midProxyOf r from rfl)] at pre ⊢
        have last := first_release r pre
        rw [if_neg last] at old
        have hn : n = 0 := Option.some.inj ((read rfl).symm.trans old)
        rw [w.read_same, hn, if_pos (List.mem_append_right _ List.mem_cons_self)]
        rfl
      · have diff : midMarker r ≠ midMarker j := fun h =>
          eq (Space.global.inj (congrArg Addr.space h.symm))
        rw [w.read_other _ _ _ _ diff, if_neg (fun h => eq (HostBarrier.midProxy_inj h)),
          List.append_nil]
        exact old

private theorem append_step {l : Launch PC} {s u : Config PC} {c : Choice}
    (run : Run l s cs f) (one : step l f c u) : Run l s (cs ++ [c]) u := by
  induction run with
  | nil => exact .cons one (.nil _)
  | cons first _ ih => exact .cons first (ih one)

private theorem marker_step {s u : Config PC} {c : Choice} (r : Fin p.W)
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs s)
    (one : step (launch p sms w) s c u)
    (waiting : PendingInv (launch p sms w) s)
    (old : (s.mem.cell (midMarker r)).readAs .nat =
      some (if (midBook r).release ∈ agentEvents (midProxyOf r) s.history then 1 else 0)) :
    (u.mem.cell (midMarker r)).readAs .nat =
      some (if (midBook r).release ∈ agentEvents (midProxyOf r) u.history then 1 else 0) := by
  have pre := marker_prefix (append_step run one) r
  cases one with
  | @segment a pc seg m _ code _ _ success =>
    subst seg
    dsimp only
    rw [segment_marker r.val success]
    simpa [agentEvents] using old
  | @fire a h t k final values atPC _ events =>
    obtain ⟨pc, mem, eq⟩ := waiting.2 a h t k atPC
    obtain ⟨_, rfl⟩ := singleton eq
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      exact marker_fire r old (marker_kind eq) fire pre
  | @deliver xs ys o b n pend bound _ _ _ _ _ =>
    have keep := delivery_marker run r n o b (by simp [pend]) bound
    dsimp only
    change ((deliverMemory w s.toMachine o b n).cell (midMarker r)).readAs .nat = _
    rw [keep]
    simpa [agentEvents] using old

/-- Exact value on every reachable prefix, with no capacity, width or
completion requirement. The event is in this rank's proxy projection. -/
theorem marker_value (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (r : Fin p.W) :
    (f.mem.cell (midMarker r)).readAs .nat =
      some (if (midBook r).release ∈ agentEvents (midProxyOf r) f.history then 1 else 0) := by
  let l := launch p sms w
  let value := fun s : Config PC => (s.mem.cell (midMarker r)).readAs .nat =
    some (if (midBook r).release ∈ agentEvents (midProxyOf r) s.history then 1 else 0)
  have go : ∀ {s u xs ys}, Run l (l.initial init) xs s → Run l s ys u →
      PendingInv l s → value s → value u := by
    intro s u xs ys pre path
    induction path generalizing xs with
    | nil => exact fun _ => id
    | cons first _ ih =>
      intro inv val
      exact ih (append_step pre first) (PendingInv.step inv first) (marker_step r pre first inv val)
  exact go (.nil _) run ⟨by simp [Launch.initial], fun a h t k hp => by
    cases e : l.start a <;> simp [Launch.initial, e] at hp⟩ (by
      simpa [value, Launch.initial, agentEvents] using fresh r)

theorem marker_released (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (r : Fin p.W)
    (mem : (midBook r).release ∈ agentEvents (midProxyOf r) f.history) :
    (f.mem.cell (midMarker r)).readAs .nat = some 1 := by
  rw [marker_value run fresh r, if_pos mem]

theorem marker_fresh (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (fresh : FreshMidMarkers p.W init) (r : Fin p.W)
    (absent : (midBook r).release ∉ agentEvents (midProxyOf r) f.history) :
    (f.mem.cell (midMarker r)).readAs .nat = some 0 := by
  rw [marker_value run fresh r, if_neg absent]

#axiomsClean ordinary_plan
/--
info: Trust assumptions used by ordinary_plan:
  none
-/
#guard_msgs in
#print_trust_assumptions ordinary_plan

#axiomsClean proxy_kind
/--
info: Trust assumptions used by proxy_kind:
  none
-/
#guard_msgs in
#print_trust_assumptions proxy_kind

#axiomsClean marker_kind
/--
info: Trust assumptions used by marker_kind:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_kind

#axiomsClean segment_marker
/--
info: Trust assumptions used by segment_marker:
  none
-/
#guard_msgs in
#print_trust_assumptions segment_marker

#axiomsClean delivery_marker
/--
info: Trust assumptions used by delivery_marker:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_marker

#axiomsClean marker_prefix
/--
info: Trust assumptions used by marker_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_prefix

#axiomsClean first_release
/--
info: Trust assumptions used by first_release:
  none
-/
#guard_msgs in
#print_trust_assumptions first_release

#axiomsClean ordinary_fire
/--
info: Trust assumptions used by ordinary_fire:
  none
-/
#guard_msgs in
#print_trust_assumptions ordinary_fire

#axiomsClean marker_fire
/--
info: Trust assumptions used by marker_fire:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_fire

#axiomsClean append_step
/--
info: Trust assumptions used by append_step:
  none
-/
#guard_msgs in
#print_trust_assumptions append_step

#axiomsClean marker_step
/--
info: Trust assumptions used by marker_step:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_step

#axiomsClean marker_value
/--
info: Trust assumptions used by marker_value:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_value

#axiomsClean marker_released
/--
info: Trust assumptions used by marker_released:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_released

#axiomsClean marker_fresh
/--
info: Trust assumptions used by marker_fresh:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_fresh

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
