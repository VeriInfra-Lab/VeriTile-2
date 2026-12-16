import bench.dist.moe.all_to_all_single_2d.Proofs.Grid

/-! #1472. The two host barrier calls of the unsigned D1 grid.
The proxies run the physical issuers' plans even when one CTA has several
destinations. Admission is a prefix property, independent of whether the
count has yet been reached. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (Call Issued agentEvents barrierArrivals)
open HostBarrier (midCall midTeam midRound trailCall trailTeam trailRound)
open private next_agentEvent isBarrierEvent from bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall

/-- Changing the number of transfers per CTA does not introduce another
issuer. The idle senders are omitted entirely. -/
private theorem subteam {d : Call} {team : List Call} {W : Nat}
    (base : d.TeamAdmitted team (HostBarrier.d1Issued W)) (sms : Nat) :
    d.TeamAdmitted team (issued W sms) := by
  refine ⟨base.member, base.distinct, fun k hk => ?_⟩
  have h := base.admitted k hk
  have sub : ∀ x, ∀ e ∈ issued W sms x, (e.1, 1) ∈ HostBarrier.d1Issued W x := by
    intro x e he
    unfold issued at he
    unfold HostBarrier.d1Issued
    split <;> rename_i hs
    · rw [if_pos hs] at he
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp he
      exact List.mem_map.mpr ⟨i, List.mem_range.mpr
        (lt_of_lt_of_le (List.mem_range.mp hi) (Nat.min_le_left _ _)), rfl⟩
    · simp [hs] at he
  exact ⟨h.streamRank, h.proxyCta, h.submitted, h.joins,
    fun x hx e he => h.localIssuers x hx (e.1,1) (sub x e he),
    fun x hx e he => h.proxyFresh x hx (e.1,1) (sub x e he)⟩

private theorem proxy_emit {a : Agent} {es : List Event} {pc : PC} {m h t k}
    (eq : (proxyProgram a es).next pc m = .emitGroup h t k) :
    h.actor = a ∧ t = [] := by
  cases pc <;> simp only [proxyProgram] at eq <;> try contradiction
  split at eq <;> cases eq
  exact ⟨rfl, rfl⟩

private theorem singleton {p : Params} {sms : Nat} {w : CellWrites} {a : Agent}
    {pc : PC} {m h t k}
    (eq : ((launch p sms w).program a).next pc m = .emitGroup h t k) :
    h.actor = a ∧ t = [] := by
  simp only [launch, withRoutes, program] at eq
  rcases roleOf_cases (W := p.W) a with ⟨s,i,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | ⟨r,rfl⟩ | hn
  · simp only [roleOf_send] at eq
    unfold sender at eq
    split at eq
    · cases eq
    · cases pc <;> cases eq
      exact ⟨rfl,rfl⟩
    · exact proxy_emit eq
  · simp only [roleOf_mid] at eq
    exact proxy_emit eq
  · simp only [roleOf_copy, launch_program_copy] at eq
    cases pc <;> cases eq
    exact ⟨rfl,rfl⟩
  · simp only [roleOf_trail] at eq
    exact proxy_emit eq
  · simp only [hn, launch_program_dummy_of_role p w hn] at eq
    cases eq

private def Clean (a : Agent) : Occurrence → Prop
  | .issued b e => e.actor = b
  | .segment b R W => b = a → R = ∅ ∧ W = ∅
  | .delivered b _ _ => b ≠ a

/-- Remember the next proxy event across the segment/fire split.
In particular no delivery can add a spurious arrival for this proxy. -/
private structure AtPlan (a : Agent) (es : List Event) (s : Config PC) : Prop where
  hist : ∀ o ∈ s.history, Clean a o
  pending : ∀ o ∈ s.pending, o.owner ≠ a
  pre : agentEvents a s.history <+: es
  ready : ∀ pc, s.pc a = some (.ready pc) → pc = .proxy (agentEvents a s.history).length
  waiting : ∀ b h t k, s.pc b = some (.waiting h t k) →
    h.actor = b ∧ t = [] ∧ (b = a →
      es[(agentEvents a s.history).length]? = some h.event ∧
      ∀ vs, k vs = .proxy ((agentEvents a s.history).length + 1))

private theorem pre_snoc {α} {xs ys : List α} {x}
    (pre : xs <+: ys) (atNext : ys[xs.length]? = some x) : xs ++ [x] <+: ys := by
  obtain ⟨tail, rfl⟩ := pre
  cases tail with
  | nil => simp at atNext
  | cons y tail =>
    simp at atNext
    subst y
    exact ⟨tail, by simp⟩

private theorem fire_preserves {l : Launch PC} {a : Agent} {s : Machine}
    {x mem pending v} (fire : Fire l s x mem pending v)
    (prior : ∀ o ∈ s.pending, o.owner ≠ a)
    (exclude : x.actor = a → ∀ t, x.event ≠ .initiate t) :
    ∀ o ∈ pending, o.owner ≠ a := by
  cases fire with
  | initiate b t _ =>
    intro o ho
    rcases List.mem_cons.mp ho with rfl | ho
    · exact fun h => exclude h t rfl
    · exact prior o ho
  | _ => exact prior

private theorem AtPlan.advance {p : Params} {sms : Nat} {w : CellWrites}
    {a : Agent} {es : List Event} {s u : Config PC} {c : Choice}
    (prog : (launch p sms w).program a = proxyProgram a es)
    (noPut : ∀ t, Event.initiate t ∉ es)
    (inv : AtPlan a es s) (st : step (launch p sms w) s c u) : AtPlan a es u := by
  cases st with
  | @segment b pc seg mem atPC code _ _ _ =>
    have ev : agentEvents a (s.history ++ [.segment b (seg.reads s.mem) (seg.writes s.mem)]) =
        agentEvents a s.history := by simp [agentEvents]
    refine ⟨?_, inv.pending, by dsimp only; rw [ev]; exact inv.pre, ?_, ?_⟩
    · intro o ho
      rcases List.mem_append.mp ho with old | last
      · exact inv.hist o old
      · obtain rfl := List.mem_singleton.mp last
        intro eq
        rw [code, eq, prog]
        exact ⟨rfl, rfl⟩
    · intro q h
      dsimp only at h ⊢
      rw [ev]
      by_cases eq : a = b
      · rw [← eq, Function.update_self] at h
        cases hn : ((launch p sms w).program a).next pc s.mem <;> simp [hn, Next.cursor] at h
      · rw [Function.update_of_ne eq] at h
        exact inv.ready q h
    · intro d h t k hw
      dsimp only at hw ⊢
      rw [ev]
      by_cases eq : d = b
      · subst d
        rw [Function.update_self] at hw
        cases hn : ((launch p sms w).program b).next pc s.mem with
        | finish => simp [hn, Next.cursor] at hw
        | emitGroup x xs cont =>
          simp only [hn, Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hw
          obtain ⟨rfl,rfl,rfl⟩ := hw
          have own := singleton hn
          refine ⟨own.1, own.2, ?_⟩
          rintro rfl
          rw [prog, inv.ready _ atPC] at hn
          simp only [proxyProgram] at hn
          split at hn
          · rename_i hget
            cases hn
            exact ⟨hget, fun _ => rfl⟩
          · contradiction
      · rw [Function.update_of_ne eq] at hw
        exact inv.waiting _ _ _ _ hw
  | @fire b h t k final values atPC _ events =>
    obtain ⟨own, rfl, advance⟩ := inv.waiting _ _ _ _ atPC
    cases events with
    | cons _ _ _ fire rest =>
      cases rest
      have ev : agentEvents a (s.history ++ [.issued b h]) =
          agentEvents a s.history ++ (if b = a then [h.event] else []) := by
        by_cases he : b = a <;> simp [agentEvents, he]
      refine ⟨?_, fire_preserves fire inv.pending ?_, ?_, ?_, ?_⟩
      · intro o ho
        rcases List.mem_append.mp ho with old | last
        · exact inv.hist o old
        · obtain rfl := List.mem_singleton.mp last
          exact own
      · intro he t eq
        have got := (advance (own.symm.trans he)).1
        rw [eq] at got
        exact noPut _ (List.mem_of_getElem? got)
      · dsimp only
        rw [ev]
        split
        · rename_i eq
          exact pre_snoc inv.pre (advance eq).1
        · simpa using inv.pre
      · intro q hq
        dsimp only at hq ⊢
        rw [ev]
        by_cases eq : b = a
        · rw [if_pos eq]
          rw [eq, Function.update_self, Option.some.injEq, Cursor.ready.injEq] at hq
          rw [← hq, (advance eq).2, List.length_append, List.length_singleton]
        · rw [Function.update_of_ne (Ne.symm eq)] at hq
          simpa [eq] using inv.ready q hq
      · intro d x xs cont hw
        dsimp only at hw ⊢
        by_cases eq : d = b
        · rw [eq, Function.update_self] at hw
          cases hw
        rw [Function.update_of_ne eq] at hw
        obtain ⟨act, nil, before⟩ := inv.waiting _ _ _ _ hw
        refine ⟨act, nil, fun hd => ?_⟩
        rw [ev, if_neg (show b ≠ a from fun he => eq (hd.trans he.symm)), List.append_nil]
        exact before hd
  | @deliver pre post o _ _ pending _ _ _ _ _ _ =>
    have ev : agentEvents a (s.history ++ [.delivered o.owner o.transfer o.start]) =
        agentEvents a s.history := by simp [agentEvents]
    refine ⟨?_, ?_, by dsimp only; rw [ev]; exact inv.pre, ?_, ?_⟩
    · intro x hx
      rcases List.mem_append.mp hx with old | last
      · exact inv.hist x old
      · obtain rfl := List.mem_singleton.mp last
        exact inv.pending o (by simp [pending])
    · intro x hx
      exact inv.pending x (by
        simp only [pending, List.mem_append, List.mem_cons]
        exact (List.mem_append.mp hx).imp_right Or.inr)
    · dsimp only; rw [ev]; exact inv.ready
    · dsimp only; rw [ev]; exact inv.waiting

private theorem count_arrivals (a : Agent) (h : History) (clean : ∀ o ∈ h, Clean a o) :
    barrierArrivals a h = (agentEvents a h).countP isBarrierEvent := by
  induction h with
  | nil => rfl
  | cons x xs ih =>
    have first := clean x List.mem_cons_self
    have rest := ih (fun o ho => clean o (List.mem_cons_of_mem _ ho))
    unfold barrierArrivals agentEvents at rest ⊢
    cases x with
    | segment => exact rest
    | delivered b t i =>
      change b ≠ a at first
      simpa [Occurrence.event?, first] using rest
    | issued b e =>
      change e.actor = b at first
      simp only [Occurrence.event?] at rest
      by_cases he : b = a <;> simp [List.countP_cons, Occurrence.event?, first, he, rest]
      rfl

private theorem plan_aux (d : Call) (team : List Call) (iss : Issued)
    (round : VeriTile.Dist.Frontend.TritonDist.Shmem.TeamRound) (extra : List Event)
    (extra_ok : ∀ e ∈ extra, (∀ t, e ≠ .initiate t) ∧ isBarrierEvent e = false) :
    let es := d.plan team iss round ++ extra
    (∀ t, Event.initiate t ∉ es) ∧ es.countP isBarrierEvent = 1 := by
  have only : ∀ e ∈ team.flatMap (·.waits iss), (∀ t, e ≠ .initiate t) ∧ isBarrierEvent e = false := by
    intro e he
    obtain ⟨k, _, hk⟩ := List.mem_flatMap.mp he
    obtain ⟨b, _, hb⟩ := List.mem_filterMap.mp hk
    split at hb <;> cases hb
    exact ⟨(fun _ h => by cases h), rfl⟩
  dsimp only [Call.plan]
  constructor
  · intro t ht
    rcases List.mem_append.mp ht with member | member
    · rcases List.mem_append.mp member with h | h
      · exact (only _ h).1 t rfl
      · simp [VeriTile.Dist.Frontend.TritonDist.Shmem.Barrier.events] at h
    · exact (extra_ok _ member).1 t rfl
  · rw [List.countP_append, List.countP_append,
      List.countP_eq_zero.mpr (fun e h => by simp [(only e h).2]),
      show extra.countP isBarrierEvent = 0 from List.countP_eq_zero.mpr (fun e h => by simp [(extra_ok e h).2])]
    rfl

private theorem proxy_run {p : Params} {sms : Nat} {w : CellWrites} {init cs f}
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    (d : Call) (team : List Call) (round : VeriTile.Dist.Frontend.TritonDist.Shmem.TeamRound)
    (extra : List Event)
    (extra_ok : ∀ e ∈ extra, (∀ t, e ≠ .initiate t) ∧ isBarrierEvent e = false)
    (start : (launch p sms w).start d.proxy = some (.proxy 0))
    (prog : (launch p sms w).program d.proxy =
      proxyProgram d.proxy (d.plan team (issued p.W sms) round ++ extra)) :
    d.RunsPlanFirst (d.plan team (issued p.W sms) round) f.history ∧
      barrierArrivals d.proxy f.history ≤ 1 := by
  let plan := d.plan team (issued p.W sms) round
  obtain ⟨noPut, count⟩ := plan_aux d team (issued p.W sms) round extra extra_ok
  have go : ∀ {s u ds}, Run (launch p sms w) s ds u →
      AtPlan d.proxy (plan ++ extra) s → AtPlan d.proxy (plan ++ extra) u := by
    intro s u ds r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun st => ih (st.advance prog noPut first)
  have inv := go run ⟨by simp [Launch.initial], by simp [Launch.initial],
    by simp [Launch.initial, agentEvents], by simp [Launch.initial, start, agentEvents],
    by intro b; cases hb : (launch p sms w).start b <;> simp [Launch.initial, hb]⟩
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro i a e hi he
    have h : e.actor = a := inv.hist _ (List.mem_of_getElem? hi)
    exact h.symm.trans he
  · intro i x hi actor bound
    have clean := inv.hist x (List.mem_of_getElem? hi)
    cases x with
    | delivered => trivial
    | segment a r w => exact clean (Option.some.inj actor)
    | issued a e =>
      have ha : a = d.proxy := Option.some.inj actor
      subst ha
      refine ⟨clean, ?_⟩
      have next := next_agentEvent hi
      have lt := (List.getElem?_eq_some_iff.mp next).1
      obtain ⟨tail, eq⟩ := inv.pre
      rw [← List.getElem?_append_left (l₂ := extra) (Nat.lt_of_succ_lt bound),
        ← eq, List.getElem?_append_left lt]
      exact next
  · rw [count_arrivals _ _ inv.hist]
    exact (List.IsPrefix.countP_le (p := isBarrierEvent) inv.pre).trans count.le

/-- Every reachable prefix respects both §5.9 plans. Each proxy executes
only its own ordered events, uses no payload segment, and arrives at most
once. This does not assert that the waits have already fired. -/
theorem barriers_admitted (p : Params) (sms : Nat) (w : CellWrites) (init : DistState)
    {cs f} (run : Run (launch p sms w) ((launch p sms w).initial init) cs f) (r : Fin p.W) :
    (midCall r 0).RunAdmitted (midTeam p.W 0) (issued p.W sms) midRound
      (launch p sms w) f.history ∧
    (trailCall r 0).RunAdmitted (trailTeam p.W 0) (issued p.W sms) trailRound
      (launch p sms w) f.history := by
  have mid : ∀ d ∈ midTeam p.W 0,
      d.RunsPlanFirst (d.plan (midTeam p.W 0) (issued p.W sms) midRound) f.history ∧
      barrierArrivals d.proxy f.history ≤ 1 := by
    intro d hd
    obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hd
    let i : Fin p.W := ⟨j, List.mem_range.mp hj⟩
    apply proxy_run run _ _ _ [(HostBarrier.midBook j).release]
    · intro e he
      obtain rfl := List.mem_singleton.mp he
      exact ⟨(fun _ h => by cases h), rfl⟩
    · change start p w (routes p sms) (midProxyOf i) = _
      simp [start, roleOf_mid, launch_start_mid]
    · change program p sms w (routes p sms) (midProxyOf i) = _
      simp only [program, roleOf_mid]
      rfl
  have trail : ∀ d ∈ trailTeam p.W 0,
      d.RunsPlanFirst (d.plan (trailTeam p.W 0) (issued p.W sms) trailRound) f.history ∧
      barrierArrivals d.proxy f.history ≤ 1 := by
    intro d hd
    obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hd
    let i : Fin p.W := ⟨j, List.mem_range.mp hj⟩
    apply proxy_run run _ _ _ []
    · simp
    · change start p w (routes p sms) (trailProxyOf i) = _
      simp [start, roleOf_trail, launch_start_trail]
    · change program p sms w (routes p sms) (trailProxyOf i) = _
      simp only [program, roleOf_trail, List.append_nil]
      rfl
  exact ⟨⟨subteam (HostBarrier.midTeam_admitted _ _ r.isLt) sms,
    fun d h => (mid d h).1, rfl, by simp [launch, withRoutes, SingleCall.launch, midCounter, midRoster],
    fun d h => (mid d h).2⟩,
    ⟨subteam (HostBarrier.trailTeam_admitted _ _ r.isLt) sms,
    fun d h => (trail d h).1, rfl,
    by simp [launch, withRoutes, SingleCall.launch, midCounter, trailCounter, trailRoster,
      VeriTile.Dist.HostBarrier.counter, midRound, trailRound],
    fun d h => (trail d h).2⟩⟩

#axiomsClean barriers_admitted
#print_trust_assumptions barriers_admitted

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
