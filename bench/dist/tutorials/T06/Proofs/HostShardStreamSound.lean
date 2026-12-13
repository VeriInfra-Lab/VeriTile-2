import bench.dist.tutorials.T06.Proofs.HostShardStream

/-! Unsigned #1612. SoundLaunch for the per-rank ordered T06 host. Both the native
K11 CTA phase and the final world rendezvous obey the signed roster discipline
on all reachable prefixes, from every initial memory. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm)
open WholeGrid (proxyPid numReaders)
open private ShardReaders.bound_view from bench.dist.tutorials.T06.Proofs.ShardReaders
open private VeriTile.Tests.T05Pilot.paint_confined VeriTile.Tests.T05Pilot.paint_local
  from tests.lean.dist.Tutorial05K10
open Classical

theorem part_sound {c : Cta} {R W : Set Addr} {f : DistState → DistState}
    (visible : ∀ p ∈ W, ViewName.Visible (.cta c) p)
    (det : ∀ s t, DistState.AgreesOn R s t → DistState.AgreesOn W (f s) (f t)) :
    (part (.cta c) R W f).FootprintSound := by
  constructor
  · intro s t h p hp
    cases h
    simp [show p ∉ W from hp]
  · intro s t h
    cases h
    exact ⟨VeriTile.Tests.T05Pilot.paint_confined s c W (f s).cell visible,
      fun a _ _ => VeriTile.Tests.T05Pilot.paint_local a s W (f s).cell⟩
  · intro s t agree loc
    refine ⟨rfl,rfl,?_⟩
    intro z hz
    cases hz
    refine ⟨_,rfl,?_,?_⟩
    · intro p hp
      simpa [part,show p ∈ W from hp] using det s t agree p hp
    · exact congrArg (fun b : BlockState =>
        { b with mem := (({t with cell := fun p => if p ∈ W then (f t).cell p else t.cell p} : DistState).view (.cta c)).mem }) loc

theorem scatter_sound (g : Shape) (r : Fin 4) (e : Fin 2) :
    (scatterSeg g r e).FootprintSound := by
  apply part_sound
  · rintro p ⟨i,_,rfl⟩
    exact ViewName.visible_global _ _ _ _
  · rintro s t agree p ⟨i,owner,rfl⟩
    unfold copied
    rw [get (fun _ _ eq => (scatter_inj _ eq).1),get (fun _ _ eq => (scatter_inj _ eq).1)]
    exact agree _ ⟨i,owner,rfl⟩

theorem local_agree (g : Shape) (r : Fin 4) (e : Fin 2) {s t}
    (h : DistState.AgreesOn (localSet g r e) s t) :
    DistState.AgreesOn (ShardReaders.reads (pseudo r) g.size)
      (view g.size r e s) (view g.size r e t) := by
  rintro ⟨sp,reg,k⟩ ⟨_,_,lt⟩
  change k < 2*g.size at lt
  have idx : ∃ q : Fin 2, ∃ j : Fin g.size, k = q.val * g.size + j.val := by
    by_cases first : k < g.size
    · exact ⟨0,⟨k,first⟩,by simp⟩
    · exact ⟨1,⟨k-g.size,by omega⟩,by simp; omega⟩
  obtain ⟨q,j,rfl⟩ := idx
  exact h _ ⟨(r,q,j),rfl,rfl⟩

theorem result_agree (g : Shape) (r : Fin 4) (e : Fin 2) {s t}
    (h : DistState.AgreesOn (localSet g r e) s t) (j : Fin g.size) :
    (reduced g.tma g.rows g.cols e s).cell (result e (r,j)) =
      (reduced g.tma g.rows g.cols e t).cell (result e (r,j)) := by
  unfold reduced
  rw [get (fun _ _ eq => (result_inj _ eq).1),get (fun _ _ eq => (result_inj _ eq).1)]
  unfold decoded ShardReaders.execute
  simp only
  rw [ShardReaders.bound_view g.tma (pseudo r) g.rows g.cols _ (local_agree g r e h)]

theorem reduce_sound (g : Shape) (r : Fin 4) (pc : Nat) :
    (reduceCode g r pc).FootprintSound := by
  unfold reduceCode
  split
  · apply part_sound
    · rintro p ⟨j,rfl⟩; exact ViewName.visible_global _ _ _ _
    · rintro s t agree p ⟨j,rfl⟩
      exact result_agree g r 0 agree j
  · apply part_sound
    · rintro p (⟨j,rfl⟩ | ⟨j,rfl⟩) <;> exact ViewName.visible_global _ _ _ _
    · rintro s t agree p (⟨j,rfl⟩ | ⟨j,rfl⟩)
      · have off : ∀ i : Slice g.size, own i ≠ result 1 (r,j) := by
          intro i eq; have := congrArg (fun a => a.region.name) eq
          change "p2p" = "rs_per_node" at this; contradiction
        unfold Shape.late copyOwn
        rw [frame off,frame off]
        exact result_agree g r 1 agree j
      · unfold Shape.late copyOwn
        rw [get (own_inj _),get (own_inj _)]
        exact result_agree g r 1 agree j
  · exact FullHost.idleSeg_sound _

/-- The two new streams are disjoint from every ordinary grid actor.
A disabled actor has no events at any PC. -/
inductive Kind (g : Shape) : Agent → Prop where
  | mainActor (r) : Kind g (main g r)
  | red (r) : Kind g (reduce g r)
  | nativeLane (r e i) : Kind g (k11Lane r e i)
  | sender (r) : Kind g (Shard.sender r)
  | reader (r i) (pos : 0 < i) (lt : i < numReaders g.tma g.rows g.cols) :
      Kind g (ShardReaders.actor r i)
  | proxy (r) : Kind g (barrier g r)
  | off (a) (dead : (launch g).start a = none)
      (idle : ∀ i m, ((launch g).program a).next i m = .finish)
      (foot : ∀ i, (((launch g).program a).segment i).FootprintSound) : Kind g a

theorem classify (g : Shape) (a : Agent) : Kind g a := by
  have old (a) (inactive : WholeGrid.isActive g.tma g.rows g.cols a = Bool.false)
      (ha : (launch g).start a = g.suffix.start a)
      (hb : (launch g).program a = g.suffix.program a) : Kind g a := by
    refine .off _ ?_ ?_ ?_
    · simp [ha,Shape.suffix,WholeGrid.launch,inactive]
    · intro i m
      simp [hb,Shape.suffix,WholeGrid.launch,WholeGrid.script_inactive _ _ _ _ inactive]
    · intro i
      rw [hb]
      exact (WholeGrid.whole_grid_sound g.tma g.rows g.cols g.w).footprints a i
  cases ha : WholeGrid.isActive g.tma g.rows g.cols a with
  | «true» =>
    rcases WholeGrid.active_cases ha with ⟨r,rfl⟩ | ⟨r,i,p,l,rfl⟩ | ⟨r,rfl⟩
    · exact .sender r
    · exact .reader r i p l
    · exact .proxy r
  | «false» =>
    cases a with
    | rank | group => exact old _ ha rfl rfl
    | thread c group i =>
      cases he : FullHost.roleOf (.thread c group i) with
      | none =>
        refine .off _ ?_ ?_ ?_ <;> simp [launch,FullHost.launch,he,FullHost.idleSeg_sound]
      | some rl =>
        have hit := FullHost.agentOf_of_roleOf he
        cases rl <;> try cases hit
        exact .nativeLane _ _ _
    | cta c =>
      rcases c with ⟨r,ps⟩
      match ps with
      | [] | _ :: _ :: _ => exact old _ ha rfl rfl
      | [i] =>
        by_cases hr : r < 4
        · have split_ : i ≠ 0 ∧ i ≠ pid g ∧ ¬ i < numReaders g.tma g.rows g.cols := by
            simpa [WholeGrid.isActive,hr,pid] using ha
          by_cases h1 : i = pid g+1
          · subst i; exact .mainActor ⟨r,hr⟩
          by_cases h2 : i = pid g+2
          · subst i; exact .red ⟨r,hr⟩
          apply old _ ha <;> simp [launch,role,hr,h1,h2,split_.1,split_.2.1]
        · apply old _ ha <;> simp [launch,hr]

theorem pid_length (g : Shape) (a : Agent) (c : Cta)
    (live : ((launch g).start a).isSome) (eq : a.cta? = some c) :
    c.pid.length = (launch g).gridRank c.rank := by
  cases classify g a with
  | off _ dead => simp [dead] at live
  | _ => cases eq; rfl

theorem local_next (g : Shape) (a : Agent) : ((launch g).program a).NextLocal := by
  cases classify g a with
  | mainActor r => rw [(hosts g r).2.1]; exact fun _ _ _ _ _ => rfl
  | red r => rw [(hosts g r).2.2.2]; exact fun _ _ _ _ _ => rfl
  | nativeLane r e t => rw [(participants g r e t).2]; exact (FullHost.full_sound _ _).localNext _
  | sender r => rw [(issuer g r).2]; exact fun _ _ _ _ _ => rfl
  | reader r i pos lt => rw [(reader g r i pos lt).2]; exact fun _ _ _ _ _ => rfl
  | proxy r => rw [(proxy g r).2]; exact fun _ _ _ _ _ => rfl
  | off _ _ idle => intro pc s t _ _; rw [idle,idle]

theorem footprints (g : Shape) (a : Agent) (pc : Nat) :
    (((launch g).program a).segment pc).FootprintSound := by
  cases classify g a with
  | mainActor r =>
    rw [(hosts g r).2.1]
    change (scatterCode g r pc).FootprintSound
    unfold scatterCode
    split
    · exact scatter_sound _ _ _
    · exact scatter_sound _ _ _
    · exact FullHost.idleSeg_sound _
  | red r => rw [(hosts g r).2.2.2]; exact reduce_sound _ _ _
  | nativeLane r e t => rw [(participants g r e t).2]; exact (FullHost.full_sound _ _).footprints _ _
  | sender r =>
    rw [(issuer g r).2]
    simp only [issuerPath,path]
    split
    · exact ShardReaders.footprint ..
    · exact FullHost.idleSeg_sound _
  | reader r i pos lt =>
    rw [(reader g r i pos lt).2]
    exact (WholeGrid.whole_grid_sound _ _ _ _).footprints _ _
  | proxy r => rw [(proxy g r).2]; exact FullHost.idleSeg_sound _
  | off _ _ _ foot => exact foot pc

def quiet (e : Event) :=
  (∀ b, e.bump? = some b → ¬ b.counter.IsBarrier) ∧
  ∀ c k n m, e = .wait c k n m → ¬ c.IsBarrier

def special (g : Shape) (a : Agent) :=
  (∃ r, a = barrier g r) ∨ ∃ r e t, a = k11Lane r e t

def origin (g : Shape) (a : Agent) (e : Event) :=
  (∃ r, a = Shard.sender r ∧ e = .initiate (Shard.packet r g.size)) ∨
  ((∀ t, e ≠ .initiate t) ∧ (∀ t, e ≠ .complete t) ∧ (special g a ∨ quiet e))

def duty (g : Shape) (a : Agent) (p : AgentProgram Nat) :=
  ∀ pc s h t k, p.next pc s = .emitGroup h t k →
    CASGroup h t ∧ ∀ x ∈ h :: t, x.actor = a ∧ origin g a x.event

private theorem dutyPath {g a gs seg}
    (each : ∀ h t, (h,t) ∈ gs →
      CASGroup h t ∧ ∀ x ∈ h :: t, x.actor = a ∧ origin g a x.event) :
    duty g a (path seg gs) := by
  intro pc s h t k eq
  simp only [path] at eq
  cases val : gs[pc]? with
  | none => rw [val] at eq; cases eq
  | some group =>
    rcases group with ⟨v,w⟩
    rw [val] at eq
    cases eq
    exact each _ _ (List.mem_of_getElem? val)

private theorem native_code (g : Shape) (r e t) :
    (launch g).program (k11Lane r e t) =
      path (FullHost.roleSeg g.tma (.k11 r e t)) (FullHost.roleGroups (.k11 r e t)) := by
  rw [(participants g r e t).2]
  change (FullHost.launch g.tma g.w).program (FullHost.agentOf (.k11 r e t)) = _
  simp [FullHost.launch,FullHost.roleOf_agentOf,path]
  rfl

private theorem dutyNative (g : Shape) (r e t) :
    duty g (k11Lane r e t) ((launch g).program (k11Lane r e t)) := by
  rw [native_code]
  apply dutyPath
  intro h tl he
  obtain ⟨i,get⟩ := List.mem_iff_getElem?.mp he
  obtain ⟨cas,own_⟩ := FullHost.roleGroups_cas (.k11 r e t) get
  refine ⟨cas,fun x hx => ⟨own_ x hx,.inr ⟨?_ ,?_,.inl (.inr ⟨r,e,t,rfl⟩)⟩⟩⟩
  all_goals intro tr
  all_goals simp only [FullHost.roleGroups,FullHost.k11BodyGroups] at he
  all_goals split at he
  all_goals
    simp only [List.cons_append,List.nil_append,List.mem_cons,List.not_mem_nil,or_false] at he
    repeat' first | (rcases he with he|he) | (cases he)
    all_goals
      simp only [List.mem_cons,List.not_mem_nil,or_false] at hx
      first | (subst x; intro bad; cases bad) | (rcases hx with rfl | rfl <;> intro bad <;> cases bad)

theorem duties (g : Shape) (a) : duty g a ((launch g).program a) := by
  cases classify g a with
  | off _ _ dead =>
    intro pc s h t k eq
    rw [dead] at eq; cases eq
  | nativeLane r e t => exact dutyNative g r e t
  | mainActor r =>
    rw [(hosts g r).2.1]
    apply dutyPath
    intro h t he
    simp [Prod.mk.injEq] at he
    rcases he with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩ <;>
      simp [CASGroup,origin,quiet,acqEm,relEm,Event.bump?,Counter.IsBarrier]
    all_goals right; rintro c _ _ _ hc _ _ _; subst c; simp
  | red r =>
    rw [(hosts g r).2.2.2]
    apply dutyPath
    intro h t he
    simp [Prod.mk.injEq] at he
    rcases he with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩ <;>
      simp [CASGroup,origin,quiet,acqEm,relEm,Event.bump?,Counter.IsBarrier]
    all_goals right; rintro c _ _ _ hc _ _ _; subst c; simp
  | sender r =>
    rw [(issuer g r).2]
    apply dutyPath
    intro h t he
    split at he <;> simp [Prod.mk.injEq] at he
    · rcases he with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩
      all_goals simp [CASGroup,origin,quiet,acqEm,relEm,Event.bump?,Counter.IsBarrier,
        WholeGrid.acquire,WholeGrid.book,CurrentStreamOrder.Bookkeeping.acquire,ShardReaders.actor,Shard.sender]
      all_goals first | exact ⟨r,rfl,rfl⟩ | (right; rintro c _ _ _ hc _ _ _; subst c; simp)
    · rcases he with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩
      all_goals simp [CASGroup,origin,quiet,acqEm,relEm,Event.bump?,Counter.IsBarrier]
      all_goals first | exact ⟨r,rfl,rfl⟩ | (right; rintro c _ _ _ hc _ _ _; subst c; simp)
  | reader r i p h =>
    rw [(reader g r i p h).2]
    intro pc m x xs k eq
    simp only [Shape.suffix,WholeGrid.launch,WholeGrid.script_reader_pos _ _ _ r p h] at eq
    cases pc with
    | zero =>
      cases eq
      simp [CASGroup,origin,quiet,Event.bump?,Counter.IsBarrier,WholeGrid.book,CurrentStreamOrder.Bookkeeping.acquire]
      right; rintro c _ _ _ hc _ _ _; subst c; simp
    | succ i => simp at eq
  | proxy r =>
    rw [(proxy g r).2]
    apply dutyPath
    intro h t he
    change (h,t) ∈ _ :: (WholeGrid.script g.tma g.rows g.cols
      (WholeGrid.proxy g.tma g.rows g.cols r)).map _ at he
    rw [WholeGrid.script_proxy] at he
    have spec : special g (barrier g r) := .inl ⟨r,rfl⟩
    simp [WorldBarrier.ranks] at he
    rcases he with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩ <;>
      simp [CASGroup,origin,spec,acqEm,WorldBarrier.waitFor,WorldBarrier.arrive,WorldBarrier.waitAll,
        WholeGrid.book,CurrentStreamOrder.Bookkeeping.release]

theorem ownership {g : Shape} {m cs f} (run : Run (launch g) ((launch g).initial m) cs f) :
    ∀ o ∈ f.history, ∀ a, o.program? = some a → o.owner = a := by
  let P (s : Config Nat) :=
    (∀ a x xs k, s.pc a = some (.waiting x xs k) → ∀ y ∈ x :: xs, y.actor = a) ∧
    (∀ o ∈ s.history, ∀ a, o.program? = some a → o.owner = a)
  have go {s z : Config Nat} {ys} (r : Run (launch g) s ys z) (hp : P s) : P z := by
    induction r with
    | nil => exact hp
    | @cons old _ _ _ _ st _ ih =>
      apply ih
      cases st with
      | @segment a pc seg mem at_ code owner _ _ =>
        refine ⟨fun b x xs k h => ?_, fun o ho b op => ?_⟩
        · by_cases eq : b = a
          · subst b
            simp only [Function.update_self] at h
            cases p : ((launch g).program a).next pc old.mem with
            | finish => rw [p] at h; cases h
            | emitGroup u us j =>
              rw [p] at h
              cases h
              exact fun y hy => ((duties g a _ _ _ _ _ p).2 y hy).1
          · simp only [Function.update_of_ne eq] at h
            exact hp.1 b x xs k h
        · rcases List.mem_append.mp ho with old | last
          · exact hp.2 _ old b op
          · cases List.mem_singleton.mp last; exact Option.some.inj op
      | @fire a x xs k final vs at_ _ grp =>
        refine ⟨fun b v w j h => ?_,fun o ho b op => ?_⟩
        · by_cases eq : b = a
          · subst b; simp at h
          · simp only [Function.update_of_ne eq] at h
            exact hp.1 b v w j h
        · rw [Shape.fireHistory grp] at ho
          rcases List.mem_append.mp ho with old | last
          · exact hp.2 _ old b op
          · obtain ⟨v,hv,rfl⟩ := List.mem_map.mp last
            exact (hp.1 a x xs k at_ v hv).trans (Option.some.inj op)
      | deliver =>
        refine ⟨hp.1,fun o ho b op => ?_⟩
        rcases List.mem_append.mp ho with old | last
        · exact hp.2 _ old b op
        · cases List.mem_singleton.mp last; cases op
  refine (go run ⟨?_,by simp [Launch.initial]⟩).2
  intro a x xs k h
  simp only [Launch.initial] at h
  cases hs : (launch g).start a <;> rw [hs] at h <;> cases h

theorem source {g : Shape} {m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {y : Agent × Event} (hm : y ∈ f.trace) :
    origin g y.1 y.2 ∨ ∃ r, y = (Shard.sender r,.complete (Shard.packet r g.size)) := by
  have cls : (launch g).Closed (fun _ _ => True) := ⟨by simp,by simp⟩
  have emitted {x} (h : (launch g).EmitsWithin (fun _ _ => True) x) :
      origin g x.actor x.event := by
    obtain ⟨a,pc,s,h,t,k,_,next,mem⟩ := h
    have good := (duties g a pc s h t k next).2 x mem
    rw [good.1]
    exact good.2
  rcases Run.sources_within cls run y hm with
    ⟨x,hx,rfl⟩ | ⟨x,t,hx,init,rfl⟩
  · exact .inl (emitted hx)
  · rcases emitted hx with ⟨r,who,ev⟩ | ⟨no,_⟩
    · rw [init] at ev
      exact .inr ⟨r,by rw [who,Event.initiate.inj ev]⟩
    · exact False.elim (no _ init)

theorem special_trace {g : Shape} {m cs f a} (run : Run (launch g) ((launch g).initial m) cs f)
    (spec : special g a) :
    f.trace.filter (fun y => decide (y.1 = a)) = (events a f.history).map (a, ·) := by
  have ne (r : Fin 4) : Shard.sender r ≠ a := by
    rcases spec with ⟨q,rfl⟩ | ⟨q,e,t,rfl⟩
    · exact Ne.symm (WholeGrid.proxy_ne_sender _ _ _ q r)
    · intro eq; cases eq
  have no (b t st) (h : Occurrence.delivered b t st ∈ f.history) : b ≠ a := by
    intro eq; subst b
    have hm : (a, Event.complete t) ∈ f.trace := List.mem_filterMap.mpr ⟨_,h,rfl⟩
    rcases source run hm with h|⟨r,bad⟩
    · rcases h with ⟨r,eq,_⟩ | ⟨_,noEv,_⟩
      · exact ne r eq.symm
      · exact noEv t rfl
    · exact ne r (congrArg Prod.fst bad).symm
  have go (h : History) :
      (∀ o ∈ h, ∀ a, o.program? = some a → o.owner = a) →
      (∀ b t st, Occurrence.delivered b t st ∈ h → b ≠ a) →
      (h.filterMap Occurrence.event?).filter (fun y => decide (y.1 = a)) =
        (events a h).map (a, ·) := by
    induction h with
    | nil => intros; rfl
    | cons o rest ih =>
      intro own del
      have ih' := ih (fun o' ho => own o' (.tail _ ho)) (fun b t st ho => del b t st (.tail _ ho))
      cases o with
      | segment => simpa [events,HostBarrier.agentEvents, Occurrence.event?] using ih'
      | issued b x =>
        have hx : x.actor = b := own _ (.head _) b rfl
        subst hx
        by_cases hb : x.actor = a <;>
          simpa [events,HostBarrier.agentEvents, Occurrence.event?, hb] using ih'
      | delivered b t st =>
        simpa [events,HostBarrier.agentEvents, Occurrence.event?, del b t st (.head _)] using ih'
  exact go f.history (ownership run) no

/-! The native CTA phase and world rendezvous have distinct participants. -/

private theorem quietHead {l : Launch Nat} {a : Agent} {e : Event} {tr : Trace}
    (q : quiet e) (h : RosterDiscipline l tr) : RosterDiscipline l ((a,e)::tr) := by
  intro pre y post eq c bar
  cases pre with
  | nil =>
    cases eq
    exact ⟨fun b hb hc => (q.1 b hb (hc ▸ bar)).elim,fun cmp n m _ hw _ => (q.2 c cmp n m hw bar).elim⟩
  | cons x pre =>
    cases eq
    have count : Trace.arrivals ((a,e)::pre) y.1 c = Trace.arrivals pre y.1 c := by
      simp [Trace.arrivals,List.countP_cons]
      exact fun _ b h hc => q.1 b h (hc ▸ bar)
    obtain ⟨bump,wait⟩ := h pre y post rfl c bar
    rw [count]
    refine ⟨?_,wait⟩
    intro b hb hc
    obtain ⟨ms,m,reg,nd,zero,mem,same,prior⟩ := bump b hb hc
    refine ⟨ms,m,reg,nd,zero,mem,same,?_⟩
    rcases prior with zero | ⟨mode,prev⟩
    · exact .inl zero
    · exact .inr ⟨mode,List.mem_cons_of_mem _ prev⟩

private theorem oneRound {l : Launch Nat} {a : Agent} (c : Counter) {ms}
    (reg : l.roster c = some ms) (nd : ms.Nodup) (zero : l.initialCount c = 0)
    (mem : a ∈ ms) (n : Nat) (size : ms.length = n) (rel acq : Mode) :
    RosterDiscipline l [(a,.bump ⟨c,.add,1,rel⟩),(a,.wait c .ge n acq)] := by
  refine RosterDiscipline.of_entries fun i hi d bar => ?_
  simp only [List.length_cons,List.length_nil] at hi
  rcases i with _ | _ | i
  · refine ⟨?_,fun _ _ _ _ hw => by cases hw⟩
    intro b eq hc
    cases eq; cases hc
    exact ⟨ms,rel,reg,nd,zero,mem,rfl,.inl rfl⟩
  · refine ⟨fun _ h => (by cases h),?_⟩
    intro cmp v mode members hw hr
    cases hw
    rw [reg] at hr
    cases hr
    exact ⟨mem,rfl,by simp [Trace.arrivals,Event.bump?],by simp [Trace.arrivals,Event.bump?,size]⟩
  · omega

private theorem quietAdd (p : Addr) (n : Nat) (op : SignalOp) (m : Mode) :
    quiet (.bump ⟨.word p,op,n,m⟩) := by
  exact ⟨fun b h => (by cases h; simp [Counter.IsBarrier]),fun _ _ _ _ h => by cases h⟩

private theorem quietWait (c : Counter) (k : Cmp) (n : Nat) (m : Mode)
    (q : ¬ c.IsBarrier) : quiet (.wait c k n m) := by
  exact ⟨fun _ h => (by cases h),fun _ _ _ _ h => by cases h; exact q⟩

theorem proxyRoster (g : Shape) (r : Fin 4) :
    let a := barrier g r
    RosterDiscipline (launch g) (((acqEm a (redDone r) 1).event ::
          WholeGrid.script g.tma g.rows g.cols a).map (a,·)) := by
  let proxies := WorldBarrier.ranks.map (WholeGrid.proxy g.tma g.rows g.cols)
  have reg : (launch g).roster (.rendezvous 1) = some proxies := by
    simp [launch,Shape.suffix,WholeGrid.launch,proxies]
  have mem : barrier g r ∈ proxies := by fin_cases r <;> simp [proxies,WorldBarrier.ranks,barrier]
  have nd : proxies.Nodup := by simp [proxies,WorldBarrier.ranks,WholeGrid.proxy]
  have pair := oneRound _ reg nd rfl mem 4 rfl (.shmem .release) (.shmem .acquire)
  intro a
  rw [show WholeGrid.script g.tma g.rows g.cols a = _ from WholeGrid.script_proxy _ _ _ r]
  simp only [WorldBarrier.ranks,List.map_cons,List.map_nil,List.cons_append,List.nil_append]
  apply quietHead (quietWait _ _ _ _ (by simp [Counter.IsBarrier]))
  apply quietHead (quietWait _ _ _ _ (by simp [Counter.IsBarrier]))
  apply quietHead (quietWait _ _ _ _ (by simp [Counter.IsBarrier]))
  apply quietHead (quietWait _ _ _ _ (by simp [Counter.IsBarrier]))
  apply quietHead (quietWait _ _ _ _ (by simp [Counter.IsBarrier]))
  exact pair.append_quiet (rest:=[(a,(WholeGrid.book g.tma g.rows g.cols r).release)])
    (fun y hy => by cases List.mem_singleton.mp hy; exact quietAdd ..)

theorem nativeRoster (g : Shape) (r : Fin 4) (e : Fin 2) (t : Fin 128) :
    RosterDiscipline (launch g)
      ((logOf (FullHost.roleGroups (.k11 r e t))).map (k11Lane r e t,·)) := by
  let ms := (List.finRange 128).map (k11Lane r e)
  have reg : (launch g).roster (.phase (FullHost.k11Cta r e) 0) = some ms := by
    fin_cases e <;> simp [launch,FullHost.fullRoster,FullHost.k11Cta,r.isLt,ms]
  have nd : ms.Nodup := by
    apply List.Nodup.map _ (List.nodup_finRange _)
    intro x y eq
    exact Fin.ext (Agent.thread.inj eq).2.2
  have mem : k11Lane r e t ∈ ms := List.mem_map_of_mem (List.mem_finRange t)
  have pair := oneRound _ reg nd rfl mem 128 (by simp [ms]) (.atomic .cta .release) (.atomic .cta .acquire)
  have rest := pair.append_quiet (rest:=[(k11Lane r e t,(relEm (k11Lane r e t) (k11Done r e)).event)])
    (fun y hy => by cases List.mem_singleton.mp hy; exact quietAdd ..)
  simp only [FullHost.roleGroups,FullHost.k11BodyGroups,logOf]
  split
  · simp only [List.flatMap_cons,List.flatMap_nil,List.map_cons,List.map_nil,
      List.cons_append,List.nil_append,FullHost.k11Send,FullHost.k11Recv]
    apply quietHead (quietWait _ _ _ _ (by simp [Counter.IsBarrier]))
    apply quietHead (quietWait _ _ _ _ (by simp [Counter.IsBarrier]))
    apply quietHead (quietAdd ..)
    apply quietHead (quietWait _ _ _ _ (by simp [Counter.IsBarrier]))
    apply quietHead (quietAdd ..)
    exact rest
  · apply quietHead (quietWait _ _ _ _ (by simp [Counter.IsBarrier]))
    exact rest
theorem script_prefix {a gs seg} {g : Shape} (start_ : (launch g).start a = some 0)
    (code : (launch g).program a = path seg gs) {m cs f}
    (run : Run (launch g) ((launch g).initial m) cs f) :
    events a f.history <+: logOf gs := by
  rcases (trace_of_path start_ code run).1 with ⟨_,eq⟩|⟨i,eq,_⟩
  · rw [eq]
  · rw [eq]
    refine ⟨logOf (gs.drop i),?_⟩
    simp [logOf,← List.flatMap_append]

theorem rosters {g : Shape} {m cs f} (run : Run (launch g) ((launch g).initial m) cs f) :
    RosterDiscipline (launch g) f.trace := by
  refine RosterDiscipline.of_actors fun a => ?_
  by_cases sp : special g a
  · rw [special_trace run sp]
    rcases sp with ⟨r,rfl⟩ | ⟨r,e,t,rfl⟩
    · have hp := script_prefix (proxy g r).1 (proxy g r).2 run
      have h : events (barrier g r) f.history <+: (acqEm (barrier g r) (redDone r) 1).event ::
          WholeGrid.script g.tma g.rows g.cols (barrier g r) := by
        simpa [logOf,List.flatMap_map] using hp
      exact RosterDiscipline.of_prefix (proxyRoster g r) (h.map _)
    · have h := script_prefix (participants g r e t).1 (native_code g r e t) run
      exact RosterDiscipline.of_prefix (nativeRoster g r e t) (h.map _)
  · refine RosterDiscipline.of_quiet fun y hy => ?_
    obtain ⟨hy,eq⟩ := List.mem_filter.mp hy
    have who : y.1 = a := of_decide_eq_true eq
    rcases source run hy with (⟨r,_,init⟩ | ⟨_,_,hsp|silent⟩) | ⟨r,rfl⟩
    · rw [init]; exact ⟨fun b bad=> (by cases bad), fun _ _ _ _ bad=>by cases bad⟩
    · exact (sp (who ▸ hsp)).elim
    · exact silent
    · refine ⟨fun b hb=>?_,fun _ _ _ _ bad=>by cases bad⟩
      simp only [Event.bump?,WholeGrid.packet_completion,Option.some.injEq] at hb
      subst b; simp [Shard.finished,Counter.IsBarrier]

theorem sound (g : Shape) : SoundLaunch (launch g) where
  localNext := local_next g
  footprints := footprints g
  pidLength := pid_length g
  groups := fun a pc s h t k nx=>by
    obtain ⟨cas,own_⟩:= duties g a pc s h t k nx
    exact ⟨cas,fun y hy=>by rw [(own_ y hy).1]; exact VeriTile.Tests.FetchAddObservation.own _⟩
  nestedPath := fun _ _ _ run x hx y hy a px py => by
    rw [ownership run x hx a px,ownership run y hy a py]
    exact Or.inl (VeriTile.Tests.FetchAddObservation.own _)
  uniqueThreadPath := fun _ _ _ run x hx y hy _ _ _ ox oy a b px py =>
    (ownership run x hx a px).symm.trans (ox.trans (oy.symm.trans (ownership run y hy b py)))
  rosters := fun _ _ _ run => rosters run

#axiomsClean part_sound
#print_trust_assumptions part_sound
#axiomsClean scatter_sound
#print_trust_assumptions scatter_sound
#axiomsClean local_agree
#print_trust_assumptions local_agree
#axiomsClean result_agree
#print_trust_assumptions result_agree
#axiomsClean reduce_sound
#print_trust_assumptions reduce_sound
#axiomsClean classify
#print_trust_assumptions classify
#axiomsClean pid_length
#print_trust_assumptions pid_length
#axiomsClean local_next
#print_trust_assumptions local_next
#axiomsClean footprints
#print_trust_assumptions footprints
#axiomsClean duties
#print_trust_assumptions duties
#axiomsClean ownership
#print_trust_assumptions ownership
#axiomsClean source
#print_trust_assumptions source
#axiomsClean special_trace
#print_trust_assumptions special_trace
#axiomsClean proxyRoster
#print_trust_assumptions proxyRoster
#axiomsClean nativeRoster
#print_trust_assumptions nativeRoster
#axiomsClean script_prefix
#print_trust_assumptions script_prefix
#axiomsClean rosters
#print_trust_assumptions rosters
#axiomsClean sound
#print_trust_assumptions sound
end VeriTile.Bench.T06.HostShard.Stream
