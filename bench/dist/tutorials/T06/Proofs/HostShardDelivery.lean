import bench.dist.tutorials.T06.Proofs.HostShardHandoff

/-! Unsigned #1612. The delivery-to-reader edge of the stream-ordered launch. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm)
open WholeGrid (proxyPid numReaders)
open WorldBarrier (waitFor)
open private native_code from bench.dist.tutorials.T06.Proofs.HostShardStreamSound
open Classical

private theorem path_mem {gs seg pc s h t k x}
    (eq : (path seg gs).next pc s = .emitGroup h t k) (mem : x ∈ h :: t) :
    x.event ∈ logOf gs := by
  simp only [path] at eq
  cases val : gs[pc]? with
  | none => rw [val] at eq; cases eq
  | some group =>
    rcases group with ⟨v,w⟩
    rw [val] at eq
    cases eq
    exact List.mem_flatMap.mpr ⟨_,List.mem_of_getElem? val,List.mem_map_of_mem mem⟩

private theorem no_emitted_delivery {g : Shape} {x}
    (issue : (launch g).EmitsWithin (fun _ _ => True) x) (r : Fin 4) (b : Bump)
    (hb : x.event.bump? = some b) (count : b.counter = .delivered (Shard.sender r)) : False := by
  obtain ⟨a,pc,s,h,t,k,_,eq,mem⟩ := issue
  cases classify g a with
  | off _ _ idle => rw [idle] at eq; cases eq
  | nativeLane q e u =>
    rw [native_code] at eq
    simp only [path] at eq
    cases val : (FullHost.roleGroups (.k11 q e u))[pc]? with
    | none => rw [val] at eq; cases eq
    | some group =>
      rcases group with ⟨v,w⟩
      rw [val] at eq
      cases eq
      exact FullHost.emKind_not_delivered_bump (FullHost.roleGroups_emKind val mem) b hb r count
  | reader q i pos lt =>
    rw [(reader g q i pos lt).2] at eq
    simp only [Shape.suffix,WholeGrid.launch,WholeGrid.script_reader_pos _ _ _ q pos lt] at eq
    cases pc with
    | zero => cases eq; cases List.mem_singleton.mp mem; cases hb
    | succ j => simp at eq
  | mainActor q =>
    rw [(hosts g q).2.1] at eq
    have hx := path_mem eq mem
    simp [logOf] at hx
    rcases hx with h|h|h|h <;> (rw [h] at hb; cases hb) <;> cases count
  | red q =>
    rw [(hosts g q).2.2.2] at eq
    have hx := path_mem eq mem
    simp [logOf] at hx
    rcases hx with h|h|h|h|h <;> (rw [h] at hb; cases hb) <;> cases count
  | sender q =>
    rw [(issuer g q).2] at eq
    have hx := path_mem eq mem
    split at hx <;> simp [logOf] at hx
    · rcases hx with h|h|h|h <;> (rw [h] at hb; cases hb)
      cases count
    · rcases hx with h|h|h <;> (rw [h] at hb; cases hb)
      cases count
  | proxy q =>
    rw [(proxy g q).2] at eq
    have hx := path_mem eq mem
    simp [logOf,barrier,WholeGrid.script_proxy,WorldBarrier.ranks] at hx
    rcases hx with h|h|h|h|h|h|h|h <;> (rw [h] at hb; cases hb) <;> cases count

theorem delivery_source {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {ae} (mem : ae ∈ f.trace) {b r} (hb : ae.2.bump? = some b)
    (count : b.counter = .delivered (Shard.sender r)) :
    ae = (Shard.sender r,Event.complete (Shard.packet r g.size)) := by
  have cls : (launch g).Closed (fun _ _ => True) := ⟨by simp,by simp⟩
  rcases Run.sources_within cls run ae mem with ⟨x,hx,rfl⟩|⟨x,t,_,_,rfl⟩
  · exact (no_emitted_delivery hx r b hb count).elim
  · rcases source run mem with (⟨q,_,bad⟩ | ⟨_,bad,_⟩) | ⟨q,eq⟩
    · cases bad
    · exact (bad _ rfl).elim
    · rw [eq] at hb
      simp only [Event.bump?,WholeGrid.packet_completion,Option.some.injEq] at hb
      subst b
      have qr : q = r := WholeGrid.sender_inj (Counter.delivered.inj count)
      exact qr ▸ eq

private def hit (h : History) (c : Counter) (i : Nat) :=
  ∃ o ae b, h[i]? = some o ∧ o.event? = some ae ∧ ae.2.bump? = some b ∧ b.counter = c

private theorem no_hit {h : History} {c : Counter} {j : Nat} {initial : Counter → Nat}
    (zero : initial c = 0) (none : ∀ i < j, ¬ hit h c i) :
    Counter.value initial ((h.take j).filterMap Occurrence.event?) c = 0 := by
  have no : ∀ y ∈ (h.take j).filterMap Occurrence.event?, ∀ b, y.2.bump? = some b → b.counter ≠ c := by
    intro y hy b hyb he
    obtain ⟨o,ho,ev⟩ := List.mem_filterMap.mp hy
    obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp ho
    have lt : i < j := by
      have hx := (List.getElem?_eq_some_iff.mp hi).choose
      rw [List.length_take] at hx; omega
    rw [List.getElem?_take_of_lt lt] at hi
    exact none i lt ⟨o,y,b,hi,ev,hyb,he⟩
  have go (xs : Trace) (off : ∀ y ∈ xs, ∀ b, y.2.bump? = some b → b.counter ≠ c) :
      Counter.value initial xs c = 0 := by
    induction xs with
    | nil => exact zero
    | cons y ys ih =>
      specialize ih (fun z hz => off z (.tail _ hz))
      cases hb : y.2.bump? with
      | none => simpa [Counter.value,hb] using ih
      | some b => simpa [Counter.value,hb,off y (.head _) _ hb] using ih
  exact go _ no

/-- A successful proxy wait needs an actual K12 delivery on its sender's
counter. Choose the last such bump to construct the signed reads-from edge. -/
theorem delivered_before {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (r q : Fin 4) {j} (atWait : (f.history[j]? >>= Occurrence.event?) =
      some (barrier g r,waitFor q.val)) :
    ∃ i, (f.history[i]? >>= Occurrence.event?) = some (Shard.sender q,
        Event.complete (Shard.packet q g.size)) ∧
      ∀ p : Addr, p.space = .global r.val → HB (launch g) f.history p i j := by
  let c := Counter.delivered (Shard.sender q)
  have held : 1 ≤ Counter.value (launch g).initialCount
      ((f.history.take j).filterMap Occurrence.event?) c := by
    obtain ⟨o,ho,ev⟩ := Option.bind_eq_some_iff.mp atWait
    obtain ⟨lt,heq⟩ := List.getElem?_eq_some_iff.mp ho
    have split_ := List.take_append_drop j f.history
    rw [List.drop_eq_getElem_cons lt,heq] at split_
    have eq : f.trace = (f.history.take j).filterMap Occurrence.event? ++
        (barrier g r,Event.wait c .ge 1 (.shmem .acquire)) ::
          (f.history.drop (j+1)).filterMap Occurrence.event? := by
      unfold Machine.trace
      conv => lhs; rw [← split_]
      rw [List.filterMap_append,List.filterMap_cons,ev]
      rfl
    exact run.waits_held eq (by intros _ bad; unfold c at bad; cases bad)
  let ids := (Finset.range j).filter (hit f.history c)
  have some_ : ids.Nonempty := by
    by_contra no
    have absent : ∀ i < j, ¬ hit f.history c i := fun i lt h =>
      no ⟨i,Finset.mem_filter.mpr ⟨Finset.mem_range.mpr lt,h⟩⟩
    rw [no_hit (initial:=(launch g).initialCount) rfl absent] at held
    omega
  let i := ids.max' some_
  obtain ⟨before,o,y,b,ho,ev,hb,hc⟩ := Finset.mem_filter.mp (ids.max'_mem some_)
  have lt : i < j := Finset.mem_range.mp before
  have valid := delivery_source run (List.mem_filterMap.mpr ⟨o,List.mem_of_getElem? ho,ev⟩) hb hc
  have atRel : (f.history[i]? >>= Occurrence.event?) = some (Shard.sender q,
      Event.complete (Shard.packet q g.size)) := by rw [ho]; exact ev.trans (congrArg some valid)
  refine ⟨i,atRel,fun p local_ => ?_⟩
  have link : SyncEdge (launch g).reach p
      (Shard.sender q,Event.complete (Shard.packet q g.size)) (barrier g r,waitFor q.val) :=
    ⟨c,.shmem .release,.shmem .acquire,rfl,rfl, rfl,rfl,Or.inr local_⟩
  refine link.hb_of_readsFrom atRel atWait (c:=c) (m:=.shmem .release) rfl
    ⟨lt,?_,by simp [c,Counter.IsBarrier]⟩
  intro k z later earlier hz ae he b' bump eq
  have mem : k ∈ ids := Finset.mem_filter.mpr
    ⟨Finset.mem_range.mpr earlier, z,ae,b',hz,he,bump,eq⟩
  exact (Nat.not_lt_of_ge (ids.le_max' _ mem) later).elim

private theorem earlier_part {xs ys rest tail : List Event} {e}
    (eq : xs ++ e :: rest = ys ++ e :: tail) (unique : e ∉ ys) : ys <+: xs := by
  induction ys generalizing xs with
  | nil => simp
  | cons y ys ih =>
    have ne : e ≠ y := fun h => unique (h ▸ List.mem_cons_self)
    cases xs with
    | nil => exact (ne (List.cons.inj eq).1).elim
    | cons x xs =>
      have head : x = y := (List.cons.inj eq).1
      obtain ⟨z,ez⟩ := ih (List.cons.inj eq).2 (fun h => unique (.tail _ h))
      exact ⟨z,by simp [head,ez]⟩

theorem earlier_log {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a e j before after}
    (script : events a f.history <+: before ++ e :: after)
    (unique : e ∉ before) (ne : ∀ t, e ≠ .complete t)
    (pos : (f.history[j]? >>= Occurrence.event?) = some (a,e)) :
    before <+: events a (f.history.take j) := by
  obtain ⟨o,ho,ev⟩ := Option.bind_eq_some_iff.mp pos
  obtain ⟨lt,heq⟩ := List.getElem?_eq_some_iff.mp ho
  have split_ := List.take_append_drop j f.history
  rw [List.drop_eq_getElem_cons lt,heq] at split_
  obtain ⟨ys,eq⟩ := script
  conv at eq => lhs; lhs; rw [← split_]
  cases o with
  | segment => cases ev
  | delivered b t i => cases ev; exact (ne t rfl).elim
  | issued b x =>
    cases ev
    have own : x.actor = b := ownership run _ (List.mem_of_getElem? ho) _ rfl
    subst b
    simp only [events,HostBarrier.agentEvents,List.filterMap_append,List.filterMap_cons,
      ↓reduceIte,List.append_assoc,List.cons_append] at eq
    exact earlier_part eq unique

private theorem find_event {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a e j} (mem : e ∈ events a (f.history.take j)) :
    ∃ k, k < j ∧ (f.history[k]? >>= Occurrence.event?) = some (a,e) := by
  obtain ⟨o,ho,ev⟩ := List.mem_filterMap.mp mem
  obtain ⟨k,hk⟩ := List.mem_iff_getElem?.mp ho
  have lt : k < j := by
    have hx := (List.getElem?_eq_some_iff.mp hk).choose
    rw [List.length_take] at hx; omega
  rw [List.getElem?_take_of_lt lt] at hk
  refine ⟨k,lt,?_⟩
  rw [hk]
  cases o with
  | segment | delivered => cases ev
  | issued b x =>
    have own : x.actor = b := ownership run _ (List.mem_of_getElem? hk) _ rfl
    by_cases eq : b = a
    · subst b
      simp at ev
      simp [Occurrence.event?,ev]
    · simp [eq] at ev

private theorem hb_path {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a e e' i j} (hi : (f.history[i]? >>= Occurrence.event?) = some (a,e))
    (hj : (f.history[j]? >>= Occurrence.event?) = some (a,e'))
    (ne : ∀ t, e ≠ .complete t) (ne' : ∀ t, e' ≠ .complete t)
    (lt : i < j) (p : Addr) : HB (launch g) f.history p i j := by
  have program {x : Occurrence} {v} (mem : x ∈ f.history)
      (ev : x.event? = some (a,v)) (notDel : ∀ t, v ≠ .complete t) : x.program? = some a := by
    cases x with
    | segment => cases ev
    | delivered _ t _ => cases ev; exact (notDel t rfl).elim
    | issued b y =>
      cases ev
      exact congrArg some (ownership run _ mem _ rfl).symm
  obtain ⟨x,hx,evx⟩ := Option.bind_eq_some_iff.mp hi
  obtain ⟨y,hy,evy⟩ := Option.bind_eq_some_iff.mp hj
  exact .single ⟨x,y,hx,hy,lt,.inl ⟨a,program (List.mem_of_getElem? hx) evx ne,
      program (List.mem_of_getElem? hy) evy ne'⟩⟩

theorem proxy_waited {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (r q : Fin 4) {j} (atRel : (f.history[j]? >>= Occurrence.event?) =
      some (barrier g r,(relEm (barrier g r) (WholeGrid.marker r)).event)) :
    ∃ i, (f.history[i]? >>= Occurrence.event?) = some (Shard.sender q,
        Event.complete (Shard.packet q g.size)) ∧
      ∀ p : Addr, p.space = .global r.val → HB (launch g) f.history p i j := by
  let pre := [(acqEm (barrier g r) (redDone r) 1).event,
      waitFor 0,waitFor 1,waitFor 2,waitFor 3,WorldBarrier.arrive,WorldBarrier.waitAll]
  have log_ : events (barrier g r) f.history <+:
      pre ++ (relEm (barrier g r) (WholeGrid.marker r)).event :: [] := by
    have prefix_ := script_prefix (proxy g r).1 (proxy g r).2 run
    simpa [logOf,barrier,WholeGrid.script_proxy,WorldBarrier.ranks,pre,relEm,
      WholeGrid.book,CurrentStreamOrder.Bookkeeping.release] using prefix_
  have unique : (relEm (barrier g r) (WholeGrid.marker r)).event ∉ pre := by
    simp [pre,relEm,acqEm,waitFor,WorldBarrier.arrive,WorldBarrier.waitAll]
  have prev := earlier_log run log_ unique (fun _ h => by cases h) atRel
  have in_pre : waitFor q.val ∈ pre := by fin_cases q <;> simp [pre]
  obtain ⟨k,lt,atWait⟩ := find_event run (prev.subset in_pre)
  obtain ⟨i,atDel,hb⟩ := delivered_before run r q atWait
  exact ⟨i,atDel,fun p hp => HB.trans (hb p hp)
    (hb_path run atWait atRel (fun _ h => by cases h) (fun _ h => by cases h) lt p)⟩

/-- From every K12 delivery counter to the current-stream acquire at
a final K13/K14 CTA. The signed edge is for the receiving PE's global cells. -/
theorem delivery_acquire {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r q : Fin 4) (pid : Nat) {j}
    (atAcq : (f.history[j]? >>= Occurrence.event?) =
      some (ShardReaders.actor r pid,(WholeGrid.book g.tma g.rows g.cols r).acquire)) :
    ∃ i, (f.history[i]? >>= Occurrence.event?) = some (Shard.sender q,
        Event.complete (Shard.packet q g.size)) ∧
      ∀ p : Addr, p.space = .global r.val → HB (launch g) f.history p i j := by
  obtain ⟨k,atRel,marker⟩ := handoff run (.released r) (b:=ShardReaders.actor r pid) rfl atAcq
  obtain ⟨i,atDel,hb⟩ := proxy_waited run r q atRel
  exact ⟨i,atDel,fun p hp => HB.trans (hb p hp) (marker p)⟩

theorem complete_delivery_acquire {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (complete : Complete f) (r q : Fin 4) (pid : Nat)
    (lt : pid < numReaders g.tma g.rows g.cols) :
    ∃ i j, (f.history[i]? >>= Occurrence.event?) = some (Shard.sender q,
        Event.complete (Shard.packet q g.size)) ∧
      (f.history[j]? >>= Occurrence.event?) =
        some (ShardReaders.actor r pid,(WholeGrid.book g.tma g.rows g.cols r).acquire) ∧
      ∀ p : Addr, p.space = .global r.val → HB (launch g) f.history p i j := by
  have mem := reader_acquired g r pid lt run complete
  have pre : (WholeGrid.book g.tma g.rows g.cols r).acquire ∈
      events (ShardReaders.actor r pid) (f.history.take f.history.length) := by simpa using mem
  obtain ⟨j,_,atAcq⟩ := find_event run pre
  obtain ⟨i,atDel,hb⟩ := delivery_acquire run r q pid atAcq
  exact ⟨i,j,atDel,atAcq,hb⟩

/-- A complete path executes its terminal segment. The exact event projection
just before that segment is retained, together with its actual memory. -/
theorem terminal {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a seg gs} (start_ : (launch g).start a = some 0)
    (code : (launch g).program a = path seg gs) (done : f.pc a = none) :
    ∃ pre s new, Run (launch g) ((launch g).initial m) pre s ∧
      s.pc a = some (.ready gs.length) ∧ (seg gs.length).run s.mem = some new ∧
      f.history.take s.history.length = s.history ∧
      f.history[s.history.length]? = some (.segment a
        ((seg gs.length).reads s.mem) ((seg gs.length).writes s.mem)) ∧
      events a s.history = logOf gs := by
  let live (s : Config Nat) := ∃ i, i ≤ gs.length ∧
    (s.pc a = some (.ready i) ∨ ∃ h t, gs[i]? = some (h,t) ∧
      s.pc a = some (.waiting h t (fun _ => i+1)))
  suffices ∀ {v ds ps}, Run (launch g) ((launch g).initial m) ps v →
      Run (launch g) v ds f → live v →
      ∃ pre s new, Run (launch g) ((launch g).initial m) pre s ∧
        s.pc a = some (.ready gs.length) ∧ (seg gs.length).run s.mem = some new ∧
        f.history.take s.history.length = s.history ∧
        f.history[s.history.length]? = some (.segment a
          ((seg gs.length).reads s.mem) ((seg gs.length).writes s.mem)) ∧
        events a s.history = logOf gs from
    this (.nil _) run ⟨0,Nat.zero_le _,.inl (by simp [Launch.initial,start_])⟩
  clear run
  intro v ds ps pre tail
  induction tail generalizing ps with
  | nil =>
    rintro ⟨i,_,alive⟩
    rw [done] at alive
    simp at alive
  | @cons old nxt final c rest st after ih =>
    intro before
    have pre' := appendRuns' pre (.cons st (.nil _))
    obtain ⟨i,le,alive⟩ := before
    cases st with
    | @segment b pc seg' mem at_ eq _ _ success =>
      by_cases who : b = a
      · subst who
        rw [at_] at alive
        rcases alive with same|⟨_,_,_,bad⟩
        · cases same
          rcases lt_or_eq_of_le le with lt|last
          · apply ih done pre'
            have here := List.getElem?_eq_getElem lt
            refine ⟨_,le,.inr ⟨gs[i].1,gs[i].2,here,?_⟩⟩
            simp only [Function.update_self,code,path,here,Next.cursor]
            rfl
          · subst i
            rw [code] at eq
            subst seg'
            obtain ⟨z,eqn⟩ := after.history_ext
            refine ⟨ps,old,mem,pre,at_,success,?_,?_,?_⟩
            · rw [eqn,List.append_assoc,List.take_append_of_le_length (le_refl _),List.take_length]
            · rw [eqn,List.append_assoc,List.getElem?_append_right (le_refl _)]
              simp [path]
            · rcases (trace_of_path start_ code pre).1 with ⟨bad,_⟩|⟨i,ok,position⟩
              · rw [at_] at bad; cases bad
              · rw [at_] at position
                rcases position with same|⟨_,_,_,bad⟩
                · cases same; simpa using ok
                · cases bad
        · cases bad
      · apply ih done pre'
        exact ⟨_,le,by simpa only [Function.update_of_ne (Ne.symm who)] using alive⟩
    | @fire b h t k final' vs at_ _ _ =>
      apply ih done pre'
      by_cases who : b = a
      · subst who; rw [at_] at alive
        rcases alive with bad|⟨_,_,here,same⟩
        · cases bad
        · cases same
          exact ⟨i+1,(List.getElem?_eq_some_iff.mp here).choose,.inl (by simp)⟩
      · exact ⟨_,le,by simpa only [Function.update_of_ne (Ne.symm who)] using alive⟩
    | deliver => exact ih done pre' ⟨_,le,alive⟩

private theorem final_code (g : Shape) (r : Fin 4) (i : Nat)
    (lt : i < numReaders g.tma g.rows g.cols) :
    let a := ShardReaders.actor r i
    (launch g).start a = some 0 ∧
    ∃ seg gs, (launch g).program a = path seg gs ∧
      seg gs.length = ShardReaders.segment g.tma r g.rows g.cols i ∧
      (WholeGrid.book g.tma g.rows g.cols r).acquire ∈ logOf gs := by
  intro a
  rcases Nat.eq_zero_or_pos i with rfl | pos
  · refine ⟨(issuer g r).1,_,_,(issuer g r).2,?_,?_⟩
    · simp [lt]
    · simp [lt,logOf,WholeGrid.acquire]
  · let x := WholeGrid.acquire g.tma g.rows g.cols r i
    refine ⟨(reader g r i pos lt).1, (g.suffix.program a).segment, [(x,[])], ?_, ?_, List.mem_singleton.mpr rfl⟩
    · rw [(reader g r i pos lt).2]
      unfold path Shape.suffix WholeGrid.launch
      simp only [a,WholeGrid.script_reader_pos _ _ _ r pos lt]
      congr 1
      funext pc s
      cases pc with
      | zero => rfl
      | succ pc => simp
    · have eq := WholeGrid.actor_segment_eq g.tma g.rows g.cols g.w r lt
      rw [WholeGrid.script_reader_pos _ _ _ r pos lt] at eq
      exact eq

/-- A finished final CTA has executed the actual quoted reader segment
after the delivery. No other CTA needs to have finished. -/
theorem delivery_reader {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r q : Fin 4) (pid : Nat) (lt : pid < numReaders g.tma g.rows g.cols)
    (done : f.pc (ShardReaders.actor r pid) = none) :
    let a := ShardReaders.actor r pid
    let read := ShardReaders.segment g.tma r g.rows g.cols pid
    ∃ pre s new i, Run (launch g) ((launch g).initial (boot g x ambient)) pre s ∧
      f.history.take s.history.length = s.history ∧ read.run s.mem = some new ∧
      f.history[s.history.length]? = some (.segment a (read.reads s.mem) (read.writes s.mem)) ∧
      (f.history[i]? >>= Occurrence.event?) = some (Shard.sender q,
        Event.complete (Shard.packet q g.size)) ∧
      ∀ p : Addr, p.space = .global r.val → HB (launch g) f.history p i s.history.length := by
  intro a read
  obtain ⟨start_,seg,gs,code,atEnd,acquire⟩ := final_code g r pid lt
  obtain ⟨pre,s,new,reached,_,out,take,last,ev⟩ := terminal run start_ code done
  rw [atEnd] at out last
  have prior : (WholeGrid.book g.tma g.rows g.cols r).acquire ∈
      events a (f.history.take s.history.length) := by
    rw [take,ev]; exact acquire
  obtain ⟨j,earlier,atAcq⟩ := find_event run prior
  obtain ⟨i,atDel,hb⟩ := delivery_acquire run r q pid atAcq
  refine ⟨pre,s,new,i,reached,take,out,last,atDel,fun p hp => HB.trans (hb p hp) ?_⟩
  obtain ⟨o,ho,hit⟩ := Option.bind_eq_some_iff.mp atAcq
  have who : o.program? = some a := by
    cases o with
    | segment | delivered => cases hit
    | issued b em =>
      have eq : em.actor = a := (Prod.mk.inj (Option.some.inj hit)).1
      have own : em.actor = b := ownership run _ (List.mem_of_getElem? ho) _ rfl
      exact congrArg some (own.symm.trans eq)
  exact .single ⟨_,_,ho,last,earlier,.inl ⟨a,who,rfl⟩⟩

theorem pending_kind {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {o} (mem : o ∈ f.pending) :
    ∃ r, o.owner = Shard.sender r ∧ o.transfer = Shard.packet r g.size := by
  obtain ⟨a,pc,s,h,t,k,nx,x,hx,own,ev⟩ := run.pending_within _ mem
  obtain ⟨actor,src⟩ := (duties g a pc s h t k nx).2 x hx
  rcases src with ⟨r,who,init⟩|⟨off,_⟩
  · exact ⟨r,own.symm.trans (actor.trans who),Event.initiate.inj (ev.symm.trans init)⟩
  · exact (off _ ev).elim

/-- All four pending-transfer fault cases are excluded on every prefix.
This does not cover faults of a program cursor. -/
theorem no_pending_fault {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {o} (mem : o ∈ f.pending) : ¬ PendingFault (launch g) f o := by
  obtain ⟨r,_,tr⟩ := pending_kind run mem
  rintro (bad | ⟨k,p,mode,acc,bad⟩ | ⟨b,hb,_,bad⟩ | ⟨b,p,hb,eq,_⟩)
  · apply bad
    intro k p mode acc
    rw [tr] at acc
    obtain ⟨_,_,i,rfl⟩ := (WholeGrid.complete_accesses_iff ..).mp acc
    exact ⟨trivial,Or.inr rfl⟩
  · rw [tr] at acc
    obtain ⟨_,_,i,rfl⟩ := (WholeGrid.complete_accesses_iff ..).mp acc
    exact bad trivial
  · rw [tr,WholeGrid.packet_completion] at hb
    cases hb; cases bad
  · rw [tr,WholeGrid.packet_completion] at hb
    cases hb; cases eq

private theorem no_fake {l : Launch Nat} {m cs f} (run : Run l (l.initial m) cs f)
    {x a} (mem : Occurrence.issued a x ∈ f.history) {t} (eq : x.event = .complete t) : False := by
  have off {u v xs vs b} (grp : FireGroup l b u xs v vs) (hx : x ∈ xs) : False := by
    induction grp with
    | nil => cases hx
    | cons _ _ _ fire _ ih =>
      rcases List.mem_cons.mp hx with rfl|h
      · cases fire <;> cases eq
      · exact ih h
  have go {u v ds} (r : Run l u ds v) (h : Occurrence.issued a x ∈ v.history) :
      Occurrence.issued a x ∈ u.history := by
    induction r with
    | nil => exact h
    | cons st _ ih =>
      specialize ih h
      cases st with
      | segment | deliver =>
        rcases List.mem_append.mp ih with old|bad
        · exact old
        · cases List.mem_singleton.mp bad
      | fire _ _ grp =>
        rw [Shape.fireHistory grp] at ih
        rcases List.mem_append.mp ih with old|bad
        · exact old
        · obtain ⟨y,hy,hit⟩ := List.mem_map.mp bad
          cases hit
          exact (off grp hy).elim
  cases go run mem

theorem completion_occurs {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a t} {i : Nat} (he : (f.history[i]? >>= Occurrence.event?) = some (a,.complete t)) :
    ∃ start, f.history[i]? = some (.delivered a t start) := by
  obtain ⟨o,ho,ev⟩ := Option.bind_eq_some_iff.mp he
  cases o with
  | segment => cases ev
  | delivered => cases ev; exact ⟨_,ho⟩
  | issued => exact (no_fake run (List.mem_of_getElem? ho) ((Prod.mk.inj (Option.some.inj ev)).2)).elim

/-- A K12 delivery write and its final read, both checked at the actual
destination word. The witness includes the two signed accesses. -/
theorem payload_hb {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (pid : Nat) (lt : pid < numReaders g.tma g.rows g.cols)
    (done : f.pc (ShardReaders.actor r pid) = none) (index : Fin g.size) :
    let q := ShardReaders.peer r
    let dest := Shard.dest q g.size index
    ∃ i j start, f.history[i]? = some (Occurrence.delivered (Shard.sender q)
        (Shard.packet q g.size) start) ∧
      f.history[j]? = some (WholeGrid.readerOcc g.tma g.rows g.cols pid r) ∧
      (Occurrence.delivered (Shard.sender q) (Shard.packet q g.size) start).access dest .store .plain ∧
      (WholeGrid.readerOcc g.tma g.rows g.cols pid r).access dest .load .plain ∧
      HB (launch g) f.history dest i j := by
  intro q dest
  obtain ⟨_,s,_,i,_,_,_,last,atDel,hb⟩ := delivery_reader run r q pid lt done
  obtain ⟨start,occ⟩ := completion_occurs run atDel
  have space : dest.space = .global r.val := by
    rw [show dest = Shard.dest (ShardReaders.peer r) g.size index from rfl,
        WholeGrid.dest_space,WholeGrid.peer_peer]
  refine ⟨i,s.history.length,start,occ,last,?_,?_,hb dest space⟩
  · exact (WholeGrid.complete_accesses_iff ..).mpr ⟨rfl,rfl,index,rfl⟩
  · have small : q.val / 2 < 2 := by omega
    refine ⟨space,rfl,?_⟩
    change q.val / 2 * g.size + index.val < 2 * g.size
    exact lt_of_lt_of_le (Nat.add_lt_add_left index.isLt _)
      (by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right _ small)

#axiomsClean delivery_source
#print_trust_assumptions delivery_source
#axiomsClean delivered_before
#print_trust_assumptions delivered_before
#axiomsClean earlier_log
#print_trust_assumptions earlier_log
#axiomsClean proxy_waited
#print_trust_assumptions proxy_waited
#axiomsClean delivery_acquire
#print_trust_assumptions delivery_acquire
#axiomsClean complete_delivery_acquire
#print_trust_assumptions complete_delivery_acquire
#axiomsClean terminal
#print_trust_assumptions terminal
#axiomsClean delivery_reader
#print_trust_assumptions delivery_reader
#axiomsClean pending_kind
#print_trust_assumptions pending_kind
#axiomsClean no_pending_fault
#print_trust_assumptions no_pending_fault
#axiomsClean completion_occurs
#print_trust_assumptions completion_occurs
#axiomsClean payload_hb
#print_trust_assumptions payload_hb
end VeriTile.Bench.T06.HostShard.Stream
