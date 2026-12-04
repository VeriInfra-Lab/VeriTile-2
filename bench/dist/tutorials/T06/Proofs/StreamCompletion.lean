import bench.dist.tutorials.T06.Proofs.StreamPrefix

namespace VeriTile.Bench.T06.ReturnToReader
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16
open WorldBarrier
open private events idle from bench.dist.tutorials.T06.Proofs.WorldRun
open private Position keepPosition inactive_step from bench.dist.tutorials.T06.Proofs.CompletedEvents
open private issueCount issueCount_eq historyHere from bench.dist.tutorials.T06.Proofs.RaceFree
open private balanced runBalance from bench.dist.tutorials.T06.CounterRuns
open private everyPayload from bench.dist.tutorials.T06.Proofs.PhysicalValues
open private embed mapped published from bench.dist.tutorials.T06.Proofs.ReturnToReader

private abbrev WRun (w : CellWrites) (init : DistState) (cs : Schedule) (s : Config Nat) :=
  Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s

private theorem issuer_tail {w : CellWrites} {init : DistState} {cs : Schedule} {s : Config Nat} {i : Nat} (run : WRun w init cs s)
    (ret : s.history[i]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩)) (r : Fin 4) :
    s.pc (issuer r) = none ∨ s.pc (issuer r) = some (.ready 1) := by
  have start : (WorldBarrier.launch Bool.true w).start (issuer r) = some 0 := by
    simp [WorldBarrier.launch,issuer,Agent.rankOf,r.isLt]
  have code : events Bool.true (issuer r) = [.initiate (transfer r)] := by simp [events,issuer,Agent.rankOf]
  have go {a b : Config Nat} {ys} (steps : Run (WorldBarrier.launch Bool.true w) a ys b)
      (pos : Position (events Bool.true (issuer r)) (issuer r) (programEvents a.history (issuer r)) (a.pc (issuer r))) :
      Position (events Bool.true (issuer r)) (issuer r) (programEvents b.history (issuer r)) (b.pc (issuer r)) := by
    induction steps with
    | nil => exact pos
    | cons one _ ih => exact ih (keepPosition pos one)
  have pos := go run (by simp [start,Position,Launch.initial,programEvents])
  obtain ⟨j,a,n,_,_,_,atj,_⟩ := ge4_deliveries run 3 ret r
  have posDel : 0 < s.trace.countP (fun x => decide (x.2 = .complete (transfer r))) :=
      List.countP_pos_iff.mpr ⟨(a,.complete (transfer r)),List.mem_filterMap.mpr
        ⟨_,List.mem_of_getElem? atj,rfl⟩,by simp⟩
  have bal := runBalance run (transfer r) (by simp [balanced,Launch.initial,Machine.trace])
  have count := issueCount_eq s.history r (historyHere run)
  unfold balanced at bal
  change s.trace.countP (fun x => decide (x.2 = .initiate (transfer r))) = _ at count
  have nonempty : 0 < (programEvents s.history (issuer r)).length := by omega
  rw [code] at pos
  cases head : s.pc (issuer r) with
  | none => exact Or.inl rfl
  | some c =>
    rw [head] at pos
    cases c with
    | ready pc =>
      obtain ⟨bound,seen⟩ := pos
      have nz : pc ≠ 0 := by rintro rfl; rw [seen] at nonempty; simp at nonempty
      change pc ≤ 1 at bound
      have eq : pc = 1 := by omega
      exact Or.inr (by rw [eq])
    | waiting e es k =>
      obtain ⟨n,e,found,_,_,_,seen⟩ := pos
      have bound := (List.getElem?_eq_some_iff.mp found).1
      change n < 1 at bound
      have z : n = 0 := by omega
      rw [z] at seen; rw [seen] at nonempty; simp at nonempty

private def Gentle (e : Event) : Prop :=
  (∃ k : Fin 4, e = waitFor k) ∨ e = WorldBarrier.arrive ∨ e = waitAll

private def Regular (a : Agent) : Option (Cursor Nat) → Prop
  | none => True
  | some (.ready pc) => if a = barrierProxy then pc = 7
    else if a = issuer a.rankOf then pc = 1 else a.rankOf < 4 ∧ a = proxy a.rankOf
  | some (.waiting h xs _) => a ≠ barrierProxy ∧ a ≠ issuer a.rankOf ∧ a.rankOf < 4 ∧
      a = proxy a.rankOf ∧ xs = [] ∧ h.data = .noValue ∧ Gentle h.event

private theorem active_at {w init cs s} (run : WRun w init cs s) (a : Agent) (live : s.pc a ≠ none) :
    a.rankOf < 4 ∧ (a = issuer a.rankOf ∨ a = proxy a.rankOf) := by
  by_contra off
  have initially : ((WorldBarrier.launch Bool.true w).initial init).pc a = none := by
    simp [WorldBarrier.launch,Launch.initial,off]
  have go {u v : Config Nat} {ys} (steps : Run (WorldBarrier.launch Bool.true w) u ys v)
      (pc : u.pc a = none) : v.pc a = none := by
    induction steps with
    | nil => exact pc
    | cons one _ ih => exact ih (inactive_step pc one)
  exact live (go run initially)

private theorem published_regular {w : CellWrites} {init : DistState} {cs : Schedule} {s : Config Nat} {i : Nat} (phase : WRun w init cs s)
    (ret : s.history[i]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩))
    (a : Agent) (other : a ≠ reader) : Regular a ((published w (embed s)).pc a) := by
  by_cases proxy3 : a = barrierProxy
  · subst a; simp [published,Regular]
  simp only [published,Function.update_of_ne proxy3,embed,mapped]
  cases old : s.pc a with
  | none => simp [other,proxy3,Regular]
  | some cur =>
    have active := active_at phase a (by rw [old]; simp)
    by_cases iss : a = issuer a.rankOf
    · let r : Fin 4 := ⟨_,active.1⟩
      have who : a = issuer r := iss
      have tail := issuer_tail phase ret r
      rw [←who,old] at tail
      rcases tail with impossible | eq
      · contradiction
      · cases eq; simp only [Regular,if_neg proxy3,if_pos iss]
    · have pp := active.2.resolve_left iss
      cases cur with
      | ready pc => simpa [mapped,Regular,proxy3,iss] using And.intro active.1 pp
      | waiting x xs k =>
        obtain ⟨e,src,rfl,rfl⟩ := waiting_own_event phase old
        refine ⟨proxy3,iss,active.1,pp,rfl,rfl,?_⟩
        cases src with
        | initiate r who => exact (iss (by rw [who]; rfl)).elim
        | acquire r k who => exact Or.inl ⟨k,rfl⟩
        | arrive => exact Or.inr (Or.inl rfl)
        | leave => exact Or.inr (Or.inr rfl)
#axiomsClean issuer_tail
#axiomsClean published_regular
private theorem quiet_next {tma : Bool} {w : CellWrites} {a : Agent} {pc : Nat} (m : DistState)
    (other : a ≠ reader) (q : Regular a (some (.ready pc))) :
    Regular a (((launch tma w).program a).next pc m).cursor := by
  by_cases bp : a = barrierProxy
  · subst a
    obtain rfl : pc = 7 := by simpa [Regular] using q
    trivial
  by_cases iss : a = issuer a.rankOf
  · obtain rfl : pc = 1 := by simpa only [Regular,if_neg bp,if_pos iss] using q
    simp only [launch,other,bp,false_and,if_false,WorldBarrier.launch,events,if_pos iss]; trivial
  obtain ⟨lt,pr⟩ : a.rankOf < 4 ∧ a = proxy a.rankOf := by simpa [Regular,bp,iss] using q
  let r : Fin 4 := ⟨a.rankOf,lt⟩
  have code : events Bool.true a = ranks.map waitFor ++ [WorldBarrier.arrive,waitAll] := by
    unfold events
    rw [if_neg iss]
    exact (plans r).1
  simp only [launch,other,bp,false_and,if_false,WorldBarrier.launch]
  cases hit : (events Bool.true a)[pc]? with
  | none => trivial
  | some e =>
    refine ⟨bp,iss,lt,pr,rfl,rfl,?_⟩
    have entry := List.mem_of_getElem? hit
    rw [code,List.mem_append] at entry
    rcases entry with fromRanks | last
    · obtain ⟨n,hn,rfl⟩ := List.mem_map.mp fromRanks
      have bound : n < 4 := by
        change n ∈ [0,1,2,3] at hn
        simp only [List.mem_cons,List.not_mem_nil,or_false] at hn
        rcases hn with rfl|rfl|rfl|rfl <;> decide
      exact Or.inl ⟨⟨n,bound⟩,rfl⟩
    · simp only [List.mem_cons,List.not_mem_nil,or_false] at last
      exact Or.inr last

private theorem final_regular {tma : Bool} {w : CellWrites} {s f : Config Nat} {a : Agent}
    (other : a ≠ reader) (q : Regular a (s.pc a)) (one : step (launch tma w) s (.agent a) f) :
    ∃ o, f.history = s.history ++ [o] ∧ o.onlyAddsTo (.word marker) ∧
      f.mem = s.mem ∧ f.pending = s.pending ∧
      (∀ b, b ≠ a → f.pc b = s.pc b) ∧ Regular a (f.pc a) := by
  cases one with
  | @segment _ pc seg mem atPC code owner access success =>
    rw [atPC] at q
    have es : seg = idle a := by simpa [launch,other,WorldBarrier.launch] using code
    rw [es] at success
    have em : s.mem = mem := Option.some.inj success
    subst mem
    refine ⟨_,rfl,?_,rfl,rfl,fun b h => Function.update_of_ne h ..,?_⟩
    · simp [es,Occurrence.onlyAddsTo,idle]
    · simp only [Function.update_self]
      exact quiet_next s.mem other q
  | @fire _ h xs k final vs atPC own grp =>
    rw [atPC] at q
    obtain ⟨bp,iss,lt,pr,rfl,data,quiet⟩ := q
    cases grp with
    | cons _ _ _ fire_ rest =>
      cases rest
      cases h with
      | mk emitter event payload =>
        cases data
        rcases quiet with ⟨r,rfl⟩ | rfl | rfl <;> cases fire_ <;>
          refine ⟨_,rfl,?_,rfl,rfl,fun b hb => Function.update_of_ne hb ..,?_⟩
        all_goals first
          | solve | simp [Occurrence.onlyAddsTo,Event.onlyAddsTo,waitFor,waitAll,WorldBarrier.arrive]
          | simpa only [Function.update_self,Regular,if_neg bp,if_neg iss] using And.intro lt pr
private abbrev AcqAt (h : History) (i : Nat) := h[i]? = some (.issued reader acquire)
private abbrev TileAt (h : History) (i : Nat) :=
  h[i]? = some (.segment reader FinalSchedule.reads FinalSchedule.writes)

private inductive ReaderState (cut : Nat) (v : Word) (s : Config Nat) : Prop
  | retiring (pc : s.pc reader = some (.ready 1))
  | parked (pc : s.pc reader = some (.waiting acquire [] (fun _ => 2)))
  | enabled (pc : s.pc reader = some (.ready 2)) (i : Nat) (lt : cut < i) (seen : AcqAt s.history i)
  | finished (pc : s.pc reader = none) (i j : Nat) (lt : cut < i) (order : i < j)
      (acq : AcqAt s.history i) (read : TileAt s.history j)
      (result : readBF16 (s.mem.cell FinalSchedule.output) = some v)

private theorem keepIndex {h more : History} {i : Nat} {o : Occurrence} (atIndex : h[i]? = some o) :
    (h ++ more)[i]? = some o :=
  (List.getElem?_append_left ((List.getElem?_eq_some_iff.mp atIndex).1)).trans atIndex

private theorem hold_reader {cut v} {s t : Config Nat} {o : Occurrence}
    (q : ReaderState cut v s) (pc : t.pc reader = s.pc reader) (mem : t.mem = s.mem)
    (history : t.history = s.history ++ [o]) : ReaderState cut v t := by
  cases q with
  | retiring h => exact .retiring (pc.trans h)
  | parked h => exact .parked (pc.trans h)
  | enabled h i lt seen => exact .enabled (pc.trans h) i lt (history ▸ keepIndex seen)
  | finished h i j lt le acq read result =>
    exact .finished (pc.trans h) i j lt le
      (history ▸ keepIndex acq) (history ▸ keepIndex read) (mem ▸ result)

private structure Post (tma : Bool) (cut : Nat) (v : Word) (s : Config Nat) : Prop where
  rel : s.history[cut]? = some (.issued barrierProxy release)
  adds : ∀ i o, cut < i → s.history[i]? = some o → o.onlyAddsTo (.word marker)
  noPending : s.pending = []
  raw : FinalSchedule.payload tma s.mem = some v
  regular : ∀ a, a ≠ reader → Regular a (s.pc a)
  readerState : ReaderState cut v s

private theorem grow {tma cut v} {s t : Config Nat} (q : Post tma cut v s) (o : Occurrence)
    (hist : t.history = s.history ++ [o]) (how : o.onlyAddsTo (.word marker))
    (nop : t.pending = []) (raw : FinalSchedule.payload tma t.mem = some v)
    (regular : ∀ a, a ≠ reader → Regular a (t.pc a)) (readerState : ReaderState cut v t) :
    Post tma cut v t := by
  refine ⟨hist ▸ keepIndex q.rel,?_,nop,raw,regular,readerState⟩
  intro i x lt seen
  rw [hist] at seen
  by_cases old : i < s.history.length
  · rw [List.getElem?_append_left old] at seen
    exact q.adds i x lt seen
  have bound := (List.getElem?_eq_some_iff.mp seen).1
  simp only [List.length_append,List.length_cons,List.length_nil] at bound
  obtain rfl : i = s.history.length := by omega
  simp at seen
  subst x; exact how

private theorem at_ready {tma w} {s f : Config Nat} {n : Nat}
    (atPC : s.pc reader = some (.ready n)) (one : step (launch tma w) s (.agent reader) f) :
    let prog := (launch tma w).program reader
    let seg := prog.segment n
    ∃ m, seg.run s.mem = some m ∧ f = {s with
      mem := m,
      history := s.history ++ [.segment reader (seg.reads s.mem) (seg.writes s.mem)],
      pc := Function.update s.pc reader ((prog.next n s.mem).cursor)} := by
  cases one with
  | fire hp _ _ => rw [atPC] at hp; cases hp
  | segment hp hs _ _ ok =>
    rw [atPC] at hp
    cases hp
    subst_vars
    exact ⟨_,ok,rfl⟩

private theorem at_acquire {tma w} {s f : Config Nat}
    (atPC : s.pc reader = some (.waiting acquire [] (fun _ => 2)))
    (one : step (launch tma w) s (.agent reader) f) :
    f = {s with
      history := s.history ++ [.issued reader acquire],
      pc := Function.update s.pc reader (some (.ready 2))} := by
  cases one with
  | segment hp _ _ _ _ => rw [atPC] at hp; cases hp
  | fire hp _ grp =>
    rw [atPC] at hp
    cases hp
    cases grp with
    | cons _ _ _ fire_ rest => cases rest; cases fire_; rfl

private theorem reader_effect {tma cut v w} {s f : Config Nat} (q : Post tma cut v s)
    (st : step (launch tma w) s (.agent reader) f) : Post tma cut v f := by
  have before : cut < s.history.length := (List.getElem?_eq_some_iff.mp q.rel).1
  cases q.readerState with
  | finished pc _ _ _ _ _ _ _ =>
    cases st with
    | segment h _ _ _ _ => rw [pc] at h; cases h
    | fire h _ _ => rw [pc] at h; cases h
  | retiring pc =>
    obtain ⟨m,ok,rfl⟩ := at_ready pc st
    change some s.mem = some m at ok
    cases ok
    refine grow q _ rfl ?_ q.noPending q.raw ?_ ?_
    · intro p _; exact Set.notMem_empty p
    · intro a ne; simpa [Function.update_of_ne ne] using q.regular a ne
    · exact .parked (by simp only [Function.update_self]; rfl)
  | parked pc =>
    obtain rfl := at_acquire pc st
    refine grow q _ rfl ?_ q.noPending q.raw ?_ ?_
    · trivial
    · intro a ne; simpa [Function.update_of_ne ne] using q.regular a ne
    · exact .enabled (by simp) s.history.length before (by simp [AcqAt])
  | enabled pc i lt seen =>
    obtain ⟨m,ok,rfl⟩ := at_ready pc st
    change (FinalSchedule.payload tma s.mem).map _ = some m at ok
    rw [q.raw] at ok
    cases ok
    have still : FinalSchedule.payload tma (s.mem.putCell FinalSchedule.output (bf16Payload v)) = some v := by
      simpa only [FinalSchedule.payload,DistState.cell_putCell_ne _ (by decide : pe3Remote ≠ FinalSchedule.output),
        DistState.cell_putCell_ne _ (by decide : pe3Local ≠ FinalSchedule.output)] using q.raw
    refine grow q _ rfl ?_ q.noPending still ?_ ?_
    · intro p loc
      obtain rfl : p = marker := (Counter.word.inj loc).symm
      change marker ≠ FinalSchedule.output
      decide
    · intro a ne; simpa [Function.update_of_ne ne] using q.regular a ne
    · exact .finished (by simp only [Function.update_self]; rfl) i s.history.length lt
        ((List.getElem?_eq_some_iff.mp seen).1) (keepIndex seen) (by simp [TileAt,launch,FinalSchedule.segment])
        ((congrArg readBF16 (DistState.cell_putCell ..)).trans (read_written_word _))

private theorem post_step {tma cut v w} {s f : Config Nat} {c} (q : Post tma cut v s)
    (st : step (launch tma w) s c f) : Post tma cut v f := by
  cases c with
  | delivery n =>
    cases st with
    | deliver outstanding _ _ _ _ _ _ => have bad := congrArg List.length outstanding; simp [q.noPending] at bad
  | agent a =>
    by_cases eq : a = reader
    · subst a; exact reader_effect q st
    obtain ⟨o,hist,add,mem,pending,apart,safe⟩ := final_regular eq (q.regular a eq) st
    apply grow q o hist add (pending.trans q.noPending) (mem ▸ q.raw) _
      (hold_reader q.readerState (apart _ (Ne.symm eq)) mem hist)
    intro b ne
    by_cases same : b = a
    · subst b; exact safe
    · rw [apart b same]; exact q.regular b ne

#axiomsClean post_step

private theorem after_publish {w : CellWrites} {init : DistState} {cs : Schedule} {s : Config Nat} {i : Nat}
    (tma : Bool) (phase : WRun w init cs s)
    (ret : s.history[i]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩))
    {v : Word} (value : FinalSchedule.sourceAfterDelivery tma init = some v) :
    Post tma s.history.length v (published w (embed s)) := by
  obtain ⟨frame,_,_⟩ := everyPayload phase
  obtain ⟨_,_,_,_,_,_,_,_,remote,_⟩ := ge4_deliveries phase 3 ret 1
  have own := frame pe3Local (by intro r; fin_cases r <;> decide)
  have payload : FinalSchedule.payload tma (published w (embed s)).mem = some v := by
    unfold FinalSchedule.payload
    change (do let f ← FinalSchedule.execute tma (← readBF16 ((w.put s.mem marker (.of .nat 1)).cell pe3Remote))
                                  (← readBF16 ((w.put s.mem marker (.of .nat 1)).cell pe3Local))
               (f.read "output" 0).read .bf16) = _
    rw [w.read_other _ _ _ _ (by decide : pe3Remote ≠ marker),w.read_other _ _ _ _ (by decide : pe3Local ≠ marker),own]
    change s.mem.cell pe3Remote = init.cell pe1Source at remote
    rw [remote]; exact value
  refine ⟨by simp [published,embed],?_,(drained (r := 3) phase ret).1,payload,published_regular phase ret,?_⟩
  · intro n o lt seen
    have bound := (List.getElem?_eq_some_iff.mp seen).1
    simp [published,embed] at bound
    omega
  · rcases issuer_tail phase ret 3 with off | ready
    · apply ReaderState.parked
      change s.pc reader = none at off
      simp [published,embed,off,mapped,show reader ≠ barrierProxy by decide]
    · apply ReaderState.retiring
      change s.pc reader = some (.ready 1) at ready
      simp [published,embed,ready,mapped,show reader ≠ barrierProxy by decide]

/-- From the first PE3 stream-marker publication, every completing suffix
actually acquires that marker, executes the source reader and leaves its
quoted BF16 word in the physical output. Other CTAs can run between any
of these occurrences. The marker-to-acquire and acquire-to-read edges
refer to the completed execution's own history and physical remote cell. -/
theorem after_publication {w : CellWrites} {init : DistState} {cs : Schedule} {s : Config Nat} {i : Nat}
    (tma : Bool) (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (ret : s.history[i]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩))
    {v : Word} (value : FinalSchedule.sourceAfterDelivery tma init = some v)
    {ys : Schedule} {f : Config Nat} (suffix : Run (launch tma w) (published w (embed s)) ys f)
    (completed : Complete f) :
    ∃ ac rd, s.history.length < ac ∧ ac < rd ∧
      f.history[s.history.length]? = some (.issued barrierProxy release) ∧
      f.history[ac]? = some (.issued reader acquire) ∧
      f.history[rd]? = some (.segment reader FinalSchedule.reads FinalSchedule.writes) ∧
      HB (launch tma w) f.history pe3Remote s.history.length ac ∧
      DirectHB (launch tma w) f.history pe3Remote ac rd ∧
      readBF16 (f.mem.cell FinalSchedule.output) = some v := by
  have preserve {u z : Config Nat} {ss} (steps : Run (launch tma w) u ss z)
      (inv : Post tma s.history.length v u) : Post tma s.history.length v z := by
    induction steps with
    | nil => exact inv
    | cons one _ ih => exact ih (post_step inv one)
  have final := preserve suffix (after_publish tma phase ret value)
  have off := completed.1 reader
  cases final.readerState with
  | retiring pc => rw [off] at pc; cases pc
  | parked pc => rw [off] at pc; cases pc
  | enabled pc _ _ _ => rw [off] at pc; cases pc
  | finished _ ac rd lt order observed read cell =>
    refine ⟨ac,rd,lt,order,final.rel,observed,read,?_,?_,cell⟩
    · apply CountingEdge.hb
      refine ⟨barrierProxy,release.event,reader,.word marker,1,.atomic .gpu .release,.ge,1,.atomic .gpu .acquire,
        lt,?_,rfl,?_,Or.inl rfl,by simp [Counter.IsBarrier],?_,?_⟩
      · rw [final.rel]; rfl
      · rw [show f.history[ac]? = _ from observed]; rfl
      · intro n o lower _ located; exact final.adds n o lower located
      · simp [Mode.Pairs,Scope.covers,MemOrder.releases,MemOrder.acquires]; rfl
    · exact ⟨_,_,observed,read,order,Or.inl ⟨_,rfl,rfl⟩⟩
#axiomsClean after_publication
#print_trust_assumptions after_publication

open private earlier_return suffix_history from bench.dist.tutorials.T06.Proofs.StreamPrefix

/-- Each complete interleaving from a fresh marker writes the source word,
fires both synchronization points, and orders the transfer on the physical
PE3 input cell before the quoted output segment. -/
theorem all_complete_reads {tma : Bool} {w : CellWrites} {init : DistState} {cs f} {v : Word}
    (zero : (init.cell marker).readAs .nat = some 0)
    (value : FinalSchedule.sourceAfterDelivery tma init = some v)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) (done_ : Complete f) :
    readBF16 (f.mem.cell FinalSchedule.output) = some v ∧
      ∃ (ge pub ac rd j : Nat) (a : Agent) (n : Nat), ge < pub ∧ pub < ac ∧ ac < rd ∧
        f.history[ge]? = some (.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩) ∧
        f.history[pub]? = some (.issued barrierProxy release) ∧
        f.history[ac]? = some (.issued reader acquire) ∧
        f.history[rd]? = some (.segment reader FinalSchedule.reads FinalSchedule.writes) ∧
        f.history[j]? = some (.delivered a (transfer 1) n) ∧ HB (launch tma w) f.history pe3Remote j rd := by
  obtain ⟨s,_,rfl⟩ | ⟨_,s,_,phase,retired,_,suffix⟩ := split_run zero run
  · have impossible := done_.1 reader
    cases eq : s.pc reader <;> simp [embed,mapped,eq] at impossible
  · obtain ⟨ge,returned⟩ := earlier_return phase retired
    obtain ⟨rest,h⟩ := suffix_history suffix
    have hist : f.history = s.history ++ .issued barrierProxy release :: rest := by
      simpa [published,embed,List.append_assoc] using h
    obtain ⟨ac,rd,first,second,rel,wait,tile,markerHB,cta,cell⟩ := after_publication tma phase returned value suffix done_
    obtain ⟨j,a,n,delivery,toMarker⟩ := delivery_before_publication phase returned tma hist
    have inPhase := (List.getElem?_eq_some_iff.mp returned).1
    refine ⟨cell,ge,s.history.length,ac,rd,j,a,n,inPhase,first,second,?_,rel,wait,tile,delivery,(toMarker.trans markerHB).tail cta⟩
    rw [hist,List.getElem?_append_left inPhase]; exact returned

/-- Return the computed source word with both a completing execution and the
physical readback for all completing schedules of this launch. -/
def checkEvery (tma : Bool) (w : CellWrites) (init : DistState) : Option { v : Word //
    (∃ cs f, Run (launch tma w) ((launch tma w).initial init) cs f ∧ Complete f ∧
      readBF16 (f.mem.cell FinalSchedule.output) = some v) ∧
    ∀ cs f, Run (launch tma w) ((launch tma w).initial init) cs f → Complete f →
      readBF16 (f.mem.cell FinalSchedule.output) = some v } :=
  if hz : (init.cell marker).readAs .nat = some 0 then
    match hv : FinalSchedule.sourceAfterDelivery tma init with
    | some v => some ⟨v,complete_reader hz hv,fun _ _ run done_ => (all_complete_reads hz hv run done_).1⟩
    | none => none
  else none

#axiomsClean all_complete_reads
#axiomsClean checkEvery
#print_trust_assumptions all_complete_reads

end VeriTile.Bench.T06.ReturnToReader
