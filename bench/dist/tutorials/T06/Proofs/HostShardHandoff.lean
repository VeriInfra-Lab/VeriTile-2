import bench.dist.tutorials.T06.Proofs.HostShardMarkers

/-! Unsigned #1612. Translate actual stream waits into earlier marker releases
and signed happens-before edges, including waits inside a firing group. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm isMarkerRegion)
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open Classical
noncomputable section

def writer (p : Addr) (o : Occurrence) : Option Agent := do
  let (a,e) ← o.event?
  if e = (relEm a p).event then some a else none

def writers (p : Addr) (h : History) := h.filterMap (writer p)

theorem writer_iff (p o a) :
    writer p o = some a ↔ o.event? = some (a,(relEm a p).event) := by
  cases ho : o.event? with
  | none => simp [writer,ho]
  | some v =>
    rcases v with ⟨b,e⟩
    simp [writer,ho]
    simp [relEm,and_comm]

structure Tallied (p : Addr) (h : History) (mem : DistState) : Prop where
  count : (mem.cell p).readAs .nat = some (writers p h).length
  passed : ∀ j a n, (h[j]? >>= Occurrence.event?) = some (a,(acqEm a p n).event) →
    n ≤ (writers p (h.take j)).length

private theorem Tallied.push {p h m} (t : Tallied p h m) {o : Occurrence} {m' : DistState}
    (cell : (m'.cell p).readAs .nat = some (writers p (h ++ [o])).length)
    (ok : ∀ a n, o.event? = some (a,(acqEm a p n).event) → n ≤ (writers p h).length) :
    Tallied p (h ++ [o]) m' := by
  refine ⟨cell,?_⟩
  intro j a n hit
  by_cases prev : j < h.length
  · rw [List.getElem?_append_left prev] at hit
    rw [List.take_append_of_le_length prev.le]
    exact t.passed _ _ _ hit
  · have lt := (List.getElem?_eq_some_iff.mp (Option.bind_eq_some_iff.mp hit).choose_spec.1).choose
    simp only [List.length_append,List.length_singleton] at lt
    have eq : j = h.length := by omega
    subst j
    rw [List.getElem?_append_right (le_refl _)] at hit
    simp only [Nat.sub_self,List.getElem?_cons_zero] at hit
    rw [List.take_append_of_le_length (le_refl _),List.take_length]
    exact ok _ _ hit

private theorem Tallied.skip {p h m} (t : Tallied p h m) {o : Occurrence} {m' : DistState}
    (cell : m'.cell p = m.cell p) (nw : writer p o = none)
    (ok : ∀ a n, o.event? = some (a,(acqEm a p n).event) → n ≤ (writers p h).length) :
    Tallied p (h ++ [o]) m' := by
  refine t.push ?_ ok
  rw [cell,t.count]
  simp [writers,nw]

private theorem tallyFire {g : Shape} {p a} {x : Emission} {s : Machine} {m pend v}
    (hp : isMarkerRegion p.region = Bool.true) (t : Tallied p s.history s.mem)
    (ok : permits g x.actor x.event)
    (fire : Fire (launch g) s x m pend v) :
    Tallied p (s.history ++ [.issued a x]) m := by
  cases fire with
  | load =>
    exact t.skip rfl (by simp [writer,Occurrence.event?,relEm]) (fun _ _ he => by cases he)
  | store b q mode value =>
    have ne : p ≠ q := by
      rintro rfl
      have bad := (ok .store p mode (.head _) rfl hp).2
      cases bad
    exact t.skip ((launch g).cells.read_other _ _ _ _ ne)
      (by simp [writer,Occurrence.event?,relEm]) (fun _ _ he => by cases he)
  | update b q mode value =>
    have ne : p ≠ q := by
      rintro rfl
      have bad := (ok .update p mode (.head _) rfl hp).2
      cases bad
    exact t.skip ((launch g).cells.read_other _ _ _ _ ne)
      (by simp [writer,Occurrence.event?,relEm]) (fun _ _ he => by cases he)
  | fence | initiate =>
    exact t.skip rfl (by simp [writer,Occurrence.event?,relEm]) (fun _ _ he => by cases he)
  | wait b c cmp n mode old read enabled =>
    refine t.skip rfl (by simp [writer,Occurrence.event?,relEm]) ?_
    intro b' n' hit
    cases hit
    change (s.mem.cell p).readAs .nat = _ at read
    rw [t.count] at read
    cases read
    exact enabled
  | bump b upd old read =>
    by_cases hit : upd.counter = .word p
    · have access : (upd.op.kind,p,upd.mode) ∈ (Event.bump upd).accesses := by
        simp [Event.accesses,Bump.accesses,hit]
      have wr : upd.op.kind.writes = Bool.true := by cases upd.op <;> rfl
      have eq : upd = ⟨.word p,.add,1,.atomic .gpu .release⟩ :=
        Event.bump.inj (ok _ _ _ access wr hp).2
      subst upd
      have read' : (s.mem.cell p).readAs .nat = some old := read rfl
      rw [t.count] at read'
      cases read'
      refine t.push ?_ (fun _ _ he => by cases he)
      simp only [bumpMem,CellWrites.read_same,SignalOp.apply]
      change some ((writers p s.history).length+1) = _
      simp [writers,writer,Occurrence.event?,relEm]
    · refine t.skip ?_ ?_ (fun _ _ he => by cases he)
      · unfold bumpMem
        split
        · exact (launch g).cells.read_other _ _ _ _ (by intro eq; subst p; contradiction)
        · rfl
      · cases he : writer p (.issued a ⟨b,.bump upd,.noValue⟩) with
        | none => rfl
        | some who =>
          have eq := (writer_iff ..).mp he
          cases eq
          contradiction
  | discardAdd b q n mode old read =>
    by_cases eq : p = q
    · subst q
      have grant := (ok .update p mode (.head _) rfl hp).2
      change (s.mem.cell p).readAs .nat = _ at read
      rw [t.count] at read
      cases read
      cases grant
      refine t.push ?_ (fun _ _ he => by cases he)
      rw [CellWrites.read_same]
      change some ((writers p s.history).length + 1) = _
      simp [writers,writer,Occurrence.event?,relEm]
    · refine t.skip ((launch g).cells.read_other _ _ _ _ eq) ?_ (fun _ _ he => by cases he)
      simp [writer,Occurrence.event?,relEm,Ne.symm eq]

private theorem tallyGroup {g : Shape} {p a s xs f vs}
    (hp : isMarkerRegion p.region = Bool.true)
    (grp : FireGroup (launch g) a s xs f vs)
    (t : Tallied p s.history s.mem)
    (clean : ∀ y ∈ f.trace, permits g y.1 y.2) :
    Tallied p f.history f.mem := by
  induction grp with
  | nil => exact t
  | @cons old x mem pend val tail _ _ _ _ _ fire rest ih =>
    apply ih _ clean
    apply tallyFire hp t _ fire
    apply clean (x.actor,x.event)
    apply List.mem_filterMap.mpr
    refine ⟨.issued a x, ?_, rfl⟩
    rw [Shape.fireHistory rest]
    exact List.mem_append_left _ (List.mem_append_right _ (.head _))

private theorem transferFrame (w : CellWrites) (s : DistState) (p : Addr)
    (xs : List (Addr × MemCell)) (avoid : ∀ v, (p,v) ∉ xs) :
    (xs.foldl (fun acc (q,v) => w.put acc q v) s).cell p = s.cell p := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    rcases x with ⟨q,v⟩
    rw [List.foldl_cons, ih _ (fun v h => avoid v (.tail _ h))]
    exact w.read_other _ _ _ _ (by intro eq; subst q; exact avoid v (.head _))

theorem tallied {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {p : Addr} (hp : isMarkerRegion p.region = Bool.true) (zero : (m.cell p).readAs .nat = some 0) :
    Tallied p f.history f.mem := by
  have go {s ds} (r : Run (launch g) s ds f) (t : Tallied p s.history s.mem) :
      Tallied p f.history f.mem := by
    induction r with
    | nil => exact t
    | @cons old nxt f _ _ st rest ih =>
      have sub : ∀ o ∈ nxt.history, o ∈ f.history := by
        obtain ⟨z,eq⟩ := rest.history_ext
        intro o ho; rw [eq]; exact List.mem_append_left _ ho
      apply ih run
      cases st with
      | @segment a pc seg mem _ code _ _ success =>
        have ne := segment_frame run hp (sub _ (List.mem_append_right _ (.head _)))
        exact t.skip (Segment.frame (code.symm ▸ (sound g).footprints a pc) success ne) rfl
          (fun _ _ he => by cases he)
      | @fire a h tail k final vs _ _ grp =>
        refine tallyGroup hp grp t ?_
        intro y hy
        obtain ⟨o,ho,eq⟩ := List.mem_filterMap.mp hy
        exact cleanTrace run (List.mem_filterMap.mpr ⟨o,sub _ ho,eq⟩)
      | @deliver pre post o b value _ bound =>
        have ho := sub _ (List.mem_append_right _ (.head _))
        have tr : (o.owner,Event.complete o.transfer) ∈ f.trace :=
          List.mem_filterMap.mpr ⟨_,ho,rfl⟩
        rcases source run tr with (⟨r,_,bad⟩ | ⟨_,bad,_⟩) | ⟨r,eq⟩
        · cases bad
        · exact (bad _ rfl).elim
        have packet : o.transfer = Shard.packet r g.size := Event.complete.inj (congrArg Prod.snd eq)
        rw [packet,WholeGrid.packet_completion] at bound
        cases bound
        refine t.skip ?_ (by simp [writer,Occurrence.event?,relEm]) (fun _ _ he => by cases he)
        change (deliverMemory _ _ _ _ _).cell p = _
        simp only [deliverMemory,bumpMem,Shard.finished]
        apply transferFrame
        intro v h
        have hd := List.of_mem_zip h
        have where_ : p ∈ o.transfer.dst := hd.1
        rw [packet,WholeGrid.packet_dst] at where_
        obtain ⟨j,_,rfl⟩ := List.mem_map.mp where_
        simp [isMarkerRegion,Shard.dest] at hp
  exact go run ⟨zero,fun j _ _ he => by simp [Launch.initial] at he⟩

theorem writer_valid {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {p : Addr} (hp : isMarkerRegion p.region = Bool.true)
    {a j} (mem : a ∈ writers p (f.history.take j)) : Producer g p a := by
  obtain ⟨o,ho,eq⟩ := List.mem_filterMap.mp mem
  have ev := (writer_iff ..).mp eq
  have tr : (a,(relEm a p).event) ∈ f.trace :=
    List.mem_filterMap.mpr ⟨o,List.mem_of_mem_take ho,ev⟩
  exact (cleanTrace run tr .update p (.atomic .gpu .release) (.head _) rfl hp).1

theorem writer_hb {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {p : Addr} (hp : isMarkerRegion p.region = Bool.true)
    {a} {b : Agent} {j n} (mem : a ∈ writers p (f.history.take j))
    (rank : p.space = .global b.rankOf)
    (hit : (f.history[j]? >>= Occurrence.event?) = some (b,(acqEm b p n).event)) :
    ∃ i, (f.history[i]? >>= Occurrence.event?) = some (a,(relEm a p).event) ∧
      ∀ q, HB (launch g) f.history q i j := by
  have same := Space.global.inj ((writer_valid run hp mem).rank.symm.trans rank)
  obtain ⟨o,ho,eq⟩ := List.mem_filterMap.mp mem
  obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp ho
  have lt : i < j := by
    have h := (List.getElem?_eq_some_iff.mp hi).choose
    rw [List.length_take] at h; omega
  rw [List.getElem?_take_of_lt lt] at hi
  have atRel : (f.history[i]? >>= Occurrence.event?) = some (a,(relEm a p).event) := by
    rw [hi]; exact (writer_iff ..).mp eq
  refine ⟨i,atRel,fun q => ?_⟩
  have link : SyncEdge (launch g).reach q (a,(relEm a p).event) (b,(acqEm b p n).event) :=
    ⟨.word p,.atomic .gpu .release,.atomic .gpu .acquire,rfl,rfl,
      by simp [Mode.Pairs,MemOrder.releases,MemOrder.acquires,Scope.covers,same]⟩
  exact link.hb_of_readsFrom atRel hit (c:=.word p) (m:=.atomic .gpu .release) rfl
    ⟨lt,fun _ _ _ _ hk => extends_marker run hp (List.mem_of_getElem? hk),by simp [Counter.IsBarrier]⟩

open private native_code from bench.dist.tutorials.T06.Proofs.HostShardStreamSound

private theorem count_writers {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (p a) : (writers p f.history).count a =
      (events a f.history).count (relEm a p).event := by
  have go (h : History) (own : ∀ o ∈ h, ∀ b, o.program? = some b → o.owner = b) :
      (writers p h).count a = (events a h).count (relEm a p).event := by
    induction h with
    | nil => rfl
    | cons o h ih =>
      specialize ih (fun y hy => own y (.tail _ hy))
      cases o with
      | segment | delivered => simpa [writers,writer,Occurrence.event?,events,
          HostBarrier.agentEvents,relEm] using ih
      | issued b em =>
        have eq : em.actor = b := own _ (.head _) _ rfl
        subst b
        by_cases who : em.actor = a
        · by_cases match_ : em.event = (relEm a p).event
          all_goals simpa [writers,writer,Occurrence.event?,events,HostBarrier.agentEvents,
            who,match_,List.count_cons] using ih
        · by_cases match_ : em.event = (relEm em.actor p).event
          all_goals simpa [writers,writer,Occurrence.event?,events,HostBarrier.agentEvents,
            who,match_,List.count_cons] using ih
  exact go _ (ownership run)

private theorem done_only {g a r e} (h : Producer g (k11Done r e) a) :
    ∃ t, a = k11Lane r e t := by
  generalize eq : k11Done r e = p at h
  cases h <;> simp [k11Done,k11Start,k12Start,k12Issued,redDone,WholeGrid.marker] at eq
  rw [Fin.ext eq.1,Fin.ext eq.2]
  exact ⟨_,rfl⟩

private theorem lane_once {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (r e t) : (writers (k11Done r e) f.history).count (k11Lane r e t) ≤ 1 := by
  rw [count_writers run]
  have path_ := script_prefix (participants g r e t).1 (native_code g r e t) run
  apply le_trans (List.Sublist.count_le _ path_.sublist)
  simp only [logOf,FullHost.roleGroups,FullHost.k11BodyGroups]
  split <;> simp [FullHost.k11Send,FullHost.k11Recv,FullHost.k11Arrive,FullHost.k11Wait,relEm,acqEm,
      k11Done,NativeWorld.flag,NativeSite.word]

private theorem all_returned {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (r e) {j} (enough : 128 ≤ (writers (k11Done r e) (f.history.take j)).length)
    (t : Fin 128) : k11Lane r e t ∈ writers (k11Done r e) (f.history.take j) := by
  let xs := writers (k11Done r e) (f.history.take j)
  have part : ∀ a ∈ xs, ∃ t, a = k11Lane r e t :=
    fun _ ha => done_only (writer_valid run rfl ha)
  have nd : xs.Nodup := by
    refine List.nodup_iff_count_eq_one.mpr fun a ha => ?_
    obtain ⟨t,rfl⟩ := part a ha
    have sub : xs.Sublist (writers (k11Done r e) f.history) :=
      (List.take_prefix j f.history).sublist.filterMap _
    have one := (List.Sublist.count_le _ sub).trans (lane_once run r e t)
    have pos := List.count_pos_iff.mpr ha
    omega
  let ys := (List.finRange 128).map (k11Lane r e)
  have sub : xs.toFinset ⊆ ys.toFinset := by
    intro a ha
    obtain ⟨t,rfl⟩ := part a (List.mem_toFinset.mp ha)
    exact List.mem_toFinset.mpr (List.mem_map_of_mem (List.mem_finRange t))
  have allEq : xs.toFinset = ys.toFinset := by
    apply Finset.eq_of_subset_of_card_le sub
    rw [List.toFinset_card_of_nodup nd]
    exact (List.toFinset_card_le ys).trans (by simpa [ys,xs] using enough)
  apply List.mem_toFinset.mp
  rw [show (writers (k11Done r e) (f.history.take j)).toFinset = ys.toFinset from allEq]
  exact List.mem_toFinset.mpr (List.mem_map_of_mem (List.mem_finRange t))

/-- The K11 join counts all 128 CTA lanes. All other private markers have one issuer. -/
def threshold (p : Addr) : Nat := if p.region.name = "T06.k11.done" then 128 else 1

private theorem unique_other {g p a b} (ha : Producer g p a) (hb : Producer g p b)
    (other : p.region.name ≠ "T06.k11.done") : a = b := by
  generalize eq : p = q at hb
  cases ha <;> cases hb <;>
    simp [k11Start,k11Done,k12Start,k12Issued,redDone,WholeGrid.marker] at eq other
  all_goals first | rw [Fin.ext eq] | rw [Fin.ext eq.1]

/-- On every reachable prefix, any successful local stream wait has an earlier
release from *each* required producer, ordered for every payload cell. -/
theorem handoff {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {p a} (prod : Producer g p a)
    {b : Agent} (rank : p.space = .global b.rankOf)
    {j} (hit : (f.history[j]? >>= Occurrence.event?) =
      some (b,(acqEm b p (threshold p)).event)) :
    ∃ i, (f.history[i]? >>= Occurrence.event?) = some (a,(relEm a p).event) ∧
      ∀ q, HB (launch g) f.history q i j := by
  apply writer_hb run prod.marker _ rank hit
  have enough := (tallied run prod.marker (prod.zero x ambient)).passed _ _ _ hit
  by_cases done : p.region.name = "T06.k11.done"
  · cases prod <;> simp [k11Start,k11Done,k12Start,k12Issued,redDone,WholeGrid.marker] at done
    exact all_returned run _ _ enough _
  · unfold threshold at enough
    rw [if_neg done] at enough
    obtain ⟨b,hb⟩ := List.exists_mem_of_ne_nil _ (List.ne_nil_of_length_pos enough)
    rw [unique_other prod (writer_valid run prod.marker hb) done]
    exact hb

/-- A K11 lane reaches its wait before its scatter producer, then actually
fires. The scatter release and the lane acquire occur at history slots 2 and 3. -/
def Interleaved (g : Shape) (x : WholeGrid.GlobalWords g.rows g.cols) (ambient : DistState)
    (r : Fin 4) (t : Fin 128) : Prop :=
  let a := main g r
  let b := k11Lane r 0 t
  let p := k11Start r 0
  ∃ f, Run (launch g) ((launch g).initial (boot g x ambient))
        [.agent b,.agent a,.agent a,.agent b] f ∧
      (f.history[2]? >>= Occurrence.event?) = some (a,(relEm a p).event) ∧
      (f.history[3]? >>= Occurrence.event?) = some (b,(acqEm b p 1).event) ∧
      ∀ q, HB (launch g) f.history q 2 3

theorem interleaved (g : Shape) (x : WholeGrid.GlobalWords g.rows g.cols) (ambient : DistState)
    (r : Fin 4) (t : Fin 128) : Interleaved g x ambient r t := by
  let s := (launch g).initial (boot g x ambient)
  unfold Interleaved
  intro a b p
  let rel := relEm a p
  let acq := acqEm b p 1
  have diff : a ≠ b := by intro bad; unfold a b at bad; cases bad
  let wait : Config Nat := {s with
    history := [.segment b ∅ ∅]
    pc := Function.update s.pc b (some (.waiting acq [] (fun _ => 1)))}
  have step1 : step (launch g) s (.agent b) wait := by
    have ready : s.pc b = some (.ready 0) := by simp [s,Launch.initial,b,(participants g r 0 t).1]
    have code : ((launch g).program b).segment 0 = WholeGrid.idle b := by
      rw [native_code]; rfl
    have next : ((launch g).program b).next 0 s.mem = .emitGroup acq [] (fun _ => 1) := by
      rw [native_code]; rfl
    have st := step.segment (l:=launch g) ready code.symm rfl (by simp [WholeGrid.idle]) rfl
    rw [next] at st; exact st
  let mem : DistState := {s.mem with
    cell := fun q => if q ∈ scatterSet g r 0 then (copied g.size 0 s.mem).cell q else s.mem.cell q}
  let cut : Config Nat := {wait with
    mem := mem
    history := wait.history ++ [.segment a (inputSet g r 0) (scatterSet g r 0)]
    pc := Function.update wait.pc a (some (.waiting rel [] (fun _ => 1)))}
  have step2 : step (launch g) wait (.agent a) cut := by
    have ready : wait.pc a = some (.ready 0) := by
      simp only [wait,Function.update_of_ne diff]
      simp [s,Launch.initial,a,(hosts g r).1]
    have code : ((launch g).program a).segment 0 = scatterSeg g r 0 := by
      rw [(hosts g r).2.1]; rfl
    have next : ((launch g).program a).next 0 wait.mem = .emitGroup rel [] (fun _ => 1) := by
      rw [(hosts g r).2.1]; rfl
    have access : ∀ q, q ∈ (scatterSeg g r 0).reads wait.mem ∪ (scatterSeg g r 0).writes wait.mem →
        AccessibleAt (launch g).symm a q ∧ ¬ InFlight wait.trace q := by
      intro q h
      refine ⟨?_,by simp [InFlight,Transfer.pending,wait,Machine.trace,Occurrence.event?]⟩
      rcases h with ⟨i,_,rfl⟩ | ⟨i,_,rfl⟩ <;> exact ⟨trivial,Or.inr rfl⟩
    have st := step.segment (l:=launch g) (mem:=mem) ready code.symm rfl access rfl
    rw [next] at st; exact st
  let issued : Config Nat := {cut with
    mem := g.w.put mem p (.of .nat (1 : Nat))
    history := cut.history ++ [.issued a rel]
    pc := Function.update cut.pc a (some (.ready 1))}
  have step3 : step (launch g) cut (.agent a) issued := by
    have zero : (mem.cell p).readAs .nat = some 0 := by
      have no : p ∉ scatterSet g r 0 := by rintro ⟨i,_,bad⟩; simp [scatter,p,k11Start] at bad
      simpa only [mem,if_neg no] using (Producer.start (g:=g) r 0).zero x ambient
    have ready : cut.pc a = some (.waiting rel [] (fun _ => 1)) := by simp [cut]
    have fire : Fire (launch g) cut.toMachine rel issued.mem cut.pending (some (.of .nat (0:Nat))) :=
      Fire.bump _ _ _ (fun _ => zero)
    have grp : FireGroup (launch g) a cut.toMachine [rel] issued.toMachine [some (.of .nat (0:Nat))] := by
      refine .cons ?_ ?_ ?_ fire (.nil _)
      · intro k q md h
        simp [rel,relEm,Event.accesses,Bump.accesses] at h
        obtain ⟨_,rfl,_⟩ := h
        exact ⟨trivial,Or.inr rfl⟩
      · intro k q md _
        simp [InFlight,Transfer.pending,cut,wait,Machine.trace,Occurrence.event?]
      · simp [PendingFence,cut,wait,s,Launch.initial]
    exact .fire ready (fun em h => by cases List.mem_singleton.mp h; exact VeriTile.Tests.FetchAddObservation.own _) grp
  let done : Config Nat := {issued with
    history := issued.history ++ [.issued b acq]
    pc := Function.update issued.pc b (some (.ready 1))}
  have step4 : step (launch g) issued (.agent b) done := by
    have ready : issued.pc b = some (.waiting acq [] (fun _ => 1)) := by
      simp only [issued,cut,wait,Function.update_of_ne diff.symm,Function.update_self]
    have one : (issued.mem.cell p).readAs .nat = some 1 := by
      simp only [issued,g.w.read_same]; rfl
    have fire : Fire (launch g) issued.toMachine acq issued.mem issued.pending (some (.of .nat (1:Nat))) :=
      Fire.wait _ _ _ _ _ _ one (le_refl _)
    have grp : FireGroup (launch g) b issued.toMachine [acq] done.toMachine [some (.of .nat (1:Nat))] := by
      refine .cons ?_ ?_ ?_ fire (.nil _)
      · intro k q md h
        simp [acq,acqEm,Event.accesses] at h
        obtain ⟨_,rfl,_⟩ := h
        exact ⟨trivial,Or.inr rfl⟩
      · intro k q md _
        simp [InFlight,Transfer.pending,issued,cut,wait,Machine.trace,Occurrence.event?,rel,relEm]
      · simp [PendingFence,issued,cut,wait,s,Launch.initial]
    exact .fire ready (fun em h => by cases List.mem_singleton.mp h; exact VeriTile.Tests.FetchAddObservation.own _) grp
  have run : Run (launch g) s [.agent b,.agent a,.agent a,.agent b] done :=
    .cons step1 (.cons step2 (.cons step3 (.cons step4 (.nil _))))
  refine ⟨done,run,rfl,rfl,?_⟩
  obtain ⟨i,hit,hb⟩ := handoff run (.start r 0) (b:=b) rfl (j:=3) rfl
  have lt := (hb p).lt
  interval_cases i
  · cases hit
  · cases hit
  · exact hb

end

#axiomsClean writer_iff
#print_trust_assumptions writer_iff
#axiomsClean tallied
#print_trust_assumptions tallied
#axiomsClean writer_valid
#print_trust_assumptions writer_valid
#axiomsClean writer_hb
#print_trust_assumptions writer_hb
#axiomsClean handoff
#print_trust_assumptions handoff
#axiomsClean interleaved
#print_trust_assumptions interleaved
end VeriTile.Bench.T06.HostShard.Stream
