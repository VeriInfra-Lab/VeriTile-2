import bench.dist.tutorials.T06.Proofs.HostShardReady

/-! #1612. Conflict classification and all-prefix race freedom of the
ordered host launch. Work at actual history indices, including a segment
whose following release has not yet fired. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm isMarkerRegion)
open WholeGrid (numReaders GlobalWords)
open ShardReaders (peer output)
open LocalReduction (node rankAt)
open private native_code from bench.dist.tutorials.T06.Proofs.HostShardStreamSound
open private path_mem find_event hb_path no_fake from bench.dist.tutorials.T06.Proofs.HostShardDelivery
open private transferBalanced run_transferBalanced from bench.dist.tutorials.T06.Proofs.WholeGrid
open Classical
namespace Race

private def Atomic (a : Agent) (p : Addr) (m : Mode) : Prop :=
  (isMarkerRegion p.region = Bool.true ∧ p.space = .global a.rankOf ∧ ∃ o, m = .atomic .gpu o) ∨
  (p.region.name = "flag" ∧ ∃ o, m = .atomic .sys o)

private theorem Atomic.safe {a b p m n} (h : Atomic a p m) (k : Atomic b p n) :
    Mode.AtomicFor a b m n := by
  rcases h with ⟨hm,ap,o,rfl⟩|⟨fl,o,rfl⟩ <;> rcases k with ⟨hn,bp,q,rfl⟩|⟨gl,q,rfl⟩
  · have eq := Space.global.inj (ap.symm.trans bp)
    exact ⟨eq,eq⟩
  · simp [isMarkerRegion,gl] at hm
  · simp [isMarkerRegion,fl] at hn
  · exact ⟨trivial,trivial⟩

private theorem Atomic.notData {a p m} (h : Atomic a p m) : ¬ dataCell p := by
  intro hp
  rcases h with ⟨hm,_⟩|⟨fl,_⟩
  · exact Bool.noConfusion (hp.1.symm.trans hm)
  · exact hp.2 fl

private def Ordinary (a : Agent) (ev : Event) :=
  ∀ k p m, (k,p,m) ∈ ev.accesses → (∀ t, ev ≠ .initiate t) → Atomic a p m

private theorem acq (a : Agent) (p : Addr) (n : Nat) (marker : isMarkerRegion p.region = Bool.true)
    (rank : p.space = .global a.rankOf) : Ordinary a (acqEm a p n).event := by
  intro k q m h _
  simp [acqEm,Event.accesses] at h
  obtain ⟨_,rfl,rfl⟩ := h
  exact Or.inl ⟨marker,rank,_,rfl⟩

private theorem rel (a : Agent) (p : Addr) (marker : isMarkerRegion p.region = Bool.true)
    (rank : p.space = .global a.rankOf) : Ordinary a (relEm a p).event := by
  intro k q m h _
  simp [relEm,Event.accesses,Bump.accesses] at h
  obtain ⟨_,rfl,rfl⟩ := h
  exact Or.inl ⟨marker,rank,_,rfl⟩

private theorem native {r e u} {pc : Nat} {h t} {x : Emission}
    (get_ : (FullHost.roleGroups (.k11 r e u))[pc]? = some (h,t))
    (mem : x ∈ h :: t) : Ordinary x.actor x.event := by
  cases FullHost.roleGroups_emKind get_ mem with
  | markerRel p _ hp ha marker he =>
    subst he; exact rel _ _ marker (hp.trans (congrArg Space.global ha.symm))
  | markerAcq p _ _ hp ha marker he =>
    subst he; exact acq _ _ _ marker (hp.trans (congrArg Space.global ha.symm))
  | k11SendSet _ _ _ _ _ he | k11RecvSet _ _ _ _ _ he =>
    subst he
    intro k p m acc _
    change (k,p,m) ∈ (Event.bump _).accesses at acc
    simp [Event.accesses,Bump.accesses] at acc
    obtain ⟨_,rfl,rfl⟩ := acc
    exact Or.inr ⟨rfl,_,rfl⟩
  | k11SendWait _ _ _ _ _ he | k11RecvWait _ _ _ _ _ he =>
    subst he
    intro k p m acc _
    change (k,p,m) ∈ (Event.wait _ _ _ _).accesses at acc
    simp [Event.accesses] at acc
    obtain ⟨_,rfl,rfl⟩ := acc
    exact Or.inr ⟨rfl,_,rfl⟩
  | phaseWait _ _ _ _ he | waitDel _ _ _ he | worldWait _ _ he =>
    subst he; intro k p m acc
    change (k,p,m) ∈ (Event.wait _ _ _ _).accesses at acc
    simp [Event.accesses] at acc
  | phaseArrive _ _ _ _ he | worldArrive _ _ he =>
    subst he; intro k p m acc
    change (k,p,m) ∈ (Event.bump _).accesses at acc
    simp [Event.accesses,Bump.accesses] at acc
  | fenceGpu _ _ he => subst he; intro k p m acc; cases acc
  | k12Init _ _ he => subst he; intro k p m _ ne; exact (ne _ rfl).elim

private theorem ordinary {g : Shape} {x}
    (issue : (launch g).EmitsWithin (fun _ _ => True) x) : Ordinary x.actor x.event := by
  obtain ⟨a,pc,s,h,t,k,_,eq,mem⟩ := issue
  have actor := ((duties g a pc s h t k eq).2 x mem).1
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
      exact native val mem
  | reader q i pos lt =>
    rw [(reader g q i pos lt).2] at eq
    simp only [Shape.suffix,WholeGrid.launch,WholeGrid.script_reader_pos _ _ _ q pos lt] at eq
    cases pc with
    | zero => cases eq; cases List.mem_singleton.mp mem; exact acq _ (WholeGrid.marker q) 1 rfl rfl
    | succ j => simp at eq
  | mainActor q =>
    rw [(hosts g q).2.1] at eq
    have hx := path_mem eq mem
    simp [logOf] at hx
    rcases hx with h|h|h|h <;> rw [actor,h] <;>
      first | exact acq _ _ _ rfl rfl | exact rel _ _ rfl rfl
  | red q =>
    rw [(hosts g q).2.2.2] at eq
    have hx := path_mem eq mem
    simp [logOf] at hx
    rcases hx with h|h|h|h|h <;> rw [actor,h] <;>
      first | exact acq _ _ _ rfl rfl | exact rel _ _ rfl rfl
  | sender q =>
    rw [(issuer g q).2] at eq
    have hx := path_mem eq mem
    split at hx <;> simp [logOf] at hx
    · rcases hx with h|h|h|h <;> rw [actor,h]
      · exact acq _ _ _ rfl rfl
      · intro k p m _ ne; exact (ne _ rfl).elim
      · exact rel _ _ rfl rfl
      · exact acq _ (WholeGrid.marker q) 1 rfl rfl
    · rcases hx with h|h|h <;> rw [actor,h]
      · exact acq _ _ _ rfl rfl
      · intro k p m _ ne; exact (ne _ rfl).elim
      · exact rel _ _ rfl rfl
  | proxy q =>
    rw [(proxy g q).2] at eq
    have hx := path_mem eq mem
    simp [logOf,barrier,WholeGrid.script_proxy,WorldBarrier.ranks] at hx
    rcases hx with h|h|h|h|h|h|h|h <;> rw [actor,h]
    · exact acq _ _ _ rfl rfl
    all_goals first
      | exact rel _ (WholeGrid.marker q) rfl rfl
      | intro k p m acc; simp [WorldBarrier.arrive,WorldBarrier.waitAll,WorldBarrier.waitFor,
          Event.accesses,Bump.accesses] at acc

private def Position (h : History) (i : Nat) (a : Agent) :=
  ∃ o, h[i]? = some o ∧ o.program? = some a

private theorem Position.po {g : Shape} {h i a j}
    (x : Position h i a) (y : Position h j a) (lt : i < j) (p : Addr) :
    HB (launch g) h p i j := by
  obtain ⟨u,hu,pu⟩ := x
  obtain ⟨v,hv,pv⟩ := y
  exact .single ⟨_,_,hu,hv,lt,.inl ⟨a,pu,pv⟩⟩

private theorem event_pos {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {i : Nat} {a e} (hit : (f.history[i]? >>= Occurrence.event?) = some (a,e))
    (ne : ∀ t, e ≠ .complete t) :
    ∃ x : Emission, f.history[i]? = some (.issued a x) ∧ x.event = e := by
  obtain ⟨o,ho,ev⟩ := Option.bind_eq_some_iff.mp hit
  cases o with
  | segment => cases ev
  | delivered => cases ev; exact (ne _ rfl).elim
  | issued b x =>
    have who : x.actor = b := ownership run _ (List.mem_of_getElem? ho) _ rfl
    obtain ⟨ha,eq⟩ := Prod.mk.inj (Option.some.inj ev)
    exact ⟨x,by rw [←ha,who]; exact ho,eq⟩

private def StoreStep (h : History) (i : Nat) (a : Agent) (p : Addr) :=
  (∃ rd wr, h[i]? = some (.segment a rd wr)) ∧
    (relEm a p).event ∉ events a (h.take i)

private theorem StoreStep.before {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {i a addr j} (st : StoreStep f.history i a addr)
    (hit : atEm f.history j (relEm a addr)) (p : Addr) : HB (launch g) f.history p i j := by
  obtain ⟨⟨rd,wr,hx⟩,off⟩ := st
  obtain ⟨x,hy,ev⟩ := event_pos run (a:=a) (i:=j) (e:=(relEm a addr).event) hit (fun _ h => by cases h)
  refine Relation.TransGen.single ⟨_,_,hx,hy,?_,.inl ⟨a,rfl,rfl⟩⟩
  rcases lt_trichotomy i j with lt|rfl|gt
  · exact lt
  · rw [hx] at hy; cases hy
  · apply False.elim; apply off
    exact List.mem_filterMap.mpr ⟨.issued a x,
      List.mem_of_getElem? (by rw [List.getElem?_take_of_lt gt,hy]),by simp [ev]⟩

private def Logged (g : Shape) (m : DistState) (h : History) :=
  ∀ i a rd wr, h[i]? = some (.segment a rd wr) →
    ∃ cs s pc, Run (launch g) ((launch g).initial m) cs s ∧
      s.pc a = some (.ready pc) ∧ h.take i = s.history ∧
      rd = (((launch g).program a).segment pc).reads s.mem ∧
      wr = (((launch g).program a).segment pc).writes s.mem

private theorem logged {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f) :
    Logged g m f.history := by
  have go {s z ds ps} (seen : Run (launch g) ((launch g).initial m) ps s)
      (r : Run (launch g) s ds z) (inv : Logged g m s.history) : Logged g m z.history := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      have pre := appendRuns' seen (.cons st (.nil _))
      apply ih pre
      have prev {tail : History} {i a rd wr}
          (hi : i < old.history.length)
          (h : (old.history ++ tail)[i]? = some (.segment a rd wr)) :
          ∃ cs s pc, Run (launch g) ((launch g).initial m) cs s ∧
            s.pc a = some (.ready pc) ∧ (old.history ++ tail).take i = s.history ∧
            rd = (((launch g).program a).segment pc).reads s.mem ∧
            wr = (((launch g).program a).segment pc).writes s.mem := by
        rw [List.getElem?_append_left hi] at h
        rw [List.take_append_of_le_length hi.le]
        exact inv _ _ _ _ h
      intro i a rd wr h
      cases st with
      | @segment b pc seg mem at_ code =>
        change (old.history ++ [_])[i]? = _ at h
        by_cases hi : i < old.history.length
        · exact prev hi h
        have eq : i = old.history.length := by
          have lt := (List.getElem?_eq_some_iff.mp h).choose
          simp only [List.length_append,List.length_cons,List.length_nil] at lt
          omega
        subst i
        rw [List.getElem?_append_right (le_refl _),Nat.sub_self] at h
        cases h
        refine ⟨_,old,pc,seen,at_,?_,by rw [code],by rw [code]⟩
        exact (List.take_append_of_le_length (le_refl _)).trans List.take_length
      | @fire b head tail k fin vs _ _ grp =>
        change fin.history[i]? = _ at h
        change ∃ cs s pc, Run _ _ cs s ∧ _ ∧ fin.history.take i = _ ∧ _
        rw [Shape.fireHistory grp] at h ⊢
        by_cases hi : i < old.history.length
        · exact prev hi h
        rw [List.getElem?_append_right (le_of_not_gt hi)] at h
        obtain ⟨_,_,bad⟩ := List.mem_map.mp (List.mem_of_getElem? h)
        cases bad
      | deliver =>
        change (old.history ++ [_])[i]? = _ at h
        by_cases hi : i < old.history.length
        · exact prev hi h
        rw [List.getElem?_append_right (le_of_not_gt hi)] at h
        cases List.mem_singleton.mp (List.mem_of_getElem? h)
  exact go (.nil _) run (by simp [Logged,Launch.initial])

private def PutAt (g : Shape) (h : History) (i : Nat) (r : Fin 4) :=
  (h[i]? >>= Occurrence.event?) = some (Shard.sender r,.complete (Shard.packet r g.size))

private theorem put_unique {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {r i j} (one : PutAt g f.history i r) (two : PutAt g f.history j r) : i = j := by
  let t := Shard.packet r g.size
  have bal := run_transferBalanced run t (by simp [transferBalanced,Launch.initial,Machine.trace])
  have once := initiated_once run r
  unfold transferBalanced at bal
  unfold initiations at once
  let prop := fun y : Agent × Event => decide (y.2 = .complete t)
  have le : (f.history.filterMap Occurrence.event?).countP prop ≤ 1 := by
    change f.trace.countP (fun y => y.2 = .complete t) ≤ 1
    change f.trace.countP (fun y => y.2 = .initiate t) ≤ 1 at once
    omega
  obtain ⟨n,hi⟩ := completion_occurs run one
  obtain ⟨n',hj⟩ := completion_occurs run two
  have uniq (h : History) (count : (h.filterMap Occurrence.event?).countP prop ≤ 1)
      {u v : Nat} (hu : h[u]? = some (.delivered (Shard.sender r) t n))
      (hv : h[v]? = some (.delivered (Shard.sender r) t n')) : u = v := by
    induction h generalizing u v with
    | nil => simp at hu
    | cons x xs ih =>
      have pos {k : Nat} {z} (hit : xs[k]? = some (.delivered (Shard.sender r) t z)) :
          0 < (xs.filterMap Occurrence.event?).countP prop :=
        List.countP_pos_iff.mpr ⟨_,List.mem_filterMap.mpr ⟨_,List.mem_of_getElem? hit,rfl⟩,by
          simp [prop]⟩
      cases u <;> cases v <;> simp only [List.getElem?_cons_zero,List.getElem?_cons_succ,
        Option.some.injEq] at hu hv
      · rfl
      · subst x; have := pos hv
        change ((Shard.sender r,.complete t) :: xs.filterMap Occurrence.event?).countP prop ≤ 1 at count
        rw [List.countP_cons] at count
        have hit : prop (Shard.sender r, .complete t) = Bool.true := by simp [prop]
        simp only [hit,if_true] at count; omega
      · subst x; have := pos hu
        change ((Shard.sender r,.complete t) :: xs.filterMap Occurrence.event?).countP prop ≤ 1 at count
        rw [List.countP_cons] at count
        have hit : prop (Shard.sender r, .complete t) = Bool.true := by simp [prop]
        simp only [hit,if_true] at count; omega
      · apply congrArg Nat.succ
        refine ih ?_ hu hv
        simp only [List.filterMap_cons] at count
        split at count
        · exact count
        · rw [List.countP_cons] at count; omega
  exact uniq _ le hi hj

private inductive Writer (g : Shape) (h : History) (i : Nat) (p : Addr) : Prop where
  | scat (e : Fin 2) (u : Contribution g.size) (hp : p = scatter e u)
      (at_ : StoreStep h i (main g (pull e u).1) (k11Start (pull e u).1 e))
  | sum (e : Fin 2) (r : Fin 4) (j : Fin g.size) (hp : p = result e (r,j))
      (at_ : StoreStep h i (reduce g r) (published r e))
  | home (r : Fin 4) (j : Fin g.size) (hp : p = own (r,j))
      (at_ : StoreStep h i (reduce g r) (redDone r))
  | remote (r : Fin 4) (j : Fin g.size) (hp : p = Shard.dest r g.size j)
      (at_ : PutAt g h i r)
  | out (r : Fin 4) (pid : Nat) (hp : p ∈ ShardReaders.writes g.tma r g.rows g.cols pid)
      (at_ : Position h i (ShardReaders.actor r pid))

private theorem StoreStep.pos {h i a p} (st : StoreStep h i a p) : Position h i a := by
  obtain ⟨rd,wr,hs⟩ := st.1
  exact ⟨_,hs,rfl⟩

private theorem separate {n} {r q : Fin 4} {j k : Fin n} :
    own (r,j) ≠ Shard.dest q n k := by
  intro same
  have rank := congrArg Addr.space same
  rw [WholeGrid.dest_space] at rank
  have eq : r = peer q := Fin.ext (Space.global.inj rank)
  subst r
  exact WholeGrid.separate_own_dest (peer q) n j k (by rw [WholeGrid.peer_peer]; exact same)

private theorem output_region {g : Shape} {r pid p}
    (hp : p ∈ ShardReaders.writes g.tma r g.rows g.cols pid) :
    p.region.name = "output" := by obtain ⟨_,_,rfl⟩ := hp; rfl

private theorem Writer.ordered {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {i j p} (lt : i < j) (left : Writer g f.history i p) (right : Writer g f.history j p) :
    HB (launch g) f.history p i j := by
  cases left with
  | scat e u hp st =>
    subst p
    cases right with
    | scat e' v eq st' =>
      obtain ⟨rfl,rfl⟩ := scatter_inj _ eq
      exact st.pos.po st'.pos lt _
    | out _ _ hw _ => have bad := output_region (g:=g) hw; simp [scatter] at bad
    | _ => rename_i hbad _; simp [scatter,result,own,ShardReaders.slot,Shard.dest] at hbad
  | sum e r k hp st =>
    subst p
    cases right with
    | sum e' q l eq st' =>
      obtain ⟨rk,rfl⟩ := result_inj _ eq
      cases rk
      exact st.pos.po st'.pos lt _
    | out _ _ hw _ => have bad := output_region (g:=g) hw; simp [result] at bad
    | _ => rename_i hbad _; simp [scatter,result,own,ShardReaders.slot,Shard.dest] at hbad
  | home r k hp st =>
    subst p
    cases right with
    | home q l eq st' =>
      cases own_inj _ eq
      exact st.pos.po st'.pos lt _
    | remote _ _ eq _ => exact (separate eq).elim
    | out _ _ hw _ => have bad := output_region (g:=g) hw; simp [own,ShardReaders.slot] at bad
    | _ => rename_i hbad _; simp [scatter,result,own,ShardReaders.slot] at hbad
  | remote r k hp st =>
    subst p
    cases right with
    | remote q l eq st' =>
      have same : r = q := by
        by_contra h
        exact WholeGrid.dest_disjoint (size:=g.size) (i:=k) (j:=l) h eq
      subst q
      exact (lt.ne (put_unique run st st')).elim
    | home _ _ eq _ => exact (separate eq.symm).elim
    | out _ _ hw _ => have bad := output_region (g:=g) hw; simp [Shard.dest] at bad
    | _ => rename_i hbad _; simp [scatter,result,Shard.dest] at hbad
  | out r pid hw st =>
    cases right with
    | out q z hw' st' =>
      obtain ⟨rfl,rfl⟩ := WholeGrid.reader_writes_disjoint _ _ _ hw hw'
      exact st.po st' lt _
    | _ => rename_i hbad _; obtain ⟨_,_,rfl⟩ := hw; simp [scatter,result,own,ShardReaders.slot,Shard.dest,output] at hbad

private def OrderedRead (g : Shape) (h : History) (j : Nat) (p : Addr) :=
  ∀ i, Writer g h i p → HB (launch g) h p i j

private def Classified (g : Shape) (h : History) (i : Nat) (a : Agent) (p : Addr)
    (k : AccessKind) (m : Mode) : Prop :=
  Atomic a p m ∨ dataCell p ∧
    (if k.writes then Writer g h i p else OrderedRead g h i p)

private theorem Classified.order {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {i j a b p k l u v} (lt : i < j)
    (left : Classified g f.history i a p k u) (right : Classified g f.history j b p l v)
    (wr : k.writes = Bool.true ∨ l.writes = Bool.true)
    (na : ¬ Mode.AtomicFor a b u v) : HB (launch g) f.history p i j := by
  rcases left with hc|⟨hd,hl⟩ <;> rcases right with hc'|⟨hd',hr⟩
  · exact (na (hc.safe hc')).elim
  · exact (hc.notData hd').elim
  · exact (hc'.notData hd).elim
  split at hl <;> split at hr
  · exact Writer.ordered run lt hl hr
  · exact hr _ hl
  · exact (lt.asymm (hl _ hr).lt).elim
  · tauto

private theorem sum_read {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (j : Fin g.size) {k : Nat}
    (issued : (f.history[k]? >>= Occurrence.event?) =
      some (Shard.sender r,.initiate (Shard.packet r g.size))) :
    OrderedRead g f.history k (result 0 (r,j)) := by
  let a := Shard.sender r
  let before := [(acqEm a (k12Start r) 1).event]
  let after := [(relEm a (k12Issued r)).event] ++
    if 0 < numReaders g.tma g.rows g.cols then [(WholeGrid.acquire g.tma g.rows g.cols r 0).event] else []
  have log_ : events a f.history <+: before ++ .initiate (Shard.packet r g.size) :: after := by
    have script := script_prefix (issuer g r).1 (issuer g r).2 run
    by_cases h : 0 < numReaders g.tma g.rows g.cols <;>
      simpa [a,logOf,h,before,after] using script
  have prior := earlier_log run log_ (by simp [before,acqEm]) (fun _ h => by cases h) issued
  obtain ⟨b,bk,opened⟩ := find_event run (prior.subset (.head _))
  obtain ⟨c,hit,hb⟩ := handoff run (.reduced r) (b:=a) rfl (j:=b) opened
  intro i wr
  cases wr with
  | sum e q l eq st =>
    obtain ⟨rk,rfl⟩ := result_inj _ eq
    cases rk
    exact HB.trans (st.before run hit _) (HB.trans (hb _)
      (hb_path run opened issued (fun _ h => by cases h) (fun _ h => by cases h) bk _))
  | out _ _ hw _ => have bad := output_region (g:=g) hw; simp [result] at bad
  | _ => rename_i hbad _; simp [scatter,result,own,ShardReaders.slot,Shard.dest] at hbad

private theorem scatter_read {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (e : Fin 2) (u : Contribution g.size) {j : Nat} (pos : Position f.history j (reduce g u.1))
    (wait : (acqEm (reduce g u.1) (k11Done u.1 e) 128).event ∈
      events (reduce g u.1) (f.history.take j)) : OrderedRead g f.history j (scatter e u) := by
  obtain ⟨k,kj,ev⟩ := find_event run wait
  obtain ⟨n,rel_,hb⟩ := cross_rank run u.1 e u.2.1 (j:=k) ev
  obtain ⟨y,hy,_⟩ := event_pos run ev (fun _ h => by cases h)
  have wp : Position f.history k (reduce g u.1) := ⟨_,hy,rfl⟩
  intro i wr
  cases wr with
  | scat e' v eq st =>
    obtain ⟨rfl,rfl⟩ := scatter_inj _ eq
    exact HB.trans (st.before run rel_ _) (HB.trans (hb _) (wp.po pos kj _))
  | out _ _ hw _ => have bad := output_region (g:=g) hw; simp [scatter] at bad
  | _ => rename_i hbad _; simp [scatter,result,own,ShardReaders.slot,Shard.dest] at hbad

private theorem final_read {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (pid : Nat) {j : Nat} (pos : Position f.history j (ShardReaders.actor r pid))
    (wait : (WholeGrid.book g.tma g.rows g.cols r).acquire ∈
      events (ShardReaders.actor r pid) (f.history.take j))
    {p} (hp : p ∈ ShardReaders.reads r g.size) : OrderedRead g f.history j p := by
  obtain ⟨k,kj,ev⟩ := find_event run wait
  obtain ⟨y,hy,_⟩ := event_pos run ev (fun _ h => by cases h)
  have wp : Position f.history k (ShardReaders.actor r pid) := ⟨_,hy,rfl⟩
  intro z wr
  cases wr with
  | scat _ _ eq _ => rw [eq] at hp; exact False.elim <| (by decide : ("scatter" : RegionName) ≠ "p2p") hp.2.1
  | sum _ _ _ eq _ => rw [eq] at hp; exact False.elim <| (by decide : ("rs_per_node" : RegionName) ≠ "p2p") hp.2.1
  | out _ _ hw _ =>
    obtain ⟨_,_,rfl⟩ := hw
    exact False.elim <| (by decide : ("output" : RegionName) ≠ "p2p") hp.2.1
  | remote q idx eq put =>
    obtain ⟨i,del,hb⟩ := delivery_acquire run r q pid ev
    have same : z = i := put_unique run put del
    subst z
    exact HB.trans (hb p hp.1) (wp.po pos kj p)
  | home q idx eq st =>
    have same : q = r := Fin.ext (Space.global.inj (congrArg Addr.space eq.symm |>.trans hp.1))
    subst q
    obtain ⟨u,atRel,mark⟩ := handoff run (.released r) (b:=ShardReaders.actor r pid) rfl (j:=k) ev
    let pre := [(acqEm (barrier g r) (redDone r) 1).event,
        WorldBarrier.waitFor 0,WorldBarrier.waitFor 1,WorldBarrier.waitFor 2,WorldBarrier.waitFor 3,
        WorldBarrier.arrive,WorldBarrier.waitAll]
    have log_ : events (barrier g r) f.history <+:
        pre ++ (relEm (barrier g r) (WholeGrid.marker r)).event :: [] := by
      have prefix_ := script_prefix (proxy g r).1 (proxy g r).2 run
      simpa [logOf,barrier,WholeGrid.script_proxy,WorldBarrier.ranks,pre,relEm,
        WholeGrid.book,CurrentStreamOrder.Bookkeeping.release] using prefix_
    have unique : (relEm (barrier g r) (WholeGrid.marker r)).event ∉ pre := by
      simp [pre,relEm,acqEm,WorldBarrier.waitFor,WorldBarrier.arrive,WorldBarrier.waitAll]
    have prev := earlier_log run log_ unique (fun _ h => by cases h) atRel
    obtain ⟨i,iu,early⟩ := find_event run (prev.subset (.head _))
    obtain ⟨m,hit,localHb⟩ := handoff run (.copied r) (b:=barrier g r) rfl (j:=i) early
    have via := hb_path run early atRel (fun _ h => by cases h) (fun _ h => by cases h) iu p
    exact HB.trans (st.before run hit p)
      (HB.trans (localHb p) (HB.trans via (HB.trans (mark p) (wp.po pos kj p))))

private theorem issued {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {j : Nat} {a ev p k m} (at_ : f.history[j]? = some (Occurrence.issued a ev))
    (acc : (k,p,m) ∈ ev.event.accesses) :
    Classified g f.history j ev.actor p k m := by
  have mem := List.mem_of_getElem? at_
  have tr : (ev.actor,ev.event) ∈ f.trace := List.mem_filterMap.mpr ⟨_,mem,rfl⟩
  rcases source run tr with (⟨r,who,eq⟩|⟨off,_⟩)|⟨q,eq⟩
  · change ev.actor = _ at who
    change ev.event = _ at eq
    rw [eq] at acc
    obtain ⟨rfl,rfl,jj,rfl⟩ := (WholeGrid.initiate_accesses_iff ..).mp acc
    rw [src_eq]
    exact Or.inr ⟨⟨rfl,by simp [result]⟩,sum_read run r jj (k:=j) (by
      rw [at_]; simp [Occurrence.event?,who,eq])⟩
  · have cls : (launch g).Closed (fun _ _ => True) := ⟨by simp,by simp⟩
    left
    rcases Run.sources_within cls run _ tr with ⟨y,hy,eq⟩ | ⟨_,t,_,_,eq⟩
    · have h : Ordinary ev.actor ev.event := by
        rw [(Prod.mk.inj eq).1,(Prod.mk.inj eq).2]; exact ordinary hy
      exact h k p m acc off
    · exact (no_fake run mem (Prod.mk.inj eq).2).elim
  · exact (no_fake run mem (Prod.mk.inj eq).2).elim

private theorem delivered {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {j : Nat} {a t s p k u} (at_ : f.history[j]? = some (Occurrence.delivered a t s))
    (acc : (k,p,u) ∈ (Event.complete t).accesses) :
    Classified g f.history j a p k u := by
  have mem := List.mem_of_getElem? at_
  have tr : (a,Event.complete t) ∈ f.trace := List.mem_filterMap.mpr ⟨_,mem,rfl⟩
  rcases source run tr with (⟨_,_,bad⟩|⟨_,off,_⟩)|⟨r,eq⟩
  · cases bad
  · exact (off _ rfl).elim
  · cases eq
    obtain ⟨rfl,rfl,idx,rfl⟩ := (WholeGrid.complete_accesses_iff ..).mp acc
    exact Or.inr ⟨⟨rfl,by simp [Shard.dest]⟩,Writer.remote r idx rfl (by
      unfold PutAt; rw [at_]; rfl)⟩

private theorem reader_waited {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (r : Fin 4) (pid : Nat) (lt : pid < WholeGrid.numReaders g.tma g.rows g.cols)
    {pc} (pos : f.pc (ShardReaders.actor r pid) = some (.ready pc))
    (code : ((launch g).program (ShardReaders.actor r pid)).segment pc =
      ShardReaders.segment g.tma r g.rows g.cols pid)
    (live : (ShardReaders.reads r g.size).Nonempty) :
    (WholeGrid.book g.tma g.rows g.cols r).acquire ∈
      events (ShardReaders.actor r pid) f.history := by
  have busy : (((launch g).program (ShardReaders.actor r pid)).segment pc).reads f.mem ≠ ∅ := by
    rw [code]
    exact Set.nonempty_iff_ne_empty.mp live
  rcases Nat.eq_zero_or_pos pid with rfl|hpos
  · change (((launch g).program (Shard.sender r)).segment pc).reads f.mem ≠ ∅ at busy
    rw [(issuer g r).2] at busy
    simp only [issuerPath,path] at busy
    split at busy
    · rename_i h
      have seen := log_at_ready run (issuer g r).1 (issuer g r).2 pos
      change _ ∈ events (Shard.sender r) f.history
      rw [seen]
      simp [logOf,h.1,h.2,WholeGrid.acquire]
    · exact (busy rfl).elim
  have seen := log_at_ready run (reader g r pid hpos lt).1 (positive_code g r pid hpos lt) pos
  rw [(reader g r pid hpos lt).2] at busy
  simp only [Shape.suffix,WholeGrid.launch,ShardReaders.actor,r.isLt,dif_pos] at busy
  split at busy
  · rename_i h
    have eq : pc = (WholeGrid.script g.tma g.rows g.cols (ShardReaders.actor r pid)).length := h.2
    rw [WholeGrid.script_reader_pos _ _ _ r hpos lt] at eq
    rw [seen,eq]
    exact .head _
  · exact (busy rfl).elim


private theorem input_read (g : Shape) (h : History) (j : Nat) (u : InputsAt g.size) :
    OrderedRead g h j (input u) := by
  intro i wr
  cases wr with
  | out _ _ hw _ => have bad := output_region (g:=g) hw; simp [input] at bad
  | _ => rename_i hbad _; simp [input,scatter,result,own,ShardReaders.slot,Shard.dest] at hbad

private theorem segment {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {i : Nat} {a rd wr p k u} (hit : f.history[i]? = some (Occurrence.segment a rd wr))
    (acc : (k = AccessKind.load ∧ p ∈ rd) ∨ (k = .store ∧ p ∈ wr)) :
    Classified g f.history i a p k u := by
  obtain ⟨ps,s,pc,pre,at_,hist,rds,wrs⟩ := logged run _ _ _ _ hit
  have pos : Position f.history i a := ⟨_,hit,rfl⟩
  right
  cases segment_kind g a pc (active_of_pc pre at_) with
  | idle code =>
    rw [rds,wrs,code] at acc
    rcases acc with ⟨_,bad⟩|⟨_,bad⟩ <;> cases bad
  | scatter r e who here code =>
    subst a pc
    rw [rds,wrs,code] at acc
    rcases acc with ⟨rfl,inp⟩|⟨rfl,out⟩
    · obtain ⟨c,_,rfl⟩ := inp
      exact ⟨⟨rfl,by simp [input]⟩,input_read g _ _ (pull e c)⟩
    · obtain ⟨c,hc,rfl⟩ := out
      refine ⟨⟨rfl,by simp [scatter]⟩,Writer.scat e c rfl ?_⟩
      rw [hc]
      refine ⟨⟨_,_,hit⟩,?_⟩
      rw [hist,log_at_ready pre (hosts g r).1 (hosts g r).2.1 at_]
      fin_cases e <;> simp [logOf,relEm,k11Start,acqEm]
  | early r who here code =>
    subst a pc
    have log_ := log_at_ready pre (hosts g r).2.2.1 (hosts g r).2.2.2 at_
    rw [rds,wrs,code] at acc
    rcases acc with ⟨rfl,rd⟩|⟨rfl,out⟩
    · obtain ⟨c,hr,rfl⟩ := rd
      refine ⟨⟨rfl,by simp [scatter]⟩,scatter_read run 0 c (by rw [hr]; exact pos) ?_⟩
      rw [hr,hist,log_]
      exact .head _
    · obtain ⟨j,rfl⟩ := out
      refine ⟨⟨rfl,by simp [result]⟩,Writer.sum 0 r j rfl ⟨⟨_,_,hit⟩,?_⟩⟩
      rw [hist,log_]; simp [published,logOf,relEm,acqEm]
  | late r who here code =>
    subst a pc
    have log_ := log_at_ready pre (hosts g r).2.2.1 (hosts g r).2.2.2 at_
    rw [rds,wrs,code] at acc
    rcases acc with ⟨rfl,rd⟩|⟨rfl,out⟩
    · obtain ⟨c,hr,rfl⟩ := rd
      refine ⟨⟨rfl,by simp [scatter]⟩,scatter_read run 1 c (by rw [hr]; exact pos) ?_⟩
      rw [hr,hist,log_]
      simp [logOf]
    · have st : StoreStep f.history i (reduce g r) (redDone r) := by
        refine ⟨⟨_,_,hit⟩,?_⟩
        rw [hist,log_]
        simp [logOf,relEm,acqEm,redDone,k12Start]
      rcases out with ⟨j,rfl⟩|⟨j,rfl⟩
      · exact ⟨⟨rfl,by simp [result]⟩,Writer.sum 1 r j rfl st⟩
      · exact ⟨⟨rfl,by simp [own,ShardReaders.slot]⟩,Writer.home r j rfl st⟩
  | read r n who lt code =>
    subst a
    rw [rds,wrs,code] at acc
    rcases acc with ⟨rfl,rd'⟩|⟨rfl,wr'⟩
    · change p ∈ ShardReaders.reads r g.size at rd'
      have before := reader_waited pre r n lt at_ code ⟨p,rd'⟩
      refine ⟨?_,final_read run r n pos (by rw [hist]; exact before) rd'⟩
      unfold dataCell; rw [rd'.2.1]; exact ⟨rfl,by decide⟩
    · change p ∈ ShardReaders.writes g.tma r g.rows g.cols n at wr'
      refine ⟨?_,Writer.out r n wr' pos⟩
      obtain ⟨_,_,rfl⟩ := wr'
      exact ⟨rfl,by simp [output]⟩

private theorem access {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {i : Nat} {o : Occurrence} {p k m} (at_ : f.history[i]? = some o)
    (acc : o.access p k m) : Classified g f.history i o.owner p k m := by
  cases o with
  | issued => exact issued run at_ acc
  | delivered => exact delivered run at_ acc
  | segment =>
    apply segment run at_
    cases k <;> cases m <;> simp [Occurrence.access] at acc ⊢ <;> exact acc

end Race

/-- UNSIGNED (#1612). On every finite prefix of the stream-ordered host
launch, every conflicting pair of ordinary payload accesses is ordered
and every conflicting flag or stream-marker pair has compatible scopes.
No input-value or completion premise is required. -/
theorem ordered_drf (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState) :
    DRF (launch g) (boot g x ambient) := by
  intro cs f run
  rintro ⟨i,j,a,b,p,k,l,m,n,lt,hi,hj,ha,hb,wr,na,no⟩
  exact no (Race.Classified.order run lt (Race.access run hi ha) (Race.access run hj hb) wr na)

#axiomsClean ordered_drf
#print_trust_assumptions ordered_drf

end VeriTile.Bench.T06.HostShard.Stream
