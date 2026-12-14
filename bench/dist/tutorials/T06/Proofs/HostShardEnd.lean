import bench.dist.tutorials.T06.Proofs.HostShardLocal
import bench.dist.tutorials.T06.Proofs.HostShardResult

/-! Unsigned #1612. From the outgoing reduction through the K12 snapshot
and destination to the last reader of each output. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot (Coordinate)
open FullHost (k12Start k12Issued redDone relEm acqEm)
open ShardReaders (index peer output offset owner)
open WholeGrid (numReaders GlobalWords GlobalValues)
open WorldBarrier (waitFor)
open private find_event final_code from bench.dist.tutorials.T06.Proofs.HostShardDelivery
open private deliverMemory from VeriTile.Dist.Exec
open Classical

def published (r : Fin 4) (e : Fin 2) := if e = 0 then k12Start r else redDone r

private theorem passed_reduce {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (r : Fin 4) (e : Fin 2) {j : Nat}
    (hit : (f.history[j]? >>= Occurrence.event?) =
      some (reduce g r,(relEm (reduce g r) (published r e)).event)) :
    Past f (reduce g r) (1 + 3*e.val) := by
  have mem : (relEm (reduce g r) (published r e)).event ∈ events (reduce g r) f.history := by
    obtain ⟨o,ho,ev⟩ := Option.bind_eq_some_iff.mp hit
    refine List.mem_filterMap.mpr ⟨o,List.mem_of_getElem? ho,?_⟩
    cases o with
    | segment | delivered => cases ev
    | issued a x =>
      have who : x.actor = a := ownership run _ (List.mem_of_getElem? ho) _ rfl
      obtain ⟨eq₁,eq₂⟩ := Prod.mk.inj (Option.some.inj ev)
      have same := who.symm.trans eq₁
      simp [same,eq₂]
  rcases (trace_of_path (hosts g r).2.2.1 (hosts g r).2.2.2 run).1 with
    ⟨off,_⟩ | ⟨k,eq,state⟩
  · simp [Past,off]
  have lt : 1 + 3 * e.val < k := by
    rw [eq] at mem
    rcases k with _|_|_|_|_|k
    all_goals first
    | omega
    | fin_cases e <;> simp [logOf,published,k12Start,redDone,relEm,acqEm] at mem ⊢
  rcases state with ready|⟨h,t,_,wait⟩
  · simp [Past,ready,lt]
  · simp [Past,wait]; omega

/-- A logged initiation follows the first reduction, even if the local
second sweep has not started. -/
theorem issued_after {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) {j : Nat} (issued : (f.history[j]? >>= Occurrence.event?) =
      some (Shard.sender r,.initiate (Shard.packet r g.size))) :
    Past f (reduce g r) 1 := by
  let a := Shard.sender r
  let before := [(acqEm a (k12Start r) 1).event]
  let after := [(relEm a (k12Issued r)).event] ++
    if 0 < numReaders g.tma g.rows g.cols then [(WholeGrid.acquire g.tma g.rows g.cols r 0).event] else []
  have log_ : events a f.history <+: before ++ .initiate (Shard.packet r g.size) :: after := by
    have script := script_prefix (issuer g r).1 (issuer g r).2 run
    by_cases h : 0 < numReaders g.tma g.rows g.cols <;>
      simpa [a,logOf,h,before,after] using script
  have prior := earlier_log run log_ (by simp [before,acqEm]) (fun _ h => by cases h) issued
  obtain ⟨k,_,opened⟩ := find_event run (prior.subset (.head _))
  obtain ⟨i,hit,_⟩ := handoff run (.reduced r) (b:=a) rfl (j:=k) opened
  exact passed_reduce run r 0 (j:=i) hit

theorem copied_before {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (pid : Nat) {j : Nat}
    (atAcq : (f.history[j]? >>= Occurrence.event?) =
      some (ShardReaders.actor r pid,(WholeGrid.book g.tma g.rows g.cols r).acquire)) :
    Past f (reduce g r) 4 := by
  obtain ⟨k,atRel,_⟩ := handoff run (.released r) (b:=ShardReaders.actor r pid) rfl (j:=j) atAcq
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
  obtain ⟨i,_,early⟩ := find_event run (prev.subset (.head _))
  obtain ⟨m,hit,_⟩ := handoff run (.copied r) (b:=barrier g r) rfl (j:=i) early
  exact passed_reduce run r 1 (j:=m) hit

/-- The actual outstanding transfer carries the issuer's snapshot of
every partial sum. The current configuration can also contain other packets. -/
def Saved (g : Shape) (x : GlobalWords g.rows g.cols) (o : Outstanding) :=
  ∃ (r : Fin 4) (before : DistState), o = Shard.outstanding r g.size o.start before ∧
    ∀ j : Fin g.size, before.cell (Shard.source r g.size j) = bf16Payload (words x 0 r j)

private theorem added_packet {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {a s xs z vs} (grp : FireGroup (launch g) a s xs z vs)
    (sub : ∀ y ∈ z.history, y ∈ f.history) (mem : z.mem = f.mem)
    {o} (pending : o ∈ f.pending) (fresh : o ∈ z.pending) :
    o ∈ s.pending ∨ Saved g x o := by
  induction grp with
  | nil => exact .inl fresh
  | @cons old ev state pend v tail fin answers _ _ _ fire rest ih =>
    rcases ih sub mem fresh with prior|done
    · change o ∈ pend at prior
      cases fire with
      | initiate who t =>
        rcases List.mem_cons.mp prior with eq|held
        · right
          obtain ⟨r,actor,tr⟩ := pending_kind run pending
          rw [eq] at actor tr
          change who = Shard.sender r at actor
          change t = Shard.packet r g.size at tr
          subst who t
          have logged : Occurrence.issued a ⟨Shard.sender r,
              .initiate (Shard.packet r g.size),.noValue⟩ ∈ f.history := by
            apply sub
            rw [Shape.fireHistory rest]
            exact List.mem_append_left _ (List.mem_append_right _ (.head _))
          obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp logged
          have start := issued_after run r (j:=j) (by rw [hj]; rfl)
          refine ⟨r,old.mem,?_,?_⟩
          · rw [eq]
            simp [WholeGrid.packet_nbi,WholeGrid.packet_src,Shard.outstanding,Function.comp_def]
          intro j
          have same := group_frame run rest sub (p:=Shard.source r g.size j)
            ⟨rfl,by simp [Shard.source]⟩
          rw [mem] at same
          exact same.symm.trans (by rw [src_eq]; exact resident run r 0 j start)
        · exact .inl held
      | _ => exact .inl prior
    · exact .inr done

theorem snapshot {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {o} (pending : o ∈ f.pending) : Saved g x o := by
  have go {s u ds ps} (seen : Run (launch g) ((launch g).initial (boot g x ambient)) ps s)
      (rest : Run (launch g) s ds u) (inv : ∀ v ∈ s.pending, Saved g x v) :
      ∀ v ∈ u.pending, Saved g x v := by
    induction rest generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      have pre := appendRuns' seen (.cons st (.nil _))
      apply ih pre
      intro v hv
      cases st with
      | segment => exact inv _ hv
      | @fire a h t k final vs at_ _ grp =>
        exact (added_packet pre grp (fun _ h => h) rfl hv hv).elim (inv v) id
      | @deliver pre post q b value eq =>
        apply inv v
        rw [eq]
        rcases List.mem_append.mp hv with h|h
        · exact List.mem_append_left _ h
        · exact List.mem_append_right _ (.tail _ h)
  exact go (.nil _) run (by simp [Launch.initial]) o pending

private theorem dest_no_seg {g a pc seg} (kind : SegmentKind g a pc seg)
    {s r} {j : Fin g.size} : Shard.dest r g.size j ∉ seg.writes s := by
  intro wr
  cases kind with
  | scatter _ _ _ _ code =>
    subst seg
    obtain ⟨_,_,eq⟩ := wr
    simp [scatter,Shard.dest] at eq
  | early _ _ _ code =>
    subst seg
    obtain ⟨_,eq⟩ := wr
    simp [result,Shard.dest] at eq
  | late q _ _ code =>
    subst seg
    rcases wr with ⟨_,eq⟩|⟨k,eq⟩
    · simp [result,Shard.dest] at eq
    · have space := congrArg Addr.space eq
      rw [WholeGrid.dest_space] at space
      have same : q = peer r := Fin.ext (Space.global.inj space)
      subst q
      exact WholeGrid.separate_own_dest _ _ k j (by rw [WholeGrid.peer_peer]; exact eq)
  | read _ _ _ _ code =>
    subst seg
    obtain ⟨_,_,eq⟩ := wr
    simp [output,Shard.dest] at eq
  | idle code => subst seg; cases wr

theorem delivered {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (j : Fin g.size) {ticket}
    (hit : Occurrence.delivered (Shard.sender r) (Shard.packet r g.size) ticket ∈ f.history) :
    f.mem.cell (Shard.dest r g.size j) = bf16Payload (words x 0 r j) := by
  let ok (s : Config Nat) :=
    Occurrence.delivered (Shard.sender r) (Shard.packet r g.size) ticket ∈ s.history →
      s.mem.cell (Shard.dest r g.size j) = bf16Payload (words x 0 r j)
  have go {s u ds ps} (seen : Run (launch g) ((launch g).initial (boot g x ambient)) ps s)
      (rest : Run (launch g) s ds u) (inv : ok s) : ok u := by
    induction rest generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      have pre := appendRuns' seen (.cons st (.nil _))
      apply ih pre
      intro received
      cases st with
      | @segment a pc seg mem at_ code _ _ success =>
        have kind : SegmentKind g a pc seg := code.symm ▸ segment_kind g a pc (active_of_pc seen at_)
        apply Eq.trans (Segment.frame (code.symm ▸ (sound g).footprints a pc) success
          (dest_no_seg (r:=r) (j:=j) kind))
        apply inv
        simpa using received
      | @fire a h t k final vs at_ _ grp =>
        apply Eq.trans (group_frame pre grp (fun _ h => h) (p:=Shard.dest r g.size j)
          ⟨rfl,by simp [Shard.dest]⟩)
        apply inv
        change _ ∈ final.history at received
        rw [Shape.fireHistory grp] at received
        simpa using received
      | @deliver before after o b value eq bound =>
        obtain ⟨q,src,packet,correct⟩ := snapshot seen (o:=o) (by rw [eq]; simp)
        have tr : o.transfer = Shard.packet q g.size := by rw [packet]; rfl
        have actor : o.owner = Shard.sender q := by rw [packet]; rfl
        rw [tr,WholeGrid.packet_completion] at bound
        cases bound
        have cells := Shard.delivery_cells g.w old.toMachine src q g.size o.start value
        rw [← packet] at cells
        by_cases same : r = q
        · subst q; exact (cells.1 j).trans (correct j)
        apply Eq.trans (cells.2 _ (fun _ => WholeGrid.dest_disjoint same))
        apply inv
        rcases List.mem_append.mp received with earlier|later
        · exact earlier
        have ownerEq := (Occurrence.delivered.inj (List.mem_singleton.mp later)).1
        rw [actor] at ownerEq
        simp [Shard.sender] at ownerEq
        exact (same (Fin.ext ownerEq)).elim
  exact go (.nil _) run (by intro bad; cases bad) hit

/-- The waiting K13/K14 CTA has both correct slices as soon as it acquires
its marker. Other CTAs and the final segment may still be outstanding. -/
theorem slices {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (pid : Nat) {j : Nat}
    (atAcq : (f.history[j]? >>= Occurrence.event?) =
      some (ShardReaders.actor r pid,(WholeGrid.book g.tma g.rows g.cols r).acquire)) :
    ∀ k : Fin g.size,
      f.mem.cell (Shard.dest (peer r) g.size k) = bf16Payload (words x 0 (peer r) k) ∧
      f.mem.cell (own (r,k)) = bf16Payload (words x 1 r k) := by
  obtain ⟨i,completed,_⟩ := delivery_acquire run r (peer r) pid atAcq
  obtain ⟨ticket,occ⟩ := completion_occurs run completed
  have done := copied_before run r pid atAcq
  intro k
  exact ⟨delivered run _ k (List.mem_of_getElem? occ),resident run r 1 k done⟩

theorem ready_bound {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a seg gs} (start_ : (launch g).start a = some 0)
    (code : (launch g).program a = path seg gs)
    {pc} (at_ : f.pc a = some (.ready pc)) : pc ≤ gs.length := by
  have go {s u ds ps} (seen : Run (launch g) ((launch g).initial m) ps s)
      (rest : Run (launch g) s ds u)
      (inv : s.pc a = some (.ready pc) → pc ≤ gs.length) :
      u.pc a = some (.ready pc) → pc ≤ gs.length := by
    induction rest generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      apply ih (appendRuns' seen (.cons st (.nil _)))
      intro current
      cases st with
      | @segment b i _ _ =>
        by_cases who : b = a
        · subst who
          simp only [Function.update_self,code,path] at current
          cases entry : gs[i]? with
          | none => rw [entry] at current; cases current
          | some group =>
            rcases group with ⟨_,_⟩
            rw [entry] at current
            cases current
        · apply inv; simpa only [Function.update_of_ne (Ne.symm who)] using current
      | @fire b h t k _ vs oldAt =>
        by_cases who : b = a
        · subst who
          rcases (trace_of_path start_ code seen).1 with ⟨gone,_⟩|⟨i,_,rdy|⟨_,_,entry,pos⟩⟩
          · rw [oldAt] at gone; cases gone
          · rw [oldAt] at rdy; cases rdy
          · rw [oldAt] at pos
            cases pos
            simp only [Function.update_self,Option.some.injEq,Cursor.ready.injEq] at current
            subst pc
            exact (List.getElem?_eq_some_iff.mp entry).choose
        · apply inv; simpa only [Function.update_of_ne (Ne.symm who)] using current
      | deliver => exact inv current
  exact go (.nil _) run (by simp [Launch.initial,start_]; omega) at_

/-- No additional slice or word hypothesis is required by the final reader.
The reader can be idle, e.g. a K14 CTA with a completely masked grid. -/
theorem read_succeeds {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (pid : Nat) (lt : pid < numReaders g.tma g.rows g.cols) {j : Nat}
    (atAcq : (f.history[j]? >>= Occurrence.event?) =
      some (ShardReaders.actor r pid,(WholeGrid.book g.tma g.rows g.cols r).acquire)) :
    ∃ new, (ShardReaders.segment g.tma r g.rows g.cols pid).run f.mem = some new ∧
      ∀ u : Coordinate g.rows g.cols, owner g.tma u = pid →
        new.cell (output r (offset u)) =
          bf16Payload (addWords [words x 0 (peer r) (index u),words x 1 r (index u)]) := by
  have data := slices run r pid atAcq
  obtain ⟨val,ok,each⟩ := WholeGrid.readerValues_of_slices lt r f.mem (words x 0) (words x 1)
    (fun k => (congrArg readBF16 (data k).1).trans (read_written_word _))
    (fun k => (congrArg readBF16 (data k).2).trans (read_written_word _))
  rw [WholeGrid.segment_run_eq,ok]
  refine ⟨_,rfl,?_⟩
  intro u hu
  have written : output r (offset u) ∈ ShardReaders.writes g.tma r g.rows g.cols pid :=
    ⟨u,hu,rfl⟩
  simp only [WholeGrid.paintState,written,if_true]
  exact each u hu

private theorem output_only {g a pc seg} (kind : SegmentKind g a pc seg)
    {s r} {u : Coordinate g.rows g.cols}
    (wr : output r (offset u) ∈ seg.writes s) :
    a = ShardReaders.actor r (owner g.tma u) := by
  cases kind with
  | scatter _ _ _ _ code =>
    subst seg
    obtain ⟨_,_,eq⟩ := wr
    simp [scatter,output] at eq
  | early _ _ _ code =>
    subst seg
    obtain ⟨_,eq⟩ := wr
    simp [result,output] at eq
  | late _ _ _ code =>
    subst seg
    rcases wr with ⟨_,eq⟩|⟨_,eq⟩
    · simp [result,output] at eq
    · simp [own,ShardReaders.slot,output] at eq
  | read q pid who _ code =>
    subst seg
    have own_ : output r (offset u) ∈ ShardReaders.writes g.tma r g.rows g.cols (owner g.tma u) :=
      ⟨u,rfl,rfl⟩
    have eq := WholeGrid.reader_writes_disjoint g.tma g.rows g.cols (r₁:=q) (pid₁:=pid) wr own_
    rw [who,eq.1,eq.2]
  | idle code => subst seg; cases wr

private theorem last_value {g : Shape} {x ambient cs s}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs s)
    (r : Fin 4) (u : Coordinate g.rows g.cols) {pc mem}
    (at_ : s.pc (ShardReaders.actor r (owner g.tma u)) = some (.ready pc))
    (last : ((((launch g).program (ShardReaders.actor r (owner g.tma u))).next pc s.mem).cursor) = none)
    (success : (((launch g).program (ShardReaders.actor r (owner g.tma u))).segment pc).run s.mem = some mem) :
    mem.cell (output r (offset u)) =
      bf16Payload (addWords [words x 0 (peer r) (index u),words x 1 r (index u)]) := by
  have lt := WholeGrid.owner_lt_numReaders g.tma u
  obtain ⟨live,seg,gs,code,exit_,acquire⟩ := final_code g r _ lt
  have le := ready_bound run live code at_
  have end_ : pc = gs.length := by
    apply le_antisymm le
    by_contra! small
    rw [code] at last
    have entry := List.getElem?_eq_getElem small
    simp only [path,entry,Next.cursor] at last
    cases last
  subst pc
  rw [code] at success
  change (seg gs.length).run s.mem = some mem at success
  rw [exit_] at success
  have logged : events (ShardReaders.actor r (owner g.tma u)) s.history = logOf gs := by
    rcases (trace_of_path live code run).1 with ⟨gone,_⟩|⟨i,hist,rdy|⟨_,_,_,wait⟩⟩
    · rw [at_] at gone; cases gone
    · rw [at_] at rdy; cases rdy; simpa using hist
    · rw [at_] at wait; cases wait
  have prior : (WholeGrid.book g.tma g.rows g.cols r).acquire ∈
      events (ShardReaders.actor r (owner g.tma u)) (s.history.take s.history.length) := by
    rw [List.take_length,logged]; exact acquire
  obtain ⟨i,_,ev⟩ := find_event run prior
  obtain ⟨next,ok,value⟩ := read_succeeds run r _ lt ev
  rw [success] at ok
  cases ok
  exact value u rfl

/-- A word is permanent as soon as its owning CTA finishes. Other CTAs
may still have live cursors and pending deliveries need not be ruled out. -/
theorem output_written {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (u : Coordinate g.rows g.cols)
    (done : f.pc (ShardReaders.actor r (owner g.tma u)) = none) :
    f.mem.cell (output r (offset u)) =
      bf16Payload (addWords [words x 0 (peer r) (index u),words x 1 r (index u)]) := by
  let ok (s : Config Nat) := s.pc (ShardReaders.actor r (owner g.tma u)) = none →
    s.mem.cell (output r (offset u)) =
      bf16Payload (addWords [words x 0 (peer r) (index u),words x 1 r (index u)])
  have go {s z ds ps} (seen : Run (launch g) ((launch g).initial (boot g x ambient)) ps s)
      (rest : Run (launch g) s ds z) (inv : ok s) : ok z := by
    induction rest generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      have pre := appendRuns' seen (.cons st (.nil _))
      apply ih pre
      intro finished
      cases st with
      | @segment a pc seg mem at_ code _ _ success =>
        by_cases who : a = ShardReaders.actor r (owner g.tma u)
        · subst who
          rw [code] at success
          simp only [Function.update_self] at finished
          exact last_value seen r u at_ finished success
        have kind : SegmentKind g a pc seg := code.symm ▸ segment_kind g a pc (active_of_pc seen at_)
        apply Eq.trans (Segment.frame (code.symm ▸ (sound g).footprints a pc) success
          (fun wr => who (output_only kind wr)))
        apply inv
        simpa only [Function.update_of_ne (Ne.symm who)] using finished
      | @fire a h t k final vs at_ _ grp =>
        apply Eq.trans (group_frame pre grp (fun _ h => h) (p:=output r (offset u))
          ⟨rfl,by simp [output]⟩)
        apply inv
        by_cases who : a = ShardReaders.actor r (owner g.tma u)
        · subst who; simp at finished
        · simpa only [Function.update_of_ne (Ne.symm who)] using finished
      | @deliver before after o b value eq bound =>
        have held : o ∈ old.pending := by rw [eq]; simp
        exact (delivery_frame seen (p:=output r (offset u)) held bound value
          (by simp [output])).trans (inv finished)
  obtain ⟨live,_⟩ := final_code g r _ (WholeGrid.owner_lt_numReaders g.tma u)
  exact go (.nil _) run (by simp [ok,Launch.initial,live]) done

/-- Value at every rank and coordinate on *every* completion of the
stream-ordered launch. This does not assert safety or existence of a
completing run. No initial partial sums or WordOutput premise. -/
theorem all_completed_s7 (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState)
    (value : GlobalValues g.rows g.cols)
    (finite : ∀ q r u, (x q r u).toRat? = some (value q r u))
    (inner : WholeGrid.LocalExact value) (outer : WholeGrid.NodeExact value)
    {cs f} (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (done : Complete f) :
    ∀ r u, WholeGrid.observation f r u = some (WholeGrid.reference value r u) := by
  intro r u
  apply Shape.observe (g:=g) finite inner outer
  rw [output_written run r u (done.1 _),read_written_word]

#axiomsClean issued_after
#print_trust_assumptions issued_after
#axiomsClean copied_before
#print_trust_assumptions copied_before
#axiomsClean snapshot
#print_trust_assumptions snapshot
#axiomsClean delivered
#print_trust_assumptions delivered
#axiomsClean slices
#print_trust_assumptions slices
#axiomsClean ready_bound
#print_trust_assumptions ready_bound
#axiomsClean read_succeeds
#print_trust_assumptions read_succeeds
#axiomsClean output_written
#print_trust_assumptions output_written
#axiomsClean all_completed_s7
#print_trust_assumptions all_completed_s7
end VeriTile.Bench.T06.HostShard.Stream
