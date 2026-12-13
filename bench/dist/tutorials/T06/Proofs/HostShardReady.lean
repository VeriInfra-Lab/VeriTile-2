import bench.dist.tutorials.T06.Proofs.HostShardEnd

/-! Unsigned #1612. Coverage of the ordered T06 stream cursors. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.E2ReadsFromDetermined (appendRuns')
open VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot (Coordinate)
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm isMarkerRegion)
open ShardReaders (index peer output offset owner)
open WholeGrid (numReaders GlobalWords)
open private native_code from bench.dist.tutorials.T06.Proofs.HostShardStreamSound
open private find_event final_code from bench.dist.tutorials.T06.Proofs.HostShardDelivery
open private transferBalanced run_transferBalanced from bench.dist.tutorials.T06.Proofs.WholeGrid
open Classical

def initiations (t : Transfer) (tr : Trace) :=
  tr.countP (fun x => x.2 = .initiate t)

theorem initiated_once {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (r : Fin 4) : initiations (Shard.packet r g.size) f.trace ≤ 1 := by
  let t := Shard.packet r g.size
  have count (h : History) (sub : ∀ o ∈ h, o ∈ f.history) :
      initiations t (h.filterMap Occurrence.event?) =
        (events (Shard.sender r) h).countP (fun e => e = .initiate t) := by
    induction h with
    | nil => rfl
    | cons x h ih =>
      have eq := ih (fun o ho => sub _ (.tail _ ho))
      unfold initiations events HostBarrier.agentEvents at eq ⊢
      cases x with
      | segment => exact eq
      | delivered => simpa [Occurrence.event?,List.countP_cons] using eq
      | issued a x =>
        by_cases ha : a = Shard.sender r
        · simpa [ha,Occurrence.event?,List.countP_cons] using eq
        have no : x.event ≠ .initiate t := by
          intro bad
          have mem := sub _ (.head _)
          have act : x.actor = a := ownership run _ mem _ rfl
          have tr : (x.actor,x.event) ∈ f.trace := List.mem_filterMap.mpr ⟨_,mem,rfl⟩
          rcases source run tr with (⟨q,who,ev⟩|⟨off,_⟩)|⟨q,ev⟩
          · have same : r = q := WholeGrid.packet_inj (Event.initiate.inj (bad.symm.trans ev))
            exact ha (act.symm.trans (who.trans (congrArg Shard.sender same.symm)))
          · exact off _ bad
          · exact Event.noConfusion (bad.symm.trans (congrArg Prod.snd ev))
        simpa [ha,Occurrence.event?,List.countP_cons,no] using eq
  rw [show initiations (Shard.packet r g.size) f.trace = _ from count _ (fun _ h => h)]
  obtain ⟨suffix,eq⟩ := script_prefix (issuer g r).1 (issuer g r).2 run
  have total : ((events (Shard.sender r) f.history) ++ suffix).countP
      (fun e => e = .initiate t) = 1 := by
    rw [eq]
    unfold t
    by_cases active : 0 < numReaders g.tma g.rows g.cols <;>
      simp [active,logOf,acqEm,relEm,WholeGrid.acquire,WholeGrid.book,
        CurrentStreamOrder.Bookkeeping.acquire]
  rw [List.countP_append] at total
  omega

theorem inflight {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {p : Addr} (busy : InFlight f.trace p) :
    ∃ r : Fin 4, ∃ j : Fin g.size, p = Shard.dest r g.size j ∧
      ∀ i : Nat, (f.history[i]? >>= Occurrence.event?) ≠
        some (Shard.sender r,.complete (Shard.packet r g.size)) := by
  obtain ⟨tr,live,hit⟩ := busy
  have bal := run_transferBalanced run tr (by simp [transferBalanced, Launch.initial, Machine.trace])
  unfold transferBalanced at bal
  unfold Transfer.pending at live
  have count : 0 < f.pending.countP (fun o => o.transfer = tr) := by omega
  obtain ⟨o,mem,eq⟩ := List.countP_pos_iff.mp count
  obtain ⟨r,_,packet⟩ := pending_kind run mem
  have same : tr = Shard.packet r g.size := (of_decide_eq_true eq).symm.trans packet
  subst tr
  rw [WholeGrid.packet_dst] at hit
  obtain ⟨j,lt,rfl⟩ := List.mem_map.mp hit
  refine ⟨r,⟨j,List.mem_range.mp lt⟩,rfl,?_⟩
  intro i here
  obtain ⟨o,pos,ev⟩ := Option.bind_eq_some_iff.mp here
  have done : 0 < f.trace.countP (fun x => x.2 = .complete (Shard.packet r g.size)) :=
    List.countP_pos_iff.mpr ⟨(Shard.sender r,.complete (Shard.packet r g.size)),
      List.mem_filterMap.mpr ⟨o,List.mem_of_getElem? pos,ev⟩,by simp⟩
  have one := initiated_once run r
  unfold initiations at one
  omega

theorem available_after {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) (pid : Nat) {j : Nat}
    (atAcq : (f.history[j]? >>= Occurrence.event?) =
      some (ShardReaders.actor r pid,(WholeGrid.book g.tma g.rows g.cols r).acquire))
    (p : Addr) : ¬ InFlight f.trace p := by
  intro busy
  obtain ⟨q,_,_,no⟩ := inflight run busy
  obtain ⟨i,done,_⟩ := delivery_acquire run r q pid atAcq
  exact no i done

def CanRun (g : Shape) (s : Config Nat) (a : Agent) (seg : Segment) :=
  seg.agent = a ∧
  (∀ p ∈ seg.reads s.mem ∪ seg.writes s.mem,
    AccessibleAt (launch g).symm a p ∧ ¬ InFlight s.trace p) ∧
  ∃ m, seg.run s.mem = some m

private theorem idle_ok (g s a) : CanRun g s a (WholeGrid.idle a) :=
  ⟨rfl,(by rintro _ (h|h) <;> cases h),_,rfl⟩

private theorem stream_read {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {r pid} (lt : pid < numReaders g.tma g.rows g.cols)
    (ev : (WholeGrid.book g.tma g.rows g.cols r).acquire ∈ events (ShardReaders.actor r pid) f.history) :
    CanRun g f (ShardReaders.actor r pid) (ShardReaders.segment g.tma r g.rows g.cols pid) := by
  have prior : (WholeGrid.book g.tma g.rows g.cols r).acquire ∈
      events (ShardReaders.actor r pid) (f.history.take f.history.length) := by simpa using ev
  obtain ⟨_,_,acq⟩ := find_event run prior
  obtain ⟨mem,ok,_⟩ := read_succeeds run r pid lt acq
  refine ⟨rfl,fun p access => ⟨?_,available_after run r pid acq _⟩,mem,ok⟩
  rcases access with h|⟨u,_,rfl⟩
  · have glob : p.space = .global r := h.1
    unfold AccessibleAt; rw [glob]
    exact ⟨trivial,Or.inr rfl⟩
  · exact ⟨trivial,Or.inr rfl⟩

theorem log_at_ready {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a seg gs} (start_ : (launch g).start a = some 0)
    (code : (launch g).program a = path seg gs)
    {pc} (at_ : f.pc a = some (.ready pc)) :
    events a f.history = logOf (gs.take pc) := by
  rcases (trace_of_path start_ code run).1 with ⟨gone,_⟩|⟨i,hist,rdy|⟨_,_,_,wait⟩⟩
  · rw [at_] at gone; cases gone
  · rw [at_] at rdy; cases rdy; exact hist
  · rw [at_] at wait; cases wait

private theorem late_free {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (r : Fin 4) (j : Fin g.size) : ¬ InFlight f.trace (own (r,j)) := by
  intro busy
  obtain ⟨q,k,eq,_⟩ := inflight run busy
  have space := congrArg Addr.space eq
  rw [WholeGrid.dest_space] at space
  have same : r = peer q := Fin.ext (Space.global.inj space)
  subst r
  exact WholeGrid.separate_own_dest _ _ j k (by rw [WholeGrid.peer_peer]; exact eq)

theorem data_free {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a : Agent} {p : Addr} {q} (scope : p.space = .global q) (off : p.region.name ≠ "p2p") :
    AccessibleAt (launch g).symm a p ∧ ¬ InFlight f.trace p := by
  constructor
  · unfold AccessibleAt; rw [scope]; exact ⟨trivial,Or.inr rfl⟩
  · intro busy
    obtain ⟨_,_,rfl,_⟩ := inflight run busy
    exact off rfl

private theorem producer_ready {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (r : Fin 4) (pc : Nat) :
    CanRun g f (main g r) (scatterCode g r pc) ∧
    CanRun g f (reduce g r) (reduceCode g r pc) := by
  have sc (e : Fin 2) : CanRun g f (main g r) (scatterSeg g r e) := by
    refine ⟨rfl,?_,_,rfl⟩
    rintro p (⟨i,_,eq⟩|⟨i,_,eq⟩)
    · rw [← eq]; exact data_free run rfl (by simp [input])
    · rw [← eq]; exact data_free run rfl (by simp [scatter])
  constructor
  · unfold scatterCode
    split
    · apply sc
    · apply sc
    · exact idle_ok _ _ _
  · unfold reduceCode
    split
    · refine ⟨rfl,?_,_,rfl⟩
      rintro p (⟨i,_,eq⟩|⟨i,eq⟩)
      · rw [← eq]; exact data_free run rfl (by simp [scatter])
      · rw [← eq]; exact data_free run rfl (by simp [result])
    · refine ⟨rfl,?_,_,rfl⟩
      rintro p (⟨i,_,eq⟩|⟨i,eq⟩|⟨i,eq⟩)
      · rw [← eq]; exact data_free run rfl (by simp [scatter])
      · rw [← eq]; exact data_free run rfl (by simp [result])
      · rw [← eq]; exact ⟨⟨trivial,Or.inr rfl⟩,late_free run r i⟩
    · exact idle_ok _ _ _

theorem positive_code (g : Shape) (r : Fin 4) (pid : Nat)
    (pos : 0 < pid) (lt : pid < numReaders g.tma g.rows g.cols) :
    let a := ShardReaders.actor r pid
    let x := WholeGrid.acquire g.tma g.rows g.cols r pid
    (launch g).program a = path (g.suffix.program a).segment [(x,[])] := by
  intro a x
  rw [(reader g r pid pos lt).2]
  unfold path Shape.suffix WholeGrid.launch
  simp only [a,WholeGrid.script_reader_pos _ _ _ r pos lt]
  congr 1
  funext pc s
  cases pc with
  | zero => rfl
  | succ pc => simp

theorem ready_enabled {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {a pc} (at_ : f.pc a = some (.ready pc)) :
    ∃ next, step (launch g) f (.agent a) next := by
  suffices CanRun g f a (((launch g).program a).segment pc) by
    obtain ⟨who,free,_,success⟩ := this
    exact ⟨_,.segment at_ rfl who free success⟩
  cases classify g a with
  | off _ dead => exact (active_of_pc run at_ dead).elim
  | mainActor r =>
    rw [(hosts g r).2.1]
    exact (producer_ready run r pc).1
  | red r =>
    rw [(hosts g r).2.2.2]
    exact (producer_ready run r pc).2
  | nativeLane r e t => rw [native_code]; exact idle_ok _ _ _
  | proxy r => rw [(proxy g r).2]; exact idle_ok _ _ _
  | sender q =>
    rw [(issuer g q).2]
    simp only [issuerPath,path]
    split
    · rename_i h
      have seen := log_at_ready run (issuer g q).1 (issuer g q).2 at_
      apply stream_read run h.1
      change _ ∈ events (Shard.sender q) f.history
      rw [seen]
      simp [logOf,h.1,h.2,WholeGrid.acquire]
    · exact idle_ok _ _ _
  | reader q pid pos lt =>
    have code := positive_code g q pid pos lt
    have seen := log_at_ready run (reader g q pid pos lt).1 code at_
    rw [(reader g q pid pos lt).2]
    simp only [Shape.suffix,WholeGrid.launch,ShardReaders.actor,q.isLt,dif_pos]
    split
    · rename_i h
      apply stream_read run lt
      rw [seen]
      have one : pc = 1 := by
        have eq : pc = (WholeGrid.script g.tma g.rows g.cols (ShardReaders.actor q pid)).length := h.2
        rw [WholeGrid.script_reader_pos _ _ _ q pos lt] at eq
        exact eq
      rw [one]
      exact .head _
    · exact idle_ok _ _ _

open NativeWorld (flag)
open private no_flag authorized from bench.dist.tutorials.T06.Proofs.HostShardFlags
open private issued_benign from bench.dist.tutorials.T06.Proofs.HostShardScatter
open private deliverMemory bumpMem from VeriTile.Dist.Exec

private theorem flag_word {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a h xs z vs} (grp : FireGroup (launch g) a h xs z vs)
    (n d s : Fin 2) (before : ∃ i, (h.mem.cell (flag n d s)).readAs .nat = some i)
    (last : z.history = f.history) :
    ∃ i, (z.mem.cell (flag n d s)).readAs .nat = some i := by
  induction grp with
  | nil => exact before
  | @cons old x mem pend v tail _ _ _ _ _ fire rest ih =>
    have seen : Occurrence.issued a x ∈ f.history := by
      rw [← last,Shape.fireHistory rest]
      exact List.mem_append_left _ (List.mem_append_right _ (.head _))
    have good := issued_benign run seen (by cases fire <;> intro t bad <;> cases bad)
    apply ih _ last
    change ∃ i, (mem.cell (flag n d s)).readAs .nat = some i
    cases fire with
    | store b q mode value | update b q mode value =>
      by_cases same : flag n d s = q
      · subst q
        obtain ⟨_,e|e⟩ := authorized (n:=n) (d:=d) (s:=s) good (.head _) rfl <;>
          cases (Prod.mk.inj e).2
      · rw [CellWrites.read_other _ _ _ _ _ same]; exact before
    | discardAdd b q value mode =>
      by_cases same : flag n d s = q
      · subst q; rw [CellWrites.read_same]; exact ⟨_,rfl⟩
      · rw [CellWrites.read_other _ _ _ _ _ same]; exact before
    | bump b op old read =>
      unfold bumpMem
      split
      · rename_i q _
        by_cases same : flag n d s = q
        · subst q; rw [CellWrites.read_same]; exact ⟨_,rfl⟩
        · rw [CellWrites.read_other _ _ _ _ _ same]; exact before
      · exact before
    | _ => exact before

theorem flag_typed {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f) (n d s : Fin 2) :
    ∃ i, (f.mem.cell (flag n d s)).readAs .nat = some i := by
  let ok (v : Config Nat) := ∃ i, (v.mem.cell (flag n d s)).readAs .nat = some i
  have go {old z ds ps} (seen : Run (launch g) ((launch g).initial (boot g x ambient)) ps old)
      (r : Run (launch g) old ds z) (inv : ok old) : ok z := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons prev _ _ _ _ st _ ih =>
      have pre := appendRuns' seen (.cons st (.nil _))
      apply ih pre
      cases st with
      | @segment a pc seg mem at_ code _ _ success =>
        have kind : SegmentKind g a pc seg := code.symm ▸ segment_kind g a pc (active_of_pc seen at_)
        have off := no_flag kind prev.mem n d s
        change ∃ i, (mem.cell (flag n d s)).readAs .nat = some i
        rw [Segment.frame (code.symm ▸ (sound g).footprints a pc) success off]
        exact inv
      | fire _ _ grp => exact flag_word pre grp n d s inv rfl
      | @deliver before after o b v out bound =>
        have pend : o ∈ prev.pending := by rw [out]; simp
        change ∃ i, ((deliverMemory (launch g).cells _ _ _ _).cell (flag n d s)).readAs .nat = some i
        rw [delivery_frame seen (p:=flag n d s) pend bound v (by simp [flag,NativeSite.word])]
        exact inv
  apply go (.nil _) run
  refine ⟨0,?_⟩
  change ((boot g x ambient).cell (flag n d s)).readAs .nat = some 0
  unfold boot initial
  rw [frame (by intro i eq; simp [input,flag,NativeSite.word] at eq)]
  have lt : 2*n.val + d.val < 4 := by omega
  have small : s.val ≤ 1 := by omega
  simp [SourceStages.setup,flag,NativeSite.word,NativeSite.rank,lt,small]

#axiomsClean initiated_once
#print_trust_assumptions initiated_once
#axiomsClean inflight
#print_trust_assumptions inflight
#axiomsClean available_after
#print_trust_assumptions available_after
#axiomsClean log_at_ready
#print_trust_assumptions log_at_ready
#axiomsClean data_free
#print_trust_assumptions data_free
#axiomsClean positive_code
#print_trust_assumptions positive_code
#axiomsClean ready_enabled
#print_trust_assumptions ready_enabled
#axiomsClean flag_typed
#print_trust_assumptions flag_typed
end VeriTile.Bench.T06.HostShard.Stream
