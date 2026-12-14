import bench.dist.tutorials.T06.Proofs.HostShardScatter

/-! Unsigned #1612. A native wait that fires reads a publication by the
correct peer. Reuse requires an intervening reset on this same word. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.E2ReadsFromDetermined (appendRuns')
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm
  k11SendSetEm k11RecvSetEm k11RecvWaitEm)
open LocalReduction
open NativeWorld (flag)
open private benign issued_benign from bench.dist.tutorials.T06.Proofs.HostShardScatter
open private bumpMem from VeriTile.Dist.Exec
open Classical

def atEm (h : History) (j : Nat) (x : Emission) :=
  (h[j]? >>= Occurrence.event?) = some (x.actor,x.event)

def Last (n d s : Fin 2) (h : History) :=
  ∃ i e, atEm h i (k11SendSetEm n d s e) ∧
    ∀ k o, i < k → h[k]? = some o → ∀ kind mode,
      o.access (flag n d s) kind mode → kind.writes = Bool.true → False

private structure Flow (n d s : Fin 2) (h : History) (m : DistState) : Prop where
  current : (m.cell (flag n d s)).readAs .nat = some 1 → Last n d s h
  reads : ∀ j e, atEm h j (k11RecvWaitEm n d s e) → Last n d s (h.take j)

private theorem Flow.push {n d s h m} (f : Flow n d s h m) {o : Occurrence} {m' : DistState}
    (now : (m'.cell (flag n d s)).readAs .nat = some 1 → Last n d s (h ++ [o]))
    (ok : ∀ e, o.event? = some ((k11RecvWaitEm n d s e).actor,(k11RecvWaitEm n d s e).event) →
        (m.cell (flag n d s)).readAs .nat = some 1) :
    Flow n d s (h ++ [o]) m' := by
  refine ⟨now,?_⟩
  intro j e hit
  unfold atEm at hit
  by_cases prev : j < h.length
  · rw [List.getElem?_append_left prev] at hit
    rw [List.take_append_of_le_length prev.le]
    exact f.reads _ _ hit
  · have lt := (List.getElem?_eq_some_iff.mp (Option.bind_eq_some_iff.mp hit).choose_spec.1).choose
    simp only [List.length_append,List.length_singleton] at lt
    have eq : j = h.length := by omega
    subst j
    rw [List.getElem?_append_right (le_refl _)] at hit
    simp only [Nat.sub_self,List.getElem?_cons_zero] at hit
    rw [List.take_append_of_le_length (le_refl _),List.take_length]
    exact f.current (ok _ hit)

private theorem Flow.skip {n d s h m} (f : Flow n d s h m) {o : Occurrence} {m' : DistState}
    (cell : m'.cell (flag n d s) = m.cell (flag n d s))
    (off : ∀ k mode, o.access (flag n d s) k mode → k.writes = Bool.true → False)
    (ok : ∀ e, o.event? = some ((k11RecvWaitEm n d s e).actor,(k11RecvWaitEm n d s e).event) →
        (m.cell (flag n d s)).readAs .nat = some 1) :
    Flow n d s (h ++ [o]) m' := by
  apply f.push _ ok
  rw [cell]
  intro one
  obtain ⟨i,e,hi,clear⟩ := f.current one
  have lt := (List.getElem?_eq_some_iff.mp (Option.bind_eq_some_iff.mp hi).choose_spec.1).choose
  refine ⟨i,e,?_,?_⟩
  · unfold atEm; rw [List.getElem?_append_left lt]; exact hi
  · intro k y after get_
    by_cases prev : k < h.length
    · rw [List.getElem?_append_left prev] at get_
      exact clear _ _ after get_
    · rw [List.getElem?_append_right (by omega)] at get_
      cases List.mem_singleton.mp (List.mem_of_getElem? get_)
      exact off

private theorem flag_inj {n d s n' d' s'} (eq : flag n d s = flag n' d' s') :
    n = n' ∧ d = d' ∧ s = s' := by
  have ranks : 2*n.val+d.val = 2*n'.val+d'.val := Space.global.inj (congrArg Addr.space eq)
  exact ⟨Fin.ext (by omega),Fin.ext (by omega), Fin.ext (congrArg Addr.offset eq)⟩

private theorem authorized {n d s : Fin 2} {a : Agent} {v : Event} (good : benign a v)
    {kind mode} (acc : (kind,flag n d s,mode) ∈ v.accesses) (wr : kind.writes = Bool.true) :
    ∃ e, (a,v) = ((k11SendSetEm n d s e).actor,(k11SendSetEm n d s e).event) ∨
           (a,v) = ((k11RecvSetEm n d s e).actor,(k11RecvSetEm n d s e).event) := by
  obtain ⟨n',d',s',e,same,perm⟩ := (good _ _ _ acc wr).2 rfl
  obtain ⟨rfl,rfl,rfl⟩ := flag_inj same
  exact ⟨e,perm⟩

private theorem flowFire {g : Shape} {n d s : Fin 2} {a} {x : Emission} {v : Machine} {m pend val}
    (good : benign x.actor x.event) (state : Flow n d s v.history v.mem)
    (fire : Fire (launch g) v x m pend val) :
    Flow n d s (v.history ++ [.issued a x]) m := by
  by_cases write : ∃ k mode, (k,flag n d s,mode) ∈ x.event.accesses ∧ k.writes = Bool.true
  · obtain ⟨k,mode,acc,wr⟩ := write
    obtain ⟨e,send|recv⟩ := authorized good acc wr
    · obtain ⟨actor,ev⟩ := Prod.mk.inj send
      apply state.push
      · intro _
        refine ⟨v.history.length,e,?_,?_⟩
        · unfold atEm; simp [Occurrence.event?,actor,ev]
        · intro k y later get_
          have lt := (List.getElem?_eq_some_iff.mp get_).choose
          simp only [List.length_append,List.length_singleton] at lt
          omega
      · intro _ eq
        simp only [Occurrence.event?,ev] at eq
        cases (Prod.mk.inj (Option.some.inj eq)).2
    · have event := (Prod.mk.inj recv).2
      cases fire <;> try cases event
      apply state.push _ (fun _ eq => by cases eq)
      simp only [bumpMem,CellWrites.read_same,SignalOp.apply]
      intro bad; cases bad
  · have off : ∀ k mode, (k,flag n d s,mode) ∈ x.event.accesses → k.writes = Bool.true → False :=
      fun k md hit wr => write ⟨k,md,hit,wr⟩
    apply state.skip
    · cases fire with
      | store b q mode value | update b q mode value | discardAdd b q value mode =>
        apply (launch g).cells.read_other
        intro same; subst q
        exact off _ _ (.head _) rfl
      | bump b op old _ =>
        unfold bumpMem
        split
        · rename_i q eq
          apply (launch g).cells.read_other
          intro same; subst q
          exact off op.op.kind op.mode (by simp [Event.accesses,Bump.accesses,eq])
            (by cases op.op <;> rfl)
        · rfl
      | _ => rfl
    · exact off
    · intro e eq
      have event : x.event = (k11RecvWaitEm n d s e).event := (Prod.mk.inj (Option.some.inj eq)).2
      cases fire <;> try cases event
      rename_i old read holds
      change old = 1 at holds
      exact holds ▸ read

private theorem flowGroup {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {a h xs z vs} (grp : FireGroup (launch g) a h xs z vs)
    {n d s} (state : Flow n d s h.history h.mem) (last : z.history = f.history) :
    Flow n d s z.history z.mem := by
  induction grp with
  | nil => exact state
  | @cons old x mem pend v tail _ _ _ _ _ fire rest ih =>
    have seen : Occurrence.issued a x ∈ f.history := by
      rw [← last,Shape.fireHistory rest]
      exact List.mem_append_left _ (List.mem_append_right _ (.head _))
    exact ih (flowFire (issued_benign run seen (by cases fire <;> intro t bad <;> cases bad)) state fire) last

private theorem no_flag {g a pc seg} (kind : SegmentKind g a pc seg) (m : DistState) (n d s) :
    flag n d s ∉ seg.writes m := by
  cases kind with
  | scatter _ _ _ _ code =>
    subst seg; rintro ⟨i,_,eq⟩
    simp [scatter,flag,NativeSite.word] at eq
  | early _ _ _ code =>
    subst seg; rintro ⟨i,eq⟩
    simp [result,flag,NativeSite.word] at eq
  | late _ _ _ code =>
    subst seg; rintro (⟨i,eq⟩|⟨i,eq⟩)
    · simp [result,flag,NativeSite.word] at eq
    · simp [own,ShardReaders.slot,flag,NativeSite.word] at eq
  | read _ _ _ _ code =>
    subst seg; rintro ⟨_,_,eq⟩
    simp [ShardReaders.output,flag,NativeSite.word] at eq
  | idle code => subst seg; intro h; cases h

private theorem flagFlow {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f) (n d s) :
    Flow n d s f.history f.mem := by
  have go {old z ds ps} (seen : Run (launch g) ((launch g).initial (boot g x ambient)) ps old)
      (r : Run (launch g) old ds z) (inv : Flow n d s old.history old.mem) : Flow n d s z.history z.mem := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons prev _ _ _ _ st _ ih =>
      have pre := appendRuns' seen (.cons st (.nil _))
      apply ih pre
      cases st with
      | @segment a pc seg mem at_ code _ _ success =>
        have kind : SegmentKind g a pc seg := code.symm ▸ segment_kind g a pc (active_of_pc seen at_)
        have off := no_flag kind prev.mem n d s
        refine inv.skip (Segment.frame (code.symm ▸ (sound g).footprints a pc) success off) ?_
          (fun _ h => by cases h)
        intro k mode acc wr
        cases k <;> cases mode <;> simp [Occurrence.access,AccessKind.writes] at acc wr
        exact off acc
      | fire _ _ grp => exact flowGroup pre grp inv rfl
      | @deliver before after o b v out bound =>
        have pend : o ∈ prev.pending := by rw [out]; simp
        refine inv.skip (delivery_frame seen pend bound v (by simp [flag,NativeSite.word])) ?_
          (fun _ h => by cases (Prod.mk.inj (Option.some.inj h)).2)
        intro k mode acc _
        obtain ⟨r,_,packet⟩ := pending_kind seen pend
        change (k,_,mode) ∈ (Event.complete o.transfer).accesses at acc
        rw [packet] at acc
        obtain ⟨_,_,j,eq⟩ := (WholeGrid.complete_accesses_iff ..).mp acc
        simp [flag,NativeSite.word,Shard.dest] at eq
  refine go (.nil _) run ⟨?_,?_⟩
  · have zero : ((boot g x ambient).cell (flag n d s)).readAs .nat = some 0 := by
      unfold boot initial
      rw [frame (by intro i eq; simp [input,flag,NativeSite.word] at eq)]
      have lt : 2*n.val + d.val < 4 := by omega
      have small : s.val ≤ 1 := by omega
      simp [SourceStages.setup,flag,NativeSite.word,NativeSite.rank,lt,small]
    intro bad; exact (show (0:Nat) ≠ 1 by decide) (Option.some.inj (zero.symm.trans bad)) |>.elim
  · intro j e hit; simp [Launch.initial,atEm] at hit

theorem recv_from {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {n d s e j} (atWait : atEm f.history j (k11RecvWaitEm n d s e)) :
    ∃ i a, i < j ∧ atEm f.history i (k11SendSetEm n d s a) ∧
      (∀ p, HB (launch g) f.history p i j) ∧
      ∀ k o, i < k → k < j → f.history[k]? = some o → ∀ kind mode,
        o.access (flag n d s) kind mode → kind.writes = Bool.true → False := by
  obtain ⟨i,a,hi,off⟩ := (flagFlow run n d s).reads j e atWait
  unfold atEm at hi
  have lt : i < j := by
    have len := (List.getElem?_eq_some_iff.mp (Option.bind_eq_some_iff.mp hi).choose_spec.1).1
    rw [List.length_take] at len; omega
  rw [List.getElem?_take_of_lt lt] at hi
  have window k o (after : i < k) (before : k < j) (hit : f.history[k]? = some o) :=
    off k o after ((List.getElem?_take_of_lt before).trans hit)
  refine ⟨i,a,lt,hi,fun p => ?_,window⟩
  have link : SyncEdge (launch g).reach p
      ((k11SendSetEm n d s a).actor,(k11SendSetEm n d s a).event)
      ((k11RecvWaitEm n d s e).actor,(k11RecvWaitEm n d s e).event) :=
    ⟨.word (flag n d s),.atomic .sys .release,.atomic .sys .acquire,rfl,rfl,rfl,rfl,trivial,trivial⟩
  exact link.hb_of_readsFrom hi atWait (c:=.word (flag n d s)) (m:=.atomic .sys .release) rfl
    ⟨lt,fun k o lo high hit kind mode acc wr => (window k o lo high hit kind mode acc wr).elim,
      by simp [Counter.IsBarrier]⟩

open private native_code from bench.dist.tutorials.T06.Proofs.HostShardStreamSound
open private find_event hb_path from bench.dist.tutorials.T06.Proofs.HostShardDelivery

def small (t : Fin 2) : Fin 128 := ⟨t,by omega⟩
def opened (n d s e : Fin 2) := acqEm (k11Lane (rankAt n d) e (small s)) (k11Start (rankAt n d) e) 1
def ended (n d s e : Fin 2) := relEm (k11Lane (rankAt n d) e (small s)) (k11Done (rankAt n d) e)
def available (n d s e : Fin 2) := (FullHost.k11Send (rankAt n d) e s).1

private theorem lane_log {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (n d s e : Fin 2) :
    events (k11Lane (rankAt n d) e (small s)) f.history <+:
      [(opened n d s e).event,(available n d s e).event,(k11SendSetEm n s d e).event,
        (k11RecvWaitEm n d s e).event,(k11RecvSetEm n d s e).event,
        (FullHost.k11Arrive (rankAt n d) e (small s)).1.event,
        (FullHost.k11Wait (rankAt n d) e (small s)).1.event,(ended n d s e).event] := by
  have hp := script_prefix (participants g (rankAt n d) e (small s)).1
    (native_code g (rankAt n d) e (small s)) run
  simpa [FullHost.roleGroups,FullHost.k11BodyGroups,small,s.isLt,logOf,
    FullHost.k11Send_snd_head,FullHost.k11Recv_snd_head,FullHost.k11Recv_fst,opened,ended,
    available] using hp

private theorem prior {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {j pre post} {x y : Emission} (hit : atEm f.history j x)
    (same : x.actor = y.actor) (both : events x.actor f.history <+: pre ++ x.event :: post)
    (unique : x.event ∉ pre) (ne : ∀ t, x.event ≠ .complete t)
    (early : y.event ∈ pre) :
    ∃ i, i < j ∧ atEm f.history i y := by
  have prev := earlier_log run both unique ne hit
  rw [same] at prev
  exact find_event run (prev.subset early)

private theorem recv_started {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {n d s e j} (atWait : atEm f.history j (k11RecvWaitEm n d s e)) :
    ∃ i, i < j ∧ atEm f.history i (opened n d s e) := by
  refine prior run atWait rfl (pre:=[(opened n d s e).event,(available n d s e).event,
    (k11SendSetEm n s d e).event]) (post:=[(k11RecvSetEm n d s e).event,
    (FullHost.k11Arrive (rankAt n d) e (small s)).1.event,
    (FullHost.k11Wait (rankAt n d) e (small s)).1.event,(ended n d s e).event])
    (lane_log run n d s e) ?_ (fun _ h => by cases h) (.head _)
  simp [k11RecvWaitEm,opened,acqEm,available,FullHost.k11Send,k11SendSetEm]

theorem send_started {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {n d s e j} (atSend : atEm f.history j (k11SendSetEm n d s e)) :
    ∃ i, i < j ∧ atEm f.history i (opened n s d e) := by
  refine prior run atSend rfl (pre:=[(opened n s d e).event,(available n s d e).event])
    (post:=[(k11RecvWaitEm n s d e).event,(k11RecvSetEm n s d e).event,
    (FullHost.k11Arrive (rankAt n s) e (small d)).1.event,
    (FullHost.k11Wait (rankAt n s) e (small d)).1.event,(ended n s d e).event])
    (lane_log run n s d e) ?_ (fun _ h => by cases h) (.head _)
  simp [opened,acqEm,available,FullHost.k11Send,k11SendSetEm]

theorem recv_ended {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {n d s e j} (atEnd : atEm f.history j (ended n d s e)) :
    ∃ i k, i < k ∧ k < j ∧ atEm f.history i (k11RecvWaitEm n d s e) ∧
      atEm f.history k (k11RecvSetEm n d s e) := by
  let first := [(opened n d s e).event,(available n d s e).event,
    (k11SendSetEm n s d e).event,(k11RecvWaitEm n d s e).event]
  let tail := [(FullHost.k11Arrive (rankAt n d) e (small s)).1.event,
    (FullHost.k11Wait (rankAt n d) e (small s)).1.event]
  have first_reset : ∃ k, k < j ∧ atEm f.history k (k11RecvSetEm n d s e) := by
    refine prior run atEnd rfl (pre:=first ++ [(k11RecvSetEm n d s e).event] ++ tail)
      (post:=[]) (lane_log run n d s e) ?_ (fun _ h => by cases h) (by simp)
    simp [first,tail,opened,acqEm,available,FullHost.k11Send,k11SendSetEm,k11RecvWaitEm,k11RecvSetEm,
      ended,relEm,FullHost.k11Arrive,FullHost.k11Wait]
  obtain ⟨k,kj,reset⟩ := first_reset
  have first_wait : ∃ i, i < k ∧ atEm f.history i (k11RecvWaitEm n d s e) := by
    refine prior run reset rfl (pre:=first) (post:=tail ++ [(ended n d s e).event])
      (lane_log run n d s e) ?_ (fun _ h => by cases h) (by simp [first])
    simp [first,opened,acqEm,available,FullHost.k11Send,k11SendSetEm,k11RecvWaitEm,k11RecvSetEm]
  obtain ⟨i,ik,wait⟩ := first_wait
  exact ⟨i,k,ik,kj,wait,reset⟩

private theorem no_repeat {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    {n d s e i j} (before : i < j)
    (first : atEm f.history i (k11SendSetEm n d s e))
    (second : atEm f.history j (k11SendSetEm n d s e)) : False := by
  let a := (k11SendSetEm n d s e).actor
  let val := (k11SendSetEm n d s e).event
  have one : (events a f.history).count val ≤ 1 := by
    apply le_trans (List.Sublist.count_le _ (lane_log run n s d e).sublist)
    simp [val,k11SendSetEm,opened,acqEm,available,FullHost.k11Send,k11RecvWaitEm,k11RecvSetEm,
      FullHost.k11Arrive,FullHost.k11Wait,ended,relEm]
  have issued {k} (hit : atEm f.history k (k11SendSetEm n d s e)) :
      ∃ x : Emission, f.history[k]? = some (.issued a x) ∧ x.event = val := by
    obtain ⟨o,ho,ev⟩ := Option.bind_eq_some_iff.mp hit
    cases o with
    | segment | delivered => cases ev
    | issued b x =>
      have own : x.actor = b := ownership run _ (List.mem_of_getElem? ho) _ rfl
      obtain ⟨actor,ev⟩ := Prod.mk.inj (Option.some.inj ev)
      have same : b = a := own.symm.trans actor
      rw [same] at ho
      exact ⟨x,ho,ev⟩
  obtain ⟨x,hx,evx⟩ := issued first
  obtain ⟨y,hy,evy⟩ := issued second
  have earlier : val ∈ events a (f.history.take j) := by
    exact List.mem_filterMap.mpr ⟨_,List.mem_of_getElem? ((List.getElem?_take_of_lt before).trans hx),
      by simp [evx]⟩
  have pos := List.count_pos_iff.mpr earlier
  obtain ⟨lt,heq⟩ := List.getElem?_eq_some_iff.mp hy
  have split_ := List.take_append_drop j f.history
  rw [List.drop_eq_getElem_cons lt,heq] at split_
  rw [← split_] at one
  simp only [events,HostBarrier.agentEvents,List.filterMap_append,List.filterMap_cons,
    ↓reduceIte,List.count_append,List.count_cons,evy,beq_self_eq_true] at one pos
  omega

/-- Before any lane can observe the next generation of the flag, the
previous receiving lane has waited for and cleared the first generation. -/
theorem previous_reset {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {n d s j} (later : atEm f.history j (k11RecvWaitEm n d s 1)) :
    ∃ i k, i < k ∧ k < j ∧ atEm f.history i (k11RecvWaitEm n d s 0) ∧
      atEm f.history k (k11RecvSetEm n d s 0) := by
  let r := rankAt n d
  let a := main g r
  obtain ⟨v,vj,entry⟩ := recv_started run later
  obtain ⟨u,rel,hb⟩ := handoff run (.start r 1) (b:=k11Lane r 1 (small s)) rfl (j:=v) entry
  have uv := (hb (flag n d s)).lt
  have old_wait : ∃ w, w < u ∧ atEm f.history w (acqEm a (k11Done r 0) 128) := by
    have log_ := script_prefix (hosts g r).1 (hosts g r).2.1 run
    refine prior run (x:=relEm a (k11Start r 1)) rel rfl
      (pre:=[(relEm a (k11Start r 0)).event,(acqEm a (k11Done r 0) 128).event])
      (post:=[(acqEm a (k11Done r 1) 128).event]) log_ ?_ (fun _ h => by cases h) (by simp)
    simp [k11Start,acqEm,relEm]
  obtain ⟨w,wu,oldWait⟩ := old_wait
  obtain ⟨z,oldEnd,oldHB⟩ := handoff run (.returned r 0 (small s)) (b:=a) rfl (j:=w) oldWait
  have zw := (oldHB (flag n d s)).lt
  obtain ⟨i,k,ik,kz,wait,reset⟩ := recv_ended run (n:=n) (d:=d) (s:=s) (e:=0) (j:=z) oldEnd
  exact ⟨i,k,ik,by omega,wait,reset⟩


private theorem earlier_send {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {n d s j} (later : atEm f.history j (k11SendSetEm n d s 1)) :
    ∃ i, i < j ∧ atEm f.history i (k11SendSetEm n d s 0) := by
  let r := rankAt n s
  let a := main g r
  obtain ⟨v,vj,entry⟩ := send_started run later
  obtain ⟨u,rel,hb⟩ := handoff run (.start r 1) (b:=k11Lane r 1 (small d)) rfl (j:=v) entry
  have uv := (hb (flag n d s)).lt
  have old_wait : ∃ w, w < u ∧ atEm f.history w (acqEm a (k11Done r 0) 128) := by
    have log_ := script_prefix (hosts g r).1 (hosts g r).2.1 run
    refine prior run (x:=relEm a (k11Start r 1)) rel rfl
      (pre:=[(relEm a (k11Start r 0)).event,(acqEm a (k11Done r 0) 128).event])
      (post:=[(acqEm a (k11Done r 1) 128).event]) log_ ?_ (fun _ h => by cases h) (by simp)
    simp [k11Start,acqEm,relEm]
  obtain ⟨w,wu,oldWait⟩ := old_wait
  obtain ⟨z,oldEnd,oldHB⟩ := handoff run (.returned r 0 (small d)) (b:=a) rfl (j:=w) oldWait
  have zw := (oldHB (flag n d s)).lt
  obtain ⟨i,k,ik,kz,wait,_⟩ := recv_ended run (n:=n) (d:=s) (s:=d) (e:=0) (j:=z) oldEnd
  have sent : ∃ h, h < i ∧ atEm f.history h (k11SendSetEm n d s 0) := by
    refine prior run wait rfl (pre:=[(opened n s d 0).event,(available n s d 0).event,
      (k11SendSetEm n d s 0).event]) (post:=[(k11RecvSetEm n s d 0).event,
      (FullHost.k11Arrive (rankAt n s) 0 (small d)).1.event,
      (FullHost.k11Wait (rankAt n s) 0 (small d)).1.event,(ended n s d 0).event])
      (lane_log run n s d 0) ?_ (fun _ h => by cases h) (by simp)
    simp [k11RecvWaitEm,opened,acqEm,available,FullHost.k11Send,k11SendSetEm]
  obtain ⟨h,hi,sent0⟩ := sent
  exact ⟨h,by omega,sent0⟩

/-- A reset between the two receive waits rules out a stale publication.
The second receive takes its value from the second sender invocation. -/
theorem second_round {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {n d s j} (later : atEm f.history j (k11RecvWaitEm n d s 1)) :
    ∃ i, atEm f.history i (k11SendSetEm n d s 1) ∧ ∀ p, HB (launch g) f.history p i j := by
  obtain ⟨w,k,wk,kj,first,reset⟩ := previous_reset run later
  obtain ⟨z,b,zw,old,_,_⟩ := recv_from run first
  obtain ⟨i,a,ij,send,hb,off⟩ := recv_from run later
  have ki : k < i := by
    obtain ⟨o,ho,ev⟩ := Option.bind_eq_some_iff.mp reset
    rcases lt_trichotomy k i with lt|eq|gt
    · exact lt
    · subst k
      unfold atEm at send
      rw [ho] at send
      cases (Prod.mk.inj (Option.some.inj (ev.symm.trans send))).2
    · have acc : o.access (flag n d s) .store (.atomic .sys .relaxed) := by
        cases o with
        | segment | delivered => cases ev
        | issued _ x =>
          change (_,_,_) ∈ x.event.accesses
          rw [(Prod.mk.inj (Option.some.inj ev)).2]
          exact .head _
      exact (off _ _ gt kj ho _ _ acc rfl).elim
  have diff : a ≠ b := by
    intro eq
    subst b
    exact no_repeat run (by omega) old send
  fin_cases a
  · fin_cases b
    · exact (diff rfl).elim
    · obtain ⟨h,hz,sent⟩ := earlier_send run old
      exact (no_repeat run (i:=h) (j:=i) (by omega) sent send).elim
  · exact ⟨_,send,hb⟩

#axiomsClean recv_from
#print_trust_assumptions recv_from
#axiomsClean send_started
#print_trust_assumptions send_started
#axiomsClean recv_ended
#print_trust_assumptions recv_ended
#axiomsClean previous_reset
#print_trust_assumptions previous_reset
#axiomsClean second_round
#print_trust_assumptions second_round
end VeriTile.Bench.T06.HostShard.Stream
