import bench.dist.tutorials.T06.Proofs.HostShardProgress
import bench.dist.tutorials.T06.Proofs.FullHostNegative
import bench.dist.tutorials.T06.Proofs.WholeGridNegative

/-! Hold back all deliveries and remove the §5.9 barrier at T06:398.
The local copy still precedes the reader marker. A nonzero reader CTA
becomes ready while its input slice is in flight, which is a signed
ready-cursor fault. No read from an in-flight address is executed. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton
open FullHost (k11Lane redDone relEm acqEm)
open WholeGrid (numReaders marker)
open private FullHostNegative.step_idle_emit FullHostNegative.step_fire_single
  from bench.dist.tutorials.T06.Proofs.FullHostNegative
open private find_event from bench.dist.tutorials.T06.Proofs.HostShardDelivery
open Classical
noncomputable section

/-- Retain the copy join and stream handoff, deleting exactly the four
completion waits, the arrival and the rendezvous wait at each proxy. -/
def eraseWorld (g : Shape) : Launch Nat :=
  {launch g with
   program := fun a =>
    if h : ∃ r, a = barrier g r then
      path (fun _ => WholeGrid.idle a)
        [(acqEm a (redDone h.choose) 1,[]), (relEm a (marker h.choose),[])]
    else (launch g).program a}

private theorem world_code (g : Shape) (r : Fin 4) :
    (eraseWorld g).program (barrier g r) =
      path (fun _ => WholeGrid.idle (barrier g r))
        [(acqEm (barrier g r) (redDone r) 1,[]), (relEm (barrier g r) (marker r),[])] := by
  have h : ∃ q, barrier g r = barrier g q := ⟨r,rfl⟩
  have eq : r = h.choose := WholeGrid.proxy_inj h.choose_spec
  simp only [eraseWorld,dif_pos h,← eq]

private theorem off_proxy {g a} (w : Progress.Worker g a) (r) : a ≠ barrier g r := by
  cases w with
  | lane => intro eq; cases eq
  | send => exact (WholeGrid.proxy_ne_sender _ _ _ r _).symm
  | scatter | reduction => simp [main,reduce,barrier,WholeGrid.proxy,pid]

private theorem replay_group {g a m es f vs} (fg : FireGroup (launch g) a m es f vs) :
    FireGroup (eraseWorld g) a m es f vs := by
  induction fg with
  | nil => exact .nil _
  | cons acc free ord fire _ ih =>
    refine .cons acc free ord ?_ ih
    cases fire with
    | load a p m => exact .load a p m
    | store a p m v => exact .store a p m v
    | update a p m next => exact .update a p m next
    | discardAdd a p old delta m read => exact .discardAdd a p old delta m read
    | initiate a t len => exact .initiate a t len
    | bump a b old read => exact .bump a b old read
    | wait a c cmp n m val read en => exact .wait a c cmp n m val read en
    | fence a m => exact .fence a m

private theorem replay_step {g a s t} (w : Progress.Worker g a)
    (st : step (launch g) s (.agent a) t) : step (eraseWorld g) s (.agent a) t := by
  have same : (launch g).program a = (eraseWorld g).program a := by
    simp only [eraseWorld,dif_neg (show ¬ ∃ r, a = barrier g r from
      fun ⟨r,h⟩ => off_proxy w r h)]
  cases st with
  | segment pos code own acc ok =>
    rw [same] at code ⊢
    exact .segment pos code own acc ok
  | fire pos own fg => exact .fire pos own (replay_group fg)

private def Only (g : Shape) (cs : Schedule) :=
  ∀ d ∈ cs, ∃ a, d = Choice.agent a ∧ Progress.Worker g a

private theorem replay {g s cs f} (run : Run (launch g) s cs f) (only : Only g cs) :
    Run (eraseWorld g) s cs f ∧
    (∀ a, (∀ _ : Progress.Worker g a, False) → f.pc a = s.pc a) ∧
    (∀ a t i, Occurrence.delivered a t i ∈ f.history → Occurrence.delivered a t i ∈ s.history) := by
  induction run with
  | nil => exact ⟨.nil _, fun _ _ => rfl,fun _ _ _ => id⟩
  | cons st _ ih =>
    obtain ⟨a,rfl,w⟩ := only _ (.head _)
    obtain ⟨r,pc,old⟩ := ih (fun d h => only d (.tail _ h))
    refine ⟨.cons (replay_step w st) r, ?_, ?_⟩
    · intro b off
      have ne : b ≠ a := by rintro rfl; exact off w
      rw [pc b off]
      cases st <;> exact Function.update_of_ne ne _ _
    · intro b t i hit
      have prev := old _ _ _ hit
      cases st with
      | segment =>
        rcases List.mem_append.mp prev with left|right
        · exact left
        · cases List.mem_singleton.mp right
      | fire _ _ fg =>
        rw [Shape.fireHistory fg] at prev
        rcases List.mem_append.mp prev with left|right
        · exact left
        · obtain ⟨_,_,bad⟩ := List.mem_map.mp right
          cases bad

private theorem busy {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (none_ : ∀ a t i, Occurrence.delivered a t i ∈ f.history → False)
    (r : Fin 4) (sent : .initiate (Shard.packet r g.size) ∈ events (Shard.sender r) f.history)
    (j : Fin g.size) : InFlight f.trace (Shard.dest r g.size j) := by
  let t := Shard.packet r g.size
  have pos : 0 < f.trace.countP (fun x => x.2 = .initiate t) := by
    obtain ⟨_,_,at_⟩ := find_event run (j:=f.history.length) (a:=Shard.sender r)
      (e:=.initiate t) (by simpa [t] using sent)
    obtain ⟨o,ho,val⟩ := Option.bind_eq_some_iff.mp at_
    exact List.countP_pos_iff.mpr ⟨_,List.mem_filterMap.mpr ⟨o,List.mem_of_getElem? ho,val⟩,by simp⟩
  have zero : f.trace.countP (fun x => x.2 = .complete t) = 0 := by
    by_contra bad
    obtain ⟨⟨a,e⟩,mem,hit⟩ := List.countP_pos_iff.mp (Nat.pos_of_ne_zero bad)
    have eq : e = .complete t := of_decide_eq_true hit
    subst e
    obtain ⟨o,ho,val⟩ := List.mem_filterMap.mp mem
    obtain ⟨i,idx⟩ := List.mem_iff_getElem?.mp ho
    obtain ⟨k,done⟩ := completion_occurs run (i:=i) (by rw [idx]; exact val)
    exact none_ _ _ _ (List.mem_of_getElem? done)
  refine ⟨t, by simpa [Transfer.pending,zero] using pos,?_⟩
  rw [show t = Shard.packet r g.size from rfl, WholeGrid.packet_dst]
  exact List.mem_map.mpr ⟨j,List.mem_range.mpr j.isLt,rfl⟩

open VeriTile.Tests.E2ReadsFromDetermined (appendRuns')

private def tick (s : Config Nat) (a : Agent) (pc : Nat) (e : Emission) (m : DistState) :
    Config Nat :=
  { mem := m
    pending := s.pending
    history := s.history ++ [.segment a ∅ ∅] ++ [.issued a e]
    pc := Function.update s.pc a (some (.ready (pc + 1))) }

private theorem tick_run {l : Launch Nat} {s : Config Nat} {a : Agent} {pc : Nat}
    {e : Emission} {m : DistState} {p : Addr} {v : Nat}
    (ready : s.pc a = some (.ready pc))
    (idle : (l.program a).segment pc = WholeGrid.idle a)
    (next : (l.program a).next pc s.mem = .emitGroup e [] (fun _ => pc + 1))
    (acc : AccessibleAt l.symm a p) (free : ¬ InFlight s.trace p)
    (mode : e = acqEm a p 1 ∨ e = relEm a p)
    (fire : ∀ h, Fire l {s.toMachine with history := h} e m s.pending (some (.of .nat v))) :
    Run l s [.agent a,.agent a] (tick s a pc e m) ∧
    ∀ q, InFlight (tick s a pc e m).trace q ↔ InFlight s.trace q := by
  constructor
  · refine .cons (FullHostNegative.step_idle_emit ready idle next) ?_
    let mid : Config Nat := {s with
      history := s.history ++ [.segment a ∅ ∅]
      pc := Function.update s.pc a (some (.waiting e [] (fun _ => pc + 1)))}
    have midpc : mid.pc a = some (.waiting e [] (fun _ => pc + 1)) := Function.update_self ..
    have midtrace : mid.trace = s.trace := by simp [mid,Machine.trace,Occurrence.event?]
    have use : ∀ k q o, (k,q,o) ∈ e.event.accesses → q = p := by
      rcases mode with rfl|rfl <;> simp [acqEm,relEm,Event.accesses,Bump.accesses] <;> grind
    have actor : e.actor = a := by rcases mode with rfl|rfl <;> rfl
    have enter : e.event.AccessibleBy l.symm e.actor := by
      intro k q o mem
      rw [actor,use k q o mem]
      exact acc
    have ok : ∀ k q o, (k,q,o) ∈ e.event.accesses → ¬ InFlight mid.trace q := by
      intro k q o mem
      rw [midtrace,use k q o mem]
      exact free
    have clear : ¬ PendingFence mid.toMachine e := by
      rcases mode with rfl|rfl <;> simp [acqEm,relEm,PendingFence]
    have st := FullHostNegative.step_fire_single midpc actor enter ok clear (fire mid.history)
    refine .cons st ?_
    simp only [mid,tick,Function.update_idem]
    exact .nil _
  · intro q
    have same : ∀ t : Transfer, t.pending (tick s a pc e m).trace = t.pending s.trace := by
      intro t
      rcases mode with rfl|rfl <;>
        simp [tick,Machine.trace,Occurrence.event?,Transfer.pending,acqEm,relEm]
    simp only [InFlight,same]

private theorem reader_clear {g : Shape} (lt : 1 < numReaders g.tma g.rows g.cols) :
    ∀ _ : Progress.Worker g (ShardReaders.actor 0 1), False := by
  intro w
  have h : 1 < pid g := lt.trans_le (WholeGrid.proxyPid_ge_numReaders ..)
  generalize ha : ShardReaders.actor 0 1 = a at w
  cases w <;> simp [ShardReaders.actor,main,reduce,Shard.sender,k11Lane] at ha
  omega

/-- On a nonempty grid with a second reader CTA, removing the world join
allows that CTA to reach a segment fault before any K12 delivery. -/
theorem erased_world_fault (g : Shape) (x : WholeGrid.GlobalWords g.rows g.cols)
    (ambient : DistState) (j : Fin g.size) (lt : 1 < numReaders g.tma g.rows g.cols) :
    ∃ cs f, Run (eraseWorld g) ((eraseWorld g).initial (boot g x ambient)) cs f ∧
      Fault (eraseWorld g) f := by
  let a := barrier g 0
  let b := ShardReaders.actor 0 1
  let l := eraseWorld g
  obtain ⟨cs,s,run,only,pub⟩ := Progress.before_world g x ambient
  obtain ⟨past,pc,none_⟩ := replay run only
  obtain ⟨k,rd,ge⟩ := (pub 0).1
  have active := busy run (by intro u t i h; cases none_ u t i h)
    (ShardReaders.peer 0) (pub _).2 j
  have hpc : s.pc a = some (.ready 0) := by
    rw [pc a (fun w => off_proxy w 0 rfl)]
    simp only [Launch.initial,a,(proxy g 0).1,Option.map_some]
  have rb : s.pc b = some (.ready 0) := by
    rw [pc b (reader_clear lt)]
    simp only [Launch.initial,b,(reader g 0 1 (by decide) lt).1,Option.map_some]
  have ne : b ≠ a := (WholeGrid.proxy_ne_reader _ _ _ 0 0 lt).symm
  have prod : Producer g (marker 0) a := .released 0
  have old := (tallied run prod.marker (prod.zero x ambient)).count
  let n := (writers (marker 0) s.history).length
  have red := data_free run (a:=a) (p:=redDone 0) rfl (by decide)
  have mark := data_free run (a:=a) (p:=marker 0) rfl (by decide)
  have hear := data_free run (a:=b) (p:=marker 0) rfl (by decide)
  let s1 := tick s a 0 (acqEm a (redDone 0) 1) s.mem
  obtain ⟨one,same1⟩ := tick_run (l:=eraseWorld g) (v:=k) (m:=s.mem)
    (e:=acqEm a (redDone 0) 1) hpc
    (by rw [world_code];rfl) (by rw [world_code];rfl) red.1 red.2 (.inl rfl)
    (fun _ => .wait _ (.word (redDone 0)) _ _ _ k rd ge)
  let m2 := g.w.put s.mem (marker 0) (.of .nat (n+1))
  let s2 := tick s1 a 1 (relEm a (marker 0)) m2
  have pc1 : s1.pc a = some (.ready 1) := Function.update_self ..
  obtain ⟨two,same2⟩ := tick_run (l:=eraseWorld g) (v:=n) (m:=m2)
    (e:=relEm a (marker 0)) pc1
    (by rw [world_code];rfl) (by rw [world_code];rfl) mark.1
    (fun h => mark.2 ((same1 _).mp h)) (.inr rfl)
    (fun _ => .bump _ ⟨.word (marker 0),.add,1,.atomic .gpu .release⟩ n (fun _ => old))
  have pc2 : s2.pc b = some (.ready 0) := by
    simp only [s2,s1,tick,Function.update_of_ne ne,rb]
  have bc : l.program b = path (g.suffix.program b).segment [(acqEm b (marker 0) 1,[])] := by
    have notproxy : ¬ ∃ r, b = barrier g r := by
      rintro ⟨r,h⟩
      exact WholeGrid.proxy_ne_reader _ _ _ r 0 lt h.symm
    simp only [l,eraseWorld,dif_neg notproxy]
    exact positive_code g 0 1 (by decide) lt
  have script := WholeGrid.script_reader_pos g.tma g.rows g.cols 0 (pid:=1) (by decide) lt
  have idle : (l.program b).segment 0 = WholeGrid.idle b := by
    rw [bc]
    simp [ShardReaders.actor] at script
    simp [path,b,Shape.suffix,WholeGrid.launch,script,ShardReaders.actor]
  have now : (s2.mem.cell (marker 0)).readAs .nat = some (n+1) := by
    change ((g.w.put s.mem (marker 0) _).cell (marker 0)).readAs .nat = _
    rw [g.w.read_same];rfl
  let s3 := tick s2 b 0 (acqEm b (marker 0) 1) m2
  obtain ⟨three,same3⟩ := tick_run (l:=l) (v:=n+1) (m:=m2)
    (e:=acqEm b (marker 0) 1) pc2 idle (by rw [bc];rfl) hear.1
    (fun h => hear.2 ((same1 _).mp ((same2 _).mp h))) (.inl rfl)
    (fun _ => .wait _ (.word (marker 0)) _ _ _ (n+1) now (Nat.succ_pos _))
  have pc3 : s3.pc b = some (.ready 1) := by simp [s3,tick]
  refine ⟨_,s3,appendRuns' past (appendRuns' one (appendRuns' two three)),
    .inl ⟨b,_,pc3,?_,trivial⟩⟩
  rintro ⟨u,st⟩
  have code : (l.program b).segment 1 = ShardReaders.segment g.tma 0 g.rows g.cols 1 := by
    rw [bc]
    have hit := WholeGrid.actor_segment_eq g.tma g.rows g.cols g.w 0 lt
    rw [script] at hit
    exact hit
  cases st with
  | fire atPC => rw [pc3] at atPC;cases atPC
  | segment atPC eq _ ok =>
    rw [pc3] at atPC
    cases atPC
    rw [eq,code] at ok
    exact (ok _ (.inl ((WholeGrid.mem_reads_iff _ _ _).mpr (.inr ⟨j,rfl⟩)))).2
      ((same3 _).mpr ((same2 _).mpr ((same1 _).mpr active)))

#axiomsClean erased_world_fault
/--
info: Trust assumptions used by erased_world_fault:
  none
-/
#guard_msgs in
#print_trust_assumptions erased_world_fault

end
end VeriTile.Bench.T06.HostShard.Stream
