import bench.dist.tutorials.T05.Proofs.K10StepBound
import tests.lean.dist.Tutorial05Fault
import tests.lean.dist.Tutorial05WholeOrder

/-! #1786. Deadlock freedom of the default-grid T05 K10 launch.
In an execution with no enabled choice, copy publication forces each
active sender through its CAS. Each receiver then sees the transposed
sender's flag. Both the CTA join and the stream join count every physical
lane, including lanes outside the rank set. -/

namespace VeriTile.Bench.T05.K10
open VeriTile.Dist VeriTile.Tests.T05Pilot VeriTile.Tests.T05Pilot.Whole
open VeriTile.Tests.E2ReadsFromDetermined
open private groupCounter ctrl zero from tests.lean.dist.Tutorial05Fault
open private flagWrite preWrite signal from tests.lean.dist.Tutorial05Flags
open private recorded_length hits hits_arrival from tests.lean.dist.Tutorial05Milestones

variable {n lanes rows cols : Nat} {w : CellWrites} {s : DistState} {cs : Schedule}
  {f : Config Nat} {x : RankTensor n (Fin (n*rows) × Fin cols)}

/-- Only the head of a single wait or CAS pair can be blocked. -/
private theorem blocked_head {l : Launch Nat} {a h t} (cas : CASGroup h t)
    (pend : f.pending = []) (stuck : BlockedGroup l a f.toMachine (h :: t)) :
    ∃ c cmp target mode v, h.event = .wait c cmp target mode ∧
      f.count? l.initialCount c = some v ∧ ¬ cmp.holds v target := by
  obtain ⟨pre,z,post,m,vs,eq,fire,_,_,wait⟩ := stuck
  cases pre with
  | nil =>
    cases fire
    cases eq
    rcases wait with fence | ⟨c,cmp,k,o,v,_,ev,read,bad⟩
    · simp [PendingFence,pend] at fence
    exact ⟨_,_,_,_,_,ev,read,bad⟩
  | cons y ys =>
    rcases cas with rfl | ⟨b,p,e,v,sc,ro,wo,rfl,rfl,_,_⟩
    · simp at eq
    cases ys with
    | cons => simp at eq
    | nil =>
      simp only [List.cons_append,List.nil_append,List.cons.injEq] at eq
      obtain ⟨rfl,rfl,rfl⟩ := eq
      cases fire with
      | cons _ _ _ hd tail =>
        cases hd
        cases tail
        simp [PendingFence,pend] at wait

private def seen (a : Agent) (e : Emission) (hist : History) :=
  Occurrence.issued a e ∈ hist

private theorem seen_iff (a : Agent) (e : Emission) (hist : History) :
    seen a e hist ↔ Occurrence.issued a e ∈ filterA a (hist.map erase) := by
  simp only [seen,filterA,List.mem_filter,List.mem_map]
  constructor
  · exact fun hx => ⟨⟨_,hx,rfl⟩,by simp [Occurrence.program?]⟩
  · rintro ⟨⟨z,hz,eq⟩,_⟩
    cases z <;> cases eq
    exact hz

private def Stalled (f : Config Nat) (role : Role n lanes rows cols) : Prop :=
  ∃ i h t c cmp k m, (role.groups Bool.true)[i]? = some (h,t) ∧
    filterA role.owner (f.history.map erase) =
      logUpTo role.owner (role.groups Bool.true) i ++ [segOf role.owner] ∧
    h.event = .wait c cmp k m ∧ ¬ cmp.holds (recorded c f.history) k

private theorem terminalRole (init : Initial x s) (fit : n ≤ lanes)
    (run : Run (launch Bool.true n lanes rows cols w)
      ((launch Bool.true n lanes rows cols w).initial s) cs f)
    (terminal : ∀ c u, ¬ step (launch Bool.true n lanes rows cols w) f c u)
    (role : Role n lanes rows cols) :
    f.pc role.owner = none ∨ Stalled f role := by
  have nf := Progress.noFault init (fun prev => copyBeforeTile init fit prev) run
  have H := reachableShape run
  have log := H.log role.owner
  cases pc : f.pc role.owner with
  | none => exact Or.inl rfl
  | some cur =>
    right
    have notStep : ¬ ∃ u, step (launch Bool.true n lanes rows cols w) f (.agent role.owner) u :=
      fun ⟨u,h⟩ => terminal _ u h
    cases cur with
    | ready k => exact (nf (.inl ⟨_,_,pc,notStep,trivial⟩)).elim
    | waiting h t k =>
      have stuck : BlockedGroup (launch Bool.true n lanes rows cols w) role.owner
          f.toMachine (h::t) := by
        by_contra notBlocked
        exact nf (.inl ⟨_,_,pc,notStep,fun h => notBlocked h.2⟩)
      rw [pc] at log
      obtain ⟨gs,i,hg,atG,_,elems⟩ := log
      simp [script] at hg
      subst gs
      have mem := List.mem_of_getElem? atG
      obtain ⟨c,cmp,target,mode,v,ev,read,bad⟩ :=
        blocked_head (role.good Bool.true _ mem).1 H.pending stuck
      obtain ⟨d,hd,sc⟩ := groupCounter role _ mem h (List.mem_cons_self)
      rw [ev] at hd
      have same : c = d := Option.some.inj hd
      subst d
      have trackedNow := (history_clock run (ctrl sc) (zero init sc)).now
      have eq := Option.some.inj (read.symm.trans trackedNow)
      exact ⟨i,h,t,c,cmp,target,mode,atG,elems,ev,eq ▸ bad⟩

private theorem recorded_other {c : Counter} (hist : History) {z : Occurrence}
    (different : ∀ b, signal z = some b → b.counter ≠ c) :
    recorded c (hist ++ [z]) = recorded c hist := by
  cases he : z.event? with
  | none => simp [recorded,he]
  | some ae =>
    cases hb : ae.2.bump? with
    | none => simp [recorded,Counter.value,he,hb]
    | some b =>
      have diff := different b (by simp [signal,he,hb])
      simp [recorded,Counter.value,he,hb,diff]

private theorem copyReady (H : Shape Bool.true n lanes rows cols f) (r : Fin n)
    (done : f.pc (Stream.host r) = none) :
    1 ≤ recorded (Stream.streamCounter r Bool.false) f.history := by
  let marker := Stream.streamCounter r Bool.false
  let x := Occurrence.issued (Stream.host r) (give (Stream.host r) marker .gpu)
  have has : x ∈ f.history := by
    apply (seen_iff _ _ _).mpr
    have log := H.log (Role.copy r : Role n lanes rows cols).owner
    rw [show (Role.copy r : Role n lanes rows cols).owner = Stream.host r from rfl,done] at log
    have dec := decode_owner (Role.copy r : Role n lanes rows cols)
    simp only [AgentLog,script,← show (Role.copy r : Role n lanes rows cols).owner = Stream.host r from rfl,dec,
      Option.map_some] at log
    change x ∈ filterA (Role.copy r : Role n lanes rows cols).owner _
    rw [log]
    exact List.mem_cons_of_mem _ (List.mem_cons_self)
  suffices ∀ h : History, h ⊆ f.history → x ∈ h → 1 ≤ recorded marker h from
    this _ (fun _ he => he) has
  intro h
  induction h using List.reverseRecOn with
  | nil => simp
  | append_singleton h z ih =>
    intro sub mem
    by_cases hz : z = x
    · subst z
      rw [recorded_bump _ ⟨marker,.add,1,.atomic .gpu .release⟩ _ _ _ rfl]
      simp [SignalOp.apply]
    · rw [recorded_other h]
      · exact ih (fun _ he => sub (List.mem_append_left _ he))
          ((List.mem_append.mp mem).resolve_right (by simpa using Ne.symm hz))
      · intro b write eq
        obtain ⟨i,atZ⟩ := exists_index (sub (List.mem_append_right h (List.mem_singleton_self z)))
        exact hz (preWrite H atZ write eq)

/-- A flag is zero before its only possible send. Once sent, it remains
one until the matching receiver issues the reset in its own CAS pair. -/
private theorem flagValue (H : Shape Bool.true n lanes rows cols f) (dst src : Nat) :
    (¬ seen (Stream.lane src dst) (s1 src dst) f.history →
      recorded (.word (flag dst src)) f.history = 0) ∧
    (seen (Stream.lane src dst) (s1 src dst) f.history →
      ¬ seen (Stream.lane dst src) (s0 dst src) f.history →
      recorded (.word (flag dst src)) f.history = 1) := by
  let a := Occurrence.issued (Stream.lane src dst) (s1 src dst)
  let b := Occurrence.issued (Stream.lane dst src) (s0 dst src)
  let c := Counter.word (flag dst src)
  suffices ∀ h : History, h ⊆ f.history →
      (a ∉ h → recorded c h = 0) ∧ (a ∈ h → b ∉ h → recorded c h = 1) from
    this _ (fun _ he => he)
  intro h
  induction h using List.reverseRecOn with
  | nil => exact fun _ => ⟨fun _ => rfl,fun he => by cases he⟩
  | append_singleton h z ih =>
    intro sub
    by_cases ha : z = a
    · subst z
      rw [recorded_bump _ ⟨c,.set,1,sysM .release⟩ _ _ _ rfl]
      simp [SignalOp.apply]
    by_cases hb : z = b
    · subst z
      rw [recorded_bump _ ⟨c,.set,0,sysM .relaxed⟩ _ _ _ rfl]
      simp [SignalOp.apply]
    rw [recorded_other h]
    · simpa [Ne.symm ha,Ne.symm hb] using ih (fun _ he => sub (List.mem_append_left _ he))
    · intro bump write eq
      obtain ⟨i,atZ⟩ := exists_index (sub (List.mem_append_right h (List.mem_singleton_self z)))
      exact (flagWrite H atZ write eq).elim ha hb

private theorem joinReady (H : Shape Bool.true n lanes rows cols f) (r : Fin n) (post : Bool)
    (arrived : ∀ t : Fin lanes, arrival r t post ∈ f.history) :
    lanes ≤ recorded (joinCounter r post) f.history := by
  rw [recorded_length H r post (fun _ he => he)]
  let table := (List.finRange lanes).map (fun t : Fin lanes => arrival r t post)
  have nd : table.Nodup := by
    apply List.Nodup.map _ (List.nodup_finRange lanes)
    intro i j eq
    exact Fin.ext (by simpa [Stream.lane] using (Occurrence.issued.inj eq).1)
  have sub : table ⊆ f.history.filter (hits r post) := by
    intro z hz
    obtain ⟨t,_,rfl⟩ := List.mem_map.mp hz
    exact List.mem_filter.mpr ⟨arrived t,hits_arrival _ _ _⟩
  simpa [table] using (nd.subperm sub).length_le


private theorem finished_log (H : Shape Bool.true n lanes rows cols f)
    (role : Role n lanes rows cols) (hd : f.pc role.owner = none) :
    filterA role.owner (f.history.map erase) = fullLog role.owner (role.groups Bool.true) := by
  have L := H.log role.owner
  rw [hd] at L
  simpa only [AgentLog,script,decode_owner,Option.map_some] using L

private theorem copy_done (r : Fin n) :
    ¬ Stalled f (Role.copy r : Role n lanes rows cols) := by
  rintro ⟨i,h,t,c,cmp,k,m,idx,_,ev,_⟩
  have b : i < 1 := (List.getElem?_eq_some_iff.mp idx).1
  have : i = 0 := by omega
  subst i
  cases idx
  cases ev

private theorem stalled_lane (H : Shape Bool.true n lanes rows cols f) (r : Fin n) (t : Fin lanes)
    (pre : 1 ≤ recorded (Stream.streamCounter r Bool.false) f.history)
    (stall : Stalled f (Role.lane r t : Role n lanes rows cols)) :
    (t.val < n ∧ seen (Stream.lane r t) (s1 r t) f.history ∧
      ¬ seen (Stream.lane r t) (s0 r t) f.history ∧ recorded (.word (flag r t)) f.history ≠ 1) ∨
    (arrival r t Bool.false ∈ f.history ∧ (t.val < n → seen (Stream.lane r t) (s1 r t) f.history) ∧
      ¬ lanes ≤ recorded (phase r) f.history) := by
  obtain ⟨i,h,tail,c,cmp,k,m,idx,log,ev,bad⟩ := stall
  simp only [Role.owner] at log
  by_cases act : t.val < n
  · simp only [Role.groups,act,↓reduceIte,List.cons_append,List.nil_append] at idx log
    have b : i < 6 := (List.getElem?_eq_some_iff.mp idx).1
    interval_cases i <;> cases idx <;> cases ev
    · exact (bad pre).elim
    · have absent : ¬ seen (Stream.lane r t) (s1 r t) f.history := by
        rw [seen_iff,log]
        simp [logUpTo,groupLog,segOf,take,s1]
      exact (bad ((flagValue H t r).1 absent)).elim
    · refine .inl ⟨act,?_,?_,bad⟩
      · rw [seen_iff,log]
        simp [logUpTo,groupLog]
      · rw [seen_iff,log]
        simp [logUpTo,groupLog,segOf,take,s0,s1,w0]
    · refine .inr ⟨?_,fun _ => ?_,bad⟩
      · change seen (Stream.lane r t) (give (Stream.lane r t) (phase r) .cta) f.history
        rw [seen_iff,log]
        simp [logUpTo,groupLog]
      · rw [seen_iff,log]
        simp [logUpTo,groupLog]
  · simp only [Role.groups,act,↓reduceIte,List.cons_append,List.nil_append] at idx log
    have b : i < 4 := (List.getElem?_eq_some_iff.mp idx).1
    interval_cases i <;> cases idx <;> cases ev
    · exact (bad pre).elim
    · refine .inr ⟨?_,fun active => (act active).elim,bad⟩
      change seen (Stream.lane r t) (give (Stream.lane r t) (phase r) .cta) f.history
      rw [seen_iff,log]
      simp [logUpTo,groupLog]

private theorem lanes_done (H : Shape Bool.true n lanes rows cols f) (fit : n ≤ lanes)
    (allRoles : ∀ role : Role n lanes rows cols, f.pc role.owner = none ∨ Stalled f role)
    (r : Fin n) (t : Fin lanes) : f.pc (Stream.lane r t) = none := by
  have lane (a : Fin n) (b : Fin lanes) := (allRoles (.lane a b)).imp_right
    (stalled_lane H a b (copyReady H a ((allRoles (.copy a)).resolve_right (copy_done a))))
  have sent (a : Fin n) (b : Fin lanes) (active : b.val < n) :
      seen (Stream.lane a b) (s1 a b) f.history := by
    rcases lane a b with done | recv | join
    · have L := finished_log H (.lane a b) done
      simp only [Role.owner] at L
      rw [seen_iff,L]
      simp [fullLog,logUpTo,groupLog,Role.groups,active]
    · exact recv.2.1
    · exact join.2.1 active
  have afterReceive (a : Fin n) (b : Fin lanes) : f.pc (Stream.lane a b) = none ∨
      (arrival a b Bool.false ∈ f.history ∧ ¬ lanes ≤ recorded (phase a) f.history) := by
    rcases lane a b with done | ⟨hb,_,noReset,bad⟩ | join
    · exact .inl done
    · exact (bad ((flagValue H a b).2
        (sent ⟨b.val,hb⟩ ⟨a.val,a.isLt.trans_le fit⟩ a.isLt) noReset)).elim
    · exact .inr ⟨join.1,join.2.2⟩
  rcases afterReceive r t with done | ⟨_,bad⟩
  · exact done
  exfalso
  apply bad
  apply joinReady H r Bool.false
  intro u
  rcases afterReceive r u with done | ⟨arrived,_⟩
  · have L := finished_log H (.lane r u) done
    simp only [Role.owner] at L
    change seen (Stream.lane r u) (give (Stream.lane r u) (phase r) .cta) f.history
    rw [seen_iff,L]
    by_cases active : u.val < n <;> simp [fullLog,logUpTo,groupLog,Role.groups,active]
  · exact arrived

private theorem tile_ready (H : Shape Bool.true n lanes rows cols f)
    (done : ∀ r : Fin n, ∀ t : Fin lanes, f.pc (Stream.lane r t) = none)
    (r : Fin n) (b : Fin (tiles rows cols)) :
    ¬ Stalled f (Role.tile r b : Role n lanes rows cols) := by
  rintro ⟨i,h,t,c,cmp,k,m,idx,_,ev,bad⟩
  have bound : i < 1 := (List.getElem?_eq_some_iff.mp idx).1
  have : i = 0 := by omega
  subst i
  cases idx
  cases ev
  apply bad
  apply joinReady H r Bool.true
  intro u
  have L := finished_log H (.lane r u) (done r u)
  simp only [Role.owner] at L
  change seen (Stream.lane r u)
    (give (Stream.lane r u) (Stream.streamCounter r Bool.true) .gpu) f.history
  rw [seen_iff,L]
  by_cases active : u.val < n <;> simp [fullLog,logUpTo,groupLog,Role.groups,active]

private theorem pilot_terminal (init : Initial x s) (fit : n ≤ lanes)
    (run : Run (launch Bool.true n lanes rows cols w)
      ((launch Bool.true n lanes rows cols w).initial s) cs f)
    (terminal : ∀ c u, ¬ step (launch Bool.true n lanes rows cols w) f c u) : Complete f := by
  have H := reachableShape run
  have allRoles := terminalRole init fit run terminal
  have done := lanes_done H fit allRoles
  refine ⟨?_,by simp [H.pending]⟩
  intro a
  cases dec : decode n lanes rows cols a with
  | some role =>
    rw [← owner_of_decode dec]
    cases role with
    | copy r => exact (allRoles (.copy r)).resolve_right (copy_done r)
    | lane r t => exact done r t
    | tile r b => exact (allRoles (.tile r b)).resolve_right (tile_ready H done r b)
  | none =>
    have log := H.log a
    cases hp : f.pc a with
    | none => rfl
    | some cur =>
      rw [hp] at log
      cases cur <;> simp [AgentLog,script,dec] at log

open private forward_step from bench.dist.tutorials.T05.Proofs.PhysicalRuns

/-- Every reachable prefix of the initialized K10 source launch on its
default grid extends to a complete run. No scheduling fairness or
additional progress assumption is needed. -/
theorem source_can_complete_from_every_prefix (init : Initial x s) (fit : n ≤ lanes) :
    CanCompleteFromEveryPrefix (SourceSegment.sourceLaunch n lanes rows cols w) s := by
  apply canComplete_of_bounded (n * (3 + 3 * tiles rows cols + 9 * lanes + 4 * n))
    (fun _ _ run => source_steps fit run)
  intro sched z run terminal
  rw [SourceSegment.sourceLaunch_eq] at run terminal
  obtain ⟨p,pilot,h⟩ := Aligned.Physical.run_to_pilot run
  apply h.complete_iff.mp
  apply pilot_terminal init fit pilot
  intro c u st
  obtain ⟨v,moved,_⟩ := forward_step pilot h st
  exact terminal c v moved

#axiomsClean blocked_head
#print_trust_assumptions blocked_head
#axiomsClean seen_iff
#print_trust_assumptions seen_iff
#axiomsClean terminalRole
#print_trust_assumptions terminalRole
#axiomsClean recorded_other
#print_trust_assumptions recorded_other
#axiomsClean copyReady
#print_trust_assumptions copyReady
#axiomsClean flagValue
#print_trust_assumptions flagValue
#axiomsClean joinReady
#print_trust_assumptions joinReady
#axiomsClean finished_log
#print_trust_assumptions finished_log
#axiomsClean copy_done
#print_trust_assumptions copy_done
#axiomsClean stalled_lane
#print_trust_assumptions stalled_lane
#axiomsClean lanes_done
#print_trust_assumptions lanes_done
#axiomsClean tile_ready
#print_trust_assumptions tile_ready
#axiomsClean pilot_terminal
#print_trust_assumptions pilot_terminal
#axiomsClean source_can_complete_from_every_prefix
#print_trust_assumptions source_can_complete_from_every_prefix

end VeriTile.Bench.T05.K10
