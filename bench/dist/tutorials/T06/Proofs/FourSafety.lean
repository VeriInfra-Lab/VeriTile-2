import bench.dist.tutorials.T06.Proofs.FourCompletion
import bench.dist.tutorials.T06.Proofs.PhaseSafety

namespace VeriTile.Bench.T06.FourStream
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16 WorldBarrier
open private role roles issuerRole proxyRole mapped embed group replay_step fire_at fired from bench.dist.tutorials.T06.Proofs.FourStream
open private events idle from bench.dist.tutorials.T06.Proofs.WorldRun
open private fireHistory from bench.dist.tutorials.T06.Proofs.CompletedEvents

private theorem original_emit (w : CellWrites) {a pc mem x xs k}
    (h : ((WorldBarrier.launch Bool.true w).program a).next pc mem = .emitGroup x xs k) :
    x.actor = a ∧ xs = [] := by
  cases h' : (events Bool.true a)[pc]? <;> simp [WorldBarrier.launch,h'] at h
  obtain ⟨rfl,rfl,_⟩ := h
  exact ⟨rfl,rfl⟩

private theorem own_emission (tma : Bool) (w : CellWrites) {a pc mem x xs k}
    (atNext : ((launch tma w).program a).next pc mem = .emitGroup x xs k) :
    x.actor = a ∧ xs = [] := by
  rcases roles a with ⟨r,rfl⟩ | ⟨r,rfl⟩ | na
  · by_cases special : pc = 1
    · simp [launch,issuerRole,special] at atNext
      obtain ⟨rfl,rfl,_⟩ := atNext; exact ⟨rfl,rfl⟩
    · exact original_emit w (by simpa [launch,issuerRole,special] using atNext)
  · by_cases special : pc = 6
    · simp [launch,proxyRole,special] at atNext
      obtain ⟨rfl,rfl,_⟩ := atNext; exact ⟨rfl,rfl⟩
    · exact original_emit w (by simpa [launch,proxyRole,special] using atNext)
  · exact original_emit w (by simpa [launch,na] using atNext)

private abbrev Owned (a : Agent) : Option (Cursor Nat) → Prop
  | some (.waiting x xs _) => x.actor = a ∧ xs = []
  | _ => True
private abbrev Paths (s : Config Nat) := (∀ a, Owned a (s.pc a)) ∧
  ∀ o ∈ s.history, ∀ a, o.program? = some a → o.owner = a

private theorem paths_step {tma w s f c} (paths : Paths s) (one : step (launch tma w) s c f) : Paths f := by
  cases one with
  | @segment a pc seg m atPC code owner acc ok =>
    constructor
    · intro b
      change Owned b (Function.update s.pc a _ b)
      by_cases eq : b = a
      · subst b; rw [Function.update_self]
        cases h : ((launch tma w).program a).next pc s.mem with
        | emitGroup x xs k => exact own_emission tma w h
        | finish => trivial
      · rw [Function.update_of_ne eq]; exact paths.1 _
    · intro o mem b prog
      obtain old | last := List.mem_append.mp mem
      · exact paths.2 _ old _ prog
      · simp only [List.mem_singleton] at last; subst o; exact Option.some.inj prog
  | @fire a x xs k m vs atPC owner grp =>
    obtain ⟨actor,rfl⟩ : x.actor = a ∧ xs = [] := by have h := paths.1 a; rw [atPC] at h; exact h
    constructor
    · intro b
      change Owned b (Function.update s.pc a _ b)
      by_cases eq : b = a
      · subst b; rw [Function.update_self]; trivial
      · rw [Function.update_of_ne eq]; exact paths.1 _
    · intro o mem b prog
      rw [fireHistory grp] at mem
      obtain old | last := List.mem_append.mp mem
      · exact paths.2 _ old _ prog
      · simp only [List.map_cons,List.map_nil,List.mem_singleton] at last
        subst o; exact actor.trans (Option.some.inj prog)
  | deliver =>
    refine ⟨paths.1,?_⟩
    intro o mem b prog
    obtain old | last := List.mem_append.mp mem
    · exact paths.2 _ old _ prog
    · simp only [List.mem_singleton] at last; subst o; cases prog

private theorem all_paths {tma w init cs f}
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) : Paths f := by
  have go {s f : Config Nat} {ys} (steps : Run (launch tma w) s ys f) (h : Paths s) : Paths f := by
    induction steps with
    | nil => exact h
    | cons one _ ih => exact ih (paths_step h one)
  apply go run
  constructor
  · intro a; simp only [Launch.initial]; cases (launch tma w).start a <;> trivial
  · simp [Launch.initial]

/-- #818 B: each rank's handoff appends the marker acquire to its CTA's K12 and
the marker release to its proxy's plan, after the GE4 wait. -/
private def extra (a : Agent) : List Event :=
  if h : a.rankOf < 4 then
    if a = issuer a.rankOf then [(book ⟨_, h⟩).acquire]
    else if a = proxy a.rankOf then [(book ⟨_, h⟩).release] else []
  else []

private theorem extended (tma : Bool) (w : CellWrites) : PlanExtension w extra (launch tma w) := by
  refine ⟨rfl, rfl, rfl, fun a e he => ?_, fun a pc m => ?_⟩
  · unfold extra at he
    split_ifs at he <;> simp only [List.mem_singleton, List.not_mem_nil] at he <;> subst he
    · exact .inr ⟨_, _, _, _, rfl, id⟩
    · exact .inl ⟨_, rfl, id⟩
  · rcases roles a with ⟨r, rfl⟩ | ⟨r, rfl⟩ | na
    · have ev : events Bool.true (issuer r) = [.initiate (transfer (issuer r).rankOf)] := by
        unfold events; rw [if_pos (by fin_cases r <;> rfl)]
      have ex : extra (issuer r) = [(book r).acquire] := by fin_cases r <;> rfl
      simp only [launch, issuerRole, WorldBarrier.launch, ev, ex]
      rcases pc with _ | _ | pc <;> simp [acquire]
    · have ev : events Bool.true (proxy r) = ranks.map waitFor ++ [WorldBarrier.arrive, waitAll] := by
        unfold events; rw [if_neg (by fin_cases r <;> decide)]; exact (plans r).1
      have ex : extra (proxy r) = [(book r).release] := by fin_cases r <;> rfl
      simp only [launch, proxyRole, WorldBarrier.launch, ev, ex]
      rcases pc with _ | _ | _ | _ | _ | _ | _ | pc <;> simp [release, ranks]
    · have ex : extra a = [] := by
        unfold extra
        split_ifs with h hi hp
        · rw [show a = issuer (⟨a.rankOf, h⟩ : Fin 4) from hi, issuerRole] at na; cases na
        · rw [show a = proxy (⟨a.rankOf, h⟩ : Fin 4) from hp, proxyRole] at na; cases na
        · rfl
        · rfl
      rw [ex, List.append_nil]; simp only [launch, na]; rfl

/-- All four quoted readers use their own rank's physical K13/K14 input and
output footprint. The four private stream handoffs retain signed actor and
program ownership along every execution prefix. -/
theorem stream_sound (tma : Bool) (w : CellWrites) : SoundLaunch (launch tma w) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := by
    intro a pc
    rcases roles a with ⟨r,rfl⟩ | ⟨r,rfl⟩ | na
    · by_cases h : pc = 2
      · simpa [launch,issuerRole,h] using FinalFour.footprint tma r
      · simpa [launch,issuerRole,h] using (WorldBarrier.phase_sound w).footprints (issuer r) pc
    · simpa [launch,proxyRole] using (WorldBarrier.phase_sound w).footprints (proxy r) pc
    · simpa [launch,na] using (WorldBarrier.phase_sound w).footprints a pc
  pidLength := (WorldBarrier.phase_sound w).pidLength
  groups := by
    intro a pc s x xs k h
    obtain ⟨owner,rfl⟩ := own_emission tma w h
    exact ⟨Or.inl rfl,by simpa [owner] using Tests.FetchAddObservation.own a⟩
  nestedPath := by
    intro s cs f run x hx y hy a px py
    rw [(all_paths run).2 _ hx _ px,(all_paths run).2 _ hy _ py]
    exact Or.inl (Tests.FetchAddObservation.own a)
  uniqueThreadPath := by
    intro s cs f run x hx y hy c g t ox oy a b px py
    exact ((all_paths run).2 x hx a px).symm.trans (ox.trans (oy.symm.trans ((all_paths run).2 y hy b py)))
  rosters := fun _ _ _ run => extension_rosters (extended tma w) run (all_paths run).2

#axiomsClean stream_sound
#print_trust_assumptions stream_sound
open private everyPayload from bench.dist.tutorials.T06.Proofs.PhysicalValues
open private fields from bench.dist.tutorials.T06.Proofs.BarrierSweep
open private balanced runBalance from bench.dist.tutorials.T06.CounterRuns

private theorem marker_free {w : CellWrites} {init : DistState} {cs s}
    (pre : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (r : Fin 4) : ¬ InFlight s.trace (marker r) := by
  intro ⟨t,live,hit⟩
  have bal := runBalance pre t (by simp [balanced,Launch.initial,Machine.trace])
  unfold balanced at bal
  unfold Transfer.pending at live
  have pos : 0 < s.pending.countP (fun o => o.transfer = t) := by omega
  obtain ⟨o,mem,eq⟩ := List.countP_pos_iff.mp pos
  have eq' : o.transfer = t := of_decide_eq_true eq
  obtain ⟨_,caps,_⟩ := everyPayload pre
  obtain ⟨q,tr,_⟩ := caps o mem
  rw [←eq',tr,(fields q).2.1,List.mem_singleton] at hit
  exact (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region hit)

private theorem blocked_old {tma w a s es} (blocked : BlockedGroup (WorldBarrier.launch Bool.true w) a s es) :
    BlockedGroup (launch tma w) a s es := by
  obtain ⟨pre,x,post,mid,vs,eq,steps,member⟩ := blocked
  exact ⟨pre,x,post,mid,vs,eq,group steps,member⟩

private theorem owns (a : Agent) {x : Emission} (own : x.actor = a) :
    ∀ y ∈ [x], y.actor.within a := by simpa [own] using Tests.FetchAddObservation.own a

private theorem one_enabled {l : Launch Nat} {s : Config Nat} {a x k}
    (pc : s.pc a = some (.waiting x [] k)) (own : x.actor = a)
    (access : x.event.AccessibleBy l.symm x.actor) (free : ∀ p, ¬ InFlight s.trace p)
    (empty : s.pending = []) {mem result} (fire : Fire l s.toMachine x mem s.pending result) :
    ∃ z, step l s (.agent a) z := by
  exact ⟨_,.fire pc (owns a own) (.cons access (fun _ p _ _ => free p)
    (by rintro (⟨tok,inside,_⟩ | ⟨_,tok,inside,_⟩) <;> simp [empty] at inside) fire (.nil _))⟩

private theorem acquire_access {symm} (r : Fin 4) : (acquire r).event.AccessibleBy symm (acquire r).actor := by
  intro k p mode mem
  change (k,p,mode) ∈ [(.load,marker r,.atomic .gpu .acquire)] at mem
  simp at mem; obtain ⟨_,rfl,_⟩ := mem; exact ⟨trivial,Or.inl rfl⟩

private theorem release_access {symm} (r : Fin 4) : (release r).event.AccessibleBy symm (release r).actor := by
  intro k p mode mem
  change (k,p,mode) ∈ [(.update,marker r,.atomic .gpu .release)] at mem
  simp at mem; obtain ⟨_,rfl,_⟩ := mem; exact ⟨trivial,Or.inl rfl⟩

private theorem zero_blocked (l : Launch Nat) (s : Config Nat) (r : Fin 4)
    (mark : (s.mem.cell (marker r)).readAs .nat = some 0) (free : ¬ InFlight s.trace (marker r)) :
    (∀ y ∈ [acquire r], y.actor.within (issuer r)) ∧ BlockedGroup l (issuer r) s.toMachine [acquire r] := by
  refine ⟨owns _ rfl,[],acquire r,[],s.toMachine,[],rfl,.nil _,acquire_access r,?_,Or.inr ?_⟩
  · intro k p mode mem
    change (k,p,mode) ∈ [(.load,marker r,.atomic .gpu .acquire)] at mem
    simp at mem; obtain ⟨_,rfl,_⟩ := mem; exact free
  · exact ⟨_,_,_,_,0,rfl,rfl,mark,(by decide : ¬ (1 ≤ 0))⟩

private theorem release_enabled (tma : Bool) (w : CellWrites) (s : Config Nat) (r : Fin 4) {k n}
    (pc : s.pc (proxy r) = some (.waiting (release r) [] k))
    (mark : (s.mem.cell (marker r)).readAs .nat = some n)
    (empty : s.pending = []) (free : ∀ p, ¬ InFlight s.trace p) :
    ∃ z, step (launch tma w) s (.agent (proxy r)) z :=
  one_enabled pc rfl (release_access r) free empty
    (Fire.bump _ ⟨.word (marker r),.add,1,.atomic .gpu .release⟩ n (fun _ => mark))

private theorem before_no_fault {w : CellWrites} {init : DistState} {cs s} (tma : Bool)
    (pre : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (zeros : ∀ r, (init.cell (marker r)).readAs .nat = some 0) : ¬ Fault (launch tma w) (embed s) := by
  rintro (⟨a,c,atPC,disabled,unblocked⟩ | pend)
  swap
  · obtain ⟨o, ho, bad⟩ := pend
    refine phase_no_fault pre (.inr ⟨o, ho, PendingFault.of_more_cursors (l := launch tma w) (u := embed s) rfl rfl rfl (fun a h => ?_) bad⟩)
    cases e : s.pc a <;> simp_all [embed, mapped]
  cases old : s.pc a with
  | some prev =>
    have eq : prev = c := Option.some.inj (by simpa [embed,old,mapped] using atPC)
    subst c
    apply phase_no_fault pre
    refine .inl ⟨a,prev,old,?_,?_⟩
    · rintro ⟨z,one⟩; exact disabled ⟨_,replay_step tma pre one⟩
    · cases prev with
      | ready => trivial
      | waiting => exact fun h => unblocked ⟨h.1,blocked_old h.2⟩
  | none =>
    obtain ⟨frame,_,_⟩ := everyPayload pre
    have mark (r : Fin 4) : (s.mem.cell (marker r)).readAs .nat = some 0 :=
      (congrArg (fun x => x.readAs .nat) (frame (marker r) (fun _ eq =>
        (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq)))).trans (zeros r)
    rcases roles a with ⟨r,rfl⟩ | ⟨r,rfl⟩ | na
    · have eq : Cursor.waiting (acquire r) [] (fun _ => 2) = c :=
        Option.some.inj (by simpa [embed,old,mapped,issuerRole] using atPC)
      subst c; exact unblocked (zero_blocked _ _ r (mark r) (marker_free pre r))
    · obtain ⟨i,ret⟩ := retired_return r pre old
      obtain ⟨empty,free⟩ := ReturnToReader.drained (r := r) pre ret
      exact disabled (release_enabled tma w (embed s) r (k := fun _ => 7) (by simp [embed,mapped,old,proxyRole]) (mark r) empty free)
    · simp [embed,mapped,old,na] at atPC

#axiomsClean before_no_fault

/-- A readable GE wait on an available cell either fires or is a legitimate
blocked group. This applies alike to delivery, team-return and stream markers. -/
private theorem ge_or_block {l : Launch Nat} {s : Config Nat} {a k} (c : Counter) (n : Nat) (mode : Mode)
    (pc : s.pc a = some (.waiting ⟨a,.wait c .ge n mode,.noValue⟩ [] k))
    (acc : (Event.wait c .ge n mode).AccessibleBy l.symm a)
    (free : ∀ p, ¬ InFlight s.trace p) (empty : s.pending = []) {actual}
    (mark : s.count? l.initialCount c = some actual) :
    (∃ next, step l s (.agent a) next) ∨
      (∀ y ∈ ([⟨a,.wait c .ge n mode,.noValue⟩] : List Emission), y.actor.within a) ∧
        BlockedGroup l a s.toMachine [⟨a,.wait c .ge n mode,.noValue⟩] := by
  by_cases enough : n ≤ actual
  · exact Or.inl (one_enabled pc rfl acc free empty (.wait _ _ _ _ _ actual mark enough))
  · exact Or.inr ⟨owns _ rfl,[],_,[],s.toMachine,[],rfl,.nil _,acc,fun _ p _ _ => free p,
      Or.inr ⟨_,_,_,_,actual,rfl,rfl,mark,enough⟩⟩

private theorem after_no_fault {tma : Bool} {w : CellWrites} {init : DistState} {cs f} {v : Fin 4 → Word}
    (run : Run (launch tma w) ((launch tma w).initial init) cs f)
    (empty : f.pending = []) (raw : ∀ r, FinalFour.payload tma r f.mem = some (v r))
    (markerOK : ∀ r, ∃ n, (f.mem.cell (marker r)).readAs .nat = some n)
    (reader : ∀ r : Fin 4, f.pc (issuer r) = some (.ready 1) ∨
      f.pc (issuer r) = some (.waiting (acquire r) [] (fun _ => 2)) ∨
      f.pc (issuer r) = some (.ready 2) ∨ f.pc (issuer r) = none)
    (host : ∀ (r : Fin 4) x xs k, f.pc (proxy r) = some (.waiting x xs k) →
      x.actor = proxy r ∧ xs = [] ∧ x.data = .noValue ∧
      ((∃ n : Fin 4, x.event = waitFor n) ∨ x.event = WorldBarrier.arrive ∨ x.event = waitAll ∨ x.event = (release r).event))
    (inactive : ∀ a, role a = none → f.pc a = none) : ¬ Fault (launch tma w) f := by
  have free (p : Addr) : ¬ InFlight f.trace p := by
    intro ⟨tr,pos,_⟩
    have b := runBalance run tr (by simp [balanced,Launch.initial,Machine.trace])
    simp only [balanced,empty,List.countP_nil,Nat.add_zero] at b
    unfold Transfer.pending at pos; omega
  rintro (⟨a,c,atPC,disabled,unblocked⟩ | ⟨o,ho,_⟩)
  swap
  · simp [empty] at ho
  rcases roles a with ⟨r,rfl⟩ | ⟨r,rfl⟩ | na
  · rcases reader r with retire | park | execute | stop
    · rw [retire] at atPC; cases atPC
      exact disabled ⟨_,.segment (seg := idle (issuer r)) retire
        (by simp [launch,issuerRole,WorldBarrier.launch]) rfl (by simp [idle]) rfl⟩
    · rw [park] at atPC; cases atPC
      obtain ⟨n,known⟩ := markerOK r
      exact (ge_or_block (.word (marker r)) 1 (.atomic .gpu .acquire) park (acquire_access r) free empty known).elim disabled unblocked
    · rw [execute] at atPC; cases atPC
      exact disabled ⟨_,FinalFour.step_at r execute (by simp [launch,FinalFour.actor,show Agent.cta ⟨r,[0]⟩ = issuer r from rfl,issuerRole])
        (by fin_cases r <;> rfl') (fun p _ => free p) (raw r)⟩
    · rw [stop] at atPC; cases atPC
  · cases c with
    | ready pc =>
      exact disabled ⟨_,.segment (seg := idle (proxy r)) atPC (by simp [launch,proxyRole,WorldBarrier.launch])
        rfl (by simp [idle]) rfl⟩
    | waiting x xs k =>
      obtain ⟨actor,rfl,data,ev⟩ := host r x xs k atPC
      cases x with
      | mk a e field =>
        change a = proxy r at actor; subst a
        change field = .noValue at data; subst field
        rcases ev with ⟨n,h⟩ | h | h | h
        · change e = waitFor n at h; subst e
          exact (ge_or_block (.delivered (issuer n)) 1 (.shmem .acquire) atPC (by intro k p m h; simp [Event.accesses] at h)
            free empty (show f.count? (launch tma w).initialCount _ = some _ from rfl)).elim disabled unblocked
        · change e = WorldBarrier.arrive at h; subst e
          exact disabled (one_enabled atPC rfl (by intro k p m h; simp [WorldBarrier.arrive,Event.accesses,Bump.accesses] at h)
            free empty (.bump _ _ (Counter.value _ f.trace (.rendezvous 1)) (fun _ => rfl)))
        · change e = waitAll at h; subst e
          exact (ge_or_block (.rendezvous 1) 4 (.shmem .acquire) atPC (by intro k p m h; simp [Event.accesses] at h)
            free empty (show f.count? (launch tma w).initialCount _ = some _ from rfl)).elim disabled unblocked
        · change e = (release r).event at h; subst e
          obtain ⟨n,known⟩ := markerOK r
          exact disabled (release_enabled tma w f r atPC known empty free)
  · rw [inactive a na] at atPC; cases atPC

#axiomsClean after_no_fault

/-- A malformed marker on any one PE strands its actual CTA after the signed
K12/GE4 run. Its missing Nat reading neither enables GE1 nor supplies the
old value required to classify that wait as a legitimate block. -/
theorem unreadable_marker_fault (tma : Bool) (w : CellWrites) (init : DistState) (r : Fin 4)
    (bad : (init.cell (marker r)).readAs .nat = none) :
    ∃ cs f, Run (launch tma w) ((launch tma w).initial init) cs f ∧
      f.pc (issuer r) = some (.waiting (acquire r) [] (fun _ => 2)) ∧ Fault (launch tma w) f := by
  obtain ⟨cs,s,phase,done_,_,frame,_⟩ := complete_world w init
  let f := embed s
  have parked : f.pc (issuer r) = some (.waiting (acquire r) [] (fun _ => 2)) := by
    simp [f,embed,mapped,done_.1,issuerRole]
  have unreadable : f.count? (launch tma w).initialCount (.word (marker r)) = none := by
    change (s.mem.cell (marker r)).readAs .nat = none
    rw [frame _ (fun _ eq => (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))]
    exact bad
  refine ⟨cs,f,phase_prefix tma phase,parked,.inl ⟨issuer r,_,parked,?_,?_⟩⟩
  · rintro ⟨z,one⟩
    cases one with
    | segment ready _ _ _ _ => rw [parked] at ready; cases ready
    | fire on _ members =>
      rw [parked] at on; cases on
      cases members with | cons _ _ _ fire rest =>
        cases fire with | wait a c cmp n md old read enough =>
          change f.count? (launch tma w).initialCount (.word (marker r)) = some old at read
          rw [unreadable] at read; contradiction
  · rintro ⟨_,pre,x,post,m,vs,shape,group_,_,_,blocked⟩
    have len := congrArg List.length shape
    simp at len
    have first : pre = [] := List.length_eq_zero_iff.mp (by omega)
    subst pre
    simp at shape
    obtain ⟨rfl,rfl⟩ := shape
    cases group_
    rcases blocked with fence | ⟨c,cmp,n,md,old,_,ev,read,short⟩
    · have empty := (FinalSchedule.phase_clear phase done_).1
      rcases fence with ⟨o,mem,_⟩ | ⟨_,o,mem,_⟩ <;>
        (change o ∈ s.pending at mem; rw [empty] at mem; cases mem)
    · change Event.wait (.word (marker r)) .ge 1 (.atomic .gpu .acquire) = _ at ev
      cases ev; rw [unreadable] at read; contradiction

#axiomsClean unreadable_marker_fault


/-- Every finite prefix of the four-reader launch is free of signed Fault
when each rank's private stream marker starts at zero and its quoted K13/K14
payload accepts the physical post-delivery words. A PE may still be awaiting
its local GE4 or marker while another PE has already written its output. -/
theorem stream_no_fault {tma : Bool} {w : CellWrites} {init : DistState} {v : Fin 4 → Word} {cs f}
    (zero : ∀ r, (init.cell (marker r)).readAs .nat = some 0)
    (inputs : ∀ r, FinalFour.afterDelivery tma r init = some (v r))
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) : ¬ Fault (launch tma w) f := by
  obtain ⟨s,phase,rfl⟩ | ⟨_,s,r,_,i,phase,_,returned,_,rest⟩ := split_run zero run
  · exact before_no_fault tma phase zero
  · have q := (after_first tma v phase r returned zero inputs rest).1
    refine after_no_fault run q.clear q.raw ?_ ?_ ?_ q.inactive
    · intro t
      rcases q.signal t with unset | ⟨i,n,_,read,_⟩
      · exact ⟨0,unset⟩
      · exact ⟨n,read⟩
    · intro t
      cases q.reader t with
      | retiring pc _ => exact Or.inl pc
      | parked pc _ => exact Or.inr (Or.inl pc)
      | fired pc _ _ _ _ _ _ => exact Or.inr (Or.inr (Or.inl pc))
      | ended pc _ _ _ _ _ _ _ _ _ _ => exact Or.inr (Or.inr (Or.inr pc))
    · intro t em es k atWait
      have host := q.host t
      rw [atWait] at host
      obtain ⟨actor,tail,payload,kind⟩ := host
      refine ⟨actor,tail,payload,?_⟩
      rcases kind with (from_|arrived|ge) | release_
      · exact Or.inl from_
      · exact Or.inr (Or.inl arrived)
      · exact Or.inr (Or.inr (Or.inl ge))
      · exact Or.inr (Or.inr (Or.inr release_))

#axiomsClean stream_no_fault
#print_trust_assumptions stream_no_fault

end VeriTile.Bench.T06.FourStream
