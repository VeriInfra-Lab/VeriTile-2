import bench.dist.tutorials.T06.Proofs.StreamCompletion
import bench.dist.tutorials.T06.Proofs.PhaseSafety

namespace VeriTile.Bench.T06.ReturnToReader
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16
open private events idle from bench.dist.tutorials.T06.Proofs.WorldRun
open private fireHistory from bench.dist.tutorials.T06.Proofs.CompletedEvents

private theorem own_emission (tma : Bool) (w : CellWrites) {a pc mem x xs k}
    (atNext : ((launch tma w).program a).next pc mem = .emitGroup x xs k) :
    x.actor = a ∧ xs = [] := by
  by_cases r : a = reader ∧ pc = 1
  · simp [launch,r] at atNext
    obtain ⟨rfl,rfl,_⟩ := atNext
    exact ⟨r.1.symm,rfl⟩
  by_cases b : a = barrierProxy ∧ pc = 6
  · simp [launch,b] at atNext
    obtain ⟨rfl,rfl,_⟩ := atNext
    exact ⟨b.1.symm,rfl⟩
  cases seen : (events Bool.true a)[pc]? <;> simp [launch,r,b,WorldBarrier.launch,seen] at atNext
  obtain ⟨rfl,rfl,_⟩ := atNext
  exact ⟨rfl,rfl⟩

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

/-- #818 B: the PE3 handoff appends the marker acquire to the reader's K12 and
the marker release to the barrier proxy's plan, after its GE4 wait. -/
private def extra (a : Agent) : List Event :=
  if a = reader then [book.acquire] else if a = barrierProxy then [book.release] else []

private theorem extended (tma : Bool) (w : CellWrites) : WorldBarrier.PlanExtension w extra (launch tma w) := by
  refine ⟨rfl, rfl, rfl, fun a e he => ?_, fun a pc m => ?_⟩
  · unfold extra at he
    split_ifs at he <;> simp only [List.mem_singleton, List.not_mem_nil] at he <;> subst he
    · exact .inr ⟨_, _, _, _, rfl, id⟩
    · exact .inl ⟨_, rfl, id⟩
  · by_cases r : a = reader
    · subst r
      have ev : events Bool.true reader = [.initiate (WorldBarrier.transfer reader.rankOf)] := by
        unfold events; rw [if_pos (show reader = WorldBarrier.issuer reader.rankOf from rfl)]
      have nb : reader ≠ barrierProxy := by decide
      simp only [launch, extra, WorldBarrier.launch, ev, if_true, true_and]
      rcases pc with _ | _ | pc <;> simp [acquire, nb]
    · by_cases b : a = barrierProxy
      · subst b
        have ev : events Bool.true barrierProxy =
            WorldBarrier.ranks.map WorldBarrier.waitFor ++ [WorldBarrier.arrive, WorldBarrier.waitAll] := by
          unfold events; rw [if_neg (by decide)]; exact (WorldBarrier.plans 3).1
        simp only [launch, extra, WorldBarrier.launch, ev, if_true, true_and, r, false_and, if_false]
        rcases pc with _ | _ | _ | _ | _ | _ | _ | pc <;> simp [release, WorldBarrier.ranks]
      · have ex : extra a = [] := by simp [extra, r, b]
        rw [ex, List.append_nil]; simp only [launch, r, b, false_and, if_false]; rfl

/-- The PE3 extension preserves source-path ownership on every prefix.
Its one nonempty segment uses the checked physical footprint of the quoted
final reader for either dispatch. All marker emissions belong to their
actual agents. -/
theorem stream_sound (tma : Bool) (w : CellWrites) : SoundLaunch (launch tma w) where
  localNext := fun _ _ _ _ _ _ => rfl
  footprints := by
    intro a pc
    by_cases h : a = reader ∧ pc = 2
    · simpa [launch,h] using FinalSchedule.footprint tma
    · simpa [launch,h] using (WorldBarrier.phase_sound w).footprints a pc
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
  rosters := fun _ _ _ run => WorldBarrier.extension_rosters (extended tma w) run (all_paths run).2


open WorldBarrier
open private group replay_step embed mapped publish_step await_step published from bench.dist.tutorials.T06.Proofs.ReturnToReader
open private earlier_return from bench.dist.tutorials.T06.Proofs.StreamPrefix
open private everyPayload from bench.dist.tutorials.T06.Proofs.PhysicalValues
open private fields from bench.dist.tutorials.T06.Proofs.BarrierSweep
open private balanced runBalance from bench.dist.tutorials.T06.CounterRuns

private theorem marker_free {w : CellWrites} {init : DistState} {cs s}
    (pre : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s) :
    ¬ InFlight s.trace marker := by
  intro ⟨t,live,hit⟩
  have bal := runBalance pre t (by simp [balanced,Launch.initial,Machine.trace])
  unfold balanced at bal
  unfold Transfer.pending at live
  have pos : 0 < s.pending.countP (fun o => o.transfer = t) := by omega
  obtain ⟨o,mem,eq⟩ := List.countP_pos_iff.mp pos
  have eq' : o.transfer = t := of_decide_eq_true eq
  obtain ⟨_,caps,_⟩ := everyPayload pre
  obtain ⟨r,tr,_⟩ := caps o mem
  rw [←eq',tr,(fields r).2.1,List.mem_singleton] at hit
  exact (by fin_cases r <;> decide : marker ≠ dstOf r) hit

private theorem blocked_old {tma w a s es} (blocked : BlockedGroup (WorldBarrier.launch Bool.true w) a s es) :
    BlockedGroup (launch tma w) a s es := by
  obtain ⟨pre,x,post,mid,vs,eq,steps,member⟩ := blocked
  exact ⟨pre,x,post,mid,vs,eq,group steps,member⟩

private theorem before_no_fault {w : CellWrites} {init : DistState} {cs s} (tma : Bool)
    (pre : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (zero : (init.cell marker).readAs .nat = some 0) : ¬ Fault (launch tma w) (embed s) := by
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
    · rintro ⟨z,one⟩
      exact disabled ⟨_,replay_step tma pre one⟩
    · cases prev with
      | ready => trivial
      | waiting => exact fun h => unblocked ⟨h.1,blocked_old h.2⟩
  | none =>
    obtain ⟨frame,_,_⟩ := everyPayload pre
    have mark : (s.mem.cell marker).readAs .nat = some 0 :=
       (congrArg (fun x => x.readAs .nat) (frame marker (by intro r; fin_cases r <;> decide))).trans zero
    by_cases r : a = reader
    · subst a
      have eq : Cursor.waiting acquire [] (fun _ => 2) = c := Option.some.inj (by simpa [embed,old,mapped] using atPC)
      cases eq
      apply unblocked
      refine ⟨by intro x h; simp at h; subst x; decide,[],acquire,[],s.toMachine,[],rfl,.nil _,?_,?_,Or.inr ?_⟩
      · intro k p m h
        change (k,p,m) ∈ [(.load,marker,.atomic .gpu .acquire)] at h
        simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inl rfl⟩
      · intro k p m h
        change (k,p,m) ∈ [(.load,marker,.atomic .gpu .acquire)] at h
        simp at h; obtain ⟨_,rfl,_⟩ := h; exact marker_free pre
      · exact ⟨_,_,_,_,0,rfl,rfl,mark,by change ¬(1 ≤ 0); decide⟩
    by_cases b : a = barrierProxy
    · subst a
      obtain ⟨i,ret⟩ := earlier_return pre old
      have ready : (embed s).pc barrierProxy = some (.waiting release [] (fun _ => 7)) := by
        simp [embed,mapped,old,r]
      exact disabled ⟨_,publish_step tma w _ ready mark ((drained (r := 3) pre ret).2)⟩
    simp [embed,mapped,old,r,b] at atPC

open private Post ReaderState final_regular
  after_publish post_step at_acquire from bench.dist.tutorials.T06.Proofs.StreamCompletion

private theorem marker_retained {tma cut v w} {s f : Config Nat} {ch}
    (q : Post tma cut v s) (one : step (launch tma w) s ch f) :
    f.mem.cell marker = s.mem.cell marker := by
  obtain ⟨_,_,nop,_,regular,reader_⟩ := q
  cases ch with
  | delivery _ =>
    cases one with
    | deliver exists_ _ _ _ _ _ _ => simp [nop] at exists_
  | agent a =>
    by_cases who : a = reader
    · subst a
      cases one with
      | @segment _ pc seg m atPC code own acc ok =>
        by_cases n : pc = 2
        · subst pc
          have eq : seg = FinalSchedule.segment tma := by simpa [launch] using code
          rw [eq] at ok
          simp only [FinalSchedule.segment,Option.map_eq_some_iff] at ok
          obtain ⟨x,_,rfl⟩ := ok
          exact DistState.cell_putCell_ne _ (by decide : marker ≠ FinalSchedule.output) _
        · have eq : seg = idle reader := by simpa [launch,n,WorldBarrier.launch] using code
          rw [eq] at ok; exact congrArg (fun m : DistState => m.cell marker) (Option.some.inj ok).symm
      | fire h _ grp =>
        cases reader_ with
        | retiring pc | enabled pc _ _ _ | finished pc _ _ _ _ _ _ _ => rw [pc] at h; cases h
        | parked pc =>
          rw [pc] at h; cases h
          cases grp with
          | cons _ _ _ fire_ rest => cases rest; cases fire_; rfl
    · obtain ⟨_,_,_,mem,_,_,_⟩ := final_regular who (regular a who) one
      rw [mem]

private theorem post_facts {w : CellWrites} {init : DistState} {pre : Schedule} {s : Config Nat} {i : Nat}
    (tma : Bool) (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) pre s)
    (ret : s.history[i]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩))
    {v : Word} (value : FinalSchedule.sourceAfterDelivery tma init = some v)
    {ys : Schedule} {f : Config Nat} (suffix : Run (launch tma w) (published w (embed s)) ys f) :
    Post tma s.history.length v f ∧ (f.mem.cell marker).readAs .nat = some 1 := by
  have go {u z : Config Nat} {ss} (steps : Run (launch tma w) u ss z) (q : Post tma s.history.length v u)
      (one : (u.mem.cell marker).readAs .nat = some 1) :
      Post tma s.history.length v z ∧ (z.mem.cell marker).readAs .nat = some 1 := by
    induction steps with
    | nil => exact ⟨q,one⟩
    | cons st _ ih => exact ih (post_step q st) (by rw [marker_retained q st]; exact one)
  apply go suffix (after_publish tma phase ret value)
  simp [published,w.read_same]


open private wait_or_block from bench.dist.tutorials.T06.Proofs.PhaseSafety

private theorem post_no_fault {tma : Bool} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch tma w) ((launch tma w).initial init) cs f)
    {cut v} (q : Post tma cut v f) (mark : (f.mem.cell marker).readAs .nat = some 1) :
    ¬ Fault (launch tma w) f := by
  obtain ⟨_,_,nop,raw,regular,rstate⟩ := q
  have free (p : Addr) : ¬ InFlight f.trace p := by
    intro ⟨t,pos,_⟩
    have b := runBalance run t (by simp [balanced,Launch.initial,Machine.trace])
    simp only [balanced,nop,List.countP_nil,Nat.add_zero] at b
    unfold Transfer.pending at pos
    omega
  rintro (⟨a,c,atPC,disabled,unblocked⟩ | ⟨o,ho,_⟩)
  swap
  · simp [nop] at ho
  by_cases who : a = reader
  · subst a
    cases rstate with
    | finished pc _ _ _ _ _ _ _ => rw [pc] at atPC; cases atPC
    | parked pc => exact disabled ⟨_,await_step tma w _ pc mark free⟩
    | enabled pc _ _ _ => exact disabled ⟨_,FinalSchedule.step_at pc (by rfl') (by rfl') (fun p _ => free p) raw⟩
    | retiring pc => exact disabled ⟨_,.segment (pc := 1) (seg := idle reader) pc (by rfl') rfl (by simp [idle]) rfl⟩
  cases c with
  | ready pc =>
    exact disabled ⟨_,.segment (pc := pc) (seg := idle a) atPC (by simp [launch,who,WorldBarrier.launch]) rfl
      (by simp [idle]) rfl⟩
  | waiting x xs k =>
    have reg := regular a who
    rw [atPC] at reg
    obtain ⟨_,_,rankBound,proxyAt,rfl,data,gentle⟩ := reg
    have occ := (all_paths run).1 a
    rw [atPC] at occ
    have actor : x.actor = a := occ.1
    let r : Fin 4 := ⟨a.rankOf,rankBound⟩
    have src : SourceEvent a x.event := by
      rcases gentle with ⟨from_,h⟩ | h | h
      · rw [h]; exact .acquire r from_ proxyAt
      · rw [h]; exact .arrive r proxyAt
      · rw [h]; exact .leave r proxyAt
    cases x with
    | mk emitter e field =>
      change emitter = a at actor; subst emitter
      change field = .noValue at data; subst field
      have acc : e.AccessibleBy (launch tma w).symm a := by
        rcases gentle with ⟨n,h⟩|h|h
        all_goals dsimp only at h; subst e; intro kind p mode mem; simp [waitFor,waitAll,WorldBarrier.arrive,Event.accesses,Bump.accesses] at mem
      have owned : ∀ y ∈ ([⟨a,e,.noValue⟩] : List Emission), y.actor.within a := by
        simpa using Tests.FetchAddObservation.own a
      -- M6 (#1091): a proxy's arrival can wait for its own pending transfer; that member is blocked.
      by_cases fence : PendingFence f.toMachine ⟨a,e,.noValue⟩
      · exact unblocked ⟨owned,[],⟨a,e,.noValue⟩,[],f.toMachine,[],rfl,.nil _,acc,fun _ p _ _ => free p,Or.inl fence⟩
      have enabled {mem pending result}
          (fires : Fire (WorldBarrier.launch Bool.true w) f.toMachine ⟨a,e,.noValue⟩ mem pending result) : False := by
        have extended : Fire (launch tma w) f.toMachine ⟨a,e,.noValue⟩ mem pending result := by
          cases fires <;> constructor <;> assumption
        exact disabled ⟨_,.fire atPC owned (.cons acc (fun _ p _ _ => free p) fence extended (.nil _))⟩
      have blocked {c n} (eq : e = .wait c .ge n (.shmem .acquire))
          (bad : ∃ old, f.count? (launch tma w).initialCount c = some old ∧ ¬ Cmp.ge.holds old n) : False := by
        obtain ⟨old,read,short⟩ := bad
        exact unblocked ⟨owned,[],⟨a,e,.noValue⟩,[],f.toMachine,[],rfl,.nil _,acc,fun _ p _ _ => free p,
          Or.inr ⟨_,_,_,_,old,rfl,eq,read,short⟩⟩
      rcases gentle with ⟨n,h⟩|h|h
      · change e = waitFor n at h; subst e
        obtain ⟨_,_,_,fire⟩ | bad := wait_or_block w f.toMachine a (.delivered (issuer n)) 1 (by intro p h; cases h)
        · exact enabled fire
        · exact blocked rfl bad
      · change e = WorldBarrier.arrive at h; subst e
        exact enabled (.bump _ _ (Counter.value _ f.trace (.rendezvous 1)) (fun _ => rfl))
      · change e = waitAll at h; subst e
        obtain ⟨_,_,_,fire⟩ | bad := wait_or_block w f.toMachine a (.rendezvous 1) 4 (by intro p h; cases h)
        · exact enabled fire
        · exact blocked rfl bad

/-- Every finite interleaving is free of a signed Fault when the stream starts
at zero and the two registered initial BF16 inputs yield a quoted result.
A parked reader before publication is a legitimate blocked wait. -/
theorem stream_no_fault {tma : Bool} {w : CellWrites} {init : DistState} {cs f} {v : Word}
    (zero : (init.cell marker).readAs .nat = some 0)
    (value : FinalSchedule.sourceAfterDelivery tma init = some v)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) : ¬ Fault (launch tma w) f := by
  obtain ⟨s,pre,rfl⟩ | ⟨_,s,_,pre,off,_,tail⟩ := split_run zero run
  · exact before_no_fault tma pre zero
  · obtain ⟨i,ret⟩ := earlier_return pre off
    obtain ⟨q,one⟩ := post_facts tma pre ret value tail
    exact post_no_fault run q one

#axiomsClean stream_sound
#print_trust_assumptions stream_sound
#axiomsClean stream_no_fault
#print_trust_assumptions stream_no_fault

end VeriTile.Bench.T06.ReturnToReader
