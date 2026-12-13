import bench.dist.tutorials.T06.Proofs.HostShardReady

/-! Unsigned #1612. Waiting cursors on every prefix either enabled or
legitimately blocked. Together with the ready cursors and pending K12
checks, this excludes Fault without assuming a completing run. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist VeriTile.Triton
open FullHost (k11Lane k11Start k11Done k12Start k12Issued redDone relEm acqEm)
open NativeWorld (flag)
open WholeGrid (numReaders)
open private native_code from bench.dist.tutorials.T06.Proofs.HostShardStreamSound
open Classical

private def Clear (g : Shape) (s : Machine) (x : Emission) :=
  x.event.AccessibleBy (launch g).symm x.actor ∧
    ∀ k p m, (k,p,m) ∈ x.event.accesses → ¬ InFlight s.trace p

private def Feasible (g : Shape) (a : Agent) (s : Machine) (xs : List Emission) :=
  (∃ z vs, FireGroup (launch g) a s xs z vs) ∨ BlockedGroup (launch g) a s xs

private def ValidCounter (g : Shape) (s : Machine) (c : Counter) :=
  (∃ i, s.count? (launch g).initialCount c = some i) ∧
    ∀ p, c = .word p → ∀ a, AccessibleAt (launch g).symm a p ∧ ¬ InFlight s.trace p

private theorem singleton {g s x mem pend val} (a : Agent) (ok : Clear g s x)
    (fire : Fire (launch g) s x mem pend val) : Feasible g a s [x] := by
  by_cases bad : PendingFence s x
  · exact .inr ⟨[],x,[],_,_,rfl,.nil _,ok.1,ok.2,.inl bad⟩
  · exact .inl ⟨_,_,.cons ok.1 ok.2 bad fire (.nil _)⟩

private theorem ValidCounter.wait {g s c} (h : ValidCounter g s c)
    (a b : Agent) (cmp : Cmp) (n : Nat) (mode : Mode) :
    Feasible g a s [⟨b,.wait c cmp n mode,.noValue⟩] := by
  have ok : Clear g s ⟨b,.wait c cmp n mode,.noValue⟩ := by
    have both : ∀ k p m, (k,p,m) ∈ (Event.wait c cmp n mode).accesses →
        AccessibleAt (launch g).symm b p ∧ ¬ InFlight s.trace p := by
      intro k p m acc
      cases c <;> simp [Event.accesses] at acc
      exact h.2 _ (congrArg Counter.word acc.2.1.symm) _
    exact ⟨fun k p m hit => (both k p m hit).1,fun k p m hit => (both k p m hit).2⟩
  obtain ⟨i,read⟩ := h.1
  by_cases holds : cmp.holds i n
  · exact singleton a ok (.wait _ _ _ _ _ _ read holds)
  exact .inr ⟨[],_,[],_,_,rfl,.nil _,ok.1,ok.2,.inr ⟨c,cmp,n,mode,i,rfl,rfl,read,holds⟩⟩

private theorem ValidCounter.add {g s c} (h : ValidCounter g s c)
    (a b : Agent) (mode : Mode) :
    Feasible g a s [⟨b,.bump ⟨c,.add,1,mode⟩,.noValue⟩] := by
  obtain ⟨i,read⟩ := h.1
  have both : ∀ k p m, (k,p,m) ∈ (Event.bump ⟨c,.add,1,mode⟩).accesses →
      AccessibleAt (launch g).symm b p ∧ ¬ InFlight s.trace p := by
    intro k p m acc
    cases c <;> simp [Event.accesses,Bump.accesses] at acc
    exact h.2 _ (congrArg Counter.word acc.2.1.symm) _
  exact singleton a ⟨fun k p m hit => (both k p m hit).1,fun k p m hit => (both k p m hit).2⟩
    (.bump _ _ i (fun _ => read))

private theorem mark {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {a p} (writer : Producer g p a) : ValidCounter g f.toMachine (.word p) := by
  refine ⟨⟨_,(tallied run writer.marker (writer.zero x ambient)).count⟩,?_⟩
  intro q eq b
  cases eq
  apply data_free run writer.rank
  intro bad
  have impossible := writer.marker
  simp [FullHost.isMarkerRegion,bad] at impossible

private theorem internal (g : Shape) (s : Machine) {c}
    (off : ∀ p, c ≠ Counter.word p) : ValidCounter g s c := by
  refine ⟨?_,fun p eq _ => (off p eq).elim⟩
  cases c with
  | word p => exact (off _ rfl).elim
  | _ => exact ⟨_,rfl⟩

private theorem pair {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (a b : Agent) (n d s : Fin 2) (v w : Nat) (m o : MemOrder) :
    Feasible g a f.toMachine
      [⟨b,.wait (.word (flag n d s)) .eq v (.atomic .sys m),.noValue⟩,
       ⟨b,.bump ⟨.word (flag n d s),.set,w,.atomic .sys o⟩,.noValue⟩] := by
  let p := flag n d s
  let wait : Emission := ⟨b,.wait (.word p) .eq v (.atomic .sys m),.noValue⟩
  let set : Emission := ⟨b,.bump ⟨.word p,.set,w,.atomic .sys o⟩,.noValue⟩
  have free := data_free run (a:=b) (p:=p) rfl (by simp [p,flag,NativeSite.word])
  have clear : Clear g f.toMachine wait := by
    constructor
    · intro k q mode h
      obtain ⟨_,rfl,_⟩ := (by simpa [wait,Event.accesses] using h :
        k = .load ∧ q = p ∧ mode = .atomic .sys m)
      exact free.1
    · intro k q mode h
      simp [wait,Event.accesses] at h
      rw [h.2.1]
      exact free.2
  obtain ⟨i,read⟩ := flag_typed run n d s
  by_cases blocked : PendingFence f.toMachine wait
  · exact .inr ⟨[],wait,[set],_,_,rfl,.nil _,clear.1,clear.2,.inl blocked⟩
  by_cases match_ : i = v
  · let mid : Machine := ⟨f.mem,f.history ++ [.issued a wait],f.pending⟩
    have fire : Fire (launch g) f.toMachine wait f.mem f.pending (some (.of .nat i)) :=
      .wait b (.word p) .eq v (.atomic .sys m) i read match_
    have clear' : Clear g mid set := by
      constructor
      · intro k q mode h
        simp [set,Event.accesses,Bump.accesses] at h
        rw [h.2.1]
        exact free.1
      · intro k q mode h
        simp [set,Event.accesses,Bump.accesses] at h
        rw [h.2.1]
        rintro ⟨t,busy,dst⟩
        apply free.2
        refine ⟨t,?_,dst⟩
        simpa [Transfer.pending,mid,Machine.trace,Occurrence.event?,wait] using busy
    by_cases early : PendingFence mid set
    · exact .inr ⟨[wait],set,[],_,_,rfl,.cons clear.1 clear.2 blocked fire (.nil _),
        clear'.1,clear'.2,.inl early⟩
    · exact .inl ⟨_,_,.cons clear.1 clear.2 blocked fire
        (.cons clear'.1 clear'.2 early (.bump _ _ 0 (by intro h; cases h)) (.nil _))⟩
  exact .inr ⟨[],wait,[set],_,_,rfl,.nil _,clear.1,clear.2,.inr
    ⟨.word p,.eq,v,.atomic .sys m,i,rfl,rfl,read,match_⟩⟩

open private transferBalanced run_transferBalanced from bench.dist.tutorials.T06.Proofs.WholeGrid
open private find_event from bench.dist.tutorials.T06.Proofs.HostShardDelivery

theorem pending_nil_of_stopped {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (stop : ∀ d t, ¬ step (launch g) f d t) : f.pending = [] := by
  by_contra nonempty
  have someTicket : ∃ i, ∃ o ∈ f.pending, o.start = i := by
    obtain ⟨o,ho⟩ := List.exists_mem_of_ne_nil _ nonempty
    exact ⟨_,o,ho,rfl⟩
  obtain ⟨o,ho,least⟩ := Nat.find_spec someTicket
  obtain ⟨r,_,packet⟩ := pending_kind run ho
  obtain ⟨pre,post,eq⟩ := List.append_of_mem ho
  apply stop (.delivery o.start) _
    (step.deliver (pre:=pre) (post:=post) (o:=o) (b:=Shard.finished r)
      (old:=Counter.value (launch g).initialCount f.trace (.delivered (Shard.sender r)))
      eq (by rw [packet,WholeGrid.packet_completion]) (fun _ => rfl) ?_ ?_ ?_ ?_)
  · rintro prior held ⟨_,_,⟨_,i,_,lt,gt,_⟩,_⟩
    have old : prior ∈ f.pending := by
      rw [eq]
      rcases List.mem_append.mp held with h|h
      · exact List.mem_append_left _ h
      · exact List.mem_append_right _ (.tail _ h)
    have le := Nat.find_min' someTicket (m:=prior.start) ⟨prior,old,rfl⟩
    omega
  · intro p bad; cases bad
  · intro k p mode hit
    rw [packet] at hit
    obtain ⟨_,_,j,rfl⟩ := (WholeGrid.complete_accesses_iff ..).mp hit
    exact ⟨trivial,Or.inr rfl⟩
  · intro k p mode hit other held dst
    rw [packet] at hit
    obtain ⟨_,_,j,rfl⟩ := (WholeGrid.complete_accesses_iff ..).mp hit
    have pending : other ∈ f.pending := by
      rw [eq]
      rcases List.mem_append.mp held with h|h
      · exact List.mem_append_left _ h
      · exact List.mem_append_right _ (.tail _ h)
    obtain ⟨q,_,tr⟩ := pending_kind run pending
    rw [tr,WholeGrid.packet_dst] at dst
    obtain ⟨i,lt,same⟩ := List.mem_map.mp dst
    have qr : q = r := by
      by_contra bad
      exact WholeGrid.dest_disjoint (i:=⟨i,List.mem_range.mp lt⟩) (j:=j) bad same
    subst q
    have lower : 0 < (pre ++ post).countP (fun p => p.transfer = Shard.packet r g.size) :=
      List.countP_pos_iff.mpr ⟨other,held,by simp [tr]⟩
    have bal := run_transferBalanced run (Shard.packet r g.size)
      (by simp [transferBalanced,Launch.initial,Machine.trace])
    have le := initiated_once run r
    unfold transferBalanced at bal
    unfold initiations at le
    rw [eq] at bal
    rw [List.countP_append] at lower
    simp [List.countP_append,packet] at bal
    omega

theorem delivered_count_pos {g m cs f} (run : Run (launch g) ((launch g).initial m) cs f)
    (idle : f.pending = []) (r : Fin 4)
    (sent : .initiate (Shard.packet r g.size) ∈ events (Shard.sender r) f.history) :
    1 ≤ Counter.value (launch g).initialCount f.trace (.delivered (Shard.sender r)) := by
  let t := Shard.packet r g.size
  have pos : 0 < initiations t f.trace := by
    obtain ⟨_,_,at_⟩ := find_event run (j:=f.history.length) (a:=Shard.sender r)
      (e:=.initiate t) (by simpa [t] using sent)
    obtain ⟨o,ho,val⟩ := Option.bind_eq_some_iff.mp at_
    exact List.countP_pos_iff.mpr ⟨_,List.mem_filterMap.mpr ⟨o,List.mem_of_getElem? ho,val⟩,by simp⟩
  have bal := run_transferBalanced run t (by simp [transferBalanced,Launch.initial,Machine.trace])
  unfold initiations at pos
  unfold transferBalanced at bal
  simp [idle] at bal
  rw [bal] at pos
  obtain ⟨z,hz,done⟩ := List.countP_pos_iff.mp pos
  have eq : z.2 = .complete t := of_decide_eq_true done
  let c := Counter.delivered (Shard.sender r)
  have go (xs : Trace) (sub : ∀ y ∈ xs, y ∈ f.trace) (mem : z ∈ xs) :
      1 ≤ Counter.value (launch g).initialCount xs c := by
    induction xs using List.reverseRecOn with
    | nil => cases mem
    | append_singleton xs y ih =>
      have hy := sub y (List.mem_append_right _ (.head _))
      have prior : z ∈ xs → 1 ≤ Counter.value (launch g).initialCount xs c :=
        ih (fun v hv => sub _ (List.mem_append_left _ hv))
      unfold Counter.value at prior ⊢
      rw [List.foldl_append,List.foldl_cons,List.foldl_nil]
      cases bumped : y.2.bump? with
      | none =>
        apply prior
        rcases List.mem_append.mp mem with earlier|last
        · exact earlier
        rw [← List.mem_singleton.mp last,eq] at bumped
        cases bumped
      | some b =>
        by_cases count : b.counter = c
        · have source_ := delivery_source run hy (r:=r) bumped count
          rw [source_] at bumped
          simp only [Event.bump?,WholeGrid.packet_completion,Option.some.injEq] at bumped
          subst b
          simp [c,Shard.finished,SignalOp.apply]
        · simp only [if_neg count]
          apply prior
          rcases List.mem_append.mp mem with earlier|last
          · exact earlier
          rw [← List.mem_singleton.mp last,eq] at bumped
          simp only [Event.bump?,t,WholeGrid.packet_completion,Option.some.injEq] at bumped
          exact (count (by rw [← bumped]; rfl)).elim
  exact go _ (fun _ h => h) hz

private theorem from_path {g m cs f}
    (run : Run (launch g) ((launch g).initial m) cs f)
    {a seg gs} (live : (launch g).start a = some 0)
    (code : (launch g).program a = path seg gs)
    {h t k} (at_ : f.pc a = some (.waiting h t k))
    (valid : ∀ head tail, (head,tail) ∈ gs → Feasible g a f.toMachine (head::tail)) :
    (∃ next, step (launch g) f (.agent a) next) ∨
      ((∀ em ∈ h :: t, em.actor.within a) ∧ BlockedGroup (launch g) a f.toMachine (h :: t)) := by
  rcases (trace_of_path live code run).1 with ⟨off,_⟩|⟨i,_,ready|⟨_,_,get_,position⟩⟩
  · rw [at_] at off; cases off
  · rw [at_] at ready; cases ready
  rw [at_] at position
  cases position
  have next : ((launch g).program a).next i f.mem = .emitGroup h t (fun _ => i+1) := by
    rw [code]; simp [path,get_]
  have own := ((sound g).groups a i f.mem h t _ next).2
  rcases valid h t (List.mem_of_getElem? get_) with ⟨z,vs,group⟩|blocked
  · exact .inl ⟨_,.fire at_ own group⟩
  · exact .inr ⟨own,blocked⟩

private theorem feasible_issuer {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    (r : Fin 4) : Feasible g (Shard.sender r) f.toMachine
      [⟨Shard.sender r,.initiate (Shard.packet r g.size),.noValue⟩] := by
  have both : ∀ k p m, (k,p,m) ∈ (Event.initiate (Shard.packet r g.size)).accesses →
      AccessibleAt (launch g).symm (Shard.sender r) p ∧ ¬ InFlight f.trace p := by
    intro k p m acc
    obtain ⟨_,_,j,rfl⟩ := (WholeGrid.initiate_accesses_iff ..).mp acc
    exact data_free run rfl (by simp [Shard.source])
  exact singleton _ ⟨fun k p m hit => (both k p m hit).1,fun k p m hit => (both k p m hit).2⟩
    (Shard.snapshot _ _ _ _)

theorem waiting_enabled_or_blocked {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f)
    {a : Agent} {h : Emission} {t : List Emission} {k : List (Option MemCell) → Nat}
    (at_ : f.pc a = some (.waiting h t k)) :
    (∃ next, step (launch g) f (.agent a) next) ∨
    ((∀ em ∈ h :: t, em.actor.within a) ∧ BlockedGroup (launch g) a f.toMachine (h :: t)) := by
  have rel {p a} (writer : Producer g p a) :
      Feasible g a f.toMachine [relEm a p] :=
    (mark run writer).add a a (.atomic .gpu .release)
  have acq {p a} (writer : Producer g p a) (b : Agent) (n) :
      Feasible g b f.toMachine [acqEm b p n] :=
    (mark run writer).wait b b .ge n (.atomic .gpu .acquire)
  cases classify g a with
  | off _ dead => exact (active_of_pc run at_ dead).elim
  | mainActor r =>
    apply from_path run (hosts g r).1 (hosts g r).2.1 at_
    intro u v hv
    simp only [List.mem_cons,List.not_mem_nil,or_false,Prod.mk.injEq] at hv
    rcases hv with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩
    · exact rel (.start r 0)
    · exact acq (.returned r 0 0) _ _
    · exact rel (.start r 1)
    · exact acq (.returned r 1 0) _ _
  | red r =>
    apply from_path run (hosts g r).2.2.1 (hosts g r).2.2.2 at_
    intro u v hv
    simp only [List.mem_cons,List.not_mem_nil,or_false,Prod.mk.injEq] at hv
    rcases hv with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩
    · exact acq (.returned r 0 0) _ _
    · exact rel (.reduced r)
    · exact acq (.submitted r) _ _
    · exact acq (.returned r 1 0) _ _
    · exact rel (.copied r)
  | sender q =>
    apply from_path run (issuer g q).1 (issuer g q).2 at_
    intro u v hv
    rcases List.mem_append.mp hv with before|after
    · simp only [List.mem_cons,List.not_mem_nil,or_false,Prod.mk.injEq] at before
      rcases before with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩
      · exact acq (.reduced q) _ _
      · exact feasible_issuer run q
      · exact rel (.submitted q)
    · split at after
      · cases List.mem_singleton.mp after
        exact acq (.released q) (Shard.sender q) 1
      · cases after
  | reader q pid pos lt =>
    apply from_path run (reader g q pid pos lt).1 (positive_code g q pid pos lt) at_
    intro u v hv
    cases List.mem_singleton.mp hv
    exact acq (.released q) (ShardReaders.actor q pid) 1
  | proxy q =>
    apply from_path run (proxy g q).1 (proxy g q).2 at_
    intro u v hv
    simp [barrier,WholeGrid.script_proxy,WorldBarrier.ranks] at hv
    rcases hv with ⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩|⟨rfl,rfl⟩
    · exact acq (.copied q) _ _
    · exact (internal g _ (c:=.delivered (WorldBarrier.issuer 0)) (by intro p eq; cases eq)).wait
        _ _ .ge 1 (.shmem .acquire)
    · exact (internal g _ (c:=.delivered (WorldBarrier.issuer 1)) (by intro p eq; cases eq)).wait
        _ _ .ge 1 (.shmem .acquire)
    · exact (internal g _ (c:=.delivered (WorldBarrier.issuer 2)) (by intro p eq; cases eq)).wait
        _ _ .ge 1 (.shmem .acquire)
    · exact (internal g _ (c:=.delivered (WorldBarrier.issuer 3)) (by intro p eq; cases eq)).wait
        _ _ .ge 1 (.shmem .acquire)
    · exact (internal g _ (c:=.rendezvous 1) (by intro p eq; cases eq)).add _ _ (.shmem .release)
    · exact (internal g _ (c:=.rendezvous 1) (by intro p eq; cases eq)).wait _ _ .ge 4 (.shmem .acquire)
    · exact rel (.released q)
  | nativeLane q e lane =>
    apply from_path run (participants g q e lane).1 (native_code g q e lane) at_
    intro u v hv
    have phase := internal g f.toMachine (c:=.phase (FullHost.k11Cta q e) 0)
      (by intro p eq; cases eq)
    let b := k11Lane q e lane
    have arrive : Feasible g b f.toMachine [(FullHost.k11Arrive q e lane).1] :=
      phase.add b b (.atomic .cta .release)
    have pass : Feasible g b f.toMachine [(FullHost.k11Wait q e lane).1] :=
      phase.wait b b .ge 128 (.atomic .cta .acquire)
    simp only [FullHost.roleGroups,List.mem_append,List.mem_cons,List.not_mem_nil,or_false] at hv
    rcases hv with (first|body)|last
    · cases first; exact acq (.start q e) _ _
    · unfold FullHost.k11BodyGroups at body
      split at body
      · rename_i lt
        simp only [List.mem_cons,List.not_mem_nil,or_false] at body
        rcases body with h|h|h|h <;> cases h
        · exact pair run b b (LocalReduction.node q) ⟨lane.val,lt⟩ (LocalReduction.localRank q)
            0 1 .relaxed .release
        · exact pair run b b (LocalReduction.node q) (LocalReduction.localRank q) ⟨lane.val,lt⟩
            1 0 .acquire .relaxed
        · exact arrive
        · exact pass
      · simp only [List.mem_cons,List.not_mem_nil,or_false] at body
        rcases body with h|h <;> cases h
        · exact arrive
        · exact pass
    · cases last; exact rel (.returned q e lane)

theorem no_fault {g : Shape} {x ambient cs f}
    (run : Run (launch g) ((launch g).initial (boot g x ambient)) cs f) :
    ¬ Fault (launch g) f := by
  rintro (⟨a,cur,at_,no,why⟩|⟨o,held,bad⟩)
  · cases cur with
    | ready pc => exact no (ready_enabled run at_)
    | waiting h t k =>
      rcases waiting_enabled_or_blocked run at_ with active|blocked
      · exact no active
      · exact why blocked
  · exact no_pending_fault run held bad

#axiomsClean pending_nil_of_stopped
#print_trust_assumptions pending_nil_of_stopped
#axiomsClean delivered_count_pos
#print_trust_assumptions delivered_count_pos
#axiomsClean waiting_enabled_or_blocked
#print_trust_assumptions waiting_enabled_or_blocked
#axiomsClean no_fault
#print_trust_assumptions no_fault
end VeriTile.Bench.T06.HostShard.Stream
