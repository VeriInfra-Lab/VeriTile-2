import bench.dist.tutorials.T03.Proofs.HostRounds
import VeriTile.Dist.HostBarrier

namespace VeriTile.Bench.T03.HostInit
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.HostBarrier
open VeriTile.Dist.CurrentStreamOrder (Action StreamId)
open VeriTile.Dist.StreamJoinOrder (HostStep)
noncomputable section

def proxy (r : Nat) : Agent := .cta ⟨r,[4]⟩
private def hostAction (r : Nat) (site : String) (bank : Nat) : Action := ⟨proxy r,site,bank⟩
private def call (r : Nat) : Call :=
  let stream : StreamId := ⟨r,0⟩
  let submit := fun a : Action => (⟨[(stream,a)],none⟩ : HostStep)
  ⟨r,stream,"T03.init.barrier", [submit (hostAction r "T03.init.zero_" 0),submit (hostAction r "T03.init.zero_" 1),
     submit (hostAction r "T03.init.barrier" 0)],2,proxy r⟩
private def team := [call 0, call 1, call 2, call 3]
def counter : Counter := .rendezvous 1
def arrival : Event := .bump ⟨counter,.add,1,.shmem .release⟩
def acquire : Event := .wait counter .ge 4 (.shmem .acquire)

/-- The host lists both zero submissions ahead of the first barrier on every PE.
They issue no SHMEM put; the plan consequently requires a four-way rendezvous. -/
theorem source_plan (r : Fin 4) :
    (call r).covered = [hostAction r "T03.init.zero_" 0,hostAction r "T03.init.zero_" 1] ∧
    (call r).plan team (fun _ => []) ⟨0,1⟩ = [arrival,acquire] := by fin_cases r <;> decide

/-- Every rank submits on its own stream, and the four admitted team members are distinct. -/
theorem team_admitted (r : Fin 4) :
    (call r).TeamAdmitted team (fun _ => []) := by
  constructor
  · fin_cases r <;> simp [team]
  · decide
  · intro c member
    simp [team] at member
    rcases member with rfl|rfl|rfl|rfl
    all_goals
      refine ⟨rfl,⟨[4],rfl⟩,⟨_,List.mem_singleton_self _⟩,?_,?_,?_⟩
      · intro u hu; cases hu
      · intro _ _ _ h; cases h
      · intro _ _ _ h; cases h

def signal (r : Nat) (p : Addr) : Bool :=
  decide (p.space = .global r ∧ (p.region = "flag0" ∨ p.region = "flag1") ∧ p.offset < 4)

/-- The signed zero storage in a physical NVSHMEM signal cell, viewed by the
K3 client using its typed natural-number flag port. -/
private def zero : MemCell :=
  .of .nat (((Frontend.SignalRegion.Reading.nvshmem Bool.true).fromStorage "T03 signal" (.of .int 0)).toOption.get (by decide))
private def clearRank (s : DistState) (r : Nat) : DistState :=
  {s with cell := fun p => if signal r p then zero else s.cell p}
private def fill (a : Agent) : Segment :=
  ⟨a,fun s => some (clearRank s a.rankOf),fun _ => ∅,fun _ => {p | signal a.rankOf p}⟩
private def idle (a : Agent) : Segment := ⟨a,some,fun _ => ∅,fun _ => ∅⟩
private def evt (pc : Nat) := if pc = 0 then arrival else acquire
private def seg (a : Agent) (pc : Nat) := if pc = 0 then fill a else idle a
private def emit (a : Agent) (n : Nat) : Emission := ⟨a,evt n,.noValue⟩

def launch (w : CellWrites) : Launch Nat where
  program a := ⟨seg a,fun pc _ => if pc < 2 then .emitGroup (emit a pc) [] (fun _ => pc+1) else .finish⟩
  start a := if a ∈ [proxy 0,proxy 1,proxy 2,proxy 3] then some 0 else none
  symm := fun _ => Bool.false
  reach := .ownRank
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster c := if c = counter then some [proxy 0,proxy 1,proxy 2,proxy 3] else none
  cells := w

private def before (s : Config Nat) (r pc : Nat) : Config Nat :=
  let a := proxy r
  {s with
    mem := if pc=0 then clearRank s.mem r else s.mem
    history := s.history ++ [.segment a ((seg a pc).reads s.mem) ((seg a pc).writes s.mem)]
    pc := Function.update s.pc a (some (.waiting (emit a pc) [] (fun _ => pc+1)))}

private def after (s : Config Nat) (r pc : Nat) : Config Nat :=
  let m := before s r pc
  {m with
    history := m.history ++ [.issued (proxy r) (emit (proxy r) pc)]
    pc := Function.update m.pc (proxy r) (some (.ready (pc+1)))}

private def noPuts (s : Machine) : Prop :=
  s.trace.all (fun x => match x.2 with | .initiate _ => Bool.false | _ => Bool.true) = Bool.true

private theorem clear {s : Machine} (h : noPuts s) (p : Addr) : ¬ InFlight s.trace p := by
  rintro ⟨t,pos,_⟩
  have z : s.trace.countP (fun x => x.2 = .initiate t) = 0 := by
    apply List.countP_eq_zero.mpr
    rintro ⟨a,e⟩ he test
    have eq : e = .initiate t := by simpa using test
    subst e
    have f := List.all_eq_true.mp h _ he
    contradiction
  simp [Transfer.pending,z] at pos

private theorem park {w} {s : Config Nat} {r pc : Nat} (pos : s.pc (proxy r) = some (.ready pc))
    (small : pc < 2) (clean : noPuts s.toMachine) :
    step (launch w) s (.agent (proxy r)) (before s r pc) := by
  let a := proxy r
  have ok : ∀ p ∈ (seg a pc).reads s.mem ∪ (seg a pc).writes s.mem, AccessibleAt (launch w).symm a p ∧ ¬ InFlight s.trace p := by
    intro p hp
    refine ⟨?_,clear clean _⟩
    by_cases first : pc = 0
    · simp [seg,first,fill,signal,proxy,a,Agent.rankOf] at hp
      simp [AccessibleAt,Accessible,hp.1,proxy,a,Agent.rankOf]
    · simp [seg,first,idle] at hp
  have ran : (seg a pc).run s.mem = some (if pc=0 then clearRank s.mem r else s.mem) := by
    by_cases h : pc = 0 <;> simp [seg,h,fill,idle,a,proxy,Agent.rankOf]
  have own : (seg a pc).agent = a := by by_cases h : pc=0 <;> simp [seg,h,fill,idle]
  simpa only [launch,before,if_pos small,Next.cursor,a] using @step.segment _ (launch w) s a pc (seg a pc) _ pos rfl own ok ran

private theorem commit {w} {s : Config Nat} {r pc : Nat} (small : pc < 2) (empty : s.pending = [])
    (effect : Fire (launch w) (before s r pc).toMachine (emit (proxy r) pc) (before s r pc).mem s.pending none) :
    step (launch w) (before s r pc) (.agent (proxy r)) (after s r pc) := by
  have noAcc : (emit (proxy r) pc).event.accesses = [] := by
    interval_cases pc <;> rfl
  apply step.fire (h := emit (proxy r) pc) (t := []) (k := fun _ => pc+1) (values := [none])
    (by simp [before])
  · simp only [List.mem_singleton]; rintro _ rfl; rfl
  · exact .cons (by intro k p m h; simp [noAcc] at h) (by intro k p m h; simp [noAcc] at h)
      (by rintro (⟨x,h,_⟩ | ⟨_,x,h,_⟩) <;> simp [before,empty] at h) effect (.nil _)

private theorem arrives {w s r} (pc : s.pc (proxy r) = some (.ready 0)) (clean : noPuts s.toMachine)
    (empty : s.pending = []) (n : Nat) (count : (before s r 0).count? (launch w).initialCount counter = some n) :
    Run (launch w) s [.agent (proxy r),.agent (proxy r)] (after s r 0) :=
  .cons (park pc (by decide) clean) (.cons (commit (by decide) empty (Fire.bump _ _ n (fun _ => count))) (.nil _))

private theorem passes {w s r} (pc : s.pc (proxy r) = some (.ready 1)) (clean : noPuts s.toMachine)
    (empty : s.pending = []) (count : (before s r 1).count? (launch w).initialCount counter = some 4) :
    Run (launch w) s [.agent (proxy r),.agent (proxy r)] (after s r 1) :=
  .cons (park pc (by decide) clean) (.cons (commit (by decide) empty (Fire.wait _ _ .ge 4 _ 4 count (by exact Nat.le_refl _))) (.nil _))

private theorem join {P} {l : Launch P} {s m f : Config P} {cs ds}
    (a : Run l s cs m) (b : Run l m ds f) : Run l s (cs++ds) f := by
  induction a with | nil => exact b | cons step _ ih => exact .cons step (ih b)

private def retired (s : Config Nat) (r : Nat) : Config Nat :=
  let a := proxy r
  {s with pc := Function.update s.pc a none, history := s.history ++ [.segment a ∅ ∅]}
private theorem retire {w s r} (p : s.pc (proxy r) = some (.ready 2)) :
    step (launch w) s (.agent (proxy r)) (retired s r) := by
  simpa [launch,retired,seg,idle,Next.cursor] using
    @step.segment _ (launch w) s (proxy r) 2 (idle (proxy r)) s.mem p rfl rfl (by simp [idle]) rfl

private def three (w : CellWrites) (σ : DistState) := after (after (after ((launch w).initial σ) 0 0) 1 0) 2 0
private def four (w : CellWrites) (σ : DistState) := after (three w σ) 3 0
private def acquired (w : CellWrites) (σ : DistState) := after (after (after (after (four w σ) 0 1) 1 1) 2 1) 3 1
private def terminal (w : CellWrites) (σ : DistState) := retired (retired (retired (retired (acquired w σ) 0) 1) 2) 3

def choices : Schedule := [0,1,2,3].flatMap (fun r => ([.agent (proxy r),.agent (proxy r)] : List Choice))
def schedule := choices ++ choices ++ [0,1,2,3].map (fun r => Choice.agent (proxy r))

private theorem first_three (w : CellWrites) (σ : DistState) :
    Run (launch w) ((launch w).initial σ) (choices.take 6) (three w σ) := by
  let s := (launch w).initial σ
  have a := arrives (w:=w) (s:=s) (r:=0) (by rfl') rfl rfl 0 rfl
  have b := arrives (w:=w) (s:=after s 0 0) (r:=1) (by rfl') rfl rfl 1 rfl
  have c := arrives (w:=w) (s:=after (after s 0 0) 1 0) (r:=2) (by rfl') rfl rfl 2 rfl
  exact join a (join b c)

/-- Three ranks have filled and arrived. The GE4 really can be parked but
cannot issue until another PE arrives. -/
theorem missing_rank (w : CellWrites) (σ : DistState) :
    ∃ pre stop, Run (launch w) ((launch w).initial σ) (choices.take 6) pre ∧
    step (launch w) pre (.agent (proxy 0)) stop ∧
    stop.pc (proxy 0) = some (.waiting (emit (proxy 0) 1) [] (fun _ => 2)) ∧
    ¬ ∃ m p v, Fire (launch w) stop.toMachine (emit (proxy 0) 1) m p v := by
  let pre := three w σ
  let stop := before pre 0 1
  refine ⟨pre,stop,first_three w σ,park (by rfl') (by decide) rfl,by rfl',?_⟩
  rintro ⟨m,p,v,h⟩
  cases h with | wait _ _ _ _ _ n count active =>
    have old : stop.count? (launch w).initialCount counter = some 3 := rfl
    change stop.count? (launch w).initialCount counter = some n at count
    rw [old] at count; cases count
    exact (by change ¬4 ≤ 3; decide : ¬ Cmp.ge.holds 3 4) active

set_option maxHeartbeats 1800000 in
private theorem runAll (w : CellWrites) (σ : DistState) :
    Run (launch w) ((launch w).initial σ) schedule (terminal w σ) := by
  let s := four w σ
  have last := arrives (w:=w) (s:=three w σ) (r:=3) (by rfl') rfl rfl 3 rfl
  have a := passes (w:=w) (s:=s) (r:=0) (by rfl') rfl rfl rfl
  have b := passes (w:=w) (s:=after s 0 1) (r:=1) (by rfl') rfl rfl rfl
  have c := passes (w:=w) (s:=after (after s 0 1) 1 1) (r:=2) (by rfl') rfl rfl rfl
  have d := passes (w:=w) (s:=after (after (after s 0 1) 1 1) 2 1) (r:=3) (by rfl') rfl rfl rfl
  let f := acquired w σ
  have exit_ : Run (launch w) f _ (terminal w σ) := .cons (retire (r:=0) (by rfl')) (.cons
    (retire (r:=1) (by rfl')) (.cons (retire (r:=2) (by rfl')) (.cons (retire (r:=3) (by rfl')) (.nil _))))
  have allSteps := join (first_three w σ) (join last (join a (join b (join c (join d exit_)))))
  exact allSteps

def flag (r : Fin 4) (bank : Fin 2) (slot : Fin 4) : Addr :=
  ⟨.global r,HostRounds.bankName Bool.true bank.val,slot⟩

/-- The four stream proxies actually arrive, issue all four GE4 acquires
and retire. The 32 selected signal cells now contain typed zero, and the
same physical memory supplies the next K3 invocation. -/
theorem barrier (w : CellWrites) (σ : DistState) :
    ∃ f, Run (launch w) ((launch w).initial σ) schedule f ∧ Complete f ∧
    (∀ r : Fin 4, f.history[9+2*r.val]? = some (.issued (proxy r) (emit (proxy r) 1))) ∧
    (∀ r b i, f.mem.cell (flag r b i) = .of .nat 0) ∧
    (∀ p, (∀ r : Fin 4, signal r p = Bool.false) → f.mem.cell p = σ.cell p) := by
  refine ⟨terminal w σ,runAll w σ,⟨?_,by simp [terminal,retired,acquired,four,three,after,before,Launch.initial]⟩,?_,?_,?_⟩
  · intro a
    by_cases a0 : a=proxy 0 <;> by_cases a1 : a=proxy 1 <;> by_cases a2 : a=proxy 2 <;> by_cases a3 : a=proxy 3 <;>
      simp_all [terminal,retired,acquired,four,three,after,before,Launch.initial,launch,Function.update]
  · intro r; fin_cases r <;> rfl'
  · intro r b i; fin_cases r <;> fin_cases b <;> fin_cases i <;> rfl
  · intro p outside
    change (clearRank (clearRank (clearRank (clearRank σ 0) 1) 2) 3).cell p = σ.cell p
    have z0 : signal 0 p = Bool.false := outside 0
    have z1 : signal 1 p = Bool.false := outside 1
    have z2 : signal 2 p = Bool.false := outside 2
    have z3 : signal 3 p = Bool.false := outside 3
    simp [clearRank,z0,z1,z2,z3]

#axiomsClean team_admitted
#axiomsClean source_plan
#axiomsClean missing_rank
#axiomsClean barrier

/-- PE0's first host copy writes its own two-byte source slice after the
initialization barrier. The rest of the physical memory is retained. -/
def stageOwner (s : DistState) (x : Fin 2 → Byte) :=
  (s.putCell (HostRounds.byte .first 0 0) (byteCell (x 0))).putCell
    (HostRounds.byte .first 0 1) (byteCell (x 1))

/-- After the four-PE initializer run, stage the first owner's bytes. The selected
K3 PE1 wait cannot issue before delivery and actually fires in the completed
two-role schedule. The delivered int8 values are the selected
S7 allgather coordinates. The other communication CTAs are outside this run. -/
theorem first_delivery (w : CellWrites) (σ : DistState) (x : Fin 4 → Fin 2 → Byte) :
    ∃ cut f, Run (launch w) ((launch w).initial σ) schedule cut ∧ Complete cut ∧
    (∀ r b i, cut.mem.cell (flag r b i) = .of .nat 0) ∧
    (¬ ∃ m ps v, Fire (HostRounds.launch .first w)
      (HostRounds.issuedState .first w (stageOwner cut.mem (x 0))).toMachine (HostRounds.poll .first) m ps v) ∧
    HostRounds.Completed .first w (stageOwner cut.mem (x 0)) f ∧
    (∀ i : Fin 2, ((f.mem.cell (HostRounds.byte .first 1 i)).readAs .int).map (fun z => (z:ℝ)) =
      some (allGather (tensor x) 1 (finProdFinEquiv ((0:Fin 4),i),()))) := by
  obtain ⟨cut,init,done_,_,flags,_⟩ := barrier w σ
  let start := stageOwner cut.mem (x 0)
  obtain ⟨f,run,dest,_⟩ := HostRounds.complete_call .first w start
  have stale : (start.cell (HostRounds.flag .first)).readAs .nat = some 0 := by
    simp only [start,stageOwner,DistState.cell_putCell_ne _ (by decide : HostRounds.flag .first ≠ HostRounds.byte .first 0 1),
      DistState.cell_putCell_ne _ (by decide : HostRounds.flag .first ≠ HostRounds.byte .first 0 0)]
    change (cut.mem.cell (flag 1 1 0)).readAs .nat = some 0
    rw [flags]; rfl
  refine ⟨cut,f,init,done_,flags,?_,run,?_⟩
  · rintro ⟨m,ps,v,fire⟩
    exact HostRounds.stale_blocks .first w start (by rw [stale]; decide) fire
  · intro i
    have owner : start.cell (HostRounds.byte .first 0 i) = byteCell (x 0 i) := by
      fin_cases i <;> simp [start,stageOwner,DistState.cell_putCell_ne _ (by decide : HostRounds.byte .first 0 0 ≠ HostRounds.byte .first 0 1)]
    rw [dest,owner,allGather_apply]
    rfl

#axiomsClean first_delivery
#print_trust_assumptions first_delivery

end
end VeriTile.Bench.T03.HostInit
