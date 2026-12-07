import bench.dist.tutorials.T06.Proofs.NativeBankRun

/-! A T06-local interleaving of the two K11 launches in the pinned node loop.
CO:168 ends each CTA with __syncthreads(). T06 calls the kernel on the same
per-rank stream and context for each target node. Consequently launch number
qualifies the CTA phase, while both launches share every physical cell.
Each move below runs the signed S4 executor on that invocation's own
control history. The shared executor has no multi-launch embedding here. -/
namespace VeriTile.Bench.T06.NativeBank.Epochs
open VeriTile.Dist VeriTile.Tests.E2ReadsFromDetermined VeriTile.Bench.T06.NativeBank
open VeriTile.Bench.T06.NativeSite
variable [place : Placement]
open private arrival returning from bench.dist.tutorials.T06.Proofs.NativeBank
open private initialModel initialized checkedStep team slots sweep Turn.before Turn.after
  base script_one from bench.dist.tutorials.T06.Proofs.NativeBankRun

/-- The two instances of source phase zero have distinct names in a combined
trace. Word addresses, their operations and all other events are unchanged. -/
def qualify (e : Fin 2) : Event → Event
  | .bump ⟨.phase c 0,op,n,m⟩ => .bump ⟨.phase c e.val,op,n,m⟩
  | .wait (.phase c 0) cmp n m => .wait (.phase c e.val) cmp n m
  | ev => ev

theorem qualified_controls (e r : Fin 2) (t : Fin 128) :
    qualify e (arrival r t).event = .bump ⟨.phase (cta r) e.val,.add,1,.atomic .cta .release⟩ ∧
    qualify e (returning r t).event = .wait (.phase (cta r) e.val) .ge 128 (.atomic .cta .acquire) := ⟨rfl,rfl⟩

omit place in
theorem persistent_word (e : Fin 2) (p : Addr) (op n m cmp) :
    qualify e (.bump ⟨.word p,op,n,m⟩) = .bump ⟨.word p,op,n,m⟩ ∧
    qualify e (.wait (.word p) cmp n m) = .wait (.word p) cmp n m := ⟨rfl,rfl⟩

inductive Command where
  | enter (rank : Fin 2)
  | move (call : Fin 2) (turn : Turn)

structure State where
  invocation : Fin 2 → Config Nat
  entered : Fin 2 → Bool

noncomputable def initial (w : CellWrites) (mem : DistState) : State :=
  ⟨fun _ => (bankLaunch 1 w).initial mem, fun _ => Bool.false⟩

private def enter (s : State) (r : Fin 2) : State := {s with entered := Function.update s.entered r Bool.true}
private def store (s : State) (e : Fin 2) (f : Config Nat) : State :=
  {s with invocation := fun k => if k = e then f else {s.invocation k with mem := f.mem}}

omit place in
theorem shared_memory (s : State) (e : Fin 2) (f : Config Nat) (k : Fin 2) :
    ((store s e f).invocation k).mem = f.mem := by simp [store]; split <;> rfl

/-- An enter enables the next call of one rank only after *all* 128 of its
old source cursors have finished. A move replays a real single-invocation S4
fragment at the current shared memory and emits the specified source group.
The other invocation keeps its own control state and receives the exact memory. -/
inductive Step (w : CellWrites) : State → Command → State → Prop where
  | enterRank {s r} (once : s.entered r = Bool.false)
      (finished : ∀ t, ((s.invocation 0).pc (owner (r,t))) = none) :
      Step w s (.enter r) (enter s r)
  | runGroup {s e} (t : Turn) {cs f}
      (stream : e = 0 ∨ s.entered t.who.1 = Bool.true)
      (run : Run (bankLaunch 1 w) (s.invocation e) cs f)
      (issued : f.history = (s.invocation e).history ++ t.history) :
      Step w s (.move e t) (store s e f)

/-- One unfinished lane suffices to reject this rank's next stream launch.
It says nothing about whether another rank is allowed to enter. -/
theorem cannot_enter {w s r t} (active : (s.invocation 0).pc (owner (r,t)) ≠ none) :
    ¬ ∃ f, Step w s (.enter r) f := by
  rintro ⟨f,step⟩
  cases step with
  | enterRank _ finished => exact active (finished t)

theorem next_group_requires_entry {w s t f} (step : Step w s (.move 1 t) f) :
    s.entered t.who.1 = Bool.true := by
  cases step with
  | runGroup _ stream _ _ => simpa using stream

inductive RunCalls (w : CellWrites) : State → List Command → State → Prop where
  | nil (s) : RunCalls w s [] s
  | cons {s c m cs f} : Step w s c m → RunCalls w m cs f → RunCalls w s (c::cs) f

private structure Check where
  views : Fin 2 → Model
  bit : Fin 2 × Fin 2 → Nat
  entered : Fin 2 → Bool

private def start : Check := ⟨fun _ => initialModel,fun _ => 0,fun _ => Bool.false⟩
private def atCall (m : Check) (e : Fin 2) : Model := {m.views e with bit := m.bit}

private def enabled (m : Check) : Command → Bool
  | .enter r => !m.entered r && (List.finRange 128).all (fun t => ((m.views 0).pc (r,t)).isNone)
  | .move e t => (e == 0 || m.entered t.who.1) && t.enabled (atCall m e)

private def advance (m : Check) : Command → Check
  | .enter r => {m with entered := Function.update m.entered r Bool.true}
  | .move e t =>
    let f := t.advance (atCall m e)
    {m with views := Function.update m.views e f,bit := f.bit}

private def OK (m : Check) : List Command → Bool
  | [] => Bool.true
  | c :: cs => enabled m c && OK (advance m c) cs

private def finish (m : Check) (cs : List Command) := cs.foldl advance m
private def Holds (init : DistState) (m : Check) (s : State) :=
  (∀ e, Matches (atCall m e) init (s.invocation e)) ∧ s.entered = m.entered

private theorem step_sound (w : CellWrites) (init : DistState) (m : Check) (s : State) (c : Command)
    (rep : Holds init m s) (on : enabled m c) :
    ∃ f, Step w s c f ∧ Holds init (advance m c) f := by
  obtain ⟨view,opened⟩ := rep
  cases c with
  | enter r =>
    obtain ⟨no,all⟩ := Bool.and_eq_true_iff.mp on
    refine ⟨_,.enterRank (by simpa [opened] using no) (fun t => ?_),fun k => view k,?_⟩
    · have off := List.all_eq_true.mp all t (List.mem_finRange t)
      rw [(view 0).pc]; simp only [atCall,Option.isNone_iff_eq_none.mp off]; rfl
    · simp [enter,advance,opened]
  | move e t =>
    obtain ⟨stream,ready⟩ := Bool.and_eq_true_iff.mp on
    obtain ⟨cs,f,rr,rep,log⟩ := checkedStep t w init _ (atCall m e) (view e) ready
    refine ⟨_,.runGroup t (by simpa [opened] using stream) rr log,fun k => ?_,opened⟩
    by_cases eq : k = e
    · subst k; simpa [store,atCall,advance,Function.update_self] using rep
    · simp only [store,atCall,advance,Function.update_of_ne eq,if_neg eq]
      exact ⟨(view k).pc,(view k).inactive,rep.bits,rep.frame,(view k).count,(view k).idle,(view k).quiet⟩

private theorem replay (w : CellWrites) (init : DistState) (m : Check) (s : State)
    (rep : Holds init m s) (cs : List Command) (ok : OK m cs) :
    ∃ f, RunCalls w s cs f ∧ Holds init (finish m cs) f := by
  induction cs generalizing s m with
  | nil => exact ⟨s,.nil s,rep⟩
  | cons c cs ih =>
    obtain ⟨first,rest⟩ := Bool.and_eq_true_iff.mp ok
    obtain ⟨mid,step,h⟩ := step_sound w init m s c rep first
    obtain ⟨f,after_,fin⟩ := ih _ _ h rest
    exact ⟨f,.cons step after_,fin⟩

private def publications := slots.map (fun q => Turn.publish q.1 q.2)
private def resets := slots.map (fun q => Turn.reset q.1 q.2)
private def control := team.map Turn.arrive ++ team.map Turn.leave ++ team.map Turn.finish
private def fromRank (r : Fin 2) (ts : List Turn) := ts.filter (fun t => t.who.1 == r)
private def moves (e : Fin 2) (ts : List Turn) := ts.map (Command.move e)

/-- PE2 publishes to the still-running PE3 from its *next* invocation. -/
def overlapPrefix : List Command :=
  moves 0 (publications ++ resets ++ fromRank 0 control) ++ [.enter 0] ++
    moves 1 (fromRank 0 publications)

def overlapTail : List Command :=
  moves 0 (fromRank 1 control) ++ [.enter 1] ++ moves 1 (fromRank 1 publications ++ resets ++ control)

private def slice (e : Fin 2) : Command → History
  | .enter _ => []
  | .move k t => if e = k then t.history else []

/-- The visible control history of each invocation is exactly the chronological
projection of the local host run, including the intervals where the other
invocation owns the physical memory. -/
theorem projection {w s cs f} (run : RunCalls w s cs f) (e : Fin 2) :
    (f.invocation e).history = (s.invocation e).history ++ cs.flatMap (slice e) := by
  induction run with
  | nil _ => simp
  | @cons s c m cs f step _ ih =>
    have head : (m.invocation e).history = (s.invocation e).history ++ slice e c := by
      cases step with
      | enterRank => simp [enter,slice]
      | @runGroup k t ch g stream rr history =>
        by_cases same : e = k
        · subst e; simpa [store,slice] using history
        · simp [store,slice,same]
    rw [ih,head]
    simp [List.append_assoc]

/-- Signed counter values on the combined, invocation-qualified event trace.
Each event comes from the actual S4 fragment stored at that position. -/
def visible (cs : List Command) : Trace := cs.flatMap fun c =>
  match c with
  | .enter _ => []
  | .move e t => (t.history.filterMap Occurrence.event?).map fun (a,ev) => (a,qualify e ev)

set_option maxRecDepth 128000 in
set_option maxHeartbeats 5000000 in
theorem visible_counts :
    let count cs e r := Counter.value (fun _ => 0) (visible cs) (.phase (cta r) e)
    count overlapPrefix 0 0 = 128 ∧ count overlapPrefix 0 1 = 0 ∧
    count overlapPrefix 1 0 = 0 ∧ count overlapPrefix 1 1 = 0 ∧
    ∀ e r : Fin 2, count (overlapPrefix ++ overlapTail) e.val r = 128 := by
  rcases place with ⟨node⟩
  fin_cases node <;> dsimp only <;> refine ⟨by decide +kernel,by decide +kernel,by decide +kernel,by decide +kernel,?_⟩
  all_goals intro e r; fin_cases e <;> fin_cases r <;> decide +kernel

private def stop := finish start overlapPrefix
private def last := finish stop overlapTail

set_option maxRecDepth 128000 in
set_option maxHeartbeats 6000000 in
omit place in
private theorem okPrefix : OK start overlapPrefix := by decide +kernel

set_option maxRecDepth 128000 in
set_option maxHeartbeats 6000000 in
omit place in
private theorem okTail : OK stop overlapTail := by decide +kernel

private def closed (m : Check) :=
  (List.finRange 2).all (fun e => team.all (fun u => ((atCall m e).pc u).isNone))

set_option maxRecDepth 128000 in
set_option maxHeartbeats 6000000 in
omit place in
private theorem facts :
    stop.entered 0 = Bool.true ∧ stop.entered 1 = Bool.false ∧
    (atCall stop 0).pc (1,2) = some 0 ∧ (atCall stop 1).pc (0,1) = some 1 ∧
    stop.bit (1,0) = 1 ∧ closed last ∧
    (List.finRange 2).all (fun d => (List.finRange 2).all (fun s => last.bit (d,s) == 0)) := by
  decide +kernel

private theorem complete_of {init : DistState} {s : State}
    (rep : Holds init last s) (e : Fin 2) : Complete (s.invocation e) := by
  obtain ⟨view,_⟩ := rep
  refine ⟨?_,by rw [(view e).idle]; simp⟩
  intro a
  classical
  by_cases h : ∃ u, owner u = a
  · obtain ⟨u,rfl⟩ := h
    have all := List.all_eq_true.mp facts.2.2.2.2.2.1 e (List.mem_finRange e)
    have off := List.all_eq_true.mp all u (by
      exact List.mem_flatMap.mpr ⟨u.1,List.mem_finRange _,List.mem_map.mpr ⟨u.2,List.mem_finRange _,Prod.eta _⟩⟩)
    rw [(view e).pc,Option.isNone_iff_eq_none.mp off]; rfl
  · exact (view e).inactive a (not_exists.mp h)

set_option maxRecDepth 128000 in
set_option maxHeartbeats 2000000 in
/-- Both real source programs complete in a T06-local host interleaving.
At the checkpoint PE2 has already published on the next call's PE2→PE3
word, while PE3 thread 2 is at its first arrival of the earlier call.
All other memory is framed, including the signed payload in the external
client. A single global S4 Run for the combined history remains open on #721 under #160. -/
theorem overlap_framed (w : CellWrites) (init : DistState)
    (zero : ∀ d s, (init.cell (NativeSite.word d s)).readAs .nat = some 0) :
    ∃ mid f, RunCalls w (initial w init) overlapPrefix mid ∧ RunCalls w mid overlapTail f ∧
      mid.entered 0 = Bool.true ∧ mid.entered 1 = Bool.false ∧
      (mid.invocation 0).pc (owner (1,2)) = some (.ready 0) ∧
      (mid.invocation 1).pc (owner (0,1)) = some (.ready 1) ∧
      ((mid.invocation 0).mem.cell (NativeSite.word 1 0)).readAs .nat = some 1 ∧
      ((mid.invocation 1).mem.cell (NativeSite.word 1 0)).readAs .nat = some 1 ∧
      (∀ e, Complete (f.invocation e)) ∧
      (∀ e d s, ((f.invocation e).mem.cell (NativeSite.word d s)).readAs .nat = some 0) ∧
      (∀ e p, (∀ d s, NativeSite.word d s ≠ p) → (mid.invocation e).mem.cell p = init.cell p) ∧
      (∀ e p, (∀ d s, NativeSite.word d s ≠ p) → (f.invocation e).mem.cell p = init.cell p) := by
  have first : Holds init start (initial w init) := ⟨fun _ => initialized w init zero,rfl⟩
  obtain ⟨mid,rr,rep⟩ := replay w init start _ first overlapPrefix okPrefix
  obtain ⟨f,rs,rep'⟩ := replay w init stop _ rep overlapTail okTail
  change Holds init stop mid at rep
  change Holds init last f at rep'
  obtain ⟨entered,waiting,old,fresh,one,_,values⟩ := facts
  refine ⟨mid,f,rr,rs,rep.2 ▸ entered,rep.2 ▸ waiting,?_,?_,?_,?_,complete_of rep',?_,?_,?_⟩
  · rw [(rep.1 0).pc,old]; rfl
  · rw [(rep.1 1).pc,fresh]; rfl
  · exact ((rep.1 0).bits (1,0)).trans (congrArg some one)
  · exact ((rep.1 1).bits (1,0)).trans (congrArg some one)
  · intro e d s
    have v := List.all_eq_true.mp (List.all_eq_true.mp values d (List.mem_finRange _)) s (List.mem_finRange _)
    exact ((rep'.1 e).bits (d,s)).trans (congrArg some (beq_iff_eq.mp v))
  · intro e p outside; exact (rep.1 e).frame p (fun q => outside q.1 q.2)
  · intro e p outside; exact (rep'.1 e).frame p (fun q => outside q.1 q.2)

/-- The original two-rank interface to the framed execution. -/
theorem overlap (w : CellWrites) (init : DistState)
    (zero : ∀ d s, (init.cell (NativeSite.word d s)).readAs .nat = some 0) :
    ∃ mid f, RunCalls w (initial w init) overlapPrefix mid ∧ RunCalls w mid overlapTail f ∧
      mid.entered 0 = Bool.true ∧ mid.entered 1 = Bool.false ∧
      (mid.invocation 0).pc (owner (1,2)) = some (.ready 0) ∧
      (mid.invocation 1).pc (owner (0,1)) = some (.ready 1) ∧
      ((mid.invocation 0).mem.cell (NativeSite.word 1 0)).readAs .nat = some 1 ∧
      ((mid.invocation 1).mem.cell (NativeSite.word 1 0)).readAs .nat = some 1 ∧
      (∀ e, Complete (f.invocation e)) ∧
      (∀ e d s, ((f.invocation e).mem.cell (NativeSite.word d s)).readAs .nat = some 0) ∧
      (∀ e p, (∀ d s, NativeSite.word d s ≠ p) → (f.invocation e).mem.cell p = init.cell p) := by
  obtain ⟨mid,f,rr,rs,entered,waiting,old,fresh,v₀,v₁,done_,zero_,_,frame⟩ := overlap_framed w init zero
  exact ⟨mid,f,rr,rs,entered,waiting,old,fresh,v₀,v₁,done_,zero_,frame⟩

#axiomsClean overlap_framed
#axiomsClean qualified_controls
#axiomsClean persistent_word
#axiomsClean cannot_enter
#axiomsClean next_group_requires_entry
#axiomsClean projection
#axiomsClean visible_counts
#axiomsClean overlap
#print_trust_assumptions overlap
end VeriTile.Bench.T06.NativeBank.Epochs
