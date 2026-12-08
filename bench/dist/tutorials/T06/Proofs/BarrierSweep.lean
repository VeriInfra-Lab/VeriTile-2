import bench.dist.tutorials.T06.Proofs.WorldRun
import bench.dist.tutorials.T06.CounterRuns
namespace VeriTile.Bench.T06.WorldBarrier
open VeriTile.Dist
open private events idle from bench.dist.tutorials.T06.Proofs.WorldRun
open VeriTile.Bench.T06.TransferHandoff
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private runBalance balanced from bench.dist.tutorials.T06.CounterRuns

private def Reachable (w : CellWrites) (init : DistState) (s : Config Nat) :=
  ∃ cs, Run (launch Bool.true w) ((launch Bool.true w).initial init) cs s

private theorem appendRun {l : Launch P} {s m f : Config P} {xs ys}
    (first : Run l s xs m) (next : Run l m ys f) : Run l s (xs ++ ys) f := by
  induction first with
  | nil => exact next
  | cons one _ ih => exact .cons one (ih next)

private theorem taken {w : CellWrites} {init : DistState} {s f : Config Nat} {cs}
    (atS : Reachable w init s) (steps : Run (launch Bool.true w) s cs f) : Reachable w init f :=
  let ⟨pre,run⟩ := atS
  ⟨pre ++ cs, appendRun run steps⟩

private theorem clear {w : CellWrites} {init : DistState} {s : Config Nat}
    (atS : Reachable w init s) (empty : s.pending = []) (p : Addr) : ¬ InFlight s.trace p := by
  obtain ⟨cs,run⟩ := atS
  intro ⟨t,active,_⟩
  have b := runBalance run t (by simp [balanced,Launch.initial,Machine.trace])
  unfold balanced at b
  rw [empty] at b
  simp only [List.countP_nil,Nat.add_zero] at b
  unfold Transfer.pending at active
  omega

def srcOf (r : Rank) : Addr := ⟨.global r,"rs_per_node",(1+r/2)%2⟩
def dstOf (r : Rank) : Addr := ⟨.global (r%2+((1+r/2)%2)*2),"p2p",r/2⟩

private theorem fields (r : Rank) : (transfer r).src = [srcOf r] ∧ (transfer r).dst = [dstOf r] ∧
    (transfer r).nbi = Bool.false ∧ (transfer r).completion = some ⟨.delivered (issuer r),.add,1,.shmem .release⟩ := by
  simp [transfer,Tests.T06Put.k12,srcOf,dstOf,issuer]

private def emit (a : Agent) (e : Event) : Emission := ⟨a,e,.noValue⟩
private def parked (s : Config Nat) (a : Agent) (e : Event) (pc : Nat) : Config Nat := {s with
  history := s.history ++ [.segment a ∅ ∅]
  pc := Function.update s.pc a (some (.waiting (emit a e) [] (fun _ => pc+1)))}

private theorem park {joined : Bool} (w : CellWrites) (s : Config Nat) (a : Agent) (e : Event) (pc : Nat)
    (wherePC : s.pc a = some (.ready pc)) (next : (events joined a)[pc]? = some e) :
    step (launch joined w) s (.agent a) (parked s a e pc) := by
  have one := @step.segment _ (launch joined w) s a pc (idle a) s.mem wherePC rfl rfl (by simp [idle]) rfl
  simpa [launch,next,parked,idle,Next.cursor,emit] using one

private def finishedPut (w : CellWrites) (s : Config Nat) (r : Rank) : Config Nat := {s with
  mem := w.put s.mem (dstOf r) (s.mem.cell (srcOf r))
  history := s.history ++ [.segment (issuer r) ∅ ∅,.issued (issuer r) (emit (issuer r) (.initiate (transfer r))),
    .delivered (issuer r) (transfer r) (s.history.length+1)]
  pc := Function.update s.pc (issuer r) (some (.ready 1)) }

private theorem putRun (w : CellWrites) (init : DistState) (s : Config Nat) (r : Rank)
    (atS : Reachable w init s) (noPend : s.pending = []) (pc : s.pc (issuer r) = some (.ready 0)) :
    Run (launch Bool.true w) s [.agent (issuer r),.agent (issuer r),.delivery (s.history.length+1)] (finishedPut w s r) := by
  let a := issuer r
  let e := Event.initiate (transfer r)
  let m := parked s a e 0
  have opn : step (launch Bool.true w) s (.agent a) m := park w s a e 0 pc (by simp [events,a,issuer,e,Agent.rankOf])
  have atM := taken atS (.cons opn (.nil _))
  have ready : m.pc a = some (.waiting (emit a e) [] (fun _ => 0+1)) := by simp [m,parked]
  let tok : Outstanding := ⟨a,transfer r,s.history.length+1,some [s.mem.cell (srcOf r)]⟩
  let t : Config Nat := { m with
    pending := [tok], history := m.history ++ [.issued a (emit a e)]
    pc := Function.update m.pc a (some (.ready 1)) }
  have issue : step (launch Bool.true w) m (.agent a) t := by
    apply step.fire (a := a) (h := emit a e) (t := []) (k := fun _ => 0+1)
      (final := t.toMachine) (values := [none]) ready
    · intro x h
      simp at h
      subst x
      exact (by simp [a,issuer,Agent.within,Agent.cta?,emit])
    apply FireGroup.cons (mem := s.mem) (pending := [tok]) (v := none)
    · intro k p m hp
      change (k,p,m) ∈ (Event.initiate (transfer r)).accesses at hp
      simp [Event.accesses,(fields r).1,(fields r).2.2.1] at hp
      obtain ⟨_,rfl,_⟩ := hp
      exact ⟨trivial,Or.inl rfl⟩
    · exact fun _ p _ _ => clear atM noPend p
    · rintro (⟨o,ho,_⟩ | ⟨_,o,ho,_⟩) <;> simp [m,parked,noPend] at ho
    · have h := Fire.initiate (l := launch Bool.true w) (s := m.toMachine) a (transfer r)
          (by simp [(fields r).1,(fields r).2.1])
      simpa [tok,m,parked,e,emit,(fields r).1,(fields r).2.2.1,noPend] using h
    · exact .nil _
  let cnt := Counter.value (launch Bool.true w).initialCount t.trace (.delivered a)
  have delivered := @step.deliver _ (launch Bool.true w) t [] [] tok
    ⟨.delivered a,.add,1,.shmem .release⟩ cnt rfl (fields r).2.2.2 (fun _ => rfl) (by simp)
    (by intro _ h; cases h) (by
      intro k p m hp
      change (k,p,m) ∈ (Event.complete (transfer r)).accesses at hp
      simp [Event.accesses,(fields r).2.1,(fields r).2.2.1,(fields r).2.2.2, Bump.accesses] at hp
      obtain ⟨_,rfl,_⟩ := hp
      exact ⟨trivial,Or.inr rfl⟩) (by simp)
  apply Run.cons opn (Run.cons issue (Run.cons _ (.nil _)))
  convert delivered using 1
  simp [finishedPut,t,tok,m,parked,e,a,emit,noPend,Function.update_idem,deliverMemory,bumpMem,launch,(fields r).2.1]

private def synced (s : Config Nat) (r pc : Nat) (e : Event) : Config Nat := {s with
    history := s.history ++ [.segment (proxy r) ∅ ∅,.issued (proxy r) (emit (proxy r) e)]
    pc := Function.update s.pc (proxy r) (some (.ready (pc+1)))}

private theorem syncRun {joined : Bool} (w : CellWrites) (s : Config Nat) (r pc : Nat) (e : Event)
    (atPC : s.pc (proxy r) = some (.ready pc)) (op : (events joined (proxy r))[pc]? = some e)
    (empty : s.pending = []) (noAccess : e.accesses = [])
    (fire : Fire (launch joined w) (parked s (proxy r) e pc).toMachine (emit (proxy r) e)
      s.mem s.pending none) :
    Run (launch joined w) s [.agent (proxy r),.agent (proxy r)] (synced s r pc e) := by
  let a := proxy r
  let m := parked s a e pc
  apply Run.cons (park w s a e pc atPC op)
  have cursor : m.pc a = some (.waiting (emit a e) [] (fun _ => pc+1)) := by simp [m,parked]
  have step1 := @step.fire _ (launch joined w) m a (emit a e) [] (fun _ => pc+1)
    (⟨s.mem,m.history ++ [.issued a (emit a e)],s.pending⟩ : Machine) [none] cursor (by
      intro x hx
      simp at hx; subst x; simp [emit,a,proxy,Agent.within,Agent.cta?])
    (.cons (fun _ _ _ h => by simp [emit,noAccess] at h)
      (fun _ _ _ h => by simp [emit,noAccess] at h)
      (by rintro (⟨o,ho,_⟩ | ⟨_,o,ho,_⟩) <;> simp [m,parked,empty] at ho) fire (.nil _))
  apply Run.cons _ (.nil _)
  simpa [synced,m,parked,a,Function.update_idem] using step1

private theorem count_parked {joined : Bool} (w : CellWrites) (s : Config Nat) (r pc : Nat) (e : Event) (c : Counter) :
    (parked s (proxy r) e pc).count? (launch joined w).initialCount c =
      s.count? (launch joined w).initialCount c := by
  cases c <;> simp [parked,Machine.count?,Machine.trace,Occurrence.event?]

private def value (s : Config Nat) (c : Counter) :=
  Counter.value (fun _ => 0) s.trace c

private theorem observed {joined : Bool} (w : CellWrites) (s : Config Nat) (c : Counter) (h : ∀ p, c ≠ .word p) :
    s.count? (launch joined w).initialCount c = some (value s c) := by
  have init : (launch joined w).initialCount = (fun _ => 0) := by
    funext k; cases k <;> rfl
  rw [init]
  cases c <;> first | rfl | exact (h _ rfl).elim

private theorem waitRun {joined : Bool} (w : CellWrites) (s : Config Nat) (r pc : Nat) (c : Counter) (n : Nat)
    (atPC : s.pc (proxy r) = some (.ready pc))
    (op : (events joined (proxy r))[pc]? = some (.wait c .ge n (.shmem .acquire)))
    (empty : s.pending = []) (cn : ∀ p, c ≠ .word p) (en : n ≤ value s c) :
    Run (launch joined w) s [.agent (proxy r),.agent (proxy r)] (synced s r pc (.wait c .ge n (.shmem .acquire))) := by
  let e := Event.wait c .ge n (.shmem .acquire)
  apply syncRun w s r pc e atPC op empty (by cases c <;> first | rfl | exact (cn _ rfl).elim)
  have fired := Fire.wait (l := launch joined w) (s := (parked s (proxy r) e pc).toMachine)
    (proxy r) c .ge n (.shmem .acquire) (value s c) ((count_parked ..).trans (observed w s c cn)) en
  cases c <;> first | exact fired | exact (cn _ rfl).elim

private theorem arriveRun {joined : Bool} (w : CellWrites) (s : Config Nat) (r pc : Nat)
    (atPC : s.pc (proxy r) = some (.ready pc)) (op : (events joined (proxy r))[pc]? = some arrive)
    (empty : s.pending = []) :
    Run (launch joined w) s [.agent (proxy r),.agent (proxy r)] (synced s r pc arrive) := by
  apply syncRun w s r pc arrive atPC op empty rfl
  exact Fire.bump _ _ (value s (.rendezvous 1)) (fun _ =>
    (count_parked ..).trans (observed w s _ (by intro p h; cases h)))

private def stopped (s : Config Nat) (a : Agent) : Config Nat := {s with
  history := s.history ++ [.segment a ∅ ∅]
  pc := Function.update s.pc a none}

private theorem stopRun {joined : Bool} (w : CellWrites) (s : Config Nat) (a : Agent) (pc : Nat)
    (atPC : s.pc a = some (.ready pc)) (endCode : (events joined a)[pc]? = none) :
    Run (launch joined w) s [.agent a] (stopped s a) := by
  apply Run.cons _ (.nil _)
  have one := @step.segment _ (launch joined w) s a pc (idle a) s.mem atPC rfl rfl (by simp [idle]) rfl
  simpa [stopped,launch,idle,endCode,Next.cursor] using one

private inductive Turn
  | put (r : Fin 4)
  | acquire (r from_ : Fin 4)
  | arrive (r : Fin 4)
  | leave (r : Fin 4)
  | finishPut (r : Fin 4)
  | finishProxy (r : Fin 4)

private def Turn.whereAt : Turn → Agent × Nat
  | .put r => (issuer r,0)
  | .acquire r k => (proxy r,k)
  | .arrive r => (proxy r,4)
  | .leave r => (proxy r,5)
  | .finishPut r => (issuer r,1)
  | .finishProxy r => (proxy r,6)

private def Turn.advance (w : CellWrites) (s : Config Nat) : Turn → Config Nat
  | .put r => finishedPut w s r
  | .acquire r k => synced s r k (waitFor k)
  | .arrive r => synced s r 4 WorldBarrier.arrive
  | .leave r => synced s r 5 waitAll
  | .finishPut r => stopped s (issuer r)
  | .finishProxy r => stopped s (proxy r)

private def readyAt (c : Option (Cursor Nat)) : Option Nat :=
  match c with | some (.ready pc) => some pc | _ => none

private theorem readyAt_iff (c : Option (Cursor Nat)) (p : Nat) :
    readyAt c = some p ↔ c = some (.ready p) := by
  cases c with
  | none => simp [readyAt]
  | some v => cases v <;> simp [readyAt]

private def Turn.enabled (s : Config Nat) (t : Turn) : Bool :=
  (readyAt (s.pc t.whereAt.1) == some t.whereAt.2) &&
  match t with
  | .acquire _ k => decide (1 ≤ value s (.delivered (issuer k)))
  | .leave _ => decide (4 ≤ value s (.rendezvous 1))
  | _ => Bool.true

private theorem code (r : Fin 4) : events Bool.true (proxy r) = ranks.map waitFor ++ [WorldBarrier.arrive,waitAll] := by
  have ne : proxy r ≠ issuer (proxy r).rankOf := by intro h; exact (by cases h)
  unfold events
  rw [if_neg ne]
  exact (plans r).1

private theorem Turn.execFrom (w : CellWrites) (init : DistState) (s : Config Nat) (t : Turn)
    (atS : Reachable w init s) (nop : s.pending = []) (on : t.enabled s) :
    (∃ cs, Run (launch Bool.true w) s cs (t.advance w s)) ∧ (t.advance w s).pending = [] := by
  obtain ⟨pc,good⟩ := Bool.and_eq_true_iff.mp on
  have rp := (readyAt_iff ..).mp (eq_of_beq pc)
  cases t with
  | put r => exact ⟨⟨_,putRun w init s r atS nop rp⟩,nop⟩
  | acquire r k =>
    have op : (events Bool.true (proxy r))[k.val]? = some (waitFor k) := by
      rw [code]; fin_cases k <;> rfl
    exact ⟨⟨_,waitRun w s r k (.delivered (issuer k)) 1 rp op nop (by intro _ h; cases h)
      (of_decide_eq_true good)⟩,nop⟩
  | arrive r =>
    have op : (events Bool.true (proxy r))[4]? = some WorldBarrier.arrive := by rw [code]; rfl
    exact ⟨⟨_,arriveRun w s r 4 rp op nop⟩,nop⟩
  | leave r =>
    have op : (events Bool.true (proxy r))[5]? = some waitAll := by rw [code]; rfl
    exact ⟨⟨_,waitRun w s r 5 (.rendezvous 1) 4 rp op nop (by intro _ h; cases h)
      (of_decide_eq_true good)⟩,nop⟩
  | finishPut r =>
    have op : (events Bool.true (issuer r))[1]? = none := by simp [events,issuer,Agent.rankOf]
    exact ⟨⟨_,stopRun w s _ 1 rp op⟩,nop⟩
  | finishProxy r =>
    have op : (events Bool.true (proxy r))[6]? = none := by rw [code]; rfl
    exact ⟨⟨_,stopRun w s _ 6 rp op⟩,nop⟩

private def checked (w : CellWrites) (s : Config Nat) : List Turn → Bool
  | [] => Bool.true
  | t::ts => t.enabled s && checked w (t.advance w s) ts

private def outcome (w : CellWrites) (s : Config Nat) (ts : List Turn) :=
  ts.foldl (fun x t => t.advance w x) s

private theorem replayFrom (w : CellWrites) (init : DistState) (s : Config Nat) (ts : List Turn)
    (atS : Reachable w init s) (nop : s.pending = []) (good : checked w s ts) :
    (∃ cs, Run (launch Bool.true w) s cs (outcome w s ts)) ∧ (outcome w s ts).pending = [] := by
  induction ts generalizing s with
  | nil => exact ⟨⟨[],.nil _⟩,nop⟩
  | cons t ts ih =>
    obtain ⟨ok,rest⟩ := Bool.and_eq_true_iff.mp good
    obtain ⟨⟨xs,run⟩,clean⟩ := t.execFrom w init s atS nop ok
    obtain ⟨⟨ys,tail⟩,done_⟩ := ih _ (taken atS run) clean rest
    exact ⟨⟨xs ++ ys,appendRun run tail⟩,done_⟩

private theorem replay (w : CellWrites) (init : DistState) (s : Config Nat) (ts : List Turn)
    (atS : Reachable w init s) (nop : s.pending = []) (good : checked w s ts) :
    Reachable w init (outcome w s ts) ∧ (outcome w s ts).pending = [] := by
  obtain ⟨⟨_,run⟩,drained⟩ := replayFrom w init s ts atS nop good
  exact ⟨taken atS run,drained⟩

private def ps : List (Fin 4) := [0,1,2,3]
private def sweep : List Turn := ps.map Turn.put ++
  ps.flatMap (fun r => ps.map (Turn.acquire r) ++ [.arrive r]) ++
  ps.map Turn.leave ++ ps.map Turn.finishPut ++ ps.map Turn.finishProxy
private def endState (w : CellWrites) (init : DistState) :=
  outcome w ((launch Bool.true w).initial init) sweep

set_option maxRecDepth 40000 in
set_option maxHeartbeats 3200000 in
private theorem sweep_ok (w : CellWrites) (init : DistState) :
    checked w ((launch Bool.true w).initial init) sweep = Bool.true := by rfl'

private theorem completed (w : CellWrites) (init : DistState) :
    Reachable w init (endState w init) ∧ (endState w init).pending = [] :=
  replay w init _ sweep ⟨[],.nil _⟩ rfl (sweep_ok w init)
#axiomsClean completed

private theorem pc_away (w : CellWrites) (ts : List Turn) (s : Config Nat) (a : Agent)
    (away : ∀ r : Fin 4, issuer r ≠ a ∧ proxy r ≠ a) : (outcome w s ts).pc a = s.pc a := by
  induction ts generalizing s with
  | nil => rfl
  | cons t ts ih =>
    change (outcome w (t.advance w s) ts).pc a = _
    rw [ih]
    cases t <;> simp [Turn.advance,finishedPut,synced,stopped,Function.update_of_ne,
      fun r => (away r).1.symm,fun r => (away r).2.symm]

private theorem end_complete (w : CellWrites) (init : DistState) : Complete (endState w init) := by
  refine ⟨?_,fun _ h => by simp [(completed w init).2] at h⟩
  intro a
  by_cases present : ∃ r : Fin 4, a = issuer r ∨ a = proxy r
  · obtain ⟨r,h | h⟩ := present <;> subst a <;> fin_cases r <;> rfl'
  · have away (r : Fin 4) : issuer r ≠ a ∧ proxy r ≠ a :=
      ⟨fun h => present ⟨r,Or.inl h.symm⟩,fun h => present ⟨r,Or.inr h.symm⟩⟩
    rw [endState,pc_away _ _ _ _ away]
    have off : ¬(a.rankOf < 4 ∧ (a = issuer a.rankOf ∨ a = proxy a.rankOf)) := by
      intro ⟨small,h⟩; exact present ⟨⟨a.rankOf,small⟩,h⟩
    simp [Launch.initial,launch,off]

private def copyRank (w : CellWrites) (s : DistState) (r : Rank) :=
  w.put s (dstOf r) (s.cell (srcOf r))

private theorem end_memory (w : CellWrites) (init : DistState) :
    (endState w init).mem = copyRank w (copyRank w (copyRank w (copyRank w init 0) 1) 2) 3 := rfl

private theorem source_preserved (w : CellWrites) (s : DistState) (i j : Rank) :
    (copyRank w s i).cell (srcOf j) = s.cell (srcOf j) :=
  w.read_other _ _ _ _ (fun h => (by decide : ("rs_per_node" : String) ≠ "p2p") (congrArg (fun p : Addr => p.region.name) h))

private theorem read_payload (w : CellWrites) (init : DistState) (r : Fin 4) :
    (endState w init).mem.cell (dstOf r) = init.cell (srcOf r) := by
  rw [end_memory]
  have same (s : DistState) (k : Rank) : (copyRank w s k).cell (dstOf k) = s.cell (srcOf k) :=
    w.read_same _ _ _
  have other (s : DistState) (i j : Rank) (h : dstOf i ≠ dstOf j) :
      (copyRank w s j).cell (dstOf i) = s.cell (dstOf i) := w.read_other _ _ _ _ h
  fin_cases r <;>
    simp (config := {decide := Bool.true}) [same, other, source_preserved]

private theorem read_outside (w : CellWrites) (init : DistState) (p : Addr)
    (h : ∀ r : Fin 4, p ≠ dstOf r) : (endState w init).mem.cell p = init.cell p := by
  rw [end_memory]
  exact (w.read_other _ _ _ _ (h 3)).trans ((w.read_other _ _ _ _ (h 2)).trans
    ((w.read_other _ _ _ _ (h 1)).trans (w.read_other _ _ _ _ (h 0))))

/-- In the complete four-PE host phase the actual program orders are
four delivery acquires, arrival, and finally the four-way rendezvous acquire. -/
private theorem observedGE (w : CellWrites) (init : DistState) (r : Fin 4) :
    ((endState w init).history[53+2*r.val]? >>= Occurrence.event?) =
      some (proxy r,waitAll) := by fin_cases r <;> rfl'

private theorem observedPut (w : CellWrites) (init : DistState) (r : Fin 4) :
    ((endState w init).history[2+3*r.val]? >>= Occurrence.event?) =
      some (issuer r,.complete (transfer r)) := by fin_cases r <;> rfl'

private theorem observedAcquire (w : CellWrites) (init : DistState) (r k : Fin 4) :
    ((endState w init).history[13+10*r.val+2*k.val]? >>= Occurrence.event?) =
      some (proxy r,waitFor k) := by fin_cases r <;> fin_cases k <;> rfl'

private def additive (h : History) :=
  ∀ x ∈ h, ∀ k : Fin 4, x.onlyAddsTo (.delivered (issuer k))

private theorem keepAdd (w : CellWrites) (s : Config Nat) (t : Turn) (h : additive s.history) :
    additive (t.advance w s).history := by
  intro x hx k
  cases t <;>
    simp only [Turn.advance,finishedPut,synced,stopped,List.mem_append,List.mem_cons,List.mem_nil_iff,or_false] at hx
  all_goals rcases hx with old | later
  all_goals first | exact h _ old _ | skip
  all_goals rcases later with rfl | rfl | rfl

  all_goals simp [Occurrence.onlyAddsTo,Event.onlyAddsTo,emit,arrive,waitAll,waitFor,transfer,Tests.T06Put.k12]

private theorem allAdds (w : CellWrites) (s : Config Nat) (ts : List Turn) (h : additive s.history) :
    additive (outcome w s ts).history := by
  induction ts generalizing s with
  | nil => exact h
  | cons t ts ih => exact ih _ (keepAdd w s t h)

def peer (r : Fin 4) : Fin 4 := ⟨r.val%2+((1+r.val/2)%2)*2,by omega⟩

private theorem delivery_acquired (w : CellWrites) (init : DistState) (k : Fin 4) :
    HB (launch Bool.true w) (endState w init).history (dstOf k) (2+3*k.val) (13+10*(peer k).val+2*k.val) := by
  apply CountingEdge.hb
  refine ⟨issuer k,.complete (transfer k),proxy (peer k),.delivered (issuer k),1,.shmem .release,
    .ge,1,.shmem .acquire,by omega,observedPut _ _ _,(fields k).2.2.2,observedAcquire _ _ _ _,
    Or.inl rfl,id,?_,?_⟩
  · intro _ x _ _ atX
    exact allAdds w _ sweep (by simp [additive,Launch.initial]) x (List.mem_of_getElem? atX) k
  · exact ⟨rfl,rfl,Or.inr rfl⟩

/-- A complete eight-agent run of the four-rank K12/host-barrier phase.
Each physical remote chunk equals its issuer's initial BF16 cell and all
other cells survive. All four GE4 waits fired. Every destination has the
K12 delivery → its own host acquire HB edge. The following current-stream
kernel, the earlier local reductions and the host copy are separate obligations. -/
theorem complete_world (w : CellWrites) (init : DistState) :
    ∃ sched final, Run (launch Bool.true w) ((launch Bool.true w).initial init) sched final ∧ Complete final ∧
      (∀ r : Fin 4, final.mem.cell (dstOf r) = init.cell (srcOf r)) ∧
      (∀ p, (∀ r : Fin 4, p ≠ dstOf r) → final.mem.cell p = init.cell p) ∧
      (∀ r : Fin 4, (final.history[53+2*r.val]? >>= Occurrence.event?) = some (proxy r,waitAll)) ∧
      ∀ r : Fin 4, HB (launch Bool.true w) final.history (dstOf r) (2+3*r.val) (13+10*(peer r).val+2*r.val) := by
  obtain ⟨⟨sched,run⟩,_⟩ := completed w init
  exact ⟨sched,_,run,end_complete w init,read_payload w init,read_outside w init,observedGE w init,delivery_acquired w init⟩

#axiomsClean complete_world
#print_trust_assumptions complete_world

/-- Delete only the T06:376 join. All four proxies can now leave the
team rendezvous before any K12 issuer has run. -/
private def bareAdvance (s : Config Nat) (turn : Bool × Fin 4) :=
  if turn.1 then synced s turn.2 1 waitAll else synced s turn.2 0 arrive

private def bareReady (s : Config Nat) (turn : Bool × Fin 4) : Bool :=
  if turn.1 then (readyAt (s.pc (proxy turn.2)) == some 1) && decide (4 ≤ value s (.rendezvous 1))
  else readyAt (s.pc (proxy turn.2)) == some 0

private theorem bareRun (w : CellWrites) (s : Config Nat) (turn : Bool × Fin 4)
    (nop : s.pending = []) (on : bareReady s turn) :
    ∃ cs, Run (launch Bool.false w) s cs (bareAdvance s turn) := by
  obtain ⟨phase,r⟩ := turn
  have ops : events Bool.false (proxy r) = [arrive,waitAll] := by
    fin_cases r <;> decide
  cases phase
  · exact ⟨_,arriveRun w s r 0 ((readyAt_iff ..).mp (eq_of_beq on)) (by rw [ops]; rfl) nop⟩
  · obtain ⟨pc,threshold⟩ := Bool.and_eq_true_iff.mp on
    exact ⟨_,waitRun w s r 1 (.rendezvous 1) 4 ((readyAt_iff ..).mp (eq_of_beq pc)) (by rw [ops]; rfl)
      nop (by intro p h; cases h) (of_decide_eq_true threshold)⟩

private def bareChecked (s : Config Nat) : List (Bool × Fin 4) → Bool
  | [] => Bool.true
  | x::xs => bareReady s x && bareChecked (bareAdvance s x) xs

private theorem bareReplay (w : CellWrites) (s : Config Nat) (xs : List (Bool × Fin 4))
    (nop : s.pending = []) (valid : bareChecked s xs) :
    ∃ cs, Run (launch Bool.false w) s cs (xs.foldl bareAdvance s) := by
  induction xs generalizing s with
  | nil => exact ⟨[],.nil _⟩
  | cons x xs ih =>
    obtain ⟨current,next⟩ := Bool.and_eq_true_iff.mp valid
    obtain ⟨cs,rr⟩ := bareRun w s x nop current
    have empty : (bareAdvance s x).pending = [] := by unfold bareAdvance; split <;> exact nop
    obtain ⟨ds,tail⟩ := ih _ empty next
    exact ⟨cs++ds,appendRun rr tail⟩

theorem missing_join_finishes_barrier_early (w : CellWrites) (init : DistState) :
    ∃ cs f, Run (launch Bool.false w) ((launch Bool.false w).initial init) cs f ∧
      f.mem = init ∧ (∀ r : Fin 4, f.pc (issuer r) = some (.ready 0)) ∧
      (∀ r : Fin 4, (f.history[9+2*r.val]? >>= Occurrence.event?) = some (proxy r,waitAll)) ∧
      (∀ r : Fin 4, f.count? (launch Bool.false w).initialCount (.delivered (issuer r)) = some 0) := by
  let xs := ps.map (fun r => (Bool.false,r)) ++ ps.map (fun r => (Bool.true,r))
  obtain ⟨cs,run⟩ := bareReplay w ((launch Bool.false w).initial init) xs rfl (by rfl')
  refine ⟨cs,_,run,rfl,?_,?_,?_⟩
  all_goals intro r; fin_cases r <;> rfl'

#axiomsClean missing_join_finishes_barrier_early
end VeriTile.Bench.T06.WorldBarrier
