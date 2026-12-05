/- Every scheduler prefix projects to an ordered mark history. -/
import tests.lean.dist.CountingWitness

namespace VeriTile.Tests.Counting
open VeriTile.Dist
open VeriTile.Triton (MemCell)

private inductive Stage where | fresh | waiting | issued | finished deriving DecidableEq

private def cursor (r : Role) : Stage → Option (Cursor Bool)
  | .fresh => some (.ready false)
  | .waiting => some (.waiting (emission r) [] (fun _ => true))
  | .issued => some (.ready true)
  | .finished => none

private def nextStage : Stage → Stage
  | .fresh => .waiting | .waiting => .issued | .issued => .finished | .finished => .finished

private def action? : Stage → Option Action
  | .fresh => some .enter | .waiting => some .issue | .issued => some .leave | .finished => none

private def past (s : Stage) (a : Action) : Bool :=
  match s, a with
  | .finished, _ | .issued, .enter | .issued, .issue | .waiting, .enter => true
  | _, _ => false

private def count (g : Role → Stage) :=
  (past (g .left) .issue).toNat + (past (g .right) .issue).toNat

private def pcAt (g : Role → Stage) (a : Agent) :=
  (roleOf a).bind fun r => cursor r (g r)

private structure Tracks (s : Config Bool) (h : List Mark) (g : Role → Stage) : Prop where
  order : Ordered h
  seen : ∀ r a, (r,a) ∈ h ↔ past (g r) a = true
  hist : s.history = h.map occurrence
  empty : s.pending = []
  pcs : s.pc = pcAt g
  word : (s.mem.cell flag).readAs .nat = some (count g)
  payloads : ∀ q, q ≠ .reader → (q,Action.enter) ∈ h →
    (s.mem.cell (payload q)).readAs .nat = some 1

private theorem initialTracks (w : CellWrites) (s : DistState)
    (zero : (s.cell flag).readAs .nat = some 0) :
    Tracks ((counterLaunch w).initial s) [] (fun _ => .fresh) := by
  refine ⟨⟨by simp, by simp⟩,by simp [past],rfl,rfl,?_,zero,by simp⟩
  funext a
  simp [Launch.initial,counterLaunch,pcAt]
  cases roleOf a <;> rfl

private theorem pcUpdate (g : Role → Stage) (r : Role) :
    Function.update (pcAt g) (actor r) (cursor r (nextStage (g r))) =
      pcAt (Function.update g r (nextStage (g r))) := by
  funext a
  by_cases eq : a = actor r
  · subst a; simp [pcAt]
  · simp [pcAt, Function.update_of_ne eq]
    cases h : roleOf a with
    | none => rfl
    | some q =>
      have ne : q ≠ r := by rintro rfl; exact eq (of_role h)
      simp [ne]

private theorem tracksNext {s f : Config Bool} {h g} (inv : Tracks s h g) {r act}
    (atAct : action? (g r) = some act)
    (deps : ∀ d ∈ needs (r,act), d ∈ h)
    (hist : f.history = s.history ++ [occurrence (r,act)]) (empty : f.pending = [])
    (pc : f.pc = Function.update s.pc (actor r) (cursor r (nextStage (g r))))
    (word : (f.mem.cell flag).readAs .nat = some (count (Function.update g r (nextStage (g r)))))
    (payloads : ∀ q, q ≠ .reader → (q,Action.enter) ∈ h ++ [(r,act)] →
      (f.mem.cell (payload q)).readAs .nat = some 1) :
    Tracks f (h ++ [(r,act)]) (Function.update g r (nextStage (g r))) := by
  have fresh : (r,act) ∉ h := by
    rw [inv.seen]
    cases v : g r <;> cases act <;> simp_all [action?,past]
  refine ⟨inv.order.snoc _ fresh deps,?_,by simp [hist,inv.hist],empty,
    by rw [pc,inv.pcs,pcUpdate],word,payloads⟩
  intro q a
  by_cases eq : q = r
  · subst q
    simp only [List.mem_append, List.mem_singleton, inv.seen, Function.update_self]
    cases v : g r <;> cases act <;> cases a <;> simp_all [action?,nextStage,past]
  · simp [inv.seen, eq]

private theorem depsOfStage {s : Config Bool} {h g} (inv : Tracks s h g) {r act}
    (atAct : action? (g r) = some act)
    (enabled : r = .reader → act = .issue → 2 ≤ count g) :
    ∀ d ∈ needs (r,act), d ∈ h := by
  have beforeIssue (a : act = .issue) : (r,Action.enter) ∈ h := by
    subst act; rw [inv.seen]; cases v : g r <;> simp_all [action?,past]
  have beforeLeave (a : act = .leave) : (r,Action.issue) ∈ h := by
    subst act; rw [inv.seen]; cases v : g r <;> simp_all [action?,past]
  have arrivals (e : r = .reader) (i : act = .issue) :
      (Role.left,Action.issue) ∈ h ∧ (Role.right,Action.issue) ∈ h := by
    have en := enabled e i
    simp only [inv.seen]
    cases hl : g .left <;> cases hr : g .right <;> simp_all [count,past]
  cases r <;> cases act <;> simp_all [needs]

private theorem active {s : Config Bool} {h g} (inv : Tracks s h g) {a cur}
    (atPC : s.pc a = some cur) : ∃ r, a = actor r ∧ cursor r (g r) = some cur := by
  rw [inv.pcs] at atPC
  obtain ⟨r,hr,hc⟩ := Option.bind_eq_some_iff.mp atPC
  exact ⟨r,of_role hr,hc⟩


private theorem countNext (g : Role → Stage) (r : Role) :
    count (Function.update g r (nextStage (g r))) =
      if r ≠ .reader ∧ g r = .waiting then count g + 1 else count g := by
  cases r <;> simp [count,Function.update]
  all_goals
    cases g .left <;> cases g .right <;> simp [past,nextStage]

private theorem segmentWord (w : CellWrites) {r finish s mem}
    (run : executeSegment w r finish s = some mem) :
    mem.cell flag = s.cell flag := by
  unfold executeSegment at run
  split_ifs at run <;> simp_all
  rw [← run]
  exact w.read_other s (payload r) flag dataValue (by simp [flag,payload])

private theorem groupEffect (w : CellWrites) (r : Role) (s f : Machine) (v : Nat)
    (word : (s.mem.cell flag).readAs .nat = some v) {vs}
    (group : FireGroup (counterLaunch w) (actor r) s [emission r] f vs) :
    f.pending = s.pending ∧ f.history = s.history ++ [occurrence (r,.issue)] ∧
    (r = .reader → 2 ≤ v) ∧
    (f.mem.cell flag).readAs .nat = some (if r = .reader then v else v+1) := by
  cases group with
  | cons _ _ _ fire rest =>
    cases rest
    by_cases reader : r = .reader
    · subst r
      simp [emission] at fire
      cases fire with
      | wait _ _ _ _ _ old observed enabled =>
        change (s.mem.cell flag).readAs .nat = some old at observed
        rw [word] at observed
        cases observed
        exact ⟨rfl,rfl,fun _ => enabled,word⟩
    · simp [emission,reader] at fire
      cases fire with
      | discardAdd _ _ _ _ old observed =>
        change (s.mem.cell flag).readAs .nat = some old at observed
        rw [word] at observed
        cases observed
        refine ⟨rfl,rfl,by simp [reader],?_⟩
        change ((w.put s.mem flag (.of .nat (v+1))).cell flag).readAs .nat =
          some (if r = .reader then v else v+1)
        rw [w.read_same]
        simp [reader,MemCell.readAs,MemCell.of]

private theorem segmentPayload {w : CellWrites} {s mem} {r q : Role} {finish : Bool}
    (producer : q ≠ .reader) (exec : executeSegment w r finish s = some mem) :
    (mem.cell (payload q)).readAs .nat =
      if r = q ∧ finish = false then some 1 else (s.cell (payload q)).readAs .nat := by
  cases r <;> cases q <;> cases finish <;> simp_all [executeSegment]
  all_goals first
    | split at exec <;> simp_all
    | subst mem; rw [w.read_same]; rfl
    | subst mem; rw [w.read_other _ _ _ _ (by decide)]

private theorem groupPayload {w : CellWrites} {s f vs} {r q : Role}
    (group : FireGroup (counterLaunch w) (actor r) s [emission r] f vs) :
    f.mem.cell (payload q) = s.mem.cell (payload q) := by
  cases group with
  | cons _ _ _ fire tail =>
    cases tail
    by_cases reader : r = .reader
    · subst r; simp [emission] at fire; cases fire; rfl
    · simp [emission, reader] at fire; cases fire
      exact w.read_other _ _ _ _ (by simp [flag,payload])

private theorem tracksStep {w : CellWrites} {s f : Config Bool} {h g c}
    (inv : Tracks s h g) (move : step (counterLaunch w) s c f) :
    ∃ h' g', Tracks f h' g' := by
  cases move with
  | @segment a finish seg mem atPC code _ _ success =>
    obtain ⟨r,rfl,cur⟩ := active inv atPC
    subst seg
    simp only [counterLaunch,role_actor,Option.getD_some] at success
    have word := (congrArg (fun v : MemCell => v.readAs .nat) (segmentWord w success)).trans inv.word
    cases stage : g r <;> simp [stage,cursor] at cur
    case fresh =>
      subst finish
      refine ⟨_,_,tracksNext inv (r := r) (act := .enter) (by simp [stage,action?])
        (depsOfStage inv (by simp [stage,action?]) (by simp)) ?_ inv.empty ?_ ?_ ?_⟩
      · simp [counterLaunch,occurrence]
      · simp [counterLaunch,stage,nextStage,cursor,Next.cursor]
      · rw [countNext]; simpa [stage] using word
      · intro q prod member
        change (mem.cell (payload q)).readAs .nat = some 1
        rw [segmentPayload prod success]
        by_cases same : r = q
        · simp [same]
        · simpa [same] using inv.payloads q prod (by simpa [Ne.symm same] using member)
    case issued =>
      subst finish
      refine ⟨_,_,tracksNext inv (r := r) (act := .leave) (by simp [stage,action?])
        (depsOfStage inv (by simp [stage,action?]) (by simp)) ?_ inv.empty ?_ ?_ ?_⟩
      · simp [counterLaunch,occurrence]
      · simp [counterLaunch,stage,nextStage,cursor,Next.cursor]
      · rw [countNext]; simpa [stage] using word
      · intro q prod member
        change (mem.cell (payload q)).readAs .nat = some 1
        simpa [segmentPayload prod success] using inv.payloads q prod (by simpa using member)
  | @fire a head tail k final vs atPC owned events =>
    obtain ⟨r,rfl,cur⟩ := active inv atPC
    cases stage : g r <;> simp [stage,cursor] at cur
    obtain ⟨rfl,rfl,rfl⟩ := cur
    obtain ⟨empty,hist,en,word⟩ := groupEffect w r _ _ _ inv.word events
    refine ⟨_,_,tracksNext inv (r := r) (act := .issue) (by simp [stage,action?])
      (depsOfStage inv (by simp [stage,action?]) (fun er _ => en er))
      hist (empty.trans inv.empty) ?_ ?_ ?_⟩
    · simp [stage,nextStage,cursor]
    · rw [countNext]; by_cases eq : r = .reader <;> simpa [stage,eq] using word
    · intro q prod member
      change (final.mem.cell (payload q)).readAs .nat = some 1
      rw [groupPayload events]
      exact inv.payloads q prod (by simpa using member)
  | deliver impossible _ _ _ _ _ _ => simp [inv.empty] at impossible

private theorem tracksRun {u v : Config Bool} {cs} (path : Run (counterLaunch w) u cs v)
    {h g} (tracked : Tracks u h g) : ∃ h' g', Tracks v h' g' := by
  induction path generalizing h g with
  | nil => exact ⟨_,_,tracked⟩
  | cons move _ ih =>
    obtain ⟨h',g',good⟩ := tracksStep tracked move
    exact ih good

/-- All executable prefixes of the two-producer program obey the per-thread
order and the consumer's ge 2 prerequisites, from an initially zero flag. -/
theorem ordered_history {w : CellWrites} {s : DistState}
    (zero : (s.cell flag).readAs .nat = some 0) {sched f}
    (run : Run (counterLaunch w) ((counterLaunch w).initial s) sched f) :
    ∃ h, Ordered h ∧ f.history = h.map occurrence := by
  obtain ⟨h, g, result⟩ := tracksRun run (initialTracks w s zero)
  exact ⟨h,result.order,result.hist⟩

/-- A completed count has exactly the nine operations of the two publishers and the
reader, in an allowed order. Both discarded additions have reached the physical word. -/
theorem completed_marks {w : CellWrites} {s : DistState}
    (zero : (s.cell flag).readAs .nat = some 0) {cs f}
    (run : Run (counterLaunch w) ((counterLaunch w).initial s) cs f) (done_ : Complete f) :
    ∃ h, Ordered h ∧ f.history = h.map occurrence ∧
      h.Perm [(.left,.enter),(.left,.issue),(.left,.leave),(.right,.enter),(.right,.issue),
        (.right,.leave),(.reader,.enter),(.reader,.issue),(.reader,.leave)] ∧
      (f.mem.cell flag).readAs .nat = some 2 := by
  obtain ⟨h, g, tracked⟩ := tracksRun run (initialTracks w s zero)
  have finished (r : Role) : g r = .finished := by
    have ended := done_.1 (actor r)
    rw [tracked.pcs] at ended
    cases hstage : g r <;> simp_all [pcAt, cursor]
  refine ⟨h, tracked.order, tracked.hist, ?_, ?_⟩
  · apply (List.perm_ext_iff_of_nodup tracked.order.unique (by decide)).2
    rintro ⟨r,a⟩
    rw [tracked.seen, finished]
    cases r <;> cases a <;> decide
  · simpa [count, finished, past] using tracked.word

#axiomsClean completed_marks

open private clearHistory canTouch from tests.lean.dist.CountingWitness

/-- From a zero word, any reachable producer can publish, and the reader can run its
final segment only after both publications. Before that it may genuinely block. -/
theorem counter_no_fault (w : CellWrites) (s : DistState)
    (zero : (s.cell flag).readAs .nat = some 0) {cs f}
    (run : Run (counterLaunch w) ((counterLaunch w).initial s) cs f) : ¬ Fault (counterLaunch w) f := by
  obtain ⟨h,g,inv⟩ := tracksRun run (initialTracks w s zero)
  rintro (⟨a,cur,pc,stuck,notBlocked⟩ | bad)
  swap
  · obtain ⟨o, ho, -⟩ := bad
    refine Run.no_pending_of_noInitiate (fun a pc s h t k e x hx tr ev => ?_) run o ho
    simp only [counterLaunch] at e
    split at e
    · cases e
    · cases e; simp at hx; subst hx; unfold emission at ev; split at ev <;> cases ev
  obtain ⟨r,rfl,atCur⟩ := active inv pc
  have clear (p) : ¬ InFlight f.trace p := by simpa [Machine.trace,inv.hist] using clearHistory h p
  have touch (fin : Bool) (p : Addr) (hp : p ∈ reads r fin ∪ writes r fin) :=
    And.intro (canTouch w r fin hp) (clear p)
  cases stage : g r <;> simp [stage,cursor] at atCur
  case fresh =>
    subst cur
    apply stuck
    cases r <;> exact ⟨_,step.segment pc rfl rfl (touch false) rfl⟩
  case issued =>
    subst cur
    have ready (eq : r = .reader) (q : Role) (producer : q ≠ .reader) :
        (f.mem.cell (payload q)).readAs .nat = some 1 := by
      subst r
      have atWait : (Role.reader,Action.issue) ∈ h := (inv.seen _ _).2 (by simp [stage,past])
      obtain ⟨j,bound,atJ⟩ := List.getElem_of_mem atWait
      have dep : (q,Action.issue) ∈ needs (.reader,.issue) := by cases q <;> simp_all [needs]
      obtain ⟨i,_,atI⟩ := inv.order.earlier (List.getElem?_eq_some_iff.mpr ⟨bound,atJ⟩) _ dep
      have enter : (q,Action.enter) ∈ needs (q,.issue) := by cases q <;> decide
      obtain ⟨k,_,atK⟩ := inv.order.earlier atI _ enter
      exact inv.payloads q producer (List.mem_of_getElem? atK)
    apply stuck
    cases r <;> refine ⟨_,step.segment (mem := f.mem) pc rfl rfl (touch true) ?_⟩
    · rfl
    · rfl
    · simp [counterLaunch,executeSegment,ready rfl .left (by decide),ready rfl .right (by decide)]
  case waiting =>
    subst cur
    have own : (emission r).actor.within (actor r) := by cases r <;> decide
    have access : (emission r).event.AccessibleBy (counterLaunch w).symm (emission r).actor := by
      cases r <;> intro k p m acc <;> simp [emission,Event.accesses,Bump.accesses,SignalOp.kind] at acc <;>
        rcases acc with ⟨_,rfl,_⟩ <;> exact ⟨trivial, Or.inr rfl⟩
    by_cases blocked : r = .reader ∧ ¬ 2 ≤ count g
    · obtain ⟨rfl,small⟩ := blocked
      apply notBlocked
      refine ⟨by simpa using own, [], emission .reader, [], f.toMachine, [], rfl, .nil _, access,
        fun _ p _ _ => clear p, .inr ⟨.word flag,.ge,2,acquire,count g,rfl,rfl,inv.word,small⟩⟩
    · have fires : ∃ mem pending value,
          Fire (counterLaunch w) f.toMachine (emission r) mem pending value := by
        cases r
        · exact ⟨_,_,_, Fire.discardAdd _ flag 1 release _ inv.word⟩
        · exact ⟨_,_,_, Fire.discardAdd _ flag 1 release _ inv.word⟩
        · exact ⟨_,_,_, Fire.wait (l := counterLaunch w) _ (.word flag) .ge 2 acquire _ inv.word
            (by simpa using blocked)⟩
      obtain ⟨_,_,_,fire⟩ := fires
      exact stuck ⟨_, step.fire pc (by simpa using own)
        (.cons access (fun _ p _ _ => clear p) (by simp [PendingFence,inv.empty]) fire (.nil _))⟩

#axiomsClean counter_no_fault

/-- All prefixes are data-race free and exclude unordered atomic races.
The two unordered discarded adds commute at the actual physical flag. -/
theorem counterDetRaceFree (w : CellWrites) (s : DistState)
    (zero : (s.cell flag).readAs .nat = some 0) : DetRaceFree (counterLaunch w) s := by
  constructor <;> intro sched f run <;> obtain ⟨h,ok,hist⟩ := ordered_history zero run <;> rw [hist]
  · exact (noRaces ok).1
  · exact (noRaces ok).2

end VeriTile.Tests.Counting
