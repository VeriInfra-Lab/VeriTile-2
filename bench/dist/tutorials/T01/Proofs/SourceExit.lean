import bench.dist.tutorials.T01.Proofs.FirstWaitRun
import bench.dist.tutorials.T01.Proofs.ItemCursors

/-! Retirement of the forty compiled T01 source CTAs in the signed S4 scheduler. -/
namespace VeriTile.Bench.T01.Fixed.SourceProgress
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open Execution ConsumerOutput
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private appendRun from bench.dist.tutorials.T01.Proofs.HandoffExecution

private theorem absent_step {P} {l : Launch P} {s t : Config P} {c a}
    (absent : s.pc a = none) (st : step l s c t) :
    c ≠ .agent a ∧ t.pc a = none := by
  cases st with
  | @segment b pc seg mem present =>
    have ne : a ≠ b := by rintro rfl; simp [absent] at present
    exact ⟨fun h => ne (Choice.agent.inj h).symm,(Function.update_of_ne ne ..).trans absent⟩
  | @fire b h es k final vs present =>
    have ne : a ≠ b := by rintro rfl; simp [absent] at present
    exact ⟨fun h => ne (Choice.agent.inj h).symm,(Function.update_of_ne ne ..).trans absent⟩
  | deliver => exact ⟨by simp,absent⟩

private theorem absent_run {P} {l : Launch P} {s t : Config P} {cs a}
    (absent : s.pc a = none) (run : Run l s cs t) : .agent a ∉ cs ∧ t.pc a = none := by
  induction run with
  | nil => exact ⟨by simp,absent⟩
  | cons st _ ih =>
    obtain ⟨away,next⟩ := absent_step absent st
    obtain ⟨missing,last⟩ := ih next
    exact ⟨by simp [Ne.symm away,missing],last⟩

private theorem exit_choice {P} {l : Launch P} {s f : Config P} {cs a}
    (run : Run l s cs f) (live : s.pc a ≠ none) (done_ : f.pc a = none) :
    ∃ pre post x y, cs = pre ++ .agent a :: post ∧ Run l s pre x ∧
      step l x (.agent a) y ∧ x.pc a ≠ none ∧ y.pc a = none ∧
      Run l y post f ∧ .agent a ∉ post := by
  induction run with
  | nil => exact False.elim (live done_)
  | @cons s m f c cs st tail ih =>
    by_cases doneM : m.pc a = none
    · have selected : c = .agent a := by
        cases st with
        | @segment b pc seg mem h =>
          by_contra no
          have ne : a ≠ b := fun eqn => no (congrArg Choice.agent eqn.symm)
          exact live ((Function.update_of_ne ne ..).symm.trans doneM)
        | @fire b h es k fin vs hpc =>
          by_contra no
          have ne : a ≠ b := fun eqn => no (congrArg Choice.agent eqn.symm)
          exact live ((Function.update_of_ne ne ..).symm.trans doneM)
        | deliver => exact False.elim (live doneM)
      subst c
      exact ⟨[],cs,s,m,rfl,.nil _,st,live,doneM,tail,(absent_run doneM tail).1⟩
    · obtain ⟨pre,post,x,y,shape,prefix_,finish,ready,gone,after,missing⟩ := ih doneM done_
      exact ⟨c::pre,post,x,y,congrArg (c :: ·) shape,.cons st prefix_,finish,ready,gone,after,missing⟩

/-- A compiled CTA returns at a successful terminal segment at a recorded
schedule position. Every state and the remaining schedule belong to this run. -/
def SourceExit (r : DL.WaitReading) (initial : DistState) (q : CTA) (cs : Schedule) (f : Config Cursor) : Prop :=
    let l := hostLaunch r physicalWriter
    let a := ctaAgent q
    let args := launchArgs r 2 q.1 q.2
    ∃ pre post x y pc cut, cs = pre ++ .agent a :: post ∧
      Run l (l.initial initial) pre x ∧ x.pc a = some (.ready pc) ∧
      pc.prepare args (x.mem.view a) = some cut ∧ cut.next = none ∧
      ((l.program a).segment pc).run x.mem = some y.mem ∧
      step l x (.agent a) y ∧ y.pc a = none ∧ Run l y post f ∧ .agent a ∉ post

/-- Recover a CTA's last selection on any T01 source run in which it has
returned. Successful segment execution rules out the frontend's fallback
`finish` for a failed preparation. -/
theorem source_exit_of_run (r : DL.WaitReading) {initial : DistState} (q : CTA) {cs f}
    (run : Run (hostLaunch r physicalWriter) ((hostLaunch r physicalWriter).initial initial) cs f)
    (retired : f.pc (ctaAgent q) = none) : SourceExit r initial q cs f := by
  unfold SourceExit
  dsimp only
  let l := hostLaunch r physicalWriter
  let a := ctaAgent q
  let args := launchArgs r 2 q.1 q.2
  have start : (l.initial initial).pc a ≠ none := by
    change (if q.1.val < 2 ∧ q.2.val < producers+consumers then some _ else none).map _ ≠ none
    rw [if_pos ⟨q.1.isLt,q.2.isLt⟩]; simp
  obtain ⟨pre,post,x,y,shape,before,st,_,gone,after,missing⟩ := exit_choice run start retired
  generalize hs : Choice.agent (ctaAgent q) = chosen at st
  cases st with
  | @segment b pc seg image ready code own access ok =>
    cases hs; subst seg
    have step_ := step.segment ready rfl own access ok
    change Function.update x.pc a _ a = none at gone
    rw [Function.update_self] at gone
    have successful := ok
    change (do let cut ← prepareIn args pc x.mem; let s ← enterDist args pc x.mem
               (Segment.ofStmts a cut.evaluated.code).run s) = some image at successful
    obtain ⟨cut,prepared,_⟩ := Option.bind_eq_some_iff.mp successful
    have raw : pc.prepare args (x.mem.view a) = some cut := by
      unfold prepareIn at prepared
      by_cases geo : x.mem.numRanks = 2
      · simpa [args,a,launchArgs,ctaAgent,Agent.cta?,guard,geo] using prepared
      · simp [args,launchArgs,Agent.cta?,guard,geo] at prepared
    have closed : cut.next = none := by
      change (match (prepareIn args pc x.mem).bind (·.next) with
        | none => Next.finish | some (g,k) => Next.emitGroup (g.head.emission a) (g.tail.map (SiteEvent.emission a)) (k.resume g)).cursor = none at gone
      rw [prepared,Option.bind_some] at gone
      cases h : cut.next with
      | none => rfl
      | some pair => obtain ⟨g,k⟩ := pair; simp [h,Next.cursor] at gone
    exact ⟨pre,post,x,_,pc,cut,shape,before,ready,raw,closed,ok,step_,
      by simpa [a,Function.update_self] using gone,after,missing⟩
  | fire =>
    cases hs
    change Function.update x.pc (ctaAgent q) (some _) (ctaAgent q) = none at gone
    rw [Function.update_self] at gone
    cases gone
  | deliver => cases hs

/-- A returned whole host run contains a successful terminal source segment for
every one of the forty CTAs. -/
theorem complete_source_exits (r : DL.WaitReading) {cs f}
    (run : Run (hostLaunch r physicalWriter) ((hostLaunch r physicalWriter).initial hostState) cs f)
    (done_ : Complete f) (q : CTA) : SourceExit r hostState q cs f :=
  source_exit_of_run r q run (done_.1 _)

private theorem outside (r : DL.WaitReading) (a : Agent)
    (other : ∀ q, ctaAgent q ≠ a) : (hostLaunch r physicalWriter).start a = none := by
  cases a with
  | rank | group | thread => rfl
  | cta c =>
    rcases c with ⟨rank,pids⟩
    rcases pids with _ | ⟨pid,tail⟩
    · rfl
    rcases tail with _ | ⟨p,ps⟩
    · change (if rank < 2 ∧ pid < producers + consumers then some _ else none) = none
      split
      · rename_i bounds
        exact False.elim (other (⟨rank,bounds.1⟩,⟨pid,bounds.2⟩) rfl)
      · rfl
    · rfl

/-- The extension may run any helper CTAs. Only the named source CTA has
to finish by the end of this particular extension. -/
def CanRetireCTA (r : DL.WaitReading) (initial : DistState) (q : CTA) : Prop :=
  let l := hostLaunch r physicalWriter
  ∀ pre s, Run l (l.initial initial) pre s →
    ∃ rest t, Run l s rest t ∧ t.pc (ctaAgent q) = none

/-- Once all launched cursors have finished, S4 still requires that every
remaining transfer have no completion signal. No other actor can reappear
during this suffix. -/
def CanDrainAfterRoster (r : DL.WaitReading) (initial : DistState) : Prop :=
  let l := hostLaunch r physicalWriter
  ∀ pre s, Run l (l.initial initial) pre s → (∀ q, s.pc (ctaAgent q) = none) →
    ∃ rest t, Run l s rest t ∧ ∀ o ∈ t.pending, o.transfer.completion = none

private theorem retire_list (r : DL.WaitReading) (initial : DistState)
    (can : ∀ q, CanRetireCTA r initial q) (qs : List CTA) {pre s}
    (reached : Run (hostLaunch r physicalWriter) ((hostLaunch r physicalWriter).initial initial) pre s) :
    ∃ rest t, Run (hostLaunch r physicalWriter) s rest t ∧ ∀ q ∈ qs, t.pc (ctaAgent q) = none := by
  induction qs generalizing pre s with
  | nil => exact ⟨[],s,.nil _,by simp⟩
  | cons q qs ih =>
    obtain ⟨first,m,firstRun,returned⟩ := can q pre s reached
    obtain ⟨last,t,lastRun,all⟩ := ih (appendRun reached firstRun)
    refine ⟨first ++ last,t,appendRun firstRun lastRun,?_⟩
    intro j mem
    rcases List.mem_cons.mp mem with rfl | later
    · exact (absent_run returned lastRun).2
    · exact all j later

/-- Finite-roster reduction of signed progress on the actual fixed launch.
The forty per-CTA extensions can differ. They compose because a finished
cursor stays absent on all later steps, including deliveries. This reduction
still needs each local progress proof and discharge of the transfer condition. -/
theorem canComplete_iff_roster (r : DL.WaitReading) (initial : DistState) :
    CanCompleteFromEveryPrefix (hostLaunch r physicalWriter) initial ↔
      (∀ q, CanRetireCTA r initial q) ∧ CanDrainAfterRoster r initial := by
  constructor
  · intro can
    constructor
    · intro q pre s reached
      obtain ⟨rest,t,next,done_⟩ := can pre s reached
      exact ⟨rest,t,next,done_.1 _⟩
    · intro pre s reached _
      obtain ⟨rest,t,next,done_⟩ := can pre s reached
      exact ⟨rest,t,next,done_.2⟩
  · rintro ⟨can,drain⟩ pre s reached
    obtain ⟨first,m,toM,retired⟩ := retire_list r initial can Finset.univ.toList reached
    have all (q : CTA) : m.pc (ctaAgent q) = none := retired q (by simp)
    obtain ⟨last,t,toT,pending⟩ := drain (pre++first) m (appendRun reached toM) all
    refine ⟨first++last,t,appendRun toM toT,?_,pending⟩
    intro a
    by_cases active : ∃ q, ctaAgent q = a
    · obtain ⟨q,rfl⟩ := active
      exact (absent_run (all q) toT).2
    · have start : ((hostLaunch r physicalWriter).initial initial).pc a = none := by
        change ((hostLaunch r physicalWriter).start a).map _ = none
        rw [outside r a (fun q h => active ⟨q,h⟩)]; rfl
      exact (absent_run start (appendRun reached (appendRun toM toT))).2

#print_trust_assumptions canComplete_iff_roster
#axiomsClean canComplete_iff_roster

/-- Last of the 2,025 input items using this physical slot. -/
def lastSlotItem (p : Fin slots) : Fin inputItems :=
  ⟨(if p.val < 9 then 2016 else 1984) + p.val, by
    have inRange : p.val < 32 := p.isLt
    change _ < 2025
    split <;> omega⟩

theorem lastSlotItem_max (p : Fin slots) :
    slot (lastSlotItem p).val = p.val ∧
      ∀ i : Fin inputItems, slot i.val = p.val → i.val ≤ (lastSlotItem p).val := by
  have hp : p.val < 32 := p.isLt
  constructor
  · change ((if p.val < 9 then 2016 else 1984) + p.val) % 32 = p.val
    split <;> omega
  · intro i same
    have bound : i.val < 2025 := i.isLt
    change i.val % 32 = p.val at same
    change i.val ≤ (if p.val < 9 then 2016 else 1984) + p.val
    split <;> omega

/-- Extract the fixed consumer loop's final setup statements and notify site.
The register bindings come from that CTA's actual strided loop. This is a
local replay at the selected item, without a reachability premise. -/
noncomputable def sourceRetirement (rd : DL.WaitReading) (r : Fin 2) (i : Fin inputItems) : Option Emission := do
  let pid := Iteration.owner Bool.false i
  let args := launchArgs rd 2 r pid
  let b ← Iteration.startup Bool.false 2 r pid
  let bound ← Iteration.bindItem Bool.false r i b
  let nodes := (Iteration.src Bool.false 2 r).nodes
  let pc := {(body 2 r).start with work := [.code (nodes.drop (nodes.length - 2))]}
  let cut ← pc.prepare args bound
  let (g,_) ← cut.next
  guard g.tail.isEmpty
  return g.head.emission args.agent

set_option maxRecDepth 40000 in
set_option maxHeartbeats 10000000 in
/-- All 64 last uses select an actual system-release SET on the owning PE,
with the terminal count used by the output theorem. The two wait readings
lower this notify identically. -/
theorem source_terminal_set (rd : DL.WaitReading) (r : Fin 2) (p : Fin slots) :
    sourceRetirement rd r (lastSlotItem p) = some
      ⟨.cta ⟨r.val,[16 + p.val % 4]⟩,
       .bump ⟨.word (Generations.signal r.val p.val),.set,Generations.terminalValue p.val,.atomic .sys .release⟩,
       .noValue⟩ := by
  unfold sourceRetirement
  simp only [Iteration.source_registers]
  change Fin 32 at p
  fin_cases r <;> fin_cases p <;> cases rd <;> rfl'

/-- If this actual last source emission fires, its physical SET supplies the
terminal cell and preserves every other physical cell, whatever the old word.
Whole-source completion still has to show when each such fire occurs. -/
theorem terminal_set_readback (rd : DL.WaitReading) (r : Fin 2) (p : Fin slots)
    {e : Emission} {m : Machine} {mem pending v}
    (site : sourceRetirement rd r (lastSlotItem p) = some e)
    (fired : Fire (hostLaunch rd physicalWriter) m e mem pending v) :
    (mem.cell (Generations.signal r p.val)).readAs .nat = some (Generations.terminalValue p.val) ∧
      ∀ q ≠ Generations.signal r p.val, mem.cell q = m.mem.cell q := by
  rw [source_terminal_set] at site
  cases site
  cases fired with
  | bump _ _ old _ =>
    let a := Generations.signal r p.val
    let value := MemCell.of .nat (Generations.terminalValue p.val)
    change ((m.mem.putCell a value).cell a).readAs .nat = _ ∧ _
    exact ⟨by rw [DistState.cell_putCell]; rfl,fun _ apart => DistState.cell_putCell_ne _ apart _⟩

/-- At a cursor parked on the last source-derived SET for a slot, a free
signal address suffices to execute the actual scheduler choice. Its history
records the issue and its physical memory has the terminal value. -/
theorem terminal_set_step (rd : DL.WaitReading) (r : Fin 2) (p : Fin slots)
    (s : Config Cursor) (k : List (Option MemCell) → Cursor) {e : Emission}
    (site : sourceRetirement rd r (lastSlotItem p) = some e)
    (parked : s.pc (.cta ⟨r.val,[16 + p.val % 4]⟩) = some (.waiting e [] k))
    (free : ¬ InFlight s.trace (Generations.signal r p.val)) :
    let a := Agent.cta ⟨r.val,[16 + p.val % 4]⟩
    ∃ t, step (hostLaunch rd physicalWriter) s (.agent a) t ∧
      t.history = s.history ++ [.issued a e] ∧ t.pc a = some (.ready (k [none])) ∧
      (t.mem.cell (Generations.signal r p.val)).readAs .nat = some (Generations.terminalValue p.val) ∧
      ∀ q ≠ Generations.signal r p.val, t.mem.cell q = s.mem.cell q := by
  let a := Agent.cta ⟨r.val,[16 + p.val % 4]⟩
  let addr := Generations.signal r p.val
  let value := Generations.terminalValue p.val
  let mem := s.mem.putCell addr (.of .nat value)
  have fire : Fire (hostLaunch rd physicalWriter) s.toMachine e mem s.pending none := by
    rw [source_terminal_set] at site
    cases site
    exact Fire.bump _ _ 0 (by intro impossible; cases impossible)
  let t : Config Cursor := {s with mem, history := s.history ++ [.issued a e],
                                   pc := Function.update s.pc a (some (.ready (k [none])))}
  obtain ⟨word,frame⟩ := terminal_set_readback rd r p site fire
  refine ⟨t,?_,rfl,Function.update_self ..,word,frame⟩
  apply step.fire (k := k) (values := [none]) (final := t.toMachine) parked
  · rw [source_terminal_set] at site
    cases site
    intro x hx
    obtain rfl := List.mem_singleton.mp hx
    rfl
  · apply FireGroup.cons _ _ _ fire (.nil _)
    all_goals rw [source_terminal_set] at site; cases site
    · intro kind q mode h
      simp [Event.accesses, Bump.accesses] at h
      obtain ⟨_,rfl,_⟩ := h
      exact ⟨trivial, Or.inr rfl⟩
    · intro kind q mode h
      simp [Event.accesses, Bump.accesses] at h
      simpa only [h.2.1] using free
    · simp [PendingFence]

#axiomsClean terminal_set_step

#axiomsClean lastSlotItem_max
#axiomsClean source_terminal_set
#axiomsClean terminal_set_readback

#axiomsClean source_exit_of_run
#axiomsClean complete_source_exits
end VeriTile.Bench.T01.Fixed.SourceProgress
