import VeriTile.Dist.Judgment
import tests.lean.dist.CountingSafety
import tests.lean.dist.CountingWitness
import tests.lean.dist.FetchAddObservation

/-! A fixed observation of the physical add-only counter. Two distinct producer
CTAs each issue one discarded ADD. A third CTA waits until both have fired.
The tape exposes the counter updates. Payload and control remain in the S4 run. -/
namespace VeriTile.Tests.ConcurrentBridge
open VeriTile.Dist VeriTile.Tests.Counting
open VeriTile.Triton (MemCell)
open VeriTile.Triton.Concurrent (State Backend Window EventProgramIO TapeSafe update)
open VeriTile.Tests.FetchAddObservation (putCellWrites)

private abbrev TapeEvent := VeriTile.Triton.Concurrent.Event
private def addOne : TapeEvent := .atomicAdd 0 0 (.input 0 0)
private abbrev window : Window := ⟨"counter",0,0,1,1,fun _ => true⟩
private def backend : Backend Nat :=
  ⟨0, Nat.add, fun a b seed => seed + (List.finRange 8).foldl (fun n j => n + a j * b j) 0, id⟩
abbrev io : EventProgramIO Addr Nat Nat Nat where
  source := flag
  decoded := some (.tape [addOne, addOne])
  scalarInputs := [⟨.input,window⟩,⟨.mem,window⟩]
  wordInputs := []
  scalarOutputs := [window]
  wordOutputs := []
  encode := id
  observe := fun _ _ => id

private def increment (p : Addr) : Occurrence → Bool
  | .issued a ⟨issuer,.bump ⟨.word dst,.add,1,.atomic .sys .release⟩,.discardAddResult⟩ =>
    a == issuer && (a == actor .left || a == actor .right) && dst == p
  | _ => false

private def observer : SourceObservation Addr Nat where
  decode p o := some (if increment p o then [addOne] else [])
  memory p := {mem := fun r j => if (r,j) = (0,0) then some (p, fun cell => cell.readAs .nat) else none}

private def initial : State Nat := ⟨fun _ _ => 1,fun _ _ => 0,fun _ _ => 0,fun _ _ => 0,fun _ _ => 0⟩
private def physical : DistState := (DistState.single default).putCell flag (.of .nat 0)
private def records (h : List Occurrence) : List (List TapeEvent) :=
  h.map (fun o => if increment flag o then [addOne] else [])

private theorem translation (h : List Occurrence) :
    observer.events flag h = some (List.replicate (h.countP (increment flag)) addOne) := by
  have allDecoded : h.mapM (observer.decode flag) = some (records h) := by
    induction h with
    | nil => rfl
    | cons o os ih => simp [List.mapM_cons,observer,records] at ih ⊢; rw [ih]; rfl
  rw [SourceObservation.events,allDecoded]
  simp only [Option.map_some,Option.some.injEq]
  clear allDecoded
  induction h with
  | nil => rfl
  | cons o os ih =>
    cases htest : increment flag o <;> simp_all [records,List.replicate_succ]

private theorem physicalZero : (physical.cell flag).readAs .nat = some 0 := by
  rw [physical,DistState.cell_putCell]; rfl

private theorem initialView (i : State Nat) (zero : i.mem 0 0 = 0) :
    (observer.memory flag).Observes i physical i := by
  refine ⟨fun _ _ => rfl,?_,fun _ _ => rfl⟩
  intro r j
  by_cases h : (r,j) = (0,0)
  · cases h; simpa [observer,CellObservation.read,zero] using physicalZero
  · simp only [observer,if_neg h]; rfl

private def resultFrom (i : State Nat) := VeriTile.Triton.Concurrent.run backend [addOne,addOne] i

private theorem finalView (i : State Nat) (zero : i.mem 0 0 = 0) (one : i.input 0 0 = 1)
    {s : DistState} (two : (s.cell flag).readAs .nat = some 2) :
    (observer.memory flag).Observes i s (resultFrom i) := by
  refine ⟨fun _ _ => rfl,?_,fun _ _ => rfl⟩
  intro r j
  by_cases hr : r = 0 <;> by_cases hj : j = 0 <;>
    simp_all [resultFrom,backend,addOne,observer,CellObservation.read,
      VeriTile.Triton.Concurrent.run,VeriTile.Triton.Concurrent.execute,
      VeriTile.Triton.Concurrent.Expr.eval, update]

private theorem safeTape (bounds) (h : io.InBounds bounds) : TapeSafe bounds [addOne,addOne] := by
  have src := h.1 ⟨.input,window⟩ (by simp) 0 rfl
  have dst := h.2.2.1 window (by simp) 0 rfl
  intro e member
  simp only [List.mem_cons,List.not_mem_nil,or_false,or_self] at member
  subst e
  exact ⟨dst,src⟩

private abbrev turns := turnSchedule .left ++ turnSchedule .right ++ turnSchedule .reader
private abbrev expected : List Mark :=
  [(.left,.enter),(.left,.issue),(.left,.leave),(.right,.enter),(.right,.issue),(.right,.leave),
   (.reader,.enter),(.reader,.issue),(.reader,.leave)]

/-- The fixed decoder counts exactly the two physical increments on every complete run.
The observed upstream output changes from zero to two. -/
theorem counting_refines (i : State Nat) (zero : i.mem 0 0 = 0) (one : i.input 0 0 = 1) :
    SourceRefinement io backend observer i (counterLaunch putCellWrites) physical where
  input := initialView i zero
  completed := by
    intro cs f run done_ _
    obtain ⟨h,_,hist,perm,two⟩ := completed_marks physicalZero run done_
    have countEq := (perm.map occurrence).countP_eq (increment flag)
    have expectedCount : (expected.map occurrence).countP (increment flag) = 2 := by decide
    have count : f.history.countP (increment flag) = 2 := by
      rw [hist]; exact countEq.trans expectedCount
    refine ⟨.tape [addOne,addOne],[addOne,addOne],resultFrom i,rfl,?_,finalView i zero one two,⟨rfl,rfl⟩,safeTape⟩
    change observer.events flag f.history = _
    rw [translation,count]; rfl

/-- In the same launch as the refinement, the two producers perform different
physical segment writes. They commute on all initial memories. -/
theorem producer_writes_commute (s : DistState) :
    actor .left ≠ actor .right ∧ payload .left ≠ payload .right ∧
    ((executeSegment putCellWrites .left false s).bind (executeSegment putCellWrites .right false)) =
    ((executeSegment putCellWrites .right false s).bind (executeSegment putCellWrites .left false)) := by
  refine ⟨by decide,by decide,?_⟩
  change some (putCellWrites.put (putCellWrites.put s (payload .left) dataValue) (payload .right) dataValue) =
    some (putCellWrites.put (putCellWrites.put s (payload .right) dataValue) (payload .left) dataValue)
  exact congrArg some (putCellWrites.commute s _ _ _ _ (by decide))

private def afterAdd (m : Machine) (producer : Role) (n : Nat) : Machine :=
  {m with mem := putCellWrites.put m.mem flag (.of .nat (n+1))
          history := m.history ++ [occurrence (producer,.issue)]}

/-- The two decoded atomic additions can issue in either order. The intermediate
histories record different issuing CTAs, and the final physical cell and pending
queue coincide. Both return values are discarded. -/
theorem discarded_adds_commute (m : Machine) (n : Nat) (reads : (m.mem.cell flag).readAs .nat = some n) :
    let l := counterLaunch putCellWrites
    let left := afterAdd m .left n
    let right := afterAdd m .right n
    let twice := putCellWrites.put left.mem flag (.of .nat (n+2))
    Fire l m (emission .left) left.mem m.pending none ∧
    Fire l left (emission .right) twice m.pending none ∧
    Fire l m (emission .right) right.mem m.pending none ∧
    Fire l right (emission .left) twice m.pending none := by
  have next (r : Role) : ((afterAdd m r n).mem.cell flag).readAs .nat = some (n+1) := by
    simp [afterAdd,putCellWrites.read_same]
  exact ⟨Fire.discardAdd _ _ _ _ n reads, Fire.discardAdd _ _ _ _ (n+1) (next .left),
         Fire.discardAdd _ _ _ _ n reads, Fire.discardAdd _ _ _ _ (n+1) (next .right)⟩

/-- Both writes and the reader's successful GE-2 wait occur in one complete
three-CTA run. Its initial zero counter becomes two. -/
theorem completed_wait :
    ∃ f, Run (counterLaunch putCellWrites) ((counterLaunch putCellWrites).initial physical) turns f ∧
      Complete f ∧ occurrence (.left,.enter) ∈ f.history ∧ occurrence (.right,.enter) ∈ f.history ∧
      occurrence (.left,.issue) ∈ f.history ∧ occurrence (.right,.issue) ∈ f.history ∧
      Occurrence.issued (actor .reader) ⟨actor .reader,.wait (.word flag) .ge 2 acquire,.noValue⟩ ∈ f.history ∧
      (f.mem.cell flag).readAs .nat = some 2 ∧ (resultFrom initial).mem 0 0 ≠ initial.mem 0 0 := by
  obtain ⟨f,run,done_,_⟩ := completeCounterWitness putCellWrites physical physicalZero
  obtain ⟨h,_,hist,perm,two⟩ := completed_marks physicalZero run done_
  have inside (m : Mark) (inList : m ∈ expected) : occurrence m ∈ f.history := by
    rw [hist]; exact List.mem_map_of_mem (perm.mem_iff.mpr inList)
  exact ⟨f,run,done_,inside _ (by decide),inside _ (by decide),
    inside _ (by decide),inside _ (by decide),inside (.reader,.issue) (by decide),two,by decide⟩

def admitted (v : io.Inputs) := v.scalars 0 (0 : Fin 1) = 1 ∧ v.scalars 1 (0 : Fin 1) = 0
def output (_ : io.Inputs) : io.Outputs := ⟨fun _ _ => 2,fun p => Fin.elim0 p⟩

private theorem effect (v : io.Inputs) (i : State Nat) (zero : i.mem 0 0 = 0)
    (one : i.input 0 0 = 1) :
    io.OutputBinding (output v) (resultFrom i) ∧ io.Frame i (resultFrom i) := by
  refine ⟨⟨?_,fun p => Fin.elim0 p⟩,rfl,?_,fun _ _ _ => rfl⟩
  · intro port j _
    have ep := @Subsingleton.elim (Fin 1) inferInstance port 0; subst port
    have ej := @Subsingleton.elim (Fin 1) inferInstance j 0; subst j
    change i.mem 0 0 + i.input 0 0 + i.input 0 0 = 2
    omega
  · intro r j outside
    by_cases hr : r = 0 <;> by_cases hj : j = 0 <;>
      simp_all [resultFrom,addOne,VeriTile.Triton.Concurrent.run,
        VeriTile.Triton.Concurrent.execute,update]
    exact False.elim (outside ⟨window,by simp,0,rfl,rfl,rfl⟩)

private theorem portValues {v : io.Inputs} {i : State Nat} (bound : io.InputBinding v i)
    (h : admitted v) : i.mem 0 0 = 0 ∧ i.input 0 0 = 1 :=
  ⟨(bound.1 1 (0 : Fin 1) rfl).trans h.2,(bound.1 0 (0 : Fin 1) rfl).trans h.1⟩

/-- The upstream input ports admit a concrete witness. Unmapped memory remains arbitrary
in the general refinement. -/
theorem admitted_input : ∃ v, admitted v ∧ io.InputBinding v initial := by
  let v : io.Inputs := ⟨fun p _ => if p = 0 then 1 else 0,fun p => Fin.elim0 p⟩
  refine ⟨v,⟨rfl,rfl⟩,?_,fun p => Fin.elim0 p⟩
  intro port j _
  fin_cases port <;> fin_cases j <;> rfl

/-- For every admitted input and every compatible initial upstream state, the
three-CTA launch yields a safe tape with final counter two and preserves the frame. -/
theorem counting_implementsOn :
    io.ImplementsOn backend admitted output := by
  apply implementsAll_completes_implementsOn io backend observer admitted output
    (fun _ => counterLaunch putCellWrites) (fun _ => physical)
  · intro v hv i bound
    obtain ⟨zero,one⟩ := portValues bound hv
    refine ⟨counterSafe physical physicalZero,?_⟩
    intro cs f run done_ out view
    obtain ⟨_,_,_,_,two⟩ := completed_marks physicalZero run done_
    obtain ⟨inputs,memory,words⟩ := MemoryObservation.unique view (finalView i zero one two)
    simpa only [EventProgramIO.OutputBinding,EventProgramIO.Frame,inputs,memory,words]
      using effect v i zero one
  · intro _ _ _ _
    obtain ⟨f,run,done_,_⟩ := completeCounterWitness putCellWrites physical physicalZero
    exact ⟨turns,f,run,done_,(counterDetRaceFree putCellWrites physical physicalZero).1 _ _ run⟩
  · intro v hv i bound
    obtain ⟨zero,one⟩ := portValues bound hv
    exact counting_refines i zero one

#axiomsClean counting_implementsOn
#axiomsClean admitted_input
#axiomsClean counting_refines
#axiomsClean producer_writes_commute
#axiomsClean discarded_adds_commute
#axiomsClean completed_wait

end VeriTile.Tests.ConcurrentBridge
