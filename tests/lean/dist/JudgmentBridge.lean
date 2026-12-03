import VeriTile.Dist.Judgment
import tests.lean.dist.Tutorial05K10

/-! #820. The single-tile ideal-real T05 K10 path copies its one scatter
value to its output. The initial output and all exterior cells are arbitrary.
The BF16 kernel and the other T05 launch components are outside this client. -/
namespace VeriTile.Tests.JudgmentBridge
open VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Triton (MemCell)
open VeriTile.Triton.Concurrent (State Backend Window EventProgramIO Program execute Expr update)
open VeriTile.Tests.FetchAddObservation (putCellWrites)
noncomputable section

private abbrev src := @scatterSlot 1 1 1 0 0 0 0
private abbrev dst := @outputSlot 1 1 1 0 0 0
private def cut := Occurrence.segment (.cta ⟨0,[0]⟩) (@readsOf 1 1 1 0 0) (@writesOf 1 1 1 0 0)
private def copy : VeriTile.Triton.Concurrent.Event := .store 0 0 (.load 1 0)
private abbrev window (r : Nat) : Window := ⟨"cell",r,0,1,1,fun _ => true⟩
abbrev io : EventProgramIO Occurrence ℝ ℝ ℝ where
  source := cut
  decoded := some (.tape [copy])
  scalarInputs := [⟨.mem,window 1⟩]
  wordInputs := []
  scalarOutputs := [window 0]
  wordOutputs := []
  encode := id
  observe := fun _ _ => id

private def decodeReal (cell : MemCell) : Option ℝ := do
  let v ← cell.readAs .real
  v

private def layout : MemoryObservation ℝ where
  mem r i := if (r,i) = (0,0) then some (dst, decodeReal)
             else if (r,i) = (1,0) then some (src, decodeReal) else none

open Classical in
def sourceMap : SourceObservation Occurrence ℝ where
  decode source occurrence := if occurrence = source then some [copy] else none
  memory _ := layout

def embed (i : State ℝ) : DistState :=
  (((DistState.single default).putCell src (finiteCell (i.mem 1 0))).putCell dst (finiteCell (i.mem 0 0)))

private theorem before (i : State ℝ) : layout.Observes i (embed i) i := by
  refine ⟨fun _ _ => rfl,?_,fun _ _ => rfl⟩
  intro r j
  by_cases h : (r,j) = (0,0)
  · cases h; simp [layout,CellObservation.read,embed,decodeReal,finiteCell]; rfl
  · by_cases h' : (r,j) = (1,0)
    · cases h'; simp [layout,CellObservation.read,embed,decodeReal,finiteCell,DistState.cell_putCell_ne _ (by decide : src ≠ dst)]; rfl
    · simp only [layout,if_neg h,if_neg h',CellObservation.read]

private def tensor (v : ℝ) : RankTensor 1 (Fin (1*1) × Fin 1) := fun _ _ => v
private theorem placed (i : State ℝ) : Placed (rows := 1) (tensor (i.mem 1 0)) (embed i) := by
  intro r u s
  have er := Subsingleton.elim r (0 : Fin 1); have es := Subsingleton.elim s (0 : Fin 1)
  have eu := Subsingleton.elim u ((0,0) : Coordinate 1 1)
  subst r; subst s; subst u
  change (((embed i).cell src).readAs .real) = _
  rw [embed,DistState.cell_putCell_ne _ (by decide : src ≠ dst),DistState.cell_putCell]; rfl

abbrev singleTile := k10Launch 1 1 1 putCellWrites
private def copied (i : State ℝ) : State ℝ := { i with mem := update i.mem 0 (update (i.mem 0) 0 (i.mem 1 0)) }

private theorem complete_view {i : State ℝ} {sched f} (run : Run singleTile (singleTile.initial (embed i)) sched f)
    (done_ : Complete f) : f.history = [cut] ∧ layout.Observes i f.mem (copied i) := by
  obtain ⟨trace,frame⟩ := k10_single_history _ _ run done_
  have value := (k10_implements _ putCellWrites _ (placed i)).2 _ _ run done_ (0 : Fin 1) (0,0)
  have out : f.mem.cell dst = finiteCell (i.mem 1 0) := by
    convert value using 2
  refine ⟨trace,fun _ _ => rfl,?_,fun _ _ => rfl⟩
  intro r j
  by_cases h : (r,j) = (0,0)
  · cases h; simp [layout,CellObservation.read,out,decodeReal,finiteCell,copied,update]; rfl
  · by_cases h' : (r,j) = (1,0)
    · cases h'; simp [layout,CellObservation.read,frame,embed,DistState.cell_putCell_ne _ (by decide : src ≠ dst),decodeReal,finiteCell,copied,update]; rfl
    · by_cases hr : r = 0
      · subst r; simp_all [layout,CellObservation.read,copied,update]
      · simp only [layout,if_neg h,if_neg h',CellObservation.read]; simp [copied,update,hr]

def formula (v : io.Inputs) : io.Outputs where
  scalars := fun _ _ => v.scalars 0 (0 : Fin 1)
  words := fun p => Fin.elim0 p

private theorem effects {i : State ℝ} {v : io.Inputs} (b : io.InputBinding v i) :
    io.OutputBinding (formula v) (copied i) ∧ io.Frame i (copied i) := by
  have atSrc : i.mem 1 0 = v.scalars 0 (0 : Fin 1) := b.1 0 (0 : Fin 1) rfl
  refine ⟨⟨?_,fun p => Fin.elim0 p⟩,rfl,?_,fun _ _ _ => rfl⟩
  · intro p j _
    have ep := @Subsingleton.elim (Fin 1) inferInstance p 0; subst p
    have ej := @Subsingleton.elim (Fin 1) inferInstance j 0; subst j
    simpa [copied,update,io,window,Window.address,formula] using atSrc
  · intro r j outside
    by_cases hr : r = 0 <;> by_cases hj : j = 0 <;> simp_all [copied,update]
    exact False.elim (outside ⟨window 0,by simp,0,rfl,rfl,rfl⟩)

private theorem safeTape (bounds) (h : io.InBounds bounds) :
    VeriTile.Triton.Concurrent.TapeSafe bounds [copy] := by
  have srcBound := h.1 ⟨.mem,window 1⟩ (by simp) 0 rfl
  have dstBound := h.2.2.1 (window 0) (by simp) 0 rfl
  intro e he
  obtain rfl := List.mem_singleton.mp he
  exact ⟨dstBound,srcBound⟩

theorem k10_refines (b : Backend ℝ) (i : State ℝ) : SourceRefinement io b sourceMap i singleTile (embed i) where
  input := before i
  completed := by
    intro sched f run done_ _
    obtain ⟨trace,view⟩ := complete_view run done_
    exact ⟨.tape [copy],[copy],copied i,rfl,by simp [SourceObservation.events,sourceMap,trace],view,⟨rfl,rfl⟩,safeTape⟩

/-- All possible real inputs and all values of the initial output. -/
theorem k10_implementsOn (b : Backend ℝ) : io.ImplementsOn b (fun _ => True) formula := by
  apply implementsAll_completes_implementsOn io b sourceMap _ formula (fun _ => singleTile) embed
  · intro v _ i bind
    refine ⟨(k10_implements _ putCellWrites _ (placed i)).1,?_⟩
    intro sched f run done_ out observed
    obtain ⟨inputs, memory, words⟩ := MemoryObservation.unique observed (complete_view run done_).2
    simpa only [EventProgramIO.OutputBinding, EventProgramIO.Frame, inputs, memory, words]
      using effects bind
  · intro v _ i _; exact k10_completes _ putCellWrites _ (placed i)
  · intro v _ i _; exact k10_refines b i

/-- The upstream one-cell copy alone establishes this contract; no distributed launch
is needed for this direct proof. `k10_refines` is the separate launch-to-tape result. -/
theorem k10_direct (b : Backend ℝ) : io.ImplementsOn b (fun _ => True) formula := by
  intro v _ i bind
  exact ⟨.tape [copy], rfl, [copy], copied i, ⟨rfl,rfl⟩, safeTape, effects bind⟩

private def localInitial : State Nat :=
  ⟨fun _ _ => 0, fun _ _ => 11, fun _ _ => 7, fun _ _ => 0, fun _ _ => 0⟩

private def localTape : List VeriTile.Triton.Concurrent.Event :=
  [.assign 0 0 (.load 1 0), .compareExchange 0 0 3 9 0 1]

/-- This tape loads 11 into a register and returns the actual old CAS word 7 on a
failed comparison. Its observable memory stays fixed while both local slots change. -/
theorem local_results_are_internal (b : Backend Nat) :
    let out := VeriTile.Triton.Concurrent.run b localTape localInitial
    (Program.tape localTape).Runs b localInitial localTape out ∧
    ({} : MemoryObservation Nat).Observes localInitial (DistState.single default) out ∧
    localInitial.registers 0 0 = 0 ∧ out.registers 0 0 = 11 ∧
    localInitial.returned 0 1 = 0 ∧ out.returned 0 1 = 7 ∧ out.words 0 0 = 7 := by
  refine ⟨⟨rfl,rfl⟩, ?_, rfl, rfl, rfl, rfl, rfl⟩
  refine ⟨fun _ _ => rfl, fun _ _ => rfl, ?_⟩
  intro region offset
  by_cases h : region = 0 <;> by_cases k : offset = 0 <;>
    simp [localInitial, localTape, VeriTile.Triton.Concurrent.run, execute, update,
      CellObservation.read, h, k]

#axiomsClean k10_direct
#axiomsClean local_results_are_internal

/-- Drop the only CTA while retaining the same source contract, physical input
and output bindings, and upstream source tape. The initial state is complete,
its real history translates to `[]`, and it leaves a distinguishing output zero. -/
def emptyLaunch : Launch Unit := {singleTile with start := fun _ => none}
def distinct : State ℝ := ⟨fun _ _ => 0,fun r _ => if r = 1 then 1 else 0,fun _ _ => 0,fun _ _ => 0,fun _ _ => 0⟩
private theorem emptyDone : Complete (emptyLaunch.initial (embed distinct)) := ⟨fun _ => rfl, by simp [Launch.initial]⟩

/-- A nonempty source tape excludes the empty launch for every decoder, upstream initial
state and distributed initial memory. No input binding or choice of observer is needed. -/
theorem empty_any_observer (b : Backend ℝ) (obs : SourceObservation Occurrence ℝ)
    (i : State ℝ) (s : DistState) : ¬ SourceRefinement io b obs i emptyLaunch s := by
  intro ref
  obtain ⟨pg,tape,out,decoded,events,_,runs,_⟩ := ref.completed [] _ (.nil _)
    ⟨fun _ => rfl, by simp [Launch.initial]⟩
    (by rintro ⟨_,_,_,_,_,_,_,_,_,_,hx,_⟩; simp [Launch.initial] at hx)
  cases decoded
  have empty : some [] = some tape := events
  cases Option.some.inj empty
  cases runs.1

theorem empty_same_contract (b : Backend ℝ) : ¬ SourceRefinement io b sourceMap distinct emptyLaunch (embed distinct) :=
  empty_any_observer b sourceMap distinct (embed distinct)

/-- This input binds the upstream input window to one and starts the output at
zero. The physical state of the empty run still observes that unchanged output. -/
def oneInput : io.Inputs where
  scalars := fun _ _ => 1
  words := fun p => Fin.elim0 p

theorem empty_wrong_output : io.InputBinding oneInput distinct ∧
    ¬ ImplementsAll emptyLaunch (embed distinct) (fun f => ∀ out,
      (sourceMap.memory io.source).Observes distinct f.mem out →
        io.OutputBinding (formula oneInput) out ∧ io.Frame distinct out) := by
  constructor
  · refine ⟨?_,fun p => Fin.elim0 p⟩
    intro p j _
    obtain rfl := @Subsingleton.elim (Fin 1) inferInstance p 0
    obtain rfl := @Subsingleton.elim (Fin 1) inferInstance j 0
    change (if (1 : Nat) = 1 then (1 : ℝ) else 0) = 1
    rw [if_pos rfl]
  · intro impl
    have output := (impl.2 [] _ (.nil _) emptyDone distinct (before distinct)).1
    have h := output.1 0 (0 : Fin 1) rfl
    change (if (0 : Nat) = 1 then (1 : ℝ) else 0) = 1 at h
    norm_num at h

#axiomsClean empty_wrong_output

#axiomsClean k10_refines
#axiomsClean k10_implementsOn
#axiomsClean empty_same_contract
#axiomsClean empty_any_observer
end
end VeriTile.Tests.JudgmentBridge
