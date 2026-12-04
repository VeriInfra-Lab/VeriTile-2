import bench.dist.tutorials.T06.Correct

namespace VeriTile.Bench.T06.FinalSchedule
open VeriTile.Triton VeriTile.Interp VeriTile.Dist VeriTile.Bench.T05.BF16
open VeriTile.Tests.T05Pilot
open FinalOutput

abbrev cta : Cta := ⟨3,[0]⟩
abbrev actor : Agent := .cta cta
abbrev output : Addr := ⟨.global 3,"output",0⟩
abbrev neighbour : Addr := ⟨.global 3,"output",1⟩
def reads : Set Addr := {pe3Remote,pe3Local}
def writes : Set Addr := {output}

/-- Live registers and physical input words for one active final CTA. -/
def sourceState (tma : Bool) (beginNode : Fin 2) (first second : Word) : State (Option Word) :=
  let init : State (Option Word) := {
    init := fun region i => .mk .bf16 (some (if region == "p2p" then
      if i == 0 then first else if i == 1 then second else FP.Value.zero .bf16
      else FP.round .bf16 .ieeeValue 19))
    pids := fun _ => 0, numPids := fun _ => if tma then 1 else 16
    undef := fun d _ _ => FP.Structural.defaultValue d }
  (init.setReg "elems_per_rank" .int [] (fun _ => 1)).setReg "begin_idx" .int [] (fun _ => beginNode.val)

/-- Execute the one active PID-0 CTA at the given start node, preserving its BF16 output bits. The
two branches use the bound K13 descriptor and K14's two scalar registers.
Only the two source cells are active in this one-word-per-shard geometry. -/
def executeAt (tma : Bool) (beginNode : Fin 2) (first second : Word) : Option (State (Option Word)) :=
  let s := sourceState tma beginNode first second
  let body := if tma then T05.ringAt.mirror "p2p" "output" 1 1 beginNode.val 2 256 64
    else FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" 2 32768
  interp (FPValue.partialAlgebra .bf16) body s

/-- PE3 is on node 1. Preserve its public final-reader specialization. -/
abbrev execute (tma : Bool) (remote own : Word) := executeAt tma 1 remote own

/-- The older two-address readback observes this same interpreter execution. -/
theorem execute_readback (tma : Bool) (remote own : Word) :
    finalWords tma remote own = (execute tma remote own).map (fun s =>
      (((s.read "output" 0).read .bf16).bind FP.Value.toRat?,
       ((s.read "output" 1).read .bf16).bind FP.Value.toRat?)) := by
  change (Option.bind (execute tma remote own) _) = _
  cases execute tma remote own <;> rfl

def payload (tma : Bool) (s : DistState) : Option Word := do
  let f ← execute tma (← readBF16 (s.cell pe3Remote)) (← readBF16 (s.cell pe3Local))
  (f.read "output" 0).read .bf16

/-- The actual S4 segment puts only the active output cell back in PE3
memory. In particular physical output[1] retains its own previous contents. -/
def segment (tma : Bool) : Segment where
  agent := actor
  reads _ := reads
  writes _ := writes
  run s := (payload tma s).map fun raw => s.putCell output (bf16Payload raw)

open private paint from tests.lean.dist.Tutorial05K10 in
theorem footprint (tma : Bool) : (segment tma).FootprintSound := by
  let values (s : DistState) := (payload tma s).map fun v => fun _ : Addr => bf16Payload v
  have agree : segment tma = tileAction cta reads writes values := by
    unfold segment tileAction
    congr 1
    funext s
    change (payload tma s).map _ = (values s).map _
    cases h : payload tma s with
    | none => simp [values,h]
    | some v =>
      simp only [values,h,Option.map_some]
      apply congrArg some
      cases s with
      | mk n cell ctx =>
        apply congrArg₂ (DistState.mk n) _ rfl
        funext p
        by_cases hp : p = output <;> simp [writes,Function.update,hp]
  rw [agree]
  apply tileAction_sound
  · intro p h; obtain rfl : p = output := h; decide
  · intro s t h
    have h₀ := h pe3Remote (by simp [reads])
    have h₁ := h pe3Local (by simp [reads])
    simp only [values,payload,h₀,h₁]

/-- The post-barrier launch of its one active CTA. K14's idle PIDs are
outside this launch. Its grid argument inside the actual quotation is 16. -/
def launch (tma : Bool) (w : CellWrites) : Launch Nat :=
  { WorldBarrier.launch Bool.true w with
    start := fun a => if a = actor then some 0 else none
    program := fun a => ⟨fun _ => if a = actor then segment tma
      else ⟨a,some,fun _ => ∅,fun _ => ∅⟩,fun _ _ => .finish⟩ }

/-- A successful source call realizes a distributed scheduler transition,
including physical memory writeback and the complete read/write occurrence. -/
theorem step_at {tma : Bool} {l : Launch Nat} {s : Config Nat} {pc : Nat} {v : Word}
    (ready : s.pc actor = some (.ready pc)) (code : (l.program actor).segment pc = segment tma)
    (done_ : (l.program actor).next pc s.mem = .finish)
    (clear : ∀ p, p ∈ reads ∪ writes → ¬ InFlight s.trace p)
    (value : payload tma s.mem = some v) :
    step l s (.agent actor) { s with
      mem := s.mem.putCell output (bf16Payload v)
      history := s.history ++ [.segment actor reads writes]
      pc := Function.update s.pc actor none } := by
  have acc (p : Addr) (h : p ∈ reads ∪ writes) : AccessibleAt l.symm actor p := by
    rcases h with h|h
    · rcases h with rfl|h
      · exact ⟨by decide, Or.inl rfl⟩
      · obtain rfl : p = pe3Local := h; exact ⟨by decide, Or.inl rfl⟩
    · obtain rfl : p = output := h; exact ⟨by decide, Or.inl rfl⟩
  have theStep := step.segment (l := l) ready code.symm rfl
    (fun p h => ⟨acc p h,clear p h⟩)
    (show (segment tma).run s.mem = some (s.mem.putCell output (bf16Payload v)) by simp [segment,value])
  simpa only [done_,Next.cursor,segment] using theStep

/-- The complete one-choice S4 schedule, started from the physical memory
supplied by the old phase. The result preserves every other cell. -/
theorem run_payload {tma : Bool} (w : CellWrites) {m : DistState} {v : Word}
    (value : payload tma m = some v) :
    let l := launch tma w
    ∃ f, Run l (l.initial m) [.agent actor] f ∧ Complete f ∧
      f.history = [.segment actor reads writes] ∧
      readBF16 (f.mem.cell output) = some v ∧
      (∀ p, p ≠ output → f.mem.cell p = m.cell p) := by
  let l := launch tma w
  have ready : (l.initial m).pc actor = some (.ready 0) := by simp [l,Launch.initial,launch]
  have code : (l.program actor).segment 0 = segment tma := by simp [l,launch]
  have noflight (p : Addr) (_ : p ∈ reads ∪ writes) : ¬ InFlight (l.initial m).trace p := by
    simp [Machine.trace,Launch.initial,InFlight,Transfer.pending]
  have one := step_at ready code (by rfl) noflight value
  refine ⟨_,.cons one (.nil _),⟨?_,by simp [Launch.initial]⟩,rfl,?_,?_⟩
  · intro a; by_cases h : a = actor <;> simp [h,Launch.initial,l,launch,Function.update]
  · exact (congrArg readBF16 (DistState.cell_putCell m output _)).trans (read_written_word v)
  · intro p h; exact DistState.cell_putCell_ne m h _


/-- The host selects the final CTA after all four proxies return. Only the
program counters are initialized for the next launch: distributed memory,
the occurrence history, and pending transfers survive the boundary. -/
def resume (s : Config Nat) : Config Nat :=
  {s with pc := fun a => if a = actor then some (.ready 0) else none}

private theorem no_step {tma : Bool} {w : CellWrites} {s : Config Nat}
    (off : ∀ a, s.pc a = none) (drained : s.pending = []) {c : Choice} {f : Config Nat} :
    ¬ step (launch tma w) s c f := by
  intro one
  cases one with
  | segment atPC _ _ _ _ => rw [off] at atPC; contradiction
  | fire atPC _ _ => rw [off] at atPC; contradiction
  | deliver outstanding _ _ _ _ _ _ =>
    have bad := congrArg List.length outstanding
    simp [drained] at bad

/-- Every complete post-barrier schedule executes the quoted segment once.
Its observed word is exactly the interpreter-produced BF16 payload, and its
only recorded memory accesses are this CTA's two reads and single write. -/
theorem all_completed {tma : Bool} {w : CellWrites} {start : Config Nat} (drained : start.pending = []) {cs f}
    (run : Run (launch tma w) (resume start) cs f) (done_ : Complete f) :
    cs = [.agent actor] ∧ f.history = start.history ++ [.segment actor reads writes] ∧
    ∃ v, payload tma start.mem = some v ∧ readBF16 (f.mem.cell output) = some v ∧
      ∀ p, p ≠ output → f.mem.cell p = start.mem.cell p := by
  cases run with
  | nil => have bad := done_.1 actor; simp [resume] at bad
  | cons one rest =>
    cases one with
    | fire atPC _ _ =>
      simp only [resume] at atPC
      split at atPC <;> simp_all
    | deliver outstanding _ _ _ _ _ _ =>
      have bad := congrArg List.length outstanding
      simp [resume,drained] at bad
    | @segment a pc seg mem atPC code owner access effect =>
      have ha : a = actor := by
        by_contra ne
        simp [resume,ne] at atPC
      clear owner
      subst a
      have segEq : seg = segment tma := by simpa [launch] using code
      subst seg
      change (payload tma start.mem).map _ = some mem at effect
      obtain ⟨v,value,rfl⟩ := Option.map_eq_some_iff.mp effect
      cases rest with
      | nil => exact ⟨rfl,rfl,v,value,by simp [read_written_word],
          fun p hp => DistState.cell_putCell_ne start.mem hp _⟩
      | cons more _ =>
        exfalso
        apply no_step (s := _) _ (by exact drained) more
        intro a
        by_cases h : a = actor <;> simp [h,launch,resume,Function.update,Next.cursor]

#axiomsClean all_completed

/-- Evaluate the two physical inputs before the remote K12 copy completes. -/
def sourceAfterDelivery (tma : Bool) (m : DistState) : Option Word := do
  let f ← execute tma (← readBF16 (m.cell pe1Source)) (← readBF16 (m.cell pe3Local))
  (f.read "output" 0).read .bf16

/-- A single active final CTA consumes exactly the two physical words provided
by every complete K12/barrier schedule, including the cross-PE delivery. -/
theorem phase_inputs (tma : Bool) (w : CellWrites) (init : DistState) {cs f}
    (run : Run (WorldBarrier.launch Bool.true w)
      ((WorldBarrier.launch Bool.true w).initial init) cs f) (done_ : Complete f) :
    payload tma f.mem = sourceAfterDelivery tma init := by
  obtain ⟨copied,framed⟩ := WorldBarrier.all_completed_values run done_
  have remote : f.mem.cell pe3Remote = init.cell pe1Source := copied 1
  have own := framed pe3Local (by intro r; fin_cases r <;> decide)
  simp only [payload,sourceAfterDelivery,remote,own]

open private everyPayload from bench.dist.tutorials.T06.Proofs.PhysicalValues in
open private fields clear from bench.dist.tutorials.T06.Proofs.BarrierSweep in
/-- A complete K12 phase has drained every transfer. Its actual trace
therefore leaves no output or input address in flight on re-launch. -/
theorem phase_clear {w : CellWrites} {init : DistState} {cs f}
    (run : Run (WorldBarrier.launch Bool.true w)
      ((WorldBarrier.launch Bool.true w).initial init) cs f) (done_ : Complete f) :
    f.pending = [] ∧ ∀ p, ¬ InFlight f.trace p := by
  have empty : f.pending = [] := by
    cases eq : f.pending with
    | nil => rfl
    | cons o os =>
      have mem : o ∈ f.pending := by simp [eq]
      obtain ⟨_,snapshot,_⟩ := everyPayload run
      obtain ⟨r,tr,_⟩ := snapshot o mem
      have none := done_.2 o mem
      rw [tr,(fields r).2.2.2] at none
      contradiction
  exact ⟨empty,fun p => clear ⟨cs,run⟩ empty p⟩

/-- The post-barrier CTA appends a real segment occurrence to exactly the
phase history it received. The physical neighbour keeps its previous bits. -/
def FinalRun (tma : Bool) (w : CellWrites) (s : Config Nat) (v : Word) : Prop :=
  ∃ f, Run (launch tma w) (resume s) [.agent actor] f ∧ Complete f ∧
    f.history = s.history ++ [.segment actor reads writes] ∧
    readBF16 (f.mem.cell output) = some v ∧ ∀ p, p ≠ output → f.mem.cell p = s.mem.cell p

theorem after_phase {tma : Bool} {w : CellWrites} {init : DistState} {cs s v}
    (run : Run (WorldBarrier.launch Bool.true w)
      ((WorldBarrier.launch Bool.true w).initial init) cs s) (done_ : Complete s)
    (value : sourceAfterDelivery tma init = some v) : FinalRun tma w s v := by
  have clear := phase_clear run done_
  have ready : (resume s).pc actor = some (.ready 0) := by simp [resume]
  have code : ((launch tma w).program actor).segment 0 = segment tma := by simp [launch]
  have raw : payload tma (resume s).mem = some v := (phase_inputs tma w init run done_).trans value
  have one := step_at ready code (by rfl) (fun p _ => clear.2 p) raw
  refine ⟨_,.cons one (.nil _),⟨?_,?_⟩,rfl,?_,?_⟩
  · intro a; by_cases h : a = actor <;> simp [h,resume,Function.update]
  · simp [resume,clear.1]
  · exact (congrArg readBF16 (DistState.cell_putCell s.mem output _)).trans (read_written_word v)
  · intro p hp; exact DistState.cell_putCell_ne s.mem hp _

#axiomsClean phase_clear
#axiomsClean after_phase

/-- Decode the true output from a completed source call and compare it to
the established two-address quotation reader on the same distributed memory. -/
theorem payload_readback {tma : Bool} {m : DistState} {v : Word}
    (good : payload tma m = some v) :
    (finalReadback tma m).map Prod.fst = some v.toRat? := by
  unfold payload at good
  unfold finalReadback
  cases a : readBF16 (m.cell pe3Remote) with
  | none => simp [a] at good
  | some remote =>
    cases b : readBF16 (m.cell pe3Local) with
    | none => simp [a,b] at good
    | some own =>
      cases e : execute tma remote own with
      | none => simp [a,b,e] at good
      | some f =>
        simp [a,b,e] at good
        simp [execute_readback,e,good]

/-- Every complete final schedule following a completed phase writes the
older public quoted reader's result to the physical PE3 output word. -/
theorem completed_readback {tma : Bool} {w : CellWrites} {init : DistState} {xs ys u f}
    (phase : Run (WorldBarrier.launch Bool.true w)
      ((WorldBarrier.launch Bool.true w).initial init) xs u) (donePhase : Complete u)
    (source : Run (launch tma w) (resume u) ys f) (doneSource : Complete f) :
    ∃ v, readBF16 (f.mem.cell output) = some v ∧
      (finalReadback tma u.mem).map Prod.fst = some v.toRat? ∧
      f.history = u.history ++ [.segment actor reads writes] ∧
      (∀ p, p ≠ output → f.mem.cell p = u.mem.cell p) := by
  obtain ⟨_,history,v,raw,cell,frame⟩ := all_completed (phase_clear phase donePhase).1 source doneSource
  exact ⟨v,cell,payload_readback raw,history,frame⟩

#axiomsClean payload_readback
#axiomsClean completed_readback

/-- Both S4 runs use the same physical memory at the handoff. This proof-carrying
checker returns a word only when the chosen full quotation succeeds. The first
conjunct covers every completed K12/barrier schedule. The second supplies a
specific history with the four fired GE4 waits and four delivery HB edges. -/
def handoff (tma : Bool) (w : CellWrites) (init : DistState) : Option {v : Word //
    (∀ cs f, Run (WorldBarrier.launch Bool.true w)
      ((WorldBarrier.launch Bool.true w).initial init) cs f → Complete f →
      FinalRun tma w f v) ∧
    ∃ cs f, Run (WorldBarrier.launch Bool.true w)
      ((WorldBarrier.launch Bool.true w).initial init) cs f ∧ Complete f ∧
      (∀ r : Fin 4, (f.history[53+2*r.val]? >>= Occurrence.event?) = some (WorldBarrier.proxy r,WorldBarrier.waitAll)) ∧
      (∀ r : Fin 4, HB (WorldBarrier.launch Bool.true w) f.history
        (WorldBarrier.dstOf r) (2+3*r.val) (13+10*(WorldBarrier.peer r).val+2*r.val)) ∧
      FinalRun tma w f v } :=
  match h : sourceAfterDelivery tma init with
  | none => none
  | some v => some ⟨v, by
      have allDone {cs f} (run : Run (WorldBarrier.launch Bool.true w)
          ((WorldBarrier.launch Bool.true w).initial init) cs f) (done_ : Complete f) :
          FinalRun tma w f v := after_phase run done_ h
      refine ⟨fun _ _ => allDone,?_⟩
      obtain ⟨cs,f,run,done_,_,_,waits,order⟩ := WorldBarrier.complete_world w init
      exact ⟨cs,f,run,done_,waits,order,allDone run done_⟩⟩

#axiomsClean handoff
#axiomsClean phase_inputs
#print_trust_assumptions phase_inputs

#axiomsClean execute_readback
#axiomsClean footprint
#axiomsClean step_at
#axiomsClean run_payload
end VeriTile.Bench.T06.FinalSchedule
