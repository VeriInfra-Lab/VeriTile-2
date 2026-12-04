import bench.dist.tutorials.T06.Contract
import VeriTile.Dist.HB

/-! Four issuing CTAs and all four rank-local barrier proxies. The run below
stops at the first physical completion acquire. Other agents are started
and may be scheduled independently. No final kernel is modeled here. -/
namespace VeriTile.Bench.T06.WorldBarrier
open VeriTile.Dist
private def writer := issuer 0
private def watch := proxy 2
private def put := transfer 0
private def src : Addr := ⟨.global 0,"rs_per_node",1⟩
private def dst : Addr := ⟨.global 2,"p2p",0⟩
private def waitD := waitFor 0

private def events (joined : Bool) (a : Agent) : List Event :=
  if a = issuer a.rankOf then [.initiate (transfer a.rankOf)] else plan joined a.rankOf

private def idle (a : Agent) : Segment := ⟨a,some,fun _ => ∅,fun _ => ∅⟩

def launch (joined : Bool) (w : CellWrites) : Launch Nat where
  program a := ⟨fun _ => idle a, fun pc _ => match (events joined a)[pc]? with
    | some e => .emitGroup ⟨a,e,.noValue⟩ [] (fun _ => pc + 1)
    | none => .finish⟩
  start a := if a.rankOf < 4 ∧ (a = issuer a.rankOf ∨ a = proxy a.rankOf) then some 0 else none
  symm _ := Bool.true
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = .rendezvous 1 then some (ranks.map proxy) else none
  cells := w

private theorem writerEvents : events Bool.true writer = [.initiate put] := rfl
private theorem readerEvents : events Bool.true watch = ranks.map waitFor ++ [arrive,waitAll] :=
  (plans 2).1
private theorem apart : watch ≠ writer := by decide
private theorem apart' : writer ≠ watch := by decide
private theorem writerStart (w : CellWrites) : (launch Bool.true w).start writer = some 0 := by rfl'
private theorem readerStart (w : CellWrites) : (launch Bool.true w).start watch = some 0 := by rfl'
set_option linter.unusedSimpArgs false in
private theorem prefixRun (w : CellWrites) (σ : DistState) :
    ∃ mid, Run (launch Bool.true w) ((launch Bool.true w).initial σ)
        [.agent writer, .agent writer, .agent watch] mid ∧ mid.history =
          [.segment writer ∅ ∅, .issued writer ⟨writer, .initiate put, .noValue⟩, .segment watch ∅ ∅] ∧
        mid.mem = σ ∧ mid.pending = [⟨writer, put, 1, some [σ.cell src]⟩] ∧
        mid.pc watch = some (.waiting ⟨watch, waitD, .noValue⟩ [] (fun _ => 0 + 1)) := by
  refine ⟨_, .cons (.segment (a := writer) (pc := 0) ?_ rfl rfl ?_ rfl)
    (.cons (.fire (a := writer) (k := fun _ => 0 + 1) ?_ ?_
      (.cons ?_ ?_ ?_ (.initiate writer put rfl) (.nil _)))
    (.cons (.segment (a := watch) (pc := 0) ?_ rfl ?_ ?_ rfl) (.nil _))), ?_, ?_, ?_, ?_⟩
  all_goals
    simp [Launch.initial, writerStart, readerStart, launch, writerEvents, readerEvents, ranks, idle, Next.cursor, Function.update, Machine.trace, apart, apart', waitD]
  all_goals try decide
  · intro kind p m h
    change (kind,p,m) ∈ [(.load,src,.plain)] at h
    simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inl rfl⟩
  · simp [Occurrence.event?, InFlight, Transfer.pending]
  · simp [PendingFence]
  · exact ⟨rfl, _, rfl, rfl⟩

private theorem putDst : put.dst = [dst] := rfl

/-- Positive: while the unsignalled K12 put is pending, watch's `.ge 1`
wait on the writer's delivery counter is not enabled; after the delivery it fires. -/
theorem pending_wait_blocked_then_fires (w : CellWrites) (σ : DistState) :
    ∃ mid, Run (launch Bool.true w) ((launch Bool.true w).initial σ)
        [.agent writer, .agent writer, .agent watch] mid ∧
      InFlight mid.trace dst ∧
      (¬ ∃ u, step (launch Bool.true w) mid (.agent watch) u) ∧
      ∃ after, step (launch Bool.true w) mid (.delivery 1) after ∧
        ∃ u, step (launch Bool.true w) after (.agent watch) u ∧
          u.history.getLast? = some (.issued watch ⟨watch, waitD, .noValue⟩) ∧
          u.mem.cell dst = σ.cell src ∧
          HB (launch Bool.true w) u.history dst 3 4 := by
  obtain ⟨mid, run, hist, mem, pend, atPC⟩ := prefixRun w σ
  have count : mid.count? (launch Bool.true w).initialCount (.delivered writer) = some 0 := by
    simp [Machine.count?, Counter.value, Machine.trace, hist, Occurrence.event?, Event.bump?,
      Launch.initialCount, launch]
  have noAccess : waitD.accesses = [] := rfl
  refine ⟨mid, run, ⟨put, ?_, by simp [putDst]⟩, step_not_enabled_of_blocked atPC
    ⟨[], ⟨watch, waitD, .noValue⟩, [], mid.toMachine, [], rfl, .nil _,
      fun _ _ _ h => by simp [noAccess] at h, fun _ _ _ h => by simp [noAccess] at h,
      Or.inr ⟨_, _, _, _, 0, rfl, rfl, count, by simp [Cmp.holds]⟩⟩, ?_⟩
  · change 0 < put.pending (mid.history.filterMap Occurrence.event?)
    rw [hist]; decide
  refine ⟨_, step.deliver (pre := []) (post := []) (o := ⟨writer, put, 1, some [σ.cell src]⟩)
    (b := ⟨.delivered writer, .add, 1, .shmem .release⟩) (old := 0) (by simp [pend]) rfl
    (fun _ => count) (by simp) (fun _ h => by cases h) ?_ (by simp), ?_⟩
  · intro kind p m h
    change (kind,p,m) ∈ [(.store,dst,.plain)] at h
    simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inr rfl⟩
  refine ⟨_, .fire (a := watch) atPC (fun x hx => by simp at hx; subst hx; decide)
    (.cons (fun _ _ _ h => by simp [noAccess] at h) (fun _ _ _ h => by simp [noAccess] at h)
      (by simp [PendingFence, waitD]) (.wait _ _ _ _ _ 1 ?_ (le_refl 1)) (.nil _)), by simp, ?_, ?_⟩
  · simp [Machine.count?, Counter.value, Machine.trace, hist, Occurrence.event?, Event.bump?,
      Launch.initialCount, launch, put, transfer, Tests.T06Put.k12, writer, issuer, SignalOp.apply]
  · change (w.put mid.mem dst (σ.cell src)).cell dst = _
    exact w.read_same _ _ _
  · apply CountingEdge.hb
    refine ⟨writer,.complete put,watch,.delivered writer,1,.shmem .release,.ge,1,.shmem .acquire,
      by decide,?_,rfl,?_,Or.inl rfl,id,?_,⟨rfl,rfl,Or.inr rfl⟩⟩
    · simp [hist, Occurrence.event?, writer, put, transfer, Tests.T06Put.k12]
    · simp [hist, Occurrence.event?, writer, waitD, waitFor, put, transfer, Tests.T06Put.k12]
    · intro k _ lo hi _
      omega


#axiomsClean pending_wait_blocked_then_fires
end VeriTile.Bench.T06.WorldBarrier
