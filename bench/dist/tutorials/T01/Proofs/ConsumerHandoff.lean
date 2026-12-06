import bench.dist.tutorials.T01.Proofs.ConsumerPrefix
import bench.dist.tutorials.T01.Proofs.HandoffExecution
namespace VeriTile.Bench.T01.Fixed.ConsumerHandoff
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist Execution ConsumerPrefix
open private cfg pc before cut emitted acquire noAccesses from bench.dist.tutorials.T01.Proofs.ConsumerPrefix
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram

private theorem agree (s : DistState) (hs : DistState.SameLocal consumer0 hostState s) :
    BlockAgree ∅ ((before .eq).view consumer0) (s.view consumer0) := by
  have old : DistState.SameLocal consumer0 hostState (before .eq) := by
    exact DistState.sameLocal_setView_ne _ (by decide : consumer0 ≠ producer0) _
  refine ⟨by simp,?_,?_,?_,?_⟩
  · have left := congrArg BlockState.regs old
    have right := congrArg BlockState.regs hs
    exact left.symm.trans right
  · have left := congrArg BlockState.pids old
    have right := congrArg BlockState.pids hs
    exact left.symm.trans right
  · have left := congrArg BlockState.undef old
    have right := congrArg BlockState.undef hs
    exact left.symm.trans right
  · have left := congrArg BlockState.numPids old
    have right := congrArg BlockState.numPids hs
    exact left.symm.trans right

/-- The continuation emitted by the first source wait of PE1 CTA16. -/
noncomputable def consumerContinue :=
  let pair := emitted .eq
  pair.2.resume pair.1

/-- Replay the actual empty-footprint consumer source prologue on a later
physical memory, with its launch geometry and consumer registers intact. -/
theorem park_from_entry (w : CellWrites) (s : Config VeriTile.Dist.Frontend.TritonDist.Cursor)
    (atPC : s.pc consumer0 = some (.ready (body 2 1).start))
    (ranks : s.mem.numRanks = 2) (localState : DistState.SameLocal consumer0 hostState s.mem) :
    let l := hostLaunch .eq w
    ∃ (f : Config VeriTile.Dist.Frontend.TritonDist.Cursor) (c : CutResult), step l s (.agent consumer0) f ∧
      (body 2 1).start.prepare (launchArgs .eq 2 1 16) (s.mem.view consumer0) = some c ∧
      f.mem = s.mem.setView consumer0 c.evaluated.state ∧
      f.pc consumer0 = some (.waiting ⟨consumer0,firstWait .eq 1 0 1,.noValue⟩ [] consumerContinue) ∧
      f.history = s.history ++ [.segment consumer0 ∅ ∅] ∧
      (∀ p, f.mem.cell p = s.mem.cell p) ∧ f.pending = s.pending := by
  classical
  let args := cfg .eq
  have resolver : args.ByteRangeRespects ∅ :=
    args.byteRangeRespects_of_static (fun _ _ _ => none) (fun _ => rfl) _
  have original : pc.prepare args ((before .eq).view consumer0) = some (cut .eq) :=
    (Option.some_get _).symm
  obtain ⟨c,hp,hn,hc,_⟩ := Cursor.prepare_frame resolver original
    (show pc.enter ((before .eq).view consumer0) = some ((before .eq).view consumer0) by rfl)
    (agree s.mem localState) (by rw [noAccesses])
  let l := hostLaunch .eq w
  let mem := s.mem.setView consumer0 c.evaluated.state
  let source := Segment.ofStmts consumer0 c.evaluated.code
  let seg := (l.program consumer0).segment pc
  have ready : prepareIn args pc s.mem = some c := by
    have ag : args.agent.cta?.isSome = Bool.true := by rfl
    have rn : s.mem.numRanks = args.numRanks := ranks
    simp only [prepareIn,ag,rn,guard,ite_true,bind,pure,Option.bind_some]
    exact hp
  have entered : enterDist args pc s.mem = some s.mem := by rfl
  have run : source.run s.mem = some mem := by
    change (stepStmts _ _).map _ = _
    rw [Cursor.prepare_code_runs hp (show pc.enter (s.mem.view consumer0) = some _ by rfl)]
    rfl
  have reads : source.reads s.mem = ∅ := by
    ext p; simp [source,Segment.ofStmts,hc,noAccesses]
  have writes : source.writes s.mem = ∅ := by
    ext p; simp [source,Segment.ofStmts,hc,noAccesses]
  have segRun : seg.run s.mem = some mem := by
    change ((agentProgram args).segment pc).run s.mem = _
    simpa only [agentProgram,ready,entered,Option.bind_some,bind,pure] using run
  have segReads : seg.reads s.mem = ∅ := by
    change ((agentProgram args).segment pc).reads s.mem = _
    simpa only [agentProgram,ready,entered] using reads
  have segWrites : seg.writes s.mem = ∅ := by
    change ((agentProgram args).segment pc).writes s.mem = _
    simpa only [agentProgram,ready,entered] using writes
  let pair := emitted .eq
  have pe : c.next = some pair := hn.trans (Option.some_get _).symm
  have nx : (l.program consumer0).next pc s.mem =
      .emitGroup (acquire .eq) [] (pair.2.resume pair.1) := by
    change (agentProgram args).next pc s.mem = _
    have he : (pair.1.head.emission consumer0,pair.1.tail.map (·.emission consumer0)) =
        (acquire .eq,[]) := by rfl'
    simp only [agentProgram,ready,Option.bind_some,pe]
    rw [show args.agent = consumer0 from rfl, (Prod.mk.inj he).1,(Prod.mk.inj he).2]
  have move := step.segment (l:=l) (s:=s) (a:=consumer0) (pc:=pc) (seg:=seg) atPC rfl rfl
    (by intro p h; rw [segReads,segWrites] at h; exact False.elim (h.elim id id)) segRun
  refine ⟨_,c,move,hp,rfl,?_,?_,?_,rfl⟩
  · change Function.update s.pc consumer0 (((l.program consumer0).next pc s.mem).cursor) consumer0 = _
    rw [Function.update_self,nx]; rfl
  · change s.history ++ [Occurrence.segment consumer0 (seg.reads s.mem) (seg.writes s.mem)] = _
    rw [segReads,segWrites]
  · intro p
    apply (Segment.ofStmts_footprintSound ⟨1,[16]⟩ c.evaluated.code).frame _ _ run p
    change p ∉ source.writes s.mem
    rw [writes]; exact id

#axiomsClean park_from_entry

set_option maxRecDepth 100000
set_option maxHeartbeats 2500000

open HandoffExecution FirstHandoff
open private appendOne arrival ctaWait shmemFence sysFence from bench.dist.tutorials.T01.Proofs.HandoffExecution

private abbrev PC := VeriTile.Dist.Frontend.TritonDist.Cursor

private theorem read_at_wait (w : CellWrites) (s : Config PC) (k : List (Option MemCell) → PC)
    (pc : s.pc consumer0 = some (.waiting ⟨consumer0,firstWait .eq 1 0 1,.noValue⟩ [] k))
    (word : (s.mem.cell peerSignal).readAs .nat = some 1)
    (free : ¬ InFlight s.trace peerSignal) (clear_ : s.pending = []) :
    ∃ f, step (hostLaunch .eq w) s (.agent consumer0) f ∧
      f.pc consumer0 = some (.ready (k [some (.of .nat 1)])) ∧ f.mem = s.mem ∧
      f.history = s.history ++ [.issued consumer0 ⟨consumer0,firstWait .eq 1 0 1,.noValue⟩] := by
  let e : Emission := ⟨consumer0,firstWait .eq 1 0 1,.noValue⟩
  let l := hostLaunch .eq w
  have fire : Fire l s.toMachine e s.mem s.pending (some (.of .nat 1)) := by
    exact Fire.wait _ _ _ _ _ 1 word (by rfl)
  have group : FireGroup l consumer0 s.toMachine [e]
      ⟨s.mem,s.history ++ [.issued consumer0 e],s.pending⟩ [some (.of .nat 1)] := by
    refine .cons ?_ ?_ ?_ fire (.nil _)
    · intro kind p mode h
      change (kind,p,mode) ∈ [(_,peerSignal,_)] at h
      simp only [List.mem_singleton,Prod.mk.injEq] at h
      rw [h.2.1]
      exact ⟨trivial,Or.inl rfl⟩
    · intro kind p mode h
      change (kind,p,mode) ∈ [(_,peerSignal,_)] at h
      simp only [List.mem_singleton,Prod.mk.injEq] at h
      rwa [h.2.1]
    · rintro (⟨o,ho,_⟩ | ⟨_,o,ho,_⟩) <;> rw [clear_] at ho <;> cases ho
  have st := step.fire (l:=l) (s:=s) (a:=consumer0) (k:=k) pc
    (by intro x hx; obtain rfl : x = e := List.mem_singleton.mp hx; rfl) group
  refine ⟨_,st,?_,rfl,rfl⟩
  simp [Function.update]

/-- Slot zero's actual parked cursor resumes on one and all 128 published
queue cells survive the first consumer acquire in the two-rank EQ launch. -/
def FirstAcquire (w : CellWrites) : Prop :=
    let l := hostLaunch .eq w
    let s := afterRelease w
    ∃ (p f : Config PC) (c : CutResult),
      (body 2 1).start.prepare (launchArgs .eq 2 1 16) (s.mem.view consumer0) = some c ∧
      f.mem = s.mem.setView consumer0 c.evaluated.state ∧
      step l s (.agent consumer0) p ∧
      p.pc consumer0 = some (.waiting ⟨consumer0,firstWait .eq 1 0 1,.noValue⟩ [] consumerContinue) ∧
      step l p (.agent consumer0) f ∧
      Fire l p.toMachine ⟨consumer0,firstWait .eq 1 0 1,.noValue⟩ f.mem p.pending (some (.of .nat 1)) ∧
      Run l (l.initial hostState)
      (List.replicate 12 (.agent producer0) ++ [.agent consumer0,.agent consumer0]) f ∧
      f.pc consumer0 = some (.ready (consumerContinue [some (.of .nat 1)])) ∧
      f.history = s.history ++ [.segment consumer0 ∅ ∅,
        .issued consumer0 ⟨consumer0,firstWait .eq 1 0 1,.noValue⟩] ∧
      f.mem.cell peerSignal = .of .nat 1 ∧
      ∀ j : Fin 128, hostState.cell ⟨.global 1,"queue",j.val⟩ = .real (-1) ∧
        f.mem.cell ⟨.global 1,"queue",j.val⟩ = .real 11

/-- Two consumer choices extend twelve producer choices. The only writer
premise is the distributed rank count after its realized publication. -/
theorem acquired (w : CellWrites) (ranks : (afterRelease w).mem.numRanks = 2) :
    FirstAcquire w := by
  let s := afterRelease w
  obtain ⟨p,c,stage,prepared,cutMem,queued,hist,frame,pend⟩ := park_from_entry w s
    (release_consumer_pc w) ranks (release_consumer_local w)
  have word : p.mem.cell peerSignal = .of .nat 1 := (frame peerSignal).trans (release_word w)
  have tr : s.trace = [(producer0,firstWait .eq 1 0 0),(producer0,arrival.event),
      (producer0,ctaWait.event),(producer0,shmemFence.event),(producer0,sysFence.event),
      (producer0,producerRelease.event)] := by rfl'
  have pt : p.trace = s.trace := by simp [Machine.trace,hist,Occurrence.event?]
  have free : ¬ InFlight p.trace peerSignal := by
    rw [pt,tr]; simp [InFlight,Transfer.pending,firstWait,arrival,ctaWait,shmemFence,sysFence,producerRelease]
  have clear_ : p.pending = [] := pend.trans rfl
  obtain ⟨f,fire,resumed,mem,issued⟩ := read_at_wait w p consumerContinue queued (by rw [word]; rfl) free clear_
  have returned : Fire (hostLaunch .eq w) p.toMachine
      ⟨consumer0,firstWait .eq 1 0 1,.noValue⟩ f.mem p.pending (some (.of .nat 1)) := by
    rw [mem]
    exact Fire.wait _ _ _ _ _ 1 (by change (p.mem.cell peerSignal).readAs .nat = some 1; rw [word]; rfl) (by rfl)
  refine ⟨p,f,c,prepared,mem.trans cutMem,stage,queued,fire,returned,appendOne (appendOne (release_run w) stage) fire,resumed,?_,?_,?_⟩
  · rw [issued,hist,List.append_assoc]; rfl
  · rw [mem,word]
  · intro j
    exact ⟨(released_payload w j).1,by rw [mem,frame]; exact (released_payload w j).2⟩

/-- A physical one-cell store supplies the geometry needed for the
fourteen choices directly from its implementation. -/
theorem physical_acquire (w : CellWrites) (physical : w.put = DistState.putCell) :
    FirstAcquire w :=
  acquired _ (release_rank_of_physical_put _ physical)

#axiomsClean acquired
#axiomsClean physical_acquire
end VeriTile.Bench.T01.Fixed.ConsumerHandoff
