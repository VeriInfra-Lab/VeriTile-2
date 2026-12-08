import bench.dist.tutorials.T06.Kernels
import tests.lean.dist.Tutorial06Put
import tests.lean.dist.Tutorial06Order
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.T06.TransferHandoff
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests.T06Put (k12)

/-- Four ranks, two per node, one BF16 element per destination chunk. -/
def writer : Agent := .cta ⟨1, [0]⟩
def reader : Agent := .cta ⟨3, [0]⟩
def packet := k12 1 4 2 0 1
def src : Addr := ⟨.global 1, "rs_per_node", 1⟩
def remote : Addr := ⟨.global 3, "p2p", 0⟩
def own : Addr := ⟨.global 3, "p2p", 1⟩
def out : Addr := ⟨.global 3, "output", 0⟩

private def args (world : Nat) : LaunchArgs where
  agent := writer
  numRanks := world
  symmetric name := name == "rs_per_node" || name == "p2p"
  wholeCta := Bool.true
  collectiveReady := fun _ => Bool.true
  order := fun _ _ => Equiv.refl _
  waitReading := .eq
  byteRange := fun _ addr extra bytes => do
    guard (extra.isNone && bytes % 2 == 0 && addr.offset + bytes / 2 ≤ world / 2)
    return (List.range (bytes / 2)).map (fun i => {addr with offset := addr.offset + i})

private def set (s : BlockState) (name : RegName) (x : Int) :=
  s.setReg name .int [] (Tile.scalar x)

noncomputable def sourceCut (world offset : Nat) : Option (Option Event) := do
  let body := kernel_inter_node_p2p_for_same_local_rank "rs_per_node" "p2p"
  let initial := set (set (set (set default "offset" offset) "local_world_size" 2) "M_per_rank" 1) "N" 1
  let cut ← body.start.prepare (args world) initial
  return cut.next.map (fun pair => pair.1.head.event)

set_option maxRecDepth 16000 in
theorem sourcePut : sourceCut 4 0 = some (some (.initiate packet)) := by rfl'

#axiomsClean sourcePut


/-- Destination rank 3 is on node 1. The two-node final reduction starts at
node 0 and adds node 1, as in the pinned order. Its inputs are the already
computed per-node partials; the transfer writes the first of these cells. -/
private noncomputable def tile (w : CellWrites) : Segment where
  agent := reader
  run s := do
    let a ← (s.cell remote).readAs .real
    let b ← (s.cell own).readAs .real
    return w.put s out (.of .real (a + b))
  reads _ := {remote,own}
  writes _ := {out}
private def idle (a : Agent) : Segment := ⟨a,some,fun _ => ∅,fun _ => ∅⟩
private def put : Emission := ⟨writer,.initiate packet,.noValue⟩
private def completion : Emission := ⟨reader,.wait (.delivered writer) .ge 1 (.shmem .acquire),.noValue⟩

private noncomputable abbrev launchWith (covered : Bool) (w : CellWrites) (readerEvent : Emission) : Launch Bool where
  program a := ⟨fun phase => if a = reader ∧ phase = Bool.true then tile w else idle a,
    fun phase _ => if phase then .finish
      else if a = writer then .emitGroup put [] (fun _ => Bool.true)
      else if a = reader then .emitGroup readerEvent [] (fun _ => Bool.true) else .finish⟩
  start a := if a = writer then some Bool.false else if a = reader then some (!covered) else none
  symm _ := True
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

/-- The single tested covered transfer, with an explicit observation of its
completion. This residual model distinguishes a destination-side dependency
from the separate problem of deriving it at the real four-PE world barrier. -/
noncomputable def launch (covered : Bool) (w : CellWrites) : Launch Bool :=
  launchWith covered w completion

private noncomputable def opening (b : Bool) (w : CellWrites) (s : DistState) : Config Bool :=
  { (launch b w).initial s with
    history := [.segment writer ∅ ∅]
    pc := Function.update ((launch b w).initial s).pc writer (some (.waiting put [] (fun _ => Bool.true))) }
private noncomputable def issued (b : Bool) (w : CellWrites) (s : DistState) : Config Bool :=
  { opening b w s with
    history := [.segment writer ∅ ∅,.issued writer put]
    pending := [⟨writer,packet,1,some [s.cell src]⟩]
    pc := Function.update (opening b w s).pc writer (some (.ready Bool.true)) }

private theorem issue (b : Bool) (w : CellWrites) (s : DistState) (readerEvent : Emission := completion) :
    Run (launchWith b w readerEvent) ((launchWith b w readerEvent).initial s) [.agent writer,.agent writer] (issued b w s) := by
  apply Run.cons (t := opening b w s)
  · exact .segment (pc := Bool.false) (by simp [Launch.initial,launchWith]) rfl rfl (by simp [launchWith,idle]) rfl
  apply Run.cons (t := issued b w s) _ (.nil _)
  apply step.fire (a := writer) (h := put) (t := []) (k := fun _ => Bool.true)
    (final := (issued b w s).toMachine) (values := [none]) (by simp [opening])
  · intro y h; simp at h; subst y; decide
  apply FireGroup.cons
  · intro kind p m h
    change (kind,p,m) ∈ [(.load,src,.plain)] at h
    simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inl rfl⟩
  · intro _ p _ _
    simp [opening, Machine.trace, Occurrence.event?, InFlight, Transfer.pending]
  · rintro (⟨o,mem,_⟩ | ⟨_,o,mem,_⟩) <;> simp [opening,Launch.initial] at mem
  · exact Fire.initiate _ _ rfl
  · exact .nil _

/-- In the uncovered residual launch the reader is already ready at the
actual K12 issue cut. Its next tile reads the precise outstanding destination. -/
theorem pending_reader (w : CellWrites) (s : DistState) :
    ∃ f, Run (launch Bool.false w) ((launch Bool.false w).initial s)
      [.agent writer,.agent writer] f ∧ f.pc reader = some (.ready Bool.true) ∧
      (⟨writer,packet,1,some [s.cell src]⟩ : Outstanding) ∈ f.pending ∧
      remote ∈ (((launch Bool.false w).program reader).segment Bool.true).reads f.mem :=
  ⟨issued Bool.false w s,issue Bool.false w s,by rfl',by simp [issued],by simp [launch,tile]⟩

private def deliveredHistory : History :=
  [.segment writer ∅ ∅,.issued writer put,.delivered writer packet 1]

private theorem deliver (b : Bool) (w : CellWrites) (s : DistState) (readerEvent : Emission := completion) :
    ∃ f, step (launchWith b w readerEvent) (issued b w s) (.delivery 1) f ∧
      f.mem.cell remote = s.cell src ∧ (∀ p, p ≠ remote → f.mem.cell p = s.cell p) ∧
      f.history = deliveredHistory ∧ f.pending = [] ∧ f.pc = (issued b w s).pc := by
  refine ⟨_, step.deliver (l := launchWith b w readerEvent) (s := issued b w s)
    (pre := []) (post := []) (o := ⟨writer,packet,1,some [s.cell src]⟩)
    (b := ⟨.delivered writer,.add,1,.shmem .release⟩) (old := 0) rfl rfl ?_ ?_ ?_ ?_ ?_,
    w.read_same _ _ _, fun p apart => w.read_other _ _ _ _ apart, rfl, rfl, rfl⟩
  · intro _; rfl
  · simp
  · intro p impossible; cases impossible
  · intro kind p m h
    change (kind,p,m) ∈ [(.store,remote,.plain)] at h
    simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inr rfl⟩
  · simp

private theorem freeAfter (s : Config Bool) (hist : s.history = deliveredHistory) (p : Addr) :
    ¬ InFlight s.trace p := by
  intro ⟨t, flight, _⟩
  change 0 < t.pending (s.history.filterMap Occurrence.event?) at flight
  rw [hist] at flight
  by_cases eq : t = packet
  · subst t; exact (by decide : ¬ 0 < packet.pending (deliveredHistory.filterMap Occurrence.event?)) flight
  · simp [deliveredHistory, Occurrence.event?, put, Transfer.pending, Ne.symm eq] at flight

private theorem reduceStep (b : Bool) (w : CellWrites) (f : Config Bool)
    (atPC : f.pc reader = some (.ready Bool.true)) (free : ∀ p, ¬ InFlight f.trace p)
    (a b' : ℝ) (remoteValue : f.mem.cell remote = .of .real a)
    (ownValue : f.mem.cell own = .of .real b') (readerEvent : Emission := completion) :
    ∃ final, step (launchWith b w readerEvent) f (.agent reader) final ∧ final.mem = w.put f.mem out (.of .real (a+b')) ∧
      final.history = f.history ++ [.segment reader {remote,own} {out}] ∧
      final.pc = Function.update f.pc reader none ∧ final.pending = f.pending := by
  refine ⟨_, step.segment (l := launchWith b w readerEvent) (s := f) (a := reader)
    (pc := Bool.true) (seg := tile w) (mem := w.put f.mem out (.of .real (a+b'))) atPC (by simp [launchWith]) rfl ?_
      (by simp [tile,remoteValue,ownValue,MemCell.readAs_of_same]),rfl,rfl,rfl,rfl⟩
  intro a mem; refine ⟨?_,free a⟩
  change a ∈ ({remote,own} : Set Addr) ∪ {out} at mem
  simp at mem
  rcases mem with rfl | rfl | rfl <;> exact ⟨trivial,Or.inl rfl⟩


private theorem appendRun {l : Launch P} {a b c : Config P} {xs ys : Schedule}
    (x : Run l a xs b) (y : Run l b ys c) : Run l a (xs ++ ys) c := by
  induction x with
  | nil => exact y
  | cons step _ ih => exact .cons step (ih y)

private def readOcc : Occurrence := .segment reader {remote,own} {out}

private theorem noCoverageRace (l : Launch Bool) : DataRace l (deliveredHistory ++ [readOcc]) := by
  let h := deliveredHistory ++ [readOcc]
  have unord : ¬ HB l h remote 2 3 := by
    intro hb
    cases hb with
    | tail first last =>
      have := HB.lt first
      have := HB.lt (Relation.TransGen.single last)
      omega
    | single edge =>
      obtain ⟨x,y,hx,hy,_,po | round | delivery | sync | counting | m6 | quiet⟩ := edge
      all_goals change some (.delivered writer packet 1) = some x at hx
      all_goals change some readOcc = some y at hy
      all_goals cases hx; cases hy
      · simp [Occurrence.program?] at po
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := round
        simp [h,deliveredHistory,readOcc,Occurrence.event?] at dst
      · obtain ⟨_,_,_,bad⟩ := delivery; cases bad
      · obtain ⟨_,_,_,_,_,bad,_⟩ := sync; cases bad
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := counting
        simp [h,deliveredHistory,readOcc,Occurrence.event?] at dst
      · obtain ⟨_,edge⟩ := m6.round
        obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := edge
        simp [h,deliveredHistory,readOcc,Occurrence.event?] at dst
      · obtain ⟨_, _, _, _, dst, -, -⟩ := quiet.target
        simp [h,deliveredHistory,readOcc,Occurrence.event?] at dst
  exact ⟨2,3,.delivered writer packet 1,readOcc,remote,.store,.load,.plain,.plain,
    by decide,rfl,rfl,by change (AccessKind.store,remote,Mode.plain) ∈ [(.store,remote,.plain)]; simp,by simp [readOcc,Occurrence.access],Or.inl rfl,id,unord⟩

/-- Reachable four-step trace of the covered source put followed by the
uncovered handwritten reduction. The two physical accesses stay observable
at their actual history positions. -/
theorem uncovered_trace (w : CellWrites) (s : DistState) (a b : ℝ)
    (source : s.cell src = .of .real a) (localValue : s.cell own = .of .real b) :
    ∃ f, Run (launch Bool.false w) ((launch Bool.false w).initial s)
      [.agent writer,.agent writer,.delivery 1,.agent reader] f ∧
      f.history = [.segment writer ∅ ∅,.issued writer ⟨writer,.initiate packet,.noValue⟩,
        .delivered writer packet 1,.segment reader {remote,own} {out}] := by
  obtain ⟨mid,stepD,word,frame,hist,_,pc⟩ := deliver Bool.false w s
  have ready : mid.pc reader = some (.ready Bool.true) := by rw [pc]; rfl'
  obtain ⟨f,stepR,_,last,_,_⟩ := reduceStep Bool.false w mid ready (freeAfter mid hist)
    a b (word.trans source) ((frame own (by decide)).trans localValue)
  refine ⟨f,appendRun (issue Bool.false w s) (.cons stepD (.cons stepR (.nil _))),?_⟩
  rw [last,hist]
  rfl

/-- Deleting the dependency lets the physical transfer land and the final
handwritten two-node tile immediately read the same word without an HB edge.
The removed wait stands in for the barrier at T06:398. Both events
are in a reachable schedule even though the payload happens to be current. -/
theorem withoutCoverage (w : CellWrites) (s : DistState) (a b : ℝ)
    (source : s.cell src = .of .real a) (localValue : s.cell own = .of .real b) :
    ∃ f, Run (launch Bool.false w) ((launch Bool.false w).initial s)
      [.agent writer,.agent writer,.delivery 1,.agent reader] f ∧ DataRace (launch Bool.false w) f.history := by
  obtain ⟨f,run,hist⟩ := uncovered_trace w s a b source localValue
  refine ⟨f,run,?_⟩
  rw [hist]
  exact noCoverageRace _

#axiomsClean withoutCoverage

private def idleRead : Occurrence := .segment reader ∅ ∅
private def waitRead : Occurrence := .issued reader completion

private theorem observeDelivery (w : CellWrites) (s : Config Bool)
    (atPC : s.pc reader = some (.ready Bool.false))
    (log : s.history = deliveredHistory) (empty : s.pending = []) :
    ∃ f, Run (launch Bool.true w) s [.agent reader,.agent reader] f ∧ f.mem = s.mem ∧
      f.pc reader = some (.ready Bool.true) ∧
      f.history = deliveredHistory ++ [idleRead,waitRead] ∧
      (∀ actor, actor ≠ reader → f.pc actor = s.pc actor) ∧ f.pending = [] := by
  let opened : Config Bool := {s with
    history := s.history ++ [idleRead]
    pc := Function.update s.pc reader (some (.waiting completion [] (fun _ => Bool.true))) }
  have first : step (launch Bool.true w) s (.agent reader) opened := by
    apply step.segment (pc := Bool.false) (seg := idle reader) (mem := s.mem) atPC
      (by simp [launch]) rfl (by simp [idle]) rfl
  have next : s.count? (launch Bool.true w).initialCount (.delivered writer) = some 1 := by
    change some (Counter.value (launch Bool.true w).initialCount s.trace (.delivered writer)) = _
    rw [show s.trace = deliveredHistory.filterMap Occurrence.event? by unfold Machine.trace; rw [log]]
    rfl
  let final : Config Bool := {opened with
    history := opened.history ++ [waitRead]
    pc := Function.update opened.pc reader (some (.ready Bool.true)) }
  refine ⟨final,.cons first (.cons ?_ (.nil _)),rfl,by simp [final],by simp [final,opened,log],?_,empty⟩
  swap
  · intro actor other; simp [final,opened,other]
  apply step.fire (a := reader) (h := completion) (t := []) (k := fun _ => Bool.true)
      (final := final.toMachine) (values := [none]) (by simp [opened])
  · intro x hx; simp at hx; subst x; decide
  apply FireGroup.cons
  · intro k p m mem; simp [completion,Event.accesses] at mem
  · intro k p m mem; simp [completion,Event.accesses] at mem
  · rintro (⟨o,ho,_⟩ | ⟨_,o,ho,_⟩) <;> simp [opened,empty] at ho
  · apply Fire.wait reader (.delivered writer) .ge 1 (.shmem .acquire) 1 _ (by decide : 1 ≤ 1)
    simpa [opened,Machine.count?,Machine.trace,idleRead,Occurrence.event?] using next
  · exact .nil _

private theorem ordered (w : CellWrites) (suffix : List Occurrence := []) :
    HB (launch Bool.true w) (deliveredHistory ++ [idleRead,waitRead,readOcc] ++ suffix) remote 2 5 := by
  let h := deliveredHistory ++ [idleRead,waitRead,readOcc] ++ suffix
  have first : CountingEdge (launch Bool.true w) h remote 2 4 := by
    refine ⟨writer,.complete packet,reader,.delivered writer,1,.shmem .release,.ge,1,.shmem .acquire,
      by decide,rfl,rfl,rfl,Or.inl rfl,id,?_,?_⟩
    · intro k x lo hi at_k
      obtain rfl : k = 3 := by omega
      simp [h,deliveredHistory,idleRead] at at_k
      subst at_k
      simp [Occurrence.onlyAddsTo]
    · exact ⟨rfl,rfl,Or.inr rfl⟩
  exact first.hb.trans (.single ⟨waitRead,readOcc,rfl,rfl,by decide,Or.inl ⟨reader,rfl,rfl⟩⟩)

/-- With delivery coverage the same physical reader consumes the transported
value. The witness includes both a real scheduler path and physical-cell HB. -/
theorem coveredReduction (w : CellWrites) (s : DistState) (a b : ℝ)
    (source : s.cell src = .of .real a) (localValue : s.cell own = .of .real b) :
    ∃ f, Run (launch Bool.true w) ((launch Bool.true w).initial s)
      [.agent writer,.agent writer,.delivery 1,.agent reader,.agent reader,.agent reader] f ∧
      f.mem.cell out = .of .real (a+b) ∧ HB (launch Bool.true w) f.history remote 2 5 ∧
      f.history = deliveredHistory ++ [idleRead,waitRead,readOcc] ∧ f.pending = [] ∧
      ∀ actor, f.pc actor = if actor = writer then some (.ready Bool.true) else none := by
  obtain ⟨mid,stepD,word,frame,hist,empty,pc⟩ := deliver Bool.true w s
  have ready : mid.pc reader = some (.ready Bool.false) := by rw [pc]; rfl'
  obtain ⟨seen,steps,mem,active,seenLog,seenPC,clear⟩ := observeDelivery w mid ready hist empty
  have free (p : Addr) : ¬ InFlight seen.trace p := by
    change ¬ InFlight (seen.history.filterMap Occurrence.event?) p
    rw [seenLog]
    exact (show ¬ InFlight (deliveredHistory.filterMap Occurrence.event?) p from
      by simpa [Machine.trace,hist] using freeAfter mid hist p)
  obtain ⟨f,stepR,lastMem,lastLog,lastPC,lastPending⟩ := reduceStep Bool.true w seen active free a b
    (by rw [mem,word,source]) (by rw [mem,frame own (by decide),localValue])
  have tails := appendRun steps (.cons stepR (.nil _))
  refine ⟨f,appendRun (issue Bool.true w s) (.cons stepD tails),?_,?_,by rw [lastLog,seenLog]; rfl,lastPending.trans clear,?_⟩
  · rw [lastMem,w.read_same]
  · rw [lastLog,seenLog]
    exact ordered w
  · intro actor; rw [lastPC]
    by_cases r : actor = reader
    · subst actor; rfl'
    · simp only [Function.update_of_ne r]; rw [seenPC _ r,pc]
      by_cases eq : actor = writer
      · subst actor; simp [issued]
      · simp [issued,opening,launch,eq,r,Launch.initial]

#axiomsClean coveredReduction


/-- For output rank 3, row 0, the already-computed level-one partials are
the two source nodes' contributions. The actual output cell then equals S7. -/
theorem coveredS7 (w : CellWrites) (s : DistState)
    (x : RankTensor 4 (Fin (4 * 1) × Unit))
    (source : s.cell src = .of .real (x 0 (3,()) + x 1 (3,())))
    (localValue : s.cell own = .of .real (x 2 (3,()) + x 3 (3,()))) :
    ∃ f, Run (launch Bool.true w) ((launch Bool.true w).initial s)
      [.agent writer,.agent writer,.delivery 1,.agent reader,.agent reader,.agent reader,.agent writer] f ∧ Complete f ∧
      f.mem.cell out = .of .real (reduceScatter (fun r _ => VeriTile.Tests.T06Order.order
        (nodes := 2) (locals := 2) r) x 3 ((0 : Fin 1),())) ∧
      HB (launch Bool.true w) f.history remote 2 5 := by
  obtain ⟨s',run,val,_,hist,empty,pcs⟩ := coveredReduction w s _ _ source localValue
  have done := @step.segment _ (launch Bool.true w) s' writer Bool.true (idle writer) s'.mem
    (by simpa using pcs writer) (by simp [launch,writer,reader]) rfl (by simp [idle]) rfl
  refine ⟨_,appendRun run (.cons done (.nil _)),⟨?_,by simp [empty]⟩,?_,?_⟩
  · intro actor
    by_cases e : actor = writer
    · subst actor; simp [launch,Next.cursor]
    · simpa [e] using pcs actor
  · rw [val]; congr 1
  · change HB _ (s'.history ++ [.segment writer ∅ ∅]) remote 2 5
    rw [hist]
    exact ordered w [.segment writer ∅ ∅]

#axiomsClean coveredS7

set_option maxRecDepth 16000 in
/-- On a third node the second nonlocal iteration of this very same K12 CTA
has a different physical destination and the same completion counter. -/
theorem threeNodeSource :
    sourceCut 6 0 = some (some (.initiate (k12 1 6 2 0 1))) ∧
    sourceCut 6 1 = some (some (.initiate (k12 1 6 2 1 1))) ∧
    (k12 1 6 2 0 1).dst = [⟨.global 3,"p2p",0⟩] ∧
    (k12 1 6 2 1 1).dst = [⟨.global 5,"p2p",0⟩] ∧
    (k12 1 6 2 0 1).completion = (k12 1 6 2 1 1).completion := by
  exact ⟨by rfl',by rfl',rfl,rfl,rfl⟩

private def barrier (rank : Nat) : Shmem.Barrier := ⟨.rank rank,⟨0,1⟩,4⟩

/-- At host rank 1 a direct call to the SHMEM barrier's same-issuer
predicate can be satisfied without accounting for its distinct kernel CTA.
Its two ordinary rendezvous events do not themselves observe its delivery. -/
theorem bareWorldBarrier :
    (barrier 1).ReturnsAfterTransfers [(writer, (1 : Nat))] (fun _ => False) ∧
    (barrier 1).events = [.bump ⟨.rendezvous 1,.add,1,.shmem .release⟩,
      .wait (.rendezvous 1) .ge 4 (.shmem .acquire)] := by
  refine ⟨?_,rfl⟩
  intro op mem
  simp [barrier,writer] at mem

/-- Different source agents on one PE. The host operation has really completed.
The D2 premise for this barrier can hold although the CTA's put has not completed. -/
theorem host_return_does_not_cover_cta (pe : Nat) (pids : List Nat) (round : Shmem.TeamRound) (count : Nat) :
    let host := Agent.rank pe
    let writer := Agent.cta ⟨pe,pids⟩
    let b : Shmem.Barrier := ⟨host,round,count⟩
    let earlier := [(host,0),(writer,1)]
    let completed := fun (op : Nat) => op = 0
    b.ReturnsAfterTransfers earlier completed ∧ (writer,1) ∈ earlier ∧ ¬ completed 1 := by
  dsimp
  constructor
  · intro op member; simpa using member
  · simp

#axiomsClean host_return_does_not_cover_cta
#print_trust_assumptions coveredS7
#print_trust_assumptions withoutCoverage

#axiomsClean threeNodeSource
#axiomsClean bareWorldBarrier
end VeriTile.Bench.T06.TransferHandoff
