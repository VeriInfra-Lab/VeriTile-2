import VeriTile.Dist.HB
import VeriTile.Dist.Frontend.TritonDist.LanguageExtra
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

namespace VeriTile.Bench.T04.SignalBeforeDelivery
open VeriTile.Dist VeriTile.Triton
open private deliverMemory bumpMem from VeriTile.Dist.Exec

def writer : Agent := .cta ⟨0,[1]⟩
def reader : Agent := .cta ⟨1,[0]⟩
def writerLane : Agent := .thread ⟨0,[1]⟩ 0 0
def readerLane : Agent := .thread ⟨1,[0]⟩ 0 0
def addr (r : Nat) (region : RegionName) (i : Nat) : Addr := ⟨.global r,region,i⟩
def flag := addr 1 "flag" 0

/-- Two BF16 words, on the nonzero PE0-to-PE1 route. The dispatch and
combine offsets are the K6 slice at HIDDEN=2, MAX_M=4 and m_st=1. -/
def dataPut (dispatch : Bool) : Transfer :=
  let src := if dispatch then 2 else 8
  let dst := if dispatch then 0 else 6
  ⟨[addr 0 "src" src,addr 0 "src" (src+1)],
   [addr 1 "dst" dst,addr 1 "dst" (dst+1)],Bool.true,some ⟨.delivered writer,.add,1,.shmem .release⟩⟩
def headerPut : Transfer :=
  ⟨[addr 0 "splits_src" 2,addr 0 "splits_src" 3],[addr 1 "splits_dst" 0,addr 1 "splits_dst" 1],
   Bool.true,some ⟨.delivered writer,.add,1,.shmem .release⟩⟩
def issue (t : Transfer) : Emission := ⟨writer,.initiate t,.noValue⟩
def fence : Emission := ⟨writer,.fence (.shmem .release),.noValue⟩
def phase : Counter := .phase ⟨0,[1]⟩ 0
def arrive : Emission := ⟨writer,.bump ⟨phase,.add,1,.atomic .cta .release⟩,.noValue⟩
def atPhase (n : Nat) : Emission := ⟨writer,.wait phase .ge n (.atomic .cta .acquire),.noValue⟩
/-- The whole-CTA branch of lowerExtra uses one aggregate arrival in each round. -/
theorem source_barrier (n : Nat) :
    [arrive.event,(atPhase n).event] =
      (Frontend.TritonDist.LanguageExtra.Barrier.mk ⟨0,[1]⟩ ⟨n,1⟩).events := by
  simp [Frontend.TritonDist.LanguageExtra.Barrier.events,arrive,atPhase,phase]
def notify : Emission := ⟨writerLane,.bump ⟨.word flag,.set,2,.shmem .release⟩,.noValue⟩
def poll : Emission := ⟨readerLane,.wait (.word flag) .eq 2 (.shmem .acquire),.noValue⟩

private def code (d : Bool) (a : Agent) : List Emission :=
  if a = writer then [arrive,atPhase 1,issue (dataPut d)] ++ (if d then [issue headerPut] else []) ++ [fence,arrive,atPhase 2,notify]
  else if a = reader then [poll] else []

/-- S4 projection of the default K6 communication sites, after the copy-in.
The sender executes both whole-CTA barrier rounds and the fence. Empty
segments omit local tensor effects; the source binding is checked separately. -/
def launch (d : Bool) (w : CellWrites) : Launch Nat where
  program a := ⟨fun _ => ⟨a,some,fun _ => ∅,fun _ => ∅⟩, fun pc _ =>
    match (code d a)[pc]? with
    | some x => .emitGroup x [] (fun _ => pc+1)
    | none => .finish⟩
  start a := if a = writer ∨ a = reader then some 0 else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun c => if c = phase then some [writer] else none
  cells := w

private def opening (s : Config Nat) (a : Agent) (x : Emission) (pc : Nat) : Config Nat :=
  {s with history := s.history ++ [.segment a ∅ ∅], pc := Function.update s.pc a (some (.waiting x [] (fun _ => pc+1)))}
private def fired (s : Config Nat) (a : Agent) (x : Emission) (pc : Nat) (m : DistState) (p : List Outstanding) : Config Nat :=
  {s with mem := m, pending := p, history := (opening s a x pc).history ++ [.issued a x],
          pc := Function.update (opening s a x pc).pc a (some (.ready (pc+1)))}

private theorem turn {d w} {s : Config Nat} {a x pc m p ret}
    (ready : s.pc a = some (.ready pc)) (atPC : (code d a)[pc]? = some x)
    (owns : x.actor.within a) (access : x.event.AccessibleBy (launch d w).symm x.actor)
    (free : ∀ k b mode, (k,b,mode) ∈ x.event.accesses → ¬ InFlight (opening s a x pc).trace b)
    (ordered : ¬ PendingFence (opening s a x pc).toMachine x)
    (make : Fire (launch d w) (opening s a x pc).toMachine x m p ret) :
    Run (launch d w) s [.agent a,.agent a] (fired s a x pc m p) := by
  refine .cons (t := opening s a x pc) ?_ (.cons ?_ (.nil _))
  · have h := step.segment (l := launch d w) (s := s) (a := a) (pc := pc) ready rfl rfl
      (by simp [launch]) rfl
    simpa [launch,atPC,opening,Next.cursor] using h
  · exact .fire (h := x) (t := []) (k := fun _ => pc+1) (values := [ret])
      (by simp [opening]) (by simpa using owns) (.cons access free ordered make (.nil _))

private theorem noFlag {tr : Trace}
    (h : ∀ z ∈ tr, ∀ t, z.2 = .initiate t → flag ∉ t.dst) : ¬ InFlight tr flag := by
  rintro ⟨t,pos,mem⟩
  have none : tr.countP (fun z => z.2 = .initiate t) = 0 :=
    List.countP_eq_zero.mpr fun z hz isT => h z hz t (by simpa using isT) mem
  simp [Transfer.pending,none] at pos

private theorem append {l : Launch Nat} {s m t : Config Nat} {xs ys : Schedule}
    (first : Run l s xs m) (second : Run l m ys t) : Run l s (xs++ys) t := by
  induction first with
  | nil => exact second
  | cons one _ ih => exact .cons one (ih second)

private def snapshot (s : Config Nat) (t : Transfer) (pc : Nat) : Config Nat :=
  let x := issue t
  let o := opening s writer x pc
  fired s writer x pc s.mem (⟨writer,t,o.history.length,none⟩ :: s.pending)

private theorem putTurn {d w s t pc}
    (ready : s.pc writer = some (.ready pc)) (atPC : (code d writer)[pc]? = some (issue t))
    (nbi : t.nbi = Bool.true) (sizes : t.src.length = t.dst.length) :
    Run (launch d w) s [.agent writer,.agent writer] (snapshot s t pc) := by
  apply turn ready atPC (by rfl)
  · simp [Event.AccessibleBy,issue,Event.accesses,nbi]
  · simp [issue,Event.accesses,nbi]
  · simp [PendingFence,issue]
  · simpa [nbi,issue,opening] using Fire.initiate (l := launch d w) (s := (opening s writer (issue t) pc).toMachine) writer t sizes

private def putsCount (d : Bool) := if d then 2 else 1
private def localStep (s : Config Nat) (x : Emission) (pc : Nat) :=
  fired s writer x pc s.mem s.pending
private def firstArrival (d : Bool) (w : CellWrites) (s : DistState) :=
  localStep ((launch d w).initial s) arrive 0
private def firstReturn (d : Bool) (w : CellWrites) (s : DistState) :=
  localStep (firstArrival d w s) (atPhase 1) 1
private def beforeFence (d : Bool) (w : CellWrites) (s : DistState) :=
  let t := snapshot (firstReturn d w s) (dataPut d) 2
  if d then snapshot t headerPut 3 else t
private def fenced (d : Bool) (w : CellWrites) (s : DistState) :=
  localStep (beforeFence d w s) fence (putsCount d + 2)
private def secondArrival (d : Bool) (w : CellWrites) (s : DistState) :=
  localStep (fenced d w s) arrive (putsCount d + 3)
private def secondReturn (d : Bool) (w : CellWrites) (s : DistState) :=
  localStep (secondArrival d w s) (atPhase 2) (putsCount d + 4)
private def announced (d : Bool) (w : CellWrites) (s : DistState) :=
  let b := secondReturn d w s
  fired b writer notify (putsCount d + 5) (w.put s flag (.of .nat 2)) b.pending
private def returned (d : Bool) (w : CellWrites) (s : DistState) :=
  let b := announced d w s
  fired b reader poll 0 b.mem b.pending

private theorem arriveTurn {d w s pc old}
    (ready : s.pc writer = some (.ready pc)) (codeAt : (code d writer)[pc]? = some arrive)
    (value : (opening s writer arrive pc).count? (launch d w).initialCount phase = some old) :
    Run (launch d w) s [.agent writer,.agent writer] (localStep s arrive pc) := by
  apply turn ready codeAt (by rfl)
  · simp [Event.AccessibleBy,arrive,phase,Event.accesses,Bump.accesses]
  · simp [arrive,phase,Event.accesses,Bump.accesses]
  · simp [PendingFence,arrive,phase]
  · exact Fire.bump _ _ old (fun _ => value)

private theorem phaseTurn {d w s pc n}
    (ready : s.pc writer = some (.ready pc)) (codeAt : (code d writer)[pc]? = some (atPhase n))
    (value : (opening s writer (atPhase n) pc).count? (launch d w).initialCount phase = some n) :
    Run (launch d w) s [.agent writer,.agent writer] (localStep s (atPhase n) pc) := by
  apply turn ready codeAt (by rfl)
  · simp [Event.AccessibleBy,atPhase,phase,Event.accesses]
  · simp [atPhase,phase,Event.accesses]
  · simp [PendingFence,atPhase]
  · exact Fire.wait _ _ _ _ _ n value (Nat.le_refl n)

private theorem toFence (d : Bool) (w : CellWrites) (s : DistState) :
    ∃ cs, Run (launch d w) ((launch d w).initial s) cs (fenced d w s) := by
  have a1 : Run (launch d w) ((launch d w).initial s) _ (firstArrival d w s) :=
    arriveTurn (old := 0) (by simp [Launch.initial,launch]) (by cases d <;> rfl) rfl
  have w1 : Run (launch d w) (firstArrival d w s) _ (firstReturn d w s) :=
    phaseTurn (by simp [firstArrival,localStep,fired]) (by cases d <;> rfl) rfl
  have data := putTurn (d := d) (w := w) (s := firstReturn d w s) (t := dataPut d) (pc := 2)
      (by simp [firstReturn,localStep,fired]) (by cases d <;> rfl) rfl rfl
  have transfers : ∃ cs, Run (launch d w) (firstReturn d w s) cs (beforeFence d w s) := by
    cases d
    · exact ⟨_,data⟩
    · exact ⟨_,append data (putTurn (by simp [snapshot,fired]) rfl rfl rfl)⟩
  obtain ⟨_,puts⟩ := transfers
  have f : Run (launch d w) (beforeFence d w s) [.agent writer,.agent writer] (fenced d w s) := by
    apply turn (pc := putsCount d + 2)
    · cases d <;> simp [beforeFence,putsCount,snapshot,fired]
    · cases d <;> rfl
    · rfl
    · simp [Event.AccessibleBy,fence,Event.accesses]
    · simp [fence,Event.accesses]
    · simp [PendingFence,fence]
    · exact .fence _ _
  exact ⟨_,append a1 (append w1 (append puts f))⟩

private theorem fenceTurn (d : Bool) (w : CellWrites) (s : DistState) :
    ∃ cs, Run (launch d w) ((launch d w).initial s) cs (secondReturn d w s) := by
  obtain ⟨_, past⟩ := toFence d w s
  have a2 : Run (launch d w) (fenced d w s) _ (secondArrival d w s) :=
    arriveTurn (old := 1) (by simp [fenced,localStep,fired]) (by cases d <;> rfl) (by cases d <;> rfl)
  have w2 : Run (launch d w) (secondArrival d w s) _ (secondReturn d w s) :=
    phaseTurn (by simp [secondArrival,localStep,fired]) (by cases d <;> rfl) (by cases d <;> rfl)
  exact ⟨_,append past (append a2 w2)⟩

private theorem flagFree {tr : Trace} {x : Emission}
    (onlyFlag : ∀ k p m, (k,p,m) ∈ x.event.accesses → p = flag)
    (old : ∀ z ∈ tr, ∀ t, z.2 = .initiate t → flag ∉ t.dst) :
    ∀ k p m, (k,p,m) ∈ x.event.accesses → ¬ InFlight tr p := by
  intro k p m hit
  rw [onlyFlag _ _ _ hit]
  exact noFlag old

private theorem announceTurn (d : Bool) (w : CellWrites) (s : DistState) :
    Run (launch d w) (secondReturn d w s) [.agent writer,.agent writer] (announced d w s) := by
  apply turn (pc := putsCount d + 5)
  · simp [secondReturn,localStep,fired]
  · cases d <;> rfl
  · rfl
  · intro k p m hit
    simp [notify,Event.accesses,Bump.accesses,SignalOp.kind] at hit
    rcases hit with ⟨rfl,rfl,rfl⟩; exact ⟨trivial,Or.inr rfl⟩
  · apply flagFree (by intro k p m hit; exact (by simpa [notify,Event.accesses,Bump.accesses,SignalOp.kind] using hit : _ ∧ _ ∧ _).2.1)
    cases d <;> simp [Machine.trace,opening,fired,secondReturn,secondArrival,fenced,firstReturn,firstArrival,localStep,beforeFence,snapshot,Launch.initial,Occurrence.event?,issue,
      dataPut,headerPut,fence,arrive,atPhase,phase,addr,flag]
  · rintro (⟨old,mem,_,_,_,_,_,blocking,_⟩ | ⟨⟨_, _, ev⟩, _⟩)
    cases d <;>
      simp [opening,secondReturn,secondArrival,fenced,firstReturn,firstArrival,
        localStep,beforeFence,snapshot,fired,Launch.initial] at mem <;>
      rcases mem with rfl | rfl <;> cases blocking
    all_goals first | (cases ev; done) | (simp_all; done)
  · cases d <;> exact Fire.bump _ _ 0 (by intro h; cases h)

private theorem waitTurn (d : Bool) (w : CellWrites) (s : DistState) :
    Run (launch d w) (announced d w s) [.agent reader,.agent reader] (returned d w s) := by
  apply turn (pc := 0)
  · cases d <;> simp [announced,secondReturn,secondArrival,fenced,firstReturn,firstArrival,localStep,beforeFence,snapshot,fired,opening,launch,Launch.initial,writer,reader]
  · rfl
  · rfl
  · intro k p m hit
    simp [poll,Event.accesses] at hit
    rcases hit with ⟨rfl,rfl,rfl⟩; exact ⟨trivial,Or.inr rfl⟩
  · apply flagFree (by intro k p m hit; exact (by simpa [poll,Event.accesses] using hit : _ ∧ _ ∧ _).2.1)
    cases d <;> simp [Machine.trace,opening,fired,announced,secondReturn,secondArrival,fenced,firstReturn,firstArrival,localStep,beforeFence,snapshot,Launch.initial,
      Occurrence.event?,issue,notify,dataPut,headerPut,fence,arrive,atPhase,phase,addr,flag]
  · simp [PendingFence,poll]
  · exact Fire.wait _ _ _ _ _ 2 (by simp [Machine.count?,opening,announced,fired,w.read_same]) rfl

def firstSrc (dispatch : Bool) := addr 0 "src" (if dispatch then 2 else 8)
def firstDst (dispatch : Bool) := addr 1 "dst" (if dispatch then 0 else 6)

set_option maxHeartbeats 2000000 in
private theorem deliverNextRecorded (d : Bool) (w : CellWrites) (s : DistState) :
    ∃ f, step (launch d w) (returned d w s) (.delivery 5) f ∧
      f.history = (returned d w s).history ++ [.delivered writer (dataPut d) 5] ∧
      (∀ o ∈ f.pending, o.transfer = headerPut) ∧
      f.mem.cell (firstDst d) = s.cell (firstSrc d) := by
  let outstanding : Outstanding := ⟨writer,dataPut d,5,none⟩
  let pre : List Outstanding := if d then [⟨writer,headerPut,7,none⟩] else []
  have put : step (launch d w) (returned d w s) (.delivery 5) _ :=
    step.deliver (pre := pre) (o := outstanding) (post := []) (old := 0)
      (b := ⟨.delivered writer,.add,1,.shmem .release⟩)
      (by cases d <;> rfl) rfl
      (by intro _; cases d <;> rfl)
      (by cases d <;> simp [pre,FencedBefore,outstanding,dataPut,headerPut])
      (by simp)
      (by
        intro k p m h
        cases d <;> simp [outstanding,dataPut,Event.accesses,Bump.accesses] at h <;>
          rcases h with h|h|h|h <;> rcases h with ⟨rfl,rfl,rfl⟩ <;> exact ⟨trivial,Or.inr rfl⟩)
      (by
        intro k p m h
        cases d <;> simp [pre,outstanding,dataPut,Event.accesses,Bump.accesses] at *
        all_goals rcases h with h|h|h|h <;> (rcases h with ⟨rfl,rfl,rfl⟩; decide))
  refine ⟨_,put,rfl,?_,?_⟩
  · intro o ho
    change o ∈ pre ++ [] at ho
    cases d <;> simp_all [pre]
  cases d <;> simp [deliverMemory,outstanding,dataPut,bumpMem,returned,announced,fired,
    firstSrc,firstDst,addr,flag,launch,w.read_same,w.read_other]

private theorem deliverNext (d : Bool) (w : CellWrites) (s : DistState) :
    ∃ f, step (launch d w) (returned d w s) (.delivery 5) f ∧
      f.mem.cell (firstDst d) = s.cell (firstSrc d) := by
  obtain ⟨f,put,_,_,value⟩ := deliverNextRecorded d w s
  exact ⟨f,put,value⟩

set_option maxHeartbeats 2000000 in
/-- The flag can reach two and the peer's EQ2 can fire with the data still
in flight and its destination unchanged. The next actual S4 delivery copies
the first source word. The dispatch also has its distinct two-word header
pending. This models the communication suffix, without interpreting an
in-flight destination as an admissible payload load. -/
theorem signal_before_delivery (dispatch : Bool) (w : CellWrites) (s : DistState) :
    ∃ cs mid after_, Run (launch dispatch w) ((launch dispatch w).initial s) cs mid ∧
      mid.history.getLast? = some (.issued reader poll) ∧
      (.issued writer notify) ∈ mid.history ∧
      mid.trace = ([(writer,arrive.event),(writer,(atPhase 1).event),(writer,(issue (dataPut dispatch)).event)] ++
        (if dispatch then [(writer,(issue headerPut).event)] else []) ++
        [(writer,fence.event),
         (writer,arrive.event),(writer,(atPhase 2).event),(writerLane,notify.event),(readerLane,poll.event)]) ∧
      (mid.mem.cell flag).readAs .nat = some 2 ∧
      mid.mem.cell (firstDst dispatch) = s.cell (firstDst dispatch) ∧
      InFlight mid.trace (firstDst dispatch) ∧
      (mid.pending.map Outstanding.transfer =
        (if dispatch then [headerPut,dataPut dispatch] else [dataPut dispatch])) ∧
      step (launch dispatch w) mid (.delivery 5) after_ ∧
      after_.mem.cell (firstDst dispatch) = s.cell (firstSrc dispatch) := by
  obtain ⟨_,barriers⟩ := fenceTurn dispatch w s
  have past := append barriers (append (announceTurn dispatch w s) (waitTurn dispatch w s))
  obtain ⟨f,delivered,copied⟩ := deliverNext dispatch w s
  refine ⟨_,_,f,past,?_,?_,?_,?_,?_,?_,?_,delivered,copied⟩
  · simp [returned,fired]
  · simp [returned,announced,fired,opening]
  · cases dispatch <;> rfl
  · simp [returned,announced,fired,w.read_same]
  · cases dispatch <;> apply w.read_other <;> decide
  · refine ⟨dataPut dispatch,?_,?_⟩
    · cases dispatch <;> simp [Machine.trace,returned,announced,secondReturn,secondArrival,fenced,firstReturn,firstArrival,localStep,beforeFence,snapshot,opening,fired,
        Launch.initial,Occurrence.event?,Transfer.pending,issue,notify,poll,fence,arrive,atPhase,phase,dataPut,headerPut]
    · cases dispatch <;> simp [dataPut,firstDst]
  · cases dispatch <;> rfl

/-- At the pre-publication cut the number of completed transfers is zero.
M1's issuing-CTA quiet (with its actual one- or two-transfer target) cannot
return here. Thread zero's own initially-zero delivery count would be a
different counter. -/
theorem quiet_blocks_before_publication (dispatch : Bool) (w : CellWrites) (s : DistState) :
    ∃ cs mid, Run (launch dispatch w) ((launch dispatch w).initial s) cs mid ∧
      ∀ m p v, ¬ Fire (launch dispatch w) mid.toMachine
        ⟨writer,.wait (.delivered writer) .ge (if dispatch then 2 else 1) (.shmem .acquire),.noValue⟩ m p v := by
  obtain ⟨_,barriers⟩ := fenceTurn dispatch w s
  refine ⟨_,_,barriers,?_⟩
  intro m p v wait_
  cases wait_ with
  | wait _ _ _ _ _ old read enabled =>
    have zero : (secondReturn dispatch w s).count? (launch dispatch w).initialCount (.delivered writer) = some 0 := by
      cases dispatch <;> rfl
    rw [zero] at read
    cases read
    cases dispatch <;> simp [Cmp.holds] at enabled

noncomputable def bf16Cell (v : ℝ) : MemCell := .of .bf16 (FloatDType.bf16.ofReal v)

/-- The witness has distinguishable, nonzero old and source BF16 words.
The count signal starts at zero and the dispatch header holds two int32 words. -/
noncomputable def fixture : DistState :=
  { (DistState.single default) with
    numRanks := 2
    cell := fun p => match p.region with
      | "src" => if p.offset % 2 = 0 then bf16Cell 9 else bf16Cell 11
      | "dst" => if p.offset % 2 = 0 then bf16Cell 7 else bf16Cell 13
      | "splits_src" => MemCell.of .int 1
      | "splits_dst" => MemCell.of .int 0
      | _ => MemCell.of .nat 0 }

/-- Both source modes return from EQ2 with old BF16 value 7. One actual
delivery later, the same PE1 address contains the sender's BF16 value 9. -/
theorem stale_seven_then_nine (dispatch : Bool) (w : CellWrites) :
    ∃ cs mid after_, Run (launch dispatch w) ((launch dispatch w).initial fixture) cs mid ∧
      mid.history.getLast? = some (.issued reader poll) ∧ (.issued writer notify) ∈ mid.history ∧
      (mid.mem.cell flag).readAs .nat = some 2 ∧
      mid.mem.cell (firstDst dispatch) = bf16Cell 7 ∧ InFlight mid.trace (firstDst dispatch) ∧
      step (launch dispatch w) mid (.delivery 5) after_ ∧ after_.mem.cell (firstDst dispatch) = bf16Cell 9 := by
  obtain ⟨cs,mid,next,run,wait_,set,_,signal,stale,flight,_,copy,word⟩ := signal_before_delivery dispatch w fixture
  refine ⟨cs,mid,next,run,wait_,set,signal,?_,flight,copy,?_⟩
  · rw [stale]; cases dispatch <;> rfl
  · rw [word]; cases dispatch <;> rfl

#axiomsClean source_barrier
#axiomsClean signal_before_delivery
#axiomsClean quiet_blocks_before_publication
#axiomsClean stale_seven_then_nine
#print_trust_assumptions stale_seven_then_nine
end VeriTile.Bench.T04.SignalBeforeDelivery
