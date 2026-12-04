import bench.dist.tutorials.T06.Proofs.StreamSafety
import bench.dist.tutorials.T06.Proofs.SignedStream

namespace VeriTile.Bench.T06.ReturnToReader
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.T05.BF16
open WorldBarrier
open private Regular Post after_publish post_step ReaderState AcqAt TileAt at_ready at_acquire keepIndex from bench.dist.tutorials.T06.Proofs.StreamCompletion
open private embed published from bench.dist.tutorials.T06.Proofs.ReturnToReader
open private earlier_return suffix_history from bench.dist.tutorials.T06.Proofs.StreamPrefix
open private idle from bench.dist.tutorials.T06.Proofs.WorldRun
open private classifyAccess historyHere twoCounts issued_once from bench.dist.tutorials.T06.Proofs.RaceFree
open private uniqueDst separate from bench.dist.tutorials.T06.Proofs.PhysicalValues
open private balanced runBalance from bench.dist.tutorials.T06.CounterRuns

private abbrev Phase (w : CellWrites) (init : DistState) (cs : Schedule) (s : Config Nat) :=
  Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s

private theorem onlyDelivery {w init cs s} (run : Phase w init cs s) (a : Fin 4)
    {i j : Nat} {x y : Occurrence} {ax ay : Agent} (l : s.history[i]? = some x) (r : s.history[j]? = some y)
    (left : x.event? = some (ax,.complete (transfer a)))
    (right : y.event? = some (ay,.complete (transfer a))) : i = j := by
  have impossible {i j : Nat} {x y : Occurrence} {ax ay : Agent} (lt : i < j) (l : s.history[i]? = some x) (r : s.history[j]? = some y)
      (left : x.event? = some (ax,.complete (transfer a))) (right : y.event? = some (ay,.complete (transfer a))) : False := by
    have lower := twoCounts Occurrence.event? (fun x => decide (x.2 = .complete (transfer a)))
      s.history lt l r left right (by simp) (by simp)
    have balance := runBalance run (transfer a) (by simp [balanced,Launch.initial,Machine.trace])
    have upper := issued_once run a
    change s.trace.countP (fun x => x.2 = .initiate (transfer a)) ≤ 1 at upper
    change 2 ≤ s.trace.countP (fun x => x.2 = .complete (transfer a)) at lower
    unfold balanced at balance
    omega
  rcases lt_trichotomy i j with h | h | h
  · exact (impossible h l r left right).elim
  · exact h
  · exact (impossible h r l right left).elim

private theorem oldConflict {w init cs s} (run : Phase w init cs s)
    {i j : Nat} {x y : Occurrence} {p k k' m m'} (lt : i < j) (l : s.history[i]? = some x) (r : s.history[j]? = some y)
    (ax : x.access p k m) (ay : y.access p k' m') (writes : k.writes = Bool.true ∨ k'.writes = Bool.true) : False := by
  have one := classifyAccess (historyHere run x (List.mem_of_getElem? l)) ax
  have two := classifyAccess (historyHere run y (List.mem_of_getElem? r)) ay
  rcases one with ⟨a,rfl,rfl⟩ | ⟨a,owner,rfl,left⟩
  · rcases two with ⟨_,_,rfl⟩ | ⟨b,_,cross,_⟩
    · cases writes <;> contradiction
    · exact separate a b cross
  · rcases two with ⟨b,cross,_⟩ | ⟨b,actor,equal,right⟩
    · exact separate b a cross.symm
    · have same := uniqueDst equal
      subst b
      exact (Nat.ne_of_lt lt) (onlyDelivery run a l r left right)

private def Silent (o : Occurrence) : Prop := ∀ p k m, ¬o.access p k m

private theorem idleSilent (a : Agent) : Silent (.segment a ∅ ∅) := by
  intro p k m; cases k <;> cases m <;> simp [Occurrence.access]

private theorem regularSilent {tma w} {s f : Config Nat} {a : Agent}
    (other : a ≠ reader) (q : Regular a (s.pc a)) (st : step (launch tma w) s (.agent a) f) :
    ∃ o, f.history = s.history ++ [o] ∧ Silent o := by
  cases st with
  | @segment _ pc seg mem atPC code owner access success =>
    have es : seg = idle a := by simpa [launch,other,WorldBarrier.launch] using code
    exact ⟨_,rfl,es ▸ idleSilent a⟩
  | @fire _ h xs k final vs atPC own grp =>
    rw [atPC] at q
    obtain ⟨_,_,_,_,rfl,data,quiet⟩ := q
    cases grp with
    | cons _ _ _ fire_ rest =>
      cases rest
      cases h with
      | mk emitter event payload =>
        rcases quiet with ⟨r,rfl⟩ | rfl | rfl <;>
          refine ⟨_,rfl,?_⟩ <;> intro p k m <;>
          simp [Occurrence.access,waitFor,waitAll,WorldBarrier.arrive,Event.accesses,Bump.accesses]

private def SuffixShape (cut : Nat) (h : History) : Prop :=
  ∀ j o, cut < j → h[j]? = some o → Silent o ∨ o = .issued reader acquire ∨
    o = .segment reader FinalSchedule.reads FinalSchedule.writes ∧ ∃ i, cut < i ∧ i < j ∧ AcqAt h i

private theorem shapeStep {cut tma w v} {s f : Config Nat} {ch}
    (post : Post tma cut v s) (shape : SuffixShape cut s.history)
    (st : step (launch tma w) s ch f) : SuffixShape cut f.history := by
  have add {o : Occurrence} (hist : f.history = s.history ++ [o])
      (last : Silent o ∨ o = .issued reader acquire ∨
        o = .segment reader FinalSchedule.reads FinalSchedule.writes ∧
          ∃ i, cut < i ∧ i < s.history.length ∧ AcqAt s.history i) : SuffixShape cut f.history := by
    intro j x past found
    rw [hist] at found ⊢
    by_cases old : j < s.history.length
    · rw [List.getElem?_append_left old] at found
      rcases shape j x past found with no | ac | ⟨tile,i,lt,ord,obs⟩
      · exact Or.inl no
      · exact Or.inr (Or.inl ac)
      · exact Or.inr (Or.inr ⟨tile,i,lt,ord,keepIndex obs⟩)
    have bound := (List.getElem?_eq_some_iff.mp found).1
    simp only [List.length_append,List.length_cons,List.length_nil] at bound
    obtain rfl : j = s.history.length := by omega
    simp at found
    subst x
    rcases last with no | ac | ⟨tile,i,lt,ord,obs⟩
    · exact Or.inl no
    · exact Or.inr (Or.inl ac)
    · exact Or.inr (Or.inr ⟨tile,i,lt,ord,keepIndex obs⟩)
  obtain ⟨_,_,nop,_,regular,readerSt⟩ := post
  cases ch with
  | delivery n =>
    cases st with
    | deliver queue _ _ _ _ _ _ => have bad := congrArg List.length queue; simp [nop] at bad
  | agent a =>
    by_cases eq : a = reader
    · subst a
      cases readerSt with
      | finished pc _ _ _ _ _ _ _ =>
        cases st with
        | segment h _ _ _ _ => rw [pc] at h; cases h
        | fire h _ _ => rw [pc] at h; cases h
      | retiring pc =>
        obtain ⟨_,_,rfl⟩ := at_ready pc st
        exact add rfl (Or.inl (idleSilent reader))
      | parked pc =>
        obtain rfl := at_acquire pc st
        exact add rfl (Or.inr (Or.inl rfl))
      | enabled pc i lt obs =>
        obtain ⟨_,_,rfl⟩ := at_ready pc st
        exact add rfl (Or.inr (Or.inr ⟨rfl,i,lt,(List.getElem?_eq_some_iff.mp obs).1,obs⟩))
    · obtain ⟨o,hist,no⟩ := regularSilent eq (regular a eq) st
      exact add hist (Or.inl no)

private theorem releaseAccess {p k m} (access : (Occurrence.issued barrierProxy release).access p k m) :
    p = marker ∧ m = .atomic .gpu .release := by
  change (k,p,m) ∈ [(_,marker,Mode.atomic .gpu .release)] at access
  exact ⟨congrArg (fun t => t.2.1) (List.mem_singleton.mp access),congrArg (fun t => t.2.2) (List.mem_singleton.mp access)⟩

private theorem acquireAccess {p k m} (access : (Occurrence.issued reader acquire).access p k m) :
    p = marker ∧ m = .atomic .gpu .acquire := by
  change (k,p,m) ∈ [(_,marker,Mode.atomic .gpu .acquire)] at access
  exact ⟨congrArg (fun t => t.2.1) (List.mem_singleton.mp access),congrArg (fun t => t.2.2) (List.mem_singleton.mp access)⟩

private theorem tileAccess {p k m}
    (access : (Occurrence.segment reader FinalSchedule.reads FinalSchedule.writes).access p k m) :
    p = pe3Remote ∨ p = pe3Local ∨ p = FinalSchedule.output := by
  cases k <;> cases m <;> simp_all [Occurrence.access,FinalSchedule.reads,FinalSchedule.writes]
  tauto

private theorem earlierNotMarker {w init cs s} {i : Nat} {x : Occurrence} {k m} (phase : Phase w init cs s) (seen : s.history[i]? = some x)
    (ax : Occurrence.access marker x k m) : False := by
  rcases classifyAccess (historyHere phase x (List.mem_of_getElem? seen)) ax with
    ⟨r,apart,_⟩ | ⟨r,_,apart,_⟩ <;> fin_cases r <;> contradiction

private theorem remoteHB {tma w init cs s} {ge : Nat} (phase : Phase w init cs s)
    (ret : s.history[ge]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩))
    {f : Config Nat} {rest : History} (history : f.history = s.history ++ .issued barrierProxy release :: rest)
    {i j : Nat} {a : Agent} {x : Occurrence} (seen : s.history[i]? = some x) (ev : Occurrence.event? x = some (a,.complete (transfer 1)))
    (tile : f.history[j]? = some (.segment reader FinalSchedule.reads FinalSchedule.writes))
    {ac : Nat} (lt : s.history.length < ac) (ord : ac < j) (wait : AcqAt f.history ac)
    (adds : ∀ k o, s.history.length < k → f.history[k]? = some o → o.onlyAddsTo (.word marker)) :
    HB (launch tma w) f.history pe3Remote i j := by
  obtain ⟨d,b,n,hit,edge⟩ := delivery_before_publication phase ret tma history
  have bound := edge.lt
  rw [history,List.getElem?_append_left bound] at hit
  have eq := onlyDelivery phase 1 seen hit ev rfl
  subst d
  have sync : HB (launch tma w) f.history pe3Remote s.history.length ac := by
    apply CountingEdge.hb
    refine ⟨barrierProxy,release.event,reader,.word marker,1,.atomic .gpu .release,.ge,1,.atomic .gpu .acquire,
      lt,?_,rfl,?_,Or.inl rfl,by simp [Counter.IsBarrier],?_,?_⟩
    · simp [history,Occurrence.event?,release]
    · rw [show f.history[ac]? = _ from wait]; rfl
    · intro k o lower _ location; exact adds k o lower location
    · simp [Mode.Pairs,Scope.covers,MemOrder.releases,MemOrder.acquires]; rfl
  exact (edge.trans sync).tail ⟨_,_,wait,tile,ord,Or.inl ⟨_,rfl,rfl⟩⟩

/-- Every reachable prefix of the K12-to-PE3 reader launch is race free.
The source-word hypothesis makes the final scalar action defined. A true
fresh marker prevents the reader from passing the private wait early. -/
theorem stream_drf {tma : Bool} {w : CellWrites} {init : DistState} {v : Word}
    (zero : (init.cell marker).readAs .nat = some 0)
    (value : FinalSchedule.sourceAfterDelivery tma init = some v) :
    DRF (launch tma w) init := by
  intro cs f run race
  obtain ⟨i,j,x,y,p,k,k',m,m',lt,l,r,ax,ay,writes,notAtomic,noHB⟩ := race
  obtain ⟨s,phase,rfl⟩ | ⟨_,s,_,phase,retired,_,suffix⟩ := split_run zero run
  · exact oldConflict phase lt l r ax ay writes
  obtain ⟨ge,returned⟩ := earlier_return phase retired
  let cut := s.history.length
  obtain ⟨more,h⟩ := suffix_history suffix
  have hist : f.history = s.history ++ .issued barrierProxy release :: more := by
    simpa [published,embed,List.append_assoc] using h
  have initShape : SuffixShape cut (published w (embed s)).history := by
    intro j o lt seen
    have bound := (List.getElem?_eq_some_iff.mp seen).1
    simp [published,embed] at bound
    dsimp [cut] at lt
    omega
  have preserve {s' t : Config Nat} {ss} (steps : Run (launch tma w) s' ss t)
      (post : Post tma cut v s') (shape : SuffixShape cut s'.history) :
      Post tma cut v t ∧ SuffixShape cut t.history := by
    induction steps with
    | nil => exact ⟨post,shape⟩
    | cons one _ ih => exact ih (post_step post one) (shapeStep post shape one)
  obtain ⟨⟨rel,adds,_⟩,shape⟩ := preserve suffix (after_publish tma phase returned value) initShape
  have before {n o} (hn : n < cut) (seen : f.history[n]? = some o) : s.history[n]? = some o := by
    rwa [hist,List.getElem?_append_left hn] at seen
  by_cases early : j < cut
  · exact oldConflict phase lt (before (lt.trans early) l) (before early r) ax ay writes
  by_cases old : i < cut
  · have seen := before old l
    by_cases boundary : j = cut
    · subst j
      have ey : y = .issued barrierProxy release := Option.some.inj (r.symm.trans rel)
      subst y
      obtain ⟨rfl,_⟩ := releaseAccess ay
      exact earlierNotMarker phase seen ax
    have later : cut < j := by omega
    rcases shape j y later r with silent | rfl | ⟨rfl,ac,past,ord,wait⟩
    · exact silent _ _ _ ay
    · obtain ⟨rfl,_⟩ := acquireAccess ay
      exact earlierNotMarker phase seen ax
    rcases classifyAccess (historyHere phase x (List.mem_of_getElem? seen)) ax with
      ⟨a,rfl,_⟩ | ⟨a,b,rfl,event⟩
    · rcases tileAccess ay with eq | eq | eq <;> fin_cases a <;> contradiction
    · rcases tileAccess ay with eq | eq | eq
      · have a1 : a = 1 := by fin_cases a <;> first | rfl | contradiction
        subst a
        exact noHB (remoteHB phase returned hist seen event r past ord wait adds)
      · fin_cases a <;> contradiction
      · fin_cases a <;> contradiction
  have later : cut < j := by omega
  by_cases boundary : i = cut
  · subst i
    have ex : x = .issued barrierProxy release := Option.some.inj (l.symm.trans rel)
    subst x
    obtain ⟨rfl,rfl⟩ := releaseAccess ax
    rcases shape j y later r with silent | rfl | ⟨rfl,_⟩
    · exact silent _ _ _ ay
    · obtain ⟨_,rfl⟩ := acquireAccess ay
      exact notAtomic ⟨rfl,rfl⟩
    · rcases tileAccess ay with h | h | h <;> contradiction
  have owned {idx o accessKind mode} (lower : cut < idx) (obs : f.history[idx]? = some o)
      (access : Occurrence.access p o accessKind mode) : o.program? = some reader := by
    rcases shape idx o lower obs with no | rfl | ⟨rfl,_⟩
    · exact (no _ _ _ access).elim
    · rfl
    · rfl
  exact noHB (.single ⟨x,y,l,r,lt,Or.inl ⟨reader,owned (by omega) l ax,owned later r ay⟩⟩)

/-- Signed S4 safety for every prefix, physical output for every completion,
and existence of a race-free completion on the same PE3 reader launch. -/
theorem stream_implements {tma : Bool} {w : CellWrites} {init : DistState} {v : Word}
    (zero : (init.cell marker).readAs .nat = some 0)
    (value : FinalSchedule.sourceAfterDelivery tma init = some v) :
    ImplementsAll (launch tma w) init (fun f => readBF16 (f.mem.cell FinalSchedule.output) = some v) ∧
      Completes (launch tma w) init := by
  have drf := stream_drf (w := w) zero value
  obtain ⟨cs,f,run,done_,_⟩ := complete_reader (w := w) zero value
  exact ⟨⟨⟨stream_sound tma w,drf,fun _ _ pre => stream_no_fault zero value pre⟩,
    fun _ _ steps completed => (all_complete_reads zero value steps completed).1⟩,
    cs,f,run,done_,drf cs f run⟩

#axiomsClean stream_implements
#print_trust_assumptions stream_implements
#axiomsClean stream_drf
#print_trust_assumptions stream_drf
end VeriTile.Bench.T06.ReturnToReader

namespace VeriTile.Bench.T06.SignedOutputs
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T05.BF16 ReturnToReader

/-- Both transcribed local reductions compute the modeled handoff from
the input tensor. Starting at that handoff, the signed S4 judgment
proves PE3's S7 coordinate and a race-free completion of the extended
K12 launch. The exactness conditions are those of the S7 projection. -/
theorem stream_s7_implements (tma : Bool) (x : LocalReduction.Inputs) (value : Fin 4 → Fin 4 → Rat)
    (finite : ∀ s d, (x s d).toRat? = some (value s d)) (inner : LocalExact value)
    (outer : NodeExact value) (init : DistState) (w : CellWrites)
    (fresh : (init.cell marker).readAs .nat = some 0) :
    LocalReduction.runLocal tma x init = some (localTable x) ∧
      let l := launch tma w
      let placed := LocalReduction.handoff init (localTable x)
      ImplementsAll l placed (fun f => observation f 3 = some (reference value 3)) ∧ Completes l placed := by
  have fresh' := (congrArg (fun c => c.readAs .nat) (handoff_marker x init)).trans fresh
  obtain ⟨safe,completion⟩ := stream_implements (w := w) fresh' (source_word tma x init)
  obtain ⟨localResult,_,outs⟩ := stream_signed tma x value finite inner outer init w fresh
  exact ⟨localResult,⟨safe.1,fun cs f run done_ => (outs cs f run done_).1⟩,completion⟩

#axiomsClean stream_s7_implements
#print_trust_assumptions stream_s7_implements
end VeriTile.Bench.T06.SignedOutputs
