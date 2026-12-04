import bench.dist.tutorials.T06.Proofs.ReturnToReader

namespace VeriTile.Bench.T06.ReturnToReader
open VeriTile.Dist VeriTile.Triton WorldBarrier
open private mapped embed initial bound update_pc next_pc published publish_step from bench.dist.tutorials.T06.Proofs.ReturnToReader
open private events from bench.dist.tutorials.T06.Proofs.WorldRun
open private Position keepPosition fireHistory from bench.dist.tutorials.T06.Proofs.CompletedEvents
open private historyHere from bench.dist.tutorials.T06.Proofs.RaceFree
open private everyPayload from bench.dist.tutorials.T06.Proofs.PhysicalValues
open private appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep

private theorem earlier_return {w : CellWrites} {init : DistState} {cs f}
    (run : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs f)
    (retired : f.pc barrierProxy = none) :
    ∃ i : Nat, f.history[i]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩) := by
  have go {s t : Config Nat} {xs} (r : Run (WorldBarrier.launch Bool.true w) s xs t)
      (h : Position (events Bool.true barrierProxy) barrierProxy (programEvents s.history barrierProxy) (s.pc barrierProxy)) :
      Position (events Bool.true barrierProxy) barrierProxy (programEvents t.history barrierProxy) (t.pc barrierProxy) := by
    induction r with
    | nil => exact h
    | cons one _ ih => exact ih (keepPosition h one)
  have start : (WorldBarrier.launch Bool.true w).start barrierProxy = some 0 := by rfl'
  have pos := go run (by simp [Launch.initial,start,programEvents,Position])
  rw [retired] at pos
  have member : waitAll ∈ programEvents f.history barrierProxy := by
    change programEvents f.history barrierProxy = _ at pos
    rw [pos]; decide
  obtain ⟨o,ho,ev⟩ := List.mem_filterMap.mp member
  cases historyHere run o ho with
  | segment => cases ev
  | delivery => cases ev
  | source src =>
    simp only at ev
    split at ev
    next same =>
      cases same; cases ev
      obtain ⟨i,_,atI⟩ := List.mem_iff_getElem.mp ho
      exact ⟨i,List.getElem?_eq_some_iff.mpr ⟨_,atI⟩⟩
    next => cases ev

private theorem original_group {tma w s a xs final vs}
    (g : FireGroup (launch tma w) a s xs final vs) :
    FireGroup (WorldBarrier.launch Bool.true w) a s xs final vs := by
  induction g with
  | nil => exact .nil _
  | cons access free ordered one _ ih =>
    apply FireGroup.cons (l := WorldBarrier.launch Bool.true w) access free ordered _ ih
    cases one <;> constructor <;> assumption

private theorem old_ready {s : Config Nat} {a pc}
    (here : (embed s).pc a = some (.ready pc)) : s.pc a = some (.ready pc) := by
  cases h : s.pc a with
  | some c => simpa [embed,h,mapped] using here
  | none =>
    change mapped a (s.pc a) = _ at here
    rw [h] at here
    by_cases hr : a = reader
    · simp [mapped,hr] at here
    · by_cases hp : a = barrierProxy <;> simp [mapped,hr,hp,show barrierProxy ≠ reader by decide] at here

private theorem same_waiting_choice {l : Launch P} {s u v : Config P} {a h t k}
    (ready : s.pc a = some (.waiting h t k))
    (one : step l s (.agent a) u) (two : step l s (.agent a) v) : u = v := by
  cases one with
  | segment pc _ _ _ _ => simp [ready] at pc
  | fire pc _ g =>
    rw [ready] at pc; cases pc
    cases two with
    | segment pc _ _ _ _ => simp [ready] at pc
    | fire pc _ g' =>
      rw [ready] at pc; cases pc
      obtain ⟨q,p⟩ := g.deterministic g'; cases q; cases p; rfl

/-- Before its first stream publication, every step of the extended launch
is a step of the original K12 phase with the same history, memory and choice.
An early PE3 reader cannot be the first additional step. -/
private theorem reflect_step {w : CellWrites} {tma : Bool} {init : DistState} {cs s f ch}
    (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (zero : (init.cell marker).readAs .nat = some 0)
    (one : step (launch tma w) (embed s) ch f) :
    (∃ t, step (WorldBarrier.launch Bool.true w) s ch t ∧ f = embed t) ∨
      (ch = .agent barrierProxy ∧ s.pc barrierProxy = none ∧
        f = published w (embed s)) := by
  cases one with
  | @segment a pc seg mem atPC code own access ran =>
    have ready := old_ready atPC
    have br : a = reader → pc ≤ 1 := by rintro rfl; exact bound phase (by rfl') ready
    have bp : a = barrierProxy → pc ≤ 6 := by rintro rfl; exact bound phase (by rfl') ready
    have old : seg = ((WorldBarrier.launch Bool.true w).program a).segment pc := by
      simpa [launch,show ¬(a=reader ∧ pc=2) by rintro ⟨eq,rfl⟩; have := br eq; omega] using code
    refine Or.inl ⟨_,@step.segment _ _ s a pc seg mem ready old own access ran,?_⟩
    exact congrArg (Config.mk _) ((congrArg (Function.update _ a) (next_pc tma w s.mem a pc br bp)).trans (update_pc ..))
  | @deliver pre post o b old os completion cnt ord ds acc free =>
    exact Or.inl ⟨_,step.deliver os completion cnt ord ds acc free,rfl⟩
  | @fire a h xs k m vs atPC own g =>
    cases original : s.pc a with
    | some cur =>
      have eq : cur = .waiting h xs k := by simpa [embed,mapped,original] using atPC
      subst cur
      exact Or.inl ⟨_,step.fire original own (original_group g),congrArg (Config.mk _) (update_pc _ a (some (.ready (k vs))))⟩
    | none =>
      by_cases ar : a = reader
      · subst a
        have cursor : Cursor.waiting acquire [] (fun _ => 2) = .waiting h xs k := by simpa [embed,mapped,original] using atPC
        cases cursor
        cases g with
        | cons _ _ _ fired _ =>
          cases fired with
          | wait _ _ _ _ _ n observed enabled =>
            obtain ⟨frame,_,_⟩ := everyPayload phase
            have same := frame marker (by intro r; fin_cases r <;> decide)
            have count := (congrArg (fun x => x.readAs .nat) same).trans zero
            change (s.mem.cell marker).readAs .nat = some n at observed
            have nz : n = 0 := Option.some.inj (observed.symm.trans count)
            change 1 ≤ n at enabled; omega
      · by_cases ap : a = barrierProxy
        · subst a
          have cursor : Cursor.waiting release [] (fun _ => 7) = .waiting h xs k := by simpa [embed,mapped,original,ar] using atPC
          cases cursor
          have waiting : (embed s).pc barrierProxy = some (.waiting release [] (fun _ => 7)) := by
            simp [embed,mapped,original,show barrierProxy ≠ reader by decide]
          obtain ⟨_,returned⟩ := earlier_return phase original
          obtain ⟨frame,_,_⟩ := everyPayload phase
          have mark := frame marker (by intro q; fin_cases q <;> decide)
          have one := @step.fire _ (launch tma w) (embed s) barrierProxy release [] (fun _ => 7) m vs waiting own g
          have two := publish_step tma w _ waiting ((congrArg (fun x => x.readAs .nat) mark).trans zero)
            ((drained (r := 3) phase returned).2)
          exact Or.inr ⟨rfl,original,same_waiting_choice waiting one two⟩
        · simp [embed,mapped,original,ar,ap] at atPC

#axiomsClean reflect_step
private theorem suffix_history {l : Launch P} {s f : Config P} {cs}
    (run : Run l s cs f) : ∃ more, f.history = s.history ++ more := by
  induction run with
  | nil => exact ⟨[],(List.append_nil _).symm⟩
  | cons one _ ih =>
    obtain ⟨tail,ht⟩ := ih
    cases one with
    | segment => exact ⟨_,ht.trans (List.append_assoc ..)⟩
    | fire _ _ grp => rw [fireHistory grp,List.append_assoc] at ht; exact ⟨_,ht⟩
    | deliver => exact ⟨_,ht.trans (List.append_assoc ..)⟩

/-- Split an execution at its first physical stream publication, retaining
the original K12 phase and the actual residual schedule. -/
def PublishedBefore (tma : Bool) (w : CellWrites) (init : DistState) (cs : Schedule) (f : Config Nat) : Prop :=
  ∃ pre s tail, Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) pre s ∧
    s.pc barrierProxy = none ∧ cs = pre ++ .agent barrierProxy :: tail ∧
    Run (launch tma w) (published w (embed s)) tail f

theorem split_run {w : CellWrites} {tma : Bool} {init : DistState} {cs f}
    (zero : (init.cell marker).readAs .nat = some 0)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) :
    (∃ s, Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s ∧ f = embed s) ∨
    PublishedBefore tma w init cs f := by
  have go {s t : Config Nat} {pre todo}
      (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) pre s)
      (run : Run (launch tma w) (embed s) todo t) :
      (∃ u, Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) (pre ++ todo) u ∧ t = embed u) ∨
      PublishedBefore tma w init (pre ++ todo) t := by
    generalize embedded : embed s = start at run
    induction run generalizing s pre with
    | nil => exact Or.inl ⟨s,by simpa using phase,embedded.symm⟩
    | @cons u m v ch rest one tail ih =>
      subst u
      obtain ⟨prior,old,eq⟩ | ⟨rfl,done_,hist⟩ := reflect_step phase zero one
      · obtain yes | accrued := ih (appendRun phase (.cons old (.nil _))) eq.symm
        · simpa using Or.inl yes
        · exact Or.inr (by simpa using accrued)
      · rw [hist] at tail; exact Or.inr ⟨pre,s,rest,phase,done_,rfl,tail⟩
  rw [initial] at run
  simpa using go (.nil _) run

/-- In every complete extended run and for every issuer, the actual delivery
and the PE3 proxy's matching acquire precede its GE4, which precedes the
publication. This includes schedules that interleave other agents throughout. -/
theorem all_completions_publish {w : CellWrites} {tma : Bool} {init : DistState} {cs f}
    (zero : (init.cell marker).readAs .nat = some 0)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) (done_ : Complete f) :
    ∃ ge pub : Nat, ge < pub ∧ f.history[ge]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitAll,.noValue⟩) ∧
      f.history[pub]? = some (Occurrence.issued barrierProxy release) ∧
      ∀ k : Fin 4, ∃ (j : Nat) (a : Agent) (n g : Nat), j < g ∧ g < ge ∧
        f.history[j]? = some (Occurrence.delivered a (transfer k) n) ∧
        f.history[g]? = some (Occurrence.issued barrierProxy ⟨barrierProxy,waitFor k,.noValue⟩) := by
  obtain ⟨s,_,rfl⟩ | ⟨_,s,_,phase,retired,_,restRun⟩ := split_run zero run
  · have impossible := done_.1 reader
    cases eq : s.pc reader <;> simp [embed,mapped,eq] at impossible
  · obtain ⟨rest,history⟩ := suffix_history restRun
    have hist : f.history = s.history ++ .issued barrierProxy release :: rest := by simpa [published,embed,List.append_assoc] using history
    obtain ⟨ge,returned⟩ := earlier_return phase retired
    have lt := (List.getElem?_eq_some_iff.mp returned).1
    refine ⟨ge,s.history.length,lt,?_,by simp [hist],fun k => ?_⟩
    · rw [hist,List.getElem?_append_left lt]; exact returned
    obtain ⟨j,a,n,g,jg,gg,put,acq,_⟩ := ge4_deliveries phase 3 returned k
    refine ⟨j,a,n,g,jg,gg,?_,?_⟩
    · rw [hist,List.getElem?_append_left (jg.trans (gg.trans lt))]; exact put
    · rw [hist,List.getElem?_append_left (gg.trans lt)]; exact acq

#axiomsClean all_completions_publish

open private idle from bench.dist.tutorials.T06.Proofs.WorldRun

/-- The complete-run quantifier has a witness for either quoted final
kernel whenever its two physical inputs produce a word. The final proxy
retires only after publishing the marker. -/
theorem complete_reader {w : CellWrites} {init : DistState} {tma : Bool} {v}
    (zero : (init.cell marker).readAs .nat = some 0)
    (val : FinalSchedule.sourceAfterDelivery tma init = some v) :
    ∃ cs f, Run (launch tma w) ((launch tma w).initial init) cs f ∧ Complete f ∧
      readBF16 (f.mem.cell FinalSchedule.output) = some v := by
  obtain ⟨choices,s,phase,ended,_⟩ := complete_world w init
  obtain ⟨i,ret⟩ := earlier_return phase (ended.1 barrierProxy)
  obtain ⟨f,ran,_,out,same,proxyPC,readerPC,empty⟩ := continue_cursors tma phase ret
    (ended.1 barrierProxy) (ended.1 reader) zero val
  have last := @step.segment _ (launch tma w) f barrierProxy 7 (idle barrierProxy) f.mem
    proxyPC (by rfl') rfl (by simp [idle]) rfl
  refine ⟨_,_,appendRun ran (.cons last (.nil _)),⟨?_,by simp [empty]⟩,out⟩
  intro a
  change Function.update f.pc barrierProxy (((launch tma w).program barrierProxy).next 7 f.mem).cursor a = none
  by_cases ap : a = barrierProxy
  · subst a
    rw [Function.update_self]; rfl'
  · rw [Function.update_of_ne ap]
    by_cases ar : a = reader
    · simpa [ar] using readerPC
    · exact (same a ap ar).trans (ended.1 _)

#axiomsClean complete_reader

end VeriTile.Bench.T06.ReturnToReader
