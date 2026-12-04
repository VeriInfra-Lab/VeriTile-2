import bench.dist.tutorials.T06.Proofs.FourStream

namespace VeriTile.Bench.T06.FourStream
open VeriTile.Dist VeriTile.Triton WorldBarrier
open private Role roles role mapped embed initial update_pc next_pc issuerRole proxyRole fired fire_at apart from bench.dist.tutorials.T06.Proofs.FourStream
open private bound from bench.dist.tutorials.T06.Proofs.ReturnToReader
open private same_waiting_choice suffix_history from bench.dist.tutorials.T06.Proofs.StreamPrefix
open private events from bench.dist.tutorials.T06.Proofs.WorldRun
open private Position keepPosition from bench.dist.tutorials.T06.Proofs.CompletedEvents
open private historyHere from bench.dist.tutorials.T06.Proofs.RaceFree
open private everyPayload from bench.dist.tutorials.T06.Proofs.PhysicalValues
open private appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep

/-- Post-state of the first physical release, including the selected proxy cursor and issued history. -/
def published (w : CellWrites) (s : Config Nat) (q : Fin 4) : Config Nat :=
  fired s (proxy q) (release q) 7 (w.put s.mem (marker q) (.of .nat 1))

/-- A retired K12 proxy already issued its final GE4 in the base history. -/
theorem retired_return (q : Fin 4) {w : CellWrites} {init : DistState} {cs f}
    (run : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs f)
    (retired : f.pc (proxy q) = none) :
    ∃ i : Nat, f.history[i]? = some (Occurrence.issued (proxy q) ⟨(proxy q),waitAll,.noValue⟩) := by
  have go {s t : Config Nat} {xs} (r : Run (WorldBarrier.launch Bool.true w) s xs t)
      (h : Position (events Bool.true (proxy q)) (proxy q) (programEvents s.history (proxy q)) (s.pc (proxy q))) :
      Position (events Bool.true (proxy q)) (proxy q) (programEvents t.history (proxy q)) (t.pc (proxy q)) := by
    induction r with
    | nil => exact h
    | cons one _ ih => exact ih (keepPosition h one)
  have start : (WorldBarrier.launch Bool.true w).start (proxy q) = some 0 := by fin_cases q <;> rfl'
  have pos := go run (by simp [Launch.initial,start,programEvents,Position])
  rw [retired] at pos
  have member : waitAll ∈ programEvents f.history (proxy q) := by
    change programEvents f.history (proxy q) = _ at pos
    rw [pos]; fin_cases q <;> decide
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
    rcases roles a with ⟨r,rfl⟩ | ⟨r,rfl⟩ | na
    · simp [embed,mapped,h,issuerRole] at here
    · simp [embed,mapped,h,proxyRole] at here
    · simp [embed,mapped,h,na] at here

private theorem mark_eq {w : CellWrites} {init : DistState} {cs s}
    (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (q : Fin 4) : s.mem.cell (marker q) = init.cell (marker q) := by
  obtain ⟨frame,_,_⟩ := everyPayload phase
  exact frame _ (fun r eq => (by decide : ("T06.final.stream" : RegionName) ≠ "p2p") (congrArg Addr.region eq))

private theorem reflect_step {w : CellWrites} {tma : Bool} {init : DistState} {cs s f ch}
    (phase : Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) cs s)
    (zero : ∀ q, (init.cell (marker q)).readAs .nat = some 0)
    (one : step (launch tma w) (embed s) ch f) :
    (∃ t, step (WorldBarrier.launch Bool.true w) s ch t ∧ f = embed t) ∨
      ∃ q : Fin 4, ch = .agent (proxy q) ∧ s.pc (proxy q) = none ∧ f = published w (embed s) q := by
  cases one with
  | @segment a pc seg mem atPC code own access ran =>
    have ready := old_ready atPC
    have br (r : Fin 4) : a = issuer r → pc ≤ 1 := by
      rintro rfl; exact (by simpa [events,issuer,Agent.rankOf] using bound phase (show (WorldBarrier.launch Bool.true _).start (issuer r) = some 0 by fin_cases r <;> rfl') ready)
    have bp (r : Fin 4) : a = proxy r → pc ≤ 6 := by
      rintro rfl; have b := bound phase (show (WorldBarrier.launch Bool.true _).start (proxy r) = some 0 by fin_cases r <;> rfl') ready
      fin_cases r <;> exact b
    have old : seg = ((WorldBarrier.launch Bool.true w).program a).segment pc := by
      rcases roles a with ⟨r,rfl⟩ | ⟨r,rfl⟩ | na
      · simpa [launch,issuerRole,show pc ≠ 2 by have := br r rfl; omega] using code
      · simpa [launch,proxyRole] using code
      · simpa [launch,na] using code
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
      rcases roles a with ⟨q,rfl⟩ | ⟨q,rfl⟩ | na
      · have cursor : Cursor.waiting (acquire q) [] (fun _ => 2) = .waiting h xs k := by
          simpa [embed,mapped,original,issuerRole] using atPC
        cases cursor
        cases g with
        | cons _ _ _ did _ =>
          cases did with
          | wait _ _ _ _ _ n observed enabled =>
            have count := (congrArg (fun x => x.readAs .nat) (mark_eq phase q)).trans (zero q)
            change (s.mem.cell (marker q)).readAs .nat = some n at observed
            have nz : n = 0 := Option.some.inj (observed.symm.trans count)
            change 1 ≤ n at enabled; omega
      · have cursor : Cursor.waiting (release q) [] (fun _ => 7) = .waiting h xs k := by
          simpa [embed,mapped,original,proxyRole] using atPC
        cases cursor
        obtain ⟨_,returned⟩ := retired_return q phase original
        obtain ⟨empty,free⟩ := ReturnToReader.drained phase returned
        have one := @step.fire _ (launch tma w) (embed s) (proxy q) (release q) [] (fun _ => 7) m vs atPC own g
        have zero' := (congrArg (fun x => x.readAs .nat) (mark_eq phase q)).trans (zero q)
        have two : step (launch tma w) (embed s) (.agent (proxy q)) (published w (embed s) q) := by
          apply fire_at (embed s) (proxy q) (release q) 7 atPC (by fin_cases q <;> decide) _ free empty
            (Fire.bump (proxy q) ⟨.word (marker q),.add,1,.atomic .gpu .release⟩ 0 (fun _ => zero'))
          intro k p mode hp
          change (k,p,mode) ∈ [(.update,marker q,.atomic .gpu .release)] at hp
          simp at hp; obtain ⟨_,rfl,_⟩ := hp
          exact ⟨trivial,Or.inl rfl⟩
        exact Or.inr ⟨q,rfl,original,same_waiting_choice atPC one two⟩
      · simp [embed,mapped,original,na] at atPC

/-- A real base prefix, followed by one physical publication and the actual remaining choices. -/
def PublishedBefore (tma : Bool) (w : CellWrites) (init : DistState) (cs : Schedule) (f : Config Nat) : Prop :=
  ∃ (pre : Schedule) (s : Config Nat) (q : Fin 4) (tail : Schedule) (i : Nat),
    Run (WorldBarrier.launch Bool.true w) ((WorldBarrier.launch Bool.true w).initial init) pre s ∧
    s.pc (proxy q) = none ∧ s.history[i]? = some (.issued (proxy q) ⟨proxy q,waitAll,.noValue⟩) ∧
    cs = pre ++ .agent (proxy q) :: tail ∧ Run (launch tma w) (published w (embed s) q) tail f

/-- Every finite extended run either reflects a base run or has a first physical release. -/
theorem split_run {w : CellWrites} {tma : Bool} {init : DistState} {cs f}
    (zero : ∀ q, (init.cell (marker q)).readAs .nat = some 0)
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
      obtain ⟨prior,old,eq⟩ | ⟨q,rfl,done_,hist⟩ := reflect_step phase zero one
      · obtain yes | accrued := ih (appendRun phase (.cons old (.nil _))) eq.symm
        · simpa using Or.inl yes
        · exact Or.inr (by simpa using accrued)
      · rw [hist] at tail
        obtain ⟨i,ret⟩ := retired_return q phase done_
        exact Or.inr ⟨pre,s,q,rest,i,phase,done_,ret,rfl,tail⟩
  rw [initial] at run
  simpa using go (.nil _) run

/-- A completed four-reader launch must contain a first same-rank stream publication.
It retains the exact remaining choices, so the other three ranks may interleave. -/
theorem complete_splits {w : CellWrites} {tma : Bool} {init : DistState} {cs f}
    (zero : ∀ q, (init.cell (marker q)).readAs .nat = some 0)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) (done_ : Complete f) :
    PublishedBefore tma w init cs f := by
  obtain ⟨s,_,rfl⟩ | ready := split_run zero run
  · have impossible := done_.1 (issuer (0 : Fin 4))
    change mapped (issuer (0 : Fin 4)) (s.pc (issuer (0 : Fin 4))) = none at impossible
    cases eq : s.pc (issuer (0 : Fin 4)) with
    | some c => rw [eq] at impossible; cases impossible
    | none =>
      rw [eq] at impossible
      have live : mapped (issuer (0 : Fin 4)) none =
          some (.waiting (acquire 0) [] (fun _ => 2)) := by rfl
      rw [live] at impossible; cases impossible
  · exact ready

/-- Before the first of the four releases, the publishing proxy returned from
its GE4. All four physical deliveries and this proxy's individual acquires occur
at strictly earlier indices. The publishing proxy may be on any rank. -/
theorem first_release_history {w : CellWrites} {tma : Bool} {init : DistState} {cs f}
    (zero : ∀ q, (init.cell (marker q)).readAs .nat = some 0)
    (run : Run (launch tma w) ((launch tma w).initial init) cs f) (done_ : Complete f) :
    ∃ (q : Fin 4) (geIndex publication : Nat), geIndex < publication ∧
      f.history[geIndex]? = some (Occurrence.issued (proxy q) ⟨proxy q,waitAll,.noValue⟩) ∧
      f.history[publication]? = some (Occurrence.issued (proxy q) (release q)) ∧
      ∀ k : Fin 4, ∃ (j : Nat) (a : Agent) (n g : Nat), j < g ∧ g < geIndex ∧
        f.history[j]? = some (Occurrence.delivered a (transfer k) n) ∧
        f.history[g]? = some (Occurrence.issued (proxy q) ⟨proxy q,waitFor k,.noValue⟩) := by
  obtain ⟨_,s,q,_,i,phase,_,returned,_,restRun⟩ := complete_splits zero run done_
  obtain ⟨more,history⟩ := suffix_history restRun
  have hist : f.history = s.history ++ .issued (proxy q) (release q) :: more := by
    simpa [published,fired,embed,List.append_assoc] using history
  have lt := (List.getElem?_eq_some_iff.mp returned).1
  refine ⟨q,i,s.history.length,lt,?_,by simp [hist],fun k => ?_⟩
  · rw [hist,List.getElem?_append_left lt]; exact returned
  obtain ⟨j,a,n,g,jg,gi,put,acq,_⟩ := ge4_deliveries phase q returned k
  refine ⟨j,a,n,g,jg,gi,?_,?_⟩
  · rw [hist,List.getElem?_append_left (jg.trans (gi.trans lt))]; exact put
  · rw [hist,List.getElem?_append_left (gi.trans lt)]; exact acq

#axiomsClean complete_splits
#axiomsClean first_release_history
#axiomsClean split_run
#print_trust_assumptions first_release_history
#print_trust_assumptions split_run
end VeriTile.Bench.T06.FourStream
