import bench.dist.tutorials.T06.Proofs.CompletedEvents

namespace VeriTile.Bench.T06.WorldBarrier
open VeriTile.Dist
open private fields from bench.dist.tutorials.T06.Proofs.BarrierSweep
open private idle from bench.dist.tutorials.T06.Proofs.WorldRun
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private balanced runBalance from bench.dist.tutorials.T06.CounterRuns

private theorem separate (r q : Fin 4) : srcOf r ≠ dstOf q := by
  intro eq
  have := congrArg Addr.region eq
  exact (by decide : ("rs_per_node" : VeriTile.Triton.RegionName) ≠ "p2p") this

private theorem uniqueDst {r q : Fin 4} (eq : dstOf r = dstOf q) : r = q := by
  fin_cases r <;> fin_cases q <;> first | rfl | contradiction

/-- Keep each blocking K12's initiation snapshot, all untouched cells, and
the data for every delivery already present in the trace. -/
private structure Payload (init : DistState) (s : Machine) : Prop where
  framed : ∀ p, (∀ r : Fin 4, p ≠ dstOf r) → s.mem.cell p = init.cell p
  snapshot : ∀ o ∈ s.pending, ∃ r : Fin 4, o.transfer = transfer r ∧
    o.values = some [init.cell (srcOf r)]
  copied : ∀ (r : Fin 4) a, (a,Event.complete (transfer r)) ∈ s.trace →
    s.mem.cell (dstOf r) = init.cell (srcOf r)

private theorem afterDelivery (w : CellWrites) {init : DistState} {s : Machine}
    {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (ok : Payload init s) (queue : s.pending = pre ++ o :: post)
    (bind_ : o.transfer.completion = some b) :
    Payload init ⟨deliverMemory w s o b old, s.history ++ [Occurrence.delivered o.owner o.transfer o.start], pre ++ post⟩ := by
  obtain ⟨r,tr,snap⟩ := ok.snapshot o (by simp [queue])
  have bound := (fields r).2.2.2
  rw [tr,bound] at bind_
  cases bind_
  have mem : deliverMemory w s o ⟨.delivered (issuer r),.add,1,.shmem .release⟩ old =
      w.put s.mem (dstOf r) (init.cell (srcOf r)) := by
    simp [deliverMemory,snap,tr,(fields r).2.1,bumpMem]
  constructor
  · intro p untouched
    change (deliverMemory ..).cell p = _
    rw [mem,w.read_other _ _ _ _ (untouched r)]
    exact ok.framed _ untouched
  · intro other h
    apply ok.snapshot
    rw [queue]; simpa only [List.mem_append,List.mem_cons] using (show other ∈ pre ∨ other = o ∨ other ∈ post from
      (List.mem_append.mp h).imp_right Or.inr)
  · intro q a seen
    change (deliverMemory ..).cell (dstOf q) = _
    rw [mem]
    by_cases eq : r = q
    · subst q; exact w.read_same _ _ _
    · rw [w.read_other _ _ _ _ (fun e => eq (uniqueDst e.symm))]
      apply ok.copied q a
      change (a, Event.complete (transfer q)) ∈
        (s.history ++ [Occurrence.delivered o.owner o.transfer o.start]).filterMap Occurrence.event? at seen
      simp only [List.filterMap_append,List.filterMap_cons,Occurrence.event?,List.filterMap_nil,
        List.mem_append,List.mem_cons,List.not_mem_nil,or_false] at seen
      rcases seen with h | h
      · exact h
      · rw [tr] at h
        have ht : transfer q = transfer r := Event.complete.inj (congrArg Prod.snd h)
        have hd := congrArg Transfer.dst ht
        rw [(fields q).2.1,(fields r).2.1] at hd
        exact (eq (uniqueDst (List.cons.inj hd).1.symm)).elim

private theorem noComplete {init : DistState} {s : Machine} {a : Agent} {x : Emission}
    (ok : Payload init s) (n : ∀ t, x.event ≠ Event.complete t) {os : List Outstanding}
    (pending : ∀ o ∈ os, ∃ r : Fin 4, o.transfer = transfer r ∧ o.values = some [init.cell (srcOf r)]) :
    Payload init ⟨s.mem,s.history ++ [Occurrence.issued a x],os⟩ := by
  refine ⟨ok.framed,pending,?_⟩
  intro r actor seen
  apply ok.copied r actor
  change (actor,Event.complete (transfer r)) ∈ (s.history ++ [Occurrence.issued a x]).filterMap Occurrence.event? at seen
  simp only [List.filterMap_append,List.filterMap_cons,Occurrence.event?,List.filterMap_nil,List.mem_append,
    List.mem_cons,List.not_mem_nil,or_false] at seen
  exact seen.resolve_right (fun h => n _ (congrArg Prod.snd h).symm)

private theorem afterIssue (w : CellWrites) {init : DistState} {s : Machine} {a : Agent} (r : Fin 4)
    {mem os v} (ok : Payload init s)
    (fire_ : Fire (launch Bool.true w) s ⟨a,.initiate (transfer r),.noValue⟩ mem os v) :
    Payload init ⟨mem,s.history ++ [Occurrence.issued a ⟨a,.initiate (transfer r),.noValue⟩],os⟩ := by
  cases fire_
  refine noComplete ok (fun _ => by intro h; cases h) ?_
  intro o ho
  rcases List.mem_cons.mp ho with rfl | prev
  · refine ⟨r,rfl,?_⟩
    simp [(fields r).2.2.1,(fields r).1,ok.framed _ (separate r)]
  · exact ok.snapshot _ prev


private theorem singleFire {w : CellWrites} {init : DistState} {s : Machine} {a : Agent} {e mem os v}
    (ok : Payload init s) (src : SourceEvent a e)
    (fire_ : Fire (launch Bool.true w) s ⟨a,e,.noValue⟩ mem os v) :
    Payload init ⟨mem,s.history ++ [Occurrence.issued a ⟨a,e,.noValue⟩],os⟩ := by
  cases src with
  | initiate r _ => exact afterIssue _ r ok fire_
  | acquire r k _ =>
    cases fire_
    exact noComplete ok (fun _ h => by cases h) ok.snapshot
  | arrive r _ =>
    cases fire_
    exact noComplete ok (fun _ h => by cases h) ok.snapshot
  | leave r _ =>
    cases fire_
    exact noComplete ok (fun _ h => by cases h) ok.snapshot

private theorem payload_step {w : CellWrites} {init : DistState} {s f : Config Nat} {cs ch}
    (prefix_ : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs s)
    (ok : Payload init s.toMachine) (one : step (launch Bool.true w) s ch f) :
    Payload init f.toMachine := by
  cases one with
  | @segment a pc seg mem atPC code own access success =>
    rw [code] at success
    have eq : s.mem = mem := Option.some.inj success
    subst mem
    refine ⟨ok.framed,ok.snapshot,?_⟩
    intro r a seen
    apply ok.copied r a
    simpa [Machine.trace,Occurrence.event?] using seen
  | @fire a x xs k end_ vs atPC owned group =>
    obtain ⟨e,src,rfl,rfl⟩ := waiting_own_event prefix_ atPC
    cases group with
    | cons _ _ _ fire_ rest =>
      cases rest
      exact singleFire ok src fire_
  | deliver queue bind_ _ _ _ _ _ => exact afterDelivery w ok queue bind_

open private appendRun from bench.dist.tutorials.T06.Proofs.BarrierSweep

private theorem everyPayload {w : CellWrites} {init : DistState} {f : Config Nat} {cs}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f) : Payload init f.toMachine := by
  have go {s t : Config Nat} {pre todo} (prefix_ : Run (launch Bool.true w) ((launch Bool.true w).initial init) pre s)
      (rest : Run (launch Bool.true w) s todo t) (ok : Payload init s.toMachine) : Payload init t.toMachine := by
    induction rest generalizing pre with
    | nil => exact ok
    | cons one _ ih => exact ih (appendRun prefix_ (.cons one (.nil _))) (payload_step prefix_ ok one)
  exact go (.nil _) run ⟨fun _ _ => rfl,by simp [Launch.initial],by simp [Launch.initial,Machine.trace]⟩

private theorem issued_trace {h : History} {a : Agent} {e : Event}
    (hmem : e ∈ programEvents h a) : ∃ b, (b,e) ∈ h.filterMap Occurrence.event? := by
  obtain ⟨o,mem,eq⟩ := List.mem_filterMap.mp hmem
  cases o with
  | segment => simp at eq
  | delivered => simp at eq
  | issued b x =>
    by_cases same : b = a <;> simp [same] at eq
    exact ⟨x.actor,List.mem_filterMap.mpr ⟨_,mem,by simp [Occurrence.event?,eq]⟩⟩

/-- Every completed scheduling of this four-PE, one-coordinate K12/GE4
phase has exactly the same cell observations. Each cross-rank destination
contains the physical source value at initiation, and every other cell is
preserved. Arbitrary input memory and physical writer port are admitted. -/
theorem all_completed_values {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch Bool.true w) ((launch Bool.true w).initial init) cs f)
    (done_ : Complete f) :
    (∀ r : Fin 4, f.mem.cell (dstOf r) = init.cell (srcOf r)) ∧
      (∀ p, (∀ r : Fin 4, p ≠ dstOf r) → f.mem.cell p = init.cell p) := by
  have ok := everyPayload run
  refine ⟨?_,ok.framed⟩
  intro r
  obtain ⟨a,issued_⟩ := issued_trace (a := issuer r) (e := .initiate (transfer r))
    (by rw [(all_completed_plans w init run done_ r).1]; simp)
  have pos : 0 < f.trace.countP (fun x => x.2 = .initiate (transfer r)) :=
    List.countP_pos_iff.mpr ⟨(a,.initiate (transfer r)),issued_,by simp⟩
  have empty : f.pending = [] := by
    cases eq : f.pending with
    | nil => rfl
    | cons o os =>
      have mem : o ∈ f.pending := by simp [eq]
      obtain ⟨q,tr,_⟩ := ok.snapshot o mem
      have none := done_.2 o mem
      rw [tr,(fields q).2.2.2] at none
      contradiction
  have bal := runBalance run (transfer r) (by simp [balanced,Launch.initial,Machine.trace])
  unfold balanced at bal
  simp only [empty,List.countP_nil,Nat.add_zero] at bal
  rw [bal] at pos
  obtain ⟨⟨actor,event⟩,seen,h⟩ := List.countP_pos_iff.mp pos
  simp only [decide_eq_true_eq] at h
  subst event
  exact ok.copied r actor seen

#axiomsClean all_completed_values
#print_trust_assumptions all_completed_values
end VeriTile.Bench.T06.WorldBarrier
