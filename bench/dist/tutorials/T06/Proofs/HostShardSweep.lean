import bench.dist.tutorials.T06.Proofs.HostShardStream

/-! Unsigned #2071. A single local sweep consists of one memory segment per
participating thread. The caller supplies the partition of physical cells. -/
namespace VeriTile.Bench.T06.HostShard.Stream.Sweep
open VeriTile.Dist VeriTile.Triton
noncomputable section
open Classical

structure Job where
  lanes : List Agent
  reads : Agent → Set Addr
  writes : Agent → Set Addr
  eval : Agent → DistState → DistState
  cells : CellWrites

def Job.launch (j : Job) : Launch Unit where
  program a := ⟨fun _ => part a (j.reads a) (j.writes a) (j.eval a), fun _ _ => .finish⟩
  start a := if a ∈ j.lanes then some () else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := j.cells

structure Independent (j : Job) : Prop where
  access : ∀ a ∈ j.lanes, ∀ p ∈ j.reads a ∪ j.writes a, AccessibleAt j.launch.symm a p
  inputs : ∀ a ∈ j.lanes, ∀ b ∈ j.lanes, ∀ p ∈ j.reads a, p ∉ j.writes b
  unique : ∀ a ∈ j.lanes, ∀ b ∈ j.lanes, ∀ p ∈ j.writes a, p ∈ j.writes b → a = b
  depends : ∀ a ∈ j.lanes, ∀ s t, DistState.AgreesOn (j.reads a) s t →
    DistState.AgreesOn (j.writes a) (j.eval a s) (j.eval a t)

def Job.result (j : Job) (m : DistState) (p : Addr) : MemCell :=
  if h : ∃ a ∈ j.lanes, p ∈ j.writes a then (j.eval h.choose m).cell p else m.cell p

def Refines (j : Job) (m target : DistState) : Prop :=
  DRF j.launch m ∧
  (∃ cs f, Run j.launch (j.launch.initial m) cs f ∧ Complete f) ∧
  (∀ cs f, Run j.launch (j.launch.initial m) cs f →
    (∀ p, (∀ a ∈ j.lanes, p ∉ j.writes a) → f.mem.cell p = m.cell p) ∧
    (Complete f → f.mem = target))

/-- An active lane retires as soon as it has executed its only segment.
All reads still see the launch input. A retired lane's writes have reached
their final values even when other lanes have not executed. -/
private structure Inv (j : Job) (m : DistState) (s : Config Unit) : Prop where
  pc : ∀ a, s.pc a = none ∨ a ∈ j.lanes ∧ s.pc a = some (.ready ())
  empty : s.pending = []
  log : ∀ o ∈ s.history, ∃ a ∈ j.lanes, o = .segment a (j.reads a) (j.writes a)
  ranks : s.mem.numRanks = m.numRanks
  ctx : s.mem.context = m.context
  frame : ∀ p, (∀ a ∈ j.lanes, p ∉ j.writes a) → s.mem.cell p = m.cell p
  wrote : ∀ a ∈ j.lanes, s.pc a = none →
    DistState.AgreesOn (j.writes a) s.mem (j.eval a m)

private theorem startInv (j : Job) (m : DistState) : Inv j m (j.launch.initial m) := by
  refine ⟨?_,rfl,by simp [Launch.initial],rfl,rfl,fun _ _ => rfl,?_⟩
  · intro a
    by_cases ha : a ∈ j.lanes <;> simp [Launch.initial,Job.launch,ha]
  · intro a ha retired
    simp [Launch.initial,Job.launch,ha] at retired

private def retire (j : Job) (s : Config Unit) (a : Agent) : Config Unit :=
  { s with
    mem := { s.mem with
      cell := fun p => if p ∈ (j.writes a) then (j.eval a s.mem).cell p else s.mem.cell p }
    history := s.history ++ [.segment a (j.reads a) (j.writes a)]
    pc := Function.update s.pc a none }

private theorem keepInv {j : Job} (hj : Independent j) {m s t c}
    (inv : Inv j m s) (st : step j.launch s c t) : Inv j m t := by
  cases st with
  | @fire a _ _ _ _ _ here =>
    rcases inv.pc a with off | ⟨_,on⟩
    · rw [off] at here; cases here
    · rw [on] at here; cases here
  | deliver out => simp [inv.empty] at out
  | @segment a pc seg mem here code _ _ success =>
    have ha : a ∈ j.lanes := by
      rcases inv.pc a with off | ⟨live,_⟩
      · rw [off] at here; cases here
      · exact live
    subst seg
    change some (retire j s a).mem = some mem at success
    cases success
    change Inv j m (retire j s a)
    refine ⟨?_,inv.empty,?_,inv.ranks,inv.ctx,?_,?_⟩
    · intro b
      by_cases eq : b = a
      · left; simp [retire,eq]
      · simpa only [retire,Function.update_of_ne eq] using inv.pc b
    · intro o seen
      rcases List.mem_append.mp seen with prev | last
      · exact inv.log o prev
      · exact ⟨a,ha,List.mem_singleton.mp last⟩
    · intro p off
      simpa only [retire,if_neg (off a ha)] using inv.frame p off
    · intro b hb retired p hp
      by_cases eq : b = a
      · subst b
        have agree : DistState.AgreesOn (j.reads a) s.mem m :=
          fun q hq => inv.frame q (fun d hd => hj.inputs a ha d hd q hq)
        simpa only [retire,if_pos hp] using hj.depends a ha s.mem m agree p hp
      · have keep : p ∉ j.writes a := fun clash => eq (hj.unique b hb a ha p hp clash)
        simp only [retire,Function.update_of_ne eq] at retired
        simpa only [retire,if_neg keep] using inv.wrote b hb retired p hp

private theorem independent_history {j : Job} (hj : Independent j) {m f}
    (inv : Inv j m f) : ¬ DataRace j.launch f.history := by
  rintro ⟨i,k,x,y,p,u,v,r,t,lt,hx,hy,ax,ay,wr,_,unordered⟩
  obtain ⟨a,ha,rfl⟩ := inv.log x (List.mem_of_getElem? hx)
  obtain ⟨b,hb,rfl⟩ := inv.log y (List.mem_of_getElem? hy)
  have access {d : Agent} {kind mode}
      (acc : Occurrence.access p (.segment d (j.reads d) (j.writes d)) kind mode) :
      (kind = .load ∧ p ∈ j.reads d) ∨ (kind = .store ∧ p ∈ j.writes d) := by
    cases kind <;> cases mode <;> simp [Occurrence.access] at acc ⊢ <;> exact acc
  rcases access ax with ⟨rfl,ra⟩ | ⟨rfl,wa⟩ <;>
    rcases access ay with ⟨rfl,rb⟩ | ⟨rfl,wb⟩
  · simp [AccessKind.writes] at wr
  · exact hj.inputs a ha b hb p ra wb
  · exact hj.inputs b hb a ha p rb wa
  · have eq := hj.unique a ha b hb p wa wb
    subst b
    exact unordered (.single ⟨_,_,hx,hy,lt,.inl ⟨a,rfl,rfl⟩⟩)

/-- Walk a finite cover of the remaining lanes. Duplicates are harmless
since a completed lane has no next instruction. -/
private theorem finishSweep {j : Job} (hj : Independent j) {m s}
    (inv : Inv j m s) (todo : List Agent) (cover : ∀ a, s.pc a ≠ none → a ∈ todo) :
    ∃ cs f, Run j.launch s cs f ∧ Complete f := by
  induction todo generalizing s with
  | nil =>
    refine ⟨[],s,.nil _,fun a => ?_,by simp [inv.empty]⟩
    by_contra live
    cases cover a live
  | cons a rest ih =>
    have tail {b} (ne : b ≠ a) (live : s.pc b ≠ none) : b ∈ rest :=
      (List.mem_cons.mp (cover b live)).resolve_left ne
    rcases inv.pc a with off | ⟨ha,ready⟩
    · exact ih inv (fun b live => tail (by rintro rfl; exact live off) live)
    · have tr : s.trace = [] := by
        apply List.eq_nil_iff_forall_not_mem.mpr
        intro x hit
        obtain ⟨o,seen,ev⟩ := List.mem_filterMap.mp hit
        obtain ⟨b,_,rfl⟩ := inv.log o seen
        cases ev
      have st : step j.launch s (.agent a) (retire j s a) := by
        refine step.segment (seg := part a (j.reads a) (j.writes a) (j.eval a))
          (mem := (retire j s a).mem) ready rfl rfl ?_ rfl
        intro p hit
        exact ⟨hj.access a ha p hit,by simp [tr,InFlight,Transfer.pending]⟩
      have left : ∀ b, (retire j s a).pc b ≠ none → b ∈ rest := by
        intro b live
        by_cases eq : b = a
        · simp [retire,eq] at live
        · exact tail eq (by simpa only [retire,Function.update_of_ne eq] using live)
      obtain ⟨cs,f,run,done⟩ := ih (keepInv hj inv st) left
      exact ⟨_,f,.cons st run,done⟩

/-- Every run of an independent sweep is race-free and frames all cells
outside the lane writes. A completion exists, and every completion has
the same memory, including the input's rank count and agent contexts. -/
theorem Independent.refines {j : Job} (hj : Independent j) (m : DistState) :
    Refines j m {m with cell := j.result m} := by
  have stable {s t cs} (run : Run j.launch s cs t) (inv : Inv j m s) : Inv j m t := by
    induction run with
    | nil => exact inv
    | cons st _ ih => exact ih (keepInv hj inv st)
  have init := startInv j m
  refine ⟨fun _ _ run => independent_history hj (stable run init),
    finishSweep hj init j.lanes (fun a live => ((init.pc a).resolve_left live).1),?_⟩
  intro cs f run
  have inv := stable run init
  refine ⟨inv.frame,fun done => ?_⟩
  have cells : f.mem.cell = j.result m := by
    funext p
    unfold Job.result
    split
    · rename_i hit
      exact inv.wrote hit.choose hit.choose_spec.1 (done.1 _) p hit.choose_spec.2
    · rename_i off
      exact inv.frame p (fun a ha hp => off ⟨a,ha,hp⟩)
  have eq : ∀ s t : DistState, s.numRanks = t.numRanks → s.cell = t.cell →
      s.context = t.context → s = t := by
    rintro ⟨_,_,_⟩ ⟨_,_,_⟩ rfl rfl rfl
    rfl
  exact eq _ _ inv.ranks cells inv.ctx

#axiomsClean startInv
/--
info: Trust assumptions used by startInv:
  none
-/
#guard_msgs in
#print_trust_assumptions startInv

#axiomsClean keepInv
/--
info: Trust assumptions used by keepInv:
  none
-/
#guard_msgs in
#print_trust_assumptions keepInv

#axiomsClean independent_history
/--
info: Trust assumptions used by independent_history:
  none
-/
#guard_msgs in
#print_trust_assumptions independent_history

#axiomsClean finishSweep
/--
info: Trust assumptions used by finishSweep:
  none
-/
#guard_msgs in
#print_trust_assumptions finishSweep

#axiomsClean Independent.refines
/--
info: Trust assumptions used by Independent.refines:
  none
-/
#guard_msgs in
#print_trust_assumptions Independent.refines

end
end VeriTile.Bench.T06.HostShard.Stream.Sweep
