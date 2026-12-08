import bench.dist.tutorials.T06.TransferHandoff

namespace VeriTile.Bench.T06.TransferHandoff.CompletionIdentity
open VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T06Put (k12)

private def event (i : Nat) : Emission := ⟨writer,.initiate (k12 1 6 2 i 1),.noValue⟩
private def idle (a : Agent) : Segment := ⟨a,some,fun _ => ∅,fun _ => ∅⟩

/-- The two nonlocal K12 submissions (iterations 0 and 1) of rank 1's
three-node schedule. Other host operations are outside this slice. -/
def launch (w : CellWrites) : Launch Nat where
  program a := ⟨fun _ => idle a, fun i _ => if a = writer ∧ i < 2 then
    .emitGroup (event i) [] (fun _ => i+1) else .finish⟩
  start a := if a = writer then some 0 else none
  symm _ := True
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := w

private def opened (s : Config Nat) (i : Nat) : Config Nat :=
  {s with
    history := s.history ++ [.segment writer ∅ ∅]
    pc := Function.update s.pc writer (some (.waiting (event i) [] (fun _ => i+1)))}
private def token (s : Config Nat) (i : Nat) : Outstanding :=
  ⟨writer,k12 1 6 2 i 1,s.history.length,some ((k12 1 6 2 i 1).src.map s.mem.cell)⟩
private def issued (s : Config Nat) (i : Nat) : Config Nat :=
  {s with
    history := s.history ++ [.issued writer (event i)]
    pending := token s i :: s.pending
    pc := Function.update s.pc writer (some (.ready (i+1)))}

private theorem openStep (w : CellWrites) (s : Config Nat) (i : Nat) (hi : i < 2)
    (pc : s.pc writer = some (.ready i)) :
    step (launch w) s (.agent writer) (opened s i) := by
  have make := @step.segment _ (launch w) s writer i (idle writer) s.mem pc rfl rfl (by simp [idle]) rfl
  simpa [opened,launch,show i ≤ 1 by omega,idle,Next.cursor] using make

private theorem fireStep (w : CellWrites) (s : Config Nat) (i : Nat)
    (pc : s.pc writer = some (.waiting (event i) [] (fun _ => i+1)))
    (free : ∀ p ∈ (k12 1 6 2 i 1).src, ¬ InFlight s.trace p) :
    step (launch w) s (.agent writer) (issued s i) := by
  apply step.fire (h := event i) (t := []) (k := fun _ => i+1)
    (final := (issued s i).toMachine) (values := [none]) pc
  · intro x hx; simp at hx; subst x; exact (by decide : writer.within writer)
  apply FireGroup.cons
  · intro k p m h
    simp [event,k12,Event.accesses] at h
    obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inl rfl⟩
  · intro k p m h; apply free
    simp [event,k12,Event.accesses] at h
    obtain ⟨_,rfl,_⟩ := h; simp [k12]
  · rintro (⟨_,_,_,_,_,_,_,_,_,_,_,impossible,_⟩ | ⟨⟨_,_,impossible⟩,_⟩) <;> cases impossible
  · exact Fire.initiate _ _ (by simp [k12])
  · exact .nil _

private def both (w : CellWrites) (s : DistState) :=
  issued (opened (issued (opened ((launch w).initial s) 0) 0) 1) 1

private theorem bothRun (w : CellWrites) (s : DistState) :
    Run (launch w) ((launch w).initial s) (List.replicate 4 (.agent writer)) (both w s) := by
  apply Run.cons (openStep w _ 0 (by decide) (by simp [Launch.initial,launch]))
  apply Run.cons (fireStep w _ 0 (by simp [opened]) ?_)
  · apply Run.cons (openStep w _ 1 (by decide) (by simp [issued]))
    apply Run.cons (fireStep w _ 1 (by simp [opened]) ?_) (.nil _)
    intro p hp ⟨t,active,mem⟩
    simp [k12] at hp; subst p
    change 0 < t.pending [(writer,(event 0).event)] at active
    by_cases eq : t = k12 1 6 2 0 1
    · subst t; simp [k12] at mem
    · simp [event,Transfer.pending,Ne.symm eq] at active
  · intro p _; simp [opened,Launch.initial,Machine.trace,Occurrence.event?,InFlight,Transfer.pending]

private def firstToken (s : DistState) : Outstanding :=
  ⟨writer,k12 1 6 2 0 1,1,some [s.cell ⟨.global 1,"rs_per_node",1⟩]⟩
private def secondToken (s : DistState) : Outstanding :=
  ⟨writer,k12 1 6 2 1 1,3,some [s.cell ⟨.global 1,"rs_per_node",2⟩]⟩

/-- Delivering just PE 5's transfer would enable a wait for one delivery while
PE 3's older transfer is still outstanding and its payload is unchanged. The
reader has no program in this launch; the final Fire is a predicate on the
reachable machine, not a scheduled reader step. -/
theorem oneCountIsNotCoverage (w : CellWrites) (s : DistState) :
    ∃ f, Run (launch w) ((launch w).initial s) [.agent writer,.agent writer,.agent writer,
      .agent writer,.delivery 3] f ∧ f.pending = [firstToken s] ∧
      f.mem.cell remote = s.cell remote ∧
      f.mem.cell ⟨.global 5,"p2p",0⟩ = s.cell ⟨.global 1,"rs_per_node",2⟩ ∧
      Fire (launch w) f.toMachine ⟨reader,.wait (.delivered writer) .ge 1 (.shmem .acquire),.noValue⟩
        f.mem f.pending none := by
  let start := both w s
  have deliver := @step.deliver _ (launch w) start [] [firstToken s] (secondToken s)
    ⟨.delivered writer,.add,1,.shmem .release⟩ 0 (by rfl') rfl
    (by intro _; rfl) (by
        intro prior hp fenced
        simp at hp; subst prior
        obtain ⟨p,hp,q,hq,r,hr,hs⟩ := fenced.2.2.2
        simp [firstToken,k12] at hp
        simp [secondToken,k12] at hq
        subst p; subst q
        change Space.global 3 = .global r at hr
        change Space.global 5 = .global r at hs
        exact (by decide : Space.global 3 ≠ .global 5) (hr.trans hs.symm))
    (by intro _ h; cases h)
    (by intro k p m h; change (k,p,m) ∈ [(.store,⟨.global 5,"p2p",0⟩,.plain)] at h
        simp at h; obtain ⟨_,rfl,_⟩ := h; exact ⟨trivial,Or.inr rfl⟩)
    (by intro k p m h o ho; simp at ho; subst o
        change (k,p,m) ∈ [(.store,⟨.global 5,"p2p",0⟩,.plain)] at h
        simp at h; obtain ⟨_,rfl,_⟩ := h; simp [firstToken,k12])
  let target : Addr := ⟨.global 5,"p2p",0⟩
  let value := s.cell ⟨.global 1,"rs_per_node",2⟩
  let f : Config Nat := { start with
    mem := w.put s target value
    history := start.history ++ [.delivered writer (k12 1 6 2 1 1) 3]
    pending := [firstToken s] }
  change step (launch w) start (.delivery 3) f at deliver
  refine ⟨f,?_,rfl,w.read_other s target remote value (by decide),w.read_same s target value,?_⟩
  · have append {a b c : Config Nat} {xs ys : Schedule} (x : Run (launch w) a xs b)
        (y : Run (launch w) b ys c) : Run (launch w) a (xs ++ ys) c := by
      induction x with | nil => exact y | cons st _ ih => exact .cons st (ih y)
    exact append (bothRun w s) (.cons deliver (.nil _))
  · exact Fire.wait reader (.delivered writer) .ge 1 (.shmem .acquire) 1 rfl (by decide : 1 ≤ 1)

#axiomsClean oneCountIsNotCoverage
#print_trust_assumptions oneCountIsNotCoverage
end VeriTile.Bench.T06.TransferHandoff.CompletionIdentity
