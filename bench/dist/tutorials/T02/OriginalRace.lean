import bench.dist.tutorials.T02.Dispatch

namespace VeriTile.Bench.T02.RouteB.Dispatch
open VeriTile.Dist VeriTile.Triton
open private deliverMemory from VeriTile.Dist.Exec

private abbrev PC := Option (Fin 2 × Fin 2)
private def actor (p : Fin 2) : Agent := .cta ⟨0,[p.val]⟩
private def packet (p : Fin 2) := transfer 0 ((p.val + 1) % 2) 1
private def submit (p : Fin 2) : Emission := ⟨actor p,.initiate (packet p),.noValue⟩
private def waiting (p : Fin 2) : Cursor PC :=
  .waiting (submit p) [] (fun _ => none)
private def opened (s : Config PC) (p : Fin 2) : Config PC :=
  {s with history := s.history ++ [.segment (actor p) ∅ ∅],
          pc := Function.update s.pc (actor p) (some (waiting p))}
private def token (s : Config PC) (p : Fin 2) : Outstanding :=
  ⟨actor p,packet p,s.history.length,some ((packet p).src.map s.mem.cell)⟩
private def issued (s : Config PC) (p : Fin 2) : Config PC :=
  {s with history := s.history ++ [.issued (actor p) (submit p)], pending := [token s p],
          pc := Function.update s.pc (actor p) (some (.ready none))}

private theorem openStep (w : CellWrites) (s : Config PC) (p : Fin 2)
    (pc : s.pc (actor p) = some (.ready (some (0,p)))) :
    step (launch 2 1 2 w) s (.agent (actor p)) (opened s p) := by
  have st := @step.segment _ (launch 2 1 2 w) s (actor p) (some (0,p)) (idle (actor p)) s.mem pc
    rfl rfl (by simp [idle]) rfl
  have next : ((launch 2 1 2 w).program (actor p)).next (some (0,p)) s.mem =
      .emitGroup (submit p) [] (fun _ => none) := by
    simpa [actor, submit, packet] using (original_next (width := 1) w s.mem (0 : Fin 2) p)
  rw [next] at st
  simpa only [actor, opened, idle, Next.cursor, submit, packet, Fin.val_zero, Nat.zero_add,
    waiting] using st

private theorem issueStep (w : CellWrites) (s : Config PC) (p : Fin 2)
    (pc : s.pc (actor p) = some (waiting p)) (empty : s.pending = []) (balance : balanced s.toMachine) :
    step (launch 2 1 2 w) s (.agent (actor p)) (issued s p) := by
  apply step.fire (h := submit p) (t := []) (k := fun _ => none)
    (final := (issued s p).toMachine) (values := [none]) pc
  · intro x hx; simp at hx; subst x; rfl
  apply FireGroup.cons
  · intro k a m h
    simp [submit, packet, Event.accesses, transfer, chunk] at h
    obtain ⟨_, rfl, _⟩ := h
    exact ⟨trivial, Or.inl rfl⟩
  · intro _ a _ _ ⟨t, flight, _⟩
    change 0 < s.trace.countP _ - s.trace.countP _ at flight
    rw [balance t] at flight
    omega
  · rintro (⟨o,h,_⟩ | ⟨_,o,h,_⟩) <;> simp [empty] at h
  · exact Fire.initiate _ _ (by simp [packet,transfer,chunk])
  · simpa [issued, token, submit, packet, transfer, empty] using
      (FireGroup.nil (l := launch 2 1 2 w) (program := actor p) (issued s p).toMachine)

private def prefixHistory : History :=
  [.segment (actor 1) ∅ ∅, .segment (actor 0) ∅ ∅, .issued (actor 1) (submit 1),
   .delivered (actor 1) (packet 1) 2, .issued (actor 0) (submit 0)]

private theorem prefixRace (l : Launch P) : DataRace l prefixHistory := by
  have unordered : ¬ HB l prefixHistory (payload 0 0) 3 4 := by
    intro hb
    cases hb with
    | tail first last =>
      have := HB.lt first
      have := HB.lt (Relation.TransGen.single last)
      omega
    | single e =>
      obtain ⟨x,y,hx,hy,_,po | round | delivery | sync | count | m6 | quiet⟩ := e
      all_goals simp [prefixHistory] at hx hy; subst x; subst y
      · simp [Occurrence.program?] at po
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := round
        simp [prefixHistory, Occurrence.event?, submit] at dst
      · obtain ⟨_,_,bad,_⟩ := delivery
        simp [Occurrence.event?] at bad
      · obtain ⟨aa,bb,_,_,_,hb,_,_,edge⟩ := sync
        obtain ⟨_,_,_,_,acq,_⟩ := edge
        simp [Occurrence.event?,submit] at hb
        rcases hb with ⟨rfl,rfl⟩
        simp [Event.acquireOf?] at acq
      · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := count
        simp [prefixHistory,Occurrence.event?,submit] at dst
      · obtain ⟨_, edge⟩ := m6.round
        obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,dst,_⟩ := edge
        simp [prefixHistory, Occurrence.event?, submit] at dst
      · obtain ⟨_, _, _, _, dst, acq, -⟩ := quiet.target
        simp [prefixHistory, Occurrence.event?, submit] at dst
        obtain ⟨-, rfl⟩ := dst
        simp [Event.acquireOf?] at acq
  refine ⟨3,4,_,_,payload 0 0,.store,.load,.plain,.plain,by decide,rfl,rfl,?_,?_,
    Or.inl rfl,by simp [Mode.AtomicFor],unordered⟩
  · simp [Occurrence.access, Event.accesses, packet, transfer, chunk]
  · simp [Occurrence.access, Event.accesses, submit, packet, transfer, chunk]

/-- At the original bound the last CTA copies its rank's own row. Its delivery
writes the same cell that the remote-bound CTA snapshots on its next turn. -/
theorem original_twoRank_race (w : CellWrites) (mem : DistState) :
    ∃ cs f, Run (launch 2 1 2 w) ((launch 2 1 2 w).initial mem) cs f ∧
      DataRace (launch 2 1 2 w) f.history := by
  let l := launch 2 1 2 w
  let s := l.initial mem
  let a := opened s 1
  let b := opened a 0
  let c := issued b 1
  have ne : actor 0 ≠ actor 1 := by decide
  have sa := openStep w s 1 (by exact congrArg (Option.map Cursor.ready) (original_start (width := 1) w 0 1))
  have ab := openStep w a 0 (by simp only [a,opened, Function.update_of_ne ne]; exact congrArg (Option.map Cursor.ready) (original_start (width := 1) w 0 0))
  have bc := issueStep w b 1 (by simp [b,a,opened,ne.symm]) rfl (by intro t; rfl)
  let o := token b 1
  have cd := @step.deliver _ l c [] [] o ⟨.word (flag 0 0),.set,1,.shmem .release⟩ 0
    rfl rfl (by intro h; cases h) (by simp) (by
      intro p h; cases h; change flag 0 0 ∉ [payload 0 0]; decide) (by
      intro k p m h
      simp [o, token, packet, transfer, Event.accesses, Bump.accesses, chunk] at h
      rcases h with h | h <;> obtain ⟨rfl,rfl,rfl⟩ := h <;> exact ⟨trivial,Or.inr rfl⟩)
    (by simp)
  let d : Config PC := {c with
    mem := deliverMemory l.cells c.toMachine o ⟨.word (flag 0 0),.set,1,.shmem .release⟩ 0
    pending := []
    history := c.history ++ [.delivered o.owner o.transfer o.start]}
  have de := issueStep w d 0 (by simp [d,c,b,issued,opened,ne]) rfl (by
    intro t
    by_cases h : packet 1 = t <;>
      simp [d,c,b,a,s,l,issued,opened,token,o,submit,Machine.trace,Launch.initial,Occurrence.event?,h])
  exact ⟨_,_,.cons sa (.cons ab (.cons bc (.cons cd (.cons de (.nil _))))),prefixRace l⟩

#axiomsClean original_twoRank_race
theorem original_not_drf (w : CellWrites) (mem : DistState) : ¬ DRF (launch 2 1 2 w) mem := by
  obtain ⟨cs, f, run, race⟩ := original_twoRank_race w mem
  exact fun safe => safe cs f run race

#axiomsClean original_not_drf
end VeriTile.Bench.T02.RouteB.Dispatch

namespace VeriTile.Bench.T02.RouteB.Example
open VeriTile.Dist

/-- The same four inputs at the host's repaired dispatch bound. -/
theorem instD :
    ImplementsAll (Dispatch.launch 2 2 (2 - 1) writer) initial (fun f => Result values f.mem) ∧
    Completes (Dispatch.launch 2 2 (2 - 1) writer) initial :=
  Dispatch.repaired_implementsAll_completes writer initial values initialized

#axiomsClean instD
end VeriTile.Bench.T02.RouteB.Example
