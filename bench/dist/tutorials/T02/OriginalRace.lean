import bench.dist.tutorials.T02.Dispatch

namespace VeriTile.Bench.T02.RouteB.Dispatch
open VeriTile.Dist VeriTile.Triton
open private deliverMemory from VeriTile.Dist.Exec

private abbrev PC (n : Nat) := Option (Fin n × Fin n)
private def actor (p : Nat) : Agent := .cta ⟨0,[p]⟩
private def submit (p dst width : Nat) : Emission :=
  ⟨actor p,.initiate (transfer 0 dst width),.noValue⟩
private def waiting (p dst width : Nat) : Cursor (PC n) :=
  .waiting (submit p dst width) [] (fun _ => none)
private def opened (s : Config (PC n)) (p dst width : Nat) : Config (PC n) :=
  {s with history := s.history ++ [.segment (actor p) ∅ ∅],
          pc := Function.update s.pc (actor p) (some (waiting p dst width))}
private def token (s : Config (PC n)) (p dst width : Nat) : Outstanding :=
  ⟨actor p,transfer 0 dst width,s.history.length,some ((chunk 0 0 width).map s.mem.cell)⟩
private def issued (s : Config (PC n)) (p dst width : Nat) : Config (PC n) :=
  {s with history := s.history ++ [.issued (actor p) (submit p dst width)],
          pending := [token s p dst width],
          pc := Function.update s.pc (actor p) (some (.ready none))}

private theorem openStep (w : CellWrites) (s : Config (PC n)) (r p : Fin n)
    (rank : r.val = 0) (dest : (p.val + 1) % n = dst)
    (pc : s.pc (actor p) = some (.ready (some (r,p)))) :
    step (program n width n w (raw n)) s (.agent (actor p)) (opened s p dst width) := by
  have st := @step.segment _ (program n width n w (raw n)) s (actor p) (some (r,p))
    (idle (actor p)) s.mem pc rfl rfl (by simp [idle]) rfl
  have next : ((program n width n w (raw n)).program (actor p)).next (some (r,p)) s.mem =
      .emitGroup (submit p dst width) [] (fun _ => none) := by
    simpa [actor, submit, rank, dest] using (original_next (width := width) w s.mem r p)
  rw [next] at st
  simpa only [opened, idle, Next.cursor, waiting] using st

private theorem issueStep (w : CellWrites) (s : Config (PC n)) (p dst width : Nat)
    (pc : s.pc (actor p) = some (waiting p dst width)) (empty : s.pending = [])
    (balance : balanced s.toMachine) :
    step (program n width n w (raw n)) s (.agent (actor p)) (issued s p dst width) := by
  apply step.fire (h := submit p dst width) (t := []) (k := fun _ => none)
    (final := (issued s p dst width).toMachine) (values := [none]) pc
  · intro x hx; simp at hx; subst x; rfl
  apply FireGroup.cons
  · intro k a m h
    simp [submit, Event.accesses, transfer, chunk] at h
    obtain ⟨_, _, _, rfl, _⟩ := h
    exact ⟨trivial, Or.inl rfl⟩
  · intro _ a _ _ ⟨t, flight, _⟩
    change 0 < s.trace.countP _ - s.trace.countP _ at flight
    rw [balance t] at flight
    omega
  · rintro (⟨o,h,_⟩ | ⟨_,o,h,_⟩) <;> simp [empty] at h
  · exact Fire.initiate _ _ (by simp [transfer,chunk])
  · simpa [issued, token, submit, transfer, empty] using
      (FireGroup.nil (l := program n width n w (raw n)) (program := actor p) (issued s p dst width).toMachine)

private def prefixHistory (last width : Nat) : History :=
  [.segment (actor last) ∅ ∅, .segment (actor 0) ∅ ∅, .issued (actor last) (submit last 0 width),
   .delivered (actor last) (transfer 0 0 width) 2, .issued (actor 0) (submit 0 1 width)]

private theorem prefixRace (l : Launch P) {last : Nat} (hw : 0 < width) :
    DataRace l (prefixHistory last width) := by
  have unordered : ¬ HB l (prefixHistory last width) (payload 0 0) 3 4 := by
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
  · simp [Occurrence.access, Event.accesses, transfer, chunk, payload, hw]
  · simp [Occurrence.access, Event.accesses, submit, transfer, chunk, payload, hw]

private theorem raw_race (w : CellWrites) (mem : DistState) (hn : 2 ≤ n) (hw : 0 < width) :
    let l := program n width n w (raw n)
    ∃ cs f, Run l (l.initial mem) cs f ∧ DataRace l f.history := by
  let l := program n width n w (raw n)
  let r : Fin n := ⟨0, by omega⟩
  let last : Fin n := ⟨n-1, by omega⟩
  have self : (last.val + 1) % n = 0 := by
    rw [show last.val + 1 = n by dsimp [last]; omega, Nat.mod_self]
  have peer : (r.val + 1) % n = 1 := Nat.mod_eq_of_lt (by change 1 < n; omega)
  have pos : 0 < last.val := by dsimp [last]; omega
  have ne : actor 0 ≠ actor last := by simp [actor, pos.ne]
  let s := l.initial mem
  let a := opened s last 0 width
  let b := opened a 0 1 width
  let c := issued b last 0 width
  have sa := openStep (width := width) w s r last rfl self
    (congrArg (Option.map Cursor.ready) (original_start (width := width) w r last))
  have ab := openStep (width := width) w a r r rfl peer (by
    change a.pc (actor 0) = _
    rw [show a.pc (actor 0) = s.pc (actor 0) from Function.update_of_ne ne _ _]
    exact congrArg (Option.map Cursor.ready) (original_start (width := width) w r r))
  have bc := issueStep w b last 0 width (by simp [b,a,opened,ne.symm]) rfl (by intro t; rfl)
  let o := token b last 0 width
  have cd := @step.deliver _ l c [] [] o ⟨.word (flag 0 0),.set,1,.shmem .release⟩ 0
    rfl rfl (by intro h; cases h) (by simp) (by
      intro p h; cases h; simp [o,token,transfer,chunk,payload,flag]) (by
      intro k p m h
      simp [o,token,transfer,Event.accesses,Bump.accesses,chunk] at h
      rcases h with ⟨_,_,_,rfl,_⟩ | ⟨_,rfl,_⟩ <;> exact ⟨trivial,Or.inr rfl⟩)
    (by simp)
  let d : Config (PC n) := {c with
    mem := deliverMemory l.cells c.toMachine o ⟨.word (flag 0 0),.set,1,.shmem .release⟩ 0
    pending := []
    history := c.history ++ [.delivered o.owner o.transfer o.start]}
  have de := issueStep w d 0 1 width (by simp [d,c,b,issued,opened,ne]) rfl (by
    intro t
    by_cases h : transfer 0 0 width = t <;>
      simp [d,c,b,a,s,l,issued,opened,token,o,submit,Machine.trace,Launch.initial,Occurrence.event?,h])
  exact ⟨_,_,.cons sa (.cons ab (.cons bc (.cons cd (.cons de (.nil _))))),prefixRace (last := last.val) l hw⟩

/-- Signed (#1735, owner list 62 item 5, 2026-12-20; FrozenStatements row 445).
A reachable finite prefix of the original dispatch has a data race in the model;
this does not say that every execution races.
At the original host bound, rank zero's last CTA delivers a self-copy.
CTA zero then snapshots the same cell for rank one.
These consecutive accesses to payload cell zero have no happens-before edge. -/
theorem original_race (w : CellWrites) (mem : DistState) {n width : Nat}
    (hn : 2 ≤ n) (hw : 0 < width) :
    ∃ cs f, Run (launch n width n w) ((launch n width n w).initial mem) cs f ∧
      DataRace (launch n width n w) f.history := by
  unfold launch
  rw [show encoding n n = ⟨Fin n × Fin n, raw n⟩ from if_neg (by omega)]
  exact raw_race w mem hn hw

theorem original_not_drf_of_two_le (w : CellWrites) (mem : DistState) {n width : Nat}
    (hn : 2 ≤ n) (hw : 0 < width) : ¬ DRF (launch n width n w) mem := by
  obtain ⟨cs, f, run, race⟩ := original_race w mem hn hw
  exact fun safe => safe cs f run race

#axiomsClean original_race
#print_trust_assumptions original_race
#stmtSurfaceSubset VeriTile.Bench.T02.RouteB.Dispatch.original_race ⊆
  [VeriTile.Bench.T02.RouteB.Dispatch.Encoding, VeriTile.Bench.T02.RouteB.Dispatch.encoding,
   VeriTile.Bench.T02.RouteB.Dispatch.launch, VeriTile.Dist.CellWrites, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DataRace, VeriTile.Dist.DistState,
   VeriTile.Dist.Launch.initial, VeriTile.Dist.Machine.history, VeriTile.Dist.Run,
   VeriTile.Dist.Schedule]
#axiomsClean original_not_drf_of_two_le
#print_trust_assumptions original_not_drf_of_two_le

theorem original_twoRank_race (w : CellWrites) (mem : DistState) :
    ∃ cs f, Run (launch 2 1 2 w) ((launch 2 1 2 w).initial mem) cs f ∧
      DataRace (launch 2 1 2 w) f.history :=
  original_race w mem (by decide) (by decide)

#axiomsClean original_twoRank_race
theorem original_not_drf (w : CellWrites) (mem : DistState) : ¬ DRF (launch 2 1 2 w) mem :=
  original_not_drf_of_two_le w mem (by decide) (by decide)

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
