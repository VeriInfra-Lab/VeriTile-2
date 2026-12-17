import bench.dist.moe.all_to_all_single_2d.Proofs.StagedPrefix

/-! #1472. In the prepended grid, the D1:177 copy and the local
stream marker are two scheduler choices. Only the copy contributes
segment accesses. Only the release changes the trace. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (copyAgent)
open Staging (book)

/-- From a ready staging CTA, run its segment and release the actual
marker. Its next PC is the original receive-copy entry. The memory
equation records both writes, even for a nonzero initial marker. -/
theorem stage_release {p : Params} {sms : Nat} {w : CellWrites} {f : Config PC} {old : Nat}
    (r : Fin p.W) (atPC : f.pc (copyAgent r) = some (.ready .done))
    (clear : ∀ q, ¬ InFlight f.trace q)
    (read : (f.mem.cell (book r).word).readAs .nat = some old) :
    ∃ g, Run (prepend p (Grid.launch p sms w)) f [.agent (copyAgent r), .agent (copyAgent r)] g ∧
      g.history = f.history ++
        [.segment (copyAgent r) (p.stageSendReads r "input_tensor") (p.stageSendWrites r),
         .issued (copyAgent r) ⟨copyAgent r, (book r).release, .noValue⟩] ∧
      g.pending = f.pending ∧
      g.mem = w.put (p.stageSendState r "input_tensor" f.mem) (book r).word (.of .nat (old + 1)) ∧
      g.pc (copyAgent r) = some (.ready .copyAcquire) ∧
      (∀ a, a ≠ copyAgent r → g.pc a = f.pc a) ∧
      g.trace = f.trace ++ [(copyAgent r, (book r).release)] ∧
      (∀ q, ¬ InFlight g.trace q) := by
  let l := prepend p (Grid.launch p sms w)
  let a := copyAgent r
  let x : Emission := ⟨a, (book r).release, .noValue⟩
  let mid : Config PC :=
    { f with
      mem := p.stageSendState r "input_tensor" f.mem
      history := f.history ++ [.segment a (p.stageSendReads r "input_tensor") (p.stageSendWrites r)]
      pc := Function.update f.pc a (some (.waiting x [] (fun _ => .copyAcquire))) }
  have role : roleOf p.W a = some (.copy r) := roleOf_copy r
  have code : p.stageSendSeg r "input_tensor" = (l.program a).segment .done := by
    simp only [l, prepend, role]
  have next : ((l.program a).next .done f.mem).cursor =
      some (.waiting x [] (fun _ => .copyAcquire)) := by
    simp only [l, prepend, role]
    rfl
  have access : ∀ q ∈ p.stageSendReads r "input_tensor" ∪ p.stageSendWrites r,
      AccessibleAt l.symm a q ∧ ¬ InFlight f.trace q := by
    intro q h
    refine ⟨?_, clear q⟩
    rcases h with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
  have first : step l f (.agent a) mid := by
    have st := step.segment (s := f) (l := l) (a := a) (mem := p.stageSendState r "input_tensor" f.mem)
      atPC code rfl access rfl
    rw [next] at st
    exact st
  have waiting : mid.pc a = some (.waiting x [] (fun _ => .copyAcquire)) := by simp [mid]
  have tr : mid.trace = f.trace := by simp [mid, Machine.trace, Occurrence.event?]
  have count : mid.count? l.initialCount (.word (book r).word) = some old := by
    change ((p.stageSendState r "input_tensor" f.mem).cell (book r).word).readAs .nat = _
    rw [p.stageSendState_cell_frame]
    · exact read
    · simp [Params.stageSendWrites, sendAddr, book]
  have own : ∀ y ∈ [x], y.actor.within a := by
    intro y hy
    obtain rfl := List.mem_singleton.mp hy
    rfl
  have acc : x.event.AccessibleBy l.symm x.actor := by
    intro k q m h
    simp [x, CurrentStreamOrder.Bookkeeping.release, Event.accesses, Bump.accesses] at h
    obtain ⟨_, rfl, _⟩ := h
    exact ⟨trivial, Or.inl rfl⟩
  have free : ∀ k q m, (k,q,m) ∈ x.event.accesses → ¬ InFlight mid.trace q := by
    intro _ q _ _
    rw [tr]
    exact clear q
  have ordered : ¬ PendingFence mid.toMachine x := by
    simp [PendingFence, x, CurrentStreamOrder.Bookkeeping.release]
  let endState : Machine :=
    { mem := w.put mid.mem (book r).word (.of .nat (old + 1))
      history := mid.history ++ [.issued a x]
      pending := mid.pending }
  have events : FireGroup l a mid.toMachine [x] endState [some (.of .nat old)] :=
    .cons acc free ordered
      (.bump a ⟨.word (book r).word, .add, 1, .atomic .gpu .release⟩ old (fun _ => count)) (.nil _)
  have last := step.fire (s := mid) (l := l) waiting own events
  have trace : endState.trace = f.trace ++ [(a, (book r).release)] := by
    simp [endState, Machine.trace, Occurrence.event?, mid, x]
  refine ⟨_, .cons first (.cons last (.nil _)), ?_, rfl, rfl, ?_, ?_, trace, ?_⟩
  · simp [endState, mid, x, a]
  · exact Function.update_self _ _ _
  · intro y ne
    change Function.update mid.pc a (some (.ready .copyAcquire)) y = _
    rw [Function.update_of_ne ne]
    exact Function.update_of_ne ne _ _
  · intro q
    rw [trace]
    simpa [InFlight, Transfer.pending, CurrentStreamOrder.Bookkeeping.release] using clear q

#axiomsClean stage_release
/--
info: Trust assumptions used by stage_release:
  none
-/
#guard_msgs in
#print_trust_assumptions stage_release

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
