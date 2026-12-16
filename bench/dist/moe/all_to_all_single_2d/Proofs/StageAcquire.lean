import bench.dist.moe.all_to_all_single_2d.Proofs.StagedPrefix

/-! #1472. A sender in the repaired D1 grid consumes its rank's staging
marker before the first put. The original grid selects the continuation
for both single-target and strided senders. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open Staging (book)

variable {p : Params} {sms : Nat} {w : CellWrites} {f : Config PC}

/-- An active sender has a first target even for an empty split. Its staged
entry is the acquire, and the original program has a real continuation. -/
theorem acquire_start (s pid : Fin p.W) (active : pid.val < sms) :
    (prepend p (Grid.launch p sms w)).start (sendAgentOf s pid) = some .copyAcquire ∧
    ∃ pc, (Grid.launch p sms w).start (sendAgentOf s pid) = some pc := by
  have hit : pid ∈ Grid.targets p.W sms pid := by
    simp [Grid.targets, Nat.mod_eq_of_lt active]
  have live : Grid.planned p s sms pid ≠ [] := by
    have mem : Grid.transfer p s pid pid ∈ Grid.planned p s sms pid :=
      List.mem_map_of_mem hit
    intro empty
    rw [empty] at mem
    contradiction
  have start : (Grid.launch p sms w).start (sendAgentOf s pid) =
      Grid.first (Grid.planned p s sms pid) := by
    simp only [Grid.launch, Grid.withRoutes, Grid.start, roleOf_send, Grid.routes]
  obtain ⟨pc, hp⟩ : ∃ pc, (Grid.launch p sms w).start (sendAgentOf s pid) = some pc := by
    rw [start]
    cases he : Grid.planned p s sms pid with
    | nil => exact (live he).elim
    | cons _ ds => cases ds <;> exact ⟨_, rfl⟩
  exact ⟨by simp only [prepend, hp, roleOf_send, Option.map_some], pc, hp⟩

/-- The word read is from the current memory. A fresh zero cannot fire
the acquire even if the history already contains unrelated events. -/
theorem no_acquire_zero {l : Launch PC} {m : DistState} {pending : List Outstanding}
    {v : Option MemCell} (s pid : Fin p.W)
    (zero : (f.mem.cell (book s).word).readAs .nat = some 0) :
    ¬ Fire l f.toMachine ⟨sendAgentOf s pid, (book s).acquire, .noValue⟩ m pending v := by
  intro fire
  cases fire with
  | wait _ _ _ _ _ old read enabled =>
    have eq : old = 0 := Option.some.inj (read.symm.trans zero)
    change 1 ≤ old at enabled
    omega

set_option maxHeartbeats 800000 in
/-- Execute the idle segment and then the singleton acquire. Neither step
runs a put, changes memory or disturbs another program's cursor. -/
theorem stage_acquire (s pid : Fin p.W) (active : pid.val < sms)
    (pc : f.pc (sendAgentOf s pid) = some (.ready .copyAcquire))
    (clear : ∀ q, ¬ InFlight f.trace q)
    (one : (f.mem.cell (book s).word).readAs .nat = some 1) :
    ∃ g, Run (prepend p (Grid.launch p sms w)) f
        [.agent (sendAgentOf s pid), .agent (sendAgentOf s pid)] g ∧
      g.history = f.history ++ [.segment (sendAgentOf s pid) ∅ ∅,
        .issued (sendAgentOf s pid) ⟨sendAgentOf s pid, (book s).acquire, .noValue⟩] ∧
      g.trace = f.trace ++ [(sendAgentOf s pid, (book s).acquire)] ∧
      g.pc (sendAgentOf s pid) =
        ((Grid.launch p sms w).start (sendAgentOf s pid)).map Cursor.ready ∧
      (∀ b, b ≠ sendAgentOf s pid → g.pc b = f.pc b) ∧
      g.mem = f.mem ∧ g.pending = f.pending ∧ (∀ q, ¬ InFlight g.trace q) := by
  let a := sendAgentOf s pid
  let base := Grid.launch p sms w
  let l := prepend p base
  let e : Emission := ⟨a, (book s).acquire, .noValue⟩
  let k := (base.start a).getD .done
  have code : idleSeg a = (l.program a).segment .copyAcquire := by
    simp only [l, base, a, prepend, Grid.launch, Grid.withRoutes, Grid.program, roleOf_send]
    unfold Grid.sender
    split <;> rfl
  let mid : Config PC := { f with
    history := f.history ++ [.segment a ∅ ∅]
    pc := Function.update f.pc a (((l.program a).next .copyAcquire f.mem).cursor) }
  have first : step l f (.agent a) mid :=
    step.segment (mem := f.mem) pc code rfl (fun _ h => by simp [idleSeg] at h) rfl
  have wait : mid.pc a = some (.waiting e [] (fun _ => k)) := by
    simp only [mid, Function.update_self, l, a, prepend, roleOf_send]
    rfl
  have tr : mid.trace = f.trace := by simp [mid, Machine.trace, Occurrence.event?]
  let g : Config PC := { mid with
    history := mid.history ++ [.issued a e]
    pc := Function.update mid.pc a (some (.ready k)) }
  have second : step l mid (.agent a) g := by
    refine step.fire wait (fun x hx => by obtain rfl := List.mem_singleton.mp hx; rfl)
      (.cons ?_ (fun _ q _ _ => by rw [tr]; exact clear q) ?_
        (.wait a (.word (book s).word) .ge 1 (.atomic .gpu .acquire) 1 one le_rfl) (.nil _))
    · intro kind q mode h
      simp [e, book, CurrentStreamOrder.Bookkeeping.acquire, Event.accesses] at h
      obtain ⟨_, rfl, _⟩ := h
      exact ⟨trivial, Or.inl rfl⟩
    · simp [e, PendingFence, CurrentStreamOrder.Bookkeeping.acquire]
  have trace : g.trace = f.trace ++ [(a, (book s).acquire)] := by
    rw [← tr]
    simp [g, e, Machine.trace, Occurrence.event?]
  refine ⟨g, .cons first (.cons second (.nil _)), ?_, trace, ?_, ?_, rfl, rfl, ?_⟩
  · simp [g, mid, a, e]
  · obtain ⟨entry, live⟩ := (acquire_start (w := w) s pid active).2
    simp [g, a, k, base, live]
  · intro b ne
    simp only [g, mid, a, Function.update_of_ne ne]
  · intro q h
    rw [trace] at h
    obtain ⟨t, pending, dst⟩ := h
    apply clear q
    refine ⟨t, ?_, dst⟩
    simpa [Transfer.pending, List.countP_append, CurrentStreamOrder.Bookkeeping.acquire] using pending

#axiomsClean acquire_start
/--
info: Trust assumptions used by acquire_start:
  none
-/
#guard_msgs in
#print_trust_assumptions acquire_start

#axiomsClean no_acquire_zero
/--
info: Trust assumptions used by no_acquire_zero:
  none
-/
#guard_msgs in
#print_trust_assumptions no_acquire_zero

#axiomsClean stage_acquire
/--
info: Trust assumptions used by stage_acquire:
  none
-/
#guard_msgs in
#print_trust_assumptions stage_acquire

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
