import VeriTile.Dist.Exec

/-! C1 for two singleton store groups. The general signed statement in
JudgmentSpec also claims that segments commute with an abstract cell writer.
Issue #51 records a reachable counterexample to that separate claim. -/

namespace VeriTile.Dist

open VeriTile.Triton (MemCell)

/-- A store with the actual waiting cursor's continuation. A store returns no value. -/
structure SingletonStore (P : Type) where
  actor : Agent
  addr : Addr
  mode : Mode
  value : MemCell
  cont : List (Option MemCell) → P

namespace SingletonStore

def emission (w : SingletonStore P) : Emission :=
  ⟨w.actor, .access .store w.addr w.mode, .store w.value⟩

def Ready (w : SingletonStore P) (l : Launch P) (s : Config P) : Prop :=
  s.pc w.actor = some (.waiting w.emission [] w.cont) ∧
  AccessibleAt l.symm w.actor w.addr ∧ ¬ InFlight s.trace w.addr

def after (w : SingletonStore P) (l : Launch P) (s : Config P) : Config P :=
  {s with mem := l.cells.put s.mem w.addr w.value, history := s.history ++ [.issued w.actor w.emission],
          pc := Function.update s.pc w.actor (some (.ready (w.cont [none])))}

/-- Public small step, including the accessibility, in-flight and fence guards. -/
theorem fire (w : SingletonStore P) (ok : w.Ready l s) :
    step l s (.agent w.actor) (w.after l s) := by
  refine .fire (l := l) (s := s) (values := [none]) ok.1 ?_ ?_
  · intro x hx
    obtain rfl := List.mem_singleton.mp hx
    change w.actor.within w.actor
    cases w.actor <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  · refine .cons ?_ ?_ ?_ (.store ..) (.nil _)
    · intro k q m h
      simp only [emission, Event.accesses, List.mem_singleton, Prod.mk.injEq] at h
      exact h.2.1 ▸ ok.2.1
    · intro k q m h
      simp only [emission, Event.accesses, List.mem_singleton, Prod.mk.injEq] at h
      exact h.2.1 ▸ ok.2.2
    · simp [PendingFence, emission]

private theorem flight_after (w : SingletonStore P) (l : Launch P) (s : Config P) (p : Addr) :
    InFlight (w.after l s).trace p ↔ InFlight s.trace p := by
  simp [after, Machine.trace, Occurrence.event?, emission, InFlight, Transfer.pending]

private theorem ready_after {x y : SingletonStore P} (ne : x.actor ≠ y.actor) (ok : y.Ready l s) :
    y.Ready l (x.after l s) := by
  exact ⟨by simpa [after,Function.update,Ne.symm ne] using ok.1, ok.2.1,
    fun inflight => ok.2.2 ((flight_after x l s _).mp inflight)⟩

private theorem pairRun {x y : SingletonStore P} (ne : x.actor ≠ y.actor)
    (hx : x.Ready l s) (hy : y.Ready l s) :
    Run l s [.agent x.actor,.agent y.actor] (y.after l (x.after l s)) :=
  .cons (x.fire hx) (.cons (y.fire (ready_after ne hy)) (.nil _))

/-- Physical stores to distinct cells can swap on the real machine. The
continuations see the same results. Histories retain the two different orders. -/
theorem commute {x y : SingletonStore P} (actors : x.actor ≠ y.actor) (cells : x.addr ≠ y.addr)
    (hx : x.Ready l s) (hy : y.Ready l s) :
    ∃ f g, Run l s [.agent x.actor,.agent y.actor] f ∧ Run l s [.agent y.actor,.agent x.actor] g ∧
      f.mem = g.mem ∧ f.pc = g.pc := by
  exact ⟨_,_,pairRun actors hx hy,pairRun actors.symm hy hx,
    l.cells.commute s.mem x.addr y.addr x.value y.value cells,
    Function.update_comm actors _ _ _⟩

/-- A colliding pair with different values exposes the last physical write in
each run. Dropping the distinct-cell hypothesis changes the observed result. -/
theorem collision {x y : SingletonStore P} (actors : x.actor ≠ y.actor) (same : x.addr = y.addr)
    (different : x.value ≠ y.value) (hx : x.Ready l s) (hy : y.Ready l s) :
    ∃ f g, Run l s [.agent x.actor,.agent y.actor] f ∧ Run l s [.agent y.actor,.agent x.actor] g ∧
      f.mem.cell y.addr = y.value ∧ g.mem.cell y.addr = x.value ∧ f.mem ≠ g.mem := by
  have h₁ : (y.after l (x.after l s)).mem.cell y.addr = y.value := l.cells.read_same ..
  have h₂ : (x.after l (y.after l s)).mem.cell y.addr = x.value := by
    rw [← same]; exact l.cells.read_same ..
  refine ⟨_,_,pairRun actors hx hy,pairRun actors.symm hy hx,h₁,h₂,?_⟩
  intro eq
  exact different (h₂.symm.trans ((congrArg (fun m : DistState => m.cell y.addr) eq).symm.trans h₁))

section Examples

private def left : Agent := .cta ⟨0, [0]⟩
private def right : Agent := .cta ⟨0, [1]⟩
private def slot (offset : Nat) : Addr := ⟨.global 0, "word", offset⟩
private def store (u : Agent) (offset n : Nat) : SingletonStore Unit :=
  ⟨u, slot offset, .plain, .of .nat n, fun _ => ()⟩

private def waiting (mem : DistState) (offset : Nat) : Config Unit where
  mem := mem
  pc u := if u = left then some (.waiting (store left 0 7).emission [] (fun _ => ()))
    else if u = right then some (.waiting (store right offset 9).emission [] (fun _ => ())) else none

private theorem exampleReady (l : Launch Unit) (mem : DistState) (offset : Nat) :
    (store left 0 7).Ready l (waiting mem offset) ∧
    (store right offset 9).Ready l (waiting mem offset) := by
  constructor <;> refine ⟨by simp [store,waiting,left,right],⟨trivial,Or.inl rfl⟩,?_⟩ <;>
    simp [waiting,Machine.trace,InFlight,Transfer.pending]

/-- Two physically different addresses, both under the same region name. -/
example (l : Launch Unit) (mem : DistState) :
    ∃ f g, Run l (waiting mem 1) [.agent left,.agent right] f ∧
      Run l (waiting mem 1) [.agent right,.agent left] g ∧ f.mem = g.mem ∧ f.pc = g.pc :=
  commute (x := store left 0 7) (y := store right 1 9) (by decide) (by decide)
    (exampleReady l mem 1).1 (exampleReady l mem 1).2

/-- The same two agents write the same word. The final read is 9 versus 7. -/
example (l : Launch Unit) (mem : DistState) :
    ∃ f g, Run l (waiting mem 0) [.agent left,.agent right] f ∧
      Run l (waiting mem 0) [.agent right,.agent left] g ∧
      f.mem.cell (slot 0) = .of .nat 9 ∧ g.mem.cell (slot 0) = .of .nat 7 ∧ f.mem ≠ g.mem :=
  collision (x := store left 0 7) (y := store right 0 9) (by decide) rfl
    (by
      intro eq
      exact (by decide : (some (7 : Nat) : Option Nat) ≠ some 9)
        (congrArg (fun c : MemCell => c.readAs .nat) eq))
    (exampleReady l mem 0).1 (exampleReady l mem 0).2

end Examples

end SingletonStore
end VeriTile.Dist
