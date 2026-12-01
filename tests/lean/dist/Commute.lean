import VeriTile.Dist.Commute
import VeriTile.Staging.Dist.JudgmentSpec

/-! C1 singleton-store regressions on the real step relation, from any
configuration where both stores are ready. The constructed waiting cursors
do not require a prefix from the launch's initial configuration. -/

namespace VeriTile.Tests.Commute
open VeriTile.Dist
open VeriTile.Triton (MemCell)

/-- The signed reservation must contain the cell of every ready singleton store. -/
theorem reserved_store_mem {w : SingletonStore P} {l : Launch P} {s : Config P} {r : Resources}
    (ready : w.Ready l s) (reserved : Reserves l s (.agent w.actor) r) : w.addr ∈ r.writes := by
  simp only [Reserves, ready.1] at reserved
  have entry := reserved.2 w.emission (by simp)
  exact (entry.2.1 .store w.addr w.mode (by simp [SingletonStore.emission,Event.accesses])).2 rfl

/-- Any two reservations that cover this shared write fail signed independence. -/
theorem shared_store_not_independent {x y : SingletonStore P} {l : Launch P} {s : Config P}
    {r₁ r₂ : Resources} (hx : x.Ready l s) (hy : y.Ready l s)
    (rx : Reserves l s (.agent x.actor) r₁) (ry : Reserves l s (.agent y.actor) r₂)
    (same : x.addr = y.addr) : ¬ Independent r₁ r₂ := by
  intro apart
  exact Set.disjoint_left.mp apart.2.1 (reserved_store_mem hx rx)
    (Or.inr (same ▸ reserved_store_mem hy ry))

private def word : Addr := ⟨.global 0, "word", 0⟩
private def store (pid value : Nat) : SingletonStore Unit :=
  ⟨.cta ⟨0, [pid]⟩, word, .plain, .of .nat value, fun _ => ()⟩
private def x := store 0 7
private def y := store 1 9

private def waiting (mem : DistState) : Config Unit where
  mem := mem
  pc a := if a = x.actor then some (.waiting x.emission [] x.cont)
    else if a = y.actor then some (.waiting y.emission [] y.cont) else none

private theorem both_ready (l : Launch Unit) (mem : DistState) :
    x.Ready l (waiting mem) ∧ y.Ready l (waiting mem) := by
  constructor <;> refine ⟨by simp [waiting,x,y,store], ⟨trivial, Or.inl rfl⟩, ?_⟩ <;>
    simp [waiting,Machine.trace,InFlight,Transfer.pending]

private def resources (w : SingletonStore Unit) : Resources :=
  ⟨{w.actor}, ∅, {w.addr}, ∅, ∅⟩

private theorem reserved {w : SingletonStore Unit} (ready : w.Ready l s) :
    Reserves l s (.agent w.actor) (resources w) := by
  simp only [Reserves, ready.1]
  refine ⟨rfl, ?_⟩
  intro e he
  obtain rfl := List.mem_singleton.mp he
  simp [SingletonStore.emission,resources,Event.accesses,Event.bump?,AccessKind.reads,AccessKind.writes]
  rintro _ _ _ rfl rfl rfl
  exact ⟨rfl, fun _ => rfl⟩

/-- The two concrete stores have reservations. None of the valid pairs
of reservations can make these writes independent. -/
theorem colliding_reservations (l : Launch Unit) (mem : DistState) :
    Reserves l (waiting mem) (.agent x.actor) (resources x) ∧
    Reserves l (waiting mem) (.agent y.actor) (resources y) ∧
    ∀ rx ry, Reserves l (waiting mem) (.agent x.actor) rx →
      Reserves l (waiting mem) (.agent y.actor) ry → ¬ Independent rx ry := by
  obtain ⟨hx, hy⟩ := both_ready l mem
  exact ⟨reserved hx, reserved hy, fun _ _ rx ry => shared_store_not_independent hx hy rx ry rfl⟩

private theorem uniqueStep {l : Launch P} {s t u : Config P}
    (m : step l s (.agent who) t) (q : step l s (.agent who) u) : t = u := by
  cases m with
  | @segment _ pc g v atPC defn own acc succ =>
    cases q with
    | @segment _ pc' g' v' atPC' defn' own' acc' succ' =>
      have eq := Option.some.inj (atPC.symm.trans atPC'); cases eq
      subst g g'
      have eq := Option.some.inj (succ.symm.trans succ'); cases eq; rfl
    | fire atPC' => rw [atPC] at atPC'; cases atPC'
  | @fire _ h es k f vs atPC own fire =>
    cases q with
    | segment atPC' => rw [atPC] at atPC'; cases atPC'
    | @fire _ h' es' k' f' vs' atPC' own' fire' =>
      have eq := Option.some.inj (atPC.symm.trans atPC'); cases eq
      obtain ⟨rfl,rfl⟩ := fire.deterministic fire'; rfl

private theorem same_final {l : Launch P} {s f g : Config P} {a b : Agent}
    (r : Run l s [.agent a,.agent b] f) (t : Run l s [.agent a,.agent b] g) : f = g := by
  cases r with
  | cons first rest =>
    cases t with
    | cons alt more =>
      obtain rfl := uniqueStep first alt
      cases rest with
      | cons second stop =>
        cases more with
        | cons other done_ =>
          obtain rfl := uniqueStep second other
          cases stop; cases done_; rfl

/-- On the real step relation both orders run. Every reverse run reads 7 at
the shared word, whereas the exhibited forward run reads 9. -/
theorem colliding_readback (l : Launch Unit) (mem : DistState) :
    ∃ f g, Run l (waiting mem) [.agent x.actor,.agent y.actor] f ∧
      Run l (waiting mem) [.agent y.actor,.agent x.actor] g ∧ f.mem.cell word = .of .nat 9 ∧
      ∀ g', Run l (waiting mem) [.agent y.actor,.agent x.actor] g' →
        g'.mem.cell word = .of .nat 7 ∧ g'.mem ≠ f.mem := by
  obtain ⟨hx,hy⟩ := both_ready l mem
  have diff : x.value ≠ y.value := by
    intro eq
    exact (by decide : (some (7 : Nat) : Option Nat) ≠ some 9)
      (congrArg (fun c : MemCell => c.readAs .nat) eq)
  obtain ⟨f,g,fg,gf,r9,r7,ne⟩ := SingletonStore.collision (by decide : x.actor ≠ y.actor) rfl diff hx hy
  refine ⟨f,g,fg,gf,r9,?_⟩
  intro g' run
  obtain rfl := same_final gf run
  exact ⟨r7,ne.symm⟩

#print axioms reserved_store_mem
#print axioms shared_store_not_independent
#print axioms colliding_reservations
#print axioms colliding_readback
end VeriTile.Tests.Commute
