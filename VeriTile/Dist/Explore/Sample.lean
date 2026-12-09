/- C-I2.2 (#141). Seeded random schedules for instances too large to explore exhaustively.

`walk` follows one schedule through the explorer's `moves` (`Exhaustive.lean`), drawing each
move with the pure generator `StdGen` of Lean core (`stdNext`, no `IO`), so a seed fixes the
schedule. Every sampled schedule is a leaf of the unreduced exhaustive search with the same
budget (`walk_mem_leaves`), so it is a `Run` with the status `leaves_sound` gives it, and the
sampled final states are a subset of `explore`'s (`sampledFinals_sub`). Nothing is claimed about
how often a schedule is drawn. -/
import VeriTile.Dist.Explore.Exhaustive

namespace VeriTile.Dist.Explore
open VeriTile.Dist

variable {P : Type} {l : Launch P}

/-- One schedule of at most `fuel` choices from `s`, each move drawn by `g` among
`X.moves`, with its end, its status and the generator after the last draw. -/
def walk (X : Explorable l) : Nat → StdGen → Config P → (Schedule × Config P × Status) × StdGen
  | fuel, g, s =>
    let ms := X.moves s
    if h : ms = [] then (([], s, if X.done s then .complete else .stuck), g) else
    match fuel with
    | 0 => (([], s, .cutoff), g)
    | n + 1 =>
      let d := stdNext g
      let ct := ms[d.1 % ms.length]'(Nat.mod_lt _ (List.length_pos_iff.mpr h))
      let r := walk X n d.2 ct.2
      ((ct.1 :: r.1.1, r.1.2), r.2)

/-- `count` schedules from the initial state, the generator seeded with `seed` and threaded
from one schedule to the next. -/
def samples (X : Explorable l) (σ : DistState) (fuel seed count : Nat) :
    List (Schedule × Config P × Status) :=
  go count (mkStdGen seed)
where
  go : Nat → StdGen → List (Schedule × Config P × Status)
    | 0, _ => []
    | k + 1, g => let w := walk X fuel g (l.initial σ); w.1 :: go k w.2

/-- The distinct final states of the complete sampled schedules, in sampling order. -/
def sampledFinals (X : Explorable l) (σ : DistState) (obs : List (String × Addr))
    (fuel seed count : Nat) : List Observation :=
  (((samples X σ fuel seed count).filter (·.2.2 == .complete)).map fun r => observe obs r.2.1).eraseDups

/-- Every sampled schedule is a leaf of the unreduced exhaustive search. -/
theorem walk_mem_leaves (X : Explorable l) (n : Nat) (g : StdGen) (s : Config P) :
    (walk X n g s).1 ∈ leaves X false n s := by
  induction n generalizing g s with
  | zero =>
    rw [walk, leaves.eq_def, Explorable.choose_false]
    by_cases h : X.moves s = [] <;> simp [h]
  | succ n ih =>
    rw [walk, leaves.eq_def, Explorable.choose_false]
    by_cases h : X.moves s = []
    · simp [h]
    · simp only [h, dite_false, List.isEmpty_eq_false_iff.mpr h, Bool.false_eq_true, if_false,
        List.mem_flatMap, List.mem_map]
      exact ⟨_, List.getElem_mem _, _, ih _ _, rfl⟩

theorem mem_samples (X : Explorable l) {σ : DistState} {fuel seed count : Nat}
    {r : Schedule × Config P × Status} (h : r ∈ samples X σ fuel seed count) :
    r ∈ leaves X false fuel (l.initial σ) := by
  unfold samples at h
  generalize mkStdGen seed = g at h
  induction count generalizing g with
  | zero => simp [samples.go] at h
  | succ k ih =>
    simp only [samples.go, List.mem_cons] at h
    rcases h with rfl | h
    · exact walk_mem_leaves X _ _ _
    · exact ih _ h

/-- The sampled final states are final states of the exhaustive search with the same
budget, hence observations of complete `Run`s (`explore_sound`). -/
theorem sampledFinals_sub (X : Explorable l) {σ : DistState} {obs : List (String × Addr)}
    {fuel seed count : Nat} {o : Observation} (h : o ∈ sampledFinals X σ obs fuel seed count) :
    o ∈ (explore X σ obs fuel).finals := by
  simp only [sampledFinals, List.mem_eraseDups, List.mem_map, List.mem_filter] at h
  obtain ⟨r, ⟨mem, done⟩, rfl⟩ := h
  simp only [explore, List.mem_eraseDups, List.mem_map, List.mem_filter]
  exact ⟨r, ⟨mem_samples X mem, done⟩, rfl⟩

end VeriTile.Dist.Explore
