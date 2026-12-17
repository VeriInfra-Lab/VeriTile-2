import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveFault
import bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkerAdds

/-! D1 #1472. The receiver workers write compact output only. Projected
network events keep their counter effects, including deliveries whose
initiation tickets differ between the two histories. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f : Config PC}

private theorem adds_of_match {W : Nat} {h k : History} {c : Counter}
    (log : Match W h k) (adds : ∀ o ∈ k, o.onlyAddsTo c)
    (work : ∀ (d s : Fin W) rs ws, Occurrence.segment (worker d s) rs ws ∈ h →
      (Occurrence.segment (worker d s) rs ws).onlyAddsTo c) :
    ∀ o ∈ h, o.onlyAddsTo c := by
  induction log with
  | nil => simp
  | keep log x ih =>
    intro o ho
    rcases List.mem_append.mp ho with old | last
    · exact ih (fun _ hit => adds _ (List.mem_append_left _ hit))
        (fun d s rs ws hit => work d s rs ws (List.mem_append_left _ hit)) o old
    · exact adds _ (List.mem_append_right _ last)
  | deliver log a t i j ih =>
    intro o ho
    rcases List.mem_append.mp ho with old | last
    · exact ih (fun _ hit => adds _ (List.mem_append_left _ hit))
        (fun d s rs ws hit => work d s rs ws (List.mem_append_left _ hit)) o old
    obtain rfl := List.mem_singleton.mp last
    exact adds (.delivered a t j) (by simp)
  | work log d s rs ws ih =>
    intro o ho
    rcases List.mem_append.mp ho with old | last
    · exact ih adds (fun d s rs ws hit => work d s rs ws (List.mem_append_left _ hit)) o old
    obtain rfl := List.mem_singleton.mp last
    exact work d s rs ws ho
  | wait log d s ih =>
    intro o ho
    rcases List.mem_append.mp ho with old | last
    · exact ih adds (fun d s rs ws hit => work d s rs ws (List.mem_append_left _ hit)) o old
    obtain rfl := List.mem_singleton.mp last
    trivial

private theorem worker_writes
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (d s : Fin p.W) (rs ws : Set Addr)
    (hit : Occurrence.segment (worker d s) rs ws ∈ f.history) :
    ∀ q ∈ ws, q.region = "output" := by
  let l := plug p rows cols (Grid.launch p sms w)
  let occ := Occurrence.segment (worker d s) rs ws
  have back {a m es z vs} (fire : FireGroup l a m es z vs) :
      occ ∈ z.history → occ ∈ m.history := by
    induction fire with
    | nil => exact id
    | cons _ _ _ _ _ ih =>
      intro mem
      rcases List.mem_append.mp (ih mem) with old | last
      · exact old
      · simp [occ] at last
  have go {x y xs} (path : Run l x xs y) :
      occ ∈ y.history → occ ∈ x.history ∨ ∀ q ∈ ws, q.region = "output" := by
    induction path with
    | nil => exact Or.inl
    | cons st _ ih =>
      intro mem
      rcases ih mem with present | ok
      · cases st with
        | @segment a pc seg mem _ code =>
          rcases List.mem_append.mp present with old | last
          · exact .inl old
          have eq := List.mem_singleton.mp last
          unfold occ at eq
          cases eq
          right
          rw [code,program_worker]
          cases pc <;> try exact fun _ h => False.elim h
          rintro q ⟨_,_,_,_,rfl⟩
          rfl
        | fire _ _ group => exact .inl (back group present)
        | deliver =>
          rcases List.mem_append.mp present with old | last
          · exact .inl old
          · simp [occ] at last
      · exact .inr ok
  exact (go run hit).resolve_left (by simp [Launch.initial])

theorem marker_adds (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (r : Nat) : ∀ x ∈ f.history, x.onlyAddsTo (.word (midMarker r)) := by
  obtain ⟨ys,z,reach,rel⟩ := project safe run
  refine adds_of_match rel.log (Grid.marker_adds reach r) ?_
  intro d s rs ws hit q eq
  cases eq
  intro mem
  exact (show ("D1.mid.stream" : RegionName) ≠ "output" by decide)
    (worker_writes run d s rs ws hit _ mem)

theorem delivery_only_adds (safe : ∀ d s, Shape p d s rows cols)
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (a : Agent) : ∀ x ∈ f.history, x.onlyAddsTo (.delivered a) := by
  obtain ⟨ys,z,reach,rel⟩ := project safe run
  refine adds_of_match rel.log (Grid.delivery_only_adds reach a) ?_
  intro _ _ _ _ _ _ eq
  cases eq

#axiomsClean adds_of_match
/--
info: Trust assumptions used by adds_of_match:
  none
-/
#guard_msgs in
#print_trust_assumptions adds_of_match

#axiomsClean worker_writes
/--
info: Trust assumptions used by worker_writes:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_writes

#axiomsClean marker_adds
/--
info: Trust assumptions used by marker_adds:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_adds

#axiomsClean delivery_only_adds
/--
info: Trust assumptions used by delivery_only_adds:
  none
-/
#guard_msgs in
#print_trust_assumptions delivery_only_adds

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
