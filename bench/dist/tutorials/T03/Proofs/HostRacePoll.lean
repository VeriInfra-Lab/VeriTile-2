import bench.dist.tutorials.T03.Proofs.HostPacketState

/-! Unsigned #1433. A fired poll of a noninitial count certifies delivery
in the strict prefix of the poll, even on incomplete runs. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton

variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {cs : Schedule} {f : Config Nat}

private theorem poll_count {model : Launch Nat} {s mem pending v} {x : Emission}
    (fire : Fire model s x mem pending v) {q : Fin rounds} {p : Pair n l} (ev : x.event = pollEv q p) :
    (s.mem.cell (word q p)).readAs .nat = some (count q) := by
  cases fire <;> simp [pollEv] at ev
  rename_i old read enabled
  obtain ⟨rfl,rfl,rfl,rfl⟩ := ev
  exact read.trans (congrArg some enabled)

theorem poll_earlier
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (q : Fin rounds) (p : Pair n l)
    (fresh : (m.cell (word q p)).readAs .nat ≠ some (count q))
    {i a x} (hit : f.history[i]? = some (.issued a x)) (ev : x.event = pollEv q p) :
    published k4 width q p (f.history.take i) := by
  let model := launch n l rounds k4 width threads reach w
  let ok (h : History) := h[i]? = some (.issued a x) → published k4 width q p (h.take i)
  have go {s z ps ds} (seen : Run model (model.initial m) ps s)
      (r : Run model s ds z) (inv : ok s.history) : ok z.history := by
    induction r generalizing ps with
    | nil => exact inv
    | @cons old nxt _ _ _ st _ ih =>
      apply ih (run_snoc seen st)
      have snoc (o : Occurrence) (add : o = .issued a x → published k4 width q p old.history) :
          ok (old.history ++ [o]) := by
        intro h
        by_cases lt : i < old.history.length
        · rw [List.take_append_of_le_length lt.le]
          exact inv (by rwa [List.getElem?_append_left lt] at h)
        have eq : i = old.history.length := by
          have bound := (List.getElem?_eq_some_iff.mp h).choose
          simp only [List.length_append,List.length_cons,List.length_nil] at bound
          omega
        rw [eq,List.take_append_of_le_length (le_refl _),List.take_length]
        rw [List.getElem?_append_right (le_of_not_gt lt)] at h
        exact add (List.mem_singleton.mp (List.mem_of_getElem? h)).symm
      cases st with
      | segment | deliver => exact snoc _ (by intro bad; cases bad)
      | @fire b head tail k fin vs pos _ grp =>
        obtain ⟨rfl,_⟩ := waiting_script seen pos
        cases grp with
        | cons _ _ _ fire rest =>
          cases rest
          apply snoc
          intro same
          cases same
          exact eq_published seen small q p fresh (poll_count fire ev)
  exact go (.nil _) run (by simp [ok,model,Launch.initial]) hit

theorem poll_published
    (run : Run (launch n l rounds k4 width threads reach w)
      ((launch n l rounds k4 width threads reach w).initial m) cs f)
    (small : rounds ≤ 2) (q : Fin rounds) (p : Pair n l)
    (fresh : (m.cell (word q p)).readAs .nat ≠ some (count q))
    {b : Agent} (hit : pollEv q p ∈ (actual b f.history).map Emission.event) :
    published k4 width q p f.history := by
  obtain ⟨x,hx,ev⟩ := List.mem_map.mp hit
  obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp (actual_mem_iff.mp hx)
  obtain ⟨start,mem⟩ := poll_earlier run small q p fresh hi ev
  exact ⟨start,List.mem_of_mem_take mem⟩

#axiomsClean poll_earlier
#print_trust_assumptions poll_earlier
#axiomsClean poll_published
#print_trust_assumptions poll_published

end VeriTile.Bench.T03.RoundOrder.Grid
