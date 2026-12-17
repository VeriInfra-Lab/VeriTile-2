import bench.dist.moe.all_to_all_single_2d.Proofs.StagedPrefix

/-! #1472. Memory after a list of input copies with a private release
marker set to one after each copy. This fold describes the fresh-marker
case. It makes no claim that issuing a second ADD would set a word to one. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
open VeriTile.Dist VeriTile.Triton Layout
open Staging (book)

noncomputable def stagedMem (p : Params) (w : CellWrites) (rs : List (Fin p.W)) (m : DistState) :=
  rs.foldl (fun acc r => w.put (p.stageSendState r "input_tensor" acc)
    (book r).word (.of .nat 1)) m

/-- Outside the markers written by this list, cell values coincide with
the host staging fold. In particular, a later copy still reads the same
input as it would have read without the intervening markers. -/
theorem staged_cells (p : Params) (w : CellWrites) (rs : List (Fin p.W)) (m : DistState)
    (q : Addr) (outside : ∀ r ∈ rs, q ≠ (book r).word) :
    (stagedMem p w rs m).cell q = (Staging.stage p rs m).cell q := by
  induction rs using List.reverseRecOn generalizing q with
  | nil => rfl
  | append_singleton xs r ih =>
    simp only [stagedMem, Staging.stage, List.foldl_append, List.foldl_cons, List.foldl_nil]
    rw [w.read_other _ _ _ _ (outside r (List.mem_append_right _ List.mem_cons_self))]
    by_cases hit : q ∈ p.stageSendWrites r
    · obtain ⟨off, bound, rfl⟩ := hit
      rw [p.stageSendState_cell_hit r Staging.input_plain _ bound,
        p.stageSendState_cell_hit r Staging.input_plain _ bound]
      exact ih _ (by simp [regAddr, book])
    · rw [p.stageSendState_cell_frame r _ _ hit, p.stageSendState_cell_frame r _ _ hit]
      exact ih _ (fun j h => outside j (List.mem_append_left _ h))

/-- Markers for ranks outside the list retain their initial cells. -/
theorem staged_marker (p : Params) (w : CellWrites) (rs : List (Fin p.W)) (m : DistState)
    (r : Fin p.W) :
    (stagedMem p w rs m).cell (book r).word =
      if r ∈ rs then .of .nat 1 else m.cell (book r).word := by
  induction rs using List.reverseRecOn with
  | nil => simp [stagedMem]
  | append_singleton xs s ih =>
    simp only [stagedMem, List.foldl_append, List.foldl_cons, List.foldl_nil]
    by_cases eq : r = s
    · subst s
      rw [w.read_same, if_pos (List.mem_append_right _ List.mem_cons_self)]
    · have ne : (book r).word ≠ (book s).word :=
        fun h => eq (Fin.ext (Space.global.inj (congrArg Addr.space h)))
      rw [w.read_other _ _ _ _ ne, p.stageSendState_cell_frame]
      · simpa only [List.mem_append, List.mem_singleton, eq, or_false] using ih
      · simp [Params.stageSendWrites, sendAddr, book]

/-- Each staged send cell contains the original input cell at the same offset. -/
theorem staged_input (p : Params) (w : CellWrites) (rs : List (Fin p.W)) (m : DistState)
    (s : Fin p.W) (hs : s ∈ rs) {off : Nat} (bound : off < p.totalSend s * p.H) :
    (stagedMem p w rs m).cell (sendAddr s off) = m.cell (regAddr s "input_tensor" off) := by
  rw [staged_cells p w rs m _ (by simp [sendAddr, book])]
  exact Staging.staged p rs m s hs bound

#axiomsClean staged_cells
/--
info: Trust assumptions used by staged_cells:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_cells

#axiomsClean staged_marker
/--
info: Trust assumptions used by staged_marker:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_marker

#axiomsClean staged_input
/--
info: Trust assumptions used by staged_input:
  none
-/
#guard_msgs in
#print_trust_assumptions staged_input

end VeriTile.Bench.MoeAllToAllSingle2D.StagedPrefix
