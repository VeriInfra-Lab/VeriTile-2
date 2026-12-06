import Mathlib.Tactic
import Mathlib.Data.Fintype.EquivFin
import Mathlib.Data.Nat.ModEq

namespace VeriTile.Bench.T07.Grouped

def firstRow (cols group tile : Nat) := tile / (group * cols) * group

def height (rows cols group tile : Nat) := min (rows - firstRow cols group tile) group

def coords (rows cols group tile : Nat) : Nat × Nat :=
  let size := height rows cols group tile
  (firstRow cols group tile + tile % size, tile % (group * cols) / size)

theorem bounds {rows cols group tile : Nat} (hc : 0 < cols) (hg : 0 < group)
    (valid : tile < rows * cols) :
    let first := firstRow cols group tile
    let size := height rows cols group tile
    first < rows ∧ 0 < size ∧ size ≤ group ∧ first + size ≤ rows ∧
      tile % (group * cols) < size * cols := by
  dsimp only
  have rem := Nat.mod_add_div tile (group * cols)
  have base : group * cols * (tile / (group * cols)) = firstRow cols group tile * cols := by
    unfold firstRow
    ac_rfl
  rw [base] at rem
  have first : firstRow cols group tile < rows := Nat.lt_of_mul_lt_mul_right (by omega : firstRow cols group tile * cols < rows * cols)
  have short : tile % (group * cols) < (rows - firstRow cols group tile) * cols := by
    rw [Nat.sub_mul]; omega
  have whole := Nat.mod_lt tile (Nat.mul_pos hg hc)
  unfold height
  exact ⟨first,lt_min (by omega) hg,min_le_right .., by have := min_le_left (rows-firstRow cols group tile) group; omega,by rw [min_def]; split <;> assumption⟩

private theorem group_of_row {rows cols group tile : Nat} (hc : 0 < cols) (hg : 0 < group)
    (valid : tile < rows * cols) :
    (coords rows cols group tile).1 / group = tile / (group * cols) := by
  obtain ⟨_,hs,sg,_,_⟩ := bounds hc hg valid
  have h := Nat.mod_lt tile hs
  change (_ * group + tile % _) / group = _
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hg, Nat.div_eq_of_lt (lt_of_lt_of_le h sg), Nat.zero_add]

/-- Every tile ID inside the grid produces a unique in-bounds row/column
pair, including in a shortened final group. The source takes the row
remainder of the global ID, so that last group can start at a rotated row. -/
theorem permutation {rows cols group : Nat} (hc : 0 < cols) (hg : 0 < group) :
    ∃ perm : Fin (rows*cols) ≃ Fin rows × Fin cols, ∀ t,
      ((perm t).1.val,(perm t).2.val) = coords rows cols group t := by
  let f (t : Fin (rows*cols)) : Fin rows × Fin cols :=
    (⟨(coords rows cols group t).1, by
       obtain ⟨_,hs,_,lim,_⟩ := bounds hc hg t.isLt
       have := Nat.mod_lt t.val hs
       dsimp [coords]; omega⟩,
     ⟨(coords rows cols group t).2, by
       obtain ⟨_,hs,_,_,rem⟩ := bounds hc hg t.isLt
       exact (Nat.div_lt_iff_lt_mul hs).mpr (by simpa [Nat.mul_comm] using rem)⟩)
  have inj : Function.Injective f := by
    intro a b eq
    have er : (coords rows cols group a).1 = (coords rows cols group b).1 := congrArg (fun p => p.1.val) eq
    have ec : (coords rows cols group a).2 = (coords rows cols group b).2 := congrArg (fun p => p.2.val) eq
    have g : a.val/(group*cols) = b.val/(group*cols) := by
      rw [← group_of_row hc hg a.isLt, ← group_of_row hc hg b.isLt, er]
    have first : firstRow cols group a = firstRow cols group b := by simp only [firstRow,g]
    have size : height rows cols group a = height rows cols group b := by simp only [height,first]
    simp only [coords,first,size,Nat.add_left_cancel_iff] at er ec
    let span := group * cols
    let h := height rows cols group b
    have da := Nat.div_add_mod a.val span
    have db := Nat.div_add_mod b.val span
    have em : a.val % span ≡ b.val % span [MOD h] := by
      apply Nat.ModEq.add_left_cancel' (span*(a.val/span))
      calc
        span*(a.val/span) + a.val%span ≡ a.val [MOD h] := by rw [da]
        _ ≡ b.val [MOD h] := er
        _ ≡ span*(a.val/span) + b.val%span [MOD h] := by rw [show a.val/span = b.val/span from g, db]
    have ex := Nat.div_add_mod (a.val%span) h
    have ey := Nat.div_add_mod (b.val%span) h
    change a.val%span/h = b.val%span/h at ec
    change (a.val%span)%h = (b.val%span)%h at em
    rw [ec,em] at ex
    apply Fin.ext
    rw [← da, ← db, show a.val/span = b.val/span from g, ← ex, ey]
  refine ⟨Equiv.ofBijective f ((Fintype.bijective_iff_injective_and_card f).mpr ⟨inj,by simp⟩),?_⟩
  intro t
  rfl


/-- The pinned host launches min(SMS, total) CTAs. Dividing a linear ID by
the SM budget gives a turn below this CTA's source loop budget, including
the short final sweep. Conversely that CTA and turn recover exactly this ID. -/
theorem persistent_owner {total sms tile : Nat} (hs : 0 < sms) (live : tile < total) :
    tile % sms < min sms total ∧
    tile / sms < total / sms + (if tile % sms < total % sms then 1 else 0) ∧
    ∃! p : Fin (min sms total) × Nat, p.1.val + sms * p.2 = tile := by
  have low : tile % sms < min sms total := lt_min (Nat.mod_lt tile hs) (lt_of_le_of_lt (Nat.mod_le ..) live)
  have before : tile/sms ≤ total/sms := Nat.div_le_div_right (Nat.le_of_lt live)
  have turns : tile/sms < total/sms + (if tile%sms < total%sms then 1 else 0) := by
    split
    · omega
    · rename_i last
      have different : tile / sms ≠ total / sms := by
        intro h
        have a := Nat.mod_add_div tile sms
        have b := Nat.mod_add_div total sms
        rw [h] at a
        omega
      omega
  refine ⟨low,turns,⟨(⟨tile%sms,low⟩,tile/sms),Nat.mod_add_div ..,?_⟩⟩
  intro p same
  have hp : p.1.val < sms := lt_of_lt_of_le p.1.isLt (min_le_left ..)
  apply Prod.ext
  · apply Fin.ext
    simp [←same, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hp]
  · simp [←same, Nat.add_mul_div_left _ _ hs,Nat.div_eq_of_lt hp]

end VeriTile.Bench.T07.Grouped
