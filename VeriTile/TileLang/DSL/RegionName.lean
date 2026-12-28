import Batteries.Tactic.OpenPrivate
import Init.Data.String.Lemmas.Basic
import Init.Data.String.Lemmas.IsEmpty
import Init.Data.String.Lemmas.Iterate

/-!
# In-kernel evaluation and inequality for `Lean.Name.toString` on atomic names

`Lean.Name.toString` calls `Lean.Name.escapePart`, whose `needsNoEscape` fast path
invokes the `private partial def` `needsNoEscapeAsciiRest`. Because a `partial def`
is opaque to Lean 4's kernel, `decide` and `rfl` cannot reduce ``(`A).toString = "A"``
or ``(`A).toString ≠ (`B).toString`` directly.

- **`atomicName_toString_eq` / `escapePart_eq_some` (`#3020`):** `Lean.Name.needsNoEscape`
  is `needsNoEscapeAscii s h || (isIdFirst s.front && (s.toRawSubstring.drop 1).all isIdRest)`.
  The right-hand disjunct uses the total well-founded `String.Slice.dropWhile`, not a `partial`
  function. By `Bool.or_true`, proving every character of `s` satisfies `Lean.isIdRest` and
  `Lean.isIdFirst s.front = true` (discharged by `decide` for any identifier literal, e.g.
  `rank_begin_idx`, `rank_end_idx`) proves `Lean.Name.escapePart s false = some s` and
  `(Lean.Name.str .anonymous s).toString = s` in the kernel with zero new axioms.
- **`atomicName_toString_eq_or_escaped` / `atomicName_toString_ne`:** for arbitrary strings,
  splitting on `escapePart` shows `(Lean.Name.str .anonymous s).toString` is either `s` or
  `"«" ++ s ++ "»"`, discharging distinctness by four plain `String` inequalities.
-/
namespace VeriTile.TileLang.DSL

open private String.Slice.dropWhile.go from Init.Data.String.Slice in
private theorem slice_all_char_of_forall (s : String.Slice) (p : Char → Bool)
    (h : ∀ (pos : s.Pos) (hn : pos ≠ s.endPos), p (pos.get hn) = true) :
    s.all p = true := by
  unfold String.Slice.all String.Slice.dropWhile
  suffices ∀ (curr : s.Pos), (String.Slice.dropWhile.go s p curr).isEmpty = true from this s.startPos
  intro curr
  induction curr using WellFounded.induction (r := (· > ·)) String.Slice.Pos.wellFounded_gt with
  | h curr ih =>
    rw [String.Slice.dropWhile.go]
    by_cases he : curr = s.endPos
    · subst he
      have hsz : (s.sliceFrom s.endPos).utf8ByteSize = 0 := by
        simp [String.Slice.utf8ByteSize_eq, String.Slice.sliceFrom]
      have hstart : (s.sliceFrom s.endPos).startPos = (s.sliceFrom s.endPos).endPos := by
        apply String.Slice.Pos.ext
        simp [String.Slice.rawEndPos, hsz]
      have hdrop : String.Slice.Pattern.ForwardPattern.dropPrefix? p (s.sliceFrom s.endPos) = none := by
        simp [String.Slice.Pattern.ForwardPattern.dropPrefix?, hstart]
      rw [hdrop]
      simp [String.Slice.isEmpty, hsz]
    · have hp : p (curr.get he) = true := h curr he
      have hne : (s.sliceFrom curr).startPos ≠ (s.sliceFrom curr).endPos := by
        intro hEq
        have hof := congrArg String.Slice.Pos.ofSliceFrom hEq
        simp at hof
        exact he hof
      have hget : (s.sliceFrom curr).startPos.get hne = curr.get he := by
        simp [String.Slice.Pos.get, String.Slice.sliceFrom]
      have hdrop : String.Slice.Pattern.ForwardPattern.dropPrefix? p (s.sliceFrom curr) =
          some ((s.sliceFrom curr).startPos.next hne) := by
        simp [String.Slice.Pattern.ForwardPattern.dropPrefix?, hne, hget, hp]
      rw [hdrop]
      dsimp only
      have hlt : curr < String.Slice.Pos.ofSliceFrom ((s.sliceFrom curr).startPos.next hne) := by
        have h1 : (s.sliceFrom curr).startPos < (s.sliceFrom curr).startPos.next hne :=
          String.Slice.Pos.lt_next
        simpa using String.Slice.Pos.ofSliceFrom_lt_ofSliceFrom_iff.mpr h1
      rw [if_pos hlt]
      exact ih _ hlt

private theorem pos_get_mem_toList {s : String} (p : s.Pos) (hp : p ≠ s.endPos) :
    p.get hp ∈ s.toList := by
  have hs := p.splits
  have hcons := String.Model.map_get_positionsFrom_of_splits hs
  rw [String.Model.positionsFrom_eq_cons hp, List.map_cons] at hcons
  have hmem2 : p.get hp ∈ (s.sliceFrom p).copy.toList := by
    rw [← hcons]
    exact List.mem_cons_self ..
  have hlist : s.toList = (s.sliceTo p).copy.toList ++ (s.sliceFrom p).copy.toList := by
    simpa [String.toList_append] using congrArg String.toList hs.eq_append
  rw [hlist]
  exact List.mem_append_right _ hmem2

private theorem slice_all_char_of_str_toList (sl : String.Slice) (p : Char → Bool)
    (h : sl.str.toList.all p = true) : sl.all p = true := by
  apply slice_all_char_of_forall
  intro pos hn
  have hlt : pos.str ≠ sl.str.endPos := by
    intro heq
    apply hn
    have hle : sl.endExclusive.offset.byteIdx ≤ sl.str.endPos.offset.byteIdx := sl.endExclusive.le_endPos
    have h1 : pos.str.offset.byteIdx ≤ sl.endExclusive.offset.byteIdx := pos.str_le_endExclusive
    have h2 : pos.str.offset.byteIdx = sl.str.endPos.offset.byteIdx := congrArg (fun p => p.offset.byteIdx) heq
    have h3 : pos.str.offset.byteIdx = sl.endExclusive.offset.byteIdx := by omega
    apply String.Slice.Pos.ext
    have hstart : sl.startInclusive.offset.byteIdx ≤ sl.endExclusive.offset.byteIdx := sl.startInclusive_le_endExclusive
    have hp1 : pos.str.offset.byteIdx = sl.startInclusive.offset.byteIdx + pos.offset.byteIdx := rfl
    have he1 : sl.endPos.offset.byteIdx = sl.endExclusive.offset.byteIdx - sl.startInclusive.offset.byteIdx := by
      simp [String.Slice.rawEndPos, String.Slice.utf8ByteSize_eq]
    exact String.Pos.Raw.ext (by omega)
  have hget : pos.get hn = pos.str.get hlt := by
    simp [String.Slice.Pos.get, String.Pos.get]
  rw [hget]
  exact List.all_eq_true.mp h _ (pos_get_mem_toList pos.str hlt)

open private Lean.Name.needsNoEscape from Init.Data.ToString.Name in
/-- UNSIGNED (#3020). Kernel-provable literal evaluation of `Lean.Name.escapePart s false = some s`
for any valid identifier literal `s` (all four decidable side conditions discharge by `decide`). -/
theorem escapePart_eq_some {s : String}
    (hpos : s.utf8ByteSize > 0 := by decide)
    (hfirst : Lean.isIdFirst s.front = true := by decide)
    (hvalid : (s.toRawSubstring.drop 1).toSlice?.isSome = true := by decide)
    (hrest : s.toList.all Lean.isIdRest = true := by decide) :
    Lean.Name.escapePart s false = some s := by
  unfold Lean.Name.escapePart
  rw [dif_pos hpos]
  have hall : (s.toRawSubstring.drop 1).all Lean.isIdRest = true := by
    unfold Substring.Raw.all
    cases hsl : (s.toRawSubstring.drop 1).toSlice? with
    | none => simp [hsl] at hvalid
    | some sl =>
      simp only [Option.get!_some]
      have hstr : sl.str = s := by
        unfold Substring.Raw.toSlice? at hsl
        split at hsl
        · cases hsl; rfl
        · cases hsl
      exact slice_all_char_of_str_toList sl Lean.isIdRest (hstr ▸ hrest)
  have hne : Lean.Name.needsNoEscape s hpos = true := by
    unfold Lean.Name.needsNoEscape
    rw [hfirst, hall]
    simp
  simp [hne]

open private Lean.Name.toStringWithSep.maybeEscape from Init.Data.ToString.Name in
/-- UNSIGNED (#3020). Kernel-provable evaluation `(Lean.Name.str .anonymous s).toString = s`
(default `escape := true`) for any valid identifier literal `s` (e.g. ``(`rank_begin_idx).toString``
and ``(`rank_end_idx).toString``). -/
theorem atomicName_toString_eq {s : String}
    (hpos : s.utf8ByteSize > 0 := by decide)
    (hfirst : Lean.isIdFirst s.front = true := by decide)
    (hvalid : (s.toRawSubstring.drop 1).toSlice?.isSome = true := by decide)
    (hrest : s.toList.all Lean.isIdRest = true := by decide) :
    (Lean.Name.str .anonymous s).toString = s := by
  unfold Lean.Name.toString Lean.Name.toStringWithToken Lean.Name.toStringWithSep
  unfold Lean.Name.toStringWithSep.maybeEscape
  split <;> simp [escapePart_eq_some hpos hfirst hvalid hrest]

private theorem toStringWithSep_atomic_eq_or_escaped (esc : Bool) (s : String) :
    Lean.Name.toStringWithSep "." esc (Lean.Name.str .anonymous s) (fun _ => false) = s ∨
    Lean.Name.toStringWithSep "." esc (Lean.Name.str .anonymous s) (fun _ => false) =
      Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString := by
  cases esc
  · exact Or.inl rfl
  · change (Lean.Name.escapePart s false).getD s = s ∨
           (Lean.Name.escapePart s false).getD s =
             Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString
    unfold Lean.Name.escapePart
    split
    · split
      · exact Or.inl rfl
      · split
        · exact Or.inl rfl
        · exact Or.inr rfl
    · exact Or.inr rfl

/-- For any atomic `Lean.Name` (`Lean.Name.str .anonymous s`), `toString` evaluates
to either `s` itself or `"«" ++ s ++ "»"`. -/
theorem atomicName_toString_eq_or_escaped (s : String) :
    (Lean.Name.str .anonymous s).toString = s ∨
    (Lean.Name.str .anonymous s).toString =
      Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString :=
  toStringWithSep_atomic_eq_or_escaped _ s

/-- Kernel-checked inequality of `Lean.Name.toString` on distinct atomic names.
The four plain `String` side conditions are discharged automatically by `decide`
for concrete distinct names (such as ``(`Consts).toString ≠ (`DX).toString``). -/
theorem atomicName_toString_ne {s₁ s₂ : String}
    (h11 : s₁ ≠ s₂ := by decide)
    (h12 : s₁ ≠ Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString := by decide)
    (h21 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠ s₂ := by decide)
    (h22 : Lean.idBeginEscape.toString ++ s₁ ++ Lean.idEndEscape.toString ≠
           Lean.idBeginEscape.toString ++ s₂ ++ Lean.idEndEscape.toString := by decide) :
    (Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString := by
  cases atomicName_toString_eq_or_escaped s₁ with
  | inl h₁ =>
    cases atomicName_toString_eq_or_escaped s₂ with
    | inl h₂ => intro h; exact h11 (h₁.symm.trans (h.trans h₂))
    | inr h₂ => intro h; exact h12 (h₁.symm.trans (h.trans h₂))
  | inr h₁ =>
    cases atomicName_toString_eq_or_escaped s₂ with
    | inl h₂ => intro h; exact h21 (h₁.symm.trans (h.trans h₂))
    | inr h₂ => intro h; exact h22 (h₁.symm.trans (h.trans h₂))

end VeriTile.TileLang.DSL
