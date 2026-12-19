/-!
# In-kernel inequality for `Lean.Name.toString` on atomic names

`Lean.Name.toString` calls `Lean.Name.escapePart`, whose `needsNoEscape` fast path
invokes the `private partial def` `needsNoEscapeAsciiRest`. Because a `partial def`
is opaque to Lean 4's kernel, `decide` and `rfl` cannot reduce ``(`A).toString ≠ (`B).toString``.

However, for any atomic name `Lean.Name.str .anonymous s`, unfolding `toStringWithSep`
and `escapePart` shows that `(Lean.Name.str .anonymous s).toString` can only equal `s`
or `Lean.idBeginEscape.toString ++ s ++ Lean.idEndEscape.toString` (`"«" ++ s ++ "»"`),
regardless of the opaque `Bool` returned by `needsNoEscape`. Splitting on those two
cases reduces `(Lean.Name.str .anonymous s₁).toString ≠ (Lean.Name.str .anonymous s₂).toString`
to four plain `String` inequalities discharged by `decide` in the kernel without
`native_decide` or any new axiom.
-/
namespace VeriTile.TileLang.DSL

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
