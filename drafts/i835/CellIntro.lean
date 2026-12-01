import CellDraft
/-! Auditor's draft: the flat-memory bridge of `KernelIO₁.Equiv.intro` restated for whole cells.
The proof is upstream's proof text with the output leg read through `flattenState_mem_addr`. -/
namespace VeriTile.Triton.KernelIO₁

theorem cellEquiv_intro (io₁ io₂ : KernelIO₁) {R : RoundingModel}
    (hok₁ : (io₁.kernel.toAlgKernel).FlattenOk)
    (hok₂ : (io₂.kernel.toAlgKernel).FlattenOk)
    (hts₁ : ∀ (bounds : RegionBounds) (s : BlockState),
      io₁.read s.pid + io₁.Bin ≤ bounds io₁.inp →
      io₁.write s.pid + io₁.Bout ≤ bounds io₁.out →
      (∀ p ∈ io₁.scratch, p.win s.pid + p.len ≤ bounds p.buf) →
      (io₁.kernel.toAlgKernel).TraceSafeR R bounds s)
    (hts₂ : ∀ (bounds : RegionBounds) (s : BlockState),
      io₁.read s.pid + io₁.Bin ≤ bounds io₁.inp →
      io₁.write s.pid + io₁.Bout ≤ bounds io₁.out →
      (∀ p ∈ io₂.scratch, p.win s.pid + p.len ≤ bounds p.buf) →
      (io₂.kernel.toAlgKernel).TraceSafeR R bounds s)
    (hrun : ∀ s₀ : BlockState,
      ∃ s1 s2,
        execR R (io₁.kernel.toAlgKernel) s₀ = some s1
        ∧ execR R (io₂.kernel.toAlgKernel) s₀ = some s2
        ∧ (∀ j : Fin io₁.Bout,
            s1.mem io₁.out (io₁.write s₀.pid + j.val)
              = s2.mem io₁.out (io₁.write s₀.pid + j.val))
        ∧ (∀ r o,
            (r ≠ io₁.out ∨
              ∀ j : Fin io₁.Bout, o ≠ io₁.write s₀.pid + j.val) →
            (∀ p ∈ io₁.scratch, r = p.buf →
              ∀ k : Fin p.len, o ≠ p.win s₀.pid + k.val) →
            s1.mem r o = s₀.mem r o)
        ∧ (∀ r o,
            (r ≠ io₁.out ∨
              ∀ j : Fin io₁.Bout, o ≠ io₁.write s₀.pid + j.val) →
            (∀ p ∈ io₂.scratch, r = p.buf →
              ∀ k : Fin p.len, o ≠ p.win s₀.pid + k.val) →
            s2.mem r o = s₀.mem r o)) :
    CellDraft.CellEquiv io₁ io₂ R := by
  intro A hd hregs hcov pid h1 h2 hsc1 hsc2 s₀ hpid hu
  subst hpid
  obtain ⟨s1, s2, hexec1, hexec2, hval, hframe1, hframe2⟩ := hrun s₀
  have hts₁' : (io₁.kernel.toAlgKernel).TraceSafeR R A.extent s₀ :=
    hts₁ A.extent s₀ h1 h2 hsc1
  have hts₂' : (io₂.kernel.toAlgKernel).TraceSafeR R A.extent s₀ :=
    hts₂ A.extent s₀ h1 h2 hsc2
  have hbridge1 := A.execR_flatten hd hcov R _ s₀ hts₁' hok₁ hu
  have hbridge2 := A.execR_flatten hd hcov R _ s₀ hts₂' hok₂ hu
  have hmem : io₁.out ∈ A.regions := by rw [hregs]; simp
  refine ⟨A.flattenState s1, A.flattenState s2, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hbridge1, hexec1, Option.map_some]
  · rw [hbridge2, hexec2, Option.map_some]
  · intro j
    have hlt : io₁.write s₀.pid + j.val < A.extent io₁.out := by
      have := j.isLt; omega
    rw [A.flattenState_mem_addr hd s1 hmem hlt,
        A.flattenState_mem_addr hd s2 hmem hlt, hval j]
  · intro r' o' hcond
    by_cases hr : r' = A.flat
    · subst hr
      show (A.flattenState s1).mem A.flat o'
          = (A.flattenState s₀).mem A.flat o'
      simp only [FlatAlloc.flattenState]
      unfold FlatAlloc.readFlat
      cases hdec : A.decode o' with
      | none => rfl
      | some p =>
          obtain ⟨r, o⟩ := p
          obtain ⟨hrmem, hoeq, holt⟩ := A.decode_sound hdec
          show A.trCell (s1.mem r o) = A.trCell (s₀.mem r o)
          refine congrArg A.trCell (hframe1 r o ?_ ?_)
          · by_cases hro : r = io₁.out
            · subst hro
              refine Or.inr fun j hoj => ?_
              rcases hcond with hflat | ⟨hnout, _⟩
              · exact hflat rfl
              · exact hnout j (by rw [hoeq, hoj])
            · exact Or.inl hro
          · intro p hp hrp k hok'
            rcases hcond with hflat | ⟨_, hnscr⟩
            · exact hflat rfl
            · exact hnscr p hp k (by rw [hoeq, hrp, hok'])
    · simp only [FlatAlloc.flattenState, if_neg hr]
  · intro r' o' hcond
    by_cases hr : r' = A.flat
    · subst hr
      show (A.flattenState s2).mem A.flat o'
          = (A.flattenState s₀).mem A.flat o'
      simp only [FlatAlloc.flattenState]
      unfold FlatAlloc.readFlat
      cases hdec : A.decode o' with
      | none => rfl
      | some p =>
          obtain ⟨r, o⟩ := p
          obtain ⟨hrmem, hoeq, holt⟩ := A.decode_sound hdec
          show A.trCell (s2.mem r o) = A.trCell (s₀.mem r o)
          refine congrArg A.trCell (hframe2 r o ?_ ?_)
          · by_cases hro : r = io₁.out
            · subst hro
              refine Or.inr fun j hoj => ?_
              rcases hcond with hflat | ⟨hnout, _⟩
              · exact hflat rfl
              · exact hnout j (by rw [hoeq, hoj])
            · exact Or.inl hro
          · intro p hp hrp k hok'
            rcases hcond with hflat | ⟨_, hnscr⟩
            · exact hflat rfl
            · exact hnscr p hp k (by rw [hoeq, hrp, hok'])
    · simp only [FlatAlloc.flattenState, if_neg hr]

end VeriTile.Triton.KernelIO₁
#print axioms VeriTile.Triton.KernelIO₁.cellEquiv_intro
