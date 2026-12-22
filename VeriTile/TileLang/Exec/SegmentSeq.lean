import VeriTile.TileLang.Exec.Footprint
import VeriTile.TileLang.ParallelGrouped

/-! UNSIGNED (#2637). A sequential cut for one agent. The second footprint
depends on the intermediate state, including any writes of the first segment. -/
namespace VeriTile.Dist.Segment
open VeriTile.TileLang.Parallel VeriTile.TileLang.Exec
open private setView_setView sameLocal_trans from VeriTile.TileLang.ParallelGrouped
open private sameLocal_symm from VeriTile.TileLang.Exec.Footprint

/-- Run `b` only on success of `a`. Use with `seq_footprintSound` for equal agents. -/
def seq (a b : Segment) : Segment where
  agent := a.agent
  run σ := (a.run σ).bind b.run
  reads σ := a.reads σ ∪ (match a.run σ with | some τ => b.reads τ | none => ∅)
  writes σ := a.writes σ ∪ (match a.run σ with | some τ => b.writes τ | none => ∅)

/-- Same-agent sequential composition preserves all three S3 obligations.
No disjointness between the two pieces is required. -/
theorem seq_footprintSound {a b : Segment} (ha : a.FootprintSound)
    (hb : b.FootprintSound) (he : b.agent = a.agent) : (a.seq b).FootprintSound where
  frame σ τ h p hp := by
    obtain ⟨g, hg, hτ⟩ := Option.bind_eq_some_iff.mp h
    simp only [seq, hg, Set.mem_union, not_or] at hp
    rw [hb.frame g τ hτ p hp.2, ha.frame σ g hg p hp.1]
  confined σ τ h := by
    obtain ⟨g, hg, hτ⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨x, hx⟩, lx⟩ := ha.confined σ g hg
    obtain ⟨⟨y, hy⟩, ly⟩ := hb.confined g τ hτ
    rw [he] at hy ly
    refine ⟨⟨y, ?_⟩, fun t ht ht' => sameLocal_trans (lx t ht ht') (ly t ht ht')⟩
    rw [hy, hx]
    exact setView_setView σ a.agent x y
  reads_determine σ τ hag hl := by
    have h₁ : DistState.AgreesOn (a.reads σ) σ τ := fun p hp => hag p (Or.inl hp)
    obtain ⟨hr, hw, hd⟩ := ha.reads_determine σ τ h₁ hl
    cases hs : a.run σ with
    | none =>
      have ht : a.run τ = none := by
        cases ht : a.run τ with
        | none => rfl
        | some t =>
          obtain ⟨s, h, -⟩ := (ha.reads_determine τ σ
            (fun p hp => (h₁ p (hr ▸ hp)).symm) (sameLocal_symm hl)).2.2 t ht
          rw [hs] at h
          contradiction
      simp [seq, hs, ht, hr, hw]
    | some s =>
      obtain ⟨t, ht, hw₁, hl₁⟩ := hd s hs
      have h₂ : DistState.AgreesOn (b.reads s) s t := by
        intro p hp
        by_cases h : p ∈ a.writes σ
        · exact hw₁ p h
        rw [ha.frame σ s hs p h, ha.frame τ t ht p (by rwa [hw])]
        exact hag p (by simp [seq, hs, hp])
      obtain ⟨hr', hw', hd'⟩ := hb.reads_determine s t h₂ (by rwa [he])
      refine ⟨?_, ?_, fun u hu => ?_⟩
      · simp only [seq, hs, ht, hr, hr']
      · simp only [seq, hs, ht, hw, hw']
      · simp only [seq, hs, Option.bind_some] at hu
        obtain ⟨v, hv, hw₂, hl₂⟩ := hd' u hu
        rw [he] at hl₂
        refine ⟨v, by simp only [seq, ht, Option.bind_some, hv], fun p hp => ?_, hl₂⟩
        simp only [seq, hs, Set.mem_union] at hp
        by_cases h : p ∈ b.writes s
        · exact hw₂ p h
        rw [hb.frame s u hu p h, hb.frame t v hv p (by rwa [hw'])]
        exact hw₁ p (hp.resolve_right h)

end VeriTile.Dist.Segment
