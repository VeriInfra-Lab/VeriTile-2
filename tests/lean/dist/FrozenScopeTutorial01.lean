import tests.lean.dist.ScopeCheckTutorial01

/-! Named witnesses (#834) for the signed tutorial-01 scope rows (#59). Each reads a
checker verdict on the concrete one-slot, two-round trace back as `SyncEdge` facts
through the signed `scopeConsistent_sound` or the completeness `scopeConsistent_iff`. -/
namespace VeriTile.Tests.FrozenScopeTutorial01
open VeriTile.Dist VeriTile.Tests.Tutorial01 VeriTile.Tests.ScopeCheckTutorial01

/-- Every reliance extracted from the Appendix A trace (three handoffs) has a
synchronization edge for the queue cell under global reach. -/
theorem appendixEdges :
    ∃ rs, extract queue [] (variant .sys .sys (original .eq)) = some rs ∧ rs.length = 3 ∧
      ∀ r ∈ rs, SyncEdge .global r.cell r.writer r.reader := by
  have hc := appendix_scope_consistent
  have hl : (extract queue [] (variant .sys .sys (original .eq))).map List.length = some 3 := by
    decide
  cases h : extract queue [] (variant .sys .sys (original .eq)) with
  | none => rw [h] at hc; cases hc
  | some rs =>
    rw [h] at hc hl
    exact ⟨rs, rfl, Option.some.inj hl, scopeConsistent_sound _ _ (Option.some.inj hc)⟩

/-- The original trace has a reliance without a synchronization edge. -/
theorem originalMissingEdge :
    ∃ rs, extract queue [] (original .eq) = some rs ∧
      ∃ r ∈ rs, ¬ SyncEdge .global r.cell r.writer r.reader := by
  have hc := original_scope_inconsistent
  cases h : extract queue [] (original .eq) with
  | none => rw [h] at hc; cases hc
  | some rs =>
    rw [h] at hc
    refine ⟨rs, rfl, Classical.byContradiction fun hne => ?_⟩
    have hall : scopeConsistent .global rs = true := (scopeConsistent_iff _ _).mpr
      fun r hr => Classical.byContradiction fun hn => hne ⟨r, hr, hn⟩
    simp [hall] at hc

/-- For both wait readings, each of the eight fixed cross-agent pairs has a
synchronization edge and none of the eight original pairs has one. -/
theorem crossAgentEdges : ∀ cmp ∈ [Cmp.eq, .ge],
    (crossAgentWordPairs (variant .sys .sys (original cmp))).length = 8 ∧
    (∀ r ∈ crossAgentWordPairs (variant .sys .sys (original cmp)),
      SyncEdge .global r.cell r.writer r.reader) ∧
    ∀ r ∈ crossAgentWordPairs (original cmp), ¬ SyncEdge .global r.cell r.writer r.reader := by
  intro cmp hcmp
  obtain ⟨-, h8, hold, hfix⟩ := all_cross_agent_word_pairs cmp hcmp
  refine ⟨h8, fun r hr => ?_, fun r hr hs => ?_⟩
  · exact scopeConsistent_sound .global [r] (List.all_eq_true.mp hfix r hr) r
      (List.mem_singleton_self r)
  · have hbad := List.all_eq_true.mp hold r hr
    have hok : scopeConsistent .global [r] = true :=
      (scopeConsistent_iff .global [r]).mpr fun r' hr' => (List.mem_singleton.mp hr') ▸ hs
    rw [hok] at hbad
    cases hbad

/-- Read each reported handoff back to an extracted reliance with the same writer
and reader agents and the same checker verdict. -/
private theorem handoffReliance {t : Trace} {L : List (Agent × Agent × Nat × Bool)}
    (h : results t = some L) : ∃ rs, extract queue [] t = some rs ∧
      ∀ x ∈ L, ∃ r ∈ rs, r.writer.1 = x.1 ∧ r.reader.1 = x.2.1 ∧
        scopeConsistent .global [r] = x.2.2.2 := by
  unfold results at h
  cases he : extract queue [] t with
  | none => simp [he] at h
  | some rs =>
    simp only [he] at h
    have h : List.filterMap _ rs = L := Option.some.inj h
    refine ⟨rs, rfl, fun x hx => ?_⟩
    rw [← h] at hx
    obtain ⟨r, hr, hfx⟩ := List.mem_filterMap.mp hx
    split at hfx
    · cases hfx; exact ⟨r, hr, rfl, rfl, rfl⟩
    · cases hfx

/-- For both wait readings, each of the three Appendix A handoffs (producer to
consumer at 1, consumer to producer at 2, producer to consumer at 3) comes from an
extracted reliance between those agents with a synchronization edge. -/
theorem appendixHandoffEdges : ∀ cmp ∈ [Cmp.eq, .ge],
    ∃ rs, extract queue [] (variant .sys .sys (original cmp)) = some rs ∧
      ∀ x ∈ expected true true, ∃ r ∈ rs, r.writer.1 = x.1 ∧ r.reader.1 = x.2.1 ∧
        SyncEdge .global r.cell r.writer r.reader := by
  intro cmp hcmp
  obtain ⟨rs, he, hx⟩ := handoffReliance (appendix_handoffs cmp hcmp)
  refine ⟨rs, he, fun x hmem => ?_⟩
  obtain ⟨r, hr, hw, hrd, hok⟩ := hx x hmem
  have hy : x.2.2.2 = true := by
    simp only [expected, List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl | rfl <;> rfl
  exact ⟨r, hr, hw, hrd,
    scopeConsistent_sound _ [r] (hok.trans hy) r (List.mem_singleton_self r)⟩

/-- For both wait readings, each of the three original handoffs comes from an
extracted reliance between the same agents without a synchronization edge. -/
theorem originalHandoffsUnsynchronized : ∀ cmp ∈ [Cmp.eq, .ge],
    ∃ rs, extract queue [] (original cmp) = some rs ∧
      ∀ x ∈ expected false false, ∃ r ∈ rs, r.writer.1 = x.1 ∧ r.reader.1 = x.2.1 ∧
        ¬ SyncEdge .global r.cell r.writer r.reader := by
  intro cmp hcmp
  obtain ⟨rs, he, hx⟩ := handoffReliance (original_handoffs cmp hcmp)
  refine ⟨rs, he, fun x hmem => ?_⟩
  obtain ⟨r, hr, hw, hrd, hok⟩ := hx x hmem
  have hn : x.2.2.2 = false := by
    simp only [expected, List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl | rfl <;> rfl
  refine ⟨r, hr, hw, hrd, fun hs => ?_⟩
  have hyes : scopeConsistent .global [r] = true :=
    (scopeConsistent_iff .global [r]).mpr fun r' hr' => (List.mem_singleton.mp hr') ▸ hs
  rw [hok, hn] at hyes
  cases hyes

end VeriTile.Tests.FrozenScopeTutorial01

#axiomsClean VeriTile.Tests.FrozenScopeTutorial01.appendixEdges
#axiomsClean VeriTile.Tests.FrozenScopeTutorial01.originalMissingEdge
#axiomsClean VeriTile.Tests.FrozenScopeTutorial01.crossAgentEdges
#axiomsClean VeriTile.Tests.FrozenScopeTutorial01.appendixHandoffEdges
#axiomsClean VeriTile.Tests.FrozenScopeTutorial01.originalHandoffsUnsynchronized
