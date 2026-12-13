import bench.dist.tutorials.T04.Proofs.GuardedReads

/-! # Prepared K6 cuts are local (#1452)

A prepared cut with no pending return runs exactly its statement list.
On agreeing inputs the cursor frame theorem preserves the list and the
continuation. This applies at entry and on register-only resumptions. -/
namespace VeriTile.Bench.T04.WholeLaunch
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeView WholeSim WholeStage

noncomputable section

open private prepareLocal enterDist blockAgree_empty_of_sameLocal from VeriTile.Staging.Dist.TritonDistProgram
open private prepare_enter from bench.dist.tutorials.T04.Proofs.WholeView
open private first_cut from bench.dist.tutorials.T04.Proofs.WholePath
open private tailCut_eval from bench.dist.tutorials.T04.Proofs.WholeSim

/-- Pointwise equality of observations, including both access sets. -/
structure AtState (a b : Segment) (σ : DistState) : Prop where
  run : a.run σ = b.run σ
  reads : a.reads σ = b.reads σ
  writes : a.writes σ = b.writes σ

theorem AtState.trans {a b d : Segment} {σ : DistState}
    (h : AtState a b σ) (k : AtState b d σ) : AtState a d σ :=
  ⟨h.run.trans k.run, h.reads.trans k.reads, h.writes.trans k.writes⟩

/-- A segment can select a sound implementation at each input if the choice
is stable under agreement on its own reads and caller-local state. -/
theorem by_selection (a : Segment)
    (sel : ∀ σ, ∃ b : Segment, b.FootprintSound ∧ a.agent = b.agent ∧ AtState a b σ ∧
      ∀ τ, DistState.AgreesOn (a.reads σ) σ τ → DistState.SameLocal a.agent σ τ → AtState a b τ) :
    a.FootprintSound where
  frame σ σ' run y hy := by
    obtain ⟨b, fs, _, eq, _⟩ := sel σ
    rw [eq.run] at run
    rw [eq.writes] at hy
    exact fs.frame _ _ run y hy
  confined σ σ' run := by
    obtain ⟨b, fs, ag, eq, _⟩ := sel σ
    rw [eq.run] at run
    rw [ag]
    exact fs.confined _ _ run
  reads_determine σ τ mem loc := by
    obtain ⟨b, fs, ag, eq, more⟩ := sel σ
    have eq' := more τ mem loc
    rw [eq.reads, eq'.reads, eq.writes, eq'.writes, eq.run, eq'.run, ag]
    rw [eq.reads] at mem
    rw [ag] at loc
    exact fs.reads_determine _ _ mem loc

abbrev localSeg (q : Route 2) (k : Frontend.TritonDist.Cursor) :=
  (agentProgramLocal (args q)).segment k

theorem prepared_eq {q : Route 2} {k : Frontend.TritonDist.Cursor} {σ : DistState}
    {cut : CutResult} (ret : k.returned = none)
    (hp : k.prepare (args q) (σ.view (agentOf q)) = some cut) :
    AtState (localSeg q k) (Segment.ofStmts (agentOf q) cut.evaluated.code) σ := by
  have prep : prepareLocal (args q) k σ = some cut := hp
  have ent : enterDist (args q) k σ = some σ := by simp [enterDist, ret]
  constructor <;> simp only [localSeg, agentProgramLocal, prep, ent]; rfl

theorem prepared_move {q : Route 2} {k : Frontend.TritonDist.Cursor} {σ τ : DistState}
    {cut : CutResult} (ret : k.returned = none)
    (hp : k.prepare (args q) (σ.view (agentOf q)) = some cut)
    (mem : DistState.AgreesOn ((localSeg q k).reads σ) σ τ)
    (loc : DistState.SameLocal (agentOf q) σ τ) :
    AtState (localSeg q k) (Segment.ofStmts (agentOf q) cut.evaluated.code) τ ∧
    (agentProgramLocal (args q)).next k σ = (agentProgramLocal (args q)).next k τ := by
  rw [(prepared_eq ret hp).reads] at mem
  let Q := (stmtsFoot cut.evaluated.code (σ.view (agentOf q))).1
  have base := blockAgree_empty_of_sameLocal loc
  have agree : BlockAgree Q (σ.view (agentOf q)) (τ.view (agentOf q)) := by
    refine ⟨?_, base.regs, base.pids, base.undef, base.numPids⟩
    intro r i h
    rw [view_mem, view_mem]
    exact mem _ ⟨(r, i), h, rfl⟩
  have res : (args q).ByteRangeRespects Q :=
    LaunchArgs.byteRangeRespects_of_static _ _ (fun _ => rfl) _
  obtain ⟨cut', hp', same, code, _⟩ :=
    Cursor.prepare_frame res hp (prepare_enter ret hp) agree (by exact subset_refl _)
  refine ⟨code ▸ prepared_eq ret hp', ?_⟩
  have prep : prepareLocal (args q) k σ = some cut := hp
  have prep' : prepareLocal (args q) k τ = some cut' := hp'
  simp only [agentProgramLocal, prep, prep', Option.bind_some, same]

theorem stage_prepared {c : Bool} {q : Route 2} {σ : DistState}
    (ok : guardAccepts c q σ) :
    ∃ cut, (body c 2).start.prepare (args q) (σ.view (agentOf q)) = some cut ∧
      cut.evaluated.code = stageCode c := by
  obtain ⟨bank, count, mst, rows, recv, b, hm, hr, _, view⟩ := ok
  obtain ⟨s, hs⟩ := Option.isSome_iff_exists.mp (stage_exists c q bank count mst rows recv b hm hr)
  rw [view, first_cut c q _ _ hs]
  obtain ⟨cut, hp, ev⟩ := Option.map_eq_some_iff.mp (tailCut_eval c q s)
  exact ⟨cut, hp, by rw [ev]; rfl⟩

theorem stage_local {c : Bool} {q : Route 2} {σ : DistState}
    (ok : guardAccepts c q σ) : AtState (guardedStage c q) (localSeg q (body c 2).start) σ := by
  constructor <;> simp [guardedStage, ok, localSeg]

theorem stage_stable {c : Bool} {q : Route 2} {σ τ : DistState} (ok : guardAccepts c q σ)
    (mem : DistState.AgreesOn ((guardedStage c q).reads σ) σ τ)
    (loc : DistState.SameLocal (agentOf q) σ τ) :
    guardAccepts c q τ ∧ (agentProgramLocal (args q)).next (body c 2).start σ =
      (agentProgramLocal (args q)).next (body c 2).start τ := by
  obtain ⟨cut, hp, code⟩ := stage_prepared ok
  rw [(stage_local ok).reads] at mem
  refine ⟨?_, (prepared_move rfl hp mem loc).2⟩
  rw [(prepared_eq rfl hp).reads, code] at mem
  exact (guard_congr (fun p h => mem p (guardReads_subset ok h)) loc).mp ok

theorem guardedStage_sound (c : Bool) (q : Route 2) : (guardedStage c q).FootprintSound := by
  apply by_selection
  intro σ
  by_cases ok : guardAccepts c q σ
  · obtain ⟨cut, hp, _⟩ := stage_prepared ok
    refine ⟨_, Segment.ofStmts_footprintSound_of_cta (cta_of q) _,
      rfl, (stage_local ok).trans (prepared_eq rfl hp), ?_⟩
    intro τ mem loc
    have ok' := (stage_stable ok mem loc).1
    rw [(stage_local ok).reads] at mem
    exact (stage_local ok').trans (prepared_move rfl hp mem loc).1
  · refine ⟨_, rejected_sound c q, rfl, ?_, ?_⟩
    · constructor <;> simp [guardedStage, ok]
    · intro τ mem loc
      rw [(guard_failure ok).2.1] at mem
      have bad := mt (guard_congr mem loc).mpr ok
      constructor <;> simp [guardedStage, bad]

theorem guardedNext_local {c : Bool} {q : Route 2} {σ τ : DistState}
    (mem : DistState.AgreesOn ((guardedStage c q).reads σ) σ τ)
    (loc : DistState.SameLocal (agentOf q) σ τ) :
    guardedNext c q σ = guardedNext c q τ := by
  by_cases ok : guardAccepts c q σ
  · obtain ⟨ok', eq⟩ := stage_stable ok mem loc
    simp only [guardedNext, if_pos ok, if_pos ok', eq]
  · obtain ⟨a, b⟩ := guard_next_failure ok mem loc
    exact a.trans b.symm

#axiomsClean guardedStage_sound
#axiomsClean guardedNext_local
#print_trust_assumptions guardedStage_sound
#print_trust_assumptions guardedNext_local

end
end VeriTile.Bench.T04.WholeLaunch
