import bench.dist.tutorials.T01.Proofs.WholeAppendixCorrespondence

/-! Public client instantiating the per-entry (per-CTA and per-slot) whole-run Appendix A
correspondence (`WholeAppendixCorrespondence`) on both `hostState` and a non-constant,
lane-dependent, sign-flipped fixture (`variedFixture`), under both `EQ` and `GE` wait readings
and on both `hostLaunch rd physicalWriter` and `hostLocalLaunch rd physicalWriter`.

**Scope statement:** All theorems instantiated here establish a **per-entry (per-CTA and per-slot)
correspondence** with the geometry-placed Appendix A word scripts, NOT a correspondence of the
global interleaved event sequence across distinct CTAs or physical slots. -/
namespace VeriTile.Tests.T01WholeAppendixCorrespondence
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests ScopeCheckTutorial01 VeriTile.Bench.T01.Fixed
open Execution ConsumerOutput SourceProgress SlotProtocol WholeBridge WholeJudgment
open WholeAppendixCorrespondence

/-- Non-constant, lane-dependent, sign-flipped input fixture: PE 0 carries `(off + 1 : ℝ)` and
PE 1 carries `-(off + 1 : ℝ)`, with queue `-99`, output `0`, and all 64 physical signal words
initialized to natural `0`. -/
private noncomputable def variedFixture : DistState :=
  { hostState with cell := fun p =>
      match p.region.name, p.space with
      | "signal", _ => .of .nat 0
      | "queue", _ => .real (-99 : ℝ)
      | "input", .global 0 => .real ((p.offset + 1 : Nat) : ℝ)
      | "input", .global 1 => .real (-((p.offset + 1 : Nat) : ℝ))
      | _, _ => .real (0 : ℝ) }

private theorem sameLocal_with_cell (s : DistState) (c : Addr → MemCell) (a : Agent) :
    DistState.SameLocal a s { s with cell := c } := by
  cases a <;> rfl

private theorem varied_hostInit : HostInit variedFixture :=
  ⟨rfl, fun q => sameLocal_with_cell hostState _ (ctaAgent q), fun d p => by fin_cases d <;> rfl⟩

private theorem varied_finiteInput (d : Fin 2) (i : PayloadTrace.Item) (k : PayloadTrace.Lane) :
    ∃ v : ℝ, variedFixture.cell (PayloadTrace.inputAddr d i k) = .real v := by
  fin_cases d
  · exact ⟨-(((i.val * tileWidth + k.val + 1 : Nat) : ℝ)), rfl⟩
  · exact ⟨((i.val * tileWidth + k.val + 1 : Nat) : ℝ), rfl⟩

/-- Slot-0 two-generation compatibility with `AppendixProjection` under both `EQ` and `GE`:
the generalized per-slot and per-CTA scripts match `AppendixProjection.source_words`,
`AppendixProjection.related_replay`, and `AppendixProjection.sourcePhase` / `handCount`. -/
theorem slot0_appendix_projection_compat (rd : DL.WaitReading) :
    (slotFullWordScript rd 1 ⟨0, by decide⟩).take 8 =
      AppendixProjection.words
        (ScopeCheckTutorial01.variant .sys .sys
          (ScopeCheckTutorial01.original (AppendixProjection.comparison rd))) ∧
    (AppendixProjection.throughReuse rd Bool.true).map (List.filter (atPhysSlot 1 ⟨0, by decide⟩)) =
      some (((ctaFullWordScript rd (prodCTA 1 ⟨0, by decide⟩)).filter (atPhysSlot 1 ⟨0, by decide⟩)).take 4) ∧
    (AppendixProjection.throughReuse rd Bool.false).map (List.filter (atPhysSlot 1 ⟨0, by decide⟩)) =
      some (((ctaFullWordScript rd (consCTA 1 ⟨0, by decide⟩)).filter (atPhysSlot 1 ⟨0, by decide⟩)).take 4) ∧
    (∃ t, AppendixProjection.joined rd = some t ∧
      AppendixProjection.words t = (slotFullWordScript rd 1 ⟨0, by decide⟩).take 8) ∧
    slotSourcePhase Bool.true ⟨0, by decide⟩ 1 = AppendixProjection.sourcePhase Bool.true 1 ∧
    slotHandCount Bool.false ⟨0, by decide⟩ 9 = AppendixProjection.handCount Bool.false 9 := by
  obtain ⟨t, hjoin, _, hwords⟩ := slot0_compat_related_replay rd
  exact ⟨slot0_prefix_eq_appendix_words rd,
    cta_slot0_compat_source_words rd Bool.true,
    cta_slot0_compat_source_words rd Bool.false,
    ⟨t, hjoin, hwords⟩,
    slotSourcePhase_zero Bool.true 1,
    slotHandCount_zero Bool.false 9⟩

/-- Non-vacuous complete-run witness on `hostLaunch rd physicalWriter` from `hostState`
instantiating per-entry (per-CTA and per-slot) Appendix A correspondence across all 40 CTAs,
all 64 physical signal slots (256 word events / 127 handoffs on slots 0 and 8; 252 word events /
125 handoffs on slot 9), `cg (a)` phase-count projection (64 / 63 generations), and all 8,036
cross-rank `sys`-scope release/acquire handoffs. -/
theorem host_raw_complete_correspondence_client (rd : DL.WaitReading) :
    ∃ cs f,
      Run (hostLaunch rd physicalWriter) ((hostLaunch rd physicalWriter).initial hostState) cs f ∧
      Complete f ∧
      (∀ q : CTA, ctaWordEvents f.trace q = ctaFullWordScript rd q) ∧
      (∀ (d : Fin 2) (p : Fin slots), slotWordEvents f.trace d p = slotFullWordScript rd d p) ∧
      (slotWordEvents f.trace 1 ⟨0, by decide⟩).length = 256 ∧
      (slotWordEvents f.trace 1 ⟨8, by decide⟩).length = 256 ∧
      (slotWordEvents f.trace 1 ⟨9, by decide⟩).length = 252 ∧
      (slotWordEvents f.trace 0 ⟨8, by decide⟩).length = 256 ∧
      (slotWordEvents f.trace 0 ⟨9, by decide⟩).length = 252 ∧
      (∃ sp0, ScopeCheckTutorial01.extract Tutorial01.queue [] (slotWordEvents f.trace 1 ⟨0, by decide⟩) = some sp0 ∧
        scopeConsistent .global sp0 = Bool.true ∧ sp0.length = 127) ∧
      (∃ sp9, ScopeCheckTutorial01.extract Tutorial01.queue [] (slotWordEvents f.trace 1 ⟨9, by decide⟩) = some sp9 ∧
        scopeConsistent .global sp9 = Bool.true ∧ sp9.length = 125) ∧
      slotHandCount Bool.true ⟨8, by decide⟩
        (Counter.value (hostLaunch rd physicalWriter).initialCount f.trace (.phase (ctaOf (prodCTA 1 ⟨8, by decide⟩)) 0)) = 64 ∧
      slotHandCount Bool.false ⟨9, by decide⟩
        (Counter.value (hostLaunch rd physicalWriter).initialCount f.trace (.phase (ctaOf (consCTA 1 ⟨9, by decide⟩)) 0)) = 63 ∧
      ∃ pairs,
        ScopeCheckTutorial01.extract Tutorial01.queue [] f.trace = some pairs ∧
        ScopeCheckTutorial01.extract Tutorial01.queue [] (AppendixProjection.words f.trace) = some pairs ∧
        scopeConsistent .global pairs = Bool.true ∧
        pairs.length = 8036 ∧
        ∀ r ∈ pairs, SyncEdge .global r.cell r.writer r.reader ∧ r.writer.1.rankOf ≠ r.reader.1.rankOf := by
  obtain ⟨cs, f, hrun, hcomp, _⟩ := hostLaunch_completes rd hostInit_hostState
  obtain ⟨hcta, hslot, hphase, hfull⟩ :=
    hostLaunch_complete_appendix_correspondence rd hostInit_hostState hrun hcomp
  obtain ⟨sp0, hsp0_ex, hsp0_sc, hsp0_len, _⟩ := (hslot 1 ⟨0, by decide⟩).2.2 Tutorial01.queue
  obtain ⟨sp9, hsp9_ex, hsp9_sc, hsp9_len, _⟩ := (hslot 1 ⟨9, by decide⟩).2.2 Tutorial01.queue
  obtain ⟨pairs, hp_ex, hp_wex, hp_sc, hp_len, hp_sync⟩ := hfull Tutorial01.queue
  refine ⟨cs, f, hrun, hcomp, hcta, fun d p => (hslot d p).1,
    (hslot 1 ⟨0, by decide⟩).2.1, (hslot 1 ⟨8, by decide⟩).2.1, (hslot 1 ⟨9, by decide⟩).2.1,
    (hslot 0 ⟨8, by decide⟩).2.1, (hslot 0 ⟨9, by decide⟩).2.1,
    ⟨sp0, hsp0_ex, hsp0_sc, hsp0_len⟩, ⟨sp9, hsp9_ex, hsp9_sc, hsp9_len⟩,
    ((hphase 1 ⟨8, by decide⟩).1).trans (by decide), ((hphase 1 ⟨9, by decide⟩).2).trans (by decide),
    pairs, hp_ex, hp_wex, hp_sc, hp_len, hp_sync⟩

/-- Non-vacuous complete-run witness on `hostLocalLaunch rd physicalWriter` from `hostState`
instantiating the lifted per-entry (per-CTA and per-slot) Appendix A correspondence alongside
`Complete` and `¬ DataRace`. -/
theorem host_local_complete_correspondence_client (rd : DL.WaitReading) :
    ∃ cs fL,
      Run (hostLocalLaunch rd physicalWriter) ((hostLocalLaunch rd physicalWriter).initial hostState) cs fL ∧
      Complete fL ∧
      ¬ DataRace (hostLocalLaunch rd physicalWriter) fL.history ∧
      (∀ q : CTA, ctaWordEvents fL.trace q = ctaFullWordScript rd q) ∧
      (∀ (d : Fin 2) (p : Fin slots),
        slotWordEvents fL.trace d p = slotFullWordScript rd d p ∧
        (slotWordEvents fL.trace d p).length = 2 * Generations.terminalValue p.val) ∧
      ∃ pairs,
        ScopeCheckTutorial01.extract Tutorial01.queue [] fL.trace = some pairs ∧
        ScopeCheckTutorial01.extract Tutorial01.queue [] (AppendixProjection.words fL.trace) = some pairs ∧
        scopeConsistent .global pairs = Bool.true ∧
        pairs.length = 8036 ∧
        ∀ r ∈ pairs, SyncEdge .global r.cell r.writer r.reader ∧ r.writer.1.rankOf ≠ r.reader.1.rankOf := by
  obtain ⟨_, hcomp, _⟩ := host_local_judgment rd
  obtain ⟨cs, fL, hrun, hdone, hdrf⟩ := hcomp
  obtain ⟨hcta, hslot, _, hfull⟩ :=
    hostLocal_complete_appendix_correspondence rd hostInit_hostState hrun hdone
  obtain ⟨pairs, hp_ex, hp_wex, hp_sc, hp_len, hp_sync⟩ := hfull Tutorial01.queue
  exact ⟨cs, fL, hrun, hdone, hdrf, hcta, fun d p => ⟨(hslot d p).1, (hslot d p).2.1⟩,
    pairs, hp_ex, hp_wex, hp_sc, hp_len, hp_sync⟩

/-- Non-vacuous complete-run witness on `hostLocalLaunch rd physicalWriter` from the non-constant,
lane-dependent, sign-flipped fixture (`variedFixture`), verifying per-entry Appendix A word-script
correspondence, `8,036` cross-rank `sys`-scope handoffs, and concrete lane-dependent outputs in the
same completed run. -/
theorem varied_local_complete_correspondence_client (rd : DL.WaitReading) :
    ∃ cs fL,
      Run (hostLocalLaunch rd physicalWriter) ((hostLocalLaunch rd physicalWriter).initial variedFixture) cs fL ∧
      Complete fL ∧
      ¬ DataRace (hostLocalLaunch rd physicalWriter) fL.history ∧
      (∀ q : CTA, ctaWordEvents fL.trace q = ctaFullWordScript rd q) ∧
      (∀ (d : Fin 2) (p : Fin slots), slotWordEvents fL.trace d p = slotFullWordScript rd d p) ∧
      fL.mem.cell ⟨.global 1, "output", 0⟩ = .real (1 : ℝ) ∧
      fL.mem.cell ⟨.global 0, "output", 259199⟩ = .real (-259200 : ℝ) ∧
      ∃ pairs,
        ScopeCheckTutorial01.extract ⟨.global 1, "queue", 0⟩ [] fL.trace = some pairs ∧
        ScopeCheckTutorial01.extract ⟨.global 1, "queue", 0⟩ [] (AppendixProjection.words fL.trace) = some pairs ∧
        scopeConsistent .global pairs = Bool.true ∧
        pairs.length = 8036 ∧
        ∀ r ∈ pairs, SyncEdge .global r.cell r.writer r.reader ∧ r.writer.1.rankOf ≠ r.reader.1.rankOf := by
  obtain ⟨himpl, hcomp, _⟩ := hostLocal_judgment rd varied_hostInit varied_finiteInput
  obtain ⟨cs, fL, hrun, hdone, hdrf⟩ := hcomp
  obtain ⟨hout, _⟩ := himpl.2 cs fL hrun hdone
  obtain ⟨hcta, hslot, _, hfull⟩ :=
    hostLocal_complete_appendix_correspondence rd varied_hostInit hrun hdone
  obtain ⟨pairs, hp_ex, hp_wex, hp_sc, hp_len, hp_sync⟩ := hfull ⟨.global 1, "queue", 0⟩
  refine ⟨cs, fL, hrun, hdone, hdrf, hcta, fun d p => (hslot d p).1, ?_, ?_,
    pairs, hp_ex, hp_wex, hp_sc, hp_len, hp_sync⟩
  · have h := hout 1 ⟨0, by decide⟩ ⟨0, by decide⟩
    simpa [variedFixture, tileWidth] using h
  · have h := hout 0 ⟨2024, by decide⟩ ⟨127, by decide⟩
    simpa [variedFixture, tileWidth] using h.trans (by simp [variedFixture, tileWidth]; norm_num)

/-- Explicit instantiations for both wait readings (`EQ` and `GE`) across both fixtures and
both launches (`hostLaunch` and `hostLocalLaunch`), plus prefix correspondence on `hostLocalLaunch`. -/
theorem eq_and_ge_correspondence_clients :
    (∀ cs fL,
      Run (hostLocalLaunch .eq physicalWriter) ((hostLocalLaunch .eq physicalWriter).initial hostState) cs fL →
      ∃ ph, (∀ q, ctaWordEvents fL.trace q = ctaWordScript .eq q (ph q)) ∧
        (∀ d p, slotWordEvents fL.trace d p = slotWordScript .eq d p (gridOf ph (d, p.val)))) ∧
    (∀ cs fL,
      Run (hostLocalLaunch .ge physicalWriter) ((hostLocalLaunch .ge physicalWriter).initial variedFixture) cs fL →
      ∃ ph, (∀ q, ctaWordEvents fL.trace q = ctaWordScript .ge q (ph q)) ∧
        (∀ d p, slotWordEvents fL.trace d p = slotWordScript .ge d p (gridOf ph (d, p.val)))) ∧
    (∃ cs fL, Run (hostLocalLaunch .eq physicalWriter) ((hostLocalLaunch .eq physicalWriter).initial hostState) cs fL ∧ Complete fL) ∧
    (∃ cs fL, Run (hostLocalLaunch .ge physicalWriter) ((hostLocalLaunch .ge physicalWriter).initial hostState) cs fL ∧ Complete fL) ∧
    (∃ cs fL, Run (hostLocalLaunch .eq physicalWriter) ((hostLocalLaunch .eq physicalWriter).initial variedFixture) cs fL ∧ Complete fL) ∧
    (∃ cs fL, Run (hostLocalLaunch .ge physicalWriter) ((hostLocalLaunch .ge physicalWriter).initial variedFixture) cs fL ∧ Complete fL) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro cs fL hrun
    obtain ⟨ph, hcta, hslot, _, _⟩ := hostLocal_prefix_appendix_correspondence .eq hostInit_hostState hrun
    exact ⟨ph, hcta, fun d p => (hslot d p).1⟩
  · intro cs fL hrun
    obtain ⟨ph, hcta, hslot, _, _⟩ := hostLocal_prefix_appendix_correspondence .ge varied_hostInit hrun
    exact ⟨ph, hcta, fun d p => (hslot d p).1⟩
  · obtain ⟨cs, fL, hrun, hdone, _⟩ := host_local_complete_correspondence_client .eq
    exact ⟨cs, fL, hrun, hdone⟩
  · obtain ⟨cs, fL, hrun, hdone, _⟩ := host_local_complete_correspondence_client .ge
    exact ⟨cs, fL, hrun, hdone⟩
  · obtain ⟨cs, fL, hrun, hdone, _⟩ := varied_local_complete_correspondence_client .eq
    exact ⟨cs, fL, hrun, hdone⟩
  · obtain ⟨cs, fL, hrun, hdone, _⟩ := varied_local_complete_correspondence_client .ge
    exact ⟨cs, fL, hrun, hdone⟩

#axiomsClean slot0_appendix_projection_compat
#axiomsClean host_raw_complete_correspondence_client
#axiomsClean host_local_complete_correspondence_client
#axiomsClean varied_local_complete_correspondence_client
#axiomsClean eq_and_ge_correspondence_clients

#print_trust_assumptions slot0_appendix_projection_compat
#print_trust_assumptions host_raw_complete_correspondence_client
#print_trust_assumptions host_local_complete_correspondence_client
#print_trust_assumptions varied_local_complete_correspondence_client
#print_trust_assumptions eq_and_ge_correspondence_clients

end VeriTile.Tests.T01WholeAppendixCorrespondence
