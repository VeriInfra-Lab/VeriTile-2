import bench.dist.tutorials.T03.Proofs.K4Grid
import bench.dist.tutorials.T02.Correct

/-! Concrete 4-rank (2 nodes × 2 local ranks) × 2-byte client for the full K4 grid
(`K4Grid.lean`). Exercises all 4 cross-node NBI push CTAs + 4 intra-node direct blocking
put CTAs + 4 intra-node relay CTAs (with thread-0 `EQ 11` wait + CTA `__syncthreads()`
phase barrier + blocking put) + 4 waiting parent CTAs + waiting lanes in ONE `Dist.Launch`,
at both `numThreads = 4` (32/32 actors individually source-extracted by
`source_k4_every_actor_4`) and K4's pinned `numThreads = 1024` (`num_warps = 32`,
4112 actors in the launch; source extraction covers 33/4112 actors: all 16 CTAs,
lanes `0..3` on every rank via `source_k4_wait_lanes_1024`, and PE3 lane 1023 via
`Waiting.k4_high_lane`), under both `.global` and `.ownRank` NVSHMEM visibility. -/

namespace VeriTile.Tests.Tutorial03K4Grid
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T03 VeriTile.Bench.T03.K4Grid
open VeriTile.Dist.Frontend.RegionHandoff
noncomputable section

private abbrev writer : CellWrites := VeriTile.Bench.T02.RouteB.Example.writer

/-- Eight distinct signed bytes across all 4 ranks (including `-128`, `-9`, `-1`, `127`). -/
def fixtureValues : Fin 4 → Fin 2 → Byte
  | ⟨0, _⟩, ⟨0, _⟩ => ⟨128, by decide⟩   -- -128
  | ⟨0, _⟩, ⟨1, _⟩ => ⟨247, by decide⟩   -- -9
  | ⟨1, _⟩, ⟨0, _⟩ => ⟨37,  by decide⟩   -- 37
  | ⟨1, _⟩, ⟨1, _⟩ => ⟨127, by decide⟩   -- 127
  | ⟨2, _⟩, ⟨0, _⟩ => ⟨255, by decide⟩   -- -1
  | ⟨2, _⟩, ⟨1, _⟩ => ⟨64,  by decide⟩   -- 64
  | ⟨3, _⟩, ⟨0, _⟩ => ⟨200, by decide⟩   -- -56
  | ⟨3, _⟩, ⟨1, _⟩ => ⟨23,  by decide⟩   -- 23

/-- Initial 4-rank distributed state:
- each rank's own 2-byte slice holds `fixtureValues`;
- every remote slice holds stale sentinel `88`;
- untouched neighbor `byteAt 1 8` holds `61`;
- peer flags start at `0` (ranks 0–2) and stale `30` (rank 3), all `≠ 11`;
- all 4 waiting CTA A14 entry/exit words start at `0`. -/
def fixtureMem : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p :=
    if p = byteAt 1 8 then .of .int 61
    else match p.space with
    | .global r =>
        if p.region = "buf" then
          if hr : r < 4 then
            if p.offset = r * 2 then byteCell (fixtureValues ⟨r, hr⟩ 0)
            else if p.offset = r * 2 + 1 then byteCell (fixtureValues ⟨r, hr⟩ 1)
            else .of .int 88
          else .of .int 88
        else if p.region = "flag" then
          .of .nat (if r = 3 then 30 else 0)
        else .of .nat 0
    | _ => .of .nat 0

/-- Before execution, the initial state is not already the S7 allgather result
(PE1's copy of PE2's byte 0 — which arrives via the 2-hop relay PE2 → PE0 → PE1 —
starts at stale sentinel `88 ≠ -1`). -/
theorem fixture_not_result : ¬ Result fixtureValues fixtureMem := by
  intro h
  have h12 := h 1 2 0
  rw [allGather_apply] at h12
  simp [fixtureMem, fixtureValues, byteAt, tensor, signedByte, MemCell.readAs, MemCell.of] at h12
  norm_num at h12

theorem fixture_initK4 : InitK4 fixtureMem where
  flags dst src _ := by
    fin_cases dst
    · exact ⟨0, by simp [fixtureMem, signalAt, byteAt, MemCell.readAs, MemCell.of], by decide⟩
    · exact ⟨0, by simp [fixtureMem, signalAt, byteAt, MemCell.readAs, MemCell.of], by decide⟩
    · exact ⟨0, by simp [fixtureMem, signalAt, byteAt, MemCell.readAs, MemCell.of], by decide⟩
    · exact ⟨30, by simp [fixtureMem, signalAt, byteAt, MemCell.readAs, MemCell.of], by decide⟩
  entries r := by simp [fixtureMem, perCta, byteAt, MemCell.readAs, MemCell.of]
  exits r := by simp [fixtureMem, perCta, byteAt, MemCell.readAs, MemCell.of]

theorem fixture_inputs : Inputs fixtureValues fixtureMem := by
  intro r b
  fin_cases r <;> fin_cases b <;> rfl

private theorem neighbor_unwritten : ¬ WrittenByK4 (byteAt 1 8) := by
  rintro (⟨dst, src, b, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, h | h⟩)
  · simp [byteAt] at h; omega
  · simp [byteAt, signalAt] at h
  · simp [byteAt, perCta] at h
  · simp [byteAt, perCta] at h

/-- Full K4 grid judgment at `numThreads = 4`, `.global` reach (all 32/32 active actors
individually source-extracted by `source_k4_every_actor_4`). -/
theorem k4_grid_4_global :
    ImplementsAll (k4Launch 4 .global writer) fixtureMem
      (fun f =>
        Result fixtureValues f.mem ∧
        (∀ (dst src : Fin 4), src ≠ dst → f.mem.cell (signalAt dst src) = .of .nat 11) ∧
        (∀ (r : Fin 4), (f.mem.cell (perCta.entry (waitCtaId r))).readAs .nat = some 1 ∧
          (f.mem.cell (perCta.exit (waitCtaId r))).readAs .nat = some 4) ∧
        (∀ (r : Fin 4), Counter.value (k4Launch 4 .global writer).initialCount f.trace (relayPhase r) = 1) ∧
        (∀ p, ¬ WrittenByK4 p → f.mem.cell p = fixtureMem.cell p) ∧
        K4GlobalHB 4 .global writer f.history) ∧
    Completes (k4Launch 4 .global writer) fixtureMem ∧
    CanCompleteFromEveryPrefix (k4Launch 4 .global writer) fixtureMem :=
  ⟨k4_implementsAll 4 (le_refl _) .global writer fixtureMem fixture_initK4 fixtureValues fixture_inputs,
   k4_completes 4 (le_refl _) .global writer fixtureMem fixture_initK4,
   k4_canCompleteFromEveryPrefix 4 (le_refl _) .global writer fixtureMem fixture_initK4⟩

/-- Full K4 grid judgment at K4's pinned `numThreads = 1024` (`num_warps = 32`, 4112 actors)
under stronger `.ownRank` visibility. -/
theorem k4_grid_1024_ownRank :
    ImplementsAll (k4Launch 1024 .ownRank writer) fixtureMem
      (fun f =>
        Result fixtureValues f.mem ∧
        (∀ (dst src : Fin 4), src ≠ dst → f.mem.cell (signalAt dst src) = .of .nat 11) ∧
        (∀ (r : Fin 4), (f.mem.cell (perCta.entry (waitCtaId r))).readAs .nat = some 1 ∧
          (f.mem.cell (perCta.exit (waitCtaId r))).readAs .nat = some 1024) ∧
        (∀ (r : Fin 4), Counter.value (k4Launch 1024 .ownRank writer).initialCount f.trace (relayPhase r) = 1) ∧
        (∀ p, ¬ WrittenByK4 p → f.mem.cell p = fixtureMem.cell p) ∧
        K4GlobalHB 1024 .ownRank writer f.history) ∧
    Completes (k4Launch 1024 .ownRank writer) fixtureMem ∧
    CanCompleteFromEveryPrefix (k4Launch 1024 .ownRank writer) fixtureMem :=
  ⟨k4_implementsAll 1024 (by decide) .ownRank writer fixtureMem fixture_initK4 fixtureValues fixture_inputs,
   k4_completes 1024 (by decide) .ownRank writer fixtureMem fixture_initK4,
   k4_canCompleteFromEveryPrefix 1024 (by decide) .ownRank writer fixtureMem fixture_initK4⟩

/-- Concrete signed S7 readback across all 4 ranks × all 4 segments × 2 bytes,
plus frame preservation on untouched neighbor `byteAt 1 8 = 61`,
plus the full 2-hop relay ordering chain for segment 2 (`PE2 → PE0 → PE1`)
including the relay CTA's `__syncthreads()` `RoundEdge` on `relayPhase 0`. -/
theorem k4_grid_concrete_readback :
    ∃ sched f,
      Run (k4Launch 1024 .ownRank writer) ((k4Launch 1024 .ownRank writer).initial fixtureMem) sched f ∧
      Complete f ∧
      ¬ DataRace (k4Launch 1024 .ownRank writer) f.history ∧
      (∀ d : Fin 4,
        (f.mem.cell (byteAt d 0)).readAs .int = some (-128) ∧
        (f.mem.cell (byteAt d 1)).readAs .int = some (-9) ∧
        (f.mem.cell (byteAt d 2)).readAs .int = some 37 ∧
        (f.mem.cell (byteAt d 3)).readAs .int = some 127 ∧
        (f.mem.cell (byteAt d 4)).readAs .int = some (-1) ∧
        (f.mem.cell (byteAt d 5)).readAs .int = some 64 ∧
        (f.mem.cell (byteAt d 6)).readAs .int = some (-56) ∧
        (f.mem.cell (byteAt d 7)).readAs .int = some 23) ∧
      f.mem.cell (byteAt 1 8) = .of .int 61 ∧
      ∃ (iNbiInit iNbiDeliv iRelayWait iRelayArr iRelayBar iRelayInit iRelayDeliv iRecvPoll iRecvLexit iRecvCexit : Nat),
        iNbiInit < iNbiDeliv ∧ iNbiDeliv < iRelayWait ∧ iRelayWait < iRelayArr ∧
        iRelayArr < iRelayBar ∧ iRelayBar < iRelayInit ∧ iRelayInit < iRelayDeliv ∧
        iRelayDeliv < iRecvPoll ∧ iRecvPoll < iRecvLexit ∧ iRecvLexit < iRecvCexit ∧
        HB (k4Launch 1024 .ownRank writer) f.history (byteAt 0 4) iNbiInit iRelayInit ∧
        RoundEdge (k4Launch 1024 .ownRank writer) f.history (byteAt 0 4) iRelayArr iRelayBar ∧
        HB (k4Launch 1024 .ownRank writer) f.history (byteAt 1 4) iRelayInit iRecvCexit := by
  obtain ⟨hImpl, ⟨sched, f, run, done_, hNoRace⟩, _⟩ := k4_grid_1024_ownRank
  obtain ⟨hRes, _, _, _, hFrame, _, hRelayHB⟩ := hImpl.2 sched f run done_
  have hRead : ∀ (d r : Fin 4) (b : Fin 2),
      (f.mem.cell (byteAt d (r.val * 2 + b.val))).readAs .int = some (signedByte (fixtureValues r b)) := by
    intro d r b
    have hr := hRes d r b
    rw [allGather_apply] at hr
    cases hcell : (f.mem.cell (byteAt d (r.val * 2 + b.val))).readAs .int with
    | none => simp [hcell] at hr
    | some z =>
      simp [hcell, tensor] at hr
      exact congrArg some (Int.cast_injective hr)
  obtain ⟨iNI, iND, iRW, iRA, iRB, iRI, iRD, iRP, iRL, iRC,
    h1, h2, h3, h4, h5, h6, h7, h8, h9,
    _, _, _, _, _, _, _, _, _, _, hHBs⟩ := hRelayHB 0
  obtain ⟨⟨_, _, _, hRound, _, hHop1⟩, ⟨_, _, _, hHop2⟩⟩ := hHBs 0
  refine ⟨sched, f, run, done_, hNoRace, ?_, (hFrame _ neighbor_unwritten).trans rfl,
    iNI, iND, iRW, iRA, iRB, iRI, iRD, iRP, iRL, iRC,
    h1, h2, h3, h4, h5, h6, h7, h8, h9, hHop1, hRound, hHop2⟩
  intro d
  exact ⟨hRead d 0 0, hRead d 0 1, hRead d 1 0, hRead d 1 1,
         hRead d 2 0, hRead d 2 1, hRead d 3 0, hRead d 3 1⟩

#axiomsClean fixture_not_result
#axiomsClean k4_grid_4_global
#axiomsClean k4_grid_1024_ownRank
#axiomsClean k4_grid_concrete_readback
#print_trust_assumptions k4_grid_4_global
#print_trust_assumptions k4_grid_1024_ownRank
#print_trust_assumptions k4_grid_concrete_readback

end
end VeriTile.Tests.Tutorial03K4Grid
