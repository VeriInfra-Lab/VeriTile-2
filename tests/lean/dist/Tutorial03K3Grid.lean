import bench.dist.tutorials.T03.Proofs.K3Grid
import bench.dist.tutorials.T02.Correct

/-! Concrete 4-rank × 2-byte client for the full K3 grid (`K3Grid.lean`).
Exercises all 12 peer sender CTAs + 4 waiting parent CTAs + waiting lanes in one
`Dist.Launch` at both `numThreads = 4` (32/32 actors individually source-extracted
by `source_k3_every_actor_4`) and K3's pinned `numThreads = 128` (528 actors in
the launch; source extraction covers 156/528 actors: all 12 senders, all 4 parents,
lanes `0..3` on every rank via `source_k3_wait_lanes_128`, and PE0's lanes `4..127`
via `WaitingCta.source_lanes`), under both `.global` and `.ownRank` NVSHMEM
visibility. -/

namespace VeriTile.Tests.Tutorial03K3Grid
open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.T03 VeriTile.Bench.T03.K3Grid
open VeriTile.Dist.Frontend.RegionHandoff
noncomputable section

private abbrev writer : CellWrites := VeriTile.Bench.T02.RouteB.Example.writer

/-- Eight distinct signed bytes across all 4 ranks (including `-128`, `-7`, `-1`, `127`). -/
def fixtureValues : Fin 4 → Fin 2 → Byte
  | ⟨0, _⟩, ⟨0, _⟩ => ⟨128, by decide⟩   -- -128
  | ⟨0, _⟩, ⟨1, _⟩ => ⟨249, by decide⟩   -- -7
  | ⟨1, _⟩, ⟨0, _⟩ => ⟨42,  by decide⟩   -- 42
  | ⟨1, _⟩, ⟨1, _⟩ => ⟨127, by decide⟩   -- 127
  | ⟨2, _⟩, ⟨0, _⟩ => ⟨255, by decide⟩   -- -1
  | ⟨2, _⟩, ⟨1, _⟩ => ⟨55,  by decide⟩   -- 55
  | ⟨3, _⟩, ⟨0, _⟩ => ⟨214, by decide⟩   -- -42
  | ⟨3, _⟩, ⟨1, _⟩ => ⟨19,  by decide⟩   -- 19

/-- Initial 4-rank distributed state:
- each rank's own 2-byte slice holds `fixtureValues`;
- every remote slice holds stale sentinel `90`;
- untouched neighbor `byteAt 0 8` holds `77`;
- peer flags start at `0` (ranks 0–2) and stale `24` (rank 3), all `≠ 11`;
- all 4 waiting CTA A14 entry/exit words start at `0`. -/
def fixtureMem : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p :=
    if p = byteAt 0 8 then .of .int 77
    else match p.space with
    | .global r =>
        if p.region = "buf" then
          if hr : r < 4 then
            if p.offset = r * 2 then byteCell (fixtureValues ⟨r, hr⟩ 0)
            else if p.offset = r * 2 + 1 then byteCell (fixtureValues ⟨r, hr⟩ 1)
            else .of .int 90
          else .of .int 90
        else if p.region = "flag" then
          .of .nat (if r = 3 then 24 else 0)
        else .of .nat 0
    | _ => .of .nat 0

/-- Before execution, the initial state is not already the S7 allgather result
(PE1's copy of PE0's byte 0 holds sentinel `90 ≠ -128`). -/
theorem fixture_not_result : ¬ Result fixtureValues fixtureMem := by
  intro h
  have h10 := h 1 0 0
  rw [allGather_apply] at h10
  simp [fixtureMem, fixtureValues, byteAt, tensor, signedByte, MemCell.readAs, MemCell.of] at h10
  norm_num at h10

theorem fixture_initK3 : InitK3 fixtureMem where
  flags dst src _ := by
    fin_cases dst
    · exact ⟨0, by simp [fixtureMem, signalAt, byteAt, MemCell.readAs, MemCell.of], by decide⟩
    · exact ⟨0, by simp [fixtureMem, signalAt, byteAt, MemCell.readAs, MemCell.of], by decide⟩
    · exact ⟨0, by simp [fixtureMem, signalAt, byteAt, MemCell.readAs, MemCell.of], by decide⟩
    · exact ⟨24, by simp [fixtureMem, signalAt, byteAt, MemCell.readAs, MemCell.of], by decide⟩
  entries r := by simp [fixtureMem, perCta, byteAt, MemCell.readAs, MemCell.of]
  exits r := by simp [fixtureMem, perCta, byteAt, MemCell.readAs, MemCell.of]

theorem fixture_inputs : Inputs fixtureValues fixtureMem := by
  intro r b
  fin_cases r <;> fin_cases b <;> rfl

private theorem neighbor_unwritten : ¬ WrittenByK3 (byteAt 0 8) := by
  rintro (⟨dst, src, b, _, h⟩ | ⟨_, _, _, h⟩ | ⟨_, h | h⟩)
  · simp [byteAt] at h; omega
  · simp [byteAt, signalAt] at h
  · simp [byteAt, perCta] at h
  · simp [byteAt, perCta] at h

/-- Full K3 grid judgment at `numThreads = 4`, `.global` reach (all 32/32 active actors
individually source-extracted by `source_k3_every_actor_4`). -/
theorem k3_grid_4_global :
    ImplementsAll (k3Launch 4 .global writer) fixtureMem
      (fun f =>
        Result fixtureValues f.mem ∧
        (∀ (dst src : Fin 4), src ≠ dst → f.mem.cell (signalAt dst src) = .of .nat 11) ∧
        (∀ (r : Fin 4), (f.mem.cell (perCta.entry (waitCtaId r))).readAs .nat = some 1 ∧
          (f.mem.cell (perCta.exit (waitCtaId r))).readAs .nat = some 4) ∧
        (∀ p, ¬ WrittenByK3 p → f.mem.cell p = fixtureMem.cell p) ∧
        K3GlobalHB 4 .global writer f.history) ∧
    Completes (k3Launch 4 .global writer) fixtureMem ∧
    CanCompleteFromEveryPrefix (k3Launch 4 .global writer) fixtureMem :=
  ⟨k3_implementsAll 4 (le_refl _) .global writer fixtureMem fixture_initK3 fixtureValues fixture_inputs,
   k3_completes 4 (le_refl _) .global writer fixtureMem fixture_initK3,
   k3_canCompleteFromEveryPrefix 4 (le_refl _) .global writer fixtureMem fixture_initK3⟩

/-- Full K3 grid judgment at K3's pinned `numThreads = 128` (528 actors) under stronger
`.ownRank` visibility. -/
theorem k3_grid_128_ownRank :
    ImplementsAll (k3Launch 128 .ownRank writer) fixtureMem
      (fun f =>
        Result fixtureValues f.mem ∧
        (∀ (dst src : Fin 4), src ≠ dst → f.mem.cell (signalAt dst src) = .of .nat 11) ∧
        (∀ (r : Fin 4), (f.mem.cell (perCta.entry (waitCtaId r))).readAs .nat = some 1 ∧
          (f.mem.cell (perCta.exit (waitCtaId r))).readAs .nat = some 128) ∧
        (∀ p, ¬ WrittenByK3 p → f.mem.cell p = fixtureMem.cell p) ∧
        K3GlobalHB 128 .ownRank writer f.history) ∧
    Completes (k3Launch 128 .ownRank writer) fixtureMem ∧
    CanCompleteFromEveryPrefix (k3Launch 128 .ownRank writer) fixtureMem :=
  ⟨k3_implementsAll 128 (by decide) .ownRank writer fixtureMem fixture_initK3 fixtureValues fixture_inputs,
   k3_completes 128 (by decide) .ownRank writer fixtureMem fixture_initK3,
   k3_canCompleteFromEveryPrefix 128 (by decide) .ownRank writer fixtureMem fixture_initK3⟩

/-- Concrete signed S7 readback across all 4 ranks × all 4 segments × 2 bytes,
plus frame preservation on untouched neighbor `byteAt 0 8 = 77` and cross-rank HB
from PE2's delivery to PE0's peer wait and CTA exit, witnessed on a race-free completed run. -/
theorem k3_grid_concrete_readback :
    ∃ sched f,
      Run (k3Launch 128 .ownRank writer) ((k3Launch 128 .ownRank writer).initial fixtureMem) sched f ∧
      Complete f ∧
      ¬ DataRace (k3Launch 128 .ownRank writer) f.history ∧
      (∀ d : Fin 4,
        (f.mem.cell (byteAt d 0)).readAs .int = some (-128) ∧
        (f.mem.cell (byteAt d 1)).readAs .int = some (-7) ∧
        (f.mem.cell (byteAt d 2)).readAs .int = some 42 ∧
        (f.mem.cell (byteAt d 3)).readAs .int = some 127 ∧
        (f.mem.cell (byteAt d 4)).readAs .int = some (-1) ∧
        (f.mem.cell (byteAt d 5)).readAs .int = some 55 ∧
        (f.mem.cell (byteAt d 6)).readAs .int = some (-42) ∧
        (f.mem.cell (byteAt d 7)).readAs .int = some 19) ∧
      f.mem.cell (byteAt 0 8) = .of .int 77 ∧
      ∃ iDeliv iPoll iLexit iCexit start,
        iDeliv < iPoll ∧ iPoll < iLexit ∧ iLexit < iCexit ∧
        HB (k3Launch 128 .ownRank writer) f.history (byteAt 0 4) iDeliv iPoll ∧
        HB (k3Launch 128 .ownRank writer) f.history (byteAt 0 4) iDeliv iCexit ∧
        f.history[iDeliv]? = some (.delivered (senderCta 2 0) (k3Put 2 0) start) := by
  obtain ⟨hImpl, ⟨sched, f, run, done_, hNoRace⟩, _⟩ := k3_grid_128_ownRank
  obtain ⟨hRes, _, _, hFrame, hHB⟩ := hImpl.2 sched f run done_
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
  obtain ⟨iD, iP, iL, iC, st, h1, h2, h3, hD, _, _, _, hHBs⟩ := hHB 0 2 (by decide)
  refine ⟨sched, f, run, done_, hNoRace, ?_, (hFrame _ neighbor_unwritten).trans rfl,
    iD, iP, iL, iC, st, h1, h2, h3, (hHBs 0).1, (hHBs 0).2, hD⟩
  intro d
  exact ⟨hRead d 0 0, hRead d 0 1, hRead d 1 0, hRead d 1 1,
         hRead d 2 0, hRead d 2 1, hRead d 3 0, hRead d 3 1⟩

#axiomsClean fixture_not_result
#axiomsClean k3_grid_4_global
#axiomsClean k3_grid_128_ownRank
#axiomsClean k3_grid_concrete_readback
#print_trust_assumptions k3_grid_4_global
#print_trust_assumptions k3_grid_128_ownRank
#print_trust_assumptions k3_grid_concrete_readback

end
end VeriTile.Tests.Tutorial03K3Grid
