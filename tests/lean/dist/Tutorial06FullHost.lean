import bench.dist.tutorials.T06.Proofs.FullHostDRF
import bench.dist.tutorials.T06.Proofs.FullHostNegative
import tests.lean.dist.FetchAddObservation

/-!
Public client for the T06 single-scheduler full-host proof (`FullHost.launch`)
and both single-synchronization-deletion negative counterexamples on the full
host transcription (`eraseK11Acquire` and `eraseWorldBarrier`).
-/
namespace VeriTile.Tests.T06FullHost

open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T05.BF16 VeriTile.Bench.T06
open VeriTile.Bench.T06.FullHost VeriTile.Bench.T06.FullHostNegative
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ## 1. Concrete inputs and exactness proofs -/

private theorem sample_finite (q r : Fin 4) :
    (sampleInputs q r).toRat? = some (sampleValues q r) := by
  fin_cases q <;> fin_cases r <;> decide +kernel

private theorem sample_inner : SignedOutputs.LocalExact sampleValues := by
  intro r n
  fin_cases r <;> fin_cases n <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

private theorem sample_outer : SignedOutputs.NodeExact sampleValues := by
  intro r
  fin_cases r <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

private theorem sample_result_eq (r : Fin 4) :
    (SignedOutputs.result sampleInputs r).toRat? = some (10 : Rat) := by
  fin_cases r <;> decide +kernel

/-- Perturbed input: change sender 3's contribution to destination 0 from 4 to 10,
shifting destination 0's exact reduce-scatter sum from 10 to 16 while leaving
destinations 1, 2, 3 at 10. -/
private def perturbedValues (q r : Fin 4) : Rat :=
  if q = 3 ∧ r = 0 then 10 else sampleValues q r

private def perturbedInputs : LocalReduction.Inputs :=
  fun q r => FP.round .bf16 .ieeeValue (perturbedValues q r)

private theorem perturbed_finite (q r : Fin 4) :
    (perturbedInputs q r).toRat? = some (perturbedValues q r) := by
  fin_cases q <;> fin_cases r <;> decide +kernel

private theorem perturbed_inner : SignedOutputs.LocalExact perturbedValues := by
  intro r n
  fin_cases r <;> fin_cases n <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

private theorem perturbed_outer : SignedOutputs.NodeExact perturbedValues := by
  intro r
  fin_cases r <;> constructor
  all_goals first | trivial | (intro z; cases z <;> decide +kernel)

private theorem perturbed_result_eq (r : Fin 4) :
    (SignedOutputs.result perturbedInputs r).toRat? =
      some (if r = 0 then (16 : Rat) else (10 : Rat)) := by
  fin_cases r <;> decide +kernel

/-! ## 2. Single-scheduler full-host judgment on concrete and perturbed inputs -/

/-- On both compiled dispatches (`tma = false` and `tma = true`), every
interleaving of the single-scheduler full T06 launch `FullHost.launch` starting
from `sampleInputs` is sound, data-race-free, fault-free, deadlock-free, and
writes the exact signed S7 value `10` at all four PE outputs while resetting
all eight reused K11 flags to zero. -/
theorem full_host_sample_s7 (tma : Bool) :
    let l := FullHost.launch tma putCellWrites
    let init := FullHost.setup sampleInputs bf16ZeroAmbient
    ImplementsAll l init
      (fun f => (∀ r : Fin 4,
          SignedOutputs.observation f r = some (SignedOutputs.reference sampleValues r) ∧
          (readBF16 (f.mem.cell (FinalFour.output r))).bind FP.Value.toRat? = some (10 : Rat)) ∧
        SerialCopy.flagsZero f.mem) ∧
    CanCompleteFromEveryPrefix l init ∧
    Completes l init := by
  obtain ⟨⟨hsafe, hpost⟩, hlive, hcomp⟩ :=
    full_s7 tma sampleInputs putCellWrites bf16ZeroAmbient sampleValues sample_finite sample_inner sample_outer
  have hraw := (full_judgment tma sampleInputs putCellWrites bf16ZeroAmbient).1.2
  refine ⟨⟨hsafe, fun sched f run done_ => ?_⟩, hlive, hcomp⟩
  obtain ⟨hs7, hflags⟩ := hpost sched f run done_
  obtain ⟨hword, _⟩ := hraw sched f run done_
  refine ⟨fun r => ⟨hs7 r, ?_⟩, hflags⟩
  rw [hword r, Option.bind_some, sample_result_eq r]

/-- Input-sensitivity check: perturbing sender 3's input for destination 0 from
`4` to `10` changes destination 0's output across every completed schedule of
`FullHost.launch` from `10` to `16` while leaving destinations 1, 2, 3 at `10`. -/
theorem full_host_perturbed_s7 (tma : Bool) :
    let l := FullHost.launch tma putCellWrites
    let init := FullHost.setup perturbedInputs bf16ZeroAmbient
    ImplementsAll l init
      (fun f => (∀ r : Fin 4,
          SignedOutputs.observation f r = some (SignedOutputs.reference perturbedValues r) ∧
          (readBF16 (f.mem.cell (FinalFour.output r))).bind FP.Value.toRat? =
            some (if r = 0 then (16 : Rat) else (10 : Rat))) ∧
        SerialCopy.flagsZero f.mem) ∧
    CanCompleteFromEveryPrefix l init ∧
    Completes l init := by
  obtain ⟨⟨hsafe, hpost⟩, hlive, hcomp⟩ :=
    full_s7 tma perturbedInputs putCellWrites bf16ZeroAmbient
      perturbedValues perturbed_finite perturbed_inner perturbed_outer
  have hraw := (full_judgment tma perturbedInputs putCellWrites bf16ZeroAmbient).1.2
  refine ⟨⟨hsafe, fun sched f run done_ => ?_⟩, hlive, hcomp⟩
  obtain ⟨hs7, hflags⟩ := hpost sched f run done_
  obtain ⟨hword, _⟩ := hraw sched f run done_
  refine ⟨fun r => ⟨hs7 r, ?_⟩, hflags⟩
  rw [hword r, Option.bind_some, perturbed_result_eq r]

/-- Native K11 source-cursor correspondence across all 4 ranks × 2 epochs × 128 lanes
inside `FullHost.launch`. -/
theorem full_host_k11_source_match (r : Fin 4) (e : Fin 2) (t : Fin 128) :
    letI : NativeSite.Placement := ⟨LocalReduction.node r⟩
    (NativeBank.issuedGroups (LocalReduction.localRank r) t).map
        (List.map (retargetGroup (k11Cta r e))) =
      some (k11BodyGroups r e t) :=
  k11_matches_source r e t

/-! ## 3. Non-trivial cross-node interleaved prefix extending to exact S7 completion -/

/-- Concrete interleaved execution on `FullHost.launch`: `mainHost 0` (Node 0)
runs its round-0 scatter segment, interleaved directly with `mainHost 2` (Node 1)
running its round-0 scatter segment before any K11 lane executes. Deadlock-freedom
(`full_deadlock_free`) extends this interleaved prefix to a race-free completed
execution whose physical outputs match exact S7 (`10` at every rank). -/
theorem full_host_interleaved_prefix_completes (tma : Bool) :
    let l := FullHost.launch tma putCellWrites
    let init := FullHost.setup sampleInputs bf16ZeroAmbient
    ∃ mid rest f,
      Run l (l.initial init) [.agent (mainHost 0), .agent (mainHost 2)] mid ∧
      mid.pc (mainHost 0) = some (.waiting (relEm (mainHost 0) (k11Start 0 0)) [] (fun _ => 1)) ∧
      mid.pc (mainHost 2) = some (.waiting (relEm (mainHost 2) (k11Start 2 0)) [] (fun _ => 1)) ∧
      Run l mid rest f ∧ Complete f ∧ ¬ DataRace l f.history ∧
      (∀ r : Fin 4,
        SignedOutputs.observation f r = some (SignedOutputs.reference sampleValues r) ∧
        (readBF16 (f.mem.cell (FinalFour.output r))).bind FP.Value.toRat? = some (10 : Rat)) ∧
      SerialCopy.flagsZero f.mem := by
  let l := FullHost.launch tma putCellWrites
  let init := FullHost.setup sampleInputs bf16ZeroAmbient
  let s0 := l.initial init
  have hro0 : roleOf (mainHost 0) = some (.main 0) := roleOf_agentOf (.main 0)
  have hro2 : roleOf (mainHost 2) = some (.main 2) := roleOf_agentOf (.main 2)
  have hpc0 : s0.pc (mainHost 0) = some (.ready 0) := by
    simp [s0, Launch.initial, l, FullHost.launch, hro0]
  have hpc2_0 : s0.pc (mainHost 2) = some (.ready 0) := by
    simp [s0, Launch.initial, l, FullHost.launch, hro2]
  have hseg0 : (l.program (mainHost 0)).segment 0 = scatterRoundSeg 0 0 := by
    simp [l, FullHost.launch, hro0, roleSeg]
  have hnext0 : (l.program (mainHost 0)).next 0 s0.mem =
      .emitGroup (relEm (mainHost 0) (k11Start 0 0)) [] (fun _ => 1) := by
    simp [l, FullHost.launch, hro0, roleGroups]
  have hacc0 : ∀ p ∈ (scatterRoundSeg 0 0).reads s0.mem ∪ (scatterRoundSeg 0 0).writes s0.mem,
      AccessibleAt l.symm (mainHost 0) p ∧ ¬ InFlight s0.trace p := by
    intro p hp
    refine ⟨?_, fun ⟨tr, hpos, _⟩ => by simp [s0, Launch.initial, Machine.trace, Transfer.pending] at hpos⟩
    simp [scatterRoundSeg, scatterReads, scatterWrites] at hp
    rcases hp with rfl | rfl | rfl | rfl <;>
      simp [AccessibleAt, Accessible, l, FullHost.launch, SerialCopy.input, SerialCopy.scatter, mainHost, Agent.rankOf]
  let m1 := SerialCopy.copy 0 0 1 (SerialCopy.copy 0 0 0 s0.mem)
  have hrun0 : (scatterRoundSeg 0 0).run s0.mem = some m1 := rfl
  have st1_raw := step.segment (l := l) (s := s0) (a := mainHost 0) (pc := 0)
    (seg := scatterRoundSeg 0 0) (mem := m1) hpc0 hseg0.symm rfl hacc0 hrun0
  rw [hnext0] at st1_raw
  let s1 : Config Nat := { s0 with
    mem := m1
    history := s0.history ++ [.segment (mainHost 0) (scatterReads 0 0) (scatterWrites 0 0)]
    pc := Function.update s0.pc (mainHost 0)
      (some (.waiting (relEm (mainHost 0) (k11Start 0 0)) [] (fun _ => 1))) }
  have st1 : step l s0 (.agent (mainHost 0)) s1 := by
    simpa [s1, Next.cursor, scatterRoundSeg] using st1_raw
  have hne20 : mainHost 2 ≠ mainHost 0 := by decide
  have hpc2_1 : s1.pc (mainHost 2) = some (.ready 0) := by
    simp [s1, Function.update_of_ne hne20, hpc2_0]
  have hseg2 : (l.program (mainHost 2)).segment 0 = scatterRoundSeg 2 0 := by
    simp [l, FullHost.launch, hro2, roleSeg]
  have hnext2 : (l.program (mainHost 2)).next 0 s1.mem =
      .emitGroup (relEm (mainHost 2) (k11Start 2 0)) [] (fun _ => 1) := by
    simp [l, FullHost.launch, hro2, roleGroups]
  have hacc2 : ∀ p ∈ (scatterRoundSeg 2 0).reads s1.mem ∪ (scatterRoundSeg 2 0).writes s1.mem,
      AccessibleAt l.symm (mainHost 2) p ∧ ¬ InFlight s1.trace p := by
    intro p hp
    refine ⟨?_, fun ⟨tr, hpos, _⟩ => by simp [s1, s0, Launch.initial, Machine.trace, Occurrence.event?, Transfer.pending] at hpos⟩
    simp [scatterRoundSeg, scatterReads, scatterWrites] at hp
    rcases hp with rfl | rfl | rfl | rfl <;>
      simp [AccessibleAt, Accessible, l, FullHost.launch, SerialCopy.input, SerialCopy.scatter, mainHost, Agent.rankOf]
  let m2 := SerialCopy.copy 0 2 1 (SerialCopy.copy 0 2 0 s1.mem)
  have hrun2 : (scatterRoundSeg 2 0).run s1.mem = some m2 := rfl
  have st2_raw := step.segment (l := l) (s := s1) (a := mainHost 2) (pc := 0)
    (seg := scatterRoundSeg 2 0) (mem := m2) hpc2_1 hseg2.symm rfl hacc2 hrun2
  rw [hnext2] at st2_raw
  let mid : Config Nat := { s1 with
    mem := m2
    history := s1.history ++ [.segment (mainHost 2) (scatterReads 2 0) (scatterWrites 2 0)]
    pc := Function.update s1.pc (mainHost 2)
      (some (.waiting (relEm (mainHost 2) (k11Start 2 0)) [] (fun _ => 1))) }
  have st2 : step l s1 (.agent (mainHost 2)) mid := by
    simpa [mid, Next.cursor, scatterRoundSeg] using st2_raw
  have hpre : Run l s0 [.agent (mainHost 0), .agent (mainHost 2)] mid :=
    .cons st1 (.cons st2 (.nil _))
  obtain ⟨rest, f, hrest, hdone⟩ := full_deadlock_free tma sampleInputs putCellWrites bf16ZeroAmbient _ _ hpre
  have hfull : Run l s0 ([.agent (mainHost 0), .agent (mainHost 2)] ++ rest) f :=
    .cons st1 (.cons st2 hrest)
  obtain ⟨⟨hsafe, hpost⟩, _, _⟩ := full_host_sample_s7 tma
  obtain ⟨hout, hflags⟩ := hpost _ f hfull hdone
  refine ⟨mid, rest, f, hpre, ?_, ?_, hrest, hdone, hsafe.2.1 _ f hfull, hout, hflags⟩
  · simp [mid, s1, Function.update_of_ne hne20.symm]
  · simp [mid]

/-! ## 4. Full-host negative counterexamples (one synchronization instruction removed) -/

/-- Counterexample 1 on the full host transcription: removing ONLY the K11
round-0 acquire wait on `k11Lane 1 0 0` creates a reachable `DataRace` on
`scatter[1, 1, 0]` and refutes `DRF` and `ImplementsAll`, whereas the intact
full host launch excludes it. -/
theorem full_host_k11_acquire_deletion (tma : Bool) :
    (∃ sched f, Run (eraseK11Acquire tma putCellWrites)
        ((eraseK11Acquire tma putCellWrites).initial (setup sampleInputs bf16ZeroAmbient)) sched f ∧
        DataRace (eraseK11Acquire tma putCellWrites) f.history) ∧
    ¬ DRF (eraseK11Acquire tma putCellWrites) (setup sampleInputs bf16ZeroAmbient) ∧
    (∀ P, ¬ ImplementsAll (eraseK11Acquire tma putCellWrites) (setup sampleInputs bf16ZeroAmbient) P) ∧
    DRF (FullHost.launch tma putCellWrites) (setup sampleInputs bf16ZeroAmbient) :=
  ⟨eraseK11Acquire_race tma sampleInputs putCellWrites,
   eraseK11Acquire_not_drf tma sampleInputs putCellWrites,
   fun P => eraseK11Acquire_not_implementsAll tma sampleInputs putCellWrites P,
   intact_excludes_k11_race tma sampleInputs putCellWrites⟩

/-- Counterexample 2 on the full host transcription: removing ONLY T06:398
(`nvshmem_barrier_all_on_stream`) admits a single `Complete` execution on both
`tma = false` and `tma = true` that has BOTH a `DataRace` on `p2p[3, 0]` AND
wrong final S7 output (`7 ≠ 10`) on `sampleInputs`, refuting `DRF` and
`ImplementsAll` while the intact full host launch is race-free and computes `10`. -/
theorem full_host_world_barrier_deletion (tma : Bool) :
    (∃ sched f, Run (eraseWorldBarrier tma putCellWrites)
        ((eraseWorldBarrier tma putCellWrites).initial (setup sampleInputs bf16ZeroAmbient)) sched f ∧
        Complete f ∧
        DataRace (eraseWorldBarrier tma putCellWrites) f.history ∧
        SignedOutputs.observation f 3 = some (7 : ℝ) ∧
        SignedOutputs.reference sampleValues 3 = (10 : ℝ) ∧
        SignedOutputs.observation f 3 ≠ some (SignedOutputs.reference sampleValues 3)) ∧
    ¬ DRF (eraseWorldBarrier tma putCellWrites) (setup sampleInputs bf16ZeroAmbient) ∧
    ¬ ImplementsAll (eraseWorldBarrier tma putCellWrites) (setup sampleInputs bf16ZeroAmbient)
        (fun f => ∀ r : Fin 4, SignedOutputs.observation f r = some (SignedOutputs.reference sampleValues r)) ∧
    DRF (FullHost.launch tma putCellWrites) (setup sampleInputs bf16ZeroAmbient) :=
  ⟨eraseWorldBarrier_wrong_output tma putCellWrites,
   eraseWorldBarrier_not_drf tma sampleInputs putCellWrites,
   fun himp => eraseWorldBarrier_not_implementsAll tma putCellWrites
     ⟨himp.1, fun sched f r c => himp.2 sched f r c 3⟩,
   intact_excludes_world_race tma sampleInputs putCellWrites⟩

#axiomsClean full_host_sample_s7
#axiomsClean full_host_perturbed_s7
#axiomsClean full_host_k11_source_match
#axiomsClean full_host_interleaved_prefix_completes
#axiomsClean full_host_k11_acquire_deletion
#axiomsClean full_host_world_barrier_deletion

#print_trust_assumptions full_host_sample_s7
#print_trust_assumptions full_host_perturbed_s7
#print_trust_assumptions full_host_interleaved_prefix_completes
#print_trust_assumptions full_host_k11_acquire_deletion
#print_trust_assumptions full_host_world_barrier_deletion

end VeriTile.Tests.T06FullHost
