/- #1298: Public client regression for the per-kernel S2 link from the #253
warp-specialised mbarrier GEMM (census root 9,
`example_warp_specialize_gemm_barrierpipe_stage2.py`) to `MbarrierRing`
through the signed S2 mapping (#1362/#1475, `TileLangSync.underReading`,
A19 `Assumption.tilelang_barrier_phase_reading`).

Zero `open private`, zero staging imports, zero unfinished proofs, zero new axioms. -/
import VeriTile.Dist.MbarrierRingS2
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.MbarrierRingS2

open VeriTile.Dist
open VeriTile.Dist.MbarrierRingS2
open VeriTile.Dist.Primitive
open VeriTile.Triton (MemCell)

/-! ## Concrete `CellWrites` and initial `DistState` -/

noncomputable def ringCellWrites : CellWrites where
  put s p v := s.putCell p v
  read_same s p v := DistState.cell_putCell s p v
  read_other s p q v hne := DistState.cell_putCell_ne s hne v
  local_frame s p v a := by
    cases a <;> rfl
  commute s p q u v hne := DistState.putCell_commute s hne u v

def emptyCtx : AgentContext where
  regs _ _ _ := none
  undef _ _ := 0
  numPids _ := 1

/-- Initial state where every barrier word (and every cell) holds `.of .nat 0`. -/
def zeroInit : DistState where
  numRanks := 1
  cell _ := .of .nat 0
  context _ := emptyCtx

theorem zeroInit_valid (cfg : RingConfig) : ValidInit cfg zeroInit :=
  ⟨fun _ => rfl, fun _ => rfl⟩

/-! ## Instance 1: Exact census root-9 geometry (`stages = 2, bytes = 16384, arriveCount = 128, iters = 4`) -/

noncomputable def root9Cfg : RingConfig where
  stages := 2
  stages_pos := by decide
  iters := 4
  cta := ⟨0, [0]⟩
  gridRank _ := 1
  cta_pid_len := rfl
  bytesA := 16384
  bytesA_pos := by decide
  bytesB := 16384
  bytesB_pos := by decide
  arriveCount := 128
  arriveCount_pos := by decide
  prodTid k := 128 + k.val
  prodTid_inj := fun {a b} h => Fin.ext (by dsimp at h; omega)
  consTid k := k.val
  consTid_inj := fun {a b} h => Fin.ext (by dsimp at h; omega)
  cells := ringCellWrites

/-! ## Instance 2: Multi-stage geometry (`stages = 3, bytes = 16384, arriveCount = 128, iters = 6`) -/

noncomputable def stage3Cfg : RingConfig where
  stages := 3
  stages_pos := by decide
  iters := 6
  cta := ⟨0, [0]⟩
  gridRank _ := 1
  cta_pid_len := rfl
  bytesA := 16384
  bytesA_pos := by decide
  bytesB := 16384
  bytesB_pos := by decide
  arriveCount := 128
  arriveCount_pos := by decide
  prodTid k := 128 + k.val
  prodTid_inj := fun {a b} h => Fin.ext (by dsimp at h; omega)
  consTid k := k.val
  consTid_inj := fun {a b} h => Fin.ext (by dsimp at h; omega)
  cells := ringCellWrites

/-! ## Instance 3: Negative-control geometry (`stages = 2, iters = 3, arriveCount = 1`) -/

noncomputable def negCfg : RingConfig where
  stages := 2
  stages_pos := by decide
  iters := 3
  cta := ⟨0, [0]⟩
  gridRank _ := 1
  cta_pid_len := rfl
  bytesA := 16384
  bytesA_pos := by decide
  bytesB := 16384
  bytesB_pos := by decide
  arriveCount := 1
  arriveCount_pos := by decide
  prodTid _ := 128
  prodTid_inj := fun {a b} _ => Fin.ext (by omega)
  consTid _ := 0
  consTid_inj := fun {a b} _ => Fin.ext (by omega)
  cells := ringCellWrites

/-! ## 1. Front-End Acceptance & Signed S2 Correspondence -/

example : root9Program.accepted = Bool.true := root9Program_accepted

example : root9Program.syncSteps = .ok [
    (some (.integer 1), opProducerEmptyWait),
    (some (.integer 1), opProducerTmaA),
    (some (.integer 1), opProducerTmaB),
    (some (.integer 1), opProducerFullArrive),
    (some (.integer 0), opConsumerFullWait),
    (some (.integer 0), opConsumerEmptyArrive)
  ] := root9Program_syncSteps

example (k : Fin root9Cfg.arriveCount) (ko : Nat) :
    (root9Cfg.consFullWaitArgs k ko).parity = ko / 2 % 2 ∧
    (root9Cfg.prodEmptyWaitArgs k ko).parity = (ko / 2 % 2) ^^^ 1 :=
  root9Cfg.root9_parity_args rfl k ko

example (k : Fin 128) :
    TileLangSync.wsRole 1 (root9Cfg.prodTid k) = some Bool.true :=
  root9_wsRole_producer k

example (k : Fin 128) :
    TileLangSync.wsRole 0 (root9Cfg.consTid k) = some Bool.true :=
  root9_wsRole_consumer k

/-- Root-9 S2 correspondence: every synchronization emission and TMA transfer of `ringLaunch root9Cfg r`
is literally produced by signed `TileLangSync.underReading r`. -/
theorem root9_s2_correspondence (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin root9Cfg.arriveCount) (ko : Nat) :
    root9Program.syncSteps = .ok [
      (some (.integer 1), opProducerEmptyWait),
      (some (.integer 1), opProducerTmaA),
      (some (.integer 1), opProducerTmaB),
      (some (.integer 1), opProducerFullArrive),
      (some (.integer 0), opConsumerFullWait),
      (some (.integer 0), opConsumerEmptyArrive)
    ] ∧
    TileLangSync.underReading r opProducerEmptyWait (root9Cfg.prodEmptyWaitArgs k ko) =
      some (.events [(root9Cfg.prodEmptyWaitEmission r k ko).event]) ∧
    TileLangSync.underReading r opProducerTmaA (root9Cfg.prodTmaAArgs ko) =
      some (.transfer ⟨root9Cfg.prodLeader, root9Cfg.tmaATransfer ko, Bool.false⟩) ∧
    (root9Cfg.prodTmaAEmission r ko).event = .initiate (root9Cfg.tmaATransfer ko) ∧
    TileLangSync.underReading r opProducerTmaB (root9Cfg.prodTmaBArgs ko) =
      some (.transfer ⟨root9Cfg.prodLeader, root9Cfg.tmaBTransfer ko, Bool.false⟩) ∧
    (root9Cfg.prodTmaBEmission r ko).event = .initiate (root9Cfg.tmaBTransfer ko) ∧
    TileLangSync.underReading r opProducerFullArrive (root9Cfg.prodFullArriveArgs k ko) =
      some (.events [(root9Cfg.prodFullArriveEmission r k ko).event]) ∧
    TileLangSync.underReading r opConsumerFullWait (root9Cfg.consFullWaitArgs k ko) =
      some (.events [(root9Cfg.consFullWaitEmission r k ko).event]) ∧
    TileLangSync.underReading r opConsumerEmptyArrive (root9Cfg.consEmptyArriveArgs k ko) =
      some (.events [(root9Cfg.consEmptyArriveEmission r k ko).event]) :=
  root9Cfg.s2_events_from_underReading r k ko

/-- Multi-stage (`stages = 3`) S2 correspondence under `% 2` parity. -/
theorem stage3_s2_correspondence (r : Assumption.tilelang_barrier_phase_reading)
    (k : Fin stage3Cfg.arriveCount) (ko : Nat) :
    root9Program.syncSteps = .ok [
      (some (.integer 1), opProducerEmptyWait),
      (some (.integer 1), opProducerTmaA),
      (some (.integer 1), opProducerTmaB),
      (some (.integer 1), opProducerFullArrive),
      (some (.integer 0), opConsumerFullWait),
      (some (.integer 0), opConsumerEmptyArrive)
    ] ∧
    TileLangSync.underReading r opProducerEmptyWait (stage3Cfg.prodEmptyWaitArgs k ko) =
      some (.events [(stage3Cfg.prodEmptyWaitEmission r k ko).event]) ∧
    TileLangSync.underReading r opProducerTmaA (stage3Cfg.prodTmaAArgs ko) =
      some (.transfer ⟨stage3Cfg.prodLeader, stage3Cfg.tmaATransfer ko, Bool.false⟩) ∧
    (stage3Cfg.prodTmaAEmission r ko).event = .initiate (stage3Cfg.tmaATransfer ko) ∧
    TileLangSync.underReading r opProducerTmaB (stage3Cfg.prodTmaBArgs ko) =
      some (.transfer ⟨stage3Cfg.prodLeader, stage3Cfg.tmaBTransfer ko, Bool.false⟩) ∧
    (stage3Cfg.prodTmaBEmission r ko).event = .initiate (stage3Cfg.tmaBTransfer ko) ∧
    TileLangSync.underReading r opProducerFullArrive (stage3Cfg.prodFullArriveArgs k ko) =
      some (.events [(stage3Cfg.prodFullArriveEmission r k ko).event]) ∧
    TileLangSync.underReading r opConsumerFullWait (stage3Cfg.consFullWaitArgs k ko) =
      some (.events [(stage3Cfg.consFullWaitEmission r k ko).event]) ∧
    TileLangSync.underReading r opConsumerEmptyArrive (stage3Cfg.consEmptyArriveArgs k ko) =
      some (.events [(stage3Cfg.consEmptyArriveEmission r k ko).event]) :=
  stage3Cfg.s2_events_from_underReading r k ko

/-! ## 2. S4 Judgments & `MbarrierRing` Simulation (Root 9 and 3-Stage) -/

theorem root9_safe (r : Assumption.tilelang_barrier_phase_reading) :
    Safe (ringLaunch root9Cfg r) zeroInit :=
  ringLaunch_safe root9Cfg r (zeroInit_valid root9Cfg)

theorem root9_drf (r : Assumption.tilelang_barrier_phase_reading) :
    DRF (ringLaunch root9Cfg r) zeroInit :=
  ringLaunch_drf root9Cfg r (zeroInit_valid root9Cfg)

theorem root9_completes (r : Assumption.tilelang_barrier_phase_reading) :
    Completes (ringLaunch root9Cfg r) zeroInit :=
  ringLaunch_completes root9Cfg r (zeroInit_valid root9Cfg)

theorem root9_canCompleteFromEveryPrefix (r : Assumption.tilelang_barrier_phase_reading) :
    CanCompleteFromEveryPrefix (ringLaunch root9Cfg r) zeroInit :=
  ringLaunch_canCompleteFromEveryPrefix root9Cfg r (zeroInit_valid root9Cfg)

theorem root9_simulates (r : Assumption.tilelang_barrier_phase_reading)
    {sched : Schedule} {final : Config RingPC}
    (run : Run (ringLaunch root9Cfg r) ((ringLaunch root9Cfg r).initial zeroInit) sched final) :
    (MbarrierRing.barrierPipe root9Cfg.stages root9Cfg.stages_pos root9Cfg.iters .lowBit).Reachable
      (projectState root9Cfg final) ∧
    (MbarrierRing.barrierPipe root9Cfg.stages root9Cfg.stages_pos root9Cfg.iters .lowBit).NoPrematureRead
      (projectState root9Cfg final) ∧
    (MbarrierRing.barrierPipe root9Cfg.stages root9Cfg.stages_pos root9Cfg.iters .lowBit).NoPrematureOverwrite
      (projectState root9Cfg final) :=
  ⟨ringLaunch_simulates_mbarrierRing root9Cfg r (zeroInit_valid root9Cfg) run,
    ringLaunch_projects_safe root9Cfg r (zeroInit_valid root9Cfg) run⟩

theorem stage3_safe (r : Assumption.tilelang_barrier_phase_reading) :
    Safe (ringLaunch stage3Cfg r) zeroInit :=
  ringLaunch_safe stage3Cfg r (zeroInit_valid stage3Cfg)

theorem stage3_completes (r : Assumption.tilelang_barrier_phase_reading) :
    Completes (ringLaunch stage3Cfg r) zeroInit :=
  ringLaunch_completes stage3Cfg r (zeroInit_valid stage3Cfg)

theorem stage3_canCompleteFromEveryPrefix (r : Assumption.tilelang_barrier_phase_reading) :
    CanCompleteFromEveryPrefix (ringLaunch stage3Cfg r) zeroInit :=
  ringLaunch_canCompleteFromEveryPrefix stage3Cfg r (zeroInit_valid stage3Cfg)

theorem stage3_simulates (r : Assumption.tilelang_barrier_phase_reading)
    {sched : Schedule} {final : Config RingPC}
    (run : Run (ringLaunch stage3Cfg r) ((ringLaunch stage3Cfg r).initial zeroInit) sched final) :
    (MbarrierRing.barrierPipe stage3Cfg.stages stage3Cfg.stages_pos stage3Cfg.iters .lowBit).Reachable
      (projectState stage3Cfg final) ∧
    (MbarrierRing.barrierPipe stage3Cfg.stages stage3Cfg.stages_pos stage3Cfg.iters .lowBit).NoPrematureRead
      (projectState stage3Cfg final) ∧
    (MbarrierRing.barrierPipe stage3Cfg.stages stage3Cfg.stages_pos stage3Cfg.iters .lowBit).NoPrematureOverwrite
      (projectState stage3Cfg final) :=
  ⟨ringLaunch_simulates_mbarrierRing stage3Cfg r (zeroInit_valid stage3Cfg) run,
    ringLaunch_projects_safe stage3Cfg r (zeroInit_valid stage3Cfg) run⟩

/-! ## 3. All Three Per-Kernel Negative Controls -/

/-- Negative control 1: flipped consumer parity is refused by signed `TileLangSync.underReading r`
and rejected in `MbarrierRing.offByOne`. -/
theorem root9_wrongParity_rejected (r : Assumption.tilelang_barrier_phase_reading)
    (kc : Fin root9Cfg.arriveCount) :
    TileLangSync.underReading r opConsumerFullWait
      { root9Cfg.consFullWaitArgs kc 0 with parity := ((0 / root9Cfg.stages) % 2) ^^^ 1 } = none ∧
    ∃ s, (MbarrierRing.offByOne root9Cfg.stages root9Cfg.stages_pos root9Cfg.iters .lowBit).Reachable s ∧
      ¬ (MbarrierRing.offByOne root9Cfg.stages root9Cfg.stages_pos root9Cfg.iters .lowBit).NoPrematureRead s :=
  wrongParity_rejected_both_levels root9Cfg r kc (by simp [root9Cfg])

/-- Negative control 2: upstream parity `(6 / 3) % 3 = 2` for `stages = 3` is refused by signed
`TileLangSync.underReading r` under A19 (owner decision Q1 (b)). -/
theorem stage3_upstream_ko6_refused (r : Assumption.tilelang_barrier_phase_reading)
    (kc : Fin stage3Cfg.arriveCount) :
    TileLangSync.underReading r opConsumerFullWait
      { stage3Cfg.consFullWaitArgs kc 6 with parity := (6 / 3) % 3 } = none :=
  upstream_stages3_ko6_underReading_none stage3Cfg (by simp [stage3Cfg]) r kc

/-- Negative control 3: dropping the producer's empty-barrier wait produces a concrete S4 `DataRace`
(failing both `DRF` and `Safe`) on `stages = 2, iters = 3`. -/
theorem neg_noEmptyWait_races (r : Assumption.tilelang_barrier_phase_reading) :
    (∃ sched final, Run (noEmptyWaitLaunch negCfg r) ((noEmptyWaitLaunch negCfg r).initial zeroInit) sched final ∧
      DataRace (noEmptyWaitLaunch negCfg r) final.history) ∧
    ¬ DRF (noEmptyWaitLaunch negCfg r) zeroInit ∧
    ¬ Safe (noEmptyWaitLaunch negCfg r) zeroInit :=
  ⟨noEmptyWaitLaunch_dataRace negCfg r (by simp [negCfg]) (by simp [negCfg]) (by simp [negCfg]) (zeroInit_valid negCfg),
    noEmptyWaitLaunch_not_drf negCfg r (by simp [negCfg]) (by simp [negCfg]) (by simp [negCfg]) (zeroInit_valid negCfg),
    noEmptyWaitLaunch_not_safe negCfg r (by simp [negCfg]) (by simp [negCfg]) (by simp [negCfg]) (zeroInit_valid negCfg)⟩

/-! ## 4. Axiom Hygiene & Trust-Assumption Audits -/

#axiomsClean root9Program_accepted
#axiomsClean root9Program_syncSteps
#axiomsClean RingConfig.root9_parity_args
#axiomsClean RingConfig.s2_events_from_underReading
#axiomsClean ringLaunch_soundLaunch
#axiomsClean ringLaunch_simulates_mbarrierRing
#axiomsClean ringLaunch_projects_safe
#axiomsClean ringLaunch_drf
#axiomsClean ringLaunch_no_fault
#axiomsClean ringLaunch_safe
#axiomsClean ringLaunch_canCompleteFromEveryPrefix
#axiomsClean ringLaunch_completes
#axiomsClean wrongParity_underReading_none
#axiomsClean wrongParity_rejected_both_levels
#axiomsClean upstream_stages_ge3_underReading_none
#axiomsClean upstream_stages3_ko6_underReading_none
#axiomsClean noEmptyWaitLaunch_dataRace
#axiomsClean noEmptyWaitLaunch_not_drf
#axiomsClean noEmptyWaitLaunch_not_safe
#axiomsClean root9_s2_correspondence
#axiomsClean root9_safe
#axiomsClean root9_completes
#axiomsClean root9_canCompleteFromEveryPrefix
#axiomsClean root9_simulates
#axiomsClean stage3_safe
#axiomsClean stage3_simulates
#axiomsClean neg_noEmptyWait_races

/--
info: Trust assumptions used by VeriTile.Dist.MbarrierRingS2.RingConfig.s2_events_from_underReading:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.MbarrierRingS2.RingConfig.s2_events_from_underReading

/--
info: Trust assumptions used by VeriTile.Dist.MbarrierRingS2.ringLaunch_simulates_mbarrierRing:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.MbarrierRingS2.ringLaunch_simulates_mbarrierRing

/--
info: Trust assumptions used by VeriTile.Dist.MbarrierRingS2.ringLaunch_safe:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.MbarrierRingS2.ringLaunch_safe

/--
info: Trust assumptions used by VeriTile.Dist.MbarrierRingS2.ringLaunch_completes:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.MbarrierRingS2.ringLaunch_completes

/--
info: Trust assumptions used by VeriTile.Dist.MbarrierRingS2.ringLaunch_canCompleteFromEveryPrefix:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.MbarrierRingS2.ringLaunch_canCompleteFromEveryPrefix

/--
info: Trust assumptions used by VeriTile.Dist.MbarrierRingS2.wrongParity_underReading_none:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.MbarrierRingS2.wrongParity_underReading_none

/--
info: Trust assumptions used by VeriTile.Dist.MbarrierRingS2.upstream_stages3_ko6_underReading_none:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.MbarrierRingS2.upstream_stages3_ko6_underReading_none

/--
info: Trust assumptions used by VeriTile.Dist.MbarrierRingS2.noEmptyWaitLaunch_dataRace:
  tilelang_barrier_phase_reading (semantic source)
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Dist.MbarrierRingS2.noEmptyWaitLaunch_dataRace

end VeriTile.Tests.MbarrierRingS2
