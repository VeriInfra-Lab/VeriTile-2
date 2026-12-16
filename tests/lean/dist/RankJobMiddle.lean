import VeriTile.Dist.RankJob
import tests.lean.dist.Tutorial05PhysicalCompletion
import tests.lean.dist.K11BarrierSpec
import tests.lean.dist.Tutorial06WholeGrid
import bench.dist.tutorials.T06.Proofs.FullHostDRF
import bench.dist.tutorials.T06.Proofs.ShardBarrier

/-! #1787. Rank slices for the signed K10–K14 launches. These predicates count
active ranks, leaving memory initialization, shape and lane bounds to the existing
kernel contracts. No signed judgment currently takes a rank-job premise. -/

namespace VeriTile.Tests.RankJobMiddle

open VeriTile.Dist VeriTile.Bench.T05 VeriTile.Bench.T06
open VeriTile.Tests.FetchAddObservation (putCellWrites)
open VeriTile.Tests.T05Pilot
open private init2x3 init257x65 from tests.lean.dist.Tutorial06WholeGrid

/-- K10 on the quoted source segment of the default grid. -/
def k10Job (n lanes rows cols : Nat) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (SourceSegment.sourceLaunch n lanes rows cols w) s

/-- K11 on the source-cursor launch with 128 lanes at each rank. -/
def k11Job (n : Nat) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (BarrierSpec.k11BarrierLaunch n w) s

/-- Even before accounting for tiles and lanes, every rank has a copy role.
The signed result separately assumes that the ranks fit in the lane count. -/
theorem k10_of_size (n lanes rows cols : Nat) (w : CellWrites) {s : DistState}
    (pos : 0 < n) (size : s.numRanks = n) : k10Job n lanes rows cols w s := by
  refine ⟨pos, size, ?_, ?_⟩
  · intro a active
    change ((Whole.decode n lanes rows cols a).map (fun _ => 0 : _ → Nat)).isSome at active
    cases hd : Whole.decode n lanes rows cols a with
    | none => simp [hd] at active
    | some role =>
      rw [← Whole.owner_of_decode hd]
      cases role with
      | copy r | lane r _ | tile r _ => exact r.isLt
  · intro r
    let role : Whole.Role n lanes rows cols := .copy r
    refine ⟨role.owner, rfl, ?_⟩
    change ((Whole.decode n lanes rows cols role.owner).map (fun _ => 0 : _ → Nat)).isSome
    rw [Whole.decode_owner]
    rfl

/-- For rank coverage it suffices that lane zero starts at every rank. The
K11 correctness theorem also requires at most 128 ranks and initialized flags. -/
theorem k11_of_size (n : Nat) (w : CellWrites) {s : DistState}
    (pos : 0 < n) (size : s.numRanks = n) : k11Job n w s := by
  refine ⟨pos, size, ?_, ?_⟩
  · intro a active
    dsimp only [BarrierSpec.k11BarrierLaunch] at active
    cases a with
    | rank _ | group _ _ => cases active
    | cta c =>
      rcases c with ⟨r, pid⟩
      by_cases h : r < n ∧ pid = [1]
      · exact h.1
      · simp [h] at active
    | thread c g t =>
      rcases c with ⟨r, pid⟩
      cases g with
      | succ _ => cases active
      | zero =>
        by_cases h : r < n ∧ pid = [0] ∧ t < 128
        · exact h.1
        · simp [h] at active
  · intro r
    exact ⟨BarrierSpec.laneAgent r.val 0, rfl, by
      simp [BarrierSpec.k11BarrierLaunch, BarrierSpec.laneAgent, Stream.lane, r.isLt]⟩

/-- The two-rank integral host fixture and the zero-initialized barrier. -/
theorem t05_two_rank :
    k10Job 2 128 256 64 putCellWrites T05PhysicalCompletion.integralHost ∧
    k11Job 2 putCellWrites (K11BarrierSpec.k11ZeroInit 2) :=
  ⟨k10_of_size _ _ _ _ _ (by decide) rfl, k11_of_size _ _ (by decide) rfl⟩

/-- The full one-word host schedule, a selected shard reader, and the complete
reader grid all run K12 followed by the reader selected by the TMA switch. -/
inductive T06Schedule where
  | host
  | shard (rows cols pid : Nat)
  | grid (rows cols : Nat)

noncomputable def T06Schedule.launch (schedule : T06Schedule) (tma : Bool) (w : CellWrites) : Launch Nat :=
  match schedule with
  | .host => FullHost.launch tma w
  | .shard rows cols pid => ShardBarrier.launch tma rows cols pid w
  | .grid rows cols => WholeGrid.launch tma rows cols w

/-- K12 is the common producer for both reader dispatches. -/
def k12Job (n : Nat) (schedule : T06Schedule) (tma : Bool) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (schedule.launch tma w) s

/-- K13 uses the TMA reader. -/
def k13Job (n : Nat) (schedule : T06Schedule) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (schedule.launch Bool.true w) s

/-- K14 uses the non-TMA reader. -/
def k14Job (n : Nat) (schedule : T06Schedule) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (schedule.launch Bool.false w) s

private theorem hostJob (tma : Bool) (w : CellWrites) {s : DistState} (size : s.numRanks = 4) :
    RankJob 4 (FullHost.launch tma w) s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a active
    cases hr : FullHost.roleOf a with
    | none => simp [FullHost.launch, hr] at active
    | some role =>
      rw [FullHost.agentOf_of_roleOf hr]
      cases role with
      | main r | k11 r _ _ | reduce r | issuer r | proxy r => exact r.isLt
  · intro r
    exact ⟨FullHost.agentOf (.issuer r), rfl, by simp [FullHost.launch, FullHost.roleOf_agentOf]⟩

private theorem shardJob (tma : Bool) (rows cols pid : Nat) (w : CellWrites)
    {s : DistState} (size : s.numRanks = 4) :
    RankJob 4 (ShardBarrier.launch tma rows cols pid w) s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a active
    by_contra h
    simp [ShardBarrier.launch, ShardBarrier.isActive, h] at active
  · intro r
    exact ⟨Shard.sender r, rfl, by
      simp [ShardBarrier.launch, ShardBarrier.isActive, Shard.sender, Agent.rankOf, r.isLt]⟩

private theorem gridJob (tma : Bool) (rows cols : Nat) (w : CellWrites)
    {s : DistState} (size : s.numRanks = 4) :
    RankJob 4 (WholeGrid.launch tma rows cols w) s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a active
    have h : WholeGrid.isActive tma rows cols a = Bool.true := by
      by_contra h
      simp [WholeGrid.launch, h] at active
    rcases WholeGrid.active_cases h with ⟨r, rfl⟩ | ⟨r, pid, _, _, rfl⟩ | ⟨r, rfl⟩ <;>
      exact r.isLt
  · intro r
    exact ⟨Shard.sender r, rfl, by simp [WholeGrid.launch, WholeGrid.isActive_sender]⟩

/-- T06 fixes four ranks. Shard dimensions and the selected reader PID remain
symbolic. An active sender witnesses each rank even for an empty shard. -/
theorem k12_of_size (schedule : T06Schedule) (tma : Bool) (w : CellWrites)
    {s : DistState} (size : s.numRanks = 4) : k12Job 4 schedule tma w s := by
  cases schedule with
  | host => exact hostJob tma w size
  | shard rows cols pid => exact shardJob tma rows cols pid w size
  | grid rows cols => exact gridJob tma rows cols w size

/-- Changing numRanks alone cannot convert these launch maps to a different
world size. Rank 3 always starts, and rank 4 never does. -/
theorem t06_four_only {n : Nat} {schedule : T06Schedule} {tma : Bool} {w : CellWrites}
    {s : DistState} (job : k12Job n schedule tma w s) : n = 4 := by
  have fixed : RankJob 4 (schedule.launch tma w) {s with numRanks := 4} :=
    k12_of_size schedule tma w rfl
  obtain ⟨a, ha, alive⟩ := fixed.represented ⟨3, by decide⟩
  have lo := job.bounded a alive
  change a.rankOf = 3 at ha
  rw [ha] at lo
  change 3 < n at lo
  by_contra ne
  obtain ⟨b, hb, active⟩ := job.represented ⟨4, by omega⟩
  have hi := fixed.bounded b active
  change b.rankOf = 4 at hb
  rw [hb] at hi
  exact Nat.lt_irrefl 4 hi

theorem k13_of_size (schedule : T06Schedule) (w : CellWrites)
    {s : DistState} (size : s.numRanks = 4) : k13Job 4 schedule w s :=
  k12_of_size schedule Bool.true w size

theorem k14_of_size (schedule : T06Schedule) (w : CellWrites)
    {s : DistState} (size : s.numRanks = 4) : k14Job 4 schedule w s :=
  k12_of_size schedule Bool.false w size

/-- The signed full host setup itself sets numRanks to four for all inputs. -/
theorem t06_host (x : LocalReduction.Inputs) (w : CellWrites) (ambient : DistState) :
    let s := FullHost.setup x ambient
    (∀ tma, k12Job 4 .host tma w s) ∧ k13Job 4 .host w s ∧ k14Job 4 .host w s :=
  ⟨fun tma => k12_of_size .host tma w rfl, k13_of_size .host w rfl, k14_of_size .host w rfl⟩

/-- Same initial states and physical cell writer as the four-tile K13 and
six-output K14 whole-grid witnesses. -/
theorem t06_grid :
    k12Job 4 (.grid 257 65) Bool.true putCellWrites init257x65 ∧
    k13Job 4 (.grid 257 65) putCellWrites init257x65 ∧
    k12Job 4 (.grid 2 3) Bool.false putCellWrites init2x3 ∧
    k14Job 4 (.grid 2 3) putCellWrites init2x3 :=
  ⟨k12_of_size _ _ _ rfl, k13_of_size _ _ rfl, k12_of_size _ _ _ rfl, k14_of_size _ _ rfl⟩

/-- Explicit active kernel roles in the samples, in addition to the host
copy and sender roles used to count ranks on grids that may be empty. -/
theorem sample_roles :
    (∀ r : Fin 2, ((SourceSegment.sourceLaunch 2 128 256 64 putCellWrites).start
      (Whole.Role.tile (n := 2) (lanes := 128) (rows := 256) (cols := 64) r
        ⟨0, by decide⟩).owner).isSome) ∧
    (∀ r : Fin 4, ((WholeGrid.launch Bool.true 257 65 putCellWrites).start
      (ShardReaders.actor r 0)).isSome) ∧
    (∀ r : Fin 4, ((WholeGrid.launch Bool.false 2 3 putCellWrites).start
      (ShardReaders.actor r 0)).isSome) := by
  refine ⟨?_, ?_, ?_⟩
  · intro r
    let role : Whole.Role 2 128 256 64 := .tile r ⟨0, by decide⟩
    change ((Whole.decode 2 128 256 64 role.owner).map (fun _ => 0 : _ → Nat)).isSome
    rw [Whole.decode_owner]
    rfl
  · intro r
    simp [WholeGrid.launch, WholeGrid.isActive_reader Bool.true 257 65 r (pid := 0) (by decide)]
  · intro r
    simp [WholeGrid.launch, WholeGrid.isActive_reader Bool.false 2 3 r (pid := 0) (by decide)]

#axiomsClean sample_roles
/--
info: Trust assumptions used by sample_roles:
  none
-/
#guard_msgs in
#print_trust_assumptions sample_roles

#axiomsClean k10_of_size
/--
info: Trust assumptions used by k10_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k10_of_size
#axiomsClean k11_of_size
/--
info: Trust assumptions used by k11_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k11_of_size
#axiomsClean t05_two_rank
/--
info: Trust assumptions used by t05_two_rank:
  none
-/
#guard_msgs in
#print_trust_assumptions t05_two_rank
#axiomsClean hostJob
/--
info: Trust assumptions used by hostJob:
  none
-/
#guard_msgs in
#print_trust_assumptions hostJob
#axiomsClean shardJob
/--
info: Trust assumptions used by shardJob:
  none
-/
#guard_msgs in
#print_trust_assumptions shardJob
#axiomsClean gridJob
/--
info: Trust assumptions used by gridJob:
  none
-/
#guard_msgs in
#print_trust_assumptions gridJob
#axiomsClean k12_of_size
/--
info: Trust assumptions used by k12_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k12_of_size
#axiomsClean t06_four_only
/--
info: Trust assumptions used by t06_four_only:
  none
-/
#guard_msgs in
#print_trust_assumptions t06_four_only
#axiomsClean k13_of_size
/--
info: Trust assumptions used by k13_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k13_of_size
#axiomsClean k14_of_size
/--
info: Trust assumptions used by k14_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k14_of_size
#axiomsClean t06_host
/--
info: Trust assumptions used by t06_host:
  none
-/
#guard_msgs in
#print_trust_assumptions t06_host
#axiomsClean t06_grid
/--
info: Trust assumptions used by t06_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions t06_grid

end VeriTile.Tests.RankJobMiddle
