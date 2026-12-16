import VeriTile.Dist.RankJob
import bench.dist.tutorials.T01.Proofs.WholeJudgment
import tests.lean.dist.Tutorial03K3Grid
import tests.lean.dist.Tutorial03K4Grid

/-! #1787. Rank counts for the signed K1–K4 launch configurations.
The checks concern the start map and initial state. They add no premises
to the signed correctness results. -/

namespace VeriTile.Tests.RankJobEarly
open VeriTile.Dist VeriTile.Bench

section K1
open T01.Fixed Execution WholeBridge WholeJudgment ConsumerOutput
open VeriTile.Dist.Frontend.TritonDist

/-- The raw and reachable-cursor presentations of K1 share a rank count. -/
def k1Job (n : Nat) (rd : DL.WaitReading) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (hostLaunch rd w) s ∧ RankJob n (hostLocalLaunch rd w) s

theorem k1_of_hostInit (rd : DL.WaitReading) (w : CellWrites) {s : DistState}
    (h : HostInit s) : k1Job 2 rd w s := by
  have raw : RankJob 2 (hostLaunch rd w) s := by
    refine ⟨by decide, h.1, ?_, ?_⟩
    · intro a ha
      by_contra bad
      match a with
      | .cta ⟨r, [pid]⟩ =>
        change ¬ r < 2 at bad
        have hp : ¬ (r < 2 ∧ pid < producers + consumers) := fun h => bad h.1
        simp only [hostLaunch, if_neg hp] at ha
        cases ha
      | .cta ⟨_, []⟩ | .cta ⟨_, _ :: _ :: _⟩ | .rank _ | .thread .. | .group .. =>
        cases ha
    · intro r
      exact ⟨.cta ⟨r, [0]⟩, rfl, by
        have hp : r.val < 2 ∧ 0 < producers + consumers := ⟨r.isLt, by decide⟩
        simp only [hostLaunch, if_pos hp]; rfl⟩
  have same (a : Agent) :
      ((hostLocalLaunch rd w).start a).isSome = ((hostLaunch rd w).start a).isSome := by
    match a with
    | .cta ⟨r, [pid]⟩ =>
      by_cases hp : r < 2 ∧ pid < producers + consumers <;>
        simp only [hostLocalLaunch, ctaOfAgent?, hostLaunch, hp, ↓reduceDIte, ↓reduceIte] <;> rfl
    | .cta ⟨_, []⟩ | .cta ⟨_, _ :: _ :: _⟩ | .rank _ | .thread .. | .group .. => rfl
  refine ⟨raw, raw.positive, raw.size, fun a ha => raw.bounded a ((same a) ▸ ha), ?_⟩
  intro r
  obtain ⟨a, hr, active⟩ := raw.represented r
  exact ⟨a, hr, by rw [same]; exact active⟩

theorem k1_fixture (rd : DL.WaitReading) :
    HostInit hostState ∧ k1Job 2 rd physicalWriter hostState :=
  ⟨hostInit_hostState, k1_of_hostInit rd physicalWriter hostInit_hostState⟩

#axiomsClean k1_of_hostInit
/--
info: Trust assumptions used by k1_of_hostInit:
  none
-/
#guard_msgs in
#print_trust_assumptions k1_of_hostInit
#axiomsClean k1_fixture
/--
info: Trust assumptions used by k1_fixture:
  none
-/
#guard_msgs in
#print_trust_assumptions k1_fixture
end K1

section K2
open T02.RouteB

/-- The repaired K2 device launch has one CTA per remote destination.
At n = 1 it has no active CTA and cannot witness a nonempty rank slice. -/
def k2Job (n width : Nat) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (launch n width w) s

theorem k2_of_size {n : Nat} (hn : 2 ≤ n) (width : Nat) (w : CellWrites)
    {s : DistState} (size : s.numRanks = n) : k2Job n width w s := by
  refine ⟨by omega, size, ?_, ?_⟩
  · intro a ha
    cases hj : jobAt n a with
    | none => simp [launch, hj] at ha
    | some j => rw [← jobAt_sound hj]; exact j.src.isLt
  · intro r
    exact ⟨.cta ⟨r, [0]⟩, rfl, by simp [launch, jobAt, r.isLt, show 0 < n - 1 by omega]⟩

theorem k2_fixture :
    Inputs Example.values Example.initial ∧ k2Job 2 2 Example.writer Example.initial :=
  ⟨Example.initialized, k2_of_size (by decide) 2 Example.writer rfl⟩

#axiomsClean k2_of_size
/--
info: Trust assumptions used by k2_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k2_of_size
#axiomsClean k2_fixture
/--
info: Trust assumptions used by k2_fixture:
  none
-/
#guard_msgs in
#print_trust_assumptions k2_fixture
end K2

section K3
open T03 T03.K3Grid Tutorial03K3Grid
open private K3Role k3Role_of_some from bench.dist.tutorials.T03.Proofs.K3Grid

/-- K3 fixes four ranks. Waiting CTA parents witness rank coverage independently
of the lane count. The signed correctness results require at least four lanes. -/
def k3Job (n threads : Nat) (reach : ShmemReach) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (k3Launch threads reach w) s

theorem k3_of_size (threads : Nat) (reach : ShmemReach) (w : CellWrites)
    {s : DistState} (size : s.numRanks = 4) : k3Job 4 threads reach w s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a ha
    cases he : k3Events threads a with
    | none => simp [k3Launch, he] at ha
    | some es =>
      cases k3Role_of_some he with
      | sender src _ _ => exact src.isLt
      | parent r | lane r _ _ => exact r.isLt
  · intro r
    exact ⟨waitCta r, rfl, by simp [k3Launch]⟩

theorem k3_fixture (reach : ShmemReach) :
    InitK3 fixtureMem ∧ Inputs fixtureValues fixtureMem ∧
    k3Job 4 128 reach T02.RouteB.Example.writer fixtureMem :=
  ⟨fixture_initK3, fixture_inputs, k3_of_size 128 reach _ rfl⟩

#axiomsClean k3_of_size
/--
info: Trust assumptions used by k3_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k3_of_size
#axiomsClean k3_fixture
/--
info: Trust assumptions used by k3_fixture:
  none
-/
#guard_msgs in
#print_trust_assumptions k3_fixture
end K3

section K4
open T03 T03.K4Grid Tutorial03K4Grid
open private K4Role k4Role_of_some from bench.dist.tutorials.T03.Proofs.K4Grid

/-- K4 fixes two nodes of two ranks each. The bound includes NBI, direct,
relay, waiting parent and lane agents, for either reach. -/
def k4Job (n threads : Nat) (reach : ShmemReach) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (k4Launch threads reach w) s

theorem k4_of_size (threads : Nat) (reach : ShmemReach) (w : CellWrites)
    {s : DistState} (size : s.numRanks = 4) : k4Job 4 threads reach w s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a ha
    cases he : k4Emissions threads a with
    | none => simp [k4Launch, he] at ha
    | some es =>
      cases k4Role_of_some he with
      | nbi r | direct r | relay r | parent r | lane r _ _ => exact r.isLt
  · intro r
    exact ⟨waitCta r, rfl, by simp [k4Launch]⟩

theorem k4_fixture (reach : ShmemReach) :
    InitK4 fixtureMem ∧ Inputs fixtureValues fixtureMem ∧
    k4Job 4 1024 reach T02.RouteB.Example.writer fixtureMem :=
  ⟨fixture_initK4, fixture_inputs, k4_of_size 1024 reach _ rfl⟩

#axiomsClean k4_of_size
/--
info: Trust assumptions used by k4_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k4_of_size
#axiomsClean k4_fixture
/--
info: Trust assumptions used by k4_fixture:
  none
-/
#guard_msgs in
#print_trust_assumptions k4_fixture
end K4
end VeriTile.Tests.RankJobEarly
