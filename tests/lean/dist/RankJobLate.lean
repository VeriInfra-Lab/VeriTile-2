import VeriTile.Dist.RankJob
import tests.lean.dist.T07AllSchedules
import tests.lean.dist.D1AllToAllSingle2D
import tests.lean.dist.D2Headline

/-! #1787. Rank slices of T07, D1 and D2. These are unsigned launch facts.
The existing client fixtures supply data, not new premises of the signed rows. -/

namespace VeriTile.Tests.RankJobLate

open VeriTile.Dist VeriTile.Triton

section T07
open VeriTile.Bench.T07 VeriTile.Bench.T07.AllSchedules
open VeriTile.Tests.Dist.T07AllSchedules
open private makeInit_ok from tests.lean.dist.T07AllSchedules

/-- K17 and K18 share the whole T07 launch. Every rank starts its persistent K17 CTAs. -/
def k17Job (n : Nat) (g : GlobalShape) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (g.t07Launch w) s ∧
    ∀ r pid, (g.t07Launch w).start (g.k17Agent r pid) = some .k17Start

/-- Every rank starts all its K18 inter-node CTAs. On a single node there are
no K18 destinations. The four-rank witness below has one per rank. -/
def k18Job (n : Nat) (g : GlobalShape) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (g.t07Launch w) s ∧
    ∀ r i, (g.t07Launch w).start (g.k18Agent r i) = some .k18Start

theorem t07_jobs (g : GlobalShape) (w : CellWrites) {s : DistState}
    {a b : Nat → Nat → Nat → ℝ} (h : g.InitData a b s) :
    k17Job g.w g w s ∧ k18Job g.w g w s := by
  have hk17 : ∀ r pid, (g.t07Launch w).start (g.k17Agent r pid) = some .k17Start := by
    intro r pid
    simp [GlobalShape.t07Launch, g.classify_k17]
  have job : RankJob g.w (g.t07Launch w) s := by
    refine ⟨g.posW, h.numRanks, ?_, ?_⟩
    · intro a ha
      by_contra hout
      have idle : g.classifyAgent a = .idle := by
        cases a with
        | cta c =>
          rcases c with ⟨r, ids⟩
          change ¬ r < g.w at hout
          have hne (u v : Fin g.w) : r ≠ (RelayOrder.relayRank g.n g.l g.posL v u).val :=
            fun he => hout (he ▸ (RelayOrder.relayRank g.n g.l g.posL v u).isLt)
          match ids with
          | [] | [_] | [_, _ + 5] | _ :: _ :: _ :: _ => simp only [GlobalShape.classifyAgent]
          | [_, 0] | [_, 1] | [_, 2] | [_, 3] | [_, 4] =>
            simp [GlobalShape.classifyAgent, hout, hne]
        | rank _ | group _ _ | thread _ _ _ => rfl
      simp [GlobalShape.t07Launch, idle] at ha
    · intro r
      have pos : 0 < g.activeCtas := lt_min g.posSMS (g.shape r).posTotal
      exact ⟨g.k17Agent r ⟨0, pos⟩, rfl, by rw [hk17]; rfl⟩
  refine ⟨⟨job, hk17⟩, job, ?_⟩
  intro r i
  simp [GlobalShape.t07Launch, g.classify_k18]

theorem t07_multiNode (w : CellWrites) :
    let s := makeInit multiNodeShape multiNodeA multiNodeB
    0 < multiNodeShape.n - 1 ∧
      k17Job 4 multiNodeShape w s ∧ k18Job 4 multiNodeShape w s :=
  ⟨by decide, t07_jobs multiNodeShape w (makeInit_ok multiNodeShape multiNodeA multiNodeB)⟩

end T07

section D1
open VeriTile.Bench.MoeAllToAllSingle2D VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open private p3 p3_cap init3 init3_fresh from tests.lean.dist.D1AllToAllSingle2D

/-- The repaired single-call launch. Width, capacity and stream order are
separate from the rank census. Fresh markers alone do not fix the rank count. -/
def d1Job (n : Nat) (p : SingleCallParams) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (SingleCallLaunch p w) s

theorem d1_job (p : SingleCallParams) (w : CellWrites) (s : DistState)
    (pos : 0 < p.W) (size : s.numRanks = p.W) : d1Job p.W p w s := by
  refine ⟨pos, size, ?_, ?_⟩
  · intro a ha
    rcases roleOf_cases (W := p.W) a with
      ⟨r, _, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | ⟨r, rfl⟩ | h
    · exact r.isLt
    · exact r.isLt
    · exact r.isLt
    · exact r.isLt
    · rw [launch_start_none_of_role p w h] at ha
      contradiction
  · intro r
    exact ⟨copyAgentOf r, rfl, by rw [launch_start_copy]; rfl⟩

theorem d1_three (w : CellWrites) :
    p3.FitsCapacity ∧ 0 < p3.H ∧ SingleCallFreshMidMarkers 3 init3 ∧ d1Job 3 p3 w init3 :=
  ⟨p3_cap, by decide, init3_fresh, d1_job p3 w init3 (by decide) rfl⟩

end D1

section D2
open VeriTile.Bench.AllToAllVdev2DOffset
open LaunchModel Collapsed PlanLaunch
open VeriTile.Tests.D2Headline

/-- The two-rank collapsed headline launch, excluding the separate CTA scan.
`D2Pre` constrains cells only, so the state count is supplied explicitly. -/
def d2Job (n : Nat) (P : Params) (reach : ShmemReach) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (d2Launch P (comp P) reach w) s

theorem d2_job (P : Params) (reach : ShmemReach) (w : CellWrites) (s : DistState)
    (size : s.numRanks = 2) : d2Job 2 P reach w s := by
  refine ⟨by decide, size, ?_, ?_⟩
  · intro a ha
    cases h : ctaOf a with
    | some pair =>
      obtain ⟨r, pid⟩ := pair
      rw [ctaOf_eq_some h]
      exact r.isLt
    | none =>
      simp [d2Launch, planLaunch, comp_lane h] at ha
  · intro r
    refine ⟨cta r 0, rfl, ?_⟩
    simp [d2Launch, planLaunch, plan]

theorem d2_two (P : Params) (w : CellWrites) :
    let s := initX P { σ₀ with numRanks := 2 }
    D2Pre P s ∧ d2Job 2 P .global w s :=
  ⟨initX_pre P _, d2_job P .global w _ rfl⟩

theorem d2_p1 (w : CellWrites) :
    let s := initX P1 { σ₀ with numRanks := 2 }
    D2Pre P1 s ∧ d2Job 2 P1 .global w s :=
  d2_two P1 w

end D2

#axiomsClean t07_jobs
/--
info: Trust assumptions used by t07_jobs:
  none
-/
#guard_msgs in
#print_trust_assumptions t07_jobs
#axiomsClean t07_multiNode
/--
info: Trust assumptions used by t07_multiNode:
  none
-/
#guard_msgs in
#print_trust_assumptions t07_multiNode
#axiomsClean d1_job
/--
info: Trust assumptions used by d1_job:
  none
-/
#guard_msgs in
#print_trust_assumptions d1_job
#axiomsClean d1_three
/--
info: Trust assumptions used by d1_three:
  none
-/
#guard_msgs in
#print_trust_assumptions d1_three
#axiomsClean d2_job
/--
info: Trust assumptions used by d2_job:
  none
-/
#guard_msgs in
#print_trust_assumptions d2_job
#axiomsClean d2_two
/--
info: Trust assumptions used by d2_two:
  none
-/
#guard_msgs in
#print_trust_assumptions d2_two
#axiomsClean d2_p1
/--
info: Trust assumptions used by d2_p1:
  none
-/
#guard_msgs in
#print_trust_assumptions d2_p1

end VeriTile.Tests.RankJobLate
