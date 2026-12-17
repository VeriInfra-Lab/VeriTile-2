import VeriTile.Dist.RankJob
import bench.dist.tutorials.T04.Contract
import bench.dist.tutorials.T04.Proofs.QuantFinalMemory
import tests.lean.dist.FetchAddObservation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.IntervalCases

/-! #1787 / #2035. Rank-job predicates for T04's signed launch families:
- K6 (`all_to_all_kernel`, repaired dispatch and combine on `hostReturnLaunch`),
- K8 (`_quant_kernel_fixed` on per-rank `quantFixedLaunch` slices),
- K9 (`_dequant_kernel` on per-rank `dequantLaunch` slices).

These predicates check the rank roster (`0 .. n - 1`, one nonempty launch slice per
rank, `s.numRanks = n`) at the signed configurations on `main`. They add no premises
to any signed statement, do not modify `VeriTile/Dist/RankJob.lean`, and do not merge
the per-rank K8/K9 memory judgments into one concurrent execution. -/

namespace VeriTile.Tests.RankJobT04

open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench.T04
open VeriTile.Bench.T04.Proofs.QuantFinalMemory
open VeriTile.Tests.FetchAddObservation (putCellWrites)

/-! ## Shared per-rank slice helper for single-rank `pureGridLaunch` kernels (K8, K9) -/

/-- One nonempty single-rank launch slice for each rank `0 .. n - 1` with `s.numRanks = n`,
matching the signed single-rank `pureGridLaunch` presentation of K8 and K9
(cf. `RankJobD6.Slices`). -/
def RankSlices (n : Nat) (l : Fin n → Launch P) (s : DistState) : Prop :=
  0 < n ∧ s.numRanks = n ∧ ∀ r : Fin n,
    (∀ a, ((l r).start a).isSome → a.rankOf = r.val) ∧
    ∃ a, ((l r).start a).isSome

private theorem pureGridLaunch_slices (body : List Stmt) (n : Nat) (gridSize : Nat → Nat)
    (symm : RegionName → Bool) (reach : ShmemReach) (w : CellWrites) {s : DistState}
    (pos : 0 < n) (nonempty : ∀ r < n, 0 < gridSize r) (size : s.numRanks = n) :
    RankSlices n (fun r => pureGridLaunch body r.val (gridSize r.val) symm reach w) s := by
  refine ⟨pos, size, fun r => ⟨?_, gridAgent r.val 0, ?_⟩⟩
  · intro a active
    cases a with
    | cta c =>
      simp only [pureGridLaunch] at active
      split at active
      · next h => exact h.1
      · cases active
    | rank _ | group _ _ | thread _ _ _ => cases active
  · simp [pureGridLaunch, gridAgent, gridCta, nonempty r.val r.isLt]

private theorem pureGridLaunch_not_multirank (body : List Stmt) (n : Nat) (hn : 2 ≤ n)
    (rank : Rank) (gridSize : Nat) (symm : RegionName → Bool)
    (reach : ShmemReach) (w : CellWrites) (s : DistState) :
    ¬ RankJob n (pureGridLaunch body rank gridSize symm reach w) s := by
  intro job
  have hOther : ∃ r : Fin n, r.val ≠ rank := by
    by_cases h0 : rank = 0
    · exact ⟨⟨1, by omega⟩, by simp [h0]⟩
    · exact ⟨⟨0, by omega⟩, Ne.symm h0⟩
  obtain ⟨r, hne⟩ := hOther
  obtain ⟨a, ha, active⟩ := job.represented r
  cases a with
  | cta c =>
    simp only [pureGridLaunch] at active
    split at active
    · next h =>
      have hrank : c.rank = r.val := ha
      exact hne (hrank.symm.trans h.1)
    · cases active
  | rank _ | group _ _ | thread _ _ _ => cases active

#axiomsClean pureGridLaunch_slices
/--
info: Trust assumptions used by pureGridLaunch_slices:
  none
-/
#guard_msgs in
#print_trust_assumptions pureGridLaunch_slices
#axiomsClean pureGridLaunch_not_multirank
/--
info: Trust assumptions used by pureGridLaunch_not_multirank:
  none
-/
#guard_msgs in
#print_trust_assumptions pureGridLaunch_not_multirank

/-! ## K6: T04 repaired `all_to_all_kernel` dispatch and combine (`hostReturnLaunch`) -/

section K6

/-- K6 rank-job predicate on the signed full-grid host-return launch (`hostReturnLaunch`),
covering both repaired dispatch (`dispatchParams`) and combine (`combineParams`) across
`W` ranks (`W × W` CTAs plus `W` per-rank host-return actors), arbitrary `ShmemReach`,
and arbitrary `CellWrites`. No signed statement currently uses `k6Job`. -/
def k6Job (n : Nat) (p : GridParams) (reach : ShmemReach) (w : CellWrites) (s : DistState) : Prop :=
  RankJob n (hostReturnLaunch p reach w) s

/-- Symbolic rank-job proof for K6 at any positive world size `p.W` (dispatch or combine). -/
theorem k6_of_size (p : GridParams) (reach : ShmemReach) (w : CellWrites) {s : DistState}
    (pos : 0 < p.W) (size : s.numRanks = p.W) :
    k6Job p.W p reach w s := by
  refine ⟨pos, size, ?_, ?_⟩
  · intro a active
    dsimp only [hostReturnLaunch, HostReturnGrid.launch] at active
    by_cases hact : ((GridCompleted.Params.agentRoute p.W a).isSome ||
        (HostReturnGrid.hostRank p.W a).isSome) = Bool.true
    · rw [Bool.or_eq_true] at hact
      rcases hact with hroute | hhost
      · cases hr : GridCompleted.Params.agentRoute p.W a with
        | none => simp [hr] at hroute
        | some q =>
          rw [GridCompleted.Params.owner_of_agentRoute hr]
          exact q.1.isLt
      · cases hh : HostReturnGrid.hostRank p.W a with
        | none => simp [hh] at hhost
        | some d =>
          rw [HostReturnGrid.hostActor_of_hostRank hh]
          exact d.isLt
    · simp [hact] at active
  · intro r
    refine ⟨Delivered.owner (r, r), rfl, ?_⟩
    simp [hostReturnLaunch, HostReturnGrid.launch, GridCompleted.Params.agentRoute_owner]

/-- Every rank in K6 starts both all `p.W` of its CTAs and its host-return actor. -/
theorem k6_active_roles (p : GridParams) (reach : ShmemReach) (w : CellWrites) :
    (∀ s d : Fin p.W, ((hostReturnLaunch p reach w).start (Delivered.owner (s, d))).isSome) ∧
    (∀ d : Fin p.W, ((hostReturnLaunch p reach w).start (hostActor d)).isSome) := by
  refine ⟨fun s d => ?_, fun d => ?_⟩
  · simp [hostReturnLaunch, HostReturnGrid.launch, GridCompleted.Params.agentRoute_owner]
  · simp [hostReturnLaunch, HostReturnGrid.launch, HostReturnGrid.hostRank_hostActor]

/-- Changing `numRanks` alone cannot make `hostReturnLaunch` a job of any rank count
other than `p.W`. -/
theorem k6Job_rank_count_eq {n : Nat} {p : GridParams} {reach : ShmemReach} {w : CellWrites}
    {s : DistState} (job : k6Job n p reach w s) : n = p.W := by
  have hWpos : 0 < p.W := by
    by_contra h0
    have hWz : p.W = 0 := by omega
    obtain ⟨a, _, active⟩ := job.represented ⟨0, job.positive⟩
    have hR : GridCompleted.Params.agentRoute p.W a = none := by
      cases a with
      | cta c =>
        rcases c with ⟨r, pids⟩
        cases pids with
        | nil => rfl
        | cons k rest =>
          cases rest with
          | nil => simp [GridCompleted.Params.agentRoute, hWz]
          | cons _ _ => rfl
      | _ => rfl
    have hH : HostReturnGrid.hostRank p.W a = none := by
      cases a with
      | rank r => simp [HostReturnGrid.hostRank, hWz]
      | _ => rfl
    simp [hostReturnLaunch, HostReturnGrid.launch, hR, hH] at active
  have fixed : RankJob p.W (hostReturnLaunch p reach w) { s with numRanks := p.W } :=
    k6_of_size p reach w hWpos rfl
  obtain ⟨a, ha, alive⟩ := fixed.represented ⟨p.W - 1, by omega⟩
  have lo := job.bounded a alive
  change a.rankOf = p.W - 1 at ha
  rw [ha] at lo
  change p.W - 1 < n at lo
  by_contra hne
  have hgt : p.W < n := by omega
  obtain ⟨b, hb, active⟩ := job.represented ⟨p.W, hgt⟩
  have hi := fixed.bounded b active
  change b.rankOf = p.W at hb
  rw [hb] at hi
  exact Nat.lt_irrefl p.W hi

private def k6Counts : Nat → Nat → Nat
  | 0, 0 => 1
  | 0, 1 => 2
  | 0, 2 => 0
  | 1, 0 => 0
  | 1, 1 => 1
  | 1, 2 => 2
  | 2, 0 => 1
  | 2, 1 => 3
  | 2, 2 => 0
  | _, _ => 0

private def k6SplitWord (pe pos : Nat) : Int :=
  if pos % 2 < 1 then k6Counts pe (pos / 2) else HostLayout.before (k6Counts pe) (pos / 2)

private noncomputable def k6SignedState : DistState :=
  { (DistState.single default) with
    numRanks := 3
    cell := fun addr =>
      match addr.space, addr.region with
      | .global _, "flag" => .of .nat 0
      | .global _, "t04_host_join" => .of .nat 0
      | .global rank, "splits_src" => .of .int (k6SplitWord rank addr.offset)
      | _, _ => .of .bf16 (some 1) }

private abbrev k6DispP : GridParams := dispatchParams Bool.true 3 1 4 128 1 2 k6Counts
private abbrev k6CombP : GridParams := combineParams Bool.true 3 1 4 128 1 3 k6Counts

/-- Concrete non-vacuous witness at K6's signed 3-rank host-width configuration
(`W = 3, e = 1, M = 4, H = 128, bank = 1`) for both repaired dispatch (`roundCount = 2`)
and combine (`roundCount = 3`), together with all signed launch preconditions. -/
theorem k6Job_witness (reach : ShmemReach) :
    k6DispP.FitsCapacity ∧ k6CombP.FitsCapacity ∧
    k6DispP.InitializedSignals k6SignedState ∧ k6CombP.InitializedSignals k6SignedState ∧
    FreshSignals k6DispP k6SignedState ∧ FreshSignals k6CombP k6SignedState ∧
    HeaderInput 3 1 k6Counts k6SignedState ∧ InitializedJoinWords 3 k6SignedState ∧
    k6Job 3 k6DispP reach putCellWrites k6SignedState ∧
    k6Job 3 k6CombP reach putCellWrites k6SignedState := by
  have hcap : k6DispP.FitsCapacity := by
    intro s d; fin_cases s <;> fin_cases d <;> decide +revert
  have hhdr : HeaderInput 3 1 k6Counts k6SignedState := by
    rintro ⟨s, d⟩ j hj
    fin_cases s <;> fin_cases d <;> interval_cases j <;> rfl
  have hfreshD : FreshSignals k6DispP k6SignedState := by
    intro q h; change (MemCell.of .nat 0).readAs .nat = some 2 at h; cases h
  have hfreshC : FreshSignals k6CombP k6SignedState := by
    intro q h; change (MemCell.of .nat 0).readAs .nat = some 3 at h; cases h
  exact ⟨hcap, hcap, fun _ => ⟨0, rfl⟩, fun _ => ⟨0, rfl⟩, hfreshD, hfreshC, hhdr,
    fun _ => rfl, k6_of_size k6DispP reach putCellWrites (by decide) rfl,
    k6_of_size k6CombP reach putCellWrites (by decide) rfl⟩

/-- Negative checks for `k6Job`: rejects wrong rank counts (even with matching `numRanks`),
mismatched state `numRanks`, empty `W = 0` grids, and a launch missing rank 0's slice. -/
theorem k6Job_negatives (reach : ShmemReach) :
    ¬ k6Job 2 k6DispP reach putCellWrites { k6SignedState with numRanks := 2 } ∧
    ¬ k6Job 4 k6CombP reach putCellWrites { k6SignedState with numRanks := 4 } ∧
    ¬ k6Job 3 k6DispP reach putCellWrites { k6SignedState with numRanks := 2 } ∧
    (∀ n s, ¬ k6Job n (dispatchParams Bool.true 0 1 4 128 1 2 k6Counts) reach putCellWrites s) ∧
    ¬ RankJob 3
        { hostReturnLaunch k6DispP reach putCellWrites with
          start := fun a =>
            if a.rankOf = 0 then none
            else (hostReturnLaunch k6DispP reach putCellWrites).start a }
        k6SignedState := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro h; exact absurd (k6Job_rank_count_eq h) (by decide)
  · intro h; exact absurd (k6Job_rank_count_eq h) (by decide)
  · intro h; have hs := h.size; simp at hs
  · intro n s h
    have h0 : n = 0 := k6Job_rank_count_eq h
    have hpos := h.positive
    omega
  · intro h
    obtain ⟨a, ha, active⟩ := h.represented ⟨0, by decide⟩
    change a.rankOf = 0 at ha
    simp [ha] at active

#axiomsClean k6_of_size
/--
info: Trust assumptions used by k6_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k6_of_size
#axiomsClean k6_active_roles
/--
info: Trust assumptions used by k6_active_roles:
  none
-/
#guard_msgs in
#print_trust_assumptions k6_active_roles
#axiomsClean k6Job_rank_count_eq
/--
info: Trust assumptions used by k6Job_rank_count_eq:
  none
-/
#guard_msgs in
#print_trust_assumptions k6Job_rank_count_eq
#axiomsClean k6Job_witness
/--
info: Trust assumptions used by k6Job_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k6Job_witness
#axiomsClean k6Job_negatives
/--
info: Trust assumptions used by k6Job_negatives:
  none
-/
#guard_msgs in
#print_trust_assumptions k6Job_negatives

end K6

/-! ## Shared register-state helpers for K8 and K9 witnesses -/

private def quantNoSymm : RegionName → Bool := fun _ => Bool.false

private def quantRegs (m : Nat) : RegFile
  | .int, [], "m" => some (Tile.scalar (m : Int))
  | _, _, _ => none

private def quantState (numRanks : Nat) (rowsOf : Nat → Nat) : DistState where
  numRanks := numRanks
  cell := fun _ => MemCell.of .nat 0
  context := fun a =>
    { regs := quantRegs (rowsOf a.rankOf)
      undef := fun _ _ => 0
      numPids := fun _ => 0 }

/-! ## K8: T04 repaired `_quant_kernel_fixed` (`quantFixedLaunch`) -/

section K8

/-- K8 rank-job predicate: one nonempty repaired `_quant_kernel_fixed` launch slice
(`quantFixedLaunch`) per rank `0 .. n - 1` with `s.numRanks = n` (cf. `RankJobD6.Slices`).
`gridSize : Nat → Nat` supplies each rank's 1-D CTA count (e.g. `cdiv(m r, 16)` in the
T04 host wrapper). No signed statement currently uses `k8Job`. -/
def k8Job (n : Nat) (out outScale t : RegionName) (N G BM : Nat)
    (gridSize : Nat → Nat) (symm : RegionName → Bool)
    (reach : ShmemReach) (w : CellWrites) (s : DistState) : Prop :=
  RankSlices n
    (fun r => quantFixedLaunch out outScale t N G BM r.val (gridSize r.val) symm reach w) s

/-- Symbolic rank-job proof for K8 at any positive rank count `n` and nonempty per-rank grids. -/
theorem k8_of_size (n : Nat) (out outScale t : RegionName) (N G BM : Nat)
    (gridSize : Nat → Nat) (symm : RegionName → Bool)
    (reach : ShmemReach) (w : CellWrites) {s : DistState}
    (pos : 0 < n) (nonempty : ∀ r < n, 0 < gridSize r) (size : s.numRanks = n) :
    k8Job n out outScale t N G BM gridSize symm reach w s :=
  pureGridLaunch_slices _ n gridSize symm reach w pos nonempty size

/-- Host specialization (`T04:410–420`: `BM = 16, FP8_GSIZE = 128, grid r = cdiv(m r, 16)`). -/
theorem k8_host_of_size (n : Nat) (out outScale t : RegionName) (N : Nat)
    (m : Nat → Nat) (symm : RegionName → Bool)
    (reach : ShmemReach) (w : CellWrites) {s : DistState}
    (pos : 0 < n) (rowsPos : ∀ r < n, 0 < m r) (size : s.numRanks = n) :
    k8Job n out outScale t N 128 16 (fun r => (m r + 16 - 1) / 16) symm reach w s :=
  k8_of_size n out outScale t N 128 16 (fun r => (m r + 16 - 1) / 16) symm reach w
    pos (fun r hr => by have := rowsPos r hr; dsimp only; omega) size

private def k8Out : RegionName := ⟨"out"⟩
private def k8OutScale : RegionName := ⟨"out_scale"⟩
private def k8T : RegionName := ⟨"t"⟩

/-- Concrete non-vacuous witness at K8's signed host configuration (`N = 256, FP8_GSIZE = 128,
BM = 16, m = 17, grid = (2,)`) across `n = 2` ranks, with `QuantInit` and signed region
conditions satisfied on every rank. -/
theorem k8Job_witness (reach : ShmemReach) :
    let s := quantState 2 (fun _ => 17)
    128 ∣ 256 ∧
    PlainRegion k8Out ∧ PlainRegion k8OutScale ∧ PlainRegion k8T ∧
    k8Out ≠ k8T ∧ k8OutScale ≠ k8T ∧ k8Out ≠ k8OutScale ∧
    (∀ r : Fin 2, QuantInit r.val ((17 + 16 - 1) / 16) 17 s) ∧
    k8Job 2 k8Out k8OutScale k8T 256 128 16 (fun _ => (17 + 16 - 1) / 16)
      quantNoSymm reach putCellWrites s := by
  refine ⟨⟨2, rfl⟩, by simp [PlainRegion, k8Out], by simp [PlainRegion, k8OutScale],
    by simp [PlainRegion, k8T], by decide, by decide, by decide, ?_, ?_⟩
  · intro r p _
    rfl
  · exact k8_host_of_size 2 k8Out k8OutScale k8T 256 (fun _ => 17)
      quantNoSymm reach putCellWrites (by decide) (fun _ _ => Nat.succ_pos _) rfl

/-- Negative checks for `k8Job`: rejects zero ranks, wrong state `numRanks`, an empty
rank slice (`gridSize r = 0`), a duplicate rank-0 slice in slot 1, and a single-rank
`quantFixedLaunch` masquerading as a multi-rank `RankJob`. -/
theorem k8Job_negatives (reach : ShmemReach) :
    let s := quantState 2 (fun _ => 17)
    ¬ k8Job 0 k8Out k8OutScale k8T 256 128 16 (fun _ => 2)
        quantNoSymm reach putCellWrites (quantState 0 (fun _ => 17)) ∧
    ¬ k8Job 2 k8Out k8OutScale k8T 256 128 16 (fun _ => 2)
        quantNoSymm reach putCellWrites { s with numRanks := 1 } ∧
    ¬ k8Job 3 k8Out k8OutScale k8T 256 128 16 (fun _ => 2)
        quantNoSymm reach putCellWrites s ∧
    ¬ k8Job 2 k8Out k8OutScale k8T 256 128 16 (fun r => if r = 0 then 2 else 0)
        quantNoSymm reach putCellWrites s ∧
    ¬ RankSlices 2
        (fun _ => quantFixedLaunch k8Out k8OutScale k8T 256 128 16 0 2
          quantNoSymm reach putCellWrites) s ∧
    ¬ RankJob 2
        (quantFixedLaunch k8Out k8OutScale k8T 256 128 16 0 2
          quantNoSymm reach putCellWrites) s := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro h; exact Nat.lt_irrefl 0 h.1
  · intro h; have hs := h.2.1; simp at hs
  · intro h; have hs := h.2.1; simp [quantState] at hs
  · intro h
    obtain ⟨a, active⟩ := (h.2.2 ⟨1, by decide⟩).2
    cases a with
    | cta c => simp [quantFixedLaunch, pureGridLaunch] at active
    | rank _ | group _ _ | thread _ _ _ => cases active
  · intro h
    have hbound := (h.2.2 ⟨1, by decide⟩).1 (gridAgent 0 0)
    have hact : ((quantFixedLaunch k8Out k8OutScale k8T 256 128 16 0 2
        quantNoSymm reach putCellWrites).start (gridAgent 0 0)).isSome := by
      simp [quantFixedLaunch, pureGridLaunch, gridAgent, gridCta]
    have h01 := hbound hact
    simp [gridAgent, gridCta, Agent.rankOf] at h01
  · exact pureGridLaunch_not_multirank _ 2 (by decide) 0 2 quantNoSymm reach putCellWrites _

#axiomsClean k8_of_size
/--
info: Trust assumptions used by k8_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k8_of_size
#axiomsClean k8_host_of_size
/--
info: Trust assumptions used by k8_host_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k8_host_of_size
#axiomsClean k8Job_witness
/--
info: Trust assumptions used by k8Job_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k8Job_witness
#axiomsClean k8Job_negatives
/--
info: Trust assumptions used by k8Job_negatives:
  none
-/
#guard_msgs in
#print_trust_assumptions k8Job_negatives

end K8

/-! ## K9: T04 `_dequant_kernel` (`dequantLaunch`) -/

section K9

/-- K9 rank-job predicate: one nonempty `_dequant_kernel` launch slice (`dequantLaunch`)
per rank `0 .. n - 1` with `s.numRanks = n` (cf. `RankJobD6.Slices`).
`gridSize : Nat → Nat` supplies each rank's 1-D CTA count (e.g. `cdiv(m r, 16)` in the
T04 host wrapper, where post-dispatch token counts may vary across ranks).
No signed statement currently uses `k9Job`. -/
def k9Job (n : Nat) (out input scales : RegionName) (N G BM : Nat)
    (gridSize : Nat → Nat) (symm : RegionName → Bool)
    (reach : ShmemReach) (w : CellWrites) (s : DistState) : Prop :=
  RankSlices n
    (fun r => dequantLaunch out input scales N G BM r.val (gridSize r.val) symm reach w) s

/-- Symbolic rank-job proof for K9 at any positive rank count `n` and nonempty per-rank grids. -/
theorem k9_of_size (n : Nat) (out input scales : RegionName) (N G BM : Nat)
    (gridSize : Nat → Nat) (symm : RegionName → Bool)
    (reach : ShmemReach) (w : CellWrites) {s : DistState}
    (pos : 0 < n) (nonempty : ∀ r < n, 0 < gridSize r) (size : s.numRanks = n) :
    k9Job n out input scales N G BM gridSize symm reach w s :=
  pureGridLaunch_slices _ n gridSize symm reach w pos nonempty size

/-- Host specialization (`T04:423–428`: `BM = 16, FP8_GSIZE = 128, grid r = cdiv(m r, 16)`). -/
theorem k9_host_of_size (n : Nat) (out input scales : RegionName) (N : Nat)
    (m : Nat → Nat) (symm : RegionName → Bool)
    (reach : ShmemReach) (w : CellWrites) {s : DistState}
    (pos : 0 < n) (rowsPos : ∀ r < n, 0 < m r) (size : s.numRanks = n) :
    k9Job n out input scales N 128 16 (fun r => (m r + 16 - 1) / 16) symm reach w s :=
  k9_of_size n out input scales N 128 16 (fun r => (m r + 16 - 1) / 16) symm reach w
    pos (fun r hr => by have := rowsPos r hr; dsimp only; omega) size

private def k9Out : RegionName := ⟨"out"⟩
private def k9Input : RegionName := ⟨"input"⟩
private def k9Scales : RegionName := ⟨"scales"⟩

private def k9Rows : Nat → Nat
  | 0 => 17
  | _ => 5

/-- Concrete non-vacuous witness at K9's signed host configuration (`N = 256, FP8_GSIZE = 128,
BM = 16`) across `n = 2` ranks with per-rank token counts (`m 0 = 17` -> 2 CTAs,
`m 1 = 5` -> 1 CTA), with `DequantInit` and signed region conditions satisfied on every rank. -/
theorem k9Job_witness (reach : ShmemReach) :
    let s := quantState 2 k9Rows
    128 ∣ 256 ∧
    PlainRegion k9Out ∧ PlainRegion k9Input ∧ PlainRegion k9Scales ∧
    k9Out ≠ k9Input ∧ k9Out ≠ k9Scales ∧
    (∀ r : Fin 2, DequantInit r.val ((k9Rows r.val + 16 - 1) / 16) (k9Rows r.val) s) ∧
    k9Job 2 k9Out k9Input k9Scales 256 128 16 (fun r => (k9Rows r + 16 - 1) / 16)
      quantNoSymm reach putCellWrites s := by
  refine ⟨⟨2, rfl⟩, by simp [PlainRegion, k9Out], by simp [PlainRegion, k9Input],
    by simp [PlainRegion, k9Scales], by decide, by decide, ?_, ?_⟩
  · intro r p _
    rfl
  · exact k9_host_of_size 2 k9Out k9Input k9Scales 256 k9Rows
      quantNoSymm reach putCellWrites (by decide)
      (fun r hr => by interval_cases r <;> decide) rfl

/-- Negative checks for `k9Job`: rejects zero ranks, wrong state `numRanks`, an empty
rank slice (`gridSize r = 0`), a duplicate rank-0 slice in slot 1, and a single-rank
`dequantLaunch` masquerading as a multi-rank `RankJob`. -/
theorem k9Job_negatives (reach : ShmemReach) :
    let s := quantState 2 k9Rows
    ¬ k9Job 0 k9Out k9Input k9Scales 256 128 16 (fun _ => 2)
        quantNoSymm reach putCellWrites (quantState 0 k9Rows) ∧
    ¬ k9Job 2 k9Out k9Input k9Scales 256 128 16 (fun _ => 2)
        quantNoSymm reach putCellWrites { s with numRanks := 1 } ∧
    ¬ k9Job 3 k9Out k9Input k9Scales 256 128 16 (fun _ => 2)
        quantNoSymm reach putCellWrites s ∧
    ¬ k9Job 2 k9Out k9Input k9Scales 256 128 16 (fun r => if r = 0 then 2 else 0)
        quantNoSymm reach putCellWrites s ∧
    ¬ RankSlices 2
        (fun _ => dequantLaunch k9Out k9Input k9Scales 256 128 16 0 2
          quantNoSymm reach putCellWrites) s ∧
    ¬ RankJob 2
        (dequantLaunch k9Out k9Input k9Scales 256 128 16 0 2
          quantNoSymm reach putCellWrites) s := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro h; exact Nat.lt_irrefl 0 h.1
  · intro h; have hs := h.2.1; simp at hs
  · intro h; have hs := h.2.1; simp [quantState] at hs
  · intro h
    obtain ⟨a, active⟩ := (h.2.2 ⟨1, by decide⟩).2
    cases a with
    | cta c => simp [dequantLaunch, pureGridLaunch] at active
    | rank _ | group _ _ | thread _ _ _ => cases active
  · intro h
    have hbound := (h.2.2 ⟨1, by decide⟩).1 (gridAgent 0 0)
    have hact : ((dequantLaunch k9Out k9Input k9Scales 256 128 16 0 2
        quantNoSymm reach putCellWrites).start (gridAgent 0 0)).isSome := by
      simp [dequantLaunch, pureGridLaunch, gridAgent, gridCta]
    have h01 := hbound hact
    simp [gridAgent, gridCta, Agent.rankOf] at h01
  · exact pureGridLaunch_not_multirank _ 2 (by decide) 0 2 quantNoSymm reach putCellWrites _

#axiomsClean k9_of_size
/--
info: Trust assumptions used by k9_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k9_of_size
#axiomsClean k9_host_of_size
/--
info: Trust assumptions used by k9_host_of_size:
  none
-/
#guard_msgs in
#print_trust_assumptions k9_host_of_size
#axiomsClean k9Job_witness
/--
info: Trust assumptions used by k9Job_witness:
  none
-/
#guard_msgs in
#print_trust_assumptions k9Job_witness
#axiomsClean k9Job_negatives
/--
info: Trust assumptions used by k9Job_negatives:
  none
-/
#guard_msgs in
#print_trust_assumptions k9Job_negatives

end K9

end VeriTile.Tests.RankJobT04
