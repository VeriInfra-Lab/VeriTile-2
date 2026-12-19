import bench.tilelang.moe.moe_reduce_rs_proof.Proofs
import bench.tilelang.moe.moe_reduce_rs_proof.Negative
import bench.tilelang.moe.moe_reduce_rs.Kernels
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-!
# K-M.17 (`#196`): Public Concrete Witness Client (`Check.lean`)

Zero `open private`, zero binders on headline witnesses. Instantiates:
1. Positive multi-rank S4 + S7 correctness of `tsLaunch .sys true` on `#195`'s shared concrete
   fixture `Kernels.fixtureRows` (`[[13, 19], [17, 21]]`), with explicit reduction-order readback,
   counter reset verification (`cntAddr = 0`), non-trivial exterior sentinel preservation (`42`),
   closed-form step bound (`≤ 42`), and exact nearest-even BF16 arithmetic.
2. Device-scope downgrade negative witnesses (`sys` → `gpu`): fails both static S5
   `scopeConsistent` and dynamic S4 `DRF` / `Safe` / `ImplementsAll` on the exact same fixture.
3. Stale-flag negative witness (`flagAddr 0 = 1`): fails `DRF`.
-/

namespace VeriTile.Bench.TileScale.MoeReduceRS.Proof.Check

open VeriTile VeriTile.Triton VeriTile.Dist
open VeriTile.Bench.TileScale.MoeReduceRS.Proof

noncomputable section

/-- Canonical physical `CellWrites` backed by `DistState.putCell`. -/
def physWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by unfold DistState.SameLocal DistState.view; cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

/-- Exterior non-TS sentinel cell proving tight frame preservation. -/
def neighborAddr : Addr := ⟨.global 0, "exterior_sentinel", 0⟩

theorem neighborAddr_not_ts : ¬ IsTSCell neighborAddr := by
  intro h
  generalize heq : neighborAddr = p at h
  cases h with
  | gemm _ _ _ _ => have := congrArg Addr.region heq; simp [neighborAddr, gemmAddr] at this
  | cnt _ => have := congrArg Addr.region heq; simp [neighborAddr, cntAddr] at this
  | flag _ => have := congrArg Addr.region heq; simp [neighborAddr, flagAddr] at this
  | symm _ _ _ => have := congrArg Addr.region heq; simp [neighborAddr, symmAddr] at this
  | symmReady _ _ => have := congrArg Addr.region heq; simp [neighborAddr, symmReadyAddr] at this
  | out _ _ => have := congrArg Addr.region heq; simp [neighborAddr, outAddr] at this

/-- Concrete clean initial state: all sync words `0`, exterior sentinel `42`. -/
def cleanInit : DistState where
  numRanks := 2
  cell p := if p = neighborAddr then .of .nat 42 else .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

theorem cleanInit_cleared : ClearedTSFlags cleanInit where
  cntZero r := by
    simp only [cleanInit, ite_eq_right_iff]
    intro h; exact (neighborAddr_not_ts (h ▸ .cnt r)).elim
  flagZero r := by
    simp only [cleanInit, ite_eq_right_iff]
    intro h; exact (neighborAddr_not_ts (h ▸ .flag r)).elim
  symmReadyZero d src := by
    simp only [cleanInit, ite_eq_right_iff]
    intro h; exact (neighborAddr_not_ts (h ▸ .symmReady d src)).elim

/-- Shared `#195` concrete post-GEMM fixture lifted to `ℝ`. -/
def fixtureVals : Fin 2 → Fin 2 → Fin 2 → Fin 2 → ℝ :=
  fun r tok slot col => (Kernels.fixtureRows r tok slot col : ℝ)

/-- Concrete positive witness (zero binders): full S4 + S7 judgment, static S5 scope check,
and closed-form step bound `≤ 42` on `#195`'s two-rank fixture under `.global` and `.ownRank`. -/
theorem check_ts_fixture_judgment :
    (ImplementsAll (tsLaunch .sys Bool.true .global physWrites fixtureVals) cleanInit
        (TSPost fixtureVals cleanInit) ∧
     Completes (tsLaunch .sys Bool.true .global physWrites fixtureVals) cleanInit ∧
     CanCompleteFromEveryPrefix (tsLaunch .sys Bool.true .global physWrites fixtureVals) cleanInit ∧
     scopeConsistent .global (tsReliances .sys .sys) = Bool.true ∧
     (∀ sched f, Run (tsLaunch .sys Bool.true .global physWrites fixtureVals)
       ((tsLaunch .sys Bool.true .global physWrites fixtureVals).initial cleanInit) sched f →
       sched.length ≤ 42)) ∧
    (ImplementsAll (tsLaunch .sys Bool.true .ownRank physWrites fixtureVals) cleanInit
        (TSPost fixtureVals cleanInit) ∧
     Completes (tsLaunch .sys Bool.true .ownRank physWrites fixtureVals) cleanInit ∧
     CanCompleteFromEveryPrefix (tsLaunch .sys Bool.true .ownRank physWrites fixtureVals) cleanInit ∧
     scopeConsistent .ownRank (tsReliances .sys .sys) = Bool.true ∧
     (∀ sched f, Run (tsLaunch .sys Bool.true .ownRank physWrites fixtureVals)
       ((tsLaunch .sys Bool.true .ownRank physWrites fixtureVals).initial cleanInit) sched f →
       sched.length ≤ 42)) :=
  ⟨ts_moe_reduce_rs .global physWrites fixtureVals cleanInit cleanInit_cleared,
   ts_moe_reduce_rs .ownRank physWrites fixtureVals cleanInit cleanInit_cleared⟩

/-- Concrete positive readback witness (zero binders): exists a complete, race-free run on
`fixtureVals`, and EVERY complete run outputs `[[13, 19], [17, 21]]` (matching `Kernels.fixtureExpected`),
resets both producer counters to `0`, and preserves `neighborAddr = 42`. -/
theorem check_ts_fixture_readback :
    (∃ sched f,
      Run (tsLaunch .sys Bool.true .global physWrites fixtureVals)
        ((tsLaunch .sys Bool.true .global physWrites fixtureVals).initial cleanInit) sched f ∧
      Complete f ∧
      f.mem.cell (outAddr 0 0) = .of .bf16 (some 13) ∧
      f.mem.cell (outAddr 0 1) = .of .bf16 (some 19) ∧
      f.mem.cell (outAddr 1 0) = .of .bf16 (some 17) ∧
      f.mem.cell (outAddr 1 1) = .of .bf16 (some 21) ∧
      f.mem.cell (cntAddr 0) = .of .nat 0 ∧
      f.mem.cell (cntAddr 1) = .of .nat 0 ∧
      f.mem.cell neighborAddr = .of .nat 42) := by
  obtain ⟨sched, f, hRun, hDone, _⟩ :=
    ts_completes .global physWrites fixtureVals cleanInit cleanInit_cleared
  have hPost := ts_post cleanInit_cleared hRun hDone
  have hVal : ∀ r col : Fin 2,
      VeriTile.Bench.MoeReduceRS.Reference.output (chunk := 1) tsRankOrder fixtureVals r (0, col) =
        (Kernels.fixtureExpected r col : ℝ) := fun r col =>
    Kernels.fixture_matches_reference r col
  refine ⟨sched, f, hRun, hDone, ?_, ?_, ?_, ?_, hPost.2.2.1 0, hPost.2.2.1 1, ?_⟩
  · rw [hPost.1 0 0, hVal 0 0]; norm_num [Kernels.fixtureExpected]
  · rw [hPost.1 0 1, hVal 0 1]; norm_num [Kernels.fixtureExpected]
  · rw [hPost.1 1 0, hVal 1 0]; norm_num [Kernels.fixtureExpected]
  · rw [hPost.1 1 1, hVal 1 1]; norm_num [Kernels.fixtureExpected]
  · rw [hPost.2.2.2 neighborAddr neighborAddr_not_ts]; simp [cleanInit]

/-- Concrete negative witness (zero binders): downgrading cross-rank scope from `.sys` to `.gpu`
fails BOTH signed S5 `scopeConsistent` and signed S4 `DRF` / `Safe` / `ImplementsAll` on `fixtureVals`. -/
theorem check_ts_scope_downgrade_negative :
    scopeConsistent .global (tsReliances .gpu .gpu) = Bool.false ∧
    scopeConsistent .ownRank (tsReliances .gpu .gpu) = Bool.false ∧
    scopeConsistent .global (tsReliances .gpu .sys) = Bool.false ∧
    scopeConsistent .global (tsReliances .sys .gpu) = Bool.false ∧
    ¬ DRF (tsLaunch .gpu Bool.true .global physWrites fixtureVals) cleanInit ∧
    ¬ Safe (tsLaunch .gpu Bool.true .global physWrites fixtureVals) cleanInit ∧
    ¬ ImplementsAll (tsLaunch .gpu Bool.true .global physWrites fixtureVals) cleanInit
        (TSPost fixtureVals cleanInit) :=
  ⟨(tsScopeConsistent_gpu_fails .global).1,
   (tsScopeConsistent_gpu_fails .ownRank).1,
   (tsScopeConsistent_gpu_fails .global).2.1,
   (tsScopeConsistent_gpu_fails .global).2.2,
   ts_scope_downgrade_not_drf .global physWrites fixtureVals cleanInit cleanInit_cleared,
   ts_scope_downgrade_not_safe .global physWrites fixtureVals cleanInit cleanInit_cleared,
   ts_scope_downgrade_not_implementsAll .global physWrites fixtureVals cleanInit cleanInit_cleared _⟩

/-- Stale initial state (`flagAddr 0 = 1`, stale sentinel `99` in `gemm_out`). -/
def staleInit : DistState where
  numRanks := 2
  cell p :=
    if p = flagAddr 0 then .of .nat 1
    else if p.region = "gemm_out" then .of .bf16 (some 99)
    else .of .nat 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

/-- Concrete stale-flag negative witness (zero binders): stale `flagAddr 0 = 1` breaks `DRF`. -/
theorem check_ts_stale_flag_negative :
    ¬ DRF (tsLaunch .sys Bool.true .global physWrites fixtureVals) staleInit :=
  ts_stale_flag_not_drf .global physWrites fixtureVals staleInit (fun _ _ _ => 99)
    (by simp [staleInit])
    (fun tok slot col => by
      dsimp only [staleInit]
      have hne : gemmAddr 0 tok slot col ≠ flagAddr 0 := fun e => by
        have := congrArg Addr.region e; simp [gemmAddr, flagAddr] at this
      rw [if_neg hne]
      simp [gemmAddr])

#axiomsClean check_ts_fixture_judgment
#axiomsClean check_ts_fixture_readback
#axiomsClean check_ts_scope_downgrade_negative
#axiomsClean check_ts_stale_flag_negative

/--
info: Trust assumptions used by check_ts_fixture_judgment:
  none
-/
#guard_msgs in
#print_trust_assumptions check_ts_fixture_judgment

/--
info: Trust assumptions used by check_ts_fixture_readback:
  none
-/
#guard_msgs in
#print_trust_assumptions check_ts_fixture_readback

/--
info: Trust assumptions used by check_ts_scope_downgrade_negative:
  none
-/
#guard_msgs in
#print_trust_assumptions check_ts_scope_downgrade_negative

/--
info: Trust assumptions used by check_ts_stale_flag_negative:
  none
-/
#guard_msgs in
#print_trust_assumptions check_ts_stale_flag_negative

end
end VeriTile.Bench.TileScale.MoeReduceRS.Proof.Check
