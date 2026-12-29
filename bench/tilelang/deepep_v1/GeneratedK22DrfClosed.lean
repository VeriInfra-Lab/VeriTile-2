import bench.tilelang.deepep_v1.GeneratedK22DrfTransfer
import VeriTile.TileLang.Scale.StepScoped
import VeriTile.Dist.Protocol.Basic

/-! # K22: `hc`, `hesc` and `hDL` discharged (#2597, writer 1, round 67)

Rows 479–480 are signed (owner list 87 item 4, 2026-12-29); the other theorems are unsigned. Step 2 of the tier-A plan on #2597: the three named closed premises of
`k22_generated_drf` and `k22_generated_drf_nonvacuousJoint` are proved here, from #3025
(`LoweredAllocs`, `K22EscapeLabels` kernel-provable) and #3022 (`DL135StepScoped`). No file of
either writer, no signed statement, no frozen definition, no ledger result and no limits-table state
changes.

- `k22WCfg_loweredAllocs : LoweredAllocs k22WCfg`: `GeneratedLayout.loweredAllocs_all`, which
  reads #3025's `Program.threadBody_ok_allocs_of_eq` (the ∃ form of `k22LoweredAllocs_ok`, by
  `decide +kernel`) through `genLowered`.
- `k22EscapeLabels_holds : K22EscapeLabels`: #3025's `DSL.atomicName_toString_eq` on both labels.
- `k22DL135StepScoped : GeneratedLayout.DL135StepScoped`: #3022's `Scale.Nested.dl135StepScoped`;
  the two `DL135StepScoped` (and `ScopedCursorsW`) definitions have the same body.

The corollaries `k22_generated_drf_closed` and `k22_generated_drf_nonvacuousJoint_closed` have the
conclusions of the two theorems; their binders are `tk`, the input requirement `hrng` (`tk` within
`int32`), `env0` and `initH`. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer
open VeriTile.Dist
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout

/-- UNSIGNED (round 67). **`hc`**: the lowering of `genProgram k22WCfg` succeeds and its records
are `k22Allocs` (#3025, `decide +kernel`; `loweredAllocs_all`). -/
theorem k22WCfg_loweredAllocs : LoweredAllocs k22WCfg := loweredAllocs_all k22WCfg

/-- UNSIGNED (round 67). **`hesc`**: both range labels print unchanged (#3025). -/
theorem k22EscapeLabels_holds : K22EscapeLabels :=
  ⟨VeriTile.TileLang.DSL.atomicName_toString_eq, VeriTile.TileLang.DSL.atomicName_toString_eq⟩

/-- UNSIGNED (round 67). **`hDL`**: #3022's proof of `DL135StepScoped`, at this module's copy of
the definition. -/
theorem k22DL135StepScoped : GeneratedLayout.DL135StepScoped :=
  VeriTile.TileLang.Scale.Nested.dl135StepScoped

/-- SIGNED: data row 479 (owner list 87 item 4). **`k22_generated_drf` with `hc`, `hesc` and `hDL`
discharged.** Binders: `tk`, `hrng` (`tk` within `int32`), `env0`, `initH`. -/
theorem k22_generated_drf_closed (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env0 : Dist.Launch Unit) (initH : DistState) :
    DRF (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      (k22WMemTk tk) :=
  k22_generated_drf tk hrng env0 initH k22WCfg_loweredAllocs k22EscapeLabels_holds
    k22DL135StepScoped

/-- SIGNED: data row 480 (owner list 87 item 4). **`k22_generated_drf_nonvacuousJoint` with `hc`, `hesc` and
`hDL` discharged.** Binders: `tk`, `hrng` (`tk` within `int32`), `env0`, `initH`. -/
theorem k22_generated_drf_nonvacuousJoint_closed (tk : Fin 64 → Fin 8 → Int)
    (hrng : ∀ (t : Fin 64) (j : Fin 8), -2^31 ≤ tk t j ∧ tk t j < 2^31)
    (env0 : Dist.Launch Unit) (initH : DistState) :
    DRF (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
      (k22WMemTk tk) ∧
    ∃ sched s, Run (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
        k22WClear) ((genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg
          k22WClear).initial (k22WMemTk tk)) sched s ∧
      ∃ i j x y p k k' m m', i < j ∧ s.history[i]? = some x ∧ s.history[j]? = some y ∧
        x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
        ¬ Mode.AtomicFor x.owner y.owner m m' ∧ x.owner ≠ y.owner ∧
        HB (genLaunchC (k22WEnvR env0) (k22WMemTk tk) k22WThreadsF k22WVals k22WCfg k22WClear)
          s.history p i j :=
  k22_generated_drf_nonvacuousJoint tk hrng env0 initH k22WCfg_loweredAllocs
    k22EscapeLabels_holds k22DL135StepScoped

/-- UNSIGNED (round 68). **Witness of `k22_generated_drf_closed` and
`k22_generated_drf_nonvacuousJoint_closed`** (`check_frozen_witnesses.py`). The instance: `tk = 0`
(every `topk_idx` entry 0, within `int32`; a degenerate input, all tokens pick expert 0),
`env0 = Protocol.Examples.exampleEnv Protocol.Examples.writes`, `initH = exampleState`. The joint
row gives a run of the generated launch from its initial configuration with a non-empty history,
and the conclusion of `k22_generated_drf_closed` applies to that run: its history has no data
race. -/
theorem k22_generated_drf_closed_witness :
    ∃ sched s, Run (genLaunchC (k22WEnvR (Protocol.Examples.exampleEnv Protocol.Examples.writes))
        (k22WMemTk fun _ _ => 0) k22WThreadsF k22WVals k22WCfg k22WClear)
      ((genLaunchC (k22WEnvR (Protocol.Examples.exampleEnv Protocol.Examples.writes))
        (k22WMemTk fun _ _ => 0) k22WThreadsF k22WVals k22WCfg k22WClear).initial
          (k22WMemTk fun _ _ => 0)) sched s ∧
      s.history ≠ [] ∧
      ¬ DataRace (genLaunchC (k22WEnvR (Protocol.Examples.exampleEnv Protocol.Examples.writes))
        (k22WMemTk fun _ _ => 0) k22WThreadsF k22WVals k22WCfg k22WClear) s.history := by
  have hrng : ∀ (t : Fin 64) (j : Fin 8),
      -2^31 ≤ (fun _ _ => (0 : Int)) t j ∧ (fun _ _ => (0 : Int)) t j < 2^31 :=
    fun _ _ => by norm_num
  obtain ⟨-, sched, s, hrun, i, -, x, -, -, -, -, -, -, -, hx, -⟩ :=
    k22_generated_drf_nonvacuousJoint_closed _ hrng
      (Protocol.Examples.exampleEnv Protocol.Examples.writes) Protocol.Examples.exampleState
  refine ⟨sched, s, hrun, fun h => by simp [h] at hx, ?_⟩
  exact k22_generated_drf_closed _ hrng _ Protocol.Examples.exampleState sched s hrun

#print axioms k22_generated_drf_closed_witness

-- Client trust prints of the signed rows 479–480 (owner list 87 item 4).
/--
info: Trust assumptions used by k22_generated_drf_closed:
  none
-/
#guard_msgs in
#print_trust_assumptions k22_generated_drf_closed

/--
info: Trust assumptions used by k22_generated_drf_nonvacuousJoint_closed:
  none
-/
#guard_msgs in
#print_trust_assumptions k22_generated_drf_nonvacuousJoint_closed

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer
