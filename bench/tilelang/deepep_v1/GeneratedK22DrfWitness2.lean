import bench.tilelang.deepep_v1.GeneratedK22DrfClosed
import VeriTile.Meta.StatementAudit

/-! # K22 generated launch with rotating expert indices (#2597)

UNSIGNED. Each token selects eight consecutive experts modulo 32. Retain
the joint theorem's conflicting accesses and their HB edge in the witness.
This is a finite prefix with no completion or hardware claim. -/

namespace VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer
open VeriTile.Dist
open VeriTile.Bench.TileScaleDeepEPV1.GeneratedLayout

private def rotatingExperts (t : Fin 64) (j : Fin 8) : Int :=
  (((t.val + j.val) % 32 : Nat) : Int)

/-- UNSIGNED. Both closed DRF results apply to the same generated run. The
input differs from the zero function, and two different expert indices are
read back from the launch's initial memory. -/
theorem k22_generated_drf_rotating_witness :
    let tk := rotatingExperts
    let m := k22WMemTk tk
    let env := Protocol.Examples.exampleEnv Protocol.Examples.writes
    let l := genLaunchC (k22WEnvR env) m k22WThreadsF k22WVals k22WCfg k22WClear
    tk ≠ (fun _ _ => 0) ∧
    ((l.initial m).mem.cell ⟨.global 0, "topk_idx", 1⟩).readAs .int = some 1 ∧
    ((l.initial m).mem.cell ⟨.global 0, "topk_idx", 31 * 8⟩).readAs .int = some 31 ∧
    ∃ sched s, Run l (l.initial m) sched s ∧ sched ≠ [] ∧ s.history ≠ [] ∧
      ¬ DataRace l s.history ∧
      ∃ i j x y p k k' mode mode', i < j ∧ s.history[i]? = some x ∧ s.history[j]? = some y ∧
        x.access p k mode ∧ y.access p k' mode' ∧
        (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
        ¬ Mode.AtomicFor x.owner y.owner mode mode' ∧ x.owner ≠ y.owner ∧ HB l s.history p i j := by
  intro tk m env l
  have hrng : ∀ t j, -2^31 ≤ tk t j ∧ tk t j < 2^31 := by
    intro t j
    have bound := Nat.mod_lt (t.val + j.val) (show 0 < 32 by decide)
    unfold tk rotatingExperts
    omega
  have cells : K22TopkCells (k22WL tk) 0 (l.initial m).mem :=
    k22W_htkC tk hrng (k22WEnvR env) m k22WThreadsF k22WVals k22WCfg k22WClear
  refine ⟨fun h => ?_, ?_, ?_, ?_⟩
  · have h01 := congrFun (congrFun h 0) 1
    exact (by decide : rotatingExperts 0 1 ≠ 0) h01
  · exact congrArg (fun c => c.readAs .int) (cells.1 ⟨0, by decide⟩ ⟨1, by decide⟩)
  · exact congrArg (fun c => c.readAs .int) (cells.1 ⟨31, by decide⟩ ⟨0, by decide⟩)
  · obtain ⟨_, sched, s, run, joint⟩ :=
      k22_generated_drf_nonvacuousJoint_closed tk hrng env Protocol.Examples.exampleState
    have nonempty : s.history ≠ [] := by
      obtain ⟨i, _, x, _, _, _, _, _, _, _, hx, _⟩ := joint
      intro he
      simp [he] at hx
    refine ⟨sched, s, run, ?_, nonempty,
      k22_generated_drf_closed tk hrng env Protocol.Examples.exampleState sched s run, joint⟩
    intro he
    subst sched
    cases run
    exact nonempty rfl

#axiomsClean k22_generated_drf_rotating_witness

end VeriTile.Bench.TileScaleDeepEPV1.GeneratedK22DrfTransfer
