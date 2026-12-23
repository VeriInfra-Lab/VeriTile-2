import bench.equiv.examples.Softmax
import bench.equiv.softmax_fusion.Equiv

/-! # Fusion bridge for the online TileLang row

The V3.1 fused Triton row has the same final memory as the dtype-erased online
Triton row. Reuse the latter's source-level TileLang projection on the same
in-bounds CTA. The grid statement in V3.1 concerns Triton only.
-/

namespace VeriTile.Bench.Equiv.SoftmaxFusion

open VeriTile.Equiv VeriTile.Equiv.CrossFrontend VeriTile.Triton
open VeriTile.Bench.Equiv.Examples.Softmax
open VeriTile.Bench.TileLang.Examples.Softmax
open VeriTile.Bench.Examples.OnlineSoftmax

set_option maxRecDepth 8192
set_option maxHeartbeats 1600000

/-- UNSIGNED. One valid row at exact real rounding, with the online model's
exact constants. No finite-precision or whole TileLang launch claim. -/
theorem fused_online_crossFrontend_equiv (M B : Nat) (hB : 0 < B) (hM : M ≤ 2 ^ 31)
    (hB31 : B < 2 ^ 31) (s : BlockState) (hpid : s.pids 0 < M) :
    CrossFrontendEquiv tritonProjection (tilelangSoftmaxProjection .online M B hB hM hB31)
      (fusedKernel "x" "y" B) onlineKernel .triv s := by
  obtain ⟨k, l, hk, hl, _, ho, _, hlRun, he⟩ :=
    onlineSoftmax_crossFrontend_equiv M B hB hM hB31 s hpid
  have hproj : tritonProjection.lower (onlineSoftmaxIO B).kernel =
      some (reusedOnlineSoftmaxAlg "x" "y" B) := by
    change (onlineSoftmaxIO B).kernel.toAlgorithm?.toOption =
      some (onlineSoftmaxIO B).kernel.toAlgKernel
    rw [(onlineSoftmaxIO B).projection]
    rfl
  have hke := Option.some.inj (hk.symm.trans hproj)
  subst k
  have hf : tritonProjection.lower (fusedKernel "x" "y" B) =
      some (fusedAlg "x" "y" B) := by rfl
  obtain ⟨f, hfr, hfm, _⟩ := fusedAlg_execR .triv "x" "y" hB s
  obtain ⟨o, hor, hom⟩ := reusedOnlineSoftmax_execR_triv hB s
  refine ⟨_, l, hf, hl, ?_, ?_, ⟨f, ?_⟩, hlRun, ?_⟩
  · exact (tritonProjection.ports _ _ hf).1.symm.trans (by rfl)
  · exact (tritonProjection.ports _ _ hf).2.symm.trans (by rfl)
  · change (tritonProjection.lower (fusedKernel "x" "y" B)).bind (fun k => execR .triv k s) = some f
    rw [hf]
    exact hfr
  · change tritonFrontend.outputs (onlineSoftmaxIO B).kernel = [⟨"y"⟩] at ho
    rw [ho] at he
    rw [show tritonFrontend.outputs (fusedKernel "x" "y" B) = [⟨"y"⟩] from rfl]
    intro out
    refine Iff.trans ?_ (he out)
    rw [ambientOutput, ambientOutput, hfr, hor]
    simp only [Option.some.injEq, exists_eq_left', hfm, hom]

#axiomsClean fused_online_crossFrontend_equiv

end VeriTile.Bench.Equiv.SoftmaxFusion
