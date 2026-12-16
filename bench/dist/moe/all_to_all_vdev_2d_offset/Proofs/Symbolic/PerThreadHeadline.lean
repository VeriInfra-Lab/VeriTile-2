import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.ThreadMemory
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.PerThreadBehaves
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

/-! #1812. Final memory, table contract and per-thread whole-launch result. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadHeadline
open VeriTile.Dist VeriTile.Triton PlanLaunch OffsetLayout LaunchModel FixedPart
attribute [local instance] Classical.propDecidable

variable {W : Nat}

open Collapsed PerThreadModel PerThreadBehaves FinalMemory
open VeriTile.Dist.Frontend.RegionHandoff
open private deliverMemory bumpMem from VeriTile.Dist.Exec

/-! ## 3. `perThread_final_post`, `perThread_dataContract`, `perThread_headline` -/

section headline
variable {T : Nat} {hT : W ≤ T} {P : Params W} {reach : ShmemReach} {w : CellWrites}

/-- Every completed per-thread run from a `D2Pre` state satisfies `Postcondition P init f`. -/
theorem perThread_final_post {init : DistState} (hpre : D2Pre P init) {sched : Schedule} {f : Config Nat}
    (run : Run (d2Launch P (perThreadComp T hT P) reach w)
      ((d2Launch P (perThreadComp T hT P) reach w).initial init) sched f)
    (hc : Complete f) : Postcondition P init f := by
  have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
  have mi := perThread_memInv_run hpre run
  have hnil : f.pending = [] := by
    rcases hpend : f.pending with _ | ⟨o, rest⟩
    · rfl
    · exfalso
      have ho : o ∈ f.pending := by rw [hpend]; simp
      obtain ⟨r, pid, j, x, -, -, htr, -, -⟩ := pending_classify (perThread_structural T hT P) run ho
      have := hc.2 o ho; rw [htr] at this; simp [getT] at this
  have hdone : ∀ (r : Fin W) pid, WbDone f r pid := fun r pid => hc.1 _
  have hpos : ∀ r, 14 ≤ pos P (perThreadComp T hT P) f r 0 := by
    intro r; unfold pos; rw [hdone r 0]; dsimp only; unfold bnd
    have := pt_cta0_flat_ge (T := T) (hT := hT) (P := P) r; omega
  refine postcondition_of P ?_ ?_ ?_
  · intro d k hk i hi
    obtain ⟨pid, hkp⟩ : ∃ pid, k ∈ P.tasks d pid := by
      rcases (tasks_cover P d k).mpr hk with h | h
      · exact ⟨0, h⟩
      · exact ⟨1, h⟩
    have hini : Initiated P f d pid k := by
      unfold Initiated
      rw [pe_of_none_pt inv (hdone d pid)]
      simp only [ctaSteps, flat, List.flatMap_append, List.mem_append]
      right
      have := flat_main P d pid (first (perThreadComp T hT P) d pid)
      simp only [flat] at this; rw [this]
      simp only [List.mem_cons, List.mem_append, List.mem_map]
      exact .inr (.inr (.inl ⟨k, hkp, rfl⟩))
    rcases mi.recv d pid k hkp hini with ⟨o, ho, -⟩ | hrow
    · rw [hnil] at ho; cases ho
    · exact hrow i hi
  · intro d k hk
    obtain ⟨pid, hkp⟩ : ∃ pid, k ∈ P.tasks d pid := by
      rcases (tasks_cover P d k).mpr hk with h | h
      · exact ⟨0, h⟩
      · exact ⟨1, h⟩
    obtain ⟨r', t', -, hmem⟩ := exWThread_owner_out (T := T) (by have := d.isLt; omega) (d := d) hk
    refine ⟨mi.tab.outs r' t' (exDoneThr_of_none (hc.1 _)) d k hk hmem,
      mi.tab.wbs d pid (hdone d pid) k hkp,
      mi.tab.locs d (by unfold ScDonePT; have := hpos d; omega) k hk⟩
  · exact mi.frame

/-- The per-thread component's `DataContract`. -/
theorem perThread_dataContract {init : DistState} (hpre : D2Pre P init) :
    DataContract (d2Launch P (perThreadComp T hT P) reach w) P init := by
  intro sched f run r j hj
  refine ⟨fun i q hq hcw => ?_, fun hlen => ?_⟩
  · obtain ⟨o, ho, hw, hown⟩ := hcw
    obtain ⟨k, mo, hacc, hk⟩ := occWrites_access hw
    exact (perThread_behaves T hT P reach w).before init hpre sched f run i o q k mo ho
      ⟨o, ho, hown⟩ hacc r hq (.inl hk) j hj
  · have inv := plan_inv (plan_ok P (perThreadComp T hT P) (perThread_sound T hT P)) run
    have mi := perThread_memInv_run hpre run
    have h7 : 7 ≤ (progEmits f.history (cta r 0)).length := by
      have := arrived_of_first_pt run hj
      rwa [← hlen, List.take_length] at this
    intro k hk
    obtain ⟨r'o, t'o, -, hmemo⟩ := exWThread_owner_out (T := T) (by have := r.isLt; omega) (d := r) hk
    obtain ⟨r's, t's, -, hmems⟩ := exWThread_owner_src (T := T) (by have := r.isLt; omega) (d := r) hk
    have hexo := exDoneThr_of_emits inv (k11_order_perThread hpre run (d := r) (by omega) r'o t'o)
    have hexs := exDoneThr_of_emits inv (k11_order_perThread hpre run (d := r) (by omega) r's t's)
    have nowb : ∀ pid, ¬ WbDone f r pid := by
      intro pid hw
      obtain ⟨wt, hwt, j₀, hj₀, hfa, -, -⟩ := arrived_of_wait_pt run (d := r) (pid := pid)
        (by rw [pe_of_none_pt inv hw]; exact flat_pre_le_pt r pid)
      have hjj : j₀ = j := by
        rcases Nat.lt_trichotomy j₀ j with h | h | h
        · exact absurd hfa.1 (hj.2 j₀ h)
        · exact h
        · exact absurd hj.1 (hfa.2 j h)
      subst hjj; omega
    refine ⟨mi.tab.outs r'o t'o hexo r k hk hmemo,
      mi.tab.srcs r's t's hexs r k hk hmems (fun pid _ => nowb pid),
      mi.tab.locs r (by unfold ScDonePT; have := pos_ge inv r 0; omega) k hk⟩

/-- One repaired D2 launch with W ranks, two CTAs per rank and T ≥ W threads.
The exchanges use separate thread agents and the scan uses one segment. -/
theorem perThread_headline (T : Nat) (hT : W ≤ T) (P : Params W) (reach : ShmemReach) (w : CellWrites) :
    Headline P (perThreadComp T hT P) reach w := by
  intro init hpre
  have hb := perThread_behaves T hT P reach w
  exact ⟨⟨⟨d2_sound P (perThreadComp T hT P) (perThread_sound T hT P) reach w,
        d2_drf hb init hpre, d2_noFault hb init hpre⟩,
      fun sched f run hc => perThread_final_post hpre run hc⟩,
    d2_completes hb init hpre, d2_canComplete hb init hpre, perThread_dataContract hpre⟩

end headline

#axiomsClean perThread_final_post
/--
info: Trust assumptions used by perThread_final_post:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_final_post
#axiomsClean perThread_dataContract
/--
info: Trust assumptions used by perThread_dataContract:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_dataContract
#axiomsClean perThread_headline
/--
info: Trust assumptions used by perThread_headline:
  none
-/
#guard_msgs in
#print_trust_assumptions perThread_headline

end VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadHeadline

#stmtSurfaceSubset VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadHeadline.perThread_headline ⊆
  [VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel.Headline,
   VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.LaunchModel.Params,
   VeriTile.Bench.AllToAllVdev2DOffset.Symbolic.PerThreadModel.perThreadComp, VeriTile.Dist.CellWrites,
   VeriTile.Dist.ShmemReach]
